//! Full-layer path, prover half (`ZKML_SKEL=full`). See
//! `zkml_reduction::skel::full` for the statement, the dual chain and the
//! sync frames. Witness from the port's capture and D1's references;
//! messages from `fasr_next`'s staged harness prover (`LayerP`); commitments
//! and the deferred openings from the port's Ligero.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::Mutex;

use zkml_reduction::cast_exact_ref::{quantize_ref, CastSpec};
use zkml_reduction::fasr_next::cast_exact::{
    zero_ext, CastClaim, CastInst, CommitId, LayerProof, LayerStmt, LayerV, Root,
};
use zkml_reduction::fasr_next::field::lift_centred;
use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain};
use zkml_reduction::fasr_next::harness::{
    self, CastWitness, Cheat, ExpWitness, LayerP, Phase1, ReqWitness,
};
use zkml_reduction::fasr_next::requant::pow2;
use zkml_reduction::fasr_next::site;
use zkml_reduction::bf16::Bf16;
use zkml_reduction::fp8::Fp8;
use zkml_reduction::skel::v4sites::{self, MlpHalfIn};
use zkml_reduction::wipe::SecretVec;
use zkml_reduction::skel::full::{self as fl, FullIn, FullSection, RecPcs, SharedChain, PORT_SYNC};
use zkml_reduction::skel as sk;
use zkml_verifier::fasr_next::cast_kind;

use crate::gpu_pipeline::{DeviceResident, GpuPipeline, HostView};
use crate::hash_pcs::{LigeroPcs, LigeroProverState, MultilinearPcs, MultilinearPcsProve};
use crate::matmul::EvalClaim;
use crate::resident::model::faithful_inference::AttnCapture;
use crate::transcript::Transcript;

type B = zkml_reduction::goldilocks::Goldilocks;
type E = zkml_reduction::goldilocks::Ext;
type States = Rc<RefCell<HashMap<CommitId, LigeroProverState<B>>>>;
/// C2': the phase-1 stack messages `(msg, variables)` by id, from the hook.
type Stacks = Rc<RefCell<HashMap<CommitId, (Vec<B>, usize)>>>;

/// 1 C2' commitment of the prover: the RPCS reference or B1's GPU twin
/// (byte-equal openings, B1 s7 gate).
/// The msc claims (oracle numbers) as the GPU opening takes them (index `x` into the opened
/// commitments, in `oracles` order). Refused by name: an oracle that is not opened.
fn lin_to_gpu(
    lin: &[zkml_reduction::fasr_next::msc::LinClaim<E>],
    oracles: &[u32],
) -> Result<Vec<crate::c2p_gpu::LinClaim<E>>, String> {
    lin.iter()
        .map(|c| {
            let terms = c
                .terms
                .iter()
                .map(|t| {
                    let x = oracles.iter().position(|&o| o == t.oracle).ok_or_else(|| {
                        format!("RED-MC1: layer lin term on oracle {} that is not opened", t.oracle)
                    })?;
                    Ok(crate::c2p_gpu::LinTerm { x, offset: t.offset, log_size: t.log_size, point: t.point.clone(), coef: t.coef })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(crate::c2p_gpu::LinClaim { terms, value: c.value })
        })
        .collect()
}

enum Com {
    Ref(zkml_reduction::fasr_next::c2p::pcs::Committed),
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    Gpu(crate::c2p_gpu::GpuCommitment<'static>),
}

impl Com {
    /// Free the device rows, keep the tree levels (L6): true if done, false for the reference.
    fn drop_rows(&mut self) -> bool {
        match self {
            Com::Ref(_) => false,
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            Com::Gpu(c) => {
                c.drop_rows().unwrap_or_else(|e| panic!("skel full c2p: dropping the main rows {e:?}"));
                true
            }
        }
    }

    /// The layer id the commitment was made for (L6 keeps a commitment by layer and checks it).
    fn layer(&self) -> Option<u32> {
        match self {
            Com::Ref(_) => None,
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            Com::Gpu(c) => Some(c.public().cfg.layer),
        }
    }

    fn root(&self) -> [u8; 32] {
        match self {
            Com::Ref(c) => c.root(),
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            Com::Gpu(c) => c.root(),
        }
    }
}

/// Scrubbed device cells counted by `ScrubGuard` (a test reads it after a refused restore).
static GUARD_SCRUBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Secret cells uploaded for a restore: zeroed at drop, so a panic that unwinds through the
/// restore leaves nothing behind (R-SC3).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
struct ScrubGuard(Option<crate::gpu1to1::ak3_mem::DevBuf<u64>>);

#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
impl Drop for ScrubGuard {
    fn drop(&mut self) {
        let Some(mut d) = self.0.take() else { return };
        let s = crate::gpu1to1::ak3_mem::Stream::compute();
        let bytes = 8 * d.len() as u64;
        // SAFETY: `d` holds `bytes` bytes on this device and is not used after.
        let rc = unsafe { crate::gpu1to1::ak3_ffi::zkml_1to1_ak3_scrub(d.ptr_mut() as *mut std::ffi::c_void, bytes, s.raw()) };
        GUARD_SCRUBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if rc != 0 {
            std::mem::forget(d);
            if std::thread::panicking() {
                eprintln!("skel full c2p: scrub of the uploaded cells failed (rc {rc}); block held");
            } else {
                panic!("skel full c2p: scrub of the uploaded cells failed (rc {rc}); block held, no proof");
            }
        }
    }
}

/// Where the C2' commitments and the opening run: B1's GPU API with the AK3
/// device prover (its seed is the attempt's, wiped after `O_end`), else the RPCS reference.
#[derive(Clone, Copy)]
struct Backend {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    gpu: Option<&'static crate::c2p_gpu::GpuSeed>,
}

/// The layer's C2' commitments hide (salts, pads, mask) iff the opening is mode 7.
fn hiding_layer() -> bool {
    sk::c2p_mode() == zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E
}

impl Backend {
    /// Free a large GPU main commitment between P2 and the opening (2^30+ cells).
    fn defer_main(self, log_n: u32) -> bool {
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        return self.gpu.is_some() && log_n >= 30;
        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        {
            let _ = log_n;
            false
        }
    }

    fn new() -> Backend {
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        {
            // 1 seed per proof attempt, shared by its layers and `O_end` (skel::attempt).
            let gpu = dev_on().then(|| crate::skel::attempt::seed().unwrap_or_else(|e| panic!("skel full c2p: GPU seed {e}")));
            eprintln!("[SKEL] C2' commitments and opening: {}", if gpu.is_some() { "B1 GPU API" } else { "RPCS reference" });
            Backend { gpu }
        }
        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        {
            eprintln!("[SKEL] C2' commitments and opening: RPCS reference");
            Backend {}
        }
    }

    /// Mode 7 (E-9): the layer's ZK mask, oracle 4, `ell_max` over the data commitments.
    fn commit_mask(self, layer: u16, ell_max: u32) -> Com {
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        if let Some(seed) = self.gpu {
            use zkml_reduction::fasr_next::c2p::params::Params;
            let c = crate::c2p_gpu::GpuCommitment::commit_zk_mask_e(seed, ell_max, u32::from(layer), &Params::SETTLED)
                .unwrap_or_else(|e| panic!("skel full c2p: mode-7 mask of layer {layer}: {e:?}"));
            return Com::Gpu(c);
        }
        let _ = (layer, ell_max);
        panic!("skel full c2p: mode 7 needs the GPU backend (the reference backend never hides)")
    }

    /// [`Self::commit`] from cells already on the device (cell order).
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    fn commit_dev(
        self,
        d: crate::gpu1to1::ak3::ScrubBuf,
        log_n: u32,
        log_m: u32,
        cfg: zkml_reduction::fasr_next::c2p::pcs::CommitCfg,
    ) -> Com {
        use zkml_reduction::fasr_next::c2p::{params::Params, pcs};
        let seed = self.gpu.expect("skel full c2p: a device main commit needs the GPU backend");
        let shape = pcs::Shape { log_n, log_m };
        let _r = crate::nvtx::range("c3.c2p.commit_dev");
        assert_eq!(d.len(), 1usize << log_n, "skel full c2p: device cells length");
        // SAFETY: `d` holds 2^log_n words, written and synced by the caller, alive for the call.
        let c = unsafe { crate::c2p_gpu::GpuCommitment::commit_device(seed, d.ptr(), shape, cfg, &Params::SETTLED) }
            .unwrap_or_else(|e| panic!("skel full c2p: GPU commit of oracle {} {e:?}", cfg.oracle));
        Com::Gpu(c)
    }

    /// Commit from host slots (Montgomery words, sorted by offset) with no
    /// host or device cell array; `None` when this backend is the reference.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    fn commit_slots(
        self,
        slots: &[crate::c2p_gpu::Slot<'_>],
        log_n: u32,
        log_m: u32,
        cfg: zkml_reduction::fasr_next::c2p::pcs::CommitCfg,
    ) -> Option<Com> {
        use zkml_reduction::fasr_next::c2p::{params::Params, pcs};
        let seed = self.gpu?;
        let shape = pcs::Shape { log_n, log_m };
        let _r = crate::nvtx::range("c3.c2p.commit_slots");
        let c = crate::c2p_gpu::GpuCommitment::commit_slots(seed, slots, shape, cfg, &Params::SETTLED)
            .unwrap_or_else(|e| panic!("skel full c2p: GPU slot commit of oracle {} {e:?}", cfg.oracle));
        Some(Com::Gpu(c))
    }

    /// Commit `2^log_n` canonical cells (cell order) as 1 C2' commitment.
    fn commit(self, cells: &[u64], log_n: u32, log_m: u32, cfg: zkml_reduction::fasr_next::c2p::pcs::CommitCfg) -> Com {
        use zkml_reduction::fasr_next::c2p::{params::Params, pcs};
        let shape = pcs::Shape { log_n, log_m };
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        if let Some(seed) = self.gpu {
            use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
            // Cells to the device, then the device entry (no host scan there).
            let s = Stream::compute();
            let r_up = crate::nvtx::range("c3.c2p.upload");
            let mut d = DevBuf::<u64>::zeroed_on(cells.len(), Class::Work, s)
                .unwrap_or_else(|e| panic!("skel full c2p: alloc {e:?}"));
            s.sync("skel full c2p: alloc").unwrap_or_else(|e| panic!("{e:?}"));
            let bytes = std::mem::size_of_val(cells);
            // Staged through the pinned ring (pageable copy only as its fallback); returns when done.
            // SAFETY: `d` holds `cells.len()` words; `cells` holds `bytes` bytes; the memset was synced.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                    d.ptr_mut() as *mut std::ffi::c_void,
                    cells.as_ptr() as *const std::ffi::c_void,
                    bytes,
                    s.raw(),
                    1,
                )
            };
            assert_eq!(rc, 0, "skel full c2p: upload rc {rc}");
            s.sync("skel full c2p: upload").unwrap_or_else(|e| panic!("{e:?}"));
            drop(r_up);
            let _r = crate::nvtx::range("c3.c2p.commit_dev");
            // SAFETY: `d` holds 2^log_n words on this device, written and synced above, alive for the call.
            let c = unsafe { crate::c2p_gpu::GpuCommitment::commit_device(seed, d.ptr(), shape, cfg, &Params::SETTLED) }
                .unwrap_or_else(|e| panic!("skel full c2p: GPU commit of oracle {} {e:?}", cfg.oracle));
            // The secret cells leave the device zeroed (R-SC3); the entry syncs `s`.
            let bytes = 8 * d.len() as u64;
            // SAFETY: `d` holds `bytes` bytes on this device and is not used after.
            let rc = unsafe { crate::gpu1to1::ak3_ffi::zkml_1to1_ak3_scrub(d.ptr_mut() as *mut std::ffi::c_void, bytes, s.raw()) };
            if rc != 0 {
                std::mem::forget(d);
                panic!("skel full c2p: scrub of the uploaded cells failed (rc {rc}); block held, no proof");
            }
            return Com::Gpu(c);
        }
        let _r = crate::nvtx::range("c3.c2p.commit_ref");
        // The reference backend commits with a constant zero seed: never hiding.
        assert!(!(cfg.salted || cfg.zk || cfg.zk_e), "hiding commitment on the reference backend");
        Com::Ref(
            pcs::commit(cells, shape, cfg, &[0u8; 32], &Params::SETTLED)
                .unwrap_or_else(|e| panic!("skel full c2p: oracle {} commit {e:?}", cfg.oracle)),
        )
    }

    /// Restore the rows of a dropped main commitment from device cells (cell order), as
    /// [`Self::commit_dev`] but with no NTT and no hashing (L6). Panics unless the rows equal the
    /// dropped ones.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    fn restore_dev(self, d: crate::gpu1to1::ak3::ScrubBuf, com: &mut Com) {
        self.restore_dev_ref(&d, com);
    }

    /// Borrowed variant of [`Self::restore_dev`] so callers can evaluate or inspect `d` before dropping it.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    fn restore_dev_ref(self, d: &crate::gpu1to1::ak3::ScrubBuf, com: &mut Com) {
        use zkml_reduction::fasr_next::c2p::params::Params;
        let _r = crate::nvtx::range("c3.c2p.restore_dev");
        let Com::Gpu(c) = com else { panic!("skel full c2p: restore needs a GPU commitment") };
        // SAFETY: `d` holds 2^log_n words, written and synced by the caller, alive for the call.
        unsafe { c.restore_rows_device(d.ptr(), &Params::SETTLED) }
            .unwrap_or_else(|e| panic!("skel full c2p: restoring the main rows {e:?}"));
    }

    /// Restore the rows of a dropped main commitment from canonical host cells (L6): upload,
    /// restore on the device, scrub the uploaded cells (also when the restore refuses).
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    fn restore(self, cells: &[u64], com: &mut Com) {
        use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
        use zkml_reduction::fasr_next::c2p::params::Params;
        let Com::Gpu(c) = com else { panic!("skel full c2p: restore needs a GPU commitment") };
        let s = Stream::compute();
        let r_up = crate::nvtx::range("c3.c2p.upload");
        let d = DevBuf::<u64>::zeroed_on(cells.len(), Class::Work, s)
            .unwrap_or_else(|e| panic!("skel full c2p: alloc {e:?}"));
        // The guard scrubs the secret cells on every exit, unwinding included.
        let mut g = ScrubGuard(Some(d));
        s.sync("skel full c2p: alloc").unwrap_or_else(|e| panic!("{e:?}"));
        let bytes = std::mem::size_of_val(cells);
        let dp = g.0.as_mut().expect("held").ptr_mut();
        // SAFETY: the buffer holds `cells.len()` words; `cells` holds `bytes` bytes; the memset was synced.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                dp as *mut std::ffi::c_void,
                cells.as_ptr() as *const std::ffi::c_void,
                bytes,
                s.raw(),
                1,
            )
        };
        assert_eq!(rc, 0, "skel full c2p: upload rc {rc}");
        s.sync("skel full c2p: upload").unwrap_or_else(|e| panic!("{e:?}"));
        drop(r_up);
        let _r = crate::nvtx::range("c3.c2p.restore_dev");
        // SAFETY: the buffer holds 2^log_n words on this device, written and synced above, alive for the call.
        unsafe { c.restore_rows_device(g.0.as_ref().expect("held").ptr(), &Params::SETTLED) }
            .unwrap_or_else(|e| panic!("skel full c2p: restoring the main rows {e:?}"));
    }

    /// 1 opening of `coms` at `claims` on `ch`: the wire bytes.
    fn open(
        self,
        coms: &[&Com],
        claims: &[Vec<zkml_reduction::fasr_next::c2p::pcs::Claim<E>>],
        lin: &[crate::c2p_gpu::LinClaim<E>],
        ch: &mut SharedChain,
    ) -> Vec<u8> {
        use zkml_reduction::fasr_next::c2p::{params::Params, pcs};
        // An empty `lin` is the v4 opening; the reference opening has no linear claims.
        assert!(lin.is_empty() || !matches!(coms[0], Com::Ref(_)), "skel full c2p: layer linear claims need the GPU opening (RPCS reference refuses)");
        #[allow(irrefutable_let_patterns)]
        let refs: Option<Vec<&pcs::Committed>> =
            coms.iter().map(|c| if let Com::Ref(r) = c { Some(r) } else { None }).collect();
        if let Some(refs) = refs {
            return pcs::open(&refs, claims, &Params::SETTLED, ch)
                .unwrap_or_else(|e| panic!("skel full c2p: opening {e:?}"))
                .to_bytes();
        }
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        {
            let gpus: Option<Vec<&crate::c2p_gpu::GpuCommitment<'static>>> =
                coms.iter().map(|c| if let Com::Gpu(g) = c { Some(g) } else { None }).collect();
            let gpus = gpus.expect("skel full c2p: 1 backend per opening");
            crate::c2p_gpu::open_layer_lin(&gpus, claims, lin, &Params::SETTLED, ch)
                .unwrap_or_else(|e| panic!("skel full c2p: GPU opening {e:?}"))
        }
        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        unreachable!("skel full c2p: only the RPCS reference in this build")
    }
}

/// C2' `Y` commitments by oracle (2 cast `Y`, 3 exp `Y`), from the hook.
type YComs = Rc<RefCell<HashMap<u8, Com>>>;

/// The prover's C2' commitments: main and the stacks it was packed from, the
/// `Y` commitments, and the layer's shapes `(oracle, log_n, log_m)`.
struct C2pP {
    map: zkml_reduction::skel::c2p_map::LayerMap,
    /// `None`: the main commitment is redone from the stacks at the opening
    /// (device memory; same root, checked) and only its root is kept.
    com: RefCell<Option<Com>>,
    main: ([u8; 32], u32, u32, zkml_reduction::fasr_next::c2p::pcs::CommitCfg),
    stacks: Stacks,
    ys: YComs,
    shapes: Vec<(u8, u32, u32)>,
    be: Backend,
}

impl Drop for C2pP {
    fn drop(&mut self) {
        // The hook's copies of the secret stack messages (R-SC3).
        if let Ok(mut st) = self.stacks.try_borrow_mut() {
            scrub_stacks(&mut st);
        }
    }
}

/// The `Y` commitment hook: `commit_multi`'s cells (zero-padded to the
/// statement's shape) into an RPCS reference commitment of `oracle`.
fn y_hook(layer: u16, shapes: Vec<(u8, u32, u32)>, ys: YComs, be: Backend) -> harness::C2pHook {
    use zkml_reduction::fasr_next::c2p::pcs;
    use zkml_reduction::fasr_next::field::canon;
    Rc::new(move |o: u8, cells: &[B]| {
        let &(_, log_n, log_m) =
            shapes.iter().find(|x| x.0 == o).unwrap_or_else(|| panic!("skel full c2p: no shape for oracle {o}"));
        assert!(cells.len() as u64 <= 1u64 << log_n, "skel full c2p: oracle {o} cells exceed 2^{log_n}");
        let r_c = crate::nvtx::range("c3.c2p.ycells");
        let mut v = vec![0u64; 1usize << log_n];
        {
            use rayon::prelude::*;
            v[..cells.len()].par_iter_mut().zip(cells.par_iter()).for_each(|(d, c)| *d = canon(*c));
        }
        drop(r_c);
        let h = hiding_layer();
        let cfg = pcs::CommitCfg { layer: u32::from(layer), oracle: u32::from(o), salted: h, zk: h, zk_e: h };
        let com = be.commit(&v, log_n, log_m, cfg);
        wipe::vec(&mut v);
        eprintln!("[SKEL] C2' oracle {o} commitment: 2^{log_n} cells ({} used), m = 2^{log_m}", cells.len());
        let root = com.root();
        ys.borrow_mut().insert(o, com);
        root
    })
}

/// The main commitment: with a device-held exp witness the cells are built on
/// the device (the exp slots by device copies), else on the host.
thread_local! {
    /// Main commitments whose device rows were dropped at P2, by layer: they outlive the layer's P2
    /// build (a P4 rebuild makes a new `C2pP`) and the opening restores their rows (L6).
    static KEPT_MAIN: RefCell<HashMap<u32, Com>> = RefCell::new(HashMap::new());
}

/// `ZKML_C2P_REDO=1` restores the old redo (commit again at the opening); default: keep the
/// tree levels and restore only the rows.
fn redo_on() -> bool {
    !matches!(std::env::var("ZKML_C2P_REDO").as_deref(), Ok("1"))
}

/// ZKML_P2GPU: the cast columns of a version-4 layer are built on the device
/// (the cells arena) and phase 1 skips them. Needs the held device exp witness.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn p2gpu_on() -> bool {
    let on = crate::v4_route::flag_open_only("ZKML_P2GPU");
    dev_on() && crate::gpu1to1::wit_dev::held_on() && on
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
type Arena = Option<(crate::gpu1to1::ak3::ScrubBuf, std::collections::HashSet<CommitId>)>;
#[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
type Arena = Option<()>;

/// The device holder of a layer's phase 1, if it has one.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn dev_casts(ph: &mut Phase1) -> Option<&mut crate::gpu1to1::p2dev::DevCasts> {
    ph.dev_holder()?.as_any_mut().downcast_mut::<crate::gpu1to1::p2dev::DevCasts>()
}

/// The cells arena with the ids it holds (taken once, by the commit or the restore).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn take_arena(ph: &mut Phase1) -> Arena {
    let dc = dev_casts(ph)?;
    let a = dc.take_arena()?;
    Some((a, dc.dev_ids.clone()))
}
#[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
fn take_arena(_ph: &mut Phase1) -> Arena {
    None
}

/// The arena's engine reports a failed scrub of the device columns: the proof is refused.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn check_dev_scrub(ph: &mut Phase1) {
    if let Some(dc) = dev_casts(ph) {
        dc.eng().check_scrubs().unwrap_or_else(|e| panic!("skel full c2p: device columns scrub refused: {e:?}"));
    }
}
#[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
fn check_dev_scrub(_ph: &mut Phase1) {}

/// Exact `0xF6` pre-open: the arena engine frees its verified-zero reuse pool (G-V1 bytes).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn drain_dev_pool(ph: &mut Phase1) {
    if let Some(dc) = dev_casts(ph) {
        dc.eng().flush_scrubs();
        dc.eng().set_pool_cap(0);
        dc.eng().check_scrubs().unwrap_or_else(|e| panic!("skel full c2p: device columns scrub refused: {e:?}"));
    }
}

/// End of the data columns of the main commitment (cells); the mask slot must start at or after it.
#[allow(dead_code)]
fn main_data_end(map: &zkml_reduction::skel::c2p_map::LayerMap) -> u64 {
    map.main.slots.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(0)
}

/// Test-only mutants of the restore path (one build, a runtime switch; never set in a proof).
#[cfg(test)]
const MUT_NO_RESCATTER: u8 = 1;
#[cfg(test)]
const MUT_DROP_UNITS: u8 = 2;
#[cfg(not(test))]
const MUT_NO_RESCATTER: u8 = 0;
#[cfg(not(test))]
const MUT_DROP_UNITS: u8 = 0;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
const MUT_NO_STAGING_WIPE: u8 = 3;
#[cfg(all(not(test), feature = "cuda_kernels", feature = "field_k3"))]
const MUT_NO_STAGING_WIPE: u8 = 0;
#[cfg(all(test, feature = "cuda_kernels"))]
const MUT_SKIP_PG_FREE_STAGING: u8 = 4;
#[cfg(all(not(test), feature = "cuda_kernels"))]
const MUT_SKIP_PG_FREE_STAGING: u8 = 0;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
const MUT_SKIP_P4_DCACHE_DRAIN: u8 = 5;
#[cfg(all(not(test), feature = "cuda_kernels", feature = "field_k3"))]
const MUT_SKIP_P4_DCACHE_DRAIN: u8 = 0;
#[cfg(all(test, feature = "cuda_kernels"))]
const MUT_SKIP_ABORT_DEVPOOL_SCRUB: u8 = 6;
#[cfg(all(not(test), feature = "cuda_kernels"))]
const MUT_SKIP_ABORT_DEVPOOL_SCRUB: u8 = 0;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
thread_local! {
    /// Staging drops: (count, read back nonzero, held a nonzero word before).
    static STAGING: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// Host staging of secret stack columns (R-284): wiped on drop, also on a panic.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
struct Staging(Vec<u64>);

#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
impl Drop for Staging {
    fn drop(&mut self) {
        #[cfg(test)]
        let held = self.0.iter().any(|&w| w != 0);
        if !test_mutant(MUT_NO_STAGING_WIPE) {
            wipe::vec(&mut self.0);
        }
        #[cfg(test)]
        STAGING.with(|c| {
            let (n, d, h) = c.get();
            c.set((n + 1, d + u64::from(!wipe::zero(&self.0)), h + u64::from(held)));
        });
    }
}
#[cfg(test)]
thread_local! {
    static TEST_MUTANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Test-only mutant of `Lent::drop`: skip the scrub call (never set in a proof).
    static NO_LENT_SCRUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
fn mut_no_lent_scrub() -> bool {
    NO_LENT_SCRUB.with(|c| c.get())
}
#[cfg(not(test))]
fn mut_no_lent_scrub() -> bool {
    false
}
#[cfg(test)]
fn test_mutant(m: u8) -> bool {
    TEST_MUTANT.with(|c| c.get() == m)
}
#[cfg(not(test))]
fn test_mutant(_m: u8) -> bool {
    false
}

/// Evaluate any `vals_opt[idx].is_none()` main openings directly from the assembled device `cells`
/// buffer via batched `eng.eq` + `eng.dot_batch` (G-13: skips `ExpBlock` entries already filled by
/// `mle_cols_batch_fast` before `release_held()`).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn eval_main_opens_from_cells_missing(
    eng: &crate::gpu1to1::ak3::Eng,
    cells: &crate::gpu1to1::ak3::ScrubBuf,
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    main_opens: &[&(CommitId, Vec<E>, E)],
    vals_opt: &mut [Option<Vec<E>>],
    held: bool,
) {
    use ark_ff::Zero;
    let mut by_id: HashMap<CommitId, Vec<(usize, usize, usize)>> = HashMap::new();
    for sl in &map.main.slots {
        by_id.entry(sl.id).or_default().push((sl.slot, sl.log_size as usize, sl.offset as usize));
    }
    for cols in by_id.values_mut() {
        cols.sort_by_key(|x| x.0);
    }
    let mut groups: HashMap<(usize, Vec<[u64; 3]>), Vec<(usize, usize, usize)>> = HashMap::new();
    let mut order: Vec<(usize, Vec<[u64; 3]>)> = Vec::new();
    for (idx, &(id, pt, _)) in main_opens.iter().enumerate() {
        if vals_opt[idx].is_some() {
            continue;
        }
        let cols = by_id.get(id).unwrap_or_else(|| panic!("skel full c2p: no map slots for {id:?}"));
        vals_opt[idx] = Some(vec![E::zero(); cols.len()]);
        let n = cols[0].1;
        let key = (n, crate::gpu1to1::ak3_layer::e3s(&pt[..n]));
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        let g = groups.entry(key).or_default();
        for (pos, &(slot, log_sz, off)) in cols.iter().enumerate() {
            debug_assert_eq!(log_sz, n);
            if held && matches!(*id, CommitId::ExpBlock(..)) && slot >= 3 {
                continue;
            }
            g.push((idx, pos, off));
        }
    }
    for key in order {
        let entries = groups.remove(&key).unwrap_or_default();
        if entries.is_empty() {
            continue;
        }
        let (_n, z_e3) = key;
        let e = eng.eq(&z_e3).unwrap_or_else(|e| panic!("skel full c2p: cells eq {e:?}"));
        let ptrs: Vec<*const u64> = entries
            .iter()
            .map(|&(_, _, off)| unsafe { cells.ptr().add(off) })
            .collect();
        let got = eng.dot_batch(&e, &ptrs, 1).unwrap_or_else(|e| panic!("skel full c2p: cells dot {e:?}"));
        for ((idx, pos, _), v) in entries.into_iter().zip(got) {
            vals_opt[idx].as_mut().expect("initialized")[pos] = crate::gpu1to1::ak3_layer::to_c::<E>(v)
                .unwrap_or_else(|e| panic!("skel full c2p: cells dot decode {e}"));
        }
    }
}

/// The rows of a dropped main commitment, from the stacks (same cells as `main_commit`).
#[allow(unused_variables)]
fn restore_main_rows(
    layer: u16,
    be: Backend,
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    stacks: &Stacks,
    log_n: u32,
    com: &mut Com,
    arena: Arena,
) {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    {
        let held = crate::gpu1to1::wit_dev::held_on();
        if dev_cells_on(be, u32::from(layer)) {
            let eng = crate::gpu1to1::ak3::Eng::new().unwrap_or_else(|e| panic!("skel full c2p: engine {e:?}"));
            let mut cells = c2p_cells_dev(layer, &eng, map, stacks, log_n, arena);
            // The restore sees the same slot words as the first commit (O6).
            // SAFETY: `cells` holds 2^log_n device words and lives past the restore.
            if !test_mutant(MUT_NO_RESCATTER) {
                let d_end = main_data_end(map);
                unsafe { crate::skel::msc_route::scatter_layer_guarded(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                    .unwrap_or_else(|e| panic!("skel full c2p: {e}"));
                unsafe { crate::skel::n3_fill::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                    .unwrap_or_else(|e| panic!("skel full c2p n3_fill: {e}"));
                unsafe { crate::gpu1to1::t39b_masks::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                    .unwrap_or_else(|e| panic!("skel full c2p t39b_fill: {e}"));
                unsafe { crate::skel::x7_fill::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                    .unwrap_or_else(|e| panic!("skel full c2p x7_fill: {e}"));
                unsafe { crate::gpu1to1::ak3_v6den::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                    .unwrap_or_else(|e| panic!("skel full c2p v6den_fill: {e}"));
            }
            // The restore is the last reader: free the held witness before the rows.
            if held {
                release_held();
            }
            be.restore_dev(cells, com);
            // Exact 0xF6: the opening reads the layer's X7 and Part 13 state; dropped after it.
            if !zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
                crate::skel::msc_route::drop_layer(u32::from(layer));
            }
            crate::gpu1to1::ak3_v6den::drop_layer_fill(u32::from(layer));
            crate::skel::n3_fill::drop_layer_v7_fill(u32::from(layer));
            eng.check_scrubs().unwrap_or_else(|e| panic!("skel full c2p: cells scrub refused: {e:?}"));
            return;
        }
        // Host form: the slot words cannot be written here (device only), so a unit is refused.
        assert_eq!(
            crate::skel::msc_route::layer_units(u32::from(layer)),
            0,
            "skel full c2p: mask slot units need the device restore (host restore refused)"
        );
        struct WipeOnDrop(Vec<u64>);
        impl Drop for WipeOnDrop {
            fn drop(&mut self) {
                wipe::vec(&mut self.0); // also when the restore panics
            }
        }
        let cells = WipeOnDrop(c2p_cells(map, stacks, log_n));
        be.restore(&cells.0, com);
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    panic!("skel full c2p: restore needs the GPU backend");
}

fn main_commit(
    be: Backend,
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    stacks: &Stacks,
    log_n: u32,
    log_m: u32,
    cfg: zkml_reduction::fasr_next::c2p::pcs::CommitCfg,
    redo: bool,
    arena: Arena,
) -> Com {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if dev_cells_on(be, cfg.layer) {
        let held = crate::gpu1to1::wit_dev::held_on();
        let eng = crate::gpu1to1::ak3::Eng::new().unwrap_or_else(|e| panic!("skel full c2p: engine {e:?}"));
        crate::gpu1to1::ak3_mem::report(if redo { "c2p main redo, start" } else { "c2p main, start" });
        let layer = cfg.layer as u16;
        let mut cells = c2p_cells_dev(layer, &eng, map, stacks, log_n, arena);
        // Mask slot units registered for this layer are written on the device (no host word).
        // SAFETY: `cells` holds 2^log_n device words and lives past the commit.
        let d_end = main_data_end(map);
        let slot_n = unsafe { crate::skel::msc_route::scatter_layer_guarded(cfg.layer, cells.ptr_mut(), log_n, d_end) }
            .unwrap_or_else(|e| panic!("skel full c2p: {e}"));
        unsafe { crate::skel::n3_fill::fill_layer_main_dev(cfg.layer, cells.ptr_mut(), log_n, d_end) }
            .unwrap_or_else(|e| panic!("skel full c2p n3_fill: {e}"));
        unsafe { crate::gpu1to1::t39b_masks::fill_layer_main_dev(cfg.layer, cells.ptr_mut(), log_n, d_end) }
            .unwrap_or_else(|e| panic!("skel full c2p t39b_fill: {e}"));
        unsafe { crate::skel::x7_fill::fill_layer_main_dev(cfg.layer, cells.ptr_mut(), log_n, d_end) }
            .unwrap_or_else(|e| panic!("skel full c2p x7_fill: {e}"));
        unsafe { crate::gpu1to1::ak3_v6den::fill_layer_main_dev(cfg.layer, cells.ptr_mut(), log_n, d_end) }
            .unwrap_or_else(|e| panic!("skel full c2p v6den_fill: {e}"));
        // The redo is the last reader: free the held witness before the commit.
        if redo && held {
            release_held();
        }
        crate::gpu1to1::ak3_mem::report(if redo { "c2p main redo, cells built" } else { "c2p main, cells built" });
        // The commit consumes `cells`: its scrub zeroes the slot words with the rest.
        let com = be.commit_dev(cells, log_n, log_m, cfg);
        // The first commit keeps the units when a redo or restore follows (O6).
        let keep_fill = !test_mutant(MUT_DROP_UNITS) && !redo && (be.defer_main(log_n) || NL.with(|n| n.get()) > 1);
        crate::skel::msc_route::end_first_commit(cfg.layer, keep_fill);
        if !keep_fill {
            crate::gpu1to1::ak3_v6den::drop_layer_fill(cfg.layer);
            crate::skel::n3_fill::drop_layer_v7_fill(cfg.layer);
        }
        let _ = slot_n;
        // The cells are exp witness copies: a failed scrub refuses the proof.
        eng.check_scrubs().unwrap_or_else(|e| panic!("skel full c2p: cells scrub refused: {e:?}"));
        return com;
    }
    // The slot words are written on the device only: a host main commit refuses a unit.
    assert_eq!(
        crate::skel::msc_route::layer_units(cfg.layer),
        0,
        "skel full c2p: mask slot units need the device main commit (host main commit refused)"
    );
    let t0 = std::time::Instant::now();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if be.gpu.is_some() && !no_slots() {
        let st = stacks.borrow();
        let slots = c2p_slots(map, &st, log_n);
        if let Some(com) = be.commit_slots(&slots, log_n, log_m, cfg) {
            eprintln!("[PERF-C2P] main commit redo={redo} path=slots s={:.3}", t0.elapsed().as_secs_f64());
            return com;
        }
    }
    let mut cells = c2p_cells(map, stacks, log_n);
    let com = be.commit(&cells, log_n, log_m, cfg);
    wipe::vec(&mut cells);
    eprintln!("[PERF-C2P] main commit redo={redo} path=cells s={:.3}", t0.elapsed().as_secs_f64());
    com
}

/// Device cells: a held exp witness, or (option A) slot units with host stacks only.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn dev_cells_on(be: Backend, layer: u32) -> bool {
    crate::gpu1to1::wit_dev::held_on() || (be.gpu.is_some() && crate::skel::msc_route::layer_units(layer) > 0)
}

/// `ZKML_C2P_SLOTS=0`: the host cell array path (A/B switch, not a proof option).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn no_slots() -> bool {
    std::env::var("ZKML_C2P_SLOTS").map_or(false, |v| v == "0")
}

/// The main columns as host slots at their cell offsets, sorted (no copy).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn c2p_slots<'a>(
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    st: &'a HashMap<CommitId, (Vec<B>, usize)>,
    log_n: u32,
) -> Vec<crate::c2p_gpu::Slot<'a>> {
    use zkml_reduction::fasr_next::cast_exact::ceil_log2;
    let mut k: HashMap<CommitId, usize> = HashMap::new();
    for s in &map.main.slots {
        *k.entry(s.id).or_insert(0) += 1;
    }
    let mut v: Vec<crate::c2p_gpu::Slot<'a>> = map
        .main
        .slots
        .iter()
        .map(|s| {
            let (msg, nv) = st.get(&s.id).unwrap_or_else(|| panic!("skel full c2p: no stack {:?}", s.id));
            let n = s.log_size as usize;
            assert_eq!(*nv, n + ceil_log2(k[&s.id]), "skel full c2p: stack {:?} variables", s.id);
            assert!(s.offset + (1u64 << n) <= 1u64 << log_n, "skel full c2p: slot beyond the cells");
            crate::c2p_gpu::Slot { offset: s.offset, cells: &msg[s.slot << n..(s.slot + 1) << n] }
        })
        .collect();
    v.sort_by_key(|x| x.offset);
    v
}

/// Values of the slot columns of a device-held exp block at `pt` (`None`: not held).
#[allow(unused_variables)]
fn held_col_evals(layer: u16, id: CommitId, n: usize, slots: &[usize], pt: &[E]) -> Option<Vec<E>> {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if let CommitId::Req(h) = id {
        use crate::gpu1to1::req_dev as rd;
        if rd::is_dev(layer, h) {
            return Some(rd::mle_cols::<E>(layer, h, slots, &pt[..n]).unwrap_or_else(|e| panic!("REQDEV values: {e}")));
        }
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if id == CommitId::Smax && smax_dev_layer(layer) {
        // The held column is the only copy: its MLE at the opening point, on the device.
        assert_eq!(slots, [0], "SMAXDEV values: the Smax main id has 1 slot");
        let v = crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0), |d| d.smax_mle::<E>(&pt[..n]))
            .unwrap_or_else(|e| panic!("SMAXDEV values: {e}"));
        return Some(vec![v]);
    }
    #[cfg(feature = "cuda_kernels")]
    if let CommitId::ExpBlock(h, b) = id {
        if crate::gpu1to1::wit_dev::held_on() {
            use ark_ff::Zero;
            let ks: Vec<usize> = slots.iter().copied().filter(|&k| k < 3).collect();
            let mut got = crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0), |d| d.mle_cols_fast::<E>(h, b, &ks, pt))
                .unwrap_or_else(|e| panic!("wx exp witness: {e}"))
                .into_iter();
            return Some(slots.iter().map(|&k| if k < 3 { got.next().expect("1 value per slot") } else { E::zero() }).collect());
        }
    }
    None
}

/// SMAXDEV applies on a P2GPU device layer only: a kept layer (and the last layer
/// when the keep window is on) runs phase1_x, which needs the host Smax column.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn smax_dev_layer(layer: u16) -> bool {
    let on = crate::gpu1to1::wit_dev::held_on() && crate::gpu1to1::wit_dev::smax_dev_on();
    let dev = on && p2gpu_device_layer(layer, NL.with(|n| n.get()));
    if on && !dev {
        eprintln!("[SMAXDEV] inert on layer {layer}: host layer (last or kept), host Smax column");
    }
    dev
}

/// P2 end of a layer whose state is not kept: P4 rebuilds its exp witness, so the
/// held workspace is dead. Scrubs and frees it before the next layer's P2 installs.
#[cfg(feature = "cuda_kernels")]
pub(crate) fn p2_end_held(layer: u16, keep: bool, extra: bool) -> bool {
    if keep || extra {
        return false;
    }
    crate::gpu1to1::wit_dev::held_release_layer(u32::from(layer)).unwrap_or_else(|e| panic!("wx exp witness: {e}"))
}

#[cfg(not(feature = "cuda_kernels"))]
pub(crate) fn p2_end_held(_layer: u16, _keep: bool, _extra: bool) -> bool {
    false
}

fn release_held() {
    #[cfg(feature = "cuda_kernels")]
    crate::gpu1to1::wit_dev::held_release().unwrap_or_else(|e| panic!("wx exp witness: {e}"));
}

/// Main cells on the device: host stacks by pinned upload per slot, the
/// device-held exp columns (lo, hi, att) by device copies.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn c2p_cells_dev(
    layer: u16,
    eng: &crate::gpu1to1::ak3::Eng,
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    stacks: &Stacks,
    log_n: u32,
    arena: Arena,
) -> crate::gpu1to1::ak3::ScrubBuf {
    use zkml_reduction::fasr_next::cast_exact::ceil_log2;
    use zkml_reduction::fasr_next::field::canon;
    use rayon::prelude::*;
    let _r = crate::nvtx::range("c3.c2p.cells_dev");
    let st = stacks.borrow();
    let s = eng.stream();
    // Class::Secret, zeroed at free (R-SC3): the cells hold exp witness columns. With a device
    // arena the cast and code columns are in place already: the other slots are filled here.
    let (mut d, dev_ids) = match arena {
        Some((a, ids)) => (a, ids),
        None => (
            eng.zeroed(1usize << log_n).unwrap_or_else(|e| panic!("skel full c2p: alloc {e:?}")),
            std::collections::HashSet::new(),
        ),
    };
    let p2c_dev = crate::gpu1to1::p2c_b1::p2c_dev_on();
    if p2c_dev {
        assert!(crate::gpu1to1::p2c_b1::check_mont_repr(), "skel full c2p: unexpected Goldilocks repr");
    }
    let mut mont_err = if p2c_dev {
        Some(
            crate::gpu1to1::ak3::DevBuf::<u32>::zeroed_on(1, crate::gpu1to1::ak3::Class::Secret, s)
                .unwrap_or_else(|e| panic!("skel full c2p: mont err alloc {e:?}")),
        )
    } else {
        None
    };
    s.sync("skel full c2p: alloc").unwrap_or_else(|e| panic!("{e:?}"));
    let mut k: HashMap<CommitId, usize> = HashMap::new();
    for sl in &map.main.slots {
        *k.entry(sl.id).or_insert(0) += 1;
    }
    // 1 buffer at its final capacity: a growing resize would free it unwiped.
    let cap = if p2c_dev { 0 } else { map.main.slots.iter().map(|sl| 1usize << sl.log_size).max().unwrap_or(0) };
    let mut tmp = Staging(Vec::with_capacity(cap));
    let mut host_runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut exp: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    // No held witness (option A): every exp column comes from its host stack.
    let held = crate::gpu1to1::wit_dev::held_on();
    for sl in &map.main.slots {
        let n = 1usize << sl.log_size;
        let off = sl.offset as usize;
        assert!(off + n <= 1usize << log_n, "skel full c2p: slot beyond the cells");
        if let (true, CommitId::ExpBlock(h, b)) = (held, sl.id) {
            if sl.slot < 3 {
                exp.push((h, b, sl.slot, off, n));
            }
            continue;
        }
        if let CommitId::Req(h) = sl.id {
            use crate::gpu1to1::req_dev as rd;
            if rd::is_dev(layer, h) {
                let l = layer;
                // Device-held requant head (REQDEV): a device copy, no host stack.
                // SAFETY: the slot lies inside the buffer (asserted) and holds the head's cells.
                let got = unsafe { rd::copy_slot(l, h, sl.slot, d.ptr_mut().add(off)) }
                    .unwrap_or_else(|e| panic!("REQDEV cells: {e}"));
                assert_eq!(got, n, "skel full c2p: requant head {h} size");
                continue;
            }
        }
        if sl.id == CommitId::Smax && smax_dev_layer(layer) {
            // Device smax column (SMAXDEV): a device copy, no host stack and no fallback.
            // SAFETY: the slot lies inside the buffer (asserted) and holds the column's cells.
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0), |e| unsafe { e.copy_smax_to(d.ptr_mut().add(off), n) })
                .unwrap_or_else(|e| panic!("SMAXDEV cells: layer {layer}: {e} (refused, no host fallback)"));
            eprintln!("[SMAXDEV] device smax column copied layer={layer} cells={n}");
            continue;
        }
        if dev_ids.contains(&sl.id) {
            continue;
        }
        let (msg, nv) = st.get(&sl.id).unwrap_or_else(|| panic!("skel full c2p: no stack {:?}", sl.id));
        assert_eq!(*nv, sl.log_size as usize + ceil_log2(k[&sl.id]), "skel full c2p: stack {:?} variables", sl.id);
        let col = &msg[sl.slot << sl.log_size..(sl.slot + 1) << sl.log_size];
        if p2c_dev {
            host_runs.push((off, col.as_ptr() as usize, n));
            continue;
        }
        tmp.0.resize(n, 0);
        tmp.0.par_chunks_mut(1 << 16).zip(col.par_chunks(1 << 16)).for_each(|(o, c)| {
            for (x, v) in o.iter_mut().zip(c) {
                *x = canon(*v);
            }
        });
        // SAFETY: the slot lies inside the buffer (asserted); `tmp` holds `n` words.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                d.ptr_mut().add(off) as *mut std::ffi::c_void,
                tmp.0.as_ptr() as *const std::ffi::c_void,
                8 * n,
                s.raw(),
                1,
            )
        };
        assert_eq!(rc, 0, "skel full c2p: slot upload rc {rc}");
    }
    if let Some(err_dev) = mont_err.as_mut() {
        let merged = crate::gpu1to1::p2c_b1::coalesce_runs(&host_runs);
        if !merged.is_empty() {
            let _r_up = crate::nvtx::range("p2cb1.cells_h2d_mont");
            for &(off, src_addr, total_n) in &merged {
                // SAFETY: each coalesced run is a contiguous subslice of a live `st` message
                // (`st` is borrowed across this loop), and `[off..off+total_n]` lies inside `d`.
                let rc = unsafe {
                    crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                        d.ptr_mut().add(off) as *mut std::ffi::c_void,
                        src_addr as *const std::ffi::c_void,
                        8 * total_n,
                        s.raw(),
                        1,
                    )
                };
                assert_eq!(rc, 0, "skel full c2p: mont slot upload rc {rc}");
            }
            // `zkml_xfer_h2d` uses legacy stream 0 `cudaMemcpy` (async for small H2D
            // and unsynchronized with non-blocking `eng.stream()`). Sync device before
            // launching in-place `mont_to_canon_inplace` on `eng.stream()`.
            let drc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
            assert_eq!(drc, 0, "skel full c2p: device sync before mont_to_canon rc {drc}");
            for (off, _, total_n) in merged {
                crate::gpu1to1::p2c_b1::mont_to_canon_inplace(eng, &mut d, off, total_n, err_dev).unwrap_or_else(|e| {
                    panic!("{}", crate::gpu1to1::p2c_b1::refusal_text_at(zkml_reduction::privacy_profile::active(), "mont_to_canon", &e))
                });
            }
        }
    }
    let (chunk, loaded) = crate::gpu1to1::wit_dev::with_held_keyed(
        crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0),
        |e| Ok(e.kat_chunk_info()),
    )
    .ok()
    .flatten()
    .unwrap_or((8, None));
    exp.sort_by_key(|&(h, b, kk, off, n)| {
        let c = h / chunk.max(1);
        let pri = if loaded == Some(c) { 0usize } else { 1 + c };
        (pri, h, b, kk, off, n)
    });
    for (h, b, kk, off, n) in exp {
        // SAFETY: the slot lies inside the buffer (asserted) and holds the block's cells.
        let got = crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0), |e| unsafe { e.copy_to(h, b, kk, d.ptr_mut().add(off)) })
            .unwrap_or_else(|e| panic!("wx exp witness: {e}"));
        assert_eq!(got, n, "skel full c2p: exp block ({h}, {b}) size");
    }
    s.sync("skel full c2p: cells").unwrap_or_else(|e| panic!("{e:?}"));
    if let Some(err_dev) = mont_err.as_ref() {
        let e = err_dev.download_on(s).unwrap_or_else(|e| panic!("skel full c2p: mont err read {e:?}")); // D2H-SITE p2cb1_mont_err
        let code = e.first().copied().unwrap_or(1);
        if code != 0 {
            panic!("{}", crate::gpu1to1::p2c_b1::mont_err_text_at(zkml_reduction::privacy_profile::active(), code));
        }
    }
    #[cfg(feature = "fx0b_mutant")]
    fx0b_smax_plus_1(layer, map, &st, &mut d, eng);
    d
}

/// F-X0b mutant (test-only feature): the last layer's Smax cell 0 is +1 in every
/// main fill, so the commit, the restore and the opening hold the same forged cell.
#[cfg(feature = "fx0b_mutant")]
fn fx0b_smax_plus_1(
    layer: u16,
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    st: &HashMap<CommitId, (Vec<B>, usize)>,
    d: &mut crate::gpu1to1::ak3::ScrubBuf,
    eng: &crate::gpu1to1::ak3::Eng,
) {
    if layer != 15 || !zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
        return;
    }
    let sl = map.main.slots.iter().find(|sl| sl.id == CommitId::Smax && sl.slot == 0).expect("fx0b: no Smax slot");
    let (msg, _) = st.get(&CommitId::Smax).expect("fx0b: no host Smax stack on the last layer");
    let v = zkml_reduction::fasr_next::field::canon(msg[0]);
    let w = if v == 0xFFFF_FFFF_0000_0000 { 0 } else { v + 1 };
    let s = eng.stream();
    // SAFETY: the slot lies inside the buffer (asserted by the caller); 1 word is copied.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
            d.ptr_mut().add(sl.offset as usize) as *mut std::ffi::c_void,
            &w as *const u64 as *const std::ffi::c_void,
            8,
            s.raw(),
            1,
        )
    };
    assert_eq!(rc, 0, "fx0b: Smax cell upload rc {rc}");
    s.sync("fx0b: Smax cell").unwrap_or_else(|e| panic!("{e:?}"));
    eprintln!("[FX0B] mutant: layer {layer} Smax cell 0 changed by +1");
}

/// Main cells from the stack messages: each column at its slot (`map`).
fn c2p_cells(map: &zkml_reduction::skel::c2p_map::LayerMap, stacks: &Stacks, log_n: u32) -> Vec<u64> {
    use zkml_reduction::fasr_next::cast_exact::ceil_log2;
    use zkml_reduction::fasr_next::field::canon;
    use rayon::prelude::*;
    let _r = crate::nvtx::range("c3.c2p.cells");
    let st = stacks.borrow();
    let mut k: HashMap<CommitId, usize> = HashMap::new();
    for s in &map.main.slots {
        *k.entry(s.id).or_insert(0) += 1;
    }
    // (cell offset, source column), sorted so the cell ranges split apart.
    let mut src: Vec<(usize, &[B])> = map
        .main
        .slots
        .iter()
        .map(|s| {
            let (msg, nv) = st.get(&s.id).unwrap_or_else(|| panic!("skel full c2p: no stack {:?}", s.id));
            let n = s.log_size as usize;
            assert_eq!(*nv, n + ceil_log2(k[&s.id]), "skel full c2p: stack {:?} variables", s.id);
            (s.offset as usize, &msg[s.slot << n..(s.slot + 1) << n])
        })
        .collect();
    src.sort_by_key(|x| x.0);
    let mut cells = vec![0u64; 1usize << log_n];
    let mut parts: Vec<(&mut [u64], &[B])> = Vec::with_capacity(src.len());
    let (mut rest, mut at) = (&mut cells[..], 0usize);
    for (off, col) in src {
        assert!(off >= at, "skel full c2p: main slots overlap");
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(off - at);
        let (dst, tail) = tail.split_at_mut(col.len());
        parts.push((dst, col));
        (rest, at) = (tail, off + col.len());
    }
    parts.into_par_iter().for_each(|(dst, col)| {
        dst.par_chunks_mut(1 << 16).zip(col.par_chunks(1 << 16)).for_each(|(d, c)| {
            for (x, v) in d.iter_mut().zip(c) {
                *x = canon(*v);
            }
        })
    });
    cells
}

/// `eq(r, x)` for every `x` (bit j of x = var j).
fn eq_tab(r: &[E]) -> Vec<E> {
    use ark_ff::{One, Zero};
    let mut t = vec![E::one()];
    for &rj in r {
        let m = t.len();
        t.resize(2 * m, E::zero());
        for x in 0..m {
            let hi = t[x] * rj;
            t[x + m] = hi;
            t[x] -= hi;
        }
    }
    t
}

/// The values of columns `slots` of a stack at `r_x` (each column's MLE, bit j =
/// var j): eq split in 2 halves, base-by-extension products, in parallel.
fn col_evals(msg: &[B], n: usize, slots: &[usize], r_x: &[E]) -> Vec<E> {
    use ark_ff::BigInt;
    use rayon::prelude::*;
    use zkml_reduction::fasr_next::field::ChallengeField;
    const P: u128 = 0xFFFF_FFFF_0000_0001;
    const M: u128 = u64::MAX as u128;
    let lo = n / 2;
    let (el, eh) = (eq_tab(&r_x[..lo]), eq_tab(&r_x[lo..n]));
    // Montgomery words of the eq coordinates (a missing coordinate is 0).
    let raw: Vec<[u64; 3]> = el
        .iter()
        .map(|e| {
            let c = e.coords();
            std::array::from_fn(|i| c.get(i).map_or(0, |x| x.0 .0[0]))
        })
        .collect();
    // R^-1 as a field element: a word w read as Montgomery is w R^-1.
    let rinv = B::new_unchecked(BigInt([1]));
    // sum_x raw_a[x] raw_b[x] = R^2 sum a b (mod p); lazy: 128-bit lanes, 1 reduction per row.
    let red = |lo: u128, hi: u128| -> B {
        let t = (lo % P + (hi % P) * 0xFFFF_FFFFu128) % P;
        B::new_unchecked(BigInt([t as u64])) * rinv
    };
    slots
        .par_iter()
        .map(|&slot| {
            let col = &msg[slot << n..(slot + 1) << n];
            col.par_chunks(1 << lo)
                .zip(eh.par_iter())
                .map(|(row, &w)| {
                    let (mut sl, mut sh) = ([0u128; 3], [0u128; 3]);
                    for (v, e) in row.iter().zip(&raw) {
                        let v = v.0 .0[0] as u128;
                        for c in 0..3 {
                            let p = v * e[c] as u128;
                            sl[c] += p & M;
                            sh[c] += p >> 64;
                        }
                    }
                    let co: Vec<B> = (0..E::DEGREE).map(|c| red(sl[c], sh[c])).collect();
                    E::from_coords(&co).expect("DEGREE coordinates") * w
                })
                .sum::<E>()
        })
        .collect()
}

/// What the chain `C` saw after P2, in order (the replay reads it back).
enum Ev {
    Sync([u8; 32]),
    Begin,
    Cast(usize, CastClaim<E>),
    Req(usize, CastClaim<E>),
    Exp(usize, CastClaim<E>),
    /// Layer `L - 1` at exact `0xF6`: the Mode T group statement and certificate.
    N3Group(Box<(zkml_reduction::fasr_next::n3_slot0::mode_t::N3ModeTStmt, zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof)>),
    /// Any layer `0..L` at `0xF7`: both Mode T v2 site statements and certificates (`X3` then `X2`).
    N3V2Layer(Box<(
        zkml_reduction::fasr_next::n3_slot0::mode_t_v2::N3ModeTV2Stmt,
        zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
        zkml_reduction::fasr_next::n3_slot0::mode_t_v2::N3ModeTV2Stmt,
        zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
    )>),
}

/// Secret host state of a layer: zeroed in place before its free (R-SC3).
trait Secret {
    fn scrub(&mut self);
    /// Every secret word is 0 (the debug read-back after `scrub`).
    fn is_zero(&self) -> bool;
}

impl<T: Secret + Send> Secret for [T] {
    fn scrub(&mut self) {
        use rayon::prelude::*;
        // The elements run in parallel (the same words are zeroed, each by its own scrub).
        self.par_iter_mut().for_each(|x| x.scrub());
    }
    fn is_zero(&self) -> bool {
        self.iter().all(T::is_zero)
    }
}

impl Secret for LayerStmt {
    // Public data (the statement): nothing to zero.
    fn scrub(&mut self) {}
    fn is_zero(&self) -> bool {
        true
    }
}

impl Secret for CastWitness {
    fn scrub(&mut self) {
        wipe::vec(&mut self.w);
        wipe::vec(&mut self.codes);
        if let Some(v) = self.leg_codes.as_mut() {
            wipe::vec(v);
        }
    }
    fn is_zero(&self) -> bool {
        wipe::zero(&self.w) && wipe::zero(&self.codes) && self.leg_codes.as_ref().map_or(true, |v| wipe::zero(v))
    }
}

impl Secret for ReqWitness {
    fn scrub(&mut self) {
        self.cols.iter_mut().for_each(wipe::vec);
        wipe::vec(&mut self.d);
    }
    fn is_zero(&self) -> bool {
        self.cols.iter().all(|c| wipe::zero(c)) && wipe::zero(&self.d)
    }
}

impl Secret for ExpWitness {
    fn scrub(&mut self) {
        // Every vector of every head and block in 2 flat lists (by word type), zeroed in parallel.
        let (mut ints, mut fes): (Vec<&mut Vec<u64>>, Vec<&mut Vec<B>>) = (Vec::new(), Vec::new());
        for h in &mut self.heads {
            fes.push(&mut h.smax);
            for b in &mut h.blocks {
                ints.extend([&mut b.lo, &mut b.hi, &mut b.att]);
                fes.push(&mut b.a);
                fes.push(&mut b.bz);
            }
        }
        rayon::join(|| wipe::vecs(&mut ints), || wipe::vecs(&mut fes));
    }
    fn is_zero(&self) -> bool {
        self.heads.iter().all(|h| {
            wipe::zero(&h.smax)
                && h.blocks.iter().all(|b| {
                    wipe::zero(&b.lo) && wipe::zero(&b.hi) && wipe::zero(&b.att) && wipe::zero(&b.a) && wipe::zero(&b.bz)
                })
        })
    }
}

impl Secret for harness::B1Sim {
    fn scrub(&mut self) {
        let c = &mut self.cols;
        for v in [&mut c.w, &mut c.oh, &mut c.sig, &mut c.v, &mut c.t, &mut c.l0, &mut c.l1, &mut c.l2, &mut c.p_hi, &mut c.p_lo] {
            wipe::vec(v);
        }
        let k = &mut self.cc;
        wipe::vec(&mut k.lo);
        wipe::vec(&mut k.hi);
        wipe::vec(&mut k.g1);
        wipe::vec(&mut k.g2);
        k.ell.iter_mut().for_each(wipe::vec);
    }
    fn is_zero(&self) -> bool {
        let c = &self.cols;
        [&c.w, &c.oh, &c.sig, &c.v, &c.t, &c.l0, &c.l1, &c.l2, &c.p_hi, &c.p_lo].iter().all(|v| wipe::zero(v))
            && wipe::zero(&self.cc.lo)
            && wipe::zero(&self.cc.hi)
            && wipe::zero(&self.cc.g1)
            && wipe::zero(&self.cc.g2)
            && self.cc.ell.iter().all(|v| wipe::zero(v))
    }
}

/// The form B1 witness of a kept layer (version 4): the thread-local of the
/// harness holds only the last build's, so a kept layer carries its own and
/// puts it back on its P4 entry. Dropping it scrubs it.
#[derive(Default)]
struct KeptB1(Option<harness::B1Sim>);

impl KeptB1 {
    /// Take the thread's witness (after the layer's P2 commit).
    fn from_thread() -> Self {
        KeptB1(harness::take_b1_sim())
    }

    /// Make the layer's witness the thread's (P4 entry of a kept layer).
    fn restore(&mut self) {
        if let Some(s) = self.0.take() {
            harness::set_b1_sim(Some(s));
        }
    }
}

impl Drop for KeptB1 {
    fn drop(&mut self) {
        // Release: the field drops of B1Cols, B1Wit and CastCols scrub (once).
        // Debug: scrub first to read the words back.
        if let Some(mut s) = self.0.take() {
            if cfg!(debug_assertions) {
                s.scrub();
                wipe::CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if !s.is_zero() {
                    wipe::DIRTY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }
}

/// The committed messages and the C2' cells of an oracle, zeroed in parallel (the same words as before).
fn scrub_oracle(o: &mut harness::Oracle) {
    let mut all: Vec<&mut Vec<B>> = o.msgs.values_mut().map(|(m, _)| m).chain(o.multi.values_mut()).collect();
    wipe::vecs(&mut all);
}

/// The hook's copies of the stack messages, zeroed in parallel.
fn scrub_stacks(st: &mut std::collections::HashMap<CommitId, (Vec<B>, usize)>) {
    let mut all: Vec<&mut Vec<B>> = st.values_mut().map(|(m, _)| m).collect();
    wipe::vecs(&mut all);
}

impl Secret for Phase1 {
    // The stack messages and C2' cells; limbs, legs and M_R are private to
    // the harness (requests row "C4 s1 scrub": Phase1::scrub).
    fn scrub(&mut self) {
        scrub_oracle(&mut self.oracle);
    }
    fn is_zero(&self) -> bool {
        self.oracle.msgs.values().all(|(m, _)| wipe::zero(m)) && self.oracle.multi.values().all(|m| wipe::zero(m))
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
impl Secret for crate::gpu1to1::ak3::Eng {
    // Device scratch: the engine's own drop scrubs it on its stream.
    fn scrub(&mut self) {}
    fn is_zero(&self) -> bool {
        true
    }
}

/// Volatile zeroing of host words, in parallel for large buffers.
mod wipe {
    use std::sync::atomic::{compiler_fence, AtomicU64, Ordering};

    /// Debug read-backs made after a scrub, and how many found a nonzero word.
    pub(super) static CHECKED: AtomicU64 = AtomicU64::new(0);
    pub(super) static DIRTY: AtomicU64 = AtomicU64::new(0);

    const CHUNK: usize = 1 << 20;

    /// Zero the initialised words [0, len) that are nonzero (a zero read of a
    /// never-touched page makes no COW fault), and write zeros to the spare
    /// capacity [len, cap), which may be uninitialised and is never read.
    pub(super) fn vec<T: Copy>(v: &mut Vec<T>) {
        assert_eq!(std::mem::size_of::<T>(), 8, "wipe: 8-byte words only");
        let (p, n, len) = (v.as_mut_ptr() as usize, v.capacity(), v.len());
        let run = |a: usize, b: usize| {
            for i in a..b {
                // SAFETY: `i < capacity`; plain integer words, mapped memory.
                // Reads stay below `len` (initialised); spare words are only written.
                unsafe {
                    let w = (p as *mut u64).add(i);
                    if i >= len || std::ptr::read_volatile(w) != 0 {
                        std::ptr::write_volatile(w, 0);
                    }
                }
            }
        };
        if n >= 2 * CHUNK {
            use rayon::prelude::*;
            (0..n.div_ceil(CHUNK)).into_par_iter().for_each(|c| run(c * CHUNK, ((c + 1) * CHUNK).min(n)));
        } else {
            run(0, n);
        }
        compiler_fence(Ordering::SeqCst);
    }

    /// `vec` over many vectors at once: the vectors run in parallel, each by `vec` (the same words are zeroed;
    /// the vectors of one owner no longer wait for each other, and the serial path of the small ones runs wide).
    pub(super) fn vecs<T: Copy + Send>(vs: &mut [&mut Vec<T>]) {
        use rayon::prelude::*;
        vs.par_iter_mut().for_each(|v| vec(v));
    }

    /// The initialised words of `v` read back as 0.
    pub(super) fn zero<T: Copy>(v: &[T]) -> bool {
        // SAFETY: 8-byte plain words (checked by `vec` on the same types).
        v.iter().all(|x| unsafe { std::ptr::read_volatile(x as *const T as *const u64) } == 0)
    }
}

/// A boxed value lent to the staged prover as `&'static` and freed when the
/// layer's state drops; every borrower of it must be gone by then. The drop
/// zeroes its secret words first (also on a panic unwind).
struct Lent<T: ?Sized + Secret>(std::ptr::NonNull<T>);

impl<T: ?Sized + Secret> Lent<T> {
    fn new(b: Box<T>) -> Self {
        Lent(std::ptr::NonNull::from(Box::leak(b)))
    }

    /// SAFETY: the reference must not outlive `self`.
    unsafe fn get(&self) -> &'static T {

        unsafe { &*self.0.as_ptr() }
    }

    /// SAFETY: as `get`, and at most 1 live reference at a time.
    unsafe fn get_mut(&mut self) -> &'static mut T {
        // SAFETY: as `get`; uniqueness is the caller's rule.
        unsafe { &mut *self.0.as_ptr() }
    }
}

impl<T: ?Sized + Secret> Drop for Lent<T> {
    fn drop(&mut self) {

        let v = unsafe { &mut *self.0.as_ptr() };
        if !mut_no_lent_scrub() {
            v.scrub();
        }
        if cfg!(debug_assertions) {
            wipe::CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !v.is_zero() {
                wipe::DIRTY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // SAFETY: as above; `v` is not used after.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) }
    }
}

/// The owners of what the staged prover borrows for the layer.
struct Lents {
    st: Lent<LayerStmt>,
    ph: Lent<Phase1>,
    wits: Lent<[CastWitness]>,
    rws: Lent<[ReqWitness]>,
    ew: Lent<ExpWitness>,
    /// Last: the layer's B1 witness is zeroed after the borrowers are gone.
    #[allow(dead_code)]
    b1_hold: Option<B1Hold>,
    /// The layer's device requant witness (REQDEV), freed with the layer.
    #[allow(dead_code)]
    req_hold: Option<ReqHold>,
    /// The skip path's device columns of this layer go with its state (no host B1 state to hold).
    #[allow(dead_code)]
    b1_dev_hold: Option<B1DevHold>,
}

/// Frees the layer's device requant witness (`ZKML_REQDEV`) when the build or
/// the layer state drops, also on an unwind; a failed scrub counts as dirty.
struct ReqHold(u16, u64);

impl ReqHold {
    /// Deterministic normal-exit scrub release: returns any scrub failure to abort the layer.
    fn finish(self) -> Result<(), String> {
        let (layer, inst_id) = (self.0, self.1);
        std::mem::forget(self);
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        {
            crate::gpu1to1::req_dev::release_gen(layer, inst_id)
        }
        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        {
            let _ = (layer, inst_id);
            Ok(())
        }
    }
}

impl Drop for ReqHold {
    fn drop(&mut self) {
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        if let Err(e) = crate::gpu1to1::req_dev::release_gen(self.0, self.1) {
            eprintln!("[REQDEV] release of layer {}: {e}", self.0);
            wipe::DIRTY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !std::thread::panicking() {
                panic!("[REQDEV] scrub failed on layer {}: {e}", self.0);
            }
        }
    }
}

/// Cast witnesses of a build before they are lent.
struct WitsHold(Vec<CastWitness>);

impl Drop for WitsHold {
    fn drop(&mut self) {
        self.0.scrub();
        debug_assert!(self.0.is_zero(), "a cast witness read back nonzero after its scrub");
    }
}

/// Owner of the layer's form B1 witness (`B1_SIM`, `B1_STAGED`): zeroes it
/// when the build or the layer state drops, also on a panic unwind. Builds
/// and layer states nest, so the live witness is always the dropper's.
/// Drops the layer's stashed device B1 columns with its state (the skip path has no `B1Hold`).
struct B1DevHold(u16, u64);

impl Drop for B1DevHold {
    fn drop(&mut self) {
        #[cfg(feature = "cuda_kernels")]
        crate::gpu1to1::witdev::forget_epoch(self.0, self.1);
    }
}

struct B1Hold(u16, u64);

impl Drop for B1Hold {
    fn drop(&mut self) {
        eprintln!("[V4STAGE] b1 hold drop layer {}", self.0);
        harness::clear_b1_sim();
        *B1_STAGED.lock().unwrap_or_else(|e| e.into_inner()) = None;
        #[cfg(feature = "cuda_kernels")]
        crate::gpu1to1::witdev::forget_epoch(self.0, self.1);
    }
}

/// 1 layer's prover state. Fields drop in order: the borrowers (`lp`, `ph`)
/// before the AK3 engine and the owners (`lent`), so nothing dangles.
struct FullP {
    lp: Option<Lp>,
    ph: Option<&'static mut Phase1>,
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    eng: Option<Lent<crate::gpu1to1::ak3::Eng>>,
    st: &'static LayerStmt,
    wits: &'static [CastWitness],
    rws: &'static [ReqWitness],
    ew: &'static ExpWitness,
    roots: Vec<(u32, Root)>,
    denoms: Vec<Vec<Vec<u64>>>,
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    v6_den_state: Option<crate::den_slots::LayerDenState>,
    chain: SharedChain,
    c_p2: Blake3Chain,
    events: Vec<Ev>,
    states: States,
    c2p: Option<C2pP>,
    hooks: Hooks,
    b1: KeptB1,
    #[allow(dead_code)] // held only to drop last
    lent: Lents,
}

/// What a layer keeps from its P2 to its P4 when its state is dropped in
/// between (every layer but the last of P2): no witness, no stack.
struct P2Rec {
    layer: u16,
    roots: Vec<(u32, Root)>,
    denoms: Vec<Vec<Vec<u64>>>,
    /// C2': the main root and shape (the opening redoes the commitment).
    main: Option<([u8; 32], u32, u32)>,
    c_p2: Blake3Chain,
}

thread_local! {
    /// The layer in progress, or the last P2 layer kept for its P4.
    static FP: RefCell<Option<FullP>> = const { RefCell::new(None) };
    /// Layer states kept from P2 to their P4 (`ZKML_C4_KEEP` layers below the last).
    static KEPT: RefCell<KeptSet<FullP>> = const { RefCell::new(KeptSet(Vec::new())) };
    /// The keep plan of this proof, fixed at the P2 commit of layer 0.
    static PLAN: std::cell::Cell<Option<KeepPlan>> = const { std::cell::Cell::new(None) };

    static RSS0: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    /// P2 records of the dropped layers.
    static RECS: RefCell<Vec<P2Rec>> = const { RefCell::new(Vec::new()) };
    /// Layers of the proof (`p_begin`); 0 = not begun (1-layer callers).
    static NL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The new arguments' messages from the AK3 device prover: the default in a
/// `cuda_kernels` + `field_k3` build; `ZKML_C3_DEV=0` picks the host harness.
const DEV_VAR: &str = "ZKML_C3_DEV";

fn dev_on() -> bool {
    if cfg!(all(feature = "cuda_kernels", feature = "field_k3")) {
        zkml_reduction::runtime::flag_default_on(DEV_VAR)
    } else {
        zkml_reduction::runtime::flag(DEV_VAR)
    }
}

/// `ZKML_V4STAGE`: the version-4 staging of form B1 and the MLP-half sites
/// without the host work the AK3 device prover redoes or never reads (same
/// proof bytes). Only with the device prover on.
fn v4stage_on() -> bool {
    dev_on() && zkml_reduction::runtime::flag_default_on("ZKML_V4STAGE")
}

/// The staged prover: D2's host harness or its AK3 device twin (same bytes).
enum Lp {
    Host(LayerP<'static, E>),
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    Dev(crate::gpu1to1::ak3_layer::LayerPDev<'static, E>),
}

impl Lp {
    #[allow(clippy::too_many_arguments)]
    fn begin(
        st: &'static LayerStmt,
        ph: &'static mut Phase1,
        wits: &'static [CastWitness],
        rws: &'static [ReqWitness],
        ew: &'static ExpWitness,
        ch: &mut SharedChain,
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))] slot: &mut Option<Lent<crate::gpu1to1::ak3::Eng>>,
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))] v6_den_state: Option<crate::den_slots::LayerDenState>,
    ) -> Lp {
        if !dev_on() {
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            drop(v6_den_state);
            return Lp::Host(LayerP::begin(st, ph, wits, rws, Some(ew), Cheat::default(), ch));
        }
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        {
            use crate::gpu1to1::ak3::Eng;
            // 1 engine per layer, owned by the layer state and dropped after `finish`.
            let own = slot.insert(Lent::new(Box::new(Eng::new().expect("skel full: AK3 engine"))));
            // SAFETY: the engine outlives `lp`: FullP drops `lp` before `eng`.
            let eng: &'static mut Eng = unsafe { own.get_mut() };
            eprintln!("[SKEL] full layer: new-argument messages from the AK3 device prover");
            let mut lp = crate::gpu1to1::ak3_layer::LayerPDev::begin(eng, st, ph, wits, rws, Some(ew), Cheat::default(), ch)
                .unwrap_or_else(|e| panic!("skel full: the AK3 device prover refused the proof: {e}"));
            if zkml_verifier::fasr_next::is_v6zk(st.version) {
                let ds = v6_den_state
                    .expect("skel full 0xF6: packed LayerDenState missing at Lp::begin");
                let seed = crate::skel::attempt::seed()
                    .unwrap_or_else(|e| panic!("skel full 0xF6: attempt seed {e}"));
                lp.init_v6_layer_den_and_masks(ds, seed)
                    .unwrap_or_else(|e| panic!("skel full 0xF6: init den/masks refused: {e}"));
                lp.attach_v6_split_secrets(seed)
                    .unwrap_or_else(|e| panic!("skel full 0xF6: D29 split secrets refused: {e}"));
                lp.t39b_prologue(seed, ch).unwrap_or_else(|e| panic!("skel full 0xF6: T39b prologue refused: {e}"));
            }
            Lp::Dev(lp)
        }
        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        panic!("{DEV_VAR}=1 needs a cuda_kernels + field_k3 build")
    }

    fn cast(&mut self, i: usize, cl: &CastClaim<E>, ch: &mut SharedChain) -> EvalClaim<E> {
        match self {
            Lp::Host(l) => l.cast(i, cl, ch),
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            Lp::Dev(l) => l.cast(i, cl, ch).unwrap_or_else(|e| panic!("skel full: the AK3 device prover refused the proof: {e}")),
        }
    }

    fn req(&mut self, h: usize, cl: &CastClaim<E>, ch: &mut SharedChain) -> EvalClaim<E> {
        match self {
            Lp::Host(l) => l.req(h, cl, ch),
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            Lp::Dev(l) => l.req(h, cl, ch).unwrap_or_else(|e| panic!("skel full: the AK3 device prover refused the proof: {e}")),
        }
    }

    fn exp_head(
        &mut self,
        h: usize,
        cl: &CastClaim<E>,
        ch: &mut SharedChain,
        after: &mut dyn FnMut(usize, &EvalClaim<E>, &mut dyn FsChain),
    ) {
        match self {
            Lp::Host(l) => l.exp_head(h, cl, ch, after),
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            Lp::Dev(l) => l.exp_head(h, cl, ch, after).unwrap_or_else(|e| panic!("skel full: the AK3 device prover refused the proof: {e}")),
        }
    }

    /// `main_root`: the layer's C2' main root, for the exact `0xF6` layer-end DB closing.
    fn finish(self, ch: &mut SharedChain, main_root: Option<[u8; 32]>) -> LayerProof<E> {
        match self {
            Lp::Host(l) => l.finish(ch),
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            Lp::Dev(mut l) => {
                if let Some(r) = main_root {
                    l.set_v6_main_root(r);
                }
                l.finish(ch).unwrap_or_else(|e| panic!("skel full: the AK3 device prover refused the proof: {e}"))
            }
        }
    }
}

/// Finished layer sections, in the order they finished (P4: `L-1 .. 0`).
static SECTIONS: Mutex<Vec<(u16, FullSection)>> = Mutex::new(Vec::new());

/// Per-layer L6 FULL-unit `mu_t`s captured in [`finish_layer`] before `drop_layer` resets `p13_route`.
/// Empty off the live form (0 wire bytes added).
static FULL_MU_TS: Mutex<std::collections::BTreeMap<u32, zkml_reduction::skel::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Exact `0xF6`: the container-9 bytes (with trailer) of this proof, built once while the layer
/// stores are live ([`stage_v6_container`]). Public proof bytes only; the sequence's
/// [`ProofGuard`] scrubs the stores before the file is written.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
static V6_CONTAINER: Mutex<Option<Vec<u8>>> = Mutex::new(None);

/// Exact `0xF6`: the container-9 bytes could not be built before the sequence scrub.
pub const NAME_F6_CONTAINER9_STAGE: &str = "t39b container 9 not built before the sequence scrub";

/// Exact `0xF6`: build and keep the container-9 bytes before the sequence scrub. Inert at every
/// other byte. A build that fails is named here; the writer then refuses as before.
pub fn stage_v6_container() {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if sk::stages().full && zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) && section_bytes().is_none() {
        zkml_reduction::fasr_next::t39b_specs::note_refusal(NAME_F6_CONTAINER9_STAGE);
    }
}

/// Multi-layer section version (1 layer keeps its version 3 to 6).
pub use fl::FULL_VERSION_MULTI;

/// Section bytes with trailer: 1 layer as before; `L > 1` layers as
/// `u32 7 ++ vec of (u32 layer ++ put_full)` in layer order. `None` unless
/// every layer of the proof finished.
fn sections_bytes(secs: &[(u16, FullSection)]) -> Option<Vec<u8>> {
    let nl = NL.with(|n| n.get()).max(1);
    if secs.len() != nl {
        return None;
    }
    if zkml_verifier::fasr_next::base_version(sk::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
        return container_8(secs);
    }
    if nl == 1 {
        return (secs[0].0 == 0).then(|| fl::full_section_bytes(&secs[0].1));
    }
    let mut v: Vec<&(u16, FullSection)> = secs.iter().collect();
    v.sort_by_key(|x| x.0);
    if v.iter().enumerate().any(|(l, x)| usize::from(x.0) != l) {
        return None;
    }
    let mut w = Vec::new();
    zkml_verifier::wire::put_u32(&mut w, FULL_VERSION_MULTI);
    zkml_verifier::wire::put_len(&mut w, v.len());
    for (l, s) in v {
        zkml_verifier::wire::put_u32(&mut w, u32::from(*l));
        let at = w.len();
        fl::put_full(&mut w, s);
        // Tamper offsets per layer, from the start of the multi section.
        if let Some(m) = fl::section_map(s) {
            let o: Vec<String> = m.iter().map(|(k, x)| format!("{k}={}", at + x)).collect();
            eprintln!("[SKEL] multi section map layer {l} (offsets from the section start): {}", o.join(" "));
        }
    }
    let n = w.len() as u64;
    w.extend_from_slice(&n.to_le_bytes());
    w.extend_from_slice(&zkml_reduction::skel::MAGIC);
    Some(w)
}

/// Statement version 4: container 8 (11.7 (b)) of every layer section and the
/// proof-end of `v4::end`, with the trailer. `None` until `O_end` ran.
fn container_8(secs: &[(u16, FullSection)]) -> Option<Vec<u8>> {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
        if let Some(b) = V6_CONTAINER.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return Some(b);
        }
    }
    let (mr, br, wire) = crate::skel::v4::end::out_parts()?;
    let mut v: Vec<&(u16, FullSection)> = secs.iter().collect();
    v.sort_by_key(|x| x.0);
    if v.iter().enumerate().any(|(l, x)| usize::from(x.0) != l) {
        return None;
    }
    let es: Vec<&FullSection> = v.iter().map(|x| &x.1).collect();
    // Mode 7: the O_end mask root follows the boundary root (decoded iff the statement is mode 7).
    let mask = crate::skel::v4::end::out_mask_root();
    let live_full = crate::skel::p13_route::form_live_now();
    let full_mu_ts = FULL_MU_TS.lock().unwrap_or_else(|e| e.into_inner());
    let stmt_ver = sk::stmt_version();
    let n_g = crate::stmt_v13::check_v6_n_g(stmt_ver, crate::stmt_v13::n_g_from_env()).ok()?;
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if zkml_verifier::fasr_next::is_v6zk(stmt_ver)
        && crate::gpu1to1::ak3_v6den::has_all_v6_finish_wires(es.len())
    {
        let mr_mask = mask.as_ref()?;
        let t39b = match crate::gpu1to1::t39b_live::stash_all(es.len()) {
            Ok(v) => v,
            Err(e) => {
                zkml_reduction::fasr_next::t39b_specs::note_refusal(zkml_reduction::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING);
                eprintln!("[SKEL] container 9 refused: {e}");
                return None;
            }
        };
        let t39b_refs: Vec<&_> = t39b.iter().collect();
        let mut w = crate::gpu1to1::ak3_v6den::with_v6_finish_wires(|wires_map| {
            let den_refs: Vec<&_> =
                (0..es.len()).filter_map(|l| wires_map.get(&(l as u16))).collect();
            fl::put_f6_v6_t39b_with_mu_ts(
                stmt_ver,
                n_g,
                &es,
                &den_refs,
                &t39b_refs,
                &mr,
                &br,
                mr_mask,
                &wire,
                live_full,
                &full_mu_ts,
            )
        })
        .ok()?;
        let n = w.len() as u64;
        w.extend_from_slice(&n.to_le_bytes());
        w.extend_from_slice(&zkml_reduction::skel::MAGIC);
        *V6_CONTAINER.lock().unwrap_or_else(|e| e.into_inner()) = Some(w.clone());
        return Some(w);
    }
    let mut w = zkml_reduction::skel::v4v::put_f6_refs_with_mu_ts(
        n_g,
        &es,
        &mr,
        &br,
        mask.as_ref(),
        &wire,
        live_full,
        &full_mu_ts,
    )
    .ok()?;
    let n = w.len() as u64;
    w.extend_from_slice(&n.to_le_bytes());
    w.extend_from_slice(&zkml_reduction::skel::MAGIC);
    Some(w)
}

/// The section bytes (with trailer) of the finished proof, if complete.
pub fn section_bytes() -> Option<Vec<u8>> {
    sections_bytes(&SECTIONS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Take the finished sections (the binary appends them).
pub fn take_section_bytes() -> Option<Vec<u8>> {
    let v = std::mem::take(&mut *SECTIONS.lock().unwrap_or_else(|e| e.into_inner()));
    let out = sections_bytes(&v);
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    V6_CONTAINER.lock().unwrap_or_else(|e| e.into_inner()).take();
    FULL_MU_TS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    crate::gpu1to1::ak3_v6den::clear_v6_finish_wires();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    crate::gpu1to1::t39b_live::stash_reset();
    out
}

/// Layers in the proof's section (1 for a 1-layer caller).
pub fn section_layers() -> usize {
    NL.with(|n| n.get()).max(1)
}

/// The option (c) inputs of `mlp.h` from the MLP witness and the leaf fracs
/// (statement version 3); refuses a block frac below 10 and an `F` outside
/// `[10, 53]` by name, before any commitment or challenge.
pub fn mlph_in(
    p: &mut GpuPipeline,
    wit: &crate::resident::mlp::sound::MlpHalfWitness,
) -> fl::MlpHIn {
    let hfracs = crate::resident::mlp::sound::option_c_hfracs(p, wit);
    let n_vars = (wit.h.len()).trailing_zeros() as usize;
    fl::MlpHIn {
        h_an: wit.h_frac,
        n_vars,
        n_c: wit.h_op_block.trailing_zeros(),
        hfracs,
    }
}

/// The statement inputs from the capture (the verifier derives the same
/// values from the validated ledger; the in-process check compares).
pub fn full_in(cap: &AttnCapture, layer: u16, ns: usize, nm: usize, nd: usize) -> FullIn {
    let max_d = crate::stark::wide_exp_ext::denominator_ceiling(1usize << ns, &cap.tables.cfg)
        .and_then(|m| u64::try_from(m).ok())
        .expect("skel full: a u64 denominator ceiling");
    FullIn {
        layer,
        ns,
        nm,
        nd,
        n_q: cap.heads.len(),
        n_kv: cap.kv.len(),
        n1_frac: cap.n1_frac,
        rope_out_frac: cap.rope_out_frac,
        v_pre_frac: cap.v_pre_frac,
        out_frac: cap.avn_frac.unwrap_or(cap.attn_frac),
        order: if cap.avn_frac.is_some() {
            zkml_verifier::fasr_next::REQ_ORDER_AVN
        } else {
            zkml_verifier::fasr_next::REQ_ORDER_NONE
        },
        num_fracs: cap.heads.iter().map(|h| h.num_frac).collect(),
        cfg: cap.tables.cfg,
        max_d,
        denoms: Vec::new(),
        mlph: None,
        mlp_half: None,
        h_b1: None,
    }
}

/// What the layer tail adds to the capture at version 4: the wide `x3` and
/// the bf16 images of `mlp.out` and `x3`.
pub struct MlpTail<'a> {
    pub out_c_q: &'a [Bf16],
    pub out_c_q_dev: Option<&'a crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub out_frac: u32,
    pub x3_wide: &'a DeviceResident<B>,
    pub x3_q: &'a [Bf16],
    pub x3_q_dev: Option<&'a crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub x3_frac: u32,
}

/// The public fracs of the 5 MLP-half sites (rule L6, spec 10.18): `None`
/// when the input operand edge is off or a frac is negative or off the domain.
pub fn mlp_half_in(
    cap: &AttnCapture,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    tail: &MlpTail<'_>,
    n_ff: usize,
) -> Option<MlpHalfIn> {
    let e = mlp.normed_edge.as_ref()?;
    let sigma = e.frac.checked_sub(e.op_frac)?;
    let out = crate::resident::mlp::sound::out_cast_fracs(tail.out_frac, mlp.operand_shift());
    Some(MlpHalfIn {
        n_ff,
        x2: cap.attn_frac,
        normed: (e.frac, e.op_frac),
        gate: (mlp.gate_frac, mlp.gate_frac.checked_add(sigma)?),
        out,
        x3: tail.x3_frac,
    })
}

struct Lap(std::time::Instant, String);

impl Lap {
    fn new() -> Self {
        Lap(std::time::Instant::now(), String::new())
    }

    fn lap(&mut self, name: &str) {
        let now = std::time::Instant::now();
        self.1.push_str(&format!(" {name} {:.3}", now.duration_since(self.0).as_secs_f64()));
        self.0 = now;
    }

    fn emit(self, tag: &str) {
        eprintln!("[V4STAGE] {tag}{}", self.1);
    }
}

/// The port's output of a version-4 site, to check D1's codes against.
enum PortOut<'a> {
    Fp8(&'a [Fp8]),
    Bf16(&'a [Bf16]),

    DevBf16(&'a crate::gpu1to1::wf_codes::Bf16DevCodes),
    /// The gate has no port cast output (its code feeds the SiLU rank map).
    None,
}

fn witdev_on() -> bool {
    let on = crate::v4_route::flag_open_only("ZKML_WITDEV");
    dev_on() && on
}

/// Shared AK3 engine across a layer's cast witness loop (avoids per-site allocs).
struct WdEngSlot {
    #[cfg(feature = "cuda_kernels")]
    err_buf: Option<crate::gpu1to1::ak3::ScrubBuf>,
    #[cfg(feature = "cuda_kernels")]
    eng: Option<crate::gpu1to1::ak3::Eng>,
    #[cfg(feature = "cuda_kernels")]
    err_cap: usize,
    #[cfg(feature = "cuda_kernels")]
    pending: Vec<(usize, u8, u16, bool)>,
    #[cfg(feature = "cuda_kernels")]
    pack_buf: Vec<u64>,
}

impl WdEngSlot {
    fn new(cap: usize) -> Self {
        #[cfg(not(feature = "cuda_kernels"))]
        let _ = cap;
        Self {
            #[cfg(feature = "cuda_kernels")]
            err_buf: None,
            #[cfg(feature = "cuda_kernels")]
            eng: None,
            #[cfg(feature = "cuda_kernels")]
            err_cap: cap,
            #[cfg(feature = "cuda_kernels")]
            pending: Vec::new(),
            #[cfg(feature = "cuda_kernels")]
            pack_buf: Vec::new(),
        }
    }

    #[allow(unused_mut)]
    fn drain(mut self) {
        #[cfg(feature = "cuda_kernels")]
        {
            crate::gpu_pipeline::scrub_plain(&mut self.pack_buf);
            let mut refusal: Option<String> = None;
            if let (Some(eng), Some(eb)) = (self.eng.as_ref(), self.err_buf.take()) {
                if !self.pending.is_empty() {
                    let errs = eb
                        .download_on(eng.stream()) // D2H-SITE witdev_err
                        .unwrap_or_else(|e| panic!("skel full: witdev err batch download: {e:?}"));
                    for &(slot, kind, instance, capped) in &self.pending {
                        if let Err(e) = crate::gpu1to1::witdev::check_err_word(errs[slot]) {
                            let p = zkml_reduction::privacy_profile::active();
                            refusal = Some(witdev_refusal_text(sk::stmt_version(), p, &e, kind, instance, capped));
                            break;
                        }
                    }
                }
                drop(eb);
            }
            if let Some(eng) = self.eng.take() {
                eng.set_pool_cap(0);
                eng.flush_scrubs();
                drop(eng);
            }
            if let Some(msg) = refusal {
                panic!("{msg}");
            }
        }
    }
}

/// The bound the witness scan arms for `kind` at `stmt` (`None`: no non-saturable scan).
#[cfg(feature = "cuda_kernels")]
fn witdev_nonsat_bound(
    stmt: u8,
    kind: u8,
    q: &zkml_verifier::fasr_next::CastQuantizer,
    kcap: Option<u32>,
) -> Option<u64> {
    let on = zkml_verifier::fasr_next::base_version(stmt) == zkml_verifier::fasr_next::STMT_V4
        && zkml_reduction::fasr_next::v4cast::nonsat_site_at(stmt, kind).is_some();
    on.then(|| match kcap {
        Some(k) => zkml_reduction::fasr_next::cast_table::fp8_t_cap(q, k) as u64,
        None => 448u64 << q.f,
    })
}

/// The refusal text of a witness error at `stmt`, for the drain and the sync arm.
#[cfg(feature = "cuda_kernels")]
fn witdev_refusal_text(
    stmt: u8,
    p: zkml_verifier::profile::Profile,
    e: &crate::gpu1to1::witdev::WitErr,
    kind: u8,
    instance: u16,
    capped: bool,
) -> String {
    use crate::gpu1to1::witdev as wd;
    let site = zkml_reduction::fasr_next::v4cast::nonsat_site_at(stmt, kind);
    wd::refusal_text_at(p, e, site, kind, instance, capped)
}

/// The site's witness {w, codes} made on the device (`ZKML_WITDEV`), or `None`
/// for a site it does not take (saturable, other grid) or a device fault (the
/// host path then runs). A refusal keeps its name and panics like the host.
#[cfg(feature = "cuda_kernels")]
fn witdev_site(
    p: &mut GpuPipeline,
    inst: &CastInst,
    wide: &DeviceResident<B>,
    port: PortOut<'_>,
    hold: Option<(u16, u64)>,
    eng_slot: &mut WdEngSlot,
) -> Option<CastWitness> {
    use crate::gpu1to1::witdev as wd;
    use rayon::prelude::*;
    use zkml_verifier::fasr_next::{GRID_OCP448, GRID_PIERRE_BF16, TIE_AWAY, TIE_EVEN, TYPE_BF16, TYPE_FP8, ZERO_Z1};
    if !witdev_on() || inst.sat() {
        return None;
    }
    // Private: the witness is made only to be held on the device (no download, no fallback): any other site keeps the host form,
    // decided here from the statement alone, before any device work.
    let private = crate::v4_route::open_only().is_err();
    let hold_ok = hold.filter(|_| crate::gpu1to1::p2dev::can_hold(inst, sk::stmt_version()));
    if private && hold_ok.is_none() {
        wd::census_note(wd::Census::HostForm);
        return None;
    }
    let q = &inst.p.q;
    // The kernels hard-code OCP E4M3 (ties even) and PIERRE bf16 (flush below
    // 2^-14, ties away), zero rule Z1: any other setting takes the host path.
    let ty = if q.ty == TYPE_BF16 && q.grid == GRID_PIERRE_BF16 && q.tie == TIE_AWAY && q.zero == ZERO_Z1 {
        wd::TY_BF16
    } else if q.ty == TYPE_FP8 && q.grid == GRID_OCP448 && q.tie == TIE_EVEN && q.zero == ZERO_Z1 {
        wd::TY_FP8
    } else {
        if private {
            wd::census_note(wd::Census::HostForm);
        }
        static UNSUP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = UNSUP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        eprintln!(
            "[WITDEV-FALLBACK] kind {:#x}: unsupported cast setting (type {}, grid {}, tie {}, zero {}) (unsupported so far {n})",
            inst.p.kind, q.ty, q.grid, q.tie, q.zero
        );
        return None;
    };
    let _r = crate::nvtx::range("witdev.site");
    let t0 = std::time::Instant::now();
    let (n, kind) = (1usize << inst.n(), inst.p.kind);
    struct PackScrub(Vec<u64>);
    impl PackScrub {
        fn as_slice(&self) -> &[u64] {
            &self.0
        }
        fn recycle(mut self, slot: &mut Vec<u64>) {
            crate::gpu_pipeline::scrub_plain(&mut self.0);
            self.0.clear();
            *slot = std::mem::take(&mut self.0);
        }
    }
    impl Drop for PackScrub {
        fn drop(&mut self) {
            crate::gpu_pipeline::scrub_plain(&mut self.0);
        }
    }
    #[inline(always)]
    fn pack4_fp8(ch: &[Fp8]) -> u64 {
        if ch.len() == 4 {
            let c0 = ((ch[0].sign as u64) << 7) | ((ch[0].exp as u64) << 3) | (ch[0].mantissa as u64);
            let c1 = ((ch[1].sign as u64) << 7) | ((ch[1].exp as u64) << 3) | (ch[1].mantissa as u64);
            let c2 = ((ch[2].sign as u64) << 7) | ((ch[2].exp as u64) << 3) | (ch[2].mantissa as u64);
            let c3 = ((ch[3].sign as u64) << 7) | ((ch[3].exp as u64) << 3) | (ch[3].mantissa as u64);
            c0 | (c1 << 16) | (c2 << 32) | (c3 << 48)
        } else {
            let mut w = 0u64;
            for (j, f) in ch.iter().enumerate() {
                let c = ((f.sign as u64) << 7) | ((f.exp as u64) << 3) | (f.mantissa as u64);
                w |= c << (16 * j);
            }
            w
        }
    }
    #[inline(always)]
    fn pack4_bf16(ch: &[Bf16]) -> u64 {
        if ch.len() == 4 {
            let c0 = ((ch[0].sign as u64) << 15) | ((ch[0].exp as u64) << 7) | (ch[0].mantissa as u64);
            let c1 = ((ch[1].sign as u64) << 15) | ((ch[1].exp as u64) << 7) | (ch[1].mantissa as u64);
            let c2 = ((ch[2].sign as u64) << 15) | ((ch[2].exp as u64) << 7) | (ch[2].mantissa as u64);
            let c3 = ((ch[3].sign as u64) << 15) | ((ch[3].exp as u64) << 7) | (ch[3].mantissa as u64);
            c0 | (c1 << 16) | (c2 << 32) | (c3 << 48)
        } else {
            let mut w = 0u64;
            for (j, f) in ch.iter().enumerate() {
                let c = ((f.sign as u64) << 15) | ((f.exp as u64) << 7) | (f.mantissa as u64);
                w |= c << (16 * j);
            }
            w
        }
    }
    // Held path packs port codes directly into the pinned upload ring (0 pageable copy, 0 extra scrub).
    let direct_ring = hold_ok.is_some() && eng_slot.pending.len() < eng_slot.err_cap;
    let packed = if direct_ring {
        None
    } else {
        match port {
            PortOut::Fp8(o) => {
                assert_eq!(o.len(), n, "skel full: fp8 shape");
                wd::secret_host_copy("port_pack");
                let v: Vec<u64> = if o.is_empty() {
                    vec![0u64]
                } else {
                    let words = o.len().div_ceil(4);
                    let mut out = std::mem::take(&mut eng_slot.pack_buf);
                    out.clear();
                    if out.capacity() < words {
                        out.reserve_exact(words);
                    }
                    let spare = &mut out.spare_capacity_mut()[..words];
                    if o.len() >= (1 << 17) {
                        spare.par_chunks_mut(1 << 13).zip(o.par_chunks(1 << 15)).for_each(|(dst, src)| {
                            for (slot, ch) in dst.iter_mut().zip(src.chunks(4)) {
                                slot.write(pack4_fp8(ch));
                            }
                        });
                    } else {
                        for (slot, ch) in spare.iter_mut().zip(o.chunks(4)) {
                            slot.write(pack4_fp8(ch));
                        }
                    }
                    // SAFETY: all `words` slots were written above.
                    unsafe { out.set_len(words); }
                    out
                };
                Some(PackScrub(v))
            }
            PortOut::Bf16(_) | PortOut::DevBf16(_) => {
                let dl_opt;
                let o: &[Bf16] = match port {
                    PortOut::Bf16(o) => o,
                    PortOut::DevBf16(codes) => {
                        let v = codes
                            .download_bf16()
                            .unwrap_or_else(|rc| panic!("skel full: dev bf16 download rc {rc}"));
                        dl_opt = Some(SecretVec::new(v));
                        dl_opt.as_deref().unwrap()
                    }
                    _ => unreachable!(),
                };
                assert_eq!(o.len(), n, "skel full: bf16 shape");
                wd::secret_host_copy("port_pack");
                let v: Vec<u64> = if o.is_empty() {
                    vec![0u64]
                } else {
                    let words = o.len().div_ceil(4);
                    let mut out = std::mem::take(&mut eng_slot.pack_buf);
                    out.clear();
                    if out.capacity() < words {
                        out.reserve_exact(words);
                    }
                    let spare = &mut out.spare_capacity_mut()[..words];
                    if o.len() >= (1 << 17) {
                        spare.par_chunks_mut(1 << 13).zip(o.par_chunks(1 << 15)).for_each(|(dst, src)| {
                            for (slot, ch) in dst.iter_mut().zip(src.chunks(4)) {
                                slot.write(pack4_bf16(ch));
                            }
                        });
                    } else {
                        for (slot, ch) in spare.iter_mut().zip(o.chunks(4)) {
                            slot.write(pack4_bf16(ch));
                        }
                    }
                    // SAFETY: all `words` slots were written above.
                    unsafe { out.set_len(words); }
                    out
                };
                Some(PackScrub(v))
            }
            PortOut::None => None,
        }
    };
    let nonsat = witdev_nonsat_bound(sk::stmt_version(), kind, q, inst.table.kcap);
    let t_pack = t0.elapsed().as_secs_f64();
    let res = {
        let mut run = || -> Result<(SecretVec<u64>, SecretVec<u32>, [f64; 4]), wd::WitErr> {
            let tl = std::time::Instant::now();
            let mut l = [0f64; 4];
            if eng_slot.eng.is_none() {
                eng_slot.eng = Some(crate::gpu1to1::ak3::Eng::new()?);
            }
            let WdEngSlot { err_buf, eng: eng_opt, err_cap, pending, pack_buf: _ } = eng_slot;
            let eng = eng_opt.as_ref().unwrap();
            l[0] = tl.elapsed().as_secs_f64();
            // Private: x is the tensor's own device view, or its host mirror uploaded as a Secret block (H2D only);
            // never `view_or_upload` (a Work-class registry copy) and never a download (`base_view`).
            let mut x_hold: Option<crate::gpu1to1::ak3::ScrubBuf> = None;
            let x = match crate::gpu1to1::mirror::from_resident(wide) {
                Some(v) if v.len() == n => {
                    wd::census_note(wd::Census::Resident);
                    v
                }
                _ if private => {
                    if wide.is_absent() || wide.host_view().len() != n {
                        return Err(wd::WitErr::Shape("witdev: the wide tensor has no device view and no host mirror"));
                    }
                    wd::secret_host_copy("x_upload");
                    let sb = eng.upload_canon_ring(wide.host_view())?;
                    let v = crate::gpu1to1::mirror::DevView::<B>::from_raw(sb.ptr() as usize, n, crate::gpu1to1::k2::Class::Persist);
                    x_hold = Some(sb);
                    wd::census_note(wd::Census::HostMirror);
                    v
                }
                _ => crate::gpu1to1::mirror::view_or_upload(&*base_view(p, wide))
                    .map_err(|e| {
                        eprintln!("[WITDEV] wide upload: {e:?}");
                        wd::WitErr::Shape("witdev: wide upload")
                    })?,
            };
            l[1] = tl.elapsed().as_secs_f64() - l[0];
            let packed_ref = packed.as_ref().map(PackScrub::as_slice);
            let dw = if hold_ok.is_some() {
                let slot_idx = pending.len();
                let direct_pb = if direct_ring {
                    match port {
                        PortOut::Fp8(o) => {
                            assert_eq!(o.len(), n, "skel full: fp8 shape");
                            wd::secret_host_copy("port_pack");
                            let words = o.len().div_ceil(4);
                            Some(eng.upload_ring_with(words, |off, dst| {
                                let end = ((off + dst.len()) * 4).min(o.len());
                                let src = &o[off * 4..end];
                                if dst.len() >= (1 << 15) {
                                    dst.par_chunks_mut(1 << 13).zip(src.par_chunks(1 << 15)).for_each(|(d, s)| {
                                        for (slot, ch) in d.iter_mut().zip(s.chunks(4)) {
                                            *slot = pack4_fp8(ch);
                                        }
                                    });
                                } else {
                                    for (slot, ch) in dst.iter_mut().zip(src.chunks(4)) {
                                        *slot = pack4_fp8(ch);
                                    }
                                }
                            })?)
                        }
                        PortOut::Bf16(o) => {
                            assert_eq!(o.len(), n, "skel full: bf16 shape");
                            wd::secret_host_copy("port_pack");
                            let words = o.len().div_ceil(4);
                            Some(eng.upload_ring_with(words, |off, dst| {
                                let end = ((off + dst.len()) * 4).min(o.len());
                                let src = &o[off * 4..end];
                                if dst.len() >= (1 << 15) {
                                    dst.par_chunks_mut(1 << 13).zip(src.par_chunks(1 << 15)).for_each(|(d, s)| {
                                        for (slot, ch) in d.iter_mut().zip(s.chunks(4)) {
                                            *slot = pack4_bf16(ch);
                                        }
                                    });
                                } else {
                                    for (slot, ch) in dst.iter_mut().zip(src.chunks(4)) {
                                        *slot = pack4_bf16(ch);
                                    }
                                }
                            })?)
                        }
                        PortOut::DevBf16(codes) => {
                            assert_eq!(codes.len(), n, "skel full: dev bf16 shape");
                            None
                        }
                        PortOut::None => None,
                    }
                } else {
                    None
                };
                if slot_idx < *err_cap {
                    if err_buf.is_none() {
                        *err_buf = Some(eng.zeroed(*err_cap)?);
                    }
                    let ep = unsafe { err_buf.as_mut().unwrap().ptr_mut().add(slot_idx) as *mut u32 };
                    let dw = match port {
                        PortOut::DevBf16(codes) if direct_ring => {
                            // SAFETY: `codes` holds `n` synced u16 BF16 codes owned by the capture,
                            // alive until after `wd_eng.drain()`.
                            unsafe {
                                wd::site_held_queued_raw_port(
                                    eng,
                                    &x,
                                    ty,
                                    inst.p.wide_frac,
                                    q.f,
                                    nonsat,
                                    codes.ptr_u16(),
                                    ep,
                                    slot_idx == 0,
                                )?
                            }
                        }
                        _ => wd::site_held_queued_buf(
                            eng,
                            &x,
                            ty,
                            inst.p.wide_frac,
                            q.f,
                            nonsat,
                            direct_pb.as_ref(),
                            ep,
                            slot_idx == 0,
                        )?,
                    };
                    pending.push((slot_idx, kind, inst.p.instance, inst.table.kcap.is_some()));
                    dw
                } else {
                    wd::site_held(eng, &x, ty, inst.p.wide_frac, q.f, nonsat, packed_ref)?
                }
            } else {
                wd::site(eng, &x, ty, inst.p.wide_frac, q.f, nonsat, packed_ref)?
            };
            drop(x_hold.take());
            l[2] = tl.elapsed().as_secs_f64() - l[0] - l[1];
            if let Some((layer, epoch)) = hold_ok {
                // Kept on the device for the twin of this layer: no download, no host form.
                wd::stash_cast((layer, kind, inst.p.instance), epoch, dw);
                l[3] = tl.elapsed().as_secs_f64() - l[0] - l[1] - l[2];
                return Ok((SecretVec::new(Vec::new()), SecretVec::new(Vec::new()), l));
            }
            let (w, c) = dw.download_host(eng)?;
            l[3] = tl.elapsed().as_secs_f64() - l[0] - l[1] - l[2];
            Ok((w, c, l))
        };
        run()
    };
    if let Some(p) = packed {
        p.recycle(&mut eng_slot.pack_buf);
    }
    match res {
        Ok((w, _, l)) if hold_ok.is_some() && w.is_empty() => {
            let layer = hold_ok.map_or(0, |h| h.0);
            eprintln!(
                "[WITDEV] cast site held on the device (layer {layer}) n=1 kind {kind:#x} cells 2^{} {:.3} s (pack {t_pack:.3} kernel+err {:.3})",
                inst.n(),
                t0.elapsed().as_secs_f64(),
                l[2]
            );
            Some(CastWitness { w: Vec::new(), codes: Vec::new(), leg_codes: None })
        }
        Ok((w, c, l)) => {
            let tc = std::time::Instant::now();
            let w: Vec<B> = w.par_iter().map(|&x| crate::spec_gl::from_u64(x)).collect();
            let codes: Vec<usize> = c.par_iter().map(|&x| x as usize).collect();
            eprintln!(
                "[WITDEV] kind {kind:#x} cells 2^{} {:.3} s (pack {t_pack:.3} eng {:.3} view {:.3} kernel+err {:.3} d2h {:.3} conv {:.3})",
                inst.n(),
                t0.elapsed().as_secs_f64(),
                l[0],
                l[1],
                l[2],
                l[3],
                tc.elapsed().as_secs_f64()
            );
            Some(CastWitness { w, codes, leg_codes: None })
        }
        Err(e @ (wd::WitErr::NonSat | wd::WitErr::Fiber(_) | wd::WitErr::Port(_))) => {
            // Open: the texts of the host form. Private: 1 fixed text per class and profile (no bit, no count, no kind).
            let p = zkml_reduction::privacy_profile::active();
            panic!("{}", witdev_refusal_text(sk::stmt_version(), p, &e, kind, inst.p.instance, inst.table.kcap.is_some()))
        }
        Err(e) if private => {
            // No host fallback under a private profile: abort by name, never the error value.
            panic!("{}", wd::refusal_text_at(zkml_reduction::privacy_profile::active(), &e, None, kind, inst.p.instance, false))
        }
        Err(e) => {
            static FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            eprintln!("[WITDEV-FALLBACK] kind {kind:#x}: {e:?} (fallbacks so far {n})");
            None
        }
    }
}

#[cfg(not(feature = "cuda_kernels"))]
fn witdev_site(_: &mut GpuPipeline, _: &CastInst, _: &DeviceResident<B>, _: PortOut<'_>, _: Option<(u16, u64)>, _: &mut WdEngSlot) -> Option<CastWitness> {
    None
}

fn out_ref<'a>(o: &PortOut<'a>) -> PortOut<'a> {
    match o {
        PortOut::Fp8(q) => PortOut::Fp8(q),
        PortOut::Bf16(q) => PortOut::Bf16(q),
        PortOut::DevBf16(c) => PortOut::DevBf16(c),
        PortOut::None => PortOut::None,
    }
}

/// A version-4 MLP-half site: D1's reference witness with the non-saturable
/// scan (panics by the refusal's name before any commitment), then the codes
/// against the port's own output where the port has one.
fn v4_site_witness(
    p: &mut GpuPipeline,
    inst: &CastInst,
    wide: &DeviceResident<B>,
    out: PortOut<'_>,
    hold: Option<(u16, u64)>,
    eng_slot: &mut WdEngSlot,
) -> CastWitness {
    if let Some(w) = witdev_site(p, inst, wide, out_ref(&out), hold, eng_slot) {
        return w;
    }
    let _r = crate::nvtx::range("v4stage.site_witness");
    let mut lap = Lap::new();
    let x = base_view(p, wide);
    lap.lap("view");
    let wit = v4sites::site_witness(inst, &x, sk::stmt_version()).unwrap_or_else(|e| panic!("{e}"));
    lap.lap("site_witness");
    let f = inst.p.q.f;
    let val = |c: usize| inst.table.rows[c].val;
    let lean = v4stage_on();
    let bad = match out {
        PortOut::Fp8(q) => {
            assert_eq!(q.len(), wit.codes.len(), "skel full: fp8 shape");
            let ne = |(&c, &q): (&usize, &Fp8)| Some(val(c)) != crate::skel::port_val(q, f);
            if lean {
                use rayon::prelude::*;
                wit.codes.par_iter().zip(q.par_iter()).filter(|&p| ne(p)).count()
            } else {
                wit.codes.iter().zip(q).filter(|&p| ne(p)).count()
            }
        }
        PortOut::Bf16(q) => {
            assert_eq!(q.len(), wit.codes.len(), "skel full: bf16 shape");
            let s = (f as f64).exp2();
            let ne = |(&c, &q): (&usize, &Bf16)| val(c) as f64 != q.dequantize() * s;
            if lean {
                use rayon::prelude::*;
                wit.codes.par_iter().zip(q.par_iter()).filter(|&p| ne(p)).count()
            } else {
                wit.codes.iter().zip(q).filter(|&p| ne(p)).count()
            }
        }
        PortOut::DevBf16(codes) => {
            let q = SecretVec::new(
                codes
                    .download_bf16()
                    .unwrap_or_else(|rc| panic!("skel full: dev bf16 download rc {rc}")),
            );
            assert_eq!(q.len(), wit.codes.len(), "skel full: dev bf16 shape");
            let s = (f as f64).exp2();
            let ne = |(&c, &q): (&usize, &Bf16)| val(c) as f64 != q.dequantize() * s;
            if lean {
                use rayon::prelude::*;
                wit.codes.par_iter().zip(q.par_iter()).filter(|&p| ne(p)).count()
            } else {
                wit.codes.iter().zip(q.iter()).filter(|&p| ne(p)).count()
            }
        }
        PortOut::None => 0,
    };
    lap.lap("port_compare");
    lap.emit(&format!("v4_site_witness kind {:#x} cells 2^{}", inst.p.kind, inst.n()));
    assert_eq!(bad, 0, "skel full: D1 codes and the port's output disagree at {bad} elements of {:#x}", inst.p.kind);
    wit
}

/// The staged form B1 `mlp.h` of the layer (spec 11.3 (e)), kept for the
/// layer prover's B1 hook; `None` until a version-4 `p_commit` ran.
pub static B1_STAGED: Mutex<Option<zkml_reduction::skel::b1p::B1Layer>> = Mutex::new(None);

/// D1's B1 witness of `mlp.h` from the port's forward: refused by name
/// before any commitment, then tied to the port's own block fracs, `F` and
/// `h_s = 9 + F - F_lo` (the `mlp.h_op` and `mlp.h_op_s` rows).
pub fn b1_layer(
    p: &mut GpuPipeline,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
) -> zkml_reduction::skel::b1p::B1Layer {
    use zkml_reduction::skel::b1p::B1Layer;
    let _r = crate::nvtx::range("v4stage.b1_layer");
    let mut lap = Lap::new();
    // Every host copy of h is zeroed on drop, also on a refusal (R-SC3).
    let h = p.download_base_secret(&mlp.h);
    lap.lap("download");
    let two_a = B::from(1u64 << mlp.h_frac);
    let lean = v4stage_on();
    let w: SecretVec<i128> = SecretVec::new(if lean {
        use rayon::prelude::*;
        h.par_iter().map(|&x| lift_centred(x * two_a)).collect()
    } else {
        h.iter().map(|&x| lift_centred(x * two_a)).collect()
    });
    lap.lap("lift");
    let n_c = mlp.h_op_block.trailing_zeros() as usize;
    let l = if lean { B1Layer::build_lean(CastSpec::OCP448, n_c, &w) } else { B1Layer::build(CastSpec::OCP448, n_c, &w) }
        .unwrap_or_else(|e| panic!("{e}"));
    lap.lap("build");
    let fr = if lean {
        crate::resident::mlp::sound::option_c_hfracs_of(&h, mlp.h_frac, mlp.h_op_block)
    } else {
        crate::resident::mlp::sound::option_c_hfracs(p, mlp)
    };
    lap.lap("hfracs");
    lap.emit("b1_layer");
    assert_eq!(l.wit.fb, fr, "skel full: B1 block fracs and the port's disagree");
    assert_eq!(l.f(), mlp.h_op_frac, "skel full: B1 F and mlp.h_op disagree");
    assert_eq!(l.f() - l.f_lo() + 9, mlp.h_s, "skel full: B1 F - F_lo + 9 and mlp.h_op_s disagree");
    l
}

/// One cast's witness: `w = 2^wide_frac x` from the wide tensor, D1's codes
/// checked against the port's fp8 values.
fn cast_witness(p: &mut GpuPipeline, inst: &CastInst, wide: &DeviceResident<B>, out: &[Fp8], hold: Option<(u16, u64)>, eng_slot: &mut WdEngSlot) -> CastWitness {
    if zkml_verifier::fasr_next::base_version(sk::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
        if let Some(w) = witdev_site(p, inst, wide, PortOut::Fp8(out), hold, eng_slot) {
            return w;
        }
    }
    let (f, n) = (inst.p.q.f, inst.n());
    let two_w = zkml_reduction::skel::v4sites::witness_scale(inst);
    use rayon::prelude::*;
    let w: Vec<B> = base_view(p, wide).par_iter().map(|&x| x * two_w).collect();
    assert_eq!(w.len(), 1usize << n, "skel full: wide shape at {:#x}/{}", inst.p.kind, inst.p.instance);
    assert_eq!(out.len(), w.len(), "skel full: fp8 shape");
    if zkml_verifier::fasr_next::base_version(sk::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
        let wi: Vec<i128> = w.iter().map(|&x| lift_centred(x)).collect();
        if let Some(e) = zkml_reduction::fasr_next::v4cast::site_bound_refusal_at(sk::stmt_version(), inst, &wi) {
            panic!("{e}");
        }
    }
    let (codes, bad) = crate::skel::site_codes(inst, &w, out, |x, c, q| {
        eprintln!(
            "[SKEL] full: code mismatch at {:#x}/{} element {x}: ref {c:#04x}, port {q:?}",
            inst.p.kind, inst.p.instance
        );
    });
    assert_eq!(bad, 0, "skel full: D1 codes and the port's fp8 disagree at {bad} elements");
    CastWitness { w, codes, leg_codes: None }
}

/// A host mirror read in place; only a lazy (absent) buffer is downloaded,
/// and that download is zeroed when the view drops.
fn base_view<'a>(p: &mut GpuPipeline, d: &'a DeviceResident<B>) -> HostView<'a> {
    if d.is_absent() {
        HostView::Owned(p.materialize_secret(d).into_vec_for_scrubbed_owner())
    } else {
        HostView::Borrowed(d.host_view())
    }
}

/// The device exp witness (`ZKML_WIT_DEV=1`): the workspace, if on.
#[cfg(feature = "cuda_kernels")]
type WDev = Option<crate::gpu1to1::wit_dev::ExpDev>;
#[cfg(not(feature = "cuda_kernels"))]
type WDev = Option<()>;

/// C2' hold of a new workspace and its smax mode: the one call of `exp_dev_new`
/// and of the private D2H probe.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub(crate) fn exp_dev_hold(d: crate::gpu1to1::wit_dev::ExpDev, layer: u16) -> crate::gpu1to1::wit_dev::ExpDev {
    d.held().with_smax_dev(smax_dev_layer(layer))
}

fn exp_dev_new(fi: &FullIn, cap: &AttnCapture) -> WDev {
    if !zkml_reduction::runtime::wit_dev_flag() {
        return None;
    }
    #[cfg(feature = "cuda_kernels")]
    {
        // Host fallback: only before the first held chunk and any transcript
        // event, for a device error (a port mismatch aborts, see wit_dev).
        crate::gpu1to1::wit_dev::tsc1_start().unwrap_or_else(|e| panic!("wx exp witness: {e}"));
        let held = sk::stages().c2p && dev_on();
        let made = if zkml_reduction::runtime::wit_dev_mode() == 2 {
            crate::gpu1to1::wit_dev::ExpDev::new_kattn(fi.ns, fi.nd, &fi.cfg, cap.heads.len(), cap.kv.len())
        } else {
            crate::gpu1to1::wit_dev::ExpDev::new(fi.ns, fi.nd, &fi.cfg, &cap.mask)
        };
        match made {
            // C2' with the AK3 prover: the columns stay on the device.
            Ok(d) => {
                #[cfg(feature = "field_k3")]
                let d = if held { exp_dev_hold(d, fi.layer) } else { d };
                return Some(d);
            }
            Err(e) if crate::gpu1to1::wit_dev::is_fatal(&e) => panic!("wx exp witness: {e}"),
            Err(e) => {
                crate::gpu1to1::wit_dev::fallback_gate(&e).unwrap_or_else(|why| panic!("{why}"));
                eprintln!("[WIT-FALLBACK] exp witness: {e}");
            }
        }
        None
    }
    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (fi, cap);
        panic!("ZKML_WIT_DEV needs a cuda_kernels build")
    }
}

/// `ZKML_WIT_DEV=2` is live: the heads came from the device already.
fn exp_dev_is_kattn(w: &WDev) -> bool {
    #[cfg(feature = "cuda_kernels")]
    return w.as_ref().is_some_and(|d| d.is_kattn());
    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = w;
        false
    }
}

/// Drops the workspace on the fallback path; a failed scrub refuses the proof.
#[cfg(feature = "cuda_kernels")]
fn drop_exp_dev(w: &mut WDev) {
    if let Some(d) = w.take() {
        if let Err(e) = d.finish() {
            panic!("wx exp witness: scrub failed on the fallback path: {e}");
        }
    }
}

/// `ZKML_WIT_DEV=2`: the witnesses of every head from 1 K-ATTN call, or `None`
/// (the host builds them; only while the host fallback is allowed).
#[allow(unused_variables)]
fn exp_dev_kattn(w: &mut WDev, cap: &AttnCapture, fi: &FullIn) -> Option<Vec<(ExpWitness, Vec<Vec<u64>>)>> {
    #[cfg(feature = "cuda_kernels")]
    {
        let d = w.as_mut().filter(|d| d.is_kattn())?;
        let (s, dh) = (1usize << fi.ns, 64usize);
        let ok = cap.heads.iter().all(|h| h.q_q.len() == s * dh) && cap.kv.iter().all(|k| k.k_q.len() == s * dh);
        let den: Vec<&[u128]> = cap.heads.iter().map(|h| h.denom.as_slice()).collect();
        let r = if ok {
            let q_refs: Vec<&[Fp8]> = cap.heads.iter().map(|h| h.q_q.as_slice()).collect();
            let k_refs: Vec<&[Fp8]> = cap.kv.iter().map(|k| k.k_q.as_slice()).collect();
            d.kattn_all_fp8(&q_refs, &k_refs, &den)
        } else {
            Err("code buffers are not S x 64".to_string())
        };
        match r {
            Ok(o) => Some(o),
            Err(e) => {
                assert!(!crate::gpu1to1::wit_dev::is_fatal(&e), "wx exp witness: {e}");
                assert!(d.fallback_ok(), "skel full: host fallback after a held chunk");
                crate::gpu1to1::wit_dev::fallback_gate(&e).unwrap_or_else(|why| panic!("{why}"));
                eprintln!("[WIT-FALLBACK] exp witness: {e}");
                drop_exp_dev(w);
                None
            }
        }
    }
    #[cfg(not(feature = "cuda_kernels"))]
    None
}

/// A lean capture (`ZKML_FWD5_LEAN`) holds no `scaled`: the host exp witness cannot
/// run on it. Refuses by name instead of reading an empty buffer.
fn lean_guard(hc: &crate::resident::model::faithful_inference::HeadCapture) {
    assert!(
        hc.scaled.len() != 0 && hc.exp.len() != 0,
        "[FWD5-LEAN] short capture: the exp witness needs scaled and exp, which the lean capture dropped"
    );
}

/// The witnesses of `hcs` from the device, or `None` (the host builds them).
#[allow(unused_variables)]
fn exp_dev_heads(w: &mut WDev, hcs: &[crate::resident::model::faithful_inference::HeadCapture], fi: &FullIn)
-> Option<Vec<(ExpWitness, Vec<Vec<u64>>)>> {
    #[cfg(feature = "cuda_kernels")]
    {
        let d = w.as_mut()?;
        let mut out = Vec::with_capacity(hcs.len());
        for hc in hcs {
            lean_guard(hc);
            match d.head(&hc.scaled, &hc.exp, &hc.denom) {
                Ok(o) => out.push(o),
                Err(e) => {
                    // A fatal error aborts by name; else the host still has
                    // every head of this and later chunks.
                    assert!(!crate::gpu1to1::wit_dev::is_fatal(&e), "wx exp witness: {e}");
                    assert!(d.fallback_ok(), "skel full: host fallback after a held chunk");
                    crate::gpu1to1::wit_dev::fallback_gate(&e).unwrap_or_else(|why| panic!("{why}"));
                    eprintln!("[WIT-FALLBACK] exp witness: {e}");
                    drop_exp_dev(w);
                    return None;
                }
            }
        }
        d.chunk_end();
        return Some(out);
    }
    #[cfg(not(feature = "cuda_kernels"))]
    None
}

fn exp_dev_end(w: WDev, layer: u16) {
    #[cfg(feature = "cuda_kernels")]
    if let Some(d) = w {
        if d.is_held() {
            // Freed after the main redo and the claim values (`held_release`).
            let key = crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0);
            crate::gpu1to1::wit_dev::held_install_keyed(key, d).unwrap_or_else(|e| panic!("wx exp witness: {e}"));
        } else {
            crate::gpu1to1::wit_dev::tsc1_report().unwrap_or_else(|e| panic!("wx exp witness: {e}"));
            d.finish().unwrap_or_else(|e| panic!("skel full: the exp witness workspace refused: {e}"));
        }
    }
    #[cfg(not(feature = "cuda_kernels"))]
    let _ = w;
}

fn option_c_witness(p: &mut GpuPipeline, inst: &CastInst, mlp: &crate::resident::mlp::sound::MlpHalfWitness) -> CastWitness {
    use ark_ff::Field;
    let m = inst.mlph.as_ref().expect("skel full: option (c) instance");
    let n = 1usize << inst.n();
    let h = p.download_base_secret(&mlp.h);
    assert_eq!(h.len(), n, "skel full: mlp.h shape");
    let two_a = B::from(1u64 << m.h_an);
    let w: Vec<B> = h.iter().map(|&x| x * two_a).collect();
    let spec = crate::skel::cast_spec(inst.p.q.grid);
    let nc = m.n_c as usize;
    let inv_f = B::from(2u64).pow([u64::from(m.f_max())]).inverse().expect("2^F is invertible");
    let h_op = p.download_base_secret(&mlp.h_op);
    let mut codes = Vec::with_capacity(n);
    let mut bad = 0usize;
    for (x, &wx) in w.iter().enumerate() {
        let b = x >> nc;
        let fb = m.hfracs[b];
        let c = quantize_ref(spec, lift_centred(wx), fb) as usize;
        let ix = 256 * m.jb[b] as usize + c;
        let val = inst.table.rows[ix].val;
        // VAL is a signed integer: embed it, then undo 2^F.
        let v = if val >= 0 { B::from(val as u64) } else { -B::from(val.unsigned_abs() as u64) };
        if v * inv_f != h_op[x] {
            if bad < 4 {
                eprintln!("[SKEL] full: option (c) operand mismatch at cell {x}: code {c:#04x} at f_b {fb}");
            }
            bad += 1;
        }
        codes.push(ix);
    }
    assert_eq!(bad, 0, "skel full: option (c) codes and the port's h_op disagree at {bad} cells");
    CastWitness { w, codes, leg_codes: None }
}

fn b1_operand_bad(vals: &[i64], inv_f: B, index: &[usize], h_op: &[B], lean: bool) -> usize {
    assert_eq!(h_op.len(), index.len(), "skel full: mlp.h_op shape");
    let val_of = |ix: usize| {
        let val = vals[ix];
        if val >= 0 { B::from(val as u64) } else { -B::from(val.unsigned_abs()) }
    };
    let mut bad = 0usize;
    if lean {

        use rayon::prelude::*;
        let tv: Vec<B> = (0..vals.len()).map(|ix| val_of(ix) * inv_f).collect();
        bad = index.par_iter().zip(h_op.par_iter()).filter(|&(&ix, &h)| tv[ix] != h).count();
        if bad > 0 {
            for (x, &ix) in index.iter().enumerate().filter(|&(x, &ix)| tv[ix] != h_op[x]).take(4) {
                eprintln!("[SKEL] full: B1 operand mismatch at cell {x}: index {ix}");
            }
        }
    } else {
        for (x, &ix) in index.iter().enumerate() {
            if val_of(ix) * inv_f != h_op[x] {
                if bad < 4 {
                    eprintln!("[SKEL] full: B1 operand mismatch at cell {x}: index {ix}");
                }
                bad += 1;
            }
        }
    }
    bad
}

fn b1_witness(
    p: &mut GpuPipeline,
    inst: &CastInst,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    index: SecretVec<usize>,
    layer: u16,
    epoch: u64,
) -> CastWitness {
    use ark_ff::Field;
    let _r = crate::nvtx::range("v4stage.b1_witness");
    let mut lap = Lap::new();
    let n = 1usize << inst.n();
    // h becomes w in place: no second copy of h; zeroed on drop (R-SC3).
    let mut w = p.download_base_secret(&mlp.h);
    lap.lap("download_h");
    assert_eq!(w.len(), n, "skel full: mlp.h shape");
    assert_eq!(index.len(), n, "skel full: B1 index column shape");
    let two_a = B::from(1u64 << inst.p.wide_frac);
    let lean = v4stage_on();
    if lean {
        use rayon::prelude::*;
        w.par_iter_mut().for_each(|x| *x *= two_a);
    } else {
        w.iter_mut().for_each(|x| *x *= two_a);
    }
    lap.lap("w");
    let f = inst.b1.as_ref().expect("skel full: form B1 instance").f;
    let inv_f = B::from(2u64).pow([u64::from(f)]).inverse().expect("2^F is invertible");
    let h_op = p.download_base_secret(&mlp.h_op);
    lap.lap("download_h_op");
    let vals: Vec<i64> = inst.table.rows.iter().map(|r| r.val).collect();
    let bad = b1_operand_bad(&vals, inv_f, &index, &h_op, lean);
    lap.lap("compare");
    lap.emit("b1_witness");
    assert_eq!(bad, 0, "skel full: B1 codes and the port's h_op disagree at {bad} cells");
    let w = w.into_inner();
    witdev_b1(p, inst, mlp, &w, layer, epoch);
    CastWitness { w, codes: index.into_inner(), leg_codes: None }
}

/// The host witness of a non-B1 cast site is not made: its device witness stays for P2GPU's twin
/// (`ZKML_WITDEV_HOLD`). Same predicate as the B1 skip, read in the same `build()` call.
fn site_hold(layer: u16) -> bool {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    {
        let hold = crate::v4_route::flag_open_only("ZKML_WITDEV_HOLD");
        witdev_on() && hold && p2gpu_device_layer(layer, NL.with(|n| n.get()))
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    {
        let _ = layer;
        false
    }
}

/// The host B1 build is skipped for `layer`: P2GPU takes the device B1
/// columns there. The decision is P2GPU's own predicate, read in the same
/// `build()` call as its consume, so skip and acceptance cannot disagree.
fn b1_host_skip(layer: u16) -> bool {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    fn p2gpu_device_layer_now(layer: u16) -> bool {
        p2gpu_device_layer(layer, NL.with(|n| n.get()))
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    fn p2gpu_device_layer_now(_layer: u16) -> bool {
        false
    }
    let flag = crate::v4_route::flag_open_only("ZKML_WITDEV_B1SKIP");
    if flag && !witdev_on() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("[WITDEV] ZKML_WITDEV_B1SKIP needs ZKML_WITDEV and the device layer: inert"));
    }
    witdev_on() && flag && p2gpu_device_layer_now(layer)
}

/// Constant-flow GPU B1 staging (`ZKML_B1_DEV=1`) on P2GPU device layers.
/// Private-safe (DEC-62 constant flow, zero Secret host copies, fail closed).
fn b1_dev_skip(layer: u16) -> bool {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    fn p2gpu_device_layer_now(layer: u16) -> bool {
        p2gpu_device_layer(layer, NL.with(|n| n.get()))
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    fn p2gpu_device_layer_now(_layer: u16) -> bool {
        false
    }
    crate::gpu1to1::p2c_b1::b1_dev_on() && p2gpu_device_layer_now(layer)
}

/// Constant-flow GPU form-B1 staging: builds DevB1 from resident `mlp.h` and
/// checks all operands and block fracs against resident `mlp.h_op` on device.
/// Fail closed on any refusal or scrub error; zero Secret host copies.
#[cfg(feature = "cuda_kernels")]
fn p2c_b1_early(
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    fi: &mut FullIn,
) -> crate::gpu1to1::witdev::DevB1 {
    use crate::gpu1to1::p2c_b1 as pb;
    let _r = crate::nvtx::range("p2cb1.b1_early");
    let n_c = mlp.h_op_block.trailing_zeros();
    let n_h = mlp.h.len().trailing_zeros();
    let n_b = n_h - n_c;
    let eng = crate::gpu1to1::ak3::Eng::new().unwrap_or_else(|e| panic!("skel full: P2CB1 engine: {e:?}"));
    let p = zkml_reduction::privacy_profile::active();
    let x = crate::gpu1to1::mirror::from_resident(&mlp.h).unwrap_or_else(|| panic!("skel full: mlp.h is not device resident"));
    let d = pb::b1_site_dev(&eng, &x, mlp.h_frac, n_c, n_b).unwrap_or_else(|e| panic!("{}", pb::refusal_text_at(p, "b1_witness", &e)));
    pb::b1_ledger_scalars_check(d.cols.f, d.cols.f_lo, mlp.h_op_frac, mlp.h_s).unwrap_or_else(|e| panic!("{e}"));
    // F and F_lo are public statement scalars (the host path prints the same line).
    eprintln!("[SKEL] B1 mlp.h staged: n_h {n_h} blocks 2^{n_b} F_lo {} F {} (device)", d.cols.f_lo, d.cols.f);
    {
        use ark_ff::Field;
        let inv_f = crate::spec_gl::to_u64(B::from(2u64).pow([u64::from(d.cols.f)]).inverse().expect("2^F is invertible"));
        let hop = crate::gpu1to1::mirror::from_resident(&mlp.h_op).unwrap_or_else(|| panic!("skel full: mlp.h_op is not device resident"));
        pb::b1_op_fracs_check(&eng, &d, &hop, inv_f)
            .unwrap_or_else(|e| panic!("{}", pb::refusal_text_at(p, "b1_operand", &e)));
    }
    eng.stream().sync("skel full: P2CB1 b1_early").unwrap_or_else(|e| panic!("skel full: P2CB1 sync: {e:?}"));
    eng.check_scrubs().unwrap_or_else(|e| panic!("skel full: P2CB1 scrub refused: {e:?}"));
    fi.h_b1 = Some(fl::MlpHB1In { h_an: mlp.h_frac, n_vars: n_h as usize, n_c, f_lo: d.cols.f_lo, f: d.cols.f });
    d
}

/// The skip path of the B1 site: the device columns first (F, F_lo go to the
/// statement), then the 3 named checks that replace the host build's asserts.
#[cfg(feature = "cuda_kernels")]
fn witdev_b1_early(
    p: &mut GpuPipeline,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    fi: &mut FullIn,
) -> crate::gpu1to1::witdev::DevB1 {
    use crate::gpu1to1::witdev as wd;
    let _r = crate::nvtx::range("witdev.b1_early");
    let n_c = mlp.h_op_block.trailing_zeros();
    let n_h = mlp.h.len().trailing_zeros();
    let n_b = n_h - n_c;
    let eng = crate::gpu1to1::ak3::Eng::new().unwrap_or_else(|e| panic!("skel full: WITDEV engine: {e:?}"));
    let x = crate::gpu1to1::mirror::from_resident(&mlp.h).unwrap_or_else(|| panic!("skel full: mlp.h is not device resident"));
    let d = wd::b1_site(&eng, &x, mlp.h_frac, n_c, n_b).unwrap_or_else(|e| panic!("skel full: B1 witness: {e:?}"));

    let fr = {
        wd::secret_host_copy("b1_early_h");
        let h = p.download_base_secret(&mlp.h);
        crate::resident::mlp::sound::option_c_hfracs_of(&h, mlp.h_frac, mlp.h_op_block)
    };
    let nb = 1usize << n_b;
    let fb = crate::gpu1to1::ak3_b1::u32s(&d.cols.fb.download_on(eng.stream()).unwrap_or_else(|e| panic!("skel full: fb: {e:?}")), nb);
    // (a) and (b): block fracs, then F, F_lo and h_s against the port's mlp.h_op rows
    wd::b1_ledger_check(&fb, &fr, d.cols.f, d.cols.f_lo, mlp.h_op_frac, mlp.h_s).unwrap_or_else(|e| panic!("{e}"));
    // (c) the operand: VAL 2^-F against the port's h_op words
    {
        use ark_ff::Field;
        let inv_f = crate::spec_gl::to_u64(B::from(2u64).pow([u64::from(d.cols.f)]).inverse().expect("2^F is invertible"));
        let hop = crate::gpu1to1::mirror::from_resident(&mlp.h_op).unwrap_or_else(|| panic!("skel full: mlp.h_op is not device resident"));
        wd::b1_operand_check(&eng, &d, &hop, inv_f)
            .unwrap_or_else(|e| panic!("skel full: B1 codes and the port's h_op disagree: {e:?}"));
    }
    fi.h_b1 = Some(fl::MlpHB1In { h_an: mlp.h_frac, n_vars: n_h as usize, n_c, f_lo: d.cols.f_lo, f: d.cols.f });
    d
}

/// `ZKML_WITDEV`: the B1 columns and signed cells made once on the device and
/// kept for the layer prover's `begin` and `cast_b1` (host form stays today).
#[cfg(feature = "cuda_kernels")]
fn witdev_b1(
    p: &mut GpuPipeline,
    inst: &CastInst,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    w: &[B],
    layer: u16,
    epoch: u64,
) {
    use crate::gpu1to1::witdev as wd;
    // The B1 site stays open-only (item L5 is held): a lifted ZKML_WITDEV makes no engine and no upload here.
    if !witdev_on() || crate::v4_route::open_only().is_err() {
        return;
    }
    let (Some(m), Some(n_b)) = (inst.mlph.as_ref(), inst.n_b()) else { return };
    let _r = crate::nvtx::range("witdev.b1");
    let t0 = std::time::Instant::now();
    let n = w.len();
    let run = || -> Result<wd::DevB1, wd::WitErr> {
        let eng = crate::gpu1to1::ak3::Eng::new()?;
        let (x, wf) = match crate::gpu1to1::mirror::from_resident(&mlp.h) {
            Some(v) if v.len() == n => (v, inst.p.wide_frac),
            _ => (
                crate::gpu1to1::mirror::view_or_upload(w).map_err(|_| wd::WitErr::Shape("witdev: b1 upload"))?,
                0,
            ),
        };
        wd::b1_site(&eng, &x, wf, m.n_c, n_b as u32)
    };
    match run() {
        Ok(mut d) => {
            d.epoch = epoch;
            wd::stash_b1((layer, inst.p.kind, inst.p.instance), d);
            eprintln!("[WITDEV] b1 cells 2^{} {:.3} s", inst.n(), t0.elapsed().as_secs_f64());
        }
        Err(wd::WitErr::B1(e)) => panic!("{e:?}"),
        Err(e) => eprintln!("[WITDEV-FALLBACK] b1: {e:?}"),
    }
}

#[cfg(not(feature = "cuda_kernels"))]
fn witdev_b1(_: &mut GpuPipeline, _: &CastInst, _: &crate::resident::mlp::sound::MlpHalfWitness, _: &[B], _: u16, _: u64) {}

/// `M_R` counts of a device-held requant head: the device tables added into
/// the host `M_R` at the widths' bases. Heads in `folded` are already in `mr_part`.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn req_mr_hook_skip(stl: &'static LayerStmt, folded: std::collections::HashSet<usize>) -> harness::ReqDevHook {
    Rc::new(move |heads, _bases, mr: &mut [u64]| {
        let rem: Vec<usize> = heads.iter().copied().filter(|h| !folded.contains(h)).collect();
        if rem.is_empty() {
            return;
        }
        crate::gpu1to1::req_dev::mr_add(stl.layer, &rem, stl, mr).unwrap_or_else(|e| panic!("REQDEV M_R: {e}"));
    })
}

/// The host exp heads of [`exp_stage`] until a `Lent` takes them: zeroed at drop
/// (a panic unwind included) unless [`HeadsGuard::into_inner`] hands them on.
pub(crate) struct HeadsGuard(pub(crate) Vec<zkml_reduction::fasr_next::harness::exp_prove::ExpHeadWit>);

impl HeadsGuard {
    pub(crate) fn into_inner(mut self) -> Vec<zkml_reduction::fasr_next::harness::exp_prove::ExpHeadWit> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for HeadsGuard {
    fn drop(&mut self) {
        let mut w = ExpWitness { heads: std::mem::take(&mut self.0) };
        #[cfg(test)]
        if heads_guard_test::off() {
            return heads_guard_test::note(&w, false);
        }
        w.scrub();
        #[cfg(test)]
        heads_guard_test::note(&w, true);
    }
}

/// Test hooks of [`HeadsGuard`] (per thread): a knob that disarms it and its counts.
#[cfg(test)]
pub(crate) mod heads_guard_test {
    use super::{ExpWitness, Secret};
    use std::cell::Cell;
    thread_local! {
        static OFF: Cell<bool> = const { Cell::new(false) };
        static SCRUBBED: Cell<u64> = const { Cell::new(0) };
        static DIRTY: Cell<u64> = const { Cell::new(0) };
    }
    /// Disarms the guard on this thread (the control arm).
    pub(crate) fn set_off(on: bool) {
        OFF.with(|c| c.set(on));
    }
    pub(super) fn off() -> bool {
        OFF.with(|c| c.get())
    }
    /// (guards that scrubbed heads, guards whose heads read back nonzero after the drop) on this thread; resets both.
    pub(crate) fn take_counts() -> (u64, u64) {
        (SCRUBBED.with(|c| c.replace(0)), DIRTY.with(|c| c.replace(0)))
    }
    pub(super) fn note(w: &ExpWitness, scrubbed: bool) {
        if w.heads.is_empty() {
            return;
        }
        if scrubbed {
            SCRUBBED.with(|c| c.set(c.get() + 1));
        }
        if !w.is_zero() {
            DIRTY.with(|c| c.set(c.get() + 1));
        }
    }
}

/// The exp witness of every head (device or host), and the `D_b` ledger.
fn exp_stage(p: &mut GpuPipeline, cap: &AttnCapture, fi: &FullIn) -> (Vec<zkml_reduction::fasr_next::harness::exp_prove::ExpHeadWit>, Vec<Vec<Vec<u64>>>) {
    let r_ew = crate::nvtx::range("c3.p2.exp_wit");
    let t_ew = std::time::Instant::now();
    let mut heads = HeadsGuard(Vec::with_capacity(cap.heads.len()));
    let mut denoms = Vec::with_capacity(cap.heads.len());
    // Downloads on this thread; D1's witness of EXP_WIT_HEADS heads at a time in parallel.
    const EXP_WIT_HEADS: usize = 8;
    let mut wdev = exp_dev_new(fi, cap);
    if let Some(outs) = exp_dev_kattn(&mut wdev, cap, fi) {
        for (ew1, d) in outs {
            heads.0.extend(ew1.heads);
            denoms.push(d);
        }
    }
    for hcs in cap.heads.chunks(EXP_WIT_HEADS) {
        if exp_dev_is_kattn(&wdev) {
            break;
        }
        use rayon::prelude::*;
        if let Some(outs) = exp_dev_heads(&mut wdev, hcs, fi) {
            for (ew1, d) in outs {
                heads.0.extend(ew1.heads);
                denoms.push(d);
            }
            continue;
        }
        hcs.iter().for_each(lean_guard);
        let ins: Vec<(HostView<'_>, HostView<'_>)> =
            hcs.iter().map(|hc| (base_view(p, &hc.scaled), base_view(p, &hc.exp))).collect();
        let outs: Vec<(ExpWitness, Vec<Vec<u64>>)> = hcs
            .par_iter()
            .zip(ins.par_iter())
            .map(|(hc, (sc, ex))| crate::skel::exp_witness_from(fi.ns, fi.nd, &fi.cfg, sc, &cap.mask, ex, &hc.denom))
            .collect();
        for (ew1, d) in outs {
            heads.0.extend(ew1.heads);
            denoms.push(d);
        }
    }
    let on_dev = wdev.is_some();
    exp_dev_end(wdev, fi.layer);
    drop(r_ew);
    eprintln!("[WIT-WALL] c3.p2.exp_wit {:.3} s (device {on_dev})", t_ew.elapsed().as_secs_f64());
    (heads.into_inner(), denoms)
}

/// 1 layer's witnesses, phase-1 stacks and commitments from its capture.
/// `main`: `None` commits the C2' main now (P2); `Some(root, ..)` is a P4
/// rebuild, whose opening redoes the main commitment and checks that root.
struct Built {
    lent: Lents,
    roots: Vec<(u32, Root)>,
    denoms: Vec<Vec<Vec<u64>>>,
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    v6_den_state: Option<crate::den_slots::LayerDenState>,
    states: States,
    c2p: Option<C2pP>,
    /// The C2' main commitment is still to be made (P2, `commit_main`).
    pending_main: bool,
    /// The thread-local hooks of this build, re-set when a cached layer runs P4.
    hooks: Hooks,
}

type Hooks = (harness::CommitHook, Option<harness::C2pHook>);

/// R2' census, open profile only (it prints Secret-derived V codes): per KV
/// group, the cap from the largest row sum of its heads against the largest V
/// code the engine made, with the margin in bits.
fn v_cap_census(cap: &AttnCapture, fi: &FullIn) {
    use zkml_reduction::fasr_next::cast_table::mag;
    if crate::v4_route::open_only().is_err() || fi.n_kv == 0 || fi.n_q % fi.n_kv != 0 || cap.kv.len() != fi.n_kv {
        return;
    }
    let per = fi.n_q / fi.n_kv;
    let caps = fl::v_group_caps(fi);
    for g in 0..fi.n_kv {
        let dmax = fi.denoms[g * per..(g + 1) * per].iter().flatten().flatten().copied().max().unwrap_or(0);
        let seen = cap.kv[g].v_q.iter().map(|f| (u32::from(f.exp) << 3) | u32::from(f.mantissa)).max().unwrap_or(0);
        let kc = caps.as_ref().map_or(0, |c| c[g]);
        let (mc, ms) = (mag(kc), mag(seen));
        let margin = if mc > 0 && ms > 0 { (mc as f64 / ms as f64).log2() } else if ms == 0 { f64::INFINITY } else { f64::NEG_INFINITY };
        eprintln!(
            "[VCAP] layer={} kv_group={g} avn={} v_s={} max_D_r={dmax} r2p_v_cap={} cap_code={kc} max_abs_v_code={} max_code={seen} margin_bits={margin:.3}",
            fi.layer,
            fi.out_frac,
            fi.v_pre_frac,
            mc as f64 / 512.0,
            ms as f64 / 512.0
        );
    }
}

#[cfg(test)]
thread_local! {
    static SCRUB_DENOM_AUDIT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
fn audit_scrubbed_slice(buf: &[u64]) {
    let mut nonzero = 0usize;
    for i in 0..buf.len() {
        // SAFETY: `buf` is live inside `Drop::drop(&mut self)` before field drop frees the Vec.
        let v = unsafe { std::ptr::read_volatile(buf.as_ptr().add(i)) };
        if v != 0 {
            nonzero += 1;
        }
    }
    SCRUB_DENOM_AUDIT.with(|c| {
        let (w, nz) = c.get();
        c.set((w + buf.len(), nz + nonzero));
    });
}

/// RAII unwind-safe scrub guard for 3D host denominator staging (`heads x blocks x rows`).
struct ScrubbedDenoms3D {
    data: Vec<Vec<Vec<u64>>>,
    scrub: bool,
}

impl Drop for ScrubbedDenoms3D {
    fn drop(&mut self) {
        if self.scrub {
            for dh in &mut self.data {
                for b in dh {
                    zkml_reduction::wipe::scrub_vec(b);
                    #[cfg(test)]
                    audit_scrubbed_slice(b);
                }
            }
        }
    }
}

/// RAII unwind-safe scrub guard for per-head host denominator staging (`heads x rows`).
struct ScrubbedDenoms2D {
    data: Vec<Vec<u64>>,
    scrub: bool,
}

impl Drop for ScrubbedDenoms2D {
    fn drop(&mut self) {
        if self.scrub {
            for dh in &mut self.data {
                zkml_reduction::wipe::scrub_vec(dh);
                #[cfg(test)]
                audit_scrubbed_slice(dh);
            }
        }
    }
}

fn build(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &AttnCapture,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    tail: Option<&MlpTail<'_>>,
    mut fi: FullIn,
    main: Option<([u8; 32], u32, u32)>,
) -> Built {
    sk::layer_profile_ok().unwrap_or_else(|e| panic!("{e}"));
    let v6 = zkml_verifier::fasr_next::is_v6zk(sk::stmt_version());
    // Secret-class residual (CC-07/CC-14): base host `ExpWitness` (incl. `hw.smax`) and `denoms_raw`;
    // at 0xF6 `denoms_raw` wraps in RAII `ScrubbedDenoms3D` for volatile scrub on drop/unwind.
    let (heads, denoms_raw_vec) = exp_stage(p, cap, &fi);
    let denoms_raw = ScrubbedDenoms3D { data: denoms_raw_vec, scrub: v6 };
    let ew = Lent::new(Box::new(ExpWitness { heads }));
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let (denoms, v6_den_state) = if v6 {
        use crate::den_slots::{DenSlotShape, LayerDenState, LiveDenProveCfg, ScrubbedHostU64};
        let n_heads = denoms_raw.data.len();
        let nb = denoms_raw.data.first().map_or(0, Vec::len);
        let slot_shape = DenSlotShape::new(fi.ns, n_heads, nb).expect("skel full 0xF6: den slot shape");
        let cfg = LiveDenProveCfg::new(fi.layer as u32, slot_shape).expect("skel full 0xF6: layer < 16");
        // Secret-class residual (CC-07/CC-14): host `d_flat` wraps in `ScrubbedHostU64` (volatile wipe
        // on drop/unwind) until attention forward exports `D_b` directly on device.
        let d_flat = ScrubbedHostU64::new(
            denoms_raw.data.iter().flat_map(|dh| dh.iter().flat_map(|b| b.iter().copied())).collect(),
        );
        let st_obj = crate::gpu1to1::ak3_mem::Stream::compute();
        let d_dev = LayerDenState::upload_scrubbed_host(d_flat, st_obj)
            .expect("skel full 0xF6: upload denoms");
        // 4C (T40): `Display` carries `NAME_DEN_RANGE_FAIL` on a D outside [1, 2^32] (`expect` printed `Debug`).
        let ds = LayerDenState::pack_layer_den_dev(cfg, &d_dev, st_obj)
            .unwrap_or_else(|e| panic!("skel full 0xF6: pack_layer_den_dev: {e}"));
        drop(d_dev);
        // Zero unsalted Den digests: Den columns bind solely via salted C2' oracle-1 commitment.
        (Vec::new(), Some(ds))
    } else {
        fi.denoms = denoms_raw.data.clone();
        (denoms_raw.data.clone(), None)
    };
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let denoms = if v6 {
        Vec::new()
    } else {
        fi.denoms = denoms_raw.data.clone();
        denoms_raw.data.clone()
    };
    let r_cw = crate::nvtx::range("c3.p2.cast_wit");
    let t_cw = std::time::Instant::now();
    let v4_b1 = zkml_verifier::fasr_next::base_version(sk::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 && fi.mlp_half.is_some();
    #[cfg(feature = "cuda_kernels")]
    let b1_epoch = crate::gpu1to1::witdev::next_epoch();
    #[cfg(not(feature = "cuda_kernels"))]
    let b1_epoch = 0u64;
    let use_b1_dev = v4_b1 && b1_dev_skip(fi.layer);
    let skip_b1 = use_b1_dev || (v4_b1 && b1_host_skip(fi.layer));
    if use_b1_dev {
        eprintln!("[P2CB1] b1 device staged (layer {}) n=1", fi.layer);
    } else if skip_b1 {
        eprintln!("[WITDEV] b1 host build skipped (layer {}) n=1", fi.layer);
    }
    // CC-70: the exact 0xF6 B1 witness is the device floor form only (P2CB1, b1_witness_at).
    assert!(
        !(v4_b1 && zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) && !use_b1_dev),
        "{}: layer {}: the 0xF6 B1 witness needs the device floor form (ZKML_B1_DEV on a P2GPU layer)",
        zkml_verifier::ew_guard::NAME_H_OP_CLASS,
        fi.layer
    );
    #[cfg(feature = "cuda_kernels")]
    let early_b1 = if use_b1_dev {
        Some(p2c_b1_early(mlp, &mut fi))
    } else if skip_b1 {
        Some(witdev_b1_early(p, mlp, &mut fi))
    } else {
        None
    };
    let b1 = (v4_b1 && !skip_b1).then(|| {
        let l = b1_layer(p, mlp);
        eprintln!(
            "[SKEL] B1 mlp.h staged: n_h {} blocks 2^{} F_lo {} F {} limbs/leg {}",
            l.n_h(),
            l.n_b(),
            l.f_lo(),
            l.f(),
            l.k()
        );
        fi.h_b1 = Some(fl::MlpHB1In {
            h_an: mlp.h_frac,
            n_vars: l.n_h(),
            n_c: mlp.h_op_block.trailing_zeros(),
            f_lo: l.f_lo(),
            f: l.f(),
        });
        l
    });
    if fl::r2p_on(sk::stmt_version()) {
        assert!(fl::v_group_caps(&fi).is_some(), "attention value cap: no V code passes at the largest row sum (layer {})", fi.layer);
        if main.is_none() {
            v_cap_census(cap, &fi);
        }
    }
    let st = Lent::new(Box::new(fl::full_stmt(&fi).expect("skel full: the layer statement")));
    // SAFETY: `st` lives in the returned `Lents` with every borrower of it.
    let stl: &'static LayerStmt = unsafe { st.get() };
    // Exact 0xF6: the Den cells bind via this layer's C2' main commit, so their fill hook is
    // registered before it; the restore and a redo then write the same cells.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if let (Some(slots), Some(ex)) = (v6_den_state.as_ref().and_then(|ds| ds.slots()), stl.exp.as_ref()) {
        let shape = zkml_verifier::db_commit::DenShape::new(ex.log_s as u32, stl.exp_heads(), ex.blocks().len())
            .unwrap_or_else(|e| panic!("skel full 0xF6: DenShape {e:?}"));
        let s = crate::gpu1to1::ak3_mem::Stream::compute();
        crate::gpu1to1::ak3_v6den::register_layer_fill_from_den_slots(stl.version, u32::from(stl.layer), shape, slots, ex.clone(), s)
            .unwrap_or_else(|e| panic!("skel full 0xF6: Den fill hook: {e}"));
    }
    let mut b1_dev_hold: Option<B1DevHold> = None;
    #[cfg(feature = "cuda_kernels")]
    if let Some(mut d) = early_b1 {
        d.epoch = b1_epoch;
        let inst = stl.casts.iter().find(|c| c.b1.is_some()).expect("skel full: the B1 instance");
        assert_eq!(inst.p.wide_frac, mlp.h_frac, "skel full: B1 wide frac and mlp.h_frac disagree");
        assert_eq!(stl.layer, fi.layer, "skel full: the statement's layer and the build's layer disagree");
        // No B1Sim may be on the thread: a host fallback then refuses by name instead of reading another layer's.
        assert!(!harness::b1_sim_is_set(), "skel full: layer {} skips its B1 witness while another is held", fi.layer);
        crate::gpu1to1::witdev::stash_b1((fi.layer, inst.p.kind, inst.p.instance), d);
        b1_dev_hold = Some(B1DevHold(fi.layer, b1_epoch));
    }
    let hold: Option<(u16, u64)> = site_hold(fi.layer).then_some((fi.layer, b1_epoch));
    if hold.is_some() && b1_dev_hold.is_none() {
        // Unread cast entries go with the layer state, also on a panic unwind.
        b1_dev_hold = Some(B1DevHold(fi.layer, b1_epoch));
    }
    let mut lap_b1 = Lap::new();
    let lean = v4stage_on();
    let mut b1_w: Option<SecretVec<usize>> = b1.as_ref().map(|l| {
        use rayon::prelude::*;
        SecretVec::new(if lean {
            l.index_column().par_iter().map(|&i| i as usize).collect()
        } else {
            l.index_column().iter().map(|&i| i as usize).collect()
        })
    });
    lap_b1.lap("index");
    let mut b1_hold = None;
    if let Some(l) = b1 {
        // Nesting: the layer before this one has dropped its witness.
        assert!(!harness::b1_sim_is_set(), "skel full: layer {} sets its B1 witness while another is held", fi.layer);
        eprintln!("[V4STAGE] b1 sim set layer {}", fi.layer);
        b1_hold = Some(B1Hold(fi.layer, b1_epoch));
        if lean {
            // The device prover reads no B1Sim column of the layer; the host
            // phase 1 commits OH and the block columns (moved, not cloned).
            harness::set_b1_sim(Some(l.into_sim_lean()));
            lap_b1.lap("sim_lean");
        } else {
            harness::set_b1_sim(Some(l.sim()));
            lap_b1.lap("sim");
            *B1_STAGED.lock().unwrap_or_else(|e| e.into_inner()) = Some(l);
            lap_b1.lap("staged");
        }
        lap_b1.emit("b1_stage");
    }
    // A refusal at a later site unwinds through the hold: no secret left.
    let mut wits = WitsHold(Vec::new());
    let mut wd_eng = WdEngSlot::new(stl.casts.len());
    stl.casts
        .iter()
        .map(|inst| {
            let i = inst.p.instance as usize;
            let (wide, out): (&DeviceResident<B>, &[Fp8]) = match inst.p.kind {
                cast_kind::N1_WIDE => (&cap.n1_wide, &cap.n1_q),
                cast_kind::Q_ROPED => (&cap.heads[i].q_roped, &cap.heads[i].q_q),
                cast_kind::K => (&cap.kv[i].k_roped, &cap.kv[i].k_q),
                cast_kind::V => (&cap.kv[i].v_pre, &cap.kv[i].v_q),
                cast_kind::H if inst.b1.is_some() && skip_b1 => {
                    // Held on the device: nothing reads the host form (P2GPU skips it).
                    return CastWitness { w: Vec::new(), codes: Vec::new(), leg_codes: None };
                }
                cast_kind::H if inst.b1.is_some() => {
                    return b1_witness(p, inst, mlp, b1_w.take().expect("skel full: the staged B1 layer"), fi.layer, b1_epoch)
                }
                cast_kind::H => return option_c_witness(p, inst, mlp),
                cast_kind::X2 => {
                    let po = match cap.x2_q_dev.as_ref() {
                        Some(c) => PortOut::DevBf16(c),
                        None => PortOut::Bf16(&cap.x2_q),
                    };
                    return v4_site_witness(p, inst, &cap.x2_wide, po, hold, &mut wd_eng);
                }
                cast_kind::NORMED => {
                    let e = mlp.normed_edge.as_ref().expect("skel full: the input operand edge");
                    return v4_site_witness(p, inst, &mlp.normed, PortOut::Fp8(&e.q), hold, &mut wd_eng);
                }
                cast_kind::GATE => return v4_site_witness(p, inst, &mlp.gate, PortOut::None, hold, &mut wd_eng),
                cast_kind::MLP_OUT => {
                    let tl = tail.expect("skel full: the layer tail");
                    let po = match tl.out_c_q_dev {
                        Some(c) => PortOut::DevBf16(c),
                        None => PortOut::Bf16(tl.out_c_q),
                    };
                    return v4_site_witness(p, inst, &mlp.out, po, hold, &mut wd_eng);
                }
                cast_kind::X3 => {
                    let tl = tail.expect("skel full: the layer tail");
                    let po = match tl.x3_q_dev {
                        Some(c) => PortOut::DevBf16(c),
                        None => PortOut::Bf16(tl.x3_q),
                    };
                    return v4_site_witness(p, inst, tl.x3_wide, po, hold, &mut wd_eng);
                }
                k => panic!("skel full: no witness for cast kind {k:#x}"),
            };
            cast_witness(p, inst, wide, out, hold, &mut wd_eng)
        })
        .for_each(|w| wits.0.push(w));
    wd_eng.drain();
    drop(r_cw);
    #[cfg(feature = "cuda_kernels")]
    if crate::v4_route::open_only().is_err() && witdev_on() {
        let (res, mir, host) = crate::gpu1to1::witdev::census_take();
        eprintln!("[WITDEV-CENSUS] layer {} x resident {res} host_mirror {mir} private_host_form {host}", fi.layer);
    }
    eprintln!("[V4STAGE] cast_wit_total {:.3}", t_cw.elapsed().as_secs_f64());
    let w_cw = t_cw.elapsed().as_secs_f64();
    let t_rw = std::time::Instant::now();
    let r_rw = crate::nvtx::range("c3.p2.req_wit");
    // REQDEV: the witness on the device (C2' main cells on the device, held exp
    // witness; open profile, or a private profile with a LIFTED row); a head the
    // device refuses is built here under the open profile only.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    {
        if crate::gpu1to1::req_dev::on() {
            crate::gpu1to1::req_dev::allowed().unwrap_or_else(|e| panic!("{e}"));
        }
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let mut rdev: Option<crate::gpu1to1::req_dev::ReqSet> =
        (!v6 && crate::gpu1to1::req_dev::on() && dev_on() && sk::stages().c2p && crate::gpu1to1::wit_dev::held_on())
            .then(|| {
                let mut set = crate::gpu1to1::req_dev::ReqSet::new().unwrap_or_else(|e| panic!("REQDEV: {e}"));
                set.reserve(&stl.reqs).unwrap_or_else(|e| panic!("REQDEV: {e}"));
                set
            });
    #[allow(unused_mut)]
    let mut rws: Vec<ReqWitness> = {
        let mut ups = Vec::with_capacity(cap.heads.len());
        // Secret-class note: `cap.heads[].denom` is an existing base host field; our staging copy
        // `head_ds` is wrapped in RAII `ScrubbedDenoms2D` (volatile wipe on normal drop and unwind).
        let mut head_ds = ScrubbedDenoms2D { data: Vec::with_capacity(cap.heads.len()), scrub: v6 };
        for (h, (hc, ri)) in cap.heads.iter().zip(&stl.reqs).enumerate() {
            let up = ri.p.out_frac.checked_sub(ri.p.num_frac).expect("skel full: out_frac >= num_frac");
            let d: Vec<u64> = hc.denom.iter().map(|&x| u64::try_from(x).expect("D fits u64")).collect();
            head_ds.data.push(d);
            let d_ref = head_ds.data.last().unwrap();
            if v6 {
                assert!(
                    d_ref.iter().copied().eq(denoms_raw.data[h].iter().flat_map(|b| b.iter().copied())),
                    "skel full 0xF6: requant D = exp D_b of head {}",
                    ri.p.head
                );
            } else {
                assert_eq!(d_ref, &ri.d, "skel full: requant D = exp D_b of head {}", ri.p.head);
            }
            ups.push(up);
        }
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        let batched_av: Option<Vec<Result<crate::gpu1to1::req_dev::DevHead, u32>>> =
            if let Some(set) = rdev.as_mut() {
                let views: Option<Vec<_>> = cap
                    .heads
                    .iter()
                    .zip(&stl.reqs)
                    .map(|(hc, ri)| {
                        crate::gpu1to1::mirror::from_resident(&hc.av)
                            .filter(|v| v.len() == (1usize << ri.p.n_vars))
                    })
                    .collect();
                if let Some(vs) = views {
                    let items: Vec<_> = cap
                        .heads
                        .iter()
                        .zip(&stl.reqs)
                        .zip(vs.iter())
                        .zip(ups.iter())
                        .map(|(((hc, ri), v), &up)| (ri, v.ptr(), v.len(), hc.num_frac, up))
                        .collect();
                    match set.build_heads_av(&items, stl.rt) {
                        Ok(res) => Some(res),
                        Err(e) => {
                            crate::gpu1to1::req_dev::fallback(stl.layer, 0, &e).unwrap_or_else(|t| panic!("{t}"));
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        let mut batched_av_iter = batched_av.map(|v| v.into_iter());
        let out_rws: Vec<ReqWitness> = cap.heads
            .iter()
            .zip(&stl.reqs)
            .zip(ups.iter())
            .enumerate()
            .map(|(h, ((hc, ri), &up))| {
                use rayon::prelude::*;
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                if let Some(set) = rdev.as_mut() {
                    use crate::gpu1to1::req_dev as rd;
                    let built = if let Some(res) = batched_av_iter.as_mut().and_then(Iterator::next) {
                        Ok(res)
                    } else {
                        set.build_head(ri, stl.rt, &hc.num_int, up)
                    };
                    match built {
                        Ok(Ok(hd)) => {
                            set.push(Some(hd));
                            return ReqWitness { cols: Default::default(), d: ri.d.clone() };
                        }
                        Ok(Err(e)) => rd::fallback(stl.layer, h, &rd::ReqSet::why(e)).unwrap_or_else(|t| panic!("{t}")),
                        Err(e) => rd::fallback(stl.layer, h, &e).unwrap_or_else(|t| panic!("{t}")),
                    }
                    set.push(None);
                }
                let decoded: SecretVec<i128>;
                let num_slice: &[i128] = if hc.num_int.is_empty() {
                    let avv = p.materialize_secret(&hc.av).into_secret_vec();
                    decoded = SecretVec::new(
                        avv.par_iter()
                            .map(|&v| {
                                let (neg, mag) = crate::wide::decompose_exact_dyadic::<B>(
                                    v,
                                    hc.num_frac,
                                    crate::scale::MANTISSA_BITS,
                                )
                                .expect("skel full: av exact dyadic decode");
                                if neg { -(mag as i128) } else { mag as i128 }
                            })
                            .collect(),
                    );
                    &decoded
                } else {
                    &hc.num_int
                };
                let z: Vec<i128> = num_slice
                    .par_iter()
                    .map(|&n| n.checked_shl(up).expect("skel full: numerator scaling"))
                    .collect();
                let d_slice: &[u64] = if v6 { &head_ds.data[h] } else { &ri.d };
                harness::req_witness_honest(ri, stl.rt, &z, d_slice)
            })
            .collect();
        drop(head_ds);
        out_rws
    };
    drop(denoms_raw);
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let req_hold: Option<ReqHold> = rdev.and_then(|set| {
        let nd = rws.iter().filter(|r| r.cols[0].is_empty()).count();
        eprintln!("[REQDEV] layer {}: {nd} of {} requant heads on the device, {} host", stl.layer, rws.len(), rws.len() - nd);
        if nd > 0 {
            let inst_id = crate::gpu1to1::req_dev::install(stl.layer, set);
            Some(ReqHold(stl.layer, inst_id))
        } else {
            set.finish().unwrap_or_else(|e| panic!("REQDEV: {e}"));
            None
        }
    });
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let req_hold: Option<ReqHold> = None;
    drop(r_rw);
    eprintln!("[GRB] layer {} cast_wit {w_cw:.3} s, req_wit {:.3} s", fi.layer, t_rw.elapsed().as_secs_f64());
    let states: States = Rc::new(RefCell::new(HashMap::new()));
    let c2p_on = sk::stages().c2p;
    let stacks: Stacks = Rc::new(RefCell::new(HashMap::new()));
    // C2': phase 1's main stacks move out of the oracle after it returns
    // (only verifier code reads `Oracle::msgs`); a later main commit is copied.
    let p1_done = Rc::new(std::cell::Cell::new(false));
    let hook: harness::CommitHook = {
        let (states, queries, stacks, p1_done) = (states.clone(), pcs.queries, stacks.clone(), p1_done.clone());
        Rc::new(move |id, msg: &[B], nv: usize| {
            if c2p_on && fl::is_main(id) {
                // C2': kept for the main commitment; P2 absorbs only its root.
                if p1_done.get() {
                    let _r = crate::nvtx::range("c3.c2p.stack_copy");
                    stacks.borrow_mut().insert(id, (msg.to_vec(), nv));
                }
                return [0u8; 32];
            }
            let nvt = nv + zero_ext(nv);
            let mut ev = msg.to_vec();
            ev.resize(1usize << nvt, B::from(0u64));
            let lp = LigeroPcs { queries };
            let (ps, c) = <LigeroPcs as MultilinearPcs<B>>::commit_with_pad(&lp, &ev, nvt, 0);
            assert!(!c.hide, "skel full: open profile commits carry no pad");
            states.borrow_mut().insert(id, ps);
            c.root
        })
    };
    harness::set_commit_hook(Some(hook.clone()));
    let wits = Lent::new(std::mem::take(&mut wits.0).into_boxed_slice());
    let rws = Lent::new(rws.into_boxed_slice());
    // SAFETY: as `stl`.
    let (wl, rl, el) = unsafe { (wits.get(), rws.get(), ew.get()) };
    let r_ph = crate::nvtx::range("c3.p2.phase1");
    let t_ph = std::time::Instant::now();
    // ZKML_P2GPU: the cast columns of a version-4 layer outside the keep window are built on the
    // device (a kept layer keeps its host state from P2 to P4; at nl > 1 and keep 0 the last
    // layer builds on the device too).
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let (dev_spec, folded_req_mr): (Option<harness::P1DevSpec>, std::collections::HashSet<usize>) =
        if p2gpu_device_layer(stl.layer, NL.with(|n| n.get())) {
            let (dmap, dlog_n, _) = fl::c2p_main(stl);
            let req_heads: Vec<usize> = if req_hold.is_some() {
                rl.iter().enumerate().filter(|(_, rw)| rw.cols[0].is_empty()).map(|(h, _)| h).collect()
            } else {
                Vec::new()
            };
            crate::gpu1to1::p2dev::clear_mr_den();
            if let Some(slots) = v6_den_state.as_ref().and_then(|ds| ds.slots()) {
                crate::gpu1to1::p2dev::stage_mr_den(stl.layer, slots).unwrap_or_else(|e| panic!("skel full p2gpu: {e}"));
            }
            let built = crate::gpu1to1::p2dev::build_casts_with_req_mr(
                stl,
                wl,
                &dmap,
                dlog_n,
                sk::stmt_version(),
                main.is_some(),
                &req_heads,
                c2p_on,
            );
            crate::gpu1to1::p2dev::clear_mr_den();
            match built {
                Ok(Some(mut dc)) => {
                    let held = dc.held.clone();
                    let folded = std::mem::take(&mut dc.req_mr_heads);
                    let mr_part = std::mem::replace(&mut dc.mr_part, zkml_reduction::wipe::SecretVec::new(Vec::new()));
                    (Some(harness::P1DevSpec { skip_cast: held, mr_part, holder: Box::new(dc) }), folded)
                }
                Ok(None) => (None, std::collections::HashSet::new()),
                Err(e) => panic!("skel full p2gpu: {e}"),
            }
        } else {
            (None, std::collections::HashSet::new())
        };
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if req_hold.is_some() {
        harness::set_req_dev_hook(Some(req_mr_hook_skip(stl, folded_req_mr)));
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let dev_spec: Option<harness::P1DevSpec> = None;
    let mut ph = Lent::new(Box::new(match dev_spec {
        Some(sp) => harness::phase1_dev(stl, wl, rl, Some(el), sp),
        None => harness::phase1_x(stl, wl, rl, Some(el)),
    }));
    harness::set_req_dev_hook(None);
    if c2p_on {
        // SAFETY: as `stl`; no other borrow of the phase-1 state is live here.
        let phm = unsafe { ph.get_mut() };
        let mut sb = stacks.borrow_mut();
        let ids: Vec<CommitId> = phm.oracle.msgs.keys().copied().filter(|&id| fl::is_main(id)).collect();
        for id in ids {
            let m = phm.oracle.msgs.remove(&id).expect("listed above");
            sb.insert(id, m);
        }
    }
    p1_done.set(true);
    drop(r_ph);
    eprintln!("[C3P] phase1 {:.3} s", t_ph.elapsed().as_secs_f64());
    // SAFETY: as `stl`.
    let mut roots = unsafe { ph.get() }.roots.clone();
    let ids: Vec<u32> = sk::p2_ids(stl).iter().map(|x| x.0).collect();
    let got: Vec<u32> = roots.iter().map(|x| x.0).collect();
    assert_eq!(ids, got, "skel full: phase-1 ids");
    let mut c2p = None;
    let mut c2p_hook: Option<harness::C2pHook> = None;
    let mut pending_main = false;
    if c2p_on {
        use zkml_reduction::fasr_next::c2p::pcs;

        let shapes = fl::c2p_shapes(stl).unwrap_or_else(|e| panic!("skel full c2p: {e}"));
        fl::c2p_statement(stl.layer, &shapes, sk::c2p_mode()).unwrap_or_else(|e| panic!("skel full c2p: {e}"));
        let ys: YComs = Rc::new(RefCell::new(HashMap::new()));
        let be = Backend::new();
        let yh = y_hook(stl.layer, shapes.clone(), ys.clone(), be);
        harness::set_c2p_hook(Some(yh.clone()));
        c2p_hook = Some(yh);
        let (map, log_n, log_m) = fl::c2p_main(stl);
        let h = hiding_layer();
        let cfg = pcs::CommitCfg { layer: u32::from(stl.layer), oracle: 1, salted: h, zk: h, zk_e: h };
        // P2 commits the main in `commit_main`, after the caller frees device room.
        let (root, pending) = match main {
            None => ([0u8; 32], true),
            Some((root, ln, lm)) => {
                assert_eq!((ln, lm), (log_n, log_m), "skel full c2p: the rebuilt main shape");
                (root, false)
            }
        };
        pending_main = pending;
        let com = RefCell::new(None);
        roots.clear();
        c2p = Some(C2pP { map, com, main: (root, log_n, log_m, cfg), stacks, ys, shapes, be });
    }
    Built {
        lent: Lents { st, ph, wits, rws, ew, b1_hold, req_hold, b1_dev_hold },
        roots,
        denoms,
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        v6_den_state,
        states,
        c2p,
        pending_main,
        hooks: (hook, c2p_hook),
    }
}

/// The C2' main commitment of a P2 build: its cells from the stacks, then the
/// commit; the cells are zeroed after it.
fn commit_main(b: &mut Built) {
    if !b.pending_main {
        return;
    }
    let cp = b.c2p.as_mut().expect("skel full c2p: a pending main without C2'");
    let (_, log_n, log_m, cfg) = cp.main;
    if cfg.layer == 0 {
        // Leftovers of an aborted proof go before this proof's first layer, whatever it keeps.
        KEPT_MAIN.with(|k| k.borrow_mut().clear());
    }
    // SAFETY: `b.lent.ph` is alive and no other borrow of the phase-1 state is live here.
    let arena = take_arena(unsafe { b.lent.ph.get_mut() });
    let mut com = main_commit(cp.be, &cp.map, &cp.stacks, log_n, log_m, cfg, false, arena);
    // SAFETY: as above.
    check_dev_scrub(unsafe { b.lent.ph.get_mut() });
    eprintln!("[SKEL] C2' main commitment: {} columns, 2^{log_n} cells ({} used), m = 2^{log_m}", cp.map.main.slots.len(), cp.map.main.cells);
    {
        let slot = (1u64 << log_n) - (1 << 20);
        eprintln!("[MGLUE] layer {} data end {} slot start {slot} margin {} colslots {}", cfg.layer, cp.map.main.cells, slot as i64 - cp.map.main.cells as i64, cp.map.main.slots.len());
    }
    cp.main.0 = com.root();
    let keep = if cp.be.defer_main(log_n) || NL.with(|n| n.get()) > 1 {
        if redo_on() && com.drop_rows() {
            eprintln!("[SKEL] C2' main commitment: rows freed, tree levels kept until the opening (rows restored there)");
            KEPT_MAIN.with(|k| k.borrow_mut().insert(cfg.layer, com));
            None
        } else {
            eprintln!("[SKEL] C2' main commitment freed until the opening (redone there, root checked)");
            None
        }
    } else {
        Some(com)
    };
    *cp.com.borrow_mut() = keep;
    b.pending_main = false;
}

thread_local! {
    /// RAII owner of the prover's `N3_TOTAL_LAYERS` for the proof in flight; dropping it restores
    /// the previous value on every exit path (`Err`, abort scrub, unwind).
    static N3_LAYERS_GUARD: std::cell::RefCell<Option<zkml_reduction::fasr_next::cast_exact::N3TotalLayersGuard>> =
        const { std::cell::RefCell::new(None) };
}

fn release_n3_total_layers() {
    let g = N3_LAYERS_GUARD.with(|g| g.borrow_mut().take());
    drop(g);
}

/// Start a proof of `nl` layers (before the first `p_commit`).
pub fn p_begin(nl: usize) {
    assert!(nl >= 1 && nl <= 256, "skel full: 1 to 256 layers (C2' P2 id has 8 layer bits)");
    // G-10: scrub prior state and volatile-wipe PinRing without unpinning so warm proofs keep it pinned.
    scrub_all_inner(false);
    NL.with(|n| n.set(nl));
    N3_LAYERS_GUARD.with(|g| {
        *g.borrow_mut() = Some(zkml_reduction::fasr_next::cast_exact::N3TotalLayersGuard::new(Some(nl as u32)));
    });
    SECTIONS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    FULL_MU_TS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    V6_CONTAINER.lock().unwrap_or_else(|e| e.into_inner()).take();
    mem::start();
}

/// Scrub and drop what 1 proof leaves: kept states, the layer in progress,
/// the P2 records, the plan, the hooks and the thread's B1 witness. Safe to
/// call twice; counts the calls for the abort test.
fn scrub_all() {
    scrub_all_inner(true);
}

fn scrub_all_inner(free_staging: bool) {
    SCRUB_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    SCRUB_CALLS_TL.with(|c| c.set(c.get() + 1));
    KEPT.with(|k| scrub_state(&mut k.borrow_mut(), &mut None::<FullP>));
    let fp = FP.with(|f| f.borrow_mut().take());
    drop(fp);
    RECS.with(|r| r.borrow_mut().clear());
    PLAN.with(|p| p.set(None));
    harness::set_commit_hook(None);
    harness::set_c2p_hook(None);
    drop(KeptB1::from_thread());
    *B1_STAGED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    FULL_MU_TS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    #[cfg(feature = "cuda_kernels")]
    crate::gpu1to1::witdev::clear_b1();
    KEPT_MAIN.with(|k| k.borrow_mut().clear());
    crate::skel::msc_route::drop_all();
    crate::skel::n3_fill::prove_entry_clear();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    {
        crate::gpu1to1::p2dev::clear_mr_n3();
        crate::gpu1to1::p2dev::clear_mr_den();
    }
    zkml_reduction::fasr_next::cast_exact::clear_last_v6_epi_capture();
    release_n3_total_layers();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    crate::gpu1to1::ak3_v6den::reset_all_v6_globals();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    crate::gpu1to1::t39b_live::stash_reset();
    #[cfg(feature = "cuda_kernels")]
    {
        // G-2 / G-3 / G-5: drain c2p dcache and evict s2pool front-cache before proof-end scrub.
        crate::c2p_gpu::drain_dcache();
        if !test_mutant(MUT_SKIP_ABORT_DEVPOOL_SCRUB) {
            // SAFETY: plain C entry, no arguments.
            unsafe {
                zkml_devpool_evict_front();
            }
            // Read back final Secret drops before device_sync drains async frees without verify (R-T21-1).
            unsafe {
                devpool_scrub(0, 1);
            }
        }
        // Drain every stream, then free the AK3 Work pool through the device
        // pool so its blocks fall under the scrub below.
        // SAFETY: plain C entry, no arguments.
        let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
        if free_staging {
            if !test_mutant(MUT_SKIP_PG_FREE_STAGING) {
                crate::c2p_gpu::GpuCommitment::free_staging();
            }
        } else {
            crate::c2p_gpu::GpuCommitment::wipe_staging();
            crate::c2p_gpu::drain_dcache();
        }
        if !test_mutant(MUT_SKIP_ABORT_DEVPOOL_SCRUB) {
            crate::gpu1to1::ak3_mem::trim_pool();
            // SAFETY: plain C entry; zeroes and frees the idle blocks of the device pool.
            unsafe {
                devpool_scrub(1, 1);
            }
        }
    }
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_devpool_scrub(release: i32, verify: i32) -> i64;
    fn zkml_devpool_trim_headroom();
    fn zkml_devpool_hook_register() -> i32;
    fn zkml_devpool_front_bytes() -> usize;
    fn zkml_devpool_evict_front();
}

/// Evict any parked `s2pool` front-cache blocks (G-3 / G-5).
pub fn evict_front_cache() {
    #[cfg(feature = "cuda_kernels")]
    // SAFETY: plain C entry, no arguments.
    unsafe {
        zkml_devpool_evict_front();
    }
}

/// G-2 / G-5: unconditional pre-open trim before C2' mask commit and opening peak.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn p4_pre_open_trim() {
    crate::gpu1to1::ak3_mem::trim_device_pool();
    // G-2: drain c2p dcache unconditionally before trim_headroom (skipped only by test mutant).
    if !test_mutant(MUT_SKIP_P4_DCACHE_DRAIN) {
        crate::c2p_gpu::drain_dcache();
    }
    // Drain deferred frees (R-SC3 scrubbed) and release empty arena segments,
    // small cache, and big_cache before C2' mask commit and opening peak.
    // SAFETY: plain C entry; syncs device, scrubs un-scrubbed frees, trims idle blocks.
    unsafe {
        zkml_devpool_evict_front();
        zkml_devpool_trim_headroom();
    }
}

/// Zero-state counters `(dcache_bytes, pin_ring_live, front_cache_bytes)` checked at
/// `ProofGuard` drop and after `T-SEED` abort points (G-3 / G-10).
pub fn zero_state_counters() -> (usize, usize, usize) {
    #[cfg(feature = "cuda_kernels")]
    {
        let dc = crate::c2p_gpu::dcache_bytes();
        let pr = crate::c2p_gpu::pin_ring_live();
        // SAFETY: plain C entry, no arguments.
        let fc = unsafe { zkml_devpool_front_bytes() };
        (dc, pr, fc)
    }
    #[cfg(not(feature = "cuda_kernels"))]
    {
        (0, 0, 0)
    }
}
#[cfg(feature = "cuda_kernels")]
unsafe fn devpool_scrub(release: i32, verify: i32) {
    // SAFETY: plain C entry.
    let bad = unsafe { zkml_devpool_scrub(release, verify) };
    if bad != 0 {
        eprintln!("[DEVPOOL] SCRUB FAILED or found {bad} nonzero bytes in idle blocks; aborting");
        std::process::abort();
    }
}

/// Run `check` while the rebuilt exp witness is already lent, so a refusal in
/// `check` unwinds through its scrub.
fn with_lent_exp<R>(heads: Vec<zkml_reduction::fasr_next::harness::exp_prove::ExpHeadWit>, check: impl FnOnce() -> R) -> R {
    let ew = Lent::new(Box::new(ExpWitness { heads }));
    let r = check();
    drop(ew);
    r
}

/// Drop every kept state and the layer in progress (each drop scrubs).
fn scrub_state<T>(kept: &mut KeptSet<T>, cur: &mut Option<T>) {
    kept.clear();
    drop(cur.take());
}

static SCRUB_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
thread_local! {
    static SCRUB_CALLS_TL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(all(feature = "cuda_kernels", test))]
static ZERO_STATE_NONZERO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Scrub all kept state of this thread's proof (an error path may call it).
pub fn p_abort() {
    mem::stop();
    scrub_all();
}

/// Scrubs every kept state when the proof function ends, on `Ok`, `Err` and
/// unwind alike.
pub struct ProofGuard;

impl ProofGuard {
    pub fn new() -> Self {
        // P2-B (T40): reset the device-scrub latch of this proof thread, then scrub stale N3 state.
        crate::skel::n3_fill::gpu_scrub_entry();
        zkml_reduction::fasr_next::cast_exact::clear_last_v6_epi_capture();
        release_n3_total_layers();
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        crate::gpu1to1::ak3_v6den::reset_all_v6_globals();
        #[cfg(feature = "cuda_kernels")]
        // SAFETY: plain C entry; tells the device pool the scrub hook is wired.
        unsafe {
            zkml_devpool_hook_register();
        }
        ProofGuard
    }
}

impl Drop for ProofGuard {
    fn drop(&mut self) {
        // Join the c4-mem sampler before scrub/exit so it never races runtime teardown.
        mem::stop();
        // Release kept O_end commitments before scrub/seed wipe (G-14); keep `out` on normal Ok exit.
        crate::skel::v4::end::drop_kept_commitments();
        if std::thread::panicking() {
            crate::skel::v4::end::drop_state();
        }
        scrub_all();
        zkml_reduction::wipe::drain();
        #[cfg(feature = "cuda_kernels")]
        {
            // G-3 / G-10: verify zero cross-call / pinned / front-cache state survives ProofGuard drop.
            let (dc, pr, fc) = zero_state_counters();
            if dc != 0 || pr != 0 || fc != 0 {
                #[cfg(not(test))]
                {
                    eprintln!("[ZERO_STATE] ProofGuard drop non-zero: dcache={dc} pin_ring={pr} front_cache={fc}; aborting");
                    std::process::abort();
                }
                #[cfg(test)]
                {
                    ZERO_STATE_NONZERO.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("[ZERO_STATE] ProofGuard drop non-zero (cfg(test)): dcache={dc} pin_ring={pr} front_cache={fc}");
                }
            }
        }
    }
}

/// The layer state with the P2 chain `c` (after its sync) from `b`.
fn full_p(b: Built, c: Blake3Chain) -> FullP {
    let Built {
        mut lent,
        roots,
        denoms,
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        v6_den_state,
        states,
        c2p,
        pending_main,
        hooks,
    } = b;
    assert!(!pending_main, "skel full c2p: the main commitment was not made");
    // SAFETY: `lent` moves into the FullP below, which drops these borrowers first.
    let (st, ph, wits, rws, ew) =
        unsafe { (lent.st.get(), lent.ph.get_mut(), lent.wits.get(), lent.rws.get(), lent.ew.get()) };
    FullP {
        lp: None,
        ph: Some(ph),
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        eng: None,
        st,
        wits,
        rws,
        ew,
        roots,
        denoms,
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        v6_den_state,
        chain: SharedChain::new(c.clone()),
        c_p2: c,
        events: Vec::new(),
        states,
        c2p,
        hooks,
        b1: KeptB1::default(),
        lent,
    }
}

/// A layer's P2 build (witnesses, stacks), before its C2' main commitment.
pub struct P2Build(Built);

/// P2 build of layer `fi.layer` from its capture. The caller may free the
/// capture and other device state before [`p_commit`] (the main commit).
pub fn p_build(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &AttnCapture,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    tail: Option<&MlpTail<'_>>,
    fi: FullIn,
) -> P2Build {
    let layer = fi.layer;
    let nl = NL.with(|n| n.get()).max(1);
    assert!(usize::from(layer) < nl, "skel full: layer {layer} of {nl}");
    RSS0.with(|r| r.set(status_gib("VmRSS:")));
    P2Build(zkml_reduction::profile::timed("c4.build", || build(p, pcs, cap, mlp, tail, fi, None)))
}

/// P2 of the prover for layer `fi.layer`, before the head: every witness of
/// the layer, its phase-1 commitments, the roots on a new chain `C_l`
/// seeded from `t`, then `t` absorbs `C_l`. Layers run `0 .. L-1`. With
/// keep `k > 0` (or nl = 1) the last one keeps its state for P4 (its P4 comes first); the others keep
/// their roots and chain, and [`p_layer`] rebuilds them from the capture.
pub fn p_commit(pb: P2Build, t: &mut Transcript) {
    let mut b = pb.0;
    // SAFETY: `b.lent` is alive for this call.
    let layer = unsafe { b.lent.st.get() }.layer;
    mem::mark(layer, "P2 pre-commit");
    zkml_reduction::profile::timed("c4.commit", || commit_main(&mut b));
    let nl = NL.with(|n| n.get()).max(1);
    if layer == 0 {
        crate::skel::attempt::abort_point("after_layer_commit_0");
    }
    if usize::from(layer) + 1 == nl {
        crate::skel::attempt::abort_point("after_layer_commit_last");
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let dev_last = usize::from(layer) + 1 == nl && p2gpu_device_layer(layer, nl);
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let dev_last = false;
    let keep = usize::from(layer) + 1 == nl && !dev_last;
    let extra = !keep && {
        let plan = PLAN.with(|p| match p.get() {
            Some(x) => x,
            None => {
                let x = keep_plan(nl);
                p.set(Some(x));
                x
            }
        });
        plan.k > 0 && usize::from(layer) + 1 + plan.k >= nl
    };
    // SAFETY: `b.lent` is alive for this call.
    let st = unsafe { b.lent.st.get() };
    let c = match &b.c2p {
        Some(cp) => fl::p2_chain_c2p(st, &cp.main.0, cp.main.1, cp.main.2, t),
        None => fl::p2_chain(st, &b.roots, t),
    };
    fl::sync_t(t, &c.digest());
    eprintln!(
        "[SKEL] full layer P2: {} casts, {} requant heads, {} exp heads, {} phase-1 commitments",
        st.casts.len(),
        st.reqs.len(),
        // SAFETY: as `st`.
        unsafe { b.lent.ew.get() }.heads.len(),
        b.roots.len()
    );
    if keep {
        let fp = full_p(b, c);
        FP.with(|f| {
            let mut g = f.borrow_mut();
            assert!(g.is_none(), "skel full: a layer state is left");
            *g = Some(fp);
        });
    } else if extra {
        let mut fp = full_p(b, c);
        fp.b1 = KeptB1::from_thread();
        KEPT.with(|k| k.borrow_mut().0.push(fp));
        let left = host_budget_gib() - KEEP_MARGIN_GIB - P4_EXTRA_GIB - status_gib("VmRSS:");
        if left < 0.0 {
            evict_one();
        }
    } else {
        let main = b.c2p.as_ref().map(|cp| (cp.main.0, cp.main.1, cp.main.2));
        let rec = P2Rec { layer, roots: b.roots.clone(), denoms: b.denoms.clone(), main, c_p2: c };
        harness::set_commit_hook(None);
        harness::set_c2p_hook(None);
        drop(KeptB1::from_thread());
        if let Some(rh) = b.lent.req_hold.take() {
            rh.finish().unwrap_or_else(|e| panic!("[REQDEV] scrub failed on layer {layer}: {e}"));
        }
        drop(b);
        RECS.with(|r| r.borrow_mut().push(rec));
        p2_end_held(layer, keep, extra);
    }
    mem::mark(layer, "P2");
}

/// Kept layer states (host secrets). Dropping a state scrubs it (`Lent`,
/// `C2pP`); `clear` and `take` end every state through its drop.
struct KeptSet<T>(Vec<T>);

impl<T> KeptSet<T> {
    fn clear(&mut self) {
        for x in self.0.drain(..) {
            drop(x);
        }
    }
}

impl<T> Drop for KeptSet<T> {
    fn drop(&mut self) {
        self.clear();
    }
}

#[derive(Clone, Copy)]
struct KeepPlan {
    /// Layers below the last kept for P4.
    k: usize,
    per_gib: f64,
}

const GIB: f64 = (1u64 << 30) as f64;

const KEEP_MARGIN_GIB: f64 = 20.0;
const P4_EXTRA_GIB: f64 = 16.0;

fn status_gib(field: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kib: f64 = s
        .lines()
        .find_map(|l| l.strip_prefix(field))
        .and_then(|l| l.split_whitespace().next()?.parse().ok())
        .unwrap_or(0.0);
    kib / (1u64 << 20) as f64
}

fn host_budget_gib() -> f64 {
    host_budget().0
}

fn host_budget() -> (f64, Vec<&'static str>) {
    let kv = |text: &str, key: &str| -> Option<f64> {
        text.lines().find_map(|l| l.split_whitespace().find_map(|w| w.strip_prefix(key)?.parse::<f64>().ok()))
    };
    let mut lims: Vec<f64> = Vec::new();
    let mut names: Vec<&'static str> = Vec::new();
    let own = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    if let Some(b) = own.lines().find_map(|l| l.strip_prefix("0::")).and_then(|p| {
        std::fs::read_to_string(format!("/sys/fs/cgroup{p}/memory.max")).ok()?.trim().parse::<f64>().ok()
    }) {
        lims.push(b / GIB);
        names.push("cgroup memory.max");
    }
    if let Ok(fasr) = std::env::var("FASR") {
        if let Ok(id) = std::env::var("CAP_ID") {
            let rec = std::fs::read_to_string(format!("{fasr}/cap/running/{id}")).unwrap_or_default();
            let l = kv(&rec, "mem_gib=");
            names.extend(l.map(|_| "cap.sh mem_gib"));
            lims.extend(l);
        }
        let env = std::fs::read_to_string(format!("{fasr}/box.env")).unwrap_or_default();
        let l = kv(&env, "MEMTOTAL_GIB=");
        names.extend(l.map(|_| "box.env MEMTOTAL_GIB"));
        lims.extend(l);
    } else if std::env::var_os("CAP_ID").is_some() {
        panic!("CAP_ID requires an explicit FASR directory");
    }
    let l = std::env::var("ZKML_C4_HOST_GIB").ok().and_then(|v| v.parse::<f64>().ok());
    names.extend(l.map(|_| "ZKML_C4_HOST_GIB"));
    lims.extend(l);
    let ram = std::fs::read_to_string("/proc/meminfo")
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:")?.split_whitespace().next()?.parse::<f64>().ok())
        .map_or(0.0, |k| k / (1u64 << 20) as f64 - 12.0);
    (lims.into_iter().fold(ram, f64::min), names)
}

fn mem_free_gib() -> f64 {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    s.lines()
        .find_map(|l| l.strip_prefix("MemFree:")?.split_whitespace().next()?.parse::<f64>().ok())
        .map_or(f64::MAX, |k| k / (1u64 << 20) as f64)
}

/// Kept state must never reach disk: no swap, or no keeping.
fn swap_on() -> bool {
    std::fs::read_to_string("/proc/swaps").map_or(false, |s| s.lines().count() > 1)
}

/// What the privacy profile allows for kept layer state.
#[derive(Debug, PartialEq, Eq)]
enum KeepGate {
    /// Open profile: the normal plan.
    Plan,
    /// Non-open profile, KEEP unset or 0: keep nothing.
    Zero,
    /// Non-open profile, KEEP > 0 or not a number: refused by name.
    Refuse,
}

fn keep_gate(open: bool, want: Option<&str>) -> KeepGate {
    if open {
        return KeepGate::Plan;
    }
    match want.map(str::trim) {
        None | Some("0") => KeepGate::Zero,
        Some(_) => KeepGate::Refuse,
    }
}

/// ZKML_P2GPU and the keep plan: a layer in the keep window (`p_commit` keeps its host state from P2
/// to P4) builds its cast columns on the host, because a device arena cannot be kept. Layers outside
/// the window, and the P4 rebuild of an evicted layer, build on the device. At `nl > 1` and `k == 0`,
/// all layers including `nl - 1` build on the device; at `nl == 1`, layer 0 stays kept on the host.
fn p2gpu_window(layer: usize, nl: usize, k: Option<usize>, want: Option<&str>) -> bool {
    if nl <= 1 {
        return true;
    }
    match k {
        Some(0) => false,
        Some(k) => layer + 1 + k >= nl,
        None => want.map(str::trim) != Some("0"),
    }
}

/// The cast columns of this layer's build come from the device (S3-3a, and the form B1 instance
/// when its host witness is skipped): the one predicate the build block and `WITDEV` share.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub(crate) fn p2gpu_device_layer(layer: u16, nl: usize) -> bool {
    p2gpu_on() && sk::stages().c2p && zkml_verifier::fasr_next::base_version(sk::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 && !p2gpu_host_layer(layer, nl)
}

fn p2gpu_host_layer(layer: u16, nl: usize) -> bool {
    let k = PLAN.with(|p| p.get()).map(|x| x.k);
    p2gpu_window(usize::from(layer), nl, k, keep_env().as_deref())
}

fn keep_env_value(raw: Option<&str>) -> Option<String> {
    match raw.map(str::trim) {
        None => Some("0".to_string()),
        Some("auto") => None,
        Some(v) => Some(v.to_string()),
    }
}

fn keep_env() -> Option<String> {
    keep_env_value(std::env::var("ZKML_C4_KEEP").ok().as_deref())
}

fn keep_plan(nl: usize) -> KeepPlan {
    let prof = zkml_reduction::privacy_profile::active();
    let want0 = keep_env();
    match keep_gate(prof == zkml_verifier::profile::Profile::Open, want0.as_deref()) {
        KeepGate::Plan => {}
        KeepGate::Zero => {
            eprintln!("[GRB] keep plan: 0 (private profile)");
            return KeepPlan { k: 0, per_gib: 0.0 };
        }
        KeepGate::Refuse => panic!(
            "skel full: kept layer state (ZKML_C4_KEEP={}) is refused under the `{}` privacy profile",
            want0.as_deref().unwrap_or(""),
            prof.name()
        ),
    }
    let per = ((status_gib("VmRSS:") - RSS0.with(|r| r.get())).max(4.0)) * 1.05;
    let base = status_gib("VmHWM:") + P4_EXTRA_GIB;
    let (budget, limits) = host_budget();
    let room = ((budget - KEEP_MARGIN_GIB - base) / per).floor().max(0.0) as usize;
    // Auto keeps only what free memory holds, so the kernel reclaims no cache.
    let free = mem_free_gib();
    let free_room = ((free - KEEP_MARGIN_GIB - (base - status_gib("VmRSS:")).max(0.0)) / per).floor().max(0.0) as usize;
    let want = keep_env().map(|v| v.parse::<usize>().unwrap_or_else(|_| panic!("skel full: ZKML_C4_KEEP={v} is not a number")));
    let k = match want {
        Some(n) => {
            let n = n.min(nl - 1);
            assert!(
                n <= room,
                "skel full: ZKML_C4_KEEP={n} needs about {:.0} GiB of host memory ({n} x {per:.1} + {base:.0}), budget {budget:.0} GiB less {KEEP_MARGIN_GIB:.0} GiB margin",
                base + n as f64 * per
            );
            n
        }
        None => {
            assert!(
                !limits.is_empty(),
                "skel full: auto keep refused: no host memory limit was read (cgroup memory.max, cap.sh record, box.env MEMTOTAL_GIB, ZKML_C4_HOST_GIB); the budget would be the host's RAM less 12. Set ZKML_C4_HOST_GIB or ZKML_C4_KEEP"
            );
            room.min(free_room).min(nl - 1)
        }
    };
    assert!(k == 0 || !swap_on(), "skel full: kept layer state refused: swap is on (secret witness data must not reach disk)");
    eprintln!("[GRB] keep plan: {k} of {} layers, {per:.1} GiB host each, base {base:.1} GiB, budget {budget:.1} GiB, margin {KEEP_MARGIN_GIB:.0} GiB, free {free:.1} GiB (room {free_room}), limits read: {}", nl - 1, if limits.is_empty() { "none (RAM less 12)".to_string() } else { limits.join(", ") });
    KeepPlan { k, per_gib: per }
}

/// A kept layer in P2 order is released to its P2 record when the host runs
/// out of room (the lowest layer first: P4 reaches it last).
fn evict_one() {
    debug_assert!(!harness::b1_sim_is_set(), "skel full: evict_one runs only after the B1 take of the pushed layer");
    let fp = KEPT.with(|k| {
        let mut v = k.borrow_mut();
        let i = (0..v.0.len()).min_by_key(|&i| v.0[i].st.layer)?;
        Some(v.0.swap_remove(i))
    });
    if let Some(fp) = fp {
        let rec = P2Rec {
            layer: fp.st.layer,
            roots: fp.roots.clone(),
            denoms: fp.denoms.clone(),
            main: fp.c2p.as_ref().map(|cp| (cp.main.0, cp.main.1, cp.main.2)),
            c_p2: fp.c_p2.clone(),
        };
        eprintln!("[GRB] host budget: kept state of layer {} released", rec.layer);
        drop(fp);
        RECS.with(|r| r.borrow_mut().push(rec));
    }
}

/// P4 entry of layer `fi.layer` (the reverse chain calls it before the
/// layer body): the kept state, or a rebuild from the recomputed capture
/// that must give the P2 roots and `D_b` (the C2' main root is checked when
/// the opening redoes it).
pub fn p_layer(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &AttnCapture,
    mlp: &crate::resident::mlp::sound::MlpHalfWitness,
    tail: Option<&MlpTail<'_>>,
    fi: FullIn,
) {
    let layer = fi.layer;
    let kept = FP.with(|f| f.borrow().as_ref().map(|s| s.st.layer));
    if kept == Some(layer) {
        return;
    }
    assert!(kept.is_none(), "skel full: layer {kept:?} did not finish before layer {layer}");
    let hit = KEPT.with(|k| {
        let mut v = k.borrow_mut();
        let i = v.0.iter().position(|x| x.st.layer == layer)?;
        Some(v.0.swap_remove(i))
    });
    if let Some(mut fp) = hit {
        // The device exp witness is 1 slot (the last build): make it again.
        if zkml_reduction::runtime::wit_dev_flag() && sk::stages().c2p && dev_on() {
            let t = std::time::Instant::now();
            let (heads, denoms) = exp_stage(p, cap, &fi);
            with_lent_exp(heads, || {
                assert_eq!(denoms, fp.denoms, "skel full: layer {layer} D_b differ from P2 (kept state)")
            });
            eprintln!("[GRB] layer {layer} kept state: exp stage again {:.3} s", t.elapsed().as_secs_f64());
        }
        harness::set_commit_hook(Some(fp.hooks.0.clone()));
        harness::set_c2p_hook(fp.hooks.1.clone());
        fp.b1.restore();
        FP.with(|f| *f.borrow_mut() = Some(fp));
        mem::mark(layer, "P4 kept");
        return;
    }
    let rec = RECS
        .with(|r| {
            let mut v = r.borrow_mut();
            let i = v.iter().position(|x| x.layer == layer)?;
            Some(v.swap_remove(i))
        })
        .unwrap_or_else(|| panic!("skel full: no P2 record of layer {layer}"));
    let b = zkml_reduction::profile::timed("c4.build", || build(p, pcs, cap, mlp, tail, fi, rec.main));
    assert_eq!(b.denoms, rec.denoms, "skel full: layer {layer} D_b differ from P2");
    assert_eq!(b.roots, rec.roots, "skel full: layer {layer} phase-1 roots differ from P2");
    let fp = full_p(b, rec.c_p2);
    FP.with(|f| *f.borrow_mut() = Some(fp));
    mem::mark(layer, "P4 rebuilt");
}

fn with_lp<R>(
    t: &mut Transcript,
    f: impl FnOnce(&mut Lp, &mut SharedChain, &mut Vec<Ev>, &'static LayerStmt, &mut Transcript) -> R,
) -> R {
    FP.with(|fp| {
        let mut g = fp.borrow_mut();
        let s = g.as_mut().expect("skel full: P2 did not run");
        if s.lp.is_none() {
            let d = t.digest();
            s.chain.absorb(PORT_SYNC, &d);
            s.events.push(Ev::Sync(d));
            s.events.push(Ev::Begin);
            let ph = s.ph.take().expect("skel full: phase 1");
            let _r = crate::nvtx::range("c3.begin");
            s.lp = Some(Lp::begin(
                s.st,
                ph,
                s.wits,
                s.rws,
                s.ew,
                &mut s.chain,
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                &mut s.eng,
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                s.v6_den_state.take(),
            ));
            // K-MEM-PHASE (S4_W0): the end of the P4 prologue; no-op without `ZKML_C4_MEM`.
            mem::mark(s.st.layer, "P4 prologue end");
            fl::sync_t(t, &s.chain.digest());
        }
        let st = s.st;
        let FullP { lp, chain, events, .. } = s;
        f(lp.as_mut().expect("skel full: the layer finished"), chain, events, st, t)
    })
}

/// Cast unit `(kind, instance)`; returns the claim on the wide input (real values).
pub fn p_cast(kind: u8, instance: u16, claim: &EvalClaim<E>, t: &mut Transcript) -> EvalClaim<E> {
    with_lp(t, |lp, ch, ev, st, t| {
        let i = fl::cast_index(st, kind, instance)
            .unwrap_or_else(|| panic!("skel full: no cast {kind:#x}/{instance}"));
        let d = t.digest();
        ch.absorb(PORT_SYNC, &d);
        ev.push(Ev::Sync(d));
        let cl = CastClaim { r_out: claim.point.clone(), y: claim.value };
        let _r = crate::nvtx::range("c3.cast");
        let c6 = lp.cast(i, &cl, ch);
        ev.push(Ev::Cast(i, cl));
        fl::sync_t(t, &ch.digest());
        // Exact 0xF6: the T39b C6 claim already carries 2^-wide_frac (B6).
        let s = if zkml_verifier::fasr_next::is_v6zk(st.version) { E::from(1u64) } else { pow2::<E>(-(st.casts[i].p.wide_frac as i64)) };
        EvalClaim { point: c6.point, value: c6.value * s }
    })
}

/// True at exact `0xF6` under FullV while the layer in P4 is `L - 1` (the Mode T group layer).
pub fn n3_group_live_now() -> bool {
    zkml_verifier::fasr_next::is_v6_exact(sk::stmt_version())
        && sk::stages().full
        && FP.with(|fp| fp.borrow().as_ref().is_some_and(|s| usize::from(s.st.layer) + 1 == NL.with(|n| n.get())))
}

/// True at `0xF7` under FullV while any layer in P4 is active (Mode T v2 runs on all layers).
pub fn n3_v2_live_now() -> bool {
    zkml_verifier::fasr_next::is_v7zk(sk::stmt_version())
        && sk::stages().full
        && FP.with(|fp| fp.borrow().is_some())
}

/// Exact `0xF6` layer `L - 1`, before the MLP half: Mode T in its group form on the layer chain
/// right after the T39b prologue (the verifier's `verify_live_group`) from the layer's `X3` bf16
/// codes `x3` (row-major). Stages the SinkG claim, `rho_n3` and the certificate; returns it.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub fn p_n3_mode_t_group(x3: &[u16], t: &mut Transcript) -> Result<zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof, String> {
    use crate::gpu1to1::n3_mode_t_gpu::{layer15_mask_seed, mode_t_prod_witness, production_mode_t_stmt, NAME_N3T_PROD_WIT};
    let root = FP.with(|fp| fp.borrow().as_ref().and_then(|s| s.c2p.as_ref().map(|c| c.main.0)));
    let root = root.ok_or_else(|| format!("{NAME_N3T_PROD_WIT}: no C2' main root for the Mode T statement"))?;
    let nl = u8::try_from(NL.with(|n| n.get())).map_err(|_| format!("{NAME_N3T_PROD_WIT}: layer count off u8"))?;
    with_lp(t, |lp, ch, ev, st, t| {
        let Lp::Dev(d) = lp else {
            return Err(format!("{NAME_N3T_PROD_WIT}: the host layer prover has no T39b state (layer {})", st.layer));
        };
        let layer = u8::try_from(st.layer).map_err(|_| format!("{NAME_N3T_PROD_WIT}: layer {} off u8", st.layer))?;
        let mt = production_mode_t_stmt(st.version, layer, nl, root)?;
        let seed = crate::skel::attempt::seed()?;
        let ms = layer15_mask_seed(seed, u32::from(layer))?;
        let ms: &[u8; 32] = ms[..].try_into().map_err(|_| format!("{NAME_N3T_PROD_WIT}: mask seed of {} bytes", ms.len()))?;
        let plan = crate::gpu1to1::t39b_masks::layer_plan(u32::from(layer))?;
        let sg = plan.sink_g.ok_or_else(|| format!("{NAME_N3T_PROD_WIT}: the layer {layer} plan has no SinkG slots"))?;
        let wit = mode_t_prod_witness(&mt, x3, seed, ms, sg.q_mg)?;
        let dg = t.digest();
        ch.absorb(PORT_SYNC, &dg);
        ev.push(Ev::Sync(dg));
        let _r = crate::nvtx::range("c3.n3_group");
        let cert = d.t39b_n3_mode_t_group(seed, &mt, &wit, ch)?;
        ev.push(Ev::N3Group(Box::new((mt, cert.clone()))));
        fl::sync_t(t, &ch.digest());
        Ok(cert)
    })
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub fn p_n3_mode_t_v2_layer(
    layer: usize,
    n_layers: usize,
    ns: usize,
    x3_codes_ptr: *const u16,
    x2_codes_ptr: *const u16,
    t: &mut Transcript,
) -> Result<
    (
        zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
        zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
    ),
    String,
> {
    use crate::gpu1to1::ak3_mem::Stream;
    use crate::gpu1to1::n3_mode_t_gpu::{
        compute_layer_site_v2_witness_gpu, scrub_secret_dev_buf, NAME_N3T_PROD_WIT,
    };
    use zkml_reduction::fasr_next::n3_iface::N3LayerSite;
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
        bf16_mode_t_v2_table_for_frac, logical_slot_of_layer_site, production_bf16_mode_t_v2_table,
        N3ModeTV2Stmt, ND_PROD_V2, N3_V2_ATTN_FRAC_MIN,
    };
    let root = FP.with(|fp| fp.borrow().as_ref().and_then(|s| s.c2p.as_ref().map(|c| c.main.0)));
    let root = root.ok_or_else(|| format!("{NAME_N3T_PROD_WIT}: no C2' main root for Mode T v2"))?;
    let stream = Stream::compute();
    let wit_x3 = compute_layer_site_v2_witness_gpu(x3_codes_ptr, ns, ND_PROD_V2, stream)?;
    let wit_x2 = match compute_layer_site_v2_witness_gpu(x2_codes_ptr, ns, ND_PROD_V2, stream) {
        Ok(w) => w,
        Err(e) => {
            scrub_secret_dev_buf(wit_x3.s_digs_dev, stream);
            scrub_secret_dev_buf(wit_x3.s_carries_dev, stream);
            scrub_secret_dev_buf(wit_x3.cols_107_dev, stream);
            scrub_secret_dev_buf(wit_x3.u_dev, stream);
            return Err(e);
        }
    };
    let res = with_lp(t, |lp, ch, ev, st, t| {
        if !zkml_verifier::fasr_next::is_v7zk(st.version) {
            return Err(format!("{NAME_N3T_PROD_WIT}: p_n3_mode_t_v2_layer off 0xF7 ({:#04x})", st.version));
        }
        if usize::from(st.layer) != layer {
            return Err(format!("{NAME_N3T_PROD_WIT}: layer mismatch {layer} != {}", st.layer));
        }
        let Lp::Dev(d) = lp else {
            return Err(format!("{NAME_N3T_PROD_WIT}: host layer prover has no 0xF7 T39b state (layer {layer})"));
        };
        let x2_idx = st
            .x2_cast_index()
            .ok_or_else(|| format!("{NAME_N3T_PROD_WIT}: 0xF7 layer {layer} missing X2 cast"))?;
        let attn_frac = st.casts[x2_idx].p.q.f;
        let seed = crate::skel::attempt::seed()?;
        let dg = t.digest();
        ch.absorb(PORT_SYNC, &dg);
        ev.push(Ev::Sync(dg));
        let _r = crate::nvtx::range("c3.n3_v2_layer");
        let (cert_x3, cert_x2) = d.t39b_n3_mode_t_v2_units(
            seed,
            n_layers,
            root,
            attn_frac,
            x3_codes_ptr,
            &wit_x3,
            x2_codes_ptr,
            &wit_x2,
            ch,
        )?;
        let layer_u16 = u16::try_from(layer).map_err(|_| format!("{NAME_N3T_PROD_WIT}: layer {layer} off u16"))?;
        let n_layers_u16 = u16::try_from(n_layers).map_err(|_| format!("{NAME_N3T_PROD_WIT}: n_layers {n_layers} off u16"))?;
        let head_norm_listed = zkml_reduction::resident::reduce::masked_port::clear_at_byte(st.version)
            .contains(&zkml_reduction::resident::reduce::masked_port::ClearPart::HeadNorm);
        let slot_x3 = logical_slot_of_layer_site(layer_u16, n_layers_u16, N3LayerSite::X3)
            .ok_or_else(|| format!("{NAME_N3T_PROD_WIT}: bad X3 slot layer {layer}"))?;
        let slot_x2 = logical_slot_of_layer_site(layer_u16, n_layers_u16, N3LayerSite::X2)
            .ok_or_else(|| format!("{NAME_N3T_PROD_WIT}: bad X2 slot layer {layer}"))?;
        let st_x3 = N3ModeTV2Stmt {
            byte: st.version,
            head_norm_listed,
            layer: layer_u16,
            n_layers: n_layers_u16,
            slot: slot_x3,
            ns,
            nd: ND_PROD_V2,
            root,
            table: production_bf16_mode_t_v2_table()?,
        };
        let st_x2 = N3ModeTV2Stmt {
            byte: st.version,
            head_norm_listed,
            layer: layer_u16,
            n_layers: n_layers_u16,
            slot: slot_x2,
            ns,
            nd: ND_PROD_V2,
            root,
            table: if attn_frac == N3_V2_ATTN_FRAC_MIN {
                production_bf16_mode_t_v2_table()?
            } else {
                bf16_mode_t_v2_table_for_frac(attn_frac)?
            },
        };
        ev.push(Ev::N3V2Layer(Box::new((st_x3, cert_x3.clone(), st_x2, cert_x2.clone()))));
        fl::sync_t(t, &ch.digest());
        Ok((cert_x3, cert_x2))
    });
    scrub_secret_dev_buf(wit_x3.s_digs_dev, stream);
    scrub_secret_dev_buf(wit_x3.s_carries_dev, stream);
    scrub_secret_dev_buf(wit_x3.cols_107_dev, stream);
    scrub_secret_dev_buf(wit_x3.u_dev, stream);
    scrub_secret_dev_buf(wit_x2.s_digs_dev, stream);
    scrub_secret_dev_buf(wit_x2.s_carries_dev, stream);
    scrub_secret_dev_buf(wit_x2.cols_107_dev, stream);
    scrub_secret_dev_buf(wit_x2.u_dev, stream);
    res
}

/// Requant unit of head `h`; returns the claim on the numerator (real values).
pub fn p_req(h: usize, claim: &EvalClaim<E>, t: &mut Transcript) -> EvalClaim<E> {
    with_lp(t, |lp, ch, ev, st, t| {
        let d = t.digest();
        ch.absorb(PORT_SYNC, &d);
        ev.push(Ev::Sync(d));
        let cl = CastClaim { r_out: claim.point.clone(), y: claim.value };
        let _r = crate::nvtx::range("c3.req");
        let q5 = lp.req(h, &cl, ch);
        ev.push(Ev::Req(h, cl));
        fl::sync_t(t, &ch.digest());
        EvalClaim { point: q5.point, value: q5.value * pow2::<E>(-(st.reqs[h].p.num_frac as i64)) }
    })
}

/// Exp unit of head `h`; `blk` proves each block's port binder on `t`.
pub fn p_exp(
    h: usize,
    exp_claim: &EvalClaim<E>,
    t: &mut Transcript,
    blk: &mut dyn FnMut(usize, &EvalClaim<E>, &mut Transcript),
) {
    with_lp(t, |lp, ch, ev, _st, t| {
        let d = t.digest();
        ch.absorb(PORT_SYNC, &d);
        ev.push(Ev::Sync(d));
        let cl = CastClaim { r_out: exp_claim.point.clone(), y: exp_claim.value };
        ev.push(Ev::Exp(h, cl.clone()));
        {
            let mut hook = |b: usize, c: &EvalClaim<E>, c2: &mut dyn FsChain| {
                fl::sync_t(t, &c2.digest());
                blk(b, c, t);
                let d = t.digest();
                c2.absorb(PORT_SYNC, &d);
                ev.push(Ev::Sync(d));
            };
            let _r = crate::nvtx::range("c3.exp");
            lp.exp_head(h, &cl, ch, &mut hook);
        }
        fl::sync_t(t, &ch.digest());
    })
}

/// Exact 0xF6 E5: the scores matmul of block `b` of head `h` runs on the masked score claim
/// (input shift `sum c_inv s m`); its closing reads the 3 masks (`msc_route::e5_split_formb`).
pub fn e5_scores_mm_in(h: usize, b: usize, c_inv: E, claim: &EvalClaim<E>) {
    use crate::gpu1to1::t39b_c6_notes as c6;
    let v6 = zkml_verifier::fasr_next::is_v6zk(sk::stmt_version());
    let masks = c6::e5_take_pending(h, b).unwrap_or_else(|e| panic!("skel full e5: {e}"));
    let Some(masks) = masks else {
        assert!(!v6, "skel full e5: exact 0xF6 head {h} block {b} has no score masks");
        return;
    };
    assert!(v6, "skel full e5: score masks off exact 0xF6");
    let layer = crate::skel::msc_route::cur_layer_raw().expect("skel full e5: no current layer");
    c6::e5_note_unit(layer, 5 + 7 * h + 1 + b, h, b, masks.map(|(q, s)| (q, s * c_inv)))
        .unwrap_or_else(|e| panic!("skel full e5: {e}"));
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    crate::gpu_ntt::set_msc_input_claim(claim.value);
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    let _ = claim;
}

/// G-V1 (S4_WB S2): no T39b unit may be live at 'P4 pre-open' (the byte part is
/// [`pre_open_bytes_guard`]). Refuses by `NAME_T39B_LIVE_AT_PRE_OPEN`; no `.cu`, no alloc.
fn pre_open_guard(layer: u16) {
    #[cfg(feature = "cuda_kernels")]
    if zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
        if let Err(e) = crate::gpu1to1::ak3_mem::t39b_assert_no_unit_live() {
            panic!("skel full: layer {layer}: {e}");
        }
    }
    #[cfg(not(feature = "cuda_kernels"))]
    let _ = layer;
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn pre_open_bytes_guard(layer: u16) {
    if zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
        if let Err(e) = crate::gpu1to1::ak3_mem::t39b_assert_none_live_at_pre_open() {
            panic!("skel full: layer {layer}: {e}");
        }
    }
}

/// The epilogue, a replay of the layer verifier for the opening order (and
/// as the prover's own check), then the deferred openings on `t`; then the
/// layer's state is freed.
pub fn p_finish(pcs: &LigeroPcs, t: &mut Transcript) {
    // K-MEM-PHASE (S4_W0): the end of the P4 units, before the epilogue; no-op without `ZKML_C4_MEM`.
    if let Some(layer) = FP.with(|fp| fp.borrow().as_ref().map(|s| s.st.layer)) {
        mem::mark(layer, "P4 units end");
    }
    // Device room for the redone C2' main commitment.
    // ZKML-DISPATCH-UNREGISTERED: host cache bookkeeping, no kernel launch.
    #[cfg(feature = "cuda_kernels")]
    crate::gpu_ntt::clear_resident_caches();
    let layer = finish_layer(pcs, t);
    mem::mark(layer, "P4 end");
}

/// Exact `0xF6`: the layer's FULL-unit and X7 `mu_t`s (as `V4Verifier::begin` stages
/// them), its `wo`/`down` weight DS finals, the proof's layer count (the verifier's
/// `v4drv::installed_layers`) and its port unit round counts, read on the prover thread.
#[derive(Clone, Default)]
struct ReplayMuTs {
    full: Option<zkml_reduction::skel::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs>,
    x7_fp8: Option<zkml_reduction::goldilocks::Ext>,
    x7_bf16: Option<zkml_reduction::goldilocks::Ext>,
    homes: Vec<(crate::skel::p13_route::WdsNote, Option<Vec<zkml_reduction::goldilocks::Ext>>)>,
    layers: Option<u32>,
    port_rounds: Option<Vec<u64>>,
    x7_rcv: Vec<crate::gpu1to1::t39b_c6_notes::C6Recv>,
    root6: bool,
}

fn replay_mu_ts(st: &LayerStmt) -> ReplayMuTs {
    use zkml_reduction::class_a_v6::CodeTy;
    use zkml_reduction::skel::x7_place::peek_prover_x7_mu_t;
    if !zkml_verifier::fasr_next::is_v6zk(st.version) {
        return ReplayMuTs::default();
    }
    let l = u32::from(st.layer);
    let mu = ReplayMuTs {
        full: FULL_MU_TS.lock().unwrap_or_else(|e| e.into_inner()).get(&l).cloned(),
        x7_fp8: peek_prover_x7_mu_t(l, CodeTy::Fp8),
        x7_bf16: peek_prover_x7_mu_t(l, CodeTy::Bf16),
        homes: crate::skel::p13_route::unit_notes(l),
        layers: zkml_reduction::fasr_next::cast_exact::n3_total_layers(),
        port_rounds: crate::skel::msc_route::port_unit_rounds(l),
        x7_rcv: crate::gpu1to1::t39b_c6_notes::take_x7_replay_receivers(l),
        root6: crate::skel::v4::end::root6_framed(),
    };
    eprintln!(
        "[V6REPLAY] layer {l} prover byte 0x{:02X} full_wo {} full_down {} x7_fp8 {} x7_bf16 {} unit_homes {} act_points {} layers {:?} port_units {:?} x7_rcv {:?} root6 {}",
        zkml_reduction::resident::reduce::masked_port::statement_byte(),
        mu.full.as_ref().map_or(0, |m| m.reqs.len()),
        mu.full.as_ref().is_some_and(|m| m.down.is_some()),
        mu.x7_fp8.is_some(),
        mu.x7_bf16.is_some(),
        mu.homes.len(),
        mu.homes.iter().filter(|h| h.1.is_some()).count(),
        mu.layers,
        mu.port_rounds.as_ref().map(Vec::len),
        mu.x7_rcv.iter().map(|r| r.site).collect::<Vec<_>>(),
        mu.root6
    );
    mu
}

/// Exact `0xF6`: the replay's thread reads the FULL form and the raised `wo`
/// degrees from its own statement byte and takes the staged `mu_t`s.
fn replay_stage_v6(st: &LayerStmt, mu: &ReplayMuTs) {
    use zkml_reduction::resident::reduce::masked_port as mp;
    use zkml_reduction::skel::v4v::msc_ds::p13_receivers::full_units;
    if mp::statement_byte() != st.version {
        mp::set_statement_byte(st.version);
    }
    let layers = mu.layers.unwrap_or_else(|| panic!("skel full: replay 0xF6 layer {} has no proof layer count", st.layer));
    zkml_reduction::fasr_next::cast_exact::set_n3_total_layers(Some(layers));
    zkml_reduction::fasr_next::cast_exact::set_replay_root6_framed(mu.root6);
    let l = full_units::layer_of(st.layer);
    if let Some(m) = &mu.full {
        full_units::stage_layer_mu_ts(l, m).unwrap_or_else(|e| panic!("skel full: replay 0xF6 layer {l} mu_t: {e}"));
    }
    if let Some(m) = mu.x7_fp8 {
        zkml_reduction::skel::x7_place::stage_x7_mu_t(l, zkml_reduction::class_a_v6::CodeTy::Fp8, m);
    }
    if let Some(m) = mu.x7_bf16 {
        zkml_reduction::skel::x7_place::stage_x7_mu_t(l, zkml_reduction::class_a_v6::CodeTy::Bf16, m);
    }
    let rounds = mu.port_rounds.clone().unwrap_or_else(|| panic!("skel full: replay 0xF6 layer {l} has no port schedule"));
    zkml_reduction::skel::x7_place::stage_replay_port_rounds(l, rounds).unwrap_or_else(|e| panic!("skel full: replay 0xF6 layer {l}: {e}"));
    for (n, act) in &mu.homes {
        let point = act.clone().unwrap_or_else(|| panic!("skel full: replay 0xF6 layer {l} home q {}: no activation point", n.q));
        let c = zkml_reduction::matmul::EvalClaim { point, value: n.value };
        zkml_reduction::skel::v4v::msc_ds::p13_receivers::record_unit_for_replay(l, n.q, &c, n.kappa)
            .unwrap_or_else(|e| panic!("skel full: replay 0xF6 layer {l} home q {}: {}", n.q, e.why));
    }
    for r in &mu.x7_rcv {
        zkml_reduction::fasr_next::rld::s4_stage_receiver(r.clone())
            .unwrap_or_else(|e| panic!("skel full: replay 0xF6 layer {l} X7 receiver {:?}: {e:?}", r.site));
    }
}

/// Replay the layer event log against `LayerV` to recover `RecPcs` and verify the chain digest.
fn replay_layer(
    st: &'static LayerStmt,
    proof: &LayerProof<E>,
    c_p2: Blake3Chain,
    events: Vec<Ev>,
    want_digest: [u8; 32],
    main_root: Option<[u8; 32]>,
    log_n: Option<u32>,
    end_shape: Option<(u32, u32, u8)>,
    mu_ts: ReplayMuTs,
) -> (RecPcs, Option<V6Replay>) {
    let _r_rep = crate::nvtx::range("c3.replay");
    let mut c2 = SharedChain::new(c_p2);
    let mut rec = RecPcs::default();
    let mut q: VecDeque<Ev> = events.into();
    match (q.pop_front(), q.pop_front()) {
        (Some(Ev::Sync(d)), Some(Ev::Begin)) => c2.absorb(PORT_SYNC, &d),
        _ => panic!("skel full: the event log does not start with the prologue"),
    }
    if zkml_verifier::fasr_next::is_v6zk(st.version) {
        replay_stage_v6(st, &mu_ts);
    }
    site::clear_reject();
    let rej = || {
        let named = (zkml_reduction::skel::full_n3::take_last_refusal(), zkml_reduction::fasr_next::t39b_specs::last_refusal());
        format!("{:?} named {named:?}", site::last_reject())
    };
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let t39b = zkml_verifier::fasr_next::is_v6zk(st.version).then(|| {
        crate::gpu1to1::t39b_live::stash_get(st.layer).unwrap_or_else(|e| panic!("skel full: replay {e}"))
    });
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let t39b: Option<zkml_reduction::fasr_next::t39b_wire::T39bLayerWire<E>> = None;
    let lv = match &t39b {
        Some(w) => LayerV::begin_t39b(st, proof, w, &mut c2),
        None => LayerV::begin(st, proof, &mut c2),
    };
    let mut lv = lv.unwrap_or_else(|| panic!("skel full: replay prologue refused at {}", rej()));
    let v6 = zkml_verifier::fasr_next::is_v6zk(st.version);
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let v6_hps = v6.then(|| {
        crate::gpu1to1::ak3_v6den::with_v6_finish_wires(|m| m.get(&st.layer).map(|w| w.head_proofs.clone()))
            .unwrap_or_else(|| panic!("skel full: replay 0xF6 layer {} has no handed-off Den wire", st.layer))
    });
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let v6_hps: Option<Vec<zkml_reduction::fasr_next::exp::ExpHeadMaskedProof<zkml_reduction::goldilocks::Goldilocks3>>> = None;
    while let Some(ev) = q.pop_front() {
        match ev {
            Ev::Sync(d) => lv.chain().absorb(PORT_SYNC, &d),
            Ev::Begin => panic!("skel full: a second prologue"),
            Ev::Cast(i, cl) => {
                lv.cast(i, &cl, &mut rec)
                    .unwrap_or_else(|| panic!("skel full: replay cast {i} refused at {}", rej()));
            }
            Ev::Req(h, cl) => {
                lv.req(h, &cl, &mut rec)
                    .unwrap_or_else(|| panic!("skel full: replay requant {h} refused at {}", rej()));
            }
            Ev::N3Group(b) => {
                use zkml_reduction::fasr_next::n3_slot0::mode_t::{check_hn6_pre_head, verify_layer15_n3_final_group};
                use zkml_reduction::skel::v4v::n3_oend_c1b as n3;
                let (mt, cert) = *b;
                check_hn6_pre_head(mt.byte, mt.head_norm_listed, false, false)
                    .unwrap_or_else(|r| panic!("skel full: replay Mode T group refused: {r:?}"));
                let g = lv.take_gn3_leaf().unwrap_or_else(|(_, w)| panic!("skel full: replay Mode T group leaf refused: {w}"));
                let mut ch = lv.chain();
                let out = verify_layer15_n3_final_group(&mt, &g, Some(&cert), &mut ch)
                    .unwrap_or_else(|r| panic!("skel full: replay Mode T group refused: {r:?}"))
                    .unwrap_or_else(|| panic!("skel full: replay Mode T group layer {} has no sink", st.layer));
                let ns = u32::try_from(mt.ns()).unwrap_or_else(|_| panic!("skel full: replay Mode T ns off u32"));
                let (layout, _) = zkml_reduction::skel::full_n3::layout_from_layer_stmt(st, ns, None)
                    .unwrap_or_else(|e| panic!("skel full: replay Mode T layout: {e}"));
                n3::note_layer15_out_group(layout, out, g)
                    .and_then(|()| n3::discharge_group_ranges(&zkml_reduction::fasr_next::n3_iface::N3_RANGE_WIDTHS_PROD))
                    .unwrap_or_else(|r| panic!("skel full: replay Mode T group note refused: {}", r.why));
            }
            Ev::N3V2Layer(b) => {
                use zkml_reduction::fasr_next::n3_iface::N3LayerSite;
                use zkml_reduction::fasr_next::n3_slot0::mode_t::check_hn6_pre_head;
                use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::verify_layer_n3_v2_site;
                use zkml_reduction::skel::v4v::n3_oend_c1b as n3;
                let (st_x3, cert_x3, st_x2, cert_x2) = *b;
                for (site, mt, cert) in [
                    (N3LayerSite::X3, st_x3, cert_x3),
                    (N3LayerSite::X2, st_x2, cert_x2),
                ] {
                    check_hn6_pre_head(mt.byte, mt.head_norm_listed, false, false)
                        .unwrap_or_else(|r| panic!("skel full: replay Mode T v2 {site:?} HN6 refused: {r:?}"));
                    let col_cert = lv
                        .take_gn3_col_cert_site(site)
                        .unwrap_or_else(|(_, w)| panic!("skel full: replay Mode T v2 {site:?} col cert refused: {w}"));
                    let mut ch = lv.chain();
                    let out = verify_layer_n3_v2_site(&mt, site, Some(&cert), &mut ch)
                        .unwrap_or_else(|r| panic!("skel full: replay Mode T v2 {site:?} refused: {r:?}"))
                        .unwrap_or_else(|| panic!("skel full: replay Mode T v2 {site:?} layer {} absent", st.layer));
                    let ns = u32::try_from(mt.ns()).unwrap_or_else(|_| panic!("skel full: replay Mode T v2 ns off u32"));
                    let (layout, _) = zkml_reduction::skel::full_n3::layout_from_layer_stmt(st, ns, None)
                        .unwrap_or_else(|e| panic!("skel full: replay Mode T v2 layout: {e}"));
                    n3::note_layer_out_v2_site(site, layout, out, col_cert.clone())
                        .and_then(|()| n3::discharge_col_ranges_v2_site(u32::from(st.layer), site, &col_cert))
                        .unwrap_or_else(|r| panic!("skel full: replay Mode T v2 {site:?} note refused: {}", r.why));
                }
            }
            Ev::Exp(h, cl) => {
                let mut hook = |_: usize, _: &EvalClaim<E>, _: &[(u32, E)], ch: &mut dyn FsChain| match q.pop_front() {
                    Some(Ev::Sync(d)) => {
                        ch.absorb(PORT_SYNC, &d);
                        Some(())
                    }
                    _ => None,
                };
                let v6_in = v6_hps.as_ref().map(|hps| {
                    let hp = hps.get(h).unwrap_or_else(|| panic!("skel full: replay 0xF6 exp head {h} has no masked proof"));
                    (hp, replay_av(st, &cl))
                });
                lv.exp_head_any(h, &cl, v6_in, &mut rec, &mut hook)
                    .unwrap_or_else(|| panic!("skel full: replay exp head {h} refused at {}", rej()));
            }
        }
    }
    let mut den = None;
    if v6 {
        let stage = lv.take_v6_stage().unwrap_or_else(|| panic!("skel full: replay 0xF6 head stage refused at {}", rej()));
        let (_, og) = lv
            .finish_keep(&mut rec)
            .unwrap_or_else(|| panic!("skel full: replay epilogue refused at {}", rej()));
        zkml_reduction::fasr_next::exp::v6_no_clear_exp_opens(&rec.opens)
            .unwrap_or_else(|n| panic!("skel full: replay layer {}: {n}", st.layer));
        drop(og);
        let acc = replay_den(st, stage, main_root, &mut c2);
        let ctx = zkml_reduction::skel::v4v::v6_handoff::replay_ctx_at(st.layer, log_n, end_shape, st.version)
            .unwrap_or_else(|e| panic!("skel full: replay 0xF6: {e}"));
        den = Some(replay_t39b(st, acc, &ctx));
    } else {
        lv.finish(&mut rec)
            .unwrap_or_else(|| panic!("skel full: replay epilogue refused at {}", rej()));
    }
    assert_eq!(c2.digest(), want_digest, "skel full: prover and replay chains differ");
    (rec, den)
}

/// Exact `0xF6`: what the layer replay accepted for the openings: the Den
/// bundle, the T39b `O_l` claims its epilogue staged (X7 incoming included)
/// and its `O_end` claims.
#[cfg_attr(not(all(feature = "cuda_kernels", feature = "field_k3")), allow(dead_code))]
struct V6Replay {
    den: zkml_reduction::skel::v4v::den_p10_c1b::LayerDenV6Accepted,
    lists: zkml_reduction::skel::v4v::v6_handoff::ReplayLists,
}

/// Exact `0xF6`: the claims the replay staged, taken off this thread; an
/// X3 root other than the Den `y_root` is refused as `merge_t39b_layer_lin` does.
fn replay_t39b(
    st: &LayerStmt,
    den: zkml_reduction::skel::v4v::den_p10_c1b::LayerDenV6Accepted,
    ctx: &zkml_reduction::skel::v4v::v6_handoff::ReplayCtx,
) -> V6Replay {
    use zkml_reduction::skel::v4v::den_p10_c1b as d;
    let l = u32::from(st.layer);
    let lists = zkml_reduction::skel::v4v::v6_handoff::take_replay_lists(l, ctx).unwrap_or_else(|e| panic!("skel full: replay 0xF6 {e}"));
    assert!(lists.x3.is_none_or(|r| r == den.y_root), "skel full: replay 0xF6 layer {l}: {}", d::NAME_T39B_LIN_ROOT);
    V6Replay { den, lists }
}

/// Exact `0xF6` `O_l`: the port list less its `R-E5` `L2` claims, then `L2'`,
/// the replay's Den bundle and its T39b claims, as the verifier merges them.
/// Each prover X7 incoming claim must be in the replay's T39b list.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn v6_layer_ol(
    st: &LayerStmt,
    log_n: u32,
    closings: &[crate::skel::msc_route::PortClosing],
    edges: &crate::skel::msc_route::PortEdges,
    mut lin: Vec<zkml_reduction::fasr_next::msc::LinClaim<E>>,
    rep: &V6Replay,
) -> Result<Vec<zkml_reduction::fasr_next::msc::LinClaim<E>>, String> {
    use crate::gpu1to1::t39b_c6_notes as c6;
    use zkml_reduction::fasr_next::c2p_verify::verify::{canonical_lin, LinClaim as Cv};
    use zkml_reduction::skel::v4v::den_p10_c1b as den;
    let l = u32::from(st.layer);
    let (heads, nb) = (st.exp_heads(), st.exp.as_ref().map_or(0, |e| e.blocks().len()));
    let specs = crate::skel::msc_route::e5_split_formb(closings, edges, &mut lin)?;
    c6::e5_drop_layer(l);
    if specs.len() != heads * nb {
        return Err(format!("{}: layer {l} has {}, want {}", den::NAME_E5_COUNT, specs.len(), heads * nb));
    }
    let l2p = crate::skel::msc_route::apply_e5_basis_change_prover(log_n, heads, nb, &rep.den.set.atom_closings, &specs)?;
    let cv = |c: &zkml_reduction::fasr_next::msc::LinClaim<E>| den::to_cv_lin_claim(c).map_err(|r| format!("0xF6 O_l layer {l}: {}", r.why));
    let t39b: std::collections::BTreeSet<Vec<u8>> = canonical_lin(&rep.lists.t39b).iter().map(Cv::bytes).collect();
    for c in &c6::x7_take_incoming(l)? {
        if !t39b.contains(&canonical_lin(&[cv(c)?])[0].bytes()) {
            return Err(format!("{}: a prover claim is not in the replay T39b list layer {l}", c6::NAME_X7_INCOMING));
        }
    }
    let l2p: Vec<Cv> = l2p.iter().map(cv).collect::<Result<_, _>>()?;
    let rest = zkml_reduction::skel::v4v::v6_handoff::ol_rest(l2p, &rep.den.c2p_lin, &rep.lists);
    let mut all: Vec<Cv> = lin.iter().map(crate::skel::v4::c2::msc_to_cv).collect();
    all.extend(rest.iter().cloned());
    let (n, d) = den::ol_digest(&all);
    eprintln!("[OL_DIGEST] side=prover layer {l} claims {n} blake3 {d}");
    for c in &rest {
        lin.push(zkml_reduction::fasr_next::msc::from_vf::<E>(c).ok_or_else(|| format!("0xF6 O_l layer {l}: claim limbs"))?);
    }
    Ok(lin)
}

/// Exact `0xF6`: the replay's T39b `O_end` claims into the proof-end route
/// (the verifier's `bind_den` adds the same claims to `Lambda`).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
fn v6_push_oend(layer: u16, oend: &[zkml_reduction::fasr_next::c2p_verify::verify::LinClaim]) {
    if oend.is_empty() {
        return;
    }
    assert!(crate::skel::v4::route::on(), "skel full: 0xF6 layer {layer} has {} T39b O_end claims and no route", oend.len());
    for c in oend {
        crate::skel::v4::route::lin_claim(c.clone());
    }
    eprintln!("[OL_DIGEST] side=prover layer {layer} oend {}", oend.len());
}

/// Exact `0xF6`: the layer's Den core on the replay chain after its epilogue
/// (as `v_finish`), on the handed-off Den wire; the accepted Den bundle.
fn replay_den(
    st: &LayerStmt,
    stage: Vec<zkml_reduction::fasr_next::cast_exact::V6HeadStage>,
    main_root: Option<[u8; 32]>,
    ch: &mut SharedChain,
) -> zkml_reduction::skel::v4v::den_p10_c1b::LayerDenV6Accepted {
    let l = st.layer;
    let main_root = main_root.unwrap_or_else(|| panic!("skel full: replay 0xF6 layer {l} has no C2' main root"));
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let wire = crate::gpu1to1::ak3_v6den::with_v6_finish_wires(|m| m.get(&l).cloned());
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let wire: Option<zkml_reduction::skel::v4v::den_p10_c1b::V6LayerDenWire> = None;
    let wire = wire.unwrap_or_else(|| panic!("skel full: replay 0xF6 layer {l} has no handed-off Den wire"));
    let heads = stage.into_iter().map(|s| (s.pb, s.av)).collect();
    let inputs = fl::V6DenInputs { heads, e5_consumers: Vec::new(), req_pad_consumers: Vec::new() };
    fl::v6_den_core_of_layer(st, main_root, &wire, inputs, ch)
        .unwrap_or_else(|e| panic!("skel full: replay 0xF6 Den core of layer {l} refused: {e}"))
}

/// Exact `0xF6`: the replay's `av` claim of an exp head, `(r_out, a, r_t)` with
/// `r_t = r_out[log_s - 1]` (the prover's own split, no closing to check).
fn replay_av(
    st: &LayerStmt,
    cl: &zkml_reduction::fasr_next::cast_exact::CastClaim<E>,
) -> (Vec<zkml_reduction::goldilocks::Goldilocks3>, zkml_reduction::goldilocks::Goldilocks3, zkml_reduction::goldilocks::Goldilocks3) {
    use zkml_reduction::fasr_next::field::ChallengeField;
    use zkml_reduction::goldilocks::Goldilocks3 as G3;
    let c3 = |x: E| <G3 as ChallengeField>::from_coords(&x.coords()).expect("skel full: replay 0xF6 av claim is not GF(p^3)");
    let log_s = st.exp.as_ref().map_or(0, |e| e.log_s);
    let r: Vec<G3> = cl.r_out.iter().map(|&x| c3(x)).collect();
    let r_t = *r.get(log_s.wrapping_sub(1)).expect("skel full: replay 0xF6 av claim r_out length");
    (r, c3(cl.y), r_t)
}

/// Batch-evaluate eligible `CommitId::ExpBlock` main openings from the device-held exp witness
/// BEFORE `release_held()` (G-13: preserves `mle_cols_batch_fast` and avoids per-block `k_dot`).
#[cfg(feature = "cuda_kernels")]
fn eval_exp_block_opens_batch(
    layer: u16,
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    main_opens: &[&(CommitId, Vec<E>, E)],
    vals_opt: &mut [Option<Vec<E>>],
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..main_opens.len()).collect();
    if !crate::gpu1to1::wit_dev::held_on() {
        return order;
    }
    let (chunk, loaded) = crate::gpu1to1::wit_dev::with_held_keyed(
        crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0),
        |e| Ok(e.kat_chunk_info()),
    )
    .ok()
    .flatten()
    .unwrap_or((8, None));
    order.sort_by_key(|&idx| match main_opens[idx].0 {
        CommitId::ExpBlock(h, b) => {
            let c = h / chunk.max(1);
            let pri = if loaded == Some(c) { 1usize } else { 2 + c };
            (pri, h, b, idx)
        }
        _ => (0usize, 0, 0, idx),
    });
    let mut b_idx: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut b_items: Vec<(usize, usize, &[E])> = Vec::new();
    for &idx in &order {
        if let CommitId::ExpBlock(h, b) = main_opens[idx].0 {
            let mut cols: Vec<_> = map.main.slots.iter().filter(|x| x.id == CommitId::ExpBlock(h, b)).collect();
            cols.sort_by_key(|x| x.slot);
            let n = cols[0].log_size as usize;
            let slots: Vec<usize> = cols.iter().map(|c| c.slot).collect();
            let ks: Vec<usize> = slots.iter().copied().filter(|&k| k < 3).collect();
            if ks == [0, 1, 2] && (2..=28).contains(&n) {
                b_idx.push((idx, slots));
                b_items.push((h, b, &main_opens[idx].1[..n]));
            }
        }
    }
    if !b_items.is_empty() {
        use ark_ff::Zero;
        let res = crate::gpu1to1::wit_dev::with_held_keyed(
            crate::gpu1to1::wit_dev::HeldKey::exp(layer as u32, 0),
            |d| d.mle_cols_batch_fast::<E>(&b_items),
        )
        .unwrap_or_else(|e| panic!("wx exp witness batch: {e}"));
        for ((idx, slots), got_v) in b_idx.into_iter().zip(res) {
            let mut got = got_v.into_iter();
            vals_opt[idx] = Some(
                slots
                    .iter()
                    .map(|&k| if k < 3 { got.next().expect("1 value per slot") } else { E::zero() })
                    .collect(),
            );
        }
    }
    order
}

fn finish_layer(pcs: &LigeroPcs, t: &mut Transcript) -> u16 {
    let mut s = FP.with(|fp| fp.borrow_mut().take()).expect("skel full: P2 did not run");
    let layer = s.st.layer;
    let d = t.digest();
    s.chain.absorb(PORT_SYNC, &d);
    s.events.push(Ev::Sync(d));
    let lp = s.lp.take().expect("skel full: the layer did not begin");
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let _y_dev_guard = s.c2p.as_ref().and_then(|cp| {
        if !(crate::gpu1to1::p2c_b1::p2c_dev_on() && cp.be.gpu.is_some()) {
            return None;
        }
        let shapes = cp.shapes.clone();
        let ys = cp.ys.clone();
        let be = cp.be;
        let hook: crate::gpu1to1::p2c_b1::YDevHook = Rc::new(move |o, eng, tabs| {
            let &(_, log_n, log_m) = shapes
                .iter()
                .find(|x| x.0 == o)
                .ok_or_else(|| format!("skel full c2p: no shape for oracle {o}"))?;
            let (cells, used) = crate::gpu1to1::p2c_b1::build_y_cells_dev(eng, tabs, log_n).map_err(|e| {
                crate::gpu1to1::p2c_b1::refusal_text_at(zkml_reduction::privacy_profile::active(), "y_cells", &e)
            })?;
            let h = hiding_layer();
            let cfg = zkml_reduction::fasr_next::c2p::pcs::CommitCfg {
                layer: u32::from(layer),
                oracle: u32::from(o),
                salted: h,
                zk: h,
                zk_e: h,
            };
            let com = be.commit_dev(cells, log_n, log_m, cfg);
            eng.check_scrubs()
                .map_err(|e| format!("skel full c2p: Y cells scrub refused: {e:?}"))?;
            eprintln!("[P2CB1] y device commit oracle={o} layer={layer} cells=2^{log_n} used={used} m=2^{log_m}");
            eprintln!("[SKEL] C2' oracle {o} commitment: 2^{log_n} cells ({used} used), m = 2^{log_m}");
            let root = com.root();
            ys.borrow_mut().insert(o, com);
            Ok(root)
        });
        Some(crate::gpu1to1::p2c_b1::YDevGuard::install(hook))
    });
    let r_fin = crate::nvtx::range("c3.finish");
    let v6_root = s.c2p.as_ref().filter(|_| zkml_verifier::fasr_next::is_v6zk(s.st.version)).map(|cp| cp.main.0);
    let proof: LayerProof<E> = lp.finish(&mut s.chain, v6_root);
    drop(r_fin);
    if crate::skel::p13_route::form_live_now() {
        let has_down = zkml_reduction::proof_wire::has_down_ip(&proof);
        let mu = crate::skel::p13_route::take_layer_full_mu_ts(u32::from(layer), proof.reqs.len(), has_down)
            .expect("skel full: L6 FULL unit mu_t missing before layer drop");
        FULL_MU_TS.lock().unwrap_or_else(|e| e.into_inner()).insert(u32::from(layer), mu);
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    drop(_y_dev_guard);
    harness::set_commit_hook(None);
    harness::set_c2p_hook(None);
    drop(KeptB1::from_thread());
    // A replay refusal unwinds before `held_release` prints `[WIT-TSC1]`.
    #[cfg(feature = "cuda_kernels")]
    crate::gpu1to1::wit_dev::held_stage_report(u32::from(layer));
    // G-12: verify zero Bf16DevCodes handles survive to P4 pre-open (dropped after p_layer).
    #[cfg(feature = "cuda_kernels")]
    assert_eq!(
        crate::gpu1to1::wf_codes::bf16_dev_codes_live(),
        0,
        "skel full: layer {layer} Bf16DevCodes still live at P4 pre-open"
    );

    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let pipe_ready = s.c2p.as_ref().is_some_and(|cp| {
        cp.be.gpu.is_some()
            && dev_cells_on(cp.be, u32::from(layer))
            && KEPT_MAIN.with(|k| k.borrow().contains_key(&u32::from(layer)))
    });
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let pipe_ready = false;

    type DenAcc = Option<V6Replay>;
    let (rec, pre_pipe, den): (RecPcs, Option<(Com, Vec<Vec<E>>)>, DenAcc) = if pipe_ready {
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        {
            let cp = s.c2p.as_ref().expect("skel full c2p: pipe_ready requires c2p");
            let mut kept = KEPT_MAIN
                .with(|k| k.borrow_mut().remove(&u32::from(layer)))
                .expect("skel full c2p: pipe_ready requires kept main");
            assert_eq!(
                kept.layer(),
                Some(u32::from(layer)),
                "skel full c2p: the kept main commitment is of layer {:?}, the opening is of layer {layer}",
                kept.layer()
            );
            let (root, log_n, _, _) = cp.main;
            let st_ref = s.st;
            let c_p2 = s.c_p2.clone();
            let events = std::mem::take(&mut s.events);
            let want_digest = s.chain.digest();
            let proof_ref = &proof;
            let mu_ts = replay_mu_ts(st_ref);
            let end_shape = crate::skel::v4::end::replay_shape();
            let (rec, den, vals, eng, cells) = std::thread::scope(|sc| {
                let rep_h = sc.spawn(move || replay_layer(st_ref, proof_ref, c_p2, events, want_digest, Some(root), Some(log_n), end_shape, mu_ts));
                let _r_redo = crate::nvtx::range("c3.c2p.redo");
                crate::gpu1to1::ak3_mem::trim_device_pool();
                // Drain s2pool deferred arena frees from `trim_device_pool()` before cells alloc.
                // SAFETY: plain C entry, no arguments.
                let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
                assert_eq!(rc, 0, "skel full: post-finish device sync rc {rc}");
                pre_open_guard(layer);
                mem::mark(layer, "P4 pre-open");
                let arena = Some(unsafe { s.lent.ph.get_mut() }).and_then(|p| take_arena(p));
                let eng = crate::gpu1to1::ak3::Eng::new().unwrap_or_else(|e| panic!("skel full c2p: engine {e:?}"));
                let mut cells = c2p_cells_dev(layer, &eng, &cp.map, &cp.stacks, log_n, arena);
                if !test_mutant(MUT_NO_RESCATTER) {
                    // SAFETY: `cells` holds 2^log_n device words and lives past restore_dev_ref.
                    let d_end = main_data_end(&cp.map);
                    unsafe { crate::skel::msc_route::scatter_layer_guarded(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                        .unwrap_or_else(|e| panic!("skel full c2p: {e}"));
                    unsafe { crate::skel::n3_fill::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                        .unwrap_or_else(|e| panic!("skel full c2p n3_fill: {e}"));
                    unsafe { crate::gpu1to1::t39b_masks::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                        .unwrap_or_else(|e| panic!("skel full c2p t39b_fill: {e}"));
                    unsafe { crate::skel::x7_fill::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                        .unwrap_or_else(|e| panic!("skel full c2p x7_fill: {e}"));
                    unsafe { crate::gpu1to1::ak3_v6den::fill_layer_main_dev(u32::from(layer), cells.ptr_mut(), log_n, d_end) }
                        .unwrap_or_else(|e| panic!("skel full c2p v6den_fill: {e}"));
                }
                // Join c3.replay before releasing held buffers so ExpBlock openings use mle_cols_batch_fast (G-13).
                let (rec, den) = rep_h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                let r_v = crate::nvtx::range("c3.c2p.vals");
                let t_v = std::time::Instant::now();
                let main_opens: Vec<_> = rec.opens.iter().filter(|o| fl::is_main(o.0)).collect();
                let mut vals_opt: Vec<Option<Vec<E>>> = vec![None; main_opens.len()];
                let _ = eval_exp_block_opens_batch(layer, &cp.map, &main_opens, &mut vals_opt);
                eval_main_opens_from_cells_missing(
                    &eng,
                    &cells,
                    &cp.map,
                    &main_opens,
                    &mut vals_opt,
                    crate::gpu1to1::wit_dev::held_on(),
                );
                let vals: Vec<Vec<E>> = vals_opt.into_iter().map(|v| v.expect("main val")).collect();
                drop(r_v);
                eprintln!("[PERF-C2P] main values s={:.3}", t_v.elapsed().as_secs_f64());
                mem::mark(layer, "P4 exp_vals");
                (rec, den, vals, eng, cells)
            });
            // Free held exp witness and device requant witness BEFORE restore_dev_ref allocates rows (C4-MEM).
            release_held();
            if let Some(rh) = s.lent.req_hold.take() {
                rh.finish().unwrap_or_else(|e| panic!("[REQDEV] scrub failed on layer {layer}: {e}"));
            }
            cp.be.restore_dev_ref(&cells, &mut kept);
            drop(cells);
            // Exact 0xF6: the opening reads the layer's X7 and Part 13 state; dropped after it.
            if !zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
                crate::skel::msc_route::drop_layer(u32::from(layer));
            }
            crate::gpu1to1::ak3_v6den::drop_layer_fill(u32::from(layer));
            crate::skel::n3_fill::drop_layer_v7_fill(u32::from(layer));
            eng.check_scrubs().unwrap_or_else(|e| panic!("skel full c2p: cells scrub refused: {e:?}"));
            check_dev_scrub(unsafe { s.lent.ph.get_mut() });
            assert_eq!(kept.root(), root, "skel full c2p: the kept main commitment has another root");
            (rec, Some((kept, vals)), den)
        }
        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        unreachable!()
    } else {
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        {
            use crate::gpu1to1::ak3_mem as am;
            am::trim_device_pool();
            // Drain s2pool deferred arena frees from `am::trim_device_pool()` before `main_commit` redo.
            // SAFETY: plain C entry, no arguments.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
            assert_eq!(rc, 0, "skel full: post-finish device sync rc {rc}");
        }
        let main_root = s.c2p.as_ref().map(|cp| cp.main.0);
        let main_log_n = s.c2p.as_ref().map(|cp| cp.main.1);
        let end_shape = crate::skel::v4::end::replay_shape();
        let (st_ref, c_p2, events, want) = (s.st, s.c_p2.clone(), std::mem::take(&mut s.events), s.chain.digest());
        let mu_ts = replay_mu_ts(st_ref);
        let (rec, den) = if zkml_verifier::fasr_next::is_v6zk(st_ref.version) {
            // The replay's statement byte and mu_t staging stay off the prover thread.
            let p = &proof;
            std::thread::scope(|sc| sc.spawn(move || replay_layer(st_ref, p, c_p2, events, want, main_root, main_log_n, end_shape, mu_ts)).join())
                .unwrap_or_else(|e| std::panic::resume_unwind(e))
        } else {
            replay_layer(st_ref, &proof, c_p2, events, want, main_root, main_log_n, end_shape, mu_ts)
        };
        (rec, None, den)
    };
    assert_eq!(den.is_some(), zkml_verifier::fasr_next::is_v6zk(s.st.version), "skel full: replay Den bundle off its 0xF6 layer");
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    if let Some(r) = &den {
        v6_push_oend(layer, &r.lists.oend);
    }

    // C2': per-column values of every main opening, then 1 opening of the
    // layer's commitments on `C` (main, cast `Y`, exp `Y`).
    let c2p_part = s.c2p.as_ref().map(|cp| {
        use zkml_reduction::fasr_next::c2p::pcs;
        let redo;
        let main_kept;
        let (vals, main): (Vec<Vec<E>>, &Com) = match pre_pipe {
            Some((c, vals)) => {
                main_kept = c;
                (vals, &main_kept)
            }
            None => {
                let st = cp.stacks.borrow();
                let r_v = crate::nvtx::range("c3.c2p.vals");
                let t_v = std::time::Instant::now();
                let main_opens: Vec<_> = rec.opens.iter().filter(|o| fl::is_main(o.0)).collect();
                let mut vals_opt: Vec<Option<Vec<E>>> = vec![None; main_opens.len()];
                #[cfg(feature = "cuda_kernels")]
                let order = eval_exp_block_opens_batch(layer, &cp.map, &main_opens, &mut vals_opt);
                #[cfg(not(feature = "cuda_kernels"))]
                let order: Vec<usize> = (0..main_opens.len()).collect();
                for idx in order {
                    if vals_opt[idx].is_some() {
                        continue;
                    }
                    let (id, pt, _) = main_opens[idx];
                    let mut cols: Vec<_> = cp.map.main.slots.iter().filter(|x| x.id == *id).collect();
                    cols.sort_by_key(|x| x.slot);
                    let n = cols[0].log_size as usize;
                    let slots: Vec<usize> = cols.iter().map(|c| c.slot).collect();
                    if let Some(v) = held_col_evals(layer, *id, n, &slots, &pt[..n]) {
                        vals_opt[idx] = Some(v);
                        continue;
                    }
                    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                    if let Some(v) = Some(unsafe { s.lent.ph.get_mut() }).and_then(|p| dev_casts(p)).and_then(|dc| {
                        dc.col_evals::<E>(&cp.map, *id, &slots, &pt[..n]).map(|r| r.unwrap_or_else(|e| panic!("skel full p2gpu: {e}")))
                    }) {
                        vals_opt[idx] = Some(v);
                        continue;
                    }
                    let (msg, _) = st.get(id).unwrap_or_else(|| panic!("skel full c2p: no stack {id:?}"));
                    vals_opt[idx] = Some(col_evals(msg, n, &slots, &pt[..n]));
                }
                let vals: Vec<Vec<E>> = vals_opt.into_iter().map(|v| v.expect("main val")).collect();
                drop(st);
                drop(r_v);
                eprintln!("[PERF-C2P] main values s={:.3}", t_v.elapsed().as_secs_f64());
                let kept = KEPT_MAIN.with(|k| k.borrow_mut().remove(&u32::from(layer)));
                if let Some(c) = &kept {
                    assert_eq!(
                        c.layer(),
                        Some(u32::from(layer)),
                        "skel full c2p: the kept main commitment is of layer {:?}, the opening is of layer {layer}",
                        c.layer()
                    );
                }
                let was_dropped = kept.is_some();
                let main = match kept.or_else(|| cp.com.borrow_mut().take()) {
                    Some(mut c) => {
                        if was_dropped {
                            let _r = crate::nvtx::range("c3.c2p.redo");
                            pre_open_guard(layer);
                mem::mark(layer, "P4 pre-open");
                            let (root, log_n, _, _) = cp.main;
                            let arena = Some(unsafe { s.lent.ph.get_mut() }).and_then(|p| take_arena(p));
                            restore_main_rows(layer, cp.be, &cp.map, &cp.stacks, log_n, &mut c, arena);
                            check_dev_scrub(unsafe { s.lent.ph.get_mut() });
                            assert_eq!(c.root(), root, "skel full c2p: the kept main commitment has another root");
                        }
                        main_kept = c;
                        &main_kept
                    }
                    None => {
                        let _r = crate::nvtx::range("c3.c2p.redo");
                        pre_open_guard(layer);
                mem::mark(layer, "P4 pre-open");
                        let (root, log_n, log_m, cfg) = cp.main;
                        let arena = Some(unsafe { s.lent.ph.get_mut() }).and_then(|p| take_arena(p));
                        redo = main_commit(cp.be, &cp.map, &cp.stacks, log_n, log_m, cfg, true, arena);
                        check_dev_scrub(unsafe { s.lent.ph.get_mut() });
                        assert_eq!(redo.root(), root, "skel full c2p: the redone main commitment has another root");
                        &redo
                    }
                };
                (vals, main)
            }
        };
        let r_cl = crate::nvtx::range("c3.c2p.claims");
        let claims = fl::main_claims(&cp.map, &rec.opens, &vals).unwrap_or_else(|e| panic!("skel full c2p: {e}"));
        let to_claim = |off: u64, log_size: u32, point: &[E], value: E| pcs::Claim {
            slot: pcs::Subcube { offset: off, log_size },
            point: point.to_vec(),
            value,
        };
        let mut cl: Vec<Vec<pcs::Claim<E>>> = vec![claims.iter().map(|c| to_claim(c.0, c.1, &c.2, c.3)).collect()];
        for &(o, _, _) in &cp.shapes[1..] {
            cl.push(rec.claims.iter().filter(|x| x.0 == o).map(|x| to_claim(x.1.offset, x.1.log_size, &x.2, x.3)).collect());
        }
        drop(r_cl);
        let ys = cp.ys.borrow();
        // The claim values and the redo are done: free the exp stacks and
        // device requant witness before the opening (C4-MEM headroom).
        release_held();
        if let Some(rh) = s.lent.req_hold.take() {
            rh.finish().unwrap_or_else(|e| panic!("[REQDEV] scrub failed on layer {layer}: {e}"));
        }
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        {
            if zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
                // SAFETY: no other borrow of the phase-1 state is live here.
                drain_dev_pool(unsafe { s.lent.ph.get_mut() });
            }
            p4_pre_open_trim();
            pre_open_bytes_guard(layer);
        }
        let mut coms = vec![main];
        for &(o, _, _) in &cp.shapes[1..] {
            coms.push(ys.get(&o).unwrap_or_else(|| panic!("skel full c2p: oracle {o} was never committed")));
        }
        // Mode 7 (E-9): the mask is committed after every data commitment, before T1; no claims.
        let mask = hiding_layer().then(|| {
            let ell_max = cp.shapes.iter().map(|&(_, n, m)| n - m).max().expect("a layer has a main commitment");
            cp.be.commit_mask(layer, ell_max)
        });
        if let Some(m) = &mask {
            coms.push(m);
            cl.push(Vec::new());
        }
        let r_o = crate::nvtx::range("c3.c2p.open");
        crate::skel::attempt::abort_point("in_layer_opening");
        // Port closings of a masked layer (S11): the whole list reaches T2, or the layer refuses.
        let lin: Vec<crate::c2p_gpu::LinClaim<E>> = if zkml_verifier::fasr_next::is_part_f(sk::stmt_version()) && crate::skel::msc_route::port_layer(u32::from(layer)) {
            let (closings, edges) = crate::skel::msc_route::port_layer_end_formb(u32::from(layer)).unwrap_or_else(|e| panic!("skel full c2p: {e}"));
            // Form (b): every class B final is bound by its receiving unit (closed list, 291).
            let nb = crate::skel::msc_route::formb_check(&edges, &closings).unwrap_or_else(|e| panic!("skel full c2p: {e}"));
            assert_eq!(nb, crate::skel::msc_route::FORMB_B_PER_LAYER, "skel full c2p: {}", crate::skel::msc_route::NAME_EDGE_COUNT);
            // Class A (M-X91): every clear final of the closed list is folded into its sigma claim (85).
            let na = crate::skel::msc_route::vf_check(&edges, &closings).unwrap_or_else(|e| panic!("skel full c2p: {e}"));
            assert_eq!(na, zkml_reduction::resident::reduce::masked_port::vf_per_layer(), "skel full c2p: {}", crate::skel::msc_route::NAME_VF_COUNT);
            // A bound, folded or homed final needs no column; at 0xF6 none is left (G1).
            let lin = crate::skel::msc_route::layer_lin_claims_formb(&closings, &edges, cp.main.1, &|c| crate::skel::msc_route::port_phi_take(c).unwrap_or_else(|e| panic!("skel full c2p: {e}")), &|_, _| Err("skel full c2p: the atom column term of a scalar claim is the layer-lin owner's (none wired)".to_string()))
            .unwrap_or_else(|e| panic!("skel full c2p: {e}"));
            crate::skel::msc_route::check_layer_lin_formb(&closings, &edges, &lin).unwrap_or_else(|e| panic!("skel full c2p: {e}"));
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            let lin = match &den {
                Some(r) => v6_layer_ol(s.st, cp.main.1, &closings, &edges, lin, r).unwrap_or_else(|e| panic!("skel full c2p: {e}")),
                None => lin,
            };
            let oracles: Vec<u32> = cp.shapes.iter().map(|x| u32::from(x.0)).collect();
            lin_to_gpu(&lin, &oracles).unwrap_or_else(|e| panic!("skel full c2p: {e}"))
        } else {
            assert!(den.is_none(), "skel full c2p: 0xF6 layer {layer} has a Den bundle and no port list");
            Vec::new()
        };
        let op = cp.be.open(&coms, &cl, lin.as_slice(), &mut s.chain);
        if zkml_verifier::fasr_next::is_v6zk(sk::stmt_version()) {
            crate::skel::msc_route::drop_layer(u32::from(layer));
        }
        drop(r_o);
        let n: Vec<String> = cp.shapes.iter().zip(&cl).map(|(x, v)| format!("oracle {} {} claims", x.0, v.len())).collect();
        eprintln!("[SKEL] C2' opening: {} ({} main openings)", n.join(", "), vals.len());
        fl::C2pPart { main_root: cp.main.0, mask_root: mask.as_ref().map(|m| m.root()), vals, opening: op }
    });
    release_held();
    fl::sync_t(t, &s.chain.digest());

    let states = s.states.borrow();
    let r_open = crate::nvtx::range("c3.open");
    let mut opens = Vec::with_capacity(rec.opens.len());
    for (id, pt, v) in rec.opens.iter().filter(|o| s.c2p.is_none() || !fl::is_main(o.0)) {
        let ps = states.get(id).unwrap_or_else(|| panic!("skel full: no state for {id:?}"));
        sk::absorb_open_frame(t, s.st.layer, *id, pt, *v);
        let (val, pf) = pcs.open_ext(ps, pt, t);
        assert_eq!(val, *v, "skel full: the opening value of {id:?}");
        opens.push(pf);
    }
    drop(r_open);
    eprintln!(
        "[SKEL] full layer proved: {} casts, {} requant heads, {} exp heads, {} openings",
        s.st.casts.len(),
        s.st.reqs.len(),
        s.st.exp_heads(),
        opens.len()
    );
    drop(states);
    if let Some(rh) = s.lent.req_hold.take() {
        rh.finish().unwrap_or_else(|e| panic!("[REQDEV] scrub failed on layer {layer}: {e}"));
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    crate::gpu1to1::ak3_mem::report("layer proved");
    let hfracs = s.st.casts.iter().find_map(|c| c.mlph.as_ref()).map_or_else(Vec::new, |m| m.hfracs.clone());
    let sec = FullSection { roots: s.roots, denoms: s.denoms, hfracs, proof, opens, c2p: c2p_part };
    let (total, var, canon) = fl::section_census(&sec);
    eprintln!("[SKEL] full section census: {total} B, dedup-variable {var} B, full-path canonical {canon} B");
    match fl::section_map(&sec) {
        Some(m) => eprintln!(
            "[SKEL] section map (offsets from the section start): {}",
            m.iter()
                .chain(s.c2p.as_ref().and_then(|cp| fl::c2p_offsets(&sec, &cp.shapes)).iter().flatten())
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        None => eprintln!("[SKEL] section map: none (a part is absent or the codec drifted)"),
    }
    fl::taglog_flush();
    SECTIONS.lock().unwrap_or_else(|e| e.into_inner()).push((layer, sec));
    layer
}

mod mem {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::Duration;

    static PEAK_RSS: AtomicU64 = AtomicU64::new(0);
    static PEAK_DEV: AtomicU64 = AtomicU64::new(0);
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static SAMPLER: Mutex<Option<SamplerGuard>> = Mutex::new(None);

    /// RAII guard for the `c4-mem` background sampler; signals stop and joins on drop.
    pub(super) struct SamplerGuard {
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl SamplerGuard {
        pub(super) fn spawn_loop(ms: u64, mut body: impl FnMut() + Send + 'static) -> Option<Self> {
            let stop = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&stop);
            let period = Duration::from_millis(ms);
            let slice = Duration::from_millis(ms.clamp(1, 20));
            let handle = std::thread::Builder::new()
                .name("c4-mem".into())
                .spawn(move || {
                    while !flag.load(Ordering::Acquire) {
                        body();
                        let mut rem = period;
                        while !rem.is_zero() && !flag.load(Ordering::Acquire) {
                            let d = rem.min(slice);
                            std::thread::sleep(d);
                            rem = rem.saturating_sub(d);
                        }
                    }
                })
                .ok()?;
            Some(Self { stop, handle: Some(handle) })
        }

        /// Control only: detach the thread so drop never joins; the caller stops it by the flag.
        #[cfg(test)]
        pub(super) fn detach_for_control(mut self) -> Arc<AtomicBool> {
            let stop = Arc::clone(&self.stop);
            drop(self.handle.take());
            std::mem::forget(self);
            stop
        }

        fn spawn(ms: u64) -> Option<Self> {
            Self::spawn_loop(ms, || {
                let _ = sample();
            })
        }
    }

    impl Drop for SamplerGuard {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn on() -> bool {
        zkml_reduction::runtime::flag("ZKML_C4_MEM")
    }

    fn dev_used() -> Option<u64> {
        #[cfg(feature = "cuda_kernels")]
        {
            use crate::gpu1to1::k2_ffi as f;
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: valid out pointers; cudaMemGetInfo has no other effect. The raw entry: the pool's
            // idle and pending bytes are NOT counted as free here (review of W6, F-1).
            let ok = unsafe { f::zkml_1to1_k2_mem_free_raw(&mut free) == 0 && f::zkml_1to1_k2_mem_total(&mut total) == 0 };
            ok.then(|| total.saturating_sub(free) as u64)
        }
        #[cfg(not(feature = "cuda_kernels"))]
        None
    }

    fn sample() -> (u64, Option<u64>) {
        let r = zkml_reduction::profile::rss_bytes().unwrap_or(0);
        PEAK_RSS.fetch_max(r, Ordering::Relaxed);
        let d = dev_used();
        if let Some(d) = d {
            PEAK_DEV.fetch_max(d, Ordering::Relaxed);
        }
        (r, d)
    }

    pub(super) fn start() {
        if !on() {
            return;
        }
        T0.get_or_init(std::time::Instant::now);
        let mut g = SAMPLER.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            let ms = std::env::var("ZKML_C4_MEM_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(100u64).max(10);
            *g = SamplerGuard::spawn(ms);
        }
    }

    pub(super) fn stop() {
        let guard = SAMPLER.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(guard);
    }

    #[cfg(target_os = "linux")]
    fn proc_dev_nvml() -> Option<Option<u64>> {
        use core::ffi::{c_char, c_int, c_uint, c_void};
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct ProcInfo {
            pid: u32,
            used_gpu_memory: u64,
            gpu_instance_id: u32,
            compute_instance_id: u32,
        }
        type InitFn = unsafe extern "C" fn() -> c_int;
        type CountFn = unsafe extern "C" fn(*mut c_uint) -> c_int;
        type HandleFn = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
        type ProcsFn = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcInfo) -> c_int;
        struct Nvml {
            handles: Vec<*mut c_void>,
            procs: ProcsFn,
        }
        // SAFETY: NVML device handles and function pointers are process-global and thread-safe.
        unsafe impl Send for Nvml {}
        unsafe impl Sync for Nvml {}
        static NVML: std::sync::OnceLock<Option<Nvml>> = std::sync::OnceLock::new();
        let api = NVML.get_or_init(|| {
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            }
            const RTLD_LAZY: c_int = 1;
            let h = unsafe { dlopen(c"libnvidia-ml.so.1".as_ptr(), RTLD_LAZY) };
            if h.is_null() {
                return None;
            }
            let init_p = unsafe { dlsym(h, c"nvmlInit_v2".as_ptr()) };
            let cnt_p = unsafe { dlsym(h, c"nvmlDeviceGetCount_v2".as_ptr()) };
            let hdl_p = unsafe { dlsym(h, c"nvmlDeviceGetHandleByIndex_v2".as_ptr()) };
            let mut pr_p = unsafe { dlsym(h, c"nvmlDeviceGetComputeRunningProcesses_v3".as_ptr()) };
            if pr_p.is_null() {
                pr_p = unsafe { dlsym(h, c"nvmlDeviceGetComputeRunningProcesses_v2".as_ptr()) };
            }
            if init_p.is_null() || cnt_p.is_null() || hdl_p.is_null() || pr_p.is_null() {
                return None;
            }
            let init: InitFn = unsafe { std::mem::transmute(init_p) };
            let get_cnt: CountFn = unsafe { std::mem::transmute(cnt_p) };
            let get_hdl: HandleFn = unsafe { std::mem::transmute(hdl_p) };
            let procs: ProcsFn = unsafe { std::mem::transmute(pr_p) };
            if unsafe { init() } != 0 {
                return None;
            }
            let mut n: c_uint = 0;
            if unsafe { get_cnt(&mut n) } != 0 {
                return None;
            }
            let mut handles = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut dev = std::ptr::null_mut();
                if unsafe { get_hdl(i, &mut dev) } == 0 && !dev.is_null() {
                    handles.push(dev);
                }
            }
            Some(Nvml { handles, procs })
        });
        let api = api.as_ref()?;
        let me = std::process::id();
        const NVML_INSUFFICIENT_SIZE: c_int = 7;
        let mut buf = vec![ProcInfo::default(); 64];
        for &dev in &api.handles {
            let mut n = buf.len() as c_uint;
            let mut rc = unsafe { (api.procs)(dev, &mut n, buf.as_mut_ptr()) };
            if rc == NVML_INSUFFICIENT_SIZE && n > 0 {
                buf.resize(n as usize, ProcInfo::default());
                rc = unsafe { (api.procs)(dev, &mut n, buf.as_mut_ptr()) };
            }
            if rc == 0 {
                for p in &buf[..(n as usize).min(buf.len())] {
                    if p.pid == me && p.used_gpu_memory != u64::MAX {
                        return Some(Some(p.used_gpu_memory));
                    }
                }
            }
        }
        Some(None)
    }

    fn proc_dev() -> Option<u64> {
        #[cfg(target_os = "linux")]
        if let Some(v) = proc_dev_nvml() {
            return v;
        }
        let o = std::process::Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
            .output()
            .ok()?;
        let me = std::process::id().to_string();
        String::from_utf8_lossy(&o.stdout).lines().find_map(|l| {
            let (pid, mib) = l.split_once(',')?;
            (pid.trim() == me).then(|| mib.trim().parse::<u64>().ok().map(|m| m << 20)).flatten()
        })
    }

    /// AK3 allocator live and peak bytes (the new arguments' device buffers).
    fn ak3() -> Option<(u64, u64)> {
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        return Some((crate::gpu1to1::ak3_mem::live_bytes() as u64, crate::gpu1to1::ak3_mem::peak_bytes() as u64));
        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        None
    }

    /// 1 `[C4-MEM]` line; resets the peaks to the values now.
    pub(super) fn mark(layer: u16, phase: &str) {
        if !on() {
            return;
        }
        start();
        let (r, d) = sample();
        let pr = PEAK_RSS.swap(r, Ordering::Relaxed);
        let pd = PEAK_DEV.swap(d.unwrap_or(0), Ordering::Relaxed);
        const G: f64 = (1u64 << 30) as f64;
        let gib = |x: Option<u64>| x.map_or("?".to_string(), |b| format!("{:.3}", b as f64 / G));
        let a = ak3();
        eprintln!(
            "[C4-MEM] layer {layer} {phase}: t {:.2} s, host rss {} GiB, host peak since last mark {} GiB, \
             device used {} GiB, device peak since last mark {} GiB, process device {} GiB, \
             ak3 live {} GiB, ak3 peak {} GiB, resident caches {}, scrub_plain {:.2} s {:.2} GiB",
            T0.get().map_or(0.0, |t| t.elapsed().as_secs_f64()),
            gib(Some(r)),
            gib(Some(pr)),
            gib(d),
            gib(d.map(|_| pd)),
            gib(proc_dev()),
            gib(a.map(|x| x.0)),
            gib(a.map(|x| x.1)),
            caches(),
            crate::gpu_pipeline::scrub_stats().0,
            crate::gpu_pipeline::scrub_stats().1 as f64 / G,
        );
    }

    fn caches() -> String {
        #[cfg(feature = "cuda_kernels")]
        {
            // ZKML-DISPATCH-UNREGISTERED: host cache bookkeeping, no kernel launch.
            let (on, ob, rn, rb) = crate::gpu_ntt::resident_cache_stats();
            let g = |b: usize| b as f64 / (1u64 << 30) as f64;
            return format!("operand {on} ({:.3} GiB), reveal {rn} ({:.3} GiB)", g(ob), g(rb));
        }
        #[cfg(not(feature = "cuda_kernels"))]
        "n/a".to_string()
    }
}

/// A `[C4-MEM]` mark from outside this module (no-op without `ZKML_C4_MEM`).
pub fn mem_mark(layer: u16, phase: &str) {
    mem::mark(layer, phase);
}
