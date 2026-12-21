#[path = "../registration_prove.rs"]
mod registration_prove;

use std::path::PathBuf;

use registration_prove::{
    build_registration, toy_weights, BuildOpts, HideSeedPad, PcsKind, ProveOpts, WeightSet,
};
use zkml_verifier::fasr_next::{is_v6zk, DEV_BUILD};
use zkml_verifier::registration_v4::ew::EwMatrix;
use zkml_verifier::registration_v4::key_lock::{default_key_registry_dir, KeyLock};
use zkml_verifier::registration_v4::v6zk::{
    finalize_registration, ledger_status, parse_mr14_file, scrub_and_remove, ModelDirs, Refusal,
    N_MAX_V6, NAME_R_W2, NAME_REG_MALFORMED, U_REG,
};
use zkml_verifier::registration_v4::wrange::{FieldCfg, Gl, Kind, Layout, Toy, WrangeVerifier};

/// Scrubs `path` on drop unless disarmed.
struct OutGuard {
    path: PathBuf,
    armed: bool,
}

impl Drop for OutGuard {
    fn drop(&mut self) {
        if self.armed && self.path.exists() {
            if let Err(e) = scrub_and_remove(&self.path) {
                eprintln!("{e}");
            }
        }
    }
}

struct Args {
    out: PathBuf,
    hw_dir: PathBuf,
    ledger_dir: PathBuf,
    layout: String,
    set: WeightSet,
    seed: u64,
    rv: u8,
    n_max: u32,
    toy_field: bool,
    /// `--opening c2p`: the real C2' joint opening over the toy layout (the default is the trusting DEV kind).
    c2p: bool,
    /// `--zkll PATH`: the closed-weights checkpoint of `--layout llama32-1b`.
    zkll: Option<PathBuf>,
    /// `--key-file PATH`: the persistent model key `k_R` of that model (32 B, mode 0600). The caller
    /// names it: nothing derived from the weights names a file.
    key_file: Option<PathBuf>,
    /// `--key-registry DIR`: shared host custody-registry directory for cross-directory `k_R`
    /// fingerprint locks (must be absolute; defaults to `FASR_KEY_REGISTRY_DIR`,
    /// `XDG_STATE_HOME/fasr/reg_key_registry`, or `HOME/.local/state/fasr/reg_key_registry`).
    key_registry: Option<PathBuf>,

    dev_stats: bool,
    /// `--verify-reg PATH`: read-only verification of an existing `.v6reg` file with the
    /// production `WrangeVerifier::production_with_opening(&C2P_OPENER)` (+ optional live
    /// `R_R == X_R` and `verify_end_registered` MR14 checks when `--zkll` and `--key-file` are set).
    verify_reg: Option<PathBuf>,
    /// `--ledger-count PATH`: read-only ledger count print for the `.mr14` file at `PATH`
    /// under `--hw-dir` and `--ledger-dir` (never modifies any file).
    ledger_count: Option<PathBuf>,
}

fn bad_arg(msg: String) -> Refusal {
    Refusal { name: NAME_REG_MALFORMED, site: "zkml_register", detail: msg }
}

fn parse_args() -> Result<Args, Refusal> {
    let mut it = std::env::args().skip(1);
    let (mut out, mut hw, mut led) = (None, None, None);
    let mut a = Args {
        out: PathBuf::new(),
        hw_dir: PathBuf::new(),
        ledger_dir: PathBuf::new(),
        layout: "toy-small".into(),
        set: WeightSet::A,
        seed: 1,
        rv: 128,
        n_max: N_MAX_V6,
        toy_field: false,
        c2p: false,
        zkll: None,
        key_file: None,
        key_registry: None,
        dev_stats: false,
        verify_reg: None,
        ledger_count: None,
    };
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or_else(|| bad_arg(format!("{k} needs a value")));
        match k.as_str() {
            "--out" => out = Some(PathBuf::from(v()?)),
            "--hw-dir" => hw = Some(PathBuf::from(v()?)),
            "--ledger-dir" => led = Some(PathBuf::from(v()?)),
            "--layout" => a.layout = v()?,
            "--zkll" => a.zkll = Some(PathBuf::from(v()?)),
            "--key-file" => a.key_file = Some(PathBuf::from(v()?)),
            "--key-registry" => a.key_registry = Some(PathBuf::from(v()?)),
            "--dev-stats" => a.dev_stats = true,
            "--verify-reg" => a.verify_reg = Some(PathBuf::from(v()?)),
            "--ledger-count" => a.ledger_count = Some(PathBuf::from(v()?)),
            "--set" => {
                a.set = match v()?.as_str() {
                    "A" => WeightSet::A,
                    "B" => WeightSet::B,
                    o => return Err(bad_arg(format!("--set {o}: A or B"))),
                }
            }
            "--seed" => a.seed = v()?.parse().map_err(|e| bad_arg(format!("--seed: {e}")))?,
            "--rv" => a.rv = v()?.parse().map_err(|e| bad_arg(format!("--rv: {e}")))?,
            "--n-max" => a.n_max = v()?.parse().map_err(|e| bad_arg(format!("--n-max: {e}")))?,
            "--field" => {
                a.toy_field = match v()?.as_str() {
                    "gl" => false,
                    "toy" => true,
                    o => return Err(bad_arg(format!("--field {o}: gl or toy"))),
                }
            }
            "--opening" => {
                a.c2p = match v()?.as_str() {
                    "trusting" => false,
                    "c2p" => true,
                    o => return Err(bad_arg(format!("--opening {o}: trusting or c2p"))),
                }
            }

            o => return Err(bad_arg(format!("unknown argument {o} (flags: --out --hw-dir --ledger-dir --ledger-count --verify-reg --layout --zkll --key-file --key-registry)"))),
        }
    }
    if a.verify_reg.is_some() {
        return Ok(a);
    }
    let need = |x: Option<PathBuf>, n: &str| x.ok_or_else(|| bad_arg(format!("{n} is required")));
    if a.ledger_count.is_some() {
        a.hw_dir = need(hw, "--hw-dir")?;
        a.ledger_dir = need(led, "--ledger-dir")?;
        return Ok(a);
    }
    a.out = need(out, "--out")?;
    a.hw_dir = need(hw, "--hw-dir")?;
    a.ledger_dir = need(led, "--ledger-dir")?;
    Ok(a)
}

/// Pseudo-matrices of a toy layout: each `down`, `o`, `gate` and `up` chunk read as
/// 16 rows. The shape is a test shape; the predicates are the ones of the real tool.
fn toy_matrices<'a>(layout: &Layout, cells: &'a [i64]) -> Vec<EwMatrix<'a>> {
    let cc = layout.chunk_cells();
    let rows = 16.min(cc);
    layout
        .kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| matches!(k, Kind::Down | Kind::O | Kind::Gate | Kind::Up))
        .map(|(c, k)| EwMatrix { kind: *k, rows, cols: cc / rows, cells: &cells[c * cc..(c + 1) * cc] })
        .collect()
}

fn run<C: FieldCfg>(a: &Args, stmt: u8, layout: &Layout, guard: &mut OutGuard) -> Result<(), Refusal> {
    let cells = registration_prove::Sv(toy_weights(layout, a.set, a.seed));
    let mats = toy_matrices(layout, &cells);
    let mut pad = HideSeedPad { stmt };

    zkml_proto::hide_seed::seed_journal_begin();
    if a.c2p && std::any::TypeId::of::<C>() != std::any::TypeId::of::<Gl>() {
        return Err(bad_arg("--opening c2p runs over Goldilocks only (--field gl)".into()));
    }
    let (verifier, prove) = if a.c2p {
        let h = registration_prove::new_c2p(layout, true, a.rv, a.n_max, stmt, &mut pad)?;
        (
            WrangeVerifier::test_c2p_over_toy(&zkml_reduction::fasr_next::c2p_verify::joint::C2P_OPENER_TOY, None),
            ProveOpts::<C> { pcs: PcsKind::C2p, c2p: Some(h), ..Default::default() },
        )
    } else {
        (WrangeVerifier::dev_trusting(DEV_BUILD)?, ProveOpts::<C> { pcs: PcsKind::TrustingDev, ..Default::default() })
    };
    let opts = BuildOpts::<C> { prove, stmt, rv: a.rv, n_max: a.n_max, tool_caps: None };
    // `cells` is an `Sv`: zeroed on every exit of this function.
    let (reg, bytes, r_r) = build_registration::<C>(layout, &cells, &mats, &mut pad, &opts)?;
    // Before any output file exists: a repeated seed (or no seed at all) under R_R refuses here.
    zkml_proto::hide_seed::seed_journal_finish(stmt, &a.ledger_dir, &r_r)
        .map_err(|e| Refusal { name: e.name, site: "zkml_register seed log", detail: e.detail })?;
    if let Some(parent) = a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| bad_arg(format!("create {parent:?}: {e}")))?;
    }
    guard.armed = true;
    std::fs::write(&a.out, &bytes).map_err(|e| bad_arg(format!("write {:?}: {e}", a.out)))?;
    let dirs = ModelDirs { hw_dir: a.hw_dir.clone(), ledger_dir: a.ledger_dir.clone() };
    let acc = finalize_registration(&a.out, stmt, DEV_BUILD, &verifier, &dirs)?;
    let l = reg.n_layers;
    let ((log_n, log_m), _) = zkml_reduction::fasr_next::c2p_verify::pe_shapes((1, 4096, l))
        .ok_or_else(|| bad_arg(format!("layer count {l} is not a registered proof-end layout")))?;
    let rec = acc.mr14_file_bytes(log_n, log_m);
    let p = format!("{}.mr14", a.out.display());
    std::fs::write(&p, &rec).map_err(|e| bad_arg(format!("write {p}: {e}")))?;
    guard.armed = false;
    println!("wrote {}  ({} B)  version-6 registration, layout {}", a.out.display(), bytes.len(), a.layout);
    println!("wrote {p}  ({} B)  MR14 + REG14 (+ RT14 when R_Z is read) of an ACCEPTED version-6 registration", rec.len());
    if a.c2p {
        println!("DEV ONLY ({stmt:#04X}, toy layout): C2' joint opening");
    } else {
        println!("DEV ONLY ({stmt:#04X}, toy layout): TRUSTING DEV opening is UNVERIFIED");
    }
    Ok(())
}

/// The host copies of the checkpoint (raw `fp8` weights, the field tensors, the embedding, the
/// gathered input): scrubbed on drop.
struct ScrubModel {
    model: zkml_proto::toy_model::ToyModel,
    fw: Vec<zkml_proto::resident::model::sound::LayerFieldWeights>,
}

impl Drop for ScrubModel {
    fn drop(&mut self) {
        use zkml_reduction::wipe::scrub_vec;
        scrub_vec(&mut self.model.w_embed);
        scrub_vec(&mut self.model.w_unemb);
        scrub_vec(&mut self.model.x0);
        for l in &mut self.model.layers {
            for v in l.wqs.iter_mut().chain(l.wos.iter_mut()).chain(l.wks.iter_mut()).chain(l.wvs.iter_mut()) {
                scrub_vec(v);
            }
            scrub_vec(&mut l.wgate);
            scrub_vec(&mut l.wup);
            scrub_vec(&mut l.wdown);
        }
        for w in &mut self.fw {
            for v in w.wq.iter_mut().chain(w.wo.iter_mut()).chain(w.wk.iter_mut()).chain(w.wv.iter_mut()) {
                scrub_vec(v);
            }
            scrub_vec(&mut w.gate);
            scrub_vec(&mut w.up);
            scrub_vec(&mut w.down);
        }
    }
}

/// `--layout llama32-1b` (F-2 Phase 2): map the closed `.zkll` onto the canonical `X_R` chunks,
/// refuse any cell off the grid of its kind by name, load or create `k_R`, run the GPU
/// registration prover (`R_R` under `k_R` at `rv`, R-WRANGE, shared `d_w`/`d_pad_a` EW-N,
/// `Q = 1` joint C2' opening over `[R_R, R_A, R_H, R_Z, Mask 13]`), verify with same-tree
/// `WrangeVerifier::production_with_opening(&C2P_OPENER)`, and write `<out>.mr14` ONLY after
/// `Accepted`.
fn real_layout(a: &Args, stmt: u8, guard: &mut OutGuard) -> Result<(), Refusal> {
    let zkll = a.zkll.as_ref().ok_or_else(|| bad_arg("--layout llama32-1b needs --zkll PATH".into()))?;
    let path = zkll.to_str().ok_or_else(|| bad_arg("--zkll: not UTF-8".into()))?;
    // The E4M3 mantissas of F-1 are the OCP grid: set it before the load, as `apply_grid_from_env` does.
    zkml_proto::fp8::set_grid(zkml_proto::fp8::Fp8Grid::Ocp448).map_err(|e| bad_arg(format!("fp8 grid: {e}")))?;
    let model = zkml_proto::toy_model::ToyModel::from_zkll(path);
    let fw = model.field_weights();
    // Secret class: every host copy of the weights is zeroed (with a read-back) when this guard
    // drops, on a refusal and on an unwind alike.
    let g = ScrubModel { model, fw };
    let layout = Layout::llama32_1b();
    let map = registration_prove::XrMapper::new(&layout, &g.model.w_embed, &g.model.w_unemb, &g.fw)?;
    let rep = map.scan();
    // Public layout data only: chunk counts per kind. A count of cells, a magnitude or a digest of
    // the mapped cells is weight-derived (Secret class) and prints under `--dev-stats` only.
    println!("X_R map: {} chunks, {}", rep.chunks, if rep.off_grid == 0 { "every cell on the grid of its kind" } else { "REFUSED" });
    for (k, n, nz, off, mx) in &rep.per_kind {
        println!("  kind {k:?}: {n} chunks");
        if a.dev_stats {
            println!("    DEV-STATS: {nz} nonzero, {off} off-grid, max |m| {mx}");
        }
    }
    if a.dev_stats {
        println!("DEV-STATS: {} nonzero cells, {} off-grid cells", rep.nonzero, rep.off_grid);
        println!(
            "DEV-STATS: UNSALTED map digest {} (a confirmation oracle for a guessed weight set)",
            rep.digest.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
    }
    rep.strict()?;
    let kp = a.key_file.as_ref().ok_or_else(|| bad_arg("--layout llama32-1b needs --key-file PATH for k_R".into()))?;
    // CC-03: 1 registration per k_R across directories and --hw-dir values. Local locks sit beside
    // the key file and the 3rd fingerprint lock sits in the shared host custody registry; both are
    // claimed (O_EXCL) before any registering work, released on refusal before `commit`, and kept
    // permanently after `commit` (also on a V_reg refusal: fail closed).
    #[allow(unused_mut)]
    let mut key_lock = KeyLock::claim(kp)?;
    let reg_dir = match a.key_registry.as_ref() {
        Some(d) => d.clone(),
        None => default_key_registry_dir()?,
    };
    key_lock.attach_registry(&reg_dir, kp)?;

    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    {
        use registration_prove::PadSource;
        use zkml_proto::gpu_wrange::{reg_v6, GpuPadSource, WeightChunks};
        use zkml_proto::skel::v4::registered::ModelKey;
        use zkml_reduction::fasr_next::c2p::pcs::ORACLE_MODEL;

        struct PadAdapter(HideSeedPad);
        impl GpuPadSource for PadAdapter {
            fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String> {
                self.0.words(n)
            }
        }
        struct XrChunks<'a>(&'a registration_prove::XrMapper<'a>);
        impl WeightChunks for XrChunks<'_> {
            fn n_chunks(&self) -> usize {
                self.0.chunks()
            }
            fn fill(&mut self, c: usize, out: &mut [i64]) -> Result<(), Refusal> {
                let st = self.0.fill_chunk(c, out);
                if st.off_grid > 0 {
                    return Err(bad_arg(format!("chunk {c} holds an off-grid cell")));
                }
                Ok(())
            }
        }

        let key = ModelKey::load_or_create(kp).map_err(|e| bad_arg(format!("k_R: {e}")))?;
        key_lock.seal_fp(kp)?;
        let sd = key.oracle_seed(ORACLE_MODEL, a.rv).map_err(|e| bad_arg(format!("k_R oracle_seed: {e}")))?;
        let mut seed_buf = reg_v6::ScrubSeed::new(sd.as_array());
        println!("k_R: 32 B, mode 0600, loaded from the --key-file path (the key and the path are never derived from the weights)");

        // RegTailRun and verify_reg must use the same statement byte.
        zkml_reduction::resident::reduce::masked_port::set_statement_byte(stmt);
        zkml_proto::hide_seed::seed_journal_begin();
        let mut pad = PadAdapter(HideSeedPad { stmt });
        let mut chunks = XrChunks(&map);
        let (reg, bytes, r_r, stats) = reg_v6::prove_registration_gpu(
            &layout,
            &mut chunks,
            seed_buf.as_mut_array(),
            &mut pad,
            a.rv,
            a.n_max,
            stmt,
            None,
        )?;
        drop(seed_buf);
        // Drop host weights before verification and disk write (scrubs immediately).
        drop(g);

        zkml_proto::hide_seed::seed_journal_finish(stmt, &a.ledger_dir, &r_r)
            .map_err(|e| Refusal { name: e.name, site: "zkml_register seed log", detail: e.detail })?;
        if let Some(parent) = a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| bad_arg(format!("create {parent:?}: {e}")))?;
        }
        guard.armed = true;
        std::fs::write(&a.out, &bytes).map_err(|e| bad_arg(format!("write {:?}: {e}", a.out)))?;

        let verifier = WrangeVerifier::production_with_opening(
            &zkml_reduction::fasr_next::c2p_verify::joint::C2P_OPENER,
        );
        let dirs = ModelDirs { hw_dir: a.hw_dir.clone(), ledger_dir: a.ledger_dir.clone() };
        let t_ver = std::time::Instant::now();
        key_lock.commit();
        let acc = finalize_registration(&a.out, stmt, DEV_BUILD, &verifier, &dirs)?;
        let verify_ms = t_ver.elapsed().as_millis() as u64;

        let l = reg.n_layers;
        let ((log_n, log_m), _) = zkml_reduction::fasr_next::c2p_verify::pe_shapes((1, 4096, l))
            .ok_or_else(|| bad_arg(format!("layer count {l} is not a registered proof-end layout")))?;
        let rec = acc.mr14_file_bytes(log_n, log_m);
        let p = format!("{}.mr14", a.out.display());
        std::fs::write(&p, &rec).map_err(|e| bad_arg(format!("write {p}: {e}")))?;
        guard.armed = false;

        let r_hex: String = r_r.iter().map(|b| format!("{b:02x}")).collect();
        println!("wrote {}  ({} B)  version-6 registration, layout llama32-1b, rv={}", a.out.display(), bytes.len(), a.rv);
        println!("wrote {p}  ({} B)  MR14 + REG14 + RT14 of an ACCEPTED version-6 registration", rec.len());
        println!("R_R: {r_hex}");
        println!(
            "TIMING_MS: total={} upload={} commit_rr={} wrange={} ew_norm={} joint_open={} verify={}",
            stats.total_ms,
            stats.upload_ms,
            stats.commit_rr_ms,
            stats.wrange_ms,
            stats.ew_norm_ms,
            stats.joint_open_ms,
            verify_ms
        );
        println!(
            "MEM_AUDIT: peak_vram_bytes={} ({:.2} GiB) f17_chunks={} opening_bytes={} rs_d2h={:?} rs_scrub={:?}",
            stats.peak_vram_bytes,
            stats.peak_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            stats.f17_chunks_checked,
            stats.opening_bytes,
            stats.rs_d2h_counts,
            stats.rs_scrub_stats
        );
        println!("DEV ONLY ({stmt:#04X}): private weights, not masked");
        Ok(())
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel")))]
    {
        let _ = (kp, stmt, guard, &key_lock);
        Err(bad_arg(
            "the real layout requires a GPU build with --features cuda_kernels,field_k3,skel".into(),
        ))
    }
}

fn stmt_from_env() -> u8 {
    match std::env::var("ZKML_STMT_VERSION") {
        Ok(v) if v.trim() == "dev_v6zk" => zkml_verifier::fasr_next::STMT_DEV_V6ZK,
        Ok(v) if v.trim() == "dev_v7zk" => zkml_verifier::fasr_next::STMT_DEV_V7ZK,
        _ => zkml_proto::stmt_v13::version_from_env(),
    }
}

fn verify_reg_file(a: &Args, stmt: u8, path: &std::path::Path) -> Result<(), Refusal> {
    let bytes = std::fs::read(path).map_err(|e| bad_arg(format!("read {path:?}: {e}")))?;
    zkml_reduction::resident::reduce::masked_port::set_statement_byte(stmt);
    let verifier = WrangeVerifier::production_with_opening(
        &zkml_reduction::fasr_next::c2p_verify::joint::C2P_OPENER,
    );
    let t0 = std::time::Instant::now();
    let acc = zkml_verifier::registration_v4::v6zk::admit(stmt, DEV_BUILD, &bytes, &verifier)?;
    let verify_ms = t0.elapsed().as_millis() as u64;
    let reg = acc.registration();
    let r_hex: String = reg.r_r.iter().map(|b| format!("{b:02x}")).collect();
    println!(
        "VERIFY_REG_OK file={} bytes={} r_r={} rv={} n_layers={} verify_ms={}",
        path.display(),
        bytes.len(),
        r_hex,
        reg.rv,
        reg.n_layers,
        verify_ms
    );

    // Check companion .mr14 against EndStatement::private_registered + verify_end_registered (Seam S-V).
    let mr14_path = PathBuf::from(format!("{}.mr14", path.display()));
    if mr14_path.exists() {
        use zkml_reduction::fasr_next::c2p_verify::{
            self as cv,
            gf::E as C2E,
            verify::{Claim, Commitment, LinClaim, LinTerm, Statement, END_LAYER_FIELD, MODE_H1K3E, ORACLE_BOUNDARY, ORACLE_END_MASK, ORACLE_MODEL, SETTLED},
        };
        use zkml_reduction::fasr_next::fs::Blake3Chain;
        let rec = std::fs::read(&mr14_path).map_err(|e| bad_arg(format!("read {mr14_path:?}: {e}")))?;
        if rec.len() < 53 {
            return Err(bad_arg(format!("mr14 file {} too short ({} B)", mr14_path.display(), rec.len())));
        }
        let mr14: [u8; 53] = rec[..53].try_into().expect("53 B");
        let (mo, bo) = cv::pe_shapes((1, 4096, reg.n_layers))
            .ok_or_else(|| bad_arg(format!("layer count {} not registered", reg.n_layers)))?;
        let st = Statement::proof_end_at(mo, bo, MODE_H1K3E);
        let reg_end = cv::v4::EndStatement::private_registered(st.clone(), &mr14, [0x22u8; 32])
            .map_err(|e| bad_arg(format!("private_registered honest: {e:?}")))?;
        if reg_end.est.model_root != reg.r_r || reg_end.rv != reg.rv {
            return Err(bad_arg("MR14 root/rv disagrees with admitted registration".into()));
        }
        // Tamper 1: corrupted MR14 magic -> refused by name.
        let mut bad_mr14_magic = mr14;
        bad_mr14_magic[0] ^= 1;
        let e1 = cv::v4::EndStatement::private_registered(st.clone(), &bad_mr14_magic, [0x22u8; 32])
            .expect_err("tampered MR14 magic must be refused");
        // Tamper 2: invalid rv=1 in MR14 domain -> refused by name.
        let mut bad_mr14_rv = mr14;
        let bad_dom = 0xC200_0005u32 | (1u32 << 8);
        bad_mr14_rv[8..12].copy_from_slice(&bad_dom.to_le_bytes());
        let e2 = cv::v4::EndStatement::private_registered(st.clone(), &bad_mr14_rv, [0x22u8; 32])
            .expect_err("tampered MR14 rv=1 must be refused");
        // Tamper 3: flipped model root in O_end commitments -> verify_end_registered refuses by name.
        let mut flipped_root = reg.r_r;
        flipped_root[0] ^= 1;
        let cs_bad = vec![
            Commitment { root: flipped_root, log_n: mo.0, log_m: mo.1, layer: END_LAYER_FIELD, oracle: ORACLE_MODEL, mode: MODE_H1K3E },
            Commitment { root: [0x22u8; 32], log_n: bo.0, log_m: bo.1, layer: END_LAYER_FIELD, oracle: ORACLE_BOUNDARY, mode: MODE_H1K3E },
            Commitment { root: [0x33u8; 32], log_n: mo.0 - mo.1 + 1, log_m: 1, layer: END_LAYER_FIELD, oracle: ORACLE_END_MASK, mode: MODE_H1K3E },
        ];
        let end_singles = vec![vec![], vec![Claim { offset: 0, log_size: 0, point: vec![], value: C2E::ONE }], vec![]];
        let end_lin = vec![LinClaim {
            terms: vec![
                LinTerm { oracle: ORACLE_MODEL, offset: 0, log_size: 0, point: vec![], coef: C2E::ONE },
                LinTerm { oracle: ORACLE_BOUNDARY, offset: 0, log_size: 0, point: vec![], coef: C2E::ONE },
            ],
            value: C2E::ONE,
        }];
        let mut ch3 = Blake3Chain::new(b"MR14-TAMPER-TEST", 7, 3, &[0u8; 32]);
        let e3 = cv::v4::verify_end_registered(stmt, &mut ch3, &reg_end, &SETTLED, &cs_bad, &end_singles, &end_lin, &[])
            .expect_err("flipped R_R root in verify_end_registered must be refused");
        assert!(e3.why.contains("root mismatch: model root differs from MR14"), "unexpected e3: {e3:?}");
        // Tamper 4: wrong statement byte 0xF4 -> verify_end_registered refuses by name.
        let mut ch4 = Blake3Chain::new(b"MR14-TAMPER-TEST", 7, 3, &[0u8; 32]);
        let e4 = cv::v4::verify_end_registered(0xF4, &mut ch4, &reg_end, &SETTLED, &cs_bad, &end_singles, &end_lin, &[])
            .expect_err("0xF4 byte in verify_end_registered must be refused");
        println!(
            "SEAM_SV_MR14_OK honest_rv={} tamper_magic={:?} tamper_rv={:?} tamper_root={:?} tamper_stmt={:?}",
            reg_end.rv, e1.why, e2.why, e3.why, e4.why
        );
    }

    // Optional live R_R == X_R check against trunk c2p_gpu oracle-5 ModelSeed commit (rv).
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    if let (Some(zkll), Some(kp)) = (a.zkll.as_ref(), a.key_file.as_ref()) {
        use zkml_proto::c2p_gpu::{GpuCommitment, ModelSeed, Slot};
        use zkml_proto::skel::v4::{end::model_slot_data, registered::ModelKey, EndLayout};
        use zkml_reduction::fasr_next::c2p::params::Params as C2pParams;
        use zkml_reduction::fasr_next::c2p::pcs::{CommitCfg, Shape, END_LAYER, ORACLE_MODEL};
        let path_str = zkll.to_str().ok_or_else(|| bad_arg("--zkll: not UTF-8".into()))?;
        zkml_proto::fp8::set_grid(zkml_proto::fp8::Fp8Grid::Ocp448).map_err(|e| bad_arg(format!("fp8 grid: {e}")))?;
        let model = zkml_proto::toy_model::ToyModel::from_zkll(path_str);
        let fw = model.field_weights();
        let g = ScrubModel { model, fw };
        let key = ModelKey::load(kp).map_err(|e| bad_arg(format!("k_R: {e}")))?;
        let sd = key.oracle_seed(ORACLE_MODEL, reg.rv).map_err(|e| bad_arg(format!("k_R oracle_seed: {e}")))?;
        let ms = ModelSeed::from_model_key(sd.as_array()).map_err(|e| bad_arg(format!("ModelSeed: {e:?}")))?;
        let end_lay = EndLayout::pe_at(stmt, 1, 4096, reg.n_layers)
            .map_err(|e| bad_arg(format!("EndLayout::pe_at({stmt:#04x}, 1, 4096, {}): {e:?}", reg.n_layers)))?;
        let mut mslots = model_slot_data(&end_lay, &g.model.w_embed, &g.model.w_unemb, &g.fw)
            .map_err(|e| bad_arg(format!("model_slot_data: {e}")))?;
        let slots: Vec<Slot<'_>> = mslots.iter().map(|(o, c)| Slot { offset: *o, cells: c }).collect();
        let xr = GpuCommitment::commit_model_registered_slots(
            &ms,
            &slots,
            Shape { log_n: 31, log_m: 6 },
            CommitCfg { layer: END_LAYER, oracle: ORACLE_MODEL, salted: true, zk: true, zk_e: true },
            reg.rv,
            &C2pParams::SETTLED,
        )
        .map_err(|e| bad_arg(format!("commit_model_registered_slots: {e:?}")))?;
        let x_r = xr.root();
        let x_hex: String = x_r.iter().map(|b| format!("{b:02x}")).collect();
        for (_, v) in &mut mslots {
            zkml_reduction::wipe::scrub_vec(v);
        }
        drop(g);
        if x_r != reg.r_r {
            return Err(bad_arg(format!("R_R ({r_hex}) != X_R ({x_hex})")));
        }
        println!("XR_LIVE_MATCH_OK r_r==x_r={x_hex} rv={}", reg.rv);
    }

    Ok(())
}

/// Read-only ledger count print for `mr14_path` (`--ledger-count`). Never writes or mutates files.
fn print_ledger_count(a: &Args, mr14_path: &std::path::Path) -> Result<(), Refusal> {
    let raw = std::fs::read(mr14_path).map_err(|e| bad_arg(format!("read {}: {e}", mr14_path.display())))?;
    let parsed = parse_mr14_file(&raw).map_err(|name| Refusal {
        name,
        site: "zkml_register",
        detail: format!("{} ({} B)", mr14_path.display(), raw.len()),
    })?;
    let mr14 = parsed.mr14;
    let dom = u32::from_le_bytes([mr14[8], mr14[9], mr14[10], mr14[11]]);
    let rv = mr14[9];
    if &mr14[..8] != b"FASRMR14"
        || dom & 0xFFFF_00FF != 0xC200_0005
        || rv < 2
        || mr14[52] != 7
        || mr14[12..44] == [0u8; 32]
    {
        return Err(bad_arg("MR14 record malformed or not a registered mode-7 record".into()));
    }
    let mut r_r = [0u8; 32];
    r_r.copy_from_slice(&mr14[12..44]);
    let dirs = ModelDirs { hw_dir: a.hw_dir.clone(), ledger_dir: a.ledger_dir.clone() };
    let st = ledger_status(&dirs, &r_r)?;
    if let Some(file_reg14) = parsed.reg14 {
        let disk_reg14 = std::fs::read(dirs.reg14_path(&r_r)).map_err(|e| bad_arg(format!("read REG14: {e}")))?;
        if disk_reg14.as_slice() != file_reg14.as_slice() {
            return Err(Refusal {
                name: "root mismatch: MR14 rv differs from REG14",
                site: "zkml_register",
                detail: "REG14 in .mr14 file differs from .reg14 on disk".into(),
            });
        }
    } else if st.rv != rv {
        return Err(Refusal {
            name: "root mismatch: MR14 rv differs from REG14",
            site: "zkml_register",
            detail: format!("MR14 rv {rv} != REG14 rv {}", st.rv),
        });
    }
    let openings = st.ledger_len.saturating_sub(U_REG);
    let limit = u64::from(st.n_max) + U_REG;
    let r_hex: String = r_r.iter().map(|b| format!("{b:02x}")).collect();
    println!(
        "LEDGER_COUNT ledger_len={} hw={} openings={} n_max={} limit={} rv={} r_r={}",
        st.ledger_len, st.hw, openings, st.n_max, limit, st.rv, r_hex
    );
    Ok(())
}

fn main() {

    zkml_proto::no_core::enforce_for_tool(false);
    if std::env::args().nth(1).as_deref() == Some("--nocore-check") {
        std::process::exit(0);
    }
    let result = (|| -> Result<(), Refusal> {
        let a = parse_args()?;
        let stmt = stmt_from_env();
        if !is_v6zk(stmt) {
            return Err(Refusal {
                name: NAME_R_W2,
                site: "zkml_register",
                detail: format!("statement byte {stmt:#04x}: version-6 registration requires 0xF6 or 0xF7"),
            });
        }
        if let Some(ref mp) = a.ledger_count {
            return print_ledger_count(&a, mp);
        }
        if let Some(ref vp) = a.verify_reg {
            return verify_reg_file(&a, stmt, vp);
        }
        let mut guard = OutGuard { path: a.out.clone(), armed: false };
        let layout = match a.layout.as_str() {
            "toy-small" => Layout::toy_small(),
            "toy-full" => Layout::toy_fulltable(),
            "llama32-1b" => return real_layout(&a, stmt, &mut guard),
            o => return Err(bad_arg(format!("--layout {o}"))),
        };
        let r = if a.toy_field { run::<Toy>(&a, stmt, &layout, &mut guard) } else { run::<Gl>(&a, stmt, &layout, &mut guard) };
        r
    })();
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
