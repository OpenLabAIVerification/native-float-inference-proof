#![cfg(all(feature = "cuda_kernels", feature = "field_k3", any(test, feature = "skel")))]

use ark_ff::{Field, One, Zero};
#[cfg(test)]
use sha2::{Digest, Sha256};
use std::ffi::c_void;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;
use zkml_reduction::fasr_next::field::{canon, ChallengeField, B};
#[cfg(test)]
use zkml_reduction::fasr_next::field::P;
use zkml_reduction::fasr_next::fs::{absorb_ext, FsChain, Tag};
use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use zkml_reduction::goldilocks::Goldilocks3 as Gl3;

use crate::gpu1to1::a1b_ffi;
use crate::gpu1to1::ak3::{Class, DevBuf, DevErr, Eng, Sc, E3, ONE};
use crate::gpu1to1::ak3_ffi;
use crate::gpu1to1::ak3_layer::Poly;
use crate::gpu1to1::ak3_mem;
use crate::gpu1to1::ak3_msc::{MaskedLoop, PubBuf, SecSlice, TailProg, TailTables};
use crate::gpu1to1::k2_ffi;

pub const TAG_T39B_RLD_DOMAIN: Tag = Tag::new(b"t39b/rld/domain");
pub const TAG_T39B_SINKG_DOMAIN: Tag = Tag::new(b"t39b/sinkg/domain");
pub const TAG_T39B_SINKG_MU_T: Tag = Tag::new(b"t39b/sinkg/mu_t");
pub const TAG_T39B_SINKG_EPS: Tag = Tag::new(b"t39b/sinkg/eps");
pub const TAG_T39B_SINKG_ROUND: Tag = Tag::new(b"t39b/sinkg/round");
pub const TAG_T39B_SINKG_CH: Tag = Tag::new(b"t39b/sinkg/ch");
pub const TAG_T39B_SINKG_HAT: Tag = Tag::new(b"t39b/sinkg/hat");

const ZERO_E3: E3 = [0, 0, 0];
const ONE_E3: E3 = [1, 0, 0];
const PARTIAL_ELEMS: usize = 1024 * 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RldKind {
    Rld18 = 1,
    Rld23 = 2,
    Gate = 3,
    B1 = 4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RldBatchProof {
    pub kind: RldKind,
    pub mu_t: Gl3,
    pub rounds: Vec<Vec<Gl3>>,
    pub hats: Vec<Gl3>,
    pub receiver_terms: Vec<Gl3>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkGMaskedIpProof {
    pub mu_t: Gl3,
    pub rounds: [[Gl3; 3]; 16],
    pub y_g_hat: Gl3,
}

#[cfg(test)]
static MASK_SCRUB_ARMED: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static MASK_SCRUB_SKIP: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static MASK_SCRUB_DROPS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static MASK_SCRUB_NONZERO: AtomicUsize = AtomicUsize::new(0);

/// Secret host masks. Drop uses volatile stores, including unwind paths.
pub struct FullMasks {
    degs: Vec<usize>,
    effs: Vec<Gl3>,
    atom_masks: Vec<Gl3>,
    offset: Option<Gl3>,
}

impl Clone for FullMasks {
    fn clone(&self) -> Self {
        Self {
            degs: self.degs.clone(),
            effs: self.effs.clone(),
            atom_masks: self.atom_masks.clone(),
            offset: self.offset,
        }
    }
}

impl FullMasks {
    pub fn from_parts(
        degs: Vec<usize>,
        effs: Vec<Gl3>,
        atom_masks: Vec<Gl3>,
        offset: Option<Gl3>,
    ) -> Result<Self, String> {
        let out = Self { degs, effs, atom_masks, offset };
        let need: usize = out.degs.iter().map(|d| d + 1).sum();
        if out.degs.is_empty() || out.degs.iter().any(|&d| !(2..=7).contains(&d)) {
            return Err("t39b masks: degree outside 2..=7".into());
        }
        if out.effs.len() != need {
            return Err(format!("t39b masks: {} effs, expected {need}", out.effs.len()));
        }
        Ok(out)
    }

    #[cfg(test)]
    pub fn sample(degs: &[usize], natoms: usize, seed: &[u8], with_offset: bool) -> Self {
        let mut ctr = 0u64;
        let mut draw = || {
            let mut h = Sha256::new();
            h.update(b"fasr/t39b/w3/masks/v1");
            h.update(seed);
            h.update(&ctr.to_le_bytes());
            ctr = ctr.wrapping_add(1);
            let w: [u8; 32] = h.finalize().into();
            let c = [
                B::from(u64::from_le_bytes(w[0..8].try_into().unwrap()) % P),
                B::from(u64::from_le_bytes(w[8..16].try_into().unwrap()) % P),
                B::from(u64::from_le_bytes(w[16..24].try_into().unwrap()) % P),
            ];
            let mut v = Gl3::from_coords(&c).expect("three coordinates");
            if v.is_zero() {
                v = Gl3::one();
            }
            v
        };
        let neff: usize = degs.iter().map(|d| d + 1).sum();
        let effs = (0..neff).map(|_| draw()).collect();
        let atom_masks = (0..natoms).map(|_| draw()).collect();
        let offset = with_offset.then(&mut draw);
        Self { degs: degs.to_vec(), effs, atom_masks, offset }
    }

    pub fn degs(&self) -> &[usize] {
        &self.degs
    }

    pub fn effs(&self) -> &[Gl3] {
        &self.effs
    }

    pub fn atom_masks(&self) -> &[Gl3] {
        &self.atom_masks
    }

    pub fn offset(&self) -> Option<Gl3> {
        self.offset
    }
}

impl Drop for FullMasks {
    fn drop(&mut self) {
        #[cfg(test)]
        let skipped = MASK_SCRUB_SKIP.load(Ordering::Acquire);
        #[cfg(not(test))]
        let skipped = false;
        if !skipped {
            zkml_reduction::wipe::scrub_vec(&mut self.effs);
            zkml_reduction::wipe::scrub_vec(&mut self.atom_masks);
            if let Some(v) = self.offset.as_mut() {
                unsafe { std::ptr::write_volatile(v, Gl3::zero()) };
            }
        }
        #[cfg(test)]
        if MASK_SCRUB_ARMED.load(Ordering::Acquire) {
            MASK_SCRUB_DROPS.fetch_add(1, Ordering::Relaxed);
            let nz = self.effs.iter().any(|v| !v.is_zero())
                || self.atom_masks.iter().any(|v| !v.is_zero())
                || self.offset.is_some_and(|v| !v.is_zero());
            if nz {
                MASK_SCRUB_NONZERO.fetch_add(1, Ordering::Relaxed);
            }
        }
        if skipped {
            zkml_reduction::wipe::scrub_vec(&mut self.effs);
            zkml_reduction::wipe::scrub_vec(&mut self.atom_masks);
            if let Some(v) = self.offset.as_mut() {
                unsafe { std::ptr::write_volatile(v, Gl3::zero()) };
            }
        }
    }
}

struct SecretWords(Vec<u64>);

impl SecretWords {
    fn from_gl3(v: &[Gl3]) -> Self {
        Self(v.iter().flat_map(|x| gl3_words(*x)).collect())
    }
}

impl Drop for SecretWords {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.0);
    }
}

pub(crate) fn gl3_words(v: Gl3) -> E3 {
    let c = v.coords();
    [canon(c[0]), canon(c[1]), canon(c[2])]
}

pub(crate) fn words_gl3(w: &[u64]) -> Result<Gl3, String> {
    let [w0, w1, w2, ..] = w else {
        return Err(format!("words_gl3: need 3 coordinate words, got {}", w.len()));
    };
    Gl3::from_coords(&[B::from(*w0), B::from(*w1), B::from(*w2)])
        .ok_or_else(|| "words_gl3: three coordinates".to_string())
}

fn rc_ok(rc: i32, at: &'static str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{at}: CUDA rc {rc}"))
    }
}

pub(crate) fn zero_sec(v: &mut SecSlice, words: usize, eng: &Eng) -> Result<(), String> {
    if words > v.len() {
        return Err("t39b zero: short SecSlice".into());
    }
    rc_ok(
        unsafe {
            k2_ffi::zkml_1to1_k2_memset_async(
                v.as_mut_ptr() as *mut c_void,
                0,
                words * 8,
                eng.stream().raw(),
            )
        },
        "t39b memset",
    )
}

pub(crate) fn round_sc_into(
    eng: &Eng,
    sc: &Sc,
    prog_dev: &DevBuf<u64>,
    prog_host: &[u64],
    nmono: usize,
    degree: usize,
    partials: &mut SecSlice,
    out: &mut SecSlice,
) -> Result<(), String> {
    if sc.len < 2
        || degree > 4
        || prog_dev.len() < 5 * nmono
        || prog_host.len() < 5 * nmono
        || out.len() < 3 * (degree + 1)
        || partials.len() < 3 * 1024 * (degree + 1)
    {
        return Err("t39b sc round: bad shape".into());
    }
    rc_ok(
        unsafe {
            ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                sc.base(),
                sc.len as u64,
                sc.ntab as u32,
                prog_dev.ptr(),
                prog_host.as_ptr(),
                nmono as u32,
                degree as u32,
                partials.as_mut_ptr(),
                out.as_mut_ptr(),
                eng.stream().raw(),
            )
        },
        "t39b sc_round_plan",
    )
}

pub(crate) fn fold_ptr(
    eng: &Eng,
    src: *const u64,
    len: usize,
    ntab: usize,
    r: Gl3,
    dst: *mut u64,
) -> Result<(), String> {
    rc_ok(
        unsafe {
            ak3_ffi::zkml_1to1_ak3_fold(
                src,
                len as u64,
                ntab as u32,
                gl3_words(r).as_ptr(),
                dst,
                eng.stream().raw(),
            )
        },
        "t39b fold",
    )
}

pub(crate) fn tt_load_raw(
    tt: &mut TailTables,
    slot: usize,
    src: *const u64,
    eng: &Eng,
) -> Result<(), String> {
    if slot >= tt.ntab() || src.is_null() {
        return Err("t39b tail load: bad slot".into());
    }
    let dst = tt.slot_ptr(slot) as *mut u64;
    rc_ok(
        unsafe {
            a1b_ffi::zkml_1to1_a1b_d2d(
                dst,
                src,
                3 * tt.len(),
                eng.stream().raw(),
            )
        },
        "t39b tail load",
    )
}

pub(crate) fn tt_dst(tt: &mut TailTables, slot: usize) -> Result<*mut u64, String> {
    if slot >= tt.ntab() {
        Err("t39b tail dst: bad slot".into())
    } else {
        Ok(tt.slot_ptr(slot) as *mut u64)
    }
}

fn sec_scalar(v: Gl3, eng: &Eng) -> Result<SecSlice, String> {
    let mut w = gl3_words(v);
    let out = SecSlice::from_host(&w, eng.stream()).map_err(|e| format!("t39b scalar upload: {e:?}"));
    scrub_words(&mut w);
    out
}

pub(crate) fn scrub_words(words: &mut [u64]) {
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            words.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(words),
        )
    };
    zkml_reduction::wipe::scrub_bytes(bytes);
}

fn masks_to_loop(masks: &FullMasks, eng: &Eng) -> Result<MaskedLoop, String> {
    let w = SecretWords::from_gl3(&masks.effs);
    let sec = SecSlice::from_host(&w.0, eng.stream()).map_err(|e| format!("t39b eff upload: {e:?}"))?;
    MaskedLoop::new(&masks.degs, sec, eng.stream()).map_err(|e| format!("t39b masked loop: {e:?}"))
}

fn absorb_rld_domain<F: FsChain>(
    kind: RldKind,
    layer: u32,
    n_rounds: usize,
    ch: &mut F,
) {
    let mut dom = [0u8; 8];
    dom[0] = kind as u8;
    dom[1] = n_rounds as u8;
    dom[4..8].copy_from_slice(&layer.to_le_bytes());
    ch.absorb(TAG_T39B_RLD_DOMAIN, &dom);
}

fn public_round(w: &[E3]) -> Result<Vec<Gl3>, String> {
    w.iter().map(|x| words_gl3(x)).collect()
}

fn finish_secret(mut v: SecSlice) -> Result<(), String> {
    v.scrub_now().map_err(|e| format!("t39b scrub: {e:?}"))
}

pub(crate) fn check_engine(eng: &Eng, at: &'static str) -> Result<(), String> {
    let err = eng.err_word().map_err(|e| format!("{at} error word: {e:?}"))?;
    if err != 0 {
        return Err(format!("{at}: device error word 0x{err:08x}"));
    }
    eng.check_scrubs().map_err(|e| format!("{at} scrub check: {e:?}"))
}

// -------------------------------------------------------------------------------------------------
// RLD23 and GATE
// -------------------------------------------------------------------------------------------------

pub struct CastBatchSpec {
    pub kind: RldKind,
    pub layer: u32,
    pub z_lo: Vec<Gl3>,
    pub weights: Vec<[Gl3; 3]>,
}

pub struct CastBatchDev<'a> {
    pub casts: &'a [[&'a DevBuf<u64>; 3]],
}

pub struct GpuProofOut<P> {
    pub proof: P,
    pub point: Vec<Gl3>,
    pub secret_d2h_delta: usize,
    pub peak_live_delta: usize,
}

pub(crate) fn cast_poly(weights: &[[Gl3; 3]]) -> Poly<Gl3> {
    let mut m = Vec::with_capacity(3 * weights.len());
    for (i, w) in weights.iter().enumerate() {
        for k in 0..3 {
            m.push((vec![0, (1 + 3 * i + k) as u16], w[k]));
        }
    }
    Poly(m).merged()
}

fn cast_tail_prog(weights: &[[Gl3; 3]]) -> Result<TailProg, String> {
    let nat = 3 * weights.len();
    let mask0 = 1 + nat;
    let sx = mask0 + nat;
    let s1 = sx + 1;
    let ntab = s1 + 1;
    let mut m = Vec::with_capacity(2 * nat);
    for (i, w) in weights.iter().enumerate() {
        for k in 0..3 {
            let a = 1 + 3 * i + k;
            m.push((gl3_words(w[k]), vec![0, a as u16]));
            m.push((
                gl3_words(w[k]),
                vec![0, (mask0 + 3 * i + k) as u16, sx as u16, s1 as u16],
            ));
        }
    }
    TailProg::new(ntab, &m).map_err(|e| format!("t39b cast tail program: {e:?}"))
}

pub fn prove_cast_batch_masked_gpu<F: FsChain>(
    eng: &Eng,
    spec: &CastBatchSpec,
    cols: &CastBatchDev<'_>,
    masked_claim: Gl3,
    masks: &FullMasks,
    off_dev: Option<&SecSlice>,
    ch: &mut F,
) -> Result<GpuProofOut<RldBatchProof>, String> {
    let n = spec.z_lo.len();
    let nc = spec.weights.len();
    let nat = 3 * nc;
    if !matches!(spec.kind, RldKind::Rld23 | RldKind::Gate)
        || !matches!((spec.kind, n, nc), (RldKind::Rld23, 23, 5) | (RldKind::Gate, 25, 1))
        || cols.casts.len() != nc
        || masks.atom_masks.len() != nat
    {
        return Err("t39b cast batch: shape mismatch".into());
    }
    if off_dev.is_some_and(|v| v.len() != 3 || v.class() != Class::Secret) {
        return Err("t39b cast batch: device offset shape or class".into());
    }
    let mut expected_degs = vec![2usize; n];
    expected_degs[n - 1] = 4;
    if masks.degs != expected_degs {
        return Err("t39b cast batch: mask degree schedule mismatch".into());
    }
    for c in cols.casts {
        for col in c {
            if col.len() != (1usize << n) || col.class() != Class::Secret {
                return Err("t39b cast batch: column shape or class".into());
            }
        }
    }

    let d2h0 = ak3_mem::secret_d2h_count();
    let live0 = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());
    let mut peak = 0usize;
    let track = |p: &mut usize| {
        let now = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());
        *p = (*p).max(now.saturating_sub(live0));
    };

    absorb_rld_domain(spec.kind, spec.layer, n, ch);
    let mut mloop = masks_to_loop(masks, eng)?;
    let mu_t = words_gl3(&mloop.prep().map_err(|e| format!("t39b cast prep: {e:?}"))?)?;
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = Gl3::challenge(ch, MSC_EPS);
    if eps.is_zero() {
        return Err("t39b cast: zero batch challenge".into());
    }
    mloop.set_eps(gl3_words(eps)).map_err(|e| format!("t39b cast eps: {e:?}"))?;
    let off_owned = if off_dev.is_none() {
        masks.offset.map(|v| sec_scalar(v, eng)).transpose()?
    } else {
        None
    };
    let off = off_dev.or(off_owned.as_ref());

    let poly = cast_poly(&spec.weights);
    if poly.0.len() > 32 {
        return Err("t39b cast batch: k_sc_plan monomial cap".into());
    }
    let ph = poly.encode()?;
    let pd = eng.upload(&ph).map_err(|e| format!("t39b cast program: {e:?}"))?;
    let len = 1usize << n;
    let mut sc = Sc::new_uninit(eng, 1 + nat, len).map_err(|e| format!("t39b cast Sc: {e:?}"))?;
    eng.eq_into(&spec.z_lo.iter().copied().map(gl3_words).collect::<Vec<_>>(), sc.slot(0))
        .map_err(|e| format!("t39b cast eq: {e:?}"))?;
    for (i, c) in cols.casts.iter().enumerate() {
        for k in 0..3 {
            eng.lift_ptr_into(c[k].ptr(), len, sc.slot(1 + 3 * i + k))
                .map_err(|e| format!("t39b cast lift: {e:?}"))?;
        }
    }
    track(&mut peak);

    let mut partials =
        SecSlice::zeroed_on(3 * PARTIAL_ELEMS, eng.stream()).map_err(|e| format!("t39b partials: {e:?}"))?;
    let mut g = SecSlice::zeroed_on(15, eng.stream()).map_err(|e| format!("t39b g: {e:?}"))?;
    let mut rounds = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);

    for j in 0..n - 1 {
        round_sc_into(eng, &sc, &pd, &ph, poly.0.len(), 2, &mut partials, &mut g)?;
        let msg = public_round(
            &mloop.round(&mut g, 2, off).map_err(|e| format!("t39b cast asm {j}: {e:?}"))?,
        )?;
        absorb_ext(ch, SC_ROUND, &msg);
        let r = Gl3::challenge(ch, SC_CH);
        mloop.fold(gl3_words(r)).map_err(|e| format!("t39b cast mfold {j}: {e:?}"))?;
        sc.fold(eng, gl3_words(r)).map_err(|e| format!("t39b cast fold {j}: {e:?}"))?;
        rounds.push(msg);
        point.push(r);
    }

    let mask0 = 1 + nat;
    let sx = mask0 + nat;
    let s1 = sx + 1;
    let mut tt =
        TailTables::new(s1 + 1, 2, eng.stream()).map_err(|e| format!("t39b cast tail tables: {e:?}"))?;
    for slot in 0..1 + nat {
        tt_load_raw(&mut tt, slot, sc.slot(slot), eng)?;
    }
    drop(sc);
    let mut mask_dev = Vec::with_capacity(nat);
    for (i, &m) in masks.atom_masks.iter().enumerate() {
        let ms = sec_scalar(m, eng)?;
        tt.bcast_slot(mask0 + i, &ms).map_err(|e| format!("t39b cast mask bcast: {e:?}"))?;
        mask_dev.push(ms);
    }
    let xs = SecSlice::from_host(&[0, 0, 0, 1, 0, 0], eng.stream())
        .map_err(|e| format!("t39b cast x: {e:?}"))?;
    let x1 = SecSlice::from_host(&[1, 0, 0, 0, 0, 0], eng.stream())
        .map_err(|e| format!("t39b cast 1-x: {e:?}"))?;
    tt.load_slot_dev(sx, &xs).map_err(|e| format!("t39b cast x load: {e:?}"))?;
    tt.load_slot_dev(s1, &x1).map_err(|e| format!("t39b cast 1-x load: {e:?}"))?;
    let tp = cast_tail_prog(&spec.weights)?;
    tt.eval(&tp, 4, &mut g).map_err(|e| format!("t39b cast tail eval: {e:?}"))?;
    let msg = public_round(
        &mloop.round(&mut g, 4, off).map_err(|e| format!("t39b cast tail asm: {e:?}"))?,
    )?;
    absorb_ext(ch, SC_ROUND, &msg);
    let r = Gl3::challenge(ch, SC_CH);
    if r.is_zero() || r == Gl3::one() {
        return Err("t39b cast: zero tail raising coefficient".into());
    }
    mloop.fold(gl3_words(r)).map_err(|e| format!("t39b cast tail mfold: {e:?}"))?;
    tt.fold(gl3_words(r)).map_err(|e| format!("t39b cast tail fold: {e:?}"))?;
    rounds.push(msg);
    point.push(r);

    let mut pub_fin = PubBuf::zeroed_on(3, eng.stream()).map_err(|e| format!("t39b cast public final: {e:?}"))?;
    let mut hats = Vec::with_capacity(nat);
    for i in 0..nat {
        tt.atom_final(1 + i, &mask_dev[i], gl3_words(r), &mut pub_fin)
            .map_err(|e| format!("t39b cast atom final: {e:?}"))?;
        hats.push(words_gl3(
            &pub_fin.download(3).map_err(|e| format!("t39b cast final D2H: {e:?}"))?,
        )?);
    }
    absorb_ext(ch, SC_FINALS, &hats);
    track(&mut peak);

    mloop.finish().map_err(|e| format!("t39b cast loop finish: {e:?}"))?;
    tt.finish().map_err(|e| format!("t39b cast tail finish: {e:?}"))?;
    finish_secret(g)?;
    finish_secret(partials)?;
    if let Some(v) = off_owned {
        finish_secret(v)?;
    }
    for v in mask_dev {
        finish_secret(v)?;
    }
    finish_secret(xs)?;
    finish_secret(x1)?;
    eng.flush_scrubs();
    check_engine(eng, "t39b cast")?;

    let d2h = ak3_mem::secret_d2h_count().saturating_sub(d2h0);
    let _ = masked_claim;
    Ok(GpuProofOut {
        proof: RldBatchProof {
            kind: spec.kind,
            mu_t,
            rounds,
            hats,
            receiver_terms: Vec::new(),
        },
        point,
        secret_d2h_delta: d2h as usize,
        peak_live_delta: peak,
    })
}

// -------------------------------------------------------------------------------------------------
// RLD18
// -------------------------------------------------------------------------------------------------

pub mod rld18 {
    use super::*;

    pub const N_VARS: usize = 18;
    pub const LEN: usize = 1usize << N_VARS;
    pub const N_CASTS: usize = 48;
    pub const N_REQS: usize = 32;
    pub const N_ATOMS: usize = 3 * N_CASTS + 6 * N_REQS;
    pub const CASTS_PER_CHUNK: usize = 8;
    pub const REQS_PER_CHUNK: usize = 2;
    pub const N_CAST_CHUNKS: usize = N_CASTS / CASTS_PER_CHUNK;
    pub const N_REQ_CHUNKS: usize = N_REQS / REQS_PER_CHUNK;
    pub const N_CHUNKS: usize = N_CAST_CHUNKS + N_REQ_CHUNKS;
    pub const RES_SWITCH_ROUND: usize = 4;
    pub const BULK_ROUNDS: usize = 16;
    pub const TAIL_DEG: usize = 5;
    pub const RT_SHIFT: u32 = 24;

    pub struct Rld18Spec {
        pub layer: u32,
        pub z_lo: [Gl3; N_VARS],
        pub cast_wts: Vec<[Gl3; 3]>,
        /// High-limb weights `[wt_3, wt_5]`, already scaled by `2^-RT`.
        pub req_wts: Vec<[Gl3; 2]>,
    }

    pub struct Rld18DevCols<'a> {
        pub cast_cols: &'a [[&'a DevBuf<u64>; 3]],
        /// `[sg, mlo, mhi, z, u, c]`, with `D = 2u+c+1`, `Dh = u+c`.
        pub req_cols: &'a [[&'a DevBuf<u64>; 6]],
    }

    pub fn degree_schedule() -> Vec<usize> {
        let mut d = vec![3usize; N_VARS];
        d[16] = TAIL_DEG;
        d[17] = TAIL_DEG;
        d
    }

    #[cfg(test)]
    pub fn sample_masks(seed: &[u8], with_offset: bool) -> FullMasks {
        FullMasks::sample(&degree_schedule(), N_ATOMS, seed, with_offset)
    }

    fn cast_bulk_poly(w: &[[Gl3; 3]]) -> Poly<Gl3> {
        let mut m = Vec::with_capacity(3 * w.len());
        for (i, a) in w.iter().enumerate() {
            for k in 0..3 {
                m.push((vec![0, (1 + 3 * i + k) as u16], a[k]));
            }
        }
        Poly(m).merged()
    }

    pub(crate) fn req_base_monos(w: &[[Gl3; 2]]) -> Vec<(Vec<u16>, Gl3)> {
        let two = Gl3::from_base(B::from(2u64));
        let two_rt = Gl3::from_base(B::from(1u64 << RT_SHIFT));
        let mut m = Vec::with_capacity(10 * w.len());
        for (i, &[wt3, wt5]) in w.iter().enumerate() {
            let b = (1 + 6 * i) as u16;
            let (sg, mlo, mhi, z, u, c) = (b, b + 1, b + 2, b + 3, b + 4, b + 5);
            let delta = wt3 - wt5;
            m.push((vec![0, z], delta));
            m.push((vec![0, sg, z], -two * delta));
            m.push((vec![0, mlo, u], -two * delta));
            m.push((vec![0, mlo, c], -delta));
            m.push((vec![0, mlo], -delta));
            m.push((vec![0, mhi, u], -(two * two_rt * delta)));
            m.push((vec![0, mhi, c], -(two_rt * delta)));
            m.push((vec![0, mhi], -(two_rt * delta)));
            m.push((vec![0, u], wt3 + wt5));
            m.push((vec![0, c], wt5));
        }
        m
    }

    fn req_bulk_poly(w: &[[Gl3; 2]]) -> Poly<Gl3> {
        Poly(req_base_monos(w)).merged()
    }

    fn cast_tail_progs(w: &[[Gl3; 3]]) -> Result<(TailProg, TailProg), String> {
        let nat = 3 * w.len();
        let mask0 = 1 + nat;
        let sx0 = mask0 + nat;
        let s1x0 = sx0 + 1;
        let ntab = s1x0 + 1;
        let mut p16 = Vec::with_capacity(nat);
        let mut p17 = Vec::with_capacity(2 * nat);
        for (i, a) in w.iter().enumerate() {
            for k in 0..3 {
                let raw = 1 + 3 * i + k;
                let ms = mask0 + 3 * i + k;
                let cf = gl3_words(a[k]);
                p16.push((cf, vec![0, raw as u16]));
                p17.push((cf, vec![0, raw as u16]));
                p17.push((cf, vec![0, ms as u16, sx0 as u16, s1x0 as u16]));
            }
        }
        Ok((
            TailProg::new(ntab, &p16).map_err(|e| format!("rld18 cast tail16: {e:?}"))?,
            TailProg::new(ntab, &p17).map_err(|e| format!("rld18 cast tail17: {e:?}"))?,
        ))
    }

    fn req_tail_progs(w: &[[Gl3; 2]]) -> Result<(TailProg, TailProg), String> {
        let nat = 6 * w.len();
        let mask0 = 1 + nat;
        let hat_sg = mask0 + nat;
        let hat_u = hat_sg + w.len();
        let hat_c = hat_u + w.len();
        let sx0 = hat_c + w.len();
        let s1x0 = sx0 + 1;
        let sx1 = s1x0 + 1;
        let s1x1 = sx1 + 1;
        let ntab = s1x1 + 1;

        let mut p16 = Vec::new();
        let mut p17 = Vec::new();
        for (factors, coef) in req_base_monos(w) {
            let mut a16 = vec![(Vec::<u16>::new(), coef)];
            let mut a17 = vec![(Vec::<u16>::new(), coef)];
            for id in factors {
                if id == 0 {
                    for (m, _) in &mut a16 {
                        m.push(0);
                    }
                    for (m, _) in &mut a17 {
                        m.push(0);
                    }
                    continue;
                }
                let q = (id as usize - 1) / 6;
                let k = (id as usize - 1) % 6;
                let raw = id;
                let ms = (mask0 + 6 * q + k) as u16;
                if matches!(k, 0 | 4 | 5) {
                    let old = std::mem::take(&mut a16);
                    for (mut m, c0) in old {
                        let mut plain = m.clone();
                        plain.push(raw);
                        a16.push((plain, c0));
                        m.extend_from_slice(&[ms, sx0 as u16, s1x0 as u16]);
                        a16.push((m, c0));
                    }
                    let h = match k {
                        0 => hat_sg + q,
                        4 => hat_u + q,
                        5 => hat_c + q,
                        _ => return Err(format!("rld18 req tail: unexpected kind {k}")),
                    } as u16;
                    for (m, _) in &mut a17 {
                        m.push(h);
                    }
                } else {
                    for (m, _) in &mut a16 {
                        m.push(raw);
                    }
                    let old = std::mem::take(&mut a17);
                    for (mut m, c0) in old {
                        let mut plain = m.clone();
                        plain.push(raw);
                        a17.push((plain, c0));
                        m.extend_from_slice(&[ms, sx1 as u16, s1x1 as u16]);
                        a17.push((m, c0));
                    }
                }
            }
            p16.extend(a16.into_iter().map(|(m, c)| (gl3_words(c), m)));
            p17.extend(a17.into_iter().map(|(m, c)| (gl3_words(c), m)));
        }
        Ok((
            TailProg::new(ntab, &p16).map_err(|e| format!("rld18 req tail16: {e:?}"))?,
            TailProg::new(ntab, &p17).map_err(|e| format!("rld18 req tail17: {e:?}"))?,
        ))
    }

    fn chunk_ptrs(cols: &Rld18DevCols<'_>, ci: usize) -> Vec<*const u64> {
        if ci < N_CAST_CHUNKS {
            let lo = ci * CASTS_PER_CHUNK;
            let mut out = Vec::with_capacity(3 * CASTS_PER_CHUNK);
            for c in &cols.cast_cols[lo..lo + CASTS_PER_CHUNK] {
                out.extend(c.iter().map(|x| x.ptr()));
            }
            out
        } else {
            let lo = (ci - N_CAST_CHUNKS) * REQS_PER_CHUNK;
            let mut out = Vec::with_capacity(6 * REQS_PER_CHUNK);
            for r in &cols.req_cols[lo..lo + REQS_PER_CHUNK] {
                out.extend(r.iter().map(|x| x.ptr()));
            }
            out
        }
    }

    fn fold_base_col(
        eng: &Eng,
        col: *const u64,
        point: &[Gl3],
        dst: *mut u64,
        tmp_a: *mut u64,
        tmp_b: *mut u64,
    ) -> Result<(), String> {
        if point.is_empty() {
            return eng
                .lift_ptr_into(col, LEN, dst)
                .map_err(|e| format!("rld18 lift: {e:?}"));
        }
        eng.lift_ptr_into(col, LEN, tmp_a).map_err(|e| format!("rld18 lift: {e:?}"))?;
        let mut len = LEN;
        for (i, &r) in point.iter().enumerate() {
            let src = if i % 2 == 0 { tmp_a as *const u64 } else { tmp_b as *const u64 };
            let to = if i + 1 == point.len() {
                dst
            } else if i % 2 == 0 {
                tmp_b
            } else {
                tmp_a
            };
            fold_ptr(eng, src, len, 1, r, to)?;
            len >>= 1;
        }
        Ok(())
    }

    pub fn prove_rld18_masked_gpu<F: FsChain>(
        eng: &Eng,
        spec: &Rld18Spec,
        cols: &Rld18DevCols<'_>,
        masks: &FullMasks,
        off_dev: Option<&SecSlice>,
        ch: &mut F,
    ) -> Result<GpuProofOut<RldBatchProof>, String> {
        if spec.cast_wts.len() != N_CASTS
            || spec.req_wts.len() != N_REQS
            || cols.cast_cols.len() != N_CASTS
            || cols.req_cols.len() != N_REQS
            || masks.degs != degree_schedule()
            || masks.atom_masks.len() != N_ATOMS
        {
            return Err("rld18: shape mismatch".into());
        }
        if off_dev.is_some_and(|v| v.len() != 3 || v.class() != Class::Secret) {
            return Err("rld18: device offset shape or class".into());
        }
        for col in cols.cast_cols.iter().flat_map(|x| x.iter()).chain(cols.req_cols.iter().flat_map(|x| x.iter())) {
            if col.len() != LEN || col.class() != Class::Secret {
                return Err("rld18: column shape or class".into());
            }
        }

        let d2h0 = ak3_mem::secret_d2h_count();
        let live0 = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());
        let mut peak = 0usize;
        let track = |p: &mut usize| {
            let now = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());
            *p = (*p).max(now.saturating_sub(live0));
        };

        let mut programs = Vec::with_capacity(N_CHUNKS);
        for c in 0..N_CAST_CHUNKS {
            let p = cast_bulk_poly(&spec.cast_wts[c * CASTS_PER_CHUNK..(c + 1) * CASTS_PER_CHUNK]);
            let h = p.encode()?;
            let d = eng.upload(&h).map_err(|e| format!("rld18 cast program: {e:?}"))?;
            programs.push((h, d, p.0.len()));
        }
        for c in 0..N_REQ_CHUNKS {
            let p = req_bulk_poly(&spec.req_wts[c * REQS_PER_CHUNK..(c + 1) * REQS_PER_CHUNK]);
            if p.0.len() > 32 {
                return Err("rld18: req k_sc_plan monomial cap".into());
            }
            let h = p.encode()?;
            let d = eng.upload(&h).map_err(|e| format!("rld18 req program: {e:?}"))?;
            programs.push((h, d, p.0.len()));
        }

        absorb_rld_domain(RldKind::Rld18, spec.layer, N_VARS, ch);
        let mut mloop = masks_to_loop(masks, eng)?;
        let mu_t = words_gl3(&mloop.prep().map_err(|e| format!("rld18 prep: {e:?}"))?)?;
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);
        if eps.is_zero() {
            return Err("rld18: zero batch challenge".into());
        }
        mloop.set_eps(gl3_words(eps)).map_err(|e| format!("rld18 eps: {e:?}"))?;
        let off_owned = if off_dev.is_none() {
            masks.offset.map(|v| sec_scalar(v, eng)).transpose()?
        } else {
            None
        };
        let off = off_dev.or(off_owned.as_ref());

        let mut partials =
            SecSlice::zeroed_on(3 * PARTIAL_ELEMS, eng.stream()).map_err(|e| format!("rld18 partials: {e:?}"))?;
        let mut g_total =
            SecSlice::zeroed_on(3 * (TAIL_DEG + 1), eng.stream()).map_err(|e| format!("rld18 total: {e:?}"))?;
        let mut g_chunk =
            SecSlice::zeroed_on(3 * (TAIL_DEG + 1), eng.stream()).map_err(|e| format!("rld18 chunk: {e:?}"))?;
        let mut point = Vec::with_capacity(N_VARS);
        let mut rounds = Vec::with_capacity(N_VARS);
        let mut eq_scale = Gl3::one();

        let build_eq = |j: usize,
                        scale: Gl3,
                        dst: *mut u64,
                        tmp: *mut u64|
         -> Result<(), String> {
            let z: Vec<E3> = spec.z_lo[j..].iter().copied().map(gl3_words).collect();
            let len = 1usize << (N_VARS - j);
            eng.eq_into(&z, tmp).map_err(|e| format!("rld18 eq {j}: {e:?}"))?;
            eng.lincomb_into(&[(tmp as *const u64, gl3_words(scale))], len, dst)
                .map_err(|e| format!("rld18 eq scale {j}: {e:?}"))
        };

        for j in 0..RES_SWITCH_ROUND {
            let len = 1usize << (N_VARS - j);
            let mut sc = Sc::new_uninit(eng, 1 + 3 * CASTS_PER_CHUNK, len)
                .map_err(|e| format!("rld18 stream Sc {j}: {e:?}"))?;
            let mut eq_tmp = eng.uninit(3 * len).map_err(|e| format!("rld18 eq temp: {e:?}"))?;
            let mut fa = if j > 0 {
                Some(eng.uninit(3 * LEN).map_err(|e| format!("rld18 fold temp a: {e:?}"))?)
            } else {
                None
            };
            let mut fb = if j > 1 {
                Some(eng.uninit(3 * (LEN / 2)).map_err(|e| format!("rld18 fold temp b: {e:?}"))?)
            } else {
                None
            };
            build_eq(j, eq_scale, sc.slot(0), eq_tmp.ptr_mut())?;
            zero_sec(&mut g_total, 12, eng)?;
            for ci in 0..N_CHUNKS {
                let ptrs = chunk_ptrs(cols, ci);
                for (k, &p) in ptrs.iter().enumerate() {
                    fold_base_col(
                        eng,
                        p,
                        &point,
                        sc.slot(1 + k),
                        fa.as_mut().map_or(std::ptr::null_mut(), |x| x.ptr_mut()),
                        fb.as_mut().map_or(std::ptr::null_mut(), |x| x.ptr_mut()),
                    )?;
                }
                let (ph, pd, nm) = &programs[ci];
                round_sc_into(eng, &sc, pd, ph, *nm, 3, &mut partials, &mut g_chunk)?;
                eng.lincomb_into(
                    &[(g_total.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                    4,
                    g_total.as_mut_ptr(),
                )
                .map_err(|e| format!("rld18 stream sum {j}: {e:?}"))?;
            }
            let msg = public_round(
                &mloop.round(&mut g_total, 3, off).map_err(|e| format!("rld18 asm {j}: {e:?}"))?,
            )?;
            absorb_ext(ch, SC_ROUND, &msg);
            let r = Gl3::challenge(ch, SC_CH);
            mloop.fold(gl3_words(r)).map_err(|e| format!("rld18 mask fold {j}: {e:?}"))?;
            eq_scale *= (Gl3::one() - spec.z_lo[j]) * (Gl3::one() - r) + spec.z_lo[j] * r;
            point.push(r);
            rounds.push(msg);
            track(&mut peak);
            eng.flush_scrubs();
        }

        let len_res = 1usize << (N_VARS - RES_SWITCH_ROUND);
        let mut scs = Vec::with_capacity(N_CHUNKS);
        let mut eq_cur = eng.uninit(3 * len_res).map_err(|e| format!("rld18 eq resident: {e:?}"))?;
        let mut eq_tmp = eng.uninit(3 * len_res).map_err(|e| format!("rld18 eq resident tmp: {e:?}"))?;
        build_eq(RES_SWITCH_ROUND, eq_scale, eq_cur.ptr_mut(), eq_tmp.ptr_mut())?;
        drop(eq_tmp);
        let mut fa = eng.uninit(3 * LEN).map_err(|e| format!("rld18 resident temp a: {e:?}"))?;
        let mut fb = eng.uninit(3 * (LEN / 2)).map_err(|e| format!("rld18 resident temp b: {e:?}"))?;
        for ci in 0..N_CHUNKS {
            let ptrs = chunk_ptrs(cols, ci);
            let mut sc = Sc::new_uninit(eng, 1 + ptrs.len(), len_res)
                .map_err(|e| format!("rld18 resident Sc: {e:?}"))?;
            eng.lincomb_into(&[(eq_cur.ptr(), ONE)], len_res, sc.slot(0))
                .map_err(|e| format!("rld18 resident eq copy: {e:?}"))?;
            for (k, &p) in ptrs.iter().enumerate() {
                fold_base_col(eng, p, &point, sc.slot(1 + k), fa.ptr_mut(), fb.ptr_mut())?;
            }
            scs.push(sc);
        }
        drop(fa);
        drop(fb);
        drop(eq_cur);
        track(&mut peak);

        for j in RES_SWITCH_ROUND..BULK_ROUNDS {
            zero_sec(&mut g_total, 12, eng)?;
            for ci in 0..N_CHUNKS {
                let (ph, pd, nm) = &programs[ci];
                round_sc_into(eng, &scs[ci], pd, ph, *nm, 3, &mut partials, &mut g_chunk)?;
                eng.lincomb_into(
                    &[(g_total.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                    4,
                    g_total.as_mut_ptr(),
                )
                .map_err(|e| format!("rld18 resident sum {j}: {e:?}"))?;
            }
            let msg = public_round(
                &mloop.round(&mut g_total, 3, off).map_err(|e| format!("rld18 asm {j}: {e:?}"))?,
            )?;
            absorb_ext(ch, SC_ROUND, &msg);
            let r = Gl3::challenge(ch, SC_CH);
            mloop.fold(gl3_words(r)).map_err(|e| format!("rld18 mask fold {j}: {e:?}"))?;
            for sc in &mut scs {
                sc.fold(eng, gl3_words(r)).map_err(|e| format!("rld18 resident fold {j}: {e:?}"))?;
            }
            point.push(r);
            rounds.push(msg);
            track(&mut peak);
        }
        if scs.iter().any(|s| s.len != 4) {
            return Err("rld18: resident tail length is not 4".into());
        }

        let sx0 = SecSlice::from_host(&[0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0], eng.stream())
            .map_err(|e| format!("rld18 x0: {e:?}"))?;
        let s1x0 = SecSlice::from_host(&[1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], eng.stream())
            .map_err(|e| format!("rld18 1-x0: {e:?}"))?;
        let sx1 = SecSlice::from_host(&[0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0], eng.stream())
            .map_err(|e| format!("rld18 x1: {e:?}"))?;
        let s1x1 = SecSlice::from_host(&[1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], eng.stream())
            .map_err(|e| format!("rld18 1-x1: {e:?}"))?;
        let sx17 = SecSlice::from_host(&[0, 0, 0, 1, 0, 0], eng.stream())
            .map_err(|e| format!("rld18 round-17 x: {e:?}"))?;
        let s1x17 = SecSlice::from_host(&[1, 0, 0, 0, 0, 0], eng.stream())
            .map_err(|e| format!("rld18 round-17 1-x: {e:?}"))?;

        let mut cast_tt = Vec::with_capacity(N_CAST_CHUNKS);
        let mut cast_m = Vec::with_capacity(N_CAST_CHUNKS);
        let mut cast_tp = Vec::with_capacity(N_CAST_CHUNKS);
        for ci in 0..N_CAST_CHUNKS {
            let nat = 3 * CASTS_PER_CHUNK;
            let mask0 = 1 + nat;
            let mut tt =
                TailTables::new(mask0 + nat + 2, 4, eng.stream()).map_err(|e| format!("rld18 cast tail: {e:?}"))?;
            for k in 0..1 + nat {
                tt_load_raw(&mut tt, k, scs[ci].slot(k), eng)?;
            }
            let mut md = Vec::with_capacity(nat);
            for i in 0..nat {
                let gi = ci * nat + i;
                let ms = sec_scalar(masks.atom_masks[gi], eng)?;
                tt.bcast_slot(mask0 + i, &ms).map_err(|e| format!("rld18 cast bcast: {e:?}"))?;
                md.push(ms);
            }
            cast_tp.push(cast_tail_progs(
                &spec.cast_wts[ci * CASTS_PER_CHUNK..(ci + 1) * CASTS_PER_CHUNK],
            )?);
            cast_tt.push(tt);
            cast_m.push(md);
        }

        let mut req_tt = Vec::with_capacity(N_REQ_CHUNKS);
        let mut req_m = Vec::with_capacity(N_REQ_CHUNKS);
        let mut req_tp = Vec::with_capacity(N_REQ_CHUNKS);
        for ci in 0..N_REQ_CHUNKS {
            let nat = 6 * REQS_PER_CHUNK;
            let mask0 = 1 + nat;
            let hat_sg = mask0 + nat;
            let hat_u = hat_sg + REQS_PER_CHUNK;
            let hat_c = hat_u + REQS_PER_CHUNK;
            let sx0s = hat_c + REQS_PER_CHUNK;
            let mut tt =
                TailTables::new(sx0s + 4, 4, eng.stream()).map_err(|e| format!("rld18 req tail: {e:?}"))?;
            for k in 0..1 + nat {
                tt_load_raw(&mut tt, k, scs[N_CAST_CHUNKS + ci].slot(k), eng)?;
            }
            let mut md = Vec::with_capacity(nat);
            for i in 0..nat {
                let gi = 3 * N_CASTS + ci * nat + i;
                let ms = sec_scalar(masks.atom_masks[gi], eng)?;
                tt.bcast_slot(mask0 + i, &ms).map_err(|e| format!("rld18 req bcast: {e:?}"))?;
                md.push(ms);
            }
            tt.load_slot_dev(sx0s, &sx0).map_err(|e| format!("rld18 req x0: {e:?}"))?;
            tt.load_slot_dev(sx0s + 1, &s1x0).map_err(|e| format!("rld18 req 1-x0: {e:?}"))?;
            tt.load_slot_dev(sx0s + 2, &sx1).map_err(|e| format!("rld18 req x1: {e:?}"))?;
            tt.load_slot_dev(sx0s + 3, &s1x1).map_err(|e| format!("rld18 req 1-x1: {e:?}"))?;
            req_tp.push(req_tail_progs(
                &spec.req_wts[ci * REQS_PER_CHUNK..(ci + 1) * REQS_PER_CHUNK],
            )?);
            req_tt.push(tt);
            req_m.push(md);
        }
        drop(scs);
        track(&mut peak);

        zero_sec(&mut g_total, 3 * (TAIL_DEG + 1), eng)?;
        for ci in 0..N_CAST_CHUNKS {
            cast_tt[ci]
                .eval(&cast_tp[ci].0, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("rld18 cast tail16: {e:?}"))?;
            eng.lincomb_into(
                &[(g_total.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                TAIL_DEG + 1,
                g_total.as_mut_ptr(),
            )
            .map_err(|e| format!("rld18 cast tail16 sum: {e:?}"))?;
        }
        for ci in 0..N_REQ_CHUNKS {
            req_tt[ci]
                .eval(&req_tp[ci].0, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("rld18 req tail16: {e:?}"))?;
            eng.lincomb_into(
                &[(g_total.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                TAIL_DEG + 1,
                g_total.as_mut_ptr(),
            )
            .map_err(|e| format!("rld18 req tail16 sum: {e:?}"))?;
        }
        let msg16 = public_round(
            &mloop
                .round(&mut g_total, TAIL_DEG, off)
                .map_err(|e| format!("rld18 asm 16: {e:?}"))?,
        )?;
        absorb_ext(ch, SC_ROUND, &msg16);
        let r16 = Gl3::challenge(ch, SC_CH);
        if r16.is_zero() || r16 == Gl3::one() {
            return Err("rld18: zero round-16 raising coefficient".into());
        }
        let r16w = gl3_words(r16);
        let kap16 = gl3_words(r16 * (Gl3::one() - r16));
        mloop.fold(r16w).map_err(|e| format!("rld18 mask fold16: {e:?}"))?;
        point.push(r16);
        rounds.push(msg16);

        for ci in 0..N_CAST_CHUNKS {
            cast_tt[ci].fold(r16w).map_err(|e| format!("rld18 cast fold16: {e:?}"))?;
            let nat = 3 * CASTS_PER_CHUNK;
            let mask0 = 1 + nat;
            cast_tt[ci]
                .load_slot_dev(mask0 + nat, &sx17)
                .map_err(|e| format!("rld18 cast x1 load: {e:?}"))?;
            cast_tt[ci]
                .load_slot_dev(mask0 + nat + 1, &s1x17)
                .map_err(|e| format!("rld18 cast 1-x1 load: {e:?}"))?;
        }
        for ci in 0..N_REQ_CHUNKS {
            req_tt[ci].fold(r16w).map_err(|e| format!("rld18 req fold16: {e:?}"))?;
            let nat = 6 * REQS_PER_CHUNK;
            let mask0 = 1 + nat;
            let hat_sg = mask0 + nat;
            let hat_u = hat_sg + REQS_PER_CHUNK;
            let hat_c = hat_u + REQS_PER_CHUNK;
            for i in 0..REQS_PER_CHUNK {
                for (k, dst) in [(0usize, hat_sg + i), (4, hat_u + i), (5, hat_c + i)] {
                    eng.lincomb_into(
                        &[
                            (req_tt[ci].slot_ptr(1 + 6 * i + k), ONE),
                            (req_tt[ci].slot_ptr(mask0 + 6 * i + k), kap16),
                        ],
                        2,
                        tt_dst(&mut req_tt[ci], dst)?,
                    )
                    .map_err(|e| format!("rld18 req hat16: {e:?}"))?;
                }
            }
        }

        zero_sec(&mut g_total, 3 * (TAIL_DEG + 1), eng)?;
        for ci in 0..N_CAST_CHUNKS {
            cast_tt[ci]
                .eval(&cast_tp[ci].1, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("rld18 cast tail17: {e:?}"))?;
            eng.lincomb_into(
                &[(g_total.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                TAIL_DEG + 1,
                g_total.as_mut_ptr(),
            )
            .map_err(|e| format!("rld18 cast tail17 sum: {e:?}"))?;
        }
        for ci in 0..N_REQ_CHUNKS {
            req_tt[ci]
                .eval(&req_tp[ci].1, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("rld18 req tail17: {e:?}"))?;
            eng.lincomb_into(
                &[(g_total.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                TAIL_DEG + 1,
                g_total.as_mut_ptr(),
            )
            .map_err(|e| format!("rld18 req tail17 sum: {e:?}"))?;
        }
        let msg17 = public_round(
            &mloop
                .round(&mut g_total, TAIL_DEG, off)
                .map_err(|e| format!("rld18 asm 17: {e:?}"))?,
        )?;
        absorb_ext(ch, SC_ROUND, &msg17);
        let r17 = Gl3::challenge(ch, SC_CH);
        if r17.is_zero() || r17 == Gl3::one() {
            return Err("rld18: zero round-17 raising coefficient".into());
        }
        let r17w = gl3_words(r17);
        mloop.fold(r17w).map_err(|e| format!("rld18 mask fold17: {e:?}"))?;
        point.push(r17);
        rounds.push(msg17);

        let mut pub_fin = PubBuf::zeroed_on(3, eng.stream()).map_err(|e| format!("rld18 final: {e:?}"))?;
        let mut hats = Vec::with_capacity(N_ATOMS);
        for ci in 0..N_CAST_CHUNKS {
            cast_tt[ci].fold(r17w).map_err(|e| format!("rld18 cast fold17: {e:?}"))?;
            for i in 0..3 * CASTS_PER_CHUNK {
                cast_tt[ci]
                    .atom_final(1 + i, &cast_m[ci][i], r17w, &mut pub_fin)
                    .map_err(|e| format!("rld18 cast final: {e:?}"))?;
                hats.push(words_gl3(
                    &pub_fin.download(3).map_err(|e| format!("rld18 cast final D2H: {e:?}"))?,
                )?);
            }
        }
        for ci in 0..N_REQ_CHUNKS {
            req_tt[ci].fold(r17w).map_err(|e| format!("rld18 req fold17: {e:?}"))?;
            for i in 0..6 * REQS_PER_CHUNK {
                let k = i % 6;
                let rr = if matches!(k, 0 | 4 | 5) { r16w } else { r17w };
                req_tt[ci]
                    .atom_final(1 + i, &req_m[ci][i], rr, &mut pub_fin)
                    .map_err(|e| format!("rld18 req final: {e:?}"))?;
                hats.push(words_gl3(
                    &pub_fin.download(3).map_err(|e| format!("rld18 req final D2H: {e:?}"))?,
                )?);
            }
        }
        absorb_ext(ch, SC_FINALS, &hats);
        track(&mut peak);

        mloop.finish().map_err(|e| format!("rld18 loop finish: {e:?}"))?;
        for tt in cast_tt {
            tt.finish().map_err(|e| format!("rld18 cast tail finish: {e:?}"))?;
        }
        for tt in req_tt {
            tt.finish().map_err(|e| format!("rld18 req tail finish: {e:?}"))?;
        }
        for v in cast_m.into_iter().flatten().chain(req_m.into_iter().flatten()) {
            finish_secret(v)?;
        }
        for v in [sx0, s1x0, sx1, s1x1, sx17, s1x17] {
            finish_secret(v)?;
        }
        finish_secret(g_chunk)?;
        finish_secret(g_total)?;
        finish_secret(partials)?;
        if let Some(v) = off_owned {
            finish_secret(v)?;
        }
        eng.flush_scrubs();
        check_engine(eng, "rld18")?;

        Ok(GpuProofOut {
            proof: RldBatchProof {
                kind: RldKind::Rld18,
                mu_t,
                rounds,
                hats,
                receiver_terms: Vec::new(),
            },
            point,
            secret_d2h_delta: ak3_mem::secret_d2h_count().saturating_sub(d2h0) as usize,
            peak_live_delta: peak,
        })
    }
}

// -------------------------------------------------------------------------------------------------
// N3-SINKG-IP-F6
// -------------------------------------------------------------------------------------------------

pub const SINK_G_ROUNDS: usize = 16;
pub const SINK_G_LEN: usize = 1 << SINK_G_ROUNDS;

pub struct SinkGSpec {
    pub layer: u32,
    pub lambda1: Gl3,
    pub lambda2: Gl3,
    pub a_g: Gl3,
    pub kappa_g: Gl3,
}

/// Statement inputs for Mode T v2 (`0xF7`, `CC-39a`) `SinkG` masked inner-product reduction.
pub struct SinkGSpecV2 {
    pub layer: u32,
    pub y_rho_base_offset: u64,
    pub lambdas: [Gl3; 5],
    pub a_g: Gl3,
    pub kappa_g: Gl3,
}

pub struct SinkGDev<'a> {
    pub y_rho: [&'a DevBuf<u64>; 3],
}

pub fn sink_g_degree_schedule() -> [usize; SINK_G_ROUNDS] {
    [2; SINK_G_ROUNDS]
}

/// The returned masks use `atom_masks[0] = m_y` and `offset = m_G`.
#[cfg(test)]
pub fn sample_sink_g_masks(seed: &[u8]) -> FullMasks {
    FullMasks::sample(&sink_g_degree_schedule(), 1, seed, true)
}

#[derive(Clone, Debug)]
pub struct SinkGProdTable {
    pub sq0: Vec<u64>,
    pub sq1: Vec<u64>,
    pub big: Vec<u8>,
}

pub fn sink_g_prod_table() -> Result<&'static SinkGProdTable, String> {
    use zkml_reduction::fasr_next::cast_table;
    use zkml_verifier::fasr_next::{
        CastQuantizer, GRID_PIERRE_BF16, TIE_AWAY, TYPE_BF16, ZERO_Z1,
    };

    static TABLE: OnceLock<Result<SinkGProdTable, String>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let q = CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f: 21,
            saturable: 0,
        };
        let ct = cast_table::derive(&q).ok_or_else(|| "SinkG: production BF16 f=21 table".to_string())?;
        let lim = 1i128 << 33;
        let mask = (1u128 << 23) - 1;
        let mut table = SinkGProdTable {
            sq0: Vec::with_capacity(SINK_G_LEN),
            sq1: Vec::with_capacity(SINK_G_LEN),
            big: Vec::with_capacity(SINK_G_LEN),
        };
        for row in &ct.rows {
            if row.is_empty() {
                table.sq0.push(0);
                table.sq1.push(0);
                table.big.push(1);
                continue;
            }
            let x = row.val as i128;
            if x.abs() < lim {
                let sq = (x * x) as u128;
                table.sq0.push((sq & mask) as u64);
                table.sq1.push((sq >> 23) as u64);
                table.big.push(0);
            } else {
                table.sq0.push(0);
                table.sq1.push(0);
                table.big.push(1);
            }
        }
        Ok(table)
    })
    .as_ref()
    .map_err(|e| e.clone())
}

pub fn sink_g_prod_g_table(lambda1: Gl3, lambda2: Gl3) -> Result<Vec<Gl3>, String> {
    let t = sink_g_prod_table()?;
    Ok((0..SINK_G_LEN)
        .map(|i| {
            Gl3::from_base(B::from(t.sq0[i]))
                + lambda1 * Gl3::from_base(B::from(t.sq1[i]))
                + lambda2 * Gl3::from_base(B::from(t.big[i] as u64))
        })
        .collect())
}

/// Build the 65,536-entry Mode T v2 (`0xF7`, `CC-39a`) `G_tab_v2` vector matching
/// `zkml_reduction::fasr_next::rld::sink_g_prod_table_v2` (`sq[0] + lam[0]*sq[1] + ... + lam[4]*big`).
pub fn sink_g_prod_g_table_v2(lambdas: [Gl3; 5]) -> Result<Vec<Gl3>, String> {
    let (sq, big) = zkml_reduction::fasr_next::rld::sink_g_prod_table_v2()
        .map_err(|e| format!("SinkG v2 table: {e}"))?;
    Ok((0..SINK_G_LEN)
        .map(|i| {
            Gl3::from_base(B::from(sq[0][i]))
                + lambdas[0] * Gl3::from_base(B::from(sq[1][i]))
                + lambdas[1] * Gl3::from_base(B::from(sq[2][i]))
                + lambdas[2] * Gl3::from_base(B::from(sq[3][i]))
                + lambdas[3] * Gl3::from_base(B::from(sq[4][i]))
                + lambdas[4] * Gl3::from_base(B::from(u64::from(big[i])))
        })
        .collect())
}

fn sink_poly() -> Poly<Gl3> {
    Poly(vec![
        (vec![0, 1], Gl3::basis(0)),
        (vec![0, 2], Gl3::basis(1)),
        (vec![0, 3], Gl3::basis(2)),
    ])
}

fn lagrange_012(r: Gl3) -> Result<[Gl3; 3], String> {
    let one = Gl3::one();
    let two = Gl3::from_base(B::from(2u64));
    let inv2 = two.inverse().ok_or_else(|| "SinkG: two is not invertible".to_string())?;
    Ok([
        (r - one) * (r - two) * inv2,
        -r * (r - two),
        r * (r - one) * inv2,
    ])
}

fn prove_sink_g_masked_ip_body<F: FsChain>(
    eng: &Eng,
    kappa_g: Gl3,
    dev: &SinkGDev<'_>,
    g_tab: &[Gl3],
    masks: &FullMasks,
    d2h0: u64,
    live0: usize,
    ch: &mut F,
) -> Result<GpuProofOut<SinkGMaskedIpProof>, String> {
    let mut peak = 0usize;
    let track = |p: &mut usize| {
        let now = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());
        *p = (*p).max(now.saturating_sub(live0));
    };

    let mut mloop = masks_to_loop(masks, eng)?;
    let mu_t = words_gl3(&mloop.prep().map_err(|e| format!("SinkG prep: {e:?}"))?)?;
    absorb_ext(ch, TAG_T39B_SINKG_MU_T, &[mu_t]);
    let eps = Gl3::challenge(ch, TAG_T39B_SINKG_EPS);
    if eps.is_zero() {
        return Err("SinkG: zero batch challenge".into());
    }
    mloop.set_eps(gl3_words(eps)).map_err(|e| format!("SinkG eps: {e:?}"))?;

    let m_g = masks.offset.ok_or_else(|| "SinkG: mask offset missing".to_string())?;
    let m_y = masks.atom_masks[0];
    let off = sec_scalar(kappa_g * m_g, eng)?;
    let my = sec_scalar(m_y, eng)?;

    let gt: Vec<E3> = g_tab.iter().copied().map(gl3_words).collect();
    let tab = eng.upload_tab(&gt).map_err(|e| format!("SinkG G table upload: {e:?}"))?;
    let mut sc = Sc::new_uninit(eng, 4, SINK_G_LEN).map_err(|e| format!("SinkG Sc: {e:?}"))?;
    sc.set(eng, 0, &tab).map_err(|e| format!("SinkG G table set: {e:?}"))?;
    for k in 0..3 {
        eng.lift_ptr_into(dev.y_rho[k].ptr(), SINK_G_LEN, sc.slot(1 + k))
            .map_err(|e| format!("SinkG Y lift {k}: {e:?}"))?;
    }

    let poly = sink_poly();
    let ph = poly.encode()?;
    let pd = eng.upload(&ph).map_err(|e| format!("SinkG program: {e:?}"))?;
    let mut partials =
        SecSlice::zeroed_on(3 * PARTIAL_ELEMS, eng.stream()).map_err(|e| format!("SinkG partials: {e:?}"))?;
    let mut g_plain = SecSlice::zeroed_on(9, eng.stream()).map_err(|e| format!("SinkG plain: {e:?}"))?;
    let mut g_total = SecSlice::zeroed_on(9, eng.stream()).map_err(|e| format!("SinkG total: {e:?}"))?;

    let neg_two_my = -(Gl3::from_base(B::from(2u64)) * m_y);
    let mask_words = SecretWords::from_gl3(&[Gl3::zero(), Gl3::zero(), neg_two_my]);
    let mask_eval =
        SecSlice::from_host(&mask_words.0, eng.stream()).map_err(|e| format!("SinkG m_y round table: {e:?}"))?;

    let mut rounds = Vec::with_capacity(SINK_G_ROUNDS);
    let mut point = Vec::with_capacity(SINK_G_ROUNDS);
    track(&mut peak);

    for j in 0..SINK_G_ROUNDS {
        round_sc_into(eng, &sc, &pd, &ph, poly.0.len(), 2, &mut partials, &mut g_plain)?;
        let gin = if j + 1 == SINK_G_ROUNDS {
            eng.lincomb_into(
                &[(g_plain.as_ptr(), ONE), (mask_eval.as_ptr(), ONE)],
                3,
                g_total.as_mut_ptr(),
            )
            .map_err(|e| format!("SinkG final mask sum: {e:?}"))?;
            &mut g_total
        } else {
            &mut g_plain
        };
        let msg = public_round(
            &mloop.round(gin, 2, Some(&off)).map_err(|e| format!("SinkG asm {j}: {e:?}"))?,
        )?;
        absorb_ext(ch, TAG_T39B_SINKG_ROUND, &msg);
        let r = Gl3::challenge(ch, TAG_T39B_SINKG_CH);
        mloop.fold(gl3_words(r)).map_err(|e| format!("SinkG mask fold {j}: {e:?}"))?;
        rounds.push(msg);
        point.push(r);

        if j + 1 < SINK_G_ROUNDS {
            sc.fold(eng, gl3_words(r)).map_err(|e| format!("SinkG Sc fold {j}: {e:?}"))?;
        }
    }

    // K-ASM zeroed g_total, while g_plain still holds g(0), g(1), g(2).
    let r15 = point[SINK_G_ROUNDS - 1];
    if r15.is_zero() || r15 == Gl3::one() {
        return Err("SinkG: final challenge has zero raising coefficient".into());
    }
    let l = lagrange_012(r15)?;
    let kap = r15 * (Gl3::one() - r15);
    let mut yhat_dev =
        PubBuf::zeroed_on(3, eng.stream()).map_err(|e| format!("SinkG public final: {e:?}"))?;
    let g0 = g_plain.as_ptr();
    let g1 = unsafe { g_plain.as_ptr().add(3) };
    let g2 = unsafe { g_plain.as_ptr().add(6) };
    eng.lincomb_into(
        &[
            (g0, gl3_words(l[0])),
            (g1, gl3_words(l[1])),
            (g2, gl3_words(l[2])),
            (my.as_ptr(), gl3_words(kap)),
        ],
        1,
        yhat_dev.as_mut_ptr(),
    )
    .map_err(|e| format!("SinkG y_g_hat: {e:?}"))?;
    let y_g_hat =
        words_gl3(&yhat_dev.download(3).map_err(|e| format!("SinkG y_g_hat D2H: {e:?}"))?)?;
    absorb_ext(ch, TAG_T39B_SINKG_HAT, &[y_g_hat]);
    track(&mut peak);

    drop(sc);
    mloop.finish().map_err(|e| format!("SinkG loop finish: {e:?}"))?;
    for v in [off, my, mask_eval, g_plain, g_total, partials] {
        finish_secret(v)?;
    }
    eng.flush_scrubs();
    check_engine(eng, "SinkG")?;

    let rounds: [[Gl3; 3]; SINK_G_ROUNDS] = rounds
        .into_iter()
        .map(|v| v.try_into().map_err(|_| "SinkG round length".to_string()))
        .collect::<Result<Vec<[Gl3; 3]>, String>>()?
        .try_into()
        .map_err(|_| "SinkG round count".to_string())?;
    Ok(GpuProofOut {
        proof: SinkGMaskedIpProof { mu_t, rounds, y_g_hat },
        point,
        secret_d2h_delta: ak3_mem::secret_d2h_count().saturating_sub(d2h0) as usize,
        peak_live_delta: peak,
    })
}

pub fn prove_sink_g_masked_ip_gpu<F: FsChain>(
    eng: &Eng,
    spec: &SinkGSpec,
    dev: &SinkGDev<'_>,
    g_tab: &[Gl3],
    masks: &FullMasks,
    ch: &mut F,
) -> Result<GpuProofOut<SinkGMaskedIpProof>, String> {
    if g_tab.len() != SINK_G_LEN
        || masks.degs != sink_g_degree_schedule()
        || masks.atom_masks.len() != 1
        || masks.offset.is_none()
        || spec.kappa_g.is_zero()
    {
        return Err("SinkG: shape, mask, or kappa mismatch".into());
    }
    for y in dev.y_rho {
        if y.len() != SINK_G_LEN || y.class() != Class::Secret {
            return Err("SinkG: Y_rho shape or class".into());
        }
    }

    let d2h0 = ak3_mem::secret_d2h_count();
    let live0 = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());

    ch.absorb(TAG_T39B_SINKG_DOMAIN, &spec.layer.to_le_bytes());
    absorb_ext(
        ch,
        TAG_T39B_SINKG_DOMAIN,
        &[spec.lambda1, spec.lambda2, spec.a_g, spec.kappa_g],
    );

    prove_sink_g_masked_ip_body(eng, spec.kappa_g, dev, g_tab, masks, d2h0, live0, ch)
}

/// GPU prover for Mode T v2 (`0xF7`, `CC-39a`) 16-round `SinkG` masked inner product.
/// Mirrors `rld::verify_sink_g_masked_ip_v2` domain absorb (`layer || y_rho_base_offset`,
/// `[lambdas[0..5], a_g, kappa_g]`) and reuses `ak3::Sc` + `ak3_msc::MaskedLoop` (0 Secret D2H).
pub fn prove_sink_g_v2_masked_ip_gpu<F: FsChain>(
    eng: &Eng,
    spec: &SinkGSpecV2,
    dev: &SinkGDev<'_>,
    g_tab: &[Gl3],
    masks: &FullMasks,
    ch: &mut F,
) -> Result<GpuProofOut<SinkGMaskedIpProof>, String> {
    if g_tab.len() != SINK_G_LEN
        || masks.degs != sink_g_degree_schedule()
        || masks.atom_masks.len() != 1
        || masks.offset.is_none()
        || spec.kappa_g.is_zero()
        || spec.y_rho_base_offset % (SINK_G_LEN as u64) != 0
    {
        return Err("SinkG v2: shape, alignment, mask, or kappa mismatch".into());
    }
    for y in dev.y_rho {
        if y.len() != SINK_G_LEN || y.class() != Class::Secret {
            return Err("SinkG v2: Y_rho shape or class".into());
        }
    }

    let d2h0 = ak3_mem::secret_d2h_count();
    let live0 = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());

    let mut dom = [0u8; 12];
    dom[..4].copy_from_slice(&spec.layer.to_le_bytes());
    dom[4..].copy_from_slice(&spec.y_rho_base_offset.to_le_bytes());
    ch.absorb(TAG_T39B_SINKG_DOMAIN, &dom);
    absorb_ext(
        ch,
        TAG_T39B_SINKG_DOMAIN,
        &[
            spec.lambdas[0],
            spec.lambdas[1],
            spec.lambdas[2],
            spec.lambdas[3],
            spec.lambdas[4],
            spec.a_g,
            spec.kappa_g,
        ],
    );

    prove_sink_g_masked_ip_body(eng, spec.kappa_g, dev, g_tab, masks, d2h0, live0, ch)
}
