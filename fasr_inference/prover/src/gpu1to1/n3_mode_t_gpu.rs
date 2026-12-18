use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;

use ark_ff::{Field, One, Zero};
use rayon::prelude::*;
use zkml_reduction::fasr_next::cast_table::derive as derive_cast_table;
use zkml_reduction::fasr_next::field::ChallengeField;
use zkml_reduction::fasr_next::fs::{absorb_ext, challenges, ext_bytes, FsChain};
use zkml_reduction::fasr_next::head_masked::{eq_tab, kappa, pow2_inv, E as E3F, UnitProof};
use zkml_reduction::fasr_next::n3_iface::N3LayerSite;
use zkml_reduction::fasr_next::n3_slot0::mode_t::{
    absorb_group_leaf, bind_shape, tie_shape, GroupLeaf, LeafInput, ModeTParams, ModeTTable, N3FinalProof,
    N3ModeTCert, N3ModeTStmt, NCOLS, NDELTA, NLEAF, NMASK, N3_MG_LAYER15_RS_GROUP, T_DELTA, T_LAMBDA,
    T_STMT, T_TAU,
};
use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
    bf16_mode_t_v2_table_for_frac, bind_shape_v2, bind_shape_x0, derive_layer15_n3_v2_masks,
    logical_slot_of_layer_site, production_bf16_mode_t_v2_table, tie_shape_x0, N3ModeTV2Stmt,
    N3X0Stmt, NCOLS_V2, NCOLS_X0, ND_PROD_V2, NS_MAX_V2, NS_MIN_V2, N3_V2_ATTN_FRAC_MIN, N_EQ_V2,
    N_O1_COLS_V2, N_X0_COLS, RADIX_B, T_X0_DELTA, T_X0_STMT, T_X0_TAU, T_X0_ZETA, T_ZETA,
    X0_COL_TO_V2_COL, X0_LOGICAL_SLOT,
};
use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use zkml_reduction::goldilocks::{Goldilocks, Goldilocks3 as Gl3};
use zkml_reduction::skel::mask_slot::{
    N3_MG_X2_RS_GROUP, N3_V7_U_INST_SCAL, OEND_V7_N3_U_COUNT, X0_SC_INST_SCAL, X0_SC_INST_UB,
    X0_SC_INST_UT,
};
use zkml_reduction::skel::msc_prove::{mask_counter, mask_value_in};
use zkml_reduction::wipe::SecretVec;
use zkml_verifier::fasr_next::{
    is_v6zk, is_v7zk, CastQuantizer, GRID_PIERRE_BF16, TIE_AWAY, TYPE_BF16, ZERO_Z1,
};

use crate::gpu1to1::a1b_ffi;
use crate::gpu1to1::ak3::{self, Eng, Sc, E3, MAX_BLOCKS, MONO_WORDS, ONE};
use crate::gpu1to1::ak3_ffi;
use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
use crate::gpu1to1::ak3_msc::{MaskedLoop, PubBuf, SecSlice, TailProg, TailTables, TAIL_L_MAX};
use crate::gpu1to1::n3_mode_t_v2_ffi as v2ffi;

type Res<T> = Result<T, String>;

/// Live Mode T GPU gate: exact `0xF6` only (inert at `0x04`, `0xF4`, `0xF5`, and all other bytes).
#[allow(dead_code)]
pub fn mode_t_gpu_live(stmt: u8) -> bool {
    is_v6zk(stmt)
}

// ---------------------------------------------------------------------------
// Live layer-15 certificate staging for `src/resident/layer_sound.rs:284`
// ---------------------------------------------------------------------------

thread_local! {
    static STAGED_LAYER15_CERT: RefCell<Option<(u8, N3FinalProof)>> = const { RefCell::new(None) };
    static STAGED_LAYER_V2_CERTS: RefCell<BTreeMap<u32, (N3FinalProof, N3FinalProof)>> =
        const { RefCell::new(BTreeMap::new()) };
}

/// Stage a freshly GPU-proved Mode T certificate for `src/resident/layer_sound.rs` at exact `0xF6`.
pub fn stage_layer15_cert(stmt: u8, cert: N3FinalProof) -> Res<()> {
    if !mode_t_gpu_live(stmt) {
        return Err(format!("n3_mode_t_gpu: stage_layer15_cert refused outside exact 0xF6 ({stmt:#x})"));
    }
    STAGED_LAYER15_CERT.with(|c| *c.borrow_mut() = Some((stmt, cert)));
    Ok(())
}

pub fn take_staged_layer15_cert() -> Option<N3FinalProof> {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    if !mode_t_gpu_live(stmt) {
        return None;
    }
    STAGED_LAYER15_CERT.with(|c| {
        let mut g = c.borrow_mut();
        match g.as_ref() {
            Some((s, _)) if *s == stmt => g.take().map(|(_, cert)| cert),
            _ => None,
        }
    })
}

/// Stage freshly GPU-proved `0xF7` Mode T v2 `(X3, X2)` certificates for `layer`.
pub fn stage_layer_v2_certs(layer: u32, cert_x3: N3FinalProof, cert_x2: N3FinalProof) {
    STAGED_LAYER_V2_CERTS.with(|m| {
        m.borrow_mut().insert(layer, (cert_x3, cert_x2));
    });
}

/// Take staged `0xF7` Mode T v2 `(X3, X2)` certificates for `layer`.
pub fn take_staged_layer_v2_certs(layer: u32) -> Option<(N3FinalProof, N3FinalProof)> {
    STAGED_LAYER_V2_CERTS.with(|m| m.borrow_mut().remove(&layer))
}

/// Clear all staged `0xF7` Mode T v2 per-layer certificates.
pub fn clear_staged_layer_v2_certs() {
    let _ = STAGED_LAYER_V2_CERTS.try_with(|m| m.borrow_mut().clear());
}

/// True if any `0xF7` Mode T v2 per-layer certificates are currently staged on this thread.
pub fn has_staged_layer_v2_certs() -> bool {
    STAGED_LAYER_V2_CERTS
        .try_with(|m| !m.borrow().is_empty())
        .unwrap_or(false)
}

/// Clear any staged layer-15 and v2 Mode T certificates (uses `try_with` so thread-exit drop never panics).
pub fn clear_staged_layer15_cert() {
    let _ = STAGED_LAYER15_CERT.try_with(|c| *c.borrow_mut() = None);
    clear_staged_layer_v2_certs();
}

/// True if a layer-15 or v2 Mode T certificate is currently staged on this thread.
pub fn has_staged_layer15_cert() -> bool {
    STAGED_LAYER15_CERT
        .try_with(|c| c.borrow().is_some())
        .unwrap_or(false)
        || has_staged_layer_v2_certs()
}

// ---------------------------------------------------------------------------
// Production Mode T statement and witness of layer `L - 1` (exact `0xF6`)
// ---------------------------------------------------------------------------

/// The production witness builder refused its input.
pub const NAME_N3T_PROD_WIT: &str = "NAME_N3T_PROD_WIT: Mode T production witness refused";

/// Mask instance of the layer-15 Mode T mask seed in `layer_space(L - 1)` (d0 D7 flat counter):
/// above the T39b R-B instance `0x4_0000`, used by no other derivation.
pub const INST_N3T_SEED: u32 = 0x0005_0000;

/// The production bf16 `f = 21` Mode T table (the verifier's `production_bf16_mode_t_table`).
pub fn production_mode_t_table() -> Res<std::sync::Arc<ModeTTable>> {
    static TBL: OnceLock<Res<std::sync::Arc<ModeTTable>>> = OnceLock::new();
    TBL.get_or_init(|| {
        let p = ModeTParams::production();
        let q = CastQuantizer { ty: TYPE_BF16, grid: GRID_PIERRE_BF16, tie: TIE_AWAY, zero: ZERO_Z1, f: p.inp.f, saturable: 0 };
        let ct = derive_cast_table(&q).ok_or_else(|| "n3_mode_t_gpu: bf16 f=21 CodeTable derive failed".to_string())?;
        ModeTTable::from_code_table(&p, &ct)
            .map(std::sync::Arc::new)
            .map_err(|e| format!("n3_mode_t_gpu: ModeTTable::from_code_table: {e:?}"))
    })
    .clone()
}

/// The Mode T statement of layer `layer` the verifier builds in `verify_layer15_n3_if_live`
/// (slot 0, production parameters and table, the layer's `C2P_MAIN` root). Exact `0xF6` only.
pub fn production_mode_t_stmt(byte: u8, layer: u8, n_layers: u8, root: [u8; 32]) -> Res<N3ModeTStmt> {
    use zkml_reduction::resident::reduce::masked_port::{clear_at_byte, ClearPart};
    if !mode_t_gpu_live(byte) {
        return Err(format!("{NAME_N3T_PROD_WIT}: byte {byte:#04x} is not exact 0xF6"));
    }
    if n_layers == 0 || u16::from(layer) + 1 != u16::from(n_layers) {
        return Err(format!("{NAME_N3T_PROD_WIT}: layer {layer} is not L - 1 of {n_layers}"));
    }
    Ok(N3ModeTStmt {
        byte,
        head_norm_listed: clear_at_byte(byte).contains(&ClearPart::HeadNorm),
        layer: u16::from(layer),
        n_layers: u16::from(n_layers),
        slot: 0,
        root,
        params: ModeTParams::production_at(byte),
        table: production_mode_t_table()?,
    })
}

/// The layer-15 Mode T mask seed (the `"fasr.zf.n3t.v1"` key of `n3_fill` and
/// `mode_t_mask_words_from_seed`) from the attempt seed: the 4 mask words of
/// `(layer_space(layer), INST_N3T_SEED, 0..4)` as 32 little-endian bytes. Secret-class: the host
/// words are zeroed here, the bytes live in the returned `SecretVec`.
pub fn layer15_mask_seed(seed: &crate::c2p_gpu::GpuSeed, layer: u32) -> Res<SecretVec<u8>> {
    let space = zkml_reduction::skel::mask_slot::layer_space(layer);
    let words = SecretVec::new(
        seed.msc_masks_in(space, INST_N3T_SEED, 0, 4).map_err(|e| format!("{NAME_N3T_PROD_WIT}: mask seed words: {e:?}"))?,
    );
    let mut out = SecretVec::new(vec![0u8; 32]);
    for (k, w) in words.iter().enumerate() {
        out[8 * k..8 * k + 8].copy_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

/// The production Mode T witness of layer `L - 1` (Secret-class host data, zeroed on drop):
/// codes column-major `(c << ns) | i`, the 12 columns, the 14 internal masks and the `H_tie`,
/// `H_bind` round masks.
pub struct ModeTProdWit {
    pub codes: SecretVec<u16>,
    pub cols_u64: Vec<Vec<u64>>,
    pub masks: Vec<E3F>,
    pub h_tie: Vec<Vec<E3F>>,
    pub h_bind: Vec<Vec<E3F>>,
}

fn zero_e3s(v: &mut [E3F]) {
    for x in v.iter_mut() {
        // SAFETY: `x` is a valid, aligned `E3F`; the volatile store keeps the zeroing.
        unsafe { std::ptr::write_volatile(x, E3F::zero()) };
    }
}

impl Drop for ModeTProdWit {
    fn drop(&mut self) {
        for c in &mut self.cols_u64 {
            for x in c.iter_mut() {
                // SAFETY: `x` is a valid, aligned `u64`; the volatile store keeps the zeroing.
                unsafe { std::ptr::write_volatile(x, 0) };
            }
        }
        zero_e3s(&mut self.masks);
        for r in self.h_tie.iter_mut().chain(self.h_bind.iter_mut()) {
            zero_e3s(r);
        }
    }
}

impl ModeTProdWit {
    /// The group form twin input of statement `st`.
    pub fn input<'a>(&'a self, st: &'a N3ModeTStmt) -> ModeTGroupGpuInput<'a> {
        ModeTGroupGpuInput { st, codes: &self.codes, cols_u64: &self.cols_u64, masks: &self.masks, h_tie: &self.h_tie, h_bind: &self.h_bind }
    }
}

#[inline(always)]
fn select_u64(cond: u64, if_true: u64, if_false: u64) -> u64 {
    let m = 0u64.wrapping_sub(cond);
    (if_true & m) | (if_false & !m)
}

#[inline(always)]
fn select_u128(cond: u128, if_true: u128, if_false: u128) -> u128 {
    let m = 0u128.wrapping_sub(cond);
    (if_true & m) | (if_false & !m)
}

#[inline(always)]
fn reduce_u64_gl(x: u64) -> u64 {
    let (d, brw) = x.overflowing_sub(GL_P);
    let m = 0u64.wrapping_sub(u64::from(brw));
    (x & m) | (d & !m)
}

#[inline(always)]
fn sub_gl(a: u64, b: u64) -> u64 {
    let a = reduce_u64_gl(a);
    let b = reduce_u64_gl(b);
    let (d, brw) = a.overflowing_sub(b);
    d.wrapping_add(GL_P & 0u64.wrapping_sub(u64::from(brw)))
}

#[inline(always)]
fn mul_gl(a: u64, b: u64) -> u64 {
    reduce128_gl(u128::from(a).wrapping_mul(u128::from(b)))
}

/// Exact 256-bit unsigned product `(hi, lo)` of two `u128` values (branchless, division-free).
#[inline(always)]
fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let mask64 = (1u128 << 64) - 1;
    let (a0, a1) = (a & mask64, a >> 64);
    let (b0, b1) = (b & mask64, b >> 64);
    let p00 = a0.wrapping_mul(b0);
    let p01 = a0.wrapping_mul(b1);
    let p10 = a1.wrapping_mul(b0);
    let p11 = a1.wrapping_mul(b1);
    let mid = (p00 >> 64).wrapping_add(p01 & mask64).wrapping_add(p10 & mask64);
    let lo = (p00 & mask64) | (mid << 64);
    let hi = p11.wrapping_add(p01 >> 64).wrapping_add(p10 >> 64).wrapping_add(mid >> 64);
    (hi, lo)
}

/// Constant-flow exact integer square root `floor(sqrt(v))` for all `v: u128` (S4-17 / E-15 (10)).
/// Fixed 64 iterations, zero divisions, zero secret-dependent branches.
#[inline(never)]
pub fn isqrt_ct(v: u128) -> u128 {
    let mut ans = 0u128;
    let mut b = 64u32;
    while b > 0 {
        b -= 1;
        let bit = 1u128 << b;
        let cand = ans | bit;
        let sq = cand.wrapping_mul(cand);
        let le = u128::from(sq <= v);
        ans |= bit & 0u128.wrapping_sub(le);
    }
    ans
}

/// Constant-flow exact `isqrt(four_n / m)` for all `four_n: u128` and `m >= 1` (S4-17 / E-15 (10)).
/// Uses `cand^2 * m <= four_n` via exact 256-bit multiply: fixed 64 iterations, zero divisions,
/// zero secret-dependent branches. Returns `0` when `m == 0` (callers handle `m == 0` branchlessly).
#[inline(never)]
pub fn isqrt_div_ct(four_n: u128, m: u128) -> u128 {
    let m_nz = u128::from(m != 0);
    let mut ans = 0u128;
    let mut b = 64u32;
    while b > 0 {
        b -= 1;
        let bit = 1u128 << b;
        let cand = ans | bit;
        let sq = cand.wrapping_mul(cand);
        let (hi, lo) = mul_u128_wide(sq, m);
        let le = u128::from((hi == 0) & (lo <= four_n)) & m_nz;
        ans |= bit & 0u128.wrapping_sub(le);
    }
    ans
}

/// Constant-flow `r_of(four_n, m) = (isqrt(four_n / m) + 1) / 2` (relation 1).
#[inline(always)]
fn r_of_ct(four_n: u128, m: u128) -> u128 {
    isqrt_div_ct(four_n, m).wrapping_add(1) >> 1
}

/// Constant-flow `u_of_rsb(four_n, m) = ((isqrt(four_n / m) + 1) >> 1) | 1`, or `1` when `m == 0` (relation 2).
#[inline(always)]
fn u_of_rsb_ct(four_n: u128, m: u128) -> u128 {
    let raw = (isqrt_div_ct(four_n, m).wrapping_add(1) >> 1) | 1;
    select_u128(u128::from(m != 0), raw, 1)
}

/// The 12 honest Mode T columns of a row with `A1 = sum SQ1 = a1` and `sum SQ0 = s0` (S4-17):
/// constant-flow, zero divisions, zero secret-indexed memory accesses, zero secret branches.
/// Relation 1: `(r, A1, c0, rem, s)`, 24-bit limbs of `q`, `v`, `L1`, `L2`, and `A_sq = (2r - 1)^2`.
/// Relation 2 (exact `0xF6`): `r = u_of_rsb_ct`, `A_sq = (2r - 3)^2`, `L2 = A_sq m + 16 r m - 8 m - 4N - 1`.
/// The caller checks row bounds across all rows (`mode_t_prod_witness`).
#[inline(never)]
pub fn prod_row_cols_ct(p: &ModeTParams, a1: u128, s0: u128) -> [u64; NCOLS] {
    use zkml_reduction::fasr_next::n3_slot0::mode_t::REL_RSB;
    let rel2 = p.inp.rel == REL_RSB;
    let c0 = s0 >> p.sh;
    let rem = s0 & ((1u128 << p.sh) - 1);
    let m_int = a1.wrapping_add(c0).wrapping_add(u128::from(p.inp.eps));
    let r = if rel2 { u_of_rsb_ct(p.four_n(), m_int) } else { r_of_ct(p.four_n(), m_int) } as u64;
    let s = isqrt_ct(m_int) as u64;
    let (a1, c0, rem) = (reduce128_gl(a1), reduce128_gl(c0), reduce128_gl(rem));
    let four_n = reduce128_gl(p.four_n());
    let eps = reduce_u64_gl(p.inp.eps);
    let lo24 = (1u64 << 24) - 1;
    let a = sub_gl(add_gl(r, r), if rel2 { 3 } else { 1 });
    let asq = mul_gl(a, a);
    let q = add_gl(a1, c0);
    let m = add_gl(q, eps);
    let v = mul_gl(r, s);
    let am = mul_gl(asq, m);
    let l1 = sub_gl(four_n, am);
    let t = if rel2 { sub_gl(add_gl(am, mul_gl(16, mul_gl(r, m))), mul_gl(8, m)) } else { add_gl(am, mul_gl(8, mul_gl(r, m))) };
    let l2 = sub_gl(sub_gl(t, four_n), 1);
    [r, a1, c0, rem, s, q & lo24, v & lo24, l1 & lo24, (l1 >> 24) & lo24, l2 & lo24, (l2 >> 24) & lo24, asq]
}

#[cfg(test)]
fn prod_row_cols(p: &ModeTParams, a1: u128, s0: u128) -> [u64; NCOLS] {
    prod_row_cols_ct(p, a1, s0)
}

/// The production Mode T witness of statement `st` from the layer's `X3` bf16 codes `x3`
/// (row-major `(i << nd) | c`): constant-flow host witness (S4-17, E-15 (10)), zero secret-indexed
/// table loads (`sq_parts_ct_inline`), zero divisions (`prod_row_cols_ct`), full-scan refusal check
/// across all rows before returning, `m_G` = the seed home of the R-S group `q_mg`, and `m_Z`,
/// `m_col`, `H_tie`, `H_bind` from `mask_seed` (the words `n3_fill` stages).
#[cfg(feature = "skel")]
pub fn mode_t_prod_witness(
    st: &N3ModeTStmt,
    x3: &[u16],
    seed: &crate::c2p_gpu::GpuSeed,
    mask_seed: &[u8; 32],
    q_mg: u32,
) -> Res<ModeTProdWit> {
    use crate::gpu1to1::t39b_masks::{home_scalar, Home};
    use zkml_reduction::fasr_next::n3_slot0::mode_t::{
        derive_layer15_n3_masks, mode_t_mask_words_from_seed, N3_RSB_DEAD_ROW, N3_RSB_M_LOW, N3_SUMSQ_BOUND, REL_RSB,
    };
    if !mode_t_gpu_live(st.byte) {
        return Err(format!("{NAME_N3T_PROD_WIT}: byte {:#04x} is not exact 0xF6", st.byte));
    }
    let (nd, ns) = (st.nd(), st.ns());
    let (n_c, rows) = (1usize << nd, 1usize << ns);
    if x3.len() != n_c * rows {
        return Err(format!("{NAME_N3T_PROD_WIT}: {} X3 codes, need 2^{}", x3.len(), nd + ns));
    }
    // S4-17: require the production BF16 f=21 table so evaluation uses branchless closed-form
    // `sq_parts_ct_inline` with zero secret-indexed table lookups.
    let want_dig = production_mode_t_table()?.digest;
    if st.params.inp.fx != 21 || st.params.inp.f != 21 || st.params.sh != 23 || st.params.inp.sb_t != 66 || st.table.digest != want_dig {
        return Err(format!("{NAME_N3T_PROD_WIT}: Mode T table does not match production BF16 f=21 closed form"));
    }
    let mut w = ModeTProdWit {
        codes: SecretVec::new(vec![0u16; n_c * rows]),
        cols_u64: (0..NCOLS).map(|_| vec![0u64; rows]).collect(),
        masks: Vec::new(),
        h_tie: Vec::new(),
        h_bind: Vec::new(),
    };
    for i in 0..rows {
        for c in 0..n_c {
            w.codes[(c << ns) | i] = x3[(i << nd) | c];
        }
    }
    let rel2 = st.params.inp.rel == REL_RSB;
    let q_lim = 1u128 << st.params.qb.min(120);
    let m_min = st.params.m_min();
    let (mut first_err_kind, mut first_err_row) = (0u64, 0u64);
    for i in 0..rows {
        let (mut s0, mut s1, mut big) = (0u128, 0u128, 0u64);
        for c in 0..n_c {
            let code = w.codes[(c << ns) | i];
            let (q0, q1, bg) = sq_parts_ct_inline(code);
            s0 = s0.wrapping_add(u128::from(q0));
            s1 = s1.wrapping_add(u128::from(q1));
            big |= bg;
        }
        let q = s1.wrapping_add(s0 >> st.params.sh);
        let is_big = u64::from(big != 0);
        let is_sumsq = u64::from(rel2 & (q >= q_lim));
        let is_dead = u64::from(rel2 & (q == 0));
        let is_mlow = u64::from(rel2 & (q < m_min));
        // Priority matches rsb_row_refusal: big (1) > SUMSQ_BOUND (2) > DEAD_ROW (3) > M_LOW (4).
        let mut row_err = 0u64;
        row_err = select_u64(is_mlow, 4, row_err);
        row_err = select_u64(is_dead, 3, row_err);
        row_err = select_u64(is_sumsq, 2, row_err);
        row_err = select_u64(is_big, 1, row_err);
        let take = u64::from((first_err_kind == 0) & (row_err != 0));
        first_err_kind = select_u64(take, row_err, first_err_kind);
        first_err_row = select_u64(take, i as u64, first_err_row);
        let mut c = prod_row_cols_ct(&st.params, s1, s0);
        for j in 0..NCOLS {
            w.cols_u64[j][i] = c[j];
        }
        for x in c.iter_mut() {
            // SAFETY: `x` is a valid, aligned `u64`; the volatile store keeps the zeroing.
            unsafe { std::ptr::write_volatile(x, 0) };
        }
    }
    if first_err_kind != 0 {
        return match first_err_kind {
            1 => Err(format!("{NAME_N3T_PROD_WIT}: a row has an element with |X| >= 2^(SB_T / 2)")),
            2 => Err(format!("{NAME_N3T_PROD_WIT}: {N3_SUMSQ_BOUND} at rms.final, row {first_err_row}")),
            3 => Err(format!("{NAME_N3T_PROD_WIT}: {N3_RSB_DEAD_ROW} at rms.final, row {first_err_row}")),
            _ => Err(format!("{NAME_N3T_PROD_WIT}: {N3_RSB_M_LOW} at rms.final, row {first_err_row}")),
        };
    }
    let e3w = |s: &[u64]| from_e3([s[0], s[1], s[2]]);
    let (internal, _leaf) = mode_t_mask_words_from_seed(mask_seed)?;
    if internal.len() != 3 * NMASK {
        return Err(format!("{NAME_N3T_PROD_WIT}: {} internal mask words, need {}", internal.len(), 3 * NMASK));
    }
    w.masks = (0..NMASK).map(|k| e3w(&internal[3 * k..3 * k + 3])).collect::<Res<_>>()?;
    w.masks[0] = home_scalar(seed, Home::Layer { l: u32::from(st.layer), q: q_mg })?.get();
    let (_rs, rb) = derive_layer15_n3_masks(mask_seed)?;
    let (tie_degs, bind_degs) = (tie_shape(nd, ns).degs(), bind_shape(ns).degs());
    if rb.len() != 18 * (tie_degs.len() + bind_degs.len()) {
        return Err(format!("{NAME_N3T_PROD_WIT}: {} R-B words for {} rounds", rb.len(), tie_degs.len() + bind_degs.len()));
    }
    let frame = |f: usize, d: usize| -> Res<Vec<E3F>> {
        if d > 5 {
            return Err(format!("{NAME_N3T_PROD_WIT}: round {f} degree {d} > 5"));
        }
        (0..=d).map(|e| e3w(&rb[18 * f + 3 * e..18 * f + 3 * e + 3])).collect()
    };
    w.h_tie = tie_degs.iter().enumerate().map(|(r, &d)| frame(r, d)).collect::<Res<_>>()?;
    w.h_bind = bind_degs.iter().enumerate().map(|(r, &d)| frame(tie_degs.len() + r, d)).collect::<Res<_>>()?;
    Ok(w)
}

// ---------------------------------------------------------------------------
// R-BF16 / K-BF16 branchless, table-free closed-form BF16 evaluation (DEC-62)
// ---------------------------------------------------------------------------

const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
const GL_EPS: u64 = 0xFFFF_FFFF;

#[inline(always)]
fn reduce128_gl(x: u128) -> u64 {
    let lo = x as u64;
    let mid = ((x >> 64) as u64) & GL_EPS;
    let hi = (x >> 96) as u64;
    let (t0, brw0) = lo.overflowing_sub(hi);
    let t1 = t0.wrapping_sub(GL_EPS & 0u64.wrapping_sub(u64::from(brw0)));
    let term = (mid << 32).wrapping_sub(mid);
    let (t2, cry) = t1.overflowing_add(term);
    let t3 = t2.wrapping_add(GL_EPS & 0u64.wrapping_sub(u64::from(cry)));
    let (d, brw1) = t3.overflowing_sub(GL_P);
    let m = 0u64.wrapping_sub(u64::from(brw1));
    (t3 & m) | (d & !m)
}

#[inline(always)]
fn add_gl(a: u64, b: u64) -> u64 {
    let (s0, c0) = a.overflowing_add(b);
    let (s1, c1) = s0.overflowing_add(GL_EPS & 0u64.wrapping_sub(u64::from(c0)));
    let s2 = s1.wrapping_add(GL_EPS & 0u64.wrapping_sub(u64::from(c1)));
    let (d, brw) = s2.overflowing_sub(GL_P);
    let m = 0u64.wrapping_sub(u64::from(brw));
    (s2 & m) | (d & !m)
}

#[inline(always)]
fn sq_parts_ct_inline(code: u16) -> (u64, u64, u64) {
    let e = ((code >> 7) & 0xFF) as u32;
    let m = (code & 0x7F) as u64;
    let is0 = u64::from(code == 0);
    let diff = e.wrapping_sub(113);
    let small = u64::from(diff <= 25);
    let small_mask = 0u64.wrapping_sub(small);
    let t2 = ((diff.wrapping_mul(2) as u64) & small_mask) as u32 & 63;
    let sig = 128u64.wrapping_add(m);
    let sig2 = sig.wrapping_mul(sig);
    let lo = sig2.wrapping_shl(t2);
    let hi = (sig2 >> 1).wrapping_shr(63u32.wrapping_sub(t2));
    let sq0 = (lo & ((1u64 << 23) - 1)) & small_mask;
    let sq1 = ((lo >> 23) | (hi << 41)) & small_mask;
    let big = 1u64 ^ (small | is0);
    (sq0, sq1, big)
}

/// Branchless, table-free BF16 `(SQ0, SQ1, BIG)` decomposition (`R-BF16` / `K-BF16`).
/// Exact for production layer-15 BF16 parameters (`fx = f = 21, sh = 23, sb_t = 66`).
#[inline(never)]
pub fn sq_parts_ct(code: u16) -> (u64, u64, u64) {
    sq_parts_ct_inline(code)
}

/// Branchless, table-free `G(code) = SQ0 + l1 * SQ1 + l2 * BIG` in `GF(p^3)` (`R-BF16` / `K-BF16`).
/// Zero conditional jumps, zero divisions, zero calls, zero secret-indexed memory operands.
#[inline(never)]
pub fn g_closed_ct(code: u16, l1: [u64; 3], l2: [u64; 3]) -> [u64; 3] {
    let (sq0, sq1, big) = sq_parts_ct_inline(code);
    let big_mask = std::hint::black_box(0u64.wrapping_sub(big));
    let p0 = reduce128_gl((l1[0] as u128).wrapping_mul(sq1 as u128));
    let p1 = reduce128_gl((l1[1] as u128).wrapping_mul(sq1 as u128));
    let p2 = reduce128_gl((l1[2] as u128).wrapping_mul(sq1 as u128));
    let g0 = add_gl(add_gl(p0, sq0), l2[0] & big_mask);
    let g1 = add_gl(p1, l2[1] & big_mask);
    let g2 = add_gl(p2, l2[2] & big_mask);
    [g0, g1, g2]
}

// ---------------------------------------------------------------------------
// Field conversion & bit-reversal helpers (MSB-first CPU <-> LSB-first GPU)
// ---------------------------------------------------------------------------

fn to_e3(x: E3F) -> E3 {
    let b = ext_bytes(&[x]);
    [
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
    ]
}

fn from_e3(w: E3) -> Res<E3F> {
    E3F::from_coords(&[Goldilocks::from(w[0]), Goldilocks::from(w[1]), Goldilocks::from(w[2])])
        .ok_or_else(|| "n3_mode_t_gpu: invalid GF(p^3) coords".to_string())
}

fn e3f_u(v: u64) -> E3F {
    E3F::from_base(Goldilocks::from(v))
}

#[inline]
fn bitrev(mut x: usize, bits: usize) -> usize {
    let mut r = 0usize;
    for _ in 0..bits {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    r
}

fn flat_e3(vs: &[E3F]) -> SecretVec<u64> {
    let mut out = Vec::with_capacity(3 * vs.len());
    for &v in vs {
        out.extend_from_slice(&to_e3(v));
    }
    SecretVec::new(out)
}

fn flat_effs(h: &[Vec<E3F>]) -> SecretVec<u64> {
    let total: usize = h.iter().map(|r| r.len()).sum();
    let mut out = Vec::with_capacity(3 * total);
    for row in h {
        for &c in row {
            out.extend_from_slice(&to_e3(c));
        }
    }
    SecretVec::new(out)
}

fn sec_from_e3_scalar(v: E3F, stream: Stream) -> Res<SecSlice> {
    let w = SecretVec::new(to_e3(v).to_vec());
    SecSlice::from_host(&w, stream).map_err(|e| format!("n3_mode_t_gpu: sec scalar upload: {e}"))
}

fn d2d_copy(dst: *mut u64, src: *const u64, words: usize, stream: Stream, tag: &str) -> Res<()> {
    // SAFETY: caller ensures `src` and `dst` hold at least `words` valid device u64 words on `stream`.
    let rc = unsafe { a1b_ffi::zkml_1to1_a1b_d2d(dst, src, words, stream.raw()) };
    if rc != 0 {
        return Err(format!("n3_mode_t_gpu: {tag} d2d rc={rc}"));
    }
    Ok(())
}

/// Encode an `ak3::Sc` monomial program (`MONO_WORDS = 5` words per monomial).
fn encode_sc_prog(monos: &[(E3F, &[u16])]) -> Res<Vec<u64>> {
    let mut w = Vec::with_capacity(MONO_WORDS * monos.len());
    for &(c, idx) in monos {
        if idx.len() > 4 {
            return Err("n3_mode_t_gpu: Sc monomial degree > 4".into());
        }
        let e = to_e3(c);
        let mut pack = 0u64;
        for (j, &i) in idx.iter().enumerate() {
            pack |= u64::from(i) << (16 * j);
        }
        w.extend_from_slice(&[e[0], e[1], e[2], idx.len() as u64, pack]);
    }
    Ok(w)
}

/// Compute `M^2` purely on GPU in `Class::Secret` via `TailTables(1, 2)` (`DEC-62` 0/0/0/0).
fn gpu_square_secret(m_sec: &SecSlice, stream: Stream) -> Res<SecSlice> {
    let mut tt = TailTables::new(1, 2, stream).map_err(|e| format!("n3 sq tt: {e}"))?;
    tt.bcast_slot(0, m_sec).map_err(|e| format!("n3 sq bcast: {e}"))?;
    let prog = TailProg::new(1, &[(ONE, vec![0, 0])]).map_err(|e| format!("n3 sq prog: {e}"))?;
    let mut out = SecSlice::zeroed_on(9, stream).map_err(|e| format!("n3 sq out: {e}"))?;
    tt.eval(&prog, 2, &mut out).map_err(|e| format!("n3 sq eval: {e}"))?;
    tt.finish().map_err(|e| format!("n3 sq finish: {e}"))?;

    let mut sq = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3 sq res: {e}"))?;
    d2d_copy(sq.as_mut_ptr(), out.as_ptr(), 3, stream, "sq extract")?;
    out.scrub_now().map_err(|e| format!("n3 sq out scrub: {e}"))?;
    Ok(sq)
}

/// Compute `sum_{t=0..14} coefs[t] * m_leaf[t]` purely on GPU in `Class::Secret` via `TailTables(15, 2)`.
fn gpu_leaf_offset_secret(
    coefs: &[E3F; NLEAF],
    leaf_masks_dev: &[SecSlice],
    stream: Stream,
) -> Res<SecSlice> {
    if leaf_masks_dev.len() != NLEAF {
        return Err("n3_mode_t_gpu: leaf_masks_dev len != 15".into());
    }
    let mut tt = TailTables::new(NLEAF, 2, stream).map_err(|e| format!("n3 loff tt: {e}"))?;
    let mut monos = Vec::with_capacity(NLEAF);
    for t in 0..NLEAF {
        tt.bcast_slot(t, &leaf_masks_dev[t])
            .map_err(|e| format!("n3 loff bcast {t}: {e}"))?;
        monos.push((to_e3(coefs[t]), vec![t as u16]));
    }
    let prog = TailProg::new(NLEAF, &monos).map_err(|e| format!("n3 loff prog: {e}"))?;
    let mut out = SecSlice::zeroed_on(6, stream).map_err(|e| format!("n3 loff out: {e}"))?;
    tt.eval(&prog, 1, &mut out).map_err(|e| format!("n3 loff eval: {e}"))?;
    tt.finish().map_err(|e| format!("n3 loff finish: {e}"))?;
    let mut res = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3 loff res: {e}"))?;
    d2d_copy(res.as_mut_ptr(), out.as_ptr(), 3, stream, "loff extract")?;
    out.scrub_now().map_err(|e| format!("n3 loff out scrub: {e}"))?;
    Ok(res)
}

/// The group form offset `-(c_0 m_0 + c_1 m_1)` of the 2 RP `G_N3` child masks, on the GPU in
/// `Class::Secret` (R-RANGE-U: `leaf_shift = -2^-ns (c_0 m_0 + c_1 m_1)`).
fn gpu_group_offset_secret(eng: &Eng, m_q: &[(E3F, &SecSlice); 2], stream: Stream) -> Res<SecSlice> {
    let mut out = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3 goff out: {e}"))?;
    eng.lincomb_into(
        &[(m_q[0].1.as_ptr(), to_e3(-m_q[0].0)), (m_q[1].1.as_ptr(), to_e3(-m_q[1].0))],
        1,
        out.as_mut_ptr(),
    )
    .map_err(|e| format!("n3 goff lincomb: {e:?}"))?;
    Ok(out)
}

/// The leaf side of `U_B`: the RTIE leaf claim with its 15 leaf masks, or the RP `G_N3` group leaf
/// with its 2 child masks and their coefficients.
enum BindLeaf<'a> {
    Std { leaf: &'a LeafInput, masks: &'a [SecSlice] },
    Group { zeta: &'a [E3F], m_q: [(E3F, &'a SecSlice); 2] },
}

impl BindLeaf<'_> {
    fn zeta(&self) -> &[E3F] {
        match self {
            BindLeaf::Std { leaf, .. } => leaf.zeta(),
            BindLeaf::Group { zeta, .. } => zeta,
        }
    }
}

/// Upload public alternating `[0, 1, 0, 1, ...]` and `[1, 0, 1, 0, ...]` tables (`len` ext3 entries)
/// into `TailTables` slots `sx_slot` and `s1x_slot` for `kappa(x) = SX * S1X`.
fn load_sx_s1x(tt: &mut TailTables, sx_slot: usize, s1x_slot: usize, stream: Stream) -> Res<()> {
    let len = tt.len();
    let mut sx_w = vec![0u64; 3 * len];
    let mut s1x_w = vec![0u64; 3 * len];
    for p in 0..len {
        if (p & 1) == 1 {
            sx_w[3 * p] = 1;
        } else {
            s1x_w[3 * p] = 1;
        }
    }
    let mut sx_s = SecSlice::from_host(&sx_w, stream).map_err(|e| format!("n3 sx up: {e}"))?;
    let mut s1x_s = SecSlice::from_host(&s1x_w, stream).map_err(|e| format!("n3 s1x up: {e}"))?;
    tt.load_slot_dev(sx_slot, &sx_s).map_err(|e| format!("n3 sx load: {e}"))?;
    tt.load_slot_dev(s1x_slot, &s1x_s).map_err(|e| format!("n3 s1x load: {e}"))?;
    sx_s.scrub_now().map_err(|e| format!("n3 sx scrub: {e}"))?;
    s1x_s.scrub_now().map_err(|e| format!("n3 s1x scrub: {e}"))?;
    Ok(())
}

fn gpu_inner_product_secret(
    eng: &Eng,
    a_ptr: *const u64,
    b_ptr: *const u64,
    len: usize,
    stream: Stream,
) -> Res<SecSlice> {
    if len < 2 || !len.is_power_of_two() {
        return Err(format!("n3_mode_t_gpu: inner product len {len} invalid"));
    }
    let mut sc = Sc::new_uninit(eng, 2, len).map_err(|e| format!("n3 ip sc: {e:?}"))?;
    d2d_copy(sc.slot(0), a_ptr, 3 * len, stream, "ip load a")?;
    d2d_copy(sc.slot(1), b_ptr, 3 * len, stream, "ip load b")?;
    let prog_host = encode_sc_prog(&[(E3F::one(), &[0, 1])])?;
    let prog = eng.upload(&prog_host).map_err(|e| format!("n3 ip prog: {e:?}"))?;
    let mut partials = SecSlice::zeroed_on(3 * MAX_BLOCKS * (ak3::DEG_MAX + 1), stream)
        .map_err(|e| format!("n3 ip partials: {e}"))?;
    let mut g_sec = SecSlice::zeroed_on(9, stream).map_err(|e| format!("n3 ip g_sec: {e}"))?;
    {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        // SAFETY: `sc`, `partials`, and `g_sec` hold the required device words on `stream`.
        let rc = unsafe {
            ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                sc.base(),
                len as u64,
                2,
                prog.ptr(),
                prog_host.as_ptr(),
                1,
                2,
                partials.as_mut_ptr(),
                g_sec.as_mut_ptr(),
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("n3_mode_t_gpu: ip sc_round_plan rc={rc}"));
        }
    }
    let mut sum_sec = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3 ip sum: {e}"))?;
    // SAFETY: `g_sec` has 3 ext3 entries (`g(0)` at +0, `g(1)` at +3).
    let g0 = g_sec.as_ptr();
    let g1 = unsafe { g_sec.as_ptr().add(3) };
    eng.lincomb_into(&[(g0, ONE), (g1, ONE)], 1, sum_sec.as_mut_ptr())
        .map_err(|e| format!("n3 ip sum lincomb: {e:?}"))?;
    g_sec.scrub_now().map_err(|e| format!("n3 ip g scrub: {e}"))?;
    partials.scrub_now().map_err(|e| format!("n3 ip p scrub: {e}"))?;
    Ok(sum_sec)
}

// ---------------------------------------------------------------------------
// Expanded `U_B` bind polynomial monomials (exact algebraic match to `bind_value`)
// ---------------------------------------------------------------------------

/// The 20 unraised base monomials of `bind_value(params, delta, eq, cols)` on slot indices:
/// slot `0 = eq`, slots `1..=12 = [r, A1, c0, rem, s, ql0, vl0, l1l0, l1l1, l2l0, l2l1, A_sq]`.
pub(crate) fn bind_base_monomials(p: &ModeTParams, delta: &[E3F]) -> Vec<(E3F, Vec<u16>)> {
    let eps = e3f_u(p.inp.eps);
    let four_n = e3f_u(p.four_n() as u64);
    let inv24 = pow2_inv(24);
    let inv48 = pow2_inv(48);
    let c24 = e3f_u(1u64 << 24);
    let two = e3f_u(2);
    let four = e3f_u(4);
    let eight = e3f_u(8);

    let d = delta;
    let d15 = d[NLEAF]; // delta_D for A_sq - (2r - 1)^2
    let diff_14_11_inv48 = (d[14] - d[11]) * inv48;

    let rel2 = p.inp.rel == zkml_reduction::fasr_next::n3_slot0::mode_t::REL_RSB;
    let k14 = d[14] * inv48;
    let (c_const, c_r, c_a1, c_c0, c_rx) = if rel2 {
        // Relation 2 (spec RSB table B): leaf 0 = (r - 1) / 2, D = A_sq - (2r - 3)^2, L2 = A_sq m + 16 r m - 8 m - 4N - 1.
        let inv2 = pow2_inv(1);
        let nine = e3f_u(9);
        let twelve = e3f_u(12);
        let sixteen = e3f_u(16);
        (
            -d[0] * inv2 - d[6] * eps + d[11] * inv48 * four_n - k14 * (four_n + E3F::one()) - eight * k14 * eps - nine * d15,
            d[0] * inv2 + sixteen * k14 * eps + twelve * d15,
            d[2] * inv24 - d[6] - eight * k14,
            d[2] * inv24 + d[3] - d[6] - eight * k14,
            sixteen * k14,
        )
    } else {
        (
            -d[6] * eps + d[11] * inv48 * four_n - d[14] * inv48 * (four_n + E3F::one()) - d15,
            d[0] + eight * d[14] * inv48 * eps + four * d15,
            d[2] * inv24 - d[6],
            d[2] * inv24 + d[3] - d[6],
            eight * d[14] * inv48,
        )
    };
    let c_rem = d[4];
    let c_s = d[5] + two * d[6];
    let c_ql0 = d[1] - d[2] * inv24;
    let c_vl0 = d[7] - d[8] * inv24;
    let c_l1l0 = d[9] - d[11] * inv48;
    let c_l1l1 = d[10] - d[11] * c24 * inv48;
    let c_l2l0 = d[12] - d[14] * inv48;
    let c_l2l1 = d[13] - d[14] * c24 * inv48;
    let c_asq = d15 + diff_14_11_inv48 * eps;
    let c_s2 = d[6];
    let c_rs = d[8] * inv24;
    let c_r2 = -four * d15;
    let c_asq_a1 = diff_14_11_inv48;
    let c_asq_c0 = diff_14_11_inv48;
    let c_r_a1 = c_rx;
    let c_r_c0 = c_rx;

    vec![
        (c_const, vec![0]),
        (c_r, vec![0, 1]),
        (c_a1, vec![0, 2]),
        (c_c0, vec![0, 3]),
        (c_rem, vec![0, 4]),
        (c_s, vec![0, 5]),
        (c_ql0, vec![0, 6]),
        (c_vl0, vec![0, 7]),
        (c_l1l0, vec![0, 8]),
        (c_l1l1, vec![0, 9]),
        (c_l2l0, vec![0, 10]),
        (c_l2l1, vec![0, 11]),
        (c_asq, vec![0, 12]),
        (c_s2, vec![0, 5, 5]),
        (c_rs, vec![0, 1, 5]),
        (c_r2, vec![0, 1, 1]),
        (c_asq_a1, vec![0, 12, 2]),
        (c_asq_c0, vec![0, 12, 3]),
        (c_r_a1, vec![0, 1, 2]),
        (c_r_c0, vec![0, 1, 3]),
    ]
}

/// Build the exact degree-5 `TailProg` for `U_B` round `j` on the 17-slot `TailTables`:
/// - `0`: `eq`
/// - `1..=12`: committed columns `0..12` (already shifted by `+ kappa(r_t) * m_t` for `t < j`)
/// - `13`: `m_j` (broadcast scalar mask of the column raised at round `j`)
/// - `14`: `m_j^2` (broadcast squared mask, used when `j == 0` or `j == 4`)
/// - `15`: `SX` (`[0, 1, 0, 1, ...]`)
/// - `16`: `S1X` (`[1, 0, 1, 0, ...]`)
fn build_bind_round_prog(p: &ModeTParams, delta: &[E3F], j: usize) -> Res<TailProg> {
    const M_SLOT: u16 = 13;
    const MSQ_SLOT: u16 = 14;
    const SX: u16 = 15;
    const S1X: u16 = 16;

    let base = bind_base_monomials(p, delta);
    let raised_slot: Option<u16> = if j < NCOLS { Some(1 + j as u16) } else { None };
    let two = e3f_u(2);
    let mut monos: Vec<(E3, Vec<u16>)> = Vec::with_capacity(32);

    for (coef, idx) in base {
        if coef.is_zero() {
            continue;
        }
        let Some(rs) = raised_slot else {
            monos.push((to_e3(coef), idx));
            continue;
        };
        let mult = idx.iter().filter(|&&x| x == rs).count();
        match mult {
            0 => {
                monos.push((to_e3(coef), idx));
            }
            1 => {
                // c * rest * (V + m * SX * S1X)
                monos.push((to_e3(coef), idx.clone()));
                let mut raised: Vec<u16> = idx.into_iter().filter(|&x| x != rs).collect();
                raised.extend_from_slice(&[M_SLOT, SX, S1X]);
                monos.push((to_e3(coef), raised));
            }
            2 => {
                // c * eq * (V + m * SX * S1X)^2
                // = c * eq * V^2 + 2c * eq * V * m * SX * S1X + c * eq * m^2 * SX * S1X * SX * S1X
                monos.push((to_e3(coef), idx.clone()));
                let rest: Vec<u16> = idx.into_iter().filter(|&x| x != rs).collect();
                let mut cross = rest.clone();
                cross.extend_from_slice(&[rs, M_SLOT, SX, S1X]);
                monos.push((to_e3(two * coef), cross));
                let mut sq = rest;
                sq.extend_from_slice(&[MSQ_SLOT, SX, S1X, SX, S1X]);
                monos.push((to_e3(coef), sq));
            }
            _ => return Err(format!("n3_mode_t_gpu: unexpected multiplicity {mult} in U_B")),
        }
    }
    TailProg::new(17, &monos).map_err(|e| format!("n3_mode_t_gpu: U_B TailProg round {j}: {e}"))
}

// ---------------------------------------------------------------------------
// Public GPU prover inputs / outputs
// ---------------------------------------------------------------------------

/// Input to the W8 GPU twin prover (`prove_n3_mode_t_gpu_on`).
pub struct ModeTGpuInput<'a> {
    pub st: &'a N3ModeTStmt,
    /// Producer bf16 codes of layer `L - 1`, indexed `(c << ns) | i`.
    pub codes: &'a [u16],

    pub cols_u64: &'a [Vec<u64>],
    /// The 14 internal masks: `[m_G, m_Z, m_col[0..12]]`.
    pub masks: &'a [E3F],
    /// The 15 RTIE leaf masks `m_leaf[0..15]`.
    pub leaf_masks: &'a [E3F],
    /// `H_tie` round mask polynomials (`nd + ns` rounds).
    pub h_tie: &'a [Vec<E3F>],
    /// `H_bind` round mask polynomials (`ns` rounds).
    pub h_bind: &'a [Vec<E3F>],
    /// Layer range-batch leaf claim input (must be `LeafInput::Masked` at exact `0xF6`).
    pub leaf: &'a LeafInput,
}

pub struct ModeTGpuOut {
    pub cert: N3ModeTCert,
    /// The 11 new Mode T columns (`A1..=A_sq`, `11 * 2^ns` u64 words) on device in `Class::Secret`.
    pub cols_11_dev: SecSlice,
    /// `U_T` sum-check point `rho_n3` (`nd + ns` coordinates) for `SinkG` `Y_rho` pushforward.
    pub rho_n3: Vec<E3F>,
    /// `lambda_1, lambda_2` of `U_T` (`T_LAMBDA`): the public weights of the `SinkG` claim.
    pub lam: [E3F; 2],
    /// Peak transient device memory allocated by this Mode T GPU proof in bytes (C4-MEM telemetry).
    pub peak_device_bytes: usize,
}

impl ModeTGpuOut {
    /// Explicitly scrub the retained `Class::Secret` device columns.
    pub fn scrub_now(&mut self) -> Res<()> {
        self.cols_11_dev
            .scrub_now()
            .map_err(|e| format!("n3_mode_t_gpu: out cols_11 scrub: {e}"))
    }
}

/// Prove `U_T` (tie unit) purely on GPU with `ak3::Eng` + `ak3::Sc` + `ak3_msc::{MaskedLoop, TailTables}`.
#[allow(clippy::too_many_arguments)]
fn prove_tie_gpu<F: FsChain>(
    eng: &Eng,
    st: &N3ModeTStmt,
    codes: &[u16],
    cols_lsb_dev: &[SecSlice],
    m_g_sec: &SecSlice,
    m_z_sec: &SecSlice,
    h_tie: &[Vec<E3F>],
    tau: &[E3F],
    lam: &[E3F],
    tr: &mut F,
    peak_bytes: &mut usize,
) -> Res<(UnitProof, Vec<E3F>)> {
    if st.params.inp.fx != 21 || st.params.inp.f != 21 || st.params.sh != 23 || st.params.inp.sb_t != 66 {
        return Err("n3_mode_t_gpu: R-BF16 closed form requires fx=f=21, sh=23, sb_t=66".into());
    }
    if st.table.digest != production_mode_t_table()?.digest {
        return Err("n3_mode_t_gpu: table digest does not match production bf16 f=21 table".into());
    }
    let stream = eng.stream();
    let (nd, ns) = (st.nd(), st.ns());
    let n = nd + ns;
    let n_cols = 1usize << nd;
    let n_rows = 1usize << ns;
    let tie_sh = tie_shape(nd, ns);
    let degs = tie_sh.degs();

    // 1. Prepare MaskedLoop for U_T (mu_t absorbed BEFORE eps, D23 / S-3).
    let effs_host = flat_effs(h_tie);
    let effs_sec = SecSlice::from_host(&effs_host, stream).map_err(|e| format!("n3 tie effs: {e}"))?;
    let mut mloop = MaskedLoop::new(&degs, effs_sec, stream).map_err(|e| format!("n3 tie mloop: {e}"))?;
    let mu_t = from_e3(mloop.prep().map_err(|e| format!("n3 tie prep: {e}"))?)?;
    absorb_ext(tr, MSC_MU_T, &[mu_t]);
    let eps = E3F::challenge(tr, MSC_EPS);
    mloop.set_eps(to_e3(eps)).map_err(|e| format!("n3 tie eps: {e}"))?;

    // 2. Public eq(tau) (MSB-first and bit-reversed LSB-first) + device Z_lsb = 2^sh c0 + rem + l1 A1.
    let eq_tau_msb = eq_tab(tau);
    let mut eq_tau_lsb_w = vec![0u64; 3 * n_rows];
    for i in 0..n_rows {
        let e = to_e3(eq_tau_msb[i]);
        let dst = 3 * bitrev(i, ns);
        eq_tau_lsb_w[dst..dst + 3].copy_from_slice(&e);
    }
    let mut eq_tau_lsb =
        SecSlice::from_host(&eq_tau_lsb_w, stream).map_err(|e| format!("n3 tie eq_tau: {e}"))?;

    let mut z_lsb = SecSlice::zeroed_on(3 * n_rows, stream).map_err(|e| format!("n3 tie z_lsb: {e}"))?;
    let two_sh = to_e3(e3f_u(1u64 << st.params.sh));
    let l1_e3 = to_e3(lam[0]);
    eng.lincomb_into(
        &[
            (cols_lsb_dev[2].as_ptr(), two_sh),
            (cols_lsb_dev[3].as_ptr(), ONE),
            (cols_lsb_dev[1].as_ptr(), l1_e3),
        ],
        n_rows,
        z_lsb.as_mut_ptr(),
    )
    .map_err(|e| format!("n3 tie z_lsb lincomb: {e:?}"))?;

    // 3. Compute S_Z = sum_i eq(tau, i) * Z(i) and neg_sz = -S_Z purely on GPU in Class::Secret.
    let mut sz_sec = gpu_inner_product_secret(eng, eq_tau_lsb.as_ptr(), z_lsb.as_ptr(), n_rows, stream)?;
    let mut neg_sz_sec = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3 tie neg_sz: {e}"))?;
    eng.lincomb_into(&[(sz_sec.as_ptr(), to_e3(-E3F::one()))], 1, neg_sz_sec.as_mut_ptr())
        .map_err(|e| format!("n3 tie neg_sz lincomb: {e:?}"))?;
    sz_sec.scrub_now().map_err(|e| format!("n3 tie sz scrub: {e}"))?;

    let l2_e3 = to_e3(lam[1]);
    let mut m_lsb = SecSlice::zeroed_on(3 * n_cols, stream).map_err(|e| format!("n3 tie m_lsb: {e}"))?;
    const ROW_SLAB: usize = 32;
    let slab_rows = ROW_SLAB.min(n_rows);
    let mut slab_host = SecretVec::new(vec![0u64; 3 * slab_rows * n_cols]);
    let mut cur_bytes = 8 * (3 * n_rows * 2 + 3 * n_cols + 3 * slab_rows * n_cols);
    *peak_bytes = (*peak_bytes).max(cur_bytes);

    let mut i0 = 0usize;
    while i0 < n_rows {
        let k = slab_rows.min(n_rows - i0);
        slab_host[..3 * k * n_cols]
            .par_chunks_mut(3 * n_cols)
            .enumerate()
            .for_each(|(r, row_buf)| {
                let row_i = i0 + r;
                for c in 0..n_cols {
                    let code = codes[(c << ns) | row_i];
                    let dst = 3 * bitrev(c, nd);
                    let g = g_closed_ct(code, l1_e3, l2_e3);
                    row_buf[dst..dst + 3].copy_from_slice(&g);
                }
            });
        // Upload slab to Class::Secret device buffer and accumulate into m_lsb on GPU.
        let mut tmp_slab = SecSlice::from_host(&slab_host[..3 * k * n_cols], stream)
            .map_err(|e| format!("n3 tie row slab up: {e}"))?;
        let mut ptrs: Vec<*const u64> = Vec::with_capacity(k);
        let mut cs: Vec<u64> = Vec::with_capacity(3 * k);
        for r in 0..k {
            // SAFETY: `tmp_slab` holds `3 * k * n_cols` words.
            ptrs.push(unsafe { tmp_slab.as_ptr().add(3 * r * n_cols) });
            cs.extend_from_slice(&to_e3(eq_tau_msb[i0 + r]));
        }
        // SAFETY: `m_lsb` holds `3 * n_cols` words; `add = (i0 > 0)`.
        let rc = unsafe {
            ak3_ffi::zkml_1to1_ak3_lincomb(
                ptrs.as_ptr(),
                cs.as_ptr(),
                k as u32,
                n_cols as u64,
                i32::from(i0 > 0),
                m_lsb.as_mut_ptr(),
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("n3_mode_t_gpu: row slab lincomb rc={rc}"));
        }
        tmp_slab.scrub_now().map_err(|e| format!("n3 tie tmp_slab scrub: {e}"))?;
        i0 += k;
    }
    drop(slab_host);

    // 5. Phase 1 (`j = 0..nd`): fold column bits using `ak3::Sc(1, 2^nd)` + `MaskedLoop(base=2, off=-S_Z)`.
    let mut sc_col = Sc::new_uninit(eng, 1, n_cols).map_err(|e| format!("n3 tie sc_col: {e:?}"))?;
    d2d_copy(sc_col.slot(0), m_lsb.as_ptr(), 3 * n_cols, stream, "tie load m_lsb")?;
    m_lsb.scrub_now().map_err(|e| format!("n3 tie m_lsb scrub: {e}"))?;
    let prog_lin_host = encode_sc_prog(&[(E3F::one(), &[0])])?;
    let prog_lin = eng.upload(&prog_lin_host).map_err(|e| format!("n3 tie prog_lin: {e:?}"))?;
    let mut partials = SecSlice::zeroed_on(3 * MAX_BLOCKS * (ak3::DEG_MAX + 1), stream)
        .map_err(|e| format!("n3 tie partials: {e}"))?;
    let mut g_sec = SecSlice::zeroed_on(15, stream).map_err(|e| format!("n3 tie g_sec: {e}"))?;

    let mut msgs: Vec<Vec<E3F>> = Vec::with_capacity(n);
    let mut r_all: Vec<E3F> = Vec::with_capacity(n);

    for j in 0..nd {
        {
            #[cfg(test)]
            let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
            let rc = unsafe {
                ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                    sc_col.base(),
                    sc_col.len as u64,
                    1,
                    prog_lin.ptr(),
                    prog_lin_host.as_ptr(),
                    1,
                    2,
                    partials.as_mut_ptr(),
                    g_sec.as_mut_ptr(),
                    stream.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("n3_mode_t_gpu: tie col round {j} rc={rc}"));
            }
        }
        let hj_w = mloop
            .round(&mut g_sec, 2, Some(&neg_sz_sec))
            .map_err(|e| format!("n3 tie k_asm col {j}: {e}"))?;
        let msg = vec![from_e3(hj_w[0])?, from_e3(hj_w[2])?];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = E3F::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3 tie fold col {j}: {e}"))?;
        if j + 1 < nd {
            sc_col.fold(eng, to_e3(rj)).map_err(|e| format!("n3 tie sc_col fold {j}: {e:?}"))?;
        }
        msgs.push(msg);
        r_all.push(rj);
    }
    neg_sz_sec.scrub_now().map_err(|e| format!("n3 tie neg_sz scrub: {e}"))?;
    drop(sc_col);

    let eq_col_msb = eq_tab(&r_all[..nd]);
    let mut g_row_lsb =
        SecSlice::zeroed_on(3 * n_rows, stream).map_err(|e| format!("n3 tie g_row_lsb: {e}"))?;
    const COL_SLAB: usize = 32;
    let slab_cols = COL_SLAB.min(n_cols);
    let mut cslab_host = SecretVec::new(vec![0u64; 3 * slab_cols * n_rows]);
    cur_bytes = 8 * (3 * n_rows * 3 + 3 * slab_cols * n_rows);
    *peak_bytes = (*peak_bytes).max(cur_bytes);

    let mut c0 = 0usize;
    while c0 < n_cols {
        let k = slab_cols.min(n_cols - c0);
        cslab_host[..3 * k * n_rows]
            .par_chunks_mut(3 * n_rows)
            .enumerate()
            .for_each(|(s, col_buf)| {
                let col_c = c0 + s;
                let col_off = col_c << ns;
                for i in 0..n_rows {
                    let code = codes[col_off | i];
                    let dst = 3 * bitrev(i, ns);
                    let g = g_closed_ct(code, l1_e3, l2_e3);
                    col_buf[dst..dst + 3].copy_from_slice(&g);
                }
            });
        let mut tmp_cslab = SecSlice::from_host(&cslab_host[..3 * k * n_rows], stream)
            .map_err(|e| format!("n3 tie cslab up: {e}"))?;
        let mut ptrs: Vec<*const u64> = Vec::with_capacity(k);
        let mut cs: Vec<u64> = Vec::with_capacity(3 * k);
        for s in 0..k {
            // SAFETY: `tmp_cslab` holds `3 * k * n_rows` words.
            ptrs.push(unsafe { tmp_cslab.as_ptr().add(3 * s * n_rows) });
            cs.extend_from_slice(&to_e3(eq_col_msb[c0 + s]));
        }
        let rc = unsafe {
            ak3_ffi::zkml_1to1_ak3_lincomb(
                ptrs.as_ptr(),
                cs.as_ptr(),
                k as u32,
                n_rows as u64,
                i32::from(c0 > 0),
                g_row_lsb.as_mut_ptr(),
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("n3_mode_t_gpu: col slab lincomb rc={rc}"));
        }
        tmp_cslab.scrub_now().map_err(|e| format!("n3 tie tmp_cslab scrub: {e}"))?;
        c0 += k;
    }
    drop(cslab_host);

    // 7. Phase 2 (`j = nd .. n - 2`): unraised row rounds on `ak3::Sc(3, 2^ns)`.
    let inv_nd = pow2_inv(nd);
    let mut sc_row = Sc::new_uninit(eng, 3, n_rows).map_err(|e| format!("n3 tie sc_row: {e:?}"))?;
    d2d_copy(sc_row.slot(0), eq_tau_lsb.as_ptr(), 3 * n_rows, stream, "tie load eq_tau")?;
    d2d_copy(sc_row.slot(1), g_row_lsb.as_ptr(), 3 * n_rows, stream, "tie load g_row")?;
    d2d_copy(sc_row.slot(2), z_lsb.as_ptr(), 3 * n_rows, stream, "tie load z_lsb")?;
    eq_tau_lsb.scrub_now().map_err(|e| format!("n3 tie eq_tau scrub: {e}"))?;
    g_row_lsb.scrub_now().map_err(|e| format!("n3 tie g_row scrub: {e}"))?;
    z_lsb.scrub_now().map_err(|e| format!("n3 tie z_lsb scrub: {e}"))?;

    let prog_row_host = encode_sc_prog(&[(E3F::one(), &[0, 1]), (-inv_nd, &[0, 2])])?;
    let prog_row = eng.upload(&prog_row_host).map_err(|e| format!("n3 tie prog_row: {e:?}"))?;

    for j in nd..(n - 2) {
        {
            #[cfg(test)]
            let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
            let rc = unsafe {
                ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                    sc_row.base(),
                    sc_row.len as u64,
                    3,
                    prog_row.ptr(),
                    prog_row_host.as_ptr(),
                    2,
                    2,
                    partials.as_mut_ptr(),
                    g_sec.as_mut_ptr(),
                    stream.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("n3_mode_t_gpu: tie row round {j} rc={rc}"));
            }
        }
        let hj_w = mloop
            .round(&mut g_sec, 2, None)
            .map_err(|e| format!("n3 tie k_asm row {j}: {e}"))?;
        let msg = vec![from_e3(hj_w[0])?, from_e3(hj_w[2])?];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = E3F::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3 tie fold row {j}: {e}"))?;
        sc_row.fold(eng, to_e3(rj)).map_err(|e| format!("n3 tie sc_row fold {j}: {e:?}"))?;
        msgs.push(msg);
        r_all.push(rj);
    }
    partials.scrub_now().map_err(|e| format!("n3 tie partials scrub: {e}"))?;

    // 8. Phase 3 (`j = n - 2, n - 1`): last 2 raised degree-3 rounds in `TailTables(7, 4)`.
    if sc_row.len != 4 {
        return Err(format!("n3_mode_t_gpu: expected sc_row.len == 4 before tail, got {}", sc_row.len));
    }
    let mut tt = TailTables::new(7, 4, stream).map_err(|e| format!("n3 tie tt: {e}"))?;
    for slot in 0..3 {
        let mut tmp = SecSlice::zeroed_on(12, stream).map_err(|e| format!("n3 tie tmp4: {e}"))?;
        d2d_copy(tmp.as_mut_ptr(), sc_row.slot(slot), 12, stream, "tie sc->tt")?;
        tt.load_slot_dev(slot, &tmp).map_err(|e| format!("n3 tie tt load {slot}: {e}"))?;
        tmp.scrub_now().map_err(|e| format!("n3 tie tmp4 scrub: {e}"))?;
    }
    drop(sc_row);
    tt.bcast_slot(3, m_g_sec).map_err(|e| format!("n3 tie bcast mg: {e}"))?;
    tt.bcast_slot(4, m_z_sec).map_err(|e| format!("n3 tie bcast mz: {e}"))?;
    load_sx_s1x(&mut tt, 5, 6, stream)?;

    // Round n - 2: G raised by m_G * SX * S1X (deg 3).
    let prog_n2 = TailProg::new(
        7,
        &[
            (ONE, vec![0, 1]),
            (ONE, vec![0, 3, 5, 6]),
            (to_e3(-inv_nd), vec![0, 2]),
        ],
    )
    .map_err(|e| format!("n3 tie prog n-2: {e}"))?;
    tt.eval(&prog_n2, 4, &mut g_sec).map_err(|e| format!("n3 tie eval n-2: {e}"))?;
    let hj_n2 = mloop
        .round(&mut g_sec, 3, None)
        .map_err(|e| format!("n3 tie k_asm n-2: {e}"))?;
    let msg_n2 = vec![from_e3(hj_n2[0])?, from_e3(hj_n2[2])?, from_e3(hj_n2[3])?];
    absorb_ext(tr, SC_ROUND, &msg_n2);
    let r_n2 = E3F::challenge(tr, SC_CH);
    mloop.fold(to_e3(r_n2)).map_err(|e| format!("n3 tie fold n-2: {e}"))?;
    tt.fold(to_e3(r_n2)).map_err(|e| format!("n3 tie tt fold n-2: {e}"))?;
    msgs.push(msg_n2);
    r_all.push(r_n2);

    // Round n - 1: G shifted by kappa(r_n2) * m_G, Z raised by m_Z * SX * S1X (deg 3).
    load_sx_s1x(&mut tt, 5, 6, stream)?;
    let kap_n2 = kappa(r_n2);
    let prog_n1 = TailProg::new(
        7,
        &[
            (ONE, vec![0, 1]),
            (to_e3(kap_n2), vec![0, 3]),
            (to_e3(-inv_nd), vec![0, 2]),
            (to_e3(-inv_nd), vec![0, 4, 5, 6]),
        ],
    )
    .map_err(|e| format!("n3 tie prog n-1: {e}"))?;
    tt.eval(&prog_n1, 4, &mut g_sec).map_err(|e| format!("n3 tie eval n-1: {e}"))?;
    let hj_n1 = mloop
        .round(&mut g_sec, 3, None)
        .map_err(|e| format!("n3 tie k_asm n-1: {e}"))?;
    let msg_n1 = vec![from_e3(hj_n1[0])?, from_e3(hj_n1[2])?, from_e3(hj_n1[3])?];
    absorb_ext(tr, SC_ROUND, &msg_n1);
    let r_n1 = E3F::challenge(tr, SC_CH);
    mloop.fold(to_e3(r_n1)).map_err(|e| format!("n3 tie fold n-1: {e}"))?;
    tt.fold(to_e3(r_n1)).map_err(|e| format!("n3 tie tt fold n-1: {e}"))?;
    msgs.push(msg_n1);
    r_all.push(r_n1);

    // Public masked finals via K-SUM atom_final (zero Secret D2H).
    let mut pub_ag = PubBuf::zeroed_on(3, stream).map_err(|e| format!("n3 tie pub_ag: {e}"))?;
    let mut pub_az = PubBuf::zeroed_on(3, stream).map_err(|e| format!("n3 tie pub_az: {e}"))?;
    tt.atom_final(1, m_g_sec, to_e3(r_n2), &mut pub_ag)
        .map_err(|e| format!("n3 tie atom_final ag: {e}"))?;
    tt.atom_final(2, m_z_sec, to_e3(r_n1), &mut pub_az)
        .map_err(|e| format!("n3 tie atom_final az: {e}"))?;
    let ag_w = pub_ag.download(3).map_err(|e| format!("n3 tie dl ag: {e}"))?;
    let az_w = pub_az.download(3).map_err(|e| format!("n3 tie dl az: {e}"))?;
    let finals = vec![
        from_e3([ag_w[0], ag_w[1], ag_w[2]])?,
        from_e3([az_w[0], az_w[1], az_w[2]])?,
    ];
    absorb_ext(tr, SC_FINALS, &finals);

    g_sec.scrub_now().map_err(|e| format!("n3 tie g_sec scrub: {e}"))?;
    tt.finish().map_err(|e| format!("n3 tie tt finish: {e}"))?;
    mloop.finish().map_err(|e| format!("n3 tie mloop finish: {e}"))?;
    Ok((UnitProof { mu_t: Some(mu_t), msgs, finals }, r_all))
}

/// Prove `U_B` (bind unit, `ns` raised degree-5 rounds) purely on GPU via chunked `TailTables(17, 256)`
/// + `MaskedLoop(base=5, off=leaf_off_sec)` with zero Secret D2H and zero `.cu` edits.
#[allow(clippy::too_many_arguments)]
fn prove_bind_gpu<F: FsChain>(
    eng: &Eng,
    st: &N3ModeTStmt,
    cols_lsb_dev: &[SecSlice],
    m_cols_dev: &[SecSlice],
    h_bind: &[Vec<E3F>],
    leaf: &BindLeaf<'_>,
    delta: &[E3F],
    tr: &mut F,
    peak_bytes: &mut usize,
) -> Res<UnitProof> {
    let stream = eng.stream();
    let ns = st.ns();
    let n_rows = 1usize << ns;
    let bind_sh = bind_shape(ns);
    let degs = bind_sh.degs();

    // 1. Prepare MaskedLoop for U_B (mu_t absorbed BEFORE eps).
    let effs_host = flat_effs(h_bind);
    let effs_sec = SecSlice::from_host(&effs_host, stream).map_err(|e| format!("n3 bind effs: {e}"))?;
    let mut mloop = MaskedLoop::new(&degs, effs_sec, stream).map_err(|e| format!("n3 bind mloop: {e}"))?;
    let mu_t = from_e3(mloop.prep().map_err(|e| format!("n3 bind prep: {e}"))?)?;
    absorb_ext(tr, MSC_MU_T, &[mu_t]);
    let eps = E3F::challenge(tr, MSC_EPS);
    mloop.set_eps(to_e3(eps)).map_err(|e| format!("n3 bind eps: {e}"))?;

    // 2. Compute GPU secret leaf offset `sum_t delta[t] * kappa_lambda[t] * m_leaf[t]` when Masked.
    let mut leaf_off_sec: Option<SecSlice> = match leaf {
        BindLeaf::Std { leaf: LeafInput::Clear { .. }, .. } => None,
        BindLeaf::Std { leaf: LeafInput::Masked { kappa_lambda, .. }, masks } => {
            let mut coefs = [E3F::zero(); NLEAF];
            for t in 0..NLEAF {
                coefs[t] = delta[t] * kappa_lambda[t];
            }
            Some(gpu_leaf_offset_secret(&coefs, masks, stream)?)
        }
        BindLeaf::Group { m_q, .. } => Some(gpu_group_offset_secret(eng, m_q, stream)?),
    };

    // 3. Precompute `m_col[0]^2` and `m_col[4]^2` purely on GPU in Class::Secret.
    let mut m_r_sq = gpu_square_secret(&m_cols_dev[0], stream)?;
    let mut m_s_sq = gpu_square_secret(&m_cols_dev[4], stream)?;
    let mut zero_scalar = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3 bind zero: {e}"))?;

    // 4. Initialize 13 mutable secret tables of length `n_rows` (slot 0 = eq(zeta), 1..=12 = cols).
    let zeta = leaf.zeta();
    if zeta.len() != ns {
        return Err(format!("n3_mode_t_gpu: U_B zeta has {} coordinates, ns {ns}", zeta.len()));
    }
    let eq_zeta_msb = eq_tab(zeta);
    let mut eq_zeta_lsb_w = vec![0u64; 3 * n_rows];
    for i in 0..n_rows {
        let e = to_e3(eq_zeta_msb[i]);
        let dst = 3 * bitrev(i, ns);
        eq_zeta_lsb_w[dst..dst + 3].copy_from_slice(&e);
    }
    let mut tabs: Vec<SecSlice> = Vec::with_capacity(13);
    tabs.push(SecSlice::from_host(&eq_zeta_lsb_w, stream).map_err(|e| format!("n3 bind eq_zeta: {e}"))?);
    for c in 0..NCOLS {
        let mut copy = SecSlice::zeroed_on(3 * n_rows, stream).map_err(|e| format!("n3 bind col {c}: {e}"))?;
        d2d_copy(copy.as_mut_ptr(), cols_lsb_dev[c].as_ptr(), 3 * n_rows, stream, "bind copy col")?;
        tabs.push(copy);
    }
    *peak_bytes = (*peak_bytes).max(8 * 13 * 3 * n_rows + 512 * 1024);

    let mut cur_len = n_rows;
    let mut msgs: Vec<Vec<E3F>> = Vec::with_capacity(ns);
    let mut r_all: Vec<E3F> = Vec::with_capacity(ns);
    let mut g_acc = SecSlice::zeroed_on(21, stream).map_err(|e| format!("n3 bind g_acc: {e}"))?;
    let mut g_chunk = SecSlice::zeroed_on(21, stream).map_err(|e| format!("n3 bind g_chunk: {e}"))?;
    let mut g_tmp = SecSlice::zeroed_on(21, stream).map_err(|e| format!("n3 bind g_tmp: {e}"))?;

    // 5a. Chunked TailTables phase for rounds with `cur_len > TAIL_L_MAX` (e.g. 4096, 2048, 1024, 512).
    let mut j = 0usize;
    while j < ns && cur_len > TAIL_L_MAX {
        let prog = build_bind_round_prog(&st.params, delta, j)?;
        let eval_d = prog.degree().max(5);
        let n_chunks = cur_len / TAIL_L_MAX;
        let mut tt = TailTables::new(17, TAIL_L_MAX, stream).map_err(|e| format!("n3 bind tt256: {e}"))?;
        let mut chunk_tmp = SecSlice::zeroed_on(3 * TAIL_L_MAX, stream)
            .map_err(|e| format!("n3 bind ctmp: {e}"))?;

        // Accumulate g_j(0..=5) over all 256-entry chunks purely on GPU.
        for c in 0..n_chunks {
            for s in 0..13 {
                // SAFETY: `tabs[s]` has `3 * cur_len` words and `c < cur_len / 256`.
                let src = unsafe { tabs[s].as_ptr().add(3 * c * TAIL_L_MAX) };
                d2d_copy(chunk_tmp.as_mut_ptr(), src, 3 * TAIL_L_MAX, stream, "bind chunk load")?;
                tt.load_slot_dev(s, &chunk_tmp).map_err(|e| format!("n3 bind tt load {s}: {e}"))?;
            }
            if j < NCOLS {
                tt.bcast_slot(13, &m_cols_dev[j]).map_err(|e| format!("n3 bind bcast m: {e}"))?;
            }
            if j == 0 {
                tt.bcast_slot(14, &m_r_sq).map_err(|e| format!("n3 bind bcast mr2: {e}"))?;
            } else if j == 4 {
                tt.bcast_slot(14, &m_s_sq).map_err(|e| format!("n3 bind bcast ms2: {e}"))?;
            }
            load_sx_s1x(&mut tt, 15, 16, stream)?;
            tt.eval(&prog, eval_d, &mut g_chunk).map_err(|e| format!("n3 bind eval j={j} c={c}: {e}"))?;
            if c == 0 {
                d2d_copy(g_acc.as_mut_ptr(), g_chunk.as_ptr(), 18, stream, "bind g_acc init")?;
            } else {
                eng.lincomb_into(
                    &[(g_acc.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                    6,
                    g_tmp.as_mut_ptr(),
                )
                .map_err(|e| format!("n3 bind g_acc add: {e:?}"))?;
                std::mem::swap(&mut g_acc, &mut g_tmp);
            }
        }

        // K-ASM -> public masked round message -> draw r_j -> K-SUM fold.
        let hj_w = mloop
            .round(&mut g_acc, 5, leaf_off_sec.as_ref())
            .map_err(|e| format!("n3 bind k_asm {j}: {e}"))?;
        let msg = vec![
            from_e3(hj_w[0])?,
            from_e3(hj_w[2])?,
            from_e3(hj_w[3])?,
            from_e3(hj_w[4])?,
            from_e3(hj_w[5])?,
        ];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = E3F::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3 bind mloop fold {j}: {e}"))?;
        msgs.push(msg);
        r_all.push(rj);

        // Fold every chunk from 256 -> 128 on GPU and shift raised column `1 + j` by `+ kappa(r_j) * m_j`.
        let next_len = cur_len / 2;
        let half_chunk = TAIL_L_MAX / 2;
        let mut next_tabs: Vec<SecSlice> = (0..13)
            .map(|_| SecSlice::zeroed_on(3 * next_len, stream))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("n3 bind next_tabs: {e}"))?;
        let kap_rj = to_e3(kappa(rj));
        let mut shift_tmp = SecSlice::zeroed_on(3 * half_chunk, stream)
            .map_err(|e| format!("n3 bind shift_tmp: {e}"))?;

        for c in 0..n_chunks {
            let mut ttf = TailTables::new(14, TAIL_L_MAX, stream)
                .map_err(|e| format!("n3 bind ttf: {e}"))?;
            for s in 0..13 {
                let src = unsafe { tabs[s].as_ptr().add(3 * c * TAIL_L_MAX) };
                d2d_copy(chunk_tmp.as_mut_ptr(), src, 3 * TAIL_L_MAX, stream, "bind fold load")?;
                ttf.load_slot_dev(s, &chunk_tmp).map_err(|e| format!("n3 bind ttf load {s}: {e}"))?;
            }
            if j < NCOLS {
                ttf.bcast_slot(13, &m_cols_dev[j]).map_err(|e| format!("n3 bind ttf bcast: {e}"))?;
            }
            ttf.fold(to_e3(rj)).map_err(|e| format!("n3 bind ttf fold: {e}"))?;
            for s in 0..13 {
                let dst = unsafe { next_tabs[s].as_mut_ptr().add(3 * c * half_chunk) };
                if j < NCOLS && s == 1 + j {
                    eng.lincomb_into(
                        &[(ttf.slot_ptr(s), ONE), (ttf.slot_ptr(13), kap_rj)],
                        half_chunk,
                        shift_tmp.as_mut_ptr(),
                    )
                    .map_err(|e| format!("n3 bind shift col {j}: {e:?}"))?;
                    d2d_copy(dst, shift_tmp.as_ptr(), 3 * half_chunk, stream, "bind store shifted")?;
                } else {
                    d2d_copy(dst, ttf.slot_ptr(s), 3 * half_chunk, stream, "bind store folded")?;
                }
            }
            ttf.finish().map_err(|e| format!("n3 bind ttf finish: {e}"))?;
        }
        shift_tmp.scrub_now().map_err(|e| format!("n3 bind shift_tmp scrub: {e}"))?;
        chunk_tmp.scrub_now().map_err(|e| format!("n3 bind chunk_tmp scrub: {e}"))?;
        tt.finish().map_err(|e| format!("n3 bind tt256 finish: {e}"))?;
        for t in &mut tabs {
            t.scrub_now().map_err(|e| format!("n3 bind old tab scrub: {e}"))?;
        }
        tabs = next_tabs;
        cur_len = next_len;
        j += 1;
    }

    // 5b. Single `TailTables(17, cur_len <= 256)` phase for all remaining rounds down to `len == 1`.
    let mut tt = TailTables::new(17, cur_len, stream).map_err(|e| format!("n3 bind tt_rem: {e}"))?;
    for s in 0..13 {
        tt.load_slot_dev(s, &tabs[s]).map_err(|e| format!("n3 bind tt_rem load {s}: {e}"))?;
    }
    for t in &mut tabs {
        t.scrub_now().map_err(|e| format!("n3 bind tabs scrub: {e}"))?;
    }
    tabs.clear();

    while j < ns {
        let prog = build_bind_round_prog(&st.params, delta, j)?;
        let eval_d = prog.degree().max(5);
        if j < NCOLS {
            tt.bcast_slot(13, &m_cols_dev[j]).map_err(|e| format!("n3 bind rem bcast m: {e}"))?;
        }
        if j == 0 {
            tt.bcast_slot(14, &m_r_sq).map_err(|e| format!("n3 bind rem bcast mr2: {e}"))?;
        } else if j == 4 {
            tt.bcast_slot(14, &m_s_sq).map_err(|e| format!("n3 bind rem bcast ms2: {e}"))?;
        }
        load_sx_s1x(&mut tt, 15, 16, stream)?;
        tt.eval(&prog, eval_d, &mut g_acc).map_err(|e| format!("n3 bind rem eval {j}: {e}"))?;
        let hj_w = mloop
            .round(&mut g_acc, 5, leaf_off_sec.as_ref())
            .map_err(|e| format!("n3 bind rem k_asm {j}: {e}"))?;
        let msg = vec![
            from_e3(hj_w[0])?,
            from_e3(hj_w[2])?,
            from_e3(hj_w[3])?,
            from_e3(hj_w[4])?,
            from_e3(hj_w[5])?,
        ];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = E3F::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3 bind rem mloop fold {j}: {e}"))?;
        tt.fold(to_e3(rj)).map_err(|e| format!("n3 bind rem tt fold {j}: {e}"))?;
        msgs.push(msg);
        r_all.push(rj);

        // Shift folded column `1 + j` by `+ kappa(r_j) * m_col[j]` on GPU if more rounds remain.
        if j < NCOLS && j + 1 < ns {
            let new_len = tt.len();
            let kap_rj = to_e3(kappa(rj));
            let mut shifted = SecSlice::zeroed_on(3 * new_len, stream)
                .map_err(|e| format!("n3 bind rem shift: {e}"))?;
            // Slot 13 still holds `m_col[j]` (constant across the fold, so folding preserved `m_col[j]`).
            eng.lincomb_into(
                &[(tt.slot_ptr(1 + j), ONE), (tt.slot_ptr(13), kap_rj)],
                new_len,
                shifted.as_mut_ptr(),
            )
            .map_err(|e| format!("n3 bind rem shift lincomb {j}: {e:?}"))?;
            tt.load_slot_dev(1 + j, &shifted)
                .map_err(|e| format!("n3 bind rem reload shifted {j}: {e}"))?;
            shifted.scrub_now().map_err(|e| format!("n3 bind rem shift scrub: {e}"))?;
        }
        j += 1;
    }

    let mut pub_fin = PubBuf::zeroed_on(3, stream).map_err(|e| format!("n3 bind pub_fin: {e}"))?;
    let mut finals = Vec::with_capacity(NCOLS);
    for col in 0..NCOLS {
        let m_arg = if col + 1 == ns { &m_cols_dev[col] } else { &zero_scalar };
        tt.atom_final(1 + col, m_arg, to_e3(r_all[col]), &mut pub_fin)
            .map_err(|e| format!("n3 bind atom_final col {col}: {e}"))?;
        let w = pub_fin.download(3).map_err(|e| format!("n3 bind dl fin {col}: {e}"))?;
        finals.push(from_e3([w[0], w[1], w[2]])?);
    }
    absorb_ext(tr, SC_FINALS, &finals);

    // Explicit device scrubs of every secret scratch buffer.
    if let Some(mut lo) = leaf_off_sec {
        lo.scrub_now().map_err(|e| format!("n3 bind loff scrub: {e}"))?;
    }
    m_r_sq.scrub_now().map_err(|e| format!("n3 bind mr2 scrub: {e}"))?;
    m_s_sq.scrub_now().map_err(|e| format!("n3 bind ms2 scrub: {e}"))?;
    zero_scalar.scrub_now().map_err(|e| format!("n3 bind zero scrub: {e}"))?;
    g_acc.scrub_now().map_err(|e| format!("n3 bind g_acc scrub: {e}"))?;
    g_chunk.scrub_now().map_err(|e| format!("n3 bind g_chunk scrub: {e}"))?;
    g_tmp.scrub_now().map_err(|e| format!("n3 bind g_tmp scrub: {e}"))?;
    tt.finish().map_err(|e| format!("n3 bind tt finish: {e}"))?;
    mloop.finish().map_err(|e| format!("n3 bind mloop finish: {e}"))?;

    Ok(UnitProof { mu_t: Some(mu_t), msgs, finals })
}

/// Input of the group form twin [`prove_n3_mode_t_group_gpu_on`] (R-RANGE-U): the leaf claim comes
/// from the RP group `G_N3`, so there is no RTIE leaf claim and no leaf mask.
pub struct ModeTGroupGpuInput<'a> {
    pub st: &'a N3ModeTStmt,
    pub codes: &'a [u16],
    pub cols_u64: &'a [Vec<u64>],
    pub masks: &'a [E3F],
    pub h_tie: &'a [Vec<E3F>],
    pub h_bind: &'a [Vec<E3F>],
}

/// The group form twin refused its input (byte off `0xF6`, leaf shape).
pub const NAME_N3T_GROUP_GPU: &str = "NAME_N3T_GROUP_GPU: Mode T group twin input refused";

/// The 11 new Mode T columns (`cols_u64[1..12]`, MSB order for the C2P_MAIN(15) CC-07 fill) in 1
/// `Class::Secret` `SecSlice` of `11 * 2^ns` words (H2D only).
pub fn upload_cols_11(cols_u64: &[Vec<u64>], ns: usize, stream: Stream) -> Res<SecSlice> {
    let n_rows = 1usize << ns;
    if cols_u64.len() != NCOLS || cols_u64.iter().any(|c| c.len() != n_rows) {
        return Err("n3_mode_t_gpu: cols_u64 shape mismatch".into());
    }
    let mut cols_11_host = SecretVec::new(vec![0u64; 11 * n_rows]);
    for c in 1..NCOLS {
        let base = (c - 1) * n_rows;
        cols_11_host[base..base + n_rows].copy_from_slice(&cols_u64[c]);
    }
    SecSlice::from_host(&cols_11_host, stream).map_err(|e| format!("n3 cols_11 upload: {e}"))
}

enum CoreLeaf<'a> {
    Std { leaf: &'a LeafInput, leaf_masks: &'a [E3F] },
    Group { g: &'a GroupLeaf, m_q: [E3F; 2] },
}

fn prove_mode_t_core<F: FsChain>(inp: &ModeTGroupGpuInput<'_>, cl: CoreLeaf<'_>, tr: &mut F) -> Res<ModeTGpuOut> {
    let st = inp.st;
    let (nd, ns) = (st.nd(), st.ns());
    let n_rows = 1usize << ns;
    if inp.codes.len() != (1usize << (nd + ns)) {
        return Err(format!("n3_mode_t_gpu: codes len {} != 2^({})", inp.codes.len(), nd + ns));
    }
    if inp.cols_u64.len() != NCOLS || inp.cols_u64.iter().any(|c| c.len() != n_rows) {
        return Err("n3_mode_t_gpu: cols_u64 shape mismatch".into());
    }
    let leaf_ok = match &cl {
        CoreLeaf::Std { leaf_masks, .. } => leaf_masks.len() == NLEAF,
        CoreLeaf::Group { .. } => true,
    };
    if inp.masks.len() != NMASK || !leaf_ok {
        return Err("n3_mode_t_gpu: masks/leaf_masks count mismatch".into());
    }
    if inp.h_tie.len() != nd + ns || inp.h_bind.len() != ns {
        return Err("n3_mode_t_gpu: H block round count mismatch".into());
    }

    let eng = Eng::new().map_err(|e| format!("n3_mode_t_gpu: Eng::new: {e:?}"))?;
    let stream = eng.stream();
    let mut peak_bytes = 0usize;

    let cols_11_dev = upload_cols_11(inp.cols_u64, ns, stream)?;

    // Upload all 12 columns in bit-reversed LSB-first order as `ext3` into `Class::Secret` `SecSlice`s.
    let mut cols_lsb_dev: Vec<SecSlice> = Vec::with_capacity(NCOLS);
    for c in 0..NCOLS {
        let mut w = SecretVec::new(vec![0u64; 3 * n_rows]);
        for i in 0..n_rows {
            w[3 * bitrev(i, ns)] = inp.cols_u64[c][i];
        }
        cols_lsb_dev.push(
            SecSlice::from_host(&w, stream).map_err(|e| format!("n3 col {c} lsb upload: {e}"))?,
        );
    }

    // Upload all 14 internal masks and the leaf side masks (15 RTIE leaf masks, or the 2 RP
    // `G_N3` child masks) into `Class::Secret` `SecSlice`s.
    let mut m_g_sec = sec_from_e3_scalar(inp.masks[0], stream)?;
    let mut m_z_sec = sec_from_e3_scalar(inp.masks[1], stream)?;
    let mut m_cols_dev: Vec<SecSlice> = (0..NCOLS)
        .map(|j| sec_from_e3_scalar(inp.masks[2 + j], stream))
        .collect::<Res<_>>()?;
    let mut leaf_masks_dev: Vec<SecSlice> = match &cl {
        CoreLeaf::Std { leaf_masks, .. } => leaf_masks.iter().map(|&m| sec_from_e3_scalar(m, stream)).collect::<Res<_>>()?,
        CoreLeaf::Group { m_q, .. } => m_q.iter().map(|&m| sec_from_e3_scalar(m, stream)).collect::<Res<_>>()?,
    };

    // Transcript sequence matches `verify_n3_mode_t_on` / `prove_n3_mode_t_on` (standard) or
    // `verify_n3_mode_t_group_on` / `prove_n3_mode_t_group_on` (group: `T_LEAF` before `T_STMT`).
    if let CoreLeaf::Group { g, .. } = &cl {
        absorb_group_leaf(tr, g);
    }
    tr.absorb(T_STMT, &st.digest());
    let tau = challenges::<E3F, _>(tr, T_TAU, ns);
    let lam = challenges::<E3F, _>(tr, T_LAMBDA, 2);

    let (p_tie, rho_n3) = prove_tie_gpu(
        &eng,
        st,
        inp.codes,
        &cols_lsb_dev,
        &m_g_sec,
        &m_z_sec,
        inp.h_tie,
        &tau,
        &lam,
        tr,
        &mut peak_bytes,
    )?;

    let mut delta = challenges::<E3F, _>(tr, T_DELTA, NDELTA);
    let bind_leaf = match &cl {
        CoreLeaf::Std { leaf, .. } => BindLeaf::Std { leaf, masks: &leaf_masks_dev },
        CoreLeaf::Group { g, .. } => {
            delta[..NLEAF].copy_from_slice(&g.w);
            BindLeaf::Group { zeta: &g.zeta, m_q: [(g.m_q[0].1, &leaf_masks_dev[0]), (g.m_q[1].1, &leaf_masks_dev[1])] }
        }
    };
    let p_bind = prove_bind_gpu(
        &eng,
        st,
        &cols_lsb_dev,
        &m_cols_dev,
        inp.h_bind,
        &bind_leaf,
        &delta,
        tr,
        &mut peak_bytes,
    )?;
    drop(bind_leaf);

    // Explicit device scrub of every transient Class::Secret buffer before returning.
    m_g_sec.scrub_now().map_err(|e| format!("n3 scrub m_g: {e}"))?;
    m_z_sec.scrub_now().map_err(|e| format!("n3 scrub m_z: {e}"))?;
    for c in &mut cols_lsb_dev {
        c.scrub_now().map_err(|e| format!("n3 scrub col_lsb: {e}"))?;
    }
    for m in &mut m_cols_dev {
        m.scrub_now().map_err(|e| format!("n3 scrub m_col: {e}"))?;
    }
    for m in &mut leaf_masks_dev {
        m.scrub_now().map_err(|e| format!("n3 scrub m_leaf: {e}"))?;
    }
    eng.check_scrubs().map_err(|e| format!("n3_mode_t_gpu: eng check_scrubs: {e:?}"))?;

    let cert = N3ModeTCert {
        byte: st.byte,
        layer: st.layer,
        slot: st.slot,
        ns,
        root: st.root,
        tie: p_tie,
        bind: p_bind,
    };
    Ok(ModeTGpuOut { cert, cols_11_dev, rho_n3, lam: [lam[0], lam[1]], peak_device_bytes: peak_bytes })
}

/// Prove Mode T N3 on layer `L - 1` purely on GPU on the caller's transcript chain `tr`
/// (matching `n3_mode_t::prove_n3_mode_t_on` byte-for-byte on `sm_90`).
pub fn prove_n3_mode_t_gpu_on<F: FsChain>(
    inp: &ModeTGpuInput<'_>,
    tr: &mut F,
) -> Res<ModeTGpuOut> {
    let core = ModeTGroupGpuInput {
        st: inp.st,
        codes: inp.codes,
        cols_u64: inp.cols_u64,
        masks: inp.masks,
        h_tie: inp.h_tie,
        h_bind: inp.h_bind,
    };
    prove_mode_t_core(&core, CoreLeaf::Std { leaf: inp.leaf, leaf_masks: inp.leaf_masks }, tr)
}

/// The group form of Mode T N3 (R-RANGE-U) on the GPU, on the layer-15 chain `tr` right after the
/// RP prologue (the verifier's `verify_n3_mode_t_group_on`): `T_LEAF` absorbs the RP `G_N3` leaf
/// `g` before `T_STMT`, `delta[..15] = g.w`, `zeta = g.zeta`, and the `U_B` leaf offset is
/// `-2^-ns (c_0 m_0 + c_1 m_1)` of the 2 RP child masks `m_q` (the homes of `g.m_q`, in order).
/// Exact `0xF6` only. Matches `n3_mode_t::prove_n3_mode_t_group_on` byte-for-byte on `sm_90`.
pub fn prove_n3_mode_t_group_gpu_on<F: FsChain>(
    inp: &ModeTGroupGpuInput<'_>,
    g: &GroupLeaf,
    m_q: [E3F; 2],
    tr: &mut F,
) -> Res<ModeTGpuOut> {
    if !mode_t_gpu_live(inp.st.byte) {
        return Err(format!("{NAME_N3T_GROUP_GPU}: byte {:#04x} is not exact 0xF6", inp.st.byte));
    }
    if g.w.len() != NLEAF || g.zeta.len() != inp.st.ns() {
        return Err(format!(
            "{NAME_N3T_GROUP_GPU}: group leaf has {} weights and {} zeta coordinates (need {NLEAF} and {})",
            g.w.len(),
            g.zeta.len(),
            inp.st.ns()
        ));
    }
    prove_mode_t_core(inp, CoreLeaf::Group { g, m_q }, tr)
}

/// Standalone GPU prove entry (creates `n3_mode_t_chain(st, leaf)` matching `prove_n3_mode_t`).
pub fn prove_n3_mode_t_gpu(inp: &ModeTGpuInput<'_>) -> Res<ModeTGpuOut> {
    let mut tr = zkml_reduction::fasr_next::n3_slot0::mode_t::n3_mode_t_chain(inp.st, inp.leaf);
    prove_n3_mode_t_gpu_on(inp, &mut tr)
}

// ---------------------------------------------------------------------------
// 0xF7 (CC-39a + CC-22) GPU Mode T v2 (per-layer X3/X2) and Oracle-6 x0 prover
// ---------------------------------------------------------------------------

/// Derive the 32-byte `0xF7` `O_end` Mode T / `x0` mask seed from the attempt `GpuSeed`
/// (space 0, `INST_N3T_SEED = 0x0005_0000`, counters `0..4`, 32 LE bytes in a scrubbed `SecretVec`).
pub fn oend_v7_mask_seed(seed: &crate::c2p_gpu::GpuSeed) -> Res<SecretVec<u8>> {
    let words = SecretVec::new(
        seed.msc_masks_in(0, INST_N3T_SEED, 0, 4)
            .map_err(|e| format!("{NAME_N3T_PROD_WIT}: oend v7 mask seed words: {e:?}"))?,
    );
    let mut out = SecretVec::new(vec![0u8; 32]);
    for (k, w) in words.iter().enumerate() {
        out[8 * k..8 * k + 8].copy_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

/// Derive a site-specific 32-byte `"fasr.zf.n3t.v2"` seed from `layer_seed` for `(X3 | X2)`,
/// keeping `X3` and `X2` mask randomness cryptographically disjoint on every layer.
pub fn site_v2_mask_seed(layer_seed: &[u8; 32], site: N3LayerSite) -> SecretVec<u8> {
    let tag: &[u8] = match site {
        N3LayerSite::X3 => b"fasr.zf.n3t.v2.site.x3",
        N3LayerSite::X2 => b"fasr.zf.n3t.v2.site.x2",
    };
    zkml_reduction::wipe::keyed_blake3_32(layer_seed, tag)
}

/// Derive the `0xF7` `OEND_V7_N3_U[logical_slot]` scalar mask `m_u` (`M_COL0_V2`) from `oend_seed`
/// under `(space = 0, inst = N3_V7_U_INST_SCAL, c = 3 * logical_slot + 0..3)`.
pub fn oend_v7_n3_u_scalar(oend_seed: &[u8; 32], logical_slot: usize) -> Res<Gl3> {
    if logical_slot >= OEND_V7_N3_U_COUNT {
        return Err(format!(
            "n3_mode_t_gpu: OEND_V7_N3_U logical_slot {logical_slot} >= {OEND_V7_N3_U_COUNT}"
        ));
    }
    let base = 3 * (logical_slot as u64);
    let mut w = SecretVec::new(vec![0u64; 3]);
    for t in 0..3usize {
        w[t] = mask_value_in(oend_seed, 0, N3_V7_U_INST_SCAL, base + t as u64);
    }
    from_e3([w[0], w[1], w[2]])
}

/// Scrubbed host masks for `U_T_x0` and `U_B_x0` derived deterministically from `oend_seed`,
/// matching `n3_fill::stage_oend_v7_from_seed` (`OE-X0SC` + `OEND_V7_N3_U[1]`) bit-for-bit.
pub struct X0ScMasks {
    pub m_x0_x: Gl3,
    pub m_x0_z: Gl3,
    pub m_cols: [Gl3; NCOLS_X0],
    pub h_tie: Vec<Vec<Gl3>>,
    pub h_bind: Vec<Vec<Gl3>>,
}

impl Drop for X0ScMasks {
    fn drop(&mut self) {
        // SAFETY: valid aligned `Gl3` fields scrubbed with volatile writes.
        unsafe {
            std::ptr::write_volatile(&mut self.m_x0_x, Gl3::zero());
            std::ptr::write_volatile(&mut self.m_x0_z, Gl3::zero());
        }
        zero_e3s(&mut self.m_cols);
        for row in self.h_tie.iter_mut().chain(self.h_bind.iter_mut()) {
            zero_e3s(row);
        }
    }
}

/// Derive all `OE-X0SC` and `OEND_V7_N3_U[1]` masks from `oend_seed` (`X0_SC_INST_UT`,
/// `X0_SC_INST_UB`, `X0_SC_INST_SCAL`, and `N3_V7_U_INST_SCAL` slot `1`).
pub fn derive_x0_sc_masks(oend_seed: &[u8; 32], nd: usize, ns: usize) -> Res<X0ScMasks> {
    if nd == 0 || nd > ND_PROD_V2 || !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) {
        return Err(format!("n3_mode_t_gpu: derive_x0_sc_masks bad dims nd={nd} ns={ns}"));
    }
    let draw_scal = |idx: u64| -> Res<Gl3> {
        let mut w = SecretVec::new(vec![0u64; 3]);
        for t in 0..3usize {
            w[t] = mask_value_in(oend_seed, 0, X0_SC_INST_SCAL, 3 * idx + t as u64);
        }
        from_e3([w[0], w[1], w[2]])
    };
    let m_x0_x = draw_scal(0)?;
    let m_x0_z = draw_scal(1)?;
    let mut m_cols = [Gl3::zero(); NCOLS_X0];
    m_cols[0] = oend_v7_n3_u_scalar(oend_seed, X0_LOGICAL_SLOT as usize)?;
    for c in 0..N_X0_COLS {
        m_cols[1 + c] = draw_scal(2 + c as u64)?;
    }
    let draw_polys = |inst: u32, degs: &[usize]| -> Res<Vec<Vec<Gl3>>> {
        let mut out = Vec::with_capacity(degs.len());
        let mut w = SecretVec::new(vec![0u64; 3]);
        for (j, &d) in degs.iter().enumerate() {
            let mut row = Vec::with_capacity(d + 1);
            for e in 0..=d {
                for t in 0..3usize {
                    let ctr = mask_counter(degs, j, e, t)?;
                    w[t] = mask_value_in(oend_seed, 0, inst, ctr);
                }
                row.push(from_e3([w[0], w[1], w[2]])?);
            }
            out.push(row);
        }
        Ok(out)
    };
    let tie_degs = tie_shape_x0(nd, ns).degs;
    let bind_degs = bind_shape_x0(ns).degs;
    let h_tie = draw_polys(X0_SC_INST_UT, &tie_degs)?;
    let h_bind = draw_polys(X0_SC_INST_UB, &bind_degs)?;
    Ok(X0ScMasks { m_x0_x, m_x0_z, m_cols, h_tie, h_bind })
}

/// Device-resident witness outputs for one `0xF7` per-layer BF16 site (`X3` or `X2`),
/// computed purely on GPU via `k_n3v2_bf16_sq_reduce` + `k_n3v2_row_witness` (0 host copies).
pub struct LayerSiteV2Witness {
    pub s_digs_dev: DevBuf<u64>,
    pub s_carries_dev: DevBuf<u64>,
    pub cols_107_dev: DevBuf<u64>,
    pub u_dev: DevBuf<u64>,
}

/// Output of `prove_n3_mode_t_v2_site_gpu_on`: public wire certificate, `SinkG` v2 inputs,
/// and `Class::Secret` device column buffers for `n3_fill` and `170`-tree `G_N3` staging.
pub struct ModeTV2GpuOut {
    pub cert: N3FinalProof,
    pub rho_n3: Vec<Gl3>,
    pub sink_lam: [Gl3; 5],
    pub sink_a_g: Gl3,
    pub sink_kappa_g: Gl3,
    pub m_g: Gl3,
    pub cols_107_dev: DevBuf<u64>,
    pub u_dev: DevBuf<u64>,
}

/// Output of `prove_n3_x0_sc_gpu_on`: `U_T_x0` + `U_B_x0` unit proofs with the transcript
/// positioned right at `T_X0_ALPHA17`, plus `Class::Secret` `cols_102_dev` and `u_dev`.
pub struct ModeTX0ScOut {
    pub tie: UnitProof,
    pub bind: UnitProof,
    pub cols_102_dev: DevBuf<u64>,
    pub u_dev: DevBuf<u64>,
}

struct SecDevGuard {
    buf: std::mem::ManuallyDrop<DevBuf<u64>>,
    stream: Stream,
}

impl SecDevGuard {
    fn new(buf: DevBuf<u64>, stream: Stream) -> Self {
        Self { buf: std::mem::ManuallyDrop::new(buf), stream }
    }
    fn zeroed_on(words: usize, stream: Stream, tag: &str) -> Res<Self> {
        let buf = DevBuf::<u64>::zeroed_on(words, Class::Secret, stream)
            .map_err(|e| format!("{tag}: {e:?}"))?;
        Ok(Self::new(buf, stream))
    }
    fn upload_on(words: &[u64], stream: Stream, tag: &str) -> Res<Self> {
        let buf = DevBuf::<u64>::upload_on(words, Class::Secret, stream)
            .map_err(|e| format!("{tag}: {e:?}"))?;
        Ok(Self::new(buf, stream))
    }
    fn as_buf(&self) -> &DevBuf<u64> {
        &self.buf
    }
    fn as_buf_mut(&mut self) -> &mut DevBuf<u64> {
        &mut self.buf
    }
}

impl Drop for SecDevGuard {
    fn drop(&mut self) {
        let _ = self.stream.sync("n3_mode_t_gpu::SecDevGuard drop");
        // SAFETY: Drop runs once and self.buf is never accessed again.
        let buf = unsafe { std::mem::ManuallyDrop::take(&mut self.buf) };
        buf.drop_synced(true);
    }
}

/// Sync `stream` and scrub-free a `Class::Secret` `DevBuf<u64>` via `drop_synced(true)`.
pub fn scrub_secret_dev_buf(buf: DevBuf<u64>, stream: Stream) {
    let _ = stream.sync("n3_mode_t_gpu::scrub_secret_dev_buf");
    buf.drop_synced(true);
}

fn check_v2_err_flag(err_buf: &DevBuf<u32>, stream: Stream, what: &str) -> Res<()> {
    let bits = v2ffi::read_err_flag(err_buf, stream)?;
    if bits != 0 {
        return Err(format!(
            "n3_mode_t_gpu::{what}: constant-flow kernel refused input (err_flag={bits:#x})"
        ));
    }
    Ok(())
}

fn d2d_clone_secret(src: &DevBuf<u64>, words: usize, stream: Stream, tag: &str) -> Res<DevBuf<u64>> {
    if src.class() != Class::Secret || src.len() < words {
        return Err(format!(
            "n3_mode_t_gpu: {tag} source must be Class::Secret with >= {words} words (got {})",
            src.len()
        ));
    }
    let mut dst = DevBuf::<u64>::zeroed_on(words, Class::Secret, stream)
        .map_err(|e| format!("n3_mode_t_gpu: {tag} alloc: {e:?}"))?;
    d2d_copy(dst.ptr_mut(), src.ptr(), words, stream, tag)?;
    Ok(dst)
}

fn pack_e3_pub(vals: &[Gl3]) -> Vec<u64> {
    let mut out = Vec::with_capacity(3 * vals.len());
    for &v in vals {
        out.extend_from_slice(&to_e3(v));
    }
    out
}

pub fn compute_layer_site_v2_witness_gpu(
    codes_ptr: *const u16,
    ns: usize,
    nd: usize,
    stream: Stream,
) -> Res<LayerSiteV2Witness> {
    if codes_ptr.is_null() || !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) || nd == 0 || nd > ND_PROD_V2 {
        return Err(format!(
            "n3_mode_t_gpu::compute_layer_site_v2_witness_gpu: bad params ns={ns} nd={nd}"
        ));
    }
    let rows = 1usize << ns;
    let cols = 1usize << nd;
    let mut s_digs_dev = DevBuf::<u64>::zeroed_on(5 * rows, Class::Secret, stream)
        .map_err(|e| format!("n3_v2 wit s_digs alloc: {e:?}"))?;
    let mut s_carries_dev = DevBuf::<u64>::zeroed_on(4 * rows, Class::Secret, stream)
        .map_err(|e| format!("n3_v2 wit s_carries alloc: {e:?}"))?;
    let mut cols_107_dev = DevBuf::<u64>::zeroed_on(N_O1_COLS_V2 * rows, Class::Secret, stream)
        .map_err(|e| format!("n3_v2 wit cols_107 alloc: {e:?}"))?;
    let mut u_dev = DevBuf::<u64>::zeroed_on(rows, Class::Secret, stream)
        .map_err(|e| format!("n3_v2 wit u alloc: {e:?}"))?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)
        .map_err(|e| format!("n3_v2 wit err alloc: {e:?}"))?;

    // SAFETY: caller ensures `codes_ptr` points to `rows * cols` readable device BF16 `u16` codes on `stream`.
    unsafe {
        v2ffi::bf16_sq_reduce_ptr(
            codes_ptr,
            &mut s_digs_dev,
            Some(&mut s_carries_dev),
            &mut err_buf,
            rows as u32,
            cols as u32,
            stream,
        )?;
    }
    check_v2_err_flag(&err_buf, stream, "bf16_sq_reduce")?;

    v2ffi::row_witness(
        &s_digs_dev,
        Some(&s_carries_dev),
        Some(&mut cols_107_dev),
        Some(&mut u_dev),
        None,
        None,
        None,
        &mut err_buf,
        rows as u32,
        false,
        v2ffi::INV_2_14,
        stream,
    )?;
    check_v2_err_flag(&err_buf, stream, "row_witness_layer")?;

    Ok(LayerSiteV2Witness { s_digs_dev, s_carries_dev, cols_107_dev, u_dev })
}

pub fn precompute_x0_witness_gpu(
    x0_dev: &DevBuf<u64>,
    ns: usize,
    nd: usize,
    stream: Stream,
) -> Res<(DevBuf<u64>, DevBuf<u64>, DevBuf<u64>, DevBuf<u64>)> {
    if !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) || nd == 0 || nd > ND_PROD_V2 {
        return Err(format!(
            "n3_mode_t_gpu::precompute_x0_witness_gpu: bad dims ns={ns} nd={nd}"
        ));
    }
    let rows = 1usize << ns;
    let cols = 1usize << nd;
    if x0_dev.len() < rows * cols {
        return Err(format!(
            "n3_mode_t_gpu::precompute_x0_witness_gpu: x0_dev len {} < {}",
            x0_dev.len(),
            rows * cols
        ));
    }
    let mut s_digs_dev = SecDevGuard::zeroed_on(5 * rows, stream, "n3_x0 wit s_digs alloc")?;
    let mut cols_102_dev = DevBuf::<u64>::zeroed_on(N_X0_COLS * rows, Class::Secret, stream)
        .map_err(|e| format!("n3_x0 wit cols_102 alloc: {e:?}"))?;
    let mut u_dev = DevBuf::<u64>::zeroed_on(rows, Class::Secret, stream)
        .map_err(|e| format!("n3_x0 wit u alloc: {e:?}"))?;
    let mut lo_dev = DevBuf::<u64>::zeroed_on(rows, Class::Secret, stream)
        .map_err(|e| format!("n3_x0 wit lo alloc: {e:?}"))?;
    let mut hi_dev = DevBuf::<u64>::zeroed_on(rows, Class::Secret, stream)
        .map_err(|e| format!("n3_x0 wit hi alloc: {e:?}"))?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)
        .map_err(|e| format!("n3_x0 wit err alloc: {e:?}"))?;

    v2ffi::field_sq_reduce(
        x0_dev,
        s_digs_dev.as_buf_mut(),
        None,
        &mut err_buf,
        v2ffi::P2_SCALE_21,
        rows as u32,
        cols as u32,
        22,
        stream,
    )?;
    check_v2_err_flag(&err_buf, stream, "field_sq_reduce_x0")?;

    v2ffi::row_witness(
        s_digs_dev.as_buf(),
        None,
        Some(&mut cols_102_dev),
        Some(&mut u_dev),
        Some(&mut lo_dev),
        Some(&mut hi_dev),
        None,
        &mut err_buf,
        rows as u32,
        true,
        v2ffi::INV_2_14,
        stream,
    )?;
    check_v2_err_flag(&err_buf, stream, "row_witness_x0")?;
    drop(s_digs_dev);

    Ok((cols_102_dev, u_dev, lo_dev, hi_dev))
}

/// Build bit-reversed `ext3` `z_lsb` (`3 * 2^ns` words) purely on GPU from `u_dev` + `cols_dev`
/// via `k_n3v2_ub_init_e3` + `eng.lincomb_into` (0 host copies).
fn build_z_lsb_v2_dev(
    eng: &Eng,
    u_dev: &DevBuf<u64>,
    cols_dev: &DevBuf<u64>,
    ns: usize,
    is_x0: bool,
    lam: Option<&[Gl3; 5]>,
) -> Res<SecSlice> {
    let stream = eng.stream();
    let n_rows = 1usize << ns;
    let dummy_eq = DevBuf::<u64>::zeroed_on(3 * n_rows, Class::Work, stream)
        .map_err(|e| format!("n3_v2 z_lsb dummy_eq: {e:?}"))?;
    let mut tabs_e3 = SecDevGuard::zeroed_on(3 * v2ffi::N3V2_UB_ATOMS * n_rows, stream, "n3_v2 z_lsb tabs_e3")?;
    let mut eq_tmp = DevBuf::<u64>::zeroed_on(3 * n_rows, Class::Work, stream)
        .map_err(|e| format!("n3_v2 z_lsb eq_tmp: {e:?}"))?;
    v2ffi::ub_init_e3(u_dev, cols_dev, &dummy_eq, tabs_e3.as_buf_mut(), &mut eq_tmp, ns as u32, is_x0, stream)?;
    drop(dummy_eq);
    drop(eq_tmp);

    let mut z_lsb = SecSlice::zeroed_on(3 * n_rows, stream)
        .map_err(|e| format!("n3_v2 z_lsb alloc: {e}"))?;
    let b_e = e3f_u(RADIX_B);
    let atom_ptr = |a: usize| -> *const u64 {
        // SAFETY: `tabs_e3` holds `108 * 3 * n_rows` words and `a < 108`.
        unsafe { tabs_e3.as_buf().ptr().add(a * 3 * n_rows) }
    };
    if is_x0 {
        let b2 = b_e * b_e;
        let b3 = b2 * b_e;
        let parts = [
            (atom_ptr(7), ONE),
            (atom_ptr(8), to_e3(b_e)),
            (atom_ptr(9), to_e3(b2)),
            (atom_ptr(10), to_e3(b3)),
        ];
        eng.lincomb_into(&parts, n_rows, z_lsb.as_mut_ptr())
            .map_err(|e| format!("n3_x0 z_lsb lincomb: {e:?}"))?;
    } else {
        let lam = lam.ok_or_else(|| "n3_v2 z_lsb: missing lam5".to_string())?;
        let parts = [
            (atom_ptr(7), ONE),
            (atom_ptr(8), to_e3(lam[0])),
            (atom_ptr(9), to_e3(lam[1])),
            (atom_ptr(10), to_e3(lam[2])),
            (atom_ptr(11), to_e3(lam[3])),
            (atom_ptr(12), to_e3(b_e - lam[0])),
            (atom_ptr(13), to_e3(lam[0] * b_e - lam[1])),
            (atom_ptr(14), to_e3(lam[1] * b_e - lam[2])),
            (atom_ptr(15), to_e3(lam[2] * b_e - lam[3])),
        ];
        eng.lincomb_into(&parts, n_rows, z_lsb.as_mut_ptr())
            .map_err(|e| format!("n3_v2 z_lsb lincomb: {e:?}"))?;
    }
    drop(tabs_e3);
    Ok(z_lsb)
}

/// Prove `U_T` v2 for one BF16 layer site (`X3` or `X2`) purely on GPU via `k_n3v2_ut_bf16_contract`
/// + `ak3::Sc` + `ak3_msc::{TailTables, MaskedLoop}` (0 Secret D2H).
#[allow(clippy::too_many_arguments)]
fn prove_tie_v2_gpu<F: FsChain>(
    eng: &Eng,
    nd: usize,
    ns: usize,
    codes_ptr: *const u16,
    u_dev: &DevBuf<u64>,
    cols_107_dev: &DevBuf<u64>,
    m_g_sec: &SecSlice,
    m_z_sec: &SecSlice,
    h_tie: &[Vec<Gl3>],
    tau: &[Gl3],
    lam: &[Gl3; 5],
    tr: &mut F,
) -> Res<(UnitProof, Vec<Gl3>)> {
    let stream = eng.stream();
    let n = nd + ns;
    let n_cols = 1usize << nd;
    let n_rows = 1usize << ns;
    let tie_sh = tie_shape(nd, ns);
    let degs = tie_sh.degs();

    // 1. MaskedLoop prep (mu_t absorbed BEFORE eps).
    let effs_host = flat_effs(h_tie);
    let effs_sec = SecSlice::from_host(&effs_host, stream).map_err(|e| format!("n3_v2 tie effs: {e}"))?;
    let mut mloop = MaskedLoop::new(&degs, effs_sec, stream).map_err(|e| format!("n3_v2 tie mloop: {e}"))?;
    let mu_t = from_e3(mloop.prep().map_err(|e| format!("n3_v2 tie prep: {e}"))?)?;
    absorb_ext(tr, MSC_MU_T, &[mu_t]);
    let eps = Gl3::challenge(tr, MSC_EPS);
    mloop.set_eps(to_e3(eps)).map_err(|e| format!("n3_v2 tie eps: {e}"))?;

    // 2. Public eq(tau) (MSB + bit-reversed LSB) and device Z_lsb.
    let eq_tau_msb = eq_tab(tau);
    let eq_tau_msb_dev = DevBuf::<u64>::upload_on(&pack_e3_pub(&eq_tau_msb), Class::Work, stream)
        .map_err(|e| format!("n3_v2 tie eq_tau_msb up: {e:?}"))?;
    let lam5_dev = DevBuf::<u64>::upload_on(&pack_e3_pub(lam), Class::Work, stream)
        .map_err(|e| format!("n3_v2 tie lam5 up: {e:?}"))?;
    let mut eq_tau_lsb_w = vec![0u64; 3 * n_rows];
    for i in 0..n_rows {
        let e = to_e3(eq_tau_msb[i]);
        let dst = 3 * bitrev(i, ns);
        eq_tau_lsb_w[dst..dst + 3].copy_from_slice(&e);
    }
    let mut eq_tau_lsb = SecSlice::from_host(&eq_tau_lsb_w, stream)
        .map_err(|e| format!("n3_v2 tie eq_tau_lsb: {e}"))?;
    let mut z_lsb = build_z_lsb_v2_dev(eng, u_dev, cols_107_dev, ns, false, Some(lam))?;

    // 3. S_Z = sum_i eq(tau, i) * Z(i) and neg_sz = -S_Z purely on GPU.
    let mut sz_sec = gpu_inner_product_secret(eng, eq_tau_lsb.as_ptr(), z_lsb.as_ptr(), n_rows, stream)?;
    let mut neg_sz_sec = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3_v2 tie neg_sz: {e}"))?;
    eng.lincomb_into(&[(sz_sec.as_ptr(), to_e3(-Gl3::one()))], 1, neg_sz_sec.as_mut_ptr())
        .map_err(|e| format!("n3_v2 tie neg_sz lincomb: {e:?}"))?;
    sz_sec.scrub_now().map_err(|e| format!("n3_v2 tie sz scrub: {e}"))?;

    // 4. Phase 0 GPU BF16 contraction -> M_lsb[bitrev(c, nd)].
    let mut m_lsb_dev = SecDevGuard::zeroed_on(3 * n_cols, stream, "n3_v2 tie m_lsb alloc")?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)
        .map_err(|e| format!("n3_v2 tie err alloc: {e:?}"))?;
    // SAFETY: `codes_ptr` holds `n_rows * n_cols` BF16 u16 codes on `stream`.
    unsafe {
        v2ffi::ut_bf16_contract_ptr(
            codes_ptr,
            &eq_tau_msb_dev,
            &lam5_dev,
            m_lsb_dev.as_buf_mut(),
            &mut err_buf,
            nd as u32,
            ns as u32,
            0,
            stream,
        )?;
    }
    check_v2_err_flag(&err_buf, stream, "ut_bf16_contract_phase0")?;
    drop(eq_tau_msb_dev);

    // 5. Phase 1 (`j = 0..nd`): fold column bits via `ak3::Sc(1, 2^nd)` + `MaskedLoop`.
    let mut sc_col = Sc::new_uninit(eng, 1, n_cols).map_err(|e| format!("n3_v2 tie sc_col: {e:?}"))?;
    d2d_copy(sc_col.slot(0), m_lsb_dev.as_buf().ptr(), 3 * n_cols, stream, "v2 tie load m_lsb")?;
    drop(m_lsb_dev);
    let prog_lin_host = encode_sc_prog(&[(Gl3::one(), &[0])])?;
    let prog_lin = eng.upload(&prog_lin_host).map_err(|e| format!("n3_v2 tie prog_lin: {e:?}"))?;
    let mut partials = SecSlice::zeroed_on(3 * MAX_BLOCKS * (ak3::DEG_MAX + 1), stream)
        .map_err(|e| format!("n3_v2 tie partials: {e}"))?;
    let mut g_sec = SecSlice::zeroed_on(15, stream).map_err(|e| format!("n3_v2 tie g_sec: {e}"))?;

    let mut msgs: Vec<Vec<Gl3>> = Vec::with_capacity(n);
    let mut r_all: Vec<Gl3> = Vec::with_capacity(n);

    for j in 0..nd {
        {
            #[cfg(test)]
            let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
            let rc = unsafe {
                ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                    sc_col.base(),
                    sc_col.len as u64,
                    1,
                    prog_lin.ptr(),
                    prog_lin_host.as_ptr(),
                    1,
                    2,
                    partials.as_mut_ptr(),
                    g_sec.as_mut_ptr(),
                    stream.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("n3_mode_t_gpu: v2 tie col round {j} rc={rc}"));
            }
        }
        let hj_w = mloop
            .round(&mut g_sec, 2, Some(&neg_sz_sec))
            .map_err(|e| format!("n3_v2 tie k_asm col {j}: {e}"))?;
        let msg = vec![from_e3(hj_w[0])?, from_e3(hj_w[2])?];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = Gl3::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3_v2 tie fold col {j}: {e}"))?;
        if j + 1 < nd {
            sc_col.fold(eng, to_e3(rj)).map_err(|e| format!("n3_v2 tie sc_col fold {j}: {e:?}"))?;
        }
        msgs.push(msg);
        r_all.push(rj);
    }
    neg_sz_sec.scrub_now().map_err(|e| format!("n3_v2 tie neg_sz scrub: {e}"))?;
    drop(sc_col);

    // 6. Phase 1->2 GPU BF16 contraction -> G_row_lsb[bitrev(i, ns)].
    let eq_col_msb = eq_tab(&r_all[..nd]);
    let eq_col_msb_dev = DevBuf::<u64>::upload_on(&pack_e3_pub(&eq_col_msb), Class::Work, stream)
        .map_err(|e| format!("n3_v2 tie eq_col_msb up: {e:?}"))?;
    let mut g_row_lsb_dev = SecDevGuard::zeroed_on(3 * n_rows, stream, "n3_v2 tie g_row_lsb alloc")?;
    unsafe {
        v2ffi::ut_bf16_contract_ptr(
            codes_ptr,
            &eq_col_msb_dev,
            &lam5_dev,
            g_row_lsb_dev.as_buf_mut(),
            &mut err_buf,
            nd as u32,
            ns as u32,
            1,
            stream,
        )?;
    }
    check_v2_err_flag(&err_buf, stream, "ut_bf16_contract_phase1")?;
    drop(eq_col_msb_dev);
    drop(lam5_dev);

    // 7. Phase 2 (`j = nd..n - 2`): unraised row rounds on `ak3::Sc(3, 2^ns)`.
    let inv_nd = pow2_inv(nd);
    let mut sc_row = Sc::new_uninit(eng, 3, n_rows).map_err(|e| format!("n3_v2 tie sc_row: {e:?}"))?;
    d2d_copy(sc_row.slot(0), eq_tau_lsb.as_ptr(), 3 * n_rows, stream, "v2 tie load eq_tau")?;
    d2d_copy(sc_row.slot(1), g_row_lsb_dev.as_buf().ptr(), 3 * n_rows, stream, "v2 tie load g_row")?;
    d2d_copy(sc_row.slot(2), z_lsb.as_ptr(), 3 * n_rows, stream, "v2 tie load z_lsb")?;
    drop(g_row_lsb_dev);
    eq_tau_lsb.scrub_now().map_err(|e| format!("n3_v2 tie eq_tau scrub: {e}"))?;
    z_lsb.scrub_now().map_err(|e| format!("n3_v2 tie z_lsb scrub: {e}"))?;

    let prog_row_host = encode_sc_prog(&[(Gl3::one(), &[0, 1]), (-inv_nd, &[0, 2])])?;
    let prog_row = eng.upload(&prog_row_host).map_err(|e| format!("n3_v2 tie prog_row: {e:?}"))?;

    for j in nd..(n - 2) {
        {
            #[cfg(test)]
            let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
            let rc = unsafe {
                ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                    sc_row.base(),
                    sc_row.len as u64,
                    3,
                    prog_row.ptr(),
                    prog_row_host.as_ptr(),
                    2,
                    2,
                    partials.as_mut_ptr(),
                    g_sec.as_mut_ptr(),
                    stream.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("n3_mode_t_gpu: v2 tie row round {j} rc={rc}"));
            }
        }
        let hj_w = mloop
            .round(&mut g_sec, 2, None)
            .map_err(|e| format!("n3_v2 tie k_asm row {j}: {e}"))?;
        let msg = vec![from_e3(hj_w[0])?, from_e3(hj_w[2])?];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = Gl3::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3_v2 tie fold row {j}: {e}"))?;
        sc_row.fold(eng, to_e3(rj)).map_err(|e| format!("n3_v2 tie sc_row fold {j}: {e:?}"))?;
        msgs.push(msg);
        r_all.push(rj);
    }
    partials.scrub_now().map_err(|e| format!("n3_v2 tie partials scrub: {e}"))?;

    // 8. Phase 3 (`j = n - 2, n - 1`): last 2 raised degree-3 rounds in `TailTables(7, 4)`.
    if sc_row.len != 4 {
        return Err(format!("n3_mode_t_gpu: v2 tie expected sc_row.len == 4, got {}", sc_row.len));
    }
    let mut tt = TailTables::new(7, 4, stream).map_err(|e| format!("n3_v2 tie tt: {e}"))?;
    for slot in 0..3 {
        let mut tmp = SecSlice::zeroed_on(12, stream).map_err(|e| format!("n3_v2 tie tmp4: {e}"))?;
        d2d_copy(tmp.as_mut_ptr(), sc_row.slot(slot), 12, stream, "v2 tie sc->tt")?;
        tt.load_slot_dev(slot, &tmp).map_err(|e| format!("n3_v2 tie tt load {slot}: {e}"))?;
        tmp.scrub_now().map_err(|e| format!("n3_v2 tie tmp4 scrub: {e}"))?;
    }
    drop(sc_row);
    tt.bcast_slot(3, m_g_sec).map_err(|e| format!("n3_v2 tie bcast mg: {e}"))?;
    tt.bcast_slot(4, m_z_sec).map_err(|e| format!("n3_v2 tie bcast mz: {e}"))?;
    load_sx_s1x(&mut tt, 5, 6, stream)?;

    // Round n - 2: G raised by m_G * SX * S1X (deg 3).
    let prog_n2 = TailProg::new(
        7,
        &[
            (ONE, vec![0, 1]),
            (ONE, vec![0, 3, 5, 6]),
            (to_e3(-inv_nd), vec![0, 2]),
        ],
    )
    .map_err(|e| format!("n3_v2 tie prog n-2: {e}"))?;
    tt.eval(&prog_n2, 4, &mut g_sec).map_err(|e| format!("n3_v2 tie eval n-2: {e}"))?;
    let hj_n2 = mloop.round(&mut g_sec, 3, None).map_err(|e| format!("n3_v2 tie k_asm n-2: {e}"))?;
    let msg_n2 = vec![from_e3(hj_n2[0])?, from_e3(hj_n2[2])?, from_e3(hj_n2[3])?];
    absorb_ext(tr, SC_ROUND, &msg_n2);
    let r_n2 = Gl3::challenge(tr, SC_CH);
    mloop.fold(to_e3(r_n2)).map_err(|e| format!("n3_v2 tie fold n-2: {e}"))?;
    tt.fold(to_e3(r_n2)).map_err(|e| format!("n3_v2 tie tt fold n-2: {e}"))?;
    msgs.push(msg_n2);
    r_all.push(r_n2);

    // Round n - 1: G shifted by kappa(r_n2) * m_G, Z raised by m_Z * SX * S1X (deg 3).
    load_sx_s1x(&mut tt, 5, 6, stream)?;
    let kap_n2 = kappa(r_n2);
    let prog_n1 = TailProg::new(
        7,
        &[
            (ONE, vec![0, 1]),
            (to_e3(kap_n2), vec![0, 3]),
            (to_e3(-inv_nd), vec![0, 2]),
            (to_e3(-inv_nd), vec![0, 4, 5, 6]),
        ],
    )
    .map_err(|e| format!("n3_v2 tie prog n-1: {e}"))?;
    tt.eval(&prog_n1, 4, &mut g_sec).map_err(|e| format!("n3_v2 tie eval n-1: {e}"))?;
    let hj_n1 = mloop.round(&mut g_sec, 3, None).map_err(|e| format!("n3_v2 tie k_asm n-1: {e}"))?;
    let msg_n1 = vec![from_e3(hj_n1[0])?, from_e3(hj_n1[2])?, from_e3(hj_n1[3])?];
    absorb_ext(tr, SC_ROUND, &msg_n1);
    let r_n1 = Gl3::challenge(tr, SC_CH);
    mloop.fold(to_e3(r_n1)).map_err(|e| format!("n3_v2 tie fold n-1: {e}"))?;
    tt.fold(to_e3(r_n1)).map_err(|e| format!("n3_v2 tie tt fold n-1: {e}"))?;
    msgs.push(msg_n1);
    r_all.push(r_n1);

    let mut pub_ag = PubBuf::zeroed_on(3, stream).map_err(|e| format!("n3_v2 tie pub_ag: {e}"))?;
    let mut pub_az = PubBuf::zeroed_on(3, stream).map_err(|e| format!("n3_v2 tie pub_az: {e}"))?;
    tt.atom_final(1, m_g_sec, to_e3(r_n2), &mut pub_ag)
        .map_err(|e| format!("n3_v2 tie atom_final ag: {e}"))?;
    tt.atom_final(2, m_z_sec, to_e3(r_n1), &mut pub_az)
        .map_err(|e| format!("n3_v2 tie atom_final az: {e}"))?;
    let ag_w = pub_ag.download(3).map_err(|e| format!("n3_v2 tie dl ag: {e}"))?;
    let az_w = pub_az.download(3).map_err(|e| format!("n3_v2 tie dl az: {e}"))?;
    let finals = vec![
        from_e3([ag_w[0], ag_w[1], ag_w[2]])?,
        from_e3([az_w[0], az_w[1], az_w[2]])?,
    ];
    absorb_ext(tr, SC_FINALS, &finals);

    g_sec.scrub_now().map_err(|e| format!("n3_v2 tie g_sec scrub: {e}"))?;
    tt.finish().map_err(|e| format!("n3_v2 tie tt finish: {e}"))?;
    mloop.finish().map_err(|e| format!("n3_v2 tie mloop finish: {e}"))?;
    Ok((UnitProof { mu_t: Some(mu_t), msgs, finals }, r_all))
}

/// Prove chromatic `U_B` v2 (`is_x0 = false`, 108 atoms) or `U_B_x0` (`is_x0 = true`, 103 atoms)
/// purely on GPU via `k_n3v2_ub_{init_e3,round,fold}` + `ak3_msc::MaskedLoop` (0 Secret D2H,
/// `leaf_off = None`).
#[allow(clippy::too_many_arguments)]
fn prove_bind_v2_gpu<F: FsChain>(
    ns: usize,
    is_x0: bool,
    u_dev: &DevBuf<u64>,
    cols_dev: &DevBuf<u64>,
    m_cols_108: &[Gl3; v2ffi::N3V2_UB_ATOMS],
    h_bind: &[Vec<Gl3>],
    zeta: &[Gl3],
    delta: &[Gl3; N_EQ_V2],
    tr: &mut F,
    stream: Stream,
) -> Res<UnitProof> {
    let n_rows = 1usize << ns;
    let bind_degs = if is_x0 {
        bind_shape_x0(ns).degs
    } else {
        bind_shape_v2(ns).degs_vec()
    };

    let effs_host = flat_effs(h_bind);
    let effs_sec = SecSlice::from_host(&effs_host, stream).map_err(|e| format!("n3_v2 bind effs: {e}"))?;
    let mut mloop = MaskedLoop::new(&bind_degs, effs_sec, stream).map_err(|e| format!("n3_v2 bind mloop: {e}"))?;
    let mu_t = from_e3(mloop.prep().map_err(|e| format!("n3_v2 bind prep: {e}"))?)?;
    absorb_ext(tr, MSC_MU_T, &[mu_t]);
    let eps = Gl3::challenge(tr, MSC_EPS);
    mloop.set_eps(to_e3(eps)).map_err(|e| format!("n3_v2 bind eps: {e}"))?;

    let eq_z_dev = DevBuf::<u64>::upload_on(&pack_e3_pub(&eq_tab(zeta)), Class::Work, stream)
        .map_err(|e| format!("n3_v2 bind eq_z up: {e:?}"))?;
    let m_host = flat_e3(m_cols_108);
    let m_dev = SecDevGuard::upload_on(&m_host, stream, "n3_v2 bind m_cols up")?;
    let delta_dev = DevBuf::<u64>::upload_on(&pack_e3_pub(delta), Class::Work, stream)
        .map_err(|e| format!("n3_v2 bind delta up: {e:?}"))?;

    let mut tabs_a = SecDevGuard::zeroed_on(3 * v2ffi::N3V2_UB_ATOMS * n_rows, stream, "n3_v2 bind tabs_a")?;
    let mut tabs_b = SecDevGuard::zeroed_on(3 * v2ffi::N3V2_UB_ATOMS * (n_rows / 2), stream, "n3_v2 bind tabs_b")?;
    let mut eq_a = SecDevGuard::zeroed_on(3 * n_rows, stream, "n3_v2 bind eq_a")?;
    let mut eq_b = SecDevGuard::zeroed_on(3 * (n_rows / 2), stream, "n3_v2 bind eq_b")?;
    let max_ub_blocks = v2ffi::ub_round_blocks(n_rows as u32) as usize;
    let mut partials = SecDevGuard::zeroed_on(3 * 6 * max_ub_blocks, stream, "n3_v2 bind partials")?;
    let mut g_sec = SecSlice::zeroed_on(18, stream).map_err(|e| format!("n3_v2 bind g_sec: {e}"))?;
    let mut finals_pub = PubBuf::zeroed_on(3 * v2ffi::N3V2_UB_ATOMS, stream)
        .map_err(|e| format!("n3_v2 bind finals_pub: {e}"))?;
    let mut eq_fin_pub = PubBuf::zeroed_on(3, stream)
        .map_err(|e| format!("n3_v2 bind eq_fin_pub: {e}"))?;

    v2ffi::ub_init_e3(
        u_dev,
        cols_dev,
        &eq_z_dev,
        tabs_a.as_buf_mut(),
        eq_a.as_buf_mut(),
        ns as u32,
        is_x0,
        stream,
    )?;
    drop(eq_z_dev);

    let mut cur_len = n_rows as u32;
    let mut cur_in_a = true;
    let mut msgs: Vec<Vec<Gl3>> = Vec::with_capacity(ns);

    for (j, &deg_usize) in bind_degs.iter().enumerate() {
        let deg = deg_usize as u32;
        let nb = {
            let (t_in, e_in) = if cur_in_a {
                (tabs_a.as_buf(), eq_a.as_buf())
            } else {
                (tabs_b.as_buf(), eq_b.as_buf())
            };
            v2ffi::ub_round(
                t_in,
                e_in,
                m_dev.as_buf(),
                &delta_dev,
                partials.as_buf_mut(),
                cur_len,
                j as u32,
                deg,
                stream,
            )?
        };
        let rc = unsafe {
            v2ffi::zkml_1to1_n3v2_reduce_partials(
                partials.as_buf().ptr(),
                g_sec.as_mut_ptr(),
                nb,
                deg + 1,
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("n3_mode_t_gpu: v2 bind reduce_partials round {j} rc={rc}"));
        }
        let hj = mloop
            .round(&mut g_sec, deg_usize, None)
            .map_err(|e| format!("n3_v2 bind mloop round {j}: {e}"))?;
        let mut msg = Vec::with_capacity(deg_usize);
        msg.push(from_e3(hj[0])?);
        for k in 2..=deg_usize {
            msg.push(from_e3(hj[k])?);
        }
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = Gl3::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3_v2 bind mloop fold {j}: {e}"))?;
        let rw = to_e3(rj);
        if j + 1 == ns {
            let (t_in, e_in) = if cur_in_a {
                (tabs_a.as_buf(), eq_a.as_buf())
            } else {
                (tabs_b.as_buf(), eq_b.as_buf())
            };
            let rc = unsafe {
                v2ffi::zkml_1to1_n3v2_ub_fold(
                    t_in.ptr(),
                    e_in.ptr(),
                    m_dev.as_buf().ptr(),
                    finals_pub.as_mut_ptr(),
                    eq_fin_pub.as_mut_ptr(),
                    rw[0],
                    rw[1],
                    rw[2],
                    cur_len,
                    j as u32,
                    stream.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("n3_mode_t_gpu: v2 bind final ub_fold rc={rc}"));
            }
        } else if cur_in_a {
            v2ffi::ub_fold(
                tabs_a.as_buf(),
                eq_a.as_buf(),
                m_dev.as_buf(),
                tabs_b.as_buf_mut(),
                eq_b.as_buf_mut(),
                rw,
                cur_len,
                j as u32,
                stream,
            )?;
        } else {
            v2ffi::ub_fold(
                tabs_b.as_buf(),
                eq_b.as_buf(),
                m_dev.as_buf(),
                tabs_a.as_buf_mut(),
                eq_a.as_buf_mut(),
                rw,
                cur_len,
                j as u32,
                stream,
            )?;
        }
        msgs.push(msg);
        cur_in_a = !cur_in_a;
        cur_len >>= 1;
    }

    let fin_w = finals_pub
        .download(3 * v2ffi::N3V2_UB_ATOMS)
        .map_err(|e| format!("n3_v2 bind dl finals: {e}"))?;
    let finals: Vec<Gl3> = if is_x0 {
        let mut out = Vec::with_capacity(NCOLS_X0);
        out.push(from_e3([fin_w[0], fin_w[1], fin_w[2]])?);
        for &v2_col in &X0_COL_TO_V2_COL {
            let a = 1 + v2_col;
            out.push(from_e3([fin_w[3 * a], fin_w[3 * a + 1], fin_w[3 * a + 2]])?);
        }
        out
    } else {
        (0..NCOLS_V2)
            .map(|a| from_e3([fin_w[3 * a], fin_w[3 * a + 1], fin_w[3 * a + 2]]))
            .collect::<Res<_>>()?
    };
    absorb_ext(tr, SC_FINALS, &finals);

    g_sec.scrub_now().map_err(|e| format!("n3_v2 bind g_sec scrub: {e}"))?;
    mloop.finish().map_err(|e| format!("n3_v2 bind mloop finish: {e}"))?;
    drop(tabs_a);
    drop(tabs_b);
    drop(eq_a);
    drop(eq_b);
    drop(partials);
    drop(m_dev);
    drop(delta_dev);

    Ok(UnitProof { mu_t: Some(mu_t), msgs, finals })
}

/// Prove `U_T_x0` (`tie_shape_x0(nd, ns)`) purely on GPU via `k_n3v2_ut_x0_col_{round,fold}`
/// (`p2_scale = P2_SCALE_21`), `ak3::Sc`, and `ak3_msc::{TailTables, MaskedLoop}` (0 Secret D2H).
#[allow(clippy::too_many_arguments)]
fn prove_tie_x0_gpu<F: FsChain>(
    eng: &Eng,
    nd: usize,
    ns: usize,
    x0_dev: &DevBuf<u64>,
    u_dev: &DevBuf<u64>,
    cols_102_dev: &DevBuf<u64>,
    m_x0_x_sec: &SecSlice,
    m_x0_z_sec: &SecSlice,
    h_tie: &[Vec<Gl3>],
    tau: &[Gl3],
    tr: &mut F,
) -> Res<UnitProof> {
    let stream = eng.stream();
    let n = nd + ns;
    let n_cols = 1usize << nd;
    let n_rows = 1usize << ns;
    let tie_sh = tie_shape_x0(nd, ns);
    let degs = tie_sh.degs;

    let effs_host = flat_effs(h_tie);
    let effs_sec = SecSlice::from_host(&effs_host, stream).map_err(|e| format!("n3_x0 tie effs: {e}"))?;
    let mut mloop = MaskedLoop::new(&degs, effs_sec, stream).map_err(|e| format!("n3_x0 tie mloop: {e}"))?;
    let mu_t = from_e3(mloop.prep().map_err(|e| format!("n3_x0 tie prep: {e}"))?)?;
    absorb_ext(tr, MSC_MU_T, &[mu_t]);
    let eps = Gl3::challenge(tr, MSC_EPS);
    mloop.set_eps(to_e3(eps)).map_err(|e| format!("n3_x0 tie eps: {e}"))?;

    let eq_tau_msb = eq_tab(tau);
    let eq_tau_msb_dev = DevBuf::<u64>::upload_on(&pack_e3_pub(&eq_tau_msb), Class::Work, stream)
        .map_err(|e| format!("n3_x0 tie eq_tau_msb up: {e:?}"))?;
    let mut eq_tau_lsb_w = vec![0u64; 3 * n_rows];
    for i in 0..n_rows {
        let e = to_e3(eq_tau_msb[i]);
        let dst = 3 * bitrev(i, ns);
        eq_tau_lsb_w[dst..dst + 3].copy_from_slice(&e);
    }
    let mut eq_tau_lsb = SecSlice::from_host(&eq_tau_lsb_w, stream)
        .map_err(|e| format!("n3_x0 tie eq_tau_lsb: {e}"))?;
    let mut z_lsb = build_z_lsb_v2_dev(eng, u_dev, cols_102_dev, ns, true, None)?;

    let mut sz_sec = gpu_inner_product_secret(eng, eq_tau_lsb.as_ptr(), z_lsb.as_ptr(), n_rows, stream)?;
    let mut neg_sz_sec = SecSlice::zeroed_on(3, stream).map_err(|e| format!("n3_x0 tie neg_sz: {e}"))?;
    eng.lincomb_into(&[(sz_sec.as_ptr(), to_e3(-Gl3::one()))], 1, neg_sz_sec.as_mut_ptr())
        .map_err(|e| format!("n3_x0 tie neg_sz lincomb: {e:?}"))?;
    sz_sec.scrub_now().map_err(|e| format!("n3_x0 tie sz scrub: {e}"))?;

    // Phase 1 (`j = 0..nd`): quadratic column rounds (`p2_scale = P2_SCALE_21` on base u64 round 0).
    let max_b = v2ffi::ut_x0_col_round_blocks(n_rows as u32, n_cols as u32) as usize;
    let mut x0_partials = SecDevGuard::zeroed_on(9 * max_b, stream, "n3_x0 tie partials")?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)
        .map_err(|e| format!("n3_x0 tie err: {e:?}"))?;
    let mut x0_e3_a = SecDevGuard::zeroed_on(3 * n_rows * (n_cols / 2), stream, "n3_x0 tie x0_e3_a")?;
    let mut x0_e3_b = SecDevGuard::zeroed_on(3 * n_rows * (n_cols / 4).max(1), stream, "n3_x0 tie x0_e3_b")?;
    let mut g_sec = SecSlice::zeroed_on(21, stream).map_err(|e| format!("n3_x0 tie g_sec: {e}"))?;

    let mut msgs: Vec<Vec<Gl3>> = Vec::with_capacity(n);
    let mut cur_cols = n_cols as u32;
    let mut in_a = true;

    for j in 0..nd {
        let is_base = j == 0;
        let nb = if is_base {
            v2ffi::ut_x0_col_round(
                x0_dev,
                &eq_tau_msb_dev,
                x0_partials.as_buf_mut(),
                &mut err_buf,
                v2ffi::P2_SCALE_21,
                n_rows as u32,
                cur_cols,
                true,
                stream,
            )?
        } else {
            let src = if in_a { x0_e3_a.as_buf() } else { x0_e3_b.as_buf() };
            v2ffi::ut_x0_col_round(
                src,
                &eq_tau_msb_dev,
                x0_partials.as_buf_mut(),
                &mut err_buf,
                1,
                n_rows as u32,
                cur_cols,
                false,
                stream,
            )?
        };
        if is_base {
            check_v2_err_flag(&err_buf, stream, "ut_x0_col_round")?;
        }
        let rc = unsafe {
            v2ffi::zkml_1to1_n3v2_reduce_partials(
                x0_partials.as_buf().ptr(),
                g_sec.as_mut_ptr(),
                nb,
                3,
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("n3_mode_t_gpu: x0 tie col reduce_partials {j} rc={rc}"));
        }
        let hj = mloop
            .round(&mut g_sec, 2, Some(&neg_sz_sec))
            .map_err(|e| format!("n3_x0 tie col mloop {j}: {e}"))?;
        let msg = vec![from_e3(hj[0])?, from_e3(hj[2])?];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = Gl3::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3_x0 tie col mloop fold {j}: {e}"))?;
        let rw = to_e3(rj);
        let do_br = j + 1 == nd;
        if is_base {
            v2ffi::ut_x0_col_fold(
                x0_dev,
                x0_e3_a.as_buf_mut(),
                v2ffi::P2_SCALE_21,
                rw,
                n_rows as u32,
                cur_cols,
                true,
                do_br,
                stream,
            )?;
            in_a = true;
        } else if in_a {
            v2ffi::ut_x0_col_fold(
                x0_e3_a.as_buf(),
                x0_e3_b.as_buf_mut(),
                1,
                rw,
                n_rows as u32,
                cur_cols,
                false,
                do_br,
                stream,
            )?;
            in_a = false;
        } else {
            v2ffi::ut_x0_col_fold(
                x0_e3_b.as_buf(),
                x0_e3_a.as_buf_mut(),
                1,
                rw,
                n_rows as u32,
                cur_cols,
                false,
                do_br,
                stream,
            )?;
            in_a = true;
        }
        msgs.push(msg);
        cur_cols >>= 1;
    }
    neg_sz_sec.scrub_now().map_err(|e| format!("n3_x0 tie neg_sz scrub: {e}"))?;
    drop(x0_partials);
    drop(eq_tau_msb_dev);

    // Phase 2 (`j = nd..n - 2`): degree-3 row rounds (`eq * x0^2 - inv_nd * eq * Z`) on `ak3::Sc`.
    let inv_nd = pow2_inv(nd);
    let mut sc_row = Sc::new_uninit(eng, 3, n_rows).map_err(|e| format!("n3_x0 tie sc_row: {e:?}"))?;
    let x0_row_ptr = if in_a { x0_e3_a.as_buf().ptr() } else { x0_e3_b.as_buf().ptr() };
    d2d_copy(sc_row.slot(0), eq_tau_lsb.as_ptr(), 3 * n_rows, stream, "x0 tie load eq_tau")?;
    d2d_copy(sc_row.slot(1), x0_row_ptr, 3 * n_rows, stream, "x0 tie load x0_row")?;
    d2d_copy(sc_row.slot(2), z_lsb.as_ptr(), 3 * n_rows, stream, "x0 tie load z_lsb")?;
    drop(x0_e3_a);
    drop(x0_e3_b);
    eq_tau_lsb.scrub_now().map_err(|e| format!("n3_x0 tie eq_tau scrub: {e}"))?;
    z_lsb.scrub_now().map_err(|e| format!("n3_x0 tie z_lsb scrub: {e}"))?;

    let prog_row_host = encode_sc_prog(&[(Gl3::one(), &[0, 1, 1]), (-inv_nd, &[0, 2])])?;
    let prog_row = eng.upload(&prog_row_host).map_err(|e| format!("n3_x0 tie prog_row: {e:?}"))?;
    let mut partials = SecSlice::zeroed_on(3 * MAX_BLOCKS * (ak3::DEG_MAX + 1), stream)
        .map_err(|e| format!("n3_x0 tie sc partials: {e}"))?;

    for j in nd..(n - 2) {
        {
            #[cfg(test)]
            let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
            let rc = unsafe {
                ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                    sc_row.base(),
                    sc_row.len as u64,
                    3,
                    prog_row.ptr(),
                    prog_row_host.as_ptr(),
                    2,
                    3,
                    partials.as_mut_ptr(),
                    g_sec.as_mut_ptr(),
                    stream.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("n3_mode_t_gpu: x0 tie row round {j} rc={rc}"));
            }
        }
        let hj = mloop
            .round(&mut g_sec, 3, None)
            .map_err(|e| format!("n3_x0 tie row mloop {j}: {e}"))?;
        let msg = vec![from_e3(hj[0])?, from_e3(hj[2])?, from_e3(hj[3])?];
        absorb_ext(tr, SC_ROUND, &msg);
        let rj = Gl3::challenge(tr, SC_CH);
        mloop.fold(to_e3(rj)).map_err(|e| format!("n3_x0 tie row mloop fold {j}: {e}"))?;
        sc_row.fold(eng, to_e3(rj)).map_err(|e| format!("n3_x0 tie sc_row fold {j}: {e:?}"))?;
        msgs.push(msg);
    }
    partials.scrub_now().map_err(|e| format!("n3_x0 tie partials scrub: {e}"))?;

    // Phase 3 (`j = n - 2` deg 5, `j = n - 1` deg 3) in `TailTables(8, 4)`.
    if sc_row.len != 4 {
        return Err(format!("n3_mode_t_gpu: x0 tie expected sc_row.len == 4, got {}", sc_row.len));
    }
    let mut m_x0_x_sq = gpu_square_secret(m_x0_x_sec, stream)?;
    let mut tt = TailTables::new(8, 4, stream).map_err(|e| format!("n3_x0 tie tt: {e}"))?;
    for slot in 0..3 {
        let mut tmp = SecSlice::zeroed_on(12, stream).map_err(|e| format!("n3_x0 tie tmp4: {e}"))?;
        d2d_copy(tmp.as_mut_ptr(), sc_row.slot(slot), 12, stream, "x0 tie sc->tt")?;
        tt.load_slot_dev(slot, &tmp).map_err(|e| format!("n3_x0 tie tt load {slot}: {e}"))?;
        tmp.scrub_now().map_err(|e| format!("n3_x0 tie tmp4 scrub: {e}"))?;
    }
    drop(sc_row);
    tt.bcast_slot(3, m_x0_x_sec).map_err(|e| format!("n3_x0 tie bcast mx: {e}"))?;
    tt.bcast_slot(4, &m_x0_x_sq).map_err(|e| format!("n3_x0 tie bcast mx2: {e}"))?;
    tt.bcast_slot(5, m_x0_z_sec).map_err(|e| format!("n3_x0 tie bcast mz: {e}"))?;
    load_sx_s1x(&mut tt, 6, 7, stream)?;

    // Round n - 2: eq * (x0 + m_x0_x * SX * S1X)^2 - inv_nd * eq * Z (deg 5).
    let two_e3 = to_e3(e3f_u(2));
    let prog_n2 = TailProg::new(
        8,
        &[
            (ONE, vec![0, 1, 1]),
            (two_e3, vec![0, 1, 3, 6, 7]),
            (ONE, vec![0, 4, 6, 7, 6, 7]),
            (to_e3(-inv_nd), vec![0, 2]),
        ],
    )
    .map_err(|e| format!("n3_x0 tie prog n-2: {e}"))?;
    let eval_d_n2 = prog_n2.degree().max(5);
    tt.eval(&prog_n2, eval_d_n2, &mut g_sec).map_err(|e| format!("n3_x0 tie eval n-2: {e}"))?;
    let hj_n2 = mloop.round(&mut g_sec, 5, None).map_err(|e| format!("n3_x0 tie mloop n-2: {e}"))?;
    let msg_n2 = vec![
        from_e3(hj_n2[0])?,
        from_e3(hj_n2[2])?,
        from_e3(hj_n2[3])?,
        from_e3(hj_n2[4])?,
        from_e3(hj_n2[5])?,
    ];
    absorb_ext(tr, SC_ROUND, &msg_n2);
    let r_n2 = Gl3::challenge(tr, SC_CH);
    mloop.fold(to_e3(r_n2)).map_err(|e| format!("n3_x0 tie fold n-2: {e}"))?;
    tt.fold(to_e3(r_n2)).map_err(|e| format!("n3_x0 tie tt fold n-2: {e}"))?;
    msgs.push(msg_n2);

    // Round n - 1: eq * (x0 + kap_n2 * m_x0_x)^2 - inv_nd * eq * (Z + m_x0_z * SX * S1X) (deg 3).
    load_sx_s1x(&mut tt, 6, 7, stream)?;
    let kap_n2 = kappa(r_n2);
    let two_kap = e3f_u(2) * kap_n2;
    let kap_sq = kap_n2 * kap_n2;
    let prog_n1 = TailProg::new(
        8,
        &[
            (ONE, vec![0, 1, 1]),
            (to_e3(two_kap), vec![0, 1, 3]),
            (to_e3(kap_sq), vec![0, 4]),
            (to_e3(-inv_nd), vec![0, 2]),
            (to_e3(-inv_nd), vec![0, 5, 6, 7]),
        ],
    )
    .map_err(|e| format!("n3_x0 tie prog n-1: {e}"))?;
    let eval_d_n1 = prog_n1.degree().max(3);
    tt.eval(&prog_n1, eval_d_n1, &mut g_sec).map_err(|e| format!("n3_x0 tie eval n-1: {e}"))?;
    let hj_n1 = mloop.round(&mut g_sec, 3, None).map_err(|e| format!("n3_x0 tie mloop n-1: {e}"))?;
    let msg_n1 = vec![from_e3(hj_n1[0])?, from_e3(hj_n1[2])?, from_e3(hj_n1[3])?];
    absorb_ext(tr, SC_ROUND, &msg_n1);
    let r_n1 = Gl3::challenge(tr, SC_CH);
    mloop.fold(to_e3(r_n1)).map_err(|e| format!("n3_x0 tie fold n-1: {e}"))?;
    tt.fold(to_e3(r_n1)).map_err(|e| format!("n3_x0 tie tt fold n-1: {e}"))?;
    msgs.push(msg_n1);

    let mut pub_ax0 = PubBuf::zeroed_on(3, stream).map_err(|e| format!("n3_x0 tie pub_ax0: {e}"))?;
    let mut pub_az = PubBuf::zeroed_on(3, stream).map_err(|e| format!("n3_x0 tie pub_az: {e}"))?;
    tt.atom_final(1, m_x0_x_sec, to_e3(r_n2), &mut pub_ax0)
        .map_err(|e| format!("n3_x0 tie atom_final ax0: {e}"))?;
    tt.atom_final(2, m_x0_z_sec, to_e3(r_n1), &mut pub_az)
        .map_err(|e| format!("n3_x0 tie atom_final az: {e}"))?;
    let ax0_w = pub_ax0.download(3).map_err(|e| format!("n3_x0 tie dl ax0: {e}"))?;
    let az_w = pub_az.download(3).map_err(|e| format!("n3_x0 tie dl az: {e}"))?;
    let finals = vec![
        from_e3([ax0_w[0], ax0_w[1], ax0_w[2]])?,
        from_e3([az_w[0], az_w[1], az_w[2]])?,
    ];
    absorb_ext(tr, SC_FINALS, &finals);

    m_x0_x_sq.scrub_now().map_err(|e| format!("n3_x0 tie mx2 scrub: {e}"))?;
    g_sec.scrub_now().map_err(|e| format!("n3_x0 tie g_sec scrub: {e}"))?;
    tt.finish().map_err(|e| format!("n3_x0 tie tt finish: {e}"))?;
    mloop.finish().map_err(|e| format!("n3_x0 tie mloop finish: {e}"))?;
    Ok(UnitProof { mu_t: Some(mu_t), msgs, finals })
}

/// Prove one `0xF7` per-layer Mode T v2 site (`X3` or `X2`) purely on GPU with explicit producer
/// BF16 table `table_frac` (`21` for `X3`, `dc.attn` in `21..=48` for `X2`) and optional `m_g`
/// override (from `t39b_masks::home_scalar` in live proofs).
#[allow(clippy::too_many_arguments)]
pub fn prove_n3_mode_t_v2_site_gpu_with_frac_on<F: FsChain>(
    stmt: u8,
    site: N3LayerSite,
    layer: u16,
    n_layers: u16,
    ns: usize,
    nd: usize,
    table_frac: u32,
    main_root: [u8; 32],
    layer_seed: &[u8; 32],
    oend_seed: &[u8; 32],
    m_g_override: Option<Gl3>,
    codes_ptr: *const u16,
    u_dev: &DevBuf<u64>,
    cols_107_dev: &DevBuf<u64>,
    s_digs_dev: &DevBuf<u64>,
    s_carries_dev: &DevBuf<u64>,
    ch: &mut F,
    stream: Stream,
) -> Res<ModeTV2GpuOut> {
    if !is_v7zk(stmt) {
        return Err(format!("n3_mode_t_gpu: v2 site prover refused off 0xF7 (stmt={stmt:#x})"));
    }
    if codes_ptr.is_null() || !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) || nd == 0 || nd > ND_PROD_V2 {
        return Err(format!("n3_mode_t_gpu: v2 site bad dims ns={ns} nd={nd}"));
    }
    let rows = 1usize << ns;
    if u_dev.len() < rows
        || cols_107_dev.len() < N_O1_COLS_V2 * rows
        || s_digs_dev.len() < 5 * rows
        || s_carries_dev.len() < 4 * rows
    {
        return Err("n3_mode_t_gpu: v2 site witness device buffer too short".into());
    }
    let slot = logical_slot_of_layer_site(layer, n_layers, site)
        .ok_or_else(|| format!("n3_mode_t_gpu: bad v2 (layer={layer}, n_layers={n_layers}, site={site:?})"))?;
    let table = if table_frac == N3_V2_ATTN_FRAC_MIN {
        production_bf16_mode_t_v2_table()?
    } else {
        bf16_mode_t_v2_table_for_frac(table_frac)?
    };
    let head_norm_listed = zkml_reduction::resident::reduce::masked_port::clear_at_byte(stmt)
        .contains(&zkml_reduction::resident::reduce::masked_port::ClearPart::HeadNorm);
    let st = N3ModeTV2Stmt {
        byte: stmt,
        head_norm_listed,
        layer,
        n_layers,
        slot,
        ns,
        nd,
        root: main_root,
        table,
    };

    // Derive site masks from `layer_seed`, `m_col[0]` from `oend_seed` (`OEND_V7_N3_U[slot]`),
    // and `m_g` from `m_g_override` (or `t39b_masks::home_scalar` if live attempt seed exists).
    let site_seed_v = site_v2_mask_seed(layer_seed, site);
    let site_seed: &[u8; 32] = site_seed_v[..]
        .try_into()
        .map_err(|_| "n3_mode_t_gpu: site mask seed not 32 bytes".to_string())?;
    let mut masks = derive_layer15_n3_v2_masks(site_seed, nd, ns)?;
    masks.m_cols[0] = oend_v7_n3_u_scalar(oend_seed, slot as usize)?;
    if let Some(mg) = m_g_override {
        masks.m_g = mg;
    } else {
        #[cfg(feature = "skel")]
        if let Ok(seed) = crate::skel::attempt::seed() {
            let q_mg = match site {
                N3LayerSite::X3 => N3_MG_LAYER15_RS_GROUP as u32,
                N3LayerSite::X2 => N3_MG_X2_RS_GROUP as u32,
            };
            let h = crate::gpu1to1::t39b_masks::Home::Layer { l: u32::from(layer), q: q_mg };
            masks.m_g = crate::gpu1to1::t39b_masks::home_scalar(seed, h)?.get();
        }
    }

    let eng = Eng::new().map_err(|e| format!("n3_mode_t_gpu: v2 Eng::new: {e:?}"))?;
    let eng_stream = eng.stream();
    if stream.raw() != eng_stream.raw() {
        stream.sync("n3_v2 sync caller->eng").map_err(|e| format!("n3_v2 sync: {e:?}"))?;
    }

    let mut m_g_sec = sec_from_e3_scalar(masks.m_g, eng_stream)?;
    let mut m_z_sec = sec_from_e3_scalar(masks.m_z, eng_stream)?;

    // Exact Step C verifier FS schedule (`verify_n3_mode_t_v2_on`).
    ch.absorb(T_STMT, &st.digest());
    let tau = challenges::<Gl3, _>(ch, T_TAU, ns);
    let lam_v = challenges::<Gl3, _>(ch, T_LAMBDA, 5);
    let sink_lam: [Gl3; 5] = [lam_v[0], lam_v[1], lam_v[2], lam_v[3], lam_v[4]];

    let (p_tie, rho_n3) = prove_tie_v2_gpu(
        &eng,
        nd,
        ns,
        codes_ptr,
        u_dev,
        cols_107_dev,
        &m_g_sec,
        &m_z_sec,
        &masks.tie_mask_poly,
        &tau,
        &sink_lam,
        ch,
    )?;

    let zeta = challenges::<Gl3, _>(ch, T_ZETA, ns);
    let delta_v = challenges::<Gl3, _>(ch, T_DELTA, N_EQ_V2);
    let delta: [Gl3; N_EQ_V2] = delta_v
        .try_into()
        .map_err(|_| "n3_mode_t_gpu: v2 delta count != 110".to_string())?;
    let p_bind = prove_bind_v2_gpu(
        ns,
        false,
        u_dev,
        cols_107_dev,
        &masks.m_cols,
        &masks.bind_mask_poly,
        &zeta,
        &delta,
        ch,
        eng_stream,
    )?;

    m_g_sec.scrub_now().map_err(|e| format!("n3_v2 scrub m_g: {e}"))?;
    m_z_sec.scrub_now().map_err(|e| format!("n3_v2 scrub m_z: {e}"))?;
    eng.check_scrubs().map_err(|e| format!("n3_v2 eng check_scrubs: {e:?}"))?;

    let cols_107_out = d2d_clone_secret(cols_107_dev, N_O1_COLS_V2 * rows, eng_stream, "v2 out cols_107")?;
    let u_out = d2d_clone_secret(u_dev, rows, eng_stream, "v2 out u")?;
    if stream.raw() != eng_stream.raw() {
        eng_stream.sync("n3_v2 sync eng->caller").map_err(|e| format!("n3_v2 sync: {e:?}"))?;
    }

    let sink_a_g = p_tie.finals[0];
    let sink_kappa_g = kappa(rho_n3[nd + ns - 2]);
    let m_g = masks.m_g;
    let cert = N3ModeTCert {
        byte: st.byte,
        layer: st.layer,
        slot: st.slot,
        ns,
        root: st.root,
        tie: p_tie,
        bind: p_bind,
    };
    Ok(ModeTV2GpuOut {
        cert,
        rho_n3,
        sink_lam,
        sink_a_g,
        sink_kappa_g,
        m_g,
        cols_107_dev: cols_107_out,
        u_dev: u_out,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn prove_n3_mode_t_v2_site_gpu_on<F: FsChain>(
    stmt: u8,
    site: N3LayerSite,
    layer: u16,
    n_layers: u16,
    ns: usize,
    nd: usize,
    main_root: [u8; 32],
    layer_seed: &[u8; 32],
    oend_seed: &[u8; 32],
    codes_ptr: *const u16,
    u_dev: &DevBuf<u64>,
    cols_107_dev: &DevBuf<u64>,
    s_digs_dev: &DevBuf<u64>,
    s_carries_dev: &DevBuf<u64>,
    ch: &mut F,
    stream: Stream,
) -> Res<ModeTV2GpuOut> {
    prove_n3_mode_t_v2_site_gpu_with_frac_on(
        stmt,
        site,
        layer,
        n_layers,
        ns,
        nd,
        N3_V2_ATTN_FRAC_MIN,
        main_root,
        layer_seed,
        oend_seed,
        None,
        codes_ptr,
        u_dev,
        cols_107_dev,
        s_digs_dev,
        s_carries_dev,
        ch,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prove_n3_x0_sc_gpu_on<F: FsChain>(
    stmt: u8,
    ns: usize,
    nd: usize,
    oend_root: [u8; 32],
    oend_seed: &[u8; 32],
    x0_dev: &DevBuf<u64>,
    precomputed: Option<(&DevBuf<u64>, &DevBuf<u64>)>,
    ch: &mut F,
    stream: Stream,
) -> Res<ModeTX0ScOut> {
    if !is_v7zk(stmt) {
        return Err(format!("n3_mode_t_gpu: x0 prover refused off 0xF7 (stmt={stmt:#x})"));
    }
    if !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) || nd == 0 || nd > ND_PROD_V2 {
        return Err(format!("n3_mode_t_gpu: x0 bad dims ns={ns} nd={nd}"));
    }
    let rows = 1usize << ns;
    let cols = 1usize << nd;
    if x0_dev.len() < rows * cols {
        return Err(format!(
            "n3_mode_t_gpu: x0_dev len {} < {}",
            x0_dev.len(),
            rows * cols
        ));
    }

    let eng = Eng::new().map_err(|e| format!("n3_mode_t_gpu: x0 Eng::new: {e:?}"))?;
    let eng_stream = eng.stream();
    if stream.raw() != eng_stream.raw() {
        stream.sync("n3_x0 sync caller->eng").map_err(|e| format!("n3_x0 sync: {e:?}"))?;
    }

    let (cols_102_dev, u_dev) = match precomputed {
        Some((c102, u)) => (
            d2d_clone_secret(c102, N_X0_COLS * rows, eng_stream, "x0 clone cols_102")?,
            d2d_clone_secret(u, rows, eng_stream, "x0 clone u")?,
        ),
        None => {
            let (c102, u, lo, hi) = precompute_x0_witness_gpu(x0_dev, ns, nd, eng_stream)?;
            scrub_secret_dev_buf(lo, eng_stream);
            scrub_secret_dev_buf(hi, eng_stream);
            (c102, u)
        }
    };

    let st = N3X0Stmt { byte: stmt, slot: X0_LOGICAL_SLOT, ns, nd, root: oend_root };
    let masks = derive_x0_sc_masks(oend_seed, nd, ns)?;
    let mut m_x0_x_sec = sec_from_e3_scalar(masks.m_x0_x, eng_stream)?;
    let mut m_x0_z_sec = sec_from_e3_scalar(masks.m_x0_z, eng_stream)?;

    // Exact Step C verifier FS schedule (`verify_n3_x0_on` up to `T_X0_ALPHA17`).
    ch.absorb(T_X0_STMT, &st.digest());
    let tau = challenges::<Gl3, _>(ch, T_X0_TAU, ns);
    let tie = prove_tie_x0_gpu(
        &eng,
        nd,
        ns,
        x0_dev,
        &u_dev,
        &cols_102_dev,
        &m_x0_x_sec,
        &m_x0_z_sec,
        &masks.h_tie,
        &tau,
        ch,
    )?;

    let zeta = challenges::<Gl3, _>(ch, T_X0_ZETA, ns);
    let delta_v = challenges::<Gl3, _>(ch, T_X0_DELTA, N_EQ_V2);
    let delta: [Gl3; N_EQ_V2] = delta_v
        .try_into()
        .map_err(|_| "n3_mode_t_gpu: x0 delta count != 110".to_string())?;
    let mut m_cols_padded = [Gl3::zero(); v2ffi::N3V2_UB_ATOMS];
    m_cols_padded[0] = masks.m_cols[0];
    for (c, &v2_col) in X0_COL_TO_V2_COL.iter().enumerate() {
        m_cols_padded[1 + v2_col] = masks.m_cols[1 + c];
    }
    let bind = prove_bind_v2_gpu(
        ns,
        true,
        &u_dev,
        &cols_102_dev,
        &m_cols_padded,
        &masks.h_bind,
        &zeta,
        &delta,
        ch,
        eng_stream,
    )?;
    zero_e3s(&mut m_cols_padded);

    m_x0_x_sec.scrub_now().map_err(|e| format!("n3_x0 scrub m_x0_x: {e}"))?;
    m_x0_z_sec.scrub_now().map_err(|e| format!("n3_x0 scrub m_x0_z: {e}"))?;
    eng.check_scrubs().map_err(|e| format!("n3_x0 eng check_scrubs: {e:?}"))?;
    if stream.raw() != eng_stream.raw() {
        eng_stream.sync("n3_x0 sync eng->caller").map_err(|e| format!("n3_x0 sync: {e:?}"))?;
    }

    Ok(ModeTX0ScOut { tie, bind, cols_102_dev, u_dev })
}

/// Test-only helper for `T-N3L8` D2H probe planted control: copies 3 words of a `SecSlice` to host,
/// which MUST increment `ak3_mem::secret_d2h_count()`.
#[cfg(test)]
pub(crate) fn plant_secret_d2h_control(out: &ModeTGpuOut) -> Res<usize> {
    let v = out
        .cols_11_dev
        .download_for_test()
        .map_err(|e| format!("n3 plant_secret_d2h: {e}"))?;
    Ok(v.len())
}
