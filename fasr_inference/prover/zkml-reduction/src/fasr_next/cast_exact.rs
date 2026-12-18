//! Exact cast, form-H requant and LogUp* wide-exp, verifier side (spec
//! v1.2.1 1.4-1.8, 2.6, 9).
//!
//! One layer: the prologue (range witness trees of every cast and requant
//! leg), the body of each instance (cast C0-C7, exp E1-E6, requant Q0-Q5),
//! and the epilogue (X0 `smax`, LogUp* on the code `c` and on `lo`, `hi`,
//! the range table, the inner products).
//! `w`, the limbs and `c` are committed (or virtual) as the stacks of 9.1;
//! `L, H, SP, SN, VAL` are LS values. The verifier never opens a commitment
//! itself: it calls [`Pcs::open`].

use super::cast_table::{CodeTable, WB, code_bits_of, derive};
use super::b1;
use super::exp::{self, BlockOut, ExpLayer, ExpProof};
use super::field::{B, ChallengeField, embed, eq_eval, id_mle, table_mle};
use super::mlph::{Col, MlpH, ocp_nonsat};
use super::fs::{FsChain, absorb_ext, challenges, ext_bytes};
use super::ft::{FtBatchProof, FtOut, verify_ft_batch};
use super::ft_stack::{Public, StackProof, verify_ft_stacked};
use super::order::{OrderGuard, OrderRules};
use super::range;
use super::requant::{self, ReqInst, ReqRefusal, pow2, req_legs};
use super::site::{Site, UnitKind, check, dropped, late_x1, late_x3, no_seg, reject, silu_keep_2f, silu_rank_order};
use super::sumcheck::verify_rounds;
use crate::skel::v4v::msc_ds::p13_receivers::full_units;
use super::tags::*;
use crate::matmul::EvalClaim;
use crate::fasr_next::t39b_wire::T39bLayerWire;
use ark_ff::Field;
use zkml_verifier::fasr_next::{
    CAST_FRAC_MAX, CAST_FRAC_MIN, CastParams, MLPH_TABLE_BITS, STMT_V2, STMT_V3, STMT_V4, TYPE_BF16, TYPE_FP8,
    WMODE_COMMITTED, WMODE_VIRTUAL, cast_kind,
};

pub type Root = [u8; 32];

/// H-2b: every new commitment has at least `NMIN` variables, on every
/// policy.
pub const NMIN: usize = 20;

/// Test builds may run a smaller `RT` and requant widths; production
/// pins `RT = 24`, `qb = 31`, `dmb = 32`.
pub const TEST_BUILD: bool = cfg!(any(test, feature = "test-support"));

/// Is `rt` allowed in this build?
pub fn rt_ok(rt: u32) -> bool {
    rt_ok_in(rt, TEST_BUILD)
}

/// [`rt_ok`] with the build kind as an argument, so tests cover both.
pub fn rt_ok_in(rt: u32, test_build: bool) -> bool {
    if test_build {
        (1..=range::RT).contains(&rt)
    } else {
        rt == range::RT
    }
}

/// Unified `R-ORDER` epilogue challenges captured by `LayerV::finish` at exact `0xF6`
/// so the composed `0xF6` driver passes them into `verify_v6_exp_epilogue_tail` without
/// re-drawing `LS_BATCH`, `LS_ROOT`, or `LS_GAMMA` (`B1` W5 M-L2..M-L4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V6LayerEpiCapture {
    pub layer: u16,
    pub beta_lo: Vec<[u64; 3]>,
    pub beta_hi: Vec<[u64; 3]>,
    pub gamma_ls: [u64; 3],
    pub x3_root: [u8; 32],
}

thread_local! {
    /// Total layer count of the active proof for `n3_iface::live_at(stmt, layer, layers)` (`B3`).
    static N3_TOTAL_LAYERS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// Last unified `R-ORDER` epilogue challenge capture at exact `0xF6` (`B1`).
    static LAST_V6_EPI_CAPTURE: std::cell::RefCell<Option<V6LayerEpiCapture>> = const { std::cell::RefCell::new(None) };
    /// Prover layer replay at exact `0xF6`: the prover framed `msc/root6` on `t` after `BR14`.
    static REPLAY_ROOT6: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Prover layer replay only: the replay thread has no installed driver, so the prover
/// thread states that `msc/root6` was framed before the layer span.
pub fn set_replay_root6_framed(on: bool) {
    REPLAY_ROOT6.with(|c| c.set(on));
}

/// Refuse at [`Site::Statement`] AND record the exact refusal `name` (4C freeze check 4): the
/// `x7` `mu_t` refusals `NAME_X7_NO_MU_T` / `NAME_X7_DUPLICATE_MU_T` reach `take_last_refusal()`
/// and `v4port::named` (live in production, not only in tests).
fn x7_named_reject<T>(name: &str) -> Option<T> {
    crate::skel::full_n3::record_refusal(name);
    reject(Site::Statement)
}

/// IP-FINALS F-a (exact 0xF6): a Y final or slot value is on the wire of a masked X7 family.
pub const NAME_IPF_Y_ON_WIRE: &str = "IPF_Y_ON_WIRE exact 0xF6 masked X7 family carries Y finals or slot values";
/// IP-FINALS F-a: the Y column terms of a closing are not the `6 n` oracle-2 slots of the family.
pub const NAME_IPF_Y_TERMS: &str = "IPF_Y_TERMS exact 0xF6 X7 closing Y column terms are not the family's 6 n slots";
/// IP-FINALS F-a: a cast family at exact 0xF6 that does not take the masked X7 path.
pub const NAME_IPF_CLEAR_FAMILY: &str = "IPF_CLEAR_FAMILY exact 0xF6 cast family outside the masked X7 path";

/// IPF_CLEAR_FAMILY rule: at exact 0xF6 with F-a live, every X7 cast family must be a Part 7 family.
pub fn ipf_clear_family_refused(x7_live: bool, part7_family: bool, fa_live: bool) -> bool {
    x7_live && fa_live && !part7_family
}

/// True iff IP-FINALS route F-a is live: exact `0xF6` (the byte of the masked X7 path).
pub fn ipf_fa_live(byte: u8) -> bool {
    zkml_verifier::fasr_next::is_v6zk(byte)
}

/// Test-only identity of the old path: `sum coef_s slot_vals[s]` of `ipf_y_terms` (eps_P = 1) equals `want`.
#[cfg(test)]
pub(crate) mod ipf_wiring {
    use super::*;
    use std::cell::Cell;
    thread_local! {
        static CHECKED: Cell<usize> = const { Cell::new(0) };
        static CONTROL_DIFF: Cell<usize> = const { Cell::new(0) };
        static MISMATCH: Cell<usize> = const { Cell::new(0) };
    }

    /// (checked, control differs, identity mismatch); never panics (forgery tests reach this site).
    pub(crate) fn counts() -> (usize, usize, usize) {
        (CHECKED.with(|c| c.get()), CONTROL_DIFF.with(|c| c.get()), MISMATCH.with(|c| c.get()))
    }

    fn sum<C: ChallengeField>(t: &[crate::fasr_next::msc::LinTerm<C>], sv: &[C]) -> C {
        t.iter().zip(sv).fold(C::zero(), |a, (x, v)| a + x.coef * *v)
    }

    pub(crate) fn check<C: ChallengeField>(st: &LayerStmt, ty: u8, fam: &[usize], eps: &[C], rho: &[C], sv: &[C], want: C) {
        let Some(t) = ipf_y_terms(st, ty, fam, eps, rho, C::one()) else { return };
        if t.len() != sv.len() || sum(&t, sv) != want {
            MISMATCH.with(|c| c.set(c.get() + 1));
            return;
        }
        CHECKED.with(|c| c.set(c.get() + 1));
        // control: e1 dropped
        let mut e0 = eps.to_vec();
        e0[st.casts.len()] = C::zero();
        if let Some(t0) = ipf_y_terms(st, ty, fam, &e0, rho, C::one()) {
            if sum(&t0, sv) != want {
                CONTROL_DIFF.with(|c| c.set(c.get() + 1));
            }
        }
    }
}

/// IP-FINALS F-a: `(C_1 / eps_j, C_2 / eps_j)` of 1 cast from its table MLEs at `rho`
/// (`lo + e1 hi [+ e2 sp + e3 sn] [+ seg]`, `e4 val`); `seg` already carries its `e2`.
pub fn ipf_cast_coefs<C: ChallengeField>(e: [C; 4], lo: C, hi: C, val: C, sat: Option<(C, C)>, seg: C) -> (C, C) {
    let mut a = lo + e[0] * hi + seg;
    if let Some((sp, sn)) = sat {
        a += e[1] * sp + e[2] * sn;
    }
    (a, e[3] * val)
}

/// IP-FINALS F-a: the coefficient `eps_P eps_j C_(j,q) X^c` of Y slot `(2 j + q) 3 + c`.
pub fn ipf_term_coef<C: ChallengeField>(eps_p: C, eps_j: C, cq: C, c: usize) -> C {
    eps_p * eps_j * cq * C::basis(c)
}

/// IP-FINALS F-a: the `6 n` column terms `eps_P C_(j,q) X^c [Y_(j,q,c)~(rho)]` that replace
/// `eps_P want` in the X7 closing of family `ty`; both the prover and the verifier call this.
pub fn ipf_y_terms<C: ChallengeField>(
    st: &LayerStmt,
    ty: u8,
    fam: &[usize],
    eps: &[C],
    rho: &[C],
    eps_p: C,
) -> Option<Vec<crate::fasr_next::msc::LinTerm<C>>> {
    let nc = st.casts.len();
    if eps.len() < nc + 4 {
        return None;
    }
    let (e1, e2, e3, e4) = (eps[nc], eps[nc + 1], eps[nc + 2], eps[nc + 3]);
    let k = C::DEGREE;
    let layout: Vec<ColSlot> = st.c2p_layout(C2P_CAST_Y, k).into_iter().filter(|x| x.id == CommitId::Y(ty)).collect();
    let mut out = Vec::with_capacity(2 * k * fam.len());
    for (j, &i) in fam.iter().enumerate() {
        let tb = &st.casts[i].table;
        let ee = [e1, e2, e3, e4];
        let (c0, c1) = if let Some(mh) = &st.casts[i].mlph {
            let seg = if let Some(bf) = &st.casts[i].b1 {
                e2 * b1::pow_mle(bf.f_lo, rho)?
            } else if no_seg() {
                C::zero()
            } else {
                e2 * MlpH::seg_mle(rho)?
            };
            ipf_cast_coefs(ee, mh.mle(Col::Lo, rho)?, mh.mle(Col::Hi, rho)?, mh.mle(Col::Val, rho)?, None, seg)
        } else {
            let val_col = match &st.casts[i].silu {
                Some(t) if !silu_keep_2f() => t.code_order().iter().map(|v| *v).collect::<Vec<B>>(),
                _ => tb.col_val(),
            };
            let sat = if st.casts[i].sat() {
                Some((table_mle::<C>(&tb.col_sp(), rho)?, table_mle::<C>(&tb.col_sn(), rho)?))
            } else {
                None
            };
            ipf_cast_coefs(ee, table_mle::<C>(&tb.col_lo(), rho)?, table_mle::<C>(&tb.col_hi(), rho)?, table_mle::<C>(&val_col, rho)?, sat, C::zero())
        };
        for (q, cq) in [(0usize, c0), (1, c1)] {
            for c in 0..k {
                let sl = (2 * j + q) * k + c;
                let y = layout.iter().find(|x| x.slot == sl)?;
                if y.log_size as usize != rho.len() {
                    return None;
                }
                out.push(crate::fasr_next::msc::LinTerm {
                    oracle: crate::fasr_next::c2p::pcs::ORACLE_CAST_Y,
                    offset: y.offset,
                    log_size: y.log_size,
                    point: rho.to_vec(),
                    coef: ipf_term_coef(eps_p, eps[i], cq, c),
                });
            }
        }
    }
    Some(out)
}

/// Set the proof's total layer count for `n3_sink_live` (`B3`); `None` clears it.
pub fn set_n3_total_layers(layers: Option<u32>) {
    N3_TOTAL_LAYERS.with(|c| c.set(layers));
}

/// Read the active proof's total layer count for `n3_sink_live`.
pub fn n3_total_layers() -> Option<u32> {
    N3_TOTAL_LAYERS.with(|c| c.get())
}

/// RAII guard restoring `N3_TOTAL_LAYERS` on drop (including unwind).
pub struct N3TotalLayersGuard(Option<u32>);

impl N3TotalLayersGuard {
    pub fn new(layers: Option<u32>) -> Self {
        let prev = N3_TOTAL_LAYERS.with(|c| c.replace(layers));
        Self(prev)
    }
}

impl Drop for N3TotalLayersGuard {
    fn drop(&mut self) {
        N3_TOTAL_LAYERS.with(|c| c.set(self.0));
    }
}

/// `0xF6` `Y_rho` base offset on Oracle 2 (`26 << 16 = 1,703,936`, trailing after FP8).
pub const N3_Y_RHO_OFFSET: u64 = crate::fasr_next::n3_iface::N3_Y_RHO_OFFSET;
/// `0xF7` `Y_rho_X2` base offset on Oracle 2 (`24 << 16 = 1,572,864`, large-first BF16 band).
pub const N3_Y_RHO_X2_OFFSET_V7: u64 = 24u64 << 16;
/// `0xF7` `Y_rho_X3` base offset on Oracle 2 (`27 << 16 = 1,769,472`, large-first BF16 band).
pub const N3_Y_RHO_X3_OFFSET_V7: u64 = 27u64 << 16;

const _: () = assert!(N3_Y_RHO_OFFSET == 1_703_936);
const _: () = assert!(N3_Y_RHO_X2_OFFSET_V7 == 1_572_864);
const _: () = assert!(N3_Y_RHO_X3_OFFSET_V7 == 1_769_472);

/// Number of `Y_rho` / `SinkG` sites per active layer at statement version `version`:
/// `2` (`X2` + `X3`) at `0xF7`, `1` (`X3` only) at `0xF6`.
pub const fn n3_sink_count_at(version: u8) -> usize {
    if zkml_verifier::fasr_next::is_v7zk(version) {
        2
    } else {
        1
    }
}

/// Locate the `X2` (`cast_kind::X2`, instance `0`) cast in `casts`, if present.
pub fn x2_cast_idx(casts: &[CastInst]) -> Option<usize> {
    casts
        .iter()
        .position(|c| c.p.kind == zkml_verifier::fasr_next::cast_kind::X2 && c.p.instance == 0)
}

/// Locate the `X3` (`cast_kind::X3`, instance `0`) cast in `casts`, if present.
pub fn x3_cast_idx(casts: &[CastInst]) -> Option<usize> {
    casts
        .iter()
        .position(|c| c.p.kind == zkml_verifier::fasr_next::cast_kind::X3 && c.p.instance == 0)
}

/// Canonical Oracle-2 `Y_rho` base offset for `(version, site)`:
/// - `0xF6` (`X3` only): `26 << 16` (`1,703,936`);
/// - `0xF7` `X2`: `24 << 16` (`1,572,864`);
/// - `0xF7` `X3`: `27 << 16` (`1,769,472`).
pub fn c2p_y_rho_offset_at(version: u8, site: crate::fasr_next::n3_iface::N3LayerSite) -> u64 {
    if zkml_verifier::fasr_next::is_v7zk(version) {
        match site {
            crate::fasr_next::n3_iface::N3LayerSite::X2 => N3_Y_RHO_X2_OFFSET_V7,
            crate::fasr_next::n3_iface::N3LayerSite::X3 => N3_Y_RHO_X3_OFFSET_V7,
        }
    } else {
        N3_Y_RHO_OFFSET
    }
}

/// Cells of Oracle 2 placed BEFORE the `Y_rho` columns for `(version, bf16_16_count, fp8_8_count)`:
/// - `0xF6`: `(bf16_16_count << 16) + (fp8_8_count << 8)` (regular BF16 + FP8 precede trailing `Y_rho`);
/// - `0xF7`: `(bf16_16_count << 16)` (large-first pack places `Y_rho_X2` and `Y_rho_X3` right after regular BF16, before FP8).
pub fn c2p_y_cells_before_rho_at(version: u8, bf16_16_count: usize, fp8_8_count: usize) -> u64 {
    if zkml_verifier::fasr_next::is_v7zk(version) {
        (bf16_16_count as u64) << 16
    } else {
        ((bf16_16_count as u64) << 16) + ((fp8_8_count as u64) << 8)
    }
}

/// True iff the N3 `Y_rho` sink is active on `st` (`0xF6` layer `L - 1`; `0xF7` all layers `0..L`).
///
/// The layer count comes from the prover's [`N3_TOTAL_LAYERS`] when set, else from the installed
/// version-4 verifier (`v4drv`, statement `L`), so a standalone verifier agrees with the prover
/// without any test setter.
pub fn n3_sink_live(st: &LayerStmt) -> bool {
    N3_TOTAL_LAYERS
        .with(|c| c.get())
        .or_else(crate::skel::v4drv::installed_layers)
        .is_some_and(|layers| crate::fasr_next::n3_iface::live_at(st.version, u32::from(st.layer), layers))
}

/// Take the last unified `R-ORDER` epilogue capture emitted by `LayerV::finish` at exact `0xF6`.
pub fn take_last_v6_epi_capture() -> Option<V6LayerEpiCapture> {
    LAST_V6_EPI_CAPTURE.with(|c| c.borrow_mut().take())
}

/// Clear any pending unified `R-ORDER` epilogue capture (at proof entry/abort).
pub fn clear_last_v6_epi_capture() {
    LAST_V6_EPI_CAPTURE.with(|c| *c.borrow_mut() = None);
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// `(rho_n3 words in Track A MSB order, nd)`.
    static N3_SINK_TEST_RHO: std::cell::RefCell<Option<(Vec<[u64; 3]>, usize)>> = const { std::cell::RefCell::new(None) };
    static N3_SINK_TEST_NOTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct N3SinkTestGuard {
    prev_rho: Option<(Vec<[u64; 3]>, usize)>,
    prev_noted: usize,
}

#[cfg(any(test, feature = "test-support"))]
impl N3SinkTestGuard {
    /// Install a test `rho_n3` in Track A MSB order with its `nd = log2(d_model)`; the prover and the
    /// verifier both map it with [`n3_iface::rho_n3_to_cast_lsb`](crate::fasr_next::n3_iface::rho_n3_to_cast_lsb).
    pub fn install(rho: Vec<[u64; 3]>, nd: usize) -> Self {
        let prev_rho = N3_SINK_TEST_RHO.with(|c| c.borrow_mut().replace((rho, nd)));
        let prev_noted = N3_SINK_TEST_NOTED.with(|c| c.replace(0));
        Self { prev_rho, prev_noted }
    }

    pub fn noted_count(&self) -> usize {
        N3_SINK_TEST_NOTED.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for N3SinkTestGuard {
    fn drop(&mut self) {
        let prev = self.prev_rho.take();
        N3_SINK_TEST_RHO.with(|c| *c.borrow_mut() = prev);
        N3_SINK_TEST_NOTED.with(|c| c.set(self.prev_noted));
    }
}

/// The sink point `rho_n3` in the LSB order of the row-major `X3` cast (prover and verifier).
pub fn fetch_n3_sink_rho<C: ChallengeField>(layer: u32) -> Result<Vec<C>, String> {
    #[cfg(any(test, feature = "test-support"))]
    if let Some((words, nd)) = N3_SINK_TEST_RHO.with(|c| c.borrow().clone()) {
        if C::DEGREE != 3 {
            return Err("n3 sink requires GF(p^3)".into());
        }
        let msb: Vec<C> = words
            .into_iter()
            .map(|w| {
                let mut acc = C::zero();
                for (i, &c) in w.iter().enumerate() {
                    if c >= crate::fasr_next::field::P {
                        return Err("n3 sink rho non-canonical".into());
                    }
                    acc += C::basis(i) * C::from_base(B::from(c));
                }
                Ok(acc)
            })
            .collect::<Result<_, String>>()?;
        return crate::fasr_next::n3_iface::rho_n3_to_cast_lsb(&msb, nd);
    }
    crate::fasr_next::n3_iface::sink_rho_cast_lsb::<C>(layer)
}

/// Take and consume the verified `rho_n3` for `(layer, site)` at `0xF7`, converting from Track A
/// MSB order to row-major cast-LSB order via `rho_n3_to_cast_lsb`.
fn take_n3_sink_rho_site<C: ChallengeField>(
    layer: u32,
    site: crate::fasr_next::n3_iface::N3LayerSite,
    nd_fallback: Option<usize>,
) -> Result<Vec<C>, String> {
    if C::DEGREE != 3 {
        return Err("n3 sink requires GF(p^3)".into());
    }
    if let Some((rho_e, nd_opt)) = crate::fasr_next::n3_iface::take_verified_rho_site_with_nd(layer, site) {
        let mut msb = Vec::with_capacity(rho_e.len());
        for e in rho_e {
            let coords = e.coords();
            let c = C::from_coords(&coords).ok_or_else(|| "n3 sink invalid GF(p^3) coords".to_string())?;
            msb.push(c);
        }
        let nd = nd_opt
            .or(nd_fallback)
            .unwrap_or_else(|| msb.len().saturating_sub(crate::fasr_next::n3_iface::N3_RANGE_NS as usize));
        return crate::fasr_next::n3_iface::rho_n3_to_cast_lsb(&msb, nd);
    }
    #[cfg(any(test, feature = "test-support"))]
    if let Some((words, nd)) = N3_SINK_TEST_RHO.with(|c| c.borrow().clone()) {
        let msb: Vec<C> = words
            .into_iter()
            .map(|w| {
                let mut acc = C::zero();
                for (i, &c) in w.iter().enumerate() {
                    if c >= crate::fasr_next::field::P {
                        return Err("n3 sink rho non-canonical".into());
                    }
                    acc += C::basis(i) * C::from_base(B::from(c));
                }
                Ok(acc)
            })
            .collect::<Result<_, String>>()?;
        return crate::fasr_next::n3_iface::rho_n3_to_cast_lsb(&msb, nd);
    }
    Err(format!("NAME_N3_IFACE_RHO: no verified rho_n3 for layer {layer} site {site:?}"))
}

fn note_n3_sink_verified(layer: u32) -> Result<(), String> {
    #[cfg(any(test, feature = "test-support"))]
    if N3_SINK_TEST_RHO.with(|c| c.borrow().is_some()) {
        N3_SINK_TEST_NOTED.with(|c| c.set(c.get() + 1));
        return Ok(());
    }
    crate::fasr_next::n3_iface::note_sink_logup(layer)
}

/// The commitments a layer opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommitId {
    /// Cast stack of instance `i` (`w` if committed, then the limbs).
    CastStack(usize),
    /// Form B1 block columns `sig, v, t, P_hi, P_lo` of instance `i` (`n_b`
    /// variables; spec 11.3 (e3)).
    B1Blk(usize),
    /// Form B1 limb columns `l0, l1, l2` of instance `i` (`n_b` variables).
    B1Lmb(usize),
    /// Code stack `C_n` of depth `n`.
    Code(usize),
    /// Range multiplicities `M_R`.
    Mr,
    /// Cast `Y` stack of a type (`TYPE_FP8` or `TYPE_BF16`).
    Y(u8),
    /// Requant stack of head `h`.
    Req(usize),
    /// Exp block stack `(h, b)`: `lo, hi, att, 0`.
    ExpBlock(usize, usize),
    /// The layer's one `smax` column.
    Smax,
    /// The pre-combined pushforwards `Y_lo`, `Y_hi` (`k` coordinate slots).
    YLo,
    YHi,
}

/// Hiding class of a commitment (spec 1.4), from the policy byte alone:
/// the requant stack hides on `private && acts`, every other on `private`.
pub fn hides(id: CommitId, policy: u8) -> bool {
    let private = policy & 0b011 != 0;
    let acts = policy & 0b100 != 0;
    match id {
        CommitId::Req(_) => private && acts,
        _ => private,
    }
}

/// The batched opening the layer unit discharges. `point` already holds the
/// slot point and the zero-extension zeros; `hiding` is derived, never read.
pub trait Pcs<C> {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[C], value: C) -> bool;

    fn claim(&mut self, oracle: u8, col: &ColSlot, point: &[C], value: C) -> bool {
        let _ = (oracle, col, point, value);
        false
    }
}

/// C2' commitment ids (spec 10.7 `oracle`): main, cast `Y`, exp `Y`.
pub const C2P_MAIN: u8 = 1;
pub const C2P_CAST_Y: u8 = 2;
pub const C2P_EXP_Y: u8 = 3;

/// `global/root_trace` id of the C2' main root at P2 (1 frame per layer).
pub const C2P_MAIN_ID: u32 = 0xC200_0001;

/// Spec 2.5 `C2P_MAIN(l) = 0xC2000001 OR (l << 8)`, `l < 256`; layer 0 is
/// [`C2P_MAIN_ID`].
pub fn c2p_main_frame_id(layer: u16) -> Option<u32> {
    (layer < 256).then(|| C2P_MAIN_ID | (u32::from(layer) << 8))
}

/// The C2' commitment of a stack: `Y` stacks 2, `Y_lo` and `Y_hi` 3, the
/// phase-1 stacks main.
pub fn c2p_oracle(id: CommitId) -> u8 {
    match id {
        CommitId::Y(_) => C2P_CAST_Y,
        CommitId::YLo | CommitId::YHi => C2P_EXP_Y,
        _ => C2P_MAIN,
    }
}

/// Column `slot` of stack `id` in a C2' commitment: the aligned sub-cube
/// `offset .. offset + 2^log_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColSlot {
    pub id: CommitId,
    pub slot: usize,
    pub log_size: u32,
    pub offset: u64,
}

/// Per-column slots in decreasing size, stable in `cols` order: every
/// offset is a multiple of its own size and the slots leave no gap.
/// When the N3 layer-(L-1) sink is live (`k = 3`), `TYPE_BF16` has `(2*n_bf16 + 1)*3`
/// `log_size = 16` columns (all non-sink layouts have even `2*n_bf16*k` columns);
/// the `3` trailing `Y_rho` coordinate columns are placed AFTER all standard cast-Y
/// columns aligned up to `2^16` (`1,703,936 = n3_iface::N3_Y_RHO_OFFSET` at `1x4096x16`)
/// so every existing cast-Y column offset stays unchanged.
pub fn c2p_pack(cols: &[(CommitId, usize, u32)]) -> Vec<ColSlot> {
    let y_rho_log = crate::fasr_next::n3_iface::N3_Y_RHO_LOG;
    let bf16_16_count = cols
        .iter()
        .filter(|&&(id, _, ls)| id == CommitId::Y(TYPE_BF16) && ls == y_rho_log)
        .count();
    if bf16_16_count % 6 == 3 {
        let base_slot = bf16_16_count - 3;
        let mut regular = Vec::with_capacity(cols.len() - 3);
        let mut y_rho = Vec::with_capacity(3);
        for &c in cols {
            if c.0 == CommitId::Y(TYPE_BF16) && c.2 == y_rho_log && c.1 >= base_slot {
                y_rho.push(c);
            } else {
                regular.push(c);
            }
        }
        if y_rho.len() == 3 {
            regular.sort_by(|a, b| b.2.cmp(&a.2));
            let mut off = 0u64;
            let mut out: Vec<ColSlot> = regular
                .into_iter()
                .map(|(id, slot, log_size)| {
                    let s = ColSlot {
                        id,
                        slot,
                        log_size,
                        offset: off,
                    };
                    off += 1u64 << log_size;
                    s
                })
                .collect();
            let align = 1u64 << y_rho_log;
            off = off.div_ceil(align) * align;
            y_rho.sort_by_key(|c| c.1);
            for (id, slot, log_size) in y_rho {
                out.push(ColSlot {
                    id,
                    slot,
                    log_size,
                    offset: off,
                });
                off += 1u64 << log_size;
            }
            return out;
        }
    }
    let mut v = cols.to_vec();
    v.sort_by(|a, b| b.2.cmp(&a.2));
    let mut off = 0u64;
    v.into_iter()
        .map(|(id, slot, log_size)| {
            let s = ColSlot {
                id,
                slot,
                log_size,
                offset: off,
            };
            off += 1u64 << log_size;
            s
        })
        .collect()
}

pub fn ceil_log2(s: usize) -> usize {
    if s <= 1 {
        0
    } else {
        (usize::BITS - (s - 1).leading_zeros()) as usize
    }
}

/// Zero-extension variables of a stack with `nv` variables.
pub fn zero_ext(nv: usize) -> usize {
    NMIN.saturating_sub(nv)
}

/// One cast instance with its derived code table.
#[derive(Clone, Debug)]
pub struct CastInst {
    pub p: CastParams,
    pub table: CodeTable,
    /// Option (c) at `mlp.h` (statement version 3): `table` is then the
    /// `2^16`-row table of the per-frac sub-tables.
    pub mlph: Option<MlpH>,
    /// Form B1 at `mlp.h` (statement version 4, spec 11.3 (e)): `mlph` then
    /// holds the table of `[F_lo, F]` with no `hfracs`.
    pub b1: Option<B1Form>,
    /// The version-4 gate (spec 11.2): the public SiLU table, whose 2nd
    /// lookup is the `v_s` claim at `r_h`.
    pub silu: Option<SiluTab>,
}

/// The statement's SiLU table in RANK order (the digest order, 10.12) and
/// its auditor-held digest (`SB` row 11).
#[derive(Clone, Debug)]
pub struct SiluTab {
    pub rank: Vec<B>,
    pub digest: [u8; 32],
}

impl SiluTab {
    /// From the 256 rank-order entries; the digest is computed from them.
    pub fn new(rank: Vec<B>) -> Self {
        let digest = crate::stmt_v13::silu_digest(&rank);
        SiluTab { rank, digest }
    }

    pub fn code_order(&self) -> Vec<B> {
        (0..256usize)
            .map(|c| self.rank[if silu_rank_order() { c } else { Self::rank_of(c) }])
            .collect()
    }

    /// [`Self::code_order`] with no test mutant (a prover's copy).
    pub fn code_order_honest(&self) -> Vec<B> {
        (0..256usize).map(|c| self.rank[Self::rank_of(c)]).collect()
    }

    fn rank_of(c: usize) -> usize {
        if c < 0x80 { c + 128 } else { 255 - c }
    }
}

/// The public values of form B1 (P1 ledger rows `mlp.h_op` and `mlp.h_lo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B1Form {
    pub f_lo: u32,
    pub f: u32,
}

impl CastInst {
    /// Screen and derive; `None` on a bad statement.
    pub fn new(p: CastParams) -> Option<Self> {
        if !p.shape_ok() {
            return None;
        }
        Some(CastInst {
            p,
            table: derive(&p.q)?,
            mlph: None,
            b1: None,
            silu: None,
        })
    }

    /// [`Self::new`] with the R2' cap on the table (`kcap` from
    /// `requant::v_cap_code`). `None` unless the cast is a non-saturable fp8 V.
    pub fn new_capped(p: CastParams, kcap: u32) -> Option<Self> {
        if !p.shape_ok() || p.kind != cast_kind::V {
            return None;
        }
        Some(CastInst {
            p,
            table: super::cast_table::derive_capped(&p.q, Some(kcap))?,
            mlph: None,
            b1: None,
            silu: None,
        })
    }

    /// `mlp.h` under option (c) (spec v1.3.5 10.18 (c4)): fp8 OCP448 EVEN,
    /// non-saturable, virtual, `f = F` from the `hfracs`, `wide_frac` the
    /// declared `h_frac` (rule L6' holds it to `h_an` in the screen).
    pub fn mlp_h_v3(instance: u16, n_vars: u32, h_frac: u32, m: MlpH) -> Self {
        let p = CastParams {
            kind: cast_kind::H,
            instance,
            q: ocp_nonsat(m.f_max()),
            wide_frac: h_frac,
            w_mode: WMODE_VIRTUAL,
            n_vars,
        };
        CastInst {
            p,
            table: m.table(),
            mlph: Some(m),
            b1: None,
            silu: None,
        }
    }

    /// The version-4 gate with the public SiLU table (spec 11.2).
    pub fn with_silu(mut self, t: SiluTab) -> Self {
        self.silu = Some(t);
        self
    }

    /// `mlp.h` in form B1 (spec 11.3 (e)): `h_frac` the declared `h_an`,
    /// `m` from [`MlpH::for_b1`] with the same `F_lo` and `F`.
    pub fn mlp_h_v4(instance: u16, n_vars: u32, h_frac: u32, f_lo: u32, f: u32, m: MlpH) -> Self {
        let mut c = Self::mlp_h_v3(instance, n_vars, h_frac, m);
        c.b1 = Some(B1Form { f_lo, f });
        c
    }

    /// Block variables of form B1: `n_h - n_c`.
    pub fn n_b(&self) -> Option<usize> {
        let m = self.mlph.as_ref()?;
        self.n().checked_sub(m.n_c as usize)
    }

    /// The `Y` family: the table depth, keyed 8 bits = fp8, 16 bits = bf16.
    /// Option (c) at `mlp.h` is in the depth-16 family (spec 10.18 (c8)).
    pub fn fam(&self) -> u8 {
        if self.mlph.is_some() { TYPE_BF16 } else { self.p.q.ty }
    }
    pub fn n(&self) -> usize {
        self.p.n_vars as usize
    }
    pub fn sat(&self) -> bool {
        self.p.q.saturable == 1
    }
    pub fn committed_w(&self) -> bool {
        self.p.w_mode == WMODE_COMMITTED
    }
    /// Limb widths per leg: `g1`, `g2`, then `g3` at a saturable site.
    pub fn legs(&self, rt: u32) -> Vec<Vec<u32>> {
        let r = self.table.r_bits;
        let mut v = vec![range::limb_widths(r, rt), range::limb_widths(r, rt)];
        if self.sat() {
            v.push(range::limb_widths(WB, rt));
        }
        v
    }
    /// Committed limbs per leg.
    pub fn committed_limbs(&self, rt: u32) -> usize {
        self.legs(rt).iter().map(|l| l.len() - 1).sum()
    }
    /// Cast stack slots: `w` (if committed), then the committed limbs.
    pub fn stack_slots(&self, rt: u32) -> usize {
        self.committed_w() as usize + self.committed_limbs(rt) + self.b1.is_some() as usize
    }
    /// DS atoms: `w, L, H, [SP, SN]`, then the committed limbs.
    pub fn n_atoms(&self, rt: u32) -> usize {
        3 + 2 * self.sat() as usize + self.committed_limbs(rt) + 9 * self.b1.is_some() as usize
    }
}

/// The legs `g1, g2, [g3]` of 1.6.3 from the atom values.
pub fn legs_of<T: Field>(sat: bool, w: T, l: T, h: T, sp: T, sn: T) -> Vec<T> {
    if sat {
        let t = T::one() - sp - sn;
        vec![t * (w - l), t * (h - w), sp * (w - l) + sn * (h - w)]
    } else {
        vec![w - l, h - w]
    }
}

/// Every limb value of a leg `g` from its committed limbs (9.1 layout): the
/// top limb is `2^(-RT (k-1)) (g - sum_i 2^(RT i) l_i)`.
pub fn limbs_of<T: Field>(g: T, committed: &[T], rt: u32) -> Vec<T> {
    let two_rt = T::from(2u64).pow([rt as u64]);
    let mut acc = T::zero();
    let mut sc = T::one();
    for &l in committed {
        acc += sc * l;
        sc *= two_rt;
    }
    let mut v = committed.to_vec();
    v.push((g - acc) * sc.inverse().expect("2^k != 0"));
    v
}

/// A layer slice: cast instances and requant heads.
#[derive(Clone, Debug)]
pub struct LayerStmt {
    pub layer: u16,
    /// `RT` (24 in production; test builds may use a smaller one).
    pub rt: u32,
    /// `HidingPolicy` byte (9.1); it sets the hiding class, never a shape.
    pub policy: u8,
    pub casts: Vec<CastInst>,
    pub reqs: Vec<ReqInst>,
    /// The exp heads (row 4), if the slice has any.
    pub exp: Option<ExpLayer>,
    /// C2' (spec 10.7; GF(p^3), open profile): X1 commits every cast `Y`
    /// family as 1 commitment (oracle 2), X3 `Y_lo` and `Y_hi` as 1 (oracle
    /// 3), P2 has 1 main root; their `Y` openings become column claims.
    pub c2p: bool,

    pub version: u8,
}

/// One instance in layer table order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Cast(usize),
    /// Exp head `h` (all its blocks).
    Exp(usize),
    Req(usize),
}

/// One tree of an FT batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tree {
    RangeWit {
        inst: usize,
        leg: usize,
        limb: usize,
        rep: usize,
    },
    ReqWit {
        head: usize,
        leg: usize,
        rep: usize,
    },
    CodeWit {
        inst: usize,
        rep: usize,
    },
    /// Form B1 limb tree of `l_limb` (`limb` 0..3, depth `n_b`).
    B1Limb {
        inst: usize,
        limb: usize,
        rep: usize,
    },
    YTab {
        ty: u8,
        rep: usize,
    },
    RangeTab {
        rep: usize,
    },
    /// The `lo` (`hi = false`) or `hi` tree of exp block `(head, block)`.
    ExpWit {
        head: usize,
        block: usize,
        hi: bool,
        rep: usize,
    },
    /// `TabExp` on `Y_lo` (`hi = false`) or `Z0` on `Y_hi`.
    ExpTab {
        hi: bool,
        rep: usize,
    },
}

impl Tree {
    /// A prologue range witness tree of repetition `r`?
    pub fn is_range_wit(&self, r: usize) -> bool {
        matches!(*self, Tree::RangeWit { rep, .. } | Tree::ReqWit { rep, .. } | Tree::B1Limb { rep, .. } if rep == r)
    }
}

/// The H-7 budget of one slot of a commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotBudget {
    pub id: CommitId,
    pub slot: usize,
    /// The slot's own element variables.
    pub n_s: usize,
    /// Distinct disclosed points, plus 2 per FT tree per repetition that
    /// reads the slot at its leaf layer.
    pub m_s: usize,
    /// DS instances with the slot as an atom.
    pub d_s: usize,
    /// The sum of their public degrees `d_i` (a round discloses `d_i`).
    pub deg: usize,
}

impl SlotBudget {
    /// `k (m_s + n_s sum_i d_i) < 2^(n_s)`, `k` the extension degree.
    pub fn ok(&self, k: usize) -> bool {
        let need = (k as u128) * (self.m_s as u128 + self.n_s as u128 * self.deg as u128);
        self.n_s >= 127 || need < 1u128 << self.n_s
    }
    pub fn need(&self, k: usize) -> usize {
        k * (self.m_s + self.n_s * self.deg)
    }
}

impl LayerStmt {
    /// Exp head count: at exact `0xF6` where `ex.d` is omitted (`is_empty()`), uses `reqs.len()`.
    pub fn exp_heads(&self) -> usize {
        self.exp.as_ref().map_or(0, |e| {
            if zkml_verifier::fasr_next::is_v6zk(self.version) && e.d.is_empty() {
                self.reqs.len()
            } else {
                e.heads()
            }
        })
    }

    /// Body order: casts of rows 1-3 (`n1_wide` .. `v`), the exp heads
    /// (row 4), the requant heads (row 7), then the other casts; instance
    /// order inside each part.
    pub fn units(&self) -> Vec<Unit> {
        let early = |i: usize| self.casts[i].p.kind <= cast_kind::V;
        let n = self.casts.len();
        let mut u: Vec<Unit> = (0..n).filter(|&i| early(i)).map(Unit::Cast).collect();
        let nh = self.exp_heads();
        u.extend((0..nh).map(Unit::Exp));
        u.extend((0..self.reqs.len()).map(Unit::Req));
        u.extend((0..n).filter(|&i| !early(i)).map(Unit::Cast));
        u
    }
    /// Requant leg widths of head `h`.
    pub fn req_widths(&self, h: usize) -> [u32; requant::N_LEGS] {
        self.reqs[h].leg_widths(self.rt)
    }
    /// `W'`: every leg width below `RT` used by the layer.
    pub fn widths(&self) -> Vec<u32> {
        let mut w: Vec<u32> = self
            .casts
            .iter()
            .flat_map(|c| c.legs(self.rt).into_iter().flatten())
            .chain((0..self.reqs.len()).flat_map(|h| self.req_widths(h)))
            .chain(self.casts.iter().filter(|c| c.b1.is_some()).flat_map(|_| b1::LIMB_W))
            .filter(|&b| b < self.rt)
            .collect();
        w.sort_unstable_by(|a, b| b.cmp(a));
        w.dedup();
        w
    }
    /// `Y` families ([`CastInst::fam`]) with at least one instance, fp8
    /// (depth 8) first.
    pub fn families(&self) -> Vec<u8> {
        [TYPE_FP8, TYPE_BF16]
            .into_iter()
            .filter(|t| self.casts.iter().any(|c| c.fam() == *t))
            .collect()
    }
    /// Instances of one family, in instance order.
    pub fn family(&self, ty: u8) -> Vec<usize> {
        (0..self.casts.len())
            .filter(|&i| self.casts[i].fam() == ty)
            .collect()
    }
    /// The auditor-held statement version.
    pub fn stmt_version(&self) -> u8 {
        self.version
    }
    /// Every code table the slice reads, for `global/code_tables`: option
    /// (c) contributes its sub-tables, keyed `(fp8, f, 0)` (spec 9.3).
    pub fn code_tables(&self) -> Vec<&CodeTable> {
        self.casts
            .iter()
            .flat_map(|c| match &c.mlph {
                Some(m) => m.subs.iter().collect::<Vec<_>>(),
                None => vec![&c.table],
            })
            .collect()
    }
    /// Instances of depth `n` (the slots of `C_n`), in body order.
    pub fn code_stack(&self, n: usize) -> Vec<usize> {
        self.units()
            .into_iter()
            .filter_map(|u| match u {
                Unit::Cast(i) if self.casts[i].n() == n => Some(i),
                _ => None,
            })
            .collect()
    }
    /// Index of the `X2` (`cast_kind::X2`, instance `0`) cast in `self.casts`, if present.
    pub fn x2_cast_index(&self) -> Option<usize> {
        x2_cast_idx(&self.casts)
    }

    /// Index of the `X3` (`cast_kind::X3`, instance `0`) cast in `self.casts`, if present.
    pub fn x3_cast_index(&self) -> Option<usize> {
        x3_cast_idx(&self.casts)
    }

    pub fn c2p_y_cols(&self, oracle: u8, k: usize) -> Vec<(CommitId, usize, u32)> {
        let mut v = Vec::new();
        let sink = n3_sink_live(self);
        let extra_groups = if sink { n3_sink_count_at(self.version) } else { 0 };
        match (oracle, &self.exp) {
            (C2P_CAST_Y, _) => {
                for ty in self.families() {
                    let n = code_bits_of(ty) as u32;
                    let extra = if ty == TYPE_BF16 { extra_groups } else { 0 };
                    let slots = (2 * self.family(ty).len() + extra) * k;
                    v.extend((0..slots).map(|s| (CommitId::Y(ty), s, n)));
                }
            }
            (C2P_EXP_Y, Some(ex)) => {
                v.extend((0..k).map(|s| (CommitId::YLo, s, ex.lb)));
                v.extend((0..k).map(|s| (CommitId::YHi, s, ex.hb)));
            }
            _ => {}
        }
        v
    }
    /// Offset of the first `Y_rho` coordinate column for `site` in Oracle 2 when the N3 sink is live:
    /// - `0xF6` (`X3` only): `26 << 16 = 1,703,936`;
    /// - `0xF7` `X2`: `24 << 16 = 1,572,864`;
    /// - `0xF7` `X3`: `27 << 16 = 1,769,472`.
    pub fn c2p_y_rho_offset_site(
        &self,
        k: usize,
        site: crate::fasr_next::n3_iface::N3LayerSite,
    ) -> Option<u64> {
        if !n3_sink_live(self) {
            return None;
        }
        let site_idx = if zkml_verifier::fasr_next::is_v7zk(self.version) {
            match site {
                crate::fasr_next::n3_iface::N3LayerSite::X2 => 0,
                crate::fasr_next::n3_iface::N3LayerSite::X3 => 1,
            }
        } else {
            if site != crate::fasr_next::n3_iface::N3LayerSite::X3 {
                return None;
            }
            0
        };
        let base_slot = (2 * self.family(TYPE_BF16).len() + site_idx) * k;
        self.c2p_layout(C2P_CAST_Y, k)
            .into_iter()
            .find(|s| s.id == CommitId::Y(TYPE_BF16) && s.slot == base_slot)
            .map(|s| s.offset)
    }
    /// Offset of the `X3` `Y_rho` coordinate columns in Oracle 2 when the N3 sink is live
    /// (`1,703,936 = 26 << 16` at `0xF6`; `1,769,472 = 27 << 16` at `0xF7`).
    pub fn c2p_y_rho_offset(&self, k: usize) -> Option<u64> {
        self.c2p_y_rho_offset_site(k, crate::fasr_next::n3_iface::N3LayerSite::X3)
    }
    /// Cells of the C2' cast-`Y` commitment used BEFORE the `Y_rho` columns; `None` when the N3
    /// sink is not live. At `1x4096x16`: `1,651,200` at `0xF6` (regular BF16 + FP8), `1,572,864`
    /// (`24 << 16`) at `0xF7` (large-first regular BF16 before `Y_rho_X2`).
    pub fn c2p_y_cells_before_rho(&self, k: usize) -> Option<u64> {
        if !n3_sink_live(self) {
            return None;
        }
        if zkml_verifier::fasr_next::is_v7zk(self.version) {
            let rho_start = self.c2p_y_rho_offset_site(k, crate::fasr_next::n3_iface::N3LayerSite::X2)?;
            return Some(
                self.c2p_layout(C2P_CAST_Y, k)
                    .into_iter()
                    .filter(|s| s.offset < rho_start)
                    .map(|s| s.offset + (1u64 << s.log_size))
                    .max()
                    .unwrap_or(0),
            );
        }
        let base_slot = 2 * self.family(TYPE_BF16).len() * k;
        Some(
            self.c2p_layout(C2P_CAST_Y, k)
                .into_iter()
                .filter(|s| !(s.id == CommitId::Y(TYPE_BF16) && s.slot >= base_slot))
                .map(|s| s.offset + (1u64 << s.log_size))
                .max()
                .unwrap_or(0),
        )
    }
    /// The slots of C2' `Y` commitment `oracle` ([`c2p_pack`]).
    pub fn c2p_layout(&self, oracle: u8, k: usize) -> Vec<ColSlot> {
        c2p_pack(&self.c2p_y_cols(oracle, k))
    }
    /// Distinct cast depths, increasing.
    pub fn cast_depths(&self) -> Vec<usize> {
        let mut d: Vec<usize> = self.casts.iter().map(|c| c.n()).collect();
        d.sort_unstable();
        d.dedup();
        d
    }
    fn group(trees: Vec<(usize, Tree)>) -> Vec<(usize, Vec<Tree>)> {
        let mut depths: Vec<usize> = trees.iter().map(|t| t.0).collect();
        depths.sort_unstable();
        depths.dedup();
        depths
            .into_iter()
            .map(|d| (d, trees.iter().filter(|t| t.0 == d).map(|t| t.1).collect()))
            .collect()
    }
    /// Prologue range witness trees, by depth (B-1 order inside).
    pub fn prologue_trees(&self, reps: usize) -> Vec<(usize, Vec<Tree>)> {
        let mut v = Vec::new();
        for u in self.units() {
            match u {
                Unit::Cast(i) => {
                    let c = &self.casts[i];
                    for (leg, limbs) in c.legs(self.rt).iter().enumerate() {
                        for limb in 0..limbs.len() {
                            for rep in 0..reps {
                                let t = Tree::RangeWit {
                                    inst: i,
                                    leg,
                                    limb,
                                    rep,
                                };
                                v.push((c.n(), t));
                            }
                        }
                    }
                    if let Some(nb) = c.b1.and(c.n_b()) {
                        for limb in 0..b1::LIMB_W.len() {
                            for rep in 0..reps {
                                v.push((nb, Tree::B1Limb { inst: i, limb, rep }));
                            }
                        }
                    }
                }
                Unit::Req(h) => {
                    for leg in 0..requant::N_LEGS {
                        for rep in 0..reps {
                            v.push((self.reqs[h].n(), Tree::ReqWit { head: h, leg, rep }));
                        }
                    }
                }
                Unit::Exp(_) => {}
            }
        }
        Self::group(v)
    }
    /// Epilogue trees, by depth: witness trees in unit order (exp blocks:
    /// `lo` then `hi` off exact `0xF6`; at exact `0xF6`, clear exp trees are
    /// absent and replaced by the W6 masked exp LS pair tail), then fp8 Y,
    /// bf16 Y, `TabExp`/`Z0` (off exact `0xF6`), range.
    pub fn epilogue_trees(&self, reps: usize) -> Vec<(usize, Vec<Tree>)> {
        let v6 = zkml_verifier::fasr_next::is_v6zk(self.version);
        let mut v = Vec::new();
        for u in self.units() {
            match u {
                Unit::Cast(i) => {
                    for rep in 0..reps {
                        v.push((self.casts[i].n(), Tree::CodeWit { inst: i, rep }));
                    }
                }
                Unit::Exp(head) => {
                    if v6 {
                        continue;
                    }
                    let Some(ex) = self.exp.as_ref() else {
                        continue;
                    };
                    for block in 0..ex.blocks().len() {
                        for hi in [false, true] {
                            for rep in 0..reps {
                                let t = Tree::ExpWit {
                                    head,
                                    block,
                                    hi,
                                    rep,
                                };
                                v.push((ex.n_b(block), t));
                            }
                        }
                    }
                }
                Unit::Req(_) => {}
            }
        }
        for ty in self.families() {
            for rep in 0..reps {
                v.push((code_bits_of(ty), Tree::YTab { ty, rep }));
            }
        }
        if !v6 {
            if let Some(ex) = &self.exp {
                for (hi, d) in [(false, ex.lb), (true, ex.hb)] {
                    for rep in 0..reps {
                        v.push((d as usize, Tree::ExpTab { hi, rep }));
                    }
                }
            }
        }
        for rep in 0..reps {
            v.push((self.rt as usize + 1, Tree::RangeTab { rep }));
        }
        Self::group(v)
    }

    /// H-7 budgets of every slot of every commitment, from this schedule
    /// (`k` = degree of `E`). Zero slots and extension cells are not listed.
    pub fn slot_budgets(&self, k: usize, reps: usize) -> Vec<SlotBudget> {
        let r2 = 2 * reps;
        let mut v = Vec::new();
        // `ds`: the degree of each DS instance with the slot as an atom.
        let mut put = |id, slot, n_s, m_s, ds: &[usize]| {
            v.push(SlotBudget {
                id,
                slot,
                n_s,
                m_s,
                d_s: ds.len(),
                deg: ds.iter().sum(),
            })
        };
        for (i, c) in self.casts.iter().enumerate() {
            let legs = c.legs(self.rt);
            // Form B1 raises the DS to degree 3 (spec 11.3 (e5)).
            let cd = [if c.sat() || c.b1.is_some() { 3 } else { 2 }];
            let mut s = 0;
            if c.committed_w() {
                // The final, and each leg's top-limb tree.
                put(CommitId::CastStack(i), s, c.n(), 1 + r2 * legs.len(), &cd);
                s += 1;
            }
            for l in &legs {
                for _ in 0..l.len() - 1 {
                    // The final, its own tree and the leg's top-limb tree.
                    put(CommitId::CastStack(i), s, c.n(), 1 + r2 * 2, &cd);
                    s += 1;
                }
            }
            if let Some(nb) = c.b1.and(c.n_b()) {
                // OH at rho_D; sig, v, t, P_hi, P_lo at rho_hi; l0, l1, l2 at
                // rho_hi and in their own tree (H-7 rows owed by INT, 11.9).
                put(CommitId::CastStack(i), s, c.n(), 1, &cd);
                for k in 0..5 {
                    put(CommitId::B1Blk(i), k, nb, 1, &cd);
                }
                for k in 0..3 {
                    put(CommitId::B1Lmb(i), k, nb, 1 + r2, &cd);
                }
            }
        }
        for n in self.cast_depths() {
            for (s, _) in self.code_stack(n).iter().enumerate() {
                // The `zeta` opening and the `c` tree.
                put(CommitId::Code(n), s, n, 1 + r2, &[]);
            }
        }
        for h in 0..self.reqs.len() {
            let n = self.reqs[h].n();
            // Trees: sigma in A'_hi, B'_hi; m_lo, m_hi in own, A'_hi, B'_hi;
            // A'_lo in own, A'_hi; B'_lo in own, B'_hi.
            for (s, trees) in [2usize, 3, 3, 2, 2].into_iter().enumerate() {
                put(CommitId::Req(h), s, n, 1 + r2 * trees, &[3]);
            }
        }
        for ty in self.families() {
            let slots = 2 * self.family(ty).len() * k;
            for s in 0..slots {
                // 2 slot_vals points and the table tree; 1 DS (X7).
                put(CommitId::Y(ty), s, code_bits_of(ty), 2 + r2, &[2]);
            }
        }
        if let Some(ex) = &self.exp {
            let nh = self.exp_heads();
            for h in 0..nh {
                for b in 0..ex.blocks().len() {
                    let (id, n) = (CommitId::ExpBlock(h, b), ex.n_b(b));
                    // lo, hi: the final, the zeta opening and the own tree.
                    put(id, 0, n, 2 + r2, &[exp::EXP_DEGREE]);
                    put(id, 1, n, 2 + r2, &[exp::EXP_DEGREE]);
                    // att: the final.
                    put(id, 2, n, 1, &[exp::EXP_DEGREE]);
                }
            }
            // Every smax_b final and the X0 final.
            let n_smax = ex.log_s + ceil_log2(nh);
            let nb_tot = nh * ex.blocks().len();
            put(CommitId::Smax, 0, n_smax, nb_tot + 1, &[2]);
            for s in 0..k {
                // 2 slot_vals points and the table tree; Y_lo is a DS atom.
                put(CommitId::YLo, s, ex.lb as usize, 2 + r2, &[2]);
                put(CommitId::YHi, s, ex.hb as usize, 2 + r2, &[]);
            }
        }
        // The opening and the range table tree.
        put(CommitId::Mr, 0, self.rt as usize + 1, 1 + r2, &[]);
        v
    }
}

/// The incoming claim `(r_out, y)` of one instance (cast or requant).
#[derive(Clone, Debug)]
pub struct CastClaim<C> {
    pub r_out: Vec<C>,
    pub y: C,
}

/// The body DS of one instance (cast C3-C4, requant Q3-Q4).
#[derive(Clone, Debug)]
pub struct CastBodyProof<C> {
    pub rounds: Vec<Vec<C>>,
    pub finals: Vec<C>,
}

/// One inner-product DS of a type (X7) and its `Y` slot values.
#[derive(Clone, Debug)]
pub struct IpProof<C> {
    pub rounds: Vec<Vec<C>>,
    /// `Y1_i, Y2_i` per instance of the type.
    pub finals: Vec<C>,
    /// Every non-zero `Y` slot at the DS end, in slot order.
    pub slot_vals: Vec<C>,
}

#[derive(Clone, Debug)]
pub struct LayerProof<C> {
    pub prologue: Vec<FtBatchProof<C>>,
    pub casts: Vec<CastBodyProof<C>>,
    pub reqs: Vec<CastBodyProof<C>>,
    /// Per type of [`LayerStmt::families`].
    pub y_roots: Vec<Root>,
    pub epilogue: Vec<FtBatchProof<C>>,
    /// Per type: the `Y` slot values at `zeta(m)`.
    pub y_vals_zeta: Vec<Vec<C>>,
    pub ip: Vec<IpProof<C>>,
    /// The exp heads and their epilogue part (if the slice has exp).
    pub exp: Option<ExpProof<C>>,
    /// Statement version 4 (spec 11.9b (a)): every FT batch as 1 stacked
    /// batch, prologue batches then epilogue batches; `prologue` and
    /// `epilogue` are then empty. Empty below version 4.
    pub stacks: Vec<StackProof<C>>,
}

/// Exact `0xF6` T39b: the [`LayerProof`] lists that no check reads on that path must be empty.
/// Every field is named (no `..`), so a new field does not compile until it is classed here.
pub fn t39b_unread_screen<C>(pr: &LayerProof<C>) -> Result<(), &'static str> {
    use crate::fasr_next::t39b_specs as t39s;
    // read on this path: casts and reqs (outer counts, req rounds), y_roots, ip, exp
    let LayerProof { prologue, casts, reqs, y_roots: _, epilogue, y_vals_zeta, ip: _, exp: _, stacks } = pr;
    if !(prologue.is_empty() && epilogue.is_empty() && stacks.is_empty()) {
        return Err(t39s::NAME_T39B_FT_PRESENT);
    }
    if y_vals_zeta.iter().any(|v| !v.is_empty()) {
        return Err(t39s::NAME_T39B_YZETA_PRESENT);
    }
    for c in casts {
        let CastBodyProof { rounds, finals } = c;
        if !rounds.is_empty() || !finals.is_empty() {
            return Err(t39s::NAME_T39B_CAST_RF_PRESENT);
        }
    }
    for r in reqs {
        let CastBodyProof { rounds: _, finals } = r;
        if !finals.is_empty() {
            return Err(t39s::NAME_T39B_REQ_FINALS_PRESENT);
        }
    }
    Ok(())
}

/// The claims a layer emits: `w~(rho_D)` per cast (C6; the caller applies
/// the public scale), `num~(rho_D)` per requant head (Q5), and the score
/// claim `v5` per exp block (E5, `h` then `b`; the caller subtracts the
/// causal mask MLE and applies `c_inv`).
#[derive(Clone, Debug)]
pub struct LayerOut<C> {
    pub casts: Vec<EvalClaim<C>>,
    pub reqs: Vec<EvalClaim<C>>,
    pub scores: Vec<EvalClaim<C>>,
}

/// What C4 leaves for the epilogue.
#[derive(Clone)]
struct BodyOut<C> {
    rho: Vec<C>,
    w: C,
    l: C,
    h: C,
    sp: C,
    sn: C,
    /// Form B1: the DS final of `t`, the `POW` claim value (11.3 (e6)).
    pow: Option<C>,
}

/// `sum_j eq(s, j) v_j` over `2^s.len()` slots (missing slots are 0).
fn slot_combine<C: ChallengeField>(s: &[C], v: &[C]) -> C {
    let mut acc = C::zero();
    for (j, &vj) in v.iter().enumerate() {
        let mut e = C::one();
        for (b, &sb) in s.iter().enumerate() {
            e *= if (j >> b) & 1 == 1 { sb } else { C::one() - sb };
        }
        acc += e * vj;
    }
    acc
}

/// A `Y` opening at `rho` with slot values `vals`. Under `c2p` the slot
/// point is still drawn (the transcript moves only at X1 and X3) and each
/// Open the first `prefix_slots` columns of stack `id` under C2' (or all slots when `prefix_slots`
/// is `None`), used by X7 when Oracle 2 also holds the trailing `Y_rho` sink columns at `0xF6` `L-1`.
fn open_y_prefix<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    st: &LayerStmt,
    rho: &[C],
    vals: &[C],
    ch: &mut F,
    pcs: &mut P,
    site: Site,
    prefix_slots: Option<usize>,
) -> Option<()> {
    if !st.c2p {
        return open_stack(id, st.policy, rho, vals, ch, pcs, site);
    }
    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(vals.len()));
    let o = c2p_oracle(id);
    let mut cols: Vec<ColSlot> = st
        .c2p_layout(o, C::DEGREE)
        .into_iter()
        .filter(|s| s.id == id)
        .collect();
    if let Some(n) = prefix_slots {
        if cols.len() < n {
            return reject(Site::ProofShape);
        }
        cols.truncate(n);
    }
    if cols.len() != vals.len() {
        return reject(Site::ProofShape);
    }
    let mut ok = true;
    for s in &cols {
        if s.log_size as usize != rho.len() {
            return reject(Site::ProofShape);
        }
        ok &= pcs.claim(o, s, rho, vals[s.slot]);
    }
    check(site, ok)
}

/// column is 1 claim on its C2' commitment with its own value.
pub(crate) fn open_y<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    st: &LayerStmt,
    rho: &[C],
    vals: &[C],
    ch: &mut F,
    pcs: &mut P,
    site: Site,
) -> Option<()> {
    open_y_prefix(id, st, rho, vals, ch, pcs, site, None)
}

/// Squeeze the slot point and open a stack at `rho`.
fn open_stack<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    policy: u8,
    rho: &[C],
    vals: &[C],
    ch: &mut F,
    pcs: &mut P,
    site: Site,
) -> Option<()> {
    let sigma = ceil_log2(vals.len());
    let s: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma);
    let value = slot_combine(&s, vals);
    let mut pt = rho.to_vec();
    pt.extend_from_slice(&s);
    pt.extend(std::iter::repeat_n(C::zero(), zero_ext(rho.len() + sigma)));
    check(site, pcs.open(id, hides(id, policy), &pt, value))
}

/// `Y~ = sum_c X^c v_c` for each run of `k` slot values.
fn combine_coords<C: ChallengeField>(v: &[C]) -> Vec<C> {
    v.chunks_exact(C::DEGREE)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(C::zero(), |a, (i, &x)| a + C::basis(i) * x)
        })
        .collect()
}

/// `sum P_t / Q_t`.
fn frac_sum<C: ChallengeField>(pq: &[[C; 2]]) -> Option<C> {
    // N / D with one inverse: `N/D + p/q = (N q + p D) / (D q)`; D is 0 iff some Q_t is 0 (then `None`, as the
    // per-term inverse gave).
    let (mut n, mut d) = (C::zero(), C::one());
    for r in pq {
        n = n.mul_fast(r[1]) + r[0].mul_fast(d);
        d = d.mul_fast(r[1]);
    }
    Some(n.mul_fast(d.inverse()?))
}

/// Prologue outputs: the range challenges and every leaf claim.
struct Prologue<C> {
    mu: Vec<C>,
    gam: Vec<C>,
    leaf: Vec<(Tree, [C; 2], [C; 2])>,
    zeta: Vec<(usize, Vec<C>)>,
}

impl<C: ChallengeField> Prologue<C> {
    /// C2 / Q1: `lambda_t = gamma_R - mu_R b_t - q_t~` per tree `t` (widths
    /// `ws`), equal over repetitions, with `p_t~ = 1`.
    fn lambdas(&self, ws: &[u32], tree: impl Fn(usize, usize) -> Tree) -> Option<Vec<C>> {
        let mut out = Vec::with_capacity(ws.len());
        for (t, &b) in ws.iter().enumerate() {
            let mut lam: Option<C> = None;
            for rep in 0..self.mu.len() {
                let want = tree(t, rep);
                let Some((_, _, lf)) = self.leaf.iter().find(|x| x.0 == want) else {
                    return reject(Site::ProofShape);
                };
                check(Site::RangeLeafP, lf[0] == C::one())?;
                let l = self.gam[rep] - self.mu[rep] * embed::<C>(b as i128) - lf[1];
                if let Some(prev) = lam {
                    check(Site::RangeRepsEqual, prev == l)?;
                }
                lam.get_or_insert(l);
            }
            out.push(lam?);
        }
        Some(out)
    }
    fn zeta(&self, n: usize) -> Option<&Vec<C>> {
        match self.zeta.iter().find(|z| z.0 == n) {
            Some((_, z)) => Some(z),
            None => reject(Site::ProofShape),
        }
    }
}

/// Requant body Q0-Q5 of head `h`; returns the `num` claim.
fn verify_req_body<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    h: usize,
    cl: &CastClaim<C>,
    bp: &CastBodyProof<C>,
    pro: &Prologue<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<EvalClaim<C>> {
    let ri = &st.reqs[h];
    let n = ri.n();
    if !dropped(UnitKind::Req, h) {
        ch.absorb(REQ_PARAMS, &ri.p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(REQ_CLAIM, &cb);
    }
    let ws = st.req_widths(h);
    let lambda = pro.lambdas(&ws, |leg, rep| Tree::ReqWit { head: h, leg, rep })?;
    let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
    let bt: Vec<C> = challenges(ch, REQ_BATCH, requant::N_LEGS + 2);
    let (delta, nu, eps) = (&bt[..requant::N_LEGS], bt[6], bt[7]);
    let two_out = pow2::<C>(ri.p.out_frac as i64);
    let claim = delta
        .iter()
        .zip(&lambda)
        .fold(C::zero(), |a, (d, l)| a + *d * *l)
        + eps * two_out * cl.y;
    // L6 MREQCAST: at the live form the head is a masked FULL unit (`mu_t`, `eps`, `d' + 1` values per round,
    // closing `sigma` on the mask cells) whose incoming `y` is the masked `A_wo(h)`; else the clear rounds.
    let full = if full_units::live() {
        let kind = full_units::Kind::Wo(h);
        Some(full_units::or_reject(full_units::read_unit(ch, full_units::layer_of(st.layer), kind.place(), kind, claim, n, &bp.rounds), Site::ReqFinal)?)
    } else {
        None
    };
    let (rho, fin) = match &full {
        Some(rd) => (rd.point.clone(), rd.v),
        None => verify_rounds(claim, n, 3, &bp.rounds, ch)?,
    };
    if bp.finals.len() != requant::N_ATOMS {
        return reject(Site::ProofShape);
    }
    absorb_ext(ch, SC_FINALS, &bp.finals);
    let a = &bp.finals;
    let (sg, mlo, mhi, alo, blo, z) = (a[0], a[1], a[2], a[3], a[4], a[5]);
    let (d, dh) = ri.d_at(&rho)?;
    let gs = req_legs(st.rt, sg, mlo, mhi, alo, blo, z, d, dh);
    let lin = delta
        .iter()
        .zip(&gs)
        .fold(C::zero(), |acc, (dt, g)| acc + *dt * *g);
    let m = mlo + pow2::<C>(st.rt as i64) * mhi;
    let f = eq_eval(pro.zeta(n)?, &rho)? * lin
        + nu * eq_eval(&tau, &rho)? * sg * (sg - C::one())
        + eps * eq_eval(&cl.r_out, &rho)? * (C::one() - sg - sg) * m;
    match full {
        // the receiver weight `beta = eps_RB 2^out_frac` (T36 model table); `f` is `phi` of the unit
        Some(rd) => full_units::or_reject(full_units::close_unit(rd, f, cl.y, &cl.r_out, eps * two_out), Site::ReqFinal)?,
        None => check(Site::ReqFinal, f == fin)?,
    }
    let mut vals = a[..requant::N_SLOTS].to_vec();
    vals.resize(8, C::zero());
    open_stack(
        CommitId::Req(h),
        st.policy,
        &rho,
        &vals,
        ch,
        pcs,
        Site::ReqOpen,
    )?;
    let scale = pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
    Some(EvalClaim {
        point: rho,
        value: z * scale,
    })
}

/// Option (c) at `mlp.h` (spec v1.3.5 10.18 (c0)-(c4), 1.3 rows 11 and 14),
/// before any challenge: rule L6' (a P1 ledger row), then, right after the
/// `hfracs`, `F` and each `f_b` in `[10, 53]` by name, then the instance.
pub fn screen_mlph(c: &CastInst) -> Option<()> {
    let Some(m) = &c.mlph else {
        return Some(());
    };
    check(Site::MlpHRow, c.p.wide_frac == m.h_an)?;
    if let Some(b) = &c.b1 {
        return screen_b1(c, m, b);
    }
    let n = c.p.n_vars;
    let blocks = n.checked_sub(m.n_c).filter(|&b| b < 32).map(|b| 1usize << b);
    if blocks != Some(m.hfracs.len()) {
        return reject(Site::Statement);
    }
    let dom = CAST_FRAC_MIN..=CAST_FRAC_MAX;
    check(Site::MlpHFracF, dom.contains(&m.f_max()))?;
    check(Site::MlpHBlockFrac, m.hfracs.iter().all(|&f| f >= CAST_FRAC_MIN))?;
    let rows_ok = c.table.rows.len() == 1 << MLPH_TABLE_BITS && m.fset.len() * 256 <= c.table.rows.len();
    if !m.in_domain() || c.p.q.f != m.f_max() || !c.p.site_ok_at(STMT_V3) || !rows_ok {
        return reject(Site::Statement);
    }
    Some(())
}

/// Form B1 (spec 11.3 (e1), (e2)), after P1 and before any challenge: the 3
/// ledger screens, each by name, then the instance: no block fracs, the
/// table of `[F_lo, F]`, at least 1 block variable.
fn screen_b1(c: &CastInst, m: &MlpH, b: &B1Form) -> Option<()> {
    super::b1::screen_hfrac_range(b.f_lo, b.f)?;
    let n_b = c.n_b().filter(|&nb| nb >= 1 && nb < 32);
    let fset_ok = b.f.checked_sub(b.f_lo).is_some_and(|d| m.fset.len() == d as usize + 1) && m.f_max() == b.f;
    let rows_ok = c.table.rows.len() == 1 << MLPH_TABLE_BITS;
    if n_b.is_none() || !m.hfracs.is_empty() || !m.jb.is_empty() || !fset_ok || !m.in_domain() || !rows_ok {
        return reject(Site::Statement);
    }
    if c.p.q.f != b.f || !c.p.site_ok_at(STMT_V3) {
        return reject(Site::Statement);
    }
    Some(())
}

/// The cast site rules of the auditor-held statement version, before any
/// challenge. Option (c) first (its named refusals). Version 3: exactly 1
/// option (c) `mlp.h` and every other instance on the version 3 registry
/// (`StmtVerForm`); version 2: no option (c) (`StmtVersion`).
pub(crate) fn screen_casts(st: &LayerStmt) -> Option<()> {
    let sv = st.stmt_version();
    check(Site::StmtVersion, sv == STMT_V2 || zkml_verifier::fasr_next::base_version(sv) == STMT_V3 || zkml_verifier::fasr_next::base_version(sv) == STMT_V4)?;
    // The SiLU arm (11.2): the table at the version-4 gate only; a port
    // lookup at version 4 (no table) or a table elsewhere is "SiLU arm
    // mismatch" (site `StmtVerForm`); the digest is the auditor's (`Statement`).
    if zkml_verifier::fasr_next::base_version(sv) >= STMT_V3 {
        let arm_ok = |c: &CastInst| c.silu.is_some() == (zkml_verifier::fasr_next::base_version(sv) == STMT_V4 && c.p.kind == cast_kind::GATE);
        check(Site::StmtVerForm, st.casts.iter().all(arm_ok))?;
    }
    for c in &st.casts {
        if let Some(t) = &c.silu {
            check(
                Site::Statement,
                t.rank.len() == 256 && crate::stmt_v13::silu_digest(&t.rank) == t.digest,
            )?;
        }
    }
    // Option (c) is the version-3 form, B1 the version-4 form (spec 11.1).
    let (v4, opt_c) = (zkml_verifier::fasr_next::base_version(sv) == STMT_V4, |c: &CastInst| c.mlph.is_some() && c.b1.is_none());
    if zkml_verifier::fasr_next::base_version(sv) >= STMT_V3 {
        check(Site::StmtVerForm, !st.casts.iter().any(|c| if v4 { opt_c(c) } else { c.b1.is_some() }))?;
    }
    for c in &st.casts {
        screen_mlph(c)?;
    }
    // The B1 limb trees are 24, 24 and 14 bits wide: they need RT = 24.
    if st.casts.iter().any(|c| c.b1.is_some()) && st.rt != range::RT {
        return reject(Site::Statement);
    }
    let nh = st.casts.iter().filter(|c| c.mlph.is_some()).count();
    if sv == STMT_V2 {
        check(Site::StmtVersion, nh == 0)?;
    }
    let plain_bad = |c: &CastInst| {
        c.mlph.is_none() && (!c.p.site_ok_at(sv) || (zkml_verifier::fasr_next::base_version(sv) >= STMT_V3 && c.p.kind == cast_kind::H))
    };
    if zkml_verifier::fasr_next::base_version(sv) == STMT_V3 || zkml_verifier::fasr_next::base_version(sv) == STMT_V4 {
        let v2_form = st.casts.iter().any(plain_bad);
        check(Site::StmtVerForm, nh >= 1 && !v2_form)?;
    }
    if nh > 1 || st.casts.iter().any(plain_bad) {
        return reject(Site::Statement);
    }
    Some(())
}

/// Statement screen, before any challenge.
fn screen<C: ChallengeField>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    reps: usize,
) -> Option<()> {
    let nc = st.casts.len();
    // An empty slice is refused; a requant-only slice (one plug point) is not.
    let empty = nc == 0 && st.exp.is_none() && st.reqs.is_empty();
    if !rt_ok(st.rt) || empty {
        return reject(Site::Statement);
    }
    screen_casts(st)?;
    if commit_ids(st).is_none() {
        return reject(Site::Statement);
    }
    // C2' only at GF(p^3), never under a hiding policy, and with a cast
    // family and an exp head: oracles 2 and 3 carry claims (spec 10.7).
    if st.c2p && (C::DEGREE != 3 || st.policy != 0 || st.families().is_empty() || st.exp.is_none()) {
        return reject(Site::Statement);
    }
    for (h, ri) in st.reqs.iter().enumerate() {
        if ri.p.head as usize != h {
            return reject(Site::Statement);
        }
        match ri.screen_at(st.rt, !TEST_BUILD, st.version) {
            Ok(()) => {}
            Err(ReqRefusal::Params) => return reject(Site::ReqParams),
            Err(ReqRefusal::Denom) => return reject(Site::ReqDenom),
            Err(ReqRefusal::FracOrder) => check(Site::ReqFracOrder, false)?,
        }
    }
    let bad = |cs: &[CastClaim<C>], ns: &mut dyn Iterator<Item = usize>| {
        cs.iter().any(|c| Some(c.r_out.len()) != ns.next())
    };
    if claims.len() != nc
        || req_claims.len() != st.reqs.len()
        || bad(claims, &mut st.casts.iter().map(|c| c.n()))
        || bad(req_claims, &mut st.reqs.iter().map(|r| r.n()))
    {
        return reject(Site::Statement);
    }
    match &st.exp {
        Some(ex) => {
            let nh = st.exp_heads();
            ex.screen_at(st.version, nh)?;
            let v6 = zkml_verifier::fasr_next::is_v6zk(st.version);
            let wrong_d = |h: usize| !v6 && st.reqs[h].d != ex.d_rows(h);
            if exp_claims.len() != nh
                || exp_claims.iter().any(|c| c.r_out.len() != 2 * ex.log_s)
                || (!st.reqs.is_empty() && (st.reqs.len() != nh || (0..nh).any(wrong_d)))
            {
                return reject(Site::Statement);
            }
        }
        None if !exp_claims.is_empty() => return reject(Site::Statement),
        None => {}
    }
    for b in st.slot_budgets(C::DEGREE, reps) {
        if hides(b.id, st.policy) {
            check(Site::HidingBudget, b.ok(C::DEGREE))?;
        }
    }
    Some(())
}

/// [`screen`] without the incoming claims (the staged verifier checks each
/// claim's arity when its unit runs).
fn screen_stmt<C: ChallengeField>(st: &LayerStmt, reps: usize) -> Option<()> {
    let nc = st.casts.len();
    let empty = nc == 0 && st.exp.is_none() && st.reqs.is_empty();
    if !rt_ok(st.rt) || empty {
        return reject(Site::Statement);
    }
    screen_casts(st)?;
    if commit_ids(st).is_none() {
        return reject(Site::Statement);
    }
    // C2' only at GF(p^3), never under a hiding policy, and with a cast
    // family and an exp head: oracles 2 and 3 carry claims (spec 10.7).
    if st.c2p && (C::DEGREE != 3 || st.policy != 0 || st.families().is_empty() || st.exp.is_none()) {
        return reject(Site::Statement);
    }
    for (h, ri) in st.reqs.iter().enumerate() {
        if ri.p.head as usize != h {
            return reject(Site::Statement);
        }
        match ri.screen_at(st.rt, !TEST_BUILD, st.version) {
            Ok(()) => {}
            Err(ReqRefusal::Params) => return reject(Site::ReqParams),
            Err(ReqRefusal::Denom) => return reject(Site::ReqDenom),
            Err(ReqRefusal::FracOrder) => check(Site::ReqFracOrder, false)?,
        }
    }
    if let Some(ex) = &st.exp {
        let nh = st.exp_heads();
        ex.screen_at(st.version, nh)?;
        let v6 = zkml_verifier::fasr_next::is_v6zk(st.version);
        let wrong_d = |h: usize| !v6 && st.reqs[h].d != ex.d_rows(h);
        if !st.reqs.is_empty() && (st.reqs.len() != nh || (0..nh).any(wrong_d)) {
            return reject(Site::Statement);
        }
    }
    for b in st.slot_budgets(C::DEGREE, reps) {
        if hides(b.id, st.policy) {
            check(Site::HidingBudget, b.ok(C::DEGREE))?;
        }
    }
    Some(())
}

/// Phase-1 commitment ids of the slice (spec 1.3, 9.1): `l << 16 | pos`,
/// `pos` counting the commitments in table order from 0. From the statement
/// alone, so the verifier names every P2 root; `None` past 2^16 positions.
pub fn commit_ids(st: &LayerStmt) -> Option<Vec<(CommitId, u32)>> {
    let mut v: Vec<CommitId> = Vec::new();
    let nh = st.exp_heads();
    for u in st.units() {
        match u {
            Unit::Exp(h) => {
                let nbh = st.exp.as_ref()?.blocks().len();
                v.extend((0..nbh).map(|b| CommitId::ExpBlock(h, b)));
                if h + 1 == nh {
                    v.push(CommitId::Smax);
                }
            }
            Unit::Cast(i) if st.casts[i].b1.is_some() => {
                v.extend([CommitId::CastStack(i), CommitId::B1Blk(i), CommitId::B1Lmb(i)])
            }
            Unit::Cast(i) if st.casts[i].stack_slots(st.rt) > 0 => v.push(CommitId::CastStack(i)),
            Unit::Cast(_) => {}
            Unit::Req(h) => v.push(CommitId::Req(h)),
        }
    }
    v.extend(st.cast_depths().into_iter().map(CommitId::Code));
    v.push(CommitId::Mr);
    if v.len() > 1 << 16 {
        return None;
    }
    let l16 = (st.layer as u32) << 16;
    Some(v.into_iter().enumerate().map(|(pos, id)| (id, l16 | pos as u32)).collect())
}

/// The P2 root ids the O-14 guard waits for: every phase-1 id, or under
/// C2' the 1 main root.
fn p2_ids(st: &LayerStmt) -> Option<Vec<u32>> {
    if st.c2p {
        return Some(vec![c2p_main_frame_id(st.layer)?]);
    }
    Some(commit_ids(st)?.into_iter().map(|x| x.1).collect())
}

/// Do the masked weight sum-checks run in the guarded span of this slice
/// (statement version 4 under the private-weights profile)? Then the A14
/// order rules (CC-14) are live on the verifier's own guard.
pub fn masked_arm_on(st: &LayerStmt) -> bool {
    zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4
        && crate::privacy_profile::active() == zkml_verifier::profile::Profile::PrivateWeights
}

/// The O-14 rules of one layer slice.
pub fn order_rules(st: &LayerStmt) -> OrderRules {
    order_rules_for(st, masked_arm_on(st))
}

/// [`order_rules`] with the masked arm as an argument, so tests cover both.
pub fn order_rules_for(st: &LayerStmt, msc: bool) -> OrderRules {
    // Under C2' every family shares 1 root, and Y_lo, Y_hi share 1.
    let (cast_ls_roots, exp_roots) = match st.c2p {
        true => (st.families().len().min(1), 1),
        false => (st.families().len(), 2),
    };
    let ex = st.exp.as_ref();
    OrderRules {
        p2: None,
        // exact 0xF6 has no clear `exp/denom` frame: Den binds in the C2' main root
        needs_denom: (ex.is_some() || !st.reqs.is_empty()) && !zkml_verifier::fasr_next::is_v6zk(st.stmt_version()),
        hfracs: st
            .casts
            .iter()
            .find_map(|c| c.mlph.as_ref().filter(|_| c.b1.is_none()))
            .map(|m| m.payload(st.layer)),
        cast_ls_roots,
        all_ls_roots: cast_ls_roots + exp_roots * ex.is_some() as usize,
        nb: ex.map_or(0, |e| e.nb()),
        nbh: ex.map_or(0, |e| e.blocks().len()),
        msc,
    }
}

/// Verify a slice without exp heads (see [`verify_layer`]).
pub fn verify_cast_layer<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    pr: &LayerProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<LayerOut<C>> {
    verify_layer(st, claims, req_claims, &[], pr, ch, pcs)
}

pub fn verify_layer<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    pr: &LayerProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<LayerOut<C>> {
    let mut none = |_: BodyEvent<'_, C>, _: &mut dyn FsChain| Some(());
    verify_layer_hooked(st, claims, req_claims, exp_claims, pr, ch, pcs, &mut none)
}

/// A claim the body emits (C6, Q5, E5), handed to the caller's binder at
/// once, on the chain, before the next unit draws a challenge.
#[derive(Clone, Copy, Debug)]
pub enum BodyEvent<'a, C> {
    Cast(usize, &'a EvalClaim<C>),
    Req(usize, &'a EvalClaim<C>),
    ExpBlock(usize, usize, &'a EvalClaim<C>),
}

/// The caller's binders: run one on each emitted claim; `None` refuses.
pub type BodyHook<'a, C> = &'a mut dyn FnMut(BodyEvent<'_, C>, &mut dyn FsChain) -> Option<()>;

/// [`verify_layer`] with a binder for every emitted claim, run in place.
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_hooked<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    pr: &LayerProof<C>,
    ch: &mut F,
    pcs: &mut P,
    hook: BodyHook<'_, C>,
) -> Option<LayerOut<C>> {
    let reps = if C::DEGREE == 2 { 2 } else { 1 };
    screen(st, claims, req_claims, exp_claims, reps)?;
    let mut v = LayerV::begin(st, pr, ch)?;
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                let c6 = v.cast(i, &claims[i], pcs)?;
                hook(BodyEvent::Cast(i, &c6), v.chain())?;
            }
            Unit::Req(h) => {
                let q5 = v.req(h, &req_claims[h], pcs)?;
                hook(BodyEvent::Req(h, &q5), v.chain())?;
            }
            Unit::Exp(h) => {
                let mut blk = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
                    hook(BodyEvent::ExpBlock(h, b, c), ch)
                };
                v.exp_head(h, &exp_claims[h], pcs, &mut blk)?;
            }
        }
    }
    v.finish(pcs)
}

/// A statement or proof that a staged verifier borrows or shares.
pub enum Held<'a, T> {
    Ref(&'a T),
    Arc(std::sync::Arc<T>),
}

impl<T> std::ops::Deref for Held<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Held::Ref(r) => r,
            Held::Arc(a) => a,
        }
    }
}

/// A layer whose P2 ran at `v_p2` under the O-14 guard (see [`LayerV::p2`]);
/// the guard stays on the chain until [`LayerV::finish`].
pub struct LayerP2<'a, F: FsChain> {
    st: Held<'a, LayerStmt>,
    g: OrderGuard<'a, F>,
}

impl<'a, F: FsChain> LayerP2<'a, F> {
    /// The guarded chain between P2 and the first unit.
    pub fn chain(&mut self) -> &mut dyn FsChain {
        &mut self.g
    }

    /// Proof shape and the prologue, at the first unit.
    pub fn begin<C: ChallengeField>(self, pr: &'a LayerProof<C>) -> Option<LayerV<'a, C, F>> {
        LayerV::prologue(self.st, Held::Ref(pr), self.g, None)
    }

    /// [`LayerP2::begin`] on a shared proof (the layer then owns its data).
    pub fn begin_shared<C: ChallengeField>(self, pr: std::sync::Arc<LayerProof<C>>) -> Option<LayerV<'a, C, F>> {
        LayerV::prologue(self.st, Held::Arc(pr), self.g, None)
    }

    /// [`LayerP2::begin_shared`] with the layer's `T39bLayerWire` (the only exact `0xF6` entry).
    pub fn begin_shared_t39b<C: ChallengeField>(
        self,
        pr: std::sync::Arc<LayerProof<C>>,
        t39b: std::sync::Arc<T39bLayerWire<C>>,
    ) -> Option<LayerV<'a, C, F>> {
        LayerV::prologue(self.st, Held::Arc(pr), self.g, Some(Held::Arc(t39b)))
    }
}

/// One layer verified in stages (spec 1.2.1 LayerCtx and EpilogueSink): the
/// prologue at [`LayerV::begin`], each body unit when its incoming claim
/// arrives (in the order the caller fixes, each unit once), the epilogue at
/// [`LayerV::finish`], which reads every unit's record in table order.
pub struct LayerV<'a, C: ChallengeField, F: FsChain> {
    st: Held<'a, LayerStmt>,
    pr: Held<'a, LayerProof<C>>,
    g: OrderGuard<'a, F>,
    reps: usize,
    pro: Prologue<C>,
    cast_cl: Vec<Option<CastClaim<C>>>,
    body: Vec<Option<BodyOut<C>>>,
    req_out: Vec<Option<EvalClaim<C>>>,
    exp_out: Vec<Option<Vec<BlockOut<C>>>>,
    scores: Vec<Vec<EvalClaim<C>>>,
    t39b: Option<Held<'a, T39bLayerWire<C>>>,
    t39s: Option<crate::fasr_next::t39b_specs::T39bLayerState<C>>,
    v6_heads: Vec<Option<V6HeadStage>>,
}

/// Exact `0xF6`: a head ran twice, a head is missing at the Den core, or the masked head count
/// differs from the statement.
pub const NAME_V6_HEAD_STAGE: &str = "0xF6 masked exp head staged twice or missing, or head count differs from H";

/// Exact `0xF6`: 1 head's masked E3 Phase B and its `av` claim `(r_out, a, r_t)`, staged at the
/// head's place on the layer chain for the Den core after the epilogue.
#[derive(Clone, Debug)]
pub struct V6HeadStage {
    pub pb: exp::ExpHeadMaskedPhaseB<crate::goldilocks::Goldilocks3>,
    pub av: (Vec<crate::goldilocks::Goldilocks3>, crate::goldilocks::Goldilocks3, crate::goldilocks::Goldilocks3),
}

/// The exact `0xF6` part of [`LayerV::epilogue`]: the T39b layer state and wire for E2-E5 at the
/// FT position, and the X7 receivers for E6.
struct T39bEpi<'w, C: ChallengeField> {
    ts: &'w mut crate::fasr_next::t39b_specs::T39bLayerState<C>,
    w: &'w T39bLayerWire<C>,
    x7: crate::fasr_next::t39b_specs::T39bX7<C>,
}

impl<'a, C: ChallengeField, F: FsChain> LayerV<'a, C, F> {
    /// Statement screen, proof shape and the prologue (1.5.5). The caller
    /// has absorbed P1-P3. The chain runs under an O-14 guard until finish.
    pub fn begin(st: &'a LayerStmt, pr: &'a LayerProof<C>, ch: &'a mut F) -> Option<Self> {
        Self::begin_with(st, pr, ch, None)
    }

    /// [`LayerV::begin`] with the layer's `T39bLayerWire`, carried beside the Den wire (exact `0xF6`).
    pub fn begin_t39b(st: &'a LayerStmt, pr: &'a LayerProof<C>, t39b: &'a T39bLayerWire<C>, ch: &'a mut F) -> Option<Self> {
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        screen_stmt::<C>(st, reps)?;
        let g = OrderGuard::new(ch, order_rules(st));
        Self::prologue(Held::Ref(st), Held::Ref(pr), g, Some(Held::Ref(t39b)))
    }

    /// The layer's `T39bLayerWire`, if it entered through a T39b door.
    pub fn t39b_wire(&self) -> Option<&T39bLayerWire<C>> {
        self.t39b.as_deref()
    }

    /// [`LayerV::begin`] with the caller's P2 (every root, `exp/denom`,
    /// `global/code_tables`) run through the O-14 guard, which then holds
    /// `rg/mu` until every id of [`commit_ids`] was absorbed (spec 2.4).
    pub fn begin_with_p2(
        st: &'a LayerStmt,
        pr: &'a LayerProof<C>,
        ch: &'a mut F,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<Self> {
        Self::begin_with(st, pr, ch, Some(p2))
    }

    /// P2 at its own place (spec 2.5 `v_p2`), before any challenge that
    /// depends on it: the statement screen, then the caller's P2 through the
    /// O-14 guard. [`LayerP2::begin`] runs the prologue later, at the first
    /// unit; the guard refuses any squeeze on the chain before P2 is whole.
    pub fn p2(
        st: &'a LayerStmt,
        ch: &'a mut F,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<LayerP2<'a, F>> {
        let rules = Self::p2_rules(st)?;
        Self::p2_on(Held::Ref(st), OrderGuard::new(ch, rules), p2)
    }

    /// [`LayerV::p2`] on a shared statement and an owned chain handle, so
    /// the returned state borrows nothing.
    pub fn p2_shared(
        st: std::sync::Arc<LayerStmt>,
        ch: F,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<LayerP2<'a, F>> {
        let rules = Self::p2_rules(&st)?;
        Self::p2_on(Held::Arc(st), OrderGuard::owned(ch, rules), p2)
    }

    fn p2_rules(st: &LayerStmt) -> Option<OrderRules> {
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        screen_stmt::<C>(st, reps)?;
        let mut rules = order_rules(st);
        rules.p2 = Some(p2_ids(st)?);
        Some(rules)
    }

    fn p2_on(
        st: Held<'a, LayerStmt>,
        mut g: OrderGuard<'a, F>,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<LayerP2<'a, F>> {
        p2(&mut g);
        Some(LayerP2 { st, g })
    }

    fn begin_with(
        st: &'a LayerStmt,
        pr: &'a LayerProof<C>,
        ch: &'a mut F,
        p2: Option<&mut dyn FnMut(&mut dyn FsChain)>,
    ) -> Option<Self> {
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        screen_stmt::<C>(st, reps)?;
        let mut rules = order_rules(st);
        if p2.is_some() {
            rules.p2 = Some(p2_ids(st)?);
        }
        let mut g = OrderGuard::new(ch, rules);
        if let Some(p2) = p2 {
            p2(&mut g);
        }
        Self::prologue(Held::Ref(st), Held::Ref(pr), g, None)
    }

    /// Proof shape and the prologue (1.5.5) on the guarded chain `g`.
    fn prologue(
        hst: Held<'a, LayerStmt>,
        hpr: Held<'a, LayerProof<C>>,
        mut g: OrderGuard<'a, F>,
        t39b: Option<Held<'a, T39bLayerWire<C>>>,
    ) -> Option<Self> {
        use crate::fasr_next::t39b_specs as t39s;
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        let ch = &mut g;
        let (st, pr) = (&*hst, &*hpr);
        // T39b entry screen (exact 0xF6), before any transcript event; inert at every other byte.
        let ft_present = !(pr.stacks.is_empty() && pr.prologue.is_empty() && pr.epilogue.is_empty());
        let t39b_on = match t39s::t39b_entry_screen(st.stmt_version(), st.layer, ft_present, t39b.as_deref().map(|w| w.layer)) {
            Ok(on) => on,
            Err(name) => return t39s::refuse_named(name, Site::ProofShape),
        };
        // The T39b form reads neither the Y(zeta) lists nor the cast bodies: they must be empty.
        if t39b_on {
            if let Err(name) = t39b_unread_screen(pr) {
                eprintln!("[T39B_VERIFY] REFUSED {name}");
                return t39s::refuse_named(name, Site::ProofShape);
            }
        }
        let nc = st.casts.len();
        let fams = st.families();
        let pro_t = st.prologue_trees(reps);
        let epi = st.epilogue_trees(reps);
        let stacked = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
        let shape_ft = if t39b_on {
            true
        } else if stacked {
            pr.prologue.is_empty() && pr.epilogue.is_empty() && pr.stacks.len() == pro_t.len() + epi.len()
        } else {
            pr.stacks.is_empty() && pr.prologue.len() == pro_t.len() && pr.epilogue.len() == epi.len()
        };
        if !shape_ft
            || pr.casts.len() != nc
            || pr.reqs.len() != st.reqs.len()
            || pr.y_roots.len() != fams.len()
            || pr.y_vals_zeta.len() != fams.len()
            || pr.ip.len() != fams.len()
            || pr.exp.is_some() != st.exp.is_some()
        {
            return reject(Site::ProofShape);
        }
        if let (Some(ex), Some(ep)) = (&st.exp, &pr.exp) {
            if zkml_verifier::fasr_next::is_v6zk(st.version) {
                let sm = st.c2p.then(|| crate::skel::full::c2p_main(st).0.main.find(CommitId::Smax, 0).map(|s| s.log_size)).flatten();
                if let Err(name) = exp::v6_exp_wire_screen(ex, st.exp_heads(), sm, ep) {
                    return t39s::refuse_named(name, Site::ProofShape);
                }
            } else if ep.heads.len() != st.exp_heads() {
                return reject(Site::ProofShape);
            }
        }
        // C2': 1 X1 root and 1 X3 root, repeated in the proof; unequal
        // copies are refused before the first challenge.
        if st.c2p {
            let x1 = pr.y_roots.iter().all(|r| *r == pr.y_roots[0]);
            let x3 = pr.exp.as_ref().map_or(true, |ep| ep.epi.y_lo_root == ep.epi.y_hi_root);
            if !(x1 && x3) {
                return reject(Site::ProofShape);
            }
        }

        // Exact 0xF6 under FullV: `msc/root6` is framed on `t` right after `BR14`, before this span.
        let root6_drv = crate::skel::v4drv::installed() && crate::skel::v4drv::with(|v| Ok(v.msc_root6().is_some())) == Some(true);
        if t39b_on && (root6_drv || REPLAY_ROOT6.with(std::cell::Cell::get)) {
            ch.note_outer_absorb(MSC_ROOT6);
        }
        // ---- prologue (1.5.5): mu, gamma, then the range witness batches
        let mu: Vec<C> = challenges(ch, RG_MU, reps);
        let gam: Vec<C> = challenges(ch, RG_GAMMA, reps);
        let mut pro = Prologue {
            mu,
            gam,
            leaf: Vec::new(),
            zeta: Vec::new(),
        };
        // S5 order at exact 0xF6: RP, RLD18, RLD23 and the receiver stage; no clear FT path.
        let t39s_state = if t39b_on {
            let (Some(&mu0), Some(&gam0), Some(w)) = (pro.mu.first(), pro.gam.first(), t39b.as_deref()) else {
                return reject(Site::ProofShape);
            };
            match t39s::verify_t39b_prologue(st, w, mu0, gam0, ch) {
                Ok(s) => Some(s),
                Err((name, why)) => {
                    eprintln!("[T39B_VERIFY] {why}");
                    return t39s::refuse_named(name, Site::Statement);
                }
            }
        } else {
            None
        };
        for (bi, (d, trees)) in pro_t.iter().enumerate().filter(|_| !t39b_on) {
            // Every prologue tree is a range witness: numerator 1 is public.
            let (out, roots) = if stacked {
                let b = &pr.stacks[bi];
                (verify_ft_stacked(trees.len(), *d, b, &|_, _| Public::Num(C::one()), ch)?, b.roots.clone())
            } else {
                let b = &pr.prologue[bi];
                (verify_ft_batch(trees.len(), *d, b, ch)?, b.roots.clone())
            };
            for (k, t) in trees.iter().enumerate() {
                pro.leaf.push((*t, roots[k], out.leaves[k]));
            }
            pro.zeta.push((*d, out.zeta));
        }

        let (nc, nr) = (st.casts.len(), st.reqs.len());
        let nh = st.exp_heads();
        Some(LayerV {
            st: hst,
            pr: hpr,
            g,
            reps,
            pro,
            cast_cl: vec![None; nc],
            body: vec![None; nc],
            req_out: vec![None; nr],
            exp_out: vec![None; nh],
            scores: vec![Vec::new(); nh],
            t39b,
            t39s: t39s_state,
            v6_heads: (0..nh).map(|_| None).collect(),
        })
    }

    /// The guarded chain, for a binder that runs between units.
    pub fn chain(&mut self) -> &mut dyn FsChain {
        &mut self.g
    }

    /// The verified RP `G_N3` handoff of this layer for Mode T, once
    /// ([`crate::fasr_next::t39b_specs::T39bLayerState::take_gn3`]); refused off a T39b layer.
    pub fn take_gn3_leaf(
        &mut self,
    ) -> Result<crate::fasr_next::n3_slot0::mode_t::GroupLeaf, crate::fasr_next::t39b_specs::T39bRefusal> {
        let layer = u32::from(self.st.layer);
        match self.t39s.as_mut() {
            Some(ts) => ts.take_gn3(layer),
            None => Err((crate::fasr_next::t39b_specs::NAME_T39B_GN3, format!("no T39b state layer {layer}"))),
        }
    }

    /// The verified RP `G_N3` `WitLeafSink::Column` `(offset, width)` certificate of this layer for
    /// `0xF7` Mode T v2 (`X3`), once ([`crate::fasr_next::t39b_specs::T39bLayerState::take_gn3_col_cert`]).
    pub fn take_gn3_col_cert(
        &mut self,
    ) -> Result<Vec<(u64, u32)>, crate::fasr_next::t39b_specs::T39bRefusal> {
        let layer = u32::from(self.st.layer);
        match self.t39s.as_mut() {
            Some(ts) => ts.take_gn3_col_cert(layer),
            None => Err((crate::fasr_next::t39b_specs::NAME_T39B_GN3, format!("no T39b state layer {layer}"))),
        }
    }

    /// Site-keyed verified RP `G_N3` `WitLeafSink::Column` `(offset, width)` certificate of this
    /// layer (`[0..85]` for `X3`, `[85..170]` for `X2` at `0xF7` Step C), each consumed once.
    pub fn take_gn3_col_cert_site(
        &mut self,
        site: crate::fasr_next::n3_iface::N3LayerSite,
    ) -> Result<Vec<(u64, u32)>, crate::fasr_next::t39b_specs::T39bRefusal> {
        let layer = u32::from(self.st.layer);
        match self.t39s.as_mut() {
            Some(ts) => ts.take_gn3_col_cert_site(layer, site),
            None => Err((crate::fasr_next::t39b_specs::NAME_T39B_GN3, format!("no T39b state layer {layer}"))),
        }
    }

    /// Cast `i`, C0-C5 on its incoming claim; returns the C6 claim.
    pub fn cast<P: Pcs<C>>(
        &mut self,
        i: usize,
        cl: &CastClaim<C>,
        pcs: &mut P,
    ) -> Option<EvalClaim<C>> {
        let (st, pr) = (&*self.st, &*self.pr);
        let ok = i < st.casts.len() && self.body[i].is_none();
        if !ok || cl.r_out.len() != st.casts[i].n() {
            return reject(Site::Statement);
        }
        if self.t39s.is_some() {
            return self.cast_t39b(i, cl);
        }
        if st.casts[i].b1.is_some() {
            return self.cast_b1(i, cl, pcs);
        }
        let (pro, ch) = (&self.pro, &mut self.g);
        let inst = &st.casts[i];
        let n = inst.n();
        if !dropped(UnitKind::Cast, i) {
            ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(CAST_CLAIM, &cb);
        }
        // C2: lambda_t per limb tree, equal over repetitions.
        let legs = inst.legs(st.rt);
        let ws: Vec<u32> = legs.iter().flatten().copied().collect();
        let flat: Vec<(usize, usize)> = legs
            .iter()
            .enumerate()
            .flat_map(|(leg, l)| (0..l.len()).map(move |limb| (leg, limb)))
            .collect();
        let lambda = pro.lambdas(&ws, |t, rep| {
            let (leg, limb) = flat[t];
            Tree::RangeWit {
                inst: i,
                leg,
                limb,
                rep,
            }
        })?;
        // C3: delta per limb tree, then the DS.
        let delta: Vec<C> = challenges(ch, CAST_BATCH, lambda.len());
        let claim = delta
            .iter()
            .zip(&lambda)
            .fold(C::zero(), |a, (d, l)| a + *d * *l);
        let degree = if inst.sat() { 3 } else { 2 };
        let bp = &pr.casts[i];
        let (rho, fin) = verify_rounds(claim, n, degree, &bp.rounds, ch)?;
        if bp.finals.len() != inst.n_atoms(st.rt) {
            return reject(Site::ProofShape);
        }
        absorb_ext(ch, SC_FINALS, &bp.finals);
        // C4: F(rho) from the atoms.
        let a = &bp.finals;
        let (w, l, h) = (a[0], a[1], a[2]);
        let (sp, sn, mut k) = if inst.sat() {
            (a[3], a[4], 5)
        } else {
            (C::zero(), C::zero(), 3)
        };
        let gs = legs_of(inst.sat(), w, l, h, sp, sn);
        let mut ells: Vec<C> = Vec::with_capacity(lambda.len());
        for (g, ws) in gs.iter().zip(&legs) {
            let c = ws.len() - 1;
            ells.extend(limbs_of(*g, &a[k..k + c], st.rt));
            k += c;
        }
        let f = eq_eval(pro.zeta(n)?, &rho)?
            * delta
                .iter()
                .zip(&ells)
                .fold(C::zero(), |acc, (d, e)| acc + *d * *e);
        check(Site::CastFinal, f == fin)?;
        // C5: the cast stack at rho_D, values from the finals.
        if inst.stack_slots(st.rt) > 0 {
            let mut vals = Vec::new();
            if inst.committed_w() {
                vals.push(w);
            }
            vals.extend_from_slice(&a[3 + 2 * inst.sat() as usize..]);
            let id = CommitId::CastStack(i);
            open_stack(id, st.policy, &rho, &vals, ch, pcs, Site::CastOpen)?;
        }
        let c6 = EvalClaim {
            point: rho.clone(),
            value: w,
        };
        self.cast_cl[i] = Some(cl.clone());
        self.body[i] = Some(BodyOut {
            rho,
            w,
            l,
            h,
            sp,
            sn,
            pow: None,
        });
        Some(c6)
    }

    /// Cast `i` at exact `0xF6` (S5 U1-U3): `CAST_PARAMS` and `CAST_CLAIM` only, then the GATE
    /// RLD, or the 11 B1 lambdas and the B1 RLD; the C6 claim is the cast's receiver.
    fn cast_t39b(&mut self, i: usize, cl: &CastClaim<C>) -> Option<EvalClaim<C>> {
        use crate::fasr_next::t39b_specs as t39s;
        use crate::fasr_next::t39b_wire::RldKind;
        let st = &*self.st;
        let (Some(ts), Some(w)) = (self.t39s.as_mut(), self.t39b.as_deref()) else {
            return reject(Site::ProofShape);
        };
        let ch = &mut self.g;
        let inst = &st.casts[i];
        if !dropped(UnitKind::Cast, i) {
            ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(CAST_CLAIM, &cb);
        }
        let ran = match t39s::rld_of_cast(inst.p.kind, inst.p.instance) {
            Some(RldKind::Gate) => ts.verify_rld(st, RldKind::Gate, &w.gate, None, ch).map(|_| ()),
            Some(RldKind::B1) => {
                let lam = b1::squeeze_lambdas::<C, _>(ch);
                ts.verify_rld(st, RldKind::B1, &w.b1, Some(&lam), ch).map(|_| ())
            }
            Some(_) => Ok(()),
            None => Err((t39s::NAME_T39B_TREE_UNMAPPED, format!("cast {i} kind {:#04x} has no RLD", inst.p.kind))),
        };
        let (rho, [w6, l, h]) = match ran.and_then(|()| ts.cast_claim(st, i)) {
            Ok(x) => x,
            Err((name, why)) => {
                eprintln!("[T39B_VERIFY] {why}");
                return t39s::refuse_named(name, Site::Statement);
            }
        };
        let pow = ts.pow_hat(i);
        if pow.is_some() != inst.b1.is_some() {
            eprintln!("[T39B_VERIFY] cast {i} B1 form {} with POW receiver {}", inst.b1.is_some(), pow.is_some());
            return t39s::refuse_named(t39s::NAME_T39B_X7_RECV, Site::Statement);
        }
        self.cast_cl[i] = Some(cl.clone());
        self.body[i] = Some(BodyOut { rho: rho.clone(), w: w6, l, h, sp: C::zero(), sn: C::zero(), pow });
        Some(EvalClaim { point: rho, value: w6 })
    }

    /// `mlp.h` in form B1 (spec 11.3 (e)): the cast DS with the 11 B1 terms
    /// in round form (b), the B1 openings, the `POW` claim for the epilogue.
    fn cast_b1<P: Pcs<C>>(&mut self, i: usize, cl: &CastClaim<C>, pcs: &mut P) -> Option<EvalClaim<C>> {
        let (st, pr) = (&*self.st, &*self.pr);
        let (pro, ch) = (&self.pro, &mut self.g);
        let inst = &st.casts[i];
        let (n, rt) = (inst.n(), st.rt);
        let (Some(bf), Some(mh), Some(n_b)) = (inst.b1, inst.mlph.as_ref(), inst.n_b()) else {
            return reject(Site::Statement);
        };
        if !dropped(UnitKind::Cast, i) {
            ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(CAST_CLAIM, &cb);
        }
        // C2: lambda_t per cast limb tree, then the 3 B1 limb trees.
        let legs = inst.legs(rt);
        let ws: Vec<u32> = legs.iter().flatten().copied().collect();
        let flat: Vec<(usize, usize)> = legs
            .iter()
            .enumerate()
            .flat_map(|(leg, l)| (0..l.len()).map(move |limb| (leg, limb)))
            .collect();
        let lambda = pro.lambdas(&ws, |t, rep| {
            let (leg, limb) = flat[t];
            Tree::RangeWit { inst: i, leg, limb, rep }
        })?;
        let lam_l = pro.lambdas(&b1::LIMB_W, |limb, rep| Tree::B1Limb { inst: i, limb, rep })?;
        // C3: delta per limb tree, the 11 B1 lambdas, then the DS.
        let delta: Vec<C> = challenges(ch, CAST_BATCH, lambda.len());
        let lam = b1::squeeze_lambdas::<C, _>(ch);
        let claim = delta.iter().zip(&lambda).fold(b1::claim_of(&lam, bf.f, bf.f_lo), |a, (d, l)| a + *d * *l);
        let bp = &pr.casts[i];
        let (rho, fin) = b1::verify_rounds_b(claim, n, &bp.rounds, ch)?;
        if bp.finals.len() != inst.n_atoms(rt) {
            return reject(Site::ProofShape);
        }
        absorb_ext(ch, SC_FINALS, &bp.finals);
        // C4: finals OH, w, L, H, limbs, then sig, v, t, l0, l1, l2, P_hi, P_lo.
        let a = &bp.finals;
        let (oh, w, l, h) = (a[0], a[1], a[2], a[3]);
        let nl = inst.committed_limbs(rt);
        let (limbs, blk) = (&a[4..4 + nl], &a[4 + nl..]);
        let gs = legs_of(false, w, l, h, C::zero(), C::zero());
        let mut ells: Vec<C> = Vec::with_capacity(lambda.len());
        let mut k = 0;
        for (g, ws) in gs.iter().zip(&legs) {
            let c = ws.len() - 1;
            ells.extend(limbs_of(*g, &limbs[k..k + c], rt));
            k += c;
        }
        let n_c = n - n_b;
        let zeta = pro.zeta(n)?;
        let (e1, e2) = (eq_eval(zeta, &rho)?, eq_eval(&zeta[n_c..], &rho[n_c..])?);
        let mut atoms = vec![oh, w];
        atoms.extend_from_slice(blk);
        let c = b1::c_of::<C>(n_c).or_else(|| reject(Site::Statement))?;
        let cast_terms = delta.iter().zip(&ells).fold(C::zero(), |acc, (d, e)| acc + *d * *e);
        check(Site::CastFinal, b1::summand(&lam, c, e1, e2, &atoms) + e1 * cast_terms == fin)?;
        // C5: OH at rho_D with the limbs; the block columns at rho_hi; the
        // limbs of `l` at rho_hi and at zeta_R(n_b) (derived leaf claims).
        let rho_hi = &rho[n_c..];
        let mut vals = limbs.to_vec();
        vals.push(oh);
        open_stack(CommitId::CastStack(i), st.policy, &rho, &vals, ch, pcs, Site::CastOpen)?;
        let (sig, v, t, l012, ph, pl) = (blk[0], blk[1], blk[2], &blk[3..6], blk[6], blk[7]);
        open_stack(CommitId::B1Blk(i), st.policy, rho_hi, &[sig, v, t, ph, pl], ch, pcs, Site::CastOpen)?;
        open_stack(CommitId::B1Lmb(i), st.policy, rho_hi, l012, ch, pcs, Site::CastOpen)?;
        open_stack(CommitId::B1Lmb(i), st.policy, pro.zeta(n_b)?, &lam_l, ch, pcs, Site::CastOpen)?;
        let _ = mh;
        self.cast_cl[i] = Some(cl.clone());
        self.body[i] = Some(BodyOut {
            rho: rho.clone(),
            w,
            l,
            h,
            sp: C::zero(),
            sn: C::zero(),
            pow: Some(t),
        });
        Some(EvalClaim { point: rho, value: w })
    }

    /// Requant head `h`, Q0-Q4 on its incoming claim; returns the Q5 claim.
    pub fn req<P: Pcs<C>>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        pcs: &mut P,
    ) -> Option<EvalClaim<C>> {
        let st = &*self.st;
        let ok = h < st.reqs.len() && self.req_out[h].is_none();
        if !ok || cl.r_out.len() != st.reqs[h].n() {
            return reject(Site::Statement);
        }
        if self.t39s.is_some() {
            let o = self.req_t39b(h, cl)?;
            self.req_out[h] = Some(o.clone());
            return Some(o);
        }
        let o = verify_req_body(st, h, cl, &self.pr.reqs[h], &self.pro, &mut self.g, pcs)?;
        self.req_out[h] = Some(o.clone());
        Some(o)
    }

    /// Requant head `h` at exact `0xF6` (S5 U4): the masked FULL `wo` rounds only, no `SC_FINALS`;
    /// the close waits for F-1 in `finish`. Returns the RLD18 `z -> av_mm(h)` receiver claim.
    fn req_t39b(&mut self, h: usize, cl: &CastClaim<C>) -> Option<EvalClaim<C>> {
        use crate::fasr_next::t39b_specs as t39s;
        let st = &*self.st;
        let bp = &self.pr.reqs[h];
        let Some(ts) = self.t39s.as_mut() else {
            return reject(Site::ProofShape);
        };
        let ch = &mut self.g;
        let ri = &st.reqs[h];
        let n = ri.n();
        if !dropped(UnitKind::Req, h) {
            ch.absorb(REQ_PARAMS, &ri.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(REQ_CLAIM, &cb);
        }
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, REQ_BATCH, requant::N_LEGS + 2);
        let (nu, eps) = (bt[6], bt[7]);
        let w = eps * pow2::<C>(ri.p.out_frac as i64);
        let kind = full_units::Kind::Wo(h);
        let rd = full_units::or_reject(
            full_units::read_unit(ch, full_units::layer_of(st.layer), kind.place(), kind, w * cl.y, n, &bp.rounds),
            Site::ReqFinal,
        )?;
        if !bp.finals.is_empty() {
            return reject(Site::ProofShape);
        }
        let out = ts
            .defer_wo(st, h, rd, tau, cl.r_out.clone(), nu, eps, cl.y, w)
            .and_then(|()| ts.req_claim(h));
        match out {
            Ok((point, value)) => Some(EvalClaim { point, value }),
            Err((name, why)) => {
                eprintln!("[T39B_VERIFY] {why}");
                t39s::refuse_named(name, Site::Statement)
            }
        }
    }

    /// Exp head `h`, E1-E5 on its dense claim; `after` binds each block's E5
    /// claim on the chain. Returns the head's score claims.
    pub fn exp_head<P: Pcs<C>>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        pcs: &mut P,
        after: exp::BlockHook<'_, C>,
    ) -> Option<Vec<EvalClaim<C>>> {
        let (st, pr) = (&*self.st, &*self.pr);
        let (Some(ex), Some(ep)) = (st.exp.as_ref(), pr.exp.as_ref()) else {
            return reject(Site::Statement);
        };
        if zkml_verifier::fasr_next::is_v6zk(st.version) {
            return crate::fasr_next::t39b_specs::refuse_named(exp::NAME_EXP_CLEAR_V6, Site::Statement);
        }
        let ok = h < st.exp_heads() && self.exp_out[h].is_none();
        if !ok || cl.r_out.len() != 2 * ex.log_s {
            return reject(Site::Statement);
        }
        let hp = &ep.heads[h];
        let (o, s) =
            exp::verify_exp_head_hooked(ex, st.policy, h, cl, hp, &mut self.g, pcs, after)?;
        self.exp_out[h] = Some(o);
        self.scores[h] = s.clone();
        Some(s)
    }

    /// Exp head `h` in the form of the statement byte. Exact `0xF6` needs `v6 = Some((hp, av))`:
    /// the masked Phase B of `hp` on the layer chain at the head's place, `after` sees each block's
    /// masked E5 claim and its 3 score masks; the head is staged with its `av` claim for the Den
    /// core and leaves `BlockOut { rho, 0 }` (X7). Every other byte needs `None`: the clear E1-E5,
    /// `after` sees no masks.
    pub fn exp_head_any<P: Pcs<C>>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        v6: Option<(&exp::ExpHeadMaskedProof<crate::goldilocks::Goldilocks3>, (Vec<crate::goldilocks::Goldilocks3>, crate::goldilocks::Goldilocks3, crate::goldilocks::Goldilocks3))>,
        pcs: &mut P,
        after: exp::MaskedBlockHook<'_, C>,
    ) -> Option<Vec<EvalClaim<C>>> {
        use crate::goldilocks::Goldilocks3 as C3;
        let (st, pr) = (&*self.st, &*self.pr);
        if !zkml_verifier::fasr_next::is_v6zk(st.version) {
            if v6.is_some() {
                return reject(Site::Statement);
            }
            let mut clear = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| after(b, c, &[], ch);
            return self.exp_head(h, cl, pcs, &mut clear);
        }
        let named = |n: &'static str| crate::fasr_next::t39b_specs::refuse_named::<Vec<EvalClaim<C>>>(n, Site::Statement);
        let (Some(ex), Some(_)) = (st.exp.as_ref(), pr.exp.as_ref()) else {
            return reject(Site::Statement);
        };
        let Some((hp, av)) = v6 else {
            return named(NAME_V6_HEAD_STAGE);
        };
        let heads = st.exp_heads();
        if h >= heads || self.v6_heads[h].is_some() || self.exp_out[h].is_some() {
            return named(NAME_V6_HEAD_STAGE);
        }
        if C::DEGREE != 3 || cl.r_out.len() != 2 * ex.log_s || av.0.len() != cl.r_out.len() {
            return reject(Site::Statement);
        }
        let to_c = |x: C3| C::from_coords(&x.coords());
        if to_c(av.1) != Some(cl.y) || cl.r_out.iter().zip(&av.0).any(|(&x, &y)| to_c(y) != Some(x)) {
            return reject(Site::Statement);
        }
        let (map, log_n, _) = crate::skel::full::c2p_main(st);
        let mut hook = |b: usize, sc: &EvalClaim<C3>, masks: &[(u32, C3)], ch: &mut dyn FsChain| -> Option<()> {
            let point = sc.point.iter().map(|&x| to_c(x)).collect::<Option<Vec<C>>>()?;
            let sc_c = EvalClaim { point, value: to_c(sc.value)? };
            let m_c = masks.iter().map(|&(q, s)| Some((q, to_c(s)?))).collect::<Option<Vec<(u32, C)>>>()?;
            after(b, &sc_c, &m_c, ch)
        };
        let pb = match exp::verify_exp_head_v6_phase_b_hooked(st.version, ex, heads, &map, log_n, h, &av.0, av.1, hp, &mut self.g, &mut hook) {
            Ok(pb) => pb,
            Err(r) => {
                eprintln!("[T39B_VERIFY] 0xF6 E3 head {h} refused: {r:?}");
                return reject(Site::Statement);
            }
        };
        let nb = ex.blocks().len();
        if pb.head != h || pb.rhos.len() != nb || pb.scores.len() != nb {
            return reject(Site::ProofShape);
        }
        let mut outs = Vec::with_capacity(nb);
        for rho in &pb.rhos {
            let rho = rho.iter().map(|&x| to_c(x)).collect::<Option<Vec<C>>>()?;
            let z = C::zero();
            outs.push(BlockOut { rho, lo: z, hi: z, a: z, bz: z, smax: z });
        }
        let mut scores = Vec::with_capacity(nb);
        for sc in &pb.scores {
            let point = sc.point.iter().map(|&x| to_c(x)).collect::<Option<Vec<C>>>()?;
            scores.push(EvalClaim { point, value: to_c(sc.value)? });
        }
        self.exp_out[h] = Some(outs);
        self.scores[h] = scores.clone();
        self.v6_heads[h] = Some(V6HeadStage { pb, av });
        Some(scores)
    }

    /// Exact `0xF6`: every head's staged Phase B and `av` claim, in head order, before
    /// [`Self::finish_keep`]; refuses by name unless all `H` heads ran once.
    pub fn take_v6_stage(&mut self) -> Option<Vec<V6HeadStage>> {
        if !zkml_verifier::fasr_next::is_v6zk(self.st.version) {
            return reject(Site::Statement);
        }
        let staged: Option<Vec<V6HeadStage>> = self.v6_heads.iter_mut().map(Option::take).collect();
        match staged {
            Some(v) if !v.is_empty() && v.len() == self.st.exp_heads() => Some(v),
            _ => crate::fasr_next::t39b_specs::refuse_named(NAME_V6_HEAD_STAGE, Site::Statement),
        }
    }

    /// The epilogue (1.8.3), after every unit ran once; then the O-14 check.
    pub fn finish<P: Pcs<C>>(self, pcs: &mut P) -> Option<LayerOut<C>> {
        self.finish_keep(pcs).map(|(out, _)| out)
    }

    /// [`Self::finish`] that hands the order guard back (CC-14): the caller
    /// runs the layer C2' opening through it, then `check_after_opening`.
    pub fn finish_keep<P: Pcs<C>>(self, pcs: &mut P) -> Option<(LayerOut<C>, OrderGuard<'a, F>)> {
        let LayerV {
            st,
            pr,
            mut g,
            reps,
            pro,
            cast_cl,
            body,
            req_out,
            exp_out,
            scores,
            t39b,
            t39s,
            v6_heads,
        } = self;
        if v6_heads.iter().any(Option::is_some) {
            return crate::fasr_next::t39b_specs::refuse_named(NAME_V6_HEAD_STAGE, Site::Statement);
        }
        let claims: Vec<CastClaim<C>> = match cast_cl.into_iter().collect::<Option<_>>() {
            Some(c) => c,
            None => return reject(Site::Statement),
        };
        if req_out.iter().any(|o| o.is_none()) || exp_out.iter().any(|o| o.is_none()) {
            return reject(Site::Statement);
        }
        if let Some(w) = t39b {
            let Some(mut ts) = t39s else {
                return reject(Site::Statement);
            };
            let x7 = ts.x7_inputs();
            let x3_root = st.exp.as_ref().and(pr.exp.as_ref()).map(|ep| ep.epi.y_lo_root);
            let mut te = T39bEpi { ts: &mut ts, w: &w, x7 };
            let out = Self::epilogue(&st, &pr, &mut g, reps, &pro, &claims, body, req_out, exp_out, scores, pcs, Some(&mut te));
            let x7 = te.x7;
            let r = Self::finish_t39b(&st, &g, ts, x7, x3_root, out);
            return r.map(|o| (o, g));
        }
        let out = Self::epilogue(
            &st, &pr, &mut g, reps, &pro, &claims, body, req_out, exp_out, scores, pcs, None,
        );
        let fault = g.fault();
        let a14 = g.check_a14();
        let out = out?;
        a14?;
        check(Site::TranscriptOrder, fault.is_none())?;
        Some((out, g))
    }

    /// The end of the exact `0xF6` epilogue (E6 ran in [`LayerV::epilogue`]): the `OrderGuard`
    /// fault and A14 (named [`NAME_T39B_ORDER`](crate::fasr_next::t39b_specs::NAME_T39B_ORDER)),
    /// every X7 receiver read once, a planned `G_N3` read by Mode T, then the layer's 1 stage of
    /// its T39b `O_l` and `O_end` claims (`x3_root` locks a bundle with no Den part).
    fn finish_t39b(
        st: &LayerStmt,
        g: &OrderGuard<'a, F>,
        mut ts: crate::fasr_next::t39b_specs::T39bLayerState<C>,
        x7: crate::fasr_next::t39b_specs::T39bX7<C>,
        x3_root: Option<[u8; 32]>,
        out: Option<LayerOut<C>>,
    ) -> Option<LayerOut<C>> {
        use crate::fasr_next::t39b_specs as t39s;
        let out = out?;
        let layer = u32::from(st.layer);
        if let Err((name, why)) = t39s::order_verdict(g, st.layer) {
            eprintln!("[T39B_VERIFY] {why}");
            return t39s::refuse_named(name, Site::TranscriptOrder);
        }
        let staged = x7.check_all_used(layer).and_then(|()| ts.check_gn3_read(layer)).and_then(|()| {
            ts.claims.extend(x7.claims);
            ts.stage_lin(st, x3_root)
        });
        match staged {
            Ok((n_l, n_e)) => {
                eprintln!("[T39B_VERIFY] layer {layer} staged {n_l} O_l + {n_e} O_end claims, {} receivers", ts.staged);
                Some(out)
            }
            Err((name, why)) => {
                eprintln!("[T39B_VERIFY] {why}");
                t39s::refuse_named(name, Site::Statement)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn epilogue<P: Pcs<C>>(
        st: &LayerStmt,
        pr: &LayerProof<C>,
        ch: &mut OrderGuard<'a, F>,
        reps: usize,
        pro: &Prologue<C>,
        claims: &[CastClaim<C>],
        body: Vec<Option<BodyOut<C>>>,
        req_out: Vec<Option<EvalClaim<C>>>,
        exp_out: Vec<Option<Vec<BlockOut<C>>>>,
        scores: Vec<Vec<EvalClaim<C>>>,
        pcs: &mut P,
        mut t39b: Option<&mut T39bEpi<'_, C>>,
    ) -> Option<LayerOut<C>> {
        let nc = st.casts.len();
        let fams = st.families();
        let epi = st.epilogue_trees(reps);
        let widths = st.widths();
        let body: Vec<BodyOut<C>> = body.into_iter().collect::<Option<_>>()?;
        let exp_out: Vec<Vec<BlockOut<C>>> = exp_out.into_iter().collect::<Option<_>>()?;
        // Flat block list in table order (`h`, then `b`).
        let blocks: Vec<&BlockOut<C>> = exp_out.iter().flatten().collect();
        let nbh = st.exp.as_ref().map_or(0, |e| e.blocks().len());

        // ---- epilogue (1.8.3). X0: the smax claims; at 0xF6 the Smax atom closings L1_5 hold them.
        let v6 = zkml_verifier::fasr_next::is_v6zk(st.version);
        let ex_ep = match (&st.exp, &pr.exp) {
            (Some(ex), Some(ep)) => {
                if v6 {
                    if !ep.epi.x0_rounds.is_empty() || !ep.epi.x0_final.is_zero() {
                        return crate::fasr_next::t39b_specs::refuse_named(exp::NAME_X0_CLEAR_V6, Site::SmaxFinal);
                    }
                } else {
                    crate::profile::timed("sub.epi.smax", || {
                        exp::verify_smax(ex, st.policy, &exp_out, &ep.epi, ch, pcs)
                    })?;
                }
                Some((ex, &ep.epi))
            }
            _ => None,
        };
        // X1: the separate-form cast roots; X2: beta; X3: the pre-combined
        // roots. Under C2': 1 root at X1 (oracle 2), 1 at X3 (oracle 3); the
        // proof repeats it per family and in both exp fields.
        // The copies are equal (prologue).
        let sink_live = n3_sink_live(st);
        let is_v7 = zkml_verifier::fasr_next::is_v7zk(st.version);
        let nd_for = |ci: usize| {
            st.exp
                .as_ref()
                .and_then(|e| st.casts[ci].n().checked_sub(e.log_s as usize))
        };
        let (sink_ctx_x2, sink_ctx): (Option<(usize, Vec<C>)>, Option<(usize, Vec<C>)>) =
            if sink_live && is_v7 {
                use crate::fasr_next::n3_iface::N3LayerSite;
                let xi_x2 = st.x2_cast_index().or_else(|| reject(Site::Statement))?;
                let xi_x3 = st.x3_cast_index().or_else(|| reject(Site::Statement))?;
                let rho_x2 = take_n3_sink_rho_site::<C>(u32::from(st.layer), N3LayerSite::X2, nd_for(xi_x2))
                    .ok()
                    .or_else(|| reject(Site::Statement))?;
                let rho_x3 = take_n3_sink_rho_site::<C>(u32::from(st.layer), N3LayerSite::X3, nd_for(xi_x3))
                    .ok()
                    .or_else(|| reject(Site::Statement))?;
                if rho_x2.len() != st.casts[xi_x2].n() || rho_x3.len() != st.casts[xi_x3].n() {
                    return reject(Site::Statement);
                }
                (Some((xi_x2, rho_x2)), Some((xi_x3, rho_x3)))
            } else if sink_live {
                let xi = st.x3_cast_index().or_else(|| reject(Site::Statement))?;
                let rho_n3 = fetch_n3_sink_rho::<C>(u32::from(st.layer))
                    .ok()
                    .or_else(|| reject(Site::Statement))?;
                if rho_n3.len() != st.casts[xi].n() {
                    return reject(Site::Statement);
                }
                (None, Some((xi, rho_n3)))
            } else {
                (None, None)
            };
        let x1: &[Root] = match st.c2p {
            true => &pr.y_roots[..pr.y_roots.len().min(1)],
            false => &pr.y_roots,
        };
        let late = late_x1();
        if v6 && late {
            return reject(Site::TranscriptOrder);
        }
        if !late {
            x1.iter().for_each(|r| ch.absorb(LS_ROOT, r));
        }
        eprintln!("[EPITRACE] smax ok");
        let n3 = if sink_live { n3_sink_count_at(st.version) } else { 0 };
        let beta: Vec<C> = challenges(ch, LS_BATCH, 2 * nc + 2 * blocks.len() + n3);
        let (beta_rho_x2, beta_rho) = if sink_live && is_v7 {
            (
                Some(beta[2 * nc + 2 * blocks.len()]),
                Some(beta[2 * nc + 2 * blocks.len() + 1]),
            )
        } else if sink_live {
            (None, Some(beta[2 * nc + 2 * blocks.len()]))
        } else {
            (None, None)
        };
        if late {
            x1.iter().for_each(|r| ch.absorb(LS_ROOT, r));
        }
        let beta_exp =
            |h: usize, b: usize, hi: bool| beta[2 * nc + 2 * (h * nbh + b) + hi as usize];
        let x3 = |ch: &mut OrderGuard<'a, F>| {
            if let Some((_, ep)) = ex_ep {
                ch.absorb(LS_ROOT, &ep.y_lo_root);
                if !st.c2p {
                    ch.absorb(LS_ROOT, &ep.y_hi_root);
                }
            }
        };
        let late3 = st.c2p && late_x3();
        if v6 && late3 {
            return reject(Site::TranscriptOrder);
        }
        if !late3 {
            x3(&mut *ch);
        }
        // X4, X5.
        let gam_ls: Vec<C> = challenges(ch, LS_GAMMA, reps);
        if late3 {
            x3(&mut *ch);
        }
        if v6 && C::DEGREE == 3 {
            let to_w = |c: C| -> [u64; 3] {
                let cs = c.coords();
                [
                    super::field::canon(cs[0]),
                    super::field::canon(cs[1]),
                    super::field::canon(cs[2]),
                ]
            };
            let mut b_lo = Vec::with_capacity(blocks.len());
            let mut b_hi = Vec::with_capacity(blocks.len());
            for j in 0..blocks.len() {
                b_lo.push(to_w(beta[2 * nc + 2 * j]));
                b_hi.push(to_w(beta[2 * nc + 2 * j + 1]));
            }
            let x3_root = ex_ep.map_or([0u8; 32], |(_, ep)| ep.y_lo_root);
            LAST_V6_EPI_CAPTURE.with(|c| {
                *c.borrow_mut() = Some(V6LayerEpiCapture {
                    layer: st.layer,
                    beta_lo: b_lo,
                    beta_hi: b_hi,
                    gamma_ls: to_w(gam_ls[0]),
                    x3_root,
                });
            });
        }
        // Exact 0xF6 T39b: E2-E5 (CP8, CP16, F-1, SinkG) replace the clear FT trees and identities.
        let t39b_mid = match t39b.as_deref_mut() {
            Some(te) => {
                let pts = crate::fasr_next::t39b_specs::CpPoints {
                    rho: body.iter().map(|b| b.rho.clone()).collect(),
                    r_out: claims.iter().map(|c| c.r_out.clone()).collect(),
                    sink: beta_rho.zip(sink_ctx.as_ref().map(|(_, r)| r.clone())),
                    sink_x2: beta_rho_x2.zip(sink_ctx_x2.as_ref().map(|(_, r)| r.clone())),
                };
                if let Err((name, why)) = te.ts.verify_epilogue(st, te.w, &beta, gam_ls[0], &pts, &mut *ch) {
                    eprintln!("[T39B_VERIFY] {why}");
                    return crate::fasr_next::t39b_specs::refuse_named(name, Site::Statement);
                }
                if sink_live {
                    note_n3_sink_verified(u32::from(st.layer)).ok().or_else(|| reject(Site::Statement))?;
                }
                true
            }
            None => false,
        };
        let epi_ft = if t39b_mid { &epi[..0] } else { &epi[..] };
        let mut code_val: Vec<Option<C>> = vec![None; nc];
        let mut lohi: Vec<[Option<C>; 2]> = vec![[None, None]; blocks.len()];
        let mut ytab_e: [Option<C>; 2] = [None, None];
        let mut troot: Vec<(Tree, [C; 2])> = Vec::new();
        let stacked = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
        // N3 sink duty: set when the bf16 `Y` table leaf is checked, noted only after every
        // `LsIdentity` and the `RangeIdentity` hold (G13 discipline, `Neon P2-3`).
        let mut sink_checked = false;
        for (bi, (d, trees)) in epi_ft.iter().enumerate() {
            let (out, roots): (FtOut<C>, Vec<[C; 2]>) = if stacked {
                let b = &pr.stacks[st.prologue_trees(reps).len() + bi];
                // The half of each tree the verifier computes itself (11.9b (a) 4).
                let public = |t: usize, z: &[C]| -> Public<C> {
                    let zero = C::zero();
                    match trees[t] {
                        Tree::CodeWit { inst, .. } => {
                            let mut w = beta[2 * inst] * eq_eval(&body[inst].rho, z).unwrap_or(zero)
                                + beta[2 * inst + 1] * eq_eval(&claims[inst].r_out, z).unwrap_or(zero);
                            if let (Some(br), Some((xi, rho_n3))) = (beta_rho_x2, sink_ctx_x2.as_ref()) {
                                if inst == *xi {
                                    w += br * eq_eval(rho_n3, z).unwrap_or(zero);
                                }
                            }
                            if let (Some(br), Some((xi, rho_n3))) = (beta_rho, sink_ctx.as_ref()) {
                                if inst == *xi {
                                    w += br * eq_eval(rho_n3, z).unwrap_or(zero);
                                }
                            }
                            Public::Num(w)
                        }
                        Tree::ExpWit { head, block, hi, .. } => Public::Num(
                            beta_exp(head, block, hi)
                                * eq_eval(&blocks[head * nbh + block].rho, z).unwrap_or(zero),
                        ),
                        Tree::YTab { rep, .. } | Tree::ExpTab { rep, .. } => Public::Den(gam_ls[rep] - id_mle(z)),
                        Tree::RangeTab { rep } => Public::Den(
                            pro.gam[rep] - range::table_mle(st.rt, &widths, pro.mu[rep], z).unwrap_or(zero),
                        ),
                        _ => Public::Num(zero),
                    }
                };
                (verify_ft_stacked(trees.len(), *d, b, &public, ch)?, b.roots.clone())
            } else {
                let b = &pr.epilogue[bi];
                (verify_ft_batch(trees.len(), *d, b, ch)?, b.roots.clone())
            };
            eprintln!("[EPITRACE] ft ok bi {bi}");
            let z = &out.zeta;
            let mut ytab_p: Vec<(u8, C)> = Vec::new();
            let mut mr_p: Option<C> = None;
            for (k, t) in trees.iter().enumerate() {
                let [lp, lq] = out.leaves[k];
                troot.push((*t, roots[k]));
                match *t {
                    Tree::CodeWit { inst, rep } => {
                        let bo = &body[inst];
                        let mut want = beta[2 * inst] * eq_eval(&bo.rho, z)?
                            + beta[2 * inst + 1] * eq_eval(&claims[inst].r_out, z)?;
                        if let (Some(br), Some((xi, rho_n3))) = (beta_rho_x2, sink_ctx_x2.as_ref()) {
                            if inst == *xi {
                                want += br * eq_eval(rho_n3, z)?;
                            }
                        }
                        if let (Some(br), Some((xi, rho_n3))) = (beta_rho, sink_ctx.as_ref()) {
                            if inst == *xi {
                                want += br * eq_eval(rho_n3, z)?;
                            }
                        }
                        check(Site::CodeLeafP, lp == want)?;
                        let c = gam_ls[rep] - lq;
                        if let Some(prev) = code_val[inst] {
                            check(Site::CodeRepsEqual, prev == c)?;
                        }
                        code_val[inst] = Some(c);
                    }
                    Tree::ExpWit {
                        head,
                        block,
                        hi,
                        rep,
                    } => {
                        // O-11: the weight point is the block's own DS end point.
                        let j = head * nbh + block;
                        let want = beta_exp(head, block, hi) * eq_eval(&blocks[j].rho, z)?;
                        check(Site::ExpLeafP, lp == want)?;
                        let v = gam_ls[rep] - lq;
                        let slot = &mut lohi[j][hi as usize];
                        if let Some(prev) = *slot {
                            check(Site::ExpRepsEqual, prev == v)?;
                        }
                        *slot = Some(v);
                    }
                    Tree::YTab { ty, rep } => {
                        check(Site::YTabLeafQ, lq == gam_ls[rep] - id_mle(z))?;
                        if let Some(&(_, prev)) = ytab_p.iter().find(|x| x.0 == ty) {
                            check(Site::YTabRepsEqual, prev == lp)?;
                        } else {
                            ytab_p.push((ty, lp));
                        }
                    }
                    Tree::ExpTab { hi, rep } => {
                        check(Site::ExpTabLeafQ, lq == gam_ls[rep] - id_mle(z))?;
                        let slot = &mut ytab_e[hi as usize];
                        if let Some(prev) = *slot {
                            check(Site::ExpTabRepsEqual, prev == lp)?;
                        }
                        *slot = Some(lp);
                    }
                    Tree::RangeTab { rep } => {
                        let tv = crate::profile::timed("sub.epi.rangetab", || {
                            range::table_mle(st.rt, &widths, pro.mu[rep], z)
                        })?;
                        check(Site::RangeTabLeafQ, lq == pro.gam[rep] - tv)?;
                        if let Some(prev) = mr_p {
                            check(Site::RangeTabRepsEqual, prev == lp)?;
                        }
                        mr_p = Some(lp);
                    }
                    Tree::RangeWit { .. } | Tree::ReqWit { .. } | Tree::B1Limb { .. } => return reject(Site::ProofShape),
                }
            }
            // X6 order: C_n, exp stacks (h then b), M_R, fp8 Y, bf16 Y, Y_lo, Y_hi.
            if trees.iter().any(|t| matches!(t, Tree::CodeWit { .. })) {
                let vals: Vec<C> = st
                    .code_stack(*d)
                    .iter()
                    .map(|&i| code_val[i])
                    .collect::<Option<_>>()?;
                let id = CommitId::Code(*d);
                open_stack(id, st.policy, z, &vals, ch, pcs, Site::CodeOpen)?;
            }
            if !v6 {
                if let Some(ex) = &st.exp {
                    for h in 0..st.exp_heads() {
                        for bl in 0..nbh {
                            if ex.n_b(bl) != *d {
                                continue;
                            }
                            let [lo, hi] = lohi[h * nbh + bl];
                            let id = CommitId::ExpBlock(h, bl);
                            exp::open_lo_hi(id, st.policy, z, lo?, hi?, ch, pcs)?;
                        }
                    }
                }
            }
            if let Some(v) = mr_p {
                let mut pt = z.clone();
                pt.extend(std::iter::repeat_n(C::zero(), zero_ext(z.len())));
                let hid = hides(CommitId::Mr, st.policy);
                check(Site::MrOpen, pcs.open(CommitId::Mr, hid, &pt, v))?;
            }
            for (ty, p_t) in ytab_p {
                let fi = fams.iter().position(|&t| t == ty)?;
                let fam = st.family(ty);
                let has_sink = sink_live && ty == TYPE_BF16;
                let n_extra = if has_sink { n3_sink_count_at(st.version) } else { 0 };
                let sv = &pr.y_vals_zeta[fi];
                let want_sv = (2 * fam.len() + n_extra) * C::DEGREE;
                if sv.len() != want_sv {
                    return reject(Site::ProofShape);
                }
                absorb_ext(ch, SC_SLOT_VALS, sv);
                let ys = combine_coords(sv);
                let mut want = fam.iter().enumerate().fold(C::zero(), |a, (j, &i)| {
                    a + beta[2 * i] * ys[2 * j] + beta[2 * i + 1] * ys[2 * j + 1]
                });
                if has_sink {
                    if is_v7 {
                        want += beta_rho_x2? * ys[2 * fam.len()];
                        want += beta_rho? * ys[2 * fam.len() + 1];
                    } else {
                        want += beta_rho? * ys[2 * fam.len()];
                    }
                }
                check(Site::YTabLeafP, p_t == want)?;
                open_y(CommitId::Y(ty), st, z, sv, ch, pcs, Site::YOpen)?;
                if has_sink {
                    if sink_checked {
                        return reject(Site::ProofShape);
                    }
                    sink_checked = true;
                }
            }
            if !v6 {
                if let Some((ex, ep)) = ex_ep {
                    for (hi, dep, sv, id) in [
                        (false, ex.lb, &ep.y_lo_zeta, CommitId::YLo),
                        (true, ex.hb, &ep.y_hi_zeta, CommitId::YHi),
                    ] {
                        if dep as usize != *d {
                            continue;
                        }
                        absorb_ext(ch, SC_SLOT_VALS, sv);
                        let p_t = ytab_e[hi as usize];
                        check(Site::ExpTabLeafP, p_t == Some(exp::combine_one(sv)?))?;
                        open_y(id, st, z, sv, ch, pcs, Site::ExpYOpen)?;
                    }
                }
            }
        }
        // Clear exp epilogue fields are empty at 0xF6, checked outside the `epi` loop so an empty
        // `epi` cannot skip it (`Neon P2-3`).
        if v6 {
            if let Some((_, ep)) = ex_ep {
                check(
                    Site::ExpTabLeafP,
                    ep.y_lo_zeta.is_empty()
                        && ep.y_hi_zeta.is_empty()
                        && ep.tab_rounds.is_empty()
                        && ep.y_lo_rho.is_empty()
                        && ep.y_hi_zero.is_empty(),
                )?;
            }
        }
        eprintln!("[EPITRACE] ft all ok");
        if !t39b_mid {
            // The rational identities, per repetition.
            for rep in 0..reps {
                for &ty in &fams {
                    let wit: Vec<[C; 2]> = troot
                        .iter()
                        .filter(|(t, _)| matches!(*t, Tree::CodeWit { inst, rep: r } if r == rep && st.casts[inst].fam() == ty))
                        .map(|x| x.1)
                        .collect();
                    let tab: Vec<[C; 2]> = troot
                        .iter()
                        .filter(|(t, _)| *t == Tree::YTab { ty, rep })
                        .map(|x| x.1)
                        .collect();
                    check(Site::LsIdentity, frac_sum(&wit)? == frac_sum(&tab)?)?;
                }
                if !v6 && st.exp.is_some() {
                    for side in [false, true] {
                        let wit: Vec<[C; 2]> = troot
                            .iter()
                            .filter(|(t, _)| matches!(*t, Tree::ExpWit { hi, rep: r, .. } if r == rep && hi == side))
                            .map(|x| x.1)
                            .collect();
                        let tab: Vec<[C; 2]> = troot
                            .iter()
                            .filter(|(t, _)| *t == Tree::ExpTab { hi: side, rep })
                            .map(|x| x.1)
                            .collect();
                        check(Site::ExpLsIdentity, frac_sum(&wit)? == frac_sum(&tab)?)?;
                    }
                }
                let wit: Vec<[C; 2]> = pro
                    .leaf
                    .iter()
                    .filter(|x| x.0.is_range_wit(rep))
                    .map(|x| x.1)
                    .collect();
                let tab: Vec<[C; 2]> = troot
                    .iter()
                    .filter(|(t, _)| *t == Tree::RangeTab { rep })
                    .map(|x| x.1)
                    .collect();
                check(Site::RangeIdentity, frac_sum(&wit)? == frac_sum(&tab)?)?;
            }
            if sink_live {
                if !sink_checked {
                    return reject(Site::Statement);
                }
                note_n3_sink_verified(u32::from(st.layer))
                    .ok()
                    .or_else(|| reject(Site::Statement))?;
            }
        }

        // X7: the coefficients, then the TabExp DS, one DS per cast family,
        // and the Y_hi zero point. Cast weights: `L` 1, `eps'` H, `eps''` SP
        // (SEG under option (c)), `eps'''` SN, `eps''''` VAL.
        let eps: Vec<C> = challenges(ch, LS_IP_BATCH, nc + 4);
        if !v6 {
            if let Some((ex, ep)) = ex_ep {
                let mut claim = C::zero();
                for h in 0..st.exp_heads() {
                    for bl in 0..nbh {
                        claim += beta_exp(h, bl, false) * blocks[h * nbh + bl].a;
                    }
                }
                crate::profile::timed("sub.epi.tab_ip", || {
                    exp::verify_tab_ip(ex, st, claim, ep, ch, pcs)
                })?;
            }
        }
        eprintln!("[EPITRACE] tab_ip ok");
        let (e1, e2, e3, e4) = (eps[nc], eps[nc + 1], eps[nc + 2], eps[nc + 3]);
        for (fi, &ty) in fams.iter().enumerate() {
            eprintln!("[EPITRACE] family fi {fi} ty {ty} start");
            let fam = st.family(ty);
            let m = code_bits_of(ty);
            let ip = &pr.ip[fi];
            let mut claim = C::zero();
            for &i in &fam {
                let (bo, inst) = (&body[i], &st.casts[i]);
                let two_f = C::from_base(B::from(1u64 << inst.p.q.f));
                // The version-4 gate: `v_s` as is, no `2^f` (11.2 (b) X7).
                let drop_2f = inst.silu.is_some() && !silu_keep_2f();
                let yv = if drop_2f { claims[i].y } else { two_f * claims[i].y };
                let mut t = bo.l + e1 * bo.h + e4 * yv;
                if inst.sat() {
                    t += e2 * bo.sp + e3 * bo.sn;
                }
                if let (Some(bf), Some(pow)) = (&inst.b1, bo.pow) {
                    // The POW claim: the DS final of `t` (11.3 (e6)).
                    let _ = bf;
                    t += e2 * pow;
                } else if let (Some(mh), false) = (&inst.mlph, no_seg()) {
                    // The SEG claim: its value is the verifier's j~(rho_D).
                    t += e2 * mh.j_tilde(&bo.rho).or_else(|| reject(Site::Statement))?;
                }
                claim += eps[i] * t;
            }

            let x7_live = crate::skel::x7_place::x7_place_live(crate::resident::reduce::masked_port::statement_byte());
            let p7_ty = if x7_live {
                crate::skel::x7_place::p7_family_ty(st, ty, &fam)
            } else {
                None
            };
            let fa = p7_ty.is_some() && ipf_fa_live(crate::resident::reduce::masked_port::statement_byte());
            if ipf_clear_family_refused(x7_live, p7_ty.is_some(), ipf_fa_live(crate::resident::reduce::masked_port::statement_byte())) {
                return x7_named_reject(NAME_IPF_CLEAR_FAMILY);
            }
            let ih = fam.iter().copied().find(|&i| st.casts[i].mlph.is_some()).filter(|_| full_units::live());
            struct X7ReadState<C> {
                code_ty: crate::class_a_v6::CodeTy,
                layer: u32,
                eps_p: C,
                k_p: usize,
                rho: Vec<C>,
                fin: C,
            }
            let (full, x7_rd) = match p7_ty {
                Some(code_ty) => {
                    use crate::goldilocks::Ext as E;
                    use crate::skel::x7_place;
                    if C::DEGREE != 3 {
                        return reject(Site::Statement);
                    }
                    let want_k = match code_ty {
                        crate::class_a_v6::CodeTy::Fp8 => crate::skel::mask_slot::X7_K_FP8,
                        crate::class_a_v6::CodeTy::Bf16 => crate::skel::mask_slot::X7_K_BF16,
                    };
                    // R1: validate round count and FULL width (`d' + 1 = 3`) BEFORE any transcript event.
                    if m != want_k || ip.rounds.len() != want_k || ip.rounds.iter().any(|rp| rp.len() != x7_place::X7_DEGREE + 1) {
                        return reject(Site::ProofShape);
                    }
                    if fa && (!ip.finals.is_empty() || !ip.slot_vals.is_empty()) {
                        return x7_named_reject(NAME_IPF_Y_ON_WIRE);
                    }
                    let layer = full_units::layer_of(st.layer);
                    // R2: take staged `mu_t` (for `Bf16` with `mlp.h`, accept either `x7` or `down` staging,
                    // refusing conflict if both are staged with differing values).
                    let mu_t_e: E = match code_ty {
                        crate::class_a_v6::CodeTy::Fp8 => match x7_place::take_x7_mu_t(layer, code_ty) {
                            Some(v) => v,
                            None => return x7_named_reject(x7_place::NAME_X7_NO_MU_T),
                        },
                        crate::class_a_v6::CodeTy::Bf16 => {
                            let m_x7 = x7_place::take_x7_mu_t(layer, code_ty);
                            let m_down = if ih.is_some() { full_units::take_down_mu_t(layer) } else { None };
                            match (m_x7, m_down) {
                                (Some(a), Some(b)) if a != b => {
                                    return x7_named_reject(x7_place::NAME_X7_DUPLICATE_MU_T)
                                }
                                (Some(a), _) | (None, Some(a)) => a,
                                (None, None) => return x7_named_reject(x7_place::NAME_X7_NO_MU_T),
                            }
                        }
                    };
                    let Some(mu_t) = C::from_coords(&mu_t_e.coords()) else {
                        return reject(Site::Statement);
                    };
                    absorb_ext(ch, MSC_MU_T, &[mu_t]);
                    let eps_p = C::challenge(ch, MSC_EPS);
                    if eps_p.is_zero() {
                        return reject(Site::Statement);
                    }
                    // R3: FULL degree-2 rounds (`h_j(0) + h_j(1) == expected`).
                    let mut expected = eps_p * claim + mu_t;
                    let mut rho = Vec::with_capacity(want_k);
                    for rp in &ip.rounds {
                        absorb_ext(ch, SC_ROUND, rp);
                        check(Site::ScRoundSum, rp[0] + rp[1] == expected)?;
                        let r = C::challenge(ch, SC_CH);
                        expected = super::field::interp_at(rp, r).or_else(|| reject(Site::ProofShape))?;
                        rho.push(r);
                    }
                    (None, Some(X7ReadState { code_ty, layer, eps_p, k_p: want_k, rho, fin: expected }))
                }
                None => {
                    let full = match ih {
                        Some(_) => {
                            let kind = full_units::Kind::Down;
                            Some(full_units::or_reject(full_units::read_unit(ch, full_units::layer_of(st.layer), kind.place(), kind, claim, m, &ip.rounds), Site::IpFinal)?)
                        }
                        None => None,
                    };
                    (full, None)
                }
            };
            let (rho, fin) = match (&full, &x7_rd) {
                (_, Some(x)) => (x.rho.clone(), x.fin),
                (Some(rd), None) => (rd.point.clone(), rd.v),
                (None, None) => verify_rounds(claim, m, 2, &ip.rounds, ch)?,
            };
            let ip_slots = 2 * fam.len() * C::DEGREE;
            let want_sv = ip_slots + usize::from(!st.c2p && sink_live && ty == TYPE_BF16) * C::DEGREE;
            if !fa && (ip.finals.len() != 2 * fam.len() || ip.slot_vals.len() != want_sv) {
                return reject(Site::ProofShape);
            }
            if !fa {
                absorb_ext(ch, SC_FINALS, &ip.finals);
            }
            let mut want = C::zero();
            for (j, &i) in fam.iter().enumerate().filter(|_| !fa) {
                let tb = &st.casts[i].table;
                let (y1, y2) = (ip.finals[2 * j], ip.finals[2 * j + 1]);
                if let Some(mh) = &st.casts[i].mlph {
                    let ev = |c: Col| mh.mle(c, &rho).or_else(|| reject(Site::Statement));
                    let seg = if let Some(bf) = &st.casts[i].b1 {
                        e2 * b1::pow_mle(bf.f_lo, &rho).or_else(|| reject(Site::Statement))?
                    } else if no_seg() {
                        C::zero()
                    } else {
                        e2 * MlpH::seg_mle(&rho).or_else(|| reject(Site::Statement))?
                    };
                    let t = (ev(Col::Lo)? + e1 * ev(Col::Hi)? + seg) * y1 + e4 * ev(Col::Val)? * y2;
                    want += eps[i] * t;
                    continue;
                }
                let val_col = match &st.casts[i].silu {
                    Some(t) if !silu_keep_2f() => t.code_order().iter().map(|v| *v).collect::<Vec<B>>(),
                    _ => tb.col_val(),
                };
                let t = crate::profile::timed("sub.epi.ip_table", || -> Option<C> {
                    let mut t = table_mle::<C>(&tb.col_lo(), &rho)? * y1
                        + e1 * table_mle::<C>(&tb.col_hi(), &rho)? * y1
                        + e4 * table_mle::<C>(&val_col, &rho)? * y2;
                    if st.casts[i].sat() {
                        t += e2 * table_mle::<C>(&tb.col_sp(), &rho)? * y1
                            + e3 * table_mle::<C>(&tb.col_sn(), &rho)? * y1;
                    }
                    Some(t)
                })?;
                want += eps[i] * t;
            }
            match (full, ih) {
                // L6-only `mlp.h` (`down`) receiver weight `eps[i_h] e4 2^F`
                (Some(rd), Some(i)) if x7_rd.is_none() => {
                    let w = eps[i] * e4 * C::from_base(B::from(1u64 << st.casts[i].p.q.f));
                    full_units::or_reject(full_units::close_unit(rd, want, claims[i].y, &claims[i].r_out, w), Site::IpFinal)?
                }
                _ if x7_rd.is_none() => check(Site::IpFinal, fin == want)?,
                _ => {}
            }
            if !fa {
                absorb_ext(ch, SC_SLOT_VALS, &ip.slot_vals);
                check(
                    Site::IpSlotCombine,
                    combine_coords(&ip.slot_vals[..ip_slots]) == ip.finals,
                )?;
                #[cfg(test)]
                ipf_wiring::check(st, ty, &fam, &eps, &rho, &ip.slot_vals[..ip_slots], want);
            }
            if let Some(x) = x7_rd {

                use crate::class_a_v6::E as Gl3;
                use crate::goldilocks::Ext as E;
                use crate::resident::reduce::masked_port as mp;
                use crate::skel::v4v::msc_ds::p13_receivers;
                use crate::skel::x7_place;
                let to_e = |c: C| E::from_coords(&c.coords());
                let to_gl3 = |c: C| Gl3::from_coords(&c.coords());
                let port_rounds = x7_place::verifier_port_rounds(x.layer);
                let wo_rounds = full_units::layer_wo_rounds(x.layer);
                let Ok(place) = x7_place::verifier_x7_placement_for_stmt(st, &port_rounds, &wo_rounds, full_units::live()) else {
                    return reject(Site::Statement);
                };
                // E-a': the live port + FULL + X7 end stays inside the T39b plan's port band.
                if crate::fasr_next::t39b_specs::check_port_full_x7_end(mp::statement_byte(), st.layer, place.total_frames).is_err() {
                    return crate::fasr_next::t39b_specs::refuse_named(crate::fasr_next::t39b_plan::NAME_T39B_LIVE_ENDS, Site::Statement);
                }
                let (inst_x7, first_round, k_want) = place.unit_for(x.code_ty);
                if k_want != x.k_p {
                    return reject(Site::ProofShape);
                }
                let include_next_carry = x.code_ty == crate::class_a_v6::CodeTy::Bf16 && mp::p7_has_next_carry(x.layer);
                let Ok(members) = x7_place::order_p7_members(st, &fam, x.code_ty, include_next_carry) else {
                    return reject(Site::Statement);
                };
                let mut beta_e = Vec::with_capacity(members.len());
                for mem in &members {
                    let inst = &st.casts[mem.cast_idx];
                    let two_f = C::from_base(B::from(1u64 << inst.p.q.f));
                    let drop_2f = inst.silu.is_some() && !silu_keep_2f();
                    let b = if drop_2f { eps[mem.cast_idx] * e4 } else { eps[mem.cast_idx] * e4 * two_f };
                    if b.is_zero() {
                        return reject(Site::Statement);
                    }
                    let Some(be) = to_gl3(b) else {
                        return reject(Site::Statement);
                    };
                    beta_e.push(be);
                }
                let down_place = if let (crate::class_a_v6::CodeTy::Bf16, Some(i_h)) = (x.code_ty, ih) {
                    let w_down = eps[i_h] * e4 * C::from_base(B::from(1u64 << st.casts[i_h].p.q.f));
                    if w_down.is_zero() {
                        return reject(Site::Statement);
                    }
                    let (Some(y_e), Some(w_e)) = (to_e(claims[i_h].y), to_e(w_down)) else {
                        return reject(Site::Statement);
                    };
                    let Some(r_e) = claims[i_h].r_out.iter().map(|&r| to_e(r)).collect::<Option<Vec<E>>>() else {
                        return reject(Site::Statement);
                    };
                    if p13_receivers::note_unit(x.layer, inst_x7 as usize, p13_receivers::Q_DOWN, y_e, &r_e, w_e, true).is_err() {
                        return reject(Site::IpFinal);
                    }
                    Some(inst_x7 as usize)
                } else {
                    None
                };
                // F-a: `eps_P want` moves into the closing as the 6 n Y column terms
                let sigma = if fa { x.fin } else { x.fin - x.eps_p * want };
                let (Some(eps_e), Some(sigma_e)) = (to_gl3(x.eps_p), to_gl3(sigma)) else {
                    return reject(Site::Statement);
                };
                let Some(rho_e) = x.rho.iter().map(|&r| to_gl3(r)).collect::<Option<Vec<Gl3>>>() else {
                    return reject(Site::Statement);
                };
                if mp::vf::p7_note_producer(x.layer, x.code_ty, first_round, rho_e, eps_e, x.k_p, beta_e, sigma_e, down_place).is_err() {
                    return reject(Site::Statement);
                }
                if fa {
                    let Some(yt) = ipf_y_terms(st, ty, &fam, &eps, &x.rho, x.eps_p) else {
                        return x7_named_reject(NAME_IPF_Y_TERMS);
                    };
                    let Some(yt) = yt
                        .into_iter()
                        .map(|t| {
                            Some(crate::fasr_next::msc::LinTerm {
                                oracle: t.oracle,
                                offset: t.offset,
                                log_size: t.log_size,
                                point: t.point.iter().map(|&r| to_gl3(r)).collect::<Option<_>>()?,
                                coef: to_gl3(t.coef)?,
                            })
                        })
                        .collect::<Option<Vec<_>>>()
                    else {
                        return reject(Site::Statement);
                    };
                    if let Err(why) = mp::vf::p7_note_y_cols(x.layer, x.code_ty, yt, 2 * C::DEGREE * fam.len()) {
                        eprintln!("[IPF] {why}");
                        return x7_named_reject(NAME_IPF_Y_TERMS);
                    }
                }
                // E1 (S4-01, S4-05), exact 0xF6 only: the BF16 X7 IP DS reads the staged `m_{X3,m_c}` (the
                // `mlp.out` cast, `X3SplitToMlpOutX7`) and, at layer 15, `m_x` (the `X3` cast, `HeadXToL15X7`),
                // once each, by the value of the verifier's own cast claim, with the start-claim weight `beta`.
                if zkml_verifier::fasr_next::is_v6zk(mp::statement_byte()) && x.code_ty == crate::class_a_v6::CodeTy::Bf16 {
                    use crate::fasr_next::rld::{s4_take_checked, C6ConsumerSite};
                    let mut rcv = Vec::new();
                    for &i in &fam {
                        let inst = &st.casts[i];
                        let cs = match (inst.p.kind, inst.p.instance) {
                            (zkml_verifier::fasr_next::cast_kind::MLP_OUT, 0) => C6ConsumerSite::X3SplitToMlpOutX7,
                            (zkml_verifier::fasr_next::cast_kind::X3, 0) if x.layer == 15 => C6ConsumerSite::HeadXToL15X7,
                            _ => continue,
                        };
                        let two_f = C::from_base(B::from(1u64 << inst.p.q.f));
                        let drop_2f = inst.silu.is_some() && !silu_keep_2f();
                        let b = if drop_2f { eps[i] * e4 } else { eps[i] * e4 * two_f };
                        let (Some(y_e), Some(w_e)) = (to_e(claims[i].y), to_e(b)) else {
                            return reject(Site::Statement);
                        };
                        let r = match s4_take_checked(mp::statement_byte(), x.layer, cs, y_e) {
                            Ok(Some(r)) => r,
                            Err(e) => return crate::fasr_next::t39b_specs::refuse_named(e.name(), Site::Statement),
                            Ok(None) if t39b.is_some() => {
                                eprintln!("[T39B_VERIFY] X7 {cs:?} receiver not staged layer {}", x.layer);
                                return crate::fasr_next::t39b_specs::refuse_named(crate::fasr_next::t39b_specs::NAME_T39B_X7_RECV, Site::Statement);
                            }
                            Ok(None) => continue,
                        };
                        if ark_ff::Zero::is_zero(&w_e) {
                            return reject(Site::Statement);
                        }
                        rcv.push((r, w_e));
                    }
                    if mp::vf::p7_note_s4_receivers(x.layer, x.code_ty, rcv).is_err() {
                        return reject(Site::Statement);
                    }
                }
                // Exact 0xF6 T39b: the `L`/`H` receiver terms and the B1 `R-E5` terms of this family.
                if let Some(te) = t39b.as_deref_mut() {
                    let (_, log_n, _) = crate::skel::full::c2p_main(st);
                    let b1: Vec<bool> = st.casts.iter().map(|c| c.b1.is_some()).collect();
                    let (rcv, cols, shift) = match te.x7.family_terms(x.layer, log_n, &fam, &b1, &eps, (e1, e2), x.eps_p, x.k_p) {
                        Ok(v) => v,
                        Err((name, why)) => {
                            eprintln!("[T39B_VERIFY] {why}");
                            return crate::fasr_next::t39b_specs::refuse_named(name, Site::Statement);
                        }
                    };
                    let gl3 = |t: crate::fasr_next::msc::LinTerm<C>| -> Option<crate::fasr_next::msc::LinTerm<Gl3>> {
                        Some(crate::fasr_next::msc::LinTerm {
                            oracle: t.oracle,
                            offset: t.offset,
                            log_size: t.log_size,
                            point: t.point.iter().map(|&r| to_gl3(r)).collect::<Option<_>>()?,
                            coef: to_gl3(t.coef)?,
                        })
                    };
                    let (Some(rcv), Some(cols), Some(shift)) = (
                        rcv.into_iter().map(gl3).collect::<Option<Vec<_>>>(),
                        cols.into_iter().map(gl3).collect::<Option<Vec<_>>>(),
                        to_gl3(shift),
                    ) else {
                        return reject(Site::Statement);
                    };
                    if let Err(why) = mp::vf::p7_note_t39b_terms(x.layer, x.code_ty, rcv, cols, shift) {
                        eprintln!("[T39B_VERIFY] {why}");
                        return crate::fasr_next::t39b_specs::refuse_named(crate::fasr_next::t39b_specs::NAME_T39B_X7_RECV, Site::Statement);
                    }
                }
            }
            if !fa {
                open_y_prefix(
                    CommitId::Y(ty),
                    st,
                    &rho,
                    &ip.slot_vals,
                    ch,
                    pcs,
                    Site::YOpen,
                    Some(2 * fam.len() * C::DEGREE),
                )?;
            }
        }
        if !v6 {
            if let Some((ex, ep)) = ex_ep {
                let mut want = C::zero();
                for h in 0..st.exp_heads() {
                    for bl in 0..nbh {
                        want += beta_exp(h, bl, true) * blocks[h * nbh + bl].bz;
                    }
                }
                exp::verify_hi_zero(ex, st, want, ep, ch, pcs)?;
            }
        }

        Some(LayerOut {
            casts: body
                .into_iter()
                .map(|b| EvalClaim {
                    point: b.rho,
                    value: b.w,
                })
                .collect(),
            reqs: req_out.into_iter().collect::<Option<_>>()?,
            scores: scores.into_iter().flatten().collect(),
        })
    }
}
