//! Live C1b parts 3 (`HeadTie`) and 12 (`RowscaleOutHead`) at `0xF5` and `0xF6` (PT-26 r2).
//!
//! Replaces clear `rowscale_out`, clear `proof.tie`, and clear `proof.logits_final` with three
//! masked head units closed at `O_end` (oracle 6 `OE-X3` head reserve + `head_live` scalar band):
//!
//! 1. `RF` (`n_s_vars + 1` rounds, ordinary masked unit, running claim `0`, `mu_t = sumH_RF`
//!    absorbed before `eps_RF`, raised at `t = n_s_vars` on operand 0 `f = (q0, -u)`): emits
//!    `A_f = (1 - r_b) q0~(r_s) - r_b 2^-k0 rs_0~(r_s) + kappa(r_b) m_u_rf`, `g` virtual.
//! 2. `DS` (`Unembed`, `n_model_vars` rounds, Form Z0 `NX-1`: `eps = 1`, `mu_DS = sumH_DS + L~(r_s)`
//!    absorbed before round 0, no `MSC_EPS` squeezed, no weight final; raised at `t = k - 1` with
//!    masked final `A_N` when part 4 is also masked). Placed at weight rounds `round0 - k .. round0`
//!    so unmodified `msc_ds` verifies the remaining `1,329` weight DS instances at `0 .. round0 - k`.
//! 3. `M` (`head_mh`, `n_vocab_vars` rounds, Form Z0 `NX-1`: `eps = 1`, `mu_M = sumH_M + mh~(r_s)`
//!    absorbed before round 0, raised at `t = n_vocab_vars - 1` on committed `logit_col_0` with
//!    masked final `A_M`).
//!
//! At `O_end`, `bind_oend` builds 5 linear claims from verifier-owned state and layout:
//! `LINK`, `SIGMA_DS`, `SIGMA_M`, `ULINK_RF`, and `XCLOSE_M`.
//! Replacing guard (S-6): `LINK` + `SIGMA_DS` + `XCLOSE_M` replace `logits_value != proof.logits_final`
//! with failing control `QC3_FORGE_L`.

use std::cell::RefCell;

use ark_ff::{Field, One, Zero};

use super::{model_slots, no, Refused, V4Site, V4Verifier};
use crate::fasr_next::c2p_verify as cv;
use crate::fasr_next::field::{interp_at, ChallengeField};
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::msc::{LinClaim, LinTerm, BLOCK_CELLS, ORACLE_BOUNDARY, ORACLE_MODEL};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use crate::fasr_next::tview::TView;
use crate::goldilocks::{Ext as E, Goldilocks as B};
use crate::resident::reduce::masked_port::{self as mp, ClearPart, MaskedPort};
use crate::skel::mask_slot::{
    oend_scal_cells, HeadGeo, OendOwner, HEAD_SITE_NAMES, OEND_FRAME, OEX3_HEAD_RESERVE_CELLS,
    Q_HEAD_LIVE0,
};
use crate::transcript::Transcript;

/// Seed instance IDs in label space 0 (disjoint from weights `0..1329`, `HEAD_INST0 = 1330..1331`,
/// and `RTIE_INST_W/T = 0x2000..0x2001`).
pub const UNEMBED_DS_INST: u32 = 0;
pub const HEAD_LIVE_INST_RF: u32 = 0x3000;
pub const HEAD_LIVE_INST_M: u32 = 0x3001;

/// Home scalar groups in the `head_live` band (`q = 1383..=1391`, 9 groups).
pub const Q_M_U_RF: u64 = Q_HEAD_LIVE0;
pub const Q_M_M: u64 = Q_HEAD_LIVE0 + 1;
pub const Q_M_U_NORM: u64 = Q_HEAD_LIVE0 + 2;
pub const Q_M_X_NORM: u64 = Q_HEAD_LIVE0 + 3;

/// Upper bound of the `OE-X3` head reserve in 16-cell round blocks (`1,280 / 16 = 80`).
pub const OEX3_HEAD_END_MAX: u64 = OEX3_HEAD_RESERVE_CELLS / OEND_FRAME;

/// Named refusals for parts 3 and 12 (PT-26 r2).
pub const NAME_P312_PAIR: &str = "head_p312: parts 3 and 12 must leave CLEAR_AT_C1B together";
pub const NAME_P312_MISSING: &str = "head_p312: masked RF/M proof missing";
pub const NAME_P312_UNEXPECTED: &str = "head_p312: masked RF/M proof unexpected on clear arm";
pub const NAME_P312_RF_ROUNDS: &str = "head_p312: RF round count or degree table mismatch";
pub const NAME_P312_RF_FINALS: &str = "head_p312: RF masked finals count != 1";
pub const NAME_P312_M_ROUNDS: &str = "head_p312: M round count or degree table mismatch";
pub const NAME_P312_M_FINALS: &str = "head_p312: M masked finals count != 1";
pub const NAME_P312_DS_ROUNDS: &str = "head_p312: unembed DS Z0 round count or degree table mismatch";
pub const NAME_P312_KAPPA_ZERO: &str = "head_p312: kappa zero at raised coordinate";
pub const NAME_P312_LINK: &str = "head_p312: logits link not bound";
pub const NAME_P312_SLOT: &str = "head_p312: missing oracle-6 boundary or model slot";
pub const NAME_P312_OEX3: &str = "head_p312: OE-X3 head reserve overflow";

/// Masked wire proof for parts 3 and 12 (`RF`, `M`, and Form Z0 `Unembed` DS rounds).
#[derive(Clone, Debug)]
pub struct HeadP312MaskedProof {
    /// `RF` ordinary masked unit (`n_s_vars + 1` rounds, 1 masked final `A_f`).
    pub rf: MaskedPort,
    /// `M` zero-claim unit (`n_vocab_vars` rounds, 1 masked final `A_M`).
    pub m_unit: MaskedPort,
    /// `Unembed` DS zero-claim form (b) rounds (`n_model_vars` rounds; `mu_DS` lives in
    /// `SoundHeadProof::mu_t` and `A_N`/clear `c` in `SoundHeadProof::normed_final`).
    pub ds_rounds: Vec<Vec<E>>,
}

/// Verified outputs handed downstream to `head_norm` (part 4) and the head body.
#[derive(Clone, Debug)]
pub struct P312Verified {
    pub r_s: Vec<E>,
    pub r_b: E,
    pub k_point: Vec<E>,
    pub a_n: E,
    pub kappa_n: E,
}

#[derive(Clone, Debug)]
struct PendingP312 {
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    pos: usize,
    logit_frac: u32,
    rs_frac: u32,
    r_v: Vec<E>,
    r_s: Vec<E>,
    r_b: E,
    eps_rf: E,
    expected_rf: E,
    a_f: E,
    mu_ds: E,
    k_point: Vec<E>,
    expected_ds: E,
    a_n: E,
    ds_raised: bool,
    mu_m: E,
    r_m: Vec<E>,
    expected_m: E,
    a_m: E,
}

thread_local! {
    static PENDING: RefCell<Option<PendingP312>> = const { RefCell::new(None) };
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static SKIP_LINK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SKIP_ULINK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SKIP_XCLOSE_M: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct P312SkipGuard;

#[cfg(any(test, feature = "test-support"))]
impl P312SkipGuard {
    pub fn on(skip_link: bool, skip_ulink: bool, skip_xclose_m: bool) -> Self {
        SKIP_LINK.with(|c| c.set(skip_link));
        SKIP_ULINK.with(|c| c.set(skip_ulink));
        SKIP_XCLOSE_M.with(|c| c.set(skip_xclose_m));
        P312SkipGuard
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for P312SkipGuard {
    fn drop(&mut self) {
        SKIP_LINK.with(|c| c.set(false));
        SKIP_ULINK.with(|c| c.set(false));
        SKIP_XCLOSE_M.with(|c| c.set(false));
    }
}

fn skip_flags() -> (bool, bool, bool) {
    #[cfg(any(test, feature = "test-support"))]
    return (
        SKIP_LINK.with(|c| c.get()),
        SKIP_ULINK.with(|c| c.get()),
        SKIP_XCLOSE_M.with(|c| c.get()),
    );
    #[cfg(not(any(test, feature = "test-support")))]
    (false, false, false)
}

/// Reset thread-local pending state at the start/end of a proof body.
pub fn reset() {
    PENDING.with(|p| *p.borrow_mut() = None);
}

/// Check that parts 3 (`HeadTie`) and 12 (`RowscaleOutHead`) are either both listed or both off
/// at `stmt`. Mixed `0xF5` states are refused by `NAME_P312_PAIR`.
pub fn head_p312_pair_ok_at(stmt: u8) -> Result<bool, &'static str> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(true);
    }
    if !zkml_verifier::fasr_next::is_c1b(stmt) {
        return Ok(false);
    }
    let off_tie = !mp::c1b_listed_at(stmt, ClearPart::HeadTie);
    let off_rs = !mp::c1b_listed_at(stmt, ClearPart::RowscaleOutHead);
    match (off_tie, off_rs) {
        (true, true) => Ok(true),
        (false, false) => Ok(false),
        _ => Err(NAME_P312_PAIR),
    }
}

/// True at `0xF6`, and at `0xF5` when both `HeadTie` and `RowscaleOutHead` are off `CLEAR_AT_C1B`.
/// False at all other 254 bytes (including `0x04` and `0xF4`).
pub fn head_p312_masked_at(stmt: u8) -> bool {
    matches!(head_p312_pair_ok_at(stmt), Ok(true))
}

/// [`head_p312_masked_at`] at the active statement byte (verifier switch when armed, else prover SB14).
pub fn head_p312_masked_now() -> bool {
    head_p312_masked_at(crate::skel::mask_slot::active_oend_stmt_byte())
}

/// Degree table of `RF` (`n_s_vars + 1` rounds, 1 atom raised at `t = n_s_vars`).
pub fn degs_rf(n_s_vars: usize) -> Vec<usize> {
    let mut d = vec![2; n_s_vars + 1];
    d[n_s_vars] = 3;
    d
}

/// Degree table of `M` (`n_vocab_vars` rounds, 1 atom raised at `t = n_vocab_vars - 1`).
pub fn degs_m(n_vocab_vars: usize) -> Vec<usize> {
    let mut d = vec![2; n_vocab_vars];
    if let Some(last) = d.last_mut() {
        *last = 3;
    }
    d
}

/// Degree table of `Unembed` DS (`n_model_vars` rounds; raised at `k - 1` when part 4 is masked).
pub fn degs_ds(n_model_vars: usize, raised: bool) -> Vec<usize> {
    let mut d = vec![2; n_model_vars];
    if raised {
        if let Some(last) = d.last_mut() {
            *last = 3;
        }
    }
    d
}

/// Local `OE-X3` head round offset where `head_live` (`RF`, `M`, `head_norm`) starts: immediately
/// after the active `head_a` masked batch units (`21` when `rowscale_batch` is skipped at
/// `rowscale_batch_claims == 0`, `39` when `rowscale_batch` runs).
pub fn head_live_first_round(seq: u32, layers: u32, stmt: u8) -> Result<u64, String> {
    use cv::v4::{n_pad_vars_logit, n_pad_vars_rowscale};
    let shape = (1, seq, layers);
    let pad_l = n_pad_vars_logit(shape)
        .ok_or_else(|| format!("{NAME_P312_SLOT}: PE{shape:?} is not a mode-7 layout"))?
        as u64;
    let pad_r = n_pad_vars_rowscale(shape)
        .ok_or_else(|| format!("{NAME_P312_SLOT}: PE{shape:?} is not a mode-7 layout"))?
        as u64;
    let mut r = 0u64;
    if mp::head_masked_at(stmt, HEAD_SITE_NAMES[0]) {
        r += 17 + 1 + 3 + pad_l;
    }
    if mp::head_masked_at(stmt, HEAD_SITE_NAMES[1])
        && crate::resident::model::sound::rowscale_batch_claims(layers as usize, 1, stmt) > 0
    {
        let ns = (seq as u64).next_power_of_two().trailing_zeros() as u64;
        let sl = (2 * layers as u64 + 1).next_power_of_two().trailing_zeros() as u64;
        r += ns + sl + pad_r;
    }
    Ok(r)
}

/// `eq(bin(pos), r)` with little-endian bit order (`r[0]` = LSB).
pub fn eval_eq_bool(pos: usize, r: &[E]) -> E {
    let one = E::one();
    r.iter().enumerate().fold(one, |acc, (j, &rj)| {
        acc * if (pos >> j) & 1 == 1 { rj } else { one - rj }
    })
}

/// `eq(a, b)` over two extension points of equal length.
pub fn eval_eq_ext(a: &[E], b: &[E]) -> E {
    let one = E::one();
    a.iter().zip(b).fold(one, |acc, (&ai, &bi)| acc * (ai * bi + (one - ai) * (one - bi)))
}

/// `kappa(y) = y * (1 - y)`.
pub fn kappa(y: E) -> E {
    y * (E::one() - y)
}

/// Shared scalar-group evaluation constants `(z1, z2, tail)` for `GF(p^3)`.
pub fn scalar_consts() -> Result<(E, E, E), String> {
    if E::DEGREE != 3 {
        return Err("head_p312: scalar group requires GF(p^3)".into());
    }
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    Ok((z1, z2, (one + x) * (one + x2)))
}

/// One scalar-group `LinTerm` on oracle 6 at `offset` (`log_size = 2`), evaluating `coef * m`.
pub fn scalar_term(offset: u64, coef: E) -> Result<LinTerm<E>, String> {
    let (z1, z2, tail) = scalar_consts()?;
    Ok(LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset,
        log_size: 2,
        point: vec![z1, z2],
        coef: coef * tail,
    })
}

/// Linear terms for `scale * H(point)` on oracle 6 round blocks.
pub fn round_block_terms(
    cell_of: impl Fn(u64) -> u64,
    point: &[E],
    degs: &[usize],
    scale: E,
) -> Result<Vec<LinTerm<E>>, String> {
    if point.len() != degs.len() || point.is_empty() {
        return Err("head_p312: round block point/degree arity mismatch".into());
    }
    mp::check_mask_degrees(degs)?;
    let mut kc = None;
    let mut out = Vec::new();
    for (j, (&g, &d)) in point.iter().zip(degs).enumerate() {
        let at = cell_of(j as u64);
        let mut ts = mp::round_block_with(&mut kc, g, d, at)?;
        for t in ts.iter_mut() {
            t.oracle = ORACLE_BOUNDARY;
            t.coef *= scale;
        }
        out.extend(ts);
    }
    Ok(out)
}

/// Linear terms for `scale * sumH = scale * 2^(k-1) * sum_{j=0}^{k-1} (s_j(0) + s_j(1))`
/// on oracle 6 round blocks (NX-2 sum functional for Form Z0 units `DS` and `M`).
pub fn sum_h_terms(
    cell_of: impl Fn(u64) -> u64,
    degs: &[usize],
    scale: E,
) -> Result<Vec<LinTerm<E>>, String> {
    if degs.is_empty() {
        return Err("head_p312: empty degree table for sumH".into());
    }
    mp::check_mask_degrees(degs)?;
    let k = degs.len();
    let w = scale * E::from_base(B::from(1u64 << (k - 1)));
    let mut kc = None;
    let mut out = Vec::new();
    for (j, &d) in degs.iter().enumerate() {
        let at = cell_of(j as u64);
        for g in [E::zero(), E::one()] {
            let mut ts = mp::round_block_with(&mut kc, g, d, at)?;
            for t in ts.iter_mut() {
                t.oracle = ORACLE_BOUNDARY;
                t.coef *= w;
            }
            out.extend(ts);
        }
    }
    Ok(out)
}

fn inp(why: impl Into<String>) -> Refused {
    Refused { site: V4Site::Input, why: why.into() }
}

/// Verify form (b) rounds against a degree table on `TView::new(t)`.
pub fn verify_form_b_rounds(
    mut expected: E,
    degs: &[usize],
    rounds: &[Vec<E>],
    t: &mut Transcript,
    err_name: &str,
) -> Result<(Vec<E>, E), Refused> {
    if rounds.len() != degs.len() || degs.is_empty() {
        return Err(inp(format!("{err_name}: {} rounds, want {}", rounds.len(), degs.len())));
    }
    let mut point = Vec::with_capacity(degs.len());
    for (j, (&d, wire)) in degs.iter().zip(rounds).enumerate() {
        if wire.len() != d || d < 2 {
            return Err(inp(format!("{err_name}: round {j} len {}, degree {d}", wire.len())));
        }
        let mut h = Vec::with_capacity(d + 1);
        h.push(wire[0]);
        h.push(expected - wire[0]);
        h.extend_from_slice(&wire[1..]);
        let r = {
            let mut vw = TView::new(t);
            absorb_ext(&mut vw, SC_ROUND, wire);
            E::challenge(&mut vw, SC_CH)
        };
        expected = interp_at(&h, r).ok_or_else(|| inp(format!("{err_name}: interp round {j}")))?;
        point.push(r);
    }
    Ok((point, expected))
}

/// Verify Parts 3 & 12 (`RF`, `DS` Form Z0, `M` Form Z0) on the head transcript `t` and record
/// verified state for `O_end::bind_oend`.
#[allow(clippy::too_many_arguments)]
pub fn verify_p312_head(
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    pos: usize,
    logit_frac: u32,
    rs_frac: u32,
    r_v: &[E],
    mu_ds: E,
    a_n: E,
    ds_raised: bool,
    proof: &HeadP312MaskedProof,
    t: &mut Transcript,
) -> Result<P312Verified, Refused> {
    if r_v.len() != n_vocab_vars {
        return Err(inp(format!("{NAME_P312_M_ROUNDS}: r_v len {}", r_v.len())));
    }
    // (1) RF: ordinary masked unit, running claim = 0, mu_t = sumH_RF absorbed BEFORE eps_RF (D23).
    if proof.rf.finals.len() != 1 {
        return Err(inp(format!("{NAME_P312_RF_FINALS}: got {}", proof.rf.finals.len())));
    }
    let d_rf = degs_rf(n_s_vars);
    let eps_rf = {
        let mut vw = TView::new(t);
        absorb_ext(&mut vw, MSC_MU_T, &[proof.rf.mu_t]);
        E::challenge(&mut vw, MSC_EPS)
    };
    let (r_rf, expected_rf) =
        verify_form_b_rounds(proof.rf.mu_t, &d_rf, &proof.rf.rounds, t, NAME_P312_RF_ROUNDS)?;
    let a_f = proof.rf.finals[0];
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_f]);
    let (r_s_sl, r_b_sl) = r_rf.split_at(n_s_vars);
    let r_s = r_s_sl.to_vec();
    let r_b = r_b_sl[0];
    if kappa(r_b).is_zero() {
        return Err(inp(format!("{NAME_P312_KAPPA_ZERO}: RF r_b")));
    }

    // (2) DS (Unembed): Form Z0 (NX-1: eps = 1, mu_DS = sumH_DS + L~(r_s), no MSC_EPS squeezed).
    let d_ds = degs_ds(n_model_vars, ds_raised);
    absorb_ext(&mut TView::new(t), MSC_MU_T, &[mu_ds]);
    let (k_point, expected_ds) =
        verify_form_b_rounds(mu_ds, &d_ds, &proof.ds_rounds, t, NAME_P312_DS_ROUNDS)?;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_n]);
    let kappa_n = if ds_raised {
        let kn = kappa(k_point[n_model_vars - 1]);
        if kn.is_zero() {
            return Err(inp(format!("{NAME_P312_KAPPA_ZERO}: unembed DS")));
        }
        kn
    } else {
        E::zero()
    };

    // (3) M (head_mh): Form Z0 (NX-1: eps = 1, mu_M = sumH_M + mh~(r_s), no MSC_EPS squeezed).
    if proof.m_unit.finals.len() != 1 {
        return Err(inp(format!("{NAME_P312_M_FINALS}: got {}", proof.m_unit.finals.len())));
    }
    let d_m = degs_m(n_vocab_vars);
    absorb_ext(&mut TView::new(t), MSC_MU_T, &[proof.m_unit.mu_t]);
    let (r_m, expected_m) =
        verify_form_b_rounds(proof.m_unit.mu_t, &d_m, &proof.m_unit.rounds, t, NAME_P312_M_ROUNDS)?;
    let a_m = proof.m_unit.finals[0];
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_m]);
    if kappa(r_m[n_vocab_vars - 1]).is_zero() {
        return Err(inp(format!("{NAME_P312_KAPPA_ZERO}: M unit")));
    }

    PENDING.with(|p| {
        *p.borrow_mut() = Some(PendingP312 {
            n_s_vars,
            n_model_vars,
            n_vocab_vars,
            pos,
            logit_frac,
            rs_frac,
            r_v: r_v.to_vec(),
            r_s: r_s.clone(),
            r_b,
            eps_rf,
            expected_rf,
            a_f,
            mu_ds,
            k_point: k_point.clone(),
            expected_ds,
            a_n,
            ds_raised,
            mu_m: proof.m_unit.mu_t,
            r_m,
            expected_m,
            a_m,
        });
    });

    Ok(P312Verified { r_s, r_b, k_point, a_n, kappa_n })
}

/// Inputs to [`build_p312_claims`] (shared by prover and verifier to guarantee exact algebraic parity).
pub struct P312ClaimInputs<'a> {
    pub geo: HeadGeo,
    pub stmt: u8,
    pub head_live_round0: u64,
    pub rs_slot_offset: u64,
    pub rs_slot_log_size: u32,
    pub logit_col0_offset: u64,
    pub logit_col0_log_size: u32,
    pub unembed_offset: u64,
    pub unembed_log_size: u32,
    pub pos: usize,
    pub logit_frac: u32,
    pub rs_frac: u32,
    pub r_v: &'a [E],
    pub r_s: &'a [E],
    pub r_b: E,
    pub eps_rf: E,
    pub expected_rf: E,
    pub a_f: E,
    pub mu_ds: E,
    pub k_point: &'a [E],
    pub expected_ds: E,
    pub a_n: E,
    pub ds_raised: bool,
    pub mu_m: E,
    pub r_m: &'a [E],
    pub expected_m: E,
    pub a_m: E,
}

/// Build the 5 `O_end` linear claims `[LINK, SIGMA_DS, SIGMA_M, ULINK_RF, XCLOSE_M]`.
pub fn build_p312_claims(inp: &P312ClaimInputs<'_>) -> Result<[LinClaim<E>; 5], String> {
    let n_s = inp.r_s.len();
    let n_k = inp.k_point.len();
    let n_v = inp.r_v.len();
    let d_rf = degs_rf(n_s);
    let d_ds = degs_ds(n_k, inp.ds_raised);
    let d_m = degs_m(n_v);

    let rf_first = inp.head_live_round0;
    let m_first = rf_first + d_rf.len() as u64;
    let m_end = m_first + d_m.len() as u64;
    if m_end > OEX3_HEAD_END_MAX {
        return Err(format!("{NAME_P312_OEX3}: end round {m_end} > {OEX3_HEAD_END_MAX}"));
    }
    if inp.geo.round0 < n_k as u64 {
        return Err(format!("{NAME_P312_SLOT}: round0 {} < n_model_vars {n_k}", inp.geo.round0));
    }
    let ds_first_abs = inp.geo.round0 - n_k as u64;
    let ds_cell = |j: u64| inp.geo.base + BLOCK_CELLS * (ds_first_abs + j);
    let rf_cell = |j: u64| inp.geo.round_cell(rf_first, j);
    let m_cell = |j: u64| inp.geo.round_cell(m_first, j);

    let scal_cells = oend_scal_cells(inp.stmt);
    let cell_m_u_rf = inp.geo.scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, Q_M_U_RF, 0)?;
    let cell_m_m = inp.geo.scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, Q_M_M, 0)?;

    let one = E::one();
    let mut r_rf = Vec::with_capacity(n_s + 1);
    r_rf.extend_from_slice(inp.r_s);
    r_rf.push(inp.r_b);

    // 1. LINK: H_RF(r_s, r_b) - eps_rf * A_f * (1 - r_b) * sumH_DS - eps_rf * A_f * r_b * sumH_M
    //        = expected_rf - eps_rf * A_f * (1 - r_b) * mu_DS - eps_rf * A_f * r_b * mu_M
    let c_ds = inp.eps_rf * inp.a_f * (one - inp.r_b);
    let c_m = inp.eps_rf * inp.a_f * inp.r_b;
    let mut link_terms = round_block_terms(rf_cell, &r_rf, &d_rf, one)?;
    link_terms.extend(sum_h_terms(ds_cell, &d_ds, E::zero() - c_ds)?);
    link_terms.extend(sum_h_terms(m_cell, &d_m, E::zero() - c_m)?);
    let link = LinClaim {
        terms: link_terms,
        value: inp.expected_rf - c_ds * inp.mu_ds - c_m * inp.mu_m,
    };

    // 2. SIGMA_DS: H_DS(k_point) + A_N * W_unemb~(r_v || k_point) = expected_ds
    let mut sigma_ds_terms = round_block_terms(ds_cell, inp.k_point, &d_ds, one)?;
    let mut w_pt = Vec::with_capacity(n_v + n_k);
    w_pt.extend_from_slice(inp.r_v);
    w_pt.extend_from_slice(inp.k_point);
    sigma_ds_terms.push(LinTerm {
        oracle: ORACLE_MODEL,
        offset: inp.unembed_offset,
        log_size: inp.unembed_log_size,
        point: w_pt,
        coef: inp.a_n,
    });
    let sigma_ds = LinClaim { terms: sigma_ds_terms, value: inp.expected_ds };

    // 3. SIGMA_M: H_M(r_m) = expected_m - w~(r_m) * A_M, w~(r_m) = eq(pos, r_s) * eq(r_v, r_m)
    let w_at_rm = eval_eq_bool(inp.pos, inp.r_s) * eval_eq_ext(inp.r_v, inp.r_m);
    let sigma_m = LinClaim {
        terms: round_block_terms(m_cell, inp.r_m, &d_m, one)?,
        value: inp.expected_m - w_at_rm * inp.a_m,
    };

    // 4. ULINK_RF: -r_b * 2^-k0 * rs_0~(r_s) + kappa(r_b) * m_u_rf = A_f - (1 - r_b) * 2^f * eq(pos, r_s)
    if !crate::committed_rowscale::rowscale_fracs_in_domain(&[inp.rs_frac]) {
        return Err(format!("{NAME_P312_SLOT}: rs_frac {} out of domain", inp.rs_frac));
    }
    let two_k0 = crate::resident::reduce::lift(crate::wide::pow2::<B>(inp.rs_frac as i32));
    let inv_2k0 = two_k0.inverse().ok_or("2^k0 not invertible")?;
    let two_f = crate::resident::reduce::lift(crate::wide::pow2::<B>(inp.logit_frac as i32));
    let q0_at_rs = two_f * eval_eq_bool(inp.pos, inp.r_s);
    let ulink_rf = LinClaim {
        terms: vec![
            LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: inp.rs_slot_offset,
                log_size: inp.rs_slot_log_size,
                point: inp.r_s.to_vec(),
                coef: E::zero() - inp.r_b * inv_2k0,
            },
            scalar_term(cell_m_u_rf, kappa(inp.r_b))?,
        ],
        value: inp.a_f - (one - inp.r_b) * q0_at_rs,
    };

    // 5. XCLOSE_M: M~(r_m) + kappa(r_m[n_v - 1]) * m_M = A_M
    let xclose_m = LinClaim {
        terms: vec![
            LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: inp.logit_col0_offset,
                log_size: inp.logit_col0_log_size,
                point: inp.r_m.to_vec(),
                coef: one,
            },
            scalar_term(cell_m_m, kappa(inp.r_m[n_v - 1]))?,
        ],
        value: inp.a_m,
    };

    Ok([link, sigma_ds, sigma_m, ulink_rf, xclose_m])
}

/// `O_end` binder hook for parts 3 and 12 (`head_live`, `q = 1383..=1391`).
/// Ignores the `"n3"` band (N3 slot 0 is a separate `0xF6` lane).
pub fn bind_oend(v: &mut V4Verifier, owner: &OendOwner) -> Result<usize, Refused> {
    if owner.name != "head_live" {
        return Ok(0);
    }
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    let pend = PENDING.with(|p| p.borrow_mut().take());
    let active = head_p312_pair_ok_at(stmt).map_err(|w| Refused { site: V4Site::Statement, why: w.into() })?;
    if !active {
        if pend.is_some() {
            return no(V4Site::Input, NAME_P312_UNEXPECTED);
        }
        return Ok(0);
    }
    if !v.st.hiding.weights() {
        return Ok(0);
    }
    let Some(p) = pend else {
        return no(V4Site::Input, NAME_P312_MISSING);
    };
    if Q_M_U_RF < owner.q_first || Q_M_M > owner.q_last {
        return no(V4Site::Statement, format!("{NAME_P312_SLOT}: scalar home outside {}", owner.name));
    }
    let (_, seq, layers) = v.st.shape;
    let geo = v.head_geo()?;
    let btab = cv::v4::boundary_slot_table(seq, layers)
        .ok_or_else(|| inp(format!("{NAME_P312_SLOT}: no boundary slot table")))?;
    let rs_name = format!("rowscale_vec_{}", 2 * layers);
    let rs_slot = btab
        .iter()
        .find(|s| s.name == rs_name)
        .ok_or_else(|| inp(format!("{NAME_P312_SLOT}: missing {rs_name}")))?;
    if rs_slot.log_size as usize != p.n_s_vars {
        return no(V4Site::Input, format!("{NAME_P312_SLOT}: {rs_name} log_size {} != {}", rs_slot.log_size, p.n_s_vars));
    }
    let lc_slot = btab
        .iter()
        .find(|s| s.name == "logit_col_0")
        .ok_or_else(|| inp(format!("{NAME_P312_SLOT}: missing logit_col_0")))?;
    if lc_slot.log_size as usize != p.n_vocab_vars {
        return no(V4Site::Input, format!("{NAME_P312_SLOT}: logit_col_0 log_size {} != {}", lc_slot.log_size, p.n_vocab_vars));
    }
    let mslots = model_slots(layers);
    let unemb = mslots
        .iter()
        .find(|s| s.name == "unembedding")
        .ok_or_else(|| inp(format!("{NAME_P312_SLOT}: missing unembedding slot")))?;
    if unemb.log_size as usize != p.n_model_vars + p.n_vocab_vars {
        return no(V4Site::Input, format!("{NAME_P312_SLOT}: unembedding log_size {}", unemb.log_size));
    }
    let head_live_round0 = head_live_first_round(seq, layers, stmt).map_err(inp)?;

    let claims = build_p312_claims(&P312ClaimInputs {
        geo,
        stmt,
        head_live_round0,
        rs_slot_offset: rs_slot.offset,
        rs_slot_log_size: rs_slot.log_size,
        logit_col0_offset: lc_slot.offset,
        logit_col0_log_size: lc_slot.log_size,
        unembed_offset: unemb.offset,
        unembed_log_size: unemb.log_size,
        pos: p.pos,
        logit_frac: p.logit_frac,
        rs_frac: p.rs_frac,
        r_v: &p.r_v,
        r_s: &p.r_s,
        r_b: p.r_b,
        eps_rf: p.eps_rf,
        expected_rf: p.expected_rf,
        a_f: p.a_f,
        mu_ds: p.mu_ds,
        k_point: &p.k_point,
        expected_ds: p.expected_ds,
        a_n: p.a_n,
        ds_raised: p.ds_raised,
        mu_m: p.mu_m,
        r_m: &p.r_m,
        expected_m: p.expected_m,
        a_m: p.a_m,
    })
    .map_err(inp)?;

    let (sk_link, sk_ulink, sk_xm) = skip_flags();
    let keep = [!sk_link, true, true, !sk_ulink, !sk_xm];
    let mut n = 0usize;
    for (c, k) in claims.iter().zip(keep) {
        if k {
            v.mixed_claim(c, super::MixedKind::HeadP312)?;
            n += 1;
        }
    }
    Ok(n)
}
