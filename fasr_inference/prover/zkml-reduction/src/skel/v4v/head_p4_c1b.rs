use std::cell::RefCell;

use ark_ff::{Field, One, Zero};

use super::head_p312_c1b::{
    degs_m, degs_rf, head_live_first_round, kappa, round_block_terms, scalar_term,
    verify_form_b_rounds, OEX3_HEAD_END_MAX, Q_M_U_NORM, Q_M_X_NORM,
};
use super::{no, Refused, V4Site, V4Verifier};
use crate::committed_rowscale::{fuse_eq_points, SLOT_FINAL};
use crate::fasr_next::c2p_verify as cv;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::msc::{LinClaim, LinTerm, ORACLE_BOUNDARY};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_FINALS};
use crate::fasr_next::tview::TView;
use crate::goldilocks::{Ext as E, Goldilocks as B};
use crate::matmul::EvalClaim;
use crate::resident::reduce::masked_port::{self as mp, ClearPart, MaskedPort};
use crate::skel::mask_slot::{oend_scal_cells, HeadGeo, OendOwner, Q_UNEMBED};
use crate::transcript::Transcript;

/// Seed instance ID in label space 0 for `head_norm` (disjoint from `RF = 0x3000`, `M = 0x3001`).
pub const HEAD_LIVE_INST_NORM: u32 = 0x3002;

pub const NAME_HN1: &str = "head_p4: HN1 clear finals at masked head norm";
pub const NAME_HN2: &str = "head_p4: HN2 incoming claim offset not bound";
pub const NAME_HN3: &str = "head_p4: HN3 raised coordinates";
pub const NAME_HN4: &str = "head_p4: HN4 u link degenerate point";
pub const NAME_HN5: &str = "head_p4: HN5 row scale slot not the head slot";
pub const NAME_HN6: &str = "head_p4: HN6 scale certificate missing at version 6";
pub const NAME_HN_MISSING: &str = "head_p4: masked head_norm proof missing";
pub const NAME_HN_UNEXPECTED: &str = "head_p4: masked head_norm proof unexpected on clear arm";
pub const NAME_HN_ROUNDS: &str = "head_p4: round count or degree table mismatch";
pub const NAME_HN_FINALS: &str = "head_p4: masked finals count != 2";
pub const NAME_HN_KAPPA_ZERO: &str = "head_p4: kappa zero at raised coordinate";
pub const NAME_HN_VF_MISSING: &str = "head_p4: VfinalA fold scalar missing while VfinalA is listed";
pub const NAME_HN_SLOT: &str = "head_p4: missing oracle-6 boundary slot";
pub const NAME_HN_OEX3: &str = "head_p4: OE-X3 head reserve overflow";
pub const NAME_HN_CERT_V6: &str =
    crate::fasr_next::n3_slot0::N3_NAMES[crate::fasr_next::n3_slot0::N3Name::RevealedRowscaleCert as usize];

/// Wire proof for part 4 (`HeadNorm` masked 2-atom unit).
#[derive(Clone, Debug)]
pub struct HeadP4MaskedProof {
    /// 2-atom masked `head_norm` unit (`n_s_vars` rounds, `degs = [2; n - 2] ++ [3, 3]`, `[A_x, A_uN]`).
    pub norm: MaskedPort,
    /// M-X91 C1a fold scalar `V_x` ONLY when `ClearPart::VfinalA` is on `CLEAR_AT_C1B` (`0xF5`).
    /// Must be `None` at `0xF6` (`HN1`) and once `VfinalA` leaves `CLEAR_AT_C1B`.
    pub x_final_vf: Option<E>,
}

/// B5 handoff record for Layer 15's masked `X3` receiver when `VfinalA` is off (`0xF6` or post-P7).
/// No production claim may open a separate `"Xm"` matrix; `m_x` is read once at Layer 15's consumer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadXHand {
    pub point: Vec<E>,
    pub a_x: E,
    pub kappa_x: E,
    pub q_mx: u64,
}

#[derive(Clone, Debug)]
struct PendingP4 {
    n_s_vars: usize,
    n_vocab_vars: usize,
    rs_slot: usize,
    rs_frac: u32,
    eps: E,
    expected_final: E,
    r_s2: Vec<E>,
    a_x: E,
    a_u: E,
    kappa_n: E,
    fuse_c: E,
    fuse_z: Vec<E>,
    vf_fold: Option<(E, E)>, // (vf_x, alpha) when VfinalA listed
}

thread_local! {
    static PENDING: RefCell<Option<PendingP4>> = const { RefCell::new(None) };
    static HEAD_X_HAND: RefCell<Option<HeadXHand>> = const { RefCell::new(None) };
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static SKIP_SIGMA: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SKIP_ULINK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_N3_SLOT0: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct P4SkipGuard;

#[cfg(any(test, feature = "test-support"))]
impl P4SkipGuard {
    pub fn on(skip_sigma: bool, skip_ulink: bool) -> Self {
        SKIP_SIGMA.with(|c| c.set(skip_sigma));
        SKIP_ULINK.with(|c| c.set(skip_ulink));
        P4SkipGuard
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for P4SkipGuard {
    fn drop(&mut self) {
        SKIP_SIGMA.with(|c| c.set(false));
        SKIP_ULINK.with(|c| c.set(false));
    }
}

#[cfg(any(test, feature = "test-support"))]
pub struct TestN3Slot0Guard;

#[cfg(any(test, feature = "test-support"))]
impl TestN3Slot0Guard {
    pub fn present() -> Self {
        TEST_N3_SLOT0.with(|c| c.set(true));
        TestN3Slot0Guard
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for TestN3Slot0Guard {
    fn drop(&mut self) {
        TEST_N3_SLOT0.with(|c| c.set(false));
    }
}

thread_local! {
    static LIVE_N3_SLOT0: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LIVE_N3_CERT_DIGEST: RefCell<Option<[u8; 32]>> = const { RefCell::new(None) };
}

/// RAII guard installed by the live model verifier at exact `0xF6` before the head runs when
/// layer `L - 1` carries `n3_final` (cleared unconditionally on drop/unwind; Layer `L - 1`
/// verification, `check_oend_note_present`, and `n3_oend_c1b::end_checks` then enforce
/// cryptographic validity, W0B-4/W0B-5 root/digest binding, and all 31 duties).
pub struct LiveN3Slot0Guard {
    prev: bool,
    prev_digest: Option<[u8; 32]>,
}

impl LiveN3Slot0Guard {
    pub fn set(present: bool) -> Self {
        Self::set_with_digest(present, None)
    }

    /// Install both the pre-head HN6 presence flag and the wire layer-0 `n3_final` certificate
    /// digest (`W0B-5`) for `hn6_note_live_head_bind` during `verify_resident_head_sound`.
    pub fn set_with_digest(present: bool, cert_digest: Option<[u8; 32]>) -> Self {
        let prev = LIVE_N3_SLOT0.with(|c| {
            let old = c.get();
            c.set(present);
            old
        });
        let prev_digest =
            LIVE_N3_CERT_DIGEST.with(|d| std::mem::replace(&mut *d.borrow_mut(), cert_digest));
        LiveN3Slot0Guard { prev, prev_digest }
    }
}

impl Drop for LiveN3Slot0Guard {
    fn drop(&mut self) {
        LIVE_N3_SLOT0.with(|c| c.set(self.prev));
        LIVE_N3_CERT_DIGEST.with(|d| *d.borrow_mut() = self.prev_digest);
    }
}

/// Read the pre-head `n3_final` certificate digest staged by `LiveN3Slot0Guard` (or from an
/// already-verified Mode T note), for W0B-5 head-to-N3 Part 7 binding.
pub fn live_n3_cert_digest() -> Option<[u8; 32]> {
    LIVE_N3_CERT_DIGEST
        .with(|d| *d.borrow())
        .or_else(|| crate::fasr_next::n3_slot0::mode_t::peek_verified().map(|n| n.digest))
}

pub fn n3_slot0_present() -> bool {
    let live = LIVE_N3_SLOT0.with(|c| c.get())
        || crate::fasr_next::n3_slot0::mode_t::peek_verified().is_some();
    #[cfg(any(test, feature = "test-support"))]
    return live || TEST_N3_SLOT0.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    live
}

fn skip_flags() -> (bool, bool) {
    #[cfg(any(test, feature = "test-support"))]
    return (SKIP_SIGMA.with(|c| c.get()), SKIP_ULINK.with(|c| c.get()));
    #[cfg(not(any(test, feature = "test-support")))]
    (false, false)
}

/// Reset thread-local pending state and B5 handoff at the start/end of a proof body.
pub fn reset() {
    PENDING.with(|p| *p.borrow_mut() = None);
    HEAD_X_HAND.with(|h| *h.borrow_mut() = None);
}

pub fn take_head_x_hand() -> Option<HeadXHand> {
    HEAD_X_HAND.with(|h| h.borrow_mut().take())
}

/// True at `0xF6`, and at `0xF5` when `HeadNorm` is off `CLEAR_AT_C1B`.
/// False at all other 254 bytes (including `0x04` and `0xF4`).
pub fn head_p4_masked_at(stmt: u8) -> bool {
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        return true;
    }
    zkml_verifier::fasr_next::is_c1b(stmt) && !mp::c1b_listed_at(stmt, ClearPart::HeadNorm)
}

/// [`head_p4_masked_at`] at the active statement byte (verifier switch when armed, else prover SB14).
pub fn head_p4_masked_now() -> bool {
    head_p4_masked_at(crate::skel::mask_slot::active_oend_stmt_byte())
}

/// True when `head_norm` carries the M-X91 `VfinalA` fold for Layer 15's clear `X3` cast IP
/// (`0xF5` while `ClearPart::VfinalA` stays on `CLEAR_AT_C1B`; `false` at `0xF6`).
pub fn head_p4_vf_fold_at(stmt: u8) -> bool {
    head_p4_masked_at(stmt) && mp::c1b_listed_at(stmt, ClearPart::VfinalA)
}

/// [`head_p4_vf_fold_at`] at the active statement byte.
pub fn head_p4_vf_fold_now() -> bool {
    head_p4_vf_fold_at(crate::skel::mask_slot::active_oend_stmt_byte())
}

/// Degree table of 2-atom `head_norm`: `degs = [2; n_s_vars - 2] ++ [3, 3]` (`t0 = n-1, t1 = n-2`).
pub fn degs_norm(n_s_vars: usize) -> Result<Vec<usize>, &'static str> {
    if n_s_vars < 2 {
        return Err(NAME_HN3);
    }
    let mut d = vec![2; n_s_vars];
    d[n_s_vars - 2] = 3;
    d[n_s_vars - 1] = 3;
    Ok(d)
}

fn inp(why: impl Into<String>) -> Refused {
    Refused { site: V4Site::Input, why: why.into() }
}

/// Verify Part 4 (`head_norm` masked 2-atom unit) on the head transcript `t`, record `PendingP4`
/// for `O_end::bind_oend`, and return `(r_s2, x_final_claim)` for Layer 15 (`B5`).
#[allow(clippy::too_many_arguments)]
pub fn verify_p4_head(
    stmt: u8,
    n_s_vars: usize,
    n_vocab_vars: usize,
    rs_slot: usize,
    rs_frac: u32,
    r_s: &[E],
    k_point: &[E],
    a_n: E,
    kappa_n: E,
    proof: &HeadP4MaskedProof,
    t: &mut Transcript,
) -> Result<(Vec<E>, EvalClaim<E>), Refused> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        if proof.x_final_vf.is_some() {
            return Err(inp(NAME_HN1));
        }
        if !n3_slot0_present() {
            return Err(inp(NAME_HN6));
        }
    }
    if rs_slot != SLOT_FINAL {
        return Err(inp(format!("{NAME_HN5}: got slot {rs_slot}")));
    }
    let degs = degs_norm(n_s_vars).map_err(inp)?;
    if proof.norm.finals.len() != 2 {
        return Err(inp(format!("{NAME_HN_FINALS}: got {}", proof.norm.finals.len())));
    }
    if kappa_n.is_zero() {
        return Err(inp(format!("{NAME_HN_KAPPA_ZERO}: incoming A_N")));
    }

    // D23: mu_t = sumH absorbed BEFORE eps; verifier starts at expected_0 = eps * A_N + mu_t.
    let eps = {
        let mut vw = TView::new(t);
        absorb_ext(&mut vw, MSC_MU_T, &[proof.norm.mu_t]);
        E::challenge(&mut vw, MSC_EPS)
    };
    let expected_0 = eps * a_n + proof.norm.mu_t;
    let (r_s2, expected_final) =
        verify_form_b_rounds(expected_0, &degs, &proof.norm.rounds, t, NAME_HN_ROUNDS)?;
    let (a_x, a_u) = (proof.norm.finals[0], proof.norm.finals[1]);
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_x, a_u]);

    if kappa(r_s2[n_s_vars - 1]).is_zero() || kappa(r_s2[n_s_vars - 2]).is_zero() {
        return Err(inp(format!("{NAME_HN_KAPPA_ZERO}: head_norm")));
    }
    let Some((fuse_c, fuse_z)) = fuse_eq_points(r_s, &r_s2) else {
        return Err(inp(NAME_HN4));
    };

    let mut x_point = Vec::with_capacity(k_point.len() + n_s_vars);
    x_point.extend_from_slice(k_point);
    x_point.extend_from_slice(&r_s2);

    let (x_claim_val, vf_fold) = if mp::c1b_listed_at(stmt, ClearPart::VfinalA) {
        let Some(vf_x) = proof.x_final_vf else {
            return Err(inp(NAME_HN_VF_MISSING));
        };
        let alpha = mp::c1a_fold(t, &[vf_x]);
        (vf_x, Some((vf_x, alpha)))
    } else {
        if proof.x_final_vf.is_some() {
            let name = if zkml_verifier::fasr_next::is_v6zk(stmt) {
                NAME_HN1
            } else {
                ClearPart::VfinalA.name()
            };
            return Err(inp(name));
        }
        HEAD_X_HAND.with(|h| {
            *h.borrow_mut() = Some(HeadXHand {
                point: x_point.clone(),
                a_x,
                kappa_x: kappa(r_s2[n_s_vars - 1]),
                q_mx: Q_M_X_NORM,
            });
        });
        (a_x, None)
    };

    PENDING.with(|p| {
        *p.borrow_mut() = Some(PendingP4 {
            n_s_vars,
            n_vocab_vars,
            rs_slot,
            rs_frac,
            eps,
            expected_final,
            r_s2: r_s2.clone(),
            a_x,
            a_u,
            kappa_n,
            fuse_c,
            fuse_z,
            vf_fold,
        });
    });

    Ok((r_s2, EvalClaim { point: x_point, value: x_claim_val }))
}

/// Inputs to [`build_p4_claims`] (shared by prover and verifier).
pub struct P4ClaimInputs<'a> {
    pub geo: HeadGeo,
    pub stmt: u8,
    pub head_live_round0: u64,
    pub n_vocab_vars: usize,
    pub rs_slot_offset: u64,
    pub rs_slot_log_size: u32,
    pub rs_frac: u32,
    pub eps: E,
    pub expected_final: E,
    pub r_s2: &'a [E],
    pub a_x: E,
    pub a_u: E,
    pub kappa_n: E,
    pub fuse_c: E,
    pub fuse_z: &'a [E],
    pub vf_fold: Option<(E, E)>,
}

/// Build the 2 `O_end` linear claims `[SIGMA'_HN, ULINK_HN]` for part 4.
pub fn build_p4_claims(inp: &P4ClaimInputs<'_>) -> Result<[LinClaim<E>; 2], String> {
    let n_s = inp.r_s2.len();
    let degs = degs_norm(n_s).map_err(|s| s.to_string())?;
    let rf_len = degs_rf(n_s).len() as u64;
    let m_len = degs_m(inp.n_vocab_vars).len() as u64;
    let norm_first = inp.head_live_round0 + rf_len + m_len;
    let norm_end = norm_first + degs.len() as u64;
    if norm_end > OEX3_HEAD_END_MAX {
        return Err(format!("{NAME_HN_OEX3}: end round {norm_end} > {OEX3_HEAD_END_MAX}"));
    }

    let scal_cells = oend_scal_cells(inp.stmt);
    let cell_mn = inp.geo.scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, Q_UNEMBED, 0)?;
    let cell_mun = inp.geo.scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, Q_M_U_NORM, 0)?;
    let cell_mx = inp.geo.scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, Q_M_X_NORM, 0)?;

    // 1. SIGMA': H_norm(r_s2) + (eps * kappa_N * 2^-n) * m_N [+ alpha * kappa_x * m_x]
    //          = expected_final - eps * A_x * A_u [+ alpha * (A_x - vf_x)]
    let inv_2n = E::from_base(B::from(1u64 << n_s))
        .inverse()
        .ok_or("2^n not invertible")?;
    let mut sigma_terms =
        round_block_terms(|j| inp.geo.round_cell(norm_first, j), inp.r_s2, &degs, E::one())?;
    sigma_terms.push(scalar_term(cell_mn, inp.eps * inp.kappa_n * inv_2n)?);
    let mut sigma_val = inp.expected_final - inp.eps * inp.a_x * inp.a_u;
    if let Some((vf_x, alpha)) = inp.vf_fold {
        sigma_terms.push(scalar_term(cell_mx, alpha * kappa(inp.r_s2[n_s - 1]))?);
        sigma_val += alpha * (inp.a_x - vf_x);
    }
    let sigma = LinClaim { terms: sigma_terms, value: sigma_val };

    // 2. ULINK: C * 2^-k0 * rs_0~(z) + kappa(r_s2[n - 2]) * m_uN = A_uN
    if !crate::committed_rowscale::rowscale_fracs_in_domain(&[inp.rs_frac]) {
        return Err(format!("{NAME_HN_SLOT}: rs_frac {} out of domain", inp.rs_frac));
    }
    let inv_2k0 = crate::resident::reduce::lift(crate::wide::pow2::<B>(inp.rs_frac as i32))
        .inverse()
        .ok_or("2^k0 not invertible")?;
    let ulink = LinClaim {
        terms: vec![
            LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: inp.rs_slot_offset,
                log_size: inp.rs_slot_log_size,
                point: inp.fuse_z.to_vec(),
                coef: inp.fuse_c * inv_2k0,
            },
            scalar_term(cell_mun, kappa(inp.r_s2[n_s - 2]))?,
        ],
        value: inp.a_u,
    };

    Ok([sigma, ulink])
}

/// `O_end` binder hook for part 4 (`unembed`, `q = 1392`, 1 group).
pub fn bind_oend(v: &mut V4Verifier, owner: &OendOwner) -> Result<usize, Refused> {
    if owner.name != "unembed" {
        return Ok(0);
    }
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    let pend = PENDING.with(|p| p.borrow_mut().take());
    if !head_p4_masked_at(stmt) {
        if pend.is_some() {
            return no(V4Site::Input, NAME_HN_UNEXPECTED);
        }
        return Ok(0);
    }
    if !v.st.hiding.weights() {
        return Ok(0);
    }
    let Some(p) = pend else {
        return no(V4Site::Input, NAME_HN_MISSING);
    };
    if p.rs_slot != SLOT_FINAL {
        return no(V4Site::Input, NAME_HN5);
    }
    if Q_UNEMBED < owner.q_first || Q_UNEMBED > owner.q_last {
        return no(V4Site::Statement, format!("{NAME_HN_SLOT}: Q_UNEMBED outside {}", owner.name));
    }
    let (_, seq, layers) = v.st.shape;
    let geo = v.head_geo()?;
    let btab = cv::v4::boundary_slot_table(seq, layers)
        .ok_or_else(|| inp(format!("{NAME_HN_SLOT}: no boundary slot table")))?;
    let rs_name = format!("rowscale_vec_{}", 2 * layers);
    let rs_slot = btab
        .iter()
        .find(|s| s.name == rs_name)
        .ok_or_else(|| inp(format!("{NAME_HN_SLOT}: missing {rs_name}")))?;
    if rs_slot.log_size as usize != p.n_s_vars {
        return no(V4Site::Input, format!("{NAME_HN_SLOT}: {rs_name} log_size {} != {}", rs_slot.log_size, p.n_s_vars));
    }
    let head_live_round0 = head_live_first_round(seq, layers, stmt).map_err(inp)?;

    let claims = build_p4_claims(&P4ClaimInputs {
        geo,
        stmt,
        head_live_round0,
        n_vocab_vars: p.n_vocab_vars,
        rs_slot_offset: rs_slot.offset,
        rs_slot_log_size: rs_slot.log_size,
        rs_frac: p.rs_frac,
        eps: p.eps,
        expected_final: p.expected_final,
        r_s2: &p.r_s2,
        a_x: p.a_x,
        a_u: p.a_u,
        kappa_n: p.kappa_n,
        fuse_c: p.fuse_c,
        fuse_z: &p.fuse_z,
        vf_fold: p.vf_fold,
    })
    .map_err(inp)?;

    let (sk_sigma, sk_ulink) = skip_flags();
    let keep = [!sk_sigma, !sk_ulink];
    let mut n = 0usize;
    for (c, k) in claims.iter().zip(keep) {
        if k {
            v.mixed_claim(c, super::MixedKind::HeadP4)?;
            n += 1;
        }
    }
    Ok(n)
}
