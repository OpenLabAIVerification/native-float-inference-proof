//! Half-open requant in form H, verifier side (spec v1.2.1 1.7).
//!
//! Per head: `q = round_div(z, D)`, ties toward zero. Committed per element:
//! `sigma, m_lo, m_hi, A'_lo, B'_lo`; virtual: `z` (the numerator) and the
//! high limbs `A'_hi, B'_hi`. The legs, in leg order:
//! `m_lo, m_hi, A'_lo, A'_hi, B'_lo, B'_hi`, with
//! `A' = (1 - 2 sigma) z - m D + floor((D-1)/2)` and
//! `B' = floor(D/2) + m D - (1 - 2 sigma) z`. The verifier never checks the
//! choice of `sigma`: at `m = 0` both values give `q = 0`.

use super::field::{B, ChallengeField, table_mle};
use ark_ff::Field;
use zkml_verifier::fasr_next::{REQ_DMB, REQ_QB, ReqParams};

/// Legs per head.
pub const N_LEGS: usize = 6;
/// Committed slots of the requant stack (padded to 8 with zero slots).
pub const N_SLOTS: usize = 5;
/// DS atoms: `sigma, m_lo, m_hi, A'_lo, B'_lo, z`.
pub const N_ATOMS: usize = 6;

/// One requant head with its public denominators (one per row).
#[derive(Clone, Debug)]
pub struct ReqInst {
    pub p: ReqParams,
    /// Row variables `ns`; the column variables are the low ones.
    pub row_vars: u32,
    /// `D[row]`, `2^row_vars` entries.
    pub d: Vec<u64>,
}

/// Why a requant statement is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqRefusal {
    Params,
    Denom,
    /// `out_frac < num_frac` at statement version 4 and later.
    FracOrder,
}

/// Refusal text of the frac-order screen (site `ReqFracOrder`).
pub const NAME_FRAC_ORDER: &str = "requant out_frac below num_frac";
/// Refusal text of both U-domain doors at statement version 4 (E-26 (7)(a), T-E26-13).
pub const NAME_U_DOMAIN_V4: &str = "requant in the U domain at statement version 4";
/// VCAP-named poison feature isolating U-domain Door 1 removal (`T-E26-13` positive control).
/// Forbidden from every shipping or test Cargo.toml manifest.
pub const VCAP_POISON_FEAT_DOOR1: &str = "poison_e26_u_domain_door1";
/// VCAP-named poison feature isolating U-domain Door 2 removal (`T-E26-13` positive control).
/// Forbidden from every shipping or test Cargo.toml manifest.
pub const VCAP_POISON_FEAT_DOOR2: &str = "poison_e26_u_domain_door2";
/// Complete list of VCAP E-26 poison feature names forbidden from Cargo manifests.
pub const VCAP_POISON_FEATURES: [&str; 2] = [VCAP_POISON_FEAT_DOOR1, VCAP_POISON_FEAT_DOOR2];

impl ReqInst {
    pub fn n(&self) -> usize {
        self.p.n_vars as usize
    }
    pub fn col_vars(&self) -> usize {
        (self.p.n_vars - self.row_vars) as usize
    }

    /// Leg widths in leg order, low limbs at `split`.
    pub fn leg_widths(&self, split: u32) -> [u32; N_LEGS] {
        let (q, d) = (self.p.qb - split, self.p.dmb - split);
        [split, q, split, d, split, d]
    }

    /// Statement screen before any challenge. `pinned` (production) also
    /// requires the digest values `(qb, dmb) = (31, 32)`.
    pub fn screen(&self, split: u32, pinned: bool) -> Result<(), ReqRefusal> {
        self.screen_at(split, pinned, zkml_verifier::fasr_next::STMT_V3)
    }

    /// [`Self::screen`] at statement version `sv` (v4 refuses order NONE).
    /// From version 4 (and 0xF4, 0xF5) `out_frac < num_frac` is refused: there
    /// `z = num 2^(out_frac - num_frac)` holds a field inverse of a power of 2.
    pub fn screen_at(&self, split: u32, pinned: bool, sv: u8) -> Result<(), ReqRefusal> {
        let p = &self.p;
        if !p.shape_ok_at(sv) || self.row_vars > p.n_vars || !p.form_h_ok(split) {
            return Err(ReqRefusal::Params);
        }
        if pinned && (p.qb, p.dmb) != (REQ_QB, REQ_DMB) {
            return Err(ReqRefusal::Params);
        }
        if zkml_verifier::fasr_next::is_v6zk(sv) {
            // Exact 0xF6: clear D_b is omitted (range bound D in [1, 2^32] lives in Den trees).
            if !self.d.is_empty() || p.dmb > REQ_DMB {
                return Err(ReqRefusal::Denom);
            }
        } else {
            if self.d.len() != 1usize << self.row_vars {
                return Err(ReqRefusal::Params);
            }
            let max_d = 1u64 << p.dmb;
            if self.d.iter().any(|&d| d == 0 || d > max_d) {
                return Err(ReqRefusal::Denom);
            }
        }
        // Last: a disabled ReqFracOrder site must skip no other screen.
        let v4 = zkml_verifier::fasr_next::base_version(sv) >= zkml_verifier::fasr_next::STMT_V4;
        if v4 && p.out_frac < p.num_frac {
            return Err(ReqRefusal::FracOrder);
        }
        Ok(())
    }

    /// `D` per row as base elements.
    pub fn d_col(&self) -> Vec<B> {
        self.d.iter().map(|&d| B::from(d)).collect()
    }
    /// `floor(D/2)` per row.
    pub fn dh_col(&self) -> Vec<B> {
        self.d.iter().map(|&d| B::from(d / 2)).collect()
    }
    /// `D~` and `Dh~` at `rho`: only the row coordinates matter.
    pub fn d_at<C: ChallengeField>(&self, rho: &[C]) -> Option<(C, C)> {
        let r = rho.get(self.col_vars()..)?;
        Some((table_mle(&self.d_col(), r)?, table_mle(&self.dh_col(), r)?))
    }
}

/// The form-H legs from the atoms and `D, floor(D/2)`, in leg order.
#[allow(clippy::too_many_arguments)]
pub fn req_legs<T: Field>(
    split: u32,
    sigma: T,
    m_lo: T,
    m_hi: T,
    a_lo: T,
    b_lo: T,
    z: T,
    d: T,
    dh: T,
) -> [T; N_LEGS] {
    let two_s = T::from(2u64).pow([split as u64]);
    let inv = two_s.inverse().expect("2^k != 0");
    let s = T::one() - sigma - sigma;
    let m = m_lo + two_s * m_hi;
    let dl = d - T::one() - dh;
    let a = s * z - m * d + dl;
    let b = dh + m * d - s * z;
    [m_lo, m_hi, a_lo, (a - a_lo) * inv, b_lo, (b - b_lo) * inv]
}

/// `2^e` in the field for a signed `e`.
pub fn pow2<C: ChallengeField>(e: i64) -> C {
    let t = C::from(2u64).pow([e.unsigned_abs()]);
    if e >= 0 {
        t
    } else if let Some(b) = super::field::inv_pow2_base(e.unsigned_abs()) {
        // `2^-k` from the table of base inverses (the field element `t.inverse()` is)
        C::from_base(b)
    } else {
        t.inverse().expect("2^k != 0")
    }
}

/// Refusal text of the attention value cap (the prover's mirror of R2').
pub const NAME_V_CAP: &str = "attention value code above its cap";

/// Largest `out_frac` the exact `u128` cap math takes.
pub const AV_A_MAX: u32 = 63;

/// The `av` alias-edge condition of R2' for one denominator. `mag` is the
/// magnitude of a V code in units of `2^-9`; `a` is `out_frac`. True iff
/// `d * mag * 2^(a-9) + Q d + floor(d/2) < p` with `Q = 2^qb - 1`, which is
/// the no-alias condition of Lemma NA on every cell `|z| <= value * 2^a * d`.
/// All math is in `u128`; `a > 63`, `qb > 64`, `d = 0` and any overflow give
/// `false`.
pub fn av_alias_ok(d: u64, mag: u64, a: u32, qb: u32) -> bool {
    if a > AV_A_MAX || qb > 64 || d == 0 {
        return false;
    }
    let (d, p) = (d as u128, super::field::P as u128);
    let q = (1u128 << qb) - 1;
    let lhs = d.checked_mul(mag as u128).and_then(|x| x.checked_mul(1u128 << a));
    let rhs = q.checked_mul(d).and_then(|x| x.checked_add(d / 2)).and_then(|x| x.checked_mul(512));
    match (lhs, rhs) {
        (Some(l), Some(r)) => l.checked_add(r).is_some_and(|t| t < p * 512),
        _ => false,
    }
}

/// The R2' cap for a KV group: the largest OCP E4M3 magnitude code `k` in
/// `1..=126` with [`av_alias_ok`] true at `d_max`, the largest denominator of
/// the group. `None` if no code passes (the statement is refused by name).
pub fn v_cap_code(d_max: u64, a: u32, qb: u32) -> Option<u32> {
    (1..=126u32)
        .rev()
        .find(|&k| av_alias_ok(d_max, super::cast_table::mag(k) as u64, a, qb))
}

/// Check that no VCAP E-26 poison feature name is declared or enabled in a
/// feature list (Cargo manifest `[features]` keys or active build features).
/// Returns `Err(name)` on the first offending poison feature name.
pub fn check_no_vcap_poison_features(features: &[&str]) -> Result<(), &'static str> {
    for &f in features {
        let trimmed = f.trim();
        for &poison in &VCAP_POISON_FEATURES {
            if trimmed == poison {
                return Err(poison);
            }
        }
    }
    Ok(())
}

/// Two-door U-domain refusal screen (E-26 (7)(a), T-E26-13):
/// - Door 1 (`Site::Statement`): refuses `avn_none` at base version >= 4 before any squeeze.
/// - Door 2 (`Site::ReqParams`): delegates to `inst.screen_at(split, pinned, sv)` and refuses
///   `REQ_ORDER_NONE` at base version >= 4.
/// Passing `door1_poisoned` / `door2_poisoned` models the VCAP isolated poison controls
/// (never using `site::mutate(Site::Statement)`, which disables all statement checks).
#[allow(clippy::too_many_arguments)]
pub fn u_domain_doors_at(
    sv: u8,
    avn_none: bool,
    inst: &ReqInst,
    split: u32,
    pinned: bool,
    door1_poisoned: bool,
    door2_poisoned: bool,
) -> Result<(), (&'static str, super::site::Site)> {
    use super::site::{Site, reject};
    use zkml_verifier::fasr_next::{REQ_ORDER_AVN, REQ_ORDER_NONE, STMT_V4, base_version};

    let v4 = base_version(sv) >= STMT_V4;
    if v4 && avn_none && !door1_poisoned {
        let _ = reject::<()>(Site::Statement);
        return Err((NAME_U_DOMAIN_V4, Site::Statement));
    }
    let check_inst = if v4 && door2_poisoned && inst.p.order == REQ_ORDER_NONE {
        let mut c = inst.clone();
        c.p.order = REQ_ORDER_AVN;
        c
    } else {
        inst.clone()
    };
    match check_inst.screen_at(split, pinned, sv) {
        Ok(()) => Ok(()),
        Err(ReqRefusal::Params) if v4 && inst.p.order == REQ_ORDER_NONE => {
            let _ = reject::<()>(Site::ReqParams);
            Err((NAME_U_DOMAIN_V4, Site::ReqParams))
        }
        Err(ReqRefusal::Params) => {
            let _ = reject::<()>(Site::ReqParams);
            Err(("requant params invalid", Site::ReqParams))
        }
        Err(ReqRefusal::Denom) => {
            let _ = reject::<()>(Site::ReqDenom);
            Err(("requant denominator out of range", Site::ReqDenom))
        }
        Err(ReqRefusal::FracOrder) => {
            let _ = reject::<()>(Site::ReqFracOrder);
            Err((NAME_FRAC_ORDER, Site::ReqFracOrder))
        }
    }
}
