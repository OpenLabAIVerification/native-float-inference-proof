use ark_ff::PrimeField;

/// `s` must be nonzero. Verification is the single exact identity `r*s=1`
/// -- no lookup table needed, since field inverses are field-native.
pub fn reciprocal<F: PrimeField>(s: F) -> F {
    s.inverse().expect("reciprocal of zero is undefined")
}

pub fn check_reciprocal<F: PrimeField>(s: F, r: F) -> bool {
    r * s == F::one()
}

pub const MIN_RSQRT_ACCURACY_BITS: u32 = 8;

pub fn check_rsqrt_approx<F: PrimeField>(
    s: F,
    r_magnitude: u64,
    r_frac_bits: u32,
    s_frac_bits: u32,
    accuracy_bits: u32,
    s_max_magnitude_bits: u32,
) -> bool {

    if accuracy_bits < MIN_RSQRT_ACCURACY_BITS {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause4a accuracy_bits={accuracy_bits} < {MIN_RSQRT_ACCURACY_BITS}");
        }
        return false;
    }
    // (3) The residual scale is computed, never declared. `< 127` keeps
    // `1u128 << residual_frac_bits` (and the honest `prod`, which is within a
    // hair of it) inside u128.
    let residual_frac_bits = 2 * r_frac_bits + s_frac_bits;
    if residual_frac_bits >= 127 {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause3 rfb={residual_frac_bits} r_frac={r_frac_bits} s_frac={s_frac_bits}");
        }
        return false;
    }
    // (1) No sign/modulus aliasing in the revealed magnitude.
    if !crate::cast::magnitude_is_canonical::<F>(r_magnitude) {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") { eprintln!("[RSQRT] clause1 non-canonical r={r_magnitude}"); }
        return false;
    }

    if !crate::wide::magnitude_bound_is_effective::<F>(s_max_magnitude_bits) {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause2a vacuous bound {s_max_magnitude_bits} over this field");
        }
        return false;
    }
    // (2b) Pin `s` to its integer form at the public scale, under that bound.
    let (s_sign, s_mag) = match crate::wide::decompose_exact_dyadic(s, s_frac_bits, s_max_magnitude_bits) {
        Some(v) => v,
        None => { if crate::runtime::flag("ZKML_RSQRT_TRACE") { eprintln!("[RSQRT] clause2b decompose failed s_frac={s_frac_bits} bound={s_max_magnitude_bits}"); } return false; }
    };
    if s_sign || s_mag == 0 {
        return false; // s = mean-square + eps is strictly positive
    }
    // (2c) Re-discharge the bound in the u128 INTEGER domain. Not redundant with
    // (2b): it is the clause that does not depend on `decompose_exact_dyadic`
    // having been given a width it can act on, so a future regression there
    // cannot silently re-open this. `s_mag` from here on is a genuine integer
    // `< 2^s_max_magnitude_bits`, and the caller's obligation is that the honest
    // integer mean-square really is under that budget.
    if (s_mag as u128) >= (1u128 << s_max_magnitude_bits) {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause2c s_mag={s_mag} >= 2^{s_max_magnitude_bits}");
        }
        return false;
    }
    // (4) The residual, computed in u128; no wraparound available.
    let prod = match (r_magnitude as u128).checked_mul(r_magnitude as u128).and_then(|v| v.checked_mul(s_mag as u128)) {
        Some(v) => v,
        None => { if crate::runtime::flag("ZKML_RSQRT_TRACE") { eprintln!("[RSQRT] clause4 u128 overflow r={r_magnitude} s_mag={s_mag}"); } return false; }
    };
    let target = 1u128 << residual_frac_bits;
    let residual = prod.abs_diff(target);
    let max_magnitude_bits = residual_frac_bits.saturating_sub(accuracy_bits);
    let ok = residual < (1u128 << max_magnitude_bits);
    if !ok && crate::runtime::flag("ZKML_RSQRT_TRACE") {
        eprintln!("[RSQRT] accuracy res={residual} >= 2^{max_magnitude_bits} (rfb={residual_frac_bits} acc={accuracy_bits})");
    }
    ok
}

/// `2^e` in the field for any (possibly negative) integer exponent.
fn pow2<F: PrimeField>(e: i32) -> F {
    crate::wide::pow2(e)
}

#[derive(Clone, Debug)]
pub struct RsqrtNorm {
    pub e: i32,
    pub base_r_frac: u32,
    pub r_norm_mag: u64,
    pub sn: u64,
    pub sn_frac: u32,
    pub resid_sign: bool,
    pub resid_mag: u128,
    pub rem_sign: bool,
    pub rem_mag: u64,
    pub rem_frac: u32,
}

impl RsqrtNorm {
    /// Effective frac bits of the returned `r` (`r = r_norm_mag * 2^-r_frac_eff`).
    /// May be negative for small `s` (large `r`); callers build the field `r`
    /// via `r_field`.
    pub fn r_frac_eff(&self) -> i32 {
        self.base_r_frac as i32 + self.e
    }

    pub fn r_field<F: PrimeField>(&self) -> F {
        F::from(self.r_norm_mag) * pow2::<F>(-self.r_frac_eff())
    }
}

/// Whether a u64 magnitude is a GENUINE cap on `|value|` in this field, i.e.
/// whether `p` is large enough that "the claimed magnitude is a u64" says
/// anything at all. Over a <= 64-bit prime (Goldilocks) it says nothing: every
/// field element has a u64 canonical representative. Mirrors the first branch of
/// [`crate::cast::magnitude_is_canonical`].
fn u64_magnitude_is_a_real_cap<F: PrimeField>() -> bool {
    let limbs = F::MODULUS_MINUS_ONE_DIV_TWO;
    let limbs = limbs.as_ref();
    limbs.len() > 1 && limbs[1..].iter().any(|&l| l != 0)
}

/// Verifier side: checks the range, normalized-residual accuracy, and
/// reconstruction bounds. `accuracy_bits` bounds the normalized relative
/// error `|r_norm^2*sn_real - 1| < 2^-accuracy_bits`.
///
/// Part (A) (the accuracy bound) is already a pure u128 integer argument and so
/// is immune to the field-wraparound break that hit [`check_rsqrt_approx`].
/// Part (B) (the reconstruction remainder) is a field identity whose bound rests
/// on `rem_mag` being a u64: which caps `|rem|` only where `p >> 2^64`. Its
/// only instantiation today is `layernorm.rs` over BN254, where that holds (and
/// where the prover-chosen `rem_frac` buys nothing: inflating it shrinks
/// `2^-rem_frac` and grows the allowed `rem_mag` by the same factor, so the
/// certified `|rem|` bound is scale-invariant). Over a <= 64-bit field the
/// argument collapses, so this now REJECTS rather than silently falling
/// through.
pub fn check_rsqrt_normalized<F: PrimeField>(s: F, p: &RsqrtNorm, accuracy_bits: u32) -> bool {
    let (base_r_frac, sn_frac) = (p.base_r_frac, p.sn_frac);

    const MAX_E: u32 = 400;
    if sn_frac >= 62 || 2 * base_r_frac + sn_frac >= 127 || p.rem_frac >= 127 || p.e.unsigned_abs() > MAX_E {
        return false;
    }
    // SIBLING of `check_rsqrt_approx`'s clause (4a), found by the sweep and
    // carrying the SAME defect: `acc_shift = (2·base_r_frac + sn_frac) − acc`, so
    // at `accuracy_bits = 0` part (A)'s cap equals its own target, `resid_mag <
    // target` is one-sided, and `r_norm_mag` may be driven to 0 (`sn` is pinned
    // to `[1,4)` by the clause below, but nothing pins `r_norm_mag` from below).
    // No caller declares `0` today (`layernorm` runs 12, `gpt2_loader` 14,
    // `block` 16), so this is a LATENT twin: fixed anyway, because a fix that
    // misses a twin has bitten this repo four times.
    if accuracy_bits < MIN_RSQRT_ACCURACY_BITS {
        return false;
    }
    // `rem` is rebuilt as a field element, so its magnitude must be canonical
    // ((false, m) and (true, p-m) alias, and m in [p, 2^64) aliases onto m-p).
    if !crate::cast::magnitude_is_canonical::<F>(p.rem_mag) {
        return false;
    }
    // s_norm = sn*2^-sn_frac in [1,4)  =>  sn in [2^sn_frac, 2^(sn_frac+2)).
    if p.sn < (1u64 << sn_frac) || p.sn >= (1u64 << (sn_frac + 2)) {
        return false;
    }
    // (A) residual consistency + accuracy bound (u128 integer).
    let prod = (p.r_norm_mag as u128) * (p.r_norm_mag as u128) * (p.sn as u128);
    let target = 1u128 << (2 * base_r_frac + sn_frac);
    let expected = if p.resid_sign { target.checked_sub(p.resid_mag) } else { target.checked_add(p.resid_mag) };
    if expected != Some(prod) {
        return false;
    }
    let acc_shift = (2 * base_r_frac + sn_frac).saturating_sub(accuracy_bits);
    if acc_shift < 128 && p.resid_mag >= (1u128 << acc_shift) {
        return false;
    }
    // (B) reconstruction: s == sn*2^(2e-sn_frac) + rem, with |rem| < one sn-ulp.
    let recon: F = F::from(p.sn) * pow2::<F>(2 * p.e - sn_frac as i32);
    let rem: F = crate::wide::fixed_point_to_field(p.rem_sign, p.rem_mag, p.rem_frac);
    if s != recon + rem {
        return false;
    }
    // |rem| <= 2^(2e - sn_frac): rem_mag <= 2^(2e - sn_frac + rem_frac).
    let bound_bits = 2 * p.e - sn_frac as i32 + p.rem_frac as i32;
    if bound_bits < 0 {
        return p.rem_mag == 0;
    }
    if bound_bits >= 64 {
        // The bound is then discharged solely by `rem_mag` being a u64, which is
        // only an argument where the field is much larger than 2^64.
        return u64_magnitude_is_a_real_cap::<F>();
    }
    if p.rem_mag > (1u64 << bound_bits) {
        return false;
    }
    true
}
