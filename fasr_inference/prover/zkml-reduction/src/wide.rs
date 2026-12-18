//! Fixed-point representation and bit-decomposition for wide-precision
//! values (e.g. exact field-accumulated matmul outputs, or layernorm's
//! variance) that are too wide an alphabet for the FP8 table-lookup trick
//! from M2. A value is `sign * magnitude * 2^-frac_bits` for an integer
//! magnitude `< 2^total_bits`.
//!
//! Per this prototype's established "sound but not hiding" model (the PCS
//! is non-hiding; `lookup.rs`'s `perm` is revealed outright), bit/digit
//! decomposition here is a *reveal-and-recompute* primitive, not a
//! zero-knowledge circuit: the prover reveals the bits/digits, and the
//! verifier directly checks (a) each is a valid bit/digit and (b) they
//! reconstruct the already-known scalar. No new sumcheck machinery is
//! needed for this, because -- unlike `lookup.rs`'s `values`/`outputs`,
//! which stay hidden behind a commitment -- the scalar being decomposed
//! here (e.g. a softmax denominator, a layernorm variance) is already a
//! revealed, previously-bound value by the time we get here.

use ark_ff::{Field, PrimeField};
use std::any::TypeId;

/// Signed powers of two, cached per field type. The naive form
/// (`two.inverse().unwrap().pow(...)`) costs a field INVERSION per call
/// and shows up per-element in every requantize/cast/attention witness
/// and verify path -- this table makes it a lookup. The cache is a
/// lock-free registry, not a mutex-guarded map: this runs once per
/// ELEMENT under rayon, and a shared lock on the read path serializes
/// every worker on one cache line.
pub fn pow2<F: PrimeField>(e: i32) -> F {
    const HALF: i32 = 1024;
    assert!(e.abs() < HALF, "pow2 exponent {e} outside cached range");
    static TABLES: crate::registry::Registry = crate::registry::Registry::new();
    let entry: &'static Vec<F> = TABLES.get_or_build((TypeId::of::<F>(), TypeId::of::<F>()), || {
        let mut table = vec![F::one(); (2 * HALF) as usize];
        let two = F::from(2u64);
        let inv2 = two.inverse().expect("2 invertible in a prime field");
        for k in 1..HALF {
            table[(HALF + k) as usize] = table[(HALF + k - 1) as usize] * two;
            table[(HALF - k) as usize] = table[(HALF - k + 1) as usize] * inv2;
        }
        table
    });
    entry[(HALF + e) as usize]
}

/// Decomposes `magnitude` (must be `< 2^total_bits`) into `total_bits /
/// digit_bits` little-endian digits, each `< 2^digit_bits`.
pub fn decompose_digits(magnitude: u64, total_bits: usize, digit_bits: usize) -> Vec<u64> {
    assert_eq!(total_bits % digit_bits, 0, "total_bits must be a multiple of digit_bits");
    assert!(total_bits >= 64 || magnitude < (1u64 << total_bits), "magnitude out of range");
    let num_digits = total_bits / digit_bits;
    let mask = (1u64 << digit_bits) - 1;
    (0..num_digits).map(|d| (magnitude >> (d * digit_bits)) & mask).collect()
}

pub fn recompose_digits(digits: &[u64], digit_bits: usize) -> u64 {
    digits.iter().enumerate().fold(0u64, |acc, (d, v)| acc + (v << (d * digit_bits)))
}

/// Converts a signed fixed-point value to its exact field embedding:
/// `sign * magnitude * 2^-frac_bits`.
pub fn fixed_point_to_field<F: PrimeField>(sign: bool, magnitude: u64, frac_bits: u32) -> F {
    let value = F::from(magnitude) * pow2::<F>(-(frac_bits as i32));
    if sign { -value } else { value }
}

/// Whether `x`'s canonical bigint representative lies in the centered
/// "non-negative" half. SAFE ONLY for values already known to be plain
/// small integers (e.g. after clearing any fractional/inverse scaling) --
/// NOT safe for arbitrary fractional field elements. A genuinely small
/// positive fraction like 12345/65536, once reduced mod p via a field
/// inverse, becomes an arbitrary-looking large bigint with no relation to
/// its true sign: dividing scrambles bigint ordering completely. This is
/// exactly why naive field `.sqrt()`-based rsqrt (picking between {r,-r}
/// via this check) is unsound for fractional values -- see
/// `reduce::prove_rsqrt_approx` for the correct approach.
pub fn is_centered_nonnegative<F: PrimeField>(x: F) -> bool {
    x.into_bigint() <= F::MODULUS_MINUS_ONE_DIV_TWO
}

pub fn decompose_exact_dyadic<F: PrimeField>(x: F, frac_bits: u32, max_magnitude_bits: u32) -> Option<(bool, u64)> {
    decompose_exact_dyadic_at(x, pow2::<F>(frac_bits as i32), max_magnitude_bits)
}

pub fn decompose_exact_dyadic_at<F: PrimeField>(x: F, pow2_frac: F, max_magnitude_bits: u32) -> Option<(bool, u64)> {
    let scaled = x * pow2_frac;
    let (sign, abs_bigint) =
        if is_centered_nonnegative(scaled) { (false, scaled.into_bigint()) } else { (true, (-scaled).into_bigint()) };
    let limbs = abs_bigint.as_ref();
    // Must fit in a u64 and within the caller's declared bound.
    if limbs[1..].iter().any(|&limb| limb != 0) {
        return None;
    }
    let magnitude = limbs[0];
    if max_magnitude_bits < 64 && magnitude >= (1u64 << max_magnitude_bits) {
        return None;
    }
    Some((sign, magnitude))
}

pub fn max_emittable_magnitude<F: PrimeField>() -> u64 {
    let half = F::MODULUS_MINUS_ONE_DIV_TWO;
    let limbs = half.as_ref();
    if limbs[1..].iter().any(|&limb| limb != 0) { u64::MAX } else { limbs[0] }
}

/// Whether `max_magnitude_bits` can REJECT anything [`decompose_exact_dyadic`]
/// could emit over `F`: i.e. whether the bound is a bound at all.
///
/// A verifier that passes a bound this returns `false` for has written a TOTAL
/// predicate: the decode succeeds for every field element, so the "range check"
/// ranges over nothing. Every verifier-reachable magnitude bound in this repo is
/// required to be effective, and to FAIL CLOSED when it is not: see
/// [`crate::reduce::check_rsqrt_approx`] clause (2a).
pub fn magnitude_bound_is_effective<F: PrimeField>(max_magnitude_bits: u32) -> bool {
    max_magnitude_bits < 64 && max_emittable_magnitude::<F>() >= (1u64 << max_magnitude_bits)
}

pub const CONST_EFFECTIVE_MAGNITUDE_BOUND: u32 = 62;

/// The widest magnitude for which `m as f64` is EXACT (f64 has a 53-bit
/// significand). A spec that decodes to a magnitude and then does
/// `magnitude as f64` states a domain no wider than this whether it says so or
/// not: past 53 bits the conversion rounds and the "independent decode" stops
/// being independent of the rounding.
pub const MAX_EXACT_F64_MAGNITUDE_BITS: u32 = 53;

/// The LOOSEST bound that is still effective over `F` (62 over Goldilocks, 63
/// over BN254).
///
/// Use it where the analytic bound is genuinely wider than what the field can
/// enforce, so that the call site says "this is the tightest net the field
/// gives me" instead of quietly writing a constant that stopped biting.
pub fn effective_magnitude_bound_ceiling<F: PrimeField>() -> u32 {
    let max_emit = max_emittable_magnitude::<F>();
    debug_assert!(max_emit > 0);
    63 - max_emit.leading_zeros()
}
