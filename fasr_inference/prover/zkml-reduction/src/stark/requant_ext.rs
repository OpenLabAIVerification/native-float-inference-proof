use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide;
use ark_ff::{BigInteger, PrimeField};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Below this many elements rayon's fork/join costs more than the work. The
/// per-element bodies below are all index-pure, so the parallel and serial
/// paths produce bit-identical vectors either way: this is purely a cost knob.
pub const PAR_MIN: usize = 1 << 12;

#[derive(Clone, Debug)]
pub struct SoftmaxRequantProofExt {
    /// **The revealed RECOMBINATION** `zᵢ = qᵢ·D_row + remᵢ`, i.e. the scaled
    /// numerator `Nᵢ·2^up` embedded in the field. ONE field element per element.
    ///
    /// The quotient and the remainder are no longer revealed: `D_row` is public,
    /// so round-to-nearest division by it is a BIJECTION between `z` and the pair
    /// `(q, rem)` constrained by `2|rem| ≤ D_row`, and both parties derive that
    /// pair with [`derive_quotients`] / [`round_div_i128`]. Two obligations
    /// become UNREPRESENTABLE rather than checked:
    ///
    /// * `2|rem| ≤ D_row`: round-to-nearest divmod cannot emit a larger
    ///   remainder, so an off-by-one rounding has no encoding;
    /// * the `k·p` `(q,rem)` alias: one field element has one centred
    ///   representative and one divmod. `q_ok`'s uniqueness cap survives as a
    ///   PROVER-SIDE COMPLETENESS assert (`|z| < p/2`, so the honest integer
    ///   recombination does not wrap), not a verifier check.
    ///
    /// What the verifier still checks is the derived quotient's magnitude,
    /// `|q| < 2^(out_frac + Q_INT_BITS)`: the check that refuses the
    /// unconstrained-reveal linear-system forgery.
    pub z: Vec<B>,
}

/// Bits of INTEGER part allowed in a revealed quotient on top of the output's
/// fractional scale: `|q| < 2^(out_frac + Q_INT_BITS)`. The quotient IS the
/// requantized output at `out_frac`, so this caps the output's magnitude at 2^24
///: orders of magnitude above any attention output / softmax probability, while
/// still rejecting the pseudo-random field elements a linear-system forgery
/// produces.
pub const Q_INT_BITS: u32 = 24;
crate::field_bound! {
    /// Hard cap on any revealed magnitude, so every product below stays far from
    /// the modulus (and matches the `d_int < 2^62` contract of the device requant
    /// kernel, `gpu_ntt::softmax_requant_gpu`).
    ///
    /// **`max_admitted_fraction` is 0.51: deliberately, and it is the honest
    /// number.** 62 is the widest bound Goldilocks can enforce at all, and at that
    /// width it admits ~half the field: this cap alone is a coin flip per element,
    /// exactly as [`MAX_OUT_FRAC`]'s doc says. What carries the argument here is
    /// the `2·|q|·D + D < p` UNIQUENESS cap (`q_ok`), which is `D`-proportional and
    /// far tighter; `MAX_MAG_BITS` is the outer sanity net, and the generated
    /// `bound_admits_a_small_enough_fraction` gate now says so in machine-checked
    /// form instead of prose.
    name: max_mag,
    bits: 62,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.51,
    const_bits_ident: MAX_MAG_BITS,
    predicate_ident: max_mag_admits,
    test_mod_ident: max_mag_field_bound,
}

pub const MAX_OUT_FRAC: u32 = MAX_MAG_BITS - Q_INT_BITS - 1; // 37

pub const REQUANT_HEAD_EXTRA_FRAC: u32 = 0;

pub const P_U128: u128 = 18_446_744_069_414_584_321u128;

#[inline]
pub fn q_mag_bits(out_frac: u32) -> u32 {
    debug_assert!(out_frac <= MAX_OUT_FRAC);
    out_frac + Q_INT_BITS
}

/// Is `v` a canonical signed integer of magnitude `< 2^bits`? (`decompose_exact_dyadic`
/// at frac 0 recovers the centered representative and bounds it.)
#[inline]
pub fn is_small_signed_int(v: B, bits: u32) -> bool {
    crate::wide::decompose_exact_dyadic::<B>(v, 0, bits).is_some()
}

/// The **uniqueness cap**: a revealed quotient must satisfy `2·|q|·D + D < p`
/// (equivalently `|q|·D + D/2 < p/2`, i.e. `|q| < (p−D)/(2·D)`) *in addition to*
/// the output-magnitude cap `|q| < 2^bits`.
///
/// Without it the field identity `q·D + rem ≡ N·2^up` has ~`2^(bits+1)·D/p`
/// integer solutions per element: the `k·p` aliases of module-doc check 5: and
/// the prover picks which one becomes the output. With it, any two accepted
/// `(q,rem)` pairs congruent mod `p` differ by `Δ = (q−q')D + (rem−rem')` with
/// `|Δ| ≤ (|q|+|q'|)·D + D < (p−D) + D = p`, forcing `Δ = 0`.
///
/// It is a bound on `|q|·D ≈ |N·2^up|`, the SCALED NUMERATOR: so it does not
/// tighten as `D` grows (honest `q` shrinks in step). Rejects a `v` that is not a
/// canonical small signed integer at all.
#[inline]
pub fn q_ok(v: B, bits: u32, d_int: u128) -> bool {
    match crate::wide::decompose_exact_dyadic::<B>(v, 0, bits) {
        // bits ≤ 61 and d_int < 2^62 ⇒ the product is < 2^124, no u128 overflow.
        Some((_sign, mag)) => 2 * (mag as u128) * d_int + d_int < P_U128,
        None => false,
    }
}

/// The revealed-then-challenged evaluation point: squeezed from the transcript
/// AFTER the quotient/remainder reveal is absorbed, so the reconstruction is a
/// statement about the whole numerator VECTOR (Schwartz–Zippel) and not about one
/// point the prover already knew. Prover and verifier derive it identically.
pub fn post_reveal_point(transcript: &mut Transcript, n_vars: usize) -> Vec<E> {
    (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect()
}

/// The widest denominator ceiling this module will accept: `2^62 − 1`, i.e. the
/// old unconditional [`MAX_MAG_BITS`] cap.
///
/// **A caller that passes this is saying "I have no tighter bound", and that is
/// a near-vacuous statement**: it admits about half the field, so it constrains
/// `D` only enough to keep the `u128` products below finite. Every softmax
/// caller *does* have a tighter bound: `D = Σ_c exp_c` over `cols` columns with
/// `exp_c ≤ 2^out_frac_bits`, so `D ≤ cols·2^out_frac_bits`
/// ([`crate::stark::wide_exp_ext::denominator_ceiling`]): which at the reference
/// attention shape is `2^12·2^20 = 2^32`, thirty bits tighter than this.
///
/// Grep for it to find the sites that still have not named their bound.
pub const D_MAX_LOOSE: u128 = (1u128 << MAX_MAG_BITS) - 1;

pub fn denominators_ok(d_int: &[u128], d_field: &[B], max_d: u128) -> bool {
    max_d > 0
        && max_d < (1u128 << MAX_MAG_BITS)
        && d_int.len() == d_field.len()
        && d_int
            .iter()
            .zip(d_field)
            .all(|(&d, &f)| d > 0 && d <= max_d && f == B::from(d as u64))
}

/// Absorb the reveal **and every public input of the reconstruction it
/// authorises**. The post-reveal point [`post_reveal_point`] is squeezed right
/// after this, and it should be a function of everything the reconstruction
/// `N = (q·D + rem)·2^-out_frac` depends on: not just `(q, rem)`. `d_int` is
/// absorbed in its INTEGER form (`< 2^62`, so the embedding is injective and
/// equals the checked `d_field`); `out_frac` and `n_vars` fix the scale and the
/// arity.
pub fn absorb(
    transcript: &mut Transcript,
    p: &SoftmaxRequantProofExt,
    d_int: &[u128],
    out_frac: u32,
    n_vars: usize,
) {
    let params: Vec<B> = d_int
        .iter()
        .map(|&d| B::from(d as u64))
        .chain([B::from(u64::from(out_frac)), B::from(n_vars as u64)])
        .collect();
    transcript.absorb_field_elements(&params);

    let n = p.z.len();
    let mut bytes = vec![0u8; n * FE_BYTES];
    let body = |(out, e): (&mut [u8], &B)| encode_fe(e, out);
    if n >= PAR_MIN {
        bytes.par_chunks_mut(FE_BYTES).zip(p.z.par_iter()).for_each(body);
    } else {
        bytes.chunks_mut(FE_BYTES).zip(p.z.iter()).for_each(body);
    }
    transcript.absorb_bytes(&bytes);
}

/// Width of one base-field element in the transcript's canonical encoding.
pub const FE_BYTES: usize = 8 * <<B as PrimeField>::BigInt as BigInteger>::NUM_LIMBS;

/// The exact byte image `Transcript::absorb_field_element` produces for `e`
/// (canonical little-endian limbs), written into a pre-sized slice instead of a
/// freshly heap-allocated `Vec`.
#[inline]
pub fn encode_fe(e: &B, out: &mut [u8]) {
    debug_assert_eq!(out.len(), FE_BYTES);
    for (limb, dst) in e.into_bigint().as_ref().iter().zip(out.chunks_exact_mut(8)) {
        dst.copy_from_slice(&limb.to_le_bytes());
    }
}

/// Verifier: range-check every remainder `< D`, bind the revealed quotient to the
/// `attn` claim, and return the reduced numerator claim `N(point)=q(point)·D+rem(point)`.
pub fn verify_softmax_requant_ext(
    d_int: u128,
    d_field: B,
    max_d: u128,
    out_frac: u32,
    n_vars: usize,
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SoftmaxRequantProofExt,
) -> Option<EvalClaim<E>> {
    let n = 1usize << n_vars;
    if proof.z.len() != n {
        return None;
    }
    // (1) The denominator must be a positive integer inside the caller's derived
    // ceiling, whose field form is that same integer (the two are independent
    // inputs: see the module doc). `out_frac` is public but prover-supplied:
    // bound it, or the quotient cap in (3) saturates and stops constraining `q`
    // (module doc check 6).
    if !denominators_ok(&[d_int], &[d_field], max_d) || out_frac > MAX_OUT_FRAC {
        return None;
    }
    // (2)+(5) are UNREPRESENTABLE: the verifier DERIVES `(q, rem)` from `z` by
    // round-to-nearest division, so `2|rem| ≤ D` holds by construction and `z`
    // and `z + k·p` are one field element with one decomposition.
    // (3) The derived quotient must still be a small signed integer: with an
    // unconstrained reveal, a linear system solves for any target claim.
    let q_bits = q_mag_bits(out_frac);
    let q = derive_quotients(&proof.z, q_bits, &[d_int], n.max(1))?;
    let _ = d_field; // the reconstruction is `z` itself; `d_field` is still tied to `d_int` above
    absorb(transcript, proof, &[d_int], out_frac, n_vars);
    // (4) Post-reveal challenge point.
    let rho = post_reveal_point(transcript, n_vars);

    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    let q_at = eval_base_at_ext(&q, &attn_claim.point);
    if q_at * inv_f != attn_claim.value {
        return None; // the requantized output must be q·2^-f
    }
    // N = z·2^-out_frac, and the MLE is linear, so this is ONE scalar multiply
    // where the old form materialised the whole reconstruction vector first.
    let value = eval_base_at_ext(&proof.z, &rho) * inv_f;
    Some(EvalClaim { point: rho, value })
}

pub use crate::goldilocks::lift;

/// Round `n/d` (d>0) to the nearest integer, **ties toward zero** (`2r == ±d`
/// keeps the truncated quotient), without the ≤52-bit precision loss
/// `f64::round` suffers once `|n|` exceeds 2^52 (true of real-dim attention
/// numerators).
///
/// **This is protocol, not a helper.** The deployed forward, the requant prover
/// and now the VERIFIER (via [`derive_quotients`]) must all produce the same
/// quotient bit-for-bit; the device kernel (`cuda/resident_attn_ops.cu`,
/// `round_div_i128_dev`) is the same integer arithmetic. The tie direction is a
/// free choice: the old `2|rem| ≤ D` check accepted either: but under the
/// recombination reveal it is the verifier's *definition* of the decomposition,
/// so it must be the SAME choice everywhere. It lived in the prover half until
/// the reveal moved the division to the verifier.
pub fn round_div_i128(n: i128, d: i128) -> i128 {
    debug_assert!(d > 0, "denominator must be positive");
    let q = n / d; // truncates toward zero
    let r = n - q * d; // sign(r) == sign(n), |r| < d
    let two_r = 2 * r; // |2r| < 2d; callers keep d < 2^62 so this cannot overflow
    if two_r > d {
        q + 1
    } else if two_r < -d {
        q - 1
    } else {
        q
    }
}

/// The centred integer representative of a field element: the unique `x` with
/// `|x| ≤ (p−1)/2` and `x ≡ v (mod p)`. TOTAL over Goldilocks: the decode's own
/// cap is `(p−1)/2 = 2^63 − 2^31 < 2^63`: but the `Option` is kept rather than
/// unwrapped, so a field swap fails closed instead of panicking a verifier.
#[inline]
pub fn centred_i128(v: B) -> Option<i128> {
    crate::wide::decompose_exact_dyadic::<B>(v, 0, 63)
        .map(|(sign, mag)| if sign { -(mag as i128) } else { mag as i128 })
}

/// Inverse of [`centred_i128`] on `|x| < 2^64`: the field element a centred
/// integer denotes. (`x as u64` truncates above that, so a caller that can
/// reach it must bound `x` first: see the requant prover's uniqueness assert.)
#[inline]
pub fn embed_i128(x: i128) -> B {
    if x >= 0 {
        B::from(x as u64)
    } else {
        -B::from((-x) as u64)
    }
}

/// CONTROL SWITCH (`#[cfg(test)]` of this crate only; never in a
/// proof or verifier build): the derived-quotient magnitude cap of
/// [`derive_quotients`]. Default ON; only a control test turns it off, per
/// thread, and the guard restores it on exit.
#[cfg(test)]
pub mod test_switch {
    use std::cell::Cell;
    thread_local! { static CAP_OFF: Cell<bool> = const { Cell::new(false) }; }
    pub fn quotient_cap_off() -> bool {
        CAP_OFF.with(|c| c.get())
    }
    pub fn with_cap_off<R>(f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                CAP_OFF.with(|c| c.set(false));
            }
        }
        CAP_OFF.with(|c| c.set(true));
        let _r = Reset;
        f()
    }
}

pub fn derive_quotients(z: &[B], q_bits: u32, d_int: &[u128], cols: usize) -> Option<Vec<B>> {
    debug_assert!(q_bits < 64);
    let cap = 1i128 << q_bits;
    #[cfg(test)]
    let cap = if test_switch::quotient_cap_off() { i128::MAX } else { cap };
    let cell = |i: usize| -> Option<B> {
        let zi = centred_i128(z[i])?;
        let q = round_div_i128(zi, d_int[i / cols] as i128);
        (q.abs() < cap).then(|| embed_i128(q))
    };
    if z.len() >= PAR_MIN {
        (0..z.len()).into_par_iter().map(cell).collect()
    } else {
        (0..z.len()).map(cell).collect()
    }
}

pub fn q_caps_ok(q: &[B], q_bits: u32, d_int: &[u128], cols: usize) -> (bool, bool) {
    let cell = |i: usize| -> (bool, bool) {
        match crate::wide::decompose_exact_dyadic::<B>(q[i], 0, q_bits) {
            // bits ≤ 61 and d_int < 2^62 ⇒ the product is < 2^124, no u128 overflow.
            Some((_sign, mag)) => {
                let d = d_int[i / cols];
                (true, 2 * (mag as u128) * d + d < P_U128)
            }
            None => (false, false),
        }
    };
    let join = |a: (bool, bool), b: (bool, bool)| (a.0 && b.0, a.1 && b.1);
    if q.len() >= PAR_MIN {
        (0..q.len()).into_par_iter().map(cell).reduce(|| (true, true), join)
    } else {
        (0..q.len()).map(cell).fold((true, true), join)
    }
}

/// Verifier for `prove_softmax_requant_matrix_ext`.
#[allow(clippy::too_many_arguments)]
pub fn verify_softmax_requant_matrix_ext(
    d_int: &[u128],
    d_field: &[B],
    max_d: u128,
    out_frac: u32,
    n_row_vars: usize,
    n_col_vars: usize,
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SoftmaxRequantProofExt,
) -> Option<EvalClaim<E>> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if proof.z.len() != rows * cols {
        return None;
    }
    if d_int.len() != rows || d_field.len() != rows {
        return None;
    }
    // (1) Denominators: positive, inside the caller's derived ceiling, field form
    // == integer form; and `out_frac` (prover-supplied public) bounded so (3)'s
    // cap cannot saturate.
    if !denominators_ok(d_int, d_field, max_d) || out_frac > MAX_OUT_FRAC {
        return None;
    }
    // (2) the remainder range and (5) the per-row `k·p` uniqueness cap are both
    // UNREPRESENTABLE under the recombination reveal: see [`derive_quotients`].
    // (3) The DERIVED quotients must be small signed integers.
    let q_bits = q_mag_bits(out_frac);
    let q = derive_quotients(&proof.z, q_bits, d_int, cols)?;
    let _ = d_field; // tied to `d_int` by (1); the reconstruction is `z` itself
    absorb(transcript, proof, d_int, out_frac, n_row_vars + n_col_vars);
    // (4) Post-reveal challenge point for the emitted numerator claim.
    let rho = post_reveal_point(transcript, n_row_vars + n_col_vars);

    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    let q_at = eval_base_at_ext(&q, &attn_claim.point);
    if q_at * inv_f != attn_claim.value {
        return None;
    }
    // N = z·2^-out_frac; the MLE is linear, so one scalar multiply replaces the
    // whole `reconstruct_numerator` vector.
    let value = eval_base_at_ext(&proof.z, &rho) * inv_f;
    Some(EvalClaim { point: rho, value })
}
