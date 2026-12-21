use crate::dyadic::Dyadic;
use crate::pcs::{MatrixCommitment, PcsParams};
use crate::reduce::BindingBatch;
use crate::transcript::Transcript;
use crate::wide;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;

pub use zkml_reduction::cast::{
    verify_chained, verify_chained_blocked_ext, verify_chained_ext, verify_chained_multi_ext,
    verify_fused_master_cast_ext, verify_rescale_chained_at_scale,
    verify_rescale_chained_ext_at_scale, CastError, CastProof, RescaleProof,
};

pub use zkml_reduction::cast::{
    committed_cast_site, committed_cast_version, verify_committed_cast, CommittedCastProof,
    COMMITTED_CAST_FRAC_MAX, COMMITTED_CAST_FRAC_MIN, COMMITTED_CAST_MIN_VARS,
};
// The two `verify_rescale_chained*` that read the pow2 scale OFF THE PROOF stay
// `pub(crate)`: RT7 finding 2's demotion, preserved across the crate boundary
// (see the note at the destination). They are reachable only from the gates.
#[cfg(test)]
pub(crate) use zkml_reduction::cast::verify_rescale_chained;

/// Integer dyadic decompose of one wide value at `frac_bits` (the integer part
/// of the cast: NOT the float island). Shared by the CPU and GPU cast paths so
/// the panic diagnostic is identical either way.
#[inline]
fn decompose_for_cast<F: PrimeField>(v: F, frac_bits: u32) -> (bool, u64) {
    decompose_for_cast_at(v, wide::pow2::<F>(frac_bits as i32), frac_bits)
}

#[inline]
fn decompose_for_cast_at<F: PrimeField>(v: F, pow2_frac: F, frac_bits: u32) -> (bool, u64) {
    match wide::decompose_exact_dyadic_at(v, pow2_frac, 64) {
        Some(x) => x,
        None => {
            use ark_ff::BigInteger;
            let scaled = v * F::from(2u64).pow([frac_bits as u64]);
            let bi = scaled.into_bigint();
            let bits = bi.num_bits();
            let neg = !(bi <= F::MODULUS_MINUS_ONE_DIV_TWO);
            panic!("cast_values decompose failed: frac_bits={frac_bits} scaled_bits={bits} centered_neg={neg} (>64 bits => magnitude overflow; ~253 bits => not an exact dyadic at this frac)");
        }
    }
}

/// Map a `Dyadic` format `T` to the device cast kernel's format tag
/// ([`crate::gpu_ntt::cast_quantize_gpu`]). `None` for the non-packed formats
/// (FP32 / Fixed12): those have no `from_bits` and keep the CPU quantizer.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn cast_format_tag<T: Dyadic>() -> Option<i32> {
    use std::any::TypeId;
    let t = TypeId::of::<T>();
    if t == TypeId::of::<crate::fp8::Fp8>() {
        Some(crate::gpu_ntt::CAST_FP8)
    } else if t == TypeId::of::<crate::bf16::Bf16>() {
        Some(crate::gpu_ntt::CAST_BF16)
    } else if t == TypeId::of::<crate::fp16::Fp16>() {
        Some(crate::gpu_ntt::CAST_FP16)
    } else {
        None
    }
}

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn gpu_quantize_to_dyadic<T: Dyadic>(signs: &[u8], mags: &[u64], exps: &[i32]) -> Option<Vec<T>> {
    let fmt = cast_format_tag::<T>()?;

    let bits = crate::gpu_ntt::cast_quantize_gpu(signs, mags, exps, fmt)?;
    Some(bits.iter().map(|&b| T::from_bits(b)).collect())
}

#[track_caller]
pub fn cast_values<F: PrimeField, T: Dyadic>(wide_values: &[F], frac_bits: u32) -> Vec<T> {
    use rayon::prelude::*;
    let exp2 = -(frac_bits as i32);
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if crate::sumcheck_ext::resident_enabled() && cast_format_tag::<T>().is_some() {
            let n = wide_values.len();
            let mut signs = vec![0u8; n];
            let mut mags = vec![0u64; n];
            let p2 = wide::pow2::<F>(frac_bits as i32);
            for (i, v) in wide_values.iter().enumerate() {
                let (s, m) = decompose_for_cast_at(*v, p2, frac_bits);
                signs[i] = s as u8;
                mags[i] = m;
            }
            let exps = vec![exp2; n];
            if let Some(out) = gpu_quantize_to_dyadic::<T>(&signs, &mags, &exps) {
                // `[CAST-CENSUS]` (TRAIN_PORT_PLAN R2). OFF = one relaxed atomic
                // load; ON it only READS `out`. It cannot change the cast.
                crate::cast_census::observe_frac_at(
                    std::panic::Location::caller(),
                    "cast_values",
                    wide_values,
                    frac_bits,
                    frac_bits,
                    &out,
                );
                return out;
            }
        }
    }

    let p2 = wide::pow2::<F>(frac_bits as i32);
    let out: Vec<T> = wide_values
        .par_iter()
        .map(|v| {
            let (sign, mag) = decompose_for_cast_at(*v, p2, frac_bits);
            T::quantize_dyadic(sign, mag, exp2)
        })
        .collect();
    crate::cast_census::observe_frac_at(
        std::panic::Location::caller(),
        "cast_values",
        wide_values,
        frac_bits,
        frac_bits,
        &out,
    );
    out
}

#[track_caller]
pub fn cast_values_checked<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    frac_bits: u32,
) -> Result<Vec<T>, CastError> {
    cast_values_scaled_checked::<F, T>(wide_values, frac_bits, frac_bits)
}

/// One rayon task's share of a forward map.
pub(crate) const FWD_MAP_MIN_LEN: usize = 1 << 12;

#[cfg(test)]
thread_local! {
    pub(crate) static FWD_MAP_PAR_FORCE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `ZKML_FWD_MAP_PAR`, or the thread-local test override.
pub(crate) fn fwd_map_par_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FWD_MAP_PAR_FORCE.with(|c| c.get()) {
        return on;
    }
    zkml_reduction::runtime::flag("ZKML_FWD_MAP_PAR")
}

/// The checked casts' map as an indexed collect. `None` on any bad value: the
/// caller then runs the serial body, which reports the lowest bad index.
fn quantize_par<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    p2: F,
    min_len: usize,
    exp2_at: impl Fn(usize) -> i32 + Sync,
) -> Option<Vec<T>> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    let bad = AtomicBool::new(false);
    let out: Vec<T> = wide_values
        .par_iter()
        .with_min_len(min_len)
        .enumerate()
        .map(|(i, v)| match wide::decompose_exact_dyadic_at(*v, p2, crate::scale::MANTISSA_BITS) {
            Some((sign, mag)) => T::quantize_dyadic(sign, mag, exp2_at(i)),
            None => {
                bad.store(true, Ordering::Relaxed);
                T::quantize(0.0)
            }
        })
        .collect();
    (!bad.load(Ordering::Relaxed)).then_some(out)
}

#[track_caller]
pub fn cast_values_scaled_checked<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    wide_frac: u32,
    target_frac: u32,
) -> Result<Vec<T>, CastError> {
    let exp2 = -(target_frac as i32);
    let p2 = wide::pow2::<F>(wide_frac as i32);
    let par = fwd_map_par_on()
        .then(|| quantize_par(wide_values, p2, FWD_MAP_MIN_LEN, |_| exp2))
        .flatten();
    let out = match par {
        Some(out) => out,
        None => {
            let mut out = Vec::with_capacity(wide_values.len());
            for (i, v) in wide_values.iter().enumerate() {
                match wide::decompose_exact_dyadic_at(*v, p2, crate::scale::MANTISSA_BITS) {
                    Some((sign, mag)) => out.push(T::quantize_dyadic(sign, mag, exp2)),
                    None => return Err(CastError::RoundingViolation { index: i }),
                }
            }
            out
        }
    };

    crate::cast_census::observe_frac_at(
        std::panic::Location::caller(),
        "cast_values_scaled_checked",
        wide_values,
        wide_frac,
        target_frac,
        &out,
    );
    Ok(out)
}

#[track_caller]
pub fn cast_values_blocked_checked<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
) -> Result<Vec<T>, CastError> {
    assert!(block > 0, "block size must be positive");
    assert_eq!(fracs.len(), wide_values.len().div_ceil(block), "block frac arity");
    let p2 = wide::pow2::<F>(wide_frac as i32);
    let par = fwd_map_par_on()
        .then(|| quantize_par(wide_values, p2, FWD_MAP_MIN_LEN, |i| -(fracs[i / block] as i32)))
        .flatten();
    let out = match par {
        Some(out) => out,
        None => {
            let mut out = Vec::with_capacity(wide_values.len());
            for (i, v) in wide_values.iter().enumerate() {
                match wide::decompose_exact_dyadic_at(*v, p2, crate::scale::MANTISSA_BITS) {
                    Some((sign, mag)) => {
                        out.push(T::quantize_dyadic(sign, mag, -(fracs[i / block] as i32)))
                    }
                    None => return Err(CastError::RoundingViolation { index: i }),
                }
            }
            out
        }
    };
    // `[CAST-CENSUS]`, read-only, per-block grid.
    crate::cast_census::observe_frac_blocked_at(
        std::panic::Location::caller(),
        "cast_values_blocked_checked",
        wide_values,
        wide_frac,
        fracs,
        block,
        &out,
    );
    Ok(out)
}

pub use zkml_reduction::cast::{magnitude_in_budget, magnitude_is_canonical, shl_fit};

pub(crate) use crate::reveal_record::{
    absorb_chunk_digests, reveal_chunk_records, reveal_record_len, write_reveal_record,
    REVEAL_CHUNK_MAX, REVEAL_CHUNK_MIN, REVEAL_CHUNK_TARGET_LEAVES, REVEAL_RECORD_MAX,
};

pub use zkml_reduction::cast::{
    absorb_cast_block, absorb_cast_frac, blocked_operand_field, blocked_operand_frac,
    post_reveal_point, CAST_BLOCK_TAG, CAST_FRAC_TAG,
};
pub(crate) use zkml_reduction::cast::{
    absorb_claims_ext, absorb_rescale, fixed_cast_output_bound, rescale_rounding_ok, rounding_ok,
    slice_index_bits,
};

pub(crate) fn absorb_revealed<T: Dyadic>(transcript: &mut Transcript, revealed: &[(bool, u64, T)]) {
    if reveal_gpu_enabled() {
        absorb_revealed_gpu(transcript, revealed);
    } else {
        absorb_revealed_cpu(transcript, revealed);
    }
}

/// The CPU arm of [`absorb_revealed`], now `zkml_reduction::cast::absorb_revealed`
///: the one both parties run by default and the auditor runs always.
pub(crate) use zkml_reduction::cast::absorb_revealed as absorb_revealed_cpu;

fn reveal_gpu_enabled() -> bool {
    zkml_reduction::runtime::flag("ZKML_GPU_REVEAL")
}

fn absorb_revealed_gpu<T: Dyadic>(transcript: &mut Transcript, revealed: &[(bool, u64, T)]) {
    let digests = reveal_chunk_digests(revealed);
    absorb_chunk_digests(
        transcript,
        revealed.len(),
        reveal_record_len::<T>(),
        reveal_chunk_records(revealed.len()),
        &digests,
    );
}

fn reveal_chunk_digests<T: Dyadic>(revealed: &[(bool, u64, T)]) -> Vec<[u8; 32]> {
    let flat = serialize_reveal(revealed);
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_variables))]
    let chunk_records = reveal_chunk_records(revealed.len());
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if reveal_gpu_enabled() {

            if let Some(d) = crate::gpu_ntt::sha256_chunk_digests_pooled(
                &flat,
                revealed.len(),
                reveal_record_len::<T>(),
                chunk_records,
            ) {
                return d;
            }
        }
    }
    chunk_sha256_cpu(&flat, revealed.len(), reveal_record_len::<T>(), reveal_chunk_records(revealed.len()))
}

/// Lane D absorb: like [`absorb_revealed`] but carrying the SOURCE buffer's
/// stable identity `(ptr, fingerprint)` so a STABLE master's reveal can be
/// residency-cached on the device (uploaded ONCE, re-hashed in place every
/// step). Gated by [`crate::sumcheck_ext::resident_enabled`] (`ZKML_GPU_RESIDENT`).
///
/// When resident is OFF this is EXACTLY [`absorb_revealed`]: the default path is
/// byte-identical and unchanged. When ON and the buffer is resident (2nd sighting
/// on), the per-chunk digests come from the device-resident reveal
/// ([`crate::gpu_ntt::reveal_digests_resident_cached`]); the digest FOLD stays
/// host-side, in cast order, bit-identical to [`absorb_revealed_cpu`]. A first
/// sighting or any device failure falls back to [`absorb_revealed`] (pooled/CPU),
/// so the transcript is identical whichever path served this step.
#[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_variables))]
fn absorb_revealed_resident<T: Dyadic>(
    transcript: &mut Transcript,
    revealed: &[(bool, u64, T)],
    ident: (usize, u64),
) {
    // CENSUS: this function IS the body of the `cast.absorb` leaf, and it is a
    // device dispatch (`reveal_digests_resident_cached` ->
    // `cuda/sha256_batched.cu`) that carried no probe at all. Registered under
    // the leaf's own key so the NUMERATOR exists; A-set membership comes from
    // the static `gpu_dispatch::SITES`.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_mut))]
    let mut _dp = crate::gpu_dispatch::Probe::new("cast.absorb");

    if let Some(digests) = crate::resident::spine::reveal::pop_next_digests(revealed.len()) {
        absorb_chunk_digests(
            transcript,
            revealed.len(),
            reveal_record_len::<T>(),
            reveal_chunk_records(revealed.len()),
            &digests,
        );
        return;
    }

    if crate::resident::spine::reveal::recording_active() {
        crate::resident::spine::reveal::record_reveal(serialize_reveal(revealed), revealed.len());
    }
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if crate::sumcheck_ext::resident_enabled() {
            let rec = reveal_record_len::<T>();
            let key = (ident.0, revealed.len() * rec, ident.1);
            let chunk_records = reveal_chunk_records(revealed.len());
            if let Some(digests) = _dp.attempt(crate::gpu_ntt::reveal_digests_resident_cached(
                revealed.len(),
                rec,
                chunk_records,
                key,
                || serialize_reveal(revealed),
            )) {
                absorb_chunk_digests(transcript, revealed.len(), rec, chunk_records, &digests);
                return;
            }
        }
    }
    absorb_revealed(transcript, revealed);
}

/// Fold a cast's `(frac_bits, target-format)` into the source-buffer fingerprint
/// so the residency key distinguishes casts of the SAME wide buffer that differ
/// only by rounding scale or target type (they produce different reveal bytes, so
/// they must NOT share a resident copy). The target format is disambiguated by
/// `type_name::<T>()` (a compile-time constant, hashed with FNV-1a).
fn reveal_ident_salt<T: Dyadic>(frac_bits: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (frac_bits as u64).rotate_left(53);
    for b in std::any::type_name::<T>().bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Flatten the reveal into the device-upload layout: `n * reveal_record_len::<T>()`
/// bytes, record `i` at `[i*LEN .. (i+1)*LEN]`, each written by the shared
/// `write_reveal_record`. On the residency follow-up (reveal produced on the
/// device) this buffer is the kernel's device-resident input directly.
///
/// The stride is PER FORMAT since the cast-record compaction (9 B for FP8, 10
/// for BF16/FP16): it was already a runtime parameter of every consumer
/// (`chunk_sha256_cpu`, `zkml_sha256_chunks*`), so nothing but the value moved.
pub(crate) fn serialize_reveal<T: Dyadic>(revealed: &[(bool, u64, T)]) -> Vec<u8> {
    use rayon::prelude::*;
    let rec = reveal_record_len::<T>();
    let mut flat = vec![0u8; revealed.len() * rec];
    flat.par_chunks_mut(rec).zip(revealed.par_iter()).for_each(|(slot, (sign, mag, target))| {
        let mut buf = [0u8; REVEAL_RECORD_MAX];
        let n = write_reveal_record(&mut buf, *sign, *mag, *target);
        debug_assert_eq!(n, slot.len());
        slot.copy_from_slice(&buf[..n]);
    });
    flat
}

pub(crate) fn harvest_chained_reveal<T: Dyadic>(wide_values: &[Goldilocks], out: &[T], frac_bits: u32) -> (Vec<u8>, usize) {
    use rayon::prelude::*;
    assert_eq!(wide_values.len(), out.len(), "harvest reveal: wide/out length mismatch");
    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical: same constant.
    let p2 = wide::pow2::<Goldilocks>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = wide_values
        .par_iter()
        .zip(out.par_iter())
        .map(|(v, q)| {
            let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                .expect("wide value not an exact dyadic at the declared frac_bits");
            (sign, mag, *q)
        })
        .collect();
    (serialize_reveal(&revealed), revealed.len())
}

pub(crate) fn chunk_sha256_cpu(flat: &[u8], n_records: usize, record_len: usize, chunk_records: usize) -> Vec<[u8; 32]> {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    debug_assert_eq!(flat.len(), n_records * record_len);
    let chunk_bytes = chunk_records * record_len;
    if flat.is_empty() {
        return Vec::new();
    }
    flat.par_chunks(chunk_bytes)
        .map(|c| {
            let mut h = Sha256::new();
            h.update(c);
            h.finalize().into()
        })
        .collect()
}

/// Returns the target embeddings (the caller commits to them beforehand).
/// Both beta-bindings are deferred into `binds`; the caller finalizes.
#[allow(clippy::too_many_arguments)]
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>, T: Dyadic>(
    wide_values: &[F],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    wide_commitment: &MatrixCommitment<G>,
    wide_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<F, G>,
) -> (Vec<F>, CastProof<F, T>) {
    assert_eq!(wide_values.len(), 1usize << n_vars);
    assert_eq!(out.len(), wide_values.len());

    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical: same constant.
    let p2 = wide::pow2::<F>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = wide_values
        .iter()
        .zip(out.iter())
        .map(|(v, q)| {
            let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                .expect("wide value not an exact dyadic at the declared frac_bits");
            debug_assert!(
                rounding_ok(sign, mag, frac_bits, *q),
                "witness cast is not a correct rounding: sign={sign} mag={mag} frac_bits={frac_bits}"
            );
            (sign, mag, *q)
        })
        .collect();

    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &revealed);

    binds.push(transcript, wide_commitment, wide_params, wide_values);
    let out_evals: Vec<F> = out.iter().map(|q| q.to_field::<F>()).collect();
    binds.push(transcript, out_commitment, out_params, &out_evals);

    (out_evals, CastProof { revealed, _marker: std::marker::PhantomData })
}

#[allow(clippy::too_many_arguments)]
pub fn verify<G: CurveGroup, T: Dyadic>(
    wide_commitment: &MatrixCommitment<G>,
    wide_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<G::ScalarField, G>,
    proof: &CastProof<G::ScalarField, T>,
) -> Result<(), CastError> {
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }

    for (i, (sign, mag, target)) in proof.revealed.iter().enumerate() {
        // The magnitude must be the CENTERED representative AND inside the 62-bit
        // mantissa budget: `(false, p−m)` and `(true, m)` reconstruct the same
        // field element but read as wildly different integers in `rounding_ok`,
        // and a magnitude in `(2^62, (p−1)/2]` is the alias window a
        // coarser-than-honest declared frac lands in. See `magnitude_in_budget`.
        // The two clauses are reported SEPARATELY. They fail for different reasons
        // and a gate must be able to tell them apart: the alias magnitudes that
        // exercise the canonical clause are about 2^64, so they trip the budget
        // clause too, and while both returned `RoundingViolation` the canonical
        // guard could be deleted with no test noticing.
        if !magnitude_is_canonical::<G::ScalarField>(*mag) {
            return Err(CastError::NonCanonicalMagnitude { index: i });
        }
        if !magnitude_in_budget::<G::ScalarField>(*mag) {
            return Err(CastError::RoundingViolation { index: i });
        }
        // The TARGET must be a canonical encoding of its own alphabet. A
        // non-canonical `Bf16 { exp: E, mantissa: m >= 128 }` denotes a point on
        // a grid twice as fine as BF16's in that binade, so `rounding_ok` would
        // admit an output strictly CLOSER to the wide input than the format can
        // represent: a different computation from the one attested. `to_field`
        // was hardened to stop this becoming an outright output forgery (see
        // `Dyadic::is_canonical`); this closes the residual off-grid choice.
        if !target.is_canonical() {
            return Err(CastError::RoundingViolation { index: i });
        }
        if !rounding_ok(*sign, *mag, frac_bits, *target) {
            return Err(CastError::RoundingViolation { index: i });
        }
    }

    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &proof.revealed);

    let expected_wide: Vec<G::ScalarField> = proof
        .revealed
        .iter()
        .map(|(sign, mag, _)| wide::fixed_point_to_field::<G::ScalarField>(*sign, *mag, frac_bits))
        .collect();
    binds.push_expected(transcript, wide_commitment, wide_params, &expected_wide);

    let expected_out: Vec<G::ScalarField> =
        proof.revealed.iter().map(|(_, _, target)| target.to_field::<G::ScalarField>()).collect();
    binds.push_expected(transcript, out_commitment, out_params, &expected_out);

    Ok(())
}

/// Chained wide->target cast. Consumes the out-claim, returns the in-claim.
pub fn prove_chained<F: PrimeField, T: Dyadic>(
    wide_values: &[F],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claim: &crate::matmul::EvalClaim<F>,
    transcript: &mut Transcript,
) -> (crate::matmul::EvalClaim<F>, CastProof<F, T>) {
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    assert_eq!(wide_values.len(), 1usize << n_vars);
    assert_eq!(out.len(), wide_values.len());
    assert_eq!(out_claim.point.len(), n_vars, "out claim arity mismatch");

    // Parallelize the per-element dyadic decompose over the wide values (16.7M
    // elements for the 1B weight/master fp8 casts: a serial prove hot path). Only
    // `wide_values` (base field, Sync) is parallelized; the cheap (sign,mag,target)
    // assembly stays serial so no `T: Sync` bound is needed.
    use rayon::prelude::*;
    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical: same constant.
    let p2 = wide::pow2::<F>(frac_bits as i32);
    let sm: Vec<(bool, u64)> = wide_values
        .par_iter()
        .map(|v| {
            wide::decompose_exact_dyadic_at(*v, p2, 64).expect("wide value not an exact dyadic at the declared frac_bits")
        })
        .collect();
    let revealed: Vec<(bool, u64, T)> = sm
        .iter()
        .zip(out.iter())
        .map(|(&(sign, mag), q)| {
            debug_assert!(rounding_ok(sign, mag, frac_bits, *q), "witness cast is not a correct rounding");
            (sign, mag, *q)
        })
        .collect();
    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &revealed);

    let out_field: Vec<F> = out.iter().map(|q| q.to_field::<F>()).collect();
    debug_assert_eq!(
        DenseMultilinearExtension::from_evaluations_slice(n_vars, &out_field).evaluate(&out_claim.point),
        out_claim.value,
        "out claim must match the revealed target MLE"
    );
    let in_value = DenseMultilinearExtension::from_evaluations_slice(n_vars, wide_values).evaluate(&out_claim.point);

    (
        crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value },
        CastProof { revealed, _marker: std::marker::PhantomData },
    )
}

// ---------------------------------------------------------------------------
// Dyadic -> Dyadic rescale cast: prove `out = round(in * 2^scale_log2)`.
//
// This is the matmul-OPERAND cast (BF16 activation -> per-tensor pow2-scaled
// FP8). Unlike the wide->target cast above, the input is itself a floating
// `Dyadic` (per-entry exponent), so there is no single input frac_bits; each
// value carries its own exact dyadic. The pow2 scale lives entirely in the
// rounding check -- the input is bound to the UNSCALED activation commitment,
// and the caller divides 2^scale_log2 back out of the matmul result
// homomorphically. scale_log2 is public (revealed in the proof).
// ---------------------------------------------------------------------------

pub fn rescale_scale_for<Tin: Dyadic>(inp: &[Tin], target: f64) -> i32 {
    let max_abs = inp
        .iter()
        .map(|v| {
            let (_, m, k) = v.dyadic();
            (m as f64) * 2f64.powi(k)
        })
        .fold(0.0f64, f64::max);
    // The pow2 scale is an O(seq) host scalar (log2): sanctioned host math per
    // arch; only the per-element quantize below is the float island.
    if max_abs == 0.0 { 0 } else { (target / max_abs).log2().floor() as i32 }
}

#[track_caller]
pub fn rescale_values<Tin: Dyadic, Tout: Dyadic>(inp: &[Tin], target: f64) -> (i32, Vec<Tout>) {
    let scale_log2 = rescale_scale_for(inp, target);
    (scale_log2, rescale_at_loc(std::panic::Location::caller(), inp, scale_log2))
}

/// [`rescale_values`] at a scale the CALLER supplies, instead of one reduced out
/// of `inp`.
///
/// `rescale_scale_for` is a max over the WHOLE input tensor, which makes the
/// exponent a property of the window the tensor happens to span. A decode step
/// that continues a prefill spans one row and must reuse the exponent the
/// prefill established over its `S` rows, or it quantizes the same activation
/// differently: see `stark::model::decode_ext`. Passing the scale in is the only
/// difference; the per-element quantize below is shared verbatim, so
/// `rescale_values(v, t)` is `rescale_values_at(v, rescale_scale_for(v, t))`
/// bit-for-bit.
#[track_caller]
pub fn rescale_values_at<Tin: Dyadic, Tout: Dyadic>(inp: &[Tin], scale_log2: i32) -> Vec<Tout> {
    rescale_at_loc(std::panic::Location::caller(), inp, scale_log2)
}

fn rescale_at_loc<Tin: Dyadic, Tout: Dyadic>(
    loc: &'static std::panic::Location<'static>,
    inp: &[Tin],
    scale_log2: i32,
) -> Vec<Tout> {
    // GPU drop-in (arch §2): route the per-element quantize (each at its own
    // exponent `k + scale_log2`) through the device kernel under the flag,
    // returning a host Vec. Bit-identical to the CPU map by the same composition
    // as `cast_values`. Falls back for any error / non-packed `Tout`.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if crate::sumcheck_ext::resident_enabled() && cast_format_tag::<Tout>().is_some() {
            let n = inp.len();
            let mut signs = vec![0u8; n];
            let mut mags = vec![0u64; n];
            let mut exps = vec![0i32; n];
            for (i, v) in inp.iter().enumerate() {
                let (sign, m, k) = v.dyadic();
                signs[i] = sign as u8;
                mags[i] = m as u64;
                exps[i] = k + scale_log2;
            }
            if let Some(out) = gpu_quantize_to_dyadic::<Tout>(&signs, &mags, &exps) {
                crate::cast_census::observe_rescale_at(
                    loc,
                    "rescale_values",
                    inp,
                    scale_log2,
                    &out,
                );
                return out;
            }
        }
    }
    let out: Vec<Tout> = inp
        .iter()
        .map(|v| {
            let (sign, m, k) = v.dyadic();
            Tout::quantize_dyadic(sign, m as u64, k + scale_log2)
        })
        .collect();
    // `[CAST-CENSUS]`, read-only.
    crate::cast_census::observe_rescale_at(
        loc,
        "rescale_values",
        inp,
        scale_log2,
        &out,
    );
    out
}

#[allow(clippy::too_many_arguments)]
pub fn prove_rescale<F: PrimeField, G: CurveGroup<ScalarField = F>, Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    in_commitment: &MatrixCommitment<G>,
    in_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<F, G>,
) -> (Vec<F>, RescaleProof<F, Tin, Tout>) {
    assert_eq!(inp.len(), 1usize << n_vars);
    assert_eq!(out.len(), inp.len());
    let revealed: Vec<(Tin, Tout)> = inp
        .iter()
        .zip(out.iter())
        .map(|(i, o)| {
            debug_assert!(rescale_rounding_ok(*i, scale_log2, *o), "witness rescale-cast is not a correct rounding");
            (*i, *o)
        })
        .collect();

    absorb_rescale(transcript, scale_log2, &revealed);

    let in_evals: Vec<F> = inp.iter().map(|v| v.to_field::<F>()).collect();
    binds.push(transcript, in_commitment, in_params, &in_evals);
    let out_evals: Vec<F> = out.iter().map(|v| v.to_field::<F>()).collect();
    binds.push(transcript, out_commitment, out_params, &out_evals);

    (out_evals, RescaleProof { scale_log2, revealed, _marker: std::marker::PhantomData })
}

/// Chained operand-rescale cast (the projection operand cast: BF16 activation
/// -> pow2-scaled FP8). Both in and out virtual; same structure as
/// `cast::prove_chained` but with the rescale rounding relation. Consumes the
/// out-claim, returns the in-claim at the same point.
pub fn prove_rescale_chained<F: PrimeField, Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    out_claim: &crate::matmul::EvalClaim<F>,
    transcript: &mut Transcript,
) -> (crate::matmul::EvalClaim<F>, RescaleProof<F, Tin, Tout>) {
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    assert_eq!(inp.len(), 1usize << n_vars);
    assert_eq!(out.len(), inp.len());
    assert_eq!(out_claim.point.len(), n_vars, "out claim arity mismatch");

    let revealed: Vec<(Tin, Tout)> = inp
        .iter()
        .zip(out.iter())
        .map(|(i, o)| {
            debug_assert!(rescale_rounding_ok(*i, scale_log2, *o), "witness rescale-cast is not a correct rounding");
            (*i, *o)
        })
        .collect();
    absorb_rescale(transcript, scale_log2, &revealed);

    let out_field: Vec<F> = out.iter().map(|v| v.to_field::<F>()).collect();
    debug_assert_eq!(
        DenseMultilinearExtension::from_evaluations_slice(n_vars, &out_field).evaluate(&out_claim.point),
        out_claim.value,
        "out claim must match revealed output MLE"
    );
    let in_field: Vec<F> = inp.iter().map(|v| v.to_field::<F>()).collect();
    let in_value = DenseMultilinearExtension::from_evaluations_vec(n_vars, in_field).evaluate(&out_claim.point);

    (
        crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value },
        RescaleProof { scale_log2, revealed, _marker: std::marker::PhantomData },
    )
}

// ---------------------------------------------------------------------------
// STARK bet, WS4: the two chained casts on EXTENSION challenges. Both are
// challenge-free (reveal per-entry rounding, check it in the base integer
// domain: unchanged: and evaluate the revealed base MLEs at the claim point),
// so the ONLY change vs the base versions is that the claim point/value live in
// GF(p²): `DenseMultilinearExtension::evaluate` becomes `eval_base_at_ext`. The
// `CastProof`/`RescaleProof` and the rounding checks are reused verbatim.
// ---------------------------------------------------------------------------

use crate::goldilocks::Goldilocks;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
type E2 = crate::goldilocks::Ext;

/// Extension-challenge `prove_chained` (base witness, GF(p²) claim point).
pub fn prove_chained_ext<T: Dyadic>(
    wide_values: &[Goldilocks],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claim: &EvalClaim<E2>,
    transcript: &mut Transcript,
) -> (EvalClaim<E2>, CastProof<Goldilocks, T>) {
    let (mut claims, proof) =
        prove_chained_multi_ext::<T>(wide_values, out, n_vars, frac_bits, std::slice::from_ref(out_claim), transcript);
    (claims.pop().expect("one claim in, one out"), proof)
}

/// Multi-claim `prove_chained_ext` (#19 fuse): the dyadic reveal is POINT-
/// INDEPENDENT, so one reveal serves any number of out-claims: each is CHECKED
/// at its own point against the revealed output, and all of them are discharged
/// by ONE input claim.
///
/// # Soundness: the emitted input claim lives at the POST-REVEAL point
///
/// The input claim is NOT at the caller's out-claim point (see the module doc:
/// at a point the prover already knows, the saturation band lets it solve for a
/// reveal whose in-claim is bit-identical to the honest one while its OUTPUT is
/// forged: `chained_cast_must_reject_the_saturation_forgery`). It is at `ρ =
/// post_reveal_point(transcript)`, squeezed AFTER the whole reveal (and the
/// incoming claims) are in the transcript, so the reveal is fixed before `ρ`
/// exists and Schwartz–Zippel pins the revealed wide vector to the true one.
///
/// One `ρ` serves every out-claim, so the returned vector holds `out_claims.len()`
/// copies of the SAME claim (arity preserved for callers that pair them up
/// positionally; a caller may dedupe them into a single opening).
pub fn prove_chained_multi_ext<T: Dyadic>(
    wide_values: &[Goldilocks],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claims: &[EvalClaim<E2>],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E2>>, CastProof<Goldilocks, T>) {
    assert_eq!(wide_values.len(), 1usize << n_vars);
    assert_eq!(out.len(), wide_values.len());
    for c in out_claims {
        assert_eq!(c.point.len(), n_vars, "out claim arity mismatch");
    }
    // Cost histogram (env ZKML_PROFILE): one bucket per n_vars, work = 2^n_vars,
    // plus a companion bucket keyed by the out-claim multiplicity so we can see
    // how many casts are single- vs multi-claim (the #19 fuse target).
    // M0-A budget bucket: "requant/cast" (reveal-based today).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", n_vars as u64, 1u128 << n_vars);
    crate::profile::hist("cast.chained_multi.nvars", n_vars as u64, 1u128 << n_vars);
    crate::profile::hist("cast.chained_multi.nclaims", out_claims.len() as u64, 1u128 << n_vars);

    // Parallelize the per-element dyadic decompose over the wide values (16.7M
    // elements for the 1B weight/master fp8 casts: a serial prove hot path). Only
    // `wide_values` (base field, Sync) is parallelized; the cheap (sign,mag,target)
    // assembly stays serial so no `T: Sync` bound is needed.
    use rayon::prelude::*;

    let p2 = wide::pow2::<Goldilocks>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = crate::profile::timed("cast.reveal_build", || {
        wide_values
            .par_iter()
            .zip(out.par_iter())
            .map(|(v, q)| {
                let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                    .expect("wide value not an exact dyadic at the declared frac_bits");
                debug_assert!(rounding_ok(sign, mag, frac_bits, *q), "witness cast is not a correct rounding");
                // Tripwire: `decompose_exact_dyadic` returns the centered rep, so
                // this cannot fire: but the verifier now REQUIRES it, so any
                // future reveal builder that skips it must fail here, loudly, at
                // prove time rather than as an unverifiable proof.
                debug_assert!(
                    magnitude_is_canonical::<Goldilocks>(mag),
                    "reveal magnitude is not the centered representative (see magnitude_is_canonical)"
                );
                (sign, mag, *q)
            })
            .collect()
    });
    // Lane D: residency-cache the reveal buffer keyed by the STABLE wide source
    // (a master weight is the same buffer every step). Salted by frac_bits +
    // target format so distinct casts of the same buffer never share a copy.
    let ident = (
        wide_values.as_ptr() as usize,
        crate::sumcheck_ext::resident_fingerprint(wide_values) ^ reveal_ident_salt::<T>(frac_bits),
    );
    absorb_cast_frac(transcript, frac_bits);
    crate::profile::timed("cast.absorb", || absorb_revealed_resident(transcript, &revealed, ident));
    // SOUNDNESS (module doc): the in-claim point is squeezed HERE: after the
    // reveal and the incoming claims are in the transcript: never taken from the
    // caller's out-claims.
    absorb_claims_ext(transcript, out_claims);
    let rho = post_reveal_point(transcript, n_vars);
    let value = crate::profile::timed("cast.evals", || {
        // CENSUS: `cast.evals` is a dispatch site (`eval_base_at_ext_multi_resident`).
        #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(unused_mut))]
        let mut _dp = crate::gpu_dispatch::Probe::new("cast.evals");
        let points: Vec<Vec<E2>> = vec![rho.clone()];
        // Lane C: route the cast's MLE evals through the operand residency cache
        // when `ZKML_GPU_RESIDENT` is on, so a stable master weight (cast every
        // step, twice per step) is uploaded ONCE and restricted on-resident
        // thereafter instead of re-uploaded per call. Bit-exact per point with
        // the CPU `eval_base_at_ext_multi` (gated by `cast_evals_resident_matches_cpu`),
        // so the returned claim values: and thus the transcript: are identical.
        // Flag OFF (the default) leaves the CPU/GPU-multi path below byte-identical.
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            if crate::sumcheck_ext::resident_enabled() {
                if let Some(vals) =
                    _dp.attempt(crate::gpu_ntt::eval_base_at_ext_multi_resident(wide_values, &points))
                {
                    return vals[0];
                }
            }
        }
        crate::sumcheck_ext::eval_base_at_ext_multi(wide_values, &points)[0]
    });
    let claims = vec![EvalClaim { point: rho, value }; out_claims.len()];
    (claims, CastProof { revealed, _marker: std::marker::PhantomData })
}

pub fn prove_fused_master_cast_ext<T: Dyadic>(
    masters_concat: &[Goldilocks],
    out_concat: &[T],
    n_vars: usize,
    n_slices: usize,
    frac_bits: u32,
    slice_claims: &[Vec<EvalClaim<E2>>],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E2>>, CastProof<Goldilocks, T>) {
    let slice_len = 1usize << n_vars;
    // M0-A budget bucket: "requant/cast" (reveal-based today).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", n_vars as u64, masters_concat.len() as u128);
    assert_eq!(masters_concat.len(), n_slices * slice_len, "concat length mismatch");
    assert_eq!(out_concat.len(), masters_concat.len());
    assert_eq!(slice_claims.len(), n_slices, "one claim list per slice");
    for cl in slice_claims {
        for c in cl {
            assert_eq!(c.point.len(), n_vars, "slice claim arity mismatch");
        }
    }
    let s_bits = if n_slices <= 1 { 0 } else { (n_slices - 1).ilog2() as usize + 1 };

    use rayon::prelude::*;
    // ONE reveal build over the whole concat (the fusion win).
    // `2^frac_bits` HOISTED out of the per-element body: `pow2` is a registry
    // read containing an acquire atomic load, which LLVM will not lift out of a
    // loop, so it was paid once per element. Bit-identical: same constant.
    let p2 = wide::pow2::<Goldilocks>(frac_bits as i32);
    let revealed: Vec<(bool, u64, T)> = crate::profile::timed("cast.reveal_build", || {
        masters_concat
            .par_iter()
            .zip(out_concat.par_iter())
            .map(|(v, q)| {
                let (sign, mag) = wide::decompose_exact_dyadic_at(*v, p2, 64)
                    .expect("wide value not an exact dyadic at the declared frac_bits");
                debug_assert!(rounding_ok(sign, mag, frac_bits, *q), "witness cast is not a correct rounding");
                (sign, mag, *q)
            })
            .collect()
    });
    // Lane D: residency-cache the reveal keyed by the STABLE concat-master source.
    let ident = (
        masters_concat.as_ptr() as usize,
        crate::sumcheck_ext::resident_fingerprint(masters_concat) ^ reveal_ident_salt::<T>(frac_bits),
    );
    absorb_cast_frac(transcript, frac_bits);
    crate::profile::timed("cast.absorb", || absorb_revealed_resident(transcript, &revealed, ident));
    // SOUNDNESS: the master claims are emitted at a point squeezed HERE: after
    // the whole reveal is in the transcript: not at the caller's out-claim
    // points. See `post_reveal_point` and the module doc.
    for cl in slice_claims {
        absorb_claims_ext(transcript, cl);
    }
    let rho = post_reveal_point(transcript, n_vars);
    // Slice-restricted evals: one eval per slice (not per claim), at `rho`.
    let in_claims: Vec<EvalClaim<E2>> = crate::profile::timed("cast.evals", || {
        // CENSUS: the FUSED-MASTER arm of `cast.evals`: and it is the WIRING
        // gap `gpu_dispatch::SITES` records against this key. It evaluates per
        // SLICE through the scalar `eval_base_at_ext`, which has no dispatch,
        // while the single-point arm above reaches
        // `eval_base_at_ext_multi_resident`. The probe therefore never fires
        // here, which is the honest record of a call site that does not route.
        let _dp = crate::gpu_dispatch::Probe::new("cast.evals");
        (0..n_slices)
            .map(|s| {
                let wide_slice: Vec<Goldilocks> = revealed[s * slice_len..(s + 1) * slice_len]
                    .iter()
                    .map(|(sg, m, _)| wide::fixed_point_to_field::<Goldilocks>(*sg, *m, frac_bits))
                    .collect();
                let value = crate::sumcheck_ext::eval_base_at_ext(&wide_slice, &rho);
                let mut point = rho.clone();
                point.extend_from_slice(&slice_index_bits(s, s_bits));
                EvalClaim { point, value }
            })
            .collect()
    });
    (in_claims, CastProof { revealed, _marker: std::marker::PhantomData })
}

/// Extension-challenge `prove_rescale_chained`.
///
/// Same soundness structure as [`prove_chained_multi_ext`]: the `(in, out)` pair
/// reveal is checked elementwise, and the emitted INPUT claim lives at the
/// POST-REVEAL point `ρ`, not at the caller's out-claim point. Emitting at the
/// caller's point would let a prover pick a reveal whose input MLE agrees with
/// the true input there while its output is forged (the module doc's family B).
pub fn prove_rescale_chained_ext<Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    out_claim: &EvalClaim<E2>,
    transcript: &mut Transcript,
) -> (EvalClaim<E2>, RescaleProof<Goldilocks, Tin, Tout>) {
    assert_eq!(inp.len(), 1usize << n_vars);
    assert_eq!(out.len(), inp.len());
    assert_eq!(out_claim.point.len(), n_vars, "out claim arity mismatch");
    // M0-A budget bucket: "requant/cast" (reveal-based today).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", n_vars as u64, 1u128 << n_vars);
    crate::profile::hist("cast.rescale_chained.nvars", n_vars as u64, 1u128 << n_vars);

    let revealed: Vec<(Tin, Tout)> = inp
        .iter()
        .zip(out.iter())
        .map(|(i, o)| {
            debug_assert!(rescale_rounding_ok(*i, scale_log2, *o), "witness rescale-cast is not a correct rounding");
            (*i, *o)
        })
        .collect();
    absorb_rescale(transcript, scale_log2, &revealed);
    absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = post_reveal_point(transcript, n_vars);
    let in_field: Vec<Goldilocks> = inp.iter().map(|v| v.to_field::<Goldilocks>()).collect();
    let in_value = eval_base_at_ext(&in_field, &rho);
    (
        EvalClaim { point: rho, value: in_value },
        RescaleProof { scale_log2, revealed, _marker: std::marker::PhantomData },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_rescale<G: CurveGroup, Tin: Dyadic, Tout: Dyadic>(
    in_commitment: &MatrixCommitment<G>,
    in_params: &PcsParams<G>,
    out_commitment: &MatrixCommitment<G>,
    out_params: &PcsParams<G>,
    n_vars: usize,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<G::ScalarField, G>,
    proof: &RescaleProof<G::ScalarField, Tin, Tout>,
) -> Result<(), CastError> {
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }
    for (i, (inp, out)) in proof.revealed.iter().enumerate() {
        if !inp.is_canonical() || !out.is_canonical() {
            return Err(CastError::RoundingViolation { index: i });
        }
        if !rescale_rounding_ok(*inp, proof.scale_log2, *out) {
            return Err(CastError::RoundingViolation { index: i });
        }
    }
    absorb_rescale(transcript, proof.scale_log2, &proof.revealed);

    let expected_in: Vec<G::ScalarField> =
        proof.revealed.iter().map(|(inp, _)| inp.to_field::<G::ScalarField>()).collect();
    binds.push_expected(transcript, in_commitment, in_params, &expected_in);

    let expected_out: Vec<G::ScalarField> =
        proof.revealed.iter().map(|(_, out)| out.to_field::<G::ScalarField>()).collect();
    binds.push_expected(transcript, out_commitment, out_params, &expected_out);

    Ok(())
}

thread_local! {
    /// Per-thread override for [`logup_cast_enabled`] (takes precedence over the
    /// env var). Lets tests force the LogUp discharge deterministically without a
    /// process-global env race across parallel tests.
    static FORCE_LOGUP_CAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `ZKML_LOGUP_CAST` opt-in (default OFF): when set, COVERED casts route to the
/// committed-LogUp discharge instead of the reveal path (uncovered casts fall
/// back to reveal). Value-sensitive (`0`/`false`/`off`/`no`/empty = OFF) so an
/// A/B loop that sets `0` vs `1` works without unsetting the var. A per-thread
/// override ([`set_logup_cast_for_thread`]) wins over the env var.
pub fn logup_cast_enabled() -> bool {
    FORCE_LOGUP_CAST.with(|f| f.get()).unwrap_or_else(|| match std::env::var("ZKML_LOGUP_CAST") {
        Ok(v) => !matches!(v.trim(), "" | "0" | "false" | "off" | "no"),
        Err(_) => false,
    })
}

/// Force [`logup_cast_enabled`] on/off for the current thread (test hook).
pub fn set_logup_cast_for_thread(on: bool) {
    FORCE_LOGUP_CAST.with(|f| f.set(Some(on)));
}

/// Clear the per-thread [`logup_cast_enabled`] override (fall back to the env).
pub fn clear_logup_cast_for_thread() {
    FORCE_LOGUP_CAST.with(|f| f.set(None));
}

/// Discharge of a chained wide→target cast: either the reveal proof (default /
/// uncovered) or the committed-LogUp fixed-cast proof (constant-output-exponent,
/// covered). The wrapper carries the public `out_k`/`ob` the LogUp verifier needs
/// so verify mirrors the prover's choice exactly.
pub enum ChainedMultiDischarge<T: Dyadic> {
    Reveal(CastProof<Goldilocks, T>),
    LogupFixed { proof: crate::logup::CastViaLogupProof, out_k: i32, ob: u32 },
}

/// Discharge of a chained operand-rescale cast: either the reveal proof (default)
/// or the committed-LogUp float-cast proof (small-alphabet float→float, covered).
pub enum RescaleChainedDischarge<Tin: Dyadic, Tout: Dyadic> {
    Reveal(RescaleProof<Goldilocks, Tin, Tout>),
    LogupFloat(crate::logup_float_cast::FloatCastLookupProof),
}

/// Flag-aware [`prove_chained_multi_ext`]: with `ZKML_LOGUP_CAST` on, discharge a
/// CONSTANT-output-exponent cast via `logup::prove_cast_via_logup_fixed`; else
/// (flag off, or a floating-exponent output the fixed LogUp declines) the reveal
/// path. The returned in-claims are bit-identical to the reveal path either way.
///
/// The fixed LogUp declines (returns `None`) BEFORE touching the transcript
/// (constant-exponent + `d≥1` preconditions), so the reveal fallback replays a
/// clean transcript: no desync.
pub fn prove_chained_multi_ext_maybe_logup<T: Dyadic>(
    wide_values: &[Goldilocks],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    out_claims: &[EvalClaim<E2>],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E2>>, ChainedMultiDischarge<T>) {
    if logup_cast_enabled() {
        // Same budget bucket as the reveal path below: otherwise flipping
        // ZKML_LOGUP_CAST silently empties `bkt.cast` (M0_REVIEW defect 6).
        let _bkt = crate::profile::scope_cpu("bkt.cast");
        crate::profile::hist("bkt.cast.elems", n_vars as u64, 1u128 << n_vars);
        let ob = fixed_cast_output_bound(out);
        let out_k = out.first().map(|o| o.dyadic().2);
        if let Some((in_claims, proof)) =
            crate::logup::prove_cast_via_logup_fixed::<T>(wide_values, out, n_vars, frac_bits, ob, out_claims, transcript)
        {
            let out_k = out_k.expect("non-empty output for a provable fixed cast");
            return (in_claims, ChainedMultiDischarge::LogupFixed { proof, out_k, ob });
        }
    }
    let (in_claims, proof) = prove_chained_multi_ext::<T>(wide_values, out, n_vars, frac_bits, out_claims, transcript);
    (in_claims, ChainedMultiDischarge::Reveal(proof))
}

pub fn verify_chained_multi_ext_maybe_logup<T: Dyadic>(
    out_claims: &[EvalClaim<E2>],
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    discharge: &ChainedMultiDischarge<T>,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    match discharge {
        ChainedMultiDischarge::Reveal(proof) => {
            verify_chained_multi_ext::<T>(out_claims, n_vars, frac_bits, transcript, proof)
        }
        ChainedMultiDischarge::LogupFixed { proof, out_k, ob } => {
            crate::logup::verify_cast_via_logup_fixed(n_vars, frac_bits, *out_k, *ob, out_claims, transcript, proof)
                .ok_or(CastError::RoundingViolation { index: usize::MAX })
        }
    }
}

/// Flag-aware [`prove_rescale_chained_ext`]: with `ZKML_LOGUP_CAST` on, discharge
/// a small-alphabet float→float rescale cast via
/// `logup_float_cast::prove_float_cast_lookup`; else the reveal path. Coverage is
/// decided structurally (both formats enumerable, `Dyadic::table_bits`) BEFORE
/// the transcript is touched. For an honest witness the covered call always
/// succeeds; the `None` fallback (a non-rounding witness) is unreachable in a
/// prove and left only for totality.
pub fn prove_rescale_chained_ext_maybe_logup<Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    n_vars: usize,
    out_claim: &EvalClaim<E2>,
    transcript: &mut Transcript,
) -> (EvalClaim<E2>, RescaleChainedDischarge<Tin, Tout>) {
    if logup_cast_enabled() && Tin::table_bits().is_some() && Tout::table_bits().is_some() {
        if let Some((in_claim, proof)) =
            crate::logup_float_cast::prove_float_cast_lookup::<Tin, Tout>(inp, scale_log2, out, out_claim, transcript)
        {
            return (in_claim, RescaleChainedDischarge::LogupFloat(proof));
        }
    }
    let (in_claim, proof) = prove_rescale_chained_ext::<Tin, Tout>(inp, scale_log2, out, n_vars, out_claim, transcript);
    (in_claim, RescaleChainedDischarge::Reveal(proof))
}

/// Verifier for [`prove_rescale_chained_ext_maybe_logup`]: dispatches on the
/// discharge kind. Both branches check the rescale relation (reveal: per-entry
/// `rescale_rounding_ok` + MLE ties; LogUp: the committed valid-pair membership).
pub fn verify_rescale_chained_ext_maybe_logup<Tin: Dyadic, Tout: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    discharge: &RescaleChainedDischarge<Tin, Tout>,
) -> Result<EvalClaim<E2>, CastError> {
    match discharge {
        RescaleChainedDischarge::Reveal(proof) => {
            // BOTH discharges must consume the CALLER's public scale: the LogUp
            // branch always did, the reveal branch used to discard it (A2).
            verify_rescale_chained_ext_at_scale::<Tin, Tout>(out_claim, n_vars, scale_log2, transcript, proof)
        }
        RescaleChainedDischarge::LogupFloat(proof) => {
            crate::logup_float_cast::verify_float_cast_lookup::<Tin, Tout>(out_claim, n_vars, scale_log2, transcript, proof)
                .ok_or(CastError::RoundingViolation { index: usize::MAX })
        }
    }
}
