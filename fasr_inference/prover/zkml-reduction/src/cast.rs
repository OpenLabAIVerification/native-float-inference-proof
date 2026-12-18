use ark_ff::PrimeField;

#[inline]
pub fn shl_fit(m: u64, sh: i32) -> Option<i128> {
    debug_assert!(sh >= 0);
    if m == 0 {
        return Some(0);
    }
    let bits = 64 - m.leading_zeros() as i32;
    if bits + sh > 125 {
        None
    } else {
        Some((m as i128) << sh)
    }
}

pub fn magnitude_is_canonical<F: PrimeField>(mag: u64) -> bool {
    let half = F::MODULUS_MINUS_ONE_DIV_TWO;
    let limbs = half.as_ref();
    // (p-1)/2 >= 2^64 => every u64 magnitude is already canonical.
    if limbs.len() > 1 && limbs[1..].iter().any(|&l| l != 0) {
        return true;
    }
    mag <= limbs[0]
}

#[inline]
pub fn magnitude_in_budget<F: PrimeField>(mag: u64) -> bool {
    magnitude_is_canonical::<F>(mag) && mag < (1u64 << crate::scale::MANTISSA_BITS)
}

use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::reveal_record::{absorb_chunk_digests, reveal_chunk_records, reveal_record_len, write_reveal_record, REVEAL_RECORD_MAX};
use crate::transcript::Transcript;
use crate::wide;

type E2 = crate::goldilocks::Ext;

/// Fiat-Shamir domain tag for a cast's declared input scale.
pub const CAST_FRAC_TAG: &[u8] = b"zkml/cast-frac/v1";

/// Absorb the cast's `frac_bits`: the scale at which the revealed `(sign, mag)`
/// pairs are read as real numbers: into the transcript, BEFORE the reveal and
/// therefore before the post-reveal challenge point.
///
/// Same defect class as `WideExpConfig` (M0_REVIEW claim 6, sibling sweep):
/// `frac_bits` is a caller-supplied parameter that every `verify_*` here uses
/// (in `rounding_ok`, and to rebuild the wide vector) and that the resident
/// callers COMPUTE FROM THE DATA: `resident::model::faithful_inference::finest_dyadic_frac`
/// feeds `LayerCapture::{x_frac, xc_frac, x3_frac, attn_frac, rope_out_frac}`
/// straight into `AttnPublic` / `TrainStepPublic::caps`. Unabsorbed it moved no
/// challenge, so the whole cast argument was stated at a scale the verifier took
/// on trust from the prover's own struct. Absorbing it makes a mismatch diverge
/// the transcript instead of passing silently.
///
/// NOTE it is deliberately NOT folded into [`absorb_revealed`]: the resident and
/// batched-digest paths in [`absorb_revealed_resident`] return early without
/// reaching it, and the "byte-identical whichever path served this step"
/// invariant must hold. Each prove/verify pair absorbs it explicitly, ahead of
/// whichever reveal path runs.
pub fn absorb_cast_frac(transcript: &mut Transcript, frac_bits: u32) {
    transcript.absorb_bytes(CAST_FRAC_TAG);
    transcript.absorb_bytes(&frac_bits.to_le_bytes());
}

pub fn absorb_revealed<T: Dyadic>(transcript: &mut Transcript, revealed: &[(bool, u64, T)]) {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};

    let _meter = crate::profile::enabled().then(std::time::Instant::now);
    let chunk_records = reveal_chunk_records(revealed.len());
    let rec = reveal_record_len::<T>();
    let digests: Vec<[u8; 32]> = revealed
        .par_chunks(chunk_records)
        .map(|chunk| {
            let mut h = Sha256::new();
            let mut buf = [0u8; REVEAL_RECORD_MAX];
            for (sign, mag, target) in chunk {
                let n = write_reveal_record(&mut buf, *sign, *mag, *target);
                h.update(&buf[..n]);
            }
            h.finalize().into()
        })
        .collect();
    if let Some(t) = _meter {
        crate::profile::add_hash(t.elapsed().as_nanos() as u64, (revealed.len() * rec) as u64);
    }
    absorb_chunk_digests(transcript, revealed.len(), rec, chunk_records, &digests);
}

/// Fiat-Shamir domain tag for a per-block operand cast's PUBLIC shape: the
/// tensor-wide scale it is stated relative to, and the block size.
///
/// The per-block fracs themselves are NOT absorbed and NOT transmitted: they are
/// recomputed from the reveal, which is absorbed. Absorbing a derived quantity
/// would state it twice and invite the two copies to drift.
pub const CAST_BLOCK_TAG: &[u8] = b"zkml/cast-block/v1";

pub fn absorb_cast_block(transcript: &mut Transcript, tensor_frac: u32, block: usize) {
    transcript.absorb_bytes(CAST_BLOCK_TAG);
    transcript.absorb_bytes(&tensor_frac.to_le_bytes());
    transcript.absorb_bytes(&(block as u64).to_le_bytes());
}

pub fn rounding_ok<T: Dyadic>(wide_sign: bool, wide_mag: u64, frac_bits: u32, target: T) -> bool {
    let (q_sign, q_mant, q_k) = target.dyadic();
    let (max_mant, max_k) = T::max_dyadic();

    // Saturation: |wide| >= max  <=>  wide_mag >= max_mant * 2^(max_k + frac_bits).
    // Since wide_mag < 2^64, once sat_shift >= 64 the threshold exceeds any u64
    // magnitude -> cannot saturate (and this also keeps the shift from
    // overflowing i128 for wide-exponent formats like FP32, max_k up to +104).
    let sat_shift = max_k + frac_bits as i32;
    let saturates =
        sat_shift >= 0 && sat_shift < 64 && (wide_mag as i128) >= ((max_mant as i128) << sat_shift);
    if saturates {
        return q_mant == max_mant && q_k == max_k && q_sign == wide_sign;
    }

    // Round-to-nearest: |wide - q| <= half-ulp(q), ulp(q) = 2^q_k.
    // Every alignment goes through `shl_fit` and FAILS CLOSED on overflow (see
    // the "magnitude-aware" section above); a raw `<<` here made the predicate
    // total for BF16/FP32.
    let e_wide = -(frac_bits as i32);
    let e_min = e_wide.min(q_k - 1);
    let a = match shl_fit(wide_mag, e_wide - e_min) {
        Some(v) => if wide_sign { -v } else { v },
        None => return false,
    };
    let b = match shl_fit(q_mant as u64, q_k - e_min) {
        Some(v) => if q_sign { -v } else { v },
        None => return false,
    };
    let hs = q_k - 1 - e_min;
    if hs > 126 {
        return false; // half-ulp dwarfs any u64 wide magnitude: never an honest rounding
    }
    let half_ulp = 1i128 << hs;
    // The half-ulp test admits a tie's wrong neighbour and, at a binade's first
    // row, a non-nearest value; for fp8 the grid's quantizer owns both cases.
    (a - b).abs() <= half_ulp
        && (!matches!(T::LEAN_ALPHABET, Some(crate::committed_cast_lean::Alphabet::Fp8))
            || same_value(target, T::quantize_dyadic(wide_sign, wide_mag, -(frac_bits as i32))))
}

/// Exact value equality of two targets; `+0` and `-0` are one value.
fn same_value<T: Dyadic>(x: T, y: T) -> bool {
    let ((sx, mx, kx), (sy, my, ky)) = (x.dyadic(), y.dyadic());
    if mx == 0 || my == 0 {
        return mx == my;
    }
    let (tx, ty) = (mx.trailing_zeros(), my.trailing_zeros());
    sx == sy && mx >> tx == my >> ty && kx + tx as i32 == ky + ty as i32
}

pub fn rescale_rounding_ok<Tin: Dyadic, Tout: Dyadic>(inp: Tin, scale_log2: i32, out: Tout) -> bool {
    let (si, mi, ki) = inp.dyadic();
    let (so, mo, ko) = out.dyadic();
    if mi == 0 {
        return mo == 0; // 0 -> 0 only
    }
    let (max_mant, max_k) = Tout::max_dyadic();
    let e_in = ki + scale_log2;

    // Saturation: |mi * 2^e_in| >= max_mant * 2^max_k ?
    let e_c = e_in.min(max_k);
    let saturates = match (shl_fit(mi as u64, e_in - e_c), shl_fit(max_mant as u64, max_k - e_c)) {
        (None, _) => true,  // input side enormous => saturates
        (_, None) => false, // threshold enormous => input below it
        (Some(l), Some(r)) => l >= r,
    };
    if saturates {
        return mo == max_mant && ko == max_k && so == si;
    }

    // Round-to-nearest: |mi*2^e_in - mo*2^ko| <= half-ulp(out) = 2^(ko-1).
    let e_min = e_in.min(ko - 1);
    let a = match shl_fit(mi as u64, e_in - e_min) {
        Some(v) => if si { -v } else { v },
        None => return false,
    };
    let b = match shl_fit(mo as u64, ko - e_min) {
        Some(v) => if so { -v } else { v },
        None => return false,
    };
    let hs = ko - 1 - e_min;
    if hs > 126 {
        return false;
    }
    let half_ulp = 1i128 << hs;
    (a - b).abs() <= half_ulp
}

pub fn absorb_rescale<Tin: Dyadic, Tout: Dyadic>(t: &mut Transcript, scale_log2: i32, revealed: &[(Tin, Tout)]) {
    t.absorb_bytes(&scale_log2.to_le_bytes());
    // FIVE `absorb_bytes` per element was the same per-call defect
    // `absorb_chunk_digests` carried: `revealed` is a WHOLE tensor (`1 << n_vars`
    // pairs), so this was 5·2^n profile scopes and 5·2^n `Sha256::update`s for
    // 18 bytes each. Same 18-byte image, one bulk absorb.
    t.absorb_records(revealed, 18, |(i, o): &(Tin, Tout), out| {
        let (is_, im, ik) = i.dyadic();
        let (os, om, ok) = o.dyadic();
        out[0] = is_ as u8;
        out[1] = os as u8;
        out[2..6].copy_from_slice(&im.to_le_bytes());
        out[6..10].copy_from_slice(&ik.to_le_bytes());
        out[10..14].copy_from_slice(&om.to_le_bytes());
        out[14..18].copy_from_slice(&ok.to_le_bytes());
    });
}

pub fn blocked_operand_field<F: PrimeField, T: Dyadic>(
    q: &[T],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> Vec<F> {
    q.iter()
        .enumerate()
        .map(|(i, t)| {
            let d = tensor_frac as i32 - fracs[i / block] as i32;
            t.to_field::<F>() * wide::pow2::<F>(-d)
        })
        .collect()
}

/// The common frac of [`blocked_operand_field`]: the exponent at which every
/// re-embedded target is an exact integer multiple of `2^-frac`.
///
/// `q_i = m·2^k` re-embedded at residual `d_b` denotes `m·2^(k − d_b)`, so the
/// buffer's frac is `max_i (d_{b(i)} − k_i)`, floored at zero. A max over the
/// reveal's own targets and the recomputed block scales: a FORMAT read, not a
/// prover parameter, and the verifier recomputes it byte for byte.
pub fn blocked_operand_frac<T: Dyadic>(
    q: &[T],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> u32 {
    let mut f = 0i64;
    for (i, t) in q.iter().enumerate() {
        let (_, m, k) = t.dyadic();
        if m == 0 {
            continue;
        }
        let d = tensor_frac as i64 - fracs[i / block] as i64;
        f = f.max(d - k as i64);
    }
    f.max(0) as u32
}

pub fn post_reveal_point(transcript: &mut Transcript, n_vars: usize) -> Vec<E2> {
    (0..n_vars).map(|_| crate::goldilocks::challenge_goldilocks2(transcript)).collect()
}

/// Absorb the INCOMING (downstream) claims a reveal-based cast is asked to
/// discharge, so the [`post_reveal_point`] squeezed right after depends on them
/// as well as on the reveal.
///
/// Belt-and-braces on top of the reveal absorb: in the commit-nothing chain the
/// out-claim is normally already transcript-determined (it came out of the
/// argument downstream), but nothing in these signatures ENFORCES that: a caller
/// may hand in a claim assembled off-transcript. Absorbing it here removes the
/// last degree of freedom a prover would have to aim `ρ`. Prover and verifier
/// both call this with the same claim list, so Fiat-Shamir mirrors.
pub fn absorb_claims_ext(transcript: &mut Transcript, claims: &[EvalClaim<E2>]) {
    use crate::goldilocks::{ext_coords, EXT_DEGREE};
    let mut flat: Vec<Goldilocks> =
        Vec::with_capacity(claims.iter().map(|c| EXT_DEGREE * (c.point.len() + 1)).sum());
    for c in claims {
        for x in &c.point {
            flat.extend(ext_coords(x));
        }
        flat.extend(ext_coords(&c.value));
    }
    transcript.absorb_field_elements(&flat);
}

/// Slice-index bits of `s` as boolean extension-field coordinates (LSB first),
/// used to lift a within-slice point into the concatenated-master point space.
pub fn slice_index_bits(s: usize, n_bits: usize) -> Vec<E2> {
    (0..n_bits)
        .map(|j| crate::goldilocks::lift(Goldilocks::from(((s >> j) & 1) as u64)))
        .collect()
}

/// Output-magnitude bound `ob` for the fixed LogUp cast: the smallest `ob` with
/// every `|o_int| < 2^(ob−1)` (the residual/range tables are keyed on it). An
/// overshoot is sound (larger tables), so we take one bit of headroom.
pub fn fixed_cast_output_bound<T: Dyadic>(out: &[T]) -> u32 {
    let max_mag = out.iter().map(|o| o.dyadic().1 as u64).max().unwrap_or(0);
    let bits = 64 - max_mag.leading_zeros(); // 0 when all zero
    bits + 1
}

#[derive(Clone, Debug)]
pub struct CastProof<F: PrimeField, T: Dyadic> {
    /// Per entry: (wide sign, wide magnitude at frac_bits, claimed target).
    pub revealed: Vec<(bool, u64, T)>,
    pub _marker: std::marker::PhantomData<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CastError {
    LengthMismatch,
    RoundingViolation { index: usize },

    NonCanonicalMagnitude { index: usize },

    CommittedCastUnsupported,
    /// A committed (LogUp) cast discharge was verified and REFUSED: a forgery,
    /// a corrupt payload, or a transcript that does not mirror the prover's.
    /// Distinct from [`CastError::CommittedCastUnsupported`] on purpose: the
    /// same error for "cannot" and "will not" is how a gate stops being able to
    /// see the difference (see [`CastError::NonCanonicalMagnitude`]'s note).
    CommittedCastRefused,
}

pub const COMMITTED_CAST_MIN_VARS: usize = 18;

pub const COMMITTED_CAST_FRAC_MIN: u32 = 10;
/// See [`COMMITTED_CAST_FRAC_MIN`].
pub const COMMITTED_CAST_FRAC_MAX: u32 = 53;

/// Env knob: which cast protocol VERSION this process speaks.
/// `ZKML_COMMITTED_CAST`, **default 0 = the reveal everywhere**, i.e. exactly
/// what ships today.
///
/// This is a version selector and NOT a per-site choice: see
/// [`committed_cast_site`], which is the per-site decision and does not read the
/// environment. A prover and a verifier on different versions diverge at the
/// first absorb, which is how every other statement-level parameter behaves.
///
/// **Panics on an unrecognised value.** Silently reading an unknown string as
/// "off" would let a deployment believe it is running a protocol it is not; the
/// same call `ZKML_REQUIRE_RESIDENCY` makes (`gpu_dispatch.rs`). An empty or
/// unset variable is 0.
pub fn committed_cast_version() -> u32 {
    #[cfg(any(test, feature = "test-support"))]
    if let Some((Some(v), _)) = CommittedCastOverride::get() {
        return v;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_CAST") {
        Err(_) => 0,
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "1" => 1,
            "2" => 2,
            other => panic!(
                "ZKML_COMMITTED_CAST={other:?} is not a known cast protocol version (expected 0, 1 or 2)"
            ),
        },
    }
}

pub fn committed_cast_site<T: Dyadic>(n_vars: usize, target_frac: u32) -> bool {
    n_vars >= committed_cast_min_vars()
        && T::LEAN_ALPHABET.is_some()
        && crate::committed_cast_lean::site_params_of::<T>(target_frac).supported()
}

pub fn committed_bf16_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedBf16Override::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_BF16") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_BF16={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CBF16_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_bf16_on`]. RAII, for the
/// reasons [`CommittedCastOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedBf16Override(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedBf16Override {
    pub fn on(v: bool) -> Self {
        CommittedBf16Override(CBF16_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub(crate) fn get() -> Option<bool> {
        CBF16_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedBf16Override {
    fn drop(&mut self) {
        CBF16_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub fn committed_cast_min_vars() -> usize {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedCastOverride::get() {
        return o.1;
    }
    if committed_cast_version() >= 2 { 0 } else { COMMITTED_CAST_MIN_VARS }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CCAST_OVERRIDE: std::cell::Cell<Option<(Option<u32>, usize)>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct CommittedCastOverride(Option<(Option<u32>, usize)>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedCastOverride {
    /// Turn the committed discharge ON for this thread at `min_vars`.
    pub fn on(min_vars: usize) -> Self {
        let prev = CCAST_OVERRIDE.with(|c| c.replace(Some((Some(1), min_vars))));
        Self(prev)
    }
    /// The SIZE gate alone. The committed arm's honest threshold is `2^23`
    /// elements (see above) and no suite can execute that, so a gate about
    /// anything OTHER than the size threshold has to lower it: but a gate
    /// about `ZKML_PRIVACY_PROFILE` must still take its cast VERSION from the
    /// profile, or it is checking the override it set itself.
    pub fn size_gate(min_vars: usize) -> Self {
        let prev = CCAST_OVERRIDE.with(|c| c.replace(Some((None, min_vars))));
        Self(prev)
    }
    pub fn get() -> Option<(Option<u32>, usize)> {
        CCAST_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedCastOverride {
    fn drop(&mut self) {
        CCAST_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// The committed discharge's proof payload: Design L
/// ([`crate::committed_cast_lean`]), which now lives in this crate.
///
/// No `PartialEq`/`Eq`/`Clone`: the payload is Ligero commitments, Ligero
/// opening proofs and two sum-check transcripts, none of which carries them, and
/// a derived equality on a proof is a thing tests reach for and then trust.
/// `#[non_exhaustive]` stays so the payload can grow (blocked sites, §5 step 3).
#[non_exhaustive]
pub struct CommittedCastProof {
    pub lean: crate::committed_cast_lean::LeanCastProof,
}

impl CommittedCastProof {
    pub fn new(lean: crate::committed_cast_lean::LeanCastProof) -> Self {
        Self { lean }
    }
}

pub fn verify_committed_cast<T: Dyadic>(
    out_claims: &[EvalClaim<E2>],
    n_vars: usize,
    target_frac: u32,
    transcript: &mut Transcript,
    proof: &CommittedCastProof,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    let p = crate::committed_cast_lean::site_params_of::<T>(target_frac);
    if !p.supported() {
        // Unreachable through the dispatch (the gate tests the same predicate),
        // but this is the entry point, not the dispatch.
        return Err(CastError::CommittedCastUnsupported);
    }
    crate::committed_cast_lean::verify_lean_cast(out_claims, n_vars, &p, transcript, &proof.lean)
        .ok_or(CastError::CommittedCastRefused)
}

#[derive(Clone, Debug)]
pub struct RescaleProof<F: PrimeField, Tin: Dyadic, Tout: Dyadic> {
    pub scale_log2: i32,
    pub revealed: Vec<(Tin, Tout)>,
    pub _marker: std::marker::PhantomData<F>,
}

/// Verifier for the PER-BLOCK operand cast: the blocked twin of
/// [`verify_chained_multi_ext`], and strictly stronger than it in one respect:
/// the scales it checks the rounding against are RECOMPUTED from the reveal
/// rather than read out of the proof.
///
/// Steps, in the prover's order (`resident::reduce::cast_reduce_blocked` mirrors
/// this absorb sequence exactly):
///
/// 1. magnitude budget + target canonicality, per element (unchanged);
/// 2. **recompute** `fracs = scale::block_operand_fracs(mags, block)` and check
///    every rounding at its own block's frac;
/// 3. absorb `(tensor_frac, block)`, then the reveal, then the out-claim; squeeze
///    the post-reveal point `ρ`;
/// 4. check the out-claim against the MLE of [`blocked_operand_field`]: the
///    DESCALED operand the GEMM actually multiplied, not the raw targets;
/// 5. emit the claim on the WIDE buffer at `wide_frac`, at `ρ`.
///
/// Step 5 is why there is no `unscale` here and no blocked twin of
/// `verify_cast_reduce_scaled`: the per-tensor form reconstructs the wide vector
/// at `target_frac` and divides the induced claim by `2^s` afterwards, whereas
/// this one reconstructs at `wide_frac` and lands on the wide buffer directly.
/// The per-tensor scale has not gone anywhere: it lives in step 4's residual ,
/// but it no longer has to travel through the claim.
pub fn verify_chained_blocked_ext<T: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    wide_frac: u32,
    tensor_frac: u32,
    block: usize,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<EvalClaim<E2>, CastError> {
    if proof.revealed.len() != (1usize << n_vars) || block == 0 {
        return Err(CastError::LengthMismatch);
    }
    for (i, (_, mag, target)) in proof.revealed.iter().enumerate() {
        // The two clauses are reported SEPARATELY. They fail for different reasons
        // and a gate must be able to tell them apart: the alias magnitudes that
        // exercise the canonical clause are about 2^64, so they trip the budget
        // clause too, and while both returned `RoundingViolation` the canonical
        // guard could be deleted with no test noticing.
        if !magnitude_is_canonical::<Goldilocks>(*mag) {
            return Err(CastError::NonCanonicalMagnitude { index: i });
        }
        if !magnitude_in_budget::<Goldilocks>(*mag) {
            return Err(CastError::RoundingViolation { index: i });
        }
        if !target.is_canonical() {
            return Err(CastError::RoundingViolation { index: i });
        }
    }
    // THE SCALES ARE RECOMPUTED, NOT READ. One `operand_frac` per block of the
    // reveal's own magnitudes.
    let mags: Vec<u64> = proof.revealed.iter().map(|(_, m, _)| *m).collect();
    let fracs = crate::scale::block_operand_fracs::<T>(&mags, block);

    if tensor_frac != crate::scale::operand_frac::<T>(mags.iter().copied().max().unwrap_or(0)) {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    for (i, (sign, mag, target)) in proof.revealed.iter().enumerate() {
        if !rounding_ok(*sign, *mag, fracs[i / block], *target) {
            return Err(CastError::RoundingViolation { index: i });
        }
    }
    absorb_cast_block(transcript, tensor_frac, block);
    absorb_revealed(transcript, &proof.revealed);
    absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = post_reveal_point(transcript, n_vars);
    // The OPERAND the GEMM multiplied: targets descaled by their block residual.
    let q: Vec<T> = proof.revealed.iter().map(|(_, _, t)| *t).collect();
    let out_field = blocked_operand_field::<Goldilocks, T>(&q, &fracs, block, tensor_frac);
    let out_v = crate::sumcheck_ext::eval_base_at_ext(&out_field, &out_claim.point);
    if out_v != out_claim.value {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    let wide: Vec<Goldilocks> = proof
        .revealed
        .iter()
        .map(|(s, m, _)| wide::fixed_point_to_field::<Goldilocks>(*s, *m, wide_frac))
        .collect();
    let wide_v = crate::sumcheck_ext::eval_base_at_ext(&wide, &rho);
    Ok(EvalClaim { point: rho, value: wide_v })
}

/// Verifier for `prove_chained`: checks per-entry rounding + the out-claim
/// against revealed targets, returns the in-claim from revealed wide values.
pub fn verify_chained<F: PrimeField, T: Dyadic>(
    out_claim: &crate::matmul::EvalClaim<F>,
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<F, T>,
) -> Result<crate::matmul::EvalClaim<F>, CastError> {
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }
    for (i, (sign, mag, target)) in proof.revealed.iter().enumerate() {
        // Canonical (centered) magnitude, INSIDE the 62-bit mantissa budget: see
        // `magnitude_in_budget`. The budget half is what makes a
        // coarser-than-honest declared frac a coin flip per element instead of a
        // `2^-32` long shot.
        // The two clauses are reported SEPARATELY. They fail for different reasons
        // and a gate must be able to tell them apart: the alias magnitudes that
        // exercise the canonical clause are about 2^64, so they trip the budget
        // clause too, and while both returned `RoundingViolation` the canonical
        // guard could be deleted with no test noticing.
        if !magnitude_is_canonical::<F>(*mag) {
            return Err(CastError::NonCanonicalMagnitude { index: i });
        }
        if !magnitude_in_budget::<F>(*mag) {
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

    let out_field: Vec<F> =
        proof.revealed.iter().map(|(_, _, target)| target.to_field::<F>()).collect();
    let out_recomputed =
        DenseMultilinearExtension::from_evaluations_vec(n_vars, out_field).evaluate(&out_claim.point);
    if out_recomputed != out_claim.value {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    let wide: Vec<F> = proof
        .revealed
        .iter()
        .map(|(sign, mag, _)| wide::fixed_point_to_field::<F>(*sign, *mag, frac_bits))
        .collect();
    let in_value = DenseMultilinearExtension::from_evaluations_vec(n_vars, wide).evaluate(&out_claim.point);
    Ok(crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value })
}

pub fn verify_rescale_chained_at_scale<F: PrimeField, Tin: Dyadic, Tout: Dyadic>(
    out_claim: &crate::matmul::EvalClaim<F>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    proof: &RescaleProof<F, Tin, Tout>,
) -> Result<crate::matmul::EvalClaim<F>, CastError> {
    if proof.scale_log2 != scale_log2 {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    verify_rescale_chained::<F, Tin, Tout>(out_claim, n_vars, transcript, proof)
}

/// Verifier for `prove_chained_ext`.
pub fn verify_chained_ext<T: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<EvalClaim<E2>, CastError> {
    let mut claims =
        verify_chained_multi_ext::<T>(std::slice::from_ref(out_claim), n_vars, frac_bits, transcript, proof)?;
    Ok(claims.pop().expect("one claim in, one out"))
}

fn validate_reveal_records<T: Dyadic>(
    revealed: &[(bool, u64, T)],
    frac_bits: u32,
) -> Result<(), CastError> {
    use rayon::prelude::*;
    let first_bad = revealed
        .par_iter()
        .enumerate()
        .filter_map(|(i, (sign, mag, target))| {

            if !magnitude_is_canonical::<Goldilocks>(*mag) {
                return Some((i, CastError::NonCanonicalMagnitude { index: i }));
            }
            if !magnitude_in_budget::<Goldilocks>(*mag) {
                return Some((i, CastError::RoundingViolation { index: i }));
            }
            // The TARGET must be a canonical encoding of its own alphabet. A
            // non-canonical `Bf16 { exp: E, mantissa: m >= 128 }` denotes a point on
            // a grid twice as fine as BF16's in that binade, so `rounding_ok` would
            // admit an output strictly CLOSER to the wide input than the format can
            // represent: a different computation from the one attested. `to_field`
            // was hardened to stop this becoming an outright output forgery (see
            // `Dyadic::is_canonical`); this closes the residual off-grid choice.
            if !target.is_canonical() {
                return Some((i, CastError::RoundingViolation { index: i }));
            }
            if !rounding_ok(*sign, *mag, frac_bits, *target) {
                return Some((i, CastError::RoundingViolation { index: i }));
            }
            None
        })
        .min_by_key(|(i, _)| *i);
    match first_bad {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

/// Verifier for `prove_chained_multi_ext`: checks the rounding reveal once,
/// checks EACH out-claim against the revealed out MLE at its own point, and
/// emits the input claim at the POST-REVEAL point `ρ` (one claim, replicated to
/// the out-claim arity). See `prove_chained_multi_ext` for why the point must be
/// squeezed here and not taken from the caller.
pub fn verify_chained_multi_ext<T: Dyadic>(
    out_claims: &[EvalClaim<E2>],
    n_vars: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    if proof.revealed.len() != (1usize << n_vars) {
        return Err(CastError::LengthMismatch);
    }

    crate::profile::timed("sub.vfy.tie.validate", || {
        validate_reveal_records(&proof.revealed, frac_bits)
    })?;
    crate::profile::timed("sub.vfy.tie.absorb", || {
        absorb_cast_frac(transcript, frac_bits);
        absorb_revealed(transcript, &proof.revealed);
        // Mirror of the prover's squeeze: same transcript state, same point.
        absorb_claims_ext(transcript, out_claims);
    });
    let rho = post_reveal_point(transcript, n_vars);

    let n = proof.revealed.len();
    // Each out-claim is CHECKED against the revealed output at its own point ...
    let points: Vec<Vec<E2>> = out_claims.iter().map(|c| c.point.clone()).collect();
    let out_vals = crate::profile::timed("sub.vfy.tie.eval_out", || {
        crate::sumcheck_ext::eval_base_at_ext_multi_from(
            n,
            |i| proof.revealed[i].2.to_field::<Goldilocks>(),
            &points,
        )
    });
    for (c, out_v) in out_claims.iter().zip(out_vals) {
        if out_v != c.value {
            return Err(CastError::RoundingViolation { index: usize::MAX });
        }
    }
    // ... and all of them are discharged by ONE input claim at ρ.
    let wide_v = crate::profile::timed("sub.vfy.tie.eval_wide", || {
        crate::sumcheck_ext::eval_base_at_ext_from(
            n,
            |i| {
                let (s, m, _) = proof.revealed[i];
                wide::fixed_point_to_field::<Goldilocks>(s, m, frac_bits)
            },
            &rho,
        )
    });
    Ok(vec![EvalClaim { point: rho, value: wide_v }; out_claims.len()])
}

/// Verifier for `prove_fused_master_cast_ext`: checks the rounding reveal once,
/// then per slice checks each fp8-view claim against the revealed out MLE at ITS
/// OWN point, and returns ONE wide (master) claim per slice at the concat-space
/// point `[ρ ++ bits(s)]`, `ρ` squeezed after the reveal absorb.
pub fn verify_fused_master_cast_ext<T: Dyadic>(
    slice_claims: &[Vec<EvalClaim<E2>>],
    n_vars: usize,
    n_slices: usize,
    frac_bits: u32,
    transcript: &mut Transcript,
    proof: &CastProof<Goldilocks, T>,
) -> Result<Vec<EvalClaim<E2>>, CastError> {
    let slice_len = 1usize << n_vars;
    if proof.revealed.len() != n_slices * slice_len {
        return Err(CastError::LengthMismatch);
    }
    if slice_claims.len() != n_slices {
        return Err(CastError::LengthMismatch);
    }
    // The fused-master sibling of the same window. It shares
    // `validate_reveal_records` with `verify_chained_multi_ext` above precisely
    // because this is the twin a fix to one of these two has historically been
    // left out of.
    validate_reveal_records(&proof.revealed, frac_bits)?;
    absorb_cast_frac(transcript, frac_bits);
    absorb_revealed(transcript, &proof.revealed);
    // Mirror of the prover's squeeze: same transcript state, same point.
    for cl in slice_claims {
        absorb_claims_ext(transcript, cl);
    }
    let rho = post_reveal_point(transcript, n_vars);
    let s_bits = if n_slices <= 1 { 0 } else { (n_slices - 1).ilog2() as usize + 1 };
    let mut out = Vec::with_capacity(n_slices);
    for s in 0..n_slices {
        // SAME FUSION as `verify_chained_multi_ext` above, and here for the same
        // reason: `out_slice`/`wide_slice` were two full slice-width decodes,
        // each read only by the round-0 fold underneath them. This is the
        // FUSED-MASTER twin: the sibling that a fix to one of these two
        // functions has historically been left out of.
        let slice = &proof.revealed[s * slice_len..(s + 1) * slice_len];
        let out_src = |i: usize| slice[i].2.to_field::<Goldilocks>();
        let wide_src = |i: usize| {
            let (sg, m, _) = slice[i];
            wide::fixed_point_to_field::<Goldilocks>(sg, m, frac_bits)
        };
        for c in &slice_claims[s] {
            if c.point.len() != n_vars {
                return Err(CastError::LengthMismatch);
            }
            let out_v = crate::sumcheck_ext::eval_base_at_ext_from(slice_len, out_src, &c.point);
            if out_v != c.value {
                return Err(CastError::RoundingViolation { index: usize::MAX });
            }
        }
        let mut point = rho.clone();
        point.extend_from_slice(&slice_index_bits(s, s_bits));
        out.push(EvalClaim {
            point,
            value: crate::sumcheck_ext::eval_base_at_ext_from(slice_len, wide_src, &rho),
        });
    }
    Ok(out)
}

pub fn verify_rescale_chained_ext_at_scale<Tin: Dyadic, Tout: Dyadic>(
    out_claim: &EvalClaim<E2>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    proof: &RescaleProof<Goldilocks, Tin, Tout>,
) -> Result<EvalClaim<E2>, CastError> {
    if proof.scale_log2 != scale_log2 {
        return Err(CastError::RoundingViolation { index: usize::MAX });
    }
    verify_rescale_chained_ext::<Tin, Tout>(out_claim, n_vars, transcript, proof)
}

// ---------------------------------------------------------------------------
// THE TWO VERIFIERS THAT READ THE SCALE OFF THE PROOF: deliberately NOT `pub`.
//
// `verify_rescale_chained` is the verifier RT7 finding 2 caught taking the
// public pow2 scale from `proof.scale_log2` (the degenerate `x == x` binding).
// The fix was `*_at_scale` above plus DEMOTING these two to `pub(crate)` in
// `zkml-proto`, so no forgeable entry point remains reachable from outside the
// argument. That demotion is a soundness property, not a lint, and the crate
// boundary must not launder it: `pub` here would make the A2-forgeable verifier
// a PUBLIC entry point OF THE AUDITOR'S TCB, which is strictly worse than what
// it replaced. So the bodies live in a private module and only the
// `test-support` build re-exports them: same mechanism the crate already uses
// for `profile::forged_run_or_prover_refusal`, and the gates that call them
// (`cast::tests::rescale_chained_*`, `logup_float_cast`'s differential against
// "cast.rs's REAL predicate") keep working unchanged.
// ---------------------------------------------------------------------------
mod scale_from_proof {
    use super::*;

    /// UNBOUND form: **`pub(crate)` deliberately, mirroring
    /// [`verify_rescale_chained_ext`]: it must NOT regain an external caller.**
    /// The only in-crate uses are [`verify_rescale_chained_at_scale`] (after the
    /// comparison), this module's own tests, and `logup_float_cast`'s
    /// discharge-equivalence oracle (which compares the two discharges' verdicts on
    /// the SAME proof, so the scale cannot differ between them). Everything else
    /// must come through `_at_scale`: an unbound rescale is the A2 hole.
    pub fn verify_rescale_chained<F: PrimeField, Tin: Dyadic, Tout: Dyadic>(
        out_claim: &crate::matmul::EvalClaim<F>,
        n_vars: usize,
        transcript: &mut Transcript,
        proof: &RescaleProof<F, Tin, Tout>,
    ) -> Result<crate::matmul::EvalClaim<F>, CastError> {
        use ark_poly::{DenseMultilinearExtension, Polynomial};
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

        let out_field: Vec<F> = proof.revealed.iter().map(|(_, o)| o.to_field::<F>()).collect();
        let out_recomputed =
            DenseMultilinearExtension::from_evaluations_vec(n_vars, out_field).evaluate(&out_claim.point);
        if out_recomputed != out_claim.value {
            return Err(CastError::RoundingViolation { index: usize::MAX });
        }
        let in_field: Vec<F> = proof.revealed.iter().map(|(i, _)| i.to_field::<F>()).collect();
        let in_value = DenseMultilinearExtension::from_evaluations_vec(n_vars, in_field).evaluate(&out_claim.point);
        Ok(crate::matmul::EvalClaim { point: out_claim.point.clone(), value: in_value })
    }

    pub fn verify_rescale_chained_ext<Tin: Dyadic, Tout: Dyadic>(
        out_claim: &EvalClaim<E2>,
        n_vars: usize,
        transcript: &mut Transcript,
        proof: &RescaleProof<Goldilocks, Tin, Tout>,
    ) -> Result<EvalClaim<E2>, CastError> {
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
        // Mirror of the prover's squeeze: same transcript state, same point.
        absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
        let rho = post_reveal_point(transcript, n_vars);
        let out_field: Vec<Goldilocks> = proof.revealed.iter().map(|(_, o)| o.to_field::<Goldilocks>()).collect();
        if eval_base_at_ext(&out_field, &out_claim.point) != out_claim.value {
            return Err(CastError::RoundingViolation { index: usize::MAX });
        }
        let in_field: Vec<Goldilocks> = proof.revealed.iter().map(|(i, _)| i.to_field::<Goldilocks>()).collect();
        let in_value = eval_base_at_ext(&in_field, &rho);
        Ok(EvalClaim { point: rho, value: in_value })
    }
}

#[cfg(not(any(test, feature = "test-support")))]
pub(crate) use scale_from_proof::{verify_rescale_chained, verify_rescale_chained_ext};
#[cfg(any(test, feature = "test-support"))]
pub use scale_from_proof::{verify_rescale_chained, verify_rescale_chained_ext};

// ---------------------------------------------------------------------------
// THE A2 SCALE BINDING, GATED FROM INSIDE THE TCB
// ---------------------------------------------------------------------------
