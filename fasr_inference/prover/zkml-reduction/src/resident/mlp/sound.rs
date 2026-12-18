use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::skel::v4port::Site as V4Site;
use crate::lookup::Table;
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::stark::mlp::base::silu_ref;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Log2 dims of an MLP half.
#[derive(Clone, Copy, Debug)]
pub struct MlpHalfDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// **THE GATE CAST**: the second half of the committed MLP-lookup discharge
/// ([`committed_mlp_lookup_on`]). `Some` exactly on that arm, in both directions.
///
/// `frac` is the WIDE gate buffer's own exponent, `mlp.gate` in the exponent
/// ledger. It is a proof field for the same reason [`MlpHalfProof::h_frac`] is:
/// the reduction reads it and the capture reads it, and nothing else forces the
/// two to agree. `resident::model::sound::validate_exponent_rows` holds it to
/// `mul(frac(operand), frac(Wgate))` by EQUALITY: the row that was already
/// there for the capture's copy, now applied to the proof's.
///
/// The cast's own DECLARED frac is `frac + gate_shift`, i.e. the exponent at
/// which the fp8 targets state the DESCALED pre-activation. That is the value
/// [`crate::cast::absorb_cast_frac`] binds, and it is derived on both sides from
/// this field and the (separately ledgered) input-edge shift: never handed.
pub struct GateCastProof {
    pub frac: u32,
    pub cast: reduce::CastReduceProof<Fp8>,
}

pub struct GateLogupProof {
    /// Ligero commitment to `silu`: the evaluation anchor. Absorbed before λ.
    pub silu_comm: LigeroCommitment,
    /// `silu` opened at the INCOMING claim's point. Verified against the
    /// incoming claim's own value, so it discharges it: no value crosses.
    pub silu_at_in: LigeroProofExt,
    /// `silu(pt_b)` and its opening. The one handed scalar in this record, and
    /// the opening is what binds it.
    pub silu_at_b: E,
    pub silu_at_b_proof: LigeroProofExt,
    pub logup: crate::committed_cast_logup::LogupInstVirtual,
}

pub struct HCommittedProof {
    /// One operand frac per block. PUBLIC and absorbed twice, by the two
    /// `rowscale` calls: the verifier CHECKS each against [`Self::exhibit`]
    /// rather than trusting it, and derives the tensor frac as their max.
    pub fracs: Vec<u32>,
    /// One element per block witnessing its frac's LOWER half: the index within
    /// the block, the sign, and the magnitude at `h_frac`. The verifier checks
    /// `operand_frac(mag) == fracs[b]`, which with Design L's upper bound is the
    /// equality `f_b = operand_frac(max_b)`.
    ///
    /// **This is the arm's whole disclosure**: one magnitude and one position
    /// per `block` elements, against the reveal arm's nine bytes per element.
    pub exhibit: Vec<(u32, bool, u64)>,

    pub odd: (u32, u32, bool, u64),
    /// The claim on `h` at the exhibited points, fused with the chain's own.
    pub exhibit_join: reduce::BatchClaimsProof,
    /// `h_op -> q·2^(F-f_b)`: the incoming operand claim divided by the public
    /// per-block residual, so what reaches Design L is a claim on the alphabet
    /// values themselves.
    pub down: reduce::RowscaleReduceProof,
    /// `h' -> h`: the same public per-block power, undone. The cast itself rides
    /// [`MlpHalfProof::h_cast`], which on this arm carries Design L instead of
    /// the blocked reveal: one field, one meaning, and the two arms cannot both
    /// be populated.
    pub up: reduce::RowscaleReduceProof,
}

pub struct MlpHalfProof {

    pub xc_rowscale_cert: Option<crate::rowscale_certify::RowScaleCertProof>,
    pub down: reduce::MatmulReduceProof,
    /// `Some` on the COMMITTED weight side, `None` on the VIRTUAL one (where the
    /// weight claim leaves this unit for the caller's fused master tie).
    pub down_open: Option<LigeroProofExt>,
    /// Fuse of the forward `h_op` claim with the caller's extras: the BACKWARD's
    /// `grad_Wdown = h_opᵀ·grad_out` contraction. See [`MlpFwdExtras::h_op`].
    pub h_op_join: Option<reduce::BatchClaimsProof>,
    /// **The operand-edge tie** ([`MlpHalfWitness::h_op`]): reduces the
    /// down-GEMM's `h_op` claim to a claim on the WIDE `h`. An existing argument
    /// at a new site: the same `cast_reduce` the `x3`/`out` bf16 hatches use,
    /// only to `Fp8`.
    pub h_cast: reduce::CastReduceProof<Fp8>,
    /// The frac `h_cast`'s revealed MAGNITUDES are stated at: the wide `h`'s own
    /// exponent. Bound by the exponent ledger's `mlp.h` row (NOT by
    /// `CAST_FRAC_TAG`, which since the per-tensor scale carries `h_op_frac`);
    /// validated as `mlp.h` by `resident::model::sound::validate_exponents`.
    pub h_frac: u32,
    /// The frac `h_cast` DECLARES: the per-tensor operand scale. Absorbed under
    /// [`crate::cast::CAST_BLOCK_TAG`] inside `cast_reduce_blocked`; validated by
    /// EQUALITY as `mlp.h_op` by `resident::model::sound::validate_exponents`, AND
    /// re-derived from the reveal inside `verify_chained_blocked_ext` itself.
    pub h_op_frac: u32,

    pub h_op_block: usize,
    /// **THE COMMITTED `mlp.h`**: see [`HCommittedProof`]. `Some` exactly when
    /// `committed_mlp_h_on()`, and then `h_cast` is the arm's Design L cast
    /// rather than the blocked reveal.
    pub h_committed: Option<HCommittedProof>,
    pub swiglu: reduce::HadamardReduceProof,
    /// Fuse of the forward `silu` claim with the caller's extra claims on the same
    /// buffer: `None` when there are none (see [`MlpFwdExtras`]).
    pub silu_join: Option<reduce::BatchClaimsProof>,
    pub lookup: reduce::LookupReduceProof,
    /// **THE COMMITTED MLP-LOOKUP DISCHARGE**: see [`GateCastProof`] and
    /// [`committed_mlp_lookup_on`]. `Some` exactly on that arm; both mismatches
    /// are refused, so the proof carries no flag the verifier trusts.
    pub gate_cast: Option<GateCastProof>,
    /// **VERSION 2 ONLY**: see [`GateLogupProof`]. `Some` exactly at version 2,
    /// and version 2 additionally requires `lookup`'s perm to be EMPTY: there is
    /// no gather permutation on this arm and a non-empty one would be a reveal
    /// the verifier never looks at.
    pub gate_logup: Option<GateLogupProof>,
    /// Fuse of the forward `gate` claim with the caller's extras.
    pub gate_join: Option<reduce::BatchClaimsProof>,
    /// Fuse of the forward `up` claim with the caller's extras.
    pub up_join: Option<reduce::BatchClaimsProof>,
    pub gate_mm: reduce::MatmulReduceProof,
    pub gate_open: Option<LigeroProofExt>,
    pub up_mm: reduce::MatmulReduceProof,
    pub up_open: Option<LigeroProofExt>,
    pub normed_batch: reduce::BatchClaimsProof,

    pub normed_cast: Option<reduce::CastReduceProof<Fp8>>,
    /// The frac `normed_cast`'s revealed MAGNITUDES are stated at: `normed`'s own
    /// exponent, `rowscale(frac(xc), frac(rf))`. Ledgered as `mlp.normed` and
    /// validated there by EQUALITY.
    pub normed_frac: u32,
    /// The frac `normed_cast` DECLARES: the input edge's per-tensor scale.
    /// Absorbed under `CAST_FRAC_TAG`; validated by EQUALITY as `mlp.normed_op`.
    pub normed_op_frac: u32,
    /// Fuse of the WIDE-`normed` claim (post-tie) with the caller's extras. `None`
    /// when the edge is off, because then `normed_batch` already fused them.
    pub normed_wide_join: Option<reduce::BatchClaimsProof>,

    pub normed_exhibit: Option<(u32, bool, u64)>,
    pub norm: reduce::RowscaleReduceProof,
    /// Fuse of the forward `xc` claim with the caller's extras.
    pub xc_join: Option<reduce::BatchClaimsProof>,
    pub cast: reduce::CastReduceProof<Bf16>,
    /// Total O(2ⁿ) bytes the two reveal-based steps move D→H.
    pub reveal_bytes: usize,
}

/// The verifier's view of [`MlpWeightSide`].
pub enum MlpWeightCommitments<'a> {
    Committed(&'a LigeroCommitment, &'a LigeroCommitment, &'a LigeroCommitment),
    Virtual,
}

/// Claims a caller has ALREADY raised on this half's FORWARD activations, to be
/// fused into the forward chain at the point it consumes each buffer.
///
/// This is where the training composition's two chains MEET. The backward spine
/// (`prove_mlp_bwd_adjoint_sound`) states five forward-activation claims and binds
/// none of them; handing them in here makes the forward reduction discharge the
/// RLC of {its own claim, the backward's}, so the backward is now differentiating
/// the buffer the forward chain reduces to the committed anchors.
///
/// Empty (the default) reproduces the inference chain's transcript EXACTLY: every
/// join is skipped, not batched with a one-element list (which would cost a
/// sum-check and change the transcript for no statement).
#[derive(Clone, Copy, Default)]
pub struct MlpFwdExtras<'a> {
    /// **THE COMMITTED ROW-SCALE LINK**, at
    /// `committed_rowscale::slot_mlp(l)`. Twin of
    /// [`crate::resident::attn::sound::AttnPublic::rowscale`]: it rides in the
    /// struct the MLP half is already handed so that no signature moves, and
    /// `resident::layer_sound::verify_layer_sound` DERIVES it from the attention
    /// link it was given (the two slots are adjacent by construction), so no
    /// layer index is threaded either. `None` = today's plaintext `mlp_rf`.
    pub rowscale: Option<crate::committed_rowscale::RowScaleRef<'a>>,
    pub xc: &'a [EvalClaim<E>],
    pub normed: &'a [EvalClaim<E>],
    pub gate: &'a [EvalClaim<E>],
    pub silu: &'a [EvalClaim<E>],
    pub up: &'a [EvalClaim<E>],
    /// **THE OPERAND-EDGE JOIN.** Claims on `h_op`: the fp8 left operand of the
    /// down-GEMM ([`MlpHalfWitness::h_op`]): raised by the BACKWARD's
    /// `grad_Wdown = h_opᵀ·grad_out` contraction.
    ///
    /// This one is not like its four siblings, which fuse a backward claim onto a
    /// buffer the forward would have claimed anyway. Here the join is the ONLY
    /// thing that makes the weight gradient a gradient of the PROVEN forward: the
    /// backward's `outer_reduce` raises a claim about whatever buffer it
    /// contracted, and fusing it into the RLC the forward's `matmul_reduce`
    /// already discharges is what pins that buffer to `h_op`. A prover that
    /// contracted the wide `h` states a claim the forward's `h_op` cannot satisfy,
    /// and the batch sum-check refuses it.
    ///
    /// It costs ZERO extra reveal: the alternative discharge, a second
    /// `cast_reduce_scaled` inside the backward, would duplicate the largest
    /// reveal in the half on the critical path of a training step.
    pub h_op: &'a [EvalClaim<E>],

    pub hide_activations: bool,
}

pub fn mlp_gate_hides(private: bool, acts: bool) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if MLP_GATE_OPEN_FOR_AB.with(|c| c.get()) {
        return false;
    }
    private && acts
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// **TEST-ONLY, THREAD-LOCAL**: force this family OPEN under the class, so
    /// an in-process A/B prices it alone
    /// (`redteam_acthide::mlp_gate_class_ab_at_the_gate_fixture_min_of_5`).
    /// Absent from a production build.
    pub static MLP_GATE_OPEN_FOR_AB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Everything a forward MLP half reduces to.
pub struct MlpHalfFwdClaims {
    /// The chain's output: the claim on the half's INPUT `x2`.
    pub x2: EvalClaim<E>,
    /// The three fp8 weight views. On the COMMITTED side they have already been
    /// opened inside this unit; on the VIRTUAL side they are the caller's
    /// `fwd_views`.
    pub wgate: EvalClaim<E>,
    pub wup: EvalClaim<E>,
    pub wdown: EvalClaim<E>,
}

/// Verifier side of `zkml_proto::resident::mlp::sound::join_extra`.
pub(crate) fn verify_join_extra(
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    verify_join_extra_at("batch", n_vars, base, extra, t, proof)
}

/// [`verify_join_extra`] at a named call site (C1a class A: q_join).
pub(crate) fn verify_join_extra_at(
    site: &str,
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    match (extra.is_empty(), proof) {
        (true, None) => Some(base),
        (false, Some(pr)) => {
            let mut cs = Vec::with_capacity(1 + extra.len());
            cs.push(base);
            cs.extend_from_slice(extra);
            reduce::verify_batch_claims_at(site, n_vars, &cs, t, pr)
        }
        _ => None,
    }
}

/// [`verify_join_extra`] for `zkml_proto::resident::mlp::sound`'s FIAT-SHAMIR
/// gate, which drives a `GpuPipeline` and therefore cannot live in this crate.
///
/// **Absent from every non-test build.** `test-support` is enabled only by
/// `zkml-proto`'s `[dev-dependencies]`, so the auditor's production surface does
/// not grow by one symbol: which is the point. Promoting `verify_join_extra`
/// itself to `pub` would have been a real (if small) enlargement of the TCB's
/// public API for a test's convenience, and the crate already carries the
/// mechanism for not doing that.
#[cfg(feature = "test-support")]
pub fn verify_join_extra_for_test(
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    verify_join_extra(n_vars, base, extra, t, proof)
}

/// One bin per fp8 code: the SiLU table's length on the sound inference path.
pub const SILU_TABLE_LEN: usize = 256;

/// The VALUE-ORDERED rank of an fp8 value: the SiLU table's bin index.
///
/// e4m3 is sign-magnitude, so `(exp << 3) | mantissa` is already ascending in
/// magnitude (subnormals `0..7` then the normals); the negatives are that order
/// reversed, below the positives. Order-preserving by construction, which is
/// what makes the whole index map monotone.
pub fn fp8_rank(q: Fp8) -> usize {
    let code = ((q.exp as usize) << 3) | (q.mantissa as usize); // 0..=127
    debug_assert!(code < 128, "non-canonical Fp8 {q:?}");
    if q.sign {
        127 - code
    } else {
        128 + code
    }
}

/// Inverse of [`fp8_rank`]: the fp8 value bin `i` stands for. This is the
/// abscissa the public table's entry `i` is SiLU evaluated at.
pub fn fp8_of_rank(i: usize) -> Fp8 {
    assert!(i < SILU_TABLE_LEN, "fp8 rank out of range");
    let (sign, code) = if i < 128 { (1u32, (127 - i) as u32) } else { (0u32, (i - 128) as u32) };
    <Fp8 as crate::dyadic::Dyadic>::from_bits((sign << 7) | code)
}

pub fn silu_index(v: B, gate_frac: u32, gate_shift: i64) -> usize {
    // CLAMPED, and that is a hardening not a rounding: `gate_shift` reaches here
    // from a prover-produced capture, and every exponent in the format lives in
    // ±16 or so. The map this replaced multiplied by `wide::pow2(-σ as i32)`,
    // which ASSERTS `|e| < 1024`: i.e. a capture carrying a wild σ PANICKED the
    // verifier before the ledger could refuse it. Clamping keeps the map total;
    // the clamped value saturates the alphabet, and the `mlp.normed*` rows refuse
    // the σ regardless.
    // `saturating_add` before the clamp: `gate_shift` is an `i64` off a capture,
    // and `gate_frac as i64 + i64::MIN` overflows the ADDITION before the clamp
    // ever sees it (a debug-build panic, i.e. the same verifier abort by another
    // route).
    let exp2 = -(gate_frac as i64).saturating_add(gate_shift).clamp(-4096, 4096);
    // …and the same for `gate_frac`, which `decompose_exact_dyadic` feeds to the
    // same `pow2`. Past the mantissa budget nothing decomposes anyway, so this
    // costs an honest run nothing.
    let decoded = (gate_frac <= crate::scale::MANTISSA_BITS)
        .then(|| crate::wide::decompose_exact_dyadic(v, gate_frac, crate::scale::MANTISSA_BITS))
        .flatten();
    match decoded {
        Some((sign, mag)) => fp8_rank(Fp8::quantize_dyadic(sign, mag, exp2 as i32)),
        // NOT an exact dyadic at the declared `gate_frac`, or past the 62-bit
        // mantissa budget. Two different situations, and the second is the only
        // one the word "saturate" is honest about:
        //
        //  * an exact dyadic too WIDE for the budget: a real value, off the top
        //    of the alphabet, and `scaled`'s centred sign IS its sign, so
        //    saturating that way is monotone and right;
        //  * something that is not a dyadic at `gate_frac` at all: a prover
        //    fabrication, which HAS no real value, so its "sign" is a scrambled
        //    residue and no monotonicity claim is being made about it. What is
        //    required of it is only that the map be TOTAL and DETERMINISTIC (a
        //    verifier may not panic on a hostile table, and the entry still has
        //    to satisfy `check_table_spec` against whatever bin it lands in).
        //
        // The sign is read off `v·2^gate_frac`, the quantity `decompose` itself
        // looked at: NOT off the raw `v`, which for a fractional element is
        // unrelated to its sign (`wide::is_centered_nonnegative`'s own warning),
        // and which made the FIRST case pick the wrong end.
        None => {
            let scaled = v * crate::wide::pow2::<B>(gate_frac.min(crate::scale::MANTISSA_BITS) as i32);
            if crate::wide::is_centered_nonnegative(scaled) {
                SILU_TABLE_LEN - 1
            } else {
                0
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiluIndexSpec {
    pub gate_frac: u32,
    pub gate_shift: i64,
}

pub fn silu_spec_of(silu_table: &[B], idx: SiluIndexSpec) -> impl Fn(B) -> B + '_ {
    assert_eq!(silu_table.len(), SILU_TABLE_LEN, "the SiLU table has one entry per fp8 bin");
    move |v: B| silu_table[silu_index(v, idx.gate_frac, idx.gate_shift)]
}

pub fn silu_public_table<T: crate::dyadic::Dyadic>() -> Vec<B> {
    (0..SILU_TABLE_LEN)
        .map(|i| T::quantize(silu_ref(fp8_of_rank(i).dequantize())).to_field::<B>())
        .collect()
}

/// [`silu_spec_of`] over the table this crate RECOMPUTES ([`silu_public_table`])
/// rather than over a supplied array: the verifier-side constructor for the
/// real path. A prover who tampers with one entry of the table its forward
/// gathered from produces a witness table that misses this spec, and
/// `check_table_spec` rejects.
pub fn silu_spec_public<T: crate::dyadic::Dyadic>(idx: SiluIndexSpec) -> impl Fn(B) -> B {
    let table = silu_public_table::<T>();
    move |v: B| table[silu_index(v, idx.gate_frac, idx.gate_shift)]
}

pub fn silu_prime_public_table<T: crate::dyadic::Dyadic>() -> Vec<B> {
    (0..SILU_TABLE_LEN)
        .map(|i| {
            T::quantize(crate::stark::train::ext::silu_prime_ref(fp8_of_rank(i).dequantize()))
                .to_field::<B>()
        })
        .collect()
}

pub fn silu_prime_spec_public<T: crate::dyadic::Dyadic>(idx: SiluIndexSpec) -> impl Fn(B) -> B {
    let table = silu_prime_public_table::<T>();
    move |v: B| table[silu_index(v, idx.gate_frac, idx.gate_shift)]
}

pub fn committed_mlp_h_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedMlpHOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_MLP_H") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_MLP_H={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CMLPH_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_mlp_h_on`]. RAII.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedMlpHOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedMlpHOverride {
    pub fn on(v: bool) -> Self {
        CommittedMlpHOverride(CMLPH_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub(crate) fn get() -> Option<bool> {
        CMLPH_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedMlpHOverride {
    fn drop(&mut self) {
        CMLPH_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **THE PUBLIC PER-BLOCK POWERS.** `2^(F - f_b)` for the pre-shift and its
/// inverse for the descale: one body, so the two `rowscale` calls and the
/// prover's own buffer build cannot drift.
///
/// `None` when any `f_b` exceeds `F`, which an honest prover cannot produce
/// (`operand_frac` is monotone and a block max cannot exceed the tensor max) and
/// a hostile one must not be able to turn into a panic.
pub fn block_shift_scales(fracs: &[u32], tensor_frac: u32, up: bool) -> Option<Vec<B>> {
    fracs
        .iter()
        .map(|&f| {
            if f > tensor_frac || tensor_frac - f >= 1024 {
                return None;
            }
            let d = (tensor_frac - f) as i32;
            Some(crate::wide::pow2::<B>(if up { d } else { -d }))
        })
        .collect()
}

pub fn committed_mlp_lookup_version() -> u32 {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedMlpLookupOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_MLP_LOOKUP") {
        Err(_) => 0,
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "1" => 1,
            "2" => 2,
            other => panic!(
                "ZKML_COMMITTED_MLP_LOOKUP={other:?} is not a known MLP-lookup protocol version \
                 (expected 0, 1 or 2)"
            ),
        },
    }
}

/// Does this process run the DERIVED gather table at all? True at versions 1 and
/// 2, which is the clause the forward and the gate cast branch on.
pub fn committed_mlp_lookup_on() -> bool {
    committed_mlp_lookup_version() >= 1
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CMLPLK_OVERRIDE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_mlp_lookup_version`].
/// RAII. Thread-local and not `set_var` for the reason
/// [`crate::committed_requant::CommittedRequantOverride`] gives: the suite runs
/// in parallel and an environment mutation is process-global.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedMlpLookupOverride(Option<u32>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedMlpLookupOverride {
    pub fn on(v: u32) -> Self {
        CommittedMlpLookupOverride(CMLPLK_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub(crate) fn get() -> Option<u32> {
        CMLPLK_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedMlpLookupOverride {
    fn drop(&mut self) {
        CMLPLK_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub fn public_gate_table(silu_out: &dyn Fn(B) -> B, gate_shift: i64) -> Option<Table<B>> {
    let e = i32::try_from(gate_shift).ok()?;
    if e.abs() >= 1024 {
        return None;
    }
    let scale = crate::wide::pow2::<B>(e);
    let mut rows: Vec<(B, B)> = (0..SILU_TABLE_LEN)
        .map(|i| {
            let v = <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(fp8_of_rank(i));
            (v, silu_out(v * scale))
        })
        .collect();
    rows.sort_by(|a, b| {
        use ark_ff::PrimeField as _;
        a.0.into_bigint().cmp(&b.0.into_bigint())
    });
    // The ±0 pair, and any other collision a hostile alphabet could produce: one
    // row, and only if the spec agrees with itself on it.
    let mut inputs = Vec::with_capacity(SILU_TABLE_LEN);
    let mut outputs = Vec::with_capacity(SILU_TABLE_LEN);
    for (v, o) in rows {
        match inputs.last() {
            Some(&prev) if prev == v => {
                if *outputs.last()? != o {
                    return None;
                }
            }
            _ => {
                inputs.push(v);
                outputs.push(o);
            }
        }
    }
    Some(Table { inputs, outputs })
}

/// **THE COMMITTED LOOKUP, VERIFIER SIDE.** Discharges the incoming `silu`
/// claim and returns the `gate_q` claim at the LogUp's own point.
///
/// Transcript order, and every step of it is load-bearing:
///
/// 1. the `silu` commitment root: BEFORE λ, so the column is fixed before the
///    fold's challenge exists;
/// 2. the incoming claim (`absorb_claims_ext`, the same call the cast makes),
///    then its OPENING, checked against the claim's own value. Nothing crosses:
///    the verifier hands `pcs.verify_ext` the value it already holds, so a
///    prover cannot restate `silu` at that point;
/// 3. λ from GF(p²): base-field λ would make the fold a Schwartz–Zippel test
///    over GF(p) with error `|table|/p`;
/// 4. the LogUp, which squeezes `pt_b` itself and returns `w(pt_b)`;
/// 5. `silu(pt_b)`, opened against the SAME root;
/// 6. `gate_q(pt_b) = w(pt_b) − λ·silu(pt_b)`, DERIVED.
///
/// The two openings are at points squeezed on opposite sides of the LogUp, which
/// is the property that makes the multiset statement positional.
///
/// `hide` is [`MlpFwdExtras::hide_activations`]: the class of all three
/// commitments, DERIVED from the statement and never read off the proof (the
/// decoded commitments carry roots only). Each is committed at `n_vars +
/// helper_pad_vars(..)` and opened at the claim's point zero-extended.
pub fn verify_gate_logup(
    pcs: &LigeroPcs,
    table: &Table<B>,
    n_vars: usize,
    silu_claim: &EvalClaim<E>,
    t: &mut Transcript,
    gl: &GateLogupProof,
    hide: bool,
) -> Option<EvalClaim<E>> {
    use crate::committed_cast_logup::{helper_pad_vars, zero_extended};
    let _g = crate::profile::scope("vfy.mlp_logup");
    let e = helper_pad_vars(n_vars, pcs.queries, hide);
    let silu_comm = LigeroCommitment::with_hiding(gl.silu_comm.root, hide);
    pcs.absorb_commitment_root(&silu_comm, t);
    crate::cast::absorb_claims_ext(t, std::slice::from_ref(silu_claim));
    if !pcs.verify_ext(
        &silu_comm,
        &zero_extended(&silu_claim.point, e),
        silu_claim.value,
        &gl.silu_at_in,
        n_vars + e,
        t,
    ) {
        return None;
    }
    let lambda = crate::goldilocks::challenge_goldilocks2(t);
    let folded = fold_gate_table(table, lambda);
    let (pt_b, w_b) = crate::committed_cast_logup::verify_logup_virtual_ext_hiding(
        &folded, n_vars, pcs, t, &gl.logup, hide,
    )?;
    if !pcs.verify_ext(&silu_comm, &zero_extended(&pt_b, e), gl.silu_at_b, &gl.silu_at_b_proof, n_vars + e, t) {
        return None;
    }
    Some(EvalClaim { point: pt_b, value: w_b - lambda * gl.silu_at_b })
}

/// The λ-fold of the derived table: ONE body, so the prover's witness fold and
/// the verifier's table fold cannot drift.
pub fn fold_gate_table(table: &Table<B>, lambda: E) -> Vec<E> {
    table
        .inputs
        .iter()
        .zip(&table.outputs)
        .map(|(&a, &b)| crate::goldilocks::lift(a) + lambda * crate::goldilocks::lift(b))
        .collect()
}

/// The λ-fold of the WITNESS pair, the same body as [`fold_gate_table`] applied
/// pointwise. Prover-side; kept here so the two folds sit together.
pub fn fold_gate_witness(gate_q: &[B], silu: &[B], lambda: E) -> Vec<E> {
    gate_q
        .iter()
        .zip(silu)
        .map(|(&a, &b)| crate::goldilocks::lift(a) + lambda * crate::goldilocks::lift(b))
        .collect()
}

/// **THE COMMITTED `mlp.h`, VERIFIER SIDE**: see [`HCommittedProof`].
///
/// Order, and each step is load-bearing:
///
/// 1. `fracs` and `exhibit` are shape-checked, then **`f_b` is CHECKED, not
///    read**: `operand_frac(mag_b) == fracs[b]` for the exhibited element. With
///    Design L's `|w| < T` over the whole pre-shifted buffer that is exactly
///    `f_b = operand_frac(max_b)`.
/// 2. `tensor_frac` is DERIVED as `max_b f_b` and compared with the ledgered
///    `h_op_frac`: the `mlp.h_op` row's recomputation, off public data instead
///    of off a reveal.
/// 3. `h_op -> q` by the public per-block residual, Design L, then `h' -> h`.
/// 4. the exhibited elements are turned into claims on `h` at their own BINARY
///    points, with PUBLIC values `±mag·2^-h_frac`, and fused with the chain's
///    claim. Without this the exhibit would be a number the prover asserts about
///    a buffer nothing ties it to.
///
/// The fuse comes LAST so that the points it evaluates at are fixed before the
/// batching challenge is squeezed.
#[allow(clippy::too_many_arguments)]
pub fn verify_committed_h(
    h_op_claim: &EvalClaim<E>,
    n_vars: usize,
    h_frac: u32,
    tensor_frac: u32,
    block: usize,
    t: &mut Transcript,
    hc: &HCommittedProof,
    cast: &reduce::CastReduceProof<Fp8>,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.mlp_h_committed");
    if block == 0 || !block.is_power_of_two() || h_frac > reduce::FRAC_DOMAIN_MAX {
        return None;
    }
    let n = 1usize << n_vars;
    if block > n {
        return None;
    }
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let nblocks = 1usize << nr;
    if hc.fracs.len() != nblocks || hc.exhibit.len() != nblocks {
        return None;
    }
    // (1) EVERY block frac is checked against its own exhibited element, and the
    //     index is range-checked so the binary point below is inside the block.
    for (b, (&f, &(idx, _, mag))) in hc.fracs.iter().zip(&hc.exhibit).enumerate() {
        if idx as usize >= block {
            return None;
        }
        if !crate::cast::magnitude_in_budget::<B>(mag) {
            return None;
        }
        if f != crate::scale::operand_frac::<Fp8>(mag) {
            return None;
        }
        let _ = b;
    }
    // (2) the tensor frac is the MAX of the block fracs: derived, then held to
    //     the ledgered value the rest of the chain uses.
    if tensor_frac != hc.fracs.iter().copied().max().unwrap_or(0) {
        return None;
    }
    // (3) the three reductions.
    let down_scale = block_shift_scales(&hc.fracs, tensor_frac, false)?;
    let q_claim = reduce::verify_rowscale_reduce(&down_scale, nr, nc, h_op_claim, t, &hc.down)?;
    // Design L, at the SINGLE scalar `tensor_frac`. `CommittedEligible` plus the
    // `Some(committed)` arm inside is what refuses a reveal here: this arm may
    // not silently fall back to publishing `h`.
    if cast.committed.is_none() || !cast.cast.revealed.is_empty() {
        return None;
    }
    let hp_claim = reduce::verify_cast_reduce_scaled::<Fp8>(
        reduce::CastSite::CommittedEligible,
        &q_claim,
        n_vars,
        h_frac,
        tensor_frac,
        t,
        cast,
    )?;
    let up_scale = block_shift_scales(&hc.fracs, tensor_frac, true)?;
    let h_claim = reduce::verify_rowscale_reduce(&up_scale, nr, nc, &hp_claim, t, &hc.up)?;
    // (4) the exhibit, tied to `h` at its own binary points, and the ODD witness
    //     the exponent ledger's `mlp.h` row reads. Both are range-checked here so
    //     the binary points below are inside the buffer; whether the odd one is
    //     actually odd is `check_tightened_tz`'s question, not this argument's.
    let (ob, oi, osign, omag) = hc.odd;
    if oi as usize >= block || ob as usize >= nblocks || !crate::cast::magnitude_in_budget::<B>(omag)
    {
        return None;
    }
    let mut claims = Vec::with_capacity(2 + nblocks);
    claims.push(h_claim);
    claims.extend(exhibit_claims(&hc.exhibit, nr, nc, h_frac)?);
    claims.push(exhibit_claim_at(ob as usize, oi, osign, omag, nr, nc, h_frac));
    reduce::verify_batch_claims(n_vars, &claims, t, &hc.exhibit_join)
}

/// **`mlp.h` AT STATEMENT VERSION 3, VERIFIER SIDE: OPTION (c)** (spec 10.18).
///
/// The exact cast runs over `h` itself at each block's own frac (the staged
/// layer's `H` unit), so there is no row-scale reduction, no pre-shift and no
/// odd witness: those fields must hold the canonical stub. The block fracs are
/// the P2 `hfracs` of the layer statement; each is held to its exhibit
/// (`operand_frac(m_b) = f_b`, `m_b` in budget) and the tensor frac to their
/// max. The exhibits join the cast's claim on `h` (rule (c9)).
#[allow(clippy::too_many_arguments)]
pub fn verify_option_c_h(
    h_op_claim: &EvalClaim<E>,
    n_vars: usize,
    h_frac: u32,
    tensor_frac: u32,
    block: usize,
    t: &mut Transcript,
    hc: &HCommittedProof,
    cast: &reduce::CastReduceProof<Fp8>,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.mlp_h_option_c");
    if block == 0 || !block.is_power_of_two() || h_frac > reduce::FRAC_DOMAIN_MAX {
        return None;
    }
    let n = 1usize << n_vars;
    if block > n {
        return None;
    }
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let nblocks = 1usize << nr;
    if hc.fracs.len() != nblocks || hc.exhibit.len() != nblocks {
        return None;
    }
    // The canonical stub: nothing else rides in the dropped fields.
    if hc.odd != (0, 0, false, 0) || !hc.down.is_stub() || !hc.up.is_stub() || !cast.is_skipped() {
        return None;
    }
    // The statement's `hfracs` are the proof's (P2 bound them already).
    if crate::skel::full::stmt_hfracs().as_deref() != Some(hc.fracs.as_slice()) {
        return None;
    }
    for (&f, &(idx, _, mag)) in hc.fracs.iter().zip(&hc.exhibit) {
        if idx as usize >= block || !crate::cast::magnitude_in_budget::<B>(mag) {
            return None;
        }
        if f != crate::scale::operand_frac::<Fp8>(mag) {
            return None;
        }
    }
    if tensor_frac != hc.fracs.iter().copied().max().unwrap_or(0) {
        return None;
    }
    let c6 = crate::skel::full::v_cast(
        zkml_verifier::fasr_next::cast_kind::H,
        0,
        h_op_claim,
        n_vars,
        tensor_frac,
        t,
    )?;
    let mut claims = Vec::with_capacity(1 + nblocks);
    claims.push(c6);
    claims.extend(exhibit_claims(&hc.exhibit, nr, nc, h_frac)?);
    reduce::verify_batch_claims(n_vars, &claims, t, &hc.exhibit_join)
}

/// `mlp.h` at statement version 4, form B1 (spec 11.3 (e)): the layer's `H`
/// unit takes the operand claim; the stub carries no `hfracs` and no exhibits.
fn verify_b1_h(
    h_op_claim: &EvalClaim<E>,
    n_vars: usize,
    hc: &HCommittedProof,
    cast: &reduce::CastReduceProof<Fp8>,
    t: &mut Transcript,
) -> Option<EvalClaim<E>> {
    if !b1_stub_ok(hc, cast) {
        return crate::skel::v4port::named(NAME_B1_STUB);
    }
    crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::H, 0, h_op_claim, n_vars, t)
}

pub(crate) const NAME_B1_STUB: &str = "mlp.h B1 stub carries a nonzero field";

/// The B1 stub binds every byte it carries: each field empty or zero.
pub(crate) fn b1_stub_ok(hc: &HCommittedProof, cast: &reduce::CastReduceProof<Fp8>) -> bool {
    use ark_ff::Zero;
    hc.fracs.is_empty()
        && hc.exhibit.is_empty()
        && hc.odd == (0, 0, false, 0)
        && hc.exhibit_join.sumcheck.round_polys.is_empty()
        && hc.exhibit_join.f_final.is_zero()
        && hc.exhibit_join.masked.is_none()
        && hc.down.is_stub()
        && hc.down.masked.is_none()
        && hc.up.is_stub()
        && hc.up.masked.is_none()
        && cast.is_skipped()
}

pub fn committed_blocked_operand_frac(fracs: &[u32], tensor_frac: u32) -> u32 {
    let spread = fracs.iter().map(|&f| tensor_frac.saturating_sub(f)).max().unwrap_or(0);
    spread + (-crate::committed_cast_lean::K_MIN) as u32
}

/// **DOES THIS SITE RUN THE COMMITTED `mlp.h`?** [`committed_mlp_h_on`] AND the
/// cast discharge that arm is built on.
///
/// Both clauses, in one body, because they are not independent: the arm hands its
/// pre-shifted column to `cast_reduce_scaled` at [`reduce::CastSite::
/// CommittedEligible`], and when [`reduce::committed_cast_discharge`] says no ,
/// `ZKML_COMMITTED_CAST` unset, or the site below `COMMITTED_CAST_MIN_VARS`, or a
/// frac outside Design L's window: that call FALLS BACK TO THE REVEAL. The
/// result was a proof carrying `h_committed` AND a full 256-element reveal, which
/// [`verify_committed_h`]'s own `cast.committed.is_none()` guard then refuses.
/// Fail-closed, but it burns a whole run to find out, and it is why
/// `ZKML_COMMITTED_MLP_H=1` alone never reached the whole-model path.
///
/// Prover and verifier call THIS, so the arms cannot disagree.
pub fn committed_h_arm(n_vars: usize, h_op_frac: u32) -> bool {
    crate::skel::option_c_on()
        || committed_mlp_h_on()
        && reduce::committed_cast_discharge::<Fp8>(
            reduce::CastSite::CommittedEligible,
            n_vars,
            h_op_frac,
        )
}

pub fn committed_normed_arm() -> bool {
    // Version 4 has no reveal arm: `operand_f` is the format read (spec 10.18).
    crate::cast::committed_cast_version() >= 2 || crate::skel::silu_swap_on()
}

/// The tag both MLP forwards use for the SwiGLU product's budget diagnostics, so
/// a `[FRACBUF]` line, a budget panic and [`committed_h_refusal`] all name the
/// same buffer. Re-exported from the prover crate under its old path.
pub const H_SITE: &str = "mlp h (silu⊙up)  [operand edge]";

pub fn committed_h_refusal(layer: Option<usize>, n_vars: usize, h_op_frac: u32) -> Option<String> {
    if !committed_mlp_h_on() || committed_h_arm(n_vars, h_op_frac) {
        return None;
    }
    let where_ = match layer {
        Some(l) => format!(" at LAYER {l}"),
        None => String::new(),
    };
    Some(format!(
        "{H_SITE}{where_}: ZKML_COMMITTED_MLP_H=1 but the committed CAST discharge does not \
         fire at this site (n_vars {n_vars}, h_op_frac {h_op_frac}). `prove_committed_h` hands \
         its pre-shifted column to `CastSite::CommittedEligible`, which then falls back to the \
         REVEAL — the proof would carry `h_committed` and a full {}-element reveal at once, and \
         `verify_committed_h` refuses exactly that. Set ZKML_COMMITTED_CAST=1, and check \
         `cast::committed_cast_site`: n_vars must be >= {} and the target frac inside Design \
         L's window [{}, {}].",
        1usize << n_vars,
        crate::cast::committed_cast_min_vars(),
        crate::cast::COMMITTED_CAST_FRAC_MIN,
        crate::cast::COMMITTED_CAST_FRAC_MAX,
    ))
}

/// The exhibited elements as claims on `h`: a BINARY point per block and the
/// public value the exhibit asserts there.
///
/// The point layout is `[col vars || row vars]`, matching
/// `reduce::verify_rowscale_reduce`'s own split: the within-block index in the
/// low variables, the block index in the high ones. ONE definition, because a
/// second copy of an index-to-point map is a second protocol.
pub fn exhibit_claims(
    exhibit: &[(u32, bool, u64)],
    nr: usize,
    nc: usize,
    h_frac: u32,
) -> Option<Vec<EvalClaim<E>>> {
    Some(
        exhibit
            .iter()
            .enumerate()
            .map(|(b, &(idx, sign, mag))| exhibit_claim_at(b, idx, sign, mag, nr, nc, h_frac))
            .collect(),
    )
}

/// ONE exhibited element as a claim on `h`: the index-to-point map, and the only
/// copy of it. [`exhibit_claims`] is this over the per-block exhibit; the ODD
/// witness ([`HCommittedProof::odd`]) names its block explicitly and calls it
/// directly.
pub fn exhibit_claim_at(
    b: usize,
    idx: u32,
    sign: bool,
    mag: u64,
    nr: usize,
    nc: usize,
    h_frac: u32,
) -> EvalClaim<E> {
    let bit = |v: usize, i: usize| E::from(((v >> i) & 1) as u64);
    let point: Vec<E> =
        (0..nc).map(|i| bit(idx as usize, i)).chain((0..nr).map(|i| bit(b, i))).collect();
    let v = crate::wide::fixed_point_to_field::<B>(sign, mag, h_frac);
    EvalClaim { point, value: crate::goldilocks::lift(v) }
}

/// Is `table` the public SiLU table over the output format `T`? The check a
/// caller that keeps its own array should make before using it as a statement
/// parameter (`silu_spec_public` makes it unnecessary by construction).
pub fn silu_table_is_public_silu<T: crate::dyadic::Dyadic>(table: &[B]) -> bool {
    table == silu_public_table::<T>()
}

/// What a layer's SiLU table CONTENT was found to be, so a run can report: and
/// a deployment can REFUSE: a nonlinearity that is not the public one.
///
/// The lookup argument binds the gather to whatever table it is given; this is
/// the separate question of whether that table is SiLU. `Fp8`/`Bf16` mean the
/// array is byte-for-byte [`silu_public_table`], i.e. the verifier could have
/// (and, in [`silu_spec_public`], does) recompute it from the definition, so the
/// array is out of the statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiluContent {

    Fp8,
    /// The public SiLU table with bf16 outputs (`ZKML_SILU_BF16`).
    Bf16,
    /// Something else. A protocol fixture's hash-derived content is legitimately
    /// here; a REAL run reporting this is proving a nonlinearity nobody checked.
    Unchecked,
}

impl std::fmt::Display for SiluContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SiluContent::Fp8 => write!(f, "public SiLU (fp8 outputs), verifier-recomputable"),
            SiluContent::Bf16 => write!(f, "public SiLU (bf16 outputs), verifier-recomputable"),
            SiluContent::Unchecked => write!(f, "NOT the public SiLU — content unchecked"),
        }
    }
}

/// Classify a layer's SiLU table content: see [`SiluContent`].
pub fn silu_content_of(table: &[B]) -> SiluContent {
    if silu_table_is_public_silu::<Fp8>(table) {
        SiluContent::Fp8
    } else if silu_table_is_public_silu::<Bf16>(table) {
        SiluContent::Bf16
    } else {
        SiluContent::Unchecked
    }
}

pub fn out_cast_fracs(out_frac: u32, scale_shift: i64) -> (u32, u32) {
    let want = out_frac as i64 + scale_shift;
    let lift = if want < 0 { (-want) as u32 } else { 0 };
    (out_frac + lift, (want + lift as i64) as u32)
}

/// Verifier for [`prove_mlp_half_sound`]: mirrors every reduction, re-checks the
/// two reveals with the HOST verifiers, and opens all three weight claims.
///
/// `silu_out` is the PUBLIC pointwise SiLU spec: a STATEMENT parameter the
/// caller must build from public block constants, NEVER from anything read out
/// of the proof. `table` ships WITH the proof ([`silu_table_for`] /
/// [`table_from_witness`] derive it from the witness's own gate values), so
/// without this parameter nothing tied its outputs to any function of its
/// inputs, and a prover ran the whole half with `silu(·) ≡ 42` and verified
/// (gate `a5_forged_lookup_tables_reject`).
/// [`crate::stark::attn::ext::verify_lookup_chained_spec_ext`] is transcript-
/// identical to the unbound verifier it replaces, so no prover change is needed.
#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_half_sound(
    pcs: &LigeroPcs,
    w_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment), // gate, up, down
    rf: &[B],
    table: &Table<B>,
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MlpHalfProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<EvalClaim<E>> {
    verify_mlp_half_sound_general(
        pcs,
        &MlpWeightCommitments::Committed(w_c.0, w_c.1, w_c.2),
        rf,
        table,
        x2_frac,
        dims,
        out_claim,
        &MlpFwdExtras::default(),
        t,
        proof,
        silu_out,
    )
    .map(|c| c.x2)
}

#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_half_sound_general(
    pcs: &LigeroPcs,
    w_c: &MlpWeightCommitments<'_>,
    rf: &[B],
    table: &Table<B>,
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    extras: &MlpFwdExtras<'_>,
    t: &mut Transcript,
    proof: &MlpHalfProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<MlpHalfFwdClaims> {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);

    if extras.rowscale.is_none() && !crate::resident::attn::sound::row_scales_are_positive_dyadics(rf)
    {
        return None;
    }
    // THE SHAPE THE PROTOCOL VERSION DEMANDS, checked once and before the first
    // transcript operation. The inner dispatches below refuse their own
    // mismatches; this one closes version 0, whose arm never looks at
    // `gate_logup` at all.
    if proof.gate_logup.is_some() != (committed_mlp_lookup_version() >= 2) {
        return None;
    }

    let (h_op_claim, wdown_claim) = reduce::verify_matmul_reduce_w(V4Site::Down, None, ns, nf, nm, out_claim, t, &proof.down)?;
    match (w_c, &proof.down_open) {
        (MlpWeightCommitments::Committed(_, _, down_c), Some(o)) => {
            if !crate::skel::v4port::open(pcs, V4Site::Down, down_c, &wdown_claim.point, wdown_claim.value, o, nf + nm, t) {
                return None;
            }
        }
        (MlpWeightCommitments::Virtual, None) => {}
        _ => return None,
    }
    // MEET the caller's `h_op` claims (the backward's `grad_Wdown` contraction),
    // on the OPERAND side of the cast. `extras.h_op` is re-derived by the verifier
    // from its own replay of the backward, never read out of the proof.
    let h_op_claim =
        verify_join_extra(ns + nf, h_op_claim, extras.h_op, t, proof.h_op_join.as_ref())?;

    if proof.h_op_block != crate::scale::operand_block(1usize << (ns + nf)) {
        return None;
    }
    // THE DISCHARGE DISPATCH for the operand edge. Both mismatches refuse.
    // `committed_h_arm` and not `committed_mlp_h_on`: the arm is only reachable
    // where the cast discharge it is built on actually fires, and prover and
    // verifier read the same predicate so neither can be on the wrong branch.
    // CC-37 hook (MGLUE, refuse route): at exact 0xF6 the committed-h arm is the empty stub at all
    // 5 sites together, and a missing one is refused by the same name. Every other byte: no read.
    if let Err(name) = committed_h_arm_v6(
        crate::resident::reduce::masked_port::statement_byte(),
        proof.h_committed.as_ref(),
        &proof.h_cast,
    ) {
        return crate::skel::v4port::named(name);
    }
    let h_claim = match (&proof.h_committed, committed_h_arm(ns + nf, proof.h_op_frac)) {
        (Some(hc), _) if crate::skel::silu_swap_on() => verify_b1_h(&h_op_claim, ns + nf, hc, &proof.h_cast, t)?,
        // version 4 has no revealed h cast: a missing h_committed is refused here, by name
        (None, _) if crate::skel::silu_swap_on() => return crate::skel::v4port::named(NAME_B1_STUB),
        (Some(hc), true) if crate::skel::option_c_on() => verify_option_c_h(
            &h_op_claim, ns + nf, proof.h_frac, proof.h_op_frac, proof.h_op_block, t, hc,
            &proof.h_cast,
        )?,
        (Some(hc), true) => {
            verify_committed_h(&h_op_claim, ns + nf, proof.h_frac, proof.h_op_frac,
                proof.h_op_block, t, hc, &proof.h_cast)?
        }
        (None, false) => reduce::verify_cast_reduce_blocked::<Fp8>(
            &h_op_claim, ns + nf, proof.h_frac, proof.h_op_frac, proof.h_op_block, t,
            &proof.h_cast,
        )?,
        _ => return None,
    };
    let (silu_claim, up_claim) = reduce::verify_hadamard_reduce_at("swiglu", ns + nf, &h_claim, t, &proof.swiglu)?;
    let silu_claim =
        verify_join_extra(ns + nf, silu_claim, extras.silu, t, proof.silu_join.as_ref())?;
    // BINDS THE TABLE to its public spec (A5). Routed through the resident twin
    // (finding #6): `reduce::verify_lookup_reduce` used to be a bare passthrough
    // to the unbound `verify_lookup_chained_ext` AND production-dead, so it was a
    // loaded gun on the shelf. It now takes the spec, and this is its caller.
    // Transcript-identical: the spec check draws and absorbs nothing.
    // THE DISCHARGE DISPATCH for the lookup channel. Both mismatches refuse, so
    // the `Option` is a SHAPE the statement's protocol version demands and not a
    // flag the verifier is handed: the contract `verify_cast_reduce_scaled`'s
    // two-arm `match` states for the cast.
    let gate_claim = match (&proof.gate_cast, committed_mlp_lookup_on()) {
        // Version 4 (spec 11.2): no lookup and no anchor; the gate cast meets
        // `SILU_code` at `r_h` in the layer.
        _ if crate::skel::silu_swap_on() => {
            if proof.gate_cast.is_some() || proof.gate_logup.is_some() || !proof.lookup.lookup.perm.is_empty() {
                return None;
            }
            crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::GATE, 0, &silu_claim, ns + nf, t)?
        }
        (Some(gc), true) => {
            // `gate_shift` is the input operand edge's σ, the scale the SiLU
            // gather has to pay back because the nonlinearity cannot carry it
            // (`silu_index`'s doc). Both terms are already pinned by EQUALITY
            // rows: `mlp.normed` and `mlp.normed_op`: so this is DERIVED from
            // ledgered publics, exactly as `resident::layer_sound`'s out-cast
            // descale derives the same difference.
            if proof.normed_frac > reduce::FRAC_DOMAIN_MAX
                || proof.normed_op_frac > reduce::FRAC_DOMAIN_MAX
                || gc.frac > reduce::FRAC_DOMAIN_MAX
            {
                return None;
            }
            let sigma = if proof.normed_cast.is_some() {
                proof.normed_frac as i64 - proof.normed_op_frac as i64
            } else {
                0
            };
            let pub_table = public_gate_table(silu_out, sigma)?;

            if pub_table.inputs != table.inputs || pub_table.outputs != table.outputs {
                return None;
            }
            // The spec at a DESCALED abscissa: `silu_out` bins with `silu_index`,
            // which descales, and the table's inputs are already descaled.
            let scale = crate::wide::pow2::<B>(i32::try_from(sigma).ok()?);
            let descaled_spec = |v: B| silu_out(v * scale);
            // VERSION 2 replaces the perm reveal with the committed LogUp; the
            // spec check still runs, over the same derived table, because it is
            // the statement that says the table is SiLU and it costs 255 rows.
            let gq_claim = match (&proof.gate_logup, committed_mlp_lookup_version() >= 2) {
                (Some(gl), true) => {
                    if !crate::stark::attn::ext::check_table_spec(&pub_table, &descaled_spec) {
                        return None;
                    }
                    // NO GATHER PERMUTATION EXISTS on this arm. A non-empty one
                    // would be a reveal nothing looks at, so it is refused
                    // rather than ignored.
                    if !proof.lookup.lookup.perm.is_empty() {
                        return None;
                    }
                    verify_gate_logup(pcs, &pub_table, ns + nf, &silu_claim, t, gl, extras.hide_activations)?
                }
                (None, false) => reduce::verify_lookup_reduce(
                    &silu_claim, ns + nf, &pub_table, &descaled_spec, t, &proof.lookup,
                )?,
                _ => return None,
            };
            // `gate_q = fp8(gate·2^-σ)`: the wide buffer decodes at `gc.frac` and
            // the targets state the descaled value, so the cast's DECLARED frac ,
            // the one `absorb_cast_frac` binds: is `gc.frac + σ`. A frac the
            // shift pushes outside the domain is a refusal, never a panic.
            let target = u32::try_from(gc.frac as i64 + sigma).ok()?;
            reduce::verify_cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible,
                &gq_claim,
                ns + nf,
                gc.frac,
                target,
                t,
                &gc.cast,
            )?
        }
        (None, false) => {
            reduce::verify_lookup_reduce(&silu_claim, ns + nf, table, silu_out, t, &proof.lookup)?
        }
        _ => return None,
    };
    let gate_claim = verify_join_extra(ns + nf, gate_claim, extras.gate, t, proof.gate_join.as_ref())?;
    let up_claim = verify_join_extra(ns + nf, up_claim, extras.up, t, proof.up_join.as_ref())?;

    let (normed_a, wgate_claim) = reduce::verify_matmul_reduce_w(V4Site::Gate, None, ns, nm, nf, &gate_claim, t, &proof.gate_mm)?;
    match (w_c, &proof.gate_open) {
        (MlpWeightCommitments::Committed(gate_c, _, _), Some(o)) => {
            if !crate::skel::v4port::open(pcs, V4Site::Gate, gate_c, &wgate_claim.point, wgate_claim.value, o, nm + nf, t) {
                return None;
            }
        }
        (MlpWeightCommitments::Virtual, None) => {}
        _ => return None,
    }
    let (normed_b, wup_claim) = reduce::verify_matmul_reduce_w(V4Site::Up, None, ns, nm, nf, &up_claim, t, &proof.up_mm)?;
    match (w_c, &proof.up_open) {
        (MlpWeightCommitments::Committed(_, up_c, _), Some(o)) => {
            if !crate::skel::v4port::open(pcs, V4Site::Up, up_c, &wup_claim.point, wup_claim.value, o, nm + nf, t) {
                return None;
            }
        }
        (MlpWeightCommitments::Virtual, None) => {}
        _ => return None,
    }

    let mut normed_claims = vec![normed_a, normed_b];
    let edge_on = proof.normed_cast.is_some();
    if !edge_on {
        normed_claims.extend_from_slice(extras.normed);
    }
    let mut normed_claim =
        reduce::verify_batch_claims_at("normed_batch", ns + nm, &normed_claims, t, &proof.normed_batch)?;
    if let Some(nc) = &proof.normed_cast {

        let committed = committed_normed_arm();
        let site =
            if committed { reduce::CastSite::CommittedEligible } else { reduce::CastSite::RevealOnly };
        let v4 = crate::skel::silu_swap_on();
        normed_claim = if v4 {
            if !nc.is_skipped() {
                return None;
            }
            crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::NORMED, 0, &normed_claim, ns + nm, t)?
        } else {
            reduce::verify_cast_reduce_scaled::<Fp8>(
                site, &normed_claim, ns + nm, proof.normed_frac, proof.normed_op_frac, t, nc,
            )?
        };
        let mut wide_claims = vec![normed_claim.clone()];
        // CC-48 hook: every byte but exact 0xF6 keeps the exhibit arms (see `normed_exhibit_arm`);
        // at 0xF6 the exhibit must be ABSENT and a present one is refused by name.
        match normed_exhibit_arm(
            crate::resident::reduce::masked_port::statement_byte(),
            committed || v4,
            v4,
            proof.normed_exhibit,
            nc.committed.as_ref().map(|c| c.lean.exceptions.is_empty()),
        ) {
            NormedExhibitArm::Claim((idx, sign, mag)) => {
                if (idx as u64) >> (ns + nm) != 0 || !crate::cast::magnitude_in_budget::<B>(mag) {
                    return None;
                }
                wide_claims.push(exhibit_claim_at(0, idx, sign, mag, 0, ns + nm, proof.normed_frac));
            }
            NormedExhibitArm::NoClaim => {}
            NormedExhibitArm::RefuseLegacy => return None,
            NormedExhibitArm::RefuseV6(name) => return crate::skel::v4port::named(name),
        }
        wide_claims.extend_from_slice(extras.normed);
        // Exact 0xF6 has no exhibit (CC-48) and still runs the join: its port places count it.
        if wide_claims.len() > 1 || zkml_verifier::fasr_next::is_v6zk(crate::resident::reduce::masked_port::statement_byte()) {
            normed_claim = reduce::verify_batch_claims(
                ns + nm,
                &wide_claims,
                t,
                proof.normed_wide_join.as_ref()?,
            )?;
        } else if proof.normed_wide_join.is_some() {
            return None;
        }
    } else if proof.normed_wide_join.is_some() || proof.normed_exhibit.is_some() {
        return None;
    }
    let xc_claim = reduce::verify_rowscale_reduce_arm(
        rf,
        extras.rowscale,
        ns,
        nm,
        &normed_claim,
        t,
        &proof.norm,
    )?;

    let mut xc_extras: Vec<EvalClaim<E>> = Vec::with_capacity(1 + extras.xc.len());
    match (&proof.xc_rowscale_cert, crate::rowscale_certify::rowscale_cert_version() >= 1) {
        (Some(cert), true) => {
            let rms = crate::rowscale_certify::site_params(nm, x2_frac, rf)?;
            xc_extras.push(crate::rowscale_certify::verify_rowscale_certificate(
                &rms, rf, ns, t, cert,
            )?);
        }
        (None, false) => {}
        _ => return None,
    }
    xc_extras.extend_from_slice(extras.xc);
    let xc_claim = verify_join_extra(ns + nm, xc_claim, &xc_extras, t, proof.xc_join.as_ref())?;
    // The identity cast: skipped on the bf16 committed arm, the reveal otherwise.
    // Both directions are refused on a shape mismatch: a proof carrying a
    // reveal where the reader derived "skip" is a prover choosing its arm.
    let x2 = if xc_cast_skipped(ns + nm, x2_frac) {
        if !proof.cast.is_skipped() {
            return None;
        }
        xc_claim
    } else {
        reduce::verify_cast_reduce::<Bf16>(&xc_claim, ns + nm, x2_frac, t, &proof.cast)?
    };
    Some(MlpHalfFwdClaims { x2, wgate: wgate_claim, wup: wup_claim, wdown: wdown_claim })
}

pub fn xc_cast_skipped(n_vars: usize, x2_frac: u32) -> bool {
    // Version 4: `mlp.xc` is an identity with no `CastInst` (spec 11.3).
    crate::skel::silu_swap_on()
        || reduce::committed_cast_discharge::<Bf16>(reduce::CastSite::CommittedEligible, n_vars, x2_frac)
}

/// The version-4 dispatch of the h cast refuses a missing h_committed by name
/// before the reveal verifier can run (the arm sits after the b1 arm and before
/// the reveal arm). The include is inside the crate root (tcb_scan).
/// What the NORMED exhibit arm does (CC-48, exact `0xF6` hook).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NormedExhibitArm {
    /// Push the exhibit claim `(idx, sign, mag)`.
    Claim((u32, bool, u64)),
    /// No exhibit and no claim.
    NoClaim,
    /// Legacy refusal (every byte but `0xF6`): the shape matches no arm.
    RefuseLegacy,
    /// `0xF6` refusal by name: an exhibit is present (`v6_guards::check_normed_exhibit_absent`)
    /// or the committed cast lists exceptions (`v6_guards::check_normed_exceptions_empty`).
    RefuseV6(&'static str),
}

/// The key as a parameter, so the tests can run the failing controls of T-MX94-1.
///
/// Legacy arms, in their original order: the version-4 stub arm carries the exhibit with no
/// committed cast; the reveal arm carries none; the committed arm carries one and an EMPTY
/// exception list. The exhibit pins the max from BELOW and the empty list pins it from ABOVE
/// (`|w| < T = sat * 2^op_frac`): a listed element would be a second, unbounded witness of the max.
/// `exceptions_empty` is `None` when the cast has no committed form, else whether its list is empty.
fn normed_exhibit_arm_core(
    applies: &dyn Fn(u8) -> bool,
    stmt: u8,
    arm_on: bool,
    v4: bool,
    exhibit: Option<(u32, bool, u64)>,
    exceptions_empty: Option<bool>,
) -> NormedExhibitArm {
    if applies(stmt) {
        // At 0xF6 the fracs are F-1 constants, so no max has to be pinned from below: the legacy
        // `(true, None, _) => refuse` CONTRADICTS the absent exhibit and is skipped.
        // The legacy committed arm also required an EMPTY exception list (it pins the max from
        // above). A listed position is a clear value, so a non-empty list is refused by name.
        return match crate::fasr_next::v6_guards::check_normed_exhibit_absent(stmt, exhibit)
            .and_then(|()| crate::fasr_next::v6_guards::check_normed_exceptions_empty(stmt, exceptions_empty))
        {
            Ok(()) => NormedExhibitArm::NoClaim,
            Err(e) => NormedExhibitArm::RefuseV6(e.name),
        };
    }
    match (arm_on, exhibit, exceptions_empty) {
        (true, Some(x), None) if v4 => NormedExhibitArm::Claim(x),
        (false, None, _) => NormedExhibitArm::NoClaim,
        (true, Some(x), Some(true)) => NormedExhibitArm::Claim(x),
        _ => NormedExhibitArm::RefuseLegacy,
    }
}

/// CC-48: exact `0xF6` replaces the exhibit arms by the absent-exhibit guard; every other byte
/// keeps them unchanged.
fn normed_exhibit_arm(
    stmt: u8,
    arm_on: bool,
    v4: bool,
    exhibit: Option<(u32, bool, u64)>,
    exceptions_empty: Option<bool>,
) -> NormedExhibitArm {
    normed_exhibit_arm_core(&zkml_verifier::fasr_next::is_v6zk, stmt, arm_on, v4, exhibit, exceptions_empty)
}

/// CC-37 (MGLUE) at the committed-h dispatch: exact `0xF6` takes the REFUSE route. The arm must be
/// present and the empty stub at all 5 sites (`v6_guards::check_committed_h_arm`); a missing arm is
/// refused by the same name (P3-5). Every other byte returns `Ok(())` and reads nothing.
fn committed_h_arm_v6_core(
    applies: &dyn Fn(u8) -> bool,
    stmt: u8,
    hc: Option<&HCommittedProof>,
    cast: &reduce::CastReduceProof<Fp8>,
) -> Result<(), &'static str> {
    if !applies(stmt) {
        return Ok(());
    }
    let Some(hc) = hc else {
        return Err(crate::fasr_next::v6_guards::NAME_MGLUE_COMMITTED_H);
    };
    crate::fasr_next::v6_guards::check_committed_h_arm(stmt, hc, cast).map_err(|e| e.name)
}

fn committed_h_arm_v6(
    stmt: u8,
    hc: Option<&HCommittedProof>,
    cast: &reduce::CastReduceProof<Fp8>,
) -> Result<(), &'static str> {
    committed_h_arm_v6_core(&zkml_verifier::fasr_next::is_v6zk, stmt, hc, cast)
}
