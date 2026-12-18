use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, SumcheckError, SumcheckProof};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::{BigInteger, PrimeField};
use ark_poly::DenseMultilinearExtension;
use rayon::prelude::*;
use std::collections::HashMap;

pub use zkml_reduction::lookup::*;

/// A ReLU table over the centered-representation domain -range..=range
/// (non-negative v -> F::from(v); negative v -> -F::from(-v)), matching
/// the signed-integer-in-a-prime-field convention this prototype will
/// reuse for quantized values from M1 onward.
pub fn relu_table<F: PrimeField>(range: i64) -> Table<F> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for v in -range..=range {
        let f = if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };
        inputs.push(f);
        outputs.push(if v >= 0 { f } else { F::zero() });
    }
    Table { inputs, outputs }
}

/// A GELU table over the full FP8 alphabet, same construction as
/// `exp_table`: inputs are requantized to FP8 before the nonlinearity
/// (the pipeline's standard accumulate-wide/cast-back step), so 256
/// entries cover every possible input, and outputs are requantized FP8.
/// Uses the exact GELU (x * Phi(x) via erf) -- baked into the public
/// table at construction, so no runtime libm determinism concern.
pub fn gelu_table<F: PrimeField>() -> Table<F> {
    fn erf(x: f64) -> f64 {
        // Abramowitz & Stegun 7.1.26, |error| <= 1.5e-7 -- far below
        // FP8's output resolution, and deterministic given fixed f64 ops.
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
                * t
                * (-x * x).exp();
        sign * y
    }
    let mut inputs = Vec::with_capacity(256);
    let mut outputs = Vec::with_capacity(256);
    for sign in [false, true] {
        for exp in 0u8..=15 {
            for mantissa in 0u8..=7 {
                let fp8 = Fp8 { sign, exp, mantissa };
                let x = fp8.dequantize();
                let gelu = x * 0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2));
                inputs.push(fp8.to_field::<F>());
                outputs.push(Fp8::quantize(gelu).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// SiLU (x * sigmoid(x), a.k.a. swish) over the full FP8 alphabet --
/// the SwiGLU gate nonlinearity for Llama-family MLPs. Same
/// construction as `gelu_table`: inputs are the 256 FP8 values,
/// outputs are FP8-requantized.
pub fn silu_table<F: PrimeField>() -> Table<F> {
    let mut inputs = Vec::with_capacity(256);
    let mut outputs = Vec::with_capacity(256);
    for sign in [false, true] {
        for exp in 0u8..=15 {
            for mantissa in 0u8..=7 {
                let fp8 = Fp8 { sign, exp, mantissa };
                let x = fp8.dequantize();
                let silu = x / (1.0 + (-x).exp());
                inputs.push(fp8.to_field::<F>());
                outputs.push(Fp8::quantize(silu).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// GELU table for the mixed-precision (BF16-activation) pipeline: covers the
/// ENTIRE BF16 alphabet (2 signs x 255 exponents x 128 mantissas = 65280
/// entries), so any BF16 up-projection output is always present -- built once
/// and reused across every layer/step. Uses `gelu_new` (the tanh
/// approximation, HF GPT-2's default `activation_function`), matching
/// `python/fp8_sim.py`'s `gelu_new` exactly so the proven activation
/// reproduces the parity target. Outputs are requantized to BF16.
///
/// f64 handles extremes gracefully: for very large |x|, x^3 -> +-inf, the
/// tanh argument -> +-inf, tanh -> +-1, so gelu_new(x) -> x (x>0) or 0 (x<0);
/// no NaN, no clamping needed.
pub fn gelu_new_table<F: PrimeField>() -> Table<F> {
    fn gelu_new(x: f64) -> f64 {
        const C: f64 = 0.7978845608028654; // sqrt(2/pi)
        0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
    }
    let mut inputs = Vec::with_capacity(65280);
    let mut outputs = Vec::with_capacity(65280);
    for sign in [false, true] {
        for exp in 0u8..=254 {
            for mantissa in 0u8..=127 {
                let b = Bf16 { sign, exp, mantissa };
                let x = b.dequantize();
                inputs.push(b.to_field::<F>());
                outputs.push(Bf16::quantize(gelu_new(x)).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// SiLU (x * sigmoid(x)) over the ENTIRE BF16 alphabet, for the
/// mixed-precision Llama stream (SwiGLU gate on BF16 activations) --
/// same construction as `gelu_new_table`. f64 handles extremes: for
/// large |x|, sigmoid saturates to 1 (x>0) or 0 (x<0), so silu(x) -> x
/// or -0; no NaN, no clamping needed.
pub fn silu_bf16_table<F: PrimeField>() -> Table<F> {
    let mut inputs = Vec::with_capacity(65280);
    let mut outputs = Vec::with_capacity(65280);
    for sign in [false, true] {
        for exp in 0u8..=254 {
            for mantissa in 0u8..=127 {
                let b = Bf16 { sign, exp, mantissa };
                let x = b.dequantize();
                inputs.push(b.to_field::<F>());
                outputs.push(Bf16::quantize(x / (1.0 + (-x).exp())).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// Turn any of this module's PUBLIC table constructors into the pointwise spec a
/// verifier holds a proof-supplied table to. See [`silu_bf16_spec`] for the full
/// argument; this is the shared machinery.
fn spec_of_public_table<F: PrimeField>(table: Table<F>) -> impl Fn(F) -> F {
    let index = table_index(&table.inputs);
    move |v: F| {
        index
            .get(&v)
            .map(|&j| table.outputs[j])
            .unwrap_or_else(|| F::from(0xDEAD_BEEF_DEAD_BEEFu64))
    }
}

/// The public pointwise spec of [`gelu_table`]: the 256-entry fp8-alphabet
/// GELU of the legacy GPT-2-shaped block (`block::verify`, reachable from
/// `examples/transformer_demo.rs`). Finding #9's third site.
pub fn gelu_fp8_spec<F: PrimeField>() -> impl Fn(F) -> F {
    spec_of_public_table(gelu_table::<F>())
}

/// The public pointwise spec of [`silu_table`]: the 256-entry fp8-alphabet
/// SiLU of the legacy SwiGLU block (`block::verify_swiglu_mlp`).
pub fn silu_fp8_spec<F: PrimeField>() -> impl Fn(F) -> F {
    spec_of_public_table(silu_table::<F>())
}

pub fn silu_bf16_spec<F: PrimeField>() -> impl Fn(F) -> F {
    spec_of_public_table(silu_bf16_table::<F>())
}

/// **Does `table` implement its public pointwise `spec`?** The BN254-family twin
/// of `stark::attn::ext::check_table_spec` / `stark::mlp::base::check_table_spec`.
///
/// Two obligations, not three: equal non-zero lengths, and
/// `outputs[j] == spec(inputs[j])` for every j.
///
/// **Why the sortedness clause is absent, and why dropping it costs nothing.**
/// In the Goldilocks twins "inputs strictly increasing" is what makes the table a
/// FUNCTION: no duplicate input carrying two different outputs, the hole the
/// post-reveal point move in this module deliberately leaves open. Under a SPEC
/// that obligation is already discharged: every output is pinned to `spec` of its
/// own input, so two rows with the same input necessarily carry the same output.
/// Sortedness is the substitute you need when there is no spec, not an extra
/// check on top of one.
///
/// It has to be absent here, twice over. The legacy BF16-stream tables are built
/// in BIT-PATTERN order ([`silu_bf16_table`]: all the positives, then all the
/// negatives, whose canonical field representatives are `p - x` and therefore
/// huge), so they are not ascending; and `+0`/`-0` embed to the same field
/// element, so they are not even distinct. The honest production table fails
/// both stricter clauses and satisfies this one.
///
/// It does NOT constrain WHICH inputs are in the table, and does not need to: the
/// gathered values are chained onward to a committed anchor, so a table over a
/// wrong alphabet fails to gather them.
pub fn table_implements_spec<F: PrimeField>(table: &Table<F>, spec: &dyn Fn(F) -> F) -> bool {
    if table.inputs.is_empty() || table.inputs.len() != table.outputs.len() {
        return false;
    }
    table.inputs.iter().zip(&table.outputs).all(|(&i, &o)| spec(i) == o)
}

/// An exp table (for softmax) covering the *entire* FP8 alphabet -- 2 signs
/// x 16 exponents x 8 mantissas = 256 entries. Unlike zkLLM's zkAttn, which
/// needs shift-invariance/digit-decomposition tricks to bound an otherwise
/// unbounded floating-point domain, FP8's domain is already small enough
/// to tabulate exhaustively: there is no "out of range" input to worry
/// about, because every possible FP8 bit pattern is covered up front. The
/// output of exp() is itself requantized to FP8 (`Fp8::quantize`), so a
/// softmax's subsequent sum/normalize step consumes ordinary FP8 values --
/// this is the same table-swap the M0 doc comment anticipated: the lookup
/// *argument* itself (below) needed zero changes, only a new `Table`.
pub fn exp_table<F: PrimeField>() -> Table<F> {
    let mut inputs = Vec::with_capacity(256);
    let mut outputs = Vec::with_capacity(256);
    for sign in [false, true] {
        for exp in 0u8..=15 {
            for mantissa in 0u8..=7 {
                let fp8 = Fp8 { sign, exp, mantissa };
                inputs.push(fp8.to_field::<F>());
                outputs.push(Fp8::quantize(fp8.dequantize().exp()).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

fn powers<F: PrimeField>(base: F, n: usize) -> Vec<F> {
    let mut v = Vec::with_capacity(n);
    let mut cur = F::one();
    for _ in 0..n {
        v.push(cur);
        cur *= base;
    }
    v
}

#[derive(Clone, Debug)]
pub struct LookupProof<F: PrimeField> {
    pub perm: Vec<usize>,
    pub values_sumcheck: SumcheckProof<F>,
    pub values_final_eval: F,
    pub values_eval_proof: EvalProof<F>,
    pub outputs_sumcheck: SumcheckProof<F>,
    pub outputs_final_eval: F,
    pub outputs_eval_proof: EvalProof<F>,
}

fn find_in_table<F: PrimeField>(table_inputs: &[F], value: F) -> Option<usize> {
    table_inputs.iter().position(|t| *t == value)
}

/// O(1)-per-lookup index of a table's inputs, keyed by the field element.
/// Built once per `prove` call so computing `perm` is O(N) rather than
/// O(N * table_size) -- essential for the full 65k-entry BF16 GELU table.
/// Assumes distinct table inputs (true for all tables here); on a duplicate
/// input the first index wins, matching `find_in_table`'s `position`.
///
/// **The key is the ELEMENT, not `into_bigint().to_bytes_le()`.** That was a
/// heap-allocated `Vec<u8>` per table entry AND per probe: one malloc/free per
/// element on a 2^25-element gather, plus SipHash over a pointer-chased buffer.
/// `Fp`'s `Hash`/`Eq` are over the same canonical Montgomery limbs the bytes
/// were an encoding of, so the map is the same map and `perm` is unchanged
/// (`table_perm_is_unchanged_by_the_key_type`).
///
/// ponytail: still SipHash over a HashMap. The open-addressed multiply-shift
/// `LimbIndex` in `committed_cast_logup` is 10-20x this and is the upgrade path
/// if `arg.lookup_perm` ever shows up hot again: it needs a first-wins variant
/// (it is last-wins) and a key for multi-limb fields before it can move here.
fn table_index<F: PrimeField>(table_inputs: &[F]) -> HashMap<F, usize> {
    let mut map = HashMap::with_capacity(table_inputs.len());
    for (i, t) in table_inputs.iter().enumerate() {
        map.entry(*t).or_insert(i);
    }
    map
}

/// `values`/`outputs` length must be a power of two (`n_vars` variables).
/// Commitments may be matrix-shaped; openings use each commitment's own
/// row/column split. Both commitments are absorbed into the transcript
/// BEFORE the beta/gamma challenges are drawn -- without this, a prover
/// could pick the committed vectors adaptively after seeing the
/// challenges (the same Fiat-Shamir gap fixed earlier in matmul.rs and
/// reduce.rs; as originally written this argument only inherited its
/// binding from whatever happened to be absorbed earlier in a larger
/// composition).
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    outputs: &[F],
    table: &Table<F>,
    n_vars: usize,
    values_commitment: &MatrixCommitment<G>,
    outputs_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> LookupProof<F> {
    assert_eq!(values.len(), 1usize << n_vars);
    assert_eq!(outputs.len(), values.len());
    assert_eq!(n_vars, values_commitment.n_row + values_commitment.n_col);
    assert_eq!(n_vars, outputs_commitment.n_row + outputs_commitment.n_col);

    // The same gather `table_perm` is; it was transcribed by hand twice.
    let perm = table_perm(values, table);

    pcs::absorb_commitment(transcript, values_commitment);
    pcs::absorb_commitment(transcript, outputs_commitment);
    absorb_perm(transcript, &perm, table.inputs.len());

    let beta: F = transcript.challenge_field_element();
    let gamma: F = transcript.challenge_field_element();

    let beta_powers = powers(beta, values.len());
    let gamma_powers = powers(gamma, values.len());

    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
    let (_sum, values_sumcheck, v_point, values_final_eval, _beta_final) =
        sumcheck::prove(&values_mle, &beta_mle, transcript);
    let (v_check, values_eval_proof) =
        pcs::open(values, values_commitment.n_row, values_commitment.n_col, &v_point);
    debug_assert_eq!(v_check, values_final_eval);

    let outputs_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, outputs);
    let gamma_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, gamma_powers);
    let (_sum2, outputs_sumcheck, o_point, outputs_final_eval, _gamma_final) =
        sumcheck::prove(&outputs_mle, &gamma_mle, transcript);
    let (o_check, outputs_eval_proof) =
        pcs::open(outputs, outputs_commitment.n_row, outputs_commitment.n_col, &o_point);
    debug_assert_eq!(o_check, outputs_final_eval);

    LookupProof {
        perm,
        values_sumcheck,
        values_final_eval,
        values_eval_proof,
        outputs_sumcheck,
        outputs_final_eval,
        outputs_eval_proof,
    }
}

pub fn verify<G: CurveGroup>(
    values_commitment: &MatrixCommitment<G>,
    values_params: &PcsParams<G>,
    outputs_commitment: &MatrixCommitment<G>,
    outputs_params: &PcsParams<G>,
    table: &Table<G::ScalarField>,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &LookupProof<G::ScalarField>,
) -> Result<(), LookupError> {
    // RT8, `fix-one-grep-for-siblings`: the range check below was here and the
    // LENGTH check was not, so `powers(beta, proof.perm.len())` built an MLE of
    // the wrong size and ark panicked inside `from_evaluations_vec`: the
    // truncated-proof crash class. The `_ext` sibling
    // (`zkml_reduction::lookup::verify_chained`) has carried this exact guard
    // all along; this BN254-era arm never got it.
    if proof.perm.len() != (1usize << n_vars) {
        return Err(LookupError::PermIndexOutOfRange);
    }
    if proof.perm.iter().any(|&p| p >= table.inputs.len()) {
        return Err(LookupError::PermIndexOutOfRange);
    }

    pcs::absorb_commitment(transcript, values_commitment);
    pcs::absorb_commitment(transcript, outputs_commitment);
    absorb_perm(transcript, &proof.perm, table.inputs.len());
    let beta: G::ScalarField = transcript.challenge_field_element();
    let gamma: G::ScalarField = transcript.challenge_field_element();

    let beta_powers = powers(beta, proof.perm.len());
    let gamma_powers = powers(gamma, proof.perm.len());

    // Verifier-computable right-hand sides: public table + revealed perm.
    let rhs_values: G::ScalarField = proof
        .perm
        .iter()
        .zip(beta_powers.iter())
        .map(|(&p, w)| table.inputs[p] * w)
        .sum();
    let rhs_outputs: G::ScalarField = proof
        .perm
        .iter()
        .zip(gamma_powers.iter())
        .map(|(&p, w)| table.outputs[p] * w)
        .sum();

    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
    let (v_point, v_expected) =
        sumcheck::verify(rhs_values, n_vars, &proof.values_sumcheck, transcript).map_err(LookupError::ValuesSumcheck)?;
    let beta_at_point = evaluate_mle(&beta_mle, &v_point);
    if v_expected != proof.values_final_eval * beta_at_point {
        return Err(LookupError::ValuesFinalEvalMismatch);
    }
    pcs::verify(values_params, values_commitment, &v_point, proof.values_final_eval, &proof.values_eval_proof)
        .map_err(LookupError::ValuesPcs)?;

    // Same for outputs.
    let gamma_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, gamma_powers);
    let (o_point, o_expected) =
        sumcheck::verify(rhs_outputs, n_vars, &proof.outputs_sumcheck, transcript).map_err(LookupError::OutputsSumcheck)?;
    let gamma_at_point = evaluate_mle(&gamma_mle, &o_point);
    if o_expected != proof.outputs_final_eval * gamma_at_point {
        return Err(LookupError::OutputsFinalEvalMismatch);
    }
    pcs::verify(outputs_params, outputs_commitment, &o_point, proof.outputs_final_eval, &proof.outputs_eval_proof)
        .map_err(LookupError::OutputsPcs)?;

    Ok(())
}

use crate::matmul::EvalClaim;

pub fn table_perm<F: PrimeField>(values: &[F], table: &Table<F>) -> Vec<usize> {

    let _g = crate::profile::scope_cpu("arg.lookup_perm");
    let index = table_index(&table.inputs);
    values
        .par_iter()
        .map(|v| *index.get(v).expect("value not present in lookup table"))
        .collect()
}

/// Consume the outputs (silu) claim; return the values (gate) claim, at the
/// POST-REVEAL point (see the section comment above).
pub fn prove_chained<F: PrimeField>(
    values: &[F],
    outputs: &[F],
    table: &Table<F>,
    n_vars: usize,
    out_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedLookupProof) {
    assert_eq!(values.len(), 1usize << n_vars);
    assert_eq!(outputs.len(), values.len());
    assert_eq!(out_claim.point.len(), n_vars, "outputs claim arity mismatch");

    // The same gather `table_perm` is; it was transcribed by hand twice.
    let perm = table_perm(values, table);
    absorb_perm(transcript, &perm, table.inputs.len());
    let rho = post_reveal_lookup_point_generic(transcript, out_claim, n_vars);

    let outputs_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, outputs);
    debug_assert_eq!(evaluate_mle(&outputs_mle, &out_claim.point), out_claim.value, "outputs claim mismatch");
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let v_value = evaluate_mle(&values_mle, &rho);

    (EvalClaim { point: rho, value: v_value }, ChainedLookupProof { perm })
}
