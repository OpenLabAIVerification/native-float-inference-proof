use crate::matmul::EvalClaim;
use crate::pcs::PcsError;
use crate::sumcheck::SumcheckError;
use crate::transcript::Transcript;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;

#[derive(Clone, Debug)]
pub struct Table<F: PrimeField> {
    pub inputs: Vec<F>,
    pub outputs: Vec<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum LookupError {
    PermIndexOutOfRange,
    ValuesSumcheck(SumcheckError),
    ValuesFinalEvalMismatch,
    ValuesPcs(PcsError),
    OutputsSumcheck(SumcheckError),
    OutputsFinalEvalMismatch,
    OutputsPcs(PcsError),
    RhsMismatch,
}

/// **Bytes per index for a lookup table of `table_len` entries**: the fewest
/// that can hold `table_len - 1`, between 1 and 8.
///
/// The alphabet decides the width, and it is not always 256. The PUBLIC SiLU
/// tables are the 256-entry fp8 alphabet (`resident::mlp::sound::SILU_TABLE_LEN`)
/// and index in ONE byte, but the table the resident MLP actually gathers
/// against is `resident::mlp::sound::silu_table_for`'s: the DEDUPLICATED gate
/// values of that block: and `reveal_projection` prices its worst case at all
/// `s·d_ff` distinct. So the win is `8/width`: 8× at an fp8 alphabet, 4× at a
/// bf16 one, 2× at that worst case. Deriving the width instead of fixing it
/// takes whatever is available at each shape and never over-claims.
pub fn perm_index_bytes(table_len: usize) -> usize {
    let max = table_len.saturating_sub(1) as u64;
    let bits = (u64::BITS - max.leading_zeros()).max(1) as usize;
    bits.div_ceil(8).clamp(1, 8)
}

pub fn absorb_perm(t: &mut Transcript, perm: &[usize], table_len: usize) {
    t.absorb_u64s(&[table_len as u64]);
    t.absorb_indices_packed(perm, perm_index_bytes(table_len));
}

/// Bytes one packed index reveal puts in the Fiat-Shamir image, for the
/// accounting `LookupReduceProof::reveal_bytes` reports.
pub fn perm_reveal_bytes(n: usize, table_len: usize) -> usize {
    n * perm_index_bytes(table_len)
}

/// MLE evaluation at a point. `S`: prover and verifier must agree on it.
pub fn evaluate_mle<F: PrimeField>(mle: &DenseMultilinearExtension<F>, point: &[F]) -> F {
    use ark_poly::Polynomial;
    mle.evaluate(&point.to_vec())
}

#[derive(Clone, Debug)]
pub struct ChainedLookupProof {
    pub perm: Vec<usize>,
}

pub fn post_reveal_lookup_point_generic<F: PrimeField>(
    transcript: &mut Transcript,
    out_claim: &EvalClaim<F>,
    n_vars: usize,
) -> Vec<F> {
    transcript.absorb_field_elements(&out_claim.point);
    transcript.absorb_field_element(&out_claim.value);
    (0..n_vars).map(|_| transcript.challenge_field_element::<F>()).collect()
}

/// Verifier for `prove_chained`: range-checks perm, recomputes both vectors
/// from the public table + perm, checks the outputs-claim at the caller's
/// point, and returns the values-claim at the POST-REVEAL point.
pub fn verify_chained<F: PrimeField>(
    out_claim: &EvalClaim<F>,
    table: &Table<F>,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Result<EvalClaim<F>, LookupError> {
    if proof.perm.len() != (1usize << n_vars) {
        return Err(LookupError::PermIndexOutOfRange);
    }
    if proof.perm.iter().any(|&p| p >= table.inputs.len()) {
        return Err(LookupError::PermIndexOutOfRange);
    }
    absorb_perm(transcript, &proof.perm, table.inputs.len());
    let rho = post_reveal_lookup_point_generic(transcript, out_claim, n_vars);

    let outputs_recomp: Vec<F> = proof.perm.iter().map(|&p| table.outputs[p]).collect();
    let o_eval = evaluate_mle(&DenseMultilinearExtension::from_evaluations_vec(n_vars, outputs_recomp), &out_claim.point);
    if o_eval != out_claim.value {
        return Err(LookupError::OutputsFinalEvalMismatch);
    }
    let values_recomp: Vec<F> = proof.perm.iter().map(|&p| table.inputs[p]).collect();
    let v_value = evaluate_mle(&DenseMultilinearExtension::from_evaluations_vec(n_vars, values_recomp), &rho);
    Ok(EvalClaim { point: rho, value: v_value })
}
