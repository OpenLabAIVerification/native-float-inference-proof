use crate::goldilocks::Ext;
use crate::matmul::EvalClaim;
use crate::pcs::PcsError;
use crate::sumcheck::{self, Sumcheck3Proof, SumcheckError};
use crate::sumcheck_ext::{self, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use ark_ff::PrimeField;

#[derive(Debug, PartialEq, Eq)]
pub enum HadamardError {
    Sumcheck(SumcheckError),
    FinalEvalMismatch,
    APcs(PcsError),
    BPcs(PcsError),
    CPcs(PcsError),
}

/// eq(tau, r) = prod_i ( tau_i r_i + (1 - tau_i)(1 - r_i) ).
///
/// `S`: the prover builds the same tensor and the verifier evaluates this
/// closed form, so a divergence here is a divergence in the protocol: which is
/// why it is ONE body now, [`crate::goldilocks::eq_eval`], re-exported under the
/// old name. No call site and no transcript byte moves.
pub use crate::goldilocks::eq_eval as eq_at;

#[derive(Clone, Debug)]
pub struct ChainedHadamardProof<F: PrimeField> {
    pub sumcheck_proof: Sumcheck3Proof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
}

/// Verifier for `prove_chained`: returns the reduced (A, B) claims.
pub fn verify_chained<F: PrimeField>(
    c_claim: &EvalClaim<F>,
    num_vars: usize,
    transcript: &mut Transcript,
    proof: &ChainedHadamardProof<F>,
) -> Result<(EvalClaim<F>, EvalClaim<F>), HadamardError> {
    let (r, expected_final) = sumcheck::verify3(c_claim.value, num_vars, &proof.sumcheck_proof, transcript)
        .map_err(HadamardError::Sumcheck)?;
    // eq is public: verifier evaluates it at (tau, r) directly.
    if expected_final != eq_at(&c_claim.point, &r) * proof.a_final_eval * proof.b_final_eval {
        return Err(HadamardError::FinalEvalMismatch);
    }
    Ok((
        EvalClaim { point: r.clone(), value: proof.a_final_eval },
        EvalClaim { point: r, value: proof.b_final_eval },
    ))
}

/// eq(tau, r) over GF(p²): the same [`crate::goldilocks::eq_eval`] at
/// `F = Goldilocks2`. It was a separate hard-typed body only because the
/// original predated the `Field`-generic one.
pub use crate::goldilocks::eq_eval as eq_at_ext;

#[derive(Clone, Debug)]
pub struct ChainedHadamardProofExt {
    pub sumcheck_proof: Sumcheck3ExtProof,
    pub a_final_eval: Ext,
    pub b_final_eval: Ext,
}

/// Verifier for `prove_chained_ext`.
pub fn verify_chained_ext(
    c_claim: &EvalClaim<Ext>,
    num_vars: usize,
    transcript: &mut Transcript,
    proof: &ChainedHadamardProofExt,
) -> Result<(EvalClaim<Ext>, EvalClaim<Ext>), HadamardError> {
    let (r, expected_final) = sumcheck_ext::verify3_ext(c_claim.value, num_vars, &proof.sumcheck_proof, transcript)
        .ok_or(HadamardError::FinalEvalMismatch)?;
    if expected_final != eq_at_ext(&c_claim.point, &r) * proof.a_final_eval * proof.b_final_eval {
        return Err(HadamardError::FinalEvalMismatch);
    }
    Ok((
        EvalClaim { point: r.clone(), value: proof.a_final_eval },
        EvalClaim { point: r, value: proof.b_final_eval },
    ))
}
