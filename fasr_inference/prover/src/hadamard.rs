//! Hadamard (elementwise) product argument: proves C = A (x) B for three
//! committed same-shape matrices, without revealing them.
//!
//! Reduction: C = A (x) B iff for random tau,
//!   C(tau) = sum_{x in {0,1}^n} eq(tau, x) * A(x) * B(x)
//! (the right side is the MLE of the elementwise product evaluated at
//! tau). That sum is a triple-product sumcheck (degree-3 rounds); the
//! final claim binds to PCS openings of A and B at the sumcheck point
//! and of C at tau. eq(tau, r) the verifier computes itself in O(n).
//!
//! This is the missing piece SwiGLU needs (gate (x) up), and the engine
//! behind any future elementwise-mul interception in the torch bridge.

use crate::matmul::Matrix;
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, Sumcheck3Proof, SumcheckError};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;
use rayon::prelude::*;

pub use zkml_reduction::hadamard::*;

/// Plain (unproven) elementwise product, for witness generation and tests.
pub fn hadamard<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_row_vars, b.n_row_vars, "shape mismatch");
    assert_eq!(a.n_col_vars, b.n_col_vars, "shape mismatch");
    let evals: Vec<F> = a.evals.par_iter().zip(b.evals.par_iter()).map(|(x, y)| *x * y).collect();
    Matrix::new(evals, a.n_row_vars, a.n_col_vars)
}

#[derive(Clone, Debug)]
pub struct HadamardProof<F: PrimeField> {
    pub sumcheck_proof: Sumcheck3Proof<F>,
    pub c_eval: F,
    pub c_eval_proof: EvalProof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
    pub a_eval_proof: EvalProof<F>,
    pub b_eval_proof: EvalProof<F>,
}

/// Absorbs the three commitments (binding tau to everything the prover
/// could adaptively choose), draws tau, and proves C = A (x) B.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> HadamardProof<F> {
    assert_eq!((a.n_row_vars, a.n_col_vars), (b.n_row_vars, b.n_col_vars), "shape mismatch");
    assert_eq!((a.n_row_vars, a.n_col_vars), (c.n_row_vars, c.n_col_vars), "shape mismatch");
    let num_vars = a.n_row_vars + a.n_col_vars;

    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let tau: Vec<F> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();

    let eq_mle = DenseMultilinearExtension::from_evaluations_vec(num_vars, pcs::eq_evals(&tau));
    let (sumcheck_sum, sumcheck_proof, r, _eq_final, a_final_eval, b_final_eval) =
        sumcheck::prove3(&eq_mle, &a.mle(), &b.mle(), transcript);

    let (c_eval, c_eval_proof) = pcs::open(&c.evals, c.n_row_vars, c.n_col_vars, &tau);
    debug_assert_eq!(sumcheck_sum, c_eval, "C must actually equal A (x) B for an honest prover");

    let (a_check, a_eval_proof) = pcs::open(&a.evals, a.n_row_vars, a.n_col_vars, &r);
    debug_assert_eq!(a_check, a_final_eval);
    let (b_check, b_eval_proof) = pcs::open(&b.evals, b.n_row_vars, b.n_col_vars, &r);
    debug_assert_eq!(b_check, b_final_eval);

    HadamardProof { sumcheck_proof, c_eval, c_eval_proof, a_final_eval, b_final_eval, a_eval_proof, b_eval_proof }
}

/// All three matrices share one shape, hence one generator set.
pub fn verify<G: CurveGroup>(
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &HadamardProof<G::ScalarField>,
) -> Result<(), HadamardError> {
    let num_vars = c_commitment.n_row + c_commitment.n_col;

    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let tau: Vec<G::ScalarField> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();

    let (r, expected_final) = sumcheck::verify3(proof.c_eval, num_vars, &proof.sumcheck_proof, transcript)
        .map_err(HadamardError::Sumcheck)?;

    // The eq factor is public: the verifier evaluates it directly instead
    // of trusting a prover-supplied value.
    if expected_final != eq_at(&tau, &r) * proof.a_final_eval * proof.b_final_eval {
        return Err(HadamardError::FinalEvalMismatch);
    }

    pcs::verify(params, c_commitment, &tau, proof.c_eval, &proof.c_eval_proof).map_err(HadamardError::CPcs)?;
    pcs::verify(params, a_commitment, &r, proof.a_final_eval, &proof.a_eval_proof).map_err(HadamardError::APcs)?;
    pcs::verify(params, b_commitment, &r, proof.b_final_eval, &proof.b_eval_proof).map_err(HadamardError::BPcs)?;

    Ok(())
}

use crate::matmul::EvalClaim;

/// Consume C's claim `(tau, c_value)`; return `(A-claim, B-claim)` at the
/// shared sumcheck point. A, B, C are all virtual -- no commitments, no opens.
pub fn prove_chained<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, EvalClaim<F>, ChainedHadamardProof<F>) {
    assert_eq!((a.n_row_vars, a.n_col_vars), (b.n_row_vars, b.n_col_vars), "shape mismatch");
    let num_vars = a.n_row_vars + a.n_col_vars;
    assert_eq!(c_claim.point.len(), num_vars, "C claim arity mismatch");

    let eq_mle = DenseMultilinearExtension::from_evaluations_vec(num_vars, pcs::eq_evals(&c_claim.point));
    let (sumcheck_sum, sumcheck_proof, r, _eq_final, a_final_eval, b_final_eval) =
        sumcheck::prove3(&eq_mle, &a.mle(), &b.mle(), transcript);
    debug_assert_eq!(sumcheck_sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    (
        EvalClaim { point: r.clone(), value: a_final_eval },
        EvalClaim { point: r, value: b_final_eval },
        ChainedHadamardProof { sumcheck_proof, a_final_eval, b_final_eval },
    )
}

// --- STARK bet, WS4: chained hadamard on EXTENSION challenges ---
//
// Same reduction (C(tau)=Σ_x eq(tau,x)·A(x)·B(x)) but the claim point tau is in
// GF(p²), so eq(tau,·) is extension and the degree-3 sum-check runs in the
// extension (`sumcheck_ext::prove3_ext`). A, B are the base witness, lifted.
// The verifier recomputes the public eq(tau,r) in GF(p²) itself.

use crate::goldilocks::{Goldilocks, Ext};
use crate::sumcheck_ext::{self, Sumcheck3ExtProof};

use crate::goldilocks::lift as lift2;

/// eq(r, ·) tensor over GF(p²), r[0] = LSB (mirrors `pcs::eq_evals`).
use crate::goldilocks::eq_weights as eq_evals_ext;

/// Extension-challenge `prove_chained` (base witness A/B, GF(p²) claim).
pub fn prove_chained_ext(
    a: &Matrix<Goldilocks>,
    b: &Matrix<Goldilocks>,
    c_claim: &EvalClaim<Ext>,
    transcript: &mut Transcript,
) -> (EvalClaim<Ext>, EvalClaim<Ext>, ChainedHadamardProofExt) {
    assert_eq!((a.n_row_vars, a.n_col_vars), (b.n_row_vars, b.n_col_vars), "shape mismatch");
    let num_vars = a.n_row_vars + a.n_col_vars;
    assert_eq!(c_claim.point.len(), num_vars, "C claim arity mismatch");
    // M0-A budget bucket: elementwise (Hadamard) products.
    let _bkt = crate::profile::scope_cpu("bkt.elementwise");
    crate::profile::hist("bkt.elementwise.elems", num_vars as u64, 1u128 << num_vars);

    let eq = eq_evals_ext(&c_claim.point);
    let a_ext: Vec<Ext> = a.mle().evaluations.iter().map(|&x| lift2(x)).collect();
    let b_ext: Vec<Ext> = b.mle().evaluations.iter().map(|&x| lift2(x)).collect();
    let (sum, sumcheck_proof, r, _eq_final, a_final_eval, b_final_eval) =
        crate::profile::timed("ext.hadamard", || sumcheck_ext::prove3_ext(&eq, &a_ext, &b_ext, transcript));
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    (
        EvalClaim { point: r.clone(), value: a_final_eval },
        EvalClaim { point: r, value: b_final_eval },
        ChainedHadamardProofExt { sumcheck_proof, a_final_eval, b_final_eval },
    )
}
