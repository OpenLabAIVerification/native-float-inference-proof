//! Transposition argument: proves a committed `ct` is the transpose of
//! a committed `c`. Needed because K is produced row-major (seq x dim)
//! by its projection matmul, but attention consumes Kt (dim x seq).
//!
//! With multilinear commitments this is one dual opening: viewing C's
//! MLE over (col vars x, row vars y) and Ct's over (col vars y', row
//! vars x'), `Ct = C^T` holds iff C(x,y) = Ct(y,x) as polynomials --
//! two multilinear polynomials in the same variables. Both sides are
//! opened at one transcript-drawn point (a,b) and compared; by
//! Schwartz-Zippel a forged transpose escapes with probability
//! <= (num_vars)/|F|.

use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;

#[derive(Clone, Debug)]
pub struct TransposeProof<F: PrimeField> {
    pub value: F,
    pub c_open: EvalProof<F>,
    pub ct_open: EvalProof<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum TransposeError {
    ShapeMismatch,
    CPcs(PcsError),
    CtPcs(PcsError),
}

/// `c`: n_row_vars x n_col_vars (evals row-major); `ct` must be its
/// transpose (n_col_vars x n_row_vars). Both commitments are absorbed
/// before the challenge point is drawn.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    c_evals: &[F],
    ct_evals: &[F],
    n_row_vars: usize,
    n_col_vars: usize,
    c_commitment: &MatrixCommitment<G>,
    ct_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> TransposeProof<F> {
    pcs::absorb_commitment(transcript, c_commitment);
    pcs::absorb_commitment(transcript, ct_commitment);

    let a: Vec<F> = (0..n_col_vars).map(|_| transcript.challenge_field_element()).collect();
    let b: Vec<F> = (0..n_row_vars).map(|_| transcript.challenge_field_element()).collect();

    // C opened at point [a (cols) ++ b (rows)].
    let c_point: Vec<F> = a.iter().chain(b.iter()).cloned().collect();
    let (v1, c_open) = pcs::open(c_evals, n_row_vars, n_col_vars, &c_point);

    // Ct opened at the swapped point [b (its cols) ++ a (its rows)].
    let ct_point: Vec<F> = b.iter().chain(a.iter()).cloned().collect();
    let (v2, ct_open) = pcs::open(ct_evals, n_col_vars, n_row_vars, &ct_point);
    debug_assert_eq!(v1, v2, "honest transpose must agree at the dual point");

    TransposeProof { value: v1, c_open, ct_open }
}

pub fn verify<G: CurveGroup>(
    c_commitment: &MatrixCommitment<G>,
    c_params: &PcsParams<G>,
    ct_commitment: &MatrixCommitment<G>,
    ct_params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &TransposeProof<G::ScalarField>,
) -> Result<(), TransposeError> {
    let (n_row_vars, n_col_vars) = (c_commitment.n_row, c_commitment.n_col);
    if ct_commitment.n_row != n_col_vars || ct_commitment.n_col != n_row_vars {
        return Err(TransposeError::ShapeMismatch);
    }

    pcs::absorb_commitment(transcript, c_commitment);
    pcs::absorb_commitment(transcript, ct_commitment);

    let a: Vec<G::ScalarField> = (0..n_col_vars).map(|_| transcript.challenge_field_element()).collect();
    let b: Vec<G::ScalarField> = (0..n_row_vars).map(|_| transcript.challenge_field_element()).collect();

    let c_point: Vec<G::ScalarField> = a.iter().chain(b.iter()).cloned().collect();
    pcs::verify(c_params, c_commitment, &c_point, proof.value, &proof.c_open).map_err(TransposeError::CPcs)?;

    let ct_point: Vec<G::ScalarField> = b.iter().chain(a.iter()).cloned().collect();
    pcs::verify(ct_params, ct_commitment, &ct_point, proof.value, &proof.ct_open).map_err(TransposeError::CtPcs)?;

    Ok(())
}

/// Witness-side helper: materialize the transpose's evaluation vector.
pub fn transpose_evals<F: Copy>(evals: &[F], n_row_vars: usize, n_col_vars: usize) -> Vec<F> {
    let rows = 1usize << n_row_vars;
    let cols = 1usize << n_col_vars;
    let mut out = Vec::with_capacity(evals.len());
    for c in 0..cols {
        for r in 0..rows {
            out.push(evals[c + r * cols]);
        }
    }
    out
}
