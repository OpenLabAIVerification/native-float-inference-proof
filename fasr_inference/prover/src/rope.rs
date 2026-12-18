//! RoPE (rotary position embedding) argument.
//!
//! RoPE rotates each adjacent column pair (2i, 2i+1) of X (seq x dim,
//! FP8) by a position-dependent public angle:
//!   y[p, 2i]   = x[p, 2i]   * cos(a_pi) - x[p, 2i+1] * sin(a_pi)
//!   y[p, 2i+1] = x[p, 2i+1] * cos(a_pi) + x[p, 2i]   * sin(a_pi)
//! with a_pi = (q_base + p) * theta^(-2i/d).
//!
//! Written as matrices this is Y = C (x) X + S (x) X~, where
//!   - C, S are PUBLIC matrices (FP8-quantized cos / +-sin, the sign
//!     pattern folded into S), and
//!   - X~ is X with each adjacent column pair SWAPPED.
//! Each term is a triple-product sumcheck (eq * public * committed) at a
//! random tau, exactly like the Hadamard argument; the verifier
//! evaluates C and S itself. The swap needs no committed X~: since the
//! swap toggles the lowest column variable, X~(b0, rest) =
//! (1-b0) * X(1, rest) + b0 * X(0, rest), so X~'s final evaluation binds
//! via TWO openings of the already-committed X.
//!
//! All values are FP8 field embeddings; products are exact dyadics at
//! FP8_PRODUCT_FRAC_BITS, so Y sits at the same wide scale as attention
//! scores (requantize to FP8 downstream, as with every other product).

use crate::matmul::Matrix;
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, Sumcheck3Proof, SumcheckError};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::{One, PrimeField};
use ark_poly::{DenseMultilinearExtension, Polynomial};

pub use zkml_reduction::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};

/// X with each adjacent column pair swapped (public permutation).
pub fn swap_pairs<F: PrimeField>(x: &Matrix<F>) -> Matrix<F> {
    let cols = 1usize << x.n_col_vars;
    let mut evals = Vec::with_capacity(x.evals.len());
    for row in x.evals.chunks(cols) {
        for pair in row.chunks(2) {
            evals.push(pair[1]);
            evals.push(pair[0]);
        }
    }
    Matrix::new(evals, x.n_row_vars, x.n_col_vars)
}

/// Witness: Y = C (x) X + S (x) X~ (exact, in-field). Output is a wide
/// dyadic at FP8_PRODUCT_FRAC_BITS.
pub fn rope_apply<F: PrimeField>(cfg: &RopeConfig, x: &Matrix<F>) -> Matrix<F> {
    let (c, s) = cfg.tables::<F>();
    rope_apply_tables(&c, &s, x)
}

pub fn rope_apply_tables<F: PrimeField>(c: &Matrix<F>, s: &Matrix<F>, x: &Matrix<F>) -> Matrix<F> {
    let xt = swap_pairs(x);
    let evals: Vec<F> = c
        .evals
        .iter()
        .zip(x.evals.iter())
        .zip(s.evals.iter().zip(xt.evals.iter()))
        .map(|((ci, xi), (si, xti))| *ci * xi + *si * xti)
        .collect();
    Matrix::new(evals, x.n_row_vars, x.n_col_vars)
}

/// The scale Y sits at (both FP8 factors contribute their frac bits).
pub use zkml_reduction::rope::ROPE_OUT_FRAC_BITS;

#[derive(Clone, Debug)]
pub struct RopeProof<F: PrimeField> {
    /// (C (x) X)(tau) and (S (x) X~)(tau); Y(tau) must equal their sum.
    pub s1: F,
    pub s2: F,
    pub sumcheck_c: Sumcheck3Proof<F>,
    pub sumcheck_s: Sumcheck3Proof<F>,
    pub y_eval_proof: EvalProof<F>,
    pub x_final: F,
    pub x_eval_proof: EvalProof<F>,
    /// X~ at r2 binds through X at (0, rest) and (1, rest).
    pub x_at_0: F,
    pub x_at_0_proof: EvalProof<F>,
    pub x_at_1: F,
    pub x_at_1_proof: EvalProof<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum RopeError {
    SumcheckC(SumcheckError),
    SumcheckS(SumcheckError),
    FinalEvalC,
    FinalEvalS,
    YPcs(PcsError),
    XPcs(PcsError),
}

pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    cfg: &RopeConfig,
    x: &Matrix<F>,
    y: &Matrix<F>,
    x_commitment: &MatrixCommitment<G>,
    y_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> RopeProof<F> {
    let num_vars = x.n_row_vars + x.n_col_vars;
    let (c, s) = cfg.tables::<F>();
    let xt = swap_pairs(x);

    pcs::absorb_commitment(transcript, x_commitment);
    pcs::absorb_commitment(transcript, y_commitment);
    let tau: Vec<F> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();
    let eq_mle = DenseMultilinearExtension::from_evaluations_vec(num_vars, pcs::eq_evals(&tau));

    let (s1, sumcheck_c, r1, _eq1, _c1, x_final) = sumcheck::prove3(&eq_mle, &c.mle(), &x.mle(), transcript);
    let (s2, sumcheck_s, r2, _eq2, _s2f, _xt_final) = sumcheck::prove3(&eq_mle, &s.mle(), &xt.mle(), transcript);
    // NOTE: s1/s2 need no separate transcript absorption -- they are the
    // [0]+[1] sums of each sumcheck's first (absorbed) round polynomial.

    let (y_eval, y_eval_proof) = pcs::open(&y.evals, y.n_row_vars, y.n_col_vars, &tau);
    debug_assert_eq!(y_eval, s1 + s2, "Y must actually be RoPE(X) for an honest prover");

    let (x_check, x_eval_proof) = pcs::open(&x.evals, x.n_row_vars, x.n_col_vars, &r1);
    debug_assert_eq!(x_check, x_final);

    // X~(r2) = (1 - r2[0]) * X(1, rest) + r2[0] * X(0, rest).
    let rest = &r2[1..];
    let point_0: Vec<F> = std::iter::once(F::zero()).chain(rest.iter().cloned()).collect();
    let point_1: Vec<F> = std::iter::once(F::one()).chain(rest.iter().cloned()).collect();
    let (x_at_0, x_at_0_proof) = pcs::open(&x.evals, x.n_row_vars, x.n_col_vars, &point_0);
    let (x_at_1, x_at_1_proof) = pcs::open(&x.evals, x.n_row_vars, x.n_col_vars, &point_1);
    debug_assert_eq!((F::one() - r2[0]) * x_at_1 + r2[0] * x_at_0, _xt_final);

    RopeProof {
        s1,
        s2,
        sumcheck_c,
        sumcheck_s,
        y_eval_proof,
        x_final,
        x_eval_proof,
        x_at_0,
        x_at_0_proof,
        x_at_1,
        x_at_1_proof,
    }
}

/// X and Y share a shape, hence one generator set. The verifier rebuilds
/// the public C/S tables and evaluates their MLEs itself.
pub fn verify<G: CurveGroup>(
    cfg: &RopeConfig,
    x_commitment: &MatrixCommitment<G>,
    y_commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &RopeProof<G::ScalarField>,
) -> Result<(), RopeError> {
    type F<G> = <G as ark_ec::PrimeGroup>::ScalarField;
    let num_vars = x_commitment.n_row + x_commitment.n_col;
    let (c, s) = cfg.tables::<F<G>>();

    pcs::absorb_commitment(transcript, x_commitment);
    pcs::absorb_commitment(transcript, y_commitment);
    let tau: Vec<F<G>> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();

    let (r1, expected_c) =
        sumcheck::verify3(proof.s1, num_vars, &proof.sumcheck_c, transcript).map_err(RopeError::SumcheckC)?;
    let (r2, expected_s) =
        sumcheck::verify3(proof.s2, num_vars, &proof.sumcheck_s, transcript).map_err(RopeError::SumcheckS)?;

    if expected_c != eq_at(&tau, &r1) * c.mle().evaluate(&r1) * proof.x_final {
        return Err(RopeError::FinalEvalC);
    }
    let xt_at_r2 = (F::<G>::one() - r2[0]) * proof.x_at_1 + r2[0] * proof.x_at_0;
    if expected_s != eq_at(&tau, &r2) * s.mle().evaluate(&r2) * xt_at_r2 {
        return Err(RopeError::FinalEvalS);
    }

    pcs::verify(params, y_commitment, &tau, proof.s1 + proof.s2, &proof.y_eval_proof).map_err(RopeError::YPcs)?;
    pcs::verify(params, x_commitment, &r1, proof.x_final, &proof.x_eval_proof).map_err(RopeError::XPcs)?;

    let rest = &r2[1..];
    let point_0: Vec<F<G>> = std::iter::once(F::<G>::zero()).chain(rest.iter().cloned()).collect();
    let point_1: Vec<F<G>> = std::iter::once(F::<G>::one()).chain(rest.iter().cloned()).collect();
    pcs::verify(params, x_commitment, &point_0, proof.x_at_0, &proof.x_at_0_proof).map_err(RopeError::XPcs)?;
    pcs::verify(params, x_commitment, &point_1, proof.x_at_1, &proof.x_at_1_proof).map_err(RopeError::XPcs)?;

    Ok(())
}

// eq(tau, r): ONE body for the whole repo now:
// `zkml_reduction::goldilocks::eq_eval`. See its doc for why the nine copies
// merge bit-identically even though this one DOES contract an axis.
use crate::goldilocks::eq_eval as eq_at;

use ark_ff::Zero;
