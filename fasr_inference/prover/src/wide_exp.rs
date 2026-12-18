//! Wide-precision softmax exp via digit decomposition -- for attention
//! scores that are exact wide dyadics (outputs of the exact-in-field
//! FP8 matmul), whose alphabet is far too large for the 256-entry FP8
//! exp table in `lookup.rs`.
//!
//! Uses softmax's shift invariance: softmax(s) = softmax(s - max(s)),
//! so only exp(-delta) for non-negative deltas is ever needed. Each
//! delta's integer form is decomposed into `num_digits` base-2^digit_bits
//! digits, and since exp(a + b) = exp(a) * exp(b):
//!     exp(-delta) = prod_j T_j[digit_j],
//! with T_j a small per-digit-position table (2^digit_bits entries),
//! entries quantized to `out_frac_bits` fixed-point.
//!
//! Trust structure (this prototype's declared non-hiding scope):
//! - digits and s_max are REVEALED; the cryptographic content is binding
//!   them to the *committed* scores via a beta-binding on the
//!   homomorphically-derived delta commitment (deferred into the
//!   caller's `reduce::BindingBatch` -- one stacked binding per width
//!   group instead of one per softmax row).
//! - digit range checks prove every delta >= 0 (a negative delta wraps
//!   mod p to a huge value that cannot be recomposed from
//!   num_digits * digit_bits << 254 bits), i.e. s_max is an upper bound.
//! - one all-zero digit row proves s_max is attained by a committed
//!   score, so it is exactly the max.
//! - given bound digits, exp/softmax outputs are recomputed identically
//!   by both sides from the public tables: no further proof needed, and
//!   the resulting probabilities are public field values consumable
//!   downstream via the verifier-recommits pattern (as with mlp.rs's Y).
//!
//! Spec approximation (documented, deterministic, identical for both
//! sides): table entries are fixed-point roundings of exp(); deltas
//! large enough that exp underflows the table get probability exactly 0.

use crate::pcs::{MatrixCommitment, PcsParams};
use crate::reduce::{self, BindingBatch};
use crate::transcript::Transcript;
use crate::wide;
use ark_ec::CurveGroup;
use ark_ff::{Field, One, PrimeField};

pub use zkml_reduction::wide_exp::*;
#[derive(Clone, Debug)]
pub struct WideExpProof<F: PrimeField> {
    pub s_max: F,

    pub digits: Vec<Vec<u64>>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum WideExpError {
    DigitOutOfRange,
    MaxNotAttained,
    ZeroDenominator,
    /// RT7: the caller-supplied digit tables are not `WideExpTables::new(cfg)`.
    TablesDoNotMatchConfig,
}

/// Derives the delta-vector commitment from the scores commitment:
/// delta_i = s_max - s_i = -(s_i - s_max).
fn delta_commitment<G: CurveGroup>(
    scores_commitment: &MatrixCommitment<G>,
    scores_params: &PcsParams<G>,
    s_max: G::ScalarField,
) -> MatrixCommitment<G> {
    let shifted = reduce::shift_commitment_by_constant(scores_commitment, scores_params, s_max);
    reduce::scale_commitment(&shifted, -G::ScalarField::one())
}

/// The digit reveal used to be one heap `Vec<u8>` and one Sha256 `update` per
/// ROW. `absorb_records` stages the identical concatenation into one reused
/// buffer -- BIT-IDENTICAL, since Sha256 streams.
///
/// The TABLES go in FIRST -- the config AND a digest of the digit tables (see
/// [`WideExpTables::absorb`]): they are the statement the reveal is a witness
/// for, so they must precede both the reveal and the beta-binding challenge the
/// caller's `BindingBatch` squeezes afterwards.
fn absorb_revealed<F: PrimeField>(
    transcript: &mut Transcript,
    tables: &WideExpTables<F>,
    s_max: &F,
    digits: &[Vec<u64>],
) {
    tables.absorb(transcript);
    transcript.absorb_field_element(s_max);
    let Some(first) = digits.first() else { return };
    let per_row = first.len();
    assert!(digits.iter().all(|r| r.len() == per_row), "digit rows must be uniform");
    transcript.absorb_records(digits, 8 * per_row, |row: &Vec<u64>, out| {
        for (d, o) in row.iter().zip(out.chunks_exact_mut(8)) {
            o.copy_from_slice(&d.to_le_bytes());
        }
    });
}

/// Returns (probabilities, proof). Probabilities are the exact field
/// values e_i / sum(e), public by construction (they derive from
/// revealed digits); the vector sums to exactly 1 in the field.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    scores: &[F],
    n_vars: usize,
    tables: &WideExpTables<F>,
    scores_commitment: &MatrixCommitment<G>,
    scores_params: &PcsParams<G>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<F, G>,
) -> (Vec<F>, WideExpProof<F>) {
    assert_eq!(scores.len(), 1usize << n_vars);
    let cfg = tables.cfg;
    let (s_max, digits) = score_digits(scores, &cfg);

    // Bind revealed data, then bind the delta vector to the commitment
    // (deferred: pushed into the caller's batch).
    absorb_revealed(transcript, tables, &s_max, &digits);
    let deltas_field: Vec<F> = scores.iter().map(|s| s_max - *s).collect();
    let delta_comm = delta_commitment(scores_commitment, scores_params, s_max);
    binds.push(transcript, &delta_comm, scores_params, &deltas_field);

    // Public recomputation of the softmax outputs.
    let exps: Vec<F> = digits.iter().map(|row| tables.exp_from_digits(row)).collect();
    let denom: F = exps.iter().sum();
    let denom_inv = denom.inverse().expect("denominator nonzero: the max row has all-zero digits");
    let probs: Vec<F> = exps.iter().map(|e| *e * denom_inv).collect();

    (probs, WideExpProof { s_max, digits })
}

/// Returns the (public) probability vector on success; the caller feeds
/// it to the downstream attention-weights matmul, recommitting to it
/// itself (same pattern as the public output in mlp::verify).
pub fn verify<G: CurveGroup>(
    scores_commitment: &MatrixCommitment<G>,
    scores_params: &PcsParams<G>,
    n_vars: usize,
    tables: &WideExpTables<G::ScalarField>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<G::ScalarField, G>,
    proof: &WideExpProof<G::ScalarField>,
) -> Result<Vec<G::ScalarField>, WideExpError> {
    let cfg = tables.cfg;

    if !tables.matches_spec() {
        return Err(WideExpError::TablesDoNotMatchConfig);
    }
    let n = 1usize << n_vars;
    if proof.digits.len() != n {
        return Err(WideExpError::DigitOutOfRange);
    }

    // 1. Range checks on revealed digits (proves all deltas >= 0).
    for row in &proof.digits {
        if row.len() != cfg.num_digits as usize {
            return Err(WideExpError::DigitOutOfRange);
        }
        if row.iter().any(|d| *d >= (1u64 << cfg.digit_bits)) {
            return Err(WideExpError::DigitOutOfRange);
        }
    }

    // 2. Max attained: some committed score equals s_max exactly.
    if !proof.digits.iter().any(|row| row.iter().all(|d| *d == 0)) {
        return Err(WideExpError::MaxNotAttained);
    }

    // 3. Bind digit recompositions to the committed scores (deferred:
    // the expected deltas are pushed into the caller's batch).
    absorb_revealed(transcript, tables, &proof.s_max, &proof.digits);
    let delta_comm = delta_commitment(scores_commitment, scores_params, proof.s_max);
    let inv_scale = G::ScalarField::from(2u64)
        .pow([cfg.frac_bits as u64])
        .inverse()
        .expect("2^frac_bits invertible");
    let expected_deltas: Vec<G::ScalarField> = proof
        .digits
        .iter()
        .map(|row| {
            let recomposed = wide::recompose_digits(row, cfg.digit_bits as usize);
            G::ScalarField::from(recomposed) * inv_scale
        })
        .collect();
    binds.push_expected(transcript, &delta_comm, scores_params, &expected_deltas);

    // 4. Public recomputation of exp/softmax from the now-bound digits.
    let exps: Vec<G::ScalarField> = proof.digits.iter().map(|row| tables.exp_from_digits(row)).collect();
    let denom: G::ScalarField = exps.iter().sum();
    let denom_inv = denom.inverse().ok_or(WideExpError::ZeroDenominator)?;
    Ok(exps.iter().map(|e| *e * denom_inv).collect())
}
