use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, SumcheckError, SumcheckProof};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;

#[derive(Clone, Debug)]
pub struct SumProof<F: PrimeField> {
    pub sumcheck_proof: SumcheckProof<F>,
    pub final_eval: F,
    pub eval_proof: EvalProof<F>,
}

fn ones_mle<F: PrimeField>(n_vars: usize) -> DenseMultilinearExtension<F> {
    DenseMultilinearExtension::from_evaluations_vec(n_vars, vec![F::one(); 1usize << n_vars])
}

pub fn prove_sum<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    n_vars: usize,
    commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (F, SumProof<F>) {
    pcs::absorb_commitment(transcript, commitment);
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let ones = ones_mle(n_vars);
    let (claimed_sum, sumcheck_proof, point, final_eval, ones_final) = sumcheck::prove(&values_mle, &ones, transcript);
    debug_assert_eq!(ones_final, F::one());
    let (check, eval_proof) = pcs::open(values, 0, n_vars, &point);
    debug_assert_eq!(check, final_eval);
    (claimed_sum, SumProof { sumcheck_proof, final_eval, eval_proof })
}

#[derive(Debug, PartialEq, Eq)]
pub enum SumError {
    Sumcheck(SumcheckError),
    FinalEvalMismatch,
    Pcs(PcsError),
    /// Batched-binding proof list doesn't match the accumulated groups.
    BatchShape,
}

pub fn verify_sum<G: CurveGroup>(
    commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    n_vars: usize,
    claimed_sum: G::ScalarField,
    transcript: &mut Transcript,
    proof: &SumProof<G::ScalarField>,
) -> Result<(), SumError> {
    pcs::absorb_commitment(transcript, commitment);
    let (point, expected) =
        sumcheck::verify(claimed_sum, n_vars, &proof.sumcheck_proof, transcript).map_err(SumError::Sumcheck)?;
    // The second factor is the all-ones MLE, which evaluates to 1
    // everywhere (it's the constant polynomial 1), so expected == final_eval.
    if expected != proof.final_eval {
        return Err(SumError::FinalEvalMismatch);
    }
    pcs::verify(params, commitment, &point, proof.final_eval, &proof.eval_proof).map_err(SumError::Pcs)
}

pub fn prove_beta_binding<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    n_vars: usize,
    commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (F, F, SumProof<F>) {
    // The commitment may be matrix-shaped (n_row x n_col); the sumcheck
    // is shape-agnostic over all n_vars, but the PCS opening must use
    // the commitment's own row/column split.
    assert_eq!(n_vars, commitment.n_row + commitment.n_col, "commitment shape mismatch");
    pcs::absorb_commitment(transcript, commitment);
    let beta: F = transcript.challenge_field_element();

    let beta_powers = powers(beta, values.len());
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
    let (weighted_sum, sumcheck_proof, point, final_eval, _beta_final) =
        sumcheck::prove(&values_mle, &beta_mle, transcript);
    let (check, eval_proof) = pcs::open(values, commitment.n_row, commitment.n_col, &point);
    debug_assert_eq!(check, final_eval);
    (beta, weighted_sum, SumProof { sumcheck_proof, final_eval, eval_proof })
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

/// `powers`, parallelized by chunk for the stacked (multi-million entry)
/// batched-binding vectors: chunk starting points are `base^(k*chunk)`,
/// each chunk then fills serially.
fn powers_par<F: PrimeField>(base: F, n: usize) -> Vec<F> {
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 14;
    if n <= CHUNK {
        return powers(base, n);
    }
    let n_chunks = n.div_ceil(CHUNK);
    let chunk_base = base.pow([CHUNK as u64]);
    let starts = powers(chunk_base, n_chunks);
    let mut out = vec![F::one(); n];
    out.par_chunks_mut(CHUNK).zip(starts.par_iter()).for_each(|(chunk, start)| {
        let mut cur = *start;
        for slot in chunk.iter_mut() {
            *slot = cur;
            cur *= base;
        }
    });
    out
}

/// The beta-powers vector (v_i = beta^i) is multiplicative over the bits
/// of i, so its multilinear extension factors per variable:
///   eval(x) = prod_j ((1 - x_j) + x_j * beta^(2^j))
/// (little-endian: x_0 is bit 0). O(n_vars) instead of materializing and
/// evaluating the dense 2^n_vars vector.
fn beta_powers_mle_eval<F: PrimeField>(beta: F, point: &[F]) -> F {
    let mut acc = F::one();
    let mut b = beta;
    for x in point {
        acc *= F::one() - *x + *x * b;
        b.square_in_place();
    }
    acc
}

#[derive(Clone, Debug)]
pub struct BatchBindingProof<F: PrimeField> {
    pub weighted_sum: F,
    pub binding: SumProof<F>,
}

struct BindingGroup<F: PrimeField, G: CurveGroup<ScalarField = F>> {
    n_col: usize,
    /// The group's generator set: instances stack only over IDENTICAL
    /// generators (same width is not enough -- e.g. a requantize's wide
    /// and out sides may use different same-width sets), or the stacked
    /// opening check would mix bases.
    params: PcsParams<G>,
    rows: Vec<G>,
    /// Prover: the actual bound values. Verifier: the expected values
    /// independently recomputed from revealed data.
    values: Vec<F>,
    /// Unpadded instance count marker absorbed before the beta draw.
    n_instances: u64,
}

pub struct BindingBatch<F: PrimeField, G: CurveGroup<ScalarField = F>> {
    groups: Vec<BindingGroup<F, G>>,
}

impl<F: PrimeField, G: CurveGroup<ScalarField = F>> Default for BindingBatch<F, G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: PrimeField, G: CurveGroup<ScalarField = F>> BindingBatch<F, G> {
    pub fn new() -> Self {
        BindingBatch { groups: Vec::new() }
    }

    fn push_inner(
        &mut self,
        transcript: &mut Transcript,
        commitment: &MatrixCommitment<G>,
        params: &PcsParams<G>,
        values: &[F],
    ) {
        assert_eq!(
            values.len(),
            commitment.row_commitments.len() << commitment.n_col,
            "values/commitment shape mismatch"
        );
        assert_eq!(1usize << commitment.n_col, params.col_generators.len(), "params/commitment width mismatch");
        pcs::absorb_commitment(transcript, commitment);
        // Group by generator-set CONTENT (pointer identity as the fast
        // path): same width is not enough, and content-based grouping is
        // what keeps prover and verifier grouping identical even when one
        // side rebuilt an equal params object.
        let idx = match self.groups.iter().position(|g| {
            g.n_col == commitment.n_col
                && (g.params.col_generators.as_ptr() == params.col_generators.as_ptr()
                    || g.params.col_generators == params.col_generators)
        }) {
            Some(i) => i,
            None => {
                self.groups.push(BindingGroup {
                    n_col: commitment.n_col,
                    params: params.clone(),
                    rows: Vec::new(),
                    values: Vec::new(),
                    n_instances: 0,
                });
                self.groups.len() - 1
            }
        };
        let group = &mut self.groups[idx];
        group.rows.extend_from_slice(&commitment.row_commitments);
        group.values.extend_from_slice(values);
        group.n_instances += 1;
    }

    /// Prover-side push: `values` is the committed vector the instance
    /// binds. The caller must have absorbed any revealed side data
    /// (digits, revealed dyadics) into the transcript first, exactly as
    /// with `prove_beta_binding`.
    pub fn push(
        &mut self,
        transcript: &mut Transcript,
        commitment: &MatrixCommitment<G>,
        params: &PcsParams<G>,
        values: &[F],
    ) {
        self.push_inner(transcript, commitment, params, values);
    }

    /// Verifier-side push: `expected` is the per-entry vector the
    /// verifier recomputed from revealed data. (The deleted single-instance
    /// `verify_beta_binding` took this as a closure over `beta`; here the
    /// vector is pushed before `beta` is drawn, which serves the same
    /// draw-order discipline.)
    pub fn push_expected(
        &mut self,
        transcript: &mut Transcript,
        commitment: &MatrixCommitment<G>,
        params: &PcsParams<G>,
        expected: &[F],
    ) {
        self.push_inner(transcript, commitment, params, expected);
    }

    /// Pads a group to a power-of-two row count. Zero rows commit to the
    /// identity (no blinding in this non-hiding scope), so the padded
    /// stacked commitment is exactly the commitment of the zero-padded
    /// value matrix.
    fn pad(group: &mut BindingGroup<F, G>) -> usize {
        let n_rows = group.rows.len().next_power_of_two();
        let n_row_vars = n_rows.trailing_zeros() as usize;
        group.rows.resize(n_rows, G::zero());
        group.values.resize(n_rows << group.n_col, F::zero());
        n_row_vars
    }

    fn absorb_descriptor(transcript: &mut Transcript, group: &BindingGroup<F, G>) {
        transcript.absorb_bytes(&(group.n_col as u64).to_le_bytes());
        transcript.absorb_bytes(&(group.rows.len() as u64).to_le_bytes());
        transcript.absorb_bytes(&group.n_instances.to_le_bytes());
    }

    /// One proof per width group, in group-creation (= first-push) order.
    pub fn finalize_prove(mut self, transcript: &mut Transcript) -> Vec<BatchBindingProof<F>> {
        crate::profile::timed("sc.bind", || {
            self.groups
                .iter_mut()
                .map(|group| {
                    Self::absorb_descriptor(transcript, group);
                    let n_row_vars = Self::pad(group);
                    let n_vars = n_row_vars + group.n_col;
                    let beta: F = transcript.challenge_field_element();
                    let beta_powers = powers_par(beta, group.values.len());
                    let values_mle =
                        DenseMultilinearExtension::from_evaluations_slice(n_vars, &group.values);
                    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
                    let (weighted_sum, sumcheck_proof, point, final_eval, _beta_final) =
                        sumcheck::prove(&values_mle, &beta_mle, transcript);
                    let (check, eval_proof) = pcs::open(&group.values, n_row_vars, group.n_col, &point);
                    debug_assert_eq!(check, final_eval);
                    BatchBindingProof { weighted_sum, binding: SumProof { sumcheck_proof, final_eval, eval_proof } }
                })
                .collect()
        })
    }

    /// Mirror of `finalize_prove`: checks each group's claimed weighted
    /// sum against the accumulated expected values, then the sumcheck and
    /// the single stacked opening.
    pub fn finalize_verify(
        mut self,
        transcript: &mut Transcript,
        proofs: &[BatchBindingProof<F>],
    ) -> Result<(), SumError> {
        if proofs.len() != self.groups.len() {
            return Err(SumError::BatchShape);
        }
        for (group, proof) in self.groups.iter_mut().zip(proofs.iter()) {
            Self::absorb_descriptor(transcript, group);
            let n_row_vars = Self::pad(group);
            let n_vars = n_row_vars + group.n_col;
            let beta: F = transcript.challenge_field_element();

            let beta_powers = powers_par(beta, group.values.len());
            let expected: F = {
                use rayon::prelude::*;
                group.values.par_iter().zip(beta_powers.par_iter()).map(|(v, b)| *v * b).sum()
            };
            if expected != proof.weighted_sum {
                return Err(SumError::FinalEvalMismatch);
            }

            let (point, expected_product) =
                sumcheck::verify(proof.weighted_sum, n_vars, &proof.binding.sumcheck_proof, transcript)
                    .map_err(SumError::Sumcheck)?;
            if expected_product != proof.binding.final_eval * beta_powers_mle_eval(beta, &point) {
                return Err(SumError::FinalEvalMismatch);
            }

            let stacked = MatrixCommitment {
                row_commitments: std::mem::take(&mut group.rows),
                n_row: n_row_vars,
                n_col: group.n_col,
            };
            pcs::verify(&group.params, &stacked, &point, proof.binding.final_eval, &proof.binding.eval_proof)
                .map_err(SumError::Pcs)?;
        }
        Ok(())
    }
}

pub fn prove_sum_of_squares<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    n_vars: usize,
    commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (F, SumProof<F>) {
    pcs::absorb_commitment(transcript, commitment);
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let (claimed_sum, sumcheck_proof, point, final_eval, final_eval_2) =
        sumcheck::prove(&values_mle, &values_mle, transcript);
    debug_assert_eq!(final_eval, final_eval_2);
    let (check, eval_proof) = pcs::open(values, 0, n_vars, &point);
    debug_assert_eq!(check, final_eval);
    (claimed_sum, SumProof { sumcheck_proof, final_eval, eval_proof })
}

pub fn verify_sum_of_squares<G: CurveGroup>(
    commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    n_vars: usize,
    claimed_sum: G::ScalarField,
    transcript: &mut Transcript,
    proof: &SumProof<G::ScalarField>,
) -> Result<(), SumError> {
    pcs::absorb_commitment(transcript, commitment);
    let (point, expected) =
        sumcheck::verify(claimed_sum, n_vars, &proof.sumcheck_proof, transcript).map_err(SumError::Sumcheck)?;
    if expected != proof.final_eval * proof.final_eval {
        return Err(SumError::FinalEvalMismatch);
    }
    pcs::verify(params, commitment, &point, proof.final_eval, &proof.eval_proof).map_err(SumError::Pcs)
}

pub use zkml_reduction::rsqrt::{
    check_reciprocal, check_rsqrt_approx, check_rsqrt_normalized, reciprocal,
    RsqrtNorm, MIN_RSQRT_ACCURACY_BITS,
};

pub fn rsqrt_magnitude(s_real: f64, r_frac_bits: u32) -> u64 {
    assert!(s_real > 0.0, "rsqrt requires a positive real value");
    ((1.0 / s_real.sqrt()) * 2f64.powi(r_frac_bits as i32)).round() as u64
}

pub fn prove_rsqrt_approx<F: PrimeField>(
    s: F,
    s_real: f64,
    r_frac_bits: u32,
    s_frac_bits: u32,
    accuracy_bits: u32,
    s_max_magnitude_bits: u32,
) -> u64 {
    let r_real = 1.0 / s_real.sqrt();
    let r_magnitude = rsqrt_magnitude(s_real, r_frac_bits);
    // Liveness: fail LOUDLY here rather than emitting an `r` the verifier will
    // silently reject. The old panic came from `decompose_exact_dyadic` running
    // out of u64: which over Goldilocks (`p < 2^64`) did not fire even when the
    // residual was 8x too big to represent: the wrapped representative just
    // looked like some other, small, WRONG residual, and the proof failed at
    // verification instead. This asks the real question directly.
    if !check_rsqrt_approx::<F>(s, r_magnitude, r_frac_bits, s_frac_bits, accuracy_bits, s_max_magnitude_bits) {
        // Report the accuracy of the ROUNDED `r` the prover actually reveals. The
        // old message used the unrounded `r_real`, whose residual is pure f64
        // cancellation noise (it printed "2^-52 (target 2^-8)" while failing).
        let r_rounded = (r_magnitude as f64) * 2f64.powi(-(r_frac_bits as i32));
        let achieved = (r_rounded * r_rounded * s_real - 1.0).abs().max(1e-300).log2();
        let residual_frac_bits = 2 * r_frac_bits + s_frac_bits;
        panic!(
            "rsqrt certificate not satisfiable: s_real={s_real:.4e} r_real={r_real:.4e} \
             r_magnitude={r_magnitude} achieved_rel_err=2^{achieved:.1} (target 2^-{accuracy_bits}); \
             r_frac={r_frac_bits} s_frac={s_frac_bits} residual_frac={residual_frac_bits}"
        );
    }
    r_magnitude
}

/// The weakest rsqrt certificate ANY verifier in this repo accepts, enforced

pub fn prove_rsqrt_normalized<F: PrimeField>(s: F, s_real: f64, base_r_frac: u32, sn_frac: u32, s_frac: u32) -> RsqrtNorm {
    assert!(s_real > 0.0, "rsqrt requires positive s");
    // e with s/4^e in [1,4).
    let mut e = (s_real.log2() / 2.0).floor() as i32;
    let mut s_norm = s_real * 2f64.powi(-2 * e);
    while s_norm >= 4.0 {
        e += 1;
        s_norm = s_real * 2f64.powi(-2 * e);
    }
    while s_norm < 1.0 {
        e -= 1;
        s_norm = s_real * 2f64.powi(-2 * e);
    }
    let sn = (s_norm * 2f64.powi(sn_frac as i32)).round() as u64;
    let sn_real = (sn as f64) * 2f64.powi(-(sn_frac as i32));
    let r_norm_real = 1.0 / sn_real.sqrt();
    let r_norm_mag = (r_norm_real * 2f64.powi(base_r_frac as i32)).round() as u64;

    // (A) normalized residual, u128 integer.
    let prod = (r_norm_mag as u128) * (r_norm_mag as u128) * (sn as u128);
    let target = 1u128 << (2 * base_r_frac + sn_frac);
    let (resid_sign, resid_mag) =
        if prod >= target { (false, prod - target) } else { (true, target - prod) };

    // (B) reconstruction remainder, field.
    let recon: F = F::from(sn) * crate::wide::pow2::<F>(2 * e - sn_frac as i32);
    let rem_field = s - recon;
    let rem_frac = s_frac.max((sn_frac as i32 - 2 * e).max(0) as u32);
    let (rem_sign, rem_mag) = crate::wide::decompose_exact_dyadic(rem_field, rem_frac, 64)
        .expect("rsqrt reconstruction remainder not an exact dyadic / too large");

    RsqrtNorm { e, base_r_frac, r_norm_mag, sn, sn_frac, resid_sign, resid_mag, rem_sign, rem_mag, rem_frac }
}

/// Scales every committed entry by a public scalar: Commitment(c*v) =
/// c*Commitment(v), a cheap per-row group-element scaling, no new proof.
pub fn scale_commitment<G: CurveGroup>(commitment: &MatrixCommitment<G>, scalar: G::ScalarField) -> MatrixCommitment<G> {
    MatrixCommitment {
        row_commitments: commitment.row_commitments.iter().map(|c| *c * scalar).collect(),
        n_row: commitment.n_row,
        n_col: commitment.n_col,
    }
}

/// Shifts every committed entry by a public constant: Commitment(v - c) =
/// Commitment(v) - c*Commitment(ONES), where Commitment(ONES) is the sum
/// of the column generators (public, precomputable).
pub fn shift_commitment_by_constant<G: CurveGroup>(
    commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    constant: G::ScalarField,
) -> MatrixCommitment<G> {
    let ones_commitment: G = params.col_generators.iter().map(|g| G::from(*g)).sum();
    let shift = ones_commitment * constant;
    MatrixCommitment {
        row_commitments: commitment.row_commitments.iter().map(|c| *c - shift).collect(),
        n_row: commitment.n_row,
        n_col: commitment.n_col,
    }
}
