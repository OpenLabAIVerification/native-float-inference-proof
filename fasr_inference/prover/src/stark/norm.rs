use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::base::{
    prove_batch_two, prove_matmul_public_b, verify_batch_two, verify_matmul_public_b, BatchTwoProof,
    MatmulPublicBProof,
};
use crate::sumcheck::{self, SumcheckProof};
use crate::transcript::Transcript;
use crate::wide;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;

fn mle<F: PrimeField>(n_vars: usize, evals: Vec<F>) -> DenseMultilinearExtension<F> {
    DenseMultilinearExtension::from_evaluations_vec(n_vars, evals)
}

// ---------------------------------------------------------------------------
// Sum of squares, commit-nothing: Σ_x f(x)² = S, reduced to a claim on f.
// ---------------------------------------------------------------------------

/// Prove `Σ_x f(x)² = claimed_sum`, reduce to a claim `f(point)`.
pub fn prove_sumsq_virtual<F: PrimeField>(
    f: &[F],
    n_vars: usize,
    transcript: &mut Transcript,
) -> (F, EvalClaim<F>, SumsqProof<F>) {
    let f_mle = mle(n_vars, f.to_vec());
    let (sum, sumcheck, point, f_final, f_final2) = sumcheck::prove(&f_mle, &f_mle, transcript);
    debug_assert_eq!(f_final, f_final2, "f against itself");
    (sum, EvalClaim { point, value: f_final }, SumsqProof { sumcheck, f_final })
}

pub use zkml_reduction::stark::norm::{
    absorb_rms_params_list, verify_rmsnorm_chained, verify_rmsnorm_chained_ext,
    verify_rmsnorm_matrix_chained_ext, verify_rope_chained, verify_rope_chained_ext,
    verify_sumsq_virtual, verify_sumsq_virtual_ext, RmsNormChainedProof, RmsNormChainedProofExt,
    RmsNormMatrixProofExt, RmsNormParams, RmsParamFault, RopeChainedProof, RopeChainedProofExt,
    SumsqProof, SumsqProofExt, MEAN_SQUARE_HEADROOM_BITS, RMSNORM_EPS_MAGNITUDE,
    RMSNORM_PARAMS_TAG, RSQRT_ACCURACY_BITS,
};
pub(crate) use zkml_reduction::stark::norm::{eq_ext, lift_n};

pub trait RmsNormProve {
    /// [`crate::reduce::prove_rsqrt_approx`] with EVERY parameter taken from the
    /// statement, so no call site can hand-write the magnitude bound (or drift on
    /// `ms_frac`). `ms_frac` stays an argument only so the caller's own copy is
    /// cross-checked; production passes the one it already computed.
    fn prove_rsqrt_at<F: PrimeField>(&self, s: F, s_real: f64, ms_frac: u32) -> u64;
}

impl RmsNormProve for RmsNormParams {
    fn prove_rsqrt_at<F: PrimeField>(&self, s: F, s_real: f64, ms_frac: u32) -> u64 {
        debug_assert_eq!(ms_frac, self.ms_frac(), "caller's ms_frac disagrees with the statement's");
        crate::reduce::prove_rsqrt_approx(s, s_real, self.r_frac, ms_frac, self.accuracy_bits, self.s_mag_bits::<F>())
    }
}

/// Prover: reduce a claim on the RMSNorm output `y` to a claim on the input `x`.
/// `x_evals` is the (virtual) input row; `x_real` the prover's real values (for
/// the mean-square, since rsqrt needs real analysis).
pub fn prove_rmsnorm_chained<F: PrimeField>(
    x_evals: &[F],
    x_real: &[f64],
    p: &RmsNormParams,
    y_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, RmsNormChainedProof<F>) {
    assert_eq!(x_evals.len(), 1usize << p.n_col);
    assert_eq!(y_claim.point.len(), p.n_col);
    // T10: the statement is FIXED before the first challenge derived from it.
    p.absorb(transcript);

    // 1. Σx² bound to x (commit-nothing), giving x-claim A.
    let (sum_sq, x_claim_a, sumsq) = prove_sumsq_virtual(x_evals, p.n_col, transcript);

    // 2. s = mean-square + eps; rsqrt r revealed + range-checked residual.
    let ms_frac = p.ms_frac();
    let eps_field: F = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let s_field = sum_sq * wide::pow2::<F>(-(p.n_col as i32)) + eps_field;
    let n = x_real.len() as f64;
    let s_real = x_real.iter().map(|v| v * v).sum::<f64>() / n + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
    let r_magnitude = p.prove_rsqrt_at(s_field, s_real, ms_frac);
    let r_field: F = wide::fixed_point_to_field(false, r_magnitude, p.r_frac);
    transcript.absorb_field_elements(&[sum_sq, r_field]);

    // 3. y = x·r  ⇒  x(ρ_y) = y(ρ_y)·r⁻¹, giving x-claim B.
    let x_b_val = y_claim.value * r_field.inverse().expect("rsqrt is nonzero");

    // 4. Fuse the two x-claims.
    let (x_claim, batch) = prove_batch_two(
        x_evals, p.n_col, &x_claim_a.point, x_claim_a.value, &y_claim.point, x_b_val, transcript,
    );
    (
        x_claim,
        RmsNormChainedProof {
            sum_sq, sumsq, r_magnitude, batch,
        },
    )
}

// ---------------------------------------------------------------------------
// RoPE, commit-nothing: y_claim → x_claim through a fixed public rotation.
// ---------------------------------------------------------------------------

/// Prover: reduce a claim on `y = x · R` (R the public rotation, shape d×d) to a
/// claim on `x`. `x` is the (virtual) 1×d row; `rope` is the public matrix.
pub fn prove_rope_chained<F: PrimeField>(
    x: &Matrix<F>,
    rope: &Matrix<F>,
    y_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, RopeChainedProof<F>) {
    let (x_claim, matmul) = prove_matmul_public_b(x, rope, y_claim, transcript);
    (x_claim, RopeChainedProof { matmul })
}

// ---------------------------------------------------------------------------
// STARK bet, WS4: RMSNorm + RoPE on EXTENSION challenges. Witness in base
// Goldilocks; the claim point/value in GF(p²). The rsqrt residual check stays
// entirely in base (Σx² is a revealed base scalar, so `s` and `r` are base);
// only the reduced claims move to the extension.
// ---------------------------------------------------------------------------

use crate::goldilocks::{challenge_goldilocks2, Goldilocks, Ext};
use crate::stark::attn::ext::{
    prove_batch_two_ext, prove_matmul_public_b_ext, verify_batch_two_ext, verify_matmul_public_b_ext, BatchTwoProofExt,
    MatmulPublicBProofExt,
};
use crate::sumcheck_ext::{self, eval_ext_mle, Sumcheck3ExtProof, SumcheckExtProof};
use ark_ff::Field as _;

type Bn = Goldilocks;
type En = Ext;

/// Extension `prove_sumsq_virtual`: Σ_x f(x)² via a sum-check of the base `f`
/// against itself, with GF(p²) challenges (round 0 in base). Reveals f(point).
pub fn prove_sumsq_virtual_ext(f: &[Bn], _n_vars: usize, transcript: &mut Transcript) -> (Bn, EvalClaim<En>, SumsqProofExt) {
    let (sum, sumcheck, point, f_final, f_final2) = sumcheck_ext::prove(f, f, transcript);
    debug_assert_eq!(f_final, f_final2, "f against itself");
    (sum, EvalClaim { point, value: f_final }, SumsqProofExt { sumcheck, f_final })
}

/// Extension `prove_rmsnorm_chained`.
pub fn prove_rmsnorm_chained_ext(
    x_evals: &[Bn],
    x_real: &[f64],
    p: &RmsNormParams,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
) -> (EvalClaim<En>, RmsNormChainedProofExt) {
    assert_eq!(x_evals.len(), 1usize << p.n_col);
    assert_eq!(y_claim.point.len(), p.n_col);
    p.absorb(transcript);

    let (sum_sq, x_claim_a, sumsq) = prove_sumsq_virtual_ext(x_evals, p.n_col, transcript);

    let ms_frac = p.ms_frac();
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let s_field = sum_sq * wide::pow2::<Bn>(-(p.n_col as i32)) + eps_field;
    let n = x_real.len() as f64;
    let s_real = x_real.iter().map(|v| v * v).sum::<f64>() / n + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
    let r_magnitude = p.prove_rsqrt_at(s_field, s_real, ms_frac);
    let r_field: Bn = wide::fixed_point_to_field(false, r_magnitude, p.r_frac);
    transcript.absorb_field_elements(&[sum_sq, r_field]);

    // y = x·r  ⇒  x(ρ_y) = y(ρ_y)·r⁻¹ (r base, y-value extension).
    let x_b_val: En = y_claim.value * lift_n(r_field.inverse().expect("rsqrt is nonzero"));

    let (x_claim, batch) =
        prove_batch_two_ext(x_evals, p.n_col, &x_claim_a.point, x_claim_a.value, &y_claim.point, x_b_val, transcript);
    (
        x_claim,
        RmsNormChainedProofExt { sum_sq, sumsq, r_magnitude, batch },
    )
}

/// Prover. `p.n_col` is the per-row column count; `n_row_vars` the row count.
pub fn prove_rmsnorm_matrix_chained_ext(
    x_evals: &[Bn],
    x_real: &[f64],
    p: &RmsNormParams,
    n_row_vars: usize,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
) -> (EvalClaim<En>, RmsNormMatrixProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << p.n_col);
    // M0-A budget bucket: "non-linearities" (RMSNorm row scale + rsqrt).
    let _bkt = crate::profile::scope_cpu("bkt.nonlin.rmsnorm");
    crate::profile::hist("bkt.nonlin.rmsnorm.elems", (n_row_vars + p.n_col) as u64, (rows * cols) as u128);
    assert_eq!(x_evals.len(), rows * cols);
    assert_eq!(y_claim.point.len(), n_row_vars + p.n_col, "y claim arity");
    p.absorb(transcript);
    let ms_frac = p.ms_frac();
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);

    // Per-row sum-of-squares + rsqrt (revealed, checked publicly).
    let (mut sum_sq, mut r_mag, mut r_field) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: Bn = row.iter().map(|&v| v * v).sum();
        let s_field = ss * wide::pow2::<Bn>(-(p.n_col as i32)) + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / cols as f64 + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
        sum_sq.push(ss);
        r_mag.push(rm);
        r_field.push(wide::fixed_point_to_field::<Bn>(false, rm, p.r_frac));
    }
    transcript.absorb_field_elements(&sum_sq);
    transcript.absorb_field_elements(&r_field);

    // (a) per-row sumsq binding via RLC over rows: Σ_r eq(τ,r)·Σ_c x[r,c]².
    let tau: Vec<En> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau = eq_ext(&tau);
    let a_vec: Vec<En> = (0..rows * cols).map(|i| eq_tau[i / cols]).collect();
    let xf: Vec<En> = x_evals.iter().map(|&v| lift_n(v)).collect();
    let (_sum_a, sumsq3, kpt_a, _a_final, x_final_a, _x_final_a2) =
        sumcheck_ext::prove3_ext(&a_vec, &xf, &xf, transcript);
    let x_claim_a = EvalClaim { point: kpt_a, value: x_final_a };

    let eq_rho = eq_ext(&y_claim.point);
    let w: Vec<En> = (0..rows * cols).map(|i| eq_rho[i] * lift_n(r_field[i / cols])).collect();
    let (_sum_b, y_sumcheck, kpt_b, _w_final, x_final_b) = sumcheck_ext::prove_ext(&w, &xf, transcript);
    let x_claim_b = EvalClaim { point: kpt_b, value: x_final_b };

    let (x_claim, batch) = prove_batch_two_ext(
        x_evals, n_row_vars + p.n_col, &x_claim_a.point, x_claim_a.value, &x_claim_b.point, x_claim_b.value, transcript,
    );
    (
        x_claim,
        RmsNormMatrixProofExt {
            sum_sq, r_magnitude: r_mag, sumsq3, x_final_a, y_sumcheck, x_final_b, batch,
        },
    )
}

/// Extension `prove_rope_chained` (public rotation via `matmul_public_b_ext`).
pub fn prove_rope_chained_ext(
    x: &Matrix<Bn>,
    rope: &Matrix<Bn>,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
) -> (EvalClaim<En>, RopeChainedProofExt) {
    // M0-A budget bucket: "attention extra" (RoPE is attention-only).
    let _bkt = crate::profile::scope_cpu("bkt.rope");
    crate::profile::hist("bkt.rope.elems", x.n_col_vars as u64, (x.evals.len() + rope.evals.len()) as u128);
    let (x_claim, matmul) = prove_matmul_public_b_ext(x, rope, y_claim, transcript);
    (x_claim, RopeChainedProofExt { matmul })
}
