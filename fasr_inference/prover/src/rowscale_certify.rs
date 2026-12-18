use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::resident::reduce::{eq_at, eq_weights_ext, lift};
use crate::stark::norm::RmsNormParams;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;

pub use zkml_reduction::rowscale_certify::{
    absorb_sum_sq, row_selector_eval, rowscale_cert_version, site_params,
    verify_rowscale_certificate, RowScaleCertProof, CERT_ACCURACY_BITS, CERT_EPS_MAGNITUDE,
    SUMSQ_TAG,
};
#[cfg(any(test, feature = "test-support"))]
pub use zkml_reduction::rowscale_certify::RowScaleCertOverride;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// **Prove that a site's public row scale is the reciprocal square root of the
/// buffer it normalizes.**
///
/// `x` is the RESIDENT buffer the site normalizes (`rows × cols`, row-major,
/// `rows = 2^n_row_vars`, `cols = 2^rms.n_col`). `rms` carries the site's public
/// geometry; `rms.r_frac` must be the row scale's own leaf exponent
/// (`scale::leaf_frac`), because the verifier reads the row magnitudes off the
/// public vector at that exponent.
///
/// Returns the induced `x` claim: which the caller MUST discharge: and the
/// certificate.
pub fn prove_rowscale_certificate(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    rms: &RmsNormParams,
    n_row_vars: usize,
    t: &mut Transcript,
) -> (EvalClaim<E>, RowScaleCertProof) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << rms.n_col);
    assert_eq!(x.len(), rows * cols, "rowscale certificate shape");

    // (1) the device fold. Only the per-row scalars cross D->H. This is the ONLY
    // correct source for `sum_sq`: see [`prove_rowscale_certificate_with_sum_sq`].
    let sum_sq = p.rowdot(x, x, rows, cols);
    prove_rowscale_certificate_with_sum_sq(p, x, rms, n_row_vars, sum_sq, t)
}

/// [`prove_rowscale_certificate`] with the per-row `sum_sq` supplied by the
/// caller.
///
/// **PRIVATE ON PURPOSE**, exactly as `resident::reduce::drmsnorm_reduce_with_dot`
/// is, and for the same reason: two callers want it and neither should be able to
/// reach it from outside this module: the public wrapper above (which computes
/// `sum_sq` with `p.rowdot`, the only correct source), and the tamper gate, which
/// plays a LYING PROVER that reveals the mean square a forged row scale needs and
/// then runs an honest sum-check over the real `x`.
///
/// That attack is the ONLY way to test the (a) RLC, and a post-hoc edit of
/// [`RowScaleCertProof::sum_sq`] cannot simulate it: `sum_sq` is absorbed BEFORE
/// `τ_a` is squeezed, so bumping it merely re-randomizes every later challenge
/// and the proof dies at the round-0 target with nothing isolated. Feeding the
/// lie in HERE keeps the rsqrt certificate discharging honestly against it: the
/// gate asserts exactly that, clause by clause: and leaves the RLC as the one
/// check that can reject.
///
/// Exposing it publicly would let a production caller hand in a `sum_sq` from
/// some other buffer and get a proof that only the RLC rejects; a caller that
/// already holds the row sums should pay the second fold rather than take that
/// footgun.
fn prove_rowscale_certificate_with_sum_sq(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    rms: &RmsNormParams,
    n_row_vars: usize,
    sum_sq: Vec<B>,
    t: &mut Transcript,
) -> (EvalClaim<E>, RowScaleCertProof) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << rms.n_col);
    assert_eq!(x.len(), rows * cols, "rowscale certificate shape");
    assert_eq!(sum_sq.len(), rows, "one sum of squares per row");
    let _g = crate::profile::scope("rowscale.certify");

    // (2) the reveal enters the transcript before the challenge that binds it.
    absorb_sum_sq(t, &sum_sq);

    // (4) bind `sum_sq` to `x` by an RLC over rows at a FRESH point.
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(t)).collect();
    let eq_tau_a = eq_weights_ext(&tau_a);
    // The public row selector, as a resident ext operand. This is the tensor
    // product `eq(τ_a) ⊗ 1`, and it is formed on the host and uploaded for the
    // reason `resident::reduce::tensor_ext_operand` states: `GpuPipeline` has no
    // kernel that expands `rows + cols` scalars into the product on-device.
    let a_host: Vec<E> = (0..rows * cols).map(|i| eq_tau_a[i / cols]).collect();
    let a_dev = p.upload_ext(&a_host);
    let xe = p.lift_ext_resident(x);
    let rs = p.sumcheck3_resident(&a_dev, &xe, &xe, t);
    // COMPLETENESS, in debug only: the sum-check must discharge the RLC of `x`'s
    // TRUE row sums of squares.
    //
    // It is stated against a re-fold and NOT against the `sum_sq` argument, and
    // the difference is not pedantry: it was a REAL debug-only failure. Comparing
    // to the argument makes the assertion "the prover told the truth", which is
    // exactly what the lying-prover gate is built to violate: the whole suite was
    // green in release and this one test panicked in debug. The property that
    // actually belongs here is about the sum-check, and it holds for the honest
    // and the lying caller alike.
    #[cfg(debug_assertions)]
    {
        let truth = p.rowdot(x, x, rows, cols);
        debug_assert_eq!(
            rs.claimed_sum,
            (0..rows).map(|r| eq_tau_a[r] * lift(truth[r])).sum::<E>(),
            "the (a) sum-check must discharge the RLC of x's TRUE row sums of squares"
        );
    }

    (
        EvalClaim { point: rs.point.clone(), value: rs.g_final },
        RowScaleCertProof { sum_sq, sumsq3: rs.proof, x_final: rs.g_final },
    )
}
