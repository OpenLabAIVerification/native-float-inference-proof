use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::matmul::EvalClaim;
use crate::resident::reduce::{eq_at, eq_weights_ext, lift};
use crate::stark::norm::RmsNormParams;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Domain tag for the per-row sum-of-squares reveal. Distinct from
/// `resident::reduce::ROWSCALE_TAG`: the two vectors are absorbed at the same
/// site, in the same transcript, and a shared tag would let one be read as the
/// other under a length-only framing.
pub const SUMSQ_TAG: &[u8] = b"zkml/rowscale-sumsq/v1";

/// The certificate. `sum_sq` is the only reveal; everything else is a sum-check
/// transcript or a value the verifier recomputes.
#[derive(Clone, Debug)]
pub struct RowScaleCertProof {

    pub sum_sq: Vec<B>,
    /// The degree-3 RLC binding `sum_sq` to `x` at a fresh `τ_a`.
    pub sumsq3: Sumcheck3ExtProof,
    /// `x`'s MLE at that sum-check's point: the claim the caller must discharge.
    pub x_final: E,
}

pub fn absorb_sum_sq(t: &mut Transcript, sum_sq: &[B]) {
    t.absorb_bytes(SUMSQ_TAG);
    t.absorb_u64s(&[sum_sq.len() as u64]);
    t.absorb_field_elements(sum_sq);
}

pub fn row_selector_eval(tau_a: &[E], pt: &[E], n_col_vars: usize) -> E {
    eq_at(tau_a, &pt[n_col_vars..])
}

/// **Verify the row-scale certificate.** Total: every malformed or hostile input
/// is a `None`, never a panic.
///
/// `rf` is the site's PUBLIC row scale: the same vector the site's
/// `rowscale_reduce` rebuilds its operand from. Returns the `x` claim the caller
/// must discharge, or `None`.
///
/// # The totality claim above was FALSE until §5.6 row 4
///
/// This doc said "never a panic" verbatim while the first statement of the body
/// was `1usize << rms.n_col` (debug panic at 64) and the fourth was
/// `pow2(-(rms.n_col as i32))` (**release** panic at 1024): both on a wire field
/// that nothing here constrained, and `n_row_vars + rms.n_col` could wrap. The
/// three callers all happen to build `rms` with `site_params(n_model_vars, …)`,
/// which is a property of today's callers and not of this function. Where a doc
/// claims totality the code does not have, the code is what moves.
pub fn verify_rowscale_certificate(
    rms: &RmsNormParams,
    rf: &[B],
    n_row_vars: usize,
    t: &mut Transcript,
    proof: &RowScaleCertProof,
) -> Option<EvalClaim<E>> {
    if !rms.is_admissible() || n_row_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM {
        return None;
    }
    let rows = 1usize << n_row_vars;
    let n_vars = n_row_vars + rms.n_col;
    if proof.sum_sq.len() != rows || rf.len() != rows {
        return None;
    }
    let ms_frac = rms.ms_frac();
    let eps_field: B = crate::wide::fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = crate::wide::pow2::<B>(-(rms.n_col as i32));

    // (3) the per-row rsqrt certificate, challenge-free.
    //
    // The row magnitude is DERIVED from the public row scale rather than
    // revealed: `r_i` is an exact positive dyadic at `rms.r_frac` (which is
    // itself `scale::leaf_frac(rf)` on every honest call), so its integer form
    // is a function of the vector every other part of the site already uses. A
    // row that is not such a dyadic is refused here: the same refusal
    // `resident::attn::sound::row_scales_are_positive_dyadics` makes, arrived at
    // independently, so this certificate does not depend on that screen having
    // run.
    for r in 0..rows {
        let (sign, r_mag) =
            crate::wide::decompose_exact_dyadic::<B>(rf[r], rms.r_frac, crate::scale::LEAF_MAG_MAX)?;
        if sign || r_mag == 0 {
            return None;
        }
        let s_field = proof.sum_sq[r] * inv_n + eps_field;
        if !rms.check_rsqrt_at::<B>(s_field, r_mag, ms_frac) {
            return None;
        }
    }

    // (2) the same absorb, at the same point in the stream.
    absorb_sum_sq(t, &proof.sum_sq);

    // (4) the RLC. `claimed` is built from the REVEALED vector, so the sum-check
    // is what forces that vector to be `x`'s true row sums of squares.
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(t)).collect();
    let eq_tau_a = eq_weights_ext(&tau_a);
    let claimed: E = (0..rows).map(|r| eq_tau_a[r] * lift(proof.sum_sq[r])).sum();
    let (pt, expected) = verify3_ext(claimed, n_vars, &proof.sumsq3, t)?;
    if expected != row_selector_eval(&tau_a, &pt, rms.n_col) * proof.x_final * proof.x_final {
        return None;
    }
    Some(EvalClaim { point: pt, value: proof.x_final })
}

pub const V4_ROWSCALE_CERT: u32 = 0;

/// Name of the refusal when the environment's `ZKML_ROWSCALE_CERT` differs from
/// [`V4_ROWSCALE_CERT`] at statement version 4.
pub const NAME_V4_CERT_ENV: &str = "ZKML_ROWSCALE_CERT differs from the statement's row-scale protocol version";

pub fn v4_cert_env_screen(env: Option<&str>) -> Result<(), &'static str> {
    match env.map(str::trim) {
        None | Some("") => Ok(()),
        Some(v) if v.parse::<u32>().is_ok_and(|n| n == V4_ROWSCALE_CERT) => Ok(()),
        Some(_) => Err(NAME_V4_CERT_ENV),
    }
}

/// [`v4_cert_env_screen`] on the process environment.
pub fn v4_cert_env_check() -> Result<(), &'static str> {
    v4_cert_env_screen(std::env::var("ZKML_ROWSCALE_CERT").ok().as_deref())
}

pub fn rowscale_cert_version() -> u32 {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = RowScaleCertOverride::get() {
        return v;
    }
    // Statement version 4: a statement constant, never the environment's.
    if crate::skel::v4port::active() {
        return V4_ROWSCALE_CERT;
    }
    match std::env::var("ZKML_ROWSCALE_CERT") {
        Err(_) => 0,
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "1" => 1,
            other => panic!(
                "ZKML_ROWSCALE_CERT={other:?} is not a known row-scale protocol version \
                 (expected 0 or 1)"
            ),
        },
    }
}

pub const CERT_ACCURACY_BITS: u32 = crate::rsqrt::MIN_RSQRT_ACCURACY_BITS;

/// The protocol's `eps_magnitude`: `1` at `ms_frac`, matching `rms_site_at`'s
/// own derivation (`resident/model/train_sound.rs:1080`).
pub const CERT_EPS_MAGNITUDE: u64 = 1;

pub fn site_params(n_model_vars: usize, in_frac: u32, rf: &[B]) -> Option<RmsNormParams> {
    Some(RmsNormParams {
        n_col: n_model_vars,
        in_frac,
        r_frac: crate::scale::leaf_frac(rf)?.get(),
        eps_magnitude: CERT_EPS_MAGNITUDE,
        accuracy_bits: CERT_ACCURACY_BITS,
    })
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CERT_OVERRIDE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct RowScaleCertOverride(Option<u32>);

#[cfg(any(test, feature = "test-support"))]
impl RowScaleCertOverride {
    pub fn on() -> Self {
        Self(CERT_OVERRIDE.with(|c| c.replace(Some(1))))
    }
    pub fn get() -> Option<u32> {
        CERT_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for RowScaleCertOverride {
    fn drop(&mut self) {
        CERT_OVERRIDE.with(|c| c.set(self.0));
    }
}
