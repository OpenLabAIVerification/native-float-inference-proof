use crate::goldilocks::{challenge_goldilocks2, Goldilocks, Ext};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::base::{verify_batch_two, verify_matmul_public_b, BatchTwoProof, MatmulPublicBProof};
use crate::stark::attn::ext::{
    verify_batch_two_ext, verify_matmul_public_b_ext, BatchTwoProofExt, MatmulPublicBProofExt,
};
use crate::sumcheck::{self, SumcheckProof};
use crate::sumcheck_ext::{self, eval_ext_mle, Sumcheck3ExtProof, SumcheckExtProof};
use crate::transcript::Transcript;
use crate::wide;
use ark_ff::Field as _;
use ark_ff::PrimeField;

type Bn = Goldilocks;
type En = Ext;

// ---------------------------------------------------------------------------
// Sum of squares, commit-nothing: Σ_x f(x)² = S, reduced to a claim on f.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SumsqProof<F: PrimeField> {
    pub sumcheck: SumcheckProof<F>,
    /// f(point) revealed: the sum-check only binds f(point)², so the prover
    /// discloses the root; its sign is pinned by the upstream binding of the
    /// returned claim.
    pub f_final: F,
}

/// Verifier: checks the sum-check reduces to `f_final²` and returns `f(point) =
/// f_final`.
pub fn verify_sumsq_virtual<F: PrimeField>(
    claimed_sum: F,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &SumsqProof<F>,
) -> Option<EvalClaim<F>> {
    let (point, expected) = sumcheck::verify(claimed_sum, n_vars, &proof.sumcheck, transcript).ok()?;
    if expected != proof.f_final * proof.f_final {
        return None;
    }
    Some(EvalClaim { point, value: proof.f_final })
}

// ---------------------------------------------------------------------------
// RMSNorm, commit-nothing: y_claim → x_claim.
// ---------------------------------------------------------------------------

/// Public per-row RMSNorm parameters (all public/revealed).
#[derive(Clone, Copy, Debug)]
pub struct RmsNormParams {
    pub n_col: usize,       // log2 row width
    pub in_frac: u32,       // input entries' frac bits
    pub r_frac: u32,        // rsqrt approximation frac bits
    pub eps_magnitude: u64, // eps integer at ms_frac = 2*in_frac + n_col
    pub accuracy_bits: u32, // rsqrt relative-accuracy bound
}

pub const MEAN_SQUARE_HEADROOM_BITS: u32 = 13;

impl RmsNormParams {

    pub fn is_admissible(&self) -> bool {
        self.n_col <= zkml_verifier::sound_inference::MAX_LOG2_DIM
            && self.in_frac <= crate::resident::reduce::FRAC_DOMAIN_MAX
            && self.r_frac <= crate::resident::reduce::FRAC_DOMAIN_MAX
            && self.ms_frac() <= crate::resident::reduce::FRAC_DOMAIN_MAX
    }

    pub fn ms_frac(&self) -> u32 {
        2 * self.in_frac + self.n_col as u32
    }

    pub fn s_mag_bits<F: PrimeField>(&self) -> u32 {
        let _ = wide::effective_magnitude_bound_ceiling::<F>(); // documents the F dependence
        self.ms_frac().saturating_add(MEAN_SQUARE_HEADROOM_BITS)
    }

    pub fn max_in_frac<F: PrimeField>(n_col: usize) -> u32 {
        wide::effective_magnitude_bound_ceiling::<F>()
            .saturating_sub(MEAN_SQUARE_HEADROOM_BITS)
            .saturating_sub(n_col as u32)
            / 2
    }

    /// The non-panicking probe form of [`Self::prove_rsqrt_at`], for the callers
    /// that SEARCH for a workable `r_frac`.
    pub fn check_rsqrt_at<F: PrimeField>(&self, s: F, r_magnitude: u64, ms_frac: u32) -> bool {
        debug_assert_eq!(ms_frac, self.ms_frac(), "caller's ms_frac disagrees with the statement's");
        crate::rsqrt::check_rsqrt_approx(
            s, r_magnitude, self.r_frac, ms_frac, self.accuracy_bits, self.s_mag_bits::<F>(),
        )
    }

    /// Absorb every field of the statement under a tagged, length-framed domain
    /// separator, BEFORE the first challenge derived from it.
    ///
    /// # Why this exists
    ///
    /// `RmsNormParams` was an UNBOUND PUBLIC PARAMETER: exhaustively grepped, no
    /// absorb site anywhere in the repo took `in_frac` / `r_frac` /
    /// `eps_magnitude` / `accuracy_bits`, and no verifier recomputed them. Five
    /// holes of exactly this shape were closed in two weeks (`WideExpConfig`,
    /// cast `frac_bits`, `AttnPublic`, `LayerLeafFracs`, and the RMSNorm row-scale
    /// VECTOR under `ROWSCALE_TAG`): and the parameters that DERIVE that vector
    /// were missed by all five. `stark::norm` absorbs `sum_sq` and the derived
    /// `r_field`, which is not a binding on `r_frac`: each side computes
    /// `r_field` from its own copy, so the absorb records that they agree, which
    /// is the premise and not the conclusion.
    ///
    /// Absorption is the WEAKER half. Where the verifier holds the frac of the
    /// buffer being normalized it must use [`Self::check_bound_to`] instead, and
    /// derive `in_frac` by EQUALITY: under-declaring is the attack, so
    /// "declared ≤ analytic" is the wrong direction on its own.
    pub fn absorb(&self, transcript: &mut Transcript) {
        transcript.absorb_bytes(RMSNORM_PARAMS_TAG);
        transcript.absorb_u64s(&self.encode());
    }

    /// The canonical, length-framed word encoding [`Self::absorb`] commits to.
    /// The leading length keeps two different `RmsNormParams` *lists* from
    /// serialising the same way (see [`absorb_rms_params_list`]).
    pub fn encode(&self) -> [u64; 5] {
        [
            self.n_col as u64,
            self.in_frac as u64,
            self.r_frac as u64,
            self.eps_magnitude,
            self.accuracy_bits as u64,
        ]
    }

    pub fn check_bound_to(&self, n_col: usize, in_frac: u32, accuracy_bits: u32) -> Result<(), RmsParamFault> {
        self.check_geometry_bound_to(n_col, in_frac)?;
        if self.accuracy_bits != accuracy_bits {
            return Err(RmsParamFault::Accuracy { declared: self.accuracy_bits, derived: accuracy_bits });
        }
        Ok(())
    }

    pub fn check_geometry_bound_to(&self, n_col: usize, in_frac: u32) -> Result<(), RmsParamFault> {
        if self.accuracy_bits < RSQRT_ACCURACY_BITS {
            return Err(RmsParamFault::Accuracy {
                declared: self.accuracy_bits,
                derived: RSQRT_ACCURACY_BITS,
            });
        }
        if self.n_col != n_col {
            return Err(RmsParamFault::NCol { declared: self.n_col, derived: n_col });
        }
        if self.in_frac != in_frac {
            return Err(RmsParamFault::InFrac { declared: self.in_frac, derived: in_frac });
        }
        if self.eps_magnitude != RMSNORM_EPS_MAGNITUDE {
            return Err(RmsParamFault::Eps { declared: self.eps_magnitude, derived: RMSNORM_EPS_MAGNITUDE });
        }
        Ok(())
    }

}

/// The public epsilon integer, at `ms_frac`. Every construction site in the repo
/// uses `1`; naming it makes [`RmsNormParams::check_bound_to`] an equality
/// against a constant instead of a parameter a prover chooses.
pub const RMSNORM_EPS_MAGNITUDE: u64 = 1;

pub const RSQRT_ACCURACY_BITS: u32 = crate::rsqrt::MIN_RSQRT_ACCURACY_BITS;

/// Domain separator for [`RmsNormParams::absorb`]. Follows the
/// `zkml/<name>/vN` convention `scale.rs` states.
pub const RMSNORM_PARAMS_TAG: &[u8] = b"zkml/rmsnorm-params/v1";

/// Absorb a whole LIST of RMSNorm statements (one per layer) under one tag, with
/// the list length framed first so that `[a]` and `[a, a]` cannot collide, and
/// so that a per-layer list cannot be re-segmented.
pub fn absorb_rms_params_list(transcript: &mut Transcript, params: &[RmsNormParams]) {
    transcript.absorb_bytes(RMSNORM_PARAMS_TAG);
    let mut words = Vec::with_capacity(1 + params.len() * 5);
    words.push(params.len() as u64);
    for p in params {
        words.extend_from_slice(&p.encode());
    }
    transcript.absorb_u64s(&words);
}

/// Which field of an [`RmsNormParams`] failed its equality derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmsParamFault {
    NCol { declared: usize, derived: usize },
    InFrac { declared: u32, derived: u32 },
    Eps { declared: u64, derived: u64 },
    Accuracy { declared: u32, derived: u32 },
}

#[derive(Clone, Debug)]
pub struct RmsNormChainedProof<F: PrimeField> {
    pub sum_sq: F,
    pub sumsq: SumsqProof<F>,
    pub r_magnitude: u64,
    pub batch: BatchTwoProof<F>,
}

/// Verifier for `prove_rmsnorm_chained`.
pub fn verify_rmsnorm_chained<F: PrimeField>(
    p: &RmsNormParams,
    y_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &RmsNormChainedProof<F>,
) -> Option<EvalClaim<F>> {
    if y_claim.point.len() != p.n_col {
        return None;
    }
    p.absorb(transcript);
    let x_claim_a = verify_sumsq_virtual(proof.sum_sq, p.n_col, transcript, &proof.sumsq)?;

    let ms_frac = p.ms_frac();
    let eps_field: F = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let s_field = proof.sum_sq * wide::pow2::<F>(-(p.n_col as i32)) + eps_field;
    if !crate::rsqrt::check_rsqrt_approx(
        s_field, proof.r_magnitude, p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<F>(),
    ) {
        return None;
    }
    let r_field: F = wide::fixed_point_to_field(false, proof.r_magnitude, p.r_frac);
    transcript.absorb_field_elements(&[proof.sum_sq, r_field]);

    let x_b_val = y_claim.value * r_field.inverse()?;
    verify_batch_two(p.n_col, &x_claim_a.point, x_claim_a.value, &y_claim.point, x_b_val, transcript, &proof.batch)
}

// ---------------------------------------------------------------------------
// RoPE, commit-nothing: y_claim → x_claim through a fixed public rotation.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RopeChainedProof<F: PrimeField> {
    pub matmul: MatmulPublicBProof<F>,
}

/// Verifier for `prove_rope_chained`.
pub fn verify_rope_chained<F: PrimeField>(
    rope: &Matrix<F>,
    y_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &RopeChainedProof<F>,
) -> Option<EvalClaim<F>> {
    verify_matmul_public_b(0, rope, y_claim, transcript, &proof.matmul)
}

// ---------------------------------------------------------------------------
// STARK bet, WS4: RMSNorm + RoPE on EXTENSION challenges. Witness in base
// Goldilocks; the claim point/value in GF(p²). The rsqrt residual check stays
// entirely in base (Σx² is a revealed base scalar, so `s` and `r` are base);
// only the reduced claims move to the extension.
// ---------------------------------------------------------------------------

pub use crate::goldilocks::lift as lift_n;

/// eq(z, ·) weights over the extension, z[0] = LSB (sum-check order).
pub use crate::goldilocks::eq_weights as eq_ext;

#[derive(Clone, Debug)]
pub struct SumsqProofExt {
    pub sumcheck: SumcheckExtProof,
    pub f_final: En,
}

/// Verifier for `prove_sumsq_virtual_ext`.
pub fn verify_sumsq_virtual_ext(
    claimed_sum: Bn,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &SumsqProofExt,
) -> Option<EvalClaim<En>> {
    let (point, expected) = sumcheck_ext::verify(claimed_sum, n_vars, &proof.sumcheck, transcript)?;
    if expected != proof.f_final * proof.f_final {
        return None;
    }
    Some(EvalClaim { point, value: proof.f_final })
}

#[derive(Clone, Debug)]
pub struct RmsNormChainedProofExt {
    pub sum_sq: Bn,
    pub sumsq: SumsqProofExt,
    pub r_magnitude: u64,
    pub batch: BatchTwoProofExt,
}

/// Verifier for `prove_rmsnorm_chained_ext`.
pub fn verify_rmsnorm_chained_ext(
    p: &RmsNormParams,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
    proof: &RmsNormChainedProofExt,
) -> Option<EvalClaim<En>> {
    if y_claim.point.len() != p.n_col {
        return None;
    }
    p.absorb(transcript);
    let x_claim_a = verify_sumsq_virtual_ext(proof.sum_sq, p.n_col, transcript, &proof.sumsq)?;

    let ms_frac = p.ms_frac();
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let s_field = proof.sum_sq * wide::pow2::<Bn>(-(p.n_col as i32)) + eps_field;
    if !crate::rsqrt::check_rsqrt_approx(
        s_field, proof.r_magnitude, p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<Bn>(),
    ) {
        return None;
    }
    let r_field: Bn = wide::fixed_point_to_field(false, proof.r_magnitude, p.r_frac);
    transcript.absorb_field_elements(&[proof.sum_sq, r_field]);

    let x_b_val: En = y_claim.value * lift_n(r_field.inverse()?);
    verify_batch_two_ext(p.n_col, &x_claim_a.point, x_claim_a.value, &y_claim.point, x_b_val, transcript, &proof.batch)
}

#[derive(Clone, Debug)]
pub struct RmsNormMatrixProofExt {
    pub sum_sq: Vec<Bn>,          // per row
    pub r_magnitude: Vec<u64>,    // per row
    pub sumsq3: Sumcheck3ExtProof,
    pub x_final_a: En,
    pub y_sumcheck: SumcheckExtProof,
    pub x_final_b: En,
    pub batch: BatchTwoProofExt,
}

/// Verifier for `prove_rmsnorm_matrix_chained_ext`.
pub fn verify_rmsnorm_matrix_chained_ext(
    p: &RmsNormParams,
    n_row_vars: usize,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
    proof: &RmsNormMatrixProofExt,
) -> Option<EvalClaim<En>> {
    // §5.6 ROW 5: THE SCREEN GOES ABOVE THE SHIFT, NOT BELOW IT. The arity pin
    // below does bound `p.n_col`, and the in-body comment further down says so ,
    // but it says it one line too late: `1usize << p.n_col` is evaluated FIRST
    // and panics in debug at `n_col >= 64`. Release masked the shift and then
    // failed closed, which is why this only ever showed up as a debug/release
    // divergence. `n_row_vars` is the caller's, not the wire's, but it is shifted
    // and added here too, so it is bounded by the same ceiling rather than by
    // trust in today's callers.
    if !p.is_admissible() || n_row_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM {
        return None;
    }
    let (rows, cols) = (1usize << n_row_vars, 1usize << p.n_col);
    if y_claim.point.len() != n_row_vars + p.n_col
        || proof.sum_sq.len() != rows
        || proof.r_magnitude.len() != rows
    {
        return None;
    }

    if p.eps_magnitude != RMSNORM_EPS_MAGNITUDE || p.accuracy_bits < RSQRT_ACCURACY_BITS {
        return None;
    }
    p.absorb(transcript);
    let ms_frac = p.ms_frac();
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    // Per-row rsqrt correctness (public check on the revealed sum_sq_r, r_r).
    let mut r_field = Vec::with_capacity(rows);
    for r in 0..rows {
        let s_field = proof.sum_sq[r] * wide::pow2::<Bn>(-(p.n_col as i32)) + eps_field;
        if !crate::rsqrt::check_rsqrt_approx(
            s_field, proof.r_magnitude[r], p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<Bn>(),
        ) {
            return None;
        }
        r_field.push(wide::fixed_point_to_field::<Bn>(false, proof.r_magnitude[r], p.r_frac));
    }
    transcript.absorb_field_elements(&proof.sum_sq);
    transcript.absorb_field_elements(&r_field);

    // (a) verify the sumsq RLC: claimed_sum = Σ_r eq(τ,r)·sum_sq_r.
    let tau: Vec<En> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau = eq_ext(&tau);
    let claimed_a: En = (0..rows).map(|r| eq_tau[r] * lift_n(proof.sum_sq[r])).sum();
    let n_vars = n_row_vars + p.n_col;
    let (kpt_a, expected_a) = sumcheck_ext::verify3_ext(claimed_a, n_vars, &proof.sumsq3, transcript)?;
    let a_vec: Vec<En> = (0..rows * cols).map(|i| eq_tau[i / cols]).collect();
    let a_final = eval_ext_mle(&a_vec, &kpt_a);
    if expected_a != a_final * proof.x_final_a * proof.x_final_a {
        return None;
    }
    let x_claim_a = EvalClaim { point: kpt_a, value: proof.x_final_a };

    // (b) verify y = x·r against the public weight w.
    let eq_rho = eq_ext(&y_claim.point);
    let w: Vec<En> = (0..rows * cols).map(|i| eq_rho[i] * lift_n(r_field[i / cols])).collect();
    let (kpt_b, expected_b) = sumcheck_ext::verify_ext(y_claim.value, n_vars, &proof.y_sumcheck, transcript)?;
    let w_final = eval_ext_mle(&w, &kpt_b);
    if expected_b != w_final * proof.x_final_b {
        return None;
    }
    let x_claim_b = EvalClaim { point: kpt_b, value: proof.x_final_b };

    verify_batch_two_ext(n_vars, &x_claim_a.point, x_claim_a.value, &x_claim_b.point, x_claim_b.value, transcript, &proof.batch)
}

#[derive(Clone, Debug)]
pub struct RopeChainedProofExt {
    pub matmul: MatmulPublicBProofExt,
}

/// Verifier for `prove_rope_chained_ext`.
pub fn verify_rope_chained_ext(
    rope: &Matrix<Bn>,
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
    proof: &RopeChainedProofExt,
) -> Option<EvalClaim<En>> {
    verify_matmul_public_b_ext(0, rope, y_claim, transcript, &proof.matmul)
}
