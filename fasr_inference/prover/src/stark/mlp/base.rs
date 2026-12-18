use crate::hash_pcs::MultilinearPcs;
use crate::matmul::{EvalClaim, Matrix};
use crate::sumcheck::{self, SumcheckProof};
use crate::transcript::Transcript;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;

/// eq(z, ·) weights, z[0] = LSB (matches `sumcheck`/`hash_pcs` conventions).
use crate::goldilocks::eq_weights;

// ---------------------------------------------------------------------------
// A5: binding a prover-supplied lookup table, field-generically.
// ---------------------------------------------------------------------------

pub use zkml_reduction::stark::mlp::base::{
    faithful_silu_mag_admits, faithful_silu_spec, silu_ref, FAITHFUL_SILU_FRAC, FAITHFUL_SILU_MAG_BITS,
};

/// Field-generic twin of [`crate::stark::attn::ext::check_table_spec`]: see that
/// function for the full argument. Checks a PROVER-SUPPLIED table really is the
/// public map it claims:
///
///  1. `outputs[j] == spec(inputs[j])` for every j: the check whose absence is
///     this module's forgery;
///  2. `inputs` strictly increasing in canonical order, which is what makes the
///     table a FUNCTION (no duplicate input with two outputs, the hole the
///     post-reveal point move in `lookup.rs` deliberately leaves open);
///  3. equal, non-zero lengths.
///
/// It does NOT constrain WHICH inputs are in the table, and does not need to:
/// the gathered `values` vector is chained onward to a committed anchor, so a
/// table over a wrong alphabet simply fails to gather the true values.
///
/// It exists separately from the Goldilocks-typed original only because that one
/// is hard-typed and owned by another workstream; collapsing the two once
/// `stark::attn::ext`'s can take a type parameter is a mechanical follow-up.
/// `check_table_spec_matches_the_goldilocks_twin` pins them to each other.
pub fn check_table_spec<F: PrimeField>(table: &Table<F>, spec: &dyn Fn(F) -> F) -> bool {
    if table.inputs.is_empty() || table.inputs.len() != table.outputs.len() {
        return false;
    }
    for j in 1..table.inputs.len() {
        if table.inputs[j - 1].into_bigint() >= table.inputs[j].into_bigint() {
            return false;
        }
    }
    for (&i, &o) in table.inputs.iter().zip(&table.outputs) {
        if spec(i) != o {
            return false;
        }
    }
    true
}

/// Proof for one PCS-generic chained matmul C = A·B (B committed).
pub struct ChainedMatmulPcsProof<F: PrimeField, P: MultilinearPcs<F>> {
    pub sumcheck: SumcheckProof<F>,
    pub a_final: F,
    pub b_final: F,
    pub b_proof: P::Proof,
}

/// Prove C = A·B consuming `c_claim` (a claim on C at point [r_j ++ r_i], the
/// layout `matmul` produces), returning the reduced claim on A at [k_point ++
/// r_i]. `b` is the committed weight; `b_prover`/`b_commitment` come from a prior
/// `pcs.commit(&b.evals, b.n_row_vars + b.n_col_vars)`. The caller must have
/// absorbed the commitment into `transcript` already (or call
/// `pcs.absorb_commitment` first) so the sumcheck challenges bind it.
pub fn prove_chained_matmul<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    a: &Matrix<F>,
    b: &Matrix<F>,
    b_prover: &P::Prover,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedMatmulPcsProof<F, P>) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(
        c_claim.point.len(),
        b.n_col_vars + a.n_row_vars,
        "C claim point must be [col_vars(B) ++ row_vars(A)]"
    );
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);

    // Restrict A by the row point r_i and B by the col point r_j -> two
    // length-2^k vectors whose inner product over k is C(r_j, r_i).
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights(r_i);
    let eq_bcol = eq_weights(r_j);
    let f: Vec<F> = (0..n_k)
        .map(|k| (0..a_rows).fold(F::zero(), |s, i| s + eq_row[i] * a.get(i, k)))
        .collect();
    let g: Vec<F> = (0..n_k)
        .map(|k| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b.get(k, j)))
        .collect();
    let f_mle = DenseMultilinearExtension::from_evaluations_vec(a.n_col_vars, f);
    let g_mle = DenseMultilinearExtension::from_evaluations_vec(a.n_col_vars, g);

    let (sum, sumcheck, k_point, a_final, b_final) = sumcheck::prove(&f_mle, &g_mle, transcript);
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    // B was committed row-major (col j low, contraction k high), so open at
    // [r_j ++ k_point]; that MLE value is the sumcheck's b_final.
    let b_open_point: Vec<F> = r_j.iter().chain(&k_point).copied().collect();
    let (b_val, b_proof) = pcs.open(b_prover, &b_open_point, transcript);
    debug_assert_eq!(b_val, b_final, "PCS eval must equal sumcheck b_final");

    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    (
        EvalClaim { point: a_point, value: a_final },
        ChainedMatmulPcsProof { sumcheck, a_final, b_final, b_proof },
    )
}

/// Verify one chained matmul: discharge `c_claim` via the sumcheck, check the
/// committed-weight opening, and return the reduced claim on A. The caller must
/// have absorbed `b_commitment` into `transcript` (mirroring the prover).
pub fn verify_chained_matmul<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    b_commitment: &P::Commitment,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &ChainedMatmulPcsProof<F, P>,
) -> Option<EvalClaim<F>> {
    if c_claim.point.len() != b_n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b_n_col_vars);

    let (k_point, expected_final) =
        sumcheck::verify(c_claim.value, b_n_row_vars, &proof.sumcheck, transcript).ok()?;
    if expected_final != proof.a_final * proof.b_final {
        return None;
    }
    let b_open_point: Vec<F> = r_j.iter().chain(&k_point).copied().collect();
    if !pcs.verify(
        b_commitment,
        &b_open_point,
        proof.b_final,
        &proof.b_proof,
        b_n_row_vars + b_n_col_vars,
        transcript,
    ) {
        return None;
    }
    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    Some(EvalClaim { point: a_point, value: proof.a_final })
}

// ---------------------------------------------------------------------------
// WS0: the real-block mixed MLP spine, PCS-generic.
//
// This is `gkr::prove_mlp_spine_mixed` with the ONE curve-bound seam -- the
// committed-weight matmul -- routed through `prove_chained_matmul` (the trait
// PCS) instead of `matmul::prove_chained_fp8_weight` (Pedersen + dyadic byte
// backend). Every other op is field-only and reused verbatim:
//   operand-cast(BF16->FP8) -> FP8xFP8 matmul (wide) -> homomorphic unscale by
//   2^-(s_a+s_w) (a CLAIM multiply, `unscale_claim`) -> wide->BF16 output cast,
// composed for gate/up/down around the SwiGLU (lookup + hadamard + round).
// Only the block-boundary FP8 operand (n2_op, shared by gate+up) and the three
// weights are committed (here as field matrices of the FP8 values); every
// interior activation is virtual.
//
// The point of WS0: this is the real decode MLP, and it proves+verifies under a
// hash PCS over Goldilocks with zero elliptic curve, confirming Phase 1's
// single-matmul result composes across the whole MLP block.

use crate::bf16::Bf16;
use crate::cast::{self, CastProof, RescaleProof};
use crate::fp8::Fp8;
use crate::hadamard::{self, ChainedHadamardProof};
use crate::lookup::{self, ChainedLookupProof, Table};

pub struct MlpSpineWitness<'a, F: PrimeField> {
    pub n2_op: &'a Matrix<F>,   // committed FP8 operand shared by gate+up
    pub s_a_n2: i32,            // its per-tensor pow2 scale
    pub gate_wide: &'a [F],
    pub gate_out: &'a [Bf16],
    pub up_wide: &'a [F],
    pub up_out: &'a [Bf16],
    pub gate_field: &'a [F],    // gate BF16 output in-field (lookup values)
    pub silu: &'a Matrix<F>,    // silu(gate) (lookup outputs / hadamard A)
    pub up_mat: &'a Matrix<F>,  // up output in-field (hadamard B)
    pub prod: &'a Matrix<F>,    // silu (x) up, wide
    pub prod_frac: u32,
    pub prod8: &'a [Bf16],      // round(prod)
    pub prod_op: &'a Matrix<F>, // FP8 down-operand, in-field (matmul A)
    pub prod_op_fp8: &'a [Fp8],
    pub s_a_prod: i32,          // down-operand per-tensor scale
    pub down_wide: &'a [F],
    pub down_out: &'a [Bf16],   // = m (the MLP output row)
}

/// The wide product frac of a bias-free projection (matches
/// `ProjectionConfig::wide_frac_bits`): FP8 product frac plus the two pow2
/// operand/weight scales.
/// wide frac of an fp8 matmul: [`crate::attention::fp8_wide_frac`].
fn wide_frac(s_a: i32, s_w: i32) -> u32 {
    crate::attention::fp8_wide_frac(s_a, s_w)
}

/// Divide the public pow2 unscale 2^-(s_a+s_w) back out of a claim on the
/// unscaled wide result to recover the claim on the raw FP8 matmul product.
/// This is the commit-nothing replacement for `reduce::scale_commitment`: a
/// public scale on a VIRTUAL vector is pure claim-value arithmetic.
fn unscale_claim<F: PrimeField>(wide_claim: EvalClaim<F>, s_a: i32, s_w: i32) -> EvalClaim<F> {
    EvalClaim { value: wide_claim.value * crate::wide::pow2::<F>(s_a + s_w), point: wide_claim.point }
}

/// Field weight matrices + PCS provers/commitments + scales for the three
/// projections. Weights are `Matrix<F>` of the FP8 values embedded in-field
/// (the trait PCS commits field elements; the Pedersen byte-packing
/// optimization is a commit-side amortized cost, out of scope for WS0).
pub struct MlpSpineWeights<'a, F: PrimeField, P: MultilinearPcs<F>> {
    pub w_gate: &'a Matrix<F>,
    pub wgate_prover: &'a P::Prover,
    pub wgate_c: &'a P::Commitment,
    pub s_gate: i32,
    pub w_up: &'a Matrix<F>,
    pub wup_prover: &'a P::Prover,
    pub wup_c: &'a P::Commitment,
    pub s_up: i32,
    pub w_down: &'a Matrix<F>,
    pub wdown_prover: &'a P::Prover,
    pub wdown_c: &'a P::Commitment,
    pub s_down: i32,
}

/// Verifier commitments + scales for `verify_mlp_spine_mixed`.
pub struct MlpSpineVerifyWeights<'a, F: PrimeField, P: MultilinearPcs<F>> {
    pub wgate_c: &'a P::Commitment,
    pub s_gate: i32,
    pub wup_c: &'a P::Commitment,
    pub s_up: i32,
    pub wdown_c: &'a P::Commitment,
    pub s_down: i32,
    pub s_a_n2: i32,
}

/// PCS-generic mixed MLP spine proof (mirrors `gkr::MlpSpineMixedProof`, but the
/// matmul openings carry the trait PCS's proof type).
pub struct MlpSpineProof<F: PrimeField, P: MultilinearPcs<F>> {
    pub down_cast: CastProof<F, Bf16>,
    pub down_matmul: ChainedMatmulPcsProof<F, P>,
    pub prod_operand: RescaleProof<F, Bf16, Fp8>,
    pub prod_cast: CastProof<F, Bf16>,
    pub hadamard: ChainedHadamardProof<F>,
    pub lookup: ChainedLookupProof,
    pub gate_cast: CastProof<F, Bf16>,
    pub gate_matmul: ChainedMatmulPcsProof<F, P>,
    pub up_cast: CastProof<F, Bf16>,
    pub up_matmul: ChainedMatmulPcsProof<F, P>,
}

/// Prover side of the PCS-generic mixed MLP spine. Consumes `m_claim`, returns
/// the two n2_op claims (gate + up paths) for the caller to open against the
/// committed FP8 operand. `n_model_vars` = model width (n2/m); `n_ff_vars` = FF
/// width. All three weight commitments are absorbed upfront (bound before any
/// challenge); the verifier mirrors that order.
pub fn prove_mlp_spine_mixed<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    wit: &MlpSpineWitness<'_, F>,
    w: &MlpSpineWeights<'_, F, P>,
    table: &Table<F>,
    n_model_vars: usize,
    n_ff_vars: usize,
    m_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> ((EvalClaim<F>, EvalClaim<F>), MlpSpineProof<F, P>) {
    pcs.absorb_commitment(w.wgate_c, transcript);
    pcs.absorb_commitment(w.wup_c, transcript);
    pcs.absorb_commitment(w.wdown_c, transcript);

    // down: m = round( (prod_op @ Wdown) * 2^-(s_a_prod+s_down) ).
    let down_frac = wide_frac(wit.s_a_prod, w.s_down);
    let (down_wide_claim, down_cast) =
        cast::prove_chained::<F, Bf16>(wit.down_wide, wit.down_out, n_model_vars, down_frac, m_claim, transcript);
    let p_down_claim = unscale_claim(down_wide_claim, wit.s_a_prod, w.s_down);
    let (prod_op_claim, down_matmul) =
        prove_chained_matmul(pcs, wit.prod_op, w.w_down, w.wdown_prover, &p_down_claim, transcript);

    // prod_op = round(prod8 * 2^s_a_prod)  (operand cast, BF16 -> FP8).
    let (prod8_claim, prod_operand) = cast::prove_rescale_chained::<F, Bf16, Fp8>(
        wit.prod8, wit.s_a_prod, wit.prod_op_fp8, n_ff_vars, &prod_op_claim, transcript,
    );
    // prod8 = round(prod).
    let (prod_claim, prod_cast) =
        cast::prove_chained::<F, Bf16>(&wit.prod.evals, wit.prod8, n_ff_vars, wit.prod_frac, &prod8_claim, transcript);
    // prod = silu (x) up.
    let (silu_claim, up_out_claim, hadamard) =
        hadamard::prove_chained(wit.silu, wit.up_mat, &prod_claim, transcript);
    // silu = table[gate].
    let (gate_out_claim, lookup) =
        lookup::prove_chained(wit.gate_field, &wit.silu.evals, table, n_ff_vars, &silu_claim, transcript);

    // gate: gate_out = round( (n2_op @ Wgate) * 2^-(s_a_n2+s_gate) ).
    let gate_frac = wide_frac(wit.s_a_n2, w.s_gate);
    let (gate_wide_claim, gate_cast) =
        cast::prove_chained::<F, Bf16>(wit.gate_wide, wit.gate_out, n_ff_vars, gate_frac, &gate_out_claim, transcript);
    let gate_p_claim = unscale_claim(gate_wide_claim, wit.s_a_n2, w.s_gate);
    let (n2_a, gate_matmul) =
        prove_chained_matmul(pcs, wit.n2_op, w.w_gate, w.wgate_prover, &gate_p_claim, transcript);

    // up: up_out = round( (n2_op @ Wup) * 2^-(s_a_n2+s_up) ).
    let up_frac = wide_frac(wit.s_a_n2, w.s_up);
    let (up_wide_claim, up_cast) =
        cast::prove_chained::<F, Bf16>(wit.up_wide, wit.up_out, n_ff_vars, up_frac, &up_out_claim, transcript);
    let up_p_claim = unscale_claim(up_wide_claim, wit.s_a_n2, w.s_up);
    let (n2_b, up_matmul) = prove_chained_matmul(pcs, wit.n2_op, w.w_up, w.wup_prover, &up_p_claim, transcript);

    (
        (n2_a, n2_b),
        MlpSpineProof {
            down_cast, down_matmul, prod_operand, prod_cast, hadamard, lookup, gate_cast, gate_matmul, up_cast,
            up_matmul,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_spine_mixed<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    w: &MlpSpineVerifyWeights<'_, F, P>,
    table: &Table<F>,
    n_model_vars: usize,
    n_ff_vars: usize,
    prod_frac: u32,
    s_a_prod: i32,
    m_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &MlpSpineProof<F, P>,
    silu_out: &dyn Fn(F) -> F,
) -> Option<(EvalClaim<F>, EvalClaim<F>)> {
    // A5: BIND the proof-supplied SiLU table to its public pointwise spec before
    // anything downstream trusts a gathered activation. Challenge-free (it draws
    // and absorbs nothing), so the transcript is byte-identical and no
    // prover-side change is needed. See the module header.
    if !check_table_spec(table, silu_out) {
        return None;
    }
    pcs.absorb_commitment(w.wgate_c, transcript);
    pcs.absorb_commitment(w.wup_c, transcript);
    pcs.absorb_commitment(w.wdown_c, transcript);

    let down_frac = wide_frac(s_a_prod, w.s_down);
    let down_wide_claim =
        cast::verify_chained::<F, Bf16>(m_claim, n_model_vars, down_frac, transcript, &proof.down_cast).ok()?;
    let p_down_claim = unscale_claim(down_wide_claim, s_a_prod, w.s_down);
    let prod_op_claim =
        verify_chained_matmul(pcs, 0, n_ff_vars, n_model_vars, w.wdown_c, &p_down_claim, transcript, &proof.down_matmul)?;

    // A2: pin the operand cast to the PUBLIC `s_a_prod` (see the CONVENTION note).
    let prod8_claim = cast::verify_rescale_chained_at_scale::<F, Bf16, Fp8>(
        &prod_op_claim, n_ff_vars, s_a_prod, transcript, &proof.prod_operand,
    )
    .ok()?;
    let prod_claim =
        cast::verify_chained::<F, Bf16>(&prod8_claim, n_ff_vars, prod_frac, transcript, &proof.prod_cast).ok()?;
    let (silu_claim, up_out_claim) =
        hadamard::verify_chained(&prod_claim, n_ff_vars, transcript, &proof.hadamard).ok()?;
    let gate_out_claim =
        lookup::verify_chained(&silu_claim, table, n_ff_vars, transcript, &proof.lookup).ok()?;

    let gate_frac = wide_frac(w.s_a_n2, w.s_gate);
    let gate_wide_claim =
        cast::verify_chained::<F, Bf16>(&gate_out_claim, n_ff_vars, gate_frac, transcript, &proof.gate_cast).ok()?;
    let gate_p_claim = unscale_claim(gate_wide_claim, w.s_a_n2, w.s_gate);
    let n2_a =
        verify_chained_matmul(pcs, 0, n_model_vars, n_ff_vars, w.wgate_c, &gate_p_claim, transcript, &proof.gate_matmul)?;

    let up_frac = wide_frac(w.s_a_n2, w.s_up);
    let up_wide_claim =
        cast::verify_chained::<F, Bf16>(&up_out_claim, n_ff_vars, up_frac, transcript, &proof.up_cast).ok()?;
    let up_p_claim = unscale_claim(up_wide_claim, w.s_a_n2, w.s_up);
    let n2_b =
        verify_chained_matmul(pcs, 0, n_model_vars, n_ff_vars, w.wup_c, &up_p_claim, transcript, &proof.up_matmul)?;

    Some((n2_a, n2_b))
}
