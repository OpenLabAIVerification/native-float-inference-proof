use crate::lookup::{self, ChainedLookupProof, Table};
use crate::matmul::{EvalClaim, Matrix};
use crate::sumcheck::{self, SumcheckProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::PrimeField;
use ark_poly::{DenseMultilinearExtension, Polynomial};

pub use zkml_reduction::stark::attn::base::*;

// ---------------------------------------------------------------------------
// 1. Bilinear matmul, both operands virtual.
// ---------------------------------------------------------------------------

/// Reduce a claim on C = A·B (A: a_rows×k, B: k×b_cols) to claims on BOTH A and
/// B: neither is committed. `c_claim.point` is `[cols(B) ++ rows(A)]`. Returns
/// (a_claim @ [k_point ++ rows(A)], b_claim @ [cols(B) ++ k_point]).
pub fn prove_matmul_virtual<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, EvalClaim<F>, MatmulVirtualProof<F>) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights(r_i);
    let eq_bcol = eq_weights(r_j);
    let f: Vec<F> = (0..n_k).map(|k| (0..a_rows).fold(F::zero(), |s, i| s + eq_row[i] * a.get(i, k))).collect();
    let g: Vec<F> = (0..n_k).map(|k| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b.get(k, j))).collect();
    let (sum, sumcheck, k_point, a_final, b_final) =
        sumcheck::prove(&mle(a.n_col_vars, f), &mle(a.n_col_vars, g), transcript);
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the C claim");

    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    let b_point: Vec<F> = r_j.iter().chain(k_point.iter()).copied().collect();
    (
        EvalClaim { point: a_point, value: a_final },
        EvalClaim { point: b_point, value: b_final },
        MatmulVirtualProof { sumcheck, a_final, b_final },
    )
}

// ---------------------------------------------------------------------------
// 1b. Matmul against a PUBLIC operand B (no commitment, no B-claim): the
//     verifier recomputes B's restriction itself. This is the reduction for
//     any fixed public linear map C = A·B -- e.g. RoPE (a public per-position
//     rotation matrix). Only A is virtual; a C-claim reduces to an A-claim.
// ---------------------------------------------------------------------------

/// Reduce a claim on C = A·B (B public) to a claim on A. `c_claim.point` is
/// `[cols(B) ++ rows(A)]`; returns the A-claim at `[k_point ++ rows(A)]`.
pub fn prove_matmul_public_b<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, MatmulPublicBProof<F>) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights(r_i);
    let eq_bcol = eq_weights(r_j);
    let f: Vec<F> = (0..n_k).map(|k| (0..a_rows).fold(F::zero(), |s, i| s + eq_row[i] * a.get(i, k))).collect();
    let g: Vec<F> = (0..n_k).map(|k| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b.get(k, j))).collect();
    let (sum, sumcheck, k_point, a_final, _b_final) =
        sumcheck::prove(&mle(a.n_col_vars, f), &mle(a.n_col_vars, g), transcript);
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the C claim");
    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    (EvalClaim { point: a_point, value: a_final }, MatmulPublicBProof { sumcheck, a_final })
}

// ---------------------------------------------------------------------------
// 2. Commit-nothing sum: Σ_x f(x) = S, reduced to a claim on f.
// ---------------------------------------------------------------------------

/// Prove `Σ_x f(x) = claimed_sum` and reduce to a claim `f(point)`, via a
/// sum-check of f against the all-ones poly (whose MLE is the constant 1, so
/// the reduced product is just f(point)). No commitment: the returned f-claim
/// is bound upstream. Replaces `reduce::prove_sum`'s Pedersen binding.
pub fn prove_sum_virtual<F: PrimeField>(
    f: &[F],
    n_vars: usize,
    transcript: &mut Transcript,
) -> (F, EvalClaim<F>, SumcheckProof<F>) {
    let ones = vec![F::one(); 1usize << n_vars];
    let (sum, proof, point, f_final, one_final) =
        sumcheck::prove(&mle(n_vars, f.to_vec()), &mle(n_vars, ones), transcript);
    debug_assert_eq!(one_final, F::one(), "all-ones MLE evaluates to 1");
    (sum, EvalClaim { point, value: f_final }, proof)
}

// ---------------------------------------------------------------------------
// 3. Two-point batching: claims f(p1)=y1, f(p2)=y2 → one claim f(p3)=y3.
// ---------------------------------------------------------------------------

/// Fuse two evaluation claims on one virtual poly `f` (at different points) into
/// a single claim, via a sum-check of `w·f` where `w = eq(p1) + α·eq(p2)` and
/// the target is `y1 + α·y2` for a transcript-drawn α (Schwartz–Zippel over α
/// pins both claims).
pub fn prove_batch_two<F: PrimeField>(
    f: &[F],
    n_vars: usize,
    p1: &[F],
    y1: F,
    p2: &[F],
    y2: F,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, BatchTwoProof<F>) {
    let alpha: F = transcript.challenge_field_element();
    let eq1 = eq_weights(p1);
    let eq2 = eq_weights(p2);
    let w: Vec<F> = (0..1usize << n_vars).map(|x| eq1[x] + alpha * eq2[x]).collect();
    let (sum, sumcheck, p3, w_final, f_final) =
        sumcheck::prove(&mle(n_vars, w), &mle(n_vars, f.to_vec()), transcript);
    debug_assert_eq!(sum, y1 + alpha * y2, "batch target");
    let _ = w_final;
    (EvalClaim { point: p3, value: f_final }, BatchTwoProof { sumcheck, f_final })
}

/// Fuse N eval-claims on one virtual poly into a single claim, via a sum-check
/// of `w·f` with `w = Σ_i αⁱ·eq(pᵢ)` and target `Σ_i αⁱ·yᵢ` for a transcript α.
/// (`batch_two` specialized to 2; used for residual/branch fan-in.)
pub fn prove_batch_n<F: PrimeField>(
    f: &[F],
    n_vars: usize,
    claims: &[EvalClaim<F>],
    transcript: &mut Transcript,
) -> (EvalClaim<F>, BatchTwoProof<F>) {
    assert!(!claims.is_empty());
    let alpha: F = transcript.challenge_field_element();
    let eqs: Vec<Vec<F>> = claims.iter().map(|c| eq_weights(&c.point)).collect();
    let mut w = vec![F::zero(); 1usize << n_vars];
    let mut power = F::one();
    let mut target = F::zero();
    for (c, eq) in claims.iter().zip(&eqs) {
        for (wj, &ej) in w.iter_mut().zip(eq) {
            *wj += power * ej;
        }
        target += power * c.value;
        power *= alpha;
    }
    let (sum, sumcheck, p, _w_final, f_final) = sumcheck::prove(&mle(n_vars, w), &mle(n_vars, f.to_vec()), transcript);
    debug_assert_eq!(sum, target, "batch_n target");
    (EvalClaim { point: p, value: f_final }, BatchTwoProof { sumcheck, f_final })
}

// ---------------------------------------------------------------------------
// 3b. THE CANONICAL ATTENTION EXPONENTIAL, FIELD-GENERIC.
//
// The exp lookup table below is prover-supplied: it ships with the proof and
// the verifier is handed it as an argument. Nothing else in the softmax
// reduction pins its CONTENT (see `verify_softmax_chained`), so the verifier has
// to recompute the exponential itself. `stark::layer_ext::canonical_attn_exp` is
// the same recomputation, hard-typed to Goldilocks; this spine is generic over
// `F: PrimeField` and is instantiated at BOTH Goldilocks and BN254 (see this
// module's and `stark::block`'s tests), so it needs a generic one.
//
// Semantics = `stark::layer_ext`'s, verbatim: `exp(scaled − max)` at fixed point,
// via the public digit tables (`WideExpTables::exp_fixed_from_digits`, the same
// integer rescale chain `wide_exp`/`resident::attn::sound` use). The max shift is
// what keeps it in range; it cancels in `P = exp/Σexp`, which is why an
// arbitrary-but-fixed output scale is sound. `attn_exp_matches_stark_layer_ext`
// pins the two implementations to each other so they cannot drift: this repo
// has been bitten three times in one day by a fix that did not reach its twin.
// ---------------------------------------------------------------------------

/// Bits per digit of the canonical exponential's digit tables.
pub const ATTN_EXP_DIGIT_BITS: u32 = 8;
/// Digit positions (`DIGIT_BITS·NUM_DIGITS` must cover any in-budget delta).
pub const ATTN_EXP_NUM_DIGITS: u32 = 8;

pub use crate::attention::ATTN_EXP_OUT_FRAC_BITS;
crate::field_bound! {

    name: attn_exp_max_delta,
    bits: 62,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.51,
    const_bits_ident: ATTN_EXP_MAX_DELTA_BITS,
    predicate_ident: attn_exp_max_delta_admits,
    test_mod_ident: attn_exp_max_delta_field_bound,
}

crate::field_bound! {

    name: attn_exp_mag,
    bits: 54,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.002,
    const_bits_ident: ATTN_EXP_MAG_BITS,
    predicate_ident: attn_exp_mag_admits,
    test_mod_ident: attn_exp_mag_field_bound,
}
/// Cap on the fractional-scale scan.
const ATTN_EXP_MAX_FRAC: u32 = 48;

const _: () = assert!(
    ATTN_EXP_MAG_BITS <= crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND,
    "a magnitude budget above 62 cannot reject anything over Goldilocks"
);
const _: () = assert!(
    ATTN_EXP_MAX_DELTA_BITS <= crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND,
    "a delta budget above 62 cannot reject anything over Goldilocks"
);
const _: () = assert!(ATTN_EXP_DIGIT_BITS * ATTN_EXP_NUM_DIGITS >= ATTN_EXP_MAX_DELTA_BITS);
// BELT AND BRACES, said out loud: with magnitudes capped at 2^54 a delta can
// never reach 2^62, so the `ATTN_EXP_MAX_DELTA_BITS` check in
// `canonical_attn_exp_ints` is unreachable and kills no mutant. It is inherited
// verbatim from `stark::layer_ext` and kept only so the two twins stay
// diff-identical; the load-bearing budget is the magnitude one.
const _: () = assert!(ATTN_EXP_MAG_BITS + 1 <= ATTN_EXP_MAX_DELTA_BITS);

fn scaled_frac<F: PrimeField>(v: &[F]) -> Option<u32> {
    (0..=ATTN_EXP_MAX_FRAC)
        .find(|&f| v.iter().all(|x| crate::wide::decompose_exact_dyadic::<F>(*x, f, ATTN_EXP_MAG_BITS).is_some()))
}

/// The canonical UNNORMALIZED softmax numerators of a (masked) scaled-score
/// vector, as fixed-point integers at `ATTN_EXP_OUT_FRAC_BITS`:
/// `exp_j = round(exp(scaled_j − max_i scaled_i)·2^out_frac)`, computed by the
/// public digit-table chain. `None` if the scores are not exact dyadics of
/// bounded magnitude at a common scale, or if a delta exceeds the budget: both
/// of which make the exponential undefined rather than merely large.
///
/// Field-generic twin of `stark::layer_ext::canonical_attn_exp_ints`.
pub fn canonical_attn_exp_ints<F: PrimeField>(scaled: &[F]) -> Option<Vec<u64>> {
    if scaled.is_empty() {
        return None;
    }
    // Decode every score to the signed INTEGER it denotes at the common scale.
    // (Field elements cannot be compared directly: a fractional dyadic like
    // 3·2^-9 is a modular inverse, nowhere near the centered small values.)
    let frac = scaled_frac(scaled)?;
    let mut ints = Vec::with_capacity(scaled.len());
    for &v in scaled {
        let (sign, mag) = crate::wide::decompose_exact_dyadic::<F>(v, frac, ATTN_EXP_MAG_BITS)?;
        ints.push(if sign { -(mag as i128) } else { mag as i128 });
    }
    let s_max = *ints.iter().max().expect("non-empty");
    let cfg = crate::wide_exp::WideExpConfig {
        digit_bits: ATTN_EXP_DIGIT_BITS,
        num_digits: ATTN_EXP_NUM_DIGITS,
        frac_bits: frac,
        out_frac_bits: ATTN_EXP_OUT_FRAC_BITS,
    };
    let tables = crate::wide_exp::WideExpTables::<F>::new(cfg);
    let total_bits = (ATTN_EXP_DIGIT_BITS * ATTN_EXP_NUM_DIGITS) as usize;
    let mut out = Vec::with_capacity(scaled.len());
    for &m in &ints {
        // delta = (max − score)·2^frac: non-negative by construction, and required
        // strictly inside the budget so the digit row denotes it uniquely.
        let delta = (s_max - m) as u128;
        if delta >= (1u128 << ATTN_EXP_MAX_DELTA_BITS) {
            return None;
        }
        let digits = crate::wide::decompose_digits(delta as u64, total_bits, ATTN_EXP_DIGIT_BITS as usize);
        out.push(tables.exp_fixed_from_digits(&digits));
    }
    Some(out)
}

/// [`canonical_attn_exp_ints`] embedded in the field: the exp vector this
/// spine's lookup table MUST produce.
pub fn canonical_attn_exp<F: PrimeField>(scaled: &[F]) -> Option<Vec<F>> {
    Some(canonical_attn_exp_ints::<F>(scaled)?.into_iter().map(F::from).collect())
}

/// The softmax lookup table a prover on this spine must ship for a given
/// (masked) scaled-score vector: the deduped inputs with their CANONICAL exp
/// outputs. Also returns the per-key exp vector and `Σexp`, so a witness builder
/// cannot accidentally derive them from anything else.
///
/// Field-generic twin of `stark::layer_ext::canonical_attn_exp_table`.
pub fn canonical_attn_exp_table<F: PrimeField>(scaled: &[F]) -> Option<(Table<F>, Vec<u64>, u128)> {
    let exp = canonical_attn_exp_ints::<F>(scaled)?;
    let mut order: Vec<usize> = (0..scaled.len()).collect();
    order.sort_by(|&a, &b| scaled[a].into_bigint().cmp(&scaled[b].into_bigint()));
    let (mut inputs, mut outputs) = (Vec::<F>::new(), Vec::<F>::new());
    for &i in &order {
        if inputs.last() != Some(&scaled[i]) {
            inputs.push(scaled[i]);
            outputs.push(F::from(exp[i]));
        }
    }
    let sum = exp.iter().map(|&e| e as u128).sum();
    Some((Table { inputs, outputs }, exp, sum))
}

// ---------------------------------------------------------------------------
// 4. Commit-nothing softmax: p_claim → scores_claim.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SoftmaxChainedProof<F: PrimeField> {
    pub r: F,
    pub sum: F,
    pub sum_proof: SumcheckProof<F>,
    pub batch: BatchTwoProof<F>,
    pub lookup: ChainedLookupProof,
}

fn absorb_table<F: PrimeField>(transcript: &mut Transcript, table: &Table<F>) {
    transcript.absorb_field_elements(&table.inputs);
    transcript.absorb_field_elements(&table.outputs);
}

/// Reduce a claim on the normalized weights P (over the key axis) to a claim on
/// the RAW scores. `exp_evals`/`scaled_scores_evals` are virtual witness;
/// `table` maps scaled_score→exp; `r`=1/Σexp and `sum`=Σexp are revealed.
/// `half_dim_log2` = ½·n_dim (the 1/√d exponent).
pub fn prove_softmax_chained<F: PrimeField>(
    exp_evals: &[F],
    scaled_scores_evals: &[F],
    table: &Table<F>,
    n_s: usize,
    half_dim_log2: u32,
    r: F,
    sum: F,
    p_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, SoftmaxChainedProof<F>) {
    transcript.absorb_field_elements(&[r, sum]);
    absorb_table(transcript, table);
    // P = r·exp  ⇒  exp(ρ_P) = P(ρ_P)·(1/r) = P(ρ_P)·sum   (since r·sum = 1).
    let exp1_val = p_claim.value * sum;
    // Bind Σexp = sum, reducing to a second claim on exp.
    let (sum_chk, exp2_claim, sum_proof) = prove_sum_virtual(exp_evals, n_s, transcript);
    debug_assert_eq!(sum_chk, sum, "revealed sum must match the sum-check");
    // Fuse the two exp claims into one.
    let (exp3_claim, batch) =
        prove_batch_two(exp_evals, n_s, &p_claim.point, exp1_val, &exp2_claim.point, exp2_claim.value, transcript);
    // exp = table[scaled_score]  ⇒  claim on scaled scores.
    let (scaled_claim, lookup) =
        lookup::prove_chained(scaled_scores_evals, exp_evals, table, n_s, &exp3_claim, transcript);
    // scaled = raw · 2^-half_dim  ⇒  raw(ρ) = scaled(ρ) · 2^half_dim.
    let raw_claim =
        EvalClaim { point: scaled_claim.point, value: scaled_claim.value * pow2::<F>(half_dim_log2 as i32) };
    (raw_claim, SoftmaxChainedProof { r, sum, sum_proof, batch, lookup })
}

pub fn verify_softmax_chained<F: PrimeField>(
    table: &Table<F>,
    n_s: usize,
    half_dim_log2: u32,
    p_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &SoftmaxChainedProof<F>,
) -> Option<EvalClaim<F>> {
    transcript.absorb_field_elements(&[proof.r, proof.sum]);
    absorb_table(transcript, table);
    if proof.r * proof.sum != F::one() {
        return None; // reciprocal identity
    }
    let exp1_val = p_claim.value * proof.sum;
    let exp2_claim = verify_sum_virtual(proof.sum, n_s, transcript, &proof.sum_proof)?;
    let exp3_claim =
        verify_batch_two(n_s, &p_claim.point, exp1_val, &exp2_claim.point, exp2_claim.value, transcript, &proof.batch)?;
    let scaled_claim = lookup::verify_chained(&exp3_claim, table, n_s, transcript, &proof.lookup).ok()?;
    // BIND THE EXP TABLE TO THE EXPONENTIAL (see the doc above). `get` rather
    // than indexing keeps this independent of the perm range-check inside the
    // lookup verifier.
    let gathered: Vec<F> =
        proof.lookup.perm.iter().map(|&p| table.inputs.get(p).copied()).collect::<Option<Vec<F>>>()?;
    let want = canonical_attn_exp(&gathered)?;
    for (j, &p) in proof.lookup.perm.iter().enumerate() {
        if *table.outputs.get(p)? != want[j] {
            return None;
        }
    }
    let raw_claim =
        EvalClaim { point: scaled_claim.point, value: scaled_claim.value * pow2::<F>(half_dim_log2 as i32) };
    Some(raw_claim)
}

// ---------------------------------------------------------------------------
// 5. The full inner spine: o_claim → (q, kᵀ, v) claims.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct AttnInnerProof<F: PrimeField> {
    pub av: MatmulVirtualProof<F>,
    pub softmax: SoftmaxChainedProof<F>,
    pub qk: MatmulVirtualProof<F>,
}

/// All the (virtual) witness the inner spine consumes. `q`/`kt`/`v` are the
/// block anchors (`kt` = Kᵀ, shape d×S); `p` = exp·r (the normalized weights,
/// shape 1×S); `exp`/`scaled_scores` are the softmax internals.
pub struct AttnInnerWitness<'a, F: PrimeField> {
    pub q: &'a Matrix<F>,
    pub kt: &'a Matrix<F>,
    pub v: &'a Matrix<F>,
    pub p: &'a Matrix<F>,
    pub exp_evals: &'a [F],
    pub scaled_scores_evals: &'a [F],
    pub r: F,
    pub sum: F,
}

/// Prover: reduce a claim on O to claims on Q, Kᵀ, V. PCS-free: the caller
/// checks the three returned claims against the committed anchors.
pub fn prove_attention_inner<F: PrimeField>(
    wit: &AttnInnerWitness<'_, F>,
    table: &Table<F>,
    n_dim_vars: usize,
    n_s_vars: usize,
    half_dim_log2: u32,
    o_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> ((EvalClaim<F>, EvalClaim<F>, EvalClaim<F>), AttnInnerProof<F>) {
    // O = P · V  (A=P 1×S, B=V S×d).
    let (p_claim, v_claim, av) = prove_matmul_virtual(wit.p, wit.v, o_claim, transcript);
    // softmax: P claim → raw scores claim (over S).
    let (scores_claim, softmax) = prove_softmax_chained(
        wit.exp_evals, wit.scaled_scores_evals, table, n_s_vars, half_dim_log2, wit.r, wit.sum, &p_claim, transcript,
    );
    // scores = Q · Kᵀ  (A=Q 1×d, B=Kᵀ d×S).
    let (q_claim, kt_claim, qk) = prove_matmul_virtual(wit.q, wit.kt, &scores_claim, transcript);
    let _ = n_dim_vars;
    ((q_claim, kt_claim, v_claim), AttnInnerProof { av, softmax, qk })
}

/// Verifier: mirror the walk, returning the (q, kᵀ, v) claims for the caller to
/// check against the committed anchors.
pub fn verify_attention_inner<F: PrimeField>(
    table: &Table<F>,
    n_dim_vars: usize,
    n_s_vars: usize,
    half_dim_log2: u32,
    o_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &AttnInnerProof<F>,
) -> Option<(EvalClaim<F>, EvalClaim<F>, EvalClaim<F>)> {
    // O = P · V: a_rows(P)=1 → 0 row vars; k=S; b_cols(V)=d.
    let (p_claim, v_claim) = verify_matmul_virtual(0, n_s_vars, n_dim_vars, o_claim, transcript, &proof.av)?;
    let scores_claim = verify_softmax_chained(table, n_s_vars, half_dim_log2, &p_claim, transcript, &proof.softmax)?;
    // scores = Q · Kᵀ: a_rows(Q)=1 → 0; k=d; b_cols(Kᵀ)=S.
    let (q_claim, kt_claim) = verify_matmul_virtual(0, n_dim_vars, n_s_vars, &scores_claim, transcript, &proof.qk)?;
    Some((q_claim, kt_claim, v_claim))
}
