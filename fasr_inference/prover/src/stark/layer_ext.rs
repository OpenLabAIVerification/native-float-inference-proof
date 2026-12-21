use crate::bf16::Bf16;
use crate::goldilocks::Goldilocks;
use crate::lookup::Table;

pub use zkml_reduction::stark::layer_ext::{
    canonical_attn_exp, canonical_attn_exp_ints, scaled_frac, ATTN_EXP_DIGIT_BITS,
    ATTN_EXP_MAG_BITS, ATTN_EXP_MAX_DELTA_BITS, ATTN_EXP_MAX_FRAC, ATTN_EXP_NUM_DIGITS,
    ATTN_EXP_OUT_FRAC_BITS,
};

type B = Goldilocks;

pub(crate) fn bf16_vec_frac(v: &[Bf16]) -> u32 {
    let f = crate::scale::realized_frac(v).get();
    if crate::runtime::flag("ZKML_FRAC_PROBE") {
        eprintln!("[FRAC] rmsnorm site: realized {f} (quantized {}, n={})",
            crate::scale::quantized_frac(v).get(), v.len());
    }
    f
}

pub fn revealed_in_frac<T: crate::dyadic::Dyadic>(p: &crate::cast::CastProof<B, T>) -> u32 {
    p.revealed
        .iter()
        .map(|(_, _, t)| {
            let (_, m, k) = t.dyadic();
            if m == 0 {
                return 0;
            }
            // Reduce to the odd mantissa: the value is unchanged, the exponent
            // rises by the mantissa's trailing zeros.
            let e = k + m.trailing_zeros() as i32;
            if e < 0 {
                (-e) as u32
            } else {
                0
            }
        })
        .max()
        .unwrap_or(0)
        .max(1)
}

/// THE PROJECTION ROW: an fp8 GEMM's wide output frac is
/// `FP8_PRODUCT_FRAC_BITS + s_a + s_w`, a pure function of two public scalars
/// the verify struct already carries: the operand cast's scale (pinned by
/// `cast::verify_rescale_chained_ext_at_scale`) and the weight's declared
/// per-tensor scale (which travels bundled with its commitment as one
/// model-identity object).
///
/// It is the CHECKED form of `scale::fp8_wide_frac`, which asserts on a negative
/// sum because every prover-side caller derives its scales from its own witness.
/// A verifier reached from proof metadata must refuse, not panic: "a malformed
/// file is a REFUSAL, not a crash" (round 11 §4/§5).
pub fn projection_frac_ok(declared: u32, s_a: i32, s_w: i32) -> bool {
    let f = crate::attention::FP8_PRODUCT_FRAC_BITS as i32 + s_a + s_w;
    f >= 0 && declared == f as u32
}

/// [`projection_frac_ok`] over a per-head/per-group vector. `s_w` is indexed
/// because the training family carries a scale PER HEAD while the fused
/// inference family shares one across a weight type.
pub fn projection_fracs_ok(declared: &[u32], s_a: i32, s_w: impl Fn(usize) -> i32) -> bool {
    declared.iter().enumerate().all(|(i, &f)| projection_frac_ok(f, s_a, s_w(i)))
}

pub fn norm_rows_ok(
    rms: &crate::stark::norm::RmsNormParams,
    frac_wide: u32,
    n_model_vars: usize,
    in_frac: Option<u32>,
) -> bool {
    rms.n_col == n_model_vars
        && frac_wide.checked_sub(rms.r_frac) == Some(rms.in_frac)
        && in_frac.is_none_or(|f| rms.in_frac == f)
}

// ---------------------------------------------------------------------------
// The CANONICAL exponential: a public, deterministic function of the (masked)
// scaled scores alone, so the softmax lookup table is DERIVED rather than
// chosen. Prover and verifier call the very same function: the prover to build
// the table it ships, the verifier to recompute it from the table's own inputs
// (which the chained lookup pins to the scaled scores).
//
// Semantics = the deployed softmax's: `exp(scaled - max)` at fixed point, via
// the public digit tables (`WideExpTables::exp_fixed_from_digits`, the same
// integer rescale chain `wide_exp`/`resident::attn::sound` use). The max shift is
// what keeps it in range; it cancels in `attn = Σexp·V·Wo / Σexp`, which is why
// an arbitrary-but-fixed output scale is sound.
// ---------------------------------------------------------------------------

/// The softmax lookup table a layer prover must ship for a given (masked)
/// scaled-score vector: the deduped inputs with their CANONICAL exp outputs.
/// Also returns the per-key exp vector (the `exp_mat` witness) and `Σexp` (the
/// requant denominator), so a witness builder cannot accidentally derive them
/// from anything else.
pub fn canonical_attn_exp_table(scaled: &[B]) -> Option<(Table<B>, Vec<u64>, u128)> {
    use ark_ff::PrimeField as _;
    let exp = canonical_attn_exp_ints(scaled)?;
    let mut order: Vec<usize> = (0..scaled.len()).collect();
    order.sort_by(|&a, &b| scaled[a].into_bigint().cmp(&scaled[b].into_bigint()));
    let (mut inputs, mut outputs) = (Vec::<B>::new(), Vec::<B>::new());
    for &i in &order {
        if inputs.last() != Some(&scaled[i]) {
            inputs.push(scaled[i]);
            outputs.push(B::from(exp[i]));
        }
    }
    let sum = exp.iter().map(|&e| e as u128).sum();
    Some((Table { inputs, outputs }, exp, sum))
}
