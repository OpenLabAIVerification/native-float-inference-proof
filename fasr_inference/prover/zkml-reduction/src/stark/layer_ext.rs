use crate::goldilocks::Goldilocks;

type B = Goldilocks;

/// Bits per digit of the canonical exponential's digit tables.
pub const ATTN_EXP_DIGIT_BITS: u32 = 8;

/// Digit positions (`DIGIT_BITS·NUM_DIGITS` must cover any in-budget delta).
pub const ATTN_EXP_NUM_DIGITS: u32 = 8;

/// Fixed-point scale of the canonical exp OUTPUTS. Arbitrary but public: a
/// common factor on every exp cancels against the `Σexp` denominator. Kept at 20
/// (not the `wide_exp` default 30) so `|q|·D` stays inside `stark::requant_ext`'s
/// uniqueness cap at Llama-1B sequence lengths.
///
/// DECLARED HERE, and re-exported by `zkml_proto::attention` and
/// `zkml_proto::stark::attn::base`. It used to be declared in `attention` and
/// re-exported here; the direction flipped when this cluster crossed, because a
/// constant the AUDITOR reads cannot live in the prover. There is still exactly
/// ONE definition: which is the property that matters: the three copies that
/// preceded it diverged (30 vs 20) and the real checkpoint hit the cap.
pub const ATTN_EXP_OUT_FRAC_BITS: u32 = 20;

pub const CAUSAL_MASK_MAGNITUDE_LOG2: u32 = 26;

/// `⌈log2⌉` of the largest `|c·(Q·Kᵀ)|` an attention head of head-dim
/// `2^n_dim_vars` can reach with fp8 operands: `2^n_dim_vars` products of two
/// values `≤ FP8_MAX = 448`, scaled by `c = 2^-⌊n_dim_vars/2⌋`.
///
/// `2·log2(448) = 17.61`, rounded up to 18.
pub fn reachable_scaled_score_log2(n_dim_vars: usize) -> u32 {
    18 + n_dim_vars.div_ceil(2) as u32
}

pub fn causal_mask_dominates(n_dim_vars: usize) -> bool {
    CAUSAL_MASK_MAGNITUDE_LOG2 >= reachable_scaled_score_log2(n_dim_vars) + 2
}

/// The wide-exp digit config an attention head of head-dim `2^n_dim_vars` uses ,
/// the ONE definition behind `zkml_proto::attention::AttentionConfig::with_causal`
/// and `resident::attn::sound::wide_exp_tables_spec`.
///
/// It is here rather than in `attention` because the second of those is the
/// AUDITOR recomputing a public parameter it refuses to accept from the prover
/// (`public_params_match_specs`), and the whole content of that check is that
/// both sides read the same definition. Two copies of this function would be the
/// divergence [`ATTN_EXP_OUT_FRAC_BITS`]'s doc describes, one level up.
pub fn attn_exp_cfg(n_dim_vars: usize) -> crate::wide_exp::WideExpConfig {
    assert!(n_dim_vars % 2 == 0, "head_dim must be a power of 4 for an exact 1/sqrt(d)");

    assert!(
        causal_mask_dominates(n_dim_vars),
        "the causal mask 2^{CAUSAL_MASK_MAGNITUDE_LOG2} does not dominate a reachable scaled \
         score of 2^{} at head_dim 2^{n_dim_vars} — it needs two bits over it, or an \
         above-diagonal key can take the row maximum and the forward this proves is not causal",
        reachable_scaled_score_log2(n_dim_vars),
    );
    crate::wide_exp::WideExpConfig {
        digit_bits: 8,

        num_digits: 8,
        frac_bits: crate::scale::FP8_PRODUCT_FRAC_BITS + (n_dim_vars as u32) / 2,
        out_frac_bits: ATTN_EXP_OUT_FRAC_BITS,
    }
}

// Magnitude budget for a delta `max - scaled` (strictly below the field, so the
// integer it denotes is unique and non-negative: the `+p` alias of
// `stark::wide_exp_ext`'s point 1).
crate::field_bound! {
    /// Magnitude budget for a delta `max - scaled`. TWIN of
    /// `stark::attn::base::ATTN_EXP_MAX_DELTA_BITS`; read the note there. 62 is the
    /// Goldilocks ceiling, so it admits ~half the field and the declared
    /// `max_admitted_fraction` says so.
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
pub const ATTN_EXP_MAX_FRAC: u32 = 48;

pub fn scaled_frac(v: &[B]) -> Option<u32> {
    (0..=ATTN_EXP_MAX_FRAC)
        .find(|&f| v.iter().all(|x| crate::wide::decompose_exact_dyadic::<B>(*x, f, ATTN_EXP_MAG_BITS).is_some()))
}

/// The canonical UNNORMALIZED softmax numerators of a (masked) scaled-score
/// vector, as fixed-point integers at `ATTN_EXP_OUT_FRAC_BITS`:
/// `exp_j = round(exp(scaled_j − max_i scaled_i)·2^out_frac)` computed by the
/// public digit-table chain. `None` if the scores are not exact dyadics of
/// bounded magnitude at a common scale, or if a delta exceeds the budget ,
/// both of which make the exponential undefined rather than merely large.
///
/// Masked keys (offset by `−2^CAUSAL_MASK_MAGNITUDE_LOG2`) underflow to exactly
/// 0 here, so the causal mask is a CONSEQUENCE of the exponential rather than a
/// stipulation about the table.
pub fn canonical_attn_exp_ints(scaled: &[B]) -> Option<Vec<u64>> {
    if scaled.is_empty() {
        return None;
    }
    // Decode every score to the signed INTEGER it denotes at the common scale.
    // (Field elements cannot be compared directly: a fractional dyadic like
    // 3·2^-9 is a modular inverse, nowhere near the centered small values.)
    let frac = scaled_frac(scaled)?;
    let mut ints = Vec::with_capacity(scaled.len());
    for &v in scaled {
        let (sign, mag) = crate::wide::decompose_exact_dyadic::<B>(v, frac, ATTN_EXP_MAG_BITS)?;
        ints.push(if sign { -(mag as i128) } else { mag as i128 });
    }
    let s_max = *ints.iter().max().expect("non-empty");
    let cfg = crate::wide_exp::WideExpConfig {
        digit_bits: ATTN_EXP_DIGIT_BITS,
        num_digits: ATTN_EXP_NUM_DIGITS,
        frac_bits: frac,
        out_frac_bits: ATTN_EXP_OUT_FRAC_BITS,
    };
    let tables = crate::wide_exp::WideExpTables::<B>::new(cfg);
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

/// [`canonical_attn_exp_ints`] embedded in the field: the exp vector the layer's
/// lookup table MUST produce.
pub fn canonical_attn_exp(scaled: &[B]) -> Option<Vec<B>> {
    Some(canonical_attn_exp_ints(scaled)?.into_iter().map(B::from).collect())
}
