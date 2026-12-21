use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::{WideExpConfig, WideExpTables};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

#[derive(Clone, Debug)]
pub struct WideExpChainedProofExt {
    pub s_max: B,

    pub rho: Vec<i64>,
}

/// Canonicity + positivity budget for a revealed delta: `recompose(digits)` must
/// be `< 2^MAX_DELTA_BITS`, strictly below the Goldilocks modulus. See point 1 of
/// the module doc: with a 64-bit budget the decomposition is not injective and
/// the `+p` alias forges the softmax.
pub const MAX_DELTA_BITS: u32 = 62;
/// Bound on the revealed per-row `s_max`, as an integer at `cfg.frac_bits`.
/// Together with `MAX_DELTA_BITS` this keeps every reconstructed scaled score
/// inside the centered representable range, so field equality is integer equality.
pub const MAX_SMAX_BITS: u32 = 60;

/// The number of delta bits this config admits: the digit capacity, never more
/// than [`MAX_DELTA_BITS`].
///
/// The cap is what the per-digit range check plus the `u128` accumulation used
/// to enforce between them: `num_digits` digits each below `2^digit_bits` is
/// exactly `delta < 2^(num_digits·digit_bits)`, and the accumulator refused
/// anything at or above `2^MAX_DELTA_BITS`. Stating it as one bound is the
/// SAME accept set, on a value the verifier now has directly.
pub fn delta_budget_bits(cfg: &WideExpConfig) -> u32 {
    cfg.num_digits.saturating_mul(cfg.digit_bits).min(MAX_DELTA_BITS)
}

/// The revealed delta, if it is inside the budget.
///
/// `MAX_DELTA_BITS < 64`, so the shift cannot overflow and the bound is a plain
/// `u64` compare: where the digit form needed a `u128` accumulator precisely
/// because an over-budget ROW could wrap into a legal-looking value. Acceptance
/// still implies `delta < p`, hence `delta >= 0` as an INTEGER, hence `s_max` is
/// an upper bound on every scaled score (and the zero-delta requirement makes it
/// the attained max).
pub fn checked_delta(delta: u64, cfg: &WideExpConfig) -> Option<u64> {
    (delta < (1u64 << delta_budget_bits(cfg))).then_some(delta)
}

/// `true` iff every revealed delta is inside the budget.
pub fn deltas_in_budget(deltas: &[u64], cfg: &WideExpConfig) -> bool {
    let cap = 1u64 << delta_budget_bits(cfg);
    deltas.iter().all(|&d| d < cap)
}

pub fn rhos_in_budget(rho: &[i64], cols: usize, mask: Option<usize>, cfg: &WideExpConfig) -> bool {
    if cols == 0 {
        return false;
    }
    let cap = 1i64 << delta_budget_bits(cfg);
    rho.iter().enumerate().all(|(i, &v)| {
        if is_masked(mask, i / cols, i % cols) { v > -cap && v < cap } else { v >= 0 && v < cap }
    })
}

/// Prover-side version of [`deltas_in_budget`] whose panic names the usual cause:
/// a `WideExpConfig` whose `frac_bits` does not match the fractional scale the

/// The largest softmax denominator a row of `cols` columns can have under `cfg`,
/// as an exact integer: `cols · 2^out_frac_bits`.
///
/// **This is the tight bound [`crate::stark::requant_ext::denominators_ok`]
/// wants**, and it is derivable from the SHAPE alone: no reveal, no tie, no
/// prover input. [`crate::wide_exp::WideExpTables::exp_fixed_from_delta`] starts
/// its rescale chain at `1.0` and every factor is `exp(-x) ≤ 1` at the same
/// scale, so each exp numerator is at most `2^out_frac_bits` and a row of `cols`
/// of them is at most this. At the reference attention shape (`cols = 2^12`,
/// `out_frac_bits = 20`) that is `2^32`: thirty bits tighter than
/// [`crate::stark::requant_ext::D_MAX_LOOSE`], and tight enough to refuse the
/// `D = 2^61` normalizer forgery (`stark::train::ext::verify_ce_grad_ext`) at the
/// requant itself, without relying on the `Σexp` tie that is the only thing
/// refusing it today.
///
/// The bound is on the HONEST value, so it is inclusive: `denominators_ok` tests
/// `d <= max_d`.
///
/// `None` when the product would not fit the requant's own `2^62` ceiling: i.e.
/// when the shape is so wide that no useful bound exists. Callers refuse rather
/// than fall back to the loose cap.
pub fn denominator_ceiling(cols: usize, cfg: &WideExpConfig) -> Option<u128> {
    if cols == 0 || cfg.out_frac_bits >= 64 {
        return None;
    }
    let ceiling = (cols as u128).checked_shl(cfg.out_frac_bits)?;
    (ceiling < (1u128 << crate::stark::requant_ext::MAX_MAG_BITS)).then_some(ceiling)
}

/// [`denominator_ceiling`] where the denominator carries an extra public power
/// of two: the faithful and decode attention paths fold `Wo`'s fp8 unscale into
/// it (`attn = U·2^-num_frac / (Σexp·2^s_wo)`), so the value the requant sees is
/// `Σexp · 2^log2_scale`, not `Σexp`.
///
/// A non-positive `log2_scale` only shrinks the denominator, so the unscaled
/// ceiling still bounds it and is returned unchanged. (An honest prover never
/// gets there: it builds the folded sum as `d << s_wo`, which requires
/// `s_wo >= 0`. The branch is here so a negative scale is a refusal-free upper
/// bound rather than an arithmetic surprise.)
///
/// `None` when the scaled product no longer fits the requant's `2^62` cap: the
/// same "no useful bound exists" refusal as the unscaled form.
pub fn denominator_ceiling_scaled(
    cols: usize,
    cfg: &WideExpConfig,
    log2_scale: i32,
) -> Option<u128> {
    let base = denominator_ceiling(cols, cfg)?;
    if log2_scale <= 0 {
        return Some(base);
    }
    let ceiling = base.checked_shl(log2_scale as u32)?;
    (ceiling < (1u128 << crate::stark::requant_ext::MAX_MAG_BITS)).then_some(ceiling)
}

/// `s_max` must be an exact dyadic at `frac_bits` of bounded magnitude: not a
/// free field element the prover can solve a linear equation for.
pub fn smax_ok(s_max: B, cfg: &WideExpConfig) -> bool {
    crate::wide::decompose_exact_dyadic::<B>(s_max, cfg.frac_bits, MAX_SMAX_BITS).is_some()
}

/// The revealed-then-challenged evaluation point for the emitted scaled claim:
/// squeezed AFTER the digits/`s_max` are absorbed, so the reconstruction is a
/// statement about the whole vector. Prover and verifier derive it identically.
pub fn post_reveal_point(transcript: &mut Transcript, n_vars: usize) -> Vec<E> {
    (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect()
}

/// Absorb the whole wide-exp reveal: the TABLES first (the config AND a digest
/// of the digit tables: [`WideExpTables::absorb`]), then `s_max`, then the
/// deltas. The tables lead because they are the statement the reveal witnesses
/// (see point 4 of the module doc); everything challenged afterwards: starting
/// with [`post_reveal_point`]: then depends on them. Prover and verifier call
/// this identically.
pub fn absorb(transcript: &mut Transcript, tables: &WideExpTables<B>, s_max: B, rho: &[i64]) {
    tables.absorb(transcript);
    transcript.absorb_field_elements(&[s_max]);
    absorb_rhos(transcript, rho);
}

/// Absorb the delta reveal: ONE little-endian `u64` per element.
///
/// **This is the repo-wide transcript fingerprint break.** It used to be
/// `num_digits` little-endian `u64`s per element (8x these bytes): see the
/// module doc for why the extra seven eighths carried no information and one
/// forgery class.
pub fn absorb_deltas(transcript: &mut Transcript, deltas: &[u64]) {
    transcript.absorb_u64s(deltas);
}

/// [`absorb_deltas`] for the mask-factored residual: ONE little-endian two's
/// complement `i64` per element.
///
/// Byte-identical to [`absorb_deltas`] wherever `rho == delta` (every `mask:
/// None` site), so the factorisation moves the Fiat-Shamir image at the resident
/// attention cover and NOWHERE ELSE.
pub fn absorb_rhos(transcript: &mut Transcript, rho: &[i64]) {
    transcript.absorb_i64s(rho);
}

pub fn exp_public(rho: &[i64], tables: &WideExpTables<B>) -> Option<Vec<B>> {
    if !tables.shape_ok() {
        return None;
    }
    Some(rho.iter().map(|&d| B::from(exp_at(tables, d, false))).collect())
}

/// The public (masked) scaled scores reconstructed from checked per-row deltas:
/// `scaled_i = s_max - delta_i·2^-frac` (exact, = the real scaled).
pub fn scaled_from_deltas(s_max: B, rho: &[i64], frac_bits: u32) -> Vec<B> {
    let inv = pow2::<B>(-(frac_bits as i32));
    rho.iter().map(|&d| s_max - signed_field(d) * inv).collect()
}

/// Verifier: recompute exp/scaled from the revealed digits, check the exp claim,
/// and emit the scaled claim. Returns `None` on any soundness failure.
pub fn verify_wide_exp_chained_ext(
    n_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &WideExpChainedProofExt,
) -> Option<EvalClaim<E>> {
    let cfg = tables.cfg;

    if !tables.matches_spec() {
        return None;
    }
    let n = 1usize << n_vars;
    if proof.rho.len() != n || exp_claim.point.len() != n_vars {
        return None;
    }
    // Budget: every delta strictly inside the sub-field cap ⇒ every delta ≥ 0 as
    // an integer (no field wrap), so `s_max` is an upper bound. No mask here, so
    // `rhos_in_budget` is the old unsigned clause at every position.
    if !rhos_in_budget(&proof.rho, n, None, &cfg) {
        return None;
    }
    // s_max must be a bounded exact dyadic, not a solvable free scalar.
    if !smax_ok(proof.s_max, &cfg) {
        return None;
    }
    // Max attained: some key has zero delta (its scaled score == s_max).
    if !proof.rho.iter().any(|&d| d == 0) {
        return None;
    }
    absorb(transcript, tables, proof.s_max, &proof.rho);
    // Post-reveal challenge point for the emitted scaled claim.
    let point = post_reveal_point(transcript, n_vars);

    // exp is public from the deltas: bind it to the incoming exp claim.
    let e_pub = exp_public(&proof.rho, tables)?;
    if eval_base_at_ext(&e_pub, &exp_claim.point) != exp_claim.value {
        return None;
    }
    // scaled is public from the deltas: emit the onward claim at ρ.
    let sc_pub = scaled_from_deltas(proof.s_max, &proof.rho, cfg.frac_bits);
    Some(EvalClaim { value: eval_base_at_ext(&sc_pub, &point), point })
}

// ---------------------------------------------------------------------------
// Multi-row (S-query) variant: a scaled MATRIX of `2^n_row_vars` query rows, each
// a softmax over `2^n_col_vars` keys with its OWN max/digits. exp & scaled are
// still public functions of the (per-row) revealed digits; the whole matrix's
// exp claim is checked and the scaled claim emitted in one shot. Needed for the
// prompt (all query positions) attention.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct WideExpMatrixProofExt {
    pub s_max: Vec<B>, // per query row
    /// `[row*cols + key]`: the delta with the PUBLIC causal mask FACTORED OUT
    /// (see [`mask_offset`]): `rho = delta − 2^(CAUSAL_MASK_MAGNITUDE_LOG2 +
    /// frac)·1{masked}`. At a site with no mask (`mask: None`) `rho` IS the
    /// delta and is non-negative; at a masked position it is the ordinary
    /// residual and **is signed**.
    pub rho: Vec<i64>,
}

/// **THE PUBLIC CAUSAL-MASK FACTORISATION, as one predicate.** `Some(row_lo)`
/// says this block's rows start at global query index `row_lo` and its columns
/// at 0, so block-local `(r, c)` is masked exactly when `c > row_lo + r`. `None`
/// says the site carries no causal mask (the LM head / CE softmax, the decode
/// row, the training backward).
///
/// Both sides derive `row_lo` from `resident::attn::sound::causal_blocks`, which
/// is a function of `n_s_vars` alone: nothing here is handed.
#[inline]
pub fn is_masked(mask: Option<usize>, r: usize, c: usize) -> bool {
    matches!(mask, Some(row_lo) if c > row_lo + r)
}

#[inline]
pub fn mask_offset() -> B {
    pow2::<B>(crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32)
}

/// `rho` as a field element, balanced: a negative residual embeds as `p − |rho|`.
///
/// The budget keeps `|rho| < 2^MAX_DELTA_BITS ≪ p/2`, so this is injective and
/// field equality of the reconstructed scores is integer equality: the same
/// property the unsigned delta had from `delta < 2^62`.
#[inline]
pub fn signed_field(rho: i64) -> B {
    if rho < 0 { -B::from(rho.unsigned_abs()) } else { B::from(rho as u64) }
}

#[inline]
fn exp_at(tables: &WideExpTables<B>, rho: i64, masked: bool) -> u64 {
    if masked { 0 } else { tables.exp_fixed_from_delta(rho as u64) }
}

/// Matrix twin of [`absorb`]: same tables-first ordering.
pub fn absorb_matrix(
    transcript: &mut Transcript,
    tables: &WideExpTables<B>,
    s_max: &[B],
    rho: &[i64],
) {
    tables.absorb(transcript);
    transcript.absorb_field_elements(s_max);
    absorb_rhos(transcript, rho);
}

pub fn exp_denominators(
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    rho: &[i64],
) -> Option<(Vec<B>, Vec<u128>)> {

    if !tables.shape_ok()
        || n_row_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM
        || n_col_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM
    {
        return None;
    }
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if rho.len() != rows * cols {
        return None;
    }
    // No mask: this door serves the decode row and the training backward, both
    // of which reveal the delta itself. The causal cover's assembly, with the
    // multiplexer, is `exp_denominators_blocks`.
    let e_int: Vec<u64> = rho.iter().map(|&d| exp_at(tables, d, false)).collect();
    let e_pub: Vec<B> = e_int.iter().map(|&e| B::from(e)).collect();
    let d_int: Vec<u128> = (0..rows)
        .map(|r| e_int[r * cols..(r + 1) * cols].iter().map(|&e| e as u128).sum())
        .collect();
    Some((e_pub, d_int))
}

/// Verifier for `prove_wide_exp_matrix_ext`. Returns the scaled-scores claim AND
/// the per-row exp sums (unfolded denominators) for the caller to bind to `D`.
pub fn verify_wide_exp_matrix_ext(
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &WideExpMatrixProofExt,
) -> Option<(EvalClaim<E>, Vec<B>)> {

    if !tables.matches_spec() {
        return None;
    }
    let e_pub = exp_public(&proof.rho, tables)?;
    let claim = verify_wide_exp_matrix_given_exp_ext(
        n_row_vars, n_col_vars, tables, &e_pub, exp_claim, transcript, proof,
    )?;
    let cols = 1usize << n_col_vars;
    let row_sums =
        (0..1usize << n_row_vars).map(|r| e_pub[r * cols..(r + 1) * cols].iter().copied().sum());
    Some((claim, row_sums.collect()))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_wide_exp_matrix_given_exp_ext(
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    e_pub: &[B],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &WideExpMatrixProofExt,
) -> Option<EvalClaim<E>> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    // `e_pub` is a caller argument: it must be the matrix, at this arity, or the
    // exp-claim check below is about the wrong vector.
    if e_pub.len() != rows * cols {
        return None;
    }

    if !tables.matches_spec() {
        return None;
    }
    if exp_claim.point.len() != n_row_vars + n_col_vars {
        return None;
    }
    // `None`: the one-block door serves the sites with no causal mask.
    let claim = verify_wide_exp_block_ext(n_row_vars, n_col_vars, None, tables, transcript, proof)?;
    if eval_base_at_ext(e_pub, &exp_claim.point) != exp_claim.value {
        return None;
    }
    Some(claim)
}

/// CONTROL SWITCH (`#[cfg(test)]` of this crate only; never in a
/// proof or verifier build): the per-row `s_max` bound check of
/// [`verify_wide_exp_block_ext`]. Default ON; only a control test turns it
/// off, per thread, and the guard restores it on exit.
#[cfg(test)]
pub mod test_switch {
    use std::cell::Cell;
    thread_local! { static SMAX_OFF: Cell<bool> = const { Cell::new(false) }; }
    pub fn smax_check_off() -> bool {
        SMAX_OFF.with(|c| c.get())
    }
    pub fn with_smax_check_off<R>(f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                SMAX_OFF.with(|c| c.set(false));
            }
        }
        SMAX_OFF.with(|c| c.set(true));
        let _r = Reset;
        f()
    }
}

/// [`verify_wide_exp_matrix_given_exp_ext`] WITHOUT the exp binding: the reveal
/// checks, the absorb, the post-reveal point and the emitted scaled claim.
///
/// **`pub(crate)`, and the exp binding is the caller's contract.** On its own
/// this says only "these deltas are in budget and each row attains its `s_max`";
/// nothing here ties them to the `exp` the av-side is chaining. The reason it
/// exists is the CAUSAL BLOCK COVER
/// (`crate::resident::attn::sound::causal_blocks`): one head's exp matrix is
/// revealed as several sub-rectangles, so the single `exp` claim is checked ONCE
/// against the assembled matrix (`exp_denominators_blocks`) instead of once per
/// block. `verify_wide_exp_matrix_given_exp_ext` is the one-block door that does
/// both, and `verify_wide_exp_matrix_ext` the self-deriving public one.
///
/// Transcript-identical to the pre-split body: the exp equality touches no
/// transcript byte, so hoisting it past the absorb moves nothing.
pub(crate) fn verify_wide_exp_block_ext(
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    tables: &WideExpTables<B>,
    transcript: &mut Transcript,
    proof: &WideExpMatrixProofExt,
) -> Option<EvalClaim<E>> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let cfg = tables.cfg;
    if !tables.matches_spec() {
        return None;
    }
    if proof.rho.len() != rows * cols || proof.s_max.len() != rows {
        return None;
    }
    // Residual budget: `rho ≥ 0` at every UNMASKED position (⇒ `s_max` bounds
    // every score the softmax sums), bounded magnitude everywhere (⇒ no `+p`
    // alias is representable). See `rhos_in_budget` for why the masked clause is
    // signed.
    if !rhos_in_budget(&proof.rho, cols, mask, &cfg) {
        return None;
    }
    #[cfg(test)]
    let smax_check = !test_switch::smax_check_off();
    #[cfg(not(test))]
    let smax_check = true;
    if smax_check && proof.s_max.iter().any(|&m| !smax_ok(m, &cfg)) {
        return None;
    }

    for r in 0..rows {
        if !(0..cols).any(|c| proof.rho[r * cols + c] == 0 && !is_masked(mask, r, c)) {
            return None;
        }
    }
    absorb_matrix(transcript, tables, &proof.s_max, &proof.rho);
    let point = post_reveal_point(transcript, n_row_vars + n_col_vars);
    // `scaled = s_max − (rho + 2^(26+frac)·1{masked})·2^-frac`, i.e. the MASKED
    // scaled score, exactly as before the factorisation: the mask term is added
    // back here from the public index, so the caller's `causal_mask_mle`
    // subtraction and every claim downstream of it are untouched.
    let inv = pow2::<B>(-(cfg.frac_bits as i32));
    let off = mask_offset();
    let sc_pub: Vec<B> = (0..rows * cols)
        .map(|i| {
            let v = proof.s_max[i / cols] - signed_field(proof.rho[i]) * inv;
            if is_masked(mask, i / cols, i % cols) { v - off } else { v }
        })
        .collect();
    Some(EvalClaim { value: eval_base_at_ext(&sc_pub, &point), point })
}

/// [`exp_denominators`] over a CAUSAL BLOCK COVER: assemble the full `s × s`
/// public exp matrix out of the per-block reveals and sum its rows.
///
/// **The skipped positions are filled with ZERO, and the entitlement to do that
/// is `stark::layer_ext::causal_mask_dominates`, not an assumption.** Everything
/// outside the cover is strictly above the diagonal, where the public additive
/// mask `−2^CAUSAL_MASK_MAGNITUDE_LOG2` is: since it was raised to 26 ,
/// provably below the whole reachable score range, so `exp_fixed_from_delta` is
/// identically 0 there for ANY data. `causal_blocks` consults that predicate and
/// hands back the single full-matrix block wherever it fails, so this function
/// never zeroes a position the mask has not actually zeroed.
///
/// The verifier is therefore not TRUSTING a zero it was handed; it is writing
/// the only value the public construction admits, and there is no proof field in
/// which a prover could say otherwise. That is the soundness delta of the cover
/// on the exp side: a class of forgery that used to be checked is now
/// unrepresentable.
///
/// `None` on any arity mismatch, an unusable table, or an over-`MAX_LOG2_DIM`
/// dimension: the caller has not validated the proof yet.
pub fn exp_denominators_blocks(
    n_s_vars: usize,
    blocks: &[(usize, usize, usize)],
    tables: &WideExpTables<B>,
    proofs: &[WideExpMatrixProofExt],
) -> Option<(Vec<B>, Vec<u128>)> {
    if !tables.shape_ok()
        || n_s_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM
        || blocks.len() != proofs.len()
    {
        return None;
    }
    let s = 1usize << n_s_vars;
    let mut e_int = vec![0u64; s * s];
    for (&(nrv, ncv, row_lo), pr) in blocks.iter().zip(proofs) {
        let (rows, cols) = (1usize << nrv, 1usize << ncv);
        if pr.rho.len() != rows * cols || row_lo + rows > s || cols > s {
            return None;
        }
        for r in 0..rows {
            let (src, dst) = (r * cols, (row_lo + r) * s);
            for c in 0..cols {
                // THE MULTIPLEXER (`exp_at`). Inside the cover the masked
                // positions used to zero themselves: the mask term rode in the
                // delta and `exp_fixed_from_delta` underflowed. With the term
                // factored out the zero is written from the public index, by the
                // same entitlement (`causal_mask_dominates`) that lets the
                // positions OUTSIDE the cover stay zero two lines up.
                e_int[dst + c] = exp_at(tables, pr.rho[src + c], is_masked(Some(row_lo), r, c));
            }
        }
    }
    let e_pub: Vec<B> = e_int.iter().map(|&e| B::from(e)).collect();
    let d_int: Vec<u128> =
        (0..s).map(|r| e_int[r * s..(r + 1) * s].iter().map(|&e| e as u128).sum()).collect();
    Some((e_pub, d_int))
}

// ===========================================================================
// THE CHECK THE MASK FACTORISATION FORCED: `c*_r ≤ r`
// ===========================================================================
