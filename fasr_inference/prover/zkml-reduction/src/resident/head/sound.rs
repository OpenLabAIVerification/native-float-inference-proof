use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::resident::reduce::masked_port;
use crate::sumcheck_ext::{eval_ext_mle, verify_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use crate::goldilocks::lift;

/// eq-weights of an extension point, little-endian (`bit_j(i) ↔ z[j]`): the
/// indexing every MLE in this codebase uses (`sumcheck_ext::eval_base_at_ext`,
/// `pcs::eq_evals`).
pub use crate::goldilocks::eq_weights as eq_weights_ext;

// ---------------------------------------------------------------- Z7: exact 0xF6 hooks
//
// Every hook keys on `is_v6zk(byte)` (the exact byte), never on `base_version`, so the head
// proofs of 0x04, 0xF4 and 0xF5 are unchanged (256-byte sweep in the tests).

use crate::fasr_next::head_masked::{clear_head_form_gate, HeadClearForm};
use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::registration_v4::v6zk;

thread_local! {
    /// The SB14 tokenizer digest the caller adopted for this verification (`None`: unset).
    static V6_TOKENIZER_DIGEST: std::cell::Cell<Option<[u8; 32]>> = const { std::cell::Cell::new(None) };
    /// The name of the last 0xF6 head refusal on this thread, cleared by the read.
    static V6_HEAD_LAST: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Adopt the SB14 tokenizer digest for the head screen of version 6. Unset refuses by the RA17
/// name at 0xF6 (fail closed): the digest is never read from the proof.
pub fn set_v6zk_tokenizer_digest(d: Option<[u8; 32]>) {
    V6_TOKENIZER_DIGEST.with(|c| c.set(d));
}

/// The SB14 tokenizer digest adopted on this thread (`None`: unset).
pub fn v6zk_tokenizer_digest() -> Option<[u8; 32]> {
    V6_TOKENIZER_DIGEST.with(|c| c.get())
}

/// The name of the last 0xF6 head refusal of this thread, cleared by the read.
pub fn take_v6zk_head_refusal() -> Option<&'static str> {
    V6_HEAD_LAST.with(|c| c.take())
}

/// W6 / HN6 at exact 0xF6: the revealed head row-scale certificate and `x_final_batch` are
/// replaced by layer-15 Mode T (`n3_mode_t`) and must be absent. Inert at every other byte.
pub fn head_rowscale_cert_v6_at(
    byte: u8,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
) -> Result<(), &'static str> {
    if !is_v6zk(byte) {
        return Ok(());
    }
    if has_rowscale_cert || has_x_final_batch {
        return Err(crate::fasr_next::n3_slot0::N3Name::RevealedRowscaleCert.name());
    }
    Ok(())
}

fn v6zk_refused(name: &'static str, at: &str) {
    V6_HEAD_LAST.with(|c| c.set(Some(name)));
    eprintln!("[V6] REFUSED {name} ({at})");
    let _ = crate::skel::v4port::named::<()>(name);
}

/// **RA14, then RA17 and RA13** at the exact byte 0xF6 (A3-8): the vocabulary variables must be
/// the registered 17, the SB14 digest must be a row of the tokenizer table, and every prompt id,
/// reply id and EOS id must be below `n_vocab_tok = 128,256` (not the padded `2^17`).
/// `Ok(())` at every other byte. The name is the refusal of `v6zk`.
pub fn ra14_screen_at(
    byte: u8,
    n_vocab_vars: usize,
    ids: &[usize],
    out: &OutputClaim,
    digest: Option<&[u8; 32]>,
) -> Result<(), &'static str> {
    if !is_v6zk(byte) {
        return Ok(());
    }
    v6zk::check_vocab_shape(n_vocab_vars).map_err(|r| r.name)?;
    let all: Vec<u64> = ids.iter().chain(&out.response).chain(&out.eos_ids).map(|&i| i as u64).collect();
    v6zk::vocab_screen(digest.unwrap_or(&[0u8; 32]), &all).map(|_| ()).map_err(|r| r.name)
}

/// **N-B7 (CC-66): the argmax range.** At the exact byte 0xF6 the argmax runs over the
/// `ARGMAX_VOCAB_V6 = 128,256` real columns, never over the zero-padded `2^17` row: a padded
/// logit is exactly 0, so over the padded row an honest reply with every real logit below 0
/// would pick a pad id. At every other byte the range is the whole row (`1 << n_vocab_vars`).
/// A row narrower than 128,256 keeps its own width (the toy shapes of the tests).
pub fn argmax_range_at(byte: u8, n_vocab_vars: usize) -> usize {
    let full = 1usize << n_vocab_vars;
    if is_v6zk(byte) {
        full.min(v6zk::ARGMAX_VOCAB_V6 as usize)
    } else {
        full
    }
}

/// The prover twin of the clear-form gate: at 0xF6 the plaintext head parts 12, 3 and 4 cannot
/// be emitted, so the prover refuses before it spends the head (the name is the first refusal).
pub fn v6zk_head_prover_gate(byte: u8, has_rowscale_out: bool) -> Result<(), &'static str> {
    if has_rowscale_out {
        clear_head_form_gate(byte, HeadClearForm::RowscaleOut).map_err(|r| r.name())?;
    }
    clear_head_form_gate(byte, HeadClearForm::TieLogitsFinal).map_err(|r| r.name())?;
    clear_head_form_gate(byte, HeadClearForm::NormFinals).map_err(|r| r.name())
}

/// Verifier hook: `true` when the clear head `form` is refused at the thread's statement byte.
fn v6zk_clear_refused(form: HeadClearForm, at: &str) -> bool {
    match clear_head_form_gate(masked_port::statement_byte(), form) {
        Ok(()) => false,
        Err(r) => {
            v6zk_refused(r.name(), at);
            true
        }
    }
}

/// Log2 dims the head reduction needs.
#[derive(Clone, Copy, Debug)]
pub struct HeadDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

pub fn seed_head_transcript(t: &mut Transcript, dims: HeadDims, commitments: &[&LigeroCommitment]) {
    t.absorb_bytes(b"zkml-resident-sound-head-v1");
    t.absorb_field_elements(&[
        B::from(dims.n_s_vars as u64),
        B::from(dims.n_model_vars as u64),
        B::from(dims.n_vocab_vars as u64),
        B::from(commitments.len() as u64),
    ]);
    for c in commitments {
        t.absorb_bytes(&c.root);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct OutputClaim {
    /// Number of PROMPT tokens; the first claimed position is `prompt_len - 1`.
    /// At least 1: position 0 is the first row that predicts anything.
    pub prompt_len: usize,
    /// The generated tokens, in order, one per claimed position. Non-empty.
    pub response: Vec<usize>,
    /// **THE PUBLIC END-OF-SEQUENCE SET.** Empty = the span must reach the
    /// window end; non-empty = it may stop earlier, but only on one of these
    /// tokens. See [`Self::span_ends_legally`] and
    /// `zkml_verifier::sound_inference::SoundInferenceStatement::eos_ids`.
    pub eos_ids: Vec<usize>,
}

impl OutputClaim {
    /// The single-position claim: position `pos` predicts `token`, nothing else
    /// is claimed. What every call site built before the whole-response
    /// statement landed.
    pub fn single(pos: usize, token: usize) -> Self {
        OutputClaim { prompt_len: pos + 1, response: vec![token], eos_ids: Vec::new() }
    }

    /// The sequence position claim `i` is about.
    pub fn pos(&self, i: usize) -> usize {
        self.prompt_len - 1 + i
    }

    /// `R`, the number of claimed positions.
    pub fn len(&self) -> usize {
        self.response.len()
    }

    pub fn is_empty(&self) -> bool {
        self.response.is_empty()
    }

    pub fn in_range(&self, seq_len: usize, vocab: usize) -> bool {
        self.prompt_len >= 1
            && !self.response.is_empty()
            && self.prompt_len - 1 + self.response.len() <= seq_len
            && self.response.iter().all(|&t| t < vocab)
            && self.eos_ids.iter().all(|&t| t < vocab)
            && self.eos_ids.len() <= vocab
            && self.eos_ids.windows(2).all(|w| w[0] < w[1])
    }

    pub fn span_ends_legally(&self, seq_len: usize) -> bool {
        self.prompt_len - 1 + self.response.len() == seq_len
            || self.response.last().is_some_and(|t| self.eos_ids.contains(t))
    }
}

/// Absorb the whole output claim and ALL `R` revealed logits rows, BEFORE the
/// vocabulary challenge is squeezed. Prover and verifier call this identically.
///
/// Order is the protocol: the claim leads (it is the smaller, fixed-size part and
/// it says what the rows are *about*), then the rows themselves. `r_v` follows,
/// and `ρ` follows `r_v`, so a prover that picks a row after seeing either does
/// not exist.
///
/// `row_scales` is `rf[out.pos(i)]` for each claimed `i`, and it is here rather
/// than only in the later `reduce::absorb_row_scales` because it is a public
/// parameter OF THE OUTPUT CLAIM: the claim is `argmax(rf[p]·x_final[p]·W)` and
/// `rf[p]` is what [`decoded_row`] divides the revealed row by. A public
/// parameter that reaches the record only AFTER the challenge that tests it is
/// this repo's dominant defect shape, so it goes in first. The later absorb is
/// unchanged and this is an additional one, not a move ,
/// `reduce::rowscale_reduce` still mirrors itself on both sides.
pub fn absorb_output_claim(t: &mut Transcript, out: &OutputClaim, row_scales: &[B], logit_rows: &[B]) {
    // A NEW DOMAIN TAG, not a second use of `…/output-claim/v1`. Reusing it
    // would let a v26 and a v27 transcript COLLIDE on an `R = 1` proof: the
    // "one absorb away from re-admitting them" hazard `absorb_token_ids`
    // documents, in the one place where the two shapes coincide.
    t.absorb_bytes(b"zkml/head/output-span/v1");
    // `prompt_len` and `R`, then the tokens: the POSITION LIST IS DERIVED, never
    // handed. A prover-supplied list of positions would re-open "the prover
    // claims the positions it can answer".
    t.absorb_u64s(&[out.prompt_len as u64, out.response.len() as u64]);
    t.absorb_u64s(&out.response.iter().map(|&x| x as u64).collect::<Vec<u64>>());
    absorb_eos_ids(t, out);
    t.absorb_field_elements(row_scales);
    t.absorb_field_elements(logit_rows);
}

fn absorb_eos_ids(t: &mut Transcript, out: &OutputClaim) {
    if out.eos_ids.is_empty() {
        return;
    }
    t.absorb_bytes(b"zkml/head/output-span-eos/v1");
    t.absorb_u64s(&[out.eos_ids.len() as u64]);
    t.absorb_u64s(&out.eos_ids.iter().map(|&x| x as u64).collect::<Vec<u64>>());
}

pub fn absorb_output_claim_root(
    t: &mut Transcript,
    out: &OutputClaim,
    row_scales: &[B],
    max: &[B],
    c: &LigeroCommitment,
) {
    absorb_output_claim_fields(t, out, row_scales, max);
    t.absorb_bytes(&c.root);
}

/// The S2 absorb without the root bytes (version 4, E-18 form C).
pub fn absorb_output_claim_fields(t: &mut Transcript, out: &OutputClaim, row_scales: &[B], max: &[B]) {
    t.absorb_bytes(b"zkml/head/output-span/v1");
    t.absorb_u64s(&[out.prompt_len as u64, out.response.len() as u64]);
    t.absorb_u64s(&out.response.iter().map(|&x| x as u64).collect::<Vec<u64>>());
    absorb_eos_ids(t, out);
    t.absorb_field_elements(row_scales);
    t.absorb_field_elements(max);
}

/// Absorb the PROMPT. Same discipline as [`absorb_output_claim`] and for the same
/// reason: the ids are spent at the BOTTOM of the chain (the embedding gather),
/// but they have to be in the record before the TOP of it squeezes anything, or a
/// prover picks the prompt to suit the challenges.
/// **AN EMPTY SLICE IS THE PRIVATE-PROMPT ARM, AND ABSORBS NOTHING**: not even
/// the domain tag. `token_ids` leaving the STATEMENT (`wire::VERSION` 19) is only
/// half of the change; a proof whose transcript still separated a domain for them
/// would be one absorb away from re-admitting them, and the reveal law is written
/// over what is in the record.
///
/// Unambiguous because `SoundInferenceStatement::shape_ok` floors `n_s_vars` at
/// 1, so a public prompt is `2^n_s_vars >= 2` ids and this slice is never empty
/// on that arm. `zkml_reduction::resident::model::sound::TokenBinding::ids` is the
/// `Option` that carries the decision; this is where it lands.
pub fn absorb_token_ids(t: &mut Transcript, ids: &[usize]) {
    if ids.is_empty() {
        return;
    }
    t.absorb_bytes(b"zkml/head/token-ids/v1");
    t.absorb_u64s(&ids.iter().map(|&i| i as u64).collect::<Vec<u64>>());
}

/// The magnitude budget a decoded logit is held to: [`crate::scale::MANTISSA_BITS`],
/// the 62-bit budget every declared exponent in this proof is already held to.
///
/// It is a fail-closed sanity screen, not the thing that makes [`decoded_row`]
/// correct: that is the DERIVED frac. A decode that overflows it is a refusal.
pub const MAX_LOGIT_BITS: u32 = crate::scale::MANTISSA_BITS;

pub fn decoded_row(row: &[B], row_scale: B, frac: u32) -> Option<Vec<i128>> {
    use ark_ff::Field;
    // Divide out the row scale in the FIELD rather than folding its frac into
    // `frac`: `rf[pos]` is `m·2^-k` with `m` free, so only the `2^-k` part is an
    // exponent and `m` has to go somewhere. Positive, hence order-preserving ,
    // `row_scales_are_positive_dyadics` has already screened `rf`.
    let inv = row_scale.inverse()?;
    row.iter()
        .map(|&x| {
            let (neg, m) = crate::wide::decompose_exact_dyadic::<B>(x * inv, frac, MAX_LOGIT_BITS)?;
            let m = m as i128;
            Some(if neg { -m } else { m })
        })
        .collect()
}

/// The frac [`decoded_row`] decodes at, once `rf[pos]` has been divided out:
/// `x_final_frac + leaf(W_unemb)`. `None` if it overflows the budget.
///
/// `pub` since wire v28: the committed logit-row arm needs it on BOTH sides ,
/// the prover to build the mantissa column, the verifier to build the ρ-fold's
/// per-row weight `a_i = rf[p_i]^-1·2^f`.
pub fn logit_frac(x_final_frac: u32, w_unemb_frac: u32) -> Option<u32> {
    let f = x_final_frac.checked_add(w_unemb_frac)?;
    (f <= MAX_LOGIT_BITS).then_some(f)
}

/// **THE INDEX TIE.** Is `out.token` the argmax of `row`?
///
/// An INDEX, not a maximum. "Some coordinate attains the max" is all a
/// delta-nonnegativity argument gives you on its own, and it is not the claim
/// anyone wants to make; "coordinate 12366 attains it" is.
///
/// **FIRST maximum wins**: `torch.argmax` / `np.argmax` semantics, and
/// therefore the semantics every `ref_argmax` in this repo was produced under.
/// The predicate is deliberately NOT symmetric: strictly greater than everything
/// BEFORE it, greater-or-equal to everything after. A tie is therefore ACCEPTED
/// and broken to the lowest index rather than refused, which also makes the
/// predicate TOTAL: exactly one index satisfies it for any decodable row,
/// including a row of equal values.
pub fn row_argmax_is(
    row: &[B],
    row_scale: B,
    x_final_frac: u32,
    w_unemb_frac: u32,
    token: usize,
    n_vocab_vars: usize,
) -> bool {
    row_argmax_is_at(masked_port::statement_byte(), row, row_scale, x_final_frac, w_unemb_frac, token, n_vocab_vars)
}

/// [`row_argmax_is`] at an explicit statement byte. At `0xF6` / `0xF7` (`is_v6zk`) only the first
/// [`argmax_range_at`] columns compete, `token` must lie in that range, and every pad cell
/// `[range..row.len())` must be zero (N-B7, CC-66).
pub fn row_argmax_is_at(
    byte: u8,
    row: &[B],
    row_scale: B,
    x_final_frac: u32,
    w_unemb_frac: u32,
    token: usize,
    n_vocab_vars: usize,
) -> bool {
    if row.len() != 1usize << n_vocab_vars {
        return false;
    }
    let range = argmax_range_at(byte, n_vocab_vars);
    if token >= range {
        return false;
    }
    if range < row.len() && row[range..].iter().any(|x| !x.is_zero()) {
        return false;
    }
    let Some(f) = logit_frac(x_final_frac, w_unemb_frac) else { return false };
    let Some(c) = decoded_row(row, row_scale, f) else { return false };
    if range < c.len() && c[range..].iter().any(|&x| x != 0) {
        return false;
    }
    let best = c[token];
    c[..range].iter().enumerate().all(|(v, &x)| if v < token { x < best } else { x <= best })
}

pub fn response_argmax_is(
    rows: &[B],
    row_scales: &[B],
    x_final_frac: u32,
    w_unemb_frac: u32,
    out: &OutputClaim,
    n_vocab_vars: usize,
) -> bool {
    let vocab = 1usize << n_vocab_vars;
    if rows.len() != out.len() * vocab || row_scales.len() != out.len() {
        return false;
    }
    out.response.iter().enumerate().all(|(i, &tok)| {
        row_argmax_is(
            &rows[i * vocab..(i + 1) * vocab],
            row_scales[i],
            x_final_frac,
            w_unemb_frac,
            tok,
            n_vocab_vars,
        )
    })
}

/// The index [`row_argmax_is`] accepts, for the prover. `torch.argmax`: the FIRST
/// coordinate attaining the maximum of the decoded row.
///
/// Returns `None` when the row does not decode: which is a PROVER-side bug (a
/// mis-derived `w_unemb_frac`, or a logit past the mantissa budget), not a
/// forgery, so the caller should say so rather than ship a claim the verifier
/// will refuse.
pub fn row_argmax(row: &[B], row_scale: B, x_final_frac: u32, w_unemb_frac: u32) -> Option<usize> {
    row_argmax_at(masked_port::statement_byte(), row, row_scale, x_final_frac, w_unemb_frac)
}

/// [`row_argmax`] at an explicit statement byte: at exact 0xF6 the maximum is taken over the
/// real columns only (N-B7), so a zero pad cell never beats an all-negative real row.
pub fn row_argmax_at(byte: u8, row: &[B], row_scale: B, x_final_frac: u32, w_unemb_frac: u32) -> Option<usize> {
    let c = decoded_row(row, row_scale, logit_frac(x_final_frac, w_unemb_frac)?)?;
    let range = if row.len().is_power_of_two() {
        argmax_range_at(byte, row.len().trailing_zeros() as usize)
    } else {
        row.len()
    };
    let mut best = 0usize;
    for v in 1..range.min(c.len()) {
        if c[v] > c[best] {
            best = v;
        }
    }
    Some(best)
}

pub fn head_logits_r_v(t: &mut Transcript, dims: HeadDims) -> Vec<E> {
    (0..dims.n_vocab_vars).map(|_| challenge_goldilocks2(t)).collect()
}

/// **THE BATCHED TIE'S PUBLIC WEIGHT POLYNOMIAL.**
///
/// `q(s) = Σ_i ρ^i · eq(bin(p_i), s)` over the `2^n_s_vars` sequence axis, where
/// `p_i = out.pos(i)`. Both sides build it from PUBLIC data: the claim and one
/// squeezed `ρ`: so the prover contributes nothing to it.
///
/// This is what turns `R` separate row claims into ONE evaluation of the logits
/// multilinear: `Σ_s q(s)·L(r_v, s) = Σ_i ρ^i · L(r_v, bin(p_i))`, and the
/// right-hand side is the number the verifier computes for itself from the
/// revealed rows. `R` head reductions would cost `R×` the head; this costs one
/// `n_s_vars`-round sum-check.
pub fn response_tie_weights(out: &OutputClaim, rho: E, n_s_vars: usize) -> Vec<E> {
    let mut q = vec![E::zero(); 1usize << n_s_vars];
    let mut p = E::one();
    for i in 0..out.len() {
        q[out.pos(i)] += p;
        p *= rho;
    }
    q
}

/// [`response_tie_weights`] with each claimed position's weight divided by the
/// row's own scale: `q'(s) = Σ_i ρ^i·a_i·eq(bin(p_i), s)`, `a_i = rf[p_i]^-1·2^f`.
///
/// **THE COMMITTED ARM'S ONE LINE OF ARITHMETIC, AND IT IS PUBLIC.** The
/// committed column is the DECODED MANTISSA `M = logits·rf^-1·2^f`
/// (`committed_logit_row`'s module doc says why), and `row_i = M_i·a_i^-1`, so
/// weighting by `a_i` here makes the tie's claimed sum `Σ_i ρ^i·M̃_i(r_v)` ,
/// GEOMETRIC weights, which `committed_logit_row::geom_point` turns into ONE
/// evaluation of the commitment. With the plaintext weights it would be a
/// per-row diagonal, which is `R` claims the verifier would have to be handed
/// the values of.
///
/// Both sides build it from the claim, the squeezed `ρ` and the public row
/// scales; the prover contributes nothing to it, exactly as before. `None` if
/// some row scale has no inverse: the refusal `decoded_row` makes on the
/// plaintext arm.
pub fn response_tie_weights_scaled(
    out: &OutputClaim,
    rho: E,
    n_s_vars: usize,
    a: &[E],
) -> Option<Vec<E>> {
    if a.len() != out.len() {
        return None;
    }
    let mut q = vec![E::zero(); 1usize << n_s_vars];
    let mut p = E::one();
    for i in 0..out.len() {
        q[out.pos(i)] += p * a[i];
        p *= rho;
    }
    Some(q)
}

/// `a_i = rf[p_i]^-1 · 2^f` for every claimed position: the PUBLIC per-row
/// factor that turns a raw logits row into its decoded mantissa column. `None`
/// if the frac overflows the budget or a row scale has no inverse, which are the
/// two refusals [`decoded_row`] already makes.
pub fn row_mantissa_factors(
    rf_out: &[B],
    x_final_frac: u32,
    w_unemb_frac: u32,
) -> Option<Vec<E>> {
    use ark_ff::Field;
    let f = logit_frac(x_final_frac, w_unemb_frac)?;
    let two_f = crate::wide::pow2::<B>(f as i32);
    rf_out.iter().map(|&r| Some(lift(r.inverse()? * two_f))).collect()
}

/// The tie's CLAIMED SUM, `Σ_i ρ^i · Σ_v eq(r_v,v)·row_i[v]`, computed from the
/// revealed rows. Nothing here is read off the proof as a scalar: the rows are
/// absorbed before `r_v` and `ρ` are squeezed, and this value is what the
/// sum-check must reproduce.
pub fn response_tie_sum(rows: &[B], r_v: &[E], rho: E, n_vocab_vars: usize) -> E {
    let vocab = 1usize << n_vocab_vars;
    let mut acc = E::zero();
    let mut p = E::one();
    for chunk in rows.chunks(vocab) {
        acc += p * crate::sumcheck_ext::eval_base_at_ext(chunk, r_v);
        p *= rho;
    }
    acc
}

/// The head reduction proof. Everything here is either a sum-check transcript or
/// a value the verifier re-derives/checks: no trusted scalars.
pub struct SoundHeadProof {

    pub logit_rows: Vec<B>,

    pub tie: SumcheckExtProof,
    /// `L(r_v, r_s)`: the tie's final evaluation of the logits, and the claim
    /// value the unembed reduction is driven from. Checked, not trusted: the
    /// tie's final expected product must equal `q(r_s) · logits_final`, and
    /// `q(r_s)` is recomputed by the verifier from public data. Same shape as
    /// [`Self::u_final`] / [`Self::x_final_final`] on the norm sum-check.
    pub logits_final: E,

    pub rowscale_cert: Option<crate::rowscale_certify::RowScaleCertProof>,

    pub x_final_batch: Option<crate::resident::reduce::BatchClaimsProof>,
    /// Masked unembedding DS (11.6 (h), E-17): `mu_t`; then no `w_final` on the wire.
    pub mu_t: Option<E>,
    /// Matmul sum-check over the contracted `d_model` axis (n_model_vars rounds).
    pub unembed: SumcheckExtProof,
    /// `normed` MLE at `(k_point ‖ r_s)`: the claim that continues into the norm.
    pub normed_final: E,
    /// `W_unemb` MLE at `(r_v ‖ k_point)`: discharged by `w_open`.
    pub w_final: E,
    /// Ligero opening of `W_unemb` at `(r_v ‖ k_point)`.
    pub w_open: LigeroProofExt,
    /// Row sum-check pushing the `normed` claim through the RMSNorm row-scale
    /// (n_s_vars rounds).
    pub norm: SumcheckExtProof,
    /// Final evaluation of the PUBLIC row-weight vector `u`: the verifier
    /// recomputes this from `rf` and rejects a mismatch.
    pub u_final: E,
    /// `x_final` MLE at `(k_point ‖ r_s2)`: the claim handed to the layer chain.
    pub x_final_final: E,

    pub rowscale_out: Option<Vec<B>>,
    /// **THE ROWS, COMMITTED** (`ZKML_COMMITTED_LOGIT_ROW=1`, wire v28,
    /// [`crate::committed_logit_row`]). `Some` exactly on that arm, and
    /// [`Self::logit_rows`] is EMPTY exactly then: the mismatch is refused by
    /// name, in both directions.
    ///
    /// It carries one commitment root, the `R` declared maxima, two evaluation
    /// scalars, the shared-α range lookup, one batch and ONE opening. What it
    /// REMOVES is `R·2^n_vocab_vars` plaintext field elements, i.e. `R·vocab`
    /// exact linear equations in `W_unemb` per proof.
    pub logit_rows_c: Option<crate::committed_logit_row::CommittedLogitRowProof>,
    /// Live C1b parts 3 and 12 (`HeadTie` + `RowscaleOutHead`): masked `RF + DS(Z0) + M(Z0)`.
    /// Present iff `head_p312_masked_now()` on hiding weights (`0xF5` off `CLEAR_AT_C1B`, `0xF6`).
    pub p312_masked: Option<crate::skel::v4v::head_p312_c1b::HeadP312MaskedProof>,
    /// Live C1b part 4 (`HeadNorm`): masked 2-atom `head_norm` (plus M-X91 fold while `VfinalA`
    /// stays on `CLEAR_AT_C1B`). `None` at `0x04` and `0xF4`.
    pub p4_masked: Option<crate::skel::v4v::head_p4_c1b::HeadP4MaskedProof>,
}

/// Verify the sound head reduction. Returns the transcript-derived logits point
/// and the `x_final` claim the caller must continue to reduce (increment 2): or
/// `None` if anything fails.
///
/// `logits_value` is the claim about the PUBLIC output: the caller supplies the
/// value it expects at the returned point (obtained by evaluating the published
/// logits, or from a logits commitment). The FS point is a deterministic function
/// of the transcript, so the caller can recompute it independently via
/// [`seed_head_transcript`] + [`head_logits_point`].
#[allow(clippy::too_many_arguments)]
pub fn verify_resident_head_sound(
    pcs: &LigeroPcs,
    dims: HeadDims,
    commitments: &[&LigeroCommitment],
    w_unemb_c: &LigeroCommitment,
    rf: &[B],
    // **THE COMMITTED ROW-SCALE LINK** at `committed_rowscale::SLOT_FINAL`.
    // `Some` = `rf` is EMPTY and `final_rf` lives in the per-proof commitment.
    // A parameter here and not a field on a struct because the head, unlike the
    // two halves, is handed no public-parameter struct to hide it in.
    rowscale: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    x_final_frac: u32,
    // The unembedding's LEAF EXPONENT: the one term of the revealed row's
    // frac that is DECLARED rather than derived. See [`decoded_row`].
    w_unemb_frac: u32,
    ids: &[usize],
    out: &OutputClaim,
    logits_value: E,
    proof: &SoundHeadProof,
    t: &mut Transcript,
) -> Option<(Vec<E>, EvalClaim<E>)> {
    verify_resident_head_sound_inner(
        pcs, dims, commitments, w_unemb_c, rf, rowscale, x_final_frac, w_unemb_frac, ids, out,
        logits_value, proof, t, true,
    )
}

/// [`verify_resident_head_sound`] with the INDEX TIE switchable off.
///
/// `check_argmax = false` exists for exactly one reason: the mutation control of
/// `tests::a_forged_output_token_rejects_and_the_index_tie_is_the_only_thing_catching_it`.
/// A negative gate that does not also show the proof VERIFIES once the check is
/// removed has not established that the check is what caught the forgery: it
/// may have been caught by Fiat-Shamir, by an arity clause, or by luck. Every
/// public caller passes `true`.
#[allow(clippy::too_many_arguments)]
pub fn verify_resident_head_sound_inner(
    pcs: &LigeroPcs,
    dims: HeadDims,
    commitments: &[&LigeroCommitment],
    w_unemb_c: &LigeroCommitment,
    rf: &[B],
    rowscale: Option<crate::committed_rowscale::RowScaleRef<'_>>,

    x_final_frac: u32,
    // The unembedding's LEAF EXPONENT: the one term of the revealed row's frac
    // that is DECLARED rather than derived. See [`decoded_row`].
    w_unemb_frac: u32,
    // THE PROMPT and THE COMPLETION. `ids` are absorbed here and SPENT at the
    // bottom of the chain by `embed_scatter::verify_embed_gather`; `out` is
    // absorbed here and spent here, against `proof.logit_row`.
    ids: &[usize],
    out: &OutputClaim,
    logits_value: E,
    proof: &SoundHeadProof,
    t: &mut Transcript,
    check_argmax: bool,
) -> Option<(Vec<E>, EvalClaim<E>)> {
    let s = 1usize << dims.n_s_vars;
    let stmt = masked_port::statement_byte();
    let v4 = crate::skel::v4port::active();
    let hiding = w_unemb_c.hide;
    // LC3-BEGIN: the arm gate (`HEAD_ARGMAX_LC`, Lemma `ZL12-R1`), the first refusal of the head.
    // Exact `0xF6` private takes tag 3 only; tag 3 is refused at every other byte. The stash of an
    // earlier head never reaches this proof's `O_end`.
    crate::skel::v4v::head_argmax_lc::reset();
    let lc_arm = v4 && crate::skel::v4v::head_argmax_lc::argmax_lc_required(stmt, hiding);
    let has_tag3 = proof.logit_rows_c.as_ref().is_some_and(|p| p.is_argmax_lc());
    if has_tag3 != lc_arm {
        return crate::skel::v4port::named(crate::skel::v4v::head_argmax_lc::NAME_ARGMAX_LC_ARM_WIRE);
    }
    // LC3-END
    if v4 && hiding && crate::skel::v4v::head_p312_c1b::head_p312_pair_ok_at(stmt).is_err() {
        return crate::skel::v4port::named(crate::skel::v4v::head_p312_c1b::NAME_P312_PAIR);
    }
    let p312_live = v4 && hiding && crate::skel::v4v::head_p312_c1b::head_p312_masked_at(stmt);
    let p4_live = v4 && hiding && crate::skel::v4v::head_p4_c1b::head_p4_masked_at(stmt);
    if !p312_live && proof.p312_masked.is_some() {
        return crate::skel::v4port::named(crate::skel::v4v::head_p312_c1b::NAME_P312_UNEXPECTED);
    }
    if !p4_live && proof.p4_masked.is_some() {
        return crate::skel::v4port::named(crate::skel::v4v::head_p4_c1b::NAME_HN_UNEXPECTED);
    }
    // Z2-A1 (C1b, part 12): `rowscale_out` is a clear head value; at 0xF5 it passes only while
    // part 12 is on CLEAR_AT_C1B (inert at every other byte).
    if proof.rowscale_out.is_some() && v6zk_clear_refused(HeadClearForm::RowscaleOut, "head rowscale_out") {
        return None;
    }
    if proof.rowscale_out.is_some() && !masked_port::c1b_check(masked_port::ClearPart::RowscaleOutHead, "head rowscale_out") {
        return None;
    }
    // THE ARM SCREEN, both directions, before anything else: the shape of the
    // declared scalar must agree with the arm THIS VERIFIER derived from its own
    // flag, not with anything the file says. Same discipline as
    // `check_bf16_arm`: derive the arm, refuse a proof whose shape disagrees.
    let want_rowscale_out = rowscale.is_some() && !p312_live;
    if want_rowscale_out != proof.rowscale_out.is_some() {
        crate::skel::full::port_refused(None, "head body, return at line 734");
        return None;
    }
    if rowscale.is_none() && rf.len() != s {
        crate::skel::full::port_refused(None, "head body, return at line 737");
        return None;
    }

    if !out.in_range(s, 1usize << dims.n_vocab_vars) {
        crate::skel::full::port_refused(None, "head body, return at line 744");
        return None;
    }
    // Z7 (A3-8, RA14): at the exact 0xF6 the vocabulary is the registered real one.
    let digest = V6_TOKENIZER_DIGEST.with(|c| c.get());
    if let Err(name) =
        ra14_screen_at(masked_port::statement_byte(), dims.n_vocab_vars, ids, out, digest.as_ref())
    {
        v6zk_refused(name, "head RA14 vocab screen");
        return None;
    }
    // **THE EOS STOP RULE, IN THE BODY BOTH PATHS REACH.** A span that does not
    // fill the window is admissible only when its last claimed token is in the
    // PUBLIC EOS set. `SoundInferenceStatement::shape_ok` screens the same rule
    // on the auditor's side; this is the one the in-process prover's own verify
    // runs too, which is the pairing the private-prompt refusal already uses.
    if !out.span_ends_legally(s) {
        crate::skel::full::port_refused(None, "head body, return at line 752");
        return None;
    }
    // EMPTY is the PRIVATE-PROMPT arm: see [`absorb_token_ids`]. It is not a
    // hole: `SoundInferenceStatement::shape_ok` floors `n_s_vars` at 1, so a
    // PUBLIC statement always carries `2^n_s_vars >= 2` ids, and the caller
    // (`resident::model::sound::verify_model_sound_views`) derives the arm from
    // the statement's `Option` before it gets here.
    if !(ids.is_empty() || ids.len() == s) {
        crate::skel::full::port_refused(None, "head body, return at line 760");
        return None;
    }
    // **THE PRIVATE-PROMPT ARM'S TEACHER FORCING IS NOT HERE** (wire v30).
    // This body used to refuse `ids.is_empty() && prompt_len < s` by name,
    // because (T2) below needs `ids`. On that arm (T2) is now the SUFFIX TIE ,
    // `embed_scatter::verify_embed_suffix`, one layer down, every public row of
    // `x0` tied to the table row its public id names: and the head cannot see
    // the embedding proof. So the requirement moved to
    // `resident::model::sound::verify_model_sound_views`' arm screen, which is
    // the body both the in-process path and the auditor's boundary reach for a
    // WHOLE proof: a short prompt without the tie is refused there. The head on
    // its own verifies (T1) on this arm and nothing about the fed tokens ,
    // which is what it always did at `prompt_len == s`.
    // **TEACHER FORCING: THE FED-BACK TOKEN IS THE GENERATED ONE.** For every
    // claimed position but the last, the token this proof says was generated at
    // `p_i` must be the token the sequence actually CARRIES at `p_i + 1`. (T1)
    // alone says "the argmax at `p` was `t`", `R` times; (T2) is what makes the
    // `R` claims one RESPONSE. The last claimed position has no successor in the
    // span: it is the token generated BEYOND it: and is bound by (T1) alone.
    //
    // FREE on the public arm: the ids are already in the statement, already
    // absorbed, and already spent by `embed_scatter::verify_embed_gather`.
    if !ids.is_empty() {
        for i in 0..out.len().saturating_sub(1) {
            if ids[out.pos(i) + 1] != out.response[i] {
                crate::skel::full::port_refused(None, "head body, return at line 785");
                return None;
            }
        }
    }
    if ids.iter().any(|&i| i >= 1usize << dims.n_vocab_vars) {
        crate::skel::full::port_refused(None, "head body, return at line 790");
        return None;
    }

    if rowscale.is_none() && !crate::resident::attn::sound::row_scales_are_positive_dyadics(rf) {
        crate::skel::full::port_refused(None, "head body, return at line 817");
        return None;
    }
    // The row scales the argmax claims are STATED in, one per claimed position.
    // See `SoundHeadProof::rowscale_out`.
    let rf_out: Vec<B> = match (rowscale, &proof.rowscale_out) {
        (None, None) => (0..out.len()).map(|i| rf[out.pos(i)]).collect(),
        (Some(rs), Some(v)) => {
            if v.len() != out.len() {
                crate::skel::full::port_refused(None, "head body, return at line 825");
                return None;
            }
            for (i, &x) in v.iter().enumerate() {
                rs.push_at_row(out.pos(i), x);
            }
            v.clone()
        }
        (Some(_), None) if p312_live => Vec::new(),
        _ => return None,
    };
    // ---- THE COMMITTED LOGIT-ROW ARM (`ZKML_COMMITTED_LOGIT_ROW`) ---------
    //
    // **THE ARM IS DERIVED, NOT READ**, the same discipline the row-scale arm
    // ten lines up takes: this verifier decides which arm it speaks from its OWN
    // flag and refuses a proof whose shape disagrees, in BOTH directions and by
    // name. A verifier that took the arm from `proof.logit_rows_c.is_some()`
    // would let a prover pick the weaker protocol: and the weaker protocol here
    // is the one that publishes `R·vocab` exact equations in `W_unemb`.
    // LR-1 (spec v1.3.1 10.16): hiding WEIGHTS make the committed arm mandatory.
    let lr_on = w_unemb_c.hide || crate::committed_logit_row::committed_logit_row_on();
    let lrp = match (lr_on, &proof.logit_rows_c) {
        (false, None) => None,
        (true, None) if w_unemb_c.hide => {
            eprintln!("REFUSED LR-1: plaintext logit rows while the statement hides the weights");
            crate::skel::full::port_refused(None, "head body, return at line 848");
            return None;
        }
        (true, Some(p)) => {
            // …and ON the arm the PLAINTEXT MUST BE GONE. This is the line the
            // whole flag exists for: a proof carrying both the rows and the
            // commitment is refused here, not silently preferred.
            // LC3-BEGIN: tag 3 carries no `max`; its decode shape is `lc_view`.
            if has_tag3 && (!proof.logit_rows.is_empty() || p.lc_view().is_none()) {
                crate::skel::full::port_refused(None, "head body, tag-3 shape");
                return None;
            }
            // LC3-END
            if !has_tag3 && (!proof.logit_rows.is_empty() || p.max.len() != out.len()) {
                crate::skel::full::port_refused(None, "head body, return at line 855");
                return None;
            }
            Some(p)
        }
        _ => return None,
    };
    // HIDING IS DERIVED FROM THE STATEMENT, through the unembedding commitment
    // this auditor was already handed: a logits row's equations are about
    // `W_unemb`, so the column hides exactly when the weights do
    // (`HidingPolicy::weights`, which IS `w_unemb_c.hide`). Nothing off the wire,
    // nothing off the environment.
    let v4 = crate::skel::v4port::active();
    if lrp.is_some_and(|p| !crate::skel::v4port::root_ok("logit row", &p.root)) {
        return None;
    }
    if v4 && lrp.is_some() && out.len() != 1 {
        // LC3-BEGIN: tag 3 names its own `R = 1` refusal.
        if has_tag3 {
            return crate::skel::v4port::named(crate::skel::v4v::head_argmax_lc::NAME_ARGMAX_LC_R);
        }
        // LC3-END
        return crate::skel::v4port::named(crate::skel::v4v::NAME_R_NOT_1);
    }
    // E-18 (b)(4): the verifier's own zero root, with the statement's bit.
    let lr_c = lrp.map(|p| match v4 {
        true => crate::skel::v4port::stand_in(w_unemb_c.hide),
        false => LigeroCommitment::with_hiding(p.root, w_unemb_c.hide),
    });
    let lr_dims = crate::committed_logit_row::LogitRowDims::new(
        dims.n_vocab_vars,
        out.len(),
        pcs.queries,
        w_unemb_c.hide,
    );
    if v4 && lrp.is_some() {
        crate::skel::v4drv::pad_check(crate::skel::v4port::Joined::LogitRow, lr_dims.n_pad_vars)?;
    }
    seed_head_transcript(t, dims, commitments);
    // (1') THE TOKENS ENTER THE RECORD, at both ends, before any challenge.
    absorb_token_ids(t, ids);
    match (lrp, &lr_c) {
        (None, _) => {
            if proof.logit_rows.len() != out.len() << dims.n_vocab_vars {
                crate::skel::full::port_refused(None, "head body, return at line 879");
                return None;
            }
            absorb_output_claim(t, out, &rf_out, &proof.logit_rows);
        }
        // THE ROOT STANDS EXACTLY WHERE THE ROWS STOOD: same tag, same claim,
        // same row scales, then the declared maxima and 32 bytes.
        // E-18 (b)(2), form C: at version 4 the root leaves the absorb.
        // LC3-BEGIN: tag 3 absorbs NO `max` (the field list is the claim and the row scales only).
        (Some(p), Some(_)) if p.is_argmax_lc() => absorb_output_claim_fields(t, out, &rf_out, &[]),
        // LC3-END
        (Some(p), Some(_)) if crate::skel::v4port::active() => absorb_output_claim_fields(t, out, &rf_out, &p.max),
        (Some(p), Some(c)) => absorb_output_claim_root(t, out, &rf_out, &p.max, c),
        _ => return None,
    }
    // (1'') THE INDEX TIE, ONCE PER CLAIMED POSITION.
    //
    // On the plaintext arm it is refused here, in the clear, on the revealed
    // rows: their own honesty is what the rest of this function establishes.
    //
    // On the committed arm there is nothing here to compare: the SAME predicate
    // (first-max-wins, total, one index) is PROVEN by the range argument at the
    // bottom of this function, and what is checked here is the one thing the
    // clear text still carries: that each declared maximum is an integer inside
    // the mantissa budget, the same `decompose_exact_dyadic` screen `decoded_row`
    // runs on every entry. `check_argmax = false` switches BOTH arms off, which
    // is what makes the mutation control meaningful on either.
    let lr_claims: Vec<EvalClaim<E>> = match lrp {
        None => {
            if check_argmax
                && !response_argmax_is(
                    &proof.logit_rows,
                    &rf_out,
                    x_final_frac,
                    w_unemb_frac,
                    out,
                    dims.n_vocab_vars,
                )
            {
                crate::skel::full::port_refused(None, "head body, return at line 912");
                return None;
            }
            Vec::new()
        }
        // LC3-BEGIN: no `max` screen and no entry claims at tag 3.
        Some(p) if p.is_argmax_lc() => Vec::new(),
        // LC3-END
        Some(p) => {
            if check_argmax
                && p.max.iter().any(|&c| {
                    crate::wide::decompose_exact_dyadic::<B>(c, 0, MAX_LOGIT_BITS).is_none()
                })
            {
                crate::skel::full::port_refused(None, "head body, return at line 922");
                return None;
            }

            out.response
                .iter()
                .enumerate()
                .map(|(i, &tok)| EvalClaim {
                    point: lr_dims.point_entry(i, tok),
                    value: lift(p.max[i]),
                })
                .collect()
        }
    };
    let r_v = head_logits_r_v(t, dims);

    // (1''') …AND THE ROWS ARE WHAT THE WHOLE REDUCTION IS ABOUT: ALL OF THEM,
    // through ONE sum-check.
    //
    // `ρ` is squeezed after `r_v`, both after the rows are absorbed, so a prover
    // picks neither. The claimed sum is computed HERE from the revealed rows, and
    // the public weight polynomial `q` is built HERE from the claim: the only
    // thing the proof contributes is the sum-check transcript and
    // `logits_final`, and `logits_final` is pinned by the final product check
    // against a `q(r_s)` this verifier recomputes.
    //
    // A row that is not the model's therefore produces a claimed sum the tie
    // cannot discharge, exactly as a single wrong row used to fail the unembed
    // sum-check's first round.
    //
    // ON THE COMMITTED ARM the claimed sum is not computable from the wire, so
    // it is ONE EVALUATION of the committed column: the ρ-fold's weights are
    // geometric, and `geom_point` turns `Σ_i ρ^i·M̃_i(r_v)` into `C_ρ·M̃(r_v ‖ y_ρ)`.
    // `rho_at` is DECLARED and then PINNED by the batch and the one opening
    // below: the same standing as every other `*_final` on this proof: and the
    // tie's public weight polynomial absorbs the per-row `a_i` so that the
    // committed column can be the MANTISSAS (see `response_tie_weights_scaled`).
    let rho = challenge_goldilocks2(t);
    let (tie_sum, q, lr_claims) = match lrp {
        None => (
            response_tie_sum(&proof.logit_rows, &r_v, rho, dims.n_vocab_vars),
            response_tie_weights(out, rho, dims.n_s_vars),
            lr_claims,
        ),
        // LC3-BEGIN: `rho` is squeezed and kept; there is no rho claim at tag 3 (M is closed by
        // `XCLOSE_M` in the p312 unit, so the tie needs no committed-column evaluation).
        Some(p) if p.is_argmax_lc() => {
            if !p312_live {
                return None;
            }
            (E::zero(), Vec::new(), lr_claims)
        }
        // LC3-END
        Some(p) => {
            let (c_rho, y_rho) =
                crate::committed_logit_row::geom_point(rho, lr_dims.n_r_vars)?;
            let mut claims = lr_claims;
            let low: Vec<E> = r_v.iter().chain(&y_rho).copied().collect();
            claims.push(EvalClaim {
                point: lr_dims.point_mantissa(&low),
                value: p.rho_at,
            });
            if p312_live {
                (E::zero(), Vec::new(), claims)
            } else {
                let a = row_mantissa_factors(&rf_out, x_final_frac, w_unemb_frac)?;
                (
                    c_rho * p.rho_at,
                    response_tie_weights_scaled(out, rho, dims.n_s_vars, &a)?,
                    claims,
                )
            }
        }
    };
    let (logits_point, k_point, p312_a_n_kappa) = if p312_live {
        if !proof.tie.round_polys.is_empty() || !proof.logits_final.is_zero() || !logits_value.is_zero() {
            if v6zk_clear_refused(HeadClearForm::TieLogitsFinal, "head tie") {
                return None;
            }
            return crate::skel::v4port::named(crate::skel::v4v::head_p312_c1b::NAME_P312_UNEXPECTED);
        }
        if !proof.unembed.round_polys.is_empty() {
            return crate::skel::v4port::named(crate::skel::v4v::head_p312_c1b::NAME_P312_UNEXPECTED);
        }
        let Some(p312) = proof.p312_masked.as_ref() else {
            return crate::skel::v4port::named(crate::skel::v4v::head_p312_c1b::NAME_P312_MISSING);
        };
        let Some(mu_ds) = proof.mu_t else {
            return crate::skel::v4port::named(crate::skel::v4v::head_p312_c1b::NAME_P312_MISSING);
        };
        let Some(rs) = rowscale else {
            return crate::skel::v4port::named(crate::skel::v4v::head_p312_c1b::NAME_P312_SLOT);
        };
        let Some(lf) = logit_frac(x_final_frac, w_unemb_frac) else {
            return crate::skel::v4port::named("head_p312: logit_frac overflow");
        };
        let rs_frac = rs.fracs[crate::committed_rowscale::SLOT_FINAL];
        // S-6: replacing guard for `logits_value != proof.logits_final` is `LINK` at O_end.
        let verified = match crate::skel::v4v::head_p312_c1b::verify_p312_head(
            dims.n_s_vars,
            dims.n_model_vars,
            dims.n_vocab_vars,
            out.pos(0),
            lf,
            rs_frac,
            &r_v,
            mu_ds,
            proof.normed_final,
            p4_live,
            p312,
            t,
        ) {
            Ok(v) => v,
            Err(r) => {
                crate::skel::v4drv::refuse(r);
                return None;
            }
        };
        if !crate::skel::v4port::open(
            pcs,
            crate::skel::v4port::Site::Unembed,
            w_unemb_c,
            &[],
            E::zero(),
            &proof.w_open,
            dims.n_model_vars + dims.n_vocab_vars,
            t,
        ) {
            crate::skel::full::port_refused(None, "head body, return at line 1015");
            return None;
        }
        let lp: Vec<E> = r_v.iter().chain(&verified.r_s).copied().collect();
        (lp, verified.k_point, Some((verified.a_n, verified.kappa_n)))
    } else {
        // Z2-A1 (C1b, part 3): the clear head tie passes at 0xF5 only while on CLEAR_AT_C1B.
        if v6zk_clear_refused(HeadClearForm::TieLogitsFinal, "head tie") {
            return None;
        }
        if !masked_port::c1b_check(masked_port::ClearPart::HeadTie, "head tie") {
            return None;
        }
        let (r_s, tie_expected) = verify_ext(tie_sum, dims.n_s_vars, &proof.tie, t)?;
        if tie_expected != eval_ext_mle(&q, &r_s) * proof.logits_final {
            crate::skel::full::port_refused(None, "head body, return at line 987");
            return None;
        }
        let logits_point: Vec<E> = r_v.iter().chain(&r_s).copied().collect();
        let (r_v, _r_s) = logits_point.split_at(dims.n_vocab_vars);
        // The statement's copy is kept and COMPARED (rather than deleted, which would
        // touch every in-process call site) so a disagreement is a clean refusal.
        if logits_value != proof.logits_final {
            crate::skel::full::port_refused(None, "head body, return at line 994");
            return None;
        }

        // (2') Unembed sum-check: it must discharge exactly the logits claim.
        // Private weights (version 4): the masked DS (E-17), MSC instance 0.
        use crate::skel::v4v::msc_ds;
        let (k_point, w_open_point, w_value) = if msc_ds::active() {
            let lc = EvalClaim { point: logits_point.clone(), value: logits_value };
            let m = msc_ds::Masked { mu_t: proof.mu_t, rounds: &proof.unembed, c: proof.normed_final, w_final: proof.w_final };
            let (a, w) = msc_ds::verify_masked_ds(
                crate::skel::v4port::Site::Unembed, None, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars,
                msc_ds::WOrder::ColsFirst, &lc, t, &m,
            )?;
            (a.point[..dims.n_model_vars].to_vec(), w.point, w.value)
        } else {
            if proof.mu_t.is_some() {
                eprintln!("[V4] REFUSED {} (Unembed)", msc_ds::NAME_OPEN_STMT);
                return None;
            }
            let (k_point, expected) = verify_ext(logits_value, dims.n_model_vars, &proof.unembed, t)?;
            if expected != proof.normed_final * proof.w_final {
                crate::skel::full::port_refused(None, "head body, return at line 1000");
                return None;
            }
            let w_open_point: Vec<E> = r_v.iter().chain(&k_point).copied().collect();
            (k_point, w_open_point, proof.w_final)
        };

        // (3') The weight claim must open against the commitment.
        if !crate::skel::v4port::open(
            pcs,
            crate::skel::v4port::Site::Unembed,
            w_unemb_c,
            &w_open_point,
            w_value,
            &proof.w_open,
            dims.n_model_vars + dims.n_vocab_vars,
            t,
        ) {
            crate::skel::full::port_refused(None, "head body, return at line 1015");
            return None;
        }
        (logits_point, k_point, None)
    };
    let (_r_v, r_s) = logits_point.split_at(dims.n_vocab_vars);

    // (4') Norm sum-check: it must discharge exactly the normed claim, and its
    // public operand's final evaluation must be the one the PUBLIC `rf` implies.
    //
    // This verifier INLINES `reduce::verify_rowscale_reduce` rather than calling
    // it (it reads `proof.norm` / `proof.u_final` straight off `SoundHeadProof`),
    // so it must also mirror the primitive's Fiat–Shamir absorb of the row-scale
    // vector by hand: same bytes, same point in the stream, right before the
    // sum-check's first challenge. Omitting it diverges the transcript from
    // `reduce::rowscale_reduce`, which the prover DOES call. See
    // `reduce::absorb_row_scales`.
    match rowscale {
        None => reduce::absorb_row_scales(t, rf),
        Some(rs) => crate::committed_rowscale::absorb_row_scale_link(t, s, rs.c),
    }
    let x_claim = if p4_live {
        if !proof.norm.round_polys.is_empty() || !proof.u_final.is_zero() || !proof.x_final_final.is_zero() {
            if v6zk_clear_refused(HeadClearForm::NormFinals, "head norm") {
                return None;
            }
            return crate::skel::v4port::named(crate::skel::v4v::head_p4_c1b::NAME_HN_UNEXPECTED);
        }
        let Some(p4) = proof.p4_masked.as_ref() else {
            return crate::skel::v4port::named(crate::skel::v4v::head_p4_c1b::NAME_HN_MISSING);
        };
        let Some(rs) = rowscale else {
            return crate::skel::v4port::named(crate::skel::v4v::head_p4_c1b::NAME_HN_SLOT);
        };
        let Some((a_n, kappa_n)) = p312_a_n_kappa else {
            return crate::skel::v4port::named(crate::skel::v4v::head_p4_c1b::NAME_HN2);
        };
        let rs_frac = rs.fracs[rs.slot];
        match crate::skel::v4v::head_p4_c1b::verify_p4_head(
            stmt,
            dims.n_s_vars,
            dims.n_vocab_vars,
            rs.slot,
            rs_frac,
            r_s,
            &k_point,
            a_n,
            kappa_n,
            p4,
            t,
        ) {
            Ok((_r_s2, xc)) => {

                if is_v6zk(stmt) {
                    let Some(cert_digest) = crate::skel::v4v::head_p4_c1b::live_n3_cert_digest() else {
                        let why = crate::skel::v4v::head_p4_c1b::NAME_HN6;
                        crate::skel::full_n3::record_refusal(why);
                        return None;
                    };
                    if !crate::skel::v4drv::installed() {
                        let why = crate::skel::v4v::head_p4_c1b::NAME_HN6;
                        crate::skel::full_n3::record_refusal(why);
                        return None;
                    }
                    let Some(bind_root) = crate::skel::v4drv::with(|v| Ok(v.boundary_record().root)) else {
                        let why = crate::skel::v4v::head_p4_c1b::NAME_HN6;
                        crate::skel::full_n3::record_refusal(why);
                        return None;
                    };
                    if bind_root == [0u8; 32]
                        || crate::fasr_next::head_masked::hn6_note_live_head_bind(
                            stmt,
                            &bind_root,
                            &cert_digest,
                        )
                        .is_err()
                    {
                        let why = crate::skel::v4v::head_p4_c1b::NAME_HN6;
                        crate::skel::full_n3::record_refusal(why);
                        return None;
                    }
                }
                xc
            }
            Err(r) => {
                crate::skel::v4drv::refuse(r);
                return None;
            }
        }
    } else {
        // Z2-A1 (C1b, part 4): the clear head norm passes at 0xF5 only while on CLEAR_AT_C1B.
        if v6zk_clear_refused(HeadClearForm::NormFinals, "head norm") {
            return None;
        }
        if !masked_port::c1b_check(masked_port::ClearPart::HeadNorm, "head norm") {
            return None;
        }
        let (r_s2, expected_n) = verify_ext(proof.normed_final, dims.n_s_vars, &proof.norm, t)?;
        if expected_n != proof.u_final * proof.x_final_final {
            crate::skel::full::port_refused(None, "head body, return at line 1034");
            return None;
        }
        match rowscale {
            None => {
                let eq_s = eq_weights_ext(r_s);
                let u: Vec<E> = eq_s.iter().zip(rf).map(|(&e, &r)| e * lift(r)).collect();
                if proof.u_final != eval_ext_mle(&u, &r_s2) {
                    crate::skel::full::port_refused(None, "head body, return at line 1041");
                    return None;
                }
            }
            // The committed twin of those three lines, and the SAME body the two
            // halves reach through `reduce::verify_rowscale_reduce_arm`: the head
            // inlines the primitive (see the note above), so it inlines both arms.
            Some(rs) => rs.push_u_final(r_s, &r_s2, proof.u_final)?,
        }

        let x_point: Vec<E> = k_point.iter().chain(&r_s2).copied().collect();
        EvalClaim { point: x_point, value: proof.x_final_final }
    };
    if is_v6zk(stmt) && proof.rowscale_cert.is_some() {
        return crate::skel::v4port::named(crate::skel::v4v::head_p4_c1b::NAME_HN_CERT_V6);
    }

    let head_sv = crate::skel::stmt_version();
    if let Err(name) = head_rowscale_cert_v6_at(
        head_sv,
        proof.rowscale_cert.is_some(),
        proof.x_final_batch.is_some(),
    ) {
        v6zk_refused(name, "head rowscale_cert");
        return None;
    }
    let clear_cert_on = !is_v6zk(head_sv) && crate::rowscale_certify::rowscale_cert_version() >= 1;
    let out_claim = match (&proof.rowscale_cert, &proof.x_final_batch, clear_cert_on) {
        (Some(cert), Some(batch), true) => {
            let rms = crate::rowscale_certify::site_params(dims.n_model_vars, x_final_frac, rf)?;
            let cert_claim =
                crate::rowscale_certify::verify_rowscale_certificate(&rms, rf, dims.n_s_vars, t, cert)?;
            let fused = crate::resident::reduce::verify_batch_claims(
                dims.n_s_vars + dims.n_model_vars,
                &[x_claim, cert_claim],
                t,
                batch,
            )?;
            (logits_point, fused)
        }
        (None, None, false) => (logits_point, x_claim),
        _ => return None,
    };
    // **THE ARGMAX, PROVEN: LAST, AND ONCE.** (`ZKML_COMMITTED_LOGIT_ROW`.)
    //
    // The `R` boolean maximum claims and the ρ-fold claim were raised as this
    // function walked; here the differences are reconstructed at a squeezed
    // point, every limb of every difference is looked up in the public range
    // table, and the whole claim list is reduced by ONE batch to ONE opening.
    //
    // LAST because its `ξ` and its `α` must be squeezed downstream of every root
    // this head absorbs: nothing the verifier is handed is used before it is
    // bound: and ONCE because `K_MAX_OPENINGS` is not a budget to spend on a
    // per-position argument.
    if let (Some(p), Some(c)) = (lrp, &lr_c) {
        crate::profile::timed("verify.logit_row", || {
            // LC3-BEGIN: the tag-3 logit-row end.
            if p.is_argmax_lc() {
                let view = p.lc_view()?;
                return crate::committed_logit_row::verify_committed_logit_rows_lc(
                    pcs, c, lr_dims, &out.response, view, lr_claims, t,
                );
            }
            // LC3-END
            crate::committed_logit_row::verify_committed_logit_rows(
                pcs, c, lr_dims, &out.response, p, lr_claims, t,
            )
        })?;
    }
    Some(out_claim)
}
