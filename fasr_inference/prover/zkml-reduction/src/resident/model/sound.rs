use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::resident::attn::sound::{AttnCommitments, AttnHalfDims};
use crate::resident::layer_sound::{self as layer, LayerDims, LayerProof};
use crate::resident::head::sound::{
    verify_resident_head_sound, HeadDims, OutputClaim, SoundHeadProof,
};
use crate::rope::RopeConfig;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

#[derive(Clone, Copy)]
pub struct TokenBinding<'a> {
    /// Commitment to the embedding table, `dm × Vocab` row-major: the SAME
    /// layout as `W_unemb`, so the gather's `A·Bᵀ` reduction needs no transpose.
    pub w_embed_c: &'a LigeroCommitment,
    /// The unembedding's LEAF EXPONENT. Here rather than beside `w_unemb_root`
    /// because it is what makes the OUTPUT half of the token binding decodable:
    /// `resident::head::sound::decoded_row` needs the revealed row's frac, and this
    /// is its one declared term. An (I) trust boundary of exactly the `LeafFracs`
    /// kind: the auditor reads it off its own copy of the weights.
    pub w_unemb_frac: u32,
    /// **THE PROMPT, OR THE STATEMENT'S SILENCE ABOUT IT**: `Some`, one id per
    /// sequence position, `2^n_s_vars` of them; `None`, the private-prompt arm of
    /// `wire::VERSION` 19.
    ///
    /// It is the `Option` from `SoundInferenceStatement::token_ids` and nothing
    /// else: no environment variable reaches this decision on the auditor's
    /// side. It picks the embedding argument (gather vs membership) and it is
    /// what `resident::head::sound::absorb_token_ids` sees as an empty slice.
    pub ids: Option<&'a [usize]>,
    /// **THE WHOLE RESPONSE**, borrowed: `R` claimed positions and their tokens.
    pub out: &'a OutputClaim,
}

#[derive(Clone, Copy)]
pub struct AttnConstantsRef<'a> {
    pub c_scale: B,
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
    pub tables: &'a crate::wide_exp::WideExpTables<B>,
}

/// The whole-model proof: the head reduction, one proof per layer (in reduction
/// order, i.e. last layer first), and the opening of the committed embedding the
/// chain lands on.
pub struct ModelSoundProof {
    pub head: SoundHeadProof,
    pub layers: Vec<LayerProof>,

    pub final_rf: Vec<B>,
    pub attn_r: Vec<Vec<B>>,
    pub mlp_rf: Vec<Vec<B>>,
    /// **THE COMMITTED ROW SCALES.** `Some` exactly on the committed arm; the
    /// arm screen below refuses both mismatches by name.
    ///
    /// The ROOT only. The `hide` bit is not on the wire and must not be: the
    /// auditor DERIVES it from `SoundInferenceStatement::hiding` by taking it
    /// off the `x0` commitment it already built (the row scales are a function
    /// of the PROMPT, so they hide iff `x0` does: `HidingPolicy::X0`). A bit
    /// read off the proof would be the "handed rather than derived" defect this
    /// tree has found ten-plus times.
    pub rowscale_root: Option<zkml_verifier::Root>,
    /// The leaf exponent of each committed slot, in
    /// `committed_rowscale` SLOT order (`2L+1` entries, empty off the arm).
    ///
    /// `scale::leaf_frac` is an O(2ⁿ) read of the plaintext vector and does not
    /// survive commitment, so this is the one value the arm must DECLARE. It is
    /// absorbed with the rest of the exponent ledger before the first challenge
    /// and consumed by `validate_exponent_rows`' `attn.n1` / `mlp.normed`
    /// EQUALITY rows exactly as `leaf_frac(vector)` was.
    pub rowscale_fracs: Vec<u32>,
    /// **THE RANGE ARGUMENT OVER THE COMMITTED COLUMN** (wire v21). `Some`
    /// exactly on the committed arm.
    ///
    /// The fraction-tree lookup that says every committed mantissa is an ODD
    /// integer in `[1, 2^ROW_SCALE_MAG_BITS)`: the structural screen
    /// `resident::attn::sound::row_scales_are_positive_dyadics` runs on the
    /// plaintext arm, which a committed column has no vector for. Without it a
    /// prover could commit a ZERO row scale and delete a token row's
    /// normalization; wire versions 18-20 did exactly that and it is the
    /// `Break::Soundness` at v21. See
    /// [`crate::committed_rowscale::verify_rowscale_range`].
    pub rowscale_range: Option<crate::committed_rowscale::RowscaleRange>,
    /// The `2L+3` per-site claims on the concatenation: `2L+1` sites, the head's
    /// boolean row, and the range tree's witness tie: reduced to ONE point.
    pub rowscale_batch: Option<crate::resident::reduce::BatchClaimsProof>,
    /// …and the one opening that discharges it. `k = 1`, so the hiding pad is
    /// nowhere near [`crate::hash_pcs::K_MAX_OPENINGS`].
    pub rowscale_open: Option<LigeroProofExt>,
    pub x0_open: LigeroProofExt,
    pub x0_claim: EvalClaim<E>,

    pub embed_gather: crate::embed_scatter::EmbedGatherProof,
    /// Step C (`0xF7` only): direct Oracle-6 `x0(gather)` Mode T v2 certificate (`None` and
    /// strictly 0 wire bytes at `0xF6` and all earlier statement bytes).
    pub n3_x0: Option<crate::fasr_next::n3_slot0::mode_t_v2::N3X0Cert>,
}

impl ModelSoundProof {
    /// Total O(2ⁿ) reveal bytes across the whole model.
    pub fn reveal_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.reveal_bytes()).sum()
    }
}

/// [`exponent_ledger`] over the LIFTED declaration instead of the capture.
///
/// Byte-identical to `exponent_ledger` by construction (`declared_layer_fracs` is
/// the only lift, and every entry below reads the corresponding field), and it is
/// what the auditor-side boundary uses: a `LayerCapture` owns device handles, so
/// a verifier that cannot be handed one still has to be able to build the ledger.
pub fn exponent_ledger_declared(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
) -> crate::scale::ExponentLedger {
    exponent_ledger_declared_at(x0_frac, declared, false)
}

/// [`exponent_ledger_declared`] at a statement version: at 3 the rows
/// `mlp.gate`, `mlp.h_op`, `mlp.out` follow `mlp.h` (spec v1.3.2 10.19 (b)).
pub fn exponent_ledger_declared_at(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    stmt_v3: bool,
) -> crate::scale::ExponentLedger {
    exponent_ledger_declared_v4(x0_frac, declared, stmt_v3, false)
}

/// `F_lo` of form B1: the least block frac, from the declared `h_s = 9 + F -
/// F_lo` (`mlp.h_op_s`, spec 11.3 (e1)) and `F = h_op`.
pub fn b1_f_lo(cap: &DeclaredLayerFracs) -> u32 {
    cap.h_op.saturating_sub(cap.h_s.saturating_sub(crate::committed_cast_lean::K_MIN.unsigned_abs()))
}

/// `h_s` read back from the absorbed `mlp.h_lo` ledger row: `9 + F - F_lo`
/// (`None` on overflow). Differs from `cap.h_s` where `b1_f_lo` saturates.
pub fn h_s_of_ledger(cap: &DeclaredLayerFracs) -> Option<u32> {
    cap.h_op.checked_sub(b1_f_lo(cap))?.checked_add(crate::committed_cast_lean::K_MIN.unsigned_abs())
}

/// [`exponent_ledger_declared_at`] with the version 4 row (spec 11.3 (e1)):
/// `mlp.h_lo` (`F_lo`) right after `mlp.h_op` (`F`). `v4` implies `stmt_v3`.
pub fn exponent_ledger_declared_v4(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    stmt_v3: bool,
    v4: bool,
) -> crate::scale::ExponentLedger {
    assert!(stmt_v3 || !v4, "the version 4 ledger carries the version 3 rows");
    let mut led = crate::scale::ExponentLedger::new();
    led.push("x0", x0_frac);
    for cap in declared {
        led.push("layer.x", cap.x);
        led.push("attn.n1", cap.n1);
        led.push("attn.v_pre", cap.v_pre);
        led.push("attn.rope_out", cap.rope_out);
        led.push("attn.attn", cap.attn);
        // THE REQUANT DOMAIN. Absent row = the `U` domain, so nothing about a
        // `U`-domain transcript moves; present row = the head domain, and its
        // VALUE is the quotient's exponent, which `validate_exponent_rows`
        // recomputes. See [`DeclaredLayerFracs::avn`].
        if let Some(avn) = cap.avn {
            led.push("attn.avn", avn);
        }
        for num in &cap.num {
            led.push("attn.head.num", *num);
        }
        led.push("mlp.xc", cap.xc);

        if let Some((frac, op_frac)) = cap.normed_edge {
            led.push("mlp.normed", frac);
            led.push("mlp.normed_op", op_frac);
        }
        led.push("mlp.h", cap.h);
        if stmt_v3 {
            led.push("mlp.gate", cap.gate);
            led.push("mlp.h_op", cap.h_op);
            if v4 {
                led.push("mlp.h_lo", b1_f_lo(cap));
            }
            led.push("mlp.out", cap.out);
        }
        led.push("layer.x3", cap.x3);
    }
    led
}

/// Semantic wire-tag gate for `ModelSoundProof::rowscale_range` at statement byte `stmt`:
/// - `0xF7` (`is_v7zk`): requires tag `3` (`Masked2Limb`); refuses tag `2` (`Masked`) and tag `1` (`Clear`).
/// - `0xF6` (`is_v6_exact`) and `0xF5` (Parts 9 & 11 off `CLEAR_AT_C1B`): requires tag `2` (`Masked`);
///   refuses tag `3` (`Masked2Limb`) and tag `1` (`Clear`).
/// - `0x04`, `0xF4`, `0xF5` clear: requires tag `1` (`Clear`); refuses tag `2` and tag `3`.
pub fn check_rowscale_range_arm(
    stmt: u8,
    range: &crate::committed_rowscale::RowscaleRange,
) -> Result<(), &'static str> {
    use crate::committed_rowscale::RowscaleRange;
    use crate::skel::v4v::rtie_c1b;
    rtie_c1b::check_rtie_pair(stmt)?;
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        if !matches!(range, RowscaleRange::Masked2Limb { .. }) {
            return Err(rtie_c1b::NAME_RTIE_ARM_WIRE);
        }
    } else if rtie_c1b::rtie_masked_at(stmt) {
        if !matches!(range, RowscaleRange::Masked(_)) {
            return Err(rtie_c1b::NAME_RTIE_ARM_WIRE);
        }
    } else if !matches!(range, RowscaleRange::Clear(_)) {
        return Err(rtie_c1b::NAME_RTIE_ARM_WIRE);
    }
    Ok(())
}

/// Claims the row-scale batch must hold (the ARITY screen, E-33 r4 A2): one per site (`2 L + 1`),
/// one per claimed position (`n_out`), one range-tie claim. At the linked arm (0xF5, 0xF6, 0xF7)
/// the `2 L` layer sites raise none (their `u` finals close at `O_end`, where `bind_oend` builds
/// `L_u(v)` itself), so the count is `0` when all head/range parts are masked; at version 4,
/// policy 0x00 and 0xF4 it stays `2 L + n_out + 2`.
pub fn rowscale_batch_claims(n_layers: usize, n_out: usize, stmt: u8) -> usize {
    let linked = crate::resident::reduce::masked_port::rsl_c1b::linked_byte(stmt);
    let rtie_masked = crate::skel::v4v::rtie_c1b::rtie_masked_at(stmt);
    let p312_masked = crate::skel::v4v::head_p312_c1b::head_p312_masked_at(stmt);
    let p4_masked = crate::skel::v4v::head_p4_c1b::head_p4_masked_at(stmt);
    let sites = crate::committed_rowscale::n_slots(n_layers)
        - if linked { 2 * n_layers } else { 0 }
        - if p4_masked { 1 } else { 0 };
    sites + if p312_masked { 0 } else { n_out } + if rtie_masked { 0 } else { 1 }
}

/// The port's tag for `global/ledger_leaf` (spec v1.3.2 10.19 (a)).
pub const LEAF_LEDGER_TAG: &[u8] = b"zkml/leaf-frac-ledger/v1";

/// p - (2^62 - 1): a wide sum below this cannot wrap and alias a cast VAL.
pub const WIDE_SUM_LIMIT: u128 = (crate::cast_exact_ref::P as u128) - ((1u128 << 62) - 1);

/// Worst wide sum of `terms` (bound, lift) is `sum bound << lift`; true when
/// it stays below [`WIDE_SUM_LIMIT`]. Saturating: an overflow refuses.
pub fn wide_sum_ok(terms: &[(u128, u32)]) -> bool {
    let mut s: u128 = 0;
    for &(b, d) in terms {
        let t = match b.checked_shl(d).filter(|t| t >> d == b) {
            Some(t) => t,
            None => return false,
        };
        s = match s.checked_add(t) {
            Some(v) => v,
            None => return false,
        };
    }
    s < WIDE_SUM_LIMIT
}

/// PROPOSED (not set): registered cap on the V row norm for the av GEMM, in
/// units of 2^-v_frac (flat worst case 448). `None` = no cap registered, the
/// refusal is off. Value only from EVIDENCE O1 honest maxima.
pub const AV_V_NORM_PROPOSED: Option<u64> = None;
/// Softmax row-sum bound D of the form H requant (`dmb` 32, pinned).
pub const AV_D_MAX: u128 = 1u128 << 32;

/// av GEMM worst sum `D * vnorm * 2^avn` is below [`WIDE_SUM_LIMIT`].
pub fn av_sum_ok(avn: u32, vnorm: u64) -> bool {
    wide_sum_ok(&[(AV_D_MAX * vnorm as u128, avn)])
}

/// PROPOSED (not set): per-operand magnitude bits (value < 2^bits at its own
/// frac) for the X3 residual add `x2 + mlp.out`. `None` = refusal off.
pub const X3_OPERAND_BITS_PROPOSED: Option<u32> = None;

/// X3 worst sum with operands `< 2^bits` lifted by `d_a`, `d_b` stays below
/// [`WIDE_SUM_LIMIT`].
pub fn x3_sum_ok(bits: u32, d_a: u32, d_b: u32) -> bool {
    let b = (1u128 << bits.min(63)) - 1;
    wide_sum_ok(&[(b, d_a), (b, d_b)])
}

/// The weight leaf fracs, statement version 3 only (spec v1.3.2 10.19 (a)):
/// per layer `leaf.wq` (per q-head), `leaf.wo`, `leaf.wk` (per kv-group),
/// `leaf.wv`, `leaf.gate`, `leaf.up`, `leaf.down`.
pub fn leaf_frac_ledger(leaves: &[LayerLeafFracs]) -> crate::scale::ExponentLedger {
    let mut led = crate::scale::ExponentLedger::new();
    for lf in leaves {
        for (site, v) in [("leaf.wq", &lf.wq), ("leaf.wo", &lf.wo), ("leaf.wk", &lf.wk), ("leaf.wv", &lf.wv)] {
            for &f in v {
                led.push(site, f);
            }
        }
        led.push("leaf.gate", lf.gate);
        led.push("leaf.up", lf.up);
        led.push("leaf.down", lf.down);
    }
    led
}

/// P1 after the version-2 ledgers: at statement version 3 the leaf ledger.
pub fn absorb_p1_v3_tail(leaves: &[LayerLeafFracs], stmt_v3: bool, t: &mut Transcript) {
    if stmt_v3 {
        leaf_frac_ledger(leaves).absorb_tagged(LEAF_LEDGER_TAG, t);
    }
}

pub fn silu_leaf_ledger(leaves: &[LayerLeafFracs]) -> crate::scale::ExponentLedger {
    let mut led = crate::scale::ExponentLedger::new();
    for lf in leaves {
        led.push("mlp.silu_leaf", lf.silu);
    }
    led
}

use crate::committed_cast_lean::bf16_alphabet_frac;
use crate::scale::Frac;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerLeafFracs {
    /// Per q-head `frac(Wq_h)` / `frac(Wo_h)`, read off the FP8 FORMAT.
    pub wq: Vec<u32>,
    pub wo: Vec<u32>,
    /// Per kv-group `frac(Wk_g)` / `frac(Wv_g)`.
    pub wk: Vec<u32>,
    pub wv: Vec<u32>,

    pub gate: u32,
    pub up: u32,
    pub down: u32,
    /// The public SiLU table's exponent (`scale::leaf_frac`).
    pub silu: u32,
}

#[derive(Clone, Copy)]
pub struct HeadWideExp<'a> {
    /// The DECLARED config. Its CONTENT is already recomputed from it by
    /// `WideExpTables::matches_spec`; this row is about the config itself.
    pub cfg: crate::wide_exp::WideExpConfig,
    /// The CERTIFIED head row scale: `resident::head::backward_sound::certified_rf`
    /// of the head's own d-RMSNorm proof, never a declaration.
    pub rf: &'a [B],
    /// The TIED master's fp8 reveal TARGETS, i.e. `W_unemb`'s own values. The
    /// step already carries this reveal (`TrainStepProof::head_tie`); nothing new
    /// is revealed for this row.
    pub unemb_fp8: &'a [crate::fp8::Fp8],
}

/// `digit_bits` of the LM head's wide-exp: a CONSTANT of
/// `resident::model::train_sound::lm_head_wide_exp`, not a choice.
pub const HEAD_WIDE_EXP_DIGIT_BITS: u32 = 8;
/// `out_frac_bits` of the same. Also a constant of the construction.
pub const HEAD_WIDE_EXP_OUT_FRAC_BITS: u32 = 30;
/// The construction's `num_digits` floor (`span_bits.div_ceil(8).max(4)`).
pub const HEAD_WIDE_EXP_MIN_DIGITS: u32 = 4;
/// …and its ceiling: `lm_head_wide_exp` asserts `span_bits < 62`, so
/// `span_bits.div_ceil(8) <= 8`.
pub const HEAD_WIDE_EXP_MAX_DIGITS: u32 = 8;

/// Which exponent (or public parameter) the verifier refused, and why. Returned
/// rather than logged so a gate can assert on the SITE, not just on `false` ,
/// a rejection for the wrong reason is not a passing gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExponentFault {
    /// Arity of a caller-supplied leaf list does not match the dims.
    Arity { layer: usize, what: &'static str },
    /// A declared exponent differs from the one the verifier recomputed.
    Mismatch { layer: usize, site: &'static str, declared: u32, recomputed: u32 },
    /// `layer.x3` exceeds the verifier's analytic bound.
    OverAnalytic { layer: usize, declared: u32, analytic: u32 },
    /// `layer.x3` is not the MAXIMAL tightening of its buffer (see the section
    /// header: this IS the `declared == tighten(..)` check).
    NotTightened { layer: usize, declared: u32, common_trailing_zeros: u32 },
    /// A RoPE table does not match the one `RopeConfig` specifies.
    RopeTable { layer: usize, which: &'static str },
    /// The LM head's [`crate::wide_exp::WideExpConfig`] is not the one its own
    /// exponent chain admits: finding #8's row. `which` names the field.
    HeadWideExp { which: &'static str, declared: u32, derived: u32 },
    /// **The proof's ARM at a bf16 cast site is not the one this verifier
    /// DERIVES.** `derived` is what
    /// [`crate::resident::reduce::committed_cast_discharge`] says for this
    /// reader's own flags, at this site's `n_vars` and target frac; the proof's
    /// shape says the other thing. See [`check_bf16_arm`].
    ArmMismatch { layer: usize, site: &'static str, derived: bool },
    /// **This verifier's PATH does not admit the committed arms at all** ,
    /// [`ExponentRows::committed_arms`]. Today that is the TRAINING spine, whose
    /// `mlp.rms_in` row substitutes an ALPHABET frac for the REALIZED one it
    /// cannot read off a commitment. See [`check_bf16_arm`].
    ArmNotAdmitted { layer: usize, site: &'static str },
}

pub fn revealed_frac<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Frac {
    if p.committed.is_some() {
        return committed_alphabet_frac();
    }
    let out: Vec<T> = p.cast.revealed.iter().map(|(_, _, t)| *t).collect();
    crate::scale::quantized_frac(&out)
}

pub fn committed_alphabet_frac() -> Frac {
    Frac(-crate::committed_cast_lean::K_MIN as u32)
}

/// [`revealed_frac`]'s REDUCED twin: the frac of the buffer the cast actually
/// PRODUCED, rather than of the alphabet it produced it on
/// ([`crate::scale::realized_frac`] vs [`crate::scale::quantized_frac`]).
///
/// Use this: and only this: where the derived quantity is the frac at which a
/// DOWNSTREAM CONSUMER decodes the cast's output buffer, as opposed to the frac
/// the dataflow's exponent algebra carries forward. The exponent chain wants the
/// alphabet (the format is what the next multiply's analytic bound is stated
/// over); an RMSNorm's `in_frac` wants the realization, because `2·in_frac +
/// n_col` is the scale its integer mean-square is DECODED at, and declaring a
/// frac larger than the buffer's own only buys magnitude bits it cannot spend ,
/// in the direction of the field wraparound `RmsNormParams::check_bound_to`
/// exists to refuse.
///
/// Still a pure recomputation off the reveal, and the reveal is TOTAL
/// (`cast::verify*` pins `revealed.len() == 1 << n_vars` before absorbing), so
/// this stays an EQUALITY row: the prover has nothing left to choose.
pub fn revealed_realized_frac<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Frac {
    let out: Vec<T> = p.cast.revealed.iter().map(|(_, _, t)| *t).collect();
    crate::scale::realized_frac(&out)
}

pub fn revealed_blocked_operand_frac<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
    block: usize,
    tensor_frac: u32,
) -> Frac {
    let mags: Vec<u64> = p.cast.revealed.iter().map(|(_, m, _)| *m).collect();
    let fracs = crate::scale::block_operand_fracs::<T>(&mags, block);
    let q: Vec<T> = p.cast.revealed.iter().map(|(_, _, t)| *t).collect();
    Frac(crate::cast::blocked_operand_frac::<T>(&q, &fracs, block, tensor_frac))
}

/// `min_i trailing_zeros(m_i)` over the NONZERO revealed mantissas: the
/// integer-domain quantity `scale::tighten` minimises. `None` when every
/// revealed mantissa is zero (an all-zero buffer, which `tighten` maps to frac 0).
pub(crate) fn revealed_common_trailing_zeros<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Option<u32> {
    p.cast.revealed.iter().filter(|(_, m, _)| *m != 0).map(|(_, m, _)| m.trailing_zeros()).min()
}

pub fn check_tightened<T: crate::dyadic::Dyadic>(
    layer: usize,
    site: &'static str,
    declared: u32,
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Result<(), ExponentFault> {
    check_tightened_tz(layer, site, declared, revealed_common_trailing_zeros(p))
}

/// [`check_tightened`] over the trailing-zero count ALREADY REDUCED: the form
/// [`validate_exponent_rows`] uses, because a [`LayerExpProbe`] carries the count
/// and not the reveal it came from. One body; [`check_tightened`] is the wrapper
/// that does the reduction first.
pub fn check_tightened_tz(
    layer: usize,
    site: &'static str,
    declared: u32,
    tz: Option<u32>,
) -> Result<(), ExponentFault> {
    match tz {
        Some(tz) => {
            if tz != 0 && declared != 0 {
                return Err(ExponentFault::NotTightened {
                    layer,
                    declared,
                    common_trailing_zeros: tz,
                });
            }
        }
        // An all-zero buffer: `tighten`/`guard_budget` both return frac 0.
        None => {
            if declared != 0 {
                return Err(ExponentFault::Mismatch { layer, site, declared, recomputed: 0 });
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrainExponentFault {
    /// An exponent site. Same shape, same sites, same direction rule for both
    /// families: that is the point of the shared body.
    Exp(ExponentFault),
    /// A public CONSTANT the prover does not get to choose: the causal mask,
    /// `c_scale`, the wide-exp digit tables, a RoPE table. Recomputed from the
    /// public dims / [`RopeConfig`] and compared.
    PublicParam { layer: usize, which: &'static str },
    /// The row scale is not a usable dyadic leaf, so no exponent can be derived
    /// from it.
    RowScale { layer: usize, which: &'static str },
    /// An `RmsNormParams` field that did not survive its EQUALITY derivation.
    ///
    /// T10: `RmsNormParams` used to be absorbed nowhere and validated nowhere,
    /// which is what made T1's field-wraparound decode reachable: a free
    /// `in_frac` is a free `ms_frac` is a `sum_sq` read at a scale where its
    /// integer form aliases. `in_frac` is derived from the frac of the very
    /// buffer the site normalizes, which the validator already tracks.
    RmsParam { layer: usize, which: &'static str, fault: crate::stark::norm::RmsParamFault },
}

impl From<ExponentFault> for TrainExponentFault {
    fn from(e: ExponentFault) -> Self {
        TrainExponentFault::Exp(e)
    }
}

/// One layer's DECLARED exponents, lifted out of the prover's [`LayerCapture`].
///
/// The ONE declaration shape both families' validators consume. It exists so the
/// gates can forge ONE declaration without cloning a capture (which owns
/// device-resident buffers); every field is exactly the value
/// [`exponent_ledger`] binds or the shared validator recomputes, and
/// [`declared_layer_fracs`] is the only way a production path builds it, so a
/// gate that forges a field is forging the real thing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredLayerFracs {
    pub x: u32,
    pub n1: u32,
    pub v_pre: u32,
    pub rope_out: u32,
    pub attn: u32,

    pub avn: Option<u32>,
    pub num: Vec<u32>,
    pub xc: u32,

    pub normed_edge: Option<(u32, u32)>,
    /// The SiLU lookup's STATEMENT exponent, `mul(frac(operand), frac(Wgate))`.
    pub gate: u32,

    pub h: u32,

    pub h_op: u32,

    pub h_s: u32,
    /// …and the block width it was descaled at.
    pub h_op_block: usize,
    pub out: u32,
    pub x3: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExponentRows {
    /// Recompute the causal mask, `c_scale` and the wide-exp digit tables.
    ///
    /// TRAINING only. The inference forward routes all three through
    /// `verify_attn_half_sound_general` →
    /// `resident::attn::sound::public_params_match_specs`; the training BACKWARD
    /// reads them straight out of the prover's capture, so nothing else
    /// recomputes them there. The RoPE tables are checked on BOTH paths and are
    /// not behind this flag.
    pub attn_public_constants: bool,

    pub rms_geometry: bool,

    pub committed_arms: bool,
}

impl ExponentRows {
    /// INFERENCE: every derived-exponent row, no public-constant rows (the
    /// forward's own spec check owns those), no RMSNorm geometry rows.
    pub const INFERENCE: ExponentRows =
        ExponentRows { attn_public_constants: false, rms_geometry: true, committed_arms: true };
    /// TRAINING: every row, and NO committed arm (see [`Self::committed_arms`]).
    pub const TRAINING: ExponentRows =
        ExponentRows { attn_public_constants: true, rms_geometry: true, committed_arms: false };
}

/// The row scales the `attn.n1` / `mlp.normed` derivations are stated over, and
/// where they came from.
///
/// INFERENCE hands them in as verifier arguments; TRAINING derives them from the
/// backward's own d-RMSNorm rsqrt certificate (`head::certified_rf`), which is a
/// STRICTLY STRONGER leaf: the one place a training exponent binding beats its
/// inference twin. Either way what reaches the shared body is a `Vec<B>` per
/// layer per site, so the body does not care which.
pub struct RowScales<'a> {
    pub attn: &'a [Vec<B>],
    pub mlp: &'a [Vec<B>],
    /// **THE DECLARED LEAF EXPONENTS**, `committed_rowscale` slot order. `Some`
    /// exactly on the committed row-scale arm, where `attn`/`mlp` are empty and
    /// `scale::leaf_frac` has nothing to read. See
    /// [`ModelSoundProof::rowscale_fracs`].
    pub declared: Option<&'a [u32]>,
}

impl<'a> RowScales<'a> {
    /// The plaintext arm.
    pub fn plain(attn: &'a [Vec<B>], mlp: &'a [Vec<B>]) -> Self {
        RowScales { attn, mlp, declared: None }
    }

    /// `leaf_frac` of one slot, from whichever arm this is. The committed arm's
    /// declaration is RANGE-checked here (`FRAC_DOMAIN_MAX`, the same domain
    /// guard every other ledger exponent passes) and its arity against `2L+1`;
    /// beyond that it is bound the way it always was: by the `attn.n1` /
    /// `mlp.normed` equality rows this value feeds, over a ledger the verifier
    /// absorbs before the first challenge.
    fn frac(&self, slot: usize, plain: &[B]) -> Option<crate::scale::Frac> {
        match self.declared {
            None => crate::scale::leaf_frac(plain),
            Some(d) => {
                if d.len() != crate::committed_rowscale::n_slots(self.attn.len()) {
                    return None;
                }
                let v = *d.get(slot)?;
                (v <= crate::resident::reduce::FRAC_DOMAIN_MAX).then_some(crate::scale::Frac(v))
            }
        }
    }
}

pub enum LayerSource<'a> {
    Resident(&'a [LayerProof]),

    Streamed {
        n: usize,
        fetch: &'a dyn Fn(usize) -> Option<LayerProof>,
        probes: &'a [LayerExpProbe],
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerExpProbe {
    /// Head arity, checked before anything is derived.
    pub n_heads: usize,
    pub n_kv: usize,
    /// `revealed_frac(attn.n1_cast)`: the fp8 `n1` operand's own grid.
    pub n1_s: Frac,
    /// `revealed_frac(kv[g].v_cast)`, per KV group.
    pub v_s: Vec<Frac>,
    /// `revealed_frac(attn.x2_cast)`: the attention half's bf16 cast output.
    ///
    /// **`None` on the bf16 committed arm** (`ZKML_COMMITTED_BF16`), for this
    /// and the five bf16-sourced fields below: the proof carries no targets to
    /// read, and the probe: which holds a `LayerProof` and no fracs: cannot
    /// compute the FORMAT BOUND that replaces the read
    /// (`committed_cast_lean::bf16_alphabet_frac(site frac)`). `validate_exponent_rows`
    /// has the site frac in hand and substitutes it there. `None` never means
    /// "unknown": a `Some` is a read off a TOTAL reveal, a `None` is the arm.
    pub x2_c: Option<u32>,
    /// `revealed_frac(mlp.mlp.cast)`: the MLP's own `xc` cast output ALPHABET…
    /// `None` when the identity cast was SKIPPED (`resident::mlp::sound::xc_cast_skipped`).
    pub xcq: Option<Frac>,
    /// …and the same reveal's REALIZED frac, which the MLP RMSNorm decodes at.
    pub xc_realized: Option<Frac>,
    pub normed_frac: u32,
    pub normed_op_frac: u32,
    /// `Some` exactly when the proof carries an input operand edge: the widest
    /// revealed magnitude of that cast, and its target alphabet's frac.
    pub normed_edge: Option<(u64, Frac)>,
    /// `Some` exactly on the committed MLP-lookup arm
    /// (`resident::mlp::sound::committed_mlp_lookup_on`): the WIDE gate buffer's
    /// exponent, which that arm's cast reads and which nothing else forces to
    /// agree with the capture's copy. Same trust class as [`Self::h_frac`].
    pub gate_frac: Option<u32>,
    pub h_frac: u32,
    /// `revealed_common_trailing_zeros(mlp.mlp.h_cast)`.
    pub h_tz: Option<u32>,
    /// The widest magnitude `mlp.mlp.h_cast` reveals.
    pub h_max_mag: u64,
    pub h_op_frac: u32,
    pub h_op_block: usize,
    /// `revealed_blocked_operand_frac(h_cast, h_op_block, h_op_frac)`.
    pub h_s: Frac,
    pub out_frac: u32,
    /// `revealed_frac(mlp.out_cast)`; `None` on the bf16 committed arm.
    pub out_c: Option<u32>,
    /// `revealed_common_trailing_zeros(mlp.x3_cast)`. `None` is an ALL-ZERO
    /// buffer (see `check_tightened_tz`), NOT the committed arm: that is
    /// [`Self::x3_committed`], because the two mean opposite things to the row.
    pub x3_tz: Option<u32>,
    /// `layer.x3` took the bf16 committed discharge: no `tz` to read, so the
    /// `layer.x3` row becomes `declared == analytic`: the prover does not
    /// tighten on this arm and has nothing left to choose.
    pub x3_committed: bool,
    /// `revealed_frac(mlp.x3_cast)` and its REALIZED twin: the next layer's input
    /// exponent, and the frac the next RMSNorm decodes at. `None` on the bf16
    /// committed arm.
    pub x3_alphabet: Option<u32>,
    pub x3_realized: Option<u32>,
}

/// `Some(read)` off a TOTAL reveal, `None` on the committed arm: the one rule
/// every bf16-sourced probe field follows. See [`LayerExpProbe::x2_c`].
fn bf16_read<T: crate::dyadic::Dyadic, R>(
    p: &crate::resident::reduce::CastReduceProof<T>,
    read: impl FnOnce(&crate::resident::reduce::CastReduceProof<T>) -> R,
) -> Option<R> {
    if p.committed.is_some() { None } else { Some(read(p)) }
}

/// THE ONE EXTRACTION. See [`LayerExpProbe`].
///
/// Pure: it accepts and rejects nothing. Every derivation here is the same call
/// [`validate_exponent_rows`] used to make inline against the same field, moved
/// one function outwards; the comparisons stayed behind.
pub fn layer_exp_probe(fp: &LayerProof) -> LayerExpProbe {
    let m = &fp.mlp.mlp;
    // Version 4 (11.3): no reveal arm and no port committed cast at the MLP
    // half; the exact casts are in the layer section.
    let v4 = crate::skel::silu_swap_on();
    LayerExpProbe {
        n_heads: fp.attn.heads.len(),
        n_kv: fp.attn.kv.len(),
        // The skeleton's exact cast reveals nothing: take the alphabet's frac,
        // as the committed arm does.
        n1_s: if crate::skel::stages().cast || crate::skel::stages().full {
            committed_alphabet_frac()
        } else {
            revealed_frac(&fp.attn.n1_cast)
        },
        v_s: if crate::skel::stages().full {
            vec![committed_alphabet_frac(); fp.attn.kv.len()]
        } else {
            fp.attn.kv.iter().map(|k| revealed_frac(&k.v_cast)).collect()
        },
        x2_c: if v4 { None } else { bf16_read(&fp.attn.x2_cast, |c| revealed_frac(c).get()) },
        // The identity cast is SKIPPED (not committed) on the bf16 arm, so the
        // marker is the empty reveal, not `committed`.
        xcq: (!v4 && !m.cast.is_skipped()).then(|| revealed_frac(&m.cast)),
        // Unconditional, where the validator computed it only on the training
        // path. One extra linear scan of a reveal the decoder just built, against
        // a whole layer decode saved: and it keeps the probe independent of which
        // row table the caller picked, which is what makes ONE extraction possible.
        xc_realized: (!v4 && !m.cast.is_skipped()).then(|| revealed_realized_frac(&m.cast)),
        normed_frac: m.normed_frac,
        normed_op_frac: m.normed_op_frac,

        normed_edge: m.normed_cast.as_ref().map(|nc| {
            let max = match m.normed_exhibit {
                Some((_, _, mg)) => mg,
                None => nc.cast.revealed.iter().map(|(_, mg, _)| *mg).max().unwrap_or(0),
            };
            // Version 4: the exact cast reveals nothing; the alphabet's frac.
            (max, if v4 { committed_alphabet_frac() } else { revealed_frac(nc) })
        }),
        gate_frac: m.gate_cast.as_ref().map(|g| g.frac),
        h_frac: m.h_frac,

        h_tz: if v4 { None } else { match &m.h_committed {
            // `min_i tz(m_i) == 0` is an EXISTENTIAL, so one odd magnitude decides
            // it exactly: no bound, nothing over-stated. Read as the witness's own
            // count rather than forced to 0, so `check_tightened_tz` stays the
            // thing that accepts or rejects and this probe stays pure.
            Some(hc) => Some(hc.odd.3.trailing_zeros()),
            None => revealed_common_trailing_zeros(&m.h_cast),
        } },
        // `operand_frac(max_b mx_b) == max_b operand_frac(mx_b) == tensor_frac` by
        // monotonicity, and `verify_committed_h` has already checked both halves,
        // so the `mlp.h_op` row's recomputation is IMPLIED by the exhibit and this
        // costs nothing.
        h_max_mag: if v4 { 0 } else { match &m.h_committed {
            Some(hc) => hc.exhibit.iter().map(|&(_, _, mg)| mg).max().unwrap_or(0),
            None => m.h_cast.cast.revealed.iter().map(|(_, mg, _)| *mg).max().unwrap_or(0),
        } },
        h_op_frac: m.h_op_frac,
        h_op_block: m.h_op_block,
        // Version 4: `h_s` is the declared row, bound by form B1 (`F_lo`).
        h_s: if v4 { Frac(0) } else { match &m.h_committed {
            // THE ONE THAT IS NOT TIGHT. See
            // `resident::mlp::sound::committed_blocked_operand_frac` for why no
            // witness this arm can afford reaches it, and for what the format
            // bound costs (mantissa bits, not model arithmetic).
            Some(hc) => Frac(crate::resident::mlp::sound::committed_blocked_operand_frac(
                &hc.fracs,
                m.h_op_frac,
            )),
            None => revealed_blocked_operand_frac(&m.h_cast, m.h_op_block, m.h_op_frac),
        } },
        out_frac: fp.mlp.out_frac,
        out_c: if v4 { None } else { bf16_read(&fp.mlp.out_cast, |c| revealed_frac(c).get()) },
        x3_tz: if v4 { None } else { revealed_common_trailing_zeros(&fp.mlp.x3_cast) },
        x3_committed: v4 || fp.mlp.x3_cast.committed.is_some(),
        x3_alphabet: if v4 { None } else { bf16_read(&fp.mlp.x3_cast, |c| revealed_frac(c).get()) },
        x3_realized: if v4 { None } else { bf16_read(&fp.mlp.x3_cast, |c| revealed_realized_frac(c).get()) },
    }
}

fn check_bf16_arm(
    layer: usize,
    fp: &LayerExpProbe,
    dc: &DeclaredLayerFracs,
    n_vars: usize,
    committed_arms: bool,
) -> Result<(), ExponentFault> {
    use crate::resident::reduce::{committed_cast_discharge, CastSite};
    // `mlp.out`'s TARGET frac, recomputed exactly as the layer verifier computes
    // the one it hands the dispatch. Off the probe, i.e. off the same proof
    // fields: `mlp.out`, `mlp.h`, `mlp.h_op` and the two `mlp.normed` rows all
    // have EQUALITY rows below, so a prover who moves any of them is refused
    // there as well as here.
    let shift = fp.h_frac as i64 - fp.h_op_frac as i64
        + if fp.normed_edge.is_some() {
            fp.normed_frac as i64 - fp.normed_op_frac as i64
        } else {
            0
        };
    let out_target = crate::resident::mlp::sound::out_cast_fracs(fp.out_frac, shift).1;
    for (site, frac, shape) in [
        ("attn.x2", dc.attn, fp.x2_c.is_none()),
        // The identity cast is SKIPPED, not committed, on this arm
        // (`resident::mlp::sound::xc_cast_skipped`, keyed on the same predicate).
        ("mlp.xc", dc.xc, fp.xcq.is_none()),
        ("mlp.out", out_target, fp.out_c.is_none()),
        ("layer.x3", dc.x3, fp.x3_committed),
    ] {
        let derived =
            committed_cast_discharge::<crate::bf16::Bf16>(CastSite::CommittedEligible, n_vars, frac);
        if derived && !committed_arms {
            return Err(ExponentFault::ArmNotAdmitted { layer, site });
        }
        if derived != shape {
            return Err(ExponentFault::ArmMismatch { layer, site, derived });
        }
    }
    Ok(())
}

/// A layer that is either borrowed from a resident `Vec` or owned because it was
/// just decoded off disk. `Deref` so that every read site is unchanged.
pub enum LayerRef<'a> {
    Borrowed(&'a LayerProof),
    Owned(Box<LayerProof>),
}

impl std::ops::Deref for LayerRef<'_> {
    type Target = LayerProof;
    fn deref(&self) -> &LayerProof {
        match self {
            LayerRef::Borrowed(l) => l,
            LayerRef::Owned(l) => l,
        }
    }
}

impl<'a> LayerSource<'a> {
    pub fn len(&self) -> usize {
        match self {
            LayerSource::Resident(v) => v.len(),
            LayerSource::Streamed { n, .. } => *n,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Layer `i` in WIRE order. `None` for out of range or an undecodable layer.
    pub fn get(&self, i: usize) -> Option<LayerRef<'a>> {
        match self {
            LayerSource::Resident(v) => v.get(i).map(LayerRef::Borrowed),
            LayerSource::Streamed { n, fetch, .. } => {
                if i >= *n {
                    return None;
                }
                fetch(i).map(|l| LayerRef::Owned(Box::new(l)))
            }
        }
    }

    pub fn probe(&self, i: usize) -> Option<LayerExpProbe> {
        match self {
            LayerSource::Resident(v) => v.get(i).map(layer_exp_probe),
            LayerSource::Streamed { n, probes, .. } if i < *n && !probes.is_empty() => {
                probes.get(i).cloned()
            }
            LayerSource::Streamed { .. } => self.get(i).map(|l| layer_exp_probe(&l)),
        }
    }
    /// [`Self::probe`], or `Err(block)` for an implausible `mlp.h_op_block`.
    pub fn probe_screened(&self, i: usize) -> Option<Result<LayerExpProbe, usize>> {
        let ok = crate::scale::h_op_block_plausible;
        let screen = |l: &LayerProof| match l.mlp.mlp.h_op_block {
            b if ok(b) => Ok(layer_exp_probe(l)),
            b => Err(b),
        };
        match self {
            LayerSource::Resident(v) => v.get(i).map(screen),
            LayerSource::Streamed { n, probes, .. } if i < *n && !probes.is_empty() => {
                let b = probes.get(i)?.h_op_block;
                Some(if ok(b) { Ok(probes[i].clone()) } else { Err(b) })
            }
            LayerSource::Streamed { .. } => self.get(i).map(|l| screen(&*l)),
        }
    }
}

/// The `mlp.normed_op` row: `Err((declared, recomputed))` on a mismatch. At exact `0xF6` no
/// reveal or exhibit carries a max, so the recomputed value is the F-1 `FRAC_NORMED_OP`.
pub fn normed_op_row_at(stmt: u8, declared: u32, max_mag: u64) -> Result<(), (u32, u32)> {
    let rec = zkml_verifier::frac_table_v6::normed_op_rec_at(stmt, crate::scale::operand_frac::<Fp8>(max_mag));
    if declared != rec { Err((declared, rec)) } else { Ok(()) }
}

#[allow(clippy::too_many_arguments)]
pub fn validate_exponent_rows(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
    forward: Option<&LayerSource<'_>>,
    scales: RowScales<'_>,
    rms: Option<(&[crate::stark::norm::RmsNormParams], &[crate::stark::norm::RmsNormParams])>,
    // The MODEL HEAD's RMSNorm statement (VERIFIER-BOUNDARY finding #2).
    // `Some` on the training path, `None` on inference (which has no declared
    // head geometry: its `final_rf` is proof payload, finding #4, §2.7).
    // Checked AFTER the layer loop, against the realized frac the loop's last
    // iteration left in `x_realized`: see the `head.rms_in` row at the bottom of
    // the body for why that value IS `x_final`'s.
    head_rms: Option<&crate::stark::norm::RmsNormParams>,
    // The LM HEAD's wide-exp statement (VERIFIER-BOUNDARY finding #8). `Some` on
    // the training path, `None` on inference. Checked after the layer loop,
    // alongside the `head.rms_in` row it shares an input with.
    head_wide: Option<HeadWideExp<'_>>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
    rows: ExponentRows,
) -> Result<(), TrainExponentFault> {
    use crate::resident::attn::sound::{c_scale_spec, wide_exp_tables_spec};
    use crate::scale::{
        NAME_FRAC_OVERFLOW, gather, hadamard, hadamard_checked, mul, mul_checked, rowscale, rowscale_checked, sum,
    };

    let nl = declared.len();
    if constants.len() != nl
        || leaves.len() != nl
        || scales.attn.len() != nl
        || scales.mlp.len() != nl
        || forward.is_some_and(|f| f.len() != nl)
        || rms.is_some_and(|(a, m)| a.len() != nl || m.len() != nl)
    {
        return Err(ExponentFault::Arity { layer: 0, what: "per-layer list length" }.into());
    }
    if adims.n_kv_heads == 0 || adims.n_q_heads == 0 || adims.n_q_heads % adims.n_kv_heads != 0 {
        return Err(ExponentFault::Arity { layer: 0, what: "head counts" }.into());
    }
    let group = adims.n_q_heads / adims.n_kv_heads;

    // The public attention constants, recomputed ONCE (they do not vary by
    // layer): and, since `RopeConfig::spec`, once per PROCESS per config: the
    // tables and their frac come from a single memoised sweep instead of the
    // three independent ones this function and its out-of-process caller used to
    // run over the same grid.
    let rope_spec = rope_cfg.spec();
    let (rc_spec, rs_spec) = (&rope_spec.cos, &rope_spec.sin);
    let rope_table_frac = rope_spec.frac_bits;
    let cs_spec = c_scale_spec(adims);
    let tbl_spec = wide_exp_tables_spec(adims);

    // The STATEMENT's exponent. For layer 0 this is the verifier's own `x0_frac`;
    // for every later layer it is read off the bf16 FORMAT of the PREVIOUS layer's
    // `x3` cast reveal: which is precisely what the forward does
    // (`quantized_frac(&x3q)`), and it is unaliasable because it reads the target
    // alphabet, not a field magnitude.
    let mut x_frac = x0_frac;
    // The layer input's REALIZED frac, tracked alongside its ALPHABET frac because
    // the two derive different things and are not the same number. See the
    // `attn.rms_in` row, and [`revealed_realized_frac`]. At layer 0 the two
    // coincide by the statement's own definition of `x0_frac`.
    let mut x_realized = x0_frac;

    for l in 0..nl {
        let dc = &declared[l];
        let ac = &constants[l];
        let lf = &leaves[l];
        let pp = |which: &'static str| TrainExponentFault::PublicParam { layer: l, which };
        let mism = |site: &'static str, declared: u32, recomputed: u32| {
            TrainExponentFault::Exp(ExponentFault::Mismatch { layer: l, site, declared, recomputed })
        };

        if lf.wq.len() != adims.n_q_heads
            || lf.wo.len() != adims.n_q_heads
            || lf.wk.len() != adims.n_kv_heads
            || lf.wv.len() != adims.n_kv_heads
        {
            return Err(ExponentFault::Arity { layer: l, what: "leaf frac arity" }.into());
        }
        if dc.num.len() != adims.n_q_heads {
            return Err(ExponentFault::Arity { layer: l, what: "capture head arity" }.into());
        }

        // --- the public CONSTANTS ---------------------------------------------
        // The RoPE tables are a public function of `RopeConfig` and are checked on
        // BOTH paths. The mask / `c_scale` / digit tables are behind
        // `attn_public_constants` because the inference forward already routes
        // them through `public_params_match_specs` and the training backward does
        // not route them through anything.
        if ac.rope_c != rc_spec.as_slice() {
            return Err(pp("rope_cos"));
        }
        if ac.rope_s != rs_spec.as_slice() {
            return Err(pp("rope_sin"));
        }
        if rows.attn_public_constants {
            if ac.c_scale != cs_spec {
                return Err(pp("c_scale"));
            }
            if ac.tables.cfg != tbl_spec.cfg
                || ac.tables.int_tables != tbl_spec.int_tables
                || ac.tables.tables != tbl_spec.tables
            {
                return Err(pp("wide_exp_tables"));
            }
        }

        // --- attn.n1 = rowscale(x, frac(r)) -----------------------------------
        let r_frac = scales
            .frac(crate::committed_rowscale::slot_attn(l), &scales.attn[l])
            .ok_or(TrainExponentFault::RowScale { layer: l, which: "attn" })?;

        // --- layer.x ----------------------------------------------------------
        // The chain's carried exponent. With the chain OFF there is no `x3` reveal
        // to carry it forward, so only layer 0's link to the statement's own
        // `x0_frac` is checkable.
        let chain_on = forward.is_some();
        if (chain_on || l == 0) && dc.x != x_frac {
            return Err(mism("layer.x", dc.x, x_frac));
        }
        let x_here = if chain_on { x_frac } else { dc.x };
        let x_realized_here = if chain_on { x_realized } else { dc.x };

        let n1_rec =
            rowscale_checked(Frac(x_here), r_frac).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.n1, u32::MAX))?.get();
        if dc.n1 != n1_rec {
            return Err(mism("attn.n1", dc.n1, n1_rec));
        }

        if let Some((attn_rms, _)) = rms {
            attn_rms[l]
                .check_geometry_bound_to(adims.n_model_vars, x_realized_here)
                .map_err(|fault| TrainExponentFault::RmsParam { layer: l, which: "attn", fault })?;
        }

        let Some(fwd) = forward else { continue };
        // reduction order -> layer order. RANDOM ACCESS, not a walk: this loop runs
        // BACKWARDS through the wire order. Everything it reads off a layer is a
        // hundred bytes of REDUCTIONS ([`LayerExpProbe`]), so a streamed source
        // answers from the scan it already paid for instead of re-decoding
        // hundreds of megabytes here.
        let fp = match fwd.probe_screened(nl - 1 - l) {
            Some(Ok(fp)) => fp,
            // Refused before the probe divides by the block (scale.rs assert).
            Some(Err(b)) => {
                let b = u32::try_from(b).unwrap_or(u32::MAX);
                return Err(mism(crate::scale::H_OP_BLOCK_REFUSAL, dc.h_op_block as u32, b));
            }
            None => {
                return Err(ExponentFault::Arity { layer: l, what: "forward proof layer" }.into());
            }
        };
        if fp.n_heads != adims.n_q_heads || fp.n_kv != adims.n_kv_heads {
            return Err(ExponentFault::Arity { layer: l, what: "forward proof head arity" }.into());
        }
        // THE ARM, DERIVED: before a single bf16-sourced row is read off the
        // probe. See [`check_bf16_arm`].
        // Version 4 has no port bf16 arm: the exact casts are in the section.
        let v4 = crate::skel::silu_swap_on();
        if !v4 {
            check_bf16_arm(l, &fp, dc, adims.n_s_vars + adims.n_model_vars, rows.committed_arms)?;
        }

        // The fp8 `n1` operand's own grid, off the n1 cast reveal's FORMAT.
        let n1_s = fp.n1_s;

        // --- attn.rope_out = mul(n1_s, max(frac(Wq), frac(Wk))) + table --------
        let w_s_max = lf.wk.iter().chain(&lf.wq).copied().max().unwrap_or(0);
        let rope_rec = mul_checked(n1_s, Frac(w_s_max))
            .and_then(|m| m.get().checked_add(rope_table_frac))
            .ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.rope_out, u32::MAX))?;
        if dc.rope_out != rope_rec {
            return Err(mism("attn.rope_out", dc.rope_out, rope_rec));
        }

        // --- attn.v_pre = mul(n1_s, max_g frac(Wv_g)) --------------------------
        let v_pre_rec = mul_checked(n1_s, Frac(lf.wv.iter().copied().max().unwrap_or(0)))
            .ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.v_pre, u32::MAX))?
            .get();
        if dc.v_pre != v_pre_rec {
            return Err(mism("attn.v_pre", dc.v_pre, v_pre_rec));
        }

        // --- attn.head.num[h] = frac(V_g) + frac(Wo_h) -------------------------
        // (The `WideExpConfig`-class hole the rework left open: the verifier read
        // `num_fracs`'s LENGTH and nothing else.) `V_g`'s grid comes off the
        // per-group V cast reveal's FORMAT.
        //
        // THE REQUANT DOMAIN forks this row. What the requant CONSUMES is
        // `frac(V_g) + frac(Wo_h)` in the `U` domain and just `frac(V_g)` in the
        // head domain (where the `Wo` GEMM has not happened yet). `u_rec`: the
        // `U`-domain product either way: is what both `attn.attn` and `attn.avn`
        // are built from, so the two domains round the SAME quantity.
        let v_s: &[Frac] = &fp.v_s;
        let mut u_rec = x_here;
        let mut wo_max = 0u32;
        for h in 0..adims.n_q_heads {
            let u_h = v_s[h / group].get().checked_add(lf.wo[h]).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.num[h], u32::MAX))?;
            let num_rec = if dc.avn.is_some() { v_s[h / group].get() } else { u_h };
            if dc.num[h] != num_rec {
                return Err(mism("attn.head.num", dc.num[h], num_rec));
            }
            u_rec = u_rec.max(u_h);
            wo_max = wo_max.max(lf.wo[h]);
        }

        // --- attn.avn / attn.attn ----------------------------------------------
        //
        // `U` domain:    attn = max(x, max_h num[h]).
        // HEAD domain:   avn  = max(x, max_h (frac(V) + frac(Wo_h))) + REQUANT_HEAD_EXTRA_FRAC
        //                attn = avn + max_h frac(Wo_h)
        //
        // The second line is the one that pays for the lever: `attn_h` is now
        // `av_norm·Wo_h`, so the shared exponent the residual bf16 cast rounds
        // from carries `Wo`'s frac on TOP of the requant's output frac instead of
        // absorbing it. Both are EQUALITIES off verifier-held leaves (`v_cast`'s
        // format and the caller's `lf.wo`), so neither is a prover parameter.
        let attn_rec = match dc.avn {
            None => u_rec,
            Some(avn) => {
                let avn_rec = u_rec + crate::stark::requant_ext::REQUANT_HEAD_EXTRA_FRAC;
                if avn != avn_rec {
                    return Err(mism("attn.avn", avn, avn_rec));
                }
                if avn > crate::stark::requant_ext::MAX_OUT_FRAC {
                    return Err(mism("attn.avn", avn, crate::stark::requant_ext::MAX_OUT_FRAC));
                }
                if let Some(n) = AV_V_NORM_PROPOSED {
                    if !av_sum_ok(avn, n) {
                        return Err(mism("attn.avn.cap", avn, 0));
                    }
                }
                avn.checked_add(wo_max).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.attn, u32::MAX))?
            }
        };
        if dc.attn != attn_rec {
            return Err(mism("attn.attn", dc.attn, attn_rec));
        }

        // --- mlp.xc = quantized_frac(x2) ---------------------------------------
        // `x2` is the attention half's bf16 CAST OUTPUT, so its exponent is read
        // off the format of that cast's revealed targets: or, on the bf16
        // committed arm, off the FORMAT BOUND the lookup certifies:
        // `bf16_alphabet_frac(attn_rec)`, `attn_rec` being the frac that cast's
        // targets are stated at and the row above has just pinned. The same
        // shape as `committed_alphabet_frac` on the fp8 sites (an upper bound,
        // spent in mantissa bits), and the prover's capture takes the same
        // constant from the same predicate (`ledger_bf16_frac`).
        let xc_rec = fp.x2_c.unwrap_or_else(|| bf16_alphabet_frac(attn_rec));
        if dc.xc != xc_rec {
            return Err(mism("mlp.xc", dc.xc, xc_rec));
        }

        // The MLP's own xc cast output: the SAME tensor as `x2` (the cast is the
        // identity), so where that cast was skipped its alphabet IS `x2`'s.
        let xcq = fp.xcq.unwrap_or(Frac(xc_rec));

        if let Some((_, mlp_rms)) = rms {
            let xc_realized = fp.xc_realized.unwrap_or(xcq);
            debug_assert!(
                xc_realized.get() <= xcq.get(),
                "the realized frac of a buffer can never exceed its alphabet's"
            );
            mlp_rms[l]
                .check_geometry_bound_to(adims.n_model_vars, xc_realized.get())
                .map_err(|fault| TrainExponentFault::RmsParam { layer: l, which: "mlp", fault })?;
        }

        let rf_frac = scales
            .frac(crate::committed_rowscale::slot_mlp(l), &scales.mlp[l])
            .ok_or(TrainExponentFault::RowScale { layer: l, which: "mlp" })?;
        let normed = rowscale(xcq, rf_frac);

        let operand_f = match fp.normed_edge {
            Some((max_mag, nc_alphabet)) => {
                if fp.normed_frac != normed.get() {
                    return Err(mism("mlp.normed", fp.normed_frac, normed.get()));
                }
                normed_op_row_at(crate::resident::reduce::masked_port::statement_byte(), fp.normed_op_frac, max_mag)
                    .map_err(|(d, r)| mism("mlp.normed_op", d, r))?;
                // The capture's copy must be the proof's: the ledger and the
                // out-cast's descale read the capture, the reduction reads the
                // proof, and nothing else forces the two to agree.
                //
                // RT45 (minor): this used to report BOTH halves of the cross-check
                // as `mism("mlp.normed", ..)`, so an `op_frac` drift came back as a
                // `mlp.normed` Mismatch whose two numbers were EQUAL. The site and
                // the pair now name the half that actually disagrees.
                match dc.normed_edge {
                    Some((f, of)) if f == fp.normed_frac && of == fp.normed_op_frac => {}
                    Some((f, _)) if f != fp.normed_frac => {
                        return Err(mism("mlp.normed", f, fp.normed_frac))
                    }
                    Some((_, of)) => return Err(mism("mlp.normed_op", of, fp.normed_op_frac)),
                    None => {
                        return Err(ExponentFault::Arity {
                            layer: l,
                            what: "proof carries an input operand edge the capture does not",
                        }
                        .into())
                    }
                }
                // `up`'s exponent is then a FORMAT read of the fp8 operand: the
                // structural cap that makes the MLP chain depth-invariant.
                nc_alphabet
            }
            None => {
                if dc.normed_edge.is_some() {
                    return Err(ExponentFault::Arity {
                        layer: l,
                        what: "capture carries an input operand edge the proof does not",
                    }
                    .into());
                }
                normed
            }
        };

        // --- mlp.gate = mul(frac(operand), frac(Wgate)): an EQUALITY ----------
        //
        // The SiLU lookup bins the gate's real VALUE (`silu_index`), and a field
        // element does not denote a real number without its denominator, so this
        // exponent is a STATEMENT parameter of the nonlinearity: the same trust
        // class as `σ`, and pinned the same way. Both factors are already-pinned
        // publics: `operand_f` is the FORMAT read of the fp8 input operand (or
        // `rowscale(xc, rf)` with the edge off) and `lf.gate` is the caller's own
        // leaf metadata. `up_f` below is the identical product off the identical
        // operand, which is why this row costs nothing new to state.
        let gate_rec = mul_checked(operand_f, Frac(lf.gate)).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.gate, u32::MAX))?.get();
        if dc.gate != gate_rec {
            return Err(mism("mlp.gate", dc.gate, gate_rec));
        }
        // …and on the COMMITTED MLP-LOOKUP arm the PROOF carries its own copy,
        // because that arm's gate cast decodes the wide buffer at it and declares
        // its fp8 targets at `gate_frac + σ`. Held to the same recomputation, for
        // the same reason the `mlp.h` row below cross-checks `dc.h` against
        // `fp.h_frac`: the reduction reads the proof, the ledger reads the
        // capture, and nothing else forces the two to agree. A prover who moves
        // this by `+k` and re-runs its cast rounds a rescaled pre-activation
        // through the SAME public table: a different nonlinearity, proven
        // correctly.
        if let Some(gf) = fp.gate_frac {
            if gf != gate_rec {
                return Err(mism("mlp.gate", gf, gate_rec));
            }
        }

        let up_f = mul_checked(operand_f, Frac(lf.up)).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.h, u32::MAX))?;
        let h_analytic =
            hadamard_checked(gather(Frac(lf.silu)), up_f).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.h, u32::MAX))?;
        if crate::skel::h_analytic_on() {
            // Rule L6' (spec 10.18 (c0)): EQUALITY, no tightening row.
            if fp.h_frac != h_analytic.get() {
                return Err(mism("mlp.h", fp.h_frac, h_analytic.get()));
            }
        } else {
            if fp.h_frac > h_analytic.get() {
                return Err(ExponentFault::OverAnalytic {
                    layer: l,
                    declared: fp.h_frac,
                    analytic: h_analytic.get(),
                }
                .into());
            }
            check_tightened_tz(l, "mlp.h", fp.h_frac, fp.h_tz)?;
        }
        // The capture's copy must be the proof's: the reduction reads
        // `proof.h_frac`, and nothing else forces the two to agree.
        if dc.h != fp.h_frac {
            return Err(mism("mlp.h", dc.h, fp.h_frac));
        }

        {
            let byte = crate::resident::reduce::masked_port::statement_byte();
            if zkml_verifier::fasr_next::is_v6zk(byte) {
                use zkml_verifier::ew_guard::{check_b1_class_rows, NAME_H_LO_CLASS, NAME_H_OP_CLASS, NAME_MLP_OUT_CLASS};
                use zkml_verifier::frac_table_v6::{FRAC_H_OP, FRAC_H_OP_S_V6, FRAC_MLP_OUT_V6};
                // the declared row, then the port's own (h_s is a declared row only)
                for (h, s, o) in [(dc.h_op, dc.h_s, dc.out), (fp.h_op_frac, FRAC_H_OP_S_V6, fp.out_frac)] {
                    if let Err(why) = check_b1_class_rows(byte, l, h, s, o) {
                        let (name, got, want) = if why.starts_with(NAME_H_OP_CLASS) {
                            (NAME_H_OP_CLASS, h, FRAC_H_OP)
                        } else if why.starts_with(NAME_H_LO_CLASS) {
                            (NAME_H_LO_CLASS, s, FRAC_H_OP_S_V6)
                        } else {
                            (NAME_MLP_OUT_CLASS, o, FRAC_MLP_OUT_V6)
                        };
                        return Err(mism(name, got, want));
                    }
                }
            }
        }
        // Version 4: F is the declared row, bound by form B1 (11.3 (e1)).
        let h_op_rec = if v4 { fp.h_op_frac } else { crate::scale::operand_frac::<Fp8>(fp.h_max_mag) };
        if fp.h_op_frac != h_op_rec {
            return Err(mism("mlp.h_op", fp.h_op_frac, h_op_rec));
        }
        if dc.h_op != fp.h_op_frac {
            return Err(mism("mlp.h_op", dc.h_op, fp.h_op_frac));
        }

        let h_s = if v4 { Frac(h_s_of_ledger(dc).unwrap_or(u32::MAX)) } else { fp.h_s };
        if dc.h_s != h_s.get() {
            return Err(mism("mlp.h_op_s", dc.h_s, h_s.get()));
        }
        if dc.h_op_block != fp.h_op_block {
            return Err(mism("mlp.h_op_block", dc.h_op_block as u32, fp.h_op_block as u32));
        }
        let out_rec = mul_checked(h_s, Frac(lf.down)).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.out, u32::MAX))?.get();
        if dc.out != out_rec {
            return Err(mism("mlp.out", dc.out, out_rec));
        }
        // The proof's own copy of the frac must be the capture's: the reduction
        // reads `proof.out_frac`, the ledger and this validator read the capture's,
        // and nothing else forces them to agree.
        if fp.out_frac != dc.out {
            return Err(mism("mlp.out", fp.out_frac, dc.out));
        }

        // --- layer.x3 ----------------------------------------------------------
        // `x3 = x2 + out_c` at the COMMON (max) scale. Since the escape hatch
        // landed, BOTH addends are bf16 cast OUTPUTS, so both exponents are read
        // off a FORMAT and the analytic bound is exact rather than an
        // over-estimate.
        // On the bf16 committed arm `out_c` is the format bound at the cast's
        // TARGET frac, which is `out_cast_fracs`' second output: recomputed here
        // from the same three ledger-validated exponents the layer verifier
        // feeds it (`resident::layer_sound::verify_layer_mlp_part_general`).
        let out_c_rec = fp.out_c.unwrap_or_else(|| {
            let shift = fp.h_frac as i64 - fp.h_op_frac as i64
                + if fp.normed_edge.is_some() {
                    fp.normed_frac as i64 - fp.normed_op_frac as i64
                } else {
                    0
                };
            bf16_alphabet_frac(crate::resident::mlp::sound::out_cast_fracs(fp.out_frac, shift).1)
        });
        let x3_analytic = sum(Frac(xc_rec), Frac(out_c_rec)).get();
        if let Some(bits) = X3_OPERAND_BITS_PROPOSED {
            let top = xc_rec.max(out_c_rec);
            if !x3_sum_ok(bits, top - xc_rec, top - out_c_rec) {
                return Err(mism("layer.x3.cap", top, 0));
            }
        }
        if dc.x3 > x3_analytic {
            return Err(ExponentFault::OverAnalytic {
                layer: l,
                declared: dc.x3,
                analytic: x3_analytic,
            }
            .into());
        }
        if fp.x3_committed {
            // (b') NO TIGHTENING on the committed arm: there is no reveal to read
            // `tz` off, so the declaration is pinned to the analytic bound
            // instead: an EQUALITY with nothing for the prover to choose. What
            // it costs is the tightening: `x3_wide` is stated at up to `tz` more
            // mantissa bits than its own grid needs, and nothing downstream
            // reads `dc.x3` except this cast (the next layer reads the cast
            // OUTPUT's alphabet, below).
            if dc.x3 != x3_analytic {
                return Err(mism("layer.x3", dc.x3, x3_analytic));
            }
        } else {
            // (b) MAXIMAL tightening == `declared == scale::tighten(x3_wide, analytic)`.
            check_tightened_tz(l, "layer.x3", dc.x3, fp.x3_tz)?;
        }

        // The next layer's input exponent is this layer's bf16 cast OUTPUT format
        // …and, for its RMSNorm row alone, that cast's REALIZED output frac. Two
        // derivations off one reveal because they answer two questions: the
        // dataflow multiplies at the alphabet, the RMSNorm decodes the buffer.
        // On the committed arm both are the format bound at `dc.x3`, the frac
        // the cast's targets are stated at.
        x_frac = fp.x3_alphabet.unwrap_or_else(|| bf16_alphabet_frac(dc.x3));
        x_realized = fp.x3_realized.unwrap_or(x_frac);
    }

    if let (Some(hr), true, true) = (head_rms, rows.rms_geometry, forward.is_some()) {
        hr.check_geometry_bound_to(adims.n_model_vars, x_realized).map_err(|fault| {
            TrainExponentFault::RmsParam { layer: nl, which: "head", fault }
        })?;
    }

    if let Some(hw) = head_wide {
        let bad = |which: &'static str, declared: u32, derived: u32| {
            TrainExponentFault::Exp(ExponentFault::HeadWideExp { which, declared, derived })
        };
        if hw.cfg.digit_bits != HEAD_WIDE_EXP_DIGIT_BITS {
            return Err(bad("digit_bits", hw.cfg.digit_bits, HEAD_WIDE_EXP_DIGIT_BITS));
        }
        if hw.cfg.out_frac_bits != HEAD_WIDE_EXP_OUT_FRAC_BITS {
            return Err(bad("out_frac_bits", hw.cfg.out_frac_bits, HEAD_WIDE_EXP_OUT_FRAC_BITS));
        }
        if hw.cfg.num_digits < HEAD_WIDE_EXP_MIN_DIGITS {
            return Err(bad("num_digits", hw.cfg.num_digits, HEAD_WIDE_EXP_MIN_DIGITS));
        }
        if hw.cfg.num_digits > HEAD_WIDE_EXP_MAX_DIGITS {
            return Err(bad("num_digits", hw.cfg.num_digits, HEAD_WIDE_EXP_MAX_DIGITS));
        }
        // Only with the head's own RMSNorm statement DERIVED: `in_frac` is the
        // left factor, and with `forward == None` there is nothing to have
        // derived it against. Same scoping as `head.rms_in`.
        if let (Some(hr), true) = (head_rms, forward.is_some()) {
            let r = crate::scale::leaf_frac(hw.rf).ok_or_else(|| {
                TrainExponentFault::Exp(ExponentFault::HeadWideExp {
                    which: "row_scale_leaf",
                    declared: hw.cfg.frac_bits,
                    derived: 0,
                })
            })?;
            let w = crate::scale::realized_frac::<crate::fp8::Fp8>(hw.unemb_fp8);
            let analytic = mul(rowscale(Frac(hr.in_frac), r), w).get();
            if hw.cfg.frac_bits > analytic {
                return Err(bad("frac_bits", hw.cfg.frac_bits, analytic));
            }
        }
    }
    Ok(())
}

/// [`validate_exponents`] over the LIFTED declaration + constants, i.e. without
/// requiring a `LayerCapture`. `validate_exponents` is this with the lift applied.
#[allow(clippy::too_many_arguments)]
pub fn validate_exponents_declared(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
    proof: &ModelSoundProof,
    layers: &LayerSource<'_>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), ExponentFault> {
    if declared.len() != layers.len() || constants.len() != declared.len() {
        return Err(ExponentFault::Arity { layer: 0, what: "per-layer list length" });
    }
    // CC-38 (P1-3): at exact `0xF6` the wire list is EMPTY and the declared row-scale fracs are the F-1
    // constants (`FRAC_ROWSCALE`), hoisted here so `RowScales::frac` never reads `leaf_frac` of an empty vector.
    let fracs_v6 = rowscale_fracs_used(
        crate::resident::reduce::masked_port::statement_byte(),
        &proof.rowscale_fracs,
        crate::committed_rowscale::n_slots(layers.len()),
    );
    let declared_rowscale = rowscale_declared_arm(
        crate::resident::reduce::masked_port::statement_byte(),
        &proof.rowscale_fracs,
        &fracs_v6,
    );
    validate_exponent_rows(
        x0_frac,
        declared,
        constants,
        Some(layers),
        // §2.7: the row scales are PROOF payload now, not statement fields and not
        // caller arguments. `RowScales` stays a parameter of the shared body
        // because the TRAINING wrapper supplies its own certified pair there.
        RowScales {
            attn: &proof.attn_r,
            mlp: &proof.mlp_rf,
            // The committed arm's one declared value. `None` off the arm, so the
            // plaintext path reads `leaf_frac` of the vector exactly as before.
            declared: declared_rowscale,
        },
        None,
        // INFERENCE has no declared head geometry: its final row scale arrives as
        // `ModelSoundProof::final_rf` (finding #4, and §2.7 for why it is there
        // rather than in the statement), not as an `RmsNormParams`. Nothing to
        // derive, so nothing to state.
        None,

        None,
        leaves,
        rope_cfg,
        adims,
        ExponentRows::INFERENCE,
    )
    .map_err(|e| match e {
        TrainExponentFault::Exp(x) => x,
        TrainExponentFault::RowScale { layer, which: "attn" } => {
            ExponentFault::Arity { layer, what: "attn row scale is not a dyadic leaf" }
        }
        TrainExponentFault::RowScale { layer, .. } => {
            ExponentFault::Arity { layer, what: "mlp row scale is not a dyadic leaf" }
        }
        TrainExponentFault::PublicParam { layer, which } => {
            ExponentFault::RopeTable { layer, which: if which == "rope_cos" { "cos" } else { "sin" } }
        }
        // Unreachable with `ExponentRows::INFERENCE` (`rms` is `None`), and
        // fail-closed if it ever becomes reachable.
        TrainExponentFault::RmsParam { layer, .. } => {
            ExponentFault::Arity { layer, what: "rmsnorm geometry" }
        }
    })
}

/// Everything the whole-model verifier reads about ONE layer, with every prover
/// handle removed.
///
/// The point of the type is what it CANNOT hold: no `LigeroProverState`, no
/// `DeviceResident`, no `LayerCapture`, no `MlpHalfWitness`. It is the in-crate
/// shadow of `zkml_verifier::sound_inference::LayerStatement`: the boundary type
/// carries the same content as plain integers, and `crate::verifier_boundary`
/// converts one into the other.
pub struct LayerVerifyView<'a> {
    pub wq: &'a [LigeroCommitment],
    pub wo: &'a [LigeroCommitment],
    pub wk: &'a [LigeroCommitment],
    pub wv: &'a [LigeroCommitment],
    pub gate: &'a LigeroCommitment,
    pub up: &'a LigeroCommitment,
    pub down: &'a LigeroCommitment,
    pub declared: DeclaredLayerFracs,
    pub constants: AttnConstantsRef<'a>,
    pub table: &'a crate::lookup::Table<B>,
}

/// The ONE body of the whole-model sound inference verifier.
///
/// [`verify_model_sound`] is this with the prover's `committed` / `caps` lifted
/// on the way in; `crate::verifier_boundary::verify_sound_inference` is this
/// reached from a handle-free statement. Two entry points, one reduction: so the
/// boundary cannot drift from the in-process path (the defect class
/// `verifier_twin_pins` exists to catch).
#[allow(clippy::too_many_arguments)]
/// Option (c) inputs of layer `l`'s `mlp.h`: `h_an` is that layer's own
/// validated ledger row, never another layer's.
fn option_c_h_in(declared: &[&DeclaredLayerFracs], l: usize, ldims: LayerDims) -> crate::skel::full::MlpHIn {
    let n = ldims.n_s_vars + ldims.n_ff_vars;
    crate::skel::full::MlpHIn {
        h_an: declared[l].h,
        n_vars: n,
        n_c: crate::scale::operand_block(1usize << n).trailing_zeros(),
        hfracs: Vec::new(),
    }
}

/// The version-4 MLP-half inputs of one layer from its validated ledger row:
/// `x2 = attn`, `normed`, `gate` (+ sigma), `out_cast_fracs`, `x3`, and form B1
/// at `mlp.h` with `F = mlp.h_op`, `F_lo = 9 + F - mlp.h_op_s` (11.3 (e1)).
fn v4_mlp_half_in(
    dc: &DeclaredLayerFracs,
    ldims: LayerDims,
) -> Option<(crate::skel::v4sites::MlpHalfIn, crate::skel::full::MlpHB1In)> {
    let (nf, nop) = dc.normed_edge?;
    let sigma = nf.checked_sub(nop)?;
    let shift = dc.h as i64 - dc.h_op as i64 + sigma as i64;
    let mh = crate::skel::v4sites::MlpHalfIn {
        n_ff: ldims.n_ff_vars,
        x2: dc.attn,
        normed: (nf, nop),
        gate: (dc.gate, dc.gate.checked_add(sigma)?),
        out: crate::resident::mlp::sound::out_cast_fracs(dc.out, shift),
        x3: dc.x3,
    };
    let f_lo = dc.h_op.checked_add(zkml_verifier::fasr_next::OPERAND_F)?.checked_sub(dc.h_s)?;
    let b1 = crate::skel::full::MlpHB1In {
        h_an: dc.h,
        n_vars: ldims.n_s_vars + ldims.n_ff_vars,
        n_c: dc.h_op_block.checked_ilog2()?,
        f_lo,
        f: dc.h_op,
    };
    Some((mh, b1))
}

/// P2 of the full-layer path (V-M2): for each layer `l = 0 .. L-1` in order,
/// the statement inputs from validated ledger row `l` and the public dims,
/// `D_b` from section entry `l`, a new chain `C_l` seeded from `t`, then `t`
/// absorbs `C_l`; all before the head.
fn skel_full_p2(
    views: &[LayerVerifyView<'_>],
    adims: crate::resident::attn::sound::AttnHalfDims,
    ldims: LayerDims,
    attn_r: &[Vec<B>],
    final_rf: &[B],
    mlp_rf: &[Vec<B>],
    t: &mut Transcript,
) -> bool {
    if crate::skel::full::check_installed(views.len()).is_none() || attn_r.len() != views.len() {
        return false;
    }
    // Version 4: `BR14` is the first P2 event.
    if crate::skel::v4port::active() && crate::skel::v4drv::absorb_br14(t).is_none() {
        return false;
    }
    // Version 4, open profile (E-14): `RS14` right after `BR14`, before `C_0`
    // is seeded; the verifier builds it itself from the proof's plaintext
    // fields and the statement's shape.
    if crate::skel::v4port::active() && crate::skel::v4drv::absorb_rs14(t, final_rf, attn_r, mlp_rf).is_none() {
        return false;
    }
    let ns = adims.n_s_vars;
    let declared: Vec<&DeclaredLayerFracs> = views.iter().map(|v| &v.declared).collect();
    for (l, (lc, r)) in views.iter().zip(attn_r).enumerate() {
        let dc = &lc.declared;
        let pubp = crate::resident::attn::sound::public_params_from_parts(
            lc.constants, adims, r, dc.x, dc.n1, dc.v_pre, dc.attn, dc.avn, dc.rope_out, &dc.num,
        );
        let Some(max_d) = crate::stark::wide_exp_ext::denominator_ceiling(1usize << ns, &pubp.tables.cfg)
            .and_then(|m| u64::try_from(m).ok())
        else {
            return false;
        };
        let Ok(layer) = u16::try_from(l) else { return false };
        let fi = crate::skel::full::FullIn {
            layer,
            ns,
            nm: adims.n_model_vars,
            nd: adims.n_dim_vars,
            n_q: adims.n_q_heads,
            n_kv: adims.n_kv_heads,
            n1_frac: pubp.n1_frac,
            rope_out_frac: pubp.rope_out_frac,
            v_pre_frac: pubp.v_pre_frac,
            out_frac: pubp.avn.unwrap_or(pubp.attn_frac),
            order: if pubp.avn.is_some() {
                zkml_verifier::fasr_next::REQ_ORDER_AVN
            } else {
                zkml_verifier::fasr_next::REQ_ORDER_NONE
            },
            num_fracs: pubp.num_fracs.to_vec(),
            cfg: pubp.tables.cfg,
            max_d,
            denoms: Vec::new(),
            // Option (c): `hfracs` come from the layer's section in `v_p2`.
            mlph: crate::skel::option_c_on().then(|| option_c_h_in(&declared, l, ldims)),
            mlp_half: None,
            h_b1: None,
        };
        let mut fi = fi;
        if crate::skel::silu_swap_on() {
            // Version 4: the 5 MLP-half sites and form B1 at mlp.h, from the
            // validated ledger row of this layer (11.3 (c), (e1)).
            let Some((mh, b1)) = v4_mlp_half_in(dc, ldims) else { return false };
            fi.mlp_half = Some(mh);
            fi.h_b1 = Some(b1);
        }
        // H5 / W0B-3 / W0B-4 / Step C: derive `data_end`, `log_n`, and `cast_y_used` directly from
        // the verifier's own `layer_map` (`c2p_main` / `c2p_y_cells`), and source `C2P_MAIN(l)` root
        // strictly from the installed `V4Verifier`. At `0xF6`: layer `L - 1` only; at `0xF7`: every layer `0..L`.
        let sv_p2 = crate::skel::stmt_version();
        let record_n3_ctx = if zkml_verifier::fasr_next::is_v7zk(sv_p2) {
            true
        } else {
            zkml_verifier::fasr_next::is_v6zk(sv_p2) && l + 1 == views.len()
        };
        if record_n3_ctx {
            let parsed_root = match crate::skel::v4v::n3_oend_c1b::layer_main_root_from_v4drv(l as u32) {
                Ok(Some(r)) => r,
                Ok(None) => [0u8; 32],
                Err(why) => {
                    eprintln!("[V6] REFUSED {why}");
                    crate::skel::full_n3::record_refusal(&why);
                    return false;
                }
            };
            let st_l = crate::skel::full::full_stmt(&fi);
            match crate::skel::full_n3::layout_from_optional_stmt(st_l.as_ref(), layer, ns as u32, None) {
                Ok((lay, cast_y_used)) => {
                    crate::skel::full_n3::note_layer_context(
                        crate::skel::full_n3::Layer15Context {
                            stmt: sv_p2,
                            layer,
                            n_layers: views.len() as u16,
                            main_root: parsed_root,
                            log_n: lay.log_n,
                            data_end: lay.data_end,
                            cast_y_used,
                            ns: lay.ns,
                        },
                    );
                }
                Err(why) => {
                    eprintln!("[V6] REFUSED {why}");
                    crate::skel::full_n3::record_refusal(&why);
                    return false;
                }
            }
        }
        if crate::skel::full::v_p2(fi, t).is_none() {
            return false;
        }
    }
    true
}

/// W3 / design 3.3 `O_end` Mode T reconciliation: inert outside exact `0xF6`; at exact `0xF6`
/// refuses unless the layer `L - 1` Mode T note matches `(expected_layer, expected_root)` AND
/// all 31 Mode T duties (15 linear claims, 1 layer-15 sink, 15 RTIE range trees) are discharged
/// (`NAME_N3_DUTY_OPEN`).
pub fn reconcile_oend(
    byte: u8,
    expected_layer: u16,
    expected_root: [u8; 32],
) -> Result<Option<crate::fasr_next::n3_slot0::mode_t::N3ModeTNote>, String> {
    crate::fasr_next::n3_slot0::mode_t::reconcile_oend_with_duties(byte, expected_layer, expected_root)
}

pub fn verify_model_sound_views(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    views: &[LayerVerifyView<'_>],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    // The layers, resident or streamed off the file. `proof.layers` is IGNORED ,
    // the streamed reader leaves it empty on purpose, so reading it here would
    // silently verify a zero-layer model.
    layers: &LayerSource<'_>,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,

    hide_acts: bool,
) -> bool {
    if silu_specs.len() != views.len() {
        return false;
    }
    // The OUTERMOST residue label, so every unkeyed nanosecond inside
    // `verify.total` lands in SOME row of the region report rather than nowhere.
    // The per-half `vrf.attn.*` / `vrf.mlp.*` regions nest inside it (innermost
    // wins), so what is left on THIS row is the model-level glue: exponent
    // validation, the head, the `x0` opening and the embedding gather.
    let _rg = crate::profile::region("vrf.model");
    // P1-5 / P0-2: the S4 thread-local state (receiver stage, batch and O_end read ledgers, SinkG stage)
    // is cleared on every exit of this verify, and the fail-closed switch is armed at exact `0xF6`.
    let _s4_scope = crate::skel::v4v::msc_ds::S4VerifyScope::enter(
        crate::resident::reduce::masked_port::statement_byte(),
    );
    // §2.7: the three row-scale vectors are read off the PROOF. Their arity
    // against `views` is checked here: it used to be `SoundInferenceStatement`'s
    // `shape_ok`, which pinned `attn_r`/`mlp_rf` per layer against `1 << n_s_vars`
    // and `final_rf` against the same. Both halves of that pin survive: the
    // per-layer COUNT is here, and the per-vector LENGTH is checked at the site
    // that consumes it (`verify_resident_head_sound`'s `rf.len() != s`,
    // `rowscale_reduce`'s own operand build), which is where it always was for the
    // in-process path.
    if proof.attn_r.len() != views.len() || proof.mlp_rf.len() != views.len() {
        return false;
    }
    let (final_rf, attn_r, mlp_rf) =
        (proof.final_rf.as_slice(), proof.attn_r.as_slice(), proof.mlp_rf.as_slice());
    // Version 4: the row-scale protocol version is the statement's; an
    // environment value that differs is refused by name, before any event.
    if crate::skel::v4port::active() {
        if let Err(name) = crate::rowscale_certify::v4_cert_env_check() {
            eprintln!("[V4] REFUSED: {name}");
            return false;
        }
    }
    // Version 4: the head counts of the private claim schedule (T-O3).
    if crate::skel::v4port::active() && crate::skel::v4drv::installed() {
        crate::skel::v4drv::set_heads(adims.n_q_heads, adims.n_kv_heads);
    }
    // Version 4 (E-14 (6)): the profile and shape screen of the plaintext row
    // scales, before any event of this body.
    if crate::skel::v4port::active()
        && crate::skel::v4drv::installed()
        && crate::skel::v4drv::check_row_scales(final_rf, attn_r, mlp_rf).is_none()
    {
        return false;
    }
    // ---- THE COMMITTED ROW-SCALE ARM (`ZKML_COMMITTED_ROWSCALE`) ------------
    //
    // **THE ARM IS DERIVED, NOT READ.** Same discipline as `check_bf16_arm`: the
    // verifier decides which arm it speaks from its OWN flag and refuses a proof
    // whose shape disagrees, in both directions and by name. A verifier that
    // took the arm from `proof.rowscale_root.is_some()` would let a prover pick
    // the weaker protocol.
    let rowscale_on = crate::committed_rowscale::committed_rowscale_on();
    // Version 4: both committed arms are the statement's (policy 0x07), never
    // a flag's: a flag that differs is refused by name.
    if crate::skel::v4port::active()
        && (rowscale_on != x0_c.hide
            || crate::committed_logit_row::committed_logit_row_on() != w_unemb_c.hide
            || x0_c.hide != w_unemb_c.hide)
    {
        eprintln!("[V4] REFUSED: the committed row-scale and logit-row arms differ from the statement's policy");
        return false;
    }
    let n_slot_vars = crate::committed_rowscale::n_slot_vars(views.len());
    let rowscale_c = match (rowscale_on, proof.rowscale_root) {
        (false, None) => {
            // Off the arm every committed field must be absent, or a v18 proof
            // could smuggle unchecked bytes past a v18 verifier.
            if proof.rowscale_batch.is_some()
                || proof.rowscale_open.is_some()
                || proof.rowscale_range.is_some()
                || !proof.rowscale_fracs.is_empty()
            {
                return false;
            }
            None
        }
        (true, Some(root)) => {

            let rs_clear = crate::resident::reduce::masked_port::rs_link_off_part_f(
                crate::resident::reduce::masked_port::statement_byte(),
            ) && !crate::resident::reduce::masked_port::rsl_c1b::linked_byte(
                crate::resident::reduce::masked_port::statement_byte(),
            );
            // Z2-A1: at 0xF5 the clear scales are part 5; off CLEAR_AT_C1B they are refused by name.
            if rs_clear && !crate::resident::reduce::masked_port::c1b_check(crate::resident::reduce::masked_port::ClearPart::RowscaleLinkOff, "row scales") {
                return false;
            }
            let layers_ok = if rs_clear {
                attn_r.iter().all(|v| !v.is_empty()) && mlp_rf.iter().all(|v| !v.is_empty())
            } else {
                attn_r.iter().all(|v| v.is_empty()) && mlp_rf.iter().all(|v| v.is_empty())
            };
            // CC-38 hook: the count check below stays at every byte but exact 0xF6, where the
            // list must be EMPTY and a non-empty one is refused by name.
            let fracs_arm = rowscale_fracs_arm(
                crate::resident::reduce::masked_port::statement_byte(),
                &proof.rowscale_fracs,
                crate::committed_rowscale::n_slots(views.len()),
            );
            if let RowscaleFracsArm::RefuseV6(name) = fracs_arm {
                crate::skel::v4port::named::<()>(name);
                return false;
            }
            let rs_need_batch = rowscale_batch_claims(
                views.len(),
                tok.out.len(),
                crate::resident::reduce::masked_port::statement_byte(),
            ) > 0;
            if !final_rf.is_empty()
                || !layers_ok
                || (proof.rowscale_batch.is_some() != rs_need_batch)
                || (proof.rowscale_open.is_some() != rs_need_batch)
                || proof.rowscale_range.is_none()
                || fracs_arm == RowscaleFracsArm::RefuseLegacy
            {
                return false;
            }
            // the first read of the declared exponents: a value outside the domain
            // is a refusal by name, never the pow2 assert of RowScaleRef::push
            if !crate::committed_rowscale::rowscale_fracs_in_domain(&proof.rowscale_fracs) {
                crate::skel::v4port::named::<()>(crate::skel::v4port::NAME_ROWSCALE_FRAC);
                return false;
            }
            if !crate::skel::v4port::root_ok("row scales", &root) {
                return false;
            }
            // HIDING IS DERIVED FROM THE STATEMENT, via the `x0` commitment this
            // auditor was already handed: the row scales are a function of the
            // PROMPT, so they hide exactly when `x0` does (`HidingPolicy::X0`).
            // Nothing is read off the environment and nothing off the wire, so
            // the auditor derives the pad width. Version 4: its own zero root.
            if crate::skel::v4port::active() {
                Some(crate::skel::v4port::stand_in(x0_c.hide))
            } else {
                Some(LigeroCommitment::with_hiding(root, x0_c.hide))
            }
        }
        _ => return false,
    };
    if let (true, Some(c)) = (crate::skel::v4port::active(), rowscale_c.as_ref()) {
        let n = crate::committed_rowscale::n_pad_vars(hdims.n_s_vars + n_slot_vars, pcs.queries, c.hide);
        if crate::skel::v4drv::pad_check(crate::skel::v4port::Joined::RowScale, n).is_none() {
            return false;
        }
    }
    // CC-38 downstream (exact 0xF6): the arm accepts an EMPTY list, but `RowScaleRef::push`
    // indexes `fracs[slot]`. Refuse by name BEFORE the reference is built (never an index panic).
    if rowscale_c.is_some() {
        if let Err(name) = rowscale_ref_gate(
            crate::resident::reduce::masked_port::statement_byte(),
            &proof.rowscale_fracs,
            crate::committed_rowscale::n_slots(views.len()),
        ) {
            crate::skel::v4port::named::<()>(name);
            return false;
        }
    }
    let rowscale_sink: std::cell::RefCell<Vec<EvalClaim<E>>> = std::cell::RefCell::new(Vec::new());
    // S4-05 (CC-38): at exact 0xF6 the F-1 constants (empty wire list); else the declared list.
    let rowscale_fracs_v = rowscale_fracs_used(
        crate::resident::reduce::masked_port::statement_byte(),
        &proof.rowscale_fracs,
        crate::committed_rowscale::n_slots(views.len()),
    );
    let rowscale = rowscale_c.as_ref().map(|c| crate::committed_rowscale::RowScaleRef {
        c,
        // ARITY PINNED by the arm screen above: `2L+1` entries (at 0xF6 the F-1 constant vector),
        // and the domain of each by `RowScales::frac`'s `FRAC_DOMAIN_MAX`.
        fracs: &rowscale_fracs_v,
        n_row_vars: hdims.n_s_vars,
        n_slot_vars,
        // DERIVED from the shape, `T` and the hiding bit the statement already
        // fixed: never read off the proof. See `committed_rowscale::n_pad_vars`.
        n_pad_vars: crate::committed_rowscale::n_pad_vars(
            hdims.n_s_vars + n_slot_vars,
            pcs.queries,
            c.hide,
        ),
        slot: crate::committed_rowscale::SLOT_FINAL,
        sink: &rowscale_sink,
    });

    let declared: Vec<DeclaredLayerFracs> = views.iter().map(|v| v.declared.clone()).collect();
    let constants: Vec<AttnConstantsRef<'_>> = views.iter().map(|v| v.constants).collect();

    if let Err(e) = crate::profile::timed("verify.exponents", || {
        validate_exponents_declared(
            x0_frac, &declared, &constants, proof, layers, leaves, rope_cfg, adims,
        )
    }) {
        if crate::runtime::flag("ZKML_EXP_TRACE") {
            eprintln!("[EXPFAULT] {e:?}");
        }
        return false;
    }

    if zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) >= zkml_verifier::fasr_next::STMT_V4
        && declared.iter().any(|d| d.avn.is_none())
    {
        if crate::runtime::flag("ZKML_EXP_TRACE") {
            eprintln!("[EXPFAULT] requant in the U domain at statement version 4");
        }
        crate::fasr_next::site::reject::<()>(crate::fasr_next::site::Site::Statement);
        return false;
    }
    // DYADIC REWORK §2.3: the verifier absorbs the ledger IT will use, at the same
    // point in the transcript as the prover. Disagreement about ANY public
    // exponent therefore diverges the challenge stream before the first sum-check,
    // rather than relying on a downstream arithmetic check to notice.
    // Version 4: `MR14` follows `SB14` and comes before P1 (11.1).
    if crate::skel::v4port::active() && crate::skel::v4drv::absorb_mr14(t).is_none() {
        return false;
    }
    let stmt_v3 = crate::stmt_v13::port_stmt_v3();
    exponent_ledger_declared_v4(
        x0_frac,
        &declared,
        stmt_v3,
        zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4,
    )
    .absorb(t);
    // The verifier's copy. In process `leaves` is the caller's public metadata;
    // out of process `verifier_boundary::verify_sound_inference` DERIVES
    // `leaves[l].silu` from `LayerStatement::silu_format`, so a mis-declared
    // nonlinearity diverges the challenge stream here rather than depending on
    // whether the two public tables differ at a bin the gather touched.
    silu_leaf_ledger(leaves).absorb(t);
    absorb_p1_v3_tail(leaves, stmt_v3, t);
    // CANONICAL SEED ORDER: `x0`, THE EMBEDDING TABLE, the unembedding, then the
    // layers. It must match `prove_model_sound`'s vector and
    // `SoundInferenceStatement::roots` exactly; the FS fingerprint gate is what
    // holds all three together.
    let mut roots: Vec<&LigeroCommitment> = vec![x0_c, tok.w_embed_c, w_unemb_c];
    for lc in views {
        for w in lc.wq.iter().chain(lc.wo).chain(lc.wk).chain(lc.wv) {
            roots.push(w);
        }
        roots.push(lc.gate);
        roots.push(lc.up);
        roots.push(lc.down);
    }
    // Version 4: the head seed holds the dims only; no port root (11.1).
    if crate::skel::v4port::active() {
        roots.clear();
    }

    let x_final_frac = declared.last().map_or(x0_frac, |d| d.x3);
    // The full-layer path: P2 of the new arguments before the head (spec 2.5).
    if crate::skel::stages().full && (leaves.is_empty() || leaves.len() != views.len()) {
        eprintln!("[SKEL] full layer refused: the leaf frac ledger is empty or has the wrong length");
        return false;
    }
    // W6 / HN6: reset any prior Mode T note, duty ledger, interface state, O_end binder stash,
    // and layer-15 root context (with an RAII drop guard so no stale root survives across proofs
    // on reused threads), and enforce pre-head 0xF6 invariants (inert at 0x04/0xF4/0xF5).
    struct Layer15CtxResetGuard;
    impl Drop for Layer15CtxResetGuard {
        fn drop(&mut self) {
            crate::skel::full_n3::reset_layer15_context();
        }
    }
    crate::skel::full_n3::clear_last_refusal();
    crate::skel::full_n3::reset_layer15_context();
    let _l15_ctx_guard = Layer15CtxResetGuard;
    crate::fasr_next::n3_slot0::mode_t::reset_verified();
    crate::skel::v4v::n3_oend_c1b::reset();
    crate::fasr_next::n3_iface::reset();
    let mode_t_sv = {
        let s = crate::skel::stmt_version();
        if s == 2 {
            crate::resident::reduce::masked_port::statement_byte()
        } else {
            s
        }
    };
    if let Err(e) = crate::fasr_next::n3_slot0::mode_t::check_hn6_pre_head(
        mode_t_sv,
        crate::resident::reduce::masked_port::clear_at_byte(mode_t_sv)
            .contains(&crate::resident::reduce::masked_port::ClearPart::HeadNorm),
        proof.head.rowscale_cert.is_some(),
        proof.head.x_final_batch.is_some(),
    ) {
        eprintln!("[V6] REFUSED {} (pre-head HN6)", e.name());
        crate::skel::full_n3::record_refusal(e.name());
        return false;
    }

    let layer15_n3_digest = if zkml_verifier::fasr_next::is_v6zk(mode_t_sv) && !views.is_empty() {
        layers.get(0).and_then(|lp| lp.n3_final.as_ref().map(|c| c.digest()))
    } else {
        None
    };
    let layer15_n3_present = layer15_n3_digest.is_some();
    if !zkml_verifier::fasr_next::is_v7zk(mode_t_sv) && proof.n3_x0.is_some() {
        let why = crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name();
        eprintln!("[V6] REFUSED {why} (unexpected n3_x0 off 0xF7)");
        crate::skel::full_n3::record_refusal(why);
        return false;
    }
    if zkml_verifier::fasr_next::is_v7zk(mode_t_sv) {
        if let Err(why) = crate::fasr_next::n3_slot0::mode_t_v2::check_v7_emb_bf16_e_hi(mode_t_sv) {
            eprintln!("[V7] REFUSED {why}");
            crate::skel::full_n3::record_refusal(why);
            return false;
        }
        if proof.n3_x0.is_none() {
            let why = crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name();
            eprintln!("[V7] REFUSED {why} (missing n3_x0 at 0xF7)");
            crate::skel::full_n3::record_refusal(why);
            return false;
        }
    }
    if zkml_verifier::fasr_next::is_v6zk(mode_t_sv) {
        if let Some(last_layer) = views.len().checked_sub(1) {
            if let Err(e) = crate::fasr_next::n3_slot0::mode_t::check_n3_final_presence(
                mode_t_sv,
                last_layer,
                views.len(),
                layer15_n3_present,
            ) {
                eprintln!("[V6] REFUSED {} (pre-head wire-0 n3_final presence)", e.name());
                crate::skel::full_n3::record_refusal(e.name());
                return false;
            }
        }
        if !crate::skel::v4port::active() || !crate::skel::v4drv::installed() {
            let why = crate::skel::full_n3::NAME_N3_V4DRV_REQUIRED;
            eprintln!("[V6] REFUSED {why}");
            crate::skel::full_n3::record_refusal(why);
            return false;
        }
        if zkml_verifier::fasr_next::is_v7zk(mode_t_sv) {
            for l in 0..views.len() {
                match crate::skel::v4v::n3_oend_c1b::layer_main_root_from_v4drv(l as u32) {
                    Ok(Some(root)) => {
                        crate::skel::full_n3::note_layer_main_root(
                            mode_t_sv,
                            l as u16,
                            views.len() as u16,
                            root,
                        );
                    }
                    Ok(None) => {}
                    Err(why) => {
                        eprintln!("[V7] REFUSED {why} (pre-head C2P_MAIN({l}) root)");
                        crate::skel::full_n3::record_refusal(&why);
                        return false;
                    }
                }
            }
        } else if let Some(last_layer) = views.len().checked_sub(1) {
            match crate::skel::v4v::n3_oend_c1b::layer_main_root_from_v4drv(last_layer as u32) {
                Ok(Some(root)) => {
                    crate::skel::full_n3::note_layer15_main_root(
                        mode_t_sv,
                        last_layer as u16,
                        views.len() as u16,
                        root,
                    );
                }
                Ok(None) => {}
                Err(why) => {
                    eprintln!("[V6] REFUSED {why} (pre-head C2P_MAIN root)");
                    crate::skel::full_n3::record_refusal(&why);
                    return false;
                }
            }
        }
    }
    // Semantic wire-tag gate (CC-22): enforce tag 3 (`Masked2Limb`) at 0xF7 and tag 2
    // (`Masked`) at 0xF6/0xF5-masked after pre-head HN6/ModeT screens and before BR14/head.
    if let Some(range) = proof.rowscale_range.as_ref() {
        let stmt_b = crate::resident::reduce::masked_port::statement_byte();
        let stmt_eff = if stmt_b != 0 { stmt_b } else { crate::skel::stmt_version() };
        if let Err(why) = check_rowscale_range_arm(stmt_eff, range) {
            crate::skel::full_n3::record_refusal(why);
            return false;
        }
    }
    let _n3_head_guard =
        crate::skel::v4v::head_p4_c1b::LiveN3Slot0Guard::set_with_digest(layer15_n3_present, layer15_n3_digest);
    crate::skel::v4port::absorb_br14(t);
    if let Err(why) = crate::skel::v4port::absorb_rs14(t, views.len(), 1usize << adims.n_s_vars, final_rf, attn_r, mlp_rf) {
        eprintln!("[V4] REFUSED: {}: {why}", crate::skel::v4v::NAME_RS_SHAPE);
        return false;
    }
    if crate::skel::stages().full && !skel_full_p2(views, adims, ldims, attn_r, final_rf, mlp_rf, t) {
        return false;
    }
    // Debug check only: the same slices RS14 was built from; not a second defence.
    debug_assert!(
        !crate::skel::v4port::active()
            || !crate::skel::v4drv::installed()
            || crate::skel::v4drv::check_rs14_operands(final_rf, attn_r, mlp_rf).is_some()
    );
    if crate::skel::stages().full {
        crate::skel::full::mark_head();
    }
    let _b4_tok_guard = V6TokenizerDigestGuard::for_head(
        crate::resident::reduce::masked_port::statement_byte(),
        hdims.n_vocab_vars,
    );
    let head = crate::profile::timed("verify.head", || {
        verify_resident_head_sound(
            pcs, hdims, &roots, w_unemb_c, final_rf, rowscale, x_final_frac, tok.w_unemb_frac,
            // The private arm absorbs NOTHING here, not even the domain tag ,
            // see `absorb_token_ids`.
            tok.ids.unwrap_or(&[]),
            tok.out, logits_value,
            &proof.head, t,
        )
    });
    drop(_b4_tok_guard);
    let _b5_head_x_hand = crate::skel::v4v::head_p4_c1b::take_head_x_hand();
    let mut claim = match head {
        Some((_, c)) => c,
        None => {
            if crate::skel::stages().full {
                crate::skel::full::port_refused(None, "the port head");
            }
            return false;
        }
    };
    if layers.len() != views.len() {
        return false;
    }
    for (idx, l) in (0..views.len()).rev().enumerate() {
        // PARENT KEY (see `verify.exponents` above): brackets one whole layer of
        // the reduction, INCLUDING its `vfy.spill_decode` fetch. Its children ,
        // `verify.layer.mlp` / `verify.layer.attn` in `resident::layer_sound` ,
        // split it further. None of the three is a leaf.
        let next = crate::profile::timed("verify.layer", || {
            let lc = &views[l];
            // ONE LAYER AT A TIME, dropped at the end of the iteration. `idx` walks
            // the WIRE order forwards while `l` walks the model backwards, which is
            // what makes the streamed source sequential here.
            let lp = crate::profile::timed("vfy.layer_fetch", || layers.get(idx))?;
            // W1/W2/W4/Step C: enforce Mode T presence per layer (`X3` in `n3_final`, `X2` in `n3_x2`).
            if let Err(e) = crate::fasr_next::n3_slot0::mode_t::check_n3_final_presence(
                mode_t_sv,
                l,
                views.len(),
                lp.n3_final.is_some(),
            ) {
                eprintln!("[V6] REFUSED {} (layer {l} n3_final)", e.name());
                crate::skel::full_n3::record_refusal(e.name());
                return None;
            }
            if let Err(e) = crate::fasr_next::n3_slot0::mode_t::check_n3_x2_presence(
                mode_t_sv,
                l,
                views.len(),
                lp.n3_x2.is_some(),
            ) {
                eprintln!("[V7] REFUSED {} (layer {l} n3_x2)", e.name());
                crate::skel::full_n3::record_refusal(e.name());
                return None;
            }
            // The full-layer path: layer `l`'s new arguments act from here (V-M3).
            if crate::skel::stages().full {
                crate::skel::full::v_layer(l)?;
            }
            crate::skel::v4port::set_layer(l);
            let dc = &lc.declared;
            let pubp = crate::resident::attn::sound::public_params_from_parts(
                lc.constants,
                adims,
                &attn_r[l],
                dc.x,
                dc.n1,
                dc.v_pre,
                dc.attn,
                dc.avn,
                dc.rope_out,
                &dc.num,
            )
            .with_rowscale(rowscale.map(|rs| rs.at(crate::committed_rowscale::slot_attn(l))))
            // DERIVED FROM THE STATEMENT, via the two commitments this auditor
            // was already handed: `x0_c.hide` and the weight class: and never
            // off the proof or the environment. The prover twin reads the same
            // disjunction off its own `HidingPolicy`. See
            // `logup_ftree_verify::multiplicity_hides` for what it governs and
            // why both bits count.
            .with_private_run(x0_c.hide || lc.wq[0].hide)
            .with_hide_activations(hide_acts);
            let attn_c = AttnCommitments { wq: lc.wq, wo: lc.wo, wk: lc.wk, wv: lc.wv };
            // S4-05 seam (S4_W0): the B5 hand goes to the LAST layer only (layer 15 at 1x4096x16).
            let head_x = if l + 1 == views.len() { _b5_head_x_hand.as_ref() } else { None };
            layer::verify_layer_sound_with_head_x(
                pcs,
                (lc.gate, lc.up, lc.down),
                &attn_c,
                &pubp,
                &mlp_rf[l],
                lc.table,
                dc.xc,
                dc.x3,
                ldims,
                &claim,
                t,
                &lp,
                silu_specs[l],
                head_x,
            )
        });
        claim = match next {
            Some(c) => c,
            None => {
                if crate::skel::stages().full {
                    crate::skel::full::port_refused(Some(l), "the port's layer reduction");
                }
                return false;
            }
        };
    }

    if zkml_verifier::fasr_next::is_v6zk(mode_t_sv) {
        if let Some(last_layer) = views.len().checked_sub(1) {
            let expected_main15_root = match crate::skel::full_n3::layer15_main_root() {
                Some(r) if r != [0u8; 32] => r,
                _ => {
                    let why = crate::fasr_next::n3_slot0::N3Name::ModeTNote.name();
                    eprintln!("[V6] REFUSED {why} (missing C2P_MAIN(L-1) root for Mode T check)");
                    crate::skel::full_n3::record_refusal(why);
                    return false;
                }
            };
            if let Err(e) = crate::fasr_next::n3_slot0::mode_t::check_oend_note_present(
                mode_t_sv,
                last_layer as u16,
                expected_main15_root,
            ) {
                let why = e.name();
                eprintln!("[V6] REFUSED {why} (pre-O_end Mode T note/root check)");
                crate::skel::full_n3::record_refusal(why);
                return false;
            }
        }
    }
    // ---- THE ROW-SCALE COMMITMENT, DISCHARGED ONCE ------------------------
    //
    // `2L+2` claims: one per RMSNorm site plus the head's `final_rf[out.pos]`
    //: all on the SAME committed concatenation, at `2L+2` different points.
    // `verify_batch_claims` is exactly that reduction and it already existed, so
    // the arm costs one sum-check and ONE Ligero opening for the whole model
    // instead of `2L+1` openings (which would also blow `K_MAX_OPENINGS` and
    // re-open the very channel the pad closes).
    //
    // HERE and not per layer, because the claims are raised as the reverse chain
    // walks and the batch has to see all of them. Both sides run it at the same
    // point in the stream, after the last layer and before the `x0` opening.
    if let (Some(c), Some(rs)) = (rowscale_c.as_ref(), rowscale) {
        // ---- THE RANGE ARGUMENT, FIRST -------------------------------------
        //
        // Before the batch, because its witness-side tie is one more claim on the
        // same commitment and the batch has to see it. After every site, because
        // its `α` must be squeezed downstream of the root absorbs: nothing the
        // verifier is handed is used before it is bound.
        let Some(range) = proof.rowscale_range.as_ref() else { return false };
        if !crate::profile::timed("verify.rowscale_range", || {
            crate::committed_rowscale::verify_rowscale_range_arm(pcs, &rs, t, range)
        }) {
            return false;
        }
        let claims = rowscale_sink.borrow();

        if claims.len() != rowscale_batch_claims(views.len(), tok.out.len(), crate::resident::reduce::masked_port::statement_byte()) {
            return false;
        }
        if !claims.is_empty() {
            let nv = rs.n_vars();
            let Some(bc) = proof.rowscale_batch.as_ref() else { return false };
            let Some(open) = proof.rowscale_open.as_ref() else { return false };
            let saved_layer = crate::skel::v4port::take_layer();
            let joined = crate::profile::timed("verify.rowscale", || {
                crate::resident::reduce::verify_batch_claims_at("rowscale_batch", nv, &claims, t, bc)
            });
            crate::skel::v4port::restore_layer(saved_layer);
            let Some(joined) = joined else {
                return crate::skel::v4port::named::<()>("row scales: the claim batch refused").is_some();
            };
            if !crate::profile::timed("verify.rowscale", || {
                use crate::skel::v4port::{open_joined, Joined};
                open_joined(pcs, Joined::RowScale, c, &joined.point, joined.value, open, nv, t)
            }) {
                return false;
            }
        }
    }
    // The chain must land on the claim the prover opened, and that opening must
    // verify against the COMMITTED embedding.
    if claim.point != proof.x0_claim.point || claim.value != proof.x0_claim.value {
        return crate::skel::v4port::named::<()>("x0 claim differs from the chain's claim").is_some();
    }
    let nv = hdims.n_s_vars + hdims.n_model_vars;
    if !crate::profile::timed("verify.x0_open", || {
        verify_x0_open(pcs, x0_c, &claim, &proof.x0_open, nv, t)
    }) {
        return false;
    }
    // **…AND `x0` IS THE EMBEDDING OF THE DECLARED PROMPT.** Until this line the
    // chain landed on a committed `S × d_model` matrix and stopped, so an
    // accepted proof named no input. LAST rather than first because the gather is
    // driven by the claim the chain produces, and the transcript order is the
    // protocol: prover and verifier run it at the same point in the stream.
    // **THE ARM IS THE STATEMENT'S, NOT THE PROOF'S.** A prover cannot answer a
    // public-prompt statement with the (strictly weaker) existential, nor a
    // private-prompt statement with a gather that names ids the statement does
    // not carry: the pair must agree, and a mismatch is refused here before
    // either argument runs.
    let gathered = crate::profile::timed("verify.embed_gather", || {
        match (tok.ids, &proof.embed_gather) {
            (Some(ids), g @ crate::embed_scatter::EmbedGatherProof::Public { .. }) => {
                crate::embed_scatter::verify_embed_gather(
                    pcs,
                    tok.w_embed_c,
                    ids,
                    hdims.n_s_vars,
                    hdims.n_model_vars,
                    hdims.n_vocab_vars,
                    &claim,
                    t,
                    g,
                )
            }
            (None, crate::embed_scatter::EmbedGatherProof::Private(m, suffix)) => {
                // **THE SUFFIX TIE'S ARM SCREEN, BOTH DIRECTIONS, BY THE
                // STATEMENT.** A window with a public run (`prompt_len < S`) has
                // its fed response and pad tied by nothing else on this arm: a
                // missing tie would be `R` unrelated argmax facts sold as a
                // continuation, the refusal `shape_ok` and the head used to make
                // by name. A full window has no public run, so a tie there is
                // structure nobody asked for and is refused as such (the fused
                // arm's rule). Here and not in `shape_ok`: the statement cannot
                // see the proof, and this is the body both the in-process path
                // and the auditor's boundary reach.
                if suffix.is_some() != (tok.out.prompt_len < 1usize << hdims.n_s_vars) {
                    return false;
                }
                // The membership over the WHOLE window first, byte for byte the
                // v29 argument; then the tie on the public run, on the same
                // transcript, as the prover ran them.
                crate::embed_scatter::verify_embed_membership(
                    pcs,
                    x0_c,
                    tok.w_embed_c,
                    hdims.n_s_vars,
                    hdims.n_model_vars,
                    hdims.n_vocab_vars,
                    // The `X0` class bit, read off the commitment the auditor
                    // BUILT from `SoundInferenceStatement::hiding`: the same
                    // place `LigeroPcs::verify_ext` derives every pad width from.
                    x0_c.hide,
                    t,
                    m,
                ) && suffix.as_ref().is_none_or(|st| {
                    crate::embed_scatter::verify_embed_suffix(
                        pcs,
                        x0_c,
                        tok.w_embed_c,
                        hdims.n_s_vars,
                        hdims.n_model_vars,
                        hdims.n_vocab_vars,
                        tok.out.prompt_len,
                        &tok.out.response,
                        t,
                        st,
                    )
                })
            }
            _ => false,
        }
    });
    if !gathered {
        return false;
    }
    // Step C (`0xF7` only): verify direct Oracle-6 `x0(gather)` Mode T v2 certificate against the
    // `O_end` boundary commitment root and stash it for `n3_oend_c1b::bind_oend` before `v4drv::end`.
    if zkml_verifier::fasr_next::is_v7zk(mode_t_sv) {
        let bnd_root = if crate::skel::v4drv::installed() {
            match crate::skel::v4drv::with(|v| Ok(v.boundary_record().root)) {
                Some(r) if r != [0u8; 32] => r,
                _ => {
                    let why = crate::fasr_next::n3_slot0::N3Name::Root.name();
                    eprintln!("[V7] REFUSED {why} (missing boundary root for x0 Mode T v2)");
                    crate::skel::full_n3::record_refusal(why);
                    return false;
                }
            }
        } else {
            x0_c.root
        };
        let x0_st = crate::fasr_next::n3_slot0::mode_t_v2::N3X0Stmt {
            byte: mode_t_sv,
            slot: crate::fasr_next::n3_slot0::mode_t_v2::X0_LOGICAL_SLOT,
            ns: hdims.n_s_vars,
            nd: hdims.n_model_vars,
            root: bnd_root,
        };
        if crate::skel::full_n3::verify_live_x0(&x0_st, proof.n3_x0.as_ref(), t).is_none() {
            return false;
        }
    }
    // Version 4: the port's claims and `O_end` close the proof (11.4 (f), (g)).
    !crate::skel::v4port::active() || crate::skel::v4drv::end(t).is_some()
}

pub fn verify_x0_open(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    claim: &EvalClaim<E>,
    x0_open: &LigeroProofExt,
    nv: usize,
    t: &mut Transcript,
) -> bool {
    if crate::resident::reduce::masked_port::p7_unified() {
        return crate::skel::v4port::open_p7_x0(x0_c, &claim.point, claim.value, x0_open, nv);
    }
    crate::skel::v4port::open(
        pcs,
        crate::skel::v4port::Site::X0,
        x0_c,
        &claim.point,
        claim.value,
        x0_open,
        nv,
        t,
    )
}

/// CC-38 downstream gate (S4_WA, `S4-05`): at exact `0xF6` the declared list must be EMPTY (a listed frac is
/// refused by name, `NAME_ROWSCALE_FRACS`) because `RowScaleRef` then reads the F-1 constant vector
/// [`rowscale_fracs_used`] instead of the wire list. The old refusal `NAME_ROWSCALE_NOT_WIRED` is replaced by
/// that vector, and its failing control is the empty-list panic of `RowScaleRef::push` in the test below. Every
/// other byte returns `Ok(())` and reads nothing (the legacy arm pinned the arity there).
fn rowscale_ref_gate(stmt: u8, fracs: &[u32], n_slots: usize) -> Result<(), &'static str> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        let _ = n_slots;
        return crate::fasr_next::v6_guards::check_rowscale_fracs_empty(stmt, fracs).map_err(|e| e.name);
    }
    crate::fasr_next::v6_guards::check_rowscale_ref_wired(stmt, fracs.len(), n_slots).map_err(|e| e.name)
}

/// The row-scale fracs `RowScaleRef` reads: at exact `0xF6` the F-1 constant `FRAC_ROWSCALE` for each of the
/// `2L+1` slots (`zkml_verifier::frac_table_v6`, never the wire); at every other byte the declared list.
fn rowscale_fracs_used(stmt: u8, declared: &[u32], n_slots: usize) -> Vec<u32> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        return vec![zkml_verifier::frac_table_v6::FRAC_ROWSCALE; n_slots];
    }
    declared.to_vec()
}

/// The `RowScales.declared` value of the validator: at exact `0xF6` always `Some(F-1 constants)` (also with
/// the empty wire list); at every other byte `Some(wire list)` when it is not empty, else `None` (unchanged).
fn rowscale_declared_arm<'a>(stmt: u8, wire: &'a [u32], consts: &'a [u32]) -> Option<&'a [u32]> {
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Some(consts);
    }
    (!wire.is_empty()).then_some(wire)
}

/// What the committed row-scale arm does with `proof.rowscale_fracs` (CC-38, exact `0xF6` hook).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowscaleFracsArm {
    /// The list is acceptable here (the legacy count matches, or it is empty at `0xF6`).
    Accept,
    /// Legacy refusal: the count differs from `n_slots` (every byte but `0xF6`).
    RefuseLegacy,
    /// `0xF6` refusal by name: the list is not empty (`v6_guards::check_rowscale_fracs_empty`).
    RefuseV6(&'static str),
}

/// The key as a parameter, so the tests can run the failing controls of T-MX94-1.
fn rowscale_fracs_arm_core(
    applies: &dyn Fn(u8) -> bool,
    stmt: u8,
    fracs: &[u32],
    n_slots: usize,
) -> RowscaleFracsArm {
    if applies(stmt) {
        // At 0xF6 the legacy `len == n_slots` check CONTRADICTS the empty list and is skipped.
        return match crate::fasr_next::v6_guards::check_rowscale_fracs_empty(stmt, fracs) {
            Ok(()) => RowscaleFracsArm::Accept,
            Err(e) => RowscaleFracsArm::RefuseV6(e.name),
        };
    }
    if fracs.len() != n_slots {
        return RowscaleFracsArm::RefuseLegacy;
    }
    RowscaleFracsArm::Accept
}

/// CC-38: exact `0xF6` replaces the `len == n_slots` check by the empty-list guard; every other
/// byte keeps the count check unchanged.
fn rowscale_fracs_arm(stmt: u8, fracs: &[u32], n_slots: usize) -> RowscaleFracsArm {
    rowscale_fracs_arm_core(&zkml_verifier::fasr_next::is_v6zk, stmt, fracs, n_slots)
}

/// B4: RAII guard that binds the registered v6 tokenizer digest (`TOKENIZER_DIGEST_OF_RECORD`)
/// for the active `0xF6` head screen when `n_vocab_vars == 17` and no explicit override is set,
/// restoring the prior thread-local value on drop. Inert at all other 255 statement bytes.
pub(crate) struct V6TokenizerDigestGuard(Option<[u8; 32]>);

impl V6TokenizerDigestGuard {
    pub(crate) fn for_head(stmt: u8, n_vocab_vars: usize) -> Self {
        let prev = crate::resident::head::sound::v6zk_tokenizer_digest();
        if prev.is_none()
            && n_vocab_vars == zkml_verifier::registration_v4::v6zk::N_VOCAB_VARS_V6
            && zkml_verifier::fasr_next::is_v6zk(stmt)
        {
            crate::resident::head::sound::set_v6zk_tokenizer_digest(Some(
                zkml_verifier::registration_v4::v6zk::TOKENIZER_DIGEST_OF_RECORD,
            ));
        }
        V6TokenizerDigestGuard(prev)
    }
}

impl Drop for V6TokenizerDigestGuard {
    fn drop(&mut self) {
        crate::resident::head::sound::set_v6zk_tokenizer_digest(self.0);
    }
}
