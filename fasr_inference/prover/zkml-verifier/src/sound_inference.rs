pub use crate::{Fe, Fe2, Root};

pub const MIN_PCS_QUERIES: usize = 342;

/// Name of the version-4 pin on the header `pcs_queries` (FSAUDIT, B5-lite).
pub const NAME_PCS_QUERIES_V4: &str = "pcs_queries is not the value statement version 4 fixes";

/// Version 4 has no port Ligero opening, so `pcs_queries` is spent nowhere.
/// No proof-of-work or grinding input enters the transcript or query sizing.
/// A `>=` floor would leave the file malleable: only MIN_PCS_QUERIES is legal.
pub fn pcs_queries_ok_at(stmt_version: u8, pcs_queries: usize) -> Result<(), &'static str> {
    if crate::fasr_next::base_version(stmt_version) >= crate::statement_v14::STMT_V14 && pcs_queries != MIN_PCS_QUERIES {
        return Err(NAME_PCS_QUERIES_V4);
    }
    Ok(())
}

/// F-1 (CC-51, CC-53): at exactly statement byte `0xF6` every frac of the in-file statement
/// (`x0_frac`, `w_unemb_frac`, every layer's `LeafFracs`) must be the fixed F-1 table value.
/// Any weight-derived (fitted) value is refused by `ew_guard::NAME_FRAC_OVERRIDE`. At `0x04`,
/// `0xF4`, `0xF5` and every other byte this returns `Ok` and reads nothing (inert).
pub fn f1_fracs_ok_at(stmt_version: u8, s: &SoundInferenceStatement) -> Result<(), String> {
    if !crate::ew_guard::applies(stmt_version) {
        return Ok(());
    }
    crate::ew_guard::check_x0_frac(stmt_version, s.x0_frac)?;
    crate::ew_guard::check_unemb_frac(stmt_version, s.w_unemb_frac)?;
    for (l, layer) in s.layers.iter().enumerate() {
        crate::ew_guard::check_layer_leaves(
            stmt_version,
            l,
            &layer.leaves,
            s.dims.n_q_heads,
            s.dims.n_kv_heads,
        )?;
    }
    Ok(())
}

pub const SOUND_INFERENCE_LABEL: &[u8] = b"zkml/sound-inference/v1";

pub const MAX_LOG2_DIM: usize = 24;

/// Shapes, as `log2` variable counts: the same convention the prover crate uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Dims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

/// Which RoPE tables the layers must have used. The tables themselves are
/// DERIVED from this, never carried.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RopeStatement {
    pub n_seq_vars: usize,
    pub n_dim_vars: usize,
    pub q_base: usize,
    pub theta_base: f64,
    /// `Some((factor, low_freq_factor, high_freq_factor, original_max_position))`
    /// for the Llama-3.x frequency remap; `None` for plain RoPE.
    pub llama3_scaling: Option<(f64, f64, f64, usize)>,

    pub table_format: u8,
}

/// The exponents of one layer's PUBLIC WEIGHTS, read off their format.
///
/// (I): these describe the model, which both parties are assumed to know. They
/// are the ground truth `validate_exponent_rows` recomputes the DECLARED
/// exponents against, so getting them from the prover would make that validation
/// circular: an auditor must read them off its own copy of the weights.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LeafFracs {
    pub wq: Vec<u32>,
    pub wo: Vec<u32>,
    pub wk: Vec<u32>,
    pub wv: Vec<u32>,
    pub gate: u32,
    pub up: u32,
    pub down: u32,
}

/// The exponents the PROVER declares for one layer's intermediate buffers.
///
/// (I) once validated: every field here is recomputed by
/// `resident::model::sound::validate_exponent_rows` from [`LeafFracs`], the row
/// scales and the dims, by EQUALITY: except `mlp.h` and `layer.x3`, which are
/// bounds. Absorbed into the transcript as a ledger before the first challenge,
/// so a disagreement diverges Fiat-Shamir rather than being caught downstream.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DeclaredFracs {
    pub x: u32,
    pub n1: u32,
    pub v_pre: u32,
    pub rope_out: u32,
    pub attn: u32,

    pub avn: Option<u32>,
    pub num: Vec<u32>,
    pub xc: u32,
    /// `(normed_frac, normed_op_frac)` of the input operand edge; `None` when off.
    pub normed_edge: Option<(u32, u32)>,
    pub gate: u32,
    pub h: u32,
    pub h_op: u32,
    pub h_s: u32,
    pub h_op_block: usize,
    pub out: u32,
    pub x3: u32,
}

pub const SILU_FORMAT_FP8: u8 = 0;
/// The public SiLU table with **bf16** outputs (`ZKML_SILU_BF16`). Value of
/// [`LayerStatement::silu_format`].
pub const SILU_FORMAT_BF16: u8 = 1;

/// How the SiLU gather bins its input. Two public integers; this is the DATA the
/// `&dyn Fn(B) -> B` closure closed over, and replacing the closure with it is
/// what lets the SiLU statement cross a wire at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SiluIndex {
    pub gate_frac: u32,
    /// The input operand edge's per-tensor scale shift; `0` when the edge is off.
    /// Validated as `mlp.normed - mlp.normed_op` by the exponent validator.
    pub gate_shift: i64,
}

/// Every committed weight of one layer, as Merkle roots.
///
/// This is the whole of what the verifier read out of `LayerCommitted`: the
/// prover crate's type additionally owns a `LigeroProverState` (the full encoded
/// codeword AND the message, i.e. the weights) and a `DeviceResident` GPU handle
/// per weight. Neither is nameable here.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LayerRoots {
    pub wq: Vec<Root>,
    pub wo: Vec<Root>,
    pub wk: Vec<Root>,
    pub wv: Vec<Root>,
    pub gate: Root,
    pub up: Root,
    pub down: Root,
}

/// The public statement about one layer.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct LayerStatement {
    pub roots: LayerRoots,
    pub declared: DeclaredFracs,
    pub leaves: LeafFracs,

    pub mlp_table_inputs: Vec<Fe>,
    pub mlp_table_outputs: Vec<Fe>,

    pub silu_format: u8,
    pub silu_index: SiluIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HidingPolicy(pub u8);

impl HidingPolicy {

    pub const OPEN: Self = HidingPolicy(0);
    /// Every weight commitment hides: the per-layer projections, the MLP triple,
    /// the embedding table and the unembedding. All of them or none: a
    /// half-hidden checkpoint pins the half that is recognisable.
    pub const WEIGHTS: u8 = 1 << 0;
    /// The input embedding `x0` hides.
    ///
    /// **Since wire v19 this bit governs a SECOND commitment**, and deliberately
    /// rather than by omission: the private-prompt membership argument's
    /// MULTIPLICITY column (`FTreeVirtualProof::m_comm`). That column has one
    /// entry per vocabulary row and exactly `2^n_s_vars` non-zeros, so revealing
    /// it publishes the prompt's token MULTISET: the same fact `x0` carries, at
    /// a coarser resolution. It is therefore the same class, not a new one, and
    /// `zkml_reduction::embed_scatter::multiplicity_hides` is the one function
    /// both sides derive it through.
    ///
    /// It is NOT a counter-example to "there is no activation bit" below: the
    /// column's pad width is derivable from the statement's shape
    /// (`n_vocab_vars`, `pcs_queries`) exactly as `x0`'s is, which is the
    /// property that paragraph says the intermediate commitments lack.
    pub const X0: u8 = 1 << 1;

    pub const ACTIVATIONS: u8 = 1 << 2;
    const DEFINED: u8 = Self::WEIGHTS | Self::X0 | Self::ACTIVATIONS;

    pub fn new(weights: bool, x0: bool) -> Self {
        HidingPolicy(
            if weights { Self::WEIGHTS } else { 0 } | if x0 { Self::X0 } else { 0 },
        )
    }
    pub fn weights(&self) -> bool {
        self.0 & Self::WEIGHTS != 0
    }
    pub fn x0(&self) -> bool {
        self.0 & Self::X0 != 0
    }
    pub fn activations(&self) -> bool {
        self.0 & Self::ACTIVATIONS != 0
    }
    /// `self` with [`Self::ACTIVATIONS`] set to `on`.
    pub fn with_activations(self, on: bool) -> Self {
        HidingPolicy(if on { self.0 | Self::ACTIVATIONS } else { self.0 & !Self::ACTIVATIONS })
    }
    /// No undefined bits. Checked by [`SoundInferenceStatement::shape_ok`]: a bit
    /// this build does not know about is a promise it cannot keep, so it is
    /// refused rather than masked off: the same policy as `silu_format`'s
    /// unknown discriminant, and for the same reason.
    pub fn well_formed(&self) -> bool {
        self.0 & !Self::DEFINED == 0
            // the activation class is a conjunction with the run's privacy
            && (!self.activations() || self.weights() || self.x0())
    }
}

/// **The public statement of one sound resident inference proof.**
///
/// Constructed by the prover crate
/// (`zkml_proto::verifier_boundary::statement_of`) and consumed by
/// `zkml_proto::verifier_boundary::verify_sound_inference`. Nothing in it can
/// hold a handle; that is the point.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SoundInferenceStatement {
    /// The Ligero soundness parameter. (X-flavoured (I): see the module docs: an
    /// auditor must supply its own rather than accept the prover's.)
    pub pcs_queries: usize,

    pub hiding: HidingPolicy,
    // NO `transcript_label`. The domain-separation label is the protocol constant
    // [`SOUND_INFERENCE_LABEL`], derived rather than declared: it was the last
    // UNCHECKED field and a Fiat-Shamir grinding handle. See that constant.
    pub dims: Dims,
    pub rope: RopeStatement,
    /// Commitment to the token embedding the chain must land on, and its exponent.
    pub x0_root: Root,
    pub x0_frac: u32,
    /// Commitment to the unembedding matrix, and its LEAF EXPONENT.
    ///
    /// `w_unemb_frac` is an (I) trust boundary of exactly the [`LeafFracs`] kind
    ///: format metadata *about* the committed weights, which the auditor reads
    /// off its own copy: and it is the one DECLARED term of the revealed logits
    /// row's frac (`resident::head::sound::decoded_row`). Fail-closed in both
    /// directions: over-declared, every decoded mantissa is uniformly larger and
    /// the ORDER is unchanged until the budget refuses; under-declared, the row
    /// does not decode as integers and the head refuses.
    pub w_unemb_root: Root,
    pub w_unemb_frac: u32,

    pub w_embed_root: Root,

    pub token_ids: Option<Vec<u32>>,
    /// **THE PROMPT LENGTH**, and therefore WHERE THE RESPONSE STARTS: the first
    /// claimed position is `prompt_len - 1`, the row whose logits predict the
    /// first generated token. `1 <= prompt_len <= 2^n_s_vars`.
    ///
    /// `prompt_len = 2^n_s_vars` with a one-token [`Self::response`] is the
    /// single-position claim this statement carried before the whole-response
    /// increment, exactly.
    ///
    /// It is SPENT, not decoration: `resident::head::sound::OutputClaim::pos`
    /// DERIVES every claimed position from it, those positions build the
    /// batched tie's public weight polynomial, and they index the row scales the
    /// revealed rows are decoded with. A wrong `prompt_len` is a different
    /// transcript and a different `q`.
    ///
    /// Under `private-prompt` (`token_ids == None`) a value below `2^n_s_vars`
    /// needs the SUFFIX TIE in the proof: see [`Self::response`]: and then
    /// publishes the exact prompt length.
    pub prompt_len: u32,

    pub response: Vec<u32>,

    pub eos_ids: Vec<u32>,

    pub logits_value: Fe2,
    /// In LAYER order (layer 0 first). The reduction runs it in reverse.
    pub layers: Vec<LayerStatement>,
}

impl SoundInferenceStatement {

    fn dims_within_ceiling(&self) -> bool {
        let d = &self.dims;
        d.n_s_vars <= MAX_LOG2_DIM
            && d.n_model_vars <= MAX_LOG2_DIM
            && d.n_ff_vars <= MAX_LOG2_DIM
            && d.n_dim_vars <= MAX_LOG2_DIM
            && d.n_vocab_vars <= MAX_LOG2_DIM
            && self.rope.n_seq_vars <= MAX_LOG2_DIM
            && self.rope.n_dim_vars <= MAX_LOG2_DIM
            // The tables are 2^(n_seq_vars + n_dim_vars) elements EACH, so the
            // per-field ceilings do not bound them on their own.
            && self.rope.n_seq_vars + self.rope.n_dim_vars <= MAX_LOG2_DIM
    }

    pub fn shape_ok(&self) -> bool {
        let d = &self.dims;

        if self.pcs_queries < MIN_PCS_QUERIES {
            return false;
        }
        // AN UNDEFINED HIDING BIT IS REFUSED, NOT MASKED OFF. A bit this build
        // does not implement is a pad an auditor would not derive and a prover
        // might have drawn, i.e. a `v.len()` disagreement dressed up as a
        // forward-compatible byte. Same policy as `silu_format`'s unknown
        // discriminant. The two DEFINED bits are re-priced per commitment, where
        // `n_vars` is known: `zkml_reduction::hash_pcs::hiding_is_a_promise_here`.
        if !self.hiding.well_formed() {
            return false;
        }

        if !self.dims_within_ceiling() {
            return false;
        }

        if self.rope.n_seq_vars != d.n_s_vars
            || self.rope.n_dim_vars != d.n_dim_vars
            || self.rope.q_base != 0
            || d.n_dim_vars == 0
            || d.n_dim_vars % 2 != 0
            || 2 * d.n_s_vars > MAX_LOG2_DIM
        {
            return false;
        }

        if self.rope.table_format > 3 {
            return false;
        }

        if self.layers.is_empty() {
            return false;
        }
        // **A FLOOR UNDER `n_s_vars`, AND IT IS LOAD-BEARING FOR THE PRIVATE ARM.**
        // It is what makes "no token ids" unambiguous everywhere downstream: a
        // public prompt has `2^n_s_vars >= 2` of them, so the EMPTY slice
        // `resident::head::sound::absorb_token_ids` reads as the private arm cannot
        // occur on the public one. The membership argument's other two arities
        // (`n_model_vars`, `n_vocab_vars`) are refused by
        // `embed_scatter::verify_embed_membership` itself and are NOT floored
        // here, because `minimal_boundary_statement` is a legitimate `shape_ok`
        // fixture at zero and this screen is not the place to retire it.
        if d.n_s_vars < 1 {
            return false;
        }
        // **THE TOKEN SCREEN, AND IT IS A TOTALITY GUARD BEFORE IT IS ANYTHING
        // ELSE.** `embed_scatter::public_onehot_eval` ASSERTS both of these
        // (`ids length`, `token id {tok} out of vocab`): it was written for the
        // training path, where the ids come from a caller. Out of process they
        // come from a hostile file, and an assert is a crash, not a refusal.
        // Both shifts are safe here because `dims_within_ceiling` has already
        // run. A `usize` cast of a `u32` cannot lose bits on any supported
        // target, and `n_vocab_vars <= MAX_LOG2_DIM = 24` keeps the comparison
        // inside `u32`.
        match &self.token_ids {
            Some(ids) => {
                if ids.len() != 1usize << d.n_s_vars
                    || ids.iter().any(|&t| (t as usize) >= 1usize << d.n_vocab_vars)
                {
                    return false;
                }
            }
            // **THE PRIVATE ARM IS FAIL-CLOSED HERE, AND THIS IS THE ONLY PLACE
            // IT CAN BE.** A statement that declines to name the prompt but whose
            // `x0` commitment is RECOGNISABLE has published the prompt to anyone
            // willing to guess it and check: that is exactly how
            // `ModelExpectation::check` pins a run today. So `token_ids: None`
            // without `hiding.x0` is not a weaker statement, it is a misleading
            // one, and it is refused before any arithmetic.
            None => {
                if !self.hiding.x0() {
                    return false;
                }
            }
        }

        let s_len = 1usize << d.n_s_vars;
        if self.prompt_len < 1
            || (self.prompt_len as usize) > s_len
            || self.response.is_empty()
            || (self.prompt_len as usize) - 1 + self.response.len() > s_len
            || self.response.iter().any(|&t| (t as usize) >= 1usize << d.n_vocab_vars)
            || self.eos_ids.iter().any(|&t| (t as usize) >= 1usize << d.n_vocab_vars)
            // **THE EOS SET IS CANONICAL OR IT IS MALFORMED.** It was the one
            // vector in this statement with no arity pin and no order: every
            // entry was bounded, the LENGTH was not, and `[2,1]`, `[1,2]` and
            // `[1,1,2]` were three spellings of one rule that
            // `ModelExpectation`'s `!=` reads as three different auditor
            // parameters. STRICTLY INCREASING is both pins at once ,
            // duplicate-free, order-free, and bounded by the vocabulary because
            // there are only that many distinct ids below it. Both producers
            // canonicalise, so this refuses only sets no honest producer writes.
            // Duplicated in `resident::head::sound::OutputClaim::in_range`, the
            // body both the in-process path and the boundary reach.
            || self.eos_ids.len() > 1usize << d.n_vocab_vars
            || self.eos_ids.windows(2).any(|w| w[0] >= w[1])
        {
            return false;
        }

        let fills = (self.prompt_len as usize) - 1 + self.response.len() == s_len;
        let last = *self.response.last().expect("non-empty, checked above");
        if !fills && !self.eos_ids.contains(&last) {
            return false;
        }

        self.layers.iter().all(|l| {
            // The nonlinearity selector: an unknown discriminant is REFUSED. A
            // decoder that defaulted to fp8 would silently verify a bf16 run
            // against the wrong derived table: the exact shape of the `un_rope`
            // mutation that `verifier_boundary` found by mutation testing.
            (l.silu_format == SILU_FORMAT_FP8 || l.silu_format == SILU_FORMAT_BF16)
                // ONE root per attention projection, not one per head: the
                // inference prover fuses each projection's head slices under a
                // single commitment so that ONE opening discharges all of them
                // (`resident::attn::sound::CommittedHeads`). `LeafFracs` stays
                // PER HEAD: the exponents are per-tensor facts the auditor
                // reads off its own copy of the weights, and the fusion does
                // not merge them.
                && l.roots.wq.len() == 1
                && l.roots.wo.len() == 1
                && l.roots.wk.len() == 1
                && l.roots.wv.len() == 1
                && l.leaves.wq.len() == d.n_q_heads
                && l.leaves.wo.len() == d.n_q_heads
                && l.leaves.wk.len() == d.n_kv_heads
                && l.leaves.wv.len() == d.n_kv_heads
                && l.declared.num.len() == d.n_q_heads
                && l.mlp_table_inputs.len() == l.mlp_table_outputs.len()
        })
    }

    /// Every Merkle root this statement is about, in the canonical order the
    /// transcript seeding uses: `x0`, the EMBEDDING TABLE, the unembedding, then
    /// per layer `wq* wo* wk* wv* gate up down`.
    ///
    /// `w_embed_root` sits second because the prover's `roots` vector in
    /// `resident::model::sound::prove_model_sound` builds it there; the two orders
    /// are one protocol and the FS fingerprint gate is what pins them together.
    pub fn roots(&self) -> Vec<Root> {
        let mut v = vec![self.x0_root, self.w_embed_root, self.w_unemb_root];
        for l in &self.layers {
            v.extend(l.roots.wq.iter().copied());
            v.extend(l.roots.wo.iter().copied());
            v.extend(l.roots.wk.iter().copied());
            v.extend(l.roots.wv.iter().copied());
            v.push(l.roots.gate);
            v.push(l.roots.up);
            v.push(l.roots.down);
        }
        v
    }
}

use crate::wire::{self, Reader, WireError};

pub(crate) fn put_fev(w: &mut Vec<u8>, v: &[Fe]) {
    wire::put_vec(w, v, |w, x| wire::put_u64(w, *x));
}
pub(crate) fn get_fev(r: &mut Reader<'_>) -> Result<Vec<Fe>, WireError> {
    r.vec(|r| r.u64())
}
pub(crate) fn put_u32v(w: &mut Vec<u8>, v: &[u32]) {
    wire::put_vec(w, v, |w, x| wire::put_u32(w, *x));
}
pub(crate) fn get_u32v(r: &mut Reader<'_>) -> Result<Vec<u32>, WireError> {
    r.vec(|r| r.u32())
}

impl Dims {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [
            self.n_s_vars,
            self.n_model_vars,
            self.n_ff_vars,
            self.n_dim_vars,
            self.n_q_heads,
            self.n_kv_heads,
            self.n_vocab_vars,
        ] {
            wire::put_usize(w, v);
        }
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(Dims {
            n_s_vars: r.usize()?,
            n_model_vars: r.usize()?,
            n_ff_vars: r.usize()?,
            n_dim_vars: r.usize()?,
            n_q_heads: r.usize()?,
            n_kv_heads: r.usize()?,
            n_vocab_vars: r.usize()?,
        })
    }
}

impl RopeStatement {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        wire::put_usize(w, self.n_seq_vars);
        wire::put_usize(w, self.n_dim_vars);
        wire::put_usize(w, self.q_base);
        wire::put_f64(w, self.theta_base);
        wire::put_opt(w, &self.llama3_scaling, |w, (a, b, c, d)| {
            wire::put_f64(w, *a);
            wire::put_f64(w, *b);
            wire::put_f64(w, *c);
            wire::put_usize(w, *d);
        });
        wire::put_u8(w, self.table_format);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(RopeStatement {
            n_seq_vars: r.usize()?,
            n_dim_vars: r.usize()?,
            q_base: r.usize()?,
            theta_base: r.f64()?,
            llama3_scaling: r.opt(|r| Ok((r.f64()?, r.f64()?, r.f64()?, r.usize()?)))?,
            table_format: r.u8()?,
        })
    }
}

impl LeafFracs {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        put_u32v(w, &self.wq);
        put_u32v(w, &self.wo);
        put_u32v(w, &self.wk);
        put_u32v(w, &self.wv);
        wire::put_u32(w, self.gate);
        wire::put_u32(w, self.up);
        wire::put_u32(w, self.down);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LeafFracs {
            wq: get_u32v(r)?,
            wo: get_u32v(r)?,
            wk: get_u32v(r)?,
            wv: get_u32v(r)?,
            gate: r.u32()?,
            up: r.u32()?,
            down: r.u32()?,
        })
    }
}

impl DeclaredFracs {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [self.x, self.n1, self.v_pre, self.rope_out, self.attn] {
            wire::put_u32(w, v);
        }
        wire::put_opt(w, &self.avn, |w, v| wire::put_u32(w, *v));
        put_u32v(w, &self.num);
        wire::put_u32(w, self.xc);
        wire::put_opt(w, &self.normed_edge, |w, (a, b)| {
            wire::put_u32(w, *a);
            wire::put_u32(w, *b);
        });
        for v in [self.gate, self.h, self.h_op, self.h_s] {
            wire::put_u32(w, v);
        }
        wire::put_usize(w, self.h_op_block);
        wire::put_u32(w, self.out);
        wire::put_u32(w, self.x3);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(DeclaredFracs {
            x: r.u32()?,
            n1: r.u32()?,
            v_pre: r.u32()?,
            rope_out: r.u32()?,
            attn: r.u32()?,
            avn: r.opt(|r| r.u32())?,
            num: get_u32v(r)?,
            xc: r.u32()?,
            normed_edge: r.opt(|r| Ok((r.u32()?, r.u32()?)))?,
            gate: r.u32()?,
            h: r.u32()?,
            h_op: r.u32()?,
            h_s: r.u32()?,
            h_op_block: r.usize()?,
            out: r.u32()?,
            x3: r.u32()?,
        })
    }
}

impl LayerRoots {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [&self.wq, &self.wo, &self.wk, &self.wv] {
            wire::put_vec(w, v, |w, x| wire::put_arr32(w, x));
        }
        wire::put_arr32(w, &self.gate);
        wire::put_arr32(w, &self.up);
        wire::put_arr32(w, &self.down);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerRoots {
            wq: r.vec(|r| r.arr32())?,
            wo: r.vec(|r| r.arr32())?,
            wk: r.vec(|r| r.arr32())?,
            wv: r.vec(|r| r.arr32())?,
            gate: r.arr32()?,
            up: r.arr32()?,
            down: r.arr32()?,
        })
    }
}

impl LayerStatement {
    fn put(&self, w: &mut Vec<u8>) {
        self.roots.put(w);
        self.declared.put(w);
        self.leaves.put(w);
        // §2.7: `attn_r` / `mlp_rf` used to be written here.
        put_fev(w, &self.mlp_table_inputs);
        put_fev(w, &self.mlp_table_outputs);
        wire::put_u8(w, self.silu_format);
        wire::put_u32(w, self.silu_index.gate_frac);
        wire::put_i64(w, self.silu_index.gate_shift);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerStatement {
            roots: LayerRoots::get(r)?,
            declared: DeclaredFracs::get(r)?,
            leaves: LeafFracs::get(r)?,
            mlp_table_inputs: get_fev(r)?,
            mlp_table_outputs: get_fev(r)?,
            silu_format: r.u8()?,
            silu_index: SiluIndex { gate_frac: r.u32()?, gate_shift: r.i64()? },
        })
    }
}

impl SoundInferenceStatement {
    /// Serialize to bytes. Deterministic and canonical: the same statement always
    /// produces the same bytes, which is what makes it hashable as a public input.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        wire::put_usize(&mut w, self.pcs_queries);
        // Beside `pcs_queries` because it is the other public PCS parameter, and
        // read back in the same position. One byte; the mask has room for the
        // activation class if it ever gets the plumbing.
        w.push(self.hiding.0);
        self.dims.put(&mut w);
        self.rope.put(&mut w);
        wire::put_arr32(&mut w, &self.x0_root);
        wire::put_u32(&mut w, self.x0_frac);
        wire::put_arr32(&mut w, &self.w_unemb_root);
        wire::put_u32(&mut w, self.w_unemb_frac);
        wire::put_arr32(&mut w, &self.w_embed_root);

        match &self.token_ids {
            Some(ids) => {
                wire::put_u8(&mut w, 1);
                put_u32v(&mut w, ids);
            }
            None => wire::put_u8(&mut w, 0),
        }
        wire::put_u32(&mut w, self.prompt_len);
        put_u32v(&mut w, &self.response);
        put_u32v(&mut w, &self.eos_ids);
        // §2.7: `final_rf` used to be written here.
        for c in self.logits_value {
            wire::put_u64(&mut w, c);
        }
        wire::put_vec(&mut w, &self.layers, |w, l| l.put(w));
        w
    }

    /// Parse bytes produced by [`Self::to_bytes`].
    ///
    /// TOTAL: every malformed input: truncated, over-long length prefix, unknown
    /// `Option` tag, trailing garbage: returns `Err`. It never panics and never
    /// allocates on an unvalidated length.
    ///
    /// It does NOT check that the statement is well-formed as a STATEMENT: use
    /// [`Self::shape_ok`] for that, and note that neither is a soundness check.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        let out = SoundInferenceStatement {
            pcs_queries: r.usize()?,
            hiding: HidingPolicy(r.u8()?),
            dims: Dims::get(&mut r)?,
            rope: RopeStatement::get(&mut r)?,
            x0_root: r.arr32()?,
            x0_frac: r.u32()?,
            w_unemb_root: r.arr32()?,
            w_unemb_frac: r.u32()?,
            w_embed_root: r.arr32()?,
            token_ids: match r.u8()? {
                0 => None,
                1 => Some(get_u32v(&mut r)?),
                _ => return Err(WireError::BadFraming),
            },
            prompt_len: r.u32()?,
            response: get_u32v(&mut r)?,
            eos_ids: get_u32v(&mut r)?,
            logits_value: {
                let mut v = Fe2::default();
                for c in v.iter_mut() {
                    *c = r.u64()?;
                }
                v
            },
            layers: r.vec(LayerStatement::get)?,
        };
        r.finish()?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// THE CODEC'S OWN TRIPWIRE, AND THE DECODER'S TOTALITY: inside the crate they
// are about
// ---------------------------------------------------------------------------
