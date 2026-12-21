use crate::sound_inference::{
    get_fev, get_u32v, put_fev, put_u32v, DeclaredFracs, Dims, LayerRoots, LeafFracs,
    RopeStatement, SiluIndex, MAX_LOG2_DIM, MIN_PCS_QUERIES, SILU_FORMAT_BF16, SILU_FORMAT_FP8,
};
use crate::wire::{self, Reader, WireError};
use crate::{Fe, Root};

/// **The transcript seed, as a PROTOCOL CONSTANT.**
///
/// `SOUND_INFERENCE_LABEL`'s docs record why a statement must not carry its own
/// label: it hands the prover a free re-randomisation of every challenge, which
/// is a Fiat–Shamir grinding handle. The training path never had a label field ,
/// its label was a `const` in one binary: and naming it here is what keeps it
/// that way once there are two processes that must agree on it.
///
/// The bytes are the ones `zkml_train_run_prove` already used, so adopting this
/// constant moves no Fiat–Shamir image.
pub const TRAIN_STEP_LABEL: &[u8] = b"zkml-chained-training-run";

/// One RMSNorm site's public geometry.
///
/// Three of the five fields are DERIVED by equality against the reveal of the
/// buffer the site normalized; `r_frac` and `accuracy_bits` are absorbed and
/// refused downstream. See the field sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RmsParams {
    pub n_col: usize,
    pub in_frac: u32,
    pub r_frac: u32,
    pub eps_magnitude: u64,
    pub accuracy_bits: u32,
}

/// The LM head's wide-exponent configuration. The digit TABLES are derived from
/// it, so only these four integers cross.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct WideExpStatement {
    pub digit_bits: u32,
    pub num_digits: u32,
    pub frac_bits: u32,
    pub out_frac_bits: u32,
}

/// A prover-produced gather table, held to a DERIVED spec.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TableStatement {
    pub inputs: Vec<Fe>,
    pub outputs: Vec<Fe>,
}

/// One layer's public statement.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TrainLayerStatement {
    /// The seven master commitments, in the canonical order
    /// `[wq…, wo…, wk…, wv…, gate, up, down]`.
    pub roots: LayerRoots,
    pub declared: DeclaredFracs,
    pub leaves: LeafFracs,
    /// The SiLU table's own leaf exponent: the eighth entry of the prover-side
    /// `LayerLeafFracs`, which [`LeafFracs`] does not carry because the INFERENCE
    /// statement derives it from `silu_format`.
    ///
    /// It is carried here rather than derived, and the reason is a completeness
    /// one worth stating: the inference boundary can derive it because that path
    /// forces the public 256-entry table, while the training gates run a
    /// protocol fixture whose table is synthetic. Deriving would refuse those
    /// honestly-produced proofs. It sits in exactly the same trust class as
    /// `leaves`: declared, absorbed, and not a consequence of the commitment ,
    /// and is listed with them rather than quietly beside them.
    pub silu_leaf: u32,
    pub attn_rms: RmsParams,
    pub mlp_rms: RmsParams,
    /// The forward SiLU gather table.
    pub mlp_table: TableStatement,
    /// …and the SiLU-DERIVATIVE table the backward gathered through.
    pub deriv_table: TableStatement,
}

/// Everything an auditor must be handed to check one proven SGD step.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TrainStepStatement {
    pub pcs_queries: usize,
    pub dims: Dims,
    pub n_layers: usize,
    pub rope: RopeStatement,
    pub step: u64,
    pub tokens_digest: Root,
    pub tokens_len: u64,
    pub lr: Fe,
    pub lr_frac: u32,
    pub master_frac: u32,
    pub softmax_frac: u32,
    pub x0_frac: u32,
    pub head_rms: RmsParams,
    pub head_wide_exp: WideExpStatement,
    pub sum_exp_int: Vec<u128>,
    pub sum_exp_field: Vec<Fe>,
    pub silu_format: u8,
    pub silu_index: SiluIndex,
    /// The TIED embedding/unembedding master.
    pub emb_root: Root,
    /// The `x_final` activation anchor.
    pub x_final_root: Root,
    /// The committed `x0` anchor the forward chain lands on. `None` only under a
    /// protocol with the chain switched off, which the policy refuses.
    pub x0_root: Option<Root>,
    /// The step's OUTPUT masters, in [`Self::input_roots`] order. `None` for an
    /// unchained step, which the CHAINED policy refuses.
    pub next_roots: Option<Vec<Root>>,
    pub layers: Vec<TrainLayerStatement>,
}

impl TrainStepStatement {
    /// **THE CANONICAL FLATTENING OF THE INPUT MASTERS**, matching
    /// `resident::model::train_sound::master_commitments_flat`: the tied embedding,
    /// then per layer `[wq…, wo…, wk…, wv…, gate, up, down]`.
    ///
    /// This is what makes a run artefact's `inputs` field checkable rather than
    /// declarative: an auditor compares this list against the roots the artefact
    /// declared, and the statement's roots are the ones the step's own openings
    /// verify against.
    pub fn input_roots(&self) -> Vec<Root> {
        let mut v = vec![self.emb_root];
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

    pub fn shape_ok(&self) -> bool {
        if self.pcs_queries < MIN_PCS_QUERIES {
            return false;
        }
        let d = &self.dims;
        for v in [
            d.n_s_vars,
            d.n_model_vars,
            d.n_ff_vars,
            d.n_dim_vars,
            d.n_vocab_vars,
            self.rope.n_seq_vars,
            self.rope.n_dim_vars,
        ] {
            if v > MAX_LOG2_DIM {
                return false;
            }
        }

        if self.rope.n_seq_vars + self.rope.n_dim_vars > MAX_LOG2_DIM
            || self.rope.n_seq_vars != d.n_s_vars
            || self.rope.n_dim_vars != d.n_dim_vars
            || self.rope.q_base != 0
            || d.n_dim_vars == 0
            || d.n_dim_vars % 2 != 0
        {
            return false;
        }

        if self.rope.table_format > 1 {
            return false;
        }
        // The head geometry, and the GQA divisibility the whole per-head indexing
        // rests on. `nq % nkv != 0` reaches an integer division in every consumer.
        if d.n_q_heads == 0 || d.n_kv_heads == 0 || d.n_q_heads % d.n_kv_heads != 0 {
            return false;
        }
        if self.silu_format != SILU_FORMAT_FP8 && self.silu_format != SILU_FORMAT_BF16 {
            return false;
        }
        if self.n_layers == 0 || self.n_layers != self.layers.len() {
            return false;
        }
        // The batch's declared length must be the sequence length the dims claim,
        // and the per-layer arities must be the head counts. Neither is redundant
        // with Fiat-Shamir: they bound the work a malformed statement can make the
        // auditor do before it is refused, and round 12 established that an abort
        // and a refusal are the same log line and completely different facts.
        if self.tokens_len != 1u64 << d.n_s_vars {
            return false;
        }
        let seq = 1usize << d.n_s_vars;
        if self.sum_exp_int.len() != seq || self.sum_exp_field.len() != seq {
            return false;
        }
        for l in &self.layers {
            if l.roots.wq.len() != d.n_q_heads
                || l.roots.wo.len() != d.n_q_heads
                || l.roots.wk.len() != d.n_kv_heads
                || l.roots.wv.len() != d.n_kv_heads
                || l.declared.num.len() != d.n_q_heads
                || l.leaves.wq.len() != d.n_q_heads
                || l.leaves.wo.len() != d.n_q_heads
                || l.leaves.wk.len() != d.n_kv_heads
                || l.leaves.wv.len() != d.n_kv_heads
            {
                return false;
            }
            if l.mlp_table.inputs.len() != l.mlp_table.outputs.len()
                || l.deriv_table.inputs.len() != l.deriv_table.outputs.len()
                || l.mlp_table.inputs.is_empty()
                || l.deriv_table.inputs.is_empty()
            {
                return false;
            }
        }
        if let Some(n) = &self.next_roots {
            if n.len() != self.input_roots().len() {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// the wire
// ---------------------------------------------------------------------------

impl RmsParams {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_usize(w, self.n_col);
        wire::put_u32(w, self.in_frac);
        wire::put_u32(w, self.r_frac);
        wire::put_u64(w, self.eps_magnitude);
        wire::put_u32(w, self.accuracy_bits);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(RmsParams {
            n_col: r.usize()?,
            in_frac: r.u32()?,
            r_frac: r.u32()?,
            eps_magnitude: r.u64()?,
            accuracy_bits: r.u32()?,
        })
    }
}

impl WideExpStatement {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_u32(w, self.digit_bits);
        wire::put_u32(w, self.num_digits);
        wire::put_u32(w, self.frac_bits);
        wire::put_u32(w, self.out_frac_bits);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(WideExpStatement {
            digit_bits: r.u32()?,
            num_digits: r.u32()?,
            frac_bits: r.u32()?,
            out_frac_bits: r.u32()?,
        })
    }
}

impl TableStatement {
    fn put(&self, w: &mut Vec<u8>) {
        put_fev(w, &self.inputs);
        put_fev(w, &self.outputs);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(TableStatement { inputs: get_fev(r)?, outputs: get_fev(r)? })
    }
}

impl TrainLayerStatement {
    fn put(&self, w: &mut Vec<u8>) {
        self.roots.put(w);
        self.declared.put(w);
        self.leaves.put(w);
        wire::put_u32(w, self.silu_leaf);
        self.attn_rms.put(w);
        self.mlp_rms.put(w);
        self.mlp_table.put(w);
        self.deriv_table.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(TrainLayerStatement {
            roots: LayerRoots::get(r)?,
            declared: DeclaredFracs::get(r)?,
            leaves: LeafFracs::get(r)?,
            silu_leaf: r.u32()?,
            attn_rms: RmsParams::get(r)?,
            mlp_rms: RmsParams::get(r)?,
            mlp_table: TableStatement::get(r)?,
            deriv_table: TableStatement::get(r)?,
        })
    }
}

impl TrainStepStatement {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        wire::put_usize(&mut w, self.pcs_queries);
        self.dims.put(&mut w);
        wire::put_usize(&mut w, self.n_layers);
        self.rope.put(&mut w);
        wire::put_u64(&mut w, self.step);
        wire::put_arr32(&mut w, &self.tokens_digest);
        wire::put_u64(&mut w, self.tokens_len);
        wire::put_u64(&mut w, self.lr);
        wire::put_u32(&mut w, self.lr_frac);
        wire::put_u32(&mut w, self.master_frac);
        wire::put_u32(&mut w, self.softmax_frac);
        wire::put_u32(&mut w, self.x0_frac);
        self.head_rms.put(&mut w);
        self.head_wide_exp.put(&mut w);
        wire::put_vec(&mut w, &self.sum_exp_int, |w, x| wire::put_u128(w, *x));
        put_fev(&mut w, &self.sum_exp_field);
        wire::put_u8(&mut w, self.silu_format);
        wire::put_u32(&mut w, self.silu_index.gate_frac);
        wire::put_i64(&mut w, self.silu_index.gate_shift);
        wire::put_arr32(&mut w, &self.emb_root);
        wire::put_arr32(&mut w, &self.x_final_root);
        wire::put_opt(&mut w, &self.x0_root, |w, x| wire::put_arr32(w, x));
        wire::put_opt(&mut w, &self.next_roots, |w, v| {
            wire::put_vec(w, v, |w, x| wire::put_arr32(w, x))
        });
        wire::put_vec(&mut w, &self.layers, |w, l| l.put(w));
        w
    }

    /// Total: never panics, and refuses trailing bytes. A statement with a
    /// payload stapled to the end is not the statement it decodes to.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        let out = TrainStepStatement {
            pcs_queries: r.usize()?,
            dims: Dims::get(&mut r)?,
            n_layers: r.usize()?,
            rope: RopeStatement::get(&mut r)?,
            step: r.u64()?,
            tokens_digest: r.arr32()?,
            tokens_len: r.u64()?,
            lr: r.u64()?,
            lr_frac: r.u32()?,
            master_frac: r.u32()?,
            softmax_frac: r.u32()?,
            x0_frac: r.u32()?,
            head_rms: RmsParams::get(&mut r)?,
            head_wide_exp: WideExpStatement::get(&mut r)?,
            sum_exp_int: r.vec(|r| r.u128())?,
            sum_exp_field: get_fev(&mut r)?,
            silu_format: r.u8()?,
            silu_index: SiluIndex { gate_frac: r.u32()?, gate_shift: r.i64()? },
            emb_root: r.arr32()?,
            x_final_root: r.arr32()?,
            x0_root: r.opt(|r| r.arr32())?,
            next_roots: r.opt(|r| r.vec(|r| r.arr32()))?,
            layers: r.vec(TrainLayerStatement::get)?,
        };
        r.finish()?;
        Ok(out)
    }
}

// `get_u32v` / `put_u32v` are re-exported by the sibling module and used by the
// `LeafFracs` / `DeclaredFracs` codecs this module calls; naming them here keeps
// the dependency visible rather than implicit.
#[allow(dead_code)]
fn _uses(w: &mut Vec<u8>, r: &mut Reader<'_>) -> Result<(), WireError> {
    put_u32v(w, &[]);
    let _ = get_u32v(r)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// GATES
// ---------------------------------------------------------------------------
