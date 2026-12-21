use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::resident::attn::sound::AttnHalfDims;
use crate::resident::layer_sound::LayerDims;
use crate::resident::model::sound::{DeclaredLayerFracs, LayerCommitted, LayerLeafFracs};
use crate::resident::head::sound::HeadDims;
use crate::rope::{RopeConfig, RopeTableFormat};
use crate::transcript::Transcript;
use ark_ff::{BigInteger, PrimeField};

use zkml_verifier::sound_inference as st;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// field <-> integer, the only encoding the boundary speaks
// ---------------------------------------------------------------------------

fn fe(v: B) -> st::Fe {
    v.into_bigint().0[0]
}
fn fe2(v: E) -> st::Fe2 {
    crate::goldilocks::ext_coords(&v).map(fe)
}
fn fev(v: &[B]) -> Vec<st::Fe> {
    v.iter().map(|x| fe(*x)).collect()
}

/// The 4 port-only SiLU fields of 1 layer's statement (E-19 (4)): `(mlp_table_inputs, mlp_table_outputs,
/// silu_format, silu_index)`. At statement version 4 they carry no data (the SiLU table is fixed by SB13
/// row 11): both tables empty, format 0, index default, in both profiles. Version 3 writes the given values.
pub(crate) fn silu_fields_at(
    v4: bool,
    inputs: Vec<st::Fe>,
    outputs: Vec<st::Fe>,
    format: u8,
    index: st::SiluIndex,
) -> (Vec<st::Fe>, Vec<st::Fe>, u8, st::SiluIndex) {
    if v4 {
        (Vec::new(), Vec::new(), st::SILU_FORMAT_FP8, st::SiluIndex::default())
    } else {
        (inputs, outputs, format, index)
    }
}

pub use zkml_reduction::verifier_boundary::{
    silu_table_of_format, un_fe, un_fe2, un_fev, un_rope, verify_sound_inference,
    verify_sound_inference_fs,
};

/// PUBLIC because the AUDITOR'S expectation producer needs the same map: a
/// `RopeStatement` is a pure function of a config both parties hold, so an
/// auditor pinning `rope` has to build it exactly as `statement_of` does.
pub fn rope_statement(c: &RopeConfig) -> st::RopeStatement {
    st::RopeStatement {
        n_seq_vars: c.n_seq_vars,
        n_dim_vars: c.n_dim_vars,
        q_base: c.q_base,
        theta_base: c.theta_base,
        llama3_scaling: c.llama3_scaling.as_ref().map(|s| {
            (s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position)
        }),
        table_format: match c.table_format {
            RopeTableFormat::Fp8 => 0,
            RopeTableFormat::Bf16 => 1,
            RopeTableFormat::Fp8Cr => 2,
            RopeTableFormat::Bf16Cr => 3,
        },
    }
}

fn declared_out(d: &DeclaredLayerFracs) -> st::DeclaredFracs {
    st::DeclaredFracs {
        x: d.x,
        n1: d.n1,
        v_pre: d.v_pre,
        rope_out: d.rope_out,
        attn: d.attn,
        avn: d.avn,
        num: d.num.clone(),
        xc: d.xc,
        normed_edge: d.normed_edge,
        gate: d.gate,
        h: d.h,
        h_op: d.h_op,
        h_s: d.h_s,
        h_op_block: d.h_op_block,
        out: d.out,
        x3: d.x3,
    }
}

/// PUBLIC for the same reason as [`rope_statement`], and it is the more important
/// of the two: `LeafFracs` are the only anchors mapping committed integers to
/// reals, so they are the field an auditor MUST read off its own weights rather
/// than accept from the prover (see `zkml_verifier::expectation`).
pub fn leaves_out(l: &LayerLeafFracs) -> st::LeafFracs {
    st::LeafFracs {
        wq: l.wq.clone(),
        wo: l.wo.clone(),
        wk: l.wk.clone(),
        wv: l.wv.clone(),
        gate: l.gate,
        up: l.up,
        down: l.down,
    }
}

/// Prover side of the same map: WHICH public nonlinearity is this array? A table
/// that is neither is not a statement anybody can make: see [`statement_of`].
fn silu_format_of(table: &[B]) -> Option<u8> {
    match crate::resident::mlp::sound::silu_content_of(table) {
        crate::resident::mlp::sound::SiluContent::Fp8 => Some(st::SILU_FORMAT_FP8),
        crate::resident::mlp::sound::SiluContent::Bf16 => Some(st::SILU_FORMAT_BF16),
        crate::resident::mlp::sound::SiluContent::Unchecked => None,
    }
}

// ---------------------------------------------------------------------------
// PROVER SIDE: lift live objects into the statement
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn statement_of(
    pcs: &LigeroPcs,
    transcript_label: &[u8],
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    // The unembedding's LEAF EXPONENT (`ModelSoundOutcome::w_unemb_frac`, read
    // off the weights this caller handed the forward: never off `out.caps`,
    // the `silu_specs` provenance rule).
    w_unemb_frac: u32,
    // THE TOKEN BINDING. `w_embed_c` is the embedding table's root, `ids` the
    // prompt, `out` the position + the token the head DERIVED as its argmax
    // (`ModelSoundOutcome::out`). All three are in the statement because all
    // three are SPENT by the reduction: see the field docs.
    w_embed_c: &LigeroCommitment,
    // `None` is the PRIVATE-PROMPT arm (`ZKML_PRIVATE_PROMPT=1`): the ids go in
    // neither the statement nor the transcript, and `x0_c.hide` is what the
    // statement says about the prompt instead. `shape_ok` refuses the pair
    // (`None`, not hiding).
    ids: Option<&[usize]>,
    out: &crate::resident::head::sound::OutputClaim,
    // `ModelSoundOutcome::hide_activations`: `HidingPolicy::ACTIVATIONS`.
    hide_activations: bool,
    committed: &[LayerCommitted],
    // The OWNED LIFT of the forward's captures
    // ([`crate::resident::model::sound::LayerCaptureView`], `ModelSoundOutcome::views`),
    // not the captures themselves. It used to be `&[LayerCapture]`, which a
    // `ZKML_CKPT=1` run does not have: and the `zip` below would then have
    // written a **ZERO-LAYER statement** for an L-layer proof, silently. The
    // arity assert underneath is the other half of that fix.
    caps: &[crate::resident::model::sound::LayerCaptureView],
    silu_tables: &[&[B]],
    leaves: &[LayerLeafFracs],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    rope_cfg: &RopeConfig,
) -> st::SoundInferenceStatement {
    assert_eq!(
        transcript_label,
        st::SOUND_INFERENCE_LABEL,
        "The transcript label must be zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL."
    );
    // FOUR LISTS ZIPPED, so the SHORTEST one silently decides the depth of the
    // statement. There is no honest statement about a run whose per-layer inputs
    // disagree about how many layers it had, and a truncated one is the worst
    // possible outcome: an auditor would verify a real proof of a SHORTER model.
    assert!(
        caps.len() == committed.len()
            && leaves.len() == committed.len()
            && silu_tables.len() == committed.len(),
        "statement_of: per-layer arity disagreement — {} commitments, {} capture views, \
         {} leaf-frac sets, {} SiLU tables. Zipping these would truncate the statement to the \
         shortest, i.e. make a public claim about a model with fewer layers than the one that \
         was proven.",
        committed.len(), caps.len(), leaves.len(), silu_tables.len(),
    );
    let v4 = zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) >= zkml_verifier::fasr_next::STMT_V4;
    let layers = committed
        .iter()
        .zip(caps)
        .zip(leaves)
        .zip(silu_tables)
        .enumerate()
        .map(|(l, (((lc, cap), leaf), silu))| {
            let idx = cap.silu_index;
            // The format check stays at version 4 too: a synthetic nonlinearity has no statement to make.
            let format = silu_format_of(silu).unwrap_or_else(|| {
                panic!(
                    "layer {l}: this run's activation table is NOT the public SiLU at either output format, so \
                     there is no public statement to make about it. `silu_content_of` says: {}. Use \
                     `resident::mlp::sound::silu_public_table::<Fp8>()` (or `::<Bf16>()`).",
                    crate::resident::mlp::sound::silu_content_of(silu),
                )
            });
            let (mlp_table_inputs, mlp_table_outputs, silu_format, silu_index) = silu_fields_at(
                v4,
                fev(&cap.table.inputs),
                fev(&cap.table.outputs),
                format,
                st::SiluIndex { gate_frac: idx.gate_frac, gate_shift: idx.gate_shift },
            );
            st::LayerStatement {
                // ONE root per attention projection: the head slices are fused
                // under a single commitment so that ONE opening discharges all
                // of them (`resident::attn::sound::CommittedHeads`). The fields
                // stay `Vec` because the TRAINING statement reuses `LayerRoots`
                // and still commits one master per head.
                roots: st::LayerRoots {
                    wq: vec![lc.wq.c.root],
                    wo: vec![lc.wo.c.root],
                    wk: vec![lc.wk.c.root],
                    wv: vec![lc.wv.c.root],
                    gate: lc.gate.c.root,
                    up: lc.up.c.root,
                    down: lc.down.c.root,
                },
                declared: declared_out(&cap.declared),
                leaves: leaves_out(leaf),

                mlp_table_inputs,
                mlp_table_outputs,
                silu_format,
                silu_index,
            }
        })
        .collect();
    // **THE PUBLISHED POLICY IS READ OFF THE COMMITMENTS, NOT OFF A PARAMETER.**
    //
    // `LigeroCommitment::hide` is set by `commit` from the pad it ACTUALLY drew,
    // so deriving the statement's `hiding` from these objects makes the published
    // claim and the bytes on disk the same fact. Taking it as an argument instead
    // would have been a second place to get it wrong, and the failure mode is
    // silent on the prover and fatal on the auditor: a proof that hides and
    // declares open has every `v` one pad too long and is refused wholesale.
    //
    // ALL OR NONE, per class, and the panic is the same policy as the arity assert
    // above: a run with some weights hidden and some open has no honest public
    // statement, because the class is what the auditor derives its pad widths from
    // and half a class cannot be named. (It also leaks: whichever tensors stayed
    // open are recoverable through channel C exactly as before.)
    let w_hidden: Vec<bool> = committed
        .iter()
        .flat_map(|lc| {
            [lc.wq.c.hide, lc.wo.c.hide, lc.wk.c.hide, lc.wv.c.hide, lc.gate.c.hide, lc.up.c.hide, lc.down.c.hide]
        })
        .chain([w_unemb_c.hide, w_embed_c.hide])
        .collect();
    let hide_w = w_hidden[0];
    assert!(
        w_hidden.iter().all(|&h| h == hide_w),
        "statement_of: {} of {} weight commitments are hiding. `HidingPolicy` names a CLASS, so \
         there is no statement to make about a half-hidden checkpoint — an auditor derives one \
         pad width for every weight in the proof.",
        w_hidden.iter().filter(|&&h| h).count(),
        w_hidden.len(),
    );
    st::SoundInferenceStatement {
        pcs_queries: pcs.queries,
        // The ACTIVATION class is the one the prover RAN under
        // (`ModelSoundOutcome::hide_activations`): its commitments live inside
        // the proof, which a spilled run does not hold in memory, and the prover
        // asserts the arm that makes the class real.
        hiding: st::HidingPolicy::new(hide_w, x0_c.hide).with_activations(hide_activations),
        dims: st::Dims {
            n_s_vars: adims.n_s_vars,
            n_model_vars: adims.n_model_vars,
            n_ff_vars: ldims.n_ff_vars,
            n_dim_vars: adims.n_dim_vars,
            n_q_heads: adims.n_q_heads,
            n_kv_heads: adims.n_kv_heads,
            n_vocab_vars: hdims.n_vocab_vars,
        },
        rope: rope_statement(rope_cfg),
        x0_root: x0_c.root,
        x0_frac,
        w_unemb_root: w_unemb_c.root,
        w_unemb_frac,
        w_embed_root: w_embed_c.root,
        token_ids: ids.map(|v| v.iter().map(|&i| i as u32).collect()),
        prompt_len: out.prompt_len as u32,
        response: out.response.iter().map(|&t| t as u32).collect(),
        eos_ids: out.eos_ids.iter().map(|&t| t as u32).collect(),
        // …and no `final_rf`. §2.7, as above.
        logits_value: fe2(logits_value),
        layers,
    }
}

// ---------------------------------------------------------------------------
// VERIFIER SIDE: the auditor entry point
// ---------------------------------------------------------------------------
