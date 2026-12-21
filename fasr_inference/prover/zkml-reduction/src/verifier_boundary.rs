use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::lookup::Table;
use crate::resident::attn::sound::AttnHalfDims;
use crate::resident::layer_sound::LayerDims;
use crate::resident::model::sound::{
    AttnConstantsRef, DeclaredLayerFracs, LayerLeafFracs, LayerVerifyView, ModelSoundProof,
};
use crate::resident::head::sound::HeadDims;
use crate::rope::{RopeConfig, RopeTableFormat};
use crate::transcript::Transcript;

use zkml_verifier::sound_inference as st;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub fn un_fe(v: st::Fe) -> B {
    B::from(v)
}
pub fn un_fe2(v: st::Fe2) -> E {
    crate::goldilocks::ext_from_coords(v.map(un_fe))
}
pub fn un_fev(v: &[st::Fe]) -> Vec<B> {
    v.iter().map(|x| un_fe(*x)).collect()
}

pub fn un_rope(s: &st::RopeStatement) -> RopeConfig {
    RopeConfig {
        n_seq_vars: s.n_seq_vars,
        n_dim_vars: s.n_dim_vars,
        q_base: s.q_base,
        theta_base: s.theta_base,
        llama3_scaling: s.llama3_scaling.map(
            |(factor, low_freq_factor, high_freq_factor, original_max_position)| {
                crate::rope::Llama3RopeScaling {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position,
                }
            },
        ),
        table_format: match s.table_format {
            1 => RopeTableFormat::Bf16,
            2 => RopeTableFormat::Fp8Cr,
            3 => RopeTableFormat::Bf16Cr,
            _ => RopeTableFormat::Fp8,
        },
    }
}

fn declared_in(d: &st::DeclaredFracs) -> DeclaredLayerFracs {
    DeclaredLayerFracs {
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

/// `silu` is NOT read from the statement: it is the leaf exponent of the table
/// the verifier just DERIVED, so it is a function of `silu_format` and nothing
/// else. Carrying it would have handed a forger the one exponent that reaches
/// `mlp.h`: a row `validate_exponent_rows` discharges as a BOUND, not an
/// equality (`resident/model/sound.rs`'s ledger), so slack in it is slack in the
/// proof.
fn leaves_in(l: &st::LeafFracs, silu_frac: u32) -> LayerLeafFracs {
    LayerLeafFracs {
        wq: l.wq.clone(),
        wo: l.wo.clone(),
        wk: l.wk.clone(),
        wv: l.wv.clone(),
        gate: l.gate,
        up: l.up,
        down: l.down,
        silu: silu_frac,
    }
}

/// **THE DERIVATION.** The 256-entry public SiLU table named by a one-byte
/// statement field, recomputed from the mathematical definition
/// (`T::quantize(silu(fp8_of_rank(i)))`) rather than read out of the prover's
/// file. `None` for an unknown discriminant: see
/// `SoundInferenceStatement::shape_ok`, which refuses one before this is reached.
pub fn silu_table_of_format(format: u8) -> Option<Vec<B>> {
    match format {
        st::SILU_FORMAT_FP8 => Some(crate::resident::mlp::sound::silu_public_table::<crate::fp8::Fp8>()),
        st::SILU_FORMAT_BF16 => Some(crate::resident::mlp::sound::silu_public_table::<crate::bf16::Bf16>()),
        _ => None,
    }
}

/// **The auditor entry point for the sound resident inference path.**
///
/// Takes a statement that provably contains no prover handle, plus the proof, and
/// nothing else. It builds its own transcript from the statement's label, derives
/// every public constant it can, and runs the same reduction the in-process
/// verifier runs.
///
/// Returns `false` on any structural refusal (shape, arity) as well as on any
/// arithmetic refusal: the same total-predicate contract as
/// `resident::model::sound::verify_model_sound`.
pub fn verify_sound_inference(
    stmt: &st::SoundInferenceStatement,
    proof: &ModelSoundProof,
) -> bool {
    verify_sound_inference_fs(stmt, proof).0
}

/// [`verify_sound_inference`], plus THE AUDITOR'S OWN FIAT–SHAMIR FINGERPRINT.
///
/// The second element is [`Transcript::digest`] of the transcript THIS function
/// built and walked. It exists so the FS golden gate
/// (`resident::model::sound::tests::fs_transcript_fingerprint_golden`) can assert
/// that the record the OUT-OF-PROCESS auditor computes is byte-identical to the
/// in-process one, instead of only asserting that it comes back `true`. A `bool`
/// says the auditor accepted; this says it accepted *the same protocol run*.
///
/// On a structural refusal the transcript never gets past its seed, so the
/// digest is a placeholder: it is meaningful only when the verdict is `true`.
pub fn verify_sound_inference_fs(
    stmt: &st::SoundInferenceStatement,
    proof: &ModelSoundProof,
) -> (bool, [u8; 32]) {
    verify_sound_inference_fs_sv(stmt, None, proof)
}

pub fn verify_sound_inference_fs_sv(
    stmt: &st::SoundInferenceStatement,
    sv: Option<&crate::stmt_v13::StatementBlock13>,
    proof: &ModelSoundProof,
) -> (bool, [u8; 32]) {
    verify_sound_inference_layers(
        stmt,
        sv,
        proof,
        &crate::resident::model::sound::LayerSource::Resident(&proof.layers),
    )
}

/// E-19: at version 4 the SiLU fields of the in-file statement are refused by
/// name unless they are the fixed values; versions below 4 are untouched.
fn silu_fields_refused(stmt_version: u8, stmt: &st::SoundInferenceStatement) -> bool {
    if zkml_verifier::fasr_next::base_version(stmt_version) < 4 {
        return false;
    }
    match crate::skel::v4v::refuse_v4_silu_fields(stmt) {
        Ok(()) => false,
        Err(r) => {
            eprintln!("{}", r.line());
            true
        }
    }
}

/// A `pcs_queries` the statement version does not fix is refused by name.
fn pcs_queries_refused(stmt_version: u8, stmt: &st::SoundInferenceStatement) -> bool {
    match st::pcs_queries_ok_at(stmt_version, stmt.pcs_queries) {
        Ok(()) => false,
        Err(why) => {
            eprintln!("REFUSED {why} (pcs_queries {})", stmt.pcs_queries);
            true
        }
    }
}

/// F-1 (CC-51): at exactly `0xF6` a statement frac that is not the fixed table value is refused by
/// name (`weight-derived frac override at statement 0xF6`); every other byte is untouched.
fn f1_fracs_refused(stmt_version: u8, stmt: &st::SoundInferenceStatement) -> bool {
    match st::f1_fracs_ok_at(stmt_version, stmt) {
        Ok(()) => false,
        Err(why) => {
            eprintln!("REFUSED {why}");
            true
        }
    }
}

/// T-FMAX (CC-52): at `0xF4` and `0xF6` a declared `num`, `av` or `x3` frac above its constant is
/// refused by name (`f(s) + 1` included); the O1 line prints the declared site fracs first. Every
/// other byte reads nothing and prints nothing.
fn site_fracs_refused(stmt_version: u8, stmt: &st::SoundInferenceStatement) -> bool {
    use zkml_verifier::frac_table_v6 as ft;
    if !ft::site_fmax_applies(stmt_version) {
        return false;
    }
    let declared: Vec<&st::DeclaredFracs> = stmt.layers.iter().map(|l| &l.declared).collect();
    if let Some(line) = ft::site_frac_o1_line(stmt_version, &declared) {
        eprintln!("{line}");
    }
    for (l, d) in declared.iter().enumerate() {
        if let Err(why) = ft::check_site_fracs_core(&ft::site_fmax_applies, ft::SITE_FRACS, stmt_version, l, d) {
            eprintln!("REFUSED {why}");
            return true;
        }
    }
    false
}

pub fn verify_sound_inference_streamed(
    stmt: &st::SoundInferenceStatement,
    proof: &ModelSoundProof,
    layers: &crate::resident::model::sound::LayerSource<'_>,
) -> bool {
    verify_sound_inference_layers(stmt, None, proof, layers).0
}

pub fn verify_sound_inference_streamed_sv(
    stmt: &st::SoundInferenceStatement,
    sv: Option<&crate::stmt_v13::StatementBlock13>,
    proof: &ModelSoundProof,
    layers: &crate::resident::model::sound::LayerSource<'_>,
) -> bool {
    verify_sound_inference_layers(stmt, sv, proof, layers).0
}

fn verify_sound_inference_layers(
    stmt: &st::SoundInferenceStatement,
    sv: Option<&crate::stmt_v13::StatementBlock13>,
    proof: &ModelSoundProof,
    layers: &crate::resident::model::sound::LayerSource<'_>,
) -> (bool, [u8; 32]) {

    if silu_fields_refused(crate::skel::stmt_version(), stmt) {
        return (false, NO_FS_DIGEST);
    }
    if !stmt.shape_ok() || layers.len() != stmt.layers.len() {
        return (false, NO_FS_DIGEST);
    }
    if pcs_queries_refused(crate::skel::stmt_version(), stmt) {
        return (false, NO_FS_DIGEST);
    }
    if f1_fracs_refused(crate::skel::stmt_version(), stmt) {
        return (false, NO_FS_DIGEST);
    }
    if site_fracs_refused(crate::skel::stmt_version(), stmt) {
        return (false, NO_FS_DIGEST);
    }
    let d = &stmt.dims;
    let adims = AttnHalfDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_dim_vars: d.n_dim_vars,
        n_q_heads: d.n_q_heads,
        n_kv_heads: d.n_kv_heads,
    };
    let ldims = LayerDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_ff_vars: d.n_ff_vars,
    };
    let hdims = HeadDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_vocab_vars: d.n_vocab_vars,
    };
    let rope_cfg = un_rope(&stmt.rope);

    // --- DERIVED, not declared. The four public constants the capture used to
    // --- carry are recomputed here from `dims` and the RoPE statement.
    let c_scale = crate::resident::attn::sound::c_scale_spec(adims);
    let tables = crate::resident::attn::sound::wide_exp_tables_spec(adims);
    // MEMOISED: `validate_exponent_rows` derives the same tables from the same
    // `RopeConfig` to hold the capture's declared copy to a spec, and both used
    // to sweep `powf`/`cos`/`sin` over the whole (S × d_head/2) grid. See
    // `RopeConfig::spec` for why this is a memo and not a parameter.
    let rope_spec = rope_cfg.spec();
    let (rope_c, rope_s) = (&rope_spec.cos, &rope_spec.sin);

    // --- owned buffers the borrowed views point into ---
    let pcs = LigeroPcs { queries: stmt.pcs_queries };
    // **THE PAD IS DERIVED FROM THE STATEMENT, NOT FROM THIS PROCESS'S
    // ENVIRONMENT.** This is the whole of the wire half of the per-commitment
    // hiding change: `stmt.hiding` says which CLASSES hide, each commitment is
    // built with its own class's answer, and `LigeroPcs::verify_ext` turns that
    // bit into a width with the public `(n_vars, T)`. The auditor never reads
    // `ZKML_PCS_HIDE`: it no longer exists: and never reads a width off the
    // proof.
    //
    // `shape_ok` has already refused an undefined bit in the mask, and
    // `hiding_is_a_promise_here` refuses, per opening, a declared pad the shape
    // cannot actually deliver.
    let (hide_w, hide_x0) = (stmt.hiding.weights(), stmt.hiding.x0());
    let x0_c = LigeroCommitment::with_hiding(stmt.x0_root, hide_x0);
    let w_unemb_c = LigeroCommitment::with_hiding(stmt.w_unemb_root, hide_w);
    // THE TOKEN BINDING, lifted from wire integers. `shape_ok` has already
    // refused an id list of the wrong length, an id outside the vocabulary, and
    // an out-of-range `out_pos`/`out_token`: every one of which is an `assert!`
    // further down (`public_onehot_eval`) rather than a refusal.
    let w_embed_c = LigeroCommitment::with_hiding(stmt.w_embed_root, hide_w);
    // `None` is the PRIVATE-PROMPT arm, derived from the statement's own shape ,
    // `shape_ok` has already refused it without `hiding.x0`. This is the only
    // place the arm is decided on the auditor's side; `ZKML_PRIVATE_PROMPT` is
    // the prover's knob and is not read here.
    let ids: Option<Vec<usize>> =
        stmt.token_ids.as_ref().map(|v| v.iter().map(|&i| i as usize).collect());
    // THE POSITION LIST IS DERIVED from `prompt_len` and the response length ,
    // `shape_ok` has already refused a span that runs off the end of the
    // sequence, an empty response and a token past the vocabulary.
    let out_claim = crate::resident::head::sound::OutputClaim {
        prompt_len: stmt.prompt_len as usize,
        response: stmt.response.iter().map(|&t| t as usize).collect(),
        // THE EOS STOP RULE's public set. `shape_ok` has already refused a span
        // that ends early without it and an id past the vocabulary; the head
        // re-checks the rule in the body, and ABSORBS the set.
        eos_ids: stmt.eos_ids.iter().map(|&t| t as usize).collect(),
    };
    let tok = crate::resident::model::sound::TokenBinding {
        w_embed_c: &w_embed_c,
        w_unemb_frac: stmt.w_unemb_frac,
        ids: ids.as_deref(),
        out: &out_claim,
    };

    let Some(silu_tables) = stmt
        .layers
        .iter()
        .map(|l| silu_table_of_format(l.silu_format))
        .collect::<Option<Vec<Vec<B>>>>()
    else {
        return (false, NO_FS_DIGEST);
    };
    let leaves: Vec<LayerLeafFracs> = stmt
        .layers
        .iter()
        .zip(&silu_tables)
        .map(|(l, tbl)| {
            leaves_in(
                &l.leaves,
                crate::scale::leaf_frac(tbl)
                    .expect("the public SiLU table is a bounded dyadic leaf by construction")
                    .get(),
            )
        })
        .collect();
    let mlp_tables: Vec<Table<B>> = stmt
        .layers
        .iter()
        .map(|l| Table {
            inputs: un_fev(&l.mlp_table_inputs),
            outputs: un_fev(&l.mlp_table_outputs),
        })
        .collect();
    let roots: Vec<(Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>, LigeroCommitment, LigeroCommitment, LigeroCommitment)> =
        stmt.layers
            .iter()
            .map(|l| {
                let c = |r: &Vec<[u8; 32]>| -> Vec<LigeroCommitment> {
                    r.iter().map(|root| LigeroCommitment::with_hiding(*root, hide_w)).collect()
                };
                (
                    c(&l.roots.wq),
                    c(&l.roots.wo),
                    c(&l.roots.wk),
                    c(&l.roots.wv),
                    LigeroCommitment::with_hiding(l.roots.gate, hide_w),
                    LigeroCommitment::with_hiding(l.roots.up, hide_w),
                    LigeroCommitment::with_hiding(l.roots.down, hide_w),
                )
            })
            .collect();

    let silu_owned: Vec<_> = stmt
        .layers
        .iter()
        .zip(&silu_tables)
        .map(|(l, tbl)| {
            crate::resident::mlp::sound::silu_spec_of(
                tbl,
                crate::resident::mlp::sound::SiluIndexSpec {
                    gate_frac: l.silu_index.gate_frac,
                    gate_shift: l.silu_index.gate_shift,
                },
            )
        })
        .collect();
    let silu_specs: Vec<&dyn Fn(B) -> B> =
        silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();

    let views: Vec<LayerVerifyView<'_>> = stmt
        .layers
        .iter()
        .zip(&roots)
        .zip(&mlp_tables)
        .map(|((l, (wq, wo, wk, wv, gate, up, down)), table)| LayerVerifyView {
            wq,
            wo,
            wk,
            wv,
            gate,
            up,
            down,
            declared: declared_in(&l.declared),
            constants: AttnConstantsRef {
                c_scale,
                rope_c,
                rope_s,
                tables: &tables,
            },
            table,
        })
        .collect();

    if !lr1_ok(stmt.hiding.weights(), proof.head.logit_rows_c.is_some()) {
        eprintln!("REFUSED LR-1: plaintext logit rows while the statement hides the weights");
        return (false, NO_FS_DIGEST);
    }

    let sb13 = match crate::stmt_v13::screen(sv, &stmt.rope, &rope_cfg, &rope_spec, &silu_tables) {
        Ok(b) => b,
        Err(why) => {
            eprintln!("statement version: {why}");
            return (false, NO_FS_DIGEST);
        }
    };
    if sb13.is_some() != crate::stmt_v13::port_stmt_v3() {
        eprintln!("statement version: SB13 and the process fp8 grid disagree");
        return (false, NO_FS_DIGEST);
    }
    if let Some(why) = crate::stmt_v13::design_l_refusal(sb13.is_some()) {
        eprintln!("{why}");
        return (false, NO_FS_DIGEST);
    }
    let mut t = Transcript::new(st::SOUND_INFERENCE_LABEL);
    // Version 4: the first event is `SB14`, from the version-4 verifier.
    if crate::skel::v4port::active() {
        if crate::skel::v4drv::absorb_sb14(&mut t).is_none() {
            return (false, NO_FS_DIGEST);
        }
    } else {
        crate::stmt_v13::absorb_first(&mut t, sb13.as_deref());
    }
    let ok = crate::resident::model::sound::verify_model_sound_views(
        &pcs,
        &x0_c,
        stmt.x0_frac,
        &w_unemb_c,
        tok,
        &views,
        adims,
        ldims,
        hdims,
        un_fe2(stmt.logits_value),
        &mut t,
        proof,
        layers,
        &silu_specs,
        &leaves,
        &rope_cfg,
        stmt.hiding.activations(),
    );
    // READ-ONLY (`digest` clones the state), and taken AFTER the verdict, so it
    // cannot perturb a single challenge: `transcript::tests::
    // the_fs_digest_does_not_perturb_the_transcript`.
    (ok, t.digest())
}

/// Rule LR-1 (spec v1.3.1 10.16): with hiding weights the committed logit-row
/// arm is mandatory; with weights in clear either arm is the statement's.
pub fn lr1_ok(weights_hide: bool, committed_rows: bool) -> bool {
    !weights_hide || committed_rows
}

/// The digest [`verify_sound_inference_fs`] returns when it refused STRUCTURALLY,
/// before a transcript existed. Not a digest of anything; never assert on it.
const NO_FS_DIGEST: [u8; 32] = [0u8; 32];
