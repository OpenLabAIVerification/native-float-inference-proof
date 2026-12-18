use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::lookup::Table;
use crate::resident::attn::sound::{c_scale_spec, causal_mask_spec, wide_exp_tables_spec, AttnHalfDims};
use crate::resident::model::sound::{AttnConstantsRef, DeclaredLayerFracs, LayerLeafFracs};
use crate::resident::model::train_sound as tr;
use crate::rope::RopeConfig;
use crate::resident::model::faithful_inference::InferenceDims;
use crate::shard_bind::{TokenCommitment, TokenOpening};
use crate::stark::norm::RmsNormParams;
use crate::transcript::Transcript;
use crate::wide_exp::WideExpTables;

use zkml_verifier::train_step as st;

type B = Goldilocks;

fn fe(v: B) -> zkml_verifier::Fe {
    use ark_ff::PrimeField;
    v.into_bigint().0[0]
}
fn fev(v: &[B]) -> Vec<zkml_verifier::Fe> {
    v.iter().map(|x| fe(*x)).collect()
}
fn un_fev(v: &[zkml_verifier::Fe]) -> Vec<B> {
    v.iter().map(|x| B::from(*x)).collect()
}

fn rms_out(p: &RmsNormParams) -> st::RmsParams {
    st::RmsParams {
        n_col: p.n_col,
        in_frac: p.in_frac,
        r_frac: p.r_frac,
        eps_magnitude: p.eps_magnitude,
        accuracy_bits: p.accuracy_bits,
    }
}
fn rms_in(p: &st::RmsParams) -> RmsNormParams {
    RmsNormParams {
        n_col: p.n_col,
        in_frac: p.in_frac,
        r_frac: p.r_frac,
        eps_magnitude: p.eps_magnitude,
        accuracy_bits: p.accuracy_bits,
    }
}

fn declared_out(d: &DeclaredLayerFracs) -> zkml_verifier::sound_inference::DeclaredFracs {
    zkml_verifier::sound_inference::DeclaredFracs {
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
fn declared_in(d: &zkml_verifier::sound_inference::DeclaredFracs) -> DeclaredLayerFracs {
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

fn table_out(t: &Table<B>) -> st::TableStatement {
    st::TableStatement { inputs: fev(&t.inputs), outputs: fev(&t.outputs) }
}
fn table_in(t: &st::TableStatement) -> Table<B> {
    Table { inputs: un_fev(&t.inputs), outputs: un_fev(&t.outputs) }
}

fn rope_out(c: &RopeConfig) -> zkml_verifier::sound_inference::RopeStatement {
    zkml_verifier::sound_inference::RopeStatement {
        n_seq_vars: c.n_seq_vars,
        n_dim_vars: c.n_dim_vars,
        q_base: c.q_base,
        theta_base: c.theta_base,
        llama3_scaling: c
            .llama3_scaling
            .map(|s| (s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position)),
        table_format: match c.table_format {
            crate::rope::RopeTableFormat::Bf16 => 1,
            crate::rope::RopeTableFormat::Fp8 => 0,
            // Statement v1.3 formats; `TrainStepStatement::shape_ok` refuses them.
            crate::rope::RopeTableFormat::Fp8Cr => 2,
            crate::rope::RopeTableFormat::Bf16Cr => 3,
        },
    }
}

/// **THE PROVER'S LIFT.** Everything an auditor must be handed, taken off the
/// objects the prover already holds.
///
/// `silu` is the public SiLU spec pair as three integers
/// ([`tr::TrainSiluSpec`]); the caller derives it with `tr::train_silu_spec_of`,
/// or names the format directly when it already knows which public table the
/// forward ran.
pub fn train_statement_of(
    pcs: &LigeroPcs,
    c: &tr::TrainStepCommitments,
    pubp: &tr::TrainStepPublic<'_>,
    silu: tr::TrainSiluSpec,
) -> st::TrainStepStatement {
    let d = pubp.dims;
    let layers = pubp
        .layers
        .iter()
        .enumerate()
        .map(|(l, v)| {
            let lc = &c.layers[l];
            st::TrainLayerStatement {
                roots: zkml_verifier::sound_inference::LayerRoots {
                    wq: lc.wq.iter().map(|x| x.root).collect(),
                    wo: lc.wo.iter().map(|x| x.root).collect(),
                    wk: lc.wk.iter().map(|x| x.root).collect(),
                    wv: lc.wv.iter().map(|x| x.root).collect(),
                    gate: lc.gate.root,
                    up: lc.up.root,
                    down: lc.down.root,
                },
                declared: declared_out(&v.declared),
                leaves: zkml_verifier::sound_inference::LeafFracs {
                    wq: pubp.leaves[l].wq.clone(),
                    wo: pubp.leaves[l].wo.clone(),
                    wk: pubp.leaves[l].wk.clone(),
                    wv: pubp.leaves[l].wv.clone(),
                    gate: pubp.leaves[l].gate,
                    up: pubp.leaves[l].up,
                    down: pubp.leaves[l].down,
                },
                silu_leaf: pubp.leaves[l].silu,
                attn_rms: rms_out(&pubp.attn_rms[l]),
                mlp_rms: rms_out(&pubp.mlp_rms[l]),
                mlp_table: table_out(v.table),
                deriv_table: table_out(&pubp.deriv_tables[l]),
            }
        })
        .collect();
    st::TrainStepStatement {
        pcs_queries: pcs.queries,
        dims: zkml_verifier::sound_inference::Dims {
            n_s_vars: d.n_s_vars,
            n_model_vars: d.n_model_vars,
            n_ff_vars: d.n_ff_vars,
            n_dim_vars: d.n_dim_vars,
            n_q_heads: d.n_q_heads,
            n_kv_heads: d.n_kv_heads,
            n_vocab_vars: d.n_vocab_vars,
        },
        n_layers: d.n_layers,
        rope: rope_out(pubp.rope_cfg),
        step: pubp.step,
        tokens_digest: pubp.tokens.digest,
        tokens_len: pubp.tokens.n_tokens,
        lr: fe(pubp.lr),
        lr_frac: pubp.lr_frac,
        master_frac: pubp.master_frac,
        softmax_frac: pubp.softmax_frac,
        x0_frac: pubp.x0_frac,
        head_rms: rms_out(&pubp.head_rms),
        head_wide_exp: st::WideExpStatement {
            digit_bits: pubp.head_tables.cfg.digit_bits,
            num_digits: pubp.head_tables.cfg.num_digits,
            frac_bits: pubp.head_tables.cfg.frac_bits,
            out_frac_bits: pubp.head_tables.cfg.out_frac_bits,
        },
        sum_exp_int: pubp.sum_exp_int.to_vec(),
        sum_exp_field: fev(pubp.sum_exp_field),
        silu_format: silu.format,
        silu_index: zkml_verifier::sound_inference::SiluIndex {
            gate_frac: silu.idx.gate_frac,
            gate_shift: silu.idx.gate_shift,
        },
        emb_root: c.emb.root,
        x_final_root: c.x_final.root,
        x0_root: c.x0.as_ref().map(|x| x.root),
        next_roots: c.next.as_ref().map(|n| n.iter().map(|x| x.root).collect()),
        layers,
    }
}

/// **THE AUDITOR ENTRY POINT.** A statement that provably contains no prover
/// handle, a decoded proof, and the batch: nothing else.
///
/// Returns `false` on any structural refusal as well as any arithmetic one: the
/// same total-predicate contract the in-process verifier has. It builds its own
/// transcript from [`st::TRAIN_STEP_LABEL`], a protocol constant rather than a
/// statement field, so no wire byte reaches a transcript seed.
pub fn verify_train_step_statement(
    stmt: &st::TrainStepStatement,
    proof: &tr::TrainStepProof,
    tokens: &TokenOpening<'_>,
    policy: tr::VerifyPolicy,
) -> bool {
    if !stmt.shape_ok() || proof.layers.len() != stmt.n_layers {
        return false;
    }
    let d = stmt.dims;
    let dims = InferenceDims {
        n_layers: stmt.n_layers,
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_ff_vars: d.n_ff_vars,
        n_dim_vars: d.n_dim_vars,
        n_q_heads: d.n_q_heads,
        n_kv_heads: d.n_kv_heads,
        n_vocab_vars: d.n_vocab_vars,
    };
    let adims = AttnHalfDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_dim_vars: d.n_dim_vars,
        n_q_heads: d.n_q_heads,
        n_kv_heads: d.n_kv_heads,
    };
    let rope_cfg = zkml_reduction::verifier_boundary::un_rope(&stmt.rope);

    // --- DERIVED, not declared. All four used to ride in the capture.
    let c_scale = c_scale_spec(adims);
    let tables = wide_exp_tables_spec(adims);
    let (rc, rs) = rope_cfg.tables::<B>();
    let (rope_c, rope_s) = (rc.evals, rs.evals);

    // --- the SiLU pair, rebuilt from a DEFINITION instead of arriving as two
    // --- function pointers.
    let spec = tr::TrainSiluSpec {
        format: stmt.silu_format,
        idx: crate::resident::mlp::sound::SiluIndexSpec {
            gate_frac: stmt.silu_index.gate_frac,
            gate_shift: stmt.silu_index.gate_shift,
        },
    };
    let (Some(silu_fwd), Some(silu_prime)) = (spec.forward(), spec.derivative()) else {
        return false;
    };

    // --- owned buffers the borrowed views point into ---
    let pcs = LigeroPcs { queries: stmt.pcs_queries };
    let mlp_tables: Vec<Table<B>> = stmt.layers.iter().map(|l| table_in(&l.mlp_table)).collect();
    let deriv_tables: Vec<Table<B>> = stmt.layers.iter().map(|l| table_in(&l.deriv_table)).collect();
    let attn_rms: Vec<RmsNormParams> = stmt.layers.iter().map(|l| rms_in(&l.attn_rms)).collect();
    let mlp_rms: Vec<RmsNormParams> = stmt.layers.iter().map(|l| rms_in(&l.mlp_rms)).collect();
    let leaves: Vec<LayerLeafFracs> = stmt
        .layers
        .iter()
        .map(|l| LayerLeafFracs {
            wq: l.leaves.wq.clone(),
            wo: l.leaves.wo.clone(),
            wk: l.leaves.wk.clone(),
            wv: l.leaves.wv.clone(),
            gate: l.leaves.gate,
            up: l.leaves.up,
            down: l.leaves.down,
            silu: l.silu_leaf,
        })
        .collect();

    let head_cfg = crate::wide_exp::WideExpConfig {
        digit_bits: stmt.head_wide_exp.digit_bits,
        num_digits: stmt.head_wide_exp.num_digits,
        frac_bits: stmt.head_wide_exp.frac_bits,
        out_frac_bits: stmt.head_wide_exp.out_frac_bits,
    };
    if !head_cfg.is_admissible() {
        return false;
    }
    let head_tables = WideExpTables::<B>::new(head_cfg);
    let sum_exp_field = un_fev(&stmt.sum_exp_field);

    // **NO HIDING ON THE TRAINING BOUNDARY**, and it is a statement rather than an
    // omission: `TrainStepStatement` carries no `HidingPolicy`, so there is nothing
    // for an auditor to derive a pad width from, so every commitment here is
    // `open`. Training is parked; when it is not, the field and this lookup are the
    // same two lines the inference boundary has.
    let commitments = tr::TrainStepCommitments {
        emb: LigeroCommitment::open(stmt.emb_root),
        x_final: LigeroCommitment::open(stmt.x_final_root),
        x0: stmt.x0_root.map(LigeroCommitment::open),
        layers: stmt
            .layers
            .iter()
            .map(|l| tr::LayerMasterCommitments {
                wq: l.roots.wq.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                wo: l.roots.wo.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                wk: l.roots.wk.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                wv: l.roots.wv.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                gate: LigeroCommitment::open(l.roots.gate),
                up: LigeroCommitment::open(l.roots.up),
                down: LigeroCommitment::open(l.roots.down),
            })
            .collect(),
        next: stmt
            .next_roots
            .as_ref()
            .map(|n| n.iter().map(|&root| LigeroCommitment::open(root)).collect()),
    };

    let views: Vec<tr::TrainLayerView<'_>> = stmt
        .layers
        .iter()
        .enumerate()
        .map(|(l, ls)| tr::TrainLayerView {
            declared: declared_in(&ls.declared),
            constants: AttnConstantsRef {
                c_scale,
                rope_c: &rope_c,
                rope_s: &rope_s,
                tables: &tables,
            },
            table: &mlp_tables[l],
        })
        .collect();

    let pubp = tr::TrainStepPublic {
        dims,
        lr: B::from(stmt.lr),
        lr_frac: stmt.lr_frac,
        master_frac: stmt.master_frac,
        softmax_frac: stmt.softmax_frac,
        x0_frac: stmt.x0_frac,
        step: stmt.step,
        tokens: TokenCommitment { digest: stmt.tokens_digest, n_tokens: stmt.tokens_len },
        layers: views,
        attn_rms: &attn_rms,
        mlp_rms: &mlp_rms,
        head_rms: rms_in(&stmt.head_rms),
        deriv_tables: &deriv_tables,
        silu_spec: &*silu_fwd,
        silu_prime_spec: &*silu_prime,
        sum_exp_int: &stmt.sum_exp_int,
        sum_exp_field: &sum_exp_field,
        head_tables: &head_tables,
        leaves: &leaves,
        rope_cfg: &rope_cfg,

        joins: tr::Joins::ALL,
    };

    let mut t = Transcript::new(st::TRAIN_STEP_LABEL);
    tr::verify_train_step_sound_with_policy(
        &pcs,
        &commitments,
        &pubp,
        tokens,
        &mut t,
        proof,
        policy,
    )
    .is_some()
}
