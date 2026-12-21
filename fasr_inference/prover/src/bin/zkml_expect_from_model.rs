mod expect_parts;

use expect_parts::{fracs, print_run_pin, register};
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::resident::attn::sound::n_head_vars;
use zkml_proto::toy_model::{env_or, ToyModel};
use zkml_verifier::expectation::{LayerExpectation, ModelExpectation, PinMode};
use zkml_verifier::sound_inference::{Dims, LayerRoots, MIN_PCS_QUERIES};
use zkml_verifier::Root;

/// Commit one polynomial and keep only the root. The prover state is dropped
/// immediately: an auditor derives commitments, it never opens them.
///
/// `hide` is the REGISTRAR's arm (`--register`): a registered root is a hiding
/// root, drawn with the pad `zkml_proto::hide_seed` derives from
/// `ZKML_HIDE_SEEDS`, which is what makes it the SAME root the prover's own
/// commit will produce. An auditor re-deriving an OPEN-weights expectation passes
/// `false` and this is the call it always was.
///
/// **THE REGISTERED SCOPE**, the registrar's half of it: a derived pad is opt-in
/// per COMMITMENT (`zkml_proto::hide_seed::registered_scope`), and every tensor
/// that reaches this function is one the registration publishes. Without the
/// guard the roots here would be fresh OS entropy and the file would pin a
/// commitment no prover can ever produce: which is `--register`'s one job.
fn root(pcs: &LigeroPcs, evals: &[B], n_vars: usize, hide: bool) -> Root {
    let pad = zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide);
    let _registered = zkml_proto::hide_seed::registered_scope();
    let (_prover, c) = pcs.commit_with_pad(evals, n_vars, pad);
    c.root
}

/// The FUSED attention-projection commitment: the head slices concatenated,
/// zero-padded to a power-of-two block count, head index in the HIGH vars.
///
/// This mirrors `resident::model::sound::commit_heads`, which is private to the
/// prover. That is deliberate rather than an oversight to fix: the layout is
/// public protocol, the auditor's job is to reproduce it from the spec, and a
/// drift between the two shows up as a REFUSED round trip rather than as two
/// halves of one function agreeing with themselves.
fn fused_root(pcs: &LigeroPcs, heads: &[Vec<B>], n_vars: usize, hide: bool) -> Root {
    let hv = n_head_vars(heads.len());
    let mut fused = vec![B::from(0u64); (1usize << n_vars) << hv];
    for (h, e) in heads.iter().enumerate() {
        assert_eq!(e.len(), 1usize << n_vars, "head slice shape");
        fused[h << n_vars..(h + 1) << n_vars].copy_from_slice(e);
    }
    root(pcs, &fused, n_vars + hv, hide)
}

/// Named refusal of the exact DEV byte `0xF6` outside its `--registered` arm (S0b-Z Z1 made
/// `base_version(0xF6) == 4`).
///
/// The version-4 MR14 block below is keyed on the exact byte (`expect_arm`), so a `0xF6` statement
/// never takes the version-4 arm. The legacy open-weights writer, `--register` and `--rotate` make
/// a fitted-frac artefact that is wrong for `0xF6` (spec r2 2.2, R-W2). They are refused here,
/// before the model is built. The Z2a MR14 writer (`--registered`) is the only `0xF6` arm.
/// `0x04`, `0xF4` and `0xF5` are unchanged.
pub const NAME_EXPECT_V6ZK_NOT_WRITTEN: &str =
    "REFUSED statement 0xF6 writes only the --registered MR14 arm (site ExpectTool)";

/// True only when `args` hold `--registered` and neither `--register` nor `--rotate`.
fn v6zk_registered_only(args: &[String]) -> bool {
    let has = |f: &str| args.iter().any(|a| a == f);
    has("--registered") && !has("--register") && !has("--rotate")
}

fn main() {

    zkml_proto::no_core::enforce_for_tool(false);
    if std::env::args().nth(1).as_deref() == Some("--nocore-check") {
        std::process::exit(0);
    }
    zkml_proto::runtime::init_rayon_pool();
    if zkml_verifier::fasr_next::is_v6zk(zkml_proto::stmt_v13::version_from_env())
        && !v6zk_registered_only(&std::env::args().collect::<Vec<_>>())
    {
        eprintln!("{NAME_EXPECT_V6ZK_NOT_WRITTEN}");
        std::process::exit(2);
    }
    // The fp8 grid of the statement version, before the model is built.
    zkml_proto::stmt_v13::apply_grid_from_env(false);
    let mut path: Option<String> = None;
    let mut response: Option<Vec<u32>> = None;
    let mut prompt_len: Option<u32> = None;
    let mut eos_ids: Vec<u32> = Vec::new();
    let mut register: Option<String> = None;
    let mut registered: Option<String> = None;
    let mut rotate: Option<String> = None;
    let mut from_seed: Option<String> = None;
    let mut private_prompt = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let num = |k: &str, v: Option<String>| -> u32 {
            v.and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("{k} needs a non-negative integer"))
        };
        match a.as_str() {
            // THE RESPONSE THE AUDITOR WAS SHOWN, comma-separated, in order.
            // `--out-token N` stays as the one-token spelling.
            "--response" => {
                let v = args.next().expect("--response needs a comma-separated token list");
                response = Some(
                    v.split(',')
                        .map(|x| x.trim().parse::<u32>().expect("--response takes token ids"))
                        .collect(),
                )
            }
            "--out-token" => response = Some(vec![num("--out-token", args.next())]),
            "--prompt-len" => prompt_len = Some(num("--prompt-len", args.next())),
            // **THE EOS SET THE AUDITOR LICENSES.** Comma-separated ids, empty
            // by default, which pins "the claimed span must fill the window".
            // It is the auditor's parameter and not the checkpoint's: the
            // verifier evaluates the stop rule against the STATEMENT's copy, so
            // an unpinned set is a set the prover chose: name the token you
            // wanted to stop on and the rule is satisfied. Take it from the
            // prover's `EOS_IDS=` line only to CHECK it against the one you
            // meant to allow.
            //
            // **CANONICALISED: sorted, deduplicated.** It is a SET; the rule
            // reads it with `contains` and this expectation compares it with
            // `!=`, so without a canonical form `--eos-ids 128009,128001` and a
            // prover's `128001,128009` are the same rule and a refusal by name.
            // The prover canonicalises identically and the verifier requires
            // strictly increasing, so the order typed here is not a parameter.
            "--eos-ids" => {
                let v = args.next().expect("--eos-ids needs a comma-separated token list");
                eos_ids = v
                    .split(',')
                    .filter(|x| !x.trim().is_empty())
                    .map(|x| x.trim().parse::<u32>().expect("--eos-ids takes token ids"))
                    .collect();
                eos_ids.sort_unstable();
                eos_ids.dedup();
            }
            // THE OWNER'S ARM. Writes a registration instead of an expectation.
            "--register" => register = args.next(),
            // THE OWNER'S ROTATION ARM: write one link file per committed tensor,
            // from the commitments under `--from-seed` to the ones under
            // `ZKML_HIDE_SEEDS`, in the chain's canonical root order.
            "--rotate" => rotate = args.next(),
            "--from-seed" => from_seed = args.next(),
            // THE CLOSED-WEIGHTS AUDITOR'S ARM. Reads one.
            "--registered" => registered = args.next(),
            // **THE PRIVATE-PROMPT AUDITOR'S ARM, and it READS NO TOKEN IDS.**
            // The expectation asks for a statement that names no prompt and
            // whose `x0` commitment hides; `x0_root` is left zero and is not
            // compared. Everything else: the whole model, `prompt_len`,
            // `response`, both policy floors: is pinned exactly as before.
            "--private-prompt" => private_prompt = true,
            other if other.starts_with("--") => panic!("unknown option `{other}`"),
            other => path = Some(other.to_string()),
        }
    }
    assert!(
        [register.is_some(), registered.is_some(), rotate.is_some()].iter().filter(|b| **b).count() <= 1,
        "--register WRITES a registration and --rotate writes the links that extend it (both the \
         owner's job, from the weights); --registered READS a registration (the auditor's job, \
         without them). Doing two of them in one process would be one party playing both roles, \
         which is the arrangement this whole route exists to avoid."
    );
    let path = path.unwrap_or_else(|| "/tmp/zkml_model.zkexp".into());
    // REQUIRED, not defaulted. This is the one field the auditor is ASSERTING
    // rather than deriving, and a silent default of 0 turns "you forgot the
    // flag" into a refusal that reads "the prover claimed a different token".
    let response = response.unwrap_or_else(|| {
        // …except under `--register` / `--rotate`, which write no claim: both are
        // about the MODEL, and the response is what an auditor is later told.
        if register.is_some() || rotate.is_some() {
            return vec![0];
        }
        panic!(
            "--response <t0,t1,...> (or --out-token <n> for a one-token claim) is REQUIRED: it \
             is the RESPONSE you are being asked to believe, and the proof is what has to \
             establish it. The prover advertises it on its `RESPONSE=` line; take it from there \
             and NOT from the proof file."
        )
    });

    // `from_env_or_zkll`, not `from_env`: with `ZKML_LLAMA_ZKLL` set the auditor
    // derives its roots from ITS OWN COPY OF THE REAL CHECKPOINT, which is the
    // arrangement this whole binary describes and until now could only
    // rehearse. Unset, it IS `from_env` and every byte written is unmoved.
    let mut m = ToyModel::from_env_or_zkll();
    let d = m.dims;
    let (nm, nd, nf) = (d.n_model_vars, d.n_dim_vars, d.n_ff_vars);
    // The auditor's OWN soundness policy. Defaults to the protocol floor; raising
    // it is how an auditor demands more Ligero columns than the protocol's
    // minimum, and `check` treats it as a floor rather than a pin so a stronger
    // proof is never refused for being stronger.
    //
    // `queries` here is INERT: `LigeroPcs::commit_owned` derives the row/column
    // split from `n_vars` alone and never reads it, so the roots an auditor
    // derives do not depend on knowing the prover's query count. Only
    // `min_pcs_queries`, which is written into the file, is a policy choice.
    let pcs = LigeroPcs::shipped();
    let min_pcs_queries = env_or("ZKML_MIN_PCS_QUERIES", MIN_PCS_QUERIES);
    // THE AUDITOR'S PROTOCOL POLICY, defaulting to the epoch of the code that
    // derived this file: "I require a verifier at least as good as the one I
    // built these roots with". It is compared against the VERIFIER's own
    // `wire::SOUNDNESS_EPOCH`, never against anything in the proof.
    let min_soundness_epoch =
        env_or("ZKML_MIN_SOUNDNESS_EPOCH", zkml_verifier::wire::SOUNDNESS_EPOCH as usize) as u32;
    // **THE PROFILE THIS FILE WAS PRODUCED UNDER**, written into it so the
    // auditor's `zkml_verify_file` takes its effective flag bundle FROM THE FILE
    // rather than from whatever is in that auditor's shell.
    let profile = zkml_reduction::privacy_profile::active();
    zkml_reduction::privacy_profile::print_profile_line();
    // DEFAULT = the whole sequence is prompt, i.e. the one-token claim at the
    // last position. `R` is `response.len()` and the two together derive the
    // claimed positions; nothing hands a position LIST.
    let prompt_len = prompt_len.unwrap_or((d.s() - response.len() + 1) as u32);

    let fed = (prompt_len as usize).min(d.s());
    if fed < d.s() {
        let (s, dm, vocab) = (d.s(), d.dm(), d.vocab());
        for (i, &t) in response.iter().enumerate() {
            assert!(
                (t as usize) < vocab,
                "--response token {t} at claimed position {} is past the vocabulary 2^{} — an \
                 expectation that cannot be embedded is not an expectation",
                fed - 1 + i,
                d.n_vocab_vars
            );

            let pos = fed + i;
            if i + 1 == response.len() || pos >= s {
                break;
            }
            m.token_ids[pos] = t as usize;
        }

        for pos in (fed + response.len() - 1).min(s)..s {
            m.token_ids[pos] = 0;
        }
        m.x0 = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| m.w_embed[k * vocab + m.token_ids[i]])
            .collect();
    }

    // NOT READ under `--private-prompt`: an auditor that does not hold the
    // prompt cannot supply one, and one that does must not, or the file it writes
    // pins the very thing it asked to be kept.
    let token_ids: Option<Vec<u32>> =
        (!private_prompt).then(|| m.token_ids.iter().map(|&i| i as u32).collect());

    // **STATEMENT VERSION 4** (spec 11.1, 11.4): the auditor-held items are the
    // `SB14` record (row 6 zero under private weights, `n_g`), the design 0x18,
    // the C2' mode and the pins `MR14`, `BR14`. The screen runs here, before
    // any commit; there are no port Ligero roots to derive, so the weight roots
    // of the file are zero and `--register` has no seed to need.
    // The writer has 2 exact arms (spec 2.2): the unchanged version-4 block at `0x04`, `0xF4`, `0xF5`
    // and the registration block (`MR14`, `REG14`, `RT14`) at `0xF6` only. `base_version` collapses
    // all 4 bytes to version 4 and does not choose the arm.
    let v4s = (zkml_verifier::registration_v4::v6zk::expect_arm(zkml_proto::stmt_v13::version_from_env())
        == zkml_verifier::registration_v4::v6zk::ExpectArm::V4Pins)
        .then(|| {
        use zkml_proto::stmt_v13 as sv;
        if rotate.is_some() {
            eprintln!("--rotate has nothing to rotate at statement version 4: no Ligero root exists");
            std::process::exit(2);
        }
        let hiding = zkml_proto::resident::model::sound::hiding_from_env();
        let mode = zkml_proto::expect_v14::mode_of_policy(hiding).unwrap_or_else(|r| {
            eprintln!("{}", r.line());
            std::process::exit(2)
        });
        // The design and the policy are refused before the pin file is read.
        let design = sv::design_from_env();
        let rec = sv::record_from_env(&m.rope, &m.silu);
        let row6 = rec.sb13.as_ref().map_or([0u8; 32], |b| b.weights_sha256);
        let facts = sv::auditor_facts_v14(
            design,
            hiding,
            token_ids.is_some(),
            rec.n_g.unwrap_or(0),
            d.n_layers as u32,
            mode,
        );
        if let Err(r) = zkml_verifier::statement_v14::screen_with_block(&facts, &row6) {
            eprintln!("{}", r.line());
            std::process::exit(2);
        }
        (rec, design, mode)
    });

    if let Some(rp) = &registered {
        register::write_registered_expectation(
            &path,
            rp,
            &m,
            v4s.as_ref(),
            min_soundness_epoch,
            min_pcs_queries,
            profile,
            token_ids,
            prompt_len,
            response,
            eos_ids,
        );
        return;
    }

    // **THE OWNER'S ROTATION ARM.** A registered commitment runs out of openings
    // (`K_MAX_OPENINGS` in its LIFETIME); the owner then commits the same tensors
    // under a FRESH seed and publishes, per tensor, a link proving the two hold
    // the same thing. The auditor keeps its original registration and walks the
    // chain (`zkml_verify_file --links`).
    if let Some(dir) = &rotate {
        register::run_rotation(dir, from_seed.as_ref(), &m, &pcs);
        return;
    }

    // A REGISTERED root is a HIDING root, and it is only reproducible because the
    // pad is derived from `ZKML_HIDE_SEEDS` (`zkml_proto::hide_seed`). Without the
    // seed every root below would be fresh OS entropy: the file would decode, look
    // exactly right, and pin a commitment no prover will ever produce again.
    let hide = register.is_some();
    if hide && v4s.is_none() {
        assert!(
            zkml_proto::hide_seed::master_seed().is_some(),
            "--register needs ZKML_HIDE_SEEDS=<file>. A registration publishes the roots of ONE \
             hiding commitment that every later proof REUSES, and a pad drawn from the OS is \
             different on every commit — the roots would be unreproducible and no proof could \
             ever match them. Point the flag at the same secret the prover will use."
        );
    }

    // F-1 (CC-51): at 0xF6/0xF7 the auditor reads NO weight to set a frac and writes NO frac
    // field (the in-file "absent" value), and a header scale or x0_frac outside the F-1 table is
    // refused by name instead of being fitted. Every other byte derives the fitted fracs as before.
    let stmt_b = zkml_proto::stmt_v13::version_from_env();
    if let Err(why) = fracs::f1_scale_check_at(stmt_b, || fracs::scale_rows(&m))
        .map_err(|v| zkml_verifier::frac_table_v6::f1_violation_line(&v))
        .and_then(|()| fracs::unemb_within_f1_at(stmt_b, || fracs::w_unemb_frac(&m)))
        .and_then(|()| zkml_verifier::frac_table_v6::check_x0_frac_at(stmt_b, m.x0_frac))
    {
        eprintln!("REFUSED {why}");
        std::process::exit(2);
    }
    let leaves = fracs::layer_leaves_at(stmt_b, || fracs::layer_leaves(&m))
        .unwrap_or_else(|| zkml_verifier::expectation::leaf_check::absent_leaves(d.n_layers));

    // Version 4 has no port Ligero root: the weight roots are zero and the
    // roots that count are the pins `MR14` and `BR14` below.
    let zero = [0u8; 32];
    let layers: Vec<LayerExpectation> = if v4s.is_some() {
        leaves
            .into_iter()
            .map(|leaves| LayerExpectation {
                roots: LayerRoots {
                    wq: vec![zero],
                    wo: vec![zero],
                    wk: vec![zero],
                    wv: vec![zero],
                    gate: zero,
                    up: zero,
                    down: zero,
                },
                leaves,
            })
            .collect()
    } else {
        m.field_weights()
            .iter()
            .zip(leaves)
            .map(|(lw, leaves)| LayerExpectation {
                roots: LayerRoots {
                    wq: vec![fused_root(&pcs, &lw.wq, nm + nd, hide)],
                    wo: vec![fused_root(&pcs, &lw.wo, nd + nm, hide)],
                    wk: vec![fused_root(&pcs, &lw.wk, nm + nd, hide)],
                    wv: vec![fused_root(&pcs, &lw.wv, nm + nd, hide)],
                    gate: root(&pcs, &lw.gate, nm + nf, hide),
                    up: root(&pcs, &lw.up, nm + nf, hide),
                    down: root(&pcs, &lw.down, nm + nf, hide),
                },
                leaves,
            })
            .collect()
    };
    let v4_pins = v4s.as_ref().filter(|_| register.is_none()).map(|(rec, _, mode)| {
        zkml_proto::expect_v14::pins(&m, 1, *mode, rec.stmt_version).unwrap_or_else(|w| {
            eprintln!("{w}");
            std::process::exit(2)
        })
    });

    let e = ModelExpectation {
        min_soundness_epoch,
        pin: PinMode::Derived,
        profile,
        dims: Dims {
            n_s_vars: d.n_s_vars,
            n_model_vars: nm,
            n_ff_vars: nf,
            n_dim_vars: nd,
            n_q_heads: d.n_q_heads,
            n_kv_heads: d.n_kv_heads,
            n_vocab_vars: d.n_vocab_vars,
        },
        rope: zkml_proto::verifier_boundary::rope_statement(&m.rope),
        // ZERO under `--private-prompt`, and not compared there: `x0_root` is
        // derived by EMBEDDING the prompt, so writing the auditor's own
        // embedding into a file that claims not to know the prompt would put
        // back exactly what the arm removes.
        x0_root: if private_prompt || v4s.is_some() {
            [0u8; 32]
        } else {
            root(&pcs, &m.x0, d.n_s_vars + nm, false)
        },
        x0_frac: fracs::x0_frac_at(stmt_b, || fracs::x0_frac(&m)).unwrap_or(zkml_verifier::expectation::leaf_check::ABSENT_FRAC),
        w_unemb_root: if v4s.is_some() { zero } else { root(&pcs, &m.w_unemb, nm + d.n_vocab_vars, hide) },
        w_unemb_frac: fracs::w_unemb_frac_at(stmt_b, || fracs::w_unemb_frac(&m)).unwrap_or(zkml_verifier::expectation::leaf_check::ABSENT_FRAC),
        w_embed_root: if v4s.is_some() { zero } else { root(&pcs, &m.w_embed, nm + d.n_vocab_vars, hide) },
        token_ids,
        prompt_len,
        response,
        eos_ids,
        min_pcs_queries,
        layers,
        stmt: Some(match &v4s {
            Some((rec, _, _)) => rec.clone(),
            None => zkml_proto::stmt_v13::record_from_env(&m.rope, &m.silu),
        }),
        design: match &v4s {
            Some((_, design, _)) => *design,
            None => zkml_proto::stmt_v13::design_from_env(),
        },
        v4: v4_pins,
        reg_mr14: None,
    };

    // **THE OWNER'S ARM.** The same derivation, published as a REGISTRATION: the
    // model half of `e` and none of the run half. `x0_frac` rides along because
    // it is a property of the embedding table's FORMAT rather than of any one
    // prompt, and an auditor of a closed model has no other way to learn the
    // scale the layer-0 activation is read at.
    if let Some(rp) = &register {
        register::write_registration(rp, &e, v4s.is_some());
        return;
    }

    let bytes = e.to_bytes();
    std::fs::write(&path, &bytes).expect("write the expectation file");
    println!("wrote {path}  ({} B)  profile = {}", bytes.len(), profile.name());
    println!(
        "  pins the PROFILE: `{}`. The verifier sets its effective flag bundle from THIS \
         FIELD, not from its own shell; a shell `ZKML_PRIVACY_PROFILE` that disagrees is \
         refused by name.",
        profile.name()
    );
    println!(
        "  pins: dims + rope + x0_root + w_embed_root + w_unemb_root + {} x (7 layer roots + \
         LeafFracs), pcs_queries floor {min_pcs_queries}",
        e.layers.len()
    );
    println!(
        "  pins the VERIFIER: protocol epoch floor {min_soundness_epoch} (this code is at {}, \
         wire v{}). A verifier below the floor renders no verdict.",
        zkml_verifier::wire::SOUNDNESS_EPOCH,
        zkml_verifier::wire::VERSION
    );
    print_run_pin(&e);
    println!("  NOT pinned (the verifier DERIVES it from the revealed row): logits_value.");
    println!(
        "  An auditor must obtain this file from its OWN copy of the checkpoint, never from \
         the prover."
    );
}
