//! Registration, registered-expectation, and rotation-chain arms of
//! `zkml_expect_from_model`.
//!
//! Pure move from `src/bin/zkml_expect_from_model.rs` (Seam S0Z; owned by lane
//! Z3A for `0xF6` v4/v6 registration).

use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::resident::attn::sound::n_head_vars;
use zkml_proto::toy_model::ToyModel;
use zkml_verifier::expectation::{LayerExpectation, ModelExpectation, ModelRegistration, PinMode};
use zkml_verifier::registration_v4::v6zk::{self, Accepted, Mr14Route, RangeVerifier};
use zkml_verifier::sound_inference::{Dims, LayerRoots, RopeStatement};
use zkml_verifier::registration_v4::wrange::WrangeVerifier;

use super::{print_run_pin, V4Spec};

/// The R-WRANGE verifier of this tool: the production one (real layout, the norm
/// argument required, the REAL C2' joint opening of `zkml_reduction`). A trusting or reference
/// opening is refused by `NAME_PCS_KIND`; the toy layouts are refused.
fn range_verifier() -> &'static dyn RangeVerifier {
    static PRODUCTION: WrangeVerifier = WrangeVerifier::production_with_opening(&zkml_reduction::fasr_next::c2p_verify::joint::C2P_OPENER);
    &PRODUCTION
}

/// The statement byte of the auditor's own environment. The `P1-V1` gates below
/// key on this exact byte and never on the version family, which is 4 for
/// every Part F byte.
fn stmt_byte() -> u8 {
    zkml_proto::stmt_v13::version_from_env()
}

/// Refuse and exit 2, as every refusal of this tool does.
fn refuse_exit(r: &v6zk::Refusal) -> ! {
    eprintln!("{r}");
    std::process::exit(2)
}

/// `MR14` of an accepted version-6 registration: written ONLY from an `Accepted`
/// value (no public constructor), next to the expectation path as `<path>.mr14`:
/// the 53 B `MR14` record then the 14 B `REG14` record (E-16 (2)). The `.mr14` file bytes and
/// the bare 53 B `MR14` record come from here; [`write_f6_registered`] writes both files.
fn mr14_parts(acc: &Accepted) -> (Vec<u8>, [u8; 53]) {
    let l = acc.registration().n_layers;
    let ((log_n, log_m), _) = zkml_reduction::fasr_next::c2p_verify::pe_shapes((1, 4096, l)).unwrap_or_else(|| {
        refuse_exit(&v6zk::Refusal {
            name: v6zk::NAME_REG_MALFORMED,
            site: "Registration",
            detail: format!("layer count {l} is not a registered proof-end layout"),
        })
    });
    (acc.mr14_file_bytes(log_n, log_m), acc.mr14_bytes(log_n, log_m))
}

/// Refusal name of a registration whose layer count differs from the auditor's model.
pub const NAME_F6_EXPECT_LAYERS: &str = "0xF6 registration layer count differs from the auditor's model";
/// Refusal name of a `0xF6` registered expectation under a policy byte other than `0x07`.
pub const NAME_F6_EXPECT_MODE: &str = "0xF6 registered expectation needs the private-weights policy byte 0x07";

/// The registered `ModelExpectation` of exact `0xF6` (YELLOW-2c). Public data only: the
/// registration's shape and rope, the auditor's run claim (`out_token`), 0 root, the absent fracs
/// of F-1, the mode-7 pins and the `MR14` binding. No weight, no seed, no hiding root is read.
#[allow(clippy::too_many_arguments)]
fn f6_registered_expectation(
    acc: &Accepted,
    mr14: [u8; 53],
    m: &ToyModel,
    min_soundness_epoch: u32,
    min_pcs_queries: usize,
    profile: zkml_verifier::profile::Profile,
    token_ids: Option<Vec<u32>>,
    prompt_len: u32,
    response: Vec<u32>,
    eos_ids: Vec<u32>,
) -> ModelExpectation {
    use zkml_proto::stmt_v13 as sv;
    let reg = acc.registration();
    if reg.n_layers as usize != m.dims.n_layers {
        refuse_exit(&v6zk::Refusal {
            name: NAME_F6_EXPECT_LAYERS,
            site: "Registration",
            detail: format!("registration {} layer(s), model {}", reg.n_layers, m.dims.n_layers),
        });
    }
    let hiding = zkml_proto::resident::model::sound::hiding_from_env();
    let mode = zkml_proto::expect_v14::mode_of_policy(hiding).unwrap_or_else(|r| {
        eprintln!("{}", r.line());
        std::process::exit(2)
    });
    if mode != zkml_verifier::statement_v14::MODE_7 {
        refuse_exit(&v6zk::Refusal {
            name: NAME_F6_EXPECT_MODE,
            site: "Registration",
            detail: format!("C2' mode {mode}"),
        });
    }
    let design = sv::design_from_env();
    let rec = sv::record_from_env(&m.rope, &m.silu);
    let row6 = rec.sb13.as_ref().map_or([0u8; 32], |b| b.weights_sha256);
    let facts = sv::auditor_facts_v14(design, hiding, token_ids.is_some(), rec.n_g.unwrap_or(0), reg.n_layers, mode);
    if let Err(r) = zkml_verifier::statement_v14::screen_with_block(&facts, &row6) {
        eprintln!("{}", r.line());
        std::process::exit(2);
    }
    let zero = [0u8; 32];
    let layers: Vec<LayerExpectation> = zkml_verifier::expectation::leaf_check::absent_leaves(reg.n_layers as usize)
        .into_iter()
        .map(|leaves| LayerExpectation {
            roots: LayerRoots { wq: vec![zero], wo: vec![zero], wk: vec![zero], wv: vec![zero], gate: zero, up: zero, down: zero },
            leaves,
        })
        .collect();
    let v4 = zkml_proto::expect_v14::pins(m, 1, mode, rec.stmt_version).unwrap_or_else(|w| {
        eprintln!("{w}");
        std::process::exit(2)
    });
    ModelExpectation {
        min_soundness_epoch,
        pin: PinMode::Registered,
        profile,
        dims: Dims {
            n_s_vars: m.dims.n_s_vars,
            n_model_vars: reg.shape.n_model_vars,
            n_ff_vars: reg.shape.n_ff_vars,
            n_dim_vars: reg.shape.n_dim_vars,
            n_q_heads: reg.shape.n_q_heads,
            n_kv_heads: reg.shape.n_kv_heads,
            n_vocab_vars: reg.shape.n_vocab_vars,
        },
        rope: RopeStatement {
            n_seq_vars: m.dims.n_s_vars,
            n_dim_vars: reg.rope.n_dim_vars,
            q_base: reg.rope.q_base,
            theta_base: reg.rope.theta_base,
            llama3_scaling: reg.rope.llama3_scaling,
            table_format: reg.rope.table_format,
        },
        x0_root: zero,
        x0_frac: zkml_verifier::expectation::leaf_check::ABSENT_FRAC,
        w_unemb_root: zero,
        w_unemb_frac: zkml_verifier::expectation::leaf_check::ABSENT_FRAC,
        w_embed_root: zero,
        token_ids,
        prompt_len,
        response,
        eos_ids,
        min_pcs_queries,
        layers,
        stmt: Some(rec),
        design,
        v4: Some(v4),
        reg_mr14: Some(mr14),
    }
}

/// Exact `0xF6` writer: `<path>.mr14` (the accepted registration's `MR14 + REG14 [+ RT14]`) AND a
/// valid registered expectation at `<path>` that carries the same `MR14` (YELLOW-2c). Nothing is
/// written when any refusal fires; the expectation is decoded back before either file is written.
#[allow(clippy::too_many_arguments)]
fn write_f6_registered(
    path: &str,
    acc: &Accepted,
    m: &ToyModel,
    min_soundness_epoch: u32,
    min_pcs_queries: usize,
    profile: zkml_verifier::profile::Profile,
    token_ids: Option<Vec<u32>>,
    prompt_len: u32,
    response: Vec<u32>,
    eos_ids: Vec<u32>,
) {
    let (file, mr14) = mr14_parts(acc);
    let e = f6_registered_expectation(acc, mr14, m, min_soundness_epoch, min_pcs_queries, profile, token_ids, prompt_len, response, eos_ids);
    let eb = e.to_bytes();
    assert!(
        ModelExpectation::from_bytes(&eb).is_ok_and(|b| b == e),
        "the 0xF6 registered expectation must decode back to itself"
    );
    let p = format!("{path}.mr14");
    for (dst, bytes) in [(&p, &file[..]), (&path.to_string(), &eb[..])] {
        if let Err(e) = std::fs::write(dst, bytes) {
            eprintln!("REFUSED (cannot write {dst}: {e})");
            std::process::exit(2);
        }
    }
    println!(
        "wrote {p}  ({} B)  MR14 + REG14{} of an ACCEPTED version-6 registration",
        file.len(),
        if acc.rt14_bytes().is_some() { " + RT14 (R_A, R_H, R_Z)" } else { "" }
    );
    println!(
        "wrote {path}  ({} B)  pin = Registered, profile = {}, stmt 0xF6, MR14-bound; no weight, no seed",
        eb.len(),
        profile.name()
    );
    print_run_pin(&e);
}

/// Closed-weights auditor arm (`--registered`): combine the owner's published
/// registration with the auditor's run claim and policy floors.
#[allow(clippy::too_many_arguments)]
pub fn write_registered_expectation(
    path: &str,
    rp: &str,
    m: &ToyModel,
    v4s: Option<&V4Spec>,
    min_soundness_epoch: u32,
    min_pcs_queries: usize,
    profile: zkml_verifier::profile::Profile,
    token_ids: Option<Vec<u32>>,
    prompt_len: u32,
    response: Vec<u32>,
    eos_ids: Vec<u32>,
) {
    // **AND IT WILL NOT WRITE AN `open` ONE.** `check` refuses a `Registered`
    // pin under `Profile::Open` (see its clause), and this is the same
    // refusal one process earlier, where the operator can still do something
    // about it: an auditor who sets nothing gets `Profile::default()`, which
    // is `open`, and would otherwise walk away holding a file that can only
    // ever be REFUSED. A registered root is a HIDING root and `open` is the
    // profile whose proofs publish every reveal family, so the combination is
    // not a weaker demand but an incoherent one.
    //
    // Keyed on "does this profile hide the weights" rather than on `open`,
    // the same predicate `check` uses: `private-prompt-open` commits the
    // weights OPENLY too, so a registered (hiding) root can never be its
    // proof's root, and its auditor re-derives the roots instead.
    assert!(
        profile.hiding().0,
        "--registered requires a profile with private weights. The `{}` profile \
         commits the weights openly and cannot use this expectation.",
        profile.name(),
    );
    let bytes = std::fs::read(rp).expect("read the registration file");
    // **THE `P1-V1` GATE**, before any decoder runs. At `0xF6` only the
    // version-6 decoder runs and `MR14` comes only from its accepted file; a
    // fitted-frac file is refused by R-W2 and writes nothing. Every other byte
    // refuses a version-6 file by R-W2 and keeps the old path unchanged.
    zkml_reduction::fasr_next::c2p_verify::joint::key_reg_opened_form(stmt_byte());
    match v6zk::mr14_route(stmt_byte(), zkml_verifier::fasr_next::DEV_BUILD, &bytes, range_verifier()) {
        Err(r) => refuse_exit(&r),
        Ok(Mr14Route::V6Accepted(acc)) => {
            write_f6_registered(
                path,
                &acc,
                m,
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
        Ok(Mr14Route::Legacy) => {}
    }
    let reg = ModelRegistration::from_bytes(&bytes)
        .expect("decode the registration file (a `.zkexp` is NOT one — different magic)");
    let mut e = reg.expectation(
        min_soundness_epoch,
        min_pcs_queries,
        profile,
        token_ids,
        prompt_len,
        response,
        eos_ids,
    );
    if let Some((rec, design, mode)) = v4s {
        // Version 4: the registration holds no roots; mode 7 pins fields only.
        assert_eq!(*mode, 7, "--registered pins private weights: the policy byte must be 0x07");
        e.stmt = Some(rec.clone());
        e.design = *design;
        e.v4 = Some(zkml_proto::expect_v14::pins(m, 1, *mode, rec.stmt_version).unwrap_or_else(|w| {
            eprintln!("{w}");
            std::process::exit(2)
        }));
    } else {

        e.stmt = Some(zkml_proto::stmt_v13::record_from_env(&m.rope, &m.silu));
        e.design = zkml_proto::stmt_v13::design_from_env();
    }
    let out = e.to_bytes();
    std::fs::write(path, &out).expect("write the expectation file");
    println!(
        "wrote {path}  ({} B)  pin = Registered, profile = {}",
        out.len(),
        profile.name()
    );
    println!(
        "  pins, FROM THE REGISTRATION {rp}: dims + rope + w_embed_root + w_unemb_root + \
         {} x (7 layer roots + LeafFracs). NOT x0_root — an auditor of a closed model \
         cannot embed the prompt itself; `verify_embed_gather` binds `x0` to the registered \
         embedding root and the pinned token ids instead.",
        e.layers.len()
    );
    print_run_pin(&e);
    println!(
        "  REQUIRES the proof to declare `hiding.weights` — a registered root IS a hiding \
         root. An open-weights proof is REFUSED by name against this file."
    );
}

/// Owner rotation arm (`--rotate`): link commitments under `--from-seed` to
/// commitments under `ZKML_HIDE_SEEDS`.
pub fn run_rotation(dir: &str, from_seed: Option<&String>, m: &ToyModel, pcs: &LigeroPcs) {
    let d = m.dims;
    let nm = d.n_model_vars;
    let nf = d.n_ff_vars;
    let nd = d.n_dim_vars;

    let old_seed = from_seed.cloned().unwrap_or_else(|| {
        panic!(
            "--rotate needs --from-seed <file>: a rotation links the commitments under the \
             OLD seed to the ones under the NEW one (ZKML_HIDE_SEEDS), and without the old \
             seed the old roots — the ones an auditor's registration pins — cannot be \
             reproduced."
        )
    });
    let new_seed = std::env::var_os("ZKML_HIDE_SEEDS").unwrap_or_else(|| {
        panic!("--rotate needs ZKML_HIDE_SEEDS=<file>, the NEW seed to rotate to")
    });
    assert_ne!(
        std::path::Path::new(&old_seed),
        std::path::Path::new(&new_seed),
        "rotating to the SAME seed is a no-op that would publish a link from a commitment \
         to itself — and spend two of its remaining openings to say nothing."
    );
    // **THE LEDGER IS NAMED, NOT DERIVED, so the two seeds may live wherever
    // the owner keeps them.** This used to be an `assert_eq!` on the two
    // seeds' parent directories, because `hide_seed::opens_dir` was
    // `parent(ZKML_HIDE_SEEDS)/.zkml-opens` and is read at CHARGE time -
    // `prove_link` below opens BOTH commitments, and by then the process is
    // back on the NEW seed, so the OLD root's rotation opening was appended
    // to the NEW seed's ledger and the old commitment read one opening short
    // of its true lifetime count, for ever. `ZKML_HIDE_LEDGER` is one
    // directory for the whole deployment, so both openings land in it
    // whatever the seeds' paths are, and the guard has nothing left to guard.
    // What IS still required is that the ledger exist: `charge_persisted_open`
    // refuses a registered opening with none configured, and a rotation
    // spends two openings per tensor.
    assert!(
        zkml_proto::hide_seed::ledger_configured(),
        "--rotate needs {}=<absolute directory>: a rotation OPENS both commitments of \
         every tensor, and an opening of a registered root is counted against its LIFETIME \
         budget of {} — the shared state that makes `k <= K` a budget across processes \
         rather than per process. Point it at the same directory the provers use.",
        zkml_proto::hide_seed::LEDGER_VAR,
        zkml_reduction::hash_pcs::K_MAX_OPENINGS,
    );
    std::fs::create_dir_all(dir).expect("the link output directory");

    // Every committed weight tensor, flattened in the canonical order, as
    // (name, evals, n_vars). The two fused helpers are inlined here because a
    // link needs the PROVER STATE and `root`/`fused_root` drop it.
    let mut tensors: Vec<(String, Vec<B>, usize)> = Vec::new();
    let fuse = |heads: &[Vec<B>], nv: usize| -> (Vec<B>, usize) {
        let hv = n_head_vars(heads.len());
        let mut fused = vec![B::from(0u64); (1usize << nv) << hv];
        for (h, e) in heads.iter().enumerate() {
            fused[h << nv..(h + 1) << nv].copy_from_slice(e);
        }
        (fused, nv + hv)
    };
    tensors.push(("w_unemb".into(), m.w_unemb.clone(), nm + d.n_vocab_vars));
    tensors.push(("w_embed".into(), m.w_embed.clone(), nm + d.n_vocab_vars));
    for (l, lw) in m.field_weights().into_iter().enumerate() {
        let (fq, nq) = fuse(&lw.wq, nm + nd);
        let (fo, no) = fuse(&lw.wo, nd + nm);
        let (fk, nk) = fuse(&lw.wk, nm + nd);
        let (fv, nv_) = fuse(&lw.wv, nm + nd);
        tensors.push((format!("l{l}.wq"), fq, nq));
        tensors.push((format!("l{l}.wo"), fo, no));
        tensors.push((format!("l{l}.wk"), fk, nk));
        tensors.push((format!("l{l}.wv"), fv, nv_));
        tensors.push((format!("l{l}.gate"), lw.gate, nm + nf));
        tensors.push((format!("l{l}.up"), lw.up, nm + nf));
        tensors.push((format!("l{l}.down"), lw.down, nm + nf));
    }

    // The files are numbered in the chain's canonical root order
    // (`zkml_reduction::commitment_link::pinned_roots`): `w_unemb`, `w_embed`,
    // then per layer `wq wo wk wv gate up down`. The order is not load-bearing
    // for SOUNDNESS - the walk matches each link by its `old_root` - but it is
    // what makes `--links 00 --links 01 …` a chain an operator can read.
    let mut total = 0usize;
    for (i, (name, evals, nv)) in tensors.iter().enumerate() {
        let pad = zkml_reduction::hash_pcs::pad_len(*nv, pcs.queries, true);
        // ONE tensor, TWO seeds. The switch is between whole commits - never
        // inside one - which is what makes a process-wide override safe here.
        // …and BOTH commits are registered ones: the link's whole subject is
        // two reproducible roots over one tensor (`registered_scope`).
        let (op, oc, np, nc) = {
            let _registered = zkml_proto::hide_seed::registered_scope();
            zkml_proto::hide_seed::set_seeds_path(Some(old_seed.clone().into()));
            let (op, oc) = pcs.commit_with_pad(evals, *nv, pad);
            zkml_proto::hide_seed::set_seeds_path(None);
            let (np, nc) = pcs.commit_with_pad(evals, *nv, pad);
            (op, oc, np, nc)
        };
        let link = zkml_proto::commitment_link::prove_link(pcs, (&op, &oc), (&np, &nc), *nv);
        let bytes = link.to_bytes();
        let path = format!("{dir}/{i:03}.zklnk");
        std::fs::write(&path, &bytes).expect("write the link file");
        total += bytes.len();
        println!("  {path}  {name}  n_vars={nv}  {} B", bytes.len());
    }
    println!(
        "wrote {} link(s) to {dir}  ({total} B total, {:.1} MB) — ONE rotation of this \
         model. Give them to the auditor IN THIS ORDER: `zkml_verify_file <proof> --expect \
         <registration-expectation> --links {dir}/000.zklnk --links …`.",
        tensors.len(),
        total as f64 / 1e6
    );
    println!(
        "  Each link SPENT one opening of each side's lifetime budget of {}. The new \
         commitments have {} left for proofs.",
        zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        zkml_reduction::hash_pcs::K_MAX_OPENINGS - 1
    );
}

/// Owner registration arm (`--register`): publish the model half of `e`.
pub fn write_registration(rp: &str, e: &ModelExpectation, is_v4: bool) {
    // The version-1 owner writer makes a fitted-frac file with no range proof:
    // at `0xF6` that is a downgrade (reverse `P1-V1`), refused by R-W2.
    if let Err(r) = v6zk::owner_writer_gate(stmt_byte()) {
        refuse_exit(&r);
    }
    if is_v4 {
        println!("  version 4: the registration holds no Ligero root (weights are on C2' oracle 5, mode 7 root per proof); it carries dims, rope and fracs.");
    }
    let reg = ModelRegistration {
        dims: e.dims,
        rope: e.rope.clone(),
        x0_frac: e.x0_frac,
        w_unemb_root: e.w_unemb_root,
        w_unemb_frac: e.w_unemb_frac,
        w_embed_root: e.w_embed_root,
        layers: e.layers.clone(),
    };
    let bytes = reg.to_bytes();
    std::fs::write(rp, &bytes).expect("write the registration file");
    println!("wrote {rp}  ({} B)  — a REGISTRATION, not an expectation", bytes.len());
    println!(
        "  publishes {} HIDING root(s): w_embed + w_unemb + {} x 7 layer roots, plus \
         LeafFracs, the two *_frac exponents, dims and rope.",
        2 + 7 * reg.layers.len(),
        reg.layers.len()
    );
    println!(
        "  SIGN THIS FILE. The Ligero root carries the BINDING; your signature carries the \
         NAMING CLAIM, and no code in this workspace checks it — that is a detached \
         signature tool's job (`zkml-verifier` has an enforced-empty dependency table)."
    );
    println!(
        "  LIFETIME: a hiding commitment may be opened {} times in total. At one opening \
         per proof that is {} proofs against this registration before you must ROTATE — \
         commit under a fresh seed and publish a `commitment_link`.",
        zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        zkml_reduction::hash_pcs::K_MAX_OPENINGS
    );
}
