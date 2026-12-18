use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::hash_pcs::LigeroPcs;
use zkml_proto::proof_wire;
use zkml_proto::resident::model::sound::{layer_leaf_fracs_at, LayerLeafFracs};
use zkml_proto::toy_model::{env_or, ToyModel};

fn print_memory_report() {
    zkml_proto::profile::print_mem_marks();

    zkml_proto::profile::print_rss_timeline();
}

/// The flag `zkml_reduction::runtime::wit_dev_flag` reads.
const WIT_DEV: &str = "ZKML_WIT_DEV";

fn main() {

    zkml_proto::no_core::enforce_for_tool(true);

    if std::env::args().nth(1).as_deref() == Some("--nocore-check") {
        std::process::exit(0);
    }
    // CC-42: a known-seed build must not prove private (public masks).
    if let Some(msg) = zkml_proto::resident::model::sound::test_seed_private_refusal() {
        eprintln!("{msg}");
        std::process::exit(2);
    }
    zkml_proto::runtime::init_rayon_pool();
    let lat0 = std::time::Instant::now();
    let lat = |what: &str| {
        if zkml_reduction::runtime::flag("ZKML_PROFILE") {
            println!("[LAT] t={:.3} s {what}", lat0.elapsed().as_secs_f64());
        }
    };

    #[cfg(feature = "cuda_kernels")]
    if zkml_reduction::runtime::flag("ZKML_GPU_RESIDENT") {
        std::thread::spawn(|| {
            unsafe extern "C" {
                fn cudaFree(p: *mut std::ffi::c_void) -> i32;
            }
            unsafe { cudaFree(std::ptr::null_mut()) };
        });
    }

    zkml_proto::profile::rss_sampler_start();

    zkml_proto::nvtx::install();
    // WHICH MODULE OF THE STACK THIS PROOF IS, on the line an operator pastes
    // into a report: and, when the bundle was edited by hand, every flag that
    // disagrees with it. The auditor prints the same line from the EXPECTATION.
    zkml_reduction::privacy_profile::print_profile_line();
    // THE LAYER DESIGN is a statement item: the prover takes it from its
    // statement knobs and adopts it with the version below, before any read.
    let design = zkml_reduction::skel::design_from_env().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    if !design.full && zkml_reduction::runtime::flag("ZKML_C3_DEV") {
        eprintln!("ZKML_C3_DEV=1 needs the full new-design layer (ZKML_STMT_DESIGN=full); it is not ignored");
        std::process::exit(2);
    }
    // Version 4: the named refusals (exit 2) before anything else runs.
    zkml_proto::stmt_v13::screen_prover_v14(Some(design.design()).filter(|d| !d.is_port()));
    // The open-only device flags have no private-safe form: refused by name before any work.
    if let Err(why) = zkml_proto::v4_route::screen_open_only_flags() {
        eprintln!("{why}");
        std::process::exit(2);
    }
    if !design.full && zkml_reduction::runtime::wit_dev_flag() {
        eprintln!("{WIT_DEV} needs the full new-design layer (ZKML_STMT_DESIGN=full); it is not ignored");
        std::process::exit(2);
    }
    if design.any() {
        if !cfg!(feature = "skel") {
            eprintln!("a new-design layer needs a binary built with the `skel` feature");
            std::process::exit(2);
        }
        if let Err(why) = zkml_reduction::skel::profile_ok_at(zkml_proto::stmt_v13::version_from_env()) {
            eprintln!("{why}");
            std::process::exit(2);
        }
        if let Err(why) = design.design().allowed_at(zkml_proto::stmt_v13::version_from_env()) {
            eprintln!("{why}");
            std::process::exit(2);
        }
    }
    // Registered O_end fail-fast before model load (S2-2: zero ledger charge, zero GPU time).
    {
        let sv_pre = zkml_proto::stmt_v13::version_from_env();
        let priv_pre = zkml_proto::resident::model::sound::hiding_from_env().weights();
        #[cfg(feature = "skel")]
        {
            let mode_pre = if priv_pre {
                zkml_proto::skel::v4::EndMode::Private
            } else {
                zkml_proto::skel::v4::EndMode::Open
            };
            if let Err(why) = zkml_proto::skel::v4::registered::check_env_for(sv_pre, mode_pre) {
                eprintln!("{why}");
                std::process::exit(2);
            }
        }
        #[cfg(not(feature = "skel"))]
        {
            let has_mr14 = std::env::var_os("ZKML_REGISTERED_MR14").is_some();
            if has_mr14 && !zkml_verifier::fasr_next::is_v6zk(sv_pre) {
                eprintln!("{}", zkml_reduction::fasr_next::c2p_verify::v4::NAME_REG_END_BYTE);
                std::process::exit(2);
            }
            if zkml_verifier::fasr_next::is_v6zk(sv_pre) && priv_pre && !has_mr14 {
                eprintln!(
                    "exact 0xF6 private proof needs a registered O_end (ZKML_REGISTERED_MR14, ZKML_REG_HW_DIR, ZKML_REG_LEDGER_DIR, ZKML_REG_KEY_FILE)"
                );
                std::process::exit(2);
            }
        }
        // E-16 (8) ids 09, 10, 11 (ST-08), exact 0xF6 with a registered MR14 only: no ledger
        // directory, a relative one, or an O_end trace knob refuses here (exit 2, no file).
        // Non-UTF-8 values stay visible as "<non-utf8>" so trace knobs never fail open.
        let env_now: Vec<(String, String)> = std::env::vars_os()
            .filter_map(|(k, v)| {
                let k = k.into_string().ok()?;
                let v = match v.into_string() {
                    Ok(s) => s,
                    Err(_) => "<non-utf8>".to_string(),
                };
                Some((k, v))
            })
            .collect();
        if let Err(name) = zkml_verifier::registration_v4::e16_kat::env_door_at(sv_pre, &env_now) {
            eprintln!("{name}");
            std::process::exit(2);
        }
    }
    let path = std::env::args().nth(1).unwrap_or_else(|| "/tmp/zkml_sound_inference.zkp".into());
    // The fp8 grid of the statement version, before anything is quantized.
    zkml_proto::stmt_v13::apply_grid_from_env(true);

    // THE MODEL. `zkml_proto::toy_model` is the stand-in for a published
    // checkpoint, and it is a shared module rather than twenty lines duplicated
    // here so that the AUDITOR'S producer (`zkml_expect_from_model`) can build
    // the same tensors without reading anything this program writes.
    // …and `from_env_or_zkll` rather than `from_env`, so that `ZKML_LLAMA_ZKLL`
    // points this binary at the REAL Llama-3.2-1B checkpoint. Unset, it IS
    // `from_env` and nothing about this run moves.
    let mut m = ToyModel::from_env_or_zkll();
    lat("model loaded");

    let (w_embed_f, w_unemb_f) = (std::mem::take(&mut m.w_embed), std::mem::take(&mut m.w_unemb));
    let m = m;
    let dims = m.dims;
    zkml_proto::stmt_v13::screen_prover_layers_v14(dims.n_layers);

    if zkml_proto::resident::model::sound::hiding_from_env().activations() {
        if let Some(msg) = zkml_reduction::resident::reduce::activation_width_refusal(
            dims.n_s_vars,
            dims.n_dim_vars,
        ) {
            panic!("{msg}");
        }
    }
    let (x0, rope_cfg) = (&m.x0, &m.rope);
    let sv = zkml_proto::stmt_v13::version_from_env();

    let field_w = m.field_weights();
    lat("field weights built");
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    let t_h = std::time::Instant::now();
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    let v4_pre = if zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::statement_v14::STMT_V14 {
        use zkml_proto::skel::v4::{end, EndLayout};
        EndLayout::pe_at(sv, 1, dims.s() as u32, dims.n_layers as u32).ok().and_then(|lay| {
            let model = end::model_slot_data(&lay, &w_embed_f, &w_unemb_f, &field_w).ok()?;
            let bnd = end::boundary_slot_data_open(&lay, &m.x0).ok()?;
            Some((lay, model, bnd))
        })
    } else {
        None
    };

    let sv13 = zkml_proto::stmt_v13::block_from_env(&m.rope, &m.silu);
    lat("statement block (weights digest checked)");
    let sb13 = sv13.as_ref().map(|b| zkml_proto::stmt_v13::statement_bytes(sv, b));
    if sb13.is_some() {
        println!("STMT_VERSION={sv}");
    }
    if let Err(why) = zkml_reduction::skel::adopt(design, sv, sb13.clone()) {
        eprintln!("{why}");
        std::process::exit(2);
    }
    // Exact 0xF6 only: the live prover seams (X7 placement, Part 13 FULL units, v6 den) key on the
    // masked_port byte, which only the verifier set before. 0x04, 0xF4 and 0xF5 keep the old keys.
    if zkml_verifier::fasr_next::is_v6zk(sv) {
        zkml_reduction::resident::reduce::masked_port::set_statement_byte(sv);
    }
    // The byte 8 of the SB14 block the prover really absorbs (4, 0xF4, or none).
    match zkml_reduction::skel::sb13() {
        Some(b) if b.len() > 8 && &b[..8] == zkml_verifier::statement_v14::SB14_MAGIC => {
            println!(
                "[STMT-VERSION] sb14_byte8={} t1_mode={}",
                if b[8] == 4 { "4".to_string() } else { format!("{:#04X}", b[8]) },
                zkml_reduction::skel::c2p_mode()
            );
        }
        _ => println!("[STMT-VERSION] sb14_byte8=none t1_mode={}", zkml_reduction::skel::c2p_mode()),
    }
    if design.any() {
        println!("[SKEL] stages {:?} (statement version {sv})", zkml_reduction::skel::stages());
    }
    // Version 4: the port's weight, `x0` and embedding claims go to `Lambda`
    // (spec 11.4 (g)); the port opens no Ligero commitment.
    #[cfg(feature = "skel")]
    if zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::statement_v14::STMT_V14 {
        use zkml_proto::skel::v4::{route, EndLayout, EndMode};
        let lay = EndLayout::pe_at(sv, 1, dims.s() as u32, dims.n_layers as u32).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        });
        let end_mode = if zkml_reduction::skel::private_v4() { EndMode::Private } else { EndMode::Open };
        route::begin(lay, end_mode);
        #[cfg(not(feature = "cuda_kernels"))]
        {
            eprintln!("statement version 4 needs a build with cuda_kernels (the proof-end commits on the GPU)");
            std::process::exit(2);
        }
    }
    let r = vec![B::from(1u64); dims.s()];

    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    let _attempt_guard = zkml_proto::skel::attempt::Guard;
    // Version 4: commit oracles 5 and 6 for MR14 and BR14 (before P1).
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    if zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::statement_v14::STMT_V14 {
        use zkml_proto::skel::v4::{end, EndLayout, EndMode};
        let (lay, model, bnd) = match v4_pre {
            Some(v) => v,
            None => {
                let lay = EndLayout::pe_at(sv, 1, dims.s() as u32, dims.n_layers as u32).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2)
                });
                let model = end::model_slot_data(&lay, &w_embed_f, &w_unemb_f, &field_w).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2)
                });
                let bnd = end::boundary_slot_data_open(&lay, &m.x0).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2)
                });
                (lay, model, bnd)
            }
        };
        let hiding = zkml_proto::resident::model::sound::hiding_from_env().0;
        let sb14 = sb13.clone().expect("version 4 has its statement block");
        if zkml_reduction::skel::private_v4() {
            // Private weights: the weight sum-checks run masked (MSC); the schedule and slot base come from the layout.
            zkml_proto::skel::msc_route::begin(dims.n_layers as u32, lay.msc_base()).unwrap_or_else(|e| {
                eprintln!("{e}");
                zkml_proto::seed_exit::exit_wiped(2)
            });
        }
        end::begin(lay, if zkml_reduction::skel::private_v4() { EndMode::Private } else { EndMode::Open }, sb14, hiding, model, bnd).unwrap_or_else(|e| {
            eprintln!("{e}");
            zkml_proto::seed_exit::exit_wiped(2)
        });
        zkml_proto::skel::attempt::abort_point("after_begin");
        let (mr, br) = end::records().expect("heads");
        let h = |r: &[u8; 32]| r.iter().take(8).map(|x| format!("{x:02x}")).collect::<String>();
        lat("heads done");
        let br_s = if end::boundary_pending() { "pending (committed after the forward)".to_string() } else { format!("{}..", h(&br.root)) };
        println!("[V4] heads in {:.3} s: MR14 root {}.. BR14 root {br_s}", t_h.elapsed().as_secs_f64(), h(&mr.root));
    }

    let r_frac = env_or("ZKML_R_FRAC", 12) as u32;

    eprintln!("{}", zkml_proto::toy_model::r_frac_line(dims.n_model_vars, dims.n_ff_vars, r_frac));
    if let Err(why) =
        zkml_proto::toy_model::screen_r_frac(dims.n_model_vars, dims.n_ff_vars, r_frac)
    {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(2);
    }
    let seed_rows: Vec<Vec<B>> = (0..dims.n_layers).map(|_| r.clone()).collect();

    let weights = m.layer_weights(&seed_rows, &seed_rows);
    // F-1 (CC-51, G7): at exactly 0xF6 an out-of-table scale, a fitted `x0_frac` that is not the
    // table value, or a weight fit above the table refuses by name HERE, before any proving
    // (exit 2). Every other byte reads nothing.
    {
        let sv = zkml_reduction::skel::stmt_version();
        fn refuse(why: String) -> ! {
            eprintln!("REFUSED {why}");
            zkml_proto::seed_exit::exit_wiped(2)
        }
        if let Err(why) = zkml_verifier::frac_table_v6::check_x0_frac_at(sv, m.x0_frac) {
            refuse(why);
        }
        for (l, w) in weights.iter().enumerate() {
            if let Err(why) = layer_leaf_fracs_at(sv, l, w) {
                refuse(why);
            }
        }
    }
    let pcs = LigeroPcs::shipped();
    // R-12 (a), (g): the Secret slab from its plan, or a refusal now.
    let slab_shape = zkml_proto::gpu1to1::residency::ProofShape {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_ff_vars: dims.n_ff_vars,
        n_dim_vars: dims.n_dim_vars,
        n_q_heads: dims.n_q_heads,
        n_vocab_vars: dims.n_vocab_vars,
        queries: pcs.queries,
        hiding: zkml_proto::resident::model::sound::hiding_from_env()
            != zkml_verifier::sound_inference::HidingPolicy::OPEN,
    };
    if let Err(why) = zkml_proto::gpu1to1::residency::setup_for_proof(&slab_shape) {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(2);
    }
    #[cfg(feature = "gk_test")]
    test_refusal_knob();
    // THE PROTOCOL LABEL. This binary used to pick its own
    // (`b"zkml-sound-inference-file"`), which was legal only because the label was
    // a STATEMENT FIELD the auditor seeded from: i.e. because the prover chose
    // the whole challenge stream. It does not any more; `statement_of` refuses.
    const LABEL: &[u8] = zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL;

    let t0 = std::time::Instant::now();

    let prompt_len = std::env::var("ZKML_PROMPT_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(dims.s())
        .clamp(1, dims.s());

    let eos_ids: Vec<usize> = {
        let mut v: Vec<usize> = std::env::var("ZKML_EOS_IDS")
            .unwrap_or_default()
            .split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| {
                x.trim().parse::<usize>().unwrap_or_else(|_| {
                    panic!(
                        "ZKML_EOS_IDS takes COMMA-separated token ids and `{}` is not one. The \
                         set is a field of the statement: an entry this prover cannot read is a \
                         set the auditor did not pin, so it is refused here rather than dropped.",
                        x.trim()
                    )
                })
            })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };

    if zkml_reduction::runtime::flag("ZKML_ACCEPT_ONLY") {
        let s = dims.s();
        assert!(
            prompt_len < s,
            "ZKML_ACCEPT_ONLY needs ZKML_PROMPT_LEN ({prompt_len}) BELOW the window 2^{} = {s}: \
             with nothing claimed past the prompt there is no draft to accept.",
            dims.n_s_vars
        );
        let draft: Vec<usize> = std::env::var("ZKML_DRAFT_IDS")
            .unwrap_or_default()
            .split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| t.trim().parse::<usize>().expect("ZKML_DRAFT_IDS is comma-separated token ids"))
            .collect();
        assert!(
            draft.len() <= s - prompt_len,
            "ZKML_DRAFT_IDS carries {} ids against the {} the window has room for (2^{} = {s} \
             minus a prompt of {prompt_len}). A draft is what gets FED past the prompt; there is \
             nowhere to put the rest.",
            draft.len(),
            s - prompt_len,
            dims.n_s_vars,
        );
        assert!(
            draft.iter().all(|&t| t < dims.vocab()),
            "a drafted token id is past the vocabulary 2^{} this run proves",
            dims.n_vocab_vars
        );
        // THE WINDOW, and `x0` IS ITS GATHER. Pad id 0 past the draft: see the
        // block comment: it is `generation_window`'s convention and the
        // auditor's, and a different pad is a different `x0_root`.
        let mut ids: Vec<usize> = m.token_ids.clone();
        ids[prompt_len..prompt_len + draft.len()].copy_from_slice(&draft);
        ids[prompt_len + draft.len()..].fill(0);
        let (dm, vocab) = (dims.dm(), dims.vocab());
        let x0: Vec<B> = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| w_embed_f[k * vocab + ids[i]])
            .collect();
        let t_acc = std::time::Instant::now();
        let mut p = zkml_proto::gpu_pipeline::GpuPipeline::new();
        // Byte for byte the recipe `generate_greedily` uses for its own head.
        let unemb_s = zkml_proto::ozaki_grad::forward_scales_enabled()
            .then(|| zkml_proto::scale::leaf_frac(&w_unemb_f).map(|f| f.get()))
            .flatten();
        let w_unemb_dev = p.upload_base(&w_unemb_f);
        // **THE HEAD, RESTRICTED TO THE CLAIMED ROWS** `prompt_len - 1 .. s`. The
        // layer stack still runs on the whole window (attention reads every
        // position); only the final norm's GEMM skips the prompt rows nobody
        // argmaxes. EXACT, not a heuristic: nothing after the unembedding is a
        // whole-logits fact: see `forward_logits`' `logit_rows` doc: so no
        // argmax below can differ from the full head's. `logits` is PACKED:
        // claimed row `i` sits at `i * vocab`, while `final_rf` stays indexed by
        // sequence position.
        let claimed: Vec<usize> = (prompt_len - 1..s).collect();
        let (logits, final_rf, x_final_frac) = zkml_proto::resident::model::sound::forward_logits(
            &mut p, &x0, m.x0_frac, &weights, &w_unemb_dev, unemb_s, &r, rope_cfg, dims,
            Some(r_frac),
            Some(&claimed),
            // No K/V cache: this is the prefill, not a generation step.
            None,
        );

        println!("HEAD_ROWS={}/{s}", claimed.len().next_power_of_two());
        let w_unemb_frac = zkml_proto::scale::leaf_frac(&w_unemb_f)
            .expect("the unembedding is a bounded dyadic leaf by construction")
            .get();

        let mut ours: Vec<usize> = Vec::with_capacity(s + 1 - prompt_len);
        for (i, &q) in claimed.iter().enumerate() {
            let t = zkml_proto::resident::head::sound::row_argmax(
                &logits[i * vocab..(i + 1) * vocab], final_rf[q], x_final_frac, w_unemb_frac,
            )
            .expect(
                "every claimed logits row must decode at `x_final_frac + leaf_frac(W_unemb)` — \
                 if it does not, the row is past the mantissa budget and no proof of it could \
                 verify",
            );
            ours.push(t);
            if eos_ids.contains(&t) {
                break;
            }
        }

        let fed_claim = &ours[..ours.len() - 1];
        let diverge = draft.iter().zip(fed_claim.iter()).position(|(a, b)| a != b);
        println!("SPAN={}\nACCEPT={}", ours.len(), diverge.unwrap_or(draft.len().min(fed_claim.len())));
        if let Some(i) = diverge {
            println!("DIVERGE_AT={i} OURS={} DRAFT={}", fed_claim[i], draft[i]);
        }
        // **OUR OWN ANSWER ON THIS WINDOW**, which is what a caller iterating to
        // a fixed point feeds back: the window `prompt + RESPONSE[..SPAN-1] +
        // zeros` is the next candidate, and the run whose candidate comes back
        // unchanged is the one to prove.
        println!(
            "RESPONSE={}",
            ours.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
        );
        // THE WINDOW THIS ANSWER IS ABOUT, in the spelling `ZKML_TOKEN_IDS`
        // takes: zeros included, since they are load-bearing.
        println!(
            "ACCEPT_WALL={:.3}\nTOKEN_IDS={}",
            t_acc.elapsed().as_secs_f64(),
            ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
        );

        if zkml_reduction::runtime::flag("ZKML_PROFILE") {
            zkml_proto::profile::print_report("zkml_prove_to_file (ACCEPT_ONLY)", t0.elapsed());
        }
        zkml_proto::profile::print_region_report("zkml_prove_to_file (ACCEPT_ONLY)");
        print_memory_report();
        return;
    }

    let generate = zkml_reduction::runtime::flag("ZKML_GENERATE");

    let riw = generate && zkml_reduction::runtime::flag_default_on("ZKML_RIW");

    let gen_only = generate && zkml_reduction::runtime::flag("ZKML_GEN_ONLY");
    assert!(
        !(gen_only && riw),
        "ZKML_GEN_ONLY=1 needs ZKML_RIW=0. Under run-is-witness the last generation step IS \
         the proved forward, so there is no point to stop at that is still generation-only — \
         a run that measured it anyway would be timing the prover's prefill."
    );
    let mut gen_s = 0.0f64;
    let mut generated: Option<Vec<usize>> = None;
    let mut ids = m.token_ids.clone();
    let mut x0_gen: Vec<B> = Vec::new();

    let r_total = dims.s() + 1 - prompt_len;
    let seen = std::cell::Cell::new(0usize);
    let gen_acc = std::cell::Cell::new(0.0f64);
    let on_token = |t: usize, secs: f64| {
        use std::io::Write;
        seen.set(seen.get() + 1);
        gen_acc.set(gen_acc.get() + secs);
        println!("TOKEN={t}\nTOKEN_WALL={secs:.3}");
        // …or the moment an EOS token is emitted, which is the other way
        // generation can end: the span stops there, inclusive, so no further
        // `TOKEN=` line will arrive and a reader waiting for the count would
        // hang until the prove finished.
        if seen.get() == r_total || eos_ids.contains(&t) {
            println!("GEN_DONE={:.3}", gen_acc.get());
        }
        let _ = std::io::stdout().flush();
    };
    if generate {
        assert!(
            prompt_len < dims.s(),
            "ZKML_GENERATE=1 with ZKML_PROMPT_LEN={prompt_len} at the sequence length 2^{} has \
             NOTHING TO GENERATE. Set ZKML_PROMPT_LEN below the sequence length: the response is \
             positions `prompt_len..seq`, and its first token is the argmax at `prompt_len - 1`.",
            dims.n_s_vars
        );
    }
    if generate && !riw {
        // **THE OLD PATH, `ZKML_RIW=0`.** All `R` steps in their own pipeline;
        // the prover then runs the forward an `R+1`-th time over the same window.
        let tg = std::time::Instant::now();
        let (fed, resp) = zkml_proto::resident::model::sound::generate_greedily(
            m.x0_frac, &weights, &w_embed_f, &w_unemb_f, &m.token_ids, prompt_len, &r, rope_cfg,
            dims, Some(r_frac), &eos_ids, &on_token,
        );
        gen_s = tg.elapsed().as_secs_f64();
        if gen_only {
            println!(
                "GEN_ONLY={gen_s:.3}\nGEN_ONLY_TOKENS={}\nRESPONSE={}",
                resp.len(),
                resp.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
            );
            zkml_proto::profile::print_report("zkml_prove_to_file (GEN_ONLY)", t0.elapsed());
            zkml_proto::profile::print_region_report("zkml_prove_to_file (GEN_ONLY)");

            zkml_proto::gpu_dispatch::print_report("zkml_prove_to_file (GEN_ONLY)");
            print_memory_report();
            return;
        }
        // `x0` IS the gather of the FED ids: the same identity `ToyModel` builds
        // its own `x0` with, and the one `prove_embed_gather` reduces to.
        let (dm, vocab) = (dims.dm(), dims.vocab());
        x0_gen = (0..dims.s())
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| w_embed_f[k * vocab + fed[i]])
            .collect();
        ids = fed;
        generated = Some(resp);
    }
    let x0: &[B] = if generate && !riw { &x0_gen } else { x0 };
    // The tables the prover is about to take BY VALUE, kept only when
    // `ZKML_RIW_CHECK` is on: an unset run allocates nothing extra.
    let check_riw = riw && zkml_reduction::runtime::flag("ZKML_RIW_CHECK");
    let (w_embed_check, w_unemb_check): (Vec<B>, Vec<B>) = if check_riw {
        (w_embed_f.clone(), w_unemb_f.clone())
    } else {
        (Vec::new(), Vec::new())
    };

    let seq = zkml_proto::resident::model::sound::SeqInput {
        x0,
        weights: &weights,
        final_rf: &r,
        attn_r: &seed_rows,
        mlp_rf: &seed_rows,
        // Under `riw` this is the PROMPT and the prover re-zeroes the tail and
        // produces the rest; otherwise it is the whole handed window.
        ids: &ids,
        prompt_len,
        row_scale_bits: Some(r_frac),
        eos_ids: &eos_ids,
        generate: riw.then_some(&on_token as &dyn Fn(usize, f64)),
    };
    let out = {

        let lazy = zkml_proto::gpu_pipeline::lazy_mirror_enabled();
        let (mut outs, committed) = zkml_proto::resident::model::sound::prove_model_sound_batch_sv(
            &pcs, &[seq], m.x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, LABEL, lazy,
            sb13.as_deref(),
        );
        let mut o = outs.pop().expect("one sequence in, one outcome out");
        o.committed = committed;
        if riw {
            gen_s = o.timings.generate;
        }
        o
    };
    if riw {
        // THE WINDOW THE PROVER GENERATED, for the `TOKEN_IDS=` line and for the
        // auditor's `x0` derivation. It is on the outcome because the run that
        // produced it is the run that proved it.
        ids = out.token_ids.clone();
        // **`ZKML_RIW_CHECK`: the one thing pipeline-sharing could break.**
        // C-class, default OFF. Moving generation onto the PROVER's
        // `GpuPipeline` means it now runs after the weight commits, against the
        // weight registry and the lazy-mirror policy the prover set. Nothing in
        // the forward reads any of that as a VALUE: but "nothing does" is the
        // shape of claim this repo has been bitten by, so this re-runs the whole
        // `R`-step loop in a FRESH pipeline, the old way, and asserts the fed
        // window and the response are identical. It costs `R` extra forwards and
        // is a debug knob, not a product path.
        if check_riw {
            let (fed, resp) = zkml_proto::resident::model::sound::generate_greedily(
                m.x0_frac, &weights, &w_embed_check, &w_unemb_check, &m.token_ids,
                prompt_len, &r, rope_cfg, dims, Some(r_frac), &eos_ids, &|_, _| {},
            );
            assert_eq!(
                fed, ids,
                "ZKML_RIW_CHECK: the generating prover's fed window differs from the standalone \
                 loop's. Sharing the prover's GpuPipeline changed the forward, which it must not."
            );
            assert_eq!(
                resp, out.out.response,
                "ZKML_RIW_CHECK: the generating prover's response differs from the standalone \
                 loop's."
            );
        }
    }
    let prove_s = t0.elapsed().as_secs_f64();

    if let Some(want) = &generated {
        let diff = want
            .iter()
            .zip(out.out.response.iter())
            .position(|(a, b)| a != b)
            .or((want.len() != out.out.response.len()).then_some(want.len().min(out.out.response.len())));
        assert!(
            diff.is_none(),
            "ZKML_GENERATE: REFUSED — THE TEACHER-FORCED WINDOW DOES NOT REPRODUCE THE \
             RESPONSE THIS RUN GENERATED, so no .zkp is written.\n\
             First divergence at response index {i} = claimed position {pos}: generated {g:?}, \
             final window {f:?}.\n\
             generated      = {want:?}\n\
             final window   = {fin:?}\n\
             This is the dynamic-scale obstruction: the growing \
             generation window and the final prefill-shaped window declare different row scales \
             or exponents, so an argmax moved. It is FAIL-CLOSED by construction — a proof of \
             the final window would be a true statement about a response nobody produced — and \
             the shape and position above are the finding to report.",
            i = diff.unwrap_or(0),
            pos = prompt_len - 1 + diff.unwrap_or(0),
            g = want.get(diff.unwrap_or(0)),
            f = out.out.response.get(diff.unwrap_or(0)),
            want = want,
            fin = out.out.response,
        );
    }

    #[cfg(feature = "skel")]
    let v4 = zkml_reduction::skel::silu_swap_on();
    #[cfg(not(feature = "skel"))]
    let v4 = false;
    #[cfg(feature = "skel")]
    let v4_open = zkml_proto::skel::v4::write_unverified_allowed(
        out.verified || out.self_check_skipped,
        v4,
        std::env::var("ZKML_V4_WRITE_UNVERIFIED").ok().as_deref(),
    );
    #[cfg(not(feature = "skel"))]
    // ZKML_SELFCHECK=oop: no in-process verdict; the caller verifies out of process.
    let v4_open = out.verified || out.self_check_skipped || v4;
    #[cfg(feature = "skel")]
    let v4_open = v4_open && !zkml_proto::skel::attempt::forced("self_check_fail");
    if v4_open && !out.verified && !out.self_check_skipped {
        eprintln!("[V4] in-process check: verified = false; ZKML_V4_WRITE_UNVERIFIED=1, the file is still written (debug)");
    }
    assert!(
        v4_open,
        "The in-process check failed at L={} d_model=2^{} d_ff=2^{} seq=2^{} \
         with ZKML_R_FRAC={r_frac}. Check the row-scale bound and token handoff. \
         Prompt length: {prompt_len} of 2^{}. ZKML_GENERATE is {}.",
        dims.n_layers, dims.n_model_vars, dims.n_ff_vars, dims.n_s_vars, dims.n_s_vars,
        if generate { "SET" } else { "UNSET" },
    );

    let silu_tbls: Vec<&[B]> = weights.iter().map(|w| w.silu_table).collect();
    // F-1 (CC-51): at exactly 0xF6 the statement carries the fixed table and an out-of-table
    // scale is refused by name; every other byte is `layer_leaf_fracs` unchanged.
    let leaves: Vec<LayerLeafFracs> = {
        let sv = zkml_reduction::skel::stmt_version();
        let mut v = Vec::with_capacity(weights.len());
        for (l, w) in weights.iter().enumerate() {
            match layer_leaf_fracs_at(sv, l, w) {
                Ok(x) => v.push(x),
                Err(why) => {
                    eprintln!("REFUSED {why}");
                    zkml_proto::seed_exit::exit_wiped(2);
                }
            }
        }
        v
    };
    #[allow(unused_mut)]
    let mut stmt = zkml_proto::verifier_boundary::statement_of(

        &pcs, LABEL, &out.x0_c, m.x0_frac, &out.w_unemb_c, out.w_unemb_frac, &out.w_embed_c,
        // `None` under `ZKML_PRIVATE_PROMPT=1`: the prompt leaves the statement.
        (!out.private_prompt).then_some(&ids[..]),
        &out.out,
        out.hide_activations,

        &out.committed, &out.views,
        &silu_tbls, &leaves, out.adims, out.ldims, out.hdims, out.logits_value, rope_cfg,
    );

    // Version 4 has no port Ligero root (11.4): the statement roots are zero,
    // as in the auditor's expectation.
    if zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
        let z = [0u8; 32];
        stmt.x0_root = z;
        stmt.w_unemb_root = z;
        stmt.w_embed_root = z;
        for l in &mut stmt.layers {
            for r in l.roots.wq.iter_mut().chain(&mut l.roots.wo).chain(&mut l.roots.wk).chain(&mut l.roots.wv) {
                *r = z;
            }
            l.roots.gate = z;
            l.roots.up = z;
            l.roots.down = z;
        }
        // E-19 (4): the prover refuses its own statement by the verifier's name and writes no file.
        if let Err(r) = zkml_reduction::skel::v4v::refuse_v4_silu_fields(&stmt) {
            eprintln!("{}", r.line());
            zkml_proto::seed_exit::exit_wiped(2);
        }
    }

    let spill = out.layer_spill.as_ref();
    // A slab fault (R-12, R-13) fails the proof; no file is written.
    #[cfg(feature = "skel")]
    let verdict = if zkml_proto::skel::attempt::forced("residency_verdict") { Err("[T-SEED] forced residency verdict".to_string()) } else { zkml_proto::gpu1to1::residency::verdict() };
    #[cfg(not(feature = "skel"))]
    let verdict = zkml_proto::gpu1to1::residency::verdict();
    if let Err(why) = verdict {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(1);
    }
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    if zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::statement_v14::STMT_V14
        && zkml_proto::skel::v4::end::records().is_some_and(|(_, b)| b.mode == zkml_verifier::statement_v14::MODE_OPEN)
        && !zkml_proto::skel::v4::end::rs14_done()
    {
        eprintln!("row scales not bound before the first challenge: no RS14 in this version-4 open proof");
        zkml_proto::seed_exit::exit_wiped(2);
    }
    lat("before proof write");
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    zkml_proto::skel::attempt::abort_point("before_write");
    // S4-08 (CC-17): at exact 0xF6 the file is written to <path>.tmp, fsynced, gated by the seed log
    // (a repeated seed or an empty journal refuses by name), renamed, and the directory is fsynced.
    // Every other byte writes in place, as before.
    let stmt_out = zkml_reduction::skel::stmt_version();
    let atomic = proof_wire::AtomicOut::new(std::path::Path::new(&path), zkml_verifier::fasr_next::is_v6zk(stmt_out));
    let write_path: String = atomic.tmp().to_string_lossy().into_owned();
    // Read the seed record before `end::clear` drops the O_end state.
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    let seed_rec = zkml_proto::skel::v4::end::seed_journal_capture(stmt_out).unwrap_or_else(|e| {
        eprintln!("REFUSED {e}");
        zkml_proto::seed_exit::exit_wiped(2)
    });
    #[allow(unused_mut)]
    let mut n = proof_wire::write_proof_file_spilled(&write_path, &stmt, &out.proof, spill)
        .expect("write the proof file");
    #[cfg(feature = "skel")]
    if zkml_reduction::skel::any_on() {
        let k = match zkml_proto::skel::append_section(&write_path) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("append the skel section: {e}");
                zkml_proto::seed_exit::exit_wiped(2)
            }
        };
        println!("[SKEL] section {k} B appended");
        n += k;
        zkml_proto::skel::v4::end::clear();
    }
    let gate = || -> Result<(), String> {
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        if let Some((rec, dir)) = &seed_rec {
            return zkml_proto::hide_seed::record_prove_seed(stmt_out, dir, rec)
                .map(|_| ())
                .map_err(|e| format!("{}: {}", e.name, e.detail));
        }
        Ok(())
    };
    if let Err(r) = atomic.commit(gate, || {
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        zkml_proto::skel::attempt::abort_point("after_finish_before_rename");
    }) {
        match r {
            proof_wire::CommitRefusal::Gate(why) => eprintln!("REFUSED {why}; no proof file written"),
            proof_wire::CommitRefusal::Io(e) => eprintln!("REFUSED proof file commit: {e}; no proof file written"),
        }
        zkml_proto::seed_exit::exit_wiped(2);
    }
    lat("proof written");
    #[cfg(feature = "skel")]
    let c = proof_wire::census_spilled_at_statement(&out.proof, spill);
    #[cfg(not(feature = "skel"))]
    let c = proof_wire::census_spilled(&out.proof, spill);
    let stmt_bytes = stmt.to_bytes().len();

    let head_bytes = proof_wire::part_bytes(&out.proof.head);

    let layer_bytes = match spill {
        None => proof_wire::part_bytes(&out.proof.layers[0]),
        Some(s) => s.raw_len(0).expect("a proved model has a layer 0"),
    };
    let x0_bytes = proof_wire::part_bytes(&out.proof.x0_open);

    let declared_reveal = match spill {
        None => out.proof.reveal_bytes(),
        Some(s) => s.reveal_bytes(),
    };

    let mut s0 = stmt.clone();
    s0.layers.clear();
    let stmt_fixed = s0.to_bytes().len();
    let stmt_per_layer = (stmt_bytes - stmt_fixed) / dims.n_layers;

    println!("wrote {path}");
    // **THE CLAIM, IN MACHINE-READABLE LINES.** The prover advertises the
    // RESPONSE it derived; an auditor puts those numbers into its OWN
    // expectation file (`zkml_expect_from_model --prompt-len`) and the proof is
    // what has to establish them. Printed as `KEY=value` because
    // `tests/out_of_process_verify.rs` parses it: and because "the prover told
    // me" is exactly the right provenance for a CLAIM, as opposed to for the
    // model roots, which the auditor must derive itself.
    println!(
        "PROMPT_LEN={}\nRESPONSE={}\nEOS_IDS={}\nOUT_POS={}\nOUT_TOKEN={}\nTOKEN_IDS={}",
        out.out.prompt_len,
        out.out.response.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","),
        // THE EOS SET this statement carries, in the spelling
        // `zkml_expect_from_model --eos-ids` takes. Empty when the span fills
        // the window.
        out.out.eos_ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","),
        // The LAST claimed position and the LAST response token, kept under
        // their old names so the scripts that grep for them keep working. At the
        // default `prompt_len = seq_len` they are the whole claim.
        out.out.pos(out.out.len() - 1),
        out.out.response[out.out.len() - 1],
        // THE FED SEQUENCE: under `ZKML_GENERATE` its tail is what this run
        // generated, not what the model's token source held.
        ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
    );
    println!(
        "  dims: L={} seq=2^{} d_model=2^{} d_ff=2^{} d_head=2^{} {}q/{}kv vocab=2^{}",
        dims.n_layers, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars, dims.n_dim_vars,
        dims.n_q_heads, dims.n_kv_heads, dims.n_vocab_vars
    );
    if generate {
        // GENERATION against the PROVE it feeds, both walls, so the line says
        // which of the two a generate-mode run is actually spending its time in.
        println!(
            "  generate wall         {gen_s:.3} s over {} greedy forwards ({:.3}x the prove wall)",
            // Under `riw` the prover ran R-1 of them and its CAPTURING FORWARD was
            // the R-th, so that one is in the `forward` bucket below and not here.
            if riw { out.out.len() - 1 } else { out.out.len() },
            gen_s / prove_s.max(f64::MIN_POSITIVE)
        );
    }
    println!("  prove wall            {prove_s:.3} s");

    println!(
        "    commit {:.3} s | forward {:.3} s | PROVE {:.3} s | verify {:.3} s",
        out.timings.commit, out.timings.forward, out.timings.prove, out.timings.verify
    );

    if zkml_proto::runtime::flag("ZKML_PROFILE") {
        let ti = &out.timings;
        zkml_proto::profile::print_phase_leaves("phase.start", "setup.commit", ti.commit);
        zkml_proto::profile::print_phase_leaves("setup.commit", "fwd.witness", ti.forward);
        zkml_proto::profile::print_phase_leaves("fwd.witness", "PROVE", ti.prove);
        zkml_proto::profile::print_region_report("zkml_prove_to_file");
    }
    println!("  FILE TOTAL            {n} B  ({:.3} MiB)", n as f64 / 1048576.0);
    println!("    statement           {stmt_bytes} B");
    println!("    proof               {} B", c.total);
    println!(
        "      cast reveals      {} B over {} elems  ({:.3} B/elem MEASURED)",
        c.cast_reveal,
        c.cast_elems,
        c.bytes_per_cast_elem()
    );
    // **THE TOKEN BINDING'S PRICE, ON THE WIRE.** Both ends, separated: the
    // revealed logits row is the OUTPUT side and is `8·2^n_vocab_vars` bytes,
    // O(1) in the layer count; the rest is the INPUT side's gather sum-check and
    // its terminal claims. The gather's Ligero opening is inside `ligero` with
    // every other opening, so it is named here rather than double-counted.
    let gather_open = match &out.proof.embed_gather {
        zkml_reduction::embed_scatter::EmbedGatherProof::Public { w_open, .. } => {
            proof_wire::part_bytes(w_open)
        }
        // EACH INSTANCE's table opening and `x0` fold opening: the third (the
        // multiplicity column's) is inside that instance's tree and already in
        // `lookup_perm`, so counting it here would double it.
        // …plus the suffix tie's two openings when the window has a public run.
        zkml_reduction::embed_scatter::EmbedGatherProof::Private(m, suffix) => {
            m.folds
                .iter()
                .map(|f| proof_wire::part_bytes(&f.e_fold) + proof_wire::part_bytes(&f.x0_fold))
                .sum::<usize>()
                + suffix.as_ref().map_or(0, |st| {
                    proof_wire::part_bytes(&st.x0_open) + proof_wire::part_bytes(&st.e_open)
                })
        }
    };
    println!(
        "    TOKEN BINDING       {} B total ({:.3}% of the proof) = logits rows {} B (output) \
         + gather sum-check/claims {} B + gather opening {} B (input, counted in ligero)",
        c.token_binding + gather_open,
        100.0 * (c.token_binding + gather_open) as f64 / c.total as f64,
        c.logit_rows,
        c.token_binding - c.logit_rows,
        gather_open,
    );
    // COMMITMENTS vs OPENINGS vs COLUMNS. The statement carries one Merkle root
    // per commitment; the proof carries one `LigeroProofExt` per opening and
    // `queries` columns inside each. Printed together because "batch the
    // openings that share a commitment" is only a lever if some commitment is
    // opened more than once, and that is what these three numbers settle.
    let roots = stmt.roots();
    let distinct: std::collections::BTreeSet<_> = roots.iter().collect();
    println!(
        "    COMMITMENTS {} ({} distinct) | LIGERO OPENINGS {} | COLUMNS {} ({:.1}/opening) \
         | merkle path nodes {}",
        roots.len(),
        distinct.len(),
        c.ligero_openings,
        c.ligero_cols,
        c.ligero_cols as f64 / c.ligero_openings.max(1) as f64,
        c.ligero_path_nodes,
    );
    // WHERE THE LIGERO BYTES ARE, and what a Merkle MULTIPROOF would save.
    //
    // Every opening ships `queries` independent root-to-leaf paths over ONE tree,
    // so the upper levels are re-sent up to `queries` times. A multiproof sends
    // each distinct sibling once and lets the verifier fold the queried leaves
    // together. The count below is the exact node set such a proof needs; it is
    // reported rather than implemented because it changes the verifier's
    // `verify_path` loop and the wire format, which is a bigger change than a
    // deduplication.
    let mut all_paths = 0usize;
    let mut multi_paths = 0usize;
    let mut idx_bytes = 0usize;
    {
        let mut openings: Vec<&zkml_proto::hash_pcs::LigeroProofExt> =
            vec![&out.proof.head.w_open, &out.proof.x0_open];
        for l in &out.proof.layers {
            for o in [&l.mlp.mlp.down_open, &l.mlp.mlp.gate_open, &l.mlp.mlp.up_open] {
                openings.extend(o.as_ref());
            }
            // FOUR fused attention openings, not `2·n_q + 2·n_kv` per-head ones.
            if let Some(wo) = &l.attn.w_open {
                openings.extend([&wo.wq.open, &wo.wo.open, &wo.wk.open, &wo.wv.open]);
            }
        }
        for o in openings {
            let (_, cols) = o.wire_parts();
            let depth = cols.first().map(|(_, _, p)| p.len()).unwrap_or(0);
            all_paths += cols.iter().map(|(_, _, p)| p.len()).sum::<usize>();
            idx_bytes += cols.len() * 8;
            // Walk the tree upward: at each level the known nodes are the ones
            // derivable from the queried leaves; a sibling that is not itself
            // known must be transmitted.
            let mut known: std::collections::BTreeSet<usize> =
                cols.iter().map(|(i, _, _)| *i).collect();
            for _ in 0..depth {
                multi_paths += known.iter().filter(|i| !known.contains(&(*i ^ 1))).count();
                known = known.iter().map(|i| i >> 1).collect();
            }
        }
    }
    println!(
        "    MERKLE PATHS {} nodes ({} B) -> multiproof would need {} nodes ({} B), \
         saving {} B = {:.2}% of the proof | redundant column indices {} B = {:.2}%",
        all_paths,
        all_paths * 32,
        multi_paths,
        multi_paths * 32,
        (all_paths - multi_paths) * 32,
        100.0 * ((all_paths - multi_paths) * 32) as f64 / c.total as f64,
        idx_bytes,
        100.0 * idx_bytes as f64 / c.total as f64,
    );
    println!("      ligero openings   {} B", c.ligero);
    println!("      wide-exp deltas   {} B", c.wide_exp);
    println!("      softmax requant   {} B", c.requant);

    let rq = proof_wire::requant_split(&out.proof);
    let hist = |h: &[usize; 10]| {
        h.iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .map(|(i, n)| format!("{}B:{n}", i + 1))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!(
        "        z          {} B ({:.3} B/elem) over {} instances x {} elems",
        rq.z_bytes,
        rq.z_bytes as f64 / rq.elems.max(1) as f64,
        rq.instances,
        rq.elems / rq.instances.max(1),
    );
    println!("        z varints    {}", hist(&rq.z_hist));
    let (now, leb) = (rq.z_bytes, rq.z_varint_bytes);
    println!(
        "        z: {now} B now vs {leb} B as pure LEB128 ({:.3}x from the bit-packing, \
         {:.2}% of the proof)",
        leb as f64 / now.max(1) as f64,
        100.0 * (leb as f64 - now as f64) / c.total as f64,
    );
    println!("        max folded |z| {}", rq.max_z_mag);
    println!("      sumcheck rounds   {} B", c.sumcheck);
    println!("      claims + framing  {} B", c.claims);
    println!("      lookup perms      {} B", c.lookup_perm);

    println!(
        "    REVEAL LAYER (packed) {} B = {:.2}% of proof | max mag: cast {} requant {} delta {} \
         wide-exp s_max {}",
        c.reveal_layer(),
        100.0 * c.reveal_layer() as f64 / c.total as f64,
        c.max_cast_mag,
        c.max_requant_mag,
        c.max_wide_exp_delta,
        c.max_wide_exp_smax,
    );
    println!("    PER PART: head {head_bytes} B | one layer {layer_bytes} B | x0 open {x0_bytes} B");
    println!(
        "    MASKED PORT: {} B over {} units | head {} B | layers {} B (a bucket of its own; in the parts above)",
        c.masked_port,
        c.masked_units,
        c.masked_head,
        c.masked_port - c.masked_head
    );
    println!(
        "    statement: fixed {stmt_fixed} B + {} x {stmt_per_layer} B/layer",
        dims.n_layers
    );
    println!(
        "  DECLARED `proof.reveal_bytes()` = {declared_reveal} B ({:.2} MiB) \
         -- the published accumulator. MEASURED proof is {:.3}x that.",
        declared_reveal as f64 / 1048576.0,
        c.total as f64 / declared_reveal.max(1) as f64
    );

    let parts = (head_bytes + dims.n_layers * layer_bytes + x0_bytes) as i64;
    let residue = c.total as i64 - parts;
    let l16 = (head_bytes + 16 * layer_bytes + x0_bytes) as i64 + residue;
    println!(
        "    => L=16 at THIS shape would be {l16} B ({:.2} MiB) of proof \
         [per-part residue {residue:+} B]",
        l16 as f64 / 1048576.0
    );

    assert_eq!(c.unbucketed(), 0, "the census lost {} B of {} B", c.unbucketed(), c.total);

    if zkml_reduction::runtime::flag("ZKML_PROFILE") {
        zkml_proto::profile::print_report("zkml_prove_to_file", t0.elapsed());

        zkml_proto::gpu_dispatch::print_report("zkml_prove_to_file");
    }
    // **AND THE MEMORY, ON THE PATH THAT IS THE WHOLE POINT.** Outside the
    // `ZKML_PROFILE` gate because `ZKML_RSS_MS` is its own gate and the two
    // questions are separate: M1 is blocked on memory, not on seconds, and
    // requiring a second flag to read the first one is how `ZKML_LAZY_MIRROR`
    // got to be printed-and-unread. Silent unless `ZKML_RSS_MS` is set.
    print_memory_report();
    // One machine-readable line per run, so a size sweep is a `grep`.
    println!(
        "PROOF_SIZE_CSV,{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        dims.n_layers, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars, dims.n_dim_vars,
        dims.n_q_heads, dims.n_kv_heads, dims.n_vocab_vars, n, stmt_bytes, c.total, c.cast_reveal,
        c.cast_elems, c.ligero, head_bytes, layer_bytes, x0_bytes, declared_reveal, stmt_fixed,
        stmt_per_layer
    );
    // The draw counts for the privacy gate, only with a 1:1 flag or the gate
    // on.
    zkml_proto::gpu1to1::trace::print_exit();
    lat("end of main");
}

/// Test builds only. `ZKML_1TO1_TEST_REFUSE=release`: one real slab
/// refusal before proving, so the run must end at the verdict (exit 1, no
/// proof file). `=v1_no_slab`: the v1 check before the first commitment.
#[cfg(feature = "gk_test")]
fn test_refusal_knob() {
    let res = zkml_proto::gpu1to1::residency::force_refusal_for_tests;
    let r = match std::env::var("ZKML_1TO1_TEST_REFUSE").as_deref() {
        Ok("release") => res(),
        Ok("v1_no_slab") => zkml_proto::gpu1to1::residency::v1_before_first_commit(),
        Ok(other) => Err(format!("[1TO1-SLAB-TEST] unknown ZKML_1TO1_TEST_REFUSE={other}")),
        Err(_) => return,
    };
    if let Err(why) = r {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(2);
    }
}
