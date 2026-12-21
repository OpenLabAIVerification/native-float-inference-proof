use std::process::ExitCode;

use zkml_reduction::proof_wire;
use zkml_reduction::resident::model::sound::LayerSource;
use zkml_reduction::verifier_boundary::verify_sound_inference_streamed_sv;
use zkml_verifier::expectation::ModelExpectation;

const USAGE: &str =
    "usage: zkml_verify_file <proof-file> (--expect <expectation-file> | --unbound) \
     [--links <link-file>]... [--registered-mr14 <file>] [--expect-reject] [--tabexp-asset <file>] [--no-simd] [--no-avx512]\n\
     \n\
     --expect <file>  the client's own model expectation. For registered F7, \
     use pt1_expect and pass its matching sidecar with --registered-mr14. \
     See scripts/verify_registered.py. A mismatch is a REFUSAL naming the field.\n\
     --links <file>   ONE rotation link, repeatable and IN ORDER. A registered \
     hiding commitment may be opened only `K_MAX_OPENINGS` times in its lifetime, \
     so an owner rotates to a fresh commitment and proves the new one holds the \
     same tensor. The chain is walked from the expectation's roots to the \
     statement's; a broken, reordered or short chain is a REFUSAL naming which.\n\
     --registered-mr14 <file>  the registered `.mr14` file (53, 67 or 171 B) for \
     0xF6 or 0xF7 private O_end verification (refused at other bytes).\n\
     --unbound        verify the proof's internal consistency ONLY. The verdict says \
     so: it establishes nothing about which model ran.\n\
     env ZKML_VERIFY_THREADS=N  size the rayon pool to N threads (1 to 1024). Cost only: \
     same checks, same refusals. Unset: 1 thread (the 1-core form of record; \
     RAYON_NUM_THREADS and the cgroup quota do not size this pool).";

/// Writes the TabExp asset file and prints its digest (not a verify).
fn make_tabexp_asset(out: &str) -> ExitCode {
    use zkml_reduction::cast_exact_ref::exp::{ExpCfg, ExpTables, TabExp};
    let tab = ExpCfg::attention(6)
        .map_err(|e| format!("{e:?}"))
        .and_then(|c| ExpTables::build(c).map_err(|e| format!("{e:?}")))
        .and_then(|t| TabExp::build(&t).map_err(|e| format!("{e:?}")));
    match tab.and_then(|t| std::fs::write(out, zkml_reduction::skel::tabexp_asset::to_bytes(&t)).map(|_| t.digest()).map_err(|e| e.to_string())) {
        Ok(d) => {
            println!("TABEXP asset {out} digest {}", d.iter().map(|b| format!("{b:02x}")).collect::<String>());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("cannot write the asset: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(target_os = "linux")]
fn thp_hint_reexec() {
    use std::os::unix::process::CommandExt;
    let cur = std::env::var("GLIBC_TUNABLES").unwrap_or_default();
    let mark = zkml_reduction::runtime::THP_REEXEC_MARK;
    let Some(tun) = zkml_reduction::runtime::thp_reexec_tunables(&cur, std::env::var_os(mark).is_some()) else { return };
    let Ok(exe) = std::env::current_exe() else { return };
    let _ = std::process::Command::new(exe).args(std::env::args_os().skip(1)).env("GLIBC_TUNABLES", tun).env(mark, "1").exec();
}

/// Refusal text of a build without feature `wire-classify` (tests/wcls_bin_refusal.rs reads it).
#[cfg(not(feature = "wire-classify"))]
const WCLS_NEEDS_FEATURE: &str =
    "REFUSED WCLS_NEEDS_FEATURE (ZKML_WIRE_SPANS_OUT, ZKML_WCLS_SUMMARY_OUT and ZKML_WCLS_VIOLATIONS_OUT need feature wire-classify)";
/// Refusal text of `ZKML_WCLS_VIOLATIONS_OUT` set alone in a `wire-classify` build.
#[cfg(feature = "wire-classify")]
const WCLS_VIOL_UNARMED: &str =
    "REFUSED WCLS_VIOL_UNARMED (ZKML_WCLS_VIOLATIONS_OUT needs ZKML_WCLS_SUMMARY_OUT or ZKML_WIRE_SPANS_OUT)";

fn main() -> ExitCode {
    #[cfg(target_os = "linux")]
    thp_hint_reexec();
    let code = run();

    #[cfg(feature = "fs_trace")]
    zkml_reduction::fs_trace::flush();
    code
}

/// Name of the opt-in side metric knob: the rayon pool size of this process.
const VERIFY_THREADS_VAR: &str = "ZKML_VERIFY_THREADS";

/// The verify pool of this process, sized BEFORE `init_rayon_pool` runs.
/// `ZKML_VERIFY_THREADS=N` (1 to 1024) gives N threads. UNSET gives 1 thread
/// (the single-core form of record): the cgroup quota, the affinity mask and
/// `RAYON_NUM_THREADS` do not size this pool. Set but not a number in range:
/// a configuration error, exit 2, never a silent default. The knob changes
/// cost only: every check, the transcript order and every refusal site are
/// the same at any N. Returns the thread count and whether the knob was set.
fn verify_threads_pool() -> Result<(usize, bool), String> {
    let (n, set) = match std::env::var(VERIFY_THREADS_VAR) {
        Err(_) => (1usize, false),
        Ok(v) => {
            let n = v
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=1024).contains(n))
                .ok_or_else(|| format!("{VERIFY_THREADS_VAR}={v:?} is not a whole number from 1 to 1024"))?;
            (n, true)
        }
    };
    // The main thread is worker 0: a pool of 1 has no other thread, so no
    // job crosses threads (no futex hand-off, no second stack).
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .use_current_thread()
        .stack_size(zkml_reduction::runtime::WORKER_STACK_BYTES)
        .build_global()
        .map_err(|e| format!("{VERIFY_THREADS_VAR}={n}: the global pool already exists: {e}"))?;
    Ok((n, set))
}

const CHECK_OFF_VARS: [&str; 2] = ["ZKML_SKEL_KILL", "ZKML_SKEL_MUT7"];

/// The name of the refusal when a check-off hook is set at start.
const NAME_CHECK_OFF_ENV: &str = "CHECK_OFF_ENV";

/// The verdict-line tag of the build: a test-support verifier is never of record.
const BUILD_TAG: &str = if cfg!(feature = "test-support") { " [test-support verifier build]" } else { "" };

fn run() -> ExitCode {
    // Refused in every build: a reader of record has none, a test build would turn checks off.
    if let Some(v) = CHECK_OFF_VARS.iter().find(|v| std::env::var_os(v).is_some()) {
        println!("REFUSED ({NAME_CHECK_OFF_ENV}: {v} is set; it turns verifier checks off)");
        return ExitCode::from(2);
    }
    let pinned = match verify_threads_pool() {
        Ok(n) => n,
        Err(m) => {
            eprintln!("{m}");
            return ExitCode::from(2);
        }
    };
    zkml_reduction::runtime::init_rayon_pool();
    if pinned.1 {
        println!("verify threads = {} ({VERIFY_THREADS_VAR}; side metric, not the 1-core cell)", pinned.0);
    }
    // Test seam (test-support builds only): turn parts of the v4 private path off.
    #[cfg(feature = "test-support")]
    if let Some(m) = std::env::var("ZKML_TEST_PARTS_OFF").ok().and_then(|v| v.parse::<u8>().ok()) {
        zkml_reduction::skel::v4v::force_parts_off(m);
        println!("test seam: v4 private parts off, mask {}", m & 15);
    }
    // S4 WC (P0-3): diagnostic emitter of `wire_spans.json`. Never of record: a build without
    // feature `wire-classify` refuses the variable instead of ignoring it.
    let wire_spans_out = std::env::var_os("ZKML_WIRE_SPANS_OUT");
    // The classifier summary (WCLS_COUNT, FS membership): also on a refused verify, where it
    // reads `verified: false, verdict: FAIL` and no `wire_spans.json` is written.
    let wcls_summary_out = std::env::var_os("ZKML_WCLS_SUMMARY_OUT");
    let wcls_viol_out = std::env::var_os("ZKML_WCLS_VIOLATIONS_OUT");
    #[cfg(not(feature = "wire-classify"))]
    if wire_spans_out.is_some() || wcls_summary_out.is_some() || wcls_viol_out.is_some() {
        eprintln!("{WCLS_NEEDS_FEATURE}");
        return ExitCode::from(2);
    }
    // the violation list is written only by an armed classifier: alone it would do nothing
    #[cfg(feature = "wire-classify")]
    if wcls_viol_out.is_some() && wire_spans_out.is_none() && wcls_summary_out.is_none() {
        eprintln!("{WCLS_VIOL_UNARMED}");
        return ExitCode::from(2);
    }
    let mut path: Option<String> = None;
    let mut expect_path: Option<String> = None;
    let mut reg_mr14_path: Option<String> = None;
    let mut unbound = false;
    let mut link_paths: Vec<String> = Vec::new();
    // For the tamper gates: assert the file is REFUSED, and treat acceptance as
    // the failure. A tamper test whose only signal is "the exit code changed" is
    // weak; this makes the expectation explicit in the command line.
    let mut expect_reject = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--expect-reject" => expect_reject = true,
            "--unbound" => unbound = true,
            // REPEATABLE and ORDERED: `--links a --links b` is the chain a then b,
            // and the walk refuses the other order (see `walk_chain`). A variadic
            // `--links a b c` would make "the next argument is a file" depend on
            // whether it starts with `--`, which is how a path becomes a flag.
            "--links" => match args.next() {
                Some(p) => link_paths.push(p),
                None => {
                    eprintln!("--links needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--registered-mr14" => match args.next() {
                Some(p) => reg_mr14_path = Some(p),
                None => {
                    eprintln!("--registered-mr14 needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--no-simd" => zkml_reduction::simd_dot::set_scalar_only(true),
            "--no-avx512" => zkml_reduction::simd_dot::set_avx512_off(true),
            "--tabexp-asset" => match args.next() {
                Some(p) => zkml_reduction::skel::tabexp_asset::set_path(p.into()),
                None => {
                    eprintln!("--tabexp-asset needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--make-tabexp-asset" => match args.next() {
                Some(p) => return make_tabexp_asset(&p),
                None => {
                    eprintln!("--make-tabexp-asset needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--expect" => match args.next() {
                Some(p) => expect_path = Some(p),
                None => {
                    eprintln!("--expect needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            other if other.starts_with("--") => {
                eprintln!("unknown option `{other}`\n{USAGE}");
                return ExitCode::from(2);
            }
            other if path.is_none() => path = Some(other.to_string()),
            other => {
                eprintln!("unexpected argument `{other}`\n{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(path) = path else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };

    if expect_path.is_some() == unbound {
        eprintln!(
            "give exactly one of --expect <file> and --unbound.\n\
             A proof file alone establishes only that some assignment is consistent with \
             roots THAT FILE ITSELF CHOSE; it names no model. Supply the expectation you \
             hold, or say --unbound and read the downgraded verdict.\n{USAGE}"
        );
        return ExitCode::from(2);
    }

    if !link_paths.is_empty() && expect_path.is_none() {
        eprintln!(
            "--links needs --expect. A rotation chain is walked FROM the roots an expectation \
             pins TO the roots this statement carries; with no expectation there is no \
             starting point and verifying the links would establish nothing.\n{USAGE}"
        );
        return ExitCode::from(2);
    }

    // Read the auditor's file FIRST: an unreadable expectation is the auditor's
    // own configuration error, and answering it with a verdict about the proof
    // would be the wrong answer to the wrong question.
    enum ExpReadErr {
        Dev(u8),
        Other(String),
    }
    let expected = match &expect_path {
        None => None,
        Some(p) => match std::fs::read(p)
            .map_err(|e| ExpReadErr::Other(e.to_string()))
            .and_then(|b| {
                ModelExpectation::from_bytes(&b).map_err(|e| match e {
                    zkml_verifier::wire::WireError::DevNotOfRecord(ver) => ExpReadErr::Dev(ver),
                    other => ExpReadErr::Other(format!("{other:?}")),
                })
            }) {
            Ok(e) => Some(e),
            Err(ExpReadErr::Dev(ver)) => {
                println!("[VERIFIER-BUILD] stmt_dev={}", zkml_verifier::fasr_next::DEV_BUILD);
                if let Some(line) = zkml_verifier::fasr_next::dev_statement_refusal_line(ver) {
                    println!("{line}");
                } else {
                    println!("REFUSED ({})", zkml_verifier::wire::WireError::DevNotOfRecord(ver));
                }
                return ExitCode::from(2);
            }
            Err(ExpReadErr::Other(e)) => {
                eprintln!(
                    "cannot read the expectation file `{p}`: {e}\n\
                     (a `.zkp` is NOT an expectation file — it has different magic, \
                     deliberately.)"
                );
                return ExitCode::from(2);
            }
        },
    };

    // **THE PROFILE COMES FROM THE FILE, BEFORE ANY FLAG IS READ.**
    //
    // Which module of the stack a proof is checked under must not be shell
    // hygiene. Every arm screen downstream (`verify_committed_requant`,
    // `verify_lean_cast`, `verify_mlp_half_sound_general`, the committed-cast
    // and bf16 dispatches) asks the process which arm it wants; with an
    // expectation in hand, the process's answer is the auditor's own file. The
    // file WINS over the shell: it is the input obtained independently of the
    // prover: and a shell that disagrees is a configuration error, exit 2,
    // named, not a verdict about the proof.
    //
    // `--unbound` adopts nothing and the shell decides, which is one more thing
    // that verdict does not establish.
    if let Some(e) = &expected {
        if let Err(why) = zkml_reduction::privacy_profile::adopt(e.profile) {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    }
    zkml_reduction::privacy_profile::print_profile_line();

    let svr = expected
        .as_ref()
        .map(|e| e.statement_version())
        .unwrap_or_else(zkml_verifier::statement_v13::StatementVersion::v125);
    let sb_hex = svr.sb13.as_ref().map_or("none".to_string(), |b| {
        blake3::hash(&b.bytes()).as_bytes().iter().map(|x| format!("{x:02x}")).collect()
    });
    println!("statement version: ({}, {:#010x}, {sb_hex})", svr.stmt_version, svr.field_id);
    println!("[VERIFIER-BUILD] stmt_dev={}", zkml_verifier::fasr_next::DEV_BUILD);
    if let Some(line) = zkml_verifier::fasr_next::dev_statement_refusal_line(svr.stmt_version) {
        println!("{line}");
        return ExitCode::from(2);
    }
    let f6_byte = zkml_verifier::fasr_next::is_v6zk(svr.stmt_version);
    if reg_mr14_path.is_some() && !f6_byte {
        println!("REFUSED ({})", zkml_reduction::fasr_next::c2p_verify::v4::NAME_REG_END_BYTE);
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if let Err(why) = svr.port_ok() {
        println!("REFUSED (statement version: {why})");
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if svr.sb13.as_ref().is_some_and(|b| b.fp8_grid == zkml_verifier::statement_v13::GRID_OCP448)
        && zkml_reduction::fp8::set_grid(zkml_reduction::fp8::Fp8Grid::Ocp448).is_err()
    {
        println!("REFUSED (fp8 grid already set)");
        return ExitCode::FAILURE;
    }
    // THE LAYER DESIGN comes from the auditor's file too (absent = the port),
    // never the proof or the shell; a shell that disagrees is exit 2.
    let design = expected.as_ref().map(|e| e.layer_design()).unwrap_or_default();
    for (name, knob) in [
        (zkml_reduction::skel::DESIGN_VAR, zkml_reduction::skel::design_env_set()),
        (zkml_reduction::skel::AUDIT_DESIGN_VAR, zkml_reduction::skel::audit_design_env_set()),
    ] {
        match knob {
            Ok(None) => {}
            Ok(Some(s)) if s.design() == design => {}
            Ok(Some(s)) => {
                eprintln!(
                    "{name}={s:?} disagrees with the auditor's layer design {:?}",
                    zkml_reduction::skel::Stages::from_design(design)
                );
                return ExitCode::from(2);
            }
            Err(why) => {
                eprintln!("{why}");
                return ExitCode::from(2);
            }
        }
    }
    if let Err(why) = design.allowed_at(svr.stmt_version) {
        println!("REFUSED (layer design: {why})");
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    let stages = zkml_reduction::skel::Stages::from_design(design);
    // `SB14` at version 4 (it carries `n_g`), `SB13` at version 3.
    let sb_bytes = match zkml_verifier::statement_v13::first_absorb_any(svr.stmt_version, svr.sb13.as_ref(), svr.n_g) {
        Ok(b) => b,
        Err(why) => {
            println!("REFUSED (statement version: {why})");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    };
    if let Err(why) = zkml_reduction::skel::adopt(stages, svr.stmt_version, sb_bytes) {
        eprintln!("{why}");
        return ExitCode::from(2);
    }
    let skel = stages.any();
    println!("layer design: {}", if skel { format!("new {stages:?}") } else { "port".to_string() });
    if skel {
        if let Err(why) = zkml_reduction::skel::layer_profile_ok() {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    }
    // Registered O_end MR14 screen (S2-3): exact 0xF6 private requires --registered-mr14,
    // checked before proof decode; non-0xF6 bytes were refused above by NAME_REG_END_BYTE.
    let parsed_mr14 = if let Some(ref p) = reg_mr14_path {
        let raw = match std::fs::read(p) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("cannot read --registered-mr14 `{p}`: {e}");
                return ExitCode::from(2);
            }
        };
        match zkml_verifier::registration_v4::v6zk::parse_mr14_file(&raw) {
            Ok(f) => Some(f),
            Err(why) => {
                println!("REFUSED ({why})");
                return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
            }
        }
    } else {
        None
    };
    // CC-53: the E(W) digest of the registration is the FIRST absorb of the exact-0xF6 transcript.
    let ew_reg = parsed_mr14
        .as_ref()
        .filter(|_| f6_byte)
        .and_then(|f| {
            let mut r_r = [0u8; 32];
            r_r.copy_from_slice(&f.mr14[12..44]);
            zkml_reduction::fasr_next::v6_guards::registered_envelope(&r_r)
        });
    zkml_reduction::fasr_next::v6_guards::install_ew_digest(
        ew_reg.as_ref().map(zkml_reduction::fasr_next::v6_guards::ew_envelope_digest),
    );
    if f6_byte && zkml_reduction::privacy_profile::active().hiding().0 && parsed_mr14.is_none() {
        println!("REFUSED ({})", zkml_reduction::skel::v4v::NAME_REG_MR14_MISSING);
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    // YELLOW-2c: at exact 0xF6 the auditor's registered expectation must carry the `MR14` of the
    // `--registered-mr14` file (53 B, byte-equal). Refused by name before any proof decode.
    if let (true, Some(f), Some(e)) = (f6_byte, parsed_mr14.as_ref(), expected.as_ref()) {
        if let Err(name) = zkml_verifier::registration_v4::v6zk::check_expect_binding(e.reg_mr14.as_ref(), &f.mr14) {
            println!("REFUSED ({name})");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    }
    // A section the statement does not fix is refused both ways, by name.
    match zkml_reduction::skel::has_section(&path) {
        Ok(true) if !skel => {
            println!("REFUSED (layer design: the file carries a new-design section; the statement fixes the port)");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
        Ok(false) if skel => {
            println!("REFUSED (layer design: the statement fixes a new-design layer; the file has no section)");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
        _ => {}
    }
    let v4 = zkml_verifier::fasr_next::base_version(svr.stmt_version) == zkml_verifier::statement_v14::STMT_V14;
    let opened = if v4 {
        // Version 4: the file is container 8, read by the version-4 verifier.
        let pins = expected.as_ref().and_then(|e| e.v4_pins());
        let design = expected.as_ref().map(|e| e.layer_design());
        // A test-support build reads the registered test shapes (1x128x1); the
        // verifier of record has the settled layouts only.
        #[cfg(feature = "test-support")]
        let doors = zkml_reduction::skel::v4v::Doors::TestShapes;
        #[cfg(not(feature = "test-support"))]
        let doors = zkml_reduction::skel::v4v::Doors::Record;
        match zkml_reduction::skel::v4v::open_v4(&path, &svr, design, pins, doors) {
            Ok(v) => {
                if let Some(ref f) = parsed_mr14 {
                    let mr14 = f.mr14;
                    if zkml_reduction::skel::v4drv::with(|drv| {
                        drv.set_registered_mr14(mr14);
                        Ok(())
                    })
                    .is_none()
                    {
                        let why = zkml_reduction::skel::v4drv::refusal()
                            .map(|r| r.line())
                            .unwrap_or_else(|| "v4 verifier not active when setting registered MR14".into());
                        println!("REFUSED ({why})");
                        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
                    }
                }
                Ok(v)
            }
            Err(r) => {
                println!("REFUSED ({})", r.line());
                return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
            }
        }
    } else if skel {
        zkml_reduction::skel::open_proof_file_skel(&path)
    } else {
        proof_wire::open_proof_file(&path)
    };
    let (stmt, streamed) = match opened {
        Ok(v) => v,
        Err(e) => {
            // A malformed file is a REFUSAL, not a crash. The decoder is total
            // (`zkml_verifier::wire`), so this branch is reached by every
            // truncation and every forged length prefix.
            // CC-35: a 0xF6 magnitude run in the wrong arm or width keeps its named refusal.
            if let Some(name) = proof_wire::take_v6_mags_refusal() {
                println!("REFUSED ({name})");
            }
            println!("REFUSED (undecodable): {e}");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    };

    println!("statement: {} layers, pcs_queries={}", stmt.layers.len(), stmt.pcs_queries);
    // **THE CLAIM, IN ONE LINE AN OPERATOR CAN READ.** The response is what the
    // proof is about; printing only "VERIFIED" would leave a reader unable to
    // say WHAT was verified. `R` is spelled out because a one-token claim and a
    // whole response are the same verdict line otherwise.
    println!(
        "statement: prompt_len={}, R={} claimed position(s), response={:?}, eos_ids={:?} \
         (span {})",
        stmt.prompt_len,
        stmt.response.len(),
        &stmt.response[..stmt.response.len().min(32)],
        stmt.eos_ids,

        match 1usize.checked_shl(u32::try_from(stmt.dims.n_s_vars).unwrap_or(u32::MAX)) {
            Some(s) if stmt.prompt_len as usize + stmt.response.len() == s + 1 => "fills the window",
            Some(_) => "ends early, on an EOS token",
            None => "n_s_vars out of range; refused below",
        }
    );
    if !stmt.shape_ok() {
        println!("REFUSED (statement shape)");
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    // THE AUDITOR'S OWN INPUT, BEFORE ANY ARITHMETIC. A pure comparison: it
    // absorbs nothing, so no Fiat-Shamir digest moves, and a proof about the
    // wrong model costs the auditor nothing to refuse.
    if let Some(e) = &expected {
        // THE CHAIN FIRST, because `check` compares the statement's roots to the
        // expectation's and a rotated commitment is SUPPOSED to differ. With
        // links supplied, what the expectation pins is the START of a chain; the
        // walk establishes that the statement's roots are its END, and `check`
        // then runs against the walked-to roots.
        //
        // Rebuilding the expectation with the statement's roots is safe ONLY
        // because `walk_chain` proved each step: every root below is one the
        // registered root reaches through verified same-tensor links, so the
        // substitution is the conclusion of an argument and not an assumption.
        let mut e = e.clone();
        if !link_paths.is_empty() {
            let mut links = Vec::with_capacity(link_paths.len());
            for p in &link_paths {
                match std::fs::read(p).map_err(|e| e.to_string()).and_then(|b| {
                    zkml_reduction::commitment_link::CommitmentLink::from_bytes(&b)
                        .map_err(|e| format!("{e:?}"))
                }) {
                    Ok(l) => links.push(l),
                    Err(why) => {
                        eprintln!("cannot read the link file `{p}`: {why}");
                        return ExitCode::from(2);
                    }
                }
            }
            let pcs = zkml_reduction::hash_pcs::LigeroPcs { queries: stmt.pcs_queries };
            let (reg, got) = zkml_reduction::commitment_link::pinned_roots(&e, &stmt);
            let t0 = std::time::Instant::now();
            if let Err(why) = zkml_reduction::commitment_link::walk_chain(&pcs, &reg, &got, &links) {
                println!("REFUSED (chain: {why})");
                return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
            }
            println!(
                "chain: {} link(s) verified in {:.3} s — the statement's commitments are \
                 reachable from the registered ones by same-tensor rotations",
                links.len(),
                t0.elapsed().as_secs_f64()
            );
            e.adopt_walked_roots(&stmt);
        }
        if let Err(why) = e.check(&stmt) {
            println!("REFUSED (expectation: {why})");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    }

    let sv = svr.sb13.as_ref();
    // The classifier reads the bytes taken here; the file must still hash the same after the verify.
    #[cfg(feature = "wire-classify")]
    let wcls_bytes: Option<Vec<u8>> = if wire_spans_out.is_some() || wcls_summary_out.is_some() {
        match std::fs::read(&path) {
            Ok(b) => {
                zkml_verifier::wire_classify::fs_start();
                Some(b)
            }
            Err(e) => {
                println!("WCLS_DECODE_FAILED read {path}: {e}");
                return ExitCode::from(4);
            }
        }
    } else {
        None
    };
    let t0 = std::time::Instant::now();
    let fetch = |i: usize| streamed.layer(i);
    let ok = verify_sound_inference_streamed_sv(
        &stmt,
        sv,
        &streamed.proof,
        &LayerSource::Streamed {
            n: streamed.len(),
            fetch: &fetch,
            probes: streamed.probes(),
        },
    );
    // Every skeleton site proof must have been consumed by a plug point.
    let ok = ok && (!skel || zkml_reduction::skel::sites_drained());
    // CC-53 G-EW-F: what the transcript absorbed against the registration (3 named refusals).
    let ok = match (ok, ew_reg.as_ref()) {
        (true, Some(reg)) => {
            let model_root = zkml_reduction::fasr_next::v6_guards::proof_model_root(
                expected.as_ref().and_then(|e| e.v4_pins()),
                zkml_reduction::skel::v4drv::last_model_root(),
                reg,
            );
            match zkml_reduction::fasr_next::v6_guards::check_ew_absorbed(svr.stmt_version, reg, &model_root) {
                Ok(()) => true,
                Err(r) => {
                    println!("REFUSED ({})", r.name);
                    false
                }
            }
        }
        (ok, _) => ok,
    };
    let dt = t0.elapsed().as_secs_f64();

    let (nd, ds) = streamed.decode_cost();
    println!("stream: {nd} part decodes, {ds:.3} s reading+decoding");

    if zkml_reduction::runtime::flag("ZKML_PROFILE") {
        zkml_reduction::profile::print_region_report("zkml_verify_file");
        let wall = std::time::Duration::from_secs_f64(dt);
        zkml_reduction::profile::print_report("zkml_verify_file", wall);
        zkml_reduction::profile::print_residue(wall, zkml_reduction::profile::ALL_LEAF_PREFIXES);
    }

    let dev = match (v4 && stmt.hiding.weights(), f6_byte) {
        (true, true) => " DEV (private weights, not of record)",
        (true, false) => " DEV (private weights, WEIGHTS-UNBOUND: no registered model root below 0xF6, not of record)",
        _ => "",
    };
    if ok {
        match &expect_path {
            Some(p) => println!(
                "VERIFIED in {dt:.3} s (BOUND to the expectation in {p}) statement=({}, {:#010x}, {sb_hex}){dev}{BUILD_TAG}",
                svr.stmt_version, svr.field_id
            ),
            // THE DOWNGRADED VERDICT. It is on the verdict line itself, not in a
            // banner above it, because the line is what gets pasted into a
            // report: and mistaking an unbound accept for a bound one is the
            // whole defect this option is fenced off from.
            None => println!(
                "VERIFIED (UNBOUND) in {dt:.3} s — no expectation file was supplied, so this \
                 establishes only that the proof is internally consistent with roots, dims, \
                 a RoPE config, leaf exponents, A PROMPT AND A COMPLETION that THE PROOF FILE \
                 ITSELF CHOSE. It does NOT establish which model ran, which weights were used, \
                 which tokens went in, which token came out, or that this is the run you asked \
                 about. Re-run with --expect <file>.{dev}{BUILD_TAG}"
            ),
        }
    } else {
        if let Some(r) = zkml_reduction::skel::v4drv::refusal() {
            println!("REFUSED ({})", r.line());
        }
        println!(
            "REFUSED (verification failed) in {dt:.3} s statement=({}, {:#010x}, {sb_hex})",
            svr.stmt_version, svr.field_id
        );
    }
    // S4 WC (P0-3): after the verdict, decode the WHOLE file and write the contiguous
    // `[0..len)` spans atomically. Any gap or unclassified read is a named refusal (exit 4, no file).
    // The FS log of this verify feeds the PUBLIC_FS membership check.
    // The rc after the classifier: an expect-reject run keeps its verdict rc (the summary is
    // still written); otherwise a refused gate is rc 4.
    #[cfg(feature = "wire-classify")]
    let final_rc = |gate_ok: bool| -> ExitCode {
        if expect_reject {
            if ok { ExitCode::FAILURE } else { ExitCode::SUCCESS }
        } else if gate_ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(4)
        }
    };
    #[cfg(feature = "wire-classify")]
    if let Some(bytes) = wcls_bytes {
        use zkml_reduction::proof_wire::wire_class_v6 as wc;
        let rules = wc::rules_for_stmt(svr.stmt_version);
        let fs_log = zkml_verifier::wire_classify::fs_finish();
        let same = std::fs::read(&path).is_ok_and(|b| b == bytes);
        let rep = if same {
            wc::classify_file_report_at(svr.stmt_version, &bytes, &fs_log)
        } else {
            Err(format!("{path} changed during the verify"))
        };
        let mut rep = match rep {
            Ok(r) => r,
            Err(why) => {
                // no WCLS_COUNT line: a reader of the count sees COUNT_UNKNOWN, never 0
                println!("WCLS_DECODE_FAILED {why}");
                println!("REFUSED (WIRE-SPANS not written)");
                return final_rc(false);
            }
        };
        // a default row on a scope key outside its pins is refused by name (G9 P1-1)
        let unpinned = rep.add_scope_pins(rules, wc::CATCH_ALL_SCOPE_PINS);
        println!("WCLS_SCOPE unpinned={unpinned} pins={}", wc::CATCH_ALL_SCOPE_PINS.len());
        // R7: at the 0xF6 or 0xF7 record shape (1 x 4096, 16 layers) each /fe key holds its span and byte count
        let fe_pins: Option<&[(&str, usize, usize)]> = if stmt.dims.n_s_vars == 12 && stmt.layers.len() == 16 {
            if zkml_verifier::fasr_next::is_v6_exact(svr.stmt_version) {
                Some(wc::FE_SCOPE_COUNT_PINS)
            } else if zkml_verifier::fasr_next::is_v7zk(svr.stmt_version) {
                Some(wc::FE_SCOPE_COUNT_PINS_V7)
            } else {
                None
            }
        } else {
            None
        };
        let bad_counts = fe_pins.map_or(0, |pins| rep.add_fe_count_pins(rules, pins));
        println!("WCLS_SCOPE_COUNT applied={} bad={bad_counts} keys={}", u8::from(fe_pins.is_some()), fe_pins.map_or(0, |p| p.len()));
        println!("{}", wc::refusal_text(&rep.violations));
        println!(
            "WCLS_FS fs_log={} fs_members_squeeze={} fs_members_note={}",
            fs_log.len(),
            rep.fs.members_squeeze,
            rep.fs.members_note
        );
        if let Some(vp) = std::env::var_os("ZKML_WCLS_VIOLATIONS_OUT") {
            let t: String = rep.violations.iter().map(|x| format!("{:?}\t{}\t{}\t{}\t{}\n", x.kind, x.start, x.end, x.path, x.detail)).collect();
            if let Err(e) = wc::write_atomic(std::path::Path::new(&vp), &t) {
                println!("REFUSED (WCLS violations not written: {e})");
                return final_rc(false);
            }
        }
        for (r, n, b) in &rep.port_legacy {
            println!("WCLS_PORT_LEGACY spans={n} bytes={b} row={r}");
        }
        // per-span differential of the catch-all rows: a shadowed specific row is named
        let shadows = wc::catch_all_shadows(&rep.spans, rules);
        println!("WCLS_SHADOW n={}", shadows.len());
        for (p, st, c, r) in shadows.iter().take(20) {
            println!("WCLS_SHADOW_AT start={st} catch_all={c} row={r} path={p}");
        }
        // O_end item ranges inside end_wire (report only; tamper steps of f6_smoke read them)
        let oend = zkml_reduction::fasr_next::c2p_verify::v4::take_oend_items();
        let oend_kv = oend.as_ref().map(|v| {
            let l: Vec<String> = v.iter().map(|(n, a, b)| format!("{n}={a}..{b}")).collect();
            println!("WCLS_OEND_ITEMS {}", l.join(" "));
            let j: Vec<String> = v.iter().map(|(n, a, b)| format!("\"{n}\": [{a}, {b}]")).collect();
            format!("\"oend_items\": {{{}}}", j.join(", "))
        });
        // the item map goes in as the last key of a JSON object
        let with_oend = |j: String| match (&oend_kv, j.rfind('}')) {
            (Some(kv), Some(i)) => format!("{}, {kv}{}", j[..i].trim_end(), &j[i..]),
            _ => j,
        };
        // bytes per row; the catch-all rows are the default-open part of the container (P1-1)
        let mut by_row: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
        for sp in &rep.spans {
            let row = wc::match_rule(rules, &sp.path, sp.end - sp.start).map_or("<none>", |r| r.pat);
            let e = by_row.entry(row).or_default();
            e.0 += 1;
            e.1 += sp.end - sp.start;
        }
        let catch: usize = by_row.iter().filter(|(r, _)| wc::CATCH_ALL.contains(r)).map(|(_, v)| v.1).sum();
        for (r, (n, b)) in &by_row {
            println!("WCLS_ROW spans={n} bytes={b} catch_all={} row={r}", wc::CATCH_ALL.contains(r));
        }
        println!("WCLS_CATCH_ALL bytes={catch}");
        if let Some(sp) = wcls_summary_out.as_ref() {
            let exe = std::env::current_exe()
                .and_then(std::fs::read)
                .map(|b| wc::sha256_hex(&b))
                .unwrap_or_else(|e| format!("unknown: {e}"));
            let j = with_oend(rep.summary_json(&bytes, ok, &exe));
            match wc::write_atomic(std::path::Path::new(sp), &j) {
                Ok(()) => println!("WCLS-SUMMARY written {}", std::path::Path::new(sp).display()),
                Err(e) => {
                    println!("REFUSED (WCLS-SUMMARY not written: {e})");
                    return final_rc(false);
                }
            }
        }
        if !rep.gate(ok) {
            println!("REFUSED (WIRE-SPANS not written: verified={ok}, violations={})", rep.violations.len());
            return final_rc(false);
        }
        if let Some(out) = wire_spans_out.as_ref() {
            match wc::to_json(&bytes, &rep.spans, rules, Some(fs_log.as_slice())).map(with_oend) {
                Ok(j) => match wc::write_atomic(std::path::Path::new(out), &j) {
                    Ok(()) => println!("WIRE-SPANS written {} spans={}", std::path::Path::new(out).display(), rep.spans.len()),
                    Err(e) => {
                        println!("REFUSED (WIRE-SPANS not written: {e})");
                        return final_rc(false);
                    }
                },
                Err(v) => {
                    println!("REFUSED (WIRE-SPANS not written):\n{}", wc::refusal_text(&v));
                    return final_rc(false);
                }
            }
        }
    }
    if expect_reject {
        if ok { ExitCode::FAILURE } else { ExitCode::SUCCESS }
    } else if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
