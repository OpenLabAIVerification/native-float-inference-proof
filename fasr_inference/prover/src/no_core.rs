/// CUDA driver knobs that write memory to a file outside RLIMIT_CORE.
pub const CUDA_COREDUMP_VARS: [&str; 4] = [
    "CUDA_ENABLE_COREDUMP_ON_EXCEPTION",
    "CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION",
    "CUDA_ENABLE_USER_TRIGGERED_COREDUMP",
    "CUDA_COREDUMP_FILE",
];
/// Name of the read-back line and of its refusal.
pub const NAME_NO_CORE_DUMPS: &str = "NO_CORE_DUMPS";
/// Name of the refusal when a CUDA core dump knob is set.
pub const NAME_CUDA_COREDUMP_ENV: &str = "CUDA_COREDUMP_ENV";
/// Test-support mutant: skip the 2 set calls, so only the read-back can refuse.
pub const MUT_SKIP_VAR: &str = "ZKML_MUT_NO_CORE_SKIP";

pub fn is_cuda_coredump_key(k: &str) -> bool {
    CUDA_COREDUMP_VARS.contains(&k)
        || k.starts_with("CUDA_COREDUMP_")
        || (k.starts_with("CUDA_ENABLE_") && k.contains("COREDUMP"))
}

/// The refusal line when a CUDA core dump knob is set to anything but "0".
pub fn cuda_coredump_refusal(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    CUDA_COREDUMP_VARS.iter().find_map(|v| match get(v) {
        Some(x) if x.trim() != "0" => Some(format!(
            "REFUSED ({NAME_CUDA_COREDUMP_ENV}: {v} is set; the CUDA driver would write a core file of process memory)"
        )),
        _ => None,
    })
}

pub fn cuda_coredump_refusal_os<I>(vars: I) -> Option<String>
where
    I: IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
{
    for (k, v) in vars {
        let Some(ks) = k.to_str() else { continue };
        if !is_cuda_coredump_key(ks) {
            continue;
        }
        let safe_off = v.to_str().is_some_and(|s| {
            let t = s.trim();
            if ks == "CUDA_COREDUMP_FILE" { t.is_empty() } else { t == "0" }
        });
        if !safe_off {
            return Some(format!(
                "REFUSED ({NAME_CUDA_COREDUMP_ENV}: {ks} is set; the CUDA driver would write a core file of process memory)"
            ));
        }
    }
    None
}

/// Scan the live process environment for any CUDA core dump knob (fail closed on non-UTF-8).
pub fn cuda_coredump_refusal_env() -> Option<String> {
    cuda_coredump_refusal_os(std::env::vars_os())
}

/// The read-back verdict: core limit 0/0 and dumpable 0 give the line, else the refusal.
pub fn readback_verdict(rlim_cur: u64, rlim_max: u64, dumpable: i32) -> Result<String, String> {
    let line = format!("{NAME_NO_CORE_DUMPS} rlimit_core={rlim_cur}/{rlim_max} dumpable={dumpable}");
    if rlim_cur == 0 && rlim_max == 0 && dumpable == 0 {
        Ok(line)
    } else {
        Err(format!("REFUSED ({line}: the read-back is not rlimit 0/0 and dumpable 0)"))
    }
}

/// Set both guards (unless `skip`, the mutant), read both back, judge the bytes.
#[cfg(target_os = "linux")]
pub fn apply_and_read_back(skip: bool) -> Result<String, String> {
    #[repr(C)]
    struct Rlimit {
        cur: u64,
        max: u64,
    }
    // SAFETY: glibc signatures on x86_64 Linux (rlim_t is u64; prctl is variadic).
    unsafe extern "C" {
        fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
        fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
        fn prctl(option: i32, ...) -> i32;
    }
    const RLIMIT_CORE: i32 = 4;
    const PR_GET_DUMPABLE: i32 = 3;
    const PR_SET_DUMPABLE: i32 = 4;
    if !skip {
        // SAFETY: plain libc calls with a valid pointer to a local struct.
        let ok = unsafe {
            setrlimit(RLIMIT_CORE, &Rlimit { cur: 0, max: 0 }) == 0
                && prctl(PR_SET_DUMPABLE, 0 as std::ffi::c_ulong) == 0
        };
        if !ok {
            return Err(format!("REFUSED ({NAME_NO_CORE_DUMPS}: setrlimit or prctl failed)"));
        }
    }
    let mut r = Rlimit { cur: u64::MAX, max: u64::MAX };
    // SAFETY: as above; PR_GET_DUMPABLE takes no further argument.
    let (g, d) = unsafe { (getrlimit(RLIMIT_CORE, &mut r), prctl(PR_GET_DUMPABLE)) };
    if g != 0 || d < 0 {
        return Err(format!("REFUSED ({NAME_NO_CORE_DUMPS}: the read-back call failed)"));
    }
    readback_verdict(r.cur, r.max, d)
}

#[cfg(not(target_os = "linux"))]
pub fn apply_and_read_back(_skip: bool) -> Result<String, String> {
    Err(format!("REFUSED ({NAME_NO_CORE_DUMPS}: core file guards require Linux)"))
}

/// Enforce CUDA core dump env refusal + RLIMIT_CORE/PR_SET_DUMPABLE read-back for binaries that
/// load private weights or keys (`zkml_prove_to_file`, `zkml_register`, `zkml_expect_from_model`,
/// `zkml_train_run_prove`).
/// `to_stdout = true` keeps `zkml_prove_to_file` NC1-NC3 output on stdout; `false` logs to stderr
/// so structured stdout parsers on `zkml_register` / `zkml_expect_from_model` /
/// `zkml_train_run_prove` are untouched.
pub fn enforce_for_tool(to_stdout: bool) {
    let emit = |msg: &str| {
        if to_stdout {
            println!("{msg}");
        } else {
            eprintln!("{msg}");
        }
    };
    if let Some(msg) = cuda_coredump_refusal_env() {
        emit(&msg);
        std::process::exit(2);
    }
    let skip = cfg!(feature = "skel") && std::env::var_os(MUT_SKIP_VAR).is_some();
    match apply_and_read_back(skip) {
        Ok(line) => emit(&line),
        Err(msg) => {
            emit(&msg);
            std::process::exit(2);
        }
    }
}
