use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

pub const NAME_OOP_OUTSIDE_RUN_ROW: &str = "SELFCHECK_OOP_OUTSIDE_RUN_ROW";

/// Refusal prefix when a caller attempts to release a proof without a verified verdict
/// (`FP-X-L09`).
pub const NAME_RELEASE_UNVERIFIED: &str = "SELFCHECK_RELEASE_UNVERIFIED";

/// What the prover does with its in-process self-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfCheckMode {
    /// Run the check; `verified` is its verdict (the default).
    On,
    /// Skip it; an out-of-process verify of the same tree must follow.
    SkippedOop,
}

/// Parse the knob value. Unset or `1` is `On`; `oop` is `SkippedOop`.
/// Every other value is a refusal: a bare `0` would skip the check with no
/// promise of a later verify.
pub fn parse(v: Option<&str>) -> Result<SelfCheckMode, String> {
    match v.map(str::trim) {
        None | Some("") | Some("1") => Ok(SelfCheckMode::On),
        Some("oop") => Ok(SelfCheckMode::SkippedOop),
        Some(o) => Err(format!(
            "ZKML_SELFCHECK={o:?} refused: use unset or 1 (check on) or oop (skip the \
             in-process check; an out-of-process verify of this tree must follow)"
        )),
    }
}

fn verify_run_row_dir(
    runs_dir: Option<&Path>,
    proof_out: Option<&Path>,
) -> Result<(PathBuf, String), String> {
    let deny = |why: &str| Err(format!("{NAME_OOP_OUTSIDE_RUN_ROW}: {why}"));
    let Some(runs) = runs_dir.filter(|p| !p.as_os_str().is_empty()) else {
        return deny("RUNS is unset; ZKML_SELFCHECK=oop is allowed only inside run_row.sh");
    };
    let Some(out) = proof_out.filter(|p| !p.as_os_str().is_empty()) else {
        return deny("output path is unset; expected $RUNS/<run_id>/proof.zkp from run_row.sh");
    };
    if out.file_name() != Some(OsStr::new("proof.zkp")) {
        return deny("output file name must be proof.zkp inside a run_row.sh run folder");
    }
    if fs::symlink_metadata(out).is_ok_and(|m| m.file_type().is_symlink()) {
        return deny("output proof.zkp path must not be a symlink");
    }
    let Some(run_dir) = out.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return deny("output path lacks a run_row.sh parent directory");
    };
    let Ok(dir_meta) = fs::symlink_metadata(run_dir) else {
        return deny("run_row.sh run directory does not exist");
    };
    if !dir_meta.file_type().is_dir() {
        return deny("run_row.sh run directory must be a regular directory (not a symlink)");
    }
    let Ok(canon_runs) = fs::canonicalize(runs) else {
        return deny("RUNS directory does not exist or cannot be canonicalized");
    };
    let Ok(canon_dir) = fs::canonicalize(run_dir) else {
        return deny("run_row.sh run directory cannot be canonicalized");
    };
    if canon_dir.parent() != Some(canon_runs.as_path()) {
        return deny("proof output directory is not a direct child of RUNS");
    }
    let run_yaml = run_dir.join("run.yaml");
    let Ok(yaml_meta) = fs::symlink_metadata(&run_yaml) else {
        return deny("run.yaml is missing; run_row.sh writes run.yaml before invoking the prover");
    };
    if !yaml_meta.file_type().is_file() {
        return deny("run.yaml must be a regular file (not a symlink or directory)");
    }
    let Ok(text) = fs::read_to_string(&run_yaml) else {
        return deny("run.yaml could not be read");
    };
    let has_row = text
        .lines()
        .any(|l| l.strip_prefix("row:").is_some_and(|v| !v.trim().is_empty()));
    let has_verifier_sha = text.lines().any(|l| l.starts_with("verifier_sha:"));
    let has_binary_sha = text.lines().any(|l| l.starts_with("binary_sha:"));
    if !has_row || !has_verifier_sha || !has_binary_sha {
        return deny("run.yaml lacks run_row.sh metadata keys (row, verifier_sha, binary_sha)");
    }
    Ok((run_yaml, text))
}

pub fn verify_run_row_oop_context(
    runs_dir: Option<&Path>,
    proof_out: Option<&Path>,
) -> Result<(), String> {
    let (run_yaml, text) = verify_run_row_dir(runs_dir, proof_out)?;
    if run_yaml_verified(&run_yaml) || text.lines().any(|l| l.starts_with("status:")) {
        return Err(format!(
            "{NAME_OOP_OUTSIDE_RUN_ROW}: stale run.yaml already carries a status line"
        ));
    }
    Ok(())
}

/// Pure testable twin of [`mode`]: parses `ZKML_SELFCHECK` and, when `oop`, enforces
/// [`verify_run_row_oop_context`] before any proof work begins.
pub fn mode_with(
    selfcheck_env: Option<&str>,
    runs_dir: Option<&Path>,
    proof_out: Option<&Path>,
) -> Result<SelfCheckMode, String> {
    let m = parse(selfcheck_env)?;
    if m == SelfCheckMode::SkippedOop {
        verify_run_row_oop_context(runs_dir, proof_out)?;
    }
    Ok(m)
}

pub fn mode() -> SelfCheckMode {
    let sc = std::env::var("ZKML_SELFCHECK").ok();
    let runs = std::env::var_os("RUNS").map(PathBuf::from);
    let out = std::env::args_os().nth(1).map(PathBuf::from);
    mode_with(sc.as_deref(), runs.as_deref(), out.as_deref()).unwrap_or_else(|e| panic!("{e}"))
}

pub fn run_yaml_verified(run_yaml: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(run_yaml) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    let Ok(text) = fs::read_to_string(run_yaml) else {
        return false;
    };
    text.lines().any(|l| l.trim() == "status: verified_and_tamper_refused")
}
