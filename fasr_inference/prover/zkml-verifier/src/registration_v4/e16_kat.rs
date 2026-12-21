use std::path::Path;

use super::v6zk::{
    NAME_BUDGET_EXHAUSTED, NAME_LEDGER_NOT_ABSOLUTE, NAME_PAD_BUDGET, NAME_RV_RANGE, U_REG,
    q_tot_max,
};

/// E-16 (8) 1: policy `0x07` at version 4 with no registration.
pub const NAME_PRIVATE_NEEDS_ROOT: &str = "private-weights statement without a registered model root";
/// E-16 (8) 2: the proof's MR14 differs from the auditor's, byte for byte.
pub const NAME_MODEL_ROOT_DIFFERS: &str = "model root differs from the registration";
/// E-16 (8) 5 (skeptic Y2): `64 x 2^lp > 2^log_n - model cells`.
pub const NAME_PAD_BLOCK_FIT: &str = "registered pad block does not fit the model oracle";
/// E-16 (8) 6: policy `0x00` with a registration.
pub const NAME_REG_IN_OPEN: &str = "registration in an open-profile statement";
/// E-16 (8) prover only: the model key does not give the registered root.
pub const NAME_KEY_NOT_REPRODUCE: &str = "model key does not reproduce the registered root";
/// E-16 (8) prover only (skeptic Y3): no ledger directory configured.
pub const NAME_LEDGER_NOT_CONFIGURED: &str = "registered model ledger not configured";
/// E-16 (8) prover only (skeptic Y3): a trace knob that writes O_end values is set.
pub const NAME_OEND_TRACE: &str = "O_end trace output under a registered model root";

/// Policy byte of the open profile.
pub const POLICY_OPEN: u8 = 0x00;
/// Policy byte of the private-weights (closed-weights, hiding) profile.
pub const POLICY_PRIVATE: u8 = 0x07;
/// `64` pad rows of the registered pad block (E-16 (8) 5).
pub const PAD_BLOCK_ROWS: u64 = 64;

/// The 11 KAT ids of E-16 (8) with the exact refusal string of each.
pub const E16_8_KATS: [(&str, &str); 11] = [
    ("E16-8-01", NAME_PRIVATE_NEEDS_ROOT),
    ("E16-8-02", NAME_MODEL_ROOT_DIFFERS),
    ("E16-8-03", NAME_RV_RANGE),
    ("E16-8-04", NAME_PAD_BUDGET),
    ("E16-8-05", NAME_PAD_BLOCK_FIT),
    ("E16-8-06", NAME_REG_IN_OPEN),
    ("E16-8-07", NAME_BUDGET_EXHAUSTED),
    ("E16-8-08", NAME_KEY_NOT_REPRODUCE),
    ("E16-8-09", NAME_LEDGER_NOT_CONFIGURED),
    ("E16-8-10", NAME_LEDGER_NOT_ABSOLUTE),
    ("E16-8-11", NAME_OEND_TRACE),
];

pub const OEND_TRACE_KNOBS: [&str; 8] = [
    "ZKML_EXP_TRACE",
    "ZKML_FS_TRACE",
    "ZKML_FRAC_TRACE",
    "ZKML_FAITHFUL_TRACE",
    "ZKML_RSQRT_TRACE",
    "ZKML_1TO1_TRACE",
    "ZKML_A14_TRACE",
    "ZKML_PROFILE",
];

/// What a proof or an auditor holds about a registration (E-16 (8) 2, 3, 4, 5).
#[derive(Clone, Debug)]
pub struct Reg8<'a> {
    /// The `MR14` bytes of the proof (root, tree_domain with rv, log_n, log_m, mode).
    pub mr14_proof: &'a [u8],
    /// The `MR14` bytes the auditor holds from the accepted registration.
    pub mr14_auditor: &'a [u8],
    /// Registration value `rv`.
    pub rv: u32,
    /// Pad exponent `lp`.
    pub lp: u32,
    /// Opening budget `N_max`.
    pub n_max: u32,
    /// `log_n` of the model oracle.
    pub log_n: u32,
    /// Model cells at the registered layout.
    pub model_cells: u64,
}

/// The verifier door input (site Statement, before the first event).
#[derive(Clone, Debug)]
pub struct Door8<'a> {
    pub policy: u8,
    pub registration: Option<Reg8<'a>>,
}

/// `rv` in `[2, 255]`, else [`NAME_RV_RANGE`].
pub fn check_rv(rv: u32) -> Result<(), &'static str> {
    if (2..=255).contains(&rv) {
        Ok(())
    } else {
        Err(NAME_RV_RANGE)
    }
}

/// `lp` in `[9, 23]` and `1 <= N_max <= q_tot_max(lp) - u_reg`, else [`NAME_PAD_BUDGET`].
pub fn check_pad_budget(lp: u32, n_max: u32) -> Result<(), &'static str> {
    if !(9..=23).contains(&lp) {
        return Err(NAME_PAD_BUDGET);
    }
    let cap = q_tot_max(lp).saturating_sub(U_REG);
    if n_max == 0 || u64::from(n_max) > cap {
        return Err(NAME_PAD_BUDGET);
    }
    Ok(())
}

/// `64 x 2^lp <= 2^log_n - model_cells`, else [`NAME_PAD_BLOCK_FIT`]. Never panics.
pub fn check_pad_block_fit(lp: u32, log_n: u32, model_cells: u64) -> Result<(), &'static str> {
    if log_n >= 64 || lp >= 58 {
        return Err(NAME_PAD_BLOCK_FIT);
    }
    let room = (1u64 << log_n).checked_sub(model_cells).ok_or(NAME_PAD_BLOCK_FIT)?;
    if PAD_BLOCK_ROWS << lp > room {
        return Err(NAME_PAD_BLOCK_FIT);
    }
    Ok(())
}

/// The verifier door of E-16 (8), in the order of ids 01, 06, 02, 03, 04, 05. Policy and
/// registration presence come first (a statement without the right profile has no root to
/// compare); the value ranges come after the byte compare.
pub fn verifier_screen(d: &Door8<'_>) -> Result<(), &'static str> {
    match (d.policy, &d.registration) {
        (POLICY_PRIVATE, None) => return Err(NAME_PRIVATE_NEEDS_ROOT),
        (POLICY_OPEN, Some(_)) => return Err(NAME_REG_IN_OPEN),
        _ => {}
    }
    let Some(r) = &d.registration else { return Ok(()) };
    if r.mr14_proof != r.mr14_auditor {
        return Err(NAME_MODEL_ROOT_DIFFERS);
    }
    check_rv(r.rv)?;
    check_pad_budget(r.lp, r.n_max)?;
    check_pad_block_fit(r.lp, r.log_n, r.model_cells)
}

/// The prover door input (exit 2, no file).
#[derive(Clone, Debug)]
pub struct ProverDoor<'a> {
    /// The root the model key gives (`R_R` recomputed from `k_R`).
    pub key_root: [u8; 32],
    /// The registered root.
    pub registered_root: [u8; 32],
    /// The ledger directory the caller configured, if any.
    pub ledger_dir: Option<&'a Path>,
    /// Ledger units already used under the root.
    pub units_used: u64,
    /// The registered `N_max`.
    pub n_max: u32,
    /// Trace knobs read from the environment: `(name, value)` of each knob that is set.
    pub env_knobs: &'a [(&'a str, &'a str)],
}

/// The names in `env` of [`OEND_TRACE_KNOBS`] that are on (any value but empty or `0`).
pub fn oend_trace_knobs_on<'a>(env: &'a [(&'a str, &'a str)]) -> Vec<&'a str> {
    env.iter()
        .filter(|(k, v)| OEND_TRACE_KNOBS.contains(k) && !v.is_empty() && *v != "0")
        .map(|(k, _)| *k)
        .collect()
}

/// The prover door of E-16 (8), in the order of ids 11, 09, 10, 08, 07: the trace knob and the
/// ledger configuration come before the first event, then the key, then the budget.
pub fn prover_screen(p: &ProverDoor<'_>) -> Result<(), &'static str> {
    prover_env_screen(p.ledger_dir, p.env_knobs)?;
    if p.key_root != p.registered_root {
        return Err(NAME_KEY_NOT_REPRODUCE);
    }
    if p.units_used >= u64::from(p.n_max) + U_REG {
        return Err(NAME_BUDGET_EXHAUSTED);
    }
    Ok(())
}

/// The part of the prover door that reads the process environment only (ids 11, 09, 10), in
/// that order. It needs no model, no key and no ledger content, so a prover runs it before
/// the model load (zero GPU time, zero ledger charge).
fn prover_env_screen(ledger_dir: Option<&Path>, env_knobs: &[(&str, &str)]) -> Result<(), &'static str> {
    if !oend_trace_knobs_on(env_knobs).is_empty() {
        return Err(NAME_OEND_TRACE);
    }
    let dir = ledger_dir.ok_or(NAME_LEDGER_NOT_CONFIGURED)?;
    if dir.as_os_str().is_empty() {
        return Err(NAME_LEDGER_NOT_CONFIGURED);
    }
    if !dir.is_absolute() {
        return Err(NAME_LEDGER_NOT_ABSOLUTE);
    }
    Ok(())
}

/// Environment variable of the registered `MR14` file (a registered prover is on when it is set).
pub const ENV_REGISTERED_MR14: &str = "ZKML_REGISTERED_MR14";
/// Environment variable of the registered ledger directory.
pub const ENV_REG_LEDGER_DIR: &str = "ZKML_REG_LEDGER_DIR";

/// The prover environment door at statement byte `stmt` over an explicit environment `env`.
/// `Ok(())` at every byte but exact `0xF6` (`0x04`, `0xF4`, `0xF5` unchanged) and at `0xF6`
/// without a registered `MR14` (another door refuses that case by its own name). At `0xF6` with
/// a registered `MR14` it runs ids 11, 09, 10 of [`prover_screen`] (its first 3 checks).
pub fn env_door_at(stmt: u8, env: &[(String, String)]) -> Result<(), &'static str> {
    if !crate::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    if get(ENV_REGISTERED_MR14).is_none() {
        return Ok(());
    }
    let knobs: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    prover_env_screen(get(ENV_REG_LEDGER_DIR).map(Path::new), &knobs)
}
