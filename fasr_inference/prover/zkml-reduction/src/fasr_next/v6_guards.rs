use ark_ff::Zero;
use zkml_verifier::Root;
use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::len_fields_v6 as base;
use zkml_verifier::registration_v4::ew::{self, EwCaps, EwSection, statement_caps};
use zkml_verifier::registration_v4::v6zk::Refusal;

use crate::fp8::Fp8;
use crate::resident::mlp::sound::{HCommittedProof, b1_stub_ok};
use crate::resident::reduce::CastReduceProof;

/// CC-38: `rowscale_fracs` is not empty. Same name as Phase 1 (`len_fields_v6`).
pub const NAME_ROWSCALE_FRACS: &str = base::NAME_ROWSCALE_FRACS;
/// CC-48: `normed_exhibit` is present. Same name as Phase 1.
pub const NAME_NORMED_EXHIBIT: &str = base::NAME_NORMED_EXHIBIT;
/// CC-38 downstream: the F-1 row-scale constants are not wired, so `RowScaleRef` has no `2L+1` fracs.
pub const NAME_ROWSCALE_NOT_WIRED: &str = "row-scale exponents of statement 0xF6 not wired (F-1 constants owed)";
/// CC-48: the committed NORMED cast carries a non-empty clear exception list.
pub const NAME_NORMED_EXCEPTIONS: &str = "normed exception list not empty at statement 0xF6";
/// CC-37: a site of the committed-h arm is not the empty stub.
pub const NAME_MGLUE_COMMITTED_H: &str = "committed mlp.h arm on the wire at statement 0xF6";
/// `G-EW-F`: the forward statement digest differs from the digest of the registered envelope.
pub const NAME_EW_BIND: &str = "E(W) envelope digest differs from the registration at statement 0xF6";
/// `G-EW-F`: a cap of the forward statement differs from the registered cap.
pub const NAME_EW_BIND_CAPS: &str = "forward statement E(W) caps differ from the registration at statement 0xF6";
/// `G-EW-F`: the registration root differs from the model root of the proof (MR14).
pub const NAME_EW_BIND_ROOT: &str = "E(W) registration root differs from the model root at statement 0xF6";
/// Re-used from `registration_v4::ew`: a registered cap that differs from the statement constant.
pub const NAME_EW_CAP: &str = ew::NAME_EW_CAP;

pub const TAG_EW_DIGEST_V6: crate::fasr_next::fs::Tag = crate::fasr_next::fs::Tag::new(b"v6/ew_digest");
/// Length in bytes of the digest absorbed under [`TAG_EW_DIGEST_V6`].
pub const EW_DIGEST_V6_LEN: usize = 32;

/// True only at exact `0xF6` (`is_v6zk`): the byte at which the first absorb carries
/// [`TAG_EW_DIGEST_V6`]. The one key for the prover and the verifier.
pub fn ew_digest_absorb_live(stmt: u8) -> bool {
    is_v6zk(stmt)
}

/// Site of a client verifier refusal.
pub const SITE_VERIFIER: &str = "V6Guard";
/// Site of a prover refusal before the field is written.
pub const SITE_PROVER: &str = "V6ProverScreen";

type Key<'a> = &'a dyn Fn(u8) -> bool;

fn refuse(site: &'static str, name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site, detail: detail.into() }
}

// ---------------------------------------------------------------------------
// CC-38: rowscale_fracs empty
// ---------------------------------------------------------------------------

fn rowscale_core(applies: Key, stmt: u8, fracs: &[u32], site: &'static str) -> Result<(), Refusal> {
    if applies(stmt) && !fracs.is_empty() {
        return Err(refuse(site, NAME_ROWSCALE_FRACS, format!("{} declared frac(s)", fracs.len())));
    }
    Ok(())
}

/// CC-38 verifier: `rowscale_fracs` MUST be empty at `0xF6`.
pub fn check_rowscale_fracs_empty(stmt: u8, fracs: &[u32]) -> Result<(), Refusal> {
    rowscale_core(&is_v6zk, stmt, fracs, SITE_VERIFIER)
}

/// CC-38 prover screen: the prover writes no row-scale frac at `0xF6`.
pub fn screen_rowscale_fracs_empty(stmt: u8, fracs: &[u32]) -> Result<(), Refusal> {
    rowscale_core(&is_v6zk, stmt, fracs, SITE_PROVER)
}

// ---------------------------------------------------------------------------
// CC-48: normed_exhibit absent
// ---------------------------------------------------------------------------

fn exhibit_core(
    applies: Key,
    stmt: u8,
    exhibit: Option<(u32, bool, u64)>,
    site: &'static str,
) -> Result<(), Refusal> {
    if applies(stmt) && exhibit.is_some() {
        return Err(refuse(site, NAME_NORMED_EXHIBIT, "pre.L0.mlp.mlp.normed_exhibit is present"));
    }
    Ok(())
}

/// CC-48 verifier: `MlpHalfProof::normed_exhibit` MUST be `None` at `0xF6`.
pub fn check_normed_exhibit_absent(stmt: u8, exhibit: Option<(u32, bool, u64)>) -> Result<(), Refusal> {
    exhibit_core(&is_v6zk, stmt, exhibit, SITE_VERIFIER)
}

/// CC-48 prover screen: the prover writes no exhibit at `0xF6`.
pub fn screen_normed_exhibit_absent(stmt: u8, exhibit: Option<(u32, bool, u64)>) -> Result<(), Refusal> {
    exhibit_core(&is_v6zk, stmt, exhibit, SITE_PROVER)
}

fn exceptions_core(applies: Key, stmt: u8, exceptions_empty: Option<bool>, site: &'static str) -> Result<(), Refusal> {
    if applies(stmt) && exceptions_empty == Some(false) {
        return Err(refuse(site, NAME_NORMED_EXCEPTIONS, "the committed NORMED cast lists clear exception positions"));
    }
    Ok(())
}

/// CC-48 verifier: the committed NORMED cast carries an EMPTY exception list at `0xF6`.
/// `exceptions_empty` is `None` when the cast has no committed form. The legacy committed arm
/// held this line (the empty list pins the max from above); the absent exhibit at `0xF6` dropped
/// the arm that read it, so this guard replaces it. The positions of saturated NORMED elements are
/// a function of the secret activations, so a listed position is a clear-value channel.
pub fn check_normed_exceptions_empty(stmt: u8, exceptions_empty: Option<bool>) -> Result<(), Refusal> {
    exceptions_core(&is_v6zk, stmt, exceptions_empty, SITE_VERIFIER)
}

fn rowscale_ref_core(applies: Key, stmt: u8, fracs_len: usize, n_slots: usize, site: &'static str) -> Result<(), Refusal> {
    if applies(stmt) && fracs_len != n_slots {
        return Err(refuse(
            site,
            NAME_ROWSCALE_NOT_WIRED,
            format!("{fracs_len} declared frac(s), RowScaleRef indexes {n_slots} slots"),
        ));
    }
    Ok(())
}

/// CC-38 downstream: at `0xF6` the committed row-scale arm accepts an EMPTY `rowscale_fracs`, but
/// `RowScaleRef::push` indexes `fracs[slot]` with the arity pinned to `n_slots = 2L+1`. Until the
/// F-1 constant vector (T32) feeds `RowScaleRef`, the verifier refuses by name BEFORE the
/// reference is built, so a `0xF6` proof cannot reach the index panic.
pub fn check_rowscale_ref_wired(stmt: u8, fracs_len: usize, n_slots: usize) -> Result<(), Refusal> {
    rowscale_ref_core(&is_v6zk, stmt, fracs_len, n_slots, SITE_VERIFIER)
}

// ---------------------------------------------------------------------------
// CC-37: MGLUE committed-h arm
// ---------------------------------------------------------------------------

/// The first site of the committed-h arm that is not the empty stub, by field. `None` when all 5
/// sites are the stub. Written field by field and independent of [`b1_stub_ok`], which the tests
/// compare it with.
pub fn first_live_site(hc: &HCommittedProof, cast: &CastReduceProof<Fp8>) -> Option<&'static str> {
    if !hc.fracs.is_empty() {
        return Some("hcommitted.fracs");
    }
    if !hc.exhibit.is_empty() {
        return Some("hcommitted.exhibit");
    }
    if hc.odd != (0, 0, false, 0) {
        return Some("hcommitted.odd");
    }
    if !hc.exhibit_join.sumcheck.round_polys.is_empty() || !hc.exhibit_join.f_final.is_zero() {
        return Some("hcommitted.exhibit_join");
    }
    if hc.exhibit_join.masked.is_some() {
        return Some("hcommitted.exhibit_join.masked");
    }
    if !hc.down.sumcheck.round_polys.is_empty() || !hc.down.u_final.is_zero() || !hc.down.x_final.is_zero() {
        return Some("hcommitted.down");
    }
    if hc.down.masked.is_some() {
        return Some("hcommitted.down.masked");
    }
    if !hc.up.sumcheck.round_polys.is_empty() || !hc.up.u_final.is_zero() || !hc.up.x_final.is_zero() {
        return Some("hcommitted.up");
    }
    if hc.up.masked.is_some() {
        return Some("hcommitted.up.masked");
    }
    if !cast.is_skipped() {
        return Some("h_cast (the arm and the blocked reveal are both populated)");
    }
    None
}

fn committed_h_core(
    applies: Key,
    stmt: u8,
    hc: &HCommittedProof,
    cast: &CastReduceProof<Fp8>,
    site: &'static str,
) -> Result<(), Refusal> {
    if !applies(stmt) {
        return Ok(());
    }
    if let Some(field) = first_live_site(hc, cast) {
        return Err(refuse(site, NAME_MGLUE_COMMITTED_H, format!("site {field}")));
    }

    if !b1_stub_ok(hc, cast) {
        return Err(refuse(site, NAME_MGLUE_COMMITTED_H, "b1_stub_ok refuses a shape this walk accepted"));
    }
    Ok(())
}

/// CC-37 verifier: the committed-h arm is the empty stub at all 5 sites at `0xF6`. A proof of
/// another byte replayed here, with its fracs or exhibits, is refused by name.
pub fn check_committed_h_arm(stmt: u8, hc: &HCommittedProof, cast: &CastReduceProof<Fp8>) -> Result<(), Refusal> {
    committed_h_core(&is_v6zk, stmt, hc, cast, SITE_VERIFIER)
}

/// CC-37 prover screen: the prover does not build the committed-h arm at `0xF6`/`0xF7`.
/// Live prover enforcement is `src/resident/mlp/sound.rs::prove_committed_h` (`silu_swap_on() =>
/// prove_b1_h` plus `assert!(!is_part_f)`), while this helper provides the unit-testable
/// prover-site twin of [`check_committed_h_arm`].
pub fn screen_committed_h_arm(stmt: u8, hc: &HCommittedProof, cast: &CastReduceProof<Fp8>) -> Result<(), Refusal> {
    committed_h_core(&is_v6zk, stmt, hc, cast, SITE_PROVER)
}

// ---------------------------------------------------------------------------
// G-EW-F / T-EW-F: the registered E(W) envelope bound into the forward statement
// ---------------------------------------------------------------------------

/// The envelope that a registration holds: its 4 caps and its root `R_R`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EwEnvelope {
    pub caps: EwCaps,
    pub r_r: Root,
}

impl EwEnvelope {
    /// The envelope of an accepted registration section over `r_r`.
    pub fn of_section(sec: &EwSection, r_r: Root) -> Self {
        EwEnvelope { caps: sec.caps, r_r }
    }
}

/// What the forward statement carries about E(W): the digest and the caps its screens read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardEw {
    pub digest: [u8; 32],
    pub caps: EwCaps,
}

const CTX_EW_BIND: &str = "fasr-zkml 2026-11-30 v6zk E(W) envelope digest";

/// The digest of an envelope: `BLAKE3.derive_key(ctx)` over the 4 caps (LE `u64`) and `R_R`.
pub fn ew_envelope_digest(e: &EwEnvelope) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key(CTX_EW_BIND);
    for c in [e.caps.a_cap, e.caps.a_o_cap, e.caps.c_gate, e.caps.c_up] {
        h.update(&c.to_le_bytes());
    }
    h.update(&e.r_r);
    *h.finalize().as_bytes()
}

impl ForwardEw {
    /// What the prover writes into the forward statement from the registration it holds.
    pub fn from_registration(e: &EwEnvelope) -> Self {
        ForwardEw { digest: ew_envelope_digest(e), caps: e.caps }
    }
}

// ---- CC-53: the digest as the first absorb of the exact-0xF6 transcript ----

static EW_INSTALLED: std::sync::Mutex<Option<[u8; 32]>> = std::sync::Mutex::new(None);
static EW_ABSORBED: std::sync::Mutex<Option<[u8; 32]>> = std::sync::Mutex::new(None);

fn slot(m: &std::sync::Mutex<Option<[u8; 32]>>) -> std::sync::MutexGuard<'_, Option<[u8; 32]>> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The registered envelope of a model root at `0xF6`: the statement caps and `R_R`.
pub fn registered_envelope(r_r: &Root) -> Option<EwEnvelope> {
    statement_caps(zkml_verifier::fasr_next::STMT_DEV_V6ZK).map(|caps| EwEnvelope { caps, r_r: *r_r })
}

/// Install the digest of the registration of this process (prover: `.mr14` of the env; verifier:
/// `--registered-mr14`). `None` clears it and the record of the last absorb.
pub fn install_ew_digest(d: Option<[u8; 32]>) {
    *slot(&EW_INSTALLED) = d;
    *slot(&EW_ABSORBED) = None;
}

/// [`install_ew_digest`] from the model root `R_R` of a registration.
pub fn install_ew_registration(r_r: &Root) {
    install_ew_digest(registered_envelope(r_r).map(|e| ew_envelope_digest(&e)));
}

/// The digest the last [`absorb_ew_digest_first`] put on a transcript, if any.
pub fn last_absorbed_ew_digest() -> Option<[u8; 32]> {
    *slot(&EW_ABSORBED)
}

/// CC-53: at exact `0xF6` the FIRST event of the transcript is [`TAG_EW_DIGEST_V6`] over the
/// installed digest (32 zero bytes when none is installed: the unregistered test door, which the
/// verifier of record refuses by `NAME_REG_MR14_MISSING`). At every other byte it does nothing.
/// The one call line of the prover entry (`stmt_v13::absorb_first`) and of the verifier
/// (`V4Verifier::absorb_sb14`).
pub fn absorb_ew_digest_first(t: &mut crate::transcript::Transcript, stmt: u8) {
    if !ew_digest_absorb_live(stmt) {
        return;
    }
    let d = (*slot(&EW_INSTALLED)).unwrap_or([0u8; EW_DIGEST_V6_LEN]);
    *slot(&EW_ABSORBED) = Some(d);
    use crate::fasr_next::fs::FsChain;
    crate::fasr_next::tview::TView::new(t).absorb(TAG_EW_DIGEST_V6, &d);
}

/// The model root of the proof for `G-EW-F` step 2: the open pin, else (mode 7, whose pin is
/// zero) the root the installed verifier read from the proof; no root gives zeros, which refuse.
pub fn proof_model_root(pins: Option<&zkml_verifier::expectation::V4Pins>, read: Option<Root>, reg: &EwEnvelope) -> Root {
    match pins {
        Some(p) if p.mode == zkml_verifier::statement_v14::MODE_OPEN => p.model.root,
        Some(_) => read.unwrap_or([0u8; 32]),
        None => reg.r_r,
    }
}

/// The verifier's `G-EW-F` after the proof: what the transcript absorbed and the statement caps
/// against the registration. A transcript that never absorbed (hook removed) is refused as a
/// digest mismatch.
pub fn check_ew_absorbed(stmt: u8, reg: &EwEnvelope, model_root: &Root) -> Result<(), Refusal> {
    if !ew_digest_absorb_live(stmt) {
        return Ok(());
    }
    let caps = statement_caps(zkml_verifier::fasr_next::STMT_DEV_V6ZK).ok_or_else(|| {
        refuse(SITE_VERIFIER, NAME_EW_CAP, "the statement has no E(W) constants")
    })?;
    let Some(digest) = last_absorbed_ew_digest() else {
        return Err(refuse(SITE_VERIFIER, NAME_EW_BIND, "the transcript absorbed no E(W) digest"));
    };
    check_ew_binding(stmt, &ForwardEw { digest, caps }, reg, model_root)
}

fn ew_core(
    applies: Key,
    stmt: u8,
    fwd: &ForwardEw,
    reg: &EwEnvelope,
    model_root: &Root,
    site: &'static str,
) -> Result<(), Refusal> {
    if !applies(stmt) {
        return Ok(());
    }
    // 1. G-EW-CAP: the registered caps are the statement constants of 0xF6 (tampered E(W)).
    let Some(want) = statement_caps(zkml_verifier::fasr_next::STMT_DEV_V6ZK) else {
        return Err(refuse(site, NAME_EW_CAP, "the statement has no E(W) constants"));
    };
    for (what, got, w) in [
        ("A_cap", reg.caps.a_cap, want.a_cap),
        ("A_o_cap", reg.caps.a_o_cap, want.a_o_cap),
        ("C_gate", reg.caps.c_gate, want.c_gate),
        ("C_up", reg.caps.c_up, want.c_up),
    ] {
        if got != w {
            return Err(refuse(site, NAME_EW_CAP, format!("registered {what} {got}, statement {w}")));
        }
    }
    // 2. The registration is over the model root of this proof.
    if reg.r_r != *model_root {
        return Err(refuse(site, NAME_EW_BIND_ROOT, "R_R is not the model root of the proof"));
    }
    // 3. The caps that the forward statement's screens read are the registered caps.
    for (what, got, w) in [
        ("A_cap", fwd.caps.a_cap, reg.caps.a_cap),
        ("A_o_cap", fwd.caps.a_o_cap, reg.caps.a_o_cap),
        ("C_gate", fwd.caps.c_gate, reg.caps.c_gate),
        ("C_up", fwd.caps.c_up, reg.caps.c_up),
    ] {
        if got != w {
            return Err(refuse(site, NAME_EW_BIND_CAPS, format!("statement {what} {got}, registered {w}")));
        }
    }
    // 4. The digest of the statement is the digest of the registered envelope.
    if fwd.digest != ew_envelope_digest(reg) {
        return Err(refuse(site, NAME_EW_BIND, "digest of the forward statement is not the registered digest"));
    }
    Ok(())
}

/// `G-EW-F` verifier: the forward statement binds the registered E(W) envelope at `0xF6`.
pub fn check_ew_binding(stmt: u8, fwd: &ForwardEw, reg: &EwEnvelope, model_root: &Root) -> Result<(), Refusal> {
    ew_core(&is_v6zk, stmt, fwd, reg, model_root, SITE_VERIFIER)
}

/// `G-EW-F` prover screen: the prover checks its own binding before it proves.
pub fn screen_ew_binding(stmt: u8, fwd: &ForwardEw, reg: &EwEnvelope, model_root: &Root) -> Result<(), Refusal> {
    ew_core(&is_v6zk, stmt, fwd, reg, model_root, SITE_PROVER)
}
