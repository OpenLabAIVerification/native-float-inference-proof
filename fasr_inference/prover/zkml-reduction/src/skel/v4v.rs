//! **Statement version 4 entry of the verifier of record** (spec v1.4.4
//! 11.1, 11.4, 11.5, 11.7). It composes, without new arithmetic:
//!
//! * ST's `SB14`, `MR14`, `BR14` and the version-4 refusals
//!   (`zkml_verifier::statement_v14`), run by name before any event;
//! * the format-8 section (V-M1), parsed in full before any event;
//! * D2M's layer states ([`Sched`]), deferred store and order guard
//!   ([`defer`]) around RPCS-V's C2' prefix and group end;
//! * the claim sink `Lambda` (11.4 (g)) and RPCS-V's `O_end`, run last.
//!
//! The port side (P1, P2 rows, the head, the layer bodies on `t`) stays the
//! caller's: it calls the methods of [`V4Verifier`] in the spec order and
//! pushes its claims on oracles 5 and 6 into the sink.

use crate::fasr_next::c2p_verify::verify::{
    is_hiding, Shape, END_LAYER_FIELD, FIELD_GF3, MODE_H1K3E, MODE_OPEN, ORACLE_BOUNDARY, ORACLE_END_MASK,
    ORACLE_MODEL,
};
use crate::fasr_next::c2p_verify::{
    self as cv, C2pSchedule, Claim, Commitment, DeferRecord, EndStatement, LinClaim, OpenLedger, Params, Refusal,
    Statement, pe_mode7_ok, pe_shapes, NAME_PE_MODE7,
};
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use crate::fasr_next::tags::GLOBAL_STATEMENT;
use crate::skel::defer::{self, C2pGuard, DeferRec, DeferStore, T1Rec};
use crate::skel::v4port;
use crate::skel::full::{get_full_v4_body_m, FullSection, Sched, FULL_LABEL, FULL_VERSION_C2P};
use crate::transcript::Transcript;
use zkml_verifier::sound_inference::HidingPolicy;
use zkml_verifier::statement_v13::{LayerDesign, StatementVersion, FIELD_GL3, STMT_V125};
use zkml_verifier::statement_v14::{
    self as s14, Facts14, RootKind, RootRecord, SiluArmFacts, NAME_MODEL_ROOT, NAME_PORT_LIGERO, NAME_SCHEDULE,
    NAME_V2_RETIRED, STMT_V14,
};
use zkml_verifier::wire::Reader;

/// First u32 of the version-4 container (11.7 (b), erratum 12: was "container 8").
pub const FORMAT_V4: u32 = 8;
/// Most layers of 1 proof (the `C2P_MAIN(l)` id has 8 layer bits).
pub const MAX_LAYERS: u64 = 256;
/// `t` absorbs a chain digest under this separator (as `full::sync_t`).
pub const SYNC: &[u8] = b"fasr-skel/v1/sync";
/// Prefix of the `C_end` parameter digest (INT proposal; requests row V4V).
pub const PD_END: &[u8] = b"fasr-skel/v4/pd_end";

/// Refusal names this module adds (INT proposals; requests row V4V).
pub const NAME_LAYOUT: &str = "proof-end layout not registered";
pub const NAME_FORMAT: &str = "section format not allowed at statement version 4";
pub const NAME_COUNT: &str = "layer count";
pub const NAME_ORDER: &str = "layers out of order";
pub const NAME_LEFT: &str = "bytes left over";
pub const NAME_MASK_ROOT: &str = "mask root present iff mode 7";
pub const NAME_ROOTS_FIRST: &str = "challenge on t before MR14 and BR14";
/// Seam S-V (`0xF6`): `O_end` on the production door requires a registered `MR14`.
pub const NAME_REG_MR14_MISSING: &str = "0xF6 proof-end verification requires a registered MR14 record";
pub const NAME_ROOT_ORDER: &str = "root record out of order";
pub const NAME_CLAIM_AFTER: &str = "claim after the proof-end opening";
pub const NAME_2ND_OPEN: &str = "2nd opening of a commitment";
pub const NAME_NOT_CLOSED: &str = "proof-end opening before every layer is closed";
pub const NAME_GROUP_DUE: &str = "group end due after the prefix of its last layer";
pub const NAME_COUNT_SCHED: &str = "claim count differs from the schedule";
pub const NAME_ORACLE: &str = "oracle id";
pub const NAME_E1: &str = "the 2 E1 builders differ";
pub const NAME_PROFILE_MODE: &str = "hiding policy and C2' mode differ";
pub const NAME_NO_PIN: &str = "mode 0 needs the auditor-held model root";
pub const NAME_PIN_SHAPE: &str = "proof shape differs from the auditor's pins";
pub const NAME_BOUNDARY_ROOT: &str = "boundary root differs from the statement";
pub const NAME_NO_V4_PINS: &str = "statement version 4 needs the auditor's version-4 pins";
pub const NAME_LIN_ENC: &str = "the 2 linear-claim encoders differ";
pub const NAME_RS_SHAPE: &str = "row-scale vectors not of the statement's shape";
pub const NAME_RS_PRIVATE: &str = "plaintext row scales in a private-weights statement";
pub const NAME_RS_UNBOUND: &str = "row scales not bound before the first challenge";
/// 0xF4 (CC-47): the head scale `final_rf` stays committed; a clear one is refused.
pub const NAME_RS_FINAL_CLEAR: &str = "final row scale in clear at the 0xF4 statement";
pub const NAME_RS_DIFFER: &str = "row scales differ from the RS14 record";
pub const NAME_MSC_LAYOUT: &str = "MSC terms outside the statement's msc slot";
/// Mixed `O_end` claim reads a boundary slot outside its binder's allowlist (C3, design 2.4).
pub const NAME_MSC_MIXED_SLOT: &str = "mixed O_end claim reads a boundary slot outside its binder allowlist";
/// Mixed `O_end` claim carries no MSC-slot mask term (pure data claims must use `lin_claim`).
pub const NAME_MSC_MIXED_NOMASK: &str = "mixed O_end claim carries no MSC-slot mask term";

/// Allowlist selector for [`V4Verifier::mixed_claim`] (C3, design 2.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedKind {
    /// Parts 3 and 12 (`head_p312_c1b`): allows `msc`, `logit_col_0..=4`, and `rowscale_vec_{2*L}`.
    HeadP312,
    /// Part 4 (`head_p4_c1b`): allows `msc` and `rowscale_vec_{2*L}`.
    HeadP4,
    /// `0xF7` Step C N3 Mode T v2 (`n3_oend_c1b`): strictly under `is_v7zk(stmt)`, allows `msc`,
    /// `x0`, `rowscale_vec_*`, `x0_col_*`, `x0_range_mult_17`, and `x0_range_mult_20`.
    N3V7,
}

pub const NAME_WEIGHT_HASH: &str = "weight-file hash in a private-weights statement";
/// The version-4 guard of the activation class (prover twin: v4_route).
pub const NAME_V4_PRIVATE_PATH: &str =
    "private weights at statement version 4 need the new-design layer path (full,c2p, C2' mode 7, MSC form D)";

/// PT-64 (E-22 row 31, P-CLAIM-71): a masked (mode 7) statement runs `n_g = 1`. P-DEFER is signed
/// for `n_g = 1` only on the masked row; the group end at mode 7 stays reachable through the KAT door.
pub const NAME_NG_ABOVE_1: &str = "statement with n_g above 1 at statement version 4";

/// Test seam: bit k set turns part k of [`v4_private_parts`] off (refusal only).
#[cfg(any(test, feature = "test-support"))]
static PARTS_OFF: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(any(test, feature = "test-support"))]
pub fn force_parts_off(mask: u8) {
    PARTS_OFF.store(mask & 15, std::sync::atomic::Ordering::SeqCst);
}

/// The 4 parts of the version-4 private path: (full, c2p, mode 7, MSC).
pub fn v4_private_parts() -> [bool; 4] {
    let st = crate::skel::stages();
    let p = [st.full, st.c2p, crate::skel::c2p_mode() == MODE_H1K3E, msc_ds::active()];
    #[cfg(any(test, feature = "test-support"))]
    let p = parts_off(PARTS_OFF.load(std::sync::atomic::Ordering::SeqCst), p);
    p
}

/// The seam as a pure function: bit k of `mask` turns part k off.
#[cfg(any(test, feature = "test-support"))]
pub fn parts_off(mask: u8, mut p: [bool; 4]) -> [bool; 4] {
    p.iter_mut().enumerate().for_each(|(k, on)| *on &= mask >> k & 1 == 0);
    p
}

/// The new-design layer path with C2' mode 7 and the masked weight DS.
pub fn v4_private_path() -> bool {
    v4_private_parts().iter().all(|&x| x)
}

/// The activation class at the attention half: below version 4 it needs the
/// shared-alpha wide-exp arm (`Err(None)`, unnamed as before); at version 4
/// the private path carries it, else the named refusal with the parts off.
pub fn activation_class(hide: bool, shared_alpha: bool) -> Result<(), Option<String>> {
    activation_class_at(hide, shared_alpha, crate::skel::v4port::active(), v4_private_parts())
}

/// [`activation_class`] on explicit inputs (the test seam).
pub fn activation_class_at(hide: bool, shared_alpha: bool, v4: bool, parts: [bool; 4]) -> Result<(), Option<String>> {
    if !hide || shared_alpha {
        return Ok(());
    }
    if !v4 {
        return Err(None);
    }
    let names = ["full", "c2p", "mode 7", "MSC"];
    let off: Vec<&str> = names.iter().zip(parts).filter(|(_, on)| !on).map(|(n, _)| *n).collect();
    if off.is_empty() { Ok(()) } else { Err(Some(format!("{NAME_V4_PRIVATE_PATH}: {} off", off.join(", ")))) }
}

/// E-18 (b)(7): the (c2) logit-row map holds for R = 1 only.
pub const NAME_R_NOT_1: &str = "logit row claims more than 1 position in a private-weights statement";
/// E-18 (b)(4): the port's pad count and the E-12 table must agree.
pub const NAME_PAD_DIFFER: &str = "the 2 n_pad_vars derivations differ";

pub const NAME_PRIVATE_DEV: &str = "private-weights file at statement version 4 is DEV only";

pub const NAME_F5_PRIVATE_MODE0: &str = "private-weights file at 0xF5 with C2' mode 0 (unsalted, no pads)";
/// E-19: the 4 port-only SiLU fields of the in-file statement carry no data.
pub const NAME_SILU_V4: &str = "SiLU table in a version-4 port statement";

/// E-19 (3): at version 4 every layer has empty SiLU tables, silu_format 0 and
/// the default silu_index; the first fault, layer-major, is named. Reads the
/// in-file statement only (no proof byte, no transcript).
pub fn refuse_v4_silu_fields(stmt: &zkml_verifier::sound_inference::SoundInferenceStatement) -> Result<(), Refused> {
    use zkml_verifier::sound_inference::{SiluIndex, SILU_FORMAT_FP8};
    #[cfg(any(test, feature = "test-support"))]
    if kill::E19_OFF.with(|c| c.get()) {
        return Ok(());
    }
    for (l, ls) in stmt.layers.iter().enumerate() {
        let field = if !ls.mlp_table_inputs.is_empty() {
            "mlp_table_inputs"
        } else if !ls.mlp_table_outputs.is_empty() {
            "mlp_table_outputs"
        } else if ls.silu_format != SILU_FORMAT_FP8 {
            "silu_format"
        } else if ls.silu_index != SiluIndex::default() {
            "silu_index"
        } else {
            continue;
        };
        return no(V4Site::Statement, format!("{NAME_SILU_V4}: layers[{l}].{field}"));
    }
    Ok(())
}

/// Where a refusal happened: before any event (`Statement`, `Shape`), an
/// order rule, the sink or ledger (`Input`), or a C2' check (RPCS-V site).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum V4Site {
    Statement,
    Shape,
    TranscriptOrder,
    Input,
    C2p(cv::Site),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub site: V4Site,
    pub why: String,
}

impl Refused {
    /// The verifier's line: `REFUSED <why> (site <site>)`.
    pub fn line(&self) -> String {
        format!("REFUSED {} (site {:?})", self.why, self.site)
    }
}

/// Index of the statement byte in `SB14`. Part F is `is_part_f` of that byte: the DEV values 0xF4
/// (C1a) and 0xF5 (C1b, Z2-A1).
pub(crate) const SB14_STMT_AT: usize = 8;
fn sb14_is_part_f(sb14: &[u8]) -> bool {
    sb14.get(SB14_STMT_AT).copied().is_some_and(zkml_verifier::fasr_next::is_part_f)
}

/// P3-1: refusal name when `remaining_claims` detects a residual mismatch after FULL bind.
pub const NAME_FULL_BIND_RESIDUAL: &str = "FULL bind residual claim list mismatch";

fn remaining_claims(d: &[LinClaim], have: &[(Vec<u8>, bool)]) -> Result<Vec<LinClaim>, String> {
    let mut it = have.iter().peekable();
    let mut out = Vec::with_capacity(have.len());
    for c in d {
        if it.peek().is_some_and(|(b, _)| *b == c.bytes()) {
            it.next();
            out.push(c.clone());
        }
    }
    if it.next().is_some() || out.len() != have.len() {
        return Err(NAME_FULL_BIND_RESIDUAL.to_string());
    }
    Ok(out)
}

/// Layer `l`'s masked port closings against its derived linear claims and
/// groups (d0 D20, P-CLAIM-99; part A): none dropped, none extra.
fn bind_port_closings(l: u32, cs: &[Commitment], d: &[LinClaim], items: &[crate::fasr_next::msc::TieItem]) -> Result<(), Refused> {
    use crate::fasr_next::msc::TieKind;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::{R_B_CELLS, R_B_START};
    let cl = mp::take_layer_closings(l);
    let has_full = crate::skel::v4v::msc_ds::p13_receivers::full_units::has_layer_closings(l);
    if cl.is_empty() && !has_full {
        return Ok(());
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Err(st(format!("{}: layer {l} has no oracle 1", mp::NAME_CLOSING_UNBOUND)));
    };
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let (lo, hi) = (base + R_B_START, base + R_B_START + R_B_CELLS);
    let have: Vec<(Vec<u8>, bool)> = d
        .iter()
        .map(|c| {
            let rb = !c.terms.is_empty() && c.terms.iter().all(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset >= lo && t.offset < hi);
            (c.bytes(), rb)
        })
        .collect();
    let blocks: Vec<u64> = items.iter().filter(|i| matches!(i.kind, TieKind::Block | TieKind::Block32)).map(|i| i.cell).collect();
    // L6: the FULL units (`wo`, `down`) of the layer first, they take their claims out of `have` (inert: Ok(0))
    let mut have = have;
    let r_i0: u64 = cl.iter().map(|c| c.point.len() as u64).sum();
    let n_full = crate::skel::v4v::msc_ds::p13_receivers::full_units::bind_layer(l, main.log_n, r_i0, &mut have, &blocks).map_err(st)?;
    // exact 0xF6: the N3 Mode T round-block claims are read by the N3 ledger, not a port closing
    n3_oend_c1b::take_layer_rb_claims(l, main.log_n, &mut have);
    if cl.is_empty() {
        if have.iter().any(|(_, rb)| *rb) {
            return Err(st(format!("{}: layer {l} has an extra R_B claim after FULL bind", mp::NAME_CLOSING_UNBOUND)));
        }
        return Ok(());
    }
    mp::bind_layer_lin(main.log_n, &cl, &have, &blocks).map_err(st)?;
    // part B: the Z-L7 scalar claim of every final is in the layer list
    let cc = mp::closing_claims(main.log_n, &cl).map_err(st)?;
    // form (b): the public edge list binds by tuple, every listed edge, at its count
    mp::formb_layer_check(&cl).map_err(|e| st(format!("{e} (layer {l})")))?;
    // C1a class A: at 0xF4 the closed list of clear finals, folded into their own sigma
    if mp::statement() {
        mp::vf_check(&cl).map_err(st)?;
    } else if !cc.folded.is_empty() {
        return Err(st(format!("{}: layer {l} has {}", mp::NAME_VF_BYTE, cc.folded.len())));
    }
    if n_full == 0 {
        bind_final_scalar_claims_with_blocks(&cc, main.log_n, d, Some(&blocks)).map(|_| ()).map_err(st)
    } else {
        let d_rest = remaining_claims(d, &have).map_err(st)?;
        bind_final_scalar_claims_with_blocks(&cc, main.log_n, &d_rest, Some(&blocks)).map(|_| ()).map_err(st)
    }
}

/// [`bind_port_closings`] with the claims that [`part_f_layer_lin_with_claims`] kept: read
/// only when their `log_n` and closings equal those of layer `l` now, else made again.
/// Test-support builds only: the verifier of record has no memo (its Record arm calls
/// [`bind_port_closings`]).
#[cfg(any(test, feature = "test-support"))]
fn bind_port_closings_with(
    l: u32,
    cs: &[Commitment],
    d: &[LinClaim],
    items: &[crate::fasr_next::msc::TieItem],
    memo: Option<crate::resident::reduce::masked_port::ClosingMemo>,
) -> Result<(), Refused> {
    use crate::fasr_next::msc::TieKind;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::{R_B_CELLS, R_B_START};
    let cl = mp::take_layer_closings(l);
    let has_full = crate::skel::v4v::msc_ds::p13_receivers::full_units::has_layer_closings(l);
    if cl.is_empty() && !has_full {
        return Ok(());
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Err(st(format!("{}: layer {l} has no oracle 1", mp::NAME_CLOSING_UNBOUND)));
    };
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let (lo, hi) = (base + R_B_START, base + R_B_START + R_B_CELLS);
    let have: Vec<(Vec<u8>, bool)> = d
        .iter()
        .map(|c| {
            let rb = !c.terms.is_empty() && c.terms.iter().all(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset >= lo && t.offset < hi);
            (c.bytes(), rb)
        })
        .collect();
    let blocks: Vec<u64> = items.iter().filter(|i| matches!(i.kind, TieKind::Block | TieKind::Block32)).map(|i| i.cell).collect();
    let mut have = have;
    let r_i0: u64 = cl.iter().map(|c| c.point.len() as u64).sum();
    let n_full = crate::skel::v4v::msc_ds::p13_receivers::full_units::bind_layer(l, main.log_n, r_i0, &mut have, &blocks).map_err(st)?;
    // exact 0xF6: the N3 Mode T round-block claims are read by the N3 ledger, not a port closing
    n3_oend_c1b::take_layer_rb_claims(l, main.log_n, &mut have);
    if cl.is_empty() {
        if have.iter().any(|(_, rb)| *rb) {
            return Err(st(format!("{}: layer {l} has an extra R_B claim after FULL bind", mp::NAME_CLOSING_UNBOUND)));
        }
        return Ok(());
    }
    let cc = mp::closing_claims_memo(memo, main.log_n, &cl).map_err(st)?;
    mp::bind_layer_lin_with(main.log_n, &cl, &cc, &have, &blocks).map_err(st)?;
    // part B: the Z-L7 scalar claim of every final is in the layer list
    // form (b): the public edge list binds by tuple, every listed edge, at its count
    mp::formb_layer_check(&cl).map_err(|e| st(format!("{e} (layer {l})")))?;
    // C1a class A: at 0xF4 the closed list of clear finals, folded into their own sigma
    if mp::statement() {
        mp::vf_check(&cl).map_err(st)?;
    } else if !cc.folded.is_empty() {
        return Err(st(format!("{}: layer {l} has {}", mp::NAME_VF_BYTE, cc.folded.len())));
    }
    if n_full == 0 {
        bind_final_scalar_claims_with_blocks(&cc, main.log_n, d, Some(&blocks)).map(|_| ()).map_err(st)
    } else {
        let d_rest = remaining_claims(d, &have).map_err(st)?;
        bind_final_scalar_claims_with_blocks(&cc, main.log_n, &d_rest, Some(&blocks)).map(|_| ()).map_err(st)
    }
}

/// Test-only direct hook to [`bind_port_closings`] for composed 1-layer prover-to-verifier tests.
#[cfg(any(test, feature = "test-support"))]
pub fn test_bind_port_closings(
    l: u32,
    cs: &[Commitment],
    d: &[LinClaim],
    items: &[crate::fasr_next::msc::TieItem],
) -> Result<(), Refused> {
    bind_port_closings(l, cs, d, items)
}

/// Z-L7 (P-CLAIM-99, d0 v8 D14 (d)): each masked final has 1 scalar claim in
/// the layer list `d`: 1 term of 4 cells (log_size 2, oracle 1) at its group
/// cell, point (X/(1+X), X^2/(1+X^2)), coefficient kappa (1+X)(1+X^2), at
/// least 1 column term besides, and value = the sent final. The C2' opening of
/// `d` then proves `V~ + kappa m = final`: the verifier has no separate `V~`
/// or `m` to hand to `check_final_scalars` (the opening checks the batched sum
/// only), so no closure here returns an unread value. Returns the count bound.
pub fn bind_final_scalar_claims(cc: &crate::resident::reduce::masked_port::ClosingClaims, log_n: u32, d: &[LinClaim]) -> Result<usize, String> {
    bind_final_scalar_claims_with_blocks(cc, log_n, d, None)
}

fn bind_final_scalar_claims_with_blocks(
    cc: &crate::resident::reduce::masked_port::ClosingClaims,
    log_n: u32,
    d: &[LinClaim],
    blocks: Option<&[u64]>,
) -> Result<usize, String> {
    use crate::fasr_next::field::ChallengeField;
    use crate::goldilocks::Ext as E;
    use crate::resident::reduce::masked_port as mp;
    use ark_ff::{Field, One};
    // G1: at exactly 0xF6 every final is bound or homed; the partition below then covers the layer
    if mp::statement() && mp::v6zk_at(mp::statement_byte()) && (!cc.finals.is_empty() || !cc.folded.is_empty()) {
        let qs: Vec<(u32, u64)> = cc.finals.iter().map(|f| (f.layer, f.q)).collect();
        return Err(format!("{NAME_V6_ZL7_LEFT}: (layer, q) {qs:?}, folded (layer, cell) {:?}", cc.folded));
    }
    if cc.finals.is_empty() {
        // 0xF4: a layer with every final folded or bound passes the partition guard
        if !mp::statement() || (cc.folded.is_empty() && cc.bound.is_empty()) {
            return Err(mp::NAME_FINAL_NONE.into());
        }
        mp::final_partition(cc, log_n)?;
    }
    let base = mp::layer_slot_base(log_n)?;
    // port values are the build's Ext; the list `d` is GF(p^3): refuse p^2
    let gf = |x: E| cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| "version 4 is GF(p^3)".to_string());
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    let (z1, z2) = (gf(z1)?, gf(z2)?);
    for f in &cc.finals {
        if f.cell != crate::skel::mask_slot::scal_group_cell(log_n, f.q) {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_CELL, f.layer, f.q));
        }
        let hit = |t: &cv::verify::LinTerm| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == f.cell && t.log_size == 2;
        let mut at = d.iter().filter(|c| c.terms.iter().any(hit));
        let (Some(c), None) = (at.next(), at.next()) else {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_NO_CONSUMER, f.layer, f.q));
        };
        let mut sc = c.terms.iter().filter(|t| hit(t));
        let (Some(t), None) = (sc.next(), sc.next()) else {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_NO_CONSUMER, f.layer, f.q));
        };
        if c.terms.len() < 2 || t.point != [z1, z2] || t.coef != gf(f.kappa * tail)? || c.value != gf(f.value)? {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_MISMATCH, f.layer, f.q));
        }
    }
    let (s_lo, s_hi) = {
        use crate::skel::mask_slot::{R_S_CELLS, R_S_START};
        (base + R_S_START, base + R_S_START + R_S_CELLS)
    };

    let p7_cells: Vec<(u64, u64)> = mp::p7_homed_qs().into_iter().map(|q| (q, crate::skel::mask_slot::scal_group_cell(log_n, q))).collect();
    let mut p7_layer_verified: Option<(u32, Vec<mp::P7ExpectedProducer>)> = None;
    let mut p7_verified_offsets: std::collections::BTreeMap<usize, Vec<Vec<u8>>> = std::collections::BTreeMap::new();
    let cc_layers: std::collections::BTreeSet<u32> = cc.lin.iter().map(|(l, _)| *l).collect();
    if !p7_cells.is_empty() {
        if cc_layers.len() != 1 {
            return Err(format!("{}: expected 1 layer in part 7 closing list, got {}", crate::class_a_v6::NAME_CLASS_A_TERM, cc_layers.len()));
        }
        let l = *cc_layers.iter().next().expect("checked len == 1");
        let expected_prods = mp::p7_expected_producers(l, log_n, s_lo, s_hi)?;
        for ep in &expected_prods {
            let mut hits = d.iter().enumerate().filter(|(_, c)| c.bytes() == ep.claim_bytes);
            let (Some((ci, _)), None) = (hits.next(), hits.next()) else {
                return Err(format!("{}: layer {l} producer closing {:?} missing or duplicated in layer list", crate::class_a_v6::NAME_CLASS_A_TERM, ep.ty));
            };
            if let Some(blks) = blocks {
                for &bcell in &ep.block_cells {
                    if !blks.contains(&bcell) {
                        return Err(format!("{}: layer {l} X7 block cell {bcell}", mp::NAME_CLOSING_ITEM));
                    }
                }
            }
            p7_verified_offsets.entry(ci).or_default().extend(ep.offset_bytes.iter().cloned());
        }
        // Refuse any term overlapping a part 7 home cell unless it is an exact verifier-built offset term
        // inside its verbatim-matched producer closing claim.
        for (ci, c) in d.iter().enumerate() {
            for t in &c.terms {
                if t.oracle != mp::ORACLE_LAYER_MAIN {
                    continue;
                }
                let width = 1u64 << t.log_size.min(63);
                for &(q, cell) in &p7_cells {
                    if t.offset < cell + 4 && t.offset.saturating_add(width) > cell {
                        let ok = t.log_size == 2
                            && t.offset == cell
                            && p7_verified_offsets.get(&ci).is_some_and(|offs| offs.iter().any(|b| *b == t.bytes()));
                        if !ok {
                            return Err(format!("{}: unverified part 7 reader on layer {l} home q {q} cell {} log_size {}", crate::class_a_v6::NAME_CLASS_A_TERM, t.offset, t.log_size));
                        }
                    }
                }
            }
        }
        // Every part 7 home cell must have exact reader count matching the verified producer offset terms (0 or 1).
        for &(q, cell) in &p7_cells {
            let expected_n: usize = expected_prods.iter().map(|ep| ep.offset_cells.iter().filter(|&&o| o == cell).count()).sum();
            if expected_n > 1 {
                return Err(format!("{}: layer {l} home q {q} in {expected_n} producer closings", crate::class_a_v6::NAME_CLASS_A_TERM));
            }
            let got_n: usize = d
                .iter()
                .map(|c| {
                    c.terms
                        .iter()
                        .filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset < cell + 4 && t.offset.saturating_add(1u64 << t.log_size.min(63)) > cell)
                        .count()
                })
                .sum();
            if got_n != expected_n {
                return Err(format!("{}: layer {l} home q {q} has {got_n} readers, expected {expected_n}", crate::class_a_v6::NAME_CLASS_A_TERM));
            }
        }
        // Any verifier-derived CX-2 `down` receiver term riding inside `x7_ds_bf16` must be read ONCE in `d`.
        for ep in &expected_prods {
            for &ecell in &ep.extra_cells {
                let got_n: usize = d
                    .iter()
                    .map(|c| {
                        c.terms
                            .iter()
                            .filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset < ecell + 4 && t.offset.saturating_add(1u64 << t.log_size.min(63)) > ecell)
                            .count()
                    })
                    .sum();
                if got_n != 1 {
                    return Err(format!("{}: layer {l} CX-2 extra cell {ecell} has {got_n} readers, expected 1", mp::NAME_FINAL_EXTRA));
                }
            }
        }
        p7_layer_verified = Some((l, expected_prods));
    }

    let mut batch_rcv_verified: std::collections::BTreeMap<usize, Vec<Vec<u8>>> = std::collections::BTreeMap::new();
    let mut batch_rcv_cells: Vec<u64> = Vec::new();
    if cc_layers.len() == 1 {
        let l = *cc_layers.iter().next().expect("checked len == 1");
        let batch_rcvs = msc_ds::p13_receivers::layer_batch_terms(l);
        if !batch_rcvs.is_empty() {
            for (place, rcv) in batch_rcvs {
                // an E5 closing has no claim in `cc.lin` (exact 0xF6): count it out of the index
                let e5_before = (0..place).filter(|&p| mp::e5_note(l, p).is_some()).count();
                let at = Some(place - e5_before).filter(|_| mp::e5_note(l, place).is_none());
                let Some((_, port_claim)) = at.and_then(|i| cc.lin.get(i)) else {
                    return Err(format!("{}: layer {l} batch receiver place {place} out of range", mp::NAME_FINAL_EXTRA));
                };
                let port_bytes = port_claim.canonical().encode();
                let mut hits = d.iter().enumerate().filter(|(_, c)| c.bytes() == port_bytes);
                let (Some((ci, _)), None) = (hits.next(), hits.next()) else {
                    return Err(format!("{}: layer {l} batch receiver port closing {place} missing or duplicated", mp::NAME_FINAL_EXTRA));
                };
                let cell = crate::skel::mask_slot::scal_group_cell(log_n, u64::from(rcv.q));
                let mut mterms = port_claim
                    .terms
                    .iter()
                    .filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == cell && t.log_size == 2);
                let (Some(mt), None) = (mterms.next(), mterms.next()) else {
                    return Err(format!("{}: layer {l} batch receiver q {} missing or duplicated on port {place}", mp::NAME_FINAL_EXTRA, rcv.q));
                };
                let pt = mt.point.iter().map(|p| gf(*p)).collect::<Result<Vec<_>, _>>()?;
                let vterm = cv::verify::LinTerm { oracle: mt.oracle, offset: mt.offset, log_size: mt.log_size, point: pt, coef: gf(mt.coef)? };
                batch_rcv_verified.entry(ci).or_default().push(vterm.bytes());
                batch_rcv_cells.push(cell);
            }
            for &cell in &batch_rcv_cells {
                let got_n: usize = d
                    .iter()
                    .map(|c| {
                        c.terms
                            .iter()
                            .filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset < cell + 4 && t.offset.saturating_add(1u64 << t.log_size.min(63)) > cell)
                            .count()
                    })
                    .sum();
                if got_n != 1 {
                    return Err(format!("{}: layer {l} batch receiver cell {cell} has {got_n} readers, expected 1", mp::NAME_FINAL_EXTRA));
                }
            }
        }
    }
    // E1 (S4-01): a staged receiver a port unit read (`s4_note_unit`, `s4_note_batch`) is 1 term of that unit's
    // verifier-built port closing claim in `d`, owned there and read exactly once.
    let mut s4_rcv_verified: std::collections::BTreeMap<usize, Vec<Vec<u8>>> = std::collections::BTreeMap::new();
    if cc_layers.len() == 1 {
        let l = *cc_layers.iter().next().expect("checked len == 1");
        let mut s4_cells: Vec<u64> = Vec::new();
        for (place, rcvs) in crate::fasr_next::rld::s4_batch_places(l) {
            // an E5 closing's claim is in the Den list, not `cc.lin`: its terms stay unowned here
            if mp::e5_note(l, place).is_some() {
                continue;
            }
            let e5_before = (0..place).filter(|&p| mp::e5_note(l, p).is_some()).count();
            let Some((_, port_claim)) = cc.lin.get(place - e5_before) else {
                return Err(format!("{}: layer {l} s4 receiver place {place} out of range", mp::NAME_FINAL_EXTRA));
            };
            let port_bytes = port_claim.canonical().encode();
            let mut hits = d.iter().enumerate().filter(|(_, c)| c.bytes() == port_bytes);
            let (Some((ci, _)), None) = (hits.next(), hits.next()) else {
                return Err(format!("{}: layer {l} s4 receiver port closing {place} missing or duplicated", mp::NAME_FINAL_EXTRA));
            };
            for (r, _) in rcvs.iter().filter(|(r, _)| r.site.home() == crate::fasr_next::rld::C6Home::LayerMain) {
                let cell = crate::skel::mask_slot::scal_group_cell(log_n, u64::from(r.mask_rs_group));
                let mut mterms = port_claim
                    .terms
                    .iter()
                    .filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == cell && t.log_size == 2);
                let (Some(mt), None) = (mterms.next(), mterms.next()) else {
                    return Err(format!("{}: layer {l} s4 receiver q {} missing or duplicated on port {place}", mp::NAME_FINAL_EXTRA, r.mask_rs_group));
                };
                let pt = mt.point.iter().map(|p| gf(*p)).collect::<Result<Vec<_>, _>>()?;
                let vterm = cv::verify::LinTerm { oracle: mt.oracle, offset: mt.offset, log_size: mt.log_size, point: pt, coef: gf(mt.coef)? };
                s4_rcv_verified.entry(ci).or_default().push(vterm.bytes());
                s4_cells.push(cell);
            }
        }
        for &cell in &s4_cells {
            let got_n: usize = d
                .iter()
                .map(|c| {
                    c.terms
                        .iter()
                        .filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset < cell + 4 && t.offset.saturating_add(1u64 << t.log_size.min(63)) > cell)
                        .count()
                })
                .sum();
            if got_n != 1 {
                return Err(format!("{}: layer {l} s4 receiver cell {cell} has {got_n} readers, expected 1", mp::NAME_FINAL_EXTRA));
            }
        }
    }
    let av_cells: Vec<u64> = mp::av_den_homed_qs().into_iter().map(|q| crate::skel::mask_slot::scal_group_cell(log_n, q)).collect();
    // reverse: every term on a scalar-group cell belongs to exactly 1 owned final, batch or S4 receiver, N3 claim, or verified part 7 producer term
    for (ci, c) in d.iter().enumerate() {
        for t in &c.terms {
            let width = 1u64 << t.log_size.min(63);
            if t.oracle != mp::ORACLE_LAYER_MAIN || t.offset >= s_hi || t.offset.saturating_add(width) <= s_lo {
                continue;
            }
            // L2b: a homed class C final has its claim at O_end only: a layer term on its cell is the 2nd term
            if t.log_size == 2 && mp::classc_c1b::layer_cell_homed(log_n, t.offset) {
                return Err(format!("{}: cell {}", mp::classc_c1b::NAME_C_HOME_TWICE, t.offset));
            }

            if av_cells.iter().any(|&cell| t.offset < cell + 4 && t.offset.saturating_add(width) > cell) {
                return Err(format!("{}: port term on cell {} log_size {}", den_p10_c1b::NAME_AV_DEN_HOME, t.offset, t.log_size));
            }
            let p7_owned = p7_verified_offsets
                .get(&ci)
                .is_some_and(|offs| t.log_size == 2 && offs.iter().any(|b| *b == t.bytes()));
            let batch_rcv_owned = batch_rcv_verified
                .get(&ci)
                .is_some_and(|offs| t.log_size == 2 && offs.iter().any(|b| *b == t.bytes()));
            let s4_rcv_owned = s4_rcv_verified
                .get(&ci)
                .is_some_and(|offs| t.log_size == 2 && offs.iter().any(|b| *b == t.bytes()));
            let n3_owned = n3_oend_c1b::owns_layer_rs_term(log_n, c, t);
            let owned = (t.log_size == 2
                && (cc.finals.iter().any(|f| f.cell == t.offset)
                    || cc.bound.iter().any(|b| b.1 == t.offset)
                    || cc.folded.iter().any(|b| b.1 == t.offset)))
                || p7_owned
                || batch_rcv_owned
                || s4_rcv_owned
                || n3_owned;
            if !owned {
                return Err(format!("{}: cell {} log_size {}", mp::NAME_FINAL_EXTRA, t.offset, t.log_size));
            }
        }
    }
    n3_oend_c1b::check_layer_scalar_reads(log_n, d)?;
    // form (b): a bound final's cell is in exactly 1 claim (its receiver's sigma), once
    for &(_, cell) in &cc.bound {
        let n: usize = d.iter().map(|c| c.terms.iter().filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == cell && t.log_size == 2).count()).sum();
        if n != 1 {
            return Err(format!("{}: cell {cell} in {n} terms", mp::NAME_EDGE_TWICE));
        }
    }
    // C1a fold: a clear final's cell is in exactly 1 claim (its own unit's sigma), once
    for &(_, cell) in &cc.folded {
        let n: usize = d.iter().map(|c| c.terms.iter().filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == cell && t.log_size == 2).count()).sum();
        if n != 1 || cc.bound.iter().any(|b| b.1 == cell) || cc.finals.iter().any(|f| f.cell == cell) {
            return Err(format!("{}: cell {cell} in {n} terms", mp::NAME_VF_FOLD));
        }
    }
    if let Some((l, expected_prods)) = p7_layer_verified {
        mp::p7_mark_layer_verified(l, &expected_prods)?;
    }
    Ok(cc.finals.len())
}

/// P-CLAIM-95 (2): under Part F a masked layer (mode 7) with no lin list set
/// is refused by name; version-4 private keeps the old path.
pub(crate) fn layer_lin_policy(part_f: bool, mode: u8, list_set: bool) -> Result<(), Refused> {
    let ok = !(part_f && mode == 7 && !list_set);
    if crate::fasr_next::site::check(crate::fasr_next::site::Site::LayerLinMissing, ok).is_none() {
        return no(V4Site::Input, "copy tie: masked layer finished with no lin list (part F)");
    }
    Ok(())
}

/// A layer lin list: derived claims, slot groups, the schedule's n_lin.
pub(crate) type LayerLin = (Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize);

/// L7-10 shared suffix for `part_f_layer_lin` and `part_f_layer_lin_with_claims`: appends batch
/// receiver scalar `TieItem`s, L6 FULL closing claims + `TieItem`s, N3 claims + `TieItem`s, and
/// Part 7 X7 DS producer closing claims + `TieItem`s, returning the added `n_sched` count.
fn part_f_layer_lin_extra(
    l: u32,
    log_n: u32,
    base: u64,
    r_i0: u64,
    cl: &[crate::resident::reduce::masked_port::Closing],
    derived: &mut Vec<LinClaim>,
    items: &mut Vec<crate::fasr_next::msc::TieItem>,
) -> Result<usize, Refused> {
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::resident::reduce::masked_port as mp;
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let gf = |x: crate::goldilocks::Ext| {
        cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x]))
            .ok_or_else(|| st(format!("copy tie: layer {l} lin claims are not GF(p^3)")))
    };
    for (_, rcv) in msc_ds::p13_receivers::layer_batch_terms(l) {
        let cell = crate::skel::mask_slot::scal_group_cell(log_n, u64::from(rcv.q)) - base;
        items.push(TieItem { kind: TieKind::Scalar, cell });
    }
    // E1 (S4-01): the layer-homed receiver groups the port closings of `cc.lin` read
    for (place, rcvs) in crate::fasr_next::rld::s4_batch_places(l) {
        if mp::e5_note(l, place).is_some() {
            continue;
        }
        for (r, _) in rcvs.iter().filter(|(r, _)| r.site.home() == crate::fasr_next::rld::C6Home::LayerMain) {
            let cell = crate::skel::mask_slot::scal_group_cell(log_n, u64::from(r.mask_rs_group)) - base;
            items.push(TieItem { kind: TieKind::Scalar, cell });
        }
    }
    #[cfg(any(test, feature = "test-support"))]
    let obs_port_end = derived.len();
    let full_claims = msc_ds::p13_receivers::full_units::layer_lin_claims(log_n, l, r_i0).map_err(st)?;
    let full_sched = full_claims.len();
    for c in &full_claims {
        let mut terms = Vec::with_capacity(c.terms.len());
        for t in &c.terms {
            let point = t.point.iter().map(|x| gf(*x)).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::verify::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: gf(t.coef)? });
        }
        derived.push(LinClaim { terms, value: gf(c.value)? });
    }
    #[cfg(any(test, feature = "test-support"))]
    let obs_full_end = derived.len();
    let full_items = msc_ds::p13_receivers::full_units::layer_lin_items(log_n, l, r_i0).map_err(st)?;
    items.extend(full_items);
    let (n3_claims, n3_items, n3_sched) = n3_oend_c1b::layer_lin_claims(l, log_n)?;
    derived.extend(n3_claims);
    #[cfg(any(test, feature = "test-support"))]
    let obs_n3_end = derived.len();
    items.extend(n3_items);
    let (p7_claims, p7_items, p7_sched) = mp::vf::p7_layer_lin_claims(l, log_n, cl).map_err(st)?;
    derived.extend(p7_claims);
    items.extend(p7_items);
    #[cfg(any(test, feature = "test-support"))]
    if cc80_obs::is_active() {
        cc80_obs::record_layer_part_f(
            l,
            log_n,
            &derived[..obs_port_end],
            &derived[obs_port_end..obs_full_end],
            &derived[obs_full_end..obs_n3_end],
            &derived[obs_n3_end..],
        );
    }
    Ok(full_sched + n3_sched + p7_sched)
}

/// Part F, mode 7: layer `l`'s lin list from the verifier's own closings,
/// never from prover bytes: the sigma claims of `closing_claims` (form (b)
/// edge and fold terms in), 1 block group per round frame, 1 scalar group per
/// bound or folded final, L6 FULL + N3 + P7 X7 claims/items, n_lin from the public schedule.
/// `None`: no list, and the finish's policy decides. A residual final gets no claim here:
/// `bind_final_scalar_claims` refuses it by name.
#[cfg_attr(feature = "test-support", allow(dead_code))]
pub(crate) fn part_f_layer_lin(part_f: bool, mode: u8, l: u32, cs: &[Commitment]) -> Result<Option<LayerLin>, Refused> {
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::round_frame_cell_checked;
    if !part_f || mode != 7 {
        return Ok(None);
    }
    let cl = mp::layer_closings(l);
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Ok(None);
    };
    if cl.is_empty() {
        return Ok(None);
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let cc = mp::closing_claims(main.log_n, &cl).map_err(st)?;
    // port values are the build's Ext; the list is GF(p^3): refuse p^2
    let gf = |x: crate::goldilocks::Ext| {
        cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| st(format!("copy tie: layer {l} lin claims are not GF(p^3)")))
    };
    let mut derived = Vec::with_capacity(cc.lin.len());
    for (_, c) in &cc.lin {
        let mut terms = Vec::with_capacity(c.terms.len());
        for t in &c.terms {
            let point = t.point.iter().map(|x| gf(*x)).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::verify::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: gf(t.coef)? });
        }
        derived.push(LinClaim { terms, value: gf(c.value)? });
    }
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let mut items = Vec::new();
    let mut r_i = 0u64;
    for (place, c) in cl.iter().enumerate() {
        // an E5 closing's frames are read by its L2' in the Den list (exact 0xF6)
        let e5 = mp::e5_note(l, place).is_some();
        for (j, &dj) in c.degs.iter().enumerate().filter(|_| !e5) {
            items.push(TieItem { kind: mp::round_tie_kind(dj), cell: round_frame_cell_checked(main.log_n, r_i, j as u64).map_err(st)? - base });
        }
        r_i += c.point.len() as u64;
    }
    for &(_, cell) in cc.bound.iter().chain(&cc.folded) {
        items.push(TieItem { kind: TieKind::Scalar, cell: cell - base });
    }
    let extra_sched = part_f_layer_lin_extra(l, main.log_n, base, r_i, &cl, &mut derived, &mut items)?;
    let n_units = mp::formb_layer().0.len().checked_sub(mp::e5_count(l)).ok_or_else(|| st(format!("{}: layer {l}", mp::NAME_E5_NOTE)))?;
    let n_sched = n_units + cc.finals.len() + extra_sched;
    Ok(Some((derived, items, n_sched)))
}

/// [`part_f_layer_lin`] and the closings and `closing_claims` it made them from (test-support
/// builds only: the verifier of record keeps nothing).
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn part_f_layer_lin_with_claims(
    part_f: bool,
    mode: u8,
    l: u32,
    cs: &[Commitment],
) -> Result<Option<(LayerLin, crate::resident::reduce::masked_port::ClosingMemo)>, Refused> {
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::round_frame_cell_checked;
    if !part_f || mode != 7 {
        return Ok(None);
    }
    let cl = mp::layer_closings(l);
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Ok(None);
    };
    if cl.is_empty() {
        return Ok(None);
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let cc = mp::closing_claims(main.log_n, &cl).map_err(st)?;
    // port values are the build's Ext; the list is GF(p^3): refuse p^2
    let gf = |x: crate::goldilocks::Ext| {
        cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| st(format!("copy tie: layer {l} lin claims are not GF(p^3)")))
    };
    let mut derived = Vec::with_capacity(cc.lin.len());
    for (_, c) in &cc.lin {
        let mut terms = Vec::with_capacity(c.terms.len());
        for t in &c.terms {
            let point = t.point.iter().map(|x| gf(*x)).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::verify::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: gf(t.coef)? });
        }
        derived.push(LinClaim { terms, value: gf(c.value)? });
    }
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let mut items = Vec::new();
    let mut r_i = 0u64;
    for (place, c) in cl.iter().enumerate() {
        // an E5 closing's frames are read by its L2' in the Den list (exact 0xF6)
        let e5 = mp::e5_note(l, place).is_some();
        for (j, &dj) in c.degs.iter().enumerate().filter(|_| !e5) {
            items.push(TieItem { kind: mp::round_tie_kind(dj), cell: round_frame_cell_checked(main.log_n, r_i, j as u64).map_err(st)? - base });
        }
        r_i += c.point.len() as u64;
    }
    for &(_, cell) in cc.bound.iter().chain(&cc.folded) {
        items.push(TieItem { kind: TieKind::Scalar, cell: cell - base });
    }
    let extra_sched = part_f_layer_lin_extra(l, main.log_n, base, r_i, &cl, &mut derived, &mut items)?;
    let n_units = mp::formb_layer().0.len().checked_sub(mp::e5_count(l)).ok_or_else(|| st(format!("{}: layer {l}", mp::NAME_E5_NOTE)))?;
    let n_sched = n_units + cc.finals.len() + extra_sched;
    Ok(Some(((derived, items, n_sched), (main.log_n, cl, cc))))
}

fn no<T>(site: V4Site, why: impl Into<String>) -> Result<T, Refused> {
    Err(Refused { site, why: why.into() })
}

impl From<Refusal> for Refused {
    fn from(r: Refusal) -> Self {
        Refused { site: V4Site::C2p(r.site), why: r.why }
    }
}

/// D2M's text refusals: the V-M3 states and the store.
fn order_no<T>(why: String) -> Result<T, Refused> {
    no(V4Site::TranscriptOrder, why)
}

// ---- the auditor-held statement and its screen (11.1)

/// Everything the version-4 entry reads from the auditor, never the proof.
#[derive(Clone, Debug)]
pub struct V4Stmt {
    pub sv: StatementVersion,
    pub design: Option<LayerDesign>,
    /// `(B, S, L)`.
    pub shape: (u32, u32, u32),
    /// C2' mode of every opening: 0 (open) or 7 (private).
    pub mode: u8,
    pub hiding: HidingPolicy,
    pub token_ids: bool,
    /// Mode 0: the root the auditor recomputed from the public weights.
    pub model_root: Option<[u8; 32]>,
    /// Mode 0: the boundary root the auditor recomputed (`BR14`'s pin).
    pub boundary_root: Option<[u8; 32]>,
    /// The auditor's `V4Pins` (fields of both root records, mode, shape);
    /// the route always sets them, unit tests may leave them out.
    pub pins: Option<zkml_verifier::expectation::V4Pins>,
}

/// The registered proof-end layout of `(B, S, L)`: model and boundary.
pub fn pe_layout(shape: (u32, u32, u32)) -> Option<((u32, u32), (u32, u32))> {
    pe_shapes(shape)
}

/// [`pe_layout`] at statement byte `stmt` (the `0xF6` hole slot widens oracle 6 at `S = 128`).
pub fn pe_layout_at(shape: (u32, u32, u32), stmt: u8) -> Option<((u32, u32), (u32, u32))> {
    crate::fasr_next::c2p_verify::pe_shapes_at(shape, stmt)
}

impl V4Stmt {
    pub fn layers(&self) -> u32 {
        self.shape.2
    }

    pub fn n_g(&self) -> u16 {
        self.sv.n_g.unwrap_or(0)
    }

    /// The statement screen, before any event; the first refusal by name.
    pub fn screen(&self) -> Result<((u32, u32), (u32, u32)), Refused> {
        let st = |w: &str| no(V4Site::Statement, w);
        let v = self.sv.stmt_version;
        if v == STMT_V125 {
            return st(NAME_V2_RETIRED);
        }
        if let Some(name) = zkml_verifier::fasr_next::dev_refusal(v) {
            return st(name);
        }
        if zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
            return st(&format!("statement version {v} does not take the version-4 entry"));
        }
        self.sv.screen().map_err(|w| Refused { site: V4Site::Statement, why: w.into() })?;
        if self.sv.field_id != FIELD_GL3 || self.sv.sb13.is_none() {
            return st("version 4 is GF(p^3) with its statement block");
        }
        let facts = Facts14 {
            version: v,
            design: self.design,
            hiding: self.hiding,
            token_ids: self.token_ids,
            n_g: self.n_g(),
            layers: self.layers(),
            c2p_mode: self.mode,
            silu: SiluArmFacts::default(),
            port_ligero: false,
        };
        s14::screen(&facts).map_err(|r| Refused { site: V4Site::Statement, why: r.name().into() })?;
        if self.hiding.weights() && self.sv.sb13.as_ref().is_some_and(|b| b.weights_sha256 != [0u8; 32]) {
            return st(NAME_WEIGHT_HASH);
        }
        if self.mode != MODE_OPEN && self.mode != MODE_H1K3E {
            return st(&format!("C2' mode {} is not 0 or 7", self.mode));
        }
        // on the file route mode comes from this bit: the pin check below binds
        if self.hiding.weights() != (self.mode == MODE_H1K3E) {
            return st(NAME_PROFILE_MODE);
        }
        if self.mode == MODE_OPEN && self.model_root.is_none() {
            return st(NAME_NO_PIN);
        }
        let Some(pe) = pe_layout_at(self.shape, v) else {
            let (b, s, l) = self.shape;
            return st(&format!("{NAME_LAYOUT}: PE({b}, {s}, {l})"));
        };
        if self.mode == MODE_H1K3E && !pe_mode7_ok(self.shape) {
            return st(NAME_PE_MODE7);
        }
        if self.mode == MODE_OPEN && self.boundary_root.is_none() {
            return st(NAME_NO_PIN);
        }
        if let Some(p) = &self.pins {
            if p.mode != self.mode {
                return st(NAME_PROFILE_MODE);
            }
            if p.shape != self.shape {
                return st(NAME_PIN_SHAPE);
            }
            let fields = |r: &RootRecord, (log_n, log_m): (u32, u32)| (r.log_n, r.log_m, r.mode) == (log_n, log_m, self.mode);
            if !fields(&p.model, pe.0) || !fields(&p.boundary, pe.1) {
                return st(s14::NAME_ROOT_FIELDS);
            }
        }
        Ok(pe)
    }

    /// The `SB14` bytes (first event on `t`).
    pub fn sb14(&self) -> Vec<u8> {
        s14::sb14_bytes_v(self.sv.sb13.as_ref().expect("screened"), self.n_g(), self.sv.stmt_version)
    }

    /// The proof-end statement of this layout and mode.
    pub fn end_statement(&self, model: (u32, u32), boundary: (u32, u32)) -> Statement {
        Statement::proof_end_at(model, boundary, self.mode)
    }
}

// ---- container 8 (11.7 (b), V-M1)

/// A parsed format-8 section; nothing of it has been absorbed.
pub struct F6 {
    pub n_g: u16,
    pub entries: Vec<FullSection>,
    pub model_root: [u8; 32],
    pub boundary_root: [u8; 32],
    pub mask_root: Option<[u8; 32]>,
    pub end_wire: Vec<u8>,
}

/// V-M1: parse every part before any event; refuse by name.
pub fn parse_f6(b: &[u8], st: &V4Stmt) -> Result<F6, Refused> {
    parse_f6_with_mu_ts(b, st).map(|(f6, _, _)| f6)
}

type ParsedF6MuTs = (
    F6,
    std::collections::BTreeMap<u32, msc_ds::p13_receivers::full_units::LayerFullMuTs>,
    std::collections::BTreeMap<u32, crate::goldilocks::Ext>,
);

/// [`parse_f6`] also returning per-layer L6 FULL-unit `mu_t`s and exact-`0xF6` X7 `fp8` `mu_t`s.
fn parse_f6_with_mu_ts(b: &[u8], st: &V4Stmt) -> Result<ParsedF6MuTs, Refused> {
    let sh = |w: String| no::<ParsedF6MuTs>(V4Site::Shape, w);
    let bad = |e| Refused { site: V4Site::Shape, why: format!("undecodable: {e:?}") };
    let mut r = Reader::new(b);
    let fmt = r.u32().map_err(bad)?;
    if fmt != FORMAT_V4 {
        return sh(format!("{NAME_FORMAT}: format {fmt}"));
    }
    let count = r.u64().map_err(bad)?;
    if count == 0 || count > MAX_LAYERS || count != u64::from(st.layers()) {
        return sh(format!("{NAME_COUNT}: {count} entries, statement L = {}", st.layers()));
    }
    let ng = r.take(2).map_err(bad)?;
    let n_g = u16::from_le_bytes([ng[0], ng[1]]);
    if n_g != st.n_g() {
        return sh(format!("{NAME_SCHEDULE}: header n_g {n_g}, statement {}", st.n_g()));
    }
    let live_full = msc_ds::form_live_at(st.sv.stmt_version);
    let live_x7 = crate::skel::x7_place::x7_place_live(st.sv.stmt_version);
    let mut entries = Vec::with_capacity(count as usize);
    let mut full_mu_ts = std::collections::BTreeMap::new();
    let mut x7_fp8_mu_ts = std::collections::BTreeMap::new();
    for want in 0..count as u32 {
        let l = r.u32().map_err(bad)?;
        if l != want {
            return sh(format!("{NAME_ORDER}: entry {want} carries layer {l}"));
        }
        let f = r.u32().map_err(bad)?;
        if f != FULL_VERSION_C2P {
            return sh(format!("{NAME_FORMAT}: layer {l} entry format {f}"));
        }
        let (s, mu) = crate::skel::full::get_full_v4_body_m_at(&mut r, st.mode == MODE_H1K3E, live_full).map_err(bad)?;
        if !s.roots.is_empty() || !s.opens.is_empty() {
            return sh(format!("{NAME_PORT_LIGERO}: layer {l}"));
        }
        if live_full {
            full_mu_ts.insert(l, mu);
            if live_x7 && crate::skel::x7_place::has_fp8_ip(&s.proof) {
                let fp8_mu = crate::skel::x7_place::get_x7_mu_t(&mut r).map_err(bad)?;
                x7_fp8_mu_ts.insert(l, fp8_mu);
            }
        }
        entries.push(s);
    }
    let model_root = r.arr32().map_err(bad)?;
    let boundary_root = r.arr32().map_err(bad)?;
    let tail = &b[b.len() - r.remaining()..];
    let len_at = |at: usize| tail.get(at..at + 8).map(|x| u64::from_le_bytes(x.try_into().expect("8 B")));
    let fits = |at: usize| tail.len().checked_sub(at + 8).is_some_and(|k| len_at(at) == Some(k as u64));
    if st.mode == MODE_H1K3E && fits(0) && !fits(32) {
        return sh(format!("{NAME_MASK_ROOT}: no mask root under a mode-7 statement"));
    }
    if st.mode == MODE_OPEN && fits(32) && !fits(0) {
        return sh(format!("{NAME_MASK_ROOT}: a mask root under a mode-0 statement"));
    }
    let mask_root = if st.mode == MODE_H1K3E { Some(r.arr32().map_err(bad)?) } else { None };
    let n = r.u64().map_err(bad)?;
    if n > r.remaining() as u64 {
        return sh(format!("{NAME_LEFT}: wire_len {n} exceeds the {} bytes left", r.remaining()));
    }
    let end_wire = r.take(n as usize).map_err(bad)?.to_vec();
    if r.remaining() != 0 {
        return sh(format!("{NAME_LEFT}: {} bytes after the O_end wire", r.remaining()));
    }
    if let (MODE_OPEN, Some(pin)) = (st.mode, st.model_root) {
        if pin != model_root {
            return no(V4Site::Statement, NAME_MODEL_ROOT);
        }
    }
    if let (MODE_OPEN, Some(pin)) = (st.mode, st.boundary_root) {
        if pin != boundary_root {
            return no(V4Site::Statement, NAME_BOUNDARY_ROOT);
        }
    }
    Ok((F6 { n_g, entries, model_root, boundary_root, mask_root, end_wire }, full_mu_ts, x7_fp8_mu_ts))
}

/// The layer entries of a container 8 (the in-process check of the prover):
/// no statement screen and no check of the tail, which `parse_f6` does.
pub fn decode_f6_entries(b: &[u8]) -> Result<Vec<FullSection>, String> {
    if let Some(out) = f6_v6_dispatch::decode_entries_v6(b) {
        return out;
    }
    let bad = |e| format!("container 8: undecodable: {e:?}");
    let mut r = Reader::new(b);
    if r.u32().map_err(bad)? != FORMAT_V4 {
        return Err(format!("{NAME_FORMAT}"));
    }
    let count = r.u64().map_err(bad)?;
    if count == 0 || count > MAX_LAYERS {
        return Err(format!("{NAME_COUNT}: {count} entries"));
    }
    r.take(2).map_err(bad)?;
    let mut out = Vec::with_capacity(count as usize);
    for want in 0..count as u32 {
        if r.u32().map_err(bad)? != want || r.u32().map_err(bad)? != FULL_VERSION_C2P {
            return Err(format!("{NAME_ORDER}: entry {want}"));
        }
        let mode7 = crate::skel::c2p_mode() == MODE_H1K3E;
        out.push(get_full_v4_body_m(&mut r, mode7).map_err(bad)?);
    }
    Ok(out)
}

/// Writer of [`parse_f6`] (tests build proofs with it).
#[cfg(any(test, feature = "test-support"))]
pub fn put_f6(f: &F6) -> Vec<u8> {
    let es: Vec<&FullSection> = f.entries.iter().collect();
    put_f6_refs(f.n_g, &es, &f.model_root, &f.boundary_root, f.mask_root.as_ref(), &f.end_wire)
}

/// The container 8 bytes of a version-4 proof (11.7 (b)), without the
/// trailer: `u32 8, u64 count, u16 n_g`, per layer `u32 l` and its section 4,
/// then `MR14`'s root, `BR14`'s root, the mask root (mode 7) and the `O_end`
/// wire with its `u64` length.
#[cfg(any(test, feature = "test-support"))]
pub fn put_f6_refs(
    n_g: u16,
    entries: &[&FullSection],
    model_root: &[u8; 32],
    boundary_root: &[u8; 32],
    mask_root: Option<&[u8; 32]>,
    end_wire: &[u8],
) -> Vec<u8> {
    let empty = std::collections::BTreeMap::new();
    put_f6_refs_with_mu_ts(n_g, entries, model_root, boundary_root, mask_root, end_wire, false, &empty)
        .expect("inert put_f6_refs writes 0 mu_t bytes")
}

/// [`put_f6_refs`] carrying per-layer L6 FULL-unit `mu_t`s when `live` is true (0 bytes when false).
#[cfg(any(test, feature = "test-support"))]
pub fn put_f6_refs_with_mu_ts(
    n_g: u16,
    entries: &[&FullSection],
    model_root: &[u8; 32],
    boundary_root: &[u8; 32],
    mask_root: Option<&[u8; 32]>,
    end_wire: &[u8],
    live: bool,
    full_mu_ts: &std::collections::BTreeMap<u32, msc_ds::p13_receivers::full_units::LayerFullMuTs>,
) -> Result<Vec<u8>, zkml_verifier::wire::WireError> {
    use zkml_verifier::wire;
    let empty = msc_ds::p13_receivers::full_units::LayerFullMuTs::default();
    let mut w = Vec::new();
    wire::put_u32(&mut w, FORMAT_V4);
    wire::put_u64(&mut w, entries.len() as u64);
    w.extend_from_slice(&n_g.to_le_bytes());
    for (l, s) in entries.iter().enumerate() {
        wire::put_u32(&mut w, l as u32);
        let mu = full_mu_ts.get(&(l as u32)).unwrap_or(&empty);
        crate::skel::full::put_full_v4_with_mu_ts(&mut w, s, live, mu)?;
        if live && crate::skel::x7_place::has_fp8_ip(&s.proof) {
            let fp8_mu = crate::skel::x7_place::take_prover_x7_mu_t(l as u32, crate::class_a_v6::CodeTy::Fp8)
                .ok_or(zkml_verifier::wire::WireError::BadFraming)?;
            crate::skel::x7_place::put_x7_mu_t(&mut w, fp8_mu);
        }
    }
    w.extend_from_slice(model_root);
    w.extend_from_slice(boundary_root);
    if let Some(m) = mask_root {
        w.extend_from_slice(m);
    }
    wire::put_u64(&mut w, end_wire.len() as u64);
    w.extend_from_slice(end_wire);
    Ok(w)
}

// ---- the chains

/// What the verifier absorbs on `t` and reads back from it.
pub trait TChain {
    fn absorb_bytes(&mut self, b: &[u8]);
    fn digest(&self) -> [u8; 32];
}

impl TChain for Transcript {
    fn absorb_bytes(&mut self, b: &[u8]) {
        Transcript::absorb_bytes(self, b)
    }
    fn digest(&self) -> [u8; 32] {
        Transcript::digest(self)
    }
}

/// Parameter digest of `C_end`: `t`'s digest and the proof-end statement.
pub fn end_param_digest(t: &[u8; 32], st: &Statement, p: &Params) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(PD_END);
    h.update(t);
    h.update(&st.layer.to_le_bytes());
    h.update(&[st.mode]);
    for s in &st.shapes {
        for v in [s.log_n, s.log_m, s.oracle] {
            h.update(&v.to_le_bytes());
        }
    }
    for v in [p.rate0, p.rate_tail, p.fold, p.final_log, p.sec_bits, p.ood] {
        h.update(&v.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// `C_end` (11.4 (f)), created like `C_l`: spec 2.2 init at version 4 with
/// the statement's hiding byte, then the `global/statement` frame (`SB14`).
pub fn end_chain(t: &[u8; 32], st: &Statement, p: &Params, hiding: u8, sb14: &[u8]) -> Blake3Chain {
    let pd = end_param_digest(t, st, p);
    let mut c = Blake3Chain::new_versioned(u32::from(STMT_V14), FULL_LABEL, hiding, FIELD_GF3, &pd);
    c.absorb(GLOBAL_STATEMENT, sb14);
    c
}

// ---- the slots of oracles 5 and 6 (11.4 (b), (c), (l))

/// 1 per-column slot: its oracle, name, first cell and `log2` of its cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub oracle: u32,
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
}

/// Lay out slots in decreasing size, ties in listed order, no gap (each
/// slot is aligned to its size because the sizes do not grow).
fn lay_out(oracle: u32, listed: Vec<(String, u32)>) -> Vec<Slot> {
    let mut v: Vec<(usize, String, u32)> = listed.into_iter().enumerate().map(|(i, (n, l))| (i, n, l)).collect();
    v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    let mut at = 0u64;
    v.into_iter()
        .map(|(_, name, log_size)| {
            let s = Slot { oracle, name, offset: at, log_size };
            at += 1u64 << log_size;
            s
        })
        .collect()
}

/// The model slots of `L` layers (11.4 (b)): embedding, unembedding (`2^28`
/// each), then `gate_l, up_l, down_l` (`2^24`), `wq_l, wo_l` (`2^22`),
/// `wk_l, wv_l` (`2^20`), layer-major.
pub fn model_slots(l_count: u32) -> Vec<Slot> {
    let mut v = vec![("embedding".to_string(), 28), ("unembedding".to_string(), 28)];
    for (names, log) in [(["gate", "up", "down"].as_slice(), 24u32), (["wq", "wo"].as_slice(), 22), (["wk", "wv"].as_slice(), 20)] {
        for l in 0..l_count {
            v.extend(names.iter().map(|n| (format!("{n}_{l}"), log)));
        }
    }
    lay_out(ORACLE_MODEL, v)
}

pub fn boundary_slots(s: u32, l_count: u32) -> Option<Vec<Slot>> {
    boundary_slots_at(s, l_count, crate::skel::mask_slot::active_oend_stmt_byte())
}

pub fn boundary_slots_at(s: u32, l_count: u32, stmt: u8) -> Option<Vec<Slot>> {
    let ls = u32::BITS - s.checked_sub(1)?.leading_zeros();
    let mut v = vec![("x0".to_string(), ls + 11), ("rowscale_mult".to_string(), 19), ("msc".to_string(), 18)];
    v.extend((0..5).map(|j| (format!("logit_col_{j}"), 17)));
    v.push(("logit_limb_mult".to_string(), 15));
    v.extend((0..2 * l_count + 1).map(|j| (format!("rowscale_vec_{j}"), ls)));
    let mut out = lay_out(ORACLE_BOUNDARY, v);
    if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        let end = out.iter().map(|x| x.offset + (1u64 << x.log_size)).max().unwrap_or(0);
        let (off, log) = crate::fasr_next::c2p::oend::rowscale_mult_for(stmt, end);
        for x in out.iter_mut().filter(|x| x.name == "rowscale_mult") {
            x.offset = off;
            x.log_size = log;
        }
    } else if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let end = out.iter().map(|x| x.offset + (1u64 << x.log_size)).max().unwrap_or(0);
        out.retain(|x| x.name != "rowscale_mult");
        let n_w = crate::fasr_next::c2p::oend::rowscale_n_w_for_pe(s, l_count);
        for (name, off, log) in crate::fasr_next::c2p::oend::rowscale_v7_slots_for(end, n_w) {
            out.push(Slot { oracle: ORACLE_BOUNDARY, name: name.into(), offset: off, log_size: log });
        }
        let cc22_end = out.iter().map(|x| x.offset + (1u64 << x.log_size)).max().unwrap_or(0);
        for (name, off, log) in crate::fasr_next::c2p::oend::x0_v7_slots_for(cc22_end, ls) {
            out.push(Slot { oracle: ORACLE_BOUNDARY, name, offset: off, log_size: log });
        }
    }
    Some(out)
}

/// The mode-7 pad slot of data oracle `oracle` (P = pcs::pad_coeffs_e(oracle) rows of 2^log_m).
pub fn pad_slot(oracle: u32, log_n: u32, log_m: u32) -> Option<(u64, u64)> {
    let top = 1u64.checked_shl(log_n)?;
    let rows = 1u64.checked_shl(log_m).filter(|_| log_m < 64)?;
    let pads = (crate::fasr_next::c2p::pcs::pad_coeffs_e(oracle) as u64).checked_mul(rows)?;
    Some((top.checked_sub(pads)?, top))
}

// ---- the claim sink `Lambda` (11.4 (g), O-D4)

/// The verifier's own claims on oracles 5 and 6, in producer order.
#[derive(Clone, Debug, Default)]
pub struct Lambda {
    pub model: Vec<Claim>,
    pub boundary: Vec<Claim>,
    pub lin: Vec<LinClaim>,
}

impl Lambda {
    pub fn len(&self) -> usize {
        self.model.len() + self.boundary.len() + self.lin.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---- the C2' doors

/// Which C2' entry the driver calls: the statement doors of record, or
/// (tests) RPCS-V's test doors at a small layout or the KAT `Params`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doors {
    Record,
    #[cfg(any(test, feature = "test-support"))]
    TestShapes,
    #[cfg(any(test, feature = "test-support"))]
    Kat,
}

/// D2M's record of 1 deferred layer, from RPCS-V's (2 authors, 1 E1).
fn d2m_rec(r: &DeferRecord) -> DeferRec {
    let t1 = r
        .commitments()
        .iter()
        .map(|c| T1Rec { root: c.root, log_n: c.log_n, log_m: c.log_m, layer: c.layer, oracle: c.oracle, mode: c.mode })
        .collect();
    DeferRec { layer: r.layer(), t1, r: r.r().to_vec(), alpha: r.alpha(), v: r.v() }
}

// ---- the driver

/// Proof-level order on `t` (O-D1): `SB14`, `MR14`, P1, `BR14`, then P2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Head {
    Init,
    Sb14,
    Mr14,
    Br14,
    /// Open profile only (E-14): the row scales are bound on `t`.
    Rs14,
}

pub struct V4Verifier {
    pub st: V4Stmt,
    pub f6: F6,
    /// Each layer's C2' wire, moved out of its section entry.
    wires: Vec<Vec<u8>>,
    model: (u32, u32),
    boundary: (u32, u32),
    head: Head,
    sched: Sched,
    c2s: C2pSchedule,
    store: DeferStore,
    recs: Vec<Option<DeferRecord>>,
    /// `l_b` and its prefix length, between its prefix and its group end.
    due: Option<(u32, usize)>,
    ledger: OpenLedger,
    lambda: Lambda,
    end_done: bool,
    doors: Doors,
    /// The RS14 copy (open profile): final, attention and MLP row scales.
    rs14: Option<RsCopy>,
    /// Layer T2 linear claims the verifier derived (d0 D20) with the slot
    /// groups (D14, D17), set by the driver before the layer's finish.
    layer_lin: Option<(u32, Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize)>,
    /// Seam S-V (`0xF6`): registered `MR14` record supplied from the registration file.
    reg_mr14: Option<[u8; 53]>,
    /// Exact `0xF6` Den + masked E3 + exp epilogue C2' layer linear claims, slot TieItems, and
    /// X3 oracle-3 `y_root` staged per layer (opened by `finish` via `run_layer_lin`).
    den_layer_lin: std::collections::BTreeMap<u32, den_p10_c1b::StagedDenLayer>,
    /// Layers whose exact `0xF6` Den/E3 linear claims completed cryptographic `run_layer_lin`.
    den_opened: std::collections::BTreeSet<u32>,
    /// Per-layer L6 FULL-unit `mu_t`s decoded at `parse_f6_with_mu_ts`, staged in [`Self::begin`]
    /// right before the cast verifier runs (inert: empty off the live form).
    full_mu_ts: std::collections::BTreeMap<u32, msc_ds::p13_receivers::full_units::LayerFullMuTs>,
    /// Per-layer exact-`0xF6` X7 DS `fp8` `mu_t`s decoded at `parse_f6_with_mu_ts`, staged in [`Self::begin`].
    x7_fp8_mu_ts: std::collections::BTreeMap<u32, crate::goldilocks::Ext>,
    /// Per-layer exact-`0xF6` Den wire payloads decoded by `f6_v6_dispatch::parse`.
    den_wires: std::collections::BTreeMap<u32, den_p10_c1b::V6LayerDenWire>,
    /// Per-layer container-9 `T39bLayerWire`s decoded by `f6_v6_dispatch::parse` (layer order).
    t39b_wires: Vec<crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>>,
    /// Per-layer `(c2p.main_root, den.db_proof.main_root)` kept at parse and never consumed:
    /// [`Self::take_entries`] and [`Self::take_den_wire`] must not blank the root Track A reads
    /// as `C2P_MAIN(L - 1)` (`n3_oend_c1b::layer_main_root_from_v4drv`).
    main_roots: std::collections::BTreeMap<u32, (Option<[u8; 32]>, Option<[u8; 32]>)>,
    /// D-a: the class A home scope of this proof, begun in [`Self::absorb_sb14`] at exact `0xF6`.
    home_scope: Option<crate::resident::reduce::masked_port::ClassAHomeScope>,
    /// D-a: layers whose Den branch opened with all `av_mm` homes read once by the Den (C3).
    av_den_marked: std::collections::BTreeSet<u32>,
}

/// Refusal name when port-only copy-tie fails before the `0xF6` Den/E3 merge in [`V4Verifier::finish`].
pub const NAME_V6_FINISH_PORT_TIE: &str = "copy tie: port lin claims refused before 0xF6 Den merge";
/// Refusal name when the merged port + Den/E3 group list is empty or misplaced in [`V4Verifier::finish`].
pub const NAME_V6_FINISH_MERGED_GROUPS: &str = "copy tie: empty or misplaced merged port+Den group list";
/// Refusal name when the merged port + Den/E3 + E5 read-count or overlap check fails in [`V4Verifier::finish`].
pub const NAME_V6_FINISH_MERGED_TIE: &str = "copy tie: merged port+Den/E3 read counts or slot overlap refused";

pub const NAME_V6_ZL7_LEFT: &str = "0xF6 layer final left with a Z-L7 claim or a clear fold";

/// Test-only guard-off flags for the restored `0xF6` `V4Verifier::finish` checks (1 flag per guard).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct V6FinishGuardFlags {
    pub skip_part_f_derive: bool,
    pub skip_unbound: bool,
    pub skip_lin_policy: bool,
    pub skip_copy_values: bool,
    pub skip_matches: bool,
    pub skip_port_tie: bool,
    pub skip_merged_tie: bool,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static V6_FINISH_GUARDS: std::cell::Cell<V6FinishGuardFlags> =
        const { std::cell::Cell::new(V6FinishGuardFlags {
            skip_part_f_derive: false,
            skip_unbound: false,
            skip_lin_policy: false,
            skip_copy_values: false,
            skip_matches: false,
            skip_port_tie: false,
            skip_merged_tie: false,
        }) };
    static V6_FINISH_WIRE_OVERRIDE: std::cell::RefCell<Option<Vec<LinClaim>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct V6FinishGuardHandle(V6FinishGuardFlags);

#[cfg(any(test, feature = "test-support"))]
pub fn set_v6_finish_guard_flags_for_test(flags: V6FinishGuardFlags) -> V6FinishGuardHandle {
    V6FinishGuardHandle(V6_FINISH_GUARDS.with(|c| c.replace(flags)))
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for V6FinishGuardHandle {
    fn drop(&mut self) {
        V6_FINISH_GUARDS.with(|c| c.set(self.0));
    }
}

#[cfg(any(test, feature = "test-support"))]
pub struct V6FinishWireOverrideHandle(Option<Vec<LinClaim>>);

#[cfg(any(test, feature = "test-support"))]
pub fn set_v6_finish_wire_override_for_test(wire: Vec<LinClaim>) -> V6FinishWireOverrideHandle {
    V6FinishWireOverrideHandle(V6_FINISH_WIRE_OVERRIDE.with(|c| c.borrow_mut().replace(wire)))
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for V6FinishWireOverrideHandle {
    fn drop(&mut self) {
        V6_FINISH_WIRE_OVERRIDE.with(|c| *c.borrow_mut() = self.0.take());
    }
}

/// The verifier's own copy of the row scales bound by `RS14` (E-14).
#[derive(Clone, Debug, PartialEq)]
pub struct RsCopy {
    pub final_rf: Vec<crate::goldilocks::Goldilocks>,
    pub attn_r: Vec<Vec<crate::goldilocks::Goldilocks>>,
    pub mlp_rf: Vec<Vec<crate::goldilocks::Goldilocks>>,
}

/// PT-64: refuse `n_g > 1` at a masked (mode 7) statement, by name, before any event. Every door
/// but the KAT door refuses (the KAT door replays the signed H1-ZK-D group bytes and never ships).
/// Mode 0 keeps its groups; keyed on the statement's mode, never on the version byte.
fn ng_masked_refusal(st: &V4Stmt, doors: Doors) -> Result<(), Refused> {
    #[cfg(any(test, feature = "test-support"))]
    if matches!(doors, Doors::Kat) || kill::NG_MASKED_OFF.with(|c| c.get()) {
        return Ok(());
    }
    #[cfg(not(any(test, feature = "test-support")))]
    let _ = doors;
    match st.mode == MODE_H1K3E && st.n_g() > 1 {
        true => no(V4Site::Statement, format!("{NAME_NG_ABOVE_1}: n_g {} in C2' mode 7", st.n_g())),
        false => Ok(()),
    }
}

impl V4Verifier {
    /// Screen and parse, before any event.
    pub fn new(st: V4Stmt, section: &[u8], doors: Doors) -> Result<Self, Refused> {
        let (model, boundary) = st.screen()?;
        ng_masked_refusal(&st, doors)?;
        let (mut f6, full_mu_ts, x7_fp8_mu_ts, den_wires, t39b_wires) = f6_v6_dispatch::parse(section, &st)?;
        let mut main_roots: std::collections::BTreeMap<u32, (Option<[u8; 32]>, Option<[u8; 32]>)> =
            std::collections::BTreeMap::new();
        for (l, e) in f6.entries.iter().enumerate() {
            main_roots.entry(l as u32).or_default().0 = e.c2p.as_ref().map(|c| c.main_root);
        }
        for (l, w) in &den_wires {
            main_roots.entry(*l).or_default().1 = Some(w.db_proof.main_root);
        }
        let wires = f6.entries.iter_mut().map(|e| e.c2p.as_mut().map(|c| std::mem::take(&mut c.opening)).unwrap_or_default()).collect();
        let l = st.layers();
        let n_g = u32::from(st.n_g());
        defer::Schedule::new(l as usize, n_g as usize, st.mode).map_err(|w| Refused { site: V4Site::Statement, why: w })?;
        let c2s = C2pSchedule { layers: l, n_g, mode: st.mode };
        c2s.check()?;
        Ok(V4Verifier {
            f6,
            wires,
            model,
            boundary,
            head: Head::Init,
            sched: Sched::with_groups(l as usize, n_g as usize),
            c2s,
            store: DeferStore::new(l as usize),
            recs: (0..l).map(|_| None).collect(),
            due: None,
            ledger: OpenLedger::default(),
            lambda: Lambda::default(),
            end_done: false,
            doors,
            rs14: None,
            layer_lin: None,
            reg_mr14: None,
            den_layer_lin: std::collections::BTreeMap::new(),
            den_opened: std::collections::BTreeSet::new(),
            full_mu_ts,
            x7_fp8_mu_ts,
            den_wires,
            t39b_wires,
            main_roots,
            home_scope: None,
            av_den_marked: std::collections::BTreeSet::new(),
            st,
        })
    }

    /// Take the container-9 `T39bLayerWire`s (layer order; empty off exact `0xF6`).
    pub fn take_t39b_wires(&mut self) -> Vec<crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>> {
        std::mem::take(&mut self.t39b_wires)
    }

    /// Non-destructive read of layer `l`'s parsed `(c2p.main_root, den.db_proof.main_root)`; still
    /// answers after [`Self::take_entries`] and [`Self::take_den_wire`].
    pub fn layer_main_roots(&self, l: u32) -> Option<(Option<[u8; 32]>, Option<[u8; 32]>)> {
        self.main_roots.get(&l).copied()
    }

    /// Layer `l`'s parsed Den wire, left in place for [`Self::take_den_wire`].
    pub fn den_wire_ref(&self, l: u32) -> Option<&den_p10_c1b::V6LayerDenWire> {
        self.den_wires.get(&l)
    }

    pub fn take_den_wire(&mut self, l: u32) -> Option<den_p10_c1b::V6LayerDenWire> {
        self.den_wires.remove(&l)
    }

    pub fn model_record(&self) -> RootRecord {
        let root = self.st.model_root.unwrap_or(self.f6.model_root);
        RootRecord { kind: RootKind::Model, root, log_n: self.model.0, log_m: self.model.1, mode: self.st.mode }
    }

    pub fn boundary_record(&self) -> RootRecord {
        let (log_n, log_m) = self.boundary;
        RootRecord { kind: RootKind::Boundary, root: self.f6.boundary_root, log_n, log_m, mode: self.st.mode }
    }

    /// Seam S-V (`0xF6`): construct a verifier bound to the 53 B `MR14` record
    /// from an accepted version-6 registration file (never from the proof).
    pub fn new_registered(st: V4Stmt, section: &[u8], doors: Doors, mr14: [u8; 53]) -> Result<Self, Refused> {
        let mut v = Self::new(st, section, doors)?;
        v.reg_mr14 = Some(mr14);
        Ok(v)
    }

    /// Seam S-V (`0xF6`): attach the 53 B `MR14` record from an accepted registration file.
    pub fn set_registered_mr14(&mut self, mr14: [u8; 53]) {
        self.reg_mr14 = Some(mr14);
    }

    fn step(&mut self, from: Head, to: Head) -> Result<(), Refused> {
        if self.head != from {
            return order_no(format!("{NAME_ROOT_ORDER}: {to:?} after {:?}", self.head));
        }
        self.head = to;
        Ok(())
    }

    /// First event after init: `SB14` (1 `absorb_bytes` on `t`).
    pub fn absorb_sb14<T: TChain>(&mut self, t: &mut T) -> Result<(), Refused> {
        self.step(Head::Init, Head::Sb14)?;
        let sb = self.st.sb14();
        t.absorb_bytes(&sb);
        let byte = sb.get(8).copied().unwrap_or(0);
        crate::resident::reduce::masked_port::set_statement_byte(byte);
        // D-a: the scope opens after the last set_statement_byte of the proof, at exact 0xF6
        self.home_scope = zkml_verifier::fasr_next::is_v6zk(byte).then(crate::resident::reduce::masked_port::ClassAHomeScope::begin);
        Ok(())
    }

    /// `MR14` right after `SB14`, before P1 (O-D1).
    pub fn absorb_mr14<T: TChain>(&mut self, t: &mut T) -> Result<(), Refused> {
        self.step(Head::Sb14, Head::Mr14)?;
        t.absorb_bytes(&self.model_record().bytes());
        Ok(())
    }

    /// `BR14`: the first P2 event on `t` (O-D1).
    pub fn absorb_br14<T: TChain>(&mut self, t: &mut T) -> Result<(), Refused> {
        self.step(Head::Mr14, Head::Br14)?;
        t.absorb_bytes(&self.boundary_record().bytes());
        Ok(())
    }

    /// Private weights: the 32-byte oracle-6 root that `msc/root6` frames on
    /// `t` right after `BR14` (spec 11.6 (d)); `None` in the open profile.
    pub fn msc_root6(&self) -> Option<[u8; 32]> {
        self.st.hiding.weights().then_some(self.f6.boundary_root)
    }

    /// Every challenge on `t` asks first: both roots are absorbed (O-1).
    pub fn challenge_ok(&self) -> Result<(), Refused> {
        let want = if self.rs_open() { Head::Rs14 } else { Head::Br14 };
        if self.head != want {
            if want == Head::Rs14 && self.head == Head::Br14 {
                return order_no(NAME_RS_UNBOUND.to_string());
            }
            return order_no(format!("{NAME_ROOTS_FIRST} (at {:?})", self.head));
        }
        Ok(())
    }

    /// RS14 runs at the open profile (policy 0x00) only (E-14 (1), (5)).
    pub fn rs_open(&self) -> bool {
        !self.st.hiding.weights()
    }

    /// 0xF4 and 0xF5 (C1a, CC-47; C1b gates it by part 5): `attn_r` and `mlp_rf` are in clear, in shape.
    pub fn rs_clear(&self) -> bool {
        !self.rs_open()
            && crate::resident::reduce::masked_port::rs_link_off_part_f(self.st.sb14().get(8).copied().unwrap_or(0))
    }

    /// Profile and shape screen of the plaintext row-scale fields (E-14 (6)),
    /// before any event: the open profile needs `2 L + 1` vectors of `S`
    /// bounded positive dyadics; the private profile takes none.
    pub fn check_row_scales(
        &self,
        final_rf: &[crate::goldilocks::Goldilocks],
        attn_r: &[Vec<crate::goldilocks::Goldilocks>],
        mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
    ) -> Result<(), Refused> {
        if self.rs_clear() {
            // S0 seam: L1a committed-scale hook at 0xF5; stub returns None until E-33 lands.
            if let Some(res) = rsl_c1b::committed_site(self, final_rf, attn_r, mlp_rf) {
                return res;
            }

            crate::resident::reduce::masked_port::c1b_refused_byte(self.st.sb14().get(8).copied().unwrap_or(0), crate::resident::reduce::masked_port::ClearPart::RowscaleLinkOff)?;
            if !final_rf.is_empty() {
                return no(V4Site::Input, NAME_RS_FINAL_CLEAR);
            }
            let (_, s, l) = self.st.shape;
            let ok = |v: &Vec<crate::goldilocks::Goldilocks>| {
                v.len() == s as usize && crate::resident::attn::sound::row_scales_are_positive_dyadics(v)
            };
            if attn_r.len() != l as usize || mlp_rf.len() != l as usize || !attn_r.iter().all(ok) || !mlp_rf.iter().all(ok) {
                return no(V4Site::Input, NAME_RS_SHAPE);
            }
            return Ok(());
        }
        if !self.rs_open() {
            if !final_rf.is_empty() || attn_r.iter().any(|v| !v.is_empty()) || mlp_rf.iter().any(|v| !v.is_empty()) {
                return no(V4Site::Input, NAME_RS_PRIVATE);
            }
            return Ok(());
        }
        let (_, s, l) = self.st.shape;
        v4port::rs14_record(l as usize, s as usize, final_rf, attn_r, mlp_rf)
            .map(|_| ())
            .map_err(|w| Refused { site: V4Site::Input, why: format!("{NAME_RS_SHAPE}: {w}") })
    }

    /// `RS14`, right after `BR14` (E-14 (1)): the verifier builds the record
    /// from the proof's plaintext fields and the statement's shape and absorbs
    /// it in ONE call; it never reads a record from the proof. Absent at the
    /// private profile.
    pub fn absorb_rs14<T: TChain>(
        &mut self,
        t: &mut T,
        final_rf: &[crate::goldilocks::Goldilocks],
        attn_r: &[Vec<crate::goldilocks::Goldilocks>],
        mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
    ) -> Result<(), Refused> {
        self.check_row_scales(final_rf, attn_r, mlp_rf)?;
        if !self.rs_open() {
            return Ok(());
        }
        self.step(Head::Br14, Head::Rs14)?;
        let (_, s, l) = self.st.shape;
        let rec = v4port::rs14_record(l as usize, s as usize, final_rf, attn_r, mlp_rf)
            .map_err(|w| Refused { site: V4Site::Input, why: format!("{NAME_RS_SHAPE}: {w}") })?;
        t.absorb_bytes(&rec);
        self.rs14 = Some(RsCopy { final_rf: final_rf.to_vec(), attn_r: attn_r.to_vec(), mlp_rf: mlp_rf.to_vec() });
        Ok(())
    }

    /// The RS14 copy, once absorbed.
    pub fn rs14_copy(&self) -> Option<&RsCopy> {
        self.rs14.as_ref()
    }

    /// Code-path guard (E-14 (6)): a row-scale operand of slot `slot` (0 the
    /// final norm, `1 + 2 l` attention, `2 + 2 l` MLP) is the RS14 copy.
    pub fn check_rs14_operand(&self, slot: usize, v: &[crate::goldilocks::Goldilocks]) -> Result<(), Refused> {
        let Some(c) = self.rs14.as_ref() else {
            return order_no(NAME_RS_UNBOUND.to_string());
        };
        let want = match slot {
            0 => Some(&c.final_rf),
            n if n % 2 == 1 => c.attn_r.get(n / 2),
            n => c.mlp_rf.get(n / 2 - 1),
        };
        if want.map(|w| w.as_slice()) == Some(v) {
            Ok(())
        } else {
            no(V4Site::Input, NAME_RS_DIFFER)
        }
    }

    fn not_due(&self) -> Result<(), Refused> {
        match self.due {
            Some((l_b, _)) => order_no(format!("{NAME_GROUP_DUE}: layer {l_b}")),
            None => Ok(()),
        }
    }

    /// P2 of layer `l` (V-M2), after `BR14`.
    pub fn p2(&mut self, l: u32) -> Result<(), Refused> {
        self.challenge_ok()?;
        self.sched.p2(l as usize).map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })
    }

    /// P4 entry of layer `l`: select and begin (V-M3).
    pub fn begin(&mut self, l: u32) -> Result<(), Refused> {
        self.not_due()?;
        self.sched.select(l as usize).map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
        self.sched.begin().map(|_| ()).map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
        #[cfg(any(test, feature = "test-support"))]
        let mut obs_bf16_mu: Option<[u64; 3]> = None;
        #[cfg(any(test, feature = "test-support"))]
        let mut obs_fp8_mu: Option<[u64; 3]> = None;
        if let Some(mu) = self.full_mu_ts.remove(&l) {
            #[cfg(any(test, feature = "test-support"))]
            if cc80_obs::is_active() {
                obs_bf16_mu = mu.down.map(cc80_obs::cf_limbs);
            }
            msc_ds::p13_receivers::full_units::stage_layer_mu_ts(l, &mu)
                .map_err(|w| Refused { site: V4Site::Shape, why: w })?;
        }
        if let Some(fp8_mu) = self.x7_fp8_mu_ts.remove(&l) {
            #[cfg(any(test, feature = "test-support"))]
            if cc80_obs::is_active() {
                obs_fp8_mu = Some(cc80_obs::cf_limbs(fp8_mu));
            }
            crate::skel::x7_place::stage_x7_mu_t(l, crate::class_a_v6::CodeTy::Fp8, fp8_mu);
        }
        #[cfg(any(test, feature = "test-support"))]
        if cc80_obs::is_active() {
            cc80_obs::record_layer_mu_ts(l, obs_bf16_mu, obs_fp8_mu);
        }
        Ok(())
    }

    /// Layer `l`'s derived T2 linear claims and slot groups (R14, d0 D20):
    /// its Record-door finish then runs the copy tie and opens on this list.
    /// An empty list or group list is refused; 1 list per layer.
    pub fn set_layer_lin(&mut self, l: u32, derived: Vec<LinClaim>, items: Vec<crate::fasr_next::msc::TieItem>, n_lin_sched: usize) -> Result<(), Refused> {
        if derived.is_empty() || items.is_empty() || self.layer_lin.is_some() {
            return no(V4Site::Input, format!("copy tie: layer {l} lin claims or groups empty, or a list is already set"));
        }
        self.layer_lin = Some((l, derived, items, n_lin_sched));
        Ok(())
    }

    /// Stage exact `0xF6` Den + masked E3 + exp epilogue C2' linear claims, slot `TieItem`s, and
    /// X3 oracle-3 `y_root` for layer `l` so [`Self::finish`] runs all 4 restored refusals, the
    /// merged port+Den/E3 read-count check, and `run_layer_lin` (0 added opening units).
    pub fn push_layer_den_lin(
        &mut self,
        l: u32,
        claims: Vec<LinClaim>,
        tie_items: Vec<crate::fasr_next::msc::TieItem>,
        y_root: [u8; 32],
    ) -> Result<(), Refused> {
        if !zkml_verifier::fasr_next::is_v6zk(self.st.sv.stmt_version) {
            return Ok(());
        }
        if l >= self.st.layers()
            || claims.is_empty()
            || tie_items.is_empty()
            || y_root == [0u8; 32]
            || self.den_layer_lin.contains_key(&l)
            || self.den_opened.contains(&l)
        {
            return no(V4Site::Input, format!("0xF6 Den layer {l}: empty, zero-root, out-of-range, or duplicate linear claims"));
        }
        self.den_layer_lin.insert(l, den_p10_c1b::StagedDenLayer { claims, tie_items, y_root });
        Ok(())
    }

    /// Layers whose exact `0xF6` Den/E3 linear claims completed C2' `run_layer_lin` opening.
    pub fn den_opened_layers(&self) -> &std::collections::BTreeSet<u32> {
        &self.den_opened
    }

    /// The C2' wire of layer `l`'s section.
    pub fn layer_wire(&self, l: u32) -> &[u8] {
        &self.wires[l as usize]
    }

    /// The section entries for the port's layer state (their C2' wires are
    /// held here, not in the entries).
    pub fn take_entries(&mut self) -> Vec<FullSection> {
        std::mem::take(&mut self.f6.entries)
    }

    /// TestShapes and Kat with a Part F lin list: the Record bind, no statement door.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::too_many_arguments)]
    fn test_lin_arm<C: FsChain>(&self, ch: &mut C, st: &Statement, p: &Params, cs: &[Commitment], claims: &[Vec<Claim>], x: &(u32, Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize), wire: &[u8], settled: bool, memo: Option<crate::resident::reduce::masked_port::ClosingMemo>) -> Result<(), Refused> {
        if settled && st.params != cv::verify::SETTLED {
            return Err(Refused { site: V4Site::Statement, why: format!("Params {:?} are not the settled point", st.params) });
        }
        let (l, d, items, n_sched) = x;
        let d = cv::verify::canonical_lin(d);
        bind_port_closings_with(*l, cs, &d, items, memo)?;
        cv::v4::lin_tie_open(ch, st, p, cs, claims, &d, &d, items, *n_sched, wire)?;
        Ok(())
    }

    /// TestShapes and Kat with no lin list: take the closings, then the policy.
    #[cfg(any(test, feature = "test-support"))]
    fn test_no_lin_policy(&self, l: u32, st: &Statement) -> Result<(), Refused> {
        let n = crate::resident::reduce::masked_port::take_layer_closings(l).len();
        crate::resident::reduce::masked_port::unbound_closings(n).map_err(|why| Refused { site: V4Site::Statement, why })?;
        let part_f = sb14_is_part_f(&self.st.sb14());
        layer_lin_policy(part_f, st.mode, false)
    }

    /// The layers open in groups (`n_g >= 2`): the A14 limit is the prefix T2.
    pub fn deferred(&self) -> bool {
        self.c2s.n_g >= 2
    }

    /// Layer `l`'s finish: its C2' opening on `C_l` (`n_g = 1`, CLOSED), or
    /// its prefix (DEFERRED); at `l_b` the group end follows on the same
    /// guard, right after ([`Self::group_end`]). Returns the guard of `l_b`.
    pub fn finish<'c, F: FsChain>(
        &mut self,
        l: u32,
        ch: &'c mut F,
        st: &Statement,
        p: &Params,
        cs: &[Commitment],
        claims: &[Vec<Claim>],
    ) -> Result<Option<C2pGuard<&'c mut F>>, Refused> {
        self.not_due()?;
        let cur = self.sched.current().map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
        if cur != l as usize || st.layer != l || cs.iter().any(|c| c.layer != l) {
            return order_no(format!("layer {l} is not the open layer {cur}"));
        }
        if cs.iter().any(|c| c.oracle == ORACLE_MODEL || c.oracle == ORACLE_BOUNDARY || c.oracle == ORACLE_END_MASK) {
            return no(V4Site::Input, format!("{NAME_ORACLE}: oracle 5, 6 or 7 in layer {l}'s opening"));
        }
        self.ledger.open(cs)?;
        let wire = self.layer_wire(l).to_vec();
        // Part F at n_g = 1: the lin list comes from the verifier's own closings
        // the claims kept for the bind: test-support builds only (the Record arm never reads them)
        #[cfg(any(test, feature = "test-support"))]
        let mut memo = None;
        #[cfg(any(test, feature = "test-support"))]
        let run_part_f_derive = !V6_FINISH_GUARDS.with(|c| c.get().skip_part_f_derive);
        #[cfg(not(any(test, feature = "test-support")))]
        let run_part_f_derive = true;
        if run_part_f_derive && self.layer_lin.is_none() && self.c2s.n_g == 1 {
            let part_f = sb14_is_part_f(&self.st.sb14());
            #[cfg(any(test, feature = "test-support"))]
            let found = part_f_layer_lin_with_claims(part_f, st.mode, l, cs)?.map(|(ll, m)| {
                memo = Some(m);
                ll
            });
            #[cfg(not(any(test, feature = "test-support")))]
            let found = part_f_layer_lin(part_f, st.mode, l, cs)?;
            if let Some((d, items, n_sched)) = found {
                self.set_layer_lin(l, d, items, n_sched)?;
            }
        }
        let lin = self.layer_lin.take();
        if lin.as_ref().is_some_and(|x| x.0 != l) {
            return no(V4Site::Input, format!("copy tie: lin claims set for another layer than {l}"));
        }
        if lin.is_some() && self.c2s.n_g != 1 {
            return no(V4Site::Input, format!("copy tie: lin claims at n_g {} (layer {l}): not wired", self.c2s.n_g));
        }
        #[cfg(any(test, feature = "test-support"))]
        let mut obs_den_raw_count = 0usize;
        let den_lin = if zkml_verifier::fasr_next::is_v6zk(self.st.sv.stmt_version) {
            let den = self.den_layer_lin.remove(&l).or_else(|| den_p10_c1b::take_staged_layer_lin(l));
            #[cfg(any(test, feature = "test-support"))]
            {
                obs_den_raw_count = den.as_ref().map_or(0, |d| d.claims.len());
            }
            den_p10_c1b::merge_t39b_layer_lin(l, den)?
        } else {
            None
        };
        if den_lin.is_some() && self.c2s.n_g != 1 {
            return no(V4Site::Input, format!("0xF6 Den: lin claims at n_g {} (layer {l}): not wired", self.c2s.n_g));
        }
        if self.c2s.n_g == 1 {
            if let Some(staged_den) = den_lin {
                use crate::fasr_next::msc as m;
                #[cfg(any(test, feature = "test-support"))]
                let gflags = V6_FINISH_GUARDS.with(|c| c.get());
                #[cfg(not(any(test, feature = "test-support")))]
                let (skip_unbound, skip_lin_policy, skip_copy_values, skip_matches, skip_port_tie, skip_merged_tie) =
                    (false, false, false, false, false, false);
                #[cfg(any(test, feature = "test-support"))]
                let (skip_unbound, skip_lin_policy, skip_copy_values, skip_matches, skip_port_tie, skip_merged_tie) = (
                    gflags.skip_unbound,
                    gflags.skip_lin_policy,
                    gflags.skip_copy_values,
                    gflags.skip_matches,
                    gflags.skip_port_tie,
                    gflags.skip_merged_tie,
                );

                let opens_den = staged_den.den;
                // P1-1 lock: oracle-3 (Y) commitment opened by run_layer_lin MUST match the X3 y_root
                // absorbed before LS_GAMMA and X7 epilogue challenges.
                if !crate::fasr_next::exp::exp_epi_x3_root_off() {
                    let cs_y = cs.iter().find(|c| c.oracle == crate::den_stack::ORACLE_LAYER_EXP_Y_ID).map(|c| c.root);
                    if cs_y.is_none() || cs_y != staged_den.y_root {
                        return no(
                            V4Site::Input,
                            format!("{}: cs oracle-3 root differs from X3 y_root at layer {l}", den_p10_c1b::NAME_EXP_Y_ROOT_MISMATCH),
                        );
                    }
                }

                let Some(c1) = cs.iter().find(|c| c.oracle == 1) else {
                    return no(V4Site::Input, "copy tie: no oracle 1 commitment in layer opening");
                };
                let Some(slot) = m::layer_slot(c1.log_n) else {
                    return no(V4Site::Input, "copy tie: oracle 1 too small for layer mask slot");
                };

                #[cfg(any(test, feature = "test-support"))]
                let (obs_den_raw, obs_t39b_raw) = if cc80_obs::is_active() {
                    let split = obs_den_raw_count.min(staged_den.claims.len());
                    (staged_den.claims[..split].to_vec(), staged_den.claims[split..].to_vec())
                } else {
                    (Vec::new(), Vec::new())
                };
                let den_canon = cv::verify::canonical_lin(&staged_den.claims);
                let den_msc: Vec<m::LinClaim<crate::goldilocks::Goldilocks3>> = den_canon
                    .iter()
                    .map(m::from_vf::<crate::goldilocks::Goldilocks3>)
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| Refused { site: V4Site::Input, why: "0xF6 Den: claim limbs".into() })?;
                if m::check_forms_in(m::OpeningKind::Layer, &den_msc).is_none() {
                    return no(V4Site::Input, "0xF6 Den: lin claim form refused for layer opening");
                }

                let den_only = den_canon.clone();
                let den_items_only = staged_den.tie_items.clone();
                let mut merged = den_canon;
                let mut merged_items = staged_den.tie_items;
                let mut port_only: Option<(Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>)> = None;
                if let Some((_, ref d, ref items, n_sched)) = lin {
                    let d_canon = cv::verify::canonical_lin(d);
                    #[cfg(any(test, feature = "test-support"))]
                    if !skip_unbound {
                        bind_port_closings_with(l, cs, &d_canon, items, memo)?;
                    } else {
                        let _ = crate::resident::reduce::masked_port::take_layer_closings(l);
                    }
                    #[cfg(not(any(test, feature = "test-support")))]
                    bind_port_closings(l, cs, &d_canon, items)?;
                    let Some(port_groups) = m::groups_from_items(slot, items) else {
                        return no(V4Site::Input, "copy tie: empty or misplaced port group list");
                    };
                    let d_msc: Vec<m::LinClaim<crate::goldilocks::Goldilocks3>> = d_canon
                        .iter()
                        .map(m::from_vf::<crate::goldilocks::Goldilocks3>)
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| Refused { site: V4Site::Input, why: "copy tie: claim limbs".into() })?;
                    if m::check_forms_in(m::OpeningKind::Layer, &d_msc).is_none()
                        || (!skip_port_tie && m::check_copy_tie(slot, &port_groups, &d_msc).is_none())
                    {
                        return no(V4Site::Input, NAME_V6_FINISH_PORT_TIE);
                    }
                    let n_port = claims.iter().map(|c| c.len() as u64).sum::<u64>() + 3 + d_canon.len() as u64;
                    if m::check_layer_count(n_port, d_canon.len(), n_sched).is_none() {
                        return no(V4Site::Input, "copy tie: port layer n_lin differs from schedule count");
                    }
                    port_only = Some((d_canon.clone(), items.to_vec()));
                    merged.extend(d_canon);
                    merged = cv::verify::canonical_lin(&merged);
                    merged_items.extend_from_slice(items);
                } else {
                    // Restored Refusal #1 (R2-P1-2 & R2-P3-4): ALWAYS drain and refuse unbound port closings.
                    let n_unb = crate::resident::reduce::masked_port::take_layer_closings(l).len();
                    if !skip_unbound {
                        crate::resident::reduce::masked_port::unbound_closings(n_unb)
                            .map_err(|why| Refused { site: V4Site::Statement, why })?;
                    }
                    // Restored Refusal #2 (R2-P1-2): Part F masked layer (mode 7) without a port lin list is refused.
                    if !skip_lin_policy {
                        let part_f = sb14_is_part_f(&self.st.sb14());
                        layer_lin_policy(part_f, st.mode, false)?;
                    }
                }

                let merged_msc: Vec<m::LinClaim<crate::goldilocks::Goldilocks3>> = merged
                    .iter()
                    .map(m::from_vf::<crate::goldilocks::Goldilocks3>)
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| Refused { site: V4Site::Input, why: "0xF6 Den: merged claim limbs".into() })?;
                if m::check_forms_in(m::OpeningKind::Layer, &merged_msc).is_none() {
                    return no(V4Site::Input, "0xF6 Den: merged lin claim form refused");
                }

                #[cfg(any(test, feature = "test-support"))]
                let wire_override = V6_FINISH_WIRE_OVERRIDE.with(|c| c.borrow_mut().take());
                #[cfg(not(any(test, feature = "test-support")))]
                let wire_override: Option<Vec<LinClaim>> = None;

                let wire_msc_owned: Option<Vec<m::LinClaim<crate::goldilocks::Goldilocks3>>> = match wire_override {
                    Some(w) => Some(
                        w.iter()
                            .map(m::from_vf::<crate::goldilocks::Goldilocks3>)
                            .collect::<Option<Vec<_>>>()
                            .ok_or_else(|| Refused { site: V4Site::Input, why: "0xF6 Den: wire claim limbs".into() })?,
                    ),
                    None => None,
                };
                let wire_msc: &[m::LinClaim<crate::goldilocks::Goldilocks3>] =
                    wire_msc_owned.as_deref().unwrap_or(&merged_msc);

                // Restored Refusal #3 (R2-P1-2): check_copy_values over the merged port + Den/E3 list.
                if !skip_copy_values && m::check_copy_values(slot, wire_msc, &merged_msc).is_none() {
                    return no(V4Site::Input, "copy tie: a slot claim value differs from the derived one");
                }
                // Restored Refusal #4 (R2-P1-2): check_matches over the merged port + Den/E3 list.
                if !skip_matches && m::check_matches(wire_msc, &merged_msc).is_none() {
                    return no(V4Site::Input, "lin match: the wire list differs from the derived list");
                }
                // Merged port + Den/E3 + E5 score-mask single-reader / read-count check (R2-P1-2, R2-P2-3):
                // rejects overlapping groups, undeclared slot reads, and any uncounted 2nd reader.
                if !skip_merged_tie {
                    let Some(merged_groups) = m::groups_from_items(slot, &merged_items) else {
                        return no(V4Site::Input, NAME_V6_FINISH_MERGED_GROUPS);
                    };
                    if m::check_copy_tie(slot, &merged_groups, &merged_msc).is_none() {
                        return no(V4Site::Input, NAME_V6_FINISH_MERGED_TIE);
                    }
                }

                let av_full = {
                    let homed = crate::resident::reduce::masked_port::take_av_homed(l);
                    let (port, port_items) = port_only.as_ref().map_or((&[][..], &[][..]), |(p, i)| (p.as_slice(), i.as_slice()));
                    let stmt = crate::resident::reduce::masked_port::statement_byte();
                    let n = den_p10_c1b::check_av_den_home(stmt, c1.log_n, &homed, &den_only, port, &den_items_only, port_items)
                        .map_err(|why| Refused { site: V4Site::Input, why })?;
                    av_den_full(n, homed.len())
                };

                let (n_ol, d_ol) = den_p10_c1b::ol_digest(&merged);
                eprintln!("[OL_DIGEST] side=verifier layer {l} claims {n_ol} blake3 {d_ol}");
                #[cfg(any(test, feature = "test-support"))]
                if cc80_obs::is_active() {
                    let single_cnt: usize = claims.iter().map(|c| c.len()).sum();
                    cc80_obs::record_layer_finish(
                        l,
                        c1.log_n,
                        cs,
                        &obs_den_raw,
                        &obs_t39b_raw,
                        &merged,
                        n_ol,
                        d_ol.clone(),
                        single_cnt,
                    );
                }
                let n_all = claims.iter().map(|c| c.len() as u64).sum::<u64>() + 3 + merged.len() as u64;
                if n_all > m::N_BOUND_LAYER {
                    return no(V4Site::Input, format!("0xF6 Den: layer claim count {n_all} exceeds {}", m::N_BOUND_LAYER));
                }
                match self.doors {
                    Doors::Record => {
                        cv::v4::check_layer_v4(st)?;
                        #[cfg(any(test, feature = "test-support"))]
                        if cc80_obs::is_active() {
                            let mut tap = cc80_obs::PrefixChainTap::new(ch, l, cs);
                            cv::verify::run_layer_lin(&mut tap, st, p, cs, claims, &merged, &wire)?;
                            tap.finish();
                        } else {
                            cv::verify::run_layer_lin(ch, st, p, cs, claims, &merged, &wire)?;
                        }
                        #[cfg(not(any(test, feature = "test-support")))]
                        cv::verify::run_layer_lin(ch, st, p, cs, claims, &merged, &wire)?;
                    }
                    #[cfg(any(test, feature = "test-support"))]
                    Doors::TestShapes => {
                        v4_modes(st)?;
                        if st.params != cv::verify::SETTLED {
                            return Err(Refused {
                                site: V4Site::Statement,
                                why: format!("Params {:?} are not the settled point", st.params),
                            });
                        }
                        if cc80_obs::is_active() {
                            let mut tap = cc80_obs::PrefixChainTap::new(ch, l, cs);
                            cv::verify::run_layer_lin(&mut tap, st, p, cs, claims, &merged, &wire)?;
                            tap.finish();
                        } else {
                            cv::verify::run_layer_lin(ch, st, p, cs, claims, &merged, &wire)?;
                        }
                    }
                    #[cfg(any(test, feature = "test-support"))]
                    Doors::Kat => {
                        v4_modes(st)?;
                        if cc80_obs::is_active() {
                            let mut tap = cc80_obs::PrefixChainTap::new(ch, l, cs);
                            cv::verify::run_layer_lin(&mut tap, st, p, cs, claims, &merged, &wire)?;
                            tap.finish();
                        } else {
                            cv::verify::run_layer_lin(ch, st, p, cs, claims, &merged, &wire)?;
                        }
                    }
                }
                if opens_den {
                    self.den_opened.insert(l);
                    if av_full {
                        self.av_den_marked.insert(l);
                    }
                }
                self.sched.finish().map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
                return Ok(None);
            }
            match self.doors {
                Doors::Record => match &lin {
                    Some((_, d, items, n_sched)) => {
                        let d = cv::verify::canonical_lin(d);
                        bind_port_closings(l, cs, &d, items)?;
                        cv::verify_layer_v4_lin(ch, st, p, cs, claims, &d, &d, items, *n_sched, &wire)?
                    }
                    None => {
                        let n = crate::resident::reduce::masked_port::take_layer_closings(l).len();
                        crate::resident::reduce::masked_port::unbound_closings(n)
                            .map_err(|why| Refused { site: V4Site::Statement, why })?;
                        let part_f = sb14_is_part_f(&self.st.sb14());
                        layer_lin_policy(part_f, st.mode, false)?;
                        cv::verify_layer_v4(ch, st, p, cs, claims, &wire)?
                    }
                },
                #[cfg(any(test, feature = "test-support"))]
                Doors::TestShapes => {
                    v4_modes(st)?;
                    match &lin {
                        Some(x) => self.test_lin_arm(ch, st, p, cs, claims, x, &wire, true, memo)?,
                        None => {
                            self.test_no_lin_policy(l, st)?;
                            cv::verify::verify_test(ch, st, p, cs, claims, &wire)?
                        }
                    }
                }
                #[cfg(any(test, feature = "test-support"))]
                Doors::Kat => {
                    v4_modes(st)?;
                    match &lin {
                        Some(x) => self.test_lin_arm(ch, st, p, cs, claims, x, &wire, false, memo)?,
                        None => {
                            self.test_no_lin_policy(l, st)?;
                            kat_doors::layer(ch, st, p, cs, claims, &wire)?
                        }
                    }
                }
            }
            self.sched.finish().map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
            return Ok(None);
        }
        let l_b = self.c2s.l_b(l);
        let pl = cv::prefix_len(st);
        if wire.len() < pl {
            return no(V4Site::C2p(cv::Site::Shape), format!("layer {l}: prefix wire {} of {pl} bytes", wire.len()));
        }
        if l != l_b && wire.len() != pl {
            return no(V4Site::C2p(cv::Site::Shape), format!("{NAME_LEFT}: {} after layer {l}'s prefix", wire.len() - pl));
        }
        let mut g = C2pGuard::new(ch);
        let rec = match self.doors {
            Doors::Record => cv::verify_prefix(&mut g, st, p, cs, claims, &wire[..pl])?,
            #[cfg(any(test, feature = "test-support"))]
            Doors::TestShapes => {
                v4_modes(st)?;
                cv::v4::verify_prefix_test(&mut g, st, p, cs, claims, &wire[..pl])?
            }
            #[cfg(any(test, feature = "test-support"))]
            Doors::Kat => {
                v4_modes(st)?;
                kat_doors::prefix(&mut g, st, p, cs, claims, &wire[..pl])?
            }
        };
        let grec = g.open_record().ok_or_else(|| Refused {
            site: V4Site::TranscriptOrder,
            why: format!("layer {l}: the prefix forwarded no c2p/open record"),
        })?;
        self.store.put(l as usize, d2m_rec(&rec), grec).map_err(|w| Refused { site: V4Site::Input, why: w })?;
        self.recs[l as usize] = Some(rec);
        self.sched.finish().map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
        if l == l_b {
            self.due = Some((l_b, pl));
            return Ok(Some(g));
        }
        Ok(None)
    }

    /// The group end of `l_b` on its guard (11.7 (d) item 3): V-M3 states,
    /// the store, 2 E1 builders that must agree, then RPCS-V E1-E5, T7-T11.
    pub fn group_end<F: FsChain>(&mut self, l_b: u32, mut g: C2pGuard<&mut F>) -> Result<(), Refused> {
        let pl = match self.due {
            Some((l, pl)) if l == l_b => pl,
            _ => return order_no(format!("no group end is due at layer {l_b}")),
        };
        self.due = None;
        let tv = |w: String| Refused { site: V4Site::TranscriptOrder, why: w };
        let group = self.sched.group_end(l_b as usize).map_err(tv)?;
        let (d2m, grecs) = self.store.take_group(&group).map_err(tv)?;
        let recs: Vec<DeferRecord> = group.iter().map(|&l| self.recs[l].take().expect("stored with its entry")).collect();
        if live_e1() && defer::e1_payload(&d2m) != cv::defer_payload(self.c2s.n_g, &recs) {
            return no(V4Site::Input, format!("{NAME_E1} at layer {l_b}"));
        }
        g.expect_defer(self.c2s.n_g, grecs);
        let wire = self.layer_wire(l_b)[pl..].to_vec();
        match self.doors {
            Doors::Record => cv::verify_group_end(&mut g, &self.c2s, l_b, &recs, &wire)?,
            #[cfg(any(test, feature = "test-support"))]
            Doors::TestShapes | Doors::Kat => cv::verify_group_end(&mut g, &self.c2s, l_b, &recs, &wire)?,
        }
        if let Some(tag) = g.fault() {
            return order_no(format!("tag {}: roots required", String::from_utf8_lossy(tag)));
        }
        Ok(())
    }

    /// A producer's single claim on oracle 5 or 6 (O-D4).
    pub fn claim(&mut self, oracle: u32, c: Claim) -> Result<(), Refused> {
        self.ledger.claim(oracle)?;
        if self.end_done {
            return no(V4Site::Input, NAME_CLAIM_AFTER);
        }
        match oracle {
            ORACLE_MODEL => self.lambda.model.push(c),
            ORACLE_BOUNDARY => self.lambda.boundary.push(c),
            _ => return no(V4Site::Input, format!("{NAME_ORACLE}: claim on oracle {oracle} in Lambda")),
        }
        Ok(())
    }

    /// A producer's single claim on a named slot of the statement's layout
    /// (11.4 (g)); the point has the slot's own `log_size` variables.
    pub fn slot_claim(&mut self, name: &str, point: Vec<cv::gf::E>, value: cv::gf::E) -> Result<(), Refused> {
        let (_, s, l) = self.st.shape;
        let slots = model_slots(l).into_iter().chain(boundary_slots(s, l).unwrap_or_default());
        let Some(sl) = slots.into_iter().find(|x| x.name == name) else {
            return no(V4Site::Input, format!("no slot {name} in the layout"));
        };
        if point.len() != sl.log_size as usize {
            return no(V4Site::Input, format!("slot {name}: {} coordinates, {} variables", point.len(), sl.log_size));
        }
        self.claim(sl.oracle, Claim { offset: sl.offset, log_size: sl.log_size, point, value })
    }

    /// A producer's linear claim (11.6 (b)); terms on oracles 5 and 6 only.
    pub fn lin_claim(&mut self, c: LinClaim) -> Result<(), Refused> {
        self.ledger.lin_claim()?;
        if self.end_done {
            return no(V4Site::Input, NAME_CLAIM_AFTER);
        }
        if let Some(t) = c.terms.iter().find(|t| t.oracle != ORACLE_MODEL && t.oracle != ORACLE_BOUNDARY) {
            return no(V4Site::Input, format!("{NAME_ORACLE}: linear term on oracle {}", t.oracle));
        }
        self.lambda.lin.push(c);
        #[cfg(any(test, feature = "test-support"))]
        if cc80_obs::is_active() {
            cc80_obs::record_oend_lin_tag(self.lambda.lin.len() - 1, "direct_lin");
        }
        Ok(())
    }

    /// The MSC slot of the statement's own layout (never a caller's choice).
    pub fn msc_layout(&self) -> Result<crate::fasr_next::msc::MscLayout, Refused> {
        let (b, s, l) = self.st.shape;
        crate::fasr_next::msc::MscLayout::pe(s, l)
            .filter(|_| b == 1)
            .ok_or_else(|| Refused { site: V4Site::Input, why: format!("{NAME_MSC_LAYOUT}: PE({b}, {s}, {l})") })
    }

    /// E-18 (b)(4): the port's pad count equals the E-12 table.
    pub fn pad_check(&self, which: crate::skel::v4port::Joined, port: usize) -> Result<(), Refused> {
        use crate::skel::v4port::Joined;
        let want = match which {
            Joined::RowScale => cv::v4::n_pad_vars_rowscale(self.st.shape),
            Joined::LogitRow => cv::v4::n_pad_vars_logit(self.st.shape),
        };
        if want != u32::try_from(port).ok() {
            return no(V4Site::Input, format!("{NAME_PAD_DIFFER}: {which:?} port {port}, table {want:?}"));
        }
        Ok(())
    }

    /// The row-scale joined opening of the port batch (11.4 (c2) row 1) as 1
    /// linear claim: `z_star` and `y` are the port batch's own point and final,
    /// the pad count and the slots are the statement layout's (C2-2).
    pub fn rowscale_joined(&mut self, z_star: &[cv::gf::E], y: cv::gf::E) -> Result<(), Refused> {
        let c = cv::v4::rowscale_claim(self.st.shape, z_star, y)?;
        let c = self.head_final("rowscale_batch", c, y)?;
        self.lin_claim(c)?;
        #[cfg(any(test, feature = "test-support"))]
        if cc80_obs::is_active() {
            cc80_obs::record_oend_lin_tag(self.lambda.lin.len() - 1, "rowscale_joined");
        }
        Ok(())
    }

    /// The committed logit row's joined opening (11.4 (c2) row 2) as 1 linear
    /// claim with 5 terms; the value is `y`.
    pub fn logit_joined(&mut self, z_star: &[cv::gf::E], y: cv::gf::E) -> Result<(), Refused> {
        let c = cv::v4::logit_claim(self.st.shape, z_star, y)?;
        let c = self.head_final("logit_row_batch", c, y)?;
        self.lin_claim(c)?;
        #[cfg(any(test, feature = "test-support"))]
        if cc80_obs::is_active() {
            cc80_obs::record_oend_lin_tag(self.lambda.lin.len() - 1, "logit_joined");
        }
        Ok(())
    }

    /// The closing claim of 1 masked sum-check (11.6 (d), D2's
    /// `msc::verify_instance`) into `Lambda`: D2's per-claim form checks
    /// (`LinFewTerms`, `LinRepeat`, `LinOnMask`), then the claim in RPCS-V's
    /// type, whose T2 bytes must equal D2's canonical encoding.
    pub fn msc_claim<C: crate::fasr_next::field::ChallengeField>(&mut self, c: &crate::fasr_next::msc::LinClaim<C>) -> Result<(), Refused> {
        use crate::fasr_next::msc;
        let canon = c.canonical();
        // the MSC slot is the statement's: every oracle-6 term lies inside it
        // (test doors use toy shapes with no registered layout)
        // (0xF6 part 7: the 1 verifier-built gather closing term on the whole x0 slot is allowed, below)
        let mut outside: Vec<(u64, u32)> = Vec::new();
        if self.doors == Doors::Record {
            let lay = self.msc_layout()?;
            let (lo, hi) = (lay.base(), lay.base() + lay.cells());
            let off_slot = |t: &msc::LinTerm<C>| {
                t.oracle == ORACLE_BOUNDARY && (t.offset < lo || t.offset.saturating_add(1u64 << t.log_size) > hi)
            };
            outside = canon.terms.iter().filter(|t| off_slot(t)).map(|t| (t.offset, t.log_size)).collect();
            if !outside.is_empty() && !classa_p7_c1b::msc_outside_allowed(self, &outside, None) {
                let (o, l) = outside[0];
                eprintln!("[V4] {NAME_MSC_LAYOUT}: {} of {} terms, first offset {o} log_size {l} vs slot [{lo}, {hi})", outside.len(), canon.terms.len());
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            }
        }
        clear_site();
        if msc::check_forms(std::slice::from_ref(&canon)).is_none() {
            return no(V4Site::Input, format!("linear claim form: {}", last_site()));
        }
        let e = |x: &C| -> Result<cv::gf::E, Refused> {
            let mut b = vec![0u8; 8 * C::DEGREE];
            x.write_le(&mut b);
            cv::gf::E::from_bytes(&b).ok_or_else(|| Refused { site: V4Site::Statement, why: "version 4 is GF(p^3)".into() })
        };
        let mut terms = Vec::with_capacity(canon.terms.len());
        for t in &canon.terms {
            let point = t.point.iter().map(e).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: e(&t.coef)? });
        }
        let lc = LinClaim { terms, value: e(&canon.value)? };
        if live_e1() && lc.bytes() != canon.encode() {
            return no(V4Site::Input, NAME_LIN_ENC);
        }
        if !outside.is_empty() {
            if !classa_p7_c1b::msc_outside_allowed(self, &outside, Some(&lc.bytes())) {
                eprintln!("[V4] {NAME_MSC_LAYOUT}: the x0 slot term is not in the recorded gather closing");
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            }
            eprintln!("[V4] MSC_OUTSIDE_ALLOWED terms={} (0xF6 part 7 gather closing on the x0 slot)", outside.len());
        }
        self.lin_claim(lc)?;
        #[cfg(any(test, feature = "test-support"))]
        if cc80_obs::is_active() {
            cc80_obs::record_oend_lin_tag(self.lambda.lin.len() - 1, "msc");
        }
        Ok(())
    }

    /// Mixed `O_end` closing claim (Condition C3, design 2.4): carries at least one MSC-slot
    /// mask term and zero or more data terms on boundary slots allowed by `kind`.
    /// Enforces the exact same slot containment, `slot_ok` alignment, allowlist, and mask-term
    /// presence rule on every door (`Doors::Record`, `Doors::TestShapes`, `Doors::Kat`).
    pub fn mixed_claim<C: crate::fasr_next::field::ChallengeField>(
        &mut self,
        c: &crate::fasr_next::msc::LinClaim<C>,
        kind: MixedKind,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc;
        let canon = c.canonical();
        let stmt = self.st.sb14().get(SB14_STMT_AT).copied().unwrap_or(0);
        if pe_layout_at(self.st.shape, stmt).is_none() {
            return no(V4Site::Input, NAME_MSC_LAYOUT);
        }
        let (_, seq, layers) = self.st.shape;
        let Some(btab) = cv::v4::boundary_slot_table_at(seq, layers, stmt) else {
            return no(V4Site::Input, NAME_MSC_LAYOUT);
        };
        let bnd_log_n = self.boundary.0;
        if bnd_log_n >= 64 {
            return no(V4Site::Input, NAME_MSC_LAYOUT);
        }
        let bnd_cells = 1u64 << bnd_log_n;
        let rs_final_name = format!("rowscale_vec_{}", 2 * layers);
        let mut msc_terms = 0usize;
        for t in &canon.terms {
            if t.oracle != ORACLE_BOUNDARY {
                continue;
            }
            if t.log_size >= 64 || t.log_size > bnd_log_n || t.point.len() != t.log_size as usize {
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            }
            let len = 1u64 << t.log_size;
            if t.offset % len != 0 {
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            }
            let Some(end) = t.offset.checked_add(len) else {
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            };
            if end > bnd_cells {
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            }
            let mut found: Option<&cv::v4::BoundarySlot> = None;
            let mut matches = 0usize;
            for s in &btab {
                let s_end = s.offset + (1u64 << s.log_size);
                if t.offset >= s.offset && end <= s_end {
                    found = Some(s);
                    matches += 1;
                }
            }
            if matches != 1 {
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            }
            let slot = found.unwrap();
            if slot.name == "msc" {
                msc_terms += 1;
            } else {
                let allowed = match kind {
                    MixedKind::HeadP312 => {
                        matches!(
                            slot.name.as_str(),
                            "logit_col_0" | "logit_col_1" | "logit_col_2" | "logit_col_3" | "logit_col_4"
                        ) || slot.name == rs_final_name
                    }
                    MixedKind::HeadP4 => slot.name == rs_final_name,
                    MixedKind::N3V7 => {
                        zkml_verifier::fasr_next::is_v7zk(stmt)
                            && (slot.name == "x0"
                                || slot.name.starts_with("rowscale_vec_")
                                || slot.name.starts_with("x0_col_")
                                || slot.name == crate::fasr_next::c2p::oend::X0_RANGE_MULT_17_NAME
                                || slot.name == crate::fasr_next::c2p::oend::X0_RANGE_MULT_20_NAME)
                    }
                };
                if !allowed {
                    return no(V4Site::Input, NAME_MSC_MIXED_SLOT);
                }
            }
        }
        if msc_terms == 0 {
            return no(V4Site::Input, NAME_MSC_MIXED_NOMASK);
        }
        clear_site();
        if msc::check_forms(std::slice::from_ref(&canon)).is_none() {
            return no(V4Site::Input, format!("linear claim form: {}", last_site()));
        }
        let e = |x: &C| -> Result<cv::gf::E, Refused> {
            let mut b = vec![0u8; 8 * C::DEGREE];
            x.write_le(&mut b);
            cv::gf::E::from_bytes(&b).ok_or_else(|| Refused { site: V4Site::Statement, why: "version 4 is GF(p^3)".into() })
        };
        let mut terms = Vec::with_capacity(canon.terms.len());
        for t in &canon.terms {
            let point = t.point.iter().map(e).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: e(&t.coef)? });
        }
        let lc = LinClaim { terms, value: e(&canon.value)? };
        if live_e1() && lc.bytes() != canon.encode() {
            return no(V4Site::Input, NAME_LIN_ENC);
        }
        self.lin_claim(lc)?;
        #[cfg(any(test, feature = "test-support"))]
        if cc80_obs::is_active() {
            let tag = match kind {
                MixedKind::HeadP312 => "mixed_head_p312",
                MixedKind::HeadP4 => "mixed_head_p4",
                MixedKind::N3V7 => "mixed_n3_v7",
            };
            cc80_obs::record_oend_lin_tag(self.lambda.lin.len() - 1, tag);
        }
        Ok(())
    }

    pub fn lambda(&self) -> &Lambda {
        &self.lambda
    }

    /// The `O_end` commitments: T1 in ascending oracle, mask last (11.4 (d)).
    /// The roots are `MR14`'s, `BR14`'s and the format-8 mask root.
    pub fn end_commitments(&self, model: (u32, u32), boundary: (u32, u32)) -> Vec<Commitment> {
        let m = self.st.mode;
        let mut cs = vec![
            Commitment { root: self.model_record().root, log_n: model.0, log_m: model.1, layer: END_LAYER_FIELD, oracle: ORACLE_MODEL, mode: m },
            Commitment { root: self.f6.boundary_root, log_n: boundary.0, log_m: boundary.1, layer: END_LAYER_FIELD, oracle: ORACLE_BOUNDARY, mode: m },
        ];
        if let (Some(root), true) = (self.f6.mask_root, is_hiding(m)) {
            let st = self.st.end_statement(model, boundary);
            let Shape { log_n, log_m, .. } = st.shapes[2];
            cs.push(Commitment { root, log_n, log_m, layer: END_LAYER_FIELD, oracle: ORACLE_END_MASK, mode: m });
        }
        cs
    }

    /// `O_end` (11.4 (f)), once, after every layer is CLOSED and the last
    /// claim on oracle 5 or 6: `C_end` from `t`'s digest, RPCS-V's T1-T11,
    /// then `t` absorbs `C_end`'s digest. `want`: the schedule's count.
    pub fn o_end<T: TChain>(&mut self, t: &mut T, p: &Params, want: Option<usize>) -> Result<(), Refused> {
        self.o_end_with(t, p, want, None, None).map(|_| ())
    }

    /// [`Self::o_end`] with the model and boundary shapes and the chain of
    /// a test door (`C_end` from `t` when `test_ch` is `None`). Returns
    /// `C_end`'s digest.
    pub fn o_end_with<T: TChain>(
        &mut self,
        t: &mut T,
        p: &Params,
        want: Option<usize>,
        test_shapes: Option<((u32, u32), (u32, u32))>,
        test_ch: Option<Blake3Chain>,
    ) -> Result<[u8; 32], Refused> {
        if test_shapes.is_some() && self.doors == Doors::Record {
            return no(V4Site::Statement, "test shapes need a test door");
        }
        self.challenge_ok()?;
        self.not_due()?;
        if self.end_done {
            return no(V4Site::Input, format!("{NAME_2ND_OPEN}: O_end"));
        }
        if !self.sched.done() {
            return order_no(NAME_NOT_CLOSED.to_string());
        }
        if let Some(n) = want {
            if n != self.lambda.len() {
                return no(V4Site::Input, format!("{NAME_COUNT_SCHED}: {} claims, schedule {n}", self.lambda.len()));
            }
        }
        let (mo, bo) = test_shapes.unwrap_or((self.model, self.boundary));
        let cs = self.end_commitments(mo, bo);
        let st = match test_shapes {
            Some(_) => Statement { params: *p, ..self.st.end_statement(mo, bo) },
            None => self.st.end_statement(mo, bo),
        };
        let mr = self.model_record();
        let est = EndStatement { st, model_root: mr.root, boundary_root: self.f6.boundary_root, weights_hidden: self.st.hiding.weights() };
        let singles: Vec<Vec<Claim>> = cs
            .iter()
            .map(|c| match c.oracle {
                ORACLE_MODEL => self.lambda.model.clone(),
                ORACLE_BOUNDARY => self.lambda.boundary.clone(),
                _ => Vec::new(),
            })
            .collect();
        self.ledger.open(&cs)?;
        eprintln!("{}", den_p10_c1b::oend_digest_line("verifier", &self.lambda.lin));
        #[cfg(any(test, feature = "test-support"))]
        let (obs_t_before, obs_oend_n, obs_oend_d) = if cc80_obs::is_active() {
            let (n, d_hex) = den_p10_c1b::ol_digest(&self.lambda.lin);
            (t.digest(), n, d_hex)
        } else {
            ([0u8; 32], 0, String::new())
        };
        let mut ch = test_ch.unwrap_or_else(|| end_chain(&t.digest(), &est.st, p, self.st.hiding.0, &self.st.sb14()));
        let w = self.f6.end_wire.clone();
        let wire_stmt = self.st.sb14().get(8).copied().unwrap_or(0);
        match self.doors {
            Doors::Record if zkml_verifier::fasr_next::is_v6zk(wire_stmt) => {
                let Some(mr14) = self.reg_mr14.as_ref() else {
                    return no(V4Site::Statement, NAME_REG_MR14_MISSING.to_string());
                };
                let reg = cv::v4::EndStatement::private_registered(est.st, mr14, est.boundary_root)?;
                #[cfg(any(test, feature = "test-support"))]
                if cc80_obs::is_active() {
                    let mut tap = cc80_obs::PrefixChainTap::new(&mut ch, END_LAYER_FIELD, &cs);
                    cv::v4::verify_end_registered(wire_stmt, &mut tap, &reg, p, &cs, &singles, &self.lambda.lin, &w)?;
                    tap.finish();
                } else {
                    cv::v4::verify_end_registered(wire_stmt, &mut ch, &reg, p, &cs, &singles, &self.lambda.lin, &w)?;
                }
                #[cfg(not(any(test, feature = "test-support")))]
                cv::v4::verify_end_registered(wire_stmt, &mut ch, &reg, p, &cs, &singles, &self.lambda.lin, &w)?;
            }
            Doors::Record => {
                #[cfg(any(test, feature = "test-support"))]
                if cc80_obs::is_active() {
                    let mut tap = cc80_obs::PrefixChainTap::new(&mut ch, END_LAYER_FIELD, &cs);
                    cv::verify_end(&mut tap, &est, p, &cs, &singles, &self.lambda.lin, &w)?;
                    tap.finish();
                } else {
                    cv::verify_end(&mut ch, &est, p, &cs, &singles, &self.lambda.lin, &w)?;
                }
                #[cfg(not(any(test, feature = "test-support")))]
                cv::verify_end(&mut ch, &est, p, &cs, &singles, &self.lambda.lin, &w)?;
            }
            #[cfg(any(test, feature = "test-support"))]
            Doors::TestShapes if zkml_verifier::fasr_next::is_v6zk(wire_stmt) => {
                let Some(mr14) = self.reg_mr14.as_ref() else {
                    return no(V4Site::Statement, NAME_REG_MR14_MISSING.to_string());
                };
                let reg = cv::v4::EndStatement::private_registered(est.st, mr14, est.boundary_root)?;
                if cc80_obs::is_active() {
                    let mut tap = cc80_obs::PrefixChainTap::new(&mut ch, END_LAYER_FIELD, &cs);
                    cv::v4::verify_end_registered_test(wire_stmt, &mut tap, &reg, p, &cs, &singles, &self.lambda.lin, &w)?;
                    tap.finish();
                } else {
                    cv::v4::verify_end_registered_test(wire_stmt, &mut ch, &reg, p, &cs, &singles, &self.lambda.lin, &w)?;
                }
            }
            #[cfg(any(test, feature = "test-support"))]
            Doors::TestShapes => {
                if cc80_obs::is_active() {
                    let mut tap = cc80_obs::PrefixChainTap::new(&mut ch, END_LAYER_FIELD, &cs);
                    cv::v4::verify_end_test(&mut tap, &est, p, &cs, &singles, &self.lambda.lin, &w)?;
                    tap.finish();
                } else {
                    cv::v4::verify_end_test(&mut ch, &est, p, &cs, &singles, &self.lambda.lin, &w)?;
                }
            }
            #[cfg(any(test, feature = "test-support"))]
            Doors::Kat => kat_doors::end(&mut ch, &est, p, &cs, &singles, &self.lambda.lin, &w)?,
        }
        let d = ch.digest();
        #[cfg(any(test, feature = "test-support"))]
        if cc80_obs::is_active() {
            cc80_obs::record_oend_final(
                est.model_root,
                est.boundary_root,
                obs_t_before,
                d,
                obs_oend_n,
                obs_oend_d,
                &cs,
                &self.lambda.model,
                &self.lambda.boundary,
                &self.lambda.lin,
            );
        }
        t.absorb_bytes(SYNC);
        t.absorb_bytes(&d);
        self.end_done = true;
        Ok(d)
    }

    /// V-M4: every layer CLOSED, no group end due, `O_end` ran once.
    pub fn done(&self) -> Result<(), Refused> {
        self.homes_done()?;
        self.done_order()
    }

    /// V-M4 without the class A home conjunct (the order part of [`Self::done`]).
    fn done_order(&self) -> Result<(), Refused> {
        self.not_due()?;
        if !self.sched.done() {
            return order_no(NAME_NOT_CLOSED.to_string());
        }
        if !self.end_done {
            return order_no("the proof ended before O_end".to_string());
        }
        Ok(())
    }
}

impl V4Verifier {

    fn homes_done(&self) -> Result<(), Refused> {
        use crate::resident::reduce::masked_port as mp;
        let byte = self.st.sb14().get(SB14_STMT_AT).copied().unwrap_or(0);
        if !zkml_verifier::fasr_next::is_v6zk(byte) {
            return Ok(());
        }
        match &self.home_scope {
            Some(s) if mp::class_a_homes_cover(s, self.st.layers()) => Ok(()),
            _ => no(V4Site::Statement, mp::NAME_VF_HOME),
        }
    }
}

/// D-a (C3): the Den check engaged, every `av_mm` unit of the public layer homed once, by
/// distinct heads (`n` from `check_av_den_home`, `homed` the entries it read).
pub(crate) fn av_den_full(n: Option<usize>, homed: usize) -> bool {
    let units = crate::resident::reduce::masked_port::port_units().iter().filter(|u| **u == "av_mm").count();
    matches!(n, Some(k) if k > 0 && k == homed && k == units)
}

/// The site of the last `fasr_next` refusal (named in test builds only).
fn last_site() -> String {
    #[cfg(any(test, feature = "test-support"))]
    {
        format!("{:?}", crate::fasr_next::site::last_reject())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        "msc::check_forms".to_string()
    }
}

fn clear_site() {
    #[cfg(any(test, feature = "test-support"))]
    crate::fasr_next::site::clear_reject();
}

/// A version-4 opening is mode 0 or 7: modes 1 and 3 by name (11.1).
#[cfg(any(test, feature = "test-support"))]
fn v4_modes(st: &Statement) -> Result<(), Refused> {
    match st.mode {
        1 | 3 => cv::check_layer_v4(st).map_err(Refused::from),
        _ => Ok(()),
    }
}

/// RPCS's KAT `Params` (no statement door): the test build's doors.
#[cfg(test)]
mod kat_doors {
    use super::*;

    pub fn layer<C: FsChain>(ch: &mut C, st: &Statement, p: &Params, cs: &[Commitment], cl: &[Vec<Claim>], w: &[u8]) -> Result<(), Refusal> {
        cv::verify::verify_rec(ch, st, p, cs, cl, w, None)
    }

    pub fn prefix<C: FsChain>(ch: &mut C, st: &Statement, p: &Params, cs: &[Commitment], cl: &[Vec<Claim>], w: &[u8]) -> Result<DeferRecord, Refusal> {
        cv::v4::verify_prefix_rec(ch, st, p, cs, cl, w)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn end<C: FsChain>(ch: &mut C, est: &EndStatement, p: &Params, cs: &[Commitment], s: &[Vec<Claim>], lin: &[LinClaim], w: &[u8]) -> Result<(), Refusal> {
        cv::v4::verify_end_rec(ch, est, p, cs, s, lin, w, None)
    }
}

/// Outside `cargo test` the KAT door refuses (its doors are test-only).
#[cfg(all(feature = "test-support", not(test)))]
mod kat_doors {
    use super::*;

    fn none<T>() -> Result<T, Refusal> {
        Err(Refusal { site: cv::Site::Statement, why: "the KAT door runs in test builds only".into() })
    }

    pub fn layer<C: FsChain>(_: &mut C, _: &Statement, _: &Params, _: &[Commitment], _: &[Vec<Claim>], _: &[u8]) -> Result<(), Refusal> {
        none()
    }

    pub fn prefix<C: FsChain>(_: &mut C, _: &Statement, _: &Params, _: &[Commitment], _: &[Vec<Claim>], _: &[u8]) -> Result<DeferRecord, Refusal> {
        none()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn end<C: FsChain>(_: &mut C, _: &EndStatement, _: &Params, _: &[Commitment], _: &[Vec<Claim>], _: &[LinClaim], _: &[u8]) -> Result<(), Refusal> {
        none()
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod kill {
    use std::cell::Cell;
    thread_local! {
        /// The cross-author E1 check off (kill tests only).
        pub static E1_OFF: Cell<bool> = const { Cell::new(false) };
        /// The E-19 SiLU-field refusal off (kill tests only; in-process harnesses).
        pub static E19_OFF: Cell<bool> = const { Cell::new(false) };
        /// The PT-64 refusal of `n_g > 1` at a masked statement off (kill tests only).
        pub static NG_MASKED_OFF: Cell<bool> = const { Cell::new(false) };
    }
}

fn live_e1() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        !kill::E1_OFF.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    true
}

// ---- the file route (zkml_verify_file at statement version 4)

/// Decode the port part of a version-4 file: the masked-port switch is set from the
/// statement byte first, because the decode reads the tails and runs before `absorb_sb14`.
pub fn open_decode(
    path: &str,
    stmt_byte: u8,
    end: u64,
) -> std::io::Result<(zkml_verifier::sound_inference::SoundInferenceStatement, crate::proof_wire::StreamedProof)> {
    crate::resident::reduce::masked_port::set_statement_byte(stmt_byte);
    crate::proof_wire::open_proof_file_bounded(path, Some(end))
}

/// Open a version-4 file for the port body: the section is read and the
/// statement screened and parsed (V-M1) before any event, every refusal by
/// name and never a panic. On success the section entries are installed for
/// the port's layer state and the [`V4Verifier`] is installed as the body
/// driver ([`crate::skel::v4drv`]); the caller then runs the port body, which
/// ends in `O_end`. `pins` are the auditor's (the expectation's `V4Pins`).
pub fn open_v4(
    path: &str,
    sv: &StatementVersion,
    design: Option<LayerDesign>,
    pins: Option<&zkml_verifier::expectation::V4Pins>,
    doors: Doors,
) -> Result<(zkml_verifier::sound_inference::SoundInferenceStatement, crate::proof_wire::StreamedProof), Refused> {
    // The decoder key is SB14[8] = the adopted version, set before any decode.
    crate::resident::reduce::masked_port::set_statement_byte(sv.stmt_version);
    // base_version(0xF4 and 0xF5) is 4: refuse DEV by name before any version-keyed use.
    if let Some(name) = zkml_verifier::fasr_next::dev_refusal(sv.stmt_version) {
        return no(V4Site::Statement, name);
    }
    let io = |e: std::io::Error| Refused { site: V4Site::Shape, why: format!("undecodable: {e}") };
    let (sec, end) = crate::skel::read_section_file(path).map_err(io)?;
    let (stmt, sp) = open_decode(path, sv.stmt_version, end).map_err(io)?;
    let shape = |n: usize| u32::try_from(n).ok();
    let (Some(s_vars), Some(l)) = (shape(stmt.dims.n_s_vars), shape(stmt.layers.len())) else {
        return no(V4Site::Shape, "statement shape out of range");
    };
    if s_vars >= 32 {
        return no(V4Site::Shape, "statement shape out of range");
    }
    if zkml_verifier::fasr_next::base_version(sv.stmt_version) >= STMT_V14 {
        refuse_v4_silu_fields(&stmt)?;
    }
    let Some(pins) = pins else {
        return no(V4Site::Statement, NAME_NO_V4_PINS);
    };
    let hiding = stmt.hiding;

    #[cfg(any(test, feature = "test-support"))]
    let doors = if doors == Doors::TestShapes && s_vars == 12 { Doors::Record } else { doors };
    dev_door(hiding.weights(), pins.mode, doors, sv.stmt_version)?;
    f5_private_mode(hiding.weights(), pins.mode, sv.stmt_version)?;
    if hiding.weights() && stmt.response.len() != 1 {
        return no(V4Site::Statement, NAME_R_NOT_1);
    }
    let mode = if hiding.weights() { MODE_H1K3E } else { MODE_OPEN };
    let open = mode == MODE_OPEN;
    let st = V4Stmt {
        sv: sv.clone(),
        design,
        shape: (1, 1u32 << s_vars, l),
        mode,
        hiding,
        token_ids: stmt.token_ids.is_some(),
        model_root: open.then_some(pins.model.root),
        boundary_root: open.then_some(pins.boundary.root),
        pins: Some(pins.clone()),
    };
    let mut v = V4Verifier::new(st, &sec, doors)?;
    crate::skel::full::check_layer_count(v.f6.entries.len(), stmt.layers.len())
        .map_err(|w| Refused { site: V4Site::Shape, why: w })?;
    crate::skel::full::install_sections(v.take_entries());
    let t39b = v.take_t39b_wires();
    if !t39b.is_empty() {
        crate::skel::full::install_t39b_wires(t39b).map_err(|w| Refused { site: V4Site::Shape, why: w })?;
    }
    crate::skel::v4drv::install(v);
    Ok((stmt, sp))
}

/// Pins or file policy: a private-weights file is refused under the doors of
/// record, before any event, unless a DEV build reads a Part F DEV byte.
pub fn dev_door(file_private: bool, pin_mode: u8, doors: Doors, stmt: u8) -> Result<(), Refused> {
    let dev = zkml_verifier::fasr_next::DEV_BUILD && zkml_verifier::fasr_next::is_part_f(stmt);
    if (file_private || pin_mode == MODE_H1K3E) && doors == Doors::Record && !dev {
        return no(V4Site::Statement, NAME_PRIVATE_DEV);
    }
    Ok(())
}

pub fn f5_private_mode(file_private: bool, pin_mode: u8, stmt: u8) -> Result<(), Refused> {
    if stmt == zkml_verifier::fasr_next::STMT_DEV_C1B && (!file_private || pin_mode == MODE_OPEN) {
        return no(V4Site::Statement, NAME_F5_PRIVATE_MODE0);
    }
    Ok(())
}

pub fn preflight_v4(
    path: &str,
    sv: &StatementVersion,
    design: Option<LayerDesign>,
    pins: Option<&zkml_verifier::expectation::V4Pins>,
) -> Result<(), Refused> {
    open_v4(path, sv, design, pins, Doors::Record).map(|_| {
        crate::skel::v4drv::take();
    })
}

pub mod mlph;
pub mod masked_arm;
pub mod msc_ds;
pub mod head_a;
pub mod c1b_oend;
pub mod rsl_c1b;
pub mod rtie_c1b;
pub mod classc_c1b;
pub mod head_p312_c1b;
pub mod head_p4_c1b;
pub mod head_argmax_lc;
pub mod n3_oend_c1b;
pub mod classa_p7_c1b;
pub mod den_p10_c1b;
pub mod v6_handoff;
#[cfg(any(test, feature = "test-support"))]
#[path = "v4v/cc80_obs_tests.rs"]
pub mod cc80_obs;
mod f6_v6_dispatch;
