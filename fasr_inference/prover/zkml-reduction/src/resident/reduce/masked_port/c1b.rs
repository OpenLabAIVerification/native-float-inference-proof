use super::{statement_byte, VF_AT_C1A, VF_C_AT_C1A};
use std::cell::Cell;
#[cfg(any(test, feature = "test-support"))]
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClearPart {
    /// 1: the logit-row batch (`logit_row_batch`).
    LogitRowBatch = 1,
    /// 2: the row-scale batch (`rowscale_batch`).
    RowscaleBatch,
    /// 3: the head tie sum-check (`tie`, `logits_final`).
    HeadTie,
    /// 4: the head norm sum-check (`norm`, `u_final`, `x_final_final`).
    HeadNorm,
    /// 5: the row scales in clear, committed-scale link off (CC-47).
    RowscaleLinkOff,
    /// 6: the `av_mm` class A final.
    AvFinal,
    /// 7: the other 8 class A finals.
    VfinalA,
    /// 8: the class C finals.
    ClassC,
    /// 9: the range tie clear value (`w_at`).
    RangeTie,
    /// 10: the exp split (`hp.split`).
    ExpSplit,
    /// 11: the range multiplicity (`m_at`).
    RangeMult,
    /// 12: the head `rowscale_out`.
    RowscaleOutHead,
    /// 13: the weight DS activation final `c`.
    WdsActFinal,
}

impl ClearPart {
    /// All 13 parts, in part order.
    pub const ALL: [ClearPart; 13] = [
        ClearPart::LogitRowBatch,
        ClearPart::RowscaleBatch,
        ClearPart::HeadTie,
        ClearPart::HeadNorm,
        ClearPart::RowscaleLinkOff,
        ClearPart::AvFinal,
        ClearPart::VfinalA,
        ClearPart::ClassC,
        ClearPart::RangeTie,
        ClearPart::ExpSplit,
        ClearPart::RangeMult,
        ClearPart::RowscaleOutHead,
        ClearPart::WdsActFinal,
    ];

    /// The part number, 1 to 13.
    pub fn number(self) -> usize {
        self as usize
    }

    /// The refusal name of the part at 0xF5 when it is off [`CLEAR_AT_C1B`].
    pub fn name(self) -> &'static str {
        NAME_C1B_PART[self.number() - 1]
    }
}

/// E-33 ADD r3 A3 / RTIE r6 N1: the signed name of a clear range tie value (part 9). Part 9 carries
/// it inside its refusal name (`NAME_C1B_PART`), so a refusal of the part reads as the spec name.
pub const NAME_RS_RANGE_TIE_CLEAR: &str = "row scales: range tie clear";

/// RTIE r6 N10: the signed name of a sent range multiplicity `m_at` (part 11); same rule.
pub const NAME_RS_RANGE_MULT_SENT: &str = "row scales: range multiplicity sent";

/// The refusal name of each part, in part order (unique, each carries its part number).
pub const NAME_C1B_PART: [&str; 13] = [
    "C1b clear part 1 logit_row_batch not on CLEAR_AT_C1B",
    "C1b clear part 2 rowscale_batch not on CLEAR_AT_C1B",
    "C1b clear part 3 head tie not on CLEAR_AT_C1B",
    "C1b clear part 4 head norm not on CLEAR_AT_C1B",
    "C1b clear part 5 row scales in clear (link off) not on CLEAR_AT_C1B",
    "C1b clear part 6 av_mm final not on CLEAR_AT_C1B",
    "C1b clear part 7 class A finals not on CLEAR_AT_C1B",
    "C1b clear part 8 class C finals not on CLEAR_AT_C1B",
    "C1b clear part 9 range tie (row scales: range tie clear) not on CLEAR_AT_C1B",
    "C1b clear part 10 exp split not on CLEAR_AT_C1B",
    "C1b clear part 11 range multiplicity (row scales: range multiplicity sent) not on CLEAR_AT_C1B",
    "C1b clear part 12 head rowscale_out not on CLEAR_AT_C1B",
    "C1b clear part 13 weight DS activation final not on CLEAR_AT_C1B",
];

/// The C1b clear list. Z2-A1 started it as all 13 parts. Z2-B (head form A, E-32) removes
/// parts 1 and 2, L1a removes part 5, L2b removes part 8, Wave A P9/P11 removes parts 9 and 11,
/// and Wave A P3/P12/P4 removes parts 3, 12, and 4 (masked head tie, rowscale_out, and head norm
/// closed at O_end). Read only at 0xF5.
pub const CLEAR_AT_C1B: [ClearPart; 4] = [
    ClearPart::AvFinal,
    ClearPart::VfinalA,
    ClearPart::ExpSplit,
    ClearPart::WdsActFinal,
];

pub fn clear_at_byte(stmt: u8) -> &'static [ClearPart] {
    if zkml_verifier::fasr_next::is_c1b(stmt) {
        &CLEAR_AT_C1B
    } else {
        &[]
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static LIST_TEST: RefCell<Option<Vec<ClearPart>>> = const { RefCell::new(None) };
    static IGNORE_LIST_TEST: Cell<bool> = const { Cell::new(false) };
}
thread_local! {
    static LAST: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// The list in force at 0xF5: [`CLEAR_AT_C1B`], or a test's shorter list. Never read at 0xF6
/// (see [`c1b_list_at`]).
pub fn c1b_list() -> Vec<ClearPart> {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = LIST_TEST.with(|c| c.borrow().clone()) {
        return v;
    }
    CLEAR_AT_C1B.to_vec()
}

/// The list in force at statement byte `stmt`: [`c1b_list`] at 0xF5, the empty list at every other
/// byte. At 0xF6 it is empty whatever a test installed (no test-only list reopens a clear part).
pub fn c1b_list_at(stmt: u8) -> Vec<ClearPart> {
    if zkml_verifier::fasr_next::is_c1b(stmt) {
        c1b_list()
    } else {
        clear_at_byte(stmt).to_vec()
    }
}

/// CC-24 (P-PROOF-220 form, Z10 tail): the refusal name of a nonempty cast exception list at 0xF6.
/// `LeanCastProof.exceptions` are flat element indices into a committed vector of weight-dependent
/// data (`committed_cast_lean.rs`), so no list may be admitted at the full-ZK byte.
pub const NAME_CC24_EXCEPTIONS: &str = "cast exception list not empty at version 6 (weight-dependent indices)";

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CC24_GATE_OFF: Cell<bool> = const { Cell::new(false) };
}

/// Gate of a cast exception list of `n` entries at statement byte `stmt`: exact 0xF6 only
/// ([`zkml_verifier::fasr_next::is_v6zk`]); every other byte is untouched (0x04, 0xF4 and 0xF5 keep
/// their rows). The list is refused for any `n > 0`, whatever the alphabet, by [`NAME_CC24_EXCEPTIONS`].
pub fn cast_exceptions_gate_byte(stmt: u8, n: usize) -> Result<(), &'static str> {
    #[cfg(any(test, feature = "test-support"))]
    if CC24_GATE_OFF.with(|c| c.get()) {
        return Ok(());
    }
    if n == 0 || !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    LAST.with(|c| c.set(Some(NAME_CC24_EXCEPTIONS)));
    Err(NAME_CC24_EXCEPTIONS)
}

/// [`cast_exceptions_gate_byte`] at the thread's statement byte (the byte `set_statement_byte`
/// adopted). The production caller is `committed_cast_lean::verify_lean_cast`.
pub fn cast_exceptions_gate(n: usize) -> Result<(), &'static str> {
    cast_exceptions_gate_byte(statement_byte(), n)
}

/// Test mutant: the CC-24 gate off while the guard lives.
#[cfg(any(test, feature = "test-support"))]
pub struct Cc24GateOff(());

#[cfg(any(test, feature = "test-support"))]
impl Cc24GateOff {
    pub fn new() -> Self {
        CC24_GATE_OFF.with(|c| c.set(true));
        Cc24GateOff(())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Default for Cc24GateOff {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for Cc24GateOff {
    fn drop(&mut self) {
        CC24_GATE_OFF.with(|c| c.set(false));
    }
}

/// Is `part` on the list in force at 0xF5? (A test mutant may ignore the list.) Callers keyed on
/// `is_c1b` use this; the byte-keyed form is [`c1b_listed_at`].
pub fn c1b_listed(part: ClearPart) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if IGNORE_LIST_TEST.with(|c| c.get()) {
        return true;
    }
    c1b_list().contains(&part)
}

/// Is `part` on the list in force at statement byte `stmt`? At 0xF6 never, not even under the
/// list-ignoring test mutant: the 0xF6 list is empty by construction.
pub fn c1b_listed_at(stmt: u8, part: ClearPart) -> bool {
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        return false;
    }
    if zkml_verifier::fasr_next::is_c1b(stmt) {
        return c1b_listed(part);
    }
    false
}

/// Gate of a clear form of `part` at statement byte `stmt`: runs on the C1b family (0xF5 and
/// 0xF6), inert at every other byte (0xF4 and 0x04 included); there the part must be on the list
/// of that byte ([`clear_at_byte`]), else its name is the refusal (and the last one kept). At 0xF6
/// every part is refused: the list is empty.
pub fn c1b_gate_byte(stmt: u8, part: ClearPart) -> Result<(), &'static str> {
    if !zkml_verifier::fasr_next::c1b_family(stmt) || c1b_listed_at(stmt, part) {
        return Ok(());
    }
    let n = part.name();
    LAST.with(|c| c.set(Some(n)));
    Err(n)
}

/// [`c1b_gate_byte`] at the thread's statement byte (the byte `set_statement_byte` adopted).
pub fn c1b_gate(part: ClearPart) -> Result<(), &'static str> {
    c1b_gate_byte(statement_byte(), part)
}

/// [`c1b_gate`] for a verifier body that returns `Option`: `false` after the refusal line.
pub fn c1b_check(part: ClearPart, at: &str) -> bool {
    match c1b_gate(part) {
        Ok(()) => true,
        Err(name) => {
            eprintln!("[V4] REFUSED {name} ({at})");
            // keep the name in the version-4 driver when one runs (no-op otherwise)
            let _ = crate::skel::v4port::named::<()>(name);
            false
        }
    }
}

/// [`c1b_gate`] as the refusal of a verifier that returns `Refused`.
pub fn c1b_refused(part: ClearPart) -> Result<(), crate::skel::v4v::Refused> {
    c1b_refused_byte(statement_byte(), part)
}

/// [`c1b_refused`] at an explicit statement byte (a caller that holds SB14).
pub fn c1b_refused_byte(stmt: u8, part: ClearPart) -> Result<(), crate::skel::v4v::Refused> {
    c1b_gate_byte(stmt, part).map_err(|n| crate::skel::v4v::Refused { site: crate::skel::v4v::V4Site::Statement, why: n.to_string() })
}

/// The name of the last C1b refusal on this thread, cleared by the read.
pub fn take_c1b_refusal() -> Option<&'static str> {
    LAST.with(|c| c.take())
}

/// The part of a clear batch site (`CLEAR_AT_C1A` sites): parts 1 and 2.
pub fn part_of_clear_site(site: &str) -> Option<ClearPart> {
    match site {
        "logit_row_batch" => Some(ClearPart::LogitRowBatch),
        "rowscale_batch" => Some(ClearPart::RowscaleBatch),
        _ => None,
    }
}

/// The part of a clear final (call `site`, `kind`, `atom`): class C (8) when on `VF_C_AT_C1A`,
/// else `av_mm` (6) or another class A kind (7) when on `VF_AT_C1A`.
pub fn vf_part(site: &str, kind: &str, atom: usize) -> Option<ClearPart> {
    let on = |l: &[(&str, &str, usize, usize)]| l.iter().any(|&(s, k, a, _)| s == site && k == kind && a == atom);
    if on(&VF_C_AT_C1A) {
        Some(ClearPart::ClassC)
    } else if on(&VF_AT_C1A) {
        Some(if site == "av_mm" { ClearPart::AvFinal } else { ClearPart::VfinalA })
    } else {
        None
    }
}

/// Test hook: while alive, the list in force is [`CLEAR_AT_C1B`] without `parts`.
#[cfg(any(test, feature = "test-support"))]
pub struct C1bListGuard(Option<Vec<ClearPart>>);

#[cfg(any(test, feature = "test-support"))]
impl C1bListGuard {

    pub fn without(parts: &[ClearPart]) -> Self {
        Self::exactly(&ClearPart::ALL.iter().copied().filter(|p| !parts.contains(p)).collect::<Vec<_>>())
    }

    /// Exactly `parts` as the list in force (a test of the list of record uses
    /// [`CLEAR_AT_C1B`] itself, or no guard).
    pub fn exactly(parts: &[ClearPart]) -> Self {
        let prev = LIST_TEST.with(|c| c.borrow_mut().replace(parts.to_vec()));
        let _ = take_c1b_refusal();
        C1bListGuard(prev)
    }

    /// The list-ignoring mutant: every part reads as listed, whatever the list holds.
    pub fn ignoring_list(parts: &[ClearPart]) -> (Self, IgnoreGuard) {
        let g = Self::without(parts);
        IGNORE_LIST_TEST.with(|c| c.set(true));
        (g, IgnoreGuard(()))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for C1bListGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        LIST_TEST.with(|c| *c.borrow_mut() = prev);
    }
}

/// Ends the list-ignoring mutant.
#[cfg(any(test, feature = "test-support"))]
pub struct IgnoreGuard(());

#[cfg(any(test, feature = "test-support"))]
impl Drop for IgnoreGuard {
    fn drop(&mut self) {
        IGNORE_LIST_TEST.with(|c| c.set(false));
    }
}

/// T38-5 / W5 M-L7: H-7 per-slot evaluation budget descriptor on a `0xF6` layer slot:
/// `k * (m_s + n_s * sum_{i in D_s} d_i) < 2^n_s` (`cast_exact::SlotBudget::ok`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V6SlotH7 {
    pub slot_id: &'static str,
    pub k: usize,
    pub n_s: usize,
    pub m_s: usize,
    pub sum_deg: usize,
}

impl V6SlotH7 {
    /// True iff `k * (m_s + n_s * sum_deg) < 2^n_s` without overflow.
    pub fn ok(&self) -> bool {
        if self.n_s >= 127 || self.k == 0 {
            return false;
        }
        let lhs = (self.k as u128)
            .checked_mul(
                (self.m_s as u128).saturating_add((self.n_s as u128).saturating_mul(self.sum_deg as u128)),
            );
        lhs.is_some_and(|v| v < (1u128 << self.n_s))
    }
}

/// T38-5: `0xF6` Den/E3/W6 claims ride per-layer `run_layer_lin` and own 0 bands in `OEND_C1B_UNIFIED`.
pub const V6_OEND_DEN_WANT2_DELTA: usize = 0;

/// T38-5: H-7 per-slot evaluation budget ceiling (`D_s = 4096`) for a `0xF6` Den/E3/W6 layer.
pub const V6_LAYER_H7_MAX_CLAIMS: usize = 4_096;

/// Refusal name when a `0xF6` layer exceeds the H-7 per-slot evaluation budget ceiling.
pub const NAME_V6_H7_BUDGET: &str = "0xF6 layer Den/E3/W6 functional count exceeds H-7 budget";

/// Refusal name when a `0xF6` layer reports a non-zero `O_end` `want.2` delta for layer-opened Den claims.
pub const NAME_V6_WANT2_DELTA: &str = "0xF6 Den/E3/W6 claims must have 0 O_end want.2 delta";

/// Refusal name when a `0xF6` proof admits any clear part on `clear_at_byte`.
pub const NAME_V6_CLEAR_LIST_NONEMPTY: &str = "0xF6 clear part list must be empty";

/// Number of clear parts admitted at statement byte `stmt` (`0` at `0xF6`, `4` at `0xF5`).
pub fn v6_clear_parts_count(stmt: u8) -> usize {
    clear_at_byte(stmt).len()
}

/// `O_end` `want.2` claim-count delta contributed by per-layer `0xF6` Den/E3/W6 closings,
/// derived from the `OEND_C1B_UNIFIED` owner table (0 bands owned by `den` -> `0`).
pub fn v6_oend_want2_delta(stmt: u8) -> usize {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return 0;
    }
    crate::skel::mask_slot::OEND_C1B_UNIFIED
        .iter()
        .filter(|o| o.name == "den")
        .count()
}

/// W5 M-L7: enforce real H-7 `k * (m_s + n_s * sum_i d_i) < 2^n_s` on every `0xF6` layer slot.
/// Strictly inert at all 255 bytes other than exact `0xF6`.
pub fn check_v6_layer_slot_h7(stmt: u8, slots: &[V6SlotH7]) -> Result<(), &'static str> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    if slots.is_empty() || slots.iter().any(|s| !s.ok()) {
        LAST.with(|c| c.set(Some(NAME_V6_H7_BUDGET)));
        return Err(NAME_V6_H7_BUDGET);
    }
    Ok(())
}

/// T38-5 / W5 M-L7 H-7 and `want.2` table check at exact `0xF6` (strictly inert at all other 255 bytes).
/// Verifies 0 clear parts, per-layer Den/E3/W6 functional count within H-7 budget, and `want.2` delta
/// matching the `OEND_C1B_UNIFIED` table.
pub fn check_v6_layer_h7_and_want2(
    stmt: u8,
    layer_den_claims: usize,
    want2_delta: usize,
) -> Result<(), &'static str> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    if !clear_at_byte(stmt).is_empty() {
        LAST.with(|c| c.set(Some(NAME_V6_CLEAR_LIST_NONEMPTY)));
        return Err(NAME_V6_CLEAR_LIST_NONEMPTY);
    }
    if layer_den_claims == 0 || layer_den_claims > V6_LAYER_H7_MAX_CLAIMS {
        LAST.with(|c| c.set(Some(NAME_V6_H7_BUDGET)));
        return Err(NAME_V6_H7_BUDGET);
    }
    let want = v6_oend_want2_delta(stmt);
    if want2_delta != want {
        LAST.with(|c| c.set(Some(NAME_V6_WANT2_DELTA)));
        return Err(NAME_V6_WANT2_DELTA);
    }
    Ok(())
}
