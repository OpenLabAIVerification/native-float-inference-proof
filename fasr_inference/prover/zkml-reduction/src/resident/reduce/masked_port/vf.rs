//! Clear class A and C final lists, gates and layer checks (pure move from `masked_port.rs`
//! in the S0 seam).

use super::super::E;
#[cfg(test)]
use super::{B_PER_LAYER_TEST, EDGES_TEST};
use super::classc_c1b::{classc_masked, classc_masked_at};
use super::{c1b_gate, c1b_gate_byte, port_units, statement, statement_byte, vf_part, ClearPart, Closing, CLOSINGS};
use crate::class_a_v6 as cav;
use crate::skel::v4v::{Refused, V4Site};
use crate::transcript::Transcript;
#[cfg(test)]
use ark_ff::One;
#[cfg(test)]
use std::cell::Cell;

/// C1a clear class A finals (M-X85, M-X86, M-X91): (call site, kind, final, units per layer).
/// The list is closed: 85 clear finals per layer, each folded into its unit's sigma claim.
pub const VF_AT_C1A: [(&str, &str, usize, usize); 9] = [
    ("av_mm", "mm", 0, 32),
    ("q_join", "batch", 0, 32),
    ("k_batch", "batch", 0, 8),
    ("v_batch", "batch", 0, 8),
    ("n1_batch", "batch", 0, 1),
    ("normed_batch", "batch", 0, 1),
    ("swiglu", "hadamard", 0, 1),
    ("x2_batch", "batch", 0, 1),
    ("x_batch", "batch", 0, 1),
];
pub const VF_PER_LAYER: usize = 85;

pub const VF_C_AT_C1A: [(&str, &str, usize, usize); 3] = [
    ("q_rope", "rope", 0, 32),
    ("k_rope", "rope", 0, 8),
    ("swiglu", "hadamard", 1, 1),
];
pub const VF_C_PER_LAYER: usize = 41;
/// All clear finals of a layer at C1a: 85 class A + 41 class C, of 417 finals.
pub const VF_ALL_PER_LAYER: usize = VF_PER_LAYER + VF_C_PER_LAYER;
pub const FINALS_PER_LAYER: usize = 417;
pub const NAME_VF_BYTE: &str = "clear class A or C final outside the DEV statement byte";
pub const NAME_VF_SITE: &str = "clear final at a site not in the C1a class A or C list";
pub const NAME_VF_COUNT: &str = "C1a clear class A and C final list of the layer";
pub const NAME_VF_BOUND: &str = "C1a clear final also bound as a form (b) input";
pub const NAME_VF_FOLD: &str = "C1a folded clear final cell not in exactly 1 term";

pub const NAME_VF_HOME: &str = "class A finals of the layer have no checked home at version 6";

pub fn p7_masked_at(stmt: u8) -> bool {
    zkml_verifier::fasr_next::is_c1b(stmt) && !super::c1b_listed(ClearPart::VfinalA)
}
/// [`p7_masked_at`] at the byte in force: the verifier's switch, else the prover's adopted byte.
pub fn p7_masked() -> bool {
    let b = if statement() { Some(statement_byte()) } else { crate::skel::sb13().and_then(|s| s.get(8).copied()) };
    b.is_some_and(p7_masked_at)
}
/// The key of the unified part 7 helper (`class_a_v6::contribution` and its checks): part 7 masked at
/// 0xF5, and the exact byte 0xF6.
pub fn p7_unified_at(stmt: u8) -> bool {
    p7_masked_at(stmt) || zkml_verifier::fasr_next::is_v6zk(stmt)
}
/// [`p7_unified_at`] at the byte in force, for the verifier and for the prover alike: the verifier's
/// switch (`set_statement_byte`) or the prover's adopted byte. One key for both halves (0xF5 with part 7
/// off the list, and 0xF6).
pub fn p7_unified() -> bool {
    p7_masked() || v6zk_in_force()
}
/// Is final `atom` of the unit named `unit` a part 7 final that is masked and homed at the byte in force?
/// Keyed on the unit name of the public layer (the 8 non-`av_mm` class A kinds, final 0), never on the kind.
pub fn p7_homed_unit(unit: &str, atom: usize) -> bool {
    atom == 0 && cav::class_a_code_ty(unit).is_some() && p7_unified()
}
/// A part 7 final that is masked and homed: final `atom` of the `kind` unit at public `place`. Its
/// scalar claim is not a Z-L7 claim: its home is read by the producer closing (R-A1, `p7_settle`), so
/// each mask scalar has 1 reader (MC-8).
pub fn p7_homed_at(place: usize, kind: &str, atom: usize) -> bool {
    p7_unified() && vf_units().get(place).is_some_and(|&u| p7_homed_unit(u, atom) && super::verifier_site(u) == kind)
}
/// Layer-local scalar index `q` of every part 7 home of the public layer, ascending (53 when part 7 is
/// masked, none otherwise). The same numbering as `classc_c1b::homed_qs`.
pub fn p7_homed_qs() -> Vec<u64> {
    if !p7_unified() {
        return Vec::new();
    }
    let mut q = 0u64;
    let mut out = Vec::new();
    for (place, kind) in super::formb_layer().0.into_iter().enumerate() {
        let n = if matches!(kind, "mm" | "hadamard") { 2 } else { 1 };
        for a in 0..n {
            if p7_homed_at(place, kind, a) {
                out.push(q);
            }
            q += 1;
        }
    }
    out
}

pub fn av_den_homed_at(place: usize, kind: &str, atom: usize) -> bool {
    v6zk_in_force() && kind == "mm" && atom == 0 && super::port_units().get(place) == Some(&"av_mm")
}
/// Layer-local scalar index `q` of every `av_mm` final 0 homed at its Den slot, ascending (32 at
/// exactly 0xF6, none otherwise). The numbering of [`p7_homed_qs`].
pub fn av_den_homed_qs() -> Vec<u64> {
    if !v6zk_in_force() {
        return Vec::new();
    }
    let mut q = 0u64;
    let mut out = Vec::new();
    for (place, kind) in super::formb_layer().0.into_iter().enumerate() {
        let n = if matches!(kind, "mm" | "hadamard") { 2 } else { 1 };
        for a in 0..n {
            if av_den_homed_at(place, kind, a) {
                out.push(q);
            }
            q += 1;
        }
    }
    out
}

/// Verifier-derived inputs of one masked part 7 producer closing `(layer, ty)` (CX-4, R-A1).
/// Every field comes from the verifier's own X7 IP DS transcript and start-claim weights, never
/// from a prover-chosen claim: `eps_p`, `k_p`, `beta` feed `cav::unified_closing_terms`,
/// `base_terms` are the non-scalar round-block terms of the closing on oracle 1, and `value` is
/// the verifier-derived closing value `sigma = v - eps_P * phi`.
#[derive(Clone, Debug)]
pub struct P7Producer {
    pub eps_p: cav::E,
    pub k_p: usize,
    pub beta: Vec<cav::E>,
    pub base_terms: Vec<crate::fasr_next::msc::LinTerm<cav::E>>,
    pub value: cav::E,
}

/// Verifier-built expected producer closing for one `(layer, ty)`, matched verbatim in `d`.
#[derive(Clone, Debug)]
pub struct P7ExpectedProducer {
    pub ty: cav::CodeTy,
    pub claim_bytes: Vec<u8>,
    pub offset_bytes: Vec<Vec<u8>>,
    pub offset_cells: Vec<u64>,
    pub extra_cells: Vec<u64>,
    pub block_cells: Vec<u64>,
    pub places: Vec<(cav::Home, u64)>,
    pub has_next: bool,
}

#[derive(Clone, Debug)]
struct P7X7Pending {
    first_round: u64,
    point: Vec<cav::E>,
    eps_p: cav::E,
    k_p: usize,
    beta: Vec<cav::E>,
    value: cav::E,
    down_place: Option<usize>,
    /// `E1` (S4-01, S4-05): staged `O_l` receivers this X7 IP DS reads, with their start-claim weight `beta`.
    s4_rcv: Vec<(crate::fasr_next::rld::S4Recv, E)>,
    /// Exact `0xF6` T39b: the `L`/`H` receiver `R-S` terms and the B1 `R-E5` column terms (attached once).
    t39b: Option<(Vec<crate::fasr_next::msc::LinTerm<cav::E>>, Vec<crate::fasr_next::msc::LinTerm<cav::E>>)>,
    /// IP-FINALS F-a (exact 0xF6): the `6 n` Y column terms on oracle 2 (attached once).
    y_cols: Option<Vec<crate::fasr_next::msc::LinTerm<cav::E>>>,
}

#[derive(Clone, Debug)]
struct P7VerifiedProducer {
    places: Vec<(cav::Home, u64)>,
    has_next: bool,
}

/// The part 7 record of the proof in flight on this thread (layer numbers, public kappas, public
/// scalar groups: no Secret value). Dropped by every `set_statement_byte` (a new statement, a new proof).
#[derive(Default)]
struct P7Book {
    contrib: std::collections::BTreeMap<u32, cav::LayerContrib>,
    taken: std::collections::BTreeSet<(u32, cav::CodeTy)>,
    x0: Option<cav::X0Claim>,
    /// Verifier-derived producer closing inputs `(layer, ty) -> P7Producer`.
    producers: std::collections::BTreeMap<(u32, cav::CodeTy), P7Producer>,
    /// Production X7 IP DS producer closings `(layer, ty) -> P7X7Pending` (materialized with `log_n`).
    x7_producers: std::collections::BTreeMap<(u32, cav::CodeTy), P7X7Pending>,
    /// Producer closings matched verbatim in layer `l`'s claim list `d` by `bind_final_scalar_claims`.
    verified: std::collections::BTreeMap<(u32, cav::CodeTy), P7VerifiedProducer>,

    layers_checked: std::collections::BTreeSet<u32>,
    /// The N3 slot 0 certificate that the head verifier verified in this proof (public root and digest).
    n3: N3Note,
    /// The `n3/bind` bytes absorbed by the verified head units (`verify_head_norm` / `verify_head_tie`).
    head_bind: HeadBindNote,
    /// The exact `(cell, claim_bytes)` of the verifier-built `x0` claim pushed by `classa_p7_c1b::bind_oend`.
    oend_x0: Option<(u64, Vec<u8>)>,

    gather_x0: Option<GatherX0>,
    /// Set once `p7_settle` completes cleanly for the proof.
    settled: bool,
}
/// P2-D (V5): the gather closing `L2` of layer 0 as the verifier built it. `bytes` are the canonical bytes
/// of the whole claim (as `Lambda` will hold it), `slot` the `x0` boundary slot, `point` and `coef` the
/// `x0`-column term (`T_x0`) that `check_all` compares with `L1`. Public values only (no Secret).
#[derive(Clone, Debug, PartialEq)]
pub struct GatherX0 {
    pub bytes: Vec<u8>,
    pub slot: (u64, u32),
    pub point: Vec<cav::E>,
    pub coef: cav::E,
}

/// What the head verifier noted about the N3 slot 0 certificate: nothing, 1 verified certificate (the byte
/// it was verified at), or 2 verified certificates that differ (poisoned: refused at `O_end`).
#[derive(Default, Clone, PartialEq, Eq, Debug)]
enum N3Note {
    #[default]
    Empty,
    One(u8, cav::OEndExpect),
    Conflict,
}
/// What the verified head units absorbed under `n3/bind`: nothing, 1 byte vector (for one statement byte),
/// or 2 calls that disagree (poisoned: refused at `O_end`).
#[derive(Default, Clone, PartialEq, Eq, Debug)]
enum HeadBindNote {
    #[default]
    Empty,
    One(u8, Vec<u8>),
    Conflict,
}
thread_local! {
    static P7_BOOK: std::cell::RefCell<P7Book> = std::cell::RefCell::new(P7Book::default());
}
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// PLANTED (control): the 0xF6 gate of this file is switched off.
    static V6ZK_GATE_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// PLANTED (control): the 0xF6 key reads `base_version`, so it also fires at 0x04, 0xF4, 0xF5.
    static V6ZK_KEY_BASEVERSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
thread_local! {

    static CLASS_A_HOMED: std::cell::RefCell<HomeBook> = const { std::cell::RefCell::new(HomeBook { token: 0, layers: std::collections::BTreeSet::new(), pending: std::collections::BTreeSet::new() }) };
}
static NEXT_PROOF_TOKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

struct HomeBook {
    token: u64,
    layers: std::collections::BTreeSet<u32>,
    /// Layers whose 0xF6 `vf_check` ran `p7_layer` on a full list; homed only by the settle.
    pending: std::collections::BTreeSet<u32>,
}

/// Z6: is the version-6 full-ZK DEV byte (exactly 0xF6) in force? The verifier's byte (set by
/// `set_statement_byte`) or the prover's adopted SB14 byte. Keyed on the exact byte, never on
/// `base_version`, so 0x04, 0xF4 and 0xF5 are untouched.
pub fn v6zk_in_force() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        if V6ZK_GATE_OFF.with(|c| c.get()) {
            return false;
        }
        if V6ZK_KEY_BASEVERSION.with(|c| c.get()) {
            let b = statement_byte();
            return zkml_verifier::fasr_next::base_version(b) == 4 || zkml_verifier::fasr_next::is_v6zk(b);
        }
    }
    zkml_verifier::fasr_next::is_v6zk(statement_byte()) || crate::skel::sb13().and_then(|s| s.get(8).copied()).is_some_and(zkml_verifier::fasr_next::is_v6zk)
}
/// Z6 at a given byte `b`: exactly 0xF6 (`is_v6zk`, never `base_version`). The 0xF6 gate hook of
/// this file is honoured, so the gate-off reference of the 256-byte sweep is the trunk behaviour.
pub fn v6zk_at(b: u8) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if V6ZK_GATE_OFF.with(|c| c.get()) {
        return false;
    }
    zkml_verifier::fasr_next::is_v6zk(b)
}
/// Test hook: while alive, the 0xF6 gate of this file is off (the plant that shows the gate has teeth).
#[cfg(any(test, feature = "test-support"))]
pub struct V6zkGateOff(());
#[cfg(any(test, feature = "test-support"))]
impl V6zkGateOff {
    pub fn new() -> Self {
        V6ZK_GATE_OFF.with(|c| c.set(true));
        V6zkGateOff(())
    }
}
#[cfg(any(test, feature = "test-support"))]
impl Default for V6zkGateOff {
    fn default() -> Self {
        Self::new()
    }
}
#[cfg(any(test, feature = "test-support"))]
impl Drop for V6zkGateOff {
    fn drop(&mut self) {
        V6ZK_GATE_OFF.with(|c| c.set(false));
    }
}
/// Test hook: while alive, the 0xF6 key reads `base_version` (the plant that fails the 256-byte sweep).
#[cfg(any(test, feature = "test-support"))]
pub struct V6zkKeyBaseVersion(());
#[cfg(any(test, feature = "test-support"))]
impl V6zkKeyBaseVersion {
    pub fn new() -> Self {
        V6ZK_KEY_BASEVERSION.with(|c| c.set(true));
        V6zkKeyBaseVersion(())
    }
}
#[cfg(any(test, feature = "test-support"))]
impl Default for V6zkKeyBaseVersion {
    fn default() -> Self {
        Self::new()
    }
}
#[cfg(any(test, feature = "test-support"))]
impl Drop for V6zkKeyBaseVersion {
    fn drop(&mut self) {
        V6ZK_KEY_BASEVERSION.with(|c| c.set(false));
    }
}
/// The proof scope of the class A home record (Z6 P2-1). The verifier of a proof opens one scope,
/// after `set_statement_byte` of that proof; only a live scope records layers, and the record is
/// dropped when the scope is dropped (also on unwind), when another scope opens on the thread,
/// and by every `set_statement_byte` (a new statement starts a new proof). A second proof on the
/// same thread therefore never inherits the homes of the first. Not `Send`: the record is per thread.
pub struct ClassAHomeScope {
    token: u64,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl ClassAHomeScope {
    /// Start the record of 1 proof: any earlier record of the thread is dropped.
    pub fn begin() -> Self {
        let token = NEXT_PROOF_TOKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        CLASS_A_HOMED.with(|b| {
            let mut b = b.borrow_mut();
            b.layers.clear();
            b.pending.clear();
            b.token = token;
        });
        ClassAHomeScope { token, _not_send: std::marker::PhantomData }
    }

    /// The proof token of this scope (never 0, never reused in the process).
    pub fn token(&self) -> u64 {
        self.token
    }

    /// Is this scope still the live one (no later scope, no `set_statement_byte`, no reset)?
    pub fn is_live(&self) -> bool {
        CLASS_A_HOMED.with(|b| b.borrow().token == self.token)
    }

    pub(crate) fn record(&self, layers: &[u32]) -> bool {
        CLASS_A_HOMED.with(|b| {
            let mut b = b.borrow_mut();
            if b.token != self.token {
                return false;
            }
            b.layers.extend(layers.iter().copied());
            true
        })
    }
}

impl Drop for ClassAHomeScope {
    fn drop(&mut self) {
        // try_with: a scope held in another thread-local can drop after the book is gone.
        let _ = CLASS_A_HOMED.try_with(|b| {
            let mut b = b.borrow_mut();
            if b.token == self.token {
                b.token = 0;
                b.layers.clear();
                b.pending.clear();
            }
        });
    }
}

pub fn clear_class_a_homed() {
    CLASS_A_HOMED.with(|b| {
        let mut b = b.borrow_mut();
        b.token = 0;
        b.layers.clear();
        b.pending.clear();
    });
    P7_BOOK.with(|b| *b.borrow_mut() = P7Book::default());
}

pub fn class_a_homed(layer: u32) -> bool {
    CLASS_A_HOMED.with(|b| {
        let b = b.borrow();
        b.token != 0 && b.layers.contains(&layer)
    })
}

/// D-a: book `layer` pending in the live proof scope. `false`: no live scope, or booked twice.
fn book_pending(layer: u32) -> bool {
    CLASS_A_HOMED.with(|b| {
        let mut b = b.borrow_mut();
        b.token != 0 && b.pending.insert(layer)
    })
}

/// A toy layer of a unit test of this crate (its own unit list): it books without a part 7 plan.
#[cfg(test)]
fn vf_toy_layer(cl: &[Closing]) -> bool {
    let set = VF_UNITS_TEST.with(|c| c.borrow().is_some()) || EDGES_TEST.with(|c| c.borrow().is_some());
    set && cl.len() == vf_units().len()
}
#[cfg(not(test))]
fn vf_toy_layer(_cl: &[Closing]) -> bool {
    false
}

/// The layers booked pending by `vf_check` and not yet settled (tests read the book).
#[cfg(any(test, feature = "test-support"))]
pub fn class_a_pending() -> Vec<u32> {
    CLASS_A_HOMED.with(|b| b.borrow().pending.iter().copied().collect())
}

/// D-a, the 1 writer of the home record (at `O_end`, after `classa_p7_c1b::check_all`). `byte` is
/// the layout byte, keyed exactly (no test hook). At 0xF6 it needs the live `scope`, an empty
/// record, the part 7 settle, the verifier-built `x0` reader, and every layer `0..n_layers` both
/// booked pending and Den-marked (`av`); then it records `0..n_layers`. Off 0xF6 it is inert and
/// refuses a pending book. Absorbs nothing and draws no challenge.
pub fn settle_class_a_homes(scope: Option<&ClassAHomeScope>, byte: u8, n_layers: u32, av: &std::collections::BTreeSet<u32>) -> Result<usize, String> {
    let bad = |why: &str| Err(format!("{NAME_VF_HOME}: {why}"));
    let (token, homed, pending) = CLASS_A_HOMED.with(|b| {
        let b = b.borrow();
        (b.token, b.layers.len(), b.pending.clone())
    });
    if !zkml_verifier::fasr_next::is_v6zk(byte) {
        return if pending.is_empty() { Ok(0) } else { bad("layers booked off 0xF6") };
    }
    let Some(scope) = scope.filter(|s| s.token != 0 && s.token == token) else {
        return bad("no live proof scope");
    };
    if homed != 0 {
        return bad("the record was written before the settle");
    }
    let want: std::collections::BTreeSet<u32> = (0..n_layers).collect();
    if n_layers == 0 || pending != want {
        return bad("pending layers differ from 0..L");
    }
    if *av != want {
        return bad("Den av_mm home mark missing");
    }
    if !p7_is_settled() || p7_oend_x0_expected().is_none() {
        return bad("part 7 settle or x0 reader missing");
    }
    let all: Vec<u32> = want.into_iter().collect();
    if !scope.record(&all) {
        return bad("no live proof scope");
    }
    CLASS_A_HOMED.with(|b| b.borrow_mut().pending.clear());
    Ok(all.len())
}

/// D-a, the 1 reader of the home record (`V4Verifier::done` at 0xF6): `scope` is live, nothing is
/// pending, and the record is exactly `0..n_layers`.
pub fn class_a_homes_cover(scope: &ClassAHomeScope, n_layers: u32) -> bool {
    CLASS_A_HOMED.with(|b| {
        let b = b.borrow();
        n_layers > 0 && b.token == scope.token && b.pending.is_empty() && b.layers.iter().copied().eq(0..n_layers)
    })
}

fn v6zk_clear_name(site: &str, kind: &str, atom: usize) -> Option<&'static str> {
    vf_part(site, kind, atom).filter(|p| matches!(p, ClearPart::AvFinal | ClearPart::VfinalA)).map(ClearPart::name)
}
/// The part name of any listed clear final (class A or C), for the refusal of a clear value.
fn v6zk_listed_name(site: &str, kind: &str, atom: usize) -> Option<&'static str> {
    vf_part(site, kind, atom).map(ClearPart::name)
}
#[cfg(test)]
thread_local! {
    pub(crate) static VF_PER_LAYER_TEST: Cell<Option<usize>> = const { Cell::new(None) };
    /// Planted fault for the SHIFT test: every fold weight is 1.
    pub(crate) static FOLD_W_ONE: Cell<bool> = const { Cell::new(false) };
    pub(crate) static VF_UNITS_TEST: std::cell::RefCell<Option<Vec<&'static str>>> = const { std::cell::RefCell::new(None) };
}
/// The closed clear list of byte 0xF4: class A, then class C.
pub fn vf_list() -> Vec<(&'static str, &'static str, usize, usize)> {
    let mut v = VF_AT_C1A.to_vec();
    v.extend(VF_C_AT_C1A);
    v
}
/// The clear list in force: [`vf_list`], without the class C entries once part 8 is masked
/// (L2b: 0xF5 with part 8 off `CLEAR_AT_C1B`). The same as [`vf_list`] at every other byte.
pub fn vf_list_in_force() -> Vec<(&'static str, &'static str, usize, usize)> {
    // Z6: at exactly 0xF6 no class A or class C final is clear (every one is masked and homed).
    if v6zk_in_force() {
        return Vec::new();
    }
    let mut v = VF_AT_C1A.to_vec();

    if p7_masked() {
        v.retain(|x| x.0 == "av_mm");
    }
    if !classc_masked() {
        v.extend(VF_C_AT_C1A);
    }
    v
}
/// The clear finals of call `site`, ascending (the C1A_VF absorb order).
pub fn vf_atoms(site: &str) -> Vec<usize> {
    let mut a: Vec<usize> = vf_list_in_force().iter().filter(|x| x.0 == site).map(|x| x.2).collect();
    a.sort_unstable();
    a
}
/// The clear count a layer must hold: 126 (85 once part 8 is masked; a unit test may set its toy layer's count).
pub fn vf_per_layer() -> usize {
    #[cfg(test)]
    if let Some(n) = VF_PER_LAYER_TEST.with(|c| c.get()) {
        return n;
    }
    // a toy layer that sets its class B count holds no class A list unless it sets one
    #[cfg(test)]
    if B_PER_LAYER_TEST.with(|c| c.get()).is_some() {
        return 0;
    }
    if v6zk_in_force() {
        return 0;
    }
    let a = if p7_masked() { VF_PER_LAYER - cav::PART7_PER_LAYER } else { VF_PER_LAYER };
    if classc_masked() {
        return a;
    }
    a + VF_C_PER_LAYER
}

/// Is final `atom` of a `kind` unit at call `site` clear (class A or C)? At byte 0xF4 a listed
/// final is always clear; a nonzero clear field elsewhere is refused by name. An unsited
/// call (site == kind) keeps the arm's ClearFinal refusal.
pub fn vf_gate(site: &str, kind: &str, atom: usize, nonzero: bool) -> Result<bool, Refused> {

    if v6zk_in_force() {
        if let Some(n) = v6zk_clear_name(site, kind, atom) {
            return if nonzero { Err(Refused { site: V4Site::Statement, why: n.to_string() }) } else { Ok(false) };
        }
        if vf_part(site, kind, atom) == Some(ClearPart::ClassC) {
            return Err(Refused { site: V4Site::Statement, why: ClearPart::ClassC.name().to_string() });
        }
    }
    let listed = vf_list().iter().any(|&(s, k, a, _)| s == site && k == kind && a == atom);
    match (statement(), listed) {
        // Z2-A1: at 0xF5 a listed final is clear only while its part is on CLEAR_AT_C1B.
        (true, true) => match vf_part(site, kind, atom).map_or(Ok(()), c1b_gate) {
            Ok(()) => Ok(true),
            Err(n) => Err(Refused { site: V4Site::Statement, why: n.to_string() }),
        },
        _ if !nonzero || site == kind => Ok(false),
        (false, _) => Err(Refused { site: V4Site::Statement, why: NAME_VF_BYTE.to_string() }),
        (true, false) => Err(Refused { site: V4Site::Statement, why: NAME_VF_SITE.to_string() }),
    }
}

/// [`vf_gate`] for an arm that takes a class C final (`q_rope`, `k_rope`, `swiglu` atom 1): when part
/// 8 is masked (0xF5 with part 8 off `CLEAR_AT_C1B`, or exactly 0xF6) the final is sent masked, so a
/// zero clear field is `Ok(false)` and a clear value is refused by the name of part 8. Every other
/// final, and every other byte, is [`vf_gate`] as it stands.
pub fn vf_gate_c(site: &str, kind: &str, atom: usize, nonzero: bool) -> Result<bool, Refused> {
    let class_c = VF_C_AT_C1A.iter().any(|&(s, k, a, _)| s == site && k == kind && a == atom);
    if class_c && statement() && classc_masked_at(statement_byte()) {
        return match (nonzero, c1b_gate_byte(statement_byte(), ClearPart::ClassC)) {
            (false, _) => Ok(false),
            (true, Err(n)) => Err(Refused { site: V4Site::Statement, why: n.to_string() }),
            (true, Ok(())) => Ok(true),
        };
    }
    vf_gate(site, kind, atom, nonzero)
}

/// The C1a fold challenge of 1 unit: absorb its clear finals, then draw alpha in GF(p^3).
/// Called after SC_FINALS (fa fixed), before the consumer absorbs vf as its claim.
pub fn c1a_fold(t: &mut Transcript, vf: &[E]) -> E {
    use crate::fasr_next::field::ChallengeField;
    let mut view = crate::fasr_next::tview::TView::new(t);
    crate::fasr_next::fs::absorb_ext(&mut view, crate::fasr_next::tags::C1A_VF, vf);
    <E as ChallengeField>::challenge(&mut view, crate::fasr_next::tags::C1A_FOLD)
}

/// Fold weight of final `atom` of a unit with challenge `alpha`: alpha^(atom + 1).
pub fn fold_weight(alpha: E, atom: usize) -> E {
    #[cfg(test)]
    if FOLD_W_ONE.with(|c| c.get()) {
        return E::one();
    }
    let mut w = alpha;
    for _ in 0..atom {
        w *= alpha;
    }
    w
}

/// Mark the clear finals (atom, vf) of the last closing, ascending, and draw 1 fold challenge.
pub(super) fn mark_clear(t: &mut Transcript, site: &str, vf: &[(usize, E)]) {
    // Z6: the prover never marks a clear final at 0xF6. The refusal text is the part name only.
    if v6zk_in_force() {
        let name = vf.iter().find_map(|&(a, _)| vf_list().iter().find(|x| x.0 == site && x.2 == a).and_then(|x| v6zk_listed_name(x.0, x.1, a))).unwrap_or(NAME_VF_COUNT);
        panic!("{name}");
    }
    let site = vf_list().iter().find(|x| x.0 == site).map_or("unlisted", |x| x.0);
    let vals: Vec<E> = vf.iter().map(|x| x.1).collect();
    let alpha = c1a_fold(t, &vals);
    CLOSINGS.with(|c| {
        if let Some(last) = c.borrow_mut().last_mut() {
            last.call = site;
            for &(atom, v) in vf {
                last.clear[atom] = Some(v);
            }
            last.fold = alpha;
        }
    });
}

/// The public unit name of each place of the layer: port_units order (a unit test sets its
/// toy layer, else its form (b) sites stand in).
pub fn vf_units() -> Vec<&'static str> {
    #[cfg(test)]
    {
        if let Some(u) = VF_UNITS_TEST.with(|c| c.borrow().clone()) {
            return u;
        }
        if let Some((sites, _)) = EDGES_TEST.with(|c| c.borrow().clone()) {
            return sites;
        }
    }
    port_units()
}

/// The closed class A list of 1 layer, by public tuple: the closing at place i holds a clear
/// final a iff (unit i, a) is on VF_AT_C1A, under that unit's call tag; nothing else is clear.
pub fn vf_check(cl: &[Closing]) -> Result<usize, String> {
    // Z6: at 0xF6 a clear final is refused by its part name, and a layer whose class A schedule
    // and layer 0 home were not checked is refused (the final is masked, so the offset term is
    // the only binding it has).
    if v6zk_in_force() {
        for c in cl {
            for (a, v) in c.clear.iter().enumerate() {
                if v.is_some() {
                    let name = vf_list().iter().find(|x| x.0 == c.call && x.1 == c.site && x.2 == a).and_then(|x| v6zk_listed_name(x.0, x.1, a)).unwrap_or(NAME_VF_COUNT);
                    return Err(name.to_string());
                }
            }
        }
        // D-a: only a full list books, so no layer skips its part 7 plan (a short list has no home)
        let toy = vf_toy_layer(cl);
        if cl.len() != port_units().len() && !toy {
            return Err(NAME_VF_HOME.to_string());
        }

        if !toy {
            p7_layer(cl)?;
        }
        // 1 layer per list, booked pending once in the live proof scope; the settle at O_end homes it
        return match cl.first().and_then(|c| c.layer) {
            Some(l) if cl.iter().all(|c| c.layer == Some(l)) && book_pending(l) => Ok(0),
            _ => Err(NAME_VF_HOME.to_string()),
        };
    }
    let units = vf_units();
    let list = vf_list_in_force();
    if units.len() != cl.len() {
        return Err(format!("{NAME_VF_COUNT}: {} closings, {} public units", cl.len(), units.len()));
    }
    let mut n = 0;
    for (i, (c, &u)) in cl.iter().zip(&units).enumerate() {
        let want: Vec<usize> = list.iter().filter(|x| x.0 == u && x.1 == c.site).map(|x| x.2).collect();
        for (a, v) in c.clear.iter().enumerate() {
            // Part 8 masked: a class C final that is sent clear is refused by the name of part 8.
            if v.is_some() && classc_masked() && VF_C_AT_C1A.iter().any(|x| x.0 == u && x.1 == c.site && x.2 == a) {
                c1b_gate_byte(statement_byte(), ClearPart::ClassC).map_err(str::to_string)?;
            }

            if v.is_some() && a == 0 && p7_masked() && cav::class_a_code_ty(u).is_some() {
                c1b_gate_byte(statement_byte(), ClearPart::VfinalA).map_err(str::to_string)?;
            }
            if v.is_some() != want.contains(&a) || (v.is_some() && c.call != u) {
                return Err(format!("{NAME_VF_COUNT}: place {i} ({u}, call {}) final {a} clear {}", c.call, v.is_some()));
            }
            // Z2-A1: at 0xF5 each clear final's part must be on CLEAR_AT_C1B.
            if v.is_some() {
                if let Some(p) = vf_part(u, c.site, a) {
                    c1b_gate(p).map_err(str::to_string)?;
                }
            }
            n += usize::from(v.is_some());
        }
    }
    if n != vf_per_layer() {
        return Err(format!("{NAME_VF_COUNT}: {n} clear finals, expected {}", vf_per_layer()));
    }

    if p7_masked() && cl.len() == port_units().len() {
        p7_layer(cl)?;
    }
    Ok(n)
}

/// Pure read-only derivation of `layer`'s Part 7 `LayerContrib` and optional layer-0 `X0Claim`
/// from `cl` (shared by `p7_layer` and `p7_layer_lin_claims` so both agree bit for bit).
#[cfg(feature = "field_k3")]
fn build_p7_contrib(cl: &[Closing]) -> Result<(u32, cav::LayerContrib, Option<cav::X0Claim>), String> {
    use std::collections::BTreeMap;
    let layer = match cl.first().and_then(|c| c.layer) {
        Some(l) if cl.iter().all(|c| c.layer == Some(l)) => l,
        _ => return Err(NAME_VF_HOME.to_string()),
    };
    let units = vf_units();
    if units.len() != cl.len() {
        return Err(format!("{NAME_VF_COUNT}: {} closings, {} public units", cl.len(), units.len()));
    }
    let (mut seen, mut plan, mut x0, mut q0): (BTreeMap<&'static str, usize>, Vec<cav::PlanUnit>, Option<cav::X0Claim>, u64) = (BTreeMap::new(), Vec::new(), None, 0);
    for (c, &u) in cl.iter().zip(&units) {
        if cav::class_a_code_ty(u).is_some() {
            let shaped = !c.finals.is_empty() && c.kappas.len() == c.finals.len() && c.clear.len() == c.finals.len() && c.bound.len() == c.finals.len();
            if !shaped {
                return Err(format!("{NAME_VF_COUNT}: place unit {u} has {} finals, {} kappas", c.finals.len(), c.kappas.len()));
            }
            if c.clear[0].is_some() {
                return Err(ClearPart::VfinalA.name().to_string());
            }
            if c.bound[0] {
                return Err(format!("{NAME_VF_BOUND}: layer {layer} {u}"));
            }
            let n = seen.entry(u).or_insert(0);
            plan.push(cav::PlanUnit { site: u, idx: *n, q: q0, kappa: c.kappas[0] });
            *n += 1;
            if u == "x_batch" && layer == 0 {
                x0 = Some(cav::X0Claim { a: c.finals[0], kappa: c.kappas[0], point: c.point.clone() });
            }
        }
        q0 += c.finals.len() as u64;
    }
    let contrib = cav::contribution(layer, &plan).map_err(|r| r.name().to_string())?;
    Ok((layer, contrib, x0))
}

#[cfg(feature = "field_k3")]
fn p7_layer(cl: &[Closing]) -> Result<(), String> {
    let (layer, contrib, x0) = build_p7_contrib(cl)?;
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        if b.contrib.insert(layer, contrib).is_some() {
            return Err(format!("{}: layer {layer} booked twice", cav::NAME_CLASS_A_TERM));
        }
        if x0.is_some() {
            b.x0 = x0;
        }
        Ok(())
    })
}

/// The part 7 plan has the field of the `field_k3` build: no other build books it, so the layer is refused.
#[cfg(not(feature = "field_k3"))]
fn p7_layer(_cl: &[Closing]) -> Result<(), String> {
    Err(format!("{}: the part 7 masked form needs the field_k3 build", cav::NAME_CLASS_A_TERM))
}

/// The producer closing `(layer, ty)` of the unified plan: its offset terms, read once. [`p7_settle`]
/// takes every closing of the proof and checks it against the readers of its homes (R-A1). `n_layers`
/// is the layer count of the proof (the `bf16` closing of layer `l` also holds the x_batch.0 term of
/// layer `l + 1`, when it exists).
pub fn take_unified_closing(layer: u32, ty: cav::CodeTy, n_layers: u32) -> Result<cav::UnifiedClosing, String> {
    let miss = |l: u32| format!("{}: layer {l} has no part 7 contribution", cav::NAME_CLASS_A_TERM);
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        let own = b.contrib.get(&layer).cloned().ok_or_else(|| miss(layer))?;
        let next = if layer + 1 < n_layers { Some(b.contrib.get(&(layer + 1)).cloned().ok_or_else(|| miss(layer + 1))?) } else { None };
        if !b.taken.insert((layer, ty)) {
            return Err(format!("{}: producer closing ({layer}, {ty:?}) taken twice", cav::NAME_CLASS_A_TERM));
        }
        cav::unified_closing(layer, ty, &own, next.as_ref()).map_err(|r| r.name().to_string())
    })
}

/// The booked inputs of the `x0` closing claim of layer 0 (read once by the `O_end` binder).
pub fn take_x0_claim() -> Option<cav::X0Claim> {
    P7_BOOK.with(|b| b.borrow_mut().x0.take())
}

/// P2-D (V3): the booked `x0` claim of layer 0, WITHOUT taking it (the `O_end` binder takes it later). The
/// gather hook compares its own claim with it, so the `x0` column term and `L1` share 1 point.
#[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
pub(crate) fn p7_peek_x0_claim() -> Option<cav::X0Claim> {
    P7_BOOK.with(|b| b.borrow().x0.clone())
}

/// Check that `(point, value)` at `verify.x0_open` matches the layer 0 `x_batch` masked final
/// booked by `vf_check` (does not consume the entry: `classa_p7_c1b::bind_oend` takes it at `O_end`).
#[cfg(feature = "field_k3")]
pub(crate) fn p7_match_x0_claim(point: &[E], value: E) -> Result<(), String> {
    P7_BOOK.with(|b| {
        let b = b.borrow();
        let Some(ref x0) = b.x0 else {
            return Err(cav::NAME_CLASS_A_HOME_OPEN.to_string());
        };
        if ark_ff::Zero::is_zero(&x0.kappa) {
            return Err(cav::Refusal::Boolean.name().to_string());
        }
        if x0.point != point || x0.a != value {
            return Err(format!("{}: x0 claim differs from layer 0 x_batch", cav::NAME_CLASS_A_HOME_OPEN));
        }
        Ok(())
    })
}

/// Without `field_k3`, the part 7 masked `x0` opening is refused by name.
#[cfg(not(feature = "field_k3"))]
pub(crate) fn p7_match_x0_claim(_point: &[E], _value: E) -> Result<(), String> {
    Err(format!("{}: the part 7 masked form needs the field_k3 build", cav::NAME_CLASS_A_TERM))
}

#[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
pub(crate) fn p7_note_producer(
    layer: u32,
    ty: cav::CodeTy,
    first_round: u64,
    point: Vec<cav::E>,
    eps_p: cav::E,
    k_p: usize,
    beta: Vec<cav::E>,
    value: cav::E,
    down_place: Option<usize>,
) -> Result<(), String> {
    if !cfg!(feature = "field_k3") {
        return Err(format!("{}: the part 7 masked form needs the field_k3 build", cav::NAME_CLASS_A_TERM));
    }
    if point.len() != k_p {
        return Err(format!("{}: producer ({layer}, {ty:?}) point len {} != k_p {k_p}", cav::NAME_CLASS_A_TERM, point.len()));
    }
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        if b.producers.contains_key(&(layer, ty)) || b.x7_producers.contains_key(&(layer, ty)) {
            return Err(format!("{}: producer closing ({layer}, {ty:?}) noted twice", cav::NAME_CLASS_A_TERM));
        }
        b.x7_producers.insert(
            (layer, ty),
            P7X7Pending { first_round, point, eps_p, k_p, beta, value, down_place, s4_rcv: Vec::new(), t39b: None, y_cols: None },
        );
        Ok(())
    })
}

/// `E1` (S4-01, S4-05): attach the staged `O_l` receivers the X7 IP DS `(layer, ty)` read (`X3SplitToMlpOutX7`,
/// `HeadXToL15X7`), each with its start-claim weight, to the producer noted by [`p7_note_producer`]. Refuses a
/// producer that was not noted, and a second attach. Materialized as `sigma_receiver_term_oracle` terms at finish.
#[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
pub(crate) fn p7_note_s4_receivers(
    layer: u32,
    ty: cav::CodeTy,
    rcv: Vec<(crate::fasr_next::rld::S4Recv, E)>,
) -> Result<(), String> {
    if rcv.is_empty() {
        return Ok(());
    }
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        let Some(x) = b.x7_producers.get_mut(&(layer, ty)) else {
            return Err(format!("{}: s4 receivers for producer ({layer}, {ty:?}) not noted", cav::NAME_CLASS_A_TERM));
        };
        if !x.s4_rcv.is_empty() {
            return Err(format!("{}: s4 receivers of producer ({layer}, {ty:?}) attached twice", cav::NAME_CLASS_A_TERM));
        }
        x.s4_rcv = rcv;
        Ok(())
    })
}

/// Exact `0xF6` T39b: attach the X7 `L`/`H` receiver terms (`R-S`, 1 reader each) and the B1 `R-E5`
/// column terms `-alpha w [B1Blk~]` to the producer noted by [`p7_note_producer`], and lower its value
/// by `shift = alpha w hat`. Refuses a producer that was not noted, a second attach, a receiver term
/// that is not `R-S` and a column term on the mask slot.
#[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
pub(crate) fn p7_note_t39b_terms(
    layer: u32,
    ty: cav::CodeTy,
    rcv: Vec<crate::fasr_next::msc::LinTerm<cav::E>>,
    cols: Vec<crate::fasr_next::msc::LinTerm<cav::E>>,
    shift: cav::E,
) -> Result<(), String> {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        let Some(x) = b.x7_producers.get_mut(&(layer, ty)) else {
            return Err(format!("{}: t39b terms for producer ({layer}, {ty:?}) not noted", cav::NAME_CLASS_A_TERM));
        };
        if x.t39b.is_some() {
            return Err(format!("{}: t39b terms of producer ({layer}, {ty:?}) attached twice", cav::NAME_CLASS_A_TERM));
        }
        if rcv.iter().any(|t| t.oracle != super::ORACLE_LAYER_MAIN || t.log_size != 2) {
            return Err(format!("{}: t39b receiver term of ({layer}, {ty:?}) is not R-S", cav::NAME_CLASS_A_TERM));
        }
        x.value -= shift;
        x.t39b = Some((rcv, cols));
        Ok(())
    })
}

/// IP-FINALS F-a (exact 0xF6): attach the `n_want` Y column terms of the X7 family closing
/// `(layer, ty)`. Refuses a producer not noted, a second attach, a term off oracle 2, a term whose
/// size is not `2^k_P` or whose point is not the closing point, a repeated slot, and a wrong count.
#[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
pub(crate) fn p7_note_y_cols(
    layer: u32,
    ty: cav::CodeTy,
    cols: Vec<crate::fasr_next::msc::LinTerm<cav::E>>,
    n_want: usize,
) -> Result<(), String> {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        let Some(x) = b.x7_producers.get_mut(&(layer, ty)) else {
            return Err(format!("Y terms for producer ({layer}, {ty:?}) not noted"));
        };
        if x.y_cols.is_some() {
            return Err(format!("Y terms of producer ({layer}, {ty:?}) attached twice"));
        }
        if cols.len() != n_want || n_want == 0 {
            return Err(format!("Y terms of ({layer}, {ty:?}): {} terms, want {n_want}", cols.len()));
        }
        let mut seen = std::collections::BTreeSet::new();
        for t in &cols {
            if t.oracle != crate::fasr_next::c2p::pcs::ORACLE_CAST_Y || t.log_size as usize != x.k_p || t.point != x.point {
                return Err(format!("Y term of ({layer}, {ty:?}) off oracle 2, size or point"));
            }
            if !seen.insert(t.offset) {
                return Err(format!("Y term of ({layer}, {ty:?}) repeats offset {}", t.offset));
            }
        }
        x.y_cols = Some(cols);
        Ok(())
    })
}

/// True iff layer `layer + 1` has already booked its Part 7 contribution (backward layer order:
/// layer `l < L - 1` carries layer `l + 1`'s `x_batch` final in its `CodeTy::Bf16` X7 DS).
pub fn p7_has_next_carry(layer: u32) -> bool {
    layer.checked_add(1).is_some_and(|next| P7_BOOK.with(|b| b.borrow().contrib.contains_key(&next)))
}

/// True iff `layer` has at least one registered Part 7 producer closing.
pub fn p7_has_producers(layer: u32) -> bool {
    P7_BOOK.with(|b| {
        let b = b.borrow();
        cav::CODE_TYS
            .into_iter()
            .any(|ty| b.producers.contains_key(&(layer, ty)) || b.x7_producers.contains_key(&(layer, ty)))
    })
}

/// Test-support seam: register verifier-derived inputs of producer closing `(layer, ty)` in
/// `P7_BOOK` for unit and integration tests (0 non-test callers; production X7 IP DS verifier
/// calls crate-private [`p7_note_producer`]).
#[cfg(any(test, feature = "test-support"))]
pub fn p7_note_producer_raw(layer: u32, ty: cav::CodeTy, prod: P7Producer) -> Result<(), String> {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        if b.producers.contains_key(&(layer, ty)) || b.x7_producers.contains_key(&(layer, ty)) {
            return Err(format!("{}: producer closing ({layer}, {ty:?}) noted twice", cav::NAME_CLASS_A_TERM));
        }
        b.producers.insert((layer, ty), prod);
        Ok(())
    })
}

/// Materialize one `P7X7Pending` into `(P7Producer, extra_rcv_terms, block_cells_rel)` once
/// `main.log_n` is known at `V4Verifier::finish`.
#[cfg(feature = "field_k3")]
fn materialize_x7_producer(
    layer: u32,
    log_n: u32,
    x7: &P7X7Pending,
) -> Result<(P7Producer, Vec<crate::fasr_next::msc::LinTerm<cav::E>>, Vec<u64>), String> {
    use ark_ff::Field;
    use crate::skel::mask_slot::round_frame_cell_checked;
    let base = super::layer_slot_base(log_n)?;
    let mut base_terms = Vec::new();
    let mut block_cells = Vec::with_capacity(x7.point.len());
    let mut kc = None;
    for (j, g) in x7.point.iter().enumerate() {
        let cell = round_frame_cell_checked(log_n, x7.first_round, j as u64)?;
        block_cells.push(cell - base);
        base_terms.extend(super::round_block_with(&mut kc, *g, crate::skel::x7_place::X7_DEGREE, cell)?);
    }
    let mut extra_rcv = Vec::new();
    if let Some(place) = x7.down_place {
        let inv2k = cav::E::from(1u64 << x7.k_p)
            .inverse()
            .ok_or_else(|| format!("{}: 2^k_P not invertible", cav::NAME_CLASS_A_TERM))?;
        for t in crate::skel::v4v::msc_ds::p13_receivers::terms(layer, place) {
            extra_rcv.push(crate::skel::v4v::msc_ds::p13_receivers::lin_term(log_n, x7.eps_p, inv2k, &t));
        }
    }
    // E1: eps_P beta kappa / 2^k_P on the R-S group of each split mask this X7 DS reads (exact 0xF6 only)
    for (r, w) in &x7.s4_rcv {
        let t = r
            .sigma_receiver_term_oracle(super::statement_byte(), log_n, x7.eps_p, x7.k_p, *w)
            .map_err(|e| format!("{}: {e}", cav::NAME_CLASS_A_TERM))?;
        extra_rcv.push(t);
    }
    if let Some((rcv, cols)) = &x7.t39b {
        let slot = crate::fasr_next::msc::layer_slot(log_n).ok_or_else(|| format!("{}: no layer slot", cav::NAME_CLASS_A_TERM))?;
        for t in cols {
            let end = t.offset.saturating_add(1u64.checked_shl(t.log_size).unwrap_or(u64::MAX));
            if t.oracle == super::ORACLE_LAYER_MAIN && t.offset < slot.1 && end > slot.0 {
                return Err(format!("{}: t39b column term on the mask slot", cav::NAME_CLASS_A_TERM));
            }
        }
        extra_rcv.extend(rcv.iter().cloned());
        base_terms.extend(cols.iter().cloned());
    }
    if let Some(y) = &x7.y_cols {
        base_terms.extend(y.iter().cloned());
    }
    Ok((
        P7Producer {
            eps_p: x7.eps_p,
            k_p: x7.k_p,
            beta: x7.beta.clone(),
            base_terms,
            value: x7.value,
        },
        extra_rcv,
        block_cells,
    ))
}

#[cfg(not(feature = "field_k3"))]
fn materialize_x7_producer(
    _layer: u32,
    _log_n: u32,
    _x7: &P7X7Pending,
) -> Result<(P7Producer, Vec<crate::fasr_next::msc::LinTerm<cav::E>>, Vec<u64>), String> {
    Err(format!("{}: the part 7 masked form needs the field_k3 build", cav::NAME_CLASS_A_TERM))
}

fn build_expected_producers_inner(
    layer: u32,
    log_n: u32,
    s_lo: u64,
    s_hi: u64,
    own: &cav::LayerContrib,
    next: Option<&cav::LayerContrib>,
    byte: u8,
) -> Result<Vec<(P7ExpectedProducer, crate::fasr_next::msc::LinClaim<cav::E>)>, String> {
    let bad = |why: String| Err(format!("{}: {why}", cav::NAME_CLASS_A_TERM));
    let raw_and_x7: Vec<(cav::CodeTy, Option<P7Producer>, Option<P7X7Pending>)> = P7_BOOK.with(|b| {
        let b = b.borrow();
        cav::CODE_TYS
            .into_iter()
            .filter_map(|ty| {
                let p = b.producers.get(&(layer, ty)).cloned();
                let x = b.x7_producers.get(&(layer, ty)).cloned();
                (p.is_some() || x.is_some()).then_some((ty, p, x))
            })
            .collect()
    });
    if raw_and_x7.is_empty() {
        return Ok(Vec::new());
    }
    let cell = |h: cav::Home, q: u64| {
        (h == cav::Home::Layer(layer))
            .then(|| (super::ORACLE_LAYER_MAIN, crate::skel::mask_slot::scal_group_cell(log_n, q)))
    };
    let mut out = Vec::with_capacity(raw_and_x7.len());
    for (ty, raw_p, x7_p) in raw_and_x7 {
        let (prod, extra_rcv, block_cells) = match (raw_p, x7_p) {
            (Some(p), None) => (p, Vec::new(), Vec::new()),
            (None, Some(x)) => materialize_x7_producer(layer, log_n, &x)?,
            _ => return bad(format!("layer {layer} producer ({ty:?}) present on both raw and x7 paths")),
        };
        if prod.base_terms.is_empty() {
            return bad(format!("layer {layer} producer ({ty:?}) has no base terms"));
        }
        for t in &prod.base_terms {
            let width = 1u64 << t.log_size.min(63);
            if t.oracle == super::ORACLE_LAYER_MAIN && t.offset < s_hi && t.offset.saturating_add(width) > s_lo {
                return bad(format!("layer {layer} producer ({ty:?}) base term overlaps scalar region"));
            }
        }
        let use_next = if ty == cav::CodeTy::Bf16 { next } else { None };
        let want = cav::unified_closing(layer, ty, own, use_next).map_err(|r| r.name().to_string())?;
        let scale = cav::ClosingScale { eps_p: prod.eps_p, k_p: prod.k_p, beta: &prod.beta };
        let offset_terms = cav::unified_closing_terms(byte, &want, &scale, &cell, &cav::Opts::default())
            .map_err(|r| r.name().to_string())?
            .ok_or_else(|| format!("{}: part 7 inert at byte {byte:#04x}", cav::NAME_CLASS_A_TERM))?;
        let offset_cells: Vec<u64> = offset_terms.iter().map(|t| t.offset).collect();
        let mut extra_cells = Vec::with_capacity(extra_rcv.len());
        for t in &extra_rcv {
            if t.oracle != super::ORACLE_LAYER_MAIN || t.log_size != 2 || t.offset < s_lo || t.offset + 4 > s_hi {
                return bad(format!("layer {layer} producer ({ty:?}) extra receiver term outside scalar region"));
            }
            if offset_cells.contains(&t.offset) {
                return bad(format!("layer {layer} producer ({ty:?}) extra receiver collides with part 7 home"));
            }
            extra_cells.push(t.offset);
        }
        let mut offset_bytes: Vec<Vec<u8>> = offset_terms.iter().map(|t| t.encode()).collect();
        offset_bytes.extend(extra_rcv.iter().map(|t| t.encode()));
        let mut terms = prod.base_terms;
        terms.extend(extra_rcv.iter().cloned());
        terms.extend(offset_terms.iter().cloned());
        let claim = crate::fasr_next::msc::LinClaim { terms, value: prod.value }.canonical();
        let ep = P7ExpectedProducer {
            ty,
            claim_bytes: claim.encode(),
            offset_bytes,
            offset_cells,
            extra_cells,
            block_cells,
            places: want.terms.iter().map(|t| (t.home, t.q)).collect(),
            has_next: use_next.is_some(),
        };
        out.push((ep, claim));
    }
    Ok(out)
}

/// Build the verifier's exact expected Part 7 producer closing claims for `layer` using
/// `cav::unified_closing` and `cav::unified_closing_terms` (with the verifier's own `eps_P`,
/// `k_P`, `beta_i`, `base_terms`, and `value`). Returns empty when part 7 is inert or no
/// verifier producer is registered for `layer` (so `bind_final_scalar_claims` allows 0 readers
/// on part 7 home cells in `d` and refuses any prover-chosen free-value claim).
pub fn p7_expected_producers(
    layer: u32,
    log_n: u32,
    s_lo: u64,
    s_hi: u64,
) -> Result<Vec<P7ExpectedProducer>, String> {
    let byte = statement_byte();
    if !p7_unified_at(byte) {
        return Ok(Vec::new());
    }
    let bad = |why: String| Err(format!("{}: {why}", cav::NAME_CLASS_A_TERM));
    if !p7_has_producers(layer) {
        return Ok(Vec::new());
    }
    let (own, next) = P7_BOOK.with(|b| {
        let b = b.borrow();
        (b.contrib.get(&layer).cloned(), b.contrib.get(&(layer + 1)).cloned())
    });
    let Some(own) = own else {
        return bad(format!("layer {layer} has producer closings without a booked part 7 contribution"));
    };
    Ok(build_expected_producers_inner(layer, log_n, s_lo, s_hi, &own, next.as_ref(), byte)?
        .into_iter()
        .map(|(ep, _)| ep)
        .collect())
}

/// Verifier-derived Part 7 X7 DS closing claims and slot `TieItem`s for `v4v::part_f_layer_lin`
/// (L7-10). Pure read-only (does not mutate `P7_BOOK`); returns empty when inert or when no
/// Part 7 producer is registered for `layer`.
#[cfg(feature = "field_k3")]
pub fn p7_layer_lin_claims(
    layer: u32,
    log_n: u32,
    cl: &[Closing],
) -> Result<(Vec<crate::fasr_next::c2p_verify::verify::LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize), String> {
    use crate::fasr_next::c2p_verify as cv;
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::skel::mask_slot::{R_S_CELLS, R_S_START};
    let byte = statement_byte();
    if !p7_unified_at(byte) || !p7_has_producers(layer) || cl.len() != port_units().len() {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let base = super::layer_slot_base(log_n)?;
    let (s_lo, s_hi) = (base + R_S_START, base + R_S_START + R_S_CELLS);
    let (l_chk, own, _) = build_p7_contrib(cl)?;
    if l_chk != layer {
        return Err(format!("{}: part 7 layer {l_chk} != {layer}", cav::NAME_CLASS_A_TERM));
    }
    let next = P7_BOOK.with(|b| b.borrow().contrib.get(&(layer + 1)).cloned());
    let built = build_expected_producers_inner(layer, log_n, s_lo, s_hi, &own, next.as_ref(), byte)?;
    let gf = |x: cav::E| {
        cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x]))
            .ok_or_else(|| format!("copy tie: layer {layer} part 7 claim not GF(p^3)"))
    };
    let mut claims = Vec::with_capacity(built.len());
    let mut items = Vec::new();
    for (ep, c) in &built {
        let mut terms = Vec::with_capacity(c.terms.len());
        for t in &c.terms {
            let point = t.point.iter().map(|x| gf(*x)).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::verify::LinTerm {
                oracle: t.oracle,
                offset: t.offset,
                log_size: t.log_size,
                point,
                coef: gf(t.coef)?,
            });
        }
        claims.push(cv::verify::LinClaim { terms, value: gf(c.value)? });
        for &bcell in &ep.block_cells {
            items.push(TieItem { kind: TieKind::Block, cell: bcell });
        }
        for &scell in ep.offset_cells.iter().chain(&ep.extra_cells) {
            items.push(TieItem { kind: TieKind::Scalar, cell: scell - base });
        }
    }
    let n = claims.len();
    Ok((claims, items, n))
}

#[cfg(not(feature = "field_k3"))]
pub fn p7_layer_lin_claims(
    _layer: u32,
    _log_n: u32,
    _cl: &[Closing],
) -> Result<(Vec<crate::fasr_next::c2p_verify::verify::LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize), String> {
    Ok((Vec::new(), Vec::new(), 0))
}

pub(crate) fn p7_mark_layer_verified(layer: u32, verified: &[P7ExpectedProducer]) -> Result<(), String> {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        if b.layers_checked.contains(&layer) {
            return Err(format!("{}: layer {layer} part 7 homes verified twice", cav::NAME_CLASS_A_TERM));
        }
        for ep in verified {
            if b.verified.contains_key(&(layer, ep.ty)) {
                return Err(format!("{}: producer closing ({layer}, {:?}) verified twice", cav::NAME_CLASS_A_TERM, ep.ty));
            }
        }
        for ep in verified {
            b.verified.insert((layer, ep.ty), P7VerifiedProducer { places: ep.places.clone(), has_next: ep.has_next });
        }
        b.layers_checked.insert(layer);
        Ok(())
    })
}

/// The head verifier verified an N3 slot 0 certificate at `byte`: note its root and digest (the
/// `O_end` binder accepts the layer 0 home only with it). `N3Out` has no public constructor, so a note
/// is always of a certificate that `verify_n3_slot0` accepted. A second note with other values poisons
/// the record (refused at `O_end`). The note is dropped by every `set_statement_byte` and by [`p7_reset`].
pub fn p7_note_n3(byte: u8, out: &crate::fasr_next::n3_slot0::N3Out) {
    note_n3(byte, cav::OEndExpect::from_n3(out));
}

/// A note of values that no certificate gave: the control and the unit tests of the binder only.
#[cfg(any(test, feature = "test-support"))]
pub fn p7_note_n3_raw(byte: u8, root: [u8; 32], cert_digest: [u8; 32]) {
    note_n3(byte, cav::OEndExpect { root, cert_digest });
}

fn note_n3(byte: u8, e: cav::OEndExpect) {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        b.n3 = match std::mem::take(&mut b.n3) {
            N3Note::Empty => N3Note::One(byte, e),
            N3Note::One(b0, e0) if b0 == byte && e0 == e => N3Note::One(b0, e0),
            _ => N3Note::Conflict,
        };
    });
}

/// The N3 note of the proof, read once, for the layout byte `byte`: the certificate must exist, be the
/// only one of the proof and have been verified at that byte.
pub fn p7_take_n3(byte: u8) -> Result<cav::OEndExpect, String> {
    match P7_BOOK.with(|b| std::mem::take(&mut b.borrow_mut().n3)) {
        N3Note::One(b, e) if b == byte => Ok(e),
        N3Note::Empty => Err(cav::NAME_OEND_SLOT0.to_string()),
        _ => Err(cav::NAME_P7_N3_NOTE.to_string()),
    }
}

/// The verified head units (`verify_head_norm` / `verify_head_tie`) absorbed `bytes` under `n3/bind`
/// at `byte`. Repeated identical calls are idempotent; differing calls poison the record.
pub(crate) fn p7_note_head_bind(byte: u8, bytes: &[u8]) {
    note_head_bind(byte, bytes.to_vec());
}

/// Test-support seam: note `n3/bind` bytes without running a full head unit (0 non-test callers).
#[cfg(any(test, feature = "test-support"))]
pub fn p7_note_head_bind_raw(byte: u8, bytes: Vec<u8>) {
    note_head_bind(byte, bytes);
}

fn note_head_bind(byte: u8, bytes: Vec<u8>) {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        b.head_bind = match std::mem::take(&mut b.head_bind) {
            HeadBindNote::Empty => HeadBindNote::One(byte, bytes),
            HeadBindNote::One(b0, v0) if b0 == byte && v0 == bytes => HeadBindNote::One(b0, v0),
            _ => HeadBindNote::Conflict,
        };
    });
}

/// Take the `n3/bind` bytes absorbed by the verified head units at `byte` (read once).
pub fn p7_take_head_bind(byte: u8) -> Result<Vec<u8>, String> {
    match P7_BOOK.with(|b| std::mem::take(&mut b.borrow_mut().head_bind)) {
        HeadBindNote::One(b, v) if b == byte => Ok(v),
        _ => Err(cav::NAME_OEND_HEAD.to_string()),
    }
}

/// Record the exact verifier-built `x0` linear claim pushed by `classa_p7_c1b::bind_oend` so
/// `classa_p7_c1b::check_all` can bind the single `O_end` home reader to it after all claims arrive.
pub(crate) fn p7_record_oend_x0(cell: u64, claim_bytes: Vec<u8>) -> Result<(), String> {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        if b.oend_x0.is_some() {
            return Err(format!("{}: x0 claim recorded twice", cav::NAME_CLASS_A_HOME_OPEN));
        }
        b.oend_x0 = Some((cell, claim_bytes));
        Ok(())
    })
}

/// P2-D (V5): record the gather closing once per proof. A second record is refused (the name is the caller's).
#[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
pub(crate) fn p7_record_gather_x0(g: GatherX0) -> Result<(), String> {
    P7_BOOK.with(|b| {
        let mut b = b.borrow_mut();
        if b.gather_x0.is_some() {
            return Err("gather x0 closing recorded twice".to_string());
        }
        b.gather_x0 = Some(g);
        Ok(())
    })
}

#[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
pub(crate) fn p7_gather_x0_expected() -> Option<GatherX0> {
    P7_BOOK.with(|b| b.borrow().gather_x0.clone())
}

/// Expected `(cell, claim_bytes)` of the verifier-built `x0` claim at `O_end`.
pub(crate) fn p7_oend_x0_expected() -> Option<(u64, Vec<u8>)> {
    P7_BOOK.with(|b| b.borrow().oend_x0.clone())
}

/// Whether `p7_settle` completed cleanly for the proof in flight.
pub(crate) fn p7_is_settled() -> bool {
    P7_BOOK.with(|b| b.borrow().settled)
}

/// End of a proof (the verifier driver is taken): drop the part 7 record of the thread.
pub fn p7_reset() {
    P7_BOOK.with(|b| *b.borrow_mut() = P7Book::default());
}

pub fn p7_settle(n_layers: u32, byte: u8) -> Result<(), String> {
    let bad = |why: String| Err(format!("{}: {why}", cav::NAME_CLASS_A_TERM));
    let (layers, checked, prod_layers, verified) = P7_BOOK.with(|b| {
        let b = b.borrow();
        (
            b.contrib.keys().copied().collect::<Vec<u32>>(),
            b.layers_checked.clone(),
            b.producers
                .keys()
                .chain(b.x7_producers.keys())
                .map(|&(l, _)| l)
                .collect::<Vec<u32>>(),
            b.verified.clone(),
        )
    });
    if let Some(&l) = layers.iter().chain(&prod_layers).chain(verified.keys().map(|(l, _)| l)).find(|&&l| l >= n_layers) {
        return bad(format!("layer {l} of {n_layers}"));
    }
    for l in 0..n_layers {
        if !layers.contains(&l) {
            return bad(format!("layer {l} has no part 7 contribution"));
        }
        if !checked.contains(&l) {
            return bad(format!("layer {l} claim list was not checked for part 7 readers"));
        }
        for ty in cav::CODE_TYS {
            let want = take_unified_closing(l, ty, n_layers)?;
            let Some(got) = verified.get(&(l, ty)) else {
                return bad(format!("closing ({l}, {ty:?}) has no verified producer claim"));
            };
            let want_next = ty == cav::CodeTy::Bf16 && l + 1 < n_layers;
            if got.has_next != want_next {
                return bad(format!("closing ({l}, {ty:?}) cross-layer carry mismatch"));
            }
            cav::check_unified_closing(byte, &want, &got.places, &cav::Opts::default())
                .map_err(|r| format!("{}: closing ({l}, {ty:?})", r.name()))?;
        }
    }
    P7_BOOK.with(|b| b.borrow_mut().settled = true);
    Ok(())
}

/// The booked contribution of `layer` (read only: tests).
#[cfg(any(test, feature = "test-support"))]
pub fn p7_contribution(layer: u32) -> Option<cav::LayerContrib> {
    P7_BOOK.with(|b| b.borrow().contrib.get(&layer).cloned())
}
