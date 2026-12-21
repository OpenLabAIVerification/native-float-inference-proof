//! MV2a (DEV, not of record): the masked arms of the Rowscale, Hadamard and
//! Batch verifiers, bound to MV2's unit core (`masked_arm`) on the port
//! transcript through the `TView` framing. The arm runs only when the
//! masked-port switch is on or the proof carries a masked block: a proof with
//! a block under a switch that is off is refused by name.
use super::masked_arm::{MaskRefusal, MaskedOut, MaskedUnit};
#[cfg(test)]
use super::{absorb_row_scales, eq_weights_ext, lift, B};
use super::{eq_at, E};
use crate::matmul::EvalClaim;
use crate::skel::v4v::{Refused, V4Site};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use std::cell::{Cell, RefCell};

/// What a masked port unit sends after the clear fields are emptied (D23 (2),
/// (4), (5)): `mu_t`, the form (b) rounds, the masked finals.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskedPort {
    pub mu_t: E,
    pub rounds: Vec<Vec<E>>,
    pub finals: Vec<E>,
}

pub const NAME_CLEAR_ROUNDS: &str = "clear rounds in a masked unit";
pub const NAME_ARITY: &str = "masked unit claim arity";
pub const NAME_RS_LINK: &str = "masked rowscale with committed scales";
/// C1a (M-X81 a, CC-47): the one statement byte at which the row scales stay in clear and
/// the committed-scale link is off. Never read from the environment.
pub const RS_LINK_OFF_BYTE: u8 = zkml_verifier::fasr_next::STMT_DEV;
/// Z2-A1: the C1b byte at which the same clear-scale form stands, while part 5 is on CLEAR_AT_C1B.
pub const RS_LINK_OFF_BYTE_C1B: u8 = zkml_verifier::fasr_next::STMT_DEV_C1B;

pub fn rs_link_off(stmt: u8) -> bool {
    stmt == RS_LINK_OFF_BYTE
}
/// True only at `RS_LINK_OFF_BYTE_C1B` (0xF5).
pub fn rs_link_off_c1b(stmt: u8) -> bool {
    stmt == RS_LINK_OFF_BYTE_C1B
}
/// The clear-scale form stands at 0xF4 and at 0xF5 (where [`c1b_gate`] on part 5 refuses it by
/// name once the part is off CLEAR_AT_C1B). The verifier call sites key on this one.
pub fn rs_link_off_part_f(stmt: u8) -> bool {
    rs_link_off(stmt) || rs_link_off_c1b(stmt)
}
/// The prove-log line of the no-link form.
pub const RS_LINK_OFF_LINE: &str = "[V4] C1a: row scales in clear, committed-scale link off at 0xF4 (CC-47)";
pub const NAME_FINALS_LEN: &str = "masked unit finals count";

/// The closing of one verified masked unit, for the layer T2 (D20, MLIN).
#[derive(Clone, Debug, PartialEq)]
pub struct Closing {
    pub site: &'static str,
    pub eps: E,
    pub point: Vec<E>,
    pub v: E,
    pub sigma: E,
    pub kappas: Vec<E>,
    /// The masked finals as sent (1 scalar claim each, P-CLAIM-99).
    pub finals: Vec<E>,
    /// The layer of the port body that holds the unit (v4port::set_layer).
    pub layer: Option<u32>,
    /// Form (b) inputs bound to earlier finals: (source index in the layer, final, alpha^i).
    pub edges: Vec<(usize, usize, E)>,
    /// Form (b): final `a` is the bound input of a later unit (no scalar claim of its own).
    pub bound: Vec<bool>,
    /// Form (b): the first refusal of `bind_inputs` at this receiver (read at layer end).
    pub edge_err: Option<String>,
    /// C1a class A: the call site (the kind when unsited), the clear value per final, and
    /// the unit's fold challenge (zero when no final is clear).
    pub call: &'static str,
    pub clear: Vec<Option<E>>,
    pub fold: E,
    /// d'_j of each round (degs_ts): the block form of round j (MSCDEG layout).
    pub degs: Vec<usize>,
}

pub mod rowscale;
pub mod vf;
pub mod rsl_c1b;
pub mod classc_c1b;
pub use rowscale::rowscale;
pub use vf::*;
use vf::mark_clear;

/// Class B finals of 1 layer (128 scores_mm.0, 128 scores_mm.1, 32 av_mm.1, 3 norm edges).
/// Cross-check only: the count a layer binds is the length of `formb_edge_list`.
pub const FORMB_B_PER_LAYER: usize = 291;
pub const NAME_EDGE_COUNT: &str = "form (b): class B final count of the layer";
pub const NAME_EDGE_TWICE: &str = "form (b): a bound final cell is not in exactly 1 claim";
pub const NAME_EDGE_SITE: &str = "form (b): a unit is not the public unit of its place";
pub const NAME_EDGE_UNBOUND: &str = "form (b): a class B final is not bound by its receiving unit";

/// 1 class B edge: (source unit, final, receiving unit, input port), units by place in layer.
pub type FormbEdge = (usize, usize, usize, usize);

#[cfg(test)]
thread_local! {
    pub(crate) static B_PER_LAYER_TEST: Cell<Option<usize>> = const { Cell::new(None) };
    /// A toy layer's public units (verifier sites) and edge list.
    pub(crate) static EDGES_TEST: RefCell<Option<(Vec<&'static str>, Vec<FormbEdge>)>> = const { RefCell::new(None) };
}
/// The class B count cross-check: 291 (a unit test may set its toy layer's count).
pub fn formb_b_per_layer() -> usize {
    #[cfg(test)]
    if let Some(n) = B_PER_LAYER_TEST.with(|c| c.get()) {
        return n;
    }
    FORMB_B_PER_LAYER
}

/// The port units of 1 layer in the public order of msc_route::port_layer_list, every
/// optional unit present (256): the shared list; msc_route tests that both are equal.
pub fn port_units() -> Vec<&'static str> {
    let mut v = vec!["swiglu", "normed_batch", "normed_wide_join", "mlp_norm", "x2_batch"];
    for _ in 0..32 {
        v.extend(["av_mm", "scores_mm", "scores_mm", "scores_mm", "scores_mm", "q_join", "q_rope"]);
    }
    for _ in 0..8 {
        v.extend(["k_batch", "k_rope", "v_batch"]);
    }
    v.extend(["n1_batch", "n1_norm", "x_batch"]);
    v
}

/// The verifier site of a port unit (the `site` of its Closing).
pub fn verifier_site(unit: &str) -> &'static str {
    match unit {
        "swiglu" => "hadamard",
        "av_mm" | "scores_mm" => "mm",
        "q_rope" | "k_rope" => "rope",
        "mlp_norm" | "n1_norm" => "rowscale",
        _ => "batch",
    }
}

/// The public class B edges of 1 full layer (291). Head h reads kv group h / 4. Ports:
/// q_join of h reads scores_mm j at j; k_batch of g reads scores_mm j of head h at
/// 4 (h mod 4) + j; v_batch of g reads av_mm.1 of h at h mod 4; mlp_norm reads
/// normed_wide_join.0 at 0; x2_batch and x_batch read their norm at 1 (after the residual).
pub fn formb_edge_list_full() -> Vec<FormbEdge> {
    let head = |h: usize| 5 + 7 * h;
    let kv = |g: usize| 5 + 7 * 32 + 3 * g;
    let mut e = vec![(2, 0, 3, 0), (3, 0, 4, 1), (254, 0, 255, 1)];
    for h in 0..32 {
        for j in 0..4 {
            e.push((head(h) + 1 + j, 0, head(h) + 5, j));
            e.push((head(h) + 1 + j, 1, kv(h / 4), 4 * (h % 4) + j));
        }
        e.push((head(h), 1, kv(h / 4) + 2, h % 4));
    }
    e
}

/// The public units (verifier sites) and edges of the layer.
pub fn formb_layer() -> (Vec<&'static str>, Vec<FormbEdge>) {
    #[cfg(test)]
    if let Some(x) = EDGES_TEST.with(|c| c.borrow().clone()) {
        return x;
    }
    (port_units().iter().map(|u| verifier_site(u)).collect(), formb_edge_list_full())
}

/// Form (b): bind the inputs (claim value, alpha^i) of the unit just closed at `dest` by
/// tuple: each listed edge into this place binds its port to its source final, which
/// must equal the input value (else NAME_EDGE_SITE). A final not in the list is never bound.
fn bind_inputs(dest: &str, inputs: &[(E, E)]) {
    if !statement() {
        return;
    }
    let (sites, list) = formb_layer();
    CLOSINGS.with(|c| {
        let mut cl = c.borrow_mut();
        let Some(me) = cl.len().checked_sub(1) else { return };
        let layer = cl[me].layer;
        // a head unit (Z2-B) has no form (b) edge: its inputs are the claims of the head proof
        if layer.is_none() || layer == Some(crate::skel::mask_slot::HEAD_PORT_LAYER) {
            return;
        }
        let idx: Vec<usize> = (0..=me).filter(|&i| cl[i].layer == layer).collect();
        let place = idx.len() - 1;
        let mut err = None;
        if sites.get(place) != Some(&dest) {
            err = Some(format!("{NAME_EDGE_SITE}: place {place} is {dest}"));
        }
        let mut got: Vec<(usize, usize, E)> = Vec::new();
        for &(s, a, _, p) in list.iter().filter(|x| x.2 == place) {
            if err.is_some() {
                break;
            }
            let Some(&(value, w)) = inputs.get(p) else { continue };
            let src = idx.get(s).filter(|_| s < place).map(|&i| &cl[i]);
            match src.and_then(|x| x.finals.get(a).map(|f| (*f, x.bound[a] || x.clear[a].is_some()))) {
                Some((f, false)) if f == value => got.push((s, a, w)),
                Some((_, true)) => err = Some(format!("{NAME_EDGE_TWICE}: final {s}.{a}")),
                _ => err = Some(format!("{NAME_EDGE_SITE}: input {place}.{p} is not the final {s}.{a} of its tuple")),
            }
        }
        for &(s, a, _) in &got {
            cl[idx[s]].bound[a] = true;
        }
        cl[me].edges = got;
        cl[me].edge_err = err;
    });
}

/// Form (b) at layer end: every closing is the public unit of its place, no receiver
/// refused, every listed edge is bound, and the list has its cross-check count.
pub fn formb_layer_check(cl: &[Closing]) -> Result<usize, String> {
    let (sites, list) = formb_layer();
    if let Some(e) = cl.iter().find_map(|c| c.edge_err.clone()) {
        return Err(e);
    }
    let have: Vec<&str> = cl.iter().map(|c| c.site).collect();
    if have != sites {
        return Err(format!("{NAME_EDGE_SITE}: {} units, list has {}", have.len(), sites.len()));
    }
    if let Some(&(s, a, d, p)) = list.iter().find(|&&(s, a, _, _)| cl[s].bound.get(a) != Some(&true)) {
        return Err(format!("{NAME_EDGE_UNBOUND}: {s}.{a} -> {d}.{p}"));
    }
    let nb = bound_count(cl);
    if nb != list.len() || list.len() != formb_b_per_layer() {
        return Err(format!("{NAME_EDGE_COUNT}: {nb} bound, list {}, expected {}", list.len(), formb_b_per_layer()));
    }
    Ok(nb)
}

/// Count of bound finals in `cl` (1 layer).
pub fn bound_count(cl: &[Closing]) -> usize {
    cl.iter().map(|c| c.bound.iter().filter(|&&b| b).count()).sum()
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static BYTE: Cell<u8> = const { Cell::new(0) };
    static CLOSINGS: RefCell<Vec<Closing>> = const { RefCell::new(Vec::new()) };
    static E5_NOTES: RefCell<std::collections::BTreeMap<(u32, usize), E5Note>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
    /// Layer -> `(place, q)` of each `av_mm` final 0 that `closing_claims` homed at the Den.
    static AV_HOMED: RefCell<std::collections::BTreeMap<u32, std::collections::BTreeSet<(usize, u64)>>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
}

pub fn take_av_homed(l: u32) -> Vec<(usize, u64)> {
    AV_HOMED.with(|m| m.borrow_mut().remove(&l).map(|s| s.into_iter().collect()).unwrap_or_default())
}

/// Exact 0xF6 E5 (`R-E5`): the scores_mm closing of block `block` of head `head` ran on the
/// masked score; `w` holds `(q, c_inv s)` of its 3 score masks in the order `[sm, lo, hi]`.
#[derive(Clone, Debug, PartialEq)]
pub struct E5Note {
    pub head: usize,
    pub block: usize,
    pub w: [(u32, E); 3],
}

/// 1 E5 closing that `closing_claims` keeps out of `lin`: its claim `L2` (no score mask term),
/// the groups `qs` and the term weights `coefs` of the 3 score masks, both `[lo, hi, sm]`.
#[derive(Clone, Debug, PartialEq)]
pub struct E5Closing {
    pub layer: u32,
    pub place: usize,
    pub head: usize,
    pub block: usize,
    pub qs: [u32; 3],
    pub coefs: [E; 3],
    pub claim: crate::fasr_next::msc::LinClaim<E>,
}

pub const NAME_E5_NOTE: &str = "0xF6 E5 score note is off its scores_mm closing or noted twice";

/// Note the E5 score masks on the scores_mm closing just pushed (exact 0xF6 only).
pub fn note_e5_score(head: usize, block: usize, w: [(u32, E); 3]) -> Result<(), String> {
    let b = statement_byte();
    if !zkml_verifier::fasr_next::is_v6zk(b) {
        return Err(format!("{NAME_E5_NOTE}: statement byte {b:#x}"));
    }
    let (layer, place, _) = last_closing_info().ok_or(NAME_E5_NOTE)?;
    let site = CLOSINGS.with(|c| c.borrow().last().map(|x| x.site));
    let want = 5 + 7 * head + 1 + block;
    if block >= 4 || place != want || site != Some("mm") || port_units().get(place) != Some(&"scores_mm") {
        return Err(format!("{NAME_E5_NOTE}: layer {layer} place {place}, head {head} block {block}"));
    }
    E5_NOTES.with(|n| match n.borrow_mut().entry((layer, place)) {
        std::collections::btree_map::Entry::Occupied(_) => Err(format!("{NAME_E5_NOTE}: layer {layer} place {place} twice")),
        std::collections::btree_map::Entry::Vacant(v) => {
            v.insert(E5Note { head, block, w });
            Ok(())
        }
    })
}

/// The E5 note of the closing at `place` of layer `l`.
pub fn e5_note(l: u32, place: usize) -> Option<E5Note> {
    E5_NOTES.with(|n| n.borrow().get(&(l, place)).cloned())
}

/// How many closings of layer `l` carry an E5 note.
pub fn e5_count(l: u32) -> usize {
    E5_NOTES.with(|n| n.borrow().keys().filter(|k| k.0 == l).count())
}

fn clear_e5_notes(l: Option<u32>) {
    E5_NOTES.with(|n| match l {
        Some(l) => n.borrow_mut().retain(|k, _| k.0 != l),
        None => n.borrow_mut().clear(),
    });
}

/// The masked-port statement switch (default off: flag-off bytes and paths
/// are unchanged). Keyed on is_part_f via `set_statement_byte` (OWED: call at the verify entry).
pub fn set_statement(on: bool) {
    ON.with(|c| c.set(on));
}
/// Switch from the statement byte (SB14[8]): on only at the Part F DEV byte.
pub fn set_statement_byte(b: u8) {
    // a new statement is a new proof: the class A home record of the last one never carries over
    vf::clear_class_a_homed();
    clear_e5_notes(None);
    AV_HOMED.with(|m| m.borrow_mut().clear());
    BYTE.with(|c| c.set(b));
    set_statement(zkml_verifier::fasr_next::is_part_f(b));
}
pub fn statement() -> bool {
    ON.with(|c| c.get())
}
/// The adopted statement byte as set by `set_statement_byte`.
pub fn statement_byte() -> u8 {
    BYTE.with(|c| c.get())
}
/// C1a (CC-40, M-X73 B): the sites whose batch stays clear under Part F (closed list, P-CLAIM-191).
pub const CLEAR_AT_C1A: &[&str] = &["logit_row_batch", "rowscale_batch"];
/// C1a (P-CLAIM-293): the B1 stub units of `mlp.h`, decoded plain (no tail), keyed on the
/// public statement (form B1 at version 4), never on a tag in the bytes.
pub const EMPTY_STUB_AT_C1A: &[&str] = &["mlp.h.exhibit_join", "mlp.h.down", "mlp.h.up"];
pub const NAME_TAIL_OMITTED: &str = "masked tail omitted at a unit the closed list marks masked";
/// The prover adopted the Part F statement byte (SB14 byte 8); no read of the switch.
pub fn adopted_part_f() -> bool {
    crate::skel::sb13().is_some_and(|s| s.get(8).copied().is_some_and(zkml_verifier::fasr_next::is_part_f))
}
/// Put-time key: the verifier's switch or the prover's adopted byte.
pub fn put_armed() -> bool {
    statement() || adopted_part_f()
}
/// Reader key of a B1 stub unit: plain decode, no tail (public statement only).
pub fn stub_decode() -> bool {
    statement() && crate::skel::silu_swap_on()
}
/// Reader key of a clear site: plain decode, no tail (closed list CLEAR_AT_C1A). At 0xF5 a site
/// whose part is off CLEAR_AT_C1B is a masked head unit (Z2-B): it has a tail.
pub fn clear_decode(site: &str) -> bool {
    statement() && CLEAR_AT_C1A.contains(&site) && !head_masked_at(statement_byte(), site)
}

pub fn head_masked_at(stmt: u8, site: &str) -> bool {
    zkml_verifier::fasr_next::c1b_family(stmt) && part_of_clear_site(site).is_some_and(|p| !c1b_listed_at(stmt, p))
}
/// [`head_masked_at`] at the byte in force: the verifier's switch, else the prover's adopted byte.
pub fn head_masked(site: &str) -> bool {
    let b = if statement() { Some(statement_byte()) } else { crate::skel::sb13().and_then(|s| s.get(8).copied()) };
    b.is_some_and(|b| head_masked_at(b, site))
}
/// The head site as the static name of the codec (closing tag), `None` for a layer site.
pub fn head_site_static(site: &str) -> Option<&'static str> {
    crate::skel::mask_slot::HEAD_SITE_NAMES.iter().copied().find(|s| *s == site)
}
/// Mark the last closing of the thread as the head unit of `site` (Z2-B): the closing took the
/// head layer key during `batch_at`, this names its call so the O_end binder can place it.
pub fn tag_last_closing(site: &'static str) -> bool {
    CLOSINGS.with(|c| match c.borrow_mut().last_mut() {
        Some(x) if x.layer == Some(crate::skel::mask_slot::HEAD_PORT_LAYER) => {
            x.call = site;
            true
        }
        _ => false,
    })
}
pub const NAME_MASKED_AT_CLEAR_SITE: &str = "masked batch at a C1a clear site";
pub const NAME_CLEAR_BYTE: &str = "clear batch outside the DEV statement byte";
pub const NAME_CLEAR_SITE: &str = "clear batch at a site not in the C1a clear list";
pub const NAME_CLEAR_LAYER: &str = "clear batch inside a layer scope";
/// Is a clear batch at `site` allowed? Byte must be a Part F byte (0xF4, 0xF5 or 0xF6), site in the
/// list, no layer current; at 0xF5 the part of the site (1 or 2) must also be on CLEAR_AT_C1B and
/// at 0xF6 never (the list is empty): refused by its name.
pub fn clear_site_check(stmt: u8, site: &str, layer: Option<u32>) -> Result<(), &'static str> {
    if !zkml_verifier::fasr_next::is_part_f(stmt) {
        return Err(NAME_CLEAR_BYTE);
    }
    if !CLEAR_AT_C1A.contains(&site) {
        return Err(NAME_CLEAR_SITE);
    }
    if let Some(p) = part_of_clear_site(site) {
        c1b_gate_byte(stmt, p)?;
    }
    if layer.is_some() {
        return Err(NAME_CLEAR_LAYER);
    }
    Ok(())
}
/// Statement bytes 5 and 6 refuse the clear form by name (M-X73 (a)).
pub fn bytes_5_6() -> bool {
    matches!(BYTE.with(|c| c.get()), 5 | 6)
}
/// The thread's statement byte (set at SB14), the layer in scope from v4port.
pub fn clear_site_ok(site: &str) -> Result<(), &'static str> {
    clear_site_check(BYTE.with(|c| c.get()), site, crate::skel::v4port::current_layer())
}
pub const NAME_CLOSING_UNBOUND: &str = "masked port closings not bound to the layer slot";
/// A shape-only refusal: the public main oracle size has no layer slot.
pub const NAME_SLOT_SHAPE: &str = "masked port main oracle has no layer slot";

/// Until MLIN's D20 map turns a closing into its linear claim (sigma = S(g) at
/// weight 1 + 1 scalar claim per final, P-CLAIM-99), a closing is refused.
pub fn unbound_closings(n: usize) -> Result<(), String> {
    if n == 0 { Ok(()) } else { Err(format!("{NAME_CLOSING_UNBOUND}: {n}")) }
}

/// The layer slot base of a `2^log_n` main oracle; no slot is refused by name.
pub fn layer_slot_base(log_n: u32) -> Result<u64, String> {
    crate::skel::mask_slot::slot_base_checked(log_n).ok_or_else(|| format!("{NAME_SLOT_SHAPE}: 2^{log_n} cells"))
}

/// The oracle of the layer main commitment in a layer linear claim (D20).
pub const ORACLE_LAYER_MAIN: u32 = 1;
pub const NAME_CLOSING_LAYER: &str = "masked port closing outside a layer body";
pub const NAME_CLOSING_NONE: &str = "a masked layer has no linear claims (RED-MC1)";
pub const NAME_CLOSING_SHAPE: &str = "masked port closing shape";
/// A round degree with no mask block form (d0 D13 table: 2..=7).
pub const NAME_MASK_DEGREE: &str = "mask block degree has no form";
/// Top round degree with a mask block form (d0 D13).
pub const MASK_DEGREE_TOP: usize = 7;

/// Refuses by name a round degree outside 2..=MASK_DEGREE_TOP.
pub fn check_mask_degrees(degs: &[usize]) -> Result<(), String> {
    match degs.iter().position(|d| !(2..=MASK_DEGREE_TOP).contains(d)) {
        Some(j) => Err(format!("{NAME_MASK_DEGREE}: round {j} degree {}", degs[j])),
        None => Ok(()),
    }
}

/// Closing terms of the round block at `at` of degree `d` (MSCDEG layout):
/// form D at 2; at 3..=7 the degree-aware block, checked by `check_block`.
pub fn round_block(g: E, d: usize, at: u64) -> Result<Vec<crate::fasr_next::msc::LinTerm<E>>, String> {
    round_block_with(&mut None, g, d, at)
}

/// [`round_block`] with the form D constants kept in `kc` by the caller: the
/// first round of degree 2 makes them (and refuses as `round_block` does when
/// it cannot), the later rounds reuse them.
pub fn round_block_with(
    kc: &mut Option<crate::fasr_next::msc::BlockConsts<E>>,
    g: E,
    d: usize,
    at: u64,
) -> Result<Vec<crate::fasr_next::msc::LinTerm<E>>, String> {
    use super::masked_arm::block;
    check_mask_degrees(&[d])?;
    if d == 2 {
        if kc.is_none() {
            *kc = crate::fasr_next::msc::block_consts::<E>();
        }
        let mut t = kc
            .as_ref()
            .and_then(|k| crate::fasr_next::msc::block_terms_with(k, g, at))
            .ok_or("masked port closing: block term")?;
        for x in t.iter_mut() {
            x.oracle = ORACLE_LAYER_MAIN;
        }
        return Ok(t);
    }
    let (ne, _) = block::block_shape(d).map_err(|w| format!("{NAME_MASK_DEGREE}: {w}"))?;
    let terms = block::block_terms(g, ne);
    crate::skel::v4v::masked_arm::check_block(g, d, &terms).map_err(|r| r.why)?;
    Ok(terms
        .into_iter()
        .map(|(point, coef)| crate::fasr_next::msc::LinTerm { oracle: ORACLE_LAYER_MAIN, offset: at, log_size: (ne + 2) as u32, point, coef })
        .collect())
}

/// Closing terms of an O_end round block (oracle 6) at `at` of degree `d`.
pub fn round_block_oend(g: E, d: usize, at: u64) -> Result<Vec<crate::fasr_next::msc::LinTerm<E>>, String> {
    let mut t = round_block_with(&mut None, g, d, at)?;
    for x in &mut t {
        x.oracle = crate::fasr_next::msc::ORACLE_BOUNDARY;
    }
    Ok(t)
}

/// Copy tie kind of a round block of degree `d`: 16 cells up to 3, else 32.
pub fn round_tie_kind(d: usize) -> crate::fasr_next::msc::TieKind {
    if d <= 3 {
        crate::fasr_next::msc::TieKind::Block
    } else {
        crate::fasr_next::msc::TieKind::Block32
    }
}

/// The scalar claim of 1 masked final (Z-L7, P-CLAIM-99): the home cell is
/// scalar group `q` of the layer slot; the claim `V~ + kappa m = value` still
/// needs the consumer's `V~` term (MLIN / MGLUE hook, OWED).
#[derive(Clone, Debug, PartialEq)]
pub struct FinalScalar {
    pub layer: u32,
    pub q: u64,
    pub cell: u64,
    pub kappa: E,
    pub value: E,
}

/// Verifier-built layer claims of the closings (D20 order), per layer:
/// 1 linear claim per unit, `sigma` at weight 1 on the block terms of its
/// rounds (frame cells of oracle 1), and 1 scalar record per final. Round and
/// scalar indices count over the units of the layer in verify order.
pub struct ClosingClaims {
    pub lin: Vec<(u32, crate::fasr_next::msc::LinClaim<E>)>,
    pub finals: Vec<FinalScalar>,
    /// Form (b): (layer, scalar cell) of each bound final; its term sits in the receiver's sigma.
    pub bound: Vec<(u32, u64)>,
    /// C1a: (layer, scalar cell) of each clear class A final; its term sits in its own sigma.
    pub folded: Vec<(u32, u64)>,
}

pub const NAME_FINAL_NO_CONSUMER: &str = "masked final consumer claim missing";
pub const NAME_FINAL_NO_CELL: &str = "masked final scalar cell not opened";
pub const NAME_FINAL_CELL: &str = "masked final scalar cell is not group q of the layer slot";
pub const NAME_FINAL_MISMATCH: &str = "masked final scalar claim mismatch";
pub const NAME_FINAL_NONE: &str = "masked finals: nothing to check";
pub const NAME_FINAL_EXTRA: &str = "masked final extra scalar claim not owned by a final";
pub const NAME_FINAL_PARTITION: &str = "masked finals of the layer not split once into folded, bound and residual";

/// Finals of 1 layer of the public port schedule: 2 per mm and hadamard unit, else 1 (417).
pub fn finals_per_layer() -> usize {
    formb_layer().0.iter().map(|s| if matches!(*s, "mm" | "hadamard") { 2 } else { 1 }).sum()
}

/// Per layer, every final q of the public schedule is in exactly 1 of folded, bound
/// and finals, and nothing else is. Returns the count of finals checked.
pub fn final_partition(cc: &ClosingClaims, log_n: u32) -> Result<usize, String> {
    use crate::skel::mask_slot::scal_group_cell;
    let n = finals_per_layer();
    let mut by: std::collections::BTreeMap<u32, Vec<u64>> = Default::default();
    for f in &cc.finals {
        by.entry(f.layer).or_default().push(f.cell);
    }
    for &(l, cell) in cc.bound.iter().chain(&cc.folded) {
        by.entry(l).or_default().push(cell);
    }
    if by.is_empty() || n == 0 {
        return Err(format!("{NAME_FINAL_PARTITION}: no final"));
    }
    layer_slot_base(log_n)?;
    // L2b: a homed class C final (part 8 masked) has no layer cell claim: its home is at O_end
    classc_c1b::class_c_check()?;
    let homed = classc_c1b::homed_qs();

    let p7 = p7_homed_qs();

    let av = av_den_homed_qs();
    let mut want: Vec<u64> =
        (0..n as u64).filter(|q| !homed.contains(q) && !p7.contains(q) && !av.contains(q)).map(|q| scal_group_cell(log_n, q)).collect();
    want.sort_unstable();
    for (l, have) in by.iter_mut() {
        have.sort_unstable();
        if *have != want {
            return Err(format!("{NAME_FINAL_PARTITION}: layer {l} has {} cells, {n} public finals", have.len()));
        }
    }
    Ok(n * by.len())
}

/// Check `value == V~ + kappa m` for every final (Z-L7, P-CLAIM-99). `consumer`
/// gives `V~` from the claim that reads the final; `opened(layer, cell)` gives
/// the opened scalar cell `m` of that layer's slot. Returns the count checked.
pub fn check_final_scalars(
    cc: &ClosingClaims,
    log_n: u32,
    consumer: impl Fn(&FinalScalar) -> Option<E>,
    opened: impl Fn(u32, u64) -> Option<E>,
) -> Result<usize, String> {
    if cc.finals.is_empty() {
        return Err(NAME_FINAL_NONE.into());
    }
    layer_slot_base(log_n)?;
    for f in &cc.finals {
        if f.cell != crate::skel::mask_slot::scal_group_cell(log_n, f.q) {
            return Err(format!("{NAME_FINAL_CELL}: layer {} q {}", f.layer, f.q));
        }
        let v = consumer(f)
            .ok_or_else(|| format!("{NAME_FINAL_NO_CONSUMER}: layer {} q {}", f.layer, f.q))?;
        let m = opened(f.layer, f.cell)
            .ok_or_else(|| format!("{NAME_FINAL_NO_CELL}: layer {} q {}", f.layer, f.q))?;
        if f.value != v + f.kappa * m {
            return Err(format!("{NAME_FINAL_MISMATCH}: layer {} q {}", f.layer, f.q));
        }
    }
    Ok(cc.finals.len())
}

/// `2^-k` in the extension (`k < 64`): the table of base inverses; the same element as the inverse of `E::from(2^k)`.
fn inv_two_pow(k: usize) -> Result<E, String> {
    use ark_ff::Field;
    match crate::fasr_next::field::inv_pow2_base(k as u64) {
        Some(b) => Ok(crate::goldilocks::lift(b)),
        None => E::from(1u64 << k).inverse().ok_or("2^k not invertible".to_string()),
    }
}

pub fn closing_claims(log_n: u32, cl: &[Closing]) -> Result<ClosingClaims, String> {
    closing_claims_split(log_n, cl).map(|x| x.0)
}

/// The E5 closings of `cl` (exact 0xF6), kept out of `closing_claims(..).lin`: the Den
/// basis change replaces each `L2` by `L2'` (`den_p10_c1b::build_e5_score_consumer_claims`).
pub fn closing_claims_e5(log_n: u32, cl: &[Closing]) -> Result<Vec<E5Closing>, String> {
    closing_claims_split(log_n, cl).map(|x| x.1)
}

fn closing_claims_split(log_n: u32, cl: &[Closing]) -> Result<(ClosingClaims, Vec<E5Closing>), String> {
    use crate::skel::mask_slot::{round_frame_cell_checked, scal_group_cell};
    if cl.is_empty() {
        return Err(NAME_CLOSING_NONE.into());
    }
    layer_slot_base(log_n)?;
    // L2b: with part 8 masked the public layer must be the class C table, else refused (fail closed)
    classc_c1b::class_c_check()?;
    use ark_ff::Field;
    let mut place_of: std::collections::BTreeMap<u32, usize> = Default::default();
    let mut next: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
    let mut out = ClosingClaims { lin: Vec::new(), finals: Vec::new(), bound: Vec::new(), folded: Vec::new() };
    let mut e5 = Vec::new();
    // Form (b): per layer, (closing position in `cl`, first scalar q) in layer order.
    let mut q_of: std::collections::BTreeMap<u32, Vec<(usize, u64)>> = Default::default();
    {
        let mut qn: std::collections::BTreeMap<u32, u64> = Default::default();
        for (i, c) in cl.iter().enumerate() {
            let layer = c.layer.ok_or(NAME_CLOSING_LAYER)?;
            let q = qn.entry(layer).or_default();
            q_of.entry(layer).or_default().push((i, *q));
            *q += c.finals.len() as u64;
        }
    }
    let one = E::one();
    let x = <E as crate::fasr_next::field::ChallengeField>::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    let mut kc = None;
    for c in cl {
        let layer = c.layer.ok_or(NAME_CLOSING_LAYER)?;
        if c.kappas.len() != c.finals.len()
            || c.point.is_empty()
            || c.degs.len() != c.point.len()
            || c.bound.len() != c.finals.len()
            || c.clear.len() != c.finals.len()
        {
            return Err(format!("{NAME_CLOSING_SHAPE}: {} kappas, {} finals, {} rounds, {} degrees", c.kappas.len(), c.finals.len(), c.point.len(), c.degs.len()));
        }
        check_mask_degrees(&c.degs)?;
        let place = {
            let p = place_of.entry(layer).or_default();
            *p += 1;
            *p - 1
        };
        let (r_i, q0) = *next.entry(layer).or_default();
        let mut terms = Vec::new();
        for (j, g) in c.point.iter().enumerate() {
            let at = round_frame_cell_checked(log_n, r_i, j as u64)?;
            terms.extend(round_block_with(&mut kc, *g, c.degs[j], at)?);
        }
        // Form (b): eps_P alpha^i / 2^k_P on the source final's scalar group (A4, A5).
        let inv2k = inv_two_pow(c.point.len())?;
        for &(li, a, w) in &c.edges {
            let &(si, sq) = q_of[&layer].get(li).ok_or_else(|| format!("{NAME_CLOSING_SHAPE}: edge source {li}"))?;
            let src = &cl[si];
            let kappa = *src.kappas.get(a).ok_or_else(|| format!("{NAME_CLOSING_SHAPE}: edge final {a}"))?;
            terms.push(crate::fasr_next::msc::LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: scal_group_cell(log_n, sq + a as u64),
                log_size: 2,
                point: vec![z1, z2],
                coef: c.eps * w * inv2k * kappa * tail,
            });
        }
        // L5 (RCVTERM): eps_P alpha^i kappa_i / 2^k_P on the home group of each masked part 13 input
        // `A_i = c_i + kappa_i m_i` of this batch unit (empty off the live form)
        for t in crate::skel::v4v::msc_ds::p13_receivers::terms(layer, place) {
            terms.push(crate::fasr_next::msc::LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: scal_group_cell(log_n, u64::from(t.q)),
                log_size: 2,
                point: vec![z1, z2],
                coef: c.eps * t.w * inv2k * t.kappa * tail,
            });
        }
        // E1 (S4-01): eps_P alpha^i kappa / 2^k_P on the R-S group of the split mask this unit reads (exact 0xF6 only)
        for (r, w) in crate::fasr_next::rld::s4_batch_terms(layer, place) {
            let t = r
                .sigma_receiver_term_oracle(statement_byte(), log_n, c.eps, c.point.len(), w)
                .map_err(|e| e.to_string())?;
            terms.push(t);
        }
        // C1a fold (M-X91): clear final i adds w_i kappa_i m_i on its own cell, value w_i (fa_i - vf_i).
        let mut value = c.sigma;
        for (i, vf) in c.clear.iter().enumerate() {
            let Some(vf) = vf else { continue };
            if c.bound[i] {
                return Err(format!("{NAME_VF_BOUND}: layer {layer} q {}", q0 + i as u64));
            }
            let w = fold_weight(c.fold, i);
            terms.push(crate::fasr_next::msc::LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: scal_group_cell(log_n, q0 + i as u64),
                log_size: 2,
                point: vec![z1, z2],
                coef: w * c.kappas[i] * tail,
            });
            value += w * (c.finals[i] - *vf);
        }
        let claim = crate::fasr_next::msc::LinClaim { terms, value }.canonical();
        match e5_note(layer, place) {
            Some(n) => {
                let coef = |w: E| c.eps * w * inv2k * tail;
                let ([sm, lo, hi], site) = (n.w, c.site);
                if site != "mm" {
                    return Err(format!("{NAME_E5_NOTE}: layer {layer} place {place} is {site}"));
                }
                e5.push(E5Closing {
                    layer,
                    place,
                    head: n.head,
                    block: n.block,
                    qs: [lo.0, hi.0, sm.0],
                    coefs: [coef(lo.1), coef(hi.1), coef(sm.1)],
                    claim,
                });
            }
            None => out.lin.push((layer, claim)),
        }
        for (i, (k, f)) in c.kappas.iter().zip(&c.finals).enumerate() {
            let q = q0 + i as u64;
            if c.clear[i].is_some() {
                out.folded.push((layer, scal_group_cell(log_n, q)));
                continue;
            }
            if c.bound[i] {
                out.bound.push((layer, scal_group_cell(log_n, q)));
                continue;
            }
            if classc_c1b::homed_at(place, c.site, i) {
                continue; // L2b: its claim is the weight DS home term at O_end
            }
            if p7_homed_at(place, c.site, i) {
                continue;
            }
            if av_den_homed_at(place, c.site, i) {
                AV_HOMED.with(|m| m.borrow_mut().entry(layer).or_default().insert((place, q)));
                continue;
            }
            out.finals.push(FinalScalar { layer, q, cell: scal_group_cell(log_n, q), kappa: *k, value: *f });
        }
        next.insert(layer, (r_i + c.point.len() as u64, q0 + c.finals.len() as u64));
    }
    Ok((out, e5))
}

pub const NAME_CLOSING_DROPPED: &str = "masked port closing dropped from the layer linear claims";
pub const NAME_CLOSING_EXTRA: &str = "layer linear claim on round blocks with no masked port closing";
pub const NAME_CLOSING_ITEM: &str = "masked port closing round block missing from the layer groups";

/// The closings of layer `l`, in verify order; the others stay.
pub fn take_layer_closings(l: u32) -> Vec<Closing> {
    CLOSINGS.with(|c| {
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *c.borrow_mut()).into_iter().partition(|x| x.layer == Some(l));
        *c.borrow_mut() = rest;
        mine
    })
}

/// The closings of layer `l`, in verify order, left in place for the finish.
pub fn layer_closings(l: u32) -> Vec<Closing> {
    CLOSINGS.with(|c| c.borrow().iter().filter(|x| x.layer == Some(l)).cloned().collect())
}

/// How many closings no layer finish has bound yet.
pub fn leftover_closings() -> usize {
    CLOSINGS.with(|c| c.borrow().len())
}

/// One layer's binding (part A, P-CLAIM-99 / D20): every closing's linear
/// claim (`closing_claims`) is in the layer list `have` (canonical encodings,
/// with a flag for a claim whose terms all lie in the round-block region), once;
/// no round-block claim is left over; every round block is a group of the
/// layer (`block_cells`, cells above the slot base). The scalar claims
/// (`finals`) are FINSC's.
pub fn bind_layer_lin(log_n: u32, cl: &[Closing], have: &[(Vec<u8>, bool)], block_cells: &[u64]) -> Result<(), String> {
    let cc = closing_claims(log_n, cl)?;
    bind_layer_lin_with(log_n, cl, &cc, have, block_cells)
}

/// The layer's closings, their `log_n`, and the `closing_claims` of both: what
/// the layer's first reader keeps for the finish (same inputs, same value).
/// Test-support builds only: the verifier of record keeps no claims.
#[cfg(any(test, feature = "test-support"))]
pub type ClosingMemo = (u32, Vec<Closing>, ClosingClaims);

/// `closing_claims(log_n, cl)`, or the claims of `memo` when it was made from
/// this very `log_n` and these very closings (every field equal).
#[cfg(any(test, feature = "test-support"))]
pub fn closing_claims_memo(memo: Option<ClosingMemo>, log_n: u32, cl: &[Closing]) -> Result<ClosingClaims, String> {
    match memo {
        Some((n, c0, cc)) if n == log_n && c0 == cl => Ok(cc),
        _ => closing_claims(log_n, cl),
    }
}

/// [`bind_layer_lin`] after `cc = closing_claims(log_n, cl)`, made by the caller.
pub fn bind_layer_lin_with(log_n: u32, cl: &[Closing], cc: &ClosingClaims, have: &[(Vec<u8>, bool)], block_cells: &[u64]) -> Result<(), String> {
    use crate::skel::mask_slot::round_frame_cell_checked;
    let base = layer_slot_base(log_n)?;
    let mut left: Vec<(Vec<u8>, bool)> = have.to_vec();
    for (_, c) in &cc.lin {
        let enc = c.canonical().encode();
        match left.iter().position(|(h, _)| *h == enc) {
            Some(i) => {
                left.remove(i);
            }
            None => return Err(format!("{NAME_CLOSING_DROPPED}: {} claims for {} closings", have.len(), cl.len())),
        }
    }
    if left.iter().any(|(_, rb)| *rb) {
        return Err(NAME_CLOSING_EXTRA.into());
    }
    let mut r_i = 0u64;
    let mut place_of: std::collections::BTreeMap<Option<u32>, usize> = Default::default();
    for c in cl {
        let p = place_of.entry(c.layer).or_default();
        let place = *p;
        *p += 1;
        // an E5 closing's frames are read by its L2' in the Den list (exact 0xF6)
        let e5 = c.layer.is_some_and(|l| e5_note(l, place).is_some());
        for j in (0..c.point.len() as u64).filter(|_| !e5) {
            let cell = round_frame_cell_checked(log_n, r_i, j)? - base;
            if !block_cells.contains(&cell) {
                return Err(format!("{NAME_CLOSING_ITEM}: cell {cell}"));
            }
        }
        r_i += c.point.len() as u64;
    }
    Ok(())
}

pub fn take_closings() -> Vec<Closing> {
    clear_e5_notes(None);
    CLOSINGS.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// The layer, place (verify order in that layer) and kappas of the last closing pushed.
pub fn last_closing_info() -> Option<(u32, usize, Vec<E>)> {
    CLOSINGS.with(|c| {
        let c = c.borrow();
        let last = c.last()?;
        let layer = last.layer?;
        let place = c.iter().filter(|x| x.layer == Some(layer)).count().checked_sub(1)?;
        Some((layer, place, last.kappas.clone()))
    })
}

/// Test-support only: plant closings into the thread-local verifier closing list.
#[cfg(any(test, feature = "test-support"))]
pub fn plant_closings_for_test(v: Vec<Closing>) {
    CLOSINGS.with(|c| c.borrow_mut().extend(v));
}

/// Does the masked arm run for this proof?
pub fn arm_runs(masked: &Option<MaskedPort>) -> bool {
    statement() || masked.is_some()
}

/// Report a refusal the way the DS arm does, then the caller returns None.
pub fn report<T>(site: &str, r: Result<T, Refused>) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("[V4] REFUSED {} ({site})", e.why);
            None
        }
    }
}

fn shape(why: &str) -> Refused {
    Refused { site: V4Site::Shape, why: why.to_string() }
}

/// d_j = `d` everywhere; D10 v4: each masked atom is its own group, atom g on
/// t_g = r_(n-1-g), round t_g raised to d + 1. `groups` = atoms (finals count).
fn degs_ts(n: usize, d: usize, groups: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    if n < groups {
        return None;
    }
    let mut degs = vec![d; n];
    let ts: Vec<usize> = (0..groups).map(|g| n - 1 - g).collect();
    for &t in &ts {
        degs[t] = d + 1;
    }
    Some((degs, ts))
}

#[allow(clippy::too_many_arguments)]
fn run(
    t: &mut Transcript,
    site: &'static str,
    mp: &Option<MaskedPort>,
    clear_empty: bool,
    claim: E,
    n: usize,
    d: usize,
    finals_len: usize,
    phi: impl Fn(&[E], &[E]) -> E,
) -> Result<MaskedOut, Refused> {
    let st = statement();
    // The gate comes before any event (and before the clear-field screens).
    let mu_t = mp.as_ref().map(|m| m.mu_t);
    super::masked_arm::require_masked(st, mu_t)
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    let m = mp.as_ref().expect("require_masked passed");
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    if m.finals.len() != finals_len {
        return Err(shape(NAME_FINALS_LEN));
    }
    let (degs, ts) = degs_ts(n, d, finals_len)
        .ok_or_else(|| shape(MaskRefusal::RoundCount.name()))?;
    check_mask_degrees(&degs).map_err(|w| shape(&w))?;
    let unit = MaskedUnit { mu_t, rounds: &m.rounds, finals: &m.finals };
    let mut view = crate::fasr_next::tview::TView::new(t);
    let out = crate::skel::v4v::masked_arm::verify_unit(&mut view, st, claim, &degs, &ts, &unit, phi)?;
    // The prover absorbs the masked finals as 1 frame after the rounds.
    #[cfg(test)]
    let skip = tests::ABSORB_OFF.with(|c| c.get());
    #[cfg(not(test))]
    let skip = false;
    if !skip {
        crate::fasr_next::fs::absorb_ext(&mut view, crate::fasr_next::tags::SC_FINALS, &m.finals);
    }
    CLOSINGS.with(|c| {
        c.borrow_mut().push(Closing {
            site,
            eps: out.eps,
            point: out.point.clone(),
            v: out.v,
            sigma: out.sigma,
            kappas: out.kappas.clone(),
            finals: m.finals.clone(),
            layer: crate::skel::v4port::current_layer(),
            edges: Vec::new(),
            bound: vec![false; m.finals.len()],
            edge_err: None,
            call: site,
            clear: vec![None; m.finals.len()],
            fold: E::zero(),
            degs: degs.clone(),
        })
    });
    Ok(out)
}

pub fn hadamard(
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &super::HadamardReduceProof,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    hadamard_at("hadamard", n_vars, h_claim, t, proof)
}

/// The hadamard arm at call `site`: a C1a class A site sends final 0 clear in a_final (vf).
pub fn hadamard_at(
    site: &str,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &super::HadamardReduceProof,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    super::masked_arm::require_masked(statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    if h_claim.point.len() != n_vars {
        return Err(shape(NAME_ARITY));
    }
    let clear = vf_gate(site, "hadamard", 0, !proof.a_final.is_zero())?;
    let clear_b = vf_gate_c(site, "hadamard", 1, !proof.b_final.is_zero())?;
    let clear_empty = proof.sumcheck.round_polys.is_empty()
        && (clear || proof.a_final.is_zero())
        && (clear_b || proof.b_final.is_zero());
    let phi = |pt: &[E], f: &[E]| eq_at(&h_claim.point, pt) * f[0] * f[1];
    let out = run(t, "hadamard", &proof.masked, clear_empty, h_claim.value, n_vars, 3, 2, phi)?;
    s4_read_unit1(h_claim)?;
    let m = proof.masked.as_ref().expect("gated");
    let vf: Vec<(usize, E)> = [(clear, 0, proof.a_final), (clear_b, 1, proof.b_final)]
        .into_iter()
        .filter_map(|(c, a, v)| c.then_some((a, v)))
        .collect();
    if !vf.is_empty() {
        mark_clear(t, site, &vf);
    }
    let a_value = if clear { proof.a_final } else { m.finals[0] };
    let b_value = if clear_b { proof.b_final } else { m.finals[1] };
    Ok((
        EvalClaim { point: out.point.clone(), value: a_value },
        EvalClaim { point: out.point, value: b_value },
    ))
}

pub fn batch(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &super::BatchClaimsProof,
) -> Result<EvalClaim<E>, Refused> {
    batch_at("batch", n_vars, claims, t, proof)
}

/// The batch arm at call `site`: a C1a class A site sends its final clear in f_final (vf).
pub fn batch_at(
    site: &str,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &super::BatchClaimsProof,
) -> Result<EvalClaim<E>, Refused> {
    super::masked_arm::require_masked(statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    if claims.is_empty() || claims.iter().any(|c| c.point.len() != n_vars) {
        return Err(shape(NAME_ARITY));
    }
    let clear = vf_gate(site, "batch", 0, !proof.f_final.is_zero())?;
    let clear_empty = proof.sumcheck.round_polys.is_empty() && (clear || proof.f_final.is_zero());
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    crate::stark::attn::ext::absorb_eval_claims(t, claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(t);
    let mut power = E::one();
    let mut target = E::zero();
    let mut ins = Vec::with_capacity(claims.len());
    for c in claims {
        target += power * c.value;
        ins.push((c.value, power));
        power *= alpha;
    }
    let phi = |pt: &[E], f: &[E]| {
        let mut wp = E::zero();
        let mut pw = E::one();
        for c in claims {
            wp += pw * eq_at(&c.point, pt);
            pw *= alpha;
        }
        wp * f[0]
    };
    let out = run(t, "batch", &proof.masked, true, target, n_vars, 2, 1, phi)?;
    if clear {
        mark_clear(t, site, &[(0, proof.f_final)]);
    }
    bind_inputs("batch", &ins);
    // L5 (RCVTERM): an input that is a masked part 13 final keeps its receiver term for `closing_claims`
    // (inert off the live form of part 13)
    if let Some((layer, place)) = last_closing_place() {
        crate::skel::v4v::msc_ds::p13_receivers::note_batch(layer, place, claims, &ins)?;
        // E1 (S4-01): at exact 0xF6 the staged `x2` / `x` branch of the split `X3` / `X2` receiver is read here once
        crate::fasr_next::rld::s4_note_batch(statement_byte(), site, layer, place, claims, &ins)
            .map_err(|e| Refused { site: V4Site::Statement, why: e.to_string() })?;
    }
    s4_read_unit(claims, &ins)?;
    let m = proof.masked.as_ref().expect("gated");
    let value = if clear { proof.f_final } else { m.finals[0] };
    Ok(EvalClaim { point: out.point, value })
}

/// S4 C6 reader of the port unit just closed (exact `0xF6`): the unit is `port_units()[place]` and its
/// head index the count of same-named units before it; see `rld::s4_note_unit`.
pub(crate) fn s4_read_unit(claims: &[EvalClaim<E>], ins: &[(E, E)]) -> Result<(), Refused> {
    let stmt = statement_byte();
    if !statement() || !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    let Some((layer, place)) = last_closing_place() else { return Ok(()) };
    let units = port_units();
    let Some(&unit) = units.get(place) else { return Ok(()) };
    let idx = units[..place].iter().filter(|&&u| u == unit).count();
    crate::fasr_next::rld::s4_note_unit(stmt, unit, idx, layer, place, claims, ins)
        .map(|_| ())
        .map_err(|e| Refused { site: V4Site::Statement, why: e.to_string() })
}

/// [`s4_read_unit`] of a unit with 1 input claim (weight 1).
pub(crate) fn s4_read_unit1(claim: &EvalClaim<E>) -> Result<(), Refused> {
    s4_read_unit(std::slice::from_ref(claim), &[(claim.value, E::one())])
}

/// `(layer, place)` of the closing just pushed: its layer and its position among the closings of that layer
/// (the place `bind_inputs` and `closing_claims` count). `None` for a head unit or a closing with no layer.
pub(crate) fn last_closing_place() -> Option<(u32, usize)> {
    CLOSINGS.with(|c| {
        let cl = c.borrow();
        let layer = cl.last()?.layer?;
        if layer == crate::skel::mask_slot::HEAD_PORT_LAYER {
            return None;
        }
        Some((layer, cl.iter().filter(|x| x.layer == Some(layer)).count() - 1))
    })
}

pub mod rope;
pub mod mm;
mod c1b;
pub use c1b::*;

#[cfg(test)]
pub(crate) mod tests {
thread_local! {
    /// Test switch: the verifier skips the SC_FINALS absorb (control of the forgery test).
    pub(super) static ABSORB_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
}
