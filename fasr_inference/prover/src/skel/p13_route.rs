use std::cell::RefCell;
use std::collections::BTreeMap;

use ark_ff::Zero;
use zkml_reduction::fasr_next::cast_exact::LayerProof;
use zkml_reduction::fasr_next::field::ChallengeField;
use zkml_reduction::fasr_next::msc::LinTerm;
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::proof_wire as pw;
use zkml_reduction::resident::reduce::masked_port as mp;
use zkml_reduction::skel::v4v::msc_ds;
use zkml_reduction::skel::v4v::msc_ds::p13_receivers::{self, full_units::LayerFullMuTs, RcvTerm};

/// First appended Part 13 port unit index (`req(h)` occupies `256 + h`, `h in 0..32`).
pub const P13_REQ_INST0: u32 = 256;
/// Number of masked requant units per layer (`wo` heads `0..32`).
pub const P13_REQ_COUNT: u32 = 32;
/// Appended Part 13 port unit index for the `mlp.h` IP DS (`down`, `CX-2`).
pub const P13_IP_H_INST: u32 = 288;
/// Total appended Part 13 port units per layer (`32 req + 1 ip_h`).
pub const P13_UNITS_PER_LAYER: u32 = P13_REQ_COUNT + 1;
/// Raised weight DS home scalars per layer (`q = 417..500`, 1 down + 2 gate/up + 32 wo + 32 wq + 8 wk + 8 wv).
pub const P13_WDS_SCALARS_PER_LAYER: u32 = 83;

/// Pinned `O_l` home scalar group indices (`part13_mask` + `p13_receivers` + `wds_home`).
pub const Q_DOWN: u32 = 417;
pub const Q_GATE: u32 = 418;
pub const Q_UP: u32 = 419;
pub const Q_WO0: u32 = 420;
pub const Q_WQ0: u32 = 421;
pub const Q_WK0: u32 = 484;
pub const Q_WV0: u32 = 485;
pub const Q_LAYER_END: u32 = Q_DOWN + P13_WDS_SCALARS_PER_LAYER; // 500

/// Refusal names (fail-closed prover guards).
pub const NAME_P13_ROUTE_HOME: &str = "p13_route: home scalar q outside layer part 13 range 417..500";
pub const NAME_P13_HOME_TWICE: &str = "p13_route: home scalar group recorded twice in layer";
pub const NAME_P13_NOTE_MISSING: &str = "p13_route: expected raised weight DS note missing or already taken";
pub const NAME_P13_UNCONSUMED: &str = "p13_route: raised weight DS note unconsumed at layer close";
pub const NAME_P13_MU_T_MISSING: &str = "p13_route: expected FULL unit mu_t missing at wire serialize";

/// Kind of direct Part 13 receiver unit (`CX-2` or `MREQCAST`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitKind {
    /// `down` -> X7 IP DS of the `TYPE_BF16` family holding `mlp.h` (`q = 417`, place `288`).
    Down,
    /// `wo(h)` -> requant body of head `h` (`q = 420 + 2*h`, place `256 + h`).
    Wo(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WdsNote {
    pub layer: u32,
    pub inst: u32,
    pub q: u32,
    pub value: E,
    pub point: Vec<E>,
    pub kappa: E,
    pub used: bool,
}

/// One Part 13 receiver term attached to a port unit's closing sigma claim on `O_l`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P13Term {
    pub place: usize,
    pub q: u32,
    pub kappa: E,
    pub w: E,
}

#[derive(Default)]
struct Reg {
    notes: Vec<WdsNote>,
    terms: BTreeMap<(u32, usize), Vec<P13Term>>,
    unit_mu_t: BTreeMap<(u32, u32), E>,
    act: BTreeMap<(u32, u32), Vec<E>>,
}

thread_local! {
    static REG: RefCell<Reg> = RefCell::new(Reg::default());
}

#[cfg(test)]
thread_local! {
    static TEST_LIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only RAII guard enabling Part 13 live routing at exact `0xF6` only (never `0x04`/`0xF4`/`0xF5`).
#[cfg(test)]
pub struct TestLiveGuard {
    prev: bool,
}

#[cfg(test)]
impl Drop for TestLiveGuard {
    fn drop(&mut self) {
        TEST_LIVE.with(|c| c.set(self.prev));
    }
}

/// Enable Part 13 live routing for exact `0xF6` until the guard drops (tests only).
#[cfg(test)]
pub fn test_live_guard() -> TestLiveGuard {
    let prev = TEST_LIVE.with(|c| c.replace(true));
    TestLiveGuard { prev }
}

/// True when the Part 13 prover form (L5 + L6) is live at statement byte `stmt`.
/// Production reads `msc_ds::form_live_at(stmt)` only; tests may enable exact `0xF6` via [`test_live_guard`].
pub fn form_live_at(stmt: u8) -> bool {
    if msc_ds::form_live_at(stmt) {
        return true;
    }
    #[cfg(test)]
    if TEST_LIVE.with(|c| c.get()) {
        return super::msc_route::part13_masked_at(stmt);
    }
    false
}

/// True when the Part 13 prover form (L5 + L6) is live at the active statement byte.
pub fn form_live_now() -> bool {
    form_live_at(mp::statement_byte())
}

/// True if the raised weight DS of `slot_name` has a built masked receiver, delegating directly
/// to the verifier's `msc_ds::receiver_built_for_site` (P3-5 single source of truth; `unembedding`
/// stays refused in `msc_ds` because L3 `head_p312_c1b` handles it).
pub fn receiver_built_for_slot(slot_name: &str) -> bool {
    use zkml_reduction::skel::v4port::Site;
    if !form_live_now() {
        return false;
    }
    let site = if slot_name.starts_with("wo_") {
        Some(Site::Wo)
    } else if slot_name.starts_with("down_") {
        Some(Site::Down)
    } else if slot_name == "unembedding" || slot_name.starts_with("unembed") {
        Some(Site::Unembed)
    } else if slot_name.starts_with("wq_") {
        Some(Site::Wq)
    } else if slot_name.starts_with("wk_") {
        Some(Site::Wk)
    } else if slot_name.starts_with("wv_") {
        Some(Site::Wv)
    } else if slot_name.starts_with("gate_") {
        Some(Site::Gate)
    } else if slot_name.starts_with("up_") {
        Some(Site::Up)
    } else {
        None
    };
    site.is_some_and(msc_ds::receiver_built_for_site)
}

/// True if `inst` is one of the 33 appended zero-atom FULL Part 13 port units (`256..289`).
pub fn is_p13_unit_inst(inst: u32) -> bool {
    (P13_REQ_INST0..=P13_IP_H_INST).contains(&inst)
}

/// Pinned `O_l` home scalar group `q` of a direct Part 13 receiver unit.
pub fn unit_home_q(kind: UnitKind) -> Result<u32, String> {
    match kind {
        UnitKind::Down => Ok(Q_DOWN),
        UnitKind::Wo(h) if h < P13_REQ_COUNT as usize => Ok(Q_WO0 + 2 * h as u32),
        UnitKind::Wo(h) => Err(format!("p13_route: wo head {h} out of range 0..{P13_REQ_COUNT}")),
    }
}

/// Pinned port unit place (`inst`) of a direct Part 13 receiver unit.
pub fn unit_place(kind: UnitKind) -> Result<u32, String> {
    match kind {
        UnitKind::Down => Ok(P13_IP_H_INST),
        UnitKind::Wo(h) if h < P13_REQ_COUNT as usize => Ok(P13_REQ_INST0 + h as u32),
        UnitKind::Wo(h) => Err(format!("p13_route: wo head {h} out of range 0..{P13_REQ_COUNT}")),
    }
}

/// True when `q` is a batch-class weight DS home consumed by `dest` (`normed_batch` or `n1_batch`).
pub fn is_batch_q_for_dest(dest: &str, q: u32) -> bool {
    match dest {
        "normed_batch" => q == Q_GATE || q == Q_UP,
        "n1_batch" => {
            (q >= Q_WQ0 && q < Q_WK0 && (q - Q_WQ0) % 2 == 0)
                || (q >= Q_WK0 && q < Q_LAYER_END)
        }
        _ => false,
    }
}

/// Clear all prover Part 13 state (proof start, abort, or test reset).
pub fn reset() {
    REG.with(|r| *r.borrow_mut() = Reg::default());
}

/// Clear prover Part 13 state for `layer` only.
pub fn reset_layer(layer: u32) {
    REG.with(|r| {
        let mut r = r.borrow_mut();
        r.notes.retain(|n| n.layer != layer);
        r.terms.retain(|&(l, _), _| l != layer);
        r.unit_mu_t.retain(|&(l, _), _| l != layer);
        r.act.retain(|&(l, _), _| l != layer);
    });
}

/// Record the raised weight DS output of `layer` at home scalar `q` (`417..500`).
/// Inert off the live form. Refuses `kappa == 0`, out-of-range `q`, or duplicate `(layer, q)`.
pub fn note(layer: u32, inst: u32, q: u32, value: E, point: &[E], kappa: E) -> Result<(), String> {
    if !form_live_now() {
        return Ok(());
    }
    if kappa.is_zero() {
        return Err(format!("{}: layer {layer} inst {inst} q {q}", msc_ds::NAME_P13_KAPPA_RAISED));
    }
    if !(Q_DOWN..Q_LAYER_END).contains(&q) {
        return Err(format!("{NAME_P13_ROUTE_HOME}: layer {layer} inst {inst} q {q}"));
    }
    REG.with(|r| {
        let mut r = r.borrow_mut();
        if r.notes.iter().any(|n| n.layer == layer && n.q == q) {
            return Err(format!("{NAME_P13_HOME_TWICE}: layer {layer} q {q}"));
        }
        r.notes.push(WdsNote { layer, inst, q, value, point: point.to_vec(), kappa, used: false });
        Ok(())
    })
}

/// P3-5: point-checked variant of [`bind_batch`] matching both `value` and `point` against
/// unused batch-class notes of `layer` (mirroring verifier `p13_receivers::note_batch`).
pub fn bind_batch_with_points(layer: u32, place: usize, dest: &str, inputs: &[(E, &[E], E)]) -> Result<usize, String> {
    if !form_live_now() || (dest != "normed_batch" && dest != "n1_batch") {
        return Ok(0);
    }
    REG.with(|r| {
        let mut r = r.borrow_mut();
        let mut bound = Vec::new();
        for &(value, point, w) in inputs {
            let hit = r.notes.iter().position(|n| {
                !n.used && n.layer == layer && is_batch_q_for_dest(dest, n.q) && n.value == value && n.point.as_slice() == point
            });
            if let Some(idx) = hit {
                r.notes[idx].used = true;
                bound.push(P13Term { place, q: r.notes[idx].q, kappa: r.notes[idx].kappa, w });
            }
        }
        let n = bound.len();
        if n > 0 {
            r.terms.entry((layer, place)).or_default().extend(bound);
        }
        Ok(n)
    })
}

/// Bind batch-receiver inputs `(value, alpha^p)` of `(layer, place)` at `dest` against unused
/// batch-class notes of `layer`. Returns the number of Part 13 batch terms bound.
/// Returning `> 0` causes `batch_claims_masked_bind` to call `set_msc_input_claim(target)`.
pub fn bind_batch(layer: u32, place: usize, dest: &str, inputs: &[(E, E)]) -> Result<usize, String> {
    if !form_live_now() || (dest != "normed_batch" && dest != "n1_batch") {
        return Ok(0);
    }
    REG.with(|r| {
        let mut r = r.borrow_mut();
        let mut bound = Vec::new();
        for &(value, w) in inputs {
            let hit = r
                .notes
                .iter()
                .position(|n| !n.used && n.layer == layer && is_batch_q_for_dest(dest, n.q) && n.value == value);
            if let Some(idx) = hit {
                r.notes[idx].used = true;
                bound.push(P13Term { place, q: r.notes[idx].q, kappa: r.notes[idx].kappa, w });
            }
        }
        let n = bound.len();
        if n > 0 {
            r.terms.entry((layer, place)).or_default().extend(bound);
        }
        Ok(n)
    })
}

/// Take the unused note of `(layer, kind)` once (`Down` at `q = 417` or `Wo(h)` at `q = 420 + 2*h`).
/// Refuses by name if missing or already consumed.
pub fn take(layer: u32, kind: UnitKind) -> Result<WdsNote, String> {
    let q = unit_home_q(kind)?;
    REG.with(|r| {
        let mut r = r.borrow_mut();
        let idx = r
            .notes
            .iter()
            .position(|n| !n.used && n.layer == layer && n.q == q)
            .ok_or_else(|| format!("{NAME_P13_NOTE_MISSING}: layer {layer} {kind:?} q {q}"))?;
        r.notes[idx].used = true;
        Ok(r.notes[idx].clone())
    })
}

/// The activation point `g ++ r_i` of the noted weight DS at point `g` and final `a` (the point
/// the verifier records the final at). Inert off the live form.
pub fn note_act_point(g: &[E], a: E, act: &[E]) {
    if !form_live_now() {
        return;
    }
    REG.with(|r| {
        let mut r = r.borrow_mut();
        let key = r.notes.iter().rev().find(|n| n.value == a && n.point == g).map(|n| (n.layer, n.q));
        if let Some(k) = key {
            r.act.insert(k, act.to_vec());
        }
    });
}

/// The raised `wo`/`down` weight DS notes of `layer` (used or not) with their activation points.
pub fn unit_notes(layer: u32) -> Vec<(WdsNote, Option<Vec<E>>)> {
    REG.with(|r| {
        let r = r.borrow();
        r.notes
            .iter()
            .filter(|n| n.layer == layer && p13_receivers::is_unit_home(n.q))
            .map(|n| (n.clone(), r.act.get(&(n.layer, n.q)).cloned()))
            .collect()
    })
}

/// Record a direct Part 13 receiver term for `(layer, term.place)` (`req(h)` or `ip_h`).
pub fn record_term(layer: u32, term: P13Term) -> Result<(), String> {
    if !form_live_now() {
        return Ok(());
    }
    if term.kappa.is_zero() {
        return Err(format!("{}: layer {layer} place {} q {}", msc_ds::NAME_P13_KAPPA_RAISED, term.place, term.q));
    }
    if !(Q_DOWN..Q_LAYER_END).contains(&term.q) {
        return Err(format!("{NAME_P13_ROUTE_HOME}: layer {layer} place {} q {}", term.place, term.q));
    }
    REG.with(|r| {
        let mut r = r.borrow_mut();
        let dup = r.terms.iter().any(|(&(l, _), ts)| l == layer && ts.iter().any(|t| t.q == term.q));
        if dup {
            return Err(format!("{NAME_P13_HOME_TWICE}: layer {layer} q {}", term.q));
        }
        r.terms.entry((layer, term.place)).or_default().push(term);
        Ok(())
    })
}

pub fn terms(layer: u32, place: usize) -> Vec<P13Term> {
    if !form_live_now() {
        return Vec::new();
    }
    REG.with(|r| r.borrow().terms.get(&(layer, place)).cloned().unwrap_or_default())
}

/// Fail-closed check at layer close: every raised weight DS note of `layer` must be consumed.
pub fn check_layer_consumed(layer: u32) -> Result<(), String> {
    if !form_live_now() {
        return Ok(());
    }
    REG.with(|r| {
        if let Some(n) = r.borrow().notes.iter().find(|n| n.layer == layer && !n.used) {
            return Err(format!("{NAME_P13_UNCONSUMED}: layer {layer} inst {} q {}", n.inst, n.q));
        }
        Ok(())
    })
}

/// Record `mu_t` of an appended Part 13 FULL unit (`req(h)` or `ip_h`) for wire transport / tests.
pub fn record_unit_mu_t(layer: u32, inst: u32, mu_t: E) {
    REG.with(|r| {
        r.borrow_mut().unit_mu_t.insert((layer, inst), mu_t);
    });
}

/// Read and remove `mu_t` of an appended Part 13 FULL unit.
pub fn take_unit_mu_t(layer: u32, inst: u32) -> Option<E> {
    REG.with(|r| r.borrow_mut().unit_mu_t.remove(&(layer, inst)))
}

/// Drain all L6 FULL-unit `mu_t`s of `layer` (`n_reqs` `wo` heads at `256..256+n_reqs`, plus
/// `down` at `288` when `has_down`) for wire serialization. Inert (empty) off the live form.
/// Refuses by name if any expected unit `mu_t` is missing while live.
pub fn take_layer_full_mu_ts(layer: u32, n_reqs: usize, has_down: bool) -> Result<LayerFullMuTs, String> {
    if !form_live_now() {
        return Ok(LayerFullMuTs::default());
    }
    let mut reqs = Vec::with_capacity(n_reqs);
    for h in 0..n_reqs {
        let inst = P13_REQ_INST0 + h as u32;
        let m = take_unit_mu_t(layer, inst)
            .ok_or_else(|| format!("{NAME_P13_MU_T_MISSING}: layer {layer} wo head {h} inst {inst}"))?;
        reqs.push(m);
    }
    let down = if has_down {
        let dm = take_unit_mu_t(layer, P13_IP_H_INST)
            .ok_or_else(|| format!("{NAME_P13_MU_T_MISSING}: layer {layer} down inst {P13_IP_H_INST}"))?;
        Some(dm)
    } else {
        None
    };
    Ok(LayerFullMuTs { reqs, down })
}

pub fn put_layer_v4_prover(w: &mut Vec<u8>, layer: u32, p: &LayerProof<E>) -> Result<LayerFullMuTs, String> {
    let has_down = pw::has_down_ip(p);
    let mu = take_layer_full_mu_ts(layer, p.reqs.len(), has_down)?;
    pw::put_layer_v4_with_mu_ts(w, p, &mu).map_err(|e| format!("p13_route::put_layer_v4_prover: {e:?}"))?;
    Ok(mu)
}

/// Build the `O_l` scalar-group `LinTerm` for 1 Part 13 receiver term by delegating directly to the
/// verifier's single source of truth `p13_receivers::lin_term` so prover and verifier cannot drift.
pub fn lin_term(log_n: u32, eps: E, inv2k: E, t: &P13Term) -> Result<LinTerm<E>, String> {
    if E::DEGREE != 3 {
        return Err("p13_route::lin_term: masked forms require GF(p^3) (build with field_k3)".into());
    }
    let rt = RcvTerm { q: t.q, w: t.w, kappa: t.kappa };
    Ok(p13_receivers::lin_term(log_n, eps, inv2k, &rt))
}
