use std::cell::RefCell;
#[cfg(any(test, feature = "test-support"))]
use std::collections::BTreeSet;

use ark_ff::Field;

use super::{lin_term, note_unit, terms as rcv_terms, Q_DOWN, Q_WO0};
use crate::fasr_next::field::{interp_at, ChallengeField};
use crate::fasr_next::fs::{absorb_ext, FsChain};
use crate::fasr_next::msc::{BlockConsts, LinClaim, LinTerm};
use crate::fasr_next::site::{self, Site as CastSite};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use crate::goldilocks::Ext as E;
use crate::resident::reduce::masked_port as mp;
use crate::skel::mask_slot::round_frame_cell_checked;

/// A round with `d' + 1` values is the FULL form; any other count is refused before round 0 (M-5).
pub const NAME_FULL_COUNT: &str = "masked FULL round does not hold d' + 1 values";
/// `h_j(0) + h_j(1)` differs from the running claim.
pub const NAME_FULL_ROUND_SUM: &str = "masked FULL round sum differs from the running claim";
/// A masked FULL unit with no `mu_t` staged (the wire carried none).
pub const NAME_FULL_NO_MU_T: &str = "masked FULL unit without mu_t";
/// A unit at a place that is not its unit slot (`256 + h`, `288`), or a head off the table.
pub const NAME_FULL_SLOT: &str = "masked FULL unit at a place that is not its unit slot";
/// 2 closings at 1 slot of 1 layer.
pub const NAME_FULL_SLOT_TWICE: &str = "masked FULL unit slot used twice in 1 layer";
/// The round count of the unit differs from the `k_P` of its kind (18 `wo`, 16 `down`).
pub const NAME_FULL_KP: &str = "masked FULL unit round count differs from its k_P";
/// The build's port field is not the challenge field of the unit.
pub const NAME_FULL_FIELD: &str = "masked FULL unit outside the port field";
/// The closing claim of a FULL unit is not in the layer list.
pub const NAME_FULL_CLOSING: &str = "masked FULL closing claim not in the layer linear claims";
/// A round block of a FULL unit is not a group of the layer.
pub const NAME_FULL_BLOCK: &str = "masked FULL round block missing from the layer groups";
/// A staged `mu_t` or a closing that no reader or layer finish consumed.
pub const NAME_FULL_UNREAD: &str = "masked FULL unit staged or closed but never bound";

/// `k_P` and `d'` of the 2 kinds, and their unit slots (design 2.2, 2.3; the reference file holds the same
/// numbers, the tests assert both).
pub const K_P_WO: usize = 18;
pub const K_P_DOWN: usize = 16;
pub const DPRIME_WO: usize = 3;
pub const DPRIME_DOWN: usize = 2;
pub const UNIT_WO0: usize = 256;
pub const UNIT_DOWN: usize = 288;
/// Degrees of the 2 F-1 tail rounds of a `wo` unit at exact `0xF6`: `sg'` at `n - 2`, `m'` at `n - 1`.
pub const WO_TAIL_DEGS: [usize; 2] = [5, 4];

/// Round degrees of a `wo` unit of `n` rounds that sums the F-1 raised summand
/// `g(sg + X(1-X) m_sg, m + X(1-X)(m_lo + 2^rt m_hi))` at the tail coordinates of
/// [`crate::fasr_next::t39b_specs::wo_tail_coords`]: `d' = 3` elsewhere.
pub fn wo_raised_degs(n: usize) -> Option<Vec<usize>> {
    let [c_sg, c_lo, c_hi] = crate::fasr_next::t39b_specs::wo_tail_coords(n)?;
    if c_lo != c_hi || c_sg == c_lo {
        return None;
    }
    let mut degs = vec![DPRIME_WO; n];
    degs[c_sg] = WO_TAIL_DEGS[0];
    degs[c_lo] = WO_TAIL_DEGS[1];
    Some(degs)
}

/// The round degrees [`read_unit`] asks of a unit: a `wo` unit at exact `0xF6` takes
/// [`wo_raised_degs`]; every other unit and byte keeps `d'` in every round.
pub fn round_degs(kind: Kind, n: usize) -> Vec<usize> {
    let raised = matches!(kind, Kind::Wo(_)) && zkml_verifier::fasr_next::is_v6zk(mp::statement_byte());
    match raised.then(|| wo_raised_degs(n)).flatten() {
        Some(degs) => degs,
        None => vec![kind.dprime(); n],
    }
}

/// The 2 FULL-form receivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// MREQCAST: requant head `h` of the layer (query head `h < 32`).
    Wo(usize),
    /// CX-2: the X7 inner-product DS of the cast family that holds the `mlp.h` cast.
    Down,
}

#[cfg(test)]
thread_local! {
    static KP_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Test seam: a toy unit of `n` rounds takes `n` as its `k_P`.
#[cfg(test)]
pub(crate) fn set_k_p_test(k: Option<usize>) {
    KP_TEST.with(|c| c.set(k));
}

impl Kind {
    /// The unit slot after the 256 port units.
    pub fn place(self) -> usize {
        match self {
            Kind::Wo(h) => UNIT_WO0 + h,
            Kind::Down => UNIT_DOWN,
        }
    }
    pub fn k_p(self) -> usize {
        #[cfg(test)]
        if let Some(k) = KP_TEST.with(|c| c.get()) {
            return k;
        }
        match self {
            Kind::Wo(_) => K_P_WO,
            Kind::Down => K_P_DOWN,
        }
    }
    pub fn dprime(self) -> usize {
        match self {
            Kind::Wo(_) => DPRIME_WO,
            Kind::Down => DPRIME_DOWN,
        }
    }
    /// The `O_l` home scalar group of the masked `A` the unit reads.
    pub fn home(self) -> u32 {
        match self {
            Kind::Wo(h) => Q_WO0 + 2 * h as u32,
            Kind::Down => Q_DOWN,
        }
    }
}

/// What kind of refusal (the cast verifier maps it to a [`CastSite`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    Count,
    RoundSum,
    NoMuT,
    Slot,
    Kp,
    Field,
    Input,
    Closing,
}

/// A refusal of this module, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    pub kind: FaultKind,
    pub why: String,
}

impl Fault {
    fn new(kind: FaultKind, name: &str, ctx: impl std::fmt::Display) -> Self {
        Self { kind, why: format!("{name}: {ctx}") }
    }
    /// The check of `cast_exact` that stands for this refusal; `closing` is the site of the unit's own final check.
    pub fn site(&self, closing: CastSite) -> CastSite {
        match self.kind {
            FaultKind::Count => CastSite::ProofShape,
            FaultKind::RoundSum => CastSite::ScRoundSum,
            FaultKind::Closing | FaultKind::Input => closing,
            _ => CastSite::Statement,
        }
    }
}

/// The guards a test can take away (each has a failing control in the tests). Test builds only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FullGuard {
    /// The `d' + 1` count of every round, before round 0.
    Count,
    /// `h_j(0) + h_j(1) = c_j`.
    RoundSum,
    /// The unit slot check (read and bind).
    Slot,
    /// `n = k_P` of the kind.
    Kp,
    /// The home of the matched final is the home of the unit's kind.
    UnitHome,
    /// The closing claim of the unit is in the layer list.
    ClosingList,
    /// Round degrees within D13 table `2..=7` (`mp::check_mask_degrees`, CC-19) before absorbing `MSC_MU_T`.
    Degree,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static OFF: RefCell<BTreeSet<FullGuard>> = const { RefCell::new(BTreeSet::new()) };
}

/// Test seam: the guard is off until the returned handle drops.
#[cfg(any(test, feature = "test-support"))]
pub fn disable(g: FullGuard) -> Disabled {
    OFF.with(|o| o.borrow_mut().insert(g));
    Disabled(g)
}

/// Handle of [`disable`].
#[cfg(any(test, feature = "test-support"))]
pub struct Disabled(FullGuard);

#[cfg(any(test, feature = "test-support"))]
impl Drop for Disabled {
    fn drop(&mut self) {
        OFF.with(|o| o.borrow_mut().remove(&self.0));
    }
}

#[cfg(any(test, feature = "test-support"))]
fn off(g: FullGuard) -> bool {
    OFF.with(|o| o.borrow().contains(&g))
}

#[cfg(not(any(test, feature = "test-support")))]
fn off(_: FullGuard) -> bool {
    false
}

/// The closing of 1 verified FULL unit, kept for the layer finish.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Closing {
    layer: u32,
    place: usize,
    kind: Kind,
    eps: E,
    point: Vec<E>,
    degs: Vec<usize>,
    sigma: E,
}

#[derive(Default)]
struct State {
    staged: Vec<(u32, usize, E)>,
    closings: Vec<Closing>,
    last: Option<Fault>,
}

thread_local! {
    static ST: RefCell<State> = RefCell::new(State::default());
}

/// Is the FULL form in force (the part 13 byte AND the L7 switch)? False at every byte while
/// `GATE_IN_CLEAR_BRANCH` is false.
pub fn live() -> bool {
    super::on()
}

/// Public alias of [`live`]: true iff the L6 FULL-form masked units are active at the current byte.
pub fn form_live_now() -> bool {
    live()
}

/// True when layer `l` has at least one closed FULL unit waiting for [`bind_layer`].
pub fn has_layer_closings(l: u32) -> bool {
    ST.with(|s| s.borrow().closings.iter().any(|c| c.layer == l))
}

/// Wire-carried `mu_t` values of 1 layer's L6 FULL-form masked units (`wo` requants + `down` IP DS).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerFullMuTs {
    pub reqs: Vec<E>,
    pub down: Option<E>,
}

/// Stage every `mu_t` in `mu` for `layer` (`UNIT_WO0 + h` for `wo` heads, `UNIT_DOWN` for `down`).
/// Refuses `mu.reqs.len() > 32` by name so a `wo` head cannot collide with `UNIT_DOWN = 288`.
/// Inert off the live form.
pub fn stage_layer_mu_ts(layer: u32, mu: &LayerFullMuTs) -> Result<(), String> {
    if !live() {
        return Ok(());
    }
    if mu.reqs.len() > 32 {
        return Err(format!("{NAME_FULL_SLOT}: layer {layer} has {} wo req mu_ts > 32", mu.reqs.len()));
    }
    for (h, &m) in mu.reqs.iter().enumerate() {
        stage_mu_t(layer, UNIT_WO0 + h, m);
    }
    if let Some(dm) = mu.down {
        stage_mu_t(layer, UNIT_DOWN, dm);
    }
    Ok(())
}

/// Test-only RAII guard activating L6 FULL receivers (`Batch`, `Wo`, `Down` built; `Unembed` still refused)
/// at exact `0xF6` only (0 live bytes after drop; `0x04`, `0xF4`, `0xF5` remain inert even while held).
#[cfg(any(test, feature = "test-support"))]
pub struct TestLiveGuard {
    prev_gate: bool,
    prev_rcv: Option<[bool; 4]>,
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for TestLiveGuard {
    fn drop(&mut self) {
        super::super::GATE_MOVED_TEST.with(|c| c.set(self.prev_gate));
        super::super::RECEIVERS_TEST.with(|c| c.set(self.prev_rcv));
    }
}

/// Enable the L6 FULL-form seam (`Batch`, `Wo`, `Down` built) at exact `0xF6` until the guard drops.
#[cfg(any(test, feature = "test-support"))]
pub fn test_live_guard() -> TestLiveGuard {
    let prev_gate = super::super::GATE_MOVED_TEST.with(|c| c.replace(true));
    let prev_rcv = super::super::RECEIVERS_TEST.with(|c| c.replace(Some([true, true, true, false])));
    TestLiveGuard { prev_gate, prev_rcv }
}

pub fn layer_of(st_layer: u16) -> u32 {
    crate::skel::v4port::current_layer().unwrap_or(u32::from(st_layer))
}

/// A new proof or a test: nothing staged, nothing closed.
pub(crate) fn reset() {
    ST.with(|s| *s.borrow_mut() = State::default());
}

/// End of the proof (called by `p13_receivers::end`): a staged `mu_t` or a closing the layer finish never
/// bound is refused by name. Inert off the live form.
pub(super) fn end_check() -> Result<(), String> {
    let left = ST.with(|s| {
        let s = s.borrow();
        (s.staged.len(), s.closings.len())
    });
    if live() && left != (0, 0) {
        return Err(format!("{NAME_FULL_UNREAD}: {} staged, {} closed", left.0, left.1));
    }
    Ok(())
}

/// The wire seam: the proof reader (`proof_wire.rs`, L7) stages the `mu_t` of the unit at `(layer, place)`
/// before the unit is verified. Inert off the live form.
pub fn stage_mu_t(layer: u32, place: usize, mu_t: E) {
    if !live() {
        return;
    }
    ST.with(|s| {
        let mut s = s.borrow_mut();
        s.staged.retain(|x| !(x.0 == layer && x.1 == place));
        s.staged.push((layer, place, mu_t));
    });
}

fn take_stage(layer: u32, place: usize) -> Option<E> {
    ST.with(|s| {
        let mut s = s.borrow_mut();
        let i = s.staged.iter().position(|x| x.0 == layer && x.1 == place)?;
        Some(s.staged.remove(i).2)
    })
}

/// Tests: `(staged, closed)` counts.
#[cfg(any(test, feature = "test-support"))]
pub fn pending() -> (usize, usize) {
    ST.with(|s| (s.borrow().staged.len(), s.borrow().closings.len()))
}

/// The last fault of [`or_reject`] on this thread (tests).
#[cfg(any(test, feature = "test-support"))]
pub fn last_fault() -> Option<Fault> {
    ST.with(|s| s.borrow().last.clone())
}

/// Bridge for `cast_exact` (its checks return `Option`): the fault is kept by name and the cast site refuses.
pub fn or_reject<T>(r: Result<T, Fault>, closing: CastSite) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err(f) => {
            let s = f.site(closing);
            ST.with(|st| st.borrow_mut().last = Some(f));
            site::reject(s)
        }
    }
}

fn to_e<C: ChallengeField>(c: C) -> Result<E, Fault> {
    E::from_coords(&c.coords()).ok_or_else(|| Fault::new(FaultKind::Field, NAME_FULL_FIELD, format!("degree {}", C::DEGREE)))
}

fn from_e<C: ChallengeField>(e: E) -> Result<C, Fault> {
    C::from_coords(&e.coords()).ok_or_else(|| Fault::new(FaultKind::Field, NAME_FULL_FIELD, format!("degree {}", C::DEGREE)))
}

/// What [`read_unit`] returns: the unit's `eps`, the round point and `v = h_(k-1)(r_(k-1))`.
#[derive(Clone, Debug)]
pub struct Read<C> {
    pub eps: C,
    pub point: Vec<C>,
    pub v: C,
    layer: u32,
    place: usize,
    kind: Kind,
    degs: Vec<usize>,
}

/// The FULL-form reader of 1 masked unit (`D12`; `masked_arm::verify_masked_unit` reads form (b) only).
/// `claim` is the unit's own claim `a` (it holds the masked `A`), `n` its round count, `rounds[j]` the
/// `d'_j + 1` values of round `j` ([`round_degs`]). The transcript is the one of the masked port: `mu_t`,
/// `eps`, then per round `SC_ROUND` and `SC_CH`. The caller absorbs the finals, computes `phi` and calls
/// [`close_unit`].
pub fn read_unit<C: ChallengeField, F: FsChain>(
    ch: &mut F,
    layer: u32,
    place: usize,
    kind: Kind,
    claim: C,
    n: usize,
    rounds: &[Vec<C>],
) -> Result<Read<C>, Fault> {
    let degs = round_degs(kind, n);
    read_unit_with_degs(ch, layer, place, kind, claim, n, &degs, rounds)
}

/// [`read_unit`] with explicit round degrees `degs`; refuses any degree outside D13 `2..=7`
/// (`mp::check_mask_degrees`, CC-19) BEFORE consuming staged `mu_t` or absorbing `MSC_MU_T`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_unit_with_degs<C: ChallengeField, F: FsChain>(
    ch: &mut F,
    layer: u32,
    place: usize,
    kind: Kind,
    claim: C,
    n: usize,
    degs: &[usize],
    rounds: &[Vec<C>],
) -> Result<Read<C>, Fault> {
    let head_ok = !matches!(kind, Kind::Wo(h) if h >= mp_heads());
    if (!head_ok || place != kind.place()) && !off(FullGuard::Slot) {
        return Err(Fault::new(FaultKind::Slot, NAME_FULL_SLOT, format!("{kind:?} at place {place}")));
    }
    if n != kind.k_p() && !off(FullGuard::Kp) {
        return Err(Fault::new(FaultKind::Kp, NAME_FULL_KP, format!("{kind:?}: {n} rounds, k_P {}", kind.k_p())));
    }
    if !off(FullGuard::Degree) {
        mp::check_mask_degrees(degs).map_err(|why| Fault { kind: FaultKind::Count, why })?;
    }
    let short = rounds.iter().any(|r| r.len() < 2 || r.len() > 32);
    let miscount = degs.len() != n || rounds.iter().zip(degs).any(|(r, &d)| r.len() != d + 1);
    if rounds.len() != n || short || (miscount && !off(FullGuard::Count)) {
        return Err(Fault::new(FaultKind::Count, NAME_FULL_COUNT, format!("{kind:?}: {} rounds, degrees {degs:?}", rounds.len())));
    }
    let mu_t = take_stage(layer, place).ok_or_else(|| Fault::new(FaultKind::NoMuT, NAME_FULL_NO_MU_T, format!("layer {layer} place {place}")))?;
    let mu_t: C = from_e(mu_t)?;
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    let mut expected = eps * claim + mu_t;
    let mut point = Vec::with_capacity(n);
    for (j, rp) in rounds.iter().enumerate() {
        absorb_ext(ch, SC_ROUND, rp);
        if rp[0] + rp[1] != expected && !off(FullGuard::RoundSum) {
            return Err(Fault::new(FaultKind::RoundSum, NAME_FULL_ROUND_SUM, format!("{kind:?} round {j}")));
        }
        let r = C::challenge(ch, SC_CH);
        expected = interp_at(rp, r).ok_or_else(|| Fault::new(FaultKind::Count, NAME_FULL_COUNT, "interpolation"))?;
        point.push(r);
    }
    Ok(Read { eps, point, v: expected, layer, place, kind, degs: degs.to_vec() })
}

/// Query heads of the layer (the `wo` units of 1 layer).
fn mp_heads() -> usize {
    super::N_WO_PER_LAYER
}

/// The closing of a read unit, after the caller absorbed the finals: `sigma = v - eps phi`, kept for the layer
/// finish, and the receiver term of the masked final `y` at `r_out` (weight `w`, home of the unit's kind).
/// `phi` is the unit's public final relation on its finals (`f` of the requant body, `want` of X7).
pub fn close_unit<C: ChallengeField>(rd: Read<C>, phi: C, y: C, r_out: &[C], w: C) -> Result<(), Fault> {
    let sigma = rd.v - rd.eps * phi;
    close_unit_sigma(rd, sigma, y, r_out, w)
}

/// [`close_unit`] with `sigma = v - eps phi_hat` already reduced (`F-1` raised `wo` finals at `0xF6`).
pub fn close_unit_sigma<C: ChallengeField>(rd: Read<C>, sigma: C, y: C, r_out: &[C], w: C) -> Result<(), Fault> {
    if !live() {
        return Ok(());
    }
    let r_e = r_out.iter().map(|x| to_e(*x)).collect::<Result<Vec<E>, Fault>>()?;
    let point = rd.point.iter().map(|x| to_e(*x)).collect::<Result<Vec<E>, Fault>>()?;
    note_unit(rd.layer, rd.place, rd.kind.home(), to_e(y)?, &r_e, to_e(w)?, !off(FullGuard::UnitHome))
        .map_err(|r| Fault::new(FaultKind::Input, &r.why, format!("{:?}", rd.kind)))?;
    let c = Closing { layer: rd.layer, place: rd.place, kind: rd.kind, eps: to_e(rd.eps)?, point, degs: rd.degs, sigma: to_e(sigma)? };
    ST.with(|s| s.borrow_mut().closings.push(c));
    Ok(())
}

/// `2^-n`.
fn inv_two_pow(n: usize) -> E {
    E::from(1u64 << n).inverse().expect("2^n is a unit")
}

fn claim_of(log_n: u32, c: &Closing, r_i: u64, kc: &mut Option<BlockConsts<E>>) -> Result<LinClaim<E>, String> {
    if c.degs.len() != c.point.len() {
        return Err(format!("{NAME_FULL_COUNT}: {} degrees for {} rounds", c.degs.len(), c.point.len()));
    }
    let mut ts: Vec<LinTerm<E>> = Vec::new();
    for (j, (g, &d)) in c.point.iter().zip(&c.degs).enumerate() {
        let cell = round_frame_cell_checked(log_n, r_i, j as u64)?;
        ts.extend(mp::round_block_with(kc, *g, d, cell)?);
    }
    let inv2k = inv_two_pow(c.point.len());
    for t in rcv_terms(c.layer, c.place) {
        ts.push(lin_term(log_n, c.eps, inv2k, &t));
    }
    Ok(LinClaim { terms: ts, value: c.sigma }.canonical())
}

/// Consume the staged `mu_t` of `Kind::Down` (`UNIT_DOWN = 288`) for `layer` once, when the
/// `TYPE_BF16` X7 DS carries both CX-2 `down` and Part 7 `Bf16` at exact `0xF6`.
pub fn take_down_mu_t(layer: u32) -> Option<E> {
    take_stage(layer, UNIT_DOWN)
}

/// Round counts of all currently closed `Wo(h)` FULL units of `layer`, in unit-slot order.
pub fn layer_wo_rounds(layer: u32) -> Vec<u64> {
    let mut mine: Vec<(usize, u64)> = ST.with(|s| {
        s.borrow()
            .closings
            .iter()
            .filter(|c| c.layer == layer && matches!(c.kind, Kind::Wo(_)))
            .map(|c| (c.place, c.point.len() as u64))
            .collect()
    });
    mine.sort_by_key(|&(place, _)| place);
    mine.into_iter().map(|(_, r)| r).collect()
}

/// Slot `TieItem`s of the FULL units of `layer` (`Block`/`Block32` for each round frame starting at
/// `r_i0`, plus `Scalar` for each verified `wo`/`down` receiver term), relative to the slot base.
/// Reads the state; takes nothing (L7-10).
pub fn layer_lin_items(log_n: u32, layer: u32, r_i0: u64) -> Result<Vec<crate::fasr_next::msc::TieItem>, String> {
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::skel::mask_slot::scal_group_cell;
    let mut mine: Vec<Closing> = ST.with(|s| s.borrow().closings.iter().filter(|c| c.layer == layer).cloned().collect());
    mine.sort_by_key(|c| c.place);
    let base = mp::layer_slot_base(log_n)?;
    let mut items = Vec::new();
    let mut r_i = r_i0;
    for c in &mine {
        for (j, &d) in c.degs.iter().enumerate() {
            let cell = round_frame_cell_checked(log_n, r_i, j as u64)? - base;
            items.push(TieItem { kind: mp::round_tie_kind(d), cell });
        }
        for t in rcv_terms(c.layer, c.place) {
            let cell = scal_group_cell(log_n, u64::from(t.q)) - base;
            items.push(TieItem { kind: TieKind::Scalar, cell });
        }
        r_i += c.point.len() as u64;
    }
    Ok(items)
}

/// The closing claims of the FULL units of `layer`, in unit-slot order, as the layer list must hold them:
/// round blocks at the frames from `r_i0` (the rounds the 256 port units of the layer already took), the
/// receiver terms, `value = sigma`. Reads the state; takes nothing.
pub fn layer_lin_claims(log_n: u32, layer: u32, r_i0: u64) -> Result<Vec<LinClaim<E>>, String> {
    let mut mine: Vec<Closing> = ST.with(|s| s.borrow().closings.iter().filter(|c| c.layer == layer).cloned().collect());
    mine.sort_by_key(|c| c.place);
    mp::layer_slot_base(log_n)?;
    let (mut r_i, mut kc) = (r_i0, None);
    let mut out = Vec::with_capacity(mine.len());
    for c in &mine {
        out.push(claim_of(log_n, c, r_i, &mut kc)?);
        r_i += c.point.len() as u64;
    }
    Ok(out)
}

/// Layer finish (called by `v4v::bind_port_closings` after the port closings): the FULL units of layer `l` are
/// bound to the layer list `have` (canonical encodings, a flag for a claim only on round blocks; each claim found
/// is TAKEN out, so the port bind after this call does not see it as an extra round block claim): every unit at
/// its own slot, once; every claim in `have`, once; every round block a group of the layer (`blocks`, cells
/// relative to the slot base). `r_i0` is the number of rounds of the layer's port closings. Takes the closings
/// of the layer; no closing is `Ok(0)`, the state of every byte while the switch is off. Returns the units bound.
pub fn bind_layer(l: u32, log_n: u32, r_i0: u64, have: &mut Vec<(Vec<u8>, bool)>, blocks: &[u64]) -> Result<usize, String> {
    let mut mine: Vec<Closing> = ST.with(|s| {
        let mut s = s.borrow_mut();
        let (m, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut s.closings).into_iter().partition(|c| c.layer == l);
        s.closings = rest;
        m
    });
    if mine.is_empty() {
        return Ok(0);
    }
    mine.sort_by_key(|c| c.place);
    if let Some(w) = mine.windows(2).find(|w| w[0].place == w[1].place) {
        if !off(FullGuard::Slot) {
            return Err(format!("{NAME_FULL_SLOT_TWICE}: layer {l} place {}", w[0].place));
        }
    }
    if let Some(c) = mine.iter().find(|c| c.place != c.kind.place()) {
        if !off(FullGuard::Slot) {
            return Err(format!("{NAME_FULL_SLOT}: layer {l} {:?} at place {}", c.kind, c.place));
        }
    }
    let base = mp::layer_slot_base(log_n)?;
    let (mut r_i, mut kc) = (r_i0, None);
    for c in &mine {
        let enc = claim_of(log_n, c, r_i, &mut kc)?.encode();
        match have.iter().position(|(h, _)| *h == enc) {
            Some(i) => {
                have.remove(i);
            }
            None if off(FullGuard::ClosingList) => {}
            None => return Err(format!("{NAME_FULL_CLOSING}: layer {l} place {}", c.place)),
        }
        for j in 0..c.point.len() as u64 {
            let cell = round_frame_cell_checked(log_n, r_i, j)? - base;
            if !blocks.contains(&cell) {
                return Err(format!("{NAME_FULL_BLOCK}: layer {l} place {} cell {cell}", c.place));
            }
        }
        r_i += c.point.len() as u64;
    }
    Ok(mine.len())
}
