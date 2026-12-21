use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use ark_ff::Zero;

use super::super::{no, Refused, V4Site};
use super::{form_live_at, NAME_P13_KAPPA_RAISED};
use crate::goldilocks::Ext as E;
use crate::matmul::EvalClaim;
use crate::resident::reduce::masked_port as mp;
use crate::skel::v4port::Site;

pub const NAME_RCV_MISSING: &str = "part 13 masked final without its batch receiver term";
/// Two weight DS of 1 layer at the same home scalar (one `m` shared by 2 finals).
pub const NAME_RCV_HOME_TWICE: &str = "part 13 batch home scalar used by two weight DS";
/// A batch-class weight DS with no pinned home (a head index off its table, or a head on `gate`/`up`).
pub const NAME_RCV_SITE: &str = "part 13 batch weight DS outside the pinned homes";
/// The batch homes of the proof differ from the census (a layer, a head or a group missing or extra).
pub const NAME_RCV_CENSUS: &str = "part 13 batch homes differ from the census";

/// `q` of `gate` and `up` at `O_l` (receiver table R-2).
pub const Q_GATE: u32 = 418;
pub const Q_UP: u32 = 419;
/// `q` of `wq` head `h` (`421 + 2 h`), `wk` group `g` (`484 + 2 g`), `wv` group `g` (`485 + 2 g`).
pub const Q_WQ0: u32 = 421;
pub const Q_WK0: u32 = 484;
pub const Q_WV0: u32 = 485;
/// Batch-class weight DS of 1 layer at 32 query heads and 8 key-value groups: `gate`, `up`, 32 `wq`, 8 `wk`, 8 `wv`.
pub const N_BATCH_PER_LAYER: usize = 2 + 32 + 2 * 8;

/// L6 (MREQCAST, CX-2): `q` of `down` at `O_l` and of `wo` head `h` (`420 + 2 h`).
pub const Q_DOWN: u32 = 417;
pub const Q_WO0: u32 = 420;
/// Wo units of 1 layer at 32 query heads.
pub const N_WO_PER_LAYER: usize = 32;
/// Homes per layer once the batch (50), `wo` (32) and `down` (1) receivers are all built.
pub const N_HOMES_FULL: usize = N_BATCH_PER_LAYER + N_WO_PER_LAYER + 1;

/// What the verifier keeps for the receiver term of 1 raised batch-class final.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcvTerm {
    /// Home scalar group of `m` at `O_l`.
    pub q: u32,
    /// `alpha^i` of the batch input.
    pub w: E,
    /// `kappa(r_t)` of the weight DS.
    pub kappa: E,
}

struct Rec {
    layer: u32,
    q: u32,
    a: E,
    point: Vec<E>,
    kappa: E,
    used: bool,
}

#[derive(Default)]
struct State {
    recs: Vec<Rec>,
    terms: BTreeMap<(u32, usize), Vec<RcvTerm>>,
}

thread_local! {
    static ST: RefCell<State> = RefCell::new(State::default());
}

/// The guards that a test can take away to show the guard is the thing that refuses (each removal has
/// a failing control in the tests). Test builds only; production never reads a switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Guard {
    /// The receiver term of `closing_claims` (without it the closing demands `A = c`, the clear form).
    Term,

    Missing,
    /// The zero test of `kappa`.
    KappaZero,
    /// The check that no home is used twice in a layer.
    HomeTwice,
    /// The census of the homes at the closing.
    Census,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static OFF: RefCell<BTreeSet<Guard>> = const { RefCell::new(BTreeSet::new()) };
}

/// Test seam: the guard is off until the returned handle drops.
#[cfg(any(test, feature = "test-support"))]
pub fn disable(g: Guard) -> Disabled {
    OFF.with(|o| o.borrow_mut().insert(g));
    Disabled(g)
}

/// Handle of [`disable`].
#[cfg(any(test, feature = "test-support"))]
pub struct Disabled(Guard);

#[cfg(any(test, feature = "test-support"))]
impl Drop for Disabled {
    fn drop(&mut self) {
        OFF.with(|o| o.borrow_mut().remove(&self.0));
    }
}

#[cfg(any(test, feature = "test-support"))]
fn off(g: Guard) -> bool {
    OFF.with(|o| o.borrow().contains(&g))
}

#[cfg(not(any(test, feature = "test-support")))]
fn off(_: Guard) -> bool {
    false
}

/// Is the receiver form in force (the part 13 byte AND the L7 switch)?
fn on() -> bool {
    form_live_at(mp::statement_byte())
}

/// End of a proof, a new proof, or a test.
pub(super) fn reset() {
    ST.with(|s| *s.borrow_mut() = State::default());
    full_units::reset();
}

/// The home scalar group `q` at `O_l` of a batch-class weight DS, or `None` for a shape with no pinned home.
/// `wq` head `h` of `n <= 32`, `wk` and `wv` group `g` of `n <= 8` (powers of 2), `gate` and `up` without
/// a head. Never a function of anything the prover sends.
pub fn home_q(site: Site, head: Option<(usize, usize)>) -> Option<u32> {
    let pick = |base: u32, max_n: usize| match head {
        Some((h, n)) if n != 0 && n.is_power_of_two() && h < n && n <= max_n => Some(base + 2 * h as u32),
        _ => None,
    };
    match (site, head) {
        (Site::Gate, None) => Some(Q_GATE),
        (Site::Up, None) => Some(Q_UP),
        (Site::Wq, _) => pick(Q_WQ0, 32),
        (Site::Wk, _) => pick(Q_WK0, 8),
        (Site::Wv, _) => pick(Q_WV0, 8),
        _ => None,
    }
}

/// The home `q` at `O_l` of a FULL-form receiver class (L6): `down` (no head) at 417, `wo` head `h` of `n <= 32`
/// (a power of 2) at `420 + 2 h`. `None` for any other shape. Never a function of anything the prover sends.
pub fn unit_home_q(site: Site, head: Option<(usize, usize)>) -> Option<u32> {
    match (site, head) {
        (Site::Down, None) => Some(Q_DOWN),
        (Site::Wo, Some((h, n))) if n != 0 && n.is_power_of_two() && h < n && n <= N_WO_PER_LAYER => Some(Q_WO0 + 2 * h as u32),
        _ => None,
    }
}

/// Is `q` the home of a FULL-form receiver (`down` or a `wo` head)? A batch input never matches such a final.
pub fn is_unit_home(q: u32) -> bool {
    q == Q_DOWN || ((Q_WO0..Q_WO0 + 2 * N_WO_PER_LAYER as u32).contains(&q) && (q - Q_WO0) % 2 == 0)
}

/// The home groups of 1 layer when the receivers `wo` and `down` are (not) built: [`expected_homes`] plus
/// the 32 `wo` homes and the `down` home. At 32 heads with both: 83 groups.
pub fn expected_homes_with(heads: usize, wo: bool, down: bool) -> BTreeSet<u32> {
    let mut s = expected_homes(heads);
    if wo {
        s.extend((0..heads.min(N_WO_PER_LAYER) as u32).map(|h| Q_WO0 + 2 * h));
    }
    if down {
        s.insert(Q_DOWN);
    }
    s
}

/// [`expected_homes_with`] keyed on `RECEIVER_BUILT` of `msc_ds`: 50 at this tree, 83 after L7 flips `wo` and `down`.
pub fn expected_homes_live(heads: usize) -> BTreeSet<u32> {
    use super::Rcv13;
    expected_homes_with(heads, super::receiver_built(Rcv13::Wo), super::receiver_built(Rcv13::Down))
}

/// The batch home groups of 1 layer of `heads` query heads (`heads / 4` key-value groups): `gate`, `up`,
/// `wq` of every head, `wk` and `wv` of every group. At 32 heads: 50 groups, all in `HomeCensus::model`'s
/// `layer_others`.
pub fn expected_homes(heads: usize) -> BTreeSet<u32> {
    let mut s: BTreeSet<u32> = [Q_GATE, Q_UP].into_iter().collect();
    for h in 0..heads as u32 {
        s.insert(Q_WQ0 + 2 * h);
    }
    for g in 0..(heads / 4) as u32 {
        s.insert(Q_WK0 + 2 * g);
        s.insert(Q_WV0 + 2 * g);
    }
    s
}

/// Keep the masked final of a raised batch-class weight DS of layer `layer`. `claim` is the activation claim
/// the DS returns (`[g | r_a]`, value `A`) and `kappa` is `kappa(r_t)` from the DS's own point. A zero
/// `kappa` ([`NAME_P13_KAPPA_RAISED`]), a shape with no home ([`NAME_RCV_SITE`]) and a second DS at 1 home of
/// the layer ([`NAME_RCV_HOME_TWICE`]) are refused by name.
pub(super) fn record(site: Site, head: Option<(usize, usize)>, layer: u32, claim: &EvalClaim<E>, kappa: E) -> Result<(), Refused> {
    if !on() {
        return Ok(());
    }
    if kappa.is_zero() && !off(Guard::KappaZero) {
        return no(V4Site::Statement, NAME_P13_KAPPA_RAISED);
    }
    let Some(q) = home_q(site, head) else {
        return no(V4Site::Input, format!("{NAME_RCV_SITE}: {site:?} {head:?}"));
    };
    ST.with(|s| {
        let mut s = s.borrow_mut();
        if s.recs.iter().any(|r| r.layer == layer && r.q == q) && !off(Guard::HomeTwice) {
            return no(V4Site::Statement, format!("{NAME_RCV_HOME_TWICE}: layer {layer} q {q}"));
        }
        s.recs.push(Rec { layer, q, a: claim.value, point: claim.point.clone(), kappa, used: false });
        Ok(())
    })
}

pub const NAME_RCV_UNIT_INPUT: &str = "part 13 FULL unit input is not the recorded masked final of its home";

/// Keep the masked final of a raised `wo` or `down` weight DS of layer `layer` (L6; the twin of [`record`] for
/// the 2 FULL-form receivers). Same refusals as [`record`], by name.
pub(super) fn record_unit(site: Site, head: Option<(usize, usize)>, layer: u32, claim: &EvalClaim<E>, kappa: E) -> Result<(), Refused> {
    if !on() {
        return Ok(());
    }
    if kappa.is_zero() && !off(Guard::KappaZero) {
        return no(V4Site::Statement, NAME_P13_KAPPA_RAISED);
    }
    let Some(q) = unit_home_q(site, head) else {
        return no(V4Site::Input, format!("{NAME_RCV_SITE}: {site:?} {head:?}"));
    };
    ST.with(|s| {
        let mut s = s.borrow_mut();
        if s.recs.iter().any(|r| r.layer == layer && r.q == q) && !off(Guard::HomeTwice) {
            return no(V4Site::Statement, format!("{NAME_RCV_HOME_TWICE}: layer {layer} q {q}"));
        }
        s.recs.push(Rec { layer, q, a: claim.value, point: claim.point.clone(), kappa, used: false });
        Ok(())
    })
}

pub fn record_unit_for_replay(layer: u32, q: u32, claim: &EvalClaim<E>, kappa: E) -> Result<(), Refused> {
    if !on() {
        return Ok(());
    }
    if kappa.is_zero() {
        return no(V4Site::Statement, NAME_P13_KAPPA_RAISED);
    }
    if !is_unit_home(q) {
        return no(V4Site::Input, format!("{NAME_RCV_SITE}: replay home q {q}"));
    }
    ST.with(|s| {
        let mut s = s.borrow_mut();
        if s.recs.iter().any(|r| r.layer == layer && r.q == q) {
            return no(V4Site::Statement, format!("{NAME_RCV_HOME_TWICE}: layer {layer} q {q}"));
        }
        s.recs.push(Rec { layer, q, a: claim.value, point: claim.point.clone(), kappa, used: false });
        Ok(())
    })
}

pub fn note_unit(layer: u32, place: usize, q: u32, y: E, r_out: &[E], w: E, guard_home: bool) -> Result<(), Refused> {
    if !on() {
        return Ok(());
    }
    ST.with(|s| {
        let mut s = s.borrow_mut();
        let hit = s.recs.iter().position(|r| {
            !r.used && r.layer == layer && r.a == y && r.point == r_out && (r.q == q || (!guard_home && is_unit_home(r.q)))
        });
        let Some(i) = hit else {
            return no(V4Site::Statement, format!("{NAME_RCV_UNIT_INPUT}: layer {layer} place {place} q {q}"));
        };
        s.recs[i].used = true;
        let t = RcvTerm { q: s.recs[i].q, w, kappa: s.recs[i].kappa };
        s.terms.entry((layer, place)).or_default().push(t);
        Ok(())
    })
}

pub fn note_batch(layer: u32, place: usize, claims: &[EvalClaim<E>], ins: &[(E, E)]) -> Result<(), Refused> {
    if !on() {
        return Ok(());
    }
    if claims.len() != ins.len() {
        return no(V4Site::Shape, NAME_RCV_CENSUS);
    }
    ST.with(|s| {
        let mut s = s.borrow_mut();
        let mut got = Vec::new();
        for (c, &(value, w)) in claims.iter().zip(ins) {
            let hit = s.recs.iter().position(|r| !r.used && r.layer == layer && !is_unit_home(r.q) && r.a == value && r.point == c.point);
            if let Some(i) = hit {
                s.recs[i].used = true;
                got.push(RcvTerm { q: s.recs[i].q, w, kappa: s.recs[i].kappa });
            }
        }
        if !got.is_empty() {
            s.terms.entry((layer, place)).or_default().extend(got);
        }
        Ok(())
    })
}

pub(super) fn recorded_count() -> usize {
    ST.with(|s| s.borrow().recs.len())
}

/// All verified batch-receiver terms `(place, term)` of `layer` (`q` not a FULL unit home) for
/// `v4v::part_f_layer_lin` (`TieItem`) and `v4v::bind_final_scalar_claims` (L7-11 reverse-ownership).
/// Empty off the live form.
pub(crate) fn layer_batch_terms(layer: u32) -> Vec<(usize, RcvTerm)> {
    if !on() || off(Guard::Term) {
        return Vec::new();
    }
    ST.with(|s| {
        s.borrow()
            .terms
            .iter()
            .filter(|((l, _), _)| *l == layer)
            .flat_map(|((_, place), ts)| {
                let place = *place;
                ts.iter()
                    .copied()
                    .filter(|t| !is_unit_home(t.q))
                    .map(move |t| (place, t))
            })
            .collect()
    })
}

/// The receiver terms of the batch closing at `(layer, place)`: what `closing_claims` adds as
/// `eps_P w kappa / 2^k_P` on group `q`. Empty off the live form.
pub fn terms(layer: u32, place: usize) -> Vec<RcvTerm> {
    if !on() || off(Guard::Term) {
        return Vec::new();
    }
    ST.with(|s| s.borrow().terms.get(&(layer, place)).cloned().unwrap_or_default())
}

/// The linear term of 1 receiver term in the expected closing claim of a masked unit: `eps_P w kappa / 2^k_P`
/// on the 4-cell group of `m` at `q` of `O_l`, point `[z1, z2]`, the tail `(1 + X)(1 + X^2)` in the coefficient.
/// Shared by `full_units` (verifier FULL units) and `p13_route::lin_term` / `msc_route::layer_lin_claims_formb`
/// (prover); `masked_port::closing_claims` (verifier batch path) holds an inline copy of the same formula.
/// `inv2k` is `2^-k_P`.
pub fn lin_term(log_n: u32, eps: E, inv2k: E, t: &RcvTerm) -> crate::fasr_next::msc::LinTerm<E> {
    use crate::fasr_next::field::ChallengeField;
    use ark_ff::{Field, One};
    let one = E::one();
    let x = <E as ChallengeField>::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().expect("1 + X is a unit");
    let z2 = x2 * (one + x2).inverse().expect("1 + X^2 is a unit");
    let tail = (one + x) * (one + x2);
    crate::fasr_next::msc::LinTerm {
        oracle: mp::ORACLE_LAYER_MAIN,
        offset: crate::skel::mask_slot::scal_group_cell(log_n, u64::from(t.q)),
        log_size: 2,
        point: vec![z1, z2],
        coef: eps * t.w * inv2k * t.kappa * tail,
    }
}

pub(super) fn end() -> Result<(), Refused> {
    let live = on();
    let left = ST.with(|s| s.borrow().recs.iter().find(|r| !r.used).map(|r| (r.layer, r.q)));
    let full = full_units::end_check();
    reset();
    match left {
        Some((l, q)) if live && !off(Guard::Missing) => no(V4Site::Statement, format!("{NAME_RCV_MISSING}: layer {l} q {q}")),
        _ => full.or_else(|w| no(V4Site::Statement, w)),
    }
}

/// Test-only direct wrapper for [`end`] (checks both receiver consumption and `full_units::end_check`).
#[cfg(any(test, feature = "test-support"))]
pub fn end_for_test() -> Result<(), Refused> {
    end()
}

/// Reset P13 receiver state in tests (`test-support` only).
#[cfg(any(test, feature = "test-support"))]
pub fn reset_for_test() {
    reset();
}

/// Record a synthetic already-consumed receiver home `(layer, q)` for census tests (`test-support` only).
#[cfg(any(test, feature = "test-support"))]
pub fn record_home_for_test(layer: u32, q: u32) {
    ST.with(|s| {
        s.borrow_mut().recs.push(Rec {
            layer,
            q,
            a: E::zero(),
            point: Vec::new(),
            kappa: <E as ark_ff::One>::one(),
            used: true,
        });
    });
}

/// The census of the batch homes at the producer closing: every layer `0..layers` has exactly the groups of
/// [`expected_homes`]`(heads)` and no other, once each. Inert off the live form.
pub(super) fn census(layers: usize, heads: usize) -> Result<(), Refused> {
    if !on() || off(Guard::Census) {
        return Ok(());
    }
    if heads == 0 || heads % 4 != 0 {
        return no(V4Site::Statement, NAME_RCV_CENSUS);
    }
    let want = expected_homes_live(heads);
    let ok = ST.with(|s| {
        let s = s.borrow();
        let mut have: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for r in &s.recs {
            have.entry(r.layer).or_default().push(r.q);
        }
        have.len() == layers
            && have.iter().all(|(&l, qs)| (l as usize) < layers && qs.len() == want.len() && qs.iter().copied().collect::<BTreeSet<_>>() == want)
    });
    if ok {
        Ok(())
    } else {
        no(V4Site::Statement, NAME_RCV_CENSUS)
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn pending() -> (usize, usize) {
    ST.with(|s| (s.borrow().recs.iter().filter(|r| !r.used).count(), s.borrow().recs.len()))
}

/// L6 (MREQCAST `wo`, CX-2 `down`): the FULL-form masked unit reader, its closing and the layer binding.
#[path = "full_units.rs"]
pub mod full_units;
