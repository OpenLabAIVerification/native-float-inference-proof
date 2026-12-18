use super::{Refused, V4Site, V4Verifier};
use crate::fasr_next::c2p_verify::verify::{ORACLE_BOUNDARY, ORACLE_MODEL};
use crate::fasr_next::msc::{LinClaim, MscLayout};
use crate::goldilocks::Ext as E;
use crate::resident::reduce::masked_port as mp;
use crate::resident::reduce::masked_port::classc_c1b as cc;
use crate::skel::mask_slot::OendOwner;
use crate::skel::v4port::Site;
use ark_ff::Field;
use std::cell::RefCell;
use std::collections::BTreeMap;

pub use cc::{NAME_C_EPS, NAME_C_FINAL, NAME_C_HOME_TWICE, NAME_C_RESIDUAL, NAME_C_UNIT};

thread_local! {
    /// The home groups `q` that a weight DS of this proof took, in verify order.
    static HOMES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    /// Test mutant: [`check_all`] off (the removal control of its composed plants).
    static SKIP_ALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn st(why: impl Into<String>) -> Refused {
    Refused { site: V4Site::Statement, why: why.into() }
}

/// Forget the homes of an earlier proof (the first weight DS of a proof calls it).
pub fn reset() {
    HOMES.with(|h| h.borrow_mut().clear());
}

/// Homes taken so far (tests).
pub fn homes() -> Vec<u32> {
    HOMES.with(|h| h.borrow().clone())
}

/// The class C unit a weight DS discharges: `(unit, index, atom)`. `Ok(None)`: not a class C
/// consumer. Refused by name: a `wq` or `wk` DS without its head or with a head count off the model.
fn consumer_of(site: Site, head: Option<(usize, usize)>) -> Result<Option<(&'static str, usize, usize)>, Refused> {
    Ok(match (site, head) {
        (Site::Wq, Some((h, n))) if n == cc::N_Q_HEADS && h < n => Some(("q_rope", h, 0)),
        (Site::Wk, Some((g, n))) if n == cc::N_KV_HEADS && g < n => Some(("k_rope", g, 0)),
        (Site::Up, None) => Some(("swiglu", 0, 1)),
        (Site::Wq | Site::Wk, _) => return Err(st(format!("{NAME_C_UNIT}: {site:?} head {head:?}"))),
        _ => None,
    })
}

/// 1 weight DS of the proof (first proof-wide round `first`: 0 for the first DS, which forgets the
/// homes of an earlier proof), after its closing claim `claim` was derived from the sum-check
/// point `g` with round degrees `degs`: when the DS discharges a masked class C final, the claim
/// gets the home term of that final. `mu` is the claim value the DS ran on and `c` its activation
/// final. Returns the claim unchanged for every other weight DS, at every other byte, and while
/// part 8 is listed.
#[allow(clippy::too_many_arguments)]
pub fn weight_consumer(
    site: Site,
    head: Option<(usize, usize)>,
    first: u64,
    mu: E,
    c: E,
    g: &[E],
    degs: &[usize],
    lay: MscLayout,
    claim: LinClaim<E>,
) -> Result<LinClaim<E>, Refused> {
    if !mp::statement() || !cc::classc_masked_at(mp::statement_byte()) {
        return Ok(claim);
    }
    if first == 0 {
        reset();
    }
    let Some((unit, idx, atom)) = consumer_of(site, head)? else {
        return Ok(claim);
    };
    let layer = crate::skel::v4port::current_layer().ok_or_else(|| st(format!("{NAME_C_UNIT}: no layer selected")))?;
    let place = cc::home_place(unit, idx).ok_or_else(|| st(format!("{NAME_C_UNIT}: {unit} {idx}")))?;
    let units = mp::port_units();
    if units.get(place) != Some(&unit) {
        return Err(st(format!("{NAME_C_UNIT}: place {place} is {:?}, not {unit}", units.get(place))));
    }
    let Some(closing) = cc::layer_closing_at(layer, place) else {
        return Err(st(format!("{NAME_C_UNIT}: layer {layer} has {} closings, {unit} {idx} is place {place}", cc::layer_closing_count(layer))));
    };
    if closing.site != mp::verifier_site(unit) || closing.finals.len() <= atom {
        return Err(st(format!("{NAME_C_UNIT}: place {place} holds a {} closing with {} finals", closing.site, closing.finals.len())));
    }
    if closing.clear[atom].is_some() || closing.bound[atom] {
        return Err(st(format!("{NAME_C_RESIDUAL}: layer {layer} {unit} {idx}")));
    }
    if closing.finals[atom] != mu {
        return Err(st(format!("{NAME_C_FINAL}: layer {layer} {unit} {idx}")));
    }
    // eps of the instance: the weight term has the coefficient eps c, and it is the only term on oracle 5
    let mut w = claim.terms.iter().filter(|t| t.oracle == ORACLE_MODEL);
    let (Some(wt), None) = (w.next(), w.next()) else {
        return Err(st(format!("{NAME_C_UNIT}: the closing claim has other than 1 weight term")));
    };
    let c_inv = c.inverse().ok_or_else(|| st(format!("{NAME_C_EPS}: layer {layer} {unit} {idx}")))?;
    let eps = wt.coef * c_inv;
    let j = cc::home_j(unit, idx).ok_or_else(|| st(format!("{NAME_C_UNIT}: {unit} {idx}")))?;
    let q = cc::home_q(layer, j).map_err(st)?;
    if HOMES.with(|h| h.borrow().contains(&q)) {
        return Err(st(format!("{NAME_C_HOME_TWICE}: layer {layer} {unit} {idx} (q {q}) taken twice")));
    }
    let cell = cc::home_cell(lay.base(), lay.cells(), q).map_err(st)?;
    if claim.terms.iter().any(|t| t.oracle == ORACLE_BOUNDARY && overlaps(t.offset, t.log_size, cell, cell + 4)) {
        return Err(st(format!("{NAME_C_HOME_TWICE}: a term of the weight DS already covers the home of q {q}")));
    }
    let term = cc::home_term(cell, cc::home_coef(eps, g, degs, closing.kappas[atom]).map_err(st)?).map_err(st)?;
    HOMES.with(|h| h.borrow_mut().push(q));
    let mut claim = claim;
    claim.terms.push(term);
    Ok(claim.canonical())
}

/// Does the term `[offset, offset + 2^log_size)` meet the cells `[lo, hi)`?
fn overlaps(offset: u64, log_size: u32, lo: u64, hi: u64) -> bool {
    offset < hi && offset.saturating_add(1u64 << log_size.min(63)) > lo
}

/// B4: every class C home of a `layers` proof is in exactly 1 claim of the `O_end` list. `taken`
/// are the homes the weight DS took (1 each), `others` the other terms of the list as
/// `(oracle, offset, log_size)`: none of them may cover a home. Refused by name: a home taken
/// 0 or 2 or more times, a term over a home from another claim, a home that is not in the band.
pub fn check_homes(layers: u32, taken: &[u32], others: impl IntoIterator<Item = (u32, u64, u32)>, band: (u64, u64)) -> Result<(), Refused> {
    let mut want = Vec::with_capacity(layers as usize * cc::CLASS_C_PER_LAYER);
    for l in 0..layers {
        for j in 0..cc::CLASS_C_PER_LAYER {
            want.push(cc::home_q(l, j).map_err(st)?);
        }
    }
    let mut have = taken.to_vec();
    have.sort_unstable();
    if have != want {
        let twice = have.windows(2).filter(|w| w[0] == w[1]).count();
        let missing = want.iter().filter(|q| !have.contains(q)).count();
        return Err(st(format!("{NAME_C_HOME_TWICE}: {} homes taken, {} expected, {twice} taken twice, {missing} with no term", have.len(), want.len())));
    }
    for (oracle, offset, log_size) in others {
        if oracle == ORACLE_BOUNDARY && overlaps(offset, log_size, band.0, band.1) {
            return Err(st(format!("{NAME_C_HOME_TWICE}: a term of another claim covers the class C homes (offset {offset}, log size {log_size})")));
        }
    }
    Ok(())
}

/// B4 of record, over a whole claim list (review P1-1): every class C home of `layers` layers is in
/// exactly 1 term of `terms` (`(oracle, offset, log_size)`: the linear terms and the point claims of
/// `Lambda`), and that 1 term is the home term itself (oracle 6, offset = the home cell, log size 2).
/// Refused by name: a home with 0 or 2 or more terms, and any other term that covers a home cell
/// (a wider term, a shifted term). `base` and `cells` are the statement's MSC slot.
pub fn count_homes(layers: u32, base: u64, cells: u64, terms: impl IntoIterator<Item = (u32, u64, u32)>, band: (u64, u64)) -> Result<(), Refused> {
    let mut homes: BTreeMap<u64, (u32, u32)> = BTreeMap::new();
    for l in 0..layers {
        for j in 0..cc::CLASS_C_PER_LAYER {
            let q = cc::home_q(l, j).map_err(st)?;
            homes.insert(cc::home_cell(base, cells, q).map_err(st)?, (q, 0));
        }
    }
    for (oracle, offset, log_size) in terms {
        if oracle != ORACLE_BOUNDARY || !overlaps(offset, log_size, band.0, band.1) {
            continue;
        }
        match homes.get_mut(&offset) {
            Some(h) if log_size == 2 => h.1 += 1,
            _ => return Err(st(format!("{NAME_C_HOME_TWICE}: a term over the class C homes is not a home term (offset {offset}, log size {log_size})"))),
        }
    }
    if let Some((cell, (q, n))) = homes.iter().find(|(_, (_, n))| *n != 1) {
        return Err(st(format!("{NAME_C_HOME_TWICE}: home q {q} (cell {cell}) is in {n} terms of the claim list, 1 expected")));
    }
    Ok(())
}

/// B4 of record at the end of the proof: [`count_homes`] over `Lambda` (`lin` and `boundary`), run
/// after the port claims and the masked weight DS claims are in. Inert unless part 8 is masked at
/// the statement's byte.
pub fn check_all(v: &V4Verifier) -> Result<(), Refused> {
    let byte = v.st.sb14().get(super::SB14_STMT_AT).copied().unwrap_or(0);
    if !cc::classc_masked_at(byte) {
        return Ok(());
    }
    #[cfg(test)]
    if SKIP_ALL.with(|c| c.get()) {
        return Ok(());
    }
    let lay = v.msc_layout()?;
    let owner = super::c1b_oend::owner_of("class_c").ok_or_else(|| st("class_c owner band is missing"))?;
    let lo = cc::home_cell(lay.base(), lay.cells(), owner.q_first as u32).map_err(st)?;
    let hi = cc::home_cell(lay.base(), lay.cells(), owner.q_last as u32).map_err(st)? + 4;
    let lam = v.lambda();
    let lin = lam.lin.iter().flat_map(|c| c.terms.iter().map(|t| (t.oracle, t.offset, t.log_size)));
    let pts = lam.boundary.iter().map(|c| (ORACLE_BOUNDARY, c.offset, c.log_size));
    count_homes(v.st.layers(), lay.base(), lay.cells(), lin.chain(pts), (lo, hi))
}

/// `O_end` hook of the class_c owner band: no linear claim is added (the home terms ride on the
/// weight DS claims). Checks that all `41 L` homes were taken once and that no other claim of
/// `Lambda` covers a home. Inert unless part 8 is masked at the statement's byte.
pub fn bind_oend(v: &mut V4Verifier, owner: &OendOwner) -> Result<usize, Refused> {
    let byte = v.st.sb14().get(super::SB14_STMT_AT).copied().unwrap_or(0);
    let taken = HOMES.with(|h| std::mem::take(&mut *h.borrow_mut()));
    if !cc::classc_masked_at(byte) {
        return if taken.is_empty() { Ok(0) } else { Err(st(format!("{NAME_C_HOME_TWICE}: {} homes taken with part 8 listed", taken.len()))) };
    }
    let lay = v.msc_layout()?;
    let lo = cc::home_cell(lay.base(), lay.cells(), owner.q_first as u32).map_err(st)?;
    let hi = cc::home_cell(lay.base(), lay.cells(), owner.q_last as u32).map_err(st)? + 4;
    let others = v.lambda().lin.iter().flat_map(|c| c.terms.iter().map(|t| (t.oracle, t.offset, t.log_size)));
    check_homes(v.st.layers(), &taken, others, (lo, hi))?;
    Ok(0)
}
