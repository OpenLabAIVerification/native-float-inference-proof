use super::{Refused, V4Verifier};
use crate::skel::mask_slot::OendOwner;
#[cfg(feature = "field_k3")]
use super::V4Site;
#[cfg(feature = "field_k3")]
use crate::class_a_v6 as cav;
#[cfg(feature = "field_k3")]
use crate::fasr_next::c2p_verify as cvc;
#[cfg(feature = "field_k3")]
use crate::resident::reduce::masked_port as mp;

#[cfg(feature = "field_k3")]
fn st(why: impl Into<String>) -> Refused {
    Refused { site: V4Site::Statement, why: why.into() }
}

/// Does the cell range `[lo, hi)` meet the term `[offset, offset + 2^log_size)`?
#[cfg(feature = "field_k3")]
fn meets(offset: u64, log_size: u32, lo: u64, hi: u64) -> bool {
    offset < hi && offset.saturating_add(1u64 << log_size.min(63)) > lo
}

/// Upper bound of the head frame in rounds (`HEAD_CELLS / 16`): the scalar region must clear it.
#[cfg(feature = "field_k3")]
const HEAD_END_MAX: u64 = crate::skel::mask_slot::HEAD_CELLS / crate::skel::mask_slot::OEND_FRAME;

/// A `GF(p^3)` word of the claim in the field of the verifier's `O_end` claims.
#[cfg(feature = "field_k3")]
fn to_gf(x: cav::E) -> Result<cvc::gf::E, Refused> {
    cvc::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| st("version 4 is GF(p^3)"))
}

/// The byte of the layout of the verifier in hand, which must agree with the byte of the statement
/// on part 7 (a mismatch could skip the settle after the layers booked).
#[cfg(feature = "field_k3")]
fn layout_byte(v: &V4Verifier) -> Result<u8, Refused> {
    let byte = v.st.sb14().get(super::SB14_STMT_AT).copied().unwrap_or(0);
    if mp::p7_unified_at(byte) != mp::p7_unified() {
        return Err(st(cav::NAME_P7_BYTE));
    }
    Ok(byte)
}

pub fn outside_slot_ok(f6_p7: bool, x0_slot: Option<(u64, u32)>, off: &[(u64, u32)], claim: Option<&[u8]>, recorded: Option<&[u8]>) -> bool {
    #[cfg(test)]
    if outside_mutant::on() {
        return !off.is_empty();
    }
    let bytes_ok = match claim {
        None => true,
        Some(c) => recorded == Some(c),
    };
    f6_p7 && off.len() == 1 && x0_slot == Some(off[0]) && bytes_ok
}

/// Test-only mutant K7: allow every term outside the MSC slot.
#[cfg(test)]
pub mod outside_mutant {
    use std::cell::Cell;
    thread_local! { static ON: Cell<bool> = const { Cell::new(false) }; }
    pub fn on() -> bool {
        ON.with(Cell::get)
    }
    pub fn set(v: bool) {
        ON.with(|c| c.set(v));
    }
}

#[cfg(feature = "field_k3")]
pub fn msc_outside_allowed(v: &V4Verifier, off: &[(u64, u32)], claim: Option<&[u8]>) -> bool {
    let Ok(byte) = layout_byte(v) else { return false };
    let f6_p7 = mp::p7_unified_at(byte) && zkml_verifier::fasr_next::is_v6zk(byte);
    let rec = mp::p7_gather_x0_expected();
    outside_slot_ok(f6_p7, super::msc_ds::gather_ctx().map(|(s, _)| s), off, claim, rec.as_ref().map(|g| g.bytes.as_slice()))
}

/// Without `field_k3` there is no part 7: no term outside the MSC slot is allowed.
#[cfg(not(feature = "field_k3"))]
pub fn msc_outside_allowed(_v: &V4Verifier, _off: &[(u64, u32)], _claim: Option<&[u8]>) -> bool {
    false
}

/// The first cell of the `x0` home group (`q = 528`) in the `O_end` scalar region of the head frame.
#[cfg(feature = "field_k3")]
fn home_cell(v: &V4Verifier, byte: u8) -> Result<u64, Refused> {
    x0_home_cell_at(v.head_geo()?, byte)
}

/// The first cell of the `x0` home group of head frame `geo` at `byte`: the 1 definition the claim
/// and the prover's home fill both read.
#[cfg(feature = "field_k3")]
pub fn x0_home_cell_at(geo: crate::skel::mask_slot::HeadGeo, byte: u8) -> Result<u64, Refused> {
    geo.scal_cell_region(crate::skel::mask_slot::oend_scal_cells(byte), HEAD_END_MAX, cav::x0_home_q(), 0)
        .map_err(|e| st(format!("{}: {e}", cav::NAME_OEND_HOME)))
}

/// The head frame of `PE(1, seq, layers)`, as `V4Verifier::head_geo` builds it.
#[cfg(feature = "field_k3")]
pub fn head_geo_pe(seq: u32, layers: u32) -> Result<crate::skel::mask_slot::HeadGeo, Refused> {
    let lay = crate::fasr_next::msc::MscLayout::pe(seq, layers).ok_or_else(|| st(format!("{}: no MSC layout PE(1, {seq}, {layers})", cav::NAME_OEND_HOME)))?;
    let round0: u64 = crate::skel::msc_prove::schedule_ks(layers).iter().map(|&k| k as u64).sum();
    Ok(crate::skel::mask_slot::HeadGeo { base: lay.base(), cells: lay.cells(), round0 })
}

/// The `O_end` claim `x0(point) + kappa m = a` and its home cell on `PE(1, seq, layers)`, head frame
/// `geo` and byte: the 1 definition [`bind_oend`] and the prover's `x0` hand-off both use. `None` when
/// part 7 is not masked at `byte`.
#[cfg(feature = "field_k3")]
pub fn x0_oend_claim_at(
    seq: u32,
    layers: u32,
    geo: crate::skel::mask_slot::HeadGeo,
    byte: u8,
    x0: &cav::X0Claim,
) -> Result<Option<(u64, cvc::LinClaim)>, Refused> {
    let table = cvc::v4::boundary_slot_table(seq, layers).ok_or_else(|| st(cav::NAME_CLASS_A_HOME_OPEN))?;
    let slot = table.iter().find(|s| s.name == "x0").ok_or_else(|| st(cav::NAME_CLASS_A_HOME_OPEN))?;
    let cell = x0_home_cell_at(geo, byte)?;
    let Some(c) = cav::x0_unified_claim_at(byte, x0, (slot.offset, slot.log_size), cell, &cav::Opts::default())
        .map_err(|r| st(r.name()))?
    else {
        return Ok(None);
    };
    let terms = c
        .terms
        .iter()
        .map(|t| {
            Ok(cvc::LinTerm {
                oracle: t.oracle,
                offset: t.offset,
                log_size: t.log_size,
                point: t.point.iter().map(|p| to_gf(*p)).collect::<Result<Vec<_>, _>>()?,
                coef: to_gf(t.coef)?,
            })
        })
        .collect::<Result<Vec<_>, Refused>>()?;
    Ok(Some((cell, cvc::LinClaim { terms, value: to_gf(c.value)? })))
}

/// Prover side of [`x0_oend_claim_at`]: the head frame of `PE(1, seq, layers)` (as
/// `V4Verifier::head_geo`) and `kappa = r (1 - r)` of the last point coordinate (the group
/// coordinate of final 0, as `masked_arm::kappa`); `a` is the masked final the chain landed on.
#[cfg(feature = "field_k3")]
pub fn x0_oend_claim_pe(seq: u32, layers: u32, byte: u8, point: &[cav::E], a: cav::E) -> Result<Option<cvc::LinClaim>, Refused> {
    let geo = head_geo_pe(seq, layers)?;
    let r = *point.last().ok_or_else(|| st(cav::NAME_CLASS_A_HOME_OPEN))?;
    let x0 = cav::X0Claim { a, kappa: crate::resident::reduce::masked_arm::kappa(r), point: point.to_vec() };
    Ok(x0_oend_claim_at(seq, layers, geo, byte, &x0)?.map(|(_, c)| c))
}

/// `O_end` binder hook for the `x0` home (`x0`, `q = 528`, 1 group, exactly 1 reader). Returns the
/// number of linear claims added to `Lambda` (1 when part 7 is masked, else 0). The `x0` slot and the
/// home cell come from the layout and the head frame of the verifier in hand (as the `rsl_u` binder).
#[cfg(feature = "field_k3")]
pub fn bind_oend(v: &mut V4Verifier, _owner: &OendOwner) -> Result<usize, Refused> {
    let byte = layout_byte(v)?;
    if !mp::p7_unified_at(byte) {
        return Ok(0);
    }
    // 0xF5: a version 4 proof has no row-scale certificate, so no N3 slot 0 certificate: refused by name
    if !zkml_verifier::fasr_next::is_v6zk(byte) {
        return Err(st(cav::NAME_P7_NO_N3_AT_F5));
    }
    mp::p7_settle(v.st.layers(), byte).map_err(st)?;
    let x0 = mp::take_x0_claim().ok_or_else(|| st(cav::NAME_CLASS_A_HOME_OPEN))?;
    let expect = mp::p7_take_n3(byte).map_err(st)?;
    if expect.root != v.boundary_record().root {
        return Err(st(cav::NAME_OEND_SLOT0));
    }
    let head_bind = mp::p7_take_head_bind(byte).map_err(st)?;
    if head_bind != expect.bind_bytes() {
        return Err(st(cav::NAME_OEND_HEAD));
    }
    let (_, seq, layers) = v.st.shape;
    let (cell, lc) = x0_oend_claim_at(seq, layers, v.head_geo()?, byte, &x0)?.ok_or_else(|| st(cav::NAME_CLASS_A_HOME_OPEN))?;
    let lc_bytes = lc.bytes();
    v.lin_claim(lc)?;
    mp::p7_record_oend_x0(cell, lc_bytes).map_err(st)?;
    Ok(1)
}

/// B4 and reader identity of part 7 (called once ALL claims of `Lambda` are in: after the port and
/// weight DS `msc_claim` calls, as `classc_c1b::check_all`): confirms R-A1 settled and verifies that
/// the `x0` home group (`q = 528`) is read by ZERO boundary point claims and by EXACTLY 1 linear
/// term belonging to the exact verifier-built `x0` claim pushed by [`bind_oend`]. Any prover-chosen
/// or late reader fed before or after the binder is refused by name. Inert unless part 7 is masked.
#[cfg(feature = "field_k3")]
pub fn check_all(v: &V4Verifier) -> Result<(), Refused> {
    let byte = layout_byte(v)?;
    if !mp::p7_unified_at(byte) || !zkml_verifier::fasr_next::is_v6zk(byte) {
        return Ok(());
    }
    if !mp::p7_is_settled() {
        return Err(st(format!("{}: part 7 R-A1 settle did not complete", cav::NAME_CLASS_A_TERM)));
    }
    let cell = home_cell(v, byte)?;
    let Some((exp_cell, exp_bytes)) = mp::p7_oend_x0_expected() else {
        return Err(st(cav::NAME_CLASS_A_HOME_OPEN));
    };
    if exp_cell != cell {
        return Err(st(cav::NAME_OEND_HOME));
    }
    let lam = v.lambda();
    if lam.boundary.iter().any(|c| meets(c.offset, c.log_size, cell, cell + 4)) {
        return Err(st(format!("{}: boundary point claim overlaps x0 home group", cav::NAME_CLASS_A_TERM)));
    }
    let mut readers = 0usize;
    for c in &lam.lin {
        for t in &c.terms {
            if t.oracle == cav::ORACLE_OEND && meets(t.offset, t.log_size, cell, cell + 4) {
                if t.offset != cell || t.log_size != 2 || c.bytes() != exp_bytes {
                    return Err(st(format!("{}: unverified reader on x0 home group", cav::NAME_CLASS_A_TERM)));
                }
                readers += 1;
            }
        }
    }
    if readers != 1 {
        return Err(st(format!("{}: the x0 home group has {readers} readers", cav::NAME_CLASS_A_TERM)));
    }
    check_gather_x0(v, byte, exp_bytes)
}

/// D-a: the class A home settle at `O_end`, keyed on the layout byte, right after [`check_all`]:
/// the 1 writer of the home record that `V4Verifier::done` reads at exact 0xF6.
pub fn settle_homes(v: &V4Verifier) -> Result<usize, Refused> {
    #[cfg(feature = "field_k3")]
    let byte = layout_byte(v)?;
    #[cfg(not(feature = "field_k3"))]
    let byte = v.st.sb14().get(super::SB14_STMT_AT).copied().unwrap_or(0);
    crate::resident::reduce::masked_port::settle_class_a_homes(v.home_scope.as_ref(), byte, v.st.layers(), &v.av_den_marked)
        .map_err(|why| Refused { site: super::V4Site::Statement, why })
}

#[cfg(feature = "field_k3")]
fn check_gather_x0(v: &V4Verifier, byte: u8, l1_bytes: Vec<u8>) -> Result<(), Refused> {
    let gx = |why: String| st(format!("{NAME_P7_GATHER_X0}: {why}"));
    let Some(g) = mp::p7_gather_x0_expected() else {
        if guard_off(Guard::Count) {
            return Ok(());
        }
        return Err(gx("the gather closing was recorded 0 times".into()));
    };
    let (_, seq, layers) = v.st.shape;
    let table = cvc::v4::boundary_slot_table_at(seq, layers, byte).ok_or_else(|| st(cav::NAME_CLASS_A_HOME_OPEN))?;
    let slot = table.iter().find(|s| s.name == "x0").ok_or_else(|| st(cav::NAME_CLASS_A_HOME_OPEN))?;
    let lam = v.lambda();
    let hit = |o: u32, off: u64, log: u32| o == cav::ORACLE_OEND && meets(off, log, slot.offset, slot.offset + (1u64 << slot.log_size));
    let n = lam.lin.iter().filter(|c| c.bytes() == g.bytes).count();
    if n != 1 && !guard_off(Guard::Count) {
        return Err(gx(format!("the recorded gather closing occurs {n} times in Lambda")));
    }
    let l2 = lam.lin.iter().find(|c| c.bytes() == g.bytes);
    let l1 = lam.lin.iter().find(|c| c.bytes() == l1_bytes);
    let col = |c: Option<&cvc::LinClaim>| -> Vec<(u64, u32, Vec<Vec<u8>>, Vec<u8>)> {
        c.map(|c| {
            c.terms
                .iter()
                .filter(|t| hit(t.oracle, t.offset, t.log_size))
                .map(|t| (t.offset, t.log_size, t.point.iter().map(|p| p.to_bytes().to_vec()).collect(), t.coef.to_bytes().to_vec()))
                .collect()
        })
        .unwrap_or_default()
    };
    let (c1, c2) = (col(l1), col(l2));
    if !guard_off(Guard::Slot) && (g.slot != (slot.offset, slot.log_size) || c2.iter().any(|t| t.0 != slot.offset || t.1 != slot.log_size)) {
        return Err(gx("the T_x0 term is not on the x0 slot of the layout".into()));
    }
    if !guard_off(Guard::Point) {
        let (Some(a), Some(b)) = (c1.first(), c2.first()) else {
            return Err(gx("L1 or L2 has no term on the x0 slot".into()));
        };
        if c1.len() != 1 || c2.len() != 1 || a.2 != b.2 {
            return Err(gx("the T_x0 point differs from the L1 point".into()));
        }
    }
    if !guard_off(Guard::Readers) {
        let on_slot = lam.lin.iter().flat_map(|c| &c.terms).filter(|t| hit(t.oracle, t.offset, t.log_size)).count();
        let boundary = lam.boundary.iter().any(|c| meets(c.offset, c.log_size, slot.offset, slot.offset + (1u64 << slot.log_size)));
        if zkml_verifier::fasr_next::is_v7zk(byte) {
            let Some(xclose_bytes) = super::n3_oend_c1b::recorded_xclose_x0_bytes() else {
                return Err(gx("0xF7 requires recorded XCLOSE_X0 reader on the x0 slot".into()));
            };
            if xclose_bytes == l1_bytes || xclose_bytes == g.bytes {
                return Err(gx("0xF7 XCLOSE_X0 collides with L1 or L2".into()));
            }
            let n3 = lam.lin.iter().filter(|c| c.bytes() == xclose_bytes).count();
            if n3 != 1 {
                return Err(gx(format!("0xF7 recorded XCLOSE_X0 occurs {n3} times in Lambda (expected 1)")));
            }
            let l3 = lam.lin.iter().find(|c| c.bytes() == xclose_bytes);
            let c3 = col(l3);
            if c3.len() != 1 || c3[0].0 != slot.offset || c3[0].1 != slot.log_size {
                return Err(gx("0xF7 XCLOSE_X0 does not read exact x0 slot once".into()));
            }
            if on_slot != c1.len() + c2.len() + c3.len() || c1.len() + c2.len() + c3.len() != 3 || boundary {
                return Err(gx(format!(
                    "0xF7 x0 slot has {on_slot} lin readers (boundary {boundary}), not exactly L1, L2, and XCLOSE_X0"
                )));
            }
        } else if on_slot != c1.len() + c2.len() || c1.len() + c2.len() != 2 || boundary {
            return Err(gx(format!("the x0 slot has {on_slot} lin readers (boundary {boundary}), not exactly L1 and L2")));
        }
    }
    Ok(())
}

pub const NAME_P7_GATHER_X0: &str = "p7 gather x0-column term";

/// The checks of P2-D that a control can switch off (test builds only; in every other build no guard is off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Guard {
    /// V2: exactly 1 model term and `c != 0`.
    Model,
    /// V4: no term of the claim may sit outside the MSC slot.
    Outside,

    Count,
    /// V6: the `T_x0` point equals the `L1` point.
    Point,
    /// V6: the `T_x0` term is exactly on the `x0` slot of the layout.
    Slot,
    /// V6: the readers of the `x0` slot are exactly `{L1, L2}`.
    Readers,
}

#[cfg(test)]
fn guard_off(g: Guard) -> bool {
    p2d_seams::off(g)
}
#[cfg(not(test))]
#[inline(always)]
fn guard_off(_g: Guard) -> bool {
    false
}

/// Test seams of P2-D: faults in the verifier-built term (the forgery list of K1) and guards that a control
/// switches off. Absent from every non-test build. A guard that is off makes its check accept.
#[cfg(test)]
pub(crate) mod p2d_seams {
    use super::Guard;
    use std::cell::Cell;

    /// A fault of the term the hook builds (each is one forgery of `design_p7_x7k8_final` 1.10).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Fault {
        /// F-P2D-2: the sign of the coefficient is flipped.
        SignFlip,
        /// F-P2D-3: `ProdL1(g)` stands in for `2^-k` (the class C coefficient).
        ProdL1,
        /// F-P2D-4: the value adjust `+ coef a` is left out.
        NoValueAdjust,
        /// F-P2D-6: 1 coordinate of the term point is changed.
        PointChanged,
        /// F-P2D-10: the slot offset is moved by 1 cell.
        SlotMoved,
    }

    thread_local! {
        static FAULT: Cell<Option<Fault>> = const { Cell::new(None) };
        static OFF: Cell<u32> = const { Cell::new(0) };
    }
    pub fn fault() -> Option<Fault> {
        FAULT.with(|c| c.get())
    }
    pub fn off(g: Guard) -> bool {
        OFF.with(|c| c.get() & (1 << g as u32) != 0)
    }
    /// Run `f` with `fault` and the guards `off` set; always cleared after.
    pub fn with<R>(fault: Option<Fault>, off: &[Guard], f: impl FnOnce() -> R) -> R {
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                FAULT.with(|c| c.set(None));
                OFF.with(|c| c.set(0));
            }
        }
        let _c = Clear;
        FAULT.with(|c| c.set(fault));
        OFF.with(|c| c.set(off.iter().fold(0, |a, g| a | (1 << *g as u32))));
        f()
    }
}

#[cfg(feature = "field_k3")]
pub fn gather_x0_term(
    site: crate::skel::v4port::Site,
    c_claim: &crate::matmul::EvalClaim<crate::goldilocks::Ext>,
    c: cav::E,
    nk: usize,
    claim: crate::fasr_next::msc::LinClaim<cav::E>,
) -> Result<crate::fasr_next::msc::LinClaim<cav::E>, Refused> {
    use crate::fasr_next::msc::{LinTerm, ORACLE_BOUNDARY, ORACLE_MODEL};
    use ark_ff::{Field, Zero};
    if !matches!(site, crate::skel::v4port::Site::Embed) || !mp::p7_unified() {
        return Ok(claim);
    }
    let gx = |why: String| st(format!("{NAME_P7_GATHER_X0}: {why}"));
    #[cfg(test)]
    let fault = p2d_seams::fault();

    let Some((slot, lay)) = super::msc_ds::gather_ctx() else {
        return Ok(claim);
    };
    if c_claim.point.len() != slot.1 as usize {
        return Err(gx(format!("claim point has {} coordinates, the x0 slot {}", c_claim.point.len(), slot.1)));
    }
    // V2: eps from the single model term
    let models: Vec<&LinTerm<cav::E>> = claim.terms.iter().filter(|t| t.oracle == ORACLE_MODEL).collect();
    let eps = if guard_off(Guard::Model) {
        // control only: the first model term, eps 0 when c is 0
        match models.first() {
            Some(t) => c.inverse().map_or(cav::E::zero(), |ci| t.coef * ci),
            None => return Err(gx("no model term".into())),
        }
    } else {
        let [wt] = models.as_slice() else {
            return Err(gx(format!("the closing claim has {} model terms, not 1", models.len())));
        };
        let ci = c.inverse().ok_or_else(|| gx("activation final c is 0".into()))?;
        let eps = wt.coef * ci;
        if eps.is_zero() {
            return Err(gx("eps is 0".into()));
        }
        eps
    };
    // V4: every term of the claim lies in the MSC slot (so none reads the x0 slot or the x0 home group)
    let (lo, hi) = (lay.base(), lay.base() + lay.cells());
    if !guard_off(Guard::Outside)
        && claim.terms.iter().any(|t| t.oracle == ORACLE_BOUNDARY && (t.offset < lo || t.offset.saturating_add(1u64 << t.log_size.min(63)) > hi))
    {
        return Err(gx("a term of the claim reads outside the MSC slot (x0 slot or x0 home)".into()));
    }
    // V3: the point is the x0 claim of layer 0, the point of L1
    let x0 = mp::p7_peek_x0_claim().ok_or_else(|| gx("no booked x0 claim of layer 0".into()))?;
    if x0.point != c_claim.point || x0.a != c_claim.value {
        return Err(gx("the gather claim is not the x0 claim of layer 0".into()));
    }
    // V3 and V5: the term, the value, the record
    let two_inv_k = cav::E::from(2u64).pow([nk as u64]).inverse().ok_or_else(|| gx("2^k is 0".into()))?;
    #[allow(unused_mut)]
    let mut factor = two_inv_k;
    #[cfg(test)]
    if fault == Some(p2d_seams::Fault::ProdL1) {
        factor = c_claim.point.iter().take(nk).fold(cav::E::from(1u64), |a, r| a * *r * (cav::E::from(2u64) - *r));
    }
    #[allow(unused_mut)]
    let mut coef = -(eps * factor);
    #[allow(unused_mut)]
    let mut point = c_claim.point.clone();
    #[allow(unused_mut)]
    let mut offset = slot.0;
    #[cfg(test)]
    match fault {
        Some(p2d_seams::Fault::SignFlip) => coef = -coef,
        Some(p2d_seams::Fault::PointChanged) => point[0] += cav::E::from(1u64),
        Some(p2d_seams::Fault::SlotMoved) => offset += 1,
        _ => {}
    }
    let mut out = claim;
    out.terms.push(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size: slot.1, point: point.clone(), coef });
    #[cfg(test)]
    let adjust = fault != Some(p2d_seams::Fault::NoValueAdjust);
    #[cfg(not(test))]
    let adjust = true;
    if adjust {
        out.value += coef * c_claim.value;
    }
    let out = out.canonical();
    let terms = out
        .terms
        .iter()
        .map(|t| {
            Ok(cvc::LinTerm {
                oracle: t.oracle,
                offset: t.offset,
                log_size: t.log_size,
                point: t.point.iter().map(|p| to_gf(*p)).collect::<Result<Vec<_>, _>>()?,
                coef: to_gf(t.coef)?,
            })
        })
        .collect::<Result<Vec<_>, Refused>>()?;
    let bytes = cvc::LinClaim { terms, value: to_gf(out.value)? }.bytes();
    mp::p7_record_gather_x0(mp::GatherX0 { bytes, slot: (offset, slot.1), point, coef }).map_err(gx)?;
    Ok(out)
}

/// Without `field_k3` the masked weight DS refuses before this hook (version 4 is GF(p^3)): inert.
#[cfg(not(feature = "field_k3"))]
pub fn gather_x0_term(
    _site: crate::skel::v4port::Site,
    _c_claim: &crate::matmul::EvalClaim<crate::goldilocks::Ext>,
    _c: crate::goldilocks::Ext,
    _nk: usize,
    claim: crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>,
) -> Result<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>, Refused> {
    Ok(claim)
}

/// Builds without `field_k3` have no part 7 masked form: the binder is inert at every byte it keys on
/// the clear list, and refuses a byte that has part 7 off the list.
#[cfg(not(feature = "field_k3"))]
pub fn bind_oend(v: &mut V4Verifier, _owner: &OendOwner) -> Result<usize, Refused> {
    let byte = v.st.sb14().get(super::SB14_STMT_AT).copied().unwrap_or(0);
    if !crate::resident::reduce::masked_port::p7_unified_at(byte) {
        return Ok(0);
    }
    Err(Refused { site: super::V4Site::Statement, why: format!("{}: the part 7 masked form needs the field_k3 build", crate::class_a_v6::NAME_CLASS_A_TERM) })
}

/// Without `field_k3` there is no home group to count.
#[cfg(not(feature = "field_k3"))]
pub fn check_all(_v: &V4Verifier) -> Result<(), Refused> {
    Ok(())
}

// ---- own tests of the binder on the real CPU verifier (0xF5 needs `stmt_dev`) -------------------------
// The layer is the public closings of 1 toy layer (256 closings, public kappas and finals), booked through
// the real `masked_port::vf_check` and verified through the real `bind_final_scalar_claims` against
// verifier-built producer closings (`cav::unified_closing_terms`); the binder is the real one, on a real
// `V4Verifier` at 1 x 128 x 1.
