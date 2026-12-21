use super::{c1b_listed, ClearPart, CLOSINGS};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site};
use std::cell::RefCell;

/// R2: the verifier built `L_u(v)` itself and it is refused (arity, layout, missing unit, repeat).
pub const NAME_RSL_LINK_REFUSED: &str = "row-scale link claim refused at O_end";
/// R3: `eq(r_r, .) eq(r, .)` has a zero coordinate factor, so the fused point does not exist.
pub const NAME_RSL_POINT_DEGENERATE: &str = "row-scale link point degenerate";
/// R6: the `u` final is homed at `O_l` (the layer closing keeps 2 finals), never at `O_end`.
pub const NAME_RSL_HOMED_AT_OL: &str = "row-scale link final homed at O_l";
/// The linked arm without the committed-scale link (a site that has no `RowScaleRef`).
pub const NAME_RSL_UNLINKED: &str = "linked row-scale arm without the committed-scale link";

/// Is the linked rowscale arm in force at statement byte `stmt`? C1b byte with part 5 off the
/// list, or exact 0xF6 (the clear form would ship the layer scales, and 0xF6 lists no part).
pub fn linked_byte(stmt: u8) -> bool {
    (zkml_verifier::fasr_next::is_c1b(stmt) && !c1b_listed(ClearPart::RowscaleLinkOff)) || super::v6zk_at(stmt)
}

/// [`linked_byte`] at the byte in force: the verifier's switch when armed, else the prover's SB14.
pub fn linked_now() -> bool {
    linked_byte(crate::skel::mask_slot::active_oend_stmt_byte())
}

/// The data of 1 linked unit that `O_end` needs to build `L_u(v)` (no secret: all public).
#[derive(Clone, Debug, PartialEq)]
pub struct UFinal {
    /// Row-scale vector index: `2 l` attention norm, `2 l + 1` MLP norm (`rowscale_vec_v`).
    pub v: usize,
    /// The fused point `z` (`n_row_vars` coordinates).
    pub z: Vec<E>,
    /// The fuse constant `C` with `u~(point) = C scale~(z)`.
    pub c: E,
    /// The declared exponent `k_v` of the committed mantissa column (`mant = scale 2^k_v`).
    pub frac: u32,
    /// The masked final `A_u` as sent.
    pub a_u: E,
    /// `kappa(r_(n-2))` of the unit.
    pub kappa: E,
    /// The model layer the unit belongs to.
    pub layer: Option<u32>,
}

thread_local! {
    static U_FINALS: RefCell<Vec<UFinal>> = const { RefCell::new(Vec::new()) };
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test mutant: the closing keeps both finals (the `u` final is homed at `O_l`).
    static SKIP_SPLIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test mutant guard: while alive, [`split_closing`] leaves both finals in the layer closing.
#[cfg(any(test, feature = "test-support"))]
pub struct SkipSplit;

#[cfg(any(test, feature = "test-support"))]
impl SkipSplit {
    pub fn on() -> Self {
        SKIP_SPLIT.with(|c| c.set(true));
        SkipSplit
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for SkipSplit {
    fn drop(&mut self) {
        SKIP_SPLIT.with(|c| c.set(false));
    }
}

fn skip_split() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return SKIP_SPLIT.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

/// Start of a proof body: no `u` final is pending.
pub fn clear_u() {
    U_FINALS.with(|u| u.borrow_mut().clear());
}

/// The `u` finals of the units verified so far, in verify order; the store is emptied.
pub fn take_u() -> Vec<UFinal> {
    U_FINALS.with(|u| std::mem::take(&mut *u.borrow_mut()))
}

/// Test seam: store 1 `u` final as the linked arm would, with no check of its values (a shape whose
/// toy prover is too slow still reaches the binder's count and band guards).
#[cfg(any(test, feature = "test-support"))]
pub fn push_test_u(u: UFinal) {
    U_FINALS.with(|s| s.borrow_mut().push(u));
}

/// Count of pending `u` finals (a test probe).
pub fn pending_u() -> usize {
    U_FINALS.with(|u| u.borrow().len())
}

fn refuse(why: &str) -> Refused {
    Refused { site: V4Site::Statement, why: why.to_string() }
}

/// Split the closing of the linked unit just verified: the layer closing keeps `finals[0]` and
/// `kappas[0]` (the `x` final, 1 scalar group at `O_l`), the `u` data is stored for `O_end`.
/// Refused by name (R6): a layer closing that still holds 2 finals after the split.
pub(super) fn split_closing(rs_slot: usize, fracs: &[u32], point: &[E], c: E, z: Vec<E>) -> Result<(), Refused> {
    if rs_slot == 0 || rs_slot >= fracs.len() {
        return Err(refuse(NAME_RSL_LINK_REFUSED));
    }
    let (a_u, kappa, layer) = CLOSINGS.with(|cl| -> Result<(E, E, Option<u32>), Refused> {
        let mut cl = cl.borrow_mut();
        let x = cl.last_mut().filter(|x| x.site == "rowscale").ok_or_else(|| refuse(NAME_RSL_LINK_REFUSED))?;
        if x.finals.len() != 2 || x.kappas.len() != 2 || x.point != point {
            return Err(refuse(NAME_RSL_LINK_REFUSED));
        }
        let (a_u, kappa) = (x.finals[1], x.kappas[1]);
        if !skip_split() {
            x.finals.truncate(1);
            x.kappas.truncate(1);
            x.bound.truncate(1);
            x.clear.truncate(1);
        }
        // R6: the layer keeps exactly the x final; a 2nd final at O_l is the u final homed there
        if x.finals.len() != 1 || x.kappas.len() != 1 || x.bound.len() != 1 || x.clear.len() != 1 {
            return Err(refuse(NAME_RSL_HOMED_AT_OL));
        }
        Ok((a_u, kappa, x.layer))
    })?;
    let frac = fracs[rs_slot];
    U_FINALS.with(|u| u.borrow_mut().push(UFinal { v: rs_slot - 1, z, c, frac, a_u, kappa, layer }));
    Ok(())
}
