use super::*;
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::{Ext as E, Goldilocks};
use crate::resident::reduce::masked_port::rsl_c1b::{self as ml, UFinal, NAME_RSL_LINK_REFUSED};
use crate::skel::mask_slot::{oend_scal_cells, HeadGeo, OendOwner, HEAD_CELLS, OEND_FRAME};
use ark_ff::{Field, One};

/// Upper bound of the head frame in rounds (`HEAD_CELLS / 16 = 39`, the 4096x16 head): the
/// scalar region must clear it, whatever the shape (a smaller head needs fewer rounds).
const HEAD_END_MAX: u64 = HEAD_CELLS / OEND_FRAME;

fn r2(detail: impl std::fmt::Display) -> Refused {
    Refused { site: V4Site::Input, why: format!("{NAME_RSL_LINK_REFUSED}: {detail}") }
}

fn to_gf(x: E) -> Result<cv::gf::E, Refused> {
    let mut b = vec![0u8; 8 * E::DEGREE];
    x.write_le(&mut b);
    cv::gf::E::from_bytes(&b).ok_or_else(|| Refused { site: V4Site::Statement, why: "version 4 is GF(p^3)".into() })
}

pub fn committed_site(
    v: &V4Verifier,
    final_rf: &[Goldilocks],
    attn_r: &[Vec<Goldilocks>],
    mlp_rf: &[Vec<Goldilocks>],
) -> Option<Result<(), Refused>> {
    let b = v.st.sb14().get(8).copied().unwrap_or(0);
    if !ml::linked_byte(b) {
        return None;
    }
    // a new proof body starts here: no `u` final of an earlier body is pending
    ml::clear_u();
    let plaintext = !final_rf.is_empty() || attn_r.iter().any(|x| !x.is_empty()) || mlp_rf.iter().any(|x| !x.is_empty());
    Some(if plaintext { Err(Refused { site: V4Site::Input, why: NAME_RS_PRIVATE.into() }) } else { Ok(()) })
}

/// `L_u(v)` as the verifier forms it (R2 builder): 1 data term on the committed mantissa vector
/// `rowscale_vec_v` of oracle 6 at the fused point `z`, coefficient `C 2^-k_v`, and 1 scalar-group
/// term `kappa (1 + X)(1 + X^2)` at the home group `q`; value `A_u`.
pub fn l_u_claim(geo: &HeadGeo, stmt: u8, shape: (u32, u32, u32), u: &UFinal, q: u64) -> Result<cv::LinClaim, Refused> {
    let (_, seq, layers) = shape;
    if u.v >= 2 * layers as usize {
        return Err(r2(format_args!("unit {} of {} norms", u.v, 2 * layers)));
    }
    let table = cv::v4::boundary_slot_table_at(seq, layers, stmt).ok_or_else(|| r2("no boundary slot table"))?;
    let name = format!("rowscale_vec_{}", u.v);
    let slot = table.iter().find(|s| s.name == name).ok_or_else(|| r2(format_args!("no slot {name}")))?;
    if slot.log_size as usize != u.z.len() {
        return Err(r2(format_args!("{name} has {} variables, point {}", slot.log_size, u.z.len())));
    }
    if !crate::committed_rowscale::rowscale_fracs_in_domain(&[u.frac]) {
        return Err(r2("declared exponent outside the domain"));
    }
    let two_k = crate::resident::reduce::lift(crate::wide::pow2::<Goldilocks>(u.frac as i32));
    let coef = u.c * two_k.inverse().ok_or_else(|| r2("2^k not invertible"))?;
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or_else(|| r2("1 + X not invertible"))?;
    let z2 = x2 * (one + x2).inverse().ok_or_else(|| r2("1 + X^2 not invertible"))?;
    let tail = (one + x) * (one + x2);
    let cell = geo.scal_cell_region(oend_scal_cells(stmt), HEAD_END_MAX, q, 0).map_err(r2)?;
    let data = cv::LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: slot.offset,
        log_size: slot.log_size,
        point: u.z.iter().map(|p| to_gf(*p)).collect::<Result<Vec<_>, _>>()?,
        coef: to_gf(coef)?,
    };
    let scalar = cv::LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: cell,
        log_size: 2,
        point: vec![to_gf(z1)?, to_gf(z2)?],
        coef: to_gf(u.kappa * tail)?,
    };
    Ok(cv::LinClaim { terms: vec![data, scalar], value: to_gf(u.a_u)? })
}

// P-RSL-1 (E-33 N8 poison row): a build whose binder skips the unit-count guard. A test seam only
// (never set outside the tests): it shows that the guard of `bind_oend`, not another check, refuses a
// proof that leaves out `L_u(v)`. Same pattern as `head_a::SkipGuard` and `SkipSplit`.
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static P_RSL_1: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Poison row P-RSL-1: while alive, [`bind_oend`] skips its unit-count guard (R2 arity).
#[cfg(any(test, feature = "test-support"))]
pub struct PRsl1;

#[cfg(any(test, feature = "test-support"))]
impl PRsl1 {
    pub fn on() -> Self {
        P_RSL_1.with(|c| c.set(true));
        PRsl1
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for PRsl1 {
    fn drop(&mut self) {
        P_RSL_1.with(|c| c.set(false));
    }
}

fn skip_count_guard() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return P_RSL_1.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

/// `O_end` binder of the `rsl_u` band (`q = 535..=566`): 1 linear claim `L_u(v)` per norm unit,
/// `2 L` in all. Returns the count pushed (it joins the schedule's linear claim total). Inert (0 claims)
/// at every byte but the linked 0xF5 arm. This is the R2 guard that replaces the per-site claim
/// count of the row-scale batch (E-33 A2 ARITY): the count of `u` finals must be exactly `2 L`.
pub fn bind_oend(v: &mut V4Verifier, owner: &OendOwner) -> Result<usize, Refused> {
    let b = v.st.sb14().get(8).copied().unwrap_or(0);
    let us = ml::take_u();
    if !ml::linked_byte(b) {
        return Ok(0);
    }
    let shape = v.st.shape;
    let n = 2 * shape.2 as usize;
    if n as u64 > owner.groups() || (us.len() != n && !skip_count_guard()) {
        return Err(r2(format_args!("{} unit finals for {} norms (band of {})", us.len(), n, owner.groups())));
    }
    let geo = v.head_geo()?;
    let mut seen = vec![false; n];
    for u in &us {
        if u.v >= n || std::mem::replace(&mut seen[u.v], true) {
            return Err(r2(format_args!("unit {} twice or outside the {} norms", u.v, n)));
        }
        let c = l_u_claim(&geo, b, shape, u, owner.q_first + u.v as u64)?;
        v.lin_claim(c)?;
    }
    Ok(n)
}
