//! Masked rowscale arm (pure move from `masked_port.rs` in the S0 seam; L1a adds the linked arm).

use super::super::masked_arm::MaskRefusal;
use super::super::{absorb_row_scales, eq_weights_ext, lift, B, E};
use super::rsl_c1b::{self, NAME_RSL_LINK_REFUSED, NAME_RSL_POINT_DEGENERATE, NAME_RSL_UNLINKED};
use super::{
    bind_inputs, c1b_refused, rs_link_off_part_f, run, shape, statement, statement_byte, ClearPart,
    NAME_ARITY, NAME_RS_LINK,
};
use crate::matmul::EvalClaim;
use crate::skel::v4v::{Refused, V4Site};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

pub fn rowscale(
    scale: &[B],
    link: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &super::super::RowscaleReduceProof,
) -> Result<EvalClaim<E>, Refused> {
    super::super::masked_arm::require_masked(statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    // L1a (E-33 r4): the linked unit at 0xF5 once part 5 is off CLEAR_AT_C1B.
    if rsl_c1b::linked_byte(statement_byte()) {
        return rowscale_linked(link, n_row_vars, n_col_vars, n_claim, t, proof);
    }
    // The link is kept only at RS_LINK_OFF_BYTE: scales are in clear and the
    // site claim is derived from them (CC-47); elsewhere it is refused.
    if link.is_some() && !rs_link_off_part_f(statement_byte()) {
        return Err(shape(NAME_RS_LINK));
    }
    // Z2-A1: the clear-scale form is part 5; at 0xF5 it passes only while on CLEAR_AT_C1B.
    if rs_link_off_part_f(statement_byte()) {
        c1b_refused(ClearPart::RowscaleLinkOff)?;
    }
    if n_claim.point.len() != n_row_vars + n_col_vars || scale.len() != 1usize << n_row_vars {
        return Err(shape(NAME_ARITY));
    }
    let clear_empty =
        proof.sumcheck.round_polys.is_empty() && proof.u_final.is_zero() && proof.x_final.is_zero();
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    absorb_row_scales(t, scale);
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    let eq_r = eq_weights_ext(r_r);
    let u: Vec<E> = eq_r.iter().zip(scale).map(|(&e, &s)| e * lift(s)).collect();
    let phi = |pt: &[E], f: &[E]| crate::sumcheck_ext::eval_ext_mle(&u, pt) * f[0];
    let out = run(t, "rowscale", &proof.masked, true, n_claim.value, n_row_vars, 2, 1, phi)?;
    bind_inputs("rowscale", &[(n_claim.value, E::one())]);
    super::s4_read_unit1(n_claim)?;
    let m = proof.masked.as_ref().expect("gated");
    if let Some(rs) = link {
        if rs.n_row_vars != n_row_vars {
            return Err(shape(NAME_ARITY));
        }
        // Derived claim scale_slot~(z) from the clear scales, same point as the
        // old link push (push_u_final); the batch discharges it on the commitment.
        let u_final = crate::sumcheck_ext::eval_ext_mle(&u, &out.point);
        rs.push_u_final(r_r, &out.point, u_final).ok_or_else(|| shape(NAME_ARITY))?;
    }
    let point: Vec<E> = r_c.iter().chain(&out.point).copied().collect();
    Ok(EvalClaim { point, value: m.finals[0] })
}

/// The linked unit (E-33 r4): 2 secret atoms, `phi = A_x A_u`, no row-scale absorb, no clear `u`,
/// no per-site `push_u_final`. The `u` final leaves the layer closing for `O_end`, where the
/// verifier builds `L_u(v)` itself (`skel::v4v::rsl_c1b::bind_oend`).
fn rowscale_linked(
    link: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &super::super::RowscaleReduceProof,
) -> Result<EvalClaim<E>, Refused> {
    let rs = link.ok_or_else(|| shape(NAME_RSL_UNLINKED))?;
    // 2 raised rounds need 2 rounds; the claim and the link have the unit's row arity
    if n_row_vars < 2 || rs.n_row_vars != n_row_vars || n_claim.point.len() != n_row_vars + n_col_vars {
        return Err(shape(NAME_ARITY));
    }
    let clear_empty =
        proof.sumcheck.round_polys.is_empty() && proof.u_final.is_zero() && proof.x_final.is_zero();
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    // phi is the product of the 2 masked finals; no row scale is absorbed (the root is at BR14)
    let phi = |_pt: &[E], f: &[E]| f[0] * f[1];
    let out = run(t, "rowscale", &proof.masked, true, n_claim.value, n_row_vars, 2, 2, phi)?;
    bind_inputs("rowscale", &[(n_claim.value, E::one())]);
    super::s4_read_unit1(n_claim)?;
    let m = proof.masked.as_ref().expect("gated");
    // R3: u~(point) = C scale~(z) needs every coordinate factor of the fuse nonzero
    let (c, z) = crate::committed_rowscale::fuse_eq_points(r_r, &out.point)
        .ok_or_else(|| shape(NAME_RSL_POINT_DEGENERATE))?;
    if rs.slot == 0 || rs.slot >= rs.fracs.len() {
        return Err(shape(NAME_RSL_LINK_REFUSED));
    }
    rsl_c1b::split_closing(rs.slot, rs.fracs, &out.point, c, z)?;
    let point: Vec<E> = r_c.iter().chain(&out.point).copied().collect();
    Ok(EvalClaim { point, value: m.finals[0] })
}
