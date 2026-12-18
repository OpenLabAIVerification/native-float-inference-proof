//! Cast rules of statement version 4 (v1.4.4, spec of record: 11.1, 11.3,
//! "cast value above the non-saturable bound at <site>"): the 5 fp8 site
//! kinds are non-saturable (T-5 non-saturable form, `T = 448 << f`). The
//! verifier side is `cast_exact::screen_casts` with `site_ok_at(STMT_V4)`;
//! the refusal below is the PROVER's, the verifier has no counterpart.

use super::cast_exact::CastInst;
use zkml_verifier::fasr_next::cast_kind;

/// The `<site>` name of 1 of the 5 non-saturable fp8 kinds at version 4.
pub fn nonsat_site(kind: u8) -> Option<&'static str> {
    Some(match kind {
        cast_kind::N1_WIDE => "attn.n1_wide",
        cast_kind::K => "attn.k",
        cast_kind::V => "attn.v",
        cast_kind::Q_ROPED => "attn.q_roped",
        cast_kind::GATE => "mlp.gate",
        _ => return None,
    })
}

/// The prover device scan's site at `stmt`: [`nonsat_site`], plus `mlp.normed` at exact `0xF6`
/// only, where its scale is the F-1 constant `FRAC_NORMED_OP` and not a fit to the data.
pub fn nonsat_site_at(stmt: u8, kind: u8) -> Option<&'static str> {
    nonsat_site_core(&zkml_verifier::fasr_next::is_v6zk, stmt, kind)
}

/// [`nonsat_site_at`] with the `0xF6` key as a parameter (the tests run the wrong keys).
pub fn nonsat_site_core(key: &dyn Fn(u8) -> bool, stmt: u8, kind: u8) -> Option<&'static str> {
    nonsat_site(kind).or_else(|| (key(stmt) && kind == cast_kind::NORMED).then_some("mlp.normed"))
}

/// The 5 kinds in the spec's order.
pub const NONSAT_KINDS: [u8; 5] = [
    cast_kind::N1_WIDE,
    cast_kind::K,
    cast_kind::V,
    cast_kind::Q_ROPED,
    cast_kind::GATE,
];

/// The prover scan, before any commitment: the first element of the integer
/// image `w` of site kind `kind` at frac `f` with `|w| > T = 448 << f`.
/// `None` for a kind outside the 5 or when every element is within `T`.
pub fn nonsat_bound_refusal(kind: u8, f: u32, w: &[i128]) -> Option<String> {
    let site = nonsat_site(kind)?;
    let t = 448i128.checked_shl(f)?;
    w.iter()
        .any(|&x| x.unsigned_abs() > t as u128)
        .then(|| format!("cast value above the non-saturable bound at {site}"))
}

/// [`nonsat_bound_refusal`] for one instance: a capped V table (R2') reads its
/// own top `T_cap` and refuses by the cap name; any other site reads `448 << f`.
pub fn site_bound_refusal(inst: &CastInst, w: &[i128]) -> Option<String> {
    let Some(k) = inst.table.kcap else {
        return nonsat_bound_refusal(inst.p.kind, inst.p.q.f, w);
    };
    let t = super::cast_table::fp8_t_cap(&inst.p.q, k) as u128;
    w.iter()
        .any(|&x| x.unsigned_abs() > t)
        .then(|| super::requant::NAME_V_CAP.to_string())
}

/// [`site_bound_refusal`] at statement byte `stmt`: also scans `mlp.normed` at exact `0xF6`
/// ([`nonsat_site_at`]), with `T = 448 << f` and the same refusal text.
pub fn site_bound_refusal_at(stmt: u8, inst: &CastInst, w: &[i128]) -> Option<String> {
    if inst.table.kcap.is_none() && nonsat_site(inst.p.kind).is_none() {
        let site = nonsat_site_at(stmt, inst.p.kind)?;
        let t = 448u128.checked_shl(inst.p.q.f)?;
        return w
            .iter()
            .any(|&x| x.unsigned_abs() > t)
            .then(|| format!("cast value above the non-saturable bound at {site}"));
    }
    site_bound_refusal(inst, w)
}
