use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use ark_ff::{Field, One, Zero};

use super::head_p312_c1b::OEX3_HEAD_END_MAX;
use super::{no, LinClaim, MixedKind, Refused, V4Site, V4Verifier};
use crate::committed_rowscale::oracle6_suffix;
use crate::fasr_next::c2p::oend as c2p_oend;
use crate::fasr_next::c2p::pcs::ORACLE_CAST_Y;
use crate::fasr_next::c2p_verify as cv;
use crate::fasr_next::cast_exact::c2p_y_rho_offset_at;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::ext_bytes;
use crate::fasr_next::ft::RtieHomePlan;
use crate::fasr_next::ft_stack::{RtieLevelClosing, RtieVerified};
use crate::fasr_next::head_masked::{e_u, kappa, Cell, ClaimKind, E as E3, MaskId, UnitId};
use crate::fasr_next::msc::{self, TieItem, TieKind, ORACLE_BOUNDARY};
use crate::fasr_next::n3_iface::{N3LayerSite, N3_Y_RHO_OFFSET};
use crate::fasr_next::n3_slot0::mode_t::{
    self, GroupLeaf, LeafInput, N3Home, N3ModeTOut, K_BIND, K_TIE, K_XB0, K_XZ, M_COL0, M_G, M_GRP0, M_LEAF0, M_Z,
    N3_MG_LAYER15_RS_GROUP, N3_OPTA_RS_COUNT, N3_OPTA_RS_FIRST, NCOLS, NLEAF, Q_N3_BAND0_FIRST,
    Q_N3_BAND0_LAST, Q_N3_OEND_READER, U_BIND, U_TIE,
};
use crate::fasr_next::n3_slot0::mode_t_v2::{
    self, N3ModeTV2Out, N3X0Out, K_XB0_V2, K_XZ_V2, M_COL0_V2, M_G_V2, M_Z_V2, N3_V2_RANGE_COL_IDX,
    N3_V2_RANGE_WIDTHS, N3_V2_SITE0_RS_COUNT, N3_V2_SITE0_RS_FIRST_VAL, N3_V2_SITE1_ALIGN_PAD_RS,
    N3_V2_SITE1_MCOL_RS_FIRST, N3_V2_SITE1_MG_RS_GROUP, N3_V2_SITE1_MZ_RS_GROUP, NCOLS_V2, NCOLS_X0,
    NLEAF_V2, N_MODE_T_X0_CLAIMS, N_O1_COLS_V2, N_X0_COLS, RADIX_B, UB_V2_DEGS, UB_X0_COLORS,
    X0_LOGICAL_SLOT, X0_RANGE17_EXACT_COLS, X0_RANGE17_EXACT_COUNT, X0_RANGE17_LOG_SLOTS,
    X0_RANGE17_NT, X0_RANGE17_SUB_COUNT, X0_RANGE17_SUB_SPECS, X0_RANGE20_COLS,
    X0_RANGE20_LOG_SLOTS, X0_RANGE20_NT,
};
use crate::fasr_next::n3_slot0::{N3Col, N3Name};
use crate::resident::reduce::masked_port::ORACLE_LAYER_MAIN;
use crate::skel::mask_slot::{
    n3_main15_col_offset, n3_main15_col_offset_at, oen3a_cell, oend_scal_cells, oend_v7_n3_u_abs,
    oex0_rtie_inst_rel_bases, slot_base_checked, HeadGeo, OendOwner, N3_MAIN15_DATA_COLS,
    N3_V2_MAIN15_DATA_COLS, OEND_V7_N3_U_COUNT, OEND_V7_N3_U_REL_END, OEX0_RTIE_ALIGN_PAD_FIRST,
    OEX0_RTIE_BIG_INST0, OEX0_RTIE_BIG_INST1, OEX0_RTIE_HOMES_INST0, OEX0_RTIE_HOMES_INST1,
    OEX0_RTIE_REL_BLINDS_FIRST, OEX0_RTIE_REL_END, OEX0_RTIE_REL_FIRST, OEX0_RTIE_REL_HOMES_FIRST,
    OEX0_RTIE_REL_SMALL_FIRST, OEX0_RTIE_SMALL_INST0, OEX0_RTIE_SMALL_INST1,
    OEX0_SC_ALIGN_PAD_FIRST, OEX0_SC_BIG_COUNT, OEX0_SC_REL_END, OEX0_SC_REL_FIRST,
    OEX0_SC_REL_SCAL_FIRST, OEX0_SC_REL_SMALL_FIRST, OEX0_SC_SCAL_COUNT, OEX0_SC_SMALL_COUNT,
    ROUND_FRAME, R_B_START, R_S_START,
};

/// Mode T N3 `O_end` duties remained open or were never reconciled before `O_end`.
pub const NAME_N3_DUTY_OPEN: &str = mode_t::NAME_N3_DUTY_OPEN;
/// A Mode T N3 RTIE leaf mask cell was read more than once (violates read-once hygiene).
pub const NAME_N3_LEAF_READONCE: &str = mode_t::NAME_N3_LEAF_READONCE;
/// Mode T linear claim spans Oracle 1 (`C2P_MAIN(15)`) and Oracle 6 (`O_end`).
pub const NAME_N3_CROSS_ORACLE: &str = mode_t::NAME_N3_CROSS_ORACLE;
/// An Option A Mode T mask group (`O_end` `q = 1393..=1404` / `OE-N3A`, or layer-15 `R-S`
/// `16,356..=16,383`) violated its exact read-count rule.
pub const NAME_N3_BAND_READS: &str =
    "Mode T N3 O_end/layer home group read-count violation";
/// Mode T `O_end` or layer-15 slot layout or runtime placement refusal.
pub const NAME_N3_SLOT: &str = "Mode T N3 O_end home slot layout mismatch";

/// Statement gate: Mode T N3 live path is exact `0xF6` only.
pub fn mode_t_live(stmt: u8) -> bool {
    zkml_verifier::fasr_next::is_v6zk(stmt)
}

/// Convert `Goldilocks3` (`head_masked::E`) to `cv::gf::E`.
fn to_cv_e(x: E3) -> Result<cv::gf::E, Refused> {
    cv::gf::E::from_bytes(&ext_bytes(&[x])).ok_or_else(|| Refused {
        site: V4Site::Statement,
        why: "n3_oend_c1b: non-GF(p^3) element".into(),
    })
}

/// Goldilocks3 scalar-group `(z1, z2, tail)` folding constants for `log_size = 2`.
fn scalar_consts_e3() -> Result<(E3, E3, E3), String> {
    let one = E3::one();
    let x = E3::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    Ok((z1, z2, (one + x) * (one + x2)))
}

/// Goldilocks3 scalar-group `msc::LinTerm<E3>` on oracle `oracle` at `offset` (`log_size = 2`).
fn scalar_term_e3(oracle: u32, offset: u64, coef: E3) -> Result<msc::LinTerm<E3>, String> {
    let (z1, z2, tail) = scalar_consts_e3()?;
    Ok(msc::LinTerm {
        oracle,
        offset,
        log_size: 2,
        point: vec![z1, z2],
        coef: coef * tail,
    })
}

/// Goldilocks3 scalar-group `cv::verify::LinTerm` on `ORACLE_LAYER_MAIN` (`log_size = 2`).
fn layer_scalar_term_cv(offset: u64, coef: E3) -> Result<cv::verify::LinTerm, Refused> {
    let (z1, z2, tail) =
        scalar_consts_e3().map_err(|why| Refused { site: V4Site::Statement, why })?;
    Ok(cv::verify::LinTerm {
        oracle: ORACLE_LAYER_MAIN,
        offset,
        log_size: 2,
        point: vec![to_cv_e(z1)?, to_cv_e(z2)?],
        coef: to_cv_e(coef * tail)?,
    })
}

/// Goldilocks3 LSB-first `eq_table(point)` matching `c2p_verify::gf::eq_table`.
fn eq_table_lsb_e3(point: &[E3]) -> Vec<E3> {
    let mut t = vec![E3::one()];
    for &b in point {
        let hi: Vec<E3> = t.iter().map(|&v| v * b).collect();
        let mut next = Vec::with_capacity(2 * t.len());
        next.extend(t.iter().zip(&hi).map(|(&v, &h)| v - h));
        next.extend(hi);
        t = next;
    }
    t
}

fn recover_and_verify_lsb_point(
    ns: usize,
    weights: &[E3],
    scale: E3,
    label: &str,
) -> Result<Vec<E3>, Refused> {
    let len = 1usize << ns;
    if weights.len() != len {
        return no(V4Site::Input, format!("{}: {label} len mismatch", N3Name::ModeTShape.name()));
    }
    let inv_scale = scale.inverse().ok_or_else(|| Refused {
        site: V4Site::Input,
        why: format!("{}: {label} zero scale", N3Name::ModeTShape.name()),
    })?;
    let mut point = vec![E3::zero(); ns];
    for (idx, &w) in weights.iter().enumerate() {
        let q = w * inv_scale;
        for b in 0..ns {
            if ((idx >> b) & 1) == 1 {
                point[b] += q;
            }
        }
    }
    let check = eq_table_lsb_e3(&point);
    for (idx, (&w, &want_q)) in weights.iter().zip(check.iter()).enumerate() {
        if w != scale * want_q {
            return no(
                V4Site::Input,
                format!("{}: {label} eq-point mismatch at index {idx}", N3Name::ModeTShape.name()),
            );
        }
    }
    Ok(point)
}

/// Goldilocks3 round-block `msc::LinTerm<E3>`s at `offset` on `oracle`, matching
/// `resident::reduce::masked_arm::block::block_terms(g, ne)` (`ne = 2` for `d <= 3` -> `TieKind::Block`
/// / 16 cells, `ne = 3` for `4..=7` -> `TieKind::Block32` / 32 cells). Works identically across
/// `default` and `field_k3` builds.
fn round_block_e3(
    oracle: u32,
    g: E3,
    d: usize,
    offset: u64,
) -> Result<(Vec<msc::LinTerm<E3>>, TieKind), Refused> {
    let (ne, kind) = match d {
        1..=3 => (2usize, TieKind::Block),
        4..=7 => (3usize, TieKind::Block32),
        _ => {
            return no(
                V4Site::Input,
                format!("{}: unsupported round degree {d}", N3Name::ModeTShape.name()),
            );
        }
    };
    let mut raw: Vec<(Vec<E3>, E3)> = vec![(Vec::new(), E3::one())];
    for i in 0..ne {
        let xi = (0..i).fold(g, |a, _| a * a);
        let one_p = E3::one() + xi;
        let inv = if one_p.is_zero() { None } else { one_p.inverse() };
        let mut next = Vec::with_capacity(raw.len() * if inv.is_none() { 2 } else { 1 });
        for (p, c) in &raw {
            match inv {
                None => {
                    for bit in 0..2u64 {
                        let mut q = p.clone();
                        q.push(E3::from_base(crate::fasr_next::field::B::from(bit)));
                        next.push((q, if bit == 0 { *c } else { *c * xi }));
                    }
                }
                Some(inv_v) => {
                    let mut q = p.clone();
                    q.push(xi * inv_v);
                    next.push((q, *c * one_p));
                }
            }
        }
        raw = next;
    }
    let (z1, z2, tail) =
        scalar_consts_e3().map_err(|why| Refused { site: V4Site::Statement, why })?;
    let mut terms = Vec::with_capacity(raw.len());
    for (mut pt, coef) in raw {
        pt.push(z1);
        pt.push(z2);
        terms.push(msc::LinTerm {
            oracle,
            offset,
            log_size: (ne + 2) as u32,
            point: pt,
            coef: coef * tail,
        });
    }
    Ok((terms, kind))
}

/// Split a degree-4 32-cell `ORACLE_BOUNDARY` round block (`Ragged A`, `off_terms.is_empty()`)
/// into two 16-cell (`log_size = 4`) halves so `L_CB` always carries `>= 2` terms (`msc::check_forms`).
fn split_big_block_oend_e3(g: E3, at: u64) -> Result<Vec<msc::LinTerm<E3>>, Refused> {
    let (raw, _) = round_block_e3(ORACLE_BOUNDARY, g, 4, at)?;
    let mut out = Vec::with_capacity(raw.len() * 2);
    for t in raw {
        if t.log_size != 5 || t.point.len() != 5 {
            return no(V4Site::Statement, format!("{NAME_N3_SLOT}: unexpected OE-X0RTIE big-block shape"));
        }
        let p4 = t.point[4];
        let p_lo = t.point[..4].to_vec();
        out.push(msc::LinTerm {
            oracle: ORACLE_BOUNDARY,
            offset: at,
            log_size: 4,
            point: p_lo.clone(),
            coef: t.coef * (E3::one() - p4),
        });
        out.push(msc::LinTerm {
            oracle: ORACLE_BOUNDARY,
            offset: at + 16,
            log_size: 4,
            point: p_lo,
            coef: t.coef * p4,
        });
    }
    Ok(out)
}

/// Goldilocks3 round-block `cv::verify::LinTerm`s at `offset` on `ORACLE_LAYER_MAIN`.
fn round_block_cv(g: E3, d: usize, offset: u64) -> Result<(Vec<cv::verify::LinTerm>, TieKind), Refused> {
    let (raw, kind) = round_block_e3(ORACLE_LAYER_MAIN, g, d, offset)?;
    let mut terms = Vec::with_capacity(raw.len());
    for t in raw {
        let mut cv_pt = Vec::with_capacity(t.point.len());
        for p in t.point {
            cv_pt.push(to_cv_e(p)?);
        }
        terms.push(cv::verify::LinTerm {
            oracle: t.oracle,
            offset: t.offset,
            log_size: t.log_size,
            point: cv_pt,
            coef: to_cv_e(t.coef)?,
        });
    }
    terms.sort_by_cached_key(cv::verify::LinTerm::bytes);
    Ok((terms, kind))
}

/// Map Mode T v1's 11 committed `N3Col` variants (`A1..=Asq`) to their `0..11` column index in
/// `C2P_MAIN(15)`. Legacy non-Mode-T variants (`T, Q, Lo, Hi`) and `V2` return `None`.
pub fn n3_col_main15_index(col: N3Col) -> Option<u64> {
    match col {
        N3Col::A1 => Some(0),
        N3Col::C0 => Some(1),
        N3Col::Rem => Some(2),
        N3Col::S => Some(3),
        N3Col::Ql0 => Some(4),
        N3Col::Vl0 => Some(5),
        N3Col::L1l0 => Some(6),
        N3Col::L1l1 => Some(7),
        N3Col::L2l0 => Some(8),
        N3Col::L2l1 => Some(9),
        N3Col::Asq => Some(10),
        N3Col::T | N3Col::Q | N3Col::Lo | N3Col::Hi | N3Col::V2(_) => None,
    }
}

/// Statement-aware `C2P_MAIN(15)` column index lookup: `0xF7` accepts ONLY `N3Col::V2(0..107)`;
/// `0xF6` accepts ONLY `A1..=Asq` (refusing `V2`).
pub fn n3_col_main15_index_at(stmt: u8, col: N3Col) -> Option<u64> {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        match col {
            N3Col::V2(c) if u64::from(c) < N3_V2_MAIN15_DATA_COLS => Some(u64::from(c)),
            _ => None,
        }
    } else {
        n3_col_main15_index(col)
    }
}

/// Runtime placement of layer 15's Mode T columns (`11` at `0xF6`, `107` at `0xF7`) and `Y_rho` sink term.
#[derive(Clone, Debug)]
pub struct N3Layer15Layout {
    pub stmt: u8,
    pub log_n: u32,
    pub data_end: u64,
    pub ns: u32,
    /// Layer-15 `ORACLE_CAST_Y` (`2`) linear term discharging `G~(rho)` in `SinkG`.
    pub y_rho_term: Option<cv::verify::LinTerm>,
}

/// Verified Mode T output: v1 (`0xF6`, `11` Oracle-1 columns) or v2 (`0xF7`, `107` Oracle-1 columns).
#[derive(Clone)]
enum PendingOut {
    V1(N3ModeTOut),
    V2(N3ModeTV2Out),
}

const _: () = assert!(N3_V2_SITE0_RS_FIRST_VAL == crate::skel::mask_slot::N3_V2_SITE0_RS_FIRST);
const _: () = assert!(N3_V2_SITE0_RS_COUNT == crate::skel::mask_slot::N3_V2_SITE0_RS_COUNT);

impl PendingOut {
    fn layer(&self) -> u16 {
        match self {
            PendingOut::V1(o) => o.layer,
            PendingOut::V2(o) => o.layer,
        }
    }
    fn sink_layer(&self) -> u16 {
        match self {
            PendingOut::V1(o) => o.sink.layer,
            PendingOut::V2(o) => o.sink.layer,
        }
    }
    fn claims(&self) -> &[crate::fasr_next::head_masked::Claim] {
        match self {
            PendingOut::V1(o) => &o.claims,
            PendingOut::V2(o) => &o.claims,
        }
    }
    #[cfg(test)]
    fn claims_mut(&mut self) -> &mut Vec<crate::fasr_next::head_masked::Claim> {
        match self {
            PendingOut::V1(o) => &mut o.claims,
            PendingOut::V2(o) => &mut o.claims,
        }
    }
    fn is_v2(&self) -> bool {
        matches!(self, PendingOut::V2(_))
    }
    fn logical_slot(&self) -> usize {
        match self {
            PendingOut::V1(_) => 0,
            PendingOut::V2(o) => o.st().slot as usize,
        }
    }
}

/// The leaf claim of the noted Mode T: RTIE leaf (`0xF6`), RP `G_N3` group (`0xF6`), or `G_N3`
/// `WitLeafSink::Column` verified `(offset, width)` pairs (`0xF7` Mode T v2).
enum PendingLeaf {
    Std(LeafInput),
    Group(GroupLeaf),
    ColumnV2(Vec<(u64, u32)>),
}

impl PendingLeaf {
    /// The 2 `G_N3` child mask groups and coefficients of the `0xF6` group form.
    fn group_mq(&self) -> Option<[(u32, E3); 2]> {
        match self {
            PendingLeaf::Std(_) | PendingLeaf::ColumnV2(_) => None,
            PendingLeaf::Group(g) => Some(g.m_q),
        }
    }
}

struct PendingN3 {
    layout: N3Layer15Layout,
    out: PendingOut,
    leaf: PendingLeaf,
    /// Read counter per RTIE leaf mask id (initialized to 1 for `SIGMA_B`; 2nd reader refused).
    leaf_readers: BTreeMap<MaskId, usize>,
    layer_emitted: bool,
    oend_bound: bool,
}

struct PendingX0 {
    out: N3X0Out,
    oend_bound: bool,
}

#[derive(Clone, Debug)]
struct BoundX0Meta {
    ns: usize,
    nd: usize,
    n_sc_big: usize,
    n_sc_small: usize,
    plans: [RtieHomePlan; 2],
}

/// H1 ownership ledger built by `layer_lin_claims` for a Mode T layer, read by
/// `owns_layer_rs_term` / `owns_layer_scalar_term` and `check_layer_scalar_reads` during
/// `v4v::bind_final_scalar_claims_with_blocks`.
struct EmittedLayerClaims {
    stmt: u8,
    layer: u32,
    log_n: u32,
    rs_cells: BTreeSet<u64>,
    /// `0xF7` Site-1 (`X2`) Block32 round frames in `R-S [15_856..16_136)` (`(abs_offset, log_size)`).
    rs_block_cells: BTreeSet<(u64, u32)>,
    /// `0xF7` Site-1 1-group alignment pad cell (`q = 16_136`, strictly 0-read).
    rs_pad_cell: Option<u64>,
    claim_bytes: BTreeSet<Vec<u8>>,
}

thread_local! {
    static PENDING_MAP: RefCell<BTreeMap<(u32, N3LayerSite), PendingN3>> = const { RefCell::new(BTreeMap::new()) };
    static PENDING_X0: RefCell<Option<PendingX0>> = const { RefCell::new(None) };
    static BOUND_X0_META: RefCell<Option<BoundX0Meta>> = const { RefCell::new(None) };
    static RECORDED_XCLOSE_X0: RefCell<Option<Vec<u8>>> = const { RefCell::new(None) };
    static EMITTED: RefCell<Option<EmittedLayerClaims>> = const { RefCell::new(None) };
}

/// A live Mode T note whose layer claims ([`layer_lin_claims`]) were not taken on this thread.
pub fn layer_claims_open() -> bool {
    PENDING_MAP.with(|m| {
        m.borrow()
            .values()
            .any(|p| mode_t_live(p.layout.stmt) && !p.layer_emitted)
    })
}

/// Return true if any verified Mode T layer note is currently stashed in `PENDING_MAP`.
pub(crate) fn has_pending_note() -> bool {
    PENDING_MAP.with(|m| !m.borrow().is_empty())
}

pub fn recorded_xclose_x0_bytes() -> Option<Vec<u8>> {
    RECORDED_XCLOSE_X0.with(|r| r.borrow().clone())
}

/// Extract the verified wire `C2P_MAIN(layer)` commitment root directly from the installed
/// `V4Verifier` (`v.f6.entries[layer].c2p.main_root` and/or `v.den_wires[layer].db_proof.main_root`).
/// Refuses mismatch between the two sources or an all-zero root with `N3Name::Root`.
pub fn layer_main_root_from_v4drv(layer: u32) -> Result<Option<[u8; 32]>, String> {
    if !crate::skel::v4drv::installed() {
        return Ok(None);
    }
    let Some(res) = crate::skel::v4drv::with(|v| {
        // Non-destructive: `take_entries` / `take_den_wire` never blank this lookup.
        Ok(v.layer_main_roots(layer).unwrap_or((None, None)))
    }) else {
        return Err(format!("{}: v4drv root read failed", N3Name::Root.name()));
    };
    let (from_f6, from_den) = res;
    if let (Some(a), Some(b)) = (from_f6, from_den) {
        if a != b {
            return Err(format!(
                "{}: C2P_MAIN({layer}) root mismatch between f6 entry and den_wire",
                N3Name::Root.name()
            ));
        }
    }
    match from_f6.or(from_den) {
        Some(r) if r == [0u8; 32] => Err(format!(
            "{}: zero C2P_MAIN({layer}) root in v4drv",
            N3Name::Root.name()
        )),
        Some(r) => Ok(Some(r)),
        None => Ok(None),
    }
}

/// Clear all pending Mode T binder and H1 ownership state on this thread (called at model verifier
/// entry/exit and on proof begin).
pub fn reset() {
    PENDING_MAP.with(|m| m.borrow_mut().clear());
    PENDING_X0.with(|p| *p.borrow_mut() = None);
    BOUND_X0_META.with(|b| *b.borrow_mut() = None);
    RECORDED_XCLOSE_X0.with(|r| *r.borrow_mut() = None);
    EMITTED.with(|e| *e.borrow_mut() = None);
    sink_g_reset();
}

// ---- S4-04 (S4_WA): the masked SinkG inner-product reduction at layer 15 Mode T (T39B W1) ----

/// A SinkG proof is on the wire for a proof that has none (stage without a live Mode T), or was never read.
pub const NAME_S4_SINKG_EXTRA: &str = "n3_mode_t: SinkG proof staged but not consumed";
/// Layer 15 Mode T is live and no SinkG proof was staged for it.
pub const NAME_S4_SINKG_MISSING: &str = "n3_mode_t: SinkG proof missing at exact 0xF6";

pub const NAME_S4_SINKG_PLAN: &str = "n3_mode_t: SinkG mask homes differ from the record plan";
/// The SinkG proof of a layer other than the Mode T layer.
pub const NAME_S4_SINKG_LAYER: &str = "n3_mode_t: SinkG proof is for another layer";

/// The decoded SinkG proof of layer `L - 1` and its mask homes from the plan (`t39b_plan::SinkGSlots`).
#[derive(Clone, Debug)]
pub struct StagedSinkG {
    pub layer: u32,
    pub proof: crate::fasr_next::t39b_wire::SinkGMaskedIpProof<E3>,
    /// First of the 16 contiguous degree-2 `R-B` round frames.
    pub rb_start: u64,
    /// `R-S` group of `m_y` (`SinkGSlots::q_my`).
    pub my_rs_group: u32,
}

struct VerifiedSinkG {
    layer: u32,
    rb_start: u64,
    my_rs_group: u32,
    out: crate::fasr_next::rld::SinkGVerifyOut<E3>,
}

thread_local! {
    static STAGED_SINK_G_MAP: RefCell<BTreeMap<(u32, N3LayerSite), StagedSinkG>> = const { RefCell::new(BTreeMap::new()) };
    static VERIFIED_SINK_G_MAP: RefCell<BTreeMap<(u32, N3LayerSite), VerifiedSinkG>> = const { RefCell::new(BTreeMap::new()) };
}

/// Clear the staged and verified SinkG state (the S4 verifier scope calls this on every exit).
pub fn sink_g_reset_all() {
    sink_g_reset();
}

/// Is any SinkG proof staged or verified on this thread (tests, scope leftovers)?
pub fn sink_g_pending() -> bool {
    STAGED_SINK_G_MAP.with(|s| !s.borrow().is_empty())
        || VERIFIED_SINK_G_MAP.with(|s| !s.borrow().is_empty())
}

/// Site-aware SinkG mask homes of the record plan at `(stmt, layer, site)` (`t39b_specs::layer_plan_at_stmt`).
pub fn record_sink_g_slots_at(
    stmt: u8,
    layer: u32,
    site: N3LayerSite,
) -> Result<crate::fasr_next::t39b_plan::SinkGSlots, Refused> {
    let plan = crate::fasr_next::t39b_specs::layer_plan_at_stmt(stmt, layer as u16).map_err(|e| Refused {
        site: V4Site::Input,
        why: format!("{NAME_S4_SINKG_PLAN}: layer_plan_at_stmt: {e}"),
    })?;
    plan.sink_g_for(site).ok_or_else(|| Refused {
        site: V4Site::Input,
        why: format!("{NAME_S4_SINKG_PLAN}: layer {layer} plan has no SinkG for {site:?}"),
    })
}

/// The SinkG mask homes of the record plan at statement byte `stmt` (`layer = 15, X3`):
/// first of the 16 `R-B` frames and the `R-S` group of `m_y`. The verifier derives them here; the wire stager supplies none.
pub fn record_sink_g_plan_at(stmt: u8) -> Result<(u64, u32), Refused> {
    let sg = record_sink_g_slots_at(stmt, 15, N3LayerSite::X3)?;
    Ok((sg.rb.start, sg.q_my))
}

/// [`record_sink_g_plan_at`] at exact `0xF6` (keeps existing callers unchanged).
pub fn record_sink_g_plan() -> Result<(u64, u32), Refused> {
    record_sink_g_plan_at(zkml_verifier::fasr_next::STMT_DEV_V6ZK)
}

fn sink_g_reset() {
    STAGED_SINK_G_MAP.with(|s| s.borrow_mut().clear());
    VERIFIED_SINK_G_MAP.with(|s| s.borrow_mut().clear());
}

/// Stage the decoded SinkG proof for `(s.layer, site)` (W2 `t39b_specs::verify_sink_g_site` entry).
/// A duplicate stage for the same `(layer, site)` is refused by [`NAME_S4_SINKG_EXTRA`].
pub fn stage_sink_g_site(site: N3LayerSite, s: StagedSinkG) -> Result<(), Refused> {
    let key = (s.layer, site);
    STAGED_SINK_G_MAP.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.contains_key(&key) {
            return no(V4Site::Input, NAME_S4_SINKG_EXTRA);
        }
        g.insert(key, s);
        Ok(())
    })
}

/// Stage the decoded SinkG proof for `(s.layer, N3LayerSite::X3)` (`0xF6` / Step B entry).
pub fn stage_sink_g(s: StagedSinkG) -> Result<(), Refused> {
    stage_sink_g_site(N3LayerSite::X3, s)
}

/// Verify the staged SinkG proof for `(layer, site)` against the Mode T `SinkG` claim of the
/// stashed `(layer, site)` output and keep its 2 closings for [`layer_lin_claims`].
/// Dispatches `0xF6` (v1, `X3` only, 2 lambdas) vs `0xF7` (v2, `X3` or `X2`, 5 lambdas,
/// site-specific `Y_rho` offset + `m_G` group + `v2.st().table` rescaled code table).
pub fn verify_sink_g_live_site<F: crate::fasr_next::fs::FsChain>(
    layer: u32,
    site: N3LayerSite,
    ch: &mut F,
) -> Result<(), Refused> {
    let key = (layer, site);
    let (stmt_byte, log_n, pend_out) = PENDING_MAP.with(|slot| {
        let g = slot.borrow();
        let Some(p) = g.get(&key) else {
            if g.keys().any(|&(_, s)| s == site) {
                return no(V4Site::Input, NAME_S4_SINKG_LAYER);
            }
            return no(V4Site::Statement, NAME_S4_SINKG_MISSING);
        };
        if !mode_t_live(p.layout.stmt) || u32::from(p.out.sink_layer()) != layer {
            return no(V4Site::Input, NAME_S4_SINKG_LAYER);
        }
        Ok((p.layout.stmt, p.layout.log_n, p.out.clone()))
    })?;
    let Some(st) = STAGED_SINK_G_MAP.with(|s| s.borrow_mut().remove(&key)) else {
        if STAGED_SINK_G_MAP.with(|s| s.borrow().keys().any(|&(_, sk)| sk == site)) {
            return no(V4Site::Input, NAME_S4_SINKG_LAYER);
        }
        return no(V4Site::Statement, NAME_S4_SINKG_MISSING);
    };
    if st.layer != layer {
        return no(V4Site::Input, NAME_S4_SINKG_LAYER);
    }
    // P1-4: the homes come from the record plan; any difference of the stager is refused by name.
    let sg_slots = record_sink_g_slots_at(stmt_byte, layer, site)?;
    let (rb_plan, my_plan) = (sg_slots.rb.start, sg_slots.q_my);
    if st.rb_start != rb_plan || st.my_rs_group != my_plan {
        return no(
            V4Site::Input,
            format!(
                "{NAME_S4_SINKG_PLAN}: staged rb_start {} / m_y group {}, plan {rb_plan} / {my_plan}",
                st.rb_start, st.my_rs_group
            ),
        );
    }
    let out = match pend_out {
        PendingOut::V1(v1) => {
            if site != N3LayerSite::X3 {
                return no(V4Site::Statement, N3Name::Byte.name());
            }
            let stmt = crate::fasr_next::rld::SinkGStatement::<E3> {
                layer,
                log_n,
                lambda1: v1.sink.lambda1,
                lambda2: v1.sink.lambda2,
                a_g: v1.sink.a_g,
                kappa_g: v1.sink.kappa,
                rb_start: rb_plan,
                mg_rs_group: N3_MG_LAYER15_RS_GROUP as u32,
                my_rs_group: my_plan,
            };
            let table = crate::fasr_next::rld::sink_g_prod_table()
                .map_err(|e| Refused { site: V4Site::Input, why: e.to_string() })?;
            crate::fasr_next::rld::verify_sink_g_masked_ip(&stmt, table, &st.proof, ch)
                .map_err(|e| Refused { site: V4Site::Input, why: e.to_string() })?
        }
        PendingOut::V2(v2) => {
            if !zkml_verifier::fasr_next::is_v7zk(stmt_byte) {
                return no(V4Site::Statement, N3Name::Byte.name());
            }
            let stmt = crate::fasr_next::rld::SinkGStatementV2::for_site(
                stmt_byte,
                layer,
                log_n,
                site,
                v2.sink.lam,
                v2.sink.a_g,
                v2.sink.kappa_g,
                sg_slots,
            );
            let tbl = &v2.st().table;
            crate::fasr_next::rld::verify_sink_g_masked_ip_v2(&stmt, &tbl.sq, &tbl.big, &st.proof, ch)
                .map_err(|e| Refused { site: V4Site::Input, why: e.to_string() })?
        }
    };
    VERIFIED_SINK_G_MAP.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.contains_key(&key) {
            return no(V4Site::Input, NAME_S4_SINKG_EXTRA);
        }
        g.insert(key, VerifiedSinkG { layer, rb_start: rb_plan, my_rs_group: my_plan, out });
        Ok(())
    })
}

/// Verify the staged SinkG proof for `(layer, N3LayerSite::X3)` (`0xF6` / Step B entry).
pub fn verify_sink_g_live<F: crate::fasr_next::fs::FsChain>(layer: u32, ch: &mut F) -> Result<(), Refused> {
    verify_sink_g_live_site(layer, N3LayerSite::X3, ch)
}

/// Proof-end check: a staged or verified SinkG that no [`layer_lin_claims`] consumed is refused by name.
/// Clears both. Inert when neither exists.
pub fn sink_g_end_check() -> Result<(), Refused> {
    let left = sink_g_pending();
    sink_g_reset();
    if left {
        return no(V4Site::Statement, NAME_S4_SINKG_EXTRA);
    }
    Ok(())
}

fn msc_claim_to_cv(c: &msc::LinClaim<E3>) -> Result<LinClaim, Refused> {
    let mut terms = Vec::with_capacity(c.terms.len());
    for t in &c.terms {
        let point = t.point.iter().map(|x| to_cv_e(*x)).collect::<Result<Vec<_>, _>>()?;
        terms.push(cv::verify::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: to_cv_e(t.coef)? });
    }
    Ok(LinClaim { terms, value: to_cv_e(c.value)? })
}

/// Stash a verified, sealed [`N3ModeTOut`] from layer `L - 1` for `layer_lin_claims` and `bind_oend`.
/// Enforces exact `0xF6`, `LeafInput::Masked`, runtime C1 `n3_main15_col_offset` room checks,
/// and read-once initialization of all 15 RTIE leaf masks (`NAME_N3_LEAF_READONCE`).
pub fn note_layer15_out(
    layout: N3Layer15Layout,
    out: N3ModeTOut,
    leaf: LeafInput,
) -> Result<(), Refused> {
    if !mode_t_live(layout.stmt) {
        return no(V4Site::Statement, N3Name::Byte.name());
    }
    let Some(leaf_masks) = leaf.masks() else {
        return no(V4Site::Input, N3Name::ModeTClearLeaf.name());
    };
    if leaf_masks.len() != NLEAF {
        return no(V4Site::Input, N3Name::ModeTShape.name());
    }
    mode_t::check_mask_once_prod(&out.claims, &out.sink, &leaf)
        .map_err(|e| Refused { site: V4Site::Input, why: e.name().to_string() })?;
    let leaf_masks = leaf_masks.to_vec();
    note_pending(layout, out, &leaf_masks, PendingLeaf::Std(leaf))
}

/// [`note_layer15_out`] in the group form (R-RANGE-U): the leaf claim is the verified RP `G_N3`
/// handoff, whose 2 child masks are read once by `SIGMA_B` ([`mode_t::check_mask_once_group`]).
pub fn note_layer15_out_group(layout: N3Layer15Layout, out: N3ModeTOut, g: GroupLeaf) -> Result<(), Refused> {
    if !mode_t_live(layout.stmt) {
        return no(V4Site::Statement, N3Name::Byte.name());
    }
    mode_t::check_mask_once_group(&out.claims, &out.sink, &g)
        .map_err(|e| Refused { site: V4Site::Input, why: e.name().to_string() })?;
    let masks = g.masks();
    note_pending(layout, out, &masks, PendingLeaf::Group(g))
}

fn note_pending(layout: N3Layer15Layout, out: N3ModeTOut, leaf_masks: &[MaskId], leaf: PendingLeaf) -> Result<(), Refused> {
    // C1: validate all 11 Mode T column offsets from runtime `data_end` (never hardcoded).
    for c in 0..N3_MAIN15_DATA_COLS {
        n3_main15_col_offset(layout.log_n, layout.data_end, layout.ns, c)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
    }

    // Every leaf mask has exactly 1 reader (the Mode T SIGMA_B fold).
    let mut leaf_readers = BTreeMap::new();
    for &m in leaf_masks {
        if leaf_readers.insert(m, 1).is_some() {
            return no(
                V4Site::Input,
                format!("{NAME_N3_LEAF_READONCE}: duplicate leaf mask {m:?}"),
            );
        }
    }

    // Record rho_n3 on the verifier interface so layer-15 bf16 sink_rho() can read it.
    crate::fasr_next::n3_iface::note_verified_rho(
        u32::from(out.layer),
        out.sink.rho.clone(),
        out.nd as usize,
    );

    let key = (u32::from(out.layer), N3LayerSite::X3);
    PENDING_MAP.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.contains_key(&key) {
            return no(V4Site::Statement, N3Name::ModeTNote.name());
        }
        g.insert(
            key,
            PendingN3 {
                layout,
                out: PendingOut::V1(out),
                leaf,
                leaf_readers,
                layer_emitted: false,
                oend_bound: false,
            },
        );
        Ok(())
    })
}

/// Site-aware `0xF7` Mode T v2 note registration (`X3` or `X2` on any layer `0..L`):
/// validates all `107` Oracle-1 column offsets for `site` via `mode_t_v2::n3_main_col_offset_at`,
/// verifies `col_cert` matches exact expected `(offset, width)` pairs for every one of the `85`
/// range trees, runs `check_mask_once_v2`, records `rho` under `(layer, site)`, and stashes in
/// `PENDING_MAP[(layer, site)]`.
pub fn note_layer_out_v2_site(
    site: N3LayerSite,
    layout: N3Layer15Layout,
    out: N3ModeTV2Out,
    col_cert: Vec<(u64, u32)>,
) -> Result<(), Refused> {
    if !zkml_verifier::fasr_next::is_v7zk(layout.stmt) {
        return no(V4Site::Statement, N3Name::Byte.name());
    }
    mode_t_v2::check_mask_once_v2(&out.claims, &out.sink)
        .map_err(|e| Refused { site: V4Site::Input, why: e.name().to_string() })?;
    for c in 0..N3_V2_MAIN15_DATA_COLS {
        mode_t_v2::n3_main_col_offset_at(layout.stmt, site, layout.log_n, layout.data_end, layout.ns, c)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
    }
    if col_cert.len() != NLEAF_V2 {
        return no(V4Site::Input, N3Name::ModeTShape.name());
    }
    for (t, &(got_off, got_w)) in col_cert.iter().enumerate() {
        let want_off = mode_t_v2::n3_main_col_offset_at(
            layout.stmt,
            site,
            layout.log_n,
            layout.data_end,
            layout.ns,
            N3_V2_RANGE_COL_IDX[t] as u64,
        )
        .map_err(|why| Refused { site: V4Site::Statement, why })?;
        if got_off != want_off || got_w != N3_V2_RANGE_WIDTHS[t] {
            return no(V4Site::Input, N3Name::ModeTShape.name());
        }
    }
    let layer = u32::from(out.layer);
    crate::fasr_next::n3_iface::note_verified_rho_site_with_nd(
        layer,
        site,
        out.sink.r_g.clone(),
        out.nd as usize,
    );
    let key = (layer, site);
    PENDING_MAP.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.contains_key(&key) {
            return no(V4Site::Statement, N3Name::ModeTNote.name());
        }
        g.insert(
            key,
            PendingN3 {
                layout,
                out: PendingOut::V2(out),
                leaf: PendingLeaf::ColumnV2(col_cert),
                leaf_readers: BTreeMap::new(),
                layer_emitted: false,
                oend_bound: false,
            },
        );
        Ok(())
    })
}

/// Backward-compatible Step B wrapper for `note_layer_out_v2_site(N3LayerSite::X3, ...)`.
pub fn note_layer15_out_v2(
    layout: N3Layer15Layout,
    out: N3ModeTV2Out,
    col_cert: Vec<(u64, u32)>,
) -> Result<(), Refused> {
    note_layer_out_v2_site(N3LayerSite::X3, layout, out, col_cert)
}

/// Stash a verified, sealed [`N3X0Out`] for `x0(gather)` Mode T v2 at `0xF7` so `bind_oend`
/// emits its `107` SC claims + both `OE-X0RTIE` instances onto Oracle 6.
pub fn note_x0_out(out: N3X0Out) -> Result<(), Refused> {
    if !zkml_verifier::fasr_next::is_v7zk(out.byte) {
        return no(V4Site::Statement, N3Name::Byte.name());
    }
    if out.slot != X0_LOGICAL_SLOT {
        return no(V4Site::Input, N3Name::Slot.name());
    }
    PENDING_X0.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.is_some() {
            return no(V4Site::Statement, N3Name::ModeTNote.name());
        }
        *g = Some(PendingX0 { out, oend_bound: false });
        Ok(())
    })
}

/// Site-aware range discharge for `(layer, site)` from a verified `G_N3` `WitLeafSink::Column` certificate.
pub fn discharge_col_ranges_v2_site(
    layer: u32,
    site: N3LayerSite,
    col_cert: &[(u64, u32)],
) -> Result<(), Refused> {
    let key = (layer, site);
    let ok = PENDING_MAP.with(|slot| {
        let g = slot.borrow();
        let Some(p) = g.get(&key) else {
            return Err(format!(
                "{NAME_N3_DUTY_OPEN}: v2 col ranges for layer {layer} {site:?} without verified Mode T note"
            ));
        };
        match &p.leaf {
            PendingLeaf::ColumnV2(stored) if stored.as_slice() == col_cert && col_cert.len() == NLEAF_V2 => Ok(()),
            _ => Err(N3Name::ModeTShape.name().to_string()),
        }
    });
    if let Err(why) = ok {
        return no(V4Site::Input, why);
    }
    for t in 0..NLEAF_V2 {
        mode_t::mark_site_range_discharged(layer as u16, site as u8, t)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
    }
    Ok(())
}

/// Discharge all `85` Mode T v2 range duties for the active `X3` site (Step B backward-compat wrapper).
pub fn discharge_col_ranges_v2(col_cert: &[(u64, u32)]) -> Result<(), Refused> {
    let layer = PENDING_MAP.with(|slot| {
        slot.borrow()
            .keys()
            .rev()
            .find(|&&(_, s)| s == N3LayerSite::X3)
            .map(|&(l, _)| l)
    });
    let Some(layer) = layer else {
        return no(
            V4Site::Input,
            format!("{NAME_N3_DUTY_OPEN}: v2 col ranges without verified Mode T note"),
        );
    };
    discharge_col_ranges_v2_site(layer, N3LayerSite::X3, col_cert)
}

/// Register an additional reader on a Mode T RTIE leaf mask; ALWAYS refuses a 2nd reader with
/// [`NAME_N3_LEAF_READONCE`] (read-once hygiene, design 3.3).
pub fn record_leaf_mask_reader(mask: MaskId) -> Result<(), Refused> {
    PENDING_MAP.with(|slot| {
        let mut g = slot.borrow_mut();
        let Some(p) = g.values_mut().find(|p| matches!(p.out, PendingOut::V1(_))) else {
            return Ok(());
        };
        let cnt = p.leaf_readers.entry(mask).or_insert(0);
        *cnt += 1;
        if *cnt > 1 {
            return no(
                V4Site::Input,
                format!("{NAME_N3_LEAF_READONCE}: mask {mask:?} has {} readers", *cnt),
            );
        }
        Ok(())
    })
}

/// Discharge one of the 15 RTIE range trees (`tree in 0..15`), verifying verifier-derived
/// `kappa_lambda` (`R2-P3-5`) against the stashed Mode T leaf before marking the range duty
/// closed in `N3DutyLedger`. Passing `None` is strictly refused outside `#[cfg(test)]`.
pub fn discharge_range_tree(tree: usize, expected_kappa: Option<&[E3]>) -> Result<(), Refused> {
    match expected_kappa {
        Some(ek) => {
            PENDING_MAP.with(|slot| {
                let g = slot.borrow();
                let p = g
                    .values()
                    .find(|p| matches!(p.out, PendingOut::V1(_)))
                    .ok_or_else(|| Refused {
                        site: V4Site::Statement,
                        why: format!("{NAME_N3_DUTY_OPEN}: range[{tree}] without verified Mode T note"),
                    })?;
                let PendingLeaf::Std(leaf) = &p.leaf else {
                    return no(V4Site::Input, N3Name::ModeTKappa.name());
                };
                mode_t::verify_leaf_kappa_derived(leaf, ek)
                    .map_err(|e| Refused { site: V4Site::Input, why: e.name().to_string() })
            })?;
        }
        None => {
            #[cfg(not(test))]
            return no(
                V4Site::Input,
                format!(
                    "{}: discharge_range_tree({tree}) requires verifier-derived kappa_lambda",
                    N3Name::ModeTKappa.name()
                ),
            );
        }
    }
    mode_t::mark_range_discharged(tree)
        .map_err(|why| Refused { site: V4Site::Statement, why })
}

/// Discharge the 15 range duties of a group-form note: its trees are the RP `G_N3` trees of widths
/// `rp_widths`, verified by the layer range pair and read by the handoff
/// (`T39bLayerState::take_gn3`). Refused with no note, off the group form, or when the Mode T
/// widths differ from `rp_widths`.
pub fn discharge_group_ranges(rp_widths: &[u32; NLEAF]) -> Result<(), Refused> {
    let ranges = PENDING_MAP.with(|slot| {
        let g = slot.borrow();
        let p = g.values().find(|p| matches!(p.out, PendingOut::V1(_)))?;
        match (&p.out, &p.leaf) {
            (PendingOut::V1(out), PendingLeaf::Group(_)) => Some(Some(out.ranges.clone())),
            _ => Some(None),
        }
    });
    let Some(ranges) = ranges else {
        return no(V4Site::Statement, format!("{NAME_N3_DUTY_OPEN}: group ranges without verified Mode T note"));
    };
    let Some(ranges) = ranges else {
        return no(V4Site::Input, N3Name::ModeTKappa.name());
    };
    let widths: Vec<(usize, u32)> = ranges.iter().map(|r| (r.tree, r.width)).collect();
    let want: Vec<(usize, u32)> = rp_widths.iter().copied().enumerate().collect();
    if widths != want {
        return no(V4Site::Input, N3Name::ModeTShape.name());
    }
    for t in 0..NLEAF {
        mode_t::mark_range_discharged(t).map_err(|why| Refused { site: V4Site::Statement, why })?;
    }
    Ok(())
}

/// Build the `O_end` same-opening `XCLOSE_B[0]` mixed claim (`r` in `rowscale_vec_{2L}` on
/// Oracle 6 + `m_col[0]` at `N3Home::Scal(1394)` on Oracle 6), using LSB-first `c2p_verify`
/// point ordering and full `eq_table` verification (`W3 M-L6`, `F8`).
fn build_xclose_b0_oend_claim(
    v: &V4Verifier,
    stmt: u8,
    owner: &OendOwner,
    out: &PendingOut,
) -> Result<(usize, msc::LinClaim<E3>), Refused> {
    let (_, seq, layers) = v.st.shape;
    xclose_b0_claim_at(seq, layers, v.head_geo()?, stmt, owner, out)
}

/// [`build_xclose_b0_oend_claim`] on the public shape `PE(1, seq, layers)`, head frame `geo` and statement
/// byte: the 1 definition the verifier's `bind_oend` and the prover's replay hand-off both use.
fn xclose_b0_claim_at(
    seq: u32,
    layers: u32,
    geo: HeadGeo,
    stmt: u8,
    owner: &OendOwner,
    out: &PendingOut,
) -> Result<(usize, msc::LinClaim<E3>), Refused> {
    let is_v7 = zkml_verifier::fasr_next::is_v7zk(stmt);
    let btab = if is_v7 {
        cv::v4::boundary_slot_table_at(seq, layers, stmt)
    } else {
        cv::v4::boundary_slot_table(seq, layers)
    }
    .ok_or_else(|| Refused {
        site: V4Site::Input,
        why: format!("{NAME_N3_SLOT}: no boundary slot table"),
    })?;
    let logical_slot = out.logical_slot();
    let rs_name = if is_v7 {
        let suffix = oracle6_suffix(logical_slot, layers as usize);
        format!("rowscale_vec_{suffix}")
    } else {
        format!("rowscale_vec_{}", 2 * layers)
    };
    let rs_slot = btab.iter().find(|s| s.name == rs_name).ok_or_else(|| Refused {
        site: V4Site::Input,
        why: format!("{NAME_N3_SLOT}: missing {rs_name}"),
    })?;

    let (k_xb0, m_col0) = if out.is_v2() { (K_XB0_V2, M_COL0_V2) } else { (K_XB0, M_COL0) };
    let (claim_idx, claim) = out
        .claims()
        .iter()
        .enumerate()
        .find(|(_, c)| c.kind == ClaimKind::N3Link(k_xb0))
        .ok_or_else(|| Refused {
            site: V4Site::Input,
            why: format!("{NAME_N3_DUTY_OPEN}: missing XCLOSE_B[0]"),
        })?;

    let ns = rs_slot.log_size as usize;
    let n_rows = 1usize << ns;
    let mut weights = vec![E3::zero(); n_rows];
    let mut mask_coef: Option<E3> = None;
    for (cell, &coef) in &claim.form.0 {
        match *cell {
            Cell::Rs(i) => {
                let idx = i as usize;
                if idx >= n_rows {
                    return no(V4Site::Input, N3Name::ModeTShape.name());
                }
                weights[idx] += coef;
            }
            Cell::Mask(MaskId::N3(id)) if id == m_col0 => {
                if mask_coef.replace(coef).is_some() {
                    return no(V4Site::Input, N3Name::ModeTMask.name());
                }
            }
            other => {
                return no(
                    V4Site::Input,
                    format!(
                        "{}: unexpected cell {other:?} in XCLOSE_B[0]",
                        mode_t::refusal_for_claim(claim.kind).name()
                    ),
                );
            }
        }
    }
    let m_coef = mask_coef.ok_or_else(|| Refused {
        site: V4Site::Input,
        why: N3Name::ModeTMask.name().to_string(),
    })?;
    let m_cell = if is_v7 {
        if logical_slot >= OEND_V7_N3_U_COUNT as usize || geo.cells < OEND_V7_N3_U_REL_END {
            return no(
                V4Site::Statement,
                format!("{NAME_N3_SLOT}: v7 logical_slot {logical_slot} / geo.cells {} out of OEND_V7_N3_U", geo.cells),
            );
        }
        oend_v7_n3_u_abs(geo.base, logical_slot)
    } else {
        let home = if out.is_v2() {
            mode_t_v2::n3_v2_home_of_mask(m_col0)
        } else {
            mode_t::n3_home_of_mask(m_col0)
        };
        let q_r = match home {
            Some(N3Home::Scal(q)) if q == Q_N3_OEND_READER && q >= owner.q_first && q <= owner.q_last => q,
            _ => return no(V4Site::Statement, format!("{NAME_N3_SLOT}: M_COL0 outside n3 owner band")),
        };
        let scal_cells = oend_scal_cells(stmt);
        geo.scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, q_r, 0)
            .map_err(|why| Refused { site: V4Site::Statement, why })?
    };

    // F8: recover LSB-first point for `c2p_verify::gf::eq_table` and check every single weight.
    let point_lsb = recover_and_verify_lsb_point(ns, &weights, E3::one(), "XCLOSE_B[0]")?;

    let lin = msc::LinClaim {
        terms: vec![
            msc::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: rs_slot.offset,
                log_size: rs_slot.log_size,
                point: point_lsb,
                coef: E3::one(),
            },
            scalar_term_e3(ORACLE_BOUNDARY, m_cell, m_coef)
                .map_err(|why| Refused { site: V4Site::Statement, why })?,
        ],
        value: claim.value,
    };
    Ok((claim_idx, lin))
}

const X0_RTIE_BLIND_C_W: usize = 0;
const X0_RTIE_BLIND_D_W: usize = 1;
const X0_RTIE_BLIND_C_T: usize = 2;
const X0_RTIE_BLIND_D_T: usize = 3;

fn x0_rtie_big_cell(
    geo: HeadGeo,
    inst: usize,
    n_w: usize,
    side_t: bool,
    level_idx: usize,
) -> Result<u64, Refused> {
    let (big_rel, _, _, _) = oex0_rtie_inst_rel_bases(inst)
        .ok_or_else(|| Refused { site: V4Site::Statement, why: format!("{NAME_N3_SLOT}: bad x0 rtie inst {inst}") })?;
    let cap = if inst == 0 { OEX0_RTIE_BIG_INST0 } else { OEX0_RTIE_BIG_INST1 };
    let idx = if side_t { (2 + n_w) + level_idx } else { level_idx } as u64;
    if idx >= cap {
        return no(V4Site::Statement, format!("{NAME_N3_SLOT}: x0 rtie inst {inst} big idx {idx} >= {cap}"));
    }
    Ok(geo.base + big_rel + 32 * idx)
}

fn x0_rtie_small_cell(
    geo: HeadGeo,
    inst: usize,
    n_w: usize,
    side_t: bool,
    deep_idx: usize,
    round_i: usize,
) -> Result<u64, Refused> {
    if deep_idx == 0 || round_i >= deep_idx {
        return no(V4Site::Statement, format!("{NAME_N3_SLOT}: bad x0 rtie small ({deep_idx},{round_i})"));
    }
    let (_, small_rel, _, _) = oex0_rtie_inst_rel_bases(inst)
        .ok_or_else(|| Refused { site: V4Site::Statement, why: format!("{NAME_N3_SLOT}: bad x0 rtie inst {inst}") })?;
    let cap = if inst == 0 { OEX0_RTIE_SMALL_INST0 } else { OEX0_RTIE_SMALL_INST1 };
    let base_t = n_w * n_w.saturating_sub(1) / 2;
    let idx = ((if side_t { base_t } else { 0 }) + deep_idx * (deep_idx - 1) / 2 + round_i) as u64;
    if idx >= cap {
        return no(V4Site::Statement, format!("{NAME_N3_SLOT}: x0 rtie inst {inst} small idx {idx} >= {cap}"));
    }
    Ok(geo.base + small_rel + 16 * idx)
}

fn x0_rtie_home_cell(geo: HeadGeo, inst: usize, rel: usize) -> Result<u64, Refused> {
    let (_, _, homes_rel, _) = oex0_rtie_inst_rel_bases(inst)
        .ok_or_else(|| Refused { site: V4Site::Statement, why: format!("{NAME_N3_SLOT}: bad x0 rtie inst {inst}") })?;
    let cap = if inst == 0 { OEX0_RTIE_HOMES_INST0 } else { OEX0_RTIE_HOMES_INST1 } as usize;
    if rel >= cap {
        return no(V4Site::Statement, format!("{NAME_N3_SLOT}: x0 rtie inst {inst} home rel {rel} >= {cap}"));
    }
    Ok(geo.base + homes_rel + 4 * rel as u64)
}

fn x0_rtie_blind_cell(geo: HeadGeo, inst: usize, blind_idx: usize) -> Result<u64, Refused> {
    let (_, _, _, blinds_rel) = oex0_rtie_inst_rel_bases(inst)
        .ok_or_else(|| Refused { site: V4Site::Statement, why: format!("{NAME_N3_SLOT}: bad x0 rtie inst {inst}") })?;
    if blind_idx >= 4 {
        return no(V4Site::Statement, format!("{NAME_N3_SLOT}: x0 rtie blind_idx {blind_idx} >= 4"));
    }
    Ok(geo.base + blinds_rel + 4 * blind_idx as u64)
}

/// Build all `O_end` linear claims for a verified `x0(gather)` Mode T v2 output at `0xF7`:
/// - `107` SC claims in `OE-X0SC` + `OEND_V7_N3_U[1]` + `"x0"`/`rowscale_vec_0`/`x0_col_0..101`;
/// - all `OE-X0RTIE` claims for Inst 0 (`n_t = 17`, shifted `L_tieQ` on 6 sub-17b cols) and Inst 1 (`n_t = 20`);
/// - canonical wire bytes of `XCLOSE_X0` (for Catch #6 `classa_p7_c1b::check_gather_x0`), and `(n_sc_big, n_sc_small)`.
pub fn build_x0_oend_claims(
    geo: HeadGeo,
    stmt: u8,
    shape: (u32, u32, u32),
    out: &N3X0Out,
) -> Result<(Vec<msc::LinClaim<E3>>, Vec<msc::LinClaim<E3>>, Vec<u8>, usize, usize), Refused> {
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return no(V4Site::Statement, N3Name::Byte.name());
    }
    let (batch, seq, layers) = shape;
    if batch != 1 || geo.cells < OEND_V7_N3_U_REL_END {
        return no(
            V4Site::Statement,
            format!("{NAME_N3_SLOT}: bad x0 shape {shape:?} or geo.cells {} < {OEND_V7_N3_U_REL_END}", geo.cells),
        );
    }
    let btab = cv::v4::boundary_slot_table_at(seq, layers, stmt).ok_or_else(|| Refused {
        site: V4Site::Input,
        why: format!("{NAME_N3_SLOT}: no v7 boundary slot table for PE(1,{seq},{layers})"),
    })?;
    let find_slot = |name: &str| -> Result<&cv::v4::BoundarySlot, Refused> {
        btab.iter().find(|s| s.name == name).ok_or_else(|| Refused {
            site: V4Site::Input,
            why: format!("{NAME_N3_SLOT}: missing boundary slot {name}"),
        })
    };

    let (ns, nd) = (out.ns, out.nd);
    if out.rho_t.len() != nd + ns
        || out.tie_degs.len() != nd + ns
        || out.rho_b.len() != ns
        || out.bind_degs.len() != ns
        || out.ub_finals.len() != NCOLS_X0
    {
        return no(V4Site::Input, N3Name::ModeTShape.name());
    }
    let x0_slot = find_slot("x0")?;
    let rs0_name = format!("rowscale_vec_{}", oracle6_suffix(X0_LOGICAL_SLOT as usize, layers as usize));
    let rs0_slot = find_slot(&rs0_name)?;
    if x0_slot.log_size as usize != ns + nd || rs0_slot.log_size as usize != ns {
        return no(V4Site::Input, N3Name::ModeTShape.name());
    }
    let mut x0_col_slots = Vec::with_capacity(N_X0_COLS);
    for c in 0..N_X0_COLS {
        let s = find_slot(&c2p_oend::x0_col_name(c))?;
        if s.log_size as usize != ns {
            return no(V4Site::Input, N3Name::ModeTShape.name());
        }
        x0_col_slots.push(s);
    }
    let mult17_slot = find_slot(c2p_oend::X0_RANGE_MULT_17_NAME)?;
    let mult20_slot = find_slot(c2p_oend::X0_RANGE_MULT_20_NAME)?;
    if mult17_slot.log_size as usize != X0_RANGE17_NT || mult20_slot.log_size as usize != X0_RANGE20_NT {
        return no(V4Site::Input, N3Name::ModeTShape.name());
    }

    // ---- Part A: 107 SC claims in OE-X0SC + OEND_V7_N3_U[1]
    let mut sc_claims = Vec::with_capacity(N_MODE_T_X0_CLAIMS);
    let mut big_idx = 0u64;
    let mut small_idx = 0u64;
    let mut alloc_sc_round = |g: E3, deg: usize| -> Result<Vec<msc::LinTerm<E3>>, Refused> {
        let at = if deg >= 4 {
            if big_idx >= OEX0_SC_BIG_COUNT {
                return no(V4Site::Statement, format!("{NAME_N3_SLOT}: OE-X0SC big overflow"));
            }
            let off = geo.base + OEX0_SC_REL_FIRST + 32 * big_idx;
            big_idx += 1;
            off
        } else {
            if small_idx >= OEX0_SC_SMALL_COUNT {
                return no(V4Site::Statement, format!("{NAME_N3_SLOT}: OE-X0SC small overflow"));
            }
            let off = geo.base + OEX0_SC_REL_SMALL_FIRST + 16 * small_idx;
            small_idx += 1;
            off
        };
        let (terms, _) = round_block_e3(ORACLE_BOUNDARY, g, deg, at)?;
        Ok(terms)
    };
    let sc_scal = |idx: u64, coef: E3| -> Result<msc::LinTerm<E3>, Refused> {
        if idx >= OEX0_SC_SCAL_COUNT {
            return no(V4Site::Statement, format!("{NAME_N3_SLOT}: OE-X0SC scal idx {idx} >= {OEX0_SC_SCAL_COUNT}"));
        }
        scalar_term_e3(ORACLE_BOUNDARY, geo.base + OEX0_SC_REL_SCAL_FIRST + 4 * idx, coef)
            .map_err(|why| Refused { site: V4Site::Statement, why })
    };

    // 0. SIGMA_T_X0
    {
        let mut terms = Vec::new();
        for r in 0..(nd + ns) {
            terms.extend(alloc_sc_round(out.rho_t[r], out.tie_degs[r])?);
        }
        sc_claims.push(msc::LinClaim { terms, value: out.sigma_t_val });
    }

    // 1. XCLOSE_X0 (exact single opening of Oracle 6 "x0" scaled by 2^FRAC_EMB_BF16 = 2^21 to
    // recover signed integer m = 2^21 * x0_oracle at rho_n3_to_cast_lsb + M_X0_X at scal 0)
    let xclose_x0_bytes = {
        let rho_x0_lsb = crate::fasr_next::n3_iface::rho_n3_to_cast_lsb(&out.rho_t, nd)
            .map_err(|why| Refused { site: V4Site::Input, why })?;
        let claim = msc::LinClaim {
            terms: vec![
                msc::LinTerm {
                    oracle: ORACLE_BOUNDARY,
                    offset: x0_slot.offset,
                    log_size: x0_slot.log_size,
                    point: rho_x0_lsb,
                    coef: e_u(1u64 << zkml_verifier::frac_table_v6::FRAC_EMB_BF16),
                },
                sc_scal(0, out.kappa_x0)?,
            ],
            value: out.a_x0,
        };
        let cv_bytes = msc_claim_to_cv(&claim.canonical())?.bytes();
        sc_claims.push(claim);
        cv_bytes
    };

    // 2. XCLOSE_Z_X0 (x0_col_6..=9 at rev(rho_t[nd..]) with [1, B, B^2, B^3] + M_X0_Z at scal 1)
    {
        let rho_z_lsb: Vec<E3> = out.rho_t[nd..].iter().rev().copied().collect();
        let b_e = e_u(RADIX_B);
        let b2 = b_e * b_e;
        let b3 = b2 * b_e;
        let coefs = [E3::one(), b_e, b2, b3];
        let mut terms = Vec::with_capacity(5);
        for (k, &coef) in coefs.iter().enumerate() {
            let s = x0_col_slots[6 + k];
            terms.push(msc::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: s.offset,
                log_size: s.log_size,
                point: rho_z_lsb.clone(),
                coef,
            });
        }
        terms.push(sc_scal(1, out.kappa_z)?);
        sc_claims.push(msc::LinClaim { terms, value: out.a_z });
    }

    // 3. SIGMA_B_X0
    {
        let mut terms = Vec::new();
        for r in 0..ns {
            terms.extend(alloc_sc_round(out.rho_b[r], out.bind_degs[r])?);
        }
        sc_claims.push(msc::LinClaim { terms, value: out.sigma_b_val });
    }

    // 4. XCLOSE_B_X0[0] (rowscale_vec_0 + OEND_V7_N3_U[1])
    let rho_b_lsb: Vec<E3> = out.rho_b.iter().rev().copied().collect();
    {
        let m_u1 = oend_v7_n3_u_abs(geo.base, X0_LOGICAL_SLOT as usize);
        let kap0 = kappa(out.rho_b[UB_X0_COLORS[0]]);
        sc_claims.push(msc::LinClaim {
            terms: vec![
                msc::LinTerm {
                    oracle: ORACLE_BOUNDARY,
                    offset: rs0_slot.offset,
                    log_size: rs0_slot.log_size,
                    point: rho_b_lsb.clone(),
                    coef: E3::one(),
                },
                scalar_term_e3(ORACLE_BOUNDARY, m_u1, kap0)
                    .map_err(|why| Refused { site: V4Site::Statement, why })?,
            ],
            value: out.ub_finals[0],
        });
    }

    // 5..107. XCLOSE_B_X0[1..=102] (x0_col_c + OE-X0SC scal[2 + c])
    for c in 0..N_X0_COLS {
        let j = c + 1;
        let s = x0_col_slots[c];
        let kap = kappa(out.rho_b[UB_X0_COLORS[j]]);
        sc_claims.push(msc::LinClaim {
            terms: vec![
                msc::LinTerm {
                    oracle: ORACLE_BOUNDARY,
                    offset: s.offset,
                    log_size: s.log_size,
                    point: rho_b_lsb.clone(),
                    coef: E3::one(),
                },
                sc_scal(2 + c as u64, kap)?,
            ],
            value: out.ub_finals[j],
        });
    }
    debug_assert_eq!(sc_claims.len(), N_MODE_T_X0_CLAIMS);

    // ---- Part B: OE-X0RTIE Inst 0 (n_t = 17, shifted L_tieQ) and Inst 1 (n_t = 20)
    let mut rtie_claims = Vec::new();
    let specs: [(usize, &RtieVerified<E3>, usize, usize, &cv::v4::BoundarySlot); 2] = [
        (0, &out.rtie_17, ns + X0_RANGE17_LOG_SLOTS, X0_RANGE17_NT, mult17_slot),
        (1, &out.rtie_20, ns + X0_RANGE20_LOG_SLOTS, X0_RANGE20_NT, mult20_slot),
    ];
    for (inst_idx, rv, want_nw, want_nt, mult_slot) in specs {
        if rv.plan.v6 || rv.plan.n_w != want_nw || rv.plan.n_t != want_nt {
            return no(
                V4Site::Input,
                format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} plan ({},{}) != ({want_nw},{want_nt})", rv.plan.n_w, rv.plan.n_t),
            );
        }
        if rv.cb_w.len() != 2 + want_nw || rv.cb_t.len() != 2 + want_nt {
            return no(V4Site::Input, format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} cb len mismatch"));
        }
        if rv.l_tie_q.zeta_leaf.len() != want_nw || rv.l_t.zeta_leaf.len() != want_nt {
            return no(V4Site::Input, format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} zeta len mismatch"));
        }
        let total_homes = rv.plan.total();
        let home_term = |q: u64, coef: E3| -> Result<msc::LinTerm<E3>, Refused> {
            let rel = q
                .checked_sub(rv.plan.q_w0)
                .ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} home q {q} < q_w0"),
                })? as usize;
            if rel >= total_homes {
                return no(V4Site::Input, format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} home rel {rel} >= {total_homes}"));
            }
            let cell = x0_rtie_home_cell(geo, inst_idx, rel)?;
            scalar_term_e3(ORACLE_BOUNDARY, cell, coef)
                .map_err(|why| Refused { site: V4Site::Statement, why })
        };
        let blind_term = |blind_idx: usize, coef: E3| -> Result<msc::LinTerm<E3>, Refused> {
            let cell = x0_rtie_blind_cell(geo, inst_idx, blind_idx)?;
            scalar_term_e3(ORACLE_BOUNDARY, cell, coef)
                .map_err(|why| Refused { site: V4Site::Statement, why })
        };

        // 1. L_tieQ: virtual stacked witness over x0_col_* slots (with exact shift fold on Inst 0).
        {
            let z_row = rv.l_tie_q.zeta_leaf[..ns].to_vec();
            let z_col = &rv.l_tie_q.zeta_leaf[ns..];
            let col_w = eq_table_lsb_e3(z_col);
            let mut terms = Vec::new();
            let mut rhs = rv.l_tie_q.rhs;
            if inst_idx == 0 {
                for (slot, &c) in X0_RANGE17_EXACT_COLS.iter().enumerate() {
                    let s = x0_col_slots[c];
                    terms.push(msc::LinTerm {
                        oracle: ORACLE_BOUNDARY,
                        offset: s.offset,
                        log_size: s.log_size,
                        point: z_row.clone(),
                        coef: rv.l_tie_q.col_coef * col_w[slot],
                    });
                }
                for (k, &(c, width)) in X0_RANGE17_SUB_SPECS.iter().enumerate() {
                    let slot_raw = X0_RANGE17_EXACT_COUNT + k;
                    let slot_shift = X0_RANGE17_EXACT_COUNT + X0_RANGE17_SUB_COUNT + k;
                    let delta_w = e_u((1u64 << 17) - (1u64 << width));
                    let s = x0_col_slots[c];
                    terms.push(msc::LinTerm {
                        oracle: ORACLE_BOUNDARY,
                        offset: s.offset,
                        log_size: s.log_size,
                        point: z_row.clone(),
                        coef: rv.l_tie_q.col_coef * (col_w[slot_raw] + col_w[slot_shift]),
                    });
                    rhs -= rv.l_tie_q.col_coef * col_w[slot_shift] * delta_w;
                }
            } else {
                for (slot, &c) in X0_RANGE20_COLS.iter().enumerate() {
                    let s = x0_col_slots[c];
                    terms.push(msc::LinTerm {
                        oracle: ORACLE_BOUNDARY,
                        offset: s.offset,
                        log_size: s.log_size,
                        point: z_row.clone(),
                        coef: rv.l_tie_q.col_coef * col_w[slot],
                    });
                }
            }
            for ht in &rv.l_tie_q.terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            rtie_claims.push(msc::LinClaim { terms, value: rhs });
        }

        // 2. L_tieP
        {
            let terms = rv
                .l_tie_p
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            rtie_claims.push(msc::LinClaim { terms, value: rv.l_tie_p.rhs });
        }

        // 3. L_T on x0_range_mult_{17,20}
        {
            let mut terms = vec![msc::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: mult_slot.offset,
                log_size: mult_slot.log_size,
                point: rv.l_t.zeta_leaf.clone(),
                coef: rv.l_t.col_coef,
            }];
            for ht in &rv.l_t.terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            rtie_claims.push(msc::LinClaim { terms, value: rv.l_t.rhs });
        }

        // 4. L_TQ
        {
            let terms = rv
                .l_tq
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            rtie_claims.push(msc::LinClaim { terms, value: rv.l_tq.rhs });
        }

        // 5. L_CB for W (2 + want_nw) and T (2 + want_nt)
        let mut push_cb = |side_t: bool, cb_list: &[RtieLevelClosing<E3>]| -> Result<(), Refused> {
            for (lv_idx, lv) in cb_list.iter().enumerate() {
                let mut terms = Vec::new();
                for ht in &lv.off_terms {
                    terms.push(home_term(ht.q, ht.coef)?);
                }
                if lv_idx == 0 {
                    if lv.point.len() != 1 || !lv.off_terms.is_empty() {
                        return no(V4Site::Input, format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} ragged A shape"));
                    }
                    let at = x0_rtie_big_cell(geo, inst_idx, want_nw, side_t, 0)?;
                    terms.extend(split_big_block_oend_e3(lv.point[0], at)?);
                } else if lv_idx == 1 {
                    if lv.point.len() != 1 {
                        return no(V4Site::Input, format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} ragged B shape"));
                    }
                    let at = x0_rtie_big_cell(geo, inst_idx, want_nw, side_t, 1)?;
                    let (bt, _) = round_block_e3(ORACLE_BOUNDARY, lv.point[0], 4, at)?;
                    terms.extend(bt);
                } else {
                    let deep_idx = lv_idx - 2;
                    let j = deep_idx + 1;
                    if lv.point.len() != j {
                        return no(V4Site::Input, format!("{NAME_N3_SLOT}: x0 rtie inst {inst_idx} deep {deep_idx} point len"));
                    }
                    for i in 0..deep_idx {
                        let at = x0_rtie_small_cell(geo, inst_idx, want_nw, side_t, deep_idx, i)?;
                        let (bt, _) = round_block_e3(ORACLE_BOUNDARY, lv.point[i], 3, at)?;
                        terms.extend(bt);
                    }
                    let at_last = x0_rtie_big_cell(geo, inst_idx, want_nw, side_t, 2 + deep_idx)?;
                    let (bt, _) = round_block_e3(ORACLE_BOUNDARY, lv.point[j - 1], 4, at_last)?;
                    terms.extend(bt);
                }
                rtie_claims.push(msc::LinClaim { terms, value: lv.sigma });
            }
            Ok(())
        };
        push_cb(false, &rv.cb_w)?;
        push_cb(true, &rv.cb_t)?;

        // 6. 4 blind ties: d_W, c_W, d_T, c_T
        for (blind_idx, bt) in [
            (X0_RTIE_BLIND_D_W, &rv.blind_w_d),
            (X0_RTIE_BLIND_C_W, &rv.blind_w_c),
            (X0_RTIE_BLIND_D_T, &rv.blind_t_d),
            (X0_RTIE_BLIND_C_T, &rv.blind_t_c),
        ] {
            let terms = vec![blind_term(blind_idx, bt.blind_coef)?, home_term(bt.home.q, bt.home.coef)?];
            rtie_claims.push(msc::LinClaim { terms, value: bt.rhs });
        }

        // 7. L_R7: c_W - c_T = 0
        rtie_claims.push(msc::LinClaim {
            terms: vec![blind_term(X0_RTIE_BLIND_C_W, E3::one())?, blind_term(X0_RTIE_BLIND_C_T, -E3::one())?],
            value: E3::zero(),
        });
    }

    Ok((sc_claims, rtie_claims, xclose_x0_bytes, big_idx as usize, small_idx as usize))
}

/// `O_end` binder hook for the `"n3"` owner band (`q = 1393..=1404`) under Option A (`W0B-1`):
/// `O_end` binder hook for the `"n3"` owner band (`q = 1393..=1404`):
/// - At `0xF6`: binds the single `XCLOSE_B[0]` claim (`rowscale_vec_{2L}` + `Scal(1394)`) onto
///   Oracle 6 via `MixedKind::HeadP4` and returns `Ok(1)`.
/// - At `0xF7`: binds ALL pending `(layer, site)` `XCLOSE_B[0]` claims (`rowscale_vec_{suffix}`
///   + `OEND_V7_N3_U[logical_slot]`) plus (when `PENDING_X0` is present) all `107` `x0` SC claims
///   (`OE-X0SC` + `OEND_V7_N3_U[1]`) and both `OE-X0RTIE` raw-limb RTIE instances via
///   `MixedKind::N3V7`, recording canonical `XCLOSE_X0` bytes for `classa_p7_c1b::check_gather_x0`.
pub fn bind_oend(v: &mut V4Verifier, owner: &OendOwner) -> Result<usize, Refused> {
    if owner.name != "n3" {
        return Ok(0);
    }
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    let is_v7 = zkml_verifier::fasr_next::is_v7zk(stmt);
    if !mode_t_live(stmt) {
        let has_pend = PENDING_MAP.with(|m| !m.borrow().is_empty())
            || PENDING_X0.with(|p| p.borrow().is_some());
        if has_pend {
            return no(V4Site::Input, N3Name::Byte.name());
        }
        return Ok(0);
    }
    if !v.st.hiding.weights() {
        return Ok(0);
    }
    if owner.q_first != Q_N3_BAND0_FIRST || owner.q_last != Q_N3_BAND0_LAST {
        return no(
            V4Site::Statement,
            format!(
                "{NAME_N3_SLOT}: n3 band [{}, {}] != [{Q_N3_BAND0_FIRST}, {Q_N3_BAND0_LAST}]",
                owner.q_first, owner.q_last
            ),
        );
    }

    let entries: Vec<((u32, N3LayerSite), N3Layer15Layout, PendingOut)> = PENDING_MAP.with(|slot| {
        let g = slot.borrow();
        let mut out_v = Vec::with_capacity(g.len());
        for (&key, p) in g.iter() {
            if p.oend_bound {
                return no(V4Site::Statement, format!("{NAME_N3_DUTY_OPEN}: bind_oend called twice"));
            }
            out_v.push((key, p.layout.clone(), p.out.clone()));
        }
        Ok(out_v)
    })?;
    let pending_x0: Option<N3X0Out> = PENDING_X0.with(|slot| {
        let g = slot.borrow();
        match g.as_ref() {
            None => Ok(None),
            Some(p) if p.oend_bound => {
                no(V4Site::Statement, format!("{NAME_N3_DUTY_OPEN}: x0 bind_oend called twice"))
            }
            Some(p) => Ok(Some(p.out.clone())),
        }
    })?;
    if entries.is_empty() && pending_x0.is_none() {
        return Ok(0);
    }
    if !is_v7 && (entries.len() > 1 || pending_x0.is_some()) {
        return no(V4Site::Input, N3Name::Byte.name());
    }

    // Validate all layer site entries and build XCLOSE_B[0] claims before mutating verifier state.
    let mut prepared_sites: Vec<((u32, N3LayerSite), usize, msc::LinClaim<E3>)> =
        Vec::with_capacity(entries.len());
    for ((layer, site), layout, out) in &entries {
        if out.is_v2() {
            for c in 0..N3_V2_MAIN15_DATA_COLS {
                mode_t_v2::n3_main_col_offset_at(stmt, *site, layout.log_n, layout.data_end, layout.ns, c)
                    .map_err(|why| Refused { site: V4Site::Statement, why })?;
            }
        } else {
            for c in 0..N3_MAIN15_DATA_COLS {
                n3_main15_col_offset_at(stmt, layout.log_n, layout.data_end, layout.ns, c)
                    .map_err(|why| Refused { site: V4Site::Statement, why })?;
            }
        }
        let (xb0_idx, xb0_claim) = build_xclose_b0_oend_claim(v, stmt, owner, out)?;

        // Fail-closed cross-oracle invariant: NO Mode T claim may pair Oracle-1 `Cell::N3` data
        // with an Oracle-6 mask (`Scal(_)`, `N3a`, or `OendScalAbs(_)`).
        for c in out.claims() {
            let has_main15_col = c.form.0.keys().any(|k| matches!(k, Cell::N3(_, _)));
            let has_oend_mask = c.form.0.keys().any(|k| match *k {
                Cell::Mask(MaskId::N3(id)) => {
                    let home = if out.is_v2() {
                        mode_t_v2::n3_v2_home_of_mask_site(*site, id)
                    } else {
                        mode_t::n3_home_of_mask(id)
                    };
                    matches!(home, Some(N3Home::Scal(_)) | Some(N3Home::N3a) | Some(N3Home::OendScalAbs(_)))
                }
                _ => false,
            });
            if has_main15_col && has_oend_mask {
                return no(
                    V4Site::Statement,
                    format!(
                        "{NAME_N3_CROSS_ORACLE}: claim {:?} ({}) pairs Oracle-1 main({layer}) cells with Oracle-6 O_end mask",
                        c.kind,
                        mode_t::refusal_for_claim(c.kind).name()
                    ),
                );
            }
        }
        prepared_sites.push(((*layer, *site), xb0_idx, xb0_claim));
    }

    // Prepare x0(gather) SC + RTIE claims if present at 0xF7.
    let prepared_x0 = if let Some(x0_out) = &pending_x0 {
        let geo = v.head_geo()?;
        let (sc_claims, rtie_claims, xclose_x0_bytes, n_sc_big, n_sc_small) =
            build_x0_oend_claims(geo, stmt, v.st.shape, x0_out)?;
        Some((
            sc_claims,
            rtie_claims,
            xclose_x0_bytes,
            BoundX0Meta {
                ns: x0_out.ns,
                nd: x0_out.nd,
                n_sc_big,
                n_sc_small,
                plans: [x0_out.rtie_17.plan, x0_out.rtie_20.plan],
            },
        ))
    } else {
        None
    };

    let mixed_kind = if is_v7 { MixedKind::N3V7 } else { MixedKind::HeadP4 };
    let mut added = 0usize;
    for ((layer, site), xb0_idx, xb0_claim) in prepared_sites {
        PENDING_MAP.with(|slot| {
            if let Some(p) = slot.borrow_mut().get_mut(&(layer, site)) {
                p.oend_bound = true;
            }
        });
        v.mixed_claim(&xb0_claim, mixed_kind)?;
        mode_t::mark_site_claim_discharged(layer as u16, site as u8, xb0_idx)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
        added += 1;
    }

    if let Some((sc_claims, rtie_claims, xclose_x0_bytes, meta)) = prepared_x0 {
        RECORDED_XCLOSE_X0.with(|r| *r.borrow_mut() = Some(xclose_x0_bytes));
        BOUND_X0_META.with(|b| *b.borrow_mut() = Some(meta));
        PENDING_X0.with(|slot| {
            if let Some(p) = slot.borrow_mut().as_mut() {
                p.oend_bound = true;
            }
        });
        for (i, c) in sc_claims.iter().enumerate() {
            v.mixed_claim(c, MixedKind::N3V7)?;
            mode_t::mark_x0_claim_discharged(i)
                .map_err(|why| Refused { site: V4Site::Statement, why })?;
            added += 1;
        }
        for c in &rtie_claims {
            v.mixed_claim(c, MixedKind::N3V7)?;
            added += 1;
        }
        mode_t::mark_x0_rtie_discharged(0)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
        mode_t::mark_x0_rtie_discharged(1)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
    }

    Ok(added)
}

/// Replay hand-off (prover): take ALL `O_end` `XCLOSE_B[0]` claims of `layer` (`[X3]` at `0xF6`
/// layer `L - 1`; `[X3, X2]` on every layer `0..L` at `0xF7`), marking them `O_end`-bound.
pub fn replay_take_xclose_b0_all(
    layer: u32,
    seq: u32,
    layers: u32,
    hides_weights: bool,
) -> Result<Vec<LinClaim>, Refused> {
    let entries: Vec<(N3LayerSite, u8, PendingOut)> = PENDING_MAP.with(|slot| {
        let g = slot.borrow();
        let mut out = Vec::new();
        for site in N3LayerSite::ALL {
            if let Some(p) = g.get(&(layer, site)) {
                if !mode_t_live(p.layout.stmt) || !hides_weights {
                    continue;
                }
                if p.oend_bound {
                    return no(
                        V4Site::Statement,
                        format!("{NAME_N3_DUTY_OPEN}: XCLOSE_B[0] taken twice (layer {layer} {site:?})"),
                    );
                }
                out.push((site, p.layout.stmt, p.out.clone()));
            }
        }
        Ok(out)
    })?;
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    let stmt0 = entries[0].1;
    let msc_slot = if zkml_verifier::fasr_next::is_v7zk(stmt0) {
        cv::v4::boundary_slot_table_at(seq, layers, stmt0)
    } else {
        cv::v4::boundary_slot_table(seq, layers)
    }
    .and_then(|t| t.into_iter().find(|s| s.name == "msc"))
    .ok_or_else(|| Refused {
        site: V4Site::Input,
        why: format!("{NAME_N3_SLOT}: no MSC layout PE(1, {seq}, {layers})"),
    })?;
    let round0: u64 = crate::skel::msc_prove::schedule_ks(layers).iter().map(|&k| k as u64).sum();
    let geo = HeadGeo { base: msc_slot.offset, cells: 1u64 << msc_slot.log_size, round0 };
    let owner = OendOwner { name: "n3", q_first: Q_N3_BAND0_FIRST, q_last: Q_N3_BAND0_LAST };
    let mut lins = Vec::with_capacity(entries.len());
    for (site, stmt, out) in entries {
        let (_, claim) = xclose_b0_claim_at(seq, layers, geo, stmt, &owner, &out)?;
        lins.push(msc_claim_to_cv(&claim.canonical())?);
        PENDING_MAP.with(|slot| {
            if let Some(p) = slot.borrow_mut().get_mut(&(layer, site)) {
                p.oend_bound = true;
            }
        });
    }
    Ok(lins)
}

/// Exact `0xF6` / single-site replay hand-off (prover): the `O_end` `XCLOSE_B[0]` claim of
/// `(layer, N3LayerSite::X3)` on this thread, marking it `O_end`-bound.
pub fn replay_take_xclose_b0(layer: u32, seq: u32, layers: u32, hides_weights: bool) -> Result<Option<LinClaim>, Refused> {
    let out = PENDING_MAP.with(|slot| {
        let g = slot.borrow();
        let Some(p) = g.get(&(layer, N3LayerSite::X3)) else {
            return Ok(None);
        };
        if !mode_t_live(p.layout.stmt) || u32::from(p.out.layer()) != layer || !hides_weights {
            return Ok(None);
        }
        if p.oend_bound {
            return no(V4Site::Statement, format!("{NAME_N3_DUTY_OPEN}: XCLOSE_B[0] taken twice"));
        }
        Ok(Some((p.layout.stmt, p.out.clone())))
    })?;
    let Some((stmt, out)) = out else {
        return Ok(None);
    };
    let msc_slot = if zkml_verifier::fasr_next::is_v7zk(stmt) {
        cv::v4::boundary_slot_table_at(seq, layers, stmt)
    } else {
        cv::v4::boundary_slot_table(seq, layers)
    }
    .and_then(|t| t.into_iter().find(|s| s.name == "msc"))
    .ok_or_else(|| Refused {
        site: V4Site::Input,
        why: format!("{NAME_N3_SLOT}: no MSC layout PE(1, {seq}, {layers})"),
    })?;
    let round0: u64 = crate::skel::msc_prove::schedule_ks(layers).iter().map(|&k| k as u64).sum();
    let geo = HeadGeo { base: msc_slot.offset, cells: 1u64 << msc_slot.log_size, round0 };
    let owner = OendOwner { name: "n3", q_first: Q_N3_BAND0_FIRST, q_last: Q_N3_BAND0_LAST };
    let (_, claim) = xclose_b0_claim_at(seq, layers, geo, stmt, &owner, &out)?;
    let lin = msc_claim_to_cv(&claim.canonical())?;
    PENDING_MAP.with(|slot| {
        if let Some(p) = slot.borrow_mut().get_mut(&(layer, N3LayerSite::X3)) {
            p.oend_bound = true;
        }
    });
    Ok(Some(lin))
}

/// A live Mode T note whose `O_end` `XCLOSE_B[0]` claim was not taken on this thread.
pub fn xclose_b0_open() -> bool {
    PENDING_MAP.with(|m| {
        m.borrow()
            .values()
            .any(|p| mode_t_live(p.layout.stmt) && !p.oend_bound)
    }) || PENDING_X0.with(|p| p.borrow().as_ref().is_some_and(|x| !x.oend_bound))
}

/// Bind ONLY the same-opening `O_end` `XCLOSE_B[0]` claim onto `v` (test helper).
#[cfg(any(test, feature = "test-support"))]
pub fn bind_oend_xclose_b0_only(v: &mut V4Verifier, owner: &OendOwner) -> Result<usize, Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    if !mode_t_live(stmt) || owner.name != "n3" {
        return Ok(0);
    }
    let first = PENDING_MAP.with(|slot| {
        slot.borrow()
            .iter()
            .next()
            .map(|(&(l, s), p)| (l, s, p.out.clone()))
    });
    let Some((layer, site, out)) = first else {
        return Ok(0);
    };
    let (xb0_idx, xb0_claim) = build_xclose_b0_oend_claim(v, stmt, owner, &out)?;
    let kind = if zkml_verifier::fasr_next::is_v7zk(stmt) { MixedKind::N3V7 } else { MixedKind::HeadP4 };
    v.mixed_claim(&xb0_claim, kind)?;
    mode_t::mark_site_claim_discharged(layer as u16, site as u8, xb0_idx)
        .map_err(|why| Refused { site: V4Site::Statement, why })?;
    Ok(1)
}

fn count_oend_scalar_readers(
    lin: &[LinClaim],
    band: &str,
    q: u64,
    cell: u64,
    want: usize,
) -> Result<(), Refused> {
    let mut exact_readers = 0usize;
    for c in lin {
        for t in &c.terms {
            if t.oracle != ORACLE_BOUNDARY {
                continue;
            }
            let width = 1u64 << t.log_size.min(63);
            let overlaps = t.offset < cell + 4 && t.offset.saturating_add(width) > cell;
            if !overlaps {
                continue;
            }
            if t.offset != cell || t.log_size != 2 {
                return no(
                    V4Site::Input,
                    format!(
                        "{NAME_N3_BAND_READS}: stray overlap on {band}({q}) cell {cell} (term offset {} log_size {})",
                        t.offset, t.log_size
                    ),
                );
            }
            exact_readers += 1;
        }
    }
    if exact_readers != want {
        return no(
            V4Site::Input,
            format!(
                "{NAME_N3_BAND_READS}: {band}({q}) cell {cell} has {exact_readers} readers (expected {want})"
            ),
        );
    }
    Ok(())
}

fn assert_oend_zero_range(lin: &[LinClaim], label: &str, lo: u64, hi: u64) -> Result<(), Refused> {
    for c in lin {
        for t in &c.terms {
            if t.oracle != ORACLE_BOUNDARY {
                continue;
            }
            let width = 1u64 << t.log_size.min(63);
            if t.offset < hi && t.offset.saturating_add(width) > lo {
                return no(
                    V4Site::Input,
                    format!(
                        "{NAME_N3_BAND_READS}: forbidden read in {label} [{lo}..{hi}) (offset {} log_size {})",
                        t.offset, t.log_size
                    ),
                );
            }
        }
    }
    Ok(())
}

/// Full `0xF7` `OE-X0SC` + `OE-X0RTIE` read-map and `NX-3` blind-pair audit on `v.lambda().lin`.
fn check_x0_oend_bands(geo: HeadGeo, meta: &BoundX0Meta, lin: &[LinClaim]) -> Result<(), Refused> {
    // 1. OE-X0SC: active big/small blocks exact 1 reading claim, unused 0, all 104 scalars exact 1 reader.
    let sc_big_lo = geo.base + OEX0_SC_REL_FIRST;
    let sc_small_lo = geo.base + OEX0_SC_REL_SMALL_FIRST;
    let sc_scal_lo = geo.base + OEX0_SC_REL_SCAL_FIRST;
    let sc_hi = geo.base + OEX0_SC_REL_END;
    for b in 0..OEX0_SC_BIG_COUNT {
        let cell = sc_big_lo + 32 * b;
        let active = (b as usize) < meta.n_sc_big;
        let mut reading_claims = BTreeSet::new();
        for (ci, c) in lin.iter().enumerate() {
            for t in &c.terms {
                if t.oracle != ORACLE_BOUNDARY {
                    continue;
                }
                let w = 1u64 << t.log_size.min(63);
                if t.offset < cell + 32 && t.offset.saturating_add(w) > cell {
                    if !active || t.offset != cell || t.log_size != 5 {
                        return no(
                            V4Site::Input,
                            format!("{NAME_N3_BAND_READS}: bad OE-X0SC big[{b}] overlap (offset {} log_size {})", t.offset, t.log_size),
                        );
                    }
                    reading_claims.insert(ci);
                }
            }
        }
        let want = usize::from(active);
        if reading_claims.len() != want {
            return no(
                V4Site::Input,
                format!("{NAME_N3_BAND_READS}: OE-X0SC big[{b}] has {} reading claims (expected {want})", reading_claims.len()),
            );
        }
    }
    for s in 0..OEX0_SC_SMALL_COUNT {
        let cell = sc_small_lo + 16 * s;
        let active = (s as usize) < meta.n_sc_small;
        let mut reading_claims = BTreeSet::new();
        for (ci, c) in lin.iter().enumerate() {
            for t in &c.terms {
                if t.oracle != ORACLE_BOUNDARY {
                    continue;
                }
                let w = 1u64 << t.log_size.min(63);
                if t.offset < cell + 16 && t.offset.saturating_add(w) > cell {
                    if !active || t.offset != cell || t.log_size != 4 {
                        return no(
                            V4Site::Input,
                            format!("{NAME_N3_BAND_READS}: bad OE-X0SC small[{s}] overlap (offset {} log_size {})", t.offset, t.log_size),
                        );
                    }
                    reading_claims.insert(ci);
                }
            }
        }
        let want = usize::from(active);
        if reading_claims.len() != want {
            return no(
                V4Site::Input,
                format!("{NAME_N3_BAND_READS}: OE-X0SC small[{s}] has {} reading claims (expected {want})", reading_claims.len()),
            );
        }
    }
    for k in 0..OEX0_SC_SCAL_COUNT {
        count_oend_scalar_readers(lin, "OE-X0SC.scal", k, sc_scal_lo + 4 * k, 1)?;
    }
    debug_assert_eq!(sc_scal_lo + 4 * OEX0_SC_SCAL_COUNT, sc_hi);

    // 2. OE-X0RTIE: Inst 0 and Inst 1 active big/small/homes/blinds + NX-3 L_R7 pair check.
    let rtie_lo = geo.base + OEX0_RTIE_REL_FIRST;
    let rtie_small_lo = geo.base + OEX0_RTIE_REL_SMALL_FIRST;
    let rtie_homes_lo = geo.base + OEX0_RTIE_REL_HOMES_FIRST;
    let rtie_blinds_lo = geo.base + OEX0_RTIE_REL_BLINDS_FIRST;
    let rtie_hi = geo.base + OEX0_RTIE_REL_END;
    let _ = (rtie_lo, rtie_small_lo, rtie_homes_lo, rtie_blinds_lo, rtie_hi);

    let mut active_raga: BTreeSet<u64> = BTreeSet::new();
    let mut active_big: BTreeSet<u64> = BTreeSet::new();
    let mut active_small: BTreeSet<u64> = BTreeSet::new();
    let mut active_homes: BTreeSet<u64> = BTreeSet::new();
    let mut all_homes_cap: Vec<(usize, usize, u64)> = Vec::new();
    let mut blind_pairs: [(u64, u64); 2] = [(0, 0); 2];

    for inst in 0..2usize {
        let plan = &meta.plans[inst];
        for (side_t, depth) in [(false, plan.n_w), (true, plan.n_t)] {
            active_raga.insert(x0_rtie_big_cell(geo, inst, plan.n_w, side_t, 0)?);
            for lv in 1..(2 + depth) {
                active_big.insert(x0_rtie_big_cell(geo, inst, plan.n_w, side_t, lv)?);
            }
            for deep_idx in 1..depth {
                for round_i in 0..deep_idx {
                    active_small.insert(x0_rtie_small_cell(geo, inst, plan.n_w, side_t, deep_idx, round_i)?);
                }
            }
        }
        let cap_h = if inst == 0 { OEX0_RTIE_HOMES_INST0 } else { OEX0_RTIE_HOMES_INST1 } as usize;
        for rel in 0..cap_h {
            let cell = x0_rtie_home_cell(geo, inst, rel)?;
            if rel < plan.total() {
                active_homes.insert(cell);
            }
            all_homes_cap.push((inst, rel, cell));
        }
        let cw = x0_rtie_blind_cell(geo, inst, X0_RTIE_BLIND_C_W)?;
        let dw = x0_rtie_blind_cell(geo, inst, X0_RTIE_BLIND_D_W)?;
        let ct = x0_rtie_blind_cell(geo, inst, X0_RTIE_BLIND_C_T)?;
        let dt = x0_rtie_blind_cell(geo, inst, X0_RTIE_BLIND_D_T)?;
        count_oend_scalar_readers(lin, "OE-X0RTIE.c_W", inst as u64, cw, 2)?;
        count_oend_scalar_readers(lin, "OE-X0RTIE.c_T", inst as u64, ct, 2)?;
        count_oend_scalar_readers(lin, "OE-X0RTIE.d_W", inst as u64, dw, 1)?;
        count_oend_scalar_readers(lin, "OE-X0RTIE.d_T", inst as u64, dt, 1)?;
        blind_pairs[inst] = (cw, ct);
    }

    // Check every home slot in OE-X0RTIE: active -> 1, unused -> 0.
    for (inst, rel, cell) in all_homes_cap {
        let want = usize::from(active_homes.contains(&cell));
        count_oend_scalar_readers(lin, "OE-X0RTIE.home", (inst * 1000 + rel) as u64, cell, want)?;
    }

    // Check every big block and small block in OE-X0RTIE.
    let mut raga_halves: BTreeMap<u64, BTreeMap<usize, (bool, bool)>> = BTreeMap::new();
    let mut big_claims: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
    let mut small_claims: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
    for (ci, c) in lin.iter().enumerate() {
        for t in &c.terms {
            if t.oracle != ORACLE_BOUNDARY {
                continue;
            }
            let w = 1u64 << t.log_size.min(63);
            if t.offset < rtie_small_lo && t.offset.saturating_add(w) > rtie_lo {
                if t.offset < rtie_lo || t.offset.saturating_add(w) > rtie_small_lo {
                    return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: OE-X0RTIE big boundary straddle"));
                }
                let blk = rtie_lo + ((t.offset - rtie_lo) / 32) * 32;
                if active_raga.contains(&blk) {
                    if t.log_size != 4 || (t.offset != blk && t.offset != blk + 16) {
                        return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: bad OE-X0RTIE ragged-A split at {blk}"));
                    }
                    let e = raga_halves.entry(blk).or_default().entry(ci).or_insert((false, false));
                    if t.offset == blk { e.0 = true; } else { e.1 = true; }
                } else if active_big.contains(&blk) {
                    if t.offset != blk || t.log_size != 5 {
                        return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: bad OE-X0RTIE big block at {blk}"));
                    }
                    big_claims.entry(blk).or_default().insert(ci);
                } else {
                    return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: read in unused OE-X0RTIE big block {blk}"));
                }
            } else if t.offset < rtie_homes_lo && t.offset.saturating_add(w) > rtie_small_lo {
                if t.offset < rtie_small_lo || t.offset.saturating_add(w) > rtie_homes_lo {
                    return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: OE-X0RTIE small boundary straddle"));
                }
                if t.log_size != 4 || (t.offset - rtie_small_lo) % 16 != 0 || !active_small.contains(&t.offset) {
                    return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: bad/unused OE-X0RTIE small block {}", t.offset));
                }
                small_claims.entry(t.offset).or_default().insert(ci);
            }
        }
    }
    for blk in &active_raga {
        let Some(by_c) = raga_halves.get(blk) else {
            return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: missing OE-X0RTIE ragged-A {blk}"));
        };
        if by_c.len() != 1 || by_c.values().any(|&(lo, hi)| !(lo && hi)) {
            return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: malformed OE-X0RTIE ragged-A {blk}"));
        }
    }
    for blk in &active_big {
        if big_claims.get(blk).map_or(0, BTreeSet::len) != 1 {
            return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: OE-X0RTIE big block {blk} claim count != 1"));
        }
    }
    for blk in &active_small {
        if small_claims.get(blk).map_or(0, BTreeSet::len) != 1 {
            return no(V4Site::Input, format!("{NAME_N3_BAND_READS}: OE-X0RTIE small block {blk} claim count != 1"));
        }
    }

    // NX-3: verify exact L_R7 (`c_W - c_T = 0`, 2 terms, opposite non-zero coefs, value 0) for both instances.
    let zero_cv = to_cv_e(E3::zero())?;
    for (inst, (cw, ct)) in blind_pairs.into_iter().enumerate() {
        let mut found_lr7 = 0usize;
        for c in lin {
            if c.terms.len() != 2 || c.value != zero_cv {
                continue;
            }
            let (t0, t1) = (&c.terms[0], &c.terms[1]);
            if t0.oracle == ORACLE_BOUNDARY
                && t1.oracle == ORACLE_BOUNDARY
                && t0.log_size == 2
                && t1.log_size == 2
                && t0.point == t1.point
                && ((t0.offset == cw && t1.offset == ct) || (t0.offset == ct && t1.offset == cw))
                && t0.coef != zero_cv
                && t0.coef + t1.coef == zero_cv
            {
                found_lr7 += 1;
            }
        }
        if found_lr7 != 1 {
            return no(
                V4Site::Input,
                format!("{NAME_N3_BAND_READS}: OE-X0RTIE inst {inst} L_R7 count {found_lr7} != 1"),
            );
        }
    }
    Ok(())
}

/// Option A (`W0B-2`) + Step C `0xF7` `O_end` read-count audit:
/// - At `0xF6`: `q = 1394` (`M_COL0`) exact 1 reader; `q in {1393, 1395..=1404}` & `OE-N3A` exact 0.
/// - At `0xF7`: legacy `q = 1393..=1404` & `OE-N3A` & both 16-cell align pads exact 0;
///   `OEND_V7_N3_U` active slots exact 1, unused slots exact 0; plus `OE-X0SC` and `OE-X0RTIE`
///   full read-map + `NX-3` blind-pair checks when `x0` is bound.
pub fn check_all(v: &V4Verifier) -> Result<(), Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    if !mode_t_live(stmt) || !v.st.hiding.weights() {
        return Ok(());
    }
    let geo = v.head_geo()?;
    let scal_cells = oend_scal_cells(stmt);
    let lin = &v.lambda().lin;

    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        for q in Q_N3_BAND0_FIRST..=Q_N3_BAND0_LAST {
            let cell = geo
                .scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, q, 0)
                .map_err(|why| Refused { site: V4Site::Statement, why })?;
            let want = if q == Q_N3_OEND_READER { 1 } else { 0 };
            count_oend_scalar_readers(lin, "n3", q, cell, want)?;
        }
        let n3a_cell = oen3a_cell(stmt, geo.base, 0)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
        count_oend_scalar_readers(lin, "OE-N3A", 0, n3a_cell, 0)?;
        return Ok(());
    }

    // 0xF7: legacy n3 band (ALL 12 groups including 1394) and OE-N3A are strictly 0-read.
    for q in Q_N3_BAND0_FIRST..=Q_N3_BAND0_LAST {
        let cell = geo
            .scal_cell_region(scal_cells, OEX3_HEAD_END_MAX, q, 0)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
        count_oend_scalar_readers(lin, "n3_legacy_v7", q, cell, 0)?;
    }
    let n3a_cell = oen3a_cell(stmt, geo.base, 0)
        .map_err(|why| Refused { site: V4Site::Statement, why })?;
    count_oend_scalar_readers(lin, "OE-N3A", 0, n3a_cell, 0)?;

    // Both 16-cell alignment pads are strictly 0-read.
    assert_oend_zero_range(
        lin,
        "OE-X0RTIE align pad",
        geo.base + OEX0_RTIE_ALIGN_PAD_FIRST,
        geo.base + OEX0_RTIE_REL_FIRST,
    )?;
    assert_oend_zero_range(
        lin,
        "OE-X0SC align pad",
        geo.base + OEX0_SC_ALIGN_PAD_FIRST,
        geo.base + OEX0_SC_REL_FIRST,
    )?;

    // OEND_V7_N3_U[0..33]: exact 1 reader on every bound slot, exact 0 on all unused slots.
    let x0_meta = BOUND_X0_META.with(|b| b.borrow().clone());
    let mut active_u_slots: BTreeSet<usize> = PENDING_MAP.with(|m| {
        m.borrow()
            .values()
            .filter(|p| p.oend_bound)
            .map(|p| p.out.logical_slot())
            .collect()
    });
    if x0_meta.is_some() {
        active_u_slots.insert(X0_LOGICAL_SLOT as usize);
        let (_, _, layers) = v.st.shape;
        let expected_slots = (2 * layers as usize + 1).min(OEND_V7_N3_U_COUNT as usize);
        for slot in 0..expected_slots {
            if !active_u_slots.contains(&slot) {
                return no(
                    V4Site::Input,
                    format!("{NAME_N3_BAND_READS}: missing bound OEND_V7_N3_U logical slot {slot}"),
                );
            }
        }
    }
    for slot in 0..(OEND_V7_N3_U_COUNT as usize) {
        let cell = oend_v7_n3_u_abs(geo.base, slot);
        let want = usize::from(active_u_slots.contains(&slot));
        count_oend_scalar_readers(lin, "OEND_V7_N3_U", slot as u64, cell, want)?;
    }

    if let Some(meta) = &x0_meta {
        check_x0_oend_bands(geo, meta, lin)?;
    }
    Ok(())
}

/// Catch #5 / H1 (`A4`): returns `true` ONLY if `mode_t_live`, `t.oracle == ORACLE_LAYER_MAIN`,
/// `em.log_n == log_n`, `c` is byte-equal to a claim emitted by `layer_lin_claims`, AND:
/// - `t.log_size == 2` and `t.offset` is in `em.rs_cells`, OR
/// - at `0xF7` (`is_v7zk`), `t.log_size in {4, 5}` and `(t.offset, t.log_size)` is in `em.rs_block_cells`
///   (Site-1 `X2` round frames in `R-S [15_856..16_136)`).
pub fn owns_layer_rs_term(
    log_n: u32,
    c: &cv::verify::LinClaim,
    t: &cv::verify::LinTerm,
) -> bool {
    if t.oracle != ORACLE_LAYER_MAIN {
        return false;
    }
    EMITTED.with(|slot| {
        let g = slot.borrow();
        let Some(em) = g.as_ref() else {
            return false;
        };
        if !mode_t_live(em.stmt) || em.log_n != log_n {
            return false;
        }
        let matched = if t.log_size == 2 {
            em.rs_cells.contains(&t.offset)
        } else if zkml_verifier::fasr_next::is_v7zk(em.stmt) && (t.log_size == 4 || t.log_size == 5) {
            em.rs_block_cells.contains(&(t.offset, t.log_size))
        } else {
            false
        };
        matched && em.claim_bytes.contains(&c.bytes())
    })
}

/// Backward-compatible scalar-only wrapper for [`owns_layer_rs_term`].
pub fn owns_layer_scalar_term(
    log_n: u32,
    c: &cv::verify::LinClaim,
    t: &cv::verify::LinTerm,
) -> bool {
    t.log_size == 2 && owns_layer_rs_term(log_n, c, t)
}

/// H1 (`A4`) + Catch #5: enforces exact 1 reader per N3 `R-S` scalar group, exact 1 reading claim
/// per `0xF7` Site-1 `R-S` Block32 frame in `[15_856..16_136)`, and exact 0 readers on the Site-1
/// alignment pad (`q = 16_136`). Consumes `EMITTED` on completion.
pub fn check_layer_scalar_reads(log_n: u32, d: &[cv::verify::LinClaim]) -> Result<(), String> {
    let snap = EMITTED.with(|slot| {
        let g = slot.borrow();
        let em = g.as_ref()?;
        if !mode_t_live(em.stmt) || em.log_n != log_n {
            return None;
        }
        Some((em.rs_cells.clone(), em.rs_block_cells.clone(), em.rs_pad_cell))
    });
    let Some((rs_cells, rs_block_cells, rs_pad_cell)) = snap else {
        return Ok(());
    };
    let mut res: Result<(), String> = Ok(());
    'cells: for cell in rs_cells {
        let mut exact_readers = 0usize;
        for c in d {
            for t in &c.terms {
                if t.oracle != ORACLE_LAYER_MAIN {
                    continue;
                }
                let width = 1u64 << t.log_size.min(63);
                let overlaps = t.offset < cell + 4 && t.offset.saturating_add(width) > cell;
                if !overlaps {
                    continue;
                }
                if t.offset != cell || t.log_size != 2 {
                    res = Err(format!(
                        "{NAME_N3_BAND_READS}: stray layer R-S overlap at cell {cell} (offset {} log_size {})",
                        t.offset, t.log_size
                    ));
                    break 'cells;
                }
                exact_readers += 1;
            }
        }
        if exact_readers != 1 {
            res = Err(format!(
                "{NAME_N3_BAND_READS}: layer R-S cell {cell} has {exact_readers} readers (expected 1)"
            ));
            break 'cells;
        }
    }
    if res.is_ok() {
        'blocks: for (cell, ls) in rs_block_cells {
            let mut reading_claims = BTreeSet::new();
            for (ci, c) in d.iter().enumerate() {
                for t in &c.terms {
                    if t.oracle != ORACLE_LAYER_MAIN {
                        continue;
                    }
                    let width = 1u64 << t.log_size.min(63);
                    let overlaps = t.offset < cell + 32 && t.offset.saturating_add(width) > cell;
                    if !overlaps {
                        continue;
                    }
                    if t.offset != cell || t.log_size != ls {
                        res = Err(format!(
                            "{NAME_N3_BAND_READS}: stray layer R-S Block32 overlap at cell {cell} (offset {} log_size {}, want {ls})",
                            t.offset, t.log_size
                        ));
                        break 'blocks;
                    }
                    reading_claims.insert(ci);
                }
            }
            if reading_claims.len() != 1 {
                res = Err(format!(
                    "{NAME_N3_BAND_READS}: layer R-S Block32 cell {cell} has {} reading claims (expected 1)",
                    reading_claims.len()
                ));
                break 'blocks;
            }
        }
    }
    if res.is_ok() {
        if let Some(pad_cell) = rs_pad_cell {
            'pad: for c in d {
                for t in &c.terms {
                    if t.oracle != ORACLE_LAYER_MAIN {
                        continue;
                    }
                    let width = 1u64 << t.log_size.min(63);
                    if t.offset < pad_cell + 4 && t.offset.saturating_add(width) > pad_cell {
                        res = Err(format!(
                            "{NAME_N3_BAND_READS}: forbidden read on Site-1 align pad q=16136 cell {pad_cell} (offset {} log_size {})",
                            t.offset, t.log_size
                        ));
                        break 'pad;
                    }
                }
            }
        }
    }
    EMITTED.with(|slot| *slot.borrow_mut() = None);
    res
}

/// H1 (`A4`): before the port bind of layer `L - 1`, takes out of `have` each round-block claim
/// (flag `true`) byte-equal to a claim [`layer_lin_claims`] emitted for this layer and `log_n`,
/// once per emitted claim. Its reader is the N3 ledger, not a masked port closing; any other
/// round-block claim stays for `NAME_CLOSING_EXTRA`. Strictly inert outside exact `0xF6`.
pub fn take_layer_rb_claims(layer: u32, log_n: u32, have: &mut Vec<(Vec<u8>, bool)>) -> usize {
    EMITTED.with(|slot| {
        let g = slot.borrow();
        let Some(em) = g.as_ref() else {
            return 0;
        };
        if !mode_t_live(em.stmt) || em.layer != layer || em.log_n != log_n {
            return 0;
        }
        let mut n = 0;
        for b in &em.claim_bytes {
            if let Some(i) = have.iter().position(|(h, rb)| *rb && h == b) {
                have.remove(i);
                n += 1;
            }
        }
        n
    })
}

/// H2 (`A5`): called by `v4drv::end_with` AFTER all `O_end` binders (`c1b_oend::bind_all`) and
/// claims have been added to `v.lambda()`. Runs `check_all(v)?`, verifies layer-15 and `O_end`
/// emission completed, then calls `mode_t::finish_duties(stmt)` (takes the 31-duty ledger and
/// refuses [`NAME_N3_DUTY_OPEN`] if any duty remains open). Strictly inert outside exact `0xF6`.
pub fn end_checks(v: &V4Verifier) -> Result<(), Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    if !mode_t_live(stmt) || !v.st.hiding.weights() {
        return Ok(());
    }
    check_all(v)?;
    let pend_states: Vec<((u32, N3LayerSite), bool, bool)> = PENDING_MAP.with(|slot| {
        slot.borrow()
            .iter()
            .map(|(&k, p)| (k, p.layer_emitted, p.oend_bound))
            .collect()
    });
    for ((layer, site), layer_emitted, oend_bound) in pend_states {
        if !layer_emitted {
            return no(
                V4Site::Statement,
                format!("{NAME_N3_DUTY_OPEN}: layer-{layer} {site:?} Mode T claims not emitted"),
            );
        }
        if !oend_bound {
            return no(
                V4Site::Statement,
                format!("{NAME_N3_DUTY_OPEN}: layer-{layer} {site:?} O_end XCLOSE_B[0] not bound"),
            );
        }
    }
    let x0_state = PENDING_X0.with(|p| p.borrow().as_ref().map(|x| x.oend_bound));
    if let Some(bound) = x0_state {
        if !bound {
            return no(
                V4Site::Statement,
                format!("{NAME_N3_DUTY_OPEN}: x0(gather) O_end claims not bound"),
            );
        }
    }
    let use_v7_full = zkml_verifier::fasr_next::is_v7zk(stmt)
        && (x0_state.is_some() || mode_t::has_x0_ledger());
    if use_v7_full {
        let (_, _, layers) = v.st.shape;
        mode_t::finish_all_duties_v7(stmt, layers as usize)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
    } else {
        mode_t::finish_duties(stmt).map_err(|why| Refused { site: V4Site::Statement, why })?;
    }
    reset();
    Ok(())
}

/// Translate one of the 14 Oracle-1 Mode T claims (`SIGMA_T`, `XCLOSE_Z`, `SIGMA_B`,
/// `XCLOSE_B[1..=11]`) into a `cv::verify::LinClaim` plus its Option A `TieItem`s (`LayerRs` and
/// `LayerRb`). In the group form (`group_mq`), `SIGMA_B` reads the 2 `G_N3` child masks at their
/// RP `R-S` groups instead of the 15 RTIE leaf masks.
fn translate_layer_mode_t_claim(
    layout: &N3Layer15Layout,
    out: &N3ModeTOut,
    base: u64,
    claim: &crate::fasr_next::head_masked::Claim,
    group_mq: Option<[(u32, E3); 2]>,
) -> Result<(LinClaim, Vec<TieItem>), Refused> {
    let ns = layout.ns as usize;
    let n_rows = 1usize << ns;
    let mut terms: Vec<cv::verify::LinTerm> = Vec::new();
    let mut items: Vec<TieItem> = Vec::new();

    match claim.kind {
        ClaimKind::N3Sigma(K_TIE) => {
            // Collect per-round coefficients of H_tie from Cell::H(UnitId::N3(U_TIE), r, k).
            let mut by_round: BTreeMap<usize, BTreeMap<usize, E3>> = BTreeMap::new();
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::H(UnitId::N3(U_TIE), r, k) => {
                        by_round.entry(r as usize).or_default().insert(k as usize, coef);
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!("{}: unexpected cell {other:?} in SIGMA_T", N3Name::ModeTTie.name()),
                        );
                    }
                }
            }
            let n_rounds = by_round.len();
            let expected_rounds = (out.nd as usize) + (layout.ns as usize);
            if n_rounds == 0
                || n_rounds != expected_rounds
                || out.sink.rho.len() != expected_rounds
                || n_rounds > mode_t::N3_OPTA_RB_TIE_FRAMES as usize
            {
                return no(V4Site::Input, N3Name::ModeTTie.name());
            }
            for r in 0..n_rounds {
                let Some(rmap) = by_round.get(&r) else {
                    return no(V4Site::Input, N3Name::ModeTTie.name());
                };
                let deg = rmap.len().checked_sub(1).ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTTie.name().into(),
                })?;
                let c0 = rmap.get(&0).copied().unwrap_or(E3::zero());
                let rho_r = rmap.get(&1).copied().ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTTie.name().into(),
                })?;
                if c0 != E3::one() {
                    return no(V4Site::Input, N3Name::ModeTTie.name());
                }
                let mut pw = rho_r;
                for k in 1..=deg {
                    if rmap.get(&k).copied() != Some(pw) {
                        return no(V4Site::Input, N3Name::ModeTTie.name());
                    }
                    pw *= rho_r;
                }
                let Some(N3Home::LayerRb(frame)) = mode_t::n3_home_of_round(U_TIE, r) else {
                    return no(V4Site::Statement, format!("{NAME_N3_SLOT}: no R-B frame for U_TIE[{r}]"));
                };
                let rel = R_B_START + frame * ROUND_FRAME;
                let (mut bt, kind) = round_block_cv(rho_r, deg, base + rel)?;
                terms.append(&mut bt);
                items.push(TieItem { kind, cell: rel });
            }
        }
        ClaimKind::N3Link(K_XZ) => {
            let mut w_a1 = vec![E3::zero(); n_rows];
            let mut w_c0 = vec![E3::zero(); n_rows];
            let mut w_rem = vec![E3::zero(); n_rows];
            let mut m_z_coef: Option<E3> = None;
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::N3(N3Col::A1, i) if (i as usize) < n_rows => w_a1[i as usize] += coef,
                    Cell::N3(N3Col::C0, i) if (i as usize) < n_rows => w_c0[i as usize] += coef,
                    Cell::N3(N3Col::Rem, i) if (i as usize) < n_rows => w_rem[i as usize] += coef,
                    Cell::Mask(MaskId::N3(id)) if id == M_Z => {
                        if m_z_coef.replace(coef).is_some() {
                            return no(V4Site::Input, N3Name::ModeTMask.name());
                        }
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!("{}: unexpected cell {other:?} in XCLOSE_Z", N3Name::ModeTClose.name()),
                        );
                    }
                }
            }
            let mz = m_z_coef.ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTMask.name().into(),
            })?;
            let point_lsb = recover_and_verify_lsb_point(ns, &w_rem, E3::one(), "XCLOSE_Z.rem")?;
            let two_sh: E3 = w_c0.iter().copied().fold(E3::zero(), |a, b| a + b);
            let expected_two_sh = e_u(1u64 << out.sh);
            if two_sh != expected_two_sh {
                return no(V4Site::Input, N3Name::ModeTClose.name());
            }
            let pt_c0 = recover_and_verify_lsb_point(ns, &w_c0, two_sh, "XCLOSE_Z.c0")?;
            if pt_c0 != point_lsb {
                return no(V4Site::Input, N3Name::ModeTClose.name());
            }
            let l1 = out.sink.lambda1;
            if !l1.is_zero() {
                let pt_a1 = recover_and_verify_lsb_point(ns, &w_a1, l1, "XCLOSE_Z.a1")?;
                if pt_a1 != point_lsb {
                    return no(V4Site::Input, N3Name::ModeTClose.name());
                }
            } else if w_a1.iter().any(|w| !w.is_zero()) {
                return no(V4Site::Input, N3Name::ModeTClose.name());
            }
            let mut cv_pt = Vec::with_capacity(ns);
            for &p in &point_lsb {
                cv_pt.push(to_cv_e(p)?);
            }
            for (col_idx, coef_e) in [(0u64, l1), (1u64, two_sh), (2u64, E3::one())] {
                let off = n3_main15_col_offset(layout.log_n, layout.data_end, layout.ns, col_idx)
                    .map_err(|why| Refused { site: V4Site::Statement, why })?;
                terms.push(cv::verify::LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: off,
                    log_size: layout.ns,
                    point: cv_pt.clone(),
                    coef: to_cv_e(coef_e)?,
                });
            }
            let Some(N3Home::LayerRs(q_mz)) = mode_t::n3_home_of_mask(M_Z) else {
                return no(V4Site::Statement, format!("{NAME_N3_SLOT}: M_Z home not LayerRs"));
            };
            let rel = R_S_START + 4 * q_mz;
            terms.push(layer_scalar_term_cv(base + rel, mz)?);
            items.push(TieItem { kind: TieKind::Scalar, cell: rel });
        }
        ClaimKind::N3Sigma(K_BIND) => {
            let mut by_round: BTreeMap<usize, BTreeMap<usize, E3>> = BTreeMap::new();
            let mut leaf_coefs: BTreeMap<u8, E3> = BTreeMap::new();
            let (m0, n_masks) = if group_mq.is_some() { (M_GRP0, 2) } else { (M_LEAF0, NLEAF) };
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::H(UnitId::N3(U_BIND), r, k) => {
                        by_round.entry(r as usize).or_default().insert(k as usize, coef);
                    }
                    Cell::Mask(MaskId::N3(id))
                        if id >= m0 && (id as usize) < (m0 as usize) + n_masks =>
                    {
                        if leaf_coefs.insert(id, coef).is_some() {
                            return no(V4Site::Input, N3Name::ModeTMask.name());
                        }
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!("{}: unexpected cell {other:?} in SIGMA_B", N3Name::ModeTBind.name()),
                        );
                    }
                }
            }
            if by_round.len() != ns || leaf_coefs.len() != n_masks {
                return no(V4Site::Input, N3Name::ModeTBind.name());
            }
            for r in 0..ns {
                let Some(rmap) = by_round.get(&r) else {
                    return no(V4Site::Input, N3Name::ModeTBind.name());
                };
                let deg = rmap.len().checked_sub(1).ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTBind.name().into(),
                })?;
                let c0 = rmap.get(&0).copied().unwrap_or(E3::zero());
                let rho_r = rmap.get(&1).copied().ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTBind.name().into(),
                })?;
                if c0 != E3::one() {
                    return no(V4Site::Input, N3Name::ModeTBind.name());
                }
                let mut pw = rho_r;
                for k in 1..=deg {
                    if rmap.get(&k).copied() != Some(pw) {
                        return no(V4Site::Input, N3Name::ModeTBind.name());
                    }
                    pw *= rho_r;
                }
                let Some(N3Home::LayerRb(frame)) = mode_t::n3_home_of_round(U_BIND, r) else {
                    return no(V4Site::Statement, format!("{NAME_N3_SLOT}: no R-B frame for U_BIND[{r}]"));
                };
                let rel = R_B_START + frame * ROUND_FRAME;
                let (mut bt, kind) = round_block_cv(rho_r, deg, base + rel)?;
                terms.append(&mut bt);
                items.push(TieItem { kind, cell: rel });
            }
            for t in 0..n_masks as u8 {
                let id = m0 + t;
                let coef = leaf_coefs.get(&id).copied().ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTMask.name().into(),
                })?;
                let q = match group_mq {
                    Some(mq) => u64::from(mq[t as usize].0),
                    None => {
                        let Some(N3Home::LayerRs(q)) = mode_t::n3_home_of_mask(id) else {
                            return no(V4Site::Statement, format!("{NAME_N3_SLOT}: M_LEAF[{t}] not LayerRs"));
                        };
                        q
                    }
                };
                let rel = R_S_START + 4 * q;
                terms.push(layer_scalar_term_cv(base + rel, coef)?);
                items.push(TieItem { kind: TieKind::Scalar, cell: rel });
            }
        }
        ClaimKind::N3Link(tag) if tag > K_XB0 && (tag - K_XB0) < NCOLS as u8 => {
            let j = (tag - K_XB0) as usize;
            let mut weights = vec![E3::zero(); n_rows];
            let mut seen_col: Option<N3Col> = None;
            let mut mask_coef: Option<E3> = None;
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::N3(col, i) if (i as usize) < n_rows => {
                        if let Some(prev) = seen_col {
                            if prev != col {
                                return no(V4Site::Input, N3Name::ModeTShape.name());
                            }
                        } else {
                            seen_col = Some(col);
                        }
                        weights[i as usize] += coef;
                    }
                    Cell::Mask(MaskId::N3(id)) if id == M_COL0 + j as u8 => {
                        if mask_coef.replace(coef).is_some() {
                            return no(V4Site::Input, N3Name::ModeTMask.name());
                        }
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!(
                                "{}: unexpected cell {other:?} in XCLOSE_B[{j}]",
                                mode_t::refusal_for_claim(claim.kind).name()
                            ),
                        );
                    }
                }
            }
            let col = seen_col.ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTShape.name().into(),
            })?;
            let col_idx = n3_col_main15_index(col).ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTShape.name().into(),
            })?;
            if col_idx + 1 != j as u64 {
                return no(V4Site::Input, N3Name::ModeTShape.name());
            }
            let m_coef = mask_coef.ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTMask.name().into(),
            })?;
            let point_lsb = recover_and_verify_lsb_point(ns, &weights, E3::one(), "XCLOSE_B[j]")?;
            let mut cv_pt = Vec::with_capacity(ns);
            for &p in &point_lsb {
                cv_pt.push(to_cv_e(p)?);
            }
            let off = n3_main15_col_offset(layout.log_n, layout.data_end, layout.ns, col_idx)
                .map_err(|why| Refused { site: V4Site::Statement, why })?;
            terms.push(cv::verify::LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: off,
                log_size: layout.ns,
                point: cv_pt,
                coef: to_cv_e(E3::one())?,
            });
            let Some(N3Home::LayerRs(q)) = mode_t::n3_home_of_mask(M_COL0 + j as u8) else {
                return no(V4Site::Statement, format!("{NAME_N3_SLOT}: M_COL0+{j} not LayerRs"));
            };
            let rel = R_S_START + 4 * q;
            terms.push(layer_scalar_term_cv(base + rel, m_coef)?);
            items.push(TieItem { kind: TieKind::Scalar, cell: rel });
        }
        other => {
            return no(
                V4Site::Input,
                format!("{NAME_N3_SLOT}: unexpected layer claim kind {other:?}"),
            );
        }
    }

    Ok((LinClaim { terms, value: to_cv_e(claim.value)? }, items))
}

/// Translate one of the `110` Oracle-1 Mode T v2 claims (`SIGMA_T`, `XCLOSE_Z`, `SIGMA_B`,
/// `XCLOSE_B[1..=107]`) at `0xF7` into a `cv::verify::LinClaim` plus its Option A `TieItem`s
/// (`LayerRs` in `[16_246..16_354)` and `LayerRb` in `N3_OPTA_RB`).
fn translate_layer_mode_t_v2_claim(
    site: N3LayerSite,
    layout: &N3Layer15Layout,
    out: &N3ModeTV2Out,
    base: u64,
    claim: &crate::fasr_next::head_masked::Claim,
    rs_block_cells: &mut BTreeSet<(u64, u32)>,
) -> Result<(LinClaim, Vec<TieItem>), Refused> {
    let ns = layout.ns as usize;
    let n_rows = 1usize << ns;
    let mut terms: Vec<cv::verify::LinTerm> = Vec::new();
    let mut items: Vec<TieItem> = Vec::new();

    match claim.kind {
        ClaimKind::N3Sigma(K_TIE) => {
            let mut by_round: BTreeMap<usize, BTreeMap<usize, E3>> = BTreeMap::new();
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::H(UnitId::N3(U_TIE), r, k) => {
                        by_round.entry(r as usize).or_default().insert(k as usize, coef);
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!("{}: unexpected cell {other:?} in v2 SIGMA_T", N3Name::ModeTTie.name()),
                        );
                    }
                }
            }
            let n_rounds = by_round.len();
            let expected_rounds = (out.nd as usize) + (layout.ns as usize);
            if n_rounds == 0
                || n_rounds != expected_rounds
                || out.sink.r_g.len() != expected_rounds
                || n_rounds > mode_t::N3_OPTA_RB_TIE_FRAMES as usize
            {
                return no(V4Site::Input, N3Name::ModeTTie.name());
            }
            for r in 0..n_rounds {
                let Some(rmap) = by_round.get(&r) else {
                    return no(V4Site::Input, N3Name::ModeTTie.name());
                };
                let deg = rmap.len().checked_sub(1).ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTTie.name().into(),
                })?;
                let c0 = rmap.get(&0).copied().unwrap_or(E3::zero());
                let rho_r = rmap.get(&1).copied().ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTTie.name().into(),
                })?;
                if c0 != E3::one() {
                    return no(V4Site::Input, N3Name::ModeTTie.name());
                }
                let mut pw = rho_r;
                for k in 1..=deg {
                    if rmap.get(&k).copied() != Some(pw) {
                        return no(V4Site::Input, N3Name::ModeTTie.name());
                    }
                    pw *= rho_r;
                }
                let (rel, in_rs) = match mode_t_v2::n3_v2_home_of_round_site(site, U_TIE, r) {
                    Some(N3Home::LayerRb(frame)) => (R_B_START + frame * ROUND_FRAME, false),
                    Some(N3Home::LayerRsBlock32(q0)) => (R_S_START + 4 * q0, true),
                    _ => {
                        return no(
                            V4Site::Statement,
                            format!("{NAME_N3_SLOT}: no round frame for {site:?} U_TIE[{r}]"),
                        );
                    }
                };
                let (mut bt, kind) = round_block_cv(rho_r, deg, base + rel)?;
                if in_rs {
                    for t in &bt {
                        rs_block_cells.insert((t.offset, t.log_size));
                    }
                }
                terms.append(&mut bt);
                items.push(TieItem { kind, cell: rel });
            }
        }
        ClaimKind::N3Link(K_XZ_V2) => {
            // 9 Oracle-1 columns: S_digs[0..5] = V2(6..=10), S_carries[0..4] = V2(11..=14), plus M_Z_V2.
            let mut weights: [Vec<E3>; 9] = core::array::from_fn(|_| vec![E3::zero(); n_rows]);
            let mut m_z_coef: Option<E3> = None;
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::N3(N3Col::V2(c), i) if (6..=14).contains(&c) && (i as usize) < n_rows => {
                        weights[(c - 6) as usize][i as usize] += coef;
                    }
                    Cell::Mask(MaskId::N3(id)) if id == M_Z_V2 => {
                        if m_z_coef.replace(coef).is_some() {
                            return no(V4Site::Input, N3Name::ModeTMask.name());
                        }
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!("{}: unexpected cell {other:?} in v2 XCLOSE_Z", N3Name::ModeTClose.name()),
                        );
                    }
                }
            }
            let mz = m_z_coef.ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTMask.name().into(),
            })?;
            let point_lsb = recover_and_verify_lsb_point(ns, &weights[0], E3::one(), "XCLOSE_Z_V2.S_digs[0]")?;
            let b_e = e_u(RADIX_B);
            let lam = &out.sink.lam;
            let expected_coefs: [E3; 9] = [
                E3::one(),
                lam[0],
                lam[1],
                lam[2],
                lam[3],
                b_e - lam[0],
                lam[0] * b_e - lam[1],
                lam[1] * b_e - lam[2],
                lam[2] * b_e - lam[3],
            ];
            for (k, &want_c) in expected_coefs.iter().enumerate().skip(1) {
                if !want_c.is_zero() {
                    let pt = recover_and_verify_lsb_point(ns, &weights[k], want_c, "XCLOSE_Z_V2.col")?;
                    if pt != point_lsb {
                        return no(V4Site::Input, N3Name::ModeTClose.name());
                    }
                } else if weights[k].iter().any(|w| !w.is_zero()) {
                    return no(V4Site::Input, N3Name::ModeTClose.name());
                }
            }
            let mut cv_pt = Vec::with_capacity(ns);
            for &p in &point_lsb {
                cv_pt.push(to_cv_e(p)?);
            }
            for (k, &coef_e) in expected_coefs.iter().enumerate() {
                let col_idx = (6 + k) as u64;
                let off = mode_t_v2::n3_main_col_offset_at(layout.stmt, site, layout.log_n, layout.data_end, layout.ns, col_idx)
                    .map_err(|why| Refused { site: V4Site::Statement, why })?;
                terms.push(cv::verify::LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: off,
                    log_size: layout.ns,
                    point: cv_pt.clone(),
                    coef: to_cv_e(coef_e)?,
                });
            }
            let Some(N3Home::LayerRs(q_mz)) = mode_t_v2::n3_v2_home_of_mask_site(site, M_Z_V2) else {
                return no(V4Site::Statement, format!("{NAME_N3_SLOT}: {site:?} M_Z_V2 home not LayerRs"));
            };
            let rel = R_S_START + 4 * q_mz;
            terms.push(layer_scalar_term_cv(base + rel, mz)?);
            items.push(TieItem { kind: TieKind::Scalar, cell: rel });
        }
        ClaimKind::N3Sigma(K_BIND) => {
            // Pure zero-check chromatic U_B v2: ns rounds with exact UB_V2_DEGS[r] and 0 leaf masks.
            let mut by_round: BTreeMap<usize, BTreeMap<usize, E3>> = BTreeMap::new();
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::H(UnitId::N3(U_BIND), r, k) => {
                        by_round.entry(r as usize).or_default().insert(k as usize, coef);
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!("{}: unexpected cell {other:?} in v2 SIGMA_B", N3Name::ModeTBind.name()),
                        );
                    }
                }
            }
            if by_round.len() != ns || ns > UB_V2_DEGS.len() {
                return no(V4Site::Input, N3Name::ModeTBind.name());
            }
            for r in 0..ns {
                let Some(rmap) = by_round.get(&r) else {
                    return no(V4Site::Input, N3Name::ModeTBind.name());
                };
                let deg = rmap.len().checked_sub(1).ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTBind.name().into(),
                })?;
                if deg != UB_V2_DEGS[r] {
                    return no(V4Site::Input, N3Name::ModeTBind.name());
                }
                let c0 = rmap.get(&0).copied().unwrap_or(E3::zero());
                let rho_r = rmap.get(&1).copied().ok_or_else(|| Refused {
                    site: V4Site::Input,
                    why: N3Name::ModeTBind.name().into(),
                })?;
                if c0 != E3::one() {
                    return no(V4Site::Input, N3Name::ModeTBind.name());
                }
                let mut pw = rho_r;
                for k in 1..=deg {
                    if rmap.get(&k).copied() != Some(pw) {
                        return no(V4Site::Input, N3Name::ModeTBind.name());
                    }
                    pw *= rho_r;
                }
                let (rel, in_rs) = match mode_t_v2::n3_v2_home_of_round_site(site, U_BIND, r) {
                    Some(N3Home::LayerRb(frame)) => (R_B_START + frame * ROUND_FRAME, false),
                    Some(N3Home::LayerRsBlock32(q0)) => (R_S_START + 4 * q0, true),
                    _ => {
                        return no(
                            V4Site::Statement,
                            format!("{NAME_N3_SLOT}: no round frame for {site:?} U_BIND[{r}]"),
                        );
                    }
                };
                let (mut bt, kind) = round_block_cv(rho_r, deg, base + rel)?;
                if in_rs {
                    for t in &bt {
                        rs_block_cells.insert((t.offset, t.log_size));
                    }
                }
                terms.append(&mut bt);
                items.push(TieItem { kind, cell: rel });
            }
        }
        ClaimKind::N3Link(tag) if tag > K_XB0_V2 && (tag - K_XB0_V2) < NCOLS_V2 as u8 => {
            let j = (tag - K_XB0_V2) as usize;
            let mut weights = vec![E3::zero(); n_rows];
            let mut seen_col: Option<N3Col> = None;
            let mut mask_coef: Option<E3> = None;
            for (cell, &coef) in &claim.form.0 {
                match *cell {
                    Cell::N3(col, i) if (i as usize) < n_rows => {
                        if let Some(prev) = seen_col {
                            if prev != col {
                                return no(V4Site::Input, N3Name::ModeTShape.name());
                            }
                        } else {
                            seen_col = Some(col);
                        }
                        weights[i as usize] += coef;
                    }
                    Cell::Mask(MaskId::N3(id)) if id == M_COL0_V2 + j as u8 => {
                        if mask_coef.replace(coef).is_some() {
                            return no(V4Site::Input, N3Name::ModeTMask.name());
                        }
                    }
                    other => {
                        return no(
                            V4Site::Input,
                            format!(
                                "{}: unexpected cell {other:?} in v2 XCLOSE_B[{j}]",
                                mode_t::refusal_for_claim(claim.kind).name()
                            ),
                        );
                    }
                }
            }
            let col = seen_col.ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTShape.name().into(),
            })?;
            let col_idx = n3_col_main15_index_at(layout.stmt, col).ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTShape.name().into(),
            })?;
            if col_idx + 1 != j as u64 {
                return no(V4Site::Input, N3Name::ModeTShape.name());
            }
            let m_coef = mask_coef.ok_or_else(|| Refused {
                site: V4Site::Input,
                why: N3Name::ModeTMask.name().into(),
            })?;
            let point_lsb = recover_and_verify_lsb_point(ns, &weights, E3::one(), "XCLOSE_B_V2[j]")?;
            let mut cv_pt = Vec::with_capacity(ns);
            for &p in &point_lsb {
                cv_pt.push(to_cv_e(p)?);
            }
            let off = mode_t_v2::n3_main_col_offset_at(layout.stmt, site, layout.log_n, layout.data_end, layout.ns, col_idx)
                .map_err(|why| Refused { site: V4Site::Statement, why })?;
            terms.push(cv::verify::LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: off,
                log_size: layout.ns,
                point: cv_pt,
                coef: to_cv_e(E3::one())?,
            });
            let Some(N3Home::LayerRs(q)) = mode_t_v2::n3_v2_home_of_mask_site(site, M_COL0_V2 + j as u8) else {
                return no(V4Site::Statement, format!("{NAME_N3_SLOT}: {site:?} M_COL0_V2+{j} not LayerRs"));
            };
            let rel = R_S_START + 4 * q;
            terms.push(layer_scalar_term_cv(base + rel, m_coef)?);
            items.push(TieItem { kind: TieKind::Scalar, cell: rel });
        }
        other => {
            return no(
                V4Site::Input,
                format!("{NAME_N3_SLOT}: unexpected v2 layer claim kind {other:?}"),
            );
        }
    }

    Ok((LinClaim { terms, value: to_cv_e(claim.value)? }, items))
}

pub fn layer_lin_claims(layer: u32, log_n: u32) -> Result<(Vec<LinClaim>, Vec<TieItem>, usize), Refused> {
    let entries: Vec<(N3LayerSite, N3Layer15Layout, PendingOut, Option<[(u32, E3); 2]>)> =
        PENDING_MAP.with(|slot| {
            let g = slot.borrow();
            let mut out = Vec::new();
            for site in N3LayerSite::ALL {
                if let Some(p) = g.get(&(layer, site)) {
                    if !mode_t_live(p.layout.stmt) || u32::from(p.out.layer()) != layer {
                        continue;
                    }
                    if p.layer_emitted {
                        return no(
                            V4Site::Statement,
                            format!("{NAME_N3_DUTY_OPEN}: layer_lin_claims called twice (layer {layer} {site:?})"),
                        );
                    }
                    out.push((site, p.layout.clone(), p.out.clone(), p.leaf.group_mq()));
                }
            }
            Ok(out)
        })?;
    if entries.is_empty() {
        EMITTED.with(|slot| *slot.borrow_mut() = None);
        return Ok((Vec::new(), Vec::new(), 0));
    }

    let base = slot_base_checked(log_n).ok_or_else(|| Refused {
        site: V4Site::Statement,
        why: format!("{NAME_N3_SLOT}: log_n {log_n} has no layer mask slot"),
    })?;
    let stmt0 = entries[0].1.stmt;
    let mut claims: Vec<LinClaim> = Vec::new();
    let mut items: Vec<TieItem> = Vec::new();
    let mut rs_cells: BTreeSet<u64> = BTreeSet::new();
    let mut rs_block_cells: BTreeSet<(u64, u32)> = BTreeSet::new();
    let mut rs_pad_cell: Option<u64> = None;
    let mut to_discharge: Vec<(N3LayerSite, usize)> = Vec::new();
    let mut emitted_sites: Vec<N3LayerSite> = Vec::with_capacity(entries.len());

    for (site, layout, pend_out, group_mq) in entries {
        let (sink_layer, sink_mask, sink_kappa, sink_ag, want_mg) = match &pend_out {
            PendingOut::V1(out) => (out.sink.layer, out.sink.mask, out.sink.kappa, out.sink.a_g, MaskId::N3(M_G)),
            PendingOut::V2(out) => (out.sink.layer, out.sink.mask, out.sink.kappa_g, out.sink.a_g, MaskId::N3(M_G_V2)),
        };
        if u32::from(sink_layer) != layer {
            return no(V4Site::Input, N3Name::ModeTSink.name());
        }
        if sink_mask != want_mg {
            return no(V4Site::Input, N3Name::ModeTMask.name());
        }
        if layout.log_n != log_n {
            return no(
                V4Site::Statement,
                format!("{NAME_N3_SLOT}: layout log_n {} != {log_n}", layout.log_n),
            );
        }
        let sink_g = VERIFIED_SINK_G_MAP.with(|s| s.borrow_mut().remove(&(layer, site)));
        if let Some(sg) = &sink_g {
            if sg.layer != layer || layout.y_rho_term.is_some() {
                return no(V4Site::Input, NAME_S4_SINKG_EXTRA);
            }
        }
        let y_term = match (&layout.y_rho_term, &sink_g) {
            (Some(y), None) => Some(y.clone()),
            (None, Some(_)) => None,
            _ => {
                return Err(Refused {
                    site: V4Site::Statement,
                    why: crate::skel::full_n3::NAME_SINK_G_UNWIRED.to_string(),
                })
            }
        };
        if let Some(y) = &y_term {
            if y.oracle != ORACLE_CAST_Y {
                return no(
                    V4Site::Input,
                    format!(
                        "{}: Y_rho term oracle {} != ORACLE_CAST_Y ({ORACLE_CAST_Y})",
                        N3Name::ModeTSink.name(),
                        y.oracle
                    ),
                );
            }
        }

        let mg_group = match site {
            N3LayerSite::X3 => N3_MG_LAYER15_RS_GROUP,
            N3LayerSite::X2 => N3_V2_SITE1_MG_RS_GROUP,
        };
        let mg_rel = R_S_START + 4 * mg_group;
        let mg_term = layer_scalar_term_cv(base + mg_rel, sink_kappa)?;
        let site_claims_start = claims.len();
        match (y_term, &sink_g) {
            (Some(y_term), None) => claims.push(LinClaim {
                terms: vec![y_term, mg_term],
                value: to_cv_e(sink_ag)?,
            }),
            (None, Some(sg)) => {
                claims.push(msc_claim_to_cv(&sg.out.sigma_claim)?);
                claims.push(msc_claim_to_cv(&sg.out.y_rho_claim)?);
            }
            _ => unreachable!("checked above"),
        }
        items.push(TieItem { kind: TieKind::Scalar, cell: mg_rel });
        if let Some(sg) = &sink_g {
            items.push(TieItem { kind: TieKind::Scalar, cell: R_S_START + 4 * u64::from(sg.my_rs_group) });
            for j in 0..crate::fasr_next::t39b_wire::SINK_G_ROUNDS as u64 {
                items.push(TieItem {
                    kind: crate::resident::reduce::masked_port::round_tie_kind(2),
                    cell: crate::skel::mask_slot::R_B_START + crate::skel::mask_slot::ROUND_FRAME * (sg.rb_start + j),
                });
            }
        }

        let expected_layer_claims = if pend_out.is_v2() { N_O1_COLS_V2 + 3 } else { 14 };
        let mut site_discharged = 0usize;
        match &pend_out {
            PendingOut::V1(out) => {
                for (idx, c) in out.claims.iter().enumerate() {
                    if c.kind == ClaimKind::N3Link(K_XB0) {
                        continue;
                    }
                    let (lin, mut c_items) = translate_layer_mode_t_claim(&layout, out, base, c, group_mq)?;
                    claims.push(lin);
                    items.append(&mut c_items);
                    to_discharge.push((site, idx));
                    site_discharged += 1;
                }
            }
            PendingOut::V2(out) => {
                for (idx, c) in out.claims.iter().enumerate() {
                    if c.kind == ClaimKind::N3Link(K_XB0_V2) {
                        continue;
                    }
                    let (lin, mut c_items) = translate_layer_mode_t_v2_claim(
                        site,
                        &layout,
                        out,
                        base,
                        c,
                        &mut rs_block_cells,
                    )?;
                    claims.push(lin);
                    items.append(&mut c_items);
                    to_discharge.push((site, idx));
                    site_discharged += 1;
                }
            }
        }
        let n_sink = if sink_g.is_some() { 2 } else { 1 };
        let site_emitted = claims.len() - site_claims_start;
        if site_emitted != expected_layer_claims + n_sink || site_discharged != expected_layer_claims {
            return no(
                V4Site::Input,
                format!(
                    "{NAME_N3_SLOT}: expected {} layer claims ({expected_layer_claims} + SinkG) for {site:?}, got {site_emitted}",
                    expected_layer_claims + n_sink
                ),
            );
        }

        // Record exact R-S scalar cells for H1 ownership checks.
        if pend_out.is_v2() {
            match site {
                N3LayerSite::X3 => {
                    rs_cells.insert(base + R_S_START + 4 * N3_MG_LAYER15_RS_GROUP);
                    for g in 0..N3_V2_SITE0_RS_COUNT {
                        rs_cells.insert(base + R_S_START + 4 * (N3_V2_SITE0_RS_FIRST_VAL + g));
                    }
                }
                N3LayerSite::X2 => {
                    rs_cells.insert(base + R_S_START + 4 * N3_V2_SITE1_MG_RS_GROUP);
                    rs_cells.insert(base + R_S_START + 4 * N3_V2_SITE1_MZ_RS_GROUP);
                    for g in 0..(N_O1_COLS_V2 as u64) {
                        rs_cells.insert(base + R_S_START + 4 * (N3_V2_SITE1_MCOL_RS_FIRST + g));
                    }
                    rs_pad_cell = Some(base + R_S_START + 4 * N3_V2_SITE1_ALIGN_PAD_RS);
                }
            }
        } else {
            for g in 0..N3_OPTA_RS_COUNT {
                rs_cells.insert(base + R_S_START + 4 * (N3_OPTA_RS_FIRST + g));
            }
            if let Some(mq) = group_mq {
                for t in 0..NLEAF as u8 {
                    let Some(N3Home::LayerRs(q)) = mode_t::n3_home_of_mask(M_LEAF0 + t) else {
                        return no(V4Site::Statement, format!("{NAME_N3_SLOT}: M_LEAF[{t}] not LayerRs"));
                    };
                    rs_cells.remove(&(base + R_S_START + 4 * q));
                }
                for (q, _) in mq {
                    if !rs_cells.insert(base + R_S_START + 4 * u64::from(q)) {
                        return no(
                            V4Site::Statement,
                            format!("{NAME_N3_SLOT}: G_N3 child mask group {q} in the N3 band"),
                        );
                    }
                }
            }
        }
        if let Some(sg) = &sink_g {
            if !rs_cells.insert(base + R_S_START + 4 * u64::from(sg.my_rs_group)) {
                return no(
                    V4Site::Statement,
                    format!("{NAME_N3_SLOT}: SinkG m_y group {} in the N3 band", sg.my_rs_group),
                );
            }
        }
        emitted_sites.push(site);
    }

    let canon_claims = cv::verify::canonical_lin(&claims);
    let claim_bytes: BTreeSet<Vec<u8>> = canon_claims.iter().map(LinClaim::bytes).collect();
    EMITTED.with(|slot| {
        *slot.borrow_mut() = Some(EmittedLayerClaims {
            stmt: stmt0,
            layer,
            log_n,
            rs_cells,
            rs_block_cells,
            rs_pad_cell,
            claim_bytes,
        });
    });

    PENDING_MAP.with(|slot| {
        let mut g = slot.borrow_mut();
        for site in emitted_sites {
            if let Some(p) = g.get_mut(&(layer, site)) {
                p.layer_emitted = true;
            }
        }
    });
    for (site, idx) in to_discharge {
        mode_t::mark_site_claim_discharged(layer as u16, site as u8, idx)
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
    }

    let n_claims = claims.len();
    Ok((claims, items, n_claims))
}

/// CPU fixtures of the live Mode T binder (layer 15 note, SinkG chain proof), shared with the
/// prover replay hand-off test (`v4v::v6_handoff`).
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures {
    use super::*;
    use crate::fasr_next::head_masked::fixtures::Prng;
    use crate::fasr_next::n3_slot0::mode_t::{
        assemble, honest_witness, profile_codes, stmt_for, test_table, verify_layer15_n3_final, ModeTParams,
        N3FinalProof, ProveOpts,
    };
    use crate::skel::mask_slot::{MAIN15_DATA_END_RECORD, MAIN15_LOG_N_RECORD};
    use zkml_verifier::fasr_next::STMT_DEV_V6ZK;

    pub const BOUNDARY_ROOT: [u8; 32] = [8; 32];

    pub fn kat_fix(byte: u8) -> (mode_t::N3TFix, N3FinalProof) {
        let p = ModeTParams::toy(4);
        let tab = test_table(&p);
        let mut st = stmt_for(p, tab, BOUNDARY_ROOT);
        st.byte = byte;
        let codes = profile_codes(st.ns(), st.nd(), 0x39_01);
        let mut g = Prng(0x39_02);
        let w = honest_witness(&st, &codes, &mut g, false);
        let zeta = g.ext_n(st.ns());
        let fix = assemble(&st, &w, zeta, None, &ProveOpts::default());
        let proof = fix.cert.clone();
        (fix, proof)
    }

    pub fn sink_g_chain_proof(
        st: &crate::fasr_next::rld::SinkGStatement<E3>,
        ch: &mut crate::fasr_next::fs::Blake3Chain,
        tamper_round: Option<usize>,
    ) -> crate::fasr_next::t39b_wire::SinkGMaskedIpProof<E3> {
        use crate::fasr_next::fs::{absorb_ext, FsChain};
        use crate::fasr_next::t39b_wire::*;
        ch.absorb(TAG_T39B_SINKG_DOMAIN, &st.layer.to_le_bytes());
        absorb_ext(ch, TAG_T39B_SINKG_DOMAIN, &[st.lambda1, st.lambda2, st.a_g, st.kappa_g]);
        let mu_t = E3::from(7u64);
        absorb_ext(ch, TAG_T39B_SINKG_MU_T, &[mu_t]);
        let eps = <E3 as ChallengeField>::challenge(ch, TAG_T39B_SINKG_EPS);
        let mut cur = eps * st.a_g + mu_t;
        let half = (E3::one() + E3::one()).inverse().unwrap();
        let mut rounds = [[E3::zero(); 3]; SINK_G_ROUNDS];
        for j in 0..SINK_G_ROUNDS {
            let h0 = cur * half;
            let mut rd = [h0, cur - h0, E3::from(11u64 + j as u64)];
            if tamper_round == Some(j) {
                rd[1] = rd[1] + E3::one();
            }
            rounds[j] = rd;
            absorb_ext(ch, TAG_T39B_SINKG_ROUND, &rd);
            let r = <E3 as ChallengeField>::challenge(ch, TAG_T39B_SINKG_CH);
            cur = crate::fasr_next::field::interp_at(&rd, r).unwrap();
        }
        let y_g_hat = E3::from(13u64);
        absorb_ext(ch, TAG_T39B_SINKG_HAT, &[y_g_hat]);
        SinkGMaskedIpProof { mu_t, rounds, y_g_hat }
    }

    pub fn sink_chain() -> crate::fasr_next::fs::Blake3Chain {
        crate::fasr_next::fs::Blake3Chain::new(b"s4-wa-sinkg", 1, 3, &[0x39; 32])
    }

    pub fn note_toy_layer15(y_rho_term: Option<cv::verify::LinTerm>) -> crate::fasr_next::n3_slot0::mode_t::SinkG {
        let (fix, proof) = kat_fix(STMT_DEV_V6ZK);
        let mut tr = mode_t::n3_mode_t_chain(&fix.st, &fix.leaf);
        let out = verify_layer15_n3_final(&fix.st, &fix.leaf, Some(&proof), &mut tr)
            .expect("verify_layer15_n3_final")
            .expect("Some out at 0xF6 layer 15");
        let sink = out.sink.clone();
        let layout = N3Layer15Layout {
            stmt: STMT_DEV_V6ZK,
            log_n: MAIN15_LOG_N_RECORD,
            data_end: MAIN15_DATA_END_RECORD,
            ns: 12,
            y_rho_term,
        };
        note_layer15_out(layout, out, fix.leaf.clone()).expect("note_layer15_out");
        sink
    }

    pub fn sink_stmt(sink: &crate::fasr_next::n3_slot0::mode_t::SinkG, rb_start: u64, q_my: u32) -> crate::fasr_next::rld::SinkGStatement<E3> {
        crate::fasr_next::rld::SinkGStatement {
            layer: 15,
            log_n: MAIN15_LOG_N_RECORD,
            lambda1: sink.lambda1,
            lambda2: sink.lambda2,
            a_g: sink.a_g,
            kappa_g: sink.kappa,
            rb_start,
            mg_rs_group: N3_MG_LAYER15_RS_GROUP as u32,
            my_rs_group: q_my,
        }
    }

    /// Layer `L - 1` replay state as the verifier leaves it after the T39b epilogue: the toy Mode T
    /// note of layer 15 and its verified SinkG at the record plan homes (fresh thread state first).
    pub fn note_layer15_sink_g_verified() {
        note_layer15_sink_g_staged();
        verify_sink_g_live(15, &mut sink_chain()).expect("honest SinkG");
    }

    /// [`note_layer15_sink_g_verified`] up to the SinkG stage (not verified).
    pub fn note_layer15_sink_g_staged() {
        reset();
        mode_t::reset_verified();
        crate::resident::reduce::masked_port::p7_reset();
        let sink = note_toy_layer15(None);
        let (rb_start, my_rs_group) = record_sink_g_plan().expect("record plan");
        let proof = sink_g_chain_proof(&sink_stmt(&sink, rb_start, my_rs_group), &mut sink_chain(), None);
        stage_sink_g(StagedSinkG { layer: 15, proof, rb_start, my_rs_group }).expect("stage SinkG");
    }
}
