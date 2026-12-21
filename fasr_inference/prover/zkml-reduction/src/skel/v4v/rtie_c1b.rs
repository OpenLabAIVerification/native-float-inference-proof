use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use ark_ff::{One, Zero};

use super::{cv, Refused, V4Site, V4Verifier, ORACLE_BOUNDARY};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::ft::{rtie_group_point_and_tail, RtieHomePlan};
use crate::fasr_next::ft_stack::{RtieLevelClosing, RtieVerified};
use crate::goldilocks::Ext as E;
use crate::resident::reduce::masked_port as mp;
use crate::resident::reduce::masked_port::ClearPart;
use crate::skel::mask_slot::{
    oend_scal_cells, oex2_geo_at, HeadGeo, OendOwner, HEAD_CELLS, OEND_FRAME, OEND_V6_RTIE_CELLS,
    OEND_V6_RTIE_REL_FIRST, OEX2B_GAP_CELLS, OEX2V7_BAND_CELLS, OEX2V7_BIG_LO, OEX2V7_BIG_W,
    OEX2V7_BLINDS_PER_LIMB, OEX2V7_HOMES_HI, OEX2V7_HOMES_LO, OEX2V7_MAX_NT_HI, OEX2V7_MAX_NT_LO,
    OEX2V7_MAX_NW, OEX2V7_REL_BLINDS_FIRST, OEX2V7_REL_FIRST, OEX2V7_REL_HOMES_FIRST,
    OEX2V7_REL_SMALL_FIRST, OEX2V7_SMALL_LO, OEX2V7_SMALL_W, OEX2_BAND_CELLS, OEX2_BIG_CELLS,
    OEX2_GEO_LEGACY, OEX2_REL_FIRST, OEX2_SMALL_CELLS, Q_RTIE0, Q_RTIE_BLIND0,
};

/// Named refusal: only 1 of `{RangeTie, RangeMult}` left `CLEAR_AT_C1B` at `0xF5`.
pub const NAME_RTIE_PAIR: &str = "rtie: parts 9 and 11 must leave CLEAR_AT_C1B together";
/// Named refusal: oracle-6 root (`BR14` / `msc/root6`) was not bound before `alpha`.
pub const NAME_RTIE_NO_ROOT6: &str = "rtie: oracle-6 root not bound before alpha";
/// Named refusal: wire `RowscaleRange` variant does not match the statement arm.
pub const NAME_RTIE_ARM_WIRE: &str = "rtie: rowscale_range wire variant mismatches statement arm";
/// Named refusal: `O_end` binder reached without a verified RTIE proof on the masked arm.
pub const NAME_RTIE_OEND_MISSING: &str = "rtie: verified RTIE proof missing at O_end bind";
/// Named refusal: `O_end` read-map, blind-pair `NX-3`, or band completeness invariant violated.
pub const NAME_RTIE_READ_MAP: &str = "rtie: O_end read-map or band invariant violated";

/// CC-22 (`0xF7`) named refusal: row-scale mantissa `u` is even (must be odd in `[1, 2^34)`).
pub const NAME_RS_V7_EVEN_U: &str = "rs_v7: row-scale mantissa u is even (must be odd in [1, 2^34))";
/// CC-22 (`0xF7`) named refusal: row-scale mantissa `u >= 2^34` (35-bit overflow).
pub const NAME_RS_V7_OVERFLOW_35B: &str = "rs_v7: row-scale mantissa u >= 2^34 (35-bit overflow)";
/// CC-22 (`0xF7`) named refusal: `rowscale_recomb_claim` (`u - 2*lo - 2^18*hi = 1`) missing or mismatched.
pub const NAME_RS_V7_RECOMB_MISMATCH: &str = "rs_v7: row-scale recombination u - 2*lo - 2^18*hi != 1";

/// MSC seed instance id for side W round blocks (`OE-X2`).
pub const RTIE_INST_W: u32 = 0x2000;
/// MSC seed instance id for side T round blocks (`OE-X2`).
pub const RTIE_INST_T: u32 = 0x2001;

/// Disjoint `space = 0` MSC seed instance ids for `0xF7` CC-22 2-limb RTIE (`OE-X2V7`),
/// limb 0 = `lo` (`n_t = 17`), limb 1 = `hi` (`n_t = 16`). Disjoint from weights (`0..=1329`),
/// `head_a` (`1330..=1331`), `rtie` (`0x2000..=0x2001`), `head_ft` (`0x2002..=0x2007`), and
/// `head_live` (`0x3000..=0x3002`).
pub const RTIE_V7_INST_W: [u32; 2] = [0x2010, 0x2012];
pub const RTIE_V7_INST_T: [u32; 2] = [0x2011, 0x2013];
pub const RTIE_V7_INST_SCAL: [u32; 2] = [0x2014, 0x2015];

/// Blind group slot indices inside each `OE-X2V7` limb's 4-group blind band (`[c_W, c_T, d_W, d_T]`).
pub const RTIE_V7_BLIND_C_W: usize = 0;
pub const RTIE_V7_BLIND_C_T: usize = 1;
pub const RTIE_V7_BLIND_D_W: usize = 2;
pub const RTIE_V7_BLIND_D_T: usize = 3;

/// Verified pair of raw-limb RTIE instances + verifier recombination challenge `r_recomb` at `0xF7`.
#[derive(Clone, Debug)]
pub struct RtieV7Verified {
    pub lo: RtieVerified<E>,
    pub hi: RtieVerified<E>,
    pub r_recomb: Vec<E>,
}

/// Unified `O_end` scalar group indices for the 4 RTIE blinds (`q = 1405..=1408`).
pub const Q_RTIE_C_W: u64 = Q_RTIE_BLIND0;
pub const Q_RTIE_C_T: u64 = Q_RTIE_BLIND0 + 1;
pub const Q_RTIE_D_W: u64 = Q_RTIE_BLIND0 + 2;
pub const Q_RTIE_D_T: u64 = Q_RTIE_BLIND0 + 3;

/// Upper bound of the head frame in rounds (`HEAD_CELLS / 16 = 39`), matching `rsl_c1b`.
pub const HEAD_END_MAX: u64 = HEAD_CELLS / OEND_FRAME;

thread_local! {
    /// Verified RTIE record from `verify_rowscale_range_arm`, consumed once by `bind_oend("rtie")`.
    static VERIFIED: RefCell<Option<RtieVerified<E>>> = const { RefCell::new(None) };
    /// Plan bound by `bind_oend("rtie")`, checked by `bind_oend("rtie_blind")` and `check_all`.
    static BOUND_PLAN: RefCell<Option<RtieHomePlan>> = const { RefCell::new(None) };
    /// Verified CC-22 2-limb RTIE record at `0xF7`, consumed once by `bind_oend("rtie")`.
    static VERIFIED_V7: RefCell<Option<RtieV7Verified>> = const { RefCell::new(None) };
    /// Bound `0xF7` plans + `r_recomb`, checked by `bind_oend("rtie_blind")` and `check_all`.
    static BOUND_V7: RefCell<Option<([RtieHomePlan; 2], Vec<E>)>> = const { RefCell::new(None) };
}

fn st(why: impl Into<String>) -> Refused {
    Refused { site: V4Site::Statement, why: why.into() }
}

fn to_gf(x: E) -> Result<cv::gf::E, Refused> {
    let mut b = vec![0u8; 8 * E::DEGREE];
    x.write_le(&mut b);
    cv::gf::E::from_bytes(&b).ok_or_else(|| st("rtie: version 4 requires GF(p^3)"))
}

/// Pair invariant: at `0xF5`, `RangeTie` (Part 9) and `RangeMult` (Part 11) must be either
/// both listed or both off `CLEAR_AT_C1B`. Mixed states are refused by `NAME_RTIE_PAIR`.
pub fn check_rtie_pair(stmt: u8) -> Result<(), &'static str> {
    if zkml_verifier::fasr_next::is_c1b(stmt)
        && mp::c1b_listed_at(stmt, ClearPart::RangeTie) != mp::c1b_listed_at(stmt, ClearPart::RangeMult)
    {
        return Err(NAME_RTIE_PAIR);
    }
    Ok(())
}

/// True iff the masked RTIE arm (Parts 9 & 11) is active at statement byte `stmt`:
/// `0xF5` when both `RangeTie` and `RangeMult` are off `CLEAR_AT_C1B`, exact `0xF6` (single-limb),
/// and exact `0xF7` (2-limb CC-22). Inert (`false`) at `0x04`, `0xF4`, and every other byte.
pub fn rtie_masked_at(stmt: u8) -> bool {
    zkml_verifier::fasr_next::c1b_family(stmt)
        && !mp::c1b_listed_at(stmt, ClearPart::RangeTie)
        && !mp::c1b_listed_at(stmt, ClearPart::RangeMult)
}

/// True iff the single-limb odd-affine RTIE arm is active (`0xF5` off list and exact `0xF6`;
/// `false` at `0xF7` which uses 2-limb raw-limb RTIE via [`rtie_2limb_at`]).
pub fn rtie_single_masked_at(stmt: u8) -> bool {
    rtie_masked_at(stmt) && !zkml_verifier::fasr_next::is_v7zk(stmt)
}

/// True iff the CC-22 2-limb 34-bit raw-limb RTIE arm is active (exact `0xF7` only).
pub fn rtie_2limb_at(stmt: u8) -> bool {
    zkml_verifier::fasr_next::is_v7zk(stmt)
}

/// [`rtie_masked_at`] at the active statement byte (`active_oend_stmt_byte()`).
pub fn rtie_masked_now() -> bool {
    rtie_masked_at(crate::skel::mask_slot::active_oend_stmt_byte())
}

/// Reset thread-local RTIE verifier state at the start and end of a proof.
pub fn reset() {
    VERIFIED.with(|v| *v.borrow_mut() = None);
    BOUND_PLAN.with(|p| *p.borrow_mut() = None);
    VERIFIED_V7.with(|v| *v.borrow_mut() = None);
    BOUND_V7.with(|p| *p.borrow_mut() = None);
    head_ft::reset();
}

/// Record the verified RTIE result of this proof for `bind_oend`. Refuses a duplicate record.
pub fn record(rv: RtieVerified<E>) -> Result<(), &'static str> {
    VERIFIED.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.is_some() {
            return Err(NAME_RTIE_OEND_MISSING);
        }
        *g = Some(rv);
        Ok(())
    })
}

/// Consume the pending verified RTIE result, if any.
pub fn take() -> Option<RtieVerified<E>> {
    VERIFIED.with(|slot| slot.borrow_mut().take())
}

/// True iff a verified RTIE record is currently pending.
pub fn has_pending() -> bool {
    VERIFIED.with(|slot| slot.borrow().is_some())
}

/// Record the verified `0xF7` CC-22 2-limb RTIE result for `bind_oend`. Refuses a duplicate record.
pub fn record_v7(rv: RtieV7Verified) -> Result<(), &'static str> {
    VERIFIED_V7.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.is_some() {
            return Err(NAME_RTIE_OEND_MISSING);
        }
        *g = Some(rv);
        Ok(())
    })
}

/// Consume the pending verified `0xF7` CC-22 2-limb RTIE result, if any.
pub fn take_v7() -> Option<RtieV7Verified> {
    VERIFIED_V7.with(|slot| slot.borrow_mut().take())
}

/// True iff a verified `0xF7` CC-22 2-limb RTIE record is currently pending.
pub fn has_pending_v7() -> bool {
    VERIFIED_V7.with(|slot| slot.borrow().is_some())
}

/// Wire-order degree table for one RTIE side of depth `depth`:
/// Ragged A (`4`), Ragged B (`4`), then for each deep level `idx = 0..depth`:
/// `idx` regular rounds (`3`) followed by the last round (`4`).
pub fn rtie_degrees(depth: usize) -> Vec<usize> {
    let mut degs = Vec::with_capacity(2 + depth * (depth + 1) / 2);
    degs.push(4);
    degs.push(4);
    for idx in 0..depth {
        for _ in 0..idx {
            degs.push(3);
        }
        degs.push(4);
    }
    degs
}

pub fn rtie_block_cell_big(geo: &HeadGeo, n_w: usize, side_t: bool, level_idx: usize) -> Result<u64, &'static str> {
    rtie_block_cell_big_in(OEX2_GEO_LEGACY, geo, n_w, side_t, level_idx)
}

pub fn rtie_block_cell_big_at(
    stmt: u8,
    geo: &HeadGeo,
    n_w: usize,
    side_t: bool,
    level_idx: usize,
) -> Result<u64, &'static str> {
    rtie_block_cell_big_in(oex2_geo_at(stmt), geo, n_w, side_t, level_idx)
}

fn rtie_block_cell_big_in(
    g: crate::skel::mask_slot::Oex2Geo,
    geo: &HeadGeo,
    n_w: usize,
    side_t: bool,
    level_idx: usize,
) -> Result<u64, &'static str> {
    let idx = if side_t { (2 + n_w) + level_idx } else { level_idx };
    if idx as u64 >= g.big_blocks {
        return Err(NAME_RTIE_READ_MAP);
    }
    Ok(geo.base + g.rel_first + OEX2_BIG_CELLS * idx as u64)
}

pub fn rtie_block_cell_small(
    geo: &HeadGeo,
    n_w: usize,
    side_t: bool,
    deep_idx: usize,
    round_i: usize,
) -> Result<u64, &'static str> {
    rtie_block_cell_small_in(OEX2_GEO_LEGACY, geo, n_w, side_t, deep_idx, round_i)
}

pub fn rtie_block_cell_small_at(
    stmt: u8,
    geo: &HeadGeo,
    n_w: usize,
    side_t: bool,
    deep_idx: usize,
    round_i: usize,
) -> Result<u64, &'static str> {
    rtie_block_cell_small_in(oex2_geo_at(stmt), geo, n_w, side_t, deep_idx, round_i)
}

fn rtie_block_cell_small_in(
    g: crate::skel::mask_slot::Oex2Geo,
    geo: &HeadGeo,
    n_w: usize,
    side_t: bool,
    deep_idx: usize,
    round_i: usize,
) -> Result<u64, &'static str> {
    if deep_idx == 0 || round_i >= deep_idx {
        return Err(NAME_RTIE_READ_MAP);
    }
    let base_t = n_w * n_w.saturating_sub(1) / 2;
    let s = (if side_t { base_t } else { 0 }) + deep_idx * (deep_idx - 1) / 2 + round_i;
    if s as u64 >= g.small_blocks {
        return Err(NAME_RTIE_READ_MAP);
    }
    Ok(geo.base + g.rel_small_first() + OEX2_SMALL_CELLS * s as u64)
}

/// Row-scale witness column depth `n_w` for proof shape `(1, seq, layers)`.
pub fn rowscale_n_w(seq: u32, layers: u32) -> Result<usize, &'static str> {
    if !seq.is_power_of_two() {
        return Err(NAME_RTIE_READ_MAP);
    }
    let pad = cv::v4::n_pad_vars_rowscale((1, seq, layers)).ok_or(NAME_RTIE_READ_MAP)? as usize;
    Ok(seq.trailing_zeros() as usize + crate::committed_rowscale::n_slot_vars(layers as usize) + pad)
}

/// Build all `13 + n_w + n_t` (`50` at `1x4096x16`) `O_end` linear claims for a verified
/// single-limb RTIE proof on oracle 6 (`0xF5` / `0xF6`). Refuses `0xF7` (use [`build_rtie_v7_oend_claims`]).
pub fn build_rtie_oend_claims(
    geo: &HeadGeo,
    stmt: u8,
    shape: (u32, u32, u32),
    rv: &RtieVerified<E>,
) -> Result<Vec<cv::LinClaim>, Refused> {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(st(NAME_RTIE_ARM_WIRE));
    }
    let (batch, seq, layers) = shape;
    if batch != 1 {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: batch {batch} != 1")));
    }
    let n_w = rv.plan.n_w;
    let n_t = rv.plan.n_t;
    let want_nw = rowscale_n_w(seq, layers).map_err(st)?;

    let want_nt = crate::committed_rowscale::range_table_vars_at(stmt);
    if n_w != want_nw || n_t != want_nt {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: plan ({n_w},{n_t}) != shape ({want_nw},{want_nt})")));
    }
    if rv.cb_w.len() != 2 + n_w || rv.cb_t.len() != 2 + n_t {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: cb lengths ({},{})", rv.cb_w.len(), rv.cb_t.len())));
    }

    let ([z1, z2], tail) = rtie_group_point_and_tail::<E>().map_err(st)?;
    let z1_g = to_gf(z1)?;
    let z2_g = to_gf(z2)?;

    if rv.plan.v6 != zkml_verifier::fasr_next::is_v6_exact(stmt) {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: plan band does not match statement byte {stmt:#04x}")));
    }

    let home_term = |q: u64, coef: E| -> Result<cv::LinTerm, Refused> {
        let cell = geo.scal_cell_at(stmt, HEAD_END_MAX, q, 0).map_err(st)?;
        Ok(cv::LinTerm {
            oracle: ORACLE_BOUNDARY,
            offset: cell,
            log_size: 2,
            point: vec![z1_g, z2_g],
            coef: to_gf(coef * tail)?,
        })
    };

    let round_block_cv = |g: E, d: usize, at: u64| -> Result<Vec<cv::LinTerm>, Refused> {
        let raw = mp::round_block_oend(g, d, at).map_err(st)?;
        raw.into_iter()
            .map(|t| {
                Ok(cv::LinTerm {
                    oracle: t.oracle,
                    offset: t.offset,
                    log_size: t.log_size,
                    point: t.point.into_iter().map(to_gf).collect::<Result<Vec<_>, _>>()?,
                    coef: to_gf(t.coef)?,
                })
            })
            .collect()
    };

    // Ragged A has 0 off_terms and 1 32-cell block: split bit 4 (`p[4]`) into 2 aligned
    // 16-cell half-blocks (`log_size = 4`) so every claim has >= 2 terms (`LinFewTerms`).
    let split_big_block_cv = |g: E, at: u64| -> Result<Vec<cv::LinTerm>, Refused> {
        let raw = mp::round_block_oend(g, 4, at).map_err(st)?;
        let mut out = Vec::with_capacity(raw.len() * 2);
        for t in raw {
            if t.log_size != 5 || t.point.len() != 5 {
                return Err(st(format!("{NAME_RTIE_READ_MAP}: unexpected big-block shape")));
            }
            let p4 = t.point[4];
            let p_lo: Vec<cv::gf::E> = t.point[..4].iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
            out.push(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: at,
                log_size: 4,
                point: p_lo.clone(),
                coef: to_gf(t.coef * (E::one() - p4))?,
            });
            out.push(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: at + 16,
                log_size: 4,
                point: p_lo,
                coef: to_gf(t.coef * p4)?,
            });
        }
        Ok(out)
    };

    let mut claims = Vec::with_capacity(13 + n_w + n_t);

    // 1. L_tieQ: eq0_W * u~(zeta_leaf_W) + H(q_last_W[1], ...) + H(q_last_W[3], ...) = rhs.
    // rowscale_claim(shape, zeta_w, 0) gives terms for u~(zeta_w) - c0 and value = -c0.
    {
        let zeta_w_gf: Vec<cv::gf::E> = rv.l_tie_q.zeta_leaf.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
        let rc = cv::v4::rowscale_claim(shape, &zeta_w_gf, cv::gf::E::ZERO)?;
        let eq0_g = to_gf(rv.l_tie_q.col_coef)?;
        let mut terms: Vec<cv::LinTerm> = rc
            .terms
            .into_iter()
            .map(|mut t| {
                t.coef = t.coef * eq0_g;
                t
            })
            .collect();
        for ht in &rv.l_tie_q.terms {
            terms.push(home_term(ht.q, ht.coef)?);
        }
        // rhs - eq0_W * c0 = rhs + eq0_W * (-c0) = rhs + eq0_W * rc.value.
        let value = to_gf(rv.l_tie_q.rhs)? + eq0_g * rc.value;
        claims.push(cv::LinClaim { terms, value });
    }

    // 2. L_tieP: H(q_last_W[0], ...) + H(q_last_W[2], ...) = a_W - eq0_W.
    {
        let terms = rv.l_tie_p.terms.iter().map(|ht| home_term(ht.q, ht.coef)).collect::<Result<Vec<_>, _>>()?;
        claims.push(cv::LinClaim { terms, value: to_gf(rv.l_tie_p.rhs)? });
    }

    // 3. L_T: eq0_T * M(zeta_leaf_T) + H(q_last_T[0], ...) + H(q_last_T[2], ...) = a_T.
    {
        let table = cv::v4::boundary_slot_table_at(seq, layers, stmt).ok_or_else(|| st("rtie: no boundary slot table"))?;
        let slot = table
            .iter()
            .find(|s| s.name == "rowscale_mult")
            .ok_or_else(|| st("rtie: no rowscale_mult slot"))?;
        if slot.log_size as usize != rv.l_t.zeta_leaf.len() {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: rowscale_mult log_size {} != {}",
                slot.log_size,
                rv.l_t.zeta_leaf.len()
            )));
        }
        let zeta_t_gf: Vec<cv::gf::E> = rv.l_t.zeta_leaf.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
        let mut terms = vec![cv::LinTerm {
            oracle: ORACLE_BOUNDARY,
            offset: slot.offset,
            log_size: slot.log_size,
            point: zeta_t_gf,
            coef: to_gf(rv.l_t.col_coef)?,
        }];
        for ht in &rv.l_t.terms {
            terms.push(home_term(ht.q, ht.coef)?);
        }
        claims.push(cv::LinClaim { terms, value: to_gf(rv.l_t.rhs)? });
    }

    // 4. L_TQ: H(q_last_T[1], ...) + H(q_last_T[3], ...) = b_T - (eq0_T * (alpha - id_T) + eq1_T).
    {
        let terms = rv.l_tq.terms.iter().map(|ht| home_term(ht.q, ht.coef)).collect::<Result<Vec<_>, _>>()?;
        claims.push(cv::LinClaim { terms, value: to_gf(rv.l_tq.rhs)? });
    }

    // 5. L_CB for W (2 + n_w levels) and T (2 + n_t levels).
    let mut push_cb = |side_t: bool, cb_list: &[RtieLevelClosing<E>]| -> Result<(), Refused> {
        for (lv_idx, lv) in cb_list.iter().enumerate() {
            let mut terms = Vec::new();
            for ht in &lv.off_terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            if lv_idx == 0 {
                if lv.point.len() != 1 || !lv.off_terms.is_empty() {
                    return Err(st(format!("{NAME_RTIE_READ_MAP}: ragged A shape")));
                }
                let at = rtie_block_cell_big_at(stmt, geo, n_w, side_t, 0).map_err(st)?;
                terms.extend(split_big_block_cv(lv.point[0], at)?);
            } else if lv_idx == 1 {
                if lv.point.len() != 1 {
                    return Err(st(format!("{NAME_RTIE_READ_MAP}: ragged B shape")));
                }
                let at = rtie_block_cell_big_at(stmt, geo, n_w, side_t, 1).map_err(st)?;
                terms.extend(round_block_cv(lv.point[0], 4, at)?);
            } else {
                let deep_idx = lv_idx - 2;
                let j = deep_idx + 1;
                if lv.point.len() != j {
                    return Err(st(format!("{NAME_RTIE_READ_MAP}: deep {deep_idx} point len")));
                }
                for i in 0..deep_idx {
                    let at = rtie_block_cell_small_at(stmt, geo, n_w, side_t, deep_idx, i).map_err(st)?;
                    terms.extend(round_block_cv(lv.point[i], 3, at)?);
                }
                let at_last = rtie_block_cell_big_at(stmt, geo, n_w, side_t, 2 + deep_idx).map_err(st)?;
                terms.extend(round_block_cv(lv.point[j - 1], 4, at_last)?);
            }
            claims.push(cv::LinClaim { terms, value: to_gf(lv.sigma)? });
        }
        Ok(())
    };
    push_cb(false, &rv.cb_w)?;
    push_cb(true, &rv.cb_t)?;

    // 6. 4 blind ties: d_W (1407), c_W (1405), d_T (1408), c_T (1406).
    for (q_blind, bt) in [
        (Q_RTIE_D_W, &rv.blind_w_d),
        (Q_RTIE_C_W, &rv.blind_w_c),
        (Q_RTIE_D_T, &rv.blind_t_d),
        (Q_RTIE_C_T, &rv.blind_t_c),
    ] {
        let terms = vec![home_term(q_blind, bt.blind_coef)?, home_term(bt.home.q, bt.home.coef)?];
        claims.push(cv::LinClaim { terms, value: to_gf(bt.rhs)? });
    }

    // 7. L_R7: c_W - c_T = 0.
    claims.push(cv::LinClaim {
        terms: vec![home_term(Q_RTIE_C_W, E::one())?, home_term(Q_RTIE_C_T, -E::one())?],
        value: to_gf(E::zero())?,
    });

    Ok(claims)
}

fn overlaps(offset: u64, log_size: u32, lo: u64, hi: u64) -> bool {
    offset < hi && offset.saturating_add(1u64 << log_size.min(63)) > lo
}

/// Full `NAME_RTIE_READ_MAP` + `NX-3` blind-pair read-map check over `lin` claims and
/// `boundary` point claims (oracle 6):
/// - Every active home in `plan` (`q in 1223..=1382`) is read exact 1 time (`log_size = 2`);
///   unused homes in `1223..=1382` are read 0 times.
/// - `rtie_blind` (`q = 1405..=1408`, `NX-3`): `c_W` and `c_T` are read exact 2 times each
///   (blind tie + the exact `L_R7: c_W - c_T = 0` claim); `d_W` and `d_T` exact 1 time each.
/// - `OE-X2` active big/small blocks are touched by exact 1 claim each (Ragged A split into two
///   `log_size = 4` halves inside 1 claim; other big blocks `log_size = 5`; small `log_size = 4`);
///   unused `OE-X2` blocks and the 32-cell `OE-X2B` gap are touched 0 times.
/// - No boundary point claim overlaps `rowscale_mult` (`L_T` replaces `Site::RowscaleMult`).
pub fn check_read_map(
    geo: &HeadGeo,
    stmt: u8,
    shape: (u32, u32, u32),
    plan: RtieHomePlan,
    lin: &[cv::LinClaim],
    boundary_pts: &[(u64, u32)],
) -> Result<(), Refused> {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(st(NAME_RTIE_ARM_WIRE));
    }
    let cell_of = |q: u64| geo.scal_cell_at(stmt, HEAD_END_MAX, q, 0).map_err(st);

    if plan.v6 != zkml_verifier::fasr_next::is_v6_exact(stmt) {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: plan band does not match statement byte {stmt:#04x}")));
    }

    // 1. `rtie` home band: [1223..=1382] (160 groups) at 0x04/0xF4/0xF5, [1553..=1720] (168) at 0xF6.
    let (q_band_lo, q_band_hi) = plan.band();
    let rtie_lo = cell_of(q_band_lo)?;
    let rtie_hi = cell_of(q_band_hi)? + 4;
    let mut home_reads: BTreeMap<u64, (u64, usize)> = BTreeMap::new();
    let w_len = 6 + 4 * plan.n_w;
    let t_len = 6 + 4 * plan.n_t;
    for q in plan.q_w0..plan.q_w0 + w_len as u64 {
        home_reads.insert(cell_of(q)?, (q, 0));
    }
    for q in plan.q_t0..plan.q_t0 + t_len as u64 {
        home_reads.insert(cell_of(q)?, (q, 0));
    }

    let dead_scal = if plan.v6 {
        Some((cell_of(Q_RTIE0)?, cell_of(Q_RTIE0 + 159)? + 4))
    } else {
        None
    };
    let dead_oex2 = if plan.v6 {
        Some((geo.base + OEX2_REL_FIRST, geo.base + OEX2_REL_FIRST + OEX2_BAND_CELLS + OEX2B_GAP_CELLS))
    } else {
        None
    };

    // 2. 4-group `rtie_blind` band [1405..=1408] (NX-3).
    let cw_cell = cell_of(Q_RTIE_C_W)?;
    let ct_cell = cell_of(Q_RTIE_C_T)?;
    let dw_cell = cell_of(Q_RTIE_D_W)?;
    let dt_cell = cell_of(Q_RTIE_D_T)?;
    let blind_lo = cw_cell;
    let blind_hi = dt_cell + 4;
    let mut blind_reads: BTreeMap<u64, usize> =
        [(cw_cell, 0), (ct_cell, 0), (dw_cell, 0), (dt_cell, 0)].into_iter().collect();

    // 3. OE-X2 round-block band + 32-cell OE-X2B gap.
    let g2 = oex2_geo_at(stmt);
    let oex2_lo = geo.base + g2.rel_first;
    let oex2_hi = oex2_lo + g2.band_cells();
    let gap_lo = oex2_hi;
    let gap_hi = gap_lo + OEX2B_GAP_CELLS;

    let n_w = plan.n_w;
    let n_t = plan.n_t;
    let rag_a_w = rtie_block_cell_big_at(stmt, geo, n_w, false, 0).map_err(st)?;
    let rag_a_t = rtie_block_cell_big_at(stmt, geo, n_w, true, 0).map_err(st)?;
    let mut active_big: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
    for lv in 0..(2 + n_w) {
        active_big.insert(rtie_block_cell_big_at(stmt, geo, n_w, false, lv).map_err(st)?, BTreeSet::new());
    }
    for lv in 0..(2 + n_t) {
        active_big.insert(rtie_block_cell_big_at(stmt, geo, n_w, true, lv).map_err(st)?, BTreeSet::new());
    }
    let mut active_small: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
    for (side_t, depth) in [(false, n_w), (true, n_t)] {
        for deep_idx in 1..depth {
            for round_i in 0..deep_idx {
                active_small
                    .insert(rtie_block_cell_small_at(stmt, geo, n_w, side_t, deep_idx, round_i).map_err(st)?, BTreeSet::new());
            }
        }
    }
    let mut rag_a_halves: BTreeMap<u64, (bool, bool)> =
        [(rag_a_w, (false, false)), (rag_a_t, (false, false))].into_iter().collect();

    // 4. `rowscale_mult` slot must have 0 boundary point claims (L_T replaces Site::RowscaleMult).
    let table = cv::v4::boundary_slot_table_at(shape.1, shape.2, stmt).ok_or_else(|| st("rtie: no boundary slot table"))?;
    let rm_slot = table.iter().find(|s| s.name == "rowscale_mult").ok_or_else(|| st("rtie: no rowscale_mult slot"))?;
    let rm_lo = rm_slot.offset;
    let rm_hi = rm_slot.offset + (1u64 << rm_slot.log_size);

    for &(off, ls) in boundary_pts {
        if dead_scal.is_some_and(|(lo, hi)| overlaps(off, ls, lo, hi))
            || dead_oex2.is_some_and(|(lo, hi)| overlaps(off, ls, lo, hi))
        {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: boundary point claim (offset {off}, log_size {ls}) touches the dead 0xF5 RTIE band"
            )));
        }
        if overlaps(off, ls, rtie_lo, rtie_hi)
            || overlaps(off, ls, blind_lo, blind_hi)
            || overlaps(off, ls, oex2_lo, gap_hi)
            || overlaps(off, ls, rm_lo, rm_hi)
        {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: boundary point claim (offset {off}, log_size {ls}) touches RTIE band"
            )));
        }
    }

    // NX-3: verify exact L_R7 claim (`c_W - c_T = 0`) is present once.
    let ([z1, z2], tail) = rtie_group_point_and_tail::<E>().map_err(st)?;
    let z_pt = vec![to_gf(z1)?, to_gf(z2)?];
    let pos_tail = to_gf(tail)?;
    let neg_tail = to_gf(-tail)?;
    let zero_gf = to_gf(E::zero())?;
    let mut lr7_count = 0usize;

    for (ci, cl) in lin.iter().enumerate() {
        if cl.terms.len() == 2 && cl.value == zero_gf {
            let is_cw = |t: &cv::LinTerm, coef: cv::gf::E| {
                t.oracle == ORACLE_BOUNDARY && t.offset == cw_cell && t.log_size == 2 && t.point == z_pt && t.coef == coef
            };
            let is_ct = |t: &cv::LinTerm, coef: cv::gf::E| {
                t.oracle == ORACLE_BOUNDARY && t.offset == ct_cell && t.log_size == 2 && t.point == z_pt && t.coef == coef
            };
            let (a, b) = (&cl.terms[0], &cl.terms[1]);
            if (is_cw(a, pos_tail) && is_ct(b, neg_tail))
                || (is_ct(a, neg_tail) && is_cw(b, pos_tail))
                || (is_cw(a, neg_tail) && is_ct(b, pos_tail))
                || (is_ct(a, pos_tail) && is_cw(b, neg_tail))
            {
                lr7_count += 1;
            }
        }

        for t in &cl.terms {
            if t.oracle != ORACLE_BOUNDARY {
                continue;
            }
            if dead_scal.is_some_and(|(lo, hi)| overlaps(t.offset, t.log_size, lo, hi))
                || dead_oex2.is_some_and(|(lo, hi)| overlaps(t.offset, t.log_size, lo, hi))
            {
                return Err(st(format!(
                    "{NAME_RTIE_READ_MAP}: term touches the dead 0xF5 RTIE band (offset {}, log_size {})",
                    t.offset, t.log_size
                )));
            }
            if overlaps(t.offset, t.log_size, rtie_lo, rtie_hi) {
                match home_reads.get_mut(&t.offset) {
                    Some(entry) if t.log_size == 2 => entry.1 += 1,
                    _ => {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: invalid term on rtie home band (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                }
            }
            if overlaps(t.offset, t.log_size, blind_lo, blind_hi) {
                match blind_reads.get_mut(&t.offset) {
                    Some(cnt) if t.log_size == 2 => *cnt += 1,
                    _ => {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: invalid term on rtie_blind band (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                }
            }
            if overlaps(t.offset, t.log_size, gap_lo, gap_hi) {
                return Err(st(format!(
                    "{NAME_RTIE_READ_MAP}: term touches OE-X2B gap (offset {}, log_size {})",
                    t.offset, t.log_size
                )));
            }
            if overlaps(t.offset, t.log_size, oex2_lo, oex2_hi) {
                let small_lo = geo.base + g2.rel_small_first();
                if t.offset < small_lo {
                    let blk = oex2_lo + ((t.offset - oex2_lo) / OEX2_BIG_CELLS) * OEX2_BIG_CELLS;
                    let is_raga = blk == rag_a_w || blk == rag_a_t;
                    if is_raga {
                        if t.log_size != 4 || (t.offset != blk && t.offset != blk + 16) {
                            return Err(st(format!(
                                "{NAME_RTIE_READ_MAP}: malformed ragged-A half-block (offset {}, log_size {})",
                                t.offset, t.log_size
                            )));
                        }
                        let halves = rag_a_halves.get_mut(&blk).expect("rag_a key");
                        if t.offset == blk {
                            halves.0 = true;
                        } else {
                            halves.1 = true;
                        }
                    } else if t.offset != blk || t.log_size != 5 {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: malformed OE-X2 big block (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                    match active_big.get_mut(&blk) {
                        Some(set) => {
                            set.insert(ci);
                        }
                        None => {
                            return Err(st(format!(
                                "{NAME_RTIE_READ_MAP}: read on unused OE-X2 big block {blk}"
                            )));
                        }
                    }
                } else {
                    if t.log_size != 4 || (t.offset - small_lo) % OEX2_SMALL_CELLS != 0 {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: malformed OE-X2 small block (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                    match active_small.get_mut(&t.offset) {
                        Some(set) => {
                            set.insert(ci);
                        }
                        None => {
                            return Err(st(format!(
                                "{NAME_RTIE_READ_MAP}: read on unused OE-X2 small block {}",
                                t.offset
                            )));
                        }
                    }
                }
            }
        }
    }

    // Verify counts.
    if let Some((cell, (q, n))) = home_reads.iter().find(|(_, (_, n))| *n != 1) {
        return Err(st(format!(
            "{NAME_RTIE_READ_MAP}: home q={q} (cell {cell}) read {n} times, want 1"
        )));
    }
    if lr7_count != 1 {
        return Err(st(format!(
            "{NAME_RTIE_READ_MAP}: NX-3 L_R7 count {lr7_count}, want 1"
        )));
    }
    for (label, cell, want) in [
        ("c_W", cw_cell, 2usize),
        ("c_T", ct_cell, 2usize),
        ("d_W", dw_cell, 1usize),
        ("d_T", dt_cell, 1usize),
    ] {
        let got = blind_reads[&cell];
        if got != want {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: NX-3 blind {label} (cell {cell}) read {got} times, want {want}"
            )));
        }
    }
    for (blk, (h0, h1)) in &rag_a_halves {
        if !(*h0 && *h1) {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: ragged-A block {blk} missing split half ({h0},{h1})"
            )));
        }
    }
    if let Some((blk, set)) = active_big.iter().find(|(_, s)| s.len() != 1) {
        return Err(st(format!(
            "{NAME_RTIE_READ_MAP}: OE-X2 big block {blk} touched by {} claims, want 1",
            set.len()
        )));
    }
    if let Some((blk, set)) = active_small.iter().find(|(_, s)| s.len() != 1) {
        return Err(st(format!(
            "{NAME_RTIE_READ_MAP}: OE-X2 small block {blk} touched by {} claims, want 1",
            set.len()
        )));
    }

    Ok(())
}

/// Absolute oracle-6 cell of an `OE-X2V7` big (32-cell, degree-4) block for CC-22 limb `k`
/// (`0 = lo`, `1 = hi`).
pub fn rtie_v7_block_cell_big(
    geo: &HeadGeo,
    k: usize,
    side_t: bool,
    level_idx: usize,
) -> Result<u64, &'static str> {
    if k >= 2 {
        return Err(NAME_RTIE_READ_MAP);
    }
    let max_nt = if k == 0 { OEX2V7_MAX_NT_LO } else { OEX2V7_MAX_NT_HI };
    let slot_in_limb = if side_t {
        if level_idx >= 2 + max_nt {
            return Err(NAME_RTIE_READ_MAP);
        }
        OEX2V7_BIG_W + level_idx as u64
    } else {
        if level_idx >= 2 + OEX2V7_MAX_NW {
            return Err(NAME_RTIE_READ_MAP);
        }
        level_idx as u64
    };
    let limb_base = if k == 0 { 0 } else { OEX2V7_BIG_LO };
    Ok(geo.base + OEX2V7_REL_FIRST + OEX2_BIG_CELLS * (limb_base + slot_in_limb))
}

/// Absolute oracle-6 cell of an `OE-X2V7` small (16-cell, degree-3) block for CC-22 limb `k`
/// (`0 = lo`, `1 = hi`).
pub fn rtie_v7_block_cell_small(
    geo: &HeadGeo,
    k: usize,
    side_t: bool,
    deep_idx: usize,
    round_i: usize,
) -> Result<u64, &'static str> {
    if k >= 2 || deep_idx == 0 || round_i >= deep_idx {
        return Err(NAME_RTIE_READ_MAP);
    }
    let max_nt = if k == 0 { OEX2V7_MAX_NT_LO } else { OEX2V7_MAX_NT_HI };
    let tri = (deep_idx * (deep_idx - 1) / 2 + round_i) as u64;
    let slot_in_limb = if side_t {
        if deep_idx >= max_nt {
            return Err(NAME_RTIE_READ_MAP);
        }
        OEX2V7_SMALL_W + tri
    } else {
        if deep_idx >= OEX2V7_MAX_NW {
            return Err(NAME_RTIE_READ_MAP);
        }
        tri
    };
    let limb_base = if k == 0 { 0 } else { OEX2V7_SMALL_LO };
    Ok(geo.base + OEX2V7_REL_SMALL_FIRST + OEX2_SMALL_CELLS * (limb_base + slot_in_limb))
}

/// Absolute oracle-6 cell 0 of home group `rel` for CC-22 limb `k` (`0 = lo` `0..152`, `1 = hi`
/// `0..148`) inside `OE-X2V7`.
pub fn rtie_v7_home_cell(geo: &HeadGeo, k: usize, rel: usize) -> Result<u64, &'static str> {
    if k >= 2 {
        return Err(NAME_RTIE_READ_MAP);
    }
    let cap = if k == 0 { OEX2V7_HOMES_LO } else { OEX2V7_HOMES_HI };
    if rel as u64 >= cap {
        return Err(NAME_RTIE_READ_MAP);
    }
    let limb_base = if k == 0 { 0 } else { OEX2V7_HOMES_LO };
    Ok(geo.base + OEX2V7_REL_HOMES_FIRST + 4 * (limb_base + rel as u64))
}

/// Absolute oracle-6 cell 0 of blind group `blind_idx in 0..4` (`c_W, c_T, d_W, d_T`) for CC-22
/// limb `k` (`0 = lo`, `1 = hi`) inside `OE-X2V7`.
pub fn rtie_v7_blind_cell(geo: &HeadGeo, k: usize, blind_idx: usize) -> Result<u64, &'static str> {
    if k >= 2 || blind_idx as u64 >= OEX2V7_BLINDS_PER_LIMB {
        return Err(NAME_RTIE_READ_MAP);
    }
    let idx = k as u64 * OEX2V7_BLINDS_PER_LIMB + blind_idx as u64;
    Ok(geo.base + OEX2V7_REL_BLINDS_FIRST + 4 * idx)
}

/// Build all `(13 + n_w + 17) + (13 + n_w + 16) + 1` (`96` at `1x4096x16`) `O_end` linear claims
/// for a verified `0xF7` CC-22 2-limb RTIE proof on oracle 6: raw-limb `lo` (`rowscale_lo` /
/// `rowscale_mult_lo`), raw-limb `hi` (`rowscale_hi` / `rowscale_mult_hi`), and the single
/// `rowscale_recomb_claim` tying `u - 2*lo - 2^18*hi = 1` at `r_recomb`.
pub fn build_rtie_v7_oend_claims(
    geo: &HeadGeo,
    stmt: u8,
    shape: (u32, u32, u32),
    rv: &RtieV7Verified,
) -> Result<Vec<cv::LinClaim>, Refused> {
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(st(NAME_RTIE_ARM_WIRE));
    }
    let (batch, seq, layers) = shape;
    if batch != 1 {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: batch {batch} != 1")));
    }
    let scal_cells = oend_scal_cells(stmt);
    if geo.cells < OEX2V7_REL_FIRST + OEX2V7_BAND_CELLS + OEX2B_GAP_CELLS + scal_cells {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: MSC slot too small for OE-X2V7")));
    }
    let want_nw = rowscale_n_w(seq, layers).map_err(st)?;
    if want_nw > OEX2V7_MAX_NW {
        return Err(st(format!("{NAME_RTIE_READ_MAP}: n_w {want_nw} > {OEX2V7_MAX_NW}")));
    }
    let (want_nt_lo, want_nt_hi) = crate::committed_rowscale::range_table_vars_v7();
    if rv.r_recomb.len() != want_nw {
        return Err(st(format!(
            "{NAME_RS_V7_RECOMB_MISMATCH}: r_recomb len {} != {want_nw}",
            rv.r_recomb.len()
        )));
    }

    let table = cv::v4::boundary_slot_table_at(seq, layers, stmt)
        .ok_or_else(|| st("rtie_v7: no boundary slot table"))?;
    let find_slot = |name: &str| {
        table
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| st(format!("rtie_v7: missing boundary slot {name}")))
    };

    let ([z1, z2], tail) = rtie_group_point_and_tail::<E>().map_err(st)?;
    let z1_g = to_gf(z1)?;
    let z2_g = to_gf(z2)?;

    let round_block_cv = |g: E, d: usize, at: u64| -> Result<Vec<cv::LinTerm>, Refused> {
        let raw = mp::round_block_oend(g, d, at).map_err(st)?;
        raw.into_iter()
            .map(|t| {
                Ok(cv::LinTerm {
                    oracle: t.oracle,
                    offset: t.offset,
                    log_size: t.log_size,
                    point: t.point.into_iter().map(to_gf).collect::<Result<Vec<_>, _>>()?,
                    coef: to_gf(t.coef)?,
                })
            })
            .collect()
    };

    let split_big_block_cv = |g: E, at: u64| -> Result<Vec<cv::LinTerm>, Refused> {
        let raw = mp::round_block_oend(g, 4, at).map_err(st)?;
        let mut out = Vec::with_capacity(raw.len() * 2);
        for t in raw {
            if t.log_size != 5 || t.point.len() != 5 {
                return Err(st(format!("{NAME_RTIE_READ_MAP}: unexpected OE-X2V7 big-block shape")));
            }
            let p4 = t.point[4];
            let p_lo: Vec<cv::gf::E> =
                t.point[..4].iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
            out.push(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: at,
                log_size: 4,
                point: p_lo.clone(),
                coef: to_gf(t.coef * (E::one() - p4))?,
            });
            out.push(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: at + 16,
                log_size: 4,
                point: p_lo,
                coef: to_gf(t.coef * p4)?,
            });
        }
        Ok(out)
    };

    let mut claims = Vec::with_capacity((13 + want_nw + want_nt_lo) + (13 + want_nw + want_nt_hi) + 1);

    for (k, inst, want_nt, col_name, mult_name) in [
        (0usize, &rv.lo, want_nt_lo, "rowscale_lo", "rowscale_mult_lo"),
        (1usize, &rv.hi, want_nt_hi, "rowscale_hi", "rowscale_mult_hi"),
    ] {
        if inst.plan.v6 {
            return Err(st(format!("{NAME_RTIE_READ_MAP}: 0xF7 limb {k} must not use 0xF6 v6 home band")));
        }
        if inst.plan.n_w != want_nw || inst.plan.n_t != want_nt {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: limb {k} plan ({},{}) != ({want_nw},{want_nt})",
                inst.plan.n_w, inst.plan.n_t
            )));
        }
        if inst.cb_w.len() != 2 + want_nw || inst.cb_t.len() != 2 + want_nt {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: limb {k} cb lengths ({},{})",
                inst.cb_w.len(),
                inst.cb_t.len()
            )));
        }
        let col_slot = find_slot(col_name)?;
        let mult_slot = find_slot(mult_name)?;
        if col_slot.log_size as usize != want_nw || inst.l_tie_q.zeta_leaf.len() != want_nw {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: {col_name} log_size {} / zeta {} != {want_nw}",
                col_slot.log_size,
                inst.l_tie_q.zeta_leaf.len()
            )));
        }
        if mult_slot.log_size as usize != want_nt || inst.l_t.zeta_leaf.len() != want_nt {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: {mult_name} log_size {} / zeta {} != {want_nt}",
                mult_slot.log_size,
                inst.l_t.zeta_leaf.len()
            )));
        }

        let total_homes = inst.plan.total();
        let home_term = |q: u64, coef: E| -> Result<cv::LinTerm, Refused> {
            let rel = q
                .checked_sub(inst.plan.q_w0)
                .ok_or_else(|| st(format!("{NAME_RTIE_READ_MAP}: limb {k} home q {q} < q_w0 {}", inst.plan.q_w0)))?
                as usize;
            if rel >= total_homes {
                return Err(st(format!("{NAME_RTIE_READ_MAP}: limb {k} home rel {rel} >= {total_homes}")));
            }
            let cell = rtie_v7_home_cell(geo, k, rel).map_err(st)?;
            Ok(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: cell,
                log_size: 2,
                point: vec![z1_g, z2_g],
                coef: to_gf(coef * tail)?,
            })
        };
        let blind_term = |blind_idx: usize, coef: E| -> Result<cv::LinTerm, Refused> {
            let cell = rtie_v7_blind_cell(geo, k, blind_idx).map_err(st)?;
            Ok(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: cell,
                log_size: 2,
                point: vec![z1_g, z2_g],
                coef: to_gf(coef * tail)?,
            })
        };

        // 1. Direct raw-limb L_tieQ: eq0_W * limb~(zeta_leaf_W) + H(q_last_W[1,3]) = rhs.
        {
            let zeta_w_gf: Vec<cv::gf::E> =
                inst.l_tie_q.zeta_leaf.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
            let mut terms = vec![cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: col_slot.offset,
                log_size: col_slot.log_size,
                point: zeta_w_gf,
                coef: to_gf(inst.l_tie_q.col_coef)?,
            }];
            for ht in &inst.l_tie_q.terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            claims.push(cv::LinClaim { terms, value: to_gf(inst.l_tie_q.rhs)? });
        }

        // 2. L_tieP.
        {
            let terms = inst
                .l_tie_p
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            claims.push(cv::LinClaim { terms, value: to_gf(inst.l_tie_p.rhs)? });
        }

        // 3. L_T on `rowscale_mult_lo` / `rowscale_mult_hi`.
        {
            let zeta_t_gf: Vec<cv::gf::E> =
                inst.l_t.zeta_leaf.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
            let mut terms = vec![cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: mult_slot.offset,
                log_size: mult_slot.log_size,
                point: zeta_t_gf,
                coef: to_gf(inst.l_t.col_coef)?,
            }];
            for ht in &inst.l_t.terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            claims.push(cv::LinClaim { terms, value: to_gf(inst.l_t.rhs)? });
        }

        // 4. L_TQ.
        {
            let terms = inst
                .l_tq
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            claims.push(cv::LinClaim { terms, value: to_gf(inst.l_tq.rhs)? });
        }

        // 5. L_CB for W (2 + want_nw) and T (2 + want_nt).
        let mut push_cb = |side_t: bool, cb_list: &[RtieLevelClosing<E>]| -> Result<(), Refused> {
            for (lv_idx, lv) in cb_list.iter().enumerate() {
                let mut terms = Vec::new();
                for ht in &lv.off_terms {
                    terms.push(home_term(ht.q, ht.coef)?);
                }
                if lv_idx == 0 {
                    if lv.point.len() != 1 || !lv.off_terms.is_empty() {
                        return Err(st(format!("{NAME_RTIE_READ_MAP}: limb {k} ragged A shape")));
                    }
                    let at = rtie_v7_block_cell_big(geo, k, side_t, 0).map_err(st)?;
                    terms.extend(split_big_block_cv(lv.point[0], at)?);
                } else if lv_idx == 1 {
                    if lv.point.len() != 1 {
                        return Err(st(format!("{NAME_RTIE_READ_MAP}: limb {k} ragged B shape")));
                    }
                    let at = rtie_v7_block_cell_big(geo, k, side_t, 1).map_err(st)?;
                    terms.extend(round_block_cv(lv.point[0], 4, at)?);
                } else {
                    let deep_idx = lv_idx - 2;
                    let j = deep_idx + 1;
                    if lv.point.len() != j {
                        return Err(st(format!("{NAME_RTIE_READ_MAP}: limb {k} deep {deep_idx} point len")));
                    }
                    for i in 0..deep_idx {
                        let at = rtie_v7_block_cell_small(geo, k, side_t, deep_idx, i).map_err(st)?;
                        terms.extend(round_block_cv(lv.point[i], 3, at)?);
                    }
                    let at_last = rtie_v7_block_cell_big(geo, k, side_t, 2 + deep_idx).map_err(st)?;
                    terms.extend(round_block_cv(lv.point[j - 1], 4, at_last)?);
                }
                claims.push(cv::LinClaim { terms, value: to_gf(lv.sigma)? });
            }
            Ok(())
        };
        push_cb(false, &inst.cb_w)?;
        push_cb(true, &inst.cb_t)?;

        // 6. 4 blind ties: d_W, c_W, d_T, c_T.
        for (blind_idx, bt) in [
            (RTIE_V7_BLIND_D_W, &inst.blind_w_d),
            (RTIE_V7_BLIND_C_W, &inst.blind_w_c),
            (RTIE_V7_BLIND_D_T, &inst.blind_t_d),
            (RTIE_V7_BLIND_C_T, &inst.blind_t_c),
        ] {
            let terms = vec![blind_term(blind_idx, bt.blind_coef)?, home_term(bt.home.q, bt.home.coef)?];
            claims.push(cv::LinClaim { terms, value: to_gf(bt.rhs)? });
        }

        // 7. L_R7: c_W - c_T = 0.
        claims.push(cv::LinClaim {
            terms: vec![blind_term(RTIE_V7_BLIND_C_W, E::one())?, blind_term(RTIE_V7_BLIND_C_T, -E::one())?],
            value: to_gf(E::zero())?,
        });
    }

    // 8. Recombination linear claim: u~(r_recomb) - 2 * lo~(r_recomb) - 2^18 * hi~(r_recomb) = 1.
    let r_recomb_gf: Vec<cv::gf::E> =
        rv.r_recomb.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
    claims.push(cv::v4::rowscale_recomb_claim(shape, &r_recomb_gf)?);

    Ok(claims)
}

/// Full `0xF7` CC-22 `OE-X2V7` read-map + `NX-3` blind-pair + canonical `rowscale_recomb_claim`
/// check over `lin` claims and `boundary_pts` on oracle 6:
/// - Both limbs (`lo` `(n_w, 17)`, `hi` `(n_w, 16)`) satisfy exact read-once on active `OE-X2V7`
///   homes, big blocks (with split Ragged A halves), and small blocks; 0 reads on unused slots and
///   0 reads on the 32-cell guard gap.
/// - Both limbs satisfy `NX-3`: exact 1 `L_R7: c_W - c_T = 0` per limb, `(2, 2, 1, 1)` reads on
///   `(c_W, c_T, d_W, d_T)`.
/// - 0 touches on all dead legacy bands (`q = 1223..=1382`, `q = 1405..=1408`, legacy `OE-X2`, and
///   `0xF6` `OEND_V6_RTIE`).
/// - 0 boundary point claims on `OE-X2V7`, dead bands, or any of the 4 CC-22 slots
///   (`rowscale_lo`, `rowscale_hi`, `rowscale_mult_lo`, `rowscale_mult_hi`).
/// - Exact 1 canonical `rowscale_recomb_claim(shape, r_recomb)` in `lin`, refusing missing,
///   tampered, or duplicate with [`NAME_RS_V7_RECOMB_MISMATCH`].
/// - Exact linear-term read counts `(2, 2, 1, 1)` on `(rowscale_lo, rowscale_hi, rowscale_mult_lo,
///   rowscale_mult_hi)`.
pub fn check_read_map_v7(
    geo: &HeadGeo,
    stmt: u8,
    shape: (u32, u32, u32),
    plans: &[RtieHomePlan; 2],
    r_recomb: &[E],
    lin: &[cv::LinClaim],
    boundary_pts: &[(u64, u32)],
) -> Result<(), Refused> {
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(st(NAME_RTIE_ARM_WIRE));
    }
    let want_nw = rowscale_n_w(shape.1, shape.2).map_err(st)?;
    let (want_nt_lo, want_nt_hi) = crate::committed_rowscale::range_table_vars_v7();
    for (k, (plan, want_nt)) in plans.iter().zip([want_nt_lo, want_nt_hi]).enumerate() {
        if plan.v6 || plan.n_w != want_nw || plan.n_t != want_nt {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: 0xF7 limb {k} plan ({},{},v6={}) != ({want_nw},{want_nt},false)",
                plan.n_w, plan.n_t, plan.v6
            )));
        }
    }
    if r_recomb.len() != want_nw {
        return Err(st(format!(
            "{NAME_RS_V7_RECOMB_MISMATCH}: r_recomb len {} != {want_nw}",
            r_recomb.len()
        )));
    }

    let cell_of = |q: u64| geo.scal_cell_at(stmt, HEAD_END_MAX, q, 0).map_err(st);
    let dead_bands = [
        ("dead legacy rtie scalar band", cell_of(Q_RTIE0)?, cell_of(Q_RTIE0 + 159)? + 4),
        ("dead legacy rtie_blind band", cell_of(Q_RTIE_C_W)?, cell_of(Q_RTIE_D_T)? + 4),
        (
            "dead legacy OE-X2 band",
            geo.base + OEX2_REL_FIRST,
            geo.base + OEX2_REL_FIRST + OEX2_BAND_CELLS + OEX2B_GAP_CELLS,
        ),
        (
            "dead 0xF6 OEND_V6_RTIE band",
            geo.base + OEND_V6_RTIE_REL_FIRST,
            geo.base + OEND_V6_RTIE_REL_FIRST + OEND_V6_RTIE_CELLS,
        ),
    ];

    let oex2v7_lo = geo.base + OEX2V7_REL_FIRST;
    let small_lo = geo.base + OEX2V7_REL_SMALL_FIRST;
    let homes_lo = geo.base + OEX2V7_REL_HOMES_FIRST;
    let blinds_lo = geo.base + OEX2V7_REL_BLINDS_FIRST;
    let oex2v7_hi = oex2v7_lo + OEX2V7_BAND_CELLS;
    let gap_hi = oex2v7_hi + OEX2B_GAP_CELLS;

    let table = cv::v4::boundary_slot_table_at(shape.1, shape.2, stmt)
        .ok_or_else(|| st("rtie_v7: no boundary slot table"))?;
    let slot_range = |name: &str| -> Result<(u64, u64, u32), Refused> {
        let s = table
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| st(format!("rtie_v7: missing boundary slot {name}")))?;
        Ok((s.offset, s.offset + (1u64 << s.log_size), s.log_size))
    };
    let rs_lo_slot = slot_range("rowscale_lo")?;
    let rs_hi_slot = slot_range("rowscale_hi")?;
    let rsm_lo_slot = slot_range("rowscale_mult_lo")?;
    let rsm_hi_slot = slot_range("rowscale_mult_hi")?;
    let cc22_slots = [
        ("rowscale_lo", rs_lo_slot, 2usize),
        ("rowscale_hi", rs_hi_slot, 2usize),
        ("rowscale_mult_lo", rsm_lo_slot, 1usize),
        ("rowscale_mult_hi", rsm_hi_slot, 1usize),
    ];

    for &(off, ls) in boundary_pts {
        for &(label, lo, hi) in &dead_bands {
            if overlaps(off, ls, lo, hi) {
                return Err(st(format!(
                    "{NAME_RTIE_READ_MAP}: boundary point claim (offset {off}, log_size {ls}) touches {label}"
                )));
            }
        }
        if overlaps(off, ls, oex2v7_lo, gap_hi) {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: boundary point claim (offset {off}, log_size {ls}) touches OE-X2V7"
            )));
        }
        for &(name, (lo, hi, _), _) in &cc22_slots {
            if overlaps(off, ls, lo, hi) {
                return Err(st(format!(
                    "{NAME_RTIE_READ_MAP}: boundary point claim (offset {off}, log_size {ls}) touches {name}"
                )));
            }
        }
    }

    let mut active_big: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
    let mut active_small: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
    let mut active_homes: BTreeMap<u64, usize> = BTreeMap::new();
    let mut blind_reads: BTreeMap<u64, usize> = BTreeMap::new();
    let mut rag_a_halves: BTreeMap<u64, (bool, bool)> = BTreeMap::new();
    let mut lr7_pairs: Vec<(u64, u64)> = Vec::with_capacity(2);

    for (k, plan) in plans.iter().enumerate() {
        for (side_t, depth) in [(false, plan.n_w), (true, plan.n_t)] {
            let raga = rtie_v7_block_cell_big(geo, k, side_t, 0).map_err(st)?;
            rag_a_halves.insert(raga, (false, false));
            for lv in 0..(2 + depth) {
                active_big.insert(rtie_v7_block_cell_big(geo, k, side_t, lv).map_err(st)?, BTreeSet::new());
            }
            for deep_idx in 1..depth {
                for round_i in 0..deep_idx {
                    active_small.insert(
                        rtie_v7_block_cell_small(geo, k, side_t, deep_idx, round_i).map_err(st)?,
                        BTreeSet::new(),
                    );
                }
            }
        }
        for rel in 0..plan.total() {
            active_homes.insert(rtie_v7_home_cell(geo, k, rel).map_err(st)?, 0);
        }
        let cw = rtie_v7_blind_cell(geo, k, RTIE_V7_BLIND_C_W).map_err(st)?;
        let ct = rtie_v7_blind_cell(geo, k, RTIE_V7_BLIND_C_T).map_err(st)?;
        let dw = rtie_v7_blind_cell(geo, k, RTIE_V7_BLIND_D_W).map_err(st)?;
        let dt = rtie_v7_blind_cell(geo, k, RTIE_V7_BLIND_D_T).map_err(st)?;
        for cell in [cw, ct, dw, dt] {
            blind_reads.insert(cell, 0);
        }
        lr7_pairs.push((cw, ct));
    }

    let ([z1, z2], tail) = rtie_group_point_and_tail::<E>().map_err(st)?;
    let z_pt = vec![to_gf(z1)?, to_gf(z2)?];
    let pos_tail = to_gf(tail)?;
    let neg_tail = to_gf(-tail)?;
    let zero_gf = to_gf(E::zero())?;
    let mut lr7_counts = [0usize; 2];

    let r_recomb_gf: Vec<cv::gf::E> =
        r_recomb.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
    let want_recomb = cv::v4::rowscale_recomb_claim(shape, &r_recomb_gf)?;
    let mut recomb_count = 0usize;
    let mut slot_reads = [0usize; 4];

    for (ci, cl) in lin.iter().enumerate() {
        if *cl == want_recomb {
            recomb_count += 1;
        }
        if cl.terms.len() == 2 && cl.value == zero_gf {
            for (k, &(cw_cell, ct_cell)) in lr7_pairs.iter().enumerate() {
                let is_c = |t: &cv::LinTerm, cell: u64, coef: cv::gf::E| {
                    t.oracle == ORACLE_BOUNDARY
                        && t.offset == cell
                        && t.log_size == 2
                        && t.point == z_pt
                        && t.coef == coef
                };
                let (a, b) = (&cl.terms[0], &cl.terms[1]);
                if (is_c(a, cw_cell, pos_tail) && is_c(b, ct_cell, neg_tail))
                    || (is_c(a, ct_cell, neg_tail) && is_c(b, cw_cell, pos_tail))
                    || (is_c(a, cw_cell, neg_tail) && is_c(b, ct_cell, pos_tail))
                    || (is_c(a, ct_cell, pos_tail) && is_c(b, cw_cell, neg_tail))
                {
                    lr7_counts[k] += 1;
                }
            }
        }

        for t in &cl.terms {
            if t.oracle != ORACLE_BOUNDARY {
                continue;
            }
            for &(label, lo, hi) in &dead_bands {
                if overlaps(t.offset, t.log_size, lo, hi) {
                    return Err(st(format!(
                        "{NAME_RTIE_READ_MAP}: term touches {label} (offset {}, log_size {})",
                        t.offset, t.log_size
                    )));
                }
            }
            for (si, &(name, (lo, hi, want_ls), _)) in cc22_slots.iter().enumerate() {
                if overlaps(t.offset, t.log_size, lo, hi) {
                    if t.offset != lo || t.log_size != want_ls {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: malformed term on {name} (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                    slot_reads[si] += 1;
                }
            }
            if overlaps(t.offset, t.log_size, oex2v7_hi, gap_hi) {
                return Err(st(format!(
                    "{NAME_RTIE_READ_MAP}: term touches OE-X2V7 gap (offset {}, log_size {})",
                    t.offset, t.log_size
                )));
            }
            if !overlaps(t.offset, t.log_size, oex2v7_lo, oex2v7_hi) {
                continue;
            }
            if t.offset < oex2v7_lo || t.offset.saturating_add(1u64 << t.log_size.min(63)) > oex2v7_hi {
                return Err(st(format!(
                    "{NAME_RTIE_READ_MAP}: term crosses OE-X2V7 boundary (offset {}, log_size {})",
                    t.offset, t.log_size
                )));
            }
            if t.offset < small_lo {
                let blk = oex2v7_lo + ((t.offset - oex2v7_lo) / OEX2_BIG_CELLS) * OEX2_BIG_CELLS;
                if let Some(halves) = rag_a_halves.get_mut(&blk) {
                    if t.log_size != 4 || (t.offset != blk && t.offset != blk + 16) {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: malformed OE-X2V7 ragged-A half-block (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                    if t.offset == blk {
                        halves.0 = true;
                    } else {
                        halves.1 = true;
                    }
                } else if t.offset != blk || t.log_size != 5 {
                    return Err(st(format!(
                        "{NAME_RTIE_READ_MAP}: malformed OE-X2V7 big block (offset {}, log_size {})",
                        t.offset, t.log_size
                    )));
                }
                match active_big.get_mut(&blk) {
                    Some(set) => {
                        set.insert(ci);
                    }
                    None => {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: read on unused OE-X2V7 big block {blk}"
                        )));
                    }
                }
            } else if t.offset < homes_lo {
                let blk = small_lo + ((t.offset - small_lo) / OEX2_SMALL_CELLS) * OEX2_SMALL_CELLS;
                if t.offset != blk || t.log_size != 4 {
                    return Err(st(format!(
                        "{NAME_RTIE_READ_MAP}: malformed OE-X2V7 small block (offset {}, log_size {})",
                        t.offset, t.log_size
                    )));
                }
                match active_small.get_mut(&blk) {
                    Some(set) => {
                        set.insert(ci);
                    }
                    None => {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: read on unused OE-X2V7 small block {blk}"
                        )));
                    }
                }
            } else if t.offset < blinds_lo {
                match active_homes.get_mut(&t.offset) {
                    Some(cnt) if t.log_size == 2 => *cnt += 1,
                    _ => {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: invalid or unused OE-X2V7 home term (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                }
            } else {
                match blind_reads.get_mut(&t.offset) {
                    Some(cnt) if t.log_size == 2 => *cnt += 1,
                    _ => {
                        return Err(st(format!(
                            "{NAME_RTIE_READ_MAP}: invalid OE-X2V7 blind term (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                }
            }
        }
    }

    if recomb_count != 1 {
        return Err(st(format!(
            "{NAME_RS_V7_RECOMB_MISMATCH}: canonical rowscale_recomb_claim count {recomb_count}, want 1"
        )));
    }
    for (si, &(name, _, want)) in cc22_slots.iter().enumerate() {
        if slot_reads[si] != want {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: {name} read {} times in lin, want {want}",
                slot_reads[si]
            )));
        }
    }
    if let Some((cell, n)) = active_homes.iter().find(|&(_, &n)| n != 1) {
        return Err(st(format!(
            "{NAME_RTIE_READ_MAP}: OE-X2V7 home cell {cell} read {n} times, want 1"
        )));
    }
    for (k, &(cw, ct)) in lr7_pairs.iter().enumerate() {
        if lr7_counts[k] != 1 {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: 0xF7 limb {k} NX-3 L_R7 count {}, want 1",
                lr7_counts[k]
            )));
        }
        let dw = rtie_v7_blind_cell(geo, k, RTIE_V7_BLIND_D_W).map_err(st)?;
        let dt = rtie_v7_blind_cell(geo, k, RTIE_V7_BLIND_D_T).map_err(st)?;
        for (label, cell, want) in [("c_W", cw, 2usize), ("c_T", ct, 2usize), ("d_W", dw, 1usize), ("d_T", dt, 1usize)] {
            let got = blind_reads[&cell];
            if got != want {
                return Err(st(format!(
                    "{NAME_RTIE_READ_MAP}: 0xF7 limb {k} NX-3 blind {label} (cell {cell}) read {got} times, want {want}"
                )));
            }
        }
    }
    for (blk, (h0, h1)) in &rag_a_halves {
        if !(*h0 && *h1) {
            return Err(st(format!(
                "{NAME_RTIE_READ_MAP}: OE-X2V7 ragged-A block {blk} missing split half ({h0},{h1})"
            )));
        }
    }
    if let Some((blk, set)) = active_big.iter().find(|(_, s)| s.len() != 1) {
        return Err(st(format!(
            "{NAME_RTIE_READ_MAP}: OE-X2V7 big block {blk} touched by {} claims, want 1",
            set.len()
        )));
    }
    if let Some((blk, set)) = active_small.iter().find(|(_, s)| s.len() != 1) {
        return Err(st(format!(
            "{NAME_RTIE_READ_MAP}: OE-X2V7 small block {blk} touched by {} claims, want 1",
            set.len()
        )));
    }

    Ok(())
}

fn check_read_map_v7_on_v(v: &V4Verifier, plans: &[RtieHomePlan; 2], r_recomb: &[E]) -> Result<(), Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    let geo = v.head_geo()?;
    let lam = v.lambda();
    let pts: Vec<(u64, u32)> = lam.boundary.iter().map(|c| (c.offset, c.log_size)).collect();
    check_read_map_v7(&geo, stmt, v.st.shape, plans, r_recomb, &lam.lin, &pts)
}

fn check_read_map_on_v(v: &V4Verifier, plan: RtieHomePlan) -> Result<(), Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    let geo = v.head_geo()?;
    let lam = v.lambda();
    let pts: Vec<(u64, u32)> = lam.boundary.iter().map(|c| (c.offset, c.log_size)).collect();
    check_read_map(&geo, stmt, v.st.shape, plan, &lam.lin, &pts)
}

/// Full `Lambda` read-map + `NX-3` check called from `v4drv::end_with` after `v4port::feed`
/// and `v.msc_claim`. Inert outside the masked RTIE arm.
pub fn check_all(v: &V4Verifier) -> Result<(), Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    check_rtie_pair(stmt).map_err(st)?;
    if !rtie_masked_at(stmt) {
        return Ok(());
    }
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let (plans, r_recomb) = BOUND_V7
            .with(|p| p.borrow().clone())
            .ok_or_else(|| st(NAME_RTIE_OEND_MISSING))?;
        return check_read_map_v7_on_v(v, &plans, &r_recomb);
    }
    let plan = BOUND_PLAN
        .with(|p| *p.borrow())
        .ok_or_else(|| st(NAME_RTIE_OEND_MISSING))?;
    check_read_map_on_v(v, plan)
}

/// `O_end` binder hook for RTIE scalar claims. Called once for `"rtie"` (`q = 1223..=1382`,
/// 160 homes) and once for `"rtie_blind"` (`q = 1405..=1408`, `c_W, c_T, d_W, d_T`).
pub fn bind_oend(v: &mut V4Verifier, owner: &OendOwner) -> Result<usize, Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    check_rtie_pair(stmt).map_err(st)?;
    match owner.name {
        "rtie" => {
            let rv = take();
            let rv7 = take_v7();
            if zkml_verifier::fasr_next::is_v7zk(stmt) {
                if rv.is_some() {
                    return Err(st(NAME_RTIE_ARM_WIRE));
                }
                let rv7 = rv7.ok_or_else(|| st(NAME_RTIE_OEND_MISSING))?;
                if v.msc_root6().is_none() || v.challenge_ok().is_err() || crate::fasr_next::site::late_root6() {
                    return Err(st(NAME_RTIE_NO_ROOT6));
                }
                if owner.q_first != Q_RTIE0 || owner.groups() != 160 {
                    return Err(st(format!("{NAME_RTIE_READ_MAP}: bad rtie owner band")));
                }
                let geo = v.head_geo()?;
                let claims = build_rtie_v7_oend_claims(&geo, stmt, v.st.shape, &rv7)?;
                let n = claims.len();
                for c in claims {
                    v.lin_claim(c)?;
                }
                BOUND_V7.with(|p| *p.borrow_mut() = Some(([rv7.lo.plan, rv7.hi.plan], rv7.r_recomb)));
                return Ok(n);
            }
            if rv7.is_some() {
                return Err(st(NAME_RTIE_ARM_WIRE));
            }
            if !rtie_masked_at(stmt) {
                return if rv.is_some() { Err(st(NAME_RTIE_ARM_WIRE)) } else { Ok(0) };
            }
            let rv = rv.ok_or_else(|| st(NAME_RTIE_OEND_MISSING))?;
            if v.msc_root6().is_none() || v.challenge_ok().is_err() || crate::fasr_next::site::late_root6() {
                return Err(st(NAME_RTIE_NO_ROOT6));
            }
            if owner.q_first != Q_RTIE0 || owner.groups() != 160 {
                return Err(st(format!("{NAME_RTIE_READ_MAP}: bad rtie owner band")));
            }
            let geo = v.head_geo()?;
            let claims = build_rtie_oend_claims(&geo, stmt, v.st.shape, &rv)?;
            let n = claims.len();
            for c in claims {
                v.lin_claim(c)?;
            }
            BOUND_PLAN.with(|p| *p.borrow_mut() = Some(rv.plan));
            Ok(n)
        }
        "rtie_blind" => {
            if !rtie_masked_at(stmt) {
                return Ok(0);
            }
            if owner.q_first != Q_RTIE_BLIND0 || owner.groups() != 4 {
                return Err(st(format!("{NAME_RTIE_READ_MAP}: bad rtie_blind owner band")));
            }
            if zkml_verifier::fasr_next::is_v7zk(stmt) {
                let (plans, r_recomb) = BOUND_V7
                    .with(|p| p.borrow().clone())
                    .ok_or_else(|| st(NAME_RTIE_OEND_MISSING))?;
                check_read_map_v7_on_v(v, &plans, &r_recomb)?;
                return Ok(0);
            }
            let plan = BOUND_PLAN
                .with(|p| *p.borrow())
                .ok_or_else(|| st(NAME_RTIE_OEND_MISSING))?;
            check_read_map_on_v(v, plan)?;
            Ok(0)
        }
        _ => Ok(0),
    }
}

pub mod head_ft {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};

    use ark_ff::{One, Zero};

    use super::{check_rtie_pair, overlaps, rtie_masked_at, st, to_gf, Refused, V4Verifier, ORACLE_BOUNDARY};
    use crate::committed_logit_row::{range_table_vars, LogitRowDims, HEAD_FT_INSTANCES_V6};
    use crate::fasr_next::c2p_verify as cv;
    use crate::fasr_next::field::ChallengeField;
    use crate::fasr_next::fs::FsChain;
    use crate::fasr_next::ft::{rtie_group_point_and_tail, RtieHomePlan};
    use crate::fasr_next::ft_stack::{
        verify_rtie_masked_with_key, RtieLevelClosing, RtieMaskedProof, RtieVerified,
    };
    use crate::fasr_next::site::Site;
    use crate::goldilocks::Ext as E;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::{
        oend_scal_cells, HeadGeo, OEX1H_BAND_CELLS, OEX1H_BIG_CELLS, OEX1H_BIG_PER_INST,
        OEX1H_BIG_W_PER_INST, OEX1H_BLINDS_PER_INST, OEX1H_HOMES_PER_INST, OEX1H_INSTANCES,
        OEX1H_MAX_NT, OEX1H_MAX_NW, OEX1H_REL_BLINDS_FIRST, OEX1H_REL_FIRST, OEX1H_REL_HOMES_FIRST,
        OEX1H_REL_SMALL_FIRST, OEX1H_SMALL_CELLS, OEX1H_SMALL_PER_INST, OEX1H_SMALL_W_PER_INST,
    };

    /// Number of independent masked head FT instances (`2`, matching `SHARED_ALPHA_INSTANCES`).
    pub const HEAD_FT_INSTANCES: usize = HEAD_FT_INSTANCES_V6;
    /// Max tree depth supported by `cuda/e1ft/ft_rtie_masked.cu` (`RTIE_MAX_DEPTH = 20`).
    pub const HEADFT_MAX_DEPTH: usize = 20;

    /// Disjoint `space = 0` MSC seed instance ids for `OE-X1H` (disjoint from weights `0..=1329`,
    /// `head_a` `1330..=1331`, `rtie` `0x2000..=0x2001`, and `head_live` `0x3000..=0x3002`).
    pub const HEADFT_INST_W: [u32; HEAD_FT_INSTANCES] = [0x2002, 0x2004];
    pub const HEADFT_INST_T: [u32; HEAD_FT_INSTANCES] = [0x2003, 0x2005];
    pub const HEADFT_INST_SCAL: [u32; HEAD_FT_INSTANCES] = [0x2006, 0x2007];

    /// Blind group slot indices inside each instance's 4-group blind band (`[c_W, c_T, d_W, d_T]`).
    pub const HEADFT_BLIND_C_W: usize = 0;
    pub const HEADFT_BLIND_C_T: usize = 1;
    pub const HEADFT_BLIND_D_W: usize = 2;
    pub const HEADFT_BLIND_D_T: usize = 3;

    /// Named refusal: wire `LogitRowFt` arm (`Clear` tag 1 vs `Masked` tag 2) mismatches statement.
    pub const NAME_HEADFT_ARM_WIRE: &str = "headft: logit_rows_c wire arm mismatches statement arm";
    /// Named refusal: oracle-6 root (`BR14` / `msc/root6`) was not bound before `alpha`.
    pub const NAME_HEADFT_NO_ROOT6: &str = "headft: oracle-6 root not bound before alpha";
    /// Named refusal: `O_end` binder reached without a verified masked head FT record (or duplicate).
    pub const NAME_HEADFT_OEND_MISSING: &str = "headft: verified masked head FT record missing or duplicate";
    /// Named refusal: `OE-X1H` read-map, blind-pair `NX-3`, or `logit_limb_mult` invariant violated.
    pub const NAME_HEADFT_READ_MAP: &str = "headft: O_end OE-X1H read-map or band invariant violated";
    /// Named refusal: witness or table tree depth exceeds `HEADFT_MAX_DEPTH` (`20`) / `OE-X1H` cap.
    pub const NAME_HEADFT_MAX_DEPTH: &str = "headft: tree depth exceeds RTIE_MAX_DEPTH (20)";
    /// Named refusal: masked head FT requires `GF(p^3)` challenges (`DEGREE >= 3`).
    pub const NAME_HEADFT_COIN_FIELD: &str = "headft: masked head FT requires GF(p^3) coins";

    pub struct HeadFtVerified {
        pub dims: LogitRowDims,
        pub insts: [RtieVerified<E>; HEAD_FT_INSTANCES],
    }

    thread_local! {
        static VERIFIED: RefCell<Option<HeadFtVerified>> = const { RefCell::new(None) };
        static BOUND_PLANS: RefCell<Option<[RtieHomePlan; HEAD_FT_INSTANCES]>> = const { RefCell::new(None) };
    }

    /// Test-only guard-off switches so negative forgery/tamper tests prove every guard has teeth.
    #[cfg(any(test, feature = "test-support"))]
    pub mod test_guards {
        use std::cell::Cell;
        thread_local! {
            pub(super) static SKIP_READ_MAP: Cell<bool> = const { Cell::new(false) };
            pub(super) static SKIP_LR7: Cell<bool> = const { Cell::new(false) };
            pub(super) static SKIP_NO_ROOT6: Cell<bool> = const { Cell::new(false) };
            pub(super) static SKIP_MAX_DEPTH: Cell<bool> = const { Cell::new(false) };
            pub(super) static SKIP_CLEAR_ARM_GATE: Cell<bool> = const { Cell::new(false) };
        }
        pub struct Guard {
            prev: [bool; 5],
        }
        impl Guard {
            pub fn new(
                skip_read_map: bool,
                skip_lr7: bool,
                skip_no_root6: bool,
                skip_max_depth: bool,
                skip_clear_arm_gate: bool,
            ) -> Self {
                let prev = [
                    SKIP_READ_MAP.with(|c| c.replace(skip_read_map)),
                    SKIP_LR7.with(|c| c.replace(skip_lr7)),
                    SKIP_NO_ROOT6.with(|c| c.replace(skip_no_root6)),
                    SKIP_MAX_DEPTH.with(|c| c.replace(skip_max_depth)),
                    SKIP_CLEAR_ARM_GATE.with(|c| c.replace(skip_clear_arm_gate)),
                ];
                Self { prev }
            }
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                SKIP_READ_MAP.with(|c| c.set(self.prev[0]));
                SKIP_LR7.with(|c| c.set(self.prev[1]));
                SKIP_NO_ROOT6.with(|c| c.set(self.prev[2]));
                SKIP_MAX_DEPTH.with(|c| c.set(self.prev[3]));
                SKIP_CLEAR_ARM_GATE.with(|c| c.set(self.prev[4]));
            }
        }
    }

    fn skip_read_map() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        {
            return test_guards::SKIP_READ_MAP.with(|c| c.get());
        }
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    fn skip_lr7() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        {
            return test_guards::SKIP_LR7.with(|c| c.get());
        }
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    pub fn skip_no_root6() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        {
            return test_guards::SKIP_NO_ROOT6.with(|c| c.get());
        }
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    fn skip_max_depth() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        {
            return test_guards::SKIP_MAX_DEPTH.with(|c| c.get());
        }
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    pub fn skip_clear_arm_gate() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        {
            return test_guards::SKIP_CLEAR_ARM_GATE.with(|c| c.get());
        }
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    /// True iff masked head FT (`OE-X1H`, tag `2`) is active at statement byte `stmt`:
    /// exact `0xF6` (immutably) and `0xF5` on the list of record (when masked range FT is live).
    /// Inert (`false`) at `0x04`, `0xF4`, and all other 252 bytes.
    pub fn headft_masked_at(stmt: u8) -> bool {
        rtie_masked_at(stmt)
    }

    /// [`headft_masked_at`] at the active statement byte (`active_oend_stmt_byte()`).
    pub fn headft_masked_now() -> bool {
        headft_masked_at(crate::skel::mask_slot::active_oend_stmt_byte())
    }

    /// Reset thread-local masked head FT state at proof boundaries.
    pub fn reset() {
        VERIFIED.with(|v| *v.borrow_mut() = None);
        BOUND_PLANS.with(|p| *p.borrow_mut() = None);
    }

    /// Record the verified head FT pair for `bind_oend`. Refuses a duplicate record.
    pub fn record(rec: HeadFtVerified) -> Result<(), &'static str> {
        VERIFIED.with(|slot| {
            let mut g = slot.borrow_mut();
            if g.is_some() {
                return Err(NAME_HEADFT_OEND_MISSING);
            }
            *g = Some(rec);
            Ok(())
        })
    }

    /// Consume the pending verified head FT pair, if any.
    pub fn take() -> Option<HeadFtVerified> {
        VERIFIED.with(|slot| slot.borrow_mut().take())
    }

    /// True iff a verified masked head FT record is pending.
    pub fn has_pending() -> bool {
        VERIFIED.with(|slot| slot.borrow().is_some())
    }

    /// Absolute oracle-6 cell of an `OE-X1H` big (32-cell, degree-4) block for instance `k`.
    pub fn headft_block_cell_big(
        geo: &HeadGeo,
        k: usize,
        side_t: bool,
        level_idx: usize,
    ) -> Result<u64, &'static str> {
        if k as u64 >= OEX1H_INSTANCES {
            return Err(NAME_HEADFT_READ_MAP);
        }
        let slot_in_inst = if side_t {
            if level_idx >= 2 + OEX1H_MAX_NT {
                return Err(NAME_HEADFT_READ_MAP);
            }
            OEX1H_BIG_W_PER_INST + level_idx as u64
        } else {
            if level_idx >= 2 + OEX1H_MAX_NW {
                return Err(NAME_HEADFT_READ_MAP);
            }
            level_idx as u64
        };
        let idx = k as u64 * OEX1H_BIG_PER_INST + slot_in_inst;
        Ok(geo.base + OEX1H_REL_FIRST + OEX1H_BIG_CELLS * idx)
    }

    /// Absolute oracle-6 cell of an `OE-X1H` small (16-cell, degree-3) block for instance `k`.
    pub fn headft_block_cell_small(
        geo: &HeadGeo,
        k: usize,
        side_t: bool,
        deep_idx: usize,
        round_i: usize,
    ) -> Result<u64, &'static str> {
        if k as u64 >= OEX1H_INSTANCES || deep_idx == 0 || round_i >= deep_idx {
            return Err(NAME_HEADFT_READ_MAP);
        }
        let tri = (deep_idx * (deep_idx - 1) / 2 + round_i) as u64;
        let slot_in_inst = if side_t {
            if deep_idx >= OEX1H_MAX_NT {
                return Err(NAME_HEADFT_READ_MAP);
            }
            OEX1H_SMALL_W_PER_INST + tri
        } else {
            if deep_idx >= OEX1H_MAX_NW {
                return Err(NAME_HEADFT_READ_MAP);
            }
            tri
        };
        let idx = k as u64 * OEX1H_SMALL_PER_INST + slot_in_inst;
        Ok(geo.base + OEX1H_REL_SMALL_FIRST + OEX1H_SMALL_CELLS * idx)
    }

    /// Absolute oracle-6 cell 0 of home group `rel in 0..152` for instance `k` inside `OE-X1H`.
    pub fn headft_home_cell(geo: &HeadGeo, k: usize, rel: usize) -> Result<u64, &'static str> {
        if k as u64 >= OEX1H_INSTANCES || rel as u64 >= OEX1H_HOMES_PER_INST {
            return Err(NAME_HEADFT_READ_MAP);
        }
        let idx = k as u64 * OEX1H_HOMES_PER_INST + rel as u64;
        Ok(geo.base + OEX1H_REL_HOMES_FIRST + 4 * idx)
    }

    /// Absolute oracle-6 cell 0 of blind group `blind_idx in 0..4` (`c_W, c_T, d_W, d_T`) for instance `k`.
    pub fn headft_blind_cell(geo: &HeadGeo, k: usize, blind_idx: usize) -> Result<u64, &'static str> {
        if k as u64 >= OEX1H_INSTANCES || blind_idx as u64 >= OEX1H_BLINDS_PER_INST {
            return Err(NAME_HEADFT_READ_MAP);
        }
        let idx = k as u64 * OEX1H_BLINDS_PER_INST + blind_idx as u64;
        Ok(geo.base + OEX1H_REL_BLINDS_FIRST + 4 * idx)
    }

    /// Verify 1 masked head FT instance (`n_w <= 20`, `n_t <= 15`, `GF(p^3)` coins, `!m_at_present`,
    /// `FtRootZero`, `RangeIdentity`, ragged A/B + deep levels). Refuses invalid arm/field/depth
    /// BEFORE touching `ch`.
    pub fn verify_headft_instance<C: ChallengeField, F: FsChain>(
        stmt: u8,
        n_w: usize,
        n_t: usize,
        alpha: C,
        proof: &RtieMaskedProof<C>,
        ch: &mut F,
    ) -> Result<RtieVerified<C>, (&'static str, Site)> {
        check_rtie_pair(stmt).map_err(|w| (w, Site::Statement))?;
        if !headft_masked_at(stmt) {
            return Err((NAME_HEADFT_ARM_WIRE, Site::Statement));
        }
        if C::DEGREE < 3 {
            return Err((NAME_HEADFT_COIN_FIELD, Site::Statement));
        }
        if !skip_max_depth() && (n_w > HEADFT_MAX_DEPTH || n_t > HEADFT_MAX_DEPTH || n_w > OEX1H_MAX_NW || n_t > OEX1H_MAX_NT) {
            return Err((NAME_HEADFT_MAX_DEPTH, Site::Statement));
        }
        verify_rtie_masked_with_key(&headft_masked_at, stmt, n_w, n_t, alpha, proof, ch)
    }

    /// Build all `13 + n_w + n_t` (`48` at `(20, 15)`) `O_end` linear claims for 1 verified masked
    /// head FT instance `k in 0..2`, given its witness-column terms (`logit_col_1..4` at `PE`, or
    /// custom toy terms in tests) and its multiplicity slot `(offset, log_size)`.
    pub fn build_headft_oend_claims_for_inst_with(
        geo: &HeadGeo,
        k: usize,
        rv: &RtieVerified<E>,
        mut logit_col_terms: Vec<cv::LinTerm>,
        mult_slot: (u64, u32),
    ) -> Result<Vec<cv::LinClaim>, Refused> {
        let n_w = rv.plan.n_w;
        let n_t = rv.plan.n_t;
        if k as u64 >= OEX1H_INSTANCES {
            return Err(st(format!("{NAME_HEADFT_READ_MAP}: instance {k}")));
        }
        if n_w > OEX1H_MAX_NW || n_t > OEX1H_MAX_NT {
            return Err(st(NAME_HEADFT_MAX_DEPTH));
        }
        if rv.cb_w.len() != 2 + n_w || rv.cb_t.len() != 2 + n_t {
            return Err(st(format!("{NAME_HEADFT_READ_MAP}: cb lengths ({},{})", rv.cb_w.len(), rv.cb_t.len())));
        }
        if mult_slot.1 as usize != rv.l_t.zeta_leaf.len() {
            return Err(st(format!(
                "{NAME_HEADFT_READ_MAP}: logit_limb_mult log_size {} != {}",
                mult_slot.1,
                rv.l_t.zeta_leaf.len()
            )));
        }
        if logit_col_terms.is_empty() {
            return Err(st(format!("{NAME_HEADFT_READ_MAP}: empty logit column terms")));
        }

        let ([z1, z2], tail) = rtie_group_point_and_tail::<E>().map_err(st)?;
        let z1_g = to_gf(z1)?;
        let z2_g = to_gf(z2)?;
        let total_homes = rv.plan.total();

        let home_term = |q: u64, coef: E| -> Result<cv::LinTerm, Refused> {
            // plan-relative: q_w0 is Q_RTIE_FIRST at 0x04/0xF4/0xF5 (unchanged) and 1553 at exact 0xF6
            let rel = q
                .checked_sub(rv.plan.q_w0)
                .ok_or_else(|| st(format!("{NAME_HEADFT_READ_MAP}: home q {q} < plan first q {}", rv.plan.q_w0)))?
                as usize;
            if rel >= total_homes {
                return Err(st(format!("{NAME_HEADFT_READ_MAP}: home rel {rel} >= {total_homes}")));
            }
            let cell = headft_home_cell(geo, k, rel).map_err(st)?;
            Ok(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: cell,
                log_size: 2,
                point: vec![z1_g, z2_g],
                coef: to_gf(coef * tail)?,
            })
        };

        let blind_term = |blind_idx: usize, coef: E| -> Result<cv::LinTerm, Refused> {
            let cell = headft_blind_cell(geo, k, blind_idx).map_err(st)?;
            Ok(cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: cell,
                log_size: 2,
                point: vec![z1_g, z2_g],
                coef: to_gf(coef * tail)?,
            })
        };

        let round_block_cv = |g: E, d: usize, at: u64| -> Result<Vec<cv::LinTerm>, Refused> {
            let raw = mp::round_block_oend(g, d, at).map_err(st)?;
            raw.into_iter()
                .map(|t| {
                    Ok(cv::LinTerm {
                        oracle: t.oracle,
                        offset: t.offset,
                        log_size: t.log_size,
                        point: t.point.into_iter().map(to_gf).collect::<Result<Vec<_>, _>>()?,
                        coef: to_gf(t.coef)?,
                    })
                })
                .collect()
        };

        let split_big_block_cv = |g: E, at: u64| -> Result<Vec<cv::LinTerm>, Refused> {
            let raw = mp::round_block_oend(g, 4, at).map_err(st)?;
            let mut out = Vec::with_capacity(raw.len() * 2);
            for t in raw {
                if t.log_size != 5 || t.point.len() != 5 {
                    return Err(st(format!("{NAME_HEADFT_READ_MAP}: unexpected big-block shape")));
                }
                let p4 = t.point[4];
                let p_lo: Vec<cv::gf::E> =
                    t.point[..4].iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
                out.push(cv::LinTerm {
                    oracle: ORACLE_BOUNDARY,
                    offset: at,
                    log_size: 4,
                    point: p_lo.clone(),
                    coef: to_gf(t.coef * (E::one() - p4))?,
                });
                out.push(cv::LinTerm {
                    oracle: ORACLE_BOUNDARY,
                    offset: at + 16,
                    log_size: 4,
                    point: p_lo,
                    coef: to_gf(t.coef * p4)?,
                });
            }
            Ok(out)
        };

        let mut claims = Vec::with_capacity(13 + n_w + n_t);

        // 1. L_tieQ rewritten for u = 2*w + 1:
        //    (2 * eq0_W) * limb_tilde(zeta_leaf_W) + H(q_last_W[1], ...) + H(q_last_W[3], ...)
        //      = rv.l_tie_q.rhs - eq0_W.
        {
            let two_eq0 = to_gf(rv.l_tie_q.col_coef + rv.l_tie_q.col_coef)?;
            for t in &mut logit_col_terms {
                t.coef = t.coef * two_eq0;
            }
            for ht in &rv.l_tie_q.terms {
                logit_col_terms.push(home_term(ht.q, ht.coef)?);
            }
            let value = to_gf(rv.l_tie_q.rhs - rv.l_tie_q.col_coef)?;
            claims.push(cv::LinClaim { terms: logit_col_terms, value });
        }

        // 2. L_tieP: H(q_last_W[0], ...) + H(q_last_W[2], ...) = a_W - eq0_W.
        {
            let terms = rv
                .l_tie_p
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            claims.push(cv::LinClaim { terms, value: to_gf(rv.l_tie_p.rhs)? });
        }

        // 3. L_T: eq0_T * M_limb(zeta_leaf_T) + H(q_last_T[0], ...) + H(q_last_T[2], ...) = a_T.
        {
            let zeta_t_gf: Vec<cv::gf::E> =
                rv.l_t.zeta_leaf.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
            let mut terms = vec![cv::LinTerm {
                oracle: ORACLE_BOUNDARY,
                offset: mult_slot.0,
                log_size: mult_slot.1,
                point: zeta_t_gf,
                coef: to_gf(rv.l_t.col_coef)?,
            }];
            for ht in &rv.l_t.terms {
                terms.push(home_term(ht.q, ht.coef)?);
            }
            claims.push(cv::LinClaim { terms, value: to_gf(rv.l_t.rhs)? });
        }

        // 4. L_TQ: H(q_last_T[1], ...) + H(q_last_T[3], ...) = b_T - (eq0_T * (alpha - id_T) + eq1_T).
        {
            let terms = rv
                .l_tq
                .terms
                .iter()
                .map(|ht| home_term(ht.q, ht.coef))
                .collect::<Result<Vec<_>, _>>()?;
            claims.push(cv::LinClaim { terms, value: to_gf(rv.l_tq.rhs)? });
        }

        // 5. L_CB for W (2 + n_w levels) and T (2 + n_t levels).
        let mut push_cb = |side_t: bool, cb_list: &[RtieLevelClosing<E>]| -> Result<(), Refused> {
            for (lv_idx, lv) in cb_list.iter().enumerate() {
                let mut terms = Vec::new();
                for ht in &lv.off_terms {
                    terms.push(home_term(ht.q, ht.coef)?);
                }
                if lv_idx == 0 {
                    if lv.point.len() != 1 || !lv.off_terms.is_empty() {
                        return Err(st(format!("{NAME_HEADFT_READ_MAP}: ragged A shape")));
                    }
                    let at = headft_block_cell_big(geo, k, side_t, 0).map_err(st)?;
                    terms.extend(split_big_block_cv(lv.point[0], at)?);
                } else if lv_idx == 1 {
                    if lv.point.len() != 1 {
                        return Err(st(format!("{NAME_HEADFT_READ_MAP}: ragged B shape")));
                    }
                    let at = headft_block_cell_big(geo, k, side_t, 1).map_err(st)?;
                    terms.extend(round_block_cv(lv.point[0], 4, at)?);
                } else {
                    let deep_idx = lv_idx - 2;
                    let j = deep_idx + 1;
                    if lv.point.len() != j {
                        return Err(st(format!("{NAME_HEADFT_READ_MAP}: deep {deep_idx} point len")));
                    }
                    for i in 0..deep_idx {
                        let at = headft_block_cell_small(geo, k, side_t, deep_idx, i).map_err(st)?;
                        terms.extend(round_block_cv(lv.point[i], 3, at)?);
                    }
                    let at_last = headft_block_cell_big(geo, k, side_t, 2 + deep_idx).map_err(st)?;
                    terms.extend(round_block_cv(lv.point[j - 1], 4, at_last)?);
                }
                claims.push(cv::LinClaim { terms, value: to_gf(lv.sigma)? });
            }
            Ok(())
        };
        push_cb(false, &rv.cb_w)?;
        push_cb(true, &rv.cb_t)?;

        // 6. 4 blind ties: d_W, c_W, d_T, c_T.
        for (blind_idx, bt) in [
            (HEADFT_BLIND_D_W, &rv.blind_w_d),
            (HEADFT_BLIND_C_W, &rv.blind_w_c),
            (HEADFT_BLIND_D_T, &rv.blind_t_d),
            (HEADFT_BLIND_C_T, &rv.blind_t_c),
        ] {
            let terms = vec![blind_term(blind_idx, bt.blind_coef)?, home_term(bt.home.q, bt.home.coef)?];
            claims.push(cv::LinClaim { terms, value: to_gf(bt.rhs)? });
        }

        // 7. L_R7: c_W - c_T = 0.
        claims.push(cv::LinClaim {
            terms: vec![blind_term(HEADFT_BLIND_C_W, E::one())?, blind_term(HEADFT_BLIND_C_T, -E::one())?],
            value: to_gf(E::zero())?,
        });

        Ok(claims)
    }

    /// Build all `2 * (13 + n_w + n_t)` (`96` at `1x4096x16`) `O_end` linear claims for both
    /// verified masked head FT instances on a `PE(1, seq, layers)` mode-7 layout.
    pub fn build_headft_oend_claims(
        geo: &HeadGeo,
        stmt: u8,
        shape: (u32, u32, u32),
        dims: LogitRowDims,
        insts: &[RtieVerified<E>; HEAD_FT_INSTANCES],
    ) -> Result<Vec<cv::LinClaim>, Refused> {
        let (batch, seq, layers) = shape;
        if batch != 1 {
            return Err(st(format!("{NAME_HEADFT_READ_MAP}: batch {batch} != 1")));
        }
        let scal_cells = oend_scal_cells(stmt);
        if geo.cells < OEX1H_REL_FIRST + OEX1H_BAND_CELLS + scal_cells {
            return Err(st(format!("{NAME_HEADFT_READ_MAP}: MSC slot too small for OE-X1H")));
        }
        let table = cv::v4::boundary_slot_table(seq, layers)
            .ok_or_else(|| st("headft: no boundary slot table"))?;
        let mult_slot = table
            .iter()
            .find(|s| s.name == "logit_limb_mult")
            .ok_or_else(|| st("headft: no logit_limb_mult slot"))?;

        let want_nw = dims.n_witness_vars();
        let want_nt = range_table_vars();
        let mut all = Vec::with_capacity(HEAD_FT_INSTANCES * (13 + want_nw + want_nt));
        for (k, rv) in insts.iter().enumerate() {
            if rv.plan.n_w != want_nw || rv.plan.n_t != want_nt {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: inst {k} plan ({},{}) != dims ({want_nw},{want_nt})",
                    rv.plan.n_w, rv.plan.n_t
                )));
            }
            let z_full = dims.point_witness(&rv.l_tie_q.zeta_leaf);
            let z_full_gf: Vec<cv::gf::E> =
                z_full.iter().copied().map(to_gf).collect::<Result<Vec<_>, _>>()?;
            let lc = cv::v4::logit_claim(shape, &z_full_gf, cv::gf::E::ZERO)?;
            if lc.terms.len() != 5 || lc.terms[0].coef != cv::gf::E::ZERO {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: unexpected logit_claim terms ({}) or nonzero mantissa term",
                    lc.terms.len()
                )));
            }
            let limb_terms: Vec<cv::LinTerm> = lc.terms.into_iter().skip(1).collect();
            let cs = build_headft_oend_claims_for_inst_with(
                geo,
                k,
                rv,
                limb_terms,
                (mult_slot.offset, mult_slot.log_size),
            )?;
            all.extend(cs);
        }
        Ok(all)
    }

    /// Full `NAME_HEADFT_READ_MAP` + `NX-3` blind-pair read-map check over `lin` claims and
    /// `boundary_pts` on oracle 6, parameterized by the `logit_limb_mult` slot `(offset, log_size)`.
    pub fn check_read_map_with_mult(
        geo: &HeadGeo,
        plans: &[RtieHomePlan; HEAD_FT_INSTANCES],
        mult_slot: (u64, u32),
        lin: &[cv::LinClaim],
        boundary_pts: &[(u64, u32)],
    ) -> Result<(), Refused> {
        if skip_read_map() {
            return Ok(());
        }
        let oex1h_lo = geo.base + OEX1H_REL_FIRST;
        let small_lo = geo.base + OEX1H_REL_SMALL_FIRST;
        let homes_lo = geo.base + OEX1H_REL_HOMES_FIRST;
        let blinds_lo = geo.base + OEX1H_REL_BLINDS_FIRST;
        let oex1h_hi = oex1h_lo + OEX1H_BAND_CELLS;

        let lm_lo = mult_slot.0;
        let lm_hi = mult_slot.0.saturating_add(1u64 << mult_slot.1.min(63));

        for &(off, ls) in boundary_pts {
            if overlaps(off, ls, oex1h_lo, oex1h_hi) || overlaps(off, ls, lm_lo, lm_hi) {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: boundary point claim (offset {off}, log_size {ls}) touches OE-X1H or logit_limb_mult"
                )));
            }
        }

        let mut active_big: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
        let mut active_small: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
        let mut active_homes: BTreeMap<u64, usize> = BTreeMap::new();
        let mut blind_reads: BTreeMap<u64, usize> = BTreeMap::new();
        let mut rag_a_halves: BTreeMap<u64, (bool, bool)> = BTreeMap::new();
        let mut lr7_pairs: Vec<(u64, u64)> = Vec::with_capacity(HEAD_FT_INSTANCES);

        for (k, plan) in plans.iter().enumerate() {
            let n_w = plan.n_w;
            let n_t = plan.n_t;
            if n_w > OEX1H_MAX_NW || n_t > OEX1H_MAX_NT {
                return Err(st(NAME_HEADFT_MAX_DEPTH));
            }
            for (side_t, depth) in [(false, n_w), (true, n_t)] {
                let raga = headft_block_cell_big(geo, k, side_t, 0).map_err(st)?;
                rag_a_halves.insert(raga, (false, false));
                for lv in 0..(2 + depth) {
                    active_big.insert(headft_block_cell_big(geo, k, side_t, lv).map_err(st)?, BTreeSet::new());
                }
                for deep_idx in 1..depth {
                    for round_i in 0..deep_idx {
                        active_small.insert(
                            headft_block_cell_small(geo, k, side_t, deep_idx, round_i).map_err(st)?,
                            BTreeSet::new(),
                        );
                    }
                }
            }
            for rel in 0..plan.total() {
                active_homes.insert(headft_home_cell(geo, k, rel).map_err(st)?, 0);
            }
            let cw = headft_blind_cell(geo, k, HEADFT_BLIND_C_W).map_err(st)?;
            let ct = headft_blind_cell(geo, k, HEADFT_BLIND_C_T).map_err(st)?;
            let dw = headft_blind_cell(geo, k, HEADFT_BLIND_D_W).map_err(st)?;
            let dt = headft_blind_cell(geo, k, HEADFT_BLIND_D_T).map_err(st)?;
            for cell in [cw, ct, dw, dt] {
                blind_reads.insert(cell, 0);
            }
            lr7_pairs.push((cw, ct));
        }

        let ([z1, z2], tail) = rtie_group_point_and_tail::<E>().map_err(st)?;
        let z_pt = vec![to_gf(z1)?, to_gf(z2)?];
        let pos_tail = to_gf(tail)?;
        let neg_tail = to_gf(-tail)?;
        let zero_gf = to_gf(E::zero())?;
        let mut lr7_counts = [0usize; HEAD_FT_INSTANCES];

        for (ci, cl) in lin.iter().enumerate() {
            if cl.terms.len() == 2 && cl.value == zero_gf {
                for (k, &(cw_cell, ct_cell)) in lr7_pairs.iter().enumerate() {
                    let is_c = |t: &cv::LinTerm, cell: u64, coef: cv::gf::E| {
                        t.oracle == ORACLE_BOUNDARY
                            && t.offset == cell
                            && t.log_size == 2
                            && t.point == z_pt
                            && t.coef == coef
                    };
                    let (a, b) = (&cl.terms[0], &cl.terms[1]);
                    if (is_c(a, cw_cell, pos_tail) && is_c(b, ct_cell, neg_tail))
                        || (is_c(a, ct_cell, neg_tail) && is_c(b, cw_cell, pos_tail))
                        || (is_c(a, cw_cell, neg_tail) && is_c(b, ct_cell, pos_tail))
                        || (is_c(a, ct_cell, pos_tail) && is_c(b, cw_cell, neg_tail))
                    {
                        lr7_counts[k] += 1;
                    }
                }
            }

            for t in &cl.terms {
                if t.oracle != ORACLE_BOUNDARY {
                    continue;
                }
                if !overlaps(t.offset, t.log_size, oex1h_lo, oex1h_hi) {
                    continue;
                }
                if t.offset < oex1h_lo || t.offset.saturating_add(1u64 << t.log_size.min(63)) > oex1h_hi {
                    return Err(st(format!(
                        "{NAME_HEADFT_READ_MAP}: term crosses OE-X1H boundary (offset {}, log_size {})",
                        t.offset, t.log_size
                    )));
                }
                if t.offset < small_lo {
                    let blk = oex1h_lo + ((t.offset - oex1h_lo) / OEX1H_BIG_CELLS) * OEX1H_BIG_CELLS;
                    if let Some(halves) = rag_a_halves.get_mut(&blk) {
                        if t.log_size != 4 || (t.offset != blk && t.offset != blk + 16) {
                            return Err(st(format!(
                                "{NAME_HEADFT_READ_MAP}: malformed ragged-A half-block (offset {}, log_size {})",
                                t.offset, t.log_size
                            )));
                        }
                        if t.offset == blk {
                            halves.0 = true;
                        } else {
                            halves.1 = true;
                        }
                    } else if t.offset != blk || t.log_size != 5 {
                        return Err(st(format!(
                            "{NAME_HEADFT_READ_MAP}: malformed OE-X1H big block (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                    match active_big.get_mut(&blk) {
                        Some(set) => {
                            set.insert(ci);
                        }
                        None => {
                            return Err(st(format!(
                                "{NAME_HEADFT_READ_MAP}: unused OE-X1H big block touched at {blk}"
                            )));
                        }
                    }
                } else if t.offset < homes_lo {
                    let blk = small_lo + ((t.offset - small_lo) / OEX1H_SMALL_CELLS) * OEX1H_SMALL_CELLS;
                    if t.offset != blk || t.log_size != 4 {
                        return Err(st(format!(
                            "{NAME_HEADFT_READ_MAP}: malformed OE-X1H small block (offset {}, log_size {})",
                            t.offset, t.log_size
                        )));
                    }
                    match active_small.get_mut(&blk) {
                        Some(set) => {
                            set.insert(ci);
                        }
                        None => {
                            return Err(st(format!(
                                "{NAME_HEADFT_READ_MAP}: unused OE-X1H small block touched at {blk}"
                            )));
                        }
                    }
                } else if t.offset < blinds_lo {
                    match active_homes.get_mut(&t.offset) {
                        Some(cnt) if t.log_size == 2 => *cnt += 1,
                        _ => {
                            return Err(st(format!(
                                "{NAME_HEADFT_READ_MAP}: invalid or unused OE-X1H home term (offset {}, log_size {})",
                                t.offset, t.log_size
                            )));
                        }
                    }
                } else {
                    match blind_reads.get_mut(&t.offset) {
                        Some(cnt) if t.log_size == 2 => *cnt += 1,
                        _ => {
                            return Err(st(format!(
                                "{NAME_HEADFT_READ_MAP}: invalid OE-X1H blind term (offset {}, log_size {})",
                                t.offset, t.log_size
                            )));
                        }
                    }
                }
            }
        }

        for (&cell, &cnt) in &active_homes {
            if cnt != 1 {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: OE-X1H home at {cell} read {cnt} times (want 1)"
                )));
            }
        }
        for (k, &(cw, ct)) in lr7_pairs.iter().enumerate() {
            let dw = headft_blind_cell(geo, k, HEADFT_BLIND_D_W).map_err(st)?;
            let dt = headft_blind_cell(geo, k, HEADFT_BLIND_D_T).map_err(st)?;
            if !skip_lr7() {
                if lr7_counts[k] != 1 {
                    return Err(st(format!(
                        "{NAME_HEADFT_READ_MAP}: inst {k} L_R7 (c_W - c_T = 0) count {} != 1 (NX-3)",
                        lr7_counts[k]
                    )));
                }
                if blind_reads[&cw] != 2 || blind_reads[&ct] != 2 {
                    return Err(st(format!(
                        "{NAME_HEADFT_READ_MAP}: inst {k} c_W/c_T reads ({},{}) != (2,2)",
                        blind_reads[&cw], blind_reads[&ct]
                    )));
                }
            }
            if blind_reads[&dw] != 1 || blind_reads[&dt] != 1 {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: inst {k} d_W/d_T reads ({},{}) != (1,1)",
                    blind_reads[&dw], blind_reads[&dt]
                )));
            }
        }
        for (&blk, set) in &active_big {
            if set.len() != 1 {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: OE-X1H big block {blk} touched by {} claims (want 1)",
                    set.len()
                )));
            }
        }
        for (&blk, &(lo_seen, hi_seen)) in &rag_a_halves {
            if !(lo_seen && hi_seen) {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: OE-X1H ragged-A block {blk} halves ({lo_seen},{hi_seen})"
                )));
            }
        }
        for (&blk, set) in &active_small {
            if set.len() != 1 {
                return Err(st(format!(
                    "{NAME_HEADFT_READ_MAP}: OE-X1H small block {blk} touched by {} claims (want 1)",
                    set.len()
                )));
            }
        }
        Ok(())
    }

    /// Full `NAME_HEADFT_READ_MAP` + `NX-3` check for a `PE(1, seq, layers)` layout.
    pub fn check_read_map(
        geo: &HeadGeo,
        shape: (u32, u32, u32),
        plans: &[RtieHomePlan; HEAD_FT_INSTANCES],
        lin: &[cv::LinClaim],
        boundary_pts: &[(u64, u32)],
    ) -> Result<(), Refused> {
        let table = cv::v4::boundary_slot_table(shape.1, shape.2)
            .ok_or_else(|| st("headft: no boundary slot table"))?;
        let lm_slot = table
            .iter()
            .find(|s| s.name == "logit_limb_mult")
            .ok_or_else(|| st("headft: no logit_limb_mult slot"))?;
        check_read_map_with_mult(geo, plans, (lm_slot.offset, lm_slot.log_size), lin, boundary_pts)
    }

    /// `O_end` binder hook called from `c1b_oend::bind_all`.
    pub fn bind_oend(v: &mut V4Verifier) -> Result<usize, Refused> {
        let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
        check_rtie_pair(stmt).map_err(st)?;
        let rec = take();
        if !headft_masked_at(stmt) {
            return if rec.is_some() { Err(st(NAME_HEADFT_ARM_WIRE)) } else { Ok(0) };
        }
        let rec = rec.ok_or_else(|| st(NAME_HEADFT_OEND_MISSING))?;
        if !skip_no_root6()
            && (v.msc_root6().is_none() || v.challenge_ok().is_err() || crate::fasr_next::site::late_root6())
        {
            return Err(st(NAME_HEADFT_NO_ROOT6));
        }
        let geo = v.head_geo()?;
        let claims = build_headft_oend_claims(&geo, stmt, v.st.shape, rec.dims, &rec.insts)?;
        let n = claims.len();
        for c in claims {
            v.lin_claim(c)?;
        }
        BOUND_PLANS.with(|p| *p.borrow_mut() = Some([rec.insts[0].plan, rec.insts[1].plan]));
        Ok(n)
    }

    /// Full `Lambda` read-map + `NX-3` check called from `v4drv::end_with`.
    pub fn check_all(v: &V4Verifier) -> Result<(), Refused> {
        let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
        check_rtie_pair(stmt).map_err(st)?;
        if !headft_masked_at(stmt) {
            return Ok(());
        }
        if skip_read_map() {
            return Ok(());
        }
        let plans = BOUND_PLANS
            .with(|p| *p.borrow())
            .ok_or_else(|| st(NAME_HEADFT_OEND_MISSING))?;
        let geo = v.head_geo()?;
        let lam = v.lambda();
        let pts: Vec<(u64, u32)> = lam.boundary.iter().map(|c| (c.offset, c.log_size)).collect();
        check_read_map(&geo, v.st.shape, &plans, &lam.lin, &pts)
    }
}
