use crate::class_a_v6::OEndExpect;
use crate::fasr_next::cast_table::CodeTable;
use crate::fasr_next::field::{ChallengeField, eq_eval};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, absorb_ext, challenges, ext_bytes};
use crate::fasr_next::head_masked::{
    Cell, Claim, ClaimKind, E, LinForm, MaskId, Refusal, Shape, UnitId, UnitProof, e_u, eq_tab, form_h_at,
    is_mask_cell, kappa, pow2_inv, read_counts, verify_unit,
};
use crate::fasr_next::n3_slot0::{N3Col, N3Name, N3Out};
#[cfg(any(test, feature = "test-support"))]
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use ark_ff::{One, Zero};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use zkml_verifier::fasr_next::{TYPE_BF16, is_c1b, is_v6_exact, is_v6zk, is_v7zk};

pub const T_STMT: Tag = Tag::new(b"n3t/stmt");
pub const T_TAU: Tag = Tag::new(b"n3t/tau");
pub const T_LAMBDA: Tag = Tag::new(b"n3t/lambda");
pub const T_DELTA: Tag = Tag::new(b"n3t/delta");
pub const T_LEAF: Tag = Tag::new(b"n3t/leaf");

/// The Goldilocks modulus.
const P: u128 = 0xFFFF_FFFF_0000_0001;
/// The 12 committed columns read by the bind unit: `r` (existing slot 0), 10 lower-limb
/// and tie columns, and `A_sq`.
pub const NCOLS: usize = 12;
/// The leaf polynomials: 15 range trees.
pub const NLEAF: usize = 15;
/// The bind challenges: 15 trees and the `D` term.
pub const NDELTA: usize = 16;
/// The mask scalars of Mode T itself: `m_G`, `m_Z` and 12 column masks.
pub const NMASK: usize = 14;
/// Mask ids on `MaskId::N3` (Mode F owns 0..=10; Mode T owns 16..=29; RTIE leaf masks 30..=44).
pub const M_G: u8 = 16;
pub const M_Z: u8 = 17;
pub const M_COL0: u8 = 18;
/// Default first `MaskId::N3` id of the 15 RTIE leaf masks (`30..=44`, disjoint from `0..=10` and `16..=29`).
pub const M_LEAF0: u8 = 30;
/// First `MaskId::N3` id of the 2 RP `G_N3` masks that `U_B` reads in the group form (`45, 46`).
pub const M_GRP0: u8 = M_LEAF0 + NLEAF as u8;
/// Unit ids on `UnitId::N3` (the Mode F ones are 0..=2).
pub const U_TIE: u8 = 10;
pub const U_BIND: u8 = 11;
/// Claim ids.
pub const K_TIE: u8 = 10;
pub const K_BIND: u8 = 11;
pub const K_XZ: u8 = 20;
pub const K_XB0: u8 = 21;
/// The committed rows are at least 2^12 (12 raised coordinates of the bind unit).
pub const NS_MIN: u32 = 12;
pub const NS_MAX: u32 = 24;

// ---------------------------------------------------------------- O_end and layer-15 layout constants (T39 W0-bis Option A, W0B-1..W0B-3, W0B-7)

/// `O_end` reserved mask groups for Mode T: `12` in the unified `n3` scalar band (`q = 1393..=1404`)
/// plus `1` in band `OE-N3A` (`[219,040, 219,044)` relative, `[9,131,936, 9,131,940)` absolute).
/// Under Option A (`W0B-2`), ONLY `q = 1394` (`M_COL0`) is read on `O_end`; `q = 1393, 1395..=1404`
/// and `OE-N3A` stay reserved with 0 readers and hold fresh uniform words.
pub const N3_OEND_GROUPS: u64 = 13;
/// Primary 12-group `n3` band in the unified `O_end` scalar region (`q = 1393..=1404`).
pub const Q_N3_BAND0_FIRST: u64 = crate::skel::mask_slot::Q_N3_0;
pub const Q_N3_BAND0_LAST: u64 = crate::skel::mask_slot::Q_RTIE_BLIND0 - 1;
/// Active single `O_end` reader under Option A (`M_COL0` = `r` mask at `q = 1394`).
pub const Q_N3_OEND_READER: u64 = Q_N3_BAND0_FIRST + 1;
/// Option A layer-15 `R-S` band (`16,356..16,384`: 15 leaf + `m_Z` + 11 col + `m_G` = 28 groups).
pub const N3_OPTA_RS_FIRST: u64 = crate::skel::mask_slot::N3_OPTA_RS_GROUP_FIRST;
pub const N3_OPTA_RS_COUNT: u64 = 28;
/// Dedicated layer-15 `O_l(15)` `R-S` scalar group for `m_G` (`16,383`, top of Option A R-S band).
pub const N3_MG_LAYER15_RS_GROUP: u64 = crate::skel::mask_slot::R_S_GROUPS - 1;
/// Option A layer-15 `R-B` round-frame band (`12,253..12,288`: 23 `H_tie` + 12 `H_bind` = 35 frames).
pub const N3_OPTA_RB_FIRST: u64 = crate::skel::mask_slot::N3_OPTA_RB_FRAME_FIRST;
pub const N3_OPTA_RB_TIE_FRAMES: u64 = 23;
pub const N3_OPTA_RB_BIND_FRAMES: u64 = 12;
pub const N3_OPTA_RB_COUNT: u64 = N3_OPTA_RB_TIE_FRAMES + N3_OPTA_RB_BIND_FRAMES;
/// New committed columns of Mode T (`11` columns of `2^12` cells; `r` reuses rs slot 0).
pub const N3_NEW_COLS: u64 = crate::skel::mask_slot::N3_MAIN15_DATA_COLS;
pub const N3_NEW_COL_CELLS: u64 = crate::skel::mask_slot::N3_MAIN15_CELLS_RECORD;
/// Layer-15 cast `Y` stack cells and `W0B-3` `Y_rho` aligned offset (`26 << 16 = 1,703,936`).
/// `Y_rho` holds 3 base-field columns (`26..=28 << 16`, `196,608` cells, ending at `1,900,544 <= 2^21`).
pub const N3_CAST_Y_EXISTING_CELLS: u64 = 1_651_200;
pub const N3_Y_RHO_CELLS: u64 = 3u64 << 16;
pub const N3_Y_RHO_OFFSET: u64 = crate::fasr_next::n3_iface::N3_Y_RHO_OFFSET;
/// `W0B-7`: distinct domain label deriving Mode T layer-15 masks from the layer-15 mask seed.
pub const N3_LAYER_MASK_LABEL: &[u8] = b"fasr.zf.n3t.v1";

/// Mask home of a Mode T `MaskId::N3(id)` scalar or round frame (`W0B-1` Option A):
/// - `Scal(1394)`: `M_COL0` (`r` mask) on `O_end` Oracle 6 (same opening as `rowscale_vec_{2L}`).
/// - `N3a`: reserved `O_end` band `OE-N3A` (0 readers under Option A).
/// - `LayerRs(q)`: layer-15 `R-S` scalar group `q` in `16,356..16,384` (Oracle 1).
/// - `LayerRb(frame)`: layer-15 `R-B` round frame `frame` in `12,253..12,288` (Oracle 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum N3Home {
    Scal(u64),
    N3a,
    LayerRs(u64),
    LayerRb(u64),

    LayerRsBlock32(u64),
    /// `0xF7` `x0` `U_T`/`U_B` big round frame hosted in `O_end` (`OE-X0SC`, 32-cell Block32 at absolute cell).
    OendBlock32(u64),
    /// `0xF7` `x0` `U_T`/`U_B` small round frame hosted in `O_end` (`OE-X0SC`, 16-cell Block16 at absolute cell).
    OendBlock16(u64),
    /// `0xF7` scalar mask group hosted in `O_end` (`OEND_V7_N3_U` or `OE-X0SC`, 4-cell Scalar at absolute cell).
    OendScalAbs(u64),
}

/// Map a Mode T `MaskId::N3(id)` scalar (`M_G`, `M_Z`, `M_COL0..+12`, `M_LEAF0..+15`) to its exact
/// `W0B-1` Option A mask home (`None` outside Mode T).
pub const fn n3_home_of_mask(id: u8) -> Option<N3Home> {
    if id == M_G {
        Some(N3Home::LayerRs(N3_MG_LAYER15_RS_GROUP))
    } else if id >= M_LEAF0 && (id as usize) < (M_LEAF0 as usize) + NLEAF {
        Some(N3Home::LayerRs(N3_OPTA_RS_FIRST + (id - M_LEAF0) as u64))
    } else if id == M_Z {
        Some(N3Home::LayerRs(N3_OPTA_RS_FIRST + NLEAF as u64))
    } else if id == M_COL0 {
        Some(N3Home::Scal(Q_N3_OEND_READER))
    } else if id > M_COL0 && (id as usize) < (M_COL0 as usize) + NCOLS {
        Some(N3Home::LayerRs(N3_OPTA_RS_FIRST + NLEAF as u64 + (id - M_COL0) as u64))
    } else {
        None
    }
}

/// Map a Mode T sum-check round (`U_TIE` `r = 0..23`, `U_BIND` `r = 0..12`) to its exact `W0B-1`
/// layer-15 `R-B` round frame (`12,253..12,288`).
pub const fn n3_home_of_round(unit_id: u8, round: usize) -> Option<N3Home> {
    if unit_id == U_TIE && (round as u64) < N3_OPTA_RB_TIE_FRAMES {
        Some(N3Home::LayerRb(N3_OPTA_RB_FIRST + round as u64))
    } else if unit_id == U_BIND && (round as u64) < N3_OPTA_RB_BIND_FRAMES {
        Some(N3Home::LayerRb(N3_OPTA_RB_FIRST + N3_OPTA_RB_TIE_FRAMES + round as u64))
    } else {
        None
    }
}

const fn mode_t_oend_layout_disjoint() -> bool {
    use crate::skel::mask_slot as ms;

    // 1. Existing 1,409-group O_end scalar table is untouched (0 groups moved).
    if ms::OEND_SCAL_GROUPS_C1B != 1_409 {
        return false;
    }
    if Q_N3_BAND0_FIRST != 1_393 || Q_N3_BAND0_LAST != 1_404 || Q_N3_OEND_READER != 1_394 {
        return false;
    }
    // Check Q_N3_OEND_READER is inside the "n3" band and disjoint from every other O_end band.
    let mut bi = 0usize;
    while bi < ms::OEND_C1B_UNIFIED.len() {
        let b = ms::OEND_C1B_UNIFIED[bi];
        let is_n3 = b.q_first == Q_N3_BAND0_FIRST && b.q_last == Q_N3_BAND0_LAST;
        if !is_n3 && Q_N3_OEND_READER >= b.q_first && Q_N3_OEND_READER <= b.q_last {
            return false;
        }
        bi += 1;
    }

    // 2. W0B-1 Option A scalar homes:
    //    - M_COL0 -> Scal(1394) (only O_end Mode T reader)
    //    - 28 masks (15 M_LEAF + M_Z + 11 M_COL0+1..=11 + M_G) -> 28 distinct LayerRs in [16356, 16384).
    match n3_home_of_mask(M_COL0) {
        Some(N3Home::Scal(q)) if q == Q_N3_OEND_READER => {}
        _ => return false,
    }
    let mut rs_seen = [false; 28];
    let mut n_rs = 0usize;
    // Check M_G, M_Z, M_COL0+1..=11
    let mut id = M_G;
    while (id as usize) < (M_COL0 as usize) + NCOLS {
        if id != M_COL0 {
            match n3_home_of_mask(id) {
                Some(N3Home::LayerRs(q)) => {
                    if q < N3_OPTA_RS_FIRST || q >= ms::R_S_GROUPS {
                        return false;
                    }
                    let idx = (q - N3_OPTA_RS_FIRST) as usize;
                    if idx >= 28 || rs_seen[idx] {
                        return false;
                    }
                    rs_seen[idx] = true;
                    n_rs += 1;
                }
                _ => return false,
            }
        }
        id += 1;
    }
    // Check M_LEAF0..M_LEAF0+15
    let mut t = 0usize;
    while t < NLEAF {
        match n3_home_of_mask(M_LEAF0 + t as u8) {
            Some(N3Home::LayerRs(q)) => {
                if q < N3_OPTA_RS_FIRST || q >= ms::R_S_GROUPS {
                    return false;
                }
                let idx = (q - N3_OPTA_RS_FIRST) as usize;
                if idx >= 28 || rs_seen[idx] {
                    return false;
                }
                rs_seen[idx] = true;
                n_rs += 1;
            }
            _ => return false,
        }
        t += 1;
    }
    if n_rs != 28 {
        return false;
    }

    // 3. W0B-1 Option A round frames: 23 H_tie + 12 H_bind -> 35 distinct LayerRb in [12253, 12288).
    let mut rb_seen = [false; 35];
    let mut r = 0usize;
    while r < N3_OPTA_RB_TIE_FRAMES as usize {
        match n3_home_of_round(U_TIE, r) {
            Some(N3Home::LayerRb(f)) => {
                if f < N3_OPTA_RB_FIRST || f >= ms::R_B_CELLS / ms::ROUND_FRAME {
                    return false;
                }
                let idx = (f - N3_OPTA_RB_FIRST) as usize;
                if idx >= 35 || rb_seen[idx] {
                    return false;
                }
                rb_seen[idx] = true;
            }
            _ => return false,
        }
        r += 1;
    }
    let mut r2 = 0usize;
    while r2 < N3_OPTA_RB_BIND_FRAMES as usize {
        match n3_home_of_round(U_BIND, r2) {
            Some(N3Home::LayerRb(f)) => {
                if f < N3_OPTA_RB_FIRST || f >= ms::R_B_CELLS / ms::ROUND_FRAME {
                    return false;
                }
                let idx = (f - N3_OPTA_RB_FIRST) as usize;
                if idx >= 35 || rb_seen[idx] {
                    return false;
                }
                rb_seen[idx] = true;
            }
            _ => return false,
        }
        r2 += 1;
    }
    let mut k = 0usize;
    while k < 35 {
        if !rb_seen[k] {
            return false;
        }
        k += 1;
    }

    // 4. Band OE-N3A stays reserved strictly above OE-X1H and strictly below OEND_C1B_SCAL_REL_FIRST.
    if ms::OEN3A_REL_FIRST != ms::OEX1H_REL_FIRST + ms::OEX1H_BAND_CELLS {
        return false;
    }
    if ms::OEN3A_REL_FIRST + ms::OEN3A_CELLS > ms::OEND_C1B_SCAL_REL_FIRST {
        return false;
    }
    if ms::OEND_FREE_AFTER_N3A != 37_464 {
        return false;
    }

    // 5. Option A R-S band [16,356, 16,384) is strictly above W6 X4/X5 (9000..9934) and N3 RG root (16,355).
    let w6_end = (crate::fasr_next::exp::d29::EXP_LS_RS_BASE
        + crate::fasr_next::exp::d29::EXP_LS_RS_GROUPS_RECORD) as u64;
    if N3_OPTA_RS_FIRST <= 9_934 || N3_OPTA_RS_FIRST <= w6_end || N3_OPTA_RS_FIRST <= ms::N3_RG_ROOT_RS_GROUP {
        return false;
    }
    // Option A R-B band [12,253, 12,288) is strictly above N3 RG fallback band [12,117, 12,253).
    if N3_OPTA_RB_FIRST < ms::N3_RG_RB_FRAME_FIRST + ms::N3_RG_RB_FRAMES {
        return false;
    }

    // 6. C2 room check: 11 Mode T columns fit in C2P_MAIN(15) below B with log_n = 31 unchanged.
    if ms::MAIN15_DATA_END_RECORD + ms::N3_MAIN15_CELLS_RECORD > ms::MAIN15_MASK_SLOT_BASE_RECORD {
        return false;
    }
    true
}

const _: () = assert!(mode_t_oend_layout_disjoint(), "W0-bis Option A layout, O_end reserve, and main(15) room checks must hold");
const _: () = assert!(Q_N3_BAND0_LAST - Q_N3_BAND0_FIRST + 1 == 12);
const _: () = assert!(crate::skel::mask_slot::N3_OPTA_RS_GROUP_FIRST > 9_934);
const _: () = assert!(crate::skel::mask_slot::N3_OPTA_RS_GROUP_FIRST + 28 == crate::skel::mask_slot::R_S_GROUPS);
const _: () = assert!(
    crate::skel::mask_slot::N3_OPTA_RB_FRAME_FIRST + 35
        == crate::skel::mask_slot::R_B_CELLS / crate::skel::mask_slot::ROUND_FRAME
);
const _: () = assert!(N3_MG_LAYER15_RS_GROUP == crate::skel::mask_slot::R_S_GROUPS - 1);
const _: () = assert!(N3_Y_RHO_OFFSET % (1u64 << crate::fasr_next::n3_iface::N3_Y_RHO_LOG) == 0);
const _: () = assert!(N3_Y_RHO_OFFSET >= N3_CAST_Y_EXISTING_CELLS);
const _: () = assert!(N3_Y_RHO_OFFSET + N3_Y_RHO_CELLS <= (1u64 << 21));
const _: () = assert!((M_COL0 as usize) + NCOLS <= M_LEAF0 as usize);

fn draw_n3_canon_word(layer15_mask_seed: &[u8; 32], kind: u8, idx: u32, word: u32) -> Result<u64, String> {
    const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
    let mut h = blake3::Hasher::new_keyed(layer15_mask_seed);
    let mut out = [0u8; 8];
    let mut res: Option<u64> = None;
    for ctr in 0u32..=u32::MAX {
        h.update(N3_LAYER_MASK_LABEL);
        h.update(&[kind]);
        h.update(&idx.to_le_bytes());
        h.update(&word.to_le_bytes());
        h.update(&ctr.to_le_bytes());
        let mut xof = h.finalize_xof();
        xof.fill(&mut out);
        drop(xof);
        let v = u64::from_le_bytes(out);
        crate::wipe::scrub_bytes(&mut out);
        h.reset();
        if v < GL_P {
            res = Some(v);
            break;
        }
        if ctr == u32::MAX {
            break;
        }
    }
    crate::wipe::scrub_blake3_hasher(&mut h);
    crate::wipe::scrub_bytes(&mut out);
    res.ok_or_else(|| format!("derive_layer15_n3_masks: rejection loop exhausted (kind={kind}, idx={idx}, word={word})"))
}

/// W0B-7: derive Mode T layer-15 `R-S` (`28 * 3 = 84` words) and `R-B` (`35 * 18 = 630` words)
/// canonical Goldilocks mask words from the layer-15 mask seed under `"fasr.zf.n3t.v1"`, held
/// exclusively in scrubbed [`crate::wipe::SecretVec`] buffers (zero plain stack arrays).
pub fn derive_layer15_n3_masks(
    layer15_mask_seed: &[u8; 32],
) -> Result<(crate::wipe::SecretVec<u64>, crate::wipe::SecretVec<u64>), String> {
    let mut rs = crate::wipe::SecretVec::new(vec![0u64; 28 * 3]);
    for g in 0..28usize {
        for w in 0..3usize {
            rs[g * 3 + w] = draw_n3_canon_word(layer15_mask_seed, 1, g as u32, w as u32)?;
        }
    }
    let mut rb = crate::wipe::SecretVec::new(vec![0u64; 35 * 18]);
    for f in 0..35usize {
        for w in 0..18usize {
            rb[f * 18 + w] = draw_n3_canon_word(layer15_mask_seed, 2, f as u32, w as u32)?;
        }
    }
    Ok((rs, rb))
}

/// The one seed-to-mask map of Mode T (`CN-1`): the words of mask `id` as the staging path
/// ([`derive_layer15_n3_masks`], [`derive_layer15_oend_masks`]) holds them at the mask home of
/// [`n3_home_of_mask`]. A prover MUST take its masks from here so the committed and staged home
/// words are the masks the proof used (`m_col[0]` at `O_end` `q = 1394`, the rest in the `R-S` band).
pub fn mode_t_mask_words_from_seed(
    layer15_mask_seed: &[u8; 32],
) -> Result<(crate::wipe::SecretVec<u64>, crate::wipe::SecretVec<u64>), String> {
    let (rs, _rb) = derive_layer15_n3_masks(layer15_mask_seed)?;
    let (band, _n3a) = derive_layer15_oend_masks(layer15_mask_seed, None)?;
    let words_of = |id: u8| -> Result<[u64; 3], String> {
        match n3_home_of_mask(id) {
            Some(N3Home::LayerRs(q)) => {
                let g = q
                    .checked_sub(N3_OPTA_RS_FIRST)
                    .filter(|g| *g < N3_OPTA_RS_COUNT)
                    .ok_or_else(|| format!("mode_t_mask_words_from_seed: R-S group {q} outside the band"))?
                    as usize;
                Ok([rs[g * 3], rs[g * 3 + 1], rs[g * 3 + 2]])
            }
            Some(N3Home::Scal(q)) => {
                let g = q
                    .checked_sub(Q_N3_BAND0_FIRST)
                    .filter(|g| *g < 12)
                    .ok_or_else(|| format!("mode_t_mask_words_from_seed: O_end group {q} outside the band"))?
                    as usize;
                Ok([band[g * 4], band[g * 4 + 1], band[g * 4 + 2]])
            }
            other => Err(format!("mode_t_mask_words_from_seed: mask {id} has no seed home ({other:?})")),
        }
    };
    let mut internal = crate::wipe::SecretVec::new(vec![0u64; 3 * 14]);
    let ids = std::iter::once(M_G).chain(std::iter::once(M_Z)).chain((0..NCOLS as u8).map(|j| M_COL0 + j));
    for (k, id) in ids.enumerate() {
        let w = words_of(id)?;
        internal[3 * k..3 * k + 3].copy_from_slice(&w);
    }
    let mut leaf = crate::wipe::SecretVec::new(vec![0u64; 3 * NLEAF]);
    for j in 0..NLEAF {
        let w = words_of(M_LEAF0 + j as u8)?;
        leaf[3 * j..3 * j + 3].copy_from_slice(&w);
    }
    Ok((internal, leaf))
}

/// H3 / W0B-7: derive `O_end` `n3` band (`q = 1393..=1404`, `12 * 4 = 48` words) and reserved
/// `OE-N3A` (`4` words) directly into scrubbed [`crate::wipe::SecretVec`] buffers under
/// `"fasr.zf.n3t.v1"` (kinds 3 and 4). When `m_col0` is `Some`, writes `m_col0` at `q = 1394`
/// (group index 1); otherwise group index 1 holds the deterministic kind-3 `m_col[0]` mask.
pub fn derive_layer15_oend_masks(
    layer15_mask_seed: &[u8; 32],
    m_col0: Option<[u64; 3]>,
) -> Result<(crate::wipe::SecretVec<u64>, crate::wipe::SecretVec<u64>), String> {
    let mut band = crate::wipe::SecretVec::new(vec![0u64; 12 * 4]);
    for g in 0..12usize {
        for w in 0..3usize {
            band[g * 4 + w] = draw_n3_canon_word(layer15_mask_seed, 3, g as u32, w as u32)?;
        }
        band[g * 4 + 3] = 0;
    }
    if let Some(mc0) = m_col0 {
        let q1394_idx = (Q_N3_OEND_READER - Q_N3_BAND0_FIRST) as usize;
        band[q1394_idx * 4] = mc0[0];
        band[q1394_idx * 4 + 1] = mc0[1];
        band[q1394_idx * 4 + 2] = mc0[2];
        band[q1394_idx * 4 + 3] = 0;
    }
    let mut n3a = crate::wipe::SecretVec::new(vec![0u64; 4]);
    for w in 0..3usize {
        n3a[w] = draw_n3_canon_word(layer15_mask_seed, 4, 0, w as u32)?;
    }
    n3a[3] = 0;
    Ok((band, n3a))
}

// ---------------------------------------------------------------- integer helpers

pub fn isqrt(v: u128) -> u128 {
    if v < 2 {
        return v;
    }
    let mut x = 1u128 << ((128 - v.leading_zeros() + 1) / 2);
    loop {
        let y = (x + v / x) / 2;
        if y >= x {
            return x;
        }
        x = y;
    }
}

pub fn bitlen(v: u128) -> u32 {
    128 - v.leading_zeros()
}

/// `2^k`, saturated at `2^120` (a width that large fails every check below `p`).
fn pw(k: u32) -> u128 {
    1u128 << k.min(120)
}

/// The integer `r` of E-15 (1): `(2r - 1)^2 m <= 4N < (2r + 1)^2 m`, `r = (isqrt(4N / m) + 1) / 2`.
pub fn r_of(four_n: u128, m: u128) -> u128 {
    (isqrt(four_n / m) + 1) / 2
}

/// Relation id 1: E-15 r9 (`0x04`, `0xF4`, `0xF5`).
pub const REL_E15: u32 = 1;

pub const REL_RSB: u32 = 2;

pub const REL_EXACT_UNSHIFTED: u32 = 3;

/// The relation id of a statement byte: 3 at `0xF7`, 2 at exact `0xF6`, else 1.
/// No env, wire value or flag.
pub fn n3_rel_at(byte: u8) -> u32 {
    if is_v7zk(byte) {
        REL_EXACT_UNSHIFTED
    } else if is_v6_exact(byte) {
        REL_RSB
    } else {
        REL_E15
    }
}

/// The row rule of relation 2: `((isqrt(4N / m) + 1) >> 1) | 1`. Callers refuse `m = 0` first.
pub fn u_of_rsb(four_n: u128, m: u128) -> u128 {
    if m == 0 {
        return 1;
    }
    ((isqrt(four_n / m) + 1) >> 1) | 1
}

/// Prover refusal: the row's `q` is 0 (no accepted column set, spec RSB 7.3).
pub const N3_RSB_DEAD_ROW: &str = "N3_RSB_DEAD_ROW";
/// Prover refusal: `1 <= q < m_min` (the odd `u` is above `2^RB`, spec RSB 7.4).
pub const N3_RSB_M_LOW: &str = "N3_RSB_M_LOW";
/// Prover refusal: `q >= 2^QB` (E-15 (9) sum-of-squares bound).
pub const N3_SUMSQ_BOUND: &str = "N3_SUMSQ_BOUND";

/// The completeness refusal of a row with `q = floor(T / 2^sh)` at relation 2 (order of spec RSB 8),
/// `None` at relation 1 and on an accepted row. The name carries no row value.
pub fn rsb_row_refusal(p: &ModeTParams, q: u128) -> Option<&'static str> {
    if p.inp.rel != REL_RSB {
        return None;
    }
    if q >= pw(p.qb) {
        Some(N3_SUMSQ_BOUND)
    } else if q == 0 {
        Some(N3_RSB_DEAD_ROW)
    } else if q < p.m_min() {
        Some(N3_RSB_M_LOW)
    } else {
        None
    }
}

// ---------------------------------------------------------------- parameters

/// The check that failed (a label, not a wire name; the wire name is `N3Name::ModeTParams`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamFail {
    P0,
    P1,
    P2,
    Derived,
    P4,
    P5,
    P6,
    P7,
    P8,
    P9,
    P10,
    T1,
    T2,
    T3,
    F1,
    Limbs,
    Ns,
    /// The relation id is not 1 or 2.
    R0,
    /// Relation 2: `eps` must be 0.
    P2b,
    /// Relation 2: `2 <= RB <= 24`.
    P11,
    /// Relation 2: `m_min <= m_max`.
    P12,
    /// The relation id is not the one of the statement byte.
    R1,
    /// Relation 2: `RB` is not the row-scale mantissa bound of the statement byte.
    R2,
}

impl ParamFail {
    pub fn label(self) -> &'static str {
        match self {
            ParamFail::P0 => "P0 rational, e_N range",
            ParamFail::P1 => "P1 sh >= 0",
            ParamFail::P2 => "P2 eps >= 1",
            ParamFail::Derived => "a derived value differs from its formula",
            ParamFail::P4 => "P4 m_max <= 4N",
            ParamFail::P5 => "P5 2^(RB + SB2) < p",
            ParamFail::P6 => "P6 B_max + 2^W < p",
            ParamFail::P7 => "P7 4N + 1 + 2^W < p",
            ParamFail::P8 => "P8 2^(2 SB2 + 1) + m_max + 2^WS < p",
            ParamFail::P9 => "P9 every width <= 62",
            ParamFail::P10 => "P10 nd >= 1",
            ParamFail::T1 => "T1 fx = min(21, f + 7)",
            ParamFail::T2 => "T2 the row sums of the table columns are below p",
            ParamFail::T3 => "T3 SB_T even",
            ParamFail::F1 => "F1 challenge field GF(p^3)",
            ParamFail::Limbs => "limb structure (q 2, v 2, L1 3, L2 3, others 1)",
            ParamFail::Ns => "row variables in [12, 24]",
            ParamFail::R0 => "R0 relation id is 1 or 2",
            ParamFail::P2b => "P2b eps = 0 at relation 2",
            ParamFail::P11 => "P11 2 <= RB <= 24 at relation 2",
            ParamFail::P12 => "P12 m_min <= m_max at relation 2",
            ParamFail::R1 => "R1 relation id is the one of the statement byte",
            ParamFail::R2 => "R2 RB is the row-scale mantissa bound of the statement byte",
        }
    }
}

/// The inputs of the public parameters (auditor-held, never from the wire).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModeTInputs {
    pub rf: u32,
    pub e_n: u32,
    /// The integer `eps` (derived from the rational by [`eps_from_rational`]).
    pub eps: u64,
    /// `2^nd` columns.
    pub nd: u32,
    /// `2^ns` rows.
    pub ns: u32,
    /// The frac the site reads `X` at.
    pub fx: u32,
    /// The target frac of the producing bf16 cast.
    pub f: u32,
    pub sb_t: u32,
    pub field_id: u32,
    /// Relation id ([`REL_E15`] or [`REL_RSB`]).
    pub rel: u32,
    /// `RB` as a statement constant at relation 2 (0 at relation 1, where `RB` is derived).
    pub rb_in: u32,
}

/// `eps = floor((2 eps_num 2^(e_N - 2 rf) + eps_den) / (2 eps_den))` after P0.
pub fn eps_from_rational(rf: u32, e_n: u32, eps_num: u64, eps_den: u64) -> Result<u64, ParamFail> {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    if eps_den == 0 || gcd(eps_num, eps_den) != 1 || e_n < 2 * rf || e_n > 61 {
        return Err(ParamFail::P0);
    }
    let num = 2u128 * eps_num as u128 * (1u128 << (e_n - 2 * rf)) + eps_den as u128;
    u64::try_from(num / (2u128 * eps_den as u128)).map_err(|_| ParamFail::P0)
}

/// The inputs and every derived value (E-15 rev 3 10.x.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModeTParams {
    pub inp: ModeTInputs,
    pub sh: u32,
    pub qb: u32,
    pub rb: u32,
    pub sb2: u32,
    pub ws: u32,
    pub vb: u32,
    pub w: u32,
}

impl ModeTInputs {
    /// The production site `rms.final` (PD row 13, `rf 14, e_N 58, eps 1/100000`).
    pub fn production() -> Self {
        ModeTInputs {
            rf: 14,
            e_n: 58,
            eps: eps_from_rational(14, 58, 1, 100_000).expect("production eps"),
            nd: 11,
            ns: 12,
            fx: 21,
            f: 21,
            sb_t: 66,
            field_id: <E as ChallengeField>::FIELD_ID,
            rel: REL_E15,
            rb_in: 0,
        }
    }

    /// The production inputs of statement byte `byte`: relation 2 at exact `0xF6` (eps `0/1`,
    /// `RB` the row-scale mantissa bound 22), else [`ModeTInputs::production`].
    pub fn production_at(byte: u8) -> Self {
        if n3_rel_at(byte) == REL_RSB {
            ModeTInputs {
                eps: eps_from_rational(14, 58, 0, 1).expect("relation 2 eps"),
                rel: REL_RSB,
                rb_in: crate::committed_rowscale::row_scale_mag_bits_at(byte),
                ..ModeTInputs::production()
            }
        } else {
            ModeTInputs::production()
        }
    }

    /// [`ModeTInputs::toy`] at relation `rel` (relation 2: eps 0, `RB` 22).
    pub fn toy_rel(nd: u32, rel: u32) -> Self {
        let t = ModeTInputs::toy(nd);
        if rel == REL_RSB {
            ModeTInputs { eps: 0, rel: REL_RSB, rb_in: crate::committed_rowscale::ROW_SCALE_MAG_BITS_V6, ..t }
        } else {
            t
        }
    }

    /// A toy width: `2^nd` columns with `sh` kept at 23, so the limb structure is that of
    /// production (`e_N = 2 rf + nd + 2 fx - 23`). `nd` in 1..=12 passes every check.
    pub fn toy(nd: u32) -> Self {
        let (rf, fx) = (14u32, 21u32);
        let e_n = 2 * rf + nd + 2 * fx - 23;
        ModeTInputs {
            rf,
            e_n,
            eps: eps_from_rational(rf, e_n, 1, 100_000).expect("toy eps"),
            nd,
            ns: 12,
            fx,
            f: 21,
            sb_t: 66,
            field_id: <E as ChallengeField>::FIELD_ID,
            rel: REL_E15,
            rb_in: 0,
        }
    }
}

impl ModeTParams {
    pub fn production() -> Self {
        ModeTParams::derive(ModeTInputs::production()).expect("production parameters pass")
    }

    pub fn toy(nd: u32) -> Self {
        ModeTParams::derive(ModeTInputs::toy(nd)).expect("toy parameters pass")
    }

    /// The production parameters of statement byte `byte` ([`ModeTInputs::production_at`]).
    pub fn production_at(byte: u8) -> Self {
        ModeTParams::derive(ModeTInputs::production_at(byte)).expect("production parameters pass")
    }

    /// `floor(4N / (2^(RB + 1) - 1)^2) + 1`: the least `q` with an accepted row at relation 2.
    pub fn m_min(&self) -> u128 {
        let d = pw(self.rb + 1) - 1;
        self.four_n() / (d * d) + 1
    }

    pub fn four_n(&self) -> u128 {
        1u128 << (self.inp.e_n + 2)
    }

    pub fn m_max(&self) -> u128 {
        pw(self.qb) - 1 + self.inp.eps as u128
    }

    /// `4 2^(2VB) + 2^(VB+RB+3) + 4 2^(VB+SB2) + 2^(VB+3) + 2^(2 SB2) + 2^(SB2+1)`, saturating.
    pub fn b_max(&self) -> u128 {
        let (vb, rb, sb2) = (self.vb, self.rb, self.sb2);
        [
            4u128.saturating_mul(pw(2 * vb)),
            pw(vb + rb + 3),
            4u128.saturating_mul(pw(vb + sb2)),
            pw(vb + 3),
            pw(2 * sb2),
            pw(sb2 + 1),
        ]
        .iter()
        .fold(0u128, |a, &b| a.saturating_add(b))
    }

    /// `log2(p) - log2(B_max + 2^W)`: the margin of P6 in bits.
    pub fn margin_bits(&self) -> f64 {
        (P as f64).log2() - (self.b_max().saturating_add(pw(self.w)) as f64).log2()
    }

    /// Derive every value, in the order of 10.x.3: P0, P1, P2, then the widths.
    pub fn derive(inp: ModeTInputs) -> Result<Self, ParamFail> {
        let rel2 = inp.rel == REL_RSB;
        if inp.rel != REL_E15 && !rel2 {
            return Err(ParamFail::R0);
        }
        if inp.e_n < 2 * inp.rf || inp.e_n > 61 {
            return Err(ParamFail::P0);
        }
        if inp.nd == 0 || inp.nd > 20 {
            return Err(ParamFail::P10);
        }
        let sh_i = 2 * inp.rf as i64 + inp.nd as i64 + 2 * inp.fx as i64 - inp.e_n as i64;
        if sh_i < 0 {
            return Err(ParamFail::P1);
        }
        if !rel2 && inp.eps == 0 {
            return Err(ParamFail::P2);
        }
        if rel2 && inp.eps != 0 {
            return Err(ParamFail::P2b);
        }
        if rel2 && !(2..=24).contains(&inp.rb_in) {
            return Err(ParamFail::P11);
        }
        let sh = sh_i as u32;
        if sh > 62 || inp.sb_t <= sh || inp.sb_t - sh > 62 {
            return Err(ParamFail::P9);
        }
        let qb = inp.sb_t - sh;
        let four_n = 1u128 << (inp.e_n + 2);
        let n = 1u128 << inp.e_n;
        let m_max = (1u128 << qb) - 1 + inp.eps as u128;
        // Relation 2: RB is a statement constant (r_of(4N, eps) divides by eps = 0).
        let rb = if rel2 { inp.rb_in } else { bitlen(r_of(four_n, inp.eps as u128)) };
        let sq = isqrt(m_max);
        let sb2 = bitlen(sq);
        let ws = bitlen(2 * sq);
        let (vb, w) = if rel2 {
            (bitlen(isqrt(n) + 3 * sq / 2 + 3), bitlen(16 * isqrt(n * m_max) + 16 + 16 * m_max))
        } else {
            (bitlen(isqrt(n) + sq / 2 + 1), bitlen(8 * isqrt(n * m_max) + 8 + 4 * m_max))
        };
        Ok(ModeTParams { inp, sh, qb, rb, sb2, ws, vb, w })
    }

    /// The whole screen: every derived value equals its formula, then P4 to F1.
    pub fn screen(&self) -> Result<(), ParamFail> {
        let d = ModeTParams::derive(self.inp)?;
        if d != *self {
            return Err(ParamFail::Derived);
        }
        self.screen_values(&[])
    }

    /// [`ModeTParams::screen`] plus the statement-byte checks R1 (relation of the byte) and R2
    /// (relation 2: `RB` is the row-scale mantissa bound of the byte). The verifier's screen.
    pub fn screen_at(&self, byte: u8) -> Result<(), ParamFail> {
        let d = ModeTParams::derive(self.inp)?;
        if d != *self {
            return Err(ParamFail::Derived);
        }
        if self.inp.rel != n3_rel_at(byte) {
            return Err(ParamFail::R1);
        }
        if self.inp.rel == REL_RSB && self.rb != crate::committed_rowscale::row_scale_mag_bits_at(byte) {
            return Err(ParamFail::R2);
        }
        self.screen_values(&[])
    }

    /// The checks on the stored values (no re-derivation). `off` switches checks off (a
    /// control: the planted value then passes that check).
    pub fn screen_values(&self, off: &[ParamFail]) -> Result<(), ParamFail> {
        let on = |c: ParamFail| !off.contains(&c);
        let i = &self.inp;
        let (four_n, m_max) = (1u128 << (i.e_n.min(118) + 2), self.m_max());
        if on(ParamFail::P4) && m_max > four_n {
            return Err(ParamFail::P4);
        }
        if on(ParamFail::P12) && i.rel == REL_RSB && self.m_min() > m_max {
            return Err(ParamFail::P12);
        }
        if on(ParamFail::P5) && pw(self.rb + self.sb2) >= P {
            return Err(ParamFail::P5);
        }
        if on(ParamFail::P6) && self.b_max().saturating_add(pw(self.w)) >= P {
            return Err(ParamFail::P6);
        }
        if on(ParamFail::P7) && four_n.saturating_add(1).saturating_add(pw(self.w)) >= P {
            return Err(ParamFail::P7);
        }
        if on(ParamFail::P8) && pw(2 * self.sb2 + 1).saturating_add(m_max).saturating_add(pw(self.ws)) >= P {
            return Err(ParamFail::P8);
        }
        if on(ParamFail::P9) && [self.sh, self.qb, self.rb, self.sb2, self.ws, self.vb, self.w, i.nd].iter().any(|&x| x > 62) {
            return Err(ParamFail::P9);
        }
        if on(ParamFail::P10) && i.nd == 0 {
            return Err(ParamFail::P10);
        }
        if on(ParamFail::T1) && i.fx != 21.min(i.f.saturating_add(7)) {
            return Err(ParamFail::T1);
        }
        if on(ParamFail::T2)
            && (pw(i.nd + self.sh) >= P || pw(i.nd + i.sb_t.saturating_sub(self.sh)) >= P)
        {
            return Err(ParamFail::T2);
        }
        if on(ParamFail::T3) && i.sb_t % 2 != 0 {
            return Err(ParamFail::T3);
        }
        if on(ParamFail::F1) && i.field_id != <E as ChallengeField>::FIELD_ID {
            return Err(ParamFail::F1);
        }
        if on(ParamFail::Limbs) && self.limb_counts() != [1, 2, 1, 1, 1, 1, 2, 3, 3] {
            return Err(ParamFail::Limbs);
        }
        if on(ParamFail::Ns) && (i.ns < NS_MIN || i.ns > NS_MAX) {
            return Err(ParamFail::Ns);
        }
        Ok(())
    }

    /// Limbs of the legs `r, q, c0, rem, s, Ls, v, L1, L2`: `ceil(width / 24)`.
    pub fn limb_counts(&self) -> [u32; 9] {
        [self.leaf0_width(), self.qb, self.inp.nd, self.sh, self.sb2, self.ws, self.vb, self.w, self.w].map(|w| w.div_ceil(24))
    }

    /// Width of leaf 0: `RB` (leaf `r`) at relation 1, `RB - 1` (leaf `(r - 1) / 2`) at relation 2.
    pub fn leaf0_width(&self) -> u32 {
        if self.inp.rel == REL_RSB { self.rb.saturating_sub(1) } else { self.rb }
    }

    /// The widths of the 15 range trees in leaf order, top limbs at `width - 24 (m - 1)`.
    pub fn range_widths(&self) -> [u32; NLEAF] {
        [
            self.leaf0_width(),
            24,
            self.qb.saturating_sub(24),
            self.inp.nd,
            self.sh,
            self.sb2,
            self.ws,
            24,
            self.vb.saturating_sub(24),
            24,
            24,
            self.w.saturating_sub(48),
            24,
            24,
            self.w.saturating_sub(48),
        ]
    }

    fn bytes(&self) -> Vec<u8> {
        let i = &self.inp;
        let mut b = Vec::new();
        for v in [
            i.rf as u64,
            i.e_n as u64,
            i.eps,
            i.nd as u64,
            i.ns as u64,
            i.fx as u64,
            i.f as u64,
            i.sb_t as u64,
            i.field_id as u64,
            self.sh as u64,
            self.qb as u64,
            self.rb as u64,
            self.sb2 as u64,
            self.ws as u64,
            self.vb as u64,
            self.w as u64,
        ] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        if i.rel == REL_RSB {
            b.extend_from_slice(&u64::from(i.rel).to_le_bytes());
        }
        b
    }

    /// The parameter bytes of the statement digest (16 u64 LE at relation 1, 17 at relation 2).
    pub fn param_bytes(&self) -> Vec<u8> {
        self.bytes()
    }
}

// ---------------------------------------------------------------- the public table columns

/// The 3 public table columns SQ0, SQ1, BIG over the 2^16 producer codes (derived by the
/// verifier from the bf16 table of the producing cast, never carried).
#[derive(Clone)]
pub struct ModeTTable {
    pub sq0: Vec<u64>,
    pub sq1: Vec<u64>,
    pub big: Vec<u8>,
    pub digest: [u8; 32],
}

impl std::fmt::Debug for ModeTTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ModeTTable {{ codes: {}, digest: {:02x?} }}", self.sq0.len(), &self.digest[..4])
    }
}

pub const NCODES: usize = 1 << 16;

impl ModeTTable {
    /// `VAL[k]` is the table column of the producer at its target frac `f`. `X = VAL 2^(fx - f)`
    /// must be an integer (T1).
    pub fn derive(p: &ModeTParams, val: &[i128]) -> Result<Self, ParamFail> {
        if val.len() != NCODES {
            return Err(ParamFail::T1);
        }
        let i = &p.inp;
        let lim = 1i128 << (i.sb_t / 2);
        let mask = (1u128 << p.sh) - 1;
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t table 2026-11-30");
        for v in [i.fx as u64, i.f as u64, p.sh as u64, i.sb_t as u64] {
            h.update(&v.to_le_bytes());
        }
        let (mut sq0, mut sq1, mut big) = (Vec::with_capacity(NCODES), Vec::with_capacity(NCODES), Vec::with_capacity(NCODES));
        for &v in val {
            h.update(&v.to_le_bytes());
            let x = if i.fx >= i.f {
                v.checked_mul(1i128 << (i.fx - i.f)).ok_or(ParamFail::T1)?
            } else {
                let d = i.f - i.fx;
                if d >= 100 || v % (1i128 << d) != 0 {
                    return Err(ParamFail::T1);
                }
                v >> d
            };
            if x.abs() < lim {
                let sq = (x * x) as u128;
                sq0.push((sq & mask) as u64);
                sq1.push((sq >> p.sh) as u64);
                big.push(0);
            } else {
                sq0.push(0);
                sq1.push(0);
                big.push(1);
            }
        }
        Ok(ModeTTable { sq0, sq1, big, digest: *h.finalize().as_bytes() })
    }

    /// W5: derive the 3 public columns directly from the layer-15 X3 bf16 [`CodeTable`] at frac `f`.
    /// Every empty code row (including all `e == 255` inf/NaN codes, `-0`, unused subnormals, and
    /// clipped rows) maps to `BIG = 1, SQ0 = SQ1 = 0` so special/unreachable codes are refused both
    /// by the cast lookup and by `sum_c BIG = 0`.
    pub fn from_code_table(p: &ModeTParams, ct: &CodeTable) -> Result<Self, ParamFail> {
        let i = &p.inp;
        if ct.q.ty != TYPE_BF16 || ct.q.f != i.f || ct.rows.len() != NCODES {
            return Err(ParamFail::T1);
        }
        let lim = 1i128 << (i.sb_t / 2);
        let mask = (1u128 << p.sh) - 1;
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t code table 2026-12-01");
        h.update(&ct.digest());
        for v in [i.fx as u64, i.f as u64, p.sh as u64, i.sb_t as u64] {
            h.update(&v.to_le_bytes());
        }
        let (mut sq0, mut sq1, mut big) =
            (Vec::with_capacity(NCODES), Vec::with_capacity(NCODES), Vec::with_capacity(NCODES));
        for row in &ct.rows {
            if row.is_empty() {
                sq0.push(0);
                sq1.push(0);
                big.push(1);
                continue;
            }
            let v = row.val as i128;
            let x = if i.fx >= i.f {
                v.checked_mul(1i128 << (i.fx - i.f)).ok_or(ParamFail::T1)?
            } else {
                let d = i.f - i.fx;
                if d >= 100 || v % (1i128 << d) != 0 {
                    return Err(ParamFail::T1);
                }
                v >> d
            };
            if x.abs() < lim {
                let sq = (x * x) as u128;
                sq0.push((sq & mask) as u64);
                sq1.push((sq >> p.sh) as u64);
                big.push(0);
            } else {
                sq0.push(0);
                sq1.push(0);
                big.push(1);
            }
        }
        Ok(ModeTTable { sq0, sq1, big, digest: *h.finalize().as_bytes() })
    }

    /// `SQ0(k) + lambda_1 SQ1(k) + lambda_2 BIG(k)` for every code.
    pub fn g_by_code(&self, l1: E, l2: E) -> Vec<E> {
        (0..NCODES).map(|k| e_u(self.sq0[k]) + l1 * e_u(self.sq1[k]) + l2 * e_u(self.big[k] as u64)).collect()
    }
}

// ---------------------------------------------------------------- statement and wire

/// The public statement of the certificate (the verifier's own values).
#[derive(Clone, Debug)]
pub struct N3ModeTStmt {
    pub byte: u8,
    /// Part 4 (HeadNorm) is still on the clear list at 0xF5: Mode T is then inert there.
    pub head_norm_listed: bool,
    /// The layer that holds the certificate, `n_layers - 1`.
    pub layer: u16,
    pub n_layers: u16,
    /// The slot of the scale column; the head slot is 0.
    pub slot: u32,
    pub root: [u8; 32],
    pub params: ModeTParams,
    pub table: Arc<ModeTTable>,
}

impl N3ModeTStmt {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t statement 2026-11-30");
        h.update(&[self.byte, self.head_norm_listed as u8]);
        h.update(&self.layer.to_le_bytes());
        h.update(&self.n_layers.to_le_bytes());
        h.update(&self.slot.to_le_bytes());
        h.update(&self.root);
        h.update(&self.params.bytes());
        h.update(&self.table.digest);
        *h.finalize().as_bytes()
    }

    pub fn ns(&self) -> usize {
        self.params.inp.ns as usize
    }

    pub fn nd(&self) -> usize {
        self.params.inp.nd as usize
    }
}

/// The exact keys: 0xF6 always, 0xF5 only when HeadNorm is off the clear list.
pub fn engaged(byte: u8, head_norm_listed: bool) -> bool {
    is_v6zk(byte) || (is_c1b(byte) && !head_norm_listed)
}

/// The certificate wire: 2 masked units. No `T_tau`, no clear column value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct N3ModeTCert {
    pub byte: u8,
    pub layer: u16,
    pub slot: u32,
    pub ns: usize,
    pub root: [u8; 32],
    pub tie: UnitProof,
    pub bind: UnitProof,
}

impl N3ModeTCert {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t wire 2026-11-30");
        h.update(&[self.byte]);
        h.update(&self.layer.to_le_bytes());
        h.update(&self.slot.to_le_bytes());
        h.update(&(self.ns as u64).to_le_bytes());
        h.update(&self.root);
        for u in [&self.tie, &self.bind] {
            h.update(&[u.mu_t.is_some() as u8]);
            if let Some(m) = u.mu_t {
                h.update(&ext_bytes(&[m]));
            }
            for m in &u.msgs {
                h.update(&(m.len() as u64).to_le_bytes());
                h.update(&ext_bytes(m));
            }
            h.update(&(u.finals.len() as u64).to_le_bytes());
            h.update(&ext_bytes(&u.finals));
        }
        *h.finalize().as_bytes()
    }
}

/// Layer `L - 1` wire certificate alias (`W1`, `N3FinalProof { tie, bind } = N3ModeTCert`).
pub type N3FinalProof = N3ModeTCert;

/// The leaf claims of the 15 range trees of layer `L - 1` at the common point `zeta` (from the
/// layer range batch, never from the certificate wire).
///
/// * `Clear`: clear `lambda_t = l_t~(zeta)` values. Allowed ONLY at `0xF5` when Parts 9/11 are
///   still listed (`!is_v6zk(byte)`). REFUSED by name (`N3Name::ModeTClearLeaf`) at exact `0xF6`.
/// * `Masked`: masked RTIE offset form `a_lambda[t] = l_t~(zeta) + kappa_lambda[t] * m_leaf[t]`,
///   with each `m_leaf[t]` homed at `masks[t]` and read ONCE by `SIGMA_B`. Required at `0xF6`
///   (and also accepted at `0xF5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeafInput {
    Clear {
        zeta: Vec<E>,
        lambda: Vec<E>,
    },
    Masked {
        zeta: Vec<E>,
        a_lambda: Vec<E>,
        kappa_lambda: Vec<E>,
        masks: Vec<MaskId>,
    },
}

impl LeafInput {
    pub fn zeta(&self) -> &[E] {
        match self {
            LeafInput::Clear { zeta, .. } | LeafInput::Masked { zeta, .. } => zeta,
        }
    }

    pub fn is_masked(&self) -> bool {
        matches!(self, LeafInput::Masked { .. })
    }

    pub fn leaf_values(&self) -> &[E] {
        match self {
            LeafInput::Clear { lambda, .. } => lambda,
            LeafInput::Masked { a_lambda, .. } => a_lambda,
        }
    }

    pub fn masks(&self) -> Option<&[MaskId]> {
        match self {
            LeafInput::Clear { .. } => None,
            LeafInput::Masked { masks, .. } => Some(masks),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupLeaf {
    pub zeta: Vec<E>,
    pub w: Vec<E>,
    pub claim: E,
    pub m_q: [(u32, E); 2],
}

impl GroupLeaf {
    pub fn masks(&self) -> [MaskId; 2] {
        [MaskId::N3(M_GRP0), MaskId::N3(M_GRP0 + 1)]
    }
}

/// Absorb the group leaf claim (`zeta`, `w`, `claim`, the 2 mask coefficients; never a mask value).
pub fn absorb_group_leaf<F: FsChain>(tr: &mut F, g: &GroupLeaf) {
    absorb_ext(tr, T_LEAF, &g.zeta);
    absorb_ext(tr, T_LEAF, &g.w);
    absorb_ext(tr, T_LEAF, &[g.claim, g.m_q[0].1, g.m_q[1].1]);
}

#[derive(Clone, Copy)]
enum LeafRef<'a> {
    Std(&'a LeafInput),
    Group(&'a GroupLeaf),
}

impl LeafRef<'_> {
    fn zeta(&self) -> &[E] {
        match self {
            LeafRef::Std(l) => l.zeta(),
            LeafRef::Group(g) => &g.zeta,
        }
    }
}

/// A range tree the layer batch discharges: every leaf is in `[0, 2^width)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeSpec {
    pub tree: usize,
    pub width: u32,
}

/// The sink claim for the layer-15 bf16 family: `G~(rho) + kappa m_G = a_g` where
/// `G = SQ0(k) + lambda_1 SQ1(k) + lambda_2 BIG(k)` over the producer code column `k`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkG {
    pub layer: u16,
    pub rho: Vec<E>,
    pub lambda1: E,
    pub lambda2: E,
    pub a_g: E,
    pub kappa: E,
    pub mask: MaskId,
}

#[derive(Clone, Debug)]
pub struct N3ModeTOut {
    pub claims: Vec<Claim>,
    pub sink: SinkG,
    pub ranges: Vec<RangeSpec>,
    pub digest: [u8; 32],
    pub root: [u8; 32],
    pub layer: u16,
    /// Verified statement `nd` (`log2(d_model)`), used to bind exact `SIGMA_T` round count.
    pub nd: u32,
    /// Verified statement `sh` (`SQ0` split shift, `23` at production), used to bind `XCLOSE_Z` `2^sh`.
    pub sh: u32,
    seal: (),
}

impl N3ModeTOut {
    /// Convert this verified, sealed Mode T output into a sealed [`N3Out`] for `O_end` / Part 7
    /// compatibility (`OEndExpect::from_n3` / `p7_note_n3`). Uses child-module access to `N3Out`'s
    /// private seal, so an unverified caller can never forge an `N3Out`.
    pub fn to_n3_out(&self) -> N3Out {
        self.to_n3_out_with_root(self.root)
    }

    /// W0B-4 / P2-E: sealed [`N3Out`] binding the verified Mode T `digest` alongside the
    /// `classa_p7` boundary root (`v.boundary_record().root`), while `N3ModeTStmt.root` holds
    /// the layer-15 `C2P_MAIN(15)` root.
    pub fn to_n3_out_with_root(&self, root: [u8; 32]) -> N3Out {
        N3Out {
            lambda: self.claims.clone(),
            ranges: Vec::new(),
            digest: self.digest,
            root,
            seal: (),
        }
    }

    /// Canonical `root || digest` binding bytes matching `N3Out::bind_bytes` and `OEndExpect::bind_bytes`.
    pub fn bind_bytes(&self) -> Vec<u8> {
        let mut v = self.root.to_vec();
        v.extend_from_slice(&self.digest);
        v
    }
}

pub fn required_ranges(p: &ModeTParams) -> Vec<RangeSpec> {
    p.range_widths().iter().enumerate().map(|(tree, &width)| RangeSpec { tree, width }).collect()
}

// ---------------------------------------------------------------- cells, leaves

/// The cell of column `j` at row `i`: `r` is the existing slot-0 row scale.
pub fn col_cell(j: usize, i: u32) -> Cell {
    match j {
        0 => Cell::Rs(i),
        1 => Cell::N3(N3Col::A1, i),
        2 => Cell::N3(N3Col::C0, i),
        3 => Cell::N3(N3Col::Rem, i),
        4 => Cell::N3(N3Col::S, i),
        5 => Cell::N3(N3Col::Ql0, i),
        6 => Cell::N3(N3Col::Vl0, i),
        7 => Cell::N3(N3Col::L1l0, i),
        8 => Cell::N3(N3Col::L1l1, i),
        9 => Cell::N3(N3Col::L2l0, i),
        10 => Cell::N3(N3Col::L2l1, i),
        11 => Cell::N3(N3Col::Asq, i),
        _ => panic!("column index"),
    }
}

pub const COL_NAMES: [&str; NCOLS] = ["r", "A1", "c0", "rem", "s", "q_l0", "v_l0", "L1_l0", "L1_l1", "L2_l0", "L2_l1", "A_sq"];
pub const LEAF_NAMES: [&str; NLEAF] =
    ["r", "q_0", "q_1", "c0", "rem", "s", "Ls", "v_0", "v_1", "L1_0", "L1_1", "L1_2", "L2_0", "L2_1", "L2_2"];

/// The constants of the leaf polynomials in `E`.
#[derive(Clone, Copy)]
pub struct KE {
    eps: E,
    four_n: E,
    inv24: E,
    inv48: E,
    c24: E,
    rel2: bool,
    inv2: E,
}

impl KE {
    pub fn new(p: &ModeTParams) -> Self {
        KE {
            eps: e_u(p.inp.eps),
            four_n: e_u(p.four_n() as u64),
            inv24: pow2_inv(24),
            inv48: pow2_inv(48),
            c24: e_u(1 << 24),
            rel2: p.inp.rel == REL_RSB,
            inv2: pow2_inv(1),
        }
    }
}

/// The zero-test of the extra column: `A_sq - (2r - 1)^2` (relation 1), `A_sq - (2r - 3)^2` (relation 2).
pub fn dzero_e(k: &KE, c: &[E; NCOLS]) -> E {
    let a = e_u(2) * c[0] - if k.rel2 { e_u(3) } else { E::one() };
    c[11] - a * a
}

/// The 15 leaf polynomials of the committed columns (E-15 10.x.4, top limbs virtual).
pub fn leaves_e(k: &KE, c: &[E; NCOLS]) -> [E; NLEAF] {
    let [r, a1, c0, rem, s, ql0, vl0, l1l0, l1l1, l2l0, l2l1, asq] = *c;
    let q = a1 + c0;
    let m = q + k.eps;
    let v = r * s;
    let ls = s * s + s + s - m;
    let am = asq * m;
    let l1 = k.four_n - am;
    // Relation 2: L2 = A_sq m + 16 r m - 8 m - 4N - 1 = (2r + 1)^2 m - 4N - 1 with A_sq = (2r - 3)^2.
    let l2 = if k.rel2 { am + e_u(16) * r * m - e_u(8) * m } else { am + e_u(8) * r * m } - k.four_n - E::one();
    [
        if k.rel2 { (r - E::one()) * k.inv2 } else { r },
        ql0,
        (q - ql0) * k.inv24,
        c0,
        rem,
        s,
        ls,
        vl0,
        (v - vl0) * k.inv24,
        l1l0,
        l1l1,
        (l1 - l1l0 - l1l1 * k.c24) * k.inv48,
        l2l0,
        l2l1,
        (l2 - l2l0 - l2l1 * k.c24) * k.inv48,
    ]
}

// ---------------------------------------------------------------- shapes and summands

/// The tie unit: atoms `[eq, G, Z]`, `G` raised at `n - 2`, `Z` at `n - 1` (row coordinates).
pub fn tie_shape(nd: usize, ns: usize) -> Shape {
    let n = nd + ns;
    Shape { n, base_deg: 2, t: vec![None, Some(n - 2), Some(n - 1)] }
}

/// The bind unit: atoms `[eq, r, A1, c0, rem, s, q_l0, v_l0, L1_l0, L1_l1, L2_l0, L2_l1, A_sq]`,
/// the 12 columns raised at the coordinates `0..=11`. Every raised round has degree 5.
pub fn bind_shape(ns: usize) -> Shape {
    let mut t = vec![None];
    t.extend((0..NCOLS).map(Some));
    Shape { n: ns, base_deg: 4, t }
}

fn tie_value(inv_nd: E, eq: E, g: E, z: E) -> E {
    eq * (g - inv_nd * z)
}

fn bind_value(k: &KE, delta: &[E], eq: E, fin: &[E]) -> E {
    let c: [E; NCOLS] = fin[..NCOLS].try_into().expect("12 finals");
    let lv = leaves_e(k, &c);
    let mut acc = delta[NLEAF] * dzero_e(k, &c);
    for t in 0..NLEAF {
        acc += delta[t] * lv[t];
    }
    eq * acc
}

#[cfg(any(test, feature = "test-support"))]
fn bind_value_no_d(k: &KE, delta: &[E], eq: E, fin: &[E]) -> E {
    let c: [E; NCOLS] = fin[..NCOLS].try_into().expect("12 finals");
    let lv = leaves_e(k, &c);
    let mut acc = E::zero();
    for t in 0..NLEAF {
        acc += delta[t] * lv[t];
    }
    eq * acc
}

// ---------------------------------------------------------------- the chain and the verifier

/// The standalone chain: seeded from the statement, the leaf claims absorbed. Attached to
/// layer 15 the caller passes its own chain `C_15` to [`verify_n3_mode_t_on`] (which absorbs
/// `T_STMT || st.digest()` at entry before `T_TAU`).
pub fn n3_mode_t_chain(st: &N3ModeTStmt, leaf: &LeafInput) -> Blake3Chain {
    let mut tr = Blake3Chain::new(b"fasr n3 mode t certificate", 7, <E as ChallengeField>::FIELD_ID, &st.digest());
    absorb_leaf(&mut tr, leaf);
    tr
}

/// Absorb the leaf claims from the layer range batch onto `tr` (called once by the range batch,
/// never a second time by the certificate). Never absorbs any secret mask scalar.
pub fn absorb_leaf<F: FsChain>(tr: &mut F, leaf: &LeafInput) {
    match leaf {
        LeafInput::Clear { zeta, lambda } => {
            absorb_ext(tr, T_LEAF, zeta);
            absorb_ext(tr, T_LEAF, lambda);
        }
        LeafInput::Masked { zeta, a_lambda, kappa_lambda, .. } => {
            absorb_ext(tr, T_LEAF, zeta);
            absorb_ext(tr, T_LEAF, a_lambda);
            absorb_ext(tr, T_LEAF, kappa_lambda);
        }
    }
}

/// Header toggles for the controls (test builds only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hdr {
    Byte,
    Layer,
    Slot,
    Root,
    Shape,
    Params,
    /// P2-2 control: refuses `LeafInput::Clear` at exact `0xF6`.
    LeafForm,
}

/// Options of the verifier. Production has the default only.
#[derive(Clone, Copy, Debug, Default)]
pub struct VerifyOpts {
    off: u32,
    #[allow(dead_code)]
    eps_first: bool,
    #[allow(dead_code)]
    drop_d_term: bool,
}

#[cfg(any(test, feature = "test-support"))]
impl VerifyOpts {
    /// A control: the header check `h` is switched off.
    pub fn off_hdr(mut self, h: Hdr) -> Self {
        self.off |= 1 << h as u32;
        self
    }

    /// PLANTED: `eps` squeezed before `mu_t` (the r1 form), a verifier that accepts the wrong order.
    pub fn eps_first(mut self) -> Self {
        self.eps_first = true;
        self
    }

    /// PLANTED (P1-1 mutant control): drops `delta[15] * dzero_e(&c)` in `U_B`, making `A_sq` unbound.
    pub fn drop_d_term(mut self) -> Self {
        self.drop_d_term = true;
        self
    }
}

impl VerifyOpts {
    fn on(&self, h: Hdr) -> bool {
        self.off & (1 << h as u32) == 0
    }
}

#[cfg(any(test, feature = "test-support"))]
fn replay_eps_first<F: FsChain>(
    shape: &Shape,
    claim_run: E,
    p: &UnitProof,
    tr: &mut F,
) -> Result<crate::fasr_next::head_masked::UnitReplay, Refusal> {
    use crate::fasr_next::field::interp_at;
    let n = shape.n;
    let mu = p.mu_t.ok_or(Refusal::NoMuT)?;
    let ts: Vec<usize> = shape.t.iter().flatten().copied().collect();
    for (i, a) in ts.iter().enumerate() {
        if ts[..i].contains(a) || *a >= n {
            return Err(Refusal::SharedT);
        }
    }
    if p.msgs.len() != n {
        return Err(Refusal::RoundCount);
    }
    for (j, m) in p.msgs.iter().enumerate() {
        if m.len() != shape.deg(j) {
            return Err(Refusal::RoundLen);
        }
    }
    if p.finals.len() != shape.masked() {
        return Err(Refusal::FinalsCount);
    }
    let eps = E::challenge(tr, MSC_EPS);
    absorb_ext(tr, MSC_MU_T, &[mu]);
    let mut exp = eps * claim_run + mu;
    let mut r = Vec::with_capacity(n);
    for m in &p.msgs {
        let g0 = m[0];
        let mut evals = vec![g0, exp - g0];
        evals.extend_from_slice(&m[1..]);
        absorb_ext(tr, SC_ROUND, m);
        let rj = E::challenge(tr, SC_CH);
        exp = interp_at(&evals, rj).ok_or(Refusal::RoundLen)?;
        r.push(rj);
    }
    absorb_ext(tr, SC_FINALS, &p.finals);
    if ts.iter().any(|&t| kappa(r[t]).is_zero()) {
        return Err(Refusal::BooleanT);
    }
    Ok(crate::fasr_next::head_masked::UnitReplay { eps, r, expected_final: exp })
}

fn replay<F: FsChain>(
    o: &VerifyOpts,
    shape: &Shape,
    claim_run: E,
    p: &UnitProof,
    tr: &mut F,
) -> Result<crate::fasr_next::head_masked::UnitReplay, Refusal> {
    #[cfg(any(test, feature = "test-support"))]
    {
        if o.eps_first {
            return replay_eps_first(shape, claim_run, p, tr).map_err(map_unit_err);
        }
    }
    let _ = o;
    verify_unit(shape, claim_run, false, p, tr).map_err(map_unit_err)
}

fn map_unit_err(e: Refusal) -> Refusal {
    match e {
        Refusal::BooleanT => Refusal::N3(N3Name::ModeTKappa),
        other => other,
    }
}

/// Verify the certificate on its own chain.
pub fn verify_n3_mode_t(st: &N3ModeTStmt, leaf: &LeafInput, c: &N3ModeTCert) -> Result<N3ModeTOut, Refusal> {
    let mut tr = n3_mode_t_chain(st, leaf);
    verify_n3_mode_t_on(st, leaf, c, &mut tr, &VerifyOpts::default())
}

/// Verify on a given chain (the layer chain `C_15` once attached; the leaf claims must
/// already be absorbed by the caller). Absorbs `T_STMT || st.digest()` at entry before squeezing
/// `T_TAU` so any external chain `C_15` binds every statement field (P2-4).
pub fn verify_n3_mode_t_on<F: FsChain>(
    st: &N3ModeTStmt,
    leaf: &LeafInput,
    c: &N3ModeTCert,
    tr: &mut F,
    o: &VerifyOpts,
) -> Result<N3ModeTOut, Refusal> {
    verify_core(st, LeafRef::Std(leaf), c, tr, o)
}

/// The group form (R-RANGE-U, exact `0xF6` only) on `tr`: absorbs the group claim under `T_LEAF`,
/// then [`verify_n3_mode_t_on`] with `delta_t = w[t]` for the 15 trees (`delta_D` stays the 16th
/// `T_DELTA` draw), `zeta = z_lo`, `claim_b = S_pub - Q_hat` and `SIGMA_B` reading the 2 RP masks
/// with `-eps 2^-ns m_q[j].1` in place of the 15 RTIE leaf masks.
pub fn verify_n3_mode_t_group_on<F: FsChain>(
    st: &N3ModeTStmt,
    g: &GroupLeaf,
    c: &N3ModeTCert,
    tr: &mut F,
    o: &VerifyOpts,
) -> Result<N3ModeTOut, Refusal> {
    if !is_v6zk(st.byte) {
        return Err(Refusal::N3(N3Name::Byte));
    }
    absorb_group_leaf(tr, g);
    verify_core(st, LeafRef::Group(g), c, tr, o)
}

fn verify_core<F: FsChain>(
    st: &N3ModeTStmt,
    leaf: LeafRef<'_>,
    c: &N3ModeTCert,
    tr: &mut F,
    o: &VerifyOpts,
) -> Result<N3ModeTOut, Refusal> {
    let bad = |n: N3Name| Err(Refusal::N3(n));
    if o.on(Hdr::Byte) && (!engaged(st.byte, st.head_norm_listed) || c.byte != st.byte) {
        return bad(N3Name::Byte);
    }
    if o.on(Hdr::Params) && st.params.screen_at(st.byte).is_err() {
        return bad(N3Name::ModeTParams);
    }
    if o.on(Hdr::Layer) && (st.n_layers == 0 || st.layer + 1 != st.n_layers || c.layer != st.layer) {
        return bad(N3Name::ModeTLayer);
    }
    if o.on(Hdr::Slot) && (st.slot != 0 || c.slot != st.slot) {
        return bad(N3Name::Slot);
    }
    if o.on(Hdr::Root) && c.root != st.root {
        return bad(N3Name::Root);
    }
    // P2-2: at exact 0xF6, clear range-tree leaf claims are strictly forbidden; only the masked
    // RTIE leaf-claim form is accepted.
    match leaf {
        LeafRef::Std(l) if o.on(Hdr::LeafForm) && is_v6zk(st.byte) && !l.is_masked() => {
            return bad(N3Name::ModeTClearLeaf);
        }
        LeafRef::Group(_) if !is_v6zk(st.byte) => return bad(N3Name::Byte),
        _ => {}
    }
    let (nd, ns) = (st.nd(), st.ns());
    let n = nd + ns;
    if o.on(Hdr::Shape)
        && (c.ns != ns
            || leaf.zeta().len() != ns
            || !(NS_MIN as usize..=NS_MAX as usize).contains(&ns))
    {
        return bad(N3Name::ModeTShape);
    }
    match leaf {
        LeafRef::Group(g) => {
            if g.w.len() != NLEAF {
                return bad(N3Name::ModeTShape);
            }
            if g.m_q.iter().any(|(_, k)| k.is_zero()) {
                return bad(N3Name::ModeTKappa);
            }
            if g.m_q[0].0 == g.m_q[1].0 {
                return bad(N3Name::ModeTMask);
            }
        }
        LeafRef::Std(LeafInput::Clear { lambda, .. }) => {
            if o.on(Hdr::Shape) && lambda.len() != NLEAF {
                return bad(N3Name::ModeTShape);
            }
        }
        LeafRef::Std(LeafInput::Masked { a_lambda, kappa_lambda, masks, .. }) => {
            if o.on(Hdr::Shape)
                && (a_lambda.len() != NLEAF || kappa_lambda.len() != NLEAF || masks.len() != NLEAF)
            {
                return bad(N3Name::ModeTShape);
            }
            if kappa_lambda.iter().any(|k| k.is_zero()) {
                return bad(N3Name::ModeTKappa);
            }
            let mut seen = BTreeSet::new();
            for &m in masks {
                if is_internal_n3_mask(m) || !seen.insert(m) {
                    return bad(N3Name::ModeTMask);
                }
            }
        }
    }
    // P2-4: bind the full Mode T statement digest (byte, head_norm_listed, layer, n_layers, slot,
    // root, derived params, table digest) into the caller's chain before squeezing T_TAU.
    tr.absorb(T_STMT, &st.digest());
    let p = st.params;
    let k = KE::new(&p);
    // ---- N1: tau, lambda_1, lambda_2 after phase 1
    let tau = challenges::<E, _>(tr, T_TAU, ns);
    let lam = challenges::<E, _>(tr, T_LAMBDA, 2);
    let (l1, l2) = (lam[0], lam[1]);
    // ---- U_T: running claim 0 (T_tau is not on the wire), mu_t absorbed before eps
    let tie_sh = tie_shape(nd, ns);
    let tie = replay(o, &tie_sh, E::zero(), &c.tie, tr)?;
    // ---- N5: delta_t after the leaf claims and the tie
    let mut delta = challenges::<E, _>(tr, T_DELTA, NDELTA);
    let mut claim_b = E::zero();
    match leaf {
        LeafRef::Std(l) => {
            let leaf_vals = l.leaf_values();
            for t in 0..NLEAF {
                claim_b += delta[t] * leaf_vals[t];
            }
        }
        LeafRef::Group(g) => {
            delta[..NLEAF].copy_from_slice(&g.w);
            claim_b = g.claim;
        }
    }
    let bind_sh = bind_shape(ns);
    let bind = replay(o, &bind_sh, claim_b, &c.bind, tr)?;
    let mut claims: Vec<Claim> = Vec::new();
    // ---- U_T closing: SIGMA_T, sink, XCLOSE_Z
    let inv_nd = pow2_inv(nd);
    {
        let (a_g, a_z) = (c.tie.finals[0], c.tie.finals[1]);
        let rho = &tie.r;
        let eq_pub = eq_eval(&tau, &rho[nd..]).ok_or(Refusal::StmtShape)?;
        let val = tie_value(inv_nd, eq_pub, a_g, a_z);
        claims.push(Claim {
            kind: ClaimKind::N3Sigma(K_TIE),
            form: form_h_at(UnitId::N3(U_TIE), &tie_sh.degs(), rho),
            value: tie.expected_final - tie.eps * val,
        });
        let mut fz = LinForm::new();
        let two_sh = e_u(1u64 << p.sh);
        for (i, &q) in eq_tab(&rho[nd..]).iter().enumerate() {
            fz.add(col_cell(2, i as u32), q * two_sh);
            fz.add(col_cell(3, i as u32), q);
            fz.add(col_cell(1, i as u32), q * l1);
        }
        fz.add(Cell::Mask(MaskId::N3(M_Z)), kappa(rho[n - 1]));
        claims.push(Claim { kind: ClaimKind::N3Link(K_XZ), form: fz, value: a_z });
    }
    let rho_t = &tie.r;
    let sink = SinkG {
        layer: st.layer,
        rho: rho_t.clone(),
        lambda1: l1,
        lambda2: l2,
        a_g: c.tie.finals[0],
        kappa: kappa(rho_t[n - 2]),
        mask: MaskId::N3(M_G),
    };
    // ---- U_B closing: SIGMA_B (plus masked RTIE leaf-mask terms when Masked) and 12 XCLOSE_B
    {
        let rho = &bind.r;
        let eq_pub = eq_eval(leaf.zeta(), rho).ok_or(Refusal::StmtShape)?;
        #[cfg(any(test, feature = "test-support"))]
        let val = if o.drop_d_term {
            bind_value_no_d(&k, &delta, eq_pub, &c.bind.finals)
        } else {
            bind_value(&k, &delta, eq_pub, &c.bind.finals)
        };
        #[cfg(not(any(test, feature = "test-support")))]
        let val = bind_value(&k, &delta, eq_pub, &c.bind.finals);
        let mut form_b = form_h_at(UnitId::N3(U_BIND), &bind_sh.degs(), rho);
        let scale = bind.eps * pow2_inv(ns);
        match leaf {
            LeafRef::Std(LeafInput::Masked { kappa_lambda, masks, .. }) => {
                for t in 0..NLEAF {
                    form_b.add(Cell::Mask(masks[t]), scale * delta[t] * kappa_lambda[t]);
                }
            }
            LeafRef::Std(LeafInput::Clear { .. }) => {}
            LeafRef::Group(g) => {
                for (m, &(_, k)) in g.masks().into_iter().zip(&g.m_q) {
                    form_b.add(Cell::Mask(m), -(scale * k));
                }
            }
        }
        claims.push(Claim {
            kind: ClaimKind::N3Sigma(K_BIND),
            form: form_b,
            value: bind.expected_final - bind.eps * val,
        });
        let eqr = eq_tab(rho);
        for j in 0..NCOLS {
            let mut f = LinForm::new();
            for (i, &q) in eqr.iter().enumerate() {
                f.add(col_cell(j, i as u32), q);
            }
            f.add(Cell::Mask(MaskId::N3(M_COL0 + j as u8)), kappa(rho[j]));
            claims.push(Claim { kind: ClaimKind::N3Link(K_XB0 + j as u8), form: f, value: c.bind.finals[j] });
        }
    }
    Ok(N3ModeTOut {
        claims,
        sink,
        ranges: required_ranges(&p),
        digest: c.digest(),
        root: st.root,
        layer: st.layer,
        nd: p.inp.nd,
        sh: p.sh,
        seal: (),
    })
}

fn is_internal_n3_mask(m: MaskId) -> bool {
    matches!(m, MaskId::N3(id) if (M_G..M_G + NMASK as u8).contains(&id))
}

/// Production refusal mapping for each Mode T claim kind discharged at `O_end` (P3-4).
pub fn refusal_for_claim(kind: ClaimKind) -> Refusal {
    match kind {
        ClaimKind::N3Sigma(K_TIE) => Refusal::N3(N3Name::ModeTTie),
        ClaimKind::N3Sigma(_) => Refusal::N3(N3Name::ModeTBind),
        _ => Refusal::N3(N3Name::ModeTClose),
    }
}

/// Production READ_ONCE audit on a verified Mode T claim set:
/// * `LeafInput::Clear`: each of the 14 internal masks (`M_G..M_COL0+11`) read once.
/// * `LeafInput::Masked`: each of the 14 internal masks AND each of the 15 RTIE leaf masks read
///   once in Mode T's claim set (13 internal + 15 leaf masks in `claims`, `m_G` in `sink`).
pub fn check_mask_once_prod(claims: &[Claim], sink: &SinkG, leaf: &LeafInput) -> Result<(), Refusal> {
    mask_once(claims, sink, leaf.masks().unwrap_or(&[]))
}

/// [`check_mask_once_prod`] for the group form: the 14 internal masks and the 2 RP `G_N3` masks.
pub fn check_mask_once_group(claims: &[Claim], sink: &SinkG, g: &GroupLeaf) -> Result<(), Refusal> {
    mask_once(claims, sink, &g.masks())
}

fn mask_once(claims: &[Claim], sink: &SinkG, extra: &[MaskId]) -> Result<(), Refusal> {
    let mut m = read_counts(claims, is_mask_cell);
    *m.entry(Cell::Mask(sink.mask)).or_insert(0) += 1;
    let mut want: Vec<Cell> = (0..NMASK as u8).map(|k| Cell::Mask(MaskId::N3(M_G + k))).collect();
    want.extend(extra.iter().map(|&id| Cell::Mask(id)));
    if m.len() == want.len() && want.iter().all(|c| m.get(c) == Some(&1)) {
        Ok(())
    } else {
        Err(Refusal::N3(N3Name::ModeTMask))
    }
}

// ---------------------------------------------------------------- live Layer-15 & O_end wiring (W1..W7)

/// Live wire/verifier presence predicate (W1/W2 + Step C):
/// - `0x04`, `0xF4`, `0xF5`: strictly `false` (0 wire bytes, 0 chain events).
/// - `0xF6`: layer `n_layers - 1` only.
/// - `0xF7` (Step C): every layer `0..n_layers` (`X3(l)` in `LayerProof::n3_final`).
pub fn n3_final_required_at(byte: u8, layer: usize, n_layers: usize) -> bool {
    if is_v7zk(byte) {
        n_layers > 0 && layer < n_layers
    } else {
        is_v6zk(byte) && n_layers > 0 && layer + 1 == n_layers
    }
}

/// Wire decoder predicate for `LayerProof::n3_final` in reverse model order (`wire_idx == 0` is
/// layer `L - 1`, `proof_wire.rs`): 0 bytes on `0x04`/`0xF4`/`0xF5`, `wire_idx == 0` on `0xF6`,
/// and every layer on `0xF7`.
pub fn n3_final_wire_now(byte: u8, wire_idx: usize) -> bool {
    if is_v7zk(byte) {
        true
    } else {
        is_v6zk(byte) && wire_idx == 0
    }
}

/// Live presence predicate for `LayerProof::n3_x2` (`X2(l)` Mode T v2): strictly `0xF7` on every
/// layer `0..n_layers`, and `false` on `0xF6` and all earlier statement bytes.
pub fn n3_x2_required_at(byte: u8, layer: usize, n_layers: usize) -> bool {
    is_v7zk(byte) && n_layers > 0 && layer < n_layers
}

/// Wire decoder predicate for `LayerProof::n3_x2`: strictly `is_v7zk(byte)` (0 bytes at `0xF6`).
pub fn n3_x2_wire_now(byte: u8, _wire_idx: usize) -> bool {
    is_v7zk(byte)
}

/// Check that the presence of `LayerProof::n3_final` matches the statement byte and layer index.
/// At `0x04`, `0xF4`, `0xF5`: `present == false` is `Ok(())`, unexpected `present == true` is
/// refused by `N3Name::ModeTPresence`. At `0xF6`: layer `L - 1` requires `Some`, layers `< L - 1`
/// require `None`. At `0xF7`: every layer `0..n_layers` requires `Some`.
pub fn check_n3_final_presence(byte: u8, layer: usize, n_layers: usize, present: bool) -> Result<(), Refusal> {
    if present == n3_final_required_at(byte, layer, n_layers) {
        Ok(())
    } else {
        Err(Refusal::N3(N3Name::ModeTPresence))
    }
}

/// Check that the presence of `LayerProof::n3_x2` matches the statement byte and layer index.
/// At `0xF7`: every layer `0..n_layers` requires `Some`. At every other byte (including `0xF6`):
/// `present == false` is required and `Some` is refused by `N3Name::ModeTPresence`.
pub fn check_n3_x2_presence(byte: u8, layer: usize, n_layers: usize, present: bool) -> Result<(), Refusal> {
    if present == n3_x2_required_at(byte, layer, n_layers) {
        Ok(())
    } else {
        Err(Refusal::N3(N3Name::ModeTPresence))
    }
}

/// W6 / HN6 pre-head guard at exact `0xF6`: HeadNorm must be off the clear list, and the revealed
/// head row-scale certificate and `x_final_batch` must be absent. Inert at every other byte.
pub fn check_hn6_pre_head(
    byte: u8,
    head_norm_listed: bool,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
) -> Result<(), Refusal> {
    if !is_v6zk(byte) {
        return Ok(());
    }
    if head_norm_listed {
        return Err(Refusal::N3(N3Name::Byte));
    }
    if has_rowscale_cert || has_x_final_batch {
        return Err(Refusal::N3(N3Name::RevealedRowscaleCert));
    }
    Ok(())
}

/// Summary left by layer 15's verified Mode T certificate for `O_end` / Part 7 reconciliation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct N3ModeTNote {
    pub layer: u16,
    pub root: [u8; 32],
    pub digest: [u8; 32],
    pub n_claims: usize,
    pub n_ranges: usize,
    pub sink_layer: u16,
    pub oend_expect: OEndExpect,
}

/// Named refusal when `reconcile_oend` sees any undischarged Mode T claim, sink, or range tree.
pub const NAME_N3_DUTY_OPEN: &str =
    "N3 Mode T: reconcile_oend with an undischarged claim, sink or range duty";
/// Named refusal when an RTIE leaf mask cell is read more than once.
pub const NAME_N3_LEAF_READONCE: &str = "Mode T N3 RTIE leaf mask read more than once";
/// Named refusal for a cross-oracle Mode T linear claim (Oracle 1 column + Oracle 6 mask).
pub const NAME_N3_CROSS_ORACLE: &str =
    "Mode T N3 cross-oracle claim (Oracle 1 main(15) column + Oracle 6 O_end mask)";

/// Total Mode T linear claims (`SIGMA_T`, `XCLOSE_Z`, `SIGMA_B`, `XCLOSE_B[0..12]`).
pub const N_MODE_T_CLAIMS: usize = NCOLS + 3;
/// Total live discharge duties tracked by `reconcile_oend`: 15 claims + 1 sink + 15 range trees.
pub const N_MODE_T_DUTIES: usize = N_MODE_T_CLAIMS + 1 + NLEAF;

/// Per-proof discharge ledger of Mode T duties (linear claims, 1 layer-15 sink, range trees).
/// Mode T v1 (`0xF6`) uses `(15, 15)` (31 duties); Mode T v2 (`0xF7`) uses `(111, 85)` (197 duties).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct N3DutyLedger {
    pub claims: Vec<bool>,
    pub sink: bool,
    pub ranges: Vec<bool>,
}

impl Default for N3DutyLedger {
    fn default() -> Self {
        N3DutyLedger::new_v1()
    }
}

impl N3DutyLedger {
    /// Construct a fresh open ledger for `n_claims` linear claims, 1 sink, and `n_ranges` range trees.
    pub fn new(n_claims: usize, n_ranges: usize) -> Self {
        N3DutyLedger {
            claims: vec![false; n_claims],
            sink: false,
            ranges: vec![false; n_ranges],
        }
    }

    /// Construct a fresh open v1 (`0xF6`) 31-duty ledger (`15` claims, `1` sink, `15` ranges).
    pub fn new_v1() -> Self {
        N3DutyLedger::new(N_MODE_T_CLAIMS, NLEAF)
    }

    /// True iff all claims, the sink, and all range trees have been discharged.
    pub fn all_discharged(&self) -> bool {
        self.claims.iter().all(|&d| d) && self.sink && self.ranges.iter().all(|&d| d)
    }

    /// Number of currently discharged duties.
    pub fn discharged_count(&self) -> usize {
        self.claims.iter().filter(|&&d| d).count()
            + usize::from(self.sink)
            + self.ranges.iter().filter(|&&d| d).count()
    }

    /// First undischarged duty description, if any.
    pub fn first_open(&self) -> Option<String> {
        for (i, &d) in self.claims.iter().enumerate() {
            if !d {
                return Some(format!("claim[{i}]"));
            }
        }
        if !self.sink {
            return Some("sink".to_string());
        }
        for (t, &d) in self.ranges.iter().enumerate() {
            if !d {
                return Some(format!("range[{t}]"));
            }
        }
        None
    }
}

/// R2-P3-5: derive the 15 RTIE leaf `kappa_lambda[t] = kappa(r_leaves[t])` values on the verifier
/// from the RTIE verifier-side leaf challenges (never trusting wire-supplied `kappa_lambda`).
pub fn derive_rtie_kappa_lambda(r_leaves: &[E]) -> Result<Vec<E>, Refusal> {
    if r_leaves.len() != NLEAF {
        return Err(Refusal::N3(N3Name::ModeTShape));
    }
    let mut out = Vec::with_capacity(NLEAF);
    for &r in r_leaves {
        let k = kappa(r);
        if k.is_zero() {
            return Err(Refusal::N3(N3Name::ModeTKappa));
        }
        out.push(k);
    }
    Ok(out)
}

/// R2-P3-5: verify that a masked `LeafInput` carries the exact verifier-derived `kappa_lambda`
/// (refuses any wire-tampered or clear `LeafInput` with `N3Name::ModeTKappa` / `ModeTClearLeaf`).
pub fn verify_leaf_kappa_derived(leaf: &LeafInput, expected_kappa: &[E]) -> Result<(), Refusal> {
    if expected_kappa.len() != NLEAF {
        return Err(Refusal::N3(N3Name::ModeTShape));
    }
    match leaf {
        LeafInput::Clear { .. } => Err(Refusal::N3(N3Name::ModeTClearLeaf)),
        LeafInput::Masked { kappa_lambda, .. } => {
            if kappa_lambda.len() != NLEAF {
                return Err(Refusal::N3(N3Name::ModeTShape));
            }
            for (&got, &want) in kappa_lambda.iter().zip(expected_kappa.iter()) {
                if want.is_zero() || got != want {
                    return Err(Refusal::N3(N3Name::ModeTKappa));
                }
            }
            Ok(())
        }
    }
}

/// Per-proof discharge ledger for the direct Oracle-6 `x0(gather)` Mode T v2 certificate at `0xF7`
/// (`107` linear claims + `2` RTIE range instances).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct N3X0DutyLedger {
    pub claims: Vec<bool>,
    pub rtie: [bool; 2],
    pub digest: [u8; 32],
    pub root: [u8; 32],
}

impl N3X0DutyLedger {
    pub fn new(n_claims: usize, digest: [u8; 32], root: [u8; 32]) -> Self {
        N3X0DutyLedger { claims: vec![false; n_claims], rtie: [false; 2], digest, root }
    }

    pub fn all_discharged(&self) -> bool {
        self.claims.iter().all(|&d| d) && self.rtie.iter().all(|&d| d)
    }

    pub fn first_open(&self) -> Option<String> {
        for (i, &d) in self.claims.iter().enumerate() {
            if !d {
                return Some(format!("x0.claim[{i}]"));
            }
        }
        for (i, &d) in self.rtie.iter().enumerate() {
            if !d {
                return Some(format!("x0.rtie[{i}]"));
            }
        }
        None
    }
}

thread_local! {
    static LAST_VERIFIED_N3_MODE_T: RefCell<Option<N3ModeTNote>> = const { RefCell::new(None) };
    static LAST_N3_DUTY_LEDGER: RefCell<Option<N3DutyLedger>> = const { RefCell::new(None) };
    static SITE_N3_NOTES: RefCell<BTreeMap<(u16, u8), N3ModeTNote>> = const { RefCell::new(BTreeMap::new()) };
    static SITE_N3_LEDGERS: RefCell<BTreeMap<(u16, u8), N3DutyLedger>> = const { RefCell::new(BTreeMap::new()) };
    static X0_N3_LEDGER: RefCell<Option<N3X0DutyLedger>> = const { RefCell::new(None) };
}

/// Clear any prior layer-15 / multi-site / `x0` Mode T verification notes and duty ledgers on this thread.
pub fn reset_verified() {
    LAST_VERIFIED_N3_MODE_T.with(|slot| *slot.borrow_mut() = None);
    LAST_N3_DUTY_LEDGER.with(|slot| *slot.borrow_mut() = None);
    SITE_N3_NOTES.with(|m| m.borrow_mut().clear());
    SITE_N3_LEDGERS.with(|m| m.borrow_mut().clear());
    X0_N3_LEDGER.with(|x| *x.borrow_mut() = None);
}

/// Internal helper for sealed `N3ModeTOut` and `N3ModeTV2Out` note registration (single-site / slot-0).
pub(super) fn note_verified_sealed(note: N3ModeTNote) -> Result<N3ModeTNote, Refusal> {
    note_verified_site_sealed(0, true, note)
}

/// Internal helper for multi-site `0xF7` sealed note registration (`site_idx`: `0 = X3`, `1 = X2`).
/// When `mirror_slot0` is true (slot 0 / `(L - 1, X3)`), also mirrors into `LAST_VERIFIED_N3_MODE_T`
/// and `LAST_N3_DUTY_LEDGER` for `0xF6` / Part-7 / Step-B backward compatibility.
pub(super) fn note_verified_site_sealed(
    site_idx: u8,
    mirror_slot0: bool,
    note: N3ModeTNote,
) -> Result<N3ModeTNote, Refusal> {
    let key = (note.layer, site_idx);
    SITE_N3_NOTES.with(|m| {
        let mut map = m.borrow_mut();
        if let Some(prev) = map.get(&key) {
            if prev != &note {
                return Err(Refusal::N3(N3Name::ModeTNote));
            }
            return Ok(());
        }
        map.insert(key, note.clone());
        SITE_N3_LEDGERS.with(|lm| {
            lm.borrow_mut().insert(key, N3DutyLedger::new(note.n_claims, note.n_ranges));
        });
        Ok(())
    })?;
    if mirror_slot0 {
        LAST_VERIFIED_N3_MODE_T.with(|slot| {
            let mut guard = slot.borrow_mut();
            if let Some(prev) = guard.as_ref() {
                if prev != &note {
                    return Err(Refusal::N3(N3Name::ModeTNote));
                }
            }
            let is_new = guard.is_none();
            *guard = Some(note.clone());
            if is_new {
                LAST_N3_DUTY_LEDGER.with(|dl| {
                    *dl.borrow_mut() = Some(N3DutyLedger::new(note.n_claims, note.n_ranges));
                });
            }
            Ok(())
        })?;
    }
    Ok(note)
}

/// Internal helper for sealed `N3X0Out` registration (`x0(gather)` Mode T v2 at `0xF7`).
pub(super) fn note_x0_verified_sealed(
    digest: [u8; 32],
    root: [u8; 32],
    n_claims: usize,
) -> Result<(), Refusal> {
    X0_N3_LEDGER.with(|slot| {
        let mut g = slot.borrow_mut();
        if let Some(prev) = g.as_ref() {
            if prev.digest != digest || prev.root != root || prev.claims.len() != n_claims {
                return Err(Refusal::N3(N3Name::ModeTNote));
            }
            return Ok(());
        }
        *g = Some(N3X0DutyLedger::new(n_claims, digest, root));
        Ok(())
    })
}

pub fn note_verified(out: &N3ModeTOut) -> Result<N3ModeTNote, Refusal> {
    let note = N3ModeTNote {
        layer: out.layer,
        root: out.root,
        digest: out.digest,
        n_claims: out.claims.len(),
        n_ranges: out.ranges.len(),
        sink_layer: out.sink.layer,
        oend_expect: OEndExpect::from_n3(&out.to_n3_out()),
    };
    note_verified_sealed(note)
}

/// Mark Mode T linear claim `idx` (`0..l.claims.len()`) discharged on `(layer, site_idx)`.
pub fn mark_site_claim_discharged(layer: u16, site_idx: u8, idx: usize) -> Result<(), String> {
    let key = (layer, site_idx);
    SITE_N3_LEDGERS.with(|lm| {
        let mut map = lm.borrow_mut();
        let l = map
            .get_mut(&key)
            .ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified Mode T ledger for layer {layer} site {site_idx}"))?;
        if idx >= l.claims.len() {
            return Err(format!("{NAME_N3_DUTY_OPEN}: layer {layer} site {site_idx} claim index {idx} >= {}", l.claims.len()));
        }
        if l.claims[idx] {
            return Err(format!("{NAME_N3_DUTY_OPEN}: layer {layer} site {site_idx} claim[{idx}] discharged twice"));
        }
        l.claims[idx] = true;
        Ok(())
    })?;
    if site_idx == 0 {
        let mirror = LAST_VERIFIED_N3_MODE_T.with(|s| s.borrow().as_ref().is_some_and(|n| n.layer == layer));
        if mirror {
            LAST_N3_DUTY_LEDGER.with(|dl| {
                if let Some(l) = dl.borrow_mut().as_mut() {
                    if idx < l.claims.len() {
                        l.claims[idx] = true;
                    }
                }
            });
        }
    }
    Ok(())
}

/// Mark Mode T `SinkG` discharged on `(layer, site_idx)`.
pub fn mark_site_sink_discharged(layer: u16, site_idx: u8) -> Result<(), String> {
    let key = (layer, site_idx);
    SITE_N3_LEDGERS.with(|lm| {
        let mut map = lm.borrow_mut();
        let l = map
            .get_mut(&key)
            .ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified Mode T ledger for layer {layer} site {site_idx}"))?;
        if l.sink {
            return Err(format!("{NAME_N3_DUTY_OPEN}: layer {layer} site {site_idx} sink discharged twice"));
        }
        l.sink = true;
        Ok(())
    })?;
    if site_idx == 0 {
        let mirror = LAST_VERIFIED_N3_MODE_T.with(|s| s.borrow().as_ref().is_some_and(|n| n.layer == layer));
        if mirror {
            LAST_N3_DUTY_LEDGER.with(|dl| {
                if let Some(l) = dl.borrow_mut().as_mut() {
                    l.sink = true;
                }
            });
        }
    }
    Ok(())
}

/// Mark Mode T range tree `tree` discharged on `(layer, site_idx)`.
pub fn mark_site_range_discharged(layer: u16, site_idx: u8, tree: usize) -> Result<(), String> {
    let key = (layer, site_idx);
    SITE_N3_LEDGERS.with(|lm| {
        let mut map = lm.borrow_mut();
        let l = map
            .get_mut(&key)
            .ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified Mode T ledger for layer {layer} site {site_idx}"))?;
        if tree >= l.ranges.len() {
            return Err(format!("{NAME_N3_DUTY_OPEN}: layer {layer} site {site_idx} range tree {tree} >= {}", l.ranges.len()));
        }
        if l.ranges[tree] {
            return Err(format!("{NAME_N3_DUTY_OPEN}: layer {layer} site {site_idx} range[{tree}] discharged twice"));
        }
        l.ranges[tree] = true;
        Ok(())
    })?;
    if site_idx == 0 {
        let mirror = LAST_VERIFIED_N3_MODE_T.with(|s| s.borrow().as_ref().is_some_and(|n| n.layer == layer));
        if mirror {
            LAST_N3_DUTY_LEDGER.with(|dl| {
                if let Some(l) = dl.borrow_mut().as_mut() {
                    if tree < l.ranges.len() {
                        l.ranges[tree] = true;
                    }
                }
            });
        }
    }
    Ok(())
}

/// Mark `x0(gather)` Mode T v2 linear claim `idx` discharged by `n3_oend_c1b::bind_oend`.
pub fn mark_x0_claim_discharged(idx: usize) -> Result<(), String> {
    X0_N3_LEDGER.with(|slot| {
        let mut g = slot.borrow_mut();
        let l = g.as_mut().ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified x0 Mode T ledger"))?;
        if idx >= l.claims.len() {
            return Err(format!("{NAME_N3_DUTY_OPEN}: x0 claim index {idx} >= {}", l.claims.len()));
        }
        if l.claims[idx] {
            return Err(format!("{NAME_N3_DUTY_OPEN}: x0 claim[{idx}] discharged twice"));
        }
        l.claims[idx] = true;
        Ok(())
    })
}

/// Mark `x0(gather)` Mode T v2 RTIE instance `inst` (`0` = 17-bit, `1` = 20-bit) discharged.
pub fn mark_x0_rtie_discharged(inst: usize) -> Result<(), String> {
    X0_N3_LEDGER.with(|slot| {
        let mut g = slot.borrow_mut();
        let l = g.as_mut().ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified x0 Mode T ledger"))?;
        if inst >= 2 {
            return Err(format!("{NAME_N3_DUTY_OPEN}: x0 rtie inst {inst} >= 2"));
        }
        if l.rtie[inst] {
            return Err(format!("{NAME_N3_DUTY_OPEN}: x0 rtie[{inst}] discharged twice"));
        }
        l.rtie[inst] = true;
        Ok(())
    })
}

/// Whether a verified `x0(gather)` Mode T v2 ledger is currently active on this thread.
pub fn has_x0_ledger() -> bool {
    X0_N3_LEDGER.with(|s| s.borrow().is_some())
}

/// Number of per-layer `(layer, site)` Mode T notes currently registered on this thread.
pub fn site_note_count() -> usize {
    SITE_N3_NOTES.with(|m| m.borrow().len())
}

/// Snapshot of a per-site duty ledger `(layer, site_idx)`.
pub fn site_duty_ledger(layer: u16, site_idx: u8) -> Option<N3DutyLedger> {
    SITE_N3_LEDGERS.with(|m| m.borrow().get(&(layer, site_idx)).cloned())
}

/// Peek a per-site note `(layer, site_idx)`.
pub fn peek_site_verified(layer: u16, site_idx: u8) -> Option<N3ModeTNote> {
    SITE_N3_NOTES.with(|m| m.borrow().get(&(layer, site_idx)).cloned())
}

/// Mark Mode T linear claim `idx` (`0..l.claims.len()`) discharged by the live binder.
pub fn mark_claim_discharged(idx: usize) -> Result<(), String> {
    let layer_opt = LAST_VERIFIED_N3_MODE_T.with(|s| s.borrow().as_ref().map(|n| n.layer));
    LAST_N3_DUTY_LEDGER.with(|dl| {
        let mut g = dl.borrow_mut();
        let l = g.as_mut().ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified Mode T ledger"))?;
        if idx >= l.claims.len() {
            return Err(format!("{NAME_N3_DUTY_OPEN}: claim index {idx} >= {}", l.claims.len()));
        }
        if l.claims[idx] {
            return Err(format!("{NAME_N3_DUTY_OPEN}: claim[{idx}] discharged twice"));
        }
        l.claims[idx] = true;
        Ok(())
    })?;
    if let Some(layer) = layer_opt {
        SITE_N3_LEDGERS.with(|lm| {
            if let Some(l) = lm.borrow_mut().get_mut(&(layer, 0)) {
                if idx < l.claims.len() {
                    l.claims[idx] = true;
                }
            }
        });
    }
    Ok(())
}

/// Mark Mode T layer-15 `SinkG` discharged by `n3_oend_c1b::layer_lin_claims`.
pub fn mark_sink_discharged() -> Result<(), String> {
    let layer_opt = LAST_VERIFIED_N3_MODE_T.with(|s| s.borrow().as_ref().map(|n| n.layer));
    LAST_N3_DUTY_LEDGER.with(|dl| {
        let mut g = dl.borrow_mut();
        let l = g.as_mut().ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified Mode T ledger"))?;
        if l.sink {
            return Err(format!("{NAME_N3_DUTY_OPEN}: sink discharged twice"));
        }
        l.sink = true;
        Ok(())
    })?;
    if let Some(layer) = layer_opt {
        SITE_N3_LEDGERS.with(|lm| {
            if let Some(l) = lm.borrow_mut().get_mut(&(layer, 0)) {
                l.sink = true;
            }
        });
    }
    Ok(())
}

/// Mark Mode T range tree `tree` (`0..l.ranges.len()`) discharged by the layer range batch.
pub fn mark_range_discharged(tree: usize) -> Result<(), String> {
    let layer_opt = LAST_VERIFIED_N3_MODE_T.with(|s| s.borrow().as_ref().map(|n| n.layer));
    LAST_N3_DUTY_LEDGER.with(|dl| {
        let mut g = dl.borrow_mut();
        let l = g.as_mut().ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: no verified Mode T ledger"))?;
        if tree >= l.ranges.len() {
            return Err(format!("{NAME_N3_DUTY_OPEN}: range tree {tree} >= {}", l.ranges.len()));
        }
        if l.ranges[tree] {
            return Err(format!("{NAME_N3_DUTY_OPEN}: range[{tree}] discharged twice"));
        }
        l.ranges[tree] = true;
        Ok(())
    })?;
    if let Some(layer) = layer_opt {
        SITE_N3_LEDGERS.with(|lm| {
            if let Some(l) = lm.borrow_mut().get_mut(&(layer, 0)) {
                if tree < l.ranges.len() {
                    l.ranges[tree] = true;
                }
            }
        });
    }
    Ok(())
}

/// Snapshot of the current thread's duty ledger, if a verified note is active.
pub fn duty_ledger() -> Option<N3DutyLedger> {
    LAST_N3_DUTY_LEDGER.with(|dl| dl.borrow().clone())
}

/// Peek at the current thread's verified layer-15 Mode T note without consuming it.
pub fn peek_verified() -> Option<N3ModeTNote> {
    LAST_VERIFIED_N3_MODE_T.with(|slot| slot.borrow().clone())
}

/// Consume the current thread's verified layer-15 Mode T note (used by `reconcile_oend`).
pub fn take_verified() -> Option<N3ModeTNote> {
    LAST_VERIFIED_N3_MODE_T.with(|slot| slot.borrow_mut().take())
}

/// Live Layer-15 verifier entry point (`W4`, `W7`, P2-E):
/// 1. Enforces `check_n3_final_presence` (inert at `0x04`/`0xF4`/`0xF5` and layers `< L - 1`).
/// 2. At exact `0xF6` on layer `L - 1`, verifies the certificate on `tr` (`C_15`, absorbing
///    `T_STMT || st.digest()` at entry and refusing clear leaf claims by `ModeTClearLeaf`).
/// 3. Runs `check_mask_once_prod` on the produced claims and sink.
/// 4. Notes the sealed output for `O_end` reconciliation (`reconcile_oend`) and P2-E (`p7_note_n3`).
pub fn verify_layer15_n3_final<F: FsChain>(
    st: &N3ModeTStmt,
    leaf: &LeafInput,
    cert: Option<&N3FinalProof>,
    tr: &mut F,
) -> Result<Option<N3ModeTOut>, Refusal> {
    check_n3_final_presence(st.byte, st.layer as usize, st.n_layers as usize, cert.is_some())?;
    if !n3_final_required_at(st.byte, st.layer as usize, st.n_layers as usize) {
        return Ok(None);
    }
    let cert = cert.ok_or(Refusal::N3(N3Name::ModeTPresence))?;
    let out = verify_n3_mode_t_on(st, leaf, cert, tr, &VerifyOpts::default())?;
    check_mask_once_prod(&out.claims, &out.sink, leaf)?;
    note_live_out(st, &out)?;
    Ok(Some(out))
}

/// [`verify_layer15_n3_final`] in the group form (R-RANGE-U): the leaf claim is the verified RP
/// `G_N3` handoff ([`verify_n3_mode_t_group_on`], [`check_mask_once_group`]).
pub fn verify_layer15_n3_final_group<F: FsChain>(
    st: &N3ModeTStmt,
    g: &GroupLeaf,
    cert: Option<&N3FinalProof>,
    tr: &mut F,
) -> Result<Option<N3ModeTOut>, Refusal> {
    check_n3_final_presence(st.byte, st.layer as usize, st.n_layers as usize, cert.is_some())?;
    if !n3_final_required_at(st.byte, st.layer as usize, st.n_layers as usize) {
        return Ok(None);
    }
    let cert = cert.ok_or(Refusal::N3(N3Name::ModeTPresence))?;
    let out = verify_n3_mode_t_group_on(st, g, cert, tr, &VerifyOpts::default())?;
    check_mask_once_group(&out.claims, &out.sink, g)?;
    note_live_out(st, &out)?;
    Ok(Some(out))
}

fn note_live_out(st: &N3ModeTStmt, out: &N3ModeTOut) -> Result<(), Refusal> {
    note_verified(out)?;
    crate::fasr_next::n3_iface::note_verified_rho(
        st.layer as u32,
        out.sink.rho.clone(),
        out.nd as usize,
    );
    // P2-E live form (W0B-4): when a live v4 driver is installed, require a non-zero boundary root
    // from `v.boundary_record().root` (NEVER silently fall back to `st.root`); in standalone unit
    // tests without a v4 driver installed, bind `st.root`.
    let p7_root = if crate::skel::v4drv::installed() {
        let r = crate::skel::v4drv::with(|v| Ok(v.boundary_record().root))
            .ok_or(Refusal::N3(N3Name::Root))?;
        if r == [0u8; 32] {
            return Err(Refusal::N3(N3Name::Root));
        }
        r
    } else {
        st.root
    };
    crate::resident::reduce::masked_port::p7_note_n3(st.byte, &out.to_n3_out_with_root(p7_root));
    Ok(())
}

/// A5 non-consuming note presence and W0B-4 root check (called by `model/sound.rs` BEFORE
/// `v4drv::end` so the 31-duty ledger remains intact until `n3_oend_c1b::end_checks` takes it).
pub fn check_oend_note_present(
    byte: u8,
    expected_layer: u16,
    expected_root: [u8; 32],
) -> Result<Option<N3ModeTNote>, Refusal> {
    if !is_v6zk(byte) {
        return Ok(None);
    }
    let expected_claims = if is_v7zk(byte) {
        super::mode_t_v2::N_MODE_T_V2_CLAIMS
    } else {
        NCOLS + 3
    };
    let expected_ranges = if is_v7zk(byte) {
        super::mode_t_v2::NLEAF_V2
    } else {
        NLEAF
    };
    let note = peek_verified().ok_or(Refusal::N3(N3Name::ModeTNote))?;
    if note.layer != expected_layer
        || note.sink_layer != expected_layer
        || note.root != expected_root
        || note.n_claims != expected_claims
        || note.n_ranges != expected_ranges
        || note.oend_expect.root != expected_root
        || note.oend_expect.cert_digest != note.digest
    {
        return Err(Refusal::N3(N3Name::ModeTNote));
    }
    Ok(Some(note))
}

/// A5 final duty check called by `n3_oend_c1b::end_checks(v)` AFTER `v4drv::end` finishes all
/// layer and `O_end` claim bindings: consumes the Mode T note and duty ledger and refuses with
/// [`NAME_N3_DUTY_OPEN`] if any of the 31 duties (15 linear claims, 1 SinkG, 15 range trees)
/// remains open. Strictly inert outside exact `0xF6`.
pub fn finish_duties(byte: u8) -> Result<(), String> {
    if !is_v6zk(byte) {
        reset_verified();
        return Ok(());
    }
    let ledger = LAST_N3_DUTY_LEDGER.with(|dl| dl.borrow_mut().take());
    let note = take_verified();
    SITE_N3_NOTES.with(|m| m.borrow_mut().clear());
    SITE_N3_LEDGERS.with(|m| m.borrow_mut().clear());
    X0_N3_LEDGER.with(|x| *x.borrow_mut() = None);
    if note.is_none() {
        return Err(format!("{NAME_N3_DUTY_OPEN}: missing Mode T note"));
    }
    let ledger = ledger.ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: missing duty ledger"))?;
    if let Some(open) = ledger.first_open() {
        return Err(format!("{NAME_N3_DUTY_OPEN}: undischarged {open}"));
    }
    Ok(())
}

/// Step C `0xF7` full multi-site (`2 * expected_layers` layer sites + `x0`) final duty check.
/// Consumes all per-site notes/ledgers and the `x0` ledger, refusing with [`NAME_N3_DUTY_OPEN`]
/// if ANY site or `x0` note is missing or has an undischarged claim, sink, range tree, or RTIE
/// instance. Delegates to [`finish_duties`] when `!is_v7zk(byte)`.
pub fn finish_all_duties_v7(byte: u8, expected_layers: usize) -> Result<(), String> {
    if !is_v7zk(byte) {
        return finish_duties(byte);
    }
    let site_notes = SITE_N3_NOTES.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let site_ledgers = SITE_N3_LEDGERS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let x0_ledger = X0_N3_LEDGER.with(|x| x.borrow_mut().take());
    let _ = LAST_N3_DUTY_LEDGER.with(|dl| dl.borrow_mut().take());
    let _ = take_verified();

    if expected_layers == 0 {
        return Err(format!("{NAME_N3_DUTY_OPEN}: expected_layers == 0"));
    }
    let expected_sites = expected_layers * 2;
    if site_notes.len() != expected_sites || site_ledgers.len() != expected_sites {
        return Err(format!(
            "{NAME_N3_DUTY_OPEN}: expected {expected_sites} layer sites, got notes={} ledgers={}",
            site_notes.len(),
            site_ledgers.len()
        ));
    }
    for l in 0..expected_layers {
        for site_idx in [0u8, 1u8] {
            let key = (l as u16, site_idx);
            if !site_notes.contains_key(&key) {
                return Err(format!(
                    "{NAME_N3_DUTY_OPEN}: missing Mode T v2 note for layer {l} site {site_idx}"
                ));
            }
            let ledger = site_ledgers.get(&key).ok_or_else(|| {
                format!("{NAME_N3_DUTY_OPEN}: missing duty ledger for layer {l} site {site_idx}")
            })?;
            if let Some(open) = ledger.first_open() {
                return Err(format!(
                    "{NAME_N3_DUTY_OPEN}: layer {l} site {site_idx} undischarged {open}"
                ));
            }
        }
    }
    let x0 = x0_ledger.ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: missing x0 Mode T v2 ledger"))?;
    if let Some(open) = x0.first_open() {
        return Err(format!("{NAME_N3_DUTY_OPEN}: undischarged {open}"));
    }
    Ok(())
}

/// `O_end` reconciliation at model-verifier exit (`W7`):
/// * Inert (`Ok(None)`) at every byte other than `0xF6`.
/// * At exact `0xF6`, consumes the verified layer-15 Mode T note and checks that its layer,
///   sink layer, head root, claim count (15), range count (15), and `OEndExpect` match the
///   statement; fails closed with `N3Name::ModeTNote` if missing or mismatched.
pub fn reconcile_oend(
    byte: u8,
    expected_layer: u16,
    expected_root: [u8; 32],
) -> Result<Option<N3ModeTNote>, Refusal> {
    if !is_v6zk(byte) {
        reset_verified();
        return Ok(None);
    }
    let expected_claims = if is_v7zk(byte) {
        super::mode_t_v2::N_MODE_T_V2_CLAIMS
    } else {
        NCOLS + 3
    };
    let expected_ranges = if is_v7zk(byte) {
        super::mode_t_v2::NLEAF_V2
    } else {
        NLEAF
    };
    let note = take_verified().ok_or(Refusal::N3(N3Name::ModeTNote))?;
    if note.layer != expected_layer
        || note.sink_layer != expected_layer
        || note.root != expected_root
        || note.n_claims != expected_claims
        || note.n_ranges != expected_ranges
        || note.oend_expect.root != expected_root
        || note.oend_expect.cert_digest != note.digest
    {
        return Err(Refusal::N3(N3Name::ModeTNote));
    }
    Ok(Some(note))
}

/// Full live `O_end` reconciliation (`design 3.3`): enforces [`reconcile_oend`] AND requires that
/// all 31 Mode T duties (15 linear claims, 1 layer-15 sink, 15 RTIE range trees) were discharged,
/// refusing any open duty with [`NAME_N3_DUTY_OPEN`]. Strictly inert outside exact `0xF6`.
pub fn reconcile_oend_with_duties(
    byte: u8,
    expected_layer: u16,
    expected_root: [u8; 32],
) -> Result<Option<N3ModeTNote>, String> {
    if !is_v6zk(byte) {
        reset_verified();
        return Ok(None);
    }
    let ledger = LAST_N3_DUTY_LEDGER.with(|dl| dl.borrow_mut().take());
    let note = reconcile_oend(byte, expected_layer, expected_root)
        .map_err(|e| format!("{NAME_N3_DUTY_OPEN}: {}", e.name()))?
        .ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: missing Mode T note"))?;
    let ledger = ledger.ok_or_else(|| format!("{NAME_N3_DUTY_OPEN}: missing duty ledger"))?;
    if let Some(open) = ledger.first_open() {
        return Err(format!("{NAME_N3_DUTY_OPEN}: undischarged {open}"));
    }
    Ok(Some(note))
}

// ---------------------------------------------------------------- prover and model (CPU reference, test builds only)

#[cfg(any(test, feature = "test-support"))]
pub use prover::*;

#[cfg(any(test, feature = "test-support"))]
mod prover {
    use super::*;
    use crate::fasr_next::field::canon;
    use crate::fasr_next::head_masked::fixtures::Prng;
    use crate::fasr_next::head_masked::{Oracle, Order, mle};
    use std::collections::BTreeMap;

    const PU: u64 = 0xFFFF_FFFF_0000_0001;

    fn addp(a: u64, b: u64) -> u64 {
        let s = a as u128 + b as u128;
        (if s >= P { s - P } else { s }) as u64
    }

    fn subp(a: u64, b: u64) -> u64 {
        if a >= b { a - b } else { PU - (b - a) }
    }

    fn mulp(a: u64, b: u64) -> u64 {
        ((a as u128 * b as u128) % P) as u64
    }

    fn powp(mut a: u64, mut e: u64) -> u64 {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = mulp(r, a);
            }
            a = mulp(a, a);
            e >>= 1;
        }
        r
    }

    fn signed_p(v: i128) -> u64 {
        if v >= 0 { (v as u128 % P) as u64 } else { subp(0, ((-v) as u128 % P) as u64) }
    }

    /// The same polynomials on canonical values modulo `p` (prover/test witness reference only, P3-1).
    #[derive(Clone, Copy)]
    pub struct KBase {
        eps: u64,
        four_n: u64,
        inv24: u64,
        inv48: u64,
        c24: u64,
        rel2: bool,
        inv2: u64,
    }

    impl KBase {
        pub fn new(p: &ModeTParams) -> Self {
            KBase {
                eps: p.inp.eps,
                four_n: p.four_n() as u64,
                inv24: powp(powp(2, 24), PU - 2),
                inv48: powp(powp(2, 48), PU - 2),
                c24: 1 << 24,
                rel2: p.inp.rel == REL_RSB,
                inv2: powp(2, PU - 2),
            }
        }
    }

    pub fn leaves_base(k: &KBase, c: &[u64; NCOLS]) -> [u64; NLEAF] {
        let [r, a1, c0, rem, s, ql0, vl0, l1l0, l1l1, l2l0, l2l1, asq] = *c;
        let q = addp(a1, c0);
        let m = addp(q, k.eps);
        let v = mulp(r, s);
        let ls = subp(addp(mulp(s, s), addp(s, s)), m);
        let am = mulp(asq, m);
        let l1 = subp(k.four_n, am);
        let l2 = l2_base(k, am, r, m);
        [
            if k.rel2 { mulp(subp(r, 1), k.inv2) } else { r },
            ql0,
            mulp(subp(q, ql0), k.inv24),
            c0,
            rem,
            s,
            ls,
            vl0,
            mulp(subp(v, vl0), k.inv24),
            l1l0,
            l1l1,
            mulp(subp(subp(l1, l1l0), mulp(l1l1, k.c24)), k.inv48),
            l2l0,
            l2l1,
            mulp(subp(subp(l2, l2l0), mulp(l2l1, k.c24)), k.inv48),
        ]
    }

    /// `L2` on canonical values: `A_sq m + 8 r m - 4N - 1` (relation 1), `A_sq m + 16 r m - 8 m - 4N - 1` (relation 2).
    fn l2_base(k: &KBase, am: u64, r: u64, m: u64) -> u64 {
        let t = if k.rel2 { subp(addp(am, mulp(16, mulp(r, m))), mulp(8, m)) } else { addp(am, mulp(8, mulp(r, m))) };
        subp(subp(t, k.four_n), 1)
    }

    /// Fill the derived limb columns for an arbitrary `(r, A1, c0, rem, s, asq)` (P1-1: lets a
    /// forging prover choose `A_sq != (2r - 1)^2` while refitting every limb column).
    pub fn cols_with_asq(k: &KBase, r: u64, a1: u64, c0: u64, rem: u64, s: u64, asq: u64) -> [u64; NCOLS] {
        let m24 = (1u64 << 24) - 1;
        let q = addp(a1, c0);
        let m = addp(q, k.eps);
        let v = mulp(r, s);
        let am = mulp(asq, m);
        let l1 = subp(k.four_n, am);
        let l2 = l2_base(k, am, r, m);
        [r, a1, c0, rem, s, q & m24, v & m24, l1 & m24, (l1 >> 24) & m24, l2 & m24, (l2 >> 24) & m24, asq]
    }

    /// Fill the derived columns (limbs, honest `A_sq = (2r - 1)^2`, relation 2 `(2r - 3)^2`) from `(r, A1, c0, rem, s)`.
    pub fn cols_from_free(k: &KBase, r: u64, a1: u64, c0: u64, rem: u64, s: u64) -> [u64; NCOLS] {
        let a = subp(addp(r, r), if k.rel2 { 3 } else { 1 });
        let asq = mulp(a, a);
        cols_with_asq(k, r, a1, c0, rem, s, asq)
    }

    /// The honest free columns of a row with `A1 = sum SQ1` and `sum SQ0 = s0`.
    pub fn honest_free(p: &ModeTParams, a1: u128, s0: u128) -> [u64; 5] {
        let c0 = s0 >> p.sh;
        let rem = s0 & ((1u128 << p.sh) - 1);
        let m = a1 + c0 + p.inp.eps as u128;
        let r = if p.inp.rel == REL_RSB { u_of_rsb(p.four_n(), m) } else { r_of(p.four_n(), m) };
        let s = isqrt(m);
        [r as u64, a1 as u64, c0 as u64, rem as u64, s as u64]
    }

    pub fn honest_cols(p: &ModeTParams, k: &KBase, a1: u128, s0: u128) -> [u64; NCOLS] {
        let [r, a1, c0, rem, s] = honest_free(p, a1, s0);
        cols_from_free(k, r, a1, c0, rem, s)
    }

    /// The first tree whose leaf is out of its range on canonical column values, if any.
    pub fn first_range_failure(p: &ModeTParams, k: &KBase, c: &[u64; NCOLS]) -> Option<usize> {
        let lv = leaves_base(k, c);
        let w = p.range_widths();
        (0..NLEAF).find(|&t| lv[t] >> w[t] != 0)
    }

    /// Every range tree failing its exact width on canonical column values (P1-1 / P2-1 helper).
    pub fn failing_ranges(p: &ModeTParams, k: &KBase, c: &[u64; NCOLS]) -> Vec<usize> {
        let lv = leaves_base(k, c);
        let w = p.range_widths();
        (0..NLEAF).filter(|&t| lv[t] >> w[t] != 0).collect()
    }

    type PhiFn = Arc<dyn Fn(&[E]) -> E + Send + Sync>;

    /// One atom of a fast unit. `col_bits > 0`: the atom does not depend on the first
    /// `col_bits` coordinates, and `tab` holds the remaining `2^(n - col_bits)` entries.
    pub struct FAtom {
        pub tab: Vec<E>,
        pub col_bits: usize,
    }

    /// A masked unit with folding tables (the reference `prove_unit` is quadratic).
    pub struct FastUnit {
        pub id: UnitId,
        pub shape: Shape,
        pub atoms: Vec<FAtom>,
        pub m: Vec<E>,
        pub h: Vec<Vec<E>>,
        pub phi: PhiFn,
    }

    fn horner(c: &[E], x: E) -> E {
        c.iter().rev().fold(E::zero(), |a, &k| a * x + k)
    }

    pub fn fast_prove<F: FsChain>(u: FastUnit, claim_run: E, tr: &mut F, order: Order) -> (UnitProof, E, Vec<E>) {
        let n = u.shape.n;
        let na = u.atoms.len();
        let hs: Vec<E> = u.h.iter().map(|hi| hi.iter().fold(hi[0], |a, &c| a + c)).collect();
        let mut p2 = vec![E::one(); n + 1];
        for k in 1..=n {
            p2[k] = p2[k - 1] + p2[k - 1];
        }
        let sum_h = hs.iter().fold(E::zero(), |a, &x| a + x) * p2[n - 1];
        let colb: Vec<usize> = u.atoms.iter().map(|a| a.col_bits).collect();
        let mut tabs: Vec<Vec<E>> = u.atoms.into_iter().map(|a| a.tab).collect();
        let (eps, mu) = match order {
            Order::Ordered => {
                absorb_ext(tr, MSC_MU_T, &[sum_h]);
                (E::challenge(tr, MSC_EPS), sum_h)
            }
            Order::EpsInMu => {
                let eps = E::challenge(tr, MSC_EPS);
                let mut truth = E::zero();
                let mut vals = vec![E::zero(); na];
                for s in 0..1usize << n {
                    for a in 0..na {
                        vals[a] = tabs[a][s & (tabs[a].len() - 1)];
                    }
                    truth += (u.phi)(&vals);
                }
                let mu = sum_h + eps * (truth - claim_run);
                absorb_ext(tr, MSC_MU_T, &[mu]);
                (eps, mu)
            }
            Order::Z0 => panic!("form Z0 is not a Mode T order"),
        };
        let mut cadd = vec![E::zero(); na];
        let mut pre = E::zero();
        let mut r: Vec<E> = Vec::with_capacity(n);
        let mut msgs: Vec<Vec<E>> = Vec::with_capacity(n);
        let mut vals = vec![E::zero(); na];
        let mut v0 = vec![E::zero(); na];
        let mut dd = vec![E::zero(); na];
        for j in 0..n {
            let nb = n - j - 1;
            let half = 1usize << nb;
            let dj = u.shape.deg(j);
            let xs: Vec<u64> = std::iter::once(0u64).chain(2..=(dj as u64)).collect();
            let xe: Vec<E> = xs.iter().map(|&x| e_u(x)).collect();
            let kx: Vec<E> = xe.iter().map(|&x| x * (E::one() - x)).collect();
            let mut acc = vec![E::zero(); xs.len()];
            for b in 0..half {
                for a in 0..na {
                    let t = &tabs[a];
                    if j < colb[a] {
                        v0[a] = t[b & (t.len() - 1)];
                        dd[a] = E::zero();
                    } else {
                        v0[a] = t[b];
                        dd[a] = t[half | b] - t[b];
                    }
                }
                for (xi, &x) in xe.iter().enumerate() {
                    for a in 0..na {
                        let mut v = v0[a] + cadd[a];
                        if !dd[a].is_zero() {
                            v += dd[a] * x;
                        }
                        if u.shape.t[a] == Some(j) {
                            v += u.m[a] * kx[xi];
                        }
                        vals[a] = v;
                    }
                    acc[xi] += (u.phi)(&vals);
                }
            }
            let tail = hs[j + 1..].iter().fold(E::zero(), |a, &x| a + x);
            let msg: Vec<E> = xe
                .iter()
                .enumerate()
                .map(|(xi, &x)| {
                    let hsum = p2[nb] * (pre + horner(&u.h[j], x)) + if nb >= 1 { p2[nb - 1] * tail } else { E::zero() };
                    eps * acc[xi] + hsum
                })
                .collect();
            absorb_ext(tr, SC_ROUND, &msg);
            let rj = E::challenge(tr, SC_CH);
            msgs.push(msg);
            pre += horner(&u.h[j], rj);
            for a in 0..na {
                if j >= colb[a] {
                    let t = &mut tabs[a];
                    for b in 0..half {
                        let lo = t[b];
                        t[b] = lo + rj * (t[half | b] - lo);
                    }
                    t.truncate(half);
                }
                if u.shape.t[a] == Some(j) {
                    cadd[a] = u.m[a] * kappa(rj);
                }
            }
            r.push(rj);
        }
        let finals: Vec<E> = (0..na).filter(|&a| u.shape.t[a].is_some()).map(|a| tabs[a][0] + cadd[a]).collect();
        absorb_ext(tr, SC_FINALS, &finals);
        (UnitProof { mu_t: Some(mu), msgs, finals }, eps, r)
    }

    // ------------------------------------------------------------ witness

    /// The prover data. Every column is a pub field so that a forgery test can edit it.
    #[derive(Clone)]
    pub struct ModeTWitness {
        /// The producer codes at index `(c << ns) | i` (column bits are the high bits).
        pub codes: Vec<u16>,
        /// `r, A1, c0, rem, s, q_l0, v_l0, L1_l0, L1_l1, L2_l0, L2_l1, A_sq`, `2^ns` rows each.
        pub cols: Vec<Vec<E>>,
        /// `m_G, m_Z, m_col(0..12)`.
        pub masks: Vec<E>,
        /// 15 RTIE leaf-claim masks `m_leaf(0..15)` used by `LeafInput::Masked` at `0xF6`.
        pub leaf_masks: Vec<E>,
        pub h_tie: Vec<Vec<E>>,
        pub h_bind: Vec<Vec<E>>,
    }

    /// Options of the prover (honest by default).
    #[derive(Clone)]
    pub struct ProveOpts {
        pub tie_order: Order,
        pub bind_order: Order,
        /// A forging prover runs the tie on other codes (a wrong layer).
        pub tie_codes: Option<Vec<u16>>,
        /// Additive patches of `G` (an adaptive prover that fits the tie).
        pub g_patch: Vec<(usize, E)>,
        /// P1-1 control: drop the `delta[15] * D(i)` term in `U_B` (pairs with `VerifyOpts::drop_d_term`).
        pub drop_d_term: bool,
    }

    impl Default for ProveOpts {
        fn default() -> Self {
            ProveOpts {
                tie_order: Order::Ordered,
                bind_order: Order::Ordered,
                tie_codes: None,
                g_patch: vec![],
                drop_d_term: false,
            }
        }
    }

    /// The sums of one row from the codes: `(sum SQ0, sum SQ1, sum BIG)`.
    pub fn row_sums(st: &N3ModeTStmt, codes: &[u16], i: usize) -> (u128, u128, u64) {
        let (nd, ns) = (st.nd(), st.ns());
        let t = &st.table;
        let (mut s0, mut s1, mut b) = (0u128, 0u128, 0u64);
        for c in 0..1usize << nd {
            let k = codes[(c << ns) | i] as usize;
            s0 += t.sq0[k] as u128;
            s1 += t.sq1[k] as u128;
            b += t.big[k] as u64;
        }
        (s0, s1, b)
    }

    /// The honest witness. A row with a BIG element is refused (`allow_big` is the forger's door).
    pub fn honest_witness(st: &N3ModeTStmt, codes: &[u16], g: &mut Prng, allow_big: bool) -> ModeTWitness {
        let (nd, ns) = (st.nd(), st.ns());
        assert_eq!(codes.len(), 1usize << (nd + ns));
        let kb = KBase::new(&st.params);
        let rows = 1usize << ns;
        let mut cols: Vec<Vec<E>> = (0..NCOLS).map(|_| Vec::with_capacity(rows)).collect();
        for i in 0..rows {
            let (s0, s1, big) = row_sums(st, codes, i);
            assert!(allow_big || big == 0, "an honest row has no element with |X| >= 2^(SB_T / 2)");
            if let Some(name) = rsb_row_refusal(&st.params, s1 + (s0 >> st.params.sh)) {
                panic!("{name} at rms.final, row {i}");
            }
            let c = honest_cols(&st.params, &kb, s1, s0);
            for j in 0..NCOLS {
                cols[j].push(e_u(c[j]));
            }
        }
        let masks = (0..NMASK).map(|_| g.ext()).collect();
        let leaf_masks = (0..NLEAF).map(|_| g.ext()).collect();
        let h_tie = g.block(&tie_shape(nd, ns).degs());
        let h_bind = g.block(&bind_shape(ns).degs());
        ModeTWitness { codes: codes.to_vec(), cols, masks, leaf_masks, h_tie, h_bind }
    }

    /// The canonical value of column `j` at row `i` (a forger's read of its own cell).
    pub fn col_u64(w: &ModeTWitness, j: usize, i: usize) -> u64 {
        let c = w.cols[j][i].coords();
        assert!(c[1].is_zero() && c[2].is_zero());
        canon(c[0])
    }

    /// Replace the free columns of row `i` and refit every derived column (limbs, `A_sq`).
    pub fn refit_row(w: &mut ModeTWitness, p: &ModeTParams, i: usize, free: [u64; 5]) {
        let kb = KBase::new(p);
        let c = cols_from_free(&kb, free[0], free[1], free[2], free[3], free[4]);
        for j in 0..NCOLS {
            w.cols[j][i] = e_u(c[j]);
        }
    }

    /// Replace `(r, A1, c0, rem, s)` AND choose a forged `A_sq` on row `i`, refitting all limbs (P1-1).
    pub fn refit_row_with_asq(w: &mut ModeTWitness, p: &ModeTParams, i: usize, free: [u64; 5], asq: u64) {
        let kb = KBase::new(p);
        let c = cols_with_asq(&kb, free[0], free[1], free[2], free[3], free[4], asq);
        for j in 0..NCOLS {
            w.cols[j][i] = e_u(c[j]);
        }
    }

    /// The 15 leaf tables the range batch holds for these columns.
    pub fn leaf_tables_from_cols(p: &ModeTParams, cols: &[Vec<E>]) -> Vec<Vec<E>> {
        let k = KE::new(p);
        let rows = cols[0].len();
        let mut out: Vec<Vec<E>> = (0..NLEAF).map(|_| Vec::with_capacity(rows)).collect();
        for i in 0..rows {
            let c: [E; NCOLS] = std::array::from_fn(|j| cols[j][i]);
            let lv = leaves_e(&k, &c);
            for t in 0..NLEAF {
                out[t].push(lv[t]);
            }
        }
        out
    }

    /// Default 15 RTIE leaf-claim mask ids (disjoint from Mode T's 14 internal masks `M_G..M_COL0+11`).
    pub fn default_leaf_masks() -> Vec<MaskId> {
        (0..NLEAF as u8).map(|t| MaskId::N3(M_LEAF0 + t)).collect()
    }

    /// Clear leaf-claim form (accepted only at `0xF5`; refused at exact `0xF6`).
    pub fn leaf_input(zeta: Vec<E>, tables: &[Vec<E>]) -> LeafInput {
        let lambda = tables.iter().map(|t| mle(t, &zeta)).collect();
        LeafInput::Clear { zeta, lambda }
    }

    /// Masked RTIE leaf-claim form (`a_lambda[t] = l_t~(zeta) + kappa_lambda[t] * m_leaf[t]`, required at `0xF6`).
    pub fn leaf_input_masked(
        zeta: Vec<E>,
        tables: &[Vec<E>],
        kappa_lambda: Vec<E>,
        leaf_masks: &[E],
        masks: Vec<MaskId>,
    ) -> LeafInput {
        let a_lambda = tables
            .iter()
            .enumerate()
            .map(|(t, tab)| mle(tab, &zeta) + kappa_lambda[t] * leaf_masks[t])
            .collect();
        LeafInput::Masked { zeta, a_lambda, kappa_lambda, masks }
    }

    fn default_kappas(zeta: &[E]) -> Vec<E> {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t rtie leaf kappa 2026-12-01");
        h.update(&ext_bytes(zeta));
        let seed = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap()) | 1;
        let mut g = Prng(seed);
        (0..NLEAF)
            .map(|_| {
                let mut k = g.ext();
                while k.is_zero() {
                    k = g.ext();
                }
                k
            })
            .collect()
    }

    /// The statement of the fixtures: byte 0xF6, layer 15 of 16, slot 0.
    pub fn stmt_for(params: ModeTParams, table: Arc<ModeTTable>, root: [u8; 32]) -> N3ModeTStmt {
        N3ModeTStmt {
            byte: zkml_verifier::fasr_next::STMT_DEV_V6ZK,
            head_norm_listed: false,
            layer: 15,
            n_layers: 16,
            slot: 0,
            root,
            params: rel2_twin(params),
            table,
        }
    }

    /// `st` at byte `b` with the parameters of the relation of `b` (2 at exact `0xF6`, else 1: eps
    /// `1/100000`, `rb_in` 0). The witness of `st` is not moved: build it again at the new statement.
    pub fn stmt_at(st: &N3ModeTStmt, b: u8) -> N3ModeTStmt {
        let mut s = st.clone();
        s.byte = b;
        let inp = st.params.inp;
        s.params = if n3_rel_at(b) == REL_RSB {
            rel2_twin(st.params)
        } else {
            let eps = eps_from_rational(inp.rf, inp.e_n, 1, 100_000).expect("relation 1 eps");
            ModeTParams::derive(ModeTInputs { eps, rel: REL_E15, rb_in: 0, ..inp }).expect("relation 1 twin passes")
        };
        s
    }

    /// The fixture byte is exact `0xF6`, whose relation is 2 (screen R1): relation 1 inputs move to
    /// their relation 2 twin (eps 0, `RB` 22; widths derived again). Relation 2 inputs are kept.
    pub fn rel2_twin(p: ModeTParams) -> ModeTParams {
        if p.inp.rel == REL_RSB {
            return p;
        }
        let rb_in = crate::committed_rowscale::ROW_SCALE_MAG_BITS_V6;
        ModeTParams::derive(ModeTInputs { eps: 0, rel: REL_RSB, rb_in, ..p.inp }).expect("relation 2 twin passes")
    }

    /// A test table of 2^16 codes: `VAL = +- (128 + man) 2^e` for `e < 255` (at most `2^29.99`,
    /// the census input `|x| = 450` at frac 21 is `2^29.81`), and `2^40` (BIG) for `e = 255`.
    pub fn test_val() -> Vec<i128> {
        (0..NCODES as u32)
            .map(|k| {
                let (sign, e, man) = ((k >> 15) & 1, (k >> 7) & 0xFF, k & 0x7F);
                let v = if e == 255 { 1i128 << 40 } else { ((128 + man) as i128) << (e % 23) };
                if sign == 1 { -v } else { v }
            })
            .collect()
    }

    pub fn test_table(p: &ModeTParams) -> Arc<ModeTTable> {
        Arc::new(ModeTTable::derive(p, &test_val()).expect("test table"))
    }

    /// The code of `(sign, e, man)`.
    pub fn code(sign: u32, e: u32, man: u32) -> u16 {
        ((sign << 15) | (e << 7) | man) as u16
    }

    /// Codes with a row profile: 0 small (`e < 8`) with 1 large element (`e = 18`) so that `q >= m_min`
    /// of relation 2 (a row below `m_min` is refused, `N3_RSB_M_LOW`), 1 medium (`e < 16`), 2 large
    /// (`e` in 18..=19, `T` up to `2^65`), 3 one maximal element (`e = 22`) and small others.
    pub fn profile_codes(ns: usize, nd: usize, seed: u64) -> Vec<u16> {
        let mut g = Prng(seed);
        let mut codes = vec![0u16; 1usize << (nd + ns)];
        for i in 0..1usize << ns {
            for c in 0..1usize << nd {
                let rnd = g.next_u64();
                let (sign, man) = ((rnd & 1) as u32, ((rnd >> 1) & 0x7F) as u32);
                let e = match i % 4 {
                    0 => if c == 0 { 18 } else { ((rnd >> 8) % 8) as u32 },
                    1 => 8 + ((rnd >> 8) % 8) as u32,
                    2 => 18 + ((rnd >> 8) % 2) as u32,
                    _ => if c == 0 { 22 } else { ((rnd >> 8) % 8) as u32 },
                };
                codes[(c << ns) | i] = code(sign, e, man);
            }
        }
        codes
    }

    /// An honest fixture: statement, witness, leaf claims, certificate and committed cells.
    pub struct N3TFix {
        pub st: N3ModeTStmt,
        pub w: ModeTWitness,
        pub leaf_tables: Vec<Vec<E>>,
        pub leaf: LeafInput,
        pub cert: N3ModeTCert,
        pub cells: BTreeMap<Cell, E>,
    }

    /// The `U_T` unit of a witness at the challenges `tau, lambda`.
    pub fn tie_unit(st: &N3ModeTStmt, w: &ModeTWitness, tau: &[E], lam: &[E], o: &ProveOpts) -> FastUnit {
        let (nd, ns) = (st.nd(), st.ns());
        let gk = st.table.g_by_code(lam[0], lam[1]);
        let codes = o.tie_codes.as_ref().unwrap_or(&w.codes);
        let mut g: Vec<E> = codes.iter().map(|&k| gk[k as usize]).collect();
        for &(s, d) in &o.g_patch {
            g[s] += d;
        }
        let (l1, two_sh) = (lam[0], e_u(1u64 << st.params.sh));
        let z: Vec<E> = (0..1usize << ns).map(|i| two_sh * w.cols[2][i] + w.cols[3][i] + l1 * w.cols[1][i]).collect();
        let inv_nd = pow2_inv(nd);
        FastUnit {
            id: UnitId::N3(U_TIE),
            shape: tie_shape(nd, ns),
            atoms: vec![
                FAtom { tab: eq_tab(tau), col_bits: nd },
                FAtom { tab: g, col_bits: 0 },
                FAtom { tab: z, col_bits: nd },
            ],
            m: vec![E::zero(), w.masks[0], w.masks[1]],
            h: w.h_tie.clone(),
            phi: Arc::new(move |v: &[E]| tie_value(inv_nd, v[0], v[1], v[2])),
        }
    }

    /// The `U_B` unit at the point `zeta` and the challenges `delta`, shifted by `leaf_shift`
    /// (`2^{-ns} * sum_t delta[t] * kappa_lambda[t] * m_leaf[t]` when `LeafInput::Masked`).
    pub fn bind_unit(
        st: &N3ModeTStmt,
        w: &ModeTWitness,
        zeta: &[E],
        delta: &[E],
        leaf_shift: E,
        drop_d_term: bool,
    ) -> FastUnit {
        let ns = st.ns();
        let k = KE::new(&st.params);
        let delta = delta.to_vec();
        let mut atoms = vec![FAtom { tab: eq_tab(zeta), col_bits: 0 }];
        atoms.extend(w.cols.iter().map(|c| FAtom { tab: c.clone(), col_bits: 0 }));
        let mut m = vec![E::zero()];
        m.extend_from_slice(&w.masks[2..]);
        let phi: PhiFn = if drop_d_term {
            Arc::new(move |v: &[E]| bind_value_no_d(&k, &delta, v[0], &v[1..]) + leaf_shift)
        } else {
            Arc::new(move |v: &[E]| bind_value(&k, &delta, v[0], &v[1..]) + leaf_shift)
        };
        FastUnit { id: UnitId::N3(U_BIND), shape: bind_shape(ns), atoms, m, h: w.h_bind.clone(), phi }
    }

    /// Prove the certificate on the chain `tr` (the verifier's chain, leaf claims absorbed).
    /// Absorbs `T_STMT || st.digest()` at entry matching [`verify_n3_mode_t_on`] (P2-4).
    pub fn prove_n3_mode_t_on<F: FsChain>(
        st: &N3ModeTStmt,
        w: &ModeTWitness,
        leaf: &LeafInput,
        o: &ProveOpts,
        tr: &mut F,
    ) -> N3ModeTCert {
        let ns = st.ns();
        tr.absorb(T_STMT, &st.digest());
        let tau = challenges::<E, _>(tr, T_TAU, ns);
        let lam = challenges::<E, _>(tr, T_LAMBDA, 2);
        let tie = tie_unit(st, w, &tau, &lam, o);
        let (p_tie, _e, _r) = fast_prove(tie, E::zero(), tr, o.tie_order);
        let delta = challenges::<E, _>(tr, T_DELTA, NDELTA);
        let leaf_vals = leaf.leaf_values();
        let mut claim_b = E::zero();
        for t in 0..NLEAF {
            claim_b += delta[t] * leaf_vals[t];
        }
        let leaf_shift = match leaf {
            LeafInput::Clear { .. } => E::zero(),
            LeafInput::Masked { kappa_lambda, .. } => {
                let mut offset = E::zero();
                for t in 0..NLEAF {
                    offset += delta[t] * kappa_lambda[t] * w.leaf_masks[t];
                }
                pow2_inv(ns) * offset
            }
        };
        let bind = bind_unit(st, w, leaf.zeta(), &delta, leaf_shift, o.drop_d_term);
        let (p_bind, _e, _r) = fast_prove(bind, claim_b, tr, o.bind_order);
        N3ModeTCert { byte: st.byte, layer: st.layer, slot: st.slot, ns, root: st.root, tie: p_tie, bind: p_bind }
    }

    pub fn prove_n3_mode_t(st: &N3ModeTStmt, w: &ModeTWitness, leaf: &LeafInput, o: &ProveOpts) -> N3ModeTCert {
        let mut tr = n3_mode_t_chain(st, leaf);
        prove_n3_mode_t_on(st, w, leaf, o, &mut tr)
    }

    /// The group claim of `tables` at `zeta` with tree weights `w` and the 2 RP masks `m_vals` at
    /// coefficients `m_q[j].1`: `claim = sum_t w[t] l_t~(zeta) - sum_j m_q[j].1 m_vals[j]`.
    pub fn group_leaf_of(tables: &[Vec<E>], zeta: Vec<E>, w: Vec<E>, m_q: [(u32, E); 2], m_vals: [E; 2]) -> GroupLeaf {
        let mut claim = E::zero();
        for (t, tab) in tables.iter().enumerate() {
            claim += w[t] * mle(tab, &zeta);
        }
        claim -= m_q[0].1 * m_vals[0] + m_q[1].1 * m_vals[1];
        GroupLeaf { zeta, w, claim, m_q }
    }

    /// Prove the group form on `tr` (the verifier's chain before [`absorb_group_leaf`]): `delta_t = w[t]`
    /// for the 15 trees, `leaf_shift = -2^-ns sum_j m_q[j].1 m_vals[j]`.
    pub fn prove_n3_mode_t_group_on<F: FsChain>(
        st: &N3ModeTStmt,
        w: &ModeTWitness,
        g: &GroupLeaf,
        m_vals: [E; 2],
        o: &ProveOpts,
        tr: &mut F,
    ) -> N3ModeTCert {
        absorb_group_leaf(tr, g);
        let ns = st.ns();
        tr.absorb(T_STMT, &st.digest());
        let tau = challenges::<E, _>(tr, T_TAU, ns);
        let lam = challenges::<E, _>(tr, T_LAMBDA, 2);
        let tie = tie_unit(st, w, &tau, &lam, o);
        let (p_tie, _e, _r) = fast_prove(tie, E::zero(), tr, o.tie_order);
        let mut delta = challenges::<E, _>(tr, T_DELTA, NDELTA);
        delta[..NLEAF].copy_from_slice(&g.w);
        let leaf_shift = -(pow2_inv(ns) * (g.m_q[0].1 * m_vals[0] + g.m_q[1].1 * m_vals[1]));
        let bind = bind_unit(st, w, &g.zeta, &delta, leaf_shift, o.drop_d_term);
        let (p_bind, _e, _r) = fast_prove(bind, g.claim, tr, o.bind_order);
        N3ModeTCert { byte: st.byte, layer: st.layer, slot: st.slot, ns, root: st.root, tie: p_tie, bind: p_bind }
    }

    /// The committed cells: 12 columns, 14 internal masks, 15 RTIE leaf masks, and H cells of 2 units.
    pub fn cells_of(st: &N3ModeTStmt, w: &ModeTWitness) -> BTreeMap<Cell, E> {
        let mut m = BTreeMap::new();
        for j in 0..NCOLS {
            for (i, &v) in w.cols[j].iter().enumerate() {
                m.insert(col_cell(j, i as u32), v);
            }
        }
        let ids = std::iter::once(M_G).chain(std::iter::once(M_Z)).chain((0..NCOLS as u8).map(|j| M_COL0 + j));
        for (id, &v) in ids.zip(&w.masks) {
            m.insert(Cell::Mask(MaskId::N3(id)), v);
        }
        for (t, &v) in w.leaf_masks.iter().enumerate() {
            m.insert(Cell::Mask(MaskId::N3(M_LEAF0 + t as u8)), v);
        }
        for (unit, h) in [(U_TIE, &w.h_tie), (U_BIND, &w.h_bind)] {
            for (i, hi) in h.iter().enumerate() {
                for (k, &c) in hi.iter().enumerate() {
                    m.insert(Cell::H(UnitId::N3(unit), i as u8, k as u8), c);
                }
            }
        }
        let _ = st;
        m
    }

    /// Assemble a fixture from a witness. Uses `LeafInput::Masked` automatically at exact `0xF6`
    /// (required by P2-2) and `LeafInput::Clear` otherwise.
    pub fn assemble(
        st: &N3ModeTStmt,
        w: &ModeTWitness,
        zeta: Vec<E>,
        leaf_tables: Option<Vec<Vec<E>>>,
        o: &ProveOpts,
    ) -> N3TFix {
        let tables = leaf_tables.unwrap_or_else(|| leaf_tables_from_cols(&st.params, &w.cols));
        let leaf = if is_v6zk(st.byte) {
            let kappas = default_kappas(&zeta);
            leaf_input_masked(zeta, &tables, kappas, &w.leaf_masks, default_leaf_masks())
        } else {
            leaf_input(zeta, &tables)
        };
        let cert = prove_n3_mode_t(st, w, &leaf, o);
        N3TFix { st: st.clone(), w: w.clone(), leaf_tables: tables, leaf, cert, cells: cells_of(st, w) }
    }

    /// Assemble a fixture with an explicit [`LeafInput`] (used by P2-2 clear-leaf refusal tests).
    pub fn assemble_with_leaf(
        st: &N3ModeTStmt,
        w: &ModeTWitness,
        leaf_tables: Vec<Vec<E>>,
        leaf: LeafInput,
        o: &ProveOpts,
    ) -> N3TFix {
        let cert = prove_n3_mode_t(st, w, &leaf, o);
        N3TFix { st: st.clone(), w: w.clone(), leaf_tables, leaf, cert, cells: cells_of(st, w) }
    }

    /// An honest fixture on `codes` (a pure function of the arguments and `seed`).
    pub fn fixture(st: &N3ModeTStmt, codes: &[u16], seed: u64) -> N3TFix {
        let mut g = Prng(seed);
        let w = honest_witness(st, codes, &mut g, false);
        let zeta = g.ext_n(st.ns());
        assemble(st, &w, zeta, None, &ProveOpts::default())
    }

    impl N3TFix {
        /// Re-prove after the witness was edited.
        pub fn reprove(&self, w: &ModeTWitness, o: &ProveOpts) -> N3TFix {
            assemble(&self.st, w, self.leaf.zeta().to_vec(), None, o)
        }

        pub fn verify(&self) -> Result<N3ModeTOut, Refusal> {
            verify_n3_mode_t(&self.st, &self.leaf, &self.cert)
        }
    }

    // ------------------------------------------------------------ the discharge model

    /// The checks a control can switch off.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Guard {
        SigmaT,
        SigmaB,
        XcloseZ,
        /// XCLOSE_B of column `j`.
        XcloseB(u8),
        Sink,
        /// The range tree `t` (the leg of that tree is not ranged).
        Range(u8),
        /// The top limb of tree `t` is ranged at exactly `width - 24 (m - 1)` bits (S-2).
        TopExact(u8),
        MaskOnce,
    }

    #[derive(Clone, Debug, Default)]
    pub struct ModeTChecks {
        off: Vec<Guard>,
    }

    impl ModeTChecks {
        pub fn all() -> Self {
            ModeTChecks::default()
        }
        pub fn off(mut self, g: Guard) -> Self {
            self.off.push(g);
            self
        }
        pub fn on(&self, g: Guard) -> bool {
            !self.off.contains(&g)
        }
    }

    fn guard_of(kind: ClaimKind) -> Option<Guard> {
        match kind {
            ClaimKind::N3Sigma(K_TIE) => Some(Guard::SigmaT),
            ClaimKind::N3Sigma(K_BIND) => Some(Guard::SigmaB),
            ClaimKind::N3Link(K_XZ) => Some(Guard::XcloseZ),
            ClaimKind::N3Link(k) if (K_XB0..K_XB0 + NCOLS as u8).contains(&k) => Some(Guard::XcloseB(k - K_XB0)),
            _ => None,
        }
    }

    /// The O_end side: each claim holds on the committed cells, or it is refused by its name.
    pub fn check_claims_t(claims: &[Claim], o: &Oracle, checks: &ModeTChecks) -> Result<(), Refusal> {
        for c in claims {
            if guard_of(c.kind).is_some_and(|g| !checks.on(g)) {
                continue;
            }
            match o.eval(&c.form) {
                None => return Err(Refusal::StmtShape),
                Some(v) if v == c.value => {}
                Some(_) => return Err(refusal_for_claim(c.kind)),
            }
        }
        Ok(())
    }

    /// The range trees of the layer batch: every leaf is in `[0, 2^width)` (the top limb at its
    /// exact width unless `TopExact` is off, then at 24 bits: the R2 mutant).
    pub fn check_ranges_t(ranges: &[RangeSpec], tables: &[Vec<E>], checks: &ModeTChecks) -> Result<(), Refusal> {
        if ranges.len() != NLEAF || tables.len() != NLEAF {
            return Err(Refusal::StmtShape);
        }
        for rs in ranges {
            if !checks.on(Guard::Range(rs.tree as u8)) {
                continue;
            }
            let mut w = rs.width;
            if w < 24 && !checks.on(Guard::TopExact(rs.tree as u8)) {
                w = 24;
            }
            for v in &tables[rs.tree] {
                let c = v.coords();
                if !c[1].is_zero() || !c[2].is_zero() || canon(c[0]) >> w != 0 {
                    return Err(Refusal::N3(N3Name::ModeTRange));
                }
            }
        }
        Ok(())
    }

    /// `G~(rho)` by the pushforward `Y_rho = k_*(eq_rho)` and `<Y_rho, G>` (the layer-15 family path).
    pub fn g_mle_pushforward(rho: &[E], nd: usize, ns: usize, codes: &[u16], gk: &[E]) -> E {
        let (ec, er) = (eq_tab(&rho[..nd]), eq_tab(&rho[nd..]));
        let mut y = vec![E::zero(); NCODES];
        for c in 0..1usize << nd {
            for i in 0..1usize << ns {
                let k = codes[(c << ns) | i] as usize;
                y[k] += ec[c] * er[i];
            }
        }
        y.iter().zip(gk).fold(E::zero(), |a, (&yy, &g)| a + yy * g)
    }

    /// The sink discharge of layer 15: `G~(rho) + kappa m_G = a_g` for the codes of the layer.
    pub fn check_sink_t(
        sink: &SinkG,
        st: &N3ModeTStmt,
        codes: &[u16],
        o: &Oracle,
        checks: &ModeTChecks,
    ) -> Result<(), Refusal> {
        if !checks.on(Guard::Sink) {
            return Ok(());
        }
        let gk = st.table.g_by_code(sink.lambda1, sink.lambda2);
        let g = g_mle_pushforward(&sink.rho, st.nd(), st.ns(), codes, &gk);
        let m = *o.0.get(&Cell::Mask(sink.mask)).ok_or(Refusal::StmtShape)?;
        if g + sink.kappa * m == sink.a_g { Ok(()) } else { Err(Refusal::N3(N3Name::ModeTSink)) }
    }

    /// READ_ONCE: delegates to production [`check_mask_once_prod`] unless `Guard::MaskOnce` is off.
    pub fn check_mask_once(claims: &[Claim], sink: &SinkG, leaf: &LeafInput, checks: &ModeTChecks) -> Result<(), Refusal> {
        if !checks.on(Guard::MaskOnce) {
            return Ok(());
        }
        check_mask_once_prod(claims, sink, leaf)
    }

    /// Verify and discharge every claim of the certificate against a fixture's oracle.
    pub fn verdict(f: &N3TFix, checks: &ModeTChecks) -> Result<N3ModeTOut, Refusal> {
        verdict_with(f, &f.cert, &f.cells, &f.w.codes, &f.leaf_tables, &f.leaf, checks, &VerifyOpts::default())
    }

    /// The same with every input named (a forgery test swaps 1 of them).
    #[allow(clippy::too_many_arguments)]
    pub fn verdict_with(
        f: &N3TFix,
        cert: &N3ModeTCert,
        cells: &BTreeMap<Cell, E>,
        codes: &[u16],
        tables: &[Vec<E>],
        leaf: &LeafInput,
        checks: &ModeTChecks,
        o: &VerifyOpts,
    ) -> Result<N3ModeTOut, Refusal> {
        let mut tr = n3_mode_t_chain(&f.st, leaf);
        let out = verify_n3_mode_t_on(&f.st, leaf, cert, &mut tr, o)?;
        let orc = Oracle(cells.clone());
        check_claims_t(&out.claims, &orc, checks)?;
        check_sink_t(&out.sink, &f.st, codes, &orc, checks)?;
        check_mask_once(&out.claims, &out.sink, leaf, checks)?;
        check_ranges_t(&out.ranges, tables, checks)?;
        Ok(out)
    }

    /// Discharge a verified [`N3ModeTOut`] produced by the live caller (`full_n3::verify_live_on`)
    /// against an oracle's committed cells, codes, and RTIE leaf tables.
    pub fn discharge_live_out(
        st: &N3ModeTStmt,
        cells: &BTreeMap<Cell, E>,
        codes: &[u16],
        tables: &[Vec<E>],
        leaf: &LeafInput,
        out: &N3ModeTOut,
        checks: &ModeTChecks,
    ) -> Result<(), Refusal> {
        let orc = Oracle(cells.clone());
        check_claims_t(&out.claims, &orc, checks)?;
        check_sink_t(&out.sink, st, codes, &orc, checks)?;
        check_mask_once(&out.claims, &out.sink, leaf, checks)?;
        check_ranges_t(&out.ranges, tables, checks)?;
        Ok(())
    }

    // ------------------------------------------------------------ the legacy relation, for the counterexample

    pub fn legacy_accepts(four_n: u64, m: u64, r: u64, rb: u32, w: u32) -> bool {
        let a = subp(addp(r, r), 1);
        let b = addp(addp(r, r), 1);
        let lo = subp(four_n, mulp(mulp(a, a), m));
        let hi = subp(subp(mulp(mulp(b, b), m), four_n), 1);
        r >= 1 && (r - 1) >> rb == 0 && lo >> w == 0 && hi >> w == 0
    }

    pub fn signed_to_p(v: i128) -> u64 {
        signed_p(v)
    }
}
