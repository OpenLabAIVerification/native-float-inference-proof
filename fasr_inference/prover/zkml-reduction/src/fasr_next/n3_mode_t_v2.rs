use crate::class_a_v6::OEndExpect;
use crate::committed_rowscale::{RmsSiteOwner, owner_of_logical_slot};
use crate::fasr_next::cast_table::CodeTable;
use crate::fasr_next::field::{B, ChallengeField, eq_eval, interp_at};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, absorb_ext, challenges};
use crate::fasr_next::ft_stack::{RtieMaskedProof, RtieVerified, verify_rtie_masked_v7};
use crate::fasr_next::head_masked::{
    Cell, Claim, ClaimKind, E, LinForm, MaskId, Refusal, UnitId, UnitProof, UnitReplay, e_u,
    eq_tab, form_h_at, is_mask_cell, kappa, pow2_inv, read_counts, verify_unit,
};
use crate::fasr_next::n3_iface::N3LayerSite;
use crate::fasr_next::n3_slot0::mode_t::{
    self, K_BIND, K_TIE, N3FinalProof, N3Home, N3ModeTCert, N3ModeTNote, N3_MG_LAYER15_RS_GROUP,
    NCODES, Q_N3_OEND_READER, REL_EXACT_UNSHIFTED, RangeSpec, T_DELTA, T_LAMBDA, T_STMT, T_TAU,
    U_BIND, U_TIE, check_n3_final_presence, check_n3_x2_presence, n3_final_required_at,
    n3_home_of_round, n3_x2_required_at, tie_shape,
};
use crate::fasr_next::n3_slot0::{N3Col, N3Name, N3Out};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use ark_ff::{One, Zero};
use std::sync::Arc;
use zkml_verifier::fasr_next::{TYPE_BF16, is_v7zk};
pub use zkml_verifier::registration_v4::wrange::{
    EMB_BF16_E_HI, EMB_BF16_MAX_ABS, NAME_V7_EMB_BF16_E_HI, check_v7_emb_bf16_e_hi,
};

// ---------------------------------------------------------------- constants

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
const P_GL: u64 = 0xFFFF_FFFF_0000_0001;
/// Radix bit width for base-`2^17` limb decomposition.
pub const RADIX_B_BITS: u32 = 17;
/// Radix `B = 2^17 = 131,072`.
pub const RADIX_B: u64 = 1u64 << RADIX_B_BITS;
/// Upstream magnitude bound: `|X_i| < 2^35`.
pub const MAX_X_ABS_BITS: u32 = 35;
/// Canonical dead-row odd scale (`S = 0 -> u = 16,385`, `lo = 8,192`, `hi = 0`).
pub const DEAD_U: u64 = 16_385;
/// `2^83` in 9 base-`2^17` digits (`2^83 = 32,768 * (2^17)^4`).
pub const T83_DIGS: [u64; 9] = [0, 0, 0, 0, 32_768, 0, 0, 0, 0];
/// `2^83 + 1` in 9 base-`2^17` digits.
pub const T83_P1_DIGS: [u64; 9] = [1, 0, 0, 0, 32_768, 0, 0, 0, 0];

/// Total atoms in `U_B` v2: atom `0` is `u` on Oracle 6, atoms `1..=107` are Oracle-1 cols `0..107`.
pub const NCOLS_V2: usize = 108;
/// Direct committed Oracle-1 columns per Mode T v2 site (`col_idx = atom - 1` in `0..107`).
pub const N_O1_COLS_V2: usize = 107;
/// Direct committed Oracle-1 range-checked columns in Mode T v2.
pub const NLEAF_V2: usize = 85;
/// Algebraic equations combined by `delta` in `U_B` v2.
pub const N_EQ_V2: usize = 110;
/// Total linear claims emitted by Mode T v2 (`1 SIGMA_T + 1 XCLOSE_Z + 1 SIGMA_B + 108 XCLOSE_B`).
pub const N_MODE_T_V2_CLAIMS: usize = NCOLS_V2 + 3;
/// Total live discharge duties for one Mode T v2 site (`111` claims + `1` sink + `85` ranges).
pub const N_MODE_T_V2_DUTIES: usize = N_MODE_T_V2_CLAIMS + 1 + NLEAF_V2;
/// Internal mask scalars of Mode T v2 (`m_G`, `m_Z`, and `108` column masks).
pub const NMASK_V2: usize = NCOLS_V2 + 2;
/// Distinct raised-coordinate chromatic colors (`0..=8`).
pub const UB_V2_COLOR_COUNT: usize = 9;
/// Maximum round-mask univariate degree admitted by `ROUND_FRAME = 32` (`TieKind::Block32`).
pub const MAX_RLD_DEG_V2: usize = 7;
/// Minimum row variables needed to host all 9 chromatic colors `0..=8` (`2^9 = 512` rows).
pub const NS_MIN_V2: usize = 9;
/// Production row variables (`2^12 = 4,096` rows).
pub const NS_PROD_V2: usize = 12;
/// Maximum supported row variables.
pub const NS_MAX_V2: usize = 24;
/// Production channel variables (`d_model = 2^11 = 2,048`).
pub const ND_PROD_V2: usize = 11;

/// Mask ids on `MaskId::N3` for Mode T v2 (disjoint from Mode F `0..=10`).
pub const M_G_V2: u8 = 16;
pub const M_Z_V2: u8 = 17;
pub const M_COL0_V2: u8 = 18;
pub const M_GRP0_V2: u8 = 126;
pub const M_LEAF0_V2: u8 = 128;

/// Claim link tags on `ClaimKind::N3Link` for Mode T v2.
pub const K_XZ_V2: u8 = 20;
pub const K_XB0_V2: u8 = 21;

/// Domain-separation tag for the `U_B` v2 zero-check evaluation point `zeta`.
pub const T_ZETA: Tag = Tag::new(b"n3t2/zeta");
/// Domain label deriving Mode T v2 layer-15 masks from the layer-15 mask seed.
pub const N3_V2_LAYER_MASK_LABEL: &[u8] = b"fasr.zf.n3t.v2";

/// Minimum admitted `X2` (`dc.attn`) producer frac at `0xF7` (`fx = 21`).
pub const N3_V2_ATTN_FRAC_MIN: u32 = 21;
/// Maximum admitted `X2` (`dc.attn`) producer frac at `0xF7` (`shift = 48 - 21 = 27 = 62 - 35`,
/// keeping `(2^35 - 1) << shift <= CLIP = 2^62 - 1`).
pub const N3_V2_ATTN_FRAC_MAX: u32 = 48;

/// Site-0 `R-S` scalar group count (`M_Z_V2` + `107` Oracle-1 column masks = `108`).
pub const N3_V2_SITE0_RS_COUNT: u64 = 108;
/// First `R-S` scalar group of Site 0, anchored directly below `E5_FOLD_RS_GROUP = 16,354`.
pub const N3_V2_SITE0_RS_FIRST_VAL: u64 =
    crate::skel::mask_slot::E5_FOLD_RS_GROUP - N3_V2_SITE0_RS_COUNT;

/// Site-1 (`X2`) `R-S` Block32 round-frame band (`[15_856..16_136)`, 35 frames x 8 groups = 280 groups).
pub const N3_V2_SITE1_BLOCK_RS_FIRST: u64 = crate::skel::mask_slot::N3_V7_SITE1_BLOCK_RS_FIRST;
pub const N3_V2_SITE1_BLOCK_FRAMES: u64 = crate::skel::mask_slot::N3_V7_SITE1_BLOCK_FRAMES;
/// Site-1 1-group alignment pad (`q = 16_136`, strictly 0-read).
pub const N3_V2_SITE1_ALIGN_PAD_RS: u64 = crate::skel::mask_slot::N3_V7_SITE1_ALIGN_PAD_RS;
/// Site-1 (`X2`) `R-S` scalar homes (`[16_137..16_246)` = 109 groups: `M_G`, `M_Z`, `M_COL[1..=107]`).
pub const N3_V2_SITE1_MG_RS_GROUP: u64 = crate::skel::mask_slot::N3_MG_X2_RS_GROUP;
pub const N3_V2_SITE1_MZ_RS_GROUP: u64 = crate::skel::mask_slot::N3_MZ_X2_RS_GROUP;
pub const N3_V2_SITE1_MCOL_RS_FIRST: u64 = crate::skel::mask_slot::N3_MCOL_X2_RS_FIRST;

/// Exact 9-color chromatic schedule (`0..=8`) for the 108 masked atoms of `U_B` v2.
/// Zero distinct-atom bilinear pairs share a color (123 bilinear pairs, 24 self-squares).
pub const UB_V2_COLORS: [usize; NCOLS_V2] = [
    // 0..=6: u, lo, hi, live, S_inv, is_u1, u_m1_inv
    1, 1, 1, 0, 2, 0, 2,
    // 7..=11: S_digs[0..5]
    3, 3, 3, 3, 3,
    // 12..=15: S_carries[0..4]
    8, 8, 8, 8,
    // 16..=18: lower[0..3]
    5, 6, 7,
    // 19..=21: upper[0..3]
    5, 6, 7,
    // 22..=26: lower_sq_digs[0..5]
    4, 4, 4, 4, 4,
    // 27..=30: lower_sq_carries[0..4]
    8, 8, 8, 8,
    // 31..=35: upper_sq_digs[0..5]
    4, 4, 4, 4, 4,
    // 36..=39: upper_sq_carries[0..4]
    8, 8, 8, 8,
    // 40..=48: p_lo_digs[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 49..=56: p_lo_carries[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
    // 57..=65: p_hi_digs[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 66..=73: p_hi_carries[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
    // 74..=82: slack_lo[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 83..=90: b_lo[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
    // 91..=99: slack_hi[0..9]
    8, 8, 8, 8, 8, 8, 8, 8, 8,
    // 100..=107: b_hi[0..8]
    8, 8, 8, 8, 8, 8, 8, 8,
];

/// Exact per-round univariate degrees for `U_B` v2 (`r in 0..12`, peak degree `5 <= 7`).
pub const UB_V2_DEGS: [usize; 12] = [5, 4, 4, 4, 4, 5, 5, 5, 5, 3, 3, 3];

/// Exact Oracle-1 column indices (`0..107`) of the 85 range-checked Mode T v2 columns.
pub const N3_V2_RANGE_COL_IDX: [usize; NLEAF_V2] = [
    // 0..=1: lo (0), hi (1)
    0, 1,
    // 2..=6: S_digs[0..5] (6..=10)
    6, 7, 8, 9, 10,
    // 7..=10: S_carries[0..4] (11..=14)
    11, 12, 13, 14,
    // 11..=12: lower[0..2] (15..=16)
    15, 16,
    // 13..=14: upper[0..2] (18..=19)
    18, 19,
    // 15..=19: lower_sq_digs[0..5] (21..=25)
    21, 22, 23, 24, 25,
    // 20..=23: lower_sq_carries[0..4] (26..=29)
    26, 27, 28, 29,
    // 24..=28: upper_sq_digs[0..5] (30..=34)
    30, 31, 32, 33, 34,
    // 29..=32: upper_sq_carries[0..4] (35..=38)
    35, 36, 37, 38,
    // 33..=41: p_lo_digs[0..9] (39..=47)
    39, 40, 41, 42, 43, 44, 45, 46, 47,
    // 42..=49: p_lo_carries[0..8] (48..=55)
    48, 49, 50, 51, 52, 53, 54, 55,
    // 50..=58: p_hi_digs[0..9] (56..=64)
    56, 57, 58, 59, 60, 61, 62, 63, 64,
    // 59..=66: p_hi_carries[0..8] (65..=72)
    65, 66, 67, 68, 69, 70, 71, 72,
    // 67..=75: slack_lo[0..9] (73..=81)
    73, 74, 75, 76, 77, 78, 79, 80, 81,
    // 76..=84: slack_hi[0..9] (90..=98)
    90, 91, 92, 93, 94, 95, 96, 97, 98,
];

/// Exact bit widths (`<= 20 <= RT = 24`) of the 85 range-checked Mode T v2 columns.
pub const N3_V2_RANGE_WIDTHS: [u32; NLEAF_V2] = [
    // lo, hi
    17, 16,
    // S_digs[0..5]
    17, 17, 17, 17, 13,
    // S_carries[0..4]
    12, 12, 12, 12,
    // lower[0..2]
    17, 17,
    // upper[0..2]
    17, 17,
    // lower_sq_digs[0..5]
    17, 17, 17, 17, 2,
    // lower_sq_carries[0..4]
    20, 20, 20, 20,
    // upper_sq_digs[0..5]
    17, 17, 17, 17, 2,
    // upper_sq_carries[0..4]
    20, 20, 20, 20,
    // p_lo_digs[0..9]
    17, 17, 17, 17, 17, 17, 17, 17, 15,
    // p_lo_carries[0..8]
    20, 20, 20, 20, 20, 20, 20, 20,
    // p_hi_digs[0..9]
    17, 17, 17, 17, 17, 17, 17, 17, 15,
    // p_hi_carries[0..8]
    20, 20, 20, 20, 20, 20, 20, 20,
    // slack_lo[0..9]
    17, 17, 17, 17, 17, 17, 17, 17, 17,
    // slack_hi[0..9]
    17, 17, 17, 17, 17, 17, 17, 17, 17,
];

/// Map a Mode T v2 internal `MaskId::N3(id)` scalar (`M_G_V2`, `M_Z_V2`, `M_COL0_V2..+108`)
/// to its exact Site-0 (`X3`) mask home (`None` outside the 110 internal v2 masks):
/// * `M_G_V2 (16)` -> `LayerRs(16_383)` (top of layer `R-S`)
/// * `M_COL0_V2 (18)` -> `Scal(1394)` (logical sentinel; at `0xF7` actual `O_end` home is `OEND_V7_N3_U[slot]`)
/// * `M_Z_V2 (17)` -> `LayerRs(16_246)` (`N3_V2_SITE0_RS_FIRST_VAL`)
/// * `M_COL0_V2 + j` (`j in 1..=107`) -> `LayerRs(16_246 + j)` (`[16_247..16_354)`)
pub const fn n3_v2_home_of_mask(id: u8) -> Option<N3Home> {
    if id == M_G_V2 {
        Some(N3Home::LayerRs(N3_MG_LAYER15_RS_GROUP))
    } else if id == M_Z_V2 {
        Some(N3Home::LayerRs(N3_V2_SITE0_RS_FIRST_VAL))
    } else if id == M_COL0_V2 {
        Some(N3Home::Scal(Q_N3_OEND_READER))
    } else if id > M_COL0_V2 && (id as usize) < (M_COL0_V2 as usize) + NCOLS_V2 {
        Some(N3Home::LayerRs(N3_V2_SITE0_RS_FIRST_VAL + (id - M_COL0_V2) as u64))
    } else {
        None
    }
}

/// Site-parameterized Mode T v2 scalar mask home on layer `l` at `0xF7`:
/// - `X3` (Site 0): `M_G = LayerRs(16_383)`, `M_Z = LayerRs(16_246)`, `M_COL[1..=107] = LayerRs(16_247..16_354)`.
/// - `X2` (Site 1): `M_G = LayerRs(16_137)`, `M_Z = LayerRs(16_138)`, `M_COL[1..=107] = LayerRs(16_139..16_246)`.
/// - `M_COL0_V2` (`u` mask) maps to `Scal(Q_N3_OEND_READER)` here; use [`n3_v2_home_of_mask_v7`] for
///   its exact `O_end` `OEND_V7_N3_U[logical_slot]` absolute cell.
pub const fn n3_v2_home_of_mask_site(site: N3LayerSite, id: u8) -> Option<N3Home> {
    match site {
        N3LayerSite::X3 => n3_v2_home_of_mask(id),
        N3LayerSite::X2 => {
            if id == M_G_V2 {
                Some(N3Home::LayerRs(N3_V2_SITE1_MG_RS_GROUP))
            } else if id == M_Z_V2 {
                Some(N3Home::LayerRs(N3_V2_SITE1_MZ_RS_GROUP))
            } else if id == M_COL0_V2 {
                Some(N3Home::Scal(Q_N3_OEND_READER))
            } else if id > M_COL0_V2 && (id as usize) < (M_COL0_V2 as usize) + NCOLS_V2 {
                Some(N3Home::LayerRs(N3_V2_SITE1_MCOL_RS_FIRST + (id - M_COL0_V2 - 1) as u64))
            } else {
                None
            }
        }
    }
}

/// Exact `0xF7` scalar mask home resolving `M_COL0_V2` directly to `OendScalAbs(oend_v7_n3_u_abs(slot_base, logical_slot))`.
pub const fn n3_v2_home_of_mask_v7(
    site: N3LayerSite,
    slot_base: u64,
    logical_slot: usize,
    id: u8,
) -> Option<N3Home> {
    if id == M_COL0_V2 {
        if logical_slot < crate::skel::mask_slot::OEND_V7_N3_U_COUNT as usize {
            Some(N3Home::OendScalAbs(crate::skel::mask_slot::oend_v7_n3_u_abs(
                slot_base,
                logical_slot,
            )))
        } else {
            None
        }
    } else {
        n3_v2_home_of_mask_site(site, id)
    }
}

/// Site-parameterized Mode T v2 round-frame mask home on layer `l` at `0xF7`:
/// - `X3` (Site 0): `LayerRb(12_253 + frame_idx)` (`23 U_T + 12 U_B = 35` frames in `R-B`).
/// - `X2` (Site 1): `LayerRsBlock32(15_856 + 8 * frame_idx)` (`35` 8-aligned Block32 frames in `R-S [15_856..16_136)`).
pub const fn n3_v2_home_of_round_site(
    site: N3LayerSite,
    unit_id: u8,
    round: usize,
) -> Option<N3Home> {
    match site {
        N3LayerSite::X3 => n3_home_of_round(unit_id, round),
        N3LayerSite::X2 => {
            let idx = if unit_id == U_TIE && (round as u64) < mode_t::N3_OPTA_RB_TIE_FRAMES {
                round as u64
            } else if unit_id == U_BIND && (round as u64) < mode_t::N3_OPTA_RB_BIND_FRAMES {
                mode_t::N3_OPTA_RB_TIE_FRAMES + round as u64
            } else {
                return None;
            };
            Some(N3Home::LayerRsBlock32(N3_V2_SITE1_BLOCK_RS_FIRST + 8 * idx))
        }
    }
}

/// Canonical logical row-scale slot (`0..2*n_layers + 1`) owned by per-layer `(layer, site)`:
/// - `(n_layers - 1, X3)` -> `0` (`rowscale_vec_{2*L}`)
/// - `(l, X2)` -> `2 + 2*l` (`rowscale_vec_{2*l + 1}`)
/// - `(l, X3)` for `l + 1 < n_layers` -> `3 + 2*l` (`rowscale_vec_{2*l + 2}`)
pub const fn logical_slot_of_layer_site(
    layer: u16,
    n_layers: u16,
    site: N3LayerSite,
) -> Option<u32> {
    if n_layers == 0 || layer >= n_layers {
        return None;
    }
    match site {
        N3LayerSite::X3 => {
            if layer + 1 == n_layers {
                Some(0)
            } else {
                Some(3 + 2 * (layer as u32))
            }
        }
        N3LayerSite::X2 => Some(2 + 2 * (layer as u32)),
    }
}

/// Inverse of [`logical_slot_of_layer_site`] for per-layer sites (returns `None` for slot `1` = `x0(gather)`).
pub const fn layer_site_of_logical_slot(
    logical_slot: u32,
    n_layers: u16,
) -> Option<(u16, N3LayerSite)> {
    if n_layers == 0 {
        return None;
    }
    if logical_slot == 0 {
        return Some((n_layers - 1, N3LayerSite::X3));
    }
    if logical_slot == 1 {
        return None;
    }
    if logical_slot % 2 == 0 {
        let l = (logical_slot - 2) / 2;
        if l < n_layers as u32 {
            Some((l as u16, N3LayerSite::X2))
        } else {
            None
        }
    } else {
        let l = (logical_slot - 3) / 2;
        if l + 1 < n_layers as u32 {
            Some((l as u16, N3LayerSite::X3))
        } else {
            None
        }
    }
}

/// Site-aware Oracle-1 column offset inside `C2P_MAIN(l)` at statement byte `stmt`:
/// - `X3`: `B - (107 - col_idx) << ns`
/// - `X2`: `B - (214 - col_idx) << ns`
/// Refuses overlap with `data_end` or `X2` off `0xF7`.
pub fn n3_main_col_offset_at(
    stmt: u8,
    site: N3LayerSite,
    log_n: u32,
    data_end: u64,
    ns: u32,
    col_idx: u64,
) -> Result<u64, String> {
    crate::fasr_next::n3_iface::n3_main_col_offset_for_site(stmt, site, log_n, data_end, ns, col_idx)
}

/// The committed cell of Mode T v2 atom `j` (`0..108`) at row `i`:
/// atom `0` is `Cell::Rs(i)` (Oracle 6); atom `j` (`1..=107`) is `Cell::N3(N3Col::V2((j - 1) as u8), i)`.
pub const fn col_cell_v2(j: usize, i: u32) -> Cell {
    if j == 0 {
        Cell::Rs(i)
    } else {
        Cell::N3(N3Col::V2((j - 1) as u8), i)
    }
}

const fn n3_v2_layout_invariants() -> bool {
    // 1. Exact dimensions and byte-id headroom.
    if NCOLS_V2 != 108
        || N_O1_COLS_V2 != 107
        || NLEAF_V2 != 85
        || N_EQ_V2 != 110
        || N_MODE_T_V2_CLAIMS != 111
        || N_MODE_T_V2_DUTIES != 197
        || N3_V2_SITE0_RS_FIRST_VAL != 16_246
    {
        return false;
    }
    if (M_COL0_V2 as usize) + (NCOLS_V2 - 1) > 255
        || (M_LEAF0_V2 as usize) + (NLEAF_V2 - 1) > 255
        || (K_XB0_V2 as usize) + (NCOLS_V2 - 1) > 255
    {
        return false;
    }
    if (M_COL0_V2 as usize) + NCOLS_V2 > M_GRP0_V2 as usize || (M_GRP0_V2 as usize) + 2 > M_LEAF0_V2 as usize {
        return false;
    }
    // 2. 85 range col indices strictly increasing in 0..107, all widths in 1..=20.
    let mut t = 0usize;
    while t < NLEAF_V2 {
        let idx = N3_V2_RANGE_COL_IDX[t];
        let w = N3_V2_RANGE_WIDTHS[t];
        if idx >= N_O1_COLS_V2 || w == 0 || w > 20 {
            return false;
        }
        if t > 0 && idx <= N3_V2_RANGE_COL_IDX[t - 1] {
            return false;
        }
        t += 1;
    }
    // 3. All 108 colors in 0..9 with exact class sizes [2, 3, 2, 5, 10, 2, 2, 2, 80].
    let mut color_counts = [0usize; UB_V2_COLOR_COUNT];
    let mut a = 0usize;
    while a < NCOLS_V2 {
        let c = UB_V2_COLORS[a];
        if c >= UB_V2_COLOR_COUNT {
            return false;
        }
        color_counts[c] += 1;
        a += 1;
    }
    let want_counts = [2usize, 3, 2, 5, 10, 2, 2, 2, 80];
    let mut c = 0usize;
    while c < UB_V2_COLOR_COUNT {
        if color_counts[c] != want_counts[c] {
            return false;
        }
        c += 1;
    }
    // 4. All UB_V2_DEGS[j] in 1..=7 (<= MAX_RLD_DEG_V2).
    let mut r = 0usize;
    while r < 12 {
        if UB_V2_DEGS[r] == 0 || UB_V2_DEGS[r] > MAX_RLD_DEG_V2 {
            return false;
        }
        r += 1;
    }
    // 5. n3_v2_home_of_mask is injective and disjoint over all 110 internal masks,
    //    and returns None outside [16..=125].
    match n3_v2_home_of_mask(M_G_V2) {
        Some(N3Home::LayerRs(q)) if q == 16_383 => {}
        _ => return false,
    }
    match n3_v2_home_of_mask(M_COL0_V2) {
        Some(N3Home::Scal(q)) if q == 1_394 => {}
        _ => return false,
    }
    let mut seen_site0 = [false; 108];
    let mut n_site0 = 0usize;
    let mut id = 0usize;
    while id < 256 {
        let h = n3_v2_home_of_mask(id as u8);
        let in_v2 = id >= M_G_V2 as usize && id < (M_COL0_V2 as usize) + NCOLS_V2;
        if !in_v2 {
            if h.is_some() {
                return false;
            }
        } else if id != M_G_V2 as usize && id != M_COL0_V2 as usize {
            match h {
                Some(N3Home::LayerRs(q)) => {
                    if q < N3_V2_SITE0_RS_FIRST_VAL || q >= crate::skel::mask_slot::E5_FOLD_RS_GROUP {
                        return false;
                    }
                    let slot = (q - N3_V2_SITE0_RS_FIRST_VAL) as usize;
                    if slot >= 108 || seen_site0[slot] {
                        return false;
                    }
                    seen_site0[slot] = true;
                    n_site0 += 1;
                }
                _ => return false,
            }
        }
        id += 1;
    }
    if n_site0 != 108 {
        return false;
    }
    // 6. Site-0 band [16_246..16_354) is disjoint from E5_FOLD_RS_GROUP (16_354) and M_G_V2 (16_383).
    if N3_V2_SITE0_RS_FIRST_VAL + N3_V2_SITE0_RS_COUNT != crate::skel::mask_slot::E5_FOLD_RS_GROUP {
        return false;
    }
    // 7. Site-1 (X2) R-S Block32 band [15_856..16_136), pad 16_136, and scalars [16_137..16_246).
    if N3_V2_SITE1_BLOCK_RS_FIRST != 15_856
        || N3_V2_SITE1_BLOCK_RS_FIRST % 8 != 0
        || N3_V2_SITE1_BLOCK_FRAMES != 35
        || N3_V2_SITE1_BLOCK_RS_FIRST + 8 * N3_V2_SITE1_BLOCK_FRAMES != N3_V2_SITE1_ALIGN_PAD_RS
        || N3_V2_SITE1_ALIGN_PAD_RS != 16_136
        || N3_V2_SITE1_MG_RS_GROUP != 16_137
        || N3_V2_SITE1_MZ_RS_GROUP != 16_138
        || N3_V2_SITE1_MCOL_RS_FIRST != 16_139
        || N3_V2_SITE1_MCOL_RS_FIRST + N_O1_COLS_V2 as u64 != N3_V2_SITE0_RS_FIRST_VAL
    {
        return false;
    }
    let mut r1 = 0usize;
    while r1 < 23 {
        match n3_v2_home_of_round_site(N3LayerSite::X2, U_TIE, r1) {
            Some(N3Home::LayerRsBlock32(q0)) if q0 == N3_V2_SITE1_BLOCK_RS_FIRST + 8 * r1 as u64 && q0 % 8 == 0 => {}
            _ => return false,
        }
        r1 += 1;
    }
    let mut r2 = 0usize;
    while r2 < 12 {
        match n3_v2_home_of_round_site(N3LayerSite::X2, U_BIND, r2) {
            Some(N3Home::LayerRsBlock32(q0)) if q0 == N3_V2_SITE1_BLOCK_RS_FIRST + 8 * (23 + r2) as u64 && q0 % 8 == 0 => {}
            _ => return false,
        }
        r2 += 1;
    }
    true
}

const _: () = assert!(
    n3_v2_layout_invariants(),
    "Mode T v2 range tables, colors, degrees, and R-S mask homes must satisfy all compile-time invariants"
);

// ---------------------------------------------------------------- public code table (v2)

/// The 6 public table columns (`sq[0..5]` base-`2^17` digits of `X^2`, plus `big` in `{0, 1}`)
/// over the `2^16` BF16 producer codes, derived deterministically by the verifier.
#[derive(Clone)]
pub struct ModeTTableV2 {
    pub sq: [Vec<u64>; 5],
    pub big: Vec<u8>,
    pub digest: [u8; 32],
}

impl std::fmt::Debug for ModeTTableV2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ModeTTableV2 {{ codes: {}, digest: {:02x?} }}",
            self.big.len(),
            &self.digest[..4]
        )
    }
}

impl ModeTTableV2 {
    /// Derive the 6 public columns (`sq[0..5]`, `big`) directly from a BF16 [`CodeTable`] at
    /// read frac `fx` (`fx = 21`, `NCODES = 65_536`).
    ///
    /// Supports both `ct.q.f <= fx` (exact left shift `fx - ct.q.f <= MAX_X_ABS_BITS`) and
    /// `ct.q.f > fx` (Catch #1 `X2` `dc.attn` rescaling: exact right shift `shift = ct.q.f - fx`,
    /// refusing `shift > 62 - MAX_X_ABS_BITS` (`f > 48` at `fx = 21`) and refusing any non-empty
    /// row whose low `shift` bits are non-zero).
    ///
    /// Empty code rows (including inf, NaN, `-0`, unused subnormals) and any row with
    /// `|X| >= 2^35` map to `big = 1, sq = [0; 5]`.
    pub fn from_code_table(ct: &CodeTable, fx: u32) -> Result<Self, String> {
        if ct.q.ty != TYPE_BF16 || ct.rows.len() != NCODES {
            return Err(format!(
                "n3_mode_t_v2: CodeTable requires BF16 with {NCODES} rows, got ty={} len={}",
                ct.q.ty,
                ct.rows.len()
            ));
        }
        let max_rshift = 62 - MAX_X_ABS_BITS; // 27 -> f <= 48 at fx = 21 (CLIP = 2^62 - 1)
        let rshift_opt = if ct.q.f > fx {
            let s = ct.q.f - fx;
            if s > max_rshift {
                return Err(format!(
                    "n3_mode_t_v2: unsupported frac pair f={} fx={fx} (right shift {s} > {max_rshift})",
                    ct.q.f
                ));
            }
            Some(s)
        } else {
            let s = fx - ct.q.f;
            if s > MAX_X_ABS_BITS {
                return Err(format!(
                    "n3_mode_t_v2: unsupported frac pair f={} fx={fx} (left shift {s} > {MAX_X_ABS_BITS})",
                    ct.q.f
                ));
            }
            None
        };
        let lim = 1u128 << MAX_X_ABS_BITS;
        let mask_b = (RADIX_B as u128) - 1;
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t v2 code table 2026-12-12");
        h.update(&ct.digest());
        for v in [
            u64::from(fx),
            u64::from(ct.q.f),
            u64::from(MAX_X_ABS_BITS),
            u64::from(RADIX_B_BITS),
        ] {
            h.update(&v.to_le_bytes());
        }
        let mut sq: [Vec<u64>; 5] = std::array::from_fn(|_| Vec::with_capacity(NCODES));
        let mut big = Vec::with_capacity(NCODES);
        for (code_idx, row) in ct.rows.iter().enumerate() {
            if row.is_empty() {
                for d in &mut sq {
                    d.push(0);
                }
                big.push(1);
                continue;
            }
            let x = if let Some(rshift) = rshift_opt {
                let lo_mask = (1u128 << rshift) - 1;
                if (u128::from(row.val.unsigned_abs()) & lo_mask) != 0 {
                    return Err(format!(
                        "n3_mode_t_v2: non-divisible mantissa at code {code_idx:#06x} val={} for right shift {rshift}",
                        row.val
                    ));
                }
                (row.val as i128) >> rshift
            } else {
                (row.val as i128) << (fx - ct.q.f)
            };
            let ax = x.unsigned_abs();
            if ax < lim {
                let mut s2 = ax * ax;
                for d in &mut sq {
                    d.push((s2 & mask_b) as u64);
                    s2 >>= RADIX_B_BITS;
                }
                debug_assert_eq!(s2, 0, "ax < 2^35 implies ax^2 < 2^70 < (2^17)^5");
                big.push(0);
            } else {
                for d in &mut sq {
                    d.push(0);
                }
                big.push(1);
            }
        }
        Ok(ModeTTableV2 { sq, big, digest: *h.finalize().as_bytes() })
    }

    /// Derive a synthetic 2^16 code table from explicit `VAL[k]` integers (for unit tests).
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_vals(val: &[i128], fx: u32, f: u32) -> Result<Self, String> {
        if val.len() != NCODES || f > fx || fx - f > MAX_X_ABS_BITS {
            return Err(format!(
                "n3_mode_t_v2: from_vals bad shape len={} f={f} fx={fx}",
                val.len()
            ));
        }
        let shift = fx - f;
        let lim = 1u128 << MAX_X_ABS_BITS;
        let mask_b = (RADIX_B as u128) - 1;
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t v2 vals table 2026-12-12");
        for v in [
            u64::from(fx),
            u64::from(f),
            u64::from(MAX_X_ABS_BITS),
            u64::from(RADIX_B_BITS),
        ] {
            h.update(&v.to_le_bytes());
        }
        let mut sq: [Vec<u64>; 5] = std::array::from_fn(|_| Vec::with_capacity(NCODES));
        let mut big = Vec::with_capacity(NCODES);
        for &v in val {
            h.update(&v.to_le_bytes());
            let ax = v.unsigned_abs().checked_shl(shift).unwrap_or(u128::MAX);
            if ax < lim {
                let mut s2 = ax * ax;
                for d in &mut sq {
                    d.push((s2 & mask_b) as u64);
                    s2 >>= RADIX_B_BITS;
                }
                big.push(0);
            } else {
                for d in &mut sq {
                    d.push(0);
                }
                big.push(1);
            }
        }
        Ok(ModeTTableV2 { sq, big, digest: *h.finalize().as_bytes() })
    }

    /// Combined code column `G(k) = sq[0][k] + lam[0]*sq[1][k] + ... + lam[3]*sq[4][k] + lam[4]*big[k]`.
    pub fn g_by_code(&self, lam: &[E; 5]) -> Vec<E> {
        (0..NCODES)
            .map(|k| {
                e_u(self.sq[0][k])
                    + lam[0] * e_u(self.sq[1][k])
                    + lam[1] * e_u(self.sq[2][k])
                    + lam[2] * e_u(self.sq[3][k])
                    + lam[3] * e_u(self.sq[4][k])
                    + lam[4] * e_u(u64::from(self.big[k]))
            })
            .collect()
    }
}

/// Cached verifier-derived production BF16 (`f = 21, fx = 21`) Mode T v2 code table.
pub fn production_bf16_mode_t_v2_table() -> Result<Arc<ModeTTableV2>, String> {
    bf16_mode_t_v2_table_for_frac(N3_V2_ATTN_FRAC_MIN)
}

/// Cached verifier-derived BF16 Mode T v2 code table at producer frac `f` (`21 <= f <= 48`,
/// read frac `fx = 21`). Used by `X3` (`f = 21`) and `X2` (`f = dc.attn`, typically `47`).
/// Refuses `f < 21` or `f > 48` by name.
pub fn bf16_mode_t_v2_table_for_frac(f: u32) -> Result<Arc<ModeTTableV2>, String> {
    use crate::fasr_next::cast_table::derive as derive_cast_table;
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    use zkml_verifier::fasr_next::{CastQuantizer, GRID_PIERRE_BF16, TIE_AWAY, ZERO_Z1};

    if !(N3_V2_ATTN_FRAC_MIN..=N3_V2_ATTN_FRAC_MAX).contains(&f) {
        return Err(format!(
            "n3_mode_t_v2: BF16 producer frac f={f} outside pinned [{N3_V2_ATTN_FRAC_MIN}, {N3_V2_ATTN_FRAC_MAX}]"
        ));
    }
    static CACHE: OnceLock<Mutex<BTreeMap<u32, Arc<ModeTTableV2>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(tbl) = guard.get(&f) {
            return Ok(Arc::clone(tbl));
        }
    }
    let q = CastQuantizer {
        ty: TYPE_BF16,
        grid: GRID_PIERRE_BF16,
        tie: TIE_AWAY,
        zero: ZERO_Z1,
        f,
        saturable: 0,
    };
    let ct = derive_cast_table(&q)
        .ok_or_else(|| format!("n3_mode_t_v2: bf16 f={f} CodeTable derive failed"))?;
    let tbl = Arc::new(ModeTTableV2::from_code_table(&ct, N3_V2_ATTN_FRAC_MIN)?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(f, Arc::clone(&tbl));
    }
    Ok(tbl)
}

// ---------------------------------------------------------------- mask derivation (W0B-7 v2)

fn draw_n3_v2_canon_word(
    layer15_mask_seed: &[u8; 32],
    kind: u8,
    idx: u32,
    word: u32,
) -> Result<u64, String> {
    let mut h = blake3::Hasher::new_keyed(layer15_mask_seed);
    let mut out = [0u8; 8];
    let mut res: Option<u64> = None;
    for ctr in 0u32..=u32::MAX {
        h.update(N3_V2_LAYER_MASK_LABEL);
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
        if v < P_GL {
            res = Some(v);
            break;
        }
        if ctr == u32::MAX {
            break;
        }
    }
    crate::wipe::scrub_blake3_hasher(&mut h);
    crate::wipe::scrub_bytes(&mut out);
    res.ok_or_else(|| {
        format!("derive_layer15_n3_v2_masks: rejection loop exhausted (kind={kind}, idx={idx}, word={word})")
    })
}

fn draw_n3_v2_ext(
    layer15_mask_seed: &[u8; 32],
    kind: u8,
    idx: u32,
) -> Result<E, String> {
    let w0 = draw_n3_v2_canon_word(layer15_mask_seed, kind, idx, 0)?;
    let w1 = draw_n3_v2_canon_word(layer15_mask_seed, kind, idx, 1)?;
    let w2 = draw_n3_v2_canon_word(layer15_mask_seed, kind, idx, 2)?;
    E::from_coords(&[B::from(w0), B::from(w1), B::from(w2)])
        .ok_or_else(|| format!("derive_layer15_n3_v2_masks: invalid GF(p^3) coords (kind={kind}, idx={idx})"))
}

/// Scrubbed canonical Goldilocks mask words for Mode T v2 staging on layer 15 (`"fasr.zf.n3t.v2"`).
pub struct N3V2MaskWords {
    /// `M_G_V2` (`LayerRs(16_383)`): 3 canonical Goldilocks words.
    pub m_g: crate::wipe::SecretVec<u64>,
    /// `M_COL0_V2` (`O_end Scal(1394)`): 3 canonical Goldilocks words.
    pub m_col0: crate::wipe::SecretVec<u64>,
    /// Site-0 `R-S` band `[16_246..16_354)` (`M_Z_V2` at slot 0, `M_COL0_V2 + 1..=107` at slots `1..=107`): `108 * 3 = 324` words.
    pub rs_site0: crate::wipe::SecretVec<u64>,
    /// Layer-15 `R-B` band `[12_253..12_288)` (`23` `U_T` + `12` `U_B` frames, `6 * 3 = 18` words/frame = `630` words).
    pub rb: crate::wipe::SecretVec<u64>,
}

/// Derive canonical Goldilocks mask words for Mode T v2 staging under `"fasr.zf.n3t.v2"`, held
/// exclusively in scrubbed [`crate::wipe::SecretVec`] buffers.
pub fn derive_layer15_n3_v2_mask_words(
    layer15_mask_seed: &[u8; 32],
) -> Result<N3V2MaskWords, String> {
    let mut m_g = crate::wipe::SecretVec::new(vec![0u64; 3]);
    for w in 0..3usize {
        m_g[w] = draw_n3_v2_canon_word(layer15_mask_seed, 1, 0, w as u32)?;
    }
    let mut m_col0 = crate::wipe::SecretVec::new(vec![0u64; 3]);
    for w in 0..3usize {
        m_col0[w] = draw_n3_v2_canon_word(layer15_mask_seed, 3, 0, w as u32)?;
    }
    let mut rs_site0 = crate::wipe::SecretVec::new(vec![0u64; N3_V2_SITE0_RS_COUNT as usize * 3]);
    for w in 0..3usize {
        rs_site0[w] = draw_n3_v2_canon_word(layer15_mask_seed, 2, 0, w as u32)?;
    }
    for j in 1..NCOLS_V2 {
        for w in 0..3usize {
            rs_site0[j * 3 + w] = draw_n3_v2_canon_word(layer15_mask_seed, 3, j as u32, w as u32)?;
        }
    }
    let tie_degs = tie_shape(ND_PROD_V2, NS_PROD_V2).degs();
    let bind_degs = bind_shape_v2(NS_PROD_V2).degs_vec();
    let mut rb = crate::wipe::SecretVec::new(vec![0u64; 35 * 18]);
    for (r, &d) in tie_degs.iter().enumerate() {
        for k in 0..=d {
            for w in 0..3usize {
                rb[r * 18 + k * 3 + w] =
                    draw_n3_v2_canon_word(layer15_mask_seed, 4, (r * 8 + k) as u32, w as u32)?;
            }
        }
    }
    for (r, &d) in bind_degs.iter().enumerate() {
        let frame = tie_degs.len() + r;
        for k in 0..=d {
            for w in 0..3usize {
                rb[frame * 18 + k * 3 + w] =
                    draw_n3_v2_canon_word(layer15_mask_seed, 5, (r * 8 + k) as u32, w as u32)?;
            }
        }
    }
    Ok(N3V2MaskWords { m_g, m_col0, rs_site0, rb })
}

/// Structured Mode T v2 masks derived under `"fasr.zf.n3t.v2"` for `U_T` (`nd + ns` rounds)
/// and `U_B` (`ns` rounds) with exact per-round polynomial degrees.
#[derive(Clone)]
pub struct N3V2Masks {
    pub m_g: E,
    pub m_z: E,
    pub m_cols: [E; NCOLS_V2],
    pub tie_mask_poly: Vec<Vec<E>>,
    pub bind_mask_poly: Vec<Vec<E>>,
}

impl Drop for N3V2Masks {
    fn drop(&mut self) {
        self.m_g = E::zero();
        self.m_z = E::zero();
        for m in &mut self.m_cols {
            *m = E::zero();
        }
        for row in &mut self.tie_mask_poly {
            crate::wipe::scrub_vec(row);
        }
        for row in &mut self.bind_mask_poly {
            crate::wipe::scrub_vec(row);
        }
    }
}

/// Derive all Mode T v2 masks (`m_g`, `m_z`, `m_cols[0..108]`, `tie_mask_poly`, `bind_mask_poly`)
/// from `layer15_mask_seed` under domain label `"fasr.zf.n3t.v2"`.
///
/// The derived field elements match the exact canonical Goldilocks words produced by
/// [`derive_layer15_n3_v2_mask_words`] at `(nd, ns) = (11, 12)`.
pub fn derive_layer15_n3_v2_masks(
    layer15_mask_seed: &[u8; 32],
    nd: usize,
    ns: usize,
) -> Result<N3V2Masks, String> {
    if nd == 0 || nd > ND_PROD_V2 || !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) {
        return Err(format!("derive_layer15_n3_v2_masks: bad dims nd={nd} ns={ns}"));
    }
    let m_g = draw_n3_v2_ext(layer15_mask_seed, 1, 0)?;
    let m_z = draw_n3_v2_ext(layer15_mask_seed, 2, 0)?;
    let mut m_cols = [E::zero(); NCOLS_V2];
    for (j, slot) in m_cols.iter_mut().enumerate() {
        *slot = draw_n3_v2_ext(layer15_mask_seed, 3, j as u32)?;
    }
    let tie_degs = tie_shape(nd, ns).degs();
    let mut tie_mask_poly = Vec::with_capacity(tie_degs.len());
    for (r, &d) in tie_degs.iter().enumerate() {
        let mut poly = Vec::with_capacity(d + 1);
        for k in 0..=d {
            poly.push(draw_n3_v2_ext(layer15_mask_seed, 4, (r * 8 + k) as u32)?);
        }
        tie_mask_poly.push(poly);
    }
    let bind_degs = bind_shape_v2(ns).degs_vec();
    let mut bind_mask_poly = Vec::with_capacity(bind_degs.len());
    for (r, &d) in bind_degs.iter().enumerate() {
        let mut poly = Vec::with_capacity(d + 1);
        for k in 0..=d {
            poly.push(draw_n3_v2_ext(layer15_mask_seed, 5, (r * 8 + k) as u32)?);
        }
        bind_mask_poly.push(poly);
    }
    Ok(N3V2Masks { m_g, m_z, m_cols, tie_mask_poly, bind_mask_poly })
}

// ---------------------------------------------------------------- statement, sink, sealed output

/// Public statement of a Mode T v2 certificate (`REL_EXACT_UNSHIFTED = 3`, byte `0xF7`).
#[derive(Clone, Debug)]
pub struct N3ModeTV2Stmt {
    pub byte: u8,
    pub head_norm_listed: bool,
    pub layer: u16,
    pub n_layers: u16,
    pub slot: u32,
    pub ns: usize,
    pub nd: usize,
    pub root: [u8; 32],
    pub table: Arc<ModeTTableV2>,
}

impl N3ModeTV2Stmt {

    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 mode t v2 stmt 2026-12-12");
        h.update(&[self.byte, u8::from(self.head_norm_listed)]);
        h.update(&self.layer.to_le_bytes());
        h.update(&self.n_layers.to_le_bytes());
        h.update(&self.slot.to_le_bytes());
        h.update(&(self.ns as u64).to_le_bytes());
        h.update(&(self.nd as u64).to_le_bytes());
        h.update(&u64::from(REL_EXACT_UNSHIFTED).to_le_bytes());
        h.update(&u64::from(<E as ChallengeField>::FIELD_ID).to_le_bytes());
        h.update(&self.root);
        h.update(&self.table.digest);
        *h.finalize().as_bytes()
    }

    pub fn ns(&self) -> usize {
        self.ns
    }

    pub fn nd(&self) -> usize {
        self.nd
    }
}

/// Layer-15 `SinkG` v2 claim for the BF16 code family:
/// `G~(r_g) + kappa_g * m_G = a_g`, where
/// `G(k) = sq[0][k] + lam[0]*sq[1][k] + lam[1]*sq[2][k] + lam[2]*sq[3][k] + lam[3]*sq[4][k] + lam[4]*big[k]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkGV2 {
    pub layer: u16,
    pub r_g: Vec<E>,
    pub lam: [E; 5],
    pub a_g: E,
    pub kappa_g: E,
    pub mask: MaskId,
}

/// Sealed output of a verified Mode T v2 certificate.
///
/// The private `seal` field ensures only [`verify_n3_mode_t_v2_on`] can construct an
/// `N3ModeTV2Out` (and therefore any sealed [`N3Out`] via [`Self::to_n3_out_with_root`]).
#[derive(Clone, Debug)]
pub struct N3ModeTV2Out {
    pub claims: Vec<Claim>,
    pub sink: SinkGV2,
    pub ranges: Vec<RangeSpec>,
    pub digest: [u8; 32],
    pub root: [u8; 32],
    pub layer: u16,
    pub nd: u32,
    pub ns: u32,
    st: N3ModeTV2Stmt,
    seal: (),
}

impl N3ModeTV2Out {
    pub fn sink_g(&self) -> &SinkGV2 {
        &self.sink
    }

    pub fn claims(&self) -> &[Claim] {
        &self.claims
    }

    pub fn st(&self) -> &N3ModeTV2Stmt {
        &self.st
    }

    pub fn to_n3_out(&self) -> N3Out {
        self.to_n3_out_with_root(self.root)
    }

    /// Convert this verified, sealed Mode T v2 output into a sealed [`N3Out`] carrying `root`
    /// (for `O_end` / Part 7 `p7_note_n3` boundary-root binding).
    pub fn to_n3_out_with_root(&self, root: [u8; 32]) -> N3Out {
        N3Out {
            lambda: self.claims.clone(),
            ranges: Vec::new(),
            digest: self.digest,
            root,
            seal: (),
        }
    }

    /// Canonical `root || digest` binding bytes matching `N3Out::bind_bytes`.
    pub fn bind_bytes(&self) -> Vec<u8> {
        let mut v = self.root.to_vec();
        v.extend_from_slice(&self.digest);
        v
    }
}

/// The 85 required range specifications for Mode T v2.
pub fn required_ranges_v2() -> Vec<RangeSpec> {
    N3_V2_RANGE_WIDTHS
        .iter()
        .enumerate()
        .map(|(tree, &width)| RangeSpec { tree, width })
        .collect()
}

// ---------------------------------------------------------------- chromatic unit and 110 equations

/// Chromatic multi-atom masked sum-check shape for `U_B` v2:
/// atom `0` is public `eq(zeta)` (`None`), atoms `1..=108` are raised at colors `UB_V2_COLORS[0..108]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChromaticShape {
    pub n: usize,
    pub degs: [usize; 12],
    pub t: [Option<usize>; NCOLS_V2 + 1],
}

impl ChromaticShape {
    /// Univariate degree bound of round `j` (`degs[j]` for `j < 12`, `3` for unraised rounds `j >= 12`).
    pub fn deg(&self, j: usize) -> usize {
        if j < self.degs.len() { self.degs[j] } else { 3 }
    }

    /// Per-round degrees of length `self.n`.
    pub fn degs_vec(&self) -> Vec<usize> {
        (0..self.n).map(|j| self.deg(j)).collect()
    }

    /// Number of masked atoms (`108` for `U_B` v2).
    pub fn masked(&self) -> usize {
        self.t.iter().flatten().count()
    }
}

/// Canonical `ChromaticShape` of `U_B` v2 at `ns` row variables (`ns >= 9`).
pub fn bind_shape_v2(ns: usize) -> ChromaticShape {
    let mut t = [None; NCOLS_V2 + 1];
    let mut j = 0usize;
    while j < NCOLS_V2 {
        t[j + 1] = Some(UB_V2_COLORS[j]);
        j += 1;
    }
    ChromaticShape { n: ns, degs: UB_V2_DEGS, t }
}

/// Verifier replay of a chromatic multi-atom masked sum-check unit (`U_B` v2).
///
/// Reuses the exact Fiat-Shamir tags (`MSC_MU_T`, `MSC_EPS`, `SC_ROUND`, `SC_CH`, `SC_FINALS`),
/// `mu_t`-before-`eps` order, form-(b) round encoding, and `field::interp_at` of
/// `head_masked::verify_unit`, while permitting multiple non-conflicting atoms to share a raised
/// coordinate color `c in 0..shape.n`.
pub fn verify_chromatic_unit<F: FsChain>(
    shape: &ChromaticShape,
    claim_run: E,
    p: &UnitProof,
    tr: &mut F,
) -> Result<UnitReplay, Refusal> {
    let n = shape.n;
    let mu = p.mu_t.ok_or(Refusal::NoMuT)?;
    if n == 0 || n > NS_MAX_V2 {
        return Err(Refusal::N3(N3Name::ModeTShape));
    }
    let mut used_colors = [false; NS_MAX_V2];
    for &opt_c in &shape.t {
        if let Some(c) = opt_c {
            if c >= n {
                return Err(Refusal::N3(N3Name::ModeTShape));
            }
            used_colors[c] = true;
        }
    }
    if p.msgs.len() != n {
        return Err(Refusal::RoundCount);
    }
    for (j, m) in p.msgs.iter().enumerate() {
        let dj = shape.deg(j);
        if dj == 0 || dj > MAX_RLD_DEG_V2 {
            return Err(Refusal::N3(N3Name::ModeTShape));
        }
        if m.len() != dj {
            return Err(Refusal::RoundLen);
        }
    }
    if p.finals.len() != shape.masked() {
        return Err(Refusal::FinalsCount);
    }
    absorb_ext(tr, MSC_MU_T, &[mu]);
    let eps = E::challenge(tr, MSC_EPS);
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
    for (c, &used) in used_colors.iter().enumerate().take(n) {
        if used && kappa(r[c]).is_zero() {
            return Err(Refusal::N3(N3Name::ModeTKappa));
        }
    }
    Ok(UnitReplay { eps, r, expected_final: exp })
}

/// Evaluate the random linear combination `sum_{k=0}^{109} delta[k] * eq_k(c)` of all `110`
/// algebraic equations of `U_B` v2 (`REL_EXACT_UNSHIFTED = 3`) over the `108` atom evaluations `c`.
///
/// Atom indexing:
/// * `0`: `u`, `1`: `lo`, `2`: `hi`, `3`: `live`, `4`: `S_inv`, `5`: `is_u1`, `6`: `u_m1_inv`
/// * `7..12`: `S_digs[0..5]`, `12..16`: `S_carries[0..4]` (bound in `U_T` + `G_N3`)
/// * `16..19`: `lower[0..3]`, `19..22`: `upper[0..3]`
/// * `22..27`: `lower_sq_digs[0..5]`, `27..31`: `lower_sq_carries[0..4]`
/// * `31..36`: `upper_sq_digs[0..5]`, `36..40`: `upper_sq_carries[0..4]`
/// * `40..49`: `p_lo_digs[0..9]`, `49..57`: `p_lo_carries[0..8]`
/// * `57..66`: `p_hi_digs[0..9]`, `66..74`: `p_hi_carries[0..8]`
/// * `74..83`: `slack_lo[0..9]`, `83..91`: `b_lo[0..8]`
/// * `91..100`: `slack_hi[0..9]`, `100..108`: `b_hi[0..8]`
pub fn eval_ub_v2_eqs(c: &[E; NCOLS_V2], delta: &[E; N_EQ_V2]) -> E {
    let one = E::one();
    let two = e_u(2);
    let three = e_u(3);
    let b = e_u(RADIX_B);
    let b2 = b * b;
    let dead_u = e_u(DEAD_U);
    let t83_d4 = e_u(T83_DIGS[4]);

    let u = c[0];
    let lo = c[1];
    let hi = c[2];
    let live = c[3];
    let s_inv = c[4];
    let is_u1 = c[5];
    let u_m1_inv = c[6];
    let s_digs = &c[7..12];
    let lower = &c[16..19];
    let upper = &c[19..22];
    let lsq_d = &c[22..27];
    let lsq_c = &c[27..31];
    let usq_d = &c[31..36];
    let usq_c = &c[36..40];
    let plo_d = &c[40..49];
    let plo_c = &c[49..57];
    let phi_d = &c[57..66];
    let phi_c = &c[66..74];
    let slo = &c[74..83];
    let blo = &c[83..91];
    let shi = &c[91..100];
    let bhi = &c[100..108];

    let mut acc = E::zero();
    let mut idx = 0usize;
    let mut push = |eq_val: E| {
        acc += delta[idx] * eq_val;
        idx += 1;
    };

    // 1. u_recomb (1): u - 1 - 2*(lo + B*hi) = 0
    push(u - one - two * (lo + b * hi));

    // 2. Live selector (5)
    let one_m_live = one - live;
    let s_sum = s_digs[0] + s_digs[1] + s_digs[2] + s_digs[3] + s_digs[4];
    push(live * one_m_live);
    push(s_sum * s_inv - live);
    push(one_m_live * s_sum);
    push(one_m_live * s_inv);
    push(one_m_live * (u - dead_u));

    // 3. is_u1 indicator (4)
    let one_m_u1 = one - is_u1;
    let u_m1 = u - one;
    push(is_u1 * one_m_u1);
    push(is_u1 * u_m1);
    push(u_m1 * u_m1_inv - one_m_u1);
    push(is_u1 * u_m1_inv);

    // 4. lower / upper factors (4)
    push(lower[2] * (one - lower[2]));
    push(upper[2] * (one - upper[2]));
    push((lower[0] + b * lower[1] + b2 * lower[2]) - one_m_u1 * (two * u - three));
    push((upper[0] + b * upper[1] + b2 * upper[2]) - (two * u + one));

    // 5. lower_sq = lower^2 (5, i = 0..5, c_{-1} = c_4 = 0)
    for i in 0..5usize {
        let prev = if i > 0 { lsq_c[i - 1] } else { E::zero() };
        let curr = if i < 4 { lsq_c[i] } else { E::zero() };
        let mut conv = E::zero();
        for j in 0..3usize {
            if i >= j && i - j < 3 {
                conv += lower[j] * lower[i - j];
            }
        }
        push(prev + conv - lsq_d[i] - b * curr);
    }

    // 6. upper_sq = upper^2 (5, i = 0..5, c_{-1} = c_4 = 0)
    for i in 0..5usize {
        let prev = if i > 0 { usq_c[i - 1] } else { E::zero() };
        let curr = if i < 4 { usq_c[i] } else { E::zero() };
        let mut conv = E::zero();
        for j in 0..3usize {
            if i >= j && i - j < 3 {
                conv += upper[j] * upper[i - j];
            }
        }
        push(prev + conv - usq_d[i] - b * curr);
    }

    // 7. p_lo = lower_sq * S (9, i = 0..9, c_{-1} = c_8 = 0)
    for i in 0..9usize {
        let prev = if i > 0 { plo_c[i - 1] } else { E::zero() };
        let curr = if i < 8 { plo_c[i] } else { E::zero() };
        let mut conv = E::zero();
        for j in 0..5usize {
            if i >= j && i - j < 5 {
                conv += lsq_d[j] * s_digs[i - j];
            }
        }
        push(prev + conv - plo_d[i] - b * curr);
    }

    // 8. p_hi = upper_sq * S (9, i = 0..9, c_{-1} = c_8 = 0)
    for i in 0..9usize {
        let prev = if i > 0 { phi_c[i - 1] } else { E::zero() };
        let curr = if i < 8 { phi_c[i] } else { E::zero() };
        let mut conv = E::zero();
        for j in 0..5usize {
            if i >= j && i - j < 5 {
                conv += usq_d[j] * s_digs[i - j];
            }
        }
        push(prev + conv - phi_d[i] - b * curr);
    }

    // 9. cmp_lo (34 = 9 + 9 + 8 + 8)
    for i in 0..9usize {
        let t83_i = if i == 4 { t83_d4 } else { E::zero() };
        let pb = if i > 0 { blo[i - 1] } else { E::zero() };
        let cb = if i < 8 { blo[i] } else { E::zero() };
        push(live * (t83_i - plo_d[i] - pb + b * cb - slo[i]));
    }
    for &v in slo {
        push(one_m_live * v);
    }
    for &v in blo {
        push(one_m_live * v);
    }
    for &v in blo {
        push(v * (one - v));
    }

    // 10. cmp_hi (34 = 9 + 9 + 8 + 8)
    for i in 0..9usize {
        let t83_p1_i = if i == 0 {
            one
        } else if i == 4 {
            t83_d4
        } else {
            E::zero()
        };
        let pb = if i > 0 { bhi[i - 1] } else { E::zero() };
        let cb = if i < 8 { bhi[i] } else { E::zero() };
        push(live * (phi_d[i] - t83_p1_i - pb + b * cb - shi[i]));
    }
    for &v in shi {
        push(one_m_live * v);
    }
    for &v in bhi {
        push(one_m_live * v);
    }
    for &v in bhi {
        push(v * (one - v));
    }

    debug_assert_eq!(idx, N_EQ_V2);
    acc
}

// ---------------------------------------------------------------- chain and verifier

fn map_unit_err(e: Refusal) -> Refusal {
    match e {
        Refusal::BooleanT => Refusal::N3(N3Name::ModeTKappa),
        other => other,
    }
}

/// Standalone BLAKE3 chain for Mode T v2 (seeded from `st.digest()`).
/// On layer 15, the caller passes its layer chain `C_15` directly to [`verify_n3_mode_t_v2_on`].
pub fn n3_mode_t_v2_chain(st: &N3ModeTV2Stmt) -> Blake3Chain {
    Blake3Chain::new(
        b"fasr n3 mode t v2 certificate",
        7,
        <E as ChallengeField>::FIELD_ID,
        &st.digest(),
    )
}

/// Verify a Mode T v2 certificate on its standalone chain.
pub fn verify_n3_mode_t_v2(
    st: &N3ModeTV2Stmt,
    c: &N3ModeTCert,
) -> Result<N3ModeTV2Out, Refusal> {
    let mut tr = n3_mode_t_v2_chain(st);
    verify_n3_mode_t_v2_on(st, c, &mut tr)
}

/// Verify a Mode T v2 certificate (`REL_EXACT_UNSHIFTED = 3`, byte `0xF7`) on caller chain `tr`.
///
/// Absorbs `T_STMT || st.digest()` at entry, runs `U_T` v2 (`5` lambdas, `9` Oracle-1 columns in
/// `XCLOSE_Z`), runs chromatic `U_B` v2 (zero-claim, `T_ZETA` + `110` `T_DELTA` challenges, `108`
/// `XCLOSE_B` claims), and returns a sealed [`N3ModeTV2Out`] with `111` linear claims and `SinkGV2`.
pub fn verify_n3_mode_t_v2_on<F: FsChain>(
    st: &N3ModeTV2Stmt,
    c: &N3ModeTCert,
    tr: &mut F,
) -> Result<N3ModeTV2Out, Refusal> {
    let bad = |n: N3Name| Err(Refusal::N3(n));
    if !is_v7zk(st.byte) || c.byte != st.byte || st.head_norm_listed {
        return bad(N3Name::Byte);
    }
    if st.n_layers == 0 || st.layer >= st.n_layers || c.layer != st.layer {
        return bad(N3Name::ModeTLayer);
    }
    if c.slot != st.slot {
        return bad(N3Name::Slot);
    }
    let Some(owner) = owner_of_logical_slot(st.slot as usize, st.n_layers as usize) else {
        return bad(N3Name::Slot);
    };
    let slot_matches_layer = match owner {
        RmsSiteOwner::FinalLayerX3 => st.layer + 1 == st.n_layers,
        RmsSiteOwner::LayerX2(l) => l == st.layer as usize,
        RmsSiteOwner::LayerX3(l) => l == st.layer as usize && st.layer + 1 < st.n_layers,
        RmsSiteOwner::GatherX0 => false,
    };
    if !slot_matches_layer {
        return bad(N3Name::Slot);
    }
    if c.root != st.root {
        return bad(N3Name::Root);
    }
    let (nd, ns) = (st.nd, st.ns);
    if c.ns != ns || !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) || nd == 0 || nd > ND_PROD_V2 {
        return bad(N3Name::ModeTShape);
    }
    if st.table.big.len() != NCODES || st.table.sq.iter().any(|col| col.len() != NCODES) {
        return bad(N3Name::ModeTParams);
    }

    // Bind full v2 statement digest before squeezing any challenge.
    tr.absorb(T_STMT, &st.digest());

    // ---- U_T v2: 5 lambdas, running claim 0
    let n_tie = nd + ns;
    let tau = challenges::<E, _>(tr, T_TAU, ns);
    let lam_v = challenges::<E, _>(tr, T_LAMBDA, 5);
    let lam: [E; 5] = [lam_v[0], lam_v[1], lam_v[2], lam_v[3], lam_v[4]];
    let tie_sh = tie_shape(nd, ns);
    let tie = verify_unit(&tie_sh, E::zero(), false, &c.tie, tr).map_err(map_unit_err)?;

    // ---- U_B v2: chromatic zero-check, zeta under T_ZETA, 110 deltas under T_DELTA
    let zeta = challenges::<E, _>(tr, T_ZETA, ns);
    let delta_v = challenges::<E, _>(tr, T_DELTA, N_EQ_V2);
    let delta: [E; N_EQ_V2] = delta_v.try_into().map_err(|_| Refusal::StmtShape)?;
    let bind_sh = bind_shape_v2(ns);
    let bind = verify_chromatic_unit(&bind_sh, E::zero(), &c.bind, tr)?;

    let mut claims = Vec::with_capacity(N_MODE_T_V2_CLAIMS);

    // ---- U_T v2 closing: SIGMA_T (index 0), XCLOSE_Z (index 1), and SinkGV2
    let inv_nd = pow2_inv(nd);
    let (a_g, a_z) = (c.tie.finals[0], c.tie.finals[1]);
    let rho_t = &tie.r;
    {
        let eq_tie = eq_eval(&tau, &rho_t[nd..]).ok_or(Refusal::StmtShape)?;
        let val_t = eq_tie * (a_g - inv_nd * a_z);
        claims.push(Claim {
            kind: ClaimKind::N3Sigma(K_TIE),
            form: form_h_at(UnitId::N3(U_TIE), &tie_sh.degs(), rho_t),
            value: tie.expected_final - tie.eps * val_t,
        });

        let b_e = e_u(RADIX_B);
        let s_coefs: [E; 5] = [E::one(), lam[0], lam[1], lam[2], lam[3]];
        let c_coefs: [E; 4] = [
            b_e - lam[0],
            lam[0] * b_e - lam[1],
            lam[1] * b_e - lam[2],
            lam[2] * b_e - lam[3],
        ];
        let mut fz = LinForm::new();
        for (i, &q) in eq_tab(&rho_t[nd..]).iter().enumerate() {
            let row = i as u32;
            for d in 0..5usize {
                fz.add(Cell::N3(N3Col::V2((6 + d) as u8), row), q * s_coefs[d]);
            }
            for d in 0..4usize {
                fz.add(Cell::N3(N3Col::V2((11 + d) as u8), row), q * c_coefs[d]);
            }
        }
        fz.add(Cell::Mask(MaskId::N3(M_Z_V2)), kappa(rho_t[n_tie - 1]));
        claims.push(Claim { kind: ClaimKind::N3Link(K_XZ_V2), form: fz, value: a_z });
    }

    let sink = SinkGV2 {
        layer: st.layer,
        r_g: rho_t.clone(),
        lam,
        a_g,
        kappa_g: kappa(rho_t[n_tie - 2]),
        mask: MaskId::N3(M_G_V2),
    };

    // ---- U_B v2 closing: SIGMA_B (index 2) and 108 XCLOSE_B claims (indices 3..111)
    {
        let rho_b = &bind.r;
        let eq_b = eq_eval(&zeta, rho_b).ok_or(Refusal::StmtShape)?;
        let fin_arr: [E; NCOLS_V2] = c
            .bind
            .finals
            .as_slice()
            .try_into()
            .map_err(|_| Refusal::FinalsCount)?;
        let val_b = eq_b * eval_ub_v2_eqs(&fin_arr, &delta);
        claims.push(Claim {
            kind: ClaimKind::N3Sigma(K_BIND),
            form: form_h_at(UnitId::N3(U_BIND), &bind_sh.degs_vec(), rho_b),
            value: bind.expected_final - bind.eps * val_b,
        });

        let eqr = eq_tab(rho_b);
        for j in 0..NCOLS_V2 {
            let mut f = LinForm::new();
            for (i, &q) in eqr.iter().enumerate() {
                f.add(col_cell_v2(j, i as u32), q);
            }
            f.add(
                Cell::Mask(MaskId::N3(M_COL0_V2 + j as u8)),
                kappa(rho_b[UB_V2_COLORS[j]]),
            );
            claims.push(Claim {
                kind: ClaimKind::N3Link(K_XB0_V2 + j as u8),
                form: f,
                value: c.bind.finals[j],
            });
        }
    }

    debug_assert_eq!(claims.len(), N_MODE_T_V2_CLAIMS);
    Ok(N3ModeTV2Out {
        claims,
        sink,
        ranges: required_ranges_v2(),
        digest: c.digest(),
        root: st.root,
        layer: st.layer,
        nd: nd as u32,
        ns: ns as u32,
        st: st.clone(),
        seal: (),
    })
}

/// Production READ_ONCE audit on a verified Mode T v2 claim set:
/// each of the `110` internal masks (`M_G_V2`, `M_Z_V2`, `M_COL0_V2..+108`) is read exactly once
/// (`109` in `claims`, `M_G_V2` in `sink`).
pub fn check_mask_once_v2(claims: &[Claim], sink: &SinkGV2) -> Result<(), Refusal> {
    let mut m = read_counts(claims, is_mask_cell);
    *m.entry(Cell::Mask(sink.mask)).or_insert(0) += 1;
    let mut want = Vec::with_capacity(NMASK_V2);
    want.push(Cell::Mask(MaskId::N3(M_G_V2)));
    want.push(Cell::Mask(MaskId::N3(M_Z_V2)));
    for j in 0..NCOLS_V2 {
        want.push(Cell::Mask(MaskId::N3(M_COL0_V2 + j as u8)));
    }
    if m.len() == want.len() && want.iter().all(|c| m.get(c) == Some(&1)) {
        Ok(())
    } else {
        Err(Refusal::N3(N3Name::ModeTMask))
    }
}

/// Record a verified, sealed [`N3ModeTV2Out`] for `(out.layer, site)` and initialize a fresh
/// open `197`-duty ledger (`111` claims, `1` sink, `85` range trees).
/// When `site == N3LayerSite::X3 && out.st.slot == 0` (`(L - 1, X3)`), also mirrors into the
/// legacy slot-0 note/ledger for `0xF6` / Part-7 / Step-B backward compatibility.
pub fn note_verified_v2_site(site: N3LayerSite, out: &N3ModeTV2Out) -> Result<N3ModeTNote, Refusal> {
    let note = N3ModeTNote {
        layer: out.layer,
        root: out.root,
        digest: out.digest,
        n_claims: out.claims.len(),
        n_ranges: out.ranges.len(),
        sink_layer: out.sink.layer,
        oend_expect: OEndExpect::from_n3(&out.to_n3_out()),
    };
    let mirror_slot0 = site == N3LayerSite::X3 && out.st.slot == 0;
    mode_t::note_verified_site_sealed(site as u8, mirror_slot0, note)
}

/// Record a verified, sealed [`N3ModeTV2Out`] for Site 0 (`X3`, backward-compatible Step B wrapper).
pub fn note_verified_v2(out: &N3ModeTV2Out) -> Result<N3ModeTNote, Refusal> {
    note_verified_v2_site(N3LayerSite::X3, out)
}

/// Site-aware live layer verifier entry point for Mode T v2 at `0xF7` (`X3` or `X2` on any layer `0..L`):
/// 1. Enforces `check_n3_final_presence` (`X3`) or `check_n3_x2_presence` (`X2`).
/// 2. Requires exact `0xF7` (`is_v7zk`), checks `st.slot == logical_slot_of_layer_site(...)`,
///    verifies via [`verify_n3_mode_t_v2_on`], and runs [`check_mask_once_v2`].
/// 3. Records the verified site note + `(111, 85)` duty ledger, records `rho_n3` in `n3_iface`
///    under `(st.layer, site)`, and notes sealed `p7_note_n3` ONLY for slot 0 `(L - 1, X3)`.
pub fn verify_layer_n3_v2_site<F: FsChain>(
    st: &N3ModeTV2Stmt,
    site: N3LayerSite,
    cert: Option<&N3FinalProof>,
    tr: &mut F,
) -> Result<Option<N3ModeTV2Out>, Refusal> {
    match site {
        N3LayerSite::X3 => {
            check_n3_final_presence(st.byte, st.layer as usize, st.n_layers as usize, cert.is_some())?;
            if !n3_final_required_at(st.byte, st.layer as usize, st.n_layers as usize) {
                return Ok(None);
            }
        }
        N3LayerSite::X2 => {
            check_n3_x2_presence(st.byte, st.layer as usize, st.n_layers as usize, cert.is_some())?;
            if !n3_x2_required_at(st.byte, st.layer as usize, st.n_layers as usize) {
                return Ok(None);
            }
        }
    }
    if !is_v7zk(st.byte) {
        return Err(Refusal::N3(N3Name::Byte));
    }
    let want_slot = logical_slot_of_layer_site(st.layer, st.n_layers, site)
        .ok_or(Refusal::N3(N3Name::ModeTLayer))?;
    if st.slot != want_slot {
        return Err(Refusal::N3(N3Name::Slot));
    }
    let cert = cert.ok_or(Refusal::N3(N3Name::ModeTPresence))?;
    let out = verify_n3_mode_t_v2_on(st, cert, tr)?;
    check_mask_once_v2(&out.claims, &out.sink)?;
    note_verified_v2_site(site, &out)?;
    crate::fasr_next::n3_iface::note_verified_rho_site_with_nd(
        st.layer as u32,
        site,
        out.sink.r_g.clone(),
        out.nd as usize,
    );
    if site == N3LayerSite::X3 && st.slot == 0 {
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
        crate::resident::reduce::masked_port::p7_note_n3(
            st.byte,
            &out.to_n3_out_with_root(p7_root),
        );
    }
    Ok(Some(out))
}

/// Live Layer-15 verifier entry point for Mode T v2 at `0xF7` (`X3`, delegates to [`verify_layer_n3_v2_site`]).
pub fn verify_layer15_n3_v2<F: FsChain>(
    st: &N3ModeTV2Stmt,
    cert: Option<&N3FinalProof>,
    tr: &mut F,
) -> Result<Option<N3ModeTV2Out>, Refusal> {
    verify_layer_n3_v2_site(st, N3LayerSite::X3, cert, tr)
}

// ---------------------------------------------------------------- Direct Oracle-6 x0(gather) Mode T v2 (Step C)

/// Direct Oracle-6 `x0(gather)` witness column count (`102`, dropping v2 cols `10..=14`: `S_digs[4]` and `S_carries[0..4]`).
pub const N_X0_COLS: usize = crate::fasr_next::c2p::oend::X0_N3_NCOLS;
/// Total atoms in `U_B_x0`: atom `0` is `u` (`rowscale_vec_0`), atoms `1..=102` are `x0_col_0..101`.
pub const NCOLS_X0: usize = N_X0_COLS + 1;
/// Total sum-check linear claims emitted by `x0(gather)` Mode T v2 (`SIGMA_T_X0`, `XCLOSE_X0`, `XCLOSE_Z_X0`, `SIGMA_B_X0`, `103 XCLOSE_B_X0`).
pub const N_MODE_T_X0_CLAIMS: usize = NCOLS_X0 + 4;
/// Logical row-scale slot owned by `x0(gather)` (`rowscale_vec_0`, `RmsSiteOwner::GatherX0`).
pub const X0_LOGICAL_SLOT: u32 = 1;

/// Inst 0 (`17`-bit table) exact-17b column count.
pub const X0_RANGE17_EXACT_COUNT: usize = 50;
/// Inst 0 (`17`-bit table) sub-17b column count (each checked both raw and shifted by `2^17 - 2^w`).
pub const X0_RANGE17_SUB_COUNT: usize = 6;
/// Active slots in Inst 0 (`50 + 2*6 = 62 <= 64`, `k_slot = 6`).
pub const X0_RANGE17_SLOTS: usize = X0_RANGE17_EXACT_COUNT + 2 * X0_RANGE17_SUB_COUNT;
pub const X0_RANGE17_LOG_SLOTS: usize = 6;
pub const X0_RANGE17_NT: usize = 17;

/// Inst 1 (`20`-bit table) exact-20b carry column count (`24 <= 32`, `k_slot = 5`).
pub const X0_RANGE20_COUNT: usize = 24;
pub const X0_RANGE20_LOG_SLOTS: usize = 5;
pub const X0_RANGE20_NT: usize = 20;

/// Domain-separation tags for direct Oracle-6 `x0(gather)` Mode T v2.
pub const T_X0_STMT: Tag = Tag::new(b"n3x0/stmt");
pub const T_X0_TAU: Tag = Tag::new(b"n3x0/tau");
pub const T_X0_ZETA: Tag = Tag::new(b"n3x0/zeta");
pub const T_X0_DELTA: Tag = Tag::new(b"n3x0/delta");
pub const T_X0_ALPHA17: Tag = Tag::new(b"n3x0/alpha17");
pub const T_X0_ALPHA20: Tag = Tag::new(b"n3x0/alpha20");

/// Mapping from `x0_col_c` (`c in 0..102`) to Mode T v2 Oracle-1 column index (`0..107`),
/// omitting v2 cols `10..=14` (`S_digs[4]` and `S_carries[0..4]`).
pub const X0_COL_TO_V2_COL: [usize; N_X0_COLS] = {
    let mut out = [0usize; N_X0_COLS];
    let mut c = 0usize;
    while c < N_X0_COLS {
        out[c] = if c < 10 { c } else { c + 5 };
        c += 1;
    }
    out
};

/// Exact 9-color chromatic schedule (`0..=8`) for the `103` masked atoms of `U_B_x0`
/// (derived directly from [`UB_V2_COLORS`] omitting v2 atoms `11..=15`).
pub const UB_X0_COLORS: [usize; NCOLS_X0] = {
    let mut out = [0usize; NCOLS_X0];
    out[0] = UB_V2_COLORS[0];
    let mut c = 0usize;
    while c < N_X0_COLS {
        out[1 + c] = UB_V2_COLORS[1 + X0_COL_TO_V2_COL[c]];
        c += 1;
    }
    out
};

/// The `50` exact-17-bit `x0_col_*` indices packed into Inst 0 (`n_t = 17`) slots `0..50`.
pub const X0_RANGE17_EXACT_COLS: [usize; X0_RANGE17_EXACT_COUNT] = [
    // lo (0)
    0,
    // S_digs[0..3] (6..=8)
    6, 7, 8,
    // lower[0..2] (10..=11), upper[0..2] (13..=14)
    10, 11, 13, 14,
    // lower_sq_digs[0..4] (16..=19)
    16, 17, 18, 19,
    // upper_sq_digs[0..4] (25..=28)
    25, 26, 27, 28,
    // p_lo_digs[0..8] (34..=41)
    34, 35, 36, 37, 38, 39, 40, 41,
    // p_hi_digs[0..8] (51..=58)
    51, 52, 53, 54, 55, 56, 57, 58,
    // slack_lo[0..9] (68..=76)
    68, 69, 70, 71, 72, 73, 74, 75, 76,
    // slack_hi[0..9] (85..=93)
    85, 86, 87, 88, 89, 90, 91, 92, 93,
];

/// The `6` sub-17-bit `(x0_col_idx, width)` specs checked both raw (slots `50..56`) and shifted
/// by `2^17 - 2^width` (slots `56..62`) inside Inst 0 (`n_t = 17`):
/// `hi` (16b), `S_digs[3]` (4b), `lower_sq_digs[4]` (2b), `upper_sq_digs[4]` (2b),
/// `p_lo_digs[8]` (15b), `p_hi_digs[8]` (15b).
pub const X0_RANGE17_SUB_SPECS: [(usize, u32); X0_RANGE17_SUB_COUNT] = [
    (1, 16),
    (9, 4),
    (20, 2),
    (29, 2),
    (42, 15),
    (59, 15),
];

/// The `24` exact-20-bit carry `x0_col_*` indices packed into Inst 1 (`n_t = 20`) slots `0..24`.
pub const X0_RANGE20_COLS: [usize; X0_RANGE20_COUNT] = [
    // lower_sq_carries[0..4]
    21, 22, 23, 24,
    // upper_sq_carries[0..4]
    30, 31, 32, 33,
    // p_lo_carries[0..8]
    43, 44, 45, 46, 47, 48, 49, 50,
    // p_hi_carries[0..8]
    60, 61, 62, 63, 64, 65, 66, 67,
];

const fn x0_layout_invariants() -> bool {
    if N_X0_COLS != 102
        || NCOLS_X0 != 103
        || N_MODE_T_X0_CLAIMS != 107
        || X0_RANGE17_SLOTS != 62
        || X0_RANGE17_SLOTS > (1usize << X0_RANGE17_LOG_SLOTS)
        || X0_RANGE20_COUNT != 24
        || X0_RANGE20_COUNT > (1usize << X0_RANGE20_LOG_SLOTS)
    {
        return false;
    }
    // Check UB_X0_COLORS exact class sizes [2, 3, 2, 4, 10, 2, 2, 2, 76].
    let mut cc = [0usize; UB_V2_COLOR_COUNT];
    let mut a = 0usize;
    while a < NCOLS_X0 {
        let col = UB_X0_COLORS[a];
        if col >= UB_V2_COLOR_COUNT {
            return false;
        }
        cc[col] += 1;
        a += 1;
    }
    let want_cc = [2usize, 3, 2, 4, 10, 2, 2, 2, 76];
    let mut k = 0usize;
    while k < UB_V2_COLOR_COUNT {
        if cc[k] != want_cc[k] {
            return false;
        }
        k += 1;
    }
    // Check all 80 ranged x0 columns are distinct, < 102, and match Mode T v2's exact widths
    // (except x0_col 9 = S_digs[3] tightened from 17b to 4b via |x0| < 2^22 => S < 2^55).
    let mut seen = [false; N_X0_COLS];
    let mut i = 0usize;
    while i < X0_RANGE17_EXACT_COUNT {
        let c = X0_RANGE17_EXACT_COLS[i];
        if c >= N_X0_COLS || seen[c] {
            return false;
        }
        seen[c] = true;
        let v2_col = X0_COL_TO_V2_COL[c];
        let mut found = false;
        let mut t = 0usize;
        while t < NLEAF_V2 {
            if N3_V2_RANGE_COL_IDX[t] == v2_col {
                if N3_V2_RANGE_WIDTHS[t] != 17 {
                    return false;
                }
                found = true;
                break;
            }
            t += 1;
        }
        if !found {
            return false;
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < X0_RANGE17_SUB_COUNT {
        let (c, w) = X0_RANGE17_SUB_SPECS[j];
        if c >= N_X0_COLS || seen[c] || w == 0 || w >= 17 {
            return false;
        }
        seen[c] = true;
        let v2_col = X0_COL_TO_V2_COL[c];
        let mut found = false;
        let mut t = 0usize;
        while t < NLEAF_V2 {
            if N3_V2_RANGE_COL_IDX[t] == v2_col {
                let want_w = if c == 9 { 17 } else { w };
                if N3_V2_RANGE_WIDTHS[t] != want_w {
                    return false;
                }
                found = true;
                break;
            }
            t += 1;
        }
        if !found {
            return false;
        }
        j += 1;
    }
    let mut m = 0usize;
    while m < X0_RANGE20_COUNT {
        let c = X0_RANGE20_COLS[m];
        if c >= N_X0_COLS || seen[c] {
            return false;
        }
        seen[c] = true;
        let v2_col = X0_COL_TO_V2_COL[c];
        let mut found = false;
        let mut t = 0usize;
        while t < NLEAF_V2 {
            if N3_V2_RANGE_COL_IDX[t] == v2_col {
                if N3_V2_RANGE_WIDTHS[t] != 20 {
                    return false;
                }
                found = true;
                break;
            }
            t += 1;
        }
        if !found {
            return false;
        }
        m += 1;
    }
    // Production OE-X0SC block counts at (nd=11, ns=12): 10 big (deg >= 4), 25 small (deg <= 3), 104 scalars.
    // U_T_x0: 11 deg-2 + 10 deg-3 + 1 deg-5 + 1 deg-3 = 1 big + 22 small.
    // U_B_x0: 9 big (0..9) + 3 small (9..12).
    if crate::skel::mask_slot::OEX0_SC_BIG_COUNT != 10
        || crate::skel::mask_slot::OEX0_SC_SMALL_COUNT != 25
        || crate::skel::mask_slot::OEX0_SC_SCAL_COUNT != (N_X0_COLS as u64 + 2)
    {
        return false;
    }
    true
}

const _: () = assert!(
    x0_layout_invariants(),
    "x0(gather) Mode T v2 columns, colors, range splits, and OE-X0SC counts must satisfy invariants"
);

/// Deterministic verifier digest of the `x0(gather)` Mode T v2 metadata and range partition.
pub fn x0_table_meta_digest() -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("fasr n3 x0 mode t v2 meta 2026-12-12");
    h.update(&EMB_BF16_E_HI.to_le_bytes());
    h.update(&EMB_BF16_MAX_ABS.to_le_bytes());
    h.update(&u64::from(RADIX_B_BITS).to_le_bytes());
    h.update(&(N_X0_COLS as u64).to_le_bytes());
    for &c in &X0_RANGE17_EXACT_COLS {
        h.update(&(c as u64).to_le_bytes());
    }
    for &(c, w) in &X0_RANGE17_SUB_SPECS {
        h.update(&(c as u64).to_le_bytes());
        h.update(&u64::from(w).to_le_bytes());
    }
    for &c in &X0_RANGE20_COLS {
        h.update(&(c as u64).to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Variable-degree masked sum-check shape supporting explicit per-round univariate degrees
/// (used by both `U_T_x0` (`[2^nd, 3^(ns-2), 5, 3]`) and `U_B_x0` (`UB_V2_DEGS`)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VarDegShape {
    pub n: usize,
    pub degs: Vec<usize>,
    pub t: Vec<Option<usize>>,
}

impl VarDegShape {
    pub fn deg(&self, j: usize) -> usize {
        self.degs[j]
    }

    pub fn masked(&self) -> usize {
        self.t.iter().flatten().count()
    }
}

/// Exact `U_T_x0` shape for `x0(gather)`:
/// - `0..nd` (`c` coordinates): degree `2` (`eq` const, `x0^2` deg 2, `Z` const)
/// - `nd..n-2` (`row` coordinates before raise): degree `3` (`eq` deg 1, `x0^2` deg 2, `Z` deg 1)
/// - `n - 2` (`x0` raised): degree `5` (`eq` deg 1, `(x0 + kappa * m)^2` deg 4)
/// - `n - 1` (`Z` raised): degree `3` (`eq` deg 1, `x0^2 - 2^-nd (Z + kappa * m)` deg 2)
pub fn tie_shape_x0(nd: usize, ns: usize) -> VarDegShape {
    let n = nd + ns;
    let mut degs = Vec::with_capacity(n);
    for j in 0..n {
        let d = if j < nd {
            2
        } else if j + 2 == n {
            5
        } else {
            3
        };
        degs.push(d);
    }
    VarDegShape { n, degs, t: vec![None, Some(n - 2), Some(n - 1)] }
}

/// Exact `U_B_x0` chromatic shape (`103` masked atoms across colors `0..=8`, `UB_V2_DEGS`).
pub fn bind_shape_x0(ns: usize) -> VarDegShape {
    let degs: Vec<usize> = (0..ns)
        .map(|j| if j < UB_V2_DEGS.len() { UB_V2_DEGS[j] } else { 3 })
        .collect();
    let mut t = Vec::with_capacity(NCOLS_X0 + 1);
    t.push(None);
    for &c in &UB_X0_COLORS {
        t.push(Some(c));
    }
    VarDegShape { n: ns, degs, t }
}

/// Verifier replay of a variable-degree masked sum-check unit (`U_T_x0` or `U_B_x0`).
/// Reuses the exact `MSC_MU_T`-before-`MSC_EPS`, `SC_ROUND`, `SC_CH`, `SC_FINALS` FS schedule of
/// [`verify_chromatic_unit`].
pub fn verify_var_deg_unit<F: FsChain>(
    shape: &VarDegShape,
    claim_run: E,
    p: &UnitProof,
    tr: &mut F,
) -> Result<UnitReplay, Refusal> {
    let n = shape.n;
    let mu = p.mu_t.ok_or(Refusal::NoMuT)?;
    if n == 0 || n > 40 || shape.degs.len() != n {
        return Err(Refusal::N3(N3Name::ModeTShape));
    }
    let mut used = vec![false; n];
    for &opt_c in &shape.t {
        if let Some(c) = opt_c {
            if c >= n {
                return Err(Refusal::N3(N3Name::ModeTShape));
            }
            used[c] = true;
        }
    }
    if p.msgs.len() != n {
        return Err(Refusal::RoundCount);
    }
    for (j, m) in p.msgs.iter().enumerate() {
        let dj = shape.deg(j);
        if dj == 0 || dj > MAX_RLD_DEG_V2 {
            return Err(Refusal::N3(N3Name::ModeTShape));
        }
        if m.len() != dj {
            return Err(Refusal::RoundLen);
        }
    }
    if p.finals.len() != shape.masked() {
        return Err(Refusal::FinalsCount);
    }
    absorb_ext(tr, MSC_MU_T, &[mu]);
    let eps = E::challenge(tr, MSC_EPS);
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
    for (c, &u_flag) in used.iter().enumerate() {
        if u_flag && kappa(r[c]).is_zero() {
            return Err(Refusal::N3(N3Name::ModeTKappa));
        }
    }
    Ok(UnitReplay { eps, r, expected_final: exp })
}

/// Wire certificate for direct Oracle-6 `x0(gather)` Mode T v2 (`0xF7` only, `0` bytes at `0xF6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct N3X0Cert {
    pub byte: u8,
    pub slot: u32,
    pub ns: usize,
    pub nd: usize,
    pub root: [u8; 32],
    pub tie: UnitProof,
    pub bind: UnitProof,
    pub rtie_17: RtieMaskedProof<E>,
    pub rtie_20: RtieMaskedProof<E>,
}

fn hash_unit_proof(h: &mut blake3::Hasher, u: &UnitProof) {
    match u.mu_t {
        Some(m) => {
            h.update(&[1u8]);
            h.update(&crate::fasr_next::fs::ext_bytes(&[m]));
        }
        None => {
            h.update(&[0u8]);
        }
    }
    h.update(&(u.msgs.len() as u64).to_le_bytes());
    for m in &u.msgs {
        h.update(&(m.len() as u64).to_le_bytes());
        h.update(&crate::fasr_next::fs::ext_bytes(m));
    }
    h.update(&(u.finals.len() as u64).to_le_bytes());
    h.update(&crate::fasr_next::fs::ext_bytes(&u.finals));
}

fn hash_rtie_side(h: &mut blake3::Hasher, s: &crate::fasr_next::ft_stack::RtieSideProof<E>) {
    h.update(&crate::fasr_next::fs::ext_bytes(&s.unit_root));
    for rag in [&s.rag_a, &s.rag_b] {
        h.update(&crate::fasr_next::fs::ext_bytes(&[rag.mu_t]));
        h.update(&crate::fasr_next::fs::ext_bytes(&rag.round));
        h.update(&crate::fasr_next::fs::ext_bytes(&rag.children));
    }
    h.update(&(s.deep.len() as u64).to_le_bytes());
    for d in &s.deep {
        h.update(&crate::fasr_next::fs::ext_bytes(&[d.mu_t]));
        h.update(&(d.rounds_mid.len() as u64).to_le_bytes());
        for rm in &d.rounds_mid {
            h.update(&crate::fasr_next::fs::ext_bytes(rm));
        }
        h.update(&crate::fasr_next::fs::ext_bytes(&d.round_last));
        h.update(&crate::fasr_next::fs::ext_bytes(&d.children));
    }
}

impl N3X0Cert {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 x0 mode t v2 cert 2026-12-12");
        h.update(&[self.byte]);
        h.update(&self.slot.to_le_bytes());
        h.update(&(self.ns as u64).to_le_bytes());
        h.update(&(self.nd as u64).to_le_bytes());
        h.update(&self.root);
        hash_unit_proof(&mut h, &self.tie);
        hash_unit_proof(&mut h, &self.bind);
        for rp in [&self.rtie_17, &self.rtie_20] {
            h.update(&[u8::from(rp.m_at_present)]);
            hash_rtie_side(&mut h, &rp.wit);
            hash_rtie_side(&mut h, &rp.tab);
        }
        *h.finalize().as_bytes()
    }
}

/// Public statement of the direct Oracle-6 `x0(gather)` Mode T v2 certificate (`0xF7`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct N3X0Stmt {
    pub byte: u8,
    pub slot: u32,
    pub ns: usize,
    pub nd: usize,
    pub root: [u8; 32],
}

impl N3X0Stmt {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 x0 mode t v2 stmt 2026-12-12");
        h.update(&[self.byte]);
        h.update(&self.slot.to_le_bytes());
        h.update(&(self.ns as u64).to_le_bytes());
        h.update(&(self.nd as u64).to_le_bytes());
        h.update(&u64::from(REL_EXACT_UNSHIFTED).to_le_bytes());
        h.update(&u64::from(<E as ChallengeField>::FIELD_ID).to_le_bytes());
        h.update(&self.root);
        h.update(&x0_table_meta_digest());
        *h.finalize().as_bytes()
    }
}

/// Compact sealed output of a verified direct Oracle-6 `x0(gather)` Mode T v2 certificate (`0xF7`).
///
/// Stores the verified sum-check challenges/finals and both `RtieVerified<E>` records directly
/// rather than materializing an `8,388,608`-entry `BTreeMap` for `XCLOSE_X0`.
#[derive(Clone, Debug)]
pub struct N3X0Out {
    pub byte: u8,
    pub slot: u32,
    pub ns: usize,
    pub nd: usize,
    pub root: [u8; 32],
    pub digest: [u8; 32],
    pub rho_t: Vec<E>,
    pub tie_degs: Vec<usize>,
    pub sigma_t_val: E,
    pub a_x0: E,
    pub kappa_x0: E,
    pub a_z: E,
    pub kappa_z: E,
    pub rho_b: Vec<E>,
    pub bind_degs: Vec<usize>,
    pub sigma_b_val: E,
    pub ub_finals: Vec<E>,
    pub rtie_17: RtieVerified<E>,
    pub rtie_20: RtieVerified<E>,
    seal: (),
}

/// Standalone BLAKE3 chain for direct Oracle-6 `x0(gather)` Mode T v2.
pub fn n3_x0_chain(st: &N3X0Stmt) -> Blake3Chain {
    Blake3Chain::new(
        b"fasr n3 x0 mode t v2 certificate",
        7,
        <E as ChallengeField>::FIELD_ID,
        &st.digest(),
    )
}

/// Verify a direct Oracle-6 `x0(gather)` Mode T v2 certificate on its standalone chain.
pub fn verify_n3_x0(st: &N3X0Stmt, c: &N3X0Cert) -> Result<N3X0Out, Refusal> {
    let mut tr = n3_x0_chain(st);
    verify_n3_x0_on(st, c, &mut tr)
}

/// Verify a direct Oracle-6 `x0(gather)` Mode T v2 certificate (`0xF7`) on caller chain `tr`.
///
/// 1. Enforces `is_v7zk(st.byte)`, `check_v7_emb_bf16_e_hi(st.byte)`, `slot == 1`, matching `root`/`ns`/`nd`.
/// 2. Absorbs `T_X0_STMT || st.digest()`.
/// 3. Replays `U_T_x0` (`tie_shape_x0(nd, ns)`): `sum eq(tau, i) * (x0(i, c)^2 - 2^-nd * Z(i)) = 0`.
/// 4. Replays `U_B_x0` (`bind_shape_x0(ns)`): zero-pads v2 atoms `11..=15` and calls [`eval_ub_v2_eqs`] verbatim.
/// 5. Verifies both raw-limb RTIE instances (`n_t = 17` and `n_t = 20`) via [`verify_rtie_masked_v7`] verbatim.
pub fn verify_n3_x0_on<F: FsChain>(
    st: &N3X0Stmt,
    c: &N3X0Cert,
    tr: &mut F,
) -> Result<N3X0Out, Refusal> {
    let bad = |n: N3Name| Err(Refusal::N3(n));
    if !is_v7zk(st.byte) || c.byte != st.byte {
        return bad(N3Name::Byte);
    }
    if check_v7_emb_bf16_e_hi(st.byte).is_err() {
        return bad(N3Name::ModeTParams);
    }
    if st.slot != X0_LOGICAL_SLOT || c.slot != st.slot {
        return bad(N3Name::Slot);
    }
    if c.root != st.root {
        return bad(N3Name::Root);
    }
    let (nd, ns) = (st.nd, st.ns);
    if c.ns != ns || c.nd != nd || !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) || nd == 0 || nd > ND_PROD_V2 {
        return bad(N3Name::ModeTShape);
    }

    tr.absorb(T_X0_STMT, &st.digest());

    // ---- U_T_x0: direct x0^2 tie (no CodeTable, no SinkG)
    let n_tie = nd + ns;
    let tau = challenges::<E, _>(tr, T_X0_TAU, ns);
    let tie_sh = tie_shape_x0(nd, ns);
    let tie = verify_var_deg_unit(&tie_sh, E::zero(), &c.tie, tr)?;
    let (a_x0, a_z) = (c.tie.finals[0], c.tie.finals[1]);
    let eq_tie = eq_eval(&tau, &tie.r[nd..]).ok_or(Refusal::StmtShape)?;
    let inv_nd = pow2_inv(nd);
    let val_t = eq_tie * (a_x0 * a_x0 - inv_nd * a_z);
    let sigma_t_val = tie.expected_final - tie.eps * val_t;
    let kappa_x0 = kappa(tie.r[n_tie - 2]);
    let kappa_z = kappa(tie.r[n_tie - 1]);

    // ---- U_B_x0: 103 atoms -> zero-pad v2 atoms 11..=15 -> call eval_ub_v2_eqs verbatim
    let zeta = challenges::<E, _>(tr, T_X0_ZETA, ns);
    let delta_v = challenges::<E, _>(tr, T_X0_DELTA, N_EQ_V2);
    let delta: [E; N_EQ_V2] = delta_v.try_into().map_err(|_| Refusal::StmtShape)?;
    let bind_sh = bind_shape_x0(ns);
    let bind = verify_var_deg_unit(&bind_sh, E::zero(), &c.bind, tr)?;
    let mut padded = [E::zero(); NCOLS_V2];
    padded[0] = c.bind.finals[0];
    for j in 0..N_X0_COLS {
        padded[1 + X0_COL_TO_V2_COL[j]] = c.bind.finals[1 + j];
    }
    let eq_b = eq_eval(&zeta, &bind.r).ok_or(Refusal::StmtShape)?;
    let val_b = eq_b * eval_ub_v2_eqs(&padded, &delta);
    let sigma_b_val = bind.expected_final - bind.eps * val_b;

    // ---- Inst 0 (n_t = 17, n_w = ns + 6) and Inst 1 (n_t = 20, n_w = ns + 5) via verify_rtie_masked_v7 verbatim
    let alpha_17 = E::challenge(tr, T_X0_ALPHA17);
    let rtie_17 = verify_rtie_masked_v7(
        st.byte,
        ns + X0_RANGE17_LOG_SLOTS,
        X0_RANGE17_NT,
        alpha_17,
        &c.rtie_17,
        tr,
    )
    .map_err(|_| Refusal::N3(N3Name::ModeTRange))?;
    let alpha_20 = E::challenge(tr, T_X0_ALPHA20);
    let rtie_20 = verify_rtie_masked_v7(
        st.byte,
        ns + X0_RANGE20_LOG_SLOTS,
        X0_RANGE20_NT,
        alpha_20,
        &c.rtie_20,
        tr,
    )
    .map_err(|_| Refusal::N3(N3Name::ModeTRange))?;

    Ok(N3X0Out {
        byte: st.byte,
        slot: st.slot,
        ns,
        nd,
        root: st.root,
        digest: c.digest(),
        rho_t: tie.r,
        tie_degs: tie_sh.degs,
        sigma_t_val,
        a_x0,
        kappa_x0,
        a_z,
        kappa_z,
        rho_b: bind.r,
        bind_degs: bind_sh.degs,
        sigma_b_val,
        ub_finals: c.bind.finals.clone(),
        rtie_17,
        rtie_20,
        seal: (),
    })
}

/// Record a verified, sealed [`N3X0Out`] in the `0xF7` duty ledger (`107` SC claims + `2` RTIE instances).
pub fn note_verified_x0(out: &N3X0Out) -> Result<(), Refusal> {
    mode_t::note_x0_verified_sealed(out.digest, out.root, N_MODE_T_X0_CLAIMS)
}

/// Live model-level verifier entry for `ModelSoundProof::n3_x0` (`0xF7` only, inert off `0xF7`).
pub fn verify_model_n3_x0<F: FsChain>(
    st: &N3X0Stmt,
    cert: Option<&N3X0Cert>,
    tr: &mut F,
) -> Result<Option<N3X0Out>, Refusal> {
    if !is_v7zk(st.byte) {
        return if cert.is_some() {
            Err(Refusal::N3(N3Name::ModeTPresence))
        } else {
            Ok(None)
        };
    }
    let cert = cert.ok_or(Refusal::N3(N3Name::ModeTPresence))?;
    let out = verify_n3_x0_on(st, cert, tr)?;
    note_verified_x0(&out)?;
    Ok(Some(out))
}

// ---------------------------------------------------------------- prover and test model (test-support only)

#[cfg(any(test, feature = "test-support"))]
pub use prover::*;

#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::*;
    use crate::fasr_next::field::canon;
    use crate::fasr_next::head_masked::fixtures::Prng;
    use crate::fasr_next::head_masked::{Oracle, Order};
    use crate::fasr_next::n3_slot0::mode_t::{
        FAtom, FastUnit, fast_prove, g_mle_pushforward, isqrt, refusal_for_claim,
    };
    use std::collections::BTreeMap;
    use zkml_verifier::fasr_next::STMT_DEV_V7ZK;

    const P_U128: u128 = P_GL as u128;
    const TARGET_83: u128 = 1u128 << 83;
    const MASK_B: u128 = (RADIX_B as u128) - 1;

    fn mulp(a: u64, b: u64) -> u64 {
        ((u128::from(a) * u128::from(b)) % P_U128) as u64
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

    fn inv_mod_p(a: u64) -> u64 {
        debug_assert!(a > 0 && a < P_GL);
        powp(a, P_GL - 2)
    }

    fn digits_u64<const N: usize>(mut x: u64) -> [u64; N] {
        let mut out = [0u64; N];
        for slot in &mut out {
            *slot = x & (RADIX_B - 1);
            x >>= RADIX_B_BITS;
        }
        debug_assert_eq!(x, 0, "value out of {N}-digit radix-B range");
        out
    }

    fn mul_with_carries_3x3(a: &[u64; 3], b: &[u64; 3]) -> Result<([u64; 5], [u64; 4]), String> {
        let mut c = [0u64; 5];
        let mut carries = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..5usize {
            let mut acc = carry;
            for j in 0..3usize {
                if i >= j && i - j < 3 {
                    acc += u128::from(a[j]) * u128::from(b[i - j]);
                }
            }
            c[i] = (acc & MASK_B) as u64;
            carry = acc >> RADIX_B_BITS;
            if i < 4 {
                carries[i] = carry as u64;
            }
        }
        if carry != 0 {
            return Err(format!("mul_with_carries_3x3: nonzero final carry {carry}"));
        }
        Ok((c, carries))
    }

    fn mul_with_carries_5x5(a: &[u64; 5], b: &[u64; 5]) -> Result<([u64; 9], [u64; 8]), String> {
        let mut c = [0u64; 9];
        let mut carries = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..9usize {
            let mut acc = carry;
            for j in 0..5usize {
                if i >= j && i - j < 5 {
                    acc += u128::from(a[j]) * u128::from(b[i - j]);
                }
            }
            c[i] = (acc & MASK_B) as u64;
            carry = acc >> RADIX_B_BITS;
            if i < 8 {
                carries[i] = carry as u64;
            }
        }
        if carry != 0 {
            return Err(format!("mul_with_carries_5x5: nonzero final carry {carry}"));
        }
        Ok((c, carries))
    }

    fn sub_with_borrows_9(lhs: &[u64; 9], rhs: &[u64; 9]) -> Result<([u64; 9], [u64; 8]), String> {
        let mut diff = [0u64; 9];
        let mut borrows = [0u64; 8];
        let mut borrow = 0i64;
        for i in 0..9usize {
            let mut v = (lhs[i] as i64) - (rhs[i] as i64) - borrow;
            if v < 0 {
                v += RADIX_B as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            diff[i] = v as u64;
            if i < 8 {
                borrows[i] = borrow as u64;
            }
        }
        if borrow != 0 {
            return Err("sub_with_borrows_9: underflow in nonnegative limb subtraction".to_string());
        }
        Ok((diff, borrows))
    }

    fn raw_sub_with_borrows_9(lhs: &[u64; 9], rhs: &[u64; 9]) -> ([u64; 9], [u64; 8], u64) {
        let mut diff = [0u64; 9];
        let mut borrows = [0u64; 8];
        let mut borrow = 0i64;
        for i in 0..9usize {
            let mut v = (lhs[i] as i64) - (rhs[i] as i64) - borrow;
            if v < 0 {
                v += RADIX_B as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            diff[i] = v as u64;
            if i < 8 {
                borrows[i] = borrow as u64;
            }
        }
        (diff, borrows, borrow as u64)
    }

    /// Derive all `108` Mode T v2 atom values for one row directly from the 5 summed base-`2^17`
    /// squared digit columns `sq_col_sums[0..5]`, matching `prover_ref.py:100-177`.
    pub fn prove_row_v2_from_sq_sums(sq_col_sums: &[u128; 5]) -> Result<[u64; NCOLS_V2], String> {
        let mut s_digs = [0u64; 5];
        let mut s_carries = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..5usize {
            let acc = carry + sq_col_sums[i];
            s_digs[i] = (acc & MASK_B) as u64;
            carry = acc >> RADIX_B_BITS;
            if i < 4 {
                if carry >= (1u128 << 12) {
                    return Err(format!("prove_row_v2: S_carries[{i}]={carry} >= 2^12"));
                }
                s_carries[i] = carry as u64;
            }
        }
        if carry != 0 {
            return Err(format!("prove_row_v2: nonzero S final carry {carry}"));
        }
        if s_digs[4] >= (1u64 << 13) {
            return Err(format!("prove_row_v2: S_digs[4]={} >= 2^13", s_digs[4]));
        }

        // Exact integer S < 2^81 fits cleanly in u128.
        let mut s_total = 0u128;
        for d in (0..5usize).rev() {
            s_total = (s_total << RADIX_B_BITS) + u128::from(s_digs[d]);
        }

        let live = u64::from(s_total > 0);
        let s_dig_sum: u64 = s_digs.iter().sum();
        let s_inv = if live == 1 { inv_mod_p(s_dig_sum) } else { 0 };

        let u = if live == 0 {
            DEAD_U
        } else {
            let q_u = ((isqrt(TARGET_83 / s_total) + 1) >> 1) | 1;
            if q_u == 0 || q_u >= (1u128 << 34) {
                return Err(format!("prove_row_v2: u={q_u} out of 34-bit odd range [1, 2^34)"));
            }
            q_u as u64
        };

        let w = (u - 1) >> 1;
        let lo = w & (RADIX_B - 1);
        let hi = w >> RADIX_B_BITS;
        if hi >= (1u64 << 16) {
            return Err(format!("prove_row_v2: hi={hi} >= 2^16"));
        }

        let is_u1 = u64::from(u == 1);
        let u_m1_inv = if is_u1 == 1 { 0 } else { inv_mod_p(u - 1) };
        let lower_val = if is_u1 == 1 { 0 } else { 2 * u - 3 };
        let upper_val = 2 * u + 1;
        let lower_d = digits_u64::<3>(lower_val);
        let upper_d = digits_u64::<3>(upper_val);

        let (lsq_d, lsq_c) = mul_with_carries_3x3(&lower_d, &lower_d)?;
        let (usq_d, usq_c) = mul_with_carries_3x3(&upper_d, &upper_d)?;
        let (plo_d, plo_c) = mul_with_carries_5x5(&lsq_d, &s_digs)?;
        let (phi_d, phi_c) = mul_with_carries_5x5(&usq_d, &s_digs)?;

        let (slo_d, blo, shi_d, bhi) = if live == 1 {
            let (sl, bl) = sub_with_borrows_9(&T83_DIGS, &plo_d)?;
            let (sh, bh) = sub_with_borrows_9(&phi_d, &T83_P1_DIGS)?;
            (sl, bl, sh, bh)
        } else {
            ([0u64; 9], [0u64; 8], [0u64; 9], [0u64; 8])
        };

        let mut atoms = [0u64; NCOLS_V2];
        atoms[0] = u;
        atoms[1] = lo;
        atoms[2] = hi;
        atoms[3] = live;
        atoms[4] = s_inv;
        atoms[5] = is_u1;
        atoms[6] = u_m1_inv;
        atoms[7..12].copy_from_slice(&s_digs);
        atoms[12..16].copy_from_slice(&s_carries);
        atoms[16..19].copy_from_slice(&lower_d);
        atoms[19..22].copy_from_slice(&upper_d);
        atoms[22..27].copy_from_slice(&lsq_d);
        atoms[27..31].copy_from_slice(&lsq_c);
        atoms[31..36].copy_from_slice(&usq_d);
        atoms[36..40].copy_from_slice(&usq_c);
        atoms[40..49].copy_from_slice(&plo_d);
        atoms[49..57].copy_from_slice(&plo_c);
        atoms[57..66].copy_from_slice(&phi_d);
        atoms[66..74].copy_from_slice(&phi_c);
        atoms[74..83].copy_from_slice(&slo_d);
        atoms[83..91].copy_from_slice(&blo);
        atoms[91..100].copy_from_slice(&shi_d);
        atoms[100..108].copy_from_slice(&bhi);
        Ok(atoms)
    }

    /// Derive all `108` Mode T v2 atom values for a signed integer row `x_row` (`1 <= len <= 2048`,
    /// `|X_i| < 2^35`), matching `prover_ref.py:76-177`.
    pub fn prove_row_v2(x_row: &[i64]) -> Result<[u64; NCOLS_V2], String> {
        if x_row.is_empty() || x_row.len() > 2048 {
            return Err(format!("prove_row_v2: bad row len {} (expected 1..=2048)", x_row.len()));
        }
        let lim = 1u128 << MAX_X_ABS_BITS;
        let mut sq_col_sums = [0u128; 5];
        for &x in x_row {
            let ax = u128::from(x.unsigned_abs());
            if ax >= lim {
                return Err("prove_row_v2: |X| >= 2^35 violates upstream bound".to_string());
            }
            let mut s2 = ax * ax;
            for slot in &mut sq_col_sums {
                *slot += s2 & MASK_B;
                s2 >>= RADIX_B_BITS;
            }
            debug_assert_eq!(s2, 0);
        }
        prove_row_v2_from_sq_sums(&sq_col_sums)
    }

    /// Build a forged row with an arbitrary odd `bad_u` in `[1, 2^34)` and refit all downstream
    /// digits/carries/raw-borrows (for negative-control testing).
    pub fn forge_row_with_wrong_u_v2(x_row: &[i64], bad_u: u64) -> Result<[u64; NCOLS_V2], String> {
        let mut atoms = prove_row_v2(x_row)?;
        let s_digs: [u64; 5] = atoms[7..12].try_into().unwrap();
        let w = (bad_u - 1) >> 1;
        atoms[0] = bad_u;
        atoms[1] = w & (RADIX_B - 1);
        atoms[2] = w >> RADIX_B_BITS;
        let is_u1 = u64::from(bad_u == 1);
        atoms[5] = is_u1;
        atoms[6] = if is_u1 == 1 { 0 } else { inv_mod_p(bad_u - 1) };
        let lower_d = digits_u64::<3>(if is_u1 == 1 { 0 } else { 2 * bad_u - 3 });
        let upper_d = digits_u64::<3>(2 * bad_u + 1);
        let (lsq_d, lsq_c) = mul_with_carries_3x3(&lower_d, &lower_d)?;
        let (usq_d, usq_c) = mul_with_carries_3x3(&upper_d, &upper_d)?;
        let (plo_d, plo_c) = mul_with_carries_5x5(&lsq_d, &s_digs)?;
        let (phi_d, phi_c) = mul_with_carries_5x5(&usq_d, &s_digs)?;
        let (slo_d, blo, _) = raw_sub_with_borrows_9(&T83_DIGS, &plo_d);
        let (shi_d, bhi, _) = raw_sub_with_borrows_9(&phi_d, &T83_P1_DIGS);
        atoms[16..19].copy_from_slice(&lower_d);
        atoms[19..22].copy_from_slice(&upper_d);
        atoms[22..27].copy_from_slice(&lsq_d);
        atoms[27..31].copy_from_slice(&lsq_c);
        atoms[31..36].copy_from_slice(&usq_d);
        atoms[36..40].copy_from_slice(&usq_c);
        atoms[40..49].copy_from_slice(&plo_d);
        atoms[49..57].copy_from_slice(&plo_c);
        atoms[57..66].copy_from_slice(&phi_d);
        atoms[66..74].copy_from_slice(&phi_c);
        if atoms[3] == 1 {
            atoms[74..83].copy_from_slice(&slo_d);
            atoms[83..91].copy_from_slice(&blo);
            atoms[91..100].copy_from_slice(&shi_d);
            atoms[100..108].copy_from_slice(&bhi);
        }
        Ok(atoms)
    }

    type PhiFn = Arc<dyn Fn(&[E]) -> E + Send + Sync>;

    /// Folding chromatic unit for `U_B` v2 (`ChromaticShape` with shared colors).
    pub struct FastChromaticUnit {
        pub id: UnitId,
        pub shape: ChromaticShape,
        pub atoms: Vec<FAtom>,
        pub m: Vec<E>,
        pub h: Vec<Vec<E>>,
        pub phi: PhiFn,
    }

    fn horner(c: &[E], x: E) -> E {
        c.iter().rev().fold(E::zero(), |a, &k| a * x + k)
    }

    /// Prove one chromatic multi-atom masked unit by folding (mirrors `mode_t::fast_prove`,
    /// reading exact round degree `u.shape.deg(j)` from `ChromaticShape`).
    pub fn fast_prove_chromatic<F: FsChain>(
        u: FastChromaticUnit,
        claim_run: E,
        tr: &mut F,
        order: Order,
    ) -> (UnitProof, E, Vec<E>) {
        let n = u.shape.n;
        let na = u.atoms.len();
        debug_assert_eq!(na, u.shape.t.len());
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
            Order::Z0 => panic!("form Z0 is not a Mode T v2 order"),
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
                    let hsum = p2[nb] * (pre + horner(&u.h[j], x))
                        + if nb >= 1 { p2[nb - 1] * tail } else { E::zero() };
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
        let finals: Vec<E> = (0..na)
            .filter(|&a| u.shape.t[a].is_some())
            .map(|a| tabs[a][0] + cadd[a])
            .collect();
        absorb_ext(tr, SC_FINALS, &finals);
        (UnitProof { mu_t: Some(mu), msgs, finals }, eps, r)
    }

    /// Prover witness for Mode T v2 (all columns public so forgery controls can edit them).
    #[derive(Clone)]
    pub struct ModeTV2Witness {
        /// Producer codes at column-major index `(c << ns) | i`.
        pub codes: Vec<u16>,
        /// `108` columns (`atom 0 = u`, `atoms 1..=107 = Oracle-1 cols 0..107`), `2^ns` rows each.
        pub cols: Vec<Vec<E>>,
        pub m_g: E,
        pub m_z: E,
        pub m_cols: [E; NCOLS_V2],
        pub h_tie: Vec<Vec<E>>,
        pub h_bind: Vec<Vec<E>>,
    }

    /// Build a Mode T v2 statement for any `(layer, site)` of `n_layers` at byte `0xF7`.
    pub fn stmt_v2_for_site(
        layer: u16,
        n_layers: u16,
        site: N3LayerSite,
        nd: usize,
        ns: usize,
        table: Arc<ModeTTableV2>,
        root: [u8; 32],
    ) -> N3ModeTV2Stmt {
        let slot = logical_slot_of_layer_site(layer, n_layers, site)
            .expect("valid (layer, n_layers, site)");
        N3ModeTV2Stmt {
            byte: STMT_DEV_V7ZK,
            head_norm_listed: false,
            layer,
            n_layers,
            slot,
            ns,
            nd,
            root,
            table,
        }
    }

    /// Build a Mode T v2 statement for layer 15 of 16 at byte `0xF7`.
    pub fn stmt_v2_for(
        nd: usize,
        ns: usize,
        table: Arc<ModeTTableV2>,
        root: [u8; 32],
    ) -> N3ModeTV2Stmt {
        N3ModeTV2Stmt {
            byte: STMT_DEV_V7ZK,
            head_norm_listed: false,
            layer: 15,
            n_layers: 16,
            slot: 0,
            ns,
            nd,
            root,
            table,
        }
    }

    /// Build an honest Mode T v2 witness from producer BF16 codes `(c << ns) | i`.
    pub fn honest_witness_v2(
        st: &N3ModeTV2Stmt,
        codes: &[u16],
        g: &mut Prng,
        allow_big: bool,
    ) -> Result<ModeTV2Witness, String> {
        let (nd, ns) = (st.nd, st.ns);
        let n_cols = 1usize << nd;
        let rows = 1usize << ns;
        if codes.len() != n_cols * rows {
            return Err(format!(
                "honest_witness_v2: codes len {} != {}",
                codes.len(),
                n_cols * rows
            ));
        }
        let mut cols: Vec<Vec<E>> = (0..NCOLS_V2).map(|_| Vec::with_capacity(rows)).collect();
        for i in 0..rows {
            let mut sq_sums = [0u128; 5];
            let mut big_sum = 0u64;
            for c in 0..n_cols {
                let k = codes[(c << ns) | i] as usize;
                for d in 0..5usize {
                    sq_sums[d] += u128::from(st.table.sq[d][k]);
                }
                big_sum += u64::from(st.table.big[k]);
            }
            if !allow_big && big_sum > 0 {
                return Err(format!("honest_witness_v2: row {i} has BIG code (count={big_sum})"));
            }
            let atoms = prove_row_v2_from_sq_sums(&sq_sums)?;
            for j in 0..NCOLS_V2 {
                cols[j].push(e_u(atoms[j]));
            }
        }
        let m_g = g.ext();
        let m_z = g.ext();
        let m_cols: [E; NCOLS_V2] = std::array::from_fn(|_| g.ext());
        let h_tie = g.block(&tie_shape(nd, ns).degs());
        let h_bind = g.block(&bind_shape_v2(ns).degs_vec());
        Ok(ModeTV2Witness { codes: codes.to_vec(), cols, m_g, m_z, m_cols, h_tie, h_bind })
    }

    /// Build the `U_T` v2 folding unit at challenges `(tau, lam[0..5])`.
    pub fn tie_unit_v2(
        st: &N3ModeTV2Stmt,
        w: &ModeTV2Witness,
        tau: &[E],
        lam: &[E; 5],
    ) -> FastUnit {
        let (nd, ns) = (st.nd, st.ns);
        let gk = st.table.g_by_code(lam);
        let g: Vec<E> = w.codes.iter().map(|&k| gk[k as usize]).collect();
        let b_e = e_u(RADIX_B);
        let s_coefs: [E; 5] = [E::one(), lam[0], lam[1], lam[2], lam[3]];
        let c_coefs: [E; 4] = [
            b_e - lam[0],
            lam[0] * b_e - lam[1],
            lam[1] * b_e - lam[2],
            lam[2] * b_e - lam[3],
        ];
        let rows = 1usize << ns;
        let z: Vec<E> = (0..rows)
            .map(|i| {
                let mut acc = E::zero();
                for d in 0..5usize {
                    acc += s_coefs[d] * w.cols[7 + d][i];
                }
                for d in 0..4usize {
                    acc += c_coefs[d] * w.cols[12 + d][i];
                }
                acc
            })
            .collect();
        let inv_nd = pow2_inv(nd);
        FastUnit {
            id: UnitId::N3(U_TIE),
            shape: tie_shape(nd, ns),
            atoms: vec![
                FAtom { tab: eq_tab(tau), col_bits: nd },
                FAtom { tab: g, col_bits: 0 },
                FAtom { tab: z, col_bits: nd },
            ],
            m: vec![E::zero(), w.m_g, w.m_z],
            h: w.h_tie.clone(),
            phi: Arc::new(move |v: &[E]| v[0] * (v[1] - inv_nd * v[2])),
        }
    }

    /// Build the chromatic `U_B` v2 folding unit at challenges `(zeta, delta[0..110])`.
    pub fn bind_unit_v2(
        st: &N3ModeTV2Stmt,
        w: &ModeTV2Witness,
        zeta: &[E],
        delta: &[E; N_EQ_V2],
    ) -> FastChromaticUnit {
        let mut atoms = Vec::with_capacity(NCOLS_V2 + 1);
        atoms.push(FAtom { tab: eq_tab(zeta), col_bits: 0 });
        for c in &w.cols {
            atoms.push(FAtom { tab: c.clone(), col_bits: 0 });
        }
        let mut m = Vec::with_capacity(NCOLS_V2 + 1);
        m.push(E::zero());
        m.extend_from_slice(&w.m_cols);
        let delta_owned = *delta;
        let phi: PhiFn = Arc::new(move |v: &[E]| {
            let c: &[E; NCOLS_V2] = v[1..1 + NCOLS_V2].try_into().expect("108 atom cols");
            v[0] * eval_ub_v2_eqs(c, &delta_owned)
        });
        FastChromaticUnit {
            id: UnitId::N3(U_BIND),
            shape: bind_shape_v2(st.ns),
            atoms,
            m,
            h: w.h_bind.clone(),
            phi,
        }
    }

    /// Prove a Mode T v2 certificate on caller chain `tr` (absorbs `T_STMT || st.digest()`).
    pub fn prove_n3_mode_t_v2_on<F: FsChain>(
        st: &N3ModeTV2Stmt,
        w: &ModeTV2Witness,
        tr: &mut F,
    ) -> N3ModeTCert {
        tr.absorb(T_STMT, &st.digest());
        let tau = challenges::<E, _>(tr, T_TAU, st.ns);
        let lam_v = challenges::<E, _>(tr, T_LAMBDA, 5);
        let lam: [E; 5] = [lam_v[0], lam_v[1], lam_v[2], lam_v[3], lam_v[4]];
        let tie = tie_unit_v2(st, w, &tau, &lam);
        let (p_tie, _e, _r) = fast_prove(tie, E::zero(), tr, Order::Ordered);

        let zeta = challenges::<E, _>(tr, T_ZETA, st.ns);
        let delta_v = challenges::<E, _>(tr, T_DELTA, N_EQ_V2);
        let delta: [E; N_EQ_V2] = delta_v.try_into().expect("110 deltas");
        let bind = bind_unit_v2(st, w, &zeta, &delta);
        let (p_bind, _e, _r) = fast_prove_chromatic(bind, E::zero(), tr, Order::Ordered);

        N3ModeTCert {
            byte: st.byte,
            layer: st.layer,
            slot: st.slot,
            ns: st.ns,
            root: st.root,
            tie: p_tie,
            bind: p_bind,
        }
    }

    /// Prove a Mode T v2 certificate on its standalone chain.
    pub fn prove_n3_mode_t_v2(st: &N3ModeTV2Stmt, w: &ModeTV2Witness) -> N3ModeTCert {
        let mut tr = n3_mode_t_v2_chain(st);
        prove_n3_mode_t_v2_on(st, w, &mut tr)
    }

    /// All committed cells of a Mode T v2 witness: `108` columns, `110` masks, and `H` cells.
    pub fn cells_of_v2(w: &ModeTV2Witness) -> BTreeMap<Cell, E> {
        let mut m = BTreeMap::new();
        for j in 0..NCOLS_V2 {
            for (i, &v) in w.cols[j].iter().enumerate() {
                m.insert(col_cell_v2(j, i as u32), v);
            }
        }
        m.insert(Cell::Mask(MaskId::N3(M_G_V2)), w.m_g);
        m.insert(Cell::Mask(MaskId::N3(M_Z_V2)), w.m_z);
        for (j, &v) in w.m_cols.iter().enumerate() {
            m.insert(Cell::Mask(MaskId::N3(M_COL0_V2 + j as u8)), v);
        }
        for (unit, h) in [(U_TIE, &w.h_tie), (U_BIND, &w.h_bind)] {
            for (r, hr) in h.iter().enumerate() {
                for (k, &c) in hr.iter().enumerate() {
                    m.insert(Cell::H(UnitId::N3(unit), r as u8, k as u8), c);
                }
            }
        }
        m
    }

    /// Check all `85` Mode T v2 range bounds directly on the `108` witness columns.
    pub fn check_ranges_v2(cols: &[Vec<E>]) -> Result<(), Refusal> {
        if cols.len() != NCOLS_V2 {
            return Err(Refusal::StmtShape);
        }
        for t in 0..NLEAF_V2 {
            let atom_idx = N3_V2_RANGE_COL_IDX[t] + 1;
            let width = N3_V2_RANGE_WIDTHS[t];
            for v in &cols[atom_idx] {
                let coords = v.coords();
                if !coords[1].is_zero() || !coords[2].is_zero() || (canon(coords[0]) >> width) != 0 {
                    return Err(Refusal::N3(N3Name::ModeTRange));
                }
            }
        }
        Ok(())
    }

    /// Discharge all `111` linear claims against an oracle.
    pub fn check_claims_v2(claims: &[Claim], o: &Oracle) -> Result<(), Refusal> {
        for c in claims {
            match o.eval(&c.form) {
                None => return Err(Refusal::StmtShape),
                Some(v) if v == c.value => {}
                Some(_) => return Err(refusal_for_claim(c.kind)),
            }
        }
        Ok(())
    }

    /// Discharge `SinkGV2` against the layer-15 code table and oracle mask `M_G_V2`.
    pub fn check_sink_v2(
        sink: &SinkGV2,
        st: &N3ModeTV2Stmt,
        codes: &[u16],
        o: &Oracle,
    ) -> Result<(), Refusal> {
        let gk = st.table.g_by_code(&sink.lam);
        let g = g_mle_pushforward(&sink.r_g, st.nd, st.ns, codes, &gk);
        let m = *o.0.get(&Cell::Mask(sink.mask)).ok_or(Refusal::StmtShape)?;
        if g + sink.kappa_g * m == sink.a_g {
            Ok(())
        } else {
            Err(Refusal::N3(N3Name::ModeTSink))
        }
    }

    /// Full standalone verify + discharge (claims, sink, read-once masks, 85 range trees).
    pub fn verdict_v2(
        st: &N3ModeTV2Stmt,
        cert: &N3ModeTCert,
        w: &ModeTV2Witness,
    ) -> Result<N3ModeTV2Out, Refusal> {
        let out = verify_n3_mode_t_v2(st, cert)?;
        let orc = Oracle(cells_of_v2(w));
        check_claims_v2(&out.claims, &orc)?;
        check_sink_v2(&out.sink, st, &w.codes, &orc)?;
        check_mask_once_v2(&out.claims, &out.sink)?;
        check_ranges_v2(&w.cols)?;
        Ok(out)
    }

    // ---- Direct Oracle-6 x0(gather) Mode T v2 reference prover and standalone verdict

    /// Variable-degree folding unit for `U_T_x0` and `U_B_x0`.
    pub struct FastVarDegUnit {
        pub shape: VarDegShape,
        pub atoms: Vec<FAtom>,
        pub m: Vec<E>,
        pub h: Vec<Vec<E>>,
        pub phi: PhiFn,
    }

    /// Prove one variable-degree masked sum-check unit by folding (`U_T_x0` / `U_B_x0`).
    pub fn fast_prove_var_deg<F: FsChain>(
        u: FastVarDegUnit,
        claim_run: E,
        tr: &mut F,
    ) -> (UnitProof, E, Vec<E>) {
        let n = u.shape.n;
        let na = u.atoms.len();
        debug_assert_eq!(na, u.shape.t.len());
        let hs: Vec<E> = u.h.iter().map(|hi| hi.iter().fold(hi[0], |a, &c| a + c)).collect();
        let mut p2 = vec![E::one(); n + 1];
        for k in 1..=n {
            p2[k] = p2[k - 1] + p2[k - 1];
        }
        let sum_h = hs.iter().fold(E::zero(), |a, &x| a + x) * p2[n - 1];
        let colb: Vec<usize> = u.atoms.iter().map(|a| a.col_bits).collect();
        let mut tabs: Vec<Vec<E>> = u.atoms.into_iter().map(|a| a.tab).collect();
        absorb_ext(tr, MSC_MU_T, &[sum_h]);
        let eps = E::challenge(tr, MSC_EPS);
        let mu = sum_h;
        let _ = claim_run;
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
                    let hsum = p2[nb] * (pre + horner(&u.h[j], x))
                        + if nb >= 1 { p2[nb - 1] * tail } else { E::zero() };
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
        let finals: Vec<E> = (0..na)
            .filter(|&a| u.shape.t[a].is_some())
            .map(|a| tabs[a][0] + cadd[a])
            .collect();
        absorb_ext(tr, SC_FINALS, &finals);
        (UnitProof { mu_t: Some(mu), msgs, finals }, eps, r)
    }

    fn eval_mle_lsb(tab: &[E], z: &[E]) -> E {
        let mut cur = tab.to_vec();
        for &zi in z {
            let mut nxt = Vec::with_capacity(cur.len() / 2);
            for i in 0..cur.len() / 2 {
                nxt.push((E::one() - zi) * cur[2 * i] + zi * cur[2 * i + 1]);
            }
            cur = nxt;
        }
        cur[0]
    }

    fn eq_weights_lsb(z: &[E]) -> Vec<E> {
        let mut w = vec![E::one(); 1usize << z.len()];
        let mut len = 1usize;
        for &zi in z {
            let one_m = E::one() - zi;
            for i in (0..len).rev() {
                let v = w[i];
                w[len + i] = v * zi;
                w[i] = v * one_m;
            }
            len <<= 1;
        }
        w
    }

    fn gl3_to_home_u64(v: E) -> [u64; 4] {
        let c = v.coords();
        [canon(c[0]), canon(c[1]), canon(c[2]), 0]
    }

    /// Reference raw-limb RTIE prover auxiliary outputs (homes, blinds, outer evals, multiplicities).
    #[derive(Clone)]
    pub struct X0RtieProverOut {
        pub proof: RtieMaskedProof<E>,
        pub homes: Vec<(u64, [u64; 4])>,
        pub blinds_w: [E; 2],
        pub blinds_t: [E; 2],
        pub outer_evals_w: Vec<E>,
        pub outer_evals_t: Vec<E>,
        pub mults: Vec<u64>,
        pub wit_field: Vec<E>,
    }

    fn prove_rtie_side_raw<F: FsChain>(
        is_tab: bool,
        depth: usize,
        p_leaves: &[E],
        q_leaves: &[E],
        c_blind: E,
        d_blind: E,
        plan: &crate::fasr_next::ft::RtieHomePlan,
        g: &mut Prng,
        ch: &mut F,
    ) -> (
        crate::fasr_next::ft_stack::RtieSideProof<E>,
        Vec<(u64, [u64; 4])>,
        Vec<E>,
    ) {
        use crate::fasr_next::ft_stack::{RtieDeepLevel, RtieRaggedLevel, RtieSideProof};
        use crate::fasr_next::tags::{FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM};

        let n_leaves = 1usize << (depth + 1);
        debug_assert_eq!(p_leaves.len(), n_leaves);
        debug_assert_eq!(q_leaves.len(), n_leaves);
        let mut p_layers = vec![Vec::new(); depth + 1];
        let mut q_layers = vec![Vec::new(); depth + 1];
        p_layers[depth] = p_leaves.to_vec();
        q_layers[depth] = q_leaves.to_vec();
        for lv in (0..depth).rev() {
            let sz = 1usize << (lv + 1);
            let mut pl = Vec::with_capacity(sz);
            let mut ql = Vec::with_capacity(sz);
            for i in 0..sz {
                let (p0, q0) = (p_layers[lv + 1][2 * i], q_layers[lv + 1][2 * i]);
                let (p1, q1) = (p_layers[lv + 1][2 * i + 1], q_layers[lv + 1][2 * i + 1]);
                pl.push(p0 * q1 + p1 * q0);
                ql.push(q0 * q1);
            }
            p_layers[lv] = pl;
            q_layers[lv] = ql;
        }
        let rn = [p_layers[0][0], p_layers[0][1]];
        let rd = [q_layers[0][0], q_layers[0][1]];
        let cv = [c_blind, E::zero()];
        let dv = [d_blind, E::one()];
        let an = [rn[0] + cv[0] * rd[0], rn[1] + cv[1] * rd[1]];
        let ad = [rd[0], rd[1]];
        let unit_root = [an[0] * dv[0], ad[0] * dv[0]];

        let mut homes = Vec::new();
        let mut outer_evals = Vec::new();
        let eval_poly = |cs: &[E], x: E| -> E {
            let mut acc = E::zero();
            let mut xp = E::one();
            for &c in cs {
                acc += c * xp;
                xp *= x;
            }
            acc
        };
        let rtie_kap = |x: E| x * (E::one() - x);

        absorb_ext(ch, FT_ROOTS, &unit_root);
        let zeta0 = E::challenge(ch, FT_STACK);

        // Ragged A.
        let lam_a = E::challenge(ch, FT_STACK_LAM);
        let ua = [g.ext(), g.ext(), g.ext()];
        for h_i in 0..3 {
            homes.push((plan.q_ragged(is_tab, 0, h_i).unwrap(), gl3_to_home_u64(ua[h_i])));
        }
        let ma = [g.ext(), g.ext(), g.ext(), g.ext(), g.ext()];
        let mu_a = (E::one() - zeta0) * eval_poly(&ma, E::zero()) + zeta0 * eval_poly(&ma, E::one());
        absorb_ext(ch, MSC_MU_T, &[mu_a]);
        let eps_a = E::challenge(ch, MSC_EPS);
        let mut g_a = [E::zero(); 4];
        for (slot, y_u64) in [0u64, 2, 3, 4].into_iter().enumerate() {
            let y = e_u(y_u64);
            let kap = rtie_kap(y);
            let an_y = (E::one() - y) * an[0] + y * an[1] + kap * ua[0];
            let ad_y = (E::one() - y) * ad[0] + y * ad[1] + kap * ua[1];
            let d_y = (E::one() - y) * dv[0] + y * dv[1] + kap * ua[2];
            g_a[slot] = eps_a * ((an_y + lam_a * ad_y) * d_y) + eval_poly(&ma, y);
        }
        absorb_ext(ch, SC_ROUND, &g_a);
        let rho_a = E::challenge(ch, SC_CH);
        let kap_a = rtie_kap(rho_a);
        let ch_a = [
            (E::one() - rho_a) * an[0] + rho_a * an[1] + kap_a * ua[0],
            (E::one() - rho_a) * ad[0] + rho_a * ad[1] + kap_a * ua[1],
            (E::one() - rho_a) * dv[0] + rho_a * dv[1] + kap_a * ua[2],
        ];
        absorb_ext(ch, FT_CHILDREN, &ch_a);
        outer_evals.push(eval_poly(&ma, rho_a));

        // Ragged B.
        let lam_b = E::challenge(ch, FT_STACK_LAM);
        let ub = [g.ext(), g.ext(), g.ext()];
        for h_i in 0..3 {
            homes.push((plan.q_ragged(is_tab, 1, h_i).unwrap(), gl3_to_home_u64(ub[h_i])));
        }
        let mb = [g.ext(), g.ext(), g.ext(), g.ext(), g.ext()];
        let mu_b = (E::one() - rho_a) * eval_poly(&mb, E::zero()) + rho_a * eval_poly(&mb, E::one());
        absorb_ext(ch, MSC_MU_T, &[mu_b]);
        let eps_b = E::challenge(ch, MSC_EPS);
        let off_b = kap_a * (ua[0] + lam_b * ua[1]);
        let mut g_b = [E::zero(); 4];
        for (slot, y_u64) in [0u64, 2, 3, 4].into_iter().enumerate() {
            let y = e_u(y_u64);
            let kap = rtie_kap(y);
            let rn_y = (E::one() - y) * rn[0] + y * rn[1] + kap * ub[0];
            let rd_y = (E::one() - y) * rd[0] + y * rd[1] + kap * ub[1];
            let c_y = (E::one() - y) * cv[0] + y * cv[1] + kap * ub[2];
            g_b[slot] = eps_b * (rn_y + c_y * rd_y + lam_b * rd_y + off_b) + eval_poly(&mb, y);
        }
        absorb_ext(ch, SC_ROUND, &g_b);
        let rho_b = E::challenge(ch, SC_CH);
        let kap_b = rtie_kap(rho_b);
        let ch_b = [
            (E::one() - rho_b) * rn[0] + rho_b * rn[1] + kap_b * ub[0],
            (E::one() - rho_b) * rd[0] + rho_b * rd[1] + kap_b * ub[1],
            (E::one() - rho_b) * cv[0] + rho_b * cv[1] + kap_b * ub[2],
        ];
        absorb_ext(ch, FT_CHILDREN, &ch_b);
        outer_evals.push(eval_poly(&mb, rho_b));

        // Deep levels idx = 0..depth.
        let mut z = vec![rho_b];
        let mut prev_off_p = kap_b * ub[0];
        let mut prev_off_q = kap_b * ub[1];
        let mut deep = Vec::with_capacity(depth);
        for idx in 0..depth {
            let j = idx + 1;
            let lam = E::challenge(ch, FT_STACK_LAM);
            let ud = [g.ext(), g.ext(), g.ext(), g.ext()];
            for h_i in 0..4 {
                homes.push((plan.q_deep(is_tab, idx, h_i).unwrap(), gl3_to_home_u64(ud[h_i])));
            }
            let off_in = prev_off_p + lam * prev_off_q;
            let mut m_polys: Vec<Vec<E>> = Vec::with_capacity(j);
            let mut mu_t = E::zero();
            for i in 0..j {
                let deg = if i + 1 == j { 4 } else { 3 };
                let cs: Vec<E> = (0..=deg).map(|_| g.ext()).collect();
                mu_t += (E::one() - z[i]) * eval_poly(&cs, E::zero()) + z[i] * eval_poly(&cs, E::one());
                m_polys.push(cs);
            }
            absorb_ext(ch, MSC_MU_T, &[mu_t]);
            let eps = E::challenge(ch, MSC_EPS);

            let n_par = 1usize << j;
            let mut p0 = Vec::with_capacity(n_par);
            let mut q0 = Vec::with_capacity(n_par);
            let mut p1 = Vec::with_capacity(n_par);
            let mut q1 = Vec::with_capacity(n_par);
            for m_i in 0..n_par {
                p0.push(p_layers[idx + 1][2 * m_i]);
                q0.push(q_layers[idx + 1][2 * m_i]);
                p1.push(p_layers[idx + 1][2 * m_i + 1]);
                q1.push(q_layers[idx + 1][2 * m_i + 1]);
            }
            let mut rounds_mid = Vec::with_capacity(j - 1);
            let mut round_last = [E::zero(); 4];
            let mut y = Vec::with_capacity(j);
            let mut prefix_m = E::zero();
            let mut suffix_m: Vec<E> = vec![E::zero(); j + 1];
            for i in (0..j).rev() {
                suffix_m[i] = suffix_m[i + 1]
                    + (E::one() - z[i]) * eval_poly(&m_polys[i], E::zero())
                    + z[i] * eval_poly(&m_polys[i], E::one());
            }
            for i in 0..j {
                let is_last = i + 1 == j;
                let w = eq_weights_lsb(&z[i + 1..]);
                let pairs = p0.len() / 2;
                let xs: &[u64] = if is_last { &[0, 2, 3, 4] } else { &[0, 2, 3] };
                let mut msg = Vec::with_capacity(xs.len());
                for &x_u64 in xs {
                    let x = e_u(x_u64);
                    let kap = rtie_kap(x);
                    let mut s_val = E::zero();
                    for m_i in 0..pairs {
                        let mut a0 = (E::one() - x) * p0[2 * m_i] + x * p0[2 * m_i + 1];
                        let mut b0 = (E::one() - x) * q0[2 * m_i] + x * q0[2 * m_i + 1];
                        let mut a1 = (E::one() - x) * p1[2 * m_i] + x * p1[2 * m_i + 1];
                        let mut b1 = (E::one() - x) * q1[2 * m_i] + x * q1[2 * m_i + 1];
                        if is_last {
                            a0 += kap * ud[0];
                            b0 += kap * ud[1];
                            a1 += kap * ud[2];
                            b1 += kap * ud[3];
                        }
                        s_val += w[m_i] * (a0 * b1 + a1 * b0 + lam * b0 * b1);
                    }
                    msg.push(eps * (s_val + off_in) + prefix_m + eval_poly(&m_polys[i], x) + suffix_m[i + 1]);
                }
                absorb_ext(ch, SC_ROUND, &msg);
                let r = E::challenge(ch, SC_CH);
                y.push(r);
                prefix_m += eval_poly(&m_polys[i], r);
                if is_last {
                    round_last = [msg[0], msg[1], msg[2], msg[3]];
                } else {
                    rounds_mid.push([msg[0], msg[1], msg[2]]);
                }
                let mut np0 = Vec::with_capacity(pairs);
                let mut nq0 = Vec::with_capacity(pairs);
                let mut np1 = Vec::with_capacity(pairs);
                let mut nq1 = Vec::with_capacity(pairs);
                for m_i in 0..pairs {
                    np0.push((E::one() - r) * p0[2 * m_i] + r * p0[2 * m_i + 1]);
                    nq0.push((E::one() - r) * q0[2 * m_i] + r * q0[2 * m_i + 1]);
                    np1.push((E::one() - r) * p1[2 * m_i] + r * p1[2 * m_i + 1]);
                    nq1.push((E::one() - r) * q1[2 * m_i] + r * q1[2 * m_i + 1]);
                }
                p0 = np0;
                q0 = nq0;
                p1 = np1;
                q1 = nq1;
            }
            let kap = rtie_kap(y[j - 1]);
            let children = [
                p0[0] + kap * ud[0],
                q0[0] + kap * ud[1],
                p1[0] + kap * ud[2],
                q1[0] + kap * ud[3],
            ];
            absorb_ext(ch, FT_CHILDREN, &children);
            let xi = E::challenge(ch, FT_LAYER);
            outer_evals.push(prefix_m);
            deep.push(RtieDeepLevel { mu_t, rounds_mid, round_last, children });
            prev_off_p = kap * ((E::one() - xi) * ud[0] + xi * ud[2]);
            prev_off_q = kap * ((E::one() - xi) * ud[1] + xi * ud[3]);
            let mut zn = Vec::with_capacity(j + 1);
            zn.push(xi);
            zn.extend_from_slice(&y);
            z = zn;
        }
        (
            RtieSideProof {
                unit_root,
                rag_a: RtieRaggedLevel { mu_t: mu_a, round: g_a, children: ch_a },
                rag_b: RtieRaggedLevel { mu_t: mu_b, round: g_b, children: ch_b },
                deep,
            },
            homes,
            outer_evals,
        )
    }

    /// Reference raw-limb RTIE prover compatible with [`verify_rtie_masked_v7`].
    /// Accepts arbitrary field elements `wit_vals` (length `2^n_w`): honest values in `[0, 2^n_t)`
    /// are tallied into `mults[0..2^n_t)`; out-of-range values still emit a proof whose blinded
    /// `RangeIdentity` check will fail in the verifier (enabling forged negative controls).
    pub fn prove_rtie_raw_limb_ref<F: FsChain>(
        stmt: u8,
        n_w: usize,
        n_t: usize,
        wit_vals: &[E],
        alpha: E,
        g: &mut Prng,
        ch: &mut F,
    ) -> X0RtieProverOut {
        let w_len = 1usize << n_w;
        let t_len = 1usize << n_t;
        assert_eq!(wit_vals.len(), w_len);
        let plan = crate::fasr_next::ft::RtieHomePlan::new_at(stmt, n_w, n_t)
            .expect("valid raw-limb RTIE home plan");
        let mut mults = vec![0u64; t_len];
        for &v in wit_vals {
            let cs = v.coords();
            if cs[1].is_zero() && cs[2].is_zero() {
                let cv = canon(cs[0]) as usize;
                if cv < t_len {
                    mults[cv] += 1;
                }
            }
        }
        let mut p_w = Vec::with_capacity(2 * w_len);
        let mut q_w = Vec::with_capacity(2 * w_len);
        for &v in wit_vals {
            p_w.push(E::one());
            q_w.push(alpha - v);
        }
        for _ in 0..w_len {
            p_w.push(E::zero());
            q_w.push(E::one());
        }
        let mut p_t = Vec::with_capacity(2 * t_len);
        let mut q_t = Vec::with_capacity(2 * t_len);
        for (idx, &m) in mults.iter().enumerate() {
            p_t.push(e_u(m));
            q_t.push(alpha - e_u(idx as u64));
        }
        for _ in 0..t_len {
            p_t.push(E::zero());
            q_t.push(E::one());
        }
        let c_blind = g.ext();
        let d_w = g.ext();
        let d_t = g.ext();
        let (wit, mut homes, outer_evals_w) =
            prove_rtie_side_raw(false, n_w, &p_w, &q_w, c_blind, d_w, &plan, g, ch);
        let (tab, homes_t, outer_evals_t) =
            prove_rtie_side_raw(true, n_t, &p_t, &q_t, c_blind, d_t, &plan, g, ch);
        homes.extend(homes_t);
        X0RtieProverOut {
            proof: RtieMaskedProof { wit, tab, m_at_present: false },
            homes,
            blinds_w: [c_blind, d_w],
            blinds_t: [c_blind, d_t],
            outer_evals_w,
            outer_evals_t,
            mults,
            wit_field: wit_vals.to_vec(),
        }
    }

    /// Prover witness for direct Oracle-6 `x0(gather)` Mode T v2 (`103` `U_B` columns).
    #[derive(Clone)]
    pub struct X0Witness {
        /// Row-major `x0` activations (`(row << nd) | col`, `2^(ns + nd)` entries, signed `|x| <= EMB_BF16_MAX_ABS`).
        pub x0_row_major: Vec<E>,
        /// `103` columns (`atom 0 = u`, `atoms 1..=102 = x0_col_0..101`), `2^ns` rows each.
        pub cols: Vec<Vec<E>>,
        pub m_x0: E,
        pub m_z: E,
        pub m_cols: [E; NCOLS_X0],
        pub h_tie: Vec<Vec<E>>,
        pub h_bind: Vec<Vec<E>>,
    }

    /// Build a direct Oracle-6 `x0(gather)` statement at `0xF7`.
    pub fn stmt_x0_for(nd: usize, ns: usize, root: [u8; 32]) -> N3X0Stmt {
        N3X0Stmt { byte: STMT_DEV_V7ZK, slot: X0_LOGICAL_SLOT, ns, nd, root }
    }

    /// Build an honest `x0(gather)` witness from signed integer rows `x0_rows` (`2^ns` rows of `2^nd` ints,
    /// each `|x| < 2^22`).
    pub fn honest_witness_x0(
        st: &N3X0Stmt,
        x0_rows: &[Vec<i64>],
        g: &mut Prng,
    ) -> Result<X0Witness, String> {
        let (nd, ns) = (st.nd, st.ns);
        let n_cols = 1usize << nd;
        let rows = 1usize << ns;
        if x0_rows.len() != rows {
            return Err(format!("honest_witness_x0: rows {} != {rows}", x0_rows.len()));
        }
        let mut x0_row_major = Vec::with_capacity(rows * n_cols);
        let mut cols: Vec<Vec<E>> = (0..NCOLS_X0).map(|_| Vec::with_capacity(rows)).collect();
        let max_mag = 1u64 << 22;
        for (i, row) in x0_rows.iter().enumerate() {
            if row.len() != n_cols {
                return Err(format!("honest_witness_x0: row {i} len {} != {n_cols}", row.len()));
            }
            for &x in row {
                if x.unsigned_abs() >= max_mag {
                    return Err(format!("honest_witness_x0: |x0|={} >= 2^22 at row {i}", x.unsigned_abs()));
                }
                let xe = if x >= 0 { e_u(x as u64) } else { -e_u(x.unsigned_abs()) };
                x0_row_major.push(xe);
            }
            let atoms = prove_row_v2(row)?;
            if atoms[11] != 0 {
                return Err(format!("honest_witness_x0: nonzero S_digs[4]={} at row {i}", atoms[11]));
            }
            if atoms[10] >= 16 {
                return Err(format!("honest_witness_x0: S_digs[3]={} >= 16 at row {i}", atoms[10]));
            }
            cols[0].push(e_u(atoms[0]));
            for c in 0..N_X0_COLS {
                cols[1 + c].push(e_u(atoms[1 + X0_COL_TO_V2_COL[c]]));
            }
        }
        let m_x0 = g.ext();
        let m_z = g.ext();
        let m_cols: [E; NCOLS_X0] = std::array::from_fn(|_| g.ext());
        let h_tie = g.block(&tie_shape_x0(nd, ns).degs);
        let h_bind = g.block(&bind_shape_x0(ns).degs);
        Ok(X0Witness { x0_row_major, cols, m_x0, m_z, m_cols, h_tie, h_bind })
    }

    /// Pack the virtual witness vector for Inst 0 (`17`-bit table, `64 * 2^ns` entries) and
    /// Inst 1 (`20`-bit table, `32 * 2^ns` entries) from `w.cols`.
    pub fn pack_x0_rtie_witnesses(ns: usize, cols: &[Vec<E>]) -> (Vec<E>, Vec<E>) {
        let rows = 1usize << ns;
        let mut w17 = vec![E::zero(); rows << X0_RANGE17_LOG_SLOTS];
        for (slot, &c) in X0_RANGE17_EXACT_COLS.iter().enumerate() {
            let base = slot << ns;
            w17[base..base + rows].copy_from_slice(&cols[1 + c]);
        }
        for (k, &(c, width)) in X0_RANGE17_SUB_SPECS.iter().enumerate() {
            let slot_raw = X0_RANGE17_EXACT_COUNT + k;
            let slot_shift = X0_RANGE17_EXACT_COUNT + X0_RANGE17_SUB_COUNT + k;
            let delta_w = e_u((1u64 << 17) - (1u64 << width));
            let base_raw = slot_raw << ns;
            let base_shift = slot_shift << ns;
            for i in 0..rows {
                let v = cols[1 + c][i];
                w17[base_raw + i] = v;
                w17[base_shift + i] = v + delta_w;
            }
        }
        let mut w20 = vec![E::zero(); rows << X0_RANGE20_LOG_SLOTS];
        for (slot, &c) in X0_RANGE20_COLS.iter().enumerate() {
            let base = slot << ns;
            w20[base..base + rows].copy_from_slice(&cols[1 + c]);
        }
        (w17, w20)
    }

    /// Prove a direct Oracle-6 `x0(gather)` Mode T v2 certificate on caller chain `tr`, returning
    /// the wire certificate plus both RTIE prover auxiliary outputs for standalone/composed binding.
    pub fn prove_n3_x0_on<F: FsChain>(
        st: &N3X0Stmt,
        w: &X0Witness,
        g: &mut Prng,
        tr: &mut F,
    ) -> (N3X0Cert, X0RtieProverOut, X0RtieProverOut) {
        let (nd, ns) = (st.nd, st.ns);
        let n_cols = 1usize << nd;
        let rows = 1usize << ns;
        tr.absorb(T_X0_STMT, &st.digest());

        // ---- U_T_x0
        let tau = challenges::<E, _>(tr, T_X0_TAU, ns);
        // Transpose row-major x0[(i << nd) | c] into Track A column-major [(c << ns) | i].
        let mut x0_col_major = vec![E::zero(); rows * n_cols];
        for i in 0..rows {
            for c in 0..n_cols {
                x0_col_major[(c << ns) | i] = w.x0_row_major[(i << nd) | c];
            }
        }
        let b_e = e_u(RADIX_B);
        let b2 = b_e * b_e;
        let b3 = b2 * b_e;
        let z_tab: Vec<E> = (0..rows)
            .map(|i| {
                w.cols[1 + 6][i]
                    + b_e * w.cols[1 + 7][i]
                    + b2 * w.cols[1 + 8][i]
                    + b3 * w.cols[1 + 9][i]
            })
            .collect();
        let inv_nd = pow2_inv(nd);
        let tie_u = FastVarDegUnit {
            shape: tie_shape_x0(nd, ns),
            atoms: vec![
                FAtom { tab: eq_tab(&tau), col_bits: nd },
                FAtom { tab: x0_col_major, col_bits: 0 },
                FAtom { tab: z_tab, col_bits: nd },
            ],
            m: vec![E::zero(), w.m_x0, w.m_z],
            h: w.h_tie.clone(),
            phi: Arc::new(move |v: &[E]| v[0] * (v[1] * v[1] - inv_nd * v[2])),
        };
        let (p_tie, _et, _rt) = fast_prove_var_deg(tie_u, E::zero(), tr);

        // ---- U_B_x0
        let zeta = challenges::<E, _>(tr, T_X0_ZETA, ns);
        let delta_v = challenges::<E, _>(tr, T_X0_DELTA, N_EQ_V2);
        let delta: [E; N_EQ_V2] = delta_v.try_into().expect("110 deltas");
        let mut ub_atoms = Vec::with_capacity(NCOLS_X0 + 1);
        ub_atoms.push(FAtom { tab: eq_tab(&zeta), col_bits: 0 });
        for c in &w.cols {
            ub_atoms.push(FAtom { tab: c.clone(), col_bits: 0 });
        }
        let mut ub_m = Vec::with_capacity(NCOLS_X0 + 1);
        ub_m.push(E::zero());
        ub_m.extend_from_slice(&w.m_cols);
        let bind_u = FastVarDegUnit {
            shape: bind_shape_x0(ns),
            atoms: ub_atoms,
            m: ub_m,
            h: w.h_bind.clone(),
            phi: Arc::new(move |v: &[E]| {
                let mut padded = [E::zero(); NCOLS_V2];
                padded[0] = v[1];
                for j in 0..N_X0_COLS {
                    padded[1 + X0_COL_TO_V2_COL[j]] = v[2 + j];
                }
                v[0] * eval_ub_v2_eqs(&padded, &delta)
            }),
        };
        let (p_bind, _eb, _rb) = fast_prove_var_deg(bind_u, E::zero(), tr);

        // ---- Inst 0 (17b) and Inst 1 (20b) raw-limb RTIE
        let (w17, w20) = pack_x0_rtie_witnesses(ns, &w.cols);
        let alpha_17 = E::challenge(tr, T_X0_ALPHA17);
        let rtie_17_out =
            prove_rtie_raw_limb_ref(st.byte, ns + X0_RANGE17_LOG_SLOTS, X0_RANGE17_NT, &w17, alpha_17, g, tr);
        let alpha_20 = E::challenge(tr, T_X0_ALPHA20);
        let rtie_20_out =
            prove_rtie_raw_limb_ref(st.byte, ns + X0_RANGE20_LOG_SLOTS, X0_RANGE20_NT, &w20, alpha_20, g, tr);

        let cert = N3X0Cert {
            byte: st.byte,
            slot: st.slot,
            ns,
            nd,
            root: st.root,
            tie: p_tie,
            bind: p_bind,
            rtie_17: rtie_17_out.proof.clone(),
            rtie_20: rtie_20_out.proof.clone(),
        };
        (cert, rtie_17_out, rtie_20_out)
    }

    /// Prove a direct Oracle-6 `x0(gather)` Mode T v2 certificate on its standalone chain.
    pub fn prove_n3_x0(
        st: &N3X0Stmt,
        w: &X0Witness,
        g: &mut Prng,
    ) -> (N3X0Cert, X0RtieProverOut, X0RtieProverOut) {
        let mut tr = n3_x0_chain(st);
        prove_n3_x0_on(st, w, g, &mut tr)
    }

    /// Direct column range check over all `80` ranged `x0` columns (`50` exact-17b + `6` sub-17b + `24` exact-20b).
    pub fn check_x0_ranges_direct(cols: &[Vec<E>]) -> Result<(), Refusal> {
        if cols.len() != NCOLS_X0 {
            return Err(Refusal::StmtShape);
        }
        let check_col = |c: usize, width: u32| -> Result<(), Refusal> {
            for v in &cols[1 + c] {
                let cs = v.coords();
                if !cs[1].is_zero() || !cs[2].is_zero() || (canon(cs[0]) >> width) != 0 {
                    return Err(Refusal::N3(N3Name::ModeTRange));
                }
            }
            Ok(())
        };
        for &c in &X0_RANGE17_EXACT_COLS {
            check_col(c, 17)?;
        }
        for &(c, w) in &X0_RANGE17_SUB_SPECS {
            check_col(c, w)?;
        }
        for &c in &X0_RANGE20_COLS {
            check_col(c, 20)?;
        }
        Ok(())
    }

    /// Full standalone verify + discharge for `x0(gather)`:
    /// verifies `U_T_x0`, `U_B_x0`, `SIGMA_T_X0`, `XCLOSE_X0` (via `rho_n3_to_cast_lsb`),
    /// `XCLOSE_Z_X0`, `SIGMA_B_X0`, all `103` `XCLOSE_B_X0`, and both RTIE `verify_oend_homes`
    /// with the exact shifted `L_tieQ` recombination!
    pub fn verdict_x0(
        st: &N3X0Stmt,
        cert: &N3X0Cert,
        w: &X0Witness,
        rtie_17_aux: &X0RtieProverOut,
        rtie_20_aux: &X0RtieProverOut,
    ) -> Result<N3X0Out, Refusal> {
        let out = verify_n3_x0(st, cert)?;
        let (nd, ns) = (st.nd, st.ns);

        // 1. SIGMA_T_X0
        let h_tie_val: E = out
            .rho_t
            .iter()
            .zip(&w.h_tie)
            .fold(E::zero(), |acc, (&rj, hj)| acc + horner(hj, rj));
        if h_tie_val != out.sigma_t_val {
            return Err(Refusal::N3(N3Name::ModeTTie));
        }

        // 2. XCLOSE_X0 at rho_n3_to_cast_lsb(&rho_t, nd)
        let rho_x0_lsb = crate::fasr_next::n3_iface::rho_n3_to_cast_lsb(&out.rho_t, nd)
            .map_err(|_| Refusal::StmtShape)?;
        let x0_eval = eval_mle_lsb(&w.x0_row_major, &rho_x0_lsb);
        if x0_eval + out.kappa_x0 * w.m_x0 != out.a_x0 {
            return Err(Refusal::N3(N3Name::ModeTClose));
        }

        // 3. XCLOSE_Z_X0 at rho_z_lsb = rev(rho_t[nd..])
        let rho_z_lsb: Vec<E> = out.rho_t[nd..].iter().rev().copied().collect();
        let b_e = e_u(RADIX_B);
        let b2 = b_e * b_e;
        let b3 = b2 * b_e;
        let z_eval = eval_mle_lsb(&w.cols[1 + 6], &rho_z_lsb)
            + b_e * eval_mle_lsb(&w.cols[1 + 7], &rho_z_lsb)
            + b2 * eval_mle_lsb(&w.cols[1 + 8], &rho_z_lsb)
            + b3 * eval_mle_lsb(&w.cols[1 + 9], &rho_z_lsb);
        if z_eval + out.kappa_z * w.m_z != out.a_z {
            return Err(Refusal::N3(N3Name::ModeTClose));
        }

        // 4. SIGMA_B_X0
        let h_bind_val: E = out
            .rho_b
            .iter()
            .zip(&w.h_bind)
            .fold(E::zero(), |acc, (&rj, hj)| acc + horner(hj, rj));
        if h_bind_val != out.sigma_b_val {
            return Err(Refusal::N3(N3Name::ModeTBind));
        }

        // 5. All 103 XCLOSE_B_X0
        let rho_b_lsb: Vec<E> = out.rho_b.iter().rev().copied().collect();
        for j in 0..NCOLS_X0 {
            let col_eval = eval_mle_lsb(&w.cols[j], &rho_b_lsb);
            let kap = kappa(out.rho_b[UB_X0_COLORS[j]]);
            if col_eval + kap * w.m_cols[j] != out.ub_finals[j] {
                return Err(Refusal::N3(N3Name::ModeTClose));
            }
        }

        // 6. Inst 0 (17-bit) RTIE homes with exact shifted L_tieQ recombination from w.cols
        {
            let z_row = &out.rtie_17.zeta_leaf_w[..ns];
            let z_col = &out.rtie_17.zeta_leaf_w[ns..];
            let col_w = eq_weights_lsb(z_col);
            let mut w17_eval = E::zero();
            for (slot, &c) in X0_RANGE17_EXACT_COLS.iter().enumerate() {
                w17_eval += col_w[slot] * eval_mle_lsb(&w.cols[1 + c], z_row);
            }
            for (k, &(c, width)) in X0_RANGE17_SUB_SPECS.iter().enumerate() {
                let slot_raw = X0_RANGE17_EXACT_COUNT + k;
                let slot_shift = X0_RANGE17_EXACT_COUNT + X0_RANGE17_SUB_COUNT + k;
                let col_eval = eval_mle_lsb(&w.cols[1 + c], z_row);
                let delta_w = e_u((1u64 << 17) - (1u64 << width));
                w17_eval += (col_w[slot_raw] + col_w[slot_shift]) * col_eval
                    + col_w[slot_shift] * delta_w;
            }
            let m17_field: Vec<E> = rtie_17_aux.mults.iter().map(|&v| e_u(v)).collect();
            let m17_eval = eval_mle_lsb(&m17_field, &out.rtie_17.zeta_leaf_t);
            out.rtie_17
                .verify_oend_homes(
                    &rtie_17_aux.homes,
                    w17_eval,
                    m17_eval,
                    rtie_17_aux.blinds_w,
                    rtie_17_aux.blinds_t,
                    &rtie_17_aux.outer_evals_w,
                    &rtie_17_aux.outer_evals_t,
                )
                .map_err(|_| Refusal::N3(N3Name::ModeTRange))?;
        }

        // 7. Inst 1 (20-bit) RTIE homes
        {
            let z_row = &out.rtie_20.zeta_leaf_w[..ns];
            let z_col = &out.rtie_20.zeta_leaf_w[ns..];
            let col_w = eq_weights_lsb(z_col);
            let mut w20_eval = E::zero();
            for (slot, &c) in X0_RANGE20_COLS.iter().enumerate() {
                w20_eval += col_w[slot] * eval_mle_lsb(&w.cols[1 + c], z_row);
            }
            let m20_field: Vec<E> = rtie_20_aux.mults.iter().map(|&v| e_u(v)).collect();
            let m20_eval = eval_mle_lsb(&m20_field, &out.rtie_20.zeta_leaf_t);
            out.rtie_20
                .verify_oend_homes(
                    &rtie_20_aux.homes,
                    w20_eval,
                    m20_eval,
                    rtie_20_aux.blinds_w,
                    rtie_20_aux.blinds_t,
                    &rtie_20_aux.outer_evals_w,
                    &rtie_20_aux.outer_evals_t,
                )
                .map_err(|_| Refusal::N3(N3Name::ModeTRange))?;
        }

        Ok(out)
    }
}

// ---------------------------------------------------------------- unit tests
