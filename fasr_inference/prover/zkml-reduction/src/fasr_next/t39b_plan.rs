use crate::fasr_next::exp::d29::{
    E3_AND_TAB_RB_FRAMES_LIVE, E3_AND_TAB_RB_FRAMES_RECORD, E3_ATOM_BAND_BASE, E3_RB_FRAME_BASE,
    EXP_LS_RB_FRAME_BASE, EXP_LS_RB_FRAME_LIMIT, EXP_LS_RB_FRAMES_LIVE, EXP_LS_RB_FRAMES_RECORD,
    EXP_LS_RS_BASE, EXP_LS_RS_GROUPS_LIVE, EXP_LS_RS_GROUPS_RECORD,
    HEADS_RECORD, MAX_E3_BLOCKS, PADS_PER_LAYER, PORT_RB_FRAMES_RECORD_MAX, Q0_MODEL, RS_GROUPS,
};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::msc::LinClaim;
use crate::fasr_next::n3_iface::N3LayerSite;
use crate::fasr_next::n3_slot0::mode_t::N3_MG_LAYER15_RS_GROUP;
use crate::fasr_next::t39b_wire::{SINK_G_ROUNDS, WO_HEAD_FINALS};
use crate::skel::mask_slot::{
    E5_FOLD_RS_GROUP, LAYER_SLOT_CELLS, MAIN15_LOG_N_RECORD, N3_MG_X2_RS_GROUP,
    N3_OPTA_RB_FRAME_FIRST, N3_OPTA_RS_GROUP_FIRST, N3_RG_RB_FRAMES, N3_RG_RB_FRAME_FIRST,
    N3_RG_ROOT_RS_GROUP, N3_V2_SITE0_RS_COUNT, N3_V2_SITE0_RS_FIRST, N3_V7_RS_FLOOR,
    PORT_FULL_X7_RB_FRAME_CAP, ROUND_FRAME, R_B_CELLS, R_B_MAX_FRAMES, R_B_START, R_C_CELLS,
    R_F_CELLS, R_S_CELLS, R_S_GROUPS, R_S_START, X7_FRAMES_PER_LAYER, slot_base_checked,
};
use crate::skel::v4v::msc_ds::p13_receivers::{N_HOMES_FULL, Q_DOWN};
use crate::skel::x7_place::P13_FULL_ROUNDS_1X4096;
use std::collections::{BTreeMap, BTreeSet};

// Named refusal strings for slot planning and ZM-7 validation.
pub const NAME_T39B_SLOT_OVERLAP: &str = "t39b mask slot overlap or overflow";
pub const NAME_T39B_RB_CAPACITY: &str = "t39b R-B band capacity exhausted";
pub const NAME_T39B_RS_CAPACITY: &str = "t39b R-S band capacity exhausted";
pub const NAME_T39B_N3_RG_RECLAIM_V3: &str = "t39b layer-15 V3 plan must not reclaim N3_RG band";
pub const NAME_T39B_DUPLICATE_MASK_READER: &str = "t39b ZM-7 duplicate mask reader";
pub const NAME_T39B_UNCONSUMED_MASK_CELL: &str = "t39b ZM-7 unconsumed mask cell";
pub const NAME_T39B_UNEXPECTED_MASK_CELL: &str = "t39b ZM-7 unexpected mask cell read";
pub const NAME_T39B_INVALID_CLAIM_CELL: &str = "t39b ZM-7 malformed mask cell term";
pub const NAME_T39B_LIVE_ENDS: &str = "t39b live ExpLs/TabExp band reaches past the planned end";

// TOY-geometry R-B band boundaries (ExpLs lb 11, hb 7): `T39bPlanEnds::toy` only.
pub const RB_PORT_FULL_X7_END_RECORD: u64 =
    PORT_RB_FRAMES_RECORD_MAX + P13_FULL_ROUNDS_1X4096 + X7_FRAMES_PER_LAYER; // 3,516
pub const RB_GAP0_START: u64 = RB_PORT_FULL_X7_END_RECORD; // 3,516
pub const RB_GAP0_END: u64 = PORT_FULL_X7_RB_FRAME_CAP; // 4,800 (1,284 frames)
pub const RB_GAP1_START: u64 = EXP_LS_RB_FRAME_BASE + EXP_LS_RB_FRAMES_RECORD; // 7,574
pub const RB_GAP1_END: u64 = EXP_LS_RB_FRAME_LIMIT; // 8,192 (618 frames)
pub const RB_GAP2_START: u64 = E3_RB_FRAME_BASE + E3_AND_TAB_RB_FRAMES_RECORD; // 10,795
pub const RB_GAP2_BASE_END: u64 = N3_RG_RB_FRAME_FIRST; // 12,117 (1,322 frames)
pub const RB_GAP2_RECLAIMED_END: u64 = N3_OPTA_RB_FRAME_FIRST; // 12,253 (1,458 frames)

/// Total free `R-B` frames across Gaps 0/1/2 + reclaimed `N3_RG`: `1,284 + 618 + 1,458 = 3,360`.
pub const RB_FREE_TOTAL_RECLAIMED: u64 =
    (RB_GAP0_END - RB_GAP0_START) + (RB_GAP1_END - RB_GAP1_START) + (RB_GAP2_RECLAIMED_END - RB_GAP2_START);
/// Total free `R-B` frames strictly preserving `N3_RG`: `1,284 + 618 + 1,322 = 3,224`.
pub const RB_FREE_TOTAL_BASE: u64 =
    (RB_GAP0_END - RB_GAP0_START) + (RB_GAP1_END - RB_GAP1_START) + (RB_GAP2_BASE_END - RB_GAP2_START);

/// TOY-geometry free `R-S` tail `[9,934 .. 16,354)`: `6,420` groups.
pub const RS_T39B_BASE_RECORD: u32 = EXP_LS_RS_BASE + EXP_LS_RS_GROUPS_RECORD; // 9,934
pub const RS_T39B_LIMIT_RECORD: u32 = E5_FOLD_RS_GROUP as u32; // 16,354
pub const RS_FREE_TAIL_RECORD: u32 = RS_T39B_LIMIT_RECORD - RS_T39B_BASE_RECORD; // 6,420

// Live `1x4096x16` ends (`ExpCfg::attention`: lb 25, hb 19; E-a'): `T39bPlanEnds::live`.
pub const RB_GAP1_START_LIVE: u64 = EXP_LS_RB_FRAME_BASE + EXP_LS_RB_FRAMES_LIVE; // 7,995
pub const RB_GAP2_START_LIVE: u64 = E3_RB_FRAME_BASE + E3_AND_TAB_RB_FRAMES_LIVE; // 10,809
pub const RS_T39B_BASE_LIVE: u32 = EXP_LS_RS_BASE + EXP_LS_RS_GROUPS_LIVE; // 10,038
/// Free `R-B` frames past the live ends with `N3_RG` kept: `1,284 + 197 + 1,308 = 2,789`.
pub const RB_FREE_TOTAL_LIVE: u64 =
    (RB_GAP0_END - RB_GAP0_START) + (EXP_LS_RB_FRAME_LIMIT - RB_GAP1_START_LIVE) + (RB_GAP2_BASE_END - RB_GAP2_START_LIVE);
/// Free `R-S` groups past the live ExpLs end: `16,354 - 10,038 = 6,316`.
pub const RS_FREE_TAIL_LIVE: u32 = RS_T39B_LIMIT_RECORD - RS_T39B_BASE_LIVE;

/// Frame address of the first `R-S` Block32 (`R-S` groups `8 (f - 12,288) ..+ 8`): an address
/// `f` maps to cell `B + 32 f` in `R-B` (`f < 12,288`) and in `R-S` alike (`R_S_START = 32 x 12,288`).
pub const RS_BLOCK32_FRAME_BASE: u64 = R_B_MAX_FRAMES;
/// `R-S` groups of 1 Block32 (1 round frame of 32 cells).
pub const RS_BLOCK32_GROUPS: u32 = (ROUND_FRAME / 4) as u32;
/// Exclusive upper bound on T39b frame addresses: `12,288 + 16,384 / 8 = 14,336`.
pub const T39B_FRAME_ADDR_LIMIT: u64 = RS_BLOCK32_FRAME_BASE + R_S_GROUPS / RS_BLOCK32_GROUPS as u64;

/// The mask cell id of frame address `f`: an `R-B` frame or the `R-S` Block32 at `q0`.
pub const fn frame_cell(f: u64) -> MaskCellId {
    if f < RS_BLOCK32_FRAME_BASE {
        MaskCellId::RbFrame(f)
    } else {
        MaskCellId::RsBlock(((f - RS_BLOCK32_FRAME_BASE) * RS_BLOCK32_GROUPS as u64) as u32)
    }
}

// Record T39b group depths and table depths (`1x4096x16`).
pub const RP_G18_DEPTH: usize = 27;
pub const RP_G23_DEPTH: usize = 28;
pub const RP_G25A_DEPTH: usize = 27;
pub const RP_G25B_DEPTH: usize = 28;
pub const RP_GN3_DEPTH: usize = 16;
/// `0xF7` Step B `G_N3` witness depth (`12 + ceil(log2(85)) = 19`; 128 slots for 85 range trees).
pub const RP_GN3_DEPTH_V7_STEP_B: usize = 19;
/// `0xF7` Step C `G_N3` witness depth (`12 + ceil(log2(170)) = 20`; 256 slots for 170 range trees).
pub const RP_GN3_DEPTH_V7_STEP_C: usize = 20;

/// `G_N3` witness depth at statement byte `stmt` (`20` at `0xF7` Step C, `16` at `0xF6`).
pub const fn rp_gn3_depth_at(stmt: u8) -> usize {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        RP_GN3_DEPTH_V7_STEP_C
    } else {
        RP_GN3_DEPTH
    }
}
/// Total `R-S` groups reserved below `E5_FOLD_RS_GROUP` (`16,354`) on every layer at `0xF7` Step C:
/// `[15,856..16,354)` = `498` groups (`280` Site-1 Block32 + `1` pad + `109` Site-1 scalars + `108` Site-0 scalars).
pub const N3_V7_RS_RESERVE_GROUPS: u32 = (E5_FOLD_RS_GROUP - N3_V7_RS_FLOOR) as u32;
pub const RP_TABLE_DEPTH: usize = 25;
pub const CP8_WIT_DEPTH: usize = 26;
pub const CP8_TABLE_DEPTH: usize = 8;
pub const CP16_WIT_DEPTH: usize = 26;
pub const CP16_TABLE_DEPTH: usize = 16;

// Record S3 R-B frame counts (`18 + 23 + 25 + 25 = 91`).
pub const S3_RLD18_FRAMES: u64 = 18;
pub const S3_RLD23_FRAMES: u64 = 23;
pub const S3_GATE_FRAMES: u64 = 25;
pub const S3_B1_FRAMES: u64 = 25;
pub const S3_TOTAL_FRAMES: u64 = S3_RLD18_FRAMES + S3_RLD23_FRAMES + S3_GATE_FRAMES + S3_B1_FRAMES;

// Record S3 raised atom R-S group counts.
pub const S3_RLD18_CAST_ATOMS: u32 = 48 * 3; // 144
/// Canonical RLD18 requant atoms `[sg, mlo, mhi, z, u, c]`.
pub const S3_RLD18_REQ_ATOMS: u32 = 32 * 6; // 192
pub const S3_RLD23_ATOMS: u32 = 5 * 3; // 15
pub const S3_GATE_ATOMS: u32 = 3; // 3
/// Unified B1 atoms `[OH,w,L,H,sig,v,t,l0,l1,l2,ph,pl]`.
pub const S3_B1_ATOMS: u32 = 12; // 12
pub const F1_WO_RS_GROUPS_RECORD: u32 = (HEADS_RECORD * WO_HEAD_FINALS) as u32; // 96
pub const SINK_G_RB_FRAMES: u64 = SINK_G_ROUNDS as u64; // 16
pub const SINK_G_NEW_RS_GROUPS: u32 = 1; // 1 (m_y; m_G stays at N3_MG_LAYER15_RS_GROUP = 16,383)

/// `S4-01`: Layer `l` `R-S` (oracle 1) groups for `m_{X3, m_c}` (`m_at -> X7 BF16 IP DS`, strict
/// 1 reader, `TieKind::Scalar`): `+1` group on EVERY layer. The allocation is the LAST of the
/// plan, after `RP`, so no group of `S3`, `F-1`, `SinkG` or `RP` moves.
pub const Q_S401_MAT_RS_GROUPS_PER_LAYER: u32 = 1;
/// `S4-05`: Layer 15 `R-S` group for `m_{x, O_15}` (`HeadXHand -> L15 X7 BF16 IP DS`, strict 1
/// reader): `+1` group on layer 15 only (`has_head_x_l15`). It follows `Q_S401_MAT_RS`.
pub const Q_HEAD_X_L15_GROUPS: u32 = 1;

pub const S4_RS_RELOCATED_TO_OEND_PER_LAYER: u32 = 10;

pub const Q_S401_MAT_RS_L0_14: u32 = 11_401;

pub const Q_S401_MAT_RS_L15: u32 = 11_470;

pub const Q_HEAD_X_L15: u32 = 11_471;

pub const Q_S401_MAT_RS_V7: u32 = 11_487;
/// Backward-compatible alias for [`Q_S401_MAT_RS_V7`] on layer 15 at `0xF7` Step C (`11,487`).
pub const Q_S401_MAT_RS_L15_V7: u32 = Q_S401_MAT_RS_V7;

pub const Q_HEAD_X_L15_V7: u32 = 11_488;
/// CP8 round frames (`pair_rb_frames(&[26], 8)`), all in the `R-S` Block32 band (E-a').
pub const CP8_BLOCK32_FRAMES: u64 = 391;

pub const RLD23_CAST_N1_WIDE: usize = 0;
pub const RLD23_CAST_NORMED: usize = 1;
pub const RLD23_CAST_X2: usize = 2;
pub const RLD23_CAST_MLP_OUT: usize = 3;
pub const RLD23_CAST_X3: usize = 4;
pub const RLD18_CAST_Q0: usize = 0;
pub const RLD18_CAST_K0: usize = 32;
pub const RLD18_CAST_V0: usize = 40;
/// Net `R-S` groups of the layers `0..=14` record plan after `S4-01` and `S4-04`: `1,363 + 1 - 10 = 1,354`.
pub const RS_NET_L0_14_RECORD: u32 = 1_354;
/// Net `R-S` groups of the layer 15 record plan (`R-RANGE-U`) after `S4-01`, `S4-04`, `S4-05`:
/// `1,432 + 1 + 1 - 10 = 1,424`.
pub const RS_NET_L15_RECORD: u32 = 1_424;

/// `q` of `Q_S401_MAT_RS` on `layer` (`0..16`) of the record plan.
pub const fn q_s401_mat_rs(layer: usize) -> u32 {
    if layer == 15 { Q_S401_MAT_RS_L15 } else { Q_S401_MAT_RS_L0_14 }
}

/// Statement-dispatched `q` of `Q_S401_MAT_RS` on `layer` (`0..16`): uniform `11,487` across all
/// layers at `0xF7` Step C; `11,401` (L0..14) / `11,470` (L15) at `0xF6`.
pub const fn q_s401_mat_rs_at(stmt: u8, layer: usize) -> u32 {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        Q_S401_MAT_RS_V7
    } else {
        q_s401_mat_rs(layer)
    }
}

/// Statement-dispatched `q` of `Q_HEAD_X_L15` (layer 15 only): `11,488` at `0xF7`, `11,471` at `0xF6`.
pub const fn q_head_x_l15_at(stmt: u8) -> u32 {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        Q_HEAD_X_L15_V7
    } else {
        Q_HEAD_X_L15
    }
}

/// Exact `R-B` frames of a W6-form masked pair with witness depths `wit_depths` and table depth `tab_depth`.
pub const fn pair_rb_frames(wit_depths: &[usize], tab_depth: usize) -> u64 {
    let g = wit_depths.len();
    let mut frames: u64 = 2 + if g > 0 { (g - 1) as u64 } else { 0 };
    let mut i = 0;
    while i < g {
        let d = wit_depths[i] as u64;
        frames += d * (d + 1) / 2;
        i += 1;
    }
    let t = tab_depth as u64;
    frames += 2 + t * (t + 1) / 2;
    frames
}

/// Exact `R-S` scalar groups of a W6-form masked pair with witness depths `wit_depths` and table depth `tab_depth`.
pub const fn pair_rs_groups(wit_depths: &[usize], tab_depth: usize) -> u32 {
    let g = wit_depths.len();
    let mut sum_d: u32 = 0;
    let mut i = 0;
    while i < g {
        sum_d += wit_depths[i] as u32;
        i += 1;
    }
    let splits = if g > 0 { (g - 1) as u32 } else { 0 };
    3 + 6 + 4 * splits + 4 * sum_d + 6 + 4 * (tab_depth as u32)
}

// Compile-time invariants proving zero overlap with every existing mask_slot / exp_d29 / n3_oend_c1b band
// and zero growth in log_n = 31.
const _: () = {
    assert!(MAIN15_LOG_N_RECORD == 31);
    assert!(R_B_CELLS + R_S_CELLS + R_F_CELLS + R_C_CELLS == LAYER_SLOT_CELLS);
    assert!(R_B_MAX_FRAMES == 12_288);
    assert!(R_S_GROUPS == 16_384);
    assert!(RS_GROUPS == 16_384);

    // Exact K-FRAME R-B gap layout.
    assert!(RB_GAP0_START == 3_516);
    assert!(RB_GAP0_END == 4_800);
    assert!(RB_GAP0_END - RB_GAP0_START == 1_284);
    assert!(RB_GAP1_START == 7_574);
    assert!(RB_GAP1_END == 8_192);
    assert!(RB_GAP1_END - RB_GAP1_START == 618);
    assert!(RB_GAP2_START == 10_795);
    assert!(RB_GAP2_BASE_END == 12_117);
    assert!(RB_GAP2_BASE_END - RB_GAP2_START == 1_322);
    assert!(RB_GAP2_RECLAIMED_END == 12_253);
    assert!(RB_GAP2_RECLAIMED_END - RB_GAP2_BASE_END == N3_RG_RB_FRAMES);
    assert!(RB_GAP2_RECLAIMED_END - RB_GAP2_START == 1_458);
    assert!(RB_FREE_TOTAL_BASE == 3_224);
    assert!(RB_FREE_TOTAL_RECLAIMED == 3_360);

    // Strict ordering and disjointness of all occupied R-B bands.
    assert!(PORT_RB_FRAMES_RECORD_MAX + P13_FULL_ROUNDS_1X4096 + X7_FRAMES_PER_LAYER <= EXP_LS_RB_FRAME_BASE);
    assert!(EXP_LS_RB_FRAME_BASE + EXP_LS_RB_FRAMES_RECORD <= E3_RB_FRAME_BASE);
    assert!(E3_RB_FRAME_BASE + E3_AND_TAB_RB_FRAMES_RECORD <= N3_RG_RB_FRAME_FIRST);
    assert!(N3_RG_RB_FRAME_FIRST + N3_RG_RB_FRAMES == N3_OPTA_RB_FRAME_FIRST);
    assert!(N3_OPTA_RB_FRAME_FIRST + 35 == R_B_MAX_FRAMES);

    // Exact free R-S tail [9,934 .. 16,354) = 6,420, disjoint from all existing R-S bands.
    assert!(Q0_MODEL + PADS_PER_LAYER as u32 <= E3_ATOM_BAND_BASE);
    assert!(E3_ATOM_BAND_BASE + (HEADS_RECORD * MAX_E3_BLOCKS * 6) as u32 <= EXP_LS_RS_BASE);
    assert!(RS_T39B_BASE_RECORD == 9_934);
    assert!(RS_T39B_LIMIT_RECORD == 16_354);
    assert!(RS_FREE_TAIL_RECORD == 6_420);
    assert!(E5_FOLD_RS_GROUP + 1 == N3_RG_ROOT_RS_GROUP);
    assert!(N3_RG_ROOT_RS_GROUP + 1 == N3_OPTA_RS_GROUP_FIRST);
    assert!(N3_MG_LAYER15_RS_GROUP == R_S_GROUPS - 1);

    // Exact record T39b R-B totals fit with wide margin.
    let rp_l0_rb = pair_rb_frames(&[RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH], RP_TABLE_DEPTH);
    let rp_l15_rb = pair_rb_frames(
        &[RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH, RP_GN3_DEPTH],
        RP_TABLE_DEPTH,
    );
    let cp8_rb = pair_rb_frames(&[CP8_WIT_DEPTH], CP8_TABLE_DEPTH);
    let cp16_rb = pair_rb_frames(&[CP16_WIT_DEPTH], CP16_TABLE_DEPTH);
    assert!(rp_l0_rb == 1_900);
    assert!(rp_l15_rb == 2_037);
    assert!(cp8_rb == 391);
    assert!(cp16_rb == 491);
    assert!(S3_TOTAL_FRAMES == 91);
    assert!(rp_l0_rb + cp8_rb + cp16_rb + S3_TOTAL_FRAMES == 2_873);
    assert!(rp_l0_rb + cp8_rb + cp16_rb + S3_TOTAL_FRAMES + SINK_G_RB_FRAMES == 2_889);
    assert!(rp_l15_rb + cp8_rb + cp16_rb + S3_TOTAL_FRAMES == 3_010);
    assert!(rp_l15_rb + cp8_rb + cp16_rb + S3_TOTAL_FRAMES + SINK_G_RB_FRAMES == 3_026);
    assert!(3_026 < RB_FREE_TOTAL_BASE);
    assert!(3_026 < RB_FREE_TOTAL_RECLAIMED);
    // E-a' live ends: CP8 leaves R-B, so L0..14 2,482 and L15 2,635 fit 2,789 with N3_RG kept.
    assert!(cp8_rb == CP8_BLOCK32_FRAMES);
    assert!(RB_GAP1_START_LIVE == 7_995 && RB_GAP2_START_LIVE == 10_809 && RS_T39B_BASE_LIVE == 10_038);
    assert!(RB_FREE_TOTAL_LIVE == 2_789 && RS_FREE_TAIL_LIVE == 6_316);
    assert!(rp_l0_rb + cp16_rb + S3_TOTAL_FRAMES == 2_482);
    assert!(rp_l15_rb + cp16_rb + S3_TOTAL_FRAMES + SINK_G_RB_FRAMES == 2_635);
    assert!(2_635 < RB_FREE_TOTAL_LIVE);
    assert!(T39B_FRAME_ADDR_LIMIT == 14_336 && RS_BLOCK32_GROUPS == 8);
    assert!(R_S_START == R_B_START + ROUND_FRAME * RS_BLOCK32_FRAME_BASE);
    assert!(Q_DOWN == 417);
    assert!(Q_DOWN + N_HOMES_FULL as u32 == 500);

    // Exact record T39b R-S totals fit inside the 6,420 contiguous free tail.
    let rp_l0_rs = pair_rs_groups(&[RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH], RP_TABLE_DEPTH);
    let rp_l15_rs = pair_rs_groups(
        &[RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH, RP_GN3_DEPTH],
        RP_TABLE_DEPTH,
    );
    let cp8_rs = pair_rs_groups(&[CP8_WIT_DEPTH], CP8_TABLE_DEPTH);
    let cp16_rs = pair_rs_groups(&[CP16_WIT_DEPTH], CP16_TABLE_DEPTH);
    let s3_rs = S3_RLD18_CAST_ATOMS
        + S3_RLD18_REQ_ATOMS
        + S3_RLD23_ATOMS
        + S3_GATE_ATOMS
        + S3_B1_ATOMS;
    assert!(rp_l0_rs == 567);
    assert!(rp_l15_rs == 635);
    assert!(cp8_rs == 151);
    assert!(cp16_rs == 183);
    assert!(s3_rs == 366);
    assert!(rp_l0_rs + cp8_rs + cp16_rs + s3_rs == 1_267);
    assert!(rp_l0_rs + cp8_rs + cp16_rs + s3_rs + F1_WO_RS_GROUPS_RECORD == 1_363);
    assert!(
        rp_l0_rs
            + cp8_rs
            + cp16_rs
            + s3_rs
            + F1_WO_RS_GROUPS_RECORD
            + SINK_G_NEW_RS_GROUPS
            == 1_364
    );
    assert!(rp_l15_rs + cp8_rs + cp16_rs + s3_rs + F1_WO_RS_GROUPS_RECORD + SINK_G_NEW_RS_GROUPS == 1_432);
    assert!(1_432 < RS_FREE_TAIL_RECORD);

    // S4_W0: S4-01 (+1 per layer), S4-05 (+1 on L15), S4-04 (-10 per layer): net 1,354 and 1,424.
    assert!(RS_NET_L0_14_RECORD == 1_363 + Q_S401_MAT_RS_GROUPS_PER_LAYER - S4_RS_RELOCATED_TO_OEND_PER_LAYER);
    assert!(
        RS_NET_L15_RECORD
            == 1_432 + Q_S401_MAT_RS_GROUPS_PER_LAYER + Q_HEAD_X_L15_GROUPS - S4_RS_RELOCATED_TO_OEND_PER_LAYER
    );
    assert!(RS_NET_L0_14_RECORD == 1_354 && RS_NET_L15_RECORD == 1_424);
    assert!(RS_NET_L15_RECORD <= RS_FREE_TAIL_RECORD);

    assert!(Q_S401_MAT_RS_L0_14 == RS_T39B_BASE_LIVE + 1_363);
    assert!(Q_S401_MAT_RS_L15 == RS_T39B_BASE_LIVE + 1_432);
    assert!(Q_HEAD_X_L15 == Q_S401_MAT_RS_L15 + 1);
    assert!(Q_HEAD_X_L15 < RS_T39B_LIMIT_RECORD);
    // Block32 band last in R-S: L15 scalars end 11,472 (8-aligned), + 3,128 = 14,600 <= 16,354.
    assert!(Q_HEAD_X_L15 + 1 + (CP8_BLOCK32_FRAMES as u32) * RS_BLOCK32_GROUPS <= RS_T39B_LIMIT_RECORD);

    // 0xF7 Step C (CC-39a all 16 layers): RP_GN3_DEPTH = 20, 2x SinkG, 498 R-S reserved at [15_856..16_354).
    let rp_v7_rb = pair_rb_frames(
        &[RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH, RP_GN3_DEPTH_V7_STEP_C],
        RP_TABLE_DEPTH,
    );
    let rp_v7_rs = pair_rs_groups(
        &[RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH, RP_GN3_DEPTH_V7_STEP_C],
        RP_TABLE_DEPTH,
    );
    assert!(rp_v7_rb == 2_111);
    assert!(rp_v7_rb + cp16_rb + S3_TOTAL_FRAMES + 2 * SINK_G_RB_FRAMES == 2_725);
    assert!(2_725 <= RB_FREE_TOTAL_LIVE);
    assert!(RB_FREE_TOTAL_LIVE - 2_725 == 64);
    assert!(rp_v7_rs == 651);
    assert!(rp_v7_rs + cp8_rs + cp16_rs + s3_rs + F1_WO_RS_GROUPS_RECORD + 2 * SINK_G_NEW_RS_GROUPS == 1_449);
    assert!(Q_S401_MAT_RS_V7 == RS_T39B_BASE_LIVE + 1_449);
    assert!(Q_S401_MAT_RS_V7 == 11_487);
    assert!(Q_HEAD_X_L15_V7 == Q_S401_MAT_RS_V7 + 1);
    assert!(Q_HEAD_X_L15_V7 == 11_488);
    assert!(N3_V2_SITE0_RS_FIRST == 16_246);
    assert!(N3_V7_RS_FLOOR == 15_856);
    assert!(N3_MG_X2_RS_GROUP == 16_137);
    assert!(N3_V7_RS_RESERVE_GROUPS == 498);
    assert!(RS_T39B_LIMIT_RECORD - N3_V7_RS_RESERVE_GROUPS == N3_V7_RS_FLOOR as u32);
    assert!(RS_T39B_LIMIT_RECORD - N3_V2_SITE0_RS_COUNT as u32 == N3_V2_SITE0_RS_FIRST as u32);
    // L0..14 CP8 Block32: [11_488..14_616) <= 15_856 (+1_240 spare).
    let v7_l0_end = Q_S401_MAT_RS_V7 + 1;
    let v7_l0_q0 = ((v7_l0_end + RS_BLOCK32_GROUPS - 1) / RS_BLOCK32_GROUPS) * RS_BLOCK32_GROUPS;
    assert!(v7_l0_q0 == 11_488);
    assert!(v7_l0_q0 + (CP8_BLOCK32_FRAMES as u32) * RS_BLOCK32_GROUPS == 14_616);
    assert!(14_616 <= N3_V7_RS_FLOOR as u32);
    // L15 CP8 Block32: [11_496..14_624) <= 15_856 (+1_232 spare).
    let v7_l15_end = Q_HEAD_X_L15_V7 + 1;
    let v7_l15_q0 = ((v7_l15_end + RS_BLOCK32_GROUPS - 1) / RS_BLOCK32_GROUPS) * RS_BLOCK32_GROUPS;
    assert!(v7_l15_q0 == 11_496);
    assert!(v7_l15_q0 + (CP8_BLOCK32_FRAMES as u32) * RS_BLOCK32_GROUPS == 14_624);
    assert!(14_624 <= N3_V7_RS_FLOOR as u32);
};

/// N3 range route selected by the layer plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum N3RangeMode {

    V3,
    /// Legacy `R-RANGE-U`: join the 15 N3 trees to RP.
    U,
}

/// Parameterized layer / layer-15 toggle set for `P-T39B-U`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T39bPlanConfig {
    /// True on layers carrying the 3 Den trees packed into 2 slots of G18.
    /// RLD18 always reserves all 32 heads' canonical `[u,c]` atoms.
    pub has_den: bool,
    /// True when Mode T's range trees (`G_N3`) join RP (`0xF6` L15; `0xF7` all layers).
    pub has_g_n3: bool,
    /// True when F-1 raises `32 x 3 = 96` active `wo` finals (+96 R-S).
    pub close_f1_wo: bool,
    /// Number of `SinkG` instances allocated sequentially in Gap 0 (`0`: none; `1`: `X3` on `0xF6`
    /// L15; `2`: `X3` + `X2` on all layers at `0xF7`, each +16 R-B frames and +1 R-S group `m_y`).
    pub sink_g_count: u8,
    /// True on layer 15 only (`S4-05` `q_head_x_l15`), decoupled from `sink_g_count`.
    pub has_head_x_l15: bool,
    /// Witness depth of `G_N3` when `has_g_n3` is true (`16` at `0xF6`, `20` at `0xF7` Step C, `0` when absent).
    pub g_n3_depth: usize,
    /// `R-S` groups reserved below `E5_FOLD_RS_GROUP` (`16,354`) for Mode T v2 masks (`0` at `0xF6`, `498` at `0xF7` Step C).
    pub n3_v2_rs_reserve: u32,
}

impl T39bPlanConfig {
    /// Convenience check for at least one `SinkG` instance (`self.sink_g_count > 0`).
    pub const fn has_sink_g_ip(self) -> bool {
        self.sink_g_count > 0
    }

    pub const fn record() -> Self {
        Self::layer_15_with_g_n3()
    }

    /// Standard production configuration for layers 0..=14 at `0xF6`.
    pub const fn layer_0_14() -> Self {
        Self {
            has_den: true,
            has_g_n3: false,
            close_f1_wo: true,
            sink_g_count: 0,
            has_head_x_l15: false,
            g_n3_depth: 0,
            n3_v2_rs_reserve: 0,
        }
    }

    /// Standard layer-15 configuration. `N3RangeMode::V3` keeps `G_N3` out of RP.
    pub const fn layer_15() -> Self {
        Self {
            has_den: true,
            has_g_n3: false,
            close_f1_wo: true,
            sink_g_count: 1,
            has_head_x_l15: true,
            g_n3_depth: 0,
            n3_v2_rs_reserve: 0,
        }
    }

    /// Explicit `R-RANGE-U` opt-in pending the separate D-B ruling.
    pub const fn layer_15_with_g_n3() -> Self {
        Self {
            has_den: true,
            has_g_n3: true,
            close_f1_wo: true,
            sink_g_count: 1,
            has_head_x_l15: true,
            g_n3_depth: RP_GN3_DEPTH,
            n3_v2_rs_reserve: 0,
        }
    }

    /// Configuration for layers `0..=14` at `0xF7` Step C (CC-39a all-33-site): `G_N3` at depth 20
    /// (170 trees = 85 `X3` + 85 `X2`), 2 `SinkG` instances (`X3` + `X2`), no `q_head_x_l15`,
    /// and 498 `R-S` groups reserved below `E5_FOLD_RS_GROUP` (`[15_856..16_354)`).
    pub const fn layer_0_14_v7() -> Self {
        Self {
            has_den: true,
            has_g_n3: true,
            close_f1_wo: true,
            sink_g_count: 2,
            has_head_x_l15: false,
            g_n3_depth: RP_GN3_DEPTH_V7_STEP_C,
            n3_v2_rs_reserve: N3_V7_RS_RESERVE_GROUPS,
        }
    }

    /// Layer-15 configuration for `0xF7` Step C (CC-39a all-33-site): `G_N3` at depth 20
    /// (170 trees = 85 `X3` + 85 `X2`), 2 `SinkG` instances (`X3` + `X2`), `has_head_x_l15 = true`,
    /// and 498 `R-S` groups reserved below `E5_FOLD_RS_GROUP` (`[15_856..16_354)`).
    pub const fn layer_15_v7() -> Self {
        Self {
            has_den: true,
            has_g_n3: true,
            close_f1_wo: true,
            sink_g_count: 2,
            has_head_x_l15: true,
            g_n3_depth: RP_GN3_DEPTH_V7_STEP_C,
            n3_v2_rs_reserve: N3_V7_RS_RESERVE_GROUPS,
        }
    }

    /// Statement-dispatched layer configuration for `layer` in `0..layers`:
    /// - `0xF6`: `record()` on layer `layers - 1`, `layer_0_14()` on `0..layers - 1`;
    /// - `0xF7`: `layer_15_v7()` on layer `layers - 1`, `layer_0_14_v7()` on `0..layers - 1`.
    pub const fn for_layer_at(stmt: u8, layer: usize, layers: usize) -> Self {
        let last = layers > 0 && layer + 1 == layers;
        if zkml_verifier::fasr_next::is_v7zk(stmt) {
            if last {
                Self::layer_15_v7()
            } else {
                Self::layer_0_14_v7()
            }
        } else if last {
            Self::record()
        } else {
            Self::layer_0_14()
        }
    }

    pub const fn n3_range_mode(self) -> N3RangeMode {
        if self.has_g_n3 {
            N3RangeMode::U
        } else {
            N3RangeMode::V3
        }
    }
}

/// Live end markers of existing layer mask bands (supplied from the caller's live plan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T39bPlanEnds {
    /// First free R-B frame after `port + P13 FULL + X7 DS` (record: `3,516`).
    pub port_full_x7_rb_end: u64,
    /// First free R-B frame after `W6 ExpLs` (record: `7,574`).
    pub exp_ls_rb_end: u64,
    /// First free R-B frame after `E3 + TabExp` (record: `10,795`).
    pub e3_tab_rb_end: u64,

    pub reclaim_n3_rg: bool,
    /// First free R-S group after `W6 ExpLs` (record: `9,934`).
    pub exp_ls_rs_end: u32,
    /// Exclusive upper bound on T39b R-S groups (record: `E5_FOLD_RS_GROUP = 16,354`).
    pub rs_limit: u32,
}

impl T39bPlanEnds {
    /// The record ends of `1x4096x16` at exact `0xF6`: the live ends (E-a').
    pub const fn record() -> Self {
        Self::live()
    }

    /// Live ends of `ExpCfg::attention` (lb 25, hb 19, 32 heads): ExpLs `R-B` 7,995, E3 + TabExp
    /// 10,809, ExpLs `R-S` 10,038; `N3_RG` kept. [`T39bLayerPlan::check_live_ends`] refuses a layer
    /// whose ExpLs or TabExp band reaches past them.
    pub const fn live() -> Self {
        Self {
            port_full_x7_rb_end: RB_GAP0_START,
            exp_ls_rb_end: RB_GAP1_START_LIVE,
            e3_tab_rb_end: RB_GAP2_START_LIVE,
            reclaim_n3_rg: false,
            exp_ls_rs_end: RS_T39B_BASE_LIVE,
            rs_limit: RS_T39B_LIMIT_RECORD,
        }
    }

    /// Live ends for all layers at `0xF7` Step C (CC-39a): reserves `[15_856..16_354)` (`498` `R-S`
    /// groups) below `E5_FOLD_RS_GROUP` for Mode T v2 Site 0 + Site 1 (`N3_V7_RS_FLOOR = 15_856`).
    pub const fn live_v7() -> Self {
        Self {
            port_full_x7_rb_end: RB_GAP0_START,
            exp_ls_rb_end: RB_GAP1_START_LIVE,
            e3_tab_rb_end: RB_GAP2_START_LIVE,
            reclaim_n3_rg: false,
            exp_ls_rs_end: RS_T39B_BASE_LIVE,
            rs_limit: N3_V7_RS_FLOOR as u32,
        }
    }

    /// Alias of [`Self::live_v7`] for backward compatibility with Step B callers.
    pub const fn live_v7_l15() -> Self {
        Self::live_v7()
    }

    /// Statement-dispatched live ends (`live_v7()` at `0xF7`, `record()` at `0xF6`).
    pub const fn for_stmt(stmt: u8) -> Self {
        if zkml_verifier::fasr_next::is_v7zk(stmt) {
            Self::live_v7()
        } else {
            Self::record()
        }
    }

    /// TOY ends (ExpLs lb 11, hb 7; the f558 fault): tests only, never a live plan.
    pub const fn toy() -> Self {
        Self {
            port_full_x7_rb_end: RB_GAP0_START,
            exp_ls_rb_end: RB_GAP1_START,
            e3_tab_rb_end: RB_GAP2_START,
            reclaim_n3_rg: false,
            exp_ls_rs_end: RS_T39B_BASE_RECORD,
            rs_limit: RS_T39B_LIMIT_RECORD,
        }
    }
}

/// Half-open `R-B` frame band `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RbRange {
    pub start: u64,
    pub end: u64,
}

impl RbRange {
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    pub const fn overlaps(self, other: Self) -> bool {
        !self.is_empty() && !other.is_empty() && self.start < other.end && other.start < self.end
    }
}

/// Half-open `R-S` scalar group band `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RsRange {
    pub start: u32,
    pub end: u32,
}

impl RsRange {
    pub const fn len(self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    pub const fn overlaps(self, other: Self) -> bool {
        !self.is_empty() && !other.is_empty() && self.start < other.end && other.start < self.end
    }
}

/// Named refusal for slot planning, disjointness checks, and `ZM-7` accounting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum T39bPlanError {
    SlotOverlap(String),
    RbCapacity { need: u64, avail: u64 },
    RsCapacity { need: u32, avail: u32 },
    N3RgReclaimInV3,
    LiveEnds(String),
    DuplicateMaskReader { cell: MaskCellId, expected: usize, actual: usize },
    UnconsumedMaskCell { cell: MaskCellId, expected: usize, actual: usize },
    UnexpectedMaskCell { cell: MaskCellId },
    InvalidClaimCell(String),
}

impl T39bPlanError {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::SlotOverlap(_) => NAME_T39B_SLOT_OVERLAP,
            Self::RbCapacity { .. } => NAME_T39B_RB_CAPACITY,
            Self::RsCapacity { .. } => NAME_T39B_RS_CAPACITY,
            Self::N3RgReclaimInV3 => NAME_T39B_N3_RG_RECLAIM_V3,
            Self::LiveEnds(_) => NAME_T39B_LIVE_ENDS,
            Self::DuplicateMaskReader { .. } => NAME_T39B_DUPLICATE_MASK_READER,
            Self::UnconsumedMaskCell { .. } => NAME_T39B_UNCONSUMED_MASK_CELL,
            Self::UnexpectedMaskCell { .. } => NAME_T39B_UNEXPECTED_MASK_CELL,
            Self::InvalidClaimCell(_) => NAME_T39B_INVALID_CLAIM_CELL,
        }
    }
}

impl core::fmt::Display for T39bPlanError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SlotOverlap(msg) => write!(f, "{}: {msg}", self.name()),
            Self::RbCapacity { need, avail } => write!(f, "{}: need {need}, avail {avail}", self.name()),
            Self::RsCapacity { need, avail } => write!(f, "{}: need {need}, avail {avail}", self.name()),
            Self::N3RgReclaimInV3 => f.write_str(self.name()),
            Self::LiveEnds(msg) => write!(f, "{}: {msg}", self.name()),
            Self::DuplicateMaskReader { cell, expected, actual } => {
                write!(f, "{}: {cell:?} expected {expected}, got {actual}", self.name())
            }
            Self::UnconsumedMaskCell { cell, expected, actual } => {
                write!(f, "{}: {cell:?} expected {expected}, got {actual}", self.name())
            }
            Self::UnexpectedMaskCell { cell } => write!(f, "{}: {cell:?}", self.name()),
            Self::InvalidClaimCell(msg) => write!(f, "{}: {msg}", self.name()),
        }
    }
}

impl std::error::Error for T39bPlanError {}

/// Single mask cell tracked by the `ZM-7` read-count validator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaskCellId {
    /// 32-cell `R-B` round frame index (`0..12,288`).
    RbFrame(u64),
    /// 4-cell `R-S` scalar group index (`0..16,384`).
    RsGroup(u32),

    RsBlock(u32),
}

/// Allocated `R-B` frame starts and `R-S` scalar groups for one W6-form masked LogUp pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedLsPairSlots {
    /// Shared blind scalar `q_c` (read TWICE: `L_blind_c_W` and `L_blind_c_T`, SplitPad).
    pub q_c: u32,
    /// Witness blind denominator scalar `q_dw` (read ONCE).
    pub q_dw: u32,
    /// Table blind denominator scalar `q_dt` (read ONCE).
    pub q_dt: u32,
    pub w_rag_a_rb: u64,
    pub w_rag_b_rb: u64,
    pub w_rag_a_q: [u32; 3],
    pub w_rag_b_q: [u32; 3],
    pub w_split_rb: Vec<u64>,
    pub w_split_q: Vec<[u32; 4]>,
    /// Per witness group `g`, per level `idx in 0..D_g`: starting `R-B` frame of contiguous `idx + 1` frames.
    pub w_group_rb: Vec<Vec<u64>>,
    /// Per witness group `g`, per level `idx in 0..D_g`: 4 child `R-S` scalar groups.
    pub w_group_q: Vec<Vec<[u32; 4]>>,
    pub t_rag_a_rb: u64,
    pub t_rag_b_rb: u64,
    pub t_rag_a_q: [u32; 3],
    pub t_rag_b_q: [u32; 3],
    /// Per table level `idx in 0..T`: starting `R-B` frame of contiguous `idx + 1` frames.
    pub t_deep_rb: Vec<u64>,
    /// Per table level `idx in 0..T`: 4 child `R-S` scalar groups.
    pub t_deep_q: Vec<[u32; 4]>,
}

impl MaskedLsPairSlots {
    /// Total `R-B` frames allocated for this pair.
    pub fn rb_count(&self) -> u64 {
        let mut n = 2 + self.w_split_rb.len() as u64 + 2;
        for grp in &self.w_group_rb {
            let d = grp.len() as u64;
            n += d * (d + 1) / 2;
        }
        let t = self.t_deep_rb.len() as u64;
        n += t * (t + 1) / 2;
        n
    }

    /// Total `R-S` groups allocated for this pair.
    pub fn rs_count(&self) -> u32 {
        let mut sum_d = 0u32;
        for grp in &self.w_group_q {
            sum_d += grp.len() as u32;
        }
        3 + 6 + 4 * (self.w_split_q.len() as u32) + 4 * sum_d + 6 + 4 * (self.t_deep_q.len() as u32)
    }

    /// Move every round frame address by `d` (the CP8 move into the `R-S` Block32 band).
    fn shift_frames(&mut self, d: u64) {
        let mv = |f: &mut u64| *f += d;
        mv(&mut self.w_rag_a_rb);
        mv(&mut self.w_rag_b_rb);
        self.w_split_rb.iter_mut().for_each(mv);
        self.w_group_rb.iter_mut().flatten().for_each(mv);
        mv(&mut self.t_rag_a_rb);
        mv(&mut self.t_rag_b_rb);
        self.t_deep_rb.iter_mut().for_each(mv);
    }

    /// Append all allocated frame-address intervals (one contiguous interval per level) into `out`.
    pub fn push_rb_ranges(&self, out: &mut Vec<RbRange>) {
        out.push(RbRange { start: self.w_rag_a_rb, end: self.w_rag_a_rb + 1 });
        out.push(RbRange { start: self.w_rag_b_rb, end: self.w_rag_b_rb + 1 });
        for &f in &self.w_split_rb {
            out.push(RbRange { start: f, end: f + 1 });
        }
        for grp in &self.w_group_rb {
            for (idx, &f) in grp.iter().enumerate() {
                out.push(RbRange { start: f, end: f + (idx as u64) + 1 });
            }
        }
        out.push(RbRange { start: self.t_rag_a_rb, end: self.t_rag_a_rb + 1 });
        out.push(RbRange { start: self.t_rag_b_rb, end: self.t_rag_b_rb + 1 });
        for (idx, &f) in self.t_deep_rb.iter().enumerate() {
            out.push(RbRange { start: f, end: f + (idx as u64) + 1 });
        }
    }

    /// Insert exact expected `ZM-7` read counts (`q_c = 2`, every other cell `= 1`).
    pub fn insert_expected_reads(&self, map: &mut BTreeMap<MaskCellId, usize>) -> Result<(), T39bPlanError> {
        fn add_rb(
            map: &mut BTreeMap<MaskCellId, usize>,
            start: u64,
            len: u64,
        ) -> Result<(), T39bPlanError> {
            for f in start..(start + len) {
                if map.insert(frame_cell(f), 1).is_some() {
                    return Err(T39bPlanError::SlotOverlap(format!("duplicate R-B frame {f}")));
                }
            }
            Ok(())
        }
        fn add_rs(
            map: &mut BTreeMap<MaskCellId, usize>,
            q: u32,
            count: usize,
        ) -> Result<(), T39bPlanError> {
            if map.insert(MaskCellId::RsGroup(q), count).is_some() {
                return Err(T39bPlanError::SlotOverlap(format!("duplicate R-S group {q}")));
            }
            Ok(())
        }

        // Shared blind scalar q_c has SplitPad read count 2; q_dw and q_dt have count 1.
        add_rs(map, self.q_c, 2)?;
        add_rs(map, self.q_dw, 1)?;
        add_rs(map, self.q_dt, 1)?;

        add_rb(map, self.w_rag_a_rb, 1)?;
        add_rb(map, self.w_rag_b_rb, 1)?;
        for &q in &self.w_rag_a_q {
            add_rs(map, q, 1)?;
        }
        for &q in &self.w_rag_b_q {
            add_rs(map, q, 1)?;
        }
        for (&f, qs) in self.w_split_rb.iter().zip(self.w_split_q.iter()) {
            add_rb(map, f, 1)?;
            for &q in qs {
                add_rs(map, q, 1)?;
            }
        }
        for (grp_rb, grp_q) in self.w_group_rb.iter().zip(self.w_group_q.iter()) {
            for (idx, (&f, qs)) in grp_rb.iter().zip(grp_q.iter()).enumerate() {
                add_rb(map, f, (idx as u64) + 1)?;
                for &q in qs {
                    add_rs(map, q, 1)?;
                }
            }
        }
        add_rb(map, self.t_rag_a_rb, 1)?;
        add_rb(map, self.t_rag_b_rb, 1)?;
        for &q in &self.t_rag_a_q {
            add_rs(map, q, 1)?;
        }
        for &q in &self.t_rag_b_q {
            add_rs(map, q, 1)?;
        }
        for (idx, (&f, qs)) in self.t_deep_rb.iter().zip(self.t_deep_q.iter()).enumerate() {
            add_rb(map, f, (idx as u64) + 1)?;
            for &q in qs {
                add_rs(map, q, 1)?;
            }
        }
        Ok(())
    }
}

/// Allocated `R-B` run and `R-S` raised-atom range for one S3 batched FULL consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RldConsumerSlots {
    pub rb: RbRange,
    pub atom_rs: RsRange,
}

/// Allocated `R-S` groups for F-1 `WoRaisedFinals` (`32 x 3 = 96` groups).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WoFinalsSlots {
    pub n_heads: usize,
    pub rs: RsRange,
}

impl WoFinalsSlots {
    /// The three distinct `R-S` groups `[sg, mlo, mhi]` for head `h`.
    pub fn head_groups(&self, h: usize) -> Option<[u32; WO_HEAD_FINALS]> {
        if h >= self.n_heads {
            return None;
        }
        let base = self.rs.start + (h * WO_HEAD_FINALS) as u32;
        Some([base, base + 1, base + 2])
    }
}

/// Allocated `R-B` frames (`16`) and `R-S` group (`m_y`, plus existing `m_G` at 16,383) for `N3-SINKG-IP-F6`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkGSlots {
    pub rb: RbRange,
    /// Newly allocated `R-S` group for raised `y_g_hat` mask `m_y` inside `[9,934 .. 16,354)`.
    pub q_my: u32,

    pub q_mg: u32,
}

/// Complete per-layer `P-T39B-U` mask slot plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct T39bLayerPlan {
    pub config: T39bPlanConfig,
    pub ends: T39bPlanEnds,
    pub rp: MaskedLsPairSlots,
    pub cp8: MaskedLsPairSlots,
    pub cp16: MaskedLsPairSlots,
    pub rld18: RldConsumerSlots,
    pub rld23: RldConsumerSlots,
    pub gate: RldConsumerSlots,
    pub b1: RldConsumerSlots,
    pub wo_finals: Option<WoFinalsSlots>,
    /// Site 0 (`X3`) `SinkG` slots (`0xF6` L15; `0xF7` all layers): Gap 0 `[4_098..4_114)`, `q_my = 10_834`, `q_mg = 16_383`.
    pub sink_g: Option<SinkGSlots>,
    /// Site 1 (`X2`) `SinkG` slots (`0xF7` all layers; `None` on `0xF6`): Gap 0 `[4_114..4_130)`, `q_my = 10_835`, `q_mg = 16_137`.
    pub sink_g_x2: Option<SinkGSlots>,
    /// `S4-01`: `R-S` group of `m_{X3, m_c}` (1 reader, `Layer l` oracle 1). Every layer.
    pub q_s401_mat_rs: u32,
    /// `S4-05`: `R-S` group of `m_{x, O_15}` (1 reader, layer 15 X7 BF16 IP DS). Layer 15 only.
    pub q_head_x_l15: Option<u32>,
    /// E-a': the `R-S` Block32 band of the 391 CP8 round frames (8 groups per frame, after every
    /// T39b scalar group, `start % 8 == 0`). The CP8 frame addresses are `12,288 + q0 / 8`.
    pub cp8_block: RsRange,
    /// Total `R-B` frames actually allocated by T39b (CP8 Block32 frames not counted).
    pub rb_used: u64,
    /// Alignment slack left at band boundaries (never splitting any level across a band).
    pub rb_boundary_slack: u64,
    /// Total new `R-S` groups allocated inside `[exp_ls_rs_end .. rs_limit)`.
    pub rs_used_new: u32,
    /// Half-open contiguous `R-S` span actually consumed by T39b.
    pub rs_span: RsRange,
}

/// Level-atomic first-fit `R-B` allocator over a list of free bands.
struct RbBandAlloc {
    bands: Vec<RbRange>,
    cursors: Vec<u64>,
    used: u64,
}

impl RbBandAlloc {
    fn new(bands: Vec<RbRange>) -> Self {
        let cursors = bands.iter().map(|b| b.start).collect();
        Self { bands, cursors, used: 0 }
    }

    fn alloc_contiguous(&mut self, len: u64) -> Result<u64, T39bPlanError> {
        for (i, band) in self.bands.iter().enumerate() {
            let cur = self.cursors[i];
            if let Some(next) = cur.checked_add(len) {
                if next <= band.end {
                    self.cursors[i] = next;
                    self.used += len;
                    return Ok(cur);
                }
            }
        }
        let avail: u64 = self
            .bands
            .iter()
            .zip(self.cursors.iter())
            .map(|(b, &c)| b.end.saturating_sub(c))
            .sum();
        Err(T39bPlanError::RbCapacity { need: len, avail })
    }

    fn boundary_slack(&self) -> u64 {
        // Slack in bands that were entered and could not fit a later contiguous run.
        let mut slack = 0u64;
        for (i, b) in self.bands.iter().enumerate() {
            if self.cursors[i] > b.start && i + 1 < self.bands.len() && self.cursors[i + 1] > self.bands[i + 1].start {
                slack += b.end - self.cursors[i];
            }
        }
        slack
    }
}

/// Contiguous `R-S` allocator inside `[start .. limit)`.
struct RsBumpAlloc {
    start: u32,
    cur: u32,
    limit: u32,
}

impl RsBumpAlloc {
    fn new(start: u32, limit: u32) -> Result<Self, T39bPlanError> {
        if start > limit || limit > RS_GROUPS {
            return Err(T39bPlanError::SlotOverlap(format!(
                "invalid R-S free band [{start}..{limit}) against RS_GROUPS={RS_GROUPS}"
            )));
        }
        Ok(Self { start, cur: start, limit })
    }

    fn alloc_one(&mut self) -> Result<u32, T39bPlanError> {
        self.alloc_range(1).map(|r| r.start)
    }

    fn alloc_arr<const N: usize>(&mut self) -> Result<[u32; N], T39bPlanError> {
        let r = self.alloc_range(N as u32)?;
        let mut out = [0u32; N];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = r.start + i as u32;
        }
        Ok(out)
    }

    fn alloc_range(&mut self, count: u32) -> Result<RsRange, T39bPlanError> {
        let next = self.cur.checked_add(count).ok_or(T39bPlanError::RsCapacity {
            need: count,
            avail: self.limit.saturating_sub(self.cur),
        })?;
        if next > self.limit {
            return Err(T39bPlanError::RsCapacity {
                need: count,
                avail: self.limit.saturating_sub(self.cur),
            });
        }
        let start = self.cur;
        self.cur = next;
        Ok(RsRange { start, end: next })
    }

    fn used(&self) -> u32 {
        self.cur - self.start
    }

    fn span(&self) -> RsRange {
        RsRange { start: self.start, end: self.cur }
    }
}

/// Allocate one W6-form masked LogUp pair using `rb` (level-atomic) and `rs` (contiguous).
pub fn alloc_pair_slots(
    wit_depths: &[usize],
    tab_depth: usize,
    rb_bands: &mut [RbRange],
    rs_range: &mut RsRange,
) -> Result<MaskedLsPairSlots, T39bPlanError> {
    let mut rb = RbBandAlloc::new(rb_bands.to_vec());
    let mut rs = RsBumpAlloc::new(rs_range.start, rs_range.end)?;
    let slots = alloc_pair_inner(wit_depths, tab_depth, &mut rb, &mut rs)?;
    for (i, b) in rb_bands.iter_mut().enumerate() {
        b.start = rb.cursors[i];
    }
    rs_range.start = rs.cur;
    Ok(slots)
}

fn alloc_pair_inner(
    wit_depths: &[usize],
    tab_depth: usize,
    rb: &mut RbBandAlloc,
    rs: &mut RsBumpAlloc,
) -> Result<MaskedLsPairSlots, T39bPlanError> {
    if wit_depths.is_empty() || tab_depth == 0 {
        return Err(T39bPlanError::SlotOverlap("empty pair witness or table depth".into()));
    }
    let q_c = rs.alloc_one()?;
    let q_dw = rs.alloc_one()?;
    let q_dt = rs.alloc_one()?;
    let w_rag_a_rb = rb.alloc_contiguous(1)?;
    let w_rag_b_rb = rb.alloc_contiguous(1)?;
    let w_rag_a_q = rs.alloc_arr::<3>()?;
    let w_rag_b_q = rs.alloc_arr::<3>()?;

    let mut w_split_rb = Vec::with_capacity(wit_depths.len() - 1);
    let mut w_split_q = Vec::with_capacity(wit_depths.len() - 1);
    for _ in 0..(wit_depths.len() - 1) {
        w_split_rb.push(rb.alloc_contiguous(1)?);
        w_split_q.push(rs.alloc_arr::<4>()?);
    }

    let mut w_group_rb = Vec::with_capacity(wit_depths.len());
    let mut w_group_q = Vec::with_capacity(wit_depths.len());
    for &d in wit_depths {
        if d == 0 {
            return Err(T39bPlanError::SlotOverlap("zero witness group depth".into()));
        }
        let mut grb = Vec::with_capacity(d);
        let mut gq = Vec::with_capacity(d);
        for idx in 0..d {
            grb.push(rb.alloc_contiguous((idx as u64) + 1)?);
            gq.push(rs.alloc_arr::<4>()?);
        }
        w_group_rb.push(grb);
        w_group_q.push(gq);
    }

    let t_rag_a_rb = rb.alloc_contiguous(1)?;
    let t_rag_b_rb = rb.alloc_contiguous(1)?;
    let t_rag_a_q = rs.alloc_arr::<3>()?;
    let t_rag_b_q = rs.alloc_arr::<3>()?;
    let mut t_deep_rb = Vec::with_capacity(tab_depth);
    let mut t_deep_q = Vec::with_capacity(tab_depth);
    for idx in 0..tab_depth {
        t_deep_rb.push(rb.alloc_contiguous((idx as u64) + 1)?);
        t_deep_q.push(rs.alloc_arr::<4>()?);
    }

    Ok(MaskedLsPairSlots {
        q_c,
        q_dw,
        q_dt,
        w_rag_a_rb,
        w_rag_b_rb,
        w_rag_a_q,
        w_rag_b_q,
        w_split_rb,
        w_split_q,
        w_group_rb,
        w_group_q,
        t_rag_a_rb,
        t_rag_b_rb,
        t_rag_a_q,
        t_rag_b_q,
        t_deep_rb,
        t_deep_q,
    })
}

/// Existing occupied `R-B` bands that T39b MUST stay strictly disjoint from.
pub fn existing_occupied_rb_bands(ends: &T39bPlanEnds) -> Vec<RbRange> {
    let mut out = vec![
        RbRange { start: 0, end: ends.port_full_x7_rb_end },
        RbRange { start: EXP_LS_RB_FRAME_BASE, end: ends.exp_ls_rb_end },
        RbRange { start: E3_RB_FRAME_BASE, end: ends.e3_tab_rb_end },
        RbRange { start: N3_OPTA_RB_FRAME_FIRST, end: R_B_MAX_FRAMES },
    ];
    if !ends.reclaim_n3_rg {
        out.push(RbRange { start: N3_RG_RB_FRAME_FIRST, end: N3_OPTA_RB_FRAME_FIRST });
    }
    out
}

/// Existing occupied `R-S` bands that T39b new allocations MUST stay strictly disjoint from.
pub fn existing_occupied_rs_bands(ends: &T39bPlanEnds) -> Vec<RsRange> {
    let p13_end = Q_DOWN + N_HOMES_FULL as u32;
    let mut out = vec![
        RsRange { start: 0, end: Q_DOWN }, // 256 port units (417)
        RsRange { start: Q_DOWN, end: p13_end }, // Part 13 (417..500)
        RsRange { start: Q0_MODEL, end: Q0_MODEL + PADS_PER_LAYER as u32 }, // D29 pads
        RsRange {
            start: E3_ATOM_BAND_BASE,
            end: E3_ATOM_BAND_BASE + (HEADS_RECORD * MAX_E3_BLOCKS * 6) as u32,
        }, // E3 atoms
        RsRange { start: EXP_LS_RS_BASE, end: ends.exp_ls_rs_end }, // W6 ExpLs
        RsRange { start: E5_FOLD_RS_GROUP as u32, end: RS_GROUPS }, // E5 + N3_RG_ROOT + N3_OPTA (incl. m_G)
    ];
    if ends.rs_limit < E5_FOLD_RS_GROUP as u32 {
        out.push(RsRange { start: ends.rs_limit, end: E5_FOLD_RS_GROUP as u32 }); // Mode T v2 reserve
    }
    out
}

impl T39bLayerPlan {
    /// Look up the `SinkG` slots for `site` (`X3` -> `self.sink_g`, `X2` -> `self.sink_g_x2`).
    pub const fn sink_g_for(&self, site: N3LayerSite) -> Option<SinkGSlots> {
        match site {
            N3LayerSite::X3 => self.sink_g,
            N3LayerSite::X2 => self.sink_g_x2,
        }
    }

    /// Build and verify a complete record-shape (`1x4096x16`) `P-T39B-U` slot plan.
    ///
    /// Packing order keeps `CP16`, `S3`, and `SinkG` contiguous inside Gap 0 (`B-P`), puts the
    /// `CP8` frames in the `R-S` Block32 band after every scalar group (E-a'),
    /// and packs `RP` level-atomically into Gap 2 (`B-E`, plus reclaimed `N3_RG` only when
    /// permitted) then Gap 1 (`B-W`) with spillover to Gap 0's spare tail if ever needed.
    pub fn plan_record(config: T39bPlanConfig, ends: T39bPlanEnds) -> Result<Self, T39bPlanError> {
        if config.sink_g_count > 2 {
            return Err(T39bPlanError::SlotOverlap(format!(
                "sink_g_count {} > 2",
                config.sink_g_count
            )));
        }

        if config.has_sink_g_ip() && config.n3_range_mode() == N3RangeMode::V3 && ends.reclaim_n3_rg {
            return Err(T39bPlanError::N3RgReclaimInV3);
        }

        if ends.port_full_x7_rb_end > PORT_FULL_X7_RB_FRAME_CAP {
            return Err(T39bPlanError::SlotOverlap(format!(
                "port_full_x7_rb_end {} > cap {}",
                ends.port_full_x7_rb_end, PORT_FULL_X7_RB_FRAME_CAP
            )));
        }
        if ends.exp_ls_rb_end < EXP_LS_RB_FRAME_BASE || ends.exp_ls_rb_end > EXP_LS_RB_FRAME_LIMIT {
            return Err(T39bPlanError::SlotOverlap(format!(
                "exp_ls_rb_end {} outside [{}..={}]",
                ends.exp_ls_rb_end, EXP_LS_RB_FRAME_BASE, EXP_LS_RB_FRAME_LIMIT
            )));
        }
        let gap2_end = if ends.reclaim_n3_rg {
            N3_OPTA_RB_FRAME_FIRST
        } else {
            N3_RG_RB_FRAME_FIRST
        };
        if ends.e3_tab_rb_end < E3_RB_FRAME_BASE || ends.e3_tab_rb_end > gap2_end {
            return Err(T39bPlanError::SlotOverlap(format!(
                "e3_tab_rb_end {} outside [{}..={}]",
                ends.e3_tab_rb_end, E3_RB_FRAME_BASE, gap2_end
            )));
        }
        let rs_cap = (E5_FOLD_RS_GROUP as u32)
            .checked_sub(config.n3_v2_rs_reserve)
            .ok_or_else(|| {
                T39bPlanError::SlotOverlap(format!(
                    "n3_v2_rs_reserve {} exceeds E5_FOLD_RS_GROUP {}",
                    config.n3_v2_rs_reserve, E5_FOLD_RS_GROUP
                ))
            })?;
        let rs_cap = if config.sink_g_count >= 2 {
            rs_cap.min(N3_V7_RS_FLOOR as u32)
        } else {
            rs_cap
        };
        if ends.exp_ls_rs_end < EXP_LS_RS_BASE || ends.rs_limit > rs_cap {
            return Err(T39bPlanError::SlotOverlap(format!(
                "R-S tail [{}..{}) collides with frozen bands (cap {rs_cap})",
                ends.exp_ls_rs_end, ends.rs_limit
            )));
        }

        let gap0 = RbRange { start: ends.port_full_x7_rb_end, end: PORT_FULL_X7_RB_FRAME_CAP };
        let gap1 = RbRange { start: ends.exp_ls_rb_end, end: EXP_LS_RB_FRAME_LIMIT };
        let gap2 = RbRange { start: ends.e3_tab_rb_end, end: gap2_end };

        // Allocator 0 fills Gap 0 with CP16 + S3 + optional SinkG (all contiguous). CP8 takes its
        // scalar groups here and its frames from a local band, moved to R-S Block32 below (E-a').
        let mut rb_g0 = RbBandAlloc::new(vec![gap0]);
        let mut rs = RsBumpAlloc::new(ends.exp_ls_rs_end, ends.rs_limit)?;

        let mut rb_cp8 = RbBandAlloc::new(vec![RbRange { start: 0, end: CP8_BLOCK32_FRAMES }]);
        let mut cp8 = alloc_pair_inner(&[CP8_WIT_DEPTH], CP8_TABLE_DEPTH, &mut rb_cp8, &mut rs)?;
        if rb_cp8.used != CP8_BLOCK32_FRAMES {
            return Err(T39bPlanError::SlotOverlap(format!("CP8 frames {} != {CP8_BLOCK32_FRAMES}", rb_cp8.used)));
        }
        let cp16 = alloc_pair_inner(&[CP16_WIT_DEPTH], CP16_TABLE_DEPTH, &mut rb_g0, &mut rs)?;

        let rld18_atoms = S3_RLD18_CAST_ATOMS + S3_RLD18_REQ_ATOMS;
        let rld18_rb = rb_g0.alloc_contiguous(S3_RLD18_FRAMES)?;
        let rld18 = RldConsumerSlots {
            rb: RbRange { start: rld18_rb, end: rld18_rb + S3_RLD18_FRAMES },
            atom_rs: rs.alloc_range(rld18_atoms)?,
        };
        let rld23_rb = rb_g0.alloc_contiguous(S3_RLD23_FRAMES)?;
        let rld23 = RldConsumerSlots {
            rb: RbRange { start: rld23_rb, end: rld23_rb + S3_RLD23_FRAMES },
            atom_rs: rs.alloc_range(S3_RLD23_ATOMS)?,
        };
        let gate_rb = rb_g0.alloc_contiguous(S3_GATE_FRAMES)?;
        let gate = RldConsumerSlots {
            rb: RbRange { start: gate_rb, end: gate_rb + S3_GATE_FRAMES },
            atom_rs: rs.alloc_range(S3_GATE_ATOMS)?,
        };
        let b1_rb = rb_g0.alloc_contiguous(S3_B1_FRAMES)?;
        let b1 = RldConsumerSlots {
            rb: RbRange { start: b1_rb, end: b1_rb + S3_B1_FRAMES },
            atom_rs: rs.alloc_range(S3_B1_ATOMS)?,
        };

        let wo_finals = if config.close_f1_wo {
            Some(WoFinalsSlots {
                n_heads: HEADS_RECORD,
                rs: rs.alloc_range(F1_WO_RS_GROUPS_RECORD)?,
            })
        } else {
            None
        };

        let sink_g = if config.sink_g_count >= 1 {
            let sg_rb = rb_g0.alloc_contiguous(SINK_G_RB_FRAMES)?;
            let q_my = rs.alloc_one()?;
            Some(SinkGSlots {
                rb: RbRange { start: sg_rb, end: sg_rb + SINK_G_RB_FRAMES },
                q_my,
                q_mg: N3_MG_LAYER15_RS_GROUP as u32,
            })
        } else {
            None
        };
        let sink_g_x2 = if config.sink_g_count >= 2 {
            let sg_rb = rb_g0.alloc_contiguous(SINK_G_RB_FRAMES)?;
            let q_my = rs.alloc_one()?;
            Some(SinkGSlots {
                rb: RbRange { start: sg_rb, end: sg_rb + SINK_G_RB_FRAMES },
                q_my,
                q_mg: N3_MG_X2_RS_GROUP as u32,
            })
        } else {
            None
        };

        // Pack RP level-atomically across Gap 2 -> Gap 1 -> spare tail of Gap 0.
        let gap0_tail = RbRange { start: rb_g0.cursors[0], end: gap0.end };
        let mut rb_rp = RbBandAlloc::new(vec![gap2, gap1, gap0_tail]);
        let rp_depths: Vec<usize> = if config.has_g_n3 {
            vec![RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH, config.g_n3_depth]
        } else {
            vec![RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH]
        };
        let rp = alloc_pair_inner(&rp_depths, RP_TABLE_DEPTH, &mut rb_rp, &mut rs)?;

        // S4_W0: the 2 new groups come LAST, so no existing T39b group moves.
        // S4-05 (`q_head_x_l15`) is decoupled from `sink_g_count` (layer 15 only).
        let q_s401_mat_rs = rs.alloc_one()?;
        let q_head_x_l15 = if config.has_head_x_l15 { Some(rs.alloc_one()?) } else { None };
        let (rs_used_new, rs_span) = (rs.used(), rs.span());

        // E-a': the CP8 Block32 band is the last R-S allocation, 8-aligned, so no scalar group moves.
        let q0 = rs.cur.next_multiple_of(RS_BLOCK32_GROUPS);
        let cp8_block =
            RsBumpAlloc::new(q0.min(ends.rs_limit), ends.rs_limit)?.alloc_range(CP8_BLOCK32_FRAMES as u32 * RS_BLOCK32_GROUPS)?;
        cp8.shift_frames(RS_BLOCK32_FRAME_BASE + u64::from(cp8_block.start / RS_BLOCK32_GROUPS));

        let plan = Self {
            config,
            ends,
            rp,
            cp8,
            cp16,
            rld18,
            rld23,
            gate,
            b1,
            wo_finals,
            sink_g,
            sink_g_x2,
            q_s401_mat_rs,
            q_head_x_l15,
            cp8_block,
            rb_used: rb_g0.used + rb_rp.used,
            rb_boundary_slack: rb_rp.boundary_slack(),
            rs_used_new,
            rs_span,
        };
        plan.validate_disjoint()?;
        Ok(plan)
    }

    /// Collect every `R-B` interval allocated by this plan (the CP8 Block32 frames are in `R-S`).
    pub fn all_rb_ranges(&self) -> Vec<RbRange> {
        let mut out = Vec::new();
        self.rp.push_rb_ranges(&mut out);
        self.cp16.push_rb_ranges(&mut out);
        out.push(self.rld18.rb);
        out.push(self.rld23.rb);
        out.push(self.gate.rb);
        out.push(self.b1.rb);
        if let Some(sg) = self.sink_g {
            out.push(sg.rb);
        }
        if let Some(sg) = self.sink_g_x2 {
            out.push(sg.rb);
        }
        out
    }

    /// Runtime proof of pairwise disjointness across all T39b `R-B`/`R-S` allocations and
    /// zero overlap with every existing `mask_slot` / `exp_d29` / `n3_oend_c1b` band.
    pub fn validate_disjoint(&self) -> Result<(), T39bPlanError> {
        let existing_rb = existing_occupied_rb_bands(&self.ends);
        let mut t39b_rb = self.all_rb_ranges();
        for &r in &t39b_rb {
            if r.is_empty() || r.end > R_B_MAX_FRAMES {
                return Err(T39bPlanError::SlotOverlap(format!(
                    "R-B range [{}..{}) exceeds R_B_MAX_FRAMES={}",
                    r.start, r.end, R_B_MAX_FRAMES
                )));
            }
            for &occ in &existing_rb {
                if r.overlaps(occ) {
                    return Err(T39bPlanError::SlotOverlap(format!(
                        "R-B range [{}..{}) overlaps occupied [{}..{})",
                        r.start, r.end, occ.start, occ.end
                    )));
                }
            }
        }
        t39b_rb.sort();
        for w in t39b_rb.windows(2) {
            if w[0].overlaps(w[1]) {
                return Err(T39bPlanError::SlotOverlap(format!(
                    "internal R-B overlap [{}..{}) vs [{}..{})",
                    w[0].start, w[0].end, w[1].start, w[1].end
                )));
            }
        }

        let existing_rs = existing_occupied_rs_bands(&self.ends);
        if self.rs_span.end > RS_GROUPS {
            return Err(T39bPlanError::SlotOverlap(format!(
                "R-S span [{}..{}) exceeds RS_GROUPS={RS_GROUPS}",
                self.rs_span.start, self.rs_span.end
            )));
        }
        for &occ in &existing_rs {
            if self.rs_span.overlaps(occ) {
                return Err(T39bPlanError::SlotOverlap(format!(
                    "R-S span [{}..{}) overlaps occupied [{}..{})",
                    self.rs_span.start, self.rs_span.end, occ.start, occ.end
                )));
            }
        }

        // E-a': the CP8 Block32 band lies after the scalar span, 8-aligned, inside the free tail,
        // and holds every CP8 frame address.
        let b = self.cp8_block;
        if b.start % RS_BLOCK32_GROUPS != 0
            || b.len() != CP8_BLOCK32_FRAMES as u32 * RS_BLOCK32_GROUPS
            || b.start < self.rs_span.end
            || b.end > self.ends.rs_limit
            || existing_rs.iter().any(|o| b.overlaps(*o))
        {
            return Err(T39bPlanError::SlotOverlap(format!("CP8 Block32 band [{}..{}) misplaced", b.start, b.end)));
        }
        let (f0, f1) = (
            RS_BLOCK32_FRAME_BASE + u64::from(b.start / RS_BLOCK32_GROUPS),
            RS_BLOCK32_FRAME_BASE + u64::from(b.end / RS_BLOCK32_GROUPS),
        );
        let mut cp8 = Vec::new();
        self.cp8.push_rb_ranges(&mut cp8);
        if let Some(r) = cp8.iter().find(|r| r.is_empty() || r.start < f0 || r.end > f1) {
            return Err(T39bPlanError::SlotOverlap(format!("CP8 frames [{}..{}) outside Block32 [{f0}..{f1})", r.start, r.end)));
        }

        // Every R-B frame and R-S group of the slot has at most 1 owner (unique read map included).
        self.owner_census()?.verdict()
    }

    /// The full-slot owner census of this layer (E-a' 3 (ii)): ports + FULL + X7, ExpLs, E3 +
    /// TabExp, N3 and E5 bands from `ends`, and every T39b frame, group and Block32 group.
    pub fn owner_census(&self) -> Result<SlotCensus, T39bPlanError> {
        let e = &self.ends;
        let mut c = SlotCensus::new();
        c.own_rb("port_full_x7", RbRange { start: 0, end: e.port_full_x7_rb_end });
        c.own_rb("exp_ls", RbRange { start: EXP_LS_RB_FRAME_BASE, end: e.exp_ls_rb_end });
        c.own_rb("e3_tabexp", RbRange { start: E3_RB_FRAME_BASE, end: e.e3_tab_rb_end });
        if !e.reclaim_n3_rg {
            c.own_rb("n3_rg", RbRange { start: N3_RG_RB_FRAME_FIRST, end: N3_OPTA_RB_FRAME_FIRST });
        }
        c.own_rb("n3_opta", RbRange { start: N3_OPTA_RB_FRAME_FIRST, end: R_B_MAX_FRAMES });
        let names = ["ports", "p13", "d29_pads", "e3_atoms", "exp_ls", "e5_n3"];
        let occ = existing_occupied_rs_bands(e);
        for (name, r) in names.into_iter().zip(occ.iter().copied()) {
            c.own_rs(name, r);
        }
        if self.config.n3_v2_rs_reserve > 0 {
            let n3_v2_start = (E5_FOLD_RS_GROUP as u32)
                .checked_sub(self.config.n3_v2_rs_reserve)
                .ok_or_else(|| {
                    T39bPlanError::SlotOverlap(format!(
                        "n3_v2_rs_reserve {} exceeds E5_FOLD_RS_GROUP {}",
                        self.config.n3_v2_rs_reserve, E5_FOLD_RS_GROUP
                    ))
                })?;
            c.own_rs("n3_v2", RsRange { start: n3_v2_start, end: E5_FOLD_RS_GROUP as u32 });
        } else if let Some(&extra) = occ.get(names.len()) {
            c.own_rs("n3_v2", extra);
        }
        let mg_x3 = self.sink_g.map(|sg| sg.q_mg);
        let mg_x2 = self.sink_g_x2.map(|sg| sg.q_mg);
        for cell in self.expected_read_counts()?.into_keys() {
            let is_external_mg = matches!(cell, MaskCellId::RsGroup(q) if Some(q) == mg_x3 || Some(q) == mg_x2);
            if !is_external_mg {
                c.own("t39b", cell);
            }
        }
        for q in self.relocated_rs_groups() {
            c.own("t39b_s4_04", MaskCellId::RsGroup(q));
        }
        Ok(c)
    }

    /// Refuses ([`NAME_T39B_LIVE_ENDS`]) a live port + FULL + X7 `R-B` end
    /// (`X7Placement::total_frames`) past this plan's port end.
    pub fn check_port_end(&self, port_full_x7_rb_end: u64) -> Result<(), T39bPlanError> {
        let end = self.ends.port_full_x7_rb_end;
        if port_full_x7_rb_end > end {
            return Err(T39bPlanError::LiveEnds(format!(
                "live port + FULL + X7 R-B end {port_full_x7_rb_end} > plan end {end}"
            )));
        }
        Ok(())
    }

    /// Refuses ([`NAME_T39B_LIVE_ENDS`]) a layer whose live port + FULL + X7 end
    /// (`X7Placement::total_frames`), ExpLs `R-B` / `R-S` band or E3 + TabExp `R-B` band, as
    /// `ExpLsSlotPlan::build(ex, 32)` and `tab_rb_frame_start + lb` give them, leaves the band
    /// this plan reserves for it (the f558 fault: toy ends, live geometry).
    pub fn check_live_ends(
        &self,
        port_full_x7_rb_end: u64,
        ls_rb: RbRange,
        ls_rs: RsRange,
        e3_tab_rb_end: u64,
    ) -> Result<(), T39bPlanError> {
        self.check_port_end(port_full_x7_rb_end)?;
        let e = &self.ends;
        if ls_rb.start < EXP_LS_RB_FRAME_BASE
            || ls_rb.end > e.exp_ls_rb_end
            || ls_rs.start < EXP_LS_RS_BASE
            || ls_rs.end > e.exp_ls_rs_end
            || e3_tab_rb_end > e.e3_tab_rb_end
        {
            return Err(T39bPlanError::LiveEnds(format!(
                "live ExpLs R-B [{}..{}) R-S [{}..{}) E3+TabExp end {e3_tab_rb_end}; plan ends {} / {} / {}",
                ls_rb.start, ls_rb.end, ls_rs.start, ls_rs.end, e.exp_ls_rb_end, e.exp_ls_rs_end, e.e3_tab_rb_end
            )));
        }
        Ok(())
    }

    /// Exact `ZM-7` expected read-count map for this plan:
    /// - `q_c` of each masked pair (RP, CP8, CP16) -> `2` (SplitPad),
    /// - every other allocated `R-S` group and `R-B` frame (plus `m_G = 16,383` when `has_sink_g_ip`) -> `1`.
    pub fn expected_read_counts(&self) -> Result<BTreeMap<MaskCellId, usize>, T39bPlanError> {
        let mut map = BTreeMap::new();
        self.rp.insert_expected_reads(&mut map)?;
        self.cp8.insert_expected_reads(&mut map)?;
        self.cp16.insert_expected_reads(&mut map)?;

        for cons in [self.rld18, self.rld23, self.gate, self.b1] {
            for f in cons.rb.start..cons.rb.end {
                if map.insert(MaskCellId::RbFrame(f), 1).is_some() {
                    return Err(T39bPlanError::SlotOverlap(format!("duplicate S3 R-B frame {f}")));
                }
            }
            for q in cons.atom_rs.start..cons.atom_rs.end {
                if map.insert(MaskCellId::RsGroup(q), 1).is_some() {
                    return Err(T39bPlanError::SlotOverlap(format!("duplicate S3 R-S group {q}")));
                }
            }
        }

        if let Some(wo) = self.wo_finals {
            for q in wo.rs.start..wo.rs.end {
                if map.insert(MaskCellId::RsGroup(q), 1).is_some() {
                    return Err(T39bPlanError::SlotOverlap(format!("duplicate F-1 wo R-S group {q}")));
                }
            }
        }

        for (label, sg_opt) in [("SinkG", self.sink_g), ("SinkG_X2", self.sink_g_x2)] {
            if let Some(sg) = sg_opt {
                for f in sg.rb.start..sg.rb.end {
                    if map.insert(MaskCellId::RbFrame(f), 1).is_some() {
                        return Err(T39bPlanError::SlotOverlap(format!("duplicate {label} R-B frame {f}")));
                    }
                }
                if map.insert(MaskCellId::RsGroup(sg.q_my), 1).is_some() {
                    return Err(T39bPlanError::SlotOverlap(format!("duplicate {label} m_y R-S group {}", sg.q_my)));
                }
                if map.insert(MaskCellId::RsGroup(sg.q_mg), 1).is_some() {
                    return Err(T39bPlanError::SlotOverlap(format!("duplicate {label} m_G R-S group {}", sg.q_mg)));
                }
            }
        }

        // S4-04: the `w` atoms of `MlpOutToDownDs`, `GateToGateDs` and `VToWvDs(0..7)` are homed in `O_end`
        // (`C6ConsumerSite::home`), so their `R-S` groups have 0 readers: drop the 10 reads.
        for q in self.relocated_rs_groups() {
            if map.remove(&MaskCellId::RsGroup(q)).is_none() {
                return Err(T39bPlanError::SlotOverlap(format!("S4-04 relocated R-S group {q} was not allocated")));
            }
        }

        if map.insert(MaskCellId::RsGroup(self.q_s401_mat_rs), 1).is_some() {
            return Err(T39bPlanError::SlotOverlap(format!("duplicate S4-01 m_at R-S group {}", self.q_s401_mat_rs)));
        }
        if let Some(q) = self.q_head_x_l15 {
            if map.insert(MaskCellId::RsGroup(q), 1).is_some() {
                return Err(T39bPlanError::SlotOverlap(format!("duplicate S4-05 head_x R-S group {q}")));
            }
        }

        Ok(map)
    }

    /// The 10 `R-S` groups of the `w` atoms whose consumers close in `O_end` (`S4-04`): `MLP_OUT` of `RLD23`
    /// (`down`), `GATE` (`gate_mm`) and `V(0..8)` of `RLD18` (`wv_mm[g]`). Allocated by `S3`, never read.
    pub fn relocated_rs_groups(&self) -> Vec<u32> {
        let mut v = vec![
            self.rld23.atom_rs.start + 3 * RLD23_CAST_MLP_OUT as u32,
            self.gate.atom_rs.start,
        ];
        v.extend((0..8u32).map(|g| self.rld18.atom_rs.start + 3 * (RLD18_CAST_V0 as u32 + g)));
        v
    }

    /// `R-S` groups of this plan after the `S4-04` relocation of 10 weight-DS masks to `O_end`.
    pub fn rs_net_after_relocation(&self) -> u32 {
        self.rs_used_new.saturating_sub(S4_RS_RELOCATED_TO_OEND_PER_LAYER)
    }

    pub fn validate_read_counts(
        &self,
        observed: &BTreeMap<MaskCellId, usize>,
    ) -> Result<(), T39bPlanError> {
        let expected = self.expected_read_counts()?;
        validate_read_counts_against(&expected, observed)
    }
}

/// The round-mask terms of a masked-pair level at frame address `frame_start`: the E3 form in
/// `R-B`, or the same cells `B + 32 f + 3 e + t` in the `R-S` Block32 band (E-a'). `None` when
/// the run crosses from `R-B` into `R-S` or leaves the band.
pub fn pair_round_mask_terms_oracle1<C: ChallengeField>(
    log_n: u32,
    frame_start: u64,
    degs: &[usize],
    rho: &[C],
) -> Option<Vec<crate::fasr_next::msc::LinTerm<C>>> {
    use crate::fasr_next::exp::e3_round_mask_terms_oracle1;
    let end = frame_start.checked_add(degs.len() as u64)?;
    if end <= RS_BLOCK32_FRAME_BASE {
        return e3_round_mask_terms_oracle1(log_n, frame_start, degs, rho);
    }
    if frame_start < RS_BLOCK32_FRAME_BASE || end > T39B_FRAME_ADDR_LIMIT {
        return None;
    }
    let mut terms = e3_round_mask_terms_oracle1(log_n, frame_start - RS_BLOCK32_FRAME_BASE, degs, rho)?;
    for t in &mut terms {
        t.offset = t.offset.checked_add(R_S_START - R_B_START)?;
    }
    Some(terms)
}

/// Owner map of 1 layer mask slot: each `R-B` frame and `R-S` group gets at most 1 owner, else
/// [`NAME_T39B_SLOT_OVERLAP`] names the first cell with 2 owners.
#[derive(Clone, Debug)]
pub struct SlotCensus {
    rb: Vec<Option<&'static str>>,
    rs: Vec<Option<&'static str>>,
    first: Option<String>,
}

impl Default for SlotCensus {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotCensus {
    pub fn new() -> Self {
        Self { rb: vec![None; R_B_MAX_FRAMES as usize], rs: vec![None; R_S_GROUPS as usize], first: None }
    }

    fn take(slot: Option<&mut Option<&'static str>>, owner: &'static str, what: &str, first: &mut Option<String>) {
        let msg = match slot {
            None => Some(format!("{what} outside the slot (owner {owner})")),
            Some(o) => match o.replace(owner) {
                Some(prev) => Some(format!("{what} owned by {prev} and {owner}")),
                None => None,
            },
        };
        if first.is_none() {
            *first = msg;
        }
    }

    /// Book `cell` (an `R-B` frame, `R-S` group or the 8 groups of an `R-S` Block32) to `owner`.
    pub fn own(&mut self, owner: &'static str, cell: MaskCellId) {
        match cell {
            MaskCellId::RbFrame(f) if f >= RS_BLOCK32_FRAME_BASE => self.own(owner, frame_cell(f)),
            MaskCellId::RbFrame(f) => Self::take(self.rb.get_mut(f as usize), owner, &format!("R-B frame {f}"), &mut self.first),
            MaskCellId::RsGroup(q) => Self::take(self.rs.get_mut(q as usize), owner, &format!("R-S group {q}"), &mut self.first),
            MaskCellId::RsBlock(q0) if q0 % RS_BLOCK32_GROUPS != 0 => {
                if self.first.is_none() {
                    self.first = Some(format!("R-S Block32 {q0} unaligned (owner {owner})"));
                }
            }
            MaskCellId::RsBlock(q0) => {
                for q in q0..q0.saturating_add(RS_BLOCK32_GROUPS) {
                    Self::take(self.rs.get_mut(q as usize), owner, &format!("R-S group {q} (Block32 {q0})"), &mut self.first);
                }
            }
        }
    }

    pub fn own_rb(&mut self, owner: &'static str, r: RbRange) {
        for f in r.start..r.end {
            self.own(owner, MaskCellId::RbFrame(f));
        }
    }

    pub fn own_rs(&mut self, owner: &'static str, r: RsRange) {
        for q in r.start..r.end {
            self.own(owner, MaskCellId::RsGroup(q));
        }
    }

    /// The owner of `cell` (an `R-B` frame or `R-S` group), if any.
    #[cfg(test)]
    pub fn owner(&self, cell: MaskCellId) -> Option<&'static str> {
        match cell {
            MaskCellId::RbFrame(f) => self.rb.get(f as usize).copied().flatten(),
            MaskCellId::RsGroup(q) | MaskCellId::RsBlock(q) => self.rs.get(q as usize).copied().flatten(),
        }
    }

    /// `(R-B frames, R-S groups)` with an owner.
    #[cfg(test)]
    pub fn owned(&self) -> (u64, u32) {
        (self.rb.iter().flatten().count() as u64, self.rs.iter().flatten().count() as u32)
    }

    pub fn verdict(&self) -> Result<(), T39bPlanError> {
        match &self.first {
            Some(m) => Err(T39bPlanError::SlotOverlap(m.clone())),
            None => Ok(()),
        }
    }
}

pub fn validate_read_counts_against(
    expected: &BTreeMap<MaskCellId, usize>,
    observed: &BTreeMap<MaskCellId, usize>,
) -> Result<(), T39bPlanError> {
    for (&cell, &got) in observed {
        match expected.get(&cell) {
            None => return Err(T39bPlanError::UnexpectedMaskCell { cell }),
            Some(&want) if got > want => {
                return Err(T39bPlanError::DuplicateMaskReader { cell, expected: want, actual: got });
            }
            Some(_) => {}
        }
    }
    for (&cell, &want) in expected {
        let got = observed.get(&cell).copied().unwrap_or(0);
        if got < want {
            return Err(T39bPlanError::UnconsumedMaskCell { cell, expected: want, actual: got });
        }
        if got > want {
            return Err(T39bPlanError::DuplicateMaskReader { cell, expected: want, actual: got });
        }
    }
    Ok(())
}

/// Extract exact `ZM-7` `(MaskCellId -> read_count)` reads from a slice of closing [`LinClaim`]s
/// on `ORACLE_MAIN` (`oracle == 1`) inside the layer mask slot of a `2^log_n` oracle.
///
/// - Each `R-S` scalar group term (`log_size == 2`, offset `B + R_S_START + 4*q`) counts as 1 read of `RsGroup(q)`.
/// - Within a single `LinClaim`, every distinct `R-B` frame touched by `log_size == 0` cell terms
///   counts as 1 read of `RbFrame(f)`; duplicate exact cell offsets inside the same claim are refused.
/// - A `log_size == 0` cell term in `R-S` counts as 1 read per claim of the Block32 `RsBlock(q0)`
///   holding it (E-a'); validation accepts it only on a planned Block32, and a scalar term on a
///   Block32 group is an unexpected `RsGroup`.
#[cfg(any(test, feature = "test-support"))]
pub fn count_mask_reads_from_claims<C: ChallengeField>(
    log_n: u32,
    claims: &[LinClaim<C>],
) -> Result<BTreeMap<MaskCellId, usize>, T39bPlanError> {
    let base = slot_base_checked(log_n)
        .ok_or_else(|| T39bPlanError::InvalidClaimCell(format!("no layer mask slot for log_n={log_n}")))?;
    let slot_end = base + LAYER_SLOT_CELLS;
    let rb_start = base + R_B_START;
    let rb_end = rb_start + R_B_CELLS;
    let rs_start = base + R_S_START;
    let rs_end = rs_start + R_S_CELLS;

    let mut counts: BTreeMap<MaskCellId, usize> = BTreeMap::new();
    for claim in claims {
        let mut frames_in_claim: BTreeSet<u64> = BTreeSet::new();
        let mut cells_in_claim: BTreeSet<u64> = BTreeSet::new();
        for term in &claim.terms {
            if term.oracle != 1 {
                continue;
            }
            let width = 1u64
                .checked_shl(term.log_size)
                .ok_or_else(|| {
                    T39bPlanError::InvalidClaimCell(format!(
                        "term log_size {} has no u64 interval",
                        term.log_size
                    ))
                })?;
            let term_end = term.offset.checked_add(width).ok_or_else(|| {
                T39bPlanError::InvalidClaimCell(format!(
                    "term interval overflows at offset {} width {width}",
                    term.offset
                ))
            })?;
            let overlaps_slot = term.offset < slot_end && term_end > base;
            if !overlaps_slot {
                continue;
            }
            if term.offset < base || term_end > slot_end {
                return Err(T39bPlanError::InvalidClaimCell(format!(
                    "term interval [{}..{}) straddles layer slot [{}..{})",
                    term.offset, term_end, base, slot_end
                )));
            }
            if term.offset >= rb_start && term.offset < rb_end {
                if term.log_size != 0 || term_end > rb_end {
                    return Err(T39bPlanError::InvalidClaimCell(format!(
                        "R-B term at offset {} has log_size {} != 0",
                        term.offset, term.log_size
                    )));
                }
                if !cells_in_claim.insert(term.offset) {
                    let f = (term.offset - rb_start) / ROUND_FRAME;
                    return Err(T39bPlanError::DuplicateMaskReader {
                        cell: MaskCellId::RbFrame(f),
                        expected: 1,
                        actual: 2,
                    });
                }
                let f = (term.offset - rb_start) / ROUND_FRAME;
                frames_in_claim.insert(f);
            } else if term.offset >= rs_start && term.offset < rs_end && term.log_size == 0 {
                if !cells_in_claim.insert(term.offset) {
                    return Err(T39bPlanError::DuplicateMaskReader {
                        cell: frame_cell((term.offset - rb_start) / ROUND_FRAME),
                        expected: 1,
                        actual: 2,
                    });
                }
                frames_in_claim.insert((term.offset - rb_start) / ROUND_FRAME);
            } else if term.offset >= rs_start && term.offset < rs_end {
                let rel = term.offset - rs_start;
                if term.log_size != 2 || rel % 4 != 0 || term_end > rs_end {
                    return Err(T39bPlanError::InvalidClaimCell(format!(
                        "R-S term at offset {} (rel {rel}) has log_size {}",
                        term.offset, term.log_size
                    )));
                }
                let q = (rel / 4) as u32;
                let canonical = crate::fasr_next::d29_mask_p10_p6::r_s_scalar_term(
                    log_n,
                    q as u64,
                    C::from(1u64),
                )
                .ok_or_else(|| {
                    T39bPlanError::InvalidClaimCell(format!(
                        "R-S group {q} has no canonical scalar term"
                    ))
                })?;
                if term.coef.is_zero() {
                    return Err(T39bPlanError::InvalidClaimCell(format!(
                        "R-S group {q} has zero coefficient"
                    )));
                }
                if term.point != canonical.point {
                    return Err(T39bPlanError::InvalidClaimCell(format!(
                        "R-S group {q} has a non-canonical scalar point"
                    )));
                }
                *counts.entry(MaskCellId::RsGroup(q)).or_insert(0) += 1;
            } else {
                return Err(T39bPlanError::InvalidClaimCell(format!(
                    "term interval [{}..{}) enters forbidden R-F/R-C mask bands",
                    term.offset, term_end
                )));
            }
        }
        for f in frames_in_claim {
            *counts.entry(frame_cell(f)).or_insert(0) += 1;
        }
    }
    Ok(counts)
}
