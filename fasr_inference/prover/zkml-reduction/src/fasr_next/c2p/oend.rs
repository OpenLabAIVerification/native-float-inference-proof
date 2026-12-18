//! The proof-end opening `O_end` (spec v1.4.1 11.4, 11.5): the registered
//! layout `PE(1, 4096, 16)`, the slot tables, the statement and the
//! self-check verifier.
//!
//! * Oracle 5 (model, `(31, 6)`), oracle 6 (boundary, `(24, 3)`) and, in
//!   mode 7, oracle 7 (mask, 2 E rows, `(26, 1)`), in that T1 order, so the
//!   3 mask claims are the last 3 of T2 (R4). Label field `a` and the T1
//!   layer field are [`END_LAYER`] (opening index 1).
//! * T2 carries `u32 n_lin` and the linear claims after the data sections
//!   and before the mask section ([`super::pcs::LinClaim`]).
//! * Mode 0 (open profile): unsalted, no pads, `K = 2`. Mode 7 (private
//!   profile): salted, 512 pads per row, the mask.
//! * `PE(1, 4096, 16)` and the test layouts `PE(1, 128, 1)`, `PE(1, 128, 16)`
//!   (v1.4.4) are registered; other shapes exist in test builds only
//!   (spec 11.4 (l)).

use super::params::Params;
use super::pcs::*;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::FsChain;

/// A named slot of an `O_end` oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotDef {
    pub name: String,
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
}

impl SlotDef {
    pub fn subcube(&self) -> Subcube {
        Subcube { offset: self.offset, log_size: self.log_size }
    }
    /// A claim on this slot (`point.len() == log_size`).
    pub fn claim<E: ChallengeField>(&self, point: Vec<E>, value: E) -> Claim<E> {
        Claim { slot: self.subcube(), point, value }
    }
}

fn slot(name: String, oracle: u32, offset: u64, log_size: u32) -> SlotDef {
    SlotDef { name, oracle, offset, log_size }
}

/// Model slots (11.4 (b)) of a `layers`-layer model: embedding
/// `[0, 2^28)`, unembedding `[2^28, 2^29)`, then `3 L` slots of `2^24`
/// (`gate_l, up_l, down_l`, slot `3 l + j`), `2 L` of `2^22` (`wq_l, wo_l`),
/// `2 L` of `2^20` (`wk_l, wv_l`). `L` is 1 or 16.
pub fn model_slots(layers: u32) -> Vec<SlotDef> {
    let mut v = vec![
        slot("embedding".into(), ORACLE_MODEL, 0, 28),
        slot("unembedding".into(), ORACLE_MODEL, 1 << 28, 28),
    ];
    let l = layers as u64;
    let mlp = 1u64 << 29;
    let att = mlp + 3 * l * (1 << 24);
    let kv = att + 2 * l * (1 << 22);
    for i in 0..layers {
        for (j, n) in ["gate", "up", "down"].iter().enumerate() {
            v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, mlp + (3 * i as u64 + j as u64) * (1 << 24), 24));
        }
    }
    for i in 0..layers {
        for (j, n) in ["wq", "wo"].iter().enumerate() {
            v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, att + (2 * i as u64 + j as u64) * (1 << 22), 22));
        }
    }
    for i in 0..layers {
        for (j, n) in ["wk", "wv"].iter().enumerate() {
            v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, kv + (2 * i as u64 + j as u64) * (1 << 20), 20));
        }
    }
    v
}

/// End of the model slots of a `layers`-layer model.
pub fn model_cells(layers: u32) -> u64 {
    let l = layers as u64;
    (1 << 29) + 3 * l * (1 << 24) + 2 * l * (1 << 22) + 2 * l * (1 << 20)
}

/// Boundary slots (11.4 (c)): `x0`; in the private profile also the
/// row-scale multiplicities, the MSC slot, 5 logit-row column slots, the
/// logit-limb multiplicities and `2 L + 1` row-scale vectors. The open
/// profile has the same layout with only `x0` holding data, so the table is
/// the same; `private` only says which slots hold data.
pub fn boundary_slots(layers: u32) -> Vec<SlotDef> {
    boundary_slots_at(layers, ROWSCALE_MULT_LEGACY_STMT)
}

const ROWSCALE_MULT_LEGACY_STMT: u8 = 0xF4;

/// `rowscale_mult` slot offset at `0x04`, `0xF4` and `0xF5` (`2^19` cells, directly after `x0`).
pub const ROWSCALE_MULT_OFFSET: u64 = 8_388_608;
/// `rowscale_mult` slot size (log) at `0x04`, `0xF4` and `0xF5`.
pub const ROWSCALE_MULT_LOG: u32 = 19;

pub const ROWSCALE_MULT_OFFSET_V6: u64 = 10_485_760;

pub const ROWSCALE_MULT_LOG_V6: u32 = 21;

/// CC-22 (`0xF7` only): 4 power-of-2 aligned Oracle-6 slots at `PE(1, 4096, 16)` starting at
/// `10,485,760` (`720,896` cells total, nearly 3x smaller than `0xF6`'s `2,097,152` cells).
pub const ROWSCALE_LO_OFFSET_V7: u64 = 10_485_760;
pub const ROWSCALE_LO_LOG_V7: u32 = 18;
pub const ROWSCALE_HI_OFFSET_V7: u64 = 10_747_904;
pub const ROWSCALE_HI_LOG_V7: u32 = 18;
pub const ROWSCALE_MULT_LO_OFFSET_V7: u64 = 11_010_048;
pub const ROWSCALE_MULT_LO_LOG_V7: u32 = 17;
pub const ROWSCALE_MULT_HI_OFFSET_V7: u64 = 11_141_120;
pub const ROWSCALE_MULT_HI_LOG_V7: u32 = 16;
/// Exclusive end of the 4 CC-22 Oracle-6 slots at `PE(1, 4096, 16)`: `11,206,656`.
pub const ROWSCALE_V7_END: u64 = 11_206_656;
/// Number of `x0` Mode T v2 witness columns committed on Oracle 6 at `0xF7` (`x0_col_0..101`).
pub const X0_N3_NCOLS: usize = 102;
/// Oracle-6 slot name for the `x0` 17-bit range multiplicity column (`log_size = 17`).
pub const X0_RANGE_MULT_17_NAME: &str = "x0_range_mult_17";
/// Oracle-6 slot name for the `x0` 20-bit range multiplicity column (`log_size = 20`).
pub const X0_RANGE_MULT_20_NAME: &str = "x0_range_mult_20";
/// Exclusive end of all `0xF7` Oracle-6 slots (including `x0_col_0..101`, `x0_range_mult_17`,
/// `x0_range_mult_20`) at `PE(1, 4096, 16)`: `13,631,488`.
pub const X0_V7_END_RECORD: u64 = 13_631_488;
/// Oracle-6 (`log_n = 24`) pad start at `PE(1, 4096, 16)`: `2^24 - 2^14 = 16,760,832`.
pub const ORACLE6_PAD_START_RECORD: u64 = (1u64 << 24) - (1u64 << 14);

/// Oracle-6 slot name of `x0` Mode T v2 witness column `col` (`0..102`).
pub fn x0_col_name(col: usize) -> String {
    format!("x0_col_{col}")
}

/// CC-39a Step C (`0xF7` only): place the `102` `x0` Mode T v2 columns (`log_size = ns`) plus
/// `x0_range_mult_17` (`log_size = 17`) and `x0_range_mult_20` (`log_size = 20`) at or above
/// `after_cc22_end`, each naturally aligned to `2^log_size`.
pub fn x0_v7_slots_for(after_cc22_end: u64, ns: u32) -> Vec<(String, u64, u32)> {
    let mut out = Vec::with_capacity(X0_N3_NCOLS + 2);
    let col_size = 1u64 << ns;
    let mut off = after_cc22_end.div_ceil(col_size) << ns;
    for col in 0..X0_N3_NCOLS {
        debug_assert_eq!(off % col_size, 0, "x0_col_{col} must be 2^{ns}-aligned");
        out.push((x0_col_name(col), off, ns));
        off += col_size;
    }
    let m17_size = 1u64 << 17;
    off = off.div_ceil(m17_size) << 17;
    debug_assert_eq!(off % m17_size, 0, "x0_range_mult_17 must be 2^17-aligned");
    out.push((X0_RANGE_MULT_17_NAME.into(), off, 17));
    off += m17_size;
    let m20_size = 1u64 << 20;
    off = off.div_ceil(m20_size) << 20;
    debug_assert_eq!(off % m20_size, 0, "x0_range_mult_20 must be 2^20-aligned");
    out.push((X0_RANGE_MULT_20_NAME.into(), off, 20));
    out
}

const _: () = assert!(ROWSCALE_MULT_OFFSET_V6 % (1u64 << ROWSCALE_MULT_LOG_V6) == 0, "2^21-aligned");
const _: () = assert!(ROWSCALE_MULT_OFFSET_V6 + (1u64 << ROWSCALE_MULT_LOG_V6) == 12_582_912);
const _: () = assert!(ROWSCALE_MULT_OFFSET_V6 >= 9_998_336, "above the last frozen slot (L = 16 row-scale vectors)");
const _: () = assert!(ROWSCALE_MULT_OFFSET_V6 + (1u64 << ROWSCALE_MULT_LOG_V6) < (1u64 << 24), "log_n_oend stays 24");

const _: () = assert!(ROWSCALE_LO_OFFSET_V7 == ROWSCALE_MULT_OFFSET_V6);
const _: () = assert!(ROWSCALE_LO_OFFSET_V7 % (1u64 << ROWSCALE_LO_LOG_V7) == 0, "rowscale_lo 2^18-aligned");
const _: () = assert!(ROWSCALE_LO_OFFSET_V7 + (1u64 << ROWSCALE_LO_LOG_V7) == ROWSCALE_HI_OFFSET_V7);
const _: () = assert!(ROWSCALE_HI_OFFSET_V7 % (1u64 << ROWSCALE_HI_LOG_V7) == 0, "rowscale_hi 2^18-aligned");
const _: () = assert!(ROWSCALE_HI_OFFSET_V7 + (1u64 << ROWSCALE_HI_LOG_V7) == ROWSCALE_MULT_LO_OFFSET_V7);
const _: () = assert!(ROWSCALE_MULT_LO_OFFSET_V7 % (1u64 << ROWSCALE_MULT_LO_LOG_V7) == 0, "rowscale_mult_lo 2^17-aligned");
const _: () = assert!(ROWSCALE_MULT_LO_OFFSET_V7 + (1u64 << ROWSCALE_MULT_LO_LOG_V7) == ROWSCALE_MULT_HI_OFFSET_V7);
const _: () = assert!(ROWSCALE_MULT_HI_OFFSET_V7 % (1u64 << ROWSCALE_MULT_HI_LOG_V7) == 0, "rowscale_mult_hi 2^16-aligned");
const _: () = assert!(ROWSCALE_MULT_HI_OFFSET_V7 + (1u64 << ROWSCALE_MULT_HI_LOG_V7) == ROWSCALE_V7_END);
const _: () = assert!(ROWSCALE_V7_END - ROWSCALE_LO_OFFSET_V7 == 720_896, "total CC-22 Oracle-6 cells");
const _: () = assert!(ROWSCALE_LO_OFFSET_V7 >= 9_998_336, "above last frozen L = 16 boundary slot");
const _: () = assert!(ORACLE6_PAD_START_RECORD == 16_760_832);
const _: () = assert!(ROWSCALE_V7_END <= ORACLE6_PAD_START_RECORD, "strictly below Oracle-6 pad start");
const _: () = assert!(X0_V7_END_RECORD == 13_631_488 && X0_V7_END_RECORD <= ORACLE6_PAD_START_RECORD);
const _: () = assert!(ORACLE6_PAD_START_RECORD - X0_V7_END_RECORD == 3_129_344, "spare cells below record pad start");

/// Witness log-size `n_w` of the row-scale concatenation for `PE(1, seq, layers)`.
pub fn rowscale_n_w_for_pe(seq: u32, layers: u32) -> u32 {
    let n_row = 64 - (seq as u64).saturating_sub(1).leading_zeros();
    let n_slot = 64 - (2 * layers as u64).leading_zeros(); // ceil_log2(2*layers + 1)
    let n_pad = if seq == 128 && layers == 1 { 4 } else { 0 };
    n_row + n_slot + n_pad
}

/// CC-22 (`0xF7` only): place the 4 power-of-2 aligned Oracle-6 slots (`rowscale_lo`,
/// `rowscale_hi`, `rowscale_mult_lo`, `rowscale_mult_hi`) at or above `legacy_end`, starting at
/// the first `2^21`-aligned boundary (`10,485,760` at `PE(1, 4096, 16)`) in decreasing size
/// (ties in canonical order `lo, hi, mult_lo, mult_hi`), with zero gaps and exact alignment.
pub fn rowscale_v7_slots_for(legacy_end: u64, n_w: u32) -> [(&'static str, u64, u32); 4] {
    let items: [(&'static str, u32); 4] = [
        ("rowscale_lo", n_w),
        ("rowscale_hi", n_w),
        ("rowscale_mult_lo", ROWSCALE_MULT_LO_LOG_V7),
        ("rowscale_mult_hi", ROWSCALE_MULT_HI_LOG_V7),
    ];
    let mut order = [0usize, 1, 2, 3];
    order.sort_by_key(|&i| (std::cmp::Reverse(items[i].1), i));
    let mut off = legacy_end.div_ceil(1u64 << ROWSCALE_MULT_LOG_V6) << ROWSCALE_MULT_LOG_V6;
    let mut out = [("", 0u64, 0u32); 4];
    for (pos, &i) in order.iter().enumerate() {
        let (name, ls) = items[i];
        let size = 1u64 << ls;
        debug_assert_eq!(off % size, 0, "{name} must be 2^{ls}-aligned");
        out[pos] = (name, off, ls);
        off += size;
    }
    out
}

pub fn rowscale_mult_at(stmt: u8) -> (u64, u32) {
    if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        (ROWSCALE_MULT_OFFSET_V6, ROWSCALE_MULT_LOG_V6)
    } else {
        (ROWSCALE_MULT_OFFSET, ROWSCALE_MULT_LOG)
    }
}

pub fn rowscale_mult_for(stmt: u8, legacy_end: u64) -> (u64, u32) {
    if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        (legacy_end.div_ceil(1u64 << ROWSCALE_MULT_LOG_V6) << ROWSCALE_MULT_LOG_V6, ROWSCALE_MULT_LOG_V6)
    } else {
        (ROWSCALE_MULT_OFFSET, ROWSCALE_MULT_LOG)
    }
}

/// [`boundary_slots`] at statement byte `stmt`: `0xF6` (`is_v6_exact`) moves `rowscale_mult` to
/// `[10,485,760, 12,582,912)`; `0xF7` (`is_v7zk`) replaces `rowscale_mult` with the 4 CC-22 slots
/// (`rowscale_lo`, `rowscale_hi`, `rowscale_mult_lo`, `rowscale_mult_hi`) starting at `10,485,760`,
/// followed by the 104 `x0` Mode T v2 slots (`x0_col_0..101`, `x0_range_mult_17`, `x0_range_mult_20`).
pub fn boundary_slots_at(layers: u32, stmt: u8) -> Vec<SlotDef> {
    let b = ORACLE_BOUNDARY;
    let v7 = zkml_verifier::fasr_next::is_v7zk(stmt);
    let (rm_off, rm_log) = rowscale_mult_at(stmt);
    let mut v = vec![slot("x0".into(), b, 0, 23)];
    if !v7 {
        v.push(slot("rowscale_mult".into(), b, rm_off, rm_log));
    }
    v.push(slot("msc".into(), b, 8_912_896, 18));
    for j in 0..5u64 {
        v.push(slot(format!("logit_col_{j}"), b, 9_175_040 + (j << 17), 17));
    }
    v.push(slot("logit_limb_mult".into(), b, 9_830_400, 15));
    for i in 0..(2 * layers as u64 + 1) {
        v.push(slot(format!("rowscale_vec_{i}"), b, 9_863_168 + (i << 12), 12));
    }
    if v7 {
        let legacy_end = 9_863_168 + ((2 * layers as u64 + 1) << 12);
        let n_w = rowscale_n_w_for_pe(4096, layers);
        for (name, off, ls) in rowscale_v7_slots_for(legacy_end, n_w) {
            v.push(slot(name.into(), b, off, ls));
        }
        let cc22_end = v.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(legacy_end);
        for (name, off, ls) in x0_v7_slots_for(cc22_end, 12) {
            v.push(slot(name, b, off, ls));
        }
    }
    v
}

/// End of the boundary slots (the sum of the census).
pub fn boundary_cells(layers: u32) -> u64 {
    boundary_cells_at(layers, ROWSCALE_MULT_LEGACY_STMT)
}

/// [`boundary_cells`] at statement byte `stmt`: `12,582,912` at exact `0xF6`, `13,631,488` at
/// `0xF7` (`L = 16`), `9,998,336` elsewhere.
pub fn boundary_cells_at(layers: u32, stmt: u8) -> u64 {
    let legacy_end = 9_863_168 + ((2 * layers as u64 + 1) << 12);
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let n_w = rowscale_n_w_for_pe(4096, layers);
        let cc22_end = rowscale_v7_slots_for(legacy_end, n_w)
            .into_iter()
            .map(|(_, off, ls)| off + (1u64 << ls))
            .max()
            .unwrap_or(legacy_end)
            .max(legacy_end);
        let x0_end = x0_v7_slots_for(cc22_end, 12)
            .into_iter()
            .map(|(_, off, ls)| off + (1u64 << ls))
            .max()
            .unwrap_or(cc22_end);
        return cc22_end.max(x0_end);
    }
    let (rm_off, rm_log) = rowscale_mult_at(stmt);
    legacy_end.max(rm_off + (1u64 << rm_log))
}

/// Boundary slots of `PE(1, seq, layers)` (11.4 (c), (l)): the same slots in
/// decreasing size, listed order on ties (`x0`, `rowscale_mult`, `msc`, 5
/// logit columns, `logit_limb_mult`, `2 L + 1` row-scale vectors of
/// `seq` cells). `seq` is a power of 2.
pub fn boundary_slots_pe(seq: u32, layers: u32) -> Vec<SlotDef> {
    boundary_slots_pe_at(seq, layers, ROWSCALE_MULT_LEGACY_STMT)
}

pub fn boundary_slots_pe_at(seq: u32, layers: u32, stmt: u8) -> Vec<SlotDef> {
    assert!(seq.is_power_of_two(), "seq is a power of 2");
    let rs = seq as u64;
    let log = |n: u64| n.trailing_zeros();
    let mut want: Vec<(String, u64)> = vec![
        ("x0".into(), seq as u64 * 2048),
        ("rowscale_mult".into(), 1 << 19),
        ("msc".into(), 1 << 18),
    ];
    for j in 0..5u64 {
        want.push((format!("logit_col_{j}"), 1 << 17));
    }
    want.push(("logit_limb_mult".into(), 1 << 15));
    for i in 0..(2 * layers as u64 + 1) {
        want.push((format!("rowscale_vec_{i}"), rs));
    }
    let mut idx: Vec<usize> = (0..want.len()).collect();
    idx.sort_by_key(|&i| (std::cmp::Reverse(want[i].1), i));
    let mut off = 0u64;
    let mut v = Vec::new();
    for i in idx {
        let (name, size) = &want[i];
        assert_eq!(off % size, 0, "{name} aligned");
        v.push(slot(name.clone(), ORACLE_BOUNDARY, off, log(*size)));
        off += size;
    }
    if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        let (rm_off, rm_log) = rowscale_mult_for(stmt, off);
        for sl in v.iter_mut().filter(|x| x.name == "rowscale_mult") {
            sl.offset = rm_off;
            sl.log_size = rm_log;
        }
    } else if zkml_verifier::fasr_next::is_v7zk(stmt) {
        v.retain(|x| x.name != "rowscale_mult");
        let n_w = rowscale_n_w_for_pe(seq, layers);
        for (name, s_off, ls) in rowscale_v7_slots_for(off, n_w) {
            v.push(slot(name.into(), ORACLE_BOUNDARY, s_off, ls));
        }
        let cc22_end = v.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(off);
        for (name, s_off, ls) in x0_v7_slots_for(cc22_end, log(rs)) {
            v.push(slot(name, ORACLE_BOUNDARY, s_off, ls));
        }
    }
    v
}

/// The layout of `O_end`: `PE(1, 4096, 16)` or (tests) toy shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndLayout {
    Pe1x4096x16,
    /// Test layouts registered from v1.4.4 (11.4 (l)).
    Pe1x128x1,
    Pe1x128x16,
    #[cfg(test)]
    Test { model: Shape, boundary: Shape },
}

/// What the auditor's statement fixes for `O_end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndStatement {
    pub layout: EndLayout,
    /// Private profile: mode 7. Open profile: mode 0.
    pub hiding: bool,
}

impl EndStatement {
    pub fn params(&self) -> Params {
        Params::SETTLED
    }
    pub fn mode(&self) -> u8 {
        if self.hiding { MODE_H1K3E } else { MODE_OPEN }
    }
    pub fn cfg(&self, oracle: u32) -> CommitCfg {
        let m = self.mode();
        CommitCfg { layer: END_LAYER, oracle, salted: m & 1 != 0, zk: m & 2 != 0, zk_e: m == MODE_H1K3E }
    }
    /// `(oracle, shape)` of model, boundary and (mode 7) the mask, in T1
    /// order.
    pub fn shapes(&self) -> Vec<(u32, Shape)> {
        let (model, boundary) = match self.layout {
            EndLayout::Pe1x4096x16 => (Shape { log_n: 31, log_m: 6 }, Shape { log_n: 24, log_m: 3 }),
            EndLayout::Pe1x128x1 => (Shape { log_n: 30, log_m: 6 }, Shape { log_n: 21, log_m: 3 }),
            EndLayout::Pe1x128x16 => (Shape { log_n: 31, log_m: 6 }, Shape { log_n: 21, log_m: 3 }),
            #[cfg(test)]
            EndLayout::Test { model, boundary } => (model, boundary),
        };
        let mut v = vec![(ORACLE_MODEL, model), (ORACLE_BOUNDARY, boundary)];
        if self.hiding {
            let ell = model.ell().max(boundary.ell());
            v.push((ORACLE_END_MASK, Shape { log_n: ell + ZK_MASK_E_LOG_M, log_m: ZK_MASK_E_LOG_M }));
        }
        v
    }
}

/// Refuse, before any transcript event, parameters or commitment data that
/// differ from the statement; oracle ids 1-4 refuse by name ("oracle id").
pub fn check_end_statement(st: &EndStatement, refs: &[CommitmentRef], p: &Params) -> Result<(), C2pError> {
    if refs.iter().any(|r| !is_end_oracle(r.cfg.oracle)) {
        return Err(C2pError::BadInput("oracle id"));
    }
    let want = st.params();
    if p.bytes() != want.bytes() || p.regime() != want.regime() {
        return Err(C2pError::BadInput("params differ from the statement"));
    }
    let sh = st.shapes();
    let same = |r: &CommitmentRef, &(oracle, shape): &(u32, Shape)| r.shape == shape && r.cfg == st.cfg(oracle);
    if refs.len() != sh.len() || !refs.iter().zip(&sh).all(|(r, s)| same(r, s)) {
        return Err(C2pError::BadInput("commitments differ from the statement"));
    }
    Ok(())
}

/// The self-check verifier of `O_end`: `claims` (singles per commitment,
/// mask claims not included) and `lin` are the verifier's own lists.
pub fn verify_end<E: ChallengeField, F: FsChain>(
    st: &EndStatement,
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
) -> Result<(), C2pError> {
    check_end_statement(st, refs, p)?;
    verify_end_lin(refs, claims, lin, &st.params(), pf, tr)
}

/// [`verify_end`] without the statement (any shapes): for the reference's
/// own tests.
pub(super) fn verify_end_lin<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
) -> Result<(), C2pError> {
    verify_logged_lin(refs, claims, lin, p, pf, tr, &mut QueryLog::default())
}

/// The root-frame id of the C2' main commitment of layer `l` at statement
/// versions 3 and 4 (v1.4.3 row D25): `0xC2000001 | (l << 8)`; `l >= 256`
/// is refused by name (v1.4.3 11.1) (layer 0 keeps `0xC2000001`).
pub fn c2p_main_frame_id(layer: u32) -> Result<u32, C2pError> {
    if layer >= 256 {
        return Err(C2pError::BadInput("layer index above 255 in the C2' main frame"));
    }
    Ok(0xC200_0001 | (layer << 8))
}
