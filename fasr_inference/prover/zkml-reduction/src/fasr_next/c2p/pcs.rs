use super::gl;
use super::merkle::{self, Digest, Tree};
use super::params::{self, ParamError, Params, Regime, Schedule};
use crate::fasr_next::field::{B, ChallengeField, canon, interp_at};
use crate::fasr_next::fs::{FsChain, Tag};
use crate::goldilocks::eq_weights_serial;

/// Transcript tags of the opening (v1.3.1 2.3, 9.4, 9.5, 10.7 T1-T11).
pub mod tags {
    use crate::fasr_next::fs::Tag;
    pub const OPEN: Tag = Tag::new(b"c2p/open");
    pub const CLAIMS: Tag = Tag::new(b"c2p/claims");
    pub const GAMMA: Tag = Tag::new(b"c2p/gamma");
    pub const RED_ROUND: Tag = Tag::new(b"c2p/red_round");
    pub const RED_CH: Tag = Tag::new(b"c2p/red_ch");
    pub const ROW_VALS: Tag = Tag::new(b"c2p/row_vals");
    pub const ALPHA: Tag = Tag::new(b"c2p/alpha");
    pub const ROOT: Tag = Tag::new(b"c2p/root");
    pub const OOD: Tag = Tag::new(b"c2p/ood");
    pub const OOD_ANS: Tag = Tag::new(b"c2p/ood_ans");
    pub const QUERY: Tag = Tag::new(b"c2p/query");
    pub const COMB: Tag = Tag::new(b"c2p/comb");
    pub const SC_ROUND: Tag = Tag::new(b"c2p/sc_round");
    pub const SC_CH: Tag = Tag::new(b"c2p/sc_ch");
    pub const FINAL: Tag = Tag::new(b"c2p/final");
}

/// Salt-label oracle id of tail oracle `i` (1-based); base trees use their
/// own `oracle` (below 0x100).
pub const TAIL_ORACLE_BASE: u32 = 0x100;
/// Largest supported row count exponent.
pub const MAX_LOG_M: u32 = 8;
/// The only challenge field of a C2' opening (v1.3.1 10.7, YELLOW-2).
pub const C2P_FIELD_ID: u32 = 0x474C_0307;
/// `oracle` ids of a layer's base commitments (v1.3.1 10.7 ids).
pub const ORACLE_MAIN: u32 = 1;
pub const ORACLE_CAST_Y: u32 = 2;
pub const ORACLE_EXP_Y: u32 = 3;
/// Bits 16-31 of the salt-label `layer` are reserved, 0 in v1.3.1.
pub const MAX_LAYER: u32 = 0xFFFF;
/// `oracle` of the ZK mask commitment (H1 only).
pub const ORACLE_ZK_MASK: u32 = 4;
/// `oracle` ids of the proof-end opening `O_end` (spec v1.4.1 11.4 (d)):
/// model, boundary and (mode 7) the mask, last. Never in a layer opening.
pub const ORACLE_MODEL: u32 = 5;
pub const ORACLE_BOUNDARY: u32 = 6;
pub const ORACLE_END_MASK: u32 = 7;
/// Label field `a` and T1 layer field of every commitment of `O_end`: the
/// opening index `o = 1` in bits 16-31 (11.4 (d)).
pub const END_LAYER: u32 = 0x0001_0000;
/// An oracle id of `O_end`.
pub fn is_end_oracle(o: u32) -> bool {
    (ORACLE_MODEL..=ORACLE_END_MASK).contains(&o)
}

pub const ORACLE_REG_A: u32 = 8;
pub const ORACLE_REG_H: u32 = 9;
pub const ORACLE_REG_TOY_R: u32 = 10;
pub const ORACLE_REG_Z: u32 = 12;
pub const ORACLE_REG_MASK_JOINT: u32 = 13;
pub const ORACLE_REG_MASK_NORM: u32 = 14;
/// An oracle id that only a registration opening names.
pub fn is_reg_oracle(o: u32) -> bool {
    matches!(o, ORACLE_REG_A | ORACLE_REG_H | ORACLE_REG_TOY_R | ORACLE_REG_Z | ORACLE_REG_MASK_JOINT | ORACLE_REG_MASK_NORM)
}
/// An oracle id of a ZK mask commitment (layer opening, `O_end` or registration).
pub fn is_mask_oracle(o: u32) -> bool {
    o == ORACLE_ZK_MASK || o == ORACLE_END_MASK || o == ORACLE_REG_MASK_JOINT || o == ORACLE_REG_MASK_NORM
}
/// Opening index `o` of a label field `a`: its bits 16-31.
pub fn opening_index(label_a: u32) -> u32 {
    label_a >> 16
}
/// Random top coefficients per data row under H1: >= 189 points + 3.
pub const ZK_PAD_COEFFS: usize = 256;
/// Row count exponent of the ZK mask: 4 rows > 3 = [E : F_p].
pub const ZK_MASK_LOG_M: u32 = 2;

pub const ZK_MASK_CLAIMS: usize = 3;
/// GF(p^3) coordinates of mask claim point `k`: `X`, `X^2`, `X + X^2`.
pub const ZK_POINT_COORDS: [[u64; 3]; ZK_MASK_CLAIMS] = [[0, 1, 0], [0, 0, 1], [0, 1, 1]];

/// T1 mode bytes (bit 0 salted, bit 1 hiding, bit 2 GF(p^3) mask).
pub const MODE_OPEN: u8 = 0;
pub const MODE_SALTED: u8 = 1;
pub const MODE_H1K3: u8 = 3;

pub const MODE_H1K3E: u8 = 7;
/// Pad coefficients per data row under H1-K3E: 8 aligned 256-blocks.
pub const ZK_PAD_COEFFS_E: usize = 2048;
/// Pad coefficients per row of the model oracle 5 under H1-K3E (D30 (2), P_R = 2^19).
pub const ZK_PAD_COEFFS_MODEL: usize = 1 << 19;
/// Pad coefficients per row of data oracle `oracle` under H1-K3E (D30).
pub fn pad_coeffs_e(oracle: u32) -> usize {
    if oracle == ORACLE_MODEL { ZK_PAD_COEFFS_MODEL } else { ZK_PAD_COEFFS_E }
}
/// Row count exponent of the H1-K3E mask: 2 rows of GF(p^3) cells.
pub const ZK_MASK_E_LOG_M: u32 = 1;
/// Base-field coordinates per cell of the H1-K3E mask (a_0 first).
pub const E_CELL_COORDS: usize = 3;
/// Least `ell_max` of an H1-K3E opening (spec v1.3.3 10.21 rule 5).
pub const ZK_E_MIN_ELL: u32 = 19;
/// Least `ell_max` of an H1-K3 opening (spec v1.3.3 10.21 rule 5).
pub const ZK_MIN_ELL: u32 = 25;

pub const ZK_MAX_ELL: u32 = 25;
/// T2 order of the mask claims by point bytes: `X^2`, `X`, `X + X^2`.
pub const ZK_T2_ORDER: [usize; ZK_MASK_CLAIMS] = [1, 0, 2];
/// The hiding mode in force (spec v1.3.3 10.21 rule 2): 3 until mode 7 is
/// gated in the reference, RPCS-V and B1.
pub const HIDING_MODE_IN_FORCE: u8 = MODE_H1K3;

#[cfg(test)]
thread_local! {
    /// Test-only switch: 2 rebuilds the leaking 2-claim H1 (negative tests).
    pub(super) static ZK_K: std::cell::Cell<usize> = const { std::cell::Cell::new(ZK_MASK_CLAIMS) };
    /// Test-only switch: 0 builds a 1-row H1-K3E mask (negative tests).
    pub(super) static ZK_E_LOG_M: std::cell::Cell<u32> = const { std::cell::Cell::new(ZK_MASK_E_LOG_M) };
}

/// Mask claims per H1 opening: [`ZK_MASK_CLAIMS`] outside tests.
#[cfg(not(test))]
fn zk_k() -> usize {
    ZK_MASK_CLAIMS
}

#[cfg(test)]
pub(super) fn zk_k() -> usize {
    ZK_K.with(|k| k.get())
}

/// Row count exponent of the H1-K3E mask: [`ZK_MASK_E_LOG_M`] outside tests.
#[cfg(not(test))]
fn zk_e_log_m() -> u32 {
    ZK_MASK_E_LOG_M
}

#[cfg(test)]
pub(super) fn zk_e_log_m() -> u32 {
    ZK_E_LOG_M.with(|k| k.get())
}

/// Proof-level hiding rules (floors, ceiling, no K = 1 fallback). Test
/// builds skip them at test `Params`, so toy shapes run; production has only
/// the settled point.
fn hiding_scope_rules(p: &Params) -> bool {
    !cfg!(test) || *p == Params::SETTLED
}

/// `tree_domain` of a base tree (v1.3.1 10.7 ids; bits 8-15 stay 0).
pub fn base_tree_domain(oracle: u32) -> u32 {
    // The mask of O_end carries o = 1 in bits 8-15 (0xC2000107, 11.4 (d)).
    0xC200_0000 | (oracle & 0xFFFF) | if oracle == ORACLE_END_MASK { 0x100 } else { 0 }
}

/// Id ranges of the 32-bit `tree_domain` (bits 0-7 id, 8-15 index o; no
/// widening, the bytes are pinned). An id outside them would alias:
///   base oracle  < 0x100            (`base_tree_domain`; bit 8 is the O_end mask)
///   tail round i, o = 0: 1 ..= 0xFFFF (`tail_tree_domain`)
///   tail round i, o >= 1: i <= 0xFF and o <= 0xFF (`tail_tree_domain_o`)
pub fn check_base_domain_id(oracle: u32) -> Result<(), C2pError> {
    if oracle >= TAIL_ORACLE_BASE {
        return Err(C2pError::BadInput("tree_domain id out of range"));
    }
    Ok(())
}

/// Tail ids of an opening with `rounds` tail oracles (table above).
pub fn check_tail_domain_ids(label_a: u32, rounds: usize) -> Result<(), C2pError> {
    let o = opening_index(label_a);
    let top = if o == 0 { 0xFFFF } else { 0xFF };
    if o > 0xFF && o != 0 || rounds > top {
        return Err(C2pError::BadInput("tree_domain id out of range"));
    }
    Ok(())
}

/// `tree_domain` of tail oracle `i`, 1-based (v1.3.1 10.7 ids).
pub fn tail_tree_domain(i: u32) -> u32 {
    0xC201_0000 | (i & 0xFFFF)
}

/// `tree_domain` of tail oracle `i` of opening index `o`: `o` in bits 8-15
/// (`0xC2010100 | i` for `o = 1`, `i < 256`); `o = 0` is [`tail_tree_domain`].
pub fn tail_tree_domain_o(o: u32, i: u32) -> u32 {
    if o == 0 { tail_tree_domain(i) } else { 0xC201_0000 | ((o & 0xFF) << 8) | (i & 0xFF) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub log_n: u32,
    pub log_m: u32,
}

impl Shape {
    pub fn ell(&self) -> u32 {
        self.log_n - self.log_m
    }
    pub fn m(&self) -> usize {
        1usize << self.log_m
    }
}

/// Public data of 1 base commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitCfg {
    pub layer: u32,
    /// Salt-label oracle id and `tree_domain` id; `< TAIL_ORACLE_BASE`.
    /// A proof takes only 1, 2, 3 (and 4 under H1); unit KATs may use others.
    pub oracle: u32,
    pub salted: bool,
    /// H1: pads in every data row and a ZK mask commitment; needs `salted`.
    pub zk: bool,
    /// H1-K3E: 512 pads per data row and a mask of GF(p^3) cells; needs `zk`.
    pub zk_e: bool,
}

impl CommitCfg {
    /// The T1 byte: 0, 1, 3 (bit 0 salted, bit 1 H1) or [`MODE_H1K3E`].
    pub fn mode(&self) -> u8 {
        if self.zk_e { MODE_H1K3E } else { self.salted as u8 | (self.zk as u8) << 1 }
    }
    /// Base-field coordinates per cell: 3 for the H1-K3E mask, else 1.
    pub fn cell_coords(&self) -> usize {
        if self.zk_e && is_mask_oracle(self.oracle) { E_CELL_COORDS } else { 1 }
    }
    /// Random top coefficients per data row: 0, 256 (H1), 2,048 (H1-K3E; 2^19 on the model oracle 5).
    pub fn pad_coeffs(&self) -> usize {
        match (self.zk, self.zk_e) {
            (false, _) => 0,
            (true, false) => ZK_PAD_COEFFS,
            (true, true) => pad_coeffs_e(self.oracle),
        }
    }
}

/// What the verifier knows about 1 commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitmentRef {
    pub root: Digest,
    pub shape: Shape,
    pub cfg: CommitCfg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subcube {
    pub offset: u64,
    pub log_size: u32,
}

/// `sum_{x < 2^log_size} cell[offset + x] eq(point, x) = value`.
#[derive(Clone, Debug, PartialEq)]
pub struct Claim<E> {
    pub slot: Subcube,
    pub point: Vec<E>,
    pub value: E,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum C2pError {
    Param(ParamError),
    /// Malformed public input (shape, slot, config).
    BadInput(&'static str),
    /// The verifier refused at the named site.
    Refused(&'static str),
}

impl From<ParamError> for C2pError {
    fn from(e: ParamError) -> Self {
        C2pError::Param(e)
    }
}

/// The prover's handle of 1 base commitment.
pub struct Committed {
    pub shape: Shape,
    pub cfg: CommitCfg,
    cells: Vec<u64>,
    /// `codeword[j][q]`: row `j` at leaf `q` (leaf order).
    codeword: Vec<Vec<u64>>,
    tree: Tree,
    seed: [u8; 32],
    /// `tree_domain` of every base leaf (the oracle's own, or the `rv` domain of a registered `R_R`).
    td: u32,
}

/// Z2a: the cells and the codeword rows of a commitment are Secret-derived on the registered
/// weights (`R_R`, `R_A`, `R_H`, `R_Z`): they read back as 0 when the handle drops, on every exit
/// path (an unwind included). The seed (pads, salts) is zeroed too.
impl Drop for Committed {
    fn drop(&mut self) {
        crate::wipe::scrub_vec(&mut self.cells);
        for row in self.codeword.iter_mut() {
            crate::wipe::scrub_vec(row);
        }
        crate::wipe::scrub_bytes(&mut self.seed);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        if scrub_probe_on() {
            let dirty = !crate::wipe::is_zero(&self.cells)
                || self.codeword.iter().any(|r| !crate::wipe::is_zero(r))
                || self.seed.iter().any(|&b| b != 0);
            SCRUB_DROPS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            SCRUB_DIRTY.fetch_add(u64::from(dirty), std::sync::atomic::Ordering::SeqCst);
        }
    }
}

static SCRUB_PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SCRUB_DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SCRUB_DIRTY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn scrub_probe_on() -> bool {
    SCRUB_PROBE.load(std::sync::atomic::Ordering::Relaxed)
}

/// TEST ONLY: turn the read-back of dropped commitments on (it resets the counters). The read-back
/// scans every cell and codeword row, so production never turns it on.
#[doc(hidden)]
pub fn scrub_probe(on: bool) {
    SCRUB_DROPS.store(0, std::sync::atomic::Ordering::SeqCst);
    SCRUB_DIRTY.store(0, std::sync::atomic::Ordering::SeqCst);
    SCRUB_PROBE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// TEST ONLY: `(commitments dropped, of them found nonzero after the scrub)` since [`scrub_probe`].
#[doc(hidden)]
pub fn scrub_counters() -> (u64, u64) {
    (SCRUB_DROPS.load(std::sync::atomic::Ordering::SeqCst), SCRUB_DIRTY.load(std::sync::atomic::Ordering::SeqCst))
}

impl Committed {
    /// TEST ONLY, the unguarded control of the scrub probe: whether the cells hold a nonzero word
    /// BEFORE any scrub; the handle is then leaked (no `Drop`, no scrub).
    #[doc(hidden)]
    pub fn unguarded_dirty_and_leak(self) -> bool {
        let dirty = !crate::wipe::is_zero(&self.cells);
        std::mem::forget(self);
        dirty
    }

    pub fn root(&self) -> Digest {
        self.tree.root()
    }
    pub fn public(&self) -> CommitmentRef {
        CommitmentRef { root: self.root(), shape: self.shape, cfg: self.cfg }
    }
    pub fn codeword(&self) -> &[Vec<u64>] {
        &self.codeword
    }
    pub fn tree(&self) -> &Tree {
        &self.tree
    }
    pub fn salt(&self, q: u64) -> Option<[u8; 32]> {
        self.cfg
            .salted
            .then(|| merkle::leaf_salt(&self.seed, self.cfg.layer, self.cfg.oracle, q))
    }
    pub fn leaf_body(&self, q: u64) -> Vec<u64> {
        self.codeword.iter().map(|row| row[q as usize]).collect()
    }
    pub fn leaf_bytes(&self, q: u64) -> Vec<u8> {
        let s = self.salt(q);
        merkle::leaf_bytes(self.td, s.as_ref(), &u64_bytes(&self.leaf_body(q)))
    }
    /// The committed cells (under H1 with the pads filled in); the H1-K3E
    /// mask holds 3 coordinates per cell, index `3 c + t`.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }
    /// Cell `i` as an element of `E`.
    fn cell<E: ChallengeField>(&self, i: usize) -> E {
        let k = self.cfg.cell_coords();
        if k == 1 { ef(self.cells[i]) } else { e_of(&self.cells[k * i..k * i + k]) }
    }
}

/// An `E` value from its canonical coordinates, `a_0` first.
fn e_of<E: ChallengeField>(c: &[u64]) -> E {
    let b: Vec<B> = c.iter().map(|&v| B::from(v)).collect();
    E::from_coords(&b).expect("DEGREE coordinates")
}

#[cfg(test)]
impl Committed {
    /// The same cells and config over another codeword (malicious-prover tests).
    pub(super) fn with_codeword(&self, codeword: Vec<Vec<u64>>) -> Committed {
        let td = self.td;
        let leaves = (0..codeword[0].len() as u64)
            .map(|q| {
                let body: Vec<u64> = codeword.iter().map(|row| row[q as usize]).collect();
                merkle::leaf_digest(td, self.salt(q).as_ref(), &u64_bytes(&body))
            })
            .collect();
        Committed {
            shape: self.shape,
            cfg: self.cfg,
            cells: self.cells.clone(),
            codeword,
            tree: Tree::build(leaves),
            seed: self.seed,
            td: self.td,
        }
    }
}

#[cfg(test)]
impl Committed {
    /// The same commitment with `root` written over the tree's root: the
    /// opening absorbs `root`, the paths stay the true ones (root forgery).
    pub(crate) fn with_root(mut self, root: Digest) -> Committed {
        let top = self.tree.depth as usize;
        self.tree.levels[top][0] = root;
        self
    }
}

fn u64_bytes(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn e_bytes<E: ChallengeField>(v: &[E]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * 8 * E::DEGREE];
    for (i, x) in v.iter().enumerate() {
        x.write_le(&mut out[i * 8 * E::DEGREE..(i + 1) * 8 * E::DEGREE]);
    }
    out
}

pub(crate) fn check_shape(shape: Shape, p: &Params) -> Result<(), C2pError> {
    if shape.log_m > MAX_LOG_M || shape.log_m > shape.log_n {
        return Err(C2pError::BadInput("log_m"));
    }
    if shape.ell() + p.rate0() > gl::TWO_ADICITY {
        return Err(ParamError::OverTwoAdicity { oracle: "round 0", log_size: shape.ell() + p.rate0() }
            .into());
    }
    Ok(())
}

/// First cell of the pad slot of a data commitment under H1-K3 (mode 3):
/// the top `ZK_PAD_COEFFS` coefficients of every row are the top
/// `ZK_PAD_COEFFS * m` cells, 1 aligned sub-cube.
pub fn pad_start(shape: Shape) -> u64 {
    (1u64 << shape.log_n) - (ZK_PAD_COEFFS as u64) * (shape.m() as u64)
}

/// First cell of the pad slot of a data commitment in any hiding mode: the
/// top aligned `pad_coeffs * m` sub-cube. Under H1-K3E its 8 parts are the
/// 8 aligned 256-blocks of every row (coefficient bits 8..10 select the block).
pub fn try_pad_slot_start(shape: Shape, cfg: CommitCfg) -> Result<u64, C2pError> {
    (1u64 << shape.log_n)
        .checked_sub((cfg.pad_coeffs() as u64) * (shape.m() as u64))
        .ok_or(C2pError::BadInput("row too short for the zk pads"))
}

/// [`try_pad_slot_start`] for callers that checked the shape (names the refusal in the panic).
pub fn pad_slot_start(shape: Shape, cfg: CommitCfg) -> u64 {
    try_pad_slot_start(shape, cfg).expect("row too short for the zk pads")
}

/// Commit `2^log_n` canonical cells as `2^log_m` rows. Under H1 the pad slot
/// of the input must be 0; the pads are drawn from `seed` into it.
pub fn commit(
    cells: &[u64],
    shape: Shape,
    cfg: CommitCfg,
    seed: &[u8; 32],
    p: &Params,
) -> Result<Committed, C2pError> {
    commit_in(cells, shape, cfg, base_tree_domain(cfg.oracle), seed, p)
}

/// [`commit`] with the leaf `tree_domain` given: a registered `R_R` hashes its
/// leaves under `0xC2000005 | rv << 8` (E-16 (2)); every other tree keeps its own.
pub fn commit_in(
    cells: &[u64],
    shape: Shape,
    cfg: CommitCfg,
    td: u32,
    seed: &[u8; 32],
    p: &Params,
) -> Result<Committed, C2pError> {
    check_shape(shape, p)?;
    if cells.len() != 1usize << shape.log_n {
        return Err(C2pError::BadInput("cell count"));
    }
    if cells.iter().any(|&c| c >= gl::P) {
        return Err(C2pError::BadInput("non-canonical cell"));
    }
    if cfg.zk_e && !cfg.zk {
        return Err(C2pError::BadInput("mode"));
    }
    let mut cells = cells.to_vec();
    if cfg.zk {
        if is_mask_oracle(cfg.oracle) {
            return Err(C2pError::BadInput("zk mask: use commit_zk_mask"));
        }
        if !cfg.salted {
            return Err(C2pError::BadInput("zk needs salted leaves"));
        }
        if (1usize << shape.ell()) <= cfg.pad_coeffs() {
            return Err(C2pError::BadInput("row too short for the zk pads"));
        }
        let start = try_pad_slot_start(shape, cfg)? as usize;
        if cells[start..].iter().any(|&c| c != 0) {
            return Err(C2pError::BadInput("pad slot not zero"));
        }
        for (i, c) in cells.iter_mut().enumerate().skip(start) {
            *c = merkle::pad_cell(seed, cfg.layer, cfg.oracle, i as u64);
        }
    }
    commit_cells_in(cells, shape, cfg, td, seed, p)
}

/// The ZK mask commitment of 1 opening: `2^ell_max` coefficients x 4 rows,
/// every cell from `seed` (`oracle` 4, salted, H1).
pub fn commit_zk_mask(ell_max: u32, layer: u32, seed: &[u8; 32], p: &Params) -> Result<Committed, C2pError> {
    let shape = Shape { log_n: ell_max + ZK_MASK_LOG_M, log_m: ZK_MASK_LOG_M };
    check_shape(shape, p)?;
    let cfg = CommitCfg { layer, oracle: ORACLE_ZK_MASK, salted: true, zk: true, zk_e: false };
    let cells = (0..1u64 << shape.log_n).map(|i| merkle::pad_cell(seed, layer, ORACLE_ZK_MASK, i)).collect();
    commit_cells(cells, shape, cfg, seed, p)
}

/// The H1-K3E mask of 1 opening (`oracle` 4): 2 rows of `2^ell_max`
/// GF(p^3) cells, cell `j + 2 i` = coefficient `i` of row `j`; coordinate
/// `t` of cell `c` is `pad_cell(seed, layer, 4, 3 c + t)`. Shape `(ell_max +
/// 1, 1)` counts E cells; a leaf body is 2 E values (6 limbs, 48 B).
pub fn commit_zk_mask_e(ell_max: u32, layer: u32, seed: &[u8; 32], p: &Params) -> Result<Committed, C2pError> {
    commit_mask_e(ell_max, layer, ORACLE_ZK_MASK, seed, p)
}

/// The mask of `O_end` (mode 7): oracle 7, label field [`END_LAYER`], 2 rows
/// of `2^ell_max` GF(p^3) cells; coordinate `t` of cell `c` is
/// `pad_cell(seed, 0x00010000, 7, 3 c + t)` (11.4 (d)).
pub fn commit_end_mask(ell_max: u32, seed: &[u8; 32], p: &Params) -> Result<Committed, C2pError> {
    commit_mask_e(ell_max, END_LAYER, ORACLE_END_MASK, seed, p)
}

/// The mask of the joint registration opening (mode 7): oracle 13, label field [`END_LAYER`], same
/// shape and cell rule as the mask of `O_end`. The retired id 14 is refused.
pub fn commit_reg_mask(ell_max: u32, oracle: u32, seed: &[u8; 32], p: &Params) -> Result<Committed, C2pError> {
    if oracle != ORACLE_REG_MASK_JOINT {
        return Err(C2pError::BadInput("oracle id"));
    }
    commit_mask_e(ell_max, END_LAYER, oracle, seed, p)
}

fn commit_mask_e(ell_max: u32, layer: u32, oracle: u32, seed: &[u8; 32], p: &Params) -> Result<Committed, C2pError> {
    let lm = zk_e_log_m();
    let shape = Shape { log_n: ell_max + lm, log_m: lm };
    check_shape(shape, p)?;
    let cfg = CommitCfg { layer, oracle, salted: true, zk: true, zk_e: true };
    let n = (E_CELL_COORDS as u64) << shape.log_n;
    let cells = (0..n).map(|i| merkle::pad_cell(seed, layer, oracle, i)).collect();
    commit_cells(cells, shape, cfg, seed, p)
}

fn commit_cells(cells: Vec<u64>, shape: Shape, cfg: CommitCfg, seed: &[u8; 32], p: &Params) -> Result<Committed, C2pError> {
    commit_cells_in(cells, shape, cfg, base_tree_domain(cfg.oracle), seed, p)
}

fn commit_cells_in(cells: Vec<u64>, shape: Shape, cfg: CommitCfg, td: u32, seed: &[u8; 32], p: &Params) -> Result<Committed, C2pError> {
    check_base_domain_id(cfg.oracle)?;
    if is_end_oracle(cfg.oracle) || is_reg_oracle(cfg.oracle) {
        if cfg.layer != END_LAYER {
            return Err(C2pError::BadInput("layer"));
        }
    } else if cfg.layer > MAX_LAYER {
        return Err(C2pError::BadInput("layer"));
    }
    let (m, k) = (shape.m(), cfg.cell_coords());
    assert_eq!(cells.len(), k << shape.log_n, "cells per coordinate");
    let d = shape.ell() + p.rate0();
    // Codeword row k j + t encodes coordinate t of row j (leaf body order).
    let codeword: Vec<Vec<u64>> = (0..m * k)
        .map(|jt| {
            let (j, t) = (jt / k, jt % k);
            let row: Vec<u64> = (0..1usize << shape.ell()).map(|i| cells[k * (j + m * i) + t]).collect();
            gl::encode_leaf_order(&row, d)
        })
        .collect();
    let leaves: Vec<Digest> = (0..1u64 << d)
        .map(|q| {
            let body: Vec<u64> = codeword.iter().map(|row| row[q as usize]).collect();
            let s = cfg.salted.then(|| merkle::leaf_salt(seed, cfg.layer, cfg.oracle, q));
            merkle::leaf_digest(td, s.as_ref(), &u64_bytes(&body))
        })
        .collect();
    Ok(Committed { shape, cfg, cells, codeword, tree: Tree::build(leaves), seed: *seed, td })
}

/// 1 opened leaf.
#[derive(Clone, Debug, PartialEq)]
pub struct LeafOpen<T> {
    pub index: u64,
    pub salt: Option<[u8; 32]>,
    pub body: Vec<T>,
    pub path: Vec<Digest>,
}

/// The opening proof. Field order is the wire order of [`Opening::to_bytes`].
#[derive(Clone, Debug, PartialEq)]
pub struct Opening<E> {
    /// H1 only: the values of the 3 ZK mask claims (empty otherwise).
    pub zk_vals: Vec<E>,
    /// Reduction sum-check: `ell_max` rounds of `s(0), s(1), s(2)`.
    pub sc_reduce: Vec<[E; 3]>,
    /// `u_j` per row, commitment-major.
    pub row_vals: Vec<E>,
    /// Roots of tail oracles `g_1 .. g_M`.
    pub tail_roots: Vec<Digest>,
    /// OOD answers per tail oracle.
    pub ood_ans: Vec<Vec<E>>,
    /// The final message, `2^final_msg` values.
    pub final_msg: Vec<E>,
    /// `fold` rounds per tail oracle, then `final_msg` final rounds.
    pub sc_tail: Vec<[E; 3]>,
    /// Per base commitment: unique leaves, ascending index.
    pub base_open: Vec<Vec<LeafOpen<u64>>>,
    /// Per tail oracle: unique leaves, ascending index.
    pub tail_open: Vec<Vec<LeafOpen<E>>>,
}

impl<E: ChallengeField> Opening<E> {
    /// The wire form: every count is derivable from public shapes and the
    /// transcript, so no length is sent; leaf indices are not sent.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = e_bytes(&self.zk_vals);
        for s in &self.sc_reduce {
            v.extend(e_bytes(s));
        }
        v.extend(e_bytes(&self.row_vals));
        for r in &self.tail_roots {
            v.extend_from_slice(r);
        }
        for a in &self.ood_ans {
            v.extend(e_bytes(a));
        }
        v.extend(e_bytes(&self.final_msg));
        for s in &self.sc_tail {
            v.extend(e_bytes(s));
        }
        for leaves in &self.base_open {
            for l in leaves {
                if let Some(s) = &l.salt {
                    v.extend_from_slice(s);
                }
                v.extend(u64_bytes(&l.body));
                for d in &l.path {
                    v.extend_from_slice(d);
                }
            }
        }
        for leaves in &self.tail_open {
            for l in leaves {
                if let Some(s) = &l.salt {
                    v.extend_from_slice(s);
                }
                v.extend(e_bytes(&l.body));
                for d in &l.path {
                    v.extend_from_slice(d);
                }
            }
        }
        v
    }

    /// Bytes with pruned multiproofs instead of 1 full path per leaf.
    pub fn pruned_bytes(&self) -> usize {
        let full = self.to_bytes().len();
        let mut sets: Vec<(Vec<u64>, usize)> = Vec::new();
        for l in &self.base_open {
            sets.push((l.iter().map(|x| x.index).collect(), l.first().map_or(0, |x| x.path.len())));
        }
        for l in &self.tail_open {
            sets.push((l.iter().map(|x| x.index).collect(), l.first().map_or(0, |x| x.path.len())));
        }
        let (mut paths, mut pruned) = (0usize, 0usize);
        for (qs, depth) in sets {
            paths += qs.len() * depth * 32;
            pruned += merkle::multiproof_siblings(depth as u32, &qs) * 32;
        }
        full - paths + pruned
    }
}

// ---------------------------------------------------------------- helpers

fn ef<E: ChallengeField>(x: u64) -> E {
    E::from_base(B::from(x))
}

pub(super) fn round_poly<E: ChallengeField>(a: &[E], b: &[E]) -> [E; 3] {
    let mut s = [E::zero(); 3];
    for (pa, pb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        s[0] += pa[0] * pb[0];
        s[1] += pa[1] * pb[1];
        let a2 = pa[1].double() - pa[0];
        let b2 = pb[1].double() - pb[0];
        s[2] += a2 * b2;
    }
    s
}

pub(super) fn fold_lowest<E: ChallengeField>(a: &mut Vec<E>, r: E) {
    let h: Vec<E> = a.chunks_exact(2).map(|p| p[0] + r * (p[1] - p[0])).collect();
    *a = h;
}

pub(super) fn interp3<E: ChallengeField>(s: &[E; 3], r: E) -> E {
    interp_at(s, r).expect("3 points")
}

/// eq-basis MLE of a table at `z` (little-endian).
pub(super) fn mle<E: ChallengeField>(t: &[E], z: &[E]) -> E {
    assert_eq!(t.len(), 1usize << z.len());
    let mut cur = t.to_vec();
    for &r in z {
        fold_lowest(&mut cur, r);
    }
    cur[0]
}

fn horner_e<E: ChallengeField>(t: &[E], y: E) -> E {
    t.iter().rev().fold(E::zero(), |acc, &c| acc * y + c)
}

/// `prod_b (1 - X_b + X_b y^(2^b))` at `x`.
fn pow_weight<E: ChallengeField>(y: E, x: &[E]) -> E {
    let mut acc = E::one();
    let mut yp = y;
    for &xb in x {
        acc *= E::one() - xb + xb * yp;
        yp = yp.square();
    }
    acc
}

fn eq1<E: ChallengeField>(a: E, x: E) -> E {
    a * x + (E::one() - a) * (E::one() - x)
}

pub(super) fn gamma_powers<E: ChallengeField>(g: E, n: usize) -> Vec<E> {
    let mut v = Vec::with_capacity(n);
    let mut c = E::one();
    for _ in 0..n {
        v.push(c);
        c *= g;
    }
    v
}

/// Canonical claim order: offset, then log_size, point bytes, value bytes.
pub(super) fn canonical_order<E: ChallengeField>(cs: &[Claim<E>]) -> Vec<usize> {
    let key = |c: &Claim<E>| (c.slot.offset, c.slot.log_size, e_bytes(&c.point), e_bytes(&[c.value]));
    let mut idx: Vec<usize> = (0..cs.len()).collect();
    idx.sort_by_key(|&i| key(&cs[i]));
    idx
}

pub(super) fn check_claims<E: ChallengeField>(shape: Shape, cs: &[Claim<E>]) -> Result<(), C2pError> {
    for c in cs {
        let ls = c.slot.log_size;
        if ls > shape.log_n || c.point.len() != ls as usize {
            return Err(C2pError::BadInput("slot size or point length"));
        }
        if c.slot.offset & ((1u64 << ls) - 1) != 0 || (c.slot.offset >> ls) >= (1u64 << (shape.log_n - ls)) {
            return Err(C2pError::BadInput("slot not aligned or outside"));
        }
    }
    Ok(())
}

/// The point of ZK mask claim `k < 3` on `n` variables: every coordinate is
/// `ZK_POINT_COORDS[k]` in `E = GF(p)[X]/(X^3 - 7)` (public constants).
pub fn zk_point<E: ChallengeField>(k: usize, n: u32) -> Vec<E> {
    let c: Vec<B> = ZK_POINT_COORDS[k].iter().map(|&v| B::from(v)).collect();
    vec![E::from_coords(&c).expect("3 coordinates"); n as usize]
}

/// The full claim lists of an opening. Without H1 they are `claims` and
/// `vals` must be empty. Under H1 the ZK mask's list comes in empty and is
/// filled with the 3 mask claims, values `vals`.
fn with_zk_claims<E: ChallengeField>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    vals: &[E],
) -> Result<Vec<Vec<Claim<E>>>, C2pError> {
    if E::FIELD_ID != C2P_FIELD_ID {
        return Err(C2pError::BadInput("field_id"));
    }
    if refs.is_empty() || refs.len() != claims.len() {
        return Err(C2pError::BadInput("commitment count"));
    }
    if refs.iter().any(|r| r.cfg.zk_e && !r.cfg.zk) {
        return Err(C2pError::BadInput("mode"));
    }
    let mut out = claims.to_vec();
    if !refs[0].cfg.zk {
        return if vals.is_empty() { Ok(out) } else { Err(C2pError::Refused("shape")) };
    }
    let x = refs.iter().position(|r| is_mask_oracle(r.cfg.oracle)).ok_or(C2pError::BadInput("zk mask missing"))?;
    if !claims[x].is_empty() {
        return Err(C2pError::BadInput("zk mask claims are built, not given"));
    }
    if vals.len() != zk_k() {
        return Err(C2pError::Refused("shape"));
    }
    let n = refs[x].shape.log_n;
    out[x] = (0..zk_k())
        .map(|k| Claim { slot: Subcube { offset: 0, log_size: n }, point: zk_point(k, n), value: vals[k] })
        .collect();
    Ok(out)
}

/// The prover's mask claim values (empty without H1), then the full lists.
fn zk_prover_claims<E: ChallengeField>(
    coms: &[&Committed],
    claims: &[Vec<Claim<E>>],
) -> Result<(Vec<Vec<Claim<E>>>, Vec<E>), C2pError> {
    let refs: Vec<CommitmentRef> = coms.iter().map(|c| c.public()).collect();
    let mut vals = Vec::new();
    if E::FIELD_ID == C2P_FIELD_ID && coms.first().map_or(false, |c| c.cfg.zk) {
        if let Some(m) = coms.iter().find(|c| is_mask_oracle(c.cfg.oracle)) {
            for k in 0..zk_k() {
                let eq = eq_weights_serial(&zk_point::<E>(k, m.shape.log_n));
                vals.push(eq.iter().enumerate().map(|(x, e)| *e * m.cell::<E>(x)).sum());
            }
        }
    }
    let full = with_zk_claims(&refs, claims, &vals)?;
    Ok((full, vals))
}

/// 1 term of a linear claim (spec v1.4.1 11.6 (b)): `coef * sum_x
/// cell_oracle[offset + x] eq(point, x)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinTerm<E> {
    pub oracle: u32,
    pub slot: Subcube,
    pub point: Vec<E>,
    pub coef: E,
}

/// A linear claim of `O_end`: `sum_terms = value`, 1 value and 1 power of
/// `gamma`. Terms sit on oracles 5 and 6 (never 7).
#[derive(Clone, Debug, PartialEq)]
pub struct LinClaim<E> {
    pub terms: Vec<LinTerm<E>>,
    pub value: E,
}

/// `u32 oracle ++ u64 offset ++ u32 log_size ++ pt ++ coef`.
fn lin_term_bytes<E: ChallengeField>(t: &LinTerm<E>) -> Vec<u8> {
    let mut v = t.oracle.to_le_bytes().to_vec();
    v.extend_from_slice(&t.slot.offset.to_le_bytes());
    v.extend_from_slice(&t.slot.log_size.to_le_bytes());
    v.extend(e_bytes(&t.point));
    v.extend(e_bytes(&[t.coef]));
    v
}

/// The canonical encoding of 1 linear claim: `u32 n_terms ++` terms sorted
/// by their bytes (unsigned, lexicographic) `++ value`. Returns the bytes
/// and the term order.
fn lin_claim_bytes<E: ChallengeField>(c: &LinClaim<E>) -> (Vec<u8>, Vec<usize>) {
    let tb: Vec<Vec<u8>> = c.terms.iter().map(lin_term_bytes).collect();
    let mut ord: Vec<usize> = (0..tb.len()).collect();
    ord.sort_by(|&a, &b| tb[a].cmp(&tb[b]));
    let mut v = (c.terms.len() as u32).to_le_bytes().to_vec();
    for &i in &ord {
        v.extend_from_slice(&tb[i]);
    }
    v.extend(e_bytes(&[c.value]));
    (v, ord)
}

/// The canonical bytes of 1 linear claim (KAT lines, byte gates).
pub fn lin_claim_encoding<E: ChallengeField>(c: &LinClaim<E>) -> Vec<u8> {
    lin_claim_bytes(c).0
}

/// The linear claims in canonical order: sorted by their encoded bytes.
pub fn lin_canonical_order<E: ChallengeField>(lin: &[LinClaim<E>]) -> Vec<usize> {
    let bytes: Vec<Vec<u8>> = lin.iter().map(|c| lin_claim_bytes(c).0).collect();
    let mut ord: Vec<usize> = (0..lin.len()).collect();
    ord.sort_by(|&a, &b| bytes[a].cmp(&bytes[b]));
    ord
}

/// What T1-T3 give both sides.
struct Pre<E> {
    sched: Schedule,
    /// Gamma power per single claim (build order), as before.
    coefs: Vec<Vec<E>>,
    /// Per commitment: its single claims, then 1 pseudo claim per linear
    /// term (value unused), with the weights of both (for the weight table).
    wcs: Vec<Vec<Claim<E>>>,
    wcoefs: Vec<Vec<E>>,
    target: E,
    gamma: E,
    n_lin: usize,
}

/// Input checks of the linear claims of `O_end` and registration openings, before any event.
pub(super) fn check_lin<E: ChallengeField>(refs: &[CommitmentRef], lin: &[LinClaim<E>]) -> Result<(), C2pError> {
    let is_reg_joint = refs.iter().any(|r| is_reg_oracle(r.cfg.oracle))
        && refs.iter().any(|r| r.cfg.oracle == ORACLE_REG_MASK_JOINT);
    for c in lin {
        if c.terms.len() < 2 {
            return Err(C2pError::Refused("linear claim with fewer than 2 terms"));
        }
        for (i, t) in c.terms.iter().enumerate() {
            if c.terms[..i].iter().any(|u| u.oracle == t.oracle && u.slot == t.slot && u.point == t.point) {
                return Err(C2pError::Refused("linear claim with a repeated term"));
            }
        }
        for t in &c.terms {
            if is_mask_oracle(t.oracle) {
                return Err(C2pError::Refused("linear claim term on the mask"));
            }
            let r = refs.iter().find(|r| r.cfg.oracle == t.oracle).ok_or(C2pError::BadInput("linear claim term oracle"))?;
            check_claims(r.shape, &[Claim { slot: t.slot, point: t.point.clone(), value: t.coef }])?;
            // Real registration R_R (ORACLE_MODEL, (31, 6)) has 1 pad source (k_R); the R-WRANGE
            // whole-cube (0, 31) linear term in RegOpen::Joint is counted in Z-L0 (d') (65,473 <=
            // 65,536, enforced by PT-66 charge_open). Matches c2p_verify::verify::schedule_in.
            let allow_reg_rr_whole_cube = is_reg_joint
                && r.cfg.oracle == ORACLE_MODEL
                && r.shape.log_n == 31
                && r.shape.log_m == 6;
            if r.cfg.zk
                && t.slot.offset + (1u64 << t.slot.log_size) > try_pad_slot_start(r.shape, r.cfg)?
                && !(allow_reg_rr_whole_cube && t.slot.offset == 0 && t.slot.log_size == r.shape.log_n)
            {
                return Err(C2pError::BadInput("claim on the pad slot"));
            }
        }
    }
    Ok(())
}

/// Common start of open and verify: every input check before the first
/// transcript event, then T1-T3. `lin` is the list of linear claims (only
/// in `O_end`, built by the verifier from its own transcript).
fn preamble<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Pre<E>, C2pError> {
    if E::FIELD_ID != C2P_FIELD_ID {
        return Err(C2pError::BadInput("field_id"));
    }
    if refs.is_empty() || refs.len() != claims.len() {
        return Err(C2pError::BadInput("commitment count"));
    }
    let (layer, salted, zk, zk_e) = (refs[0].cfg.layer, refs[0].cfg.salted, refs[0].cfg.zk, refs[0].cfg.zk_e);

    let reg = refs.iter().any(|r| is_reg_oracle(r.cfg.oracle));
    let end = reg || is_end_oracle(refs[0].cfg.oracle);
    let (lo, top) = if reg {
        (ORACLE_MODEL, ORACLE_REG_MASK_NORM)
    } else if end {
        (ORACLE_MODEL, if zk { ORACLE_END_MASK } else { ORACLE_BOUNDARY })
    } else {
        (ORACLE_MAIN, if zk { ORACLE_ZK_MASK } else { ORACLE_EXP_Y })
    };
    if zk_e && !zk {
        return Err(C2pError::BadInput("mode"));
    }
    if reg && !(zk && zk_e) {
        return Err(C2pError::BadInput("registration opening needs mode 7"));
    }
    for r in refs {
        check_shape(r.shape, p)?;
        if r.cfg.layer != layer || r.cfg.salted != salted || r.cfg.zk != zk || r.cfg.zk_e != zk_e {
            return Err(C2pError::BadInput("batch config"));
        }
        if !(lo..=top).contains(&r.cfg.oracle) || (reg && r.cfg.oracle != ORACLE_MODEL && !is_reg_oracle(r.cfg.oracle)) {
            return Err(C2pError::BadInput("oracle id"));
        }
    }
    if end {
        if layer != END_LAYER {
            return Err(C2pError::BadInput("layer"));
        }
    } else {
        if layer > MAX_LAYER {
            return Err(C2pError::BadInput("layer"));
        }
        if !lin.is_empty() {
            return Err(C2pError::BadInput("linear claim outside the proof-end opening"));
        }
    }
    for i in 0..refs.len() {
        for j in 0..i {
            if refs[i].cfg.oracle == refs[j].cfg.oracle {
                return Err(C2pError::BadInput("duplicate oracle id"));
            }
        }
    }
    for (r, cs) in refs.iter().zip(claims) {
        check_claims(r.shape, cs)?;
    }
    if end {
        check_lin(refs, lin)?;
        for (r, cs) in refs.iter().zip(claims) {
            let lin_terms = lin.iter().flat_map(|c| &c.terms).filter(|t| t.oracle == r.cfg.oracle).count();
            if cs.is_empty() && lin_terms == 0 && !is_mask_oracle(r.cfg.oracle) {
                return Err(C2pError::BadInput("commitment with 0 claims"));
            }
            if zk && r.cfg.oracle == ORACLE_MODEL && !cs.is_empty() {
                return Err(C2pError::Refused("weight claim in clear"));
            }
        }
    } else {
        for cs in claims {
            if cs.is_empty() {
                return Err(C2pError::BadInput("commitment with 0 claims"));
            }
        }
    }
    if zk {
        check_zk(refs, claims, salted, p)?;
    }
    let ell_max = refs.iter().map(|r| r.shape.ell()).max().expect("non-empty");
    // P-PCS1: the stretch keeps the distance only in unique decoding.
    if p.regime() != Regime::Unique && refs.iter().any(|r| r.shape.ell() != ell_max) {
        return Err(C2pError::BadInput("stretch needs unique decoding"));
    }
    let sched = params::schedule(ell_max, p)?;
    let mut open = p.bytes();
    open.extend_from_slice(&(refs.len() as u32).to_le_bytes());
    for r in refs {
        open.extend_from_slice(&r.root);
        for x in [r.shape.log_n, r.shape.log_m, r.cfg.layer, r.cfg.oracle] {
            open.extend_from_slice(&x.to_le_bytes());
        }
        open.push(r.cfg.mode());
    }
    tr.absorb(tags::OPEN, &open);
    // The linear section sits before the mask section (after the last data
    // section when there is no mask).
    let lin_at = refs.iter().position(|r| is_mask_oracle(r.cfg.oracle)).unwrap_or(refs.len());
    let lin_ord = lin_canonical_order(lin);
    let mut buf = Vec::new();
    let mut orders = Vec::with_capacity(refs.len());
    for (i, cs) in claims.iter().enumerate() {
        if end && i == lin_at {
            lin_section(lin, &lin_ord, &mut buf);
        }
        let ord = canonical_order(cs);
        buf.extend_from_slice(&(cs.len() as u32).to_le_bytes());
        for &i in &ord {
            let c = &cs[i];
            buf.extend_from_slice(&c.slot.offset.to_le_bytes());
            buf.extend_from_slice(&c.slot.log_size.to_le_bytes());
            buf.extend(e_bytes(&c.point));
            buf.extend(e_bytes(&[c.value]));
        }
        orders.push(ord);
    }
    if end && lin_at == refs.len() {
        lin_section(lin, &lin_ord, &mut buf);
    }
    tr.absorb(tags::CLAIMS, &buf);
    let gamma = E::challenge(tr, tags::GAMMA);
    let total: usize = claims.iter().map(|c| c.len()).sum::<usize>() + lin.len();
    let gp = gamma_powers(gamma, total);
    let mut coefs = Vec::with_capacity(refs.len());
    let mut wcs: Vec<Vec<Claim<E>>> = claims.to_vec();
    let mut wcoefs: Vec<Vec<E>> = Vec::with_capacity(refs.len());
    let mut target = E::zero();
    let mut g = 0usize;
    let take_lin = |g: &mut usize, target: &mut E, wcs: &mut Vec<Vec<Claim<E>>>, wcoefs: &mut Vec<Vec<E>>| {
        for &j in &lin_ord {
            let c = &lin[j];
            *target += gp[*g] * c.value;
            for t in &c.terms {
                let x = refs.iter().position(|r| r.cfg.oracle == t.oracle).expect("checked");
                wcs[x].push(Claim { slot: t.slot, point: t.point.clone(), value: E::zero() });
                wcoefs[x].push(gp[*g] * t.coef);
            }
            *g += 1;
        }
    };
    for (i, (cs, ord)) in claims.iter().zip(&orders).enumerate() {
        if end && i == lin_at {
            take_lin(&mut g, &mut target, &mut wcs, &mut wcoefs);
        }
        let mut cv = vec![E::zero(); cs.len()];
        for &i in ord {
            cv[i] = gp[g];
            target += gp[g] * cs[i].value;
            g += 1;
        }
        wcoefs.push(cv.clone());
        coefs.push(cv);
    }
    if end && lin_at == refs.len() {
        take_lin(&mut g, &mut target, &mut wcs, &mut wcoefs);
    }
    Ok(Pre { sched, coefs, wcs, wcoefs, target, gamma, n_lin: lin.len() })
}

/// `u32 n_lin ++` the linear claims in canonical order.
fn lin_section<E: ChallengeField>(lin: &[LinClaim<E>], ord: &[usize], buf: &mut Vec<u8>) {
    buf.extend_from_slice(&(lin.len() as u32).to_le_bytes());
    for &j in ord {
        buf.extend(lin_claim_bytes(&lin[j]).0);
    }
}

/// Test-only 4-tuple view of [`preamble`] for layer openings.
#[cfg(test)]
pub(super) fn preamble_t<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &mut F,
) -> Result<(Schedule, Vec<Vec<E>>, E, E), C2pError> {
    let pre = preamble(refs, claims, &[], p, tr)?;
    Ok((pre.sched, pre.coefs, pre.target, pre.gamma))
}

/// R4 (spec 10.21, normative): the mask claims are the last of T2 and take
/// `gamma^N_d`, `gamma^(N_d + 1)`, ... in T2 order, `N_d` = data claims.
/// `claims` and `coefs` are in build order (`X`, `X^2`, `X + X^2`).
#[cfg(test)]
pub(super) fn check_r4<E: ChallengeField>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    coefs: &[Vec<E>],
    gamma: E,
) -> Result<(), C2pError> {
    check_r4_lin(refs, claims, coefs, gamma, 0)
}

/// [`check_r4`] with `n_lin` linear claims before the mask section (`O_end`).
pub(super) fn check_r4_lin<E: ChallengeField>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    coefs: &[Vec<E>],
    gamma: E,
    n_lin: usize,
) -> Result<(), C2pError> {
    let bad = C2pError::Refused("zk mask gamma powers");
    let x = refs.iter().position(|r| is_mask_oracle(r.cfg.oracle)).ok_or(bad.clone())?;
    let n_d: usize = claims.iter().enumerate().filter(|&(i, _)| i != x).map(|(_, c)| c.len()).sum::<usize>() + n_lin;
    let mut g = E::one();
    for _ in 0..n_d {
        g *= gamma;
    }
    let order: Vec<usize> = ZK_T2_ORDER.iter().copied().filter(|&k| k < claims[x].len()).collect();
    if coefs[x].len() != claims[x].len() || order.len() != claims[x].len() {
        return Err(bad);
    }
    for k in order {
        if coefs[x][k] != g {
            return Err(bad);
        }
        g *= gamma;
    }
    Ok(())
}

/// H1 input rules: salted leaves; exactly 1 ZK mask with `m = 4` (H1-K3E:
/// 2 rows of E cells) and `ell` = the largest data `ell` carrying the 3 mask
/// claims; `ell_max >= 25` (H1-K3) or `>= 19` (H1-K3E), and `<= 25`; every
/// data row longer than its pads; no data claim on a pad slot.
fn check_zk<E: ChallengeField>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    salted: bool,
    p: &Params,
) -> Result<(), C2pError> {
    if !salted {
        return Err(C2pError::BadInput("zk needs salted leaves"));
    }
    let x = refs.iter().position(|r| is_mask_oracle(r.cfg.oracle)).ok_or(C2pError::BadInput("zk mask missing"))?;
    if refs.len() < 2 {
        return Err(C2pError::BadInput("zk mask alone"));
    }
    // The 3 masks of a K = 1 fallback layer would share cells (no opening
    // index in the labels), so a hiding opening carries main, cast Y, exp Y.
    // The joint registration opening reads 5 oracles (`R_R`, `R_A`, `R_H`, `R_Z`, mask 13).
    let want_len = match refs[x].cfg.oracle {
        ORACLE_REG_MASK_JOINT => 5,
        o if is_end_oracle(o) => 3,
        _ => 4,
    };
    if hiding_scope_rules(p) && refs.len() != want_len {
        return Err(C2pError::BadInput("hiding opening under the K = 1 fallback"));
    }
    let data_ell = refs.iter().filter(|r| !is_mask_oracle(r.cfg.oracle)).map(|r| r.shape.ell()).max();
    let ms = refs[x].shape;
    let zk_e = refs[x].cfg.zk_e;
    let mask_log_m = if zk_e { zk_e_log_m() } else { ZK_MASK_LOG_M };
    if ms.log_m != mask_log_m || Some(ms.ell()) != data_ell {
        return Err(C2pError::BadInput("zk mask shape"));
    }
    if hiding_scope_rules(p) {
        if zk_e && ms.ell() < ZK_E_MIN_ELL {
            return Err(C2pError::BadInput("hiding opening below the H1-K3E floor"));
        }
        if !zk_e && ms.ell() < ZK_MIN_ELL {
            return Err(C2pError::BadInput("hiding opening below the H1-K3 floor"));
        }
        if zk_e && ms.ell() > ZK_MAX_ELL {
            return Err(C2pError::BadInput("hiding opening above the H1-K3E ceiling"));
        }
        if !zk_e && ms.ell() > ZK_MAX_ELL {
            return Err(C2pError::BadInput("hiding opening above the H1-K3 ceiling"));
        }
    }
    // Internal invariant: `with_zk_claims` built this list; no input reaches it.
    let n = ms.log_n;
    let want: Vec<(Subcube, Vec<E>)> = (0..zk_k()).map(|k| (Subcube { offset: 0, log_size: n }, zk_point(k, n))).collect();
    if claims[x].len() != want.len() || claims[x].iter().zip(&want).any(|(c, w)| c.slot != w.0 || c.point != w.1) {
        return Err(C2pError::BadInput("zk mask claims"));
    }
    for (r, cs) in refs.iter().zip(claims).filter(|(r, _)| !is_mask_oracle(r.cfg.oracle)) {
        if (1usize << r.shape.ell()) <= r.cfg.pad_coeffs() {
            return Err(C2pError::BadInput("row too short for the zk pads"));
        }
        let start = try_pad_slot_start(r.shape, r.cfg)?;
        if cs.iter().any(|c| c.slot.offset + (1u64 << c.slot.log_size) > start) {
            return Err(C2pError::BadInput("claim on the pad slot"));
        }
    }
    Ok(())
}

/// `W^X` as a full table over the cell index.
fn weight_table<E: ChallengeField>(shape: Shape, cs: &[Claim<E>], coefs: &[E]) -> Vec<E> {
    let mut w = vec![E::zero(); 1usize << shape.log_n];
    for (c, &g) in cs.iter().zip(coefs) {
        let eq = eq_weights_serial(&c.point);
        let off = c.slot.offset as usize;
        for (x, e) in eq.into_iter().enumerate() {
            w[off + x] += g * e;
        }
    }
    w
}

/// `W^X~(j, r_msg)` for every row `j` (verifier side).
fn weight_rows<E: ChallengeField>(shape: Shape, cs: &[Claim<E>], coefs: &[E], r_msg: &[E]) -> Vec<E> {
    let mu = shape.log_m as usize;
    let mut out = vec![E::zero(); shape.m()];
    for (c, &g) in cs.iter().zip(coefs) {
        let a = |v: usize| -> E {
            if v < c.point.len() { c.point[v] } else { ef(((c.slot.offset >> v) & 1) as u64) }
        };
        let mut hi = g;
        for v in mu..shape.log_n as usize {
            hi *= eq1(a(v), r_msg[v - mu]);
        }
        let lo: Vec<E> = (0..mu).map(a).collect();
        for (j, e) in eq_weights_serial(&lo).into_iter().enumerate() {
            out[j] += hi * e;
        }
    }
    out
}

/// A product-form weight term on `h_1`'s variables from `start` on.
#[derive(Clone, Debug)]
enum Term<E> {
    Eq(Vec<E>),
    Pow(E, usize),
}

fn eval_terms<E: ChallengeField>(terms: &[(E, Term<E>)], x: &[E]) -> E {
    terms.iter().fold(E::zero(), |acc, (c, t)| {
        acc + *c
            * match t {
                Term::Eq(r) => crate::goldilocks::eq_eval(r, x),
                Term::Pow(y, start) => pow_weight(*y, &x[*start..]),
            }
    })
}

/// A committed tail oracle (prover side).
struct TailCommit<E> {
    leaf_log: u32,
    /// `rows[t][q]`, `t < 2^fold`.
    rows: Vec<Vec<E>>,
    tree: Tree,
    salts: Vec<Option<[u8; 32]>>,
}

fn tail_body<E: ChallengeField>(rows: &[Vec<E>], q: usize) -> Vec<E> {
    rows.iter().map(|r| r[q]).collect()
}

fn commit_tail<E: ChallengeField>(
    h: &[E],
    fold: u32,
    leaf_log: u32,
    round: u32,
    layer: u32,
    seed: Option<&[u8; 32]>,
) -> TailCommit<E> {
    let w = 1usize << fold;
    let k = E::DEGREE;
    let mut rows = Vec::with_capacity(w);
    for t in 0..w {
        let coeffs: Vec<E> = h.iter().skip(t).step_by(w).copied().collect();
        let enc: Vec<Vec<u64>> = (0..k)
            .map(|c| {
                let col: Vec<u64> = coeffs.iter().map(|e| canon(e.coords()[c])).collect();
                gl::encode_leaf_order(&col, leaf_log)
            })
            .collect();
        let row: Vec<E> = (0..1usize << leaf_log)
            .map(|q| {
                let cs: Vec<B> = (0..k).map(|c| B::from(enc[c][q])).collect();
                E::from_coords(&cs).expect("DEGREE coordinates")
            })
            .collect();
        rows.push(row);
    }
    let td = tail_tree_domain_o(opening_index(layer), round);
    let salts: Vec<Option<[u8; 32]>> = (0..1u64 << leaf_log)
        .map(|q| seed.map(|s| merkle::leaf_salt(s, layer, TAIL_ORACLE_BASE + round, q)))
        .collect();
    let leaves = (0..1usize << leaf_log)
        .map(|q| merkle::leaf_digest(td, salts[q].as_ref(), &e_bytes(&tail_body(&rows, q))))
        .collect();
    TailCommit { leaf_log, rows, tree: Tree::build(leaves), salts }
}

fn sorted_unique(v: &[u64]) -> Vec<u64> {
    let mut u = v.to_vec();
    u.sort_unstable();
    u.dedup();
    u
}

/// F-3 (LEN-1, CC-35): the leaves that 1 opening carries for the draws `v`, ascending. Exact
/// statement byte `0xF6`: 1 record per draw, repeats kept, so the length depends on the draw
/// count only. Every other byte: the distinct leaves (`sorted_unique`), the `0x04`, `0xF4`, and
/// `0xF5` bytes do not move. The byte is the decoder key (`masked_port::statement_byte`), else the
/// byte the process adopted. Separate author from `c2p_verify::verify::opened_set_core`.
fn opened_leaves_core(applies: &dyn Fn(u8) -> bool, stmt: u8, v: &[u64]) -> Vec<u64> {
    if applies(stmt) {
        let mut u = v.to_vec();
        u.sort_unstable();
        return u;
    }
    sorted_unique(v)
}

fn opened_leaves(v: &[u64]) -> Vec<u64> {
    let key = crate::resident::reduce::masked_port::statement_byte();
    let stmt = if key != 0 { key } else { crate::skel::stmt_version() };
    opened_leaves_core(&zkml_verifier::fasr_next::is_v6zk, stmt, v)
}

fn tensor_eq<E: ChallengeField>(beta: &[E]) -> Vec<E> {
    eq_weights_serial(beta)
}

// ---------------------------------------------------------------- prover

/// The prefix messages of 1 opening (T2 values, T4, T5).
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixMsgs<E> {
    pub zk_vals: Vec<E>,
    pub sc_reduce: Vec<[E; 3]>,
    pub row_vals: Vec<E>,
}

/// The prover state after T6 (`alpha_l`): the folded polynomial `h` (all
/// rows of the opening, powers of `alpha`), its point `r` and its claim `v`.
#[derive(Clone, Debug)]
pub struct PrefixState<E> {
    pub h: Vec<E>,
    pub r: Vec<E>,
    pub v: E,
    pub alpha: E,
    sched: Schedule,
}

/// The messages after T6 (T7-T11, or a group end first).
#[derive(Clone, Debug, PartialEq)]
pub struct Rest<E> {
    pub tail_roots: Vec<Digest>,
    pub ood_ans: Vec<Vec<E>>,
    pub final_msg: Vec<E>,
    pub sc_tail: Vec<[E; 3]>,
    pub base_open: Vec<Vec<LeafOpen<u64>>>,
    pub tail_open: Vec<Vec<LeafOpen<E>>>,
}

/// Open `coms` (1 layer, 1 seed) at `claims[x]` for commitment `x`.
pub fn open<E: ChallengeField, F: FsChain>(
    coms: &[&Committed],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &mut F,
) -> Result<Opening<E>, C2pError> {
    open_lin(coms, claims, &[], p, tr)
}

/// [`open`] with linear claims (`O_end` only; they come from the caller's
/// own transcript, in any order: T2 sorts them).
pub fn open_lin<E: ChallengeField, F: FsChain>(
    coms: &[&Committed],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Opening<E>, C2pError> {
    let (pm, st) = open_prefix(coms, claims, lin, p, tr)?;
    let rest = open_rest(coms, st.h, &st.r, &st.sched, refs_layer(coms), p, tr);
    Ok(Opening {
        zk_vals: pm.zk_vals,
        sc_reduce: pm.sc_reduce,
        row_vals: pm.row_vals,
        tail_roots: rest.tail_roots,
        ood_ans: rest.ood_ans,
        final_msg: rest.final_msg,
        sc_tail: rest.sc_tail,
        base_open: rest.base_open,
        tail_open: rest.tail_open,
    })
}

fn refs_layer(coms: &[&Committed]) -> u32 {
    coms[0].cfg.layer
}

/// T1-T6 of 1 opening (the prefix of a layer under P-DEFER, or the first
/// half of [`open_lin`]).
pub fn open_prefix<E: ChallengeField, F: FsChain>(
    coms: &[&Committed],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<(PrefixMsgs<E>, PrefixState<E>), C2pError> {
    let refs: Vec<CommitmentRef> = coms.iter().map(|c| c.public()).collect();
    if coms.iter().any(|c| c.seed != coms[0].seed) {
        return Err(C2pError::BadInput("1 seed per proof"));
    }
    let (full, zk_vals) = zk_prover_claims(coms, claims)?;
    let claims = &full[..];
    let pre = preamble(&refs, claims, lin, p, tr)?;
    let (sched, target) = (pre.sched, pre.target);
    let (claims, coefs) = (&pre.wcs, &pre.wcoefs);
    let ell_max = sched.ell as usize;

    // Reduction sum-check over the message variables of all commitments.
    let mut ft: Vec<Vec<E>> = Vec::new();
    let mut wt: Vec<Vec<E>> = Vec::new();
    let mut kappa: Vec<E> = vec![E::one(); coms.len()];
    let stretch: Vec<usize> = coms.iter().map(|c| ell_max - c.shape.ell() as usize).collect();
    for (x, c) in coms.iter().enumerate() {
        let (m, len) = (c.shape.m(), 1usize << c.shape.ell());
        let w = weight_table(c.shape, &claims[x], &coefs[x]);
        let mut f = vec![E::zero(); m * len];
        let mut wr = vec![E::zero(); m * len];
        for j in 0..m {
            for i in 0..len {
                f[j * len + i] = c.cell(j + m * i);
                wr[j * len + i] = w[j + m * i];
            }
        }
        ft.push(f);
        wt.push(wr);
    }
    let mut sc_reduce = Vec::with_capacity(ell_max);
    let mut claim = target;
    let mut r_red = Vec::with_capacity(ell_max);
    for b in 0..ell_max {
        let mut s = [E::zero(); 3];
        for x in 0..coms.len() {
            if b < stretch[x] {
                let tot: E = ft[x].iter().zip(&wt[x]).map(|(a, w)| *a * w).sum();
                s[0] += kappa[x] * tot;
                s[2] -= kappa[x] * tot;
            } else {
                let len = ft[x].len() / coms[x].shape.m();
                for j in 0..coms[x].shape.m() {
                    let rp = round_poly(&ft[x][j * len..(j + 1) * len], &wt[x][j * len..(j + 1) * len]);
                    for t in 0..3 {
                        s[t] += kappa[x] * rp[t];
                    }
                }
            }
        }
        debug_assert_eq!(s[0] + s[1], claim, "reduction round {b}");
        tr.absorb(tags::RED_ROUND, &e_bytes(&s));
        let r = E::challenge(tr, tags::RED_CH);
        for x in 0..coms.len() {
            if b < stretch[x] {
                kappa[x] *= E::one() - r;
            } else {
                let m = coms[x].shape.m();
                let len = ft[x].len() / m;
                let mut nf = Vec::with_capacity(ft[x].len() / 2);
                let mut nw = Vec::with_capacity(ft[x].len() / 2);
                for j in 0..m {
                    let mut a = ft[x][j * len..(j + 1) * len].to_vec();
                    let mut w = wt[x][j * len..(j + 1) * len].to_vec();
                    fold_lowest(&mut a, r);
                    fold_lowest(&mut w, r);
                    nf.extend(a);
                    nw.extend(w);
                }
                ft[x] = nf;
                wt[x] = nw;
            }
        }
        claim = interp3(&s, r);
        sc_reduce.push(s);
        r_red.push(r);
    }
    let row_vals: Vec<E> = ft.iter().flatten().copied().collect();
    tr.absorb(tags::ROW_VALS, &e_bytes(&row_vals));

    // Round 0: powers of alpha over every row of every commitment.
    let alpha = E::challenge(tr, tags::ALPHA);
    let m_tot: usize = coms.iter().map(|c| c.shape.m()).sum();
    let ap = gamma_powers(alpha, m_tot);
    let mut h = vec![E::zero(); 1usize << ell_max];
    let mut k = 0usize;
    for (x, c) in coms.iter().enumerate() {
        let m = c.shape.m();
        for j in 0..m {
            for i in 0..1usize << c.shape.ell() {
                h[i << stretch[x]] += ap[k] * c.cell::<E>(j + m * i);
            }
            k += 1;
        }
    }
    let mut kap = E::zero();
    {
        let mut k = 0usize;
        for (x, c) in coms.iter().enumerate() {
            let kx: E = r_red[..stretch[x]].iter().map(|&rb| E::one() - rb).product();
            for _ in 0..c.shape.m() {
                kap += ap[k] * kx * row_vals[k];
                k += 1;
            }
        }
    }
    Ok((
        PrefixMsgs { zk_vals, sc_reduce, row_vals },
        PrefixState { h, r: r_red, v: kap, alpha, sched },
    ))
}

/// T7-T11: the round-0 and tail rounds on `h` with the claim at `r_pt`
/// (weight `eq(r_pt)`), over the base trees of `coms`. `label_a` is the
/// label field `a` of the tail salts (its bits 16-31 are the opening index
/// of the tail `tree_domain`).
pub fn open_rest<E: ChallengeField, F: FsChain>(
    coms: &[&Committed],
    mut h: Vec<E>,
    r_pt: &[E],
    sched: &Schedule,
    label_a: u32,
    p: &Params,
    tr: &mut F,
) -> Rest<E> {
    let ell_max = sched.ell as usize;
    let layer = label_a;
    assert!(check_tail_domain_ids(label_a, sched.tails.len()).is_ok(), "tree_domain id out of range");
    let seed = coms[0].cfg.salted.then_some(&coms[0].seed);
    let stretch: Vec<usize> = coms.iter().map(|c| ell_max - c.shape.ell() as usize).collect();
    let mut w_cur = eq_weights_serial(r_pt);
    let mut tails: Vec<TailCommit<E>> = Vec::new();
    let mut tail_roots = Vec::new();
    let mut ood_ans = Vec::new();
    let mut final_msg = Vec::new();
    let n_tail = sched.tails.len();

    // Commit the next oracle (or send the final message), then OOD.
    let mut next_oracle = |h: &[E], i: usize, tr: &mut F, tails: &mut Vec<TailCommit<E>>| -> Vec<(E, E)> {
        if i < n_tail {
            let tc = commit_tail(h, p.fold(), sched.tails[i].leaf_log, i as u32 + 1, layer, seed);
            tr.absorb(tags::ROOT, &tc.tree.root());
            tail_roots.push(tc.tree.root());
            tails.push(tc);
            let mut pts = Vec::new();
            let mut ans = Vec::new();
            for _ in 0..p.ood() {
                let z = E::challenge(tr, tags::OOD);
                let a = horner_e(h, z);
                ans.push(a);
                pts.push((z, a));
            }
            if p.ood() > 0 {
                tr.absorb(tags::OOD_ANS, &e_bytes(&ans));
            }
            ood_ans.push(ans);
            pts
        } else {
            tr.absorb(tags::FINAL, &e_bytes(h));
            final_msg = h.to_vec();
            Vec::new()
        }
    };

    let ood0 = next_oracle(&h, 0, tr, &mut tails);
    let n0 = 1u64 << sched.base_leaf_log;
    let q0: Vec<u64> = (0..sched.t0).map(|_| tr.index(tags::QUERY, n0)).collect();
    let mut base_open = Vec::with_capacity(coms.len());
    for (x, c) in coms.iter().enumerate() {
        let idx = opened_leaves(&q0.iter().map(|q| q >> stretch[x]).collect::<Vec<_>>());
        base_open.push(
            idx.into_iter()
                .map(|q| LeafOpen { index: q, salt: c.salt(q), body: c.leaf_body(q), path: c.tree.path(q) })
                .collect(),
        );
    }
    if n_tail > 0 {
        let g = E::challenge(tr, tags::COMB);
        let mut gp = g;
        let nv = ell_max;
        for (z, _) in &ood0 {
            add_pow(&mut w_cur, *z, gp, nv);
            gp *= g;
        }
        for &q in &q0 {
            add_pow(&mut w_cur, ef(gl::point(sched.base_leaf_log, q)), gp, nv);
            gp *= g;
        }
    }

    let mut sc_tail = Vec::new();
    let mut tail_open = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let mut beta = Vec::with_capacity(p.fold() as usize);
        for _ in 0..p.fold() {
            let s = round_poly(&h, &w_cur);
            tr.absorb(tags::SC_ROUND, &e_bytes(&s));
            let r = E::challenge(tr, tags::SC_CH);
            fold_lowest(&mut h, r);
            fold_lowest(&mut w_cur, r);
            sc_tail.push(s);
            beta.push(r);
        }
        let ood = next_oracle(&h, i + 1, tr, &mut tails);
        let tc = &tails[i];
        let qs: Vec<u64> = (0..sched.t_tail).map(|_| tr.index(tags::QUERY, 1u64 << tc.leaf_log)).collect();
        tail_open.push(
            opened_leaves(&qs)
                .into_iter()
                .map(|q| LeafOpen {
                    index: q,
                    salt: tc.salts[q as usize],
                    body: tail_body(&tc.rows, q as usize),
                    path: tc.tree.path(q),
                })
                .collect::<Vec<_>>(),
        );
        if i + 1 < n_tail {
            let g = E::challenge(tr, tags::COMB);
            let mut gp = g;
            let nv = h.len().trailing_zeros() as usize;
            for (z, _) in &ood {
                add_pow(&mut w_cur, *z, gp, nv);
                gp *= g;
            }
            for &q in &qs {
                add_pow(&mut w_cur, ef(gl::point(tc.leaf_log, q)), gp, nv);
                gp *= g;
            }
        }
    }
    for _ in 0..sched.final_msg {
        let s = round_poly(&h, &w_cur);
        tr.absorb(tags::SC_ROUND, &e_bytes(&s));
        let r = E::challenge(tr, tags::SC_CH);
        fold_lowest(&mut h, r);
        fold_lowest(&mut w_cur, r);
        sc_tail.push(s);
    }
    Rest { tail_roots, ood_ans, final_msg, sc_tail, base_open, tail_open }
}

fn add_pow<E: ChallengeField>(w: &mut [E], y: E, c: E, nv: usize) {
    debug_assert_eq!(w.len(), 1usize << nv);
    let mut t = c;
    for wi in w.iter_mut() {
        *wi += t;
        t *= y;
    }
}

// ---------------------------------------------------------------- verifier

/// Find the opened leaf for index `q` in a sorted unique list.
fn find<T>(leaves: &[LeafOpen<T>], q: u64) -> Option<&LeafOpen<T>> {
    leaves.binary_search_by_key(&q, |l| l.index).ok().map(|i| &leaves[i])
}

/// Check that `leaves` is exactly the sorted unique set `want`, with the
/// right salt presence, body width and a valid fixed-depth path.
fn check_leaves<T, G: Fn(&[T]) -> Option<Vec<u8>>>(
    leaves: &[LeafOpen<T>],
    want: &[u64],
    width: usize,
    salted: bool,
    root: &Digest,
    depth: u32,
    td: u32,
    body_bytes: G,
    site: &'static str,
) -> Result<(), C2pError> {
    if leaves.len() != want.len() {
        return Err(C2pError::Refused(site));
    }
    for (l, &q) in leaves.iter().zip(want) {
        if l.index != q || l.body.len() != width || l.salt.is_some() != salted {
            return Err(C2pError::Refused(site));
        }
        let bytes = body_bytes(&l.body).ok_or(C2pError::Refused(site))?;
        let d = merkle::leaf_digest(td, l.salt.as_ref(), &bytes);
        if !merkle::verify_path(root, depth, q, &d, &l.path) {
            return Err(C2pError::Refused(site));
        }
    }
    Ok(())
}

/// The query indices of 1 opening, as the verifier draws them (KAT lines).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueryLog {
    /// The `t0` round-0 indices on `D_(ell_max + rate0)`, in draw order.
    pub q0: Vec<u64>,
    /// Per tail oracle `g_i`: its `t_tail` indices, in draw order.
    pub tail: Vec<Vec<u64>>,
}

pub(super) fn verify<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
) -> Result<(), C2pError> {
    verify_logged(refs, claims, p, pf, tr, &mut QueryLog::default())
}

/// Test-only count of the last [`verify_logged`] call on this thread.
#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct QueryChecks {
    /// Per round (0 = base, `i` = tail `g_i`): query values used.
    pub used: Vec<usize>,
    /// Query values compared with the final message.
    pub final_compares: usize,
}

#[cfg(test)]
thread_local! {
    pub(super) static QUERY_CHECKS: std::cell::RefCell<QueryChecks> = std::cell::RefCell::new(QueryChecks::default());
}

/// Counts 1 use of a query value of `round` (tests only).
fn note_query(round: usize, final_compare: bool) {
    #[cfg(test)]
    QUERY_CHECKS.with(|c| {
        let mut c = c.borrow_mut();
        if c.used.len() <= round {
            c.used.resize(round + 1, 0);
        }
        c.used[round] += 1;
        c.final_compares += final_compare as usize;
    });
    #[cfg(not(test))]
    let _ = (round, final_compare);
}

/// The final message at query point `x` equals the queried value `v`.
fn final_query_ok<E: ChallengeField>(msg: &[E], x: E, v: E, round: usize) -> bool {
    note_query(round, true);
    horner_e(msg, x) == v
}

/// [`verify`] that also records the query indices it draws.
pub(super) fn verify_logged<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
    log: &mut QueryLog,
) -> Result<(), C2pError> {
    verify_logged_lin(refs, claims, &[], p, pf, tr, log)
}

/// [`verify_logged`] with the verifier's own linear claims (`O_end`).
pub(super) fn verify_logged_lin<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
    log: &mut QueryLog,
) -> Result<(), C2pError> {
    #[cfg(test)]
    QUERY_CHECKS.with(|c| *c.borrow_mut() = QueryChecks::default());
    let pm = PrefixMsgs { zk_vals: pf.zk_vals.clone(), sc_reduce: pf.sc_reduce.clone(), row_vals: pf.row_vals.clone() };
    let rest = Rest {
        tail_roots: pf.tail_roots.clone(),
        ood_ans: pf.ood_ans.clone(),
        final_msg: pf.final_msg.clone(),
        sc_tail: pf.sc_tail.clone(),
        base_open: pf.base_open.clone(),
        tail_open: pf.tail_open.clone(),
    };
    let pv = verify_prefix(refs, claims, lin, p, &pm, Some(&rest), tr)?;
    verify_rest(refs, &pv.sched, &pv.ap, pv.sigma, &pv.r, p, &rest, refs[0].cfg.layer, tr, log)
}

/// The verifier state after T6 of 1 opening.
#[derive(Clone, Debug)]
pub struct PrefixV<E> {
    /// The reduction point `r` and the claim `v = h~(r)`.
    pub r: Vec<E>,
    pub sigma: E,
    /// `alpha^k` per row, commitment-major.
    pub ap: Vec<E>,
    pub alpha: E,
    pub sched: Schedule,
}

/// The shape screen of the messages after T6, before any index.
fn screen_rest<E: ChallengeField>(refs: &[CommitmentRef], sched: &Schedule, p: &Params, pf: &Rest<E>) -> Result<(), C2pError> {
    let n_tail = sched.tails.len();
    if pf.tail_roots.len() != n_tail
        || pf.ood_ans.len() != n_tail
        || pf.ood_ans.iter().any(|a| a.len() != p.ood() as usize)
        || pf.final_msg.len() != 1usize << sched.final_msg
        || pf.sc_tail.len() != p.fold() as usize * n_tail + sched.final_msg as usize
        || pf.base_open.len() != refs.len()
        || pf.tail_open.len() != n_tail
    {
        return Err(C2pError::Refused("shape"));
    }
    Ok(())
}

/// T1-T6 of 1 opening on the verifier side (every input check, the
/// reduction, the row values, `alpha`). `early` screens the later messages
/// before the first reduction event (the 1-opening path).
pub fn verify_prefix<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    pf: &PrefixMsgs<E>,
    early: Option<&Rest<E>>,
    tr: &mut F,
) -> Result<PrefixV<E>, C2pError> {
    let full = with_zk_claims(refs, claims, &pf.zk_vals)?;
    let claims = &full[..];
    let pre = preamble(refs, claims, lin, p, tr)?;
    if refs[0].cfg.zk {
        check_r4_lin(refs, claims, &pre.coefs, pre.gamma, pre.n_lin)?;
    }
    let (sched, target) = (pre.sched, pre.target);
    let (claims, coefs) = (&pre.wcs, &pre.wcoefs);
    let ell_max = sched.ell as usize;
    let m_tot: usize = refs.iter().map(|r| r.shape.m()).sum();
    let stretch: Vec<usize> = refs.iter().map(|r| ell_max - r.shape.ell() as usize).collect();
    // Shape screen before any index.
    if pf.sc_reduce.len() != ell_max || pf.row_vals.len() != m_tot {
        return Err(C2pError::Refused("shape"));
    }
    if let Some(rest) = early {
        screen_rest(refs, &sched, p, rest)?;
    }

    // Reduction sum-check.
    let mut claim = target;
    let mut r_red = Vec::with_capacity(ell_max);
    for s in &pf.sc_reduce {
        if s[0] + s[1] != claim {
            return Err(C2pError::Refused("sc_reduce"));
        }
        tr.absorb(tags::RED_ROUND, &e_bytes(s));
        let r = E::challenge(tr, tags::RED_CH);
        claim = interp3(s, r);
        r_red.push(r);
    }
    tr.absorb(tags::ROW_VALS, &e_bytes(&pf.row_vals));
    let mut kappa = Vec::with_capacity(refs.len());
    let mut got = E::zero();
    let mut k = 0usize;
    for (x, r) in refs.iter().enumerate() {
        let kx: E = r_red[..stretch[x]].iter().map(|&rb| E::one() - rb).product();
        let wr = weight_rows(r.shape, &claims[x], &coefs[x], &r_red[stretch[x]..]);
        for wj in wr {
            got += kx * pf.row_vals[k] * wj;
            k += 1;
        }
        kappa.push(kx);
    }
    if got != claim {
        return Err(C2pError::Refused("row_vals"));
    }

    // Round 0 (T6).
    let alpha = E::challenge(tr, tags::ALPHA);
    let ap = gamma_powers(alpha, m_tot);
    let mut sigma = E::zero();
    let mut k = 0usize;
    for (x, r) in refs.iter().enumerate() {
        for _ in 0..r.shape.m() {
            sigma += ap[k] * kappa[x] * pf.row_vals[k];
            k += 1;
        }
    }
    Ok(PrefixV { r: r_red, sigma, ap, alpha, sched })
}

/// T7-T11 on the verifier side: the claim `sigma` of the folded word at
/// `r_pt`, row coefficients `ap` per row of `refs` (commitment-major).
pub fn verify_rest<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    sched: &Schedule,
    ap: &[E],
    mut sigma: E,
    r_pt: &[E],
    p: &Params,
    pf: &Rest<E>,
    label_a: u32,
    tr: &mut F,
    log: &mut QueryLog,
) -> Result<(), C2pError> {
    screen_rest(refs, sched, p, pf)?;
    for r in refs {
        check_base_domain_id(r.cfg.oracle)?;
    }
    check_tail_domain_ids(label_a, sched.tails.len())?;
    let ell_max = sched.ell as usize;
    let n_tail = sched.tails.len();
    let fold = p.fold() as usize;
    let stretch: Vec<usize> = refs.iter().map(|r| ell_max - r.shape.ell() as usize).collect();
    let salted = refs[0].cfg.salted;
    let mut terms: Vec<(E, Term<E>)> = vec![(E::one(), Term::Eq(r_pt.to_vec()))];
    let absorb_next = |i: usize, tr: &mut F| -> Vec<E> {
        if i < n_tail {
            tr.absorb(tags::ROOT, &pf.tail_roots[i]);
            let zs: Vec<E> = (0..p.ood()).map(|_| E::challenge(tr, tags::OOD)).collect();
            if p.ood() > 0 {
                tr.absorb(tags::OOD_ANS, &e_bytes(&pf.ood_ans[i]));
            }
            zs
        } else {
            tr.absorb(tags::FINAL, &e_bytes(&pf.final_msg));
            Vec::new()
        }
    };
    let zs0 = absorb_next(0, tr);
    let n0 = 1u64 << sched.base_leaf_log;
    let q0: Vec<u64> = (0..sched.t0).map(|_| tr.index(tags::QUERY, n0)).collect();
    log.q0 = q0.clone();
    for (x, r) in refs.iter().enumerate() {
        let want = opened_leaves(&q0.iter().map(|q| q >> stretch[x]).collect::<Vec<_>>());
        check_leaves(
            &pf.base_open[x],
            &want,
            r.shape.m() * r.cfg.cell_coords(),
            salted,
            &r.root,
            r.shape.ell() + p.rate0(),
            base_tree_domain(r.cfg.oracle),
            |b: &[u64]| b.iter().all(|&v| v < gl::P).then(|| u64_bytes(b)),
            "base_open",
        )?;
    }
    let f0: Vec<E> = q0
        .iter()
        .map(|&q| {
            let mut acc = E::zero();
            let mut k = 0usize;
            for (x, r) in refs.iter().enumerate() {
                let leaf = find(&pf.base_open[x], q >> stretch[x]).expect("checked");
                let kc = r.cfg.cell_coords();
                for j in 0..r.shape.m() {
                    let v: E = if kc == 1 { ef(leaf.body[j]) } else { e_of(&leaf.body[kc * j..kc * j + kc]) };
                    acc += ap[k] * v;
                    k += 1;
                }
            }
            acc
        })
        .collect();
    if n_tail == 0 {
        for (&q, &v) in q0.iter().zip(&f0) {
            if !final_query_ok(&pf.final_msg, ef(gl::point(sched.base_leaf_log, q)), v, 0) {
                return Err(C2pError::Refused("final_query"));
            }
        }
    } else {
        let g = E::challenge(tr, tags::COMB);
        let mut gp = g;
        for (z, a) in zs0.iter().zip(&pf.ood_ans[0]) {
            terms.push((gp, Term::Pow(*z, 0)));
            sigma += gp * a;
            gp *= g;
        }
        for (&q, &v) in q0.iter().zip(&f0) {
            note_query(0, false);
            terms.push((gp, Term::Pow(ef(gl::point(sched.base_leaf_log, q)), 0)));
            sigma += gp * v;
            gp *= g;
        }
    }

    // Tail rounds.
    let mut point: Vec<E> = Vec::with_capacity(ell_max);
    let mut sc = pf.sc_tail.iter();
    for i in 0..n_tail {
        let mut beta = Vec::with_capacity(fold);
        for _ in 0..fold {
            let s = sc.next().expect("screened");
            if s[0] + s[1] != sigma {
                return Err(C2pError::Refused("sc_tail"));
            }
            tr.absorb(tags::SC_ROUND, &e_bytes(s));
            let r = E::challenge(tr, tags::SC_CH);
            sigma = interp3(s, r);
            beta.push(r);
        }
        point.extend_from_slice(&beta);
        let zs = absorb_next(i + 1, tr);
        let tl = sched.tails[i];
        let qs: Vec<u64> = (0..sched.t_tail).map(|_| tr.index(tags::QUERY, 1u64 << tl.leaf_log)).collect();
        log.tail.push(qs.clone());
        check_leaves(
            &pf.tail_open[i],
            &opened_leaves(&qs),
            1usize << fold,
            salted,
            &pf.tail_roots[i],
            tl.leaf_log,
            tail_tree_domain_o(opening_index(label_a), i as u32 + 1),
            |b: &[E]| Some(e_bytes(b)),
            "tail_open",
        )?;
        let eqb = tensor_eq(&beta);
        let phi: Vec<E> = qs
            .iter()
            .map(|&q| {
                let l = find(&pf.tail_open[i], q).expect("checked");
                l.body.iter().zip(&eqb).map(|(v, e)| *v * e).sum()
            })
            .collect();
        if i + 1 == n_tail {
            for (&q, &v) in qs.iter().zip(&phi) {
                if !final_query_ok(&pf.final_msg, ef(gl::point(tl.leaf_log, q)), v, i + 1) {
                    return Err(C2pError::Refused("final_query"));
                }
            }
        } else {
            let start = fold * (i + 1);
            let g = E::challenge(tr, tags::COMB);
            let mut gp = g;
            for (z, a) in zs.iter().zip(&pf.ood_ans[i + 1]) {
                terms.push((gp, Term::Pow(*z, start)));
                sigma += gp * a;
                gp *= g;
            }
            for (&q, &v) in qs.iter().zip(&phi) {
                note_query(i + 1, false);
                terms.push((gp, Term::Pow(ef(gl::point(tl.leaf_log, q)), start)));
                sigma += gp * v;
                gp *= g;
            }
        }
    }
    // Final sum-check over the final message variables.
    let mut rho = Vec::with_capacity(sched.final_msg as usize);
    for s in sc {
        if s[0] + s[1] != sigma {
            return Err(C2pError::Refused("final_sc"));
        }
        tr.absorb(tags::SC_ROUND, &e_bytes(s));
        let r = E::challenge(tr, tags::SC_CH);
        sigma = interp3(s, r);
        rho.push(r);
    }
    point.extend_from_slice(&rho);
    debug_assert_eq!(point.len(), ell_max);
    if mle(&pf.final_msg, &rho) * eval_terms(&terms, &point) != sigma {
        return Err(C2pError::Refused("final_check"));
    }
    Ok(())
}

/// Layer layout of the auditor's statement (v1.3.1 10.7): 1x4096x16, or the
/// 4x4096x16 option A main commitment (`n = 2^33`, `m = 256`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Base,
    OptionA,
}

/// What the auditor's statement fixes for 1 layer opening. The verifier
/// derives `Params` and every shape from it, never from the proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct C2pStatement {
    pub layout: Layout,
    pub layer: u32,
    /// The hiding profile: [`HIDING_MODE_IN_FORCE`] (salted leaves, pads,
    /// the ZK mask). A hiding statement never takes salted leaves alone
    /// (mode 1), nor the hiding mode not in force.
    pub hiding: bool,
}

impl C2pStatement {
    /// The settled point: `sec_bits 128`, UD, rate 1/4 then 1/8, fold 4.
    pub fn params(&self) -> Params {
        Params::SETTLED
    }
    /// The T1 mode byte of every commitment.
    pub fn mode(&self) -> u8 {
        if self.hiding { HIDING_MODE_IN_FORCE } else { MODE_OPEN }
    }
    /// The config of commitment `oracle`.
    pub fn cfg(&self, oracle: u32) -> CommitCfg {
        let m = self.mode();
        CommitCfg { layer: self.layer, oracle, salted: m & 1 != 0, zk: m & 2 != 0, zk_e: m == MODE_H1K3E }
    }
    /// `(oracle, shape)` of main, cast `Y`, exp `Y` and, if hiding, the ZK
    /// mask (`ell_max = 25` in both layouts), in that order.
    pub fn shapes(&self) -> Vec<(u32, Shape)> {
        let main = match self.layout {
            Layout::Base => Shape { log_n: 31, log_m: 6 },
            Layout::OptionA => Shape { log_n: 33, log_m: 8 },
        };
        let mut v = vec![
            (ORACLE_MAIN, main),
            (ORACLE_CAST_Y, Shape { log_n: 21, log_m: 3 }),
            (ORACLE_EXP_Y, Shape { log_n: 27, log_m: 3 }),
        ];
        if self.hiding {
            let lm = if self.mode() == MODE_H1K3E { ZK_MASK_E_LOG_M } else { ZK_MASK_LOG_M };
            v.push((ORACLE_ZK_MASK, Shape { log_n: 25 + lm, log_m: lm }));
        }
        v
    }
}

/// Refuse, before any transcript event (so before `c2p/gamma`), a proof
/// whose parameter bytes or commitment data (T1 without the roots) differ
/// from what the statement fixes (RT v1.3.1 YELLOW-4).
pub fn check_statement(st: &C2pStatement, refs: &[CommitmentRef], p: &Params) -> Result<(), C2pError> {
    if refs.iter().any(|r| is_end_oracle(r.cfg.oracle)) {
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

/// The production verifier of 1 layer opening: `p` and `refs` are what the
/// proof claims; they must match the statement, whose `Params` then run.
pub fn verify_layer<E: ChallengeField, F: FsChain>(
    st: &C2pStatement,
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
) -> Result<(), C2pError> {
    check_statement(st, refs, p)?;
    verify(refs, claims, &st.params(), pf, tr)
}

/// Tag list, for the spec census.
pub const ALL_TAGS: [Tag; 15] = [
    tags::OPEN,
    tags::CLAIMS,
    tags::GAMMA,
    tags::RED_ROUND,
    tags::RED_CH,
    tags::ROW_VALS,
    tags::ALPHA,
    tags::ROOT,
    tags::OOD,
    tags::OOD_ANS,
    tags::QUERY,
    tags::COMB,
    tags::SC_ROUND,
    tags::SC_CH,
    tags::FINAL,
];
