//! K5 edge set: Ligero commit, Merkle tree, row-encode and the host `open.v`
//! arm. Oracles (signatures only): `build_tree`, `hash_col_strided`,
//! `colmajor_par`, `RsEncoder::encode_into_padded`, `merkle_path`,
//! `rowcombine_model`, `open_ext`. A `Case` is a spec: `build` methods make the
//! host operands.
#![allow(dead_code)]
use super::*;

/// A row-major `m_rows x n_enc` matrix of B (hash and transpose inputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatSpec {
    pub m_rows: usize,
    pub n_enc: usize,
    pub fill: Fill,
    pub seed: u64,
}
impl MatSpec {
    pub fn len(&self) -> usize {
        self.m_rows * self.n_enc
    }
    pub fn enc(&self) -> Vec<B> {
        fill_b(self.fill, self.len(), self.seed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigestFill {
    Rand,
    Zero,
    AllFF,
    Equal,
}
/// Merkle `levels`: `leaves` 32-byte digests. A count that is not a power of two (and 0) must give
/// `DevErr::Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSpec {
    pub leaves: usize,
    pub fill: DigestFill,
    pub seed: u64,
}
impl TreeSpec {
    pub fn digests(&self) -> Vec<[u8; 32]> {
        let mut r = Sm64(self.seed ^ self.leaves as u64);
        let one = |r: &mut Sm64| {
            let mut d = [0u8; 32];
            for c in d.chunks_mut(8) {
                c.copy_from_slice(&r.next_u64().to_le_bytes());
            }
            d
        };
        match self.fill {
            DigestFill::Rand => (0..self.leaves).map(|_| one(&mut r)).collect(),
            DigestFill::Zero => vec![[0; 32]; self.leaves],
            DigestFill::AllFF => vec![[0xFF; 32]; self.leaves],
            DigestFill::Equal => {
                let d = one(&mut r);
                vec![d; self.leaves]
            }
        }
    }
    pub fn expect_shape_err(&self) -> bool {
        !self.leaves.is_power_of_two()
    }
}

/// `commit`/`commit_many` at a Ligero shape from the pin split `lc_split(n_vars, queries)`:
/// `m_cols = 2^lc`, `m_rows = 2^(n_vars - lc)`, `n_enc = 2 m_cols`. `b` polynomials. `budget_mb`
/// is the `ZKML_COMMIT_BATCH_MB` value the test sets (None = default 1024).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitSpec {
    pub n_vars: usize,
    pub queries: usize,
    pub pad_cols: PadCols,
    pub b: usize,
    pub register: bool,
    pub budget_mb: Option<usize>,
    pub fill: Fill,
    pub seed: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadCols {
    Zero,
    One,
    HalfCols,
}
impl CommitSpec {
    pub fn lc(&self) -> usize {
        zkml_reduction::hash_pcs::lc_split(self.n_vars, self.queries)
    }
    pub fn m_cols(&self) -> usize {
        1 << self.lc()
    }
    pub fn m_rows(&self) -> usize {
        1 << (self.n_vars - self.lc())
    }
    pub fn n_enc(&self) -> usize {
        2 * self.m_cols()
    }
    pub fn pad_cols_n(&self) -> usize {
        match self.pad_cols {
            PadCols::Zero => 0,
            PadCols::One => 1,
            PadCols::HalfCols => self.m_cols() / 2,
        }
    }
    /// `b` message polynomials of `2^n_vars` B each.
    pub fn polys(&self) -> Vec<Vec<B>> {
        (0..self.b).map(|i| fill_b(self.fill, 1 << self.n_vars, self.seed.wrapping_add(i as u64))).collect()
    }
    /// One pad per polynomial (`m_rows * pad_cols` B, drawn on the host; here a fixed stand-in).
    pub fn pads(&self) -> Vec<Vec<B>> {
        (0..self.b).map(|i| fill_b(Fill::Rand, self.m_rows() * self.pad_cols_n(), self.seed ^ 0xAD ^ i as u64)).collect()
    }
    /// The pin batch rule (`commit_many_gpu`): the batch splits when the byte budget holds fewer
    /// polys than `b`. The first value is the chunk size.
    pub fn batch_chunk(&self) -> Option<usize> {
        let mb = self.budget_mb.unwrap_or(1024);
        let per = self.m_rows() * self.n_enc() * 8;
        let max_b = (mb * 1024 * 1024) / per.max(1);
        if max_b < self.b { Some(max_b.max(1)) } else { None }
    }
}

/// `DevLevels::paths`: query index `jq` into a tree of `leaves`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Jq {
    Zero,
    One,
    Last,
    /// A seeded index below `leaves`.
    Rand(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathSpec {
    pub leaves: usize,
    pub jq: Jq,
    pub seed: u64,
}
impl PathSpec {
    pub fn index(&self) -> usize {
        match self.jq {
            Jq::Zero => 0,
            Jq::One => 1.min(self.leaves - 1),
            Jq::Last => self.leaves - 1,
            Jq::Rand(s) => Sm64(s ^ self.leaves as u64).below(self.leaves as u64) as usize,
        }
    }
    pub fn tree(&self) -> TreeSpec {
        TreeSpec { leaves: self.leaves, fill: DigestFill::Rand, seed: self.seed }
    }
}

/// `leaves_ext` on random E equals `leaves_cols` with `m_rows = 2` over the two
/// limb rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskLeafSpec {
    pub n: usize,
    pub fill: Fill,
    pub seed: u64,
}
impl MaskLeafSpec {
    pub fn enc(&self) -> Vec<E> {
        fill_e(self.fill, self.n, self.seed)
    }
}

/// `encode_rows_dev` of a mask row: `rows` base rows of `m_cols` message limbs
/// and `pad_cols` pad limbs, `n_enc = 2 m_cols` (`fresh_mask_row`,
/// `src/hash_pcs.rs:769-776`), against `RsEncoder::encode_into_padded` per row.
/// The output class is `Secret` when an input is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeSpec {
    pub rows: usize,
    pub m_cols: usize,
    pub pad_cols: usize,
    pub msg: Fill,
    pub pad: Fill,
    /// The message view is a `SecretBuf::view` (class Secret).
    pub secret_msg: bool,
    pub seed: u64,
}
impl EncodeSpec {
    pub fn n_enc(&self) -> usize {
        2 * self.m_cols
    }
    pub fn msg_b(&self) -> Vec<B> {
        fill_b(self.msg, self.rows * self.m_cols, self.seed)
    }
    pub fn pad_b(&self) -> Option<Vec<B>> {
        if self.pad_cols == 0 { None } else { Some(fill_b(self.pad, self.rows * self.pad_cols, self.seed ^ 0xFAD)) }
    }
    /// The class of the output: Secret when the message is a secret view,
    /// whatever the pad.
    pub fn out_is_secret(&self) -> bool {
        self.secret_msg
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadShape {
    None,
    /// `eq_row.len() != m_rows`.
    EqRowLen,
    /// `msg.len() != m_rows * m_cols`.
    MsgLen,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mirror {
    Hit,
    /// Forced by `mirror::forget` before the open.
    Miss,
}
/// The host `open.v` arm (H11b): the row combine of a state without `gpu_msg`,
/// and the value `sum_j eq_col[j] * v[j]` over `m_cols`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenVSpec {
    pub m_rows: usize,
    pub m_cols: usize,
    pub eq_row: Fill,
    pub msg: Fill,
    pub bad: BadShape,
    pub mirror: Mirror,
    pub seed: u64,
}
impl OpenVSpec {
    pub fn total(&self) -> usize {
        self.m_rows * self.m_cols
    }
    pub fn msg_b(&self) -> Vec<B> {
        let n = match self.bad {
            BadShape::MsgLen => self.total() + 1,
            _ => self.total(),
        };
        fill_b(self.msg, n, self.seed)
    }
    pub fn eq_row_e(&self) -> Vec<E> {
        let n = match self.bad {
            BadShape::EqRowLen => self.m_rows + 1,
            _ => self.m_rows,
        };
        fill_e(self.eq_row, n, self.seed ^ 0xE0)
    }
    pub fn eq_col_e(&self) -> Vec<E> {
        fill_e(Fill::Rand, self.m_cols, self.seed ^ 0xC0)
    }
    /// A bad shape returns `None` before the probe.
    pub fn expect_none(&self) -> bool {
        self.bad != BadShape::None
    }
}

/// Cast opens: a cast column state with no pad (`pad_cols == 0`), opened
/// `opens` times at different points; the second open is a mirror hit and its
/// `v` must differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastOpenSpec {
    pub n_vars: usize,
    /// Column states per site (8 or 15).
    pub cols: usize,
    pub opens: usize,
    /// 0, 1 or 3 claim points, then `rho` when `rho`.
    pub claim_points: usize,
    pub rho: bool,
    /// A state with `m_rows == 1`.
    pub one_row: bool,
    pub seed: u64,
}
impl CastOpenSpec {
    /// Open point `k` (`n_vars` E coordinates); distinct per `k` (the two `v` must differ).
    pub fn point(&self, k: usize) -> Vec<E> {
        fill_e(Fill::Rand, self.n_vars, self.seed.wrapping_add(31 * k as u64 + 1))
    }
    pub fn column(&self, i: usize) -> Vec<B> {
        fill_b(Fill::Rand, 1 << self.n_vars, self.seed.wrapping_add(1000 + i as u64))
    }
}

/// `open_unemb` shapes: the unembedding state has `m_rows * m_cols` near 2^28;
/// a dimension of 2^32 or more must give `DevErr::Shape` before any call. No
/// allocation here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DimsSpec {
    pub m_rows: u64,
    pub m_cols: u64,
}
impl DimsSpec {
    pub fn expect_shape_err(&self) -> bool {
        self.m_rows >= 1 << 32 || self.m_cols >= 1 << 32
    }
    pub fn total(&self) -> u128 {
        self.m_rows as u128 * self.m_cols as u128
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Hash(MatSpec),
    Tree(TreeSpec),
    Transpose(MatSpec),
    Commit(CommitSpec),
    Path(PathSpec),
    MaskLeaf(MaskLeafSpec),
    Encode(EncodeSpec),
    OpenV(OpenVSpec),
    CastOpen(CastOpenSpec),
    Dims(DimsSpec),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

pub const HASH_ROWS: [usize; 8] = [1, 2, 16, 17, 18, 34, 35, 512];
pub const HASH_ENC: [usize; 6] = [2, 4, 8, 64, 1024, 1 << 17];
pub const HASH_FILLS: [Fill; 6] =
    [Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Const(1 << 32), Fill::Const(1 << 63), Fill::Rand];
pub const TREE_LEAVES: [usize; 5] = [1, 2, 4, 1 << 10, 1 << 17];
pub const NOT_POW2: [usize; 8] = [0, 3, 5, 6, 7, 1023, 1025, (1 << 17) + 1];

fn is_big(total: usize) -> bool {
    total > 1 << 20
}

fn hash_and_transpose(out: &mut Vec<Case>, big_only: bool) {
    for &m_rows in HASH_ROWS.iter() {
        for &n_enc in HASH_ENC.iter() {
            let total = m_rows * n_enc;
            if is_big(total) != big_only {
                continue;
            }
            let fills: &[Fill] = if total > 1 << 14 { &[Fill::PMinus1, Fill::Rand] } else { &HASH_FILLS };
            for &fill in fills {
                let spec = MatSpec { m_rows, n_enc, fill, seed: SEEDS[0] };
                out.push(Case { name: format!("k5/hash/{m_rows}x{n_enc}/{}", fill_name(fill)), class: "hash", kind: Kind::Hash(spec) });
            }
        }
    }
    // transpose: square, non-square, n_enc < 64, m_rows 1 and 2, values 0, 1, p-1 (Montgomery)
    let shapes: [(usize, usize); 14] = [
        (1, 2), (1, 64), (2, 2), (2, 64), (1, 32), (2, 32), (2, 1024), (16, 16), (17, 64), (64, 64), (17, 8), (35, 4), (512, 64),
        (1024, 1024),
    ];
    for &(m_rows, n_enc) in shapes.iter() {
        if is_big(m_rows * n_enc) != big_only {
            continue;
        }
        for fill in [Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Edges, Fill::Rand] {
            let spec = MatSpec { m_rows, n_enc, fill, seed: SEEDS[0] };
            out.push(Case { name: format!("k5/transpose/{m_rows}x{n_enc}/{}", fill.tag()), class: "transpose", kind: Kind::Transpose(spec) });
        }
    }
    if big_only {
        for &(m_rows, n_enc) in &[(2048usize, 1024usize), (17, 1 << 17)] {
            let spec = MatSpec { m_rows, n_enc, fill: Fill::Rand, seed: SEEDS[0] };
            out.push(Case { name: format!("k5/transpose/{m_rows}x{n_enc}/rand"), class: "transpose", kind: Kind::Transpose(spec) });
        }
    }
}

fn commit_cases(out: &mut Vec<Case>, big_only: bool) {
    let s = SEEDS[0];
    let nvs: Vec<usize> = if big_only { vec![21] } else { (2..=12).collect() };
    for &n_vars in &nvs {
        for pad in [PadCols::Zero, PadCols::One, PadCols::HalfCols] {
            for &b in &[1usize, 2, 5] {
                for register in [false, true] {
                    // `register` only matters for a single commit; keep one batched variant each
                    if b > 1 && register {
                        continue;
                    }
                    let spec = CommitSpec { n_vars, queries: 342, pad_cols: pad, b, register, budget_mb: None, fill: Fill::Rand, seed: s };
                    if pad == PadCols::One && spec.m_cols() < 2 {
                        continue;
                    }
                    if pad == PadCols::HalfCols && spec.m_cols() < 4 {
                        continue;
                    }
                    out.push(Case { name: format!("k5/commit/nv{n_vars}/{pad:?}/b{b}/reg{}", register as u8), class: "commit", kind: Kind::Commit(spec) });
                }
            }
        }
        if !big_only {
            // value classes at the same shape
            for fill in [Fill::Zero, Fill::PMinus1, Fill::Edges] {
                let spec = CommitSpec { n_vars, queries: 342, pad_cols: PadCols::Zero, b: 1, register: false, budget_mb: None, fill, seed: s };
                out.push(Case { name: format!("k5/commit/nv{n_vars}/vals_{}", fill.tag()), class: "commit", kind: Kind::Commit(spec) });
            }

            let spec = CommitSpec { n_vars, queries: 241, pad_cols: PadCols::Zero, b: 1, register: false, budget_mb: None, fill: Fill::Rand, seed: s };
            out.push(Case { name: format!("k5/commit/nv{n_vars}/t241"), class: "commit", kind: Kind::Commit(spec) });
        }
    }
    if !big_only {

        for &n_vars in &[14usize, 16] {
            for &budget_mb in &[0usize, 1] {
                let spec = CommitSpec { n_vars, queries: 342, pad_cols: PadCols::Zero, b: 5, register: false, budget_mb: Some(budget_mb), fill: Fill::Rand, seed: s };
                out.push(Case { name: format!("k5/commit/nv{n_vars}/split_mb{budget_mb}"), class: "commit", kind: Kind::Commit(spec) });
            }
        }
    }
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    hash_and_transpose(&mut out, false);
    for &leaves in TREE_LEAVES.iter().filter(|&&l| l <= 1 << 17) {
        for fill in [DigestFill::Rand, DigestFill::Zero, DigestFill::AllFF, DigestFill::Equal] {
            out.push(Case { name: format!("k5/tree/{leaves}/{fill:?}"), class: "tree", kind: Kind::Tree(TreeSpec { leaves, fill, seed: s }) });
        }
    }
    for &leaves in NOT_POW2.iter() {
        out.push(Case { name: format!("k5/tree/notpow2/{leaves}"), class: "tree", kind: Kind::Tree(TreeSpec { leaves, fill: DigestFill::Rand, seed: s }) });
    }
    commit_cases(&mut out, false);
    // paths: jq 0, 1, n_enc - 1, random; 1-leaf and 2-leaf trees
    for &leaves in &[1usize, 2, 4, 64, 1024, 1 << 17] {
        for jq in [Jq::Zero, Jq::One, Jq::Last, Jq::Rand(11), Jq::Rand(12)] {
            out.push(Case { name: format!("k5/path/{leaves}/{jq:?}"), class: "path", kind: Kind::Path(PathSpec { leaves, jq, seed: s }) });
        }
    }
    // mask leaf
    for &n in &[1usize, 2, 4, 64, 1024, 1 << 17] {
        for fill in [Fill::Rand, Fill::C1Zero, Fill::PMinus1] {
            out.push(Case { name: format!("k5/maskleaf/{n}/{}", fill.tag()), class: "maskleaf", kind: Kind::MaskLeaf(MaskLeafSpec { n, fill, seed: s }) });
        }
    }
    // secret-row encode: m_cols 2, 4, 2^10, 2^17 x pad_cols 1 and m/2, limbs 0
    // and p-1; 2 rows
    for &m_cols in &[2usize, 4, 1 << 10, 1 << 17] {
        let mut pads = vec![1usize, m_cols / 2];
        pads.dedup();
        for pad_cols in pads {
            for (msg, pad) in [(Fill::Rand, Fill::Rand), (Fill::Zero, Fill::Rand), (Fill::PMinus1, Fill::PMinus1), (Fill::Rand, Fill::Zero)] {
                for secret_msg in [false, true] {
                    out.push(Case {
                        name: format!("k5/encode/m{m_cols}/p{pad_cols}/{}-{}/sec{}", msg.tag(), pad.tag(), secret_msg as u8),
                        class: "encode",
                        kind: Kind::Encode(EncodeSpec { rows: 2, m_cols, pad_cols, msg, pad, secret_msg, seed: s }),
                    });
                }
            }
        }
    }
    // the same with no pad (pad = None) and rows 1
    for &m_cols in &[2usize, 64, 1 << 10] {
        for rows in [1usize, 2, 3] {
            out.push(Case {
                name: format!("k5/encode/m{m_cols}/nopad/r{rows}"),
                class: "encode",
                kind: Kind::Encode(EncodeSpec { rows, m_cols, pad_cols: 0, msg: Fill::Rand, pad: Fill::Rand, secret_msg: false, seed: s }),
            });
        }
    }
    // open.v host arm
    for &m_rows in &[1usize, 2, 3, 16, 17, 512] {
        for &m_cols in &[1usize, 2, 64, 4096] {
            if is_big(m_rows * m_cols) {
                continue;
            }
            for eq_row in [Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Rand, Fill::C1Zero, Fill::C0Zero] {
                for msg in [Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Rand] {
                    if m_rows * m_cols > 1 << 12 && !matches!((eq_row, msg), (Fill::Rand, Fill::Rand) | (Fill::C1Zero, Fill::Rand) | (Fill::C0Zero, Fill::Rand) | (Fill::PMinus1, Fill::PMinus1)) {
                        continue;
                    }
                    for mirror in [Mirror::Hit, Mirror::Miss] {
                        out.push(Case {
                            name: format!("k5/openv/{m_rows}x{m_cols}/{}-{}/{mirror:?}", eq_row.tag(), msg.tag()),
                            class: "openv",
                            kind: Kind::OpenV(OpenVSpec { m_rows, m_cols, eq_row, msg, bad: BadShape::None, mirror, seed: s }),
                        });
                    }
                }
            }
            for bad in [BadShape::EqRowLen, BadShape::MsgLen] {
                out.push(Case {
                    name: format!("k5/openv/{m_rows}x{m_cols}/bad_{bad:?}"),
                    class: "openv",
                    kind: Kind::OpenV(OpenVSpec { m_rows, m_cols, eq_row: Fill::Rand, msg: Fill::Rand, bad, mirror: Mirror::Miss, seed: s }),
                });
            }
        }
    }
    // cast opens
    for &n_vars in &[10usize, 14, 18] {
        for &cols in &[8usize, 15] {
            for &claim_points in &[0usize, 1, 3] {
                for rho in [false, true] {
                    out.push(Case {
                        name: format!("k5/castopen/nv{n_vars}/c{cols}/claims{claim_points}/rho{}", rho as u8),
                        class: "castopen",
                        kind: Kind::CastOpen(CastOpenSpec { n_vars, cols, opens: 2, claim_points, rho, one_row: false, seed: s }),
                    });
                }
            }
        }
        out.push(Case {
            name: format!("k5/castopen/nv{n_vars}/one_row"),
            class: "castopen",
            kind: Kind::CastOpen(CastOpenSpec { n_vars, cols: 8, opens: 2, claim_points: 1, rho: true, one_row: true, seed: s }),
        });
    }
    // open_unemb dimensions: the checks are on dimensions only
    for (m_rows, m_cols) in [(1u64 << 14, 1 << 14), (1 << 13, 1 << 15), (1, 1 << 31), (1 << 31, 1), ((1 << 32) - 1, 1), (1 << 32, 1), (1, 1 << 32), (1 << 32, 1 << 32), (1 << 33, 4)] {
        out.push(Case { name: format!("k5/dims/{m_rows}x{m_cols}"), class: "dims", kind: Kind::Dims(DimsSpec { m_rows, m_cols }) });
    }
    out
}

pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    hash_and_transpose(&mut out, true);
    commit_cases(&mut out, true);
    for &(m_rows, m_cols) in &[(512usize, 4096usize), (17, 1 << 17), (1 << 12, 1 << 12)] {
        for (eq_row, msg) in [(Fill::Rand, Fill::Rand), (Fill::C1Zero, Fill::PMinus1)] {
            out.push(Case {
                name: format!("k5/openv/{m_rows}x{m_cols}/{}-{}/Miss", eq_row.tag(), msg.tag()),
                class: "openv",
                kind: Kind::OpenV(OpenVSpec { m_rows, m_cols, eq_row, msg, bad: BadShape::None, mirror: Mirror::Miss, seed: s }),
            });
        }
    }
    out.push(Case { name: "k5/dims/2^28".into(), class: "dims", kind: Kind::Dims(DimsSpec { m_rows: 1 << 14, m_cols: 1 << 14 }) });
    out.push(Case { name: "k5/dims/2^28_tall".into(), class: "dims", kind: Kind::Dims(DimsSpec { m_rows: 1 << 17, m_cols: 1 << 11 }) });
    out
}
