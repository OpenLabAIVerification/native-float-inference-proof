//! A2C edge set: the cast lookup witness `wvals` (H24), the extension
//! multiplicity count (H7), the MLP gate logup (`hook_a2c_logup`, H37) and its
//! helper commit. The shared cast params are `edges::cast_params()`. Oracles:
//! `multiplicities_ext` and `prove_logup_virtual_ext_hiding` are pin functions
//! run by the self-test. The pin `lookup_wvals` is private
//! (`src/committed_cast_lean.rs:529`); `wvals_formula` restates it from the pin
//! text with the pin `active_slots` and `slot_tag` (it would need to be
//! `pub(crate)` for the test to run the pin body itself). Not reachable with
//! the pin code: `alpha` equal to a table row with `m > 0` (`rhs_sum_ext`
//! `None` after the commit) and a zero in `g` (the `expect` at
//! `src/committed_cast.rs:376`). `alpha` is a hash of the transcript, so no
//! input forces it. They are reachable only by a test knob; the helper
//! functions `rhs_sum_ext` and `batch_inverse` have direct cases here
//! (`Kind::Rhs`, `Kind::BatchInv`).
#![allow(dead_code)]
use super::*;
use zkml_reduction::committed_cast_lean as cl;

// ---- wvals (H24) ----

/// A challenge value (a `.c0` squeeze, so a base value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sc {
    Zero,
    One,
    PMinus1,
    Rand,
}
impl Sc {
    pub fn value(self, seed: u64) -> u64 {
        match self {
            Sc::Zero => 0,
            Sc::One => 1,
            Sc::PMinus1 => P - 1,
            Sc::Rand => Sm64(seed ^ 0x5C).next_b(),
        }
    }
}
/// The test-only slot-list switches (`mutf(0)` drops the range half, `mutf(1)` the alphabet half).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutf {
    None,
    DropRange,
    DropAlphabet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WvalsCase {
    pub param: CastParam,
    pub n: usize,
    pub lambda: Sc,
    pub mu: Sc,
    pub col: Fill,
    pub mutf: Mutf,
    pub seed: u64,
}

/// Run `f` with the pin slot switch set (a test build of the pin crate only).
#[cfg(test)]
pub fn with_mutf<R>(m: Mutf, f: impl FnOnce() -> R) -> R {
    let set = |a: bool, b: bool| {
        cl::MUT_DROP_RANGE.with(|c| c.set(a));
        cl::MUT_DROP_ALPHABET.with(|c| c.set(b));
    };
    match m {
        Mutf::None => set(false, false),
        Mutf::DropRange => set(true, false),
        Mutf::DropAlphabet => set(false, true),
    }
    let r = f();
    set(false, false);
    r
}

impl WvalsCase {
    pub fn name(&self) -> String {
        let p = &self.param;
        format!(
            "a2c/wvals/{:?}/f{}/r{}/w{}/n{}/l{:?}/m{:?}/{}/{:?}",
            p.alphabet,
            p.f,
            p.range_bits,
            p.bound_w as u8,
            self.n,
            self.lambda,
            self.mu,
            fill_name(self.col),
            self.mutf
        )
    }
    pub fn lean(&self) -> cl::LeanParams {
        lean_params(&self.param)
    }
    /// `lay.n_cols` columns of `n` base values.
    pub fn cols(&self) -> Vec<Vec<B>> {
        let nc = cl::layout(&self.lean()).n_cols;
        (0..nc).map(|j| fill_b(self.col, self.n, self.seed ^ ((j as u64) << 16))).collect()
    }
    pub fn lambda_b(&self) -> B {
        b_of(self.lambda.value(self.seed ^ 1))
    }
    pub fn mu_b(&self) -> B {
        b_of(self.mu.value(self.seed ^ 2))
    }
    /// The slot list the pin uses (with the switch applied; call inside `with_mutf` in tests).
    pub fn slots(&self) -> (Vec<cl::Slot>, Vec<u32>) {
        cl::active_slots(&self.lean())
    }
    /// The oracle: `src/committed_cast_lean.rs:529-554`, slot-major in `sl` order.
    pub fn wvals_formula(&self) -> Vec<B> {
        let (sl, widths) = self.slots();
        let cols = self.cols();
        let (lambda, mu) = (self.lambda_b(), self.mu_b());
        let mut out = Vec::with_capacity(sl.len() * self.n);
        for &s in &sl {
            let tag = mu * B::from(cl::slot_tag(&widths, s));
            for i in 0..self.n {
                out.push(match s {
                    cl::Slot::Fold => cols[cl::L_A][i] + lambda * cols[cl::L_Q][i],
                    cl::Slot::Range(c, _) => cols[c][i] + tag,
                    cl::Slot::Pad(_) => tag,
                });
            }
        }
        out
    }
}

/// The cast params used for `wvals`: fp8 f at the minimum, the `row_halfulp` switch (40, 41), a low and
/// a high direct one, bf16 (16 slots), with the three `range_bits` and `bound_w` on and off.
pub fn wvals_params() -> Vec<CastParam> {
    let keep = |c: &CastParam| {
        let fs: &[u32] = match c.alphabet {
            Alphabet::Fp8 => &[10, 22, 26, 27, 40, 41, 53],
            Alphabet::Bf16 => &[0, 13, 40, 62],
        };
        fs.contains(&c.f) && lean_params(c).supported()
    };
    cast_params().into_iter().filter(keep).collect()
}

pub fn wvals_cases() -> Vec<WvalsCase> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    let scs = [Sc::Zero, Sc::One, Sc::PMinus1, Sc::Rand];
    for (i, p) in wvals_params().into_iter().enumerate() {
        for (j, n) in [2usize, 1 << 5, 1 << 12].into_iter().enumerate() {
            // lambda and mu cycle through the 16 pairs, one pair per (param, n)
            let k = (i * 3 + j) % 16;
            let (lambda, mu) = (scs[k / 4], scs[k % 4]);
            out.push(WvalsCase { param: p, n, lambda, mu, col: Fill::Rand, mutf: Mutf::None, seed: s });
        }
    }
    // 4 x 4 challenge cross on a few shapes
    let probes = [(Alphabet::Fp8, 10u32, 16u32, true), (Alphabet::Fp8, 41, 16, true), (Alphabet::Bf16, 13, 16, true), (Alphabet::Fp8, 26, 10, false)];
    for (alphabet, f, range_bits, bound_w) in probes {
        let p = CastParam { alphabet, f, range_bits, bound_w };
        if !lean_params(&p).supported() {
            continue;
        }
        for l in scs {
            for m in scs {
                for col in [Fill::Rand, Fill::Zero, Fill::PMinus1] {
                    out.push(WvalsCase { param: p, n: 32, lambda: l, mu: m, col, mutf: Mutf::None, seed: s ^ 7 });
                }
            }
        }
        // the test-only slot lists
        for mutf in [Mutf::DropRange, Mutf::DropAlphabet] {
            out.push(WvalsCase { param: p, n: 32, lambda: Sc::Rand, mu: Sc::Rand, col: Fill::Rand, mutf, seed: s ^ 9 });
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|c| seen.insert(c.name()));
    out
}

pub fn wvals_big_cases() -> Vec<WvalsCase> {
    let mut out = Vec::new();
    for (alphabet, f) in [(Alphabet::Fp8, 22u32), (Alphabet::Bf16, 13)] {
        let p = CastParam { alphabet, f, range_bits: 16, bound_w: true };
        for n in [1usize << 20, 1 << 22] {
            out.push(WvalsCase { param: p, n, lambda: Sc::Rand, mu: Sc::Rand, col: Fill::Rand, mutf: Mutf::None, seed: SEEDS[0] });
        }
    }
    out
}

// ---- multiplicities (H7) ----

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableSpec {
    pub len: usize,
    /// Groups of positions that hold the same value (the first value of each group is copied).
    pub dups: Vec<Vec<usize>>,
    /// All values share `c0` (keys differ in `c1` only).
    pub same_c0: bool,
    /// The first `len` entries of `e_edges()` (limbs 0, 1, p-1 and the other edge values in each limb).
    pub edges: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WKind {

    Cycle,
    /// Every entry is `table[idx]`.
    AllEqual(usize),

    Rand,
    /// Each table row exactly once (`n = len`).
    EveryRowOnce,
    /// `w[0]` is not in the table (the pin gives `None`).
    OffFirst,
    /// `w[n - 1]` is not in the table.
    OffLast,

    OffByC1,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultCase {
    pub name: String,
    pub table: TableSpec,
    pub n: usize,
    pub w: WKind,
    pub seed: u64,
}
impl TableSpec {
    pub fn build(&self, seed: u64) -> Vec<E> {
        let mut r = Sm64(seed ^ 0x7AB1E);
        let c0 = r.next_b();
        let mut seen = std::collections::HashSet::new();
        let mut v: Vec<[u64; 2]> = Vec::with_capacity(self.len);
        if self.edges {
            v.extend(e_edges().into_iter().take(self.len));
        }
        while v.len() < self.len {
            let x = if self.same_c0 { [c0, r.next_b()] } else { r.next_e() };
            if seen.insert(x) {
                v.push(x);
            }
        }
        for g in &self.dups {
            for &i in &g[1..] {
                v[i] = v[g[0]];
            }
        }
        es(&v)
    }
}
impl MultCase {
    pub fn build(&self) -> (Vec<E>, Vec<E>) {
        let table = self.table.build(self.seed);
        let mut r = Sm64(self.seed ^ 0x77);
        let len = table.len();
        let mut w: Vec<E> = (0..self.n)
            .map(|i| match self.w {
                WKind::Cycle | WKind::EveryRowOnce | WKind::OffFirst | WKind::OffLast | WKind::OffByC1 => table[i % len],
                WKind::AllEqual(k) => table[k],
                WKind::Rand => table[r.below(len as u64) as usize],
            })
            .collect();
        // a value outside the table
        let off = |x: E| E::new(x.c0, x.c1 + b_of(1));
        match self.w {
            WKind::OffFirst => w[0] = off(w[0]),
            WKind::OffLast => {
                let l = w.len() - 1;
                w[l] = off(w[l])
            }
            WKind::OffByC1 => w.iter_mut().for_each(|x| *x = off(*x)),
            _ => {}
        }
        (w, table)
    }
    /// The pin `multiplicities_ext` (`zkml-reduction/src/committed_cast_logup.rs:341`).
    pub fn pin(&self) -> Option<Vec<u64>> {
        let (w, table) = self.build();
        zkml_reduction::committed_cast_logup::multiplicities_ext(&w, &table)
    }
    pub fn big(&self) -> bool {
        super::big(self.n) || super::big(self.table.len)
    }
}

fn tspec(len: usize) -> TableSpec {
    TableSpec { len, dups: vec![], same_c0: false, edges: false }
}
fn mcase(name: &str, table: TableSpec, n: usize, w: WKind) -> MultCase {
    MultCase { name: format!("a2c/mult/{name}"), table, n, w, seed: SEEDS[0] }
}

/// The 3 host shapes sit around `HIST_MAX_ENTRIES = 2^18` (`committed_cast_logup.rs:181`).
pub fn mult_cases() -> Vec<MultCase> {
    let mut out = Vec::new();
    // table of length 1, non-power-of-two lengths
    for (len, n) in [(1usize, 1usize), (1, 2), (1, 64), (3, 7), (5, 64), (1000, 4096), (100_003, 4096), (255, 256), (257, 513)] {
        out.push(mcase(&format!("len{len}/n{n}/cycle"), tspec(len), n, WKind::Cycle));
    }
    // duplicate table values at 2 and 3 positions: last wins
    let dup2 = TableSpec { len: 9, dups: vec![vec![2, 6]], same_c0: false, edges: false };
    let dup3 = TableSpec { len: 9, dups: vec![vec![1, 4, 7]], same_c0: false, edges: false };
    let dup_both = TableSpec { len: 9, dups: vec![vec![0, 8], vec![2, 3, 5]], same_c0: false, edges: false };
    for (name, t) in [("dup2", dup2), ("dup3", dup3), ("dup_both", dup_both)] {
        out.push(mcase(&format!("{name}/cycle"), t.clone(), 27, WKind::Cycle));
        out.push(mcase(&format!("{name}/every_row"), t, 9, WKind::EveryRowOnce));
    }
    out.push(mcase(
        "dup3/allequal_first",
        TableSpec { len: 9, dups: vec![vec![1, 4, 7]], same_c0: false, edges: false },
        64,
        WKind::AllEqual(1),
    ));
    // out-of-table w at index 0, at the last index, and every entry off by c1
    for w in [WKind::OffFirst, WKind::OffLast, WKind::OffByC1] {
        for (len, n) in [(1usize, 1usize), (8, 64), (1000, 4096)] {
            out.push(mcase(&format!("refuse/{w:?}/len{len}/n{n}"), tspec(len), n, w));
        }
    }
    // keys differing in c1 only, edge limbs
    out.push(mcase("same_c0/len200", TableSpec { len: 200, dups: vec![], same_c0: true, edges: false }, 1024, WKind::Rand));
    out.push(mcase("same_c0/dup", TableSpec { len: 50, dups: vec![vec![3, 40]], same_c0: true, edges: false }, 1024, WKind::Cycle));
    for len in [12usize, 144] {
        out.push(mcase(&format!("edges/len{len}"), TableSpec { len, dups: vec![], same_c0: false, edges: true }, 4 * len, WKind::Cycle));
    }
    // count limits
    out.push(mcase("hot/len1000/n2p20", tspec(1000), 1 << 20, WKind::AllEqual(999)));
    out.push(mcase("once/len4096", tspec(4096), 4096, WKind::EveryRowOnce));
    out.push(mcase("once/len2p18", tspec(1 << 18), 1 << 18, WKind::EveryRowOnce));
    // the 3 host shapes
    out.push(mcase("shape/hist_2p10_w2p12", tspec(1 << 10), 1 << 12, WKind::Rand));
    out.push(mcase("shape/hist_2p18_w2p12", tspec(1 << 18), 1 << 12, WKind::Rand));
    out.push(mcase("shape/witness_index_2p18p1_w2p12", tspec((1 << 18) + 1), 1 << 12, WKind::Rand));
    out.push(mcase("shape/table_index_2p19_w2p20", tspec(1 << 19), 1 << 20, WKind::Rand));
    out.push(mcase("shape/witness_index_2p19_w2p12", tspec(1 << 19), 1 << 12, WKind::Rand));
    out.push(mcase(
        "shape/witness_index_dup",
        TableSpec { len: (1 << 18) + 5, dups: vec![vec![10, 20, 300_000 - 40_000]], same_c0: false, edges: false },
        1 << 12,
        WKind::Cycle,
    ));
    out
}

pub fn mult_big_cases() -> Vec<MultCase> {
    vec![
        mcase("big/hot_2p22", tspec(1000), 1 << 22, WKind::AllEqual(999)),
        mcase("big/rand_2p22_t2p17", tspec(1 << 17), 1 << 22, WKind::Rand),
        mcase("big/rand_2p22_t2p21", tspec(1 << 21), 1 << 22, WKind::Rand),
        mcase("big/wexp_table_w2p12", tspec((1 << 25) + (1 << 19)), 1 << 12, WKind::Rand),
        mcase("big/wexp_table_dup", TableSpec { len: (1 << 25) + (1 << 19), dups: vec![vec![5, (1 << 25) + 3]], same_c0: false, edges: false }, 1 << 12, WKind::Cycle),
    ]
}

// ---- logup (hook_a2c_logup) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LKind {

    Cycle,
    /// Every entry the same table row.
    AllEqual,
    /// Every table row at least once (`2^n >= rows`).
    EveryRow,
    /// `w[0]` outside the table: the pin returns `None` before any transcript write.
    OffFirst,
    OffLast,
    /// `len` is not a power of two (3, 5, 6): `None` at the length check.
    NonPow2(usize),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogupCase {
    pub n: u32,
    pub rows: usize,
    pub hide: bool,
    pub kind: LKind,
    /// Prior absorbs on the transcript (the digest at entry is not the empty state).
    pub prior: usize,
    pub seed: u64,
}
impl LogupCase {
    pub fn name(&self) -> String {
        format!("a2c/logup/n{}/rows{}/hide{}/{:?}/prior{}", self.n, self.rows, self.hide as u8, self.kind, self.prior)
    }
    pub fn table(&self) -> Vec<E> {
        tspec(self.rows).build(self.seed)
    }
    pub fn w(&self) -> Vec<E> {
        let t = self.table();
        let len = match self.kind {
            LKind::NonPow2(l) => l,
            _ => 1usize << self.n,
        };
        let mut w: Vec<E> = (0..len).map(|i| t[if matches!(self.kind, LKind::AllEqual) { self.rows - 1 } else { i % self.rows }]).collect();
        match self.kind {
            LKind::OffFirst => w[0] = E::new(w[0].c0, w[0].c1 + b_of(1)),
            LKind::OffLast => {
                let l = w.len() - 1;
                w[l] = E::new(w[l].c0, w[l].c1 + b_of(1))
            }
            _ => {}
        }
        w
    }
    /// The padding variables `e` the pin adds to the helper columns.
    pub fn e(&self) -> usize {
        zkml_reduction::committed_cast_logup::helper_pad_vars(self.n as usize, crate::hash_pcs::LigeroPcs::shipped().queries, self.hide)
    }
    pub fn prior_transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, self.prior)
    }
    /// The pin `Some(..)` outcome class: `None` before any transcript write for the refusals.
    pub fn pin_refuses_early(&self) -> bool {
        matches!(self.kind, LKind::OffFirst | LKind::OffLast | LKind::NonPow2(_))
    }
    pub fn big(&self) -> bool {
        self.n > 14
    }
    /// The pin body (hook off): returns the instance only as a digest and a point, so a test compares
    /// the transcript digest, the `LogupInstVirtual` fields and the point.
    pub fn run_pin(&self) -> (Option<(zkml_reduction::committed_cast_logup::LogupInstVirtual, Vec<E>)>, [u8; 32]) {
        let pcs = crate::hash_pcs::LigeroPcs::shipped();
        let mut t = self.prior_transcript();
        let r = crate::committed_cast::prove_logup_virtual_ext_hiding(&self.w(), &self.table(), &pcs, &mut t, self.hide);
        (r, t.digest())
    }
}

pub fn logup_cases() -> Vec<LogupCase> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    // hide off
    for n in [1u32, 2, 5, 12] {
        for rows in [1usize, 255] {
            for kind in [LKind::Cycle, LKind::AllEqual, LKind::EveryRow] {
                if kind == LKind::EveryRow && rows > (1usize << n) {
                    continue;
                }
                for prior in [0usize, 3] {
                    out.push(LogupCase { n, rows, hide: false, kind, prior, seed: s });
                }
            }
        }
    }
    // hide true: the helper columns grow by `e` variables with a pad
    for n in [1u32, 2, 5, 12] {
        for kind in [LKind::Cycle, LKind::AllEqual] {
            out.push(LogupCase { n, rows: 1, hide: true, kind, prior: 2, seed: s });
        }
        out.push(LogupCase { n, rows: 255.min(1 << n), hide: true, kind: LKind::EveryRow, prior: 2, seed: s });
    }
    // refusals before any transcript write
    for hide in [false, true] {
        for kind in [LKind::OffFirst, LKind::OffLast] {
            for n in [1u32, 5] {
                out.push(LogupCase { n, rows: 8.min(1 << n), hide, kind, prior: 2, seed: s });
            }
        }
        for l in [3usize, 5, 6] {
            out.push(LogupCase { n: 2, rows: 3, hide, kind: LKind::NonPow2(l), prior: 2, seed: s });
        }
    }
    out
}

pub fn logup_big_cases() -> Vec<LogupCase> {
    // the MLP gate shape at 1x4096x1 has n = 22 (a 2^22 gate column)
    vec![LogupCase { n: 20, rows: 255, hide: true, kind: LKind::Cycle, prior: 2, seed: SEEDS[0] }]
}

// ---- helper commit ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HelperCase {
    /// The column width in variables before the pad extension.
    pub n: u32,
    pub hide: bool,
    pub col: Fill,
    /// Zero-extension only, or `h` limbs of an inverse (random): the committed message is the
    /// column resized with zeros to `2^(n + e)`.
    pub seed: u64,
}
impl HelperCase {
    pub fn name(&self) -> String {
        format!("a2c/helper/n{}/hide{}/{}", self.n, self.hide as u8, fill_name(self.col))
    }
    pub fn pcs(&self) -> crate::hash_pcs::LigeroPcs {
        crate::hash_pcs::LigeroPcs::shipped()
    }
    pub fn e(&self) -> usize {
        zkml_reduction::committed_cast_logup::helper_pad_vars(self.n as usize, self.pcs().queries, self.hide)
    }
    pub fn nv(&self) -> usize {
        self.n as usize + self.e()
    }
    pub fn pad(&self) -> usize {
        zkml_reduction::hash_pcs::pad_len(self.nv(), self.pcs().queries, self.hide)
    }
    /// The message `h0` (or `h1`, `which = 1`): the column zero-extended to `2^nv`.
    pub fn msg(&self, which: u64) -> Vec<B> {
        let mut m = fill_b(self.col, 1usize << self.n, self.seed ^ (which << 24));
        m.resize(1usize << self.nv(), b_of(0));
        m
    }
    pub fn big(&self) -> bool {
        self.nv() > 20
    }
}
pub fn helper_cases() -> Vec<HelperCase> {
    let mut out = Vec::new();
    for n in [1u32, 2, 5, 12, 16] {
        for hide in [false, true] {
            for col in [Fill::Rand, Fill::Zero, Fill::PMinus1] {
                out.push(HelperCase { n, hide, col, seed: SEEDS[0] });
            }
        }
    }
    out
}
pub fn helper_big_cases() -> Vec<HelperCase> {
    [18u32, 20, 22]
        .iter()
        .flat_map(|&n| [false, true].map(|hide| HelperCase { n, hide, col: Fill::Rand, seed: SEEDS[0] }))
        .collect()
}

// ---- direct helper functions the logup twin replaces ----

/// `rhs_sum_ext(alpha, table, m)`: `alpha` equal to a table row with `m > 0` gives `None`, with `m = 0`
/// it does not (`committed_cast_logup.rs:477`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RhsCase {
    pub rows: usize,
    /// Row index whose value is `alpha`; `None` means a random `alpha`.
    pub alpha_row: Option<usize>,
    /// Multiplicity of that row (the others are 1, or 0 when `zero_others`).
    pub m_at_alpha: u64,
    pub short_m: bool,
    pub seed: u64,
}
impl RhsCase {
    pub fn name(&self) -> String {
        format!("a2c/rhs/rows{}/alpha{:?}/m{}/short{}", self.rows, self.alpha_row, self.m_at_alpha, self.short_m as u8)
    }
    pub fn parts(&self) -> (E, Vec<E>, Vec<u64>) {
        let table = tspec(self.rows).build(self.seed);
        let alpha = match self.alpha_row {
            Some(i) => table[i],
            None => e_of(Sm64(self.seed ^ 0xA1).next_e()),
        };
        let mut m = vec![1u64; self.rows];
        if let Some(i) = self.alpha_row {
            m[i] = self.m_at_alpha;
        }
        if self.short_m {
            m.pop();
        }
        (alpha, table, m)
    }
    /// The pin.
    pub fn pin(&self) -> Option<E> {
        let (a, t, m) = self.parts();
        zkml_reduction::committed_cast_logup::rhs_sum_ext(a, &t, &m)
    }
}
pub fn rhs_cases() -> Vec<RhsCase> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    for rows in [1usize, 2, 255] {
        out.push(RhsCase { rows, alpha_row: None, m_at_alpha: 1, short_m: false, seed: s });
        for (row, m) in [(0usize, 1u64), (0, 0), (rows - 1, 3), (rows - 1, 0)] {
            out.push(RhsCase { rows, alpha_row: Some(row), m_at_alpha: m, short_m: false, seed: s });
        }
        out.push(RhsCase { rows, alpha_row: None, m_at_alpha: 1, short_m: true, seed: s });
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|c| seen.insert(c.name()));
    out
}

/// `batch_inverse(g)`: a zero entry gives `None` (the `expect` at `src/committed_cast.rs:376` panics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvCase {
    pub n: usize,
    /// Index of the zero entry, if any.
    pub zero_at: Option<usize>,
    pub seed: u64,
}
impl InvCase {
    pub fn name(&self) -> String {
        format!("a2c/inv/n{}/zero{:?}", self.n, self.zero_at)
    }
    pub fn g(&self) -> Vec<E> {
        let mut r = Sm64(self.seed);
        let mut g: Vec<E> = (0..self.n)
            .map(|_| loop {
                let x = r.next_e();
                if x != [0, 0] {
                    return e_of(x);
                }
            })
            .collect();
        if let Some(i) = self.zero_at {
            g[i] = e_of([0, 0]);
        }
        g
    }
    pub fn pin(&self) -> Option<Vec<E>> {
        zkml_reduction::committed_cast_logup::batch_inverse(&self.g())
    }
}
pub fn inv_cases() -> Vec<InvCase> {
    let mut out = Vec::new();
    for n in [1usize, 2, 3, 255, 256, 257, 4096, 4097] {
        out.push(InvCase { n, zero_at: None, seed: SEEDS[0] });
        for z in [0usize, n - 1, n / 2] {
            out.push(InvCase { n, zero_at: Some(z), seed: SEEDS[0] });
        }
    }
    out.sort_by(|a, b| (a.n, a.zero_at).cmp(&(b.n, b.zero_at)));
    out.dedup();
    out
}

// ---- all cases ----

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Wvals(WvalsCase),
    Mult(MultCase),
    Logup(LogupCase),
    Helper(HelperCase),
    Rhs(RhsCase),
    BatchInv(InvCase),
}
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}
pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in wvals_cases() {
        out.push(Case { name: c.name(), class: "wvals", kind: Kind::Wvals(c) });
    }
    for c in mult_cases() {
        out.push(Case { name: c.name.clone(), class: "mult", kind: Kind::Mult(c) });
    }
    for c in logup_cases() {
        out.push(Case { name: c.name(), class: "logup", kind: Kind::Logup(c) });
    }
    for c in helper_cases() {
        out.push(Case { name: c.name(), class: "helper", kind: Kind::Helper(c) });
    }
    for c in rhs_cases() {
        out.push(Case { name: c.name(), class: "rhs", kind: Kind::Rhs(c) });
    }
    for c in inv_cases() {
        out.push(Case { name: c.name(), class: "inv", kind: Kind::BatchInv(c) });
    }
    out
}
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in wvals_big_cases() {
        out.push(Case { name: c.name(), class: "wvals", kind: Kind::Wvals(c) });
    }
    for c in mult_big_cases() {
        out.push(Case { name: c.name.clone(), class: "mult", kind: Kind::Mult(c) });
    }
    for c in logup_big_cases() {
        out.push(Case { name: c.name(), class: "logup", kind: Kind::Logup(c) });
    }
    for c in helper_big_cases() {
        out.push(Case { name: c.name(), class: "helper", kind: Kind::Helper(c) });
    }
    out
}
