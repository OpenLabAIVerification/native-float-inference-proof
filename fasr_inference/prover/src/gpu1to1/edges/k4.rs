//! K4 edge set: fraction-tree engine. A `TreeSpec` makes the `LeafView` in core
//! types: a leaf column (`Base`, `Ext` or the two-slot `Folded`), a numerator
//! column or `None`, `alpha`, and a prior transcript. Oracle: `build_tree_spec`
//! (`src/logup_ftree.rs:989`); the pin `LeafBase::val` and `Leaf::q` are used
//! by the self-test to check the zero-root claims.
#![allow(dead_code)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    Base,
    Ext,
    /// `lo`, `t0`, `hi` of `2^(n-1)` B each; the leaf count is `2^n`.
    Folded,
}
/// The numerator column (`None` is the witness side: all ones).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumKind {
    None,
    Rand,
    Ones,
    /// About half zeros.
    SomeZeros,
    AllZero,
    /// Zero everywhere but one entry (at the last index).
    AllZeroButOne,
    PMinus1,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaKind {
    Rand,
    C1Zero,
    Zero,
    /// Equal to leaf value `j` (`0`, middle or last by `LeafPos`): a zero denominator, root `None`.
    EqualToLeaf(LeafPos),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafPos {
    First,
    Mid,
    Last,
}
impl LeafPos {
    pub fn index(self, leaves: usize) -> usize {
        match self {
            LeafPos::First => 0,
            LeafPos::Mid => leaves / 2,
            LeafPos::Last => leaves - 1,
        }
    }
}
/// `Folded` leaf parameters (`lambda = 0`, `lambda.c1 = 0`, `mu = 0`, `mu =
/// -hi[j]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldKind {
    Plain,
    LambdaZero,
    LambdaC1Zero,
    MuZero,
    /// `mu = -hi[j]` for `j = 0`: the leaf `n + j` is a zero value.
    MuNegHi0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSpec {

    pub n: u32,
    pub leaf: LeafKind,
    pub vals: Fill,
    pub num: NumKind,
    pub alpha: AlphaKind,
    pub fold: FoldKind,
    /// A 1-element prefix absorb before the call (else a fresh transcript).
    pub prefix: bool,
    pub seed: u64,
}

/// The owned operands of a `LeafView`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Leaves {
    Base(Vec<B>),
    Ext(Vec<E>),
    Folded { lo: Vec<B>, t0: Vec<B>, hi: Vec<B>, lambda: [u64; 2], mu: [u64; 2] },
}

impl TreeSpec {
    pub fn leaves(&self) -> usize {
        1usize << self.n
    }
    pub fn build(&self) -> Leaves {
        let n = self.leaves();
        match self.leaf {
            LeafKind::Base => Leaves::Base(fill_b(self.vals, n, self.seed)),
            LeafKind::Ext => Leaves::Ext(fill_e(self.vals, n, self.seed)),
            LeafKind::Folded => {
                let h = n / 2;
                let lo = fill_b(self.vals, h, self.seed);
                let t0 = fill_b(self.vals, h, self.seed.wrapping_add(1));
                let hi = fill_b(self.vals, h, self.seed.wrapping_add(2));
                let mut r = Sm64(self.seed ^ 0xF01D);
                let (mut lambda, mut mu) = (r.next_e(), r.next_e());
                match self.fold {
                    FoldKind::Plain => {}
                    FoldKind::LambdaZero => lambda = [0, 0],
                    FoldKind::LambdaC1Zero => lambda[1] = 0,
                    FoldKind::MuZero => mu = [0, 0],
                    FoldKind::MuNegHi0 => mu = [(P - raw_b(hi[0])) % P, 0],
                }
                Leaves::Folded { lo, t0, hi, lambda, mu }
            }
        }
    }
    /// The numerator column (`2^n` B), or `None`.
    pub fn num_b(&self) -> Option<Vec<B>> {
        let n = self.leaves();
        match self.num {
            NumKind::None => None,
            NumKind::Rand => Some(fill_b(Fill::Rand, n, self.seed ^ 0x77)),
            NumKind::Ones => Some(fill_b(Fill::Ones, n, 0)),
            NumKind::SomeZeros => {
                let mut v = fill_raw_b(Fill::Rand, n, self.seed ^ 0x78);
                for (i, x) in v.iter_mut().enumerate() {
                    if i % 2 == 0 {
                        *x = 0;
                    }
                }
                Some(bs(&v))
            }
            NumKind::AllZero => Some(fill_b(Fill::Zero, n, 0)),
            NumKind::AllZeroButOne => Some(fill_b(Fill::OneAtLast, n, self.seed ^ 0x79)),
            NumKind::PMinus1 => Some(fill_b(Fill::PMinus1, n, 0)),
        }
    }
    /// Every leaf value as E (`Leaf::val`, canonical).
    pub fn leaf_vals(&self) -> Vec<E> {
        match self.build() {
            Leaves::Base(v) => v.into_iter().map(|x| crate::goldilocks::lift(x)).collect(),
            Leaves::Ext(v) => v,
            Leaves::Folded { lo, t0, hi, lambda, mu } => {
                let first = lo.iter().zip(&t0).map(|(&l, &t)| crate::goldilocks::lift(l) + e_of(lambda) * crate::goldilocks::lift(t));
                let second = hi.iter().map(|&h| crate::goldilocks::lift(h) + e_of(mu));
                first.chain(second).collect()
            }
        }
    }
    /// Leaf value `j` as E.
    pub fn leaf_val(&self, j: usize) -> E {
        self.leaf_vals()[j]
    }
    pub fn alpha_e(&self) -> E {
        match self.alpha {
            AlphaKind::Rand => e_of(Sm64(self.seed ^ 0xA1).next_e()),
            AlphaKind::C1Zero => e_of([Sm64(self.seed ^ 0xA2).next_b(), 0]),
            AlphaKind::Zero => e_of([0, 0]),
            AlphaKind::EqualToLeaf(pos) => self.leaf_val(pos.index(self.leaves())),
        }
    }
    /// True when some denominator `alpha - leaf` is zero: the root `q` is zero, the tree build is
    /// `None`, and the transcript digest is unchanged.
    pub fn expect_zero_root(&self) -> bool {
        let a = self.alpha_e();
        self.leaf_vals().contains(&a)
    }
    pub fn transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, usize::from(self.prefix))
    }
}

pub const N_LIST: [u32; 11] = [1, 2, 3, 8, 12, 13, 14, 17, 19, 20, 21];
pub const N_BIG: [u32; 1] = [24];

const VALS: [Fill; 8] =
    [Fill::Rand, Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Const(1 << 32), Fill::Const(1 << 63), Fill::Const(0xABCD), Fill::Edges];

fn spec(n: u32, leaf: LeafKind, vals: Fill, num: NumKind, alpha: AlphaKind, fold: FoldKind, prefix: bool) -> TreeSpec {
    TreeSpec { n, leaf, vals, num, alpha, fold, prefix, seed: SEEDS[0] }
}

fn name(x: &TreeSpec) -> String {
    format!(
        "k4/tree/n{}/{:?}/{}/{:?}/{:?}/{:?}/pre{}",
        x.n, x.leaf, fill_name(x.vals), x.num, x.alpha, x.fold, x.prefix as u8
    )
}

fn push(out: &mut Vec<Case>, x: TreeSpec) {
    let nm = name(&x);
    if !out.iter().any(|c| c.name == nm) {
        out.push(Case { name: nm, class: "tree", spec: x });
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub spec: TreeSpec,
}

fn cases_for(n: u32, out: &mut Vec<Case>) {
    let large = n >= 17;
    for leaf in [LeafKind::Base, LeafKind::Ext, LeafKind::Folded] {
        let vals: &[Fill] = if large { &[Fill::Rand, Fill::PMinus1, Fill::Const(0xABCD)] } else { &VALS };
        for &v in vals {
            for num in [NumKind::None, NumKind::Rand] {
                push(out, spec(n, leaf, v, num, AlphaKind::Rand, FoldKind::Plain, false));
            }
        }
        // numerator classes (table side)
        let nums: &[NumKind] = if large { &[NumKind::Ones, NumKind::AllZeroButOne] } else { &[NumKind::Ones, NumKind::SomeZeros, NumKind::AllZero, NumKind::AllZeroButOne, NumKind::PMinus1] };
        for &num in nums {
            push(out, spec(n, leaf, Fill::Rand, num, AlphaKind::Rand, FoldKind::Plain, false));
        }
        // alpha classes: c1 = 0, zero, and equal to one leaf (zero root)
        for alpha in [AlphaKind::C1Zero, AlphaKind::Zero, AlphaKind::EqualToLeaf(LeafPos::First), AlphaKind::EqualToLeaf(LeafPos::Mid), AlphaKind::EqualToLeaf(LeafPos::Last)] {
            if large && matches!(alpha, AlphaKind::EqualToLeaf(LeafPos::Mid)) {
                continue;
            }
            push(out, spec(n, leaf, Fill::Rand, NumKind::None, alpha, FoldKind::Plain, false));
            push(out, spec(n, leaf, Fill::Rand, NumKind::Rand, alpha, FoldKind::Plain, false));
        }
        // transcript prefix
        push(out, spec(n, leaf, Fill::Rand, NumKind::None, AlphaKind::Rand, FoldKind::Plain, true));
        push(out, spec(n, leaf, Fill::Rand, NumKind::Rand, AlphaKind::Rand, FoldKind::Plain, true));
        // all-zero leaves with alpha = 0 (every denominator is zero)
        push(out, spec(n, leaf, Fill::Zero, NumKind::Rand, AlphaKind::Zero, FoldKind::Plain, false));
    }
    for fold in [FoldKind::LambdaZero, FoldKind::LambdaC1Zero, FoldKind::MuZero, FoldKind::MuNegHi0] {
        push(out, spec(n, LeafKind::Folded, Fill::Rand, NumKind::None, AlphaKind::Rand, fold, false));
        if !large {
            push(out, spec(n, LeafKind::Folded, Fill::Rand, NumKind::Rand, AlphaKind::Rand, fold, false));
            push(out, spec(n, LeafKind::Folded, Fill::Rand, NumKind::None, AlphaKind::Rand, fold, true));
        }
    }
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for &n in N_LIST.iter() {
        cases_for(n, &mut out);
    }
    out
}

pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for &n in N_BIG.iter() {
        for leaf in [LeafKind::Base, LeafKind::Ext, LeafKind::Folded] {
            for num in [NumKind::None, NumKind::Rand] {
                push(&mut out, spec(n, leaf, Fill::Rand, num, AlphaKind::Rand, FoldKind::Plain, false));
            }
        }
        push(&mut out, spec(n, LeafKind::Ext, Fill::Rand, NumKind::None, AlphaKind::EqualToLeaf(LeafPos::Last), FoldKind::Plain, false));
    }
    out
}
