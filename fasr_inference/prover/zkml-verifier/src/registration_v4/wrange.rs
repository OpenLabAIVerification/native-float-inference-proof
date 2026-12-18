use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Mul, Neg, Sub};

use super::ew::{self, EwCaps, EwPolicy, EwSection};
use super::v6zk::{
    RangeProofV6, RangeVerifier, RegRoots, RegistrationV6, Refusal, NAME_C2P_OPENING, NAME_JOINT_OPENING_NOT_BUILT, NAME_PCS_KIND,
    NAME_R_W3, NAME_REG_MALFORMED, NAME_WEIGHT_RANGE,
};
use crate::frac_table_v6::{weight_spec, WeightKind};
use crate::wire;
use crate::Root;

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    n: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0; 64],
            n: 0,
            total: 0,
        }
    }

    fn block(&mut self, b: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = self.h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K256[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let mj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(mj);
            v[7] = v[6];
            v[6] = v[5];
            v[5] = v[4];
            v[4] = v[3].wrapping_add(t1);
            v[3] = v[2];
            v[2] = v[1];
            v[1] = v[0];
            v[0] = t1.wrapping_add(t2);
        }
        for i in 0..8 {
            self.h[i] = self.h[i].wrapping_add(v[i]);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u64;
        if self.n > 0 {
            let take = (64 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take;
            data = &data[take..];
            if self.n == 64 {
                let b = self.buf;
                self.block(&b);
                self.n = 0;
            }
        }
        while data.len() >= 64 {
            let mut b = [0u8; 64];
            b.copy_from_slice(&data[..64]);
            self.block(&b);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.n = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.total * 8;
        let mut pad = vec![0x80u8];
        let rem = (self.n + 1) % 64;
        let zeros = if rem <= 56 { 56 - rem } else { 120 - rem };
        pad.extend(std::iter::repeat(0u8).take(zeros));
        pad.extend_from_slice(&bits.to_be_bytes());
        let t = self.total;
        self.update(&pad);
        self.total = t;
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut s = Sha256::new();
    s.update(data);
    s.finalize()
}

// ---------------------------------------------------------------------------
// the field: base Goldilocks (or a toy prime) and E = F[X]/(X^3 - NR)
// ---------------------------------------------------------------------------

/// `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
/// The toy prime of the statistical tests.
pub const TOY_P: u64 = 65_521;

/// A field configuration: the prime, the cubic non-residue `NR` of
/// `X^3 - NR` (irreducible: `NR` is not a cube mod `P`), and a wire id.
pub trait FieldCfg: Copy + Clone + PartialEq + Eq + fmt::Debug + 'static {
    const P: u64;
    const NR: u64;
    const ID: u8;
}

/// Goldilocks, `E = F[X]/(X^3 - 7)`: the field of record (GF(p^3)).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Gl;
impl FieldCfg for Gl {
    const P: u64 = GOLDILOCKS_P;
    const NR: u64 = 7;
    const ID: u8 = 1;
}

/// `p = 65521`, `E = F[X]/(X^3 - 2)`: toy field for statistical tests only.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Toy;
impl FieldCfg for Toy {
    const P: u64 = TOY_P;
    const NR: u64 = 2;
    const ID: u8 = 2;
}

#[inline(always)]
fn mulmod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % p as u128) as u64
}
#[inline(always)]
fn addmod(a: u64, b: u64, p: u64) -> u64 {
    let (s, c) = a.overflowing_add(b);
    if c || s >= p { s.wrapping_sub(p) } else { s }
}
#[inline(always)]
fn submod(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { a.wrapping_sub(b).wrapping_add(p) }
}

fn powmod(mut a: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, a, p);
        }
        a = mulmod(a, a, p);
        e >>= 1;
    }
    r
}

/// An element of `E`: 3 canonical limbs below `P`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct E3<C: FieldCfg>(pub [u64; 3], PhantomData<C>);

impl<C: FieldCfg> E3<C> {
    pub const ZERO: Self = E3([0; 3], PhantomData);
    pub const ONE: Self = E3([1, 0, 0], PhantomData);

    /// From limbs, which must be canonical.
    pub fn from_limbs(l: [u64; 3]) -> Option<Self> {
        if l.iter().all(|&x| x < C::P) { Some(E3(l, PhantomData)) } else { None }
    }
    /// A base-field element from any `u64` (reduced).
    pub fn from_u64(x: u64) -> Self {
        E3([x % C::P, 0, 0], PhantomData)
    }
    /// A signed integer (negative values map to `P - |x|`).
    pub fn from_i64(x: i64) -> Self {
        let m = x.unsigned_abs() % C::P;
        let v = if x < 0 && m != 0 { C::P - m } else { m };
        E3([v, 0, 0], PhantomData)
    }
    pub fn is_zero(&self) -> bool {
        self.0 == [0; 3]
    }
    /// 3 limbs, uniform given 3 uniform words reduced from 128 bits each.
    pub fn from_wide(w: [u128; 3]) -> Self {
        E3([(w[0] % C::P as u128) as u64, (w[1] % C::P as u128) as u64, (w[2] % C::P as u128) as u64], PhantomData)
    }
    pub fn scale(self, k: u64) -> Self {
        let k = k % C::P;
        E3([mulmod(self.0[0], k, C::P), mulmod(self.0[1], k, C::P), mulmod(self.0[2], k, C::P)], PhantomData)
    }
    pub fn to_bytes(self) -> [u8; 24] {
        let mut b = [0u8; 24];
        for i in 0..3 {
            b[8 * i..8 * i + 8].copy_from_slice(&self.0[i].to_le_bytes());
        }
        b
    }
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() != 24 {
            return None;
        }
        let mut l = [0u64; 3];
        for i in 0..3 {
            l[i] = u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().ok()?);
        }
        Self::from_limbs(l)
    }
    /// The multiplicative inverse, `None` for zero.
    pub fn inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let p = C::P;
        let (a, b, c) = (self.0[0], self.0[1], self.0[2]);
        let r = C::NR % p;
        let m = |x: u64, y: u64| mulmod(x, y, p);
        // N = a^3 + r b^3 + r^2 c^3 - 3 r a b c
        let a3 = m(m(a, a), a);
        let b3 = m(r, m(m(b, b), b));
        let c3 = m(m(r, r), m(m(c, c), c));
        let abc = m(3 % p, m(r, m(m(a, b), c)));
        let n = submod(addmod(addmod(a3, b3, p), c3, p), abc, p);
        let ninv = powmod(n, p - 2, p);
        let x0 = submod(m(a, a), m(r, m(b, c)), p);
        let x1 = submod(m(r, m(c, c)), m(a, b), p);
        let x2 = submod(m(b, b), m(a, c), p);
        Some(E3([m(x0, ninv), m(x1, ninv), m(x2, ninv)], PhantomData))
    }
}

impl<C: FieldCfg> Add for E3<C> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        let p = C::P;
        E3([addmod(self.0[0], o.0[0], p), addmod(self.0[1], o.0[1], p), addmod(self.0[2], o.0[2], p)], PhantomData)
    }
}
impl<C: FieldCfg> Sub for E3<C> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        let p = C::P;
        E3([submod(self.0[0], o.0[0], p), submod(self.0[1], o.0[1], p), submod(self.0[2], o.0[2], p)], PhantomData)
    }
}
impl<C: FieldCfg> Neg for E3<C> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::ZERO - self
    }
}
impl<C: FieldCfg> Mul for E3<C> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        let p = C::P;
        let (a, b) = (self.0, o.0);
        let m = |x: u64, y: u64| mulmod(x, y, p);
        let r = C::NR % p;
        // x^3 = r, x^4 = r x.
        let c0 = addmod(m(a[0], b[0]), m(r, addmod(m(a[1], b[2]), m(a[2], b[1]), p)), p);
        let c1 = addmod(addmod(m(a[0], b[1]), m(a[1], b[0]), p), m(r, m(a[2], b[2])), p);
        let c2 = addmod(addmod(m(a[0], b[2]), m(a[1], b[1]), p), m(a[2], b[0]), p);
        E3([c0, c1, c2], PhantomData)
    }
}

/// Zero secret limbs. The crate forbids `unsafe`, so `black_box` keeps the stores alive.
pub fn scrub_e3<C: FieldCfg>(v: &mut [E3<C>]) {
    for x in v.iter_mut() {
        x.0 = [0u64; 3];
    }
    std::hint::black_box(&*v);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Batch inversion (Montgomery). `None` if any entry is zero. The prefix products of
/// secret inputs are zeroed before this returns, on both paths.
pub fn batch_inv<C: FieldCfg>(xs: &[E3<C>]) -> Option<Vec<E3<C>>> {
    let mut pre = Vec::with_capacity(xs.len());
    batch_inv_in(xs, &mut pre)
}

/// `batch_inv` over a caller-held prefix buffer. On return every `pre` cell is zero.
pub fn batch_inv_in<C: FieldCfg>(xs: &[E3<C>], pre: &mut Vec<E3<C>>) -> Option<Vec<E3<C>>> {
    let out = batch_inv_core(xs, pre);
    scrub_e3(pre);
    out
}

fn batch_inv_core<C: FieldCfg>(xs: &[E3<C>], pre: &mut Vec<E3<C>>) -> Option<Vec<E3<C>>> {
    let mut acc = E3::<C>::ONE;
    for x in xs {
        if x.is_zero() {
            return None;
        }
        pre.push(acc);
        acc = acc * *x;
    }
    let mut inv = acc.inv()?;
    let mut out = vec![E3::<C>::ZERO; xs.len()];
    for i in (0..xs.len()).rev() {
        out[i] = inv * pre[i];
        inv = inv * xs[i];
    }
    Some(out)
}

pub fn eq_table<C: FieldCfg>(r: &[E3<C>]) -> Vec<E3<C>> {
    let mut t = vec![E3::<C>::ONE];
    for ri in r {
        let one_minus = E3::<C>::ONE - *ri;
        let mut n = Vec::with_capacity(t.len() * 2);
        n.extend(t.iter().map(|&v| v * one_minus));
        n.extend(t.iter().map(|&v| v * *ri));
        t = n;
    }
    t
}

/// `eq(r, idx)` for one index.
pub fn eq_point<C: FieldCfg>(r: &[E3<C>], idx: usize) -> E3<C> {
    let mut v = E3::<C>::ONE;
    for (i, ri) in r.iter().enumerate() {
        v = v * if (idx >> i) & 1 == 1 { *ri } else { E3::<C>::ONE - *ri };
    }
    v
}

/// `v~(r) = sum_x v[x] eq(r, x)`; `v.len()` is at most `2^len(r)`.
pub fn mle_eval<C: FieldCfg>(v: &[E3<C>], r: &[E3<C>]) -> E3<C> {
    let t = eq_table(r);
    v.iter().zip(&t).fold(E3::<C>::ZERO, |a, (x, w)| a + *x * *w)
}

/// Lagrange interpolation of a degree-4 polynomial from its values at 0..=4.
pub fn interp5<C: FieldCfg>(g: &[E3<C>; 5], x: E3<C>) -> E3<C> {
    let mut acc = E3::<C>::ZERO;
    for k in 0..5i64 {
        let mut num = E3::<C>::ONE;
        let mut den = 1i64;
        for j in 0..5i64 {
            if j != k {
                num = num * (x - E3::<C>::from_i64(j));
                den *= k - j;
            }
        }
        let dinv = E3::<C>::from_i64(den).inv().expect("nonzero denominator");
        acc = acc + g[k as usize] * num * dinv;
    }
    acc
}

// ---------------------------------------------------------------------------
// kinds, grids, the table
// ---------------------------------------------------------------------------

/// `f` of the BF16 embedding cells: `7 - FTZ_EXP` with `FTZ_EXP = -14` (`zkml-reduction/src/bf16.rs`).
/// A test in the root crate pins the 3 numbers together.
pub const EMB_BF16_FRAC: u32 = 21;
// The 2 copies of 21 (this one and the x0 frac of the F-1 table) cannot drift apart.
const _: () = assert!(EMB_BF16_FRAC == crate::frac_table_v6::FRAC_EMB_BF16);
/// The flush-to-zero exponent of the proven BF16 stream: a nonzero value is a normal with exponent `>= -14`.
pub const EMB_BF16_FTZ_EXP: i32 = -14;

pub const EMB_BF16_E_HI: i32 = 0;
/// Largest shift `j` of the `EmbBf16` grid: `E_hi - FTZ_EXP`.
pub const EMB_BF16_J_MAX: u32 = (EMB_BF16_E_HI - EMB_BF16_FTZ_EXP) as u32;
/// Maximum integer magnitude of `EmbBf16` at `EMB_BF16_E_HI = 0`: `255 << 14 = 4,177,920 < 2^22`.
pub const EMB_BF16_MAX_ABS: u64 = 255u64 << EMB_BF16_J_MAX;
/// Exclusive integer magnitude bit-width pinned at `0xF7` for `x0(gather)` (`|x0| < 2^22 << 2^35`).
pub const EMB_BF16_V7_MAG_BITS: u32 = 22;
/// Upstream Mode T v2 integer magnitude bit-width obligation (`|X| < 2^35`).
pub const V7_UPSTREAM_MAG_BITS: u32 = 35;
/// Maximum `E_hi` admitted at statement `0xF7` so `x0(gather)` satisfies `|x0| < 2^22 << 2^35`
/// and `S_x0 = sum x0^2 < 2^55 << p` without a separate `X_R` opening.
pub const EMB_BF16_V7_MAX_E_HI: i32 = 0;
/// The refusal text of an embedding value whose exponent is above `E_hi`.
pub const NAME_WRANGE_EMB_BF16_EXP: &str = "embedding value above the exponent bound E_hi of kind EmbBf16";
/// Refusal text when `E_hi` violates the `0xF7` `x0(gather)` bound (`E_hi > 0` or `< FTZ_EXP`).
pub const NAME_V7_EMB_BF16_E_HI: &str =
    "EmbBf16 E_hi exceeds 0 at statement 0xF7 (breaks |x0| < 2^22 << 2^35 bound)";

const _: () = assert!(EMB_BF16_E_HI == EMB_BF16_V7_MAX_E_HI);
const _: () = assert!(EMB_BF16_MAX_ABS < (1u64 << EMB_BF16_V7_MAG_BITS));
const _: () = assert!(EMB_BF16_V7_MAG_BITS < V7_UPSTREAM_MAG_BITS);
const _: () = assert!(
    (crate::frac_table_v6::NORMED_D_MODEL as u128)
        * (EMB_BF16_MAX_ABS as u128)
        * (EMB_BF16_MAX_ABS as u128)
        < (1u128 << 55)
);
const _: () = assert!((1u64 << 55) < GOLDILOCKS_P);

/// Check that `e_hi <= EMB_BF16_V7_MAX_E_HI` (`0`) at statement `0xF7`, pinning
/// `|x0| < 2^22 << 2^35` and `S_x0 < 2^55 << p` for `x0(gather)` without a separate `X_R`
/// opening. Refuses `e_hi > 0` (or `e_hi < EMB_BF16_FTZ_EXP`) by [`NAME_V7_EMB_BF16_E_HI`].
/// Inert outside `0xF7`.
pub const fn check_v7_emb_bf16_e_hi_val(stmt: u8, e_hi: i32) -> Result<(), &'static str> {
    if !crate::fasr_next::is_v7zk(stmt) {
        return Ok(());
    }
    if e_hi > EMB_BF16_V7_MAX_E_HI || e_hi < EMB_BF16_FTZ_EXP {
        return Err(NAME_V7_EMB_BF16_E_HI);
    }
    Ok(())
}

/// Check the compiled [`EMB_BF16_E_HI`] invariant at statement byte `stmt` (`0xF7` only).
pub const fn check_v7_emb_bf16_e_hi(stmt: u8) -> Result<(), &'static str> {
    check_v7_emb_bf16_e_hi_val(stmt, EMB_BF16_E_HI)
}

/// True iff an unsigned `x0(gather)` integer magnitude satisfies the `0xF7` bound
/// (`|x0| <= EMB_BF16_MAX_ABS < 2^22 << 2^35`).
pub const fn emb_bf16_x0_within_v7_bound(abs_val: u64) -> bool {
    abs_val <= EMB_BF16_MAX_ABS && abs_val < (1u64 << EMB_BF16_V7_MAG_BITS)
}

/// Is `a = |m|` (`m = v * 2^21`) on the `EmbBf16` grid: `a = (128 + t) * 2^j`, `0 <= t <= 127`,
/// `0 <= j <= E_hi + 14` (a BF16 normal with 8 significant bits, FTZ below `2^-14`)? `0` is on it.
/// The same arithmetic for every cell.
pub fn emb_bf16_abs_on_grid(a: u64) -> bool {
    if a == 0 {
        return true;
    }
    let p = 63 - a.leading_zeros();
    p >= 7 && p - 7 <= EMB_BF16_J_MAX && a.trailing_zeros() >= p - 7
}

/// The sorted `EmbBf16` grid (`2^8 (E_hi + 15) + 1` values).
pub fn emb_bf16_grid() -> Vec<i64> {
    let mut pos: Vec<i64> = Vec::new();
    for j in 0..=EMB_BF16_J_MAX {
        for t in 128..256i64 {
            pos.push(t << j);
        }
    }
    pos.sort_unstable();
    pos.dedup();
    let mut g: Vec<i64> = pos.iter().rev().map(|&x| -x).collect();
    g.push(0);
    g.extend(pos);
    g
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Zero = 0,
    Q = 1,
    K = 2,
    V = 3,
    O = 4,
    Gate = 5,
    Up = 6,
    Down = 7,
    Embed = 8,
    EmbBf16 = 9,
}

impl Kind {
    /// The 8 weight kinds of the table, in canonical order.
    pub const WEIGHT: [Kind; 8] = [Kind::Q, Kind::K, Kind::V, Kind::O, Kind::Gate, Kind::Up, Kind::Down, Kind::Embed];
    /// The 9 kinds of the table of record: [`Self::WEIGHT`], then `EmbBf16`.
    pub const RECORD: [Kind; 9] =
        [Kind::Q, Kind::K, Kind::V, Kind::O, Kind::Gate, Kind::Up, Kind::Down, Kind::Embed, Kind::EmbBf16];

    pub fn code(self) -> u64 {
        self as u64
    }
    pub fn from_code(c: u8) -> Option<Kind> {
        [Kind::Zero, Kind::Q, Kind::K, Kind::V, Kind::O, Kind::Gate, Kind::Up, Kind::Down, Kind::Embed, Kind::EmbBf16]
            .into_iter()
            .find(|k| *k as u8 == c)
    }
    /// The F-1 weight kind (`None` for `Zero` and for `EmbBf16`, which is not an F-1 kind).
    pub fn weight_kind(self) -> Option<WeightKind> {
        Some(match self {
            Kind::Zero | Kind::EmbBf16 => return None,
            Kind::Q => WeightKind::Q,
            Kind::K => WeightKind::K,
            Kind::V => WeightKind::V,
            Kind::O => WeightKind::O,
            Kind::Gate => WeightKind::Gate,
            Kind::Up => WeightKind::Up,
            Kind::Down => WeightKind::Down,
            Kind::Embed => WeightKind::Embed,
        })
    }
    /// `d_max = s_max - s_min` of F-1.
    pub fn d_max(self) -> u32 {
        if self == Kind::EmbBf16 {
            return EMB_BF16_J_MAX;
        }
        self.weight_kind().map_or(0, |w| {
            let s = weight_spec(w);
            s.s_max - s.s_min
        })
    }
    /// `M_k` of F-1 (0 for `Zero`).
    pub fn m_k(self) -> u64 {
        if self == Kind::EmbBf16 {
            return 255u64 << EMB_BF16_J_MAX;
        }
        self.weight_kind().map_or(0, |w| weight_spec(w).max_abs)
    }
    /// The fixed leaf frac `f_k = 9 + s_max` of F-1 (0 for `Zero`).
    pub fn frac(self) -> u32 {
        if self == Kind::EmbBf16 {
            return EMB_BF16_FRAC;
        }
        self.weight_kind().map_or(0, |w| weight_spec(w).frac)
    }
    /// `(s_min, s_max)` of F-1: the per-matrix scale exponents the kind admits (`None` for `Zero`).
    pub fn s_range(self) -> Option<(u32, u32)> {
        self.weight_kind().map(|w| {
            let s = weight_spec(w);
            (s.s_min, s.s_max)
        })
    }
    /// The sorted grid values `m` of this kind (`e_cap` bounds the E4M3 kinds; `EmbBf16` ignores it).
    pub fn grid_values(self, e_cap: u32) -> Vec<i64> {
        if self == Kind::EmbBf16 { emb_bf16_grid() } else { grid(self.d_max(), e_cap) }
    }
    /// Does the tuple of this kind carry `a' = |m|`?
    pub fn a_prime_is_abs(self) -> bool {
        matches!(self, Kind::Down | Kind::O)
    }
    /// Does the tuple of this kind carry `a' = m^2` (the OI-22 amendment, W4 of E(W))?
    pub fn a_prime_is_square(self) -> bool {
        matches!(self, Kind::Gate | Kind::Up)
    }
    /// The `a'` of a mantissa `m` of this kind: `|m|` (`down`, `o`), `m^2` (`gate`, `up`), else 0.
    /// The grids bound `|m|` far below `2^31`, so the square fits an `i64`.
    pub fn a_prime(self, m: i64) -> i64 {
        if self.a_prime_is_abs() {
            m.abs()
        } else if self.a_prime_is_square() {
            m.wrapping_mul(m)
        } else {
            0
        }
    }
}

/// `U1`: the 126 positive finite OCP E4M3 magnitudes times `2^9` (integers),
/// restricted to exponent field `<= e_cap` (15 for the real table).
pub fn u1(e_cap: u32) -> Vec<i64> {
    let mut v: Vec<i64> = (1..=7).collect();
    for e in 1..=e_cap.min(15) {
        for k in 0..8i64 {
            if e == 15 && k == 7 {
                continue; // NaN
            }
            v.push((8 + k) << (e - 1));
        }
    }
    v
}

/// The sorted grid `G_d`: `0` and `+-u * 2^j` for `u in U1(e_cap)`, `j <= d`.
/// `|G_d| = 2 (126 + 8 d) + 1` at `e_cap = 15`.
pub fn grid(d: u32, e_cap: u32) -> Vec<i64> {
    let mut pos: Vec<i64> = Vec::new();
    for j in 0..=d {
        for u in u1(e_cap) {
            pos.push(u << j);
        }
    }
    pos.sort_unstable();
    pos.dedup();
    let mut g: Vec<i64> = pos.iter().rev().map(|&x| -x).collect();
    g.push(0);
    g.extend(pos);
    g
}

pub type Tuple = (Kind, i64, i64);

/// The public table of `kinds` (each at `e_cap`), then the zero tuple.
pub fn table_for(kinds: &[Kind], e_cap: u32) -> Vec<Tuple> {
    let mut t = Vec::new();
    for &k in kinds {
        for v in k.grid_values(e_cap) {
            t.push((k, v, k.a_prime(v)));
        }
    }
    t.push((Kind::Zero, 0, 0));
    t
}

// ---------------------------------------------------------------------------
// the layout
// ---------------------------------------------------------------------------

/// Chunks of the `embedding` slot of the trunk `X_R` (`2^28` cells of `2^19`).
pub const XR_EMBED_CHUNKS: usize = 512;

/// Layout ids on the wire.
pub const LAYOUT_LLAMA32_1B: u8 = 1;
pub const LAYOUT_TOY_SMALL: u8 = 2;
pub const LAYOUT_TOY_FULLTABLE: u8 = 3;

pub const LAYOUT_TOY_FULLTABLE_DYADIC: u8 = 4;

/// A public layout of the cube of `n_vars` variables: `kinds.len()` looked-up
/// chunks of `2^chunk_log` cells first, then the table cells (first unlooked
/// cells), the pad slot at `[2^n - 2^pad_vars, 2^n)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub id: u8,
    pub n_vars: u32,
    pub chunk_log: u32,
    pub pad_vars: u32,
    pub kinds: Vec<Kind>,
    pub table: Vec<Tuple>,

    pub dyadic: bool,
}

impl Layout {
    pub fn new(
        id: u8,
        n_vars: u32,
        chunk_log: u32,
        pad_vars: u32,
        kinds: Vec<Kind>,
        table: Vec<Tuple>,
    ) -> Result<Layout, String> {
        if n_vars == 0 || n_vars > 40 || chunk_log >= n_vars || pad_vars >= n_vars {
            return Err("layout variable counts".into());
        }
        let l = Layout { id, n_vars, chunk_log, pad_vars, kinds, table, dyadic: false };
        if l.table_start() + l.table.len() > l.pad_start() {
            return Err("data, table and pad overlap".into());
        }
        if l.kinds.len() > (1usize << (n_vars - chunk_log)) {
            return Err("more chunks than the cube holds".into());
        }
        Ok(l)
    }
    pub fn n_cells(&self) -> usize {
        1usize << self.n_vars
    }
    pub fn chunk_cells(&self) -> usize {
        1usize << self.chunk_log
    }
    pub fn data_cells(&self) -> usize {
        self.kinds.len() << self.chunk_log
    }
    /// First table cell (the first unlooked chunk boundary).
    pub fn table_start(&self) -> usize {
        self.data_cells()
    }
    pub fn pad_start(&self) -> usize {
        self.n_cells() - (1usize << self.pad_vars)
    }
    /// Length of the mask block `M` (`5 n` coefficients, then its pad slot).
    pub fn mask_len(&self) -> usize {
        (5 * self.n_vars as usize + 8).next_power_of_two()
    }
    /// The per-kind runs of the table: `(kind, offset, grid values)`.
    pub fn kind_grids(&self) -> Vec<(Kind, usize, Vec<i64>)> {
        let mut out: Vec<(Kind, usize, Vec<i64>)> = Vec::new();
        for (i, (k, v, _)) in self.table.iter().enumerate() {
            match out.last_mut() {
                Some((lk, _, vs)) if lk == k => vs.push(*v),
                _ => out.push((*k, i, vec![*v])),
            }
        }
        out
    }
    /// The grid of `kind` as `(table offset, values)`, `None` if the table has none.
    pub fn kind_grid(&self, kind: Kind) -> Option<(usize, Vec<i64>)> {
        self.kind_grids().into_iter().find(|(k, ..)| *k == kind).map(|(_, o, v)| (o, v))
    }

    /// This layout with the dyadic cell encoding (digest v2).
    pub fn with_dyadic(mut self) -> Layout {
        self.dyadic = true;
        self
    }

    /// The frac of the cells of `kind`: `f_k` under the dyadic encoding, else 0.
    pub fn frac_of(&self, kind: Kind) -> u32 {
        if self.dyadic { kind.frac() } else { 0 }
    }

    /// `2^-f` in `E`.
    pub fn pow2_inv<C: FieldCfg>(f: u32) -> E3<C> {
        let two_inv = E3::<C>::from_u64(2).inv().expect("2 is a unit of an odd prime field");
        (0..f).fold(E3::<C>::ONE, |a, _| a * two_inv)
    }

    /// The scale `2^-f_k` of the cells of `kind` (1 when the layout is not dyadic).
    pub fn cell_scale<C: FieldCfg>(&self, kind: Kind) -> E3<C> {
        Self::pow2_inv::<C>(self.frac_of(kind))
    }

    /// The committed cell of the integer mantissa `m` in a chunk of `kind`.
    pub fn cell_value<C: FieldCfg>(&self, kind: Kind, m: i64) -> E3<C> {
        let v = E3::<C>::from_i64(m);
        if self.frac_of(kind) == 0 { v } else { v * self.cell_scale::<C>(kind) }
    }

    /// 32 B digest of everything public that the proof depends on.
    pub fn digest(&self) -> Root {
        let mut h = Sha256::new();
        h.update(if self.dyadic { &b"FASR-RWRANGE-LAYOUT-v2"[..] } else { &b"FASR-RWRANGE-LAYOUT-v1"[..] });
        h.update(&[self.id]);
        h.update(&self.n_vars.to_le_bytes());
        h.update(&self.chunk_log.to_le_bytes());
        h.update(&self.pad_vars.to_le_bytes());
        h.update(&(self.kinds.len() as u64).to_le_bytes());
        let kb: Vec<u8> = self.kinds.iter().map(|k| *k as u8).collect();
        h.update(&kb);
        h.update(&(self.table.len() as u64).to_le_bytes());
        for (k, v, a) in &self.table {
            h.update(&[*k as u8]);
            h.update(&v.to_le_bytes());
            h.update(&a.to_le_bytes());
        }
        if self.dyadic {
            for k in Kind::RECORD {
                h.update(&[k as u8]);
                h.update(&k.frac().to_le_bytes());
            }
            h.update(&EMB_BF16_E_HI.to_le_bytes());
        }
        h.finalize()
    }

    /// `(l_C~(r), kappa~(r))`: the 2 public selectors at `r`.
    pub fn selectors<C: FieldCfg>(&self, r: &[E3<C>]) -> (E3<C>, E3<C>) {
        assert_eq!(r.len(), self.n_vars as usize);
        let eqh = eq_table(&r[self.chunk_log as usize..]);
        let (mut l, mut k) = (E3::<C>::ZERO, E3::<C>::ZERO);
        for (c, kind) in self.kinds.iter().enumerate() {
            l = l + eqh[c];
            k = k + eqh[c].scale(kind.code());
        }
        (l, k)
    }

    /// `g_t = 1 / (alpha - phi_t)` over the table, `None` if some `phi_t = alpha`.
    pub fn table_g<C: FieldCfg>(&self, alpha: E3<C>, beta: E3<C>) -> Option<Vec<E3<C>>> {
        let beta2 = beta * beta;
        let ds: Vec<E3<C>> = self
            .table
            .iter()
            .map(|(k, v, a)| {
                alpha - (E3::<C>::from_u64(k.code()) + beta * self.cell_value::<C>(*k, *v) + beta2 * E3::<C>::from_i64(*a))
            })
            .collect();
        batch_inv(&ds)
    }

    /// `P~(r) = sum_t g_t eq(r, t0 + t)`.
    pub fn public_p<C: FieldCfg>(&self, r: &[E3<C>], g: &[E3<C>]) -> E3<C> {
        let t0 = self.table_start();
        g.iter().enumerate().fold(E3::<C>::ZERO, |a, (t, gt)| a + *gt * eq_point(r, t0 + t))
    }

    pub fn canonical_xr_kinds(layers: usize) -> Vec<Kind> {
        let mut kinds = vec![Kind::EmbBf16; XR_EMBED_CHUNKS];
        kinds.extend(std::iter::repeat(Kind::Embed).take(XR_EMBED_CHUNKS));
        let mut run = |k: Kind, n: usize| kinds.extend(std::iter::repeat(k).take(n));
        for _ in 0..layers {
            run(Kind::Gate, 32);
            run(Kind::Up, 32);
            run(Kind::Down, 32);
        }
        for _ in 0..layers {
            run(Kind::Q, 8);
            run(Kind::O, 8);
        }
        for _ in 0..layers {
            run(Kind::K, 2);
            run(Kind::V, 2);
        }
        kinds
    }

    /// The canonical `X_R` layout of `layers` layers with the dyadic table (digest v2). `id`
    /// is the wire id. The cube is 31 variables with the pad slot `2^25`, as `pe` gives for 16 layers.
    pub fn canonical_xr(id: u8, layers: usize) -> Result<Layout, String> {
        Ok(Layout::new(id, 31, 19, 25, Self::canonical_xr_kinds(layers), table_for(&Kind::RECORD, 15))?.with_dyadic())
    }

    pub fn llama32_1b_v2() -> Layout {
        Self::canonical_xr(LAYOUT_LLAMA32_1B, 16).expect("real layout")
    }

    /// [`Self::llama32_1b_v2`] (the layout of record; the provisional order is retired).
    pub fn llama32_1b() -> Layout {
        Self::llama32_1b_v2()
    }

    /// A small cube (512 cells) with a reduced table (kinds `down`, `o`, `k`, `embed`
    /// at exponent cap 2): every code path of the argument, in a test-sized shape.
    pub fn toy_small() -> Layout {
        let kinds = vec![Kind::Down, Kind::O, Kind::K, Kind::Embed, Kind::Down, Kind::Zero, Kind::K, Kind::O];
        let table = table_for(&[Kind::Down, Kind::O, Kind::K, Kind::Embed], 2);
        Layout::new(LAYOUT_TOY_SMALL, 10, 4, 7, kinds, table).expect("toy layout")
    }

    /// The full 2,297-tuple table over a 8,192-cell cube (18 data chunks of 16 cells).
    pub fn toy_fulltable() -> Layout {
        let mut kinds = Vec::new();
        for k in Kind::WEIGHT {
            kinds.extend([k, k]);
        }
        kinds.extend([Kind::Zero, Kind::Zero]);
        Layout::new(LAYOUT_TOY_FULLTABLE, 13, 4, 10, kinds, table_for(&Kind::WEIGHT, 15)).expect("toy full layout")
    }

    /// [`Self::toy_fulltable`] with the dyadic cell encoding of the real layout (id 4).
    pub fn toy_fulltable_dyadic() -> Layout {
        let mut l = Layout::toy_fulltable().with_dyadic();
        l.id = LAYOUT_TOY_FULLTABLE_DYADIC;
        l
    }

    pub fn by_id(id: u8) -> Option<Layout> {
        match id {
            LAYOUT_LLAMA32_1B => Some(Layout::llama32_1b()),
            LAYOUT_TOY_SMALL => Some(Layout::toy_small()),
            LAYOUT_TOY_FULLTABLE => Some(Layout::toy_fulltable()),
            LAYOUT_TOY_FULLTABLE_DYADIC => Some(Layout::toy_fulltable_dyadic()),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// transcript and the R-W3 rule
// ---------------------------------------------------------------------------

/// What a transcript did, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Absorb(&'static str),
    Challenge(&'static str),
    /// The ONE joint opening: `roots` roots, `claims` claims, 1 point.
    JointOpen { roots: usize, claims: usize },
    /// An opening that reads one root or one claim alone (always a violation).
    SplitOpen(&'static str),
}

/// Absorbing and marking: the part of a transcript that does not name a field.
pub trait Sponge {
    fn absorb(&mut self, label: &'static str, data: &[u8]);
    fn mark(&mut self, e: Event);

    fn state_digest(&self) -> Option<[u8; 32]> {
        None
    }
}

/// Prover and verifier talk to the transcript only through these traits.
pub trait Challenger<C: FieldCfg>: Sponge {
    fn challenge(&mut self, label: &'static str) -> E3<C>;
}

#[derive(Clone, Debug)]
pub struct Transcript {
    h: [u8; 32],
    pub events: Vec<Event>,
}

pub const FS_STMT_BYTE: u8 = crate::fasr_next::STMT_DEV_V6ZK;
/// Policy byte the transcript binds: hiding mode 7.
pub const FS_POLICY_BYTE: u8 = crate::statement_v14::MODE_7;

impl Transcript {

    pub fn digest(&self) -> [u8; 32] {
        self.h
    }

    /// Domain, statement byte, policy byte, layout digest, in this order (prover and verifier).
    pub fn new(domain: &[u8], layout_digest: &Root) -> Self {
        Self::bound(domain, FS_STMT_BYTE, FS_POLICY_BYTE, layout_digest)
    }

    /// [`Self::new`] with the 14 B `REG14` header (`rv`, `lp`, `N_max`) taken into the initial
    /// state (no event: the R-W3 event rule is unchanged). `None` is [`Self::new`]. A registered
    /// argument runs under `Some`, so `rv` and `N_max` cannot change on any route (P2-6).
    pub fn new_hdr(domain: &[u8], layout_digest: &Root, hdr: Option<&[u8; 14]>) -> Self {
        let mut t = Self::new(domain, layout_digest);
        if let Some(b) = hdr {
            let mut s = Sha256::new();
            s.update(b"FASR-RWRANGE-REG14-v1");
            s.update(&t.h);
            s.update(b);
            t.h = s.finalize();
        }
        t
    }

    fn bound(domain: &[u8], stmt: u8, policy: u8, layout_digest: &Root) -> Self {
        let mut h = Sha256::new();
        h.update(b"FASR-RWRANGE-TS-v1");
        h.update(&(domain.len() as u64).to_le_bytes());
        h.update(domain);
        h.update(&[stmt, policy]);
        h.update(layout_digest);
        Transcript { h: h.finalize(), events: Vec::new() }
    }
}

impl Sponge for Transcript {
    fn absorb(&mut self, label: &'static str, data: &[u8]) {
        let mut s = Sha256::new();
        s.update(b"A");
        s.update(&self.h);
        s.update(&(label.len() as u64).to_le_bytes());
        s.update(label.as_bytes());
        s.update(&(data.len() as u64).to_le_bytes());
        s.update(data);
        self.h = s.finalize();
        self.events.push(Event::Absorb(label));
    }
    fn mark(&mut self, e: Event) {
        self.events.push(e);
    }
    fn state_digest(&self) -> Option<[u8; 32]> {
        Some(self.h)
    }
}

impl<C: FieldCfg> Challenger<C> for Transcript {
    fn challenge(&mut self, label: &'static str) -> E3<C> {
        let mut w = [0u128; 3];
        for (k, wk) in w.iter_mut().enumerate() {
            let mut s = Sha256::new();
            s.update(b"C");
            s.update(&self.h);
            s.update(label.as_bytes());
            s.update(&[k as u8]);
            let d = s.finalize();
            *wk = u128::from_le_bytes(d[..16].try_into().expect("16 bytes"));
        }
        let mut s = Sha256::new();
        s.update(b"N");
        s.update(&self.h);
        s.update(label.as_bytes());
        self.h = s.finalize();
        self.events.push(Event::Challenge(label));
        E3::from_wide(w)
    }
}

/// Test-only challenger: returns scripted challenges in order and ignores
/// absorbs. It lets the rank test fix the challenges, as in the interactive form.
#[derive(Clone, Debug)]
pub struct Scripted<C: FieldCfg> {
    pub script: Vec<E3<C>>,
    pub pos: usize,
    pub events: Vec<Event>,
}

impl<C: FieldCfg> Sponge for Scripted<C> {
    fn absorb(&mut self, label: &'static str, _data: &[u8]) {
        self.events.push(Event::Absorb(label));
    }
    fn mark(&mut self, e: Event) {
        self.events.push(e);
    }
}

impl<C: FieldCfg> Challenger<C> for Scripted<C> {
    fn challenge(&mut self, label: &'static str) -> E3<C> {
        let v = self.script[self.pos];
        self.pos += 1;
        self.events.push(Event::Challenge(label));
        v
    }
}

/// The event sequence that the rule requires for `n` variables.
pub fn rw3_expected(n: usize) -> Vec<Event> {
    let mut v = vec![
        Event::Absorb("R_R"),
        Event::Absorb("R_A"),
        Event::Challenge("alpha"),
        Event::Challenge("beta"),
        Event::Absorb("R_H"),
    ];
    v.extend((0..n).map(|_| Event::Challenge("tau")));
    v.push(Event::Challenge("lambda"));
    v.push(Event::Absorb("S_H"));
    v.push(Event::Challenge("eps"));
    for _ in 0..n {
        v.push(Event::Absorb("msg"));
        v.push(Event::Challenge("r"));
    }
    v.push(Event::Absorb("finals"));
    v.push(Event::JointOpen { roots: 3, claims: 5 });
    v
}

/// **Refined R-W3 as a rule on transcript events.** `R_R` is absorbed strictly
/// before the first challenge; `R_A` before `alpha` and `beta`; `R_H` after them
/// (the helper column depends on `alpha`) and before `tau`; the 5 claims that read
/// `X_R` or `Y` are opened in ONE joint opening after the last round. Any split
/// opening, any other order and any missing or extra event is a violation, and the
/// `Err` names the first one.
pub fn rw3_check(events: &[Event], n: usize) -> Result<(), String> {
    if let Some(i) = events.iter().position(|e| matches!(e, Event::SplitOpen(_))) {
        return Err(format!("event {i}: an opening that reads X_R and Y apart (split values are refused)"));
    }
    let first_chal = events.iter().position(|e| matches!(e, Event::Challenge(_)));
    let abs_rr = events.iter().position(|e| *e == Event::Absorb("R_R"));
    match (abs_rr, first_chal) {
        (None, _) => return Err("R_R is never absorbed".into()),
        (Some(a), Some(c)) if c < a => return Err(format!("event {c}: a challenge precedes the absorb of R_R")),
        _ => {}
    }
    let want = rw3_expected(n);
    for (i, w) in want.iter().enumerate() {
        match events.get(i) {
            Some(g) if g == w => {}
            Some(g) => return Err(format!("event {i}: {g:?}, the rule needs {w:?}")),
            None => return Err(format!("event {i}: missing, the rule needs {w:?}")),
        }
    }
    if events.len() != want.len() {
        return Err(format!("{} events after the rule's {}", events.len() - want.len(), want.len()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// the proof and its codec
// ---------------------------------------------------------------------------

/// Commitment kind of the proof header.
pub const PCS_REF_IDEAL: u8 = 1;
pub const PCS_TRUSTING_DEV: u8 = 2;

pub const PCS_C2P_V6: u8 = 3;

const PROOF_MAGIC: &[u8; 8] = b"FASRWR06";
const PROOF_VERSION: u32 = 1;

/// The R-WRANGE proof of a registration, field `C`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof<C: FieldCfg> {
    pub layout_id: u8,
    pub pcs_kind: u8,
    pub layout_digest: Root,
    pub r_r: Root,
    pub r_a: Root,
    pub r_h: Root,
    /// `S_H = sum_x H(x)`, a linear function of the mask block.
    pub s_h: E3<C>,
    /// The round messages: `g_i(0..=4)`.
    pub msgs: Vec<[E3<C>; 5]>,
    pub h_r: E3<C>,
    /// `D = beta m~(r) + beta^2 a'~(r)`, never the 2 values apart.
    pub d_r: E3<C>,
    pub mu_r: E3<C>,
    /// `H(r)`, a linear function of the mask block.
    pub hm_r: E3<C>,
    pub opening: Vec<u8>,
}

impl<C: FieldCfg> Proof<C> {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(PROOF_MAGIC);
        wire::put_u32(&mut w, PROOF_VERSION);
        w.extend_from_slice(&[C::ID, self.layout_id, self.pcs_kind, self.msgs.len() as u8]);
        w.extend_from_slice(&self.layout_digest);
        for r in [&self.r_r, &self.r_a, &self.r_h] {
            w.extend_from_slice(r);
        }
        w.extend_from_slice(&self.s_h.to_bytes());
        for m in &self.msgs {
            for e in m {
                w.extend_from_slice(&e.to_bytes());
            }
        }
        for e in [self.h_r, self.d_r, self.mu_r, self.hm_r] {
            w.extend_from_slice(&e.to_bytes());
        }
        wire::put_bytes(&mut w, &self.opening);
        w
    }

    /// Total decoder of a PREFIX of `buf`; returns the proof and the bytes used.
    /// Every truncation, a bad magic, version, field id, a non-canonical limb or an
    /// `n_vars` that is not the layout's refuses; it never panics.
    pub fn from_bytes_prefix(buf: &[u8]) -> Result<(Self, usize), String> {
        let bad = |e: wire::WireError| format!("{e:?}");
        let mut r = wire::Reader::new(buf);
        if r.take(8).map_err(bad)? != &PROOF_MAGIC[..] {
            return Err("magic".into());
        }
        let v = r.u32().map_err(bad)?;
        if v != PROOF_VERSION {
            return Err(format!("proof version {v}"));
        }
        let hdr = r.take(4).map_err(bad)?;
        let (fid, layout_id, pcs_kind, n) = (hdr[0], hdr[1], hdr[2], hdr[3] as usize);
        if fid != C::ID {
            return Err(format!("field id {fid}, this verifier reads {}", C::ID));
        }
        if n == 0 || n > 40 {
            return Err(format!("n_vars {n}"));
        }
        let layout_digest = r.arr32().map_err(bad)?;
        let (r_r, r_a, r_h) = (r.arr32().map_err(bad)?, r.arr32().map_err(bad)?, r.arr32().map_err(bad)?);
        let e = |r: &mut wire::Reader<'_>| -> Result<E3<C>, String> {
            let b = r.take(24).map_err(bad)?;
            E3::<C>::from_bytes(b).ok_or_else(|| "non-canonical limb".to_string())
        };
        let s_h = e(&mut r)?;
        let mut msgs = Vec::with_capacity(n);
        for _ in 0..n {
            let mut g = [E3::<C>::ZERO; 5];
            for x in &mut g {
                *x = e(&mut r)?;
            }
            msgs.push(g);
        }
        let (h_r, d_r, mu_r, hm_r) = (e(&mut r)?, e(&mut r)?, e(&mut r)?, e(&mut r)?);
        let opening = r.bytes().map_err(bad)?;
        let used = buf.len() - r.remaining();
        Ok((
            Proof { layout_id, pcs_kind, layout_digest, r_r, r_a, r_h, s_h, msgs, h_r, d_r, mu_r, hm_r, opening },
            used,
        ))
    }
}

// ---------------------------------------------------------------------------
// the joint opening (abstract in Phase 1)
// ---------------------------------------------------------------------------

/// What a claim evaluates its vector against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClaimPoint<C: FieldCfg> {
    /// The multilinear extension at `r`: weights `eq(r, .)`.
    Mle(Vec<E3<C>>),
    /// Explicit weights on a prefix of the vector (the rest are 0).
    Weights(Vec<E3<C>>),
}

/// `sum over terms coef * <vector, weights> = value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenClaim<C: FieldCfg> {
    /// `(root index, vector index in that root, coefficient)`.
    pub terms: Vec<(usize, usize, E3<C>)>,
    pub point: ClaimPoint<C>,
    pub value: E3<C>,
}

pub const ROOT_VECS: [usize; 3] = [1, 2, 2];

/// The 5 claims of the argument, in the order that `rw3_expected` counts them.
pub fn open_claims<C: FieldCfg>(
    n: usize,
    r: &[E3<C>],
    beta: E3<C>,
    p: &Proof<C>,
) -> Vec<OpenClaim<C>> {
    let beta2 = beta * beta;
    let mut mono = Vec::with_capacity(5 * n);
    let mut ws = Vec::with_capacity(5 * n);
    let half = E3::<C>::from_u64(1u64 << (n - 1));
    for ri in r.iter().take(n) {
        let mut pw = E3::<C>::ONE;
        for j in 0..5 {
            mono.push(pw);
            pw = pw * *ri;
            ws.push(if j == 0 { half.scale(2) } else { half });
        }
    }
    vec![
        OpenClaim { terms: vec![(0, 0, beta), (1, 0, beta2)], point: ClaimPoint::Mle(r.to_vec()), value: p.d_r },
        OpenClaim { terms: vec![(1, 1, E3::ONE)], point: ClaimPoint::Mle(r.to_vec()), value: p.mu_r },
        OpenClaim { terms: vec![(2, 0, E3::ONE)], point: ClaimPoint::Mle(r.to_vec()), value: p.h_r },
        OpenClaim { terms: vec![(2, 1, E3::ONE)], point: ClaimPoint::Weights(mono), value: p.hm_r },
        OpenClaim { terms: vec![(2, 1, E3::ONE)], point: ClaimPoint::Weights(ws), value: p.s_h },
    ]
}

pub fn pad_slot_guard<C: FieldCfg>(claims: &[OpenClaim<C>], layout: &Layout) -> Result<(), Refusal> {
    pad_slot_guard_at(claims, 5 * layout.n_vars as usize, layout.pad_start())
}

/// [`pad_slot_guard`] with the 2 bounds given (the control passes bounds that cover every cell).
#[doc(hidden)]
pub fn pad_slot_guard_at<C: FieldCfg>(claims: &[OpenClaim<C>], mask_bound: usize, cube_bound: usize) -> Result<(), Refusal> {
    for (ci, c) in claims.iter().enumerate() {
        let ClaimPoint::Weights(w) = &c.point else { continue };
        for (root, vi, _) in &c.terms {
            let bound = if *root == 2 && *vi == 1 { mask_bound } else { cube_bound };
            if let Some(at) = (bound..w.len()).find(|&i| !w[i].is_zero()) {
                return Err(Refusal {
                    name: super::v6zk::NAME_REG_PAD_SLOT,
                    site: "R-WRANGE",
                    detail: format!("claim {ci}: a nonzero weight at cell {at}, the pad slot starts at {bound}"),
                });
            }
        }
    }
    Ok(())
}

pub fn pad_points<C: FieldCfg>(range: &[OpenClaim<C>], norm: Option<&[OpenClaim<C>]>) -> [u64; 4] {
    let has = |cs: &[OpenClaim<C>], root: usize| cs.iter().any(|c| c.terms.iter().any(|t| t.0 == root));
    // Range: roots 0, 1, 2 are R_R, R_A, R_H. Norm: roots 0 (unread), 1, 2 are R_R, R_A, R_Z.
    let n = |root: usize| norm.is_some_and(|n| has(n, root));
    [
        u64::from(has(range, 0) || n(0)),
        u64::from(has(range, 1) || n(1)),
        u64::from(has(range, 2)),
        u64::from(n(2)),
    ]
}

/// **P5_Y (CC-29).** The pad budget of the composed registration, from [`pad_points`] and the
/// registered `n_max` (never from a field of the proof): `R_R` spends `n_max` ledger units + its
/// own points, every other root only its points, and each total must fit the Z-L0 (d') inequality
/// **at that root's own `lp`** ([`LP_REG_ROOTS`]: 19 for `R_R`, 11 for `R_A`, `R_H`, `R_Z`).
pub fn p5_y_check(points: [u64; 4], n_max: u32) -> Result<(), Refusal> {
    p5_y_check_at(points, n_max, super::v6zk::LP_REG_ROOTS)
}

/// [`p5_y_check`] with the 4 `lp` given. It is the seam of the control that shows the per-root `lp`
/// is the check that refuses `R_A` at `Q = 2`: the old uniform `lp = 19` accepts it.
#[doc(hidden)]
pub fn p5_y_check_at(points: [u64; 4], n_max: u32, lp: [u32; 4]) -> Result<(), Refusal> {
    use super::v6zk::{q_tot_fits, NAME_PAD_BUDGET};
    for (i, name) in ["R_R", "R_A", "R_H", "R_Z"].into_iter().enumerate() {
        let total = points[i] + if i == 0 { u64::from(n_max) } else { 0 };
        if points[i] > 0 && !q_tot_fits(total, lp[i]) {
            return Err(Refusal {
                name: NAME_PAD_BUDGET,
                site: "R-WRANGE",
                detail: format!("{name}: {total} units do not fit the pad block at lp {} (P5_Y)", lp[i]),
            });
        }
    }
    Ok(())
}

/// The multi-root, multi-claim, single-point opening that Phase 2 wires to C2'.
pub trait JointOpening<C: FieldCfg> {
    /// The header kind this opening accepts, `None` for none (fail closed).
    fn expects_kind(&self) -> Option<u8>;
    fn verify(&self, roots: &[Root; 3], claims: &[OpenClaim<C>], layout: &Layout, bytes: &[u8]) -> Result<(), Refusal>;
    /// [`Self::verify`] with the context of the opening: which argument, the transcript state at the
    /// `JointOpen` event, and the registered `rv` and `N_max`. The default drops the context (the
    /// reference and trusting openings read none); the real C2' opening reads all of it.
    fn verify_ctx(
        &self,
        _ctx: &OpenCtx,
        roots: &[Root; 3],
        claims: &[OpenClaim<C>],
        layout: &Layout,
        bytes: &[u8],
    ) -> Result<(), Refusal> {
        self.verify(roots, claims, layout, bytes)
    }
    /// True when this opening is **1 joint opening of both arguments** over `[R_R, R_A, R_H, R_Z]`
    /// (the real C2' opening). It then runs ONCE, after both arguments, through
    /// [`Self::verify_joint`]; `verify` and `verify_ctx` are never called for it.
    fn is_joint(&self) -> bool {
        false
    }
    /// The single joint opening: both claim lists, both transcript states, `rv` and `N_max`.
    fn verify_joint(
        &self,
        _ctx: &JointCtx,
        _roots: &[Root; 4],
        _range: &[OpenClaim<C>],
        _norm: &[OpenClaim<C>],
        _layout: &Layout,
        _bytes: &[u8],
    ) -> Result<(), Refusal> {
        Err(refusal(NAME_JOINT_OPENING_NOT_BUILT, "this opening is not a joint opening of both arguments"))
    }
}

/// What the single joint opening binds beyond the roots and the claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JointCtx {
    /// [`Transcript::digest`] at the `JointOpen` event of the range argument.
    pub bind_range: [u8; 32],
    /// [`Transcript::digest`] at the `JointOpen` event of the norm argument.
    pub bind_norm: [u8; 32],
    pub rv: u8,
    pub n_max: u32,
}

/// Which argument a joint opening belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenWhich {
    /// The R-WRANGE range argument: roots `[R_R, R_A, R_H]`.
    Range,
    /// The EW-N norm argument: roots `[R_R (unread), R_A, R_Z]`.
    Norm,
}

/// What a joint opening binds beyond the roots and the claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenCtx {
    pub which: OpenWhich,
    /// [`Transcript::digest`] at the `JointOpen` event of the argument.
    pub bind: [u8; 32],
    /// The `rv` of the registration (the leaf domain of `R_R` is `0xC2000005 | rv << 8`); 0 when unknown.
    pub rv: u8,
    /// The registered `N_max`; 0 when unknown.
    pub n_max: u32,
}

fn refusal(name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site: "R-WRANGE", detail: detail.into() }
}

/// Production default: no opening is built (C2' wiring is Phase 2).
#[derive(Clone, Copy, Debug, Default)]
pub struct FailClosedOpening;

impl<C: FieldCfg> JointOpening<C> for FailClosedOpening {
    fn expects_kind(&self) -> Option<u8> {
        None
    }
    fn verify(&self, _: &[Root; 3], _: &[OpenClaim<C>], _: &Layout, _: &[u8]) -> Result<(), Refusal> {
        Err(refusal(NAME_JOINT_OPENING_NOT_BUILT, "the C2' joint opening is Phase 2; nothing is admitted before it"))
    }
}

/// DEV only: accepts any claim, bytes must be empty. Used by the DEV tool and by
/// the simulator test; an acceptance under it says NOTHING about the committed
/// vectors. Build it with [`WrangeVerifier::dev_trusting`], which refuses a record build.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrustingDevOpening;

impl<C: FieldCfg> JointOpening<C> for TrustingDevOpening {
    fn expects_kind(&self) -> Option<u8> {
        Some(PCS_TRUSTING_DEV)
    }
    fn verify(&self, _: &[Root; 3], _: &[OpenClaim<C>], _: &Layout, bytes: &[u8]) -> Result<(), Refusal> {
        if !bytes.is_empty() {
            return Err(refusal(NAME_REG_MALFORMED, "a trusting-dev opening carries 0 bytes"));
        }
        Ok(())
    }
}

pub fn ref_root<C: FieldCfg>(vecs: &[Vec<E3<C>>]) -> Root {
    let mut h = Sha256::new();
    h.update(b"FASR-REF-IDEAL-ROOT-v1");
    h.update(&(vecs.len() as u64).to_le_bytes());
    for v in vecs {
        h.update(&(v.len() as u64).to_le_bytes());
        for e in v {
            h.update(&e.to_bytes());
        }
    }
    h.finalize()
}

/// The payload of a reference opening: for each root, its vectors in the clear.
pub fn ref_payload_encode<C: FieldCfg>(roots: &[Vec<Vec<E3<C>>>; 3]) -> Vec<u8> {
    let mut w = Vec::new();
    for root in roots {
        w.push(root.len() as u8);
        for v in root {
            wire::put_u32(&mut w, v.len() as u32);
            for e in v {
                w.extend_from_slice(&e.to_bytes());
            }
        }
    }
    w
}

fn ref_payload_decode<C: FieldCfg>(bytes: &[u8]) -> Result<[Vec<Vec<E3<C>>>; 3], String> {
    let bad = |e: wire::WireError| format!("{e:?}");
    let mut r = wire::Reader::new(bytes);
    let mut out: [Vec<Vec<E3<C>>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for root in &mut out {
        let nv = r.u8().map_err(bad)? as usize;
        if nv > 4 {
            return Err("too many vectors".into());
        }
        for _ in 0..nv {
            let len = r.u32().map_err(bad)? as usize;
            if len > r.remaining() / 24 {
                return Err("vector longer than the payload".into());
            }
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                let b = r.take(24).map_err(bad)?;
                v.push(E3::<C>::from_bytes(b).ok_or("non-canonical limb")?);
            }
            root.push(v);
        }
    }
    r.finish().map_err(bad)?;
    Ok(out)
}

/// SOUNDNESS TESTS ONLY: the opening reads the committed vectors in the clear, so
/// it leaks every weight. It recomputes the 3 roots and every claim. The DEV tool
/// never emits it and the verifier refuses it unless built by [`WrangeVerifier::test_ref_ideal`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RefIdealOpening;

impl<C: FieldCfg> JointOpening<C> for RefIdealOpening {
    fn expects_kind(&self) -> Option<u8> {
        Some(PCS_REF_IDEAL)
    }
    fn verify(&self, roots: &[Root; 3], claims: &[OpenClaim<C>], layout: &Layout, bytes: &[u8]) -> Result<(), Refusal> {
        let bad = |why: String| refusal(NAME_WEIGHT_RANGE, why);
        let vecs = ref_payload_decode::<C>(bytes).map_err(|e| refusal(NAME_REG_MALFORMED, e))?;
        let n_cells = layout.n_cells();
        for (i, want) in ROOT_VECS.iter().enumerate() {
            if vecs[i].len() != *want {
                return Err(refusal(NAME_REG_MALFORMED, format!("root {i}: {} vectors, want {want}", vecs[i].len())));
            }
            if ref_root(&vecs[i]) != roots[i] {
                return Err(bad(format!("root {i} does not open to its vectors")));
            }
        }
        for (i, v) in [&vecs[0][0], &vecs[1][0], &vecs[1][1], &vecs[2][0]].into_iter().enumerate() {
            if v.len() != n_cells {
                return Err(refusal(NAME_REG_MALFORMED, format!("oracle {i} has {} cells, want {n_cells}", v.len())));
            }
        }
        if vecs[2][1].len() != layout.mask_len() {
            return Err(refusal(NAME_REG_MALFORMED, "mask block length"));
        }
        for (ci, c) in claims.iter().enumerate() {
            let w: Vec<E3<C>> = match &c.point {
                ClaimPoint::Mle(r) => eq_table(r),
                ClaimPoint::Weights(w) => w.clone(),
            };
            let mut acc = E3::<C>::ZERO;
            for (root, vi, coef) in &c.terms {
                let v = vecs.get(*root).and_then(|r| r.get(*vi)).ok_or_else(|| bad(format!("claim {ci}: no such vector")))?;
                if w.len() > v.len() {
                    return Err(bad(format!("claim {ci}: weights longer than the vector")));
                }
                let ip = v.iter().zip(&w).fold(E3::<C>::ZERO, |a, (x, y)| a + *x * *y);
                acc = acc + *coef * ip;
            }
            if acc != c.value {
                return Err(bad(format!("claim {ci}: the vectors do not give the revealed value")));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// the verifier
// ---------------------------------------------------------------------------

/// The mutation seam of the removal controls: each variant removes 1 check. A
/// planted out-of-range witness that a mutant accepts shows that check is the
/// one that refuses it. Production code passes [`Mutation::None`] only.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutation {
    None,
    /// Skip `g_i(0) + g_i(1) = claim` (the check that holds the balance).
    SkipRoundSum,
    /// Skip the final identity at `r`.
    SkipFinal,
    /// Skip the R-W3 event rule.
    SkipRw3,
    /// Draw `alpha` before `R_R` is absorbed (an order violation).
    ChallengeBeforeRoot,
    /// Split the joint opening into 2 events.
    SplitOpening,
    /// Absorb the mask-bearing root `R_H` after the `tau` challenges (CC-28: a late mask root).
    LateMaskRoot,
    /// The same late replay with the R-W3 rule removed (the removal control of CC-28).
    LateMaskRootNoRule,
    /// A buggy claim builder: the mask claim gets a nonzero weight on the pad slot (CC-29).
    PadSlotClaim,
    /// The same plant with the pad-slot guard removed (the removal control of CC-29).
    PadSlotClaimNoGuard,
    /// Leave the `REG14` header out of the transcript (the removal control of P2-6: `rv` and
    /// `N_max` are then malleable).
    NoHeader,
}

/// One verification of the argument. Everything except the opening is checked
/// here; the opening goes to `opener`.
#[doc(hidden)]
pub fn verify_proof_with_mutation<C: FieldCfg>(
    layout: &Layout,
    r_r: &Root,
    proof: &Proof<C>,
    opener: &dyn JointOpening<C>,
    mutation: Mutation,
) -> Result<(), Refusal> {
    verify_proof_ctx(layout, r_r, proof, opener, mutation, 0, 0)
}

/// [`verify_proof_with_mutation`] with the registered `rv` and `N_max` of the opening context.
#[doc(hidden)]
pub fn verify_proof_ctx<C: FieldCfg>(
    layout: &Layout,
    r_r: &Root,
    proof: &Proof<C>,
    opener: &dyn JointOpening<C>,
    mutation: Mutation,
    rv: u8,
    n_max: u32,
) -> Result<(), Refusal> {
    let n = layout.n_vars as usize;
    let fail = |why: String| refusal(NAME_WEIGHT_RANGE, why);
    if proof.layout_digest != layout.digest() || proof.layout_id != layout.id {
        return Err(refusal(NAME_REG_MALFORMED, "layout digest differs from the layout of the verifier"));
    }
    if proof.msgs.len() != n {
        return Err(refusal(NAME_REG_MALFORMED, "round count differs from the layout"));
    }
    if proof.r_r != *r_r {
        return Err(refusal(NAME_R_W3, "the proof absorbed another root than R_R"));
    }
    if let Some(k) = opener.expects_kind() {
        if proof.pcs_kind != k {
            return Err(refusal(NAME_PCS_KIND, format!("commitment kind {} where this verifier reads {k}", proof.pcs_kind)));
        }
    }

    // A. replay the transcript (no check yet), so the R-W3 rule sees all events.
    let hdr = reg14_hdr(rv, n_max).filter(|_| mutation != Mutation::NoHeader);
    let mut ts = Transcript::new_hdr(b"FASR-RWRANGE-v6zk-1", &layout.digest(), hdr.as_ref());
    let early_alpha: Option<E3<C>> = (mutation == Mutation::ChallengeBeforeRoot).then(|| ts.challenge("alpha"));
    ts.absorb("R_R", r_r);
    ts.absorb("R_A", &proof.r_a);
    let alpha = early_alpha.unwrap_or_else(|| ts.challenge("alpha"));
    let beta: E3<C> = ts.challenge("beta");
    if !matches!(mutation, Mutation::LateMaskRoot | Mutation::LateMaskRootNoRule) {
        ts.absorb("R_H", &proof.r_h);
    }
    let tau: Vec<E3<C>> = (0..n).map(|_| ts.challenge("tau")).collect();
    if matches!(mutation, Mutation::LateMaskRoot | Mutation::LateMaskRootNoRule) {
        ts.absorb("R_H", &proof.r_h);
    }
    let lambda: E3<C> = ts.challenge("lambda");
    ts.absorb("S_H", &proof.s_h.to_bytes());
    let eps: E3<C> = ts.challenge("eps");
    let mut r = Vec::with_capacity(n);
    for g in &proof.msgs {
        let mut b = Vec::with_capacity(5 * 24);
        for e in g {
            b.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &b);
        r.push(ts.challenge("r"));
    }
    let mut fb = Vec::with_capacity(4 * 24);
    for e in [proof.h_r, proof.d_r, proof.mu_r, proof.hm_r] {
        fb.extend_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    #[allow(unused_mut)]
    let mut claims = open_claims(n, &r, beta, proof);
    if matches!(mutation, Mutation::PadSlotClaim | Mutation::PadSlotClaimNoGuard) {
        for c in claims.iter_mut() {
            if c.terms.iter().any(|t| t.0 == 2 && t.1 == 1) {
                if let ClaimPoint::Weights(w) = &mut c.point {
                    w.push(E3::<C>::ONE);
                }
            }
        }
    }
    if mutation == Mutation::SplitOpening {
        ts.mark(Event::SplitOpen("X_R apart from Y"));
    }
    ts.mark(Event::JointOpen { roots: 3, claims: claims.len() });
    if mutation != Mutation::PadSlotClaimNoGuard {
        pad_slot_guard(&claims, layout)?;
    }

    // B. the R-W3 rule.
    if !matches!(mutation, Mutation::SkipRw3 | Mutation::LateMaskRootNoRule) {
        rw3_check(&ts.events, n).map_err(|e| refusal(NAME_R_W3, e))?;
    }

    // C. the sum-check.
    if eps.is_zero() {
        return Err(fail("eps is zero".into()));
    }
    let mut claim = eps * proof.s_h;
    for (i, g) in proof.msgs.iter().enumerate() {
        if mutation != Mutation::SkipRoundSum && g[0] + g[1] != claim {
            return Err(fail(format!("round {i}: g(0) + g(1) is not the claim")));
        }
        claim = interp5(g, r[i]);
    }
    let Some(gt) = layout.table_g(alpha, beta) else {
        return Err(fail("a table tuple folds to alpha".into()));
    };
    let eq_tau_r = tau.iter().zip(&r).fold(E3::<C>::ONE, |a, (t, ri)| {
        a * (*t * *ri + (E3::<C>::ONE - *t) * (E3::<C>::ONE - *ri))
    });
    let (l_c, kappa) = layout.selectors(&r);
    let p_r = layout.public_p(&r, &gt);
    let d_tilde = alpha - kappa - proof.d_r;
    let g0 = eq_tau_r * l_c * (proof.h_r * d_tilde - E3::ONE) + lambda * (l_c * proof.h_r - p_r * proof.mu_r);
    if mutation != Mutation::SkipFinal && claim != g0 + eps * proof.hm_r {
        return Err(fail("the final identity at r fails".into()));
    }

    // D. the joint opening, last. A joint opener (the real C2' opening) opens both arguments at once
    // in `verify_body_with`, after the norm argument: there is no per-argument opening to run here.
    if opener.is_joint() {
        return Ok(());
    }
    let ctx = OpenCtx { which: OpenWhich::Range, bind: ts.digest(), rv, n_max };
    opener.verify_ctx(&ctx, &[proof.r_r, proof.r_a, proof.r_h], &claims, layout, &proof.opening)
}

/// The `REG14` header of the transcripts when `rv` is known (`rv == 0` is "unknown": standalone
/// argument checks of the unit tests; the door refuses `rv < 2` before any argument runs).
pub fn reg14_hdr(rv: u8, n_max: u32) -> Option<[u8; 14]> {
    (rv != 0).then(|| super::v6zk::reg14_header(rv, super::v6zk::LP_V6, n_max))
}

/// TEST ONLY: the range claims and the transcript state at the `JointOpen` event, replayed from a
/// proof (the inputs of an opener-level test of the joint opening).
#[doc(hidden)]
pub fn replay_claims<C: FieldCfg>(layout: &Layout, proof: &Proof<C>, rv: u8, n_max: u32) -> (Vec<OpenClaim<C>>, [u8; 32]) {
    let hdr = reg14_hdr(rv, n_max);
    let (beta, _, r, bind) = replay::<C>(layout, proof, hdr.as_ref());
    (open_claims(layout.n_vars as usize, &r, beta, proof), bind)
}

/// Verify the argument (no mutation).
pub fn verify_proof<C: FieldCfg>(
    layout: &Layout,
    r_r: &Root,
    proof: &Proof<C>,
    opener: &dyn JointOpening<C>,
) -> Result<(), Refusal> {
    verify_proof_with_mutation(layout, r_r, proof, opener, Mutation::None)
}

/// Which opening a [`WrangeVerifier`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpeningMode {
    FailClosed,
    TrustingDev,
    RefIdeal,
    /// The real C2' joint opening, injected by a crate that holds the engine (the verifier
    /// crate has no dependency, so it cannot name it).
    C2p,
}

/// A joint opening over Goldilocks that a verifier can hold in a `static`.
pub type GlOpener = &'static (dyn JointOpening<Gl> + Sync);

#[derive(Clone, Copy)]
pub struct WrangeVerifier {
    opening: OpeningMode,
    ew: EwPolicy,
    stmt: u8,
    allow_toy_layouts: bool,
    /// Test seam: the statement constants of E(W) (small caps make forged-norm vectors small).
    ew_caps: Option<EwCaps>,
    /// The C2' opening of [`OpeningMode::C2p`].
    c2p: Option<GlOpener>,
}

impl fmt::Debug for WrangeVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WrangeVerifier")
            .field("opening", &self.opening)
            .field("ew", &self.ew)
            .field("stmt", &self.stmt)
            .field("allow_toy_layouts", &self.allow_toy_layouts)
            .field("ew_caps", &self.ew_caps)
            .field("c2p", &self.c2p.is_some())
            .finish()
    }
}

impl WrangeVerifier {
    /// Production: the real layout only, the norm argument required, the opening
    /// fails closed. Every file is refused until Phase 2 wires C2'.
    pub const fn production() -> Self {
        WrangeVerifier {
            opening: OpeningMode::FailClosed,
            ew: EwPolicy::Required,
            stmt: crate::fasr_next::STMT_DEV_V6ZK,
            allow_toy_layouts: false,
            ew_caps: None,
            c2p: None,
        }
    }

    /// DEV tool and simulator test: the opening trusts the claims (nothing of the
    /// committed vectors is checked), the norm argument is owed, toy layouts are
    /// allowed. Refuses to be built outside a DEV build (`dev_build` false).
    pub fn dev_trusting(dev_build: bool) -> Result<Self, Refusal> {
        if !dev_build {
            return Err(refusal(NAME_PCS_KIND, "the trusting commitment kind exists in a DEV build only"));
        }
        Ok(WrangeVerifier {
            opening: OpeningMode::TrustingDev,
            ew: EwPolicy::Phase1Owed,
            stmt: crate::fasr_next::STMT_DEV_V6ZK,
            allow_toy_layouts: true,
            ew_caps: None,
            c2p: None,
        })
    }

    /// Soundness tests: the reference opening (leaks every weight).
    #[doc(hidden)]
    pub fn test_ref_ideal() -> Self {
        WrangeVerifier {
            opening: OpeningMode::RefIdeal,
            ew: EwPolicy::Phase1Owed,
            stmt: crate::fasr_next::STMT_DEV_V6ZK,
            allow_toy_layouts: true,
            ew_caps: None,
            c2p: None,
        }
    }

    /// [`Self::test_ref_ideal`] with the E(W) statement constants replaced by `caps`
    /// (forged-norm vectors over small caps).
    #[doc(hidden)]
    pub fn test_ref_ideal_caps(caps: EwCaps) -> Self {
        WrangeVerifier { ew_caps: Some(caps), ..Self::test_ref_ideal() }
    }

    /// The production opening (fails closed) over the toy layouts, with the norm
    /// argument owed: it lets a test reach the opening step that production runs last.
    #[doc(hidden)]
    pub fn production_opening_over_toy() -> Self {
        WrangeVerifier {
            opening: OpeningMode::FailClosed,
            ew: EwPolicy::Phase1Owed,
            stmt: crate::fasr_next::STMT_DEV_V6ZK,
            allow_toy_layouts: true,
            ew_caps: None,
            c2p: None,
        }
    }

    /// **Production at `0xF6`:** the real layout only, the norm argument required, the opening is
    /// the real C2' joint opening held by the caller (`zkml_reduction::...::C2P_OPENER`). A file
    /// of kind trusting or reference is refused by [`NAME_PCS_KIND`]; the toy layouts are refused.
    pub const fn production_with_opening(opener: GlOpener) -> Self {
        WrangeVerifier {
            opening: OpeningMode::C2p,
            ew: EwPolicy::Required,
            stmt: crate::fasr_next::STMT_DEV_V6ZK,
            allow_toy_layouts: false,
            ew_caps: None,
            c2p: Some(opener),
        }
    }

    /// The same opening over the toy layouts, with the E(W) statement constants replaced by
    /// `caps` when given. The checks, the order and the opening are the production ones; only
    /// the layout set differs (a toy file runs at the settled `Params` and 809 queries).
    #[doc(hidden)]
    pub fn test_c2p_over_toy(opener: GlOpener, caps: Option<EwCaps>) -> Self {
        WrangeVerifier { allow_toy_layouts: true, ew_caps: caps, ..Self::production_with_opening(opener) }
    }

    fn layout_for(&self, id: u8) -> Result<Layout, Refusal> {
        let ok = id == LAYOUT_LLAMA32_1B || self.allow_toy_layouts;
        match (ok, Layout::by_id(id)) {
            (true, Some(l)) => Ok(l),
            _ => Err(refusal(NAME_REG_MALFORMED, format!("layout id {id} is not allowed by this verifier"))),
        }
    }

    /// Verify a body `proof ++ E(W) section` over `r_r` in field `C`.
    fn verify_body<C: FieldCfg>(&self, r_r: &Root, body: &[u8], rv: u8, n_max: u32) -> Result<(), Refusal> {
        let opener: &dyn JointOpening<C> = match self.opening {
            OpeningMode::FailClosed => &FailClosedOpening,
            OpeningMode::TrustingDev => &TrustingDevOpening,
            OpeningMode::RefIdeal => &RefIdealOpening,
            OpeningMode::C2p => {
                return Err(refusal(NAME_PCS_KIND, "the C2' joint opening runs over Goldilocks only"));
            }
        };
        self.verify_body_with::<C>(r_r, body, opener, rv, n_max).map(|_| ())
    }

    /// The body under `opener`. `n_max > 0` runs the pad-budget check P5_Y (CC-29) from the claim
    /// lists the verifier builds itself. Returns the roots `[R_A, R_H, R_Z]` the argument read
    /// (`R_Z` is `None` when the file holds no norm argument, a DEV phase-1 file only).
    fn verify_body_with<C: FieldCfg>(
        &self,
        r_r: &Root,
        body: &[u8],
        opener: &dyn JointOpening<C>,
        rv: u8,
        n_max: u32,
    ) -> Result<RegRoots, Refusal> {
        let (proof, used) = Proof::<C>::from_bytes_prefix(body).map_err(|e| refusal(NAME_REG_MALFORMED, e))?;
        let layout = self.layout_for(proof.layout_id)?;
        let sec = EwSection::from_bytes(&body[used..]).map_err(|e| refusal(NAME_REG_MALFORMED, e))?;
        // The argument and the section first; the opening is the last step.
        struct NoOpen;
        impl<C: FieldCfg> JointOpening<C> for NoOpen {
            fn expects_kind(&self) -> Option<u8> {
                None
            }
            fn verify(&self, _: &[Root; 3], _: &[OpenClaim<C>], _: &Layout, _: &[u8]) -> Result<(), Refusal> {
                Ok(())
            }
        }
        let hdr = reg14_hdr(rv, n_max);
        verify_proof_ctx(&layout, r_r, &proof, &NoOpen, Mutation::None, rv, n_max)?;
        let outcome = ew::verify_section_hdr::<C>(
            &sec,
            self.stmt,
            self.ew_caps.or_else(|| ew::statement_caps(self.stmt)),
            r_r,
            self.ew,
            &layout,
            &proof.r_a,
            opener.expects_kind(),
            ew::EwMutation::None,
            hdr.as_ref(),
        )?;
        if let Some(k) = opener.expects_kind() {
            if proof.pcs_kind != k {
                return Err(refusal(NAME_PCS_KIND, format!("commitment kind {} where this verifier reads {k}", proof.pcs_kind)));
            }
        }
        let n = layout.n_vars as usize;
        let (beta, _, r, bind) = replay::<C>(&layout, &proof, hdr.as_ref());
        let claims = open_claims(n, &r, beta, &proof);
        let roots = RegRoots {
            r_a: proof.r_a,
            r_h: proof.r_h,
            r_z: match &outcome {
                ew::EwOutcome::Checked(c) => Some(c.roots[2]),
                ew::EwOutcome::ArgumentOwed => None,
            },
        };
        if n_max > 0 {
            let norm = match &outcome {
                ew::EwOutcome::Checked(c) => Some(&c.claims[..]),
                ew::EwOutcome::ArgumentOwed => None,
            };
            p5_y_check(pad_points(&claims, norm), n_max)?;
        }

        if opener.is_joint() {
            let ew::EwOutcome::Checked(c) = outcome else {
                return Err(refusal(NAME_C2P_OPENING, "the joint opening needs the norm argument (R_Z)"));
            };
            if !c.opening.is_empty() {
                return Err(refusal(NAME_C2P_OPENING, "the norm argument carries an opening of its own under the joint opening"));
            }
            let ctx = JointCtx { bind_range: bind, bind_norm: c.bind, rv, n_max };
            let jroots = [proof.r_r, proof.r_a, proof.r_h, c.roots[2]];
            opener.verify_joint(&ctx, &jroots, &claims, &c.claims, &layout, &proof.opening)?;
            return Ok(roots);
        }
        let ctx = OpenCtx { which: OpenWhich::Range, bind, rv, n_max };
        opener.verify_ctx(&ctx, &[proof.r_r, proof.r_a, proof.r_h], &claims, &layout, &proof.opening)?;
        // The norm argument opens last: its claims read the same `R_A`.
        match outcome {
            ew::EwOutcome::ArgumentOwed => Ok(roots),
            ew::EwOutcome::Checked(c) => c.open_ctx(opener, &layout, rv, n_max).map(|_| roots),
        }
    }
}

/// `(beta, alpha, r_0..r_{n-1}, state)` of a proof, by replaying the transcript through the
/// finals; `state` is [`Transcript::digest`] at the `JointOpen` event.
fn replay<C: FieldCfg>(layout: &Layout, proof: &Proof<C>, hdr: Option<&[u8; 14]>) -> (E3<C>, E3<C>, Vec<E3<C>>, [u8; 32]) {
    let n = layout.n_vars as usize;
    let mut ts = Transcript::new_hdr(b"FASR-RWRANGE-v6zk-1", &layout.digest(), hdr);
    ts.absorb("R_R", &proof.r_r);
    ts.absorb("R_A", &proof.r_a);
    let alpha: E3<C> = ts.challenge("alpha");
    let beta: E3<C> = ts.challenge("beta");
    ts.absorb("R_H", &proof.r_h);
    for _ in 0..n {
        let _: E3<C> = ts.challenge("tau");
    }
    let _: E3<C> = ts.challenge("lambda");
    ts.absorb("S_H", &proof.s_h.to_bytes());
    let _: E3<C> = ts.challenge("eps");
    let mut r = Vec::with_capacity(n);
    for g in &proof.msgs {
        let mut b = Vec::new();
        for e in g {
            b.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &b);
        r.push(ts.challenge("r"));
    }
    let mut fb = Vec::with_capacity(4 * 24);
    for e in [proof.h_r, proof.d_r, proof.mu_r, proof.hm_r] {
        fb.extend_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    (beta, alpha, r, ts.digest())
}

impl RangeVerifier for WrangeVerifier {
    fn check_shape(&self, reg: &RegistrationV6) -> Result<(), Refusal> {
        // The oracle of the real layout is the one of a 16-layer Llama 3.2 1B shape (head dim 64).
        let s = &reg.shape;
        let real = (s.n_model_vars, s.n_ff_vars, s.n_dim_vars, s.n_q_heads, s.n_kv_heads, s.n_vocab_vars) == (11, 13, 6, 32, 8, 17)
            && reg.n_layers == 16;
        if real || self.allow_toy_layouts {
            return Ok(());
        }
        Err(refusal(NAME_REG_MALFORMED, "the registered shape is not the shape of the real layout (Llama 3.2 1B, L = 16)"))
    }

    fn verify(&self, r_r: &Root, p: &RangeProofV6) -> Result<(), Refusal> {
        self.verify_with_ctx(r_r, p, 0, 0).map(|_| ())
    }

    /// The door of the registration: the registered `rv` and `N_max` reach the opening and the
    /// pad budget P5_Y runs (a file that spends more points than `N_max` allows is refused by
    /// [`NAME_PAD_BUDGET`]); the roots the body read come back for the expectation record.
    fn verify_reg(&self, reg: &RegistrationV6, p: &RangeProofV6) -> Result<Option<RegRoots>, Refusal> {
        self.verify_with_ctx(&reg.r_r, p, reg.rv, reg.n_max)
    }
}

impl WrangeVerifier {
    fn verify_with_ctx(&self, r_r: &Root, p: &RangeProofV6, rv: u8, n_max: u32) -> Result<Option<RegRoots>, Refusal> {
        if self.opening == OpeningMode::C2p {
            // The C2' opening runs over Goldilocks only; no toy-field fallback.
            let Some(opener) = self.c2p else {
                return Err(refusal(NAME_JOINT_OPENING_NOT_BUILT, "no C2' opening is held by this verifier"));
            };
            return self.verify_body_with::<Gl>(r_r, &p.body, opener, rv, n_max).map(Some);
        }
        self.verify_body::<Gl>(r_r, &p.body, rv, n_max).or_else(|e| {
            // A toy-field proof is read by the toy verifier only (DEV tests).
            if self.allow_toy_layouts && e.detail.starts_with("field id 2") {
                self.verify_body::<Toy>(r_r, &p.body, rv, n_max)
            } else {
                Err(e)
            }
        })?;
        Ok(None)
    }
}
