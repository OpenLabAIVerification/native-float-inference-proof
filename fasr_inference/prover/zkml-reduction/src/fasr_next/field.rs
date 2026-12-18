//! Challenge-field abstraction and the small MLE helpers the verifier needs.
//!
//! The witness is base Goldilocks; challenges live in an extension `C` (spec
//! v1.2.1 section 3.1). Every helper that takes two slices checks their
//! lengths and returns `None` on a mismatch (no truncating `zip`).

use super::fs::FsChain;
use super::fs::Tag;
use crate::goldilocks::{Goldilocks, Goldilocks2, Goldilocks3};
use ark_ff::{Field, PrimeField};

/// The base field.
pub type B = Goldilocks;

/// Goldilocks modulus.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// Raw Montgomery limbs of a slice of extension elements, one vector per coordinate.
pub struct LoSoa {
    pub l: [Vec<u64>; 3],
}

/// An extension of Goldilocks used for Fiat-Shamir challenges.
pub trait ChallengeField: Field + Copy + Send + Sync + core::fmt::Debug + 'static {
    /// Extension degree over Goldilocks (2 or 3).
    const DEGREE: usize;
    /// `0x474C_0000 | (k << 8) | 7`.
    const FIELD_ID: u32;
    fn from_base(b: B) -> Self;
    /// Build from exactly `DEGREE` base coordinates.
    fn from_coords(c: &[B]) -> Option<Self>;
    /// The `DEGREE` base coordinates, coordinate 0 first.
    fn coords(&self) -> Vec<B>;
    fn mul_base(self, b: B) -> Self {
        self * Self::from_base(b)
    }

    #[inline(always)]
    fn mul_fast(self, o: Self) -> Self {
        self * o
    }
    /// The raw limbs of `lo` by coordinate, for [`Self::dot_soa`]; `None`: no fast path.
    fn soa(_lo: &[Self]) -> Option<LoSoa> {
        None
    }

    fn dot_soa(_s: &LoSoa, _y: crate::simd_dot::Checked<'_>) -> Option<Self> {
        None
    }

    fn dot_base(lo: &[Self], row: &[B]) -> Self {
        lo.iter().zip(row).fold(Self::zero(), |a, (&e, &t)| a + e.mul_base(t))
    }
    /// `DEGREE * 8` canonical LE bytes.
    fn write_le(&self, out: &mut [u8]) {
        for (i, c) in self.coords().into_iter().enumerate() {
            out[8 * i..8 * i + 8].copy_from_slice(&canon(c).to_le_bytes());
        }
    }
    /// `None` on a limb `>= p` or a bad length.
    fn read_le(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 8 * Self::DEGREE {
            return None;
        }
        let mut c = Vec::with_capacity(Self::DEGREE);
        for ch in bytes.chunks_exact(8) {
            let v = u64::from_le_bytes(ch.try_into().ok()?);
            if v >= P {
                return None;
            }
            c.push(B::from(v));
        }
        Self::from_coords(&c)
    }
    /// One squeeze with `DEGREE` coordinates (spec 2.2).
    fn challenge<F: FsChain>(ch: &mut F, tag: Tag) -> Self {
        Self::from_coords(&ch.squeeze_coords(tag, Self::DEGREE as u32)).expect("DEGREE coordinates")
    }
    /// `X^i`, the basis element of coordinate `i`.
    fn basis(i: usize) -> Self {
        let mut c = vec![B::from(0u64); Self::DEGREE];
        c[i] = B::from(1u64);
        Self::from_coords(&c).expect("DEGREE coordinates")
    }
}

impl ChallengeField for Goldilocks2 {
    const DEGREE: usize = 2;
    const FIELD_ID: u32 = 0x474C_0207;
    fn from_base(b: B) -> Self {
        Goldilocks2::new(b, B::from(0u64))
    }
    fn from_coords(c: &[B]) -> Option<Self> {
        match c {
            [c0, c1] => Some(Goldilocks2::new(*c0, *c1)),
            _ => None,
        }
    }
    fn coords(&self) -> Vec<B> {
        vec![self.c0, self.c1]
    }
    fn mul_base(self, b: B) -> Self {
        self.mul_by_base_prime_field(&b)
    }
    fn dot_base(lo: &[Self], row: &[B]) -> Self {
        crate::goldilocks::dot2_base(lo, row)
    }
    fn soa(lo: &[Self]) -> Option<LoSoa> {
        let col = |f: fn(&Self) -> u64| lo.iter().map(f).collect::<Vec<u64>>();
        Some(LoSoa { l: [col(|x| x.c0.0 .0[0]), col(|x| x.c1.0 .0[0]), Vec::new()] })
    }
    fn dot_soa(s: &LoSoa, y: crate::simd_dot::Checked<'_>) -> Option<Self> {
        Some(crate::goldilocks::dot2_soa(&s.l[0], &s.l[1], y))
    }
}

impl ChallengeField for Goldilocks3 {
    const DEGREE: usize = 3;
    const FIELD_ID: u32 = 0x474C_0307;
    fn from_base(b: B) -> Self {
        Goldilocks3::new(b, B::from(0u64), B::from(0u64))
    }
    fn from_coords(c: &[B]) -> Option<Self> {
        match c {
            [c0, c1, c2] => Some(Goldilocks3::new(*c0, *c1, *c2)),
            _ => None,
        }
    }
    fn coords(&self) -> Vec<B> {
        vec![self.c0, self.c1, self.c2]
    }
    fn mul_base(self, b: B) -> Self {
        self.mul_by_base_prime_field(&b)
    }
    #[inline(always)]
    fn mul_fast(self, o: Self) -> Self {
        crate::goldilocks::mul3_lazy(&self, &o)
    }
    fn dot_base(lo: &[Self], row: &[B]) -> Self {
        crate::goldilocks::dot3_base(lo, row)
    }
    fn soa(lo: &[Self]) -> Option<LoSoa> {
        let col = |f: fn(&Self) -> u64| lo.iter().map(f).collect::<Vec<u64>>();
        Some(LoSoa { l: [col(|x| x.c0.0 .0[0]), col(|x| x.c1.0 .0[0]), col(|x| x.c2.0 .0[0])] })
    }
    fn dot_soa(s: &LoSoa, y: crate::simd_dot::Checked<'_>) -> Option<Self> {
        Some(crate::goldilocks::dot3_soa(&s.l[0], &s.l[1], &s.l[2], y))
    }
}

/// GF(p^3) = Goldilocks[X]/(X^3 - 7) for the generic tests (spec 3.1): the
/// production type `goldilocks::Goldilocks3` under its test-side names.
#[cfg(any(test, feature = "test-support"))]
pub mod gl3 {
    pub use crate::goldilocks::{Goldilocks3 as Gl3, Goldilocks3Config as Gl3Config};
}

/// Canonical `u64` of a base element.
pub fn canon(b: B) -> u64 {
    b.into_bigint().as_ref()[0]
}

/// A signed integer as a base element (the centred map). Callers bound
/// `|v| < 2^63`.
pub fn embed_i128(v: i128) -> B {
    if v >= 0 {
        B::from(v as u128)
    } else {
        -B::from(v.unsigned_abs())
    }
}

/// A signed integer as a challenge-field element.
pub fn embed<C: ChallengeField>(v: i128) -> C {
    C::from_base(embed_i128(v))
}

/// The centred lift of a base element: the `v` with `|v| < p/2` and
/// `v = b mod p`.
pub fn lift_centred(b: B) -> i128 {
    let u = canon(b) as i128;
    if u > (P as i128) / 2 {
        u - P as i128
    } else {
        u
    }
}

/// `eq(a, b)`; `None` if the lengths differ.
pub fn eq_eval<C: ChallengeField>(a: &[C], b: &[C]) -> Option<C> {
    if a.len() != b.len() {
        return None;
    }
    let one = C::one();
    Some(
        a.iter()
            .zip(b)
            .fold(one, |acc, (&x, &y)| acc.mul_fast(x.mul_fast(y) + (one - x).mul_fast(one - y))),
    )
}

/// MLE of the identity table `j -> j` over `z.len()` variables (little-endian).
pub fn id_mle<C: ChallengeField>(z: &[C]) -> C {
    let mut acc = C::zero();
    let mut w = C::one();
    let two = C::from_base(B::from(2u64));
    for &zk in z {
        acc += w * zk;
        w *= two;
    }
    acc
}

/// `eq(z, .)` over the cube, `z[0]` the LSB.
fn eq_table<C: ChallengeField>(z: &[C]) -> Vec<C> {
    let mut v = vec![C::one(); 1usize << z.len()];
    let mut len = 1usize;
    for &zi in z {
        let om = C::one() - zi;
        for i in (0..len).rev() {
            let e = v[i];
            v[len + i] = e.mul_fast(zi);
            v[i] = e.mul_fast(om);
        }
        len <<= 1;
    }
    v
}

/// Canonical words of public tables, keyed by the table's `Arc` data pointer.
/// The registry holds the `Arc`, so a registered address is never reused.
static CANON: std::sync::Mutex<Vec<(std::sync::Arc<[B]>, crate::simd_dot::SmallWords)>> =
    std::sync::Mutex::new(Vec::new());

/// Register `table` for the small-word fast path. The canonical words are
/// derived from the table here, so they equal it by construction. Ignored if
/// a word is not below `2^Y_BITS`.
pub fn register_small(table: &std::sync::Arc<[B]>) {
    if CANON.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(t, _)| std::sync::Arc::ptr_eq(t, table)) {
        return;
    }
    let words: std::sync::Arc<[u32]> =
        table.iter().map(|&b| u32::try_from(canon(b)).unwrap_or(u32::MAX)).collect();
    register_small_words(table, words);
}

pub(crate) fn register_small_words(table: &std::sync::Arc<[B]>, words: std::sync::Arc<[u32]>) {
    let mut g = CANON.lock().unwrap_or_else(|e| e.into_inner());
    if g.iter().any(|(t, _)| std::sync::Arc::ptr_eq(t, table)) || words.len() != table.len() {
        return;
    }
    if let Some(w) = crate::simd_dot::SmallWords::new(words) {
        g.push((table.clone(), w));
    }
}

fn canon_of(table: &[B]) -> Option<crate::simd_dot::SmallWords> {
    let g = CANON.lock().unwrap_or_else(|e| e.into_inner());
    g.iter().find(|(t, _)| t.as_ptr() == table.as_ptr() && t.len() == table.len()).map(|(_, c)| c.clone())
}

/// MLE of a public base table at `z` (little-endian: `z[0]` is the LSB).
/// `None` unless `table.len() == 2^z.len()`.
///
/// `sum_t T[t] eq(z, t)` with `eq` split into a low and a high factor: one
/// extension-by-base product per entry, no `2^(n-1)` intermediate vector.
/// A table registered with small canonical words uses exact u128 sums.
pub fn table_mle<C: ChallengeField>(table: &[B], z: &[C]) -> Option<C> {
    if z.len() >= usize::BITS as usize || table.len() != 1usize << z.len() {
        return None;
    }
    use rayon::prelude::*;
    const PAR: usize = 1 << 12;
    if z.is_empty() {
        return table.first().map(|&b| C::from_base(b));
    }
    let m = z.len() / 2;
    let (lo, hi) = (eq_table::<C>(&z[..m]), eq_table::<C>(&z[m..]));
    // registered small canonical words: exact u128 sums (AVX2 when available)
    let fast = canon_of(table).and_then(|c| C::soa(&lo).map(|s| (c, s)));
    let row = |(h, r): (usize, &[B])| -> C {
        if let Some((c, s)) = &fast {
            if let Some(d) = C::dot_soa(s, c.all().slice(h << m..(h + 1) << m)) {
                return hi[h].mul_fast(d);
            }
        }
        hi[h].mul_fast(C::dot_base(&lo, r))
    };
    // The rows add by field addition (exact, commutative): the pooled sum equals the plain one.
    Some(if table.len() >= PAR {
        table.par_chunks_exact(1usize << m).enumerate().map(row).reduce(C::zero, |a, b| a + b)
    } else {
        table.chunks_exact(1usize << m).enumerate().map(row).fold(C::zero(), |a, b| a + b)
    })
}

/// `2^-k` as a base element for `k <= 128` (a table made once: `2^-(k+1) = 2^-k * 2^-1`); `None` above.
pub(crate) fn inv_pow2_base(k: u64) -> Option<B> {
    static T: std::sync::OnceLock<Vec<B>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let half = B::from(2u64).inverse().expect("2 is invertible");
        let mut v = vec![B::from(1u64)];
        for _ in 0..128 {
            let l = *v.last().expect("non-empty");
            v.push(l * half);
        }
        v
    });
    usize::try_from(k).ok().and_then(|k| t.get(k)).copied()
}

/// `1 / prod_{j != i} (i - j)` as base elements, for `d <= 32` points.
pub(crate) fn lagrange_inv(d: usize) -> &'static [B] {
    static T: std::sync::OnceLock<Vec<Vec<B>>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        (0..=32usize)
            .map(|d| {
                (0..d)
                    .map(|i| {
                        let den: i128 = (0..d).filter(|&j| j != i).map(|j| i as i128 - j as i128).product();
                        embed_i128(den).inverse().expect("a Lagrange denominator below 2^113 is nonzero mod p")
                    })
                    .collect()
            })
            .collect()
    });
    &t[d]
}

pub fn interp_at<C: ChallengeField>(evals: &[C], r: C) -> Option<C> {
    let d = evals.len();
    if d == 0 || d > 32 {
        return None;
    }
    let inv = lagrange_inv(d);
    // `r - j` once per node (d <= 32), not once per (i, j).
    let mut rj = [C::zero(); 32];
    for (j, x) in rj.iter_mut().enumerate().take(d) {
        *x = r - embed::<C>(j as i128);
    }
    let mut out = C::zero();
    for (i, &yi) in evals.iter().enumerate() {
        let mut num = C::one();
        for (j, &x) in rj.iter().enumerate().take(d) {
            if j != i {
                num = num.mul_fast(x);
            }
        }
        out += yi.mul_fast(num).mul_base(inv[i]);
    }
    Some(out)
}
