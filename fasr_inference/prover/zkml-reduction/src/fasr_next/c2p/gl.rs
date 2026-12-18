//! Canonical `u64` Goldilocks arithmetic, the domain rule and the NTT of the
//! C2' reference. Every value in and out is canonical (`< P`).
//!
//! **Root rule** (the port's, `goldilocks.rs` generator 7): the primitive
//! `2^d`-th root is `omega_d = 7^((p - 1) / 2^d)`. So `omega_4 = 2^156`, not
//! `2^12` (fasr-cuda `recipes/ntt16_check.py`).
//!
//! **Domain rule** (C2' v0): the size-`2^d` evaluation domain is the coset
//! `D_d = sigma_d * <omega_d>` with `sigma_d = 7^(2^(32 - d))`. Then
//! `D_d^2 = D_(d-1)` for every `d`: all domains are squaring images of
//! `7 * <omega_32>`, which lets commitments of different row lengths share
//! round-0 query indices (`pcs` module doc).
//!
//! **Leaf order**: leaf `q` of a size-`2^d` domain holds the point
//! `sigma_d * omega_d^(bitrev_d(q))`.

/// Goldilocks modulus `2^64 - 2^32 + 1`.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// Multiplicative generator (ark-ff `GENERATOR`).
pub const GENERATOR: u64 = 7;
/// `v2(p - 1)`.
pub const TWO_ADICITY: u32 = 32;

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    ((a as u128 + P as u128 - b as u128) % P as u128) as u64
}

#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

pub fn pow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mul(r, a);
        }
        a = mul(a, a);
        e >>= 1;
    }
    r
}

/// `a^(p-2)`; `inv(0) = 0` by convention only.
pub fn inv(a: u64) -> u64 {
    pow(a, P - 2)
}

/// Reduce any `u64` into `[0, P)`.
#[inline]
pub fn canon(x: u64) -> u64 {
    if x >= P { x - P } else { x }
}

/// Reverse the low `bits` bits of `q`.
#[inline]
pub fn bitrev(q: u64, bits: u32) -> u64 {
    if bits == 0 {
        return 0;
    }
    q.reverse_bits() >> (64 - bits)
}

/// `omega_d = 7^((p - 1) / 2^d)`, `d <= 32`.
pub fn root(d: u32) -> u64 {
    assert!(d <= TWO_ADICITY, "no 2^{d}-th root in GF(p)");
    pow(GENERATOR, (P - 1) >> d)
}

/// `sigma_d = 7^(2^(32 - d))`, the coset shift of `D_d`.
pub fn shift(d: u32) -> u64 {
    assert!(d <= TWO_ADICITY, "domain 2^{d} over the 2-adicity");
    pow(GENERATOR, 1u64 << (TWO_ADICITY - d))
}

/// The point of leaf `q` in `D_d`: `sigma_d * omega_d^(bitrev_d(q))`.
pub fn point(d: u32, q: u64) -> u64 {
    assert!(q < (1u64 << d), "leaf {q} outside 2^{d}");
    mul(shift(d), pow(root(d), bitrev(q, d)))
}

/// In-place NTT, natural order in and out: `y[k] = sum_j a[j] omega^(jk)`.
pub fn ntt(a: &mut [u64]) {
    let n = a.len();
    assert!(n.is_power_of_two(), "NTT size {n} is not a power of 2");
    let d = n.trailing_zeros();
    for i in 0..n as u64 {
        let j = bitrev(i, d);
        if i < j {
            a.swap(i as usize, j as usize);
        }
    }
    let mut len = 2usize;
    let mut lvl = 1u32;
    while len <= n {
        let w = root(lvl);
        let half = len / 2;
        let mut tw = Vec::with_capacity(half);
        let mut t = 1u64;
        for _ in 0..half {
            tw.push(t);
            t = mul(t, w);
        }
        for blk in (0..n).step_by(len) {
            for k in 0..half {
                let u = a[blk + k];
                let v = mul(a[blk + k + half], tw[k]);
                a[blk + k] = add(u, v);
                a[blk + k + half] = sub(u, v);
            }
        }
        len <<= 1;
        lvl += 1;
    }
}

/// Coset NTT, natural order: `out[k] = R(s * omega_d^k)` for the polynomial
/// with coefficients `coeffs` (zero-padded to `2^d`).
pub fn coset_ntt(coeffs: &[u64], d: u32, s: u64) -> Vec<u64> {
    let n = 1usize << d;
    assert!(coeffs.len() <= n, "{} coefficients do not fit 2^{d}", coeffs.len());
    let mut a = vec![0u64; n];
    let mut sp = 1u64;
    for (j, &c) in coeffs.iter().enumerate() {
        a[j] = mul(c, sp);
        sp = mul(sp, s);
    }
    ntt(&mut a);
    a
}

/// RS encode in leaf order: `out[q] = R(point(d, q))`.
pub fn encode_leaf_order(coeffs: &[u64], d: u32) -> Vec<u64> {
    let nat = coset_ntt(coeffs, d, shift(d));
    (0..1u64 << d).map(|q| nat[bitrev(q, d) as usize]).collect()
}

/// Horner evaluation of the polynomial with `coeffs` at `y`.
pub fn horner(coeffs: &[u64], y: u64) -> u64 {
    coeffs.iter().rev().fold(0u64, |acc, &c| add(mul(acc, y), c))
}
