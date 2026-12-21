//! K6: ungated host model. It shares no code with the pin oracle:
//! field ops run on `spec_gl` limbs, integers on plain
//! integer code, never on arkworks `inverse` or `pow`. The laptop test below
//! compares model and oracle; `tests/k6.rs` adds the device.

use crate::spec_gl::{self, S};

pub const P: u64 = spec_gl::P;
/// p - 2, the Fermat exponent of `inv`.
pub const P_MINUS_2: u64 = 0xFFFF_FFFE_FFFF_FFFF;

pub fn neg(a: u64) -> u64 {
    if a == 0 { 0 } else { P - a }
}

/// Square and multiply over `spec_gl::mul`. `pow(a, 0) == 1`, also for a = 0.
pub fn pow(a: u64, e: u64) -> u64 {
    let (mut b, mut e, mut acc) = (a, e, 1u64);
    while e > 0 {
        if e & 1 == 1 {
            acc = spec_gl::mul(acc, b);
        }
        b = spec_gl::mul(b, b);
        e >>= 1;
    }
    acc
}

/// `None` for 0, as arkworks `inverse`.
pub fn inv(a: u64) -> Option<u64> {
    if a == 0 { None } else { Some(pow(a, P_MINUS_2)) }
}

pub fn s_neg(a: S) -> S {
    a.map(neg)
}

pub fn s_pow(a: S, e: u64) -> S {
    let (mut b, mut e, mut acc) = (a, e, spec_gl::ONE);
    while e > 0 {
        if e & 1 == 1 {
            acc = spec_gl::s_mul(acc, b);
        }
        b = spec_gl::s_mul(b, b);
        e >>= 1;
    }
    acc
}

/// `(a0 - a1 X) / (a0^2 - 7 a1^2)`. The norm is 0 only for a = 0 (7 is a
/// non-residue), so `None` exactly for a = 0.
#[cfg(not(feature = "field_k3"))]
pub fn s_inv(a: S) -> Option<S> {
    let n = spec_gl::sub(spec_gl::mul(a[0], a[0]), spec_gl::mul(7, spec_gl::mul(a[1], a[1])));
    let ni = inv(n)?;
    Some([spec_gl::mul(a[0], ni), spec_gl::mul(neg(a[1]), ni)])
}

/// Adjugate inverse over X^3 = 7: `t / N` with N the norm, `None` for a = 0.
#[cfg(feature = "field_k3")]
pub fn s_inv(a: S) -> Option<S> {
    let (m, sb, ad) = (spec_gl::mul, spec_gl::sub, spec_gl::add);
    let t0 = sb(m(a[0], a[0]), m(7, m(a[1], a[2])));
    let t1 = sb(m(7, m(a[2], a[2])), m(a[0], a[1]));
    let t2 = sb(m(a[1], a[1]), m(a[0], a[2]));
    let n = ad(m(a[0], t0), m(7, ad(m(a[2], t1), m(a[1], t2))));
    let ni = inv(n)?;
    Some([m(t0, ni), m(t1, ni), m(t2, ni)])
}

/// Centred encode: x >= 0 -> x, else p - |x|.
pub fn from_i64(x: i64) -> u64 {
    if x >= 0 { x as u64 } else { neg(x.unsigned_abs()) }
}

/// `x mod p` in [0, p), total over i128.
pub fn from_i128(x: i128) -> u64 {
    let m = (x.unsigned_abs() % (P as u128)) as u64;
    if x >= 0 { m } else { neg(m) }
}

/// The centred representative: |x| <= (p-1)/2.
pub fn centred_i128(v: u64) -> i128 {
    if v <= (P - 1) / 2 { v as i128 } else { v as i128 - P as i128 }
}

/// Round half toward zero on magnitudes. `None` for d <= 0 (the device sets
/// `*err`; the pin debug-asserts d > 0).
pub fn round_div(n: i128, d: i128) -> Option<i128> {
    if d <= 0 {
        return None;
    }
    let (a, d) = (n.unsigned_abs(), d as u128);
    let (mut q, r) = (a / d, a % d);
    if r > d - r {
        q += 1;
    }
    let q = q as i128;
    Some(if n < 0 { -q } else { q })
}

/// The pin `embed_i128`: the low 64 bits of |v| (two's complement, so
/// i128::MIN gives 0), mod p, then the sign.
pub fn embed_i128(v: i128) -> u64 {
    let lo = if v >= 0 { v as u64 } else { v.wrapping_neg() as u64 };
    let r = if lo >= P { lo - P } else { lo };
    if v >= 0 { r } else { neg(r) }
}

/// The model's own edge values (`edges::k6` holds the shared sets).
pub fn base_edges() -> Vec<u64> {
    let mut v = vec![
        0,
        1,
        2,
        3,
        7,
        P - 1,
        P - 2,
        (P - 1) / 2,
        (P + 1) / 2,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        1 << 63,
        (1 << 63) - 1,
        P - (1 << 32),
        0xFFFF_FFFF_FFFF,
    ];
    v.extend(lcg(0x4c34_6b36, 48).map(|x| x % P));
    v
}

pub fn exp_edges() -> Vec<u64> {
    let mut v = vec![0, 1, 2, 3, P - 2, P - 1, P, u64::MAX, 1 << 32, (1 << 63) + 5];
    v.extend(lcg(0x6578_7073, 8));
    v
}

pub fn ext_edges() -> Vec<S> {
    let b = base_edges();
    // Coordinates above 1 repeat coordinate 1 (k = 2 values unchanged).
    let s = |c0: u64, c1: u64| -> S { std::array::from_fn(|i| if i == 0 { c0 } else { c1 }) };
    let mut v = vec![s(0, 0), s(1, 0), s(0, 1), s(P - 1, 0), s(0, P - 1), s(P - 1, P - 1), s(7, 1), s(1, 1)];
    for i in 0..b.len() {
        v.push(s(b[i], b[(i * 7 + 3) % b.len()]));
    }
    v
}

pub fn i64_edges() -> Vec<i64> {
    let mut v = vec![0, 1, -1, 2, -2, i64::MAX, i64::MIN, i64::MIN + 1, 1 << 32, -(1 << 32), 1 << 62, -(1 << 62)];
    v.extend(lcg(0x6936_3400, 16).map(|x| x as i64));
    v
}

/// `embed_i128` and `from_i128` edges. The two
/// differ from 2^64 on, so a swap is caught.
pub fn i128_edges() -> Vec<i128> {
    let t64: i128 = 1 << 64;
    let p = P as i128;
    let mut base = vec![
        0,
        1,
        2,
        1 << 63,
        (1 << 63) - 1,
        t64 - 1,
        t64,
        t64 + 1,
        1 << 100,
        p,
        p - 1,
        p + 1,
        2 * p,
        t64 + p,
        (1i128 << 126) + 12345,
        i128::MAX,
    ];
    base.extend(lcg(0x6931_3238, 12).map(|x| ((x as i128) << 32) ^ (x as i128 >> 7)));
    let mut v = Vec::new();
    for x in base {
        v.push(x);
        v.push(-x);
    }
    v.push(i128::MIN);
    v.push(i128::MIN + 1);
    v
}

/// `round_div` cases: ties at 2r = +-d, 2r = d +- 1, n = 0, n < 0, d = 1,
/// d = 2^61, |n| near 2^126; every d in (0, 2^62).
pub fn round_div_edges() -> Vec<(i128, i128)> {
    let mut v = Vec::new();
    let ds: [i128; 9] = [1, 2, 3, 4, 5, 65536, (1 << 61), (1 << 62) - 1, 1_000_003];
    for &d in &ds {
        for q in [0i128, 1, 2, 7, 1 << 40] {
            let base = q * d;
            for r in [0i128, 1, d / 2, d / 2 + 1, d - 1] {
                for n in [base + r, -(base + r)] {
                    v.push((n, d));
                }
            }
            if d % 2 == 0 {
                v.push((base + d / 2, d));
                v.push((-(base + d / 2), d));
            }
        }
    }
    for &d in &[3i128, (1 << 61) + 1, (1 << 62) - 1] {
        let n = (1i128 << 126) + 7;
        v.push((n, d));
        v.push((-n, d));
        v.push((i128::MAX - d, d));
        v.push((i128::MIN + d, d));
    }
    v.push((0, 1));
    v.push((-1, 1));
    v.push((1, 2));
    v.push((-1, 2));
    v
}

/// Deterministic test values (no RNG crate in a model; 6.2).
pub fn lcg(seed: u64, n: usize) -> impl Iterator<Item = u64> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n).map(move |_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    })
}
