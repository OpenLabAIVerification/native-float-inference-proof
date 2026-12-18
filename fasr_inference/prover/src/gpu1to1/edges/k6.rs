//! K6 edge set: field extras. Every case is one scalar call of a device
//! function (`gl_inv`, `gl2_pow`, `i128_round_div`, `embed_i128`, ...); the
//! device test maps a table of them over arrays. The oracles are arkworks
//! `inverse`/`pow` and the pin `round_div_i128`.
#![allow(dead_code)]
use super::*;

/// One scalar call. Field values are canonical limbs (< P) except where the variant says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    NegB(u64),
    NegE([u64; 2]),
    /// `gl_pow(a, e)`.
    PowB(u64, u64),
    /// `gl2_pow(a, e)`.
    PowE([u64; 2], u64),
    /// `gl_inv(a)`; `a = 0` gives 0 and sets the error word.
    InvB(u64),
    /// `gl2_inv(a)`; `a = (0, 0)` gives 0 and sets the error word.
    InvE([u64; 2]),
    /// Centred encode of an `i64`.
    FromI64(i64),
    /// Reduction mod p of an `i128` (NOT `embed_i128`).
    FromI128(i128),
    /// `gl_centred_i128(v)`, `v` canonical.
    Centred(u64),
    /// `i128_round_div(n, d)`: `d > 0` and `d < 2^62`, as the pin callers keep it.
    RoundDiv(i128, i128),
    /// `embed_i128(v)` with the pin truncation (low 64 bits of `v`, or of `-v`).
    Embed(i128),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub op: Op,
}

/// Canonical B values: list (0, 1, 2, p-1, p-2, 2^32-1, 2^32, 2^63, random)
/// plus `B_EDGES`.
pub fn b_values() -> Vec<u64> {
    let mut v = B_EDGES.to_vec();
    for &s in SEEDS {
        v.extend(Sm64(s).vec_b(8));
    }
    v
}

/// GF(p^2) values: c0 = 0, c1 = 0, both 0, both p-1, the pair edges and random.
pub fn e_values() -> Vec<[u64; 2]> {
    let mut v = vec![[0, 0], [P - 1, P - 1], [1, 0], [0, 1], [0, P - 1], [P - 1, 0]];
    for &a in &[0u64, 1, 2, P - 1, (1 << 32) - 1, 1 << 32, 1 << 63] {
        v.push([a, 0]);
        v.push([0, a]);
        v.push([a, a]);
        v.push([a, P - 1]);
    }
    for &s in SEEDS {
        v.extend(Sm64(s).vec_e(8));
    }
    v.sort();
    v.dedup();
    v
}

/// Exponents: 0, 1, 2, p-2, p-1, 2^64-1 and a few mixed ones.
pub const EXPONENTS: [u64; 9] = [0, 1, 2, 3, 63, P - 2, P - 1, 1 << 63, u64::MAX];

pub fn i64_values() -> Vec<i64> {
    vec![0, 1, -1, 2, -2, i64::MAX, i64::MIN, i64::MIN + 1, 1 << 32, -(1 << 32), (P >> 1) as i64, -((P >> 1) as i64)]
}

/// `from_i128` (mod p): 0, +-1, +-p, +-2^64, `i128::MIN + 1`, `i128::MAX`.
pub fn from_i128_values() -> Vec<i128> {
    let p = P as i128;
    let t64 = 1i128 << 64;
    let mut v = vec![
        0, 1, -1, p, -p, p - 1, -(p - 1), p + 1, -(p + 1), 2 * p, -2 * p, t64, -t64, t64 + 1, -(t64 + 1),
        i128::MIN + 1, i128::MAX, 1i128 << 100, -(1i128 << 100), 1i128 << 126, -(1i128 << 126),
    ];
    v.sort();
    v.dedup();
    v
}

/// `centred` takes a canonical v: the ends, and both sides of (p-1)/2.
pub fn centred_values() -> Vec<u64> {
    let h = (P - 1) / 2;
    let mut v = vec![0, 1, 2, h - 1, h, h + 1, h + 2, P - 2, P - 1, 1 << 32, 1 << 62, 1 << 63];
    v.sort();
    v.dedup();
    v
}

/// `(n, d)` pairs for `i128_round_div`: ties at `2r = +-d`, `2r = +-d +- 1`, `n = 0`, `n < 0`,
/// `d = 1`, `d = 2^61`, and `|n|` near 2^126 with `d < 2^62`.
pub fn round_div_pairs() -> Vec<(i128, i128)> {
    let ds: [i128; 14] = [
        1, 2, 3, 4, 5, 7, 10, 255, 256, 1 << 31, (1 << 32) + 1, 1 << 61, (1 << 61) + 1, (1 << 62) - 1,
    ];
    let qs: [i128; 9] = [0, 1, -1, 2, -2, 5, -5, 1 << 40, -(1 << 40)];
    let mut v = Vec::new();
    for &d in ds.iter() {
        let half = d / 2;
        // remainders r: 0, +-1, +-d/2 (tie when d is even), the two odd-d near ties, +-(d-1)
        let mut rs = vec![0i128, 1, -1, half, -half, half + 1, -(half + 1), (d + 1) / 2, -((d + 1) / 2), d - 1, -(d - 1)];
        rs.sort();
        rs.dedup();
        for &q in qs.iter() {
            for &r in rs.iter() {
                if let Some(n) = q.checked_mul(d).and_then(|x| x.checked_add(r)) {
                    v.push((n, d));
                }
            }
        }
        // |n| near 2^126
        let top: i128 = 1i128 << 126;
        for off in [-1i128, 0, 1] {
            v.push((top + off, d));
            v.push((-(top + off), d));
        }
        // the largest n that still has a tie at this d (even d), and one below and above it
        let q_big = top / d;
        for dq in [-1i128, 0, 1] {
            for r in [half, -half, half + 1, -(half + 1)] {
                if let Some(n) = (q_big + dq).checked_mul(d).and_then(|x| x.checked_add(r)) {
                    v.push((n, d));
                    v.push((-n, d));
                }
            }
        }
    }
    v.push((0, 1));
    v.push((i128::MAX / 4, 1));
    v.push((-(i128::MAX / 4), (1 << 62) - 1));
    v.sort();
    v.dedup();
    v
}

/// `embed_i128` with the pin truncation. One list; a2a and a2b re-export it.
/// `i128::MIN` is in the list: the pin's `-v` wraps there (release), so the result is 0.
pub fn embed_cases() -> Vec<i128> {
    let t64: i128 = 1i128 << 64;
    let mut v = vec![
        0, 1, -1, 2, -2, 1i128 << 63, -(1i128 << 63), (1i128 << 63) - 1, t64 - 1, -(t64 - 1), t64, -t64,
        t64 + 1, -(t64 + 1), 2 * t64 + 5, -(2 * t64 + 5), (P as i128), -(P as i128), (P as i128) + 1,
        1i128 << 100, -(1i128 << 100), i128::MIN, i128::MAX,
    ];
    v.sort();
    v.dedup();
    v
}

fn op_cases() -> Vec<(&'static str, Op)> {
    let mut v: Vec<(&'static str, Op)> = Vec::new();
    for a in b_values() {
        v.push(("neg_b", Op::NegB(a)));
        v.push(("inv_b", Op::InvB(a)));
    }
    for a in e_values() {
        v.push(("neg_e", Op::NegE(a)));
        v.push(("inv_e", Op::InvE(a)));
    }
    // powers: the value list against every exponent
    let bases = B_EDGES.iter().copied().chain(Sm64(SEEDS[0]).vec_b(4)).collect::<Vec<_>>();
    for &a in &bases {
        for &e in EXPONENTS.iter() {
            v.push(("pow_b", Op::PowB(a, e)));
        }
    }
    for a in e_values().into_iter().take(40) {
        for &e in EXPONENTS.iter() {
            v.push(("pow_e", Op::PowE(a, e)));
        }
    }
    for x in i64_values() {
        v.push(("from_i64", Op::FromI64(x)));
    }
    for x in from_i128_values() {
        v.push(("from_i128", Op::FromI128(x)));
    }
    for x in centred_values() {
        v.push(("centred", Op::Centred(x)));
    }
    for (n, d) in round_div_pairs() {
        v.push(("round_div", Op::RoundDiv(n, d)));
    }
    for x in embed_cases() {
        v.push(("embed_i128", Op::Embed(x)));
    }
    v
}

pub fn cases() -> Vec<Case> {
    op_cases()
        .into_iter()
        .enumerate()
        .map(|(i, (class, op))| Case { name: format!("k6/{class}/{i}"), class, op })
        .collect()
}

/// K6 is scalar functions: no case needs more than 2^20 elements.
pub fn big_cases() -> Vec<Case> {
    Vec::new()
}
