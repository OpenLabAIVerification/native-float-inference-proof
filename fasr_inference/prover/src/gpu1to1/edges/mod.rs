#![allow(dead_code)]

use crate::gpu1to1::core::{B, E};

pub mod k1;
pub mod k2;
pub mod k3;
pub mod k4;
pub mod k5;
pub mod k6;
pub mod a1a;
pub mod a1b;
pub mod a1c;
pub mod a2a;
pub mod a2b;
pub mod a2c;
pub mod a3;
pub mod a4;
pub mod a5;
pub mod a6;
pub mod a7;
pub mod a8;
pub mod a1b_deltas;
pub mod cast_common;

pub const P: u64 = 0xFFFF_FFFF_0000_0001; // 2^64 - 2^32 + 1

/// Canonical B values (all < P).
pub const B_EDGES: [u64; 12] = [
    0,
    1,
    2,
    P - 2,
    P - 1,
    (P - 1) / 2,
    (P + 1) / 2,
    (1u64 << 32) - 1,
    1u64 << 32,
    (1u64 << 32) + 1,
    1u64 << 63,
    P - (1u64 << 32), // 2^64 - 2^33 + 1
];
/// Extra raw u64 for inputs that take a raw u64 (not canonical).
pub const RAW_EXTRA: [u64; 3] = [P, P + 1, u64::MAX];

pub fn raw_edges() -> Vec<u64> {
    let mut v = B_EDGES.to_vec();
    v.extend_from_slice(&RAW_EXTRA);
    v
}
/// E values as pairs of B edges, including (0, x) and (x, 0).
pub fn e_edges() -> Vec<[u64; 2]> {
    let mut v = Vec::new();
    for &a in B_EDGES.iter() {
        for &b in B_EDGES.iter() {
            v.push([a, b]);
        }
    }
    v
}

pub const LENGTHS: [usize; 17] = [
    0, 1, 2, 3, 7, 255, 256, 257, 4095, 4096, 4097, 8191, 8192, 8193, (1 << 20) - 1, 1 << 20,
    (1 << 20) + 3,
];

pub const CUTOFF_LENGTHS: [usize; 18] = [
    255, 256, 257, 4095, 4096, 4097, 8191, 8192, 8193, (1 << 19) - 1, 1 << 19, (1 << 19) + 1,
    (1 << 20) - 1, 1 << 20, (1 << 20) + 1, 256 * 65535 - 1, 256 * 65535, 256 * 65535 + 1,
];
/// Lengths that are not a multiple of 256.
pub const ODD_LENGTHS: [usize; 3] = [1000, 12345, 70001];

pub fn big(n: usize) -> bool {
    n > (1 << 20)
}

pub const SEEDS: &[u64] = &[0x5EED_0001, 0x5EED_0002, 0x5EED_0003];

/// Random fills use every seed up to this length and the first seed above it.
pub const MULTI_SEED_MAX: usize = 8193;
pub fn seeds_for(n: usize) -> &'static [u64] {
    if n <= MULTI_SEED_MAX { SEEDS } else { &SEEDS[..1] }
}

/// splitmix64.
#[derive(Clone, Debug)]
pub struct Sm64(pub u64);
impl Sm64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A canonical B value as a raw limb (rejection, so no bias).
    pub fn next_b(&mut self) -> u64 {
        loop {
            let v = self.next_u64();
            if v < P {
                return v;
            }
        }
    }
    pub fn next_e(&mut self) -> [u64; 2] {
        [self.next_b(), self.next_b()]
    }
    pub fn vec_b(&mut self, n: usize) -> Vec<u64> {
        (0..n).map(|_| self.next_b()).collect()
    }
    pub fn vec_e(&mut self, n: usize) -> Vec<[u64; 2]> {
        (0..n).map(|_| self.next_e()).collect()
    }
    /// A value in `0..n` (n > 0). Modulo bias is irrelevant for edge data.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

// ---------------------------------------------------------------------------
// Typed values and fills
// ---------------------------------------------------------------------------

#[inline]
pub fn b_of(x: u64) -> B {
    crate::spec_gl::from_u64(x)
}
#[inline]
pub fn e_of(x: [u64; 2]) -> E {
    E::new(b_of(x[0]), b_of(x[1]))
}
#[inline]
pub fn raw_b(x: B) -> u64 {
    crate::spec_gl::to_u64(x)
}
#[inline]
pub fn raw_e(x: E) -> [u64; 2] {
    [raw_b(x.c0), raw_b(x.c1)]
}
pub fn bs(v: &[u64]) -> Vec<B> {
    v.iter().map(|&x| b_of(x)).collect()
}
pub fn es(v: &[[u64; 2]]) -> Vec<E> {
    v.iter().map(|&x| e_of(x)).collect()
}

/// How an operand vector is filled (the value classes).
/// `C1Zero` and `C0Zero` act on E only; on B they are `Rand`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Zero,
    Ones,
    PMinus1,
    Rand,
    /// E with c1 = 0 (a lifted base value).
    C1Zero,
    /// E with c0 = 0.
    C0Zero,
    /// Zero everywhere, one non-zero entry at index 0.
    OneAtFirst,
    /// Zero everywhere, one non-zero entry at index len - 1.
    OneAtLast,
    /// Cycle through `B_EDGES` (E: through `e_edges()`).
    Edges,
    /// One constant limb everywhere (`v < P`; E: `(v, 0)`).
    Const(u64),
}

impl Fill {
    pub fn tag(self) -> &'static str {
        match self {
            Fill::Zero => "zero",
            Fill::Ones => "ones",
            Fill::PMinus1 => "pm1",
            Fill::Rand => "rand",
            Fill::C1Zero => "c1z",
            Fill::C0Zero => "c0z",
            Fill::OneAtFirst => "first",
            Fill::OneAtLast => "last",
            Fill::Edges => "edges",
            Fill::Const(_) => "const",
        }
    }
}

/// A unique name for a fill (`Const` carries its value).
pub fn fill_name(f: Fill) -> String {
    match f {
        Fill::Const(v) => format!("c{v:x}"),
        _ => f.tag().to_string(),
    }
}

/// Raw canonical limbs for a fill. A non-zero marker is a random non-zero value.
pub fn fill_raw_b(f: Fill, n: usize, seed: u64) -> Vec<u64> {
    let mut r = Sm64(seed ^ (n as u64).wrapping_mul(0x9E37_79B9));
    let marker = |r: &mut Sm64| loop {
        let v = r.next_b();
        if v != 0 {
            return v;
        }
    };
    match f {
        Fill::Zero => vec![0; n],
        Fill::Ones => vec![1; n],
        Fill::PMinus1 => vec![P - 1; n],
        Fill::Rand | Fill::C1Zero | Fill::C0Zero => r.vec_b(n),
        Fill::OneAtFirst => {
            let mut v = vec![0; n];
            if n > 0 {
                v[0] = marker(&mut r);
            }
            v
        }
        Fill::OneAtLast => {
            let mut v = vec![0; n];
            if n > 0 {
                v[n - 1] = marker(&mut r);
            }
            v
        }
        Fill::Edges => (0..n).map(|i| B_EDGES[i % B_EDGES.len()]).collect(),
        Fill::Const(v) => vec![v; n],
    }
}

pub fn fill_raw_e(f: Fill, n: usize, seed: u64) -> Vec<[u64; 2]> {
    let mut r = Sm64(seed ^ (n as u64).wrapping_mul(0x9E37_79B9) ^ 0xE2);
    let marker = |r: &mut Sm64| loop {
        let v = r.next_e();
        if v != [0, 0] {
            return v;
        }
    };
    match f {
        Fill::Zero => vec![[0, 0]; n],
        Fill::Ones => vec![[1, 0]; n],
        Fill::PMinus1 => vec![[P - 1, P - 1]; n],
        Fill::Rand => r.vec_e(n),
        Fill::C1Zero => (0..n).map(|_| [r.next_b(), 0]).collect(),
        Fill::C0Zero => (0..n).map(|_| [0, r.next_b()]).collect(),
        Fill::OneAtFirst => {
            let mut v = vec![[0, 0]; n];
            if n > 0 {
                v[0] = marker(&mut r);
            }
            v
        }
        Fill::OneAtLast => {
            let mut v = vec![[0, 0]; n];
            if n > 0 {
                v[n - 1] = marker(&mut r);
            }
            v
        }
        Fill::Edges => {
            let e = e_edges();
            (0..n).map(|i| e[i % e.len()]).collect()
        }
        Fill::Const(v) => vec![[v, 0]; n],
    }
}

pub fn fill_b(f: Fill, n: usize, seed: u64) -> Vec<B> {
    bs(&fill_raw_b(f, n, seed))
}
pub fn fill_e(f: Fill, n: usize, seed: u64) -> Vec<E> {
    es(&fill_raw_e(f, n, seed))
}

/// A point of `n` E coordinates (sum-check challenges, MLE points).
pub fn point_e(f: Fill, n: usize, seed: u64) -> Vec<E> {
    fill_e(f, n, seed)
}

pub fn prior_transcript(seed: u64, absorbs: usize) -> crate::transcript::Transcript {
    let mut t = crate::transcript::Transcript::new(b"l15-edges-prior");
    let mut r = Sm64(seed);
    for _ in 0..absorbs {
        t.absorb_bytes(&r.next_u64().to_le_bytes());
    }
    t
}

// ---------------------------------------------------------------------------
// Shared cast params
// ---------------------------------------------------------------------------

/// Shared cast params. The routing self-test of a2a and a2b computes
/// `slots(p).0.len()` with the pin function (zkml-reduction/src/committed_cast_lean.rs:922-949).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alphabet {
    Fp8,
    Bf16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastParam {
    pub alphabet: Alphabet,
    pub f: u32,
    pub range_bits: u32,
    pub bound_w: bool,
}
pub const FP8_F: [u32; 14] = [10, 11, 18, 22, 26, 27, 37, 38, 39, 40, 41, 42, 43, 53];
pub const BF16_F: [u32; 9] = [0, 13, 14, 20, 21, 22, 40, 53, 62];
pub const RANGE_BITS: [u32; 3] = [10, 16, 20];
pub fn cast_params() -> Vec<CastParam> {
    let mut v = Vec::new();
    for (alphabet, fs) in [(Alphabet::Fp8, &FP8_F[..]), (Alphabet::Bf16, &BF16_F[..])] {
        for &f in fs {
            for &range_bits in RANGE_BITS.iter() {
                for bound_w in [false, true] {
                    v.push(CastParam { alphabet, f, range_bits, bound_w });
                }
            }
        }
    }
    v
}

/// The pin `LeanParams` of a shared cast param.
pub fn lean_params(c: &CastParam) -> zkml_reduction::committed_cast_lean::LeanParams {
    use zkml_reduction::committed_cast_lean as cl;
    cl::LeanParams {
        frac_bits: c.f,
        range_bits: c.range_bits,
        bound_w: c.bound_w,
        alphabet: match c.alphabet {
            Alphabet::Fp8 => cl::Alphabet::Fp8,
            Alphabet::Bf16 => cl::Alphabet::Bf16,
        },
    }
}

/// Which twin a cast param goes to (H22/H23): the padded slot count of the pin
/// `slots(p).0.len()` decides, only for a supported param. 8 slots -> `A2a`, 16 -> `A2b`, any other
/// count (or an unsupported param) -> `Host`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    A2a,
    A2b,
    Host,
}
pub fn route(c: &CastParam) -> Route {
    let p = lean_params(c);
    if !p.supported() {
        return Route::Host;
    }
    match zkml_reduction::committed_cast_lean::slots(&p).0.len() {
        8 => Route::A2a,
        16 => Route::A2b,
        _ => Route::Host,
    }
}

// ---------------------------------------------------------------------------
// Shared self-test helpers
// ---------------------------------------------------------------------------

/// The first repeated or empty name, if any; shared by every file's self-test.
pub fn first_dup(names: &[String]) -> Option<String> {
    let mut s: Vec<&String> = names.iter().collect();
    s.sort();
    if let Some(e) = names.iter().find(|x| x.is_empty()) {
        return Some(e.clone());
    }
    s.windows(2).find(|w| w[0] == w[1]).map(|w| w[0].clone())
}
/// Names are unique and non-empty.
pub fn names_unique(names: &[String]) -> bool {
    first_dup(names).is_none()
}
