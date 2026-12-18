//! Exact dot products of 64-bit words with small u32 words, in u128.
//!
//! This is the only file of the verifier crate with SIMD `unsafe`. A scalar
//! twin computes the same exact sums; the AVX2 path is used only when the CPU
//! reports AVX2 at run time and `set_scalar_only(false)` holds (default). The
//! AVX-512 path (8 lanes, same sums) is used when the CPU reports AVX-512F and
//! `set_avx512_off(false)` holds (default); it is a speed path only.

use std::sync::atomic::{AtomicBool, Ordering};

pub const Y_BITS: u32 = 25;

static SCALAR_ONLY: AtomicBool = AtomicBool::new(false);
static AVX512_OFF: AtomicBool = AtomicBool::new(false);

pub fn set_avx512_off(on: bool) {
    AVX512_OFF.store(on, Ordering::Relaxed);
}

/// Force the scalar path (`--no-simd` of `zkml_verify_file`, differential tests).
pub fn set_scalar_only(on: bool) {
    SCALAR_ONLY.store(on, Ordering::Relaxed);
}

#[cfg(target_arch = "x86_64")]
fn have_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
fn have_avx2() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn have_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f")
}

/// Whether `dot_u32` runs the 8-lane path now.
pub fn avx512_in_use() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd_in_use() && !AVX512_OFF.load(Ordering::Relaxed) && have_avx512()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether `dot_u32` runs a SIMD path now (AVX2 or AVX-512).
pub fn simd_in_use() -> bool {
    !SCALAR_ONLY.load(Ordering::Relaxed) && have_avx2()
}

/// A slice of words below `2^Y_BITS`: only [`Checked::new`] and [`SmallWords`]
/// make one, so `dot_u32` cannot see an unchecked word.
#[derive(Clone, Copy)]
pub struct Checked<'a>(&'a [u32]);

impl<'a> Checked<'a> {
    /// `None` if a word is not below `2^Y_BITS` (a release check).
    pub fn new(y: &'a [u32]) -> Option<Self> {
        y.iter().all(|&v| v < 1u32 << Y_BITS).then_some(Checked(y))
    }
    pub fn as_slice(&self) -> &'a [u32] {
        self.0
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// A sub-range keeps the bound.
    pub fn slice(&self, r: std::ops::Range<usize>) -> Checked<'a> {
        Checked(&self.0[r])
    }
}

/// An owned table of words below `2^Y_BITS`, checked once.
#[derive(Clone)]
pub struct SmallWords(std::sync::Arc<[u32]>);

impl SmallWords {
    pub fn new(w: std::sync::Arc<[u32]>) -> Option<Self> {
        const POOLED_MIN: usize = 1 << 20;
        let ok = if w.len() >= POOLED_MIN && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            w.par_iter().all(|&v| v < 1u32 << Y_BITS)
        } else {
            w.iter().all(|&v| v < 1u32 << Y_BITS)
        };
        ok.then_some(SmallWords(w))
    }
    pub fn all(&self) -> Checked<'_> {
        Checked(&self.0)
    }
}

pub fn dot_u32<const D: usize>(e: [&[u64]; D], y: Checked<'_>) -> [u128; D] {
    let y = y.0;
    assert!(e.iter().all(|s| s.len() == y.len()), "dot_u32: unequal lengths");
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_in_use() {
            // SAFETY: AVX-512F was detected at run time on this line's condition.
            return unsafe { x86::dot_u32_512(e, y) };
        }
        if simd_in_use() {
            // SAFETY: AVX2 was detected at run time on this very line's condition.
            return unsafe { x86::dot_u32(e, y) };
        }
    }
    dot_u32_scalar(e, y)
}

/// The scalar twin.
pub fn dot_u32_scalar<const D: usize>(e: [&[u64]; D], y: &[u32]) -> [u128; D] {
    let mut acc = [0u128; D];
    for (i, &yi) in y.iter().enumerate() {
        for d in 0..D {
            acc[d] += e[d][i] as u128 * yi as u128;
        }
    }
    acc
}

/// The AVX2 path (public for the differential tests).
#[cfg(target_arch = "x86_64")]
pub fn dot_u32_avx2<const D: usize>(e: [&[u64]; D], y: Checked<'_>) -> Option<[u128; D]> {
    let y = y.0;
    assert!(e.iter().all(|s| s.len() == y.len()), "dot_u32: unequal lengths");
    if !have_avx2() {
        return None;
    }
    // SAFETY: AVX2 was just detected.
    Some(unsafe { x86::dot_u32(e, y) })
}

/// The AVX-512 path (public for the differential tests).
#[cfg(target_arch = "x86_64")]
pub fn dot_u32_avx512<const D: usize>(e: [&[u64]; D], y: Checked<'_>) -> Option<[u128; D]> {
    let y = y.0;
    assert!(e.iter().all(|s| s.len() == y.len()), "dot_u32: unequal lengths");
    if !have_avx512() {
        return None;
    }
    // SAFETY: AVX-512F was just detected.
    Some(unsafe { x86::dot_u32_512(e, y) })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    /// Chunks of 4 summed before the lanes are flushed to u128: a lane holds
    /// at most 64 products of `< 2^32 * 2^25`, below `2^63`.
    const BLOCK: usize = 64;

    #[target_feature(enable = "avx2")]
    fn load_e(s: &[u64]) -> __m256i {
        assert_eq!(s.len(), 4);
        // SAFETY: 4 u64 are 32 readable bytes; the load is unaligned.
        unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) }
    }

    #[target_feature(enable = "avx2")]
    fn load_y(s: &[u32]) -> __m256i {
        assert_eq!(s.len(), 4);
        // SAFETY: 4 u32 are 16 readable bytes; the load is unaligned.
        unsafe { _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr() as *const __m128i)) }
    }

    #[target_feature(enable = "avx2")]
    fn sum4(v: __m256i) -> u128 {
        _mm256_extract_epi64::<0>(v) as u64 as u128
            + _mm256_extract_epi64::<1>(v) as u64 as u128
            + _mm256_extract_epi64::<2>(v) as u64 as u128
            + _mm256_extract_epi64::<3>(v) as u64 as u128
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dot_u32<const D: usize>(e: [&[u64]; D], y: &[u32]) -> [u128; D] {
        let n = y.len();
        let mut total = [0u128; D];
        let mut i = 0;
        while i + 4 <= n {
            let blk = ((n - i) / 4).min(BLOCK);
            let mut lo = [_mm256_setzero_si256(); D];
            let mut hi = [_mm256_setzero_si256(); D];
            for c in 0..blk {
                let at = i + 4 * c;
                let yv = load_y(&y[at..at + 4]);
                for d in 0..D {
                    let ev = load_e(&e[d][at..at + 4]);
                    lo[d] = _mm256_add_epi64(lo[d], _mm256_mul_epu32(ev, yv));
                    hi[d] = _mm256_add_epi64(hi[d], _mm256_mul_epu32(_mm256_srli_epi64::<32>(ev), yv));
                }
            }
            for d in 0..D {
                total[d] += sum4(lo[d]) + (sum4(hi[d]) << 32);
            }
            i += 4 * blk;
        }
        for j in i..n {
            for d in 0..D {
                total[d] += e[d][j] as u128 * y[j] as u128;
            }
        }
        total
    }

    #[target_feature(enable = "avx512f")]
    fn load_e8(s: &[u64]) -> __m512i {
        assert_eq!(s.len(), 8);
        // SAFETY: 8 u64 are 64 readable bytes; the load is unaligned.
        unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) }
    }

    #[target_feature(enable = "avx512f")]
    fn load_y8(s: &[u32]) -> __m512i {
        assert_eq!(s.len(), 8);
        // SAFETY: 8 u32 are 32 readable bytes; the load is unaligned.
        unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(s.as_ptr() as *const __m256i)) }
    }

    #[target_feature(enable = "avx512f")]
    fn sum8(v: __m512i) -> u128 {
        sum4(_mm512_extracti64x4_epi64::<0>(v)) + sum4(_mm512_extracti64x4_epi64::<1>(v))
    }

    /// The same sums as [`dot_u32`], 8 lanes wide. A lane holds at most `BLOCK`
    /// products of `< 2^32 * 2^25`, below `2^63`, so a lane never wraps.
    #[target_feature(enable = "avx512f")]
    pub(super) fn dot_u32_512<const D: usize>(e: [&[u64]; D], y: &[u32]) -> [u128; D] {
        let n = y.len();
        let mut total = [0u128; D];
        let mut i = 0;
        while i + 8 <= n {
            let blk = ((n - i) / 8).min(BLOCK);
            let mut lo = [_mm512_setzero_si512(); D];
            let mut hi = [_mm512_setzero_si512(); D];
            for c in 0..blk {
                let at = i + 8 * c;
                let yv = load_y8(&y[at..at + 8]);
                for d in 0..D {
                    let ev = load_e8(&e[d][at..at + 8]);
                    lo[d] = _mm512_add_epi64(lo[d], _mm512_mul_epu32(ev, yv));
                    hi[d] = _mm512_add_epi64(hi[d], _mm512_mul_epu32(_mm512_srli_epi64::<32>(ev), yv));
                }
            }
            for d in 0..D {
                total[d] += sum8(lo[d]) + (sum8(hi[d]) << 32);
            }
            i += 8 * blk;
        }
        for j in i..n {
            for d in 0..D {
                total[d] += e[d][j] as u128 * y[j] as u128;
            }
        }
        total
    }
}
