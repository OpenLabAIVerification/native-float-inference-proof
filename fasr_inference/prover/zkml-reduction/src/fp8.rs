//! Minimal FP8 (E4M3-style: 1 sign, 4 exponent, 3 mantissa bits) numerics,
//! and the "no Ozaki slicing needed" claim from our design discussion made
//! concrete: an FP8 value's mantissa (with implicit leading bit) fits in 4
//! bits, so it converts to an exact field element via a single small-integer
//! embedding plus one power-of-two scaling -- no multi-modulus CRT
//! decomposition required the way it would be for FP64-grade precision.
//!
//! Scope note: this is a simplified E4M3-*like* format for validating the
//! arithmetic claim, not a byte-exact reproduction of the OCP FP8 spec (no
//! NaN encoding reserved; quantize() clamps to the representable range
//! instead).
//!
//! Every FP8 value is exactly `sign * mantissa_int * 2^k` for integers
//! mantissa_int (4 bits: 8..=15 for normals, 0..=7 for subnormals) and k.
//! Field addition of such values needs no separate "exponent alignment"
//! step the way fixed-width hardware accumulation would: each field
//! element already encodes its own exact scale via the 2^k factor, so
//! summing differently-scaled terms is just ordinary, exact field
//! addition.

use crate::dyadic::nan_is_not_provable;
use ark_ff::PrimeField;

const BIAS: i32 = 7;
const MAX_EXP: u8 = 15; // no NaN reservation in this simplified variant
const MAX_MANTISSA: u8 = 7;

/// **THE fp8 GRID OF THIS PROCESS** (spec v1.3 10.15). PIERRE480 (max 480,
/// ties away, no NaN) is the default and the v1.2.5 grid; OCP E4M3 (max 448,
/// ties to even, `0x7F`/`0xFF` NaN and never produced) is the v1.3 grid. Set
/// once, before any quantization, from the statement version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8Grid {
    Pierre480,
    Ocp448,
}

static GRID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The process grid.
#[inline]
pub fn grid() -> Fp8Grid {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(g) = GRID_OVERRIDE.with(|c| c.get()) {
        return g;
    }
    if GRID.load(std::sync::atomic::Ordering::Relaxed) == 1 { Fp8Grid::Ocp448 } else { Fp8Grid::Pierre480 }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static GRID_OVERRIDE: std::cell::Cell<Option<Fp8Grid>> = const { std::cell::Cell::new(None) };
}

/// TEST-ONLY, THREAD-LOCAL [`grid`] override (RAII). Code that reads the grid
/// inside a rayon region must read it on the calling thread first.
#[cfg(any(test, feature = "test-support"))]
pub struct Fp8GridOverride(Option<Fp8Grid>);

#[cfg(any(test, feature = "test-support"))]
impl Fp8GridOverride {
    pub fn set(g: Fp8Grid) -> Self {
        Self(GRID_OVERRIDE.with(|c| c.replace(Some(g))))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for Fp8GridOverride {
    fn drop(&mut self) {
        GRID_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Set the process grid; refuses to change it once set to OCP448.
pub fn set_grid(g: Fp8Grid) -> Result<(), &'static str> {
    use std::sync::atomic::Ordering::SeqCst;
    let want = match g {
        Fp8Grid::Pierre480 => 0,
        Fp8Grid::Ocp448 => 1,
    };
    match GRID.compare_exchange(0, want, SeqCst, SeqCst) {
        Ok(_) => Ok(()),
        Err(cur) if cur == want => Ok(()),
        Err(_) => Err("the fp8 grid of this process is already OCP448"),
    }
}

/// Exact `(sign, magnitude, exp2)` of a finite f64: `|x| = magnitude * 2^exp2`.
fn f64_parts(x: f64) -> (bool, u64, i32) {
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i32;
    let f = b & 0x000f_ffff_ffff_ffff;
    let (m, k) = if e == 0 { (f, -1074) } else { (f | (1u64 << 52), e - 1075) };
    (x.is_sign_negative(), m, k)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8 {
    pub sign: bool,   // true = negative
    pub exp: u8,      // 0..=15
    pub mantissa: u8, // 0..=7
}

impl Fp8 {
    pub const ZERO: Fp8 = Fp8 { sign: false, exp: 0, mantissa: 0 };

    /// The exact value as `sign * mantissa_int * 2^k`.
    pub fn dyadic(self) -> (bool, u32, i32) {
        if self.exp == 0 {
            (self.sign, self.mantissa as u32, -BIAS - 2)
        } else {
            (self.sign, 8 + self.mantissa as u32, self.exp as i32 - BIAS - 3)
        }
    }

    pub fn dequantize(self) -> f64 {
        let (sign, mantissa_int, k) = self.dyadic();
        let magnitude = (mantissa_int as f64) * 2f64.powi(k);
        if sign { -magnitude } else { magnitude }
    }

    /// Round-to-nearest quantization, clamped to the representable range.
    ///
    /// # Panics
    ///
    /// On NaN. See [`nan_is_not_provable`] for the policy and why it is a hard
    /// error rather than a sentinel.
    pub fn quantize(x: f64) -> Fp8 {
        nan_is_not_provable(x, "Fp8::quantize");
        if grid() == Fp8Grid::Ocp448 {
            return Fp8::quantize_on(Fp8Grid::Ocp448, x);
        }
        if x == 0.0 {
            return Fp8::ZERO;
        }
        let sign = x < 0.0;
        let abs = x.abs();

        let max_value = Fp8 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dequantize();
        if abs >= max_value {
            return Fp8 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
        }

        // Smallest normal magnitude: exp=1 -> (1.0) * 2^(1-BIAS).
        let min_normal = 2f64.powi(1 - BIAS);
        if abs < min_normal {
            // Subnormal range: value = (mantissa/8) * 2^(1-BIAS).
            let scaled = abs / 2f64.powi(1 - BIAS) * 8.0;
            let mantissa = scaled.round();
            if mantissa >= 8.0 {
                // Rounded up across the subnormal/normal boundary: the
                // nearest representable is the first NORMAL value, not a
                // clamped subnormal (a clamp here mis-rounds everything
                // in (7.5, 8) * 2^-9 by a full step downward -- found in
                // practice by the transformer block's requantization).
                return Fp8 { sign, exp: 1, mantissa: 0 };
            }
            return Fp8 { sign, exp: 0, mantissa: mantissa as u8 };
        }

        // Normal range: find exp such that 1 <= abs/2^(exp-BIAS) < 2.
        let mut exp = (crate::dyadic::floor_log2_f64(abs) + BIAS).clamp(1, MAX_EXP as i32);
        let mut frac = abs / 2f64.powi(exp - BIAS); // in [1,2) ideally
        let mut mantissa_f = (frac - 1.0) * 8.0;
        let mut mantissa = mantissa_f.round();
        if mantissa >= 8.0 {
            // Rounded up into the next exponent bucket.
            exp += 1;
            if exp > MAX_EXP as i32 {
                return Fp8 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
            }
            frac = abs / 2f64.powi(exp - BIAS);
            mantissa_f = (frac - 1.0) * 8.0;
            mantissa = mantissa_f.round().clamp(0.0, MAX_MANTISSA as f64);
        }
        Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 }
    }

    /// Integer round-to-nearest quantization of the dyadic value
    /// `(-1)^sign * magnitude * 2^exp2`, with NO floating point -- bit-identical
    /// to `quantize((-1)^sign * magnitude as f64 * 2^exp2)` over the cast domain
    /// (`magnitude < 2^53`). GPU-portable and removes the CPU f64 island.
    pub fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Fp8 {
        if grid() == Fp8Grid::Ocp448 {
            return Fp8::quantize_dyadic_on(Fp8Grid::Ocp448, sign, magnitude, exp2);
        }
        let p = crate::dyadic::QParams {
            bias: BIAS,
            mant_bits: 3,
            max_exp: MAX_EXP as u32,
            max_mant_field: MAX_MANTISSA as u32,
            sat_mant: 15, // (8 + 7) mantissa-int of the max value
            sat_k: 5,     // MAX_EXP - BIAS - 3
            has_subnormals: true,
            ftz_exp: None,
            ties_even: false,
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Fp8::ZERO,
            Some((exp, mantissa)) => Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    /// [`Self::quantize_dyadic`] on an explicit grid (tests and the v1.3 path).
    pub fn quantize_dyadic_on(g: Fp8Grid, sign: bool, magnitude: u64, exp2: i32) -> Fp8 {
        let p = match g {
            Fp8Grid::Pierre480 => return Fp8::quantize_dyadic_pierre(sign, magnitude, exp2),
            Fp8Grid::Ocp448 => crate::dyadic::QParams {
                bias: BIAS,
                mant_bits: 3,
                max_exp: MAX_EXP as u32,
                max_mant_field: 6,
                sat_mant: 14, // (8 + 6) x 2^5 = 448
                sat_k: 5,
                has_subnormals: true,
                ftz_exp: None,
                ties_even: true,
            },
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Fp8::ZERO,
            Some((exp, mantissa)) => Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    fn quantize_dyadic_pierre(sign: bool, magnitude: u64, exp2: i32) -> Fp8 {
        let p = crate::dyadic::QParams {
            bias: BIAS,
            mant_bits: 3,
            max_exp: MAX_EXP as u32,
            max_mant_field: MAX_MANTISSA as u32,
            sat_mant: 15,
            sat_k: 5,
            has_subnormals: true,
            ftz_exp: None,
            ties_even: false,
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Fp8::ZERO,
            Some((exp, mantissa)) => Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    /// [`Self::quantize`] on an explicit grid. OCP448 goes through the exact
    /// integer core, so it is correctly rounded (ties to even) by construction.
    pub fn quantize_on(g: Fp8Grid, x: f64) -> Fp8 {
        nan_is_not_provable(x, "Fp8::quantize_on");
        match g {
            Fp8Grid::Pierre480 => {
                let (s, m, k) = f64_parts(x);
                if m == 0 { Fp8::ZERO } else { Fp8::quantize_dyadic_pierre(s, m, k) }
            }
            Fp8Grid::Ocp448 => {
                if x.is_infinite() {
                    return Fp8 { sign: x < 0.0, exp: MAX_EXP, mantissa: 6 };
                }
                let (s, m, k) = f64_parts(x);
                if m == 0 { Fp8::ZERO } else { Fp8::quantize_dyadic_on(Fp8Grid::Ocp448, s, m, k) }
            }
        }
    }

    /// The max magnitude `(mantissa_int, k)` of a grid: 480 = (15, 5), 448 = (14, 5).
    pub fn max_dyadic_on(g: Fp8Grid) -> (u32, i32) {
        match g {
            Fp8Grid::Pierre480 => (15, 5),
            Fp8Grid::Ocp448 => (14, 5),
        }
    }

    /// Exact embedding into a prime field: sign * mantissa_int * 2^k.
    /// Served from the exhaustive 256-entry table (see `Dyadic::to_field`);
    /// bit-identical to the direct formula.
    pub fn to_field<F: PrimeField>(self) -> F {
        crate::dyadic::Dyadic::to_field(self)
    }

    /// The "native hardware" shortcut: combine the two small integer
    /// mantissas directly (an 8-bit product, trivially exact) and the two
    /// exponents, then embed the combined dyadic value into the field with
    /// a single scaling -- avoiding ever materializing two separate
    /// "expensive" full field elements before multiplying them. Must equal
    /// `a.to_field::<F>() * b.to_field::<F>()` (validated in tests): this
    /// is the same algebraic value, computed via cheaper native arithmetic
    /// rather than full field multiplication.
    pub fn exact_mul<F: PrimeField>(a: Fp8, b: Fp8) -> F {
        let (sign_a, m_a, k_a) = a.dyadic();
        let (sign_b, m_b, k_b) = b.dyadic();
        let mantissa_int = m_a * m_b; // <= 15*15 = 225, fits comfortably in a u32
        let k = k_a + k_b;
        let sign = sign_a ^ sign_b;

        let magnitude = F::from(mantissa_int as u64) * crate::wide::pow2::<F>(k);
        if sign { -magnitude } else { magnitude }
    }
}

impl crate::dyadic::Dyadic for Fp8 {
    fn dyadic(self) -> (bool, u32, i32) {
        Fp8::dyadic(self)
    }
    fn quantize(x: f64) -> Self {
        Fp8::quantize(x)
    }
    fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Self {
        Fp8::quantize_dyadic(sign, magnitude, exp2)
    }
    fn max_dyadic() -> (u32, i32) {
        if grid() == Fp8Grid::Ocp448 {
            return Fp8::max_dyadic_on(Fp8Grid::Ocp448);
        }
        let (_, m, k) = Fp8 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dyadic();
        (m, k)
    }
    /// THE format Design L's alphabet was built for. See the trait's doc.
    const LEAN_ALPHABET: Option<crate::committed_cast_lean::Alphabet> =
        Some(crate::committed_cast_lean::Alphabet::Fp8);
    fn table_bits() -> Option<u32> {
        Some(8) // sign(1) | exp(4) | mantissa(3): the full 256-value alphabet
    }
    fn to_bits(self) -> u32 {
        // TOTAL, and it MASKS to the same field widths `from_bits` does: see
        // the note on `Dyadic::to_bits`.
        ((self.sign as u32) << 7) | (((self.exp as u32) & 0xF) << 3) | (self.mantissa as u32 & 0x7)
    }
    fn from_bits(bits: u32) -> Self {
        Fp8 { sign: (bits >> 7) & 1 == 1, exp: ((bits >> 3) & 0xF) as u8, mantissa: (bits & 0x7) as u8 }
    }
}
