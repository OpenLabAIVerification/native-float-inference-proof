//! IEEE single-precision FP32 (E8M23, bias 127) as a `Dyadic` format -- for
//! mixed-precision configs that use FP32 as the high-precision accumulator /
//! stream (e.g. FP16-or-FP8 matmul operands with an FP32 residual stream).
//! A value is exactly `sign * mantissa_int * 2^k` (mantissa_int a 24-bit
//! integer for normals), embedding into the field with one scaling.
//!
//! `quantize` uses the hardware `f64 -> f32` round-to-nearest-even and reads
//! the IEEE bits, so it is exactly IEEE FP32. Inf/NaN clamp to +-FP32_MAX.
//! NOTE: FP32's alphabet is 2^32, too large for the exhaustive nonlinearity
//! lookup tables -- FP32 is intended as a matmul/accumulator/residual format;
//! nonlinearities would run in a tabulatable format (FP8/BF16/FP16).

use crate::dyadic::Dyadic;
use ark_ff::PrimeField;

const BIAS: i32 = 127;
const MAX_EXP: u32 = 254; // 255 = Inf/NaN; clamp
const MAX_MANTISSA: u32 = (1 << 23) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp32 {
    pub sign: bool,
    pub exp: u32,      // 0..=254
    pub mantissa: u32, // 0..=2^23-1
}

impl Fp32 {
    pub const ZERO: Fp32 = Fp32 { sign: false, exp: 0, mantissa: 0 };

    pub fn dequantize(self) -> f64 {
        let (sign, m, k) = self.dyadic();
        let mag = (m as f64) * 2f64.powi(k);
        if sign { -mag } else { mag }
    }

    /// # Panics
    ///
    /// On NaN -- see [`crate::dyadic::nan_is_not_provable`]. Without the guard
    /// NaN took the `!is_finite()` branch and saturated to max-normal: a
    /// different silent-wrong value from the Fp8/Bf16/Fp16 `1.0`, equally wrong.
    pub fn quantize(x: f64) -> Fp32 {
        crate::dyadic::nan_is_not_provable(x, "Fp32::quantize");
        let f = x as f32;
        if !f.is_finite() {
            let sign = f.is_sign_negative();
            return Fp32 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
        }
        let bits = f.to_bits();
        Fp32 { sign: (bits >> 31) & 1 == 1, exp: (bits >> 23) & 0xFF, mantissa: bits & MAX_MANTISSA }
    }

    pub fn to_field<F: PrimeField>(self) -> F {
        Dyadic::to_field(self)
    }
}

impl Dyadic for Fp32 {
    fn dyadic(self) -> (bool, u32, i32) {
        if self.exp == 0 {
            (self.sign, self.mantissa, -BIAS - 22) // subnormal: m * 2^(1-127-23)
        } else {
            (self.sign, (1 << 23) + self.mantissa, self.exp as i32 - BIAS - 23)
        }
    }
    fn quantize(x: f64) -> Self {
        Fp32::quantize(x)
    }
    fn max_dyadic() -> (u32, i32) {
        let (_, m, k) = Fp32 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dyadic();
        (m, k)
    }
}
