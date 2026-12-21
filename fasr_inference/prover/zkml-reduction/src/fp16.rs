//! IEEE half-precision FP16 (E5M10: 1 sign / 5 exponent / 10 mantissa,
//! bias 15) as a `Dyadic` format, so mixed-precision configs beyond FP8/BF16
//! (e.g. an FP16 activation stream, or FP16 matmul operands) are provable
//! through the same generic `cast`/`mixed` machinery. Like `Fp8`/`Bf16`, a
//! value is exactly `sign * mantissa_int * 2^k` (mantissa_int: 1024..=2047
//! normals, 0..=1023 subnormals) -- one small-integer field embedding plus a
//! power-of-two scale, no CRT.
//!
//! Simplified (matches `fp8`/`bf16`): no NaN/Inf reserved; `quantize` clamps
//! to +-65504. Round-to-nearest.

use crate::dyadic::Dyadic;
use ark_ff::PrimeField;

const BIAS: i32 = 15;
const MAX_EXP: u8 = 30; // 31 reserved (Inf/NaN) in real FP16; we clamp
const MAX_MANTISSA: u16 = 1023;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp16 {
    pub sign: bool,
    pub exp: u8,       // 0..=30
    pub mantissa: u16, // 0..=1023
}

impl Fp16 {
    pub const ZERO: Fp16 = Fp16 { sign: false, exp: 0, mantissa: 0 };

    pub fn dequantize(self) -> f64 {
        let (sign, m, k) = self.dyadic();
        let mag = (m as f64) * 2f64.powi(k);
        if sign { -mag } else { mag }
    }

    /// Round-to-nearest, clamped to the representable range.
    ///
    /// # Panics
    ///
    /// On NaN -- see [`crate::dyadic::nan_is_not_provable`]. Same shape as
    /// `Fp8::quantize`: without the guard NaN skipped both the saturation and
    /// the subnormal branch and came out as exactly 1.0.
    pub fn quantize(x: f64) -> Fp16 {
        crate::dyadic::nan_is_not_provable(x, "Fp16::quantize");
        if x == 0.0 {
            return Fp16::ZERO;
        }
        let sign = x < 0.0;
        let abs = x.abs();
        let max_value = Fp16 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dequantize();
        if abs >= max_value {
            return Fp16 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
        }
        let min_normal = 2f64.powi(1 - BIAS);
        if abs < min_normal {
            let scaled = abs / 2f64.powi(1 - BIAS) * 1024.0;
            let m = scaled.round();
            if m >= 1024.0 {
                return Fp16 { sign, exp: 1, mantissa: 0 };
            }
            return Fp16 { sign, exp: 0, mantissa: m as u16 };
        }
        let mut exp = (crate::dyadic::floor_log2_f64(abs) + BIAS).clamp(1, MAX_EXP as i32);
        let mut frac = abs / 2f64.powi(exp - BIAS);
        let mut mantissa = ((frac - 1.0) * 1024.0).round();
        if mantissa >= 1024.0 {
            exp += 1;
            if exp > MAX_EXP as i32 {

                return Fp16 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
            }
            frac = abs / 2f64.powi(exp - BIAS);
            mantissa = ((frac - 1.0) * 1024.0).round().clamp(0.0, MAX_MANTISSA as f64);
        }
        Fp16 { sign, exp: exp as u8, mantissa: mantissa as u16 }
    }

    /// Integer round-to-nearest quantization of `(-1)^sign * magnitude * 2^exp2`
    /// with NO floating point -- bit-identical to the f64 `quantize` over the
    /// cast domain (`magnitude < 2^53`), including the subnormal range and the
    /// subnormal/normal boundary promotion.
    pub fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Fp16 {
        let p = crate::dyadic::QParams {
            bias: BIAS,
            mant_bits: 10,
            max_exp: MAX_EXP as u32,
            max_mant_field: MAX_MANTISSA as u32,
            sat_mant: 2047, // (1024 + 1023) mantissa-int of the max value
            sat_k: 5,       // MAX_EXP - BIAS - 10
            has_subnormals: true,
            ftz_exp: None,
            ties_even: false,
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Fp16::ZERO,
            Some((exp, mantissa)) => Fp16 { sign, exp: exp as u8, mantissa: mantissa as u16 },
        }
    }

    pub fn to_field<F: PrimeField>(self) -> F {
        Dyadic::to_field(self)
    }
}

impl Dyadic for Fp16 {
    fn dyadic(self) -> (bool, u32, i32) {
        if self.exp == 0 {
            (self.sign, self.mantissa as u32, -BIAS - 9)
        } else {
            (self.sign, 1024 + self.mantissa as u32, self.exp as i32 - BIAS - 10)
        }
    }
    fn quantize(x: f64) -> Self {
        Fp16::quantize(x)
    }
    fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Self {
        Fp16::quantize_dyadic(sign, magnitude, exp2)
    }
    fn max_dyadic() -> (u32, i32) {
        let (_, m, k) = Fp16 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dyadic();
        (m, k)
    }
    fn table_bits() -> Option<u32> {
        Some(16) // sign(1) | exp(5) | mantissa(10): the IEEE fp16 bit layout
    }
    fn to_bits(self) -> u32 {
        // TOTAL, and it MASKS to the same field widths `from_bits` does: see
        // the note on `Dyadic::to_bits`.
        ((self.sign as u32) << 15) | (((self.exp as u32) & 0x1F) << 10) | (self.mantissa as u32 & 0x3FF)
    }
    fn from_bits(bits: u32) -> Self {
        Fp16 { sign: (bits >> 15) & 1 == 1, exp: ((bits >> 10) & 0x1F) as u8, mantissa: (bits & 0x3FF) as u16 }
    }
}
