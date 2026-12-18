use crate::dyadic::Dyadic;
use ark_ff::PrimeField;

const BIAS: i32 = 127;
const MAX_EXP: u8 = 254; // 255 reserved (Inf/NaN) in real bf16; we clamp instead
const MAX_MANTISSA: u8 = 127;

pub const FTZ_EXP: i32 = -14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16 {
    pub sign: bool,
    pub exp: u8,      // 0..=254
    pub mantissa: u8, // 0..=127
}

impl Bf16 {
    pub const ZERO: Bf16 = Bf16 { sign: false, exp: 0, mantissa: 0 };

    pub fn dequantize(self) -> f64 {
        let (sign, mantissa_int, k) = self.dyadic();
        let magnitude = (mantissa_int as f64) * 2f64.powi(k);
        if sign { -magnitude } else { magnitude }
    }

    /// Round-to-nearest-even? No -- round half away from zero via f64::round,
    /// which matches the reference cross-check; ties are below BF16-vs-f64
    /// resolution for our values. Clamped to the representable range, and
    /// flushed to zero below 2^FTZ_EXP (see FTZ_EXP for why).
    ///
    /// # Panics
    ///
    /// On NaN. See [`crate::dyadic::nan_is_not_provable`] for the policy and why
    /// it is a hard error rather than a sentinel.
    pub fn quantize(x: f64) -> Bf16 {
        crate::dyadic::nan_is_not_provable(x, "Bf16::quantize");
        let sign = x < 0.0;
        let abs = x.abs();
        if abs < 2f64.powi(FTZ_EXP) {
            return Bf16::ZERO;
        }

        let max_value = Bf16 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dequantize();
        if abs >= max_value {
            return Bf16 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
        }

        let mut exp = (crate::dyadic::floor_log2_f64(abs) + BIAS).clamp(1, MAX_EXP as i32);
        let mut frac = abs / 2f64.powi(exp - BIAS); // ~[1,2)
        let mut mantissa = ((frac - 1.0) * 128.0).round();
        if mantissa >= 128.0 {
            exp += 1;
            if exp > MAX_EXP as i32 {

                return Bf16 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
            }
            frac = abs / 2f64.powi(exp - BIAS);
            mantissa = ((frac - 1.0) * 128.0).round().clamp(0.0, MAX_MANTISSA as f64);
        }
        Bf16 { sign, exp: exp as u8, mantissa: mantissa as u8 }
    }

    /// Integer round-to-nearest quantization of `(-1)^sign * magnitude * 2^exp2`
    /// with NO floating point -- bit-identical to the f64 `quantize` over the
    /// cast domain (`magnitude < 2^53`), including the flush-to-zero floor.
    pub fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Bf16 {
        let p = crate::dyadic::QParams {
            bias: BIAS,
            mant_bits: 7,
            max_exp: MAX_EXP as u32,
            max_mant_field: MAX_MANTISSA as u32,
            sat_mant: 255, // (128 + 127) mantissa-int of the max value
            sat_k: 120,    // MAX_EXP - BIAS - 7
            has_subnormals: false,
            ftz_exp: Some(FTZ_EXP),
            ties_even: false,
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Bf16::ZERO,
            Some((exp, mantissa)) => Bf16 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    pub fn to_field<F: PrimeField>(self) -> F {
        Dyadic::to_field(self)
    }

    /// Re-applies the stream's flush-to-zero policy to a raw imported
    /// value (checkpoint loaders build `Bf16` straight from bit patterns,
    /// bypassing `quantize`). Post-flush, every nonzero value is a normal
    /// with k >= FTZ_EXP - 7.
    pub fn ftz(self) -> Bf16 {
        // Integer form of |value| < 2^FTZ_EXP (exact; subnormals and zero too).
        if (self.exp as i32) < FTZ_EXP + BIAS {
            Bf16::ZERO
        } else {
            self
        }
    }
}

impl Dyadic for Bf16 {
    fn dyadic(self) -> (bool, u32, i32) {
        if self.exp == 0 && self.mantissa == 0 {
            // Zero's exponent is a free choice (m = 0), but it sets the
            // cast argument's half-ulp acceptance window around zero:
            // k = FTZ_EXP + 1 makes "|wide| <= 2^FTZ_EXP rounds to zero"
            // verify, matching quantize's flush-to-zero policy.
            (self.sign, 0, FTZ_EXP + 1)
        } else if self.exp == 0 {
            (self.sign, self.mantissa as u32, -BIAS - 6)
        } else {
            (self.sign, 128 + self.mantissa as u32, self.exp as i32 - BIAS - 7)
        }
    }
    /// The bf16 grid at the site's frac, FTZ floor included: see
    /// `committed_cast_lean::Alphabet::Bf16`. `FTZ_EXP` is what makes it finite:
    /// every nonzero target has `k >= FTZ_EXP - 7`, so the alphabet at frac `f`
    /// is the integers with at most 8 significant bits and `|a| >= 2^(f-14)`.
    const LEAN_ALPHABET: Option<crate::committed_cast_lean::Alphabet> =
        Some(crate::committed_cast_lean::Alphabet::Bf16);
    fn quantize(x: f64) -> Self {
        Bf16::quantize(x)
    }
    fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Self {
        Bf16::quantize_dyadic(sign, magnitude, exp2)
    }
    fn max_dyadic() -> (u32, i32) {
        let (_, m, k) = Bf16 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dyadic();
        (m, k)
    }
    fn table_bits() -> Option<u32> {
        Some(16) // sign(1) | exp(8) | mantissa(7): the raw bf16 bit layout
    }
    fn to_bits(self) -> u32 {
        // TOTAL, and it MASKS to the same field widths `from_bits` does: see
        // the note on `Dyadic::to_bits`.
        ((self.sign as u32) << 15) | ((self.exp as u32) << 7) | (self.mantissa as u32 & 0x7F)
    }
    fn from_bits(bits: u32) -> Self {
        Bf16 { sign: (bits >> 15) & 1 == 1, exp: ((bits >> 7) & 0xFF) as u8, mantissa: (bits & 0x7F) as u8 }
    }
}
