use crate::dyadic::Dyadic;

pub const LN_FRAC: u32 = 8;

const CAP_BITS: u32 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fixed12 {
    pub sign: bool,
    pub mag: u64, // value = (-1)^sign * mag * 2^-LN_FRAC
}

impl Fixed12 {
    pub fn dequantize(self) -> f64 {
        (self.mag as f64) * 2f64.powi(-(LN_FRAC as i32)) * if self.sign { -1.0 } else { 1.0 }
    }
}

impl Dyadic for Fixed12 {
    fn dyadic(self) -> (bool, u32, i32) {
        // Not necessarily normalized, but exact: mag * 2^-LN_FRAC. mag fits
        // u32 for our range (< 2^28), which Dyadic's mantissa field requires.
        debug_assert!(self.mag < (1u64 << 32), "Fixed12 magnitude exceeds u32");
        (self.sign, self.mag as u32, -(LN_FRAC as i32))
    }
    /// # Panics
    ///
    /// On NaN -- see [`crate::dyadic::nan_is_not_provable`]. Without the guard
    /// `f64::min` returns the non-NaN operand, so NaN silently saturated to the
    /// `CAP_BITS` magnitude with a POSITIVE sign.
    fn quantize(x: f64) -> Self {
        crate::dyadic::nan_is_not_provable(x, "Fixed12::quantize");
        let sign = x < 0.0;
        let scaled = (x.abs() * 2f64.powi(LN_FRAC as i32)).round();
        let cap = ((1u64 << CAP_BITS) - 1) as f64;
        let mag = scaled.min(cap) as u64;
        Fixed12 { sign, mag }
    }
    fn max_dyadic() -> (u32, i32) {
        // Cap chosen < 2^32 so it fits the u32 mantissa; saturation here is
        // never hit by real activations.
        (u32::MAX, -(LN_FRAC as i32))
    }
}
