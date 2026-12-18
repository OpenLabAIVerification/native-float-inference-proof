//! A1b deltas: host model of `wide_exp_ext::block_witness`.
//! No code shared with the pin oracle: the field decode is `x * 2^frac mod p`
//! on canonical `u64` limbs, with `2^frac` built by doubling. Each check of the
//! pin (`score_deltas` capacity, `smax_ok`, `rhos_in_budget`) is an `Err`;
//! the pin panics on each. Release semantics: `<<` and `-` wrap.

use crate::gpu1to1::core::B;
use crate::wide_exp::WideExpConfig;
use ark_ff::PrimeField;

/// The Goldilocks modulus.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `CAUSAL_MASK_MAGNITUDE_LOG2` (zr `stark/layer_ext.rs`).
pub const MASK_LOG2: u32 = 26;
/// `MAX_DELTA_BITS` and `MAX_SMAX_BITS` (zr `stark/wide_exp_ext.rs`).
pub const MAX_DELTA: u32 = 62;
pub const MAX_SMAX: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Shape,
    DigitCap,
    Smax,
    Budget,
}

pub fn canon(x: B) -> u64 {
    x.into_bigint().0[0]
}

fn add_p(a: u64, b: u64) -> u64 {
    let s = a as u128 + b as u128;
    (s % P as u128) as u64
}

pub fn mul_p(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

/// `2^k mod p` by `k` doublings.
pub fn pow2_doubling(k: u32) -> u64 {
    (0..k).fold(1u64, |x, _| add_p(x, x))
}

/// The centred integer of a canonical `y`: positive iff `y <= (p-1)/2`.
pub fn centred(y: u64) -> i128 {
    if y <= (P - 1) / 2 { y as i128 } else { -((P - y) as i128) }
}

/// The public causal mask of `zr::is_masked`.
pub fn masked(mask: Option<usize>, r: usize, c: usize) -> bool {
    matches!(mask, Some(lo) if c > lo + r)
}

/// `(1 << 26) << frac`, wrapping as the release pin does.
pub fn mask_term(frac: u32) -> i64 {
    (1i64 << MASK_LOG2).wrapping_shl(frac)
}

/// The rho budget: `1 << min(num_digits * digit_bits, 62)`.
pub fn cap(cfg: &WideExpConfig) -> i64 {
    1i64 << cfg.num_digits.saturating_mul(cfg.digit_bits).min(MAX_DELTA)
}

/// The digit capacity check of `score_deltas` (`num_digits * digit_bits`).
pub fn digit_ok(delta: u64, cfg: &WideExpConfig) -> bool {
    let w = cfg.num_digits.wrapping_mul(cfg.digit_bits);
    w >= 64 || delta < (1u64 << w)
}

/// `rhos_in_budget` at one position.
pub fn rho_ok(v: i64, is_masked: bool, cap: i64) -> bool {
    if is_masked { v > -cap && v < cap } else { v >= 0 && v < cap }
}

/// `(row max as an integer at frac_bits, rho)`, or the check the pin panics on.
pub fn deltas_model(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    cfg: &WideExpConfig,
) -> Result<(Vec<i128>, Vec<i64>), Why> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if scaled.len() != rows * cols {
        return Err(Why::Shape);
    }
    let p2 = pow2_doubling(cfg.frac_bits);
    let (mt, cap) = (mask_term(cfg.frac_bits), cap(cfg));
    let mut smax = Vec::with_capacity(rows);
    let mut rho = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let ints: Vec<i128> = scaled[r * cols..(r + 1) * cols].iter().map(|&s| centred(mul_p(canon(s), p2))).collect();
        let m = ints.iter().copied().max().ok_or(Why::Shape)?;
        for (c, &v) in ints.iter().enumerate() {
            let delta = (m - v) as u64;
            if !digit_ok(delta, cfg) {
                return Err(Why::DigitCap);
            }
            let is_m = masked(mask, r, c);
            let x = (delta as i64).wrapping_sub(if is_m { mt } else { 0 });
            if !rho_ok(x, is_m, cap) {
                return Err(Why::Budget);
            }
            rho.push(x);
        }
        if m.unsigned_abs() >= 1u128 << MAX_SMAX {
            return Err(Why::Smax);
        }
        smax.push(m);
    }
    Ok((smax, rho))
}
