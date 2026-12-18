use crate::committed_wide_exp::{
    hi_bits, rho_span_bits, smax_columns, TabExp, WexpParams, WexpWitness, N_COLS,
};

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `zkml-reduction/src/stark/wide_exp_ext.rs:102`, the bound `smax_columns` uses.
pub const MAX_SMAX_BITS: u32 = 60;

pub const MAX_HIB: u32 = 26;

/// `d_err` bit: a residual outside the derived span (`:2658-2660`).
pub const ERR_SPAN: u32 = 1;
/// `d_err` bit: a row with no causal zero (`:2680`).
pub const ERR_NO_ZERO: u32 = 2;

pub fn canon(v: u64) -> u64 {
    if v >= P { v - P } else { v }
}

pub fn mulmod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

pub fn powmod(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    a = canon(a);
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, a);
        }
        a = mulmod(a, a);
        e >>= 1;
    }
    r
}

/// `inv[k] = k^(p-2)` for `k` in `0..=2^hib`; `inv[0] = 0` (the `C_HINV` rule).
pub fn inv_table(hib: u32) -> Vec<u64> {
    (0..=(1u64 << hib)).map(|k| if k == 0 { 0 } else { powmod(k, P - 2) }).collect()
}

/// The kernel's scalars, derived from `WexpParams` and `TabExp` on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
    pub has_mask: bool,
    pub row_lo: usize,
    /// `2^rho_span_bits`, added at a masked position.
    pub off: u64,
    pub live_bits: u32,
    pub hib: u32,
}

/// Why the host model (and the pin) refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Lengths, `hi_bits`, the bit budget, the table length, or `smax_columns`.
    Params,
    /// `d_err` bits of the row kernel.
    Kernel(u32),
    /// A row sum over `u64::MAX` (`:2681`).
    RowSum,
}

/// The host prechecks of the twin: `None` exactly where it refuses before any
/// device call. The pin refuses on all but `hib > MAX_HIB` (a twin skip).
pub fn shape(p: &WexpParams, tab: &TabExp, s_max_len: usize, rho_len: usize) -> Option<Shape> {
    let (rows, cols) = (p.rows(), p.cols());
    if s_max_len != rows || rows.checked_mul(cols)? != rho_len {
        return None;
    }
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    if tab.live_bits + hib > MAX_SMAX_BITS || hib > MAX_HIB {
        return None;
    }
    if tab.t.len() != 1usize << tab.live_bits {
        return None;
    }
    let off = u64::try_from(p.off()).ok()?;
    Some(Shape {
        rows,
        cols,
        has_mask: p.mask.is_some(),
        row_lo: p.mask.unwrap_or(0),
        off,
        live_bits: tab.live_bits,
        hib,
    })
}

/// The 7 columns (`C_LO .. C_ATT`), `mm`, and the raw `e`, canonical `u64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowOut {
    pub cols: Vec<Vec<u64>>,
    pub mm: Vec<u64>,
    pub e_raw: Vec<u64>,
}

pub fn row_kernel(sh: &Shape, rho: &[i64], t: &[u64], inv: &[u64]) -> (RowOut, u32) {
    let n = sh.rows * sh.cols;
    let mut o = RowOut { cols: vec![vec![0u64; n]; N_COLS], mm: vec![0u64; n], e_raw: vec![0u64; n] };
    let mut err = 0u32;
    let lim: i128 = 1i128 << (sh.live_bits + sh.hib);
    let live_mask = (1u64 << sh.live_bits) - 1;
    for r in 0..sh.rows {
        let mut first: Option<usize> = None;
        for c in 0..sh.cols {
            let i = r * sh.cols + c;
            let m = sh.has_mask && c > sh.row_lo + r;
            let mut u = rho[i] as i128 + if m { sh.off as i128 } else { 0 };
            if u < 0 || u >= lim {
                err |= ERR_SPAN;
                u = 0;
            }
            let u = u as u64;
            let (lo, hi) = (u & live_mask, u >> sh.live_bits);
            let t0 = t[lo as usize];
            let zm = hi == 0 && !m;
            let e = if zm { t0 } else { 0 };
            let hm = hi + u64::from(m);
            o.cols[0][i] = lo;
            o.cols[1][i] = hi;
            o.cols[2][i] = canon(t0);
            o.cols[3][i] = u64::from(zm);
            o.cols[4][i] = inv[hm as usize];
            o.cols[5][i] = canon(e);
            o.mm[i] = u64::from(m);
            o.e_raw[i] = e;
            if !m && rho[i] == 0 && first.is_none() {
                first = Some(c);
            }
        }
        match first {
            None => err |= ERR_NO_ZERO,
            Some(f) => o.cols[6][r * sh.cols + f] = 1,
        }
    }
    (o, err)
}

/// `k1::seg_sum_u64_wide`: a `u128` sum per segment, refused over `u64::MAX`.
pub fn seg_sum_u64_wide(x: &[u64], offsets: &[u64]) -> Result<Vec<u64>, Refusal> {
    offsets
        .windows(2)
        .map(|w| {
            let s: u128 = x[w[0] as usize..w[1] as usize].iter().map(|&v| v as u128).sum();
            u64::try_from(s).map_err(|_| Refusal::RowSum)
        })
        .collect()
}

/// `0, cols, 2 cols, .., rows * cols`.
pub fn row_offsets(rows: usize, cols: usize) -> Vec<u64> {
    (0..=rows).map(|r| (r * cols) as u64).collect()
}

/// The whole model, as raw `u64` (the device bytes) plus `denom`.
pub fn model_u64(sh: &Shape, rho: &[i64], t: &[u64]) -> Result<(RowOut, Vec<u64>), Refusal> {
    let inv = inv_table(sh.hib);
    let (o, err) = row_kernel(sh, rho, t, &inv);
    if err != 0 {
        return Err(Refusal::Kernel(err));
    }
    let denom = seg_sum_u64_wide(&o.e_raw, &row_offsets(sh.rows, sh.cols))?;
    Ok((o, denom))
}

fn to_b(v: &[u64]) -> Vec<crate::gpu1to1::core::B> {
    v.iter().map(|&x| crate::spec_gl::from_u64(x)).collect()
}

/// The model as a `WexpWitness`, or the refusal.
pub fn model_build_witness(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[crate::gpu1to1::core::B],
    rho: &[i64],
) -> Result<WexpWitness, Refusal> {
    let sh = shape(p, tab, s_max.len(), rho.len()).ok_or(Refusal::Params)?;
    let sm = smax_columns(p, tab, s_max).ok_or(Refusal::Params)?;
    let (o, denom) = model_u64(&sh, rho, &tab.t)?;
    Ok(WexpWitness { cols: o.cols.iter().map(|c| to_b(c)).collect(), mm: to_b(&o.mm), sm, denom })
}
