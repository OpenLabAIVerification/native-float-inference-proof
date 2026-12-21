//! K1: ungated host model. It shares no code with the pin oracle:
//! field ops on `spec_gl` limbs, integers in plain loops. The
//! laptop test below compares model and pin; `tests/k1.rs` adds the device.

use crate::gpu1to1::model::k6 as k6m;
use crate::spec_gl::{self, S};

/// `MapOp` / `ZipOp` / `ScanKind` codes as in `k1.rs` (repr values).
pub fn map_b(op: u32, x: &[u64], c: u64) -> Vec<u64> {
    x.iter()
        .map(|&a| match op {
            0 => k6m::neg(a),
            1 => spec_gl::mul(a, a),
            2 => spec_gl::add(a, c),
            3 => spec_gl::sub(a, c),
            4 => spec_gl::mul(a, c),
            _ => spec_gl::sub(c, a),
        })
        .collect()
}

pub fn map_e(op: u32, x: &[S], c: S) -> Vec<S> {
    x.iter()
        .map(|&a| match op {
            0 => k6m::s_neg(a),
            1 => spec_gl::s_mul(a, a),
            2 => spec_gl::s_add(a, c),
            3 => spec_gl::s_sub(a, c),
            4 => spec_gl::s_mul(a, c),
            _ => spec_gl::s_sub(c, a),
        })
        .collect()
}

pub fn lift(x: &[u64]) -> Vec<S> {
    x.iter().map(|&a| spec_gl::base_s(a)).collect()
}

fn zip1_b(op: u32, a: u64, b: u64, c: u64) -> u64 {
    match op {
        0 => spec_gl::add(a, b),
        1 => spec_gl::sub(a, b),
        2 => spec_gl::mul(a, b),
        3 => spec_gl::add(spec_gl::mul(a, b), c),
        _ => spec_gl::add(a, spec_gl::mul(c, b)),
    }
}

fn zip1_e(op: u32, a: S, b: S, c: S) -> S {
    match op {
        0 => spec_gl::s_add(a, b),
        1 => spec_gl::s_sub(a, b),
        2 => spec_gl::s_mul(a, b),
        3 => spec_gl::s_add(spec_gl::s_mul(a, b), c),
        _ => spec_gl::s_add(a, spec_gl::s_mul(c, b)),
    }
}

pub fn zip_b(op: u32, a: &[u64], b: &[u64], c: u64) -> Vec<u64> {
    a.iter().zip(b).map(|(&x, &y)| zip1_b(op, x, y, c)).collect()
}

pub fn zip_e(op: u32, a: &[S], b: &[S], c: S) -> Vec<S> {
    a.iter().zip(b).map(|(&x, &y)| zip1_e(op, x, y, c)).collect()
}

pub fn zip_be(op: u32, a: &[u64], b: &[S], c: S) -> Vec<S> {
    a.iter().zip(b).map(|(&x, &y)| zip1_e(op, spec_gl::base_s(x), y, c)).collect()
}

/// Serial scan. kind: 0 sum incl, 1 sum excl, 2 product incl, 3 product excl.
pub fn scan_b(kind: u32, x: &[u64]) -> Vec<u64> {
    let (id, op): (u64, fn(u64, u64) -> u64) = if kind < 2 { (0, spec_gl::add) } else { (1, spec_gl::mul) };
    let mut acc = id;
    x.iter()
        .map(|&v| {
            let before = acc;
            acc = op(acc, v);
            if kind & 1 == 1 { before } else { acc }
        })
        .collect()
}

pub fn scan_e(kind: u32, x: &[S]) -> Vec<S> {
    let (id, op): (S, fn(S, S) -> S) =
        if kind < 2 { (spec_gl::ZERO, spec_gl::s_add) } else { (spec_gl::ONE, spec_gl::s_mul) };
    let mut acc = id;
    x.iter()
        .map(|&v| {
            let before = acc;
            acc = op(acc, v);
            if kind & 1 == 1 { before } else { acc }
        })
        .collect()
}

pub fn scan_u64(exclusive: bool, x: &[u64]) -> Vec<u64> {
    let mut acc = 0u64;
    x.iter()
        .map(|&v| {
            let before = acc;
            acc = acc.wrapping_add(v);
            if exclusive { before } else { acc }
        })
        .collect()
}

fn segs(off: &[u64], n: usize) -> Option<Vec<(usize, usize)>> {
    let mut v = Vec::new();
    for w in off.windows(2) {
        let (lo, hi) = (w[0] as usize, w[1] as usize);
        if hi < lo || hi > n {
            return None;
        }
        v.push((lo, hi));
    }
    Some(v)
}

pub fn seg_sum_b(x: &[u64], off: &[u64]) -> Option<Vec<u64>> {
    Some(segs(off, x.len())?.iter().map(|&(lo, hi)| x[lo..hi].iter().fold(0, |a, &v| spec_gl::add(a, v))).collect())
}

pub fn seg_sum_e(x: &[S], off: &[u64]) -> Option<Vec<S>> {
    Some(
        segs(off, x.len())?
            .iter()
            .map(|&(lo, hi)| x[lo..hi].iter().fold(spec_gl::ZERO, |a, &v| spec_gl::s_add(a, v)))
            .collect(),
    )
}

/// `None` on bad offsets or a row sum over `u64::MAX`.
pub fn seg_sum_u64_wide(x: &[u64], off: &[u64]) -> Option<Vec<u64>> {
    segs(off, x.len())?
        .iter()
        .map(|&(lo, hi)| {
            let mut d: u128 = 0;
            for &v in &x[lo..hi] {
                d += v as u128;
            }
            if d > u64::MAX as u128 { None } else { Some(d as u64) }
        })
        .collect()
}

pub fn sum_b(x: &[u64]) -> u64 {
    x.iter().fold(0, |a, &v| spec_gl::add(a, v))
}

pub fn sum_e(x: &[S]) -> S {
    x.iter().fold(spec_gl::ZERO, |a, &v| spec_gl::s_add(a, v))
}

pub fn gather<T: Copy>(src: &[T], idx: &[u32]) -> Option<Vec<T>> {
    idx.iter().map(|&i| src.get(i as usize).copied()).collect()
}

/// `None` on an index past `out` or a duplicate index.
pub fn scatter<T: Copy>(src: &[T], idx: &[u32], out: &mut [T]) -> Option<()> {
    let mut seen = vec![false; out.len()];
    for (&v, &i) in src.iter().zip(idx) {
        let i = i as usize;
        if i >= out.len() || seen[i] {
            return None;
        }
        seen[i] = true;
        out[i] = v;
    }
    Some(())
}

pub fn batch_inverse_b(x: &[u64], mask: Option<&[u8]>, z2z: bool) -> Option<Vec<u64>> {
    let mut v = Vec::with_capacity(x.len());
    for (i, &a) in x.iter().enumerate() {
        if mask.is_some_and(|m| m[i] == 0) {
            v.push(0);
        } else if a == 0 {
            if !z2z {
                return None;
            }
            v.push(0);
        } else {
            v.push(k6m::inv(a)?);
        }
    }
    Some(v)
}

pub fn batch_inverse_e(x: &[S], mask: Option<&[u8]>, z2z: bool) -> Option<Vec<S>> {
    let mut v = Vec::with_capacity(x.len());
    for (i, &a) in x.iter().enumerate() {
        if mask.is_some_and(|m| m[i] == 0) {
            v.push(spec_gl::ZERO);
        } else if a == spec_gl::ZERO {
            if !z2z {
                return None;
            }
            v.push(spec_gl::ZERO);
        } else {
            v.push(k6m::s_inv(a)?);
        }
    }
    Some(v)
}

/// `None` on a key `>= n_bins`.
pub fn histogram(keys: &[u32], n_bins: usize) -> Option<Vec<u64>> {
    let mut c = vec![0u64; n_bins];
    for &k in keys {
        *c.get_mut(k as usize)? += 1;
    }
    Some(c)
}

pub fn counts_to_field(c: &[u64]) -> Vec<u64> {
    c.iter().map(|&x| if x >= k6m::P { x - k6m::P } else { x }).collect()
}

/// Table index of each witness value, last table position wins; `None`
/// for a value in no position. The consumer's map, for the oracle check.
pub fn last_wins_keys(w: &[u64], table: &[u64]) -> Option<Vec<u32>> {
    let mut at = std::collections::HashMap::new();
    for (j, &t) in table.iter().enumerate() {
        at.insert(t, j as u32);
    }
    w.iter().map(|v| at.get(v).copied()).collect()
}

/// Lengths of the K1 cases.
pub const LENS: &[usize] = &[0, 1, 2, 3, 31, 32, 33, 1023, 1024, 1025, 2047, 2048, 2049, 8191, 8192, 8193];

/// Field values with the edges first, then a deterministic stream.
pub fn vals(n: usize, seed: u64) -> Vec<u64> {
    let e = k6m::base_edges();
    let mut v: Vec<u64> = e.into_iter().take(n).collect();
    v.extend(k6m::lcg(seed, n.saturating_sub(v.len())).map(|x| x % k6m::P));
    v
}

pub fn ext_vals(n: usize, seed: u64) -> Vec<S> {
    let a = vals(n, seed);
    let b = vals(n, seed ^ 0x55);
    // Coordinates above 1 repeat coordinate 1 (k = 2 values unchanged).
    a.iter().zip(b.iter().rev()).map(|(&x, &y)| std::array::from_fn(|i| if i == 0 { x } else { y })).collect()
}

/// Wide-exp shapes (pin `src/committed_wide_exp/tests.rs`): `(s_max, rho)`
/// built as the reveal path builds it; `big` puts residuals near the span top.
pub mod wexp {
    use zkml_reduction::committed_wide_exp::{rho_span_bits, WexpParams};
    use zkml_reduction::goldilocks::Goldilocks as B;
    use zkml_reduction::stark::wide_exp_ext::is_masked;
    use zkml_reduction::wide::fixed_point_to_field;
    use zkml_reduction::wide_exp::WideExpConfig;

    pub const CFG: WideExpConfig = WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 };

    pub fn params(nrv: usize, ncv: usize, mask: Option<usize>) -> WexpParams {
        WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask, n_dim_vars: 0, cfg: CFG }
    }

    pub fn witness(p: &WexpParams, seed: u64, big: bool) -> (Vec<B>, Vec<i64>) {
        let (rows, cols) = (p.rows(), p.cols());
        let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
        let mut r = super::k6m::lcg(seed, rows * cols * 2);
        let mut s_max = Vec::with_capacity(rows);
        let mut rho = vec![0i64; rows * cols];
        for row in 0..rows {
            let raw: Vec<i64> = (0..cols)
                .map(|c| {
                    let x = r.next().unwrap_or(1);
                    if big {
                        let d = ((1i64 << span) - 1 - (x % 8) as i64) * if c % 3 == 0 { -1 } else { 1 };
                        d / 2
                    } else {
                        (x % (1 << (p.cfg.frac_bits + 4))) as i64 - (1 << (p.cfg.frac_bits + 3))
                    }
                })
                .collect();
            let m = (0..cols).filter(|&c| !is_masked(p.mask, row, c)).map(|c| raw[c]).max().unwrap_or(0);
            s_max.push(fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), p.cfg.frac_bits));
            for c in 0..cols {
                rho[row * cols + c] = m - raw[c];
            }
        }
        (s_max, rho)
    }
}
