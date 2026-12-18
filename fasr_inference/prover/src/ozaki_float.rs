use crate::matmul::Matrix;
use crate::ozaki_grad::balanced_residue;
use ark_ff::PrimeField;
use rayon::prelude::*;

/// f32 accumulates integers exactly while the running sum stays `≤ 2^FP32_EXACT_INT_BITS`
/// (1 implicit + 23 stored significand bits).
pub const FP32_EXACT_INT_BITS: u32 = 24;

/// The float format the limbs live in: sets the largest integer digit that has
/// an EXACT image, hence the largest usable base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// bf16: 8 significand bits → integers `|d| ≤ 256` exact.
    Bf16,
    /// fp8-e4m3: 4 significand bits → integers `|d| ≤ 16` exact.
    Fp8E4m3,
}

impl Precision {
    /// Largest integer with an exact image in this format (`2^significand_bits`).
    pub fn exact_int_max(self) -> i64 {
        match self {
            Precision::Bf16 => 256,
            Precision::Fp8E4m3 => 16,
        }
    }

    /// Largest `base_bits` (`β = 2^b`) whose balanced digits (magnitude `≤ β/2`)
    /// all have an exact image: `β/2 ≤ exact_int_max` ⇒ `b ≤ log2(2·max)`.
    pub fn max_base_bits(self) -> u32 {
        // exact_int_max is a power of two; β/2 = 2^(b-1) ≤ 2^log2(max) ⇒ b ≤ log2(max)+1.
        (self.exact_int_max() as u64).trailing_zeros() + 1
    }
}

/// Largest contraction depth `K` for which MONOLITHIC f32 accumulation of
/// balanced base-`2^base_bits` digit products is guaranteed exact:
/// `K ≤ 2^24 / (β/2)² = 2^(26 - 2·base_bits)`. Returns 0 when even `K = 1` could
/// overflow (never, for sane bases). This is also the split-K block size.
pub fn max_exact_k(base_bits: u32) -> usize {
    let e = FP32_EXACT_INT_BITS as i64 - 2 * (base_bits as i64 - 1);
    if e <= 0 {
        0
    } else {
        1usize << e
    }
}

/// Balanced base-`2^base_bits` limb count for `max_abs`: smallest `L` with
/// `balanced_span(L) ≥ max_abs`. The binding limit is the POSITIVE tip
/// `(β/2 - 1)·(β^L - 1)/(β - 1)` (the most-positive digit is `β/2 - 1`), so a
/// value at the top of the range keys off `β/2 - 1`, not `β/2`.
pub fn limb_count(max_abs: u128, base_bits: u32) -> usize {
    if max_abs == 0 {
        return 1;
    }
    let mut l = 1usize;
    loop {
        if balanced_span(l, base_bits) >= max_abs as i128 {
            return l;
        }
        l += 1;
    }
}

/// `(β/2 - 1)·(β^l - 1)/(β - 1)` as i128: the largest magnitude a balanced
/// base-`β` `l`-digit number is guaranteed to represent for EITHER sign.
fn balanced_span(l: usize, base_bits: u32) -> i128 {
    let base: i128 = 1i128 << base_bits;
    let top_digit = base / 2 - 1; // most-positive digit
    let mut acc: i128 = 0;
    let mut pow: i128 = 1;
    for _ in 0..l {
        acc += top_digit * pow;
        pow = pow.saturating_mul(base);
    }
    acc
}

/// The `i`-th balanced base-`2^base_bits` digit of `x` (in `[-β/2, β/2)`).
fn nth_balanced_digit(mut x: i128, i: usize, base_bits: u32) -> i64 {
    let base: i128 = 1i128 << base_bits;
    let half = base / 2;
    for _ in 0..i {
        let mut d = x.rem_euclid(base);
        if d >= half {
            d -= base;
        }
        x = (x - d) / base;
    }
    let mut d = x.rem_euclid(base);
    if d >= half {
        d -= base;
    }
    d as i64
}

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

/// One operand decomposed into float limb planes (each digit as an `f32` holding
/// its exact integer image), plus the dyadic scale to divide back out.
struct FloatOperand {

    planes: Vec<Vec<f32>>,
    /// `2^-scale` factor to divide out after recombination (0 for the off-grid
    /// residue path).
    scale: u32,
    off_grid: bool,
}

impl FloatOperand {
    fn limbs(&self) -> usize {
        self.planes.len()
    }
}

/// Decompose an operand into float limb planes at `base_bits` under `prec`.
/// `scale = Some(s)` for an on-grid operand on a known `2^-s` grid (multiply by
/// `2^s` → small integer), `None` for an off-grid gradient (balanced residue).
/// Every digit is checked (debug) to have an exact image in `prec`.
fn decompose<F: PrimeField>(
    evals: &[F],
    scale: Option<u32>,
    base_bits: u32,
    prec: Precision,
) -> FloatOperand {
    assert!(
        base_bits <= prec.max_base_bits(),
        "base_bits {base_bits} exceeds {prec:?} exact-digit range (max {})",
        prec.max_base_bits()
    );
    let (ints, s, off_grid): (Vec<i128>, u32, bool) = match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            (evals.par_iter().map(|x| balanced_residue(&(*x * mul))).collect(), s, false)
        }
        None => (evals.par_iter().map(balanced_residue).collect(), 0, true),
    };
    let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let l = limb_count(max_abs, base_bits);
    let cap = prec.exact_int_max();
    let mut planes = vec![vec![0f32; ints.len()]; l];
    for (i, plane) in planes.iter_mut().enumerate() {
        plane.par_iter_mut().zip(ints.par_iter()).for_each(|(slot, &x)| {
            let d = nth_balanced_digit(x, i, base_bits);
            debug_assert!(d.abs() <= cap, "digit {d} exceeds {prec:?} exact range {cap}");
            *slot = d as f32;
        });
    }
    FloatOperand { planes, scale: s, off_grid }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatSliceReport {
    pub prec: Precision,
    pub base_bits: u32,
    pub l_a: usize,
    pub l_b: usize,
    pub a_off_grid: bool,
    pub b_off_grid: bool,
    /// Total float limb-pair GEMMs = `l_a · l_b`.
    pub limb_gemms: usize,
    /// Split-K block size used for exact f32 accumulation (`= max_exact_k`).
    pub block_k: usize,
    /// Whether the contraction depth exceeded `block_k` (⇒ blocking was needed
    /// for exact accumulation; monolithic f32 would have lost bits).
    pub needed_blocking: bool,

    pub max_block_partial: f64,
}

fn limb_gemm_f32_blocked(
    a: &[f32],
    b: &[f32],
    n_i: usize,
    n_k: usize,
    n_j: usize,
    block_k: usize,
) -> (Vec<i128>, f64) {
    assert!(block_k >= 1, "block_k must be >= 1");
    let rows: Vec<(Vec<i128>, f64)> = (0..n_i)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0i128; n_j];
            let mut max_partial = 0f64;
            let mut k0 = 0usize;
            while k0 < n_k {
                let k1 = (k0 + block_k).min(n_k);
                // f32 block accumulator per output column.
                let mut blk = vec![0f32; n_j];
                for k in k0..k1 {
                    let a_ik = a[k + i * n_k];
                    if a_ik == 0.0 {
                        continue;
                    }
                    for (j, r) in blk.iter_mut().enumerate() {
                        *r += a_ik * b[j + k * n_j];
                    }
                }
                for (j, &f) in blk.iter().enumerate() {
                    max_partial = max_partial.max((f as f64).abs());
                    // f is an exact integer (block kept the sum ≤ 2^24); lift to i128.
                    row[j] += f as i128;
                }
                k0 = k1;
            }
            (row, max_partial)
        })
        .collect();
    let max_partial = rows.iter().map(|(_, m)| *m).fold(0f64, f64::max);
    let mut p = vec![0i128; n_i * n_j];
    for (i, (row, _)) in rows.into_iter().enumerate() {
        p[i * n_j..(i + 1) * n_j].copy_from_slice(&row);
    }
    (p, max_partial)
}

/// Exact float-limb GEMM `C = A·B` (`a` is `n_i×n_k`, `b` is `n_k×n_j`,
/// contraction over `k`) via balanced base-`2^base_bits` limbs run on `prec`
/// float tensor cores (f32-accumulate, split-K blocked). Bit-identical to
/// `matmul_field` by the Z→F ring homomorphism (limb products recombine in the
/// field, the `2^-(s_a+s_b)` unscale is a field identity). `s_a`/`s_b` are the
/// known dyadic scales (`None` = off-grid gradient → balanced residue).
pub fn ozaki_float_gemm<F: PrimeField>(
    a: &Matrix<F>,
    s_a: Option<u32>,
    b: &Matrix<F>,
    s_b: Option<u32>,
    base_bits: u32,
    prec: Precision,
) -> (Matrix<F>, FloatSliceReport) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;

    let oa = decompose(&a.evals, s_a, base_bits, prec);
    let ob = decompose(&b.evals, s_b, base_bits, prec);
    let (l_a, l_b) = (oa.limbs(), ob.limbs());
    let block_k = max_exact_k(base_bits);
    assert!(block_k >= 1, "base_bits {base_bits} too wide for any exact f32 block");

    // C_field = Σ_{i,j} 2^(base_bits·(i+j)) · lift(A_i·B_j), then × 2^-(s_a+s_b).
    let plane = n_i * n_j;
    let mut c = vec![F::zero(); plane];
    let mut max_block_partial = 0f64;
    for i in 0..l_a {
        for j in 0..l_b {
            let (p, mp) =
                limb_gemm_f32_blocked(&oa.planes[i], &ob.planes[j], n_i, n_k, n_j, block_k);
            max_block_partial = max_block_partial.max(mp);
            let shift = crate::wide::pow2::<F>(base_bits as i32 * (i + j) as i32);
            c.par_iter_mut().zip(p.into_par_iter()).for_each(|(c_ij, p_ij)| {
                *c_ij += i128_to_field::<F>(p_ij) * shift;
            });
        }
    }
    let unscale = crate::wide::pow2::<F>(-((oa.scale + ob.scale) as i32));
    c.par_iter_mut().for_each(|c_ij| *c_ij *= unscale);

    let report = FloatSliceReport {
        prec,
        base_bits,
        l_a,
        l_b,
        a_off_grid: oa.off_grid,
        b_off_grid: ob.off_grid,
        limb_gemms: l_a * l_b,
        block_k,
        needed_blocking: n_k > block_k,
        max_block_partial,
    };
    (Matrix::new(c, a.n_row_vars, b.n_col_vars), report)
}
