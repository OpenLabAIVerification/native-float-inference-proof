use crate::goldilocks::Goldilocks;
use crate::matmul::Matrix;
use crate::ozaki_grad::{balanced_limb_count_exact, balanced_residue};
use ark_ff::Zero;
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// The `i`-th balanced base-256 digit of `x` (digit in `[-128, 127]`), computed
/// without materializing lower limbs. Exact: `x == Σ_i out_i · 256^i`.
fn nth_balanced_limb(mut x: i128, i: usize) -> i8 {
    for _ in 0..i {
        let mut d = x.rem_euclid(256);
        if d >= 128 {
            d -= 256;
        }
        x = (x - d) / 256;
    }
    let mut d = x.rem_euclid(256);
    if d >= 128 {
        d -= 256;
    }
    d as i8
}

fn i128_to_field(v: i128) -> B {
    if v >= 0 {
        B::from(v as u128)
    } else {
        -B::from(v.unsigned_abs())
    }
}

/// Split a flat integer slice into `l` balanced base-256 digit planes (each the
/// same length as the input, little-endian across planes; planes never alias).
fn split_planes(ints: &[i128], l: usize) -> Vec<Vec<i8>> {
    let mut planes = vec![vec![0i8; ints.len()]; l];
    for (i, plane) in planes.iter_mut().enumerate() {
        plane
            .par_iter_mut()
            .zip(ints.par_iter())
            .for_each(|(slot, &x)| *slot = nth_balanced_limb(x, i));
    }
    planes
}

/// One BASE operand decomposed into int8 limb planes for the Ozaki recombination.
///
/// `scale` is the `2^-scale` factor to divide back out after recombination;
/// `off_grid` records whether the operand declined the small-int grid (the
/// full-width path: the ext-challenge case).
pub struct BaseOperand {
    planes: Vec<Vec<i8>>,
    scale: u32,
    off_grid: bool,
}

impl BaseOperand {
    /// Balanced int8-limb count (the "slices" for this operand).
    pub fn limbs(&self) -> usize {
        self.planes.len()
    }
    /// Whether this operand used the full-width balanced-residue path.
    pub fn off_grid(&self) -> bool {
        self.off_grid
    }
}

pub fn decompose_base(evals: &[B], scale: Option<u32>) -> BaseOperand {
    match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<B>(s as i32);
            let ints: Vec<i128> = evals.par_iter().map(|x| balanced_residue(&(*x * mul))).collect();
            let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            BaseOperand { planes: split_planes(&ints, l), scale: s, off_grid: false }
        }
        None => {
            let res: Vec<i128> = evals.par_iter().map(balanced_residue).collect();
            let max_abs = res.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            BaseOperand { planes: split_planes(&res, l), scale: 0, off_grid: true }
        }
    }
}

fn limb_gemm_cpu(a: &[i8], b: &[i8], n_i: usize, n_k: usize, n_j: usize) -> (Vec<i32>, i64) {
    let rows: Vec<(Vec<i32>, i64)> = (0..n_i)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0i64; n_j];
            for k in 0..n_k {
                let a_ik = a[k + i * n_k] as i64;
                if a_ik == 0 {
                    continue;
                }
                for (j, r) in row.iter_mut().enumerate() {
                    *r += a_ik * b[j + k * n_j] as i64;
                }
            }
            let local_max = row.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let out: Vec<i32> = row
                .into_iter()
                .map(|v| {
                    debug_assert!(
                        v >= i32::MIN as i64 && v <= i32::MAX as i64,
                        "limb-pair accumulation {v} overflows int32 tensor-core output"
                    );
                    v as i32
                })
                .collect();
            (out, local_max as i64)
        })
        .collect();
    let max_abs = rows.iter().map(|(_, m)| *m).max().unwrap_or(0);
    let mut p = vec![0i32; n_i * n_j];
    for (i, (row, _)) in rows.into_iter().enumerate() {
        p[i * n_j..(i + 1) * n_j].copy_from_slice(&row);
    }
    (p, max_abs)
}

/// Cost / soundness witness for one Ozaki field contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSliceReport {
    /// int8 limbs the `a` operand decomposed into.
    pub l_a: usize,
    /// int8 limbs the `b` operand decomposed into.
    pub l_b: usize,
    /// `a` used the off-grid (full-width) path (the ext-challenge case).
    pub a_off_grid: bool,
    /// `b` used the off-grid (full-width) path.
    pub b_off_grid: bool,
    /// Total `int8×int8→int32` limb-pair GEMMs = `l_a · l_b`.
    pub limb_gemms: usize,
    /// Largest `|accumulator|` over all limb GEMMs (int32-sufficiency witness).
    pub max_abs_accum: i64,
    /// Accumulator bit-width actually needed: `ceil(log2(max_abs_accum))+1`.
    pub accum_bits: u32,
}

/// Core: exact int8-limb base contraction `C = A·B` from pre-decomposed operands.
/// `a` = `n_i×n_k`, `b` = `n_k×n_j`, contraction over `k`. Returns the field
/// matrix (row-major, `n_i×n_j`) and the report. Bit-identical to the field GEMM.
fn contract(oa: &BaseOperand, ob: &BaseOperand, n_i: usize, n_k: usize, n_j: usize) -> (Vec<B>, FieldSliceReport) {
    let (l_a, l_b) = (oa.limbs(), ob.limbs());
    let mut c = vec![B::zero(); n_i * n_j];
    let mut max_abs_accum = 0i64;
    for i in 0..l_a {
        for j in 0..l_b {
            let (p, m) = limb_gemm_cpu(&oa.planes[i], &ob.planes[j], n_i, n_k, n_j);
            max_abs_accum = max_abs_accum.max(m);
            let shift = crate::wide::pow2::<B>(8 * (i + j) as i32);
            c.par_iter_mut().zip(p.into_par_iter()).for_each(|(c_ij, p_ij)| {
                *c_ij += i128_to_field(p_ij as i128) * shift;
            });
        }
    }
    let unscale = crate::wide::pow2::<B>(-((oa.scale + ob.scale) as i32));
    c.par_iter_mut().for_each(|c_ij| *c_ij *= unscale);
    let accum_bits = if max_abs_accum == 0 { 0 } else { (64 - (max_abs_accum as u64).leading_zeros()) + 1 };
    let report = FieldSliceReport {
        l_a,
        l_b,
        a_off_grid: oa.off_grid,
        b_off_grid: ob.off_grid,
        limb_gemms: l_a * l_b,
        max_abs_accum,
        accum_bits,
    };
    (c, report)
}

/// (a) Exact int8-limb BASE×BASE GEMM `C = A·B` (`a` is `n_i×n_k`, `b` is
/// `n_k×n_j`, contraction over `k`), with each operand's KNOWN dyadic scale
/// supplied (`Some(s)` on-grid, `None` off-grid/full-width). Bit-identical to
/// `crate::matmul::matmul_field` over Goldilocks.
///
/// This is the primitive both the eq-weighted operand build and the restriction
/// GEMV reduce to (the latter runs it twice, once per GF(p²) component).
pub fn base_gemm_scaled(
    a: &Matrix<B>,
    s_a: Option<u32>,
    b: &Matrix<B>,
    s_b: Option<u32>,
) -> (Matrix<B>, FieldSliceReport) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;
    let oa = decompose_base(&a.evals, s_a);
    let ob = decompose_base(&b.evals, s_b);
    let (c, report) = contract(&oa, &ob, n_i, n_k, n_j);
    (Matrix::new(c, a.n_row_vars, b.n_col_vars), report)
}

/// Cost / soundness witness for one Ozaki base-matrix × GF(p²)-vector restriction
/// (the base×ext GEMV shape). The restriction is TWO base×base contractions (one
/// per GF(p²) component of the eq vector), so the honest limb-GEMM total is the
/// sum of both components' `eq_limbs · base_limbs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestrictSliceReport {

    pub eq_c0_limbs: usize,

    pub eq_c1_limbs: usize,
    /// int8 limbs the BASE matrix decomposed into (on-grid witness → few).
    pub base_limbs: usize,
    /// Total `int8×int8→int32` limb-pair GEMMs across both components:
    /// `(eq_c0_limbs + eq_c1_limbs) · base_limbs`.
    pub limb_gemms: usize,
    /// Largest `|accumulator|` over all limb GEMMs (int32-sufficiency witness).
    pub max_abs_accum: i64,
    /// Accumulator bit-width actually needed.
    pub accum_bits: u32,
}

pub fn restrict_base_by_ext_ozaki(
    m: &[B],
    eq: &[E],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    s_m: Option<u32>,
) -> (Vec<E>, RestrictSliceReport) {
    assert_eq!(m.len(), rows * cols, "matrix shape");
    assert_eq!(eq.len(), if collapse_rows { rows } else { cols }, "eq length");

    // Split the GF(p²) eq-vector into its two base components.
    let eq_c0: Vec<B> = eq.iter().map(|e| e.c0).collect();
    let eq_c1: Vec<B> = eq.iter().map(|e| e.c1).collect();

    // Decompose once: eq components are full-width (None); base matrix at its
    // known dyadic scale.
    let oe0 = decompose_base(&eq_c0, None);
    let oe1 = decompose_base(&eq_c1, None);
    let om = decompose_base(m, s_m);

    // Arrange the contraction dims so `contract` computes the requested GEMV.
    //  collapse_rows: eq (1×rows) · M (rows×cols) → 1×cols.
    //  else:          M (rows×cols) · eq (cols×1) → rows×1.
    let (out_c0, r0, out_c1, r1) = if collapse_rows {
        let (c0, r0) = contract(&oe0, &om, 1, rows, cols);
        let (c1, r1) = contract(&oe1, &om, 1, rows, cols);
        (c0, r0, c1, r1)
    } else {
        let (c0, r0) = contract(&om, &oe0, rows, cols, 1);
        let (c1, r1) = contract(&om, &oe1, rows, cols, 1);
        (c0, r0, c1, r1)
    };

    let out: Vec<E> = out_c0.into_iter().zip(out_c1).map(|(a, b)| E::new(a, b)).collect();
    let max_abs_accum = r0.max_abs_accum.max(r1.max_abs_accum);
    let accum_bits = if max_abs_accum == 0 { 0 } else { (64 - (max_abs_accum as u64).leading_zeros()) + 1 };
    let report = RestrictSliceReport {
        eq_c0_limbs: oe0.limbs(),
        eq_c1_limbs: oe1.limbs(),
        base_limbs: om.limbs(),
        limb_gemms: r0.limb_gemms + r1.limb_gemms,
        max_abs_accum,
        accum_bits,
    };
    (out, report)
}

/// (b, GEMM regime) Restrict ONE base matrix by MANY GF(p²) eq-vectors at once ,
/// the `eval_base_at_ext_multi` / batched-operand shape. Stacking the `P` eq
/// vectors turns the per-vector rank-deficient GEMV into a genuine base×base GEMM
/// (contraction axis shared, `N = P`), and the base matrix is decomposed ONCE and
/// reused across all `P` points. This is the ONLY regime where Ozaki-ing the
/// crypto GEMM can pay off on tensor cores (a single restriction is a GEMV that
/// leaves tensor cores idle: see the module verdict). Bit-identical to calling
/// [`restrict_base_by_ext_ozaki`] `P` times.
///
/// Returns `out[q]` = the restriction of `m` by `eqs[q]` (each `len` = `cols` for
/// `collapse_rows`, else `rows`), plus one shared report.
pub fn restrict_base_by_ext_multi_ozaki(
    m: &[B],
    eqs: &[Vec<E>],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    s_m: Option<u32>,
) -> (Vec<Vec<E>>, RestrictSliceReport) {
    assert_eq!(m.len(), rows * cols, "matrix shape");
    assert!(!eqs.is_empty(), "at least one eq-vector");
    let eq_len = if collapse_rows { rows } else { cols };
    for e in eqs {
        assert_eq!(e.len(), eq_len, "all eq-vectors share the collapse arity");
    }
    let p = eqs.len();
    let out_len = if collapse_rows { cols } else { rows };

    // Decompose the base matrix ONCE (the reused operand). eq components are
    // full-width; stack all P into a base×base GEMM shape.
    let om = decompose_base(m, s_m);

    let (out_c0, r0, out_c1, r1) = if collapse_rows {
        // eq_stack (P×rows) · M (rows×cols) → P×cols.
        let c0_stack: Vec<B> = eqs.iter().flat_map(|e| e.iter().map(|x| x.c0)).collect();
        let c1_stack: Vec<B> = eqs.iter().flat_map(|e| e.iter().map(|x| x.c1)).collect();
        let oe0 = decompose_base(&c0_stack, None);
        let oe1 = decompose_base(&c1_stack, None);
        let (c0, r0) = contract(&oe0, &om, p, rows, cols);
        let (c1, r1) = contract(&oe1, &om, p, rows, cols);
        (c0, r0, c1, r1)
    } else {

        let mut c0_bmat = vec![B::zero(); cols * p];
        let mut c1_bmat = vec![B::zero(); cols * p];
        for (q, e) in eqs.iter().enumerate() {
            for (c, x) in e.iter().enumerate() {
                c0_bmat[c * p + q] = x.c0;
                c1_bmat[c * p + q] = x.c1;
            }
        }
        let oe0 = decompose_base(&c0_bmat, None);
        let oe1 = decompose_base(&c1_bmat, None);
        let (c0, r0) = contract(&om, &oe0, rows, cols, p);
        let (c1, r1) = contract(&om, &oe1, rows, cols, p);
        (c0, r0, c1, r1)
    };

    // Un-stack: out[q][o]. Row-major layout is (P × out_len) when collapse_rows
    // (index q*out_len+o) and (out_len × P) otherwise (index o*p+q).
    let out: Vec<Vec<E>> = (0..p)
        .map(|q| {
            (0..out_len)
                .map(|o| {
                    let idx = if collapse_rows { q * out_len + o } else { o * p + q };
                    E::new(out_c0[idx], out_c1[idx])
                })
                .collect()
        })
        .collect();

    let max_abs_accum = r0.max_abs_accum.max(r1.max_abs_accum);
    let accum_bits = if max_abs_accum == 0 { 0 } else { (64 - (max_abs_accum as u64).leading_zeros()) + 1 };
    // The eq operand is 'a' when collapse_rows, else 'b'.
    let (eq_c0_limbs, eq_c1_limbs) =
        if collapse_rows { (r0.l_a, r1.l_a) } else { (r0.l_b, r1.l_b) };
    let report = RestrictSliceReport {
        eq_c0_limbs,
        eq_c1_limbs,
        base_limbs: om.limbs(),
        limb_gemms: r0.limb_gemms + r1.limb_gemms,
        max_abs_accum,
        accum_bits,
    };
    (out, report)
}
