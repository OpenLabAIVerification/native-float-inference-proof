//! GKR-style matmul argument: proves a claimed evaluation of C = A*B at a
//! random point reduces (via sumcheck over the contraction dimension) to
//! two PCS-opened evaluations of the *committed* A and B matrices, without
//! the verifier ever seeing A, B, or C in full.
//!
//! Matrix convention (shared with `pcs.rs`): evaluations are stored
//! row-major, `index = col + row * num_cols`, i.e. column variables occupy
//! the low-order (first) bits and row variables the high-order (later)
//! bits of a `DenseMultilinearExtension` point -- so `A`'s columns and
//! `B`'s rows are both the contraction dimension `k`.

use crate::pcs::{self, eq_evals, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, SumcheckError, SumcheckProof};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;
use ark_poly::{DenseMultilinearExtension, MultilinearExtension};
use rayon::prelude::*;

pub use zkml_reduction::matmul::Matrix;

/// Plain (unproven) matrix multiply, used by the prover to compute the
/// witness and by tests as an independent source of truth.
///
/// Fast path: quantized-grid entries (FP8/BF16/wide dyadic) are small
/// signed integers embedded in the field, so C can be computed entirely
/// in i128 -- one Montgomery reduction per input entry (O(n^2)) and one
/// conversion per output entry, instead of a Montgomery mul per inner-
/// loop step (O(n^3)). Falls back to the field path whenever any entry
/// is not a small integer or the accumulator bound could overflow.
pub fn matmul<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("matmul.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("matmul.b", b.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&b.evals));
    }

    crate::profile::timed("witness.gemm", || {
        if crate::sumcheck_ext::resident_enabled() {
            if let Some(c) = crate::ozaki_int8::ozaki_int8_gemm_resident(a, b) {
                return c;
            }
        }

        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, b.n_col_vars)
        {
            return crate::ozaki_int8::ozaki_int8_gemm(a, b);
        }
        matmul_int(a, b).unwrap_or_else(|| matmul_field(a, b))
    })
}

pub fn matmul_t<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("matmul_t.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("matmul_t.b", b.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&b.evals));
    }
    // CHOKEPOINT (full-GPU-resident witness): as in `matmul`, but b is (out × k),
    // so transpose to (k × out) before the resident Ozaki GEMM. Byte-identical
    // default build (resident off / non-cuda → `None`).
    // (Ozaki/resident branches inside the timer: see `matmul`.)
    crate::profile::timed("witness.gemm", || {
        if crate::sumcheck_ext::resident_enabled() {
            let b_t = crate::transpose::transpose_evals(&b.evals, b.n_row_vars, b.n_col_vars);
            if let Some(c) =
                crate::ozaki_int8::ozaki_int8_gemm_resident(a, &Matrix::new(b_t, b.n_col_vars, b.n_row_vars))
            {
                return c;
            }
        }
        // HEAD GATE (see `ozaki_int8::head_gated`); output is n_i × n_out.
        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, b.n_row_vars)
        {
            // b is (out × k); transpose to (k × out) then run the int8-limb GEMM.
            let b_t = crate::transpose::transpose_evals(&b.evals, b.n_row_vars, b.n_col_vars);
            return crate::ozaki_int8::ozaki_int8_gemm(a, &Matrix::new(b_t, b.n_col_vars, b.n_row_vars));
        }
        matmul_t_inner(a, b)
    })
}
fn matmul_t_inner<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_col_vars, b.n_col_vars, "contraction dimension mismatch (b is out × k)");
    let fallback = |a: &Matrix<F>, b: &Matrix<F>| {
        let b_t = crate::transpose::transpose_evals(&b.evals, b.n_row_vars, b.n_col_vars);
        matmul_field(a, &Matrix::new(b_t, b.n_col_vars, b.n_row_vars))
    };
    let (n_i, n_k, n_f) = (1usize << a.n_row_vars, 1usize << a.n_col_vars, 1usize << b.n_row_vars);
    let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) else {
        return fallback(a, b);
    };
    let Some((b_int, b_max, s_b)) = to_small_ints(&b.evals) else {
        return fallback(a, b);
    };
    // Overflow guard: |sum| <= max|A| * max|B| * n_k < 2^126.
    if (a_max as u128)
        .checked_mul(b_max as u128)
        .and_then(|p| p.checked_mul(n_k as u128))
        .filter(|&bound| bound < (1u128 << 126))
        .is_none()
    {
        return fallback(a, b);
    }
    let unscale = crate::wide::pow2::<F>(-((s_a + s_b) as i32));
    let evals: Vec<F> = (0..n_i * n_f)
        .into_par_iter()
        .map(|idx| {
            let (i, f) = (idx / n_f, idx % n_f);
            let a_row = &a_int[i * n_k..(i + 1) * n_k];
            let b_row = &b_int[f * n_k..(f + 1) * n_k];
            let mut acc = 0i128;
            for (av, bv) in a_row.iter().zip(b_row.iter()) {
                acc += (*av as i128) * (*bv as i128);
            }
            i128_to_field::<F>(acc) * unscale
        })
        .collect();
    Matrix::new(evals, a.n_row_vars, b.n_row_vars)
}

/// Field-domain witness matmul. Parallel over output rows: each row of C
/// depends only on one row of A and all of B.
pub fn matmul_field<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    // Opt-in (ZKML_OZAKI_GRAD): route the off-grid field GEMM -- where the
    // backward gradient matmuls land -- through the balanced-residue int8-limb
    // path (GPU tensor cores under ZKML_OZAKI_GPU + a CUDA feature). Bit-
    // identical to the field GEMM below by the Z->F ring homomorphism. Guarded
    // on a <=64-bit field so wide-field callers (bn254) never take this path.
    // CHOKEPOINT (full-GPU-resident witness): the off-grid backward gradient GEMM
    // (balanced-residue int8 limbs) run resident: int8 GEMM + recombine on
    // device, planes never leave: under ZKML_GPU_RESIDENT + cuda_kernels. Guarded
    // ≤64-bit (Goldilocks; the device recombine is Goldilocks-only). Drop-in
    // returns host (Stage-2 validation). Byte-identical default build (resident
    // off / non-cuda → `None`). Placed before the `grad_route` opt-in so the
    // resident path wins when both are enabled.
    if F::MODULUS_BIT_SIZE <= 64 && crate::sumcheck_ext::resident_enabled() {
        if let Some(c) = crate::ozaki_grad::gemm_resident(a, b) {
            return c;
        }
    }
    if F::MODULUS_BIT_SIZE <= 64 && crate::ozaki_grad::grad_route_enabled() {
        return crate::ozaki_grad::ozaki_grad_gemm(a, b);
    }
    crate::backend::ensure_parallel_pool();
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;

    let (ib, jb) = crate::backend::gemm_blocks(n_i, n_j);
    let mut c_evals = vec![F::zero(); n_i * n_j];
    c_evals.par_chunks_mut(ib * n_j).enumerate().for_each(|(blk, c_blk)| {
        let i0 = blk * ib;
        let rows = c_blk.len() / n_j;
        for j0 in (0..n_j).step_by(jb) {
            let jw = jb.min(n_j - j0);
            for k in 0..n_k {
                let b_row = &b.evals[k * n_j + j0..k * n_j + j0 + jw];
                for i in 0..rows {
                    let a_ik = a.evals[k + (i0 + i) * n_k];
                    if a_ik.is_zero() {
                        continue;
                    }
                    let c_row = &mut c_blk[i * n_j + j0..i * n_j + j0 + jw];
                    for (r, bv) in c_row.iter_mut().zip(b_row) {
                        *r += a_ik * *bv;
                    }
                }
            }
        }
    });
    Matrix::new(c_evals, a.n_row_vars, b.n_col_vars)
}

/// Interpret a field element as a small signed integer: `x` itself or
/// `-x` must fit in 62 bits (both checked via the canonical bigint, i.e.
/// after Montgomery reduction). Values not near 0 or p decline.
fn as_small_int<F: PrimeField>(x: &F) -> Option<i64> {
    fn fits_62(limbs: &[u64]) -> Option<i64> {
        if limbs[0] < (1u64 << 62) && limbs[1..].iter().all(|&l| l == 0) {
            Some(limbs[0] as i64)
        } else {
            None
        }
    }
    if let Some(v) = fits_62(x.into_bigint().as_ref()) {
        return Some(v);
    }
    fits_62((-*x).into_bigint().as_ref()).map(|v| -v)
}

fn fp8_int_table() -> [i64; 256] {
    use crate::dyadic::Dyadic;
    let mut table = [0i64; 256];
    for (b, slot) in table.iter_mut().enumerate() {
        let (sign, m, k) = <crate::fp8::Fp8 as Dyadic>::from_bits(b as u32).dyadic();
        debug_assert!(k >= -9, "FP8 exponent below the 2^-9 grid");
        let v = (m as i64) << (k + 9);
        *slot = if sign { -v } else { v };
    }
    table
}

pub fn matmul_fp8_weight_witness<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_k_vars: usize,
    n_out_vars: usize,
) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("fp8w.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("fp8w.w", w_fp8.len(), crate::ozaki_int8::ozaki_int8_limbs_fp8(w_fp8));
    }
    // CHOKEPOINT (full-GPU-resident witness): materialize the fp8 weight to field
    // (k × out) and run the resident Ozaki GEMM. Byte-identical default build
    // (resident off / non-cuda → `None`).
    // (Ozaki/resident branches inside the timer: see `matmul`.)
    crate::profile::timed("witness.gemm", || {
        if crate::sumcheck_ext::resident_enabled() {
            let w_evals: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
            if let Some(c) =
                crate::ozaki_int8::ozaki_int8_gemm_resident(a, &Matrix::new(w_evals, n_k_vars, n_out_vars))
            {
                return c;
            }
        }
        // HEAD GATE (see `ozaki_int8::head_gated`); output is n_i × out.
        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, n_out_vars)
        {
            // Materialize the fp8 weight to field (k × out) and run the int8-limb
            // GEMM. Bit-identical to the fp8-byte fast path (all exact integers).
            let w_evals: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
            return crate::ozaki_int8::ozaki_int8_gemm(a, &Matrix::new(w_evals, n_k_vars, n_out_vars));
        }
        matmul_fp8_weight_witness_inner(a, w_fp8, n_k_vars, n_out_vars)
    })
}
fn matmul_fp8_weight_witness_inner<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_k_vars: usize,
    n_out_vars: usize,
) -> Matrix<F> {
    use rayon::prelude::*;
    let (k_dim, out_dim) = (1usize << n_k_vars, 1usize << n_out_vars);
    assert_eq!(a.n_col_vars, n_k_vars, "contraction dim mismatch");
    assert_eq!(w_fp8.len(), k_dim * out_dim);

    let table = fp8_int_table();

    if a.n_row_vars == 0 {
        let w_max = 480i64 << 9;
        if let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) {
            if (a_max as u128) * (w_max as u128) * (k_dim as u128) < (1u128 << 62) {
                if let Some(acc) = crate::backend::try_matmul_gemv_i64(w_fp8, k_dim, out_dim, &a_int, &table) {
                    let unscale: F = crate::wide::pow2(-((s_a + 9) as i32));
                    let evals: Vec<F> = acc
                        .par_iter()
                        .map(|&x| {
                            let mag = F::from(x.unsigned_abs()) * unscale;
                            if x < 0 { -mag } else { mag }
                        })
                        .collect();
                    return Matrix::new(evals, a.n_row_vars, n_out_vars);
                }
            }
        }
        // Fallback: the resident-weight field fold (still GPU, still
        // exact) -- the same sum_k a[k]*Fp8_field(w[k,j]) in the field.
        let p_evals = crate::backend::row_combine_dyadic(w_fp8, k_dim, out_dim, &a.evals);
        return Matrix::new(p_evals, a.n_row_vars, n_out_vars);
    }

    use crate::dyadic::Dyadic;
    let w_bytes: Vec<u8> = w_fp8.iter().map(|q| q.to_bits() as u8).collect();

    let fallback = |a: &Matrix<F>| {
        let w_evals: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
        matmul(a, &Matrix::new(w_evals, n_k_vars, n_out_vars))
    };
    let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) else {
        return fallback(a);
    };
    // Overflow guard: |sum| <= k_dim * a_max * w_max < 2^126.
    let w_max = 480i64 << 9;
    if (a_max as u128) * (w_max as u128) * (k_dim as u128) >= (1u128 << 126) {
        return fallback(a);
    }

    let rows = 1usize << a.n_row_vars;
    let unscale: F = crate::wide::pow2(-((s_a + 9) as i32));
    let evals: Vec<F> = (0..rows * out_dim)
        .into_par_iter()
        .map(|idx| {
            let (i, j) = (idx / out_dim, idx % out_dim);
            let a_row = &a_int[i * k_dim..(i + 1) * k_dim];
            let mut acc = 0i128;
            for (k, &av) in a_row.iter().enumerate() {
                if av != 0 {
                    acc += (av as i128) * (table[w_bytes[k * out_dim + j] as usize] as i128);
                }
            }
            let mag = F::from(acc.unsigned_abs()) * unscale;
            if acc < 0 { -mag } else { mag }
        })
        .collect();
    Matrix::new(evals, a.n_row_vars, n_out_vars)
}

pub fn matmul_fp8_weight_t_witness<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_out_vars: usize,
    n_k_vars: usize,
) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("fp8w_t.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("fp8w_t.w", w_fp8.len(), crate::ozaki_int8::ozaki_int8_limbs_fp8(w_fp8));
    }
    // (Ozaki branch inside the timer: see `matmul`.)
    crate::profile::timed("witness.gemm", || {
        // HEAD GATE (see `ozaki_int8::head_gated`); output is n_i × out.
        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, n_out_vars)
        {
            // W is (out × k) fp8; materialize + transpose to (k × out), then the
            // int8-limb GEMM. Bit-identical to the fp8-byte transposed fast path.
            let w_field: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
            let w_t = crate::transpose::transpose_evals(&w_field, n_out_vars, n_k_vars);
            return crate::ozaki_int8::ozaki_int8_gemm(a, &Matrix::new(w_t, n_k_vars, n_out_vars));
        }
        matmul_fp8_weight_t_witness_inner(a, w_fp8, n_out_vars, n_k_vars)
    })
}
fn matmul_fp8_weight_t_witness_inner<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_out_vars: usize,
    n_k_vars: usize,
) -> Matrix<F> {
    use crate::dyadic::Dyadic;
    let (k_dim, out_dim) = (1usize << n_k_vars, 1usize << n_out_vars);
    assert_eq!(a.n_col_vars, n_k_vars, "contraction dim mismatch");
    assert_eq!(w_fp8.len(), k_dim * out_dim);

    let fallback = |a: &Matrix<F>| {
        let w_field: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
        let w_t = crate::transpose::transpose_evals(&w_field, n_out_vars, n_k_vars);
        matmul(a, &Matrix::new(w_t, n_k_vars, n_out_vars))
    };
    let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) else {
        return fallback(a);
    };
    // Overflow guard: |sum| <= k_dim * a_max * w_max < 2^126.
    let w_max = 480i64 << 9;
    if (a_max as u128) * (w_max as u128) * (k_dim as u128) >= (1u128 << 126) {
        return fallback(a);
    }
    let table = fp8_int_table();
    let w_bytes: Vec<u8> = w_fp8.iter().map(|q| q.to_bits() as u8).collect();
    let rows = 1usize << a.n_row_vars;
    let unscale: F = crate::wide::pow2(-((s_a + 9) as i32));
    let evals: Vec<F> = (0..rows * out_dim)
        .into_par_iter()
        .map(|idx| {
            let (i, f) = (idx / out_dim, idx % out_dim);
            let a_row = &a_int[i * k_dim..(i + 1) * k_dim];
            let w_row = &w_bytes[f * k_dim..(f + 1) * k_dim];
            let mut acc = 0i128;
            for (av, wb) in a_row.iter().zip(w_row.iter()) {
                acc += (*av as i128) * (table[*wb as usize] as i128);
            }
            let mag = F::from(acc.unsigned_abs()) * unscale;
            if acc < 0 { -mag } else { mag }
        })
        .collect();
    Matrix::new(evals, a.n_row_vars, n_out_vars)
}

pub(crate) fn to_small_ints<F: PrimeField>(evals: &[F]) -> Option<(Vec<i64>, u64, u32)> {

    const MAX_S: u32 = 120;
    let n = evals.len();
    let stride = (n / 16).max(1);
    let mut probes: Vec<F> = (0..n)
        .step_by(stride)
        .filter_map(|i| evals[i..].iter().find(|x| !x.is_zero()))
        .copied()
        .collect();

    let best_scale = |probes: &[F]| -> Option<u32> {
        let mut ys: Vec<F> = probes.to_vec();
        let mut best: Option<(u64, u32)> = None;
        for s in 0..=MAX_S {
            let mut m = 0u64;
            let fits = ys.iter().all(|y| match as_small_int(y) {
                Some(v) => {
                    m = m.max(v.unsigned_abs());
                    true
                }
                None => false,
            });
            if fits && best.is_none_or(|(bm, _)| m < bm) {
                best = Some((m, s));
            }
            ys.iter_mut().for_each(|y| {
                y.double_in_place();
            });
        }
        best.map(|(_, s)| s)
    };
    // First s >= lo at which ALL probes fit -- the pre-refinement rule, kept as
    // the RETRY driver (see below).
    let consensus = |probes: &[F], lo: u32| -> Option<u32> {
        let base = F::from(2u64).pow([lo as u64]);
        let mut ys: Vec<F> = probes.iter().map(|x| *x * base).collect();
        for s in lo..=MAX_S {
            if ys.iter().all(|y| as_small_int(y).is_some()) {
                return Some(s);
            }
            ys.iter_mut().for_each(|y| {
                y.double_in_place();
            });
        }
        None
    };
    let mut s = best_scale(&probes)?;
    let mut refining = true;
    let mut ints = loop {
        let scale = F::from(2u64).pow([s as u64]);
        let res: Result<Vec<i64>, F> = evals
            .par_iter()
            .map(|x| {
                let y = *x * scale;
                as_small_int(&y).ok_or(*x)
            })
            .collect();
        match res {
            Ok(ints) => break ints,
            Err(deep) => {
                probes.push(deep);

                s = if refining {
                    refining = false;
                    consensus(&probes, 0)?
                } else {
                    consensus(&probes, s + 1)?
                };
            }
        }
    };
    // Common power-of-two factor from overshooting the grid: shift it
    // out so the accumulator bound sees the tightest integers.
    let t = ints
        .par_iter()
        .filter(|v| **v != 0)
        .map(|v| v.trailing_zeros())
        .min()
        .unwrap_or(0)
        .min(s);
    if t > 0 {
        ints.par_iter_mut().for_each(|v| *v >>= t);
    }
    let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    Some((ints, max_abs, s - t))
}

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

pub fn matmul_int<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Option<Matrix<F>> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let (b_int, b_max, s_b) = to_small_ints(&b.evals)?;
    matmul_int_pre(a, &b_int, b_max, s_b, b.n_col_vars)
}

pub fn matmul_int_pre<F: PrimeField>(
    a: &Matrix<F>,
    b_int: &[i64],
    b_max: u64,
    s_b: u32,
    b_col_vars: usize,
) -> Option<Matrix<F>> {
    crate::backend::ensure_parallel_pool();
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b_col_vars;
    assert_eq!(b_int.len(), n_k * n_j, "matmul_int_pre: b shape");
    let (a_int, a_max, s_a) = to_small_ints(&a.evals)?;
    // Worst-case |accumulator| <= max|A| * max|B| * n_k; demand two spare
    // bits below i128::MAX so every intermediate sum stays representable.
    (a_max as u128)
        .checked_mul(b_max as u128)
        .and_then(|p| p.checked_mul(n_k as u128))
        .filter(|&bound| bound < (1u128 << 126))?;
    // C_int = (A*2^s_a)(B*2^s_b) = C * 2^(s_a+s_b): fold the un-scaling
    // into the per-output field conversion.
    let unscale = crate::wide::pow2::<F>(-((s_a + s_b) as i32));
    // Cache-blocked, same shape as `matmul_field` (see the note there). The i128
    // accumulators live in a per-task `ib × jb` tile rather than a full-size
    // buffer, so the temporary stays a few KiB instead of 2× the output.
    let (ib, jb0) = crate::backend::gemm_blocks(n_i, n_j);

    let threads = rayon::current_num_threads().max(1);
    let column_parallel = ib == 1 && n_i < threads;
    let jb = if column_parallel {
        jb0.min(n_j.div_ceil(threads.div_ceil(n_i))).max(1)
    } else {
        jb0
    };
    // One panel's accumulation: `rows × jw` of C, row-major, into `tile`.
    // ONE spelling for both schedules: the thing that must not fork is this.
    let acc = |tile: &mut [i128], i0: usize, rows: usize, j0: usize, jw: usize| {
        for k in 0..n_k {
            let b_row = &b_int[k * n_j + j0..k * n_j + j0 + jw];
            for i in 0..rows {
                let a_ik = a_int[k + (i0 + i) * n_k] as i128;
                if a_ik == 0 {
                    continue;
                }
                for (r, bv) in tile[i * jw..(i + 1) * jw].iter_mut().zip(b_row) {
                    *r += a_ik * *bv as i128;
                }
            }
        }
    };
    let mut c_evals = vec![F::zero(); n_i * n_j];
    if column_parallel {
        // `ib == 1`, so a row chunk IS one row and its panels are contiguous.
        c_evals.par_chunks_mut(n_j).enumerate().for_each(|(i0, c_row)| {
            c_row.par_chunks_mut(jb).enumerate().for_each(|(p, c_panel)| {
                let (j0, jw) = (p * jb, c_panel.len());
                let mut tile = vec![0i128; jw];
                acc(&mut tile, i0, 1, j0, jw);
                for (d, &v) in c_panel.iter_mut().zip(&tile) {
                    *d = i128_to_field::<F>(v) * unscale;
                }
            });
        });
    } else {
        c_evals.par_chunks_mut(ib * n_j).enumerate().for_each(|(blk, c_blk)| {
            let i0 = blk * ib;
            let rows = c_blk.len() / n_j;
            let mut tile = vec![0i128; rows * jb];
            for j0 in (0..n_j).step_by(jb) {
                let jw = jb.min(n_j - j0);
                tile[..rows * jw].fill(0);
                acc(&mut tile[..rows * jw], i0, rows, j0, jw);
                for i in 0..rows {
                    let dst = &mut c_blk[i * n_j + j0..i * n_j + j0 + jw];
                    for (d, &v) in dst.iter_mut().zip(&tile[i * jw..(i + 1) * jw]) {
                        *d = i128_to_field::<F>(v) * unscale;
                    }
                }
            }
        });
    }
    Some(Matrix::new(c_evals, a.n_row_vars, b_col_vars))
}

/// Fix the first `low_point.len()` (low-order) variables of an evaluation
/// vector. Same restriction as `DenseMultilinearExtension::fix_variables`
/// but computed as one parallel eq-weighted contraction per output entry:
/// ark-poly's version clones the full vector and folds it sequentially,
/// which at weight-matrix scale (2^28 entries for a 2048x131072
/// unembedding) is seconds of single-threaded work per matmul proof.
fn fix_low_vars<F: PrimeField>(evals: &[F], n_high: usize, low_point: &[F]) -> Vec<F> {
    let low_len = 1usize << low_point.len();
    let weights = eq_evals(low_point);
    let n_out = 1usize << n_high;
    let combine = |k: usize| {
        let row = &evals[k * low_len..(k + 1) * low_len];
        let mut acc = F::zero();
        for (v, w) in row.iter().zip(weights.iter()) {
            acc += *w * v;
        }
        acc
    };

    if n_out >= crate::backend::par_min() {
        (0..n_out).into_par_iter().map(combine).collect()
    } else {
        (0..n_out).map(combine).collect()
    }
}

/// Fix the last `high_point.len()` (high-order) variables of an evaluation
/// vector, returning the evaluations of the resulting lower-arity
/// polynomial. Complements `DenseMultilinearExtension::fix_variables`,
/// which only fixes the first (low-order) variables.
fn fix_high_vars<F: PrimeField>(evals: &[F], n_low: usize, high_point: &[F]) -> Vec<F> {
    let low_len = 1usize << n_low;
    let weights = eq_evals(high_point);
    // Each output entry is an independent weighted sum down its column.
    // Serial below the threshold (decode M=1 => empty high_point => copy;
    // rayon dispatch dominates). Bit-identical.
    let combine = |j: usize| {
        let mut acc = F::zero();
        for (h, w) in weights.iter().enumerate() {
            acc += *w * evals[h * low_len + j];
        }
        acc
    };
    if low_len >= crate::backend::par_min() {
        (0..low_len).into_par_iter().map(combine).collect()
    } else {
        (0..low_len).map(combine).collect()
    }
}

#[derive(Clone, Debug)]
pub struct MatmulProof<F: PrimeField> {
    pub sumcheck_proof: SumcheckProof<F>,
    pub c_eval: F,
    pub c_eval_proof: EvalProof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
    pub a_eval_proof: EvalProof<F>,
    pub b_eval_proof: EvalProof<F>,
}

/// The B (weight) side of the argument: field evaluations, or packed FP8
/// bits served through the dyadic backend (GPU-expanded restriction and
/// opening for large matrices; results are bit-identical, so the proof
/// and transcript do not depend on which representation the prover held).
enum WeightSide<'a, F: PrimeField> {
    Field(&'a Matrix<F>),
    Fp8 { bits: &'a [crate::fp8::Fp8], n_row_vars: usize, n_col_vars: usize },
}

impl<F: PrimeField> WeightSide<'_, F> {
    fn n_row_vars(&self) -> usize {
        match self {
            WeightSide::Field(m) => m.n_row_vars,
            WeightSide::Fp8 { n_row_vars, .. } => *n_row_vars,
        }
    }
    fn n_col_vars(&self) -> usize {
        match self {
            WeightSide::Field(m) => m.n_col_vars,
            WeightSide::Fp8 { n_col_vars, .. } => *n_col_vars,
        }
    }
    /// g(k) = B(r_j, k): fix B's col (low) vars to r_j.
    fn restrict_cols(&self, r_j: &[F]) -> Vec<F> {
        match self {
            WeightSide::Field(m) => fix_low_vars(&m.evals, m.n_row_vars, r_j),
            WeightSide::Fp8 { bits, n_row_vars, n_col_vars } => {
                crate::backend::col_combine_dyadic(bits, 1usize << n_row_vars, 1usize << n_col_vars, &eq_evals(r_j))
            }
        }
    }
    fn open(&self, point: &[F]) -> (F, EvalProof<F>) {
        match self {
            WeightSide::Field(m) => pcs::open(&m.evals, m.n_row_vars, m.n_col_vars, point),
            WeightSide::Fp8 { bits, n_row_vars, n_col_vars } => {
                pcs::open_dyadic(bits, *n_row_vars, *n_col_vars, point)
            }
        }
    }
}

/// Absorbs A, B, C's commitments into the transcript (binding the
/// challenge to everything the prover could otherwise adaptively choose),
/// then draws the random evaluation point for C and proves C = A*B
/// against all three *committed* matrices.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (Vec<F>, Vec<F>, MatmulProof<F>) {
    prove_inner(a, WeightSide::Field(b), c, a_commitment, b_commitment, c_commitment, transcript)
}

/// `prove` with the weight matrix held as packed FP8 bits instead of
/// field evaluations: its two full-matrix passes (the r_j restriction and
/// the PCS opening) run through the dyadic backend, GPU-served for large
/// weights, without ever materializing the field matrix.
#[allow(clippy::too_many_arguments)]
pub fn prove_fp8_weight<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b_bits: &[crate::fp8::Fp8],
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (Vec<F>, Vec<F>, MatmulProof<F>) {
    assert_eq!(b_bits.len(), 1usize << (b_n_row_vars + b_n_col_vars));
    prove_inner(
        a,
        WeightSide::Fp8 { bits: b_bits, n_row_vars: b_n_row_vars, n_col_vars: b_n_col_vars },
        c,
        a_commitment,
        b_commitment,
        c_commitment,
        transcript,
    )
}

fn prove_inner<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: WeightSide<'_, F>,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (Vec<F>, Vec<F>, MatmulProof<F>) {
    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let r_j: Vec<F> = (0..b.n_col_vars()).map(|_| transcript.challenge_field_element()).collect();
    let r_i: Vec<F> = (0..a.n_row_vars).map(|_| transcript.challenge_field_element()).collect();

    // f(k) = A(k, r_i): fix A's row (high) vars to r_i, leave col (k) vars free.
    let f_evals = crate::profile::timed("mm.restrict_a", || fix_high_vars(&a.evals, a.n_col_vars, &r_i));
    let f_mle = DenseMultilinearExtension::from_evaluations_vec(a.n_col_vars, f_evals);

    // g(k) = B(r_j, k): fix B's col (low) vars to r_j, leave row (k) vars free.
    let g_mle = crate::profile::timed("mm.restrict_b", || {
        DenseMultilinearExtension::from_evaluations_vec(b.n_row_vars(), b.restrict_cols(&r_j))
    });

    let point_c: Vec<F> = r_j.iter().chain(r_i.iter()).cloned().collect();

    let (sumcheck_sum, sumcheck_proof, k_point, a_final_eval, b_final_eval) =
        crate::profile::timed("mm.rounds", || sumcheck::prove(&f_mle, &g_mle, transcript));

    let (c_eval, c_eval_proof) = pcs::open(&c.evals, c.n_row_vars, c.n_col_vars, &point_c);
    debug_assert_eq!(
        sumcheck_sum, c_eval,
        "C must actually equal A*B for an honest prover"
    );

    let a_open_point: Vec<F> = k_point.iter().chain(r_i.iter()).cloned().collect();
    let (a_check, a_eval_proof) = pcs::open(&a.evals, a.n_row_vars, a.n_col_vars, &a_open_point);
    debug_assert_eq!(a_check, a_final_eval);

    let b_open_point: Vec<F> = r_j.iter().chain(k_point.iter()).cloned().collect();
    let (b_check, b_eval_proof) = crate::profile::timed("mm.open_b", || b.open(&b_open_point));
    debug_assert_eq!(b_check, b_final_eval);

    (
        r_j,
        r_i,
        MatmulProof { sumcheck_proof, c_eval, c_eval_proof, a_final_eval, b_final_eval, a_eval_proof, b_eval_proof },
    )
}

#[derive(Debug, PartialEq, Eq)]
pub enum MatmulError {
    Sumcheck(SumcheckError),
    FinalEvalMismatch,
    APcs(PcsError),
    BPcs(PcsError),
    CPcs(PcsError),
}

pub use zkml_reduction::matmul::EvalClaim;

#[derive(Clone, Debug)]
pub struct ChainedMatmulProof<F: PrimeField> {
    pub sumcheck_proof: SumcheckProof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
    pub b_eval_proof: EvalProof<F>,
}

/// Chained matmul with a field weight B. Consumes C's claim, returns A's
/// claim; C and A are never committed/opened, only B (the committed weight).
pub fn prove_chained<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    b_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedMatmulProof<F>) {
    prove_chained_inner(a, WeightSide::Field(b), c_claim, b_commitment, transcript)
}

/// Chained matmul with a packed-FP8 weight (the model-weight case): the
/// weight restriction and opening run through the dyadic backend, exactly as
/// in `prove_fp8_weight`.
#[allow(clippy::too_many_arguments)]
pub fn prove_chained_fp8_weight<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b_bits: &[crate::fp8::Fp8],
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c_claim: &EvalClaim<F>,
    b_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedMatmulProof<F>) {
    assert_eq!(b_bits.len(), 1usize << (b_n_row_vars + b_n_col_vars));
    prove_chained_inner(
        a,
        WeightSide::Fp8 { bits: b_bits, n_row_vars: b_n_row_vars, n_col_vars: b_n_col_vars },
        c_claim,
        b_commitment,
        transcript,
    )
}

fn prove_chained_inner<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: WeightSide<'_, F>,
    c_claim: &EvalClaim<F>,
    b_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedMatmulProof<F>) {
    assert_eq!(a.n_col_vars, b.n_row_vars(), "contraction dimension mismatch");
    assert_eq!(
        c_claim.point.len(),
        b.n_col_vars() + a.n_row_vars,
        "C claim point must be [col_vars(B) ++ row_vars(A)]"
    );
    // Only the committed weight is absorbed -- A and C are virtual.
    pcs::absorb_commitment(transcript, b_commitment);

    // The consumer's point on C is [r_j (B col vars) ++ r_i (A row vars)],
    // the same layout `prove_inner` built as `point_c`.
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars());

    let f_evals = crate::profile::timed("mm.restrict_a", || fix_high_vars(&a.evals, a.n_col_vars, r_i));
    let f_mle = DenseMultilinearExtension::from_evaluations_vec(a.n_col_vars, f_evals);
    let g_mle = crate::profile::timed("mm.restrict_b", || {
        DenseMultilinearExtension::from_evaluations_vec(b.n_row_vars(), b.restrict_cols(r_j))
    });

    let (sumcheck_sum, sumcheck_proof, k_point, a_final_eval, b_final_eval) =
        crate::profile::timed("mm.rounds", || sumcheck::prove(&f_mle, &g_mle, transcript));
    debug_assert_eq!(sumcheck_sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    let b_open_point: Vec<F> = r_j.iter().chain(k_point.iter()).cloned().collect();
    let (b_check, b_eval_proof) = crate::profile::timed("mm.open_b", || b.open(&b_open_point));
    debug_assert_eq!(b_check, b_final_eval);

    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).cloned().collect();
    (
        EvalClaim { point: a_point, value: a_final_eval },
        ChainedMatmulProof { sumcheck_proof, a_final_eval, b_final_eval, b_eval_proof },
    )
}

/// Verifier for `prove_chained*`: consumes C's claim, checks the sumcheck and
/// the (committed) B opening, and returns the reduced A claim for the caller
/// to chain upstream (or check against A's commitment at a block boundary).
pub fn verify_chained<G: CurveGroup>(
    c_claim: &EvalClaim<G::ScalarField>,
    n_k_vars: usize,
    b_commitment: &MatrixCommitment<G>,
    b_params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &ChainedMatmulProof<G::ScalarField>,
) -> Result<EvalClaim<G::ScalarField>, MatmulError> {
    pcs::absorb_commitment(transcript, b_commitment);

    let n_col = b_commitment.n_col;
    let (r_j, r_i) = c_claim.point.split_at(n_col);

    let (k_point, expected_final) = sumcheck::verify(c_claim.value, n_k_vars, &proof.sumcheck_proof, transcript)
        .map_err(MatmulError::Sumcheck)?;
    if expected_final != proof.a_final_eval * proof.b_final_eval {
        return Err(MatmulError::FinalEvalMismatch);
    }

    let b_open_point: Vec<G::ScalarField> = r_j.iter().chain(k_point.iter()).cloned().collect();
    pcs::verify(b_params, b_commitment, &b_open_point, proof.b_final_eval, &proof.b_eval_proof)
        .map_err(MatmulError::BPcs)?;

    let a_point: Vec<G::ScalarField> = k_point.iter().chain(r_i.iter()).cloned().collect();
    Ok(EvalClaim { point: a_point, value: proof.a_final_eval })
}

/// `n_k_vars` and the row/col dimensions of A and B are public (they're
/// part of the model architecture, not the witness). Returns the random
/// point (r_j, r_i) C was evaluated at, so callers chaining further layers
/// downstream of C can reuse it if needed.
pub fn verify<G: CurveGroup>(
    a_commitment: &MatrixCommitment<G>,
    a_params: &PcsParams<G>,
    b_commitment: &MatrixCommitment<G>,
    b_params: &PcsParams<G>,
    c_commitment: &MatrixCommitment<G>,
    c_params: &PcsParams<G>,
    n_k_vars: usize,
    transcript: &mut Transcript,
    proof: &MatmulProof<G::ScalarField>,
) -> Result<(Vec<G::ScalarField>, Vec<G::ScalarField>), MatmulError> {
    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let r_j: Vec<G::ScalarField> = (0..b_commitment.n_col).map(|_| transcript.challenge_field_element()).collect();
    let r_i: Vec<G::ScalarField> = (0..a_commitment.n_row).map(|_| transcript.challenge_field_element()).collect();

    let (k_point, expected_final) = sumcheck::verify(proof.c_eval, n_k_vars, &proof.sumcheck_proof, transcript)
        .map_err(MatmulError::Sumcheck)?;

    if expected_final != proof.a_final_eval * proof.b_final_eval {
        return Err(MatmulError::FinalEvalMismatch);
    }

    let point_c: Vec<G::ScalarField> = r_j.iter().chain(r_i.iter()).cloned().collect();
    pcs::verify(c_params, c_commitment, &point_c, proof.c_eval, &proof.c_eval_proof).map_err(MatmulError::CPcs)?;

    let a_open_point: Vec<G::ScalarField> = k_point.iter().chain(r_i.iter()).cloned().collect();
    pcs::verify(a_params, a_commitment, &a_open_point, proof.a_final_eval, &proof.a_eval_proof)
        .map_err(MatmulError::APcs)?;

    let b_open_point: Vec<G::ScalarField> = r_j.iter().chain(k_point.iter()).cloned().collect();
    pcs::verify(b_params, b_commitment, &b_open_point, proof.b_final_eval, &proof.b_eval_proof)
        .map_err(MatmulError::BPcs)?;

    Ok((r_j, r_i))
}
