//! Ozaki-I exact integer GEMM (CPU reference).
//!
//! NAMING: this is Ozaki scheme **I** on integer units (balanced base-256 digit
//! slicing, int8 limb GEMMs, recombination by powers of 256; cf. Ootomo-Ozaki-
//! Yokota 2023). It is NOT Ozaki scheme II (CRT over coprime moduli), which is
//! not implemented anywhere in this tree.
//!
//! The prover's witness matmuls are EXACT-INTEGER field products (the #17
//! integer engine): every operand is a small signed integer times a common
//! dyadic scale `2^-s`, and the result is `C = (A_int · B_int) · 2^-(s_a+s_b)`
//! in the field. Today that integer GEMM runs on the CPU (`matmul_int`); the
//! Ozaki-I scheme moves it onto int8 tensor cores by splitting each operand
//! into base-256 signed limbs (each in `[-128, 127]`, i.e. exactly `i8`),
//! computing `int8 × int8 → int32` limb-pair GEMMs, and recombining exactly:
//!
//!   A_int = Σ_i A_i · 256^i,  B_int = Σ_j B_j · 256^j   (balanced base-256)
//!   A_int · B_int = Σ_{i,j} 256^(i+j) · (A_i · B_j)
//!
//! The integer ring embeds in the field as a homomorphism, so lifting each
//! limb-pair product `P_ij = A_i·B_j` into `F`, scaling by `2^(8(i+j))`, and
//! summing yields EXACTLY the same field matrix as `matmul` / `matmul_int`.
//! Ozaki-I is therefore bit-exact by construction: the whole model stays
//! argmax==HF and SGD-exact when the witness GEMM is routed through it.
//!
//! This is the CPU reference (the algorithm the GPU kernel will run). The
//! later GPU drop-in replaces only the inner `int8 × int8 → int32` limb GEMM
//! with a tensor-core call; the decomposition and recombination are unchanged.
//!
//! For fp8-sized operands this is the near-degenerate 1-slice case (a single
//! limb per operand), so the recombination collapses to one int8 GEMM whose
//! int32 output IS the field value: the collapse the Front-1 thesis rests on.

use crate::matmul::{to_small_ints, Matrix};
use ark_ff::PrimeField;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

pub fn ozaki_int8_limbs<F: PrimeField>(evals: &[F]) -> usize {
    match to_small_ints(evals) {
        Some((_ints, max_abs, _s)) => balanced_limb_count(max_abs),
        None => 0,
    }
}

pub fn ozaki_int8_limbs_fp8(w: &[crate::fp8::Fp8]) -> usize {
    use crate::dyadic::Dyadic;
    let max_abs = w
        .par_iter()
        .map(|q| {
            let (_sign, m, k) = q.dyadic();
            (m as u64) << (k + 9) as u32
        })
        .max()
        .unwrap_or(0);
    balanced_limb_count(max_abs)
}

// ---- A2 slice-count instrumentation (opt-in via ZKML_OZAKI_STATS) ----------
// Records the balanced-limb count of every witness-GEMM operand at run time so
// a real faithful-prover run reports the ACTUAL slice distribution (forward
// fp8 operands vs backward stacked-scale gradients), not a synthetic guess.

#[derive(Clone, Copy)]
struct LimbStat {
    min: usize,
    max: usize,
    sum: u64,
    count: u64,
}

fn stats() -> &'static Mutex<BTreeMap<String, LimbStat>> {
    static S: OnceLock<Mutex<BTreeMap<String, LimbStat>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// True when `ZKML_OZAKI_STATS` is set: gates the (otherwise skipped)
/// per-operand limb-count recording in the witness matmul entry points.
pub fn stats_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_STATS")
}

/// True when `ZKML_OZAKI` is set: routes the witness GEMM through the
/// Ozaki-I int8-limb reference instead of the CPU integer engine. Bit-exact
/// by construction (`ozaki_int8_gemm == matmul`), so the whole model stays
/// argmax==HF and SGD-exact; the GPU drop-in later swaps the inner limb GEMM.
pub fn ozaki_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI")
}

pub const OZAKI_MAX_OUT_LOG2: usize = 25;

pub fn head_gated(n_out_row_vars: usize, n_out_col_vars: usize) -> bool {
    n_out_row_vars + n_out_col_vars > OZAKI_MAX_OUT_LOG2
        && std::env::var("ZKML_OZAKI_HEAD").as_deref() != Ok("1")
}

/// Record one operand's limb count under `tag` (min/max/mean aggregated).
pub fn record(tag: &str, limbs: usize) {
    let mut m = stats().lock().unwrap();
    let e = m.entry(tag.to_string()).or_insert(LimbStat { min: usize::MAX, max: 0, sum: 0, count: 0 });
    e.min = e.min.min(limbs);
    e.max = e.max.max(limbs);
    e.sum += limbs as u64;
    e.count += 1;
}

pub fn record_sized(tag: &str, len: usize, limbs: usize) {
    record(&format!("{tag}[2^{}]", len.trailing_zeros()), limbs);
}

/// Clear the accumulated stats (call before the timed region of interest).
pub fn reset_stats() {
    stats().lock().unwrap().clear();
}

/// Print the accumulated per-tag slice-count table to stdout.
pub fn dump_stats() {
    let m = stats().lock().unwrap();
    if m.is_empty() {
        return;
    }
    println!("=== Ozaki-I real slice counts (balanced base-256 int8 limbs per operand) ===");
    println!("{:<32} {:>8} {:>5} {:>5} {:>6}", "operand[2^len]", "calls", "min", "max", "mean");
    for (tag, s) in m.iter() {
        let mean = s.sum as f64 / s.count.max(1) as f64;
        println!("{:<32} {:>8} {:>5} {:>5} {:>6.2}", tag, s.count, s.min, s.max, mean);
    }
    println!("Read: 1 => fp8-sized (best case); the real Ozaki-I cost scales as");
    println!("      L_a x L_b int8 GEMMs, so a 3-limb operand is up to 3x-9x the 1-slice cost.");
}

/// Smallest `L` such that any `|x| <= max_abs` fits in `L` balanced base-256
/// digits. `L` digits cover `|x| <= (256^L - 1)/2`.
fn balanced_limb_count(max_abs: u64) -> usize {
    if max_abs == 0 {
        return 1;
    }
    let mut l = 1usize;
    let mut cap = 128u128; // (256^1 - 1)/2 rounded up: covers |x| <= 127
    while (max_abs as u128) > cap - 1 {
        l += 1;
        cap = cap.saturating_mul(256);
    }
    l
}

#[cfg(test)]
fn to_balanced_limbs(mut x: i64, l: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(l);
    for _ in 0..l {
        let mut d = x.rem_euclid(256); // 0..=255
        if d >= 128 {
            d -= 256; // map to -128..=127
        }
        out.push(d as i8);
        x = (x - d) / 256; // exact: x ≡ d (mod 256)
    }
    debug_assert_eq!(x, 0, "{l} limbs insufficient for value");
    out
}

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

/// Exact integer GEMM via base-256 int8 limbs (Ozaki-I). Bit-identical to
/// `crate::matmul::matmul` on the small-integer grid; falls back to the
/// generic field GEMM when either operand declines the grid.
///
/// `a` is `n_i × n_k` (row-major), `b` is `n_k × n_j`; contraction over `k`.
pub fn ozaki_int8_gemm<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let (Some((a_int, a_max, s_a)), Some((b_int, b_max, s_b))) =
        (to_small_ints(&a.evals), to_small_ints(&b.evals))
    else {
        // Off-grid: no exact integer representation -> generic field GEMM.
        // Call matmul_field directly (NOT matmul): under ZKML_OZAKI, matmul
        // re-dispatches here, so routing through it would recurse forever.
        return crate::matmul::matmul_field(a, b);
    };

    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;
    let (mut l_a, mut l_b) = (balanced_limb_count(a_max), balanced_limb_count(b_max));
    // Hiding on: 8 digits hold any 62-bit `to_small_ints` value (T-SC1).
    if crate::ozaki_grad::fixed_limbs() {
        (l_a, l_b) = (l_a.max(8), l_b.max(8));
    }

    // Limb planes, flat and plane-major: `planes[i·n .. (i+1)·n]` is the i-th
    // balanced digit of every entry (row-major within a plane, index k + row·n_k).
    let a_planes = split_planes(&a_int, l_a);
    let b_planes = split_planes(&b_int, l_b);
    let unscale_exp = -((s_a + s_b) as i32);

    if let Some(c) = crate::ozaki_grad::gemm_recombine_planes_dev::<F>(
        &a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j, unscale_exp,
    ) {
        return Matrix::new(c, a.n_row_vars, b.n_col_vars);
    }
    Matrix::new(
        gemm_recombine_cpu::<F>(&a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j, unscale_exp),
        a.n_row_vars,
        b.n_col_vars,
    )
}

#[allow(clippy::too_many_arguments)]
fn gemm_recombine_cpu<F: PrimeField>(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
    unscale_exp: i32,
) -> Vec<F> {
    let (a_sz, b_sz) = (n_i * n_k, n_k * n_j);
    let shifts = crate::ozaki_grad::pair_shifts::<F>(l_a, l_b, unscale_exp);
    let mut c = vec![F::zero(); n_i * n_j];
    c.par_chunks_mut(n_j).enumerate().for_each_init(
        || vec![0i64; n_j],
        |row, (ii, crow)| {
            for (pair, shift) in shifts.iter().enumerate() {
                let a = &a_planes[(pair / l_b) * a_sz..(pair / l_b + 1) * a_sz];
                let b = &b_planes[(pair % l_b) * b_sz..(pair % l_b + 1) * b_sz];
                row.fill(0);
                for k in 0..n_k {
                    let a_ik = a[k + ii * n_k] as i64;
                    if a_ik == 0 {
                        continue;
                    }
                    for (jj, r) in row.iter_mut().enumerate() {
                        *r += a_ik * b[jj + k * n_j] as i64;
                    }
                }
                for (jj, &v) in row.iter().enumerate() {
                    debug_assert!(
                        v >= i32::MIN as i64 && v <= i32::MAX as i64,
                        "limb-pair accumulation {v} overflows int32 tensor-core output"
                    );
                    crow[jj] += i128_to_field::<F>(v as i128) * shift;
                }
            }
        },
    );
    c
}

/// FULL-GPU-RESIDENT forward witness GEMM (task long-pole). The forward-path
/// entry the `matmul.rs` chokepoints use under `ZKML_GPU_RESIDENT` +
/// `cuda_kernels`: it runs the Ozaki int8 limb GEMM AND the limb-recombine
/// ENTIRELY on device: the int32 planes NEVER memcpy to host: via the shared
/// [`crate::ozaki_grad::gemm_resident`] (a strict generalization of `ozaki_int8_gemm`
/// that also handles the off-grid backward operands, bit-identical to
/// `matmul_field`/`ozaki_int8_gemm` on the forward grid). Returns the recombined
/// witness downloaded to `Matrix<F>` (Stage-2 "returns-host-first" validation);
/// the no-download residency feed into the restrict is
/// `crate::gpu_ntt::ozaki_gemm_recombine_restrict_dev`. `None` on a wide field or
/// any CUDA error (and always `None` on the default non-`cuda_kernels` build), so
/// the caller keeps its existing path and the default build is byte-identical.
pub fn ozaki_int8_gemm_resident<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Option<Matrix<F>> {
    crate::ozaki_grad::gemm_resident(a, b)
}

/// Split a flat int slice into `l` balanced base-256 digit planes, returned as
/// ONE contiguous plane-major buffer (`out[i·n .. (i+1)·n]` is plane `i`,
/// little-endian across planes): the layout both the batched device call and
/// the fused CPU mirror take. Parallel over the whole buffer rather than plane
/// by plane, so the `l` outer iterations are no longer a serial loop with a
/// join barrier each.
fn split_planes(ints: &[i64], l: usize) -> Vec<i8> {
    let n = ints.len();
    let mut out = vec![0i8; l * n];
    out.par_iter_mut().enumerate().for_each(|(idx, slot)| {
        *slot = nth_balanced_limb(ints[idx % n], idx / n);
    });
    out
}

/// The `i`-th balanced base-256 digit of `x` (digit in `[-128, 127]`),
/// computed directly without materializing lower limbs into a vector.
fn nth_balanced_limb(mut x: i64, i: usize) -> i8 {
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
