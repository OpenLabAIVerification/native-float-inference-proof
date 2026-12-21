use crate::matmul::{to_small_ints, Matrix};
use ark_ff::PrimeField;
use rayon::prelude::*;

/// True when `ZKML_OZAKI_GRAD` is set: routes the OFF-GRID field GEMM
/// (`matmul::matmul_field`, where the backward gradient matmuls land) through
/// [`ozaki_grad_gemm`], i.e. onto the int8-limb tensor-core path instead of the
/// generic field engine. Bit-identical to `matmul_field` by the ring-homomorphism
/// argument, so the whole model stays argmax==HF / SGD-exact; the GPU inner GEMM
/// is a further opt-in behind `ZKML_OZAKI_GPU` + a CUDA feature. Default off, so
/// the standard path is provably unchanged. The routing is additionally guarded
/// on a ≤64-bit field (Goldilocks): the balanced-residue decomposition assumes
/// the residue fits i128, so a wide field (e.g. bn254 in the Hyrax tests) never
/// routes even when the flag is set.
pub fn grad_route_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_GRAD")
}

pub fn forward_scales_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_SCALES")
}

pub fn stats_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_STATS")
}

pub fn operand_limbs<F: PrimeField>(evals: &[F], scale: Option<u32>) -> (usize, u32) {
    let max_abs: u128 = match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            evals.par_iter().map(|x| balanced_residue(&(*x * mul)).unsigned_abs()).max()
        }
        None => evals.par_iter().map(|x| balanced_residue(x).unsigned_abs()).max(),
    }
    .unwrap_or(0);
    (balanced_limb_count_exact(max_abs), 128 - max_abs.leading_zeros())
}

/// One `[OZAKI-STATS]` line. `bits_*` is `None` on the device arm, whose kernel
/// returns the limb counts but not the max-abs they came from (that scalar stays
/// on the GPU): the limb count is the load-bearing half either way.
///
/// `src` distinguishes the three dispatch arms of
/// [`crate::gpu_pipeline::GpuPipeline::witness_gemm_scaled`], because they do
/// NOT agree: the host-rebuild fallback drops `s_a`/`s_b` entirely and re-probes
/// (see [`decompose_operand_auto`]), so its limb count can be 9 where the device
/// arm's is 3 on the very same operand.
#[allow(clippy::too_many_arguments)]
pub fn report_gemm_limbs(
    src: &str,
    m: usize,
    k: usize,
    n: usize,
    s_a: Option<u32>,
    s_b: Option<u32>,
    l_a: usize,
    l_b: usize,
    bits_a: Option<u32>,
    bits_b: Option<u32>,
) {
    let show = |b: Option<u32>| b.map_or_else(|| "-".to_string(), |v| v.to_string());
    eprintln!(
        "[OZAKI-STATS] {src} m={m} k={k} n={n} | s_a={s_a:?} bits_a={} l_a={l_a} \
         | s_b={s_b:?} bits_b={} l_b={l_b} | launches={} limb_macs={}",
        show(bits_a),
        show(bits_b),
        l_a * l_b,
        (l_a * l_b) as u128 * (m as u128) * (k as u128) * (n as u128),
    );
}

/// The balanced residue of a field element: the unique integer `g'` with
/// `g' ≡ x (mod p)` and `-p/2 < g' ≤ p/2`, returned as `i128`.
///
/// For a field whose modulus fits in 127 bits (Goldilocks is 64-bit) the
/// canonical residue `c ∈ [0, p)` fits `i128`, and the balanced form is `c`
/// when `c ≤ p/2` else `c - p` (which is negative, magnitude `< p/2`). Asserts
/// the field is ≤127-bit so `c` and `c - p` are representable.
pub fn balanced_residue<F: PrimeField>(x: &F) -> i128 {
    let c = canonical_u128::<F>(&x.into_bigint());
    let p = canonical_u128::<F>(&F::MODULUS);
    // p ≤ 2^127 so both c and c-p fit i128; c < p so c fits i128 too.
    if c <= p / 2 {
        c as i128
    } else {
        (c as i128) - (p as i128)
    }
}

/// Assemble the low 128 bits of a little-endian `u64`-limb bigint, asserting all
/// higher limbs are zero (i.e. the value: a residue or the modulus: is < 2^128).
fn canonical_u128<F: PrimeField>(bi: &F::BigInt) -> u128 {
    let limbs: &[u64] = bi.as_ref();
    let lo = limbs.first().copied().unwrap_or(0) as u128;
    let hi = limbs.get(1).copied().unwrap_or(0) as u128;
    debug_assert!(
        limbs.iter().skip(2).all(|&l| l == 0),
        "ozaki_grad supports fields ≤128-bit (Goldilocks is 64-bit); wider field has nonzero high limbs"
    );
    lo | (hi << 64)
}

/// Digit count that holds every Goldilocks balanced residue (`|x| <= p/2`).
pub const FIXED_LIMBS_CAP: usize = 9;

#[cfg(test)]
thread_local! {
    static FIXED_LIMBS_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// TEST-ONLY, THREAD-LOCAL override of [`fixed_limbs`] (its env read is cached). RAII.
#[cfg(test)]
pub(crate) struct FixedLimbsOverride(Option<bool>);

#[cfg(test)]
impl FixedLimbsOverride {
    pub(crate) fn set(v: bool) -> Self {
        FixedLimbsOverride(FIXED_LIMBS_OVERRIDE.with(|c| c.replace(Some(v))))
    }
}

#[cfg(test)]
impl Drop for FixedLimbsOverride {
    fn drop(&mut self) {
        FIXED_LIMBS_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Hiding on (any `ZKML_HIDE` class, profile included) or `ZKML_OZAKI_FIXED`:
/// the device digit GEMMs run on a digit count fixed by public data, so the
/// launch list does not depend on the witness (T-SC1). Zero digit planes
/// change no value.
pub fn fixed_limbs() -> bool {
    #[cfg(test)]
    if let Some(v) = FIXED_LIMBS_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        zkml_reduction::runtime::flag("ZKML_OZAKI_FIXED")
            || zkml_reduction::privacy_profile::var("ZKML_HIDE")
                .map(|v| v.split(',').map(str::trim).any(|t| !t.is_empty() && t != "0"))
                .unwrap_or(false)
    })
}

pub fn balanced_limb_count_exact(max_abs: u128) -> usize {
    if max_abs == 0 {
        return 1;
    }
    let mut l = 1usize;
    loop {
        // Max magnitude representable by `l` balanced base-256 digits: the
        // most-negative digit is -128, most-positive 127, so the widest
        // magnitude is 128·(256^l - 1)/255 (the negative side is the binding
        // one). Use i128 arithmetic; guard against overflow at large l.
        let span = balanced_span(l);
        if (max_abs as i128) <= span {
            return l;
        }
        l += 1;
    }
}

/// `127·(256^l - 1)/255` as i128: the largest magnitude guaranteed representable
/// by a balanced base-256 `l`-digit number FOR EITHER SIGN. The range is the
/// asymmetric `[-128·B, +127·B]` with `B = (256^l-1)/255`; the POSITIVE tip
/// `127·B` is the binding limit for "does every `|x| ≤ max_abs` fit", so we key
/// off 127, not 128 (keying off 128 would wrongly admit e.g. `+128` at l=1).
fn balanced_span(l: usize) -> i128 {
    // 256^l - 1 = sum_{i<l} 255·256^i, so 127·(256^l-1)/255 = 127·sum 256^i.
    let mut acc: i128 = 0;
    let mut pow: i128 = 1;
    for _ in 0..l {
        acc += 127 * pow;
        pow = pow.saturating_mul(256);
    }
    acc
}

fn to_balanced_limbs_i128(mut x: i128, l: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(l);
    for _ in 0..l {
        let mut d = x.rem_euclid(256); // 0..=255
        if d >= 128 {
            d -= 256; // map to -128..=127
        }
        out.push(d as i8);
        x = (x - d) / 256; // exact: x ≡ d (mod 256)
    }
    debug_assert_eq!(x, 0, "{l} balanced base-256 limbs insufficient for value");
    out
}

/// The `i`-th balanced base-256 digit of `x` (digit in `[-128, 127]`), without
/// materializing lower limbs.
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

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

/// One operand's int8-limb decomposition for the Ozaki recombination.
struct Operand {

    planes: Vec<Vec<i8>>,
    /// The `2^-scale` factor to divide back out after recombination.
    scale: u32,
    /// Whether the operand declined the small-int grid (used the balanced-residue
    /// path): the "gradient" case.
    off_grid: bool,
}

impl Operand {
    /// Append zero digit planes up to `l` (the value is unchanged).
    fn pad_to(&mut self, l: usize) {
        let n = self.planes.first().map_or(0, Vec::len);
        while self.planes.len() < l {
            self.planes.push(vec![0i8; n]);
        }
    }

    fn limbs(&self) -> usize {
        self.planes.len()
    }
}

fn decompose_operand_scaled<F: PrimeField>(evals: &[F], scale: Option<u32>) -> Operand {
    match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            let ints: Vec<i128> =
                evals.par_iter().map(|x| balanced_residue(&(*x * mul))).collect();
            let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            Operand { planes: split_planes_i128(&ints, l), scale: s, off_grid: false }
        }
        None => {
            let res: Vec<i128> = evals.par_iter().map(balanced_residue).collect();
            let max_abs = res.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            Operand { planes: split_planes_i128(&res, l), scale: 0, off_grid: true }
        }
    }
}

fn decompose_operand_auto<F: PrimeField>(evals: &[F]) -> Operand {
    match to_small_ints(evals) {
        Some((ints, max_abs, s)) => {
            let l = balanced_limb_count_exact(max_abs as u128);
            let ints: Vec<i128> = ints.into_iter().map(|v| v as i128).collect();
            Operand { planes: split_planes_i128(&ints, l), scale: s, off_grid: false }
        }
        None => decompose_operand_scaled(evals, None),
    }
}

/// Split a flat integer slice into `l` balanced base-256 digit planes.
fn split_planes_i128(ints: &[i128], l: usize) -> Vec<Vec<i8>> {
    let mut planes = vec![vec![0i8; ints.len()]; l];
    for (i, plane) in planes.iter_mut().enumerate() {
        plane
            .par_iter_mut()
            .zip(ints.par_iter())
            .for_each(|(slot, &x)| *slot = nth_balanced_limb(x, i));
    }
    planes
}

/// Flatten `l` digit planes into ONE contiguous plane-major `i8` buffer
/// (`out[i·n .. (i+1)·n]` is plane `i`), so the whole operand uploads in a single
/// device transfer for the batched limb GEMM. Planes must be equal length.
fn flatten_planes(planes: &[Vec<i8>]) -> Vec<i8> {
    let n = planes.first().map(|p| p.len()).unwrap_or(0);
    let mut out = vec![0i8; planes.len() * n];
    out.par_chunks_mut(n).zip(planes.par_iter()).for_each(|(dst, src)| {
        dst.copy_from_slice(src);
    });
    out
}

fn limb_gemm_batched(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
) -> Vec<i32> {
    limb_gemm_batched_dev(a_planes, l_a, b_planes, l_b, n_i, n_k, n_j)
        .unwrap_or_else(|| limb_gemm_batched_cpu(a_planes, l_a, b_planes, l_b, n_i, n_k, n_j))
}

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn device_arm_elected(n_i: usize, n_k: usize, n_j: usize) -> bool {
    match std::env::var("ZKML_OZAKI_GPU").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => n_i * n_k * n_j >= (1 << 15),
    }
}

#[allow(unused_variables)]
pub(crate) fn limb_gemm_batched_dev(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
) -> Option<Vec<i32>> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if device_arm_elected(n_i, n_k, n_j) {
            let mut probe = crate::gpu_dispatch::Probe::new("sub.ozaki.limb_gemm");
            match crate::gpu_ntt::ozaki_int8_gemm_batched(
                a_planes, l_a, b_planes, l_b, n_i, n_k, n_j,
            ) {
                Ok(p) => {
                    probe.hit();
                    return Some(p);
                }
                Err(rc) => probe.launch_failed_rc(rc),
            }
        }
    }
    None
}

pub(crate) fn limb_gemm_batched_cpu(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
) -> Vec<i32> {
    let a_sz = n_i * n_k;
    let b_sz = n_k * n_j;
    let mut out = vec![0i32; l_a * l_b * n_i * n_j];
    out.par_chunks_mut(n_j).enumerate().for_each_init(
        || vec![0i64; n_j],
        |row, (idx, slot)| {
            let (pair, ii) = (idx / n_i, idx % n_i);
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
                slot[jj] = v as i32;
            }
        },
    );
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceReport {
    /// int8 limbs the `a` operand decomposed into.
    pub l_a: usize,
    /// int8 limbs the `b` operand decomposed into.
    pub l_b: usize,
    /// `a` used the off-grid (balanced-residue / gradient) path.
    pub a_off_grid: bool,
    /// `b` used the off-grid path.
    pub b_off_grid: bool,
    /// Total int8×int8→int32 limb-pair GEMMs = `l_a · l_b`.
    pub limb_gemms: usize,

    pub max_abs_accum: i64,
    /// Accumulator bit-width actually needed: `ceil(log2(max_abs_accum))+1`.
    pub accum_bits: u32,
}

/// Exact int8-limb GEMM `C = A·B` (`a` is `n_i×n_k`, `b` is `n_k×n_j`, contraction
/// over `k`) that keeps OFF-GRID gradient operands on the int8 limb path via
/// balanced-residue decomposition instead of falling back to `matmul_field`.
///
/// Bit-identical to `matmul_field` by the ring-homomorphism argument (see module
/// docs): both operands map to exact integer images, the limb-pair products
/// recombine in the field, and the `2^-(s_a+s_b)` unscale is a field identity.
pub fn ozaki_grad_gemm<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {

    gemm_inner(a, decompose_operand_auto(&a.evals), b, decompose_operand_auto(&b.evals), true).0
}

pub fn ozaki_grad_gemm_report<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
) -> (Matrix<F>, SliceReport) {
    gemm_inner(a, decompose_operand_auto(&a.evals), b, decompose_operand_auto(&b.evals), false)
}

pub fn ozaki_grad_gemm_scaled<F: PrimeField>(
    a: &Matrix<F>,
    s_a: Option<u32>,
    b: &Matrix<F>,
    s_b: Option<u32>,
) -> (Matrix<F>, SliceReport) {
    gemm_inner(a, decompose_operand_scaled(&a.evals, s_a), b, decompose_operand_scaled(&b.evals, s_b), false)
}

fn gemm_inner<F: PrimeField>(
    a: &Matrix<F>,
    oa: Operand,
    b: &Matrix<F>,
    ob: Operand,
    fused_device: bool,
) -> (Matrix<F>, SliceReport) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;

    let (l_a, l_b) = (oa.limbs(), ob.limbs());

    // ONE batched limb GEMM over all l_a·l_b pairs: on the GPU a single
    // upload/launch/sync (buffers reused across pairs); the CPU mirror produces
    // the SAME plane-major buffer, so exactness gates on the laptop.
    let a_planes = flatten_planes(&oa.planes);
    let b_planes = flatten_planes(&ob.planes);
    let unscale_exp = -((oa.scale + ob.scale) as i32);

    if fused_device {
        if let Some(c) = gemm_recombine_planes_dev::<F>(
            &a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j, unscale_exp,
        ) {
            let report = SliceReport {
                l_a,
                l_b,
                a_off_grid: oa.off_grid,
                b_off_grid: ob.off_grid,
                limb_gemms: l_a * l_b,
                max_abs_accum: -1,
                accum_bits: 0,
            };
            return (Matrix::new(c, a.n_row_vars, b.n_col_vars), report);
        }
    }
    let out = limb_gemm_batched(&a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j);
    let plane = n_i * n_j;
    // The int32-sufficiency witness: max |final accumulator| over all pairs
    // equals the max |output entry| (accumulation is monotone in the CPU/WMMA
    // reference; every output already fits int32 by the limb bound).
    let max_abs_accum = out
        .par_iter()
        .map(|&v| (v as i64).unsigned_abs())
        .max()
        .unwrap_or(0) as i64;

    let c = recombine_planes_cpu::<F>(&out, l_a, l_b, n_i, n_j, unscale_exp);

    let accum_bits = if max_abs_accum == 0 {
        0
    } else {
        (64 - (max_abs_accum as u64).leading_zeros()) + 1 // magnitude bits + sign
    };
    let report = SliceReport {
        l_a,
        l_b,
        a_off_grid: oa.off_grid,
        b_off_grid: ob.off_grid,
        limb_gemms: l_a * l_b,
        max_abs_accum,
        accum_bits,
    };
    (Matrix::new(c, a.n_row_vars, b.n_col_vars), report)
}

// ===========================================================================
// GPU-residency Stage 1 (task long-pole): the recombine INPUTS + the shared
// host recombine oracle, so the on-device Ozaki GEMM+recombine
// (`gpu_ntt::ozaki_gemm_recombine_gpu`) and this host reference are one bit-exact
// formula, and the witness tensor can be produced RESIDENT (no int32→host memcpy).
// ===========================================================================

pub(crate) fn recombine_planes_cpu<F: PrimeField>(
    planes: &[i32],
    l_a: usize,
    l_b: usize,
    n_i: usize,
    n_j: usize,
    unscale_exp: i32,
) -> Vec<F> {
    let plane = n_i * n_j;
    debug_assert_eq!(planes.len(), l_a * l_b * plane);
    let shifts = pair_shifts::<F>(l_a, l_b, unscale_exp);
    (0..plane)
        .into_par_iter()
        .map(|idx| {
            let mut acc = F::zero();
            for (p, shift) in shifts.iter().enumerate() {
                acc += i128_to_field::<F>(planes[p * plane + idx] as i128) * shift;
            }
            acc
        })
        .collect()
}

/// `2^(8(i+j) + unscale_exp)` for every limb pair, plane-major (`i` outer).
/// Hoisted out of the hot loop because `wide::pow2` is not free: it was
/// recomputed once per pair per sweep, and it is shared by both recombines.
pub(crate) fn pair_shifts<F: PrimeField>(l_a: usize, l_b: usize, unscale_exp: i32) -> Vec<F> {
    (0..l_a)
        .flat_map(|i| (0..l_b).map(move |j| 8 * (i + j) as i32))
        .map(|e| crate::wide::pow2::<F>(e + unscale_exp))
        .collect()
}

/// The device recombine's INPUTS, built from two operands' limb decompositions:
/// contiguous plane-major int8 buffers + the per-pair shift exponents
/// (`shifts[i·l_b + j] = 8·(i+j)`) + the `2^unscale_exp = 2^-(s_a+s_b)` unscale.
/// This is exactly the argument tuple `gpu_ntt::ozaki_gemm_recombine_gpu` /
/// `ozaki_gemm_recombine_restrict_dev` take, so the resident path builds it once
/// and the int8 GEMM + recombine then run entirely on device.
pub(crate) struct RecombinePlan {
    pub a_planes: Vec<i8>,
    pub l_a: usize,
    pub b_planes: Vec<i8>,
    pub l_b: usize,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    /// `shifts[i·l_b + j] = 8·(i+j)` (the device kernel's per-pair 2^shift exponent).
    pub shifts: Vec<i32>,
    /// `-(s_a + s_b)`: the final `2^` unscale exponent.
    pub unscale_exp: i32,
}

impl RecombinePlan {
    /// The plane-major shift table for `(l_a, l_b)`.
    fn shift_table(l_a: usize, l_b: usize) -> Vec<i32> {
        let mut s = Vec::with_capacity(l_a * l_b);
        for i in 0..l_a {
            for j in 0..l_b {
                s.push(8 * (i + j) as i32);
            }
        }
        s
    }
}

/// Build the [`RecombinePlan`] for `a·b` with AUTO scale detection (the same
/// decomposition `ozaki_grad_gemm` uses): on-grid operands take their compact
/// `2^-s` int form, off-grid operands their balanced-residue limbs. Always
/// succeeds for a ≤64-bit field (Goldilocks); the recombine of its int8 GEMM is
/// bit-identical to `matmul_field`/`ozaki_grad_gemm`.
pub(crate) fn recombine_plan_auto<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> RecombinePlan {
    let mut oa = decompose_operand_auto(&a.evals);
    let mut ob = decompose_operand_auto(&b.evals);
    if fixed_limbs() {
        oa.pad_to(FIXED_LIMBS_CAP);
        ob.pad_to(FIXED_LIMBS_CAP);
    }
    let (l_a, l_b) = (oa.limbs(), ob.limbs());
    RecombinePlan {
        a_planes: flatten_planes(&oa.planes),
        l_a,
        b_planes: flatten_planes(&ob.planes),
        l_b,
        m: 1usize << a.n_row_vars,
        k: 1usize << a.n_col_vars,
        n: 1usize << b.n_col_vars,
        shifts: RecombinePlan::shift_table(l_a, l_b),
        unscale_exp: -((oa.scale + ob.scale) as i32),
    }
}

#[cfg(feature = "cuda_kernels")]
pub fn ozaki_gemm_recombine_resident<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
) -> Option<crate::gpu_ntt::GpuMatrix> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    if F::MODULUS_BIT_SIZE > 64 {
        return None; // device recombine is Goldilocks-only
    }
    let plan = recombine_plan_auto(a, b);
    // ZKML-DISPATCH-UNREGISTERED: as above: the host-matrix recombine, reached from
    // `res.witness_gemm`'s non-resident fallback, which is the probed site.
    crate::gpu_ntt::ozaki_gemm_recombine_gpu(
        &plan.a_planes,
        plan.l_a,
        &plan.b_planes,
        plan.l_b,
        plan.m,
        plan.k,
        plan.n,
        &plan.shifts,
        plan.unscale_exp,
    )
    .ok()
}

#[allow(unused_variables, clippy::too_many_arguments)]
pub(crate) fn gemm_recombine_planes_dev<F: PrimeField>(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
    unscale_exp: i32,
) -> Option<Vec<F>> {
    #[cfg(feature = "cuda_kernels")]
    {
        if F::MODULUS_BIT_SIZE > 64 {
            return None; // the device recombine is Goldilocks-only
        }
        if !device_arm_elected(n_i, n_k, n_j) {
            return None;
        }
        let shifts = RecombinePlan::shift_table(l_a, l_b);
        let mut probe = crate::gpu_dispatch::Probe::new("sub.ozaki.limb_gemm");
        match crate::gpu_ntt::ozaki_gemm_recombine_gpu(
            a_planes, l_a, b_planes, l_b, n_i, n_k, n_j, &shifts, unscale_exp,
        ) {
            Ok(gm) => {
                probe.hit();
                let u = gm.download_u64().ok()?;
                return Some(u.into_iter().map(F::from).collect());
            }
            Err(rc) => probe.launch_failed_rc(rc),
        }
    }
    None
}

/// Resident witness GEMM with a host download (Stage-2 "returns-host-first"
/// validation for the `matmul.rs` chokepoints): the int8 GEMM + recombine run on
/// device via [`ozaki_gemm_recombine_resident`], then the recombined Goldilocks
/// tensor is downloaded and re-embedded as `Matrix<F>`. The TRUE residency win
/// (feeding the resident handle straight into the restrict with no download) is
/// `gpu_ntt::ozaki_gemm_recombine_restrict_dev`, which the integrator threads
/// into the per-layer resident chain. `None` → the caller keeps its CPU path.
#[cfg(feature = "cuda_kernels")]
pub fn gemm_resident<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Option<Matrix<F>> {
    let gm = ozaki_gemm_recombine_resident(a, b)?;
    let u = gm.download_u64().ok()?;
    // The device buffer is canonical Goldilocks u64; F is ≤64-bit here (asserted
    // above), so `F::from` is the identity embedding.
    let evals: Vec<F> = u.into_iter().map(F::from).collect();
    Some(Matrix::new(evals, a.n_row_vars, b.n_col_vars))
}

/// Non-CUDA build: no device path, so the resident witness GEMM is a no-op that
/// keeps the caller on the CPU path (default build byte-identical).
#[cfg(not(feature = "cuda_kernels"))]
pub fn gemm_resident<F: PrimeField>(_a: &Matrix<F>, _b: &Matrix<F>) -> Option<Matrix<F>> {
    None
}

// ===========================================================================
// DEVICE-HANDLE-INPUT operand decompose (the residency LINCHPIN).
//
// PROBLEM: `ozaki_gemm_recombine_resident` (above) rebuilds `RecombinePlan` from
// HOST `Matrix<F>`: `recombine_plan_auto` calls `decompose_operand_scaled` /
// `decompose_operand_auto` over `a.evals`/`b.evals`, so the int8 planes are built
// on the CPU and RE-UPLOADED every call. When the operand is ALREADY a resident
// `GpuMatrix` (the prior spine op's output, canonical-u64 Goldilocks), that
// re-upload defeats residency (the INVARIANT: no O(2ⁿ) buffer re-crosses the bus).
//
// FIX: decompose the operand into its int8 balanced-residue limb planes ON DEVICE,
// straight from the resident u64 buffer. The two functions below are the exact
// CPU-oracle MODEL of that on-device decompose (`cuda/ozaki_operand_planes.cu`,
// `gpu_ntt::ozaki_operand_planes_dev`): they consume a flat canonical-u64 buffer
// (a `GpuMatrix`'s contents) with per-element INTEGER ops only: no host `Matrix`,
// no re-upload: and produce planes bit-for-bit identical to what
// `decompose_operand_scaled` (hence `recombine_plan_auto`) builds on host. The
// device kernel is integer/bit-exact BY CONSTRUCTION (same balanced residue, same
// base-256 limbs); these models are the laptop gate (no GPU locally).
// ===========================================================================

pub(crate) fn operand_planes_dev_model<F: PrimeField>(
    canon: &[u64],
    scale: Option<u32>,
) -> (Vec<i8>, usize, u32, bool) {
    let (residues, s, off_grid): (Vec<i128>, u32, bool) = match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            let r = canon.par_iter().map(|&u| balanced_residue(&(F::from(u) * mul))).collect();
            (r, s, false)
        }
        None => {
            let r = canon.par_iter().map(|&u| balanced_residue(&F::from(u))).collect();
            (r, 0, true)
        }
    };
    let max_abs = residues.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let l = balanced_limb_count_exact(max_abs);
    (flatten_planes(&split_planes_i128(&residues, l)), l, s, off_grid)
}

/// CPU-ORACLE MODEL of the composed device-handle-input GEMM (`gpu_ntt::
/// ozaki_gemm_recombine_resident_dev`): decompose BOTH resident operands to int8
/// planes ON DEVICE ([`operand_planes_dev_model`]), run the existing batched int8
/// limb GEMM ([`limb_gemm_batched_cpu`], the exact WMMA mirror) and the device
/// recombine ([`recombine_planes_cpu`]): NO host `Matrix` input, NO operand
/// re-upload. `a_canon` is `m×k`, `b_canon` is `k×n`, both canonical-u64
/// Goldilocks row-major; `s_a`/`s_b` are the operands' known dyadic scales
/// (`None` = off-grid). Returns the recombined `m×n` field tensor. Bit-identical
/// to `matmul_field(a,b)` / `ozaki_grad_gemm_scaled(a,s_a,b,s_b)` by the
/// ring-homomorphism argument, so it is a value-preserving drop-in for the
/// host-rebuild `ozaki_gemm_recombine_resident`.
pub(crate) fn resident_dev_gemm_model<F: PrimeField>(
    a_canon: &[u64],
    s_a: Option<u32>,
    b_canon: &[u64],
    s_b: Option<u32>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<F> {
    debug_assert_eq!(a_canon.len(), m * k);
    debug_assert_eq!(b_canon.len(), k * n);
    let (a_planes, l_a, sc_a, _) = operand_planes_dev_model::<F>(a_canon, s_a);
    let (b_planes, l_b, sc_b, _) = operand_planes_dev_model::<F>(b_canon, s_b);
    let out = limb_gemm_batched_cpu(&a_planes, l_a, &b_planes, l_b, m, k, n);
    let unscale_exp = -((sc_a + sc_b) as i32);
    recombine_planes_cpu::<F>(&out, l_a, l_b, m, n, unscale_exp)
}

fn cublas_gemm_ex_i32(
    transa: bool,
    transb: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[i8],
    lda: usize,
    b: &[i8],
    ldb: usize,
    c: &mut [i32],
    ldc: usize,
) {
    for j in 0..n {
        for i in 0..m {
            let mut acc = 0i64;
            for l in 0..k {
                let av = if transa { a[l + i * lda] } else { a[i + l * lda] } as i64;
                let bv = if transb { b[j + l * ldb] } else { b[l + j * ldb] } as i64;
                acc += av * bv;
            }
            debug_assert!(
                acc >= i32::MIN as i64 && acc <= i32::MAX as i64,
                "limb-pair accumulation {acc} overflows the int32 tensor-core output"
            );
            c[i + j * ldc] = acc as i32;
        }
    }
}

/// **CPU-ORACLE MODEL of the DEVICE GEMM's LAYOUT CONTRACT**: the ungated gate on
/// `cuda/ozaki_int8_gemm.cu`'s `zkml_ozaki_i8_gemm`, which all three Ozaki entries
/// now call.
///
/// The GEMM needs no NUMERICAL gate: signed int8 accumulated into int32 is exact
/// and associative, so any tiling, any backend and any k-order give the
/// bit-identical answer as long as nothing overflows (`|Σ| ≤ 127²·K < 2³¹` for our
/// K). A retiling that changes the value is a LAYOUT bug, not a rounding one ,
/// which is why this models the layout and nothing else:
///
/// 1. the host-side pad to a multiple of 16 (`Mp×Kp`, `Kp×Np`, zero fill): the
///    remainder path, where these bugs actually live;
/// 2. `limb_split_padded_kernel`'s two staging layouts: row-major for A, and
///    COLUMN-major (`transpose = 1`) for B, which is how the fused resident arm
///    puts BOTH operands K-major for the int8 tensor cores' "TN" form;
/// 3. the column-major `cublasGemmEx` argument tuple the `.cu` passes, evaluated
///    by [`cublas_gemm_ex_i32`] under cuBLAS's own indexing.
///
/// Returns the padded `Mp×Np` int32 output ROW-major: byte-for-byte the `dC`
/// plane the recombine reads with `plane_stride = Mp·Np`, `row_stride = Np`.
pub(crate) fn dev_i8_gemm_layout_model(
    a: &[i8],
    b: &[i8],
    m: usize,
    k: usize,
    n: usize,
    b_col_major: bool,
) -> Vec<i32> {
    assert_eq!(a.len(), m * k, "layout model: a shape");
    assert_eq!(b.len(), k * n, "layout model: b shape");
    let round16 = |x: usize| x.div_ceil(16) * 16;
    let (mp, kp, np) = (round16(m), round16(k), round16(n));

    // (1)+(2): the padded, zero-filled staging buffers the split kernel writes.
    let mut da = vec![0i8; mp * kp];
    for r in 0..m {
        for c in 0..k {
            da[r * kp + c] = a[r * k + c]; // transpose = 0
        }
    }
    let mut db = vec![0i8; kp * np];
    for r in 0..k {
        for c in 0..n {
            // transpose = 1 → pos = c·rows_pad + r, i.e. col-major (Kp×Np), ld = Kp.
            db[if b_col_major { c * kp + r } else { r * np + c }] = b[r * n + c];
        }
    }

    // (3): the exact call in `zkml_ozaki_i8_gemm`. cuBLAS computes the column-major
    // (Np×Mp) product, whose buffer IS our row-major (Mp×Np) C with ldc = Np.
    let mut c = vec![0i32; mp * np];
    cublas_gemm_ex_i32(
        /* transa */ b_col_major,
        /* transb */ false,
        /* m */ np,
        /* n */ mp,
        /* k */ kp,
        /* A */ &db,
        /* lda */ if b_col_major { kp } else { np },
        /* B */ &da,
        /* ldb */ kp,
        /* C */ &mut c,
        /* ldc */ np,
    );
    c
}
