//! STARK bet, WS5: host-side driver for the Goldilocks GPU NTT kernel
//! (`cuda/goldilocks_ntt.cu`): the RS-encode behind the hash-PCS commit.
//!
//! Feature-gated behind `cuda_kernels` (our kernels only, no ICICLE) or the full
//! `cuda` feature. The twiddle table is built host-side from arkworks'
//! `group_gen`, so the kernel output matches `Radix2EvaluationDomain::fft`
//! bit-for-bit: the correctness gate `open`/`verify` depend on.

use crate::goldilocks::{ext_coords, ext_from_coords, lift, Ext, Goldilocks, EXT_DEGREE};

/// The build's extension element as `EXT_DEGREE` canonical u64, coordinate 0
/// first: the interleaved layout of every `zkml_gl2_*` buffer (ext_field.cuh).
#[inline]
pub(crate) fn ext_u64s(e: &Ext) -> [u64; EXT_DEGREE] {
    ext_coords(e).map(to_u64)
}

#[inline]
pub(crate) fn ext_of_u64s(c: &[u64]) -> Ext {
    ext_from_coords(core::array::from_fn(|i| Goldilocks::from(c[i])))
}
use ark_ff::{Field, One, Zero};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};

use crate::goldilocks::eq_weights as eq_evals_gl2;

unsafe extern "C" {
    fn zkml_goldilocks_ntt_host(data: *mut u64, tw: *const u64, m_rows: usize, n: usize) -> i32;
    fn zkml_ligero_commit_ns(
        data: *const u64,
        tw: *const u64,
        m_rows: usize,
        n_enc: usize,
        out_ns: *mut f64,
        out_root: *mut u8,
    ) -> i32;
    fn zkml_ligero_commit(
        data: *const u64,
        tw: *const u64,
        m_rows: usize,
        n_enc: usize,
        out_encoded: *mut u64,
        out_leaves: *mut u8,
    ) -> i32;
    fn zkml_gl2_restrict_host(
        m: *const u64,
        eq: *const u64,
        out: *mut u64,
        rows: usize,
        cols: usize,
        collapse_rows: i32,
    ) -> i32;
    fn zkml_gl2_register(h: *const u64, n: usize) -> *mut u64;
    // The pinned twins of register and download (cuda/host_xfer.cu).
    fn zkml_gl2_register_pinned(h: *const u64, n: usize) -> *mut u64;
    fn zkml_gl2_download_pinned(d: *const u64, h: *mut u64, n: usize) -> i32;
    fn zkml_xfer_set_floors(h2d: usize, d2h: usize);
    fn zkml_gl2_free(d: *mut u64);
    fn zkml_gl2_free_scrubbed(d: *mut u64);
    fn zkml_gl2_restrict_dev(
        d_m: *const u64,
        eq: *const u64,
        out: *mut u64,
        rows: usize,
        cols: usize,
        collapse_rows: i32,
    ) -> i32;
    // Dev-to-dev seam fix: restrict a resident matrix, leave the ext operand on
    // the device (returns its device ptr; free via zkml_gl2_free).
    fn zkml_gl2_restrict_dev2(d_m: *const u64, eq: *const u64, rows: usize, cols: usize, collapse_rows: i32) -> *mut u64;
    fn zkml_gl2_restrict_dev2_point(
        d_m: *const u64,
        h_point: *const u64,
        n_vars: usize,
        rows: usize,
        cols: usize,
        collapse_rows: i32,
    ) -> *mut u64;
    // Redesign B: BATCHED restrict: N (resident matrix × eq) restricts in ONE
    // launch set (one H->D of all eqs, back-to-back kernels, one sync, one D->H).
    fn zkml_gl2_restrict_batched(
        d_ms: *const *const u64,
        h_eqs: *const u64,
        h_outs: *mut u64,
        rows: *const u32,
        cols: *const u32,
        collapse_rows: *const i32,
        n_pairs: usize,
    ) -> i32;

    fn zkml_gl2_restrict_batched_dev(
        d_ms: *const *const u64,
        h_eqs: *const u64,
        rows: *const u32,
        cols: *const u32,
        collapse_rows: *const i32,
        n_pairs: usize,
        out_offsets: *mut usize,
        rc: *mut i32,
    ) -> *mut u64;
    // D->H download of n u64 from a device buffer (Lane B gate validation).
    fn zkml_gl2_download(d: *const u64, h: *mut u64, n: usize) -> i32;
    // On-device GF(p^2) product sum-check (the ext prove_ext, kept resident).
    fn zkml_gl2_sc_init(h_f: *const u64, h_g: *const u64, n: usize) -> *mut core::ffi::c_void;
    // sc_init from DEVICE-resident f,g (dev-to-dev; no H->D of the operands).
    fn zkml_gl2_sc_init_dev(d_f: *const u64, d_g: *const u64, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_sc_round(ctx: *mut core::ffi::c_void, half: usize, out6: *mut u64) -> i32;
    fn zkml_gl2_sc_fold(ctx: *mut core::ffi::c_void, half: usize, r: *const u64) -> i32;
    fn zkml_gl2_sc_final(ctx: *mut core::ffi::c_void, out_f2: *mut u64, out_g2: *mut u64) -> i32;
    fn zkml_gl2_sc_free(ctx: *mut core::ffi::c_void);
    fn zkml_gl2_sc_free_scrub(ctx: *mut core::ffi::c_void) -> i32;
    // MSCDEV item 3a: device masked rounds (cuda/gl2_sumcheck.cu). The mask state is secret.
    fn zkml_gl2_sc_scrub(ctx: *mut core::ffi::c_void, nz_before: *mut u64, nz_after: *mut u64) -> i32;
    fn zkml_msc_new(effs_h: *const u64, effs_d: *const u64, degs: *const u32, k: usize) -> *mut core::ffi::c_void;
    fn zkml_msc_new_b(effs_h: *const u64, effs_d: *const u64, degs: *const u32, k: usize, base: u32) -> *mut core::ffi::c_void;
    fn zkml_msc_round3(st: *mut core::ffi::c_void, ctx3: *mut core::ffi::c_void, half: usize, j: u32, eps_in: *const u64, out_h: *mut u64, out_mu0: *mut u64) -> i32;
    fn zkml_msc_fold3(st: *mut core::ffi::c_void, ctx3: *mut core::ffi::c_void, half: usize, j: u32, r_in: *const u64) -> i32;
    fn zkml_msc_d2h_reset();
    fn zkml_msc_set_target(st: *mut core::ffi::c_void, tgt_h: *const u64) -> i32;
    #[cfg(all(test, feature = "msc_test_hooks"))]
    fn zkml_msc_test_mut_mu0(on: i32);
    #[cfg(all(test, feature = "msc_test_hooks"))]
    fn zkml_msc_test_skip_pub_scrub(on: i32);
    #[cfg(all(test, feature = "msc_test_hooks"))]
    fn zkml_msc_test_mut_no_tgt(on: i32);
    #[cfg(all(test, feature = "msc_test_hooks"))]
    fn zkml_msc_test_mut_off_keep(on: i32);
    #[cfg(all(test, feature = "msc_test_hooks"))]
    fn zkml_msc_test_capture(on: i32);
    #[cfg(all(test, feature = "msc_test_hooks"))]
    fn zkml_msc_test_capture_get(out: *mut u64, max: usize) -> usize;
    fn zkml_msc_d2h_stats(calls: *mut u64, bytes: *mut u64, nz: *mut u64);
    fn zkml_gl2_sc3_scrub(ctx: *mut core::ffi::c_void, nz_before: *mut u64, nz_after: *mut u64) -> i32;
    fn zkml_gl2_sc3_free_scrub(ctx: *mut core::ffi::c_void) -> i32;
    fn zkml_gl2_sc3_final_sel(ctx: *mut core::ffi::c_void, sel: u32, out_f: *mut u64, out_g: *mut u64, out_h: *mut u64) -> i32;
    fn zkml_msc_prep(st: *mut core::ffi::c_void, out_mu_t: *mut u64) -> i32;
    fn zkml_msc_round(st: *mut core::ffi::c_void, ctx: *mut core::ffi::c_void, half: usize, j: u32, eps_in: *const u64, out_h: *mut u64, out_mu0: *mut u64) -> i32;
    fn zkml_msc_fold(st: *mut core::ffi::c_void, ctx: *mut core::ffi::c_void, half: usize, j: u32, r_in: *const u64) -> i32;
    fn zkml_msc_final_f(ctx: *mut core::ffi::c_void, out_f: *mut u64) -> i32;
    fn zkml_msc_set_atoms(st: *mut core::ffi::c_void, natoms: u32, t: *const u32, op: *const u32, m_h: *const u64, m_d: *const u64) -> i32;
    fn zkml_msc_scrub(st: *mut core::ffi::c_void, nz_before: *mut u64, nz_after: *mut u64) -> i32;
    fn zkml_msc_free_scrub(st: *mut core::ffi::c_void, nz_before: *mut u64, nz_after: *mut u64) -> i32;
    fn zkml_msc_free_scrub_pair(st: *mut core::ffi::c_void, ctx: *mut core::ffi::c_void) -> i32;
    // DEGREE-3 on-device GF(p^2) product sum-check `Σ f·g·h` (cuda/gl2_sumcheck3.cu):
    // the twin of the zkml_gl2_sc_* family with one more operand and one more
    // round-poly evaluation (X = 0,1,2,3 -> 8 u64 out). Unblocks the lazy-mirror
    // flip: `GpuPipeline::sumcheck3_resident` was the last resident op that read
    // all three host mirrors.
    fn zkml_gl2_sc3_init(h_f: *const u64, h_g: *const u64, h_h: *const u64, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_sc3_init_dev(d_f: *const u64, d_g: *const u64, d_h: *const u64, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_sc3_round(ctx: *mut core::ffi::c_void, half: usize, out8: *mut u64) -> i32;
    fn zkml_gl2_sc3_fold(ctx: *mut core::ffi::c_void, half: usize, r: *const u64) -> i32;
    fn zkml_gl2_sc3_final(
        ctx: *mut core::ffi::c_void,
        out_f2: *mut u64,
        out_g2: *mut u64,
        out_h2: *mut u64,
    ) -> i32;
    fn zkml_gl2_sc3_free(ctx: *mut core::ffi::c_void);
    // FUSED fraction-tree LAYER sum-check (cuda/gl2_ftree_layer.cu): ONE context,
    // ONE round launch, ONE fold launch, THREE evaluation points, and `eq` as a
    // per-round WEIGHT rather than a fifth folded operand.
    fn zkml_gl2_ft_init(
        h_c0: *const u64,
        h_b0: *const u64,
        h_a1: *const u64,
        h_b1: *const u64,
        n: usize,
        ones: i32,
        lam: *const u64,
    ) -> *mut core::ffi::c_void;
    fn zkml_gl2_ft_init_pinned(
        h_c0: *const u64,
        h_b0: *const u64,
        h_a1: *const u64,
        h_b1: *const u64,
        n: usize,
        ones: i32,
        lam: *const u64,
    ) -> *mut core::ffi::c_void;
    fn zkml_gl2_ft_round(
        ctx: *mut core::ffi::c_void,
        half: usize,
        h_t: *const u64,
        out6: *mut u64,
    ) -> i32;
    fn zkml_gl2_ft_fold(ctx: *mut core::ffi::c_void, half: usize, r: *const u64) -> i32;
    fn zkml_gl2_ft_fold_nosync(
        ctx: *mut core::ffi::c_void,
        half: usize,
        r: *const u64,
    ) -> i32;
    fn zkml_gl2_ft_final(
        ctx: *mut core::ffi::c_void,
        out_c0: *mut u64,
        out_b0: *mut u64,
        out_a1: *mut u64,
        out_b1: *mut u64,
    ) -> i32;
    fn zkml_gl2_ft_free(ctx: *mut core::ffi::c_void);
    // LANE A: device-resident BATCHED-RLC sum-check (m instances resident
    // contiguously; ONE round launch + ONE fold launch per round over all m).
    fn zkml_gl2_bsc_init(h_f_all: *const u64, h_g_all: *const u64, m: usize, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_bsc_init_dev(d_f_all: *const u64, d_g_all: *const u64, m: usize, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_bsc_set_powers(ctx: *mut core::ffi::c_void, powers: *const u64) -> i32;
    fn zkml_gl2_bsc_round(ctx: *mut core::ffi::c_void, half: usize, out6: *mut u64) -> i32;
    fn zkml_gl2_bsc_fold(ctx: *mut core::ffi::c_void, half: usize, r: *const u64) -> i32;
    fn zkml_gl2_bsc_finals(ctx: *mut core::ffi::c_void, out_f: *mut u64, out_g: *mut u64) -> i32;
    fn zkml_gl2_bsc_free(ctx: *mut core::ffi::c_void);
    // Ozaki-I inner limb GEMM: C(m×n) = A(m×k)·B(k×n), signed int8 -> int32,
    // row-major, on the tensor cores (WMMA).
    fn zkml_ozaki_pool_trim() -> usize;
    #[cfg(test)]
    fn zkml_ozaki_test_pool_canary(bytes: usize, mode: i32) -> i64;
    #[cfg(test)]
    fn zkml_ozaki_test_pool_min_free(bytes: i64);
    #[cfg(test)]
    fn zkml_ozaki_test_pool_max_block(bytes: i64);
    fn zkml_ozaki_int8_gemm_host(a: *const i8, b: *const i8, c: *mut i32, m: i32, k: i32, n: i32) -> i32;
    // Same with B column-major (n×k, ld k): the b_col_major = 1 arm of the limb GEMM.
    fn zkml_ozaki_int8_gemm_host_bcol(a: *const i8, b: *const i8, c: *mut i32, m: i32, k: i32, n: i32) -> i32;
    // Test hooks (cuda/ozaki_int8_gemm.cu): mode 0 default, 1 WMMA forced, 2 forced
    // cuBLAS failure; fallbacks counts the cuBLAS -> WMMA switches since the last set.
    #[cfg(test)]
    fn zkml_ozaki_test_set_mode(mode: i32);
    #[cfg(test)]
    fn zkml_ozaki_test_fallbacks() -> i32;
    #[cfg(test)]
    fn zkml_ozaki_test_batched_fallbacks() -> i32;
    #[cfg(test)]
    fn zkml_ozaki_test_cublas_off() -> i32;
    #[cfg(test)]
    fn zkml_ozaki_test_cublas_wanted() -> i32;
    #[cfg(test)]
    fn zkml_ozaki_test_batched_hooks(plant_bad_perm: i32, poison_override: i32);
    #[cfg(test)]
    fn zkml_ozaki_test_stream_hazard(how: i32, trials: i32) -> i32;
    // Scrub hooks: mode 0 normal, 1 skip the memset, 2 force memset error `err`;
    // `probe` != 0 reads every buffer after its scrub, before the free. The
    // stats are probe calls, bytes read, nonzero bytes, sticky error, held blocks.
    #[cfg(test)]
    fn zkml_ozaki_test_scrub(mode: i32, err: i32, probe: i32);
    #[cfg(test)]
    fn zkml_ozaki_test_scrub_stats(out: *mut i64);
    // Batched Ozaki-I limb GEMM: run all l_a·l_b pairs from contiguous
    // plane-major inputs in ONE call (one malloc set + one sync, buffers reused
    // across every pair). a is l_a planes of (m×k), b is l_b planes of (k×n),
    // c receives l_a·l_b planes of (m×n) plane-major (pair (i,j) at (i*l_b+j)).
    fn zkml_ozaki_int8_gemm_batched(
        a: *const i8,
        l_a: i32,
        b: *const i8,
        l_b: i32,
        c: *mut i32,
        m: i32,
        k: i32,
        n: i32,
    ) -> i32;
    // GPU-residency Stage 1: the Ozaki-I RECOMBINE on device (cuda/ozaki_recombine.cu).
    // Standalone: recombine DEVICE-RESIDENT int32 limb planes into a fresh resident
    // u64 (canonical Goldilocks) buffer whose device pointer is returned (nullptr on
    // error, sets *rc; free via zkml_gl2_free). n_pairs=l_a·l_b planes, plane p element
    // (i,j) at d_planes[p*plane_stride + i*row_stride + j] (compact: plane_stride=m*n,
    // row_stride=n). h_shifts[p]=8*(i+j); unscale_exp=-(s_a+s_b).
    fn zkml_ozaki_recombine_dev(
        d_planes: *const i32,
        n_pairs: i32,
        m: i32,
        n: i32,
        plane_stride: usize,
        row_stride: i32,
        h_shifts: *const i32,
        unscale_exp: i32,
        rc: *mut i32,
    ) -> *mut u64;
    // Fused resident fast-path: batched int8 GEMM + recombine, dC never leaves the
    // device. a=l_a planes of (m×k), b=l_b planes of (k×n); returns the resident u64
    // (canonical Goldilocks) m×n recombined tensor (nullptr on error, sets *rc; free
    // via zkml_gl2_free). h_shifts[p]=8*(i+j) (pair (i,j) at i*l_b+j); unscale_exp=-(s_a+s_b).
    // chunk = limb-pair planes resident at once (<=0 → the kernel's plane budget).
    fn zkml_ozaki_gemm_recombine_dev(
        a: *const i8,
        l_a: i32,
        b: *const i8,
        l_b: i32,
        m: i32,
        k: i32,
        n: i32,
        h_shifts: *const i32,
        unscale_exp: i32,
        chunk: i32,
        rc: *mut i32,
    ) -> *mut u64;
}

#[cfg(test)]
pub(crate) mod secret_dl {
    use std::cell::RefCell;
    thread_local! {
        static SITES: RefCell<Vec<(&'static str, u32, usize)>> = const { RefCell::new(Vec::new()) };
    }
    pub(crate) fn note(at: &'static std::panic::Location<'static>, n: usize) {
        SITES.with(|s| s.borrow_mut().push((at.file(), at.line(), n)));
    }
    pub(crate) fn sites() -> Vec<(&'static str, u32, usize)> {
        SITES.with(|s| s.borrow().clone())
    }
}

/// Tests: gl2_restrict.cu keeps process-wide device scratch; 1 caller at a time.
#[cfg(test)]
pub(crate) fn restrict_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

/// Tests: hook tests hold the write side; each Ozaki entry call the read side.
#[cfg(test)]
pub(crate) mod oz_iso {
    use std::cell::Cell;
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

    static RW: RwLock<()> = RwLock::new(());
    thread_local! {
        static HOLDER: Cell<bool> = const { Cell::new(false) };
        static BYPASS: Cell<bool> = const { Cell::new(false) };
    }

    /// The read side for 1 entry call; none on the hook holder's thread.
    pub(crate) struct Entry(#[allow(dead_code)] Option<RwLockReadGuard<'static, ()>>);
    pub(crate) fn entry() -> Entry {
        if HOLDER.with(|h| h.get()) || BYPASS.with(|b| b.get()) {
            return Entry(None);
        }
        Entry(Some(RW.read().unwrap_or_else(|e| e.into_inner())))
    }

    /// The write side for a hook test's whole body.
    pub(crate) struct Hooks(#[allow(dead_code)] RwLockWriteGuard<'static, ()>);
    pub(crate) fn hooks() -> Hooks {
        let g = RW.write().unwrap_or_else(|e| e.into_inner());
        HOLDER.with(|h| h.set(true));
        Hooks(g)
    }
    impl Drop for Hooks {
        fn drop(&mut self) {
            HOLDER.with(|h| h.set(false));
        }
    }

    /// Control only: this thread's entries skip the read side.
    pub(crate) fn bypass(on: bool) {
        BYPASS.with(|b| b.set(on));
    }
}

/// Ozaki-I inner limb-pair GEMM on the int8 tensor cores: exact
/// `C[m×n] = A[m×k]·B[k×n]` over signed 8-bit integers into int32, row-major.
/// Field-independent (pure integer): the Ozaki-I decompose/recombine around
/// it stay in generic Rust. Returns `None` on any CUDA error so the caller
/// falls back to the CPU limb GEMM. Bit-exact vs the CPU i32 reference (int32
/// accumulation is exact for K < 2¹⁷: |Σ| ≤ 128²·K; K ≥ 2¹⁷ is refused).
pub fn ozaki_int8_gemm(a: &[i8], b: &[i8], m: usize, k: usize, n: usize) -> Option<Vec<i32>> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    let mut c = crate::backend::d2h_dest::<i32>(m * n);
    #[cfg(test)]
    let _iso = oz_iso::entry();
    let rc = unsafe {
        zkml_ozaki_int8_gemm_host(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m as i32, k as i32, n as i32)
    };
    if rc == 0 {
        Some(c)
    } else {
        None
    }
}

/// `ozaki_int8_gemm` with B given column-major (`n×k`, ld `k`): the
/// `b_col_major = 1` arm of the limb GEMM. `None` on any CUDA error.
pub fn ozaki_int8_gemm_bcol(a: &[i8], b_cm: &[i8], m: usize, k: usize, n: usize) -> Option<Vec<i32>> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b_cm.len(), k * n);
    let mut c = crate::backend::d2h_dest::<i32>(m * n);
    #[cfg(test)]
    let _iso = oz_iso::entry();
    let rc = unsafe {
        zkml_ozaki_int8_gemm_host_bcol(a.as_ptr(), b_cm.as_ptr(), c.as_mut_ptr(), m as i32, k as i32, n as i32)
    };
    if rc == 0 {
        Some(c)
    } else {
        None
    }
}

pub fn ozaki_int8_gemm_batched(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<i32>, i32> {
    debug_assert_eq!(a_planes.len(), l_a * m * k);
    debug_assert_eq!(b_planes.len(), l_b * k * n);
    let mut c = crate::backend::d2h_dest::<i32>(l_a * l_b * m * n);
    #[cfg(test)]
    let _iso = oz_iso::entry();
    let rc = unsafe {
        zkml_ozaki_int8_gemm_batched(
            a_planes.as_ptr(),
            l_a as i32,
            b_planes.as_ptr(),
            l_b as i32,
            c.as_mut_ptr(),
            m as i32,
            k as i32,
            n as i32,
        )
    };
    if rc == 0 {
        Ok(c)
    } else {
        Err(rc)
    }
}

unsafe extern "C" {
    fn zkml_cast_quantize_host(
        sign: *const u8,
        magnitude: *const u64,
        exp2: *const i32,
        out_bits: *mut u32,
        n: i32,
        format: i32,
    ) -> i32;
}

/// Format tag for [`cast_quantize_gpu`]: the `i32` the device kernel switches
/// on (must match the `switch (format)` in cuda/cast_quantize.cu).
pub const CAST_FP8: i32 = 0;
pub const CAST_BF16: i32 = 1;
pub const CAST_FP16: i32 = 2;
/// FP8 on OCP448: [`cast_quantize_gpu`] maps `CAST_FP8` here on that grid.
pub const CAST_FP8_OCP448: i32 = 3;

pub fn cast_quantize_gpu(signs: &[u8], mags: &[u64], exps: &[i32], format: i32) -> Option<Vec<u32>> {
    let n = mags.len();
    assert_eq!(signs.len(), n, "signs/mags length mismatch");
    assert_eq!(exps.len(), n, "exps/mags length mismatch");
    if n == 0 {
        return Some(Vec::new());
    }
    let format = if format == CAST_FP8 && crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448 {
        CAST_FP8_OCP448
    } else {
        format
    };
    let mut out = crate::backend::d2h_dest::<u32>(n);
    let rc = unsafe {
        zkml_cast_quantize_host(signs.as_ptr(), mags.as_ptr(), exps.as_ptr(), out.as_mut_ptr(), n as i32, format)
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

pub fn ozaki_gemm_recombine_gpu(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    m: usize,
    k: usize,
    n: usize,
    shifts: &[i32],
    unscale_exp: i32,
) -> Result<GpuMatrix, i32> {
    debug_assert_eq!(a_planes.len(), l_a * m * k);
    debug_assert_eq!(b_planes.len(), l_b * k * n);
    debug_assert_eq!(shifts.len(), l_a * l_b);
    let mut rc: i32 = 0;
    #[cfg(test)]
    let _iso = oz_iso::entry();
    let ptr = unsafe {
        zkml_ozaki_gemm_recombine_dev(
            a_planes.as_ptr(),
            l_a as i32,
            b_planes.as_ptr(),
            l_b as i32,
            m as i32,
            k as i32,
            n as i32,
            shifts.as_ptr(),
            unscale_exp,
            ozaki_chunk(),
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        // A null with rc == 0 would be a kernel bug, not a CUDA error; report it
        // as a distinct code rather than as success-with-no-matrix.
        return Err(if rc == 0 { -1 } else { rc });
    }
    Ok(GpuMatrix::from_device(ptr as usize, m * n))
}

/// `ZKML_OZAKI_CHUNK`: limb-pair planes to materialise on device at once. Unset
/// or unparseable → `0` → the kernel sizes the chunk from its plane budget.
/// Read once; the sweep is an env var so it costs no rebuild of the CUDA.
fn ozaki_chunk() -> i32 {
    static CHUNK: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("ZKML_OZAKI_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// Standalone recombine of DEVICE-RESIDENT int32 limb planes (deliverable #1):
/// `n_pairs = l_a·l_b` planes, plane `p` element `(i,j)` at
/// `d_planes[p*plane_stride + i*row_stride + j]` (compact planes:
/// `plane_stride = m*n`, `row_stride = n`). Returns the recombined `m×n`
/// base-Goldilocks tensor RESIDENT (a [`GpuMatrix`]); `None` on any CUDA error.
/// Same field formula as [`ozaki_gemm_recombine_gpu`].
///
/// # Safety
/// `d_planes` must be a valid device pointer to at least
/// `n_pairs * plane_stride` int32 for the duration of the call.
pub unsafe fn ozaki_recombine_gpu(
    d_planes: *const i32,
    n_pairs: usize,
    m: usize,
    n: usize,
    plane_stride: usize,
    row_stride: usize,
    shifts: &[i32],
    unscale_exp: i32,
) -> Option<GpuMatrix> {
    debug_assert_eq!(shifts.len(), n_pairs);
    let mut rc: i32 = 0;
    #[cfg(test)]
    let _iso = oz_iso::entry();
    let ptr = unsafe {
        zkml_ozaki_recombine_dev(
            d_planes,
            n_pairs as i32,
            m as i32,
            n as i32,
            plane_stride,
            row_stride as i32,
            shifts.as_ptr(),
            unscale_exp,
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        return None;
    }
    Some(GpuMatrix::from_device(ptr as usize, m * n))
}

#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub fn ozaki_gemm_recombine_restrict_dev(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    m: usize,
    k: usize,
    n: usize,
    shifts: &[i32],
    unscale_exp: i32,
    eq: &[Ext],
    collapse_rows: bool,
) -> Option<ResidentRestrictBatch> {
    // Recombine on device → resident witness tensor (m×n), int32 planes never leave.
    let gm =
        ozaki_gemm_recombine_gpu(a_planes, l_a, b_planes, l_b, m, k, n, shifts, unscale_exp).ok()?;
    // Restrict IN PLACE against the resident witness: device→device, no round-trip.
    // `gm` is dropped (freed) at end of scope; its data is consumed by the restrict
    // kernel into the fresh ResidentRestrictBatch buffer before then.
    restrict_batched_resident_dev(&[(&gm, eq, m, n, collapse_rows)]).ok()
}

unsafe extern "C" {
    fn zkml_sha256_chunks(
        h_bytes: *const u8,
        n_records: usize,
        record_len: usize,
        chunk_records: usize,
        out_digests: *mut u8,
    ) -> i32;
    fn zkml_sha256_chunks_dev(
        d_bytes: *const u8,
        n_records: usize,
        record_len: usize,
        chunk_records: usize,
        out_digests: *mut u8,
    ) -> i32;
}

unsafe extern "C" {
    fn zkml_sha256_chunks_pooled(
        h_bytes: *const u8,
        n_records: usize,
        record_len: usize,
        chunk_records: usize,
        out_digests: *mut u8,
    ) -> i32;
}

static SHA_POOL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Pooled variant of [`sha256_chunk_digests`]: same digests (same kernel, same
/// chunk boundaries → bit-identical Fiat-Shamir), but the device scratch is
/// reused across calls instead of allocated+freed per call. Returns `None` on
/// any CUDA error so the caller falls back to the CPU reference.
pub fn sha256_chunk_digests_pooled(
    flat: &[u8],
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
) -> Option<Vec<[u8; 32]>> {
    debug_assert_eq!(flat.len(), n_records * record_len);
    if n_records == 0 {
        return Some(Vec::new());
    }
    let n_chunks = n_records.div_ceil(chunk_records);
    let mut out = vec![0u8; n_chunks * 32];
    let rc = {
        // Serialize access to the shared device scratch. Poisoning is
        // irrelevant (the guarded data is `()`), so recover the guard.
        let _g = SHA_POOL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        unsafe {
            zkml_sha256_chunks_pooled(flat.as_ptr(), n_records, record_len, chunk_records, out.as_mut_ptr())
        }
    };
    if rc != 0 {
        return None;
    }
    Some(
        out.chunks_exact(32)
            .map(|c| {
                let mut d = [0u8; 32];
                d.copy_from_slice(c);
                d
            })
            .collect(),
    )
}

unsafe extern "C" {
    fn zkml_sha256_batched(
        h_bytes: *const u8,
        total_bytes: usize,
        h_offsets: *const usize,
        h_lens: *const usize,
        n_msgs: usize,
        out_digests: *mut u8,
    ) -> i32;
    fn zkml_sha256_batched_pooled(
        h_bytes: *const u8,
        total_bytes: usize,
        h_offsets: *const usize,
        h_lens: *const usize,
        n_msgs: usize,
        out_digests: *mut u8,
    ) -> i32;
}

pub fn sha256_batched_digests(concat: &[u8], offsets: &[usize], lens: &[usize], pooled: bool) -> Option<Vec<[u8; 32]>> {
    debug_assert_eq!(offsets.len(), lens.len(), "one length per message");
    let n_msgs = offsets.len();
    if n_msgs == 0 {
        return Some(Vec::new());
    }
    let mut out = vec![0u8; n_msgs * 32];
    let rc = {
        let _g = SHA_POOL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        unsafe {
            if pooled {
                zkml_sha256_batched_pooled(
                    concat.as_ptr(),
                    concat.len(),
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    n_msgs,
                    out.as_mut_ptr(),
                )
            } else {
                zkml_sha256_batched(
                    concat.as_ptr(),
                    concat.len(),
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    n_msgs,
                    out.as_mut_ptr(),
                )
            }
        }
    };
    if rc != 0 {
        return None;
    }
    Some(
        out.chunks_exact(32)
            .map(|c| {
                let mut d = [0u8; 32];
                d.copy_from_slice(c);
                d
            })
            .collect(),
    )
}

pub fn sha256_chunk_digests(
    flat: &[u8],
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
) -> Option<Vec<[u8; 32]>> {
    debug_assert_eq!(flat.len(), n_records * record_len);
    if n_records == 0 {
        return Some(Vec::new());
    }
    let n_chunks = n_records.div_ceil(chunk_records);
    let mut out = vec![0u8; n_chunks * 32];
    let rc = unsafe {
        zkml_sha256_chunks(flat.as_ptr(), n_records, record_len, chunk_records, out.as_mut_ptr())
    };
    if rc != 0 {
        return None;
    }
    Some(out.chunks_exact(32).map(|c| {
        let mut d = [0u8; 32];
        d.copy_from_slice(c);
        d
    }).collect())
}

/// Residency variant (GPU_PIPELINE Scope C): the flat reveal buffer is ALREADY
/// device-resident (produced by a GPU reveal-build); hash it in place and bring
/// back only the digests: no O(weight) host<->device copy. Same digests as
/// `sha256_chunk_digests`. `d_bytes` must point to `n_records * record_len`
/// device bytes. This is the seam the reveal-build offload lands on.
///
/// # Safety
/// `d_bytes` must be a valid device pointer to at least `n_records*record_len`
/// bytes for the duration of the call.
pub unsafe fn sha256_chunk_digests_dev(
    d_bytes: *const u8,
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
) -> Option<Vec<[u8; 32]>> {
    if n_records == 0 {
        return Some(Vec::new());
    }
    let n_chunks = n_records.div_ceil(chunk_records);
    let mut out = vec![0u8; n_chunks * 32];
    let rc = unsafe {
        zkml_sha256_chunks_dev(d_bytes, n_records, record_len, chunk_records, out.as_mut_ptr())
    };
    if rc != 0 {
        return None;
    }
    Some(out.chunks_exact(32).map(|c| {
        let mut d = [0u8; 32];
        d.copy_from_slice(c);
        d
    }).collect())
}

unsafe extern "C" {
    // Upload a raw byte buffer to the device ONCE (resident until freed); the
    // reveal absorb re-hashes it every step with no re-upload. Distinct from
    // `zkml_gl2_register` (uint64 elements): this owns the reveal absorb's own
    // residency lifetime in cuda/keccak_merkle.cu. nullptr on failure.
    fn zkml_sha256_register_bytes(h_bytes: *const u8, n: usize) -> *const u8;
    fn zkml_sha256_free_bytes(d: *const u8);
}

/// A raw byte buffer resident on the GPU: uploaded ONCE, re-hashed in place by
/// the reveal absorb every step (no re-upload). Frees the device buffer on drop.
/// The reveal-absorb analog of [`GpuMatrix`] (bytes, not uint64 elements).
pub struct GpuBytes {
    ptr: usize, // device pointer, held as usize so the handle is Send
    len: usize, // total bytes resident
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI (never
// dereferenced on the host); MOVING the handle across threads is fine, which is
// exactly what `Send` grants and all this justification covers.
//
// `Sync` is deliberately NOT implemented. It would additionally permit two
// threads to hold `&Self` and launch kernels against the SAME allocation
// concurrently, which this comment never justified and which nothing in the repo
// needs: `cargo check --features cuda_kernels --lib --tests` is clean without
// it. Relevant because the cuda test suite currently SIGSEGVs or hangs when run
// multi-threaded (see SESSION_LOG "the GPU test suite is not safe to run
// multi-threaded"); an over-broad `Sync` is precisely the kind of thing that
// would let such a hazard reach production, and `GpuPipeline`'s ops all take
// `&mut self`, so the borrow checker already prevents concurrent use there.
unsafe impl Send for GpuBytes {}

impl GpuBytes {
    /// Upload a flat byte buffer to the GPU (resident until dropped). `None` on an
    /// empty buffer or a CUDA allocation/copy failure.
    pub fn register(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        let p = unsafe { zkml_sha256_register_bytes(bytes.as_ptr(), bytes.len()) };
        if p.is_null() {
            None
        } else {
            Some(GpuBytes { ptr: p as usize, len: bytes.len() })
        }
    }
}

impl Drop for GpuBytes {
    fn drop(&mut self) {
        unsafe { zkml_sha256_free_bytes(self.ptr as *const u8) };
    }
}

static RESIDENT_REVEAL_CACHE: std::sync::OnceLock<std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuBytes>>> =
    std::sync::OnceLock::new();

fn resident_reveal_cache() -> &'static std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuBytes>> {
    RESIDENT_REVEAL_CACHE.get_or_init(|| std::sync::Mutex::new(crate::sumcheck_ext::ResidencyCache::default()))
}

pub fn reveal_digests_resident_cached(
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
    key: (usize, usize, u64),
    make_flat: impl FnOnce() -> Vec<u8>,
) -> Option<Vec<[u8; 32]>> {
    if n_records == 0 {
        return Some(Vec::new());
    }

    let handle: std::sync::Arc<GpuBytes> = {
        let mut cache = resident_reveal_cache().lock().ok()?;
        cache.get_or_promote(key, || GpuBytes::register(&make_flat()).map(std::sync::Arc::new))?
    };
    debug_assert_eq!(handle.len, n_records * record_len, "resident reveal size mismatch");
    unsafe { sha256_chunk_digests_dev(handle.ptr as *const u8, n_records, record_len, chunk_records) }
}

/// `ZKML_GPU_XFER_PINNED`, read once. `all` drops the floors, for gates only.
pub(crate) fn xfer_pinned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("ZKML_GPU_XFER_PINNED").as_deref() == Ok("all") {
            unsafe { zkml_xfer_set_floors(1, 1) };
        }
        zkml_reduction::runtime::flag("ZKML_GPU_XFER_PINNED")
    })
}

/// D->H of `n` u64, by the path the flag names. 0 on success.
unsafe fn gl2_download_by_flag(d: *const u64, h: *mut u64, n: usize) -> i32 {
    unsafe {
        if xfer_pinned() {
            zkml_gl2_download_pinned(d, h, n)
        } else {
            zkml_gl2_download(d, h, n)
        }
    }
}

/// A base Goldilocks matrix (rows×cols, row-major) resident on the GPU: uploaded
/// ONCE (at commit), restricted by GF(p²) eq-vectors every token with only the
/// small vector transferred. Frees the device buffer on drop. The device-
/// residency design pin behind cheap per-token weight opens (WS6).
pub struct GpuMatrix {
    ptr: usize, // device pointer, held as usize so the handle is Send
    len: usize, // total elements (a flat buffer; the shape is given at restrict)
    secret: bool, // zeroed on drop (R-SC3)
    /// `Some`: the buffer belongs to that owner (an arena); drop frees nothing.
    owner: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// Set once by `release_now`: scrubbed and freed early; drop does nothing.
    released: std::sync::atomic::AtomicBool,
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI (never
// dereferenced on the host); MOVING the handle across threads is fine, which is
// exactly what `Send` grants and all this justification covers.
//
// `Sync` is deliberately NOT implemented. It would additionally permit two
// threads to hold `&Self` and launch kernels against the SAME allocation
// concurrently, which this comment never justified and which nothing in the repo
// needs: `cargo check --features cuda_kernels --lib --tests` is clean without
// it. Relevant because the cuda test suite currently SIGSEGVs or hangs when run
// multi-threaded (see SESSION_LOG "the GPU test suite is not safe to run
// multi-threaded"); an over-broad `Sync` is precisely the kind of thing that
// would let such a hazard reach production, and `GpuPipeline`'s ops all take
// `&mut self`, so the borrow checker already prevents concurrent use there.
unsafe impl Send for GpuMatrix {}

impl GpuMatrix {
    /// Upload a flat base buffer to the GPU (resident until dropped). The 2D
    /// shape is supplied at `restrict`: the SAME committed weight is reshaped
    /// differently by the matmul restriction vs the Ligero open, so residency is
    /// per-buffer, not per-shape.
    pub fn register(m: &[u64]) -> Option<Self> {
        let p = unsafe {
            if xfer_pinned() {
                zkml_gl2_register_pinned(m.as_ptr(), m.len())
            } else {
                zkml_gl2_register(m.as_ptr(), m.len())
            }
        };
        if p.is_null() {
            None
        } else {
            Some(GpuMatrix { ptr: p as usize, len: m.len(), secret: false, owner: None, released: Default::default() })
        }
    }

    /// Wrap an EXISTING device buffer (a plain `cudaMalloc` of `len` canonical-u64
    /// Goldilocks, e.g. the output of the on-device Ozaki-I recombine) as a
    /// resident handle. Freed via `zkml_gl2_free` on drop, exactly like a
    /// [`register`](Self::register)ed buffer: so a recombined witness tensor is a
    /// first-class resident matrix the downstream restriction restricts in place.
    pub(crate) fn from_device(ptr: usize, len: usize) -> Self {
        GpuMatrix { ptr, len, secret: false, owner: None, released: Default::default() }
    }

    /// A view of `len` u64 at `ptr` inside a buffer that `owner` keeps alive
    /// (the forward module's arena). Drop frees and scrubs nothing: the owner
    /// scrubs and frees when its last holder drops.
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn borrowed(ptr: usize, len: usize, owner: std::sync::Arc<dyn std::any::Any + Send + Sync>) -> Self {
        GpuMatrix { ptr, len, secret: false, owner: Some(owner), released: Default::default() }
    }

    /// As `from_device`, for secret-derived data: zeroed and synced before the
    /// free on every drop path, unwinding included.
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn from_device_secret(ptr: usize, len: usize) -> Self {
        GpuMatrix { ptr, len, secret: true, owner: None, released: Default::default() }
    }

    /// Mark a sole-owner buffer secret (zeroed before the free). The flag is set
    /// before any clone shares the handle; borrowed slab matrices are refused.
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn set_secret(&mut self) {
        assert!(self.owner.is_none(), "GpuMatrix::set_secret refused on a borrowed slab matrix");
        self.secret = true;
    }

    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn is_secret(&self) -> bool {
        self.secret
    }

    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn len_u64(&self) -> usize {
        self.len
    }

    /// The raw device pointer, for the 1:1 port's read-only views.
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn dev_ptr(&self) -> *const u64 {
        self.assert_live();
        self.ptr as *const u64
    }

    #[track_caller]
    pub fn download_u64(&self) -> Result<Vec<u64>, i32> {
        self.assert_live();
        #[cfg(test)]
        if self.secret {
            secret_dl::note(std::panic::Location::caller(), self.len);
        }
        let mut h = crate::backend::d2h_dest::<u64>(self.len);
        let rc = unsafe { gl2_download_by_flag(self.ptr as *const u64, h.as_mut_ptr(), self.len) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(h)
    }

    /// Restrict the resident buffer, viewed as `rows × cols` row-major, by `eq`
    /// (see [`restrict_gl2`]); only `eq`/out transfer, the buffer stays on the GPU.
    pub fn restrict(&self, eq: &[Ext], rows: usize, cols: usize, collapse_rows: bool) -> Result<Vec<Ext>, i32> {
        self.assert_live();
        assert_eq!(rows * cols, self.len, "restrict shape must match the resident buffer");
        let (n_eq, n_out) = if collapse_rows { (rows, cols) } else { (cols, rows) };
        assert_eq!(eq.len(), n_eq);
        let eq_flat: Vec<u64> = eq.iter().flat_map(ext_u64s).collect();
        let mut out_flat = crate::backend::d2h_dest::<u64>(n_out * EXT_DEGREE);
        #[cfg(test)]
        let _rl = restrict_test_lock();
        let rc = unsafe {
            zkml_gl2_restrict_dev(self.ptr as *const u64, eq_flat.as_ptr(), out_flat.as_mut_ptr(), rows, cols, collapse_rows as i32)
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(out_flat
            .chunks_exact(EXT_DEGREE)
            .map(ext_of_u64s)
            .collect())
    }
}

impl GpuMatrix {
    fn assert_live(&self) {
        assert!(!self.released.load(std::sync::atomic::Ordering::Acquire), "GpuMatrix read after release_now");
    }

    /// Whether `release_now` freed this buffer.
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn is_released(&self) -> bool {
        self.released.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Scrub (secret) and free the device block now, through a shared handle.
    /// Every later read of this handle panics; an arena view frees nothing.
    /// Returns the bytes freed.
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn release_now(&self) -> usize {
        if self.owner.is_some() || self.ptr == 0 {
            return 0;
        }
        if self.released.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return 0;
        }
        self.scrub_free();
        self.len * 8
    }

    fn scrub_free(&self) {
        let mut scrubbed = false;
        if self.secret && self.ptr != 0 {
            let s = crate::gpu1to1::k2::Stream::main().raw();
            // SAFETY: `ptr` is a live allocation of `len` u64 on legacy stream 0.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset_async(self.ptr as *mut _, 0, self.len * 8, s) };
            if rc != 0 {
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_clear_error() };
                crate::gpu1to1::k2::count_mismatched("free.scrub_memset.matrix");
            } else {
                scrubbed = true;
            }
            #[cfg(test)]
            SCRUB_READBACK.with(|c| *c.borrow_mut() = self.download_u64_raw().ok());
        }
        unsafe {
            if scrubbed {
                zkml_gl2_free_scrubbed(self.ptr as *mut u64);
            } else {
                zkml_gl2_free(self.ptr as *mut u64);
            }
        }
    }

    #[cfg(test)]
    fn download_u64_raw(&self) -> Result<Vec<u64>, i32> {
        let mut h = crate::backend::d2h_dest::<u64>(self.len);
        let rc = unsafe { gl2_download_by_flag(self.ptr as *const u64, h.as_mut_ptr(), self.len) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(h)
    }
}

impl Drop for GpuMatrix {
    fn drop(&mut self) {
        if self.owner.is_some() || *self.released.get_mut() {
            return;
        }
        self.scrub_free();
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: the block as read back after the scrub, before the free.
    pub(crate) static SCRUB_READBACK: std::cell::RefCell<Option<Vec<u64>>> = const { std::cell::RefCell::new(None) };
}

static RESIDENT_OPERAND_CACHE: std::sync::OnceLock<std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuMatrix>>> =
    std::sync::OnceLock::new();

fn resident_operand_cache() -> &'static std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuMatrix>> {
    RESIDENT_OPERAND_CACHE.get_or_init(|| std::sync::Mutex::new(crate::sumcheck_ext::ResidencyCache::default()))
}

/// `(operand handles, operand bytes, reveal handles, reveal bytes)` now resident.
pub fn resident_cache_stats() -> (usize, usize, usize, usize) {
    let o = resident_operand_cache().lock().map(|c| c.resident_stats(|m| 8 * m.len)).unwrap_or((0, 0));
    let r = resident_reveal_cache().lock().map(|c| c.resident_stats(|b| b.len)).unwrap_or((0, 0));
    (o.0, o.1, r.0, r.1)
}

/// Drop the process-wide resident operand and reveal copies (a memory release:
/// a later use re-promotes on its second sighting, the values do not change).
pub fn clear_resident_caches() {
    if let Ok(mut c) = resident_operand_cache().lock() {
        c.clear();
    }
    if let Ok(mut c) = resident_reveal_cache().lock() {
        c.clear();
    }
}

/// Restrict a base weight from a DEVICE-RESIDENT `GpuMatrix`, registering it once
/// (on the buffer's second sighting) and reusing it thereafter. `ptr`/`fp` are
/// the source buffer's stable identity (address + [`crate::sumcheck_ext::resident_fingerprint`]).
/// Returns `Some(out)` when served from a resident handle, `None` on the first
/// sighting or a register/restrict failure (caller runs the CPU restrict).
/// Bit-exact with `restrict_gl2`/`restrict_base_by_ext` (same base×ext GEMV,
/// gated by `gl2_restrict_matches_cpu`).
pub fn restrict_base_resident_cached(
    m: &[Goldilocks],
    eq: &[Ext],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    ptr: usize,
    fp: u64,
) -> Option<Vec<Ext>> {
    let key = (ptr, m.len(), fp);

    let handle: std::sync::Arc<GpuMatrix> = {
        let mut cache = resident_operand_cache().lock().ok()?;
        cache.get_or_promote(key, || {
            let u: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
            GpuMatrix::register(&u).map(std::sync::Arc::new)
        })?
    };
    handle.restrict(eq, rows, cols, collapse_rows).ok()
}

/// Batched restrict over resident matrices: each request is
/// `(matrix, eq, rows, cols, collapse_rows)` (same axis convention as
/// [`GpuMatrix::restrict`] / [`restrict_gl2`]). Runs all N restricts in ONE
/// launch set and returns N output vectors in request order. Bit-identical to N
/// separate [`GpuMatrix::restrict`] calls (same base×ext GEMV kernels). `Err` on
/// any CUDA error so the caller falls back to the CPU restrict.
pub fn restrict_batched_resident(
    reqs: &[(&GpuMatrix, &[Ext], usize, usize, bool)],
) -> Result<Vec<Vec<Ext>>, i32> {
    if reqs.is_empty() {
        return Ok(Vec::new());
    }
    let n = reqs.len();
    let mut d_ms: Vec<*const u64> = Vec::with_capacity(n);
    let mut rows: Vec<u32> = Vec::with_capacity(n);
    let mut cols: Vec<u32> = Vec::with_capacity(n);
    let mut collapse: Vec<i32> = Vec::with_capacity(n);
    let mut eqs_flat: Vec<u64> = Vec::new();
    let mut out_lens: Vec<usize> = Vec::with_capacity(n);
    let mut total_out = 0usize;
    for &(gm, eq, r, c, cr) in reqs {
        assert_eq!(r * c, gm.len, "restrict shape must match the resident buffer");
        let (n_eq, n_out) = if cr { (r, c) } else { (c, r) };
        assert_eq!(eq.len(), n_eq, "eq length must match the collapsed axis");
        d_ms.push(gm.ptr as *const u64);
        rows.push(r as u32);
        cols.push(c as u32);
        collapse.push(cr as i32);
        for e in eq {
            eqs_flat.extend(ext_u64s(e));
        }
        out_lens.push(n_out);
        total_out += n_out * EXT_DEGREE;
    }
    let mut out_flat = crate::backend::d2h_dest::<u64>(total_out);
    #[cfg(test)]
    let _rl = restrict_test_lock();
    let rc = unsafe {
        zkml_gl2_restrict_batched(
            d_ms.as_ptr(),
            eqs_flat.as_ptr(),
            out_flat.as_mut_ptr(),
            rows.as_ptr(),
            cols.as_ptr(),
            collapse.as_ptr(),
            n,
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let mut outs = Vec::with_capacity(n);
    let mut off = 0usize;
    for &n_out in &out_lens {
        let slice = &out_flat[off..off + n_out * EXT_DEGREE];
        outs.push(
            slice
                .chunks_exact(EXT_DEGREE)
                .map(ext_of_u64s)
                .collect(),
        );
        off += n_out * EXT_DEGREE;
    }
    Ok(outs)
}

pub fn restrict_batched_resident_cached(
    items: &[(&[Goldilocks], &[Ext], usize, usize, bool, usize, u64)],
) -> Option<Vec<Vec<Ext>>> {
    if items.is_empty() {
        return Some(Vec::new());
    }

    let handles: Vec<std::sync::Arc<GpuMatrix>> = {
        let mut cache = resident_operand_cache().lock().ok()?;
        let opts: Vec<Option<std::sync::Arc<GpuMatrix>>> = items
            .iter()
            .map(|&(m, _eq, _r, _c, _cr, ptr, fp)| {
                let key = (ptr, m.len(), fp);
                cache.get_or_promote(key, || {
                    let u: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
                    GpuMatrix::register(&u).map(std::sync::Arc::new)
                })
            })
            .collect();
        if opts.iter().all(|o| o.is_some()) {
            opts.into_iter().map(|o| o.unwrap()).collect()
        } else {
            return None;
        }
    };
    let reqs: Vec<(&GpuMatrix, &[Ext], usize, usize, bool)> = items
        .iter()
        .zip(&handles)
        .map(|(&(_m, eq, r, c, cr, _p, _f), h)| (h.as_ref(), eq, r, c, cr))
        .collect();
    restrict_batched_resident(&reqs).ok()
}

// ===========================================================================
// LANE B: device-OUTPUT batched restrict (Stage-2 prep for the resident seam).
//
// `restrict_batched_resident` (above) runs N restricts in one launch set but
// copies ALL outputs back to the HOST. For the resident restrict->sum-check
// seam, the restricted ext operands must STAY on the device: fed straight into
// a device sum-check init (Lane A's `zkml_gl2_bsc_init_dev`) with no D->H/H->D
// round-trip. `restrict_batched_resident_dev` is the device-output twin: same
// batched kernels, but the N outputs land in ONE contiguous device buffer,
// wrapped in a resident handle the Stage-2 fused caller hands straight to the
// device sum-check init. (Not wired into stark::attn::ext here: that's Stage 2.)
// ===========================================================================

/// The output of a device-OUTPUT batched restrict: the N restricted ext operands
/// held RESIDENT in one contiguous device buffer, so a device sum-check init can
/// consume them with no D->H/H->D. Instance `i` occupies `2*out_len(i)` u64 at
/// u64 `offset(i)` into the buffer (a prefix sum over the batch). Owns the device
/// allocation; frees it on drop (mirrors [`GpuMatrix`] ownership).
pub struct ResidentRestrictBatch {
    ptr: usize,           // device pointer to the contiguous output buffer (Send-safe usize)
    offsets: Vec<usize>,  // per-instance u64 offset into the buffer
    out_lens: Vec<usize>, // per-instance output length in GF(p²) elements
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI (never
// dereferenced on the host); MOVING the handle across threads is fine, which is
// exactly what `Send` grants and all this justification covers.
//
// `Sync` is deliberately NOT implemented. It would additionally permit two
// threads to hold `&Self` and launch kernels against the SAME allocation
// concurrently, which this comment never justified and which nothing in the repo
// needs: `cargo check --features cuda_kernels --lib --tests` is clean without
// it. Relevant because the cuda test suite currently SIGSEGVs or hangs when run
// multi-threaded (see SESSION_LOG "the GPU test suite is not safe to run
// multi-threaded"); an over-broad `Sync` is precisely the kind of thing that
// would let such a hazard reach production, and `GpuPipeline`'s ops all take
// `&mut self`, so the borrow checker already prevents concurrent use there.
unsafe impl Send for ResidentRestrictBatch {}

impl ResidentRestrictBatch {
    /// Number of restricted instances in the buffer.
    pub fn len(&self) -> usize {
        self.out_lens.len()
    }
    /// True when the batch is empty (no instances).
    pub fn is_empty(&self) -> bool {
        self.out_lens.is_empty()
    }
    /// Device pointer to the base of the contiguous output buffer.
    pub fn device_ptr(&self) -> *const u64 {
        self.ptr as *const u64
    }
    /// Device pointer to instance `i`'s restricted operand (start of its slice) ,
    /// hand this to a device sum-check init (`zkml_gl2_bsc_init_dev`).
    pub fn instance_ptr(&self, i: usize) -> *const u64 {
        unsafe { (self.ptr as *const u64).add(self.offsets[i]) }
    }
    /// u64 offset of instance `i` into the buffer.
    pub fn offset(&self, i: usize) -> usize {
        self.offsets[i]
    }
    /// Output length (in GF(p²) elements) of instance `i`.
    pub fn out_len(&self, i: usize) -> usize {
        self.out_lens[i]
    }
    /// Download the whole buffer and split it into the N per-instance operand
    /// vectors (validation / Lane B gate; the Stage-2 seam never leaves the GPU).
    pub fn download(&self) -> Result<Vec<Vec<Ext>>, i32> {
        let total: usize = self.out_lens.iter().map(|&n| n * EXT_DEGREE).sum();
        let mut host = crate::backend::d2h_dest::<u64>(total);
        let rc = unsafe { gl2_download_by_flag(self.ptr as *const u64, host.as_mut_ptr(), total) };
        if rc != 0 {
            return Err(rc);
        }
        let mut outs = Vec::with_capacity(self.out_lens.len());
        for (i, &n_out) in self.out_lens.iter().enumerate() {
            let off = self.offsets[i];
            let slice = &host[off..off + n_out * EXT_DEGREE];
            outs.push(
                slice
                    .chunks_exact(EXT_DEGREE)
                    .map(ext_of_u64s)
                    .collect(),
            );
        }
        Ok(outs)
    }
}

impl Drop for ResidentRestrictBatch {
    fn drop(&mut self) {
        unsafe { zkml_gl2_free(self.ptr as *mut u64) };
    }
}

/// Device-OUTPUT batched restrict over resident matrices: same request shape as
/// [`restrict_batched_resident`]: each `(matrix, eq, rows, cols, collapse_rows)`
///: and the SAME one-launch-set batched kernels, but the N outputs are left in
/// ONE contiguous DEVICE buffer (returned as a [`ResidentRestrictBatch`]) instead
/// of copied to the host. The buffer's per-instance contents are bit-identical to
/// [`restrict_batched_resident`] / N× `restrict_base_by_ext` (gated by
/// `restrict_batched_resident_dev_matches_cpu`); the only difference is residency
/// (Stage-2 hands the handle straight to a device sum-check init). `Err` on any
/// CUDA error so the caller can fall back to the host path.
pub fn restrict_batched_resident_dev(
    reqs: &[(&GpuMatrix, &[Ext], usize, usize, bool)],
) -> Result<ResidentRestrictBatch, i32> {
    if reqs.is_empty() {
        return Ok(ResidentRestrictBatch { ptr: 0, offsets: Vec::new(), out_lens: Vec::new() });
    }
    let n = reqs.len();
    let mut d_ms: Vec<*const u64> = Vec::with_capacity(n);
    let mut rows: Vec<u32> = Vec::with_capacity(n);
    let mut cols: Vec<u32> = Vec::with_capacity(n);
    let mut collapse: Vec<i32> = Vec::with_capacity(n);
    let mut eqs_flat: Vec<u64> = Vec::new();
    let mut out_lens: Vec<usize> = Vec::with_capacity(n);
    for &(gm, eq, r, c, cr) in reqs {
        assert_eq!(r * c, gm.len, "restrict shape must match the resident buffer");
        let (n_eq, n_out) = if cr { (r, c) } else { (c, r) };
        assert_eq!(eq.len(), n_eq, "eq length must match the collapsed axis");
        d_ms.push(gm.ptr as *const u64);
        rows.push(r as u32);
        cols.push(c as u32);
        collapse.push(cr as i32);
        for e in eq {
            eqs_flat.extend(ext_u64s(e));
        }
        out_lens.push(n_out);
    }
    let mut offsets = vec![0usize; n];
    let mut rc: i32 = 0;
    #[cfg(test)]
    let _rl = restrict_test_lock();
    let d_out = unsafe {
        zkml_gl2_restrict_batched_dev(
            d_ms.as_ptr(),
            eqs_flat.as_ptr(),
            rows.as_ptr(),
            cols.as_ptr(),
            collapse.as_ptr(),
            n,
            offsets.as_mut_ptr(),
            &mut rc as *mut i32,
        )
    };
    if d_out.is_null() {
        return Err(if rc != 0 { rc } else { -1 });
    }
    Ok(ResidentRestrictBatch { ptr: d_out as usize, offsets, out_lens })
}

#[allow(clippy::type_complexity)]
pub fn restrict2_batched_prove_ext_gpu(
    f_reqs: &[(&[Goldilocks], &[Ext], usize, usize, bool)],
    g_reqs: &[(&[Goldilocks], &[Ext], usize, usize, bool)],
    claimed_sums: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> Option<(Vec<Ext>, crate::sumcheck_ext::BatchInstancesExtProof)> {
    use crate::goldilocks::challenge_goldilocks2;
    let m = f_reqs.len();
    if m == 0 || g_reqs.len() != m || claimed_sums.len() != m {
        return None;
    }
    // Surviving sum-check axis length (uniform across instances).
    let out_len = { let r = &f_reqs[0]; if r.4 { r.3 } else { r.2 } };
    if out_len == 0 || !out_len.is_power_of_two() {
        return None;
    }
    let n = out_len.trailing_zeros() as usize;
    // Register bases resident (v1: per-call), then dev-output batched restrict.
    let register_all = |reqs: &[(&[Goldilocks], &[Ext], usize, usize, bool)]| -> Option<Vec<GpuMatrix>> {
        reqs.iter()
            .map(|r| { let u: Vec<u64> = r.0.iter().map(|&e| to_u64(e)).collect(); GpuMatrix::register(&u) })
            .collect()
    };
    let f_mats = register_all(f_reqs)?;
    let g_mats = register_all(g_reqs)?;
    let f_dev: Vec<(&GpuMatrix, &[Ext], usize, usize, bool)> =
        f_reqs.iter().zip(&f_mats).map(|(r, gm)| (gm, r.1, r.2, r.3, r.4)).collect();
    let g_dev: Vec<(&GpuMatrix, &[Ext], usize, usize, bool)> =
        g_reqs.iter().zip(&g_mats).map(|(r, gm)| (gm, r.1, r.2, r.3, r.4)).collect();
    let f_batch = restrict_batched_resident_dev(&f_dev).ok()?;
    let g_batch = restrict_batched_resident_dev(&g_dev).ok()?;
    // ALL fallible GPU setup BEFORE touching the transcript: the dev-output
    // restrict packs instances contiguously (uniform out_len) so the batch's base
    // pointer IS the m·2ⁿ buffer `bsc_init_dev` expects. A `None` here leaves the
    // transcript untouched → the caller's CPU fallback stays bit-correct.
    let ctx = unsafe { zkml_gl2_bsc_init_dev(f_batch.device_ptr(), g_batch.device_ptr(), m, n) };
    if ctx.is_null() {
        return None;
    }
    // BIND THE CLAIMS BEFORE THE RLC CHALLENGE: byte-for-byte the absorb
    // `prove_batch_instances_ext` (and `verify_batch_instances_ext`) performs, in
    // the same order, so α lands at the SAME transcript point as the CPU path
    // (operand build has no transcript interaction). From here we are committed:
    // any residual FFI error asserts (as the host GPU path does), not falls back.
    for v in claimed_sums {
        transcript.absorb_field_elements(&ext_coords(v));
    }
    let alpha = challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = Ext::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }
    let powers_flat: Vec<u64> = powers.iter().flat_map(ext_u64s).collect();
    let rc = unsafe { zkml_gl2_bsc_set_powers(ctx, powers_flat.as_ptr()) };
    assert_eq!(rc, 0, "gl2 batched set_powers failed (rc={rc})");
    Some(bsc_run_from_ctx(ctx, m, out_len, transcript))
}

pub fn restrict_gl2(
    m: &[u64],
    eq: &[Ext],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
) -> Result<Vec<Ext>, i32> {
    assert_eq!(m.len(), rows * cols);
    let (n_eq, n_out) = if collapse_rows { (rows, cols) } else { (cols, rows) };
    assert_eq!(eq.len(), n_eq);
    let eq_flat: Vec<u64> = eq.iter().flat_map(ext_u64s).collect();
    let mut out_flat = crate::backend::d2h_dest::<u64>(n_out * EXT_DEGREE);
    #[cfg(test)]
    let _rl = restrict_test_lock();
    let rc = unsafe {
        zkml_gl2_restrict_host(m.as_ptr(), eq_flat.as_ptr(), out_flat.as_mut_ptr(), rows, cols, collapse_rows as i32)
    };
    if rc != 0 {
        return Err(rc);
    }
    Ok(out_flat
        .chunks_exact(EXT_DEGREE)
        .map(ext_of_u64s)
        .collect())
}

pub fn eval_base_at_ext_gpu(evals: &[u64], point: &[Ext]) -> Result<Ext, i32> {
    let n = point.len();
    assert_eq!(evals.len(), 1usize << n, "evals must be 2^|point|");
    if n == 0 {
        return Ok(lift(Goldilocks::from(evals[0])));
    }
    let kc = n / 2;
    let cols = 1usize << kc;
    let rows = 1usize << (n - kc);
    let eq_lo = eq_evals_gl2(&point[..kc]); // len cols (ext)
    let eq_hi = eq_evals_gl2(&point[kc..]); // len rows (ext)
    let g = restrict_gl2(evals, &eq_lo, rows, cols, false)?;
    Ok(g.iter().zip(eq_hi.iter()).fold(Ext::zero(), |acc, (&gr, &e)| acc + gr * e))
}

/// Evaluate a base multilinear at MANY GF(p²) points, registering it device-
/// resident ONCE (a single H2D of the whole buffer) and restricting per point ,
/// so the O(2ⁿ) upload is shared across the (typically 2) cast claim points.
/// `None` on any CUDA error (caller falls back to CPU). Bit-exact per point with
/// [`eval_base_at_ext_gpu`].
pub fn eval_base_at_ext_multi_gpu(evals: &[u64], points: &[Vec<Ext>]) -> Option<Vec<Ext>> {
    let n = match points.first() {
        Some(p) => p.len(),
        None => return Some(Vec::new()),
    };
    assert_eq!(evals.len(), 1usize << n, "evals must be 2^|point|");
    if n == 0 {
        let v = lift(Goldilocks::from(evals[0]));
        return Some(vec![v; points.len()]);
    }
    let kc = n / 2;
    let cols = 1usize << kc;
    let rows = 1usize << (n - kc);
    let gm = GpuMatrix::register(evals)?;
    let mut out = Vec::with_capacity(points.len());
    for p in points {
        debug_assert_eq!(p.len(), n, "all points must share arity");
        let eq_lo = eq_evals_gl2(&p[..kc]);
        let eq_hi = eq_evals_gl2(&p[kc..]);
        let g = gm.restrict(&eq_lo, rows, cols, false).ok()?;
        out.push(g.iter().zip(eq_hi.iter()).fold(Ext::zero(), |acc, (&gr, &e)| acc + gr * e));
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Lane C (Stage 3a): batched multi-cast RESIDENT `cast.evals`.
//
// `eval_base_at_ext_multi_gpu` shares ONE upload across the points of a single
// call, but frees the buffer at call end: so a STABLE master weight cast at
// EVERY step (and re-cast for the projection AND the forward within a step)
// re-uploads its whole 2^24 buffer each time. This entry reuses the operand
// residency cache (`RESIDENT_OPERAND_CACHE`, shared with
// `restrict_base_resident_cached`): a buffer promotes to a device-resident
// `GpuMatrix` on its SECOND identical sighting and is restricted on-resident
// thereafter: so a stable master pays its H2D once, ever, across casts/steps.
//
// residency-cache split (identical to the operand-build cache):
//   - STABLE weight (same buffer, same content every step): 1st sighting misses
//     (one-shot local upload, freed at call end); 2nd+ sightings HIT the cache
//     → served resident, NO re-upload. So a master cast twice per step is
//     resident from its second appearance on.
//   - FRESH per-step activation (content/fp changes each step → never 2nd-
//     sighted): always a one-shot local upload, restricted per point in the
//     call, then freed: i.e. "upload once" per call, never left resident.
// Either way each point's restrict+combine is the same base×ext GEMV as
// `eval_base_at_ext_gpu`, so the per-point claim is bit-exact regardless of
// which handle (resident or one-shot) served it.
// ---------------------------------------------------------------------------

/// Evaluate a base multilinear at MANY GF(p²) points, reusing the operand
/// residency cache so a STABLE buffer (a committed master weight) is uploaded
/// ONCE across casts/steps and restricted on-resident every time thereafter
/// (2nd-sighting promotion, shared with [`restrict_base_resident_cached`]);
/// a FRESH buffer uploads once for this call and is freed at the end. `evals`
/// is the BASE-field tensor (so its `(ptr,len,fingerprint)` identity keys the
/// cache). Bit-exact per point with [`eval_base_at_ext_gpu`] /
/// `sumcheck_ext::eval_base_at_ext` (same base×ext GEMV + `eq_hi` reduction),
/// gated by `cast_evals_resident_matches_cpu`. `None` on any CUDA/cache error
/// (caller falls back to the CPU multi-eval).
pub fn eval_base_at_ext_multi_resident(
    evals: &[Goldilocks],
    points: &[Vec<Ext>],
) -> Option<Vec<Ext>> {
    let n = match points.first() {
        Some(p) => p.len(),
        None => return Some(Vec::new()),
    };
    assert_eq!(evals.len(), 1usize << n, "evals must be 2^|point|");
    if n == 0 {
        let v = lift(Goldilocks::from(to_u64(evals[0])));
        return Some(vec![v; points.len()]);
    }
    let kc = n / 2;
    let cols = 1usize << kc;
    let rows = 1usize << (n - kc);

    // Resolve a device handle: prefer the residency cache (a stable buffer is
    // served resident from its 2nd sighting, NO re-upload); on a cache miss
    // (first sighting or a fresh operand) register a ONE-SHOT handle for this
    // call so the upload is still shared across the points here. The cache lock
    // is released before any GPU work (register/restrict), never held across a
    // device-serialized call.
    let ptr = evals.as_ptr() as usize;
    let fp = crate::sumcheck_ext::resident_fingerprint(evals);
    let key = (ptr, evals.len(), fp);
    let handle: std::sync::Arc<GpuMatrix> = {
        let cached = {
            let mut cache = resident_operand_cache().lock().ok()?;
            cache.get_or_promote(key, || {
                let u: Vec<u64> = evals.iter().map(|&e| to_u64(e)).collect();
                GpuMatrix::register(&u).map(std::sync::Arc::new)
            })
        };
        match cached {
            Some(h) => h,
            None => {
                // First sighting / fresh operand: one-shot upload for this call.
                let u: Vec<u64> = evals.iter().map(|&e| to_u64(e)).collect();
                std::sync::Arc::new(GpuMatrix::register(&u)?)
            }
        }
    };

    // Precompute the per-point eq factors: eq_lo (bound by the low kc bits, the
    // GEMV weights) and eq_hi (the outer host-side reduction). Then run ALL the
    // points' inner restricts (same resident matrix, differing eq_lo) in ONE
    // batched launch: the per-point restrict of `eval_base_at_ext_multi_gpu`
    // collapsed to a single `restrict_batched_resident` (N launch/sync sets → 1),
    // bit-exact with N `GpuMatrix::restrict` calls (gated by
    // `restrict_batched_resident_matches_cpu`). A batch failure falls back to the
    // per-point loop so a CUDA hiccup never changes the claim values.
    let eq_los: Vec<Vec<Ext>> = points.iter().map(|p| eq_evals_gl2(&p[..kc])).collect();
    let eq_his: Vec<Vec<Ext>> = points.iter().map(|p| eq_evals_gl2(&p[kc..])).collect();
    #[inline]
    fn combine(g: &[Ext], eq_hi: &[Ext]) -> Ext {
        g.iter().zip(eq_hi.iter()).fold(Ext::zero(), |acc, (&gr, &e)| acc + gr * e)
    }
    let reqs: Vec<(&GpuMatrix, &[Ext], usize, usize, bool)> =
        eq_los.iter().map(|eq_lo| (handle.as_ref(), eq_lo.as_slice(), rows, cols, false)).collect();
    if let Ok(gs) = restrict_batched_resident(&reqs) {
        return Some(gs.iter().zip(&eq_his).map(|(g, eq_hi)| combine(g, eq_hi)).collect());
    }
    // Fallback: per-point restrict on the resident handle (still no re-upload).
    let mut out = Vec::with_capacity(points.len());
    for (eq_lo, eq_hi) in eq_los.iter().zip(&eq_his) {
        let g = handle.restrict(eq_lo, rows, cols, false).ok()?;
        out.push(combine(&g, eq_hi));
    }
    Some(out)
}

pub fn ligero_commit(padded: &[u64], m_rows: usize, n_enc: usize) -> Result<(Vec<u64>, Vec<[u8; 32]>), i32> {
    assert_eq!(padded.len(), m_rows * n_enc);
    assert!(n_enc.is_power_of_two());
    let tw = twiddles(n_enc);
    let mut encoded = crate::backend::d2h_dest::<u64>(m_rows * n_enc);
    let mut leaves_flat = crate::backend::d2h_dest::<u8>(n_enc * 32);
    let rc = unsafe {
        zkml_ligero_commit(padded.as_ptr(), tw.as_ptr(), m_rows, n_enc, encoded.as_mut_ptr(), leaves_flat.as_mut_ptr())
    };
    if rc != 0 {
        return Err(rc);
    }
    let leaves = leaves_flat
        .chunks_exact(32)
        .map(|c| {
            let mut a = [0u8; 32];
            a.copy_from_slice(c);
            a
        })
        .collect();
    Ok((encoded, leaves))
}

/// [`ligero_commit`] that writes the codeword over its input rows.
pub fn ligero_commit_in_place(buf: &mut [u64], m_rows: usize, n_enc: usize) -> Result<Vec<[u8; 32]>, i32> {
    assert_eq!(buf.len(), m_rows * n_enc);
    assert!(n_enc.is_power_of_two());
    let tw = twiddles(n_enc);
    let mut leaves_flat = vec![0u8; n_enc * 32];
    let p = buf.as_mut_ptr();
    let rc = unsafe {
        zkml_ligero_commit(p as *const u64, tw.as_ptr(), m_rows, n_enc, p, leaves_flat.as_mut_ptr())
    };
    if rc != 0 {
        return Err(rc);
    }
    Ok(leaves_flat
        .chunks_exact(32)
        .map(|c| {
            let mut a = [0u8; 32];
            a.copy_from_slice(c);
            a
        })
        .collect())
}

/// [`ligero_commit`] plus the host encode; `None` leaves are hashed on host.
#[allow(clippy::type_complexity)]
pub fn ligero_commit_or_host(
    padded: &[u64],
    m_rows: usize,
    n_enc: usize,
) -> Result<(Vec<u64>, Option<Vec<[u8; 32]>>), i32> {
    let geom = crate::runtime::flag("ZKML_KERNEL_GEOM");
    ligero_commit_fallback(ligero_commit(padded, m_rows, n_enc), geom, padded, n_enc)
}

#[allow(clippy::type_complexity)]
fn ligero_commit_fallback(
    res: Result<(Vec<u64>, Vec<[u8; 32]>), i32>,
    geom: bool,
    padded: &[u64],
    n_enc: usize,
) -> Result<(Vec<u64>, Option<Vec<[u8; 32]>>), i32> {
    match res {
        Ok((enc, leaves)) => Ok((enc, Some(leaves))),
        Err(rc) if !geom => Err(rc),
        Err(rc) => {
            let mut enc = padded.to_vec();
            encode_on_host_after_device_error(&mut enc, n_enc, rc);
            Ok((enc, None))
        }
    }
}

pub fn ligero_commit_ns(data: &[u64], m_rows: usize, n_enc: usize) -> Result<(f64, [u8; 32]), i32> {
    assert_eq!(data.len(), m_rows * n_enc, "data must be m_rows*n_enc (rows zero-padded to n_enc)");
    assert!(n_enc.is_power_of_two());
    let tw = twiddles(n_enc);
    let mut ns = 0.0f64;
    let mut root = [0u8; 32];
    let rc = unsafe {
        zkml_ligero_commit_ns(data.as_ptr(), tw.as_ptr(), m_rows, n_enc, &mut ns, root.as_mut_ptr())
    };
    if rc == 0 {
        Ok((ns, root))
    } else {
        Err(rc)
    }
}

/// Canonical u64 of a Goldilocks element. Defined in [`crate::gpu_ref_models`]
/// (which is compiled on every build) and re-exported here so the long-standing
/// `gpu_ntt::to_u64` path keeps working.
pub use crate::gpu_ref_models::to_u64;

/// Twiddle table `tw[j] = ωʲ`, `j ∈ [0, n/2)`, with `ω` = arkworks
/// `Radix2EvaluationDomain::<Goldilocks>::new(n).group_gen()`: the exact root
/// the CPU `fft` uses, so the codewords match.
pub fn twiddles(n: usize) -> Vec<u64> {
    let domain = Radix2EvaluationDomain::<Goldilocks>::new(n).expect("goldilocks domain");
    let omega = domain.group_gen();
    let mut tw = Vec::with_capacity(n / 2);
    let mut cur = Goldilocks::ONE;
    for _ in 0..n / 2 {
        tw.push(to_u64(cur));
        cur *= omega;
    }
    tw
}

/// Batched forward NTT of `m_rows` rows of length `n` (power of two), in place on
/// the canonical-u64 representation. `Err(code)` on a CUDA error.
pub fn ntt_batch_u64(data: &mut [u64], m_rows: usize, n: usize) -> Result<(), i32> {
    assert_eq!(data.len(), m_rows * n, "data must be m_rows*n");
    assert!(n.is_power_of_two(), "n must be a power of two");
    let tw = twiddles(n);
    let rc = unsafe { zkml_goldilocks_ntt_host(data.as_mut_ptr(), tw.as_ptr(), m_rows, n) };
    ntt_rc_or_host(rc, crate::runtime::flag("ZKML_KERNEL_GEOM"), data, n)
}

/// Host NTT of each `n`-long row, on the domain [`twiddles`] reads.
fn ntt_rows_host(data: &mut [u64], n: usize) {
    use rayon::prelude::*;
    let domain = Radix2EvaluationDomain::<Goldilocks>::new(n).expect("goldilocks domain");
    data.par_chunks_mut(n).for_each(|row| {
        let coeffs: Vec<Goldilocks> = row.iter().map(|&x| Goldilocks::from(x)).collect();
        for (o, v) in row.iter_mut().zip(domain.fft(&coeffs)) {
            *o = to_u64(v);
        }
    });
}

/// `rc > 0` left `data` untouched, so the flag lets the host encode it.
fn ntt_rc_or_host(rc: i32, geom: bool, data: &mut [u64], n: usize) -> Result<(), i32> {
    if rc == 0 {
        return Ok(());
    }
    if rc < 0 || !geom {
        return Err(rc);
    }
    encode_on_host_after_device_error(data, n, rc);
    Ok(())
}

fn encode_on_host_after_device_error(data: &mut [u64], n: usize, rc: i32) {
    use crate::gpu1to1::core::{fallback_line_once, DevErr};
    fallback_line_once("commit.gpu.encode", &DevErr::Cuda { rc, at: "ntt_encode" });
    crate::gpu_dispatch::record_outcome(
        "commit.gpu.encode",
        crate::gpu_dispatch::Outcome::LaunchFailed,
    );
    ntt_rows_host(data, n);
}

/// `c0, c1` upload buffer, on the workers under `ZKML_GPU_PAR_FLAT`.
fn flat_ext_for_upload(v: &[Ext]) -> Vec<u64> {
    if crate::runtime::flag("ZKML_GPU_PAR_FLAT") {
        crate::backend::flat_ext_par(v)
    } else {
        v.iter().flat_map(ext_u64s).collect()
    }
}

/// On-device GF(p²) product sum-check: the GPU twin of
/// `sumcheck_ext::prove_ext`. Uploads `f,g` (interleaved c0,c1) once, then per
/// round: a GPU reduction emits the degree-2 round poly (only 6 u64 cross the
/// bus), the host absorbs it + squeezes the GF(p²) challenge (it owns the
/// transcript), and a GPU ping-pong fold advances the resident state: so the
/// O(2ⁿ) f,g never leave the device between rounds. Bit-exact with the CPU
/// `prove_ext` (same round-poly convention, same Fiat–Shamir binding). Returns
/// `(sum, proof, point, f(point), g(point))`.
pub fn prove_ext_gpu(
    f: &[Ext],
    g: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, crate::sumcheck_ext::SumcheckExtProof, Vec<Ext>, Ext, Ext) {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, SumcheckExtProof};
    assert_eq!(f.len(), g.len());
    let len = f.len();
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");

    let f_flat = flat_ext_for_upload(f);
    let g_flat = flat_ext_for_upload(g);
    let ctx = unsafe { zkml_gl2_sc_init(f_flat.as_ptr(), g_flat.as_ptr(), len) };
    assert!(!ctx.is_null(), "gl2 sum-check device init failed");
    sc_run_from_ctx(ctx, len, transcript)
}

/// Shared round/fold/final loop for a device-resident sum-check context (used by
/// both the host-init `prove_ext_gpu` and the dev-to-dev `restrict_then_prove_ext_gpu`).
/// Frees `ctx`.
fn sc_run_from_ctx(
    ctx: *mut core::ffi::c_void,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, crate::sumcheck_ext::SumcheckExtProof, Vec<Ext>, Ext, Ext) {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, SumcheckExtProof};
    let n = len.trailing_zeros() as usize;
        let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Ext::zero();
    for round in 0..n {
        let half = len >> (round + 1);
        let mut out6 = [0u64; 3 * EXT_DEGREE];
        let rc = unsafe { zkml_gl2_sc_round(ctx, half, out6.as_mut_ptr()) };
        assert_eq!(rc, 0, "gl2 sum-check round kernel failed (rc={rc})");
        let rp: [Ext; 3] = core::array::from_fn(|i| ext_of_u64s(&out6[EXT_DEGREE * i..]));
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        let rc = unsafe { zkml_gl2_sc_fold(ctx, half, ext_u64s(&r).as_ptr()) };
        assert_eq!(rc, 0, "gl2 sum-check fold kernel failed (rc={rc})");
    }
    let mut f2 = [0u64; EXT_DEGREE];
    let mut g2 = [0u64; EXT_DEGREE];
    let rc = unsafe { zkml_gl2_sc_final(ctx, f2.as_mut_ptr(), g2.as_mut_ptr()) };
    assert_eq!(rc, 0, "gl2 sum-check final download failed (rc={rc})");
    unsafe { zkml_gl2_sc_free(ctx) };
    (claimed_sum, SumcheckExtProof { round_polys }, point, ext_of_u64s(&f2), ext_of_u64s(&g2))
}

/// What a masked sum-check (MSC form D) leaves: the unmasked claim `mu`, the
/// masked messages, the point `g`, the last masked claim `v`, the activation
/// final `f_final` (clear). The weight final stays on the device side and is
/// never returned (spec 11.6 (d): a clear weight value is refused).
pub struct MaskedRun {
    pub mu: Ext,
    pub mu_t: Ext,
    pub eps: Ext,
    pub proof: crate::sumcheck_ext::SumcheckExtProof,
    pub point: Vec<Ext>,
    pub v: Ext,
    pub f_final: Ext,
}

/// [`masked_round_d`] for the degree 2 body: `out6` and `g` are zeroed on every path.
#[cfg_attr(not(test), allow(dead_code))]
fn masked_round_2(
    ctx: *mut core::ffi::c_void,
    half: usize,
    sc: &zkml_reduction::skel::msc_prove::MaskedSc<Ext>,
    out6: &mut [u64; 3 * EXT_DEGREE],
) -> ([Ext; 3], Ext) {
    let rc = unsafe { zkml_gl2_sc_round(ctx, half, out6.as_mut_ptr()) };
    if rc != 0 {
        scrub_secret(&mut out6[..], 0u64);
        panic!("gl2 masked sum-check round kernel failed (rc={rc})");
    }
    let mut g: [Ext; 3] = core::array::from_fn(|i| ext_of_u64s(&out6[EXT_DEGREE * i..]));
    let mu0 = g[0] + g[1];
    let h = sc.round(g);
    scrub_secret(&mut out6[..], 0u64);
    scrub_secret(&mut g[..], Ext::zero());
    (h, mu0)
}

/// Masked twin of [`sc_run_from_ctx`] (spec 11.6 (d), form (b) rounds): `pre`
/// absorbs `mu_t` and returns `eps` on the caller's chain; each round message is
/// `eps g_j + masks` from [`MaskedSc`]. The mask add is O(1) on the 3 round
/// values that already cross to the host. Frees `ctx`.
#[cfg_attr(not(test), allow(dead_code))]
fn sc_run_from_ctx_masked(
    ctx: *mut core::ffi::c_void,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: Vec<[Ext; 3]>,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
) -> MaskedRun {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    use crate::goldilocks::challenge_goldilocks2;
    use zkml_reduction::fasr_next::field::{interp_at, ChallengeField};
    use zkml_reduction::skel::msc_prove::MaskedSc;
    let n = len.trailing_zeros() as usize;
    assert_eq!(effs.len(), n, "one mask per round");
    let mu_t = MaskedSc::<Ext>::mu_t(&effs);
    let eps = pre(transcript, mu_t);
    let mut sc = MaskedSc::new(effs, eps);
    let (mut round_polys, mut point) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut mu, mut v) = (Ext::zero(), Ext::zero());
    let mut out6 = [0u64; 3 * EXT_DEGREE];
    for round in 0..n {
        let half = len >> (round + 1);
        let (h, mu0) = masked_round_2(ctx, half, &sc, &mut out6);
        if round == 0 {
            mu = mu0;
        }
        // E-11: the masked rounds are `sc/round` and `sc/ch` events on `t` through the view.
        let r = zkml_reduction::skel::msc_prove::port_round_challenge(transcript, &h);
        v = interp_at(&h, r).expect("degree 2 interpolation");
        sc.fold(r);
        round_polys.push(h);
        point.push(r);
        let rc = unsafe { zkml_gl2_sc_fold(ctx, half, ext_u64s(&r).as_ptr()) };
        assert_eq!(rc, 0, "gl2 masked sum-check fold kernel failed (rc={rc})");
    }
    let (mut f2, mut g2) = ([0u64; EXT_DEGREE], [0u64; EXT_DEGREE]);
    let rc = unsafe { zkml_gl2_sc_final(ctx, f2.as_mut_ptr(), g2.as_mut_ptr()) };
    assert_eq!(rc, 0, "gl2 masked sum-check final download failed (rc={rc})");
    // The weight final is secret: zeroed here, never read.
    for x in g2.iter_mut() {
        // SAFETY: `x` is a valid `&mut u64`.
        unsafe { std::ptr::write_volatile(x, 0) };
    }
    let rc = unsafe { zkml_gl2_sc_free_scrub(ctx) };
    assert_eq!(rc, 0, "masked sum-check: scrub of the device operands failed (rc {rc}); no proof");
    MaskedRun {
        mu,
        mu_t,
        eps,
        proof: crate::sumcheck_ext::SumcheckExtProof { round_polys },
        point,
        v,
        f_final: ext_of_u64s(&f2),
    }
}

/// [`sumcheck_resident_dev`] with the masked rounds (device-resident operands).
pub fn sumcheck_resident_dev_masked(
    d_f: &GpuMatrix,
    d_g: &GpuMatrix,
    out_len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: impl Into<MaskEffs>,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
) -> MaskedRun {
    let me: MaskEffs = effs.into();
    assert!(me.degs().iter().all(|&d| d == 2), "degree 2 masks: 3 coefficients per round");
    let ctx = unsafe { zkml_gl2_sc_init_dev(d_f.ptr as *const u64, d_g.ptr as *const u64, out_len) };
    assert!(!ctx.is_null(), "resident sc_init_dev failed");
    let (run, hs) = sc_run_from_ctx_masked_dev(ctx, out_len, transcript, me, pre, None, None)
        .expect("masked sum-check (device form)");
    MaskedRun {
        mu: run.mu,
        mu_t: run.mu_t,
        eps: run.eps,
        proof: crate::sumcheck_ext::SumcheckExtProof { round_polys: hs.iter().map(|h| [h[0], h[1], h[2]]).collect() },
        point: run.point,
        v: run.v,
        f_final: run.f_final,
    }
}

/// MPORT-R: [`sc_run_from_ctx_masked`] with a per-round degree `d'_j = effs[j].len() - 1`
/// (MSCDEV `MaskedSc::new_d`, `round_d`, `form_b`). The kernel sends `g_j(0..=2)`; `g_j(t)`
/// for `t > 2` is the degree 2 extension. The wire carries form (b): `h(0), h(2..=d')`.
/// Refused by name (Err) before any device work: degree table, mask count. Frees `ctx`.
fn scrub_secret<T: Copy>(buf: &mut [T], zero: T) {
    for x in buf.iter_mut() {
        // SAFETY: `x` is a valid `&mut T`; the unmasked round values are secret.
        unsafe { std::ptr::write_volatile(x, zero) };
    }
}

/// One masked round on the host form: the unmasked `g_j(0..=d'_j)` live only in
/// `out6` and `g`; both are zeroed before return, on every path (R-284).
#[cfg_attr(not(test), allow(dead_code))]
fn masked_round_d(
    ctx: *mut core::ffi::c_void,
    half: usize,
    dj: usize,
    sc: &zkml_reduction::skel::msc_prove::MaskedSc<Ext>,
    out6: &mut [u64; 3 * EXT_DEGREE],
    g: &mut Vec<Ext>,
) -> Result<(Vec<Ext>, Ext), String> {
    use zkml_reduction::fasr_next::field::interp_at;
    assert!(g.capacity() > dj, "round value buffer too small: a regrow would leave a copy");
    let rc = unsafe { zkml_gl2_sc_round(ctx, half, out6.as_mut_ptr()) };
    if rc != 0 {
        scrub_secret(&mut out6[..], 0u64);
        panic!("gl2 masked sum-check round kernel failed (rc={rc})");
    }
    let mut g3: [Ext; 3] = core::array::from_fn(|i| ext_of_u64s(&out6[EXT_DEGREE * i..]));
    g.clear();
    g.extend((0..=dj).map(|t| if t < 3 { g3[t] } else { interp_at(&g3, Ext::from(t as u64)).expect("degree 2 extension") }));
    let mu0 = g3[0] + g3[1];
    let res = sc.round_d(g).map(|h| (h, mu0));
    scrub_secret(&mut out6[..], 0u64);
    scrub_secret(&mut g3[..], Ext::zero());
    let used = g.len();
    // SAFETY: the first `used` slots are initialised; the Vec is not regrown.
    scrub_secret(unsafe { std::slice::from_raw_parts_mut(g.as_mut_ptr(), used) }, Ext::zero());
    g.clear();
    res
}

#[cfg_attr(not(test), allow(dead_code))]
fn sc_run_from_ctx_masked_d(
    ctx: *mut core::ffi::c_void,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: Vec<Vec<Ext>>,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
) -> Result<MaskedRunD, String> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    use zkml_reduction::fasr_next::field::{interp_at, ChallengeField};
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::{SC_CH, SC_ROUND};
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::msc_prove::MaskedSc;
    let n = len.trailing_zeros() as usize;
    let degs: Vec<usize> = effs.iter().map(|e| e.len().saturating_sub(1)).collect();
    let check = zkml_reduction::skel::msc_prove::check_degrees(&degs).and_then(|_| {
        if effs.len() == n { Ok(()) } else { Err(format!("masked sum-check: {} masks for {n} rounds", effs.len())) }
    });
    if let Err(e) = check {
        // SAFETY: ctx is a live context from sc_init_dev; free_scrub zeroes the operands.
        unsafe { zkml_gl2_sc_free_scrub(ctx) };
        return Err(e);
    }
    let mu_t = MaskedSc::<Ext>::mu_t_d(&effs);
    let eps = pre(transcript, mu_t);
    let mut sc = MaskedSc::new_d(&degs, effs, eps)?;
    let (mut msgs, mut point) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut mu, mut v) = (Ext::zero(), Ext::zero());
    let mut out6 = [0u64; 3 * EXT_DEGREE];
    let mut gbuf: Vec<Ext> = Vec::with_capacity(degs.iter().copied().max().unwrap_or(0) + 1);
    for round in 0..n {
        let half = len >> (round + 1);
        let (h, mu0) = masked_round_d(ctx, half, degs[round], &sc, &mut out6, &mut gbuf)?;
        if round == 0 {
            mu = mu0;
        }
        let wire = MaskedSc::<Ext>::form_b(&h)?;
        let r = {
            let mut vw = TView::new(transcript);
            absorb_ext(&mut vw, SC_ROUND, &wire);
            <Ext as ChallengeField>::challenge(&mut vw, SC_CH)
        };
        v = interp_at(&h, r).expect("round interpolation");
        sc.fold(r);
        msgs.push(wire);
        point.push(r);
        let rc = unsafe { zkml_gl2_sc_fold(ctx, half, ext_u64s(&r).as_ptr()) };
        assert_eq!(rc, 0, "gl2 masked sum-check fold kernel failed (rc={rc})");
    }
    let (mut f2, mut g2) = ([0u64; EXT_DEGREE], [0u64; EXT_DEGREE]);
    let rc = unsafe { zkml_gl2_sc_final(ctx, f2.as_mut_ptr(), g2.as_mut_ptr()) };
    assert_eq!(rc, 0, "gl2 masked sum-check final download failed (rc={rc})");
    for x in g2.iter_mut() {
        // SAFETY: `x` is a valid `&mut u64`; the weight final is secret.
        unsafe { std::ptr::write_volatile(x, 0) };
    }
    let rc = unsafe { zkml_gl2_sc_free_scrub(ctx) };
    assert_eq!(rc, 0, "masked sum-check: scrub of the device operands failed (rc {rc}); no proof");
    Ok(MaskedRunD { mu, mu_t, eps, rounds: msgs, point, v, f_final: ext_of_u64s(&f2), degs, a_final: None, b_final: None })
}

/// The mask coefficients of a masked sum-check, per round (`d'_j + 1` ext values).
/// `Host` is a host copy of secret data: the entry flattens it into the device
/// mask state and zeroes both copies (R-284). `Dev` is the device-filled form
/// (MSC-SJE-MASK-WORDS-HOST): `3 * sum(d'_j + 1)` words in the effs layout (round
/// major, coefficient e = words 3e..3e+2), never on the host; the entry hands them
/// to the mask state by a D2D copy and the `SecDev` drop zeroes and frees them.
pub enum MaskEffs {
    Host(Vec<Vec<Ext>>),
    Dev { buf: crate::c2p_gpu::SecDev, degs: Vec<usize> },
}

impl Default for MaskEffs {
    fn default() -> Self {
        MaskEffs::Host(Vec::new())
    }
}

impl MaskEffs {
    /// The number of rounds the masks cover.
    pub fn rounds(&self) -> usize {
        match self {
            MaskEffs::Host(v) => v.len(),
            MaskEffs::Dev { degs, .. } => degs.len(),
        }
    }

    /// The mask degree `d'_j` of each round.
    pub fn degs(&self) -> Vec<usize> {
        match self {
            MaskEffs::Host(v) => v.iter().map(|e| e.len().saturating_sub(1)).collect(),
            MaskEffs::Dev { degs, .. } => degs.clone(),
        }
    }

    /// True when the masks hold nothing (an unmasked or test placeholder).
    pub fn is_empty(&self) -> bool {
        self.rounds() == 0
    }

    /// Words of the flat effs layout that the degrees need.
    pub fn words_for(degs: &[usize]) -> usize {
        degs.iter().map(|d| (d + 1) * EXT_DEGREE).sum()
    }
}

impl From<Vec<Vec<Ext>>> for MaskEffs {
    fn from(v: Vec<Vec<Ext>>) -> Self {
        MaskEffs::Host(v)
    }
}

impl From<Vec<[Ext; 3]>> for MaskEffs {
    fn from(mut v: Vec<[Ext; 3]>) -> Self {
        let out = mask_effs_from_array_scrub(&mut v);
        #[cfg(test)]
        {
            *msc_from_src_after().lock().unwrap() = Some(v.clone());
        }
        out
    }
}

/// Test hook: the source table as `From` leaves it, before the drop.
#[cfg(test)]
pub(crate) fn msc_from_src_after() -> &'static std::sync::Mutex<Option<Vec<[Ext; 3]>>> {
    static C: std::sync::OnceLock<std::sync::Mutex<Option<Vec<[Ext; 3]>>>> = std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(None))
}

#[cfg(test)]
thread_local! {
    /// Test-only mutant for `maskeffs_from_array_scrubs_the_source` failing control.
    static SKIP_MASKEFFS_FROM_SCRUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Copy the array table into `MaskEffs` and zero the source (MSC-MASKEFFS-HOSTCOPY).
fn mask_effs_from_array_scrub(v: &mut Vec<[Ext; 3]>) -> MaskEffs {
    let out = MaskEffs::Host(v.iter().map(|e| e.to_vec()).collect());
    #[cfg(test)]
    let skip = SKIP_MASKEFFS_FROM_SCRUB.with(|c| c.get());
    #[cfg(not(test))]
    let skip = false;
    if !skip {
        for e in v.iter_mut() {
            scrub_secret(e, Ext::zero());
        }
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct ScrubReport {
    pub ran: bool,
    pub rc: i32,
    pub ctx_before: u64,
    pub ctx_after: u64,
    pub st_before: u64,
    pub st_after: u64,
}

/// Scrubs and frees the device sum-check context and the mask state on every exit
/// (return, `?`, panic unwind). P-CLAIM-89a.
struct MscDevGuard<'a> {
    ctx: *mut core::ffi::c_void,
    st: *mut core::ffi::c_void,
    arm: MscArm,
    done: bool,
    rc: i32,
    report: Option<&'a mut ScrubReport>,
}

impl MscDevGuard<'_> {
    fn finish(&mut self) -> i32 {
        if self.done {
            return self.rc;
        }
        self.done = true;
        let mut rc = 0;
        // SAFETY: ctx and st are live handles owned by this guard; each is freed once.
        unsafe {
            if let Some(r) = self.report.as_mut() {
                let (mut cb, mut ca, mut sb, mut sa) = (0u64, 0u64, 0u64, 0u64);
                match self.arm {
                    MscArm::Two | MscArm::TwoBoth => rc |= zkml_gl2_sc_scrub(self.ctx, &mut cb, &mut ca),
                    MscArm::Three(_) => rc |= zkml_gl2_sc3_scrub(self.ctx, &mut cb, &mut ca),
                }
                rc |= zkml_msc_scrub(self.st, &mut sb, &mut sa);
                **r = ScrubReport { ran: true, rc, ctx_before: cb, ctx_after: ca, st_before: sb, st_after: sa };
                match self.arm {
                    MscArm::Two | MscArm::TwoBoth => zkml_gl2_sc_free(self.ctx),
                    MscArm::Three(_) => zkml_gl2_sc3_free(self.ctx),
                }
                rc |= zkml_msc_free_scrub(self.st, core::ptr::null_mut(), core::ptr::null_mut());
            } else {
                match self.arm {
                    MscArm::Two | MscArm::TwoBoth => {
                        rc |= zkml_msc_free_scrub_pair(self.st, self.ctx);
                    }
                    MscArm::Three(_) => {
                        rc |= zkml_gl2_sc3_free_scrub(self.ctx);
                        rc |= zkml_msc_free_scrub(self.st, core::ptr::null_mut(), core::ptr::null_mut());
                    }
                }
            }
        }
        self.rc = rc;
        rc
    }
}

impl Drop for MscDevGuard<'_> {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Test builds only: a KAT driver replaces the round challenge (the wire is absorbed first).
#[cfg(test)]
thread_local! {
    pub(crate) static KAT_CH: core::cell::RefCell<Option<Box<dyn FnMut(usize, &[Ext]) -> Ext>>> =
        core::cell::RefCell::new(None);
}

#[cfg(test)]
fn kat_challenge(round: usize, wire: &[Ext]) -> Option<Ext> {
    KAT_CH.with(|c| c.borrow_mut().as_mut().map(|f| f(round, wire)))
}

/// A planted failure for the guard test: the run returns Err after this round.
pub(crate) type PlantAfter = Option<usize>;

/// Which operands of the three-operand round have a PUBLIC closing value. `eq` (the first
/// operand) is always public. An operand left closed is never downloaded (R-284).
#[derive(Debug, Clone, Copy, Default)]
pub struct Sc3Open {
    pub a: bool,
    pub b: bool,
}

/// The product arm of the device masked round: two operands (base degree 2) or three
/// (base degree 3, the hadamard round `eq * a * b`).
#[derive(Debug, Clone, Copy)]
enum MscArm {
    Two,
    /// Two operands, both closing values opened (activation x activation unit).
    TwoBoth,
    Three(Sc3Open),
}

fn sc_run_from_ctx_masked_dev(
    ctx: *mut core::ffi::c_void,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: MaskEffs,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
    plant: PlantAfter,
    report: Option<&mut ScrubReport>,
) -> Result<(MaskedRunD, Vec<Vec<Ext>>), String> {
    sc_run_from_ctx_masked_dev_arm(ctx, len, transcript, effs, pre, plant, report, MscArm::Two)
}

/// Z-L7 atom (M-X146): operand `op` of the product is `V + m kappa(x_t)`, bound at round `t`.
/// `m` is the secret atom scalar; the host copy is zeroed after the upload.
pub struct MscAtom {
    pub t: u32,
    pub op: u32,
    pub m: Ext,
}

/// Read-only view of the masked-round D2H counter: (calls, bytes, nz). All protocol downloads,
/// including `zkml_gl2_sc_final` on the TwoBoth arm, route through `zkml_msc_d2h`.
#[allow(dead_code)]
pub(crate) fn msc_d2h_counts() -> (u64, u64, u64) {
    let (mut c, mut b, mut z) = (0u64, 0u64, 0u64);
    // SAFETY: the three pointers are live locals; the helper only stores 3 words.
    unsafe { zkml_msc_d2h_stats(&mut c, &mut b, &mut z) };
    (c, b, z)
}

/// Zero the masked-round D2H counters (a test probe seam).
#[allow(dead_code)]
pub(crate) fn msc_d2h_reset() {
    // SAFETY: the helper only stores 3 words.
    unsafe { zkml_msc_d2h_reset() };
}

/// Start capturing masked-round D2H words into the device test ring (test-hooks only, S4-12).
#[cfg(all(test, feature = "msc_test_hooks"))]
#[allow(dead_code)]
pub(crate) fn msc_test_capture_start() {
    unsafe { zkml_msc_test_capture(1) };
}

/// Stop capturing masked-round D2H words and return all captured words (test-hooks only, S4-12).
#[cfg(all(test, feature = "msc_test_hooks"))]
#[allow(dead_code)]
pub(crate) fn msc_test_capture_stop_get() -> Vec<u64> {
    let mut log = vec![0u64; 8192];
    let n = unsafe { zkml_msc_test_capture_get(log.as_mut_ptr(), log.len()) };
    unsafe { zkml_msc_test_capture(0) };
    log.truncate(n);
    log
}

/// Non-hooks test builds compile no D2H capture ring (S4-12); no-op stub keeps non-hooks device tests runnable.
#[cfg(all(test, not(feature = "msc_test_hooks")))]
#[allow(dead_code)]
pub(crate) fn msc_test_capture_start() {}

#[cfg(all(test, not(feature = "msc_test_hooks")))]
#[allow(dead_code)]
pub(crate) fn msc_test_capture_stop_get() -> Vec<u64> {
    Vec::new()
}

/// Toggle the planted `g_msc_mut_mu0` D2H leak mutant (test-hooks only).
#[cfg(all(test, feature = "msc_test_hooks"))]
#[allow(dead_code)]
pub(crate) fn msc_test_set_mut_mu0(on: bool) {
    unsafe { zkml_msc_test_mut_mu0(i32::from(on)) };
}

/// Toggle the planted `g_msc_mut_no_tgt` target-bypass mutant (test-hooks only).
#[cfg(all(test, feature = "msc_test_hooks"))]
#[allow(dead_code)]
pub(crate) fn msc_test_set_mut_no_tgt(on: bool) {
    unsafe { zkml_msc_test_mut_no_tgt(i32::from(on)) };
}

/// Count of nonzero atoms taken by masked runs (a count only, never the value of m).
pub static MSC_ATOMS_NONZERO: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

thread_local! {
    static MSC_ATOMS: core::cell::RefCell<Vec<MscAtom>> = const { core::cell::RefCell::new(Vec::new()) };
    /// Calling thread's nonzero masked-atom count (isolated from parallel tests).
    pub static MSC_ATOMS_NONZERO_TH: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

/// The next masked run carries these atoms (1 or 2); taken once by that run.
pub fn set_msc_atoms(a: Vec<MscAtom>) {
    // A pending vector that is overwritten is scrubbed first.
    clear_msc_atoms();
    MSC_ATOMS.with(|c| *c.borrow_mut() = a);
}

/// Atoms taken by a run: every `m` is zeroed on drop, so each early return scrubs.
struct AtomsHold(Vec<MscAtom>);

impl core::ops::Deref for AtomsHold {
    type Target = Vec<MscAtom>;
    fn deref(&self) -> &Vec<MscAtom> {
        &self.0
    }
}

impl core::ops::DerefMut for AtomsHold {
    fn deref_mut(&mut self) -> &mut Vec<MscAtom> {
        &mut self.0
    }
}

/// Test probe: count of nonzero scalars that the scrubs zeroed (a count only).
#[cfg(test)]
thread_local! {
    pub static MSC_ATOMS_SCRUBBED: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

/// Test control: a scrub that skips the zeroing (the skip-scrub control sees nonzero words).
#[cfg(test)]
thread_local! {
    pub static MSC_ATOMS_SKIP_SCRUB: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

fn scrub_atoms(v: &mut [MscAtom]) {
    #[cfg(test)]
    if MSC_ATOMS_SKIP_SCRUB.with(|c| c.get()) {
        return;
    }
    for a in v.iter_mut() {
        #[cfg(test)]
        if a.m != Ext::zero() {
            MSC_ATOMS_SCRUBBED.with(|c| c.set(c.get() + 1));
        }
        // SAFETY: `a.m` is a valid `&mut Ext`; the atom scalar is secret (Y4).
        scrub_secret(core::slice::from_mut(&mut a.m), Ext::zero());
    }
}

impl Drop for AtomsHold {
    fn drop(&mut self) {
        scrub_atoms(&mut self.0);
    }
}

/// [`set_msc_atoms`] with the site kind named; under stmt_dev it prints public counts only.
pub fn set_msc_atoms_at(site: &'static str, a: Vec<MscAtom>) {
    #[cfg(feature = "stmt_dev")]
    eprintln!("MSC_ATOMS_SITE {site} atoms={} nonzero={}", a.len(), a.iter().filter(|x| x.m != Ext::zero()).count());
    #[cfg(not(feature = "stmt_dev"))]
    let _ = site;
    #[cfg(feature = "stmt_dev")]
    let mut a = a;
    #[cfg(feature = "stmt_dev")]
    if msc_dev_site_zeroed(site) {
        let n = msc_dev_count(site, 3);
        eprintln!("MSC_SITE_ZEROED site={site} count={n}");
    }
    #[cfg(feature = "stmt_dev")]
    if let Ok(l) = std::env::var("ZKML_MSC_ATOMS_ZERO_SITES") {
        if l.split(',').any(|x| x == site) {
            for x in a.iter_mut() { x.m = Ext::zero(); }
        }
    }
    set_msc_atoms(a);
    #[cfg(feature = "stmt_dev")]
    MSC_SITE_NAME.with(|c| c.set(site));
}

#[cfg(feature = "stmt_dev")]
thread_local! {
    static MSC_SITE_NAME: core::cell::Cell<&'static str> = const { core::cell::Cell::new("none") };
}

#[cfg(feature = "stmt_dev")]
static MSC_DEV_COUNTS: std::sync::Mutex<std::collections::BTreeMap<String, [u64; 4]>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Dev counters per site (public counts only): 0 nonzero atoms, 1 clear subtract,
/// 2 clear early return, 3 zeroed site. Returns the new count.
#[cfg(feature = "stmt_dev")]
pub fn msc_dev_count(site: &str, idx: usize) -> u64 {
    let mut g = MSC_DEV_COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let e = g.entry(site.to_string()).or_insert([0; 4]);
    e[idx] += 1;
    e[idx]
}

/// Dev hooks (stmt_dev only): the atoms of `site` were zeroed (FORCE0 or ZERO_SITES).
#[cfg(feature = "stmt_dev")]
pub fn msc_dev_site_zeroed(site: &str) -> bool {
    std::env::var_os("ZKML_MSC_ATOMS_FORCE0").is_some()
        || std::env::var("ZKML_MSC_ATOMS_ZERO_SITES").map(|l| l.split(',').any(|x| x == site)).unwrap_or(false)
}
#[cfg(not(feature = "stmt_dev"))]
pub fn msc_dev_site_zeroed(_site: &str) -> bool {
    false
}

/// Drop pending atoms (an arm that refused before its run); the scalars are zeroed.
pub fn clear_msc_atoms() {
    MSC_ATOMS.with(|c| {
        scrub_atoms(&mut c.borrow_mut());
        c.borrow_mut().clear();
    });
}

thread_local! {
    static MSC_INPUT_CLAIM: core::cell::Cell<Option<Ext>> = const { core::cell::Cell::new(None) };
    /// The input claim the last masked run took (`None` inside: it ran untargeted). Public value.
    static MSC_LAST_TAKEN: core::cell::Cell<Option<Option<Ext>>> = const { core::cell::Cell::new(None) };
}

/// Diag `ZKML_OEND_CLAIMCHK`: the input claim the last masked run took, read once (`None`: no run).
pub fn take_msc_last_taken() -> Option<Option<Ext>> {
    MSC_LAST_TAKEN.with(|c| c.take())
}

/// Form (b) (P-PROOF-481 (2)): the next masked run discharges the masked input claim `a`
/// (sum G + o/2^k = a, o = a - true sum); taken once by that run.
pub fn set_msc_input_claim(a: Ext) {
    MSC_INPUT_CLAIM.with(|c| c.set(Some(a)));
}

/// Drop a pending input claim (an arm that refused before its run).
pub fn clear_msc_input_claim() {
    MSC_INPUT_CLAIM.with(|c| c.set(None));
}

/// Named refusal when the device round-0 target echo disagrees with the requested target.
pub const NAME_MSC_TARGET: &str = "masked sum-check: round-0 device target mismatch";
/// Named refusal prefix when `zkml_msc_set_target` rejects a call.
pub const NAME_MSC_SET_TARGET: &str = "masked sum-check: set_target refused";

fn msc_set_target_err(rc: i32) -> String {
    match rc {
        1 => format!("{NAME_MSC_SET_TARGET} (rc 1: null argument)"),
        2 => format!("{NAME_MSC_SET_TARGET} (rc 2: repeat call)"),
        3 => format!("{NAME_MSC_SET_TARGET} (rc 3: called after round 0)"),
        4 => format!("{NAME_MSC_SET_TARGET} (rc 4: non-canonical word)"),
        _ => format!("{NAME_MSC_SET_TARGET} (rc {rc})"),
    }
}

/// Device masked sum-check core (item 3a). The mask coefficients sit in a device
/// Class::Secret buffer; `g_j(0..2)` never leave the device (the mask kernel
/// reads and zeroes them); only `h_j`, `mu0` (or public target) and `mu_t` cross
/// to the host. Frees `ctx` and the mask state on every exit. Wire: form (b).
#[allow(clippy::too_many_arguments)]
fn sc_run_from_ctx_masked_dev_arm(
    ctx: *mut core::ffi::c_void,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: MaskEffs,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
    plant: PlantAfter,
    report: Option<&mut ScrubReport>,
    arm: MscArm,
) -> Result<(MaskedRunD, Vec<Vec<Ext>>), String> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    use zkml_reduction::fasr_next::field::{interp_at, ChallengeField};
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::{SC_CH, SC_ROUND};
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::msc_prove::MaskedSc;
    let n = len.trailing_zeros() as usize;
    let input_claim = MSC_INPUT_CLAIM.with(|c| c.take());
    if crate::gpu1to1::t39b_c6_notes::oend_claimchk_on() {
        MSC_LAST_TAKEN.with(|c| c.set(Some(input_claim)));
    }
    let mut atoms = AtomsHold(MSC_ATOMS.with(|c| core::mem::take(&mut *c.borrow_mut())));
    #[cfg(feature = "stmt_dev")]
    if std::env::var_os("ZKML_MSC_ATOMS_FORCE0").is_some() {
        for a in atoms.iter_mut() { a.m = Ext::zero(); }
    }
    let nz = atoms.iter().filter(|a| a.m != Ext::zero()).count() as u64;
    MSC_ATOMS_NONZERO.fetch_add(nz, core::sync::atomic::Ordering::Relaxed);
    MSC_ATOMS_NONZERO_TH.with(|c| c.set(c.get() + nz));
    #[cfg(feature = "stmt_dev")]
    {
        let site = MSC_SITE_NAME.with(|c| c.get());
        let mut g = MSC_DEV_COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let e = g.entry(site.to_string()).or_insert([0; 4]);
        e[0] += nz;
        eprintln!("MSC_ATOMS_NONZERO site={site} take={nz} of={} site_total={} total={}", atoms.len(), e[0], MSC_ATOMS_NONZERO.load(core::sync::atomic::Ordering::Relaxed));
    }
    let degs: Vec<usize> = effs.degs();
    let (mut effs, dev_buf): (Vec<Vec<Ext>>, Option<crate::c2p_gpu::SecDev>) = match effs {
        MaskEffs::Host(v) => (v, None),
        MaskEffs::Dev { buf, .. } => (Vec::new(), Some(buf)),
    };
    let rounds = degs.len();
    let base: u32 = match arm {
        MscArm::Two | MscArm::TwoBoth => 2,
        MscArm::Three(_) => 3,
    };
    let check = zkml_reduction::skel::msc_prove::check_degrees(&degs).and_then(|_| {
        if rounds == n { Ok(()) } else { Err(format!("masked sum-check: {rounds} masks for {n} rounds")) }
    }).and_then(|_| match dev_buf.as_ref() {
        Some(b) if b.words() != MaskEffs::words_for(&degs) => {
            Err(format!("masked sum-check: {} device mask words for degrees needing {}", b.words(), MaskEffs::words_for(&degs)))
        }
        _ => Ok(()),
    }).and_then(|_| match degs.iter().position(|&d| d < base as usize) {
        Some(j) => Err(format!("masked sum-check: round {j} has degree {} below the product degree {base}", degs[j])),
        None => Ok(()),
    });
    // The host copy is flattened once into the device mask state, then zeroed.
    let mut words: Vec<u64> = Vec::with_capacity(effs.iter().map(|e| e.len() * EXT_DEGREE).sum());
    if check.is_ok() {
        for e in effs.iter().flatten() {
            words.extend_from_slice(&ext_u64s(e));
        }
    }
    let degs32: Vec<u32> = degs.iter().map(|&d| d as u32).collect();
    let st = if check.is_ok() {
        // SAFETY: words holds sum(d'_j + 1) * EXT_DEGREE words (host form) or the
        // device buffer holds as many (checked above); degs32 holds n values.
        match dev_buf.as_ref() {
            Some(b) => unsafe { zkml_msc_new_b(core::ptr::null(), b.ptr(), degs32.as_ptr(), n, base) },
            None => unsafe { zkml_msc_new_b(words.as_ptr(), core::ptr::null(), degs32.as_ptr(), n, base) },
        }
    } else {
        core::ptr::null_mut()
    };
    let used = words.len();
    // SAFETY: the first `used` slots are initialised; the Vec is not regrown.
    scrub_secret(unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr(), used) }, 0u64);
    drop(words);
    for e in effs.iter_mut() {
        let l = e.len();
        // SAFETY: the first `l` slots are initialised; the Vec is not regrown.
        scrub_secret(unsafe { std::slice::from_raw_parts_mut(e.as_mut_ptr(), l) }, Ext::zero());
    }
    drop(effs);
    // R-201: the device words are zeroed and freed here (SecDev drop), after the state copy.
    drop(dev_buf);
    let free_ctx = |ctx: *mut core::ffi::c_void| {
        // SAFETY: ctx is a live context from an init_dev; free_scrub zeroes the operands.
        match arm {
            MscArm::Two | MscArm::TwoBoth => unsafe { zkml_gl2_sc_free_scrub(ctx) },
            MscArm::Three(_) => unsafe { zkml_gl2_sc3_free_scrub(ctx) },
        }
    };
    if let Err(e) = check {
        free_ctx(ctx);
        return Err(e);
    }
    if st.is_null() {
        free_ctx(ctx);
        return Err("masked sum-check: device mask state refused or failed".to_string());
    }
    let mut guard = MscDevGuard { ctx, st, arm, done: false, rc: 0, report };
    if let Some(a) = input_claim {
        let aw = ext_u64s(&a);
        // SAFETY: st is live and aw holds EXT_DEGREE canonical u64 words (public target).
        let rc = unsafe { zkml_msc_set_target(st, aw.as_ptr()) };
        if rc != 0 {
            return Err(msc_set_target_err(rc));
        }
    }
    if !atoms.is_empty() {
        let (ts, ops): (Vec<u32>, Vec<u32>) = atoms.iter().map(|a| (a.t, a.op)).unzip();
        let mut mw: Vec<u64> = atoms.iter().flat_map(|a| ext_u64s(&a.m)).collect();
        // SAFETY: ts and ops hold natoms values; mw holds natoms * EXT_DEGREE words.
        let rc = unsafe { zkml_msc_set_atoms(st, atoms.len() as u32, ts.as_ptr(), ops.as_ptr(), mw.as_ptr(), core::ptr::null()) };
        let l = mw.len();
        // SAFETY: the first `l` slots are initialised; the Vec is not regrown.
        scrub_secret(unsafe { std::slice::from_raw_parts_mut(mw.as_mut_ptr(), l) }, 0u64);
        scrub_atoms(&mut atoms);
        if rc != 0 {
            return Err(format!("masked sum-check: atom setup refused (rc {rc})"));
        }
    }
    let mut mu_t_w = [0u64; EXT_DEGREE];
    let rc = unsafe { zkml_msc_prep(st, mu_t_w.as_mut_ptr()) };
    if rc != 0 {
        return Err(format!("masked sum-check: mu_t kernel failed (rc {rc})"));
    }
    let mu_t = ext_of_u64s(&mu_t_w);
    let eps = pre(transcript, mu_t);
    let eps_w = ext_u64s(&eps);
    let (mut msgs, mut hs, mut point) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut mu, mut v) = (Ext::zero(), Ext::zero());
    let mut hw = vec![0u64; (degs.iter().copied().max().unwrap_or(0) + 1) * EXT_DEGREE];
    for round in 0..n {
        let half = len >> (round + 1);
        let mut mu0w = [0u64; EXT_DEGREE];
        let rc = unsafe {
            match arm {
                MscArm::Two | MscArm::TwoBoth => zkml_msc_round(st, ctx, half, round as u32, eps_w.as_ptr(), hw.as_mut_ptr(), mu0w.as_mut_ptr()),
                MscArm::Three(_) => zkml_msc_round3(st, ctx, half, round as u32, eps_w.as_ptr(), hw.as_mut_ptr(), mu0w.as_mut_ptr()),
            }
        };
        if rc != 0 {
            scrub_secret(&mut mu0w, 0u64);
            return Err(format!("masked sum-check: device round {round} failed (rc {rc})"));
        }
        let h: Vec<Ext> = (0..=degs[round]).map(|t| ext_of_u64s(&hw[t * EXT_DEGREE..])).collect();
        if round == 0 {
            let got_mu0 = ext_of_u64s(&mu0w);
            if let Some(a) = input_claim {
                if got_mu0 != a {
                    scrub_secret(&mut mu0w, 0u64);
                    return Err(NAME_MSC_TARGET.to_string());
                }
                mu = a;
            } else {
                mu = got_mu0;
            }
        }
        scrub_secret(&mut mu0w, 0u64);
        #[cfg(test)]
        {
            msc_test_bufs().lock().unwrap().push((mu0w, hw.clone()));
        }
        let wire = MaskedSc::<Ext>::form_b(&h)?;
        let r = {
            let mut vw = TView::new(transcript);
            absorb_ext(&mut vw, SC_ROUND, &wire);
            <Ext as ChallengeField>::challenge(&mut vw, SC_CH)
        };
        #[cfg(test)]
        let r = kat_challenge(round, &wire).unwrap_or(r);
        v = interp_at(&h, r).expect("round interpolation");
        let rc = unsafe {
            match arm {
                MscArm::Two | MscArm::TwoBoth => zkml_msc_fold(st, ctx, half, round as u32, ext_u64s(&r).as_ptr()),
                MscArm::Three(_) => zkml_msc_fold3(st, ctx, half, round as u32, ext_u64s(&r).as_ptr()),
            }
        };
        if rc != 0 {
            return Err(format!("masked sum-check: device fold {round} failed (rc {rc})"));
        }
        msgs.push(wire);
        hs.push(h);
        point.push(r);
        if plant == Some(round) {
            return Err(format!("planted error after round {round}"));
        }
    }
    let (mut f2, mut a2, mut b2) = ([0u64; EXT_DEGREE], [0u64; EXT_DEGREE], [0u64; EXT_DEGREE]);
    let mut open = (false, false);
    let rc = match arm {
        MscArm::Two => unsafe { zkml_msc_final_f(ctx, f2.as_mut_ptr()) },
        MscArm::TwoBoth => unsafe { zkml_gl2_sc_final(ctx, f2.as_mut_ptr(), b2.as_mut_ptr()) },
        MscArm::Three(o) => {
            open = (o.a, o.b);
            let sel = 1 | if o.a { 2 } else { 0 } | if o.b { 4 } else { 0 };
            unsafe { zkml_gl2_sc3_final_sel(ctx, sel, f2.as_mut_ptr(), a2.as_mut_ptr(), b2.as_mut_ptr()) }
        }
    };
    if rc != 0 {
        return Err(format!("masked sum-check: final download failed (rc {rc})"));
    }
    let rc = guard.finish();
    if rc != 0 {
        return Err(format!("masked sum-check: scrub of the device state failed (rc {rc}); no proof"));
    }
    if matches!(arm, MscArm::TwoBoth) {
        open = (false, true);
    }
    let (a_final, b_final) = (open.0.then(|| ext_of_u64s(&a2)), open.1.then(|| ext_of_u64s(&b2)));
    Ok((MaskedRunD { mu, mu_t, eps, rounds: msgs, point, v, f_final: ext_of_u64s(&f2), degs, a_final, b_final }, hs))
}

/// Test view of the host buffers of each round after the scrub: (mu0w, hw).
#[cfg(test)]
pub(crate) fn msc_test_bufs() -> &'static std::sync::Mutex<Vec<([u64; EXT_DEGREE], Vec<u64>)>> {
    static B: std::sync::OnceLock<std::sync::Mutex<Vec<([u64; EXT_DEGREE], Vec<u64>)>>> = std::sync::OnceLock::new();
    B.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// [`MaskedRun`] for rounds of any degree: `rounds[j]` is the form (b) wire message.
pub struct MaskedRunD {
    pub mu: Ext,
    pub mu_t: Ext,
    pub eps: Ext,
    pub rounds: Vec<Vec<Ext>>,
    pub point: Vec<Ext>,
    pub v: Ext,
    pub f_final: Ext,
    pub degs: Vec<usize>,
    /// Three-operand arm only: the closing values of operands a and b, present only when the
    /// caller opened them ([`Sc3Open`]); a secret final is never downloaded.
    pub a_final: Option<Ext>,
    pub b_final: Option<Ext>,
}

/// [`sumcheck_resident_dev_masked`] with a degree per round.
pub fn sumcheck_resident_dev_masked_d(
    d_f: &GpuMatrix,
    d_g: &GpuMatrix,
    out_len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: impl Into<MaskEffs>,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
) -> Result<MaskedRunD, String> {
    let ctx = unsafe { zkml_gl2_sc_init_dev(d_f.ptr as *const u64, d_g.ptr as *const u64, out_len) };
    assert!(!ctx.is_null(), "resident sc_init_dev failed");
    sc_run_from_ctx_masked_dev(ctx, out_len, transcript, effs.into(), pre, None, None).map(|(run, _)| run)
}

/// [`sumcheck_resident_dev_masked_d`] for an activation x activation unit: both closing
/// values come back (`f_final` for `d_f`, `b_final` for `d_g`); the masks stay on the device.
pub fn sumcheck_resident_dev_masked_open_d(
    d_f: &GpuMatrix,
    d_g: &GpuMatrix,
    out_len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: impl Into<MaskEffs>,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
) -> Result<MaskedRunD, String> {
    let ctx = unsafe { zkml_gl2_sc_init_dev(d_f.ptr as *const u64, d_g.ptr as *const u64, out_len) };
    assert!(!ctx.is_null(), "resident sc_init_dev failed");
    sc_run_from_ctx_masked_dev_arm(ctx, out_len, transcript, effs.into(), pre, None, None, MscArm::TwoBoth).map(|(run, _)| run)
}

/// The masked THREE-operand device round (P-CLAIM-78, the hadamard arm `phi = eq * a * b`):
/// [`sumcheck_resident_dev_masked_d`] over the degree 3 product kernel. `eq` stays a separate
/// operand. `effs[j]` has `d'_j + 1` coefficients with `3 <= d'_j <= 7` (hadamard atoms: 3, 4, 4);
/// a degree below 3 or above 7 is refused by name before any device work, and the contexts are
/// scrubbed and freed. The closing values of `a` and `b` are downloaded only when `open` says so;
/// `f_final` (eq) is always public. Wire: form (b). No host fallback: the host form of this
/// round does not exist (R1).
#[allow(clippy::too_many_arguments)]
pub fn sumcheck3_resident_dev_masked_d(
    d_eq: &GpuMatrix,
    d_a: &GpuMatrix,
    d_b: &GpuMatrix,
    out_len: usize,
    transcript: &mut crate::transcript::Transcript,
    effs: impl Into<MaskEffs>,
    open: Sc3Open,
    pre: &mut dyn FnMut(&mut crate::transcript::Transcript, Ext) -> Ext,
) -> Result<MaskedRunD, String> {
    for (m, what) in [(d_eq, "eq"), (d_a, "a"), (d_b, "b")] {
        if m.len != out_len * EXT_DEGREE {
            return Err(format!("masked sum-check (3 operands): {what} is not EXT_DEGREE * {out_len} words"));
        }
    }
    let ctx = unsafe { zkml_gl2_sc3_init_dev(d_eq.ptr as *const u64, d_a.ptr as *const u64, d_b.ptr as *const u64, out_len) };
    if ctx.is_null() {
        return Err("masked sum-check (3 operands): device context init failed".to_string());
    }
    sc_run_from_ctx_masked_dev_arm(ctx, out_len, transcript, effs.into(), pre, None, None, MscArm::Three(open)).map(|(run, _)| run)
}

/// DEV-TO-DEV Scope B: restrict two RESIDENT base matrices (`d_mf`, `d_mg`) by
/// their eq-vectors to the ext operands f,g, and run the Σ f·g sum-check ON the
/// resident operands: the restricted O(2ⁿ) operands NEVER cross the bus (no
/// D→H after restrict, no H→D into sc_init). This is the seam fix: the same
/// logical reduction `restrict → sum-check` as `restrict_gl2` + `prove_ext_gpu`,
/// but without the pointless round-trip that makes the split path decline the GPU.
/// `rows`/`cols`/`collapse` describe both restricts (same shape); the sum-check
/// length is the surviving axis. Bit-identical to `prove_ext_gpu` on the same f,g.
#[allow(clippy::too_many_arguments)]
pub fn restrict_then_prove_ext_gpu(
    d_mf: &GpuMatrix,
    eq_f: &[Ext],
    rows_f: usize,
    cols_f: usize,
    collapse_f: bool,
    d_mg: &GpuMatrix,
    eq_g: &[Ext],
    rows_g: usize,
    cols_g: usize,
    collapse_g: bool,
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, crate::sumcheck_ext::SumcheckExtProof, Vec<Ext>, Ext, Ext) {
    let out_len = if collapse_f { cols_f } else { rows_f };
    debug_assert_eq!(out_len, if collapse_g { cols_g } else { rows_g }, "f,g must share the sum-check axis");
    let flat_eq = |v: &[Ext]| -> Vec<u64> { v.iter().flat_map(ext_u64s).collect() };
    let (ef, eg) = (flat_eq(eq_f), flat_eq(eq_g));
    #[cfg(test)]
    let _rl = restrict_test_lock();
    let d_f = unsafe { zkml_gl2_restrict_dev2(d_mf.ptr as *const u64, ef.as_ptr(), rows_f, cols_f, collapse_f as i32) };
    let d_g = unsafe { zkml_gl2_restrict_dev2(d_mg.ptr as *const u64, eg.as_ptr(), rows_g, cols_g, collapse_g as i32) };
    assert!(!d_f.is_null() && !d_g.is_null(), "dev-to-dev restrict failed");
    let ctx = unsafe { zkml_gl2_sc_init_dev(d_f as *const u64, d_g as *const u64, out_len) };
    assert!(!ctx.is_null(), "dev-to-dev sc_init failed");
    unsafe {
        zkml_gl2_free(d_f);
        zkml_gl2_free(d_g);
    }
    sc_run_from_ctx(ctx, out_len, transcript)
}

pub fn prove_batch_instances_ext_gpu(
    fs: &[Vec<Ext>],
    gs: &[Vec<Ext>],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, crate::sumcheck_ext::BatchInstancesExtProof) {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, BatchInstancesExtProof};
    assert_eq!(fs.len(), gs.len(), "instance count mismatch");
    assert!(!fs.is_empty(), "at least one instance");
    let m = fs.len();
    let len = fs[0].len();
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");
    for (f, g) in fs.iter().zip(gs) {
        assert_eq!(f.len(), len, "all instances share arity");
        assert_eq!(g.len(), len, "f_h/g_h length mismatch");
    }

    {
        use rayon::prelude::*;
        let sums: Vec<Ext> = fs
            .par_iter()
            .zip(gs)
            .map(|(f, g)| {
                f.iter().zip(g).fold(Ext::zero(), |acc, (&a, &b)| acc + a * b)
            })
            .collect();
        for v in &sums {
            transcript.absorb_field_elements(&ext_coords(v));
        }
    }

    let alpha = challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = Ext::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }

    // Flatten all m instances CONTIGUOUSLY (instance h at gl2-offset h·len) so the
    // whole batch is one device buffer the batched kernel walks in ONE launch.
    let mut f_all = Vec::with_capacity(m * len * EXT_DEGREE);
    let mut g_all = Vec::with_capacity(m * len * EXT_DEGREE);
    for h in 0..m {
        for e in &fs[h] {
            f_all.extend(ext_u64s(e));
        }
        for e in &gs[h] {
            g_all.extend(ext_u64s(e));
        }
    }
    let powers_flat: Vec<u64> = powers.iter().flat_map(ext_u64s).collect();

    let ctx = unsafe { zkml_gl2_bsc_init(f_all.as_ptr(), g_all.as_ptr(), m, n) };
    assert!(!ctx.is_null(), "gl2 batched sum-check device init failed");
    let rc = unsafe { zkml_gl2_bsc_set_powers(ctx, powers_flat.as_ptr()) };
    assert_eq!(rc, 0, "gl2 batched set_powers failed (rc={rc})");
    bsc_run_from_ctx(ctx, m, len, transcript)
}

fn bsc_run_from_ctx(
    ctx: *mut core::ffi::c_void,
    m: usize,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, crate::sumcheck_ext::BatchInstancesExtProof) {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, BatchInstancesExtProof};
    let n = len.trailing_zeros() as usize;
        let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for round in 0..n {
        let half = len >> (round + 1);
        let mut out6 = [0u64; 3 * EXT_DEGREE];
        let rc = unsafe { zkml_gl2_bsc_round(ctx, half, out6.as_mut_ptr()) };
        assert_eq!(rc, 0, "gl2 batched round kernel failed (rc={rc})");
        let combined: [Ext; 3] = core::array::from_fn(|i| ext_of_u64s(&out6[EXT_DEGREE * i..]));
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &combined);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        let rc = unsafe { zkml_gl2_bsc_fold(ctx, half, ext_u64s(&r).as_ptr()) };
        assert_eq!(rc, 0, "gl2 batched fold kernel failed (rc={rc})");
    }
    let mut out_f = vec![0u64; EXT_DEGREE * m];
    let mut out_g = vec![0u64; EXT_DEGREE * m];
    let rc = unsafe { zkml_gl2_bsc_finals(ctx, out_f.as_mut_ptr(), out_g.as_mut_ptr()) };
    assert_eq!(rc, 0, "gl2 batched finals download failed (rc={rc})");
    unsafe { zkml_gl2_bsc_free(ctx) };
    let f_finals: Vec<Ext> = (0..m).map(|h| ext_of_u64s(&out_f[EXT_DEGREE * h..])).collect();
    let g_finals: Vec<Ext> = (0..m).map(|h| ext_of_u64s(&out_g[EXT_DEGREE * h..])).collect();
    (point, BatchInstancesExtProof { round_polys, f_finals, g_finals })
}

unsafe extern "C" {
    fn zkml_wide_exp_fixed_host(
        tables: *const u64,
        table_size: i32,
        num_digits: i32,
        digits: *const u64,
        n_rows: i32,
        shift: u32,
        out: *mut u64,
    ) -> i32;
    fn zkml_wide_decompose_host(
        mag: *const u64,
        n: i32,
        total_bits: i32,
        digit_bits: i32,
        out: *mut u64,
    ) -> i32;
    fn zkml_wide_recompose_host(
        digits: *const u64,
        n: i32,
        num_digits: i32,
        digit_bits: i32,
        out: *mut u64,
    ) -> i32;
    fn zkml_rope_apply_host(
        c: *const u64,
        s: *const u64,
        x: *const u64,
        rows: i32,
        cols: i32,
        y: *mut u64,
    ) -> i32;
}

pub fn wide_exp_fixed_gpu(
    tables_flat: &[u64],
    table_size: usize,
    num_digits: usize,
    digits_flat: &[u64],
    n_rows: usize,
    shift: u32,
) -> Option<Vec<u64>> {
    if n_rows == 0 {
        return Some(Vec::new());
    }
    assert_eq!(tables_flat.len(), num_digits * table_size, "tables_flat layout");
    assert_eq!(digits_flat.len(), n_rows * num_digits, "digits_flat layout");
    let mut out = crate::backend::d2h_dest::<u64>(n_rows);
    let rc = unsafe {
        zkml_wide_exp_fixed_host(
            tables_flat.as_ptr(),
            table_size as i32,
            num_digits as i32,
            digits_flat.as_ptr(),
            n_rows as i32,
            shift,
            out.as_mut_ptr(),
        )
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// Integer digit decompose on device (cuda/wide_decompose.cu): each of `mags.len()`
/// magnitudes into `total_bits/digit_bits` little-endian digits, flat row-major
/// (`out[e*num_digits + d]`). Bit-identical to `wide::decompose_digits` per element
/// (gated by `decompose_recompose_kernel_model_matches_cpu_bit_for_bit`). `None` on
/// a CUDA error.
pub fn decompose_digits_gpu(mags: &[u64], total_bits: usize, digit_bits: usize) -> Option<Vec<u64>> {
    assert_eq!(total_bits % digit_bits, 0, "total_bits must be a multiple of digit_bits");
    let n = mags.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let num_digits = total_bits / digit_bits;
    let mut out = crate::backend::d2h_dest::<u64>(n * num_digits);
    let rc = unsafe {
        zkml_wide_decompose_host(mags.as_ptr(), n as i32, total_bits as i32, digit_bits as i32, out.as_mut_ptr())
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// Integer digit recompose on device (cuda/wide_decompose.cu): fold `n*num_digits`
/// flat little-endian digits back into `n` magnitudes. Bit-identical to
/// `wide::recompose_digits` per element. `None` on a CUDA error.
pub fn recompose_digits_gpu(digits_flat: &[u64], num_digits: usize, digit_bits: usize) -> Option<Vec<u64>> {
    if digits_flat.is_empty() {
        return Some(Vec::new());
    }
    assert_eq!(digits_flat.len() % num_digits, 0, "digits_flat length must be a multiple of num_digits");
    let n = digits_flat.len() / num_digits;
    let mut out = crate::backend::d2h_dest::<u64>(n);
    let rc = unsafe {
        zkml_wide_recompose_host(digits_flat.as_ptr(), n as i32, num_digits as i32, digit_bits as i32, out.as_mut_ptr())
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// RoPE apply witness on device (cuda/rope_apply.cu), over CANONICAL-u64
/// Goldilocks operands (row-major, `rows*cols`, `cols>=2`): computes
/// `y[k] = C[k]·X[k] + S[k]·X[row*cols + (j^1)]` with `gl_mul`/`gl_add`, equal to
/// `rope::rope_apply` element-for-element (gated by
/// `rope_apply_kernel_model_matches_cpu_bit_for_bit`). C/S are the public
/// cos/±sin tables (trig baked in host-side). `None` on a CUDA error.
pub fn rope_apply_gpu(c: &[u64], s: &[u64], x: &[u64], rows: usize, cols: usize) -> Option<Vec<u64>> {
    if rows == 0 || cols == 0 {
        return Some(Vec::new());
    }
    let n = rows * cols;
    assert_eq!(c.len(), n, "c layout");
    assert_eq!(s.len(), n, "s layout");
    assert_eq!(x.len(), n, "x layout");
    let mut y = crate::backend::d2h_dest::<u64>(n);
    let rc = unsafe { zkml_rope_apply_host(c.as_ptr(), s.as_ptr(), x.as_ptr(), rows as i32, cols as i32, y.as_mut_ptr()) };
    if rc == 0 {
        Some(y)
    } else {
        None
    }
}

unsafe extern "C" {
    fn zkml_gl_affine_host(x: *const u64, c: u64, mask: *const u64, n: i64, y: *mut u64) -> i32;
    // Device-resident √d scale: consumes resident x/mask, returns a resident
    // scaled buffer (device ptr; nullptr on error, sets *rc; free via zkml_gl2_free).
    fn zkml_gl_affine_dev(d_x: *const u64, c: u64, d_mask: *const u64, n: i64, rc: *mut i32) -> *mut u64;
    fn zkml_softmax_rowsum_host(exp: *const u64, rows: i32, cols: i32, out_lo: *mut u64, out_hi: *mut u64) -> i32;
    fn zkml_softmax_rowsum_dev(d_exp: *const u64, rows: i32, cols: i32, out_lo: *mut u64, out_hi: *mut u64) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn zkml_softmax_requant_host(
        num_lo: *const u64,
        num_hi: *const u64,
        d_lo: *const u64,
        d_hi: *const u64,
        up: i32,
        rows: i32,
        cols: i32,
        q_sign: *mut u8,
        q_mag: *mut u64,
        rem_sign: *mut u8,
        rem_mag: *mut u64,
    ) -> i32;
    fn zkml_gl_rowdot_host(p: *const u64, gp: *const u64, rows: i32, cols: i32, out: *mut u64) -> i32;
    fn zkml_gl_rowdot_dev(d_p: *const u64, d_gp: *const u64, rows: i32, cols: i32, out: *mut u64) -> i32;
}

/// √d score scale on device (cuda/resident_attn_ops.cu): `y[k] = x[k]·c + mask[k]`
/// over canonical-u64 Goldilocks, `c = to_u64(pow2(-half))`. Equals the forward's
/// `scaled = scores·2^-½ + mask` element-for-element (gated by
/// `resident::attn::ops::tests::gl_affine_model_matches_forward_scale`). `None` on a
/// CUDA error so the caller keeps the CPU path.
pub fn gl_affine_gpu(x: &[u64], c: u64, mask: &[u64]) -> Option<Vec<u64>> {
    let n = x.len();
    assert_eq!(mask.len(), n, "mask/x length mismatch");
    if n == 0 {
        return Some(Vec::new());
    }
    let mut y = crate::backend::d2h_dest::<u64>(n);
    let rc = unsafe { zkml_gl_affine_host(x.as_ptr(), c, mask.as_ptr(), n as i64, y.as_mut_ptr()) };
    if rc == 0 {
        Some(y)
    } else {
        None
    }
}

/// Device-resident √d scale: the scores `d_x` (from the resident QKᵀ recombine)
/// and the pinned public `d_mask` stay on device; the scaled scores land RESIDENT
/// (a [`GpuMatrix`]) to feed the exp kernel with no host round-trip (the residency
/// INVARIANT). Same field arithmetic as [`gl_affine_gpu`]. `None` on a CUDA error.
///
/// # Safety
/// `d_x` and `d_mask` must be valid device pointers to at least `n` canonical-u64
/// Goldilocks for the duration of the call.
#[cfg(feature = "cuda_kernels")]
pub unsafe fn gl_affine_resident(d_x: *const u64, c: u64, d_mask: *const u64, n: usize) -> Option<GpuMatrix> {
    if n == 0 {
        return None;
    }
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_gl_affine_dev(d_x, c, d_mask, n as i64, &mut rc as *mut i32) };
    if ptr.is_null() {
        return None;
    }
    Some(GpuMatrix::from_device(ptr as usize, n))
}

/// softmax per-row denominator on device: `Σ_c exp[r*cols+c]` accumulated in u128,
/// returned per row. `exp` are the fixed-point `wide_exp` numerators. Equals the
/// forward's `sum_exp_raw` (gated by `resident::attn::ops::tests::rowsum_model_matches_forward_sum`).
/// `None` on a CUDA error.
pub fn softmax_rowsum_gpu(exp: &[u64], rows: usize, cols: usize) -> Option<Vec<u128>> {
    assert_eq!(exp.len(), rows * cols, "exp layout");
    if rows == 0 || cols == 0 {
        return Some(vec![0u128; rows]);
    }
    let (mut lo, mut hi) = (crate::backend::d2h_dest::<u64>(rows), crate::backend::d2h_dest::<u64>(rows));
    let rc =
        unsafe { zkml_softmax_rowsum_host(exp.as_ptr(), rows as i32, cols as i32, lo.as_mut_ptr(), hi.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    Some((0..rows).map(|r| ((hi[r] as u128) << 64) | lo[r] as u128).collect())
}

/// Device-resident rowsum: `d_exp` already resident (e.g. the exp recombine
/// output); only the small per-row u128 sums cross D->H. Same result as
/// [`softmax_rowsum_gpu`].
///
/// # Safety
/// `d_exp` must be a valid device pointer to at least `rows*cols` canonical-u64.
#[cfg(feature = "cuda_kernels")]
pub unsafe fn softmax_rowsum_resident(d_exp: *const u64, rows: usize, cols: usize) -> Option<Vec<u128>> {
    if rows == 0 || cols == 0 {
        return Some(vec![0u128; rows]);
    }
    let (mut lo, mut hi) = (crate::backend::d2h_dest::<u64>(rows), crate::backend::d2h_dest::<u64>(rows));
    let rc = unsafe { zkml_softmax_rowsum_dev(d_exp, rows as i32, cols as i32, lo.as_mut_ptr(), hi.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    Some((0..rows).map(|r| ((hi[r] as u128) << 64) | lo[r] as u128).collect())
}

pub fn softmax_requant_gpu(
    numerator_int: &[i128],
    d_int: &[u128],
    up: u32,
    rows: usize,
    cols: usize,
) -> Option<Vec<crate::resident::attn::ops::RequantCell>> {
    use crate::resident::attn::ops::{i128_to_lo_hi, u128_to_lo_hi, RequantCell};
    assert_eq!(numerator_int.len(), rows * cols, "numerator layout");
    assert_eq!(d_int.len(), rows, "denominator layout");
    let total = rows * cols;
    if total == 0 {
        return Some(Vec::new());
    }
    let (mut num_lo, mut num_hi) = (Vec::with_capacity(total), Vec::with_capacity(total));
    for &n in numerator_int {
        let (lo, hi) = i128_to_lo_hi(n);
        num_lo.push(lo);
        num_hi.push(hi);
    }
    let (mut d_lo, mut d_hi) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for &d in d_int {
        let (lo, hi) = u128_to_lo_hi(d);
        d_lo.push(lo);
        d_hi.push(hi);
    }
    let mut q_sign = crate::backend::d2h_dest::<u8>(total);
    let mut q_mag = crate::backend::d2h_dest::<u64>(total);
    let mut rem_sign = crate::backend::d2h_dest::<u8>(total);
    let mut rem_mag = crate::backend::d2h_dest::<u64>(total);
    let rc = unsafe {
        zkml_softmax_requant_host(
            num_lo.as_ptr(),
            num_hi.as_ptr(),
            d_lo.as_ptr(),
            d_hi.as_ptr(),
            up as i32,
            rows as i32,
            cols as i32,
            q_sign.as_mut_ptr(),
            q_mag.as_mut_ptr(),
            rem_sign.as_mut_ptr(),
            rem_mag.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return None;
    }
    Some(
        (0..total)
            .map(|i| RequantCell {
                q_sign: q_sign[i] != 0,
                q_mag: q_mag[i],
                rem_sign: rem_sign[i] != 0,
                rem_mag: rem_mag[i],
            })
            .collect(),
    )
}

/// dsoftmax per-row dot on device: `⟨p, grad_p⟩` per row over Goldilocks (gated by
/// `resident::attn::ops::tests::rowdot_model_matches_dsoftmax_dot`). `None` on a CUDA
/// error.
pub fn gl_rowdot_gpu(p: &[u64], gp: &[u64], rows: usize, cols: usize) -> Option<Vec<u64>> {
    assert_eq!(p.len(), rows * cols, "p layout");
    assert_eq!(gp.len(), rows * cols, "gp layout");
    if rows == 0 || cols == 0 {
        return Some(vec![0u64; rows]);
    }
    let mut out = crate::backend::d2h_dest::<u64>(rows);
    let rc = unsafe { zkml_gl_rowdot_host(p.as_ptr(), gp.as_ptr(), rows as i32, cols as i32, out.as_mut_ptr()) };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// Device-resident dsoftmax dot: `d_p`/`d_gp` already resident; only the small
/// per-row dot vector crosses D->H (it is revealed/absorbed anyway). Same result
/// as [`gl_rowdot_gpu`].
///
/// # Safety
/// `d_p` and `d_gp` must be valid device pointers to at least `rows*cols` canonical-u64.
#[cfg(feature = "cuda_kernels")]
pub unsafe fn gl_rowdot_resident(d_p: *const u64, d_gp: *const u64, rows: usize, cols: usize) -> Option<Vec<u64>> {
    if rows == 0 || cols == 0 {
        return Some(vec![0u64; rows]);
    }
    let mut out = crate::backend::d2h_dest::<u64>(rows);
    let rc = unsafe { zkml_gl_rowdot_dev(d_p, d_gp, rows as i32, cols as i32, out.as_mut_ptr()) };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

// --- `&GpuMatrix`-handle wrappers over the raw-pointer resident attn ops -------
// The `gl_affine_resident` / `softmax_rowsum_resident` / `gl_rowdot_resident`
// entry points above take raw `*const u64` device pointers; `GpuMatrix::ptr` is
// module-private, so a caller outside `gpu_ntt` (the `GpuPipeline` resident attn
// methods) cannot form those pointers. These thin wrappers take the RESIDENT
// handle by reference and access `.ptr` in-module: mirroring the MLP-op
// `resident_hadamard_dev`/`resident_rmsnorm_dev` handle wrappers. No new kernel.

/// √d score scale over a RESIDENT `x` + a RESIDENT public `mask`, result RESIDENT
/// (`n`). Handle form of [`gl_affine_resident`].
#[cfg(feature = "cuda_kernels")]
pub fn resident_gl_affine_dev(x: &GpuMatrix, c: u64, mask: &GpuMatrix, n: usize) -> Option<GpuMatrix> {
    assert_eq!(x.len, n, "affine x length mismatch");
    assert_eq!(mask.len, n, "affine mask length mismatch");
    unsafe { gl_affine_resident(x.ptr as *const u64, c, mask.ptr as *const u64, n) }
}

/// softmax per-row denominator over a RESIDENT `exp`; only the per-row u128 reveal
/// crosses D→H. Handle form of [`softmax_rowsum_resident`].
#[cfg(feature = "cuda_kernels")]
pub fn resident_softmax_rowsum_dev(exp: &GpuMatrix, rows: usize, cols: usize) -> Option<Vec<u128>> {
    assert_eq!(exp.len, rows * cols, "rowsum exp shape mismatch");
    unsafe { softmax_rowsum_resident(exp.ptr as *const u64, rows, cols) }
}

/// dsoftmax per-row dot over RESIDENT `p`/`gp`; only the per-row dot reveal crosses
/// D→H. Handle form of [`gl_rowdot_resident`].
#[cfg(feature = "cuda_kernels")]
pub fn resident_gl_rowdot_dev(p: &GpuMatrix, gp: &GpuMatrix, rows: usize, cols: usize) -> Option<Vec<u64>> {
    assert_eq!(p.len, rows * cols, "rowdot p shape mismatch");
    assert_eq!(gp.len, rows * cols, "rowdot gp shape mismatch");
    unsafe { gl_rowdot_resident(p.ptr as *const u64, gp.ptr as *const u64, rows, cols) }
}

/// Register a GF(p²) ext buffer DEVICE-RESIDENT: the `n` elements are laid out as
/// `2·n` interleaved u64 (c0,c1): exactly the layout `zkml_gl2_sc_init_dev` and
/// the `zkml_gl2_restrict_dev2` output use. Returns a [`GpuMatrix`] of len `2·n`
/// (its `Drop` frees the allocation). The Stage-3 device backing for
/// `GpuPipeline::upload_ext`. `None` on any CUDA error (caller keeps the mirror).
pub fn register_ext(v: &[Ext]) -> Option<GpuMatrix> {
    let flat = flat_ext_for_upload(v);
    GpuMatrix::register(&flat)
}

/// Single restrict of a DEVICE-RESIDENT base matrix `m` (viewed `rows × cols`
/// row-major) by the SMALL ext eq-vector, leaving the GF(p²) ext operand RESIDENT
/// on the device: returned as a [`GpuMatrix`] holding `2·n_out` interleaved u64
/// (c0,c1). Only `eq` crosses H→D; the result never comes back, so the next
/// resident op (`sumcheck_resident_dev`) consumes it in place. Same base×ext GEMV
/// kernel (`zkml_gl2_restrict_dev2`) as `GpuMatrix::restrict` /
/// `restrict_base_by_ext`, hence bit-identical values; the only difference is the
/// output stays on the GPU. The Stage-3 device path for `GpuPipeline::restrict`.
/// `None` on any CUDA error so the caller falls back to the CPU mirror.
pub fn restrict_resident_dev_single(
    m: &GpuMatrix,
    eq: &[Ext],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
) -> Option<GpuMatrix> {
    assert_eq!(rows * cols, m.len, "restrict shape must match the resident buffer");
    let (n_eq, n_out) = if collapse_rows { (rows, cols) } else { (cols, rows) };
    assert_eq!(eq.len(), n_eq, "eq length must match the collapsed axis");
    let eq_flat: Vec<u64> = eq.iter().flat_map(ext_u64s).collect();
    #[cfg(test)]
    let _rl = restrict_test_lock();
    let d_out = unsafe {
        zkml_gl2_restrict_dev2(m.ptr as *const u64, eq_flat.as_ptr(), rows, cols, collapse_rows as i32)
    };
    if d_out.is_null() {
        None
    } else {
        // Ext operand: n_out GF(p²) elements = 2·n_out u64 on the device.
        Some(GpuMatrix::from_device(d_out as usize, n_out * EXT_DEGREE))
    }
}

/// Like [`restrict_resident_dev_single`], building `eq(point, .)` on device into
/// `s_eq` so only the `point.len()` public coordinates cross H2D.
pub fn restrict_resident_dev_point(
    m: &GpuMatrix,
    point: &[Ext],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
) -> Option<GpuMatrix> {
    assert_eq!(rows * cols, m.len, "restrict shape must match the resident buffer");
    let (n_eq, n_out) = if collapse_rows { (rows, cols) } else { (cols, rows) };
    assert_eq!(1usize << point.len(), n_eq, "point length must match the collapsed axis");
    let pt_flat: Vec<u64> = point.iter().flat_map(ext_u64s).collect();
    #[cfg(test)]
    let _rl = restrict_test_lock();
    let d_out = unsafe {
        zkml_gl2_restrict_dev2_point(
            m.ptr as *const u64,
            pt_flat.as_ptr(),
            point.len(),
            rows,
            cols,
            collapse_rows as i32,
        )
    };
    if d_out.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(d_out as usize, n_out * EXT_DEGREE))
    }
}

/// Product sum-check `Σ_x f(x)·g(x)` over two DEVICE-RESIDENT ext operands `d_f`,
/// `d_g` (each `out_len` GF(p²) elements = `2·out_len` u64), run entirely on the
/// resident buffers: the O(2ⁿ) operands are folded IN PLACE across rounds and
/// never cross the bus: only the transcript scalars do (3 GF(p²) out / 1 in per
/// round, via the shared `sc_run_from_ctx` loop). Bit-identical to `prove_ext` /
/// `prove_ext_gpu` on the same operands (same round-poly + Fiat–Shamir binding),
/// so the ordinary verifier accepts unchanged. The Stage-3 device path for
/// `GpuPipeline::sumcheck_resident`. Does NOT free `d_f`/`d_g`: their `GpuMatrix`
/// owners do, and `sc_init_dev` copies them into its own context.
pub fn sumcheck_resident_dev(
    d_f: &GpuMatrix,
    d_g: &GpuMatrix,
    out_len: usize,
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, crate::sumcheck_ext::SumcheckExtProof, Vec<Ext>, Ext, Ext) {
    let ctx = unsafe { zkml_gl2_sc_init_dev(d_f.ptr as *const u64, d_g.ptr as *const u64, out_len) };
    assert!(!ctx.is_null(), "resident sc_init_dev failed");
    sc_run_from_ctx(ctx, out_len, transcript)
}

/// The DEGREE-3 twin of [`sumcheck_resident_dev`]: `Σ_x f(x)·g(x)·h(x)` over
/// THREE device-resident ext operands (`n_elems` GF(p²) each = `2·n_elems` u64),
/// folded IN PLACE across rounds. Only the transcript crosses the bus: 4 GF(p²)
/// round-poly evals out (`X = 0,1,2,3`), one GF(p²) challenge in, per round.
///
/// This is the device path for [`crate::gpu_pipeline::GpuPipeline::sumcheck3_resident`],
/// i.e. for `resident::reduce::hadamard_reduce` (`eq · a · b`). It was the LAST
/// resident op with no device path, which is why the crypto-side ext ops could
/// not drop their CPU-mirror oracle: they feed this one.
///
/// BIT-IDENTICAL to `sumcheck_ext::prove3_ext` on the same operands: same
/// round-poly convention (the multilinear pair extended to `X = 2,3` by repeated
/// addition of the difference), same 8-limb absorb, same fold: so the ordinary
/// `verify3_ext` accepts the returned proof unchanged. The pre-hardware anchor is
/// [`crate::gpu_ref_models::sumcheck3_resident_model`] (an independent replica of
/// this exact loop, pinned against `prove3_ext` on every build, no GPU needed);
/// the hardware gate is `sumcheck3_resident_dev_matches_cpu`.
///
/// `None`: so the caller keeps the host `prove3_ext`: ONLY on a device-init
/// failure, which happens BEFORE the transcript is touched. Once the round loop
/// has absorbed a round poly the transcript cannot be un-advanced, so a later
/// CUDA error panics rather than silently handing back a proof built on a
/// polluted transcript. Does NOT free `d_f`/`d_g`/`d_h` (their `GpuMatrix` owners
/// do; `sc3_init_dev` copies them into its own context).
#[allow(clippy::type_complexity)]
pub fn sumcheck3_resident_dev(
    d_f: &GpuMatrix,
    d_g: &GpuMatrix,
    d_h: &GpuMatrix,
    n_elems: usize,
    transcript: &mut crate::transcript::Transcript,
) -> Option<(
    Ext,
    crate::sumcheck_ext::Sumcheck3ExtProof,
    Vec<Ext>,
    Ext,
    Ext,
    Ext,
)> {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::Sumcheck3ExtProof;
    assert_eq!(d_f.len, n_elems * EXT_DEGREE, "sumcheck3_resident_dev: f is not EXT_DEGREE·n_elems u64");
    assert_eq!(d_g.len, n_elems * EXT_DEGREE, "sumcheck3_resident_dev: g is not EXT_DEGREE·n_elems u64");
    assert_eq!(d_h.len, n_elems * EXT_DEGREE, "sumcheck3_resident_dev: h is not EXT_DEGREE·n_elems u64");
    let n = n_elems.trailing_zeros() as usize;
    assert_eq!(1usize << n, n_elems, "power-of-two length");
    let ctx = unsafe {
        zkml_gl2_sc3_init_dev(
            d_f.ptr as *const u64,
            d_g.ptr as *const u64,
            d_h.ptr as *const u64,
            n_elems,
        )
    };
    if ctx.is_null() {
        // Nothing absorbed yet: the caller can still run the host prover.
        return None;
    }
        let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Ext::zero();
    for round in 0..n {
        let half = n_elems >> (round + 1);
        let mut out8 = [0u64; 4 * EXT_DEGREE];
        let rc = unsafe { zkml_gl2_sc3_round(ctx, half, out8.as_mut_ptr()) };
        assert_eq!(rc, 0, "gl2 degree-3 sum-check round kernel failed (rc={rc})");
        let rp = [
            ext_of_u64s(&out8[0..]),
            ext_of_u64s(&out8[EXT_DEGREE..]),
            ext_of_u64s(&out8[2 * EXT_DEGREE..]),
            ext_of_u64s(&out8[3 * EXT_DEGREE..]),
        ];
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        // Same absorb as sumcheck_ext::prove3_ext (form (b) at version 4).
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        let rc = unsafe { zkml_gl2_sc3_fold(ctx, half, ext_u64s(&r).as_ptr()) };
        assert_eq!(rc, 0, "gl2 degree-3 sum-check fold kernel failed (rc={rc})");
    }
    let (mut f2, mut g2, mut h2) = ([0u64; EXT_DEGREE], [0u64; EXT_DEGREE], [0u64; EXT_DEGREE]);
    let rc = unsafe {
        zkml_gl2_sc3_final(ctx, f2.as_mut_ptr(), g2.as_mut_ptr(), h2.as_mut_ptr())
    };
    assert_eq!(rc, 0, "gl2 degree-3 sum-check final download failed (rc={rc})");
    unsafe { zkml_gl2_sc3_free(ctx) };
    Some((
        claimed_sum,
        Sumcheck3ExtProof { round_polys },
        point,
        ext_of_u64s(&f2),
        ext_of_u64s(&g2),
        ext_of_u64s(&h2),
    ))
}

/// Host-operand entry to the degree-3 resident sum-check (the GPU twin of
/// `sumcheck_ext::prove3_ext`, as `prove_ext_gpu` is of `prove_ext`): uploads
/// `f,g,h` once, then runs the same resident round loop. Used by the hardware
/// gate; production callers hold resident operands and use
/// [`sumcheck3_resident_dev`] instead.
#[allow(clippy::type_complexity)]
pub fn prove3_ext_gpu(
    f: &[Ext],
    g: &[Ext],
    h: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> Option<(
    Ext,
    crate::sumcheck_ext::Sumcheck3ExtProof,
    Vec<Ext>,
    Ext,
    Ext,
    Ext,
)> {
    assert_eq!(f.len(), g.len());
    assert_eq!(f.len(), h.len());
    let (fr, gr, hr) = (register_ext(f)?, register_ext(g)?, register_ext(h)?);
    sumcheck3_resident_dev(&fr, &gr, &hr, f.len(), transcript)
}

#[allow(clippy::type_complexity)]
pub fn ftree_layer_sumcheck_gpu(
    eq: &[Ext],
    a0: &[Ext],
    b0: &[Ext],
    a1: &[Ext],
    b1: &[Ext],
    lam: Ext,
    transcript: &mut crate::transcript::Transcript,
) -> Option<(Vec<[Ext; 4]>, Vec<Ext>, Ext, Ext, Ext, Ext)>
{
    use crate::goldilocks::challenge_goldilocks2;
    let len = eq.len();
    for v in [a0, b0, a1, b1] {
        assert_eq!(v.len(), len, "ftree_layer_sumcheck_gpu: operand length mismatch");
    }
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");
    let flat = |v: &[Ext]| -> Vec<u64> {
        v.iter().flat_map(ext_u64s).collect()
    };
    let f_eq = flat(eq);
    let f_c0 = flat(&a0.iter().zip(b0).map(|(&x, &y)| x + lam * y).collect::<Vec<_>>());
    let (f_b0, f_a1, f_b1) = (flat(b0), flat(a1), flat(b1));
    // Both contexts up BEFORE the first transcript write, so a failure of either
    // is still a clean fall-through to the host loop.
    let ctx_a =
        unsafe { zkml_gl2_sc3_init(f_eq.as_ptr(), f_c0.as_ptr(), f_b1.as_ptr(), len) };
    if ctx_a.is_null() {
        return None;
    }
    let ctx_b =
        unsafe { zkml_gl2_sc3_init(f_eq.as_ptr(), f_a1.as_ptr(), f_b0.as_ptr(), len) };
    if ctx_b.is_null() {
        unsafe { zkml_gl2_sc3_free(ctx_a) };
        return None;
    }
        let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for round in 0..n {
        let half = len >> (round + 1);
        let (mut oa, mut ob) = ([0u64; 4 * EXT_DEGREE], [0u64; 4 * EXT_DEGREE]);
        let rc = unsafe { zkml_gl2_sc3_round(ctx_a, half, oa.as_mut_ptr()) };
        assert_eq!(rc, 0, "ftree layer round kernel (ctx A) failed (rc={rc})");
        let rc = unsafe { zkml_gl2_sc3_round(ctx_b, half, ob.as_mut_ptr()) };
        assert_eq!(rc, 0, "ftree layer round kernel (ctx B) failed (rc={rc})");
        // Σ_x eq·c0·b1 + Σ_x eq·a1·b0, evaluation by evaluation.
        let rp = [
            ext_of_u64s(&oa[0..]) + ext_of_u64s(&ob[0..]),
            ext_of_u64s(&oa[EXT_DEGREE..]) + ext_of_u64s(&ob[EXT_DEGREE..]),
            ext_of_u64s(&oa[2 * EXT_DEGREE..]) + ext_of_u64s(&ob[2 * EXT_DEGREE..]),
            ext_of_u64s(&oa[3 * EXT_DEGREE..]) + ext_of_u64s(&ob[3 * EXT_DEGREE..]),
        ];
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        for (ctx, which) in [(ctx_a, 'A'), (ctx_b, 'B')] {
            let rc = unsafe { zkml_gl2_sc3_fold(ctx, half, ext_u64s(&r).as_ptr()) };
            assert_eq!(rc, 0, "ftree layer fold kernel (ctx {which}) failed (rc={rc})");
        }
    }
    let (mut ea, mut c0f, mut b1f) = ([0u64; EXT_DEGREE], [0u64; EXT_DEGREE], [0u64; EXT_DEGREE]);
    let (mut eb, mut a1f, mut b0f) = ([0u64; EXT_DEGREE], [0u64; EXT_DEGREE], [0u64; EXT_DEGREE]);
    let rc =
        unsafe { zkml_gl2_sc3_final(ctx_a, ea.as_mut_ptr(), c0f.as_mut_ptr(), b1f.as_mut_ptr()) };
    assert_eq!(rc, 0, "ftree layer final download (ctx A) failed (rc={rc})");
    let rc =
        unsafe { zkml_gl2_sc3_final(ctx_b, eb.as_mut_ptr(), a1f.as_mut_ptr(), b0f.as_mut_ptr()) };
    assert_eq!(rc, 0, "ftree layer final download (ctx B) failed (rc={rc})");
    unsafe {
        zkml_gl2_sc3_free(ctx_a);
        zkml_gl2_sc3_free(ctx_b);
    }
    debug_assert_eq!(ea, eb, "the two contexts fold the SAME eq by the SAME challenges");
    let (c0v, b0v) = (ext_of_u64s(&c0f), ext_of_u64s(&b0f));
    Some((round_polys, point, c0v - lam * b0v, b0v, ext_of_u64s(&a1f), ext_of_u64s(&b1f)))
}

unsafe extern "C" {
    fn zkml_resident_hadamard(d_a: *const u64, d_b: *const u64, n: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_dmul(
        d_grad_h: *const u64,
        d_up: *const u64,
        d_silu: *const u64,
        n: usize,
        out_grad_silu: *mut *mut u64,
        out_grad_up: *mut *mut u64,
    ) -> i32;
    fn zkml_resident_gather(
        d_table_out: *const u64,
        table_len: usize,
        h_perm: *const u32,
        n: usize,
        rc: *mut i32,
    ) -> *mut u64;
    fn zkml_fwd3_silu_gather(
        d_gate: *const u64,
        d_table_out: *const u64,
        table_len: usize,
        n: usize,
        pow2_frac: u64,
        pow2_cap: u64,
        frac_ok: i32,
        exp2: i32,
        format: i32,
        rc: *mut i32,
    ) -> *mut u64;
    fn zkml_fwd3_silu_gather_dst(
        d_gate: *const u64,
        d_table_out: *const u64,
        d_out: *mut u64,
        table_len: usize,
        n: usize,
        pow2_frac: u64,
        pow2_cap: u64,
        frac_ok: i32,
        exp2: i32,
        format: i32,
        s: *mut std::ffi::c_void,
    ) -> i32;
    fn zkml_resident_rmsnorm(d_x: *const u64, h_rf: *const u64, rows: usize, cols: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_drmsnorm(
        d_grad_normed: *const u64,
        d_x: *const u64,
        h_rf: *const u64,
        h_coef: *const u64,
        rows: usize,
        cols: usize,
        rc: *mut i32,
    ) -> *mut u64;
}

/// Elementwise hadamard product `out = a ⊙ b` of two DEVICE-RESIDENT base tensors
/// (`n` canonical-Goldilocks each), leaving the result RESIDENT (a [`GpuMatrix`] of
/// `n`). This is the MLP forward `h = silu ⊙ up`. Bit-identical to
/// `hadamard::hadamard` over Goldilocks (field mul).
pub fn resident_hadamard_dev(a: &GpuMatrix, b: &GpuMatrix, n: usize) -> Option<GpuMatrix> {
    assert_eq!(a.len, n, "a length mismatch");
    assert_eq!(b.len, n, "b length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_hadamard(a.ptr as *const u64, b.ptr as *const u64, n, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

/// The d-hadamard (VJP of `h = silu ⊙ up`) on DEVICE-RESIDENT operands: returns the
/// two RESIDENT gradient tensors `(grad_silu, grad_up)` where
/// `grad_silu = grad_h ⊙ up`, `grad_up = grad_h ⊙ silu` (`n` each). Bit-identical
/// to the CPU elementwise field products (stark/mlp/backward_ext.rs).
pub fn resident_dmul_dev(
    grad_h: &GpuMatrix,
    up: &GpuMatrix,
    silu: &GpuMatrix,
    n: usize,
) -> Option<(GpuMatrix, GpuMatrix)> {
    assert_eq!(grad_h.len, n, "grad_h length mismatch");
    assert_eq!(up.len, n, "up length mismatch");
    assert_eq!(silu.len, n, "silu length mismatch");
    let mut gs: *mut u64 = std::ptr::null_mut();
    let mut gu: *mut u64 = std::ptr::null_mut();
    let rc = unsafe {
        zkml_resident_dmul(
            grad_h.ptr as *const u64,
            up.ptr as *const u64,
            silu.ptr as *const u64,
            n,
            &mut gs as *mut *mut u64,
            &mut gu as *mut *mut u64,
        )
    };
    if rc != 0 || gs.is_null() || gu.is_null() {
        return None;
    }
    Some((GpuMatrix::from_device(gs as usize, n), GpuMatrix::from_device(gu as usize, n)))
}

pub fn resident_gather_dev(table: &GpuMatrix, perm: &[u32], n: usize) -> Option<GpuMatrix> {
    assert_eq!(perm.len(), n, "perm length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_resident_gather(table.ptr as *const u64, table.len, perm.as_ptr(), n, &mut rc as *mut i32)
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

/// Kernel parameters of the device SiLU gather for one (gate_frac, gate_shift).
#[derive(Clone, Copy, Debug)]
pub struct SiluParams {
    pub pow2_frac: u64,
    pub pow2_cap: u64,
    pub frac_ok: bool,
    pub exp2: i32,
    pub format: i32,
}

pub fn silu_params(gate_frac: u32, gate_shift: i64) -> SiluParams {
    use zkml_reduction::fp8::{grid, Fp8Grid};
    let mant = zkml_reduction::scale::MANTISSA_BITS;
    let p2 = |e: u32| to_u64(zkml_reduction::wide::pow2::<Goldilocks>(e as i32));
    SiluParams {
        pow2_frac: p2(gate_frac.min(mant)),
        pow2_cap: p2(gate_frac.min(mant)),
        frac_ok: gate_frac <= mant,
        exp2: (-(gate_frac as i64).saturating_add(gate_shift).clamp(-4096, 4096)) as i32,
        format: if grid() == Fp8Grid::Ocp448 { 3 } else { 0 },
    }
}

/// Enqueue-only SiLU gather into `out` (n words) on `stream`: the arena form for
/// the forward module. Open profile only; the refusal is the caller's `silu.rs`.
/// 0 or a `cudaError_t` (-2 for a bad shape).
///
/// # Safety
/// `gate`, `table` and `out` are valid device addresses of `n`, 256 and `n` words.
pub unsafe fn silu_gather_dst(
    gate: usize,
    table: usize,
    out: usize,
    table_len: usize,
    n: usize,
    q: SiluParams,
    stream: *mut std::ffi::c_void,
) -> i32 {
    zkml_fwd3_silu_gather_dst(
        gate as *const u64,
        table as *const u64,
        out as *mut u64,
        table_len,
        n,
        q.pow2_frac,
        q.pow2_cap,
        q.frac_ok as i32,
        q.exp2,
        q.format,
        stream,
    )
}

pub fn silu_gather_dev(table: &GpuMatrix, gate: &GpuMatrix, gate_frac: u32, gate_shift: i64) -> Option<GpuMatrix> {
    // The kernel branches on the gate value and reads the table at a gate-derived
    // index (R-SC5): refuse here too, not only in the caller.
    if let Err(e) = crate::resident::model::faithful_inference::silu_fused_allowed() {
        eprintln!("[FWD3-REFUSED] {e}");
        return None;
    }
    let q = silu_params(gate_frac, gate_shift);
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_fwd3_silu_gather(
            gate.ptr as *const u64,
            table.ptr as *const u64,
            table.len,
            gate.len,
            q.pow2_frac,
            q.pow2_cap,
            q.frac_ok as i32,
            q.exp2,
            q.format,
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, gate.len))
    }
}

/// RMSNorm forward `normed[r,c] = x[r,c]·rf[r]` on a DEVICE-RESIDENT `x`
/// (`rows × cols` row-major), with the per-row reciprocal-sqrt scalar `rf`
/// HOST-computed (O(seq); the arch's sanctioned host-scalar split). Output stays
/// RESIDENT (`rows·cols`). Bit-identical to `normed[r*dm+c] = x[r*dm+c] * rf`.
pub fn resident_rmsnorm_dev(x: &GpuMatrix, rf: &[Goldilocks], rows: usize, cols: usize) -> Option<GpuMatrix> {
    assert_eq!(x.len, rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "rf must be one scalar per row");
    let rf_u: Vec<u64> = rf.iter().map(|&e| to_u64(e)).collect();
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_rmsnorm(x.ptr as *const u64, rf_u.as_ptr(), rows, cols, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, rows * cols))
    }
}

/// RMSNorm backward VJP on DEVICE-RESIDENT `grad_normed`, `x` (`rows × cols`):
/// `grad_x[r,c] = rf[r]·grad_normed[r,c] − cr[r]·x[r,c]`, where
/// `cr[r] = coef[r]·(Σ_c grad_normed[r,c]·x[r,c])` and `coef[r] = rf[r]³·2^-nm` is
/// HOST-computed (O(seq)). The per-row dot is a device reduction; only `rf`/`coef`
/// (small) cross H→D. Output stays RESIDENT (`rows·cols`). Bit-identical to the CPU
/// drmsnorm (stark/mlp/backward_ext.rs).
pub fn resident_drmsnorm_dev(
    grad_normed: &GpuMatrix,
    x: &GpuMatrix,
    rf: &[Goldilocks],
    coef: &[Goldilocks],
    rows: usize,
    cols: usize,
) -> Option<GpuMatrix> {
    assert_eq!(grad_normed.len, rows * cols, "grad_normed shape mismatch");
    assert_eq!(x.len, rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "rf must be one scalar per row");
    assert_eq!(coef.len(), rows, "coef must be one scalar per row");
    let rf_u: Vec<u64> = rf.iter().map(|&e| to_u64(e)).collect();
    let coef_u: Vec<u64> = coef.iter().map(|&e| to_u64(e)).collect();
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_resident_drmsnorm(
            grad_normed.ptr as *const u64,
            x.ptr as *const u64,
            rf_u.as_ptr(),
            coef_u.as_ptr(),
            rows,
            cols,
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, rows * cols))
    }
}

unsafe extern "C" {
    // Standalone (deliverable #1): resident u64 buffer -> COMPACT int8 planes
    // (l*n, plane-major) resident on the device. scale>=0 = known dyadic scale;
    // scale<0 = off-grid. Writes *out_l (limb count), *out_scale (0 off-grid).
    fn zkml_ozaki_operand_planes_dev(
        d_in: *const u64,
        n: i32,
        scale: i32,
        out_l: *mut i32,
        out_scale: *mut i32,
        rc: *mut i32,
    ) -> *mut i8;
    fn zkml_ozaki_operand_planes_free(d: *mut i8);
    // D->H download of `n` int8 from a device buffer (GpuI8Planes gate validation).
    fn zkml_download_i8(d: *const i8, h: *mut i8, n: usize) -> i32;

    fn zkml_ozaki_gemm_recombine_resident_dev(
        d_a: *const u64,
        d_b: *const u64,
        s_a: i32,
        s_b: i32,
        m: i32,
        k: i32,
        n: i32,
        chunk: i32,
        fixed: i32,
        out_la: *mut i32,
        out_lb: *mut i32,
        rc: *mut i32,
    ) -> *mut u64;
}

/// The Ozaki int8 balanced-residue limb planes of a resident operand, RESIDENT on
/// the device (deliverable #1). `l` plane-major planes of `n` int8 each (plane `i`
/// at `[i*n .. (i+1)*n]`): the device twin of `ozaki_grad::flatten_planes`. Frees
/// the device buffer on drop.
pub struct GpuI8Planes {
    ptr: usize, // device pointer (int8), held as usize so the handle is Send
    n: usize,   // elements per plane
    l: usize,   // limb count
    scale: u32, // dyadic scale used (0 = off-grid)
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI; `Send`
// (moving the handle) is what that justifies. `Sync` is deliberately omitted ,
// see the note on `GpuMatrix`.
unsafe impl Send for GpuI8Planes {}

impl GpuI8Planes {
    /// Limb count `l` the operand decomposed into.
    pub fn limbs(&self) -> usize {
        self.l
    }
    /// Elements per plane.
    pub fn plane_len(&self) -> usize {
        self.n
    }
    /// The dyadic scale used (0 = off-grid balanced-residue path).
    pub fn scale(&self) -> u32 {
        self.scale
    }

    #[cfg(feature = "cuda_kernels")]
    pub fn download_i8(&self) -> Result<Vec<i8>, i32> {
        let mut h = crate::backend::d2h_dest::<i8>(self.l * self.n);
        let rc = unsafe {
            zkml_download_i8(self.ptr as *const i8, h.as_mut_ptr(), self.l * self.n)
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(h)
    }
}

impl Drop for GpuI8Planes {
    fn drop(&mut self) {
        #[cfg(test)]
        let _iso = oz_iso::entry();
        unsafe { zkml_ozaki_operand_planes_free(self.ptr as *mut i8) };
    }
}

/// Decompose a DEVICE-RESIDENT operand (`m`, viewed as `n` elements) into its
/// Ozaki int8 balanced-residue limb planes ON DEVICE (deliverable #1). `scale`:
/// `Some(s)` = on-grid known dyadic scale (`x·2^s` then balanced residue → few
/// limbs); `None` = off-grid (balanced residue of the value → up to 9 limbs). The
/// planes STAY resident (a [`GpuI8Planes`]); only the max-abs scalar crosses the
/// bus (never the O(2ⁿ) buffer). Bit-identical to `ozaki_grad::operand_planes_dev_model`
/// (== the host `decompose_operand_scaled`). `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn ozaki_operand_planes_dev(m: &GpuMatrix, scale: Option<u32>) -> Option<GpuI8Planes> {
    // l_min = 0 entry: copies a secret max-abs to the host and sets l from it
    // (R-SC2, R-284); hiding rows use the fixed entry of the GEMM only.
    if let Err(e) = zkml_reduction::skel::open_profile_ok() {
        eprintln!("[OZ-LMIN0-REFUSED] ozaki operand planes (data-sized limb count) refused: {e}");
        return None;
    }
    let scale_arg: i32 = match scale {
        Some(s) => s as i32,
        None => -1,
    };
    let mut out_l: i32 = 0;
    let mut out_scale: i32 = 0;
    let mut rc: i32 = 0;
    #[cfg(test)]
    let _iso = oz_iso::entry();
    let ptr = unsafe {
        zkml_ozaki_operand_planes_dev(
            m.ptr as *const u64,
            m.len as i32,
            scale_arg,
            &mut out_l as *mut i32,
            &mut out_scale as *mut i32,
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuI8Planes { ptr: ptr as usize, n: m.len, l: out_l as usize, scale: out_scale as u32 })
    }
}

/// rc of `zkml_ozaki_gemm_recombine_resident_dev` in fixed-digit mode when an
/// operand needs more digits than its public count (cuda/ozaki_operand_planes.cu).
#[cfg(feature = "cuda_kernels")]
const OZAKI_FIXED_EXCEEDED: i32 = -77;

#[cfg(feature = "cuda_kernels")]
pub fn ozaki_pool_trim() -> usize {
    #[cfg(test)]
    let _iso = oz_iso::entry();
    unsafe { zkml_ozaki_pool_trim() }
}

#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub fn ozaki_gemm_recombine_resident_dev(
    a: &GpuMatrix,
    b: &GpuMatrix,
    s_a: Option<u32>,
    s_b: Option<u32>,
    m: usize,
    k: usize,
    n: usize,
) -> Option<GpuMatrix> {
    assert_eq!(a.len, m * k, "resident-dev GEMM: a shape");
    assert_eq!(b.len, k * n, "resident-dev GEMM: b shape");
    let sa: i32 = s_a.map(|s| s as i32).unwrap_or(-1);
    let sb: i32 = s_b.map(|s| s as i32).unwrap_or(-1);
    let mut out_la: i32 = 0;
    let mut out_lb: i32 = 0;
    let mut rc: i32 = 0;
    #[cfg(test)]
    let _iso = oz_iso::entry();
    let ptr = unsafe {
        zkml_ozaki_gemm_recombine_resident_dev(
            a.ptr as *const u64,
            b.ptr as *const u64,
            sa,
            sb,
            m as i32,
            k as i32,
            n as i32,
            ozaki_chunk(),
            crate::ozaki_grad::fixed_limbs() as i32,
            &mut out_la as *mut i32,
            &mut out_lb as *mut i32,
            &mut rc as *mut i32,
        )
    };

    if ptr.is_null() && rc == OZAKI_FIXED_EXCEEDED {
        panic!(
            "[OZAKI-FIXED] refused: an operand of the {m}x{k}x{n} witness GEMM needs more digits than \
             its public count; with hiding on the digit-GEMM launch list must not depend on data"
        );
    }
    if !ptr.is_null() && crate::ozaki_grad::stats_enabled() {
        crate::ozaki_grad::report_gemm_limbs(
            "dev", m, k, n, s_a, s_b, out_la as usize, out_lb as usize, None, None,
        );
    }
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, m * n))
    }
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_resident_transpose(d_in: *const u64, rows: usize, cols: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_sgd(d_w: *const u64, d_g: *const u64, lr: u64, n: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_add(d_a: *const u64, d_b: *const u64, n: usize, rc: *mut i32) -> *mut u64;
}

/// Transpose a DEVICE-RESIDENT base matrix (`rows × cols` row-major) to
/// `cols × rows`, leaving the result RESIDENT (`rows·cols`). Bit-identical to the
/// CPU `out[c*rows+r] = m[r*cols+c]` (a pure index permutation). The `witness_gemm`
/// backward operands `xᵀ`/`Wᵀ`. `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn resident_transpose_dev(m: &GpuMatrix, rows: usize, cols: usize) -> Option<GpuMatrix> {
    assert_eq!(m.len, rows * cols, "transpose shape mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_transpose(m.ptr as *const u64, rows, cols, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, rows * cols))
    }
}

/// The fp32-master SGD update `w' = w − lr·g` on DEVICE-RESIDENT master `w` and
/// gradient `g` (`n` canonical Goldilocks each), `lr` the in-field learning rate;
/// output stays RESIDENT (`n`). Bit-identical to the CPU `a - lr*g`. `None` on any
/// CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn resident_sgd_dev(w: &GpuMatrix, g: &GpuMatrix, lr: Goldilocks, n: usize) -> Option<GpuMatrix> {
    assert_eq!(w.len, n, "sgd w length mismatch");
    assert_eq!(g.len, n, "sgd g length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_sgd(w.ptr as *const u64, g.ptr as *const u64, to_u64(lr), n, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

/// Elementwise field add `out = a + b` on two DEVICE-RESIDENT base tensors (`n`
/// canonical Goldilocks each); output stays RESIDENT (`n`). Bit-identical to the
/// CPU `x + y`. The backward adjoint join. `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn resident_add_dev(a: &GpuMatrix, b: &GpuMatrix, n: usize) -> Option<GpuMatrix> {
    assert_eq!(a.len, n, "add a length mismatch");
    assert_eq!(b.len, n, "add b length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_add(a.ptr as *const u64, b.ptr as *const u64, n, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

// ---- CPU-oracle models: the EXACT device algorithm in pure Rust (field space),
// so the laptop gate anchors the kernel's indexing/formula to an independent CPU
// reference WITHOUT a GPU (the .cu operates on canonical-u64 = to_u64(field), so
// the field-space model is byte-identical to the kernel by construction).
//
// THEY LIVE IN [`crate::gpu_ref_models`], NOT HERE: this module is feature-gated,
// so any test inside it silently disappears on the default build. The models and
// their GPU-free `*_model_matches_ref` gates are compiled unconditionally over
// there; only the `#[ignore]`d HARDWARE gates (real kernel vs model) stay here.
// Re-exported so `gpu_ntt::resident_field_*_model` keeps resolving. ------------
pub use crate::gpu_ref_models::{
    resident_field_add_model, resident_field_sgd_model, resident_field_transpose_model,
};

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_gl2_eq_weights(h_point: *const u64, n_vars: usize, rc: *mut i32) -> *mut u64;
    fn zkml_gl2_rlc(
        d_bufs: *const *const u64,
        h_coefs: *const u64,
        m: usize,
        n_elems: usize,
        rc: *mut i32,
    ) -> *mut u64;
    fn zkml_gl2_lift_base(d_base: *const u64, n_elems: usize, rc: *mut i32) -> *mut u64;
    fn zkml_gl2_product_sum(d_f: *const u64, d_g: *const u64, n_elems: usize, out2: *mut u64) -> i32;
    fn zkml_gl2_sparse_ext(
        n_elems: usize,
        h_idxs: *const u64,
        h_vals: *const u64,
        n_entries: usize,
        rc: *mut i32,
    ) -> *mut u64;
}

#[cfg(feature = "cuda_kernels")]
impl GpuMatrix {
    /// Allocate a zero-filled device ext buffer of `n_elems` elements and write
    /// sparse `(index, value)` entries directly on device (host-only `cudaMemsetAsync`
    /// + `cudaMemcpyAsync`, no compute kernel launch). `None` on invalid index or CUDA error.
    pub fn register_sparse_ext(n_elems: usize, entries: &[(usize, Ext)]) -> Option<Self> {
        if n_elems == 0 {
            return None;
        }
        let mut idxs: Vec<u64> = Vec::with_capacity(entries.len());
        let mut vals: Vec<u64> = Vec::with_capacity(entries.len() * EXT_DEGREE);
        for &(idx, v) in entries {
            if idx >= n_elems {
                return None;
            }
            idxs.push(idx as u64);
            vals.extend_from_slice(&ext_u64s(&v));
        }
        let mut rc: i32 = 0;
        #[cfg(test)]
        let _rl = restrict_test_lock();
        let ptr = unsafe {
            zkml_gl2_sparse_ext(n_elems, idxs.as_ptr(), vals.as_ptr(), idxs.len(), &mut rc as *mut i32)
        };
        if ptr.is_null() || rc != 0 {
            None
        } else {
            Some(Self::from_device(ptr as usize, n_elems * EXT_DEGREE))
        }
    }
}

#[cfg(feature = "cuda_kernels")]
pub fn eq_weights_ext_gpu(point: &[Ext]) -> Option<GpuMatrix> {
    let flat: Vec<u64> = point.iter().flat_map(ext_u64s).collect();
    let mut rc: i32 = 0;
    #[cfg(test)]
    let _rl = restrict_test_lock();
    let ptr = unsafe { zkml_gl2_eq_weights(flat.as_ptr(), point.len(), &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        // 2^n_vars ext elements = 2·2^n_vars u64.
        Some(GpuMatrix::from_device(ptr as usize, (1usize << point.len()) * EXT_DEGREE))
    }
}

#[cfg(feature = "cuda_kernels")]
pub fn rlc_ext_gpu(terms: &[(Ext, &GpuMatrix)], n_elems: usize) -> Option<GpuMatrix> {
    if terms.is_empty() || n_elems == 0 {
        return None;
    }
    let mut ptrs: Vec<*const u64> = Vec::with_capacity(terms.len());
    let mut coefs: Vec<u64> = Vec::with_capacity(terms.len() * EXT_DEGREE);
    for (c, buf) in terms {
        assert_eq!(buf.len, n_elems * EXT_DEGREE, "rlc_ext_gpu operand is not EXT_DEGREE·n_elems u64");
        ptrs.push(buf.ptr as *const u64);
        coefs.extend(ext_u64s(c));
    }
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_gl2_rlc(ptrs.as_ptr(), coefs.as_ptr(), terms.len(), n_elems, &mut rc as *mut i32)
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n_elems * EXT_DEGREE))
    }
}

/// Lift a DEVICE-RESIDENT BASE buffer (`n_elems` canonical-Goldilocks u64) into
/// the extension: `c0 = value`, `c1 = 0`: device-to-device, leaving the ext
/// result RESIDENT (`2·n_elems` u64). The device path for
/// `GpuPipeline::lift_ext_resident`, the one crypto-side op that consumes a
/// WITNESS buffer directly (claim batching lifts `x`, `x2`, `n1_op`, `normed`),
/// so doing it on-device is what removes that buffer's D→H. `None` on any CUDA
/// error.
#[cfg(feature = "cuda_kernels")]
pub fn lift_base_to_ext_gpu(base: &GpuMatrix, n_elems: usize) -> Option<GpuMatrix> {
    assert_eq!(base.len, n_elems, "lift_base_to_ext_gpu base length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_gl2_lift_base(base.ptr as *const u64, n_elems, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n_elems * EXT_DEGREE))
    }
}

#[cfg(feature = "cuda_kernels")]
pub fn product_sum_ext_gpu(f: &GpuMatrix, g: &GpuMatrix, n_elems: usize) -> Option<Ext> {
    assert_eq!(f.len, n_elems * EXT_DEGREE, "product_sum_ext_gpu f is not EXT_DEGREE·n_elems u64");
    assert_eq!(g.len, n_elems * EXT_DEGREE, "product_sum_ext_gpu g is not EXT_DEGREE·n_elems u64");
    let mut out2 = [0u64; EXT_DEGREE];
    let rc = unsafe {
        zkml_gl2_product_sum(f.ptr as *const u64, g.ptr as *const u64, n_elems, out2.as_mut_ptr())
    };
    if rc != 0 {
        None
    } else {
        Some(ext_of_u64s(&out2))
    }
}

// ---- CPU-oracle models: the EXACT device algorithm in pure Rust (field space).
// The .cu operates on canonical u64 = to_u64(field) with the same GF(p²)
// add/sub/mul, so a field-space replica of the kernel's INDEXING and REDUCTION
// ORDER is byte-identical to the kernel by construction.
//
// THEY LIVE IN [`crate::gpu_ref_models`], NOT HERE: see the note above the
// resident base-field re-export: a feature-gated module's tests never run on the
// default build, and these anchors are the only pre-hardware validation the
// kernels get. The GPU-free `*_model_matches_ref` + golden-vector gates moved
// with them; the `#[ignore]`d hardware gates below stay. Re-exported so
// `gpu_ntt::*_model` keeps resolving. ------------------------------------------
pub use crate::gpu_ref_models::{
    eq_weights_ext_model, lift_base_to_ext_model, product_sum_ext_model, rlc_ext_model,
    sumcheck3_fold_model, sumcheck3_resident_model, sumcheck3_round_poly_model,
};

pub use crate::gpu_ref_models::{
    gl2_restrict_model, restrict_cols_block_model, restrict_pick_row_tiles_model,
    restrict_rows_tiled_model, sumcheck2_batched_fold_model,
    batch_instances_gpu_driver_model, sumcheck2_batched_resident_model,
    sumcheck2_batched_round_poly_model, sumcheck2_fold_model,
    sumcheck2_resident_model, sumcheck2_round_poly_model,
};

// ===========================================================================
// FUSED fraction-tree layer sum-check: the safe wrapper.
//
// The host algebra (transcript, `c_j`, `L_j(X)`, the round-poly assembly) stays
// in `logup_ftree`; this is only the device state machine, so there is exactly
// one place that knows what a round polynomial is.
// ===========================================================================

/// Owns a `cuda/gl2_ftree_layer.cu` context for the life of ONE layer.
#[cfg(feature = "cuda_kernels")]
pub struct FtLayerDev {
    ctx: *mut core::ffi::c_void,
    ones: bool,
    zerocopy: bool,
}

#[cfg(feature = "cuda_kernels")]
impl Drop for FtLayerDev {
    fn drop(&mut self) {
        unsafe { zkml_gl2_ft_free(self.ctx) };
    }
}

#[cfg(feature = "cuda_kernels")]
impl FtLayerDev {
    /// `None`: nothing uploaded, nothing launched: if the context cannot be
    /// allocated, so the caller falls through to the host loop with the
    /// transcript untouched. `c0`/`a1` are ignored when `ones`.
    pub fn init(
        c0: &[[u64; EXT_DEGREE]],
        b0: &[[u64; EXT_DEGREE]],
        a1: &[[u64; EXT_DEGREE]],
        b1: &[[u64; EXT_DEGREE]],
        ones: bool,
        lam: [u64; EXT_DEGREE],
        zerocopy: bool,
    ) -> Option<Self> {
        let n = b0.len();
        assert_eq!(b1.len(), n, "ft layer: operand length mismatch");
        if !ones {
            assert_eq!(c0.len(), n, "ft layer: operand length mismatch");
            assert_eq!(a1.len(), n, "ft layer: operand length mismatch");
        }
        let flat = |v: &[[u64; EXT_DEGREE]]| -> Vec<u64> { v.iter().flatten().copied().collect() };
        let (fb0, fb1) = if zerocopy { (Vec::new(), Vec::new()) } else { (flat(b0), flat(b1)) };
        let (fc0, fa1) =
            if ones || zerocopy { (Vec::new(), Vec::new()) } else { (flat(c0), flat(a1)) };
        let p = |v: &Vec<u64>| if v.is_empty() { core::ptr::null() } else { v.as_ptr() };
        // A [u64; EXT_DEGREE] slice is already the interleaved layout.
        let z = |v: &[[u64; EXT_DEGREE]]| v.as_ptr() as *const u64;
        let (pc0, pb0, pa1, pb1) = if zerocopy {
            let (nc0, na1) = if ones {
                (core::ptr::null(), core::ptr::null())
            } else {
                (z(c0), z(a1))
            };
            (nc0, z(b0), na1, z(b1))
        } else {
            (p(&fc0), fb0.as_ptr(), p(&fa1), fb1.as_ptr())
        };
        let init = if xfer_pinned() { zkml_gl2_ft_init_pinned } else { zkml_gl2_ft_init };
        let ctx = unsafe {
            init(
                pc0,
                pb0,
                pa1,
                pb1,
                n,
                i32::from(ones),
                lam.as_ptr(),
            )
        };
        if ctx.is_null() {
            return None;
        }
        Some(FtLayerDev { ctx, ones, zerocopy })
    }

    /// `H` at X = 0,1,2 against the weight vector `t` (length `half`).
    ///
    /// A CUDA error here PANICS rather than returning `None`: the transcript has
    /// already absorbed this layer's earlier rounds, so a fall-through would
    /// build the rest of the proof on a polluted transcript. Failing to
    /// allocate is recoverable; failing mid-layer is not.
    pub fn round(&self, half: usize, t: &[[u64; EXT_DEGREE]]) -> [[u64; EXT_DEGREE]; 3] {
        assert_eq!(t.len(), half, "ft layer: weight length must be the pair count");
        let ft: Vec<u64>;
        let pt = if self.zerocopy {
            t.as_ptr() as *const u64
        } else {
            ft = t.iter().flatten().copied().collect();
            ft.as_ptr()
        };
        let mut out = [0u64; 3 * EXT_DEGREE];
        let rc = unsafe { zkml_gl2_ft_round(self.ctx, half, pt, out.as_mut_ptr()) };
        assert_eq!(rc, 0, "ftree fused layer round kernel failed (rc={rc})");
        core::array::from_fn(|i| core::array::from_fn(|k| out[EXT_DEGREE * i + k]))
    }

    pub fn fold(&self, half: usize, r: [u64; EXT_DEGREE]) {
        let fold = if self.zerocopy { zkml_gl2_ft_fold_nosync } else { zkml_gl2_ft_fold };
        let rc = unsafe { fold(self.ctx, half, r.as_ptr()) };
        assert_eq!(rc, 0, "ftree fused layer fold kernel failed (rc={rc})");
    }

    /// `(c0(y), b0(y), a1(y), b1(y))`. The `a` slots come back as 1 on the
    /// `ones` path, where the host already knows them.
    pub fn finals(&self) -> ([u64; EXT_DEGREE], [u64; EXT_DEGREE], [u64; EXT_DEGREE], [u64; EXT_DEGREE]) {
        let one: [u64; EXT_DEGREE] = core::array::from_fn(|k| u64::from(k == 0));
        let (mut c0, mut b0, mut a1, mut b1) = (one, [0u64; EXT_DEGREE], one, [0u64; EXT_DEGREE]);
        let rc = unsafe {
            zkml_gl2_ft_final(
                self.ctx,
                c0.as_mut_ptr(),
                b0.as_mut_ptr(),
                a1.as_mut_ptr(),
                b1.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "ftree fused layer final download failed (rc={rc})");
        let _ = self.ones;
        (c0, b0, a1, b1)
    }
}

// Device gates of the pinned copy path: --ignored --test-threads=1.
