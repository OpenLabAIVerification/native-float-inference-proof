//! **R-WRANGE GPU twin (`cuda/reg/wrange.cu`), constant-flow `DEC-62` over Goldilocks `GF(p^3)`.**
//!
//! Independent separate author (`L-093`) matching the `Z3A-2` CPU reference
//! (`zkml-verifier/src/registration_v4/wrange.rs` and `src/registration_prove.rs`)
//! bit-for-bit on `sm_90`.
//!
//! Device-resident secret hygiene: all weight cells, witness columns (`x_r`, `a'`,
//! `mu`, `h`), multiplicity counts, mask coefficients, sum-check block partials,
//! and per-round mask additions live in `Class::Secret` device buffers
//! ([`SecretDevBuf`]), never pooled, zero-scrubbed before free on every exit
//! (normal drop, error return, and panic unwind). In the device-resident prover
//! ([`build_witness_device`], [`build_denom_inv_device`], [`run_sumcheck_device`]),
//! only the refusal words (8 B), `S_H` (24 B), masked round messages (`120 n` B),
//! and the 4 joint wire finals (96 B) cross D2H.
//!
//! **R-STREAM (Z2b).** [`prove_stream_with`] is the chunked streaming engine
//! (`cuda/reg/wrange_stream.cu`): the weights live on device as compact `i32` over
//! the non-Zero chunks only, the early rounds stream chunk by chunk in a fixed
//! order, the folded columns are materialized once at the fold boundary and the
//! tail runs on the dense kernels. No dense column of `2^n` cells exists, and the
//! transcript and `Proof<Gl>::to_bytes()` equal the CPU reference.
//!
//! **Test switches (WR-2, WR-3).** The host-download bridge and every switch that
//! weakens the argument (`drop_mask`, `cheat_skip_range_refusal`, `mask_override`)
//! exist in test builds only (`cfg(any(test, feature = "test-support"))`).
#![allow(unexpected_cfgs)]

use std::ffi::c_void;
use std::ops::{Deref, DerefMut};

use crate::gpu1to1::ak3_mem;
use crate::gpu1to1::core::{DevElem, DevErr};
use crate::gpu1to1::k2::{self, Class, DevBuf, Stream};
use zkml_verifier::registration_v4::v6zk::{Refusal, NAME_WEIGHT_RANGE};
#[allow(unused_imports)]
use zkml_verifier::registration_v4::wrange::{
    eq_table, ref_payload_encode, ref_root, Challenger, Event, Gl, Kind, Layout, Proof, Transcript,
    E3, PCS_C2P_V6, PCS_REF_IDEAL, PCS_TRUSTING_DEV,
};
use zkml_verifier::Root;

const MAX_SC_BLOCKS: usize = 4096;

#[cfg(test)]
pub(crate) mod rg_probe {
    use std::sync::Mutex;

    pub(crate) const KERNEL_NAMES: [&str; 11] = [
        "wrange_rowgen_cf::rg_lift_base_to_e3_k",
        "wrange_rowgen_cf::rg_scale_e3_base_k",
        "wrange_rowgen_cf::rg_gen_a_weights_k",
        "wrange_rowgen_cf::rg_scatter_slice_k",
        "wrange_rowgen_cf::rg_gen_h_chunk_k",
        "wrange_rowgen_cf::rg_fill_const_e3_cols_k",
        "wrange_rowgen_cf::rg_cmp_h_chunk_k",
        "wrange_rowgen_cf::rg_rows8_collapse_k",
        "wrange_rowgen_cf::rg_rows8_rowvals_k",
        "wrange_rowgen_cf::rg_reduce8_final_k",
        "wrange_rowgen_cf::rg_sparse_round_k",
    ];

    struct State {
        on: bool,
        count: usize,
        hash: u64,
        per_kernel: [usize; 11],
        cum_kernel: [usize; 11],
    }

    static S: Mutex<State> = Mutex::new(State {
        on: false,
        count: 0,
        hash: 0,
        per_kernel: [0; 11],
        cum_kernel: [0; 11],
    });

    pub(crate) fn start() {
        let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
        g.on = true;
        g.count = 0;
        g.hash = 0xcbf2_9ce4_8422_2325;
        g.per_kernel = [0; 11];
    }

    pub(crate) fn stop() -> (usize, u64, [usize; 11]) {
        let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
        g.on = false;
        (g.count, g.hash, g.per_kernel)
    }

    pub(crate) fn cumulative_counts() -> [usize; 11] {
        let g = S.lock().unwrap_or_else(|e| e.into_inner());
        g.cum_kernel
    }

    pub(crate) fn note(kid: usize, dims: &[u64]) {
        let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
        if kid < 11 {
            g.cum_kernel[kid] += 1;
        }
        if !g.on {
            return;
        }
        g.count += 1;
        if kid < 11 {
            g.per_kernel[kid] += 1;
        }
        let mut h = g.hash ^ (kid as u64);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for &d in dims {
            h ^= d;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        g.hash = h;
    }
}

#[cfg(not(test))]
mod rg_probe {
    #[inline]
    pub(crate) fn note(_kid: usize, _dims: &[u64]) {}
}

mod rgffi {
    use super::rg_probe;
    use std::ffi::c_void;

    unsafe extern "C" {
        #[link_name = "zkml_reg_rg_lift_base_to_e3"]
        fn raw_lift_base_to_e3(src_u64: *const u64, dst_e3: *mut u64, n_cells: usize, stream: *mut c_void) -> i32;
        #[link_name = "zkml_reg_rg_scale_e3_base"]
        fn raw_scale_e3_base(vec_e3: *mut u64, n_cells: usize, scale_f: u64, stream: *mut c_void) -> i32;
        #[link_name = "zkml_reg_rg_gen_a_weights"]
        fn raw_gen_a_weights(
            w_cells: *const i32,
            rows8: *mut u64,
            row_len: u64,
            log_m: u32,
            grp: u32,
            col0: u64,
            ncols: u64,
            w_off: u64,
            want_abs: u32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "zkml_reg_rg_scatter_slice"]
        fn raw_scatter_slice(
            src_words: *const u64,
            rows8: *mut u64,
            row_len: u64,
            log_m: u32,
            grp: u32,
            dst_cell0: u64,
            n_cells: u64,
            stride_words: u32,
            word_off: u32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "zkml_reg_rg_gen_h_chunk"]
        fn raw_gen_h_chunk(
            w_cells: *const i32,
            rows8: *mut u64,
            err_flag: *mut u32,
            row_len: u64,
            cube_cols: u64,
            log_m: u32,
            grp: u32,
            col0: u64,
            ncols: u64,
            w_off: u64,
            want_abs: u32,
            akc3: *const u64,
            beta_c3: *const u64,
            beta23: *const u64,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "zkml_reg_rg_fill_const_e3_cols"]
        fn raw_fill_const_e3_cols(
            rows8: *mut u64,
            row_len: u64,
            cube_cols: u64,
            col0: u64,
            ncols: u64,
            val3: *const u64,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "zkml_reg_rg_cmp_h_chunk"]
        fn raw_cmp_h_chunk(
            h_ref_e3: *const u64,
            rows8: *const u64,
            mismatch_cnt: *mut u32,
            row_len: u64,
            cube_cols: u64,
            log_m: u32,
            grp: u32,
            col0: u64,
            ncols: u64,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "zkml_reg_rg_rows8_collapse"]
        fn raw_rows8_collapse(
            rows8: *const u64,
            dst_e3: *mut u64,
            row_len: u64,
            col0: u64,
            ncols: u64,
            stretch: u32,
            coef8_u64: *const u64,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "zkml_reg_rg_rows8_rowvals"]
        fn raw_rows8_rowvals(
            rows8: *const u64,
            eq_r_e3: *const u64,
            partials_e3: *mut u64,
            out8_e3: *mut u64,
            row_len: u64,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "zkml_reg_rg_sparse_round"]
        fn raw_sparse_round(
            f_e3: *const u64,
            out3_e3: *mut u64,
            half: u64,
            pairs: *const u64,
            w0_u64: *const u64,
            w1_u64: *const u64,
            count: u32,
            stream: *mut c_void,
        ) -> i32;
    }

    pub(crate) unsafe fn zkml_reg_rg_lift_base_to_e3(
        src_u64: *const u64,
        dst_e3: *mut u64,
        n_cells: usize,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(0, &[n_cells as u64]);
        unsafe { raw_lift_base_to_e3(src_u64, dst_e3, n_cells, stream) }
    }

    pub(crate) unsafe fn zkml_reg_rg_scale_e3_base(
        vec_e3: *mut u64,
        n_cells: usize,
        scale_f: u64,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(1, &[n_cells as u64, scale_f]);
        unsafe { raw_scale_e3_base(vec_e3, n_cells, scale_f, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn zkml_reg_rg_gen_a_weights(
        w_cells: *const i32,
        rows8: *mut u64,
        row_len: u64,
        log_m: u32,
        grp: u32,
        col0: u64,
        ncols: u64,
        w_off: u64,
        want_abs: u32,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(2, &[row_len, log_m as u64, grp as u64, col0, ncols, w_off, want_abs as u64]);
        unsafe { raw_gen_a_weights(w_cells, rows8, row_len, log_m, grp, col0, ncols, w_off, want_abs, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn zkml_reg_rg_scatter_slice(
        src_words: *const u64,
        rows8: *mut u64,
        row_len: u64,
        log_m: u32,
        grp: u32,
        dst_cell0: u64,
        n_cells: u64,
        stride_words: u32,
        word_off: u32,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(3, &[row_len, log_m as u64, grp as u64, dst_cell0, n_cells, stride_words as u64, word_off as u64]);
        unsafe { raw_scatter_slice(src_words, rows8, row_len, log_m, grp, dst_cell0, n_cells, stride_words, word_off, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn zkml_reg_rg_gen_h_chunk(
        w_cells: *const i32,
        rows8: *mut u64,
        err_flag: *mut u32,
        row_len: u64,
        cube_cols: u64,
        log_m: u32,
        grp: u32,
        col0: u64,
        ncols: u64,
        w_off: u64,
        want_abs: u32,
        akc3: *const u64,
        beta_c3: *const u64,
        beta23: *const u64,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(4, &[row_len, cube_cols, log_m as u64, grp as u64, col0, ncols, w_off, want_abs as u64]);
        unsafe { raw_gen_h_chunk(w_cells, rows8, err_flag, row_len, cube_cols, log_m, grp, col0, ncols, w_off, want_abs, akc3, beta_c3, beta23, stream) }
    }

    pub(crate) unsafe fn zkml_reg_rg_fill_const_e3_cols(
        rows8: *mut u64,
        row_len: u64,
        cube_cols: u64,
        col0: u64,
        ncols: u64,
        val3: *const u64,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(5, &[row_len, cube_cols, col0, ncols]);
        unsafe { raw_fill_const_e3_cols(rows8, row_len, cube_cols, col0, ncols, val3, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn zkml_reg_rg_cmp_h_chunk(
        h_ref_e3: *const u64,
        rows8: *const u64,
        mismatch_cnt: *mut u32,
        row_len: u64,
        cube_cols: u64,
        log_m: u32,
        grp: u32,
        col0: u64,
        ncols: u64,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(6, &[row_len, cube_cols, log_m as u64, grp as u64, col0, ncols]);
        unsafe { raw_cmp_h_chunk(h_ref_e3, rows8, mismatch_cnt, row_len, cube_cols, log_m, grp, col0, ncols, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn zkml_reg_rg_rows8_collapse(
        rows8: *const u64,
        dst_e3: *mut u64,
        row_len: u64,
        col0: u64,
        ncols: u64,
        stretch: u32,
        coef8_u64: *const u64,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(7, &[row_len, col0, ncols, stretch as u64]);
        unsafe { raw_rows8_collapse(rows8, dst_e3, row_len, col0, ncols, stretch, coef8_u64, stream) }
    }

    pub(crate) unsafe fn zkml_reg_rg_rows8_rowvals(
        rows8: *const u64,
        eq_r_e3: *const u64,
        partials_e3: *mut u64,
        out8_e3: *mut u64,
        row_len: u64,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(8, &[row_len]);
        rg_probe::note(9, &[row_len]);
        unsafe { raw_rows8_rowvals(rows8, eq_r_e3, partials_e3, out8_e3, row_len, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn zkml_reg_rg_sparse_round(
        f_e3: *const u64,
        out3_e3: *mut u64,
        half: u64,
        pairs: *const u64,
        w0_u64: *const u64,
        w1_u64: *const u64,
        count: u32,
        stream: *mut c_void,
    ) -> i32 {
        rg_probe::note(10, &[half, count as u64]);
        unsafe { raw_sparse_round(f_e3, out3_e3, half, pairs, w0_u64, w1_u64, count, stream) }
    }
}

mod ffi {
    use std::ffi::c_void;

    unsafe extern "C" {
        pub(super) fn zkml_reg_wrange_hist_chunk(
            cells: *const i64,
            grid_vals: *const i64,
            x_r_e3: *mut u64,
            a_e3: *mut u64,
            mu_out: *mut u64,
            err_flag: *mut u32,
            n_cells_run: usize,
            grid_len: u32,
            want_abs: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_scatter_mu_e3(
            mu_cnt: *const u64,
            mu_e3: *mut u64,
            table_start: usize,
            table_len: usize,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_denom_inv(
            x_r_e3: *const u64,
            a_e3: *const u64,
            h_e3: *mut u64,
            err_flag: *mut u32,
            n_cells_run: usize,
            alpha_minus_kc3: *const u64,
            beta3: *const u64,
            beta2_3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_eq_table(
            tau: *const u64,
            out: *mut u64,
            n_vars: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_sc_round(
            mm: *const u64,
            aa: *const u64,
            hh: *const u64,
            mu: *const u64,
            l_t: *const u64,
            k_t: *const u64,
            p_t: *const u64,
            eq_t: *const u64,
            partials: *mut u64,
            mask_add: *const u64,
            out_msg: *mut u64,
            half: usize,
            max_blocks: u32,
            alpha3: *const u64,
            beta3: *const u64,
            beta2_3: *const u64,
            lambda3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_sc_fold(
            src: *const u64,
            dst: *mut u64,
            half: usize,
            r3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_mask_sh(
            coeffs: *const u64,
            out_sh: *mut u64,
            n_vars: u32,
            drop_mask: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_mask_round(
            coeffs: *const u64,
            r_chals: *const u64,
            mask_add: *mut u64,
            eps3: *const u64,
            n_vars: u32,
            round_idx: u32,
            drop_mask: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_finals(
            mm0: *const u64,
            aa0: *const u64,
            hh0: *const u64,
            mu0: *const u64,
            coeffs: *const u64,
            r_chals: *const u64,
            out_finals: *mut u64,
            beta3: *const u64,
            beta2_3: *const u64,
            n_vars: u32,
            drop_mask: u32,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn refuse(name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site: "R-WRANGE gpu", detail: detail.into() }
}

fn dev_err(at: &'static str, e: DevErr) -> Refusal {
    refuse(NAME_WEIGHT_RANGE, format!("{at}: {e:?}"))
}

fn cuda_check(at: &'static str, rc: i32) -> Result<(), Refusal> {
    if rc == 0 {
        Ok(())
    } else {
        Err(refuse(NAME_WEIGHT_RANGE, format!("{at}: cuda rc={rc}")))
    }
}

/// WR-4: a `Class::Secret` buffer drops with a memset on stream 0, so every
/// Secret buffer and every entry point refuses any other stream by name.
fn require_main(s: Stream, at: &'static str) -> Result<(), Refusal> {
    if s.is_main() {
        Ok(())
    } else {
        Err(refuse(
            NAME_WEIGHT_RANGE,
            format!("{at}: Secret device buffers live on stream 0 only (non-main stream refused)"),
        ))
    }
}

/// WR-3: switches that weaken the argument. The fields are private and only
/// test builds can set them, so a production build holds only the all-off
/// value.
#[derive(Clone, Debug, Default)]
pub struct TestSwitches {
    drop_mask: bool,
    cheat_skip_range_refusal: bool,
    mask_override: Option<Vec<E3<Gl>>>,
}

impl TestSwitches {
    pub(crate) fn drop_mask(&self) -> bool {
        self.drop_mask
    }
    pub(crate) fn cheat(&self) -> bool {
        self.cheat_skip_range_refusal
    }
    pub(crate) fn mask_override(&self) -> Option<&[E3<Gl>]> {
        self.mask_override.as_deref()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl TestSwitches {
    /// TEST ONLY: leave the mask out (the rank-test control; not a sound
    /// proof).
    pub fn with_drop_mask(mut self) -> Self {
        self.drop_mask = true;
        self
    }
    /// TEST ONLY: do not refuse an out-of-grid weight.
    pub fn with_cheat(mut self) -> Self {
        self.cheat_skip_range_refusal = true;
        self
    }
    /// TEST ONLY: the `5 n` mask coefficients instead of fresh ones.
    pub fn with_mask_override(mut self, m: Vec<E3<Gl>>) -> Self {
        self.mask_override = Some(m);
        self
    }
}

fn scrub_slice_volatile<T>(s: &mut [T]) {
    let byte_len = s.len().saturating_mul(std::mem::size_of::<T>());
    if byte_len > 0 {
        // SAFETY: `s` is a valid exclusive slice of `byte_len` contiguous writable bytes.
        unsafe {
            let p = s.as_mut_ptr() as *mut u8;
            for i in 0..byte_len {
                std::ptr::write_volatile(p.add(i), 0u8);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Host staging buffer scrubbed on every drop (normal exit, error, and unwind).
pub struct ScrubHostVec<T>(Vec<T>);

impl<T> ScrubHostVec<T> {
    pub fn new(v: Vec<T>) -> Self {
        Self(v)
    }
}

impl<T> Deref for ScrubHostVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> DerefMut for ScrubHostVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T> Drop for ScrubHostVec<T> {
    fn drop(&mut self) {
        scrub_slice_volatile(&mut self.0);
    }
}

/// Drop guard scrubbing a borrowed host staging slice on normal exit or unwind.
#[allow(dead_code)]
pub struct ScrubSliceGuard<'a, T>(&'a mut [T]);

#[allow(dead_code)]
impl<'a, T> ScrubSliceGuard<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Self {
        Self(slice)
    }
}

impl<T> Drop for ScrubSliceGuard<'_, T> {
    fn drop(&mut self) {
        scrub_slice_volatile(self.0);
    }
}

/// Device `want_abs` mode of a kind: `0` zero, `1` `|m|` (`down`, `o`), `2` `m^2`
/// (`gate`, `up`, OI-22). The mode is PUBLIC; the kernels select on it with masks.
pub(crate) fn a_prime_mode(kind: Kind) -> u32 {
    if kind.a_prime_is_abs() {
        1
    } else if kind.a_prime_is_square() {
        2
    } else {
        0
    }
}

/// Fiat-Shamir domain matching `registration_prove::FS_DOMAIN`.
pub const FS_DOMAIN: &[u8] = b"FASR-RWRANGE-v6zk-1";

/// Device buffer pinned to `Class::Secret`: never pooled, always zero-scrubbed
/// on drop before `cudaFree`. No public D2H download method exists on this type.
pub struct SecretDevBuf<T: DevElem> {
    buf: DevBuf<T>,
}

impl<T: DevElem> SecretDevBuf<T> {
    pub fn zeroed_on(len: usize, s: Stream) -> Result<Self, Refusal> {
        require_main(s, "SecretDevBuf::zeroed_on")?;
        let buf = DevBuf::<T>::zeroed_on(len, Class::Secret, s)
            .map_err(|e| dev_err("SecretDevBuf::zeroed_on", e))?;
        Ok(Self { buf })
    }

    pub fn upload_on(host: &[T], s: Stream) -> Result<Self, Refusal> {
        require_main(s, "SecretDevBuf::upload_on")?;
        let buf = DevBuf::<T>::upload_on(host, Class::Secret, s)
            .map_err(|e| dev_err("SecretDevBuf::upload_on", e))?;
        Ok(Self { buf })
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.buf.len().saturating_mul(T::BYTES)
    }

    pub fn ptr(&self) -> *const T {
        self.buf.ptr() as *const T
    }

    pub fn mut_ptr(&mut self) -> *mut T {
        self.buf.ptr_mut() as *mut T
    }

    /// Write a slice at element offset `off` (used for pad tail fill on device).
    pub fn upload_slice_at(&mut self, off: usize, src: &[T], s: Stream) -> Result<(), Refusal> {
        require_main(s, "SecretDevBuf::upload_slice_at")?;
        if src.is_empty() {
            return Ok(());
        }
        let end = off.checked_add(src.len()).ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "offset overflow"))?;
        if end > self.buf.len() {
            return Err(refuse(NAME_WEIGHT_RANGE, "slice exceeds device buffer length"));
        }
        let byte_len = src
            .len()
            .checked_mul(T::BYTES)
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "byte length overflow"))?;
        let mut packed = ScrubHostVec::new(vec![0u8; byte_len]);
        T::pack(src, &mut packed);
        // SAFETY: `off + src.len() <= self.buf.len()`; target device range is live.
        let dst = unsafe { (self.buf.ptr_mut() as *mut T).add(off) as *mut c_void };
        k2::h2d_bytes_on(dst, &packed, s).map_err(|e| dev_err("SecretDevBuf::upload_slice_at", e))
    }

    /// Phase-1 `ref_root` compatibility download: loudly accounted as Secret D2H
    /// and returned in a `ScrubHostVec` zeroed on every exit. Test builds only (WR-2).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn download_secret_for_ref_root(&self, s: Stream) -> Result<ScrubHostVec<T>, Refusal> {
        s.sync().map_err(|e| dev_err("SecretDevBuf::sync", e))?;
        ak3_mem::note_secret_d2h();
        let v = self.buf.download_on(s).map_err(|e| dev_err("SecretDevBuf::download", e))?;
        ak3_mem::note_d2h(v.len() * T::BYTES);
        Ok(ScrubHostVec::new(v))
    }
}

/// Zero-copy `ref_root` over `ScrubHostVec<E3<Gl>>` buffers: moves each vector in
/// to hash and moves it back so drop scrubbing runs with no leaked host clone.
#[cfg(any(test, feature = "test-support"))]
fn root_of_scrub(parts: &mut [&mut ScrubHostVec<E3<Gl>>]) -> Root {
    let vs: Vec<Vec<E3<Gl>>> = parts.iter_mut().map(|p| std::mem::take(&mut p.0)).collect();
    let r = ref_root(&vs);
    for (p, v) in parts.iter_mut().zip(vs) {
        p.0 = v;
    }
    r
}

/// Named refusal when a `GpuPadSource` supplies 128-bit-truncated words (`[16..32] == 0` across >= 8 consecutive limbs).
pub const NAME_PAD_128BIT_TRUNCATED: &str = "NAME_PAD_128BIT_TRUNCATED";
/// Streak threshold of consecutive `[16..32] == 0` limbs (false positive `<= 2^-1024` on a real 256-bit source).
pub const PAD_128BIT_GUARD_STREAK: usize = 8;

/// Refuse by [`NAME_PAD_128BIT_TRUNCATED`] if `words` exhibits `>= 8` consecutive limbs whose upper
/// 128 bits `[16..32]` are identically zero while at least one lower 128-bit half `[..16]` is nonzero.
pub fn validate_pad_words_256bit(words: &[[u8; 32]]) -> Result<(), String> {
    let mut streak = 0usize;
    let mut any_lo_nz = false;
    for w in words {
        let mut lo_acc = 0u8;
        let mut hi_acc = 0u8;
        for i in 0..16 {
            lo_acc |= w[i];
            hi_acc |= w[16 + i];
        }
        if hi_acc == 0 {
            streak += 1;
            any_lo_nz |= lo_acc != 0;
            if streak >= PAD_128BIT_GUARD_STREAK && any_lo_nz {
                return Err(format!(
                    "{NAME_PAD_128BIT_TRUNCATED}: upper 128 bits [16..32] identically zero across {PAD_128BIT_GUARD_STREAK} consecutive limbs"
                ));
            }
        } else {
            streak = 0;
            any_lo_nz = false;
        }
    }
    Ok(())
}

/// Public 256-bit pad-source trait matching `registration_prove::PadSource` (`[u8; 32]` per `F_p` limb).
pub trait GpuPadSource {
    fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String>;
}

#[inline]
fn le256_mod_gl(d: &[u8; 32]) -> u64 {
    zkml_reduction::fasr_next::field::canon(zkml_reduction::fasr_next::fs::b_from_digest(d))
}

fn pad_refuse(detail: String) -> Refusal {
    let name = if detail.starts_with(NAME_PAD_128BIT_TRUNCATED) {
        NAME_PAD_128BIT_TRUNCATED
    } else {
        "no OS entropy"
    };
    refuse(name, detail)
}

fn draw_random_e3(src: &mut dyn GpuPadSource, count: usize) -> Result<ScrubHostVec<E3<Gl>>, Refusal> {
    let need = 3 * count;
    let mut words = ScrubHostVec::new(
        src.words(need).map_err(pad_refuse)?,
    );
    if words.len() != need {
        return Err(refuse("no OS entropy", "pad source returned wrong word count"));
    }
    validate_pad_words_256bit(&words).map_err(pad_refuse)?;
    let mut out = Vec::with_capacity(count);
    for chunk in words.chunks_exact(3) {
        let e = E3::<Gl>::from_limbs([
            le256_mod_gl(&chunk[0]),
            le256_mod_gl(&chunk[1]),
            le256_mod_gl(&chunk[2]),
        ])
        .expect("LE256 mod p is canonical");
        out.push(e);
    }
    let _ = &mut words;
    Ok(ScrubHostVec::new(out))
}

fn draw_random_base_e3(src: &mut dyn GpuPadSource, count: usize) -> Result<ScrubHostVec<E3<Gl>>, Refusal> {
    let mut words = ScrubHostVec::new(
        src.words(count).map_err(pad_refuse)?,
    );
    if words.len() != count {
        return Err(refuse("no OS entropy", "pad source returned wrong word count"));
    }
    validate_pad_words_256bit(&words).map_err(pad_refuse)?;
    let mut out = Vec::with_capacity(count);
    for w in words.iter() {
        let e = E3::<Gl>::from_limbs([le256_mod_gl(w), 0, 0]).expect("LE256 mod p is canonical");
        out.push(e);
    }
    let _ = &mut words;
    Ok(ScrubHostVec::new(out))
}

fn fill_dev_pad_staged(
    dst: &mut SecretDevBuf<u64>,
    pad_len: usize,
    base_only: bool,
    src: &mut dyn GpuPadSource,
    s: Stream,
) -> Result<(), Refusal> {
    let mut off = 0usize;
    while off < pad_len {
        let take = (pad_len - off).min(PAD_STAGE);
        let blk = if base_only {
            draw_random_base_e3(src, take)?
        } else {
            draw_random_e3(src, take)?
        };
        let w = e3_slice_to_words(&blk);
        dst.upload_slice_at(off * 3, &w, s)?;
        off += take;
    }
    Ok(())
}

fn e3_slice_to_words(xs: &[E3<Gl>]) -> ScrubHostVec<u64> {
    let mut w = Vec::with_capacity(xs.len() * 3);
    for e in xs {
        w.extend_from_slice(&e.0);
    }
    ScrubHostVec::new(w)
}

#[cfg(any(test, feature = "test-support"))]
fn words_to_e3_scrub(words: &[u64]) -> Result<ScrubHostVec<E3<Gl>>, Refusal> {
    let mut out = Vec::with_capacity(words.len() / 3);
    for c in words.chunks_exact(3) {
        let e = E3::<Gl>::from_limbs([c[0], c[1], c[2]])
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "non-canonical Goldilocks limb from device"))?;
        out.push(e);
    }
    Ok(ScrubHostVec::new(out))
}

fn download_work_u32(buf: &DevBuf<u32>, s: Stream) -> Result<u32, Refusal> {
    s.sync().map_err(|e| dev_err("download_work_u32::sync", e))?;
    let v = buf.download_on(s).map_err(|e| dev_err("download_work_u32", e))?;
    ak3_mem::note_d2h(v.len() * 4);
    Ok(v[0])
}

fn download_work_e3(buf: &DevBuf<u64>, s: Stream) -> Result<Vec<E3<Gl>>, Refusal> {
    s.sync().map_err(|e| dev_err("download_work_e3::sync", e))?;
    let words = buf.download_on(s).map_err(|e| dev_err("download_work_e3", e))?;
    ak3_mem::note_d2h(words.len() * 8);
    let mut out = Vec::with_capacity(words.len() / 3);
    for c in words.chunks_exact(3) {
        let e = E3::<Gl>::from_limbs([c[0], c[1], c[2]])
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "non-canonical Goldilocks wire limb from device"))?;
        out.push(e);
    }
    Ok(out)
}

/// Coalesce contiguous chunks of the same `Kind` into `(start_chunk, n_chunks, kind)`.
fn kind_runs(kinds: &[Kind]) -> Vec<(usize, usize, Kind)> {
    let mut runs: Vec<(usize, usize, Kind)> = Vec::new();
    for (i, &k) in kinds.iter().enumerate() {
        match runs.last_mut() {
            Some((_, cnt, lk)) if *lk == k => *cnt += 1,
            _ => runs.push((i, 1, k)),
        }
    }
    runs
}

/// Device-resident witness columns built by [`build_witness_device`].
/// Every field is `Class::Secret` and zero-scrubbed on drop.
pub struct DeviceWitness {
    pub x_r: SecretDevBuf<u64>,
    pub a_vec: SecretDevBuf<u64>,
    pub mu_cnt: SecretDevBuf<u64>,
    pub mu_vec: SecretDevBuf<u64>,
}

/// Stage 1 on device: constant-flow predicated-compare histogram + `X_R` / `a'`
/// column lift + `mu` scatter.
///
/// Only the 4-byte `err_flag` crosses D2H (0 Secret D2H).
pub fn build_witness_device(
    layout: &Layout,
    d_cells: &SecretDevBuf<i64>,
    sw: &TestSwitches,
    s: Stream,
) -> Result<(DeviceWitness, bool), Refusal> {
    require_main(s, "build_witness_device")?;
    let data = layout.data_cells();
    if d_cells.len() != data {
        return Err(refuse(NAME_WEIGHT_RANGE, "device cells length differs from layout.data_cells()"));
    }
    let size = layout.n_cells();
    let table_len = layout.table.len();
    let cc = layout.chunk_cells();

    let table_vals: Vec<i64> = layout.table.iter().map(|(_, v, _)| *v).collect();
    let d_grid = DevBuf::<i64>::upload_on(&table_vals, Class::Work, s)
        .map_err(|e| dev_err("upload grid", e))?;

    let mut d_x_r = SecretDevBuf::<u64>::zeroed_on(size * 3, s)?;
    let mut d_a = SecretDevBuf::<u64>::zeroed_on(size * 3, s)?;
    let mut d_mu_cnt = SecretDevBuf::<u64>::zeroed_on(table_len, s)?;
    let mut d_mu = SecretDevBuf::<u64>::zeroed_on(size * 3, s)?;
    let mut d_err = DevBuf::<u32>::zeroed_on(1, Class::Work, s)
        .map_err(|e| dev_err("alloc err_flag", e))?;

    for (start_c, n_c, kind) in kind_runs(&layout.kinds) {
        let (grid_off, grid) = layout
            .kind_grid(kind)
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "chunk kind missing from layout table"))?;
        let cell_off = start_c * cc;
        let run_cells = n_c * cc;
        let want_abs = a_prime_mode(kind);
        // SAFETY: offsets are bounded by `data_cells`, `size`, and `table_len`.
        let rc = unsafe {
            ffi::zkml_reg_wrange_hist_chunk(
                d_cells.ptr().add(cell_off),
                (d_grid.ptr() as *const i64).add(grid_off),
                d_x_r.mut_ptr().add(cell_off * 3),
                d_a.mut_ptr().add(cell_off * 3),
                d_mu_cnt.mut_ptr().add(grid_off),
                d_err.ptr_mut() as *mut u32,
                run_cells,
                grid.len() as u32,
                want_abs,
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_hist_chunk", rc)?;
    }

    // SAFETY: `d_mu_cnt` has `table_len` elements; `table_start + table_len <= size`.
    let rc = unsafe {
        ffi::zkml_reg_wrange_scatter_mu_e3(
            d_mu_cnt.ptr(),
            d_mu.mut_ptr(),
            layout.table_start(),
            table_len,
            s.raw(),
        )
    };
    cuda_check("zkml_reg_wrange_scatter_mu_e3", rc)?;

    let err_word = download_work_u32(&d_err, s)?;
    let bad = (err_word & 1u32) != 0;
    if bad && !sw.cheat() {
        return Err(refuse(
            NAME_WEIGHT_RANGE,
            "a registered weight is outside the grid of its kind (|m| > M_k or off grid)",
        ));
    }

    Ok((DeviceWitness { x_r: d_x_r, a_vec: d_a, mu_cnt: d_mu_cnt, mu_vec: d_mu }, bad))
}

/// Stage 2 on device: constant-flow denominator `d_i = alpha - kappa_c - beta*m_i - beta^2*a'_i`
/// and warp-batched Montgomery inverse `h_i = 1 / d_i` in `GF(p^3)`.
///
/// Only the 4-byte `err_flag` crosses D2H (0 Secret D2H).
pub fn build_denom_inv_device(
    layout: &Layout,
    d_x_r: &SecretDevBuf<u64>,
    d_a: &SecretDevBuf<u64>,
    alpha: E3<Gl>,
    beta: E3<Gl>,
    s: Stream,
) -> Result<SecretDevBuf<u64>, Refusal> {
    require_main(s, "build_denom_inv_device")?;
    let size = layout.n_cells();
    if d_x_r.len() != size * 3 || d_a.len() != size * 3 {
        return Err(refuse(NAME_WEIGHT_RANGE, "device oracle length differs from layout"));
    }
    let cc = layout.chunk_cells();
    let beta2 = beta * beta;

    let mut d_h = SecretDevBuf::<u64>::zeroed_on(size * 3, s)?;
    let mut d_err = DevBuf::<u32>::zeroed_on(1, Class::Work, s)
        .map_err(|e| dev_err("alloc denom err_flag", e))?;

    for (start_c, n_c, kind) in kind_runs(&layout.kinds) {
        let cell_off = start_c * cc;
        let run_cells = n_c * cc;
        let alpha_kc = alpha - E3::<Gl>::from_u64(kind.code());
        // SAFETY: offsets are bounded by `data_cells <= size`.
        let rc = unsafe {
            ffi::zkml_reg_wrange_denom_inv(
                d_x_r.ptr().add(cell_off * 3),
                d_a.ptr().add(cell_off * 3),
                d_h.mut_ptr().add(cell_off * 3),
                d_err.ptr_mut() as *mut u32,
                run_cells,
                alpha_kc.0.as_ptr(),
                beta.0.as_ptr(),
                beta2.0.as_ptr(),
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_denom_inv", rc)?;
    }

    let err_word = download_work_u32(&d_err, s)?;
    if (err_word & 2u32) != 0 {
        return Err(refuse(NAME_WEIGHT_RANGE, "d = 0 at a cell (probability 2^-190: draw again)"));
    }
    Ok(d_h)
}

/// Output of the device-resident sum-check ([`run_sumcheck_device`]).
pub struct SumcheckWireOut {
    pub s_h: E3<Gl>,
    pub msgs: Vec<[E3<Gl>; 5]>,
    pub h_r: E3<Gl>,
    pub d_r: E3<Gl>,
    pub mu_r: E3<Gl>,
    pub hm_r: E3<Gl>,
}

/// Stage 3 on device: masked degree-4 sum-check + table folding + joint finals.
///
/// Consumes device-resident secret buffers `(d_x_r, d_a, d_h, d_mu, d_coeffs)`
/// and public challenges `(alpha, beta, tau, lambda)` already drawn after
/// absorbing `(R_R, R_A, R_H)`.
///
/// Exact D2H byte count: `24 + 120 * n + 96 = 120 * (n + 1)` bytes (0 Secret D2H).
#[allow(clippy::too_many_arguments)]
pub fn run_sumcheck_device<T: Challenger<Gl>>(
    layout: &Layout,
    d_x_r: SecretDevBuf<u64>,
    d_a: SecretDevBuf<u64>,
    d_h: SecretDevBuf<u64>,
    d_mu: SecretDevBuf<u64>,
    d_coeffs: &SecretDevBuf<u64>,
    alpha: E3<Gl>,
    beta: E3<Gl>,
    tau: &[E3<Gl>],
    lambda: E3<Gl>,
    sw: &TestSwitches,
    ts: &mut T,
    s: Stream,
) -> Result<SumcheckWireOut, Refusal> {
    require_main(s, "run_sumcheck_device")?;
    let drop_mask = sw.drop_mask();
    let cheat_skip_range_refusal = sw.cheat();
    let n = layout.n_vars as usize;
    let size = layout.n_cells();
    let cc = layout.chunk_cells();
    let t0 = layout.table_start();
    if d_x_r.len() != size * 3
        || d_a.len() != size * 3
        || d_h.len() != size * 3
        || d_mu.len() != size * 3
        || d_coeffs.len() != 5 * n * 3
        || tau.len() != n
    {
        return Err(refuse(NAME_WEIGHT_RANGE, "sumcheck device input shape mismatch"));
    }

    let drop_flag = u32::from(drop_mask);
    let beta2 = beta * beta;

    // 1. S_H on device (24 B public D2H).
    let mut d_sh = DevBuf::<u64>::zeroed_on(3, Class::Work, s)
        .map_err(|e| dev_err("alloc d_sh", e))?;
    // SAFETY: `d_coeffs` holds `5 * n` ext3; `d_sh` holds 1 ext3.
    let rc = unsafe { ffi::zkml_reg_wrange_mask_sh(d_coeffs.ptr(), d_sh.ptr_mut(), n as u32, drop_flag, s.raw()) };
    cuda_check("zkml_reg_wrange_mask_sh", rc)?;
    let s_h = download_work_e3(&d_sh, s)?[0];

    ts.absorb("S_H", &s_h.to_bytes());
    let eps: E3<Gl> = ts.challenge("eps");

    // 2. Public tables on device (`Class::Work`): l_t, k_t, p_t, eq_t.
    let g = layout
        .table_g(alpha, beta)
        .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "a table tuple folds to alpha (draw again)"))?;
    let mut l_words = vec![0u64; size * 3];
    let mut k_words = vec![0u64; size * 3];
    for (c, kind) in layout.kinds.iter().enumerate() {
        let kc = kind.code();
        for i in c * cc..(c + 1) * cc {
            l_words[i * 3] = 1;
            k_words[i * 3] = kc;
        }
    }
    let mut p_words = vec![0u64; size * 3];
    for (t, gt) in g.iter().enumerate() {
        p_words[(t0 + t) * 3..(t0 + t) * 3 + 3].copy_from_slice(&gt.0);
    }
    let mut d_l = DevBuf::<u64>::upload_on(&l_words, Class::Work, s).map_err(|e| dev_err("upload l_t", e))?;
    let mut d_k = DevBuf::<u64>::upload_on(&k_words, Class::Work, s).map_err(|e| dev_err("upload k_t", e))?;
    let mut d_p = DevBuf::<u64>::upload_on(&p_words, Class::Work, s).map_err(|e| dev_err("upload p_t", e))?;

    let tau_words: Vec<u64> = tau.iter().flat_map(|e| e.0).collect();
    let d_tau = DevBuf::<u64>::upload_on(&tau_words, Class::Work, s).map_err(|e| dev_err("upload tau", e))?;
    let mut d_eq = DevBuf::<u64>::zeroed_on(size * 3, Class::Work, s).map_err(|e| dev_err("alloc eq_t", e))?;
    // SAFETY: `d_tau` has `n` ext3, `d_eq` has `1 << n` ext3.
    let rc = unsafe { ffi::zkml_reg_wrange_eq_table(d_tau.ptr(), d_eq.ptr_mut(), n as u32, s.raw()) };
    cuda_check("zkml_reg_wrange_eq_table", rc)?;

    // 3. Round scratch: secret partials & secret mask_add; public round msg & r_chals.
    let max_half = size / 2;
    let max_nb = ((max_half + 255) / 256).clamp(1, MAX_SC_BLOCKS);
    let mut d_partials = SecretDevBuf::<u64>::zeroed_on(max_nb * 5 * 3, s)?;
    let mut d_mask_add = SecretDevBuf::<u64>::zeroed_on(5 * 3, s)?;
    let mut d_msg = DevBuf::<u64>::zeroed_on(5 * 3, Class::Work, s).map_err(|e| dev_err("alloc d_msg", e))?;
    let mut d_r_chals = DevBuf::<u64>::zeroed_on(n * 3, Class::Work, s).map_err(|e| dev_err("alloc r_chals", e))?;

    let (mut mm, mut aa, mut hh, mut mu) = (d_x_r, d_a, d_h, d_mu);
    let mut msgs: Vec<[E3<Gl>; 5]> = Vec::with_capacity(n);
    let mut r_words = vec![0u64; n * 3];

    for i in 0..n {
        let half = (size >> i) / 2;
        if i > 0 {
            // Upload public Fiat-Shamir challenges r[0..i] into d_r_chals.
            let prev_off = (i - 1) * 3;
            let bytes: [u8; 24] = {
                let mut b = [0u8; 24];
                b[0..8].copy_from_slice(&r_words[prev_off].to_le_bytes());
                b[8..16].copy_from_slice(&r_words[prev_off + 1].to_le_bytes());
                b[16..24].copy_from_slice(&r_words[prev_off + 2].to_le_bytes());
                b
            };
            // SAFETY: `prev_off + 3 <= n * 3`.
            let dst = unsafe { d_r_chals.ptr_mut().add(prev_off) as *mut c_void };
            k2::h2d_bytes_on(dst, &bytes, s).map_err(|e| dev_err("upload r_i", e))?;
        }

        // Compute eps * hpart(0..4) into secret d_mask_add on device.
        // SAFETY: `d_coeffs`, `d_r_chals`, `d_mask_add` sized for `n` rounds.
        let rc = unsafe {
            ffi::zkml_reg_wrange_mask_round(
                d_coeffs.ptr(),
                d_r_chals.ptr(),
                d_mask_add.mut_ptr(),
                eps.0.as_ptr(),
                n as u32,
                i as u32,
                drop_flag,
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_mask_round", rc)?;

        // Evaluate G0(0..4) + secret mask_add into public d_msg (120 B D2H).
        // SAFETY: all 8 arrays hold `2 * half` ext3; `d_partials` holds `max_nb * 5` ext3.
        let rc = unsafe {
            ffi::zkml_reg_wrange_sc_round(
                mm.ptr(),
                aa.ptr(),
                hh.ptr(),
                mu.ptr(),
                d_l.ptr(),
                d_k.ptr(),
                d_p.ptr(),
                d_eq.ptr(),
                d_partials.mut_ptr(),
                d_mask_add.ptr(),
                d_msg.ptr_mut(),
                half,
                max_nb as u32,
                alpha.0.as_ptr(),
                beta.0.as_ptr(),
                beta2.0.as_ptr(),
                lambda.0.as_ptr(),
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_sc_round", rc)?;

        let msg_v = download_work_e3(&d_msg, s)?;
        let gv: [E3<Gl>; 5] = [msg_v[0], msg_v[1], msg_v[2], msg_v[3], msg_v[4]];
        let mut msg_bytes = Vec::with_capacity(5 * 24);
        for e in &gv {
            msg_bytes.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &msg_bytes);
        let ri: E3<Gl> = ts.challenge("r");
        msgs.push(gv);
        r_words[i * 3..i * 3 + 3].copy_from_slice(&ri.0);

        // Fold all 4 secret arrays (old SecretDevBuf drops and scrubs to 0).
        let fold_secret = |src: &SecretDevBuf<u64>| -> Result<SecretDevBuf<u64>, Refusal> {
            let mut dst = SecretDevBuf::<u64>::zeroed_on(half * 3, s)?;
            // SAFETY: `src` has `2 * half` ext3, `dst` has `half` ext3.
            let rc = unsafe { ffi::zkml_reg_wrange_sc_fold(src.ptr(), dst.mut_ptr(), half, ri.0.as_ptr(), s.raw()) };
            cuda_check("zkml_reg_wrange_sc_fold(secret)", rc)?;
            Ok(dst)
        };
        mm = fold_secret(&mm)?;
        aa = fold_secret(&aa)?;
        hh = fold_secret(&hh)?;
        mu = fold_secret(&mu)?;

        // Fold all 4 public arrays.
        let fold_pub = |src: &DevBuf<u64>| -> Result<DevBuf<u64>, Refusal> {
            let mut dst = DevBuf::<u64>::zeroed_on(half * 3, Class::Work, s)
                .map_err(|e| dev_err("alloc fold pub", e))?;
            // SAFETY: `src` has `2 * half` ext3, `dst` has `half` ext3.
            let rc = unsafe { ffi::zkml_reg_wrange_sc_fold(src.ptr(), dst.ptr_mut(), half, ri.0.as_ptr(), s.raw()) };
            cuda_check("zkml_reg_wrange_sc_fold(pub)", rc)?;
            Ok(dst)
        };
        d_l = fold_pub(&d_l)?;
        d_k = fold_pub(&d_k)?;
        d_p = fold_pub(&d_p)?;
        d_eq = fold_pub(&d_eq)?;
    }

    if !cheat_skip_range_refusal {
        let g0 = msgs[0];
        if g0[0] + g0[1] != eps * s_h {
            return Err(refuse(NAME_WEIGHT_RANGE, "internal: the witness does not satisfy the argument"));
        }
    }

    // Upload the final challenge r[n-1] into d_r_chals.
    {
        let last_off = (n - 1) * 3;
        let mut b = [0u8; 24];
        b[0..8].copy_from_slice(&r_words[last_off].to_le_bytes());
        b[8..16].copy_from_slice(&r_words[last_off + 1].to_le_bytes());
        b[16..24].copy_from_slice(&r_words[last_off + 2].to_le_bytes());
        // SAFETY: `last_off + 3 == n * 3`.
        let dst = unsafe { d_r_chals.ptr_mut().add(last_off) as *mut c_void };
        k2::h2d_bytes_on(dst, &b, s).map_err(|e| dev_err("upload r_last", e))?;
    }

    // 4. Compute [h_r, d_r, mu_r, hm_r] on device (96 B public D2H).
    let mut d_finals = DevBuf::<u64>::zeroed_on(4 * 3, Class::Work, s)
        .map_err(|e| dev_err("alloc d_finals", e))?;
    // SAFETY: `mm, aa, hh, mu` hold 1 ext3 each; `d_coeffs` holds `5 * n`; `d_r_chals` holds `n`.
    let rc = unsafe {
        ffi::zkml_reg_wrange_finals(
            mm.ptr(),
            aa.ptr(),
            hh.ptr(),
            mu.ptr(),
            d_coeffs.ptr(),
            d_r_chals.ptr(),
            d_finals.ptr_mut(),
            beta.0.as_ptr(),
            beta2.0.as_ptr(),
            n as u32,
            drop_flag,
            s.raw(),
        )
    };
    cuda_check("zkml_reg_wrange_finals", rc)?;
    let fin = download_work_e3(&d_finals, s)?;
    let (h_r, d_r, mu_r, hm_r) = (fin[0], fin[1], fin[2], fin[3]);

    let mut fb = Vec::with_capacity(4 * 24);
    for e in [h_r, d_r, mu_r, hm_r] {
        fb.extend_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    ts.mark(Event::JointOpen { roots: 3, claims: 5 });

    Ok(SumcheckWireOut { s_h, msgs, h_r, d_r, mu_r, hm_r })
}

/// Options for the Phase-1 GPU bridge (matches
/// `registration_prove::ProveOpts`). Test builds only (WR-2).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug)]
pub struct GpuProveOpts {
    pub pcs_kind: u8,
    pub sw: TestSwitches,
}

#[cfg(any(test, feature = "test-support"))]
impl Default for GpuProveOpts {
    fn default() -> Self {
        Self { pcs_kind: PCS_TRUSTING_DEV, sw: TestSwitches::default() }
    }
}

/// Phase-1 parity bridge: runs the GPU kernels (`cuda/reg/wrange.cu`) end to end
/// with `ref_root` commitments so the output `Proof<Gl>` is byte-equal to
/// `registration_prove::prove_with::<Gl, _>` and verifies under `wrange::verify_proof`.
/// It downloads Secret columns for the host `ref_root`: test builds only (WR-2).
#[cfg(any(test, feature = "test-support"))]
pub fn prove_gpu_with<T: Challenger<Gl>>(
    layout: &Layout,
    cells: &[i64],
    x_r_pad: &[E3<Gl>],
    r_r: &Root,
    src: &mut dyn GpuPadSource,
    ts: &mut T,
    opts: &GpuProveOpts,
) -> Result<Proof<Gl>, Refusal> {
    let s = Stream::main();
    let n = layout.n_vars as usize;
    let size = layout.n_cells();
    let pad_start = layout.pad_start();
    let pad_len = size - pad_start;
    let sw = &opts.sw;
    if x_r_pad.len() != pad_len {
        return Err(refuse(NAME_WEIGHT_RANGE, "x_r pad length mismatch"));
    }

    let d_cells = SecretDevBuf::<i64>::upload_on(cells, s)?;
    let (mut wit, _) = build_witness_device(layout, &d_cells, sw, s)?;

    // Fill x_r pad slot on device to match caller's committed x_r.
    let x_r_pad_w = e3_slice_to_words(x_r_pad);
    wit.x_r.upload_slice_at(pad_start * 3, &x_r_pad_w, s)?;

    // Draw pads for a_vec and mu_vec in the exact CPU reference order.
    let a_pad = draw_random_e3(src, pad_len)?;
    let mu_pad = draw_random_e3(src, pad_len)?;
    let a_pad_w = e3_slice_to_words(&a_pad);
    let mu_pad_w = e3_slice_to_words(&mu_pad);
    wit.a_vec.upload_slice_at(pad_start * 3, &a_pad_w, s)?;
    wit.mu_vec.upload_slice_at(pad_start * 3, &mu_pad_w, s)?;

    // Phase-1 ref_root over [a_vec, mu_vec] (scrubbed host staging).
    let a_host_w = wit.a_vec.download_secret_for_ref_root(s)?;
    let mu_host_w = wit.mu_vec.download_secret_for_ref_root(s)?;
    let mut a_host = words_to_e3_scrub(&a_host_w)?;
    let mut mu_host = words_to_e3_scrub(&mu_host_w)?;
    let r_a = root_of_scrub(&mut [&mut a_host, &mut mu_host]);

    ts.absorb("R_R", r_r);
    ts.absorb("R_A", &r_a);
    let alpha: E3<Gl> = ts.challenge("alpha");
    let beta: E3<Gl> = ts.challenge("beta");

    // Stage 2: device denominator & Montgomery batch inverse h = 1 / d.
    let mut d_h = build_denom_inv_device(layout, &wit.x_r, &wit.a_vec, alpha, beta, s)?;
    let h_pad = draw_random_e3(src, pad_len)?;
    let h_pad_w = e3_slice_to_words(&h_pad);
    d_h.upload_slice_at(pad_start * 3, &h_pad_w, s)?;

    // Mask block M: 5*n coeffs + pad tail.
    let mask_len = layout.mask_len();
    let coeffs = match sw.mask_override() {
        Some(m) => {
            if m.len() != 5 * n {
                return Err(refuse(NAME_WEIGHT_RANGE, "mask override length"));
            }
            ScrubHostVec::new(m.to_vec())
        }
        None => draw_random_e3(src, 5 * n)?,
    };
    let m_pad = draw_random_e3(src, mask_len - 5 * n)?;
    let mut m_host = ScrubHostVec::new(vec![E3::<Gl>::ZERO; mask_len]);
    m_host[..5 * n].copy_from_slice(&coeffs);
    m_host[5 * n..].copy_from_slice(&m_pad);

    let h_host_w = d_h.download_secret_for_ref_root(s)?;
    let mut h_host = words_to_e3_scrub(&h_host_w)?;
    let r_h = root_of_scrub(&mut [&mut h_host, &mut m_host]);

    ts.absorb("R_H", &r_h);
    let tau: Vec<E3<Gl>> = (0..n).map(|_| ts.challenge("tau")).collect();
    let lambda: E3<Gl> = ts.challenge("lambda");

    // Optional Phase-1 reference opening payload (tests only).
    let opening = if opts.pcs_kind == PCS_REF_IDEAL {
        let x_r_host_w = wit.x_r.download_secret_for_ref_root(s)?;
        let x_r_host = words_to_e3_scrub(&x_r_host_w)?;
        ref_payload_encode(&[
            vec![x_r_host.to_vec()],
            vec![a_host.to_vec(), mu_host.to_vec()],
            vec![h_host.to_vec(), m_host.to_vec()],
        ])
    } else {
        Vec::new()
    };
    // Drop host ref_root staging early (scrubs immediately).
    let _ = (&mut a_host, &mut mu_host, &mut h_host);
    drop((a_host, mu_host, h_host, m_host, a_host_w, mu_host_w, h_host_w));

    let coeffs_w = e3_slice_to_words(&coeffs);
    let d_coeffs = SecretDevBuf::<u64>::upload_on(&coeffs_w, s)?;

    // Stage 3: device-resident sum-check + fold + joint finals.
    let sc = run_sumcheck_device(
        layout,
        wit.x_r,
        wit.a_vec,
        d_h,
        wit.mu_vec,
        &d_coeffs,
        alpha,
        beta,
        &tau,
        lambda,
        sw,
        ts,
        s,
    )?;

    Ok(Proof {
        layout_id: layout.id,
        pcs_kind: opts.pcs_kind,
        layout_digest: layout.digest(),
        r_r: *r_r,
        r_a,
        r_h,
        s_h: sc.s_h,
        msgs: sc.msgs,
        h_r: sc.h_r,
        d_r: sc.d_r,
        mu_r: sc.mu_r,
        hm_r: sc.hm_r,
        opening,
    })
}

/// Full Fiat-Shamir GPU prover: commits `x_r` on device, computes `r_r`, and
/// runs [`prove_gpu_with`] over [`Transcript`]. Test builds only (WR-2).
#[cfg(any(test, feature = "test-support"))]
pub fn prove_gpu_fs(
    layout: &Layout,
    cells: &[i64],
    src: &mut dyn GpuPadSource,
    opts: &GpuProveOpts,
) -> Result<(Proof<Gl>, Root, Vec<Event>), Refusal> {
    let s = Stream::main();
    let data = layout.data_cells();
    if cells.len() != data {
        return Err(refuse(NAME_WEIGHT_RANGE, "weight length differs from layout.data_cells()"));
    }
    let size = layout.n_cells();
    let pad_start = layout.pad_start();
    let pad_len = size - pad_start;
    let x_r_pad = draw_random_e3(src, pad_len)?;

    // Build x_r for r_r using constant-flow i64 -> Gl lift matching commit_weights.
    let mut x_r_host = ScrubHostVec::new(vec![E3::<Gl>::ZERO; size]);
    for (i, &w) in cells.iter().enumerate() {
        x_r_host[i] = E3::<Gl>::from_i64(w);
    }
    x_r_host[pad_start..].copy_from_slice(&x_r_pad);
    let r_r = root_of_scrub(&mut [&mut x_r_host]);
    drop(x_r_host);

    let mut ts = Transcript::new(FS_DOMAIN, &layout.digest());
    let proof = prove_gpu_with(layout, cells, &x_r_pad, &r_r, src, &mut ts, opts)?;
    let _ = s;
    Ok((proof, r_r, ts.events))
}

// ---------------------------------------------------------------------------
// R-STREAM (Z2b): chunked streaming registration twin
// ---------------------------------------------------------------------------

mod sffi {
    use std::ffi::c_void;

    unsafe extern "C" {
        pub(super) fn zkml_reg_wrange_stream_hist_i32(
            cells: *const i32,
            grid_vals: *const i64,
            mu_out: *mut u64,
            err_flag: *mut u32,
            n_cells_run: usize,
            grid_len: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_chunk_h_i32(
            cells: *const i32,
            h_chunk: *mut u64,
            err_flag: *mut u32,
            n_cells: usize,
            want_abs: u32,
            alpha_minus_kc3: *const u64,
            beta3: *const u64,
            beta2_3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_data_round(
            cells: *const i32,
            h_chunk: *const u64,
            eq_r: *const u64,
            eq_in: *const u64,
            partials: *mut u64,
            acc_inout: *mut u64,
            half: usize,
            stride: u32,
            want_abs: u32,
            max_blocks: u32,
            alpha_minus_kc3: *const u64,
            beta3: *const u64,
            beta2_3: *const u64,
            lambda3: *const u64,
            eq_c3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_table_round(
            tab_mu: *const u64,
            tab_p: *const u64,
            partials: *mut u64,
            acc_inout: *mut u64,
            tab_half: usize,
            max_blocks: u32,
            neg_lambda3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_finalize_msg(
            acc_in: *const u64,
            mask_add: *const u64,
            out_msg: *mut u64,
            zero_const3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_materialize_chunk(
            cells: *const i32,
            h_chunk: *const u64,
            eq_r: *const u64,
            mm_out: *mut u64,
            aa_out: *mut u64,
            hh_out: *mut u64,
            sub_len: usize,
            stride: u32,
            want_abs: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_mat_round(
            mm: *const u64,
            aa: *const u64,
            hh: *const u64,
            eq_in: *const u64,
            eq_chunk_data: *const u64,
            chunk_alpha_kc: *const u64,
            partials: *mut u64,
            acc_inout: *mut u64,
            total_pairs: usize,
            sub_half_log: u32,
            max_blocks: u32,
            beta3: *const u64,
            beta2_3: *const u64,
            lambda3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_pad_dot(
            pad_chunk: *const u64,
            eq_r_chunk: *const u64,
            partials: *mut u64,
            dst_slot: *mut u64,
            n_cells: usize,
            max_blocks: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_d2d_copy(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_zero(dst: *mut c_void, bytes: usize, stream: *mut c_void) -> i32;
    }
}

/// The launch probe of the stream engine (T-SC1): the count and an FNV-1a hash
/// of every launch's kernel id and PUBLIC grid. Two runs over different weights
/// of the same layout must read the same pair.
mod probe {
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNT: AtomicU64 = AtomicU64::new(0);
    static HASH: AtomicU64 = AtomicU64::new(0xcbf2_9ce4_8422_2325);

    pub(super) fn note(id: u32, dims: &[u64]) {
        COUNT.fetch_add(1, Ordering::Relaxed);
        let mut h = HASH.load(Ordering::Relaxed);
        let mut eat = |v: u64| {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        eat(u64::from(id));
        for &d in dims {
            eat(d);
        }
        HASH.store(h, Ordering::Relaxed);
    }

    /// Starts a run: the hash restarts, the count chains on.
    pub(super) fn start() -> u64 {
        HASH.store(0xcbf2_9ce4_8422_2325, Ordering::Relaxed);
        COUNT.load(Ordering::Relaxed)
    }

    pub(super) fn snapshot() -> (u64, u64) {
        (COUNT.load(Ordering::Relaxed), HASH.load(Ordering::Relaxed))
    }
}

/// `(launch count, hash of kernel ids and public grids)` since process start.
pub fn stream_launch_probe() -> (u64, u64) {
    probe::snapshot()
}

/// Streamed rounds before the fold boundary, at most (stride `2^r_mat <= 64`).
const MAX_R_MAT: u32 = 6;
/// Partials capacity (blocks) of every round kernel.
const STREAM_BLOCKS: u32 = 4096;
/// Elements per staged pad upload.
const PAD_STAGE: usize = 1 << 16;

/// The weights, 1 chunk at a time (Secret class: the callee fills a scrubbed
/// buffer).
pub trait WeightChunks {
    fn n_chunks(&self) -> usize;
    /// Writes the `2^chunk_log` weights of chunk `c` into `out`.
    fn fill(&mut self, c: usize, out: &mut [i64]) -> Result<(), Refusal>;
}

/// A [`WeightChunks`] over a caller-owned slice.
pub struct SliceWeights<'a> {
    cells: &'a [i64],
    cc: usize,
}

impl<'a> SliceWeights<'a> {
    pub fn new(layout: &Layout, cells: &'a [i64]) -> Result<Self, Refusal> {
        if cells.len() != layout.data_cells() {
            return Err(refuse(
                NAME_WEIGHT_RANGE,
                format!("{} cells, the layout has {}", cells.len(), layout.data_cells()),
            ));
        }
        Ok(Self { cells, cc: layout.chunk_cells() })
    }
}

impl WeightChunks for SliceWeights<'_> {
    fn n_chunks(&self) -> usize {
        self.cells.len() / self.cc
    }
    fn fill(&mut self, c: usize, out: &mut [i64]) -> Result<(), Refusal> {
        let src = self
            .cells
            .get(c * self.cc..(c + 1) * self.cc)
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "weight chunk out of range"))?;
        out.copy_from_slice(src);
        Ok(())
    }
}

/// Options of the stream engine. `Default` is the honest prover.
#[derive(Clone, Debug, Default)]
pub struct StreamOpts {
    /// Rounds streamed before the fold boundary, `0 ..= min(chunk_log, 6)`;
    /// `None` is `min(6, chunk_log - 1)`.
    pub r_mat: Option<u32>,
    /// Draw base-field pads for `a'` and `mu` (`PCS_C2P_V6` mode matching CPU `RegProver`).
    pub base_pads: bool,
    pub sw: TestSwitches,
}

/// The C4-MEM record of one run: the arena bytes in use above the entry level
/// at each step, and the largest of them.
#[derive(Clone, Debug, Default)]
pub struct StreamStats {
    pub r_mat: u32,
    pub nonzero_chunks: usize,
    pub zero_chunks: usize,
    pub steps: Vec<(&'static str, usize)>,
    pub peak_bytes: usize,
    pub launches: u64,
    /// FNV-1a over the kernel ids and public grids of this run (T-SC1).
    pub launch_hash: u64,
}

struct MemLog {
    base: usize,
    steps: Vec<(&'static str, usize)>,
    peak: usize,
}

impl MemLog {
    fn new() -> Self {
        Self { base: k2::in_use_bytes(), steps: Vec::new(), peak: 0 }
    }
    fn mark(&mut self, label: &'static str) {
        let cur = k2::in_use_bytes().saturating_sub(self.base);
        self.peak = self.peak.max(cur);
        self.steps.push((label, cur));
    }
}

/// Pad values drawn by the engine, on the host only until the roots are made.
struct HostPads {
    a: ScrubHostVec<E3<Gl>>,
    mu: ScrubHostVec<E3<Gl>>,
    h: ScrubHostVec<E3<Gl>>,
}

/// The device state the committers and the rounds share.
struct Eng<'a> {
    layout: &'a Layout,
    s: Stream,
    cc: usize,
    /// Original index of each non-Zero chunk, in order.
    nz: Vec<usize>,
    /// Compact position of each chunk (`usize::MAX` for a Zero chunk).
    nz_pos: Vec<usize>,
    d_w: SecretDevBuf<u32>,
    d_scratch: SecretDevBuf<u64>,
    d_err_h: DevBuf<u32>,
    abc: Option<(E3<Gl>, E3<Gl>, E3<Gl>)>,
    h0: Option<E3<Gl>>,
    h_visited: usize,
}

impl Eng<'_> {
    fn cells_ptr(&self, c: usize) -> *const i32 {

        unsafe { (self.d_w.ptr() as *const i32).add(self.nz_pos[c] * self.cc) }
    }

    fn want_abs(&self, c: usize) -> u32 {
        a_prime_mode(self.layout.kinds[c])
    }

    fn alpha_kc(&self, c: usize) -> Result<E3<Gl>, Refusal> {
        let (alpha, _, _) = self.abc.ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "alpha and beta are not drawn"))?;
        Ok(alpha - E3::<Gl>::from_u64(self.layout.kinds[c].code()))
    }

    fn beta_c(&self, c: usize) -> Result<E3<Gl>, Refusal> {
        let (_, beta, _) = self.abc.ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "alpha and beta are not drawn"))?;
        Ok(beta * self.layout.cell_scale::<Gl>(self.layout.kinds[c]))
    }

    /// `h = 1 / d` of non-Zero chunk `c` into the scratch.
    fn h_chunk(&mut self, c: usize) -> Result<(), Refusal> {
        require_main(self.s, "stream h_chunk")?;
        let (_, _, beta2) = self.abc.ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "alpha and beta are not drawn"))?;
        if self.nz_pos[c] == usize::MAX {
            return Err(refuse(NAME_WEIGHT_RANGE, "h_chunk of a Zero chunk"));
        }
        let akc = self.alpha_kc(c)?;
        let beta_c = self.beta_c(c)?;
        probe::note(2, &[self.cc as u64]);
        // SAFETY: scratch `cc` ext3, cells `cc` i32, err 1 u32.
        let rc = unsafe {
            sffi::zkml_reg_wrange_stream_chunk_h_i32(
                self.cells_ptr(c),
                self.d_scratch.mut_ptr(),
                self.d_err_h.ptr_mut() as *mut u32,
                self.cc,
                self.want_abs(c),
                akc.0.as_ptr(),
                beta_c.0.as_ptr(),
                beta2.0.as_ptr(),
                self.s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_stream_chunk_h_i32", rc)
    }
}

/// What a committer sees of the engine: it drives the `h` chunks through the
/// scratch and hashes or commits them. Nothing here downloads a Secret in a
/// production build.
pub struct StreamView<'v, 'e> {
    eng: &'v mut Eng<'e>,
    d_mu_cnt: &'v SecretDevBuf<u64>,
    d_pad_a: &'v SecretDevBuf<u64>,
    d_pad_mu: &'v SecretDevBuf<u64>,
    d_pad_h: &'v SecretDevBuf<u64>,
    pads: &'v HostPads,
}

impl StreamView<'_, '_> {
    pub fn layout(&self) -> &Layout {
        self.eng.layout
    }

    pub fn is_zero_chunk(&self, c: usize) -> bool {
        self.eng.nz_pos[c] == usize::MAX
    }

    /// `1 / alpha`, the `h` of every cell of a Zero chunk (`None` before
    /// `alpha`).
    pub fn h0(&self) -> Option<E3<Gl>> {
        self.eng.h0
    }

    pub fn d_w(&self) -> &SecretDevBuf<u32> {
        &self.eng.d_w
    }

    pub fn nz(&self) -> &[usize] {
        &self.eng.nz
    }

    pub fn nz_pos(&self) -> &[usize] {
        &self.eng.nz_pos
    }

    pub fn d_mu_cnt(&self) -> &SecretDevBuf<u64> {
        self.d_mu_cnt
    }

    pub fn d_pad_a(&self) -> &SecretDevBuf<u64> {
        self.d_pad_a
    }

    pub fn d_pad_mu(&self) -> &SecretDevBuf<u64> {
        self.d_pad_mu
    }

    pub fn d_pad_h(&self) -> &SecretDevBuf<u64> {
        self.d_pad_h
    }

    pub fn d_scratch(&self) -> &SecretDevBuf<u64> {
        &self.eng.d_scratch
    }

    pub fn abc(&self) -> Option<(E3<Gl>, E3<Gl>, E3<Gl>)> {
        self.eng.abc
    }

    pub fn stream(&self) -> Stream {
        self.eng.s
    }

    /// Computes `h` of chunk `c` into the device scratch; `false` for a Zero
    /// chunk.
    pub(crate) fn compute_h_chunk(&mut self, c: usize) -> Result<bool, Refusal> {
        if self.is_zero_chunk(c) {
            return Ok(false);
        }
        self.eng.h_chunk(c)?;
        self.eng.h_visited += 1;
        Ok(true)
    }

    /// Computes `h` of chunk `c` into `d_scratch` for the F-17 replacing guard
    /// without altering `h_visited`.
    pub(crate) fn compute_h_chunk_for_guard(&mut self, c: usize) -> Result<bool, Refusal> {
        if self.is_zero_chunk(c) {
            return Ok(false);
        }
        self.eng.h_chunk(c)?;
        Ok(true)
    }

    pub(crate) fn mark_h_visited_verified(&mut self) {
        self.eng.h_visited = self.eng.nz.len();
    }
}

#[cfg(any(test, feature = "test-support"))]
impl StreamView<'_, '_> {
    pub fn pad_a(&self) -> &[E3<Gl>] {
        &self.pads.a
    }
    pub fn pad_mu(&self) -> &[E3<Gl>] {
        &self.pads.mu
    }
    pub fn pad_h(&self) -> &[E3<Gl>] {
        &self.pads.h
    }

    /// The multiplicities, as a loud Secret D2H (the host bridge only).
    pub fn download_mu_cnt(&mut self) -> Result<ScrubHostVec<u64>, Refusal> {
        self.d_mu_cnt.download_secret_for_ref_root(self.eng.s)
    }

    /// `h` of chunk `c` as a loud Secret D2H (the host bridge only).
    pub fn download_h_chunk(&mut self, c: usize) -> Result<ScrubHostVec<E3<Gl>>, Refusal> {
        let cc = self.eng.cc;
        if !self.compute_h_chunk(c)? {
            let h0 = self.eng.h0.ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "h0 is not drawn"))?;
            return Ok(ScrubHostVec::new(vec![h0; cc]));
        }
        let s = self.eng.s;
        s.sync().map_err(|e| dev_err("download_h_chunk::sync", e))?;
        ak3_mem::note_secret_d2h();
        let mut bytes = ScrubHostVec::new(vec![0u8; cc * 24]);
        k2::d2h_bytes_on(&mut bytes, self.eng.d_scratch.ptr() as *const c_void, s)
            .map_err(|e| dev_err("download_h_chunk", e))?;
        let mut out = Vec::with_capacity(cc);
        for w in bytes.chunks_exact(24) {
            let l = [
                u64::from_le_bytes(w[0..8].try_into().expect("8")),
                u64::from_le_bytes(w[8..16].try_into().expect("8")),
                u64::from_le_bytes(w[16..24].try_into().expect("8")),
            ];
            out.push(
                E3::<Gl>::from_limbs(l)
                    .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "non-canonical limb from device"))?,
            );
        }
        Ok(ScrubHostVec::new(out))
    }
}

pub trait StreamCommitter {
    /// `R_A` over `[a', mu]`, after the multiplicities and `a'` pads exist.
    fn commit_a(&mut self, v: &mut StreamView<'_, '_>) -> Result<Root, Refusal>;

    fn commit_h(&mut self, v: &mut StreamView<'_, '_>, mask: &[E3<Gl>]) -> Result<Root, Refusal>;
}

fn launch_note(id: u32, dims: &[u64]) {
    probe::note(id, dims);
}

/// Public ext3 values into device memory (no Secret, no D2H).
fn put_e3_public(dst: *mut u64, xs: &[E3<Gl>], s: Stream) -> Result<(), Refusal> {
    if xs.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(xs.len() * 24);
    for e in xs {
        for l in e.0 {
            bytes.extend_from_slice(&l.to_le_bytes());
        }
    }
    k2::h2d_bytes_on(dst as *mut c_void, &bytes, s).map_err(|e| dev_err("put_e3_public", e))
}

/// Pad values into a Secret buffer, in staged blocks (no whole-pad host copy).
fn upload_e3_pad(dst: &mut SecretDevBuf<u64>, src: &[E3<Gl>], s: Stream) -> Result<(), Refusal> {
    let mut off = 0usize;
    for blk in src.chunks(PAD_STAGE) {
        let w = e3_slice_to_words(blk);
        dst.upload_slice_at(off * 3, &w, s)?;
        off += blk.len();
    }
    Ok(())
}

fn copy_d2d(dst: *mut u64, src: *const u64, words: usize, s: Stream) -> Result<(), Refusal> {
    launch_note(20, &[words as u64]);
    // SAFETY: the caller sizes both device ranges to `words` u64.
    let rc = unsafe {
        sffi::zkml_reg_wrange_stream_d2d_copy(dst as *mut c_void, src as *const c_void, words * 8, s.raw())
    };
    cuda_check("zkml_reg_wrange_stream_d2d_copy", rc)
}

fn zero_dev(dst: *mut u64, words: usize, s: Stream) -> Result<(), Refusal> {
    launch_note(21, &[words as u64]);
    // SAFETY: the caller sizes the device range to `words` u64.
    let rc = unsafe { sffi::zkml_reg_wrange_stream_zero(dst as *mut c_void, words * 8, s.raw()) };
    cuda_check("zkml_reg_wrange_stream_zero", rc)
}

fn fold_e3_host(v: &[E3<Gl>], r: E3<Gl>) -> Vec<E3<Gl>> {
    (0..v.len() / 2).map(|j| v[2 * j] + (v[2 * j + 1] - v[2 * j]) * r).collect()
}

fn dev_fold(src: *const u64, dst: *mut u64, half: usize, r: E3<Gl>, s: Stream) -> Result<(), Refusal> {
    launch_note(22, &[half as u64]);
    // SAFETY: `src` holds `2 * half` ext3 and `dst` holds `half` ext3.
    let rc = unsafe { ffi::zkml_reg_wrange_sc_fold(src, dst, half, r.0.as_ptr(), s.raw()) };
    cuda_check("zkml_reg_wrange_sc_fold", rc)
}

/// The materialized columns of the fold boundary: 2 buffers per column (the
/// second at half the length) so the folds ping-pong without a third.
struct MatCols {
    a: [SecretDevBuf<u64>; 3],
    b: [SecretDevBuf<u64>; 3],
    cur_in_a: bool,
}

impl MatCols {
    fn cur(&self, j: usize) -> *const u64 {
        if self.cur_in_a { self.a[j].ptr() } else { self.b[j].ptr() }
    }
}

fn zero_pole_refusal() -> Refusal {
    refuse(NAME_WEIGHT_RANGE, "d = 0 at a cell (probability 2^-190: draw again)")
}

/// Device-resident R-WRANGE state retained for `F2_LANE_C` P1-2 shared handoff
/// (`d_w`, `d_pad_a` -> `gpu_ew_norm`) and `Q = 1` joint opening (`R_R, R_A, R_H`).
/// Every secret buffer is `Class::Secret` and zero-scrubs before `cudaFree` on drop.
pub struct RegRangeState {
    pub d_w: SecretDevBuf<u32>,
    pub nz: Vec<usize>,
    pub nz_pos: Vec<usize>,
    pub d_mu_cnt: SecretDevBuf<u64>,
    pub d_pad_a: SecretDevBuf<u64>,
    pub d_pad_mu: SecretDevBuf<u64>,
    pub d_pad_h: SecretDevBuf<u64>,
    pub d_mask_h: SecretDevBuf<u64>,
    pub alpha: E3<Gl>,
    pub beta: E3<Gl>,
    pub beta2: E3<Gl>,
    pub h0: Option<E3<Gl>>,
    pub r_w: Vec<E3<Gl>>,
    pub bind: Option<[u8; 32]>,
}

/// Pre-uploaded device weight + `x_r` pad input for device-resident registration
/// (1 pad source from `k_R` via `pad_linear_dev` + `rg_lift_base_to_e3`).
pub struct ResidentWeights {
    pub d_w: SecretDevBuf<u32>,
    pub nz: Vec<usize>,
    pub nz_pos: Vec<usize>,
    pub zcnt: u64,
    pub d_pad_x: SecretDevBuf<u64>,
}

/// **R-STREAM.** The masked degree-4 sum-check of R-WRANGE with the weights
/// held as compact `i32` over the non-Zero chunks and the early rounds streamed
/// chunk by chunk in fixed order. The transcript and the proof bytes equal
/// `registration_prove::prove_with::<Gl, _>`; the one refusal that differs is a
/// nonzero weight in a Zero chunk, refused under every switch (Zero chunks are
/// implicit). Secret D2H: 0. Public D2H: `8 + 120 (n + 1)` B.
#[allow(clippy::too_many_arguments)]
pub fn prove_stream_with<T, W, C>(
    layout: &Layout,
    weights: &mut W,
    x_r_pad: &[E3<Gl>],
    r_r: &Root,
    src: &mut dyn GpuPadSource,
    ts: &mut T,
    committer: &mut C,
    opts: &StreamOpts,
) -> Result<(Proof<Gl>, StreamStats), Refusal>
where
    T: Challenger<Gl>,
    W: WeightChunks,
    C: StreamCommitter,
{
    let (proof, stats, _) = prove_stream_core(
        layout,
        Some((weights, x_r_pad)),
        None,
        r_r,
        src,
        ts,
        committer,
        opts,
        false,
    )?;
    Ok((proof, stats))
}

/// Device-resident R-STREAM entry for `F-2` Phase 2 registration: consumes
/// pre-uploaded `d_w` and device-generated `d_pad_x` (single `k_R` pad source,
/// zero host pad copy) and returns [`RegRangeState`] for `EW-N` shared handoff
/// (`d_w`, `d_pad_a`) and `Q = 1` joint opening.
#[allow(clippy::too_many_arguments)]
pub fn prove_stream_resident<T, C>(
    layout: &Layout,
    res: ResidentWeights,
    r_r: &Root,
    src: &mut dyn GpuPadSource,
    ts: &mut T,
    committer: &mut C,
    opts: &StreamOpts,
) -> Result<(Proof<Gl>, StreamStats, RegRangeState), Refusal>
where
    T: Challenger<Gl>,
    C: StreamCommitter,
{
    struct NoChunks;
    impl WeightChunks for NoChunks {
        fn n_chunks(&self) -> usize { 0 }
        fn fill(&mut self, _c: usize, _out: &mut [i64]) -> Result<(), Refusal> {
            Err(refuse(NAME_WEIGHT_RANGE, "resident mode takes pre-uploaded d_w"))
        }
    }
    let (proof, stats, state) = prove_stream_core::<T, NoChunks, C>(
        layout,
        None,
        Some(res),
        r_r,
        src,
        ts,
        committer,
        opts,
        true,
    )?;
    Ok((proof, stats, state.expect("retain_state requested")))
}

#[allow(clippy::too_many_arguments)]
fn prove_stream_core<T, W, C>(
    layout: &Layout,
    host_in: Option<(&mut W, &[E3<Gl>])>,
    resident_in: Option<ResidentWeights>,
    r_r: &Root,
    src: &mut dyn GpuPadSource,
    ts: &mut T,
    committer: &mut C,
    opts: &StreamOpts,
    retain_state: bool,
) -> Result<(Proof<Gl>, StreamStats, Option<RegRangeState>), Refusal>
where
    T: Challenger<Gl>,
    W: WeightChunks,
    C: StreamCommitter,
{
    let s = Stream::main();
    require_main(s, "prove_stream_with")?;
    let sw = &opts.sw;
    let n = layout.n_vars as usize;
    let cl = layout.chunk_log as usize;
    let cc = layout.chunk_cells();
    let size = layout.n_cells();
    let kcount = layout.kinds.len();
    let pad_start = layout.pad_start();
    let pad_len = size - pad_start;
    let table_len = layout.table.len();
    let probe0 = probe::start();
    let mut mem = MemLog::new();

    if layout.pad_vars < layout.chunk_log {
        return Err(refuse(NAME_WEIGHT_RANGE, "R-STREAM needs pad_vars >= chunk_log"));
    }
    let r_mat = opts.r_mat.unwrap_or_else(|| MAX_R_MAT.min(layout.chunk_log.saturating_sub(1)));
    if r_mat > MAX_R_MAT.min(layout.chunk_log) {
        return Err(refuse(NAME_WEIGHT_RANGE, "r_mat above min(chunk_log, 6)"));
    }
    let r_mat_u = r_mat as usize;
    let sub_len = cc >> r_mat_u;

    // 1. compact weights, constant-flow histogram, Zero-chunk scan.
    let table_vals: Vec<i64> = layout.table.iter().map(|(_, v, _)| *v).collect();
    let d_grid = DevBuf::<i64>::upload_on(&table_vals, Class::Work, s).map_err(|e| dev_err("upload grid", e))?;
    let mut d_mu_cnt = SecretDevBuf::<u64>::zeroed_on(table_len, s)?;
    let mut d_err_hist = DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| dev_err("alloc err_flag", e))?;
    let d_scratch = SecretDevBuf::<u64>::zeroed_on(cc * 3, s)?;
    let d_err_h = DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| dev_err("alloc err_h", e))?;

    let (mut eng, d_pad_x, zbad, zcnt) = if let Some(res) = resident_in {
        if res.d_pad_x.len() != pad_len * 3 {
            return Err(refuse(NAME_WEIGHT_RANGE, "resident d_pad_x length mismatch"));
        }
        let eng = Eng {
            layout,
            s,
            cc,
            nz: res.nz,
            nz_pos: res.nz_pos,
            d_w: res.d_w,
            d_scratch,
            d_err_h,
            abc: None,
            h0: None,
            h_visited: 0,
        };
        mem.mark("alloc_weights");
        (eng, res.d_pad_x, 0u64, res.zcnt)
    } else {
        let (weights, x_r_pad) = host_in.ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "missing weight input"))?;
        if x_r_pad.len() != pad_len {
            return Err(refuse(NAME_WEIGHT_RANGE, "x_r pad length mismatch"));
        }
        if weights.n_chunks() != kcount {
            return Err(refuse(NAME_WEIGHT_RANGE, "weight chunk count differs from the layout"));
        }
        let nz: Vec<usize> = (0..kcount).filter(|&c| layout.kinds[c] != Kind::Zero).collect();
        let mut nz_pos = vec![usize::MAX; kcount];
        for (k, &c) in nz.iter().enumerate() {
            nz_pos[c] = k;
        }
        let d_w = SecretDevBuf::<u32>::zeroed_on((nz.len() * cc).max(1), s)?;
        let mut eng = Eng { layout, s, cc, nz, nz_pos, d_w, d_scratch, d_err_h, abc: None, h0: None, h_visited: 0 };
        mem.mark("alloc_weights");

        let mut zbad = 0u64;
        let mut zcnt = 0u64;
        {
            let mut w64 = ScrubHostVec::new(vec![0i64; cc]);
            let mut w32 = ScrubHostVec::new(vec![0i32; cc]);
            for c in 0..kcount {
                weights.fill(c, &mut w64)?;
                if eng.nz_pos[c] == usize::MAX {
                    for &w in w64.iter() {
                        let nzbit = ((w | w.wrapping_neg()) as u64) >> 63;
                        zbad |= nzbit;
                        zcnt += 1 - nzbit;
                    }
                } else {
                    for (o, &w) in w32.iter_mut().zip(w64.iter()) {
                        *o = w.max(i64::from(i32::MIN)).min(i64::from(i32::MAX)) as i32;
                    }
                    // SAFETY: `w32` is `cc` i32, viewed as `4 cc` bytes.
                    let bytes = unsafe { std::slice::from_raw_parts(w32.as_ptr() as *const u8, cc * 4) };
                    // SAFETY: the target range is the chunk's slot inside `d_w`.
                    let dst = unsafe { (eng.d_w.mut_ptr() as *mut u8).add(eng.nz_pos[c] * cc * 4) };
                    launch_note(1, &[cc as u64]);
                    k2::h2d_bytes_on(dst as *mut c_void, bytes, s).map_err(|e| dev_err("upload weight chunk", e))?;
                }
            }
        }
        let mut d_pad_x = SecretDevBuf::<u64>::zeroed_on(pad_len * 3, s)?;
        upload_e3_pad(&mut d_pad_x, x_r_pad, s)?;
        (eng, d_pad_x, zbad, zcnt)
    };
    let nzc = eng.nz.len();
    let nz0 = kcount - nzc;
    for (start_k, n_k, kind) in kind_runs(&eng.nz.iter().map(|&c| layout.kinds[c]).collect::<Vec<_>>()) {
        let (grid_off, grid) = layout
            .kind_grid(kind)
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "chunk kind missing from layout table"))?;
        launch_note(3, &[(n_k * cc) as u64, grid.len() as u64]);
        // SAFETY: the run is inside `d_w`; grid and mu offsets are in the table.
        let rc = unsafe {
            sffi::zkml_reg_wrange_stream_hist_i32(
                (eng.d_w.ptr() as *const i32).add(start_k * cc),
                (d_grid.ptr() as *const i64).add(grid_off),
                d_mu_cnt.mut_ptr().add(grid_off),
                d_err_hist.ptr_mut() as *mut u32,
                n_k * cc,
                grid.len() as u32,
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_stream_hist_i32", rc)?;
    }
    if nz0 > 0 {
        let (zoff, _) = layout
            .kind_grid(Kind::Zero)
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "the table has no grid for kind Zero"))?;
        // SAFETY: `zoff < table_len`.
        let dst = unsafe { d_mu_cnt.mut_ptr().add(zoff) as *mut c_void };
        k2::h2d_bytes_on(dst, &zcnt.to_le_bytes(), s).map_err(|e| dev_err("upload zero count", e))?;
    }
    let err_word = download_work_u32(&d_err_hist, s)?;
    if zbad != 0 {
        return Err(refuse(
            NAME_WEIGHT_RANGE,
            "a registered weight is outside the grid of its kind (|m| > M_k or off grid)",
        ));
    }
    if (err_word & 1) != 0 && !sw.cheat() {
        return Err(refuse(
            NAME_WEIGHT_RANGE,
            "a registered weight is outside the grid of its kind (|m| > M_k or off grid)",
        ));
    }
    mem.mark("histogram");

    // 2. the table region (kept dense, folded in the first `chunk_log` rounds).
    let tc = (table_len + cc - 1) / cc;
    let tl = tc * cc;
    let mut d_tmu_a = SecretDevBuf::<u64>::zeroed_on(tl * 3, s)?;
    let mut d_tmu_b = SecretDevBuf::<u64>::zeroed_on((tl / 2).max(1) * 3, s)?;
    // SAFETY: `d_mu_cnt` has `table_len` u64; `d_tmu_a` has `tl` ext3.
    let rc = unsafe { ffi::zkml_reg_wrange_scatter_mu_e3(d_mu_cnt.ptr(), d_tmu_a.mut_ptr(), 0, table_len, s.raw()) };
    launch_note(4, &[table_len as u64]);
    cuda_check("zkml_reg_wrange_scatter_mu_e3", rc)?;

    // 3. pads of a', mu on device (d_pad_x already loaded above); R_A; alpha, beta.
    let mut d_pad_a = SecretDevBuf::<u64>::zeroed_on(pad_len * 3, s)?;
    let mut d_pad_mu = SecretDevBuf::<u64>::zeroed_on(pad_len * 3, s)?;
    let mut d_pad_h = SecretDevBuf::<u64>::zeroed_on(pad_len * 3, s)?;
    let mut pads = if retain_state {
        fill_dev_pad_staged(&mut d_pad_a, pad_len, opts.base_pads, src, s)?;
        fill_dev_pad_staged(&mut d_pad_mu, pad_len, opts.base_pads, src, s)?;
        HostPads {
            a: ScrubHostVec::new(Vec::new()),
            mu: ScrubHostVec::new(Vec::new()),
            h: ScrubHostVec::new(Vec::new()),
        }
    } else {
        let a_pad = if opts.base_pads { draw_random_base_e3(src, pad_len)? } else { draw_random_e3(src, pad_len)? };
        let mu_pad = if opts.base_pads { draw_random_base_e3(src, pad_len)? } else { draw_random_e3(src, pad_len)? };
        upload_e3_pad(&mut d_pad_a, &a_pad, s)?;
        upload_e3_pad(&mut d_pad_mu, &mu_pad, s)?;
        HostPads { a: a_pad, mu: mu_pad, h: ScrubHostVec::new(Vec::new()) }
    };
    mem.mark("pads");
    let r_a = {
        let mut v = StreamView {
            eng: &mut eng,
            d_mu_cnt: &d_mu_cnt,
            d_pad_a: &d_pad_a,
            d_pad_mu: &d_pad_mu,
            d_pad_h: &d_pad_h,
            pads: &pads,
        };
        committer.commit_a(&mut v)?
    };
    ts.absorb("R_R", r_r);
    ts.absorb("R_A", &r_a);
    let alpha: E3<Gl> = ts.challenge("alpha");
    let beta: E3<Gl> = ts.challenge("beta");
    let beta2 = beta * beta;
    eng.abc = Some((alpha, beta, beta2));
    if nz0 > 0 {
        eng.h0 = Some(alpha.inv().ok_or_else(zero_pole_refusal)?);
    }

    // 4. h pad, the mask block, R_H (the committer drives every h chunk).
    if retain_state {
        fill_dev_pad_staged(&mut d_pad_h, pad_len, false, src, s)?;
    } else {
        let h_pad = draw_random_e3(src, pad_len)?;
        upload_e3_pad(&mut d_pad_h, &h_pad, s)?;
        pads.h = h_pad;
    }
    let mask_len = layout.mask_len();
    let coeffs = match sw.mask_override() {
        Some(m) => {
            if m.len() != 5 * n {
                return Err(refuse(NAME_WEIGHT_RANGE, "mask override length"));
            }
            ScrubHostVec::new(m.to_vec())
        }
        None => draw_random_e3(src, 5 * n)?,
    };
    let m_pad = draw_random_e3(src, mask_len - 5 * n)?;
    let mut m_host = ScrubHostVec::new(vec![E3::<Gl>::ZERO; mask_len]);
    m_host[..5 * n].copy_from_slice(&coeffs);
    m_host[5 * n..].copy_from_slice(&m_pad);
    drop(m_pad);
    let m_words = e3_slice_to_words(&m_host);
    let d_mask_h = SecretDevBuf::<u64>::upload_on(&m_words, s)?;
    drop(m_words);
    let r_h = {
        let mut v = StreamView {
            eng: &mut eng,
            d_mu_cnt: &d_mu_cnt,
            d_pad_a: &d_pad_a,
            d_pad_mu: &d_pad_mu,
            d_pad_h: &d_pad_h,
            pads: &pads,
        };
        committer.commit_h(&mut v, &m_host)?
    };
    if eng.h_visited != nzc {
        return Err(refuse(NAME_WEIGHT_RANGE, "the committer skipped an h chunk"));
    }
    if (download_work_u32(&eng.d_err_h, s)? & 2) != 0 {
        return Err(zero_pole_refusal());
    }
    mem.mark("h_commit");
    let coeffs_w = e3_slice_to_words(&coeffs);
    let d_coeffs = SecretDevBuf::<u64>::upload_on(&coeffs_w, s)?;
    drop((m_host, coeffs_w, coeffs, pads));

    ts.absorb("R_H", &r_h);
    let tau: Vec<E3<Gl>> = (0..n).map(|_| ts.challenge("tau")).collect();
    let lambda: E3<Gl> = ts.challenge("lambda");
    let drop_flag = u32::from(sw.drop_mask());

    // 5. S_H, eps.
    let mut d_sh = DevBuf::<u64>::zeroed_on(3, Class::Work, s).map_err(|e| dev_err("alloc d_sh", e))?;
    // SAFETY: `d_coeffs` holds `5 n` ext3; `d_sh` holds 1 ext3.
    let rc = unsafe { ffi::zkml_reg_wrange_mask_sh(d_coeffs.ptr(), d_sh.ptr_mut(), n as u32, drop_flag, s.raw()) };
    cuda_check("zkml_reg_wrange_mask_sh", rc)?;
    let s_h = download_work_e3(&d_sh, s)?[0];
    ts.absorb("S_H", &s_h.to_bytes());
    let eps: E3<Gl> = ts.challenge("eps");

    // 6. public tables of the rounds.
    let g = layout
        .table_g(alpha, beta)
        .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "a table tuple folds to alpha (draw again)"))?;
    let eq_hi = eq_table(&tau[cl..]);
    let mut eq_in = eq_table(&tau[..cl]);
    let mut p_host = vec![E3::<Gl>::ZERO; tl];
    p_host[..table_len].copy_from_slice(&g);
    let d_tab_p = DevBuf::<u64>::zeroed_on(tl * 3, Class::Work, s).map_err(|e| dev_err("alloc tab_p", e))?;
    let d_eq_in = DevBuf::<u64>::zeroed_on(cc * 3, Class::Work, s).map_err(|e| dev_err("alloc eq_in", e))?;
    let d_eq_r = DevBuf::<u64>::zeroed_on(cc * 3, Class::Work, s).map_err(|e| dev_err("alloc eq_r", e))?;
    let eq_chunk: Vec<E3<Gl>> = eng.nz.iter().map(|&c| eq_hi[c]).collect();
    let akc_all: Vec<E3<Gl>> = eng.nz.iter().map(|&c| alpha - E3::<Gl>::from_u64(layout.kinds[c].code())).collect();
    let d_eq_chunk = DevBuf::<u64>::zeroed_on(nzc.max(1) * 3, Class::Work, s).map_err(|e| dev_err("alloc eq_chunk", e))?;
    let d_akc = DevBuf::<u64>::zeroed_on(nzc.max(1) * 3, Class::Work, s).map_err(|e| dev_err("alloc akc", e))?;
    put_e3_public(d_eq_chunk.ptr() as *mut u64, &eq_chunk, s)?;
    put_e3_public(d_akc.ptr() as *mut u64, &akc_all, s)?;
    let mut d_partials = SecretDevBuf::<u64>::zeroed_on(STREAM_BLOCKS as usize * 5 * 3, s)?;
    let mut d_acc = SecretDevBuf::<u64>::zeroed_on(5 * 3, s)?;
    let mut d_mask_add = SecretDevBuf::<u64>::zeroed_on(5 * 3, s)?;
    let mut d_msg = DevBuf::<u64>::zeroed_on(5 * 3, Class::Work, s).map_err(|e| dev_err("alloc d_msg", e))?;
    let mut d_r_chals = DevBuf::<u64>::zeroed_on(n * 3, Class::Work, s).map_err(|e| dev_err("alloc r_chals", e))?;
    let lam_h0 = eng.h0.map(|h0| lambda * h0).unwrap_or(E3::<Gl>::ZERO);
    let neg_lambda = E3::<Gl>::ZERO - lambda;
    mem.mark("round_state");

    let mut mat: Option<MatCols> = None;
    let mut dense: Option<DenseCols> = None;
    let mut msgs: Vec<[E3<Gl>; 5]> = Vec::with_capacity(n);
    let mut r_words = vec![0u64; n * 3];
    let mut rs: Vec<E3<Gl>> = Vec::with_capacity(n);
    let mut tab_in_a = true;
    let lb = 1usize << (n - cl);

    for i in 0..n {
        if i > 0 {
            let off = (i - 1) * 3;
            let mut b = [0u8; 24];
            for k in 0..3 {
                b[8 * k..8 * k + 8].copy_from_slice(&r_words[off + k].to_le_bytes());
            }
            // SAFETY: `off + 3 <= n * 3`.
            let dst = unsafe { d_r_chals.ptr_mut().add(off) as *mut c_void };
            k2::h2d_bytes_on(dst, &b, s).map_err(|e| dev_err("upload r_i", e))?;
        }
        launch_note(5, &[i as u64]);
        // SAFETY: `d_coeffs`, `d_r_chals`, `d_mask_add` hold `n` rounds.
        let rc = unsafe {
            ffi::zkml_reg_wrange_mask_round(
                d_coeffs.ptr(),
                d_r_chals.ptr(),
                d_mask_add.mut_ptr(),
                eps.0.as_ptr(),
                n as u32,
                i as u32,
                drop_flag,
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_mask_round", rc)?;

        if i == r_mat_u && r_mat_u <= cl {
            let eq_r = eq_table(&rs[..r_mat_u]);
            put_e3_public(d_eq_r.ptr() as *mut u64, &eq_r, s)?;
            let total = nzc * sub_len;
            let mk = |len: usize| -> Result<[SecretDevBuf<u64>; 3], Refusal> {
                Ok([
                    SecretDevBuf::<u64>::zeroed_on(len.max(1) * 3, s)?,
                    SecretDevBuf::<u64>::zeroed_on(len.max(1) * 3, s)?,
                    SecretDevBuf::<u64>::zeroed_on(len.max(1) * 3, s)?,
                ])
            };
            let mut cols = MatCols { a: mk(total)?, b: mk(total / 2)?, cur_in_a: true };
            mem.mark("materialize_alloc");
            for k in 0..nzc {
                let c = eng.nz[k];
                eng.h_chunk(c)?;
                let off = k * sub_len * 3;
                launch_note(6, &[sub_len as u64]);
                // SAFETY: each column holds `nzc * sub_len` ext3; the slot is in range.
                let rc = unsafe {
                    sffi::zkml_reg_wrange_stream_materialize_chunk(
                        eng.cells_ptr(c),
                        eng.d_scratch.ptr(),
                        d_eq_r.ptr(),
                        cols.a[0].mut_ptr().add(off),
                        cols.a[1].mut_ptr().add(off),
                        cols.a[2].mut_ptr().add(off),
                        sub_len,
                        1u32 << r_mat_u,
                        eng.want_abs(c),
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_wrange_stream_materialize_chunk", rc)?;
                let sc_u64 = layout.cell_scale::<Gl>(layout.kinds[c]).0[0];
                if sc_u64 != 1 {
                    let rc_sc = unsafe {
                        rgffi::zkml_reg_rg_scale_e3_base(cols.a[0].mut_ptr().add(off), sub_len, sc_u64, s.raw())
                    };
                    cuda_check("zkml_reg_rg_scale_e3_base", rc_sc)?;
                }
            }
            mat = Some(cols);
            mem.mark("materialize");
        }
        if i == cl {
            let cols = mat.as_ref().ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "internal: no materialized columns"))?;
            let r_full = eq_table(&rs[..cl]);
            put_e3_public(d_eq_r.ptr() as *mut u64, &r_full, s)?;
            let mut d_mm = SecretDevBuf::<u64>::zeroed_on(lb * 3, s)?;
            let mut d_aa = SecretDevBuf::<u64>::zeroed_on(lb * 3, s)?;
            let mut d_hh = SecretDevBuf::<u64>::zeroed_on(lb * 3, s)?;
            let mut d_mu = SecretDevBuf::<u64>::zeroed_on(lb * 3, s)?;
            // non-Zero chunks: runs of consecutive original indices.
            let mut k = 0usize;
            while k < nzc {
                let mut e = k + 1;
                while e < nzc && eng.nz[e] == eng.nz[e - 1] + 1 {
                    e += 1;
                }
                let c0 = eng.nz[k];
                let words = (e - k) * 3;
                // SAFETY: `c0 + (e - k) <= kcount <= lb`; sources hold `nzc` ext3.
                unsafe {
                    copy_d2d(d_mm.mut_ptr().add(c0 * 3), cols.cur(0).add(k * 3), words, s)?;
                    copy_d2d(d_aa.mut_ptr().add(c0 * 3), cols.cur(1).add(k * 3), words, s)?;
                    copy_d2d(d_hh.mut_ptr().add(c0 * 3), cols.cur(2).add(k * 3), words, s)?;
                }
                k = e;
            }
            // Zero chunks: h is the public constant 1 / alpha.
            if let Some(h0) = eng.h0 {
                let mut c = 0usize;
                while c < kcount {
                    if eng.nz_pos[c] != usize::MAX {
                        c += 1;
                        continue;
                    }
                    let mut e = c + 1;
                    while e < kcount && eng.nz_pos[e] == usize::MAX {
                        e += 1;
                    }
                    let mut w = Vec::with_capacity((e - c) * 3);
                    for _ in c..e {
                        w.extend_from_slice(&h0.0);
                    }
                    d_hh.upload_slice_at(c * 3, &w, s)?;
                    c = e;
                }
            }
            // table chunks: the folded multiplicities.
            let tab_final = if tab_in_a { d_tmu_a.ptr() } else { d_tmu_b.ptr() };
            // SAFETY: `kcount + tc <= lb`; `tab_final` holds `tc` ext3.
            unsafe { copy_d2d(d_mu.mut_ptr().add(kcount * 3), tab_final, tc * 3, s)? };
            // pad chunks: the pad folded by eq(r_<cl).
            let pc0 = pad_start >> cl;
            for q in 0..(pad_len >> cl) {
                for (pad, dst) in [
                    (&d_pad_x, &mut d_mm),
                    (&d_pad_a, &mut d_aa),
                    (&d_pad_h, &mut d_hh),
                    (&d_pad_mu, &mut d_mu),
                ] {
                    launch_note(7, &[cc as u64]);
                    // SAFETY: the pad chunk and the slot are in range; the slot is zero.
                    let rc = unsafe {
                        sffi::zkml_reg_wrange_stream_pad_dot(
                            pad.ptr().add(q * cc * 3),
                            d_eq_r.ptr(),
                            d_partials.mut_ptr(),
                            dst.mut_ptr().add((pc0 + q) * 3),
                            cc,
                            STREAM_BLOCKS,
                            s.raw(),
                        )
                    };
                    cuda_check("zkml_reg_wrange_stream_pad_dot", rc)?;
                }
            }
            // public columns of the chunk level.
            let mut l_t = vec![E3::<Gl>::ZERO; lb];
            let mut k_t = vec![E3::<Gl>::ZERO; lb];
            let mut p_t = vec![E3::<Gl>::ZERO; lb];
            let mut e_t = vec![E3::<Gl>::ZERO; lb];
            for (c, kind) in layout.kinds.iter().enumerate() {
                l_t[c] = E3::<Gl>::ONE;
                k_t[c] = E3::<Gl>::from_u64(kind.code());
            }
            p_t[kcount..kcount + tc].copy_from_slice(&p_host[..tc]);
            for c in 0..lb {
                e_t[c] = eq_hi[c] * eq_in[0];
            }
            let up = |v: &[E3<Gl>]| -> Result<DevBuf<u64>, Refusal> {
                let b = DevBuf::<u64>::zeroed_on(lb * 3, Class::Work, s).map_err(|e| dev_err("alloc dense pub", e))?;
                put_e3_public(b.ptr() as *mut u64, v, s)?;
                Ok(b)
            };
            let pubs = [up(&l_t)?, up(&k_t)?, up(&p_t)?, up(&e_t)?];
            dense = Some(DenseCols { mm: d_mm, aa: d_aa, hh: d_hh, mu: d_mu, pubs });
            mat = None;
            mem.mark("chunk_level");
        }

        zero_dev(d_acc.mut_ptr(), 15, s)?;
        if i < cl {
            put_e3_public(d_eq_in.ptr() as *mut u64, &eq_in, s)?;
            if i < r_mat_u {
                let eq_r = eq_table(&rs[..i]);
                put_e3_public(d_eq_r.ptr() as *mut u64, &eq_r, s)?;
                let half = cc >> (i + 1);
                for k in 0..nzc {
                    let c = eng.nz[k];
                    eng.h_chunk(c)?;
                    let akc = alpha - E3::<Gl>::from_u64(layout.kinds[c].code());
                    let beta_c = beta * layout.cell_scale::<Gl>(layout.kinds[c]);
                    launch_note(8, &[i as u64, half as u64]);
                    // SAFETY: chunk and scratch hold `cc` cells; `eq_in` holds `cc >> i`.
                    let rc = unsafe {
                        sffi::zkml_reg_wrange_stream_data_round(
                            eng.cells_ptr(c),
                            eng.d_scratch.ptr(),
                            d_eq_r.ptr(),
                            d_eq_in.ptr(),
                            d_partials.mut_ptr(),
                            d_acc.mut_ptr(),
                            half,
                            1u32 << i,
                            eng.want_abs(c),
                            STREAM_BLOCKS,
                            akc.0.as_ptr(),
                            beta_c.0.as_ptr(),
                            beta2.0.as_ptr(),
                            lambda.0.as_ptr(),
                            eq_hi[c].0.as_ptr(),
                            s.raw(),
                        )
                    };
                    cuda_check("zkml_reg_wrange_stream_data_round", rc)?;
                }
                if i == 0 {
                    mem.mark("streamed_round");
                }
            } else {
                let cols = mat.as_ref().ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "internal: no materialized columns"))?;
                let len_i = cc >> i;
                launch_note(9, &[i as u64]);
                // SAFETY: the columns hold `nzc * len_i` ext3 at this round.
                let rc = unsafe {
                    sffi::zkml_reg_wrange_stream_mat_round(
                        cols.cur(0),
                        cols.cur(1),
                        cols.cur(2),
                        d_eq_in.ptr(),
                        d_eq_chunk.ptr(),
                        d_akc.ptr(),
                        d_partials.mut_ptr(),
                        d_acc.mut_ptr(),
                        nzc * len_i / 2,
                        (cl - i - 1) as u32,
                        STREAM_BLOCKS,
                        beta.0.as_ptr(),
                        beta2.0.as_ptr(),
                        lambda.0.as_ptr(),
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_wrange_stream_mat_round", rc)?;
            }
            // table region.
            put_e3_public(d_tab_p.ptr() as *mut u64, &p_host, s)?;
            let tmu = if tab_in_a { d_tmu_a.ptr() } else { d_tmu_b.ptr() };
            launch_note(10, &[i as u64]);
            // SAFETY: the table buffers hold `tl >> i` ext3 at this round.
            let rc = unsafe {
                sffi::zkml_reg_wrange_stream_table_round(
                    tmu,
                    d_tab_p.ptr(),
                    d_partials.mut_ptr(),
                    d_acc.mut_ptr(),
                    (tl >> i) / 2,
                    STREAM_BLOCKS,
                    neg_lambda.0.as_ptr(),
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_wrange_stream_table_round", rc)?;
            let zc = lam_h0.scale((nz0 as u64) * ((cc >> (i + 1)) as u64));
            launch_note(11, &[i as u64]);
            // SAFETY: `d_acc`, `d_mask_add` hold 5 ext3; `d_msg` holds 5 ext3.
            let rc = unsafe {
                sffi::zkml_reg_wrange_stream_finalize_msg(
                    d_acc.ptr(),
                    d_mask_add.ptr(),
                    d_msg.ptr_mut(),
                    zc.0.as_ptr(),
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_wrange_stream_finalize_msg", rc)?;
        } else {
            let dn = dense.as_ref().ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "internal: no chunk-level columns"))?;
            let half = (lb >> (i - cl)) / 2;
            launch_note(12, &[i as u64, half as u64]);
            // SAFETY: all 8 columns hold `2 * half` ext3 at this round.
            let rc = unsafe {
                ffi::zkml_reg_wrange_sc_round(
                    dn.mm.ptr(),
                    dn.aa.ptr(),
                    dn.hh.ptr(),
                    dn.mu.ptr(),
                    dn.pubs[0].ptr(),
                    dn.pubs[1].ptr(),
                    dn.pubs[2].ptr(),
                    dn.pubs[3].ptr(),
                    d_partials.mut_ptr(),
                    d_mask_add.ptr(),
                    d_msg.ptr_mut(),
                    half,
                    STREAM_BLOCKS,
                    alpha.0.as_ptr(),
                    beta.0.as_ptr(),
                    beta2.0.as_ptr(),
                    lambda.0.as_ptr(),
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_wrange_sc_round", rc)?;
        }

        let msg_v = download_work_e3(&d_msg, s)?;
        let gv: [E3<Gl>; 5] = [msg_v[0], msg_v[1], msg_v[2], msg_v[3], msg_v[4]];
        let mut msg_bytes = Vec::with_capacity(5 * 24);
        for e in &gv {
            msg_bytes.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &msg_bytes);
        let ri: E3<Gl> = ts.challenge("r");
        msgs.push(gv);
        rs.push(ri);
        r_words[i * 3..i * 3 + 3].copy_from_slice(&ri.0);

        if i < cl {
            eq_in = fold_e3_host(&eq_in, ri);
            p_host = fold_e3_host(&p_host, ri);
            let half_t = (tl >> i) / 2;
            if tab_in_a {
                dev_fold(d_tmu_a.ptr(), d_tmu_b.mut_ptr(), half_t, ri, s)?;
            } else {
                dev_fold(d_tmu_b.ptr(), d_tmu_a.mut_ptr(), half_t, ri, s)?;
            }
            tab_in_a = !tab_in_a;
            if i >= r_mat_u {
                if let Some(cols) = mat.as_mut() {
                    let half_m = nzc * (cc >> i) / 2;
                    for j in 0..3 {
                        if cols.cur_in_a {
                            dev_fold(cols.a[j].ptr(), cols.b[j].mut_ptr(), half_m, ri, s)?;
                        } else {
                            dev_fold(cols.b[j].ptr(), cols.a[j].mut_ptr(), half_m, ri, s)?;
                        }
                    }
                    cols.cur_in_a = !cols.cur_in_a;
                }
            }
        } else if let Some(dn) = dense.as_mut() {
            let half = (lb >> (i - cl)) / 2;
            let fold_secret = |src: &SecretDevBuf<u64>| -> Result<SecretDevBuf<u64>, Refusal> {
                let mut dst = SecretDevBuf::<u64>::zeroed_on(half * 3, s)?;
                dev_fold(src.ptr(), dst.mut_ptr(), half, ri, s)?;
                Ok(dst)
            };
            dn.mm = fold_secret(&dn.mm)?;
            dn.aa = fold_secret(&dn.aa)?;
            dn.hh = fold_secret(&dn.hh)?;
            dn.mu = fold_secret(&dn.mu)?;
            for p in dn.pubs.iter_mut() {
                let mut dst = DevBuf::<u64>::zeroed_on(half * 3, Class::Work, s).map_err(|e| dev_err("alloc fold pub", e))?;
                dev_fold(p.ptr(), dst.ptr_mut(), half, ri, s)?;
                *p = dst;
            }
        }
    }
    mem.mark("rounds_done");

    if !sw.cheat() {
        let g0 = msgs[0];
        if g0[0] + g0[1] != eps * s_h {
            return Err(refuse(NAME_WEIGHT_RANGE, "internal: the witness does not satisfy the argument"));
        }
    }
    {
        let off = (n - 1) * 3;
        let mut b = [0u8; 24];
        for k in 0..3 {
            b[8 * k..8 * k + 8].copy_from_slice(&r_words[off + k].to_le_bytes());
        }
        // SAFETY: `off + 3 == n * 3`.
        let dst = unsafe { d_r_chals.ptr_mut().add(off) as *mut c_void };
        k2::h2d_bytes_on(dst, &b, s).map_err(|e| dev_err("upload r_last", e))?;
    }
    let dn = dense.as_ref().ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "internal: no chunk-level columns"))?;
    let mut d_finals = DevBuf::<u64>::zeroed_on(4 * 3, Class::Work, s).map_err(|e| dev_err("alloc d_finals", e))?;
    // SAFETY: 4 columns of 1 ext3; `d_coeffs` `5 n`; `d_r_chals` `n`.
    let rc = unsafe {
        ffi::zkml_reg_wrange_finals(
            dn.mm.ptr(),
            dn.aa.ptr(),
            dn.hh.ptr(),
            dn.mu.ptr(),
            d_coeffs.ptr(),
            d_r_chals.ptr(),
            d_finals.ptr_mut(),
            beta.0.as_ptr(),
            beta2.0.as_ptr(),
            n as u32,
            drop_flag,
            s.raw(),
        )
    };
    cuda_check("zkml_reg_wrange_finals", rc)?;
    let fin = download_work_e3(&d_finals, s)?;
    let (h_r, d_r, mu_r, hm_r) = (fin[0], fin[1], fin[2], fin[3]);
    let mut fb = Vec::with_capacity(4 * 24);
    for e in [h_r, d_r, mu_r, hm_r] {
        fb.extend_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    let bind = ts.state_digest();
    ts.mark(Event::JointOpen { roots: 3, claims: 5 });
    mem.mark("finals");

    let stats = StreamStats {
        r_mat,
        nonzero_chunks: nzc,
        zero_chunks: nz0,
        steps: mem.steps,
        peak_bytes: mem.peak,
        launches: probe::snapshot().0 - probe0,
        launch_hash: probe::snapshot().1,
    };
    let proof = Proof {
        layout_id: layout.id,
        pcs_kind: if opts.base_pads { PCS_C2P_V6 } else { PCS_TRUSTING_DEV },
        layout_digest: layout.digest(),
        r_r: *r_r,
        r_a,
        r_h,
        s_h,
        msgs,
        h_r,
        d_r,
        mu_r,
        hm_r,
        opening: Vec::new(),
    };
    let state = if retain_state {
        Some(RegRangeState {
            d_w: eng.d_w,
            nz: eng.nz,
            nz_pos: eng.nz_pos,
            d_mu_cnt,
            d_pad_a,
            d_pad_mu,
            d_pad_h,
            d_mask_h,
            alpha,
            beta,
            beta2,
            h0: eng.h0,
            r_w: rs,
            bind,
        })
    } else {
        None
    };
    Ok((proof, stats, state))
}

/// The chunk-level columns (`2^(n - chunk_log)` ext3): 4 Secret, 4 public.
struct DenseCols {
    mm: SecretDevBuf<u64>,
    aa: SecretDevBuf<u64>,
    hh: SecretDevBuf<u64>,
    mu: SecretDevBuf<u64>,
    pubs: [DevBuf<u64>; 4],
}

pub mod reg_v6 {
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::time::Instant;

    use super::{
        cuda_check, dev_err, download_work_e3, download_work_u32, e3_slice_to_words, prove_stream_resident,
        refuse, require_main, rgffi, zero_pole_refusal, GpuPadSource, ResidentWeights, ScrubHostVec,
        SecretDevBuf, StreamCommitter, StreamOpts, StreamView, WeightChunks,
    };
    use crate::c2p_gpu::{self, GpuCommitment, GpuSeed, RegMaskTab, RegTailRun};
    use crate::gpu1to1::k2::{self, Class, DevBuf, Stream};
    use crate::gpu_ew_norm::{
        check_caps_wrange_device, prove_ew_norm_shared_wrange, EwNormCommitView, EwNormCommitter,
        EwNormDeviceState, EwNormOpts,
    };
    use crate::gpu_rowstream::{self, CommitStats, Layout as RsLayout, RowStream, RsError, RsSeed, Run, Source};
    use zkml_reduction::fasr_next::c2p::params::{self as c2p_params, Params as C2pParams};
    use zkml_reduction::fasr_next::c2p::pcs::{
        self, tags as c2p_tags, Claim, CommitCfg, CommitmentRef, LinClaim, LinTerm, Shape, Subcube,
        END_LAYER, ORACLE_REG_MASK_JOINT, ZK_POINT_COORDS,
    };
    use zkml_reduction::fasr_next::c2p_verify::gf::E as VE;
    use zkml_reduction::fasr_next::c2p_verify::joint::{joint_bind, reg_chain, OSpec, RegPlan};
    use ark_ff::Zero;
    use zkml_reduction::fasr_next::c2p_verify::verify::{Claim as VClaim, LinClaim as VLinClaim};
    use zkml_reduction::fasr_next::field::{ChallengeField, B as GlBase};
    use zkml_reduction::fasr_next::fs::{ext_bytes, FsChain};
    use zkml_reduction::goldilocks::Goldilocks3 as Gl3;
    use zkml_verifier::registration_v4::ew::{self, EwCaps, EwSection, NormProof};
    use zkml_verifier::registration_v4::v6zk::{
        reg14_header, RangeProofV6, Refusal, RegistrationV6, RopeV6, ShapeV6, LP_V6, NAME_C2P_OPENING,
        NAME_WEIGHT_RANGE,
    };
    use zkml_verifier::registration_v4::wrange::{
        self, eq_table, Gl, Kind, Layout, OpenClaim, Transcript, E3, PCS_C2P_V6,
    };
    use zkml_verifier::Root;

    const FS_RANGE_DOMAIN: &[u8] = b"FASR-RWRANGE-v6zk-1";
    const ROWVAL_BLOCKS: u32 = 1024;
    const F17_GUARD_MAX_CHUNKS: usize = 64;

    unsafe extern "C" {
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    }

    /// Current device bytes allocated (`total - free` from `cudaMemGetInfo`).
    pub fn vram_used_bytes() -> u64 {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: valid out pointers for `cudaMemGetInfo`.
        if unsafe { cudaMemGetInfo(&mut free, &mut total) } == 0 {
            total.saturating_sub(free) as u64
        } else {
            0
        }
    }

    fn rs_err(what: &str, e: RsError) -> Refusal {
        refuse(NAME_C2P_OPENING, format!("{what}: {e}"))
    }

    fn c2p_err(what: &str, e: c2p_gpu::GpuError) -> Refusal {
        refuse(NAME_C2P_OPENING, format!("{what}: {e:?}"))
    }

    #[inline]
    fn e3_to_gl3(e: E3<Gl>) -> Gl3 {
        Gl3::from_coords(&[GlBase::from(e.0[0]), GlBase::from(e.0[1]), GlBase::from(e.0[2])])
            .expect("canonical Gl3 coordinates")
    }

    #[inline]
    fn e3_of(l: [u64; 3]) -> E3<Gl> {
        E3::<Gl>::from_limbs(l).expect("canonical E3 limbs")
    }

    #[inline]
    fn gl3_to_e3(g: Gl3) -> E3<Gl> {
        let b = ext_bytes(&[g]);
        e3_of([
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
        ])
    }

    #[inline]
    fn ve_to_e3(e: &VE) -> E3<Gl> {
        e3_of([e.0[0].to_u64(), e.0[1].to_u64(), e.0[2].to_u64()])
    }

    #[inline]
    fn ve_to_gl3(e: &VE) -> Gl3 {
        e3_to_gl3(ve_to_e3(e))
    }

    fn e3_bytes(xs: &[E3<Gl>]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 24);
        for x in xs {
            for w in x.0 {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    fn vclaim_in(c: &VClaim) -> Claim<Gl3> {
        Claim {
            slot: Subcube { offset: c.offset, log_size: c.log_size },
            point: c.point.iter().map(ve_to_gl3).collect(),
            value: ve_to_gl3(&c.value),
        }
    }

    fn vlin_in(l: &VLinClaim) -> LinClaim<Gl3> {
        LinClaim {
            terms: l
                .terms
                .iter()
                .map(|t| LinTerm {
                    oracle: t.oracle,
                    slot: Subcube { offset: t.offset, log_size: t.log_size },
                    point: t.point.iter().map(ve_to_gl3).collect(),
                    coef: ve_to_gl3(&t.coef),
                })
                .collect(),
            value: ve_to_gl3(&l.value),
        }
    }

    fn single_claim_bytes(c: &Claim<Gl3>) -> Vec<u8> {
        let mut v = Vec::with_capacity(12 + (c.point.len() + 1) * 24);
        v.extend_from_slice(&c.slot.offset.to_le_bytes());
        v.extend_from_slice(&c.slot.log_size.to_le_bytes());
        v.extend_from_slice(&ext_bytes(&c.point));
        v.extend_from_slice(&ext_bytes(&[c.value]));
        v
    }

    fn canonical_single_order(cs: &[Claim<Gl3>]) -> Vec<usize> {
        let bytes: Vec<Vec<u8>> = cs.iter().map(single_claim_bytes).collect();
        let mut ord: Vec<usize> = (0..cs.len()).collect();
        ord.sort_by(|&a, &b| bytes[a].cmp(&bytes[b]));
        ord
    }

    fn gamma_powers(g: E3<Gl>, n: usize) -> Vec<E3<Gl>> {
        let mut out = Vec::with_capacity(n);
        let mut cur = E3::<Gl>::ONE;
        for _ in 0..n {
            out.push(cur);
            cur = cur * g;
        }
        out
    }

    fn interp3(s: &[E3<Gl>; 3], r: E3<Gl>) -> E3<Gl> {
        let inv2 = E3::<Gl>::from_u64(2).inv().expect("2 invertible mod p");
        let r1 = r - E3::<Gl>::ONE;
        let r2 = r - E3::<Gl>::from_u64(2);
        let l0 = r1 * r2 * inv2;
        let l1 = E3::<Gl>::ZERO - (r * r2);
        let l2 = r * r1 * inv2;
        s[0] * l0 + s[1] * l1 + s[2] * l2
    }

    /// Upload all non-Zero chunks of `weights` into compact device `i32` (`d_w`)
    /// and verify every Zero chunk holds only zeros. Zero Secret D2H.
    pub fn upload_compact_weights<W: WeightChunks>(
        layout: &Layout,
        weights: &mut W,
        s: Stream,
    ) -> Result<(SecretDevBuf<u32>, Vec<usize>, Vec<usize>, u64), Refusal> {
        let cc = layout.chunk_cells();
        let kcount = layout.kinds.len();
        if weights.n_chunks() != kcount {
            return Err(refuse(NAME_WEIGHT_RANGE, "weight chunk count differs from the layout"));
        }
        let nz: Vec<usize> = (0..kcount).filter(|&c| layout.kinds[c] != Kind::Zero).collect();
        let mut nz_pos = vec![usize::MAX; kcount];
        for (k, &c) in nz.iter().enumerate() {
            nz_pos[c] = k;
        }
        let mut d_w = SecretDevBuf::<u32>::zeroed_on((nz.len() * cc).max(1), s)?;
        let mut zbad = 0u64;
        let mut zcnt = 0u64;
        let mut w64 = ScrubHostVec::new(vec![0i64; cc]);
        let mut w32 = ScrubHostVec::new(vec![0i32; cc]);
        for c in 0..kcount {
            weights.fill(c, &mut w64)?;
            if nz_pos[c] == usize::MAX {
                for &w in w64.iter() {
                    let nzbit = ((w | w.wrapping_neg()) as u64) >> 63;
                    zbad |= nzbit;
                    zcnt += 1 - nzbit;
                }
            } else {
                for (o, &w) in w32.iter_mut().zip(w64.iter()) {
                    *o = w.max(i64::from(i32::MIN)).min(i64::from(i32::MAX)) as i32;
                }

                let bytes = unsafe { std::slice::from_raw_parts(w32.as_ptr() as *const u8, cc * 4) };
                let dst = unsafe { (d_w.mut_ptr() as *mut u8).add(nz_pos[c] * cc * 4) };
                k2::h2d_bytes_on(dst as *mut c_void, bytes, s).map_err(|e| dev_err("upload weight chunk", e))?;
            }
        }
        if zbad != 0 {
            return Err(refuse(NAME_WEIGHT_RANGE, "a weight cell is outside the range of its kind"));
        }
        Ok((d_w, nz, nz_pos, zcnt))
    }

    /// Build `GEN_XR` runs over compact device weights (`d_w`) for `RowStream`:
    /// consecutive non-Zero chunks of the same `Kind` and contiguous `nz_pos`
    /// merge into 1 run with `mult = layout.cell_scale::<Gl>(kind)` (`2^-f mod p`).
    pub fn build_xr_runs(layout: &Layout, nz_pos: &[usize], log_m: u32) -> Result<Vec<Run>, Refusal> {
        let cc = layout.chunk_cells() as u64;
        let m = 1u64 << log_m;
        if cc % m != 0 {
            return Err(refuse(NAME_WEIGHT_RANGE, "GEN_XR requires chunk_cells divisible by 2^log_m"));
        }
        let cols_per_chunk = cc >> log_m;
        let mut runs = Vec::new();
        let mut c = 0usize;
        while c < layout.kinds.len() {
            if nz_pos[c] == usize::MAX {
                c += 1;
                continue;
            }
            let kind = layout.kinds[c];
            let p0 = nz_pos[c];
            let mut end = c + 1;
            while end < layout.kinds.len()
                && layout.kinds[end] == kind
                && nz_pos[end] == p0 + (end - c)
            {
                end += 1;
            }
            let nch = (end - c) as u64;
            let mult = layout.cell_scale::<Gl>(kind).0[0];
            runs.push(Run::weights(
                (c as u64) * cols_per_chunk,
                nch * cols_per_chunk,
                (p0 as u64) * cc,
                mult,
            ));
            c = end;
        }
        Ok(runs)
    }

    /// Build `d_pad_x` (`pad_len` E3 elements on device, `Class::Secret`) from the
    /// **single** `ModelSeed` pad source (`k_R`, oracle 5, `END_LAYER`), with 0 host
    /// pad copy. Matches `rowstream.cu`'s `k_rs_fill_pad` cell-for-cell.
    pub fn build_xr_pad_dev(
        layout: &Layout,
        k_r: &RsSeed,
        oracle: u32,
        s: Stream,
    ) -> Result<SecretDevBuf<u64>, Refusal> {
        let pad_start = layout.pad_start() as u64;
        let pad_len = layout.n_cells() - layout.pad_start();
        let mut d_base = SecretDevBuf::<u64>::zeroed_on(pad_len, s)?;
        gpu_rowstream::pad_linear_dev(k_r, END_LAYER, oracle, pad_start, &mut d_base)
            .map_err(|e| rs_err("pad_linear_dev(X_R)", e))?;
        let mut d_e3 = SecretDevBuf::<u64>::zeroed_on(pad_len * 3, s)?;

        let rc = unsafe { rgffi::zkml_reg_rg_lift_base_to_e3(d_base.ptr(), d_e3.mut_ptr(), pad_len, s.raw()) };
        cuda_check("zkml_reg_rg_lift_base_to_e3", rc)?;
        Ok(d_e3)
    }

    fn rs_layout(spec: OSpec, rv: u8) -> Result<RsLayout, Refusal> {
        let shape = Shape { log_n: spec.log_n, log_m: spec.log_m };
        let cfg = CommitCfg { layer: END_LAYER, oracle: spec.oracle, salted: true, zk: true, zk_e: true };
        RsLayout::registered(shape, cfg, rv, &C2pParams::SETTLED).map_err(|e| rs_err("RsLayout::registered", e))
    }

    fn want_abs_of(kind: Kind) -> u32 {
        if kind.a_prime_is_abs() {
            1
        } else if kind.a_prime_is_square() {
            2
        } else {
            0
        }
    }

    // -----------------------------------------------------------------------
    // Streaming RowStream callbacks: GEN_A, GEN_H, GEN_Z
    // -----------------------------------------------------------------------

    #[derive(Clone, Copy)]
    struct GenARun {
        col0: u64,
        ncols: u64,
        w_off: u64,
        want_abs: u32,
    }

    pub struct GenACtx {
        d_w: *const i32,
        d_mu_cnt: *const u64,
        d_pad_a: *const u64,
        d_pad_mu: *const u64,
        log_m: u32,
        row_len: u64,
        cube_cells: u64,
        table_start: u64,
        table_len: u64,
        pad_start: u64,
        pad_len: u64,
        runs: Vec<GenARun>,
    }

    impl GenACtx {
        pub fn new(
            layout: &Layout,
            spec: OSpec,
            d_w: &SecretDevBuf<u32>,
            nz_pos: &[usize],
            d_mu_cnt: &SecretDevBuf<u64>,
            d_pad_a: &SecretDevBuf<u64>,
            d_pad_mu: &SecretDevBuf<u64>,
        ) -> Result<Self, Refusal> {
            let cc = layout.chunk_cells() as u64;
            let m = 1u64 << spec.log_m;
            if cc % m != 0 {
                return Err(refuse(NAME_WEIGHT_RANGE, "GEN_A requires chunk_cells divisible by 2^log_m"));
            }
            let cpc = cc >> spec.log_m;
            let mut runs = Vec::new();
            let mut c = 0usize;
            while c < layout.kinds.len() {
                let wa = want_abs_of(layout.kinds[c]);
                if nz_pos[c] == usize::MAX || wa == 0 {
                    c += 1;
                    continue;
                }
                let p0 = nz_pos[c];
                let mut end = c + 1;
                while end < layout.kinds.len()
                    && want_abs_of(layout.kinds[end]) == wa
                    && nz_pos[end] == p0 + (end - c)
                {
                    end += 1;
                }
                let w_off = (p0 as u64) * cc;
                if w_off % 4 != 0 {
                    return Err(refuse(NAME_C2P_OPENING, "GenACtx int4 load requires w_off aligned to 4 elements"));
                }
                runs.push(GenARun {
                    col0: (c as u64) * cpc,
                    ncols: ((end - c) as u64) * cpc,
                    w_off,
                    want_abs: wa,
                });
                c = end;
            }
            Ok(Self {
                d_w: d_w.ptr() as *const i32,
                d_mu_cnt: d_mu_cnt.ptr(),
                d_pad_a: d_pad_a.ptr(),
                d_pad_mu: d_pad_mu.ptr(),
                log_m: spec.log_m,
                row_len: 1u64 << (spec.log_n - spec.log_m),
                cube_cells: layout.n_cells() as u64,
                table_start: layout.data_cells() as u64,
                table_len: layout.table.len() as u64,
                pad_start: layout.pad_start() as u64,
                pad_len: (layout.n_cells() - layout.pad_start()) as u64,
                runs,
            })
        }

        pub fn source(&mut self) -> Source<'_> {
            // SAFETY: `self` stays live for the duration of the returned `Source`.
            unsafe { Source::callback(gen_a_fill, self as *mut Self as *mut c_void) }
        }
    }

    pub(crate) extern "C" fn gen_a_fill(ctx_raw: *mut c_void, grp: u32, rows8: *mut u64, stream: *mut c_void) -> i32 {
        // SAFETY: `ctx_raw` points to a live `GenACtx` for the duration of the RowStream call.
        let ctx = unsafe { &*(ctx_raw as *const GenACtx) };
        for r in &ctx.runs {
            let rc = unsafe {
                rgffi::zkml_reg_rg_gen_a_weights(
                    ctx.d_w,
                    rows8,
                    ctx.row_len,
                    ctx.log_m,
                    grp,
                    r.col0,
                    r.ncols,
                    r.w_off,
                    r.want_abs,
                    stream,
                )
            };
            if rc != 0 {
                return rc;
            }
        }
        let rc = unsafe {
            rgffi::zkml_reg_rg_scatter_slice(
                ctx.d_pad_a,
                rows8,
                ctx.row_len,
                ctx.log_m,
                grp,
                ctx.pad_start,
                ctx.pad_len,
                3,
                0,
                stream,
            )
        };
        if rc != 0 {
            return rc;
        }
        let rc = unsafe {
            rgffi::zkml_reg_rg_scatter_slice(
                ctx.d_mu_cnt,
                rows8,
                ctx.row_len,
                ctx.log_m,
                grp,
                ctx.cube_cells + ctx.table_start,
                ctx.table_len,
                1,
                0,
                stream,
            )
        };
        if rc != 0 {
            return rc;
        }
        unsafe {
            rgffi::zkml_reg_rg_scatter_slice(
                ctx.d_pad_mu,
                rows8,
                ctx.row_len,
                ctx.log_m,
                grp,
                ctx.cube_cells + ctx.pad_start,
                ctx.pad_len,
                3,
                0,
                stream,
            )
        }
    }

    #[derive(Clone, Copy)]
    struct GenHRun {
        col0: u64,
        ncols: u64,
        w_off: u64,
        want_abs: u32,
        akc: [u64; 3],
        beta_c: [u64; 3],
    }

    pub struct GenHCtx {
        d_w: *const i32,
        d_pad_h: *const u64,
        d_mask_h: *const u64,
        d_err_h: *mut u32,
        log_m: u32,
        row_len: u64,
        cube_cells: u64,
        cube_cols: u64,
        pad_start: u64,
        pad_len: u64,
        mask_len: u64,
        beta2: [u64; 3],
        h0: Option<[u64; 3]>,
        nz_runs: Vec<GenHRun>,
        zero_runs: Vec<(u64, u64)>,
    }

    impl GenHCtx {
        #[allow(clippy::too_many_arguments)]
        pub fn new(
            layout: &Layout,
            spec: OSpec,
            d_w: &SecretDevBuf<u32>,
            nz_pos: &[usize],
            d_pad_h: &SecretDevBuf<u64>,
            d_mask_h: &SecretDevBuf<u64>,
            d_err_h: *mut u32,
            alpha: E3<Gl>,
            beta: E3<Gl>,
            beta2: E3<Gl>,
            h0: Option<E3<Gl>>,
        ) -> Result<Self, Refusal> {
            let cc = layout.chunk_cells() as u64;
            let m = 1u64 << spec.log_m;
            if cc % m != 0 {
                return Err(refuse(NAME_WEIGHT_RANGE, "GEN_H requires chunk_cells divisible by 2^log_m"));
            }
            let cpc = cc >> spec.log_m;
            let cube_cells = layout.n_cells() as u64;
            if cube_cells % m != 0 {
                return Err(refuse(NAME_WEIGHT_RANGE, "GEN_H requires cube_cells divisible by 2^log_m"));
            }
            let mut nz_runs = Vec::new();
            let mut zero_runs = Vec::new();
            let mut c = 0usize;
            while c < layout.kinds.len() {
                let kind = layout.kinds[c];
                if nz_pos[c] == usize::MAX {
                    let mut end = c + 1;
                    while end < layout.kinds.len() && nz_pos[end] == usize::MAX {
                        end += 1;
                    }
                    zero_runs.push(((c as u64) * cpc, ((end - c) as u64) * cpc));
                    c = end;
                    continue;
                }
                let p0 = nz_pos[c];
                let mut end = c + 1;
                while end < layout.kinds.len()
                    && layout.kinds[end] == kind
                    && nz_pos[end] == p0 + (end - c)
                {
                    end += 1;
                }
                let w_off = (p0 as u64) * cc;
                if w_off % 4 != 0 {
                    return Err(refuse(NAME_C2P_OPENING, "GenHCtx int4 load requires w_off aligned to 4 elements"));
                }
                let akc = alpha - E3::<Gl>::from_u64(kind.code());
                let beta_c = beta * layout.cell_scale::<Gl>(kind);
                nz_runs.push(GenHRun {
                    col0: (c as u64) * cpc,
                    ncols: ((end - c) as u64) * cpc,
                    w_off,
                    want_abs: want_abs_of(kind),
                    akc: akc.0,
                    beta_c: beta_c.0,
                });
                c = end;
            }
            Ok(Self {
                d_w: d_w.ptr() as *const i32,
                d_pad_h: d_pad_h.ptr(),
                d_mask_h: d_mask_h.ptr(),
                d_err_h,
                log_m: spec.log_m,
                row_len: 1u64 << (spec.log_n - spec.log_m),
                cube_cells,
                cube_cols: cube_cells >> spec.log_m,
                pad_start: layout.pad_start() as u64,
                pad_len: (layout.n_cells() - layout.pad_start()) as u64,
                mask_len: layout.mask_len() as u64,
                beta2: beta2.0,
                h0: h0.map(|v| v.0),
                nz_runs,
                zero_runs,
            })
        }

        #[cfg(test)]
        pub fn mutate_first_beta_c_for_test(&mut self) {
            if let Some(r) = self.nz_runs.first_mut() {
                let b = e3_of(r.beta_c) + E3::<Gl>::ONE;
                r.beta_c = b.0;
            }
        }

        pub fn source(&mut self) -> Source<'_> {
            // SAFETY: `self` stays live for the duration of the returned `Source`.
            unsafe { Source::callback(gen_h_fill, self as *mut Self as *mut c_void) }
        }
    }

    pub(crate) extern "C" fn gen_h_fill(ctx_raw: *mut c_void, grp: u32, rows8: *mut u64, stream: *mut c_void) -> i32 {
        // SAFETY: `ctx_raw` points to a live `GenHCtx` for the duration of the RowStream call.
        let ctx = unsafe { &*(ctx_raw as *const GenHCtx) };
        for r in &ctx.nz_runs {
            let rc = unsafe {
                rgffi::zkml_reg_rg_gen_h_chunk(
                    ctx.d_w,
                    rows8,
                    ctx.d_err_h,
                    ctx.row_len,
                    ctx.cube_cols,
                    ctx.log_m,
                    grp,
                    r.col0,
                    r.ncols,
                    r.w_off,
                    r.want_abs,
                    r.akc.as_ptr(),
                    r.beta_c.as_ptr(),
                    ctx.beta2.as_ptr(),
                    stream,
                )
            };
            if rc != 0 {
                return rc;
            }
        }
        if let Some(h0) = ctx.h0 {
            for &(col0, ncols) in &ctx.zero_runs {
                let rc = unsafe {
                    rgffi::zkml_reg_rg_fill_const_e3_cols(
                        rows8,
                        ctx.row_len,
                        ctx.cube_cols,
                        col0,
                        ncols,
                        h0.as_ptr(),
                        stream,
                    )
                };
                if rc != 0 {
                    return rc;
                }
            }
        }
        for t in 0..3u32 {
            let rc = unsafe {
                rgffi::zkml_reg_rg_scatter_slice(
                    ctx.d_pad_h,
                    rows8,
                    ctx.row_len,
                    ctx.log_m,
                    grp,
                    (t as u64) * ctx.cube_cells + ctx.pad_start,
                    ctx.pad_len,
                    3,
                    t,
                    stream,
                )
            };
            if rc != 0 {
                return rc;
            }
            let rc = unsafe {
                rgffi::zkml_reg_rg_scatter_slice(
                    ctx.d_mask_h,
                    rows8,
                    ctx.row_len,
                    ctx.log_m,
                    grp,
                    3 * ctx.cube_cells + (t as u64) * ctx.mask_len,
                    ctx.mask_len,
                    3,
                    t,
                    stream,
                )
            };
            if rc != 0 {
                return rc;
            }
        }
        0
    }

    pub struct GenZCtx {
        d_z: *const u64,
        z_aligned: u64,
        d_pad_z: *const u64,
        d_mask_z: *const u64,
        log_m: u32,
        row_len: u64,
        cube_cells: u64,
        pad_start: u64,
        pad_len: u64,
        mask_len: u64,
    }

    impl GenZCtx {
        pub fn new(
            layout: &Layout,
            spec: OSpec,
            d_z: *const u64,
            z_aligned: usize,
            d_pad_z: *const u64,
            d_mask_z: *const u64,
        ) -> Self {
            Self {
                d_z,
                z_aligned: z_aligned as u64,
                d_pad_z,
                d_mask_z,
                log_m: spec.log_m,
                row_len: 1u64 << (spec.log_n - spec.log_m),
                cube_cells: layout.n_cells() as u64,
                pad_start: layout.pad_start() as u64,
                pad_len: (layout.n_cells() - layout.pad_start()) as u64,
                mask_len: layout.mask_len() as u64,
            }
        }

        pub fn source(&mut self) -> Source<'_> {
            // SAFETY: `self` stays live for the duration of the returned `Source`.
            unsafe { Source::callback(gen_z_fill, self as *mut Self as *mut c_void) }
        }
    }

    pub(crate) extern "C" fn gen_z_fill(ctx_raw: *mut c_void, grp: u32, rows8: *mut u64, stream: *mut c_void) -> i32 {
        // SAFETY: `ctx_raw` points to a live `GenZCtx` for the duration of the RowStream call.
        let ctx = unsafe { &*(ctx_raw as *const GenZCtx) };
        let rc = unsafe {
            rgffi::zkml_reg_rg_scatter_slice(
                ctx.d_z,
                rows8,
                ctx.row_len,
                ctx.log_m,
                grp,
                0,
                ctx.z_aligned,
                3,
                0,
                stream,
            )
        };
        if rc != 0 {
            return rc;
        }
        let rc = unsafe {
            rgffi::zkml_reg_rg_scatter_slice(
                ctx.d_pad_z,
                rows8,
                ctx.row_len,
                ctx.log_m,
                grp,
                ctx.pad_start,
                ctx.pad_len,
                3,
                0,
                stream,
            )
        };
        if rc != 0 {
            return rc;
        }
        for t in 0..3u32 {
            let rc = unsafe {
                rgffi::zkml_reg_rg_scatter_slice(
                    ctx.d_mask_z,
                    rows8,
                    ctx.row_len,
                    ctx.log_m,
                    grp,
                    ctx.cube_cells + (t as u64) * ctx.mask_len,
                    ctx.mask_len,
                    3,
                    t,
                    stream,
                )
            };
            if rc != 0 {
                return rc;
            }
        }
        0
    }

    // -----------------------------------------------------------------------
    // F-17 replacing guard: sample <= 64 non-Zero chunks across every Kind,
    // compare GEN_H rows8 against wrange_stream.cu's independent h_chunk!
    // -----------------------------------------------------------------------

    fn pick_guard_chunks(layout: &Layout, nz: &[usize]) -> Vec<usize> {
        if nz.len() <= F17_GUARD_MAX_CHUNKS {
            return nz.to_vec();
        }
        let mut by_kind: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
        for &c in nz {
            by_kind.entry(layout.kinds[c].code() as u8).or_default().push(c);
        }
        let mut picked = Vec::new();
        for list in by_kind.values() {
            picked.push(list[0]);
            if list.len() > 2 {
                picked.push(list[list.len() / 2]);
            }
            if list.len() > 1 {
                picked.push(*list.last().unwrap());
            }
        }
        let stride = (nz.len() / F17_GUARD_MAX_CHUNKS).max(1);
        for &c in nz.iter().step_by(stride) {
            if picked.len() >= F17_GUARD_MAX_CHUNKS {
                break;
            }
            if !picked.contains(&c) {
                picked.push(c);
            }
        }
        picked.sort_unstable();
        picked.dedup();
        picked.truncate(F17_GUARD_MAX_CHUNKS);
        picked
    }

    /// F-17 replacing guard: verifies `GEN_H` (`rg_gen_h_chunk_k`) matches
    /// `wrange_stream.cu`'s independent `wrange_stream_chunk_h_i32_k` bit-for-bit
    /// across up to 64 sampled chunks spanning every `Kind` in `layout`.
    /// Public D2H: 4 B (`mismatch_cnt`). Secret D2H: 0.
    pub fn verify_gen_h_guard(
        view: &mut StreamView<'_, '_>,
        spec: OSpec,
        reg_seed: &RsSeed,
        h_ctx: &mut GenHCtx,
    ) -> Result<usize, Refusal> {
        let s = view.stream();
        let layout = view.layout();
        let chunks = pick_guard_chunks(layout, view.nz());
        if chunks.is_empty() {
            return Ok(0);
        }
        let row_len = 1u64 << (spec.log_n - spec.log_m);
        let cube_cols = (layout.n_cells() as u64) >> spec.log_m;
        let cpc = (layout.chunk_cells() as u64) >> spec.log_m;
        let n_groups = 1u32 << (spec.log_m - 3);
        let groups: Vec<u32> = if n_groups > 1 { vec![0, n_groups - 1] } else { vec![0] };
        let layout_rs = rs_layout(spec, 0)?;
        let mut d_rows8 = SecretDevBuf::<u64>::zeroed_on((8 * row_len) as usize, s)?;
        let mut d_mis = DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| dev_err("f17 d_mis", e))?;
        for &g in &groups {
            let src = h_ctx.source();
            gpu_rowstream::fill_group_dev(reg_seed, &layout_rs, &src, g, &mut d_rows8)
                .map_err(|e| rs_err("f17 fill_group_dev", e))?;
            for &c in &chunks {
                view.compute_h_chunk_for_guard(c)?;
                let col0 = (c as u64) * cpc;

                let rc = unsafe {
                    rgffi::zkml_reg_rg_cmp_h_chunk(
                        view.d_scratch().ptr(),
                        d_rows8.ptr(),
                        d_mis.ptr_mut() as *mut u32,
                        row_len,
                        cube_cols,
                        spec.log_m,
                        g,
                        col0,
                        cpc,
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_rg_cmp_h_chunk", rc)?;
            }
        }
        let mis = download_work_u32(&d_mis, s)?;
        if mis != 0 {
            return Err(refuse(
                NAME_WEIGHT_RANGE,
                format!("F-17 guard refused: GEN_H disagreed with wrange_stream on {mis} cells"),
            ));
        }
        Ok(chunks.len())
    }

    // -----------------------------------------------------------------------
    // StreamCommitter & EwNormCommitter wired to RowStream
    // -----------------------------------------------------------------------

    pub(crate) struct RangeRowStreamCommitter<'a> {
        plan: &'a RegPlan,
        rv: u8,
        reg_seed: &'a RsSeed,
        pub(crate) r_a_rs: Option<RowStream<'a>>,
        pub(crate) r_h_rs: Option<RowStream<'a>>,
        r_a_stats: CommitStats,
        r_h_stats: CommitStats,
        pub(crate) f17_checked: usize,
        pub(crate) peak_vram: u64,
    }

    impl<'a> RangeRowStreamCommitter<'a> {
        pub(crate) fn new(plan: &'a RegPlan, rv: u8, reg_seed: &'a RsSeed) -> Self {
            Self {
                plan,
                rv,
                reg_seed,
                r_a_rs: None,
                r_h_rs: None,
                r_a_stats: CommitStats::default(),
                r_h_stats: CommitStats::default(),
                f17_checked: 0,
                peak_vram: 0,
            }
        }
    }

    impl StreamCommitter for RangeRowStreamCommitter<'_> {
        fn commit_a(&mut self, view: &mut StreamView<'_, '_>) -> Result<Root, Refusal> {
            let spec = self.plan.a;
            let layout_rs = rs_layout(spec, self.rv)?;
            let mut ctx = GenACtx::new(
                view.layout(),
                spec,
                view.d_w(),
                view.nz_pos(),
                view.d_mu_cnt(),
                view.d_pad_a(),
                view.d_pad_mu(),
            )?;
            let src = ctx.source();
            let rs = RowStream::commit(self.reg_seed, layout_rs, &src)
                .map_err(|e| rs_err("commit R_A", e))?;
            let stats = rs.stats();
            let root = rs.root();
            self.peak_vram = self.peak_vram.max(stats.peak);
            self.r_a_stats = stats;
            self.r_a_rs = Some(rs);
            Ok(root)
        }

        fn commit_h(&mut self, view: &mut StreamView<'_, '_>, m_host: &[E3<Gl>]) -> Result<Root, Refusal> {
            let spec = self.plan.h;
            let s = view.stream();
            let (alpha, beta, beta2) = view
                .abc()
                .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "commit_h before alpha/beta"))?;
            let m_words = e3_slice_to_words(m_host);
            let d_mask_h = SecretDevBuf::<u64>::upload_on(&m_words, s)?;
            let mut d_err_h = DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| dev_err("gen_h err", e))?;
            let mut ctx = GenHCtx::new(
                view.layout(),
                spec,
                view.d_w(),
                view.nz_pos(),
                view.d_pad_h(),
                &d_mask_h,
                d_err_h.ptr_mut() as *mut u32,
                alpha,
                beta,
                beta2,
                view.h0(),
            )?;
            let layout_rs = rs_layout(spec, self.rv)?;
            let src = ctx.source();
            let rs = RowStream::commit(self.reg_seed, layout_rs, &src)
                .map_err(|e| rs_err("commit R_H", e))?;
            let stats = rs.stats();
            let err_bits = download_work_u32(&d_err_h, s)?;
            if (err_bits & 2) != 0 {
                return Err(zero_pole_refusal());
            }
            let expected_groups = (1u64 << (spec.log_m - 3)) << C2pParams::SETTLED.rate0();
            if stats.groups != expected_groups {
                return Err(refuse(NAME_WEIGHT_RANGE, "GEN_H group count mismatch"));
            }
            self.peak_vram = self.peak_vram.max(stats.peak);
            // F-17 replacing guard: check GEN_H against wrange_stream before marking visited.
            self.f17_checked = verify_gen_h_guard(view, spec, self.reg_seed, &mut ctx)?;
            view.mark_h_visited_verified();
            let root = rs.root();
            self.r_h_stats = stats;
            self.r_h_rs = Some(rs);
            Ok(root)
        }
    }

    pub(crate) struct NormRowStreamCommitter<'a> {
        pub(crate) plan: &'a RegPlan,
        pub(crate) rv: u8,
        pub(crate) reg_seed: &'a RsSeed,
        pub(crate) r_z_rs: Option<RowStream<'a>>,
        pub(crate) r_z_stats: CommitStats,
        pub(crate) peak_vram: u64,
    }

    impl EwNormCommitter for NormRowStreamCommitter<'_> {
        fn pcs_kind(&self) -> u8 {
            PCS_C2P_V6
        }

        fn commit_z(&mut self, view: &EwNormCommitView<'_>, _stream: Stream) -> Result<(u8, Root), Refusal> {
            let spec = self.plan.z;
            let layout_rs = rs_layout(spec, self.rv)?;
            let mut ctx = GenZCtx::new(
                view.layout,
                spec,
                view.d_z.ptr(),
                view.z_aligned,
                view.d_pad_z.ptr(),
                view.d_mask_block.ptr(),
            );
            let src = ctx.source();
            let rs = RowStream::commit(self.reg_seed, layout_rs, &src)
                .map_err(|e| rs_err("commit R_Z", e))?;
            let stats = rs.stats();
            let root = rs.root();
            self.peak_vram = self.peak_vram.max(stats.peak);
            self.r_z_stats = stats;
            self.r_z_rs = Some(rs);
            Ok((PCS_C2P_V6, root))
        }

        fn finish_opening(
            &mut self,
            _n: usize,
            _r: &[E3<Gl>],
            _bind: &[u8; 32],
            _proof: &NormProof<Gl>,
        ) -> Result<Vec<u8>, Refusal> {
            // Joint opening runs once after both arguments; norm proof carries no opening.
            Ok(Vec::new())
        }
    }

    // -----------------------------------------------------------------------
    // Q = 1 Joint Opening over 4 RowStream oracles + Mask 13 (T1..T11)
    // -----------------------------------------------------------------------

    /// One data oracle bundled with its committed `RowStream`, its `RsSeed`, and
    /// a repeatable generator producing its `Source` for T4, T5, T6, and T8 opens.
    pub struct OracleInput<'a> {
        pub spec: OSpec,
        pub rs: RowStream<'a>,
        pub seed: &'a RsSeed,
        pub fill_src: Box<dyn FnMut() -> Source<'a> + 'a>,
    }

    struct DenseTerm {
        f: SecretDevBuf<u64>,
        w: DevBuf<u64>,
        len: usize,
        stretch: usize,
        kappa: E3<Gl>,
    }

    struct SparseTerm {
        f: SecretDevBuf<u64>,
        cols: Vec<(u64, E3<Gl>)>,
        len: usize,
        stretch: usize,
        kappa: E3<Gl>,
    }

    struct DensePlan {
        row_coef: Vec<E3<Gl>>,
        blocks: Vec<(u64, Vec<E3<Gl>>, E3<Gl>)>, // (col_base, point_hi, coef)
    }

    struct SparsePlan {
        row_coef: Vec<E3<Gl>>,
        cols: Vec<(u64, E3<Gl>)>,
    }

    fn factor_oracle_claims(
        spec: OSpec,
        wcs: &[Claim<Gl3>],
        wcoefs: &[Gl3],
    ) -> Result<(Vec<DensePlan>, Vec<SparsePlan>), Refusal> {
        let log_m = spec.log_m as usize;
        let m = 1usize << log_m;
        let mut dense_groups: Vec<(Vec<E3<Gl>>, Vec<(u64, Vec<E3<Gl>>, E3<Gl>)>)> = Vec::new();
        let mut sparse_cols: BTreeMap<u64, Vec<E3<Gl>>> = BTreeMap::new();

        for (c, &g) in wcs.iter().zip(wcoefs.iter()) {
            let coef = gl3_to_e3(g);
            if coef.0 == [0, 0, 0] {
                continue;
            }
            let ls = c.slot.log_size as usize;
            if ls == 0 {
                let col = c.slot.offset >> log_m;
                let row = (c.slot.offset as usize) & (m - 1);
                let v = sparse_cols.entry(col).or_insert_with(|| vec![E3::<Gl>::ZERO; m]);
                v[row] = v[row] + coef;
            } else if ls >= log_m && (c.slot.offset & ((1u64 << ls) - 1)) == 0 {
                let pt: Vec<E3<Gl>> = c.point.iter().map(|&x| gl3_to_e3(x)).collect();
                let lo = pt[..log_m].to_vec();
                let hi = pt[log_m..].to_vec();
                let col_base = c.slot.offset >> log_m;
                if let Some((_, list)) = dense_groups.iter_mut().find(|(k, _)| *k == lo) {
                    list.push((col_base, hi, coef));
                } else {
                    dense_groups.push((lo, vec![(col_base, hi, coef)]));
                }
            } else {
                // General small subcube (ls < log_m): expand into 1-cell entries.
                let pt: Vec<E3<Gl>> = c.point.iter().map(|&x| gl3_to_e3(x)).collect();
                let eq = eq_table(&pt);
                for (u, &ev) in eq.iter().enumerate() {
                    let cell = c.slot.offset + u as u64;
                    let col = cell >> log_m;
                    let row = (cell as usize) & (m - 1);
                    let v = sparse_cols.entry(col).or_insert_with(|| vec![E3::<Gl>::ZERO; m]);
                    v[row] = v[row] + coef * ev;
                }
            }
        }

        let dense_plans: Vec<DensePlan> = dense_groups
            .into_iter()
            .map(|(lo, blocks)| DensePlan { row_coef: eq_table(&lo), blocks })
            .collect();

        // Group collinear sparse columns: R_H collapses to 1 group, R_Z to 2 groups!
        let mut sparse_plans: Vec<SparsePlan> = Vec::new();
        for (col, vec_m) in sparse_cols {
            let Some(j0) = vec_m.iter().position(|x| x.0 != [0, 0, 0]) else {
                continue;
            };
            let mut merged = false;
            for sp in &mut sparse_plans {
                if sp.row_coef[j0].0 == [0, 0, 0] {
                    continue;
                }
                let ratio = vec_m[j0] * sp.row_coef[j0].inv().unwrap();
                if sp.row_coef.iter().zip(vec_m.iter()).all(|(&a, &b)| a * ratio == b) {
                    sp.cols.push((col, ratio));
                    merged = true;
                    break;
                }
            }
            if !merged {
                sparse_plans.push(SparsePlan { row_coef: vec_m, cols: vec![(col, E3::<Gl>::ONE)] });
            }
        }
        Ok((dense_plans, sparse_plans))
    }

    fn collapse_coef8(v: &[E3<Gl>], g: u32) -> [u64; 24] {
        let mut out = [0u64; 24];
        let base = (g as usize) * 8;
        for loc in 0..8 {
            let e = v[base + loc];
            out[loc * 3] = e.0[0];
            out[loc * 3 + 1] = e.0[1];
            out[loc * 3 + 2] = e.0[2];
        }
        out
    }

    fn fold_dev_e3(
        src: &SecretDevBuf<u64>,
        len: usize,
        r: E3<Gl>,
        s: Stream,
    ) -> Result<SecretDevBuf<u64>, Refusal> {
        let half = len / 2;
        let mut dst = SecretDevBuf::<u64>::zeroed_on(half * 3, s)?;

        unsafe { c2p_gpu::e3_fold_one(src.ptr(), len, r.0, dst.mut_ptr()) }
            .map_err(|e| c2p_err("e3_fold_one(f)", e))?;
        Ok(dst)
    }

    fn fold_work_e3(src: &DevBuf<u64>, len: usize, r: E3<Gl>, s: Stream) -> Result<DevBuf<u64>, Refusal> {
        let half = len / 2;
        let mut dst = DevBuf::<u64>::zeroed_on(half * 3, Class::Work, s)
            .map_err(|e| dev_err("fold_work_e3", e))?;

        unsafe { c2p_gpu::e3_fold_one(src.ptr(), len, r.0, dst.ptr_mut()) }
            .map_err(|e| c2p_err("e3_fold_one(w)", e))?;
        Ok(dst)
    }

    fn eval_sparse_round(
        f: &SecretDevBuf<u64>,
        cols: &[(u64, E3<Gl>)],
        half: usize,
        d_out: &mut DevBuf<u64>,
        s: Stream,
    ) -> Result<[E3<Gl>; 3], Refusal> {
        let mut by_pair: BTreeMap<u64, (E3<Gl>, E3<Gl>)> = BTreeMap::new();
        for &(col, w) in cols {
            let entry = by_pair.entry(col >> 1).or_insert((E3::<Gl>::ZERO, E3::<Gl>::ZERO));
            if (col & 1) == 0 {
                entry.0 = entry.0 + w;
            } else {
                entry.1 = entry.1 + w;
            }
        }
        let items: Vec<(u64, E3<Gl>, E3<Gl>)> = by_pair
            .into_iter()
            .filter(|(_, (w0, w1))| w0.0 != [0, 0, 0] || w1.0 != [0, 0, 0])
            .map(|(p, (w0, w1))| (p, w0, w1))
            .collect();
        let mut tot = [E3::<Gl>::ZERO; 3];
        for chunk in items.chunks(8) {
            let mut pairs = [0u64; 8];
            let mut w0 = [0u64; 24];
            let mut w1 = [0u64; 24];
            for (k, &(p, a, b)) in chunk.iter().enumerate() {
                pairs[k] = p;
                w0[k * 3..k * 3 + 3].copy_from_slice(&a.0);
                w1[k * 3..k * 3 + 3].copy_from_slice(&b.0);
            }

            let rc = unsafe {
                rgffi::zkml_reg_rg_sparse_round(
                    f.ptr(),
                    d_out.ptr_mut(),
                    half as u64,
                    pairs.as_ptr(),
                    w0.as_ptr(),
                    w1.as_ptr(),
                    chunk.len() as u32,
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_rg_sparse_round", rc)?;
            let got = download_work_e3(d_out, s)?;
            for k in 0..3 {
                tot[k] = tot[k] + got[k];
            }
        }
        Ok(tot)
    }

    fn fold_sparse_cols(cols: &[(u64, E3<Gl>)], r: E3<Gl>) -> Vec<(u64, E3<Gl>)> {
        let mut by_pair: BTreeMap<u64, (E3<Gl>, E3<Gl>)> = BTreeMap::new();
        for &(col, w) in cols {
            let entry = by_pair.entry(col >> 1).or_insert((E3::<Gl>::ZERO, E3::<Gl>::ZERO));
            if (col & 1) == 0 {
                entry.0 = entry.0 + w;
            } else {
                entry.1 = entry.1 + w;
            }
        }
        by_pair
            .into_iter()
            .filter_map(|(p, (w0, w1))| {
                let nw = w0 + (w1 - w0) * r;
                (nw.0 != [0, 0, 0]).then_some((p, nw))
            })
            .collect()
    }

    /// Prover-side schedule guard (P2-4): invoke the verifier's own `schedule_reg`
    /// (identical predicate to `verify.rs:802-818`) before any T1 absorb.
    pub(crate) fn check_joint_schedule(
        plan: &RegPlan,
        refs: &[CommitmentRef],
        singles_v: &[Vec<VClaim>],
        lin_v: &[VLinClaim],
    ) -> Result<(), Refusal> {
        use zkml_reduction::fasr_next::c2p_verify::verify::{
            schedule_reg, Commitment as VCommitment, SETTLED as VSETTLED,
        };
        let cs_v: Vec<VCommitment> = refs
            .iter()
            .map(|r| VCommitment {
                root: r.root,
                log_n: r.shape.log_n,
                log_m: r.shape.log_m,
                layer: r.cfg.layer,
                oracle: r.cfg.oracle,
                mode: r.cfg.mode(),
            })
            .collect();
        schedule_reg(plan.reg_open(), &VSETTLED, &cs_v, singles_v, lin_v)
            .map(|_| ())
            .map_err(|e| refuse(NAME_C2P_OPENING, format!("schedule_reg: {e:?}")))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_joint_gpu<'a>(
        plan: &RegPlan,
        rv: u8,
        n_max: u32,
        stmt: u8,
        bind_range: &[u8; 32],
        bind_norm: &[u8; 32],
        range_claims: &[OpenClaim<Gl>],
        norm_claims: &[OpenClaim<Gl>],
        oracles: Vec<OracleInput<'a>>,
        c2p_seed: &GpuSeed,
    ) -> Result<(Vec<u8>, u64), Refusal> {
        let (out, peak, _rs_leaf_bytes) = open_joint_gpu_counted(
            plan,
            rv,
            n_max,
            stmt,
            bind_range,
            bind_norm,
            range_claims,
            norm_claims,
            oracles,
            c2p_seed,
        )?;
        Ok((out, peak))
    }

    #[allow(clippy::too_many_arguments)]
    fn open_joint_gpu_counted<'a>(
        plan: &RegPlan,
        rv: u8,
        n_max: u32,
        stmt: u8,
        bind_range: &[u8; 32],
        bind_norm: &[u8; 32],
        range_claims: &[OpenClaim<Gl>],
        norm_claims: &[OpenClaim<Gl>],
        mut oracles: Vec<OracleInput<'a>>,
        c2p_seed: &GpuSeed,
    ) -> Result<(Vec<u8>, u64, u64), Refusal> {
        let s = Stream::main();
        require_main(s, "open_joint_gpu")?;
        let specs = plan.open_specs();
        let n_data = specs.len() - 1;
        if oracles.len() != n_data {
            return Err(refuse(NAME_C2P_OPENING, "expected 4 data oracles for joint opening"));
        }
        for (o, sp) in oracles.iter().zip(&specs[..n_data]) {
            if o.spec != *sp {
                return Err(refuse(NAME_C2P_OPENING, "data oracle spec order mismatch"));
            }
        }
        let p = &C2pParams::SETTLED;
        let ell_max = specs[..n_data].iter().map(|sp| sp.log_n - sp.log_m).max().expect("4 oracles");
        let mask_spec = specs[n_data];
        if mask_spec.oracle != ORACLE_REG_MASK_JOINT || mask_spec.log_n != ell_max + 1 || mask_spec.log_m != 1 {
            return Err(refuse(NAME_C2P_OPENING, "unexpected mask spec in RegPlan"));
        }

        let mut peak_vram = vram_used_bytes();
        // 1. Commit Mask 13 on GPU and compute its 3 ZK mask claim values.
        let mask = GpuCommitment::commit_reg_mask_e(c2p_seed, ell_max, p)
            .map_err(|e| c2p_err("commit_reg_mask_e", e))?;
        let mask_root = mask.root();
        let zk_raw = mask.reg_mask_claims().map_err(|e| c2p_err("reg_mask_claims", e))?;
        let zk_vals: [E3<Gl>; 3] = [e3_of(zk_raw[0]), e3_of(zk_raw[1]), e3_of(zk_raw[2])];
        peak_vram = peak_vram.max(vram_used_bytes());

        // 2. Map claims identically to verifier `C2pJointOpening::verify_joint`.
        let (singles_v, lin_v) = plan.map_claims(range_claims, norm_claims)?;
        let mut singles: Vec<Vec<Claim<Gl3>>> = singles_v.iter().map(|v| v.iter().map(vclaim_in).collect()).collect();
        let lin: Vec<LinClaim<Gl3>> = lin_v.iter().map(vlin_in).collect();
        for (k, &coords) in ZK_POINT_COORDS.iter().enumerate() {
            let pt_e = e3_to_gl3(e3_of(coords));
            singles[n_data].push(Claim {
                slot: Subcube { offset: 0, log_size: mask_spec.log_n },
                point: vec![pt_e; mask_spec.log_n as usize],
                value: e3_to_gl3(zk_vals[k]),
            });
        }

        let mut refs: Vec<CommitmentRef> = Vec::with_capacity(specs.len());
        for o in &oracles {
            refs.push(CommitmentRef {
                root: o.rs.root(),
                shape: Shape { log_n: o.spec.log_n, log_m: o.spec.log_m },
                cfg: CommitCfg { layer: END_LAYER, oracle: o.spec.oracle, salted: true, zk: true, zk_e: true },
            });
        }
        refs.push(mask.public());

        // 3. Prover-side schedule guard (P2-4): run the verifier's own `schedule_reg`
        // (same predicate as `c2p_verify::verify::schedule_in`) BEFORE any T1 absorb.
        check_joint_schedule(plan, &refs, &singles_v, &lin_v)?;

        // 4. T1 (c2p/open) and T2 (c2p/claims), exact preamble parity.
        let bind = joint_bind(bind_range, bind_norm);
        let mut ch = reg_chain(&bind, rv, n_max, stmt);
        let _sched = c2p_params::schedule(ell_max, p).map_err(|e| refuse(NAME_C2P_OPENING, format!("{e:?}")))?;

        let mut open_buf = p.bytes();
        open_buf.extend_from_slice(&(refs.len() as u32).to_le_bytes());
        for r in &refs {
            open_buf.extend_from_slice(&r.root);
            for x in [r.shape.log_n, r.shape.log_m, r.cfg.layer, r.cfg.oracle] {
                open_buf.extend_from_slice(&x.to_le_bytes());
            }
            open_buf.push(r.cfg.mode());
        }
        ch.absorb(c2p_tags::OPEN, &open_buf);

        let lin_ord = pcs::lin_canonical_order(&lin);
        let mut claims_buf = Vec::new();
        let mut orders: Vec<Vec<usize>> = Vec::with_capacity(refs.len());
        for (i, cs) in singles.iter().enumerate() {
            if i == n_data {
                claims_buf.extend_from_slice(&(lin.len() as u32).to_le_bytes());
                for &j in &lin_ord {
                    claims_buf.extend_from_slice(&pcs::lin_claim_encoding(&lin[j]));
                }
            }
            let ord = canonical_single_order(cs);
            claims_buf.extend_from_slice(&(cs.len() as u32).to_le_bytes());
            for &idx in &ord {
                claims_buf.extend_from_slice(&single_claim_bytes(&cs[idx]));
            }
            orders.push(ord);
        }
        ch.absorb(c2p_tags::CLAIMS, &claims_buf);
        let gamma_gl3 = Gl3::challenge(&mut ch, c2p_tags::GAMMA);
        let gamma = gl3_to_e3(gamma_gl3);

        // 4. Gamma weights matching `pcs::preamble` verbatim.
        let total_claims: usize = singles.iter().map(Vec::len).sum::<usize>() + lin.len();
        let gp = gamma_powers(gamma, total_claims);
        let mut wcs: Vec<Vec<Claim<Gl3>>> = singles.clone();
        let mut wcoefs: Vec<Vec<Gl3>> = Vec::with_capacity(refs.len());
        let mut target = E3::<Gl>::ZERO;
        let mut g_idx = 0usize;

        for (i, (cs, ord)) in singles.iter().zip(&orders).enumerate() {
            if i == n_data {
                for &j in &lin_ord {
                    let c = &lin[j];
                    let gpg = gp[g_idx];
                    target = target + gpg * gl3_to_e3(c.value);
                    let gpg_gl3 = e3_to_gl3(gpg);
                    for t in &c.terms {
                        let x = refs.iter().position(|r| r.cfg.oracle == t.oracle).expect("checked");
                        wcs[x].push(Claim { slot: t.slot, point: t.point.clone(), value: Gl3::zero() });
                        wcoefs[x].push(gpg_gl3 * t.coef);
                    }
                    g_idx += 1;
                }
            }
            let mut cv = vec![Gl3::zero(); cs.len()];
            for &idx in ord {
                let gpg = gp[g_idx];
                cv[idx] = e3_to_gl3(gpg);
                target = target + gpg * gl3_to_e3(cs[idx].value);
                g_idx += 1;
            }
            wcoefs.push(cv);
        }

        let mut dense_terms: Vec<DenseTerm> = Vec::new();
        let mut sparse_terms: Vec<SparseTerm> = Vec::new();
        let mut d_rows8 = SecretDevBuf::<u64>::zeroed_on(8usize << ell_max, s)?;
        for x in 0..n_data {
            let sp = oracles[x].spec;
            let ell = sp.log_n - sp.log_m;
            let row_len = 1usize << ell;
            let stretch = (ell_max - ell) as usize;
            let (dp_list, sp_list) = factor_oracle_claims(sp, &wcs[x], &wcoefs[x])?;
            let mut f_dense: Vec<SecretDevBuf<u64>> = Vec::with_capacity(dp_list.len());
            for _ in &dp_list {
                f_dense.push(SecretDevBuf::<u64>::zeroed_on(row_len * 3, s)?);
            }
            let mut f_sparse: Vec<SecretDevBuf<u64>> = Vec::with_capacity(sp_list.len());
            for _ in &sp_list {
                f_sparse.push(SecretDevBuf::<u64>::zeroed_on(row_len * 3, s)?);
            }
            let layout_rs = oracles[x].rs.layout();
            let n_groups = 1u32 << (sp.log_m - 3);
            for grp in 0..n_groups {
                let src = (oracles[x].fill_src)();
                gpu_rowstream::fill_group_dev(oracles[x].seed, &layout_rs, &src, grp, &mut d_rows8)
                    .map_err(|e| rs_err("T4 fill_group_dev", e))?;
                for (di, dp) in dp_list.iter().enumerate() {
                    let c8 = collapse_coef8(&dp.row_coef, grp);

                    let rc = unsafe {
                        rgffi::zkml_reg_rg_rows8_collapse(
                            d_rows8.ptr(),
                            f_dense[di].mut_ptr(),
                            row_len as u64,
                            0,
                            row_len as u64,
                            0,
                            c8.as_ptr(),
                            s.raw(),
                        )
                    };
                    cuda_check("zkml_reg_rg_rows8_collapse(dense)", rc)?;
                }
                for (si, spp) in sp_list.iter().enumerate() {
                    let c8 = collapse_coef8(&spp.row_coef, grp);

                    let rc = unsafe {
                        rgffi::zkml_reg_rg_rows8_collapse(
                            d_rows8.ptr(),
                            f_sparse[si].mut_ptr(),
                            row_len as u64,
                            0,
                            row_len as u64,
                            0,
                            c8.as_ptr(),
                            s.raw(),
                        )
                    };
                    cuda_check("zkml_reg_rg_rows8_collapse(sparse)", rc)?;
                }
            }
            for (f_buf, dp) in f_dense.into_iter().zip(dp_list) {
                let mut w_buf = DevBuf::<u64>::zeroed_on(row_len * 3, Class::Work, s)
                    .map_err(|e| dev_err("alloc W_dense", e))?;
                for (col_base, pt_hi, coef) in dp.blocks {
                    let pt_u64: Vec<[u64; 3]> = pt_hi.iter().map(|e| e.0).collect();
                    let blk_len = 1usize << pt_u64.len();
                    if (col_base as usize) + blk_len > row_len {
                        return Err(refuse(NAME_C2P_OPENING, "dense W block out of range"));
                    }
                    // SAFETY: `[col_base .. col_base + blk_len)` lies inside `w_buf` and blocks are disjoint.
                    unsafe { c2p_gpu::e3_eq_table(&pt_u64, coef.0, w_buf.ptr_mut().add((col_base as usize) * 3)) }
                        .map_err(|e| c2p_err("e3_eq_table", e))?;
                }
                dense_terms.push(DenseTerm { f: f_buf, w: w_buf, len: row_len, stretch, kappa: E3::<Gl>::ONE });
            }
            for (f_buf, spp) in f_sparse.into_iter().zip(sp_list) {
                sparse_terms.push(SparseTerm {
                    f: f_buf,
                    cols: spp.cols,
                    len: row_len,
                    stretch,
                    kappa: E3::<Gl>::ONE,
                });
            }
        }

        drop(d_rows8);
        peak_vram = peak_vram.max(vram_used_bytes());

        // 6. T4 Reduction sum-check (`ell_max` rounds).
        let g3_mask = [
            gl3_to_e3(wcoefs[n_data][0]).0,
            gl3_to_e3(wcoefs[n_data][1]).0,
            gl3_to_e3(wcoefs[n_data][2]).0,
        ];
        let mut mask_tab = RegMaskTab::new(&mask, g3_mask).map_err(|e| c2p_err("RegMaskTab::new", e))?;
        let mut d_sparse_out = DevBuf::<u64>::zeroed_on(9, Class::Work, s)
            .map_err(|e| dev_err("d_sparse_out", e))?;
        peak_vram = peak_vram.max(vram_used_bytes());

        let mut wire_sc_reduce = Vec::with_capacity((ell_max as usize) * 3 * 24);
        let mut r_red: Vec<E3<Gl>> = Vec::with_capacity(ell_max as usize);
        let mut claim = target;

        for b in 0..(ell_max as usize) {
            let mut sm = [E3::<Gl>::ZERO; 3];
            let mr = mask_tab.round().map_err(|e| c2p_err("mask_tab.round", e))?;
            for k in 0..3 {
                sm[k] = sm[k] + e3_of(mr[k]);
            }
            for dt in &dense_terms {
                if b < dt.stretch {

                    let tot = e3_of(unsafe { c2p_gpu::e3_dot(dt.f.ptr(), dt.w.ptr(), dt.len) }
                        .map_err(|e| c2p_err("e3_dot", e))?);
                    let kt = dt.kappa * tot;
                    sm[0] = sm[0] + kt;
                    sm[2] = sm[2] - kt;
                } else {

                    let rp = unsafe { c2p_gpu::e3_round_poly(dt.f.ptr(), dt.w.ptr(), dt.len) }
                        .map_err(|e| c2p_err("e3_round_poly", e))?;
                    for k in 0..3 {
                        sm[k] = sm[k] + dt.kappa * e3_of(rp[k]);
                    }
                }
            }
            for st in &sparse_terms {
                if b < st.stretch {
                    let rp = eval_sparse_round(&st.f, &st.cols, st.len / 2, &mut d_sparse_out, s)?;
                    let tot = rp[0] + rp[1];
                    let kt = st.kappa * tot;
                    sm[0] = sm[0] + kt;
                    sm[2] = sm[2] - kt;
                } else {
                    let rp = eval_sparse_round(&st.f, &st.cols, st.len / 2, &mut d_sparse_out, s)?;
                    for k in 0..3 {
                        sm[k] = sm[k] + st.kappa * rp[k];
                    }
                }
            }
            if sm[0] + sm[1] != claim {
                return Err(refuse(
                    NAME_C2P_OPENING,
                    format!("joint opening T4 reduction self-check failed at round {b}"),
                ));
            }
            let sb = e3_bytes(&sm);
            ch.absorb(c2p_tags::RED_ROUND, &sb);
            wire_sc_reduce.extend_from_slice(&sb);
            let r = gl3_to_e3(Gl3::challenge(&mut ch, c2p_tags::RED_CH));
            claim = interp3(&sm, r);
            r_red.push(r);

            mask_tab.fold(r.0, b + 1 < ell_max as usize).map_err(|e| c2p_err("mask_tab.fold", e))?;
            for dt in &mut dense_terms {
                if b < dt.stretch {
                    dt.kappa = dt.kappa * (E3::<Gl>::ONE - r);
                } else {
                    dt.f = fold_dev_e3(&dt.f, dt.len, r, s)?;
                    dt.w = fold_work_e3(&dt.w, dt.len, r, s)?;
                    dt.len /= 2;
                }
            }
            for st in &mut sparse_terms {
                if b < st.stretch {
                    st.kappa = st.kappa * (E3::<Gl>::ONE - r);
                } else {
                    st.f = fold_dev_e3(&st.f, st.len, r, s)?;
                    st.cols = fold_sparse_cols(&st.cols, r);
                    st.len /= 2;
                }
            }
        }
        // Release all T4 reduction tables immediately!
        drop((dense_terms, sparse_terms, d_sparse_out));

        let mut d_rows8 = SecretDevBuf::<u64>::zeroed_on(8usize << ell_max, s)?;
        let mut d_eq_r = DevBuf::<u64>::zeroed_on((1usize << ell_max) * 3, Class::Work, s)
            .map_err(|e| dev_err("d_eq_r", e))?;
        let r_red_u64: Vec<[u64; 3]> = r_red.iter().map(|e| e.0).collect();
        let mut cur_eq_stretch: Option<usize> = None;
        let mut d_rv_part = SecretDevBuf::<u64>::zeroed_on((ROWVAL_BLOCKS as usize) * 8 * 3, s)?;
        let mut d_rv_out = DevBuf::<u64>::zeroed_on(8 * 3, Class::Work, s).map_err(|e| dev_err("d_rv_out", e))?;
        let mut row_vals: Vec<E3<Gl>> = Vec::new();
        for o in &mut oracles {
            let sp = o.spec;
            let ell = sp.log_n - sp.log_m;
            let row_len = 1usize << ell;
            let stretch = (ell_max - ell) as usize;
            if cur_eq_stretch != Some(stretch) {

                unsafe { c2p_gpu::e3_eq_table(&r_red_u64[stretch..], E3::<Gl>::ONE.0, d_eq_r.ptr_mut()) }
                    .map_err(|e| c2p_err("e3_eq_table(r_red)", e))?;
                cur_eq_stretch = Some(stretch);
            }
            let layout_rs = o.rs.layout();
            let n_groups = 1u32 << (sp.log_m - 3);
            for grp in 0..n_groups {
                let src = (o.fill_src)();
                gpu_rowstream::fill_group_dev(o.seed, &layout_rs, &src, grp, &mut d_rows8)
                    .map_err(|e| rs_err("T5 fill_group_dev", e))?;

                let rc = unsafe {
                    rgffi::zkml_reg_rg_rows8_rowvals(
                        d_rows8.ptr(),
                        d_eq_r.ptr(),
                        d_rv_part.mut_ptr(),
                        d_rv_out.ptr_mut(),
                        row_len as u64,
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_rg_rows8_rowvals", rc)?;
                let rv8 = download_work_e3(&d_rv_out, s)?;
                row_vals.extend_from_slice(&rv8);
            }
        }
        let m_rv = mask_tab.host_rowvals().map_err(|e| c2p_err("mask_tab.host_rowvals", e))?;
        row_vals.push(e3_of(m_rv[0]));
        row_vals.push(e3_of(m_rv[1]));
        drop((mask_tab, d_eq_r, d_rv_part, d_rv_out));

        let wire_row_vals = e3_bytes(&row_vals);
        ch.absorb(c2p_tags::ROW_VALS, &wire_row_vals);
        let alpha = gl3_to_e3(Gl3::challenge(&mut ch, c2p_tags::ALPHA));

        // 8. T6 build h = sum_k alpha^k * row_k(x << stretch) on device.
        let m_tot = row_vals.len();
        let ap = gamma_powers(alpha, m_tot);
        let mut d_h = SecretDevBuf::<u64>::zeroed_on((1usize << ell_max) * 3, s)?;
        let mut k_off = 0usize;
        for o in &mut oracles {
            let sp = o.spec;
            let ell = sp.log_n - sp.log_m;
            let row_len = 1usize << ell;
            let stretch = ell_max - ell;
            let layout_rs = o.rs.layout();
            let n_groups = 1u32 << (sp.log_m - 3);
            for grp in 0..n_groups {
                let src = (o.fill_src)();
                gpu_rowstream::fill_group_dev(o.seed, &layout_rs, &src, grp, &mut d_rows8)
                    .map_err(|e| rs_err("T6 fill_group_dev", e))?;
                let mut c8 = [0u64; 24];
                for loc in 0..8 {
                    c8[loc * 3..loc * 3 + 3].copy_from_slice(&ap[k_off + loc].0);
                }

                let rc = unsafe {
                    rgffi::zkml_reg_rg_rows8_collapse(
                        d_rows8.ptr(),
                        d_h.mut_ptr(),
                        row_len as u64,
                        0,
                        row_len as u64,
                        stretch,
                        c8.as_ptr(),
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_rg_rows8_collapse(h)", rc)?;
                k_off += 8;
            }
        }
        drop(d_rows8);

        unsafe { mask.reg_mask_hbuild([ap[k_off].0, ap[k_off + 1].0], 0, d_h.mut_ptr()) }
            .map_err(|e| c2p_err("reg_mask_hbuild", e))?;
        peak_vram = peak_vram.max(vram_used_bytes());

        let mut tail = unsafe {
            RegTailRun::begin::<Gl3, _>(c2p_seed, p, ell_max, END_LAYER, true, d_h.ptr(), &r_red_u64, &mut ch)
        }
        .map_err(|e| c2p_err("RegTailRun::begin", e))?;
        drop(d_h);
        let q0 = tail.q0().to_vec();
        let mut rs_open_leaf_bytes = 0u64;
        for mut o in oracles {
            let stretch = ell_max - (o.spec.log_n - o.spec.log_m);
            let mut u: Vec<u64> = q0.iter().map(|&q| q >> stretch).collect();
            u.sort_unstable();
            u.dedup();
            let src = (o.fill_src)();
            let raw = o.rs.open_raw(&src, &u).map_err(|e| rs_err("RowStream::open_raw", e))?;
            rs_open_leaf_bytes += raw.len() as u64;
            tail.push_base_raw(stretch, &raw).map_err(|e| c2p_err("push_base_raw", e))?;
            peak_vram = peak_vram.max(vram_used_bytes());
            drop(o.rs);
        }
        tail.push_base_gcommit(&mask, 0).map_err(|e| c2p_err("push_base_gcommit(mask)", e))?;
        drop(mask);
        let tail_wire = tail.finish::<Gl3, _>(&mut ch).map_err(|e| c2p_err("RegTailRun::finish", e))?;
        peak_vram = peak_vram.max(vram_used_bytes());

        // 10. Assemble registration opening wire: mask_root (32 B) || items 0..8.
        let mut out = Vec::with_capacity(
            32 + 3 * 24 + wire_sc_reduce.len() + wire_row_vals.len() + tail_wire.len(),
        );
        out.extend_from_slice(&mask_root);
        out.extend_from_slice(&e3_bytes(&zk_vals));
        out.extend_from_slice(&wire_sc_reduce);
        out.extend_from_slice(&wire_row_vals);
        out.extend_from_slice(&tail_wire);
        Ok((out, peak_vram, rs_open_leaf_bytes))
    }

    // -----------------------------------------------------------------------
    // Full end-to-end GPU Registration Prover for real Llama 3.2 1B (`0xF6`)
    // -----------------------------------------------------------------------

    #[derive(Clone, Debug, Default)]
    pub struct RegGpuStats {
        pub total_ms: u64,
        pub upload_ms: u64,
        pub commit_rr_ms: u64,
        pub wrange_ms: u64,
        pub ew_norm_ms: u64,
        pub joint_open_ms: u64,
        pub peak_vram_bytes: u64,
        pub f17_chunks_checked: usize,
        pub rs_d2h_counts: (u64, u64, u64),
        pub rs_open_leaf_bytes: u64,
        pub rs_scrub_stats: (u64, u64, u64),
        pub proof_bytes: usize,
        pub opening_bytes: usize,
    }

    fn real_shape_v6() -> (ShapeV6, u32, RopeV6) {
        (
            ShapeV6 {
                n_model_vars: 11,
                n_ff_vars: 13,
                n_dim_vars: 6,
                n_q_heads: 32,
                n_kv_heads: 8,
                n_vocab_vars: 17,
            },
            16,
            // the statement's RopeStatement: q_base 0, Bf16Cr table (code 3)
            RopeV6 {
                n_dim_vars: 6,
                q_base: 0,
                theta_base: 500_000.0,
                llama3_scaling: Some((32.0, 1.0, 4.0, 8192)),
                table_format: 3,
            },
        )
    }

    /// Scrub-on-drop 32 B seed buffer for `k_R` oracle seed copies (P2-3, DEC-66).
    /// Zeroes all 32 bytes via volatile writes on normal drop, early `Err`, and panic unwind.
    pub struct ScrubSeed([u8; 32]);

    impl ScrubSeed {
        pub fn new(bytes: &[u8; 32]) -> Self {
            Self(*bytes)
        }

        pub fn as_array(&self) -> &[u8; 32] {
            &self.0
        }

        pub fn as_mut_array(&mut self) -> &mut [u8; 32] {
            &mut self.0
        }
    }

    impl Drop for ScrubSeed {
        fn drop(&mut self) {
            zkml_reduction::wipe::scrub_bytes(&mut self.0);
        }
    }

    /// RAII scrub guard wrapping `&mut [u8; 32]` so every early return or panic unwind
    /// inside `prove_registration_gpu` volatile-zeroes the caller's seed bytes (P2-3).
    struct MutSeedGuard<'a>(&'a mut [u8; 32]);

    impl Drop for MutSeedGuard<'_> {
        fn drop(&mut self) {
            zkml_reduction::wipe::scrub_bytes(self.0);
        }
    }

    /// Build a complete `0xF6` `RegistrationV6` artefact on GPU for `layout`
    /// (`Layout::llama32_1b()`), using `k_R` (32 B model key, volatile-scrubbed
    /// on EVERY exit including early refusal and panic unwind) for `R_R` (oracle 5,
    /// leaf domain `rv`) and fresh OS seeds for `R_A`, `R_H`, `R_Z`, `Mask 13`, and tail salts.
    ///
    /// Zero Secret D2H. Shared `d_w` + `d_pad_a` handoff to `gpu_ew_norm`.
    /// Never writes any file; caller verifies with same-tree `WrangeVerifier`!
    #[allow(clippy::too_many_arguments)]
    pub fn prove_registration_gpu<W: WeightChunks>(
        layout: &Layout,
        weights: &mut W,
        k_r_bytes: &mut [u8; 32],
        pad_src: &mut dyn GpuPadSource,
        rv: u8,
        n_max: u32,
        stmt: u8,
        caps_override: Option<EwCaps>,
    ) -> Result<(RegistrationV6, Vec<u8>, Root, RegGpuStats), Refusal> {
        prove_registration_gpu_in(layout, weights, k_r_bytes, pad_src, rv, n_max, stmt, caps_override, None)
    }

    /// Test-only entry into the exact `prove_registration_gpu` pipeline for toy layouts
    /// (`P2-3` over-cap/unwind scrub test and `P2-6` 2-weight-set T-SC1 + D2H leak control).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prove_registration_gpu_toy<W: WeightChunks>(
        layout: &Layout,
        plan: RegPlan,
        weights: &mut W,
        k_r_bytes: &mut [u8; 32],
        pad_src: &mut dyn GpuPadSource,
        rv: u8,
        n_max: u32,
        stmt: u8,
        caps_override: Option<EwCaps>,
    ) -> Result<(RegistrationV6, Vec<u8>, Root, RegGpuStats), Refusal> {
        prove_registration_gpu_in(layout, weights, k_r_bytes, pad_src, rv, n_max, stmt, caps_override, Some(plan))
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_registration_gpu_in<W: WeightChunks>(
        layout: &Layout,
        weights: &mut W,
        k_r_bytes: &mut [u8; 32],
        pad_src: &mut dyn GpuPadSource,
        rv: u8,
        n_max: u32,
        stmt: u8,
        caps_override: Option<EwCaps>,
        toy_plan: Option<RegPlan>,
    ) -> Result<(RegistrationV6, Vec<u8>, Root, RegGpuStats), Refusal> {
        // Arm scrub guard BEFORE any fallible check (upload, caps, plan, stream) so
        // early refusal or panic unwind can never leave k_R bytes in host RAM (P2-3).
        let mut k_r_guard = MutSeedGuard(k_r_bytes);
        let t_all = Instant::now();
        let s = Stream::main();
        require_main(s, "prove_registration_gpu")?;
        let caps = match caps_override {
            Some(c) => c,
            None => ew::statement_caps(stmt).ok_or_else(|| Refusal {
                name: ew::NAME_EW_CAP,
                site: "prove_registration_gpu",
                detail: format!("statement byte {stmt:#04x} has no E(W) constants"),
            })?,
        };
        let toy = toy_plan.is_some();
        let plan = match toy_plan {
            Some(p) => p,
            None => RegPlan::new(layout, false)?,
        };
        let hdr = reg14_header(rv, LP_V6, n_max);
        let mut peak_vram = vram_used_bytes();

        // 1. Upload compact i32 weights once into Class::Secret `d_w`.
        let t0 = Instant::now();
        let (d_w, nz, nz_pos, zcnt) = upload_compact_weights(layout, weights, s)?;
        let upload_ms = t0.elapsed().as_millis() as u64;
        peak_vram = peak_vram.max(vram_used_bytes());

        // 2. E(W) column-cap pre-check on device BEFORE `R_R` exists (constant flow).
        check_caps_wrange_device(layout, &caps, &d_w, &nz_pos)?;

        // 3. Commit `R_R` under `ModelSeed` (`k_R`, oracle 5) on real layout, or fresh seed
        // on toy layout (oracle 10; `k_r_guard` still scrubs `k_r_bytes` immediately).
        let t1 = Instant::now();
        let k_r = if toy {
            zkml_reduction::wipe::scrub_bytes(k_r_guard.0);
            RsSeed::fresh().map_err(|e| rs_err("RsSeed::fresh(toy)", e))?
        } else {
            RsSeed::from_model_key(k_r_guard.0).map_err(|e| rs_err("RsSeed::from_model_key", e))?
        };
        drop(k_r_guard);
        let mut xr_runs = build_xr_runs(layout, &nz_pos, plan.r.log_m)?;
        let r_layout_rs = rs_layout(plan.r, rv)?;
        let (r_r_rs, d_pad_x, _d_pad_x_toy_base) = if toy {
            // Toy (22, 3): pad_start sits inside [0, 2^19), below oracle 10's engine pad slot.
            // Derive base-field pads on device from `k_r`, lift via `rg_lift_base_to_e3_k`, and
            // attach as a `Run::cells` so `R_R` carries the exact same pad cells.
            let pad_len = layout.n_cells() - layout.pad_start();
            let mut d_base = SecretDevBuf::<u64>::zeroed_on(pad_len, s)?;
            gpu_rowstream::pad_linear_dev(&k_r, END_LAYER, plan.r.oracle, 0, &mut d_base)
                .map_err(|e| rs_err("toy pad_linear_dev", e))?;
            let mut d_e3 = SecretDevBuf::<u64>::zeroed_on(pad_len * 3, s)?;
            let rc = unsafe { rgffi::zkml_reg_rg_lift_base_to_e3(d_base.ptr(), d_e3.mut_ptr(), pad_len, s.raw()) };
            cuda_check("zkml_reg_rg_lift_base_to_e3(toy)", rc)?;
            let pad_col0 = (layout.pad_start() as u64) >> plan.r.log_m;
            let pad_ncols = (pad_len as u64) >> plan.r.log_m;
            xr_runs.push(Run::cells(pad_col0, pad_ncols, 0));
            let r_src = unsafe { Source::both(d_w.ptr() as *const i32, d_base.ptr(), &xr_runs) };
            let rs = RowStream::commit(&k_r, r_layout_rs, &r_src).map_err(|e| rs_err("commit R_R(toy)", e))?;
            (rs, d_e3, Some(d_base))
        } else {
            // SAFETY: `d_w` and `xr_runs` live for the duration of `commit`.
            let r_src = unsafe { Source::weights(d_w.ptr() as *const i32, &xr_runs) };
            let rs = RowStream::commit(&k_r, r_layout_rs, &r_src).map_err(|e| rs_err("commit R_R", e))?;
            // 4. Single pad source for `x_r`: derive `d_pad_x` directly from `k_R` on device.
            let d_e3 = build_xr_pad_dev(layout, &k_r, plan.r.oracle, s)?;
            (rs, d_e3, None)
        };
        let rr_stats = r_r_rs.stats();
        let r_r = r_r_rs.root();
        let commit_rr_ms = t1.elapsed().as_millis() as u64;
        peak_vram = peak_vram.max(rr_stats.peak).max(vram_used_bytes());

        // 5. Fresh OS seeds for `R_A`, `R_H`, `R_Z` (`RowStream`) and `Mask 13` + tail (`c2p_gpu`).
        let reg_seed = RsSeed::fresh().map_err(|e| rs_err("RsSeed::fresh", e))?;
        let c2p_seed = GpuSeed::fresh().map_err(|e| c2p_err("GpuSeed::fresh", e))?;

        // 6. R-WRANGE streamed GPU prover (`prove_stream_resident`) committing `R_A` & `R_H`.
        let t2 = Instant::now();
        let mut ts_range = Transcript::new_hdr(FS_RANGE_DOMAIN, &layout.digest(), Some(&hdr));
        let mut rc = RangeRowStreamCommitter::new(&plan, rv, &reg_seed);
        let sopts = StreamOpts { r_mat: None, base_pads: true, sw: Default::default() };
        let (mut wr_proof, _wr_stats, state) = prove_stream_resident(
            layout,
            ResidentWeights { d_w, nz, nz_pos, zcnt, d_pad_x },
            &r_r,
            pad_src,
            &mut ts_range,
            &mut rc,
            &sopts,
        )?;
        let wrange_ms = t2.elapsed().as_millis() as u64;
        peak_vram = peak_vram.max(rc.peak_vram).max(vram_used_bytes());
        let bind_range = state
            .bind
            .ok_or_else(|| refuse(NAME_C2P_OPENING, "range transcript missing state_digest"))?;
        let r_a_rs = rc.r_a_rs.take().ok_or_else(|| refuse(NAME_C2P_OPENING, "missing R_A handle"))?;
        let r_h_rs = rc.r_h_rs.take().ok_or_else(|| refuse(NAME_C2P_OPENING, "missing R_H handle"))?;

        // 7. EW-N GPU prover sharing `&state.d_w` and `&state.d_pad_a` (zero copy, P1-2!).
        let t3 = Instant::now();
        let mut nc = NormRowStreamCommitter {
            plan: &plan,
            rv,
            reg_seed: &reg_seed,
            r_z_rs: None,
            r_z_stats: CommitStats::default(),
            peak_vram: 0,
        };
        struct EwPadWrap<'a>(&'a mut dyn GpuPadSource);
        impl crate::gpu_ew_norm::EwPadSource for EwPadWrap<'_> {
            fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String> {
                self.0.words(n)
            }
        }
        let mut ew_pad = EwPadWrap(pad_src);
        let nopts = EwNormOpts { r_mat: None, hdr: Some(hdr), test: Default::default() };
        let (ew_out, ew_state): (_, EwNormDeviceState) = prove_ew_norm_shared_wrange(
            layout,
            &caps,
            &state.d_w,
            &state.nz_pos,
            &state.d_pad_a,
            &r_r,
            &wr_proof.r_a,
            &mut ew_pad,
            &mut nc,
            &nopts,
            s,
        )?;
        let ew_norm_ms = t3.elapsed().as_millis() as u64;
        peak_vram = peak_vram.max(nc.peak_vram).max(vram_used_bytes());
        let r_z_rs = nc.r_z_rs.take().ok_or_else(|| refuse(NAME_C2P_OPENING, "missing R_Z handle"))?;

        // 8. Joint opening (`Q = 1`) over `[R_R, R_A, R_H, R_Z, Mask 13]`.
        let t4 = Instant::now();
        let range_claims = wrange::open_claims(layout.n_vars as usize, &state.r_w, state.beta, &wr_proof);
        let norm_claims = ew::norm_claims(layout.n_vars as usize, &ew_out.r, &ew_out.proof);

        let mut gen_a = Box::new(GenACtx::new(
            layout,
            plan.a,
            &state.d_w,
            &state.nz_pos,
            &state.d_mu_cnt,
            &state.d_pad_a,
            &state.d_pad_mu,
        )?);
        let mut d_err_h_open = DevBuf::<u32>::zeroed_on(1, Class::Work, s)
            .map_err(|e| dev_err("open gen_h err", e))?;
        let mut gen_h = Box::new(GenHCtx::new(
            layout,
            plan.h,
            &state.d_w,
            &state.nz_pos,
            &state.d_pad_h,
            &state.d_mask_h,
            d_err_h_open.ptr_mut() as *mut u32,
            state.alpha,
            state.beta,
            state.beta2,
            state.h0,
        )?);
        let mut gen_z = Box::new(GenZCtx::new(
            layout,
            plan.z,
            ew_state.d_z.ptr(),
            ew_state.z_aligned,
            ew_state.d_pad_z.ptr(),
            ew_state.d_mask_block.ptr(),
        ));

        let d_w_ptr = state.d_w.ptr() as *const i32;
        let d_toy_pad_ptr = _d_pad_x_toy_base.as_ref().map(|b| b.ptr()).unwrap_or(std::ptr::null());
        let gen_a_ptr = &mut *gen_a as *mut GenACtx;
        let gen_h_ptr = &mut *gen_h as *mut GenHCtx;
        let gen_z_ptr = &mut *gen_z as *mut GenZCtx;
        let xr_runs_ref = &xr_runs;

        let mut oracles: Vec<OracleInput<'_>> = Vec::with_capacity(4);
        let o_r = OracleInput {
            spec: plan.r,
            rs: r_r_rs,
            seed: &k_r,
            fill_src: Box::new(move || unsafe {
                if !d_toy_pad_ptr.is_null() {
                    Source::both(d_w_ptr, d_toy_pad_ptr, xr_runs_ref)
                } else {
                    Source::weights(d_w_ptr, xr_runs_ref)
                }
            }),
        };
        let o_a = OracleInput {
            spec: plan.a,
            rs: r_a_rs,
            seed: &reg_seed,
            fill_src: Box::new(move || unsafe { Source::callback(gen_a_fill, gen_a_ptr as *mut c_void) }),
        };
        let o_h = OracleInput {
            spec: plan.h,
            rs: r_h_rs,
            seed: &reg_seed,
            fill_src: Box::new(move || unsafe { Source::callback(gen_h_fill, gen_h_ptr as *mut c_void) }),
        };
        let o_z = OracleInput {
            spec: plan.z,
            rs: r_z_rs,
            seed: &reg_seed,
            fill_src: Box::new(move || unsafe { Source::callback(gen_z_fill, gen_z_ptr as *mut c_void) }),
        };
        if toy {
            oracles.extend([o_a, o_h, o_r, o_z]);
        } else {
            oracles.extend([o_r, o_a, o_h, o_z]);
        }

        let (opening, open_peak, rs_open_leaf_bytes) = open_joint_gpu_counted(
            &plan,
            rv,
            n_max,
            stmt,
            &bind_range,
            &ew_out.bind,
            &range_claims,
            &norm_claims,
            oracles,
            &c2p_seed,
        )?;
        let joint_open_ms = t4.elapsed().as_millis() as u64;
        peak_vram = peak_vram.max(open_peak);
        let err_open = download_work_u32(&d_err_h_open, s)?;
        if (err_open & 2) != 0 {
            return Err(zero_pole_refusal());
        }
        // Keep boxed contexts + device states alive strictly through `open_joint_gpu`, then scrub!
        drop((gen_a, gen_h, gen_z, ew_state, state, _d_pad_x_toy_base));

        let opening_bytes = opening.len();
        wr_proof.opening = opening;
        let section = EwSection { caps, argument: Some((r_r, ew_out.bytes)) };
        let mut body = wr_proof.to_bytes();
        body.extend_from_slice(&section.to_bytes());
        let (shape, n_layers, rope) = real_shape_v6();
        let reg = RegistrationV6 {
            shape,
            n_layers,
            rope,
            r_r,
            rv,
            lp: LP_V6,
            n_max,
            range_proof: Some(RangeProofV6 { absorbed_root: r_r, body }),
        };
        let bytes = reg.to_bytes();
        let stats = RegGpuStats {
            total_ms: t_all.elapsed().as_millis() as u64,
            upload_ms,
            commit_rr_ms,
            wrange_ms,
            ew_norm_ms,
            joint_open_ms,
            peak_vram_bytes: peak_vram,
            f17_chunks_checked: rc.f17_checked,
            rs_d2h_counts: gpu_rowstream::d2h_counts(),
            rs_open_leaf_bytes,
            rs_scrub_stats: gpu_rowstream::scrub_stats(),
            proof_bytes: bytes.len(),
            opening_bytes,
        };
        Ok((reg, bytes, r_r, stats))
    }
}
