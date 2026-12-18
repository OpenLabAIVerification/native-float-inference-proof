//! C2' prover on the GPU (`cuda/c2p`, lane B1): commit of a base commitment
//! and 1 batched opening of a layer's commitments with 1 shared tail (spec
//! v1.3.2 10.5-10.7), byte-equal to the CPU reference
//! `zkml_reduction::fasr_next::c2p::pcs` for the same seed and transcript.
//!
//! * The Fiat-Shamir chain stays on the host: the device driver calls back
//!   into the caller's [`FsChain`] for every absorb, challenge and index, in
//!   the T1-T11 order (the device transcript is cut, Z101 (4)).
//! * Salts, H1 pads and ZK mask cells come from a per-proof seed that lives
//!   on the device only ([`GpuSeed`]); never from the transcript.
//! * Cells go in cell order (the prover's column slots); the device builds
//!   the rows, so there is no host transpose.
//! * Hiding modes follow `CommitCfg`: mode 3 (`zk`) and mode 7 (`zk` and
//!   `zk_e`: 2,048 pads per data row, the E-cell mask of
//!   [`GpuCommitment::commit_zk_mask_e`]); mode 3 stays the mode in force
//!   (spec 10.21 rule 2). The floors and the K = 1 refusal are C3's.
//! * OOD must be 0 (the settled point); other `Params` only in tests.
//! * Commitments go in ascending `oracle` order (spec 10.7 T1); others refused.
//! * 1 host thread at a time: the library has lazy globals and test knobs.
//! * Secret device buffers (rows, pads, mask, codewords, tables) are zeroed
//!   at free and when an error unwinds (R-SC3); the seed is zeroed at drop.
//! * The given-seed constructor and the device-upload helper exist only with
//!   the `c2p_test_seed` feature (byte gates); a proof build never has it.

use std::ffi::{c_void, CStr};
use std::marker::PhantomData;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{tags, Claim, CommitCfg, CommitmentRef, Shape};
use zkml_reduction::fasr_next::field::{canon, ChallengeField};
use zkml_reduction::fasr_next::fs::{FsChain, Tag};
use zkml_reduction::goldilocks::Goldilocks as Base;

// `commit_slots` reads `Base` slices as raw words (arkworks Montgomery form).
const _: () = assert!(std::mem::size_of::<Base>() == 8 && std::mem::align_of::<Base>() == 8);

/// 1 run of cells for [`GpuCommitment::commit_slots`]: `cells` start at cell
/// `offset`.
pub struct Slot<'a> {
    pub offset: u64,
    pub cells: &'a [Base],
}

#[repr(C)]
struct ClaimC {
    x: u32,
    log_size: u32,
    offset: u64,
    point: *const u64,
    npoint: u64,
    value: [u64; 3],
}

#[repr(C)]
struct LinTermC {
    x: u32,
    log_size: u32,
    offset: u64,
    point: *const u64,
    npoint: u64,
    coef: [u64; 3],
}

#[repr(C)]
struct LinClaimC {
    terms: *const LinTermC,
    nterms: u64,
    value: [u64; 3],
}

/// Label field of the proof-end opening `O_end` (spec v1.4.3 11.4 (d)):
/// opening index 1 in bits 16-31, layer field 0. Commit oracles 5 (model)
/// and 6 (boundary) with `CommitCfg.layer = END_LAYER`; the mask is oracle 7.
pub const END_LAYER: u32 = 0x0001_0000;

/// A term of a linear claim of `O_end` (spec 11.6 (b)) on commitment `x`.
#[derive(Clone, Debug)]
pub struct LinTerm<E> {
    pub x: usize,
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<E>,
    pub coef: E,
}

/// `sum_terms coef * MLE(slot)(point) = value`: at least 2 terms, none on
/// the mask, no repeated (oracle, slot, point).
#[derive(Clone, Debug)]
pub struct LinClaim<E> {
    pub terms: Vec<LinTerm<E>>,
    pub value: E,
}

/// The registered proof-end layout `PE(1, 4096, 16)` (spec v1.4.3 11.4 (a)-(c)).
pub mod pe {
    /// 1 slot of oracle 5 or 6: cells `[offset, offset + 2^log_size)`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PeSlot {
        pub oracle: u32,
        pub name: String,
        pub offset: u64,
        pub log_size: u32,
    }
    /// `(log_n, log_m)` of oracles 5, 6 and the mode-7 mask 7 (in E cells).
    pub const MODEL: (u32, u32) = (31, 6);
    pub const BOUNDARY: (u32, u32) = (24, 3);
    pub const MASK: (u32, u32) = (26, 1);
    pub const LAYERS: u32 = 16;
    /// First cell of the mode-7 pad slot (2,048 pads per row).
    pub fn pad_start(oracle: u32, (log_n, log_m): (u32, u32)) -> u64 {
        (1u64 << log_n) - ((zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(oracle) as u64) << log_m)
    }
    /// Every slot of oracles 5 and 6 in ascending offset.
    pub fn slots() -> Vec<PeSlot> {
        slots_at(0xF4)
    }

    pub fn slots_at(stmt: u8) -> Vec<PeSlot> {
        use zkml_reduction::fasr_next::c2p::oend;
        let v7 = zkml_verifier::fasr_next::is_v7zk(stmt);
        let (rm_off, rm_log) = oend::rowscale_mult_at(stmt);
        let mut v = Vec::new();
        let mut put = |oracle: u32, name: String, offset: u64, log_size: u32| v.push(PeSlot { oracle, name, offset, log_size });
        put(5, "embedding".into(), 0, 28);
        put(5, "unembedding".into(), 1 << 28, 28);
        for l in 0..LAYERS as u64 {
            for (j, n) in ["gate", "up", "down"].iter().enumerate() {
                put(5, format!("{n}_{l}"), (1u64 << 29) + (3 * l + j as u64) * (1 << 24), 24);
            }
        }
        for l in 0..LAYERS as u64 {
            for (j, n) in ["wq", "wo"].iter().enumerate() {
                put(5, format!("{n}_{l}"), 1_342_177_280 + (2 * l + j as u64) * (1 << 22), 22);
            }
        }
        for l in 0..LAYERS as u64 {
            for (j, n) in ["wk", "wv"].iter().enumerate() {
                put(5, format!("{n}_{l}"), 1_476_395_008 + (2 * l + j as u64) * (1 << 20), 20);
            }
        }
        put(6, "x0".into(), 0, 23);
        if !v7 {
            put(6, "rowscale_mult".into(), rm_off, rm_log);
        }
        put(6, "msc".into(), 8_912_896, 18);
        for j in 0..5u64 {
            put(6, format!("logit_col_{j}"), 9_175_040 + (j << 17), 17);
        }
        put(6, "logit_limb_mult".into(), 9_830_400, 15);
        for r in 0..(2 * LAYERS as u64 + 1) {
            put(6, format!("rowscale_vec_{r}"), 9_863_168 + (r << 12), 12);
        }
        if v7 {
            put(6, "rowscale_lo".into(), oend::ROWSCALE_LO_OFFSET_V7, oend::ROWSCALE_LO_LOG_V7);
            put(6, "rowscale_hi".into(), oend::ROWSCALE_HI_OFFSET_V7, oend::ROWSCALE_HI_LOG_V7);
            put(6, "rowscale_mult_lo".into(), oend::ROWSCALE_MULT_LO_OFFSET_V7, oend::ROWSCALE_MULT_LO_LOG_V7);
            put(6, "rowscale_mult_hi".into(), oend::ROWSCALE_MULT_HI_OFFSET_V7, oend::ROWSCALE_MULT_HI_LOG_V7);
            for (name, off, ls) in oend::x0_v7_slots_for(oend::ROWSCALE_V7_END, 12) {
                put(6, name, off, ls);
            }
        }
        v
    }
    /// Device slots of 1 oracle from the caller's resident tensors: `f(name)`
    /// gives the device words of a slot (at most `2^log_size`; the rest of
    /// the slot is 0), or `None` for an unused slot (all 0).
    pub fn dev_slots(
        oracle: u32,
        mut f: impl FnMut(&str) -> Option<(*const u64, u64)>,
    ) -> Result<Vec<super::DevSlot>, super::GpuError> {
        let mut out = Vec::new();
        for s in slots().into_iter().filter(|s| s.oracle == oracle) {
            if let Some((ptr, len)) = f(&s.name) {
                if len > 1u64 << s.log_size {
                    return Err(super::GpuError::Refused(format!("slot {} longer than its size", s.name)));
                }
                if len > 0 {
                    out.push(super::DevSlot { offset: s.offset, ptr, len });
                }
            }
        }
        Ok(out)
    }
}

/// 1 run of resident device cells for [`GpuCommitment::commit_dev_slots`].
#[derive(Clone, Copy, Debug)]
pub struct DevSlot {
    pub offset: u64,
    pub ptr: *const u64,
    pub len: u64,
}

#[repr(C)]
struct ParamsC {
    rate0: u32,
    rate_tail: u32,
    fold: u32,
    final_log: u32,
    sec_bits: u32,
    ood: u32,
    t0: u32,
    t_tail: u32,
    /// F-3 (LEN-1): 1 leaf record per draw, repeats kept (exact `0xF6`); 0 or 1.
    keep_dup_leaves: u32,
}

#[repr(C)]
struct TrC {
    ctx: *mut c_void,
    absorb: extern "C" fn(*mut c_void, u32, *const u8, usize) -> i32,
    challenge: extern "C" fn(*mut c_void, u32, *mut u64) -> i32,
    index: extern "C" fn(*mut c_void, u32, u64, *mut u64) -> i32,
}

unsafe extern "C" {
    fn c2p_gpu_last_error() -> *const c_char;
    fn c2p_gpu_seed_os(out: *mut *mut c_void) -> i32;
    fn c2p_gpu_seed_from_bytes(bytes32: *mut u8, out: *mut *mut c_void) -> i32;
    #[cfg(feature = "leak_gate_seed")]
    fn c2p_gpu_seed_leak_gate(bytes32: *mut u8, out: *mut *mut c_void) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_seed_bytes(bytes32: *mut u8, out: *mut *mut c_void) -> i32;
    fn c2p_gpu_seed_free(s: *mut c_void);
    fn c2p_gpu_seed_wipe(s: *mut c_void) -> i32;
    fn c2p_gpu_msc_masks(seed: *const c_void, inst: u32, k: u32, out: *mut u64) -> i32;
    fn c2p_gpu_slot_new(cells: u64, out: *mut *mut c_void) -> i32;
    fn c2p_gpu_slot_msc_scatter(
        seed: *const c_void,
        slot: *mut c_void,
        space: u32,
        inst: u32,
        n_rounds: u32,
        deg: *const u32,
        base: *const u32,
    ) -> i32;
    fn c2p_gpu_slot_ftbl_scatter(seed: *const c_void, slot: *mut c_void, space: u32, f: u32, k: u32, frame: u32) -> i32;
    fn c2p_gpu_slot_scal_scatter(seed: *const c_void, slot: *mut c_void, space: u32, q0: u32, nq: u32, base: u32) -> i32;
    fn c2p_gpu_slot_scal_masked_final(slot: *const c_void, base: u32, q0: u32, nq: u32, v: *const u64, r_t: *const u64, a: *mut u64) -> i32;
    fn c2p_gpu_slot_borrow(ptr: *mut u64, cells: u64, out: *mut *mut c_void) -> i32;
    fn c2p_gpu_slot_zero(slot: *mut c_void) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_slot_write_for_test(slot: *mut c_void, off: u64, inp: *const u64, n: u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_slot_read_for_test(slot: *mut c_void, out: *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_d2h_count() -> u64;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_d2h_count_thread() -> u64;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_slot_dev_ptr(slot: *mut c_void) -> *mut u64;
    fn c2p_gpu_slot_free(slot: *mut c_void);
    fn c2p_gpu_msc_masks_in(seed: *const c_void, space: u32, inst: u32, c0: u64, n: u64, out: *mut u64) -> i32;
    fn c2p_gpu_scal_words(seed: *const c_void, space: u32, q0: u32, nq: u32, out: *mut u64) -> i32;
    fn c2p_gpu_msc_masks_dev(seed: *const c_void, space: u32, inst: u32, c0: u64, n: u64, out: *mut *mut u64) -> i32;
    #[cfg(feature = "cuda_kernels")]
    fn c2p_gpu_msc_masks_on(
        seed: *const c_void,
        space: u32,
        inst: u32,
        c0: u64,
        n: u64,
        dst: *mut u64,
        dst_words: u64,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(feature = "cuda_kernels")]
    fn c2p_gpu_scal_pack_on(
        seed: *const c_void,
        space: u32,
        n: u32,
        qs: *const u32,
        tmp: *mut u64,
        tmp_words: u64,
        dst: *mut u64,
        dst_words: u64,
        stream: *mut c_void,
    ) -> i32;
    fn c2p_gpu_secdev_free(p: *mut u64, n: u64);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_secdev_read_for_test(p: *const u64, n: u64, out: *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_secdev_nz_for_test(p: *const u64, n: u64, out: *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_secdev_xor_word_for_test(p: *mut u64, n: u64, idx: u64, x: u64) -> i32;
    fn c2p_gpu_commit(
        seed: *const c_void,
        cells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        tree_domain: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_dev(
        seed: *const c_void,
        dcells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        tree_domain: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_drop_rows(h: *mut c_void) -> i32;
    fn c2p_gpu_commit_restore(
        h: *mut c_void,
        cells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        tree_domain: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
    ) -> i32;
    fn c2p_gpu_commit_restore_dev(
        h: *mut c_void,
        dcells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        tree_domain: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
    ) -> i32;
    fn c2p_gpu_commit_restore_slots(
        h: *mut c_void,
        nslots: u64,
        ptr: *const *const u64,
        off: *const u64,
        len: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        tree_domain: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
    ) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_upload(h: *const u64, n: usize, d: *mut *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_free(d: *mut u64);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_dcache_plant(bytes: usize) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_pin_ring_alloc(bytes: usize) -> i32;
    fn c2p_gpu_commit_zk_mask(
        seed: *const c_void,
        ell_max: u32,
        layer: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_zk_mask_e(
        seed: *const c_void,
        ell_max: u32,
        layer: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_slots(
        seed: *const c_void,
        nslots: u64,
        ptr: *const *const u64,
        off: *const u64,
        len: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        tree_domain: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_dev_slots(
        seed: *const c_void,
        nslots: u64,
        ptr: *const *const u64,
        off: *const u64,
        len: *const u64,
        mont: u32,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        tree_domain: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_open_lin(
        coms: *const *mut c_void,
        k: usize,
        claims: *const ClaimC,
        nclaims: usize,
        lin: *const LinClaimC,
        nlin: usize,
        p: *const ParamsC,
        tr: TrC,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn c2p_gpu_prefix(
        coms: *const *mut c_void,
        k: usize,
        claims: *const ClaimC,
        nclaims: usize,
        p: *const ParamsC,
        tr: TrC,
        spill: u32,
        out_prefix: *mut *mut c_void,
        wire: *mut *mut u8,
        wire_len: *mut usize,
    ) -> i32;
    fn c2p_gpu_prefix_rest(
        prefix: *mut c_void,
        coms: *const *mut c_void,
        k: usize,
        tr: TrC,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn c2p_gpu_prefix_free(prefix: *mut c_void);
    fn c2p_gpu_group_end_begin(prefixes: *const *mut c_void, n: usize, tr: TrC, out_ge: *mut *mut c_void) -> i32;
    fn c2p_gpu_group_end_base(ge: *mut c_void, s: usize, coms: *const *mut c_void, k: usize) -> i32;
    fn c2p_gpu_group_end_finish(ge: *mut c_void, tr: TrC, out: *mut *mut u8, out_len: *mut usize) -> i32;
    fn c2p_gpu_group_end_free(ge: *mut c_void);
    fn c2p_gpu_staging_free();
    fn c2p_gpu_staging_wipe();
    fn c2p_gpu_dcache_drain();
    fn c2p_gpu_dcache_bytes() -> usize;
    fn c2p_gpu_pin_ring_live() -> usize;
    fn c2p_gpu_commit_free(h: *mut c_void);
    fn c2p_gpu_bytes_free(p: *mut u8);
    fn c2p_gpu_set_virtual_rounds(v: i32);
    fn c2p_gpu_set_phase_log(on: i32);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_tab_free_min(cells: u64);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_scrub_audit(on: i32);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_scrub_inject(on: i32);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_open_rows(rows: i32, cap_bytes: u64);
    fn c2p_gpu_mem_stats(out: *mut u64, reset: i32);
    fn c2p_gpu_commit_reg_mask_e(
        seed: *const c_void,
        ell_max: u32,
        oracle: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_reg_mask_claims(g_mask: *const c_void, out_vals: *mut u64) -> i32;
    fn c2p_gpu_reg_mask_tab_new(g_mask: *const c_void, g3_u64: *const u64, out: *mut *mut c_void) -> i32;
    fn c2p_gpu_reg_mask_tab_round(tab: *mut c_void, out_s: *mut u64) -> i32;
    fn c2p_gpu_reg_mask_tab_fold(tab: *mut c_void, r3: *const u64, poly_next: u32) -> i32;
    fn c2p_gpu_reg_mask_tab_host(tab: *mut c_void, out2: *mut u64) -> i32;
    fn c2p_gpu_reg_mask_tab_free(tab: *mut c_void);
    fn c2p_gpu_reg_mask_hbuild(g_mask: *const c_void, ap2_u64: *const u64, stretch: u32, d_h: *mut u64) -> i32;
    fn c2p_gpu_e3_eq_table(r_u64: *const u64, nv: u32, scale3: *const u64, d_out: *mut u64) -> i32;
    fn c2p_gpu_e3_round_poly(d_f: *const u64, d_w: *const u64, n: usize, out_s: *mut u64) -> i32;
    fn c2p_gpu_e3_fold_one(d_in: *const u64, n: usize, r3: *const u64, d_out: *mut u64) -> i32;
    fn c2p_gpu_e3_dot(d_a: *const u64, d_b: *const u64, n: usize, out3: *mut u64) -> i32;
    fn c2p_gpu_tail_begin(
        seed: *const c_void,
        pc: *const ParamsC,
        ell_max: u32,
        layer: u32,
        salted: u32,
        d_h_src: *const u64,
        r_red_u64: *const u64,
        tr: TrC,
        q0_out: *mut u64,
        tail_out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_tail_push_base_raw(tail: *mut c_void, stretch: u32, raw: *const u8, raw_len: usize) -> i32;
    fn c2p_gpu_tail_push_base_gcommit(tail: *mut c_void, g_mask: *mut c_void, stretch: u32) -> i32;
    fn c2p_gpu_tail_finish(tail: *mut c_void, tr: TrC, out: *mut *mut u8, out_len: *mut usize) -> i32;
    fn c2p_gpu_tail_free(tail: *mut c_void);
}

/// Memory counters of the opening (gate `tabfree`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemStats {
    /// Reduction levels released after their fold.
    pub tab_rel: u64,
    /// Bytes of the released secret (`f`) levels.
    pub tab_rel_f_bytes: u64,
    /// Released `f` levels whose release did not scrub exactly their bytes.
    pub tab_scrub_miss: u64,
    /// Scrubbed buffers read back (audit on), and those not all zero.
    pub scrub_checked: u64,
    pub scrub_bad: u64,
    /// This process's own peak and live device bytes of ext3 tables.
    pub dbuf_peak: u64,
    pub dbuf_live: u64,
    pub dbuf_sec_scrubbed: u64,
    /// Blocks served from the DBuf cache, and reused secret blocks read back zero (audit on).
    pub dcache_hits: u64,
    pub dcache_zero_checked: u64,
}

/// Test knob: release a reduction level of at least `cells` ext3 cells after
/// its fold (0: the default, 2^22). Bytes do not change.
#[cfg(feature = "c2p_test_seed")]
pub fn set_tab_free_min_for_test(cells: u64) {
    unsafe { c2p_gpu_set_tab_free_min(cells) }
}

#[cfg(feature = "c2p_test_seed")]
pub fn set_open_rows_for_test(rows: i32, cap_bytes: u64) {
    unsafe { c2p_gpu_set_open_rows(rows, cap_bytes) }
}

/// Test knob: every scrub reports a cudaMemset failure.
#[cfg(feature = "c2p_test_seed")]
pub fn set_scrub_inject_for_test(on: bool) {
    unsafe { c2p_gpu_set_scrub_inject(on as i32) }
}

/// Test knob: read back every scrubbed device buffer (slow).
#[cfg(feature = "c2p_test_seed")]
pub fn set_scrub_audit_for_test(on: bool) {
    unsafe { c2p_gpu_set_scrub_audit(on as i32) }
}

/// The memory counters; `reset` zeroes them (peak := live bytes).
pub fn mem_stats(reset: bool) -> MemStats {
    let mut o = [0u64; 10];
    unsafe { c2p_gpu_mem_stats(o.as_mut_ptr(), reset as i32) };
    MemStats {
        tab_rel: o[0],
        tab_rel_f_bytes: o[1],
        tab_scrub_miss: o[2],
        scrub_checked: o[3],
        scrub_bad: o[4],
        dbuf_peak: o[5],
        dbuf_live: o[6],
        dbuf_sec_scrubbed: o[7],
        dcache_hits: o[8],
        dcache_zero_checked: o[9],
    }
}

pub fn set_phase_log(on: bool) {
    unsafe { c2p_gpu_set_phase_log(on as i32) }
}

/// Test knob: -1 auto (default), 0 never, 2 always run the first 2 reduction
/// rounds of a stretch-0 commitment from the base rows. Bytes do not change.
pub fn set_virtual_rounds_for_test(v: i32) {
    unsafe { c2p_gpu_set_virtual_rounds(v) }
}

#[path = "c2p_gpu_ft.rs"]
pub mod ft;

/// A refusal of the input (`Refused`) or a device fault (`Device`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    Refused(String),
    Device(String),
    /// The caller's transcript panicked inside a callback.
    Transcript,
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(c2p_gpu_last_error()) }.to_string_lossy().into_owned()
}

fn rc(code: i32) -> Result<(), GpuError> {
    match code {
        0 => Ok(()),
        1 => Err(GpuError::Refused(last_error())),
        _ => Err(GpuError::Device(last_error())),
    }
}

static SEEDS_MADE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SEEDS_WIPED_ZERO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SEEDS_WIPED_BAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static SEEDS_MADE_TH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static SEEDS_WIPED_ZERO_TH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static SEEDS_WIPED_BAD_TH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// What a device seed handle holds: a fresh mask seed (OS entropy, or a known test seed) or a
/// registered model key `k_R` (oracle 5 only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceSeedKind {
    Fresh,
    ModelKey,
}

static SEEDS_FRESH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MODEL_KEYS_UP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static KINDS_TH: core::cell::Cell<(usize, usize)> = const { core::cell::Cell::new((0, 0)) };
}

/// Count 1 seed handle made on the device: the total (wipe balance) and its kind (mask audit).
pub fn note_seed(kind: DeviceSeedKind) {
    use std::sync::atomic::Ordering::SeqCst;
    SEEDS_MADE.fetch_add(1, SeqCst);
    SEEDS_MADE_TH.with(|c| c.set(c.get() + 1));
    match kind {
        DeviceSeedKind::Fresh => {
            SEEDS_FRESH.fetch_add(1, SeqCst);
            KINDS_TH.with(|c| c.set((c.get().0 + 1, c.get().1)));
        }
        DeviceSeedKind::ModelKey => {
            MODEL_KEYS_UP.fetch_add(1, SeqCst);
            KINDS_TH.with(|c| c.set((c.get().0, c.get().1 + 1)));
        }
    }
}

/// The mask audit's `(fresh mask seeds, registered model key uploads)` of this process.
pub fn seed_kind_counters() -> (usize, usize) {
    use std::sync::atomic::Ordering::SeqCst;
    (SEEDS_FRESH.load(SeqCst), MODEL_KEYS_UP.load(SeqCst))
}

/// [`seed_kind_counters`] of the calling thread (tests).
#[cfg(test)]
pub fn seed_kind_counters_thread() -> (usize, usize) {
    KINDS_TH.with(|c| c.get())
}

/// `(made, wiped_zero, wiped_nonzero)`.
pub fn seed_counters() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::SeqCst;
    (SEEDS_MADE.load(SeqCst), SEEDS_WIPED_ZERO.load(SeqCst), SEEDS_WIPED_BAD.load(SeqCst))
}

/// Test only: calling thread's `(made, wiped_zero, wiped_nonzero)` (isolated under PL4_TH>1).
#[cfg(feature = "c2p_test_seed")]
pub fn seed_counters_thread_for_test() -> (usize, usize, usize) {
    (
        SEEDS_MADE_TH.with(|c| c.get()),
        SEEDS_WIPED_ZERO_TH.with(|c| c.get()),
        SEEDS_WIPED_BAD_TH.with(|c| c.get()),
    )
}

/// The per-proof secret seed, held on the device, wiped (zero, read back,
/// free) by [`GpuSeed::wipe`] or at drop.
pub struct GpuSeed(*mut c_void);

impl GpuSeed {
    /// 32 bytes of OS entropy, drawn and uploaded by the device library.
    pub fn fresh() -> Result<GpuSeed, GpuError> {
        let mut h = std::ptr::null_mut();
        #[cfg(feature = "leak_gate_seed")]
        crate::hide_seed::refuse_known_seed_now(crate::hide_seed::KnownSeedSources { leak_gate: true, ..Default::default() })
            .map_err(|r| GpuError::Refused(format!("{} ({})", r.name, r.detail)))?;
        #[cfg(feature = "leak_gate_seed")]
        {
            let mut b = crate::leak_gate_seed::next_seed("c2p_gpu_seed");
            rc(unsafe { c2p_gpu_seed_leak_gate(b.as_mut_ptr(), &mut h) })?;
        }
        #[cfg(not(feature = "leak_gate_seed"))]
        rc(unsafe { c2p_gpu_seed_os(&mut h) })?;
        note_seed(DeviceSeedKind::Fresh);
        Ok(GpuSeed(h))
    }

    /// A given seed (KATs and byte gates only); `bytes` is zeroed. Only in a
    /// `c2p_test_seed` build: a known seed makes salts, pads and mask known.
    #[cfg(feature = "c2p_test_seed")]
    pub fn from_bytes_for_test(bytes: &mut [u8; 32]) -> Result<GpuSeed, GpuError> {
        if let Err(r) = crate::hide_seed::refuse_known_seed_now(crate::hide_seed::KnownSeedSources {
            forced_test_seed: true,
            ..Default::default()
        }) {
            zkml_reduction::wipe::scrub_bytes(&mut bytes[..]);
            return Err(GpuError::Refused(format!("{} ({})", r.name, r.detail)));
        }
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_seed_bytes(bytes.as_mut_ptr(), &mut h) })?;
        note_seed(DeviceSeedKind::Fresh);
        Ok(GpuSeed(h))
    }

    /// The MSC mask values of instance `inst` (spec 11.6 (d)), `9 k` base words
    /// `[9 j + 3 e + t]`. Secret: the caller zeroes the buffer after use.
    pub fn msc_masks(&self, inst: u32, k: usize) -> Result<Vec<u64>, GpuError> {
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds(k as u64);
        let mut out = vec![0u64; 9 * k];
        rc(unsafe { c2p_gpu_msc_masks(self.0, inst, k as u32, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// The MSC mask values `value(space, inst, c0 + u)` for `u < n` (d0 D7 flat counter).
    /// Secret: the caller zeroes the buffer after use.
    pub fn msc_masks_in(&self, space: u32, inst: u32, c0: u64, n: usize) -> Result<Vec<u64>, GpuError> {
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds((n / 9) as u64);
        let mut out = vec![0u64; n];
        rc(unsafe { c2p_gpu_msc_masks_in(self.0, space, inst, c0, n as u64, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// The mask words `value(space, inst, c0 + u)`, `u < n`, left on the device (no D2H):
    /// the device form of [`Self::msc_masks_in`] (MSC-SJE-MASK-WORDS-HOST). Refused by name: 0 words.
    pub fn msc_masks_dev(&self, space: u32, inst: u32, c0: u64, n: usize) -> Result<SecDev, GpuError> {
        if n == 0 {
            return Err(GpuError::Refused("msc masks dev: 0 words".into()));
        }
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds((n / 9) as u64);
        let mut p = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_msc_masks_dev(self.0, space, inst, c0, n as u64, &mut p) })?;
        let buf = SecDev { ptr: p, words: n };
        #[cfg(feature = "c2p_test_seed")]
        if std::env::var("ZKML_TEST_MASK_FLIP").ok().is_some_and(|v| v != "0") {
            buf.xor_word_for_test(0, 1)?;
        }
        Ok(buf)
    }

    /// C1a host form PORT-HOME-SCALAR-HOSTFORM (removal C1b): the home scalar words of groups
    /// `q0 .. q0 + nq` (d0 D6 fasr.zf.scal.v1) as 4 words per group (cell 3 = 0), through D2H.
    /// SECRET-class host copy (R-284): the caller zeroes the buffer right after use.
    pub fn scal_words(&self, space: u32, q0: u32, nq: u32) -> Result<Vec<u64>, GpuError> {
        use zkml_reduction::skel::mask_slot::R_S_GROUPS;
        if q0 as u64 + nq as u64 > R_S_GROUPS {
            return Err(GpuError::Refused(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got {}", q0 as u64 + nq as u64)));
        }
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        let mut out = vec![0u64; 4 * nq as usize];
        if let Err(e) = rc(unsafe { c2p_gpu_scal_words(self.0, space, q0, nq, out.as_mut_ptr()) }) {
            // a failed call may have copied words: zero them before the buffer drops (R-284)
            for w in out.iter_mut() {
                // SAFETY: `w` is a valid `&mut u64`.
                unsafe { std::ptr::write_volatile(w, 0) };
            }
            return Err(e);
        }
        Ok(out)
    }

    #[cfg(feature = "cuda_kernels")]
    pub fn msc_masks_on(
        &self,
        space: u32,
        inst: u32,
        c0: u64,
        dst: &mut crate::gpu1to1::ak3_msc::SecSlice,
        stream: crate::gpu1to1::ak3_mem::Stream,
    ) -> Result<(), String> {
        let n = dst.len();
        if n == 0 || dst.as_mut_ptr().is_null() {
            return Err("msc_masks_on: empty or already-scrubbed SecSlice dst".into());
        }
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds((n / 9) as u64);
        // SAFETY: `self.0` is a live `c2pd::Seed`; `dst` owns `n` aligned device `u64` words on `stream`.
        let code = unsafe {
            c2p_gpu_msc_masks_on(self.0, space, inst, c0, n as u64, dst.as_mut_ptr(), n as u64, stream.raw())
        };
        stream_rc("msc_masks_on", code)
    }

    #[cfg(feature = "cuda_kernels")]
    pub fn scal_pack_on(
        &self,
        space: u32,
        qs: &[u32],
        dst: &mut crate::gpu1to1::ak3_msc::SecSlice,
        stream: crate::gpu1to1::ak3_mem::Stream,
    ) -> Result<(), String> {
        use zkml_reduction::skel::mask_slot::R_S_GROUPS;
        if qs.is_empty() {
            return Err("scal_pack_on: empty qs".into());
        }
        if dst.as_mut_ptr().is_null() {
            return Err("scal_pack_on: already-scrubbed SecSlice dst".into());
        }
        let n_u32 = u32::try_from(qs.len()).map_err(|_| "scal_pack_on: qs length over u32::MAX")?;
        let mut qmax = 0u32;
        for &q in qs {
            if (q as u64) >= R_S_GROUPS {
                return Err(format!(
                    "layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got {q}"
                ));
            }
            if q > qmax {
                qmax = q;
            }
        }
        let need_dst = qs.len().checked_mul(3).ok_or("scal_pack_on: dst word count overflow")?;
        if dst.len() < need_dst {
            return Err(format!("scal_pack_on: dst has {} words, needs {need_dst}", dst.len()));
        }
        let tmp_words = (qmax as usize + 1).checked_mul(4).ok_or("scal_pack_on: tmp word count overflow")?;
        let mut tmp = crate::gpu1to1::ak3_msc::SecSlice::zeroed_on(tmp_words, stream)
            .map_err(|e| format!("scal_pack_on tmp alloc: {e}"))?;
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        // SAFETY: `self.0` is a live `c2pd::Seed`; `qs` has `n_u32` host indices; `tmp` and `dst`
        // are disjoint `Class::Secret` device `SecSlice` buffers on `stream`.
        let code = unsafe {
            c2p_gpu_scal_pack_on(
                self.0,
                space,
                n_u32,
                qs.as_ptr(),
                tmp.as_mut_ptr(),
                tmp_words as u64,
                dst.as_mut_ptr(),
                dst.len() as u64,
                stream.raw(),
            )
        };
        let scrub_res = tmp.scrub_now();
        if let Err(se) = scrub_res {
            return Err(format!("scal_pack_on tmp scrub: {se}"));
        }
        stream_rc("scal_pack_on", code)
    }

    /// Write the round-mask blocks of 1 unit into the device slot `slot` by kernel (d0 D13, D17
    /// R-B): the word of counter `3 (D_j + e) + t` lands at `base[j] + cell_in_block(deg[j], e,
    /// t)`. The mask words never reach the host. Refused by name: a degree off 2..7, a block past
    /// the slot.
    pub fn msc_scatter(&self, slot: &MaskSlot, space: u32, inst: u32, deg: &[u32], base: &[u32]) -> Result<(), GpuError> {
        if deg.len() != base.len() {
            return Err(GpuError::Device("slot scatter: degree and base lists differ".into()));
        }
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds(deg.len() as u64);
        rc(unsafe {
            c2p_gpu_slot_msc_scatter(self.0, slot.0, space, inst, deg.len() as u32, deg.as_ptr(), base.as_ptr())
        })
    }

    /// Write the FT blinding cells c, d of stack `f` (2^k entries, frame offset `frame` in the
    /// slot, d0 D6 `fasr.zf.ftbl.v1`, D17 R-C) by kernel from the seed (FB-O1 (1): never from the
    /// transcript). The words never reach the host. Refused by name: k over 20, a frame past the slot.
    pub fn ftbl_scatter(&self, slot: &MaskSlot, space: u32, f: u32, k: u32, frame: u32) -> Result<(), GpuError> {
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        let r = rc(unsafe { c2p_gpu_slot_ftbl_scatter(self.0, slot.0, space, f, k, frame) });
        // Mask audit: 2^k blind entries (c, d) written after an Ok device call.
        #[cfg(feature = "skel")]
        if r.is_ok() {
            crate::skel::mask_audit::gkr_coords(1u64 << k);
        }
        r
    }

    /// Write the scalar groups `q0 .. q0 + nq` of the home opening of space `space` into R-S of
    /// the slot (d0 v7 D6 `fasr.zf.scal.v1`, D8, D14, D17): group `q` at `R_S_START + 4 q`, cells
    /// 0..2 = the value of label `(space, q, t)`, cell 3 = 0, by kernel from the seed. The words
    /// never reach the host. Refused by name: a group past region R-S.
    pub fn scal_scatter(&self, slot: &MaskSlot, space: u32, q0: u32, nq: u32) -> Result<(), GpuError> {
        use zkml_reduction::skel::mask_slot::{R_S_GROUPS, R_S_START};
        if q0 as u64 + nq as u64 > R_S_GROUPS {
            return Err(GpuError::Refused(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got {}", q0 as u64 + nq as u64)));
        }
        rc(unsafe { c2p_gpu_slot_scal_scatter(self.0, slot.0, space, q0, nq, R_S_START as u32) })
    }

    /// Zero the device copy, read it back, free it. A failed device call or a
    /// non-zero read-back is the named error "seed scrub failed".
    pub fn wipe(self) -> Result<(), GpuError> {
        let h = std::mem::ManuallyDrop::new(self).0;
        wipe_handle(h)
    }
}

/// Test only: device-to-host copies made through c2p_api.cu (the D2H probe).
#[cfg(feature = "c2p_test_seed")]
pub fn d2h_count_for_test() -> u64 {
    unsafe { c2p_gpu_d2h_count() }
}

/// Test only: D2H copies made by the calling thread (other threads do not count).
#[cfg(feature = "c2p_test_seed")]
pub fn d2h_count_thread_for_test() -> u64 {
    unsafe { c2p_gpu_d2h_count_thread() }
}

/// A secret device buffer of `words` u64 (mask words): never copied to the host outside a
/// test, zeroed and freed at drop (R-SC3). The device form of a host copy of secret words
/// (R-201: the drop scrub replaces the host `write_volatile` zeroing of the removed copy).
pub struct SecDev {
    ptr: *mut u64,
    words: usize,
}

impl SecDev {
    /// The device pointer (valid while `self` lives).
    pub fn ptr(&self) -> *const u64 {
        self.ptr
    }

    pub fn words(&self) -> usize {
        self.words
    }

    /// Test only: the words on the host (a host copy of secret words).
    #[cfg(feature = "c2p_test_seed")]
    pub fn read_for_test(&self) -> Result<Vec<u64>, GpuError> {
        let mut out = vec![0u64; self.words];
        rc(unsafe { c2p_gpu_secdev_read_for_test(self.ptr, self.words as u64, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Test only: xor `x` into word `idx` on the device (the Dev-vs-Host mask-flip control).
    #[cfg(feature = "c2p_test_seed")]
    pub fn xor_word_for_test(&self, idx: u64, x: u64) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_secdev_xor_word_for_test(self.ptr, self.words as u64, idx, x) })
    }

    /// Test only: whether any word is nonzero, counted on the device (only the flag leaves it).
    #[cfg(feature = "c2p_test_seed")]
    pub fn any_nonzero_for_test(&self) -> Result<bool, GpuError> {
        let mut f = 0u64;
        rc(unsafe { c2p_gpu_secdev_nz_for_test(self.ptr, self.words as u64, &mut f) })?;
        Ok(f != 0)
    }
}

impl Drop for SecDev {
    fn drop(&mut self) {
        unsafe { c2p_gpu_secdev_free(self.ptr, self.words as u64) };
        // Mask audit: secret device mask buffer zero-filled and freed (c2p_api.cu scrub_free).
        #[cfg(feature = "skel")]
        if self.words > 0 {
            crate::skel::mask_audit::scrubbed_bytes((self.words as u64) * 8);
        }
    }
}

/// A device slot of mask cells (d0 D17): zero at birth, filled by [`GpuSeed::msc_scatter`], zeroed
/// by [`MaskSlot::zero`] after the commitment, scrubbed and freed at drop. No host copy.
pub struct MaskSlot(*mut c_void, u64);

impl MaskSlot {
    pub fn new(cells: u64) -> Result<MaskSlot, GpuError> {
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_slot_new(cells, &mut h) })?;
        Ok(MaskSlot(h, cells))
    }

    /// A window of `cells` words of device memory owned by the caller (the main cells): never
    /// freed here. Refused by name unless an aligned device pointer.
    ///
    /// # Safety
    /// `ptr` must stay valid for `cells` words while the slot lives and while the scatters run.
    pub unsafe fn borrowed(ptr: *mut u64, cells: u64) -> Result<MaskSlot, GpuError> {
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_slot_borrow(ptr, cells, &mut h) })?;
        Ok(MaskSlot(h, cells))
    }

    pub fn zero(&self) -> Result<(), GpuError> {
        let r = rc(unsafe { c2p_gpu_slot_zero(self.0) });
        // Mask audit: the whole slot window (`cells` words) zeroed; counted when the memset is queued.
        #[cfg(feature = "skel")]
        if r.is_ok() {
            crate::skel::mask_audit::scrubbed_bytes(self.1 * 8);
        }
        r
    }

    pub unsafe fn scal_masked_final(&self, q0: u32, nq: u32, v: *const u64, r_t: *const u64, a: *mut u64) -> Result<(), GpuError> {
        use zkml_reduction::skel::mask_slot::{R_S_GROUPS, R_S_START};
        if q0 as u64 + nq as u64 > R_S_GROUPS {
            return Err(GpuError::Refused(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got {}", q0 as u64 + nq as u64)));
        }
        rc(unsafe { c2p_gpu_slot_scal_masked_final(self.0, R_S_START as u32, q0, nq, v, r_t, a) })
    }

    /// Test only: copy public host words to the slot cells `off..` (inputs of a device check).
    #[cfg(feature = "c2p_test_seed")]
    pub fn write_for_test(&self, off: u64, words: &[u64]) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_slot_write_for_test(self.0, off, words.as_ptr(), words.len() as u64) })
    }

    /// Test only: the device pointer of the slot.
    #[cfg(feature = "c2p_test_seed")]
    pub fn dev_ptr_for_test(&self) -> *mut u64 {
        unsafe { c2p_gpu_slot_dev_ptr(self.0) }
    }

    /// Test read-back (a host copy of secret cells): `c2p_test_seed` builds only.
    #[cfg(feature = "c2p_test_seed")]
    pub fn read_for_test(&self) -> Result<Vec<u64>, GpuError> {
        let mut out = vec![0u64; self.1 as usize];
        rc(unsafe { c2p_gpu_slot_read_for_test(self.0, out.as_mut_ptr()) })?;
        Ok(out)
    }
}

impl Drop for MaskSlot {
    fn drop(&mut self) {
        unsafe { c2p_gpu_slot_free(self.0) };
    }
}

fn wipe_handle(h: *mut c_void) -> Result<(), GpuError> {
    use std::sync::atomic::Ordering::SeqCst;
    let code = unsafe { c2p_gpu_seed_wipe(h) };
    if code == 0 {
        SEEDS_WIPED_ZERO.fetch_add(1, SeqCst);
        SEEDS_WIPED_ZERO_TH.with(|c| c.set(c.get() + 1));
        // Mask audit: the 32 seed bytes read back zero.
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::scrubbed_bytes(32);
        Ok(())
    } else {
        SEEDS_WIPED_BAD.fetch_add(1, SeqCst);
        SEEDS_WIPED_BAD_TH.with(|c| c.set(c.get() + 1));
        Err(GpuError::Device("seed scrub failed".into()))
    }
}

impl Drop for GpuSeed {
    fn drop(&mut self) {
        if wipe_handle(self.0).is_err() {
            eprintln!("[SEED] scrub failed at drop");
        }
    }
}

/// A 32-byte host staging buffer of the model key: zeroed (volatile) at drop, on every path.
struct KeyStage([u8; 32]);

impl Drop for KeyStage {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_bytes(&mut self.0[..]);
    }
}

pub struct ModelSeed(GpuSeed);

impl ModelSeed {
    /// Uploads `key` to the device. No host copy of the key survives the call: the library zeroes
    /// the staging copy after the upload and this function zeroes it again on every path. The
    /// caller zeroes its own `key`. Refused by name: an all-zero key.
    pub fn from_model_key(key: &[u8; 32]) -> Result<ModelSeed, GpuError> {
        let mut stage = KeyStage(*key);
        Self::from_stage(&mut stage.0)
    }

    /// The upload of `stage` (zeroed on return).
    fn from_stage(stage: &mut [u8; 32]) -> Result<ModelSeed, GpuError> {
        let mut h = std::ptr::null_mut();
        let r = rc(unsafe { c2p_gpu_seed_from_bytes(stage.as_mut_ptr(), &mut h) });
        zkml_reduction::wipe::scrub_bytes(&mut stage[..]);
        r?;
        note_seed(DeviceSeedKind::ModelKey);
        Ok(ModelSeed(GpuSeed(h)))
    }

    /// Test only: the upload of a caller's staging buffer (read back zero by the test).
    #[cfg(feature = "c2p_test_seed")]
    pub fn from_stage_for_test(stage: &mut [u8; 32]) -> Result<ModelSeed, GpuError> {
        Self::from_stage(stage)
    }

    /// Wipe the key on the device (zero, read back, free).
    pub fn wipe(self) -> Result<(), GpuError> {
        self.0.wipe()
    }

    fn handle(&self) -> usize {
        (self.0).0 as usize
    }
}

/// T-SEED-3 injectors (`seed_probe` builds only): the next commitment fails.
fn injected() -> Result<(), GpuError> {
    #[cfg(feature = "seed_probe")]
    match std::env::var("ZKML_TEST_ABORT_AT").as_deref() {
        Ok("device_error") => return Err(GpuError::Device("injected device error".into())),
        Ok("alloc_error") => return Err(GpuError::Device("injected allocation error".into())),
        _ => {}
    }
    Ok(())
}

/// 1 base commitment on the device (rows and stored tree levels, kept for
/// the opening). It borrows the proof's seed.
pub struct GpuCommitment<'s> {
    h: *mut c_void,
    root: [u8; 32],
    shape: Shape,
    cfg: CommitCfg,
    /// The leaf domain of the base tree (`0xC2000000 | oracle`; oracle 5 under a registered `rv`:
    /// `0xC2000005 | rv << 8`).
    td: u32,
    /// The handle of the [`ModelSeed`] this oracle-5 commitment was made under, if any.
    model: Option<usize>,
    _seed: PhantomData<&'s GpuSeed>,
}

/// The legacy base leaf domain of `oracle` (spec 10.7 ids).
fn legacy_td(oracle: u32) -> u32 {
    0xC200_0000 | (oracle & 0xFFFF)
}

/// The leaf domain of a registered model tree under `rv` (F-2, E-16 (2)): `0xC2000005 | rv << 8`.
pub fn model_tree_domain(rv: u8) -> u32 {
    legacy_td(5) | (u32::from(rv) << 8)
}

impl<'s> GpuCommitment<'s> {
    /// Commit `2^log_n` canonical cells in cell order (row `j` = cells `j`,
    /// `j + m`, ...). Under H1 (`cfg.zk`) the pad slot must be 0.
    pub fn commit(
        seed: &'s GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        Self::commit_td(seed, cells, shape, cfg, legacy_td(cfg.oracle), None, p)
    }

    /// [`Self::commit`] of oracle 5 under the registered model key (F-2, seam S-K): the salts and
    /// pads come from `seed` (`k_R`) and every leaf hashes under the model domain
    /// `0xC2000005 | rv << 8` ([`model_tree_domain`]). Refused by name: any other oracle. The
    /// verifier of a registration holds the registered `rv` (its range in `[2, 255]` is the
    /// verifier's rule, not this function's).
    pub fn commit_model_registered(
        seed: &'s ModelSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        rv: u8,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        if cfg.oracle != 5 {
            return Err(GpuError::Refused("model seed: oracle 5 only".into()));
        }
        Self::commit_td(&seed.0, cells, shape, cfg, model_tree_domain(rv), Some(seed.handle()), p)
    }

    fn commit_td(
        seed: &'s GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        td: u32,
        model: Option<usize>,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        if shape.log_n >= 63 || cells.len() as u64 != 1u64 << shape.log_n {
            return Err(GpuError::Refused("cell count".into()));
        }
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit(
                seed.0,
                cells.as_ptr(),
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                td,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        Ok(GpuCommitment::tracked(GpuCommitment { h, root, shape, cfg, td, model, _seed: PhantomData }, p.rate0()))
    }

    /// [`GpuCommitment::commit`] from cells already on the device (cell
    /// order, read only): no host scan and no host-to-device copy.
    ///
    /// # Safety
    /// `dcells` must point to `2^shape.log_n` u64 in device (or managed)
    /// memory of the CUDA device and context this library runs on (the
    /// current device of the calling thread), 8-byte aligned, valid and not
    /// written by anyone for the whole call. Writes the caller made on its
    /// own streams must be complete before the call (the library uses the
    /// legacy default stream and synchronizes the device at entry). The
    /// library checks alignment and the pointer's memory type and device
    /// (cudaPointerGetAttributes) before any launch and refuses otherwise; it
    /// cannot check the length.
    pub unsafe fn commit_device(
        seed: &'s GpuSeed,
        dcells: *const u64,
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        unsafe { Self::commit_device_td(seed, dcells, shape, cfg, legacy_td(cfg.oracle), None, p) }
    }

    unsafe fn commit_device_td(
        seed: &'s GpuSeed,
        dcells: *const u64,
        shape: Shape,
        cfg: CommitCfg,
        td: u32,
        model: Option<usize>,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit_dev(
                seed.0,
                dcells,
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                td,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        Ok(GpuCommitment::tracked(GpuCommitment { h, root, shape, cfg, td, model, _seed: PhantomData }, p.rate0()))
    }

    /// [`GpuCommitment::commit`] from host slots of base elements (as the
    /// prover holds them, Montgomery words): slot `j` fills cells `offset..`,
    /// every other cell is 0. Slots must be sorted by `offset`, not overlap
    /// and lie inside `2^log_n` (else `Refused`). The library stages them
    /// through pinned chunks and converts to canonical words on the device:
    /// no host cell array and no device cell array. Same root, same
    /// commitment and same opening as `commit` of the canonical cells.
    pub fn commit_slots(
        seed: &'s GpuSeed,
        slots: &[Slot<'_>],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        Self::commit_slots_td(seed, slots, shape, cfg, legacy_td(cfg.oracle), None, p)
    }

    /// [`Self::commit_slots`] of oracle 5 under the registered model key (F-2, seam S-K): host
    /// slots, `k_R` salts and pads, leaf domain `0xC2000005 | rv << 8`. This is the entry of the
    /// live `0xF6` proof-end (`EndProver::commit_host`). Refused by name: any other oracle.
    pub fn commit_model_registered_slots(
        seed: &'s ModelSeed,
        slots: &[Slot<'_>],
        shape: Shape,
        cfg: CommitCfg,
        rv: u8,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        if cfg.oracle != 5 {
            return Err(GpuError::Refused("model seed: oracle 5 only".into()));
        }
        Self::commit_slots_td(&seed.0, slots, shape, cfg, model_tree_domain(rv), Some(seed.handle()), p)
    }

    fn commit_slots_td(
        seed: &'s GpuSeed,
        slots: &[Slot<'_>],
        shape: Shape,
        cfg: CommitCfg,
        td: u32,
        model: Option<usize>,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        static REPR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: `Base` is 8 bytes (asserted above).
        let word = |b: Base| unsafe { std::mem::transmute::<Base, u64>(b) };
        if !*REPR.get_or_init(|| word(Base::from(1u64)) == 0xffff_ffff && word(Base::from(0u64)) == 0) {
            return Err(GpuError::Refused("base element is not a Montgomery word".into()));
        }
        let ptr: Vec<*const u64> = slots.iter().map(|s| s.cells.as_ptr() as *const u64).collect();
        let off: Vec<u64> = slots.iter().map(|s| s.offset).collect();
        let len: Vec<u64> = slots.iter().map(|s| s.cells.len() as u64).collect();
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit_slots(
                seed.0,
                slots.len() as u64,
                ptr.as_ptr(),
                off.as_ptr(),
                len.as_ptr(),
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                td,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        Ok(GpuCommitment::tracked(
            GpuCommitment { h, root, shape, cfg, td, model, _seed: PhantomData },
            p.rate0(),
        ))
    }

    /// [`GpuCommitment::commit_slots`] from slots already in device memory
    /// (the resident weights or boundary values): `mont` words are arkworks
    /// Montgomery, else canonical. No host copy and no staging; the cells are
    /// copied on the device into the transposed rows. Same root as `commit`
    /// of the same canonical cells.
    ///
    /// # Safety
    /// Each `ptr` must point to `len` readable words of device memory of the
    /// current device, not written by any stream during the call.
    pub unsafe fn commit_dev_slots(
        seed: &'s GpuSeed,
        slots: &[DevSlot],
        mont: bool,
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        unsafe { Self::commit_dev_slots_td(seed, slots, mont, shape, cfg, legacy_td(cfg.oracle), None, p) }
    }

    /// [`Self::commit_dev_slots`] of oracle 5 under the registered model key (F-2): the resident
    /// weights committed with `k_R` salts and pads under the leaf domain `0xC2000005 | rv << 8`.
    /// Refused by name: any other oracle.
    ///
    /// # Safety
    /// As [`Self::commit_dev_slots`].
    pub unsafe fn commit_model_registered_dev_slots(
        seed: &'s ModelSeed,
        slots: &[DevSlot],
        mont: bool,
        shape: Shape,
        cfg: CommitCfg,
        rv: u8,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        if cfg.oracle != 5 {
            return Err(GpuError::Refused("model seed: oracle 5 only".into()));
        }
        unsafe {
            Self::commit_dev_slots_td(&seed.0, slots, mont, shape, cfg, model_tree_domain(rv), Some(seed.handle()), p)
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn commit_dev_slots_td(
        seed: &'s GpuSeed,
        slots: &[DevSlot],
        mont: bool,
        shape: Shape,
        cfg: CommitCfg,
        td: u32,
        model: Option<usize>,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let ptr: Vec<*const u64> = slots.iter().map(|s| s.ptr).collect();
        let off: Vec<u64> = slots.iter().map(|s| s.offset).collect();
        let len: Vec<u64> = slots.iter().map(|s| s.len).collect();
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit_dev_slots(
                seed.0,
                slots.len() as u64,
                ptr.as_ptr(),
                off.as_ptr(),
                len.as_ptr(),
                mont as u32,
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                td,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        Ok(GpuCommitment::tracked(GpuCommitment { h, root, shape, cfg, td, model, _seed: PhantomData }, p.rate0()))
    }

    /// Registration joint-opening H1-K3E mask (oracle 13, layer `END_LAYER`,
    /// base tree domain `0xC200000D`).
    pub fn commit_reg_mask_e(seed: &'s GpuSeed, ell_max: u32, p: &Params) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let oracle = zkml_reduction::fasr_next::c2p::pcs::ORACLE_REG_MASK_JOINT;
        let layer = zkml_reduction::fasr_next::c2p::pcs::END_LAYER;
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_commit_reg_mask_e(seed.0, ell_max, oracle, p.rate0(), root.as_mut_ptr(), &mut h) })?;
        let shape = Shape { log_n: ell_max + 1, log_m: 1 };
        let cfg = CommitCfg { layer, oracle, salted: true, zk: true, zk_e: true };
        let td = legacy_td(oracle);
        Ok(GpuCommitment::tracked(GpuCommitment { h, root, shape, cfg, td, model: None, _seed: PhantomData }, p.rate0()))
    }

    /// Compute the 3 ZK-mask claim values of a registration mode-7 mask (oracle 13)
    /// at the public points `X`, `X^2`, `X + X^2`.
    pub fn reg_mask_claims(&self) -> Result<[[u64; 3]; 3], GpuError> {
        let mut flat = [0u64; 9];
        rc(unsafe { c2p_gpu_reg_mask_claims(self.h, flat.as_mut_ptr()) })?;
        Ok([[flat[0], flat[1], flat[2]], [flat[3], flat[4], flat[5]], [flat[6], flat[7], flat[8]]])
    }

    /// Accumulate `ap2[0] * row0 + ap2[1] * row1` of the registration mask into
    /// device `d_h` (`2^ell_max` ext3 elements).
    ///
    /// # Safety
    /// `d_h` points to at least `3 << (self.shape.ell() + stretch)` device `u64` words.
    pub unsafe fn reg_mask_hbuild(&self, ap2: [[u64; 3]; 2], stretch: u32, d_h: *mut u64) -> Result<(), GpuError> {
        let flat = [ap2[0][0], ap2[0][1], ap2[0][2], ap2[1][0], ap2[1][1], ap2[1][2]];
        rc(unsafe { c2p_gpu_reg_mask_hbuild(self.h, flat.as_ptr(), stretch, d_h) })
    }

    /// Free the rows (scrubbed) and keep the tree levels and the root: the opening
    /// restores them with [`Self::restore_rows`] or [`Self::restore_rows_device`]
    /// instead of committing again. A dropped commitment cannot be opened.
    pub fn drop_rows(&mut self) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_commit_drop_rows(self.h) })
    }

    /// Restore the rows of a dropped commitment from the same canonical cells; refused
    /// unless they equal the dropped rows (digest).
    pub fn restore_rows(&mut self, cells: &[u64], p: &Params) -> Result<(), GpuError> {
        self.refuse_model()?;
        self.restore_rows_in(cells, p)
    }

    /// [`Self::restore_rows`] of a commitment made by [`Self::commit_model_registered`] (F-2):
    /// refused by name unless it was made under this `seed`. The restored rows hash under the
    /// leaf domain of the commit (the device refuses another `rv`).
    pub fn restore_model_registered(&mut self, seed: &ModelSeed, cells: &[u64], p: &Params) -> Result<(), GpuError> {
        self.check_model(seed)?;
        self.restore_rows_in(cells, p)
    }

    fn restore_rows_in(&mut self, cells: &[u64], p: &Params) -> Result<(), GpuError> {
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore(
                self.h,
                cells.as_ptr(),
                s.log_n,
                s.log_m,
                c.layer,
                c.oracle,
                self.td,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })
    }

    /// [`Self::restore_rows`] from cells in device memory (cell order).
    ///
    /// # Safety
    /// `dcells` must hold `2^log_n` words of device memory of the current device, written and
    /// synced by the caller, alive for the call.
    pub unsafe fn restore_rows_device(&mut self, dcells: *const u64, p: &Params) -> Result<(), GpuError> {
        self.refuse_model()?;
        unsafe { self.restore_rows_device_in(dcells, p) }
    }

    /// [`Self::restore_rows_device`] of a commitment made under a [`ModelSeed`] (F-2).
    ///
    /// # Safety
    /// As [`Self::restore_rows_device`].
    pub unsafe fn restore_model_registered_device(
        &mut self,
        seed: &ModelSeed,
        dcells: *const u64,
        p: &Params,
    ) -> Result<(), GpuError> {
        self.check_model(seed)?;
        unsafe { self.restore_rows_device_in(dcells, p) }
    }

    unsafe fn restore_rows_device_in(&mut self, dcells: *const u64, p: &Params) -> Result<(), GpuError> {
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore_dev(
                self.h,
                dcells,
                s.log_n,
                s.log_m,
                c.layer,
                c.oracle,
                self.td,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })
    }

    /// [`Self::restore_rows`] from sparse host slots (Montgomery words, as `commit_slots`),
    /// skipping NTT and Merkle hashing; refused unless the restored rows digest matches.
    pub fn restore_rows_slots(&mut self, slots: &[Slot<'_>], p: &Params) -> Result<(), GpuError> {
        self.refuse_model()?;
        self.restore_slots_in(slots, p)
    }

    /// [`Self::restore_rows_slots`] of a commitment made under a [`ModelSeed`] (F-2): refused by
    /// name unless `seed` is the seed this commitment was made under.
    pub fn restore_model_registered_slots(&mut self, seed: &ModelSeed, slots: &[Slot<'_>], p: &Params) -> Result<(), GpuError> {
        self.check_model(seed)?;
        self.restore_slots_in(slots, p)
    }

    fn restore_slots_in(&mut self, slots: &[Slot<'_>], p: &Params) -> Result<(), GpuError> {
        static REPR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: `Base` is 8 bytes (checked in `commit_slots`).
        let word = |b: Base| unsafe { std::mem::transmute::<Base, u64>(b) };
        if !*REPR.get_or_init(|| word(Base::from(1u64)) == 0xffff_ffff && word(Base::from(0u64)) == 0) {
            return Err(GpuError::Refused("base element is not a Montgomery word".into()));
        }
        let ptr: Vec<*const u64> = slots.iter().map(|s| s.cells.as_ptr() as *const u64).collect();
        let off: Vec<u64> = slots.iter().map(|s| s.offset).collect();
        let len: Vec<u64> = slots.iter().map(|s| s.cells.len() as u64).collect();
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore_slots(
                self.h,
                slots.len() as u64,
                ptr.as_ptr(),
                off.as_ptr(),
                len.as_ptr(),
                s.log_n,
                s.log_m,
                c.layer,
                c.oracle,
                self.td,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })
    }

    pub fn free_staging() {
        unsafe { c2p_gpu_staging_free() }
    }

    /// Volatile-wipe the pinned staging ring without unpinning (G-10, used at `p_begin`).
    pub fn wipe_staging() {
        unsafe { c2p_gpu_staging_wipe() }
    }

    /// The leaf domain of the base tree (F-2: `0xC2000005 | rv << 8` for a registered model tree).
    pub fn tree_domain(&self) -> u32 {
        self.td
    }

    /// True for a commitment made under a [`ModelSeed`].
    pub fn is_model_registered(&self) -> bool {
        self.model.is_some()
    }

    /// A commitment under a [`ModelSeed`] takes the registered entry points only (the type-level
    /// rule of seam S-K, kept at run time for the handles that cross a `&GpuCommitment`).
    fn refuse_model(&self) -> Result<(), GpuError> {
        if self.model.is_some() {
            return Err(GpuError::Refused("model seed commitment: use the registered entry point".into()));
        }
        Ok(())
    }

    fn check_model(&self, seed: &ModelSeed) -> Result<(), GpuError> {
        if self.model != Some(seed.handle()) {
            return Err(GpuError::Refused("model seed: not the seed this commitment was made under".into()));
        }
        Ok(())
    }
}

/// Drain retained C2' `dcache`, `DevNtt` cache, and `OpenScratch` blocks (G-2).
pub fn drain_dcache() {
    unsafe { c2p_gpu_dcache_drain() }
}

/// Live retained bytes in C2' `dcache` + `DevNtt` + `OpenScratch` (G-3).
pub fn dcache_bytes() -> usize {
    unsafe { c2p_gpu_dcache_bytes() }
}

/// Live pinned bytes in `PinRing` staging buffers (G-3 / G-10).
pub fn pin_ring_live() -> usize {
    unsafe { c2p_gpu_pin_ring_live() }
}

/// Test helper: plant a retained `dcache` block for G-2/G-3 controls.
#[cfg(feature = "c2p_test_seed")]
pub fn test_dcache_plant(bytes: usize) -> Result<(), GpuError> {
    rc(unsafe { c2p_gpu_test_dcache_plant(bytes) })
}

/// Test helper: allocate `PinRing` staging buffers for G-3/G-10 controls.
#[cfg(feature = "c2p_test_seed")]
pub fn test_pin_ring_alloc(bytes: usize) -> Result<(), GpuError> {
    rc(unsafe { c2p_gpu_test_pin_ring_alloc(bytes) })
}

impl<'s> GpuCommitment<'s> {

    /// Test only: commit through a device copy of `cells` (the device entry).
    #[cfg(feature = "c2p_test_seed")]
    pub fn commit_via_device_for_test(
        seed: &'s GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        if shape.log_n >= 63 || cells.len() as u64 != 1u64 << shape.log_n {
            return Err(GpuError::Refused("cell count".into()));
        }
        let d = TestDeviceCells::new(cells)?;
        unsafe { Self::commit_device(seed, d.ptr(), shape, cfg, p) }
    }

    /// The ZK mask commitment of an H1 opening (`oracle` 4, `m = 4`).
    pub fn commit_zk_mask(seed: &'s GpuSeed, ell_max: u32, layer: u32, p: &Params) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_commit_zk_mask(seed.0, ell_max, layer, p.rate0(), root.as_mut_ptr(), &mut h) })?;
        let shape = Shape { log_n: ell_max + 2, log_m: 2 };
        let cfg = CommitCfg { layer, oracle: 4, salted: true, zk: true, zk_e: false };
        Ok(GpuCommitment::tracked(
            GpuCommitment { h, root, shape, cfg, td: legacy_td(cfg.oracle), model: None, _seed: PhantomData },
            p.rate0(),
        ))
    }

    /// The ZK mask of an H1-K3E opening (mode 7, `oracle` 4): 2 rows of
    /// `2^ell_max` GF(p^3) cells, shape `(ell_max + 1, 1)` in E cells (as
    /// the reference `pcs::commit_zk_mask_e`).
    pub fn commit_zk_mask_e(seed: &'s GpuSeed, ell_max: u32, layer: u32, p: &Params) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_commit_zk_mask_e(seed.0, ell_max, layer, p.rate0(), root.as_mut_ptr(), &mut h) })?;
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::padded_opening();
        let shape = Shape { log_n: ell_max + 1, log_m: 1 };
        let oracle = if layer >> 16 != 0 { 7 } else { 4 };  // O_end: mask oracle 7
        let cfg = CommitCfg { layer, oracle, salted: true, zk: true, zk_e: true };
        let td = legacy_td(oracle) | ((layer >> 16) << 8);  // the mask carries the opening index
        Ok(GpuCommitment::tracked(
            GpuCommitment { h, root, shape, cfg, td, model: None, _seed: PhantomData },
            p.rate0(),
        ))
    }

    pub fn root(&self) -> [u8; 32] {
        self.root
    }

    pub fn public(&self) -> CommitmentRef {
        CommitmentRef { root: self.root, shape: self.shape, cfg: self.cfg }
    }
}

static LIVE_COMMITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn live_commitments() -> usize {
    LIVE_COMMITS.load(std::sync::atomic::Ordering::SeqCst)
}

impl<'s> GpuCommitment<'s> {
    fn tracked(c: GpuCommitment<'s>, rate0: u32) -> GpuCommitment<'s> {
        LIVE_COMMITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Mask audit: every leaf of a salted base commitment carries 1 salt (2^(ell + rate0) leaves).
        #[cfg(feature = "skel")]
        if c.cfg.salted {
            crate::skel::mask_audit::salted_leaves(1u64 << (c.shape.ell() + rate0));
        }
        #[cfg(not(feature = "skel"))]
        let _ = rate0;
        c
    }
}

impl Drop for GpuCommitment<'_> {
    fn drop(&mut self) {
        LIVE_COMMITS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        unsafe { c2p_gpu_commit_free(self.h) }
    }
}

/// Tags of the group end of deferred layer openings (spec v1.4.3 9.4, 9.5,
/// 11.7 (d) E1-E5).
pub mod defer_tags {
    use zkml_reduction::fasr_next::fs::Tag;
    pub const DEFER: Tag = Tag::new(b"c2p/defer");
    pub const BETA: Tag = Tag::new(b"c2p/beta");
    pub const DRED_ROUND: Tag = Tag::new(b"c2p/dred_round");
    pub const DRED_CH: Tag = Tag::new(b"c2p/dred_ch");
    pub const DVALS: Tag = Tag::new(b"c2p/dvals");
    pub const DELTA: Tag = Tag::new(b"c2p/delta");
}

const TAGS: [Tag; 21] = [
    tags::OPEN,
    tags::CLAIMS,
    tags::GAMMA,
    tags::RED_ROUND,
    tags::RED_CH,
    tags::ROW_VALS,
    tags::ALPHA,
    tags::ROOT,
    tags::OOD,
    tags::OOD_ANS,
    tags::QUERY,
    tags::COMB,
    tags::SC_ROUND,
    tags::SC_CH,
    tags::FINAL,
    defer_tags::DEFER,
    defer_tags::BETA,
    defer_tags::DRED_ROUND,
    defer_tags::DRED_CH,
    defer_tags::DVALS,
    defer_tags::DELTA,
];

/// Test only: a device copy of host words (freed at drop).
#[cfg(feature = "c2p_test_seed")]
pub struct TestDeviceCells(*mut u64);

#[cfg(feature = "c2p_test_seed")]
impl TestDeviceCells {
    pub fn new(cells: &[u64]) -> Result<TestDeviceCells, GpuError> {
        let mut d = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_test_upload(cells.as_ptr(), cells.len(), &mut d) })?;
        Ok(TestDeviceCells(d))
    }
    pub fn ptr(&self) -> *const u64 {
        self.0
    }
}

#[cfg(feature = "c2p_test_seed")]
impl Drop for TestDeviceCells {
    fn drop(&mut self) {
        unsafe { c2p_gpu_test_free(self.0) }
    }
}

struct Ctx<'a, E> {
    tr: &'a mut dyn FsChain,
    /// Set when a callback panicked or got a bad tag id.
    failed: bool,
    _e: PhantomData<E>,
}

fn with_ctx<E, R>(ctx: *mut c_void, f: impl FnOnce(&mut Ctx<'_, E>) -> Option<R>) -> Option<R> {
    let c = unsafe { &mut *(ctx as *mut Ctx<'_, E>) };
    let r = catch_unwind(AssertUnwindSafe(|| f(&mut *c))).ok().flatten();
    if r.is_none() {
        c.failed = true;
    }
    r
}

extern "C" fn cb_absorb<E>(ctx: *mut c_void, tag: u32, p: *const u8, n: usize) -> i32 {
    let ok = with_ctx::<E, ()>(ctx, |c| {
        let t = *TAGS.get(tag as usize)?;
        let b = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(p, n) } };
        c.tr.absorb(t, b);
        Some(())
    });
    if ok.is_some() { 0 } else { 1 }
}

extern "C" fn cb_challenge<E: ChallengeField>(ctx: *mut c_void, tag: u32, out: *mut u64) -> i32 {
    let v = with_ctx::<E, Vec<u64>>(ctx, |c| {
        let t = *TAGS.get(tag as usize)?;
        let e = E::challenge(&mut c.tr, t);
        Some(e.coords().into_iter().map(canon).collect())
    });
    match v {
        Some(v) if v.len() == 3 => {
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, 3) };
            0
        }
        _ => 1,
    }
}

extern "C" fn cb_index<E>(ctx: *mut c_void, tag: u32, n: u64, out: *mut u64) -> i32 {
    match with_ctx::<E, u64>(ctx, |c| Some(c.tr.index(*TAGS.get(tag as usize)?, n))) {
        Some(q) => {
            unsafe { *out = q };
            0
        }
        None => 1,
    }
}

/// Open `coms` (1 layer, 1 seed) at `claims[x]` for commitment `x`: the wire
/// bytes of `pcs::Opening::to_bytes`. Under H1 the ZK mask's list is empty
/// (the driver builds its 3 claims). `E` must be GF(p^3).
pub fn open<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, &[], params_c(p), tr)
}

/// [`open`] of a layer opening that holds a masked atom (F-O4): T2 holds
/// `u32 n_lin` and the linear claims before the mask's claims. Empty `lin`
/// is [`open`] (the version-4 bytes). `E` must be GF(p^3).
pub fn open_layer_lin<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, lin, params_c(p), tr)
}

/// [`open`] of the proof-end opening `O_end` (commitments at [`END_LAYER`]):
/// T2 holds `u32 n_lin` and the linear claims after the single claims of
/// oracles 5 and 6, before the mask's 3 claims (spec 11.6 (b)).
pub fn open_end<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, lin, params_c(p), tr)
}

/// Test only: [`open_end`] with another `final_log` (KATs).
#[cfg(feature = "c2p_test_seed")]
pub fn open_end_final_log_for_test<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    final_log: u32,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, lin, ParamsC { final_log, ..params_c(p) }, tr)
}

/// Test only: [`open`] at `p` with another `final_log` (the reference KATs
/// run at `Params::SETTLED.with_final_log(3)`, a test constructor).
#[cfg(feature = "c2p_test_seed")]
pub fn open_final_log_for_test<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    final_log: u32,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, &[], ParamsC { final_log, ..params_c(p) }, tr)
}

fn params_c(p: &Params) -> ParamsC {
    ParamsC {
        rate0: p.rate0(),
        rate_tail: p.rate_tail(),
        fold: p.fold(),
        final_log: p.final_log(),
        sec_bits: p.sec_bits(),
        ood: p.ood(),
        t0: p.t0(),
        t_tail: p.t_tail(),
        keep_dup_leaves: keep_dup_leaves_now() as u32,
    }
}

/// F-3 (LEN-1, CC-35): does the opening carry 1 leaf record per FS draw (repeats kept)? Exact
/// statement byte `0xF6` only; every other byte keeps the distinct leaves (the `0x04`, `0xF4` and
/// `0xF5` goldens do not move). Keyed as the verifier of record keys its opened set
/// (`c2p_verify::verify::opened_set_stmt`): the decoder key `masked_port::statement_byte()`, else
/// the byte the process adopted (`skel::stmt_version()`).
pub fn keep_dup_leaves_now() -> bool {
    let key = zkml_reduction::resident::reduce::masked_port::statement_byte();
    let stmt = if key != 0 { key } else { zkml_reduction::skel::stmt_version() };
    zkml_verifier::fasr_next::is_v6zk(stmt)
}

/// Reduction sum-check table for the registration mode-7 mask (oracle 13).
pub struct RegMaskTab<'m> {
    h: *mut c_void,
    _mask: PhantomData<&'m GpuCommitment<'m>>,
}

impl<'m> RegMaskTab<'m> {
    pub fn new(mask: &'m GpuCommitment<'_>, g3: [[u64; 3]; 3]) -> Result<Self, GpuError> {
        let flat = [
            g3[0][0], g3[0][1], g3[0][2],
            g3[1][0], g3[1][1], g3[1][2],
            g3[2][0], g3[2][1], g3[2][2],
        ];
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_reg_mask_tab_new(mask.h, flat.as_ptr(), &mut h) })?;
        Ok(Self { h, _mask: PhantomData })
    }

    pub fn round(&mut self) -> Result<[[u64; 3]; 3], GpuError> {
        let mut flat = [0u64; 9];
        rc(unsafe { c2p_gpu_reg_mask_tab_round(self.h, flat.as_mut_ptr()) })?;
        Ok([[flat[0], flat[1], flat[2]], [flat[3], flat[4], flat[5]], [flat[6], flat[7], flat[8]]])
    }

    pub fn fold(&mut self, r: [u64; 3], poly_next: bool) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_reg_mask_tab_fold(self.h, r.as_ptr(), poly_next as u32) })
    }

    pub fn host_rowvals(&mut self) -> Result<[[u64; 3]; 2], GpuError> {
        let mut flat = [0u64; 6];
        rc(unsafe { c2p_gpu_reg_mask_tab_host(self.h, flat.as_mut_ptr()) })?;
        Ok([[flat[0], flat[1], flat[2]], [flat[3], flat[4], flat[5]]])
    }
}

impl Drop for RegMaskTab<'_> {
    fn drop(&mut self) {
        if !self.h.is_null() {
            unsafe { c2p_gpu_reg_mask_tab_free(self.h) };
        }
    }
}

/// Device `eq(r, .)` table scaled by `scale` (`2^r.len()` ext3 elements).
///
/// # Safety
/// `d_out` must hold at least `3 << r.len()` device `u64` words.
pub unsafe fn e3_eq_table(r: &[[u64; 3]], scale: [u64; 3], d_out: *mut u64) -> Result<(), GpuError> {
    let mut flat = Vec::with_capacity(r.len() * 3);
    for e in r {
        flat.extend_from_slice(e);
    }
    rc(unsafe { c2p_gpu_e3_eq_table(flat.as_ptr(), r.len() as u32, scale.as_ptr(), d_out) })
}

pub unsafe fn e3_round_poly(d_f: *const u64, d_w: *const u64, n: usize) -> Result<[[u64; 3]; 3], GpuError> {
    let mut flat = [0u64; 9];
    rc(unsafe { c2p_gpu_e3_round_poly(d_f, d_w, n, flat.as_mut_ptr()) })?;
    Ok([[flat[0], flat[1], flat[2]], [flat[3], flat[4], flat[5]], [flat[6], flat[7], flat[8]]])
}

/// Fold `n` ext3 elements in `d_in` into `n/2` ext3 elements in `d_out` by challenge `r`.
///
/// # Safety
/// `d_in` holds `3 * n` words and `d_out` holds `3 * (n / 2)` words of device memory.
pub unsafe fn e3_fold_one(d_in: *const u64, n: usize, r: [u64; 3], d_out: *mut u64) -> Result<(), GpuError> {
    rc(unsafe { c2p_gpu_e3_fold_one(d_in, n, r.as_ptr(), d_out) })
}

pub unsafe fn e3_dot(d_a: *const u64, d_b: *const u64, n: usize) -> Result<[u64; 3], GpuError> {
    let mut out = [0u64; 3];
    rc(unsafe { c2p_gpu_e3_dot(d_a, d_b, n, out.as_mut_ptr()) })?;
    Ok(out)
}

/// Streaming T7-T11 tail runner accepting external `RowStream` base leaf records
/// and a `GpuCommitment` registration mask (Phase 2 F-2 `Q = 1` joint opening).
pub struct RegTailRun<'s> {
    h: *mut c_void,
    q0: Vec<u64>,
    _seed: PhantomData<&'s GpuSeed>,
}

impl<'s> RegTailRun<'s> {
    /// Start T7-T8 from device `h` (`2^ell_max` ext3 elements) and reduction point `r_red`:
    /// commits `g_1`, absorbs its root, and draws the `p.t0()` round-0 leaf indices `q0`.
    ///
    /// # Safety
    /// `d_h` must hold at least `3 << ell_max` device `u64` words.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn begin<E: ChallengeField, F: FsChain>(
        seed: &'s GpuSeed,
        p: &Params,
        ell_max: u32,
        layer: u32,
        salted: bool,
        d_h: *const u64,
        r_red: &[[u64; 3]],
        tr: &mut F,
    ) -> Result<Self, GpuError> {
        let pc = params_c(p);
        let mut r_flat = Vec::with_capacity(r_red.len() * 3);
        for e in r_red {
            r_flat.extend_from_slice(e);
        }
        let mut q0 = vec![0u64; pc.t0 as usize];
        let mut h = std::ptr::null_mut();
        with_tr::<E, F>(tr, |trc| unsafe {
            c2p_gpu_tail_begin(
                seed.0,
                &pc,
                ell_max,
                layer,
                salted as u32,
                d_h,
                r_flat.as_ptr(),
                trc,
                q0.as_mut_ptr(),
                &mut h,
            )
        })?;
        Ok(Self { h, q0, _seed: PhantomData })
    }

    pub fn q0(&self) -> &[u64] {
        &self.q0
    }

    /// Push packed base-leaf records for 1 external `RowStream` commitment at `stretch`.
    /// Records correspond to `sorted_unique(q0 >> stretch)`; C++ expands duplicate draws
    /// automatically when `keep_dup_leaves` is active (`0xF6`).
    pub fn push_base_raw(&mut self, stretch: u32, raw: &[u8]) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_tail_push_base_raw(self.h, stretch, raw.as_ptr(), raw.len()) })
    }

    /// Push base-leaf openings for a `GpuCommitment` (registration mask 13) at `stretch`.
    pub fn push_base_gcommit(&mut self, mask: &GpuCommitment<'_>, stretch: u32) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_tail_push_base_gcommit(self.h, mask.h, stretch) })
    }

    /// Run T9-T11 tail folding and return wire items 3-8. Consumes the runner.
    pub fn finish<E: ChallengeField, F: FsChain>(mut self, tr: &mut F) -> Result<Vec<u8>, GpuError> {
        let mut out = std::ptr::null_mut();
        let mut len = 0usize;
        with_tr::<E, F>(tr, |trc| unsafe { c2p_gpu_tail_finish(self.h, trc, &mut out, &mut len) })?;
        let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        unsafe { c2p_gpu_bytes_free(out) };
        let h = std::mem::replace(&mut self.h, std::ptr::null_mut());
        if !h.is_null() {
            unsafe { c2p_gpu_tail_free(h) };
        }
        Ok(v)
    }
}

impl Drop for RegTailRun<'_> {
    fn drop(&mut self) {
        if !self.h.is_null() {
            unsafe { c2p_gpu_tail_free(self.h) };
        }
    }
}

/// Calls `f` with a C transcript bound to `tr`; maps a callback failure.
fn with_tr<E: ChallengeField, F: FsChain>(tr: &mut F, f: impl FnOnce(TrC) -> i32) -> Result<(), GpuError> {
    if E::DEGREE != 3 || E::FIELD_ID != 0x474C_0307 {
        return Err(GpuError::Refused("field_id".into()));
    }
    let mut ctx: Ctx<'_, E> = Ctx { tr: tr as &mut dyn FsChain, failed: false, _e: PhantomData };
    let trc = TrC {
        ctx: &mut ctx as *mut Ctx<'_, E> as *mut c_void,
        absorb: cb_absorb::<E>,
        challenge: cb_challenge::<E>,
        index: cb_index::<E>,
    };
    let code = f(trc);
    if ctx.failed {
        return Err(GpuError::Transcript);
    }
    rc(code)
}

fn take_bytes(out: *mut u8, len: usize) -> Vec<u8> {
    let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
    unsafe { c2p_gpu_bytes_free(out) };
    v
}

/// The prefix (10.7 T1-T6) of 1 deferred layer opening (spec v1.4.3 11.7
/// (d) item 2) and its record; `h_l` stays with it (host memory if `spill`,
/// K1) until its group end. Frees and wipes at drop.
pub struct GpuPrefix<'s> {
    h: *mut c_void,
    _seed: PhantomData<&'s GpuSeed>,
}

impl Drop for GpuPrefix<'_> {
    fn drop(&mut self) {
        unsafe { c2p_gpu_prefix_free(self.h) }
    }
}

/// T1-T6 of `coms` (1 layer) on `tr`: the prefix and wire items 0-2. With
/// `p2_main_root` (spec 11.7 (d) item 10 C1), the main commitment (oracle 1)
/// re-committed from the P4 cells must have the P2 root, else a refusal by
/// name before any event.
pub fn open_prefix<'s, E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'s>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &mut F,
    spill: bool,
    p2_main_root: Option<&[u8; 32]>,
) -> Result<(GpuPrefix<'s>, Vec<u8>), GpuError> {
    open_prefix_pc(coms, claims, params_c(p), tr, spill, p2_main_root)
}

/// Test only: [`open_prefix`] with another `final_log` (the defer KATs).
#[cfg(feature = "c2p_test_seed")]
pub fn open_prefix_final_log_for_test<'s, E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'s>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    final_log: u32,
    tr: &mut F,
    spill: bool,
    p2_main_root: Option<&[u8; 32]>,
) -> Result<(GpuPrefix<'s>, Vec<u8>), GpuError> {
    open_prefix_pc(coms, claims, ParamsC { final_log, ..params_c(p) }, tr, spill, p2_main_root)
}

fn open_prefix_pc<'s, E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'s>],
    claims: &[Vec<Claim<E>>],
    pc: ParamsC,
    tr: &mut F,
    spill: bool,
    p2_main_root: Option<&[u8; 32]>,
) -> Result<(GpuPrefix<'s>, Vec<u8>), GpuError> {
    if coms.iter().any(|c| c.model.is_some()) {
        return Err(GpuError::Refused("model seed commitment: not a layer oracle".into()));
    }
    if let Some(r) = p2_main_root {
        if !coms.iter().any(|c| c.cfg.oracle == 1 && c.root == *r) {
            return Err(GpuError::Refused("P4 main cells differ from the P2 root".into()));
        }
    }
    let (cc, _points) = claims_c(coms, claims)?;
    let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
    let (mut ph, mut out, mut len) = (std::ptr::null_mut(), std::ptr::null_mut(), 0usize);
    with_tr::<E, F>(tr, |trc| unsafe {
        c2p_gpu_prefix(hs.as_ptr(), hs.len(), cc.as_ptr(), cc.len(), &pc, trc, spill as u32, &mut ph, &mut out, &mut len)
    })?;
    Ok((GpuPrefix { h: ph, _seed: PhantomData }, take_bytes(out, len)))
}

/// `n_g = 1` from a prefix: T7-T11 on its own `h` (wire items 3-8). With
/// the prefix wire this is the bytes of [`open`].
pub fn prefix_rest<E: ChallengeField, F: FsChain>(
    pf: &GpuPrefix<'_>,
    coms: &[&GpuCommitment<'_>],
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
    let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
    with_tr::<E, F>(tr, |trc| unsafe { c2p_gpu_prefix_rest(pf.h, hs.as_ptr(), hs.len(), trc, &mut out, &mut len) })?;
    Ok(take_bytes(out, len))
}

/// The group end of `n_g >= 2` deferred layers (spec v1.4.3 11.7 (d) item
/// 3): E1-E5 and T7, T8 at [`group_end_begin`], the base openings of each
/// layer in ascending `l` at [`GpuGroupEnd::base`] (its commitments rebuilt,
/// roots asserted), T9-T11 at [`GpuGroupEnd::finish`].
pub struct GpuGroupEnd<'a> {
    h: *mut c_void,
    _p: PhantomData<&'a GpuPrefix<'a>>,
}

impl Drop for GpuGroupEnd<'_> {
    fn drop(&mut self) {
        unsafe { c2p_gpu_group_end_free(self.h) }
    }
}

/// Start the group end on the chain of `l_b` (`pfs` in ascending `l`, so
/// `l_b` first), right after the prefix of `l_b`.
pub fn group_end_begin<'a, E: ChallengeField, F: FsChain>(
    pfs: &[&'a GpuPrefix<'a>],
    tr: &mut F,
) -> Result<GpuGroupEnd<'a>, GpuError> {
    let hs: Vec<*mut c_void> = pfs.iter().map(|p| p.h).collect();
    let mut g = std::ptr::null_mut();
    with_tr::<E, F>(tr, |trc| unsafe { c2p_gpu_group_end_begin(hs.as_ptr(), hs.len(), trc, &mut g) })?;
    Ok(GpuGroupEnd { h: g, _p: PhantomData })
}

impl GpuGroupEnd<'_> {
    /// Base openings of layer `s` of the group (0-based, ascending `l`).
    pub fn base(&mut self, s: usize, coms: &[&GpuCommitment<'_>]) -> Result<(), GpuError> {
        let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
        rc(unsafe { c2p_gpu_group_end_base(self.h, s, hs.as_ptr(), hs.len()) })
    }

    /// T9-T11; the group-end wire (end-reduction rounds, `w` values, then
    /// 10.7 wire items 3-8).
    pub fn finish<E: ChallengeField, F: FsChain>(&mut self, tr: &mut F) -> Result<Vec<u8>, GpuError> {
        let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
        with_tr::<E, F>(tr, |trc| unsafe { c2p_gpu_group_end_finish(self.h, trc, &mut out, &mut len) })?;
        Ok(take_bytes(out, len))
    }
}

type ClaimsC = (Vec<ClaimC>, Vec<Vec<u64>>);

fn claims_c<E: ChallengeField>(coms: &[&GpuCommitment<'_>], claims: &[Vec<Claim<E>>]) -> Result<ClaimsC, GpuError> {
    if claims.len() != coms.len() {
        return Err(GpuError::Refused("commitment count".into()));
    }
    if claims.iter().flatten().any(|c| c.point.len() != c.slot.log_size as usize) {
        return Err(GpuError::Refused("slot size or point length".into()));
    }
    let coords = |e: &E| -> [u64; 3] {
        let c = e.coords();
        [canon(c[0]), canon(c[1]), canon(c[2])]
    };
    let points: Vec<Vec<u64>> =
        claims.iter().flatten().map(|c| c.point.iter().flat_map(|e| coords(e)).collect()).collect();
    let mut cc = Vec::new();
    let mut k = 0usize;
    for (x, cs) in claims.iter().enumerate() {
        for c in cs {
            cc.push(ClaimC {
                x: x as u32,
                log_size: c.slot.log_size,
                offset: c.slot.offset,
                point: points[k].as_ptr(),
                npoint: c.point.len() as u64,
                value: coords(&c.value),
            });
            k += 1;
        }
    }
    Ok((cc, points))
}

fn open_pc<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    pc: ParamsC,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    if coms.iter().any(|c| c.model.is_some()) {
        return Err(GpuError::Refused("model seed commitment: open it with open_end_with_model_seed".into()));
    }
    open_pc_in(coms, claims, lin, pc, tr)
}

/// [`open_end`] with the registered model key (F-2, seam S-K): `coms` holds the oracle-5
/// commitment made under `seed` ([`GpuCommitment::commit_model_registered`]), oracle 6 and the
/// mask under fresh seeds. Refused by name: an oracle-5 commitment made under another seed (or
/// none), a model commitment of another oracle, no oracle-5 commitment. The tail salts come from
/// the fresh seed of the other commitments, never from `k_R`.
pub fn open_end_with_model_seed<E: ChallengeField, F: FsChain>(
    seed: &ModelSeed,
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    let h = seed.handle();
    if coms.iter().any(|c| c.model.is_some() && c.cfg.oracle != 5) {
        return Err(GpuError::Refused("model seed: oracle 5 only".into()));
    }
    if coms.iter().any(|c| c.cfg.oracle == 5 && c.model != Some(h)) || !coms.iter().any(|c| c.cfg.oracle == 5) {
        return Err(GpuError::Refused("model seed: oracle 5 not made under this seed".into()));
    }
    open_pc_in(coms, claims, lin, params_c(p), tr)
}

fn open_pc_in<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    pc: ParamsC,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    if E::DEGREE != 3 || E::FIELD_ID != 0x474C_0307 {
        return Err(GpuError::Refused("field_id".into()));
    }
    if claims.len() != coms.len() {
        return Err(GpuError::Refused("commitment count".into()));
    }
    // The C side reads 3 x log_size words per point: the lengths must agree.
    if claims.iter().flatten().any(|c| c.point.len() != c.slot.log_size as usize)
        || lin.iter().flat_map(|l| &l.terms).any(|t| t.point.len() != t.log_size as usize)
    {
        return Err(GpuError::Refused("slot size or point length".into()));
    }
    if lin.iter().flat_map(|l| &l.terms).any(|t| t.x >= coms.len()) {
        return Err(GpuError::Refused("claim commitment".into()));
    }
    let coords = |e: &E| -> [u64; 3] {
        let c = e.coords();
        [canon(c[0]), canon(c[1]), canon(c[2])]
    };
    let points: Vec<Vec<u64>> =
        claims.iter().flatten().map(|c| c.point.iter().flat_map(|e| coords(e)).collect()).collect();
    let mut cc = Vec::new();
    let mut k = 0usize;
    for (x, cs) in claims.iter().enumerate() {
        for c in cs {
            cc.push(ClaimC {
                x: x as u32,
                log_size: c.slot.log_size,
                offset: c.slot.offset,
                point: points[k].as_ptr(),
                npoint: c.point.len() as u64,
                value: coords(&c.value),
            });
            k += 1;
        }
    }
    let lpoints: Vec<Vec<Vec<u64>>> =
        lin.iter().map(|l| l.terms.iter().map(|t| t.point.iter().flat_map(|e| coords(e)).collect()).collect()).collect();
    let lterms: Vec<Vec<LinTermC>> = lin
        .iter()
        .zip(&lpoints)
        .map(|(l, pts)| {
            l.terms
                .iter()
                .zip(pts)
                .map(|(t, pt)| LinTermC {
                    x: t.x as u32,
                    log_size: t.log_size,
                    offset: t.offset,
                    point: pt.as_ptr(),
                    npoint: t.point.len() as u64,
                    coef: coords(&t.coef),
                })
                .collect()
        })
        .collect();
    let lc: Vec<LinClaimC> = lin
        .iter()
        .zip(&lterms)
        .map(|(l, ts)| LinClaimC { terms: ts.as_ptr(), nterms: ts.len() as u64, value: coords(&l.value) })
        .collect();
    let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
    let mut ctx: Ctx<'_, E> = Ctx { tr: tr as &mut dyn FsChain, failed: false, _e: PhantomData };
    let trc = TrC {
        ctx: &mut ctx as *mut Ctx<'_, E> as *mut c_void,
        absorb: cb_absorb::<E>,
        challenge: cb_challenge::<E>,
        index: cb_index::<E>,
    };
    let mut out = std::ptr::null_mut();
    let mut len = 0usize;
    let code = unsafe {
        c2p_gpu_open_lin(hs.as_ptr(), hs.len(), cc.as_ptr(), cc.len(), lc.as_ptr(), lc.len(), &pc, trc, &mut out, &mut len)
    };
    if ctx.failed {
        return Err(GpuError::Transcript);
    }
    rc(code)?;
    let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
    unsafe { c2p_gpu_bytes_free(out) };
    Ok(v)
}

/// Return-code decoder for explicit-stream C entries (`c2p_gpu_msc_masks_on`, `c2p_gpu_scal_pack_on`).
#[cfg(feature = "cuda_kernels")]
fn stream_rc(name: &str, code: i32) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    let msg = last_error();
    let kind = match code {
        1 => "bad shape",
        2 => "tmp_words < 4*(qmax+1)",
        3 => "dst_words too small",
        4 => "cudaStreamPerThread refused",
        5 => "CUDA error",
        _ => "unexpected rc",
    };
    if msg.is_empty() {
        Err(format!("{name}: {kind} (rc {code})"))
    } else {
        Err(format!("{name}: {kind} (rc {code}): {msg}"))
    }
}
