use std::cell::RefCell;
#[cfg(feature = "cuda_kernels")]
use std::collections::BTreeMap;

use zkml_reduction::fasr_next::n3_iface::N3LayerSite;
use zkml_reduction::fasr_next::n3_slot0::mode_t::N3_MG_LAYER15_RS_GROUP;
use zkml_reduction::fasr_next::n3_slot0::mode_t::{
    derive_layer15_n3_masks, tie_shape, N3_OPTA_RB_COUNT, N3_OPTA_RB_FIRST, N3_OPTA_RB_TIE_FRAMES,
    N3_OPTA_RS_COUNT, N3_OPTA_RS_FIRST, Q_N3_BAND0_FIRST, Q_N3_BAND0_LAST,
};
use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
    bind_shape_v2, bind_shape_x0, derive_layer15_n3_v2_mask_words, n3_main_col_offset_at,
    tie_shape_x0, ND_PROD_V2, NS_MAX_V2, NS_MIN_V2, NS_PROD_V2, N3_V2_SITE0_RS_COUNT, N_O1_COLS_V2,
};
use zkml_reduction::skel::mask_slot::{
    active_oend_stmt_byte, n3_main15_base, n3_main15_col_offset, oen3a_rel_cell,
    oend_scal_cells, slot_base_checked, NAME_N3_MAIN15_ROOM, N3_MAIN15_DATA_COLS,
    N3_MG_X2_RS_GROUP, N3_MZ_X2_RS_GROUP, N3_RG_RB_FRAMES, N3_RG_RB_FRAME_FIRST,
    N3_RG_ROOT_RS_GROUP, N3_V2_SITE0_RS_FIRST, N3_V7_SITE1_ALIGN_PAD_RS, N3_V7_SITE1_BLOCK_FRAMES,
    N3_V7_SITE1_BLOCK_RS_FIRST, N3_V7_U_INST_SCAL, OEN3A_CELLS, OEND_V7_N3_U_COUNT,
    OEND_V7_N3_U_REL_END, OEND_V7_N3_U_REL_FIRST, OEX0_RTIE_ALIGN_PAD_FIRST, OEX0_RTIE_REL_FIRST,
    OEX0_SC_ALIGN_PAD_FIRST, OEX0_SC_BIG_COUNT, OEX0_SC_REL_END, OEX0_SC_REL_FIRST,
    OEX0_SC_REL_SCAL_FIRST, OEX0_SC_REL_SMALL_FIRST, OEX0_SC_SCAL_COUNT, OEX0_SC_SMALL_COUNT,
    ROUND_FRAME, R_B_CELLS, R_B_START, R_S_CELLS, R_S_START, X0_SC_INST_SCAL, X0_SC_INST_UB,
    X0_SC_INST_UT,
};
use zkml_reduction::skel::msc_prove::{mask_counter, mask_value_in};
use zkml_reduction::wipe::SecretVec;
use zkml_verifier::fasr_next::{is_v6_exact, is_v6zk, is_v7zk};

#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::ak3_msc::SecSlice;

/// Secret-class note (C5): `cols_dev` holds `11 * 2^ns` Goldilocks base-field words (columns
/// `A1..=A_sq` of layer `L - 1`) exclusively in `Class::Secret` (`SecSlice`, non-pooled,
/// memset-zeroed + stream-synced on drop and unwind). Never copied back to the host.
#[cfg(feature = "cuda_kernels")]
struct StagedMain15 {
    stmt: u8,
    layer: u32,
    ns: u32,
    cols_dev: SecSlice,
    stream: Stream,
}

/// Secret-class note (C5 / H4): Option A W0B-1 layer-15 mask words (`28 * 4 = 112` R-S words at
/// groups `16,356..16,384` and `35 * 32 = 1,120` R-B words at frames `12,253..12,288`) held
/// exclusively in `Class::Secret` `SecSlice`s on device, scrubbed on drop and unwind.
#[cfg(feature = "cuda_kernels")]
struct StagedLayer15Masks {
    stmt: u8,
    layer: u32,
    rs_dev: SecSlice,
    rb_dev: SecSlice,
    stream: Stream,
}

#[cfg(feature = "cuda_kernels")]
struct StagedLayerV7 {
    stmt: u8,
    ns: u32,
    cols_x3_dev: SecSlice,
    cols_x2_dev: SecSlice,
    rb_x3_dev: SecSlice,
    rs_x3_dev: SecSlice,
    rb_x2_dev: SecSlice,
    rs_x2_dev: SecSlice,
    stream: Stream,
}

#[cfg(feature = "cuda_kernels")]
impl StagedLayerV7 {
    fn scrub_all(&mut self, tag: &str) {
        latch_scrub(self.cols_x3_dev.scrub_now(), tag);
        latch_scrub(self.cols_x2_dev.scrub_now(), tag);
        latch_scrub(self.rb_x3_dev.scrub_now(), tag);
        latch_scrub(self.rs_x3_dev.scrub_now(), tag);
        latch_scrub(self.rb_x2_dev.scrub_now(), tag);
        latch_scrub(self.rs_x2_dev.scrub_now(), tag);
    }
}

#[cfg(feature = "cuda_kernels")]
thread_local! {
    static STAGED_MAIN15: RefCell<Option<StagedMain15>> = const { RefCell::new(None) };
    static STAGED_MASKS15: RefCell<Option<StagedLayer15Masks>> = const { RefCell::new(None) };
    static STAGED_V7: RefCell<BTreeMap<u32, StagedLayerV7>> = const { RefCell::new(BTreeMap::new()) };
}

/// Secret-class note (C5): host staging of the `0xF7` `O_end` Mode T / `x0` SC mask bands
/// (`OE-X0SC` `[245_504..246_640)` + `OEND_V7_N3_U` `[246_640..246_772)`) held in `SecretVec<u64>`,
/// zeroed on drop and unwind via `wipe::vec`.
struct StagedOendV7 {
    stmt: u8,
    big_words: SecretVec<u64>,
    small_words: SecretVec<u64>,
    scal_words: SecretVec<u64>,
    n3_u_words: SecretVec<u64>,
}

/// Secret-class note (C5): host staging of the `O_end` `n3` band (`q = 1394` active `m_col[0]`,
/// reserved `q = 1393, 1395..=1404`, plus reserved `OE-N3A`) held in `SecretVec<u64>`, zeroed
/// on drop and unwind via `wipe::vec`.
struct StagedOend {
    stmt: u8,
    /// `12 * 4 = 48` words for `q = 1393..=1404` (`q = 1394` holds `m_col[0]`; others fresh uniform).
    n3_band_words: SecretVec<u64>,
    /// `4` words for reserved `OE-N3A` (fresh uniform words).
    n3a_words: SecretVec<u64>,
}

thread_local! {
    static STAGED_OEND: RefCell<Option<StagedOend>> = const { RefCell::new(None) };
    static STAGED_OEND_V7: RefCell<Option<StagedOendV7>> = const { RefCell::new(None) };
    #[cfg(any(test, feature = "c2p_test_seed"))]
    static SKIP_CLEAR_MUTANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// W3 M6 test-only mutant toggle: makes `prove_entry_clear` a no-op so the failing skip-scrub
/// control proves the unwind-scrub check catches an omitted clear.
#[cfg(any(test, feature = "c2p_test_seed"))]
pub fn set_skip_clear_for_test(skip: bool) {
    let _ = SKIP_CLEAR_MUTANT.try_with(|c| c.set(skip));
}

/// Refusal name of a failed device scrub of a staged Secret N3 buffer (P2-B, T39 C2).
pub use zkml_reduction::fasr_next::n3_iface::NAME_N3_GPU_SCRUB_FAIL;

/// A device scrub of a staged Secret N3 buffer: a failure is logged AND latched (sticky), then
/// refused at proof end by [`gpu_scrub_gate`] (P2-B). Never swallows the error.
#[cfg(feature = "cuda_kernels")]
fn latch_scrub<E: std::fmt::Display>(r: Result<(), E>, what: &str) {
    if let Err(e) = r {
        eprintln!("[N3_FILL] {what} scrub error: {e}");
        zkml_reduction::fasr_next::n3_iface::gpu_scrub_latch_set(&format!("{what}: {e}"));
    }
}

/// Prove entry (`ProofGuard::new`): clear the scrub-failure latch of this thread, then scrub any
/// stale staged state (a failure of that scrub latches again and refuses this proof).
pub(super) fn gpu_scrub_entry() {
    zkml_reduction::fasr_next::n3_iface::gpu_scrub_latch_reset();
    prove_entry_clear();
}

/// Proof end, before the proof is released: scrub every staged N3 buffer left on this thread, then
/// refuse by [`NAME_N3_GPU_SCRUB_FAIL`] if any device scrub of this proof failed (sticky latch).
pub fn gpu_scrub_gate() -> Result<(), String> {
    prove_entry_clear();
    zkml_reduction::fasr_next::n3_iface::gpu_scrub_latch_check()
}

/// Drop and scrub the staged `0xF7` per-layer Mode T v2 buffers of `layer` after its final
/// `C2P_MAIN` restore/commit completes (matching `ak3_v6den::drop_layer_fill`).
pub fn drop_layer_v7_fill(layer: u32) {
    #[cfg(feature = "cuda_kernels")]
    let _ = STAGED_V7.try_with(|s| {
        if let Some(mut st) = s.borrow_mut().remove(&layer) {
            st.scrub_all("drop_layer_v7_fill");
        }
    });
    #[cfg(not(feature = "cuda_kernels"))]
    let _ = layer;
}

/// Clear and scrub any staged layer-15 / `0xF7` device columns, layer-slot masks, and `O_end` mask
/// words on this thread (uses `try_with` so thread-exit drop never panics).
pub fn clear_staged() {
    #[cfg(feature = "cuda_kernels")]
    let _ = STAGED_MAIN15.try_with(|s| {
        if let Some(mut st) = s.borrow_mut().take() {
            latch_scrub(st.cols_dev.scrub_now(), "clear_staged main15 cols");
        }
    });
    #[cfg(feature = "cuda_kernels")]
    let _ = STAGED_MASKS15.try_with(|s| {
        if let Some(mut st) = s.borrow_mut().take() {
            latch_scrub(st.rs_dev.scrub_now(), "clear_staged masks15 rs");
            latch_scrub(st.rb_dev.scrub_now(), "clear_staged masks15 rb");
        }
    });
    #[cfg(feature = "cuda_kernels")]
    let _ = STAGED_V7.try_with(|s| {
        let map = std::mem::take(&mut *s.borrow_mut());
        for (_, mut st) in map {
            st.scrub_all("clear_staged v7");
        }
    });
    let _ = STAGED_OEND.try_with(|s| *s.borrow_mut() = None);
    let _ = STAGED_OEND_V7.try_with(|s| *s.borrow_mut() = None);
}

/// Return true if ANY Mode T staged buffer (data cols, Option A / v7 masks, `O_end` words, GPU
/// iface, or staged layer certs) remains live on this thread. Used by W3 M6 unwind-scrub tests.
pub fn has_any_staged_state() -> bool {
    let oend = STAGED_OEND.with(|s| s.borrow().is_some())
        || STAGED_OEND_V7.with(|s| s.borrow().is_some());
    #[cfg(feature = "cuda_kernels")]
    let dev = STAGED_MAIN15.with(|s| s.borrow().is_some())
        || STAGED_MASKS15.with(|s| s.borrow().is_some())
        || STAGED_V7.with(|s| !s.borrow().is_empty())
        || crate::gpu1to1::n3_iface_gpu::has_staged_state();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let dev = dev
        || crate::gpu1to1::n3_mode_t_gpu::has_staged_layer15_cert()
        || crate::gpu1to1::n3_mode_t_gpu::has_staged_layer_v2_certs();
    #[cfg(not(feature = "cuda_kernels"))]
    let dev = false;
    oend || dev
}

/// Stage the 11 layer-15 Mode T data columns (`11 * 2^ns` device `u64` words in `Class::Secret`)
/// for CC-07 `fill_layer_main_dev`. Strictly refused outside exact `0xF6`.
#[cfg(feature = "cuda_kernels")]
pub fn stage_layer_main15_dev(
    stmt: u8,
    layer: u32,
    ns: u32,
    cols_dev: SecSlice,
    stream: Stream,
) -> Result<(), String> {
    if !is_v6zk(stmt) {
        return Err(format!("n3_fill: stage_layer_main15_dev refused outside exact 0xF6 (stmt={stmt:#x})"));
    }
    let col_len = 1usize
        .checked_shl(ns)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: ns {ns} overflow"))?;
    let need = (N3_MAIN15_DATA_COLS as usize)
        .checked_mul(col_len)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: 11 * 2^{ns} overflow"))?;
    if cols_dev.len() != need {
        return Err(format!(
            "{NAME_N3_MAIN15_ROOM}: staged cols_dev len {} != {need} (11 * 2^{ns})",
            cols_dev.len()
        ));
    }
    STAGED_MAIN15.with(|s| {
        if let Some(mut prev) = s.borrow_mut().take() {
            latch_scrub(prev.cols_dev.scrub_now(), "stage_layer_main15_dev previous cols");
        }
        *s.borrow_mut() = Some(StagedMain15 { stmt, layer, ns, cols_dev, stream });
    });
    Ok(())
}

/// Pack `W0B-7` Option A layer-15 masks derived from `layer15_mask_seed` under `"fasr.zf.n3t.v1"`
/// into canonical `R-S` (`28 * 4 = 112` words) and `R-B` (`35 * 32 = 1,120` words) `SecretVec`s,
/// matching `masked_arm::block` cell layout (`cell[e + 2^ne * t] = c_e[t]`). All intermediate
/// buffers are scrubbed `SecretVec<u64>`s (zero plain stack copies).
pub fn pack_layer15_opta_masks(
    layer15_mask_seed: &[u8; 32],
) -> Result<(SecretVec<u64>, SecretVec<u64>), String> {
    let (rs, rb) = derive_layer15_n3_masks(layer15_mask_seed)?;
    let mut rs_words = SecretVec::new(vec![0u64; (N3_OPTA_RS_COUNT * 4) as usize]);
    for g in 0..(N3_OPTA_RS_COUNT as usize) {
        rs_words[g * 4] = rs[g * 3];
        rs_words[g * 4 + 1] = rs[g * 3 + 1];
        rs_words[g * 4 + 2] = rs[g * 3 + 2];
        rs_words[g * 4 + 3] = 0;
    }
    let mut rb_words = SecretVec::new(vec![0u64; (N3_OPTA_RB_COUNT * ROUND_FRAME) as usize]);
    for f in 0..(N3_OPTA_RB_COUNT as usize) {
        let base = f * (ROUND_FRAME as usize);
        let src = f * 18;
        if (f as u64) < N3_OPTA_RB_TIE_FRAMES {
            // U_TIE: deg <= 3 -> ne = 2 (stride 4 per ext3 limb).
            let max_e = if f + 2 < N3_OPTA_RB_TIE_FRAMES as usize { 2 } else { 3 };
            for e in 0..=max_e {
                for t in 0..3 {
                    rb_words[base + e + 4 * t] = rb[src + 3 * e + t];
                }
            }
        } else {
            // U_BIND: deg = 5 -> ne = 3 (stride 8 per ext3 limb).
            for e in 0..=5 {
                for t in 0..3 {
                    rb_words[base + e + 8 * t] = rb[src + 3 * e + t];
                }
            }
        }
    }
    Ok((rs_words, rb_words))
}

/// Stage the H4 Option A W0B-1 layer-15 masks (`R-S` `16,356..16,384` + `R-B` `12,253..12,288`)
/// onto device `SecSlice`s (`Class::Secret`) for `fill_layer_main_dev`. Strictly refused off `0xF6`.
#[cfg(feature = "cuda_kernels")]
pub fn stage_layer15_opta_masks(
    stmt: u8,
    layer: u32,
    layer15_mask_seed: &[u8; 32],
    stream: Stream,
) -> Result<(), String> {
    if !is_v6zk(stmt) {
        return Err(format!("n3_fill: stage_layer15_opta_masks refused outside exact 0xF6 (stmt={stmt:#x})"));
    }
    let (rs_host, rb_host) = pack_layer15_opta_masks(layer15_mask_seed)?;
    let rs_dev = SecSlice::from_host(&rs_host, stream)
        .map_err(|e| format!("n3_fill: upload W0B-1 R-S masks: {e}"))?;
    let rb_dev = SecSlice::from_host(&rb_host, stream)
        .map_err(|e| format!("n3_fill: upload W0B-1 R-B masks: {e}"))?;
    // `rs_host` and `rb_host` are `SecretVec<u64>`, zeroed immediately on drop here.
    STAGED_MASKS15.with(|s| {
        if let Some(mut prev) = s.borrow_mut().take() {
            latch_scrub(prev.rs_dev.scrub_now(), "stage masks15 previous rs");
            latch_scrub(prev.rb_dev.scrub_now(), "stage masks15 previous rb");
        }
        *s.borrow_mut() = Some(StagedLayer15Masks { stmt, layer, rs_dev, rb_dev, stream });
    });
    Ok(())
}

thread_local! {
    /// Diag `ZKML_OEND_CLAIMCHK`: a copy of Mode T column 0 (the `Rs` column of XCLOSE_B[0]).
    static DIAG_RS: RefCell<Option<SecretVec<u64>>> = const { RefCell::new(None) };
}

/// Diag `ZKML_OEND_CLAIMCHK` (DEV, off by default, never in a row of record): keep a copy of Mode T
/// column 0 until `O_end`. Secret-class note: the copy is a `SecretVec` (zeroed on drop and unwind),
/// read once by [`diag_take_rs`]; no value is printed.
pub fn diag_stash_rs(col0: &[u64]) {
    if crate::gpu1to1::t39b_c6_notes::oend_claimchk_on() {
        DIAG_RS.with(|d| *d.borrow_mut() = Some(SecretVec::new(col0.to_vec())));
    }
}

/// The stashed Mode T column 0, taken once.
pub fn diag_take_rs() -> Option<SecretVec<u64>> {
    DIAG_RS.with(|d| d.borrow_mut().take())
}

/// Stage the `O_end` `n3` band (`q = 1393..=1404`, where `q = 1394` holds `m_col[0]` and reserved
/// groups hold fresh uniform words) plus `OE-N3A` (`4` fresh uniform words) for [`n3_oend_slot_fill`].
/// Refused outside exact `0xF6`.
pub fn stage_oend_masks(
    stmt: u8,
    n3_band_words: SecretVec<u64>,
    n3a_words: SecretVec<u64>,
) -> Result<(), String> {
    if !is_v6zk(stmt) {
        return Err(format!("n3_fill: stage_oend_masks refused outside exact 0xF6 (stmt={stmt:#x})"));
    }
    if n3_band_words.len() != 12 * 4 {
        return Err(format!("n3_fill: n3_band_words len {} != 48", n3_band_words.len()));
    }
    if n3a_words.len() != OEN3A_CELLS as usize {
        return Err(format!("n3_fill: n3a_words len {} != {OEN3A_CELLS}", n3a_words.len()));
    }
    STAGED_OEND.with(|s| {
        *s.borrow_mut() = Some(StagedOend { stmt, n3_band_words, n3a_words });
    });
    Ok(())
}

/// Derive a site-specific 32-byte `"fasr.zf.n3t.v2"` seed from `layer_seed` for `(X3 | X2)`,
/// byte-identical to `n3_mode_t_gpu::site_v2_mask_seed`.
pub fn site_v2_mask_seed_bytes(layer_seed: &[u8; 32], site: N3LayerSite) -> SecretVec<u8> {
    let tag: &[u8] = match site {
        N3LayerSite::X3 => b"fasr.zf.n3t.v2.site.x3",
        N3LayerSite::X2 => b"fasr.zf.n3t.v2.site.x2",
    };
    zkml_reduction::wipe::keyed_blake3_32(layer_seed, tag)
}

/// Pack one `0xF7` Mode T v2 site's masks from `site_mask_seed` under `"fasr.zf.n3t.v2"` into
/// canonical `R-S` (`108 * 4 = 432` words: `M_Z` at slot 0, `M_COL[1..=107]` at slots `1..=107`)
/// and 35 round frames (`35 * 32 = 1,120` words, matching `round_block_cv`: stride 4 for
/// `deg <= 3` and stride 8 for `deg >= 4`, including `U_B` rounds `9..12` having `deg == 3`).
pub fn pack_layer_v2_site_masks(
    site_mask_seed: &[u8; 32],
) -> Result<(SecretVec<u64>, SecretVec<u64>), String> {
    let mw = derive_layer15_n3_v2_mask_words(site_mask_seed)?;
    let n_rs = N3_V2_SITE0_RS_COUNT as usize;
    let mut rs_words = SecretVec::new(vec![0u64; n_rs * 4]);
    for g in 0..n_rs {
        rs_words[4 * g] = mw.rs_site0[3 * g];
        rs_words[4 * g + 1] = mw.rs_site0[3 * g + 1];
        rs_words[4 * g + 2] = mw.rs_site0[3 * g + 2];
        rs_words[4 * g + 3] = 0;
    }
    let tie_degs = tie_shape(ND_PROD_V2, NS_PROD_V2).degs();
    let bind_degs = bind_shape_v2(NS_PROD_V2).degs_vec();
    let total_frames = tie_degs.len() + bind_degs.len();
    if total_frames != N3_OPTA_RB_COUNT as usize {
        return Err(format!("n3_fill: v2 site frame count {total_frames} != {N3_OPTA_RB_COUNT}"));
    }
    let mut rb_words = SecretVec::new(vec![0u64; total_frames * (ROUND_FRAME as usize)]);
    for (f, &d) in tie_degs.iter().chain(bind_degs.iter()).enumerate() {
        let base = f * (ROUND_FRAME as usize);
        let src = f * 18;
        let stride = if d >= 4 { 8 } else { 4 };
        for e in 0..=d {
            for t in 0..3 {
                rb_words[base + e + stride * t] = mw.rb[src + 3 * e + t];
            }
        }
    }
    Ok((rs_words, rb_words))
}

#[cfg(feature = "cuda_kernels")]
pub fn stage_layer_v7_dev(
    stmt: u8,
    layer: u32,
    ns: u32,
    cols_x3_107: &DevBuf<u64>,
    cols_x2_107: &DevBuf<u64>,
    layer_seed: &[u8; 32],
    stream: Stream,
) -> Result<(), String> {
    if !is_v7zk(stmt) {
        return Err(format!("n3_fill: stage_layer_v7_dev refused off 0xF7 (stmt={stmt:#x})"));
    }
    if !(NS_MIN_V2 as u32..=NS_MAX_V2 as u32).contains(&ns) {
        return Err(format!("n3_fill: stage_layer_v7_dev bad ns={ns}"));
    }
    let rows = 1usize
        .checked_shl(ns)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: v7 ns {ns} overflow"))?;
    let need = N_O1_COLS_V2
        .checked_mul(rows)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: v7 107 * 2^{ns} overflow"))?;
    if cols_x3_107.class() != Class::Secret
        || cols_x2_107.class() != Class::Secret
        || cols_x3_107.len() < need
        || cols_x2_107.len() < need
    {
        return Err(format!(
            "{NAME_N3_MAIN15_ROOM}: v7 staged cols must be Class::Secret with >= {need} words (got {}, {})",
            cols_x3_107.len(),
            cols_x2_107.len()
        ));
    }
    let mut cols_x3_dev = SecSlice::zeroed_on(need, stream)
        .map_err(|e| format!("n3_fill: v7 alloc x3 cols: {e}"))?;
    let mut cols_x2_dev = SecSlice::zeroed_on(need, stream)
        .map_err(|e| format!("n3_fill: v7 alloc x2 cols: {e}"))?;
    // SAFETY: source DevBufs and destination SecSlices both hold >= `need` device words on `stream`.
    let rc_x3 = unsafe {
        crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(
            cols_x3_dev.as_mut_ptr(),
            cols_x3_107.ptr(),
            need,
            stream.raw(),
        )
    };
    if rc_x3 != 0 {
        let _ = cols_x3_dev.scrub_now();
        let _ = cols_x2_dev.scrub_now();
        return Err(format!("n3_fill: v7 d2d clone x3 cols failed rc={rc_x3}"));
    }
    let rc_x2 = unsafe {
        crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(
            cols_x2_dev.as_mut_ptr(),
            cols_x2_107.ptr(),
            need,
            stream.raw(),
        )
    };
    if rc_x2 != 0 {
        let _ = cols_x3_dev.scrub_now();
        let _ = cols_x2_dev.scrub_now();
        return Err(format!("n3_fill: v7 d2d clone x2 cols failed rc={rc_x2}"));
    }

    let seed_x3_v = site_v2_mask_seed_bytes(layer_seed, N3LayerSite::X3);
    let seed_x2_v = site_v2_mask_seed_bytes(layer_seed, N3LayerSite::X2);
    let seed_x3: &[u8; 32] = seed_x3_v[..].try_into().map_err(|_| "n3_fill: x3 seed len".to_string())?;
    let seed_x2: &[u8; 32] = seed_x2_v[..].try_into().map_err(|_| "n3_fill: x2 seed len".to_string())?;
    let (rs_x3_h, rb_x3_h) = pack_layer_v2_site_masks(seed_x3)?;
    let (rs_x2_h, rb_x2_h) = pack_layer_v2_site_masks(seed_x2)?;

    let rb_x3_dev = SecSlice::from_host(&rb_x3_h, stream)
        .map_err(|e| format!("n3_fill: v7 upload x3 rb: {e}"))?;
    let rs_x3_dev = SecSlice::from_host(&rs_x3_h, stream)
        .map_err(|e| format!("n3_fill: v7 upload x3 rs: {e}"))?;
    let rb_x2_dev = SecSlice::from_host(&rb_x2_h, stream)
        .map_err(|e| format!("n3_fill: v7 upload x2 rb: {e}"))?;
    let rs_x2_dev = SecSlice::from_host(&rs_x2_h, stream)
        .map_err(|e| format!("n3_fill: v7 upload x2 rs: {e}"))?;

    STAGED_V7.with(|s| {
        let mut g = s.borrow_mut();
        if let Some(mut prev) = g.insert(
            layer,
            StagedLayerV7 {
                stmt,
                ns,
                cols_x3_dev,
                cols_x2_dev,
                rb_x3_dev,
                rs_x3_dev,
                rb_x2_dev,
                rs_x2_dev,
                stream,
            },
        ) {
            prev.scrub_all("stage_layer_v7_dev previous");
        }
    });
    Ok(())
}

/// Derive and stage `0xF7` `O_end` Mode T / `x0` SC mask bands (`OE-X0SC` `[245_504..246_640)` +
/// `OEND_V7_N3_U` `[246_640..246_772)`) from `oend_seed` for explicit `(nd, ns)` dimensions.
pub fn stage_oend_v7_from_seed_dims(
    stmt: u8,
    layers: u32,
    nd: usize,
    ns: usize,
    oend_seed: &[u8; 32],
) -> Result<(), String> {
    if !is_v7zk(stmt) {
        return Err(format!("n3_fill: stage_oend_v7_from_seed refused off 0xF7 (stmt={stmt:#x})"));
    }
    if layers == 0 || (2 * layers as usize + 1) > OEND_V7_N3_U_COUNT {
        return Err(format!("n3_fill: stage_oend_v7_from_seed bad layers={layers}"));
    }
    if nd == 0 || nd > ND_PROD_V2 || !(NS_MIN_V2..=NS_MAX_V2).contains(&ns) {
        return Err(format!("n3_fill: stage_oend_v7_from_seed bad dims nd={nd} ns={ns}"));
    }
    let mut big_words = SecretVec::new(vec![0u64; (OEX0_SC_BIG_COUNT * 32) as usize]);
    let mut small_words = SecretVec::new(vec![0u64; (OEX0_SC_SMALL_COUNT * 16) as usize]);
    let mut big_idx = 0usize;
    let mut small_idx = 0usize;

    let tie_degs = tie_shape_x0(nd, ns).degs;
    let bind_degs = bind_shape_x0(ns).degs;
    for (inst, degs) in [(X0_SC_INST_UT, &tie_degs), (X0_SC_INST_UB, &bind_degs)] {
        for (j, &d) in degs.iter().enumerate() {
            if d >= 4 {
                if big_idx >= OEX0_SC_BIG_COUNT as usize {
                    return Err("n3_fill: OE-X0SC big block overflow".into());
                }
                let base = big_idx * 32;
                big_idx += 1;
                for e in 0..=d {
                    for t in 0..3usize {
                        let ctr = mask_counter(degs, j, e, t)?;
                        big_words[base + e + 8 * t] = mask_value_in(oend_seed, 0, inst, ctr);
                    }
                }
            } else {
                if small_idx >= OEX0_SC_SMALL_COUNT as usize {
                    return Err("n3_fill: OE-X0SC small block overflow".into());
                }
                let base = small_idx * 16;
                small_idx += 1;
                for e in 0..=d {
                    for t in 0..3usize {
                        let ctr = mask_counter(degs, j, e, t)?;
                        small_words[base + e + 4 * t] = mask_value_in(oend_seed, 0, inst, ctr);
                    }
                }
            }
        }
    }

    let mut scal_words = SecretVec::new(vec![0u64; (OEX0_SC_SCAL_COUNT * 4) as usize]);
    for idx in 0..(OEX0_SC_SCAL_COUNT as usize) {
        for t in 0..3usize {
            scal_words[4 * idx + t] = mask_value_in(oend_seed, 0, X0_SC_INST_SCAL, (3 * idx + t) as u64);
        }
        scal_words[4 * idx + 3] = 0;
    }

    let mut n3_u_words = SecretVec::new(vec![0u64; OEND_V7_N3_U_COUNT * 4]);
    let active_slots = (2 * layers as usize + 1).min(OEND_V7_N3_U_COUNT);
    for slot in 0..active_slots {
        for t in 0..3usize {
            n3_u_words[4 * slot + t] = mask_value_in(oend_seed, 0, N3_V7_U_INST_SCAL, (3 * slot + t) as u64);
        }
        n3_u_words[4 * slot + 3] = 0;
    }

    STAGED_OEND_V7.with(|s| {
        *s.borrow_mut() = Some(StagedOendV7 { stmt, big_words, small_words, scal_words, n3_u_words });
    });
    Ok(())
}

pub fn stage_oend_v7_from_seed(stmt: u8, layers: u32, oend_seed: &[u8; 32]) -> Result<(), String> {
    stage_oend_v7_from_seed_dims(stmt, layers, ND_PROD_V2, NS_PROD_V2, oend_seed)
}

/// Compute and assert the exact C1 + C5 write bounds `[base, B)` for all 11 Mode T columns on
/// `C2P_MAIN(layer)` from runtime `(log_n, data_end, ns)`.
pub fn checked_main15_ranges(log_n: u32, data_end: u64, ns: u32) -> Result<(u64, u64, [u64; 11]), String> {
    let slot_b = slot_base_checked(log_n)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: log_n {log_n} has no layer mask slot"))?;
    let base = n3_main15_base(log_n, data_end, ns)?;
    let col_len = 1u64
        .checked_shl(ns)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: ns {ns} shift overflow"))?;
    let total = N3_MAIN15_DATA_COLS
        .checked_mul(col_len)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: total cells overflow"))?;
    assert!(
        base >= data_end,
        "C5 write-range violation: N3 base {base} < runtime data_end {data_end}"
    );
    assert!(
        base.checked_add(total) == Some(slot_b),
        "C5 write-range violation: N3 end {} != slot_base(log_n={log_n}) {slot_b}",
        base.saturating_add(total)
    );
    let mut offs = [0u64; 11];
    for c in 0..N3_MAIN15_DATA_COLS {
        let off = n3_main15_col_offset(log_n, data_end, ns, c)?;
        assert!(
            off >= base && off + col_len <= slot_b,
            "C5 write-range violation: col {c} range [{off}, {}) outside [{base}, {slot_b})",
            off + col_len
        );
        assert_eq!(
            off % col_len,
            0,
            "C5 alignment violation: col {c} offset {off} not aligned to 2^{ns} ({col_len})"
        );
        offs[c as usize] = off;
    }
    Ok((base, slot_b, offs))
}

/// The layer whose last W0B-1 R-S group is `m_G` (`q = 16,383`).
const MG_LAYER: u32 = 15;

/// Staged W0B-1 R-S words to copy; exact `0xF6` layer 15 leaves out `q = 16,383` (`m_G`), which
/// `t39b_masks::fill_layer_main_dev` writes after this hook.
pub(crate) fn rs_words_kept(stmt: u8, layer: u32) -> Result<u64, String> {
    let rs_len = 4 * N3_OPTA_RS_COUNT;
    if !(is_v6zk(stmt) && layer == MG_LAYER) {
        return Ok(rs_len);
    }
    let last_q = (N3_OPTA_RS_FIRST + N3_OPTA_RS_COUNT).checked_sub(1);
    if N3_OPTA_RS_COUNT == 0 || last_q != Some(N3_MG_LAYER15_RS_GROUP) {
        return Err(format!("n3_fill: layer 15 R-S run ends at q {last_q:?}, not m_G {N3_MG_LAYER15_RS_GROUP}"));
    }
    Ok(rs_len - 4)
}

/// Compute and assert the exact H4 write ranges for W0B-1 layer-slot masks strictly inside
/// `[B, B + 2^19)`, strictly disjoint from all `scatter_layer_guarded` units and N3 RG bands.
pub fn checked_opta_mask_ranges(log_n: u32) -> Result<(u64, u64, u64, u64), String> {
    let slot_b = slot_base_checked(log_n)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: log_n {log_n} has no layer mask slot"))?;
    let slot_hi = slot_b + (1u64 << 19);
    let rb_rel_first = R_B_START + ROUND_FRAME * N3_OPTA_RB_FIRST;
    let rb_len = ROUND_FRAME * N3_OPTA_RB_COUNT;
    let rb_min_disjoint = R_B_START + ROUND_FRAME * (N3_RG_RB_FRAME_FIRST + N3_RG_RB_FRAMES);
    assert!(
        rb_rel_first >= rb_min_disjoint && rb_rel_first + rb_len == R_B_START + R_B_CELLS,
        "H4 R-B disjointness violation: [{rb_rel_first}, {}) vs min {rb_min_disjoint} / end {}",
        rb_rel_first + rb_len,
        R_B_START + R_B_CELLS
    );
    let rs_rel_first = R_S_START + 4 * N3_OPTA_RS_FIRST;
    let rs_len = 4 * N3_OPTA_RS_COUNT;
    let rs_min_disjoint = R_S_START + 4 * (N3_RG_ROOT_RS_GROUP + 1);
    assert!(
        rs_rel_first >= rs_min_disjoint && rs_rel_first + rs_len == R_S_START + R_S_CELLS,
        "H4 R-S disjointness violation: [{rs_rel_first}, {}) vs min {rs_min_disjoint} / end {}",
        rs_rel_first + rs_len,
        R_S_START + R_S_CELLS
    );
    let rb_abs = slot_b + rb_rel_first;
    let rs_abs = slot_b + rs_rel_first;
    assert!(rb_abs >= slot_b && rb_abs + rb_len <= slot_hi);
    assert!(rs_abs >= slot_b && rs_abs + rs_len <= slot_hi);
    assert!(rb_abs + rb_len <= rs_abs);
    Ok((rb_abs, rb_len, rs_abs, rs_len))
}

/// Device fill hook called at all three `C2P_MAIN(l)` build/restore/redo sites right after
/// `msc_route::scatter_layer_guarded` (CC-07, `src/skel/full.rs:662, 720, 4692`):
/// 1. Copies the 11 staged Mode T columns strictly D2D into `[base, B)`.
/// 2. H4: copies the staged W0B-1 Option A layer-slot masks (`35` R-B frames + `28` R-S groups)
///    strictly D2D inside `[B, B + 2^19)`, asserting disjointness from `scatter_layer_guarded`.
///
/// # Safety
/// `cells_dev` must point to `2^log_n` writable device `u64` words that outlive this call.
#[allow(dead_code)]
pub unsafe fn fill_layer_main_dev(
    layer: u32,
    cells_dev: *mut u64,
    log_n: u32,
    data_end: u64,
) -> Result<usize, String> {
    let stmt = active_oend_stmt_byte();
    if !is_v6zk(stmt) {
        return Ok(0);
    }
    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (layer, cells_dev, log_n, data_end);
        return Ok(0);
    }
    #[cfg(feature = "cuda_kernels")]
    {
        if cells_dev.is_null() {
            return Err("n3_fill: null cells_dev pointer".into());
        }
        let total_cells = 1u64
            .checked_shl(log_n)
            .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: log_n {log_n} overflow"))?;
        if is_v7zk(stmt) {
            return STAGED_V7.with(|s| -> Result<usize, String> {
                let g = s.borrow();
                let Some(st) = g.get(&layer) else {
                    return Ok(0);
                };
                if st.stmt != stmt {
                    return Err(format!("n3_fill: v7 staged stmt {:#x} != active {stmt:#x}", st.stmt));
                }
                let slot_b = slot_base_checked(log_n)
                    .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: log_n {log_n} has no layer mask slot"))?;
                let slot_hi = slot_b + (1u64 << 19);
                assert!(
                    slot_hi <= total_cells,
                    "C5 v7 write-range violation: slot_hi {slot_hi} > 2^{log_n} ({total_cells})"
                );
                let col_len = 1usize << st.ns;
                let mut copied = 0usize;
                for (site, cols_dev) in [(N3LayerSite::X2, &st.cols_x2_dev), (N3LayerSite::X3, &st.cols_x3_dev)] {
                    for c in 0..N_O1_COLS_V2 {
                        let col_off = n3_main_col_offset_at(stmt, site, log_n, data_end, st.ns, c as u64)?;
                        let end_off = col_off
                            .checked_add(col_len as u64)
                            .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: v7 col {c} end overflow"))?;
                        assert!(
                            col_off >= data_end && end_off <= slot_b && end_off <= total_cells,
                            "C5 v7 scatter guard: {site:?} col {c} [{col_off}, {end_off}) outside [{data_end}, {slot_b})"
                        );
                        // SAFETY: `cols_dev` holds `107 * col_len` words and `cells_dev` holds `2^log_n >= end_off`.
                        let src = unsafe { cols_dev.as_ptr().add(c * col_len) };
                        let dst = unsafe { cells_dev.add(col_off as usize) };
                        let rc = unsafe {
                            crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src, col_len, st.stream.raw())
                        };
                        if rc != 0 {
                            return Err(format!("n3_fill: v7 d2d scatter {site:?} col {c} failed rc={rc}"));
                        }
                        copied += col_len;
                    }
                }
                // Site 0 (X3) masks: R-B [12_253..12_288) + R-S [16_246..16_354).
                let rb_x3_abs = slot_b + R_B_START + ROUND_FRAME * N3_OPTA_RB_FIRST;
                let rb_len = (ROUND_FRAME * N3_OPTA_RB_COUNT) as usize;
                let rs_x3_abs = slot_b + R_S_START + 4 * N3_V2_SITE0_RS_FIRST;
                let rs_len = (4 * N3_V2_SITE0_RS_COUNT) as usize;
                // Site 1 (X2) masks: R-S Block32 [15_856..16_136) + R-S [16_138..16_246).
                // Leaves q = 16_136 (align pad) untouched (0) and q = 16_137 / 16_383 owned by t39b_masks.
                let rb_x2_abs = slot_b + R_S_START + 4 * N3_V7_SITE1_BLOCK_RS_FIRST;
                let rb_x2_len = (ROUND_FRAME * N3_V7_SITE1_BLOCK_FRAMES) as usize;
                let rs_x2_abs = slot_b + R_S_START + 4 * N3_MZ_X2_RS_GROUP;
                assert_eq!(rb_x2_len, rb_len);
                assert_eq!(N3_V7_SITE1_BLOCK_RS_FIRST + 8 * N3_V7_SITE1_BLOCK_FRAMES, N3_V7_SITE1_ALIGN_PAD_RS);
                assert_eq!(N3_V7_SITE1_ALIGN_PAD_RS + 1, N3_MG_X2_RS_GROUP);
                assert_eq!(N3_MG_X2_RS_GROUP + 1, N3_MZ_X2_RS_GROUP);
                assert_eq!(N3_MZ_X2_RS_GROUP + N3_V2_SITE0_RS_COUNT, N3_V2_SITE0_RS_FIRST);
                assert!(rb_x3_abs + rb_len as u64 <= slot_b + R_S_START);
                assert!(rs_x3_abs + rs_len as u64 <= slot_b + R_S_START + 4 * N3_MG_LAYER15_RS_GROUP);
                if st.rb_x3_dev.len() != rb_len
                    || st.rs_x3_dev.len() != rs_len
                    || st.rb_x2_dev.len() != rb_x2_len
                    || st.rs_x2_dev.len() != rs_len
                {
                    return Err("n3_fill: v7 staged mask slice lengths mismatch".into());
                }
                for (tag, dst_off, src_ptr, len) in [
                    ("v7 x3 rb", rb_x3_abs, st.rb_x3_dev.as_ptr(), rb_len),
                    ("v7 x3 rs", rs_x3_abs, st.rs_x3_dev.as_ptr(), rs_len),
                    ("v7 x2 rb", rb_x2_abs, st.rb_x2_dev.as_ptr(), rb_x2_len),
                    ("v7 x2 rs", rs_x2_abs, st.rs_x2_dev.as_ptr(), rs_len),
                ] {
                    assert!(dst_off >= slot_b && dst_off + len as u64 <= slot_hi);
                    // SAFETY: all 4 mask regions lie strictly inside `[slot_b, slot_hi) <= 2^log_n`.
                    let rc = unsafe {
                        crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(
                            cells_dev.add(dst_off as usize),
                            src_ptr,
                            len,
                            st.stream.raw(),
                        )
                    };
                    if rc != 0 {
                        return Err(format!("n3_fill: d2d scatter {tag} failed rc={rc}"));
                    }
                    copied += len;
                }
                Ok(copied)
            });
        }
        if !is_v6_exact(stmt) {
            return Ok(0);
        }
        let mut copied = 0usize;

        // 1. Data columns in [base, B).
        copied += STAGED_MAIN15.with(|s| -> Result<usize, String> {
            let g = s.borrow();
            let Some(st) = g.as_ref() else {
                return Ok(0);
            };
            if st.stmt != stmt || st.layer != layer {
                return Ok(0);
            }
            let (base, slot_b, offs) = checked_main15_ranges(log_n, data_end, st.ns)?;
            let col_len = 1usize << st.ns;
            assert!(
                slot_b <= total_cells,
                "C5 write-range violation: slot_base {slot_b} > 2^{log_n} ({total_cells})"
            );
            let mut n = 0usize;
            for (c, &col_off) in offs.iter().enumerate() {
                let end_off = col_off
                    .checked_add(col_len as u64)
                    .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: col {c} end overflow"))?;
                assert!(
                    col_off >= base && end_off <= slot_b && end_off <= total_cells,
                    "C5 scatter guard: col {c} [{col_off}, {end_off}) outside [{base}, {slot_b})"
                );
                // SAFETY: `st.cols_dev` holds `11 * col_len` device words and `cells_dev` holds
                // `2^log_n >= end_off` device words on `st.stream`.
                let src = unsafe { st.cols_dev.as_ptr().add(c * col_len) };
                let dst = unsafe { cells_dev.add(col_off as usize) };
                let rc = unsafe {
                    crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src, col_len, st.stream.raw())
                };
                if rc != 0 {
                    return Err(format!("n3_fill: d2d scatter col {c} failed rc={rc}"));
                }
                n += col_len;
            }
            Ok(n)
        })?;

        // 2. H4 Option A layer-slot masks strictly inside [B, B + 2^19).
        copied += STAGED_MASKS15.with(|s| -> Result<usize, String> {
            let g = s.borrow();
            let Some(st) = g.as_ref() else {
                return Ok(0);
            };
            if st.stmt != stmt || st.layer != layer {
                return Ok(0);
            }
            let (rb_abs, rb_len, rs_abs, rs_len) = checked_opta_mask_ranges(log_n)?;
            assert!(rs_abs + rs_len <= total_cells && rb_abs + rb_len <= total_cells);
            let rb_len_u = rb_len as usize;
            if st.rb_dev.len() != rb_len_u || st.rs_dev.len() != rs_len as usize {
                return Err("n3_fill: staged W0B-1 mask lengths mismatch".into());
            }
            let rs_len_u = rs_words_kept(stmt, layer)? as usize;
            // SAFETY: `[rb_abs, rb_abs + rb_len)` and `[rs_abs, rs_abs + rs_len)` are strictly
            // inside `[B, B + 2^19) <= 2^log_n` and disjoint from `scatter_layer_guarded`.
            let rc_rb = unsafe {
                crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(
                    cells_dev.add(rb_abs as usize),
                    st.rb_dev.as_ptr(),
                    rb_len_u,
                    st.stream.raw(),
                )
            };
            if rc_rb != 0 {
                return Err(format!("n3_fill: d2d scatter W0B-1 R-B failed rc={rc_rb}"));
            }
            let rc_rs = unsafe {
                crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(
                    cells_dev.add(rs_abs as usize),
                    st.rs_dev.as_ptr(),
                    rs_len_u,
                    st.stream.raw(),
                )
            };
            if rc_rs != 0 {
                return Err(format!("n3_fill: d2d scatter W0B-1 R-S failed rc={rc_rs}"));
            }
            Ok(rb_len_u + rs_len_u)
        })?;

        Ok(copied)
    }
}

/// H3 exact-`0xF6` `O_end` MSC-slot fill hook (called from `src/skel/v4.rs::commit_boundary`
/// right after `head_live_slot_fill`).
/// - Inert (`Ok(0)`) outside exact `0xF6`.
/// - `cells` is the slot-relative `O_end` MSC mask slice (`len == geo.cells >= 2^18`).
/// - At exact `0xF6`: verifies all 12 `n3` band groups (`q = 1393..=1404`, top-relative to
///   `cells.len() - oend_scal_cells(stmt)`) and reserved `OE-N3A` (`OEN3A_REL_FIRST..+4`) lie
///   disjointly inside `cells`; when staged writes `m_col[0]` at `q = 1394` (`Q_N3_OEND_READER`)
///   plus fresh uniform words at reserved `q = 1393, 1395..=1404` and `OE-N3A`. When unstaged,
///   those cells stay 0: `mask_slot_cells` starts the buffer at 0 and writes the weight rounds only.
pub fn n3_oend_slot_fill(stmt: u8, cells: &mut [u64]) -> Result<usize, String> {
    if !is_v6zk(stmt) {
        return Ok(0);
    }
    if is_v7zk(stmt) {
        if (cells.len() as u64) < OEND_V7_N3_U_REL_END {
            return Err(format!(
                "n3_fill: 0xF7 O_end slot len {} < OEND_V7_N3_U_REL_END {OEND_V7_N3_U_REL_END}",
                cells.len()
            ));
        }
        return STAGED_OEND_V7.with(|s| {
            let g = s.borrow();
            let Some(st) = g.as_ref() else {
                return Ok(0);
            };
            if st.stmt != stmt {
                return Err(format!("n3_fill: staged O_end v7 stmt {:#x} != {stmt:#x}", st.stmt));
            }
            // Leave alignment pads [231_792..231_808) and [245_488..245_504) strictly untouched (0).
            debug_assert!(OEX0_RTIE_ALIGN_PAD_FIRST < OEX0_RTIE_REL_FIRST);
            debug_assert!(OEX0_SC_ALIGN_PAD_FIRST < OEX0_SC_REL_FIRST);
            let big_a = OEX0_SC_REL_FIRST as usize;
            let small_a = OEX0_SC_REL_SMALL_FIRST as usize;
            let scal_a = OEX0_SC_REL_SCAL_FIRST as usize;
            let sc_end = OEX0_SC_REL_END as usize;
            let u_a = OEND_V7_N3_U_REL_FIRST as usize;
            let u_end = OEND_V7_N3_U_REL_END as usize;
            cells[big_a..small_a].copy_from_slice(&st.big_words);
            cells[small_a..scal_a].copy_from_slice(&st.small_words);
            cells[scal_a..sc_end].copy_from_slice(&st.scal_words);
            cells[u_a..u_end].copy_from_slice(&st.n3_u_words);
            Ok((u_end - big_a) as usize)
        });
    }
    let region = oend_scal_cells(stmt);
    let scal_base = (cells.len() as u64)
        .checked_sub(region)
        .ok_or_else(|| format!("H3 O_end range error: slot len {} < scalar region {region}", cells.len()))?;
    // Verify OE-N3A is strictly below the scalar region and inside `cells`.
    let n3a_first = oen3a_rel_cell(stmt, 0)?;
    let n3a_end = n3a_first + OEN3A_CELLS;
    if n3a_end > scal_base || n3a_end as usize > cells.len() {
        return Err(format!(
            "H3 O_end range error: OE-N3A [{n3a_first}, {n3a_end}) meets scalar base {scal_base} or len {}",
            cells.len()
        ));
    }
    // Verify all 12 `n3` band groups lie inside the scalar region (`4 * q + 3 < region`).
    let rel_scal = |q: u64, t: u64| -> Result<usize, String> {
        let off_in_reg = 4 * q + t;
        if off_in_reg >= region {
            return Err(format!(
                "H3 O_end range error: n3 group {q} t={t} off {off_in_reg} >= region {region}"
            ));
        }
        Ok((scal_base + off_in_reg) as usize)
    };
    for q in Q_N3_BAND0_FIRST..=Q_N3_BAND0_LAST {
        for t in 0..4u64 {
            let rel = rel_scal(q, t)?;
            if rel >= cells.len() {
                return Err(format!("H3 O_end range error: n3 group {q} rel {rel} >= slot len {}", cells.len()));
            }
        }
    }
    STAGED_OEND.with(|s| {
        let g = s.borrow();
        let Some(st) = g.as_ref() else {
            return Ok(0);
        };
        if st.stmt != stmt {
            return Err(format!("n3_fill: staged O_end stmt {:#x} != {stmt:#x}", st.stmt));
        }
        let mut written = 0usize;
        for (idx, q) in (Q_N3_BAND0_FIRST..=Q_N3_BAND0_LAST).enumerate() {
            for t in 0..4u64 {
                let rel = rel_scal(q, t)?;
                cells[rel] = st.n3_band_words[idx * 4 + t as usize];
                written += 1;
            }
        }
        for t in 0..OEN3A_CELLS {
            let rel = oen3a_rel_cell(stmt, t)? as usize;
            cells[rel] = st.n3a_words[t as usize];
            written += 1;
        }
        Ok(written)
    })
}

/// Clears staged N3 buffers, Option A layer-15 masks, GPU interface state, and staged layer-15
/// certificate (W0-ter / W3 M6 RAII hook).
pub fn prove_entry_clear() {
    #[cfg(any(test, feature = "c2p_test_seed"))]
    if SKIP_CLEAR_MUTANT.try_with(|c| c.get()).unwrap_or(false) {
        return;
    }
    clear_staged();
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    {
        crate::gpu1to1::n3_mode_t_gpu::clear_staged_layer15_cert();
        crate::gpu1to1::n3_mode_t_gpu::clear_staged_layer_v2_certs();
    }
    #[cfg(feature = "cuda_kernels")]
    {
        crate::gpu1to1::n3_iface_gpu::clear_all();
    }
}
