use crate::c2p_gpu::{GpuCommitment, GpuSeed};
use crate::den_slots::{DenSlotsBuf, SecretDevU64, build_den_tree_leaves_dev};
use crate::gpu_ft_rtie::{
    GpuExpLsMasks, GpuExpLsMasksDev, pack_rs_homes_dev_to_dev, prove_exp_ls_pair_masked_gpu_dev_with_tile,
    prove_exp_ls_pair_masked_gpu_with_tile, w6_check_tile_depth, w6_tile_depth_for,
};
use crate::gpu1to1::ak3::{DEG_MAX, E3, Eng, MAX_BLOCKS, ONE, Sc, ScrubBuf, Tab, ZERO};
use crate::gpu1to1::ak3_ffi;
use crate::gpu1to1::ak3_layer::{Poly, Res, of_c, to_c};
use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream, SyncedSecDev};
use crate::gpu1to1::ak3_msc::{MaskedLoop, SecSlice};
use ark_ff::Field;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::Mutex;
use zkml_reduction::den_stack::{
    DB_EPS, DB_LAMBDA, DB_MAIN_ROOT, DB_MASK_SUM, DbClaim, DbLayerFoldedProof, Family, blocks_of,
    coord_unit, e3_point, leaf_claims, req_point,
};
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{CommitCfg, Shape};
use zkml_reduction::fasr_next::cast_exact::CommitId;
use zkml_reduction::fasr_next::exp::d29::{
    E3_RB_FRAME_BASE, EXP_LS_RB_FRAME_BASE, EXP_LS_RS_BASE,
    Q0_MODEL, e3_atom_home_q_checked,
};
use zkml_reduction::fasr_next::exp::{
    ExpBlockMaskedProof, ExpHeadMaskedProof, ExpLayer, ExpLsPairSlotPlan, ExpLsSlotPlan,
    e3_atom_round_indices, e3_masked_round_degs, e3_rb_frame_start, tab_rb_frame_start,
};
use zkml_reduction::fasr_next::field::{B, ChallengeField, canon as b_u64};
use zkml_reduction::fasr_next::fs::{FsChain, absorb_ext, challenges};
use zkml_reduction::fasr_next::ft_stack::{StackLayer, StackProof, stack_k};
use zkml_reduction::fasr_next::tags::{
    FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, FT_UNSTACK, LS_BATCH, LS_GAMMA,
    LS_ROOT, MSC_EPS, MSC_MU_T, RG_GAMMA, RG_MU, SC_CH, SC_FINALS, SC_ROUND,
};
use zkml_reduction::goldilocks::Goldilocks3 as C3;
use zkml_reduction::skel::c2p_map::LayerMap;
use zkml_reduction::skel::mask_slot::{R_B_START, R_S_START, layer_space, slot_base_checked};
use zkml_reduction::skel::v4v::den_p10_c1b::{
    ExpEpiV6Proof, V6LayerDenWire, den_registry_for_layer,
};
use zkml_verifier::db_commit::{
    DEN_PAD_COORDS, DEN_SLOTS, DEN_TREES, DenCol, DenRegistry, DenShape, DenTree,
};
use zkml_verifier::fasr_next::is_v6zk;

fn e3_claim_pair<C: ChallengeField>(pt: &[C], v: &[C; 2]) -> [DbClaim<C>; 2] {
    [
        DbClaim { family: Family::E3, pt: pt.to_vec(), terms: vec![(DenCol::U, C::one())], value: v[0] },
        DbClaim { family: Family::E3, pt: pt.to_vec(), terms: vec![(DenCol::C, C::one())], value: v[1] },
    ]
}

fn req_claim_pair<C: ChallengeField>(pt: &[C], v: &[C; 2]) -> [DbClaim<C>; 2] {
    let [a, b] = e3_claim_pair(pt, v);
    [DbClaim { family: Family::Req, ..a }, DbClaim { family: Family::Req, ..b }]
}

fn eq_table_host<C: ChallengeField>(pt: &[C]) -> Vec<C> {
    let mut e = vec![C::one()];
    for &r in pt.iter().rev() {
        let omr = C::one() - r;
        let mut next = Vec::with_capacity(e.len() * 2);
        for &v in &e {
            next.push(v * omr);
            next.push(v * r);
        }
        e = next;
    }
    e
}

fn weight_tables<C: ChallengeField>(
    n: usize,
    claims: &[DbClaim<C>],
    lam: C,
    fams: [bool; 3],
) -> [Vec<C>; DEN_SLOTS] {
    let mut w = [vec![C::zero(); 1 << n], vec![C::zero(); 1 << n], vec![C::zero(); 1 << n]];
    let mut p = C::one();
    for c in claims {
        let fi = match c.family {
            Family::Leaf => 0,
            Family::E3 => 1,
            Family::Req => 2,
        };
        if fams[fi] {
            let e = eq_table_host(&c.pt);
            for (k, coeff) in &c.terms {
                let f = p * *coeff;
                for (x, ex) in w[k.index()].iter_mut().zip(&e) {
                    *x += f * *ex;
                }
            }
        }
        p *= lam;
    }
    w
}

unsafe extern "C" {
    fn zkml_1to1_p2cb1_e3_deinterleave(
        src: *const u64,
        n: u64,
        dst: *mut u64,
        off0: u64,
        off1: u64,
        off2: u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
}

/// Refusal name emitted when `commit_oracle3_exp_y_dev` or `commit_x3_v6_hook` is invoked
/// more than once for the same layer (`T38-12` single-commit invariant).
pub const NAME_X3_DOUBLE_COMMIT: &str = "V6_X3_DOUBLE_COMMIT";

/// Oracle id for `YLo`/`YHi` (`ORACLE_LAYER_EXP_Y_ID`).
pub const ORACLE_EXP_Y_ID: u32 = 3;

/// Single-`GpuSeed` domain-separated `inst` identifiers for live `0xF6` Den/DB/E3/W6/X7 masks.
/// Disjoint from `ak3_layer` E3 round (`0x0001_0000 | (h<<4)|b`) and atom (`0x0002_0000 | (h<<4)|b`).
pub const V6_INST_DEN_PADS: u32 = 0x0003_0001;
pub const V6_INST_DB_MASKS: u32 = 0x0003_0002;
pub const V6_INST_D29_PADS: u32 = 0x0003_0003;
pub const V6_INST_TAB_ROUNDS: u32 = 0x0003_0004;
pub const V6_INST_LS_RS: u32 = 0x0003_0005;
pub const V6_INST_LS_RB: u32 = 0x0003_0006;

fn v6_ls_tile(version: u8) -> Res<usize> {
    let t = w6_tile_depth_for(version);
    w6_check_tile_depth(version, t).map(|()| t)
}

fn d2d_words(dst: *mut u64, src: *const u64, words: usize, stream: Stream, at: &str) -> Res<()> {
    if words == 0 {
        return Ok(());
    }
    let rc = unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src, words, stream.raw()) };
    if rc != 0 {
        return Err(format!("ak3_v6den: {at} d2d rc={rc}"));
    }
    Ok(())
}

fn memset_zero_words(dst: *mut u64, words: usize, stream: Stream, at: &str) -> Res<()> {
    if words == 0 {
        return Ok(());
    }
    let bytes = words
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| format!("ak3_v6den: {at} memset overflow"))?;
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset_async(dst as *mut c_void, 0, bytes, stream.raw())
    };
    if rc != 0 {
        return Err(format!("ak3_v6den: {at} memset rc={rc}"));
    }
    Ok(())
}

fn deinterleave_raw(
    src_aos: *const u64,
    n_ext3: usize,
    dst_base: *mut u64,
    off0: u64,
    off1: u64,
    off2: u64,
    stream: Stream,
    at: &str,
) -> Res<()> {
    if n_ext3 == 0 {
        return Ok(());
    }
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)
        .map_err(|e| format!("ak3_v6den: {at} err_buf {e:?}"))?;
    let rc = unsafe {
        zkml_1to1_p2cb1_e3_deinterleave(
            src_aos,
            n_ext3 as u64,
            dst_base,
            off0,
            off1,
            off2,
            err_buf.ptr_mut() as *mut u32,
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(format!("ak3_v6den: {at} deinterleave rc={rc}"));
    }
    let bits = err_buf
        .download_on(stream)
        .map_err(|e| format!("ak3_v6den: {at} err_buf download {e:?}"))?;
    if bits[0] != 0 {
        return Err(format!("ak3_v6den: {at} non-canonical ext3 word mask={:#x}", bits[0]));
    }
    Ok(())
}

/// Counts total R-B round polynomial words (`3 * sum(deg + 1)`) for one `ExpLsPairSlotPlan`.
fn count_ls_pair_rb_words(plan: &ExpLsPairSlotPlan) -> usize {
    let mut frames_words = 0usize;
    // rag_a (deg 4 -> 5), rag_b (deg 4 -> 5), splits (each deg 4 -> 5).
    frames_words += 3 * 5;
    frames_words += 3 * 5;
    frames_words += plan.w_split_rb.len() * (3 * 5);
    for wg in &plan.wit_groups {
        for idx in 0..wg.total_depth {
            let j = idx + 1;
            // (j - 1) rounds of deg 3 (4 coeffs each) + 1 final round of deg 4 (5 coeffs).
            frames_words += 3 * ((j - 1) * 4 + 5);
        }
    }
    // Table rag_a, rag_b, deep.
    frames_words += 3 * 5;
    frames_words += 3 * 5;
    for idx in 0..plan.tab_depth {
        let j = idx + 1;
        frames_words += 3 * ((j - 1) * 4 + 5);
    }
    frames_words
}

/// Copies one `ExpLsPairSlotPlan`'s R-B round mask polynomials from linear `src` into `C2P_MAIN`
/// `R-B` frames on device, advancing `*word_cursor`.
unsafe fn scatter_ls_pair_rb_dev(
    plan: &ExpLsPairSlotPlan,
    src: *const u64,
    word_cursor: &mut usize,
    rb_base: *mut u64,
    stream: Stream,
) -> Res<usize> {
    let mut frames_written = 0usize;
    let mut copy_frame = |frame: u64, deg: usize, cur: &mut usize| -> Res<()> {
        let words = 3 * (deg + 1);
        let dst = unsafe { rb_base.add(32 * (frame as usize)) };
        let s = unsafe { src.add(*cur) };
        d2d_words(dst, s, words, stream, "ls_rb_frame")?;
        *cur += words;
        frames_written += 1;
        Ok(())
    };
    copy_frame(plan.w_rag_a_rb, 4, word_cursor)?;
    copy_frame(plan.w_rag_b_rb, 4, word_cursor)?;
    for &f in &plan.w_split_rb {
        copy_frame(f, 4, word_cursor)?;
    }
    for (g, wg) in plan.wit_groups.iter().enumerate() {
        for idx in 0..wg.total_depth {
            let j = idx + 1;
            let f0 = plan.w_deep_rb[g][idx];
            for r in 0..j {
                let deg = if r + 1 == j { 4 } else { 3 };
                copy_frame(f0 + r as u64, deg, word_cursor)?;
            }
        }
    }
    copy_frame(plan.t_rag_a_rb, 4, word_cursor)?;
    copy_frame(plan.t_rag_b_rb, 4, word_cursor)?;
    for idx in 0..plan.tab_depth {
        let j = idx + 1;
        let f0 = plan.t_deep_rb[idx];
        for r in 0..j {
            let deg = if r + 1 == j { 4 } else { 3 };
            copy_frame(f0 + r as u64, deg, word_cursor)?;
        }
    }
    Ok(frames_written)
}

/// Summary report returned by [`fill_v6_den_cells_dev`] (`T38-1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V6FillReport {
    pub active: bool,
    pub den_base: usize,
    pub total_words_written: usize,
    pub rs_homes_packed: usize,
    pub rb_frames_written: usize,
    pub secret_d2h_delta: u64,
}

/// `T38-1` CC-07 single-`GpuSeed` device fill of `C2P_MAIN(l)` cells at exact `0xF6`.
///
/// Strictly inert (writes 0 words, returns `active = false`) at every statement version byte
/// other than `0xF6`. At exact `0xF6`, derives ALL Den pads, DB masks, D29 split pads, E3 round
/// and atom masks, X7 `TabExp` round masks, and W6 X4/X5 `R-S`/`R-B` masks on GPU from 1
/// `&GpuSeed` and scatters them together with device-resident Den columns `(u, ul, c)` into
/// `cells_dev` with zero Secret D2H and zero new `.cu` kernels.
///
/// # Safety
/// `cells_dev` must point to `2^log_n` writable device `u64` words on `stream`'s CUDA device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn fill_v6_den_cells_dev(
    version: u8,
    layer: u32,
    cells_dev: *mut u64,
    log_n: u32,
    data_end: u64,
    shape: &DenShape,
    slots: &DenSlotsBuf,
    ex: &ExpLayer,
    seed: &GpuSeed,
    stream: Stream,
) -> Res<V6FillReport> {
    if !is_v6zk(version) {
        return Ok(V6FillReport::default());
    }
    if slots.shape().cells_per_slot() != shape.cells_per_slot() {
        return Err(format!(
            "ak3_v6den: slots cells_per_slot {} != DenShape {}",
            slots.shape().cells_per_slot(),
            shape.cells_per_slot()
        ));
    }
    unsafe {
        fill_v6_den_cells_raw_packed_dev(
            version,
            layer,
            cells_dev,
            log_n,
            data_end,
            shape,
            slots.packed().as_ptr(),
            slots.packed().len(),
            ex,
            seed,
            stream,
        )
    }
}

// ---------------------------------------------------------------------------
// W5 M-L6: Pure-Device Mask Constructors from 1 `GpuSeed` (0 host `Gl3`, 0 Secret D2H)
// ---------------------------------------------------------------------------

/// Derive `0xF6` Den stack pads strictly on device (`Class::Secret`, zero host copies,
/// zero Secret D2H), matching `fill_v6_den_cells_dev` step 2 (`V6_INST_DEN_PADS`, leaves 0..3 zeroed).
/// Derives mask words via stream 0 (`c2p_gpu_msc_masks_dev`) and orders `stream` after stream 0
/// before any non-blocking caller stream reads the returned `SecDev`.
fn msc_masks_synced(
    seed: &GpuSeed,
    space: u32,
    inst: u32,
    c0: u64,
    n: usize,
    stream: Stream,
    at: &'static str,
) -> Res<SyncedSecDev> {
    let raw = SyncedSecDev::new(
        seed.msc_masks_dev(space, inst, c0, n)
            .map_err(|e| format!("ak3_v6den: {at} seed {e:?}"))?,
        stream,
    );
    stream
        .wait_main()
        .map_err(|e| format!("ak3_v6den: {at} wait_main {e:?}"))?;
    Ok(raw)
}

pub fn derive_den_pads_dev(
    layer: u32,
    shape: &DenShape,
    seed: &GpuSeed,
    stream: Stream,
) -> Res<SecretDevU64> {
    let space = layer_space(layer);
    let pad_cells = shape.pad_cells();
    let raw = msc_masks_synced(seed, space, V6_INST_DEN_PADS, 0, 3 * pad_cells, stream, "derive_den_pads_dev")?;
    let mut out = SecretDevU64::alloc_uninit(3 * pad_cells, stream)
        .map_err(|e| format!("ak3_v6den: derive_den_pads_dev alloc {e:?}"))?;
    d2d_words(out.as_mut_ptr(), raw.ptr(), 3 * pad_cells, stream, "derive_den_pads")?;
    stream.sync("derive_den_pads_dev").map_err(|e| format!("ak3_v6den: derive_den_pads_dev sync {e:?}"))?;
    drop(raw);
    memset_zero_words(out.as_mut_ptr(), 3 * DEN_TREES, stream, "derive_den_pads_zero")?;
    Ok(out)
}

/// Derive `0xF6` DB closing round masks strictly on device (`Class::Secret`, zero host copies,
/// zero Secret D2H), matching `fill_v6_den_cells_dev` step 3 (`V6_INST_DB_MASKS`).
pub fn derive_db_mask_effs_dev(
    layer: u32,
    shape: &DenShape,
    seed: &GpuSeed,
    stream: Stream,
) -> Res<SecSlice> {
    let space = layer_space(layer);
    let n_words = 3 * 3 * shape.n_den();
    let raw = msc_masks_synced(seed, space, V6_INST_DB_MASKS, 0, n_words, stream, "derive_db_mask_effs_dev")?;
    let mut out = SecSlice::zeroed_on(n_words, stream)
        .map_err(|e| format!("ak3_v6den: derive_db_mask_effs_dev alloc {e:?}"))?;
    d2d_words(out.as_mut_ptr(), raw.ptr(), n_words, stream, "derive_db_masks")?;
    stream.sync("derive_db_mask_effs_dev").map_err(|e| format!("ak3_v6den: derive_db_mask_effs_dev sync {e:?}"))?;
    drop(raw);
    Ok(out)
}

/// Derive `0xF6` D29 split pads (`heads * (nb - 1)` ext3) strictly on device (`Class::Secret`,
/// zero host copies, zero Secret D2H), matching `fill_v6_den_cells_dev` step 4 (`V6_INST_D29_PADS`).
pub fn derive_d29_pads_dev(
    layer: u32,
    heads: usize,
    nb: usize,
    seed: &GpuSeed,
    stream: Stream,
) -> Res<SecretDevU64> {
    let n_d29 = heads * nb.saturating_sub(1);
    if n_d29 == 0 {
        return Err("ak3_v6den: derive_d29_pads_dev requires heads >= 1 and nb >= 2".to_string());
    }
    let space = layer_space(layer);
    let raw = msc_masks_synced(seed, space, V6_INST_D29_PADS, 0, 3 * n_d29, stream, "derive_d29_pads_dev")?;
    let mut out = SecretDevU64::alloc_uninit(3 * n_d29, stream)
        .map_err(|e| format!("ak3_v6den: derive_d29_pads_dev alloc {e:?}"))?;
    d2d_words(out.as_mut_ptr(), raw.ptr(), 3 * n_d29, stream, "derive_d29_pads")?;
    stream.sync("derive_d29_pads_dev").map_err(|e| format!("ak3_v6den: derive_d29_pads_dev sync {e:?}"))?;
    drop(raw);
    Ok(out)
}

/// Derive `0xF6` X7 `TabExp` round masks (`lb * 9` words) strictly on device (`Class::Secret`,
/// zero host copies, zero Secret D2H), matching `fill_v6_den_cells_dev` step 6 (`V6_INST_TAB_ROUNDS`).
pub fn derive_tab_round_effs_dev(
    layer: u32,
    ex: &ExpLayer,
    seed: &GpuSeed,
    stream: Stream,
) -> Res<SecSlice> {
    let space = layer_space(layer);
    let n_words = (ex.lb as usize) * 9;
    let raw = msc_masks_synced(seed, space, V6_INST_TAB_ROUNDS, 0, n_words, stream, "derive_tab_round_effs_dev")?;
    let mut out = SecSlice::zeroed_on(n_words, stream)
        .map_err(|e| format!("ak3_v6den: derive_tab_round_effs_dev alloc {e:?}"))?;
    d2d_words(out.as_mut_ptr(), raw.ptr(), n_words, stream, "derive_tab_rounds")?;
    stream.sync("derive_tab_round_effs_dev").map_err(|e| format!("ak3_v6den: derive_tab_round_effs_dev sync {e:?}"))?;
    drop(raw);
    Ok(out)
}

/// Derive W6 X4/X5 `O_l` `GpuExpLsMasksDev` strictly on device (`Class::Secret`, zero host
/// `Gl3` copies, zero Secret D2H), matching `fill_v6_den_cells_dev` step 7
/// (`V6_INST_LS_RS` + `V6_INST_LS_RB`).
pub fn derive_exp_ls_masks_dev(
    layer: u32,
    ex: &ExpLayer,
    heads: usize,
    seed: &GpuSeed,
    stream: Stream,
) -> Res<GpuExpLsMasksDev> {
    let plan = ExpLsSlotPlan::build(ex, heads)
        .ok_or_else(|| "ak3_v6den: derive_exp_ls_masks_dev ExpLsSlotPlan::build failed".to_string())?;
    GpuExpLsMasksDev::from_gpu_seed(
        plan,
        seed,
        layer_space(layer),
        V6_INST_LS_RS,
        V6_INST_LS_RB,
        stream,
    )
}

/// `Send` holder for a `Class::Secret` device copy of `DenSlotsBuf.packed()` used by the
/// CC-07 redo-safe `V6_FILL_HOOKS` callback (`W5 M-L1`). Scrubs to zero on GPU on drop.
struct SendDenSlotsCopy {
    packed: SecretDevU64,
    shape: DenShape,
}

// SAFETY: CUDA device buffers and streams are synchronized via `stream.sync` inside the
// mutex-serialized `V6_FILL_HOOKS` callback on the same CUDA device context.
unsafe impl Send for SendDenSlotsCopy {}

/// Register a live `0xF6` CC-07 redo-safe device fill callback (`W5 M-L1`) from a
/// device-resident [`DenSlotsBuf`]: clones the packed `(u, ul, c)` device words into a
/// `Class::Secret` buffer owned by `V6_FILL_HOOKS` so every `C2P_MAIN(l)` fill across
/// `main_commit`, `restore`, and `finish_layer` derives the exact same mask cells from
/// `attempt::seed()` on GPU (byte-equal roots across redos, zero host copies, zero Secret D2H).
#[cfg(feature = "skel")]
pub fn register_layer_fill_from_den_slots(
    version: u8,
    layer: u32,
    shape: DenShape,
    slots: &DenSlotsBuf,
    ex: ExpLayer,
    stream: Stream,
) -> Res<()> {
    if !is_v6zk(version) {
        return Ok(());
    }
    let words = slots.packed().len();
    let mut copy = SecretDevU64::alloc_uninit(words, stream)
        .map_err(|e| format!("ak3_v6den: register_layer_fill copy alloc {e:?}"))?;
    d2d_words(copy.as_mut_ptr(), slots.packed().as_ptr(), words, stream, "register_fill_copy")?;
    stream
        .sync("ak3_v6den::register_layer_fill_from_den_slots")
        .map_err(|e| format!("ak3_v6den: register_layer_fill sync {e:?}"))?;
    let holder = SendDenSlotsCopy { packed: copy, shape };
    register_layer_fill(
        layer,
        Box::new(move |cells_dev, log_n, data_end| {
            let holder = &holder;
            let seed = crate::skel::attempt::seed()?;
            let s = Stream::compute();
            let rep = unsafe {
                fill_v6_den_cells_raw_packed_dev(
                    version,
                    layer,
                    cells_dev,
                    log_n,
                    data_end,
                    &holder.shape,
                    holder.packed.as_ptr(),
                    holder.packed.len(),
                    &ex,
                    seed,
                    s,
                )?
            };
            Ok(rep.total_words_written)
        }),
    );
    Ok(())
}

/// Device fill helper reading packed `(u, ul, c)` words directly from a `Class::Secret` pointer
/// (used by [`register_layer_fill_from_den_slots`] so redo callbacks hold an owned `SecretDevU64`).
///
/// E-a': the live port + FULL + X7 `R-B` end of `layer` from its registered port schedule, never a
/// constant; refused by `NAME_T39B_LIVE_ENDS` when the layer has no schedule.
pub(crate) fn live_port_end(layer: u32) -> Res<u64> {
    crate::skel::msc_route::layer_sched_rb_end(layer).ok_or_else(|| {
        format!("{}: layer {layer} has no port schedule", zkml_reduction::fasr_next::t39b_plan::NAME_T39B_LIVE_ENDS)
    })
}

/// # Safety
/// `cells_dev` must point to `2^log_n` writable device `u64` words; `packed_ptr` must point to
/// `packed_len == 3 * shape.cells_per_slot()` readable device `u64` words on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn fill_v6_den_cells_raw_packed_dev(
    version: u8,
    layer: u32,
    cells_dev: *mut u64,
    log_n: u32,
    data_end: u64,
    shape: &DenShape,
    packed_ptr: *const u64,
    packed_len: usize,
    ex: &ExpLayer,
    seed: &GpuSeed,
    stream: Stream,
) -> Res<V6FillReport> {
    if !is_v6zk(version) {
        return Ok(V6FillReport::default());
    }
    if cells_dev.is_null() || packed_ptr.is_null() {
        return Err("ak3_v6den: null device pointer".to_string());
    }
    let cells_per_slot = shape.cells_per_slot();
    if packed_len != 3 * cells_per_slot {
        return Err(format!(
            "ak3_v6den: packed_len {packed_len} != 3 * cells_per_slot {}",
            3 * cells_per_slot
        ));
    }
    let d2h_before = crate::gpu1to1::ak3_mem::secret_d2h_count();
    let reg = den_registry_for_layer(log_n, data_end, shape)?;
    let slot_base = slot_base_checked(log_n).ok_or_else(|| format!("ak3_v6den: bad log_n {log_n}"))?;
    let space = layer_space(layer);
    let n_den = shape.n_den();
    let blks = ex.blocks();
    let nb = blks.len();
    let heads = shape.heads;
    if heads == 0 || nb == 0 {
        return Err("ak3_v6den: empty heads or blocks".to_string());
    }
    let ls_plan = ExpLsSlotPlan::build(ex, heads)
        .ok_or_else(|| "ak3_v6den: ExpLsSlotPlan::build failed".to_string())?;
    let tab_fstart = tab_rb_frame_start(ex, heads)
        .ok_or_else(|| "ak3_v6den: bad tab_rb_frame_start".to_string())?;
    let e3_tab_rb_end = tab_fstart
        .checked_add(u64::from(ex.lb))
        .ok_or_else(|| "ak3_v6den: tab_rb_end overflow".to_string())?;
    let e3_rs_end = zkml_reduction::fasr_next::exp::d29::e3_atom_home_q_checked(
        heads,
        nb,
        heads - 1,
        nb - 1,
        5,
    )
    .and_then(|q| q.checked_add(1))
    .ok_or_else(|| "ak3_v6den: e3_rs_end overflow".to_string())?;
    let port_end = live_port_end(layer)?;
    ls_plan.validate_disjoint_full(
        port_end,
        E3_RB_FRAME_BASE,
        e3_tab_rb_end,
        e3_rs_end,
    )?;
    // E-a': before any commit, this layer's live ExpLs and TabExp bands stay inside the T39b plan's ends.
    {
        use zkml_reduction::fasr_next::t39b_plan::{RbRange, RsRange};
        let t39b = zkml_reduction::fasr_next::t39b_specs::layer_plan_at(layer as u16)?;
        let rb = RbRange { start: ls_plan.rb_start, end: ls_plan.rb_end };
        let rs = RsRange { start: ls_plan.rs_start, end: ls_plan.rs_end };
        t39b.check_live_ends(port_end, rb, rs, e3_tab_rb_end).map_err(|e| e.to_string())?;
    }

    let mut total_words = 0usize;
    let mut rs_homes = 0usize;
    let mut rb_frames = 0usize;
    for (ci, col) in [DenCol::U, DenCol::Ul, DenCol::C].iter().enumerate() {
        let off = reg.offset(shape, *col);
        let dst = unsafe { cells_dev.add(off) };
        let src = unsafe { packed_ptr.add(ci * cells_per_slot) };
        d2d_words(dst, src, cells_per_slot, stream, "den_col")?;
        total_words += cells_per_slot;
    }

    let pad_cells = shape.pad_cells();
    let den_pads_buf = derive_den_pads_dev(layer, shape, seed, stream)?;
    deinterleave_raw(
        den_pads_buf.as_ptr(),
        pad_cells,
        cells_dev,
        reg.pad_offset(shape, 0) as u64,
        reg.pad_offset(shape, 1) as u64,
        reg.pad_offset(shape, 2) as u64,
        stream,
        "den_pads_deinterleave",
    )?;
    drop(den_pads_buf);
    total_words += 3 * pad_cells;

    let mut keep_sec: Vec<SyncedSecDev> = Vec::new();
    let mask_cells = shape.mask_cells();
    let db_n_ext3 = 3 * n_den;
    let db_raw = msc_masks_synced(seed, space, V6_INST_DB_MASKS, 0, 3 * db_n_ext3, stream, "db_masks")?;
    let mut db_buf = SecretDevU64::alloc_uninit(3 * mask_cells, stream)
        .map_err(|e| format!("ak3_v6den: db_masks buf {e:?}"))?;
    memset_zero_words(db_buf.as_mut_ptr(), 3 * mask_cells, stream, "db_masks_zero")?;
    d2d_words(db_buf.as_mut_ptr(), db_raw.ptr(), 3 * db_n_ext3, stream, "db_masks_copy")?;
    keep_sec.push(db_raw);
    deinterleave_raw(
        db_buf.as_ptr(),
        mask_cells,
        cells_dev,
        reg.mask_offset(shape, 0) as u64,
        reg.mask_offset(shape, 1) as u64,
        reg.mask_offset(shape, 2) as u64,
        stream,
        "db_masks_deinterleave",
    )?;
    drop(db_buf);
    total_words += 3 * mask_cells;

    let rs_base = unsafe { cells_dev.add((slot_base + R_S_START) as usize) };
    let rb_base = unsafe { cells_dev.add((slot_base + R_B_START) as usize) };

    let n_d29 = heads * nb.saturating_sub(1);
    if n_d29 > 0 {
        let d29_raw = msc_masks_synced(seed, space, V6_INST_D29_PADS, 0, 3 * n_d29, stream, "d29_pads")?;
        let dst = unsafe { rs_base.add(4 * (Q0_MODEL as usize)) };
        pack_rs_homes_dev_to_dev(d29_raw.ptr(), dst, n_d29, stream)?;
        keep_sec.push(d29_raw);
        rs_homes += n_d29;
        total_words += 4 * n_d29;
    }

    for h in 0..heads {
        for (b, &(nr, nc, _)) in blks.iter().enumerate() {
            let degs = e3_masked_round_degs(nr + nc);
            let n_coeffs: usize = degs.iter().map(|&d| d + 1).sum();
            let eff_inst = 0x0001_0000u32 | ((h as u32) << 4) | (b as u32);
            let eff_dev = msc_masks_synced(seed, space, eff_inst, 0, 3 * n_coeffs, stream, "e3_eff")?;
            let fstart = e3_rb_frame_start(ex, h, b)
                .ok_or_else(|| format!("ak3_v6den: bad e3_rb_frame_start h={h} b={b}"))? as usize;
            let mut off_w = 0usize;
            for (j, &deg) in degs.iter().enumerate() {
                let w = 3 * (deg + 1);
                let dst = unsafe { rb_base.add(32 * (fstart + j)) };
                let src = unsafe { eff_dev.ptr().add(off_w) };
                d2d_words(dst, src, w, stream, "e3_rb")?;
                off_w += w;
                rb_frames += 1;
                total_words += w;
            }
            keep_sec.push(eff_dev);

            let atom_inst = 0x0002_0000u32 | ((h as u32) << 4) | (b as u32);
            let atom_dev = msc_masks_synced(seed, space, atom_inst, 0, 6 * 3, stream, "e3_atom")?;
            let q0 = e3_atom_home_q_checked(heads, nb, h, b, 0)
                .ok_or_else(|| format!("ak3_v6den: bad e3_atom_home_q h={h} b={b}"))? as usize;
            let dst = unsafe { rs_base.add(4 * q0) };
            pack_rs_homes_dev_to_dev(atom_dev.ptr(), dst, 6, stream)?;
            keep_sec.push(atom_dev);
            rs_homes += 6;
            total_words += 4 * 6;
        }
    }

    let tab_fstart_u = tab_fstart as usize;
    let lb = ex.lb as usize;
    let tab_dev = msc_masks_synced(seed, space, V6_INST_TAB_ROUNDS, 0, lb * 9, stream, "tab_rounds")?;
    for j in 0..lb {
        let dst = unsafe { rb_base.add(32 * (tab_fstart_u + j)) };
        let src = unsafe { tab_dev.ptr().add(j * 9) };
        d2d_words(dst, src, 9, stream, "tab_rb")?;
        rb_frames += 1;
        total_words += 9;
    }
    keep_sec.push(tab_dev);

    let rs_count = ls_plan.rs_end.saturating_sub(ls_plan.rs_start) as usize;
    if rs_count > 0 {
        let ls_rs_dev = msc_masks_synced(seed, space, V6_INST_LS_RS, 0, 3 * rs_count, stream, "ls_rs")?;
        let dst = unsafe { rs_base.add(4 * (EXP_LS_RS_BASE as usize)) };
        pack_rs_homes_dev_to_dev(ls_rs_dev.ptr(), dst, rs_count, stream)?;
        keep_sec.push(ls_rs_dev);
        rs_homes += rs_count;
        total_words += 4 * rs_count;
    }
    let rb_words_total = count_ls_pair_rb_words(&ls_plan.lo) + count_ls_pair_rb_words(&ls_plan.hi);
    if rb_words_total > 0 {
        let ls_rb_dev = msc_masks_synced(seed, space, V6_INST_LS_RB, 0, rb_words_total, stream, "ls_rb")?;
        let mut cursor = 0usize;
        let n_lo = unsafe { scatter_ls_pair_rb_dev(&ls_plan.lo, ls_rb_dev.ptr(), &mut cursor, rb_base, stream) }?;
        let n_hi = unsafe { scatter_ls_pair_rb_dev(&ls_plan.hi, ls_rb_dev.ptr(), &mut cursor, rb_base, stream) }?;
        keep_sec.push(ls_rb_dev);
        if cursor != rb_words_total {
            return Err(format!("ak3_v6den: rb cursor {cursor} != {rb_words_total}"));
        }
        rb_frames += n_lo + n_hi;
        total_words += rb_words_total;
    }

    stream.sync("ak3_v6den::fill_v6_den_cells_raw_packed_dev").map_err(|e| format!("ak3_v6den: sync {e:?}"))?;
    drop(keep_sec);
    let d2h_after = crate::gpu1to1::ak3_mem::secret_d2h_count();
    Ok(V6FillReport {
        active: true,
        den_base: reg.base,
        total_words_written: total_words,
        rs_homes_packed: rs_homes,
        rb_frames_written: rb_frames,
        secret_d2h_delta: d2h_after.saturating_sub(d2h_before),
    })
}

/// Callback closure registered per layer so `src/skel/full.rs`'s three CC-07 sites invoke
/// [`fill_v6_den_cells_dev`] without owning `GpuSeed` or `DenSlotsBuf` inside `full.rs`.
type LayerFillCb = Box<dyn FnMut(*mut u64, u32, u64) -> Res<usize> + Send>;

static V6_FILL_HOOKS: Mutex<BTreeMap<u32, LayerFillCb>> = Mutex::new(BTreeMap::new());

/// Register a per-layer CC-07 device fill callback (used at `0xF6` before `main_commit`).
pub fn register_layer_fill(layer: u32, cb: LayerFillCb) {
    V6_FILL_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).insert(layer, cb);
}

/// Is a CC-07 device fill callback registered for `layer`?
pub fn has_layer_fill(layer: u32) -> bool {
    V6_FILL_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&layer)
}

/// Drop a per-layer CC-07 device fill callback after the last restore/redo of `layer`.
pub fn drop_layer_fill(layer: u32) {
    V6_FILL_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).remove(&layer);
}

/// Reset ALL global `0xF6` prover state (`X3_COMMITTED_LAYERS`, `V6_ARMED_WIRES`,
/// `V6_FINISHED_WIRES`, `V6_FILL_HOOKS`, `LAST_V6_EPI_CAPTURE`, `LAST_X7_CLOSING_COUNTS`) at proof entry and abort/scrub (`B1` W5 M-L3).
pub fn reset_all_v6_globals() {
    clear_x3_commit_guards();
    clear_v6_finish_wires();
    V6_FILL_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // Unified R-ORDER epilogue capture and X7 closing counts must not outlive a proof.
    zkml_reduction::fasr_next::cast_exact::clear_last_v6_epi_capture();
    #[cfg(feature = "skel")]
    crate::skel::msc_route::clear_x7_closing_counts();
}

/// CC-07 device fill hook called at all three `C2P_MAIN(l)` sites in `src/skel/full.rs` right
/// after `x7_fill::fill_layer_main_dev`. Strictly inert (`Ok(0)`) whenever statement version is
/// not `0xF6` or no layer callback is registered.
///
/// # Safety
/// `cells_dev` must point to `2^log_n` writable device `u64` words that outlive this call.
pub unsafe fn fill_layer_main_dev(
    layer: u32,
    cells_dev: *mut u64,
    log_n: u32,
    data_end: u64,
) -> Res<usize> {
    if !is_v6zk(zkml_reduction::skel::stmt_version())
        && !is_v6zk(zkml_reduction::resident::reduce::masked_port::statement_byte())
    {
        return Ok(0);
    }
    let mut map = V6_FILL_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    match map.get_mut(&layer) {
        Some(cb) => cb(cells_dev, log_n, data_end),
        None => Ok(0),
    }
}

// ---------------------------------------------------------------------------
// T38-2: GPU DB Prologue and DB Closing Device Twins (byte-equal with den_stack::reference)
// ---------------------------------------------------------------------------

/// Device-proved Phase A DB prologue state held between `prove_db_prologue_v6_gpu` and
/// `prove_db_closing_v6_gpu` (E-20 (9) order).
pub struct GpuDbPrologueState<C> {
    pub main_root: [u8; 32],
    pub stack: StackProof<C>,
    pub leaf_claims: Vec<DbClaim<C>>,
    pub zeta: Vec<C>,
}

/// Form A1 DB state: no DB prologue (0 events), empty stack, 3 null leaf slots.
pub fn db_a1_state_v6<C: ChallengeField>(shape: &DenShape, main_root: [u8; 32]) -> GpuDbPrologueState<C> {
    GpuDbPrologueState {
        main_root,
        stack: StackProof { roots: Vec::new(), layers: Vec::new(), unstack: Vec::new() },
        leaf_claims: zkml_reduction::den_stack::a1_leaf_slots(shape),
        zeta: Vec::new(),
    }
}

/// GPU Phase A DB prologue (`T38-2`): absorbs `DB_MAIN_ROOT`, draws `RG_MU`/`RG_GAMMA`, builds
/// the 3 Den range trees via `den_slots.cu` (`build_den_tree_leaves_dev`), runs stacked FT on
/// `ak3::Eng`, and produces `(StackProof, leaf_claims)` byte-equal with
/// `den_stack::reference::prove_db_prologue_v6` with zero Secret D2H of `u/ul/c/q_t`.
pub fn prove_db_prologue_v6_gpu<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    shape: &DenShape,
    slots: &DenSlotsBuf,
    main_root: [u8; 32],
    ch: &mut F,
) -> Res<GpuDbPrologueState<C>> {
    let n = shape.n_den();
    let depth = shape.tree_depth();
    let len = 1usize << depth;
    let stream = eng.stream();

    ch.absorb(DB_MAIN_ROOT, &main_root);
    let mu = C::challenge(ch, RG_MU);
    let gamma = C::challenge(ch, RG_GAMMA);

    let tree_leaves = build_den_tree_leaves_dev(slots, of_c(mu), of_c(gamma), stream)
        .map_err(|e| format!("ak3_v6den: build_den_tree_leaves_dev {e:?}"))?;

    // Stack 3 real Den trees + 1 pad tree (p=0, q=1) into 4 contiguous slots for eng.ft_levels.
    let nt_pad = 4usize;
    let k = stack_k(DEN_TREES);
    if k != 2 {
        return Err(format!("ak3_v6den: stack_k {k} != 2"));
    }
    let ones_host = vec![ONE; len];
    let ones_tab = eng.upload_tab(&ones_host).map_err(|e| format!("ak3_v6den: ones {e:?}"))?;
    let mut leaves_buf = eng.uninit(3 * nt_pad * 2 * len).map_err(|e| format!("ak3_v6den: leaves {e:?}"))?;
    let base_ptr = leaves_buf.ptr_mut();
    let q_ptrs = [tree_leaves.q_ul.as_ptr(), tree_leaves.q_utop.as_ptr(), tree_leaves.q_c.as_ptr()];
    for t in 0..DEN_TREES {
        let p_dst = unsafe { base_ptr.add(3 * (2 * t) * len) };
        let q_dst = unsafe { base_ptr.add(3 * (2 * t + 1) * len) };
        d2d_words(p_dst, ones_tab.ptr(), 3 * len, stream, "db_ft_p")?;
        d2d_words(q_dst, q_ptrs[t], 3 * len, stream, "db_ft_q")?;
    }
    // Pad slot t = 3: p = 0, q = 1.
    let p3_dst = unsafe { base_ptr.add(3 * (2 * 3) * len) };
    let q3_dst = unsafe { base_ptr.add(3 * (2 * 3 + 1) * len) };
    memset_zero_words(p3_dst, 3 * len, stream, "db_ft_pad_p")?;
    d2d_words(q3_dst, ones_tab.ptr(), 3 * len, stream, "db_ft_pad_q")?;
    drop(ones_tab);

    let leaves_tab = Tab { buf: leaves_buf, n: nt_pad * 2 * len };
    let mut levels: Vec<Option<Tab>> = eng
        .ft_levels(leaves_tab, nt_pad, depth)
        .map_err(|e| format!("ak3_v6den: ft_levels {e:?}"))?
        .into_iter()
        .map(Some)
        .collect();

    // Copy ONLY the DEN_TREES public fraction-tree root pairs to Class::Work (zero Secret D2H).
    let lv0 = levels[0].take().ok_or("ak3_v6den: missing level 0")?;
    let mut pub_roots = DevBuf::<u64>::uninit_on(3 * 2 * DEN_TREES, Class::Work, stream)
        .map_err(|e| format!("ak3_v6den: pub_roots {e:?}"))?;
    d2d_words(pub_roots.ptr_mut(), lv0.ptr(), 3 * 2 * DEN_TREES, stream, "db_ft_roots")?;
    let top_w = pub_roots
        .download_on(stream)
        .map_err(|e| format!("ak3_v6den: download roots {e:?}"))?;
    drop(lv0);
    let roots: Vec<[C; 2]> = (0..DEN_TREES)
        .map(|t| {
            let p = [top_w[6 * t], top_w[6 * t + 1], top_w[6 * t + 2]];
            let q = [top_w[6 * t + 3], top_w[6 * t + 4], top_w[6 * t + 5]];
            Ok([to_c(p)?, to_c(q)?])
        })
        .collect::<Res<_>>()?;
    let flat_roots: Vec<C> = roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat_roots);

    let mut z: Vec<C> = (0..k).map(|_| C::challenge(ch, FT_STACK)).collect();
    let two = C::from_base(B::from(2u64));
    let inv2 = two.inverse().ok_or("ak3_v6den: inv2")?;
    let inv2_e3 = of_c(inv2);

    let mut partials_sec = SecSlice::zeroed_on(3 * MAX_BLOCKS * (DEG_MAX + 1), stream)
        .map_err(|e| format!("ak3_v6den: ft partials_sec {e:?}"))?;
    let mut pub_round = DevBuf::<u64>::zeroed_on(3 * 3, Class::Work, stream)
        .map_err(|e| format!("ak3_v6den: ft pub_round {e:?}"))?;
    let mut pub_fin = DevBuf::<u64>::zeroed_on(3 * 4, Class::Work, stream)
        .map_err(|e| format!("ak3_v6den: ft pub_fin {e:?}"))?;

    let mut layers = Vec::with_capacity(depth);
    for d_j in 0..depth {
        let j = k + d_j;
        let sc_len = 1usize << j;
        let lam = C::challenge(ch, FT_STACK_LAM);

        let lv = levels[d_j + 1].take().ok_or("ak3_v6den: missing ft level")?;
        let mut sc = Sc::new_uninit(eng, 5, sc_len).map_err(|e| format!("ak3_v6den: sc {e:?}"))?;
        // Split each of the 4 stacked trees into 4 contiguous tables of length 2^d_j and pack
        // into sc slots 1..=4 (p0, q0, p1, q1) of length 4 * 2^d_j.
        let per_tree = 1usize << d_j;
        let mut tmp_sc = Sc::new_uninit(eng, 5, per_tree).map_err(|e| format!("ak3_v6den: tmp_sc {e:?}"))?;
        for t in 0..nt_pad {
            let src_t = unsafe { lv.ptr().add(3 * t * 4 * per_tree) };
            eng.ft_split_tree(src_t, 0, &mut tmp_sc)
                .map_err(|e| format!("ak3_v6den: ft_split_tree {e:?}"))?;
            for s_idx in 1..=4usize {
                let dst = unsafe { sc.slot(s_idx).add(3 * t * per_tree) };
                let src = tmp_sc.slot(s_idx) as *const u64;
                d2d_words(dst, src, 3 * per_tree, stream, "db_ft_pack_slot")?;
            }
        }
        drop(tmp_sc);
        drop(lv);

        // f = slot0 * (slot1 * slot4 + slot3 * slot2 + lam * slot2 * slot4).
        let (s0, p0, q0, p1, q1) = (Poly::<C>::v(0), Poly::v(1), Poly::v(2), Poly::v(3), Poly::v(4));
        let f = s0.mul(&p0.mul(&q1).add(&p1.mul(&q0)).add(&q0.mul(&q1).scale(lam)));
        let prog_host = f.encode()?;
        let prog = eng.upload(&prog_host).map_err(|e| format!("ak3_v6den: prog {e:?}"))?;

        let mut rounds = Vec::with_capacity(j);
        let mut y = Vec::with_capacity(j);
        for i in 0..j {
            // eq([inv2, z[i+1..]]) is constant (1/2) * eq(z[i+1..], m) across variable 0, so
            // s(X) = (1/2) * t(X) for X in {0, 1, 2} with zero division by z_i or 1 - z_i.
            let mut ze_i = Vec::with_capacity(j - i);
            ze_i.push(inv2_e3);
            for &zc in &z[i + 1..] {
                ze_i.push(of_c(zc));
            }
            eng.eq_into(&ze_i, sc.slot(0)).map_err(|e| format!("ak3_v6den: eq_into {e:?}"))?;
            let rc = unsafe {
                ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                    sc.base(),
                    sc.len as u64,
                    sc.ntab as u32,
                    prog.ptr(),
                    prog_host.as_ptr(),
                    f.0.len() as u32,
                    2,
                    partials_sec.as_mut_ptr(),
                    pub_round.ptr_mut(),
                    stream.raw(),
                )
            };
            if rc != 0 {
                return Err(format!("ak3_v6den: ft sc_round_plan rc={rc}"));
            }
            let rw = pub_round
                .download_on(stream)
                .map_err(|e| format!("ak3_v6den: ft pub_round download {e:?}"))?;
            let t0: C = two * to_c::<C>([rw[0], rw[1], rw[2]])?;
            let t2: C = two * to_c::<C>([rw[6], rw[7], rw[8]])?;
            let msg = vec![t0, t2];
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            rounds.push(msg);
            y.push(r);
            sc.fold(eng, of_c(r)).map_err(|e| format!("ak3_v6den: sc.fold {e:?}"))?;
        }
        if sc.len != 1 {
            return Err("ak3_v6den: ft sc.len != 1 at finals".to_string());
        }
        // Slots 1..=4 at sc.len == 1 hold the 4 public wire children [a0, b0, a1, b1] contiguously.
        d2d_words(pub_fin.ptr_mut(), unsafe { sc.base().add(3) }, 12, stream, "db_ft_children")?;
        let fw = pub_fin
            .download_on(stream)
            .map_err(|e| format!("ak3_v6den: ft pub_fin download {e:?}"))?;
        let children = [
            to_c([fw[0], fw[1], fw[2]])?,
            to_c([fw[3], fw[4], fw[5]])?,
            to_c([fw[6], fw[7], fw[8]])?,
            to_c([fw[9], fw[10], fw[11]])?,
        ];
        absorb_ext(ch, FT_CHILDREN, &children);
        let xi = C::challenge(ch, FT_LAYER);
        let mut zn = Vec::with_capacity(y.len() + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
        layers.push(StackLayer { rounds, children });
    }

    // Evaluate unstack[t] = q_t~(leaf_z) directly on device into Class::Work (zero Secret D2H).
    let leaf_z = &z[..depth];
    let leaf_z_e3: Vec<E3> = leaf_z.iter().map(|&c| of_c(c)).collect();
    let eq_leaf = eng.eq(&leaf_z_e3).map_err(|e| format!("ak3_v6den: eq_leaf {e:?}"))?;
    let mut pub_unstack = DevBuf::<u64>::zeroed_on(3, Class::Work, stream)
        .map_err(|e| format!("ak3_v6den: pub_unstack {e:?}"))?;
    let mut unstack = Vec::with_capacity(DEN_TREES);
    let mut w = [C::zero(); DEN_TREES];
    for t in DenTree::ALL {
        // k_den_tree_leaves sets q_t[x] = g_t - embed(leaf_t[x]), so q_t[x].c0 = g_t.c0 - leaf_t[x]
        // while (q_t[x].c1, q_t[x].c2) == (g_t.c1, g_t.c2) is constant across x; since
        // sum_x eq(leaf_z, x) == 1, adding g_t - g_t.c0 recovers exact q_t~(leaf_z) with 0 extra D2H.
        let g_t = gamma - mu * C::from_base(B::from(t.tag() as u64));
        let rc = unsafe {
            ak3_ffi::zkml_1to1_ak3_dot(
                eq_leaf.ptr(),
                q_ptrs[t.pos()],
                3,
                len as u64,
                partials_sec.as_mut_ptr(),
                pub_unstack.ptr_mut(),
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("ak3_v6den: ft dot unstack rc={rc}"));
        }
        let qw = pub_unstack
            .download_on(stream)
            .map_err(|e| format!("ak3_v6den: pub_unstack download {e:?}"))?;
        let q_c0_dot = to_c::<C>([qw[0], qw[1], qw[2]])?;
        let g_t_rest = g_t - C::from_base(g_t.coords()[0]);
        let q_val = q_c0_dot + g_t_rest;
        unstack.push(q_val);
        // q_t~(leaf_z) = g_t - (1 - leaf_z[n]) * leaf_t~(leaf_z[..n]) = g_t - w[t].
        w[t.pos()] = g_t - q_val;
    }
    partials_sec.scrub_now().map_err(|e| format!("ak3_v6den: ft partials scrub {e:?}"))?;
    absorb_ext(ch, FT_UNSTACK, &unstack);
    let _ = n;
    let claims = leaf_claims(shape, w, leaf_z)
        .ok_or_else(|| "ak3_v6den: leaf_claims shape mismatch".to_string())?;
    Ok(GpuDbPrologueState {
        main_root,
        stack: StackProof { roots, layers, unstack },
        leaf_claims: claims,
        zeta: leaf_z.to_vec(),
    })
}

/// Evaluates `col~(pt) + pad[pad_idx]` completely on device, returning ONLY the masked public
/// value (zero Secret D2H of `col~(pt)` or `pad`).
fn eval_masked_den_claim_dev<C: ChallengeField>(
    eng: &Eng,
    col_base_ptr: *const u64,
    len: usize,
    pt: &[C],
    pad_ptr: *const u64,
) -> Res<C> {
    let stream = eng.stream();
    let pt_e3: Vec<E3> = pt.iter().map(|&c| of_c(c)).collect();
    let eq_t = eng.eq(&pt_e3).map_err(|e| format!("ak3_v6den: claim eq {e:?}"))?;
    let mut partials = SecSlice::zeroed_on(3 * MAX_BLOCKS, stream)
        .map_err(|e| format!("ak3_v6den: claim partials {e:?}"))?;
    let mut dot_sec = SecSlice::zeroed_on(3, stream)
        .map_err(|e| format!("ak3_v6den: claim dot_sec {e:?}"))?;
    let rc = unsafe {
        ak3_ffi::zkml_1to1_ak3_dot(
            eq_t.ptr(),
            col_base_ptr,
            1,
            len as u64,
            partials.as_mut_ptr(),
            dot_sec.as_mut_ptr(),
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(format!("ak3_v6den: claim dot rc={rc}"));
    }
    let mut pub_out = DevBuf::<u64>::zeroed_on(3, Class::Work, stream)
        .map_err(|e| format!("ak3_v6den: claim pub_out {e:?}"))?;
    eng.lincomb_into(&[(dot_sec.as_ptr(), ONE), (pad_ptr, ONE)], 1, pub_out.ptr_mut())
        .map_err(|e| format!("ak3_v6den: claim pad_add {e:?}"))?;
    let w = pub_out.download_on(stream).map_err(|e| format!("ak3_v6den: claim download {e:?}"))?;
    dot_sec.scrub_now().map_err(|e| format!("ak3_v6den: dot scrub {e:?}"))?;
    partials.scrub_now().map_err(|e| format!("ak3_v6den: partials scrub {e:?}"))?;
    to_c([w[0], w[1], w[2]])
}

/// Evaluates masked E3 Den claim pair `[u~(pt) + p_a, c~(pt) + p_b]` on device (zero Secret D2H).
pub fn eval_e3_dclaim_masked_gpu<C: ChallengeField>(
    eng: &Eng,
    shape: &DenShape,
    slots: &DenSlotsBuf,
    den_pads_dev: &SecretDevU64,
    head: usize,
    block: usize,
    theta: &[C],
) -> Res<[C; 2]> {
    let blocks = blocks_of(shape).map_err(|e| format!("ak3_v6den: blocks {e:?}"))?;
    let pt = e3_point(shape, blocks[block], head, theta)
        .ok_or_else(|| "ak3_v6den: e3_point shape".to_string())?;
    let ia = shape.e3_claim_index(head, block, 0).ok_or("ak3_v6den: e3_claim_index a")?;
    let ib = shape.e3_claim_index(head, block, 1).ok_or("ak3_v6den: e3_claim_index b")?;
    let len = shape.cells_per_slot();
    let u_ptr = slots.packed().as_ptr();
    let c_ptr = unsafe { slots.packed().as_ptr().add(2 * len) };
    let pa = unsafe { den_pads_dev.as_ptr().add(3 * ia) };
    let pb = unsafe { den_pads_dev.as_ptr().add(3 * ib) };
    Ok([
        eval_masked_den_claim_dev(eng, u_ptr, len, &pt, pa)?,
        eval_masked_den_claim_dev(eng, c_ptr, len, &pt, pb)?,
    ])
}

/// GPU Phase C DB closing (`T38-2`): binds E3 `(theta, dclaim)` pairs, evaluates masked requant
/// pairs on device, and proves the 6-column masked DB sum-check via `ak3_ffi::zkml_1to1_ak3_sc_round_plan`
/// + `MaskedLoop` (`ak3_msc.cu`), emitting a `DbLayerFoldedProof<C>` byte-equal with
/// `den_stack::reference::prove_db_closing_v6` with zero Secret D2H and zero clear DB finals.
#[allow(clippy::too_many_arguments)]
pub fn prove_db_closing_v6_gpu<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    shape: &DenShape,
    slots: &DenSlotsBuf,
    den_pads_dev: &SecretDevU64,
    db_mask_effs_dev: SecSlice,
    st: GpuDbPrologueState<C>,
    e3_thetas: Vec<Vec<C>>,
    e3_dclaims: Vec<[C; 2]>,
    ch: &mut F,
) -> Res<DbLayerFoldedProof<C>> {
    let n = shape.n_den();
    let len = shape.cells_per_slot();
    let stream = eng.stream();
    let blocks = blocks_of(shape).map_err(|e| format!("ak3_v6den: blocks {e:?}"))?;
    if e3_thetas.len() != shape.heads * shape.e3_blocks
        || e3_dclaims.len() != shape.heads * shape.e3_blocks
    {
        return Err("ak3_v6den: e3 claim count mismatch".to_string());
    }
    if den_pads_dev.len() != 3 * shape.pad_cells() {
        return Err("ak3_v6den: den_pads_dev length mismatch".to_string());
    }

    let claim_count = zkml_verifier::db_commit::DbRefusal::ClaimCount.name();
    if st.leaf_claims.len() != zkml_verifier::db_commit::DEN_TREES {
        return Err(format!("ak3_v6den: {claim_count}: {} leaf slots", st.leaf_claims.len()));
    }
    let mut claims = st.leaf_claims;
    for h in 0..shape.heads {
        for (b, blk) in blocks.iter().enumerate() {
            let idx = h * shape.e3_blocks + b;
            let pt = e3_point(shape, *blk, h, &e3_thetas[idx])
                .ok_or_else(|| "ak3_v6den: e3_point".to_string())?;
            claims.extend(e3_claim_pair(&pt, &e3_dclaims[idx]));
        }
    }

    let u_ptr = slots.packed().as_ptr();
    let ul_ptr = unsafe { slots.packed().as_ptr().add(len) };
    let c_ptr = unsafe { slots.packed().as_ptr().add(2 * len) };
    let mut req = Vec::with_capacity(shape.heads);
    for h in 0..shape.heads {
        let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
        let pt = req_point(shape, h, &rho_row).ok_or_else(|| "ak3_v6den: req_point".to_string())?;
        let ia = shape.req_claim_index(h, 0).ok_or("ak3_v6den: req_claim_index a")?;
        let ib = shape.req_claim_index(h, 1).ok_or("ak3_v6den: req_claim_index b")?;
        let pa = unsafe { den_pads_dev.as_ptr().add(3 * ia) };
        let pb = unsafe { den_pads_dev.as_ptr().add(3 * ib) };
        let v = [
            eval_masked_den_claim_dev(eng, u_ptr, len, &pt, pa)?,
            eval_masked_den_claim_dev(eng, c_ptr, len, &pt, pb)?,
        ];
        absorb_ext(ch, SC_FINALS, &v);
        claims.extend(req_claim_pair(&pt, &v));
        req.push(v);
    }
    if claims.len() != shape.n_claims() {
        return Err(format!("ak3_v6den: {claim_count}: {} claims, N_D {}", claims.len(), shape.n_claims()));
    }

    let lam = C::challenge(ch, DB_LAMBDA);
    // Weight tables `wt[0..6]` depend solely on public verifier challenges (lam, pts).
    let mut wt_host = weight_tables(n, &claims, lam, [true; 3]).to_vec();
    for t in 0..DEN_PAD_COORDS {
        let e = coord_unit::<C>(t).ok_or("ak3_v6den: coord_unit")?;
        let mut wtab = vec![C::zero(); len];
        let mut lp = C::one();
        for x in 0..shape.pad_cells() {
            if x < shape.n_claims() {
                wtab[x] = e * lp;
                lp *= lam;
            }
        }
        wt_host.push(wtab);
    }

    // Build 12-slot Sc on device: slots 0..6 = public wt[0..6]; slots 6..12 = secret ct[0..6]
    // (u, ul, c lifted from DenSlotsBuf; pad_0, pad_1, pad_2 deinterleaved + lifted on device).
    let mut sc = Sc::new_uninit(eng, 12, len).map_err(|e| format!("ak3_v6den: db sc {e:?}"))?;
    for k in 0..6usize {
        let e3_w: Vec<E3> = wt_host[k].iter().map(|&c| of_c(c)).collect();
        let tab = eng.upload_tab(&e3_w).map_err(|e| format!("ak3_v6den: wt upload {e:?}"))?;
        sc.set(eng, k, &tab).map_err(|e| format!("ak3_v6den: sc.set wt {e:?}"))?;
    }
    eng.lift_ptr_into(u_ptr, len, sc.slot(6)).map_err(|e| format!("ak3_v6den: lift u {e:?}"))?;
    eng.lift_ptr_into(ul_ptr, len, sc.slot(7)).map_err(|e| format!("ak3_v6den: lift ul {e:?}"))?;
    eng.lift_ptr_into(c_ptr, len, sc.slot(8)).map_err(|e| format!("ak3_v6den: lift c {e:?}"))?;

    // Deinterleave device den_pads_dev into 3 base columns of length len (zero-padded) and lift.
    let pad_cells = shape.pad_cells();
    let mut pad_cols_dev = SecretDevU64::alloc_uninit(3 * len, stream)
        .map_err(|e| format!("ak3_v6den: pad_cols_dev {e:?}"))?;
    memset_zero_words(pad_cols_dev.as_mut_ptr(), 3 * len, stream, "db_pad_cols_zero")?;
    deinterleave_raw(
        den_pads_dev.as_ptr(),
        pad_cells,
        pad_cols_dev.as_mut_ptr(),
        0,
        len as u64,
        (2 * len) as u64,
        stream,
        "db_pad_deinterleave",
    )?;
    for t in 0..DEN_PAD_COORDS {
        let src_t = unsafe { pad_cols_dev.as_ptr().add(t * len) };
        eng.lift_ptr_into(src_t, len, sc.slot(9 + t))
            .map_err(|e| format!("ak3_v6den: lift pad {t} {e:?}"))?;
    }
    drop(pad_cols_dev);

    // Program f = sum_{k=0..6} slot[k] * slot[6 + k] (degree 2).
    let mut f = Poly::k(C::zero());
    for k in 0..6usize {
        f = f.add(&Poly::<C>::v(k).mul(&Poly::v(6 + k)));
    }
    let prog_host = f.encode()?;
    let prog = eng.upload(&prog_host).map_err(|e| format!("ak3_v6den: db prog {e:?}"))?;

    let mut partials_sec = SecSlice::zeroed_on(3 * MAX_BLOCKS * (DEG_MAX + 1), stream)
        .map_err(|e| format!("ak3_v6den: db partials_sec {e:?}"))?;
    let mut g_sec = SecSlice::zeroed_on(3 * 3, stream)
        .map_err(|e| format!("ak3_v6den: db g_sec {e:?}"))?;

    let degs = vec![2usize; n];
    let mut mloop = MaskedLoop::new(&degs, db_mask_effs_dev, stream)
        .map_err(|e| format!("ak3_v6den: db mloop new {e:?}"))?;
    let s_h = to_c(mloop.prep().map_err(|e| format!("ak3_v6den: db mloop prep {e:?}"))?)?;
    absorb_ext(ch, DB_MASK_SUM, &[s_h]);
    let eps = C::challenge(ch, DB_EPS);
    mloop.set_eps(of_c(eps)).map_err(|e| format!("ak3_v6den: db mloop set_eps {e:?}"))?;

    let mut rounds = Vec::with_capacity(n);
    for j in 0..n {
        let rc = unsafe {
            ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                sc.base(),
                sc.len as u64,
                sc.ntab as u32,
                prog.ptr(),
                prog_host.as_ptr(),
                f.0.len() as u32,
                2,
                partials_sec.as_mut_ptr(),
                g_sec.as_mut_ptr(),
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("ak3_v6den: db sc_round_plan rc={rc} at round {j}"));
        }
        let hj_w = mloop
            .round(&mut g_sec, 2, None)
            .map_err(|e| format!("ak3_v6den: db k_asm round {j} {e:?}"))?;
        let hj: Vec<C> = hj_w.into_iter().map(to_c).collect::<Res<_>>()?;
        absorb_ext(ch, SC_ROUND, &hj);
        let r = C::challenge(ch, SC_CH);
        mloop.fold(of_c(r)).map_err(|e| format!("ak3_v6den: db k_sum fold {j} {e:?}"))?;
        sc.fold(eng, of_c(r)).map_err(|e| format!("ak3_v6den: db sc fold {j} {e:?}"))?;
        rounds.push(hj);
    }

    mloop.finish().map_err(|e| format!("ak3_v6den: db mloop finish {e:?}"))?;
    g_sec.scrub_now().map_err(|e| format!("ak3_v6den: db g_sec scrub {e:?}"))?;
    partials_sec.scrub_now().map_err(|e| format!("ak3_v6den: db partials scrub {e:?}"))?;

    Ok(DbLayerFoldedProof {
        d_b_count: 0,
        clear_finals: Vec::new(),
        main_root: st.main_root,
        stack: st.stack,
        e3: e3_dclaims,
        req,
        rounds,
        mask_sum: vec![s_h],
    })
}

// ---------------------------------------------------------------------------
// T38-12: Single Device X3 Oracle-3 Commit (`YLo`, `YHi`) + Guard
// ---------------------------------------------------------------------------

static X3_COMMITTED_LAYERS: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());

/// Clears the `T38-12` single-commit tracker for `layer` (at layer start / new proof).
pub fn reset_x3_commit_guard(layer: u32) {
    X3_COMMITTED_LAYERS.lock().unwrap_or_else(|e| e.into_inner()).remove(&layer);
}

/// Clears all `T38-12` single-commit tracker entries.
pub fn clear_x3_commit_guards() {
    X3_COMMITTED_LAYERS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Hook for `0xF6` `X3` oracle-3 table commit (`T38-12`): strictly inert (`Ok(false)`) at every
/// non-`0xF6` byte; at exact `0xF6`, records the single commit for `layer` and refuses any
/// second commit attempt on the same layer with [`NAME_X3_DOUBLE_COMMIT`].
#[allow(dead_code)]
pub(crate) fn commit_x3_v6_hook(version: u8, layer: u16) -> Res<bool> {
    if !is_v6zk(version) {
        return Ok(false);
    }
    let mut guard = X3_COMMITTED_LAYERS.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.insert(u32::from(layer)) {
        return Err(format!("{NAME_X3_DOUBLE_COMMIT}: layer {layer} attempted a second X3 commit"));
    }
    Ok(true)
}

/// Output of [`commit_oracle3_exp_y_dev`]: single oracle-3 `GpuCommitment`, 32-byte C2' root
/// (byte-equal with `commit_oracle_root`), and device-resident `YLo`/`YHi` tables.
pub struct X3CommitOut<'s> {
    pub commit: GpuCommitment<'s>,
    pub root: [u8; 32],
    pub y_lo: Tab,
    pub y_hi: Tab,
}

/// `T38-12` single device X3 commit of oracle 3 (`YLo`, `YHi`) between `LS_BATCH` and `LS_GAMMA`.
///
/// Builds `YLo` and `YHi` directly on GPU via `eng.eq` + `eng.push` + `eng.lincomb_into`,
/// deinterleaves into device `exp_y_cells`, and invokes `GpuCommitment::commit_device` ONCE
/// (`oracle = 3`, `salted = true`, `zk = true`, `zk_e = true`), producing a root byte-equal
/// with CPU `commit_oracle_root`. Any second call for the same layer without
/// [`reset_x3_commit_guard`] is refused with [`NAME_X3_DOUBLE_COMMIT`].
#[allow(clippy::too_many_arguments)]
pub fn commit_oracle3_exp_y_dev<'s, C: ChallengeField>(
    eng: &Eng,
    version: u8,
    layer: u32,
    ex: &ExpLayer,
    heads: usize,
    map: &LayerMap,
    exp_y_log_m: u32,
    seed: &'s GpuSeed,
    z_lo_dev: &[Vec<&DevBuf<u64>>],
    z_hi_dev: &[Vec<&DevBuf<u64>>],
    rhos: &[Vec<Vec<C>>],
    beta_lo: &[C],
    beta_hi: &[C],
    c2p_params: &Params,
) -> Res<X3CommitOut<'s>> {
    if !is_v6zk(version) {
        return Err(format!("ak3_v6den: X3 commit requires 0xF6, got {version:#04x}"));
    }
    let layer_u16 = u16::try_from(layer).map_err(|_| "ak3_v6den: layer u16 overflow".to_string())?;
    commit_x3_v6_hook(version, layer_u16)?;

    let blks = ex.blocks();
    let nb = blks.len();
    let total = heads * nb;
    if beta_lo.len() != total || beta_hi.len() != total || z_lo_dev.len() != heads || z_hi_dev.len() != heads {
        return Err("ak3_v6den: X3 input shape mismatch".to_string());
    }
    let len_lo = 1usize << (ex.lb as usize);
    let len_hi = 1usize << (ex.hb as usize);
    let stream = eng.stream();

    // Accumulate YLo and YHi on GPU via eng.eq + eng.push + eng.lincomb_into (zero Secret D2H).
    let mut y_lo_buf = eng.uninit(3 * len_lo).map_err(|e| format!("ak3_v6den: y_lo alloc {e:?}"))?;
    let mut y_hi_buf = eng.uninit(3 * len_hi).map_err(|e| format!("ak3_v6den: y_hi alloc {e:?}"))?;
    memset_zero_words(y_lo_buf.ptr_mut(), 3 * len_lo, stream, "y_lo_zero")?;
    memset_zero_words(y_hi_buf.ptr_mut(), 3 * len_hi, stream, "y_hi_zero")?;

    for h in 0..heads {
        for b in 0..nb {
            let idx = h * nb + b;
            let rho_e3: Vec<E3> = rhos[h][b].iter().map(|&c| of_c(c)).collect();
            let eq_r = eng.eq(&rho_e3).map_err(|e| format!("ak3_v6den: X3 eq {e:?}"))?;
            let push_lo = eng
                .push(&eq_r, z_lo_dev[h][b], len_lo)
                .map_err(|e| format!("ak3_v6den: X3 push lo {e:?}"))?;
            eng.lincomb_into(
                &[(y_lo_buf.ptr(), ONE), (push_lo.ptr(), of_c(beta_lo[idx]))],
                len_lo,
                y_lo_buf.ptr_mut(),
            )
            .map_err(|e| format!("ak3_v6den: X3 acc lo {e:?}"))?;
            drop(push_lo);

            let push_hi = eng
                .push(&eq_r, z_hi_dev[h][b], len_hi)
                .map_err(|e| format!("ak3_v6den: X3 push hi {e:?}"))?;
            eng.lincomb_into(
                &[(y_hi_buf.ptr(), ONE), (push_hi.ptr(), of_c(beta_hi[idx]))],
                len_hi,
                y_hi_buf.ptr_mut(),
            )
            .map_err(|e| format!("ak3_v6den: X3 acc hi {e:?}"))?;
            drop(push_hi);
        }
    }

    let y_lo = Tab { buf: y_lo_buf, n: len_lo };
    let y_hi = Tab { buf: y_hi_buf, n: len_hi };

    // Deinterleave YLo and YHi into device exp_y_cells (oracle 3) and commit ONCE.
    let exp_y_log_n = map.exp_y.log_n;
    let exp_y_cells_len = 1usize << (exp_y_log_n as usize);
    let mut exp_y_cells: ScrubBuf =
        eng.uninit(exp_y_cells_len).map_err(|e| format!("ak3_v6den: exp_y_cells {e:?}"))?;
    memset_zero_words(exp_y_cells.ptr_mut(), exp_y_cells_len, stream, "exp_y_zero")?;

    let lo_offs = [
        map.exp_y.find(CommitId::YLo, 0).ok_or("ak3_v6den: missing YLo 0")?.offset,
        map.exp_y.find(CommitId::YLo, 1).ok_or("ak3_v6den: missing YLo 1")?.offset,
        map.exp_y.find(CommitId::YLo, 2).ok_or("ak3_v6den: missing YLo 2")?.offset,
    ];
    let hi_offs = [
        map.exp_y.find(CommitId::YHi, 0).ok_or("ak3_v6den: missing YHi 0")?.offset,
        map.exp_y.find(CommitId::YHi, 1).ok_or("ak3_v6den: missing YHi 1")?.offset,
        map.exp_y.find(CommitId::YHi, 2).ok_or("ak3_v6den: missing YHi 2")?.offset,
    ];
    deinterleave_raw(
        y_lo.ptr(),
        len_lo,
        exp_y_cells.ptr_mut(),
        lo_offs[0],
        lo_offs[1],
        lo_offs[2],
        stream,
        "x3_deinterleave_lo",
    )?;
    deinterleave_raw(
        y_hi.ptr(),
        len_hi,
        exp_y_cells.ptr_mut(),
        hi_offs[0],
        hi_offs[1],
        hi_offs[2],
        stream,
        "x3_deinterleave_hi",
    )?;
    stream.sync("ak3_v6den::x3_pre_commit").map_err(|e| format!("ak3_v6den: x3 sync {e:?}"))?;

    let cfg = CommitCfg {
        layer,
        oracle: ORACLE_EXP_Y_ID,
        salted: true,
        zk: true,
        zk_e: true,
    };
    let shape = Shape { log_n: exp_y_log_n, log_m: exp_y_log_m };
    // SAFETY: exp_y_cells holds 2^exp_y_log_n valid device u64 words; stream was synchronized.
    let commit = unsafe { GpuCommitment::commit_device(seed, exp_y_cells.ptr(), shape, cfg, c2p_params) }
        .map_err(|e| format!("ak3_v6den: commit_device oracle 3 {e:?}"))?;
    let root = commit.root();
    drop(exp_y_cells);

    Ok(X3CommitOut { commit, root, y_lo, y_hi })
}

// ---------------------------------------------------------------------------
// T38-2 + T38-12 + T38-17: Full Live 0xF6 GPU Exp Epilogue
// ---------------------------------------------------------------------------

/// Output of [`prove_exp_epi_v6_gpu`].
pub struct GpuExpEpiOut<'s> {
    pub epi: ExpEpiV6Proof<C3>,
    pub y_commit: GpuCommitment<'s>,
    pub secret_d2h_delta: u64,
    pub ak3_peak_bytes: usize,
}

/// Unified `R-ORDER` (`B1`) GPU exp epilogue tail consuming pre-drawn `(beta_lo, beta_hi, gamma_ls)`
/// and an ALREADY-COMMITTED single oracle-3 [`X3CommitOut`] (zero duplicate `LS_BATCH`/`LS_ROOT`/
/// `LS_GAMMA` draws, zero duplicate oracle-3 commit) with host-supplied [`GpuExpLsMasks`].
/// Byte-equal on `sm_90` with `den_p10_c1b::test_ref::prove_exp_epi_v6_ref_tail`.
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_epi_v6_gpu_tail<'s, F: FsChain>(
    eng: &Eng,
    version: u8,
    ex: &ExpLayer,
    heads: usize,
    x3: X3CommitOut<'s>,
    z_lo_dev: &[Vec<&DevBuf<u64>>],
    z_hi_dev: &[Vec<&DevBuf<u64>>],
    rhos: &[Vec<Vec<C3>>],
    beta_lo: &[C3],
    beta_hi: &[C3],
    gamma_ls: C3,
    atom_masks_a_dev: &[Vec<&SecSlice>],
    tab_round_effs_dev: SecSlice,
    ls_masks: &GpuExpLsMasks,
    ch: &mut F,
) -> Res<GpuExpEpiOut<'s>> {
    if !is_v6zk(version) {
        return Err(format!("ak3_v6den: epilogue tail requires 0xF6, got {version:#04x}"));
    }
    let d2h_before = crate::gpu1to1::ak3_mem::secret_d2h_count();
    let blks = ex.blocks();
    let nb = blks.len();
    let total = heads * nb;
    if beta_lo.len() != total || beta_hi.len() != total {
        return Err(format!(
            "ak3_v6den: epilogue tail beta len ({}, {}) != {total}",
            beta_lo.len(),
            beta_hi.len()
        ));
    }
    let stream = eng.stream();
    let mut flat_z_lo = Vec::with_capacity(total);
    let mut flat_z_hi = Vec::with_capacity(total);
    let mut flat_rhos = Vec::with_capacity(total);
    for h in 0..heads {
        for b in 0..nb {
            flat_z_lo.push(z_lo_dev[h][b]);
            flat_z_hi.push(z_hi_dev[h][b]);
            flat_rhos.push(rhos[h][b].as_slice());
        }
    }
    let mut y_lo_dev = DevBuf::<u64>::uninit_on(3 * x3.y_lo.n, Class::Secret, stream)
        .map_err(|e| format!("ak3_v6den: y_lo_dev {e:?}"))?;
    d2d_words(y_lo_dev.ptr_mut(), x3.y_lo.ptr(), 3 * x3.y_lo.n, stream, "y_lo_dev_copy")?;
    let mut y_hi_dev = DevBuf::<u64>::uninit_on(3 * x3.y_hi.n, Class::Secret, stream)
        .map_err(|e| format!("ak3_v6den: y_hi_dev {e:?}"))?;
    d2d_words(y_hi_dev.ptr_mut(), x3.y_hi.ptr(), 3 * x3.y_hi.n, stream, "y_hi_dev_copy")?;

    let tile = v6_ls_tile(version)?;
    let ls_lo_out = prove_exp_ls_pair_masked_gpu_with_tile(
        eng,
        &ls_masks.plan.lo,
        &ls_masks.lo,
        nb,
        &flat_z_lo,
        &flat_rhos,
        beta_lo,
        &y_lo_dev,
        gamma_ls,
        tile,
        ch,
    )?;
    let ls_hi_out = prove_exp_ls_pair_masked_gpu_with_tile(
        eng,
        &ls_masks.plan.hi,
        &ls_masks.hi,
        nb,
        &flat_z_hi,
        &flat_rhos,
        beta_hi,
        &y_hi_dev,
        gamma_ls,
        tile,
        ch,
    )?;
    drop(y_lo_dev);
    drop(y_hi_dev);

    let (epi, secret_d2h_delta) = prove_exp_epi_x7_tab_tail(
        eng,
        ex,
        heads,
        x3.root,
        &x3.y_lo,
        rhos,
        beta_lo,
        atom_masks_a_dev,
        tab_round_effs_dev,
        ls_lo_out.proof,
        ls_hi_out.proof,
        d2h_before,
        ch,
    )?;
    Ok(GpuExpEpiOut { epi, y_commit: x3.commit, secret_d2h_delta, ak3_peak_bytes: crate::gpu1to1::ak3_mem::peak_bytes() })
}

/// Pure-device unified `R-ORDER` (`B1` + `W5 M-L6`) GPU exp epilogue tail consuming device-resident
/// [`GpuExpLsMasksDev`] (zero host `Gl3` copies, zero Secret D2H, zero duplicate draws/commits).
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_epi_v6_gpu_tail_dev<'s, F: FsChain>(
    eng: &Eng,
    version: u8,
    ex: &ExpLayer,
    heads: usize,
    x3: X3CommitOut<'s>,
    z_lo_dev: &[Vec<&DevBuf<u64>>],
    z_hi_dev: &[Vec<&DevBuf<u64>>],
    rhos: &[Vec<Vec<C3>>],
    beta_lo: &[C3],
    beta_hi: &[C3],
    gamma_ls: C3,
    atom_masks_a_dev: &[Vec<&SecSlice>],
    tab_round_effs_dev: SecSlice,
    ls_masks_dev: &GpuExpLsMasksDev,
    ch: &mut F,
) -> Res<GpuExpEpiOut<'s>> {
    let (epi, secret_d2h_delta) = prove_exp_epi_v6_gpu_tail_held(
        eng,
        version,
        ex,
        heads,
        x3.root,
        &x3.y_lo,
        &x3.y_hi,
        z_lo_dev,
        z_hi_dev,
        rhos,
        beta_lo,
        beta_hi,
        gamma_ls,
        atom_masks_a_dev,
        tab_round_effs_dev,
        ls_masks_dev,
        ch,
    )?;
    Ok(GpuExpEpiOut { epi, y_commit: x3.commit, secret_d2h_delta, ak3_peak_bytes: crate::gpu1to1::ak3_mem::peak_bytes() })
}

/// As [`prove_exp_epi_v6_gpu_tail_dev`] on the layer epilogue's own oracle-3 `YLo`/`YHi`
/// tables and root (already committed and absorbed): no second X3 commit.
/// Returns the epilogue proof and the Secret D2H count of this call.
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_epi_v6_gpu_tail_held<F: FsChain>(
    eng: &Eng,
    version: u8,
    ex: &ExpLayer,
    heads: usize,
    y_root: [u8; 32],
    y_lo: &Tab,
    y_hi: &Tab,
    z_lo_dev: &[Vec<&DevBuf<u64>>],
    z_hi_dev: &[Vec<&DevBuf<u64>>],
    rhos: &[Vec<Vec<C3>>],
    beta_lo: &[C3],
    beta_hi: &[C3],
    gamma_ls: C3,
    atom_masks_a_dev: &[Vec<&SecSlice>],
    tab_round_effs_dev: SecSlice,
    ls_masks_dev: &GpuExpLsMasksDev,
    ch: &mut F,
) -> Res<(ExpEpiV6Proof<C3>, u64)> {
    if !is_v6zk(version) {
        return Err(format!("ak3_v6den: epilogue tail dev requires 0xF6, got {version:#04x}"));
    }
    let d2h_before = crate::gpu1to1::ak3_mem::secret_d2h_count();
    let blks = ex.blocks();
    let nb = blks.len();
    let total = heads * nb;
    if beta_lo.len() != total || beta_hi.len() != total {
        return Err(format!(
            "ak3_v6den: epilogue tail dev beta len ({}, {}) != {total}",
            beta_lo.len(),
            beta_hi.len()
        ));
    }
    let stream = eng.stream();
    let mut flat_z_lo = Vec::with_capacity(total);
    let mut flat_z_hi = Vec::with_capacity(total);
    let mut flat_rhos = Vec::with_capacity(total);
    for h in 0..heads {
        for b in 0..nb {
            flat_z_lo.push(z_lo_dev[h][b]);
            flat_z_hi.push(z_hi_dev[h][b]);
            flat_rhos.push(rhos[h][b].as_slice());
        }
    }
    let mut y_lo_dev = DevBuf::<u64>::uninit_on(3 * y_lo.n, Class::Secret, stream)
        .map_err(|e| format!("ak3_v6den: y_lo_dev {e:?}"))?;
    d2d_words(y_lo_dev.ptr_mut(), y_lo.ptr(), 3 * y_lo.n, stream, "y_lo_dev_copy")?;
    let mut y_hi_dev = DevBuf::<u64>::uninit_on(3 * y_hi.n, Class::Secret, stream)
        .map_err(|e| format!("ak3_v6den: y_hi_dev {e:?}"))?;
    d2d_words(y_hi_dev.ptr_mut(), y_hi.ptr(), 3 * y_hi.n, stream, "y_hi_dev_copy")?;

    let tile = v6_ls_tile(version)?;
    let ls_lo_out = prove_exp_ls_pair_masked_gpu_dev_with_tile(
        eng,
        &ls_masks_dev.plan.lo,
        &ls_masks_dev.lo,
        nb,
        &flat_z_lo,
        &flat_rhos,
        beta_lo,
        &y_lo_dev,
        gamma_ls,
        tile,
        ch,
    )?;
    let ls_hi_out = prove_exp_ls_pair_masked_gpu_dev_with_tile(
        eng,
        &ls_masks_dev.plan.hi,
        &ls_masks_dev.hi,
        nb,
        &flat_z_hi,
        &flat_rhos,
        beta_hi,
        &y_hi_dev,
        gamma_ls,
        tile,
        ch,
    )?;
    drop(y_lo_dev);
    drop(y_hi_dev);

    prove_exp_epi_x7_tab_tail(
        eng,
        ex,
        heads,
        y_root,
        y_lo,
        rhos,
        beta_lo,
        atom_masks_a_dev,
        tab_round_effs_dev,
        ls_lo_out.proof,
        ls_hi_out.proof,
        d2h_before,
        ch,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_exp_epi_x7_tab_tail<F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    heads: usize,
    y_root: [u8; 32],
    y_lo: &Tab,
    rhos: &[Vec<Vec<C3>>],
    beta_lo: &[C3],
    atom_masks_a_dev: &[Vec<&SecSlice>],
    tab_round_effs_dev: SecSlice,
    ls_lo_proof: zkml_reduction::fasr_next::exp::ExpLsPairMaskedProof<C3>,
    ls_hi_proof: zkml_reduction::fasr_next::exp::ExpLsPairMaskedProof<C3>,
    d2h_before: u64,
    ch: &mut F,
) -> Res<(ExpEpiV6Proof<C3>, u64)> {
    let blks = ex.blocks();
    let nb = blks.len();
    let lb = ex.lb as usize;
    let one = C3::from(1u64);
    let stream = eng.stream();

    // 4. X7: accumulate mask_a_sum = sum_{h,b} beta_lo[h,b] * kap_a[h,b] * atom_mask_a[h,b]
    //    strictly on device into Class::Secret SecSlice (zero Secret D2H).
    let mut mask_a_sum_sec =
        SecSlice::zeroed_on(3, stream).map_err(|e| format!("ak3_v6den: mask_a_sum {e:?}"))?;
    for h in 0..heads {
        for b in 0..nb {
            let idx = h * nb + b;
            let rho = &rhos[h][b];
            let r_idx = e3_atom_round_indices(rho.len())
                .ok_or_else(|| "ak3_v6den: e3_atom_round_indices".to_string())?;
            let r_a = rho[r_idx[3]];
            let kap_a = r_a * (one - r_a);
            let coef = beta_lo[idx] * kap_a;
            eng.lincomb_into(
                &[(mask_a_sum_sec.as_ptr(), ONE), (atom_masks_a_dev[h][b].as_ptr(), of_c(coef))],
                1,
                mask_a_sum_sec.as_mut_ptr(),
            )
            .map_err(|e| format!("ak3_v6den: mask_a_sum acc {e:?}"))?;
        }
    }

    // X7 masked degree-2 TabExp sum-check over lb variables via ak3 Sc + MaskedLoop.
    let len_lo = 1usize << lb;
    let tab_host: Vec<E3> = ex.tab.iter().map(|&v| [b_u64(v), 0, 0]).collect();
    let tab_dev = eng.upload_tab(&tab_host).map_err(|e| format!("ak3_v6den: tab upload {e:?}"))?;
    let mut sc = Sc::new_uninit(eng, 2, len_lo).map_err(|e| format!("ak3_v6den: tab sc {e:?}"))?;
    sc.set(eng, 0, &tab_dev).map_err(|e| format!("ak3_v6den: sc.set tab {e:?}"))?;
    sc.set(eng, 1, y_lo).map_err(|e| format!("ak3_v6den: sc.set y_lo {e:?}"))?;
    drop(tab_dev);

    let f = Poly::<C3>::v(0).mul(&Poly::v(1));
    let prog_host = f.encode()?;
    let prog = eng.upload(&prog_host).map_err(|e| format!("ak3_v6den: tab prog {e:?}"))?;
    let mut partials_sec = SecSlice::zeroed_on(3 * MAX_BLOCKS * (DEG_MAX + 1), stream)
        .map_err(|e| format!("ak3_v6den: tab partials {e:?}"))?;
    let mut g_sec = SecSlice::zeroed_on(3 * 3, stream)
        .map_err(|e| format!("ak3_v6den: tab g_sec {e:?}"))?;

    let degs = vec![2usize; lb];
    let mut mloop = MaskedLoop::new(&degs, tab_round_effs_dev, stream)
        .map_err(|e| format!("ak3_v6den: tab mloop new {e:?}"))?;
    let tab_mu_t = to_c(mloop.prep().map_err(|e| format!("ak3_v6den: tab mloop prep {e:?}"))?)?;
    absorb_ext(ch, MSC_MU_T, &[tab_mu_t]);
    let eps_tab = C3::challenge(ch, MSC_EPS);
    mloop.set_eps(of_c(eps_tab)).map_err(|e| format!("ak3_v6den: tab mloop set_eps {e:?}"))?;

    let mut tab_rounds = Vec::with_capacity(lb);
    for j in 0..lb {
        let rc = unsafe {
            ak3_ffi::zkml_1to1_ak3_sc_round_plan(
                sc.base(),
                sc.len as u64,
                sc.ntab as u32,
                prog.ptr(),
                prog_host.as_ptr(),
                f.0.len() as u32,
                2,
                partials_sec.as_mut_ptr(),
                g_sec.as_mut_ptr(),
                stream.raw(),
            )
        };
        if rc != 0 {
            return Err(format!("ak3_v6den: tab sc_round_plan rc={rc} at round {j}"));
        }
        let hj_w = mloop
            .round(&mut g_sec, 2, Some(&mask_a_sum_sec))
            .map_err(|e| format!("ak3_v6den: tab k_asm round {j} {e:?}"))?;
        let hj: Vec<C3> = hj_w.into_iter().map(to_c).collect::<Res<_>>()?;
        absorb_ext(ch, SC_ROUND, &hj);
        let r = C3::challenge(ch, SC_CH);
        mloop.fold(of_c(r)).map_err(|e| format!("ak3_v6den: tab k_sum fold {j} {e:?}"))?;
        sc.fold(eng, of_c(r)).map_err(|e| format!("ak3_v6den: tab sc fold {j} {e:?}"))?;
        tab_rounds.push(hj);
    }

    mloop.finish().map_err(|e| format!("ak3_v6den: tab mloop finish {e:?}"))?;
    g_sec.scrub_now().map_err(|e| format!("ak3_v6den: tab g_sec scrub {e:?}"))?;
    partials_sec.scrub_now().map_err(|e| format!("ak3_v6den: tab partials scrub {e:?}"))?;
    mask_a_sum_sec.scrub_now().map_err(|e| format!("ak3_v6den: mask_a_sum scrub {e:?}"))?;

    let d2h_after = crate::gpu1to1::ak3_mem::secret_d2h_count();
    let _ = ZERO;
    let epi = ExpEpiV6Proof { y_root, ls_lo: Some(ls_lo_proof), ls_hi: Some(ls_hi_proof), tab_mu_t, tab_rounds };
    Ok((epi, d2h_after.saturating_sub(d2h_before)))
}

/// Standalone `0xF6` GPU exp epilogue prover (draws `LS_BATCH`, commits oracle 3, absorbs `LS_ROOT`,
/// draws `LS_GAMMA`, then delegates to [`prove_exp_epi_v6_gpu_tail`]).
/// Byte-equal on `sm_90` with CPU reference `den_p10_c1b::test_ref::prove_exp_epi_v6_ref`.
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_epi_v6_gpu<'s, F: FsChain>(
    eng: &Eng,
    version: u8,
    layer: u32,
    ex: &ExpLayer,
    heads: usize,
    map: &LayerMap,
    exp_y_log_m: u32,
    seed: &'s GpuSeed,
    z_lo_dev: &[Vec<&DevBuf<u64>>],
    z_hi_dev: &[Vec<&DevBuf<u64>>],
    rhos: &[Vec<Vec<C3>>],
    atom_masks_a_dev: &[Vec<&SecSlice>],
    tab_round_effs_dev: SecSlice,
    ls_masks: &GpuExpLsMasks,
    c2p_params: &Params,
    ch: &mut F,
) -> Res<GpuExpEpiOut<'s>> {
    if !is_v6zk(version) {
        return Err(format!("ak3_v6den: epilogue requires 0xF6, got {version:#04x}"));
    }
    let blks = ex.blocks();
    let nb = blks.len();
    let total = heads * nb;

    // 1. X2: draw beta_lo and beta_hi.
    let beta_all: Vec<C3> = challenges(ch, LS_BATCH, 2 * total);
    let beta_lo: Vec<C3> = (0..total).map(|j| beta_all[2 * j]).collect();
    let beta_hi: Vec<C3> = (0..total).map(|j| beta_all[2 * j + 1]).collect();

    // 2. X3: single device oracle-3 commit and absorb LS_ROOT before LS_GAMMA.
    let x3 = commit_oracle3_exp_y_dev(
        eng,
        version,
        layer,
        ex,
        heads,
        map,
        exp_y_log_m,
        seed,
        z_lo_dev,
        z_hi_dev,
        rhos,
        &beta_lo,
        &beta_hi,
        c2p_params,
    )?;
    if !zkml_reduction::fasr_next::exp::exp_epi_x3_root_off() {
        ch.absorb(LS_ROOT, &x3.root);
    }

    // 3-4. X4/X5 + X7 tail.
    let gamma_ls = C3::challenge(ch, LS_GAMMA);
    prove_exp_epi_v6_gpu_tail(
        eng,
        version,
        ex,
        heads,
        x3,
        z_lo_dev,
        z_hi_dev,
        rhos,
        &beta_lo,
        &beta_hi,
        gamma_ls,
        atom_masks_a_dev,
        tab_round_effs_dev,
        ls_masks,
        ch,
    )
}

// ---------------------------------------------------------------------------
// T38-3: Live `0xF6` `finish_v6_den_hook` and `V6LayerDenWire` Handoff
// ---------------------------------------------------------------------------

static V6_ARMED_WIRES: Mutex<BTreeMap<u16, V6LayerDenWire>> = Mutex::new(BTreeMap::new());
static V6_FINISHED_WIRES: Mutex<BTreeMap<u16, V6LayerDenWire>> = Mutex::new(BTreeMap::new());

/// Arm a completed live `0xF6` [`V6LayerDenWire`] for `layer` so `LayerPDev::finish_err`
/// activates the `0xF6` handoff cleanly instead of refusing unarmed callers (`T38-3`).
pub fn arm_v6_finish_wire(layer: u16, wire: V6LayerDenWire) {
    V6_ARMED_WIRES.lock().unwrap_or_else(|e| e.into_inner()).insert(layer, wire);
}

/// Take the handed-off [`V6LayerDenWire`] emitted by `finish_v6_den_hook` for `layer`.
pub fn take_v6_finish_wire(layer: u16) -> Option<V6LayerDenWire> {
    V6_FINISHED_WIRES.lock().unwrap_or_else(|e| e.into_inner()).remove(&layer)
}

/// Take all handed-off [`V6LayerDenWire`]s ordered by layer index (`0..L`).
pub fn take_all_v6_finish_wires() -> BTreeMap<u16, V6LayerDenWire> {
    std::mem::take(&mut *V6_FINISHED_WIRES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Peek whether every layer in `0..n_layers` has a handed-off [`V6LayerDenWire`].
pub fn has_all_v6_finish_wires(n_layers: usize) -> bool {
    let guard = V6_FINISHED_WIRES.lock().unwrap_or_else(|e| e.into_inner());
    guard.len() == n_layers && (0..n_layers).all(|l| guard.contains_key(&(l as u16)))
}

/// Borrow handed-off [`V6LayerDenWire`]s in layer order inside a callback.
pub fn with_v6_finish_wires<R>(f: impl FnOnce(&BTreeMap<u16, V6LayerDenWire>) -> R) -> R {
    let guard = V6_FINISHED_WIRES.lock().unwrap_or_else(|e| e.into_inner());
    f(&guard)
}

/// Clear all armed and finished `0xF6` wire entries (at proof start or test teardown).
pub fn clear_v6_finish_wires() {
    V6_ARMED_WIRES.lock().unwrap_or_else(|e| e.into_inner()).clear();
    V6_FINISHED_WIRES.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Public wrapper invoking [`finish_v6_den_hook`] for integration tests (`T38-3`).
pub fn invoke_finish_v6_den_hook(version: u8, layer: u16) -> Res<()> {
    finish_v6_den_hook(version, layer)
}

/// Live `0xF6` `LayerPDev::finish_err` handoff hook (`T38-3`):
/// - At any non-`0xF6` byte: strictly inert (`Ok(())`).
/// - At exact `0xF6` when armed with a completed `V6LayerDenWire` via [`arm_v6_finish_wire`]:
///   validates `wire.head_proofs` and `wire.epi_proof.y_root` (non-zero), hands off the wire to
///   `V6_FINISHED_WIRES` for `put_f6_v6_t39b_with_mu_ts`, and returns `Ok(())`.
/// - At exact `0xF6` when unarmed: preserves the exact W0 refusal containing `"0xF6 finish_err"`
///   and `"T38-3"` so unarmed callers fail closed (`ak3_layer.rs:5438` passes unchanged).
pub(crate) fn finish_v6_den_hook(version: u8, layer: u16) -> Res<()> {
    finish_v6_den_hook_heads(version, layer, None)
}

/// Refusal name when an armed `0xF6` wire carries a head count other than the layer's.
pub const NAME_V6_WIRE_HEADS: &str = "0xF6 finish_err: armed V6LayerDenWire head count is not the layer head count";

/// As [`finish_v6_den_hook`]; with `Some(h)` the armed wire must carry exactly `h` heads.
pub(crate) fn finish_v6_den_hook_heads(version: u8, layer: u16, heads: Option<usize>) -> Res<()> {
    if !is_v6zk(version) {
        return Ok(());
    }
    let armed = V6_ARMED_WIRES.lock().unwrap_or_else(|e| e.into_inner()).remove(&layer);
    match armed {
        Some(wire) => {
            if wire.epi_proof.y_root == [0u8; 32] {
                return Err(format!(
                    "ak3 layer v6: 0xF6 finish_err zero y_root in armed V6LayerDenWire at layer {layer}"
                ));
            }
            if wire.head_proofs.is_empty() {
                return Err(format!(
                    "ak3 layer v6: 0xF6 finish_err empty head_proofs in armed V6LayerDenWire at layer {layer}"
                ));
            }
            if let Some(h) = heads.filter(|&h| h != wire.head_proofs.len()) {
                return Err(format!("{NAME_V6_WIRE_HEADS}: layer {layer} carries {} of {h}", wire.head_proofs.len()));
            }
            V6_FINISHED_WIRES.lock().unwrap_or_else(|e| e.into_inner()).insert(layer, wire);
            Ok(())
        }
        None => Err(
            "ak3 layer v6: 0xF6 finish_err composed epilogue and wire handoff are deferred to T38-3; use take_v6_eheads with V6LayerDenWire"
                .to_string(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Live `0xF6` layer end (T8): DB closing form A1 + X4/X5 + X7 tail
// ---------------------------------------------------------------------------

/// Refusal name when the `0xF6` layer end lacks a Den input or the counts differ.
pub const NAME_V6_LAYER_END: &str = "0xF6 finish_err: layer-end Den input missing or miscounted";

/// The `0xF6` layer-end inputs held by `LayerPDev::finish_err` after the epilogue.
pub(crate) struct V6LayerEnd<'x, C> {
    pub version: u8,
    pub layer: u16,
    pub ex: &'x ExpLayer,
    pub heads: usize,
    pub main_root: [u8; 32],
    pub slots: &'x DenSlotsBuf,
    pub head_proofs: Vec<ExpHeadMaskedProof<C>>,
    /// Per head, per block: the E3 `theta` point.
    pub thetas: Vec<Vec<Vec<C>>>,
    pub rhos: &'x [Vec<Vec<C>>],
    /// Per head, per block: atom mask `a` (index 3 of 6).
    pub atom_masks_a: Vec<Vec<&'x SecSlice>>,
    pub z_lo: Vec<Vec<&'x DevBuf<u64>>>,
    pub z_hi: Vec<Vec<&'x DevBuf<u64>>>,
    pub y_root: [u8; 32],
    pub y_lo: &'x Tab,
    pub y_hi: &'x Tab,
    /// The epilogue's `LS_BATCH` exp part: `(beta_lo, beta_hi)` per block.
    pub beta: &'x [C],
    pub gamma_ls: C,
}

fn c3_of<C: ChallengeField>(c: C) -> Res<C3> {
    to_c::<C3>(of_c(c))
}

fn c3_vec<C: ChallengeField>(xs: &[C]) -> Res<Vec<C3>> {
    xs.iter().map(|&x| c3_of(x)).collect()
}

fn head_to_c3<C: ChallengeField>(p: &ExpHeadMaskedProof<C>) -> Res<ExpHeadMaskedProof<C3>> {
    let blocks = p
        .blocks
        .iter()
        .map(|b| {
            let mf: [C3; 6] = c3_vec(&b.masked_finals)?.try_into().map_err(|_| format!("{NAME_V6_LAYER_END}: finals"))?;
            Ok(ExpBlockMaskedProof {
                mu_t: c3_of(b.mu_t)?,
                rounds: b.rounds.iter().map(|r| c3_vec(r)).collect::<Res<_>>()?,
                masked_finals: mf,
                dclaim: [c3_of(b.dclaim[0])?, c3_of(b.dclaim[1])?],
            })
        })
        .collect::<Res<_>>()?;
    Ok(ExpHeadMaskedProof { split: c3_vec(&p.split)?, blocks })
}

/// `0xF6` layer end after the epilogue (T8): the DB closing in form A1 on the 3 null
/// leaf slots, the E3 pairs `(h, b)` and the requant rows, then the X4/X5 and X7 tail
/// on the epilogue's own X3 tables (no second commit). Returns the layer's Den wire.
pub(crate) fn prove_v6_layer_end<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    inp: V6LayerEnd<'_, C>,
    seed: &GpuSeed,
    ch: &mut F,
) -> Res<V6LayerDenWire> {
    if !is_v6zk(inp.version) {
        return Err(format!("ak3_v6den: layer end requires 0xF6, got {:#04x}", inp.version));
    }
    let d2h0 = crate::gpu1to1::ak3_mem::secret_d2h_count();
    let (heads, nb, layer) = (inp.heads, inp.ex.blocks().len(), u32::from(inp.layer));
    let per_hb = |n: &[usize]| n.len() == heads && n.iter().all(|&k| k == nb);
    let counts_ok = per_hb(&inp.head_proofs.iter().map(|p| p.blocks.len()).collect::<Vec<_>>())
        && per_hb(&inp.thetas.iter().map(Vec::len).collect::<Vec<_>>())
        && per_hb(&inp.rhos.iter().map(Vec::len).collect::<Vec<_>>())
        && per_hb(&inp.atom_masks_a.iter().map(Vec::len).collect::<Vec<_>>())
        && per_hb(&inp.z_lo.iter().map(Vec::len).collect::<Vec<_>>())
        && per_hb(&inp.z_hi.iter().map(Vec::len).collect::<Vec<_>>())
        && inp.beta.len() == 2 * heads * nb;
    if !counts_ok {
        return Err(format!("{NAME_V6_LAYER_END}: layer {layer} counts (heads {heads}, blocks {nb})"));
    }
    let shape = DenShape::new(inp.ex.log_s as u32, heads, nb).map_err(|e| format!("{NAME_V6_LAYER_END}: DenShape {e:?}"))?;
    let head_proofs: Vec<ExpHeadMaskedProof<C3>> = inp.head_proofs.iter().map(head_to_c3).collect::<Res<_>>()?;
    let e3_thetas: Vec<Vec<C3>> = inp.thetas.iter().flatten().map(|t| c3_vec(t)).collect::<Res<_>>()?;
    let e3_dclaims: Vec<[C3; 2]> = head_proofs.iter().flat_map(|p| p.blocks.iter().map(|b| b.dclaim)).collect();
    let stream = eng.stream();
    let den_pads = derive_den_pads_dev(layer, &shape, seed, stream)?;
    let db_masks = derive_db_mask_effs_dev(layer, &shape, seed, stream)?;
    let db_proof = prove_db_closing_v6_gpu::<C3, F>(
        eng,
        &shape,
        inp.slots,
        &den_pads,
        db_masks,
        db_a1_state_v6(&shape, inp.main_root),
        e3_thetas,
        e3_dclaims,
        ch,
    )?;
    drop(den_pads);
    let rhos: Vec<Vec<Vec<C3>>> =
        inp.rhos.iter().map(|h| h.iter().map(|r| c3_vec(r)).collect::<Res<Vec<_>>>()).collect::<Res<_>>()?;
    let beta = c3_vec(inp.beta)?;
    let beta_lo: Vec<C3> = beta.iter().step_by(2).copied().collect();
    let beta_hi: Vec<C3> = beta.iter().skip(1).step_by(2).copied().collect();
    let tab_effs = derive_tab_round_effs_dev(layer, inp.ex, seed, stream)?;
    let ls_masks = derive_exp_ls_masks_dev(layer, inp.ex, heads, seed, stream)?;
    let (epi_proof, _) = prove_exp_epi_v6_gpu_tail_held(
        eng,
        inp.version,
        inp.ex,
        heads,
        inp.y_root,
        inp.y_lo,
        inp.y_hi,
        &inp.z_lo,
        &inp.z_hi,
        &rhos,
        &beta_lo,
        &beta_hi,
        c3_of(inp.gamma_ls)?,
        &inp.atom_masks_a,
        tab_effs,
        &ls_masks,
        ch,
    )?;
    drop(ls_masks);
    let d2h = crate::gpu1to1::ak3_mem::secret_d2h_count().saturating_sub(d2h0);
    eprintln!("[V6DEN] layer {layer} layer end: heads {heads} blocks {nb} secret_d2h {d2h}");
    Ok(V6LayerDenWire { layer: inp.layer, db_proof, head_proofs, epi_proof })
}
