#![cfg(all(feature = "cuda_kernels", feature = "field_k3", any(test, feature = "skel")))]

use ark_ff::{Field, One, Zero};
use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
use zkml_reduction::fasr_next::fs::{absorb_ext, FsChain};
use zkml_reduction::fasr_next::range;
use zkml_reduction::goldilocks::Goldilocks3 as Gl3;

use crate::gpu1to1::ak3::{Eng, Sc, E3, ONE};
use crate::gpu1to1::ak3_layer::Poly;
use crate::gpu1to1::ak3_msc::{MaskedLoop, PubBuf, SecSlice, TailProg, TailTables};
use crate::gpu_ft_rtie::{gl3_words, w6_eval_eq_host, w6_zero, GpuExpLsPairMasks, LeafTileSource};

const ONE_E3: E3 = [1, 0, 0];
const ZERO_E3: E3 = [0, 0, 0];
const NEG_ONE_E3: E3 = [P - 1, 0, 0];

// =================================================================================================
// 1. Reusable LeafTileSource implementations for S1/S2/S4 (RP, CP8, CP16)
// =================================================================================================

/// One slot in a masked `RangeWit` group (G18, G23, G25a, G25b, or G_N3).
#[derive(Clone, Copy)]
pub enum RangeSlot {
    /// Full `1 << leaf_depth` base-field column tagged with range width `tag_b`.
    Col { col_ptr: *const u64, tag_b: u32 },
    /// Two half-columns (each `1 << (leaf_depth - 1)`) packed into 1 slot (e.g. Den d=17 in G18).
    HalfPair {
        left: Option<(*const u64, u32)>,
        right: Option<(*const u64, u32)>,
    },
    /// Public pad slot `(p = 0, q = 1)`.
    Pad,
}

/// GPU leaf tile source for masked Range witness groups (`p = 1` active / `0` pad,
/// `q = (gam_r - tag_b * mu) - col[x]` active / `1` pad).
pub struct RangeWitTileSource {
    pub leaf_depth: usize,
    pub slots: Vec<RangeSlot>,
    pub gam_r: Gl3,
    pub mu: Gl3,
}

impl RangeWitTileSource {
    fn slot_at(&self, t: usize) -> RangeSlot {
        self.slots.get(t).copied().unwrap_or(RangeSlot::Pad)
    }
}

impl LeafTileSource for RangeWitTileSource {
    fn is_all_pad(&self, leaf_start: usize, tile_len: usize) -> bool {
        let leaf_len = 1usize << self.leaf_depth;
        if tile_len >= leaf_len {
            let t0 = leaf_start >> self.leaf_depth;
            let n_slots = tile_len >> self.leaf_depth;
            (t0..(t0 + n_slots)).all(|t| matches!(self.slot_at(t), RangeSlot::Pad))
        } else {
            let t = leaf_start >> self.leaf_depth;
            let x_start = leaf_start & (leaf_len - 1);
            match self.slot_at(t) {
                RangeSlot::Pad => true,
                RangeSlot::Col { .. } => false,
                RangeSlot::HalfPair { left, right } => {
                    let half = leaf_len >> 1;
                    if x_start + tile_len <= half {
                        left.is_none()
                    } else if x_start >= half {
                        right.is_none()
                    } else {
                        left.is_none() && right.is_none()
                    }
                }
            }
        }
    }

    fn build_tile(
        &self,
        eng: &Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        _col_scratch: *mut u64,
        _eq_scratch: *mut u64,
    ) -> Result<(), String> {
        let s = eng.stream();
        let tile_len = 1usize << tile_d;
        let leaf_len = 1usize << self.leaf_depth;
        let half_len = leaf_len >> 1;

        // Coalesce `p = 1` across the entire tile in 1 launch; Pad slots overwrite their span with 0.
        eng.affine_into(ONE_E3, ZERO_E3, None, ZERO_E3, None, tile_len, p_dst)
            .map_err(|e| format!("range_wit tile p=1: {e:?}"))?;

        let mut cur = leaf_start;
        let tile_end = leaf_start + tile_len;
        while cur < tile_end {
            let t = cur >> self.leaf_depth;
            let x_in_slot = cur & (leaf_len - 1);
            let slot_end = ((t + 1) << self.leaf_depth).min(tile_end);

            match self.slot_at(t) {
                RangeSlot::Pad => {
                    // Coalesce consecutive pad slots inside this tile.
                    let mut pad_end = slot_end;
                    while pad_end < tile_end {
                        let nt = pad_end >> self.leaf_depth;
                        if matches!(self.slot_at(nt), RangeSlot::Pad) {
                            pad_end = ((nt + 1) << self.leaf_depth).min(tile_end);
                        } else {
                            break;
                        }
                    }
                    let seg_len = pad_end - cur;
                    let off = cur - leaf_start;
                    w6_zero(unsafe { p_dst.add(off * 3) }, seg_len * 3, s)?;
                    eng.affine_into(ONE_E3, ZERO_E3, None, ZERO_E3, None, seg_len, unsafe { q_dst.add(off * 3) })
                        .map_err(|e| format!("range_wit pad q: {e:?}"))?;
                    cur = pad_end;
                }
                RangeSlot::Col { col_ptr, tag_b } => {
                    let seg_len = slot_end - cur;
                    let off = cur - leaf_start;
                    let a = self.gam_r - self.mu * Gl3::from_base(B::from(tag_b as u64));
                    unsafe {
                        eng.affine_ptr_into(
                            gl3_words(a),
                            NEG_ONE_E3,
                            col_ptr.add(x_in_slot),
                            ZERO_E3,
                            std::ptr::null(),
                            seg_len,
                            q_dst.add(off * 3),
                        )
                    }
                    .map_err(|e| format!("range_wit col q: {e:?}"))?;
                    cur = slot_end;
                }
                RangeSlot::HalfPair { left, right } => {
                    let (seg_end, entry, local_off) = if x_in_slot < half_len {
                        let e = ((t << self.leaf_depth) + half_len).min(slot_end);
                        (e, left, x_in_slot)
                    } else {
                        (slot_end, right, x_in_slot - half_len)
                    };
                    let seg_len = seg_end - cur;
                    let off = cur - leaf_start;
                    if let Some((col_ptr, tag_b)) = entry {
                        let a = self.gam_r - self.mu * Gl3::from_base(B::from(tag_b as u64));
                        unsafe {
                            eng.affine_ptr_into(
                                gl3_words(a),
                                NEG_ONE_E3,
                                col_ptr.add(local_off),
                                ZERO_E3,
                                std::ptr::null(),
                                seg_len,
                                q_dst.add(off * 3),
                            )
                        }
                        .map_err(|e| format!("range_wit half q: {e:?}"))?;
                    } else {
                        w6_zero(unsafe { p_dst.add(off * 3) }, seg_len * 3, s)?;
                        eng.affine_into(ONE_E3, ZERO_E3, None, ZERO_E3, None, seg_len, unsafe { q_dst.add(off * 3) })
                            .map_err(|e| format!("range_wit half pad q: {e:?}"))?;
                    }
                    cur = seg_end;
                }
            }
        }
        Ok(())
    }
}

pub struct RangeTabTileSource {
    pub rt: u32,
    pub blocks: Vec<(u32, u64)>,
    pub dev_mr_ptr: *const u64,
    pub gam_r: Gl3,
    pub mu: Gl3,
}

impl RangeTabTileSource {
    pub fn new(rt: u32, widths: &[u32], dev_mr_ptr: *const u64, gam_r: Gl3, mu: Gl3) -> Self {
        let blocks = range::region1_blocks(rt, widths);
        Self { rt, blocks, dev_mr_ptr, gam_r, mu }
    }
}

impl LeafTileSource for RangeTabTileSource {
    fn build_tile(
        &self,
        eng: &Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        _col_scratch: *mut u64,
        _eq_scratch: *mut u64,
    ) -> Result<(), String> {
        let tile_len = 1usize << tile_d;
        let tile_end = leaf_start + tile_len;
        let half = 1usize << (self.rt as usize);
        let rt_tag = self.mu * Gl3::from_base(B::from(self.rt as u64));

        // 1. Lift M_R slice [leaf_start .. tile_end) into p_dst in 1 kernel launch.
        eng.lift_ptr_into(unsafe { self.dev_mr_ptr.add(leaf_start) }, tile_len, p_dst)
            .map_err(|e| format!("range_tab lift p: {e:?}"))?;

        // 2. Fill q_dst piecewise across Region 0, Region 1 blocks (explicit val_start), and trailing gap.
        let mut cur = leaf_start;
        while cur < tile_end {
            let seg_off = cur - leaf_start;
            let q_out = unsafe { q_dst.add(seg_off * 3) };
            if cur < half {
                let seg_end = tile_end.min(half);
                let seg_len = seg_end - cur;
                let a = self.gam_r - rt_tag - Gl3::from_base(B::from(cur as u64));
                eng.affine_into(gl3_words(a), NEG_ONE_E3, None, ZERO_E3, None, seg_len, q_out)
                    .map_err(|e| format!("range_tab r0 q: {e:?}"))?;
                cur = seg_end;
            } else {
                // Find first block whose end exceeds `cur`.
                let found = self
                    .blocks
                    .iter()
                    .find(|&&(b, off)| half + (off as usize) + (1usize << (b as usize)) > cur);
                match found {
                    None => {
                        // Trailing gap [region1_end .. 2^rt): entry is (val = 0, tag = rt).
                        let seg_len = tile_end - cur;
                        let a = self.gam_r - rt_tag;
                        eng.affine_into(gl3_words(a), ZERO_E3, None, ZERO_E3, None, seg_len, q_out)
                            .map_err(|e| format!("range_tab trail gap q: {e:?}"))?;
                        cur = tile_end;
                    }
                    Some(&(b, off)) => {
                        let block_start = half + (off as usize);
                        let block_end = block_start + (1usize << (b as usize));
                        if cur < block_start {
                            // Inter-block gap (if any): entry is (val = 0, tag = rt).
                            let seg_end = tile_end.min(block_start);
                            let seg_len = seg_end - cur;
                            let a = self.gam_r - rt_tag;
                            eng.affine_into(gl3_words(a), ZERO_E3, None, ZERO_E3, None, seg_len, q_out)
                                .map_err(|e| format!("range_tab gap q: {e:?}"))?;
                            cur = seg_end;
                        } else {
                            let seg_end = tile_end.min(block_end);
                            let seg_len = seg_end - cur;
                            let val_start = (cur - block_start) as u64;
                            assert!(
                                val_start + (seg_len as u64) <= (1u64 << (b as usize)),
                                "RangeTab val_start overflow: b={b} val_start={val_start} seg_len={seg_len}"
                            );
                            let a = self.gam_r
                                - self.mu * Gl3::from_base(B::from(b as u64))
                                - Gl3::from_base(B::from(val_start));
                            eng.affine_into(gl3_words(a), NEG_ONE_E3, None, ZERO_E3, None, seg_len, q_out)
                                .map_err(|e| format!("range_tab r1 b={b} q: {e:?}"))?;
                            cur = seg_end;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// One aligned cast entry inside a mixed-depth masked `CodeWit` tree (CP8 or CP16).
pub struct CodeEntry {
    pub start_leaf: usize,
    pub leaf_depth: usize,
    pub code_ptr: *const u64,
    pub rho_g: Vec<Gl3>,
    pub r_out: Vec<Gl3>,
    pub beta_a: Gl3,
    pub beta_b: Gl3,
}

/// GPU leaf tile source for masked CP8/CP16 witness trees (`p = beta_a*eq(rho_g, x) + beta_b*eq(r_out, x)`,
/// `q = gamma_ls - code[x]`; gaps are public `(0, 1)` pads).
pub struct CodeWitTileSource {
    pub entries: Vec<CodeEntry>,
    pub gamma_ls: Gl3,
}

impl LeafTileSource for CodeWitTileSource {
    fn is_all_pad(&self, leaf_start: usize, tile_len: usize) -> bool {
        let tile_end = leaf_start + tile_len;
        !self.entries.iter().any(|e| {
            let e_end = e.start_leaf + (1usize << e.leaf_depth);
            e.start_leaf < tile_end && e_end > leaf_start
        })
    }

    fn build_tile(
        &self,
        eng: &Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        _col_scratch: *mut u64,
        eq_scratch: *mut u64,
    ) -> Result<(), String> {
        let s = eng.stream();
        let tile_len = 1usize << tile_d;
        let tile_end = leaf_start + tile_len;
        let gam_e3 = gl3_words(self.gamma_ls);

        let mut cur = leaf_start;
        while cur < tile_end {
            let off = cur - leaf_start;
            let p_out = unsafe { p_dst.add(off * 3) };
            let q_out = unsafe { q_dst.add(off * 3) };

            let found = self.entries.iter().find(|e| e.start_leaf + (1usize << e.leaf_depth) > cur);
            match found {
                None => {
                    let seg_len = tile_end - cur;
                    w6_zero(p_out, seg_len * 3, s)?;
                    eng.affine_into(ONE_E3, ZERO_E3, None, ZERO_E3, None, seg_len, q_out)
                        .map_err(|e| format!("code_wit tail pad: {e:?}"))?;
                    cur = tile_end;
                }
                Some(e) if cur < e.start_leaf => {
                    let seg_end = tile_end.min(e.start_leaf);
                    let seg_len = seg_end - cur;
                    w6_zero(p_out, seg_len * 3, s)?;
                    eng.affine_into(ONE_E3, ZERO_E3, None, ZERO_E3, None, seg_len, q_out)
                        .map_err(|e| format!("code_wit gap pad: {e:?}"))?;
                    cur = seg_end;
                }
                Some(e) => {
                    let e_end = e.start_leaf + (1usize << e.leaf_depth);
                    let seg_end = tile_end.min(e_end);
                    let seg_len = seg_end - cur;
                    assert!(seg_len.is_power_of_two(), "code_wit segment must be power of two");
                    let seg_d = seg_len.trailing_zeros() as usize;
                    let x_start = cur - e.start_leaf;

                    let rho_lo: Vec<E3> = e.rho_g[..seg_d].iter().map(|&v| gl3_words(v)).collect();
                    let ca = e.beta_a * w6_eval_eq_host(&e.rho_g[seg_d..], x_start >> seg_d);
                    eng.eq_into(&rho_lo, eq_scratch)
                        .map_err(|err| format!("code_wit eq rho_g: {err:?}"))?;
                    eng.lincomb_into(&[(eq_scratch as *const u64, gl3_words(ca))], seg_len, p_out)
                        .map_err(|err| format!("code_wit p part a: {err:?}"))?;

                    let rout_lo: Vec<E3> = e.r_out[..seg_d].iter().map(|&v| gl3_words(v)).collect();
                    let cb = e.beta_b * w6_eval_eq_host(&e.r_out[seg_d..], x_start >> seg_d);
                    eng.eq_into(&rout_lo, eq_scratch)
                        .map_err(|err| format!("code_wit eq r_out: {err:?}"))?;
                    eng.lincomb_into(
                        &[(p_out as *const u64, ONE_E3), (eq_scratch as *const u64, gl3_words(cb))],
                        seg_len,
                        p_out,
                    )
                    .map_err(|err| format!("code_wit p part b: {err:?}"))?;

                    unsafe {
                        eng.affine_ptr_into(
                            gam_e3,
                            NEG_ONE_E3,
                            e.code_ptr.add(x_start),
                            ZERO_E3,
                            std::ptr::null(),
                            seg_len,
                            q_out,
                        )
                    }
                    .map_err(|err| format!("code_wit q: {err:?}"))?;

                    cur = seg_end;
                }
            }
        }
        Ok(())
    }
}

pub struct YTabTileSource {
    pub y_cols: Vec<(*const u64, Gl3)>,
    pub gamma_ls: Gl3,
}

impl LeafTileSource for YTabTileSource {
    fn build_tile(
        &self,
        eng: &Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        _col_scratch: *mut u64,
        _eq_scratch: *mut u64,
    ) -> Result<(), String> {
        let tile_len = 1usize << tile_d;
        let parts: Vec<(*const u64, E3)> = self
            .y_cols
            .iter()
            .map(|&(ptr, coef)| (unsafe { ptr.add(leaf_start * 3) }, gl3_words(coef)))
            .collect();
        eng.lincomb_into(&parts, tile_len, p_dst)
            .map_err(|e| format!("ytab p lincomb: {e:?}"))?;
        let a = self.gamma_ls - Gl3::from_base(B::from(leaf_start as u64));
        eng.affine_into(gl3_words(a), NEG_ONE_E3, None, ZERO_E3, None, tile_len, q_dst)
            .map_err(|e| format!("ytab q affine: {e:?}"))?;
        Ok(())
    }
}

// =================================================================================================
// 2. Deterministic mask sampler + generic masked pair verifier with RangeTab closed-form MLE check
// =================================================================================================

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn next_gl3_from_seed(seed: &[u8], ctr: &mut u64, nonzero: bool) -> Gl3 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in seed {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    loop {
        let mut st = h ^ ctr.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        *ctr += 1;
        let c0 = splitmix64(&mut st) % P;
        let c1 = splitmix64(&mut st) % P;
        let c2 = splitmix64(&mut st) % P;
        let v = Gl3::from_coords(&[B::from(c0), B::from(c1), B::from(c2)]).unwrap();
        if !nonzero || !v.is_zero() {
            return v;
        }
    }
}

/// Sample well-formed `GpuExpLsPairMasks` for any `(wit_depths, tab_depth)` geometry.
pub fn sample_pair_masks_for_depths(wit_depths: &[usize], tab_depth: usize, seed: &[u8]) -> GpuExpLsPairMasks {
    fn draw_p5(seed: &[u8], ctr: &mut u64, deg: usize) -> [Gl3; 5] {
        let mut a = [Gl3::zero(); 5];
        for i in 0..=deg {
            a[i] = next_gl3_from_seed(seed, ctr, false);
        }
        a
    }
    fn draw_deep(seed: &[u8], ctr: &mut u64, d: usize) -> (Vec<[Gl3; 4]>, Vec<Vec<[Gl3; 5]>>) {
        let mut us = Vec::with_capacity(d);
        let mut ms = Vec::with_capacity(d);
        for idx in 0..d {
            let j = idx + 1;
            us.push([
                next_gl3_from_seed(seed, ctr, false),
                next_gl3_from_seed(seed, ctr, false),
                next_gl3_from_seed(seed, ctr, false),
                next_gl3_from_seed(seed, ctr, false),
            ]);
            let mut lv = Vec::with_capacity(j);
            for r in 0..j {
                lv.push(draw_p5(seed, ctr, if r + 1 == j { 4 } else { 3 }));
            }
            ms.push(lv);
        }
        (us, ms)
    }

    let mut ctr = 0u64;
    let c_blind = next_gl3_from_seed(seed, &mut ctr, true);
    let d_w = next_gl3_from_seed(seed, &mut ctr, true);
    let d_t = next_gl3_from_seed(seed, &mut ctr, true);
    let w_rag_a_u = [
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
    ];
    let w_rag_b_u = [
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
    ];
    let w_rag_a_m = draw_p5(seed, &mut ctr, 4);
    let w_rag_b_m = draw_p5(seed, &mut ctr, 4);
    let g_cnt = wit_depths.len();
    let mut w_split_u = Vec::with_capacity(g_cnt.saturating_sub(1));
    let mut w_split_m = Vec::with_capacity(g_cnt.saturating_sub(1));
    for _ in 0..g_cnt.saturating_sub(1) {
        w_split_u.push([
            next_gl3_from_seed(seed, &mut ctr, false),
            next_gl3_from_seed(seed, &mut ctr, false),
            next_gl3_from_seed(seed, &mut ctr, false),
            next_gl3_from_seed(seed, &mut ctr, false),
        ]);
        w_split_m.push(draw_p5(seed, &mut ctr, 4));
    }
    let mut w_deep_u = Vec::with_capacity(g_cnt);
    let mut w_deep_m = Vec::with_capacity(g_cnt);
    for &d in wit_depths {
        let (u, m) = draw_deep(seed, &mut ctr, d);
        w_deep_u.push(u);
        w_deep_m.push(m);
    }
    let t_rag_a_u = [
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
    ];
    let t_rag_b_u = [
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
        next_gl3_from_seed(seed, &mut ctr, false),
    ];
    let t_rag_a_m = draw_p5(seed, &mut ctr, 4);
    let t_rag_b_m = draw_p5(seed, &mut ctr, 4);
    let (t_deep_u, t_deep_m) = draw_deep(seed, &mut ctr, tab_depth);

    GpuExpLsPairMasks {
        c_blind,
        d_w,
        d_t,
        w_rag_a_u,
        w_rag_b_u,
        w_rag_a_m,
        w_rag_b_m,
        w_split_u,
        w_split_m,
        w_deep_u,
        w_deep_m,
        t_rag_a_u,
        t_rag_b_u,
        t_rag_a_m,
        t_rag_b_m,
        t_deep_u,
        t_deep_m,
    }
}

fn eval_poly_gl3(c: &[Gl3], x: Gl3) -> Gl3 {
    let mut acc = Gl3::zero();
    for &v in c.iter().rev() {
        acc = acc * x + v;
    }
    acc
}

/// Output of `verify_ls_pair_masked_generic`: final `(z, p_end, q_end, off_p, off_q)` for each
/// witness group and for the table side, after verifying ALL blinded unit roots, ragged, split,
/// and deep sum-check equations.
pub struct VerifiedPairEnds {
    pub wit_ends: Vec<(Vec<Gl3>, Gl3, Gl3, Gl3, Gl3)>,
    pub tab_end: (Vec<Gl3>, Gl3, Gl3, Gl3, Gl3),
}

/// Real algebraic verifier for a generic masked LogUp* pair (witness groups + arbitrary-depth
/// table side, including `RangeTab` at depth 25). Returns named error variants on any tamper.
pub fn verify_ls_pair_masked_generic<F: FsChain>(
    wit_depths: &[usize],
    tab_depth: usize,
    proof: &zkml_reduction::fasr_next::exp::ExpLsPairMaskedProof<Gl3>,
    masks: &GpuExpLsPairMasks,
    ch: &mut F,
) -> Result<VerifiedPairEnds, String> {
    use zkml_reduction::fasr_next::exp::{ExpLsDeepLevel, ExpLsRaggedLevel, ExpLsSplitLevel};
    use zkml_reduction::fasr_next::field::interp_at;
    use zkml_reduction::fasr_next::tags::{
        FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND,
    };

    let one = Gl3::one();
    let wit = &proof.wit;
    let tab = &proof.tab;
    let g_cnt = wit_depths.len();
    if g_cnt == 0
        || wit.splits.len() + 1 != g_cnt
        || wit.groups.len() != g_cnt
        || tab.deep.len() != tab_depth
    {
        return Err("shape_mismatch".into());
    }
    if wit.unit_root[1].is_zero() || tab.unit_root[1].is_zero() {
        return Err("zero_unit_root_den".into());
    }
    if wit.unit_root[0] * tab.unit_root[1] != tab.unit_root[0] * wit.unit_root[1] {
        return Err("unit_root_rational_mismatch".into());
    }

    let check_ragged = |side: &str,
                        is_b: bool,
                        z0: Gl3,
                        p_cur: Gl3,
                        q_cur: Gl3,
                        lv: &ExpLsRaggedLevel<Gl3>,
                        u: &[Gl3; 3],
                        m: &[Gl3; 5],
                        prev_off: (Gl3, Gl3),
                        ch: &mut F|
     -> Result<(Gl3, [Gl3; 3], (Gl3, Gl3)), String> {
        let lam = Gl3::challenge(ch, FT_STACK_LAM);
        absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);
        absorb_ext(ch, SC_ROUND, &lv.round);
        let rho = Gl3::challenge(ch, SC_CH);
        let kap = rho * (one - rho);
        let z0_inv = z0.inverse().ok_or_else(|| format!("{side}_rag_zero_z0"))?;
        if kap.is_zero() {
            return Err(format!("{side}_rag_zero_kappa"));
        }
        let chat = eps * (p_cur + lam * q_cur) + lv.mu_t;
        let h1 = (chat - (one - z0) * lv.round[0]) * z0_inv;
        let vals = [lv.round[0], h1, lv.round[1], lv.round[2], lv.round[3]];
        let v_end = interp_at(&vals, rho).ok_or_else(|| format!("{side}_rag_interp"))?;
        absorb_ext(ch, FT_CHILDREN, &lv.children);

        let mu_exp = (one - z0) * eval_poly_gl3(m, Gl3::zero()) + z0 * eval_poly_gl3(m, one);
        if lv.mu_t != mu_exp {
            return Err(format!("{side}_rag_mu_t_mismatch"));
        }
        let [c0, c1, c2] = lv.children;
        let rel = if is_b { c0 + c2 * c1 + lam * c1 } else { (c0 + lam * c1) * c2 };
        let rhs = eps * (rel + prev_off.0 + lam * prev_off.1) + eval_poly_gl3(m, rho);
        if v_end != rhs {
            return Err(format!("{side}_rag_round_mismatch"));
        }
        Ok((rho, lv.children, (kap * u[0], kap * u[1])))
    };

    let check_split = |z0: Gl3,
                       p_cur: Gl3,
                       q_cur: Gl3,
                       lv: &ExpLsSplitLevel<Gl3>,
                       u: &[Gl3; 4],
                       m: &[Gl3; 5],
                       prev_off: (Gl3, Gl3),
                       ch: &mut F|
     -> Result<(Gl3, [Gl3; 4], (Gl3, Gl3), (Gl3, Gl3)), String> {
        let lam = Gl3::challenge(ch, FT_STACK_LAM);
        absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);
        absorb_ext(ch, SC_ROUND, &lv.round);
        let r = Gl3::challenge(ch, SC_CH);
        let kap = r * (one - r);
        let z0_inv = z0.inverse().ok_or_else(|| "split_zero_z0".to_string())?;
        if kap.is_zero() {
            return Err("split_zero_kappa".into());
        }
        let chat = eps * (p_cur + lam * q_cur) + lv.mu_t;
        let h1 = (chat - (one - z0) * lv.round[0]) * z0_inv;
        let vals = [lv.round[0], h1, lv.round[1], lv.round[2], lv.round[3]];
        let v_end = interp_at(&vals, r).ok_or_else(|| "split_interp".to_string())?;
        absorb_ext(ch, FT_CHILDREN, &lv.children);

        let mu_exp = (one - z0) * eval_poly_gl3(m, Gl3::zero()) + z0 * eval_poly_gl3(m, one);
        if lv.mu_t != mu_exp {
            return Err("split_mu_t_mismatch".into());
        }
        let [a0, b0, a1, b1] = lv.children;
        let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
        let rhs = eps * (rel + prev_off.0 + lam * prev_off.1) + eval_poly_gl3(m, r);
        if v_end != rhs {
            return Err("split_round_mismatch".into());
        }
        Ok((r, lv.children, (kap * u[0], kap * u[1]), (kap * u[2], kap * u[3])))
    };

    let check_deep = |side: &str,
                      depth: usize,
                      z0: Gl3,
                      mut p_cur: Gl3,
                      mut q_cur: Gl3,
                      levels: &[ExpLsDeepLevel<Gl3>],
                      us: &[[Gl3; 4]],
                      ms: &[Vec<[Gl3; 5]>],
                      mut prev_off: (Gl3, Gl3),
                      ch: &mut F|
     -> Result<(Vec<Gl3>, Gl3, Gl3, Gl3, Gl3), String> {
        if levels.len() != depth {
            return Err(format!("{side}_deep_len_mismatch"));
        }
        let mut z = vec![z0];
        for idx in 0..depth {
            let j = idx + 1;
            let lv = &levels[idx];
            if lv.rounds_mid.len() + 1 != j {
                return Err(format!("{side}_deep_rounds_len_j{j}"));
            }
            let lam = Gl3::challenge(ch, FT_STACK_LAM);
            absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
            let eps = Gl3::challenge(ch, MSC_EPS);

            let mut mu_exp = Gl3::zero();
            for r in 0..j {
                let d = if r + 1 == j { 4 } else { 3 };
                mu_exp += (one - z[r]) * eval_poly_gl3(&ms[idx][r][..=d], Gl3::zero())
                    + z[r] * eval_poly_gl3(&ms[idx][r][..=d], one);
            }
            if lv.mu_t != mu_exp {
                return Err(format!("{side}_deep_mu_t_mismatch_j{j}"));
            }

            let mut claim = eps * (p_cur + lam * q_cur) + lv.mu_t;
            let mut y = Vec::with_capacity(j);
            let mut m_eval = Gl3::zero();
            for r in 0..(j - 1) {
                let msg = lv.rounds_mid[r];
                absorb_ext(ch, SC_ROUND, &msg);
                let rr = Gl3::challenge(ch, SC_CH);
                let zr = z[r];
                let zr_inv = zr.inverse().ok_or_else(|| format!("{side}_deep_zero_zr_j{j}"))?;
                let h1 = (claim - (one - zr) * msg[0]) * zr_inv;
                claim = interp_at(&[msg[0], h1, msg[1], msg[2]], rr)
                    .ok_or_else(|| format!("{side}_deep_interp_mid_j{j}"))?;
                m_eval += eval_poly_gl3(&ms[idx][r][..=3], rr);
                y.push(rr);
            }
            absorb_ext(ch, SC_ROUND, &lv.round_last);
            let rl = Gl3::challenge(ch, SC_CH);
            let zl = z[j - 1];
            let zl_inv = zl.inverse().ok_or_else(|| format!("{side}_deep_zero_zl_j{j}"))?;
            let h1 = (claim - (one - zl) * lv.round_last[0]) * zl_inv;
            let v_end = interp_at(
                &[lv.round_last[0], h1, lv.round_last[1], lv.round_last[2], lv.round_last[3]],
                rl,
            )
            .ok_or_else(|| format!("{side}_deep_interp_last_j{j}"))?;
            m_eval += eval_poly_gl3(&ms[idx][j - 1][..=4], rl);
            y.push(rl);

            let kap = rl * (one - rl);
            if kap.is_zero() {
                return Err(format!("{side}_deep_zero_kappa_j{j}"));
            }
            absorb_ext(ch, FT_CHILDREN, &lv.children);
            let xi = Gl3::challenge(ch, FT_LAYER);

            let [a0, b0, a1, b1] = lv.children;
            let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
            let rhs = eps * (rel + prev_off.0 + lam * prev_off.1) + m_eval;
            if v_end != rhs {
                return Err(format!("{side}_deep_round_mismatch_j{j}"));
            }

            p_cur = (one - xi) * a0 + xi * a1;
            q_cur = (one - xi) * b0 + xi * b1;
            let u = us[idx];
            prev_off = (
                kap * ((one - xi) * u[0] + xi * u[2]),
                kap * ((one - xi) * u[1] + xi * u[3]),
            );
            let mut zn = Vec::with_capacity(j + 1);
            zn.push(xi);
            zn.extend_from_slice(&y);
            z = zn;
        }
        Ok((z, p_cur, q_cur, prev_off.0, prev_off.1))
    };

    // Witness side.
    absorb_ext(ch, FT_ROOTS, &wit.unit_root);
    let zeta0_w = Gl3::challenge(ch, FT_STACK);
    let (rho_a_w, ch_a_w, off_a_w) = check_ragged(
        "wit",
        false,
        zeta0_w,
        (one - zeta0_w) * wit.unit_root[0],
        (one - zeta0_w) * wit.unit_root[1] + zeta0_w,
        &wit.rag_a,
        &masks.w_rag_a_u,
        &masks.w_rag_a_m,
        (Gl3::zero(), Gl3::zero()),
        ch,
    )?;
    let (rho_b_w, ch_b_w, mut cur_off) = check_ragged(
        "wit",
        true,
        rho_a_w,
        ch_a_w[0],
        ch_a_w[1],
        &wit.rag_b,
        &masks.w_rag_b_u,
        &masks.w_rag_b_m,
        off_a_w,
        ch,
    )?;
    let mut cur_z = rho_b_w;
    let mut cur_p = ch_b_w[0];
    let mut cur_q = ch_b_w[1];
    let mut wit_ends = Vec::with_capacity(g_cnt);
    for g in 0..g_cnt {
        let (gz, gp, gq, goff) = if g + 1 < g_cnt {
            let (r_s, [a0, b0, a1, b1], left_off, right_off) = check_split(
                cur_z,
                cur_p,
                cur_q,
                &wit.splits[g],
                &masks.w_split_u[g],
                &masks.w_split_m[g],
                cur_off,
                ch,
            )?;
            cur_z = r_s;
            cur_p = a1;
            cur_q = b1;
            cur_off = right_off;
            (r_s, a0, b0, left_off)
        } else {
            (cur_z, cur_p, cur_q, cur_off)
        };
        let end_g = check_deep(
            "wit",
            wit_depths[g],
            gz,
            gp,
            gq,
            &wit.groups[g],
            &masks.w_deep_u[g],
            &masks.w_deep_m[g],
            goff,
            ch,
        )?;
        wit_ends.push(end_g);
    }

    // Table side.
    absorb_ext(ch, FT_ROOTS, &tab.unit_root);
    let zeta0_t = Gl3::challenge(ch, FT_STACK);
    let (rho_a_t, ch_a_t, off_a_t) = check_ragged(
        "tab",
        false,
        zeta0_t,
        (one - zeta0_t) * tab.unit_root[0],
        (one - zeta0_t) * tab.unit_root[1] + zeta0_t,
        &tab.rag_a,
        &masks.t_rag_a_u,
        &masks.t_rag_a_m,
        (Gl3::zero(), Gl3::zero()),
        ch,
    )?;
    let (rho_b_t, ch_b_t, off_b_t) = check_ragged(
        "tab",
        true,
        rho_a_t,
        ch_a_t[0],
        ch_a_t[1],
        &tab.rag_b,
        &masks.t_rag_b_u,
        &masks.t_rag_b_m,
        off_a_t,
        ch,
    )?;
    let tab_end = check_deep(
        "tab",
        tab_depth,
        rho_b_t,
        ch_b_t[0],
        ch_b_t[1],
        &tab.deep,
        &masks.t_deep_u,
        &masks.t_deep_m,
        off_b_t,
        ch,
    )?;

    Ok(VerifiedPairEnds { wit_ends, tab_end })
}

/// Check the closed-form `RangeTab` leaf-closing equation `q_end_t` against `range::table_mle`
/// AND `p_end_t` against `mr_mle` at `z_tab = [z_0, ..., z_{T-1}, z_pad]` (where `z_pad` is MSB = `z_tab[T]`).
pub fn verify_range_tab_leaf_closings(
    rt: u32,
    widths: &[u32],
    gam_r: Gl3,
    mu: Gl3,
    tab_end: &(Vec<Gl3>, Gl3, Gl3, Gl3, Gl3),
    mr_mle_at_z_lo: Gl3,
) -> Result<(), String> {
    let (z_tab, p_end, q_end, off_p, off_q) = tab_end;
    let td = (rt as usize) + 1;
    if z_tab.len() != td + 1 {
        return Err("tab_z_len_mismatch".into());
    }
    let one = Gl3::one();
    let z_pad = z_tab[td];
    let z_leaf = &z_tab[..td];

    let tab_mle = range::table_mle(rt, widths, mu, z_leaf)
        .ok_or_else(|| "tab_mle_eval_failed".to_string())?;
    let q_exp = (one - z_pad) * (gam_r - tab_mle) + z_pad + *off_q;
    if *q_end != q_exp {
        return Err("tab_leaf_q_mle_mismatch".into());
    }
    let p_exp = (one - z_pad) * mr_mle_at_z_lo + *off_p;
    if *p_end != p_exp {
        return Err("tab_leaf_p_mr_mle_mismatch".into());
    }
    Ok(())
}

// =================================================================================================
// 3. K-RLD: S3 Chunked Batched Masked Body (RLD18: 48 casts + 32 req heads, d=18, 0 .cu edits)
// =================================================================================================

pub mod rld18 {
    use super::*;
    use crate::gpu1to1::ak3::{DevBuf, ScrubBuf};
    use zkml_reduction::fasr_next::field::interp_at;
    use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};

    pub const N_VARS: usize = 18;
    pub const LEN: usize = 1usize << N_VARS;
    pub const N_CASTS: usize = 48;
    pub const N_REQS: usize = 32;
    pub const CASTS_PER_CHUNK: usize = 8; // ntab = 1 + 24 = 25 <= 64, nmono = 24 <= 32 -> fast k_sc_plan
    pub const REQS_PER_CHUNK: usize = 4; // ntab = 1 + 24 = 25 <= 64, nmono = 25 <= 32 -> fast k_sc_plan
    pub const N_CAST_CHUNKS: usize = N_CASTS / CASTS_PER_CHUNK; // 6
    pub const N_REQ_CHUNKS: usize = N_REQS / REQS_PER_CHUNK; // 8
    pub const N_CHUNKS: usize = N_CAST_CHUNKS + N_REQ_CHUNKS; // 14
    pub const BULK_ROUNDS: usize = 16; // rounds 0..16 (plain deg 3, mask deg 3)
    pub const RES_SWITCH_ROUND: usize = 4;
    pub const TAIL_DEG: usize = 5; // max TailProg factor count = 5 <= BASE_MAX (6)
    pub const RT_SHIFT: u32 = 24;

    /// Public RLD18 specification (weights and evaluation point `z_lo`).
    pub struct Rld18Spec {
        pub z_lo: [Gl3; N_VARS],
        /// `[alpha_w, alpha_l, alpha_h]` per cast (`48`).
        pub cast_wts: Vec<[Gl3; 3]>,
        /// `[wt_3, wt_5]` per requant head (`32`).
        pub req_wts: Vec<[Gl3; 2]>,
    }

    /// Secret RLD18 masks (`MaskedLoop` effs + per-atom raising masks + optional constant shift).
    pub struct Rld18Masks {
        /// `16 * 4 + 2 * 6 = 76` mask polynomial coefficients for `degs = [3; 16] ++ [5, 5]`.
        pub effs: Vec<Gl3>,
        /// Atom masks `[m_w, m_L, m_H]` per cast (raised at round 17).
        pub m_cast: Vec<[Gl3; 3]>,
        /// Atom masks `[m_sg, m_mlo, m_mhi, m_z, m_d, m_dh]` per req head (`sg, d` raised at round 16; rest at 17).
        pub m_req: Vec<[Gl3; 6]>,

        pub off: Option<Gl3>,
    }

    impl Rld18Masks {
        pub fn degs() -> [usize; N_VARS] {
            let mut d = [3usize; N_VARS];
            d[16] = TAIL_DEG;
            d[17] = TAIL_DEG;
            d
        }

        pub fn sample(seed: &[u8], with_off: bool) -> Self {
            let mut ctr = 0u64;
            let mut draw = || next_gl3_from_seed(seed, &mut ctr, false);
            let n_eff: usize = Self::degs().iter().map(|&d| d + 1).sum();
            let effs = (0..n_eff).map(|_| draw()).collect();
            let m_cast = (0..N_CASTS).map(|_| [draw(), draw(), draw()]).collect();
            let m_req = (0..N_REQS)
                .map(|_| [draw(), draw(), draw(), draw(), draw(), draw()])
                .collect();
            let off = if with_off { Some(draw()) } else { None };
            Self { effs, m_cast, m_req, off }
        }
    }

    /// Public output of masked RLD18 proof (18 masked round messages + 336 raised masked atom finals).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Rld18Proof {
        pub mu_t: Gl3,
        pub rounds: Vec<Vec<Gl3>>,
        pub cast_finals: Vec<[Gl3; 3]>,
        pub req_finals: Vec<[Gl3; 6]>,
    }

    /// GPU device inputs: `336` base-field `u64` columns of length `2^18` already resident on GPU.
    pub struct Rld18DevCols<'a> {
        /// 48 casts x `[w, L, H]`.
        pub cast_cols: &'a [[&'a DevBuf<u64>; 3]],
        /// 32 req heads x `[sg, mlo, mhi, z, d, dh]`.
        pub req_cols: &'a [[&'a DevBuf<u64>; 6]],
    }

    fn words_to_gl3_unchecked(w: &[u64]) -> Gl3 {
        Gl3::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).unwrap()
    }

    fn build_cast_bulk_poly(cast_wts: &[[Gl3; 3]]) -> Poly<Gl3> {
        let mut monos = Vec::with_capacity(cast_wts.len() * 3);
        for (i, w) in cast_wts.iter().enumerate() {
            let base = (1 + 3 * i) as u16;
            monos.push((vec![0u16, base], w[0]));
            monos.push((vec![0u16, base + 1], w[1]));
            monos.push((vec![0u16, base + 2], w[2]));
        }
        Poly(monos).merged()
    }

    fn build_req_bulk_poly(req_wts: &[[Gl3; 2]]) -> Poly<Gl3> {
        let two_rt = Gl3::from_base(B::from(1u64 << RT_SHIFT));
        let two = Gl3::from_base(B::from(2u64));
        let mut monos = Vec::with_capacity(1 + req_wts.len() * 6);
        let mut eq_const = Gl3::zero();
        for (i, &[wt3, wt5]) in req_wts.iter().enumerate() {
            let base = (1 + 6 * i) as u16;
            let (sg, mlo, mhi, z, d, dh) = (base, base + 1, base + 2, base + 3, base + 4, base + 5);
            let delta = wt3 - wt5;
            eq_const -= wt3;
            monos.push((vec![0u16, z], delta));
            monos.push((vec![0u16, sg, z], -two * delta));
            monos.push((vec![0u16, mlo, d], -delta));
            monos.push((vec![0u16, mhi, d], -(two_rt * delta)));
            monos.push((vec![0u16, d], wt3));
            monos.push((vec![0u16, dh], wt5 - wt3));
        }
        monos.push((vec![0u16], eq_const));
        Poly(monos).merged()
    }

    fn build_cast_tail_progs(cast_wts: &[[Gl3; 3]]) -> Result<(TailProg, TailProg), String> {
        // Slots: 0 = eq, 1..25 = atoms (w,L,H), 25..49 = m_atoms, 49 = sx1, 50 = s1x1.
        let ntab = 51usize;
        let (sx1, s1x1) = (49u16, 50u16);
        let mut m16 = Vec::with_capacity(24);
        let mut m17 = Vec::with_capacity(48);
        for (i, w) in cast_wts.iter().enumerate() {
            for k in 0..3 {
                let s = (1 + 3 * i + k) as u16;
                let ms = (25 + 3 * i + k) as u16;
                let cw = gl3_words(w[k]);
                m16.push((cw, vec![0u16, s]));
                m17.push((cw, vec![0u16, s]));
                m17.push((cw, vec![0u16, ms, sx1, s1x1]));
            }
        }
        let p16 = TailProg::new(ntab, &m16).map_err(|e| format!("cast tail p16: {e:?}"))?;
        let p17 = TailProg::new(ntab, &m17).map_err(|e| format!("cast tail p17: {e:?}"))?;
        Ok((p16, p17))
    }

    fn build_req_tail_progs(req_wts: &[[Gl3; 2]]) -> Result<(TailProg, TailProg), String> {
        // Slots: 0 = eq, 1..25 = raw atoms (sg,mlo,mhi,z,d,dh), 25..49 = m_atoms,
        // 49..53 = hat_sg[0..4], 53..57 = hat_d[0..4], 57 = sx0, 58 = s1x0, 59 = sx1, 60 = s1x1.
        let ntab = 61usize;
        let (sx0, s1x0, sx1, s1x1) = (57u16, 58u16, 59u16, 60u16);
        let two_rt = Gl3::from_base(B::from(1u64 << RT_SHIFT));
        let two = Gl3::from_base(B::from(2u64));

        let mut eq_const = Gl3::zero();
        let mut m16 = Vec::with_capacity(41);
        let mut m17 = Vec::with_capacity(45);
        for (i, &[wt3, wt5]) in req_wts.iter().enumerate() {
            let b = (1 + 6 * i) as u16;
            let mb = (25 + 6 * i) as u16;
            let (sg, mlo, mhi, z, d, dh) = (b, b + 1, b + 2, b + 3, b + 4, b + 5);
            let (m_sg, m_mlo, m_mhi, m_z, m_d, m_dh) = (mb, mb + 1, mb + 2, mb + 3, mb + 4, mb + 5);
            let hat_sg = (49 + i) as u16;
            let hat_d = (53 + i) as u16;
            let delta = wt3 - wt5;
            let c_delta = gl3_words(delta);
            let c_m2d = gl3_words(-two * delta);
            let c_md = gl3_words(-delta);
            let c_m2rtd = gl3_words(-(two_rt * delta));
            let c_wt3 = gl3_words(wt3);
            let c_dh = gl3_words(wt5 - wt3);
            eq_const -= wt3;

            // Round 16: Group A (sg, d) raised with sx0*s1x0; Group B unraised.
            m16.push((c_delta, vec![0, z]));
            m16.push((c_m2d, vec![0, sg, z]));
            m16.push((c_m2d, vec![0, m_sg, sx0, s1x0, z]));
            m16.push((c_md, vec![0, mlo, d]));
            m16.push((c_md, vec![0, mlo, m_d, sx0, s1x0]));
            m16.push((c_m2rtd, vec![0, mhi, d]));
            m16.push((c_m2rtd, vec![0, mhi, m_d, sx0, s1x0]));
            m16.push((c_wt3, vec![0, d]));
            m16.push((c_wt3, vec![0, m_d, sx0, s1x0]));
            m16.push((c_dh, vec![0, dh]));

            // Round 17: hat_sg, hat_d already hold Group A + kappa(r_16)*m; Group B raised with sx1*s1x1.
            m17.push((c_delta, vec![0, z]));
            m17.push((c_delta, vec![0, m_z, sx1, s1x1]));
            m17.push((c_m2d, vec![0, hat_sg, z]));
            m17.push((c_m2d, vec![0, hat_sg, m_z, sx1, s1x1]));
            m17.push((c_md, vec![0, mlo, hat_d]));
            m17.push((c_md, vec![0, m_mlo, sx1, s1x1, hat_d]));
            m17.push((c_m2rtd, vec![0, mhi, hat_d]));
            m17.push((c_m2rtd, vec![0, m_mhi, sx1, s1x1, hat_d]));
            m17.push((c_wt3, vec![0, hat_d]));
            m17.push((c_dh, vec![0, dh]));
            m17.push((c_dh, vec![0, m_dh, sx1, s1x1]));
        }
        m16.push((gl3_words(eq_const), vec![0]));
        m17.push((gl3_words(eq_const), vec![0]));
        let p16 = TailProg::new(ntab, &m16).map_err(|e| format!("req tail p16: {e:?}"))?;
        let p17 = TailProg::new(ntab, &m17).map_err(|e| format!("req tail p17: {e:?}"))?;
        Ok((p16, p17))
    }

    fn fold_base_col_to_dst(
        eng: &Eng,
        col_ptr: *const u64,
        rs: &[Gl3],
        dst: *mut u64,
        tmp_a: *mut u64,
        tmp_b: *mut u64,
    ) -> Result<(), String> {
        if rs.is_empty() {
            eng.lift_ptr_into(col_ptr, LEN, dst)
                .map_err(|e| format!("rld18 lift r0: {e:?}"))?;
            return Ok(());
        }
        // Lift 2^18 into tmp_a, then fold step by step into dst.
        eng.lift_ptr_into(col_ptr, LEN, tmp_a)
            .map_err(|e| format!("rld18 lift: {e:?}"))?;
        let mut cur_len = LEN;
        for (i, &r) in rs.iter().enumerate() {
            let src = if i % 2 == 0 { tmp_a as *const u64 } else { tmp_b as *const u64 };
            let out = if i + 1 == rs.len() {
                dst
            } else if i % 2 == 0 {
                tmp_b
            } else {
                tmp_a
            };
            unsafe { eng.fold_ptr(src, cur_len, 1, gl3_words(r), out) }
                .map_err(|e| format!("rld18 fold_ptr step {i}: {e:?}"))?;
            cur_len >>= 1;
        }
        Ok(())
    }

    fn chunk_col_ptrs(cols: &Rld18DevCols<'_>, chunk_idx: usize) -> Vec<*const u64> {
        let mut ptrs = Vec::with_capacity(24);
        if chunk_idx < N_CAST_CHUNKS {
            let start = chunk_idx * CASTS_PER_CHUNK;
            for c in start..(start + CASTS_PER_CHUNK) {
                ptrs.push(cols.cast_cols[c][0].ptr());
                ptrs.push(cols.cast_cols[c][1].ptr());
                ptrs.push(cols.cast_cols[c][2].ptr());
            }
        } else {
            let start = (chunk_idx - N_CAST_CHUNKS) * REQS_PER_CHUNK;
            for h in start..(start + REQS_PER_CHUNK) {
                for k in 0..6 {
                    ptrs.push(cols.req_cols[h][k].ptr());
                }
            }
        }
        ptrs
    }

    pub fn prove_rld18_masked_gpu<F: FsChain>(
        eng: &Eng,
        spec: &Rld18Spec,
        cols: &Rld18DevCols<'_>,
        masks: &Rld18Masks,
        ch: &mut F,
    ) -> Result<(Rld18Proof, usize, usize), String> {
        if spec.cast_wts.len() != N_CASTS || spec.req_wts.len() != N_REQS {
            return Err("rld18 spec shape mismatch".into());
        }
        if cols.cast_cols.len() != N_CASTS || cols.req_cols.len() != N_REQS {
            return Err("rld18 dev cols shape mismatch".into());
        }
        let s = eng.stream();
        let sec_d2h_0 = crate::gpu1to1::ak3_mem::secret_d2h_count();
        let peak_before = crate::gpu1to1::ak3_mem::peak_bytes();
        let live_0 = crate::gpu1to1::ak3_mem::live_bytes()
            .saturating_sub(crate::gpu1to1::ak3_mem::secret_idle_bytes());

        // Pre-encode all 14 chunk bulk programs (ntab = 25 <= 64, nmono <= 25 <= 32 -> fast k_sc_plan!).
        let mut bulk_progs: Vec<(Vec<u64>, ScrubBuf, usize)> = Vec::with_capacity(N_CHUNKS);
        for c in 0..N_CAST_CHUNKS {
            let p = build_cast_bulk_poly(&spec.cast_wts[c * CASTS_PER_CHUNK..(c + 1) * CASTS_PER_CHUNK]);
            let ph = p.encode()?;
            let pd = eng.upload(&ph).map_err(|e| format!("rld18 cast prog upload: {e:?}"))?;
            bulk_progs.push((ph, pd, p.0.len()));
        }
        for c in 0..N_REQ_CHUNKS {
            let p = build_req_bulk_poly(&spec.req_wts[c * REQS_PER_CHUNK..(c + 1) * REQS_PER_CHUNK]);
            let ph = p.encode()?;
            let pd = eng.upload(&ph).map_err(|e| format!("rld18 req prog upload: {e:?}"))?;
            bulk_progs.push((ph, pd, p.0.len()));
        }

        // Initialize MaskedLoop (1 K-ASM per round across all 18 rounds!).
        let effs_words: Vec<u64> = masks.effs.iter().flat_map(|&v| gl3_words(v)).collect();
        let effs_sec = SecSlice::from_host(&effs_words, s).map_err(|e| format!("rld18 effs: {e:?}"))?;
        let degs = Rld18Masks::degs();
        let mut mloop = MaskedLoop::new(&degs, effs_sec, s).map_err(|e| format!("rld18 mloop: {e:?}"))?;
        let mu_t_w = mloop.prep().map_err(|e| format!("rld18 prep: {e:?}"))?;
        let mu_t = words_to_gl3_unchecked(&mu_t_w);
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);
        mloop.set_eps(gl3_words(eps)).map_err(|e| format!("rld18 set_eps: {e:?}"))?;

        let off_sec = match masks.off {
            Some(v) => Some(SecSlice::from_host(&gl3_words(v), s).map_err(|e| format!("rld18 off: {e:?}"))?),
            None => None,
        };

        let mut g_tot = SecSlice::zeroed_on(3 * (TAIL_DEG + 1), s).map_err(|e| format!("{e:?}"))?;
        let mut g_chunk = SecSlice::zeroed_on(3 * (TAIL_DEG + 1), s).map_err(|e| format!("{e:?}"))?;

        let mut rs: Vec<Gl3> = Vec::with_capacity(N_VARS);
        let mut rounds_out: Vec<Vec<Gl3>> = Vec::with_capacity(N_VARS);
        let mut eq_scale = Gl3::one();
        let one = Gl3::one();
        let mut max_live_delta = 0usize;

        let track_mem = |max_d: &mut usize| {
            let cur = crate::gpu1to1::ak3_mem::live_bytes()
                .saturating_sub(crate::gpu1to1::ak3_mem::secret_idle_bytes());
            let d = cur.saturating_sub(live_0);
            if d > *max_d {
                *max_d = d;
            }
        };

        // Helper: compute folded eq(z_lo[j..18]) * eq_scale into `dst` (length 1 << (18 - j)).
        let build_eq_at = |j: usize, scale: Gl3, dst: *mut u64, tmp: *mut u64| -> Result<(), String> {
            let len_j = 1usize << (N_VARS - j);
            let z_rem: Vec<E3> = spec.z_lo[j..N_VARS].iter().map(|&v| gl3_words(v)).collect();
            eng.eq_into(&z_rem, tmp).map_err(|e| format!("rld18 eq_into j={j}: {e:?}"))?;
            eng.lincomb_into(&[(tmp as *const u64, gl3_words(scale))], len_j, dst)
                .map_err(|e| format!("rld18 eq scale j={j}: {e:?}"))?;
            Ok(())
        };

        for j in 0..RES_SWITCH_ROUND {
            let len_j = 1usize << (N_VARS - j);
            let mut sc_work = Sc::new_uninit(eng, 25, len_j).map_err(|e| format!("rld18 sc_work j={j}: {e:?}"))?;
            let mut eq_tmp = eng.uninit(3 * len_j).map_err(|e| format!("{e:?}"))?;
            let mut fold_a = if j > 0 { Some(eng.uninit(3 * LEN).map_err(|e| format!("{e:?}"))?) } else { None };
            let mut fold_b = if j > 1 { Some(eng.uninit(3 * (LEN / 2)).map_err(|e| format!("{e:?}"))?) } else { None };

            // Build folded eq once into slot 0 of sc_work.
            build_eq_at(j, eq_scale, sc_work.slot(0), eq_tmp.ptr_mut())?;
            track_mem(&mut max_live_delta);

            w6_zero(g_tot.as_mut_ptr(), 3 * 4, s)?;
            for chunk_idx in 0..N_CHUNKS {
                let ptrs = chunk_col_ptrs(cols, chunk_idx);
                let ta = fold_a.as_mut().map_or(std::ptr::null_mut(), |b| b.ptr_mut());
                let tb = fold_b.as_mut().map_or(std::ptr::null_mut(), |b| b.ptr_mut());
                for (k, &cp) in ptrs.iter().enumerate() {
                    fold_base_col_to_dst(eng, cp, &rs, sc_work.slot(1 + k), ta, tb)?;
                }
                let (ph, pd, nmono) = &bulk_progs[chunk_idx];
                sc_work
                    .round_host_into_sec(eng, pd, ph, *nmono, 3, &mut g_chunk)
                    .map_err(|e| format!("rld18 round j={j} c={chunk_idx}: {e:?}"))?;
                eng.lincomb_into(
                    &[(g_tot.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                    4,
                    g_tot.as_mut_ptr(),
                )
                .map_err(|e| format!("rld18 accum j={j}: {e:?}"))?;
            }

            let msg_w = mloop
                .round(&mut g_tot, 3, off_sec.as_ref())
                .map_err(|e| format!("rld18 asm j={j}: {e:?}"))?;
            let msg: Vec<Gl3> = msg_w.iter().map(|w| words_to_gl3_unchecked(w)).collect();
            absorb_ext(ch, SC_ROUND, &msg);
            let r = Gl3::challenge(ch, SC_CH);
            mloop.fold(gl3_words(r)).map_err(|e| format!("rld18 mfold j={j}: {e:?}"))?;
            eq_scale *= (one - spec.z_lo[j]) * (one - r) + spec.z_lo[j] * r;
            rs.push(r);
            rounds_out.push(msg);
            drop(fold_b);
            drop(fold_a);
            drop(eq_tmp);
            drop(sc_work);
            eng.flush_scrubs();
        }

        let len_res = 1usize << (N_VARS - RES_SWITCH_ROUND);
        let mut sc_res: Vec<Sc> = Vec::with_capacity(N_CHUNKS);
        {
            let mut eq_cur = eng.uninit(3 * len_res).map_err(|e| format!("{e:?}"))?;
            let mut eq_tmp = eng.uninit(3 * len_res).map_err(|e| format!("{e:?}"))?;
            build_eq_at(RES_SWITCH_ROUND, eq_scale, eq_cur.ptr_mut(), eq_tmp.ptr_mut())?;
            drop(eq_tmp);
            let mut fold_a = eng.uninit(3 * LEN).map_err(|e| format!("{e:?}"))?;
            let mut fold_b = eng.uninit(3 * (LEN / 2)).map_err(|e| format!("{e:?}"))?;

            for chunk_idx in 0..N_CHUNKS {
                let mut sc = Sc::new_uninit(eng, 25, len_res).map_err(|e| format!("rld18 res sc: {e:?}"))?;
                eng.lincomb_into(&[(eq_cur.ptr(), ONE)], len_res, sc.slot(0))
                    .map_err(|e| format!("rld18 res eq copy: {e:?}"))?;
                let ptrs = chunk_col_ptrs(cols, chunk_idx);
                for (k, &cp) in ptrs.iter().enumerate() {
                    fold_base_col_to_dst(eng, cp, &rs, sc.slot(1 + k), fold_a.ptr_mut(), fold_b.ptr_mut())?;
                }
                sc_res.push(sc);
            }
            track_mem(&mut max_live_delta);
        }

        // Resident bulk rounds j = RES_SWITCH_ROUND .. BULK_ROUNDS (3..16), fused fold_and_round_into_sec for j > 3!
        for j in RES_SWITCH_ROUND..BULK_ROUNDS {
            w6_zero(g_tot.as_mut_ptr(), 3 * 4, s)?;
            for chunk_idx in 0..N_CHUNKS {
                let (ph, pd, nmono) = &bulk_progs[chunk_idx];
                if j == RES_SWITCH_ROUND {
                    sc_res[chunk_idx]
                        .round_host_into_sec(eng, pd, ph, *nmono, 3, &mut g_chunk)
                        .map_err(|e| format!("rld18 res r={j} c={chunk_idx}: {e:?}"))?;
                } else {
                    let r_prev = gl3_words(rs[j - 1]);
                    sc_res[chunk_idx]
                        .fold_and_round_into_sec(eng, r_prev, pd, ph, *nmono, 3, &mut g_chunk)
                        .map_err(|e| format!("rld18 res fr={j} c={chunk_idx}: {e:?}"))?;
                }
                eng.lincomb_into(
                    &[(g_tot.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)],
                    4,
                    g_tot.as_mut_ptr(),
                )
                .map_err(|e| format!("rld18 res accum j={j}: {e:?}"))?;
            }
            track_mem(&mut max_live_delta);

            let msg_w = mloop
                .round(&mut g_tot, 3, off_sec.as_ref())
                .map_err(|e| format!("rld18 asm j={j}: {e:?}"))?;
            let msg: Vec<Gl3> = msg_w.iter().map(|w| words_to_gl3_unchecked(w)).collect();
            absorb_ext(ch, SC_ROUND, &msg);
            let r = Gl3::challenge(ch, SC_CH);
            mloop.fold(gl3_words(r)).map_err(|e| format!("rld18 mfold j={j}: {e:?}"))?;
            rs.push(r);
            rounds_out.push(msg);
        }

        // Fold resident chunks by r_15 (L = 8 -> L = 4), load into TailTables (L = 4), and drop sc_res!
        let r15_w = gl3_words(rs[15]);
        for sc in &mut sc_res {
            sc.fold(eng, r15_w).map_err(|e| format!("rld18 fold r15: {e:?}"))?;
        }

        // Helper constant coordinate tables for TailTables at L = 4 (bit 0 = X_16, bit 1 = X_17).
        let sx0_sec = SecSlice::from_host(&[0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0], s)
            .map_err(|e| format!("sx0: {e:?}"))?;
        let s1x0_sec = SecSlice::from_host(&[1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], s)
            .map_err(|e| format!("s1x0: {e:?}"))?;
        let sx1_sec = SecSlice::from_host(&[0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0], s)
            .map_err(|e| format!("sx1: {e:?}"))?;
        let s1x1_sec = SecSlice::from_host(&[1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], s)
            .map_err(|e| format!("s1x1: {e:?}"))?;

        let mut cast_tt: Vec<TailTables> = Vec::with_capacity(N_CAST_CHUNKS);
        let mut cast_m_dev: Vec<Vec<SecSlice>> = Vec::with_capacity(N_CAST_CHUNKS);
        let mut cast_progs: Vec<(TailProg, TailProg)> = Vec::with_capacity(N_CAST_CHUNKS);
        for c in 0..N_CAST_CHUNKS {
            let mut tt = TailTables::new(51, 4, s).map_err(|e| format!("cast tt: {e:?}"))?;
            for k in 0..25 {
                unsafe { tt.load_slot_ptr(k, sc_res[c].slot_const(k)) }
                    .map_err(|e| format!("cast load slot: {e:?}"))?;
            }
            let mut m_vec = Vec::with_capacity(24);
            for i in 0..CASTS_PER_CHUNK {
                let ci = c * CASTS_PER_CHUNK + i;
                for k in 0..3 {
                    let ms = SecSlice::from_host(&gl3_words(masks.m_cast[ci][k]), s)
                        .map_err(|e| format!("m_cast sec: {e:?}"))?;
                    tt.bcast_slot(25 + 3 * i + k, &ms)
                        .map_err(|e| format!("cast bcast: {e:?}"))?;
                    m_vec.push(ms);
                }
            }
            tt.load_slot_dev(49, &sx1_sec).map_err(|e| format!("{e:?}"))?;
            tt.load_slot_dev(50, &s1x1_sec).map_err(|e| format!("{e:?}"))?;
            cast_progs.push(build_cast_tail_progs(&spec.cast_wts[c * CASTS_PER_CHUNK..(c + 1) * CASTS_PER_CHUNK])?);
            cast_tt.push(tt);
            cast_m_dev.push(m_vec);
        }

        let mut req_tt: Vec<TailTables> = Vec::with_capacity(N_REQ_CHUNKS);
        let mut req_m_dev: Vec<Vec<SecSlice>> = Vec::with_capacity(N_REQ_CHUNKS);
        let mut req_progs: Vec<(TailProg, TailProg)> = Vec::with_capacity(N_REQ_CHUNKS);
        for c in 0..N_REQ_CHUNKS {
            let mut tt = TailTables::new(61, 4, s).map_err(|e| format!("req tt: {e:?}"))?;
            for k in 0..25 {
                unsafe { tt.load_slot_ptr(k, sc_res[N_CAST_CHUNKS + c].slot_const(k)) }
                    .map_err(|e| format!("req load slot: {e:?}"))?;
            }
            let mut m_vec = Vec::with_capacity(24);
            for i in 0..REQS_PER_CHUNK {
                let hi = c * REQS_PER_CHUNK + i;
                for k in 0..6 {
                    let ms = SecSlice::from_host(&gl3_words(masks.m_req[hi][k]), s)
                        .map_err(|e| format!("m_req sec: {e:?}"))?;
                    tt.bcast_slot(25 + 6 * i + k, &ms)
                        .map_err(|e| format!("req bcast: {e:?}"))?;
                    m_vec.push(ms);
                }
            }
            tt.load_slot_dev(57, &sx0_sec).map_err(|e| format!("{e:?}"))?;
            tt.load_slot_dev(58, &s1x0_sec).map_err(|e| format!("{e:?}"))?;
            tt.load_slot_dev(59, &sx1_sec).map_err(|e| format!("{e:?}"))?;
            tt.load_slot_dev(60, &s1x1_sec).map_err(|e| format!("{e:?}"))?;
            req_progs.push(build_req_tail_progs(&spec.req_wts[c * REQS_PER_CHUNK..(c + 1) * REQS_PER_CHUNK])?);
            req_tt.push(tt);
            req_m_dev.push(m_vec);
        }
        drop(sc_res);

        // Phase C: Tail round 16 (L = 4 -> L = 2).
        w6_zero(g_tot.as_mut_ptr(), 3 * (TAIL_DEG + 1), s)?;
        for c in 0..N_CAST_CHUNKS {
            cast_tt[c]
                .eval(&cast_progs[c].0, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("r16 cast eval: {e:?}"))?;
            eng.lincomb_into(&[(g_tot.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)], TAIL_DEG + 1, g_tot.as_mut_ptr())
                .map_err(|e| format!("r16 cast accum: {e:?}"))?;
        }
        for c in 0..N_REQ_CHUNKS {
            req_tt[c]
                .eval(&req_progs[c].0, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("r16 req eval: {e:?}"))?;
            eng.lincomb_into(&[(g_tot.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)], TAIL_DEG + 1, g_tot.as_mut_ptr())
                .map_err(|e| format!("r16 req accum: {e:?}"))?;
        }
        let msg16_w = mloop
            .round(&mut g_tot, TAIL_DEG, off_sec.as_ref())
            .map_err(|e| format!("rld18 asm j=16: {e:?}"))?;
        let msg16: Vec<Gl3> = msg16_w.iter().map(|w| words_to_gl3_unchecked(w)).collect();
        absorb_ext(ch, SC_ROUND, &msg16);
        let r16 = Gl3::challenge(ch, SC_CH);
        let r16_w = gl3_words(r16);
        let kap16_w = gl3_words(r16 * (one - r16));
        mloop.fold(r16_w).map_err(|e| format!("rld18 mfold 16: {e:?}"))?;
        rs.push(r16);
        rounds_out.push(msg16);

        for tt in &mut cast_tt {
            tt.fold(r16_w).map_err(|e| format!("r16 cast fold: {e:?}"))?;
        }
        for tt in &mut req_tt {
            tt.fold(r16_w).map_err(|e| format!("r16 req fold: {e:?}"))?;

            for i in 0..REQS_PER_CHUNK {
                let sg_p = tt.slot_ptr(1 + 6 * i);
                let msg_p = tt.slot_ptr(25 + 6 * i);
                let hsg_dst = tt.slot_ptr_mut(49 + i);
                eng.lincomb_into(&[(sg_p, ONE), (msg_p, kap16_w)], 2, hsg_dst)
                    .map_err(|e| format!("r16 hat_sg: {e:?}"))?;
                let d_p = tt.slot_ptr(1 + 6 * i + 4);
                let md_p = tt.slot_ptr(25 + 6 * i + 4);
                let hd_dst = tt.slot_ptr_mut(53 + i);
                eng.lincomb_into(&[(d_p, ONE), (md_p, kap16_w)], 2, hd_dst)
                    .map_err(|e| format!("r16 hat_d: {e:?}"))?;
            }
        }

        // Tail round 17 (L = 2 -> L = 1).
        w6_zero(g_tot.as_mut_ptr(), 3 * (TAIL_DEG + 1), s)?;
        for c in 0..N_CAST_CHUNKS {
            cast_tt[c]
                .eval(&cast_progs[c].1, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("r17 cast eval: {e:?}"))?;
            eng.lincomb_into(&[(g_tot.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)], TAIL_DEG + 1, g_tot.as_mut_ptr())
                .map_err(|e| format!("r17 cast accum: {e:?}"))?;
        }
        for c in 0..N_REQ_CHUNKS {
            req_tt[c]
                .eval(&req_progs[c].1, TAIL_DEG, &mut g_chunk)
                .map_err(|e| format!("r17 req eval: {e:?}"))?;
            eng.lincomb_into(&[(g_tot.as_ptr(), ONE), (g_chunk.as_ptr(), ONE)], TAIL_DEG + 1, g_tot.as_mut_ptr())
                .map_err(|e| format!("r17 req accum: {e:?}"))?;
        }
        let msg17_w = mloop
            .round(&mut g_tot, TAIL_DEG, off_sec.as_ref())
            .map_err(|e| format!("rld18 asm j=17: {e:?}"))?;
        let msg17: Vec<Gl3> = msg17_w.iter().map(|w| words_to_gl3_unchecked(w)).collect();
        absorb_ext(ch, SC_ROUND, &msg17);
        let r17 = Gl3::challenge(ch, SC_CH);
        let r17_w = gl3_words(r17);
        mloop.fold(r17_w).map_err(|e| format!("rld18 mfold 17: {e:?}"))?;
        rs.push(r17);
        rounds_out.push(msg17);

        // Fold to L = 1 and emit all 336 raised masked atom finals via K-SUM atom_final (0 Secret D2H!).
        let mut pub_fin = PubBuf::zeroed_on(3, s).map_err(|e| format!("pub_fin: {e:?}"))?;
        let mut cast_finals = Vec::with_capacity(N_CASTS);
        for c in 0..N_CAST_CHUNKS {
            cast_tt[c].fold(r17_w).map_err(|e| format!("r17 cast fold: {e:?}"))?;
            for i in 0..CASTS_PER_CHUNK {
                let mut arr = [Gl3::zero(); 3];
                for k in 0..3 {
                    let slot = 1 + 3 * i + k;
                    cast_tt[c]
                        .atom_final(slot, &cast_m_dev[c][3 * i + k], r17_w, &mut pub_fin)
                        .map_err(|e| format!("cast atom_final: {e:?}"))?;
                    let w = pub_fin.download(3).map_err(|e| format!("{e:?}"))?;
                    arr[k] = words_to_gl3_unchecked(&w);
                }
                cast_finals.push(arr);
            }
        }
        let mut req_finals = Vec::with_capacity(N_REQS);
        for c in 0..N_REQ_CHUNKS {
            req_tt[c].fold(r17_w).map_err(|e| format!("r17 req fold: {e:?}"))?;
            for i in 0..REQS_PER_CHUNK {
                let mut arr = [Gl3::zero(); 6];
                for k in 0..6 {
                    let slot = 1 + 6 * i + k;
                    let r_atom = if k == 0 || k == 4 { r16_w } else { r17_w };
                    req_tt[c]
                        .atom_final(slot, &req_m_dev[c][6 * i + k], r_atom, &mut pub_fin)
                        .map_err(|e| format!("req atom_final: {e:?}"))?;
                    let w = pub_fin.download(3).map_err(|e| format!("{e:?}"))?;
                    arr[k] = words_to_gl3_unchecked(&w);
                }
                req_finals.push(arr);
            }
        }

        for tt in cast_tt {
            tt.finish().map_err(|e| format!("cast tt finish: {e:?}"))?;
        }
        for tt in req_tt {
            tt.finish().map_err(|e| format!("req tt finish: {e:?}"))?;
        }
        mloop.finish().map_err(|e| format!("mloop finish: {e:?}"))?;

        let sec_d2h_1 = crate::gpu1to1::ak3_mem::secret_d2h_count();
        let _ = peak_before;
        Ok((
            Rld18Proof { mu_t, rounds: rounds_out, cast_finals, req_finals },
            sec_d2h_1.saturating_sub(sec_d2h_0) as usize,
            max_live_delta,
        ))
    }

    // ---------------------------------------------------------------------------------------------
    // Independent CPU reference prover + verifier for K-RLD bit-equality & tamper checks
    // ---------------------------------------------------------------------------------------------

    fn fold_vec(v: &[Gl3], r: Gl3) -> Vec<Gl3> {
        let one_m = Gl3::one() - r;
        let h = v.len() / 2;
        (0..h).map(|m| one_m * v[2 * m] + r * v[2 * m + 1]).collect()
    }

    fn eval_eq_table_cpu(z: &[Gl3]) -> Vec<Gl3> {
        let mut t = vec![Gl3::one()];
        let one = Gl3::one();
        for &zi in z {
            let mut nxt = vec![Gl3::zero(); t.len() * 2];
            for (i, &v) in t.iter().enumerate() {
                nxt[i] = v * (one - zi);
                nxt[i + t.len()] = v * zi;
            }
            t = nxt;
        }
        t
    }

    fn pow2_gl3(n: usize) -> Gl3 {
        Gl3::from_base(B::from(1u64 << n))
    }

    fn inv_pow2_gl3(n: usize) -> Gl3 {
        let inv2 = Gl3::from_base(B::from((P + 1) / 2));
        let mut r = Gl3::one();
        for _ in 0..n {
            r *= inv2;
        }
        r
    }

    fn eval_s_j(coeffs: &[Gl3], x: Gl3) -> Gl3 {
        eval_poly_gl3(coeffs, x)
    }

    /// Independent CPU reference for RLD18 (computes plain + raised rounds directly on host,
    /// then applies the exact `MaskedSc` formula matching `ak3_msc.cu`).
    pub fn prove_rld18_masked_cpu_ref<F: FsChain>(
        spec: &Rld18Spec,
        cast_host: &[[Vec<u64>; 3]],
        req_host: &[[Vec<u64>; 6]],
        masks: &Rld18Masks,
        ch: &mut F,
    ) -> Rld18Proof {
        let degs = Rld18Masks::degs();
        let mut slices: Vec<&[Gl3]> = Vec::with_capacity(N_VARS);
        let mut off_i = 0usize;
        for &d in &degs {
            slices.push(&masks.effs[off_i..off_i + d + 1]);
            off_i += d + 1;
        }
        let one = Gl3::one();
        let two = Gl3::from_base(B::from(2u64));
        let two_rt = Gl3::from_base(B::from(1u64 << RT_SHIFT));

        // Mask tails & mu_t (exact K-SUM SUM_PREP formula from ak3_msc.cu).
        let mut tails = vec![Gl3::zero(); N_VARS];
        let mut run = Gl3::zero();
        for j in (0..N_VARS).rev() {
            tails[j] = run;
            run += eval_s_j(slices[j], Gl3::zero()) + eval_s_j(slices[j], one);
        }
        let mu_t = run * pow2_gl3(N_VARS - 1);
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);

        // Build all tables on CPU.
        let mut eq = eval_eq_table_cpu(&spec.z_lo);
        let lift = |v: &[u64]| -> Vec<Gl3> { v.iter().map(|&x| Gl3::from_base(B::from(x))).collect() };
        let mut c_tabs: Vec<[Vec<Gl3>; 3]> = cast_host
            .iter()
            .map(|c| [lift(&c[0]), lift(&c[1]), lift(&c[2])])
            .collect();
        let mut r_tabs: Vec<[Vec<Gl3>; 6]> = req_host
            .iter()
            .map(|r| [lift(&r[0]), lift(&r[1]), lift(&r[2]), lift(&r[3]), lift(&r[4]), lift(&r[5])])
            .collect();

        let mut sprev = Gl3::zero();
        let mut rounds = Vec::with_capacity(N_VARS);
        let mut rs = Vec::with_capacity(N_VARS);
        let mut kap16 = Gl3::zero();

        for j in 0..N_VARS {
            let bdeg = degs[j];
            let hlen = eq.len() / 2;
            let mut g = vec![Gl3::zero(); bdeg + 1];

            for t in 0..=bdeg {
                use rayon::prelude::*;
                let x = Gl3::from_base(B::from(t as u64));
                let om = one - x;
                let kap_x = x * om;
                let eval_m = |m: usize| -> Gl3 {
                    let eq_v = om * eq[2 * m] + x * eq[2 * m + 1];
                    let mut inner = Gl3::zero();
                    for ci in 0..N_CASTS {
                        let mut v0 = om * c_tabs[ci][0][2 * m] + x * c_tabs[ci][0][2 * m + 1];
                        let mut v1 = om * c_tabs[ci][1][2 * m] + x * c_tabs[ci][1][2 * m + 1];
                        let mut v2 = om * c_tabs[ci][2][2 * m] + x * c_tabs[ci][2][2 * m + 1];
                        if j == 17 {
                            v0 += kap_x * masks.m_cast[ci][0];
                            v1 += kap_x * masks.m_cast[ci][1];
                            v2 += kap_x * masks.m_cast[ci][2];
                        }
                        let w = spec.cast_wts[ci];
                        inner += w[0] * v0 + w[1] * v1 + w[2] * v2;
                    }
                    for hi in 0..N_REQS {
                        let mut sg = om * r_tabs[hi][0][2 * m] + x * r_tabs[hi][0][2 * m + 1];
                        let mut mlo = om * r_tabs[hi][1][2 * m] + x * r_tabs[hi][1][2 * m + 1];
                        let mut mhi = om * r_tabs[hi][2][2 * m] + x * r_tabs[hi][2][2 * m + 1];
                        let mut z = om * r_tabs[hi][3][2 * m] + x * r_tabs[hi][3][2 * m + 1];
                        let mut d = om * r_tabs[hi][4][2 * m] + x * r_tabs[hi][4][2 * m + 1];
                        let mut dh = om * r_tabs[hi][5][2 * m] + x * r_tabs[hi][5][2 * m + 1];
                        if j == 16 {
                            sg += kap_x * masks.m_req[hi][0];
                            d += kap_x * masks.m_req[hi][4];
                        } else if j == 17 {
                            sg += kap16 * masks.m_req[hi][0];
                            d += kap16 * masks.m_req[hi][4];
                            mlo += kap_x * masks.m_req[hi][1];
                            mhi += kap_x * masks.m_req[hi][2];
                            z += kap_x * masks.m_req[hi][3];
                            dh += kap_x * masks.m_req[hi][5];
                        }
                        let [wt3, wt5] = spec.req_wts[hi];
                        let delta = wt3 - wt5;
                        inner += -wt3
                            + delta * z
                            - two * delta * sg * z
                            - delta * mlo * d
                            - (two_rt * delta) * mhi * d
                            + wt3 * d
                            + (wt5 - wt3) * dh;
                    }
                    eq_v * inner
                };
                g[t] = if hlen >= 512 {
                    (0..hlen).into_par_iter().map(eval_m).reduce(Gl3::zero, |a, b| a + b)
                } else {
                    (0..hlen).map(eval_m).fold(Gl3::zero(), |a, b| a + b)
                };
            }

            // K-ASM mask assembly.
            let sh = masks.off.map_or(Gl3::zero(), |o| o * inv_pow2_gl3(j + 1));
            let w1 = pow2_gl3(N_VARS - j - 1);
            let w2 = if j + 1 < N_VARS { pow2_gl3(N_VARS - j - 2) } else { Gl3::zero() };
            let mut h = Vec::with_capacity(bdeg + 1);
            for t in 0..=bdeg {
                let xt = Gl3::from_base(B::from(t as u64));
                let gp = g[t] + sh;
                let s_val = eval_s_j(slices[j], xt);
                h.push(eps * gp + w1 * (sprev + s_val) + w2 * tails[j]);
            }
            absorb_ext(ch, SC_ROUND, &h);
            let r = Gl3::challenge(ch, SC_CH);
            sprev += eval_s_j(slices[j], r);
            if j == 16 {
                kap16 = r * (one - r);
            }
            rs.push(r);
            rounds.push(h);

            eq = fold_vec(&eq, r);
            for ct in &mut c_tabs {
                for k in 0..3 {
                    ct[k] = fold_vec(&ct[k], r);
                }
            }
            for rt in &mut r_tabs {
                for k in 0..6 {
                    rt[k] = fold_vec(&rt[k], r);
                }
            }
        }

        let kap17 = rs[17] * (one - rs[17]);
        let cast_finals = (0..N_CASTS)
            .map(|ci| {
                [
                    c_tabs[ci][0][0] + kap17 * masks.m_cast[ci][0],
                    c_tabs[ci][1][0] + kap17 * masks.m_cast[ci][1],
                    c_tabs[ci][2][0] + kap17 * masks.m_cast[ci][2],
                ]
            })
            .collect();
        let req_finals = (0..N_REQS)
            .map(|hi| {
                [
                    r_tabs[hi][0][0] + kap16 * masks.m_req[hi][0],
                    r_tabs[hi][1][0] + kap17 * masks.m_req[hi][1],
                    r_tabs[hi][2][0] + kap17 * masks.m_req[hi][2],
                    r_tabs[hi][3][0] + kap17 * masks.m_req[hi][3],
                    r_tabs[hi][4][0] + kap16 * masks.m_req[hi][4],
                    r_tabs[hi][5][0] + kap17 * masks.m_req[hi][5],
                ]
            })
            .collect();

        Rld18Proof { mu_t, rounds, cast_finals, req_finals }
    }

    /// Compute exact claimed sum `A = sum_{x in {0,1}^18} F(x)` on host for verifier check.
    pub fn compute_plain_claim_cpu(
        spec: &Rld18Spec,
        cast_host: &[[Vec<u64>; 3]],
        req_host: &[[Vec<u64>; 6]],
    ) -> Gl3 {
        use rayon::prelude::*;
        let eq = eval_eq_table_cpu(&spec.z_lo);
        let two = Gl3::from_base(B::from(2u64));
        let two_rt = Gl3::from_base(B::from(1u64 << RT_SHIFT));
        (0..LEN)
            .into_par_iter()
            .map(|x| {
                let mut inner = Gl3::zero();
                for ci in 0..N_CASTS {
                    let w = spec.cast_wts[ci];
                    inner += w[0] * Gl3::from_base(B::from(cast_host[ci][0][x]))
                        + w[1] * Gl3::from_base(B::from(cast_host[ci][1][x]))
                        + w[2] * Gl3::from_base(B::from(cast_host[ci][2][x]));
                }
                for hi in 0..N_REQS {
                    let sg = Gl3::from_base(B::from(req_host[hi][0][x]));
                    let mlo = Gl3::from_base(B::from(req_host[hi][1][x]));
                    let mhi = Gl3::from_base(B::from(req_host[hi][2][x]));
                    let z = Gl3::from_base(B::from(req_host[hi][3][x]));
                    let d = Gl3::from_base(B::from(req_host[hi][4][x]));
                    let dh = Gl3::from_base(B::from(req_host[hi][5][x]));
                    let [wt3, wt5] = spec.req_wts[hi];
                    let delta = wt3 - wt5;
                    inner += -wt3
                        + delta * z
                        - two * delta * sg * z
                        - delta * mlo * d
                        - (two_rt * delta) * mhi * d
                        + wt3 * d
                        + (wt5 - wt3) * dh;
                }
                eq[x] * inner
            })
            .reduce(Gl3::zero, |a, b| a + b)
    }

    /// Real masked sum-check verifier for RLD18 (checks all 18 round links + final raised polynomial equation!).
    pub fn verify_rld18_masked<F: FsChain>(
        spec: &Rld18Spec,
        plain_claim: Gl3,
        proof: &Rld18Proof,
        masks: &Rld18Masks,
        ch: &mut F,
    ) -> Result<Vec<Gl3>, String> {
        let degs = Rld18Masks::degs();
        if proof.rounds.len() != N_VARS
            || proof.cast_finals.len() != N_CASTS
            || proof.req_finals.len() != N_REQS
        {
            return Err("rld18_shape_mismatch".into());
        }
        absorb_ext(ch, MSC_MU_T, &[proof.mu_t]);
        let eps = Gl3::challenge(ch, MSC_EPS);

        let off_val = masks.off.unwrap_or_else(Gl3::zero);
        let mut claim = eps * (plain_claim + off_val) + proof.mu_t;
        let mut rs = Vec::with_capacity(N_VARS);
        let mut s_sum = Gl3::zero();
        let mut off_i = 0usize;

        for j in 0..N_VARS {
            let d = degs[j];
            let h = &proof.rounds[j];
            if h.len() != d + 1 {
                return Err(format!("rld18_round_deg_j{j}"));
            }
            if h[0] + h[1] != claim {
                return Err(format!("rld18_round_sum_mismatch_j{j}"));
            }
            absorb_ext(ch, SC_ROUND, h);
            let r = Gl3::challenge(ch, SC_CH);
            claim = interp_at(h, r).ok_or_else(|| format!("rld18_interp_j{j}"))?;
            s_sum += eval_s_j(&masks.effs[off_i..off_i + d + 1], r);
            off_i += d + 1;
            rs.push(r);
        }

        // Evaluate F~(rho) from ONLY public masked atom finals + eq(z_lo, rho).
        let one = Gl3::one();
        let two = Gl3::from_base(B::from(2u64));
        let two_rt = Gl3::from_base(B::from(1u64 << RT_SHIFT));
        let mut eq_rho = one;
        for j in 0..N_VARS {
            eq_rho *= (one - spec.z_lo[j]) * (one - rs[j]) + spec.z_lo[j] * rs[j];
        }
        let mut inner = Gl3::zero();
        for ci in 0..N_CASTS {
            let w = spec.cast_wts[ci];
            let f = proof.cast_finals[ci];
            inner += w[0] * f[0] + w[1] * f[1] + w[2] * f[2];
        }
        for hi in 0..N_REQS {
            let [sg, mlo, mhi, z, d, dh] = proof.req_finals[hi];
            let [wt3, wt5] = spec.req_wts[hi];
            let delta = wt3 - wt5;
            inner += -wt3
                + delta * z
                - two * delta * sg * z
                - delta * mlo * d
                - (two_rt * delta) * mhi * d
                + wt3 * d
                + (wt5 - wt3) * dh;
        }
        let f_rho = eq_rho * inner;
        let expected_end = eps * (f_rho + off_val * inv_pow2_gl3(N_VARS)) + s_sum;
        if claim != expected_end {
            return Err("rld18_final_closing_mismatch".into());
        }
        let _ = canon(B::zero());
        Ok(rs)
    }
}
