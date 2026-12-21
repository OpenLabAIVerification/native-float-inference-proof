use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::GpuPipeline;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcsProve, LigeroProverState};
use crate::resident::attn::sound::{AttnHalfDims, AttnWeights};
use crate::resident::model::faithful_inference::{InferenceDims, LayerWeights, MemAcc};
use crate::resident::layer_sound::{self as layer, LayerDims};
use crate::resident::attn::sound::CommittedHeads;
use crate::resident::mlp::sound::{CommittedW, MlpHalfWeights};
use crate::resident::head::sound::{prove_resident_head_sound, HeadDims};
use crate::rope::RopeConfig;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Every committed weight of one layer: **seven commitments**, not
/// `2·n_q + 2·n_kv + 3`. The four attention projections are each committed ONCE
/// over their heads concatenated: see
/// [`crate::resident::attn::sound::CommittedHeads`].
pub struct LayerCommitted {
    pub wq: CommittedHeads,
    pub wo: CommittedHeads,
    pub wk: CommittedHeads,
    pub wv: CommittedHeads,
    pub gate: CommittedW,
    pub up: CommittedW,
    pub down: CommittedW,
}

#[cfg(feature = "cuda_kernels")]
fn fp8_scaled_lut(s: i32) -> [B; 256] {
    use crate::dyadic::Dyadic;
    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    core::array::from_fn(|c| {
        let q = Fp8 { sign: (c >> 7) != 0, exp: ((c >> 3) & 15) as u8, mantissa: (c & 7) as u8 };
        let f = q.to_field::<B>();
        match inv {
            Some(i) => f * i,
            None => f,
        }
    })
}

#[cfg(feature = "cuda_kernels")]
fn resident_matches_fp8(
    dr: &crate::gpu_pipeline::DeviceResident<B>,
    w: &[Fp8],
    lut: &[B; 256],
) -> bool {
    use rayon::prelude::*;
    if dr.is_absent() || dr.len() != w.len() {
        return false;
    }
    let m = dr.host_view();
    if m.len() != w.len() {
        return false;
    }
    let check_slice = |ms: &[B], ws: &[Fp8]| -> bool {
        for (&mv, &q) in ms.iter().zip(ws.iter()) {
            if q.exp > 15 || q.mantissa > 7 {
                return false;
            }
            let c = ((q.sign as usize) << 7) | ((q.exp as usize) << 3) | (q.mantissa as usize);
            if mv != lut[c] {
                return false;
            }
        }
        true
    };
    if w.len() >= (1 << 16) {
        m.par_chunks(1 << 16)
            .zip(w.par_chunks(1 << 16))
            .all(|(ms, ws)| check_slice(ms, ws))
    } else {
        check_slice(m, w)
    }
}

#[cfg(feature = "cuda_kernels")]
impl LayerCommitted {
    fn each_dev(&mut self, mut f: impl FnMut(&mut crate::gpu_pipeline::DeviceResident<B>)) {
        for h in [&mut self.wq, &mut self.wo, &mut self.wk, &mut self.wv] {
            h.dev.iter_mut().for_each(&mut f);
        }
        for w in [&mut self.gate, &mut self.up, &mut self.down] {
            f(&mut w.dev);
        }
    }

    /// Free this layer's device weights (the host mirrors stay).
    fn release_device(&mut self) {
        self.each_dev(|d| d.release_device());
    }

    /// Put this layer's device weights back via single-slab double-buffered pinned streaming.
    fn restore_device(&mut self, p: &mut GpuPipeline) {
        let mut items: Vec<&mut crate::gpu_pipeline::DeviceResident<B>> = Vec::with_capacity(
            self.wq.dev.len() + self.wo.dev.len() + self.wk.dev.len() + self.wv.dev.len() + 3,
        );
        for h in [&mut self.wq, &mut self.wo, &mut self.wk, &mut self.wv] {
            items.extend(h.dev.iter_mut());
        }
        items.push(&mut self.gate.dev);
        items.push(&mut self.up.dev);
        items.push(&mut self.down.dev);
        p.restore_device_batch(&mut items);
    }

    /// Exact element-wise check that every committed weight host mirror equals
    /// `scaled_weight_field(lw.*, lw.scales.*)`. Returns `false` on any drift or tamper.
    fn matches_weights(&self, lw: &LayerWeights<'_>) -> bool {
        if self.wq.dev.len() != lw.heads.len()
            || self.wo.dev.len() != lw.heads.len()
            || self.wk.dev.len() != lw.kv.len()
            || self.wv.dev.len() != lw.kv.len()
        {
            return false;
        }
        let ws = lw.scales;
        let lut_wq = fp8_scaled_lut(ws.wq);
        let lut_wo = fp8_scaled_lut(ws.wo);
        let lut_wk = fp8_scaled_lut(ws.wk);
        let lut_wv = fp8_scaled_lut(ws.wv);
        let lut_gate = fp8_scaled_lut(ws.gate);
        let lut_up = fp8_scaled_lut(ws.up);
        let lut_down = fp8_scaled_lut(ws.down);
        self.wq.dev.iter().zip(lw.heads.iter()).all(|(d, h)| resident_matches_fp8(d, h.wq, &lut_wq))
            && self.wo.dev.iter().zip(lw.heads.iter()).all(|(d, h)| resident_matches_fp8(d, h.wo, &lut_wo))
            && self.wk.dev.iter().zip(lw.kv.iter()).all(|(d, g)| resident_matches_fp8(d, g.wk, &lut_wk))
            && self.wv.dev.iter().zip(lw.kv.iter()).all(|(d, g)| resident_matches_fp8(d, g.wv, &lut_wv))
            && resident_matches_fp8(&self.gate.dev, lw.wgate, &lut_gate)
            && resident_matches_fp8(&self.up.dev, lw.wup, &lut_up)
            && resident_matches_fp8(&self.down.dev, lw.wdown, &lut_down)
    }

    /// Precompute MLP leaf readings once from this layer's committed host mirrors (read-only).
    fn mlp_leaf_readings_par(&self) -> Option<[crate::scale::LeafReading; 3]> {
        if self.gate.dev.is_absent() || self.up.dev.is_absent() || self.down.dev.is_absent() {
            return None;
        }
        Some([
            GpuPipeline::leaf_reading_dedup(self.gate.dev.host_view())?,
            GpuPipeline::leaf_reading_dedup(self.up.dev.host_view())?,
            GpuPipeline::leaf_reading_dedup(self.down.dev.host_view())?,
        ])
    }

    fn seed_pipeline_weights(
        &self,
        p: &mut GpuPipeline,
        layer: usize,
        ws: crate::scale::WeightScales,
        leaves: Option<[crate::scale::LeafReading; 3]>,
    ) {
        use crate::gpu_pipeline::WeightSite;
        for (h, d) in self.wq.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wq { layer, head: h, s: ws.wq }, d);
        }
        for (h, d) in self.wo.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wo { layer, head: h, s: ws.wo }, d);
        }
        for (g, d) in self.wk.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wk { layer, group: g, s: ws.wk }, d);
        }
        for (g, d) in self.wv.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wv { layer, group: g, s: ws.wv }, d);
        }
        p.seed_weight_from_resident(WeightSite::Gate { layer, s: ws.gate }, &self.gate.dev);
        p.seed_weight_from_resident(WeightSite::Up { layer, s: ws.up }, &self.up.dev);
        p.seed_weight_from_resident(WeightSite::Down { layer, s: ws.down }, &self.down.dev);
        if let Some([lg, lu, ld]) = leaves {
            p.seed_weight_leaf(&self.gate.dev, lg);
            p.seed_weight_leaf(&self.up.dev, lu);
            p.seed_weight_leaf(&self.down.dev, ld);
        }
    }
}

/// The head RMSNorm row scales. At `0xF7` (`is_v7zk`), the exact unshifted 34-bit rule
/// (`rowscale_exact_unshifted_cpu`, Catch #4); at exact `0xF6` (`is_v6_exact`), the exact integer
/// rule of Mode T relation 2 (`rowscale_rsb_final`, Rs option (b): no f64, refusal by name, no
/// clip); else the fitted rule.
fn head_row_scales(xf: &[B], frac: crate::scale::Frac, s: usize, dm: usize, target_bits: u32) -> Vec<B> {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    if zkml_verifier::fasr_next::is_v7zk(stmt) && target_bits != 0 {
        crate::resident::model::faithful_inference::rowscale_exact_unshifted_cpu(xf, s, dm)
            .unwrap_or_else(|e| panic!("{e}"))
    } else if zkml_verifier::fasr_next::is_v6_exact(stmt) && target_bits != 0 {
        zkml_reduction::committed_rowscale::rowscale_rsb_final(xf, frac, s, dm, stmt)
            .unwrap_or_else(|e| panic!("{e}"))
    } else {
        crate::resident::model::faithful_inference::rmsnorm_row_scales_par(xf, frac, s, dm, target_bits).0
    }
}

/// Branchless unsigned comparison `x > y` on `u32` (returns `1` if `x > y`, `0` otherwise).
#[inline(always)]
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
fn ct_gt_u32(x: u32, y: u32) -> u32 {
    ((x & !y) | (!(x ^ y) & y.wrapping_sub(x))) >> 31
}

/// Branchless unsigned comparison `x >= y` on `u64` (returns `1` if `x >= y`, `0` otherwise).
#[inline(always)]
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
fn ct_ge_u64(x: u64, y: u64) -> u64 {
    let borrow = ((!x & y) | (!(x ^ y) & x.wrapping_sub(y))) >> 63;
    1u64 ^ borrow
}

/// Fixed-schedule data-oblivious bitonic sort of a power-of-two `u32` slice in ascending order.
/// Every memory access index and loop direction depends ONLY on `buf.len()` (public); every
/// comparison and conditional swap is branchless bitwise arithmetic (zero secret-indexed accesses,
/// zero secret branches).
#[inline(never)]
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
fn oblivious_bitonic_sort_u32(buf: &mut [u32]) {
    let p = buf.len();
    debug_assert!(p.is_power_of_two());
    let mut k = 2usize;
    while k <= p {
        let mut j = k >> 1;
        while j > 0 {
            let step = j << 1;
            let mut base = 0usize;
            while base < p {
                let asc = (base & k) == 0;
                let (left, right) = buf[base..base + step].split_at_mut(j);
                if asc {
                    for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                        let x = *a;
                        let y = *b;
                        let gt = ct_gt_u32(x, y);
                        let diff = (x ^ y) & 0u32.wrapping_sub(gt);
                        *a = x ^ diff;
                        *b = y ^ diff;
                    }
                } else {
                    for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                        let x = *a;
                        let y = *b;
                        let gt = ct_gt_u32(x, y);
                        let diff = (x ^ y) & 0u32.wrapping_sub(gt);
                        *a = y ^ diff;
                        *b = x ^ diff;
                    }
                }
                base += step;
            }
            j >>= 1;
        }
        k <<= 1;
    }
}

/// Complete a data-oblivious histogram over `m = 1 << log_bins` buckets in-place from a
/// power-of-two `SecretVec<u32>` of length `p >= n_vals + m` whose prefix `buf[0..n_vals]`
/// already stores `(v << 1)` for valid keys `v < m`:
///   1. Append `m` bucket sentinels `(b << 1) | 1` and `p - (n_vals + m)` dummies `(m << 1) | 1`.
///   2. Run fixed-schedule `oblivious_bitonic_sort_u32` (values `< b` and `== b` precede bucket `b`).
///   3. Linear prefix-sum scan counting value entries; tag bucket `b` in-place with `(1 << 31) | cum[b]`.
///   4. Fixed-schedule `log2(p)`-stage monotone left-compaction routing bucket `b` from sorted
///      position `b + cum[b]` back to index `b` using public stride loops and branchless swaps.
///   5. Linear adjacent-difference sweep extracting exact counts `mult[b] = cum[b] - cum[b - 1]`.
///
/// S4-17: zero secret-indexed loads/stores and zero secret-dependent branches; intermediate state
/// stays in `SecretVec<u32>` and is scrubbed on drop/unwind.
#[inline(never)]
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
fn oblivious_histogram_finish(
    buf: &mut zkml_reduction::wipe::SecretVec<u32>,
    n_vals: usize,
    log_bins: u32,
) -> zkml_reduction::wipe::SecretVec<u64> {
    use zkml_reduction::wipe::SecretVec;

    let m = 1usize << log_bins;
    let p = buf.len();
    assert!(log_bins <= 24, "oblivious_histogram_finish: log_bins {log_bins} > 24");
    assert!(p.is_power_of_two() && p >= n_vals + m, "oblivious_histogram_finish: bad buf len {p}");
    assert!(n_vals <= 0x7FFF_FFFF, "oblivious_histogram_finish: n_vals overflow");

    for b in 0..m {
        buf[n_vals + b] = ((b as u32) << 1) | 1;
    }
    let dummy = ((m as u32) << 1) | 1;
    for slot in &mut buf[n_vals + m..p] {
        *slot = dummy;
    }

    oblivious_bitonic_sort_u32(buf);

    let m_u32 = m as u32;
    let mut prefix: u32 = 0;
    for slot in buf.iter_mut() {
        let key1 = *slot;
        let odd = key1 & 1;
        let val = key1 >> 1;
        let lt_m = ct_gt_u32(m_u32, val);
        let is_bucket = odd & lt_m;
        let is_val = odd ^ 1;
        prefix = prefix.wrapping_add(is_val);
        let b_mask = 0u32.wrapping_sub(is_bucket);
        *slot = ((1u32 << 31) | prefix) & b_mask;
    }

    let log_p = p.trailing_zeros();
    for s in 0..log_p {
        let stride = 1usize << s;
        for idx in 0..(p - stride) {
            let left = buf[idx];
            let right = buf[idx + stride];
            let active = right >> 31;
            let want_bit = (right >> s) & 1;
            let do_swap = active & want_bit;
            let diff = (left ^ right) & 0u32.wrapping_sub(do_swap);
            buf[idx] = left ^ diff;
            buf[idx + stride] = right ^ diff;
        }
    }

    let mut mult = SecretVec::new(vec![0u64; m]);
    let mut prev = 0u64;
    for b in 0..m {
        let entry = buf[b];
        debug_assert_eq!(entry >> 31, 1, "bucket {b} missing after oblivious compaction");
        let cum = (entry & 0x7FFF_FFFF) as u64;
        mult[b] = cum.wrapping_sub(prev);
        prev = cum;
    }
    mult
}

/// Data-oblivious histogram over `2^log_bins` buckets from a secret slice of `u64` keys
/// (`S4-17e`): full-scan branchless bounds check (`ct_ge_u64`), fixed-schedule bitonic sort +
/// compaction (`oblivious_histogram_finish`), zero secret-indexed host array accesses, and
/// `SecretVec` scrubbing on return/error/unwind.
#[inline(never)]
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
pub(crate) fn oblivious_histogram_u64(
    vals: &[u64],
    log_bins: u32,
    err_msg: impl FnOnce() -> String,
) -> Result<zkml_reduction::wipe::SecretVec<u64>, String> {
    use zkml_reduction::wipe::SecretVec;

    if log_bins > 24 || vals.len() > 0x7FFF_FFFF {
        return Err(err_msg());
    }
    let m = 1usize << log_bins;
    let lim = 1u64 << log_bins;
    let mask = lim - 1;
    let n_vals = vals.len();
    let Some(total) = n_vals.checked_add(m) else {
        return Err(err_msg());
    };
    let Some(p) = total.checked_next_power_of_two() else {
        return Err(err_msg());
    };
    let mut buf = SecretVec::new(vec![0u32; p]);
    let mut oob = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        oob |= ct_ge_u64(v, lim);
        buf[i] = ((v & mask) as u32) << 1;
    }
    if oob != 0 {
        return Err(err_msg());
    }
    Ok(oblivious_histogram_finish(&mut buf, n_vals, log_bins))
}

/// Constant-time, scrubbed `SecretVec` split of committed `0xF7` row-scale mantissas into
/// `(lo, hi)` limbs (`S4-17e`): matches `zkml_reduction::committed_rowscale::range_witness_2limb_u64`
/// bit-for-bit without allocating intermediate unscrubbed `Vec<u64>` buffers or taking secret
/// branches on individual elements.
#[inline(never)]
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
fn range_witness_2limb_secret_ct(
    msg: &[B],
) -> Result<(zkml_reduction::wipe::SecretVec<u64>, zkml_reduction::wipe::SecretVec<u64>), &'static str> {
    use zkml_reduction::committed_rowscale::{
        ROW_SCALE_HI_BITS_V7, ROW_SCALE_LO_BITS_V7, ROW_SCALE_MAG_BITS_V7, ROW_SCALE_RADIX_BITS_V7,
    };
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::skel::v4v::rtie_c1b::{NAME_RS_V7_EVEN_U, NAME_RS_V7_OVERFLOW_35B};
    use zkml_reduction::wipe::SecretVec;

    // Goldilocks prime p = 2^64 - 2^32 + 1; centered non-negative iff canon(u) <= (p - 1) / 2.
    const HALF_P: u64 = 0x7FFF_FFFF_8000_0000;
    let lim34 = 1u64 << ROW_SCALE_MAG_BITS_V7;
    let lo_mask = (1u64 << ROW_SCALE_LO_BITS_V7) - 1;
    let hi_mask = (1u64 << ROW_SCALE_HI_BITS_V7) - 1;

    let mut lo_v = SecretVec::with_capacity(msg.len());
    let mut hi_v = SecretVec::with_capacity(msg.len());
    let mut oob_neg = 0u64;
    let mut oob_even = 0u64;
    let mut oob_ovf = 0u64;
    for &u in msg {
        let m = canon(u);
        let is_neg = ct_ge_u64(m, HALF_P + 1);
        let is_even = (m & 1) ^ 1;
        let is_ovf = ct_ge_u64(m, lim34);
        oob_neg |= is_neg;
        oob_even |= (1u64 ^ is_neg) & is_even;
        oob_ovf |= is_ovf;
        let half = m.wrapping_sub(1) >> 1;
        lo_v.push(half & lo_mask);
        hi_v.push((half >> ROW_SCALE_RADIX_BITS_V7) & hi_mask);
    }
    if oob_neg != 0 {
        return Err(NAME_RS_V7_OVERFLOW_35B);
    }
    if oob_even != 0 {
        return Err(NAME_RS_V7_EVEN_U);
    }
    if oob_ovf != 0 {
        return Err(NAME_RS_V7_OVERFLOW_35B);
    }
    Ok((lo_v, hi_v))
}

/// Data-oblivious, constant-time builder for `0xF7` Oracle-6 `x0(gather)` range multiplicities
/// `(mult17, mult20)` from `cols_102_host` (`S4-17`): zero secret-indexed array accesses, zero
/// secret branches, full-scan range validation before sorting, and `SecretVec` scrubbing.
#[cfg_attr(not(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3")), allow(dead_code))]
fn build_x0_v7_range_mults_ct(
    cols_102_host: &[u64],
    rows: usize,
) -> Result<(zkml_reduction::wipe::SecretVec<u64>, zkml_reduction::wipe::SecretVec<u64>), String> {
    use zkml_reduction::fasr_next::c2p::oend;
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
        X0_RANGE17_EXACT_COLS, X0_RANGE17_SUB_SPECS, X0_RANGE20_COLS,
    };
    use zkml_reduction::wipe::SecretVec;

    let need = oend::X0_N3_NCOLS
        .checked_mul(rows)
        .ok_or_else(|| "stage_x0_v7: cols_102 len overflow".to_string())?;
    if rows == 0 || cols_102_host.len() < need {
        return Err(format!(
            "stage_x0_v7: cols_102 len {} < {need} (rows={rows})",
            cols_102_host.len()
        ));
    }

    // Inst 0 (17b): 50 exact-17b cols + 6 raw + 6 shifted sub-17b cols + 2 zero-padded slots (62, 63).
    let n17 = (X0_RANGE17_EXACT_COLS.len() + 2 * X0_RANGE17_SUB_SPECS.len()) * rows;
    let m17 = 1usize << 17;
    let p17 = (n17 + m17).next_power_of_two();
    let mut buf17 = SecretVec::new(vec![0u32; p17]);
    let mut pos17 = 0usize;
    let mut oob17_exact = 0u64;
    let mut oob17_sub = 0u64;
    let lim17 = 1u64 << 17;
    let mask17 = lim17 - 1;
    for &c in X0_RANGE17_EXACT_COLS.iter() {
        for &v in &cols_102_host[c * rows..(c + 1) * rows] {
            oob17_exact |= ct_ge_u64(v, lim17);
            buf17[pos17] = ((v & mask17) as u32) << 1;
            pos17 += 1;
        }
    }
    for &(c, width) in X0_RANGE17_SUB_SPECS.iter() {
        let lim = 1u64 << width;
        let mask_w = lim - 1;
        let delta_w = (lim17 - lim) as u32;
        for &v in &cols_102_host[c * rows..(c + 1) * rows] {
            oob17_sub |= ct_ge_u64(v, lim);
            let vc = (v & mask_w) as u32;
            buf17[pos17] = vc << 1;
            pos17 += 1;
            buf17[pos17] = (vc + delta_w) << 1;
            pos17 += 1;
        }
    }
    debug_assert_eq!(pos17, n17);

    let lim20 = 1u64 << 20;
    let mask20 = lim20 - 1;
    let mut oob20 = 0u64;
    for &c in X0_RANGE20_COLS.iter() {
        for &v in &cols_102_host[c * rows..(c + 1) * rows] {
            oob20 |= ct_ge_u64(v, lim20);
        }
    }
    if oob17_exact != 0 {
        return Err("stage_x0_v7: x0_col value out of 17-bit range".to_string());
    }
    if oob17_sub != 0 {
        return Err("stage_x0_v7: x0_col value outside sub-17-bit bound".to_string());
    }
    if oob20 != 0 {
        return Err("stage_x0_v7: x0_col value out of 20-bit range".to_string());
    }

    let mut mult17 = oblivious_histogram_finish(&mut buf17, pos17, 17);
    drop(buf17);
    mult17[0] += 2 * (rows as u64);

    // Inst 1 (20b): 24 exact-20b carry cols + 8 zero-padded slots (24..32).
    let n20 = X0_RANGE20_COLS.len() * rows;
    let m20 = 1usize << 20;
    let p20 = (n20 + m20).next_power_of_two();
    let mut buf20 = SecretVec::new(vec![0u32; p20]);
    let mut pos20 = 0usize;
    for &c in X0_RANGE20_COLS.iter() {
        for &v in &cols_102_host[c * rows..(c + 1) * rows] {
            buf20[pos20] = ((v & mask20) as u32) << 1;
            pos20 += 1;
        }
    }
    debug_assert_eq!(pos20, n20);
    let mut mult20 = oblivious_histogram_finish(&mut buf20, pos20, 20);
    drop(buf20);
    mult20[0] += 8 * (rows as u64);

    Ok((mult17, mult20))
}

#[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
fn stage_x0_v7_boundary_slots(
    lay: &crate::skel::v4::EndLayout,
    x0: &[B],
    ns: usize,
    nd: usize,
    extra: &mut Vec<(u64, Vec<B>)>,
) -> Result<(zkml_reduction::wipe::SecretVec<u64>, zkml_reduction::wipe::SecretVec<u64>), String> {
    use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
    use crate::skel::v4::c2;
    use zkml_reduction::fasr_next::c2p::oend;
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::wipe::SecretVec;

    let rows = 1usize << ns;
    let cols = 1usize << nd;
    if x0.len() != rows * cols {
        return Err(format!("stage_x0_v7_boundary_slots: x0 len {} != {}", x0.len(), rows * cols));
    }
    let stream = Stream::compute();
    let x0_dev = {
        let mut x0_u64 = SecretVec::with_capacity(x0.len());
        for &v in x0 {
            x0_u64.push(canon(v));
        }
        DevBuf::<u64>::upload_on(&x0_u64, Class::Secret, stream)
            .map_err(|e| format!("stage_x0_v7 x0 upload: {e:?}"))?
    };
    let (cols_102_dev, _u_dev, _lo_dev, _hi_dev) =
        crate::gpu1to1::n3_mode_t_gpu::precompute_x0_witness_gpu(&x0_dev, ns, nd, stream)?;
    let mut cols_102_host = SecretVec::new(vec![0u64; oend::X0_N3_NCOLS * rows]);
    cols_102_dev
        .download_range_into_on(0, &mut cols_102_host, stream)
        .map_err(|e| format!("stage_x0_v7 cols_102 download: {e:?}"))?;
    stream
        .sync("stage_x0_v7_boundary_slots")
        .map_err(|e| format!("stage_x0_v7 sync: {e:?}"))?;
    drop(cols_102_dev);
    drop(_u_dev);
    drop(_lo_dev);
    drop(_hi_dev);
    drop(x0_dev);

    for c in 0..oend::X0_N3_NCOLS {
        let col = &cols_102_host[c * rows..(c + 1) * rows];
        extra.push(c2::raw_slot(lay, &oend::x0_col_name(c), col)?);
    }

    let (mult17, mult20) = build_x0_v7_range_mults_ct(&cols_102_host, rows)?;
    extra.push(c2::raw_slot(lay, oend::X0_RANGE_MULT_17_NAME, &mult17)?);
    extra.push(c2::raw_slot(lay, oend::X0_RANGE_MULT_20_NAME, &mult20)?);

    drop(cols_102_host);
    Ok((mult17, mult20))
}

/// Live `0xF7` GPU prover for direct Oracle-6 `x0(gather)` Mode T v2 (`U_T_x0` + `U_B_x0` +
/// dual raw-limb RTIE `rtie_17`/`rtie_20`), self-verifying via `verify_n3_x0_on` and pushing
/// `OE-X0SC` claims (`prove_x0_rtie_v7` pushes `OE-X0RTIE` claims) into `v4::route::lin_claim`.
#[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
#[allow(clippy::too_many_arguments)]
fn prove_x0_v7_live(
    stmt_b: u8,
    ns: usize,
    nd: usize,
    layers: u32,
    bnd_root: [u8; 32],
    x0: &[B],
    mult17_host: &[u64],
    mult20_host: &[u64],
    t: &mut Transcript,
) -> Result<zkml_reduction::fasr_next::n3_slot0::mode_t_v2::N3X0Cert, String> {
    use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
        verify_n3_x0_on, N3X0Cert, N3X0Stmt, X0_LOGICAL_SLOT,
    };
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::wipe::SecretVec;

    let stream = Stream::compute();
    let x0_dev = {
        let mut x0_u64 = SecretVec::with_capacity(x0.len());
        for &v in x0 {
            x0_u64.push(canon(v));
        }
        DevBuf::<u64>::upload_on(&x0_u64, Class::Secret, stream)
            .map_err(|e| format!("prove_x0_v7_live x0 upload: {e:?}"))?
    };
    let mult17_dev = DevBuf::<u64>::upload_on(mult17_host, Class::Secret, stream)
        .map_err(|e| format!("prove_x0_v7_live mult17 upload: {e:?}"))?;
    let mult20_dev = DevBuf::<u64>::upload_on(mult20_host, Class::Secret, stream)
        .map_err(|e| format!("prove_x0_v7_live mult20 upload: {e:?}"))?;

    let seed = crate::skel::attempt::seed()?;
    let oend_seed_vec = crate::gpu1to1::n3_mode_t_gpu::oend_v7_mask_seed(seed)?;
    let oend_seed: &[u8; 32] = (&oend_seed_vec[..])
        .try_into()
        .map_err(|_| "prove_x0_v7_live: oend_seed len != 32".to_string())?;

    let seq = 1u32 << ns;
    let mut rec = crate::gpu_ft_rtie::RecordReplay::new(TView::new(t));
    let sc_out = crate::gpu1to1::n3_mode_t_gpu::prove_n3_x0_sc_gpu_on(
        stmt_b,
        ns,
        nd,
        bnd_root,
        oend_seed,
        &x0_dev,
        None,
        &mut rec,
        stream,
    )?;
    let (rtie_17, rtie_20) = crate::gpu_ft_rtie::prove_x0_rtie_v7(
        stmt_b,
        seq,
        layers,
        ns,
        &sc_out.cols_102_dev,
        &mult17_dev,
        &mult20_dev,
        oend_seed,
        &mut rec,
        stream,
    )?;
    drop(oend_seed_vec);
    drop(mult17_dev);
    drop(mult20_dev);
    drop(x0_dev);
    let crate::gpu1to1::n3_mode_t_gpu::ModeTX0ScOut { tie, bind, cols_102_dev, u_dev } = sc_out;
    drop(cols_102_dev);
    drop(u_dev);

    let cert = N3X0Cert {
        byte: stmt_b,
        slot: X0_LOGICAL_SLOT,
        ns,
        nd,
        root: bnd_root,
        tie,
        bind,
        rtie_17,
        rtie_20,
    };
    let x0_st = N3X0Stmt { byte: stmt_b, slot: X0_LOGICAL_SLOT, ns, nd, root: bnd_root };
    let mut reader = rec.into_reader();
    let x0_out = verify_n3_x0_on(&x0_st, &cert, &mut reader)
        .map_err(|e| format!("prove_x0_v7_live self-verify failed: {}", e.name()))?;
    reader.check_exhausted("prove_x0_v7_live")?;

    let geo = crate::skel::msc_route::head_geo()?;
    let (sc_claims, _rtie_claims, _xclose_bytes, _, _) =
        zkml_reduction::skel::v4v::n3_oend_c1b::build_x0_oend_claims(
            geo,
            stmt_b,
            (1u32, seq, layers),
            &x0_out,
        )
        .map_err(|r| r.why)?;
    // `prove_x0_rtie_v7` already pushed all `OE-X0RTIE` claims; push the `107` `OE-X0SC` claims here.
    crate::skel::v4::c2::push_head_live_lin(&sc_claims);
    Ok(cert)
}

/// Prints this pipeline's bus ledger under `ZKML_PROFILE`.
fn ledger_mark(p: &GpuPipeline, phase: &str) {
    if crate::profile::enabled() {
        let l = p.ledger();
        eprintln!(
            "[LEDGER] {phase} h2d_bytes={} h2d_calls={} d2h_bytes={} d2h_calls={}",
            l.h2d_bytes, l.h2d_calls, l.d2h_bytes, l.d2h_calls
        );
    }
}

/// THE WEIGHT-SIDE MEMORY CENSUS: the companion of
/// [`crate::resident::model::faithful_inference::capture_bytes`].
///
/// A committed weight of `n` field elements is NOT `8n` bytes resident. It is
/// the host mirror (`8n`) + the Ligero message (`8n`) + the rate-expanded
/// column-major codeword (`8n·rate`) + the Merkle levels, every one of them held
/// from the commit until the opening at the very end of the chain. Splitting
/// them is the point: `commit.dev` and `commit.msg` are the same values twice,
/// `commit.code` is the only irreducible one, and which of the three you attack
/// is a different piece of work.
pub fn committed_bytes(lc: &LayerCommitted, acc: &mut MemAcc) {
    fn pcs(acc: &mut MemAcc, p: &crate::hash_pcs::LigeroProverState<B>) {
        let (mk, code, msg) = p.host_bytes();
        acc.add("commit.merkle", mk, mk);
        acc.add("commit.code", code, code);
        acc.add("commit.msg", msg, msg);
    }
    for h in [&lc.wq, &lc.wo, &lc.wk, &lc.wv] {
        pcs(acc, &h.prover);
        for d in &h.dev {
            acc.dr("commit.dev", d);
        }
    }
    for w in [&lc.gate, &lc.up, &lc.down] {
        pcs(acc, &w.prover);
        acc.dr("commit.dev", &w.dev);
    }
}

pub use zkml_reduction::resident::model::sound::{
    check_tightened, exponent_ledger_declared, revealed_blocked_operand_frac, revealed_frac,
    revealed_realized_frac, silu_leaf_ledger,
    validate_exponent_rows, validate_exponents_declared, verify_model_sound_views,
    AttnConstantsRef, DeclaredLayerFracs, ExponentFault, ExponentRows, HeadWideExp,
    LayerLeafFracs, LayerRef, LayerSource, LayerVerifyView, ModelSoundProof, RowScales,
    TokenBinding,
    TrainExponentFault,
    HEAD_WIDE_EXP_DIGIT_BITS, HEAD_WIDE_EXP_MAX_DIGITS, HEAD_WIDE_EXP_MIN_DIGITS,
    HEAD_WIDE_EXP_OUT_FRAC_BITS,
};

/// Refusal texts for test/seeded prover builds under hiding (CC-42, FP-R24).
pub const TEST_SEED_PRIVATE_REFUSAL_TEXT: &str = "REFUSED test-seed build with hiding on (site Prover)";
pub const SEEDED_PRIVATE_REFUSAL_TEXT: &str = "REFUSED leak-gate-seed build with hiding on (site Prover)";

/// Whether the env-seed hook (FP-R24) is compiled in. The one cfg read of the hook feature here.
pub(crate) const SEED_HOOK_BUILD: bool = cfg!(feature = "leak_gate_seed");

/// Env names of the hook build, kept in one place (test builds only).
#[cfg(feature = "leak_gate_seed")]
pub mod seed_env {
    pub const ALLOW: &str = "FASR_LEAK_GATE_SEED_ALLOW";
    pub use crate::leak_gate_seed::ENV as SEED;
}

/// Pure decision table for CC-42 (`c2p_test_seed`) and FP-R24 (the env-seed hook).
/// `c2p_test_seed` is never allowed under hiding; the hook build requires an explicit
/// test-harness allow (`hook_allow == true`) under hiding.
pub(crate) fn test_seed_private_refusal_at(
    test_seed_feat: bool,
    hook_feat: bool,
    private: bool,
    hook_allow: bool,
) -> Option<&'static str> {
    if !private {
        return None;
    }
    if test_seed_feat {
        return Some(TEST_SEED_PRIVATE_REFUSAL_TEXT);
    }
    if hook_feat && !hook_allow {
        return Some(SEEDED_PRIVATE_REFUSAL_TEXT);
    }
    None
}

#[allow(dead_code)]
pub(crate) fn seed_harness_allowed_at(
    allow_env: Option<&str>,
    dev_row: Option<&str>,
    cap_id: Option<&str>,
    stmt_ver: Option<&str>,
    seed_hex: Option<&str>,
) -> bool {
    if allow_env == Some("1") {
        return true;
    }
    let privpair_cap = cap_id.is_some_and(|s| s.starts_with("pp_") && s.len() > 3);
    let dev_stmt = matches!(stmt_ver, Some("dev") | Some("dev_c1b"));
    let hex64 = seed_hex.is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));
    dev_row == Some("1") && privpair_cap && dev_stmt && hex64
}

/// The allow read from the process env. Format check of the seed only: no mask is derived.
fn seed_harness_allowed() -> bool {
    #[cfg(feature = "leak_gate_seed")]
    {
        let var = |k: &str| std::env::var(k).ok();
        seed_harness_allowed_at(
            var(seed_env::ALLOW).as_deref(),
            var("DEV_ROW").as_deref(),
            var("CAP_ID").as_deref(),
            var("ZKML_STMT_VERSION").as_deref(),
            var(seed_env::SEED).as_deref(),
        )
    }
    #[cfg(not(feature = "leak_gate_seed"))]
    {
        false
    }
}

/// CC-42 / FP-R24: `c2p_test_seed` (public masks) and the env-seed hook (env masks)
/// must not prove private. Covers `ZKML_HIDE`, any private profile and mode 7.
pub fn test_seed_private_refusal() -> Option<&'static str> {
    use zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    let private = hiding_from_env() != zkml_verifier::sound_inference::HidingPolicy::OPEN
        || zkml_reduction::privacy_profile::active() != zkml_verifier::profile::Profile::Open
        || zkml_reduction::skel::c2p_mode() == MODE_H1K3E;
    test_seed_private_refusal_at(
        cfg!(feature = "c2p_test_seed"),
        SEED_HOOK_BUILD,
        private,
        seed_harness_allowed(),
    )
}

pub fn hiding_from_env() -> zkml_verifier::sound_inference::HidingPolicy {
    use zkml_verifier::sound_inference::HidingPolicy;
    // THROUGH THE PROFILE, like every other privacy flag: `ZKML_PRIVACY_PROFILE=
    // private-weights` supplies `weights` here, and an explicit `ZKML_HIDE` still
    // wins (`zkml_reduction::privacy_profile::var`).
    let Ok(v) = zkml_reduction::privacy_profile::var("ZKML_HIDE") else {
        return HidingPolicy::OPEN;
    };
    let (mut w, mut x, mut a) = (false, false, false);
    for tok in v.split(',').map(str::trim).filter(|t| !t.is_empty() && *t != "0") {
        match tok {
            "weights" => w = true,
            "x0" => x = true,

            "activations" => a = true,
            other => panic!(
                "ZKML_HIDE={v:?}: unknown commitment class {other:?}. Known classes are \
                 `weights`, `x0` and `activations` (comma-separated), the three \
                 `HidingPolicy` bits the auditor reads off the statement. `activations` is \
                 the committed wide-exp's fused element-arity commitment and REQUIRES \
                 `ZKML_WEXP_FUSED=1`. Refused rather than ignored, because a typo here \
                 silently ships an OPEN proof for a run you asked to be private."
            ),
        }
    }
    assert!(
        !a || w || x,
        "ZKML_HIDE={v:?}: `activations` hides an activation column of a PRIVATE run and means \
         nothing without `weights` or `x0` — `HidingPolicy::well_formed` refuses the bit alone."
    );
    HidingPolicy::new(w, x).with_activations(a)
}

fn layer_spill_dir() -> Option<std::path::PathBuf> {
    let v = std::env::var_os("ZKML_SPILL_LAYERS")?;
    if v.is_empty() || v == "0" {
        return None;
    }
    Some(std::path::PathBuf::from(v))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SoundTimings {
    /// Every Ligero commitment: `x0`, the unembedding, and both per-layer weight
    /// batches. AMORTIZATION DENOMINATOR: for inference this is paid once per
    /// model, so it divides by the tokens served; for training it is re-paid per
    /// optimizer step and does not.
    pub commit: f64,

    pub generate: f64,
    /// Witness generation: the capturing in-field forward plus the head GEMM.
    /// Under [`SeqInput::generate`] this forward IS generation step `R`: the
    /// prover runs no forward of its own.
    pub forward: f64,
    /// Proving only: the head reduction, every layer reduction, and the `x0`
    /// opening. THE HEADLINE BUCKET.
    pub prove: f64,
    /// Verifying only, run independently against a fresh transcript.
    pub verify: f64,
}

impl ModelSoundOutcome {
    /// The token binding THIS run is about, for the in-process verifier.
    ///
    /// In process the prompt legitimately comes off the prover's own outcome ,
    /// so do `committed` and `caps`. Out of process it comes off the STATEMENT
    /// (`verifier_boundary::verify_sound_inference` builds its own), which is
    /// the path where "who supplied this" matters.
    pub fn tok(&self) -> TokenBinding<'_> {
        TokenBinding {
            w_embed_c: &self.w_embed_c,
            w_unemb_frac: self.w_unemb_frac,

            ids: (!self.private_prompt).then_some(&self.token_ids[..]),
            out: &self.out,
        }
    }
}

impl SoundTimings {
    pub fn total(&self) -> f64 {
        self.commit + self.generate + self.forward + self.prove + self.verify
    }
}

pub struct ModelSoundOutcome {
    pub logits: Vec<B>,
    pub logits_point: Vec<E>,
    pub logits_value: E,
    pub proof: ModelSoundProof,

    pub layer_spill: Option<crate::proof_wire::LayerSpill>,
    pub verified: bool,
    /// `ZKML_SELFCHECK=oop`: the in-process check did not run and `verified` is
    /// false for that reason; only an out-of-process verify counts.
    pub self_check_skipped: bool,

    pub timings: SoundTimings,
    /// Everything the VERIFIER needs, returned so a caller (or a tamper gate) can
    /// re-run `verify_model_sound` standalone: the commitments, the public
    /// per-layer parameters (carried by the captures), and the dims.
    pub x0_c: LigeroCommitment,
    /// The embedding table's root, the PROMPT and the output claim the head
    /// derived: everything a caller needs to rebuild a [`TokenBinding`] or a
    /// `SoundInferenceStatement`.
    pub w_embed_c: LigeroCommitment,
    /// The unembedding's leaf exponent, read off the very weights this run
    /// committed: the number an auditor pins as
    /// `SoundInferenceStatement::w_unemb_frac`.
    pub w_unemb_frac: u32,
    pub token_ids: Vec<usize>,
    /// **WAS THIS PROOF WRITTEN WITH THE PROMPT OUT OF THE STATEMENT?**
    /// `crate::resident::embed_scatter_sound::private_prompt()` as it read at
    /// prove time. It selects the embedding argument, it is what
    /// `verifier_boundary::statement_of` turns into
    /// `SoundInferenceStatement::token_ids == None`, and it is the reason
    /// [`Self::token_ids`] is still populated: the RUN has a prompt either way.
    pub private_prompt: bool,
    /// **`HidingPolicy::ACTIVATIONS` as this run was proved under**: the class
    /// every fused wide-exp element commitment was committed at
    /// (`committed_wide_exp::fused_col_hides`, and the shared-α arm assert in
    /// `prove_attn_half_sound_general`). `verifier_boundary::statement_of`
    /// publishes it; the weight and `x0` classes it reads off their commitments.
    pub hide_activations: bool,
    pub out: crate::resident::head::sound::OutputClaim,
    pub w_unemb_c: LigeroCommitment,
    pub committed: Vec<LayerCommitted>,

    pub caps: Vec<crate::resident::model::faithful_inference::LayerCapture>,
    /// The owned lift of `caps`: see [`LayerCaptureView`]. **Always `n_layers`
    /// long**, checkpointed or not. This is what `verify_model_sound_capview`
    /// and `verifier_boundary::statement_of` consume.
    pub views: Vec<LayerCaptureView>,
    pub adims: AttnHalfDims,
    pub ldims: LayerDims,
    pub hdims: HeadDims,
    /// The prover's Fiat–Shamir fingerprint: `Transcript::digest()` of the
    /// FINISHED prover transcript: the canonical digest of the whole FS record.
    pub fs_prover: [u8; 32],
    /// The same, for the verifier's independently-rebuilt transcript. The two
    /// must be EQUAL: both sides absorb the same bytes in the same order, so a
    /// proof that verifies while the digests differ would mean the verifier
    /// walked a record the prover never wrote.
    pub fs_verifier: [u8; 32],
    /// The prover-INTERNAL half of the memory census, taken at the `PROVE` mark:
    /// the three commitments a caller cannot reach (`x0`, the embedding table and
    /// the unembedding: all `setup.*` rows) plus the accumulated `layer_proofs`.
    /// Empty unless the buffers exist; see `committed_bytes` for the shape.
    pub census: crate::resident::model::faithful_inference::MemCensus,
}

fn commit_evals(
    pcs: &LigeroPcs,
    evals: &[B],
    n_vars: usize,
    hide: bool,
) -> (LigeroProverState<B>, LigeroCommitment) {
    let mut v = commit_batch(pcs, &[evals], n_vars, hide);
    v.pop().expect("one commit")
}

fn commit_batch(
    pcs: &LigeroPcs,
    evals: &[&[B]],
    n_vars: usize,
    hide: bool,
) -> Vec<(LigeroProverState<B>, LigeroCommitment)> {
    // Version 4: no port Ligero commit; the placeholder root is zero (11.4) and carries the
    // statement's hiding bit (E-18 (4)), which the statement's policy byte is built from.
    if crate::v4_route::on() {
        return evals
            .iter()
            .map(|_| (LigeroProverState::unmade(), LigeroCommitment { root: [0u8; 32], hide }))
            .collect();
    }
    crate::profile::timed("setup.commit", || {
        // Commit-size inventory (ZKML_PROFILE=1): count and total elements per
        // n_vars bucket -- the histogram that says where the commit phase goes.
        for _ in evals {
            crate::profile::hist("setup.commit.n_vars", n_vars as u64, 1u128 << n_vars);
        }
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            pcs.commit_many_gpu(evals, n_vars, hide)
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            pcs.commit_many(evals, n_vars, hide)
        }
    })
}

fn commit_w(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    evals: Vec<B>,
    n_vars: usize,
    hide: bool,
) -> CommittedW {
    let (prover, c) = {
        let _registered = crate::hide_seed::registered_scope();
        commit_evals(pcs, &evals, n_vars, hide)
    };
    CommittedW { dev: p.upload_base_owned(evals), prover, c }
}

fn commit_w_batch(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    evals: Vec<Vec<B>>,
    n_vars: usize,
    hide: bool,
) -> Vec<CommittedW> {
    let refs: Vec<&[B]> = evals.iter().map(|e| e.as_slice()).collect();
    let committed = {
        let _registered = crate::hide_seed::registered_scope();
        commit_batch(pcs, &refs, n_vars, hide)
    };
    drop(refs);
    committed
        .into_iter()
        .zip(evals)
        .map(|((prover, c), e)| CommittedW { dev: p.upload_base_owned(e), prover, c })
        .collect()
}

/// Commit one attention projection's head slices as ONE polynomial: the heads
/// CONCATENATED, zero-padded to a power-of-two block count, head index in the
/// HIGH vars. The per-head device uploads are unchanged: they are the matmul
/// operands, and the reduction chain is untouched by this.
///
/// The concatenation is transient: `commit_owned` takes the message, so the only
/// lasting cost against the previous per-head commitments is nil (the same
/// elements, in one codeword rather than `n`).
///
/// `heads` is taken BY VALUE and MOVED into the device mirrors
/// ([`GpuPipeline::upload_base_owned`]). `upload_base` copies (`par_to_vec`), and
/// the mirror is a full copy on BOTH builds: under `cuda_kernels` it is kept
/// deliberately as the host oracle: so lending the heads here held every
/// attention projection twice at the commit peak for no reason. Same bytes, same
/// ledger, same arithmetic: the vector is moved, not transformed.
///
/// **THE REGISTERED SCOPE IS ENTERED HERE.** This is a tensor a
/// `ModelRegistration` publishes, so its hiding pad may be DERIVED from
/// `ZKML_HIDE_SEEDS` and its root reproduced by the owner and by every later
/// proof (`crate::hide_seed::registered_scope`). Nothing else may: the guard is
/// what keeps `x0`, the row scales and the multiplicity column on fresh OS
/// entropy, and it is process-global because the batched commit fans out over a
/// rayon `par_iter` that no thread-local reaches.
pub(crate) fn commit_heads(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    heads: Vec<Vec<B>>,
    n_vars: usize,
    hide: bool,
) -> CommittedHeads {
    assert!(!heads.is_empty(), "an attention projection has at least one head");
    let hv = crate::resident::attn::sound::n_head_vars(heads.len());
    // Version 4 commits nothing here (`commit_batch`): no fused copy.
    let v4 = crate::v4_route::on();
    let mut fused = if v4 { Vec::new() } else { vec![B::from(0u64); (1usize << n_vars) << hv] };
    for (h, e) in heads.iter().enumerate() {
        assert_eq!(e.len(), 1usize << n_vars, "head slice shape");
        if !v4 {
            fused[h << n_vars..(h + 1) << n_vars].copy_from_slice(e);
        }
    }
    let (prover, c) = {
        let _registered = crate::hide_seed::registered_scope();
        commit_evals(pcs, &fused, n_vars + hv, hide)
    };
    drop(fused);
    CommittedHeads { dev: heads.into_iter().map(|e| p.upload_base_owned(e)).collect(), prover, c }
}

/// Commit one layer's 7 weight groups in canonical order and upload all `2*n_q + 2*n_kv + 3`
/// device weight buffers in a single contiguous slab via `upload_base_owned_batch`.
fn commit_layer_weights(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    lw: LayerFieldWeights,
    nm: usize,
    nd: usize,
    nf: usize,
    hide: bool,
) -> LayerCommitted {
    let LayerFieldWeights { wq, wo, wk, wv, gate, up, down } = lw;
    let commit_heads_pcs = |heads: &[Vec<B>], n_vars: usize| -> (LigeroProverState<B>, LigeroCommitment) {
        assert!(!heads.is_empty(), "an attention projection has at least one head");
        let hv = crate::resident::attn::sound::n_head_vars(heads.len());
        let v4 = crate::v4_route::on();
        let mut fused = if v4 { Vec::new() } else { vec![B::from(0u64); (1usize << n_vars) << hv] };
        for (h, e) in heads.iter().enumerate() {
            assert_eq!(e.len(), 1usize << n_vars, "head slice shape");
            if !v4 {
                fused[h << n_vars..(h + 1) << n_vars].copy_from_slice(e);
            }
        }
        let _registered = crate::hide_seed::registered_scope();
        commit_evals(pcs, &fused, n_vars + hv, hide)
    };
    let (wq_p, wq_c) = commit_heads_pcs(&wq, nm + nd);
    let (wo_p, wo_c) = commit_heads_pcs(&wo, nd + nm);
    let (wk_p, wk_c) = commit_heads_pcs(&wk, nm + nd);
    let (wv_p, wv_c) = commit_heads_pcs(&wv, nm + nd);
    let mut mw_pcs = {
        let refs = [gate.as_slice(), up.as_slice(), down.as_slice()];
        let _registered = crate::hide_seed::registered_scope();
        commit_batch(pcs, &refs, nm + nf, hide).into_iter()
    };
    let (gate_p, gate_c) = mw_pcs.next().expect("gate");
    let (up_p, up_c) = mw_pcs.next().expect("up");
    let (down_p, down_c) = mw_pcs.next().expect("down");

    let (nq, nkv) = (wq.len(), wk.len());
    let mut all = Vec::with_capacity(2 * nq + 2 * nkv + 3);
    all.extend(wq);
    all.extend(wo);
    all.extend(wk);
    all.extend(wv);
    all.push(gate);
    all.push(up);
    all.push(down);
    let mut devs = p.upload_base_owned_batch(all).into_iter();
    let wq_dev: Vec<_> = devs.by_ref().take(nq).collect();
    let wo_dev: Vec<_> = devs.by_ref().take(nq).collect();
    let wk_dev: Vec<_> = devs.by_ref().take(nkv).collect();
    let wv_dev: Vec<_> = devs.by_ref().take(nkv).collect();
    let gate_dev = devs.next().expect("gate dev");
    let up_dev = devs.next().expect("up dev");
    let down_dev = devs.next().expect("down dev");

    LayerCommitted {
        wq: CommittedHeads { dev: wq_dev, prover: wq_p, c: wq_c },
        wo: CommittedHeads { dev: wo_dev, prover: wo_p, c: wo_c },
        wk: CommittedHeads { dev: wk_dev, prover: wk_p, c: wk_c },
        wv: CommittedHeads { dev: wv_dev, prover: wv_p, c: wv_c },
        gate: CommittedW { dev: gate_dev, prover: gate_p, c: gate_c },
        up: CommittedW { dev: up_dev, prover: up_p, c: up_c },
        down: CommittedW { dev: down_dev, prover: down_p, c: down_c },
    }
}

/// The per-layer field weights the model prover commits (field embeddings of the
/// forward's fp8 weights: the same values the forward consumes).
///
/// `Clone` is for TEST call sites that prove twice off one build. Production
/// callers MOVE it into `prove_model_sound_batch_ckpt`; cloning it there would
/// put back exactly the third residency that parameter's doc removes.
#[derive(Clone)]
pub struct LayerFieldWeights {
    pub wq: Vec<Vec<B>>,
    pub wo: Vec<Vec<B>>,
    pub wk: Vec<Vec<B>>,
    pub wv: Vec<Vec<B>>,
    pub gate: Vec<B>,
    pub up: Vec<B>,
    pub down: Vec<B>,
}

pub fn exponent_ledger(
    x0_frac: u32,
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
) -> crate::scale::ExponentLedger {
    let declared: Vec<DeclaredLayerFracs> = caps.iter().map(declared_layer_fracs).collect();
    exponent_ledger_declared(x0_frac, &declared)
}

/// Build [`LayerLeafFracs`] from the PUBLIC weights the caller handed the
/// forward. Mirrors `resident::model::faithful_inference`'s own leaf reads
/// mechanism-for-mechanism; see the field docs for why up/down differ from the
/// attention projections.
// Secret FP8 weight codes: zeroed on drop via SecretVec (no heap residue).
fn fp8_distinct_codes(w: &[Fp8]) -> Option<zkml_reduction::wipe::SecretVec<Fp8>> {
    use rayon::prelude::*;
    use zkml_reduction::wipe::SecretVec;
    struct MaskWipe([u64; 4]);
    impl Drop for MaskWipe {
        fn drop(&mut self) {
            for x in self.0.iter_mut() {
                // SAFETY: valid aligned slot in stack array.
                unsafe { std::ptr::write_volatile(x, 0) };
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
    }
    let mask = if w.len() < (1 << 14) {
        let mut m = MaskWipe([0u64; 4]);
        for &f in w {
            if f.exp > 15 || f.mantissa > 7 {
                return None;
            }
            let c = ((f.sign as usize) << 7) | ((f.exp as usize) << 3) | (f.mantissa as usize);
            m.0[c >> 6] |= 1u64 << (c & 63);
        }
        m
    } else {
        let m = w
            .par_chunks(1 << 16)
            .map(|ch| {
                let mut m = MaskWipe([0u64; 4]);
                for &f in ch {
                    if f.exp > 15 || f.mantissa > 7 {
                        return None;
                    }
                    let c = ((f.sign as usize) << 7) | ((f.exp as usize) << 3) | (f.mantissa as usize);
                    m.0[c >> 6] |= 1u64 << (c & 63);
                }
                Some(m.0)
            })
            .try_reduce(|| [0u64; 4], |a, b| Some([a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]))?;
        MaskWipe(m)
    };
    let mut out = SecretVec::with_capacity(256);
    for c in 0..256usize {
        if (mask.0[c >> 6] >> (c & 63)) & 1 != 0 {
            out.push(Fp8 { sign: (c >> 7) != 0, exp: ((c >> 3) & 15) as u8, mantissa: (c & 7) as u8 });
        }
    }
    Some(out)
}

pub fn layer_leaf_fracs(lw: &LayerWeights<'_>) -> LayerLeafFracs {
    let ws = lw.scales;
    // Deduplicate valid 8-bit Fp8 codes before the commutative min/max leaf scan.
    let leaf = |w: &[Fp8], s: i32, what: &str| -> u32 {
        let res = match fp8_distinct_codes(w) {
            Some(ref d) => crate::scale::scaled_weight_leaf_frac(d, s),
            None => crate::scale::scaled_weight_leaf_frac(w, s),
        };
        res.unwrap_or_else(|| panic!("MLP {what} weights are not a bounded dyadic leaf"))
            .get()
    };
    let fmt = |w: &[Fp8], s: i32| {
        let qf = match fp8_distinct_codes(w) {
            Some(ref d) => crate::scale::quantized_frac(d),
            None => crate::scale::quantized_frac(w),
        };
        crate::scale::scaled_weight_frac(qf, s).get()
    };
    LayerLeafFracs {
        wq: lw.heads.iter().map(|h| fmt(h.wq, ws.wq)).collect(),
        wo: lw.heads.iter().map(|h| fmt(h.wo, ws.wo)).collect(),
        wk: lw.kv.iter().map(|g| fmt(g.wk, ws.wk)).collect(),
        wv: lw.kv.iter().map(|g| fmt(g.wv, ws.wv)).collect(),
        gate: leaf(lw.wgate, ws.gate, "gate"),
        up: leaf(lw.wup, ws.up, "up"),
        down: leaf(lw.wdown, ws.down, "down"),
        silu: crate::scale::leaf_frac(lw.silu_table)
            .expect("SiLU table is a bounded dyadic leaf")
            .get(),
    }
}

/// F-1 (CC-51): [`layer_leaf_fracs`] at statement byte `stmt`.
///
/// At every byte but exactly `0xF6` this IS [`layer_leaf_fracs`] (same value, same panics, nothing
/// else read). At `0xF6` no weight is read to set a frac: the 7 weight fracs are the fixed F-1
/// table values, and a header scale outside the F-1 range of its kind is REFUSED by name
/// (`NAME_SCALE_OUT_OF_TABLE`) instead of being fitted. `silu` is a public table leaf and stays
/// read off the public table.
pub fn layer_leaf_fracs_at(stmt: u8, layer: usize, lw: &LayerWeights<'_>) -> Result<LayerLeafFracs, String> {
    use zkml_verifier::frac_table_v6::{check_layer_scales_at, fixed_layer_leaves};
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(layer_leaf_fracs(lw));
    }
    let s = lw.scales;
    check_layer_scales_at(stmt, layer, &[s.wq, s.wk, s.wv, s.wo, s.gate, s.up, s.down])?;
    let f1 = fixed_layer_leaves(lw.heads.len(), lw.kv.len());
    Ok(LayerLeafFracs {
        wq: f1.wq,
        wo: f1.wo,
        wk: f1.wk,
        wv: f1.wv,
        gate: f1.gate,
        up: f1.up,
        down: f1.down,
        silu: crate::scale::leaf_frac(lw.silu_table)
            .expect("SiLU table is a bounded dyadic leaf")
            .get(),
    })
}

pub fn layer_field_weights(lw: &LayerWeights<'_>) -> LayerFieldWeights {
    let ws = lw.scales;
    let f = |w: &[Fp8], s: i32| crate::scale::scaled_weight_field(w, s);
    LayerFieldWeights {
        wq: lw.heads.iter().map(|h| f(h.wq, ws.wq)).collect(),
        wo: lw.heads.iter().map(|h| f(h.wo, ws.wo)).collect(),
        wk: lw.kv.iter().map(|g| f(g.wk, ws.wk)).collect(),
        wv: lw.kv.iter().map(|g| f(g.wv, ws.wv)).collect(),
        gate: f(lw.wgate, ws.gate),
        up: f(lw.wup, ws.up),
        down: f(lw.wdown, ws.down),
    }
}

/// NET (2). Recompute every derived exponent: and the RoPE tables: from leaves
/// the verifier holds independently, and refuse any declaration that differs.
///
/// `caps` supplies the DECLARED values (prover-supplied, and the same ones
/// [`exponent_ledger`] binds); `proof` supplies the cast reveals the recomputation
/// reads its intermediate formats off; everything else is verifier-held truth.
/// `proof.layers` is in REDUCTION order (last layer first), `caps` and `leaves`
/// in LAYER order.
///
/// Called by [`verify_model_sound`] BEFORE the ledger is absorbed, so a wrong
/// exponent is refused structurally, before any arithmetic runs.
/// The ONE lifter. Both families build their declarations with it, so neither can
/// validate a field the other does not.
/// `(n_vars, h_op_frac)` for one layer's `mlp.h` operand edge: the whole input
/// to [`zkml_reduction::resident::mlp::sound::committed_h_refusal`], read off a
/// capture rather than off the proof, so the question can be asked before the
/// reverse chain and by `examples/hfrac_preflight.rs` before anything is
/// committed at all.
pub fn h_operand_row(
    cap: &crate::resident::model::faithful_inference::LayerCapture,
) -> (usize, u32) {
    (cap.mlp.h.len().trailing_zeros() as usize, cap.mlp.h_op_frac)
}

pub fn declared_layer_fracs(cap: &crate::resident::model::faithful_inference::LayerCapture) -> DeclaredLayerFracs {
    let ac = &cap.attn_cap;
    DeclaredLayerFracs {
        x: cap.x_frac,
        n1: ac.n1_frac,
        v_pre: ac.v_pre_frac,
        rope_out: ac.rope_out_frac,
        attn: ac.attn_frac,
        avn: ac.avn_frac,
        num: ac.heads.iter().map(|h| h.num_frac).collect(),
        xc: cap.mlp.xc_frac,
        normed_edge: cap.mlp.normed_edge.as_ref().map(|e| (e.frac, e.op_frac)),
        gate: cap.mlp.gate_frac,
        h: cap.mlp.h_frac,
        h_op: cap.mlp.h_op_frac,
        h_s: cap.mlp.h_s,
        h_op_block: cap.mlp.h_op_block,
        out: cap.out_frac,
        x3: cap.x3_frac,
    }
}

pub fn attn_constants_of(cap: &crate::resident::model::faithful_inference::LayerCapture) -> AttnConstantsRef<'_> {
    let ac = &cap.attn_cap;
    AttnConstantsRef {
        c_scale: ac.c_scale,
        rope_c: &ac.rope_c,
        rope_s: &ac.rope_s,
        tables: &ac.tables,
    }
}

#[derive(Clone)]
pub struct LayerCaptureView {
    pub declared: DeclaredLayerFracs,
    pub silu_index: crate::resident::mlp::sound::SiluIndexSpec,
    /// The MLP's SiLU gather table, PROVER-SUPPLIED: held to the caller's
    /// public spec by `silu_specs`, never to itself (the A5 forgery).
    pub table: zkml_reduction::lookup::Table<B>,
    pub c_scale: B,
    pub rope_c: Vec<B>,
    pub rope_s: Vec<B>,
    pub wide_exp: zkml_reduction::wide_exp::WideExpTables<B>,
}

impl LayerCaptureView {
    pub fn of_capture(cap: &crate::resident::model::faithful_inference::LayerCapture) -> Self {
        let ac = &cap.attn_cap;
        Self {
            declared: declared_layer_fracs(cap),
            silu_index: cap.mlp.silu_index_spec(),
            table: cap.mlp.table.clone(),
            c_scale: ac.c_scale,
            rope_c: ac.rope_c.clone(),
            rope_s: ac.rope_s.clone(),
            wide_exp: ac.tables.clone(),
        }
    }

    pub fn constants(&self) -> AttnConstantsRef<'_> {
        AttnConstantsRef {
            c_scale: self.c_scale,
            rope_c: &self.rope_c,
            rope_s: &self.rope_s,
            tables: &self.wide_exp,
        }
    }

    /// The bytes this view retains, in the same buckets
    /// [`crate::resident::model::faithful_inference::capture_bytes`] uses: so the two
    /// can be read side by side and the checkpointing saving is a subtraction.
    pub fn view_bytes(&self, acc: &mut MemAcc) {
        acc.v("capture.view", &self.rope_c);
        acc.v("capture.view", &self.rope_s);
        for t in &self.wide_exp.int_tables {
            acc.v("capture.view", t);
        }
        for t in &self.wide_exp.tables {
            acc.v("capture.view", t);
        }
        acc.v("capture.view", &self.table.inputs);
        acc.v("capture.view", &self.table.outputs);
    }
}

/// NET (2), INFERENCE: [`validate_exponent_rows`] with [`ExponentRows::INFERENCE`].
///
/// `caps` supplies the DECLARED values (prover-supplied, and the same ones
/// [`exponent_ledger`] binds); `proof` supplies the cast reveals the recomputation
/// reads its intermediate formats off; everything else is verifier-held truth.
/// `proof.layers` is in REDUCTION order (last layer first), `caps` and `leaves` in
/// LAYER order.
///
/// Called by [`verify_model_sound`] BEFORE the ledger is absorbed, so a wrong
/// exponent is refused structurally, before any arithmetic runs.
///
/// # The fault mapping
///
/// The shared body raises the superset [`TrainExponentFault`]. With
/// [`ExponentRows::INFERENCE`] the `PublicParam` variant cannot be raised for a
/// mask / `c_scale` / table row (those rows are off), and `RmsParam` cannot be
/// raised at all (`rms` is `None`); `RowScale` and the RoPE-table `PublicParam`
/// can, and are mapped onto the `ExponentFault` shapes this entry point has always
/// returned. Every mapping is a REJECTION mapped to a REJECTION: nothing can turn
/// into an acceptance here.
#[allow(clippy::too_many_arguments)]
pub fn validate_exponents(
    x0_frac: u32,
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
    proof: &ModelSoundProof,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), ExponentFault> {
    if caps.len() != proof.layers.len() {
        return Err(ExponentFault::Arity { layer: 0, what: "per-layer list length" });
    }
    let declared: Vec<DeclaredLayerFracs> = caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> = caps.iter().map(attn_constants_of).collect();
    validate_exponents_declared(
        x0_frac, &declared, &constants, proof,
        &crate::resident::model::sound::LayerSource::Resident(&proof.layers), leaves, rope_cfg, adims,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_logits(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    w_unemb_dev: &crate::gpu_pipeline::DeviceResident<B>,
    unemb_s: Option<u32>,
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    row_scale_bits: Option<u32>,
    logit_rows: Option<&[usize]>,
    // **THE GENERATION-ONLY K/V CACHE**: see
    // [`crate::resident::model::faithful_inference::KvCache`]. `None` on every
    // proving path. A FILL (`pos == None`) is byte-identical to `None` and only
    // records; a STEP (`pos == Some(p)`) requires `dims.n_s_vars == 0`.
    kv_cache: Option<&mut crate::resident::model::faithful_inference::KvCache>,
) -> (Vec<B>, Vec<B>, u32) {
    let (s, dm) = (dims.s(), dims.dm());
    if let Some(rows) = logit_rows {
        assert!(!rows.is_empty(), "a restricted head must ask for at least one logit row");
        assert!(rows.len() <= s, "a restricted head cannot ask for more rows than the window has");
        assert!(
            rows.iter().all(|&r| r < s),
            "every requested logit row is inside the window"
        );
    }
    let mut irs = row_scale_bits.map(crate::resident::model::faithful_inference::InlineRowScales::new);
    let mut reveal_d2h = 0usize;
    let (x_final, x_final_frac) = crate::resident::model::faithful_inference::run_forward_layers(
        p, x0, x0_frac, weights, rope_cfg, dims, &mut reveal_d2h, true, None, irs.as_mut(),
        kv_cache,
    );
    // THE HEAD'S ROW SCALE, from `x_final`: the buffer the head RMSNorm is about
    // to normalize, at the exponent the layer stack just reported. Byte for byte
    // the derivation the prove path runs one statement after its own forward.
    let final_rf: Vec<B> = match irs.as_ref() {
        Some(i) => {
            #[cfg(feature = "cuda_kernels")]
            let dev_r = if i.target_bits != 0
                && zkml_verifier::fasr_next::is_v7zk(
                    zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
                ) {
                crate::resident::model::faithful_inference::rowscale_exact_unshifted_dev(
                    &x_final, s, dm,
                )
                .unwrap_or_else(|e| panic!("{e}"))
            } else {
                None
            };
            #[cfg(not(feature = "cuda_kernels"))]
            let dev_r: Option<Vec<B>> = None;
            if let Some(r) = dev_r {
                r
            } else {
                let xf = p.materialize_secret(&x_final);
                head_row_scales(&xf, crate::scale::Frac(x_final_frac), s, dm, i.target_bits)
            }
        }
        None => final_rf.to_vec(),
    };
    let normed = p.rmsnorm_resident(&x_final, &final_rf, s, dm);
    let normed_s = crate::ozaki_grad::forward_scales_enabled()
        .then(|| crate::scale::leaf_frac(&final_rf).map(|f| f.get() + x_final_frac))
        .flatten();
    // THE HEAD, SOME ROWS OR ALL OF THEM: see the `logit_rows` doc. The
    // restriction is a host GATHER out of `normed` (`s × dm`, O(s·dm): against
    // the `s·dm·V` GEMM it removes), re-adopted as a `2^a_row_vars`-row operand.
    let logits_dev = match logit_rows {
        Some(rows) => {
            let n = p.materialize_secret(&normed);
            let a_row_vars = rows.len().next_power_of_two().trailing_zeros() as usize;

            let a: Vec<B> = (0..1usize << a_row_vars)
                .flat_map(|i| {
                    let r = rows[if i < rows.len() { i } else { 0 }];
                    n[r * dm..(r + 1) * dm].iter().copied()
                })
                .collect();
            let a = p.adopt_resident_base(a);
            p.witness_gemm_scaled(
                &a, w_unemb_dev, normed_s, unemb_s, a_row_vars, dims.n_model_vars,
                dims.n_vocab_vars,
            )
        }
        None => p.witness_gemm_scaled(
            &normed, w_unemb_dev, normed_s, unemb_s, dims.n_s_vars, dims.n_model_vars,
            dims.n_vocab_vars,
        ),
    };
    // This transfer does not make the logits public statement data.
    let mut logits = p.materialize_secret(&logits_dev).into_public_vec();
    // DROP THE PAD ROWS. `logits` is `rows.len() · vocab` for a restricted head,
    // which is what the doc promises and what the one-row callers'
    // `debug_assert_eq!(logits.len(), vocab)` reads.
    if let Some(rows) = logit_rows {
        logits.truncate(rows.len() * dims.vocab());
    }
    (logits, final_rf, x_final_frac)
}

#[allow(clippy::too_many_arguments)]
pub fn generate_greedily(
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    w_embed_f: &[B],
    w_unemb_f: &[B],
    prompt: &[usize],
    prompt_len: usize,
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    row_scale_bits: Option<u32>,

    eos_ids: &[usize],
    on_token: &dyn Fn(usize, f64),
) -> (Vec<usize>, Vec<usize>) {
    let s = dims.s();
    let mut ids = generation_window(prompt, prompt_len, dims, w_embed_f);

    let mut p = GpuPipeline::new_lazy_from_env();
    let unemb_s = crate::ozaki_grad::forward_scales_enabled()
        .then(|| crate::scale::leaf_frac(w_unemb_f).map(|f| f.get()))
        .flatten();
    let w_unemb_dev = p.upload_base(w_unemb_f);
    let response = generate_into(
        &mut p, &mut ids, prompt_len - 1..s, x0_frac, weights, w_embed_f, &w_unemb_dev, unemb_s,
        w_unemb_f, final_rf, rope_cfg, dims, row_scale_bits, eos_ids, on_token,
    );
    (ids, response)
}

fn generation_window(
    prompt: &[usize],
    prompt_len: usize,
    dims: InferenceDims,
    w_embed_f: &[B],
) -> Vec<usize> {
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    assert_eq!(prompt.len(), s, "one prompt id per sequence position");
    assert!((1..=s).contains(&prompt_len), "1 <= prompt_len <= seq_len");
    assert_eq!(w_embed_f.len(), dm * vocab, "the embedding table is dm x vocab");
    let mut ids = prompt.to_vec();
    for i in ids.iter_mut().skip(prompt_len) {
        *i = 0;
    }
    ids
}

/// `x0` IS the gather of `ids` out of the embedding table: the identity
/// `prove_embed_gather` reduces to, and the reason moving an id keeps the window
/// provable.
fn gather_x0(ids: &[usize], w_embed_f: &[B], dims: InferenceDims) -> Vec<B> {
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| w_embed_f[k * vocab + ids[i]])
        .collect()
}

/// **THE GREEDY LOOP ITSELF**, on a pipeline the CALLER owns, over the positions
/// the caller names, feeding each argmax back into the caller's `ids`.
///
/// One spelling, two drivers: [`generate_greedily`] (its own pipeline, all `R`
/// positions) and the prover under [`SeqInput::generate`] (the prover's
/// pipeline, the first `R-1`, with its own capturing forward as step `R`). A
/// second copy would make the gates about the copy.
#[allow(clippy::too_many_arguments)]
fn generate_into(
    p: &mut GpuPipeline,
    ids: &mut [usize],
    positions: std::ops::Range<usize>,
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    w_embed_f: &[B],
    w_unemb_dev: &crate::gpu_pipeline::DeviceResident<B>,
    unemb_s: Option<u32>,
    w_unemb_f: &[B],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    row_scale_bits: Option<u32>,
    eos_ids: &[usize],
    on_token: &dyn Fn(usize, f64),
) -> Vec<usize> {
    let (s, vocab) = (dims.s(), dims.vocab());
    let w_unemb_frac = crate::scale::leaf_frac(w_unemb_f)
        .expect("the unembedding is a bounded dyadic leaf by construction")
        .get();
    let mut response = Vec::with_capacity(positions.len());

    let mut cache = crate::resident::model::faithful_inference::kv_gen_enabled()
        .then(|| crate::resident::model::faithful_inference::KvCache::new(dims));
    // A STEP's window is ONE row; the cache carries the key axis.
    let dims_row = InferenceDims { n_s_vars: 0, ..dims };
    let mut n_step = 0usize;
    for (step, pos) in positions.enumerate() {
        let t_tok = std::time::Instant::now();
        let stepping = cache.is_some() && step > 0;
        n_step += usize::from(stepping);
        if let Some(c) = cache.as_mut() {
            c.pos = stepping.then_some(pos);
        }

        let (logits, rf, x_final_frac) = if stepping {
            // THE INCREMENTAL STEP. Same kernels, same rounding, one row: `x0` is
            // the embedding row of `ids[pos]`, the row scales are the SUPPLIED
            // row `pos` (or derived from this one row), and the attention reads
            // the padded cache. `logit_rows = Some(&[0])` because the window IS the
            // row.
            let x0 = gather_x0(&ids[pos..=pos], w_embed_f, dims_row);
            let row_w: Vec<LayerWeights<'_>> = weights
                .iter()
                .map(|l| LayerWeights {
                    heads: l
                        .heads
                        .iter()
                        .map(|h| crate::resident::attn::block::HeadW { wq: h.wq, wo: h.wo })
                        .collect(),
                    kv: l
                        .kv
                        .iter()
                        .map(|k| crate::resident::attn::block::KvW { wk: k.wk, wv: k.wv })
                        .collect(),
                    wgate: l.wgate,
                    wup: l.wup,
                    wdown: l.wdown,
                    silu_table: l.silu_table,
                    attn_r: &l.attn_r[pos..=pos],
                    mlp_rf: &l.mlp_rf[pos..=pos],
                    scales: l.scales,
                })
                .collect();
            forward_logits(
                p, &x0, x0_frac, &row_w, w_unemb_dev, unemb_s, &final_rf[pos..=pos], rope_cfg,
                dims_row, row_scale_bits, Some(&[0usize][..]), cache.as_mut(),
            )
        } else {
            let x0 = gather_x0(ids, w_embed_f, dims);
            forward_logits(
                p, &x0, x0_frac, weights, w_unemb_dev, unemb_s, final_rf, rope_cfg, dims,
                row_scale_bits, Some(std::slice::from_ref(&pos)), cache.as_mut(),
            )
        };
        debug_assert_eq!(logits.len(), vocab, "the row arm returns one logit row");
        let t = crate::resident::head::sound::row_argmax(
            &logits, if stepping { rf[0] } else { rf[pos] }, x_final_frac, w_unemb_frac,
        )
        .expect(
            "every generated logits row must decode at `x_final_frac + leaf_frac(W_unemb)` — if \
             it does not, the row is past the mantissa budget and no proof of it could verify",
        );
        response.push(t);
        on_token(t, t_tok.elapsed().as_secs_f64());
        // **STOP AT EOS, INCLUSIVE.** The token is claimed: it is the last
        // claimed position: and nothing past it is generated or claimed. The
        // rest of the window keeps the pad id `generation_window` wrote, so it
        // is still FED and still committed; it is simply not part of the span.
        // The `.zkp` is admissible because `OutputClaim::span_ends_legally`
        // licenses a short span that ends on one of these tokens.
        //
        // NOT fed back either: a token that ends the answer has no successor in
        // the claim, and feeding it would make the pad tail a continuation of
        // something the span does not cover.
        if eos_ids.contains(&t) {
            break;
        }
        // FEED IT BACK. The last generated token has no position left in the
        // window: it is the one a proof binds by argmax alone.
        if pos + 1 < s {
            ids[pos + 1] = t;
        }
    }

    let (h_window, h_step) = (dims.n_s_vars + dims.n_ff_vars, dims.n_ff_vars);
    let gate = zkml_reduction::cast::committed_cast_min_vars();
    // Only the CACHED arm runs one-row forwards, so only it can straddle.
    let straddles = cache.is_some() && (h_window >= gate) != (h_step >= gate);
    eprintln!(
        "[GENARM] kv_gen={} forwards={} : {} | mlp.h n_vars window 2^{h_window}{} \
         (committed-cast gate 2^{gate}) -> {}",
        u8::from(cache.is_some()),
        response.len(),
        if cache.is_some() {
            format!("1 FILL (full window) + {n_step} STEP (1 row)")
        } else {
            format!("{} FULL (full window)", response.len())
        },
        if cache.is_some() { format!(", step 2^{h_step}") } else { String::new() },
        if straddles {
            "ARMS DIFFER: the STEP forwards took a different cast arm from the prefill the \
             proof is about"
        } else {
            "one arm"
        },
    );
    response
}

struct ExtraScrubGuard(Vec<(u64, Vec<B>)>);

impl ExtraScrubGuard {
    fn push(&mut self, item: (u64, Vec<B>)) {
        self.0.push(item);
    }
    fn extend(&mut self, items: Vec<(u64, Vec<B>)>) {
        self.0.extend(items);
    }
    fn as_vec_mut(&mut self) -> &mut Vec<(u64, Vec<B>)> {
        &mut self.0
    }
    fn into_inner(mut self) -> Vec<(u64, Vec<B>)> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for ExtraScrubGuard {
    fn drop(&mut self) {
        for (_, v) in &mut self.0 {
            zkml_reduction::wipe::scrub_vec(v);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound(
    pcs: &LigeroPcs,
    x0: &[B],
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    // **BY VALUE, NOT BORROWED**: see `prove_model_sound_batch_ckpt`'s `field_w`.
    // The caller hands the field weights over and stops holding them.
    field_w: Vec<LayerFieldWeights>,

    w_embed_f: Vec<B>,
    ids: &[usize],
    prompt_len: usize,
    w_unemb_f: Vec<B>,
    final_rf: &[B],
    attn_r: &[Vec<B>],
    mlp_rf: &[Vec<B>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    // See [`SeqInput::row_scale_bits`]. `None` = the caller's `final_rf` /
    // `attn_r` / `mlp_rf` are used verbatim, which is every pre-existing caller.
    row_scale_bits: Option<u32>,
) -> ModelSoundOutcome {
    let seq = SeqInput {
        x0, weights, final_rf, attn_r, mlp_rf, ids, prompt_len, row_scale_bits,
        // NO EOS STOP. This entry point claims the window it is handed, whole;
        // the truncating door is `prove_model_sound_batch` with a non-empty
        // `SeqInput::eos_ids`.
        eos_ids: &[],
        // This entry point PROVES A WINDOW IT IS HANDED. The generating door is
        // `prove_model_sound_batch` with `SeqInput::generate` set: `zkml_prove_to_file`
        // is the only caller, and keeping it out of here leaves ten call sites unmoved.
        generate: None,
    };
    let (mut outs, committed) = prove_model_sound_batch(
        pcs, &[seq], x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy,
    );
    let mut out = outs.pop().expect("one sequence in, one outcome out");
    out.committed = committed;
    out
}

/// One sequence's side of a batched inference prove: everything that is a
/// function of THIS sequence's activations.
///
/// The split is not arbitrary: it is exactly where the batch economy lives. The
/// committed tensors (`field_w`, `w_unemb_f`) are the model and are IDENTICAL
/// across the batch; `attn_r` / `mlp_rf` / `final_rf` are RMSNorm row scales
/// derived from the activations
/// ([`crate::resident::model::faithful_inference::derive_inference_row_scales`]) and
/// `weights` differs across the batch only because those row scales are threaded
/// through it.
///
/// The TOKEN BINDING is per-sequence on both ends and lives here: `ids` is THIS
/// prompt (`x0` must be its gather out of the SHARED embedding table: see
/// [`prove_model_sound_batch`]'s `w_embed_f`), and `prompt_len` names WHERE
/// THIS sequence's response starts: the head reveals and derives an argmax
/// claim for every row from `prompt_len - 1` on. The embedding TABLE is the
/// model and is hoisted; the ids and the prompt length are the sequence and are
/// not.
pub struct SeqInput<'a> {
    pub x0: &'a [B],
    pub weights: &'a [LayerWeights<'a>],
    pub final_rf: &'a [B],
    pub attn_r: &'a [Vec<B>],
    pub mlp_rf: &'a [Vec<B>],

    pub ids: &'a [usize],
    /// **THE PROMPT LENGTH.** The head reveals and argmaxes every row from
    /// `prompt_len - 1` to `seq_len - 1`: `R = seq_len - prompt_len + 1` of
    /// them: and the response is the teacher-forced greedy continuation the
    /// forward already produced. `prompt_len = seq_len` is the one-row claim.
    pub prompt_len: usize,

    pub row_scale_bits: Option<u32>,

    pub eos_ids: &'a [usize],

    pub generate: Option<&'a dyn Fn(usize, f64)>,
}

#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    // ponytail: env-read so the prototype touches one file and no call site;
    // `prove_model_sound_batch_ckpt` is the explicit door the FS gate uses.
    prove_model_sound_batch_sv(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_sv(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    sb13: Option<&[u8]>,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    let ckpt = zkml_reduction::runtime::flag("ZKML_CKPT");
    prove_model_sound_batch_spill_sv(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, ckpt,
        layer_spill_dir().as_deref(), hiding_from_env(), sb13,
    )
}

/// [`prove_model_sound_batch`] with **activation checkpointing** stated rather
/// than read off the environment: see the `ckpt` doc inside the body.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_ckpt(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,

    field_w: Vec<LayerFieldWeights>,

    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    ckpt: bool,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    prove_model_sound_batch_spill(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, ckpt, None,
        hiding_from_env(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_spill(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    ckpt: bool,
    spill_dir: Option<&std::path::Path>,
    hiding: zkml_verifier::sound_inference::HidingPolicy,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    prove_model_sound_batch_spill_sv(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, ckpt,
        spill_dir, hiding, None,
    )
}

/// B4: adopt the registered SB14 tokenizer digest for the head screen at 0xF6 (fail closed
/// if unset or custom-wrong; never read from the proof; inert on all other 255 bytes).
struct V6TokenizerDigestGuard(Option<[u8; 32]>);

impl V6TokenizerDigestGuard {
    fn adopt(n_vocab_vars: usize) -> Self {
        let prev = zkml_reduction::resident::head::sound::v6zk_tokenizer_digest();
        if prev.is_none()
            && n_vocab_vars == zkml_verifier::registration_v4::v6zk::N_VOCAB_VARS_V6
            && zkml_verifier::fasr_next::is_v6zk(
                zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
            )
        {
            zkml_reduction::resident::head::sound::set_v6zk_tokenizer_digest(Some(
                zkml_verifier::registration_v4::v6zk::TOKENIZER_DIGEST_OF_RECORD,
            ));
        }
        V6TokenizerDigestGuard(prev)
    }
}

impl Drop for V6TokenizerDigestGuard {
    fn drop(&mut self) {
        zkml_reduction::resident::head::sound::set_v6zk_tokenizer_digest(self.0);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_spill_sv(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    ckpt: bool,
    spill_dir: Option<&std::path::Path>,
    // **WHICH COMMITMENT CLASSES HIDE**, stated rather than read off the
    // environment: the same door `ckpt` and `spill_dir` have. It reaches two
    // places: the commit calls below (`hiding.weights()` / `hiding.x0()`), and
    // `verifier_boundary::statement_of`, which does NOT take it as a parameter
    // but reads it back off the commitments this produced, so the published
    // policy cannot drift from the pads actually drawn.
    hiding: zkml_verifier::sound_inference::HidingPolicy,
    // `SB13` at statement version 3, absorbed first; `None` at version 2.
    sb13: Option<&[u8]>,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    assert!(!seqs.is_empty(), "a batch has at least one sequence");
    // P1-5: the S4-01 split contexts of an aborted proof never reach this one; dropped on every exit.
    let _s401_scope = crate::resident::reduce::s401::ProveScope::enter();
    let _c6_scope = crate::gpu1to1::t39b_c6_notes::C6NoteScope::enter();
    // F-1 (CC-51, G7): at exactly 0xF6 the x0 frac must be the table value (no other byte reads it).
    if let Err(e) = zkml_verifier::frac_table_v6::check_x0_frac_at(zkml_reduction::skel::stmt_version(), x0_frac) {
        panic!("REFUSED {e}");
    }
    if let Some(m) = zkml_reduction::runtime::fwd_lazy_exp_refusal(
        crate::v4_route::flag_open_only("ZKML_FWD_LAZY_EXP"),
        zkml_reduction::runtime::wit_dev_mode(),
    ) {
        panic!("{m}");
    }
    // Refuses a bad ZKML_SELFCHECK value before any work.
    let selfcheck = crate::resident::model::selfcheck::mode();
    if hiding.activations() {
        if let Some(msg) =
            zkml_reduction::resident::reduce::activation_width_refusal(dims.n_s_vars, dims.n_dim_vars)
        {
            panic!("{msg}");
        }
    }
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    let (ns, nm, nd, nf) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars);
    let hdims = HeadDims { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: dims.n_vocab_vars };
    let ldims = LayerDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf };
    let adims = AttnHalfDims {
        n_s_vars: ns,
        n_model_vars: nm,
        n_dim_vars: nd,
        n_q_heads: dims.n_q_heads,
        n_kv_heads: dims.n_kv_heads,
    };

    let mut p = GpuPipeline::new();
    p.set_lazy_mirror(lazy);

    assert!(
        !p.is_timing_only(),
        "sound resident inference cannot run under ZKML_TIMING_ONLY: it stubs every O(2^n) \
         mirror with zeros, so the model would be proven over placeholders and the proof \
         would still verify. Unset ZKML_TIMING_ONLY."
    );

    ledger_mark(&p, "phase.start");
    crate::profile::phase_mark("phase.start");
    crate::profile::mem_mark("phase.start");

    let mut gen_x0: Vec<B> = Vec::new();
    let mut gen_ids: Vec<usize> = Vec::new();
    let mut generated: Option<Vec<usize>> = None;
    let mut gen_secs = 0.0f64;
    if let Some(on_token) = seqs[0].generate {
        let seq = &seqs[0];
        assert_eq!(
            seqs.len(),
            1,
            "generate-mode is ONE sequence, not a batch: the batch axis shares only the weight \
             commitments, and B independent generations would be B independent greedy loops \
             with nothing shared between them"
        );
        assert!(
            seq.prompt_len < s,
            "SeqInput::generate at prompt_len == seq_len has NOTHING to generate — the response \
             is positions `prompt_len..seq`, and its first token is the argmax at `prompt_len - 1`"
        );
        let t_gen = std::time::Instant::now();
        gen_ids = generation_window(seq.ids, seq.prompt_len, dims, &w_embed_f);
        let unemb_s = crate::ozaki_grad::forward_scales_enabled()
            .then(|| crate::scale::leaf_frac(&w_unemb_f).map(|f| f.get()))
            .flatten();
        let w_unemb_dev = p.upload_base(&w_unemb_f);
        // `prompt_len-1 .. s-1`: `R-1` steps. The one that is missing is the
        // argmax at `s-1`, and that is the claim the capturing forward makes.
        generated = Some(generate_into(
            &mut p,
            &mut gen_ids,
            seq.prompt_len - 1..s - 1,
            x0_frac,
            seq.weights,
            &w_embed_f,
            &w_unemb_dev,
            unemb_s,
            &w_unemb_f,
            seq.final_rf,
            rope_cfg,
            dims,
            seq.row_scale_bits,
            seq.eos_ids,
            on_token,
        ));
        gen_x0 = gather_x0(&gen_ids, &w_embed_f, dims);
        // Hand the commit a pipeline with nothing pinned: see above.
        p.invalidate_weights();
        gen_secs = t_gen.elapsed().as_secs_f64();
    }

    let t_wcommit = std::time::Instant::now();
    // A multi-layer full-layer proof keeps no device copy of a committed
    // message: its openings use the host arm (device room for the C2' commit).
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    crate::gpu1to1::k2::host_store::set_drop_device_msg(
        zkml_reduction::skel::stages().full && dims.n_layers > 1,
    );
    let nv_wcommit = crate::nvtx::range("commit");
    // THE EMBEDDING TABLE, committed exactly like the unembedding: same shape,
    // same layout, one more root. It is a SEPARATE commitment and not a reuse of
    // `w_unemb`: `tie_word_embeddings` is a per-checkpoint fact, and on the real
    // checkpoint the embedding the forward reads is not the fp8 operand the
    // unembedding GEMM contracts.
    //
    // HOISTED with the other `7·L + 1` weight commitments, and it belongs here for
    // exactly the same reason: `E` is the MODEL, identical for every sequence in
    // the batch. What is per-sequence about the input binding is the PROMPT: the
    // ids, the `x0` commit, the gather argument and its opening: and all four stay
    // inside the loop below.
    let w_embed = commit_w(pcs, &mut p, w_embed_f, nm + dims.n_vocab_vars, hiding.weights());
    // Read before the table moves: at version 4 the port commits nothing and
    // the prover state holds no message to read it from.
    let w_unemb_leaf_frac = GpuPipeline::leaf_reading_dedup(&w_unemb_f)
        .map(|r| r.frac())
        .or_else(|| crate::scale::leaf_frac(&w_unemb_f))
        .expect("the unembedding is a bounded dyadic leaf by construction")
        .get();
    // F-1 (CC-51, G7): at exactly 0xF6 the declared frac is the table value and a fit above the
    // table refuses by name; every other byte keeps the fitted frac.
    let w_unemb_leaf_frac = zkml_verifier::frac_table_v6::unemb_declared_frac_at(
        zkml_reduction::skel::stmt_version(),
        w_unemb_leaf_frac,
    )
    .unwrap_or_else(|e| panic!("REFUSED {e}"));
    let w_unemb = commit_w(pcs, &mut p, w_unemb_f, nm + dims.n_vocab_vars, hiding.weights());
    // SEVEN commitments per layer. The four attention projections are each
    // committed ONCE over their heads concatenated (`commit_heads`) rather than
    // once per head, which is what lets the four fused openings replace
    // `2·n_q + 2·n_kv` of them; the 3 MLP projections at `nm + nf` were already
    // one apiece and still batch into one device round trip.
    //
    // `into_iter`, NOT `iter`: each layer's `LayerFieldWeights` is DROPPED at the
    // end of its own iteration, so the caller's copy is gone before the next
    // layer's commit allocates. See the `field_w` parameter doc.
    #[allow(unused_mut)]
    let mut committed: Vec<LayerCommitted> = field_w
        .into_iter()
        .map(|lw| commit_layer_weights(pcs, &mut p, lw, nm, nd, nf, hiding.weights()))
        .collect();
    drop(nv_wcommit);
    let w_commit_t = t_wcommit.elapsed().as_secs_f64();
    #[cfg(feature = "skel")]
    crate::skel::full::mem_mark(0, "W committed");

    let mut outcomes: Vec<ModelSoundOutcome> = Vec::with_capacity(seqs.len());
    for (bi, seq) in seqs.iter().enumerate() {
        // Register devpool hook before `forward` and `commit_boundary` so forward
        // allocations use s2pool; scrubs kept state on sequence end or abort.
        #[cfg(feature = "skel")]
        let _proof_guard = crate::skel::full::ProofGuard::new();
        // 1:1 port (K2): the owner end of this sequence's mirror entries.
        #[cfg(feature = "cuda_kernels")]
        let _mirror_seq = crate::gpu1to1::mirror::scope("prove.seq");
        let (x0, weights, final_rf, attn_r, mlp_rf) =
            (seq.x0, seq.weights, seq.final_rf, seq.attn_r, seq.mlp_rf);
        let (ids, prompt_len) = (seq.ids, seq.prompt_len);
        // E-18 (7): the (c2) logit-row map holds for R = 1 only.
        if crate::v4_route::c2_on() && prompt_len != s {
            panic!("REFUSED: logit row claims more than 1 position in a private-weights statement");
        }
        let mut timings = SoundTimings::default();

        let (x0, ids): (&[B], &[usize]) = match &generated {
            Some(_) => (&gen_x0, &gen_ids),
            None => (x0, ids),
        };
        timings.generate = if bi == 0 { gen_secs } else { 0.0 };
        // Sequence 0's `phase.start` was marked before the shared weight commit, so
        // its `setup.commit` leaf window covers the weight commit exactly as the
        // single-sequence path always did. Every later sequence restarts the window.
        if bi > 0 {
            crate::profile::phase_mark("phase.start");
        }
        let t_commit = std::time::Instant::now();
        let nv_commit = crate::nvtx::range("commit");
        let (x0_prover, x0_c): (LigeroProverState<B>, LigeroCommitment) =
            commit_evals(pcs, x0, ns + nm, hiding.x0());

        // The transcript seed: EVERY commitment, in a fixed canonical order.
        let mut roots: Vec<&LigeroCommitment> = vec![&x0_c, &w_embed.c, &w_unemb.c];
        for lc in &committed {
            for c in [&lc.wq.c, &lc.wo.c, &lc.wk.c, &lc.wv.c] {
                roots.push(c);
            }
            roots.push(&lc.gate.c);
            roots.push(&lc.up.c);
            roots.push(&lc.down.c);
        }
        // The shared weight commit is charged ONCE, to sequence 0: see the fn doc.
        timings.commit =
            t_commit.elapsed().as_secs_f64() + if bi == 0 { w_commit_t } else { 0.0 };
        drop(nv_commit);
        crate::profile::phase_mark("setup.commit");
        crate::profile::mem_mark("setup.commit");

        #[cfg(feature = "cuda_kernels")]
        let (layer_w_match, layer_w_leaves): (Vec<bool>, Vec<Option<[crate::scale::LeafReading; 3]>>) =
            if p.skip_witness_oracle() && committed.len() == weights.len() {
                use rayon::prelude::*;
                let pairs: Vec<(bool, Option<[crate::scale::LeafReading; 3]>)> = committed
                    .par_iter()
                    .zip(weights.par_iter())
                    .map(|(c, w)| {
                        let ok = c.matches_weights(w);
                        let leaves = if ok { c.mlp_leaf_readings_par() } else { None };
                        (ok, leaves)
                    })
                    .collect();
                pairs.into_iter().unzip()
            } else {
                (vec![false; weights.len()], vec![None; weights.len()])
            };
        let t_fwd = std::time::Instant::now();
        let nv_fwd = crate::nvtx::range("forward");
        let mut caps = Vec::with_capacity(dims.n_layers);
        let mut reveal_d2h = 0usize;
        // ACTIVATION CHECKPOINTS: one host `x_l` (`s × d_model`) and one
        // `DeclaredLayerFracs` per layer. Empty unless `ckpt`.
        let mut ckpts: Vec<(zkml_reduction::wipe::SecretVec<B>, u32)> = Vec::new();
        let mut declared: Vec<DeclaredLayerFracs> = Vec::new();
        // The single layer's capture, kept so P2 and the reverse chain skip the redo.
        let mut kept_cap = crate::resident::model::faithful_inference::ScrubCaps::default();
        // `(n_vars, h_op_frac)` per layer: the committed-`mlp.h` pre-flight's
        // whole input. Collected on BOTH arms because `ckpt` drops the captures.
        let mut h_rows: Vec<(usize, u32)> = Vec::new();
        // **THE ROW SCALES, DERIVED BY THE FORWARD THAT IS BEING PROVEN.**
        // `Some` deletes `derive_inference_row_scales`'s shadow forward outright ,
        // see [`crate::resident::model::faithful_inference::InlineRowScales`] for why the
        // values are bit-identical to the ones that shadow forward produced, and
        // therefore why the Fiat–Shamir fingerprint does not move.
        let mut irs = seq
            .row_scale_bits
            .map(crate::resident::model::faithful_inference::InlineRowScales::new);
        let mut derived_final_rf: Option<Vec<B>> = None;
        let (x_final, normed, logits) = crate::profile::timed("fwd.total", || {
            let (x_final, x_final_frac) = if ckpt {
                // THE CHECKPOINTED FORWARD. Same arithmetic, layer at a time,
                // keeping only the layer INPUT and the exponents the ledger
                // absorbs; the O(H·s²) capture is dropped at the end of each
                // iteration and REBUILT from `x_l` when the chain reaches layer
                // `l`. `run_forward_layers` already accepts a one-element slice
                // (the row-scale derivation drives it that way), which is why
                // this needs no new forward entry point: but it keys the weight
                // registry off `weight_site_layer + local index`, so the model
                // layer has to be stated or layer 0's weights are served to
                // every layer.
                // The capture here is read for its fracs only; the redo rebuilds it whole.
                let _light = crate::gpu1to1::flags::CapLight::on(
                    dims.n_layers > 1 && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wfa),
                );
                let mut cur = zkml_reduction::wipe::SecretVec::new(x0.to_vec());
                let mut cur_dev: Option<crate::gpu_pipeline::DeviceResident<B>> = None;
                let mut fr = x0_frac;
                // Restore whatever base the CALLER had, not 0: the same
                // save/restore `run_forward_layers` does around its own loop,
                // because this function nests inside somebody else's.
                let site_base = p.weight_site_layer();
                for l in 0..dims.n_layers {
                    let mut one = crate::resident::model::faithful_inference::ScrubCaps::default();
                    p.set_weight_site_layer(site_base + l);
                    #[cfg(feature = "cuda_kernels")]
                    if layer_w_match[l] {
                        committed[l].seed_pipeline_weights(&mut p, site_base + l, weights[l].scales, layer_w_leaves[l]);
                    }
                    let (nx, nf) = crate::resident::model::faithful_inference::run_forward_layers_with_dev(
                        &mut p, &cur, cur_dev.take(), fr, &weights[l..=l], rope_cfg, dims, &mut reveal_d2h, true,
                        Some(&mut one.0),
                        // Layer at a time, so the derived scales accumulate in
                        // LAYER ORDER exactly as the whole-stack call below.
                        irs.as_mut(),
                        None,
                    );
                    ckpts.push((cur, fr));
                    declared.push(declared_layer_fracs(&one[0]));
                    h_rows.push(h_operand_row(&one[0]));
                    if dims.n_layers == 1 {
                        kept_cap = std::mem::take(&mut one);
                    }
                    fr = nf;
                    if l + 1 < dims.n_layers {
                        cur = p.materialize_secret(&nx).into_secret_vec();
                        cur_dev = Some(nx);
                    } else {
                        cur = zkml_reduction::wipe::SecretVec::new(Vec::new());
                        cur_dev = Some(nx);
                    }
                }
                p.set_weight_site_layer(site_base);
                let x_final = cur_dev.unwrap_or_else(|| p.upload_base(&cur));
                (x_final, fr)
            } else {
                crate::resident::model::faithful_inference::run_forward_layers(

                    &mut p, x0, x0_frac, weights, rope_cfg, dims, &mut reveal_d2h, true,
                    Some(&mut caps),
                    irs.as_mut(),
                    None,
                )
            };
            // THE HEAD'S ROW SCALE, from `x_final`: the buffer the head RMSNorm is
            // about to normalize, at the exponent the layer stack just reported.
            // The shadow forward derived it from the identical `(buffer, frac)`
            // pair one statement after its own loop ended.
            derived_final_rf = irs.as_ref().map(|i| {
                #[cfg(feature = "cuda_kernels")]
                if i.target_bits != 0
                    && zkml_verifier::fasr_next::is_v7zk(
                        zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
                    )
                {
                    if let Some(r) =
                        crate::resident::model::faithful_inference::rowscale_exact_unshifted_dev(
                            &x_final, s, dm,
                        )
                        .unwrap_or_else(|e| panic!("{e}"))
                    {
                        return r;
                    }
                }
                let xf = p.materialize_secret(&x_final);
                head_row_scales(&xf, crate::scale::Frac(x_final_frac), s, dm, i.target_bits)
            });
            let final_rf: &[B] = derived_final_rf.as_deref().unwrap_or(final_rf);
            let normed = p.rmsnorm_resident(&x_final, final_rf, s, dm);

            let scales_on = crate::ozaki_grad::forward_scales_enabled();
            let unemb_s = scales_on
                .then_some(w_unemb_leaf_frac);
            let normed_s = scales_on
                .then(|| crate::scale::leaf_frac(final_rf).map(|f| f.get() + x_final_frac))
                .flatten();
            let logits_dev = p.witness_gemm_scaled(
                &normed, &w_unemb.dev, normed_s, unemb_s, ns, nm, dims.n_vocab_vars,
            );
            // The full host allocation leaves its erasing owner here.
            let logits = p.materialize_secret(&logits_dev).into_public_vec();
            (x_final, normed, logits)
        });
        if !ckpt {
            declared = caps.iter().map(declared_layer_fracs).collect();
            h_rows = caps.iter().map(h_operand_row).collect();
        }

        for (l, &(nv, f)) in h_rows.iter().enumerate() {
            if let Some(msg) =
                zkml_reduction::resident::mlp::sound::committed_h_refusal(Some(l), nv, f)
            {
                panic!("{msg}");
            }
        }
        // ---- INLINE MODE: adopt the scales the forward just derived ------------
        //
        // Everything downstream: the layer reductions, the head, and the three
        // plaintext row-scale fields of the proof: reads these, and `weights` has
        // to be rebuilt with them too: under `ZKML_CKPT=1` the prove loop RE-RUNS
        // layer `l` from its checkpoint through `&weights[l..=l]` (the "THE
        // RECOMPUTE" block below), and a recompute against the caller's
        // PLACEHOLDER scales would produce a different capture and a different
        // transcript. The recompute is deliberately left on the SUPPLY path
        // (`inline_rs = None`) rather than re-deriving: derive-once-reuse is what
        // makes the checkpointed arm bit-identical to the unchecked one, which is
        // what `ckpt_is_fs_neutral` asserts.
        let derived_weights: Option<Vec<LayerWeights<'_>>> = irs.as_ref().map(|i| {
            assert_eq!(i.attn_r.len(), dims.n_layers, "one derived attn scale per layer");
            assert_eq!(i.mlp_rf.len(), dims.n_layers, "one derived mlp scale per layer");
            weights
                .iter()
                .enumerate()
                .map(|(l, w)| LayerWeights {
                    heads: w.heads.iter().map(|h| crate::resident::attn::block::HeadW { wq: h.wq, wo: h.wo }).collect(),
                    kv: w.kv.iter().map(|k| crate::resident::attn::block::KvW { wk: k.wk, wv: k.wv }).collect(),
                    wgate: w.wgate,
                    wup: w.wup,
                    wdown: w.wdown,
                    silu_table: w.silu_table,
                    attn_r: &i.attn_r[l],
                    mlp_rf: &i.mlp_rf[l],
                    scales: w.scales,
                })
                .collect()
        });
        let weights: &[LayerWeights<'_>] = derived_weights.as_deref().unwrap_or(weights);
        let attn_r: &[Vec<B>] = irs.as_ref().map_or(attn_r, |i| &i.attn_r);
        let mlp_rf: &[Vec<B>] = irs.as_ref().map_or(mlp_rf, |i| &i.mlp_rf);
        let final_rf: &[B] = derived_final_rf.as_deref().unwrap_or(final_rf);
        timings.forward = t_fwd.elapsed().as_secs_f64();
        drop(nv_fwd);
        ledger_mark(&p, "fwd.witness");
        crate::profile::phase_mark("fwd.witness");
        crate::profile::mem_mark("fwd.witness");

        // ---- the chain ----
        let t_prove = std::time::Instant::now();
        let nv_prove = crate::nvtx::range("PROVE");
        // **THE COMMITTED ROW SCALES** (`ZKML_COMMITTED_ROWSCALE`, class S,
        // default 0: `zkml_reduction::committed_rowscale`). ONE commitment over
        // the slot-major concatenation of all `2L+1` vectors; the three PROOF
        // fields go out EMPTY and the `2L+2` per-site claims are discharged by
        // one batch and ONE opening below.
        //
        // HIDING IFF `x0` HIDES, and the bit is the statement's own: the row
        // scales are a function of the PROMPT, so a private prompt needs them
        // padded and an open-weights public-prompt run does not
        // (`HidingPolicy::X0`). `hiding.x0()` is the same read `x0`'s own commit
        // does four hundred lines up, so prover and auditor cannot drift.
        let rowscale_on = zkml_reduction::committed_rowscale::committed_rowscale_on();
        let rowscale_nsv = zkml_reduction::committed_rowscale::n_slot_vars(dims.n_layers);
        // The hiding arm buys zero variables until the pad is a promise the shape
        // can keep: DERIVED, and by the auditor too. See `n_pad_vars`.
        let rowscale_npv = zkml_reduction::committed_rowscale::n_pad_vars(
            ns + rowscale_nsv,
            pcs.queries,
            hiding.x0(),
        );
        let rowscale_nv = ns + rowscale_nsv + rowscale_npv;
        // The committed column is the INTEGER MANTISSA `u = r·2^leaf_frac`, and
        // `concat_message` returns the declared fracs with it: ONE `leaf_frac`
        // walk, feeding both the message and `ModelSoundProof::rowscale_fracs`.
        // `range_w` is the tree's virtual witness `(u−1)/2`, built here (it is the
        // one place the plaintext column is in hand) and PANICKING LOUDLY on a
        // mantissa the public table cannot hold.
        let rowscale_st = rowscale_on.then(|| {
            let (msg, fracs) = zkml_reduction::committed_rowscale::concat_message(
                final_rf, attn_r, mlp_rf, ns, rowscale_npv,
            )
            .expect("every row-scale vector is one scalar per sequence position");
            // S4-04 (CC-38): at exact 0xF6 every slot frac is the fixed 14; a fitted frac is refused.
            if let Err(e) = zkml_reduction::committed_rowscale::check_slot_fracs_v6(
                zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
                &fracs,
            ) {
                panic!("{e}");
            }
            let range_w = zkml_reduction::committed_rowscale::range_witness_at(
                &msg,
                zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
            );
            let dev = p.upload_base(&msg);
            // E-18 form C: no port Ligero commitment of the column at version 4 private (11.1).
            let (st, c) = if crate::v4_route::c2_on() {
                (None, crate::v4_route::c2_zero_commitment(hiding.x0()))
            } else {
                let (st, c) = crate::profile::timed("prove.rowscale", || commit_evals(pcs, &msg, rowscale_nv, hiding.x0()));
                (Some(st), c)
            };
            // Private profile at version 4: the message is staged into oracle 6 (11.4 (c2)).
            let staged = zkml_reduction::skel::private_v4().then_some(msg);
            (st, c, dev, fracs, range_w, staged)
        });
        let rowscale_sink: std::cell::RefCell<Vec<crate::matmul::EvalClaim<E>>> =
            std::cell::RefCell::new(Vec::new());
        let rowscale = rowscale_st.as_ref().map(|(_, c, _, fracs, _, _)| {
            zkml_reduction::committed_rowscale::RowScaleRef {
                c,
                fracs,
                n_row_vars: ns,
                n_slot_vars: rowscale_nsv,
                n_pad_vars: rowscale_npv,
                slot: zkml_reduction::committed_rowscale::SLOT_FINAL,
                sink: &rowscale_sink,
            }
        });
        let mut t = Transcript::new(label);
        zkml_reduction::stmt_v13::absorb_first(&mut t, sb13);
        #[cfg(feature = "skel")]
        crate::skel::v4::end::absorb_mr14(&mut t);

        let stmt_v3 = sb13.is_some();
        assert_eq!(stmt_v3, zkml_reduction::stmt_v13::port_stmt_v3(), "SB13 and the fp8 grid disagree");
        crate::profile::timed("hst.exp_ledger", || {
            zkml_reduction::resident::model::sound::exponent_ledger_declared_v4(
                x0_frac,
                &declared,
                stmt_v3,
                zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4,
            )
            .absorb(&mut t)
        });
        // …and the one leaf exponent that ledger never carried. See
        // [`silu_leaf_ledger`]: it is what makes the auditor boundary's derived-SiLU
        // format tag bound UNCONDITIONALLY rather than only where the two public
        // tables happen to differ at a bin the gather touched.
        //
        // KEYED, because it is O(#params) and it is INSIDE the headline. Everything
        // above it in this phase is O(1) in the model size; `layer_leaf_fracs` reads
        // every gate/up/down weight (3 x d_model x d_ff per layer) to derive their
        // public leaf exponents, and until it was keyed it sat in the unkeyed
        // residue: which was HALF of PROVE at real dimensions.
        let leaf_fracs: Vec<LayerLeafFracs> = crate::profile::timed("hst.leaf_fracs", || {
            use rayon::prelude::*;
            let sv = zkml_reduction::skel::stmt_version();
            weights
                .par_iter()
                .enumerate()
                .map(|(l, w)| layer_leaf_fracs_at(sv, l, w).unwrap_or_else(|e| panic!("REFUSED {e}")))
                .collect()
        });
        silu_leaf_ledger(&leaf_fracs).absorb(&mut t);
        zkml_reduction::resident::model::sound::absorb_p1_v3_tail(&leaf_fracs, stmt_v3, &mut t);
        let _prove_guard = crate::profile::scope("prove.total");
        // The head's `in_frac`: `x_final` IS the last layer's `x3`. The verifier
        // derives the same value from the ledger it has just validated
        // (`validate_exponents_declared`'s `head.rms_in` row), so this is a
        // MIRRORED derivation, not a parameter the prover chooses.
        let x_final_frac = declared.last().map_or(x0_frac, |d| d.x3);

        let w_unemb_frac = w_unemb_leaf_frac;
        // ONE ARGMAX PER CLAIMED POSITION, over the teacher-forced window the
        // forward just ran. The RESPONSE is what these rows say it is; nothing
        // here re-runs generation.
        // **THE EOS STOP, ON THE CLAIM ITSELF.** The span runs from
        // `prompt_len - 1` and ends at the window end OR at the first claimed
        // position whose argmax is in `seq.eos_ids`, whichever comes first. The
        // window past it is still FED (its pad ids are committed and gathered
        // like any other row) and simply not CLAIMED: which is exactly what
        // `OutputClaim::span_ends_legally` licenses, and what stops an Instruct
        // checkpoint's post-`<|eot_id|>` rambling from costing a full-window
        // forward per token.
        let mut response = Vec::with_capacity(s + 1 - prompt_len);
        for p in prompt_len - 1..s {
            let t = crate::resident::head::sound::row_argmax(
                &logits[p * vocab..(p + 1) * vocab],
                final_rf[p],
                x_final_frac,
                w_unemb_frac,
            )
            .expect(
                "every claimed logits row must decode at `x_final_frac + \
                 leaf_frac(W_unemb)` — if it does not, the row is past the mantissa \
                 budget and no verifier will accept the claim",
            );
            response.push(t);
            if seq.eos_ids.contains(&t) {
                break;
            }
        }
        let out_claim = crate::resident::head::sound::OutputClaim {
            prompt_len,
            response,
            eos_ids: seq.eos_ids.to_vec(),
        };

        // ---- RUN IS WITNESS: the closing half ---------------------------------
        //
        // The capturing forward above WAS generation step `R`. Two things follow,
        // and both happen HERE rather than in the caller, because here is before
        // the prove rather than after it.
        if let Some(on_token) = seq.generate {
            let want = generated.as_ref().expect("generate mode produced a response prefix");

            if let Some(i) = want.iter().zip(&out_claim.response).position(|(a, b)| a != b) {
                panic!(
                    "REFUSED — THE TEACHER-FORCED WINDOW DOES NOT REPRODUCE THE RESPONSE THIS \
                     RUN GENERATED, so nothing is proved.\n\
                     First divergence at response index {i} = claimed position {}: generated \
                     {:?}, final window {:?}.\n\
                     generated (the {} fed-back tokens) = {want:?}\n\
                     final window                       = {:?}\n\
                     This is the dynamic-scale obstruction: the \
                     growing generation window and the final prefill-shaped window declare \
                     different row scales or exponents, so an argmax moved. It is FAIL-CLOSED by \
                     construction, and the shape and position above are the finding to report.",
                    prompt_len - 1 + i,
                    want.get(i),
                    out_claim.response.get(i),
                    want.len(),
                    out_claim.response,
                );
            }
            // **AND THE SAME REFUSAL ON THE LENGTH.** The loop above compares
            // the OVERLAP; with an EOS stop the two sides can also disagree on
            // WHERE they stopped. They must not: the generated prefix covers
            // `prompt_len-1 .. s-1`, so the claim is exactly one longer unless
            // generation itself ended on an EOS token, in which case the
            // teacher-forced window must have found the same one at the same
            // index and truncated identically.
            let gen_stopped = want.last().is_some_and(|t| seq.eos_ids.contains(t));
            let want_len = want.len() + usize::from(!gen_stopped);
            assert_eq!(
                out_claim.response.len(),
                want_len,
                "REFUSED — THE TEACHER-FORCED WINDOW STOPS SOMEWHERE ELSE THAN THIS RUN DID. \
                 Generation produced {} token(s) (EOS-terminated: {gen_stopped}) so the claim \
                 must span {want_len}; it spans {}. eos_ids = {:?}, generated = {want:?}, final \
                 window = {:?}. Same fail-closed reason as the divergence above: a span the run \
                 did not produce is a true statement about a response nobody generated.",
                want.len(),
                out_claim.response.len(),
                seq.eos_ids,
                out_claim.response,
            );

            if !gen_stopped {
                on_token(
                    *out_claim.response.last().expect("R >= 1 claimed positions"),
                    timings.forward,
                );
            }
        }

        let private = crate::resident::embed_scatter_sound::private_prompt();
        assert!(
            !private || hiding.x0(),
            "ZKML_PRIVATE_PROMPT=1 needs ZKML_HIDE to include `x0`: with the ids out of the \
             statement, `x0_root` IS the prompt commitment, and a recognisable one is a \
             dictionary oracle on the prompt. `SoundInferenceStatement::shape_ok` refuses the \
             pair, so this would produce a statement no auditor accepts."
        );
        // The EMPTY slice is the private arm: `absorb_token_ids` absorbs nothing
        // at all for it, not even the domain tag.
        let head_ids: &[usize] = if private { &[] } else { ids };

        #[allow(unused_mut)]
        let mut full_redo = std::mem::take(&mut kept_cap);
        // Layers 0 .. L-1, each from its own capture; the last capture is kept
        // for the reverse chain, which starts at layer L-1.
        // Private profile: oracle 6 is committed now, after the forward and before BR14 (O-D1).
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        let mut staged_x0_mults_v7: Option<(
            zkml_reduction::wipe::SecretVec<u64>,
            zkml_reduction::wipe::SecretVec<u64>,
        )> = None;
        #[cfg(feature = "skel")]
        if crate::skel::v4::end::boundary_pending() {
            let extra = if zkml_reduction::skel::private_v4() {
                // 11.4 (c2): the row scales, the logit row and their multiplicities as oracle-6 slots.
                use crate::skel::v4::c2;
                use zkml_reduction::committed_logit_row as clr;
                let lay = crate::skel::v4::end::layout().expect("version 4: the proof-end layout after begin");
                let rs_msg = rowscale_st
                    .as_ref()
                    .and_then(|x| x.5.as_ref())
                    .unwrap_or_else(|| panic!("REFUSED: private weights at statement version 4 need the committed row-scale arm"));
                let stmt_b = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
                let mut extra = ExtraScrubGuard(
                    c2::rowscale_slots(&lay, rs_msg, ns).unwrap_or_else(|e| panic!("{e}")),
                );
                if zkml_verifier::fasr_next::is_v7zk(stmt_b) {
                    let (lo_sec, hi_sec) = range_witness_2limb_secret_ct(rs_msg)
                        .unwrap_or_else(|e| panic!("0xF7 rowscale 2-limb split: {e}"));
                    extra.push(c2::raw_slot(&lay, "rowscale_lo", &lo_sec).unwrap_or_else(|e| panic!("{e}")));
                    extra.push(c2::raw_slot(&lay, "rowscale_hi", &hi_sec).unwrap_or_else(|e| panic!("{e}")));
                    let (rml_off, rml_sec) = c2::mult_slot_secret(&lay, "rowscale_mult_lo", &lo_sec)
                        .unwrap_or_else(|e| panic!("{e}"));
                    crate::v4_route::stage_mult("rowscale_mult_lo", rml_sec.to_vec());
                    extra.push((rml_off, rml_sec.into_inner()));
                    let (rmh_off, rmh_sec) = c2::mult_slot_secret(&lay, "rowscale_mult_hi", &hi_sec)
                        .unwrap_or_else(|e| panic!("{e}"));
                    crate::v4_route::stage_mult("rowscale_mult_hi", rmh_sec.to_vec());
                    extra.push((rmh_off, rmh_sec.into_inner()));
                    drop(lo_sec);
                    drop(hi_sec);
                    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                    {
                        let mults = stage_x0_v7_boundary_slots(&lay, x0, ns, dims.n_model_vars, extra.as_vec_mut())
                            .unwrap_or_else(|e| panic!("0xF7 x0 boundary staging: {e}"));
                        staged_x0_mults_v7 = Some(mults);
                    }
                    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
                    {
                        panic!("0xF7 x0 boundary staging requires cuda_kernels + field_k3");
                    }
                } else {
                    let mut rs_vals = zkml_reduction::wipe::SecretVec::with_capacity(rs_msg.len());
                    for &u in rs_msg {
                        let uc = zkml_reduction::fasr_next::field::canon(u);
                        rs_vals.push(uc.wrapping_sub(1) >> 1);
                    }
                    let (rm_off, rm_sec) = c2::mult_slot_secret(&lay, "rowscale_mult", &rs_vals)
                        .unwrap_or_else(|e| panic!("{e}"));
                    drop(rs_vals);
                    crate::v4_route::stage_mult("rowscale_mult", rm_sec.to_vec());
                    extra.push((rm_off, rm_sec.into_inner()));
                }
                let r = out_claim.len();
                let rf_out = zkml_reduction::wipe::SecretVec::new((0..r).map(|i| final_rf[out_claim.pos(i)]).collect::<Vec<B>>());
                let rows = zkml_reduction::wipe::SecretVec::new(
                    (0..r)
                        .flat_map(|i| logits[out_claim.pos(i) * vocab..(out_claim.pos(i) + 1) * vocab].iter().copied())
                        .collect::<Vec<B>>(),
                );
                let f = crate::resident::head::sound::logit_frac(x_final_frac, w_unemb_frac)
                    .expect("the logits frac fits the mantissa budget");
                let d = clr::LogitRowDims::new(dims.n_vocab_vars, r, pcs.queries, w_unemb.c.hide);
                let (lr_msg, lr_max) = crate::profile::timed("logit_msg.build", || clr::concat_message(&rows, &rf_out, f, &out_claim.response, d))
                    .expect("every claimed logits row decodes at x_final_frac + leaf_frac(W_unemb)");
                extra.extend(c2::logit_slots(&lay, &lr_msg, d.n_vocab_vars, d.n_r_vars).unwrap_or_else(|e| panic!("{e}")));
                let n = d.slot_len();
                let mut limbs_sec = zkml_reduction::wipe::SecretVec::with_capacity(4 * n);
                for &x in &lr_msg[4 * n..8 * n] {
                    limbs_sec.push(zkml_reduction::fasr_next::field::canon(x));
                }
                let (lm_off, lm_sec) = c2::mult_slot_secret(&lay, "logit_limb_mult", &limbs_sec)
                    .unwrap_or_else(|e| panic!("{e}"));
                drop(limbs_sec);
                crate::v4_route::stage_mult("logit_limb_mult", lm_sec.to_vec());
                extra.push((lm_off, lm_sec.into_inner()));
                // The head takes the message, maxima and multiplicities (built once) and scrubs them.
                crate::resident::head::sound::stage_logit(lr_msg, lr_max, d);
                extra.into_inner()
            } else {
                Vec::new()
            };
            crate::skel::v4::end::commit_boundary(extra).unwrap_or_else(|e| panic!("{e}"));
        }
        #[cfg(feature = "skel")]
        crate::skel::v4::end::absorb_br14(&mut t);
        // E-14: RS14 right after BR14 (open profile): the row scales are bound before any challenge,
        // and every row-scale reduce takes its operand from this copy.
        #[cfg(feature = "skel")]
        let rs14 = crate::skel::v4::end::absorb_rs14(&mut t, final_rf, attn_r, mlp_rf).unwrap_or_else(|e| panic!("{e}"));
        #[cfg(feature = "skel")]
        let (final_rf, attn_r, mlp_rf): (&[B], &[Vec<B>], &[Vec<B>]) = match &rs14 {
            Some(c) => (&c.final_rf, &c.attn_r, &c.mlp_rf),
            None => (final_rf, attn_r, mlp_rf),
        };
        // Scrubs the layer L - 1 Mode T stage on an unwind from its P2 to the end of P4.
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        let mut n3_group_guard: Option<crate::resident::layer_sound::Layer15N3StageGuard> = None;
        // `_proof_guard` was registered at sequence entry (covers forward + commit_boundary + PROVE).
        #[cfg(feature = "skel")]
        if zkml_reduction::skel::stages().full {
            let nl = dims.n_layers;
            crate::skel::full::mem_mark(0, "forward done");
            #[cfg(feature = "cuda_kernels")]
            crate::gpu1to1::portdev::begin();
            crate::skel::full::p_begin(nl);
            #[cfg(feature = "cuda_kernels")]
            let _p2_tab_cache = crate::gpu1to1::wit_dev::TabCacheGuard::new();
            #[cfg(feature = "cuda_kernels")]
            p.begin_mask_scope();
            for l in 0..nl {
                crate::skel::full::mem_mark(u16::try_from(l).unwrap_or(u16::MAX), "P2 start");
                let mut one = crate::resident::model::faithful_inference::ScrubCaps::default();
                if ckpt && nl == 1 && !full_redo.is_empty() {
                    one = std::mem::take(&mut full_redo);
                } else if ckpt {
                    let (x_l, f_l) = &ckpts[l];
                    let site_base = p.set_weight_site_layer(p.weight_site_layer() + l);
                    #[cfg(feature = "cuda_kernels")]
                    if layer_w_match[l] {
                        let ws_layer = p.weight_site_layer();
                        committed[l].seed_pipeline_weights(&mut p, ws_layer, weights[l].scales, layer_w_leaves[l]);
                    }
                    let _lean = crate::gpu1to1::flags::LeanPhase::on(crate::gpu1to1::flags::Phase::F1);
                    crate::resident::model::faithful_inference::run_forward_layers(
                        &mut p, x_l, *f_l, &weights[l..=l], rope_cfg, dims, &mut reveal_d2h, true,
                        Some(&mut one.0), None, None,
                    );
                    p.set_weight_site_layer(site_base);
                }
                let ac = if ckpt { &one[0].attn_cap } else { &caps[l].attn_cap };
                let layer = u16::try_from(l).expect("skel full: layer index fits u16");
                crate::skel::full::mem_mark(layer, "P2 recomputed");
                let mw = if ckpt { &one[0].mlp } else { &caps[l].mlp };
                let mut fi = crate::skel::full::full_in(ac, layer, adims.n_s_vars, adims.n_model_vars, adims.n_dim_vars);
                if zkml_reduction::skel::option_c_on() {
                    // This layer's own leaf fracs (rule L6'), never layer 0's.
                    fi.mlph = Some(crate::skel::full::mlph_in(&mut p, mw));
                }
                let lc = if ckpt { &one[0] } else { &caps[l] };
                let tail = crate::skel::full::MlpTail {
                    out_c_q: &lc.out_c_q,
                    out_c_q_dev: lc.out_c_q_dev.as_ref(),
                    out_frac: lc.out_frac,
                    x3_wide: &lc.x3_wide,
                    x3_q: &lc.x3_q,
                    x3_q_dev: lc.x3_q_dev.as_ref(),
                    x3_frac: lc.x3_frac,
                };
                if zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
                    fi.mlp_half = crate::skel::full::mlp_half_in(ac, mw, &tail, dims.n_ff_vars);
                }
                // Exact 0xF7 (all layers 0..L) or 0xF6 (layer L - 1): Mode T columns, masks, and G_N3 limbs before P2.
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                {
                    let sv = zkml_reduction::skel::stmt_version();
                    if zkml_verifier::fasr_next::is_v7zk(sv) {
                        if let Some(prev) = n3_group_guard.as_mut() {
                            prev.disarm();
                        }
                        n3_group_guard = None;
                        let st = crate::gpu1to1::ak3_mem::Stream::compute();
                        let g = crate::resident::layer_sound::stage_layer_mode_t_v2_pre_p2(
                            sv,
                            l as u32,
                            nl as u32,
                            ns,
                            dims.n_model_vars,
                            lc.x3_q_dev.as_ref(),
                            &lc.x3_q,
                            lc.attn_cap.x2_q_dev.as_ref(),
                            &lc.attn_cap.x2_q,
                            st,
                        )
                        .unwrap_or_else(|e| panic!("skel full 0xF7 layer {l}: {e}"));
                        n3_group_guard = Some(g);
                    } else if zkml_reduction::fasr_next::n3_iface::live_at(sv, l as u32, nl as u32) {
                        let x3 = zkml_reduction::wipe::SecretVec::new(
                            lc.x3_q.iter().map(|&b| crate::resident::layer_sound::bf16_code(b)).collect::<Vec<u16>>(),
                        );
                        let st = crate::gpu1to1::ak3_mem::Stream::compute();
                        let g = crate::resident::layer_sound::stage_layer15_mode_t_group_pre_p2(sv, l as u32, nl as u32, &x3, st)
                            .unwrap_or_else(|e| panic!("skel full: {e}"));
                        n3_group_guard = Some(g);
                    }
                }
                let pb = crate::skel::full::p_build(&mut p, pcs, ac, mw, Some(&tail), fi);
                if nl > 1 {
                    // Device room for the C2' main commit: the capture and the
                    // weight cache leave (the reverse chain recomputes both).
                    drop(one);
                    p.invalidate_weights();
                } else if ckpt {
                    full_redo = one;
                }
                // O6: the port units exist before the first main commit (P-CLAIM-227).
                #[cfg(feature = "cuda_kernels")]
                if crate::resident::reduce::part_f_now() {
                    let d = crate::skel::msc_route::LayerDims {
                        ns: adims.n_s_vars,
                        nm: adims.n_model_vars,
                        nd: adims.n_dim_vars,
                        nf: dims.n_ff_vars,
                    };
                    crate::skel::msc_route::register_layer_schedule(l as u32, d).unwrap_or_else(|e| panic!("skel full: {e}"));
                }
                crate::skel::full::p_commit(pb, &mut t);
            }
            #[cfg(feature = "cuda_kernels")]
            {
                p.end_mask_scope();
                drop(_p2_tab_cache);
            }
        }
        #[cfg(feature = "skel")]
        crate::skel::full::mem_mark(0, "P2 loop done");
        let head = {
            let _rg = crate::profile::region("prv.head");
            let _b4_tok_guard = V6TokenizerDigestGuard::adopt(hdims.n_vocab_vars);
            prove_resident_head_sound(
            &mut p, pcs, &x_final, &normed, final_rf, &w_unemb.dev, &w_unemb.prover, &w_unemb.c,
                hdims, if crate::v4_route::on() { &[][..] } else { &roots[..] },
                rowscale, x_final_frac, w_unemb_frac, head_ids, &out_claim, &logits, &mut t,
            )
        };
        let mut claim = head.x_final_claim.clone();

        let mut spill = spill_dir.map(|d| {
            crate::proof_wire::LayerSpill::create(d.join(format!("zkml-layers-{bi}.spill")))
                .expect("the spill directory must exist and be writable")
        });
        let mut layer_proofs =
            Vec::with_capacity(if spill.is_some() { 0 } else { dims.n_layers });
        // THE OWNED LIFT, filled in LAYER order from a loop that runs in reverse.
        // Under `ckpt` this is the only thing that survives the reverse chain, and
        // it is what the verify below runs on: see [`LayerCaptureView`]. Built on
        // BOTH arms, from the same `cap`, so the two paths cannot diverge in what
        // the verifier is shown.
        let mut cap_views: Vec<Option<LayerCaptureView>> =
            (0..dims.n_layers).map(|_| None).collect();
        // The reverse chain holds 1 layer's device weights at a time.
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        let one_dev = zkml_reduction::skel::stages().full && dims.n_layers > 1;
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        if one_dev {
            p.invalidate_weights();
            committed.iter_mut().for_each(|c| c.release_device());
            crate::skel::full::mem_mark(0, "P4 weights released");
        }
        for l in (0..dims.n_layers).rev() {
            let _nv_layer = crate::nvtx::range_with(|| format!("layer {l}"));
            #[cfg(feature = "skel")]
            crate::skel::full::mem_mark(u16::try_from(l).unwrap_or(u16::MAX), "P4 start");

            #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
            if one_dev {
                committed[l].restore_device(&mut p);
            }
            // THE RECOMPUTE. Under `ckpt` the capture was dropped in the forward;
            // rebuild it from the checkpointed layer input. Same function, same
            // weights, same public tables, so the values: and therefore every
            // absorb below: are identical. The gate is `ckpt_is_fs_neutral`.
            let mut redo = crate::resident::model::faithful_inference::ScrubCaps::default();
            if ckpt && !full_redo.is_empty() {
                redo = std::mem::take(&mut full_redo);
            } else if ckpt {
                // NOTE FOR A READER OF `region_report`: the recompute's own
                // residue lands in the FORWARD's `fwd.*` regions, not here ,
                // innermost wins, and `run_forward_layers` pushes its own. This
                // region therefore accrues only the slice around them.
                let _rg = crate::profile::region("prv.layer.recompute");
                let (x_l, f_l) = &ckpts[l];
                let site_base = p.set_weight_site_layer(p.weight_site_layer() + l);
                #[cfg(feature = "cuda_kernels")]
                if layer_w_match[l] {
                    let ws_layer = p.weight_site_layer();
                    committed[l].seed_pipeline_weights(&mut p, ws_layer, weights[l].scales, layer_w_leaves[l]);
                }
                let _lean = crate::gpu1to1::flags::LeanPhase::on(crate::gpu1to1::flags::Phase::F2);
                crate::resident::model::faithful_inference::run_forward_layers(
                    &mut p, x_l, *f_l, &weights[l..=l], rope_cfg, dims, &mut reveal_d2h, true,
                    Some(&mut redo.0),

                    None,
                    None,
                );
                p.set_weight_site_layer(site_base);
            }
            // Drop recompute weight uploads before p_layer and c2p.open().
            #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
            if one_dev {
                p.invalidate_weights();
            }
            #[cfg(feature = "skel")]
            crate::skel::full::mem_mark(u16::try_from(l).unwrap_or(u16::MAX), "P4 recomputed");
            // The full-layer state of layer `l`: kept from P2, or rebuilt from `cap`.
            #[cfg(feature = "skel")]
            if zkml_reduction::skel::stages().full {
                let cap = if ckpt { &redo[0] } else { &caps[l] };
                let layer = u16::try_from(l).expect("skel full: layer index fits u16");
                let mut fi = crate::skel::full::full_in(
                    &cap.attn_cap, layer, adims.n_s_vars, adims.n_model_vars, adims.n_dim_vars,
                );
                if zkml_reduction::skel::option_c_on() {
                    fi.mlph = Some(crate::skel::full::mlph_in(&mut p, &cap.mlp));
                }
                let tail = crate::skel::full::MlpTail {
                    out_c_q: &cap.out_c_q,
                    out_c_q_dev: cap.out_c_q_dev.as_ref(),
                    out_frac: cap.out_frac,
                    x3_wide: &cap.x3_wide,
                    x3_q: &cap.x3_q,
                    x3_q_dev: cap.x3_q_dev.as_ref(),
                    x3_frac: cap.x3_frac,
                };
                if zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
                    fi.mlp_half = crate::skel::full::mlp_half_in(
                        &cap.attn_cap, &cap.mlp, &tail, dims.n_ff_vars,
                    );
                }
                // 0xF7 P4: restage layer `l`'s 214 Mode T v2 columns, masks, 170 G_N3 range leaves,
                // and `p2dev::MR_N3` before `p_layer` rebuilds layer `l` and before prologue/finish.
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                {
                    let sv = zkml_reduction::skel::stmt_version();
                    if zkml_verifier::fasr_next::is_v7zk(sv) {
                        if let Some(prev) = n3_group_guard.as_mut() {
                            prev.disarm();
                        }
                        n3_group_guard = None;
                        let st = crate::gpu1to1::ak3_mem::Stream::compute();
                        let g = crate::resident::layer_sound::stage_layer_mode_t_v2_pre_p2(
                            sv,
                            l as u32,
                            dims.n_layers as u32,
                            ns,
                            dims.n_model_vars,
                            cap.x3_q_dev.as_ref(),
                            &cap.x3_q,
                            cap.attn_cap.x2_q_dev.as_ref(),
                            &cap.attn_cap.x2_q,
                            st,
                        )
                        .unwrap_or_else(|e| panic!("skel full 0xF7 P4 layer {l}: {e}"));
                        n3_group_guard = Some(g);
                    }
                }
                crate::skel::full::p_layer(&mut p, pcs, &cap.attn_cap, &cap.mlp, Some(&tail), fi);
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                if zkml_verifier::fasr_next::is_v7zk(zkml_reduction::skel::stmt_version()) {
                    crate::gpu1to1::p2dev::clear_mr_n3();
                }
            }
            // 0xF7: run per-layer Mode T v2 (`X3` then `X2`) before `drop_bf16_dev_codes()` so
            // resident `Bf16DevCodes` are consumed with 0 H2D (and still 0 live at P4 pre-open, G-12).
            crate::v4_route::set_layer(l as u32);
            #[cfg(feature = "skel")]
            crate::skel::msc_route::set_cur_layer(Some(l as u32));
            #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
            if crate::skel::full::n3_v2_live_now() {
                let cap_dev = if ckpt { &redo[0] } else { &caps[l] };
                layer::run_layer_mode_t_v2_if_live(cap_dev, ldims, &mut t);
            }

            if ckpt {
                redo[0].drop_bf16_dev_codes();
            } else {
                caps[l].drop_bf16_dev_codes();
            }
            let cap = if ckpt { &redo[0] } else { &caps[l] };
            cap_views[l] = Some(LayerCaptureView::of_capture(cap));
            let lc = &committed[l];
            let mlp_w = MlpHalfWeights { gate: &lc.gate, up: &lc.up, down: &lc.down };
            let attn_w = AttnWeights { wq: &lc.wq, wo: &lc.wo, wk: &lc.wk, wv: &lc.wv };
            let num_fracs: Vec<u32> = cap.attn_cap.heads.iter().map(|h| h.num_frac).collect();
            let pubp = crate::resident::attn::sound::public_params(
                &cap.attn_cap, adims, &attn_r[l], cap.x_frac, &num_fracs,
            )
            .with_rowscale(
                rowscale.map(|rs| rs.at(zkml_reduction::committed_rowscale::slot_attn(l))),
            )

            .with_private_run(hiding.weights() || hiding.x0())
            .with_hide_activations(hiding.activations());
            let (next, lp) = {
                let _rg = crate::profile::region("prv.layer");
                layer::prove_layer_sound(
                    &mut p, pcs, cap, &mlp_w, &attn_w, &pubp, &mlp_rf[l], ldims, &claim, &mut t,
                )
            };
            claim = next;
            // P1-5: every split context was taken by its hook (no mask serves 2 proofs).
            crate::resident::reduce::s401::check_none_pending(l).unwrap_or_else(|e| panic!("{e}"));
            match &mut spill {
                Some(s) => crate::profile::timed("prove.layer_spill", || {
                    s.push(&lp).expect("the layer spill must be writable")
                }),
                None => layer_proofs.push(lp),
            }
            #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
            if one_dev {
                committed[l].release_device();
                // ZKML-DISPATCH-UNREGISTERED: host cache bookkeeping, no launch.
                crate::gpu_ntt::clear_resident_caches();
            }
        }
        // The `O_end` masks of the stage are read after P4; the proof-end clear scrubs them.
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        if let Some(g) = n3_group_guard.as_mut() {
            g.disarm();
        }
        let cap_views: Vec<LayerCaptureView> = cap_views
            .into_iter()
            .map(|v| v.expect("the reverse chain visits every layer exactly once"))
            .collect();

        // ---- THE ROW-SCALE COMMITMENT, DISCHARGED ONCE ----
        // `2L+2` claims, one batch, ONE opening: at the same point in the
        // stream the verifier runs it (after the last layer, before the `x0`
        // opening). See `verify_model_sound_views`' twin block.
        let (rowscale_range, rowscale_batch, rowscale_open) = match &rowscale_st {
            None => (None, None, None),
            Some((st, _, dev, _, range_w, staged_msg)) => {
                // ---- THE RANGE ARGUMENT, at the verifier's position ---------
                //
                // Every committed mantissa is an ODD integer in
                // `[1, 2^ROW_SCALE_MAG_BITS)`, looked up as `(u−1)/2` in the
                // public range table. On the clear arm (`0x04`/`0xF4`), its
                // witness-side tie is pushed into the sink; on the masked RTIE
                // arm (`0xF5`/`0xF6`), `L_tieQ` and `L_T` close directly at `O_end`.
                let stmt_b = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
                let rtie_masked = zkml_reduction::skel::v4v::rtie_c1b::rtie_masked_at(stmt_b);
                let range_proof = if zkml_verifier::fasr_next::is_v7zk(stmt_b) {
                    #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
                    {
                        let rs_msg = staged_msg
                            .as_ref()
                            .expect("0xF7 2-limb masked RTIE requires staged committed row-scale mantissas");
                        let (lo, hi) = crate::profile::timed("prove.rowscale_range", || {
                            crate::gpu_ft_rtie::prove_rowscale_range_masked_v7(
                                (1, 1u32 << ns, dims.n_layers as u32),
                                rs_msg,
                                &mut t,
                            )
                        })
                        .expect("0xF7 2-limb masked RTIE GPU prover must succeed on honest row scales");
                        zkml_reduction::committed_rowscale::RowscaleRange::Masked2Limb { lo, hi }
                    }
                    #[cfg(not(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3")))]
                    {
                        let _ = staged_msg;
                        panic!("0xF7 2-limb masked row-scale range RTIE prover requires skel + cuda_kernels + field_k3");
                    }
                } else if rtie_masked {
                    #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
                    {
                        let rs_msg = staged_msg
                            .as_ref()
                            .expect("masked RTIE requires staged committed row-scale mantissas");
                        let pf = crate::profile::timed("prove.rowscale_range", || {
                            crate::gpu_ft_rtie::prove_rowscale_range_masked(
                                (1, 1u32 << ns, dims.n_layers as u32),
                                rs_msg,
                                &mut t,
                            )
                        })
                        .expect("masked RTIE GPU prover must succeed on honest row scales");
                        zkml_reduction::committed_rowscale::RowscaleRange::Masked(pf)
                    }
                    #[cfg(not(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3")))]
                    {
                        let _ = staged_msg;
                        panic!("masked row-scale range RTIE prover requires skel + cuda_kernels + field_k3");
                    }
                } else {
                    let table = zkml_reduction::committed_rowscale::range_table();
                    let (ftree, zeta, ()) = crate::profile::timed("prove.rowscale_range", || {
                        crate::logup_ftree::prove_ftree_virtual_at(
                            range_w,
                            &table,
                            pcs,
                            &mut t,
                            crate::logup_ftree::FTreeGpu::from_env(),
                            // THE RANGE TREE'S MULTIPLICITY COLUMN HIDES IFF THE
                            // COLUMN IT RANGES OVER DOES. It counts how often each
                            // odd mantissa of `1/sqrt(mean x²)` occurs across the
                            // `2L+1` slots: a coarser function of the same PROMPT
                            // the commitment above hides, so the same class
                            // (`HidingPolicy::X0`) and the same read, four hundred
                            // lines apart. The auditor passes `rs.c.hide`, which IS
                            // this bit, so the two cannot drift.
                            zkml_reduction::logup_ftree_verify::multiplicity_hides(
                                zkml_reduction::committed_rowscale::range_table_vars(),
                                pcs.queries,
                                hiding.x0(),
                            ),
                            crate::v4_route::c2_on().then_some("rowscale_mult"),
                            |t, _| {
                                t.absorb_bytes(
                                    zkml_reduction::committed_rowscale::ROWSCALE_RANGE_TAG,
                                );
                                t.absorb_u64s(&[
                                    zkml_reduction::committed_rowscale::ROW_SCALE_MAG_BITS as u64,
                                ]);
                            },
                            |_zeta_t, _t| (),
                        )
                    })
                    .expect("the honest row-scale column is in range — `range_witness` screened it");
                    let w_at = zkml_reduction::sumcheck_ext::eval_ext_mle(range_w, &zeta);
                    rowscale_sink
                        .borrow_mut()
                        .push(crate::matmul::EvalClaim { point: zeta, value: w_at + w_at + <E as ark_ff::One>::one() });
                    zkml_reduction::committed_rowscale::RowscaleRange::Clear(ftree)
                };
                let claims = rowscale_sink.borrow().clone();
                // The verifier's arity screen, stated here too so a site that stops
                // raising its claim (or a head that raises fewer than R) is caught
                // at build time rather than as a bare REFUSED downstream.
                let rs_want = zkml_reduction::resident::model::sound::rowscale_batch_claims(
                    dims.n_layers,
                    out_claim.len(),
                    stmt_b,
                );
                debug_assert_eq!(
                    claims.len(),
                    rs_want,
                    "row-scale batch claim count must match rowscale_batch_claims"
                );
                if claims.is_empty() {
                    (Some(range_proof), None, None)
                } else {
                    let (joined, bc) = crate::profile::timed("prove.rowscale", || {
                        // the layer loop is over: no layer is current for the clear batch
                        #[cfg(feature = "skel")]
                        let saved = crate::skel::msc_route::take_cur_layer();
                        let r = crate::resident::reduce::batch_claims_at(&mut p, dev, rowscale_nv, &claims, &mut t, "rowscale_batch");
                        #[cfg(feature = "skel")]
                        crate::skel::msc_route::set_cur_layer(saved);
                        r
                    });
                    let open = match st {
                        Some(st) => {
                            let (v, open) = crate::profile::timed("prove.rowscale", || pcs.open_ext(st, &joined.point, &mut t));
                            debug_assert_eq!(v, joined.value, "the row-scale opening must equal its batch");
                            open
                        }
                        None => {
                            // E-18 (3): the joined opening is the (c2) linear claim; no event on `t`.
                            crate::v4_route::c2_joined("rowscale", &joined.point, joined.value);
                            crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
                        }
                    };
                    (Some(range_proof), Some(bc), Some(open))
                }
            }
        };
        // ---- the chain has landed on x0: open it ----
        let x0_open = if crate::v4_route::on() {
            crate::v4_route::x0(&claim.point, claim.value);
            crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
        } else {
            let (x0_val, x0_open) =
                crate::profile::timed("prove.x0_open", || pcs.open_ext(&x0_prover, &claim.point, &mut t));
            debug_assert_eq!(x0_val, claim.value, "x0 opening must equal the chained claim");
            x0_open
        };
        // …AND THE CHAIN'S LANDING POINT IS THE EMBEDDING OF THE DECLARED PROMPT.
        //
        // PER SEQUENCE, though the table it opens is SHARED. `E` is committed above
        // the loop; what is proved here is that THESE ids gather to THIS chain's `x0`
        // claim, and that statement: and the opening of `E` it drives: belongs to
        // this sequence's transcript.
        //
        // …OR, under `ZKML_PRIVATE_PROMPT=1`, only that `x0`'s rows are ROWS OF
        // THE TABLE. There is no prompt in the statement to gather from, so the
        // argument becomes the existential: and `x0_open` above stops being the
        // redundant opening its own comment calls it and becomes the only thing
        // tying the chain's landing point to `x0_root`.
        let embed_gather = crate::profile::timed("prove.embed_gather", || {
            if private {
                let membership = crate::resident::embed_scatter_sound::prove_embed_membership(
                    &mut p, pcs, x0, &x0_prover, &w_embed.dev, &w_embed.prover, ns, nm,
                    dims.n_vocab_vars, hiding.x0(), &mut t,
                );
                // …AND, WITH A PUBLIC RUN IN THE WINDOW, THE SUFFIX TIE (wire
                // v30): the fed response and the pad tail, row by row, against
                // the table rows their public ids name. After the membership
                // instances, as the verifier runs it; present EXACTLY when
                // `prompt_len < S`, which is the verifier's arm screen.
                let suffix = (head.out.prompt_len < s).then(|| {
                    crate::resident::embed_scatter_sound::prove_embed_suffix(
                        &mut p, pcs, x0, &x0_prover, &w_embed.dev, &w_embed.prover, ns, nm,
                        dims.n_vocab_vars, head.out.prompt_len, &head.out.response, &mut t,
                    )
                });
                zkml_reduction::embed_scatter::EmbedGatherProof::Private(membership, suffix)
            } else {
                crate::resident::embed_scatter_sound::prove_embed_gather(
                    &mut p, pcs, &w_embed.dev, &w_embed.prover, ids, ns, nm, dims.n_vocab_vars,
                    &claim, &mut t,
                )
            }
        });
        // Step D (`0xF7` only): direct Oracle-6 `x0(gather)` Mode T v2 proof right after
        // `embed_gather` and before `O_end` (matching `verify_model_sound_views`).
        let n3_x0: Option<zkml_reduction::fasr_next::n3_slot0::mode_t_v2::N3X0Cert> = {
            let stmt_b = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
            if zkml_verifier::fasr_next::is_v7zk(stmt_b) {
                #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
                {
                    let bnd_root = crate::skel::v4::end::boundary_root()
                        .filter(|r| *r != [0u8; 32])
                        .unwrap_or(x0_c.root);
                    let (mult17_host, mult20_host) = staged_x0_mults_v7
                        .take()
                        .unwrap_or_else(|| panic!("0xF7 n3_x0: missing staged x0_range_mult_{{17,20}}"));
                    let cert = crate::profile::timed("prove.n3_x0", || {
                        prove_x0_v7_live(
                            stmt_b,
                            ns,
                            dims.n_model_vars,
                            dims.n_layers as u32,
                            bnd_root,
                            x0,
                            &mult17_host,
                            &mult20_host,
                            &mut t,
                        )
                    })
                    .unwrap_or_else(|e| panic!("0xF7 n3_x0 prover failed: {e}"));
                    drop(mult17_host);
                    drop(mult20_host);
                    Some(cert)
                }
                #[cfg(not(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3")))]
                {
                    panic!("0xF7 n3_x0 GPU prover requires skel + cuda_kernels + field_k3");
                }
            } else {
                None
            }
        };
        #[cfg(feature = "skel")]
        crate::skel::v4::end::o_end(&mut t);
        crate::gpu1to1::trace::mark("prv.end", &t);
        drop(_prove_guard);
        timings.prove = t_prove.elapsed().as_secs_f64();
        #[cfg(feature = "cuda_kernels")]
        crate::gpu1to1::portdev::end();
        zkml_reduction::wipe::drain();
        drop(nv_prove);
        // R-12 (b0): the store pool gives its idle chunks back before verify.
        #[cfg(feature = "cuda_kernels")]
        crate::gpu1to1::k2::host_store::trim();
        ledger_mark(&p, "PROVE");
        crate::profile::phase_mark("PROVE");
        crate::profile::mem_mark("PROVE");
        // The three commitments no caller can reach. They are the census's whole
        // seq- and depth-INDEPENDENT intercept at real vocab: `x0` is `s·d_model`
        // but `w_embed` / `w_unemb` are `d_model·V` apiece, held four times over
        // (device mirror + message + rate-expanded codeword + Merkle levels)
        // exactly like a layer projection. Nothing counted them.
        let census = {
            let mut a = MemAcc::default();
            for (k, st) in [("setup.x0", &x0_prover), ("setup.w_embed", &w_embed.prover),
                            ("setup.w_unemb", &w_unemb.prover)] {
                let (mk, code, msg) = st.host_bytes();
                a.add(k, mk + code + msg, mk + code + msg);
            }
            a.dr("setup.dev", &w_embed.dev);
            a.dr("setup.dev", &w_unemb.dev);

            for (x, _) in &ckpts {
                a.v("ckpt.x", x);
            }
            a.0
        };

        // §2.7: the three row-scale vectors are PROOF payload now, not statement
        // fields. `attn_r` / `mlp_rf` go in LAYER order: `layer_proofs` is in
        // reduction order and these are not, deliberately: they mirror the statement
        // fields they replace and `validate_exponents_declared`'s `RowScales`.
        // C1a (M-X81 a, CC-47): at 0xF4 the layer scales ride in clear and each site
        // claim is derived from them; final_rf stays committed (head site is linked).
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        let rs_clear = rowscale_on && crate::resident::reduce::rslink::rs_clear_now();
        #[cfg(not(all(feature = "skel", feature = "cuda_kernels")))]
        let rs_clear = false;
        let proof = ModelSoundProof {
            head: head.proof,
            layers: layer_proofs,
            // EMPTY on the committed arm: the whole point of it. The outer
            // arity of `attn_r` / `mlp_rf` is kept so every shape check the
            // verifier already runs is unchanged.
            final_rf: if rowscale_on { Vec::new() } else { final_rf.to_vec() },
            attn_r: if rowscale_on && !rs_clear {
                vec![Vec::new(); attn_r.len()]
            } else {
                attn_r.to_vec()
            },
            mlp_rf: if rowscale_on && !rs_clear { vec![Vec::new(); mlp_rf.len()] } else { mlp_rf.to_vec() },
            rowscale_root: rowscale_st.as_ref().map(|(_, c, _, _, _, _)| c.root),
            // `leaf_frac` per slot: the one value the arm must DECLARE, since
            // it is an O(2ⁿ) read of a vector the verifier no longer holds. It
            // comes from `concat_message`, which needed the same walk to build
            // the mantissa column, so the declaration and the column cannot drift.
            // CC-38 (P1-2): at exact `0xF6` the list stays EMPTY. The 33 fracs are the fixed
            // `FRAC_ROWSCALE = 14` the verifier derives itself; a non-empty list is refused by name.
            rowscale_fracs: if zkml_verifier::fasr_next::is_v6zk(
                zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
            ) {
                Vec::new()
            } else {
                rowscale_st.as_ref().map_or_else(Vec::new, |(_, _, _, f, _, _)| f.clone())
            },
            rowscale_range,
            rowscale_batch,
            rowscale_open,
            x0_open,
            x0_claim: claim,
            embed_gather,
            n3_x0,
        };

        let leaves: Vec<LayerLeafFracs> = {
            use rayon::prelude::*;
            // F-1 (CC-51): at exactly 0xF6 the fixed table, with an out-of-table scale refused by
            // name; every other byte is `layer_leaf_fracs` unchanged.
            let sv = zkml_reduction::skel::stmt_version();
            weights
                .par_iter()
                .enumerate()
                .map(|(l, w)| layer_leaf_fracs_at(sv, l, w).unwrap_or_else(|e| panic!("REFUSED {e}")))
                .collect()
        };
        let self_check_skipped = selfcheck == crate::resident::model::selfcheck::SelfCheckMode::SkippedOop;
        #[cfg(feature = "skel")]
        crate::skel::full::stage_v6_container();
        #[cfg(feature = "skel")]
        if !self_check_skipped && zkml_reduction::skel::any_on() {
            crate::skel::install_for_self_check(adims.n_s_vars, private);
        }
        let mut vt = Transcript::new(label);
        // Version 4: SB14 and MR14 come from the installed version-4 verifier
        // (`verify_model_sound_views` absorbs MR14 itself).
        if !self_check_skipped {
            if zkml_reduction::skel::v4port::active() && zkml_reduction::skel::v4drv::installed() {
                assert!(zkml_reduction::skel::v4drv::absorb_sb14(&mut vt).is_some(), "[V4] in-process SB14");
            } else {
                zkml_reduction::stmt_v13::absorb_first(&mut vt, sb13);
                zkml_reduction::skel::v4port::absorb_mr14(&mut vt);
            }
        }
        let t_verify = std::time::Instant::now();
        let nv_verify = crate::nvtx::range("verify");
        let verified = if self_check_skipped {
            eprintln!(
                "[SELFCHECK] SKIPPED (ZKML_SELFCHECK=oop): the proof was NOT checked in process; \
                 only the out-of-process verify of this tree counts"
            );
            false
        } else {
            // Only build in-process self-check tables when self-check actually runs.
            let silu_owned: Vec<_> = weights
                .iter()
                .zip(&cap_views)
                .map(|(lw, cap)| {
                    crate::resident::mlp::sound::silu_spec_of(lw.silu_table, cap.silu_index)
                })
                .collect();
            let silu_specs: Vec<&dyn Fn(B) -> B> =
                silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();

            let fetch = |i: usize| {
                crate::profile::timed("vfy.spill_decode", || spill.as_ref().and_then(|s| s.layer(i)))
            };

            let layer_src = match &spill {
                Some(s) => LayerSource::Streamed { n: s.len(), fetch: &fetch, probes: s.probes() },
                None => LayerSource::Resident(&proof.layers),
            };
            let ok = crate::profile::timed("verify.total", || {
                verify_model_sound_capview_src(
                    pcs, &x0_c, x0_frac, &w_unemb.c,
                    TokenBinding {
                        w_embed_c: &w_embed.c,
                        w_unemb_frac,
                        ids: (!private).then_some(ids),
                        out: &head.out,
                    },
                    &committed, &cap_views, adims, ldims, hdims,
                    head.logits_value, &mut vt, &proof, &layer_src, &silu_specs, &leaves, rope_cfg,
                    hiding.activations(),
                )
            });
            drop(layer_src);
            ok
        };
        timings.verify = t_verify.elapsed().as_secs_f64();
        if !self_check_skipped {
            eprintln!("[SELFCHECK] ON verified={verified} in {:.3} s", timings.verify);
        }
        drop(nv_verify);
        ledger_mark(&p, "verify");
        crate::profile::phase_mark("verify");
        crate::profile::mem_mark("verify");
        let w_unemb_c_out = w_unemb.c.clone();
        let w_embed_c_out = w_embed.c.clone();

        // P2-B (T40): a failed device scrub of staged Secret N3 state refuses the proof by name
        // (`NAME_N3_GPU_SCRUB_FAIL`) before it is released to the caller.
        #[cfg(feature = "skel")]
        if let Err(why) = crate::skel::n3_fill::gpu_scrub_gate() {
            panic!("REFUSED: {why}");
        }
        outcomes.push(ModelSoundOutcome {
            logits,
            logits_point: head.logits_point,
            logits_value: head.logits_value,
            w_embed_c: w_embed_c_out,
            w_unemb_frac,
            token_ids: ids.to_vec(),
            private_prompt: private,
            hide_activations: hiding.activations(),
            out: head.out,
            proof,
            layer_spill: spill,
            verified,
            self_check_skipped,
            timings,
            x0_c,
            w_unemb_c: w_unemb_c_out,
            // EMPTY from the batch entry point: the commitments are SHARED, so they
            // are returned once, beside the outcomes, rather than cloned `B` times
            // (a `LigeroProverState` clone is the whole encoded codeword). The
            // single-sequence wrapper reattaches them.
            committed: Vec::new(),
            caps,
            views: cap_views,
            adims,
            ldims,
            hdims,
            // Read AFTER both sides are finished, and read-only (`digest` clones the
            // state), so this cannot move a single challenge. See the golden gate
            // `tests::fs_transcript_fingerprint_golden`.
            fs_prover: t.digest(),
            fs_verifier: vt.digest(),
            census,
        });
    }
    (outcomes, committed)
}

#[allow(clippy::too_many_arguments)]
pub fn verify_model_sound(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    committed: &[LayerCommitted],
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
) -> bool {
    if caps.len() != committed.len() {
        return false;
    }
    let caps: Vec<LayerCaptureView> = caps.iter().map(LayerCaptureView::of_capture).collect();
    verify_model_sound_capview(
        pcs, x0_c, x0_frac, w_unemb_c, tok, committed, &caps, adims, ldims, hdims, logits_value, t,
        proof, silu_specs, leaves, rope_cfg,
    )
}

/// [`verify_model_sound`] over the OWNED lift instead of the live captures ,
/// see [`LayerCaptureView`].
///
/// This is the body; `verify_model_sound` is this with `of_capture` applied on
/// the way in. **One verifier per argument**: a checkpointed run has no captures
/// to lift, so it retains the views during the reverse chain and lands here, and
/// there is no second reduction for the two paths to drift apart in.
#[allow(clippy::too_many_arguments)]
pub fn verify_model_sound_capview(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    committed: &[LayerCommitted],
    caps: &[LayerCaptureView],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
) -> bool {
    verify_model_sound_capview_src(
        pcs, x0_c, x0_frac, w_unemb_c, tok, committed, caps, adims, ldims, hdims, logits_value, t,
        proof, &crate::resident::model::sound::LayerSource::Resident(&proof.layers), silu_specs,
        leaves, rope_cfg, false,
    )
}

/// [`verify_model_sound_capview`] over an explicit [`LayerSource`]: the entry
/// point a prover that SPILLED its layers lands on.
///
/// `verify_model_sound_capview` is this with `LayerSource::Resident(&proof.layers)`,
/// which is the only difference between them: the spilled prover's `proof.layers`
/// is empty and its layers come off the spill file one at a time. One verifier
/// per argument: the two arms share this whole body, so a check added here runs
/// on both, and `spilling_is_fs_neutral` requires them to agree.
#[allow(clippy::too_many_arguments)]
pub fn verify_model_sound_capview_src(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    committed: &[LayerCommitted],
    caps: &[LayerCaptureView],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    layers: &LayerSource<'_>,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    // `HidingPolicy::ACTIVATIONS`: see `verify_model_sound_views`.
    hide_acts: bool,
) -> bool {
    // ARITY FIRST, AND IT IS THE WHOLE FAILS-CLOSED STORY. An empty `caps`
    // against a non-empty `committed` is what a checkpointed run used to hand in;
    // a verifier that zipped them would have proven a ZERO-LAYER model and
    // returned `true`. Refuse instead.
    if silu_specs.len() != committed.len() || caps.len() != committed.len() {
        return false;
    }
    // Lift `committed` to its verifier-visible content: Merkle roots. (Its
    // `CommittedW` additionally owns a `LigeroProverState`: the encoded codeword
    // AND the message: plus a `DeviceResident` handle, none of which the
    // verifier reads.) See `crate::verifier_boundary` for the entry point that
    // starts from that content instead of arriving at it.
    let per_layer: Vec<(Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>)> =
        committed
            .iter()
            .map(|lc| {
                (
                    vec![lc.wq.c.clone()],
                    vec![lc.wo.c.clone()],
                    vec![lc.wk.c.clone()],
                    vec![lc.wv.c.clone()],
                )
            })
            .collect();
    let views: Vec<LayerVerifyView<'_>> = committed
        .iter()
        .zip(caps)
        .zip(&per_layer)
        .map(|((lc, cap), (wq, wo, wk, wv))| LayerVerifyView {
            wq,
            wo,
            wk,
            wv,
            gate: &lc.gate.c,
            up: &lc.up.c,
            down: &lc.down.c,
            declared: cap.declared.clone(),
            constants: cap.constants(),
            table: &cap.table,
        })
        .collect();
    verify_model_sound_views(
        pcs, x0_c, x0_frac, w_unemb_c, tok, &views, adims, ldims, hdims, logits_value, t, proof,
        layers, silu_specs, leaves, rope_cfg, hide_acts,
    )
}
