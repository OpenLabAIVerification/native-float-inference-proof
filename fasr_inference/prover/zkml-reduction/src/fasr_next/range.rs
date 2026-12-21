//! RG: the shared tagged range table of one layer (spec v1.2.1 1.5.5) and the
//! limb layout of 9.1.
//!
//! Region 0 (`j < 2^RT`): `j + mu * RT`. Region 1: for each width `b` of `W'`
//! (sorted descending), a block aligned to `2^b` holds `j + mu * b`; every
//! other entry holds `0 + mu * RT`. The verifier evaluates the MLE in closed
//! form, so it never sweeps `2^(RT+1)` entries.

use super::field::{B, ChallengeField, eq_eval, id_mle};

/// Production `RT`.
pub const RT: u32 = 24;

/// Limb widths of a leg of width `b`, little-endian; the last is the top limb.
pub fn limb_widths(b: u32, rt: u32) -> Vec<u32> {
    let k = b.div_ceil(rt);
    let mut v = vec![rt; k as usize - 1];
    v.push(b - rt * (k - 1));
    v
}

/// The block offsets of region 1, for the sorted descending width set `W'`.
pub fn region1_blocks(rt: u32, widths: &[u32]) -> Vec<(u32, u64)> {
    let mut w: Vec<u32> = widths.iter().copied().filter(|&b| b < rt).collect();
    w.sort_unstable_by(|a, b| b.cmp(a));
    w.dedup();
    let mut off: u64 = 0;
    let mut out = Vec::with_capacity(w.len());
    for b in w {
        let a = 1u64 << b;
        off = off.div_ceil(a) * a;
        out.push((b, off));
        off += a;
    }
    out
}

/// Entry `j` of the tagged range table as `(value, tag)` in O(|blocks|),
/// equal to `table_entries(rt, widths)[j]` for `blocks = region1_blocks(rt, widths)`.
#[inline]
pub fn table_entry(rt: u32, blocks: &[(u32, u64)], j: usize) -> (u64, u32) {
    let half = 1usize << rt;
    if j < half {
        return (j as u64, rt);
    }
    let r = (j - half) as u64;
    if blocks.last().is_none_or(|&(b, off)| r >= off + (1u64 << b)) {
        return (0, rt);
    }
    for &(b, off) in blocks {
        let end = off + (1u64 << b);
        if r < end {
            return if r >= off { (r - off, b) } else { (0, rt) };
        }
    }
    (0, rt)
}

/// Entry `j` as `(value, tag)` (prover side and tests).
pub fn table_entries(rt: u32, widths: &[u32]) -> Vec<(u64, u32)> {
    let half = 1usize << rt;
    let mut t: Vec<(u64, u32)> = (0..half as u64).map(|j| (j, rt)).collect();
    t.extend(std::iter::repeat_n((0u64, rt), half));
    for (b, off) in region1_blocks(rt, widths) {
        for j in 0..(1u64 << b) {
            t[half + (off + j) as usize] = (j, b);
        }
    }
    t
}

/// Index of the entry for value `v` at tag `b`; `None` if `v >= 2^b`.
pub fn entry_index(rt: u32, widths: &[u32], v: u64, b: u32) -> Option<usize> {
    if b > 63 || v >> b != 0 {
        return None;
    }
    if b == rt {
        return Some(v as usize);
    }
    let (_, off) = region1_blocks(rt, widths)
        .into_iter()
        .find(|&(bb, _)| bb == b)?;
    Some((1usize << rt) + (off + v) as usize)
}

/// The table MLE at `z` (`rt + 1` coordinates) with tag challenge `mu`.
pub fn table_mle<C: ChallengeField>(rt: u32, widths: &[u32], mu: C, z: &[C]) -> Option<C> {
    let rt_u = rt as usize;
    if z.len() != rt_u + 1 {
        return None;
    }
    let e = |v: u64| C::from_base(B::from(v));
    let one = C::one();
    let base_tag = mu * e(rt as u64);
    let region0 = id_mle(&z[..rt_u]) + base_tag;
    let mut region1 = base_tag;
    for (b, off) in region1_blocks(rt, widths) {
        let bu = b as usize;
        let hi_bits: Vec<C> = (bu..rt_u).map(|i| e((off >> i) & 1)).collect();
        let ind = eq_eval(&z[bu..rt_u], &hi_bits)?;
        region1 += ind * (id_mle(&z[..bu]) + mu * (e(b as u64) - e(rt as u64)));
    }
    let zr = z[rt_u];
    Some((one - zr) * region0 + zr * region1)
}
