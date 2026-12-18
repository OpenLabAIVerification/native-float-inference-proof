//! The layer mask slot of oracle 1 (main) under the masked build (d0 D17): where it
//! sits, and how the round-mask blocks, scalar groups and FT blinding columns fill it.
//! Shape-only code: no secret value is read here.

use crate::fasr_next::field::B;
use crate::fasr_next::fs::{FsChain, Tag};
use super::msc_prove::{block_cells, cell_in_block, coeff_start, mask_counter, MASK_DEGREE_MAX};

/// Cells of the slot: `2^19`.
pub const LAYER_SLOT_LOG: u32 = 19;
pub const LAYER_SLOT_CELLS: u64 = 1 << LAYER_SLOT_LOG;

/// The slot `[2^log_n - 2^20, 2^log_n - 2^19)` of the main oracle `(log_n, log_m)` for a layer
/// whose data ends at `data_end` (highest used cell + 1). At `(31, 6)` the start is
/// 2,146,435,072 (index >> 19 = 4094). Refused by name: the data reaches the slot, the oracle
/// is too small for it, or the slot meets the pad sub-cube `[2^log_n - 2048 2^log_m, 2^log_n)` (d0 v7 D15).
pub fn layer_mask_slot(log_n: u32, log_m: u32, data_end: u64) -> Result<(u64, u64), String> {
    if log_n < 21 || log_n > 40 {
        return Err(format!("layer mask slot: main oracle 2^{log_n} cells has no room for the slot"));
    }
    let top = 1u64 << log_n;
    let (start, end) = (top - (1 << (LAYER_SLOT_LOG + 1)), top - LAYER_SLOT_CELLS);
    if 11 + log_m > LAYER_SLOT_LOG {
        return Err(format!("layer mask slot: pad sub-cube of 2^{} cells meets the slot", 11 + log_m));
    }
    if data_end > start {
        return Err(format!("layer data reaches the mask slot: data end {data_end} above slot start {start}"));
    }
    Ok((start, end))
}

/// The fixed regions of the layer slot (d0 v4 D17), as offsets inside the slot. No offset moves
/// when a count moves.
pub const R_B_START: u64 = 0;
pub const R_B_CELLS: u64 = 393_216;
pub const R_S_START: u64 = R_B_START + R_B_CELLS;
pub const R_S_CELLS: u64 = 65_536;
pub const R_F_START: u64 = R_S_START + R_S_CELLS;
pub const R_F_CELLS: u64 = 32_768;
pub const R_C_START: u64 = R_F_START + R_F_CELLS;
pub const R_C_CELLS: u64 = 32_768;
/// Cells of the frame of one round block (a 16-cell block fills its low 16 cells).
pub const ROUND_FRAME: u64 = 32;
/// Maximum number of 32-cell round frames in region R-B (`393_216 / 32 = 12_288`).
pub const R_B_MAX_FRAMES: u64 = R_B_CELLS / ROUND_FRAME;

/// First cell of the layer slot of the main oracle of `2^log_n` cells: `B = 2^log_n - 2^20`.
pub fn slot_base(log_n: u32) -> u64 {
    slot_base_checked(log_n).unwrap_or_else(|| panic!("main oracle of 2^{log_n} cells has no layer slot"))
}

/// [`slot_base`], or `None` unless `20 <= log_n < 64`.
pub fn slot_base_checked(log_n: u32) -> Option<u64> {
    1u64.checked_shl(log_n)?.checked_sub(1 << (LAYER_SLOT_LOG + 1))
}

/// Checked frame of round `j` of unit-round index `r_i` inside region R-B: `B + 32 (R_i + j)`.
/// Refuses any `(r_i, j)` whose frame reaches or crosses `R_B_MAX_FRAMES` (into region R-S).
pub fn round_frame_cell_checked(log_n: u32, r_i: u64, j: u64) -> Result<u64, String> {
    let base = slot_base_checked(log_n)
        .ok_or_else(|| format!("round_frame_cell: main oracle of 2^{log_n} cells has no layer slot"))?;
    let idx = r_i
        .checked_add(j)
        .ok_or_else(|| format!("round_frame_cell: R-B capacity overflow ({r_i} + {j})"))?;
    if idx >= R_B_MAX_FRAMES {
        return Err(format!(
            "round_frame_cell: R-B capacity overflow: frame {idx} >= {R_B_MAX_FRAMES} (r_i={r_i}, j={j})"
        ));
    }
    Ok(base + R_B_START + ROUND_FRAME * idx)
}

/// Frame of round `j` of unit-round index `r_i` (rounds counted over the D7 list): `B + 32 (R_i + j)`.
/// Panics if `(r_i + j) >= R_B_MAX_FRAMES` so a frame never aliases into region R-S.
pub fn round_frame_cell(log_n: u32, r_i: u64, j: u64) -> u64 {
    round_frame_cell_checked(log_n, r_i, j).unwrap_or_else(|e| panic!("{e}"))
}

/// Cell 0 of scalar group `q` (R-S, d0 v4 D14): `B + 393,216 + 4 q`.
pub fn scal_group_cell(log_n: u32, q: u64) -> u64 {
    slot_base(log_n) + R_S_START + 4 * q
}

/// Cell 0 of the FT child scalar group `h` of unit `V_f` at round index `v` (R-F): `B + 458,752 +
/// 4 (4 V_f + 4 v + h)`.
pub fn ftsc_group_cell(log_n: u32, v_f: u64, v: u64, h: u64) -> u64 {
    slot_base(log_n) + R_F_START + 4 * (4 * v_f + 4 * v + h)
}

/// Where the parts of one layer's slot sit, as offsets inside the slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotPlan {
    /// Offset of the block of every round, in schedule order: `32 (R_i + j)` in region R-B.
    pub blocks: Vec<u64>,
    pub groups_start: u64,
    pub ftsc_start: u64,
    pub ft_start: u64,
}

/// The layer slot's regions (d0 v4 D17): round-mask frames of 32 cells in R-B (`round_degs` = the
/// mask degree `d'` of every round of every unit in the D7 list order), `n_groups` scalar groups
/// of 4 cells in R-S (D14), `n_ftsc` FT child scalar groups of 4 cells in R-F, and `ft_cells`
/// FT blinding cells in R-C. Refused by name when a region overflows or a degree is off the
/// table.
pub fn plan_slot(round_degs: &[usize], n_groups: u64, n_ftsc: u64, ft_cells: u64) -> Result<SlotPlan, String> {
    let mut blocks = Vec::with_capacity(round_degs.len());
    for (j, &d) in round_degs.iter().enumerate() {
        block_cells(d).map_err(|e| format!("layer mask slot: round {j}: {e}"))?;
        blocks.push(R_B_START + ROUND_FRAME * j as u64);
    }
    let over = |region: &str, got: u64, cap: u64| -> Result<(), String> {
        if got > cap {
            return Err(format!("layer mask slot overflow: region {region} holds {got} cells of {cap}"));
        }
        Ok(())
    };
    over("R-B", ROUND_FRAME * round_degs.len() as u64, R_B_CELLS)?;
    over("R-S", 4 * n_groups, R_S_CELLS)?;
    over("R-F", 4 * n_ftsc, R_F_CELLS)?;
    over("R-C", ft_cells, R_C_CELLS)?;
    debug_assert!(round_degs.iter().all(|&d| d <= MASK_DEGREE_MAX));
    Ok(SlotPlan { blocks, groups_start: R_S_START, ftsc_start: R_F_START, ft_start: R_C_START })
}

/// Frames of the FT blinding region R-C (d0 v4 D17): stack `f` with `ks[f] = k_f` takes a frame
/// of `8 x 2^k_f` cells, aligned to its size; frames go in decreasing size, then stack order,
/// from the region base. Returns the frame offset of every stack (inside R-C). Refused by name:
/// a size over the region.
pub fn ftbl_frames(ks: &[u32]) -> Result<Vec<u64>, String> {
    let mut order: Vec<usize> = (0..ks.len()).collect();
    order.sort_by_key(|&f| (std::cmp::Reverse(ks[f]), f));
    let mut off = vec![0u64; ks.len()];
    let mut at = 0u64;
    for f in order {
        if ks[f] > 20 {
            return Err(format!("layer mask slot: FT stack {f} of 2^{} entries has no frame", ks[f]));
        }
        let size = 8u64 << ks[f];
        if at % size != 0 {
            return Err(format!("layer mask slot: FT frame of stack {f} not aligned at {at}"));
        }
        off[f] = at;
        at += size;
    }
    if at > R_C_CELLS {
        return Err(format!("layer mask slot overflow: region R-C holds {at} cells of {R_C_CELLS}"));
    }
    Ok(off)
}

/// Cell of entry `u`, column `w` (0 = c, 1 = d), coordinate `t` of the frame of a stack with
/// `2^k` entries: `frame + u + 2^k (w + 2 t)` (d0 v4 D17, R-C); `t = 3` is the zero cell.
pub fn ftbl_cell(frame: u64, k: u32, u: u64, w: u64, t: u64) -> Result<u64, String> {
    if u >= 1 << k || w > 1 || t > 3 {
        return Err(format!("layer mask slot: FT cell (u {u}, w {w}, t {t}) outside a frame of 2^{k}"));
    }
    Ok(frame + u + (1u64 << k) * (w + 2 * t))
}

/// CPU reference of the FT blinding value (d0 D6 `fasr.zf.ftbl.v1`): label `(space, f, 3 (2 u + w)
/// + t)`, `u` the tree index, `w = 0` for c_u and 1 for d_u, as the device kernel computes it.
pub fn ftbl_value(seed: &[u8; 32], space: u32, f: u32, u: u64, w: u64, t: u64) -> u64 {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(b"fasr.zf.ftbl.v1\0");
    l[16..20].copy_from_slice(&space.to_le_bytes());
    l[20..24].copy_from_slice(&f.to_le_bytes());
    l[24..].copy_from_slice(&(3 * (2 * u + w) + t).to_le_bytes());
    let p = 18_446_744_069_414_584_321u128;
    blake3::keyed_hash(seed, &l).as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

/// Order guard of the FT blinds c, d of a layer (FB-O1, ZL8 r2 6 (c)): they sit in the layer main
/// commitment (R-C), so the main root must be absorbed before the first ragged-level coin
/// zeta_k of any stack. The lookup gamma may come before the bind. Shape only, no secret.
#[derive(Debug, Default)]
pub struct FtBindOrder {
    written: bool,
    bound: bool,
}

impl FtBindOrder {
    /// c, d of every stack are written (from the device seed) into the slot.
    pub fn blinds_written(&mut self) {
        self.written = true;
    }

    /// The main root holding the slot is absorbed in the transcript.
    pub fn root_absorbed(&mut self) -> Result<(), String> {
        if !self.written {
            return Err("TranscriptOrder: the main root was absorbed before the FT blinds c, d were written".into());
        }
        self.bound = true;
        Ok(())
    }

    /// Call before drawing zeta_k. Refused by name when c, d are not bound.
    pub fn before_zeta_k(&self) -> Result<(), String> {
        if !self.bound {
            return Err("TranscriptOrder: FT blind c, d not bound before zeta_k".into());
        }
        Ok(())
    }
}

/// The caller of [`FtBindOrder`]: wraps the layer chain, notes the absorb of the main root and
/// refuses the first squeeze under the zeta_k tag when c, d are not bound (the fault is kept and
/// read by `finish`, a squeeze cannot return an error). Forwards every event. `tx_state` is
/// `None`, so a device loop cannot run past it unseen. Shape only, no secret.
pub struct FtBindChain<'a, F: FsChain> {
    inner: &'a mut F,
    order: FtBindOrder,
    main_root: Tag,
    zeta: Tag,
    fault: Option<String>,
    zeta_squeezes: usize,
}

impl<'a, F: FsChain> FtBindChain<'a, F> {
    pub fn new(inner: &'a mut F, main_root: Tag, zeta: Tag) -> Self {
        FtBindChain { inner, order: FtBindOrder::default(), main_root, zeta, fault: None, zeta_squeezes: 0 }
    }

    /// c, d of every stack are in the slot (device scatter done), before the root is absorbed.
    pub fn blinds_written(&mut self) {
        self.order.blinds_written();
    }

    /// The first order fault, if any.
    pub fn fault(&self) -> Option<&str> {
        self.fault.as_deref()
    }

    /// Ok with the number of zeta_k squeezes checked (nonzero), or the first fault by name.
    pub fn finish(self) -> Result<usize, String> {
        if let Some(e) = self.fault {
            return Err(e);
        }
        if self.zeta_squeezes == 0 {
            return Err("TranscriptOrder: no zeta_k squeeze was checked".into());
        }
        Ok(self.zeta_squeezes)
    }
}

impl<F: FsChain> FsChain for FtBindChain<'_, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        if tag == self.main_root {
            if let Err(e) = self.order.root_absorbed() {
                self.fault.get_or_insert(e);
            }
        }
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        if tag == self.zeta {
            self.zeta_squeezes += 1;
            if let Err(e) = self.order.before_zeta_k() {
                self.fault.get_or_insert(e);
            }
        }
        self.inner.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
}

/// One masked unit of a layer: its instance number and the mask degree `d'` of every round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub inst: u32,
    pub degs: Vec<usize>,
}

/// The mask space of layer `l` (d0 D7): `0` is `O_end`, `1 + l` is layer `l`.
pub fn layer_space(layer: u32) -> u32 {
    1 + layer
}

pub fn layer_slot_cells(
    layer: u32,
    log_n: u32,
    log_m: u32,
    data_end: u64,
    units: &[Unit],
    groups: &[[u64; 4]],
    ftsc: &[[u64; 4]],
    ft: &[u64],
    mask_words: &mut dyn FnMut(u32, u32, u64) -> Result<Vec<u64>, String>,
) -> Result<(u64, Vec<u64>), String> {
    let (start, _) = layer_mask_slot(log_n, log_m, data_end)?;
    let round_degs: Vec<usize> = units.iter().flat_map(|u| u.degs.iter().copied()).collect();
    let plan = plan_slot(&round_degs, groups.len() as u64, ftsc.len() as u64, ft.len() as u64)?;
    let mut cells = vec![0u64; LAYER_SLOT_CELLS as usize];
    let mut g = 0usize;
    for u in units {
        let n = 3 * coeff_start(&u.degs, u.degs.len());
        let mut words = mask_words(layer_space(layer), u.inst, n)?;
        if words.len() as u64 != n {
            return Err(format!("layer mask slot: unit {} got {} mask words, wants {n}", u.inst, words.len()));
        }
        for (j, &d) in u.degs.iter().enumerate() {
            let base = plan.blocks[g + j] as usize;
            for e in 0..=d {
                for t in 0..3 {
                    cells[base + cell_in_block(d, e, t)?] = words[mask_counter(&u.degs, j, e, t)? as usize];
                }
            }
        }
        g += u.degs.len();
        words.fill(0);
        std::hint::black_box(&words);
    }
    for (i, grp) in groups.iter().enumerate() {
        cells[plan.groups_start as usize + 4 * i..][..4].copy_from_slice(grp);
    }
    for (i, grp) in ftsc.iter().enumerate() {
        cells[plan.ftsc_start as usize + 4 * i..][..4].copy_from_slice(grp);
    }
    cells[plan.ft_start as usize..][..ft.len()].copy_from_slice(ft);
    Ok((start, cells))
}

/// X7 DS round counts per layer: 8 degree-2 rounds for Fp8, 16 degree-2 rounds for Bf16.
pub const X7_K_FP8: usize = 8;
pub const X7_K_BF16: usize = 16;
/// X7 DS mask degree at every round (degree 2: 9 mask words / 16-cell block in a 32-cell frame).
pub const X7_ROUND_DEG: usize = 2;
/// Appended R-B round frames per layer for X7 DS (`8 + 16 = 24`).
pub const X7_FRAMES_PER_LAYER: u64 = (X7_K_FP8 + X7_K_BF16) as u64;
/// Appended R-B cells per layer for X7 DS (`24 * 32 = 768`).
pub const X7_CELLS_PER_LAYER: u64 = X7_FRAMES_PER_LAYER * ROUND_FRAME;

/// Named refusal prefixes of the X7 DS R-B census check.
pub const NAME_X7_CENSUS_INST: &str = "x7 census: (space, inst) used twice";
pub const NAME_X7_CENSUS_FRAME: &str = "x7 census: round frames overlap";
pub const NAME_X7_CENSUS_CAP: &str = "x7 census: frames past the R-B region";

const _: () = assert!(X7_FRAMES_PER_LAYER == 24 && X7_CELLS_PER_LAYER == 768);
const _: () = assert!(R_B_MAX_FRAMES == 12_288 && R_B_MAX_FRAMES * ROUND_FRAME == R_B_CELLS);

/// Placement of one X7 DS unit inside a layer's R-B region, appended after all D7 round frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X7UnitPlacement {
    pub space: u32,
    pub inst: u32,
    pub first_round: u64,
    pub rounds: usize,
    pub deg: usize,
    pub first_cell: u64,
}

/// The 2 appended X7 DS units of one layer (`fp8` at `R_l..R_l+8`, `bf16` at `R_l+8..R_l+24`),
/// derived from the layer's existing unit table with zero literal instance IDs and zero shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X7LayerPlan {
    pub layer: u32,
    pub base_rounds: u64,
    pub fp8: X7UnitPlacement,
    pub bf16: X7UnitPlacement,
}

impl X7LayerPlan {
    /// The 2 appended [`Unit`] entries (`fp8`, then `bf16`) for [`layer_slot_cells`].
    pub fn units(&self) -> [Unit; 2] {
        [
            Unit { inst: self.fp8.inst, degs: vec![self.fp8.deg; self.fp8.rounds] },
            Unit { inst: self.bf16.inst, degs: vec![self.bf16.deg; self.bf16.rounds] },
        ]
    }
}

/// Plan the 24 appended X7 DS R-B frames of `layer` from its existing D7 unit table (no existing
/// `R_i` shifts; `inst` starts at `max(existing.inst) + 1`, never a literal; `space = 1 + layer`).
/// Refused by name if `R_l + 24 > R_B_MAX_FRAMES` or `inst` overflows `u32`.
pub fn plan_x7_layer(layer: u32, existing_units: &[Unit]) -> Result<X7LayerPlan, String> {
    let base_rounds: u64 = existing_units.iter().map(|u| u.degs.len() as u64).sum();
    let total_rounds = base_rounds
        .checked_add(X7_FRAMES_PER_LAYER)
        .ok_or_else(|| format!("{NAME_X7_CENSUS_CAP}: round count overflow"))?;
    if total_rounds > R_B_MAX_FRAMES {
        return Err(format!(
            "{NAME_X7_CENSUS_CAP}: layer {layer} needs {total_rounds} frames ({} cells) of {R_B_MAX_FRAMES} ({R_B_CELLS} cells)",
            total_rounds * ROUND_FRAME
        ));
    }
    let next_inst = match existing_units.iter().map(|u| u.inst).max() {
        None => 0u32,
        Some(m) => m
            .checked_add(1)
            .ok_or_else(|| format!("{NAME_X7_CENSUS_INST}: inst overflow past u32::MAX"))?,
    };
    let bf16_inst = next_inst
        .checked_add(1)
        .ok_or_else(|| format!("{NAME_X7_CENSUS_INST}: bf16 inst overflow past u32::MAX"))?;
    let space = layer_space(layer);
    let r_fp8 = base_rounds;
    let r_bf16 = base_rounds + X7_K_FP8 as u64;
    Ok(X7LayerPlan {
        layer,
        base_rounds,
        fp8: X7UnitPlacement {
            space,
            inst: next_inst,
            first_round: r_fp8,
            rounds: X7_K_FP8,
            deg: X7_ROUND_DEG,
            first_cell: R_B_START + ROUND_FRAME * r_fp8,
        },
        bf16: X7UnitPlacement {
            space,
            inst: bf16_inst,
            first_round: r_bf16,
            rounds: X7_K_BF16,
            deg: X7_ROUND_DEG,
            first_cell: R_B_START + ROUND_FRAME * r_bf16,
        },
    })
}

/// Append the 2 X7 DS units of `layer` to a clone of `existing_units` without moving any existing
/// unit or frame.
pub fn append_x7_units(layer: u32, existing_units: &[Unit]) -> Result<(Vec<Unit>, X7LayerPlan), String> {
    let x7 = plan_x7_layer(layer, existing_units)?;
    let mut out = Vec::with_capacity(existing_units.len() + 2);
    out.extend_from_slice(existing_units);
    out.extend(x7.units());
    Ok((out, x7))
}

/// [`plan_slot`] with the 24 degree-2 X7 DS round frames appended at the end of `round_degs`.
/// Returns `(plan, first_round_fp8, first_round_bf16)` with zero shifts to `0..round_degs.len()`.
pub fn plan_slot_with_x7(
    round_degs: &[usize],
    n_groups: u64,
    n_ftsc: u64,
    ft_cells: u64,
) -> Result<(SlotPlan, u64, u64), String> {
    let r_l = round_degs.len() as u64;
    let mut all = Vec::with_capacity(round_degs.len() + X7_FRAMES_PER_LAYER as usize);
    all.extend_from_slice(round_degs);
    all.extend(std::iter::repeat(X7_ROUND_DEG).take(X7_FRAMES_PER_LAYER as usize));
    let plan = plan_slot(&all, n_groups, n_ftsc, ft_cells)?;
    Ok((plan, r_l, r_l + X7_K_FP8 as u64))
}

/// Census check over explicit `(space, inst, first_round, rounds)` R-B entries of 1 layer (or
/// across multiple spaces): verifies every `(space, inst)` is unique, every `(space, frame)`
/// lies inside `R-B` (`first_round + rounds <= R_B_MAX_FRAMES`), and no two frames in the same
/// space overlap. Returns the total number of R-B frames checked.
pub fn check_layer_rb_entries(entries: &[(u32, u32, u64, usize)]) -> Result<u64, String> {
    use std::collections::BTreeSet;
    let mut seen_inst: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut seen_frame: BTreeSet<(u32, u64)> = BTreeSet::new();
    let mut total = 0u64;
    for &(space, inst, first_round, rounds) in entries {
        if !seen_inst.insert((space, inst)) {
            return Err(format!("{NAME_X7_CENSUS_INST}: space {space} inst {inst}"));
        }
        let end = first_round
            .checked_add(rounds as u64)
            .ok_or_else(|| format!("{NAME_X7_CENSUS_CAP}: frame index overflow for ({space}, {inst})"))?;
        if end > R_B_MAX_FRAMES {
            return Err(format!(
                "{NAME_X7_CENSUS_CAP}: space {space} inst {inst} ends at frame {end} > {R_B_MAX_FRAMES}"
            ));
        }
        for j in 0..rounds as u64 {
            let r = first_round + j;
            if !seen_frame.insert((space, r)) {
                return Err(format!("{NAME_X7_CENSUS_FRAME}: space {space} frame {r} (cell {})", R_B_START + ROUND_FRAME * r));
            }
            total += 1;
        }
    }
    Ok(total)
}

/// Census check for a sequential list of layer [`Unit`]s in `layer` (`space = layer_space(layer)`).
pub fn check_layer_rb_census(layer: u32, units: &[Unit]) -> Result<u64, String> {
    let space = layer_space(layer);
    let mut entries = Vec::with_capacity(units.len());
    let mut r = 0u64;
    for u in units {
        entries.push((space, u.inst, r, u.degs.len()));
        r += u.degs.len() as u64;
    }
    check_layer_rb_entries(&entries)
}

/// Scalar groups of region R-S (d0 v7 D14, D17): `R_S_CELLS / 4`.
pub const R_S_GROUPS: u64 = R_S_CELLS / 4;

pub const N3_OPTA_RS_GROUP_FIRST: u64 = 16_356;
pub const N3_OPTA_RB_FRAME_FIRST: u64 = 12_253;
pub const N3_RG_RB_FRAME_FIRST: u64 = 12_117;
pub const N3_RG_RB_FRAMES: u64 = 136;
pub const N3_RG_ROOT_RS_GROUP: u64 = 16_355;
pub const E5_FOLD_RS_GROUP: u64 = 16_354;
pub const PORT_FULL_X7_RB_FRAME_CAP: u64 = 4_800;
/// Mode T v2 (`0xF7`, CC-39a Step B) Site 0 `R-S` scalar band anchored below `E5_FOLD_RS_GROUP`:
/// 108 groups `[16_246..16_354)` (`M_Z` + `M_COL[1..=107]`; `M_G` stays at `16_383`).
pub const N3_V2_SITE0_RS_COUNT: u64 = 108;
pub const N3_V2_SITE0_RS_FIRST: u64 = E5_FOLD_RS_GROUP - N3_V2_SITE0_RS_COUNT;
/// Mode T v2 (`0xF7`, CC-39a Step C) multi-site `R-S` floor (32-cell aligned: `1_982 * 8 = 15_856`).
pub const N3_V7_RS_FLOOR: u64 = 15_856;
/// Site 1 (`X2(l)`) `R-S` Block32 round frames: `35` frames x `8` groups = `280` groups `[15_856..16_136)`.
pub const N3_V7_SITE1_BLOCK_RS_FIRST: u64 = 15_856;
pub const N3_V7_SITE1_BLOCK_FRAMES: u64 = 35;
/// Unused alignment pad group between Site 1 Block32 frames and Site 1 scalars (`q = 16_136`, 0-read).
pub const N3_V7_SITE1_ALIGN_PAD_RS: u64 = 16_136;
/// Site 1 (`X2(l)`) `R-S` scalar masks: `109` groups `[16_137..16_246)` (`M_G_x2`, `M_Z_x2`, `M_COL_x2[1..=107]`).
pub const N3_V7_SITE1_SCAL_RS_FIRST: u64 = 16_137;
pub const N3_MG_X2_RS_GROUP: u64 = 16_137;
pub const N3_MZ_X2_RS_GROUP: u64 = 16_138;
pub const N3_MCOL_X2_RS_FIRST: u64 = 16_139;
const _: () = assert!(N3_OPTA_RS_GROUP_FIRST + 28 == R_S_GROUPS);
const _: () = assert!(N3_OPTA_RB_FRAME_FIRST + 35 == R_B_CELLS / ROUND_FRAME);
const _: () = assert!(N3_RG_RB_FRAME_FIRST + N3_RG_RB_FRAMES == N3_OPTA_RB_FRAME_FIRST);
const _: () = assert!(E5_FOLD_RS_GROUP + 1 == N3_RG_ROOT_RS_GROUP);
const _: () = assert!(N3_RG_ROOT_RS_GROUP + 1 == N3_OPTA_RS_GROUP_FIRST);
const _: () = assert!(N3_V2_SITE0_RS_FIRST == 16_246);
const _: () = assert!(N3_V2_SITE0_RS_FIRST + N3_V2_SITE0_RS_COUNT == E5_FOLD_RS_GROUP);
const _: () = assert!(N3_V2_SITE0_RS_FIRST + N3_V2_SITE0_RS_COUNT < N3_OPTA_RS_GROUP_FIRST);
const _: () = assert!(N3_V7_RS_FLOOR == 1_982 * 8 && N3_V7_RS_FLOOR % 8 == 0, "N3_V7_RS_FLOOR 32-cell aligned");
const _: () = assert!((R_S_START + 4 * N3_V7_SITE1_BLOCK_RS_FIRST) % 32 == 0, "Site 1 Block32 frames 32-cell aligned");
const _: () = assert!(N3_V7_SITE1_BLOCK_RS_FIRST == N3_V7_RS_FLOOR);
const _: () = assert!(N3_V7_SITE1_BLOCK_RS_FIRST + N3_V7_SITE1_BLOCK_FRAMES * 8 == N3_V7_SITE1_ALIGN_PAD_RS);
const _: () = assert!(N3_V7_SITE1_ALIGN_PAD_RS + 1 == N3_V7_SITE1_SCAL_RS_FIRST);
const _: () = assert!(N3_MG_X2_RS_GROUP == N3_V7_SITE1_SCAL_RS_FIRST);
const _: () = assert!(N3_MZ_X2_RS_GROUP == N3_MG_X2_RS_GROUP + 1);
const _: () = assert!(N3_MCOL_X2_RS_FIRST == N3_MZ_X2_RS_GROUP + 1);
const _: () = assert!(N3_MCOL_X2_RS_FIRST + 107 == N3_V2_SITE0_RS_FIRST);
const _: () = assert!(E5_FOLD_RS_GROUP - N3_V7_RS_FLOOR == 498, "498 total R-S groups reserved for 2-site Mode T v2");

/// Label kind of the home scalar masks (d0 v7 D6 `fasr.zf.scal.v1`), 15 bytes zero padded to 16.
pub const SCAL_KIND: [u8; 16] = *b"fasr.zf.scal.v1\0";

/// Label of coordinate `t` of scalar `q` of the home opening in space `space` (d0 v7 D8: `(a, b, c)
/// = (space s of O, q = index in S_O, t)`): kind || u32 a || u32 b || u64 c, little-endian.
/// Refused by name: `t` not in 0..2.
pub fn scal_label(space: u32, q: u32, t: u32) -> Result<[u8; 32], String> {
    if t > 2 {
        return Err(format!("scalar label: coordinate t {t} not in 0..2"));
    }
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(&SCAL_KIND);
    l[16..20].copy_from_slice(&space.to_le_bytes());
    l[20..24].copy_from_slice(&q.to_le_bytes());
    l[24..].copy_from_slice(&(t as u64).to_le_bytes());
    Ok(l)
}

/// Offset inside the layer slot of cell `t` of scalar group `q` (d0 v7 D14, D17 R-S): `R_S_START +
/// 4 q + t`; `t = 3` is the zero cell. Refused by name: a group past R-S, `t` over 3.
pub fn scal_cell(q: u64, t: u64) -> Result<u64, String> {
    if q >= R_S_GROUPS {
        return Err(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got index {q}"));
    }
    if t > 3 {
        return Err(format!("scalar group: cell {t} not in 0..3"));
    }
    Ok(R_S_START + 4 * q + t)
}

/// O_end mask slot (oracle 6, d0 D18): frame stride of 1 round block. The weight blocks use
/// 16 cells each (12,108 x 16 = 193,728), so the O_end frame is NOT the 32-cell layer frame.
pub const OEND_FRAME: u64 = crate::fasr_next::c2p::msc::MSC_BLOCK;
/// Round units of the weight blocks: the head frame starts at the first spare cell after them.
pub const HEAD_ROUND0: u64 = 12_108;
/// Head scalar groups at the O_end slot (PROPOSED size: 539 groups x 4 cells, the D8 (e) bound).
pub const OEND_SCAL_CELLS: u64 = 2_156;

pub const OEND_SCAL_CELLS_C1B: u64 = 5_636;
/// Scalar groups in the unified C1b O_end scalar region (`OEND_SCAL_CELLS_C1B / 4`).
pub const OEND_SCAL_GROUPS_C1B: u64 = 1_409;
/// First O_end scalar group of part-5 `u` finals (`q = 535..=566`, 32 groups).
pub const Q_RSL0: u64 = 535;
/// First O_end scalar group of part-8 class C finals (`q = 567..=1222`, 656 groups).
pub const Q_C0: u64 = 567;
/// First O_end scalar group of parts 9/11 RTIE scalars (`q = 1223..=1382`, 160 groups).
pub const Q_RTIE0: u64 = 1_223;
/// First O_end scalar group of the live head scalars of parts 3/12 (`q = 1383..=1391`, 9 groups).
pub const Q_HEAD_LIVE0: u64 = 1_383;
/// The O_end scalar group of the unembed home of part 4 and part 13 (`q = 1392`, 1 group).
pub const Q_UNEMBED: u64 = 1_392;
/// First O_end scalar group of the n3 scalars of parts 3/12 (`q = 1393..=1404`, 12 groups).
pub const Q_N3_0: u64 = 1_393;
/// First O_end scalar group of the 4 RTIE blinds `c_W, c_T, d_W, d_T` (`q = 1405..=1408`).
pub const Q_RTIE_BLIND0: u64 = 1_405;
/// Cells of the 39 head round blocks (21 + 18 rounds x 16) that follow the weight blocks.
pub const HEAD_CELLS: u64 = 39 * 16;
const _: () = assert!(OEND_SCAL_CELLS <= crate::fasr_next::c2p::msc::MSC_SLOT_CELLS - 12_108 * 16 - HEAD_CELLS);
const _: () = assert!(OEND_SCAL_CELLS_C1B == OEND_SCAL_GROUPS_C1B * 4);
const _: () = assert!(OEND_SCAL_CELLS_C1B <= crate::fasr_next::c2p::msc::MSC_SLOT_CELLS - 12_108 * 16 - HEAD_CELLS);

// ---- OE-X2: reserved RTIE round-block band inside the O_end MSC slot (parts 9/11, oracle 6) ----

/// Cells of the weight blocks at the head of the O_end MSC slot (`HEAD_ROUND0 x 16`).
const OE_WEIGHT_CELLS: u64 = HEAD_ROUND0 * 16;
/// OE-X3 head reserve (80 units x 16 cells), right after the weight blocks.
pub const OEX3_HEAD_RESERVE_CELLS: u64 = 1_280;
/// OE-X1 head-stack FT reserve, right after the OE-X3 head reserve (unread at `0xF5`).
pub const OEX1_HEADST_RESERVE_CELLS: u64 = 4_320;
/// First cell of the OE-X2 RTIE band, relative to the first cell of the MSC slot (`9,112,224` absolute).
pub const OEX2_REL_FIRST: u64 = OE_WEIGHT_CELLS + OEX3_HEAD_RESERVE_CELLS + OEX1_HEADST_RESERVE_CELLS;
/// RTIE big blocks (degree 4, 32 cells): 2 ragged levels and 1 last round per deep level, W 20 + T 21.
pub const OEX2_BIG_BLOCKS: u64 = 41;
/// Cells of 1 RTIE big block.
pub const OEX2_BIG_CELLS: u64 = 32;
/// RTIE small blocks (degree 3, 16 cells): 153 for side W and 171 for side T.
pub const OEX2_SMALL_BLOCKS: u64 = 324;
/// Cells of 1 RTIE small block.
pub const OEX2_SMALL_CELLS: u64 = 16;
/// Cells of the whole OE-X2 band: `41 x 32 + 324 x 16 = 6,496` (365 blocks).
pub const OEX2_BAND_CELLS: u64 = OEX2_BIG_BLOCKS * OEX2_BIG_CELLS + OEX2_SMALL_BLOCKS * OEX2_SMALL_CELLS;
/// First relative cell of the OE-X2 small blocks (big blocks come first, so no pad cell).
pub const OEX2_REL_SMALL_FIRST: u64 = OEX2_REL_FIRST + OEX2_BIG_BLOCKS * OEX2_BIG_CELLS;
/// ZF00 OE-X2B upper reserve after the band (32 cells, unread).
pub const OEX2B_GAP_CELLS: u64 = 32;
/// First relative cell of the unified scalar region of the C1b family.
pub const OEND_C1B_SCAL_REL_FIRST: u64 = crate::fasr_next::c2p::msc::MSC_SLOT_CELLS - OEND_SCAL_CELLS_C1B;
const _: () = assert!(OEX2_REL_FIRST == 199_328, "OE-X2 band: 9,112,224 absolute");
const _: () = assert!(OEX2_BAND_CELLS == 6_496 && OEX2_BIG_BLOCKS + OEX2_SMALL_BLOCKS == 365);
const _: () = assert!(OEX2_REL_FIRST % OEX2_BIG_CELLS == 0 && OEX2_REL_SMALL_FIRST % OEX2_SMALL_CELLS == 0, "block alignment");
const _: () = assert!(OEX2_REL_FIRST >= OE_WEIGHT_CELLS + HEAD_CELLS, "the band starts after the live head frame");
const _: () = assert!(OEX2_REL_FIRST + OEX2_BAND_CELLS + OEX2B_GAP_CELLS == OE_WEIGHT_CELLS + 12_128, "band and gap end at the ZF00 envelope");
const _: () = assert!(OEX2_REL_FIRST + OEX2_BAND_CELLS <= OEND_C1B_SCAL_REL_FIRST, "the band stays below the scalar region");

// ---- OE-X1H: masked head LogUp fraction-tree band inside the O_end MSC slot (oracle 6) ----

/// Number of independent masked head FT instances (`k in 0..2`, matching `SHARED_ALPHA_INSTANCES`).
pub const OEX1H_INSTANCES: u64 = 2;
/// Max witness depth of the head limb range FT (`17 + 1 + 2 = 20` at `1x4096x16`, `<= RTIE_MAX_DEPTH`).
pub const OEX1H_MAX_NW: usize = 20;
/// Max table depth of the head limb range FT (`LOGIT_LIMB_BITS = 15`).
pub const OEX1H_MAX_NT: usize = 15;
/// Big (degree-4, 32-cell) blocks per instance: `2 + 20 = 22` W + `2 + 15 = 17` T = `39`.
pub const OEX1H_BIG_W_PER_INST: u64 = 22;
pub const OEX1H_BIG_T_PER_INST: u64 = 17;
pub const OEX1H_BIG_PER_INST: u64 = OEX1H_BIG_W_PER_INST + OEX1H_BIG_T_PER_INST;
pub const OEX1H_BIG_BLOCKS: u64 = OEX1H_INSTANCES * OEX1H_BIG_PER_INST;
pub const OEX1H_BIG_CELLS: u64 = 32;
/// Small (degree-3, 16-cell) blocks per instance: `20*19/2 = 190` W + `15*14/2 = 105` T = `295`.
pub const OEX1H_SMALL_W_PER_INST: u64 = 190;
pub const OEX1H_SMALL_T_PER_INST: u64 = 105;
pub const OEX1H_SMALL_PER_INST: u64 = OEX1H_SMALL_W_PER_INST + OEX1H_SMALL_T_PER_INST;
pub const OEX1H_SMALL_BLOCKS: u64 = OEX1H_INSTANCES * OEX1H_SMALL_PER_INST;
pub const OEX1H_SMALL_CELLS: u64 = 16;
/// Home scalar groups (4 cells each) per instance: `(6 + 4*20) + (6 + 4*15) = 86 + 66 = 152`.
pub const OEX1H_HOMES_PER_INST: u64 = 152;
pub const OEX1H_HOME_GROUPS: u64 = OEX1H_INSTANCES * OEX1H_HOMES_PER_INST;
/// Blind scalar groups (4 cells each) per instance: `[c_W, c_T, d_W, d_T] = 4`.
pub const OEX1H_BLINDS_PER_INST: u64 = 4;
pub const OEX1H_BLIND_GROUPS: u64 = OEX1H_INSTANCES * OEX1H_BLINDS_PER_INST;
/// First cell of `OE-X1H`, relative to `MSC_SLOT_OFFSET` (`9,118,752` absolute, 32-cell aligned).
pub const OEX1H_REL_FIRST: u64 = OEX2_REL_FIRST + OEX2_BAND_CELLS + OEX2B_GAP_CELLS;
/// First relative cell of `OE-X1H` small blocks (`9,121,248` absolute, 16-cell aligned).
pub const OEX1H_REL_SMALL_FIRST: u64 = OEX1H_REL_FIRST + OEX1H_BIG_BLOCKS * OEX1H_BIG_CELLS;
/// First relative cell of `OE-X1H` home groups (`9,130,688` absolute, 4-cell aligned).
pub const OEX1H_REL_HOMES_FIRST: u64 = OEX1H_REL_SMALL_FIRST + OEX1H_SMALL_BLOCKS * OEX1H_SMALL_CELLS;
/// First relative cell of `OE-X1H` blind groups (`9,131,904` absolute, 4-cell aligned).
pub const OEX1H_REL_BLINDS_FIRST: u64 = OEX1H_REL_HOMES_FIRST + OEX1H_HOME_GROUPS * 4;
/// Total cells of `OE-X1H`: `2,496 + 9,440 + 1,216 + 32 = 13,184` (ends at `9,131,936` absolute).
pub const OEX1H_BAND_CELLS: u64 = OEX1H_BIG_BLOCKS * OEX1H_BIG_CELLS
    + OEX1H_SMALL_BLOCKS * OEX1H_SMALL_CELLS
    + OEX1H_HOME_GROUPS * 4
    + OEX1H_BLIND_GROUPS * 4;
const _: () = assert!(OEX1H_REL_FIRST == 205_856, "OE-X1H band starts at 9,118,752 absolute");
const _: () = assert!(OEX1H_REL_SMALL_FIRST == 208_352, "OE-X1H small blocks start at 9,121,248 absolute");
const _: () = assert!(OEX1H_REL_HOMES_FIRST == 217_792, "OE-X1H homes start at 9,130,688 absolute");
const _: () = assert!(OEX1H_REL_BLINDS_FIRST == 219_008, "OE-X1H blinds start at 9,131,904 absolute");
const _: () = assert!(OEX1H_BAND_CELLS == 13_184, "OE-X1H total is 13,184 cells (ends at 9,131,936)");
const _: () = assert!(
    OEX1H_REL_FIRST % OEX1H_BIG_CELLS == 0
        && OEX1H_REL_SMALL_FIRST % OEX1H_SMALL_CELLS == 0
        && OEX1H_REL_HOMES_FIRST % 4 == 0
        && OEX1H_REL_BLINDS_FIRST % 4 == 0,
    "OE-X1H sub-band alignments"
);
const _: () = assert!(
    OEX1H_REL_FIRST + OEX1H_BAND_CELLS <= OEND_C1B_SCAL_REL_FIRST,
    "OE-X1H stays strictly below the C1b scalar region"
);
const _: () = assert!(
    OEND_C1B_SCAL_REL_FIRST - (OEX1H_REL_FIRST + OEX1H_BAND_CELLS) == 37_468,
    "free cells remaining above OE-X1H before scalars"
);

// ---------------------------------------------------------------------------
// Band OE-N3A: Mode T A_sq scalar mask group in O_end (T39 W0, design 3.1)
//
// Placed immediately above OE-X1H at relative cells [219_040, 219_044)
// (absolute [9_131_936, 9_131_940) in PE(1, 4096, 16)), leaving 37_464 free
// cells before OEND_C1B_SCAL_REL_FIRST (256_508) and moving 0 of the 1_409
// existing C1b O_end scalar groups. Exact 0xF6 only.
// ---------------------------------------------------------------------------

/// Named refusal for an `OE-N3A` cell lookup outside `[219,040, 219,044)` or outside exact `0xF6`.
pub const NAME_N3A_HOME: &str = "OE-N3A cell outside [219,040, 219,044) or outside exact 0xF6";
/// First relative cell of band `OE-N3A` inside the `O_end` MSC slot (`219,040`, 4-cell aligned).
pub const OEN3A_REL_FIRST: u64 = OEX1H_REL_FIRST + OEX1H_BAND_CELLS;
/// Total cells of band `OE-N3A`: 1 scalar group = 4 cells (`[219,040, 219,044)`).
pub const OEN3A_CELLS: u64 = 4;
/// Absolute cell 0 of band `OE-N3A` at `PE(1, 4096, 16)` (`8,912,896 + 219,040 = 9,131,936`).
pub const OEN3A_ABS_FIRST: u64 = crate::fasr_next::c2p::msc::MSC_SLOT_OFFSET + OEN3A_REL_FIRST;
/// Free cells remaining between `OE-N3A` end (`219,044`) and `OEND_C1B_SCAL_REL_FIRST` (`256,508`).
pub const OEND_FREE_AFTER_N3A: u64 = OEND_C1B_SCAL_REL_FIRST - (OEN3A_REL_FIRST + OEN3A_CELLS);

const _: () = assert!(OEN3A_REL_FIRST == 219_040, "OE-N3A starts at relative cell 219,040");
const _: () = assert!(OEN3A_REL_FIRST % 4 == 0, "OE-N3A is 4-cell aligned");
const _: () = assert!(OEN3A_ABS_FIRST == 9_131_936, "OE-N3A starts at absolute cell 9,131,936");
const _: () = assert!(
    OEN3A_REL_FIRST == OEX1H_REL_FIRST + OEX1H_BAND_CELLS,
    "OE-N3A sits immediately above OE-X1H"
);
const _: () = assert!(
    OEN3A_REL_FIRST + OEN3A_CELLS <= OEND_C1B_SCAL_REL_FIRST,
    "OE-N3A stays strictly below OEND_C1B_SCAL_REL_FIRST"
);
const _: () = assert!(
    OEND_FREE_AFTER_N3A == 37_464,
    "37,464 free cells remain between OE-N3A and the 1,409 C1b scalar groups"
);
const _: () = assert!(
    OEND_SCAL_GROUPS_C1B == 1_409,
    "OE-N3A moves 0 of the 1,409 existing O_end scalar groups"
);

/// Checked relative cell `t` (`0..4`) of band `OE-N3A` inside the `O_end` MSC slot.
/// Active at exact `0xF6` only; refuses any other statement byte or `t >= 4` with `NAME_N3A_HOME`.
pub fn oen3a_rel_cell(stmt: u8, t: u64) -> Result<u64, String> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Err(format!("{NAME_N3A_HOME}: stmt {stmt:#04x}"));
    }
    if t >= OEN3A_CELLS {
        return Err(format!("{NAME_N3A_HOME}: coordinate {t} >= {OEN3A_CELLS}"));
    }
    Ok(OEN3A_REL_FIRST + t)
}

/// Checked oracle-6 absolute cell of band `OE-N3A` given the statement's MSC slot base `msc_base`.
/// At `PE(1, 4096, 16)` (`msc_base = 8,912,896`), returns `9,131,936 + t`.
pub fn oen3a_cell(stmt: u8, msc_base: u64, t: u64) -> Result<u64, String> {
    let rel = oen3a_rel_cell(stmt, t)?;
    msc_base
        .checked_add(rel)
        .ok_or_else(|| format!("{NAME_N3A_HOME}: msc_base overflow"))
}

// ---------------------------------------------------------------------------
// Condition C2: Mode T 11-column fixed home in C2P_MAIN(15) below slot_base(log_n)
// (T39 W0, design 3.2). Verified at PE(1, 4096, 16): log_n = 31 unchanged.
// ---------------------------------------------------------------------------

/// Named refusal when the 11 Mode T columns do not fit in `C2P_MAIN(15)` below the layer mask slot.
pub const NAME_N3_MAIN15_ROOM: &str = "Mode T N3 columns do not fit in C2P_MAIN(15) below the layer mask slot";
/// Number of new committed columns added by Mode T (`A1, C0, Rem, S, Ql0, Vl0, L1l0, L1l1, L2l0, L2l1, Asq`).
pub const N3_MAIN15_DATA_COLS: u64 = 11;
/// Row-count exponent `ns` at the record `PE(1, 4096, 16)` shape (`2^12 = 4,096`).
pub const N3_MAIN15_NS_RECORD: u32 = 12;
/// Total cells of the 11 Mode T columns at `ns = 12`: `11 * 4,096 = 45,056`.
pub const N3_MAIN15_CELLS_RECORD: u64 = N3_MAIN15_DATA_COLS * (1u64 << N3_MAIN15_NS_RECORD);
/// Record `C2P_MAIN(15)` `log_n` at `PE(1, 4096, 16)` (unchanged: `31`).
pub const MAIN15_LOG_N_RECORD: u32 = 31;
/// Record `C2P_MAIN(15)` `log_m` at `PE(1, 4096, 16)` (`6`).
pub const MAIN15_LOG_M_RECORD: u32 = 6;
/// Existing `C2P_MAIN(15)` data end at `PE(1, 4096, 16)`: `12,561 * 2^17 = 1,646,395,392` cells.
pub const MAIN15_DATA_END_RECORD: u64 = 1_646_395_392;
/// Layer mask slot start `B = 2^31 - 2^20 = 2,146,435,072` at `MAIN15_LOG_N_RECORD = 31`.
pub const MAIN15_MASK_SLOT_BASE_RECORD: u64 = (1u64 << MAIN15_LOG_N_RECORD) - (1u64 << (LAYER_SLOT_LOG + 1));
/// Fixed base offset of the 11 Mode T columns in `C2P_MAIN(15)` at `PE(1, 4096, 16)`: `B - 45,056 = 2,146,390,016`.
pub const N3_MAIN15_BASE_RECORD: u64 = MAIN15_MASK_SLOT_BASE_RECORD - N3_MAIN15_CELLS_RECORD;
/// Unused margin between `MAIN15_DATA_END_RECORD` and `N3_MAIN15_BASE_RECORD`: `499,994,624` cells.
pub const MAIN15_FREE_AFTER_N3_RECORD: u64 = N3_MAIN15_BASE_RECORD - MAIN15_DATA_END_RECORD;

const _: () = assert!(N3_MAIN15_CELLS_RECORD == 45_056, "11 * 4,096 = 45,056 cells");
const _: () = assert!(
    MAIN15_MASK_SLOT_BASE_RECORD == 2_146_435_072,
    "B = 2^31 - 2^20 = 2,146,435,072"
);
const _: () = assert!(
    MAIN15_DATA_END_RECORD + N3_MAIN15_CELLS_RECORD <= MAIN15_MASK_SLOT_BASE_RECORD,
    "C2: 11 Mode T columns fit in C2P_MAIN(15) below B with log_n=31 unchanged"
);
const _: () = assert!(
    N3_MAIN15_BASE_RECORD == 2_146_390_016,
    "fixed Mode T main(15) base is B - 45,056"
);
const _: () = assert!(
    N3_MAIN15_BASE_RECORD % (1u64 << N3_MAIN15_NS_RECORD) == 0,
    "fixed Mode T main(15) base is 2^ns-aligned (slot_ok)"
);
const _: () = assert!(
    N3_MAIN15_BASE_RECORD + N3_MAIN15_CELLS_RECORD == MAIN15_MASK_SLOT_BASE_RECORD,
    "Mode T band ends strictly at B below the layer mask slot"
);
const _: () = assert!(
    MAIN15_FREE_AFTER_N3_RECORD == 499_994_624,
    "499,994,624 free cells remain below the Mode T band in C2P_MAIN(15)"
);

/// Checked fixed offset of Mode T column `col_idx` (`0..11`, corresponding to `N3Col` 1..=11)
/// inside `C2P_MAIN(15)` with `2^log_n` total cells, `data_end` existing data cells, and
/// row-count exponent `ns` (`ns <= 20`). Anchored immediately below `slot_base(log_n)` so every
/// column is `2^ns`-aligned (`slot_ok`), strictly below `B`, and disjoint from `[0, data_end)`.
pub fn n3_main15_col_offset(log_n: u32, data_end: u64, ns: u32, col_idx: u64) -> Result<u64, String> {
    if col_idx >= N3_MAIN15_DATA_COLS {
        return Err(format!("{NAME_N3_MAIN15_ROOM}: col_idx {col_idx} >= {N3_MAIN15_DATA_COLS}"));
    }
    if ns > LAYER_SLOT_LOG + 1 {
        return Err(format!("{NAME_N3_MAIN15_ROOM}: ns {ns} > {}", LAYER_SLOT_LOG + 1));
    }
    let b = slot_base_checked(log_n)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: log_n {log_n} has no layer mask slot"))?;
    let col_cells = 1u64 << ns;
    let total = N3_MAIN15_DATA_COLS
        .checked_mul(col_cells)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: cell count overflow"))?;
    let base = b
        .checked_sub(total)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: slot_base {b} < {total}"))?;
    if base < data_end {
        return Err(format!(
            "{NAME_N3_MAIN15_ROOM}: data_end {data_end} + {total} > slot_base {b}"
        ));
    }
    Ok(base + col_idx * col_cells)
}

/// Base offset of the 11-column Mode T band in `C2P_MAIN(15)` (`col_idx = 0`).
pub fn n3_main15_base(log_n: u32, data_end: u64, ns: u32) -> Result<u64, String> {
    n3_main15_col_offset(log_n, data_end, ns, 0)
}

/// Number of committed Oracle-1 columns added by Mode T v2 (`0xF7`, CC-39a Step B, atoms `1..=107`).
pub const N3_V2_MAIN15_DATA_COLS: u64 = 107;
/// Total cells of the 107 Mode T v2 columns at `ns = 12`: `107 * 4,096 = 438,272`.
pub const N3_V2_MAIN15_CELLS_RECORD: u64 = N3_V2_MAIN15_DATA_COLS * (1u64 << N3_MAIN15_NS_RECORD);
/// Fixed base offset of the 107 Mode T v2 columns in `C2P_MAIN(15)` at `PE(1, 4096, 16)`:
/// `B - 438,272 = 2,145,996,800`.
pub const N3_V2_MAIN15_BASE_RECORD: u64 = MAIN15_MASK_SLOT_BASE_RECORD - N3_V2_MAIN15_CELLS_RECORD;
/// Unused margin between `MAIN15_DATA_END_RECORD` and `N3_V2_MAIN15_BASE_RECORD`: `499,601,408` cells.
pub const MAIN15_FREE_AFTER_N3_V2_RECORD: u64 = N3_V2_MAIN15_BASE_RECORD - MAIN15_DATA_END_RECORD;

const _: () = assert!(N3_V2_MAIN15_CELLS_RECORD == 438_272, "107 * 4,096 = 438,272 cells");
const _: () = assert!(
    N3_V2_MAIN15_BASE_RECORD == 2_145_996_800,
    "fixed Mode T v2 main(15) base is B - 438,272"
);
const _: () = assert!(
    N3_V2_MAIN15_BASE_RECORD >= MAIN15_DATA_END_RECORD,
    "Mode T v2 107-column band sits above MAIN15_DATA_END_RECORD"
);
const _: () = assert!(
    MAIN15_DATA_END_RECORD + N3_V2_MAIN15_CELLS_RECORD <= MAIN15_MASK_SLOT_BASE_RECORD,
    "107 Mode T v2 columns fit in C2P_MAIN(15) below B with log_n=31 unchanged"
);
const _: () = assert!(
    N3_V2_MAIN15_BASE_RECORD % (1u64 << N3_MAIN15_NS_RECORD) == 0,
    "fixed Mode T v2 main(15) base is 2^ns-aligned (slot_ok)"
);
const _: () = assert!(
    N3_V2_MAIN15_BASE_RECORD + N3_V2_MAIN15_CELLS_RECORD == MAIN15_MASK_SLOT_BASE_RECORD,
    "Mode T v2 band ends strictly at B below the layer mask slot"
);
const _: () = assert!(
    MAIN15_FREE_AFTER_N3_V2_RECORD == 499_601_408,
    "499,601,408 free cells remain below the Mode T v2 band in C2P_MAIN(15)"
);

/// Statement-dispatched Mode T Oracle-1 column offset inside `C2P_MAIN(15)`:
/// at `0xF7` (`is_v7zk`), anchors the 107-column Mode T v2 band (`col_idx` in `0..107`) directly
/// below `slot_base(log_n)`; at every other byte (including `0xF6`), delegates to
/// [`n3_main15_col_offset`] (11-column band, unchanged).
pub fn n3_main15_col_offset_at(
    stmt: u8,
    log_n: u32,
    data_end: u64,
    ns: u32,
    col_idx: u64,
) -> Result<u64, String> {
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return n3_main15_col_offset(log_n, data_end, ns, col_idx);
    }
    if col_idx >= N3_V2_MAIN15_DATA_COLS {
        return Err(format!(
            "{NAME_N3_MAIN15_ROOM}: col_idx {col_idx} >= {N3_V2_MAIN15_DATA_COLS}"
        ));
    }
    if ns > LAYER_SLOT_LOG + 1 {
        return Err(format!("{NAME_N3_MAIN15_ROOM}: ns {ns} > {}", LAYER_SLOT_LOG + 1));
    }
    let b = slot_base_checked(log_n)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: log_n {log_n} has no layer mask slot"))?;
    let col_cells = 1u64 << ns;
    let total = N3_V2_MAIN15_DATA_COLS
        .checked_mul(col_cells)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: cell count overflow"))?;
    let base = b
        .checked_sub(total)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: slot_base {b} < {total}"))?;
    if base < data_end {
        return Err(format!(
            "{NAME_N3_MAIN15_ROOM}: data_end {data_end} + {total} > slot_base {b}"
        ));
    }
    Ok(base + col_idx * col_cells)
}

/// One disjoint inclusive `q`-group band in the widened `0xF5` O_end scalar region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OendOwner {
    pub name: &'static str,
    pub q_first: u64,
    pub q_last: u64,
}

impl OendOwner {
    /// Number of scalar groups in this band.
    pub const fn groups(&self) -> u64 {
        self.q_last - self.q_first + 1
    }

    /// Number of oracle-6 cells (4 cells per group) in this band.
    pub const fn cells(&self) -> u64 {
        self.groups() * 4
    }
}

pub const OEND_C1B_UNIFIED: [OendOwner; 10] = [
    OendOwner { name: "splits", q_first: 0, q_last: 527 },
    OendOwner { name: "x0", q_first: 528, q_last: 528 },
    OendOwner { name: "head", q_first: 529, q_last: 534 },
    OendOwner { name: "rsl_u", q_first: 535, q_last: 566 },
    OendOwner { name: "class_c", q_first: 567, q_last: 1222 },
    OendOwner { name: "rtie", q_first: 1223, q_last: 1382 },
    OendOwner { name: "head_live", q_first: 1383, q_last: 1391 },
    OendOwner { name: "unembed", q_first: 1392, q_last: 1392 },
    OendOwner { name: "n3", q_first: 1393, q_last: 1404 },
    OendOwner { name: "rtie_blind", q_first: 1405, q_last: 1408 },
];

/// The 6 owner bands of the lanes landed at TRUNK34 (`q = 0..=1382`): the first 6 bands of
/// [`OEND_C1B_UNIFIED`] (a const assert below pins that). Part 13's `HomeCensus::model` reads this
/// name, so it keeps its 6-band shape until the part 13 track folds in the 4 reserved bands.
pub const OEND_C1B_OWNERS: [OendOwner; 6] = [
    OEND_C1B_UNIFIED[0],
    OEND_C1B_UNIFIED[1],
    OEND_C1B_UNIFIED[2],
    OEND_C1B_UNIFIED[3],
    OEND_C1B_UNIFIED[4],
    OEND_C1B_UNIFIED[5],
];

const fn unified_tiles_the_region() -> bool {
    let mut cursor = 0u64;
    let mut i = 0;
    while i < OEND_C1B_UNIFIED.len() {
        let o = OEND_C1B_UNIFIED[i];
        if o.q_first != cursor || o.q_last < o.q_first {
            return false;
        }
        cursor = o.q_last + 1;
        i += 1;
    }
    cursor == OEND_SCAL_GROUPS_C1B
}
const _: () = assert!(unified_tiles_the_region(), "the 10 bands tile q = 0..1409 with no gap and no overlap");
const _: () = assert!(
    OEND_C1B_UNIFIED[5].q_last + 1 == Q_HEAD_LIVE0
        && OEND_C1B_UNIFIED[6].q_first == Q_HEAD_LIVE0
        && OEND_C1B_UNIFIED[7].q_first == Q_UNEMBED
        && OEND_C1B_UNIFIED[8].q_first == Q_N3_0
        && OEND_C1B_UNIFIED[9].q_first == Q_RTIE_BLIND0
        && OEND_C1B_UNIFIED[4].q_first == Q_C0
        && OEND_C1B_UNIFIED[5].q_first == Q_RTIE0
        && OEND_C1B_UNIFIED[3].q_first == Q_RSL0
);

/// Layers of the model at the record shape (`1x4096x16`): the per-layer strides below use it.
pub const OEND_T39B_LAYERS: u64 = 16;
/// Query heads per layer (`head_ats[l][0..32]`).
pub const OEND_T39B_HEADS: u64 = 32;
/// KV heads per layer (`VToWvDs(0..8)` per layer).
pub const OEND_T39B_KV_HEADS: u64 = 8;
/// `"splits"` sub-band for `head_ats` (`q = 0..=511`).
pub const OEND_SPLITS_HEAD_ATS: OendOwner = OendOwner { name: "splits.head_ats", q_first: 0, q_last: 511 };
/// `"splits"` sub-band for `MlpOutToDownDs` (`q = 512..=527`).
pub const OEND_SPLITS_MLP_OUT_TO_DOWN: OendOwner =
    OendOwner { name: "splits.mlp_out_to_down", q_first: 512, q_last: 527 };
/// First `O_end` scalar group of the `0xF6`-only T39b tail band.
pub const Q_T39B_TAIL0: u64 = OEND_SCAL_GROUPS_C1B;
/// `GateToGateDs` sub-band of the tail band (`q = 1409..=1424`, `q = 1409 + l`).
pub const OEND_V6_GATE_TO_GATE: OendOwner = OendOwner { name: "v6.gate_to_gate", q_first: 1409, q_last: 1424 };
/// `VToWvDs` sub-band of the tail band (`q = 1425..=1552`, `q = 1425 + 8 * l + g`, `g = 0..8`).
pub const OEND_V6_V_TO_WV: OendOwner = OendOwner { name: "v6.v_to_wv", q_first: 1425, q_last: 1552 };
/// The whole `0xF6`-only T39b tail band: `q = 1409..=1552`, 144 groups = 576 cells.
pub const OEND_C1B_V6_T39B: OendOwner = OendOwner { name: "v6_t39b", q_first: 1409, q_last: 1552 };
/// Groups of the tail band (`144`).
pub const OEND_V6_T39B_GROUPS: u64 = OEND_C1B_V6_T39B.groups();
/// Cells of the tail band (`576`).
pub const OEND_V6_T39B_CELLS: u64 = OEND_C1B_V6_T39B.cells();
/// Scalar groups of the whole `0xF6` `O_end` scalar space: `1,409 + 144 = 1,553`.
pub const OEND_SCAL_GROUPS_V6: u64 = OEND_SCAL_GROUPS_C1B + OEND_V6_T39B_GROUPS;
/// Cells of the whole `0xF6` `O_end` scalar space: `6,212` (`+576` over `0xF5`).
pub const OEND_SCAL_CELLS_V6: u64 = OEND_SCAL_GROUPS_V6 * 4;
/// First relative cell of the tail band: directly below the C1b scalar region (`255,932`).
pub const OEND_V6_T39B_REL_FIRST: u64 = OEND_C1B_SCAL_REL_FIRST - OEND_V6_T39B_CELLS;
/// Named refusal for a tail-band cell lookup outside exact `0xF6`, outside `q = 1409..=1552`, or `t > 3`.
pub const NAME_T39B_TAIL_HOME: &str = "T39b O_end tail band cell outside q 1409..=1552 or outside exact 0xF6";

const _: () = assert!(
    OEND_SPLITS_HEAD_ATS.q_first == OEND_C1B_UNIFIED[0].q_first
        && OEND_SPLITS_HEAD_ATS.q_last + 1 == OEND_SPLITS_MLP_OUT_TO_DOWN.q_first
        && OEND_SPLITS_MLP_OUT_TO_DOWN.q_last == OEND_C1B_UNIFIED[0].q_last,
    "the 2 splits sub-bands tile the 'splits' band q = 0..=527 with no gap and no overlap"
);
const _: () = assert!(OEND_SPLITS_HEAD_ATS.groups() == OEND_T39B_LAYERS * OEND_T39B_HEADS, "512 = 16 x 32");
const _: () = assert!(OEND_SPLITS_MLP_OUT_TO_DOWN.groups() == OEND_T39B_LAYERS, "16 = 16 x 1");
const _: () = assert!(
    OEND_V6_GATE_TO_GATE.q_first == Q_T39B_TAIL0
        && OEND_V6_GATE_TO_GATE.q_last + 1 == OEND_V6_V_TO_WV.q_first
        && OEND_V6_V_TO_WV.q_last == OEND_C1B_V6_T39B.q_last
        && OEND_C1B_V6_T39B.q_first == Q_T39B_TAIL0,
    "the 2 tail sub-bands tile the tail band, which starts right after the C1b region"
);
const _: () = assert!(OEND_V6_GATE_TO_GATE.groups() == OEND_T39B_LAYERS, "16 GateToGateDs groups");
const _: () = assert!(OEND_V6_V_TO_WV.groups() == OEND_T39B_LAYERS * OEND_T39B_KV_HEADS, "128 = 16 x 8");
const _: () = assert!(OEND_V6_T39B_GROUPS == 144 && OEND_V6_T39B_CELLS == 576, "144 groups = 576 cells");
const _: () = assert!(OEND_SCAL_GROUPS_V6 == 1_553 && OEND_SCAL_CELLS_V6 == 6_212, "0xF6 O_end scalars: 1,553 groups = 6,212 cells");
const _: () = assert!(OEND_V6_T39B_REL_FIRST == 255_932 && OEND_V6_T39B_REL_FIRST % 4 == 0, "tail band at rel 255,932");
const _: () = assert!(
    OEN3A_REL_FIRST + OEN3A_CELLS <= OEND_V6_T39B_REL_FIRST,
    "the tail band stays strictly above OE-N3A (and so above OE-X1H and OE-X2)"
);
const _: () = assert!(
    OEND_V6_T39B_REL_FIRST + OEND_V6_T39B_CELLS == OEND_C1B_SCAL_REL_FIRST,
    "the tail band ends exactly where the C1b scalar region starts: 0 shared cells"
);

/// Big (32-cell) RTIE round blocks at `(18, 21)`: `(2 + 18) + (2 + 21) = 43`.
pub const OEX2_BIG_BLOCKS_V6: u64 = 43;
/// Small (16-cell) RTIE round blocks at `(18, 21)`: `18 * 17 / 2 + 21 * 20 / 2 = 153 + 210 = 363`.
pub const OEX2_SMALL_BLOCKS_V6: u64 = 363;
/// First relative cell of the `0xF6` `OE-X2V6` band (32-cell aligned).
pub const OEX2_V6_REL_FIRST: u64 = 219_072;
/// First relative cell of the `0xF6` small blocks (16-cell aligned).
pub const OEX2_V6_REL_SMALL_FIRST: u64 = OEX2_V6_REL_FIRST + OEX2_BIG_BLOCKS_V6 * OEX2_BIG_CELLS;
/// Cells of the whole `OE-X2V6` band: `43 * 32 + 363 * 16 = 7,184`.
pub const OEX2_BAND_CELLS_V6: u64 = OEX2_BIG_BLOCKS_V6 * OEX2_BIG_CELLS + OEX2_SMALL_BLOCKS_V6 * OEX2_SMALL_CELLS;
/// `0xF6` RTIE scalar owner band: `q = 1553..=1720` (168 groups = 672 cells), directly below the
/// T39B tail band (`q = 1409..=1552`).
pub const OEND_V6_RTIE: OendOwner = OendOwner { name: "v6_rtie", q_first: 1_553, q_last: 1_720 };
/// Groups of the `0xF6` RTIE band: `78 + 90 = 168`.
pub const OEND_V6_RTIE_GROUPS: u64 = OEND_V6_RTIE.groups();
/// Cells of the `0xF6` RTIE band.
pub const OEND_V6_RTIE_CELLS: u64 = OEND_V6_RTIE.cells();
/// First relative cell of the `0xF6` RTIE band: `255,260` (top-relative: directly below the tail).
pub const OEND_V6_RTIE_REL_FIRST: u64 = OEND_V6_T39B_REL_FIRST - OEND_V6_RTIE_CELLS;
/// Named refusal: an RTIE scalar cell lookup outside exact `0xF6`, outside `q = 1553..=1720`, or `t > 3`.
pub const NAME_V6_RTIE_HOME: &str = "RTIE O_end home cell outside q 1553..=1720 or outside exact 0xF6";

const _: () = assert!(OEX2_V6_REL_FIRST == 219_072 && OEX2_V6_REL_FIRST % OEX2_BIG_CELLS == 0, "OE-X2V6 32-aligned");
const _: () = assert!(OEX2_V6_REL_SMALL_FIRST == 220_448 && OEX2_V6_REL_SMALL_FIRST % OEX2_SMALL_CELLS == 0);
const _: () = assert!(OEX2_BAND_CELLS_V6 == 7_184 && OEX2_BAND_CELLS_V6 + OEX2B_GAP_CELLS == 7_216);
const _: () = assert!(OEX2_V6_REL_FIRST >= OEN3A_REL_FIRST + OEN3A_CELLS, "OE-X2V6 starts above OE-N3A");
const _: () = assert!(
    OEX2_V6_REL_FIRST + OEX2_BAND_CELLS_V6 + OEX2B_GAP_CELLS <= OEND_V6_RTIE_REL_FIRST,
    "OE-X2V6 (+ its 32-cell gap) stays below the 0xF6 RTIE scalar band"
);
const _: () = assert!(OEND_V6_RTIE.q_first == OEND_C1B_V6_T39B.q_last + 1, "RTIE band follows the tail band in q");
const _: () = assert!(OEND_V6_RTIE_GROUPS == 168 && OEND_V6_RTIE_CELLS == 672, "168 groups = 672 cells");
const _: () = assert!(OEND_V6_RTIE_REL_FIRST == 255_260 && OEND_V6_RTIE_REL_FIRST % 4 == 0, "RTIE band at rel 255,260");
const _: () = assert!(
    OEND_V6_RTIE_REL_FIRST + OEND_V6_RTIE_CELLS == OEND_V6_T39B_REL_FIRST,
    "the 0xF6 RTIE band ends exactly where the tail band starts: 0 shared cells"
);

/// Geometry of the `OE-X2` RTIE round-block band at 1 statement byte (relative to the MSC slot base).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Oex2Geo {
    pub rel_first: u64,
    pub big_blocks: u64,
    pub small_blocks: u64,
}

impl Oex2Geo {
    /// First relative cell of the small blocks (big blocks come first).
    pub const fn rel_small_first(&self) -> u64 {
        self.rel_first + self.big_blocks * OEX2_BIG_CELLS
    }
    /// Cells of the whole band.
    pub const fn band_cells(&self) -> u64 {
        self.big_blocks * OEX2_BIG_CELLS + self.small_blocks * OEX2_SMALL_CELLS
    }
}

pub const OEX2_GEO_LEGACY: Oex2Geo =
    Oex2Geo { rel_first: OEX2_REL_FIRST, big_blocks: OEX2_BIG_BLOCKS, small_blocks: OEX2_SMALL_BLOCKS };
/// `OE-X2V6` geometry at exact `0xF6` (the `(18, 21)` band).
pub const OEX2_GEO_V6: Oex2Geo =
    Oex2Geo { rel_first: OEX2_V6_REL_FIRST, big_blocks: OEX2_BIG_BLOCKS_V6, small_blocks: OEX2_SMALL_BLOCKS_V6 };

// ---- CC-22 (`0xF7` only): OE-X2V7 2-limb RTIE MSC band inside [219_044, 255_932) ----
//
// Two independent raw-limb RTIE instances over Oracle 6:
//   - limb 0 (`lo`): max `(n_w = 18, n_t = 17)` -> 39 big, 289 small, 152 home groups, 4 blind groups
//   - limb 1 (`hi`): max `(n_w = 18, n_t = 16)` -> 38 big, 273 small, 148 home groups, 4 blind groups
// Total: 77*32 + 562*16 + 300*4 + 8*4 = 12,688 cells (plus 32-cell guard gap -> 12,720 cells),
// starting at rel 219,072 (32-cell aligned) and ending at rel 231,792, leaving 24,140 free cells
// below OEND_V6_T39B_REL_FIRST (255,932) for Steps B/C (x0 Mode T v2 + 33 XCLOSE_B[0] homes).
// `OE-X2V6` (`7,216` cells) stays strictly under `is_v6_exact` (`0xF6` only).

/// Max witness depth of `OE-X2V7` (`n_w = 18` at `PE(1, 4096, 16)`).
pub const OEX2V7_MAX_NW: usize = 18;
/// Max table depth of `OE-X2V7` limb 0 (`lo`: 17-bit raw-limb table `{0..2^17-1}`).
pub const OEX2V7_MAX_NT_LO: usize = 17;
/// Max table depth of `OE-X2V7` limb 1 (`hi`: 16-bit raw-limb table `{0..2^16-1}`).
pub const OEX2V7_MAX_NT_HI: usize = 16;
/// Big (32-cell, degree-4) blocks on W side per limb: `2 + 18 = 20`.
pub const OEX2V7_BIG_W: u64 = 20;
/// Big (32-cell, degree-4) blocks on T side of `lo`: `2 + 17 = 19`.
pub const OEX2V7_BIG_T_LO: u64 = 19;
/// Big (32-cell, degree-4) blocks on T side of `hi`: `2 + 16 = 18`.
pub const OEX2V7_BIG_T_HI: u64 = 18;
pub const OEX2V7_BIG_LO: u64 = OEX2V7_BIG_W + OEX2V7_BIG_T_LO;
pub const OEX2V7_BIG_HI: u64 = OEX2V7_BIG_W + OEX2V7_BIG_T_HI;
pub const OEX2V7_BIG_BLOCKS: u64 = OEX2V7_BIG_LO + OEX2V7_BIG_HI;
/// Small (16-cell, degree-3) blocks on W side per limb: `18 * 17 / 2 = 153`.
pub const OEX2V7_SMALL_W: u64 = 153;
/// Small (16-cell, degree-3) blocks on T side of `lo`: `17 * 16 / 2 = 136`.
pub const OEX2V7_SMALL_T_LO: u64 = 136;
/// Small (16-cell, degree-3) blocks on T side of `hi`: `16 * 15 / 2 = 120`.
pub const OEX2V7_SMALL_T_HI: u64 = 120;
pub const OEX2V7_SMALL_LO: u64 = OEX2V7_SMALL_W + OEX2V7_SMALL_T_LO;
pub const OEX2V7_SMALL_HI: u64 = OEX2V7_SMALL_W + OEX2V7_SMALL_T_HI;
pub const OEX2V7_SMALL_BLOCKS: u64 = OEX2V7_SMALL_LO + OEX2V7_SMALL_HI;
/// Home scalar groups (4 cells each): `(6 + 4*18) + (6 + 4*17) = 152` for `lo`, `78 + 70 = 148` for `hi`.
pub const OEX2V7_HOMES_LO: u64 = 152;
pub const OEX2V7_HOMES_HI: u64 = 148;
pub const OEX2V7_HOME_GROUPS: u64 = OEX2V7_HOMES_LO + OEX2V7_HOMES_HI;
/// Blind scalar groups (4 cells each) per limb: `[c_W, c_T, d_W, d_T] = 4`.
pub const OEX2V7_BLINDS_PER_LIMB: u64 = 4;
pub const OEX2V7_BLIND_GROUPS: u64 = 2 * OEX2V7_BLINDS_PER_LIMB;
/// First relative cell of `OE-X2V7` inside the `O_end` MSC slot (`219,072`, 32-cell aligned).
pub const OEX2V7_REL_FIRST: u64 = 219_072;
/// First relative cell of `OE-X2V7` small blocks (`221,536`, 16-cell aligned).
pub const OEX2V7_REL_SMALL_FIRST: u64 = OEX2V7_REL_FIRST + OEX2V7_BIG_BLOCKS * OEX2_BIG_CELLS;
/// First relative cell of `OE-X2V7` home scalar groups (`230,528`, 4-cell aligned).
pub const OEX2V7_REL_HOMES_FIRST: u64 = OEX2V7_REL_SMALL_FIRST + OEX2V7_SMALL_BLOCKS * OEX2_SMALL_CELLS;
/// First relative cell of `OE-X2V7` blind scalar groups (`231,728`, 4-cell aligned).
pub const OEX2V7_REL_BLINDS_FIRST: u64 = OEX2V7_REL_HOMES_FIRST + OEX2V7_HOME_GROUPS * 4;
/// Total cells of `OE-X2V7`: `2,464 + 8,992 + 1,200 + 32 = 12,688` (ends at rel `231,760`).
pub const OEX2V7_BAND_CELLS: u64 = OEX2V7_BIG_BLOCKS * OEX2_BIG_CELLS
    + OEX2V7_SMALL_BLOCKS * OEX2_SMALL_CELLS
    + OEX2V7_HOME_GROUPS * 4
    + OEX2V7_BLIND_GROUPS * 4;
/// Free cells remaining between `OE-X2V7` (+ 32-cell guard gap) and `OEND_V6_T39B_REL_FIRST` (`255,932`).
pub const OEND_FREE_AFTER_X2V7: u64 = OEND_V6_T39B_REL_FIRST - (OEX2V7_REL_FIRST + OEX2V7_BAND_CELLS + OEX2B_GAP_CELLS);

const _: () = assert!(OEX2V7_BIG_LO == 39 && OEX2V7_BIG_HI == 38 && OEX2V7_BIG_BLOCKS == 77);
const _: () = assert!(OEX2V7_SMALL_LO == 289 && OEX2V7_SMALL_HI == 273 && OEX2V7_SMALL_BLOCKS == 562);
const _: () = assert!(OEX2V7_HOMES_LO == 152 && OEX2V7_HOMES_HI == 148 && OEX2V7_HOME_GROUPS == 300);
const _: () = assert!(OEX2V7_BLIND_GROUPS == 8);
const _: () = assert!(OEX2V7_REL_FIRST == 219_072 && OEX2V7_REL_FIRST % OEX2_BIG_CELLS == 0, "OE-X2V7 32-aligned");
const _: () = assert!(OEX2V7_REL_SMALL_FIRST == 221_536 && OEX2V7_REL_SMALL_FIRST % OEX2_SMALL_CELLS == 0);
const _: () = assert!(OEX2V7_REL_HOMES_FIRST == 230_528 && OEX2V7_REL_HOMES_FIRST % 4 == 0);
const _: () = assert!(OEX2V7_REL_BLINDS_FIRST == 231_728 && OEX2V7_REL_BLINDS_FIRST % 4 == 0);
const _: () = assert!(OEX2V7_BAND_CELLS == 12_688 && OEX2V7_REL_FIRST + OEX2V7_BAND_CELLS == 231_760);
const _: () = assert!(OEX2V7_REL_FIRST >= OEN3A_REL_FIRST + OEN3A_CELLS, "OE-X2V7 starts strictly above OE-N3A");
const _: () = assert!(
    OEX2V7_REL_FIRST + OEX2V7_BAND_CELLS + OEX2B_GAP_CELLS <= OEND_V6_RTIE_REL_FIRST,
    "OE-X2V7 (+ 32-cell gap) stays strictly below OEND_V6_RTIE and OEND_V6_T39B"
);
const _: () = assert!(OEND_FREE_AFTER_X2V7 == 24_140, "24,140 spare cells remain for Steps B/C below T39b tail");

// ---- CC-39a Step C (`0xF7` only): Oracle-6 `x0` RTIE, `x0` SC, and 33-site `M_COL0` MSC bands ----
//
// Placed strictly inside `[231_792 .. 255_260)` after `OE-X2V7` + 32-cell guard gap (`231_792`):
//   - `[231_792 .. 231_808)` : 16-cell 32-alignment pad before `OE-X0RTIE` (0-read)
//   - `[231_808 .. 245_488)` : `OE-X0RTIE` (Inst 0 `(18, 17)` + Inst 1 `(17, 20)`)
//   - `[245_488 .. 245_504)` : 16-cell 32-alignment pad before `OE-X0SC` (0-read)
//   - `[245_504 .. 246_640)` : `OE-X0SC` (`U_T_x0` + `U_B_x0` round blocks + 104 scalar masks)
//   - `[246_640 .. 246_772)` : `OEND_V7_N3_U` (`M_COL0[s]` for all 33 RMSNorm sites `s in 0..33`)

/// 16-cell alignment pad immediately after `OE-X2V7` + 32-cell gap (`[231_792..231_808)`, 0-read).
pub const OEX0_RTIE_ALIGN_PAD_FIRST: u64 = 231_792;
/// First relative cell of `OE-X0RTIE` inside the `O_end` MSC slot (`231_808`, 32-cell aligned).
pub const OEX0_RTIE_REL_FIRST: u64 = 231_808;
/// Big (32-cell, degree-4) blocks of `OE-X0RTIE`: Inst 0 `(18, 17)` = `20 + 19 = 39`, Inst 1 `(17, 20)` = `19 + 22 = 41`.
pub const OEX0_RTIE_BIG_INST0: u64 = 39;
pub const OEX0_RTIE_BIG_INST1: u64 = 41;
pub const OEX0_RTIE_BIG_COUNT: u64 = 80;
/// Small (16-cell, degree-3) blocks of `OE-X0RTIE`: Inst 0 `153 + 136 = 289`, Inst 1 `136 + 190 = 326`.
pub const OEX0_RTIE_SMALL_INST0: u64 = 289;
pub const OEX0_RTIE_SMALL_INST1: u64 = 326;
pub const OEX0_RTIE_SMALL_COUNT: u64 = 615;
/// Home scalar groups (4 cells each) of `OE-X0RTIE`: Inst 0 `78 + 74 = 152`, Inst 1 `74 + 86 = 160`.
pub const OEX0_RTIE_HOMES_INST0: u64 = 152;
pub const OEX0_RTIE_HOMES_INST1: u64 = 160;
pub const OEX0_RTIE_HOME_COUNT: u64 = 312;
/// Blind scalar groups (4 cells each) of `OE-X0RTIE`: `4` (`[c_W, c_T, d_W, d_T]`) per instance x 2 = `8`.
pub const OEX0_RTIE_BLIND_COUNT: u64 = 8;
/// First relative cell of `OE-X0RTIE` small blocks (`234_368`, 16-cell aligned).
pub const OEX0_RTIE_REL_SMALL_FIRST: u64 = OEX0_RTIE_REL_FIRST + OEX0_RTIE_BIG_COUNT * 32;
/// First relative cell of `OE-X0RTIE` home scalar groups (`244_208`, 4-cell aligned).
pub const OEX0_RTIE_REL_HOMES_FIRST: u64 = OEX0_RTIE_REL_SMALL_FIRST + OEX0_RTIE_SMALL_COUNT * 16;
/// First relative cell of `OE-X0RTIE` blind scalar groups (`245_456`, 4-cell aligned).
pub const OEX0_RTIE_REL_BLINDS_FIRST: u64 = OEX0_RTIE_REL_HOMES_FIRST + OEX0_RTIE_HOME_COUNT * 4;
/// Exclusive end relative cell of `OE-X0RTIE` (`245_488`).
pub const OEX0_RTIE_REL_END: u64 = OEX0_RTIE_REL_BLINDS_FIRST + OEX0_RTIE_BLIND_COUNT * 4;

/// 16-cell alignment pad immediately after `OE-X0RTIE` (`[245_488..245_504)`, 0-read).
pub const OEX0_SC_ALIGN_PAD_FIRST: u64 = 245_488;
/// First relative cell of `OE-X0SC` inside the `O_end` MSC slot (`245_504`, 32-cell aligned).
pub const OEX0_SC_REL_FIRST: u64 = 245_504;
/// Big (32-cell, degree 4..5) round blocks of `OE-X0SC`: `1` (`U_T_x0`) + `9` (`U_B_x0`) = `10`.
pub const OEX0_SC_BIG_COUNT: u64 = 10;
/// Small (16-cell, degree 2..3) round blocks of `OE-X0SC`: `22` (`U_T_x0`) + `3` (`U_B_x0`) = `25`.
pub const OEX0_SC_SMALL_COUNT: u64 = 25;
/// Scalar mask groups (4 cells each) of `OE-X0SC`: `M_X0_X` (1) + `M_X0_Z` (1) + `M_X0_COL[1..=102]` (102) = `104`.
pub const OEX0_SC_SCAL_COUNT: u64 = 104;
/// First relative cell of `OE-X0SC` small blocks (`245_824`, 16-cell aligned).
pub const OEX0_SC_REL_SMALL_FIRST: u64 = OEX0_SC_REL_FIRST + OEX0_SC_BIG_COUNT * 32;
/// First relative cell of `OE-X0SC` scalar masks (`246_224`, 4-cell aligned).
pub const OEX0_SC_REL_SCAL_FIRST: u64 = OEX0_SC_REL_SMALL_FIRST + OEX0_SC_SMALL_COUNT * 16;
/// Exclusive end relative cell of `OE-X0SC` (`246_640`).
pub const OEX0_SC_REL_END: u64 = OEX0_SC_REL_SCAL_FIRST + OEX0_SC_SCAL_COUNT * 4;

/// First relative cell of `OEND_V7_N3_U` (`M_COL0[s]` for all 33 RMSNorm sites, `246_640`, 4-cell aligned).
pub const OEND_V7_N3_U_REL_FIRST: u64 = 246_640;
/// Number of `M_COL0[s]` scalar mask groups in `OEND_V7_N3_U` (`33` for `L = 16`).
pub const OEND_V7_N3_U_COUNT: usize = 33;
/// Exclusive end relative cell of `OEND_V7_N3_U` (`246_772`).
pub const OEND_V7_N3_U_REL_END: u64 = OEND_V7_N3_U_REL_FIRST + (OEND_V7_N3_U_COUNT as u64) * 4;

/// Relative cell 0 of `M_COL0[logical_slot]` inside `OEND_V7_N3_U`.
pub const fn oend_v7_n3_u_rel(logical_slot: usize) -> u64 {
    OEND_V7_N3_U_REL_FIRST + 4 * (logical_slot as u64)
}

/// Absolute Oracle-6 cell 0 of `M_COL0[logical_slot]` given the MSC `slot_base`.
pub const fn oend_v7_n3_u_abs(slot_base: u64, logical_slot: usize) -> u64 {
    slot_base + oend_v7_n3_u_rel(logical_slot)
}

/// Relative `(big_rel, small_rel, home_rel, blind_rel)` base cells for `OE-X0RTIE` instance `inst in 0..2`.
pub const fn oex0_rtie_inst_rel_bases(inst: usize) -> Option<(u64, u64, u64, u64)> {
    match inst {
        0 => Some((
            OEX0_RTIE_REL_FIRST,
            OEX0_RTIE_REL_SMALL_FIRST,
            OEX0_RTIE_REL_HOMES_FIRST,
            OEX0_RTIE_REL_BLINDS_FIRST,
        )),
        1 => Some((
            OEX0_RTIE_REL_FIRST + OEX0_RTIE_BIG_INST0 * 32,
            OEX0_RTIE_REL_SMALL_FIRST + OEX0_RTIE_SMALL_INST0 * 16,
            OEX0_RTIE_REL_HOMES_FIRST + OEX0_RTIE_HOMES_INST0 * 4,
            OEX0_RTIE_REL_BLINDS_FIRST + 4 * 4,
        )),
        _ => None,
    }
}

/// Disjoint `space = 0` MSC seed instance IDs for `0xF7` `x0` RTIE, `x0` sum-checks, and 33-site `M_COL0`.
/// Disjoint from weights (`0..=1329`), `head_a` (`1330..=1331`), `rtie` (`0x2000..=0x2001`),
/// `head_ft` (`0x2002..=0x2007`), `rtie_v7` (`0x2010..=0x2015`), and `head_live` (`0x3000..=0x3002`).
pub const X0_RTIE_INST_W: [u32; 2] = [0x2020, 0x2022];
pub const X0_RTIE_INST_T: [u32; 2] = [0x2021, 0x2023];
pub const X0_RTIE_INST_SCAL: [u32; 2] = [0x2024, 0x2025];
pub const X0_SC_INST_UT: u32 = 0x2026;
pub const X0_SC_INST_UB: u32 = 0x2027;
pub const X0_SC_INST_SCAL: u32 = 0x2028;
pub const N3_V7_U_INST_SCAL: u32 = 0x2029;

const _: () = assert!(
    OEX0_RTIE_ALIGN_PAD_FIRST == OEX2V7_REL_FIRST + OEX2V7_BAND_CELLS + OEX2B_GAP_CELLS,
    "OE-X0RTIE align pad starts immediately after OE-X2V7 + 32-cell gap (231,792)"
);
const _: () = assert!(OEX0_RTIE_REL_FIRST == OEX0_RTIE_ALIGN_PAD_FIRST + 16);
const _: () = assert!(OEX0_RTIE_REL_FIRST == 231_808 && OEX0_RTIE_REL_FIRST % 32 == 0, "OE-X0RTIE big 32-aligned");
const _: () = assert!(OEX0_RTIE_BIG_INST0 + OEX0_RTIE_BIG_INST1 == OEX0_RTIE_BIG_COUNT && OEX0_RTIE_BIG_COUNT == 80);
const _: () = assert!(OEX0_RTIE_SMALL_INST0 + OEX0_RTIE_SMALL_INST1 == OEX0_RTIE_SMALL_COUNT && OEX0_RTIE_SMALL_COUNT == 615);
const _: () = assert!(OEX0_RTIE_HOMES_INST0 + OEX0_RTIE_HOMES_INST1 == OEX0_RTIE_HOME_COUNT && OEX0_RTIE_HOME_COUNT == 312);
const _: () = assert!(OEX0_RTIE_BLIND_COUNT == 8);
const _: () = assert!(OEX0_RTIE_REL_SMALL_FIRST == 234_368 && OEX0_RTIE_REL_SMALL_FIRST % 16 == 0, "OE-X0RTIE small 16-aligned");
const _: () = assert!(OEX0_RTIE_REL_HOMES_FIRST == 244_208 && OEX0_RTIE_REL_HOMES_FIRST % 4 == 0, "OE-X0RTIE homes 4-aligned");
const _: () = assert!(OEX0_RTIE_REL_BLINDS_FIRST == 245_456 && OEX0_RTIE_REL_BLINDS_FIRST % 4 == 0, "OE-X0RTIE blinds 4-aligned");
const _: () = assert!(OEX0_RTIE_REL_END == 245_488);
const _: () = assert!(OEX0_SC_ALIGN_PAD_FIRST == OEX0_RTIE_REL_END);
const _: () = assert!(OEX0_SC_REL_FIRST == OEX0_SC_ALIGN_PAD_FIRST + 16);
const _: () = assert!(OEX0_SC_REL_FIRST == 245_504 && OEX0_SC_REL_FIRST % 32 == 0, "OE-X0SC big 32-aligned");
const _: () = assert!(OEX0_SC_REL_SMALL_FIRST == 245_824 && OEX0_SC_REL_SMALL_FIRST % 16 == 0, "OE-X0SC small 16-aligned");
const _: () = assert!(OEX0_SC_REL_SCAL_FIRST == 246_224 && OEX0_SC_REL_SCAL_FIRST % 4 == 0, "OE-X0SC scal 4-aligned");
const _: () = assert!(OEX0_SC_REL_END == 246_640);
const _: () = assert!(OEND_V7_N3_U_REL_FIRST == OEX0_SC_REL_END && OEND_V7_N3_U_REL_FIRST % 4 == 0);
const _: () = assert!(OEND_V7_N3_U_REL_END == 246_772);
const _: () = assert!(
    OEND_V7_N3_U_REL_END <= OEND_V6_RTIE_REL_FIRST,
    "OEND_V7_N3_U stays strictly below OEND_V6_RTIE (255,260)"
);
const _: () = assert!(
    OEND_V7_N3_U_REL_END <= OEND_V6_T39B_REL_FIRST,
    "OEND_V7_N3_U stays strictly below OEND_V6_T39B (255,932)"
);
const _: () = assert!(
    crate::fasr_next::c2p::msc::MSC_SLOT_OFFSET % 32 == 0,
    "absolute MSC offsets preserve mod-32 alignment"
);

/// The `OE-X2` band geometry for statement byte `stmt`: [`OEX2_GEO_V6`] at exact `0xF6` only
/// (`is_v6_exact`); `0xF7` uses the dedicated 2-limb `OE-X2V7` band (`OEX2V7_*`).
pub fn oex2_geo_at(stmt: u8) -> Oex2Geo {
    if zkml_verifier::fasr_next::is_v6_exact(stmt) { OEX2_GEO_V6 } else { OEX2_GEO_LEGACY }
}

/// Checked relative cell `t` (`0..4`) of `0xF6` RTIE scalar group `q` (`1553..=1720`): exact `0xF6` only.
pub fn oend_v6_rtie_rel_cell(stmt: u8, q: u64, t: u64) -> Result<u64, String> {
    if !zkml_verifier::fasr_next::is_v6_exact(stmt) {
        return Err(format!("{NAME_V6_RTIE_HOME}: stmt {stmt:#04x}"));
    }
    if q < OEND_V6_RTIE.q_first || q > OEND_V6_RTIE.q_last {
        return Err(format!("{NAME_V6_RTIE_HOME}: q {q}"));
    }
    if t > 3 {
        return Err(format!("{NAME_V6_RTIE_HOME}: cell {t} not in 0..3"));
    }
    Ok(OEND_V6_RTIE_REL_FIRST + 4 * (q - OEND_V6_RTIE.q_first) + t)
}

/// `q` of `head_ats[l][h]` (`l < 16`, `h < 32`): `32 * l + h`, inside `"splits"` `q = 0..=511`.
pub const fn q_splits_head_at(l: u64, h: u64) -> u64 {
    OEND_T39B_HEADS * l + h
}

/// `q` of `MlpOutToDownDs` of layer `l`: `512 + l`, inside `"splits"` `q = 512..=527`.
pub const fn q_splits_mlp_out_to_down(l: u64) -> u64 {
    OEND_SPLITS_MLP_OUT_TO_DOWN.q_first + l
}

/// `q` of `GateToGateDs` of layer `l`: `1409 + l`, inside the `0xF6` tail band.
pub const fn q_v6_gate_to_gate(l: u64) -> u64 {
    OEND_V6_GATE_TO_GATE.q_first + l
}

/// `q` of `VToWvDs(g)` of layer `l` (`g < 8`): `1425 + 8 * l + g`, inside the `0xF6` tail band.
pub const fn q_v6_v_to_wv(l: u64, g: u64) -> u64 {
    OEND_V6_V_TO_WV.q_first + OEND_T39B_KV_HEADS * l + g
}

/// Checked relative cell `t` (`0..4`) of tail-band scalar group `q` (`1409..=1552`).
/// Active at exact `0xF6` only: refuses every other statement byte (`0x04`, `0xF4`, `0xF5` too),
/// any `q` outside the band and `t > 3` with [`NAME_T39B_TAIL_HOME`].
pub fn oend_v6_t39b_rel_cell(stmt: u8, q: u64, t: u64) -> Result<u64, String> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Err(format!("{NAME_T39B_TAIL_HOME}: stmt {stmt:#04x}"));
    }
    if q < OEND_C1B_V6_T39B.q_first || q > OEND_C1B_V6_T39B.q_last {
        return Err(format!("{NAME_T39B_TAIL_HOME}: q {q}"));
    }
    if t > 3 {
        return Err(format!("{NAME_T39B_TAIL_HOME}: cell {t} not in 0..3"));
    }
    Ok(OEND_V6_T39B_REL_FIRST + 4 * (q - OEND_C1B_V6_T39B.q_first) + t)
}

/// Checked oracle-6 absolute cell of tail-band group `q`, cell `t`, for the statement's MSC slot
/// base `msc_base` (`MSC_SLOT_OFFSET` at the record shape).
pub fn oend_v6_t39b_cell(stmt: u8, msc_base: u64, q: u64, t: u64) -> Result<u64, String> {
    let rel = oend_v6_t39b_rel_cell(stmt, q, t)?;
    msc_base
        .checked_add(rel)
        .ok_or_else(|| format!("{NAME_T39B_TAIL_HOME}: msc_base overflow"))
}

/// Cell of any `O_end` scalar group `q` at exact `0xF6`: `q < 1409` is the top-relative C1b
/// region (`oend_scal_cell(5,636, q, t)`, unchanged), `q = 1409..=1552` the tail band.
/// The ONE `q -> cell` map the `0xF6` workers call for the new homes (relative to `msc_base`).
pub fn oend_v6_scal_rel_cell(stmt: u8, q: u64, t: u64) -> Result<u64, String> {
    if q >= OEND_V6_RTIE.q_first {
        return oend_v6_rtie_rel_cell(stmt, q, t);
    }
    if q >= OEND_SCAL_GROUPS_C1B {
        return oend_v6_t39b_rel_cell(stmt, q, t);
    }
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Err(format!("{NAME_T39B_TAIL_HOME}: stmt {stmt:#04x}"));
    }
    if t > 3 {
        return Err(format!("scalar group: cell {t} not in 0..3"));
    }
    Ok(OEND_C1B_SCAL_REL_FIRST + 4 * q + t)
}

/// O_end scalar-region size in cells, keyed on statement byte: `OEND_SCAL_CELLS_C1B` (5,636) at
/// the C1b family (`0xF5` and `0xF6`) and `OEND_SCAL_CELLS` (2,156) at every other byte
/// (including `0xF4` and `0x04`). One key for the verifier, the prover route and every home.
pub fn oend_scal_cells(stmt: u8) -> u64 {
    if zkml_verifier::fasr_next::c1b_family(stmt) {
        OEND_SCAL_CELLS_C1B
    } else {
        OEND_SCAL_CELLS
    }
}

/// Active statement byte for O_end scalar-region sizing: the verifier switch when armed,
/// else the prover's adopted SB14 byte (matches `masked_port::head_masked`).
pub fn active_oend_stmt_byte() -> u8 {
    if crate::resident::reduce::masked_port::statement() {
        crate::resident::reduce::masked_port::statement_byte()
    } else {
        crate::skel::sb13().and_then(|s| s.get(8).copied()).unwrap_or(0)
    }
}

/// Cell 0 of the block of proof-wide O_end round unit `u` (oracle 6): `MSC_SLOT_OFFSET + 16 u`.
pub fn oend_round_cell(u: u64) -> u64 {
    crate::fasr_next::c2p::msc::block_offset(u)
}

/// Cell 0 of head round `j` of the head unit whose first head round is `r_i` (R_0 = 0, R_1 = 21).
pub fn head_round_cell(r_i: u64, j: u64) -> u64 {
    oend_round_cell(HEAD_ROUND0 + r_i + j)
}

/// Cell of scalar group `q`, cell `t`, in the top-relative O_end scalar region of `region` cells
/// (d0 D8 (f): `R` OWED, set from the O_end S_O count): `slot end - region + 4 q + t`. Refused by
/// name: a group past the region, `t` over 3, a region that reaches the weight blocks.
pub fn oend_scal_cell(region: u64, q: u64, t: u64) -> Result<u64, String> {
    use crate::fasr_next::c2p::msc::{MSC_SLOT_CELLS, MSC_SLOT_OFFSET};
    let weights_end = oend_round_cell(HEAD_ROUND0);
    if region % 4 != 0 || region > MSC_SLOT_CELLS || MSC_SLOT_OFFSET + MSC_SLOT_CELLS - region < weights_end + HEAD_CELLS {
        return Err(format!("O_end mask slot overflow: scalar region of {region} cells meets the weight blocks or the head frame"));
    }
    if q >= region / 4 {
        return Err(format!("O_end mask slot overflow: scalar region holds {} groups, got index {q}", region / 4));
    }
    if t > 3 {
        return Err(format!("scalar group: cell {t} not in 0..3"));
    }
    Ok(MSC_SLOT_OFFSET + MSC_SLOT_CELLS - region + 4 * q + t)
}

// ---- Head form A (Z2-B, E-32): the head port space at C1b, any shape ----

/// Schedule key of the head port space: no model layer (layers are < 2^16). Label space is 0.
pub const HEAD_PORT_LAYER: u32 = 0x7FFF_0000;
/// First O_end instance of the head units (d0 D18: space 0, instances from 1,330).
pub const HEAD_INST0: u32 = 1330;
/// First O_end home scalar group of the head units (after 528 splits and x0, E-32 1.5).
pub const HEAD_Q0: u32 = 529;
/// Call sites of the head port units, in wire order (unit 0, unit 1).
pub const HEAD_SITE_NAMES: [&str; 2] = ["logit_row_batch", "rowscale_batch"];

/// Where the O_end slot of 1 proof sits and where its head frame starts: `base` and `cells` are
/// the statement layout's MSC slot, `round0` the number of weight rounds (`sum(schedule_ks)`).
/// At 4096x16 this is `(MSC_SLOT_OFFSET, 2^18, 12_108)`; any other shape brings its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadGeo {
    pub base: u64,
    pub cells: u64,
    pub round0: u64,
}

impl HeadGeo {
    /// Cell 0 of head round `j` of the unit whose first head round is `first` (stride 16).
    pub fn round_cell(&self, first: u64, j: u64) -> u64 {
        self.base + OEND_FRAME * (self.round0 + first + j)
    }

    /// Cell `t` of scalar group `q` in a top-relative region of `region` cells.
    /// Refused by name: a group past the region, `t` over 3, a region that meets the head frame.
    pub fn scal_cell_region(&self, region: u64, head_end: u64, q: u64, t: u64) -> Result<u64, String> {
        let frame_end = self.base + OEND_FRAME * (self.round0 + head_end);
        if region % 4 != 0 || self.cells < region || self.base + self.cells - region < frame_end {
            return Err(format!("O_end mask slot overflow: scalar region of {region} cells meets the head frame"));
        }
        if q >= region / 4 {
            return Err(format!("O_end mask slot overflow: scalar region holds {} groups, got index {q}", region / 4));
        }
        if t > 3 {
            return Err(format!("scalar group: cell {t} not in 0..3"));
        }
        Ok(self.base + self.cells - region + 4 * q + t)
    }

    /// Cell `t` of scalar group `q` for explicit statement byte `stmt` (`oend_scal_cells(stmt)`).
    pub fn scal_cell_at(&self, stmt: u8, head_end: u64, q: u64, t: u64) -> Result<u64, String> {
        if zkml_verifier::fasr_next::is_v6_exact(stmt) && (OEND_V6_RTIE.q_first..=OEND_V6_RTIE.q_last).contains(&q) {

            let rel = oend_v6_rtie_rel_cell(stmt, q, t)?;
            return self.v6_top_relative(head_end, rel);
        }
        self.scal_cell_region(oend_scal_cells(stmt), head_end, q, t)
    }

    /// Absolute cell of a `0xF6` relative cell `rel` (record-shape relative to the slot base), made
    /// top-relative so a shorter slot keeps the same distance from its top. Refuses a cell that
    /// meets the head frame.
    fn v6_top_relative(&self, head_end: u64, rel: u64) -> Result<u64, String> {
        let from_top = crate::fasr_next::c2p::msc::MSC_SLOT_CELLS - rel;
        let frame_end = self.base + OEND_FRAME * (self.round0 + head_end);
        if self.cells < from_top || self.base + self.cells - from_top < frame_end {
            return Err("O_end mask slot overflow: 0xF6 RTIE band meets the head frame".to_string());
        }
        Ok(self.base + self.cells - from_top)
    }

    /// Cell `t` of head scalar group `q` in the top-relative region sized by the active statement
    /// byte (`5,636` cells at `0xF5` and `0xF6`, `2,156` cells at every other byte including `0xF4`).
    pub fn scal_cell(&self, head_end: u64, q: u64, t: u64) -> Result<u64, String> {
        self.scal_cell_at(active_oend_stmt_byte(), head_end, q, t)
    }

    /// 4096x16 at the trunk constants.
    pub fn record_4096x16() -> Self {
        HeadGeo { base: crate::fasr_next::c2p::msc::MSC_SLOT_OFFSET, cells: crate::fasr_next::c2p::msc::MSC_SLOT_CELLS, round0: HEAD_ROUND0 }
    }
}
