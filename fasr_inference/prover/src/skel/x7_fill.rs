use zkml_reduction::resident::reduce::masked_port as mp;
use zkml_reduction::skel::mask_slot::{
    round_frame_cell_checked, R_B_CELLS, R_B_START, R_S_START, ROUND_FRAME,
    X7_FRAMES_PER_LAYER, X7_K_BF16, X7_K_FP8,
};
use zkml_reduction::skel::x7_place::{
    is_p13_unit_inst, x7_place_live, NAME_X7_PLACE_P13_OVERLAP, X7_DEGREE,
};

/// Refusal name when `fill_layer_main_dev` detects an out-of-range or overlapping X7 write window.
pub const NAME_X7_FILL_RANGE: &str = "x7_fill: write-range or overlap assertion failed";

/// Validated write-range layout of the 24 X7 DS R-B frames for `layer` in a `2^log_n` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X7WriteWindow {
    pub slot_base: u64,
    pub fp8_space: u32,
    pub fp8_inst: u32,
    pub fp8_first_round: u64,
    pub bf16_space: u32,
    pub bf16_inst: u32,
    pub bf16_first_round: u64,
}

pub fn validate_write_window(layer: u32, log_n: u32, data_end: u64) -> Result<X7WriteWindow, String> {
    if log_n < 20 || log_n >= 63 {
        return Err(format!("{NAME_X7_FILL_RANGE}: layer {layer} log_n {log_n} outside [20, 63)"));
    }
    let total_cells = 1u64 << log_n;
    let slot_base = mp::layer_slot_base(log_n)?;
    let slot_cells = crate::skel::msc_route::SLOT_WINDOW as u64;
    if slot_base.checked_add(slot_cells).is_none_or(|end| end > total_cells) {
        return Err(format!("{NAME_X7_FILL_RANGE}: layer {layer} slot window exceeds 2^{log_n}"));
    }
    if data_end > slot_base {
        return Err(format!(
            "{NAME_X7_FILL_RANGE}: layer {layer} data_end {data_end} overlaps slot_base {slot_base}"
        ));
    }
    let (fp8_space, fp8_inst, fp8_first_round, fp8_k) = crate::skel::msc_route::x7_unit_place(layer, false)?;
    let (bf16_space, bf16_inst, bf16_first_round, bf16_k) = crate::skel::msc_route::x7_unit_place(layer, true)?;
    if fp8_k != X7_K_FP8 || bf16_k != X7_K_BF16 {
        return Err(format!(
            "{NAME_X7_FILL_RANGE}: layer {layer} X7 round counts ({fp8_k}, {bf16_k}) != ({X7_K_FP8}, {X7_K_BF16})"
        ));
    }
    if is_p13_unit_inst(fp8_inst) || is_p13_unit_inst(bf16_inst) || fp8_inst == bf16_inst {
        return Err(format!(
            "{NAME_X7_PLACE_P13_OVERLAP}: layer {layer} invalid X7 insts ({fp8_inst}, {bf16_inst})"
        ));
    }
    let rb_lo = slot_base + R_B_START;
    let rb_hi = rb_lo + R_B_CELLS;
    let rs_lo = slot_base + R_S_START;
    let mut seen = Vec::with_capacity(X7_FRAMES_PER_LAYER as usize);
    for (first_round, k) in [(fp8_first_round, fp8_k), (bf16_first_round, bf16_k)] {
        for j in 0..k as u64 {
            let cell = round_frame_cell_checked(log_n, first_round, j)?;
            let end = cell
                .checked_add(ROUND_FRAME)
                .ok_or_else(|| format!("{NAME_X7_FILL_RANGE}: frame end overflow"))?;
            if cell < rb_lo || end > rb_hi {
                return Err(format!(
                    "{NAME_X7_FILL_RANGE}: layer {layer} frame [{cell}, {end}) outside R-B [{rb_lo}, {rb_hi})"
                ));
            }
            if cell < data_end {
                return Err(format!(
                    "{NAME_X7_FILL_RANGE}: layer {layer} frame {cell} overlaps data_end {data_end}"
                ));
            }
            if end > rs_lo {
                return Err(format!(
                    "{NAME_X7_FILL_RANGE}: layer {layer} frame end {end} overlaps R-S {rs_lo}"
                ));
            }
            if seen.contains(&cell) {
                return Err(format!(
                    "{NAME_X7_FILL_RANGE}: layer {layer} duplicate X7 frame cell {cell}"
                ));
            }
            seen.push(cell);
        }
    }
    Ok(X7WriteWindow {
        slot_base,
        fp8_space,
        fp8_inst,
        fp8_first_round,
        bf16_space,
        bf16_inst,
        bf16_first_round,
    })
}

#[allow(dead_code)]
pub unsafe fn fill_layer_main_dev(
    layer: u32,
    cells_dev: *mut u64,
    log_n: u32,
    data_end: u64,
) -> Result<usize, String> {
    if !x7_place_live(mp::statement_byte()) {
        return Ok(0);
    }
    if cells_dev.is_null() {
        return Err(format!("{NAME_X7_FILL_RANGE}: layer {layer} null cells_dev pointer"));
    }
    let win = validate_write_window(layer, log_n, data_end)?;
    // When `register_layer_schedule` registered both X7 units into `msc_route::UNITS`,
    // `scatter_layer_guarded` immediately before this hook already scattered all 24 Secret frames.
    if crate::skel::msc_route::has_registered_x7_units(layer) {
        return Ok(X7_FRAMES_PER_LAYER as usize);
    }
    // W4 M-L6: at exact 0xF6, refuse the standalone scatter fallback if X7 units were never scheduled.
    if zkml_reduction::skel::x7_place::x7_place_live_now() {
        return Err(format!(
            "{}: layer {layer} missing registered X7 units at 0xF6",
            zkml_reduction::skel::x7_place::NAME_X7_MISSING_SCHED
        ));
    }
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        let seed = crate::skel::attempt::seed()?;
        // SAFETY: `validate_write_window` verified `slot_base + SLOT_CELLS <= 2^log_n` and `cells_dev != null`.
        let slot = unsafe {
            crate::c2p_gpu::MaskSlot::borrowed(
                cells_dev.add(win.slot_base as usize),
                crate::skel::msc_route::SLOT_WINDOW,
            )
        }
        .map_err(|e| format!("x7_fill mask slot: {e:?}"))?;
        let deg_u32 = X7_DEGREE as u32;
        for (space, inst, first_round, k) in [
            (win.fp8_space, win.fp8_inst, win.fp8_first_round, X7_K_FP8),
            (win.bf16_space, win.bf16_inst, win.bf16_first_round, X7_K_BF16),
        ] {
            let degs = vec![deg_u32; k];
            let bases: Vec<u32> = (0..k as u64)
                .map(|j| (R_B_START + ROUND_FRAME * (first_round + j)) as u32)
                .collect();
            // Secret-class note: `seed.msc_scatter` writes BLAKE3-derived Secret mask words
            // directly into the device `slot` R-B frames; zero host copy, zero Secret D2H.
            seed.msc_scatter(&slot, space, inst, &degs, &bases)
                .map_err(|e| format!("x7_fill scatter layer {layer} inst {inst}: {e:?}"))?;
        }
        Ok(X7_FRAMES_PER_LAYER as usize)
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    {
        let _ = win;
        Err("x7_fill: standalone device scatter requires cuda or cuda_kernels build".to_string())
    }
}
