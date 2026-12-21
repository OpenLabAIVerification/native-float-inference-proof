use core::cell::RefCell;
use core::marker::PhantomData;
use std::collections::BTreeMap;

use crate::gpu1to1::a1b_ffi;
use crate::gpu1to1::ak3::E3;
use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
use crate::gpu1to1::ak3_msc::SecSlice;
use zkml_reduction::fasr_next::field::{canon, ChallengeField, B};
use zkml_reduction::fasr_next::n3_iface::{
    gpu_scrub_latch_set, N3LayerSite, N3_RANGE_NS, N3_RANGE_TREES, N3_RANGE_TREES_V2,
    N3_RANGE_TREES_V7_LAYER,
};
use zkml_reduction::fasr_next::n3_slot0::mode_t::{NS_MAX, NS_MIN};
use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
    N3_V2_RANGE_COL_IDX, N3_V2_RANGE_WIDTHS, ND_PROD_V2, NLEAF_V2, NS_MAX_V2, NS_MIN_V2,
    N_O1_COLS_V2,
};
use zkml_reduction::goldilocks::Goldilocks3 as Gl3;

/// Scrub one `Class::Secret` buffer on device. A failure is logged AND latched (sticky, P2-B): the
/// proof is refused by `NAME_N3_GPU_SCRUB_FAIL` at proof end (`n3_fill::gpu_scrub_gate`).
fn scrub_latched(s: &mut SecSlice, what: &str) {
    let res = s.scrub_now().map_err(|e| e.to_string());
    if let Err(e) = res {
        eprintln!("[N3_IFACE_GPU] {what} scrub error: {e}");
        gpu_scrub_latch_set(&format!("{what}: {e}"));
    }
}

/// Range limb columns (`Class::Secret`, `2^ns` words each) and their bit widths:
/// `15` trees at `0xF6`, `170` (`85 X3 + 85 X2`) trees at `0xF7`.
pub struct N3RangeCols<'a> {
    pub widths: Vec<u32>,
    pub cols: Vec<SecSlice>,
    pub _lt: PhantomData<&'a ()>,
}

impl N3RangeCols<'_> {
    /// Scrub every owned `Class::Secret` limb column on device (a scrub error is latched, P2-B).
    pub fn scrub_all(&mut self) {
        for (idx, c) in self.cols.iter_mut().enumerate() {
            scrub_latched(c, &format!("scrub_all col[{idx}]"));
        }
        self.cols.clear();
    }
}

struct PutLeaves {
    layer: u32,
    zeta: Vec<E3>,
    hat: SecSlice,
}

#[derive(Default)]
struct GpuIfaceState {
    staged_cols: Option<(u32, N3RangeCols<'static>)>,
    put_leaves: Option<PutLeaves>,
    /// `(layer, site) -> (rho_n3 in Track A MSB order, nd)`.
    rho: BTreeMap<(u32, N3LayerSite), (Vec<E3>, usize)>,
}

thread_local! {
    static STATE: RefCell<GpuIfaceState> = RefCell::new(GpuIfaceState::default());
}

#[cfg(test)]
fn clear_td_state() {
    test_double::clear_td();
}

#[cfg(not(test))]
fn clear_td_state() {}

#[cfg(test)]
fn take_td_cols() -> Option<N3RangeCols<'static>> {
    test_double::take_cols()
}

#[cfg(not(test))]
fn take_td_cols() -> Option<N3RangeCols<'static>> {
    None
}

#[cfg(test)]
fn peek_td_rho() -> Option<(Vec<E3>, usize)> {
    test_double::peek_rho()
}

#[cfg(not(test))]
fn peek_td_rho() -> Option<(Vec<E3>, usize)> {
    None
}

fn scrub_state(st: &mut GpuIfaceState) {
    if let Some((_, mut cols)) = st.staged_cols.take() {
        cols.scrub_all();
    }
    if let Some(mut pl) = st.put_leaves.take() {
        scrub_latched(&mut pl.hat, "scrub_state put_leaves");
    }
    st.rho.clear();
    clear_td_state();
}

/// Clear and scrub all staged N3 GPU interface buffers (called from `n3_fill::prove_entry_clear`
/// on prove entry and RAII unwind).
pub fn clear_all() {
    let _ = STATE.try_with(|s| {
        let mut st = s.borrow_mut();
        scrub_state(&mut st);
    });
}

/// Stage the `Class::Secret` limb columns before P2 (`15` cols at `0xF6`, `85` or `170` at `0xF7`).
pub fn stage_range_leaf_cols(layer: u32, cols: N3RangeCols<'static>) -> Result<(), String> {
    let n_cols = cols.cols.len();
    let valid_count =
        n_cols == N3_RANGE_TREES || n_cols == N3_RANGE_TREES_V2 || n_cols == N3_RANGE_TREES_V7_LAYER;
    if !valid_count || cols.widths.len() != n_cols {
        return Err(format!(
            "NAME_N3_IFACE_GPU_SHAPE: bad col/width counts ({n_cols}, {})",
            cols.widths.len()
        ));
    }
    let expected_len = if n_cols == N3_RANGE_TREES {
        1usize << N3_RANGE_NS
    } else {
        cols.cols.first().map_or(0, SecSlice::len)
    };
    if !expected_len.is_power_of_two()
        || expected_len < (1usize << NS_MIN)
        || expected_len > (1usize << NS_MAX)
    {
        return Err(format!(
            "NAME_N3_IFACE_GPU_SHAPE: bad col len {expected_len}"
        ));
    }
    for (i, c) in cols.cols.iter().enumerate() {
        if c.len() != expected_len {
            return Err(format!(
                "NAME_N3_IFACE_GPU_SHAPE: col {i} len {} != {expected_len}",
                c.len()
            ));
        }
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if let Some((_, mut prev)) = st.staged_cols.take() {
            prev.scrub_all();
        }
        st.staged_cols = Some((layer, cols));
    });
    Ok(())
}

/// Extract all `170` `0xF7` `G_N3` range columns (`85` from `cols_x3_107` followed by `85` from
/// `cols_x2_107`) purely device-to-device into owned `Class::Secret` `SecSlice`s (0 host copies).
pub fn build_range_leaf_cols_v7(
    cols_x3_107: &DevBuf<u64>,
    cols_x2_107: &DevBuf<u64>,
    ns: u32,
    stream: Stream,
) -> Result<N3RangeCols<'static>, String> {
    let ns_u = ns as usize;
    if !(NS_MIN_V2..=NS_MAX_V2).contains(&ns_u) {
        return Err(format!("NAME_N3_IFACE_GPU_SHAPE: v7 ns {ns} outside [{NS_MIN_V2}, {NS_MAX_V2}]"));
    }
    let rows = 1usize << ns_u;
    let need = N_O1_COLS_V2
        .checked_mul(rows)
        .ok_or_else(|| "NAME_N3_IFACE_GPU_SHAPE: 107 * 2^ns overflow".to_string())?;
    if cols_x3_107.class() != Class::Secret
        || cols_x2_107.class() != Class::Secret
        || cols_x3_107.len() < need
        || cols_x2_107.len() < need
    {
        return Err(format!(
            "NAME_N3_IFACE_GPU_SHAPE: v7 range source class/len mismatch (need {need}, got {}, {})",
            cols_x3_107.len(),
            cols_x2_107.len()
        ));
    }
    let mut widths = Vec::with_capacity(N3_RANGE_TREES_V7_LAYER);
    let mut cols: Vec<SecSlice> = Vec::with_capacity(N3_RANGE_TREES_V7_LAYER);
    let mut extract = |src_buf: &DevBuf<u64>, tag: &str| -> Result<(), String> {
        for (&col_idx, &w) in N3_V2_RANGE_COL_IDX.iter().zip(N3_V2_RANGE_WIDTHS.iter()) {
            if col_idx >= N_O1_COLS_V2 {
                return Err(format!("NAME_N3_IFACE_GPU_SHAPE: bad v2 range col_idx {col_idx}"));
            }
            let mut dst = SecSlice::zeroed_on(rows, stream)
                .map_err(|e| format!("NAME_N3_IFACE_GPU_ALLOC: {tag} col {col_idx}: {e}"))?;
            // SAFETY: `src_buf` holds at least `107 * rows` device words and `dst` holds `rows` words on `stream`.
            let rc = unsafe {
                a1b_ffi::zkml_1to1_a1b_d2d(
                    dst.as_mut_ptr(),
                    src_buf.ptr().add(col_idx * rows),
                    rows,
                    stream.raw(),
                )
            };
            if rc != 0 {
                scrub_latched(&mut dst, "build_range_leaf_cols_v7 d2d failure");
                return Err(format!("NAME_N3_IFACE_GPU_D2D: {tag} col {col_idx} rc={rc}"));
            }
            widths.push(w);
            cols.push(dst);
        }
        Ok(())
    };
    if let Err(e) = extract(cols_x3_107, "X3").and_then(|()| extract(cols_x2_107, "X2")) {
        for (i, mut c) in cols.into_iter().enumerate() {
            scrub_latched(&mut c, &format!("build_range_leaf_cols_v7 rollback col[{i}]"));
        }
        return Err(e);
    }
    if cols.len() != 2 * NLEAF_V2 {
        let got = cols.len();
        for (i, mut c) in cols.into_iter().enumerate() {
            scrub_latched(&mut c, &format!("build_range_leaf_cols_v7 len mismatch col[{i}]"));
        }
        return Err(format!(
            "NAME_N3_IFACE_GPU_D2D: expected {} cols, got {}",
            2 * NLEAF_V2,
            got
        ));
    }
    Ok(N3RangeCols {
        widths,
        cols,
        _lt: PhantomData,
    })
}

/// Extract and stage all `170` `0xF7` `G_N3` range columns (`85` `X3` + `85` `X2`) purely D2D
/// before P2 of `layer` (zero host copies).
pub fn stage_range_leaf_cols_v7(
    layer: u32,
    cols_x3_107: &DevBuf<u64>,
    cols_x2_107: &DevBuf<u64>,
    ns: u32,
    stream: Stream,
) -> Result<(), String> {
    let range_cols = build_range_leaf_cols_v7(cols_x3_107, cols_x2_107, ns, stream)?;
    stage_range_leaf_cols(layer, range_cols)
}

/// Record `rho_n3` (Track A MSB order, `E3` words) for `(layer, site)` with explicit `nd`.
pub fn note_sink_rho_site_e3(
    layer: u32,
    site: N3LayerSite,
    rho: Vec<E3>,
    nd: usize,
) -> Result<(), String> {
    if rho.is_empty() {
        return Err("NAME_N3_IFACE_GPU_RHO: empty rho_n3".to_string());
    }
    if nd == 0 || nd >= rho.len() {
        return Err(format!(
            "NAME_N3_IFACE_GPU_ND: nd {nd} outside 1..{} for rho_n3",
            rho.len()
        ));
    }
    STATE.with(|s| {
        s.borrow_mut().rho.insert((layer, site), (rho, nd));
    });
    Ok(())
}

/// Record `rho_n3` (Track A MSB order, `Gl3` elements) for `(layer, site)`.
pub fn note_sink_rho_site(layer: u32, site: N3LayerSite, rho_msb: &[Gl3]) {
    if rho_msb.len() < 2 {
        return;
    }
    let nd = if rho_msb.len() > N3_RANGE_NS as usize {
        rho_msb.len() - N3_RANGE_NS as usize
    } else {
        ND_PROD_V2.min(rho_msb.len() - 1)
    };
    let e3s: Vec<E3> = rho_msb
        .iter()
        .map(|v| {
            let cs = v.coords();
            [canon(cs[0]), canon(cs[1]), canon(cs[2])]
        })
        .collect();
    let _ = note_sink_rho_site_e3(layer, site, e3s, nd);
}

/// Record `rho_n3` (Track A MSB order) for `(layer, N3LayerSite::X3)` (`0xF6` wrapper).
pub fn note_sink_rho(layer: u32, rho: Vec<E3>, nd: usize) -> Result<(), String> {
    note_sink_rho_site_e3(layer, N3LayerSite::X3, rho, nd)
}

/// Take the `(zeta, hat)` leaf claims stored by `put_range_leaves(layer, ...)` for `U_B`.
pub fn take_put_range_leaves(layer: u32) -> Result<(Vec<E3>, SecSlice), String> {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let entry = st
            .put_leaves
            .take()
            .ok_or_else(|| format!("NAME_N3_IFACE_GPU_LEAVES: none put for layer {layer}"))?;
        if entry.layer != layer {
            let mut hat = entry.hat;
            scrub_latched(&mut hat, "take_put_range_leaves layer mismatch");
            return Err(format!(
                "NAME_N3_IFACE_GPU_LAYER: put leaves layer {} != {layer}",
                entry.layer
            ));
        }
        Ok((entry.zeta, entry.hat))
    })
}

/// Return true if any staged `SecSlice` or `rho` remains in this thread's GPU interface state.
pub fn has_staged_state() -> bool {
    STATE.with(|s| {
        let st = s.borrow();
        st.staged_cols.is_some() || st.put_leaves.is_some() || !st.rho.is_empty()
    })
}

pub fn range_leaf_cols(layer: u32) -> Result<N3RangeCols<'static>, String> {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if let Some((l, cols)) = st.staged_cols.take() {
            if l != layer {
                let mut cols = cols;
                cols.scrub_all();
                return Err(format!(
                    "NAME_N3_IFACE_GPU_LAYER: staged cols layer {l} != {layer}"
                ));
            }
            return Ok(cols);
        }
        if let Some(cols) = take_td_cols() {
            return Ok(cols);
        }
        Err(format!("NAME_N3_IFACE_GPU_COLS: no staged limb cols for layer {layer}"))
    })
}

/// Store the 15 masked leaf values at `zeta` for the U_B prover (pure D2D `Class::Secret`, 0 D2H).
pub fn put_range_leaves(layer: u32, zeta: &[E3], hat: &SecSlice) -> Result<(), String> {
    if !(NS_MIN as usize..=NS_MAX as usize).contains(&zeta.len()) {
        return Err(format!("NAME_N3_IFACE_GPU_SHAPE: bad zeta len {}", zeta.len()));
    }
    let want_words = N3_RANGE_TREES * 3;
    if hat.len() != want_words {
        return Err(format!(
            "NAME_N3_IFACE_GPU_SHAPE: hat len {} != {want_words}",
            hat.len()
        ));
    }
    let stream = Stream::compute();
    let mut dst = SecSlice::zeroed_on(want_words, stream)
        .map_err(|e| format!("NAME_N3_IFACE_GPU_ALLOC: {e}"))?;

    let rc = unsafe {
        a1b_ffi::zkml_1to1_a1b_d2d(dst.as_mut_ptr(), hat.as_ptr(), want_words, stream.raw())
    };
    if rc != 0 {
        scrub_latched(&mut dst, "put_range_leaves d2d failure");
        return Err(format!("NAME_N3_IFACE_GPU_D2D: rc={rc}"));
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if let Some(mut prev) = st.put_leaves.take() {
            scrub_latched(&mut prev.hat, "put_range_leaves previous");
        }
        st.put_leaves = Some(PutLeaves {
            layer,
            zeta: zeta.to_vec(),
            hat: dst,
        });
    });
    Ok(())
}

/// `rho_n3` after U_T (public challenge values) in Track A MSB order with its `nd` for `(layer, site)`.
fn sink_rho_nd_site(layer: u32, site: N3LayerSite) -> Result<(Vec<E3>, usize), String> {
    STATE.with(|s| {
        let st = s.borrow();
        if let Some((r, nd)) = st.rho.get(&(layer, site)) {
            return Ok((r.clone(), *nd));
        }
        if site == N3LayerSite::X3 {
            if let Some((&(l, _), _)) = st.rho.iter().find(|&(&(_, sk), _)| sk == site) {
                return Err(format!(
                    "NAME_N3_IFACE_GPU_LAYER: sink_rho layer {l} != {layer}"
                ));
            }
            if let Some(r) = peek_td_rho() {
                return Ok(r);
            }
        }
        Err(format!(
            "NAME_N3_IFACE_GPU_RHO: no rho_n3 for layer {layer} {site:?}"
        ))
    })
}

/// `rho_n3` after U_T (public challenge values), Track A MSB order (`X3` site).
pub fn sink_rho(layer: u32) -> Result<Vec<E3>, String> {
    sink_rho_nd_site(layer, N3LayerSite::X3).map(|(r, _)| r)
}

/// `rho_n3` mapped by `rho_n3_to_cast_lsb` (`E3` words) for `(layer, site)`.
pub fn sink_rho_cast_lsb_site_e3(layer: u32, site: N3LayerSite) -> Result<Vec<E3>, String> {
    let (rho, nd) = sink_rho_nd_site(layer, site)?;
    zkml_reduction::fasr_next::n3_iface::rho_n3_to_cast_lsb(&rho, nd)
}

/// `rho_n3` mapped by `rho_n3_to_cast_lsb` (`Gl3` elements) for `(layer, site)`.
pub fn sink_rho_cast_lsb_site(layer: u32, site: N3LayerSite) -> Option<Vec<Gl3>> {
    let e3s = sink_rho_cast_lsb_site_e3(layer, site).ok()?;
    e3s.into_iter()
        .map(|w| Gl3::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]))
        .collect()
}

/// `rho_n3` mapped by the canonical `rho_n3_to_cast_lsb` for the row-major `X3` cast (the only
/// form Track B's `Y_rho` pushforward and CodeWit leaf may use).
pub fn sink_rho_cast_lsb(layer: u32) -> Result<Vec<E3>, String> {
    sink_rho_cast_lsb_site_e3(layer, N3LayerSite::X3)
}

#[cfg(test)]
pub mod test_double {
    use std::cell::RefCell;

    use super::{scrub_state, N3RangeCols, STATE};
    use crate::gpu1to1::ak3::E3;

    #[derive(Default)]
    struct GpuTdState {
        td_cols: Option<N3RangeCols<'static>>,
        td_rho: Option<(Vec<E3>, usize)>,
    }

    thread_local! {
        static TD: RefCell<GpuTdState> = RefCell::new(GpuTdState::default());
    }

    pub(super) fn take_cols() -> Option<N3RangeCols<'static>> {
        TD.with(|s| s.borrow_mut().td_cols.take())
    }

    pub(super) fn peek_rho() -> Option<(Vec<E3>, usize)> {
        TD.with(|s| s.borrow().td_rho.clone())
    }

    pub(super) fn clear_td() {
        TD.with(|s| {
            let mut st = s.borrow_mut();
            if let Some(mut cols) = st.td_cols.take() {
                cols.scrub_all();
            }
            st.td_rho = None;
        });
    }

    /// Install synthetic Secret limb columns for Track B RG join GPU tests.
    pub fn install_range(cols: N3RangeCols<'static>) {
        TD.with(|s| {
            let mut st = s.borrow_mut();
            if let Some(mut prev) = st.td_cols.take() {
                prev.scrub_all();
            }
            st.td_cols = Some(cols);
        });
    }

    /// Install synthetic `rho_n3` coordinates (Track A order) with `nd` for Track B sink GPU tests.
    pub fn install_rho(rho: Vec<E3>, nd: usize) {
        TD.with(|s| {
            s.borrow_mut().td_rho = Some((rho, nd));
        });
    }

    /// Clear any installed test double state.
    pub fn clear() {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            scrub_state(&mut st);
        });
    }
}
