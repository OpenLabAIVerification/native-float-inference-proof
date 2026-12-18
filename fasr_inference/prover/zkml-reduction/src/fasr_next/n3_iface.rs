use core::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use ark_ff::Zero;

use crate::fasr_next::field::{ChallengeField, B};
use crate::fasr_next::head_masked::{eq_tab, MaskId};
use crate::fasr_next::head_masked::E;
use crate::fasr_next::n3_slot0::mode_t::{self as mode_t, LeafInput, ModeTParams, M_LEAF0, NLEAF};
use crate::fasr_next::n3_slot0::mode_t_v2;
use zkml_verifier::fasr_next::{is_v6_exact, is_v6zk, is_v7zk, STMT_DEV_V6ZK};

pub const N3_RANGE_TREES: usize = 15;
pub const N3_RANGE_TREES_V2: usize = mode_t_v2::NLEAF_V2;
/// Combined `G_N3` column range trees per layer at `0xF7` Step C: `85` for `X3(l)` + `85` for `X2(l)`.
pub const N3_RANGE_TREES_V7_LAYER: usize = 170;
pub const N3_RANGE_NS: u32 = 12;
pub const N3_Y_RHO_OFFSET: u64 = 26 << 16;
pub const N3_Y_RHO_LOG: u32 = 16;

/// Which of the two per-layer RMSNorm Mode T v2 sites on a transformer layer (`0xF7` Step C):
/// `X3` (layer output / `rms.final` on layer `L - 1`, `attn.n1` of layer `l + 1` on `l < L - 1`)
/// or `X2` (`mlp.normed` of layer `l`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum N3LayerSite {
    X3 = 0,
    X2 = 1,
}

impl N3LayerSite {
    /// Both per-layer sites in canonical `(X3, X2)` order (`G_N3` trees `[0..85]` then `[85..170]`).
    pub const ALL: [Self; 2] = [Self::X3, Self::X2];
}

pub const N3_RANGE_WIDTHS_PROD: [u32; N3_RANGE_TREES] = [
    21, 24, 19, 11, 23, 22, 23, 24, 6, 24, 24, 7, 24, 24, 7,
];

pub const N3_RANGE_WIDTHS_V2: [u32; N3_RANGE_TREES_V2] = mode_t_v2::N3_V2_RANGE_WIDTHS;

/// Oracle-1 column indices (`0..107`) for the 85 Mode T v2 range trees at `0xF7`.
pub const N3_RANGE_COL_IDX_V2: [usize; N3_RANGE_TREES_V2] = mode_t_v2::N3_V2_RANGE_COL_IDX;

/// Active Mode T range-tree count for statement byte `stmt`: `85` at `0xF7`, `15` otherwise.
pub const fn n3_range_trees_at(stmt: u8) -> usize {
    if is_v7zk(stmt) {
        N3_RANGE_TREES_V2
    } else {
        N3_RANGE_TREES
    }
}

const _: () = assert!(N3_RANGE_TREES == NLEAF);
const _: () = assert!(N3_RANGE_TREES_V2 == 85);
const _: () = assert!(N3_RANGE_TREES_V7_LAYER == 2 * N3_RANGE_TREES_V2);
const _: () = assert!((N3_RANGE_TREES as u64) * (1u64 << N3_RANGE_NS) == 61_440);
const _: () = assert!((N3_RANGE_TREES_V2 as u64) * (1u64 << N3_RANGE_NS) == 348_160);
const _: () = assert!((N3_RANGE_TREES_V7_LAYER as u64) * (1u64 << N3_RANGE_NS) == 696_320);
const _: () = assert!(N3_Y_RHO_OFFSET == (26u64 << 16));
const _: () = assert!(N3_Y_RHO_OFFSET % (1u64 << N3_Y_RHO_LOG) == 0);

/// Site-aware Mode T Oracle-1 column offset inside `C2P_MAIN(l)`:
/// - at `0xF6`, `X3` delegates to `n3_main15_col_offset` (11-column band) and `X2` is refused;
/// - at `0xF7` (`is_v7zk`), reserves `214 = 2 * 107` columns below `slot_base(log_n)`:
///   `X3` occupies `B - (107 - col_idx) << ns`, `X2` occupies `B - (214 - col_idx) << ns`,
///   refusing if `B - (214 << ns) < data_end`.
pub fn n3_main_col_offset_for_site(
    stmt: u8,
    site: N3LayerSite,
    log_n: u32,
    data_end: u64,
    ns: u32,
    col_idx: u64,
) -> Result<u64, String> {
    use crate::skel::mask_slot::{
        n3_main15_col_offset, slot_base_checked, LAYER_SLOT_LOG, N3_V2_MAIN15_DATA_COLS,
        NAME_N3_MAIN15_ROOM,
    };
    if !is_v7zk(stmt) {
        if site != N3LayerSite::X3 {
            return Err(format!(
                "{NAME_N3_MAIN15_ROOM}: site {site:?} requires 0xF7 (got {stmt:#04x})"
            ));
        }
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
    let total_two_site = (2 * N3_V2_MAIN15_DATA_COLS)
        .checked_mul(col_cells)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: 2-site cell count overflow"))?;
    let low_base = b
        .checked_sub(total_two_site)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: slot_base {b} < {total_two_site}"))?;
    if low_base < data_end {
        return Err(format!(
            "{NAME_N3_MAIN15_ROOM}: data_end {data_end} + {total_two_site} > slot_base {b}"
        ));
    }
    let site_base_cols = match site {
        N3LayerSite::X3 => N3_V2_MAIN15_DATA_COLS,
        N3LayerSite::X2 => 2 * N3_V2_MAIN15_DATA_COLS,
    };
    let site_offset_from_b = (site_base_cols - col_idx)
        .checked_mul(col_cells)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: site offset overflow"))?;
    b.checked_sub(site_offset_from_b)
        .ok_or_else(|| format!("{NAME_N3_MAIN15_ROOM}: site offset underflow"))
}

struct StashedLeaves {
    layer: u32,
    leaf: LeafInput,
    verified_kappa: Vec<E>,
    discharged_in_ledger: bool,
}

#[derive(Default)]
struct IfaceState {
    leaves: Option<StashedLeaves>,
    /// Keyed by `(layer, site)`: `(rho_n3 in Track A MSB order, optional nd = log2(d_model))`.
    rho_map: BTreeMap<(u32, N3LayerSite), (Vec<E>, Option<usize>)>,
    /// `(layer, site)` pairs consumed via `take_verified_rho_site` in this proof, so
    /// `note_sink_logup(layer)` stays valid after `LayerV::finish` consumes the site's `rho`.
    rho_taken: BTreeSet<(u32, N3LayerSite)>,
    #[cfg(test)]
    td_widths: Option<[u32; N3_RANGE_TREES]>,
    #[cfg(test)]
    td_leaves: Option<Vec<Vec<u64>>>,
    #[cfg(test)]
    td_nd: Option<usize>,
    #[cfg(test)]
    td_rho: Option<Vec<[u64; 3]>>,
}

thread_local! {
    static STATE: RefCell<IfaceState> = RefCell::new(IfaceState::default());
}

fn c_to_e3<C: ChallengeField>(v: C) -> Result<E, String> {
    if C::DEGREE != 3 {
        return Err(format!("NAME_N3_IFACE_FIELD: requires GF(p^3), got degree {}", C::DEGREE));
    }
    let coords = v.coords();
    E::from_coords(&coords).ok_or_else(|| "NAME_N3_IFACE_FIELD: invalid GF(p^3) coords".to_string())
}

fn e3_to_c<C: ChallengeField>(v: E) -> Result<C, String> {
    if C::DEGREE != 3 {
        return Err(format!("NAME_N3_IFACE_FIELD: requires GF(p^3), got degree {}", C::DEGREE));
    }
    let coords = v.coords();
    C::from_coords(&coords).ok_or_else(|| "NAME_N3_IFACE_FIELD: invalid GF(p^3) coords".to_string())
}

fn leaf_mask_ids_at(stmt: u8) -> Vec<MaskId> {
    let n_trees = n3_range_trees_at(stmt);
    let base = if is_v7zk(stmt) { mode_t_v2::M_LEAF0_V2 } else { M_LEAF0 };
    (0..n_trees as u8).map(|t| MaskId::N3(base + t)).collect()
}

/// Pure rule shared by both tracks (not a stub):
/// - `0xF6`: layer `L - 1` only;
/// - `0xF7` (Step C): every layer `0..L` (`X3(l)` and `X2(l)`).
pub fn live_at(stmt: u8, layer: u32, layers: u32) -> bool {
    if is_v7zk(stmt) {
        layers > 0 && layer < layers
    } else {
        is_v6zk(stmt) && layers > 0 && layer + 1 == layers
    }
}

/// Range widths of the 15 v1 trees at exact `0xF6`; `None` off `0xF6` layer `L - 1`.
pub fn range_widths(stmt: u8, layer: u32, layers: u32) -> Option<[u32; N3_RANGE_TREES]> {
    if !is_v6_exact(stmt) || !live_at(stmt, layer, layers) {
        return None;
    }
    #[cfg(test)]
    if let Some(w) = STATE.with(|s| s.borrow().td_widths) {
        return Some(w);
    }
    let w = ModeTParams::production_at(stmt).range_widths();
    debug_assert_eq!(w, N3_RANGE_WIDTHS_PROD);
    Some(w)
}

/// Statement-version-aware range widths slice: 15 trees at `0xF6`, 85 trees at `0xF7`, `None` off `live_at`.
pub fn range_widths_slice(stmt: u8, layer: u32, layers: u32) -> Option<&'static [u32]> {
    if !live_at(stmt, layer, layers) {
        return None;
    }
    if is_v7zk(stmt) {
        Some(&N3_RANGE_WIDTHS_V2)
    } else {
        Some(&N3_RANGE_WIDTHS_PROD)
    }
}

/// R-S home of the masked unstack value of tree `t` (W0B-1 M_LEAF0 + t).
pub fn leaf_home(t: usize) -> u64 {
    crate::skel::mask_slot::N3_OPTA_RS_GROUP_FIRST + t as u64
}

/// Hand the masked leaf values at `zeta` to `U_B` (`15` trees at `0xF6`, `85` trees at `0xF7`).
pub fn take_range_leaves_at<C: ChallengeField>(
    stmt: u8,
    layer: u32,
    zeta: &[C],
    hat: &[C],
    kappa: &[C],
) -> Result<(), String> {
    let n_trees = n3_range_trees_at(stmt);
    let ns = zeta.len();
    if !(mode_t::NS_MIN as usize..=mode_t::NS_MAX as usize).contains(&ns) {
        return Err(format!("NAME_N3_IFACE_SHAPE: bad zeta len {ns}"));
    }
    if hat.len() != n_trees || kappa.len() != n_trees {
        return Err(format!(
            "NAME_N3_IFACE_SHAPE: expected {n_trees} leaves, got hat={} kappa={}",
            hat.len(),
            kappa.len()
        ));
    }
    let mut z_e = Vec::with_capacity(ns);
    for &z in zeta {
        z_e.push(c_to_e3(z)?);
    }
    let mut a_e = Vec::with_capacity(n_trees);
    for &h in hat {
        a_e.push(c_to_e3(h)?);
    }
    let mut k_e = Vec::with_capacity(n_trees);
    for &k in kappa {
        let ke = c_to_e3(k)?;
        if ke.is_zero() {
            return Err(format!(
                "{}: zero kappa_lambda",
                crate::fasr_next::n3_slot0::N3Name::ModeTClearLeaf.name()
            ));
        }
        k_e.push(ke);
    }
    let leaf = LeafInput::Masked {
        zeta: z_e,
        a_lambda: a_e,
        kappa_lambda: k_e.clone(),
        masks: leaf_mask_ids_at(stmt),
    };
    // Only discharge here if BOTH the duty ledger AND the Mode T binder note already exist,
    // routing strictly through `discharge_range_tree(t, Some(&k_e))` so verifier-derived
    // `kappa_lambda` is checked against the stashed Mode T leaf before any range duty closes.
    // When called BEFORE `verify_layer15_n3_final` (normal prologue order), `discharged_in_ledger`
    // stays `false` and `verify_layer15_n3_if_live` discharges all trees with `Some(&verified_kappa)`.
    let mut discharged_in_ledger = false;
    if mode_t::duty_ledger().is_some() && crate::skel::v4v::n3_oend_c1b::has_pending_note() {
        for t in 0..n_trees {
            crate::skel::v4v::n3_oend_c1b::discharge_range_tree(t, Some(&k_e))
                .map_err(|r| r.why)?;
        }
        discharged_in_ledger = true;
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.leaves = Some(StashedLeaves {
            layer,
            leaf,
            verified_kappa: k_e,
            discharged_in_ledger,
        });
    });
    Ok(())
}

pub fn take_range_leaves<C: ChallengeField>(
    layer: u32,
    zeta: &[C],
    hat: &[C],
    kappa: &[C],
) -> Result<(), String> {
    take_range_leaves_at(STMT_DEV_V6ZK, layer, zeta, hat, kappa)
}

/// The U_T final point `rho_n3` (23 coordinates) in Track A order: `rho[0]` is the MSB of the
/// column-major index `(c << ns) | i` (`c` = channel, `i` = position). Track B consumers MUST use
/// [`sink_rho_cast_lsb`], never this value, to address the row-major `X3` cast.
pub fn sink_rho<C: ChallengeField>(layer: u32) -> Result<Vec<C>, String> {
    sink_rho_with_nd_site::<C>(layer, N3LayerSite::X3, None).map(|(r, _)| r)
}

/// Site-keyed `rho_n3` in Track A MSB order.
pub fn sink_rho_site<C: ChallengeField>(layer: u32, site: N3LayerSite) -> Result<Vec<C>, String> {
    sink_rho_with_nd_site::<C>(layer, site, None).map(|(r, _)| r)
}

/// `rho_n3` in Track A order with the verified `nd` (`log2(d_model)`) for `(layer, site)`.
fn sink_rho_with_nd_site<C: ChallengeField>(
    layer: u32,
    site: N3LayerSite,
    nd_fallback: Option<usize>,
) -> Result<(Vec<C>, usize), String> {
    if C::DEGREE != 3 {
        return Err(format!("NAME_N3_IFACE_FIELD: requires GF(p^3), got degree {}", C::DEGREE));
    }
    let (rho_e, nd) = STATE.with(|s| -> Result<(Vec<E>, usize), String> {
        let st = s.borrow();
        if let Some((r, nd_opt)) = st.rho_map.get(&(layer, site)) {
            let nd = nd_opt
                .or(nd_fallback)
                .unwrap_or_else(|| r.len().saturating_sub(N3_RANGE_NS as usize));
            return Ok((r.clone(), nd));
        }
        if let Some(&(l, _)) = st.rho_map.keys().find(|&&(_, s_k)| s_k == site) {
            return Err(format!("NAME_N3_IFACE_LAYER: sink_rho layer {layer} != {l}"));
        }
        #[cfg(test)]
        if site == N3LayerSite::X3 {
            if let Some(ref td) = st.td_rho {
                let mut out = Vec::with_capacity(td.len());
                for w in td {
                    let coords = [B::from(w[0]), B::from(w[1]), B::from(w[2])];
                    let e = E::from_coords(&coords)
                        .ok_or_else(|| "NAME_N3_IFACE_TD: bad rho words".to_string())?;
                    out.push(e);
                }
                let nd = st
                    .td_nd
                    .ok_or_else(|| "NAME_N3_IFACE_ND: test double rho has no nd".to_string())?;
                return Ok((out, nd));
            }
        }
        Err(format!("NAME_N3_IFACE_RHO: no verified rho_n3 for layer {layer} site {site:?}"))
    })?;
    let mut out = Vec::with_capacity(rho_e.len());
    for e in rho_e {
        out.push(e3_to_c(e)?);
    }
    Ok((out, nd))
}

/// The one canonical coordinate map between the 2 tracks (`rho_n3_to_cast_lsb`).
///
/// Track A (`n3_mode_t`, `n3_mode_t_gpu`, [`pushforward_eq_ref`]) addresses the producer codes at
/// the column-major index `(c << ns) | i` with an MSB-first `eq`: `rho[0]` is bit `nd + ns - 1`.
/// Track B (`harness`, `cast_exact`, `ak3_layer`) addresses the row-major `X3` cast at the flat
/// index `(i << nd) | c` (`s * D + d`) with the LSB-first `eq_table`: `z[0]` is bit 0.
/// Both give the same `eq` weight to the same code iff `z[j] = rho[nd - 1 - j]` for `j < nd` and
/// `z[nd + j] = rho[nd + ns - 1 - j]` for `j < ns`, i.e. each half is reversed in place.
pub fn rho_n3_to_cast_lsb<T: Clone>(rho_msb: &[T], nd: usize) -> Result<Vec<T>, String> {
    if nd == 0 || nd >= rho_msb.len() {
        return Err(format!(
            "NAME_N3_IFACE_ND: nd {nd} outside 1..{} for rho_n3 of {} coordinates",
            rho_msb.len(),
            rho_msb.len()
        ));
    }
    let (c, i) = rho_msb.split_at(nd);
    Ok(c.iter().rev().chain(i.iter().rev()).cloned().collect())
}

/// Track A's `rho_n3` mapped by [`rho_n3_to_cast_lsb`] for the row-major `X3` cast (verifier path).
pub fn sink_rho_cast_lsb<C: ChallengeField>(layer: u32) -> Result<Vec<C>, String> {
    let (rho, nd) = sink_rho_with_nd_site::<C>(layer, N3LayerSite::X3, None)?;
    rho_n3_to_cast_lsb(&rho, nd)
}

/// Site-keyed `rho_n3` mapped by [`rho_n3_to_cast_lsb`] for the row-major cast of `(layer, site)`.
pub fn sink_rho_cast_lsb_site<C: ChallengeField>(
    layer: u32,
    site: N3LayerSite,
    nd_fallback: Option<usize>,
) -> Result<Vec<C>, String> {
    let (rho, nd) = sink_rho_with_nd_site::<C>(layer, site, nd_fallback)?;
    rho_n3_to_cast_lsb(&rho, nd)
}

/// The bf16 family verified the `beta_rho` terms (marks the SinkG LogUp duty).
pub fn note_sink_logup(layer: u32) -> Result<(), String> {
    let ok_layer = STATE.with(|s| {
        let st = s.borrow();
        if st.rho_map.keys().any(|&(l, _)| l == layer) || st.rho_taken.iter().any(|&(l, _)| l == layer) {
            return Ok(true);
        }
        if !st.rho_map.is_empty() || !st.rho_taken.is_empty() {
            return Ok(false);
        }
        if let Some(note) = mode_t::peek_verified() {
            return Ok(u32::from(note.layer) == layer);
        }
        #[cfg(test)]
        if st.td_rho.is_some() {
            return Ok(true);
        }
        Err(format!("NAME_N3_IFACE_SINK: no verified Mode T state for layer {layer}"))
    })?;
    if !ok_layer {
        return Err(format!("NAME_N3_IFACE_LAYER: note_sink_logup layer mismatch ({layer})"));
    }
    let l_u16 = u16::try_from(layer).map_err(|_| format!("NAME_N3_IFACE_LAYER: layer {layer} off u16"))?;
    let mut marked_site = false;
    for site_idx in [0u8, 1u8] {
        if mode_t::site_duty_ledger(l_u16, site_idx).is_some() {
            mode_t::mark_site_sink_discharged(l_u16, site_idx)?;
            marked_site = true;
        }
    }
    if !marked_site && mode_t::duty_ledger().is_some() {
        mode_t::mark_sink_discharged()?;
    }
    Ok(())
}

/// Separate-author CPU reference of the pushforward `k_*(eq(rho_n3))` over bf16 producer codes
/// (`2^16` entries, bit ordering identical to `head_masked::eq_tab(rho)` where `rho[0]` is MSB).
/// Track B uses this reference for the `K-SINK` kill probe (`L-093`).
pub fn pushforward_eq_ref(codes: &[u16], rho: &[E]) -> Result<Vec<E>, String> {
    let n = rho.len();
    if n == 0 || n > 28 {
        return Err(format!("NAME_N3_SINK_REF: unsupported rho len {n}"));
    }
    let expected = 1usize << n;
    if codes.len() != expected {
        return Err(format!(
            "NAME_N3_SINK_REF: codes len {} != 2^{n} ({expected})",
            codes.len()
        ));
    }
    let n_hi = n / 2;
    let n_lo = n - n_hi;
    let eq_hi = eq_tab(&rho[..n_hi]);
    let eq_lo = eq_tab(&rho[n_hi..]);
    let lo_len = 1usize << n_lo;
    let mut out = vec![E::zero(); 1usize << N3_Y_RHO_LOG];
    for (hi, &eh) in eq_hi.iter().enumerate() {
        let base = hi << n_lo;
        let slice = &codes[base..base + lo_len];
        for (lo, &code) in slice.iter().enumerate() {
            out[code as usize] += eh * eq_lo[lo];
        }
    }
    Ok(out)
}

/// Clear all per-proof verifier interface state (called on proof begin/reset).
pub fn reset() {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.leaves = None;
        st.rho_map.clear();
        st.rho_taken.clear();
    });
}

/// Refusal name (P2-B, T39 C2): a device scrub of a staged `Class::Secret` N3 buffer failed on this
/// prover thread in this proof. The proof is refused before release; a log line alone is not a guard.
pub const NAME_N3_GPU_SCRUB_FAIL: &str = "n3_iface_gpu: device scrub of a staged Secret N3 buffer failed";

thread_local! {
    /// `(failed scrubs, first detail)` of the proof on this thread. Thread-local so that parallel
    /// tests and parallel provers never share a latch (matches `witdev` `KEPT` / `STASH`).
    static GPU_SCRUB_LATCH: RefCell<(u32, Option<String>)> = const { RefCell::new((0, None)) };
}

/// Clear the scrub-failure latch of this thread (prove entry only: `ProofGuard::new`).
pub fn gpu_scrub_latch_reset() {
    let _ = GPU_SCRUB_LATCH.try_with(|l| *l.borrow_mut() = (0, None));
}

/// Latch one scrub failure (sticky until the next [`gpu_scrub_latch_reset`]). `what` names the
/// buffer and the device error; it never holds Secret data. Uses `try_with` for thread teardown.
pub fn gpu_scrub_latch_set(what: &str) {
    let _ = GPU_SCRUB_LATCH.try_with(|l| {
        let mut l = l.borrow_mut();
        l.0 = l.0.saturating_add(1);
        if l.1.is_none() {
            l.1 = Some(what.to_string());
        }
    });
}

/// Number of scrub failures latched on this thread since the last reset.
pub fn gpu_scrub_latch_count() -> u32 {
    GPU_SCRUB_LATCH.try_with(|l| l.borrow().0).unwrap_or(0)
}

/// Proof-end check: `Err` by [`NAME_N3_GPU_SCRUB_FAIL`] when any scrub failed. Does NOT clear the
/// latch (sticky: every later check refuses too).
pub fn gpu_scrub_latch_check() -> Result<(), String> {
    let n = gpu_scrub_latch_count();
    if n == 0 {
        return Ok(());
    }
    let detail = GPU_SCRUB_LATCH.try_with(|l| l.borrow().1.clone()).ok().flatten().unwrap_or_default();
    Err(format!("{NAME_N3_GPU_SCRUB_FAIL}: {n} failed, first: {detail}"))
}

/// Record verified Mode T `rho_n3` for `(layer, site)` (without explicit `nd`; consumers
/// recover `nd` from `LayerStmt` or `rho.len() - N3_RANGE_NS`).
pub fn note_verified_rho_site(layer: u32, site: N3LayerSite, rho: Vec<E>) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.rho_map.insert((layer, site), (rho, None));
        st.rho_taken.remove(&(layer, site));
    });
}

/// Record verified Mode T `rho_n3` for `(layer, site)` along with explicit `nd = log2(d_model)`.
pub fn note_verified_rho_site_with_nd(layer: u32, site: N3LayerSite, rho: Vec<E>, nd: usize) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.rho_map.insert((layer, site), (rho, Some(nd)));
        st.rho_taken.remove(&(layer, site));
    });
}

/// Take and consume verified Mode T `rho_n3` (plus optional `nd`) for `(layer, site)`.
pub fn take_verified_rho_site_with_nd(layer: u32, site: N3LayerSite) -> Option<(Vec<E>, Option<usize>)> {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let out = st.rho_map.remove(&(layer, site));
        if out.is_some() {
            st.rho_taken.insert((layer, site));
        }
        out
    })
}

/// Take and consume verified Mode T `rho_n3` for `(layer, site)`.
pub fn take_verified_rho_site(layer: u32, site: N3LayerSite) -> Option<Vec<E>> {
    take_verified_rho_site_with_nd(layer, site).map(|(rho, _)| rho)
}

/// Peek verified Mode T `rho_n3` for `(layer, site)` without consuming it.
pub fn peek_verified_rho_site(layer: u32, site: N3LayerSite) -> Option<Vec<E>> {
    STATE.with(|s| s.borrow().rho_map.get(&(layer, site)).map(|(r, _)| r.clone()))
}

/// Whether verified Mode T `rho_n3` is currently staged for `(layer, site)`.
pub fn has_verified_rho_site(layer: u32, site: N3LayerSite) -> bool {
    STATE.with(|s| s.borrow().rho_map.contains_key(&(layer, site)))
}

/// Record verified Mode T `rho_n3` for layer `layer` (`N3LayerSite::X3`, `0xF6` backward compat).
pub fn note_verified_rho(layer: u32, rho: Vec<E>, nd: usize) {
    note_verified_rho_site_with_nd(layer, N3LayerSite::X3, rho, nd);
}

/// Take verified Mode T `rho_n3` for `(layer, N3LayerSite::X3)` (`0xF6` backward compat).
pub fn take_verified_rho(layer: u32) -> Option<Vec<E>> {
    take_verified_rho_site(layer, N3LayerSite::X3)
}

/// Peek verified Mode T `rho_n3` for `(layer, N3LayerSite::X3)` (`0xF6` backward compat).
pub fn peek_verified_rho(layer: u32) -> Option<Vec<E>> {
    peek_verified_rho_site(layer, N3LayerSite::X3)
}

/// Whether verified Mode T `rho_n3` is staged for `(layer, N3LayerSite::X3)` (`0xF6` backward compat).
pub fn has_verified_rho(layer: u32) -> bool {
    has_verified_rho_site(layer, N3LayerSite::X3)
}

/// Take the masked [`LeafInput`] handed over by `take_range_leaves(layer, ...)` along with the
/// 15 verifier-derived `kappa_lambda` elements and whether its 15 range duties were already
/// discharged into the active ledger.
pub fn take_stashed_leaf_with_kappa(layer: u32) -> Result<(LeafInput, Vec<E>, bool), String> {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let entry = st
            .leaves
            .take()
            .ok_or_else(|| format!("NAME_N3_IFACE_LEAVES: missing range leaves for layer {layer}"))?;
        if entry.layer != layer {
            return Err(format!(
                "NAME_N3_IFACE_LAYER: stashed leaves for layer {} != {layer}",
                entry.layer
            ));
        }
        Ok((entry.leaf, entry.verified_kappa, entry.discharged_in_ledger))
    })
}

/// Take the masked [`LeafInput`] handed over by `take_range_leaves(layer, ...)` along with whether
/// its 15 range duties were already discharged into the active ledger.
pub fn take_stashed_leaf(layer: u32) -> Result<(LeafInput, bool), String> {
    let (leaf, _kappas, discharged) = take_stashed_leaf_with_kappa(layer)?;
    Ok((leaf, discharged))
}

/// Peek whether `take_range_leaves` has stashed masked leaves for `layer`.
pub(crate) fn has_stashed_leaf(layer: u32) -> bool {
    STATE.with(|s| s.borrow().leaves.as_ref().is_some_and(|e| e.layer == layer))
}

#[cfg(test)]
pub mod test_double {
    use super::{N3_RANGE_TREES, STATE};

    /// Install synthetic range widths and zeta-free leaf values for unit tests.
    pub fn install_range(widths: [u32; N3_RANGE_TREES], leaves: Vec<Vec<u64>>) {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.td_widths = Some(widths);
            st.td_leaves = Some(leaves);
        });
    }

    /// Read installed synthetic leaf tables (unit test inspection).
    pub fn peek_leaves() -> Option<Vec<Vec<u64>>> {
        STATE.with(|s| s.borrow().td_leaves.clone())
    }

    /// Install synthetic `rho_n3` coordinates (23 ext3 words, Track A order) with `nd` for unit tests.
    pub fn install_rho(rho: Vec<[u64; 3]>, nd: usize) {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.td_rho = Some(rho);
            st.td_nd = Some(nd);
        });
    }

    /// Clear any installed test double state.
    pub fn clear() {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.td_widths = None;
            st.td_leaves = None;
            st.td_rho = None;
            st.td_nd = None;
            st.leaves = None;
            st.rho_map.clear();
            st.rho_taken.clear();
        });
    }
}
