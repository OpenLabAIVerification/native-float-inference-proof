use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::fasr_next::c2p::pcs::ORACLE_CAST_Y;
use crate::fasr_next::c2p_verify as cv;
use crate::fasr_next::cast_exact::{
    LayerStmt, C2P_CAST_Y, N3_Y_RHO_X2_OFFSET_V7, N3_Y_RHO_X3_OFFSET_V7,
};
use crate::fasr_next::n3_iface::{N3LayerSite, N3_RANGE_NS, N3_Y_RHO_LOG, N3_Y_RHO_OFFSET};
use crate::fasr_next::n3_slot0::mode_t::{self, LeafInput, N3FinalProof, N3ModeTOut, N3ModeTStmt};
use crate::fasr_next::n3_slot0::mode_t_v2::{
    self, N3ModeTV2Out, N3ModeTV2Stmt, N3X0Cert, N3X0Out, N3X0Stmt,
};
use crate::skel::v4v::n3_oend_c1b::{self, N3Layer15Layout};

/// Start of the `2,048 << 3 = 16,384`-cell ZK padding region on Oracle 2 (`log_n = 21`, `pad_coeffs_e(2) = 2,048`,
/// `log_m = 3`): `2^21 - (2,048 << 3) = 2,080,768` (Catch #2: strictly above the `0xF7` 2-sink Oracle-2
/// total `2,044,416`).
pub const ORACLE2_PAD_START: u64 = (1u64 << 21) - (2_048u64 << 3);
const _: () = assert!(ORACLE2_PAD_START == 2_080_768);
use crate::transcript::Transcript;

use super::full::{c2p_main, c2p_y_cells, sync_c, sync_t, why, with_layer};

/// Fail-closed named refusal while the 16-round `<Y_rho, G_tab>` masked inner-product reduction
/// for `SinkG` is unwired (held fail-closed in T39 until T39b wires the real inner product;
/// NEVER accepts a cell-0-only placeholder).
pub const NAME_SINK_G_UNWIRED: &str = "n3_mode_t: SinkG inner-product reduction not wired";

/// Named refusal when Track B's `Y_rho` layout and Track A's `N3_Y_RHO_OFFSET` disagree or the sink
/// is not live on the layer-15 statement (`W0B-3` runtime tie).
pub const NAME_N3_Y_RHO_OFFSET: &str = "n3_mode_t: Y_rho offset or sink layout differs from Track A";

/// Named refusal when exact `0xF6` runs without an active `v4port` and installed `v4drv`
/// (prevents bypassing `bind_oend`, `layer_lin_claims`, `end_checks`, and `finish_duties`
/// when `SEL` is unset).
pub const NAME_N3_V4DRV_REQUIRED: &str =
    "n3_mode_t: exact 0xF6 requires active v4port and installed v4drv";

/// Verifier-derived layer `L - 1` context from `layer_map` (`W0B-3`, `W0B-4`) for live `0xF6`
/// Mode T verification on wire layer 0.
///
/// Threading invariant: model verification is single-threaded per proof on the calling thread;
/// `verify_model_sound_views` clears this thread-local on entry AND via an RAII drop guard on
/// every exit/unwind path so no stale root survives across proofs on reused threads.
#[derive(Clone, Debug)]
pub struct Layer15Context {
    pub stmt: u8,
    pub layer: u16,
    pub n_layers: u16,
    /// `C2P_MAIN(L - 1)` commitment root (`W0B-4`; never `w_unemb_c.root`).
    pub main_root: [u8; 32],
    pub log_n: u32,
    pub data_end: u64,
    pub cast_y_used: u64,
    pub ns: u32,
}

thread_local! {
    static LAYER_CTXS: RefCell<BTreeMap<u16, Layer15Context>> = const { RefCell::new(BTreeMap::new()) };
    static LAST_N3_REFUSAL: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Record the most recent Mode T / `0xF6` refusal name on this thread (also forwards to
/// `v4port::named` when `v4port` is active so both `v4drv::refusal()` and `take_last_refusal()`
/// observe the exact refusal name even when `SEL` / `v4drv` is unset).
pub fn record_refusal(what: &str) {
    LAST_N3_REFUSAL.with(|slot| *slot.borrow_mut() = Some(what.to_string()));
    let _ = crate::skel::v4port::named::<()>(what);
}

pub fn clear_last_refusal() {
    LAST_N3_REFUSAL.with(|slot| *slot.borrow_mut() = None);
}

pub fn take_last_refusal() -> Option<String> {
    LAST_N3_REFUSAL.with(|slot| slot.borrow_mut().take())
}

/// Clear all per-layer Mode T contexts (called at model verifier entry and exit).
pub fn reset_layer15_context() {
    LAYER_CTXS.with(|c| c.borrow_mut().clear());
}

/// Record the verifier-derived Mode T context for `ctx.layer` (all layers at `0xF7`, layer `L - 1` at `0xF6`).
pub fn note_layer_context(ctx: Layer15Context) {
    LAYER_CTXS.with(|c| {
        c.borrow_mut().insert(ctx.layer, ctx);
    });
}

/// Record the verifier-derived layer `L - 1` context (backward-compatible alias for [`note_layer_context`]).
pub fn note_layer15_context(ctx: Layer15Context) {
    note_layer_context(ctx);
}

pub fn note_layer_main_root(stmt: u8, layer: u16, n_layers: u16, root: [u8; 32]) {
    LAYER_CTXS.with(|c| {
        let mut g = c.borrow_mut();
        if let Some(ctx) = g.get_mut(&layer) {
            ctx.main_root = root;
            return;
        }
        g.insert(
            layer,
            Layer15Context {
                stmt,
                layer,
                n_layers,
                main_root: root,
                log_n: crate::skel::mask_slot::MAIN15_LOG_N_RECORD,
                data_end: crate::skel::mask_slot::MAIN15_DATA_END_RECORD,
                cast_y_used: mode_t::N3_CAST_Y_EXISTING_CELLS,
                ns: N3_RANGE_NS,
            },
        );
    });
}

/// Backward-compatible alias for [`note_layer_main_root`].
pub fn note_layer15_main_root(stmt: u8, layer: u16, n_layers: u16, root: [u8; 32]) {
    note_layer_main_root(stmt, layer, n_layers, root);
}

pub fn layer_context(layer: u16) -> Option<Layer15Context> {
    LAYER_CTXS.with(|c| c.borrow().get(&layer).cloned())
}

pub fn layer_main_root(layer: u16) -> Option<[u8; 32]> {
    LAYER_CTXS.with(|c| c.borrow().get(&layer).map(|x| x.main_root))
}

pub fn layer15_context() -> Option<Layer15Context> {
    LAYER_CTXS.with(|c| c.borrow().values().next_back().cloned())
}

pub fn layer15_main_root() -> Option<[u8; 32]> {
    layer15_context().map(|x| x.main_root)
}

/// Build the default `W0B-3` `ORACLE_CAST_Y` linear term for `Y_rho` at aligned offset
/// `N3_Y_RHO_OFFSET = 26 << 16` (`1,703,936`, `log_size = 16`).
pub fn w0b3_y_rho_term(point: Vec<cv::gf::E>, coef: cv::gf::E) -> Result<cv::verify::LinTerm, String> {
    if point.len() != N3_Y_RHO_LOG as usize {
        return Err(format!(
            "W0B-3: Y_rho point len {} != {N3_Y_RHO_LOG}",
            point.len()
        ));
    }
    Ok(cv::verify::LinTerm {
        oracle: ORACLE_CAST_Y,
        offset: N3_Y_RHO_OFFSET,
        log_size: N3_Y_RHO_LOG,
        point,
        coef,
    })
}

/// `W0B-3` end checks of the cast-`Y` commitment at `0xF6` (single sink at `N3_Y_RHO_OFFSET`).
pub fn check_y_rho_end(cast_y_used: u64, total: u64) -> Result<(), String> {
    if cast_y_used > N3_Y_RHO_OFFSET {
        return Err(format!(
            "{NAME_N3_Y_RHO_OFFSET}: W0B-3 cast-Y cells before Y_rho {cast_y_used} > N3_Y_RHO_OFFSET {N3_Y_RHO_OFFSET}"
        ));
    }
    if total != N3_Y_RHO_OFFSET + mode_t::N3_Y_RHO_CELLS || total > ORACLE2_PAD_START {
        return Err(format!(
            "{NAME_N3_Y_RHO_OFFSET}: W0B-3 cast-Y commitment ends at {total}, want {} <= ORACLE2_PAD_START ({ORACLE2_PAD_START})",
            N3_Y_RHO_OFFSET + mode_t::N3_Y_RHO_CELLS
        ));
    }
    Ok(())
}

/// Statement-aware Oracle-2 cast-`Y` end check (Catch #2):
/// - at `0xF6`: delegates to [`check_y_rho_end`];
/// - at `0xF7` (`is_v7zk`): `cast_y_used <= N3_Y_RHO_X2_OFFSET_V7` (`24 << 16`) and
///   `N3_Y_RHO_X3_OFFSET_V7 + N3_Y_RHO_CELLS <= total <= ORACLE2_PAD_START` (`2,080,768`).
pub fn check_y_rho_end_at(stmt: u8, cast_y_used: u64, total: u64) -> Result<(), String> {
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return check_y_rho_end(cast_y_used, total);
    }
    if cast_y_used > N3_Y_RHO_X2_OFFSET_V7 {
        return Err(format!(
            "{NAME_N3_Y_RHO_OFFSET}: 0xF7 cast-Y cells before Y_rho_X2 {cast_y_used} > {N3_Y_RHO_X2_OFFSET_V7}"
        ));
    }
    let min_end = N3_Y_RHO_X3_OFFSET_V7 + mode_t::N3_Y_RHO_CELLS;
    if total < min_end || total > ORACLE2_PAD_START {
        return Err(format!(
            "{NAME_N3_Y_RHO_OFFSET}: 0xF7 cast-Y commitment ends at {total}, want in [{min_end}, {ORACLE2_PAD_START}]"
        ));
    }
    Ok(())
}

/// [`layout_from_layer_stmt`] on an optional statement: `None` (the verifier could not build the
/// layer statement) refuses by [`NAME_N3_Y_RHO_OFFSET`] with the layer number.
pub fn layout_from_optional_stmt(
    st: Option<&LayerStmt>,
    layer: u16,
    ns: u32,
    y_rho_term: Option<cv::verify::LinTerm>,
) -> Result<(N3Layer15Layout, u64), String> {
    let st = st.ok_or_else(|| format!("{NAME_N3_Y_RHO_OFFSET}: no layer statement for layer {layer}"))?;
    layout_from_layer_stmt(st, ns, y_rho_term)
}

/// Derive [`N3Layer15Layout`] directly from the verifier's own [`LayerStmt`] (`c2p_main` and
/// the cast-`Y` layout), enforcing `W0B-3` (`0xF6`: `26 << 16`; `0xF7`: `X2 = 24 << 16`,
/// `X3 = 27 << 16`, `total <= ORACLE2_PAD_START = 2,080,768`).
pub fn layout_from_layer_stmt(
    st: &LayerStmt,
    ns: u32,
    y_rho_term: Option<cv::verify::LinTerm>,
) -> Result<(N3Layer15Layout, u64), String> {
    let (map, log_n, _) = c2p_main(st);
    let data_end = map.main.cells;
    let k = <crate::goldilocks::Ext as crate::fasr_next::field::ChallengeField>::DEGREE;
    if zkml_verifier::fasr_next::is_v7zk(st.version) {
        let off_x2 = st
            .c2p_y_rho_offset_site(k, N3LayerSite::X2)
            .ok_or_else(|| format!("{NAME_N3_Y_RHO_OFFSET}: 0xF7 X2 sink not live on layer {}", st.layer))?;
        let off_x3 = st
            .c2p_y_rho_offset_site(k, N3LayerSite::X3)
            .ok_or_else(|| format!("{NAME_N3_Y_RHO_OFFSET}: 0xF7 X3 sink not live on layer {}", st.layer))?;
        if off_x2 != N3_Y_RHO_X2_OFFSET_V7 || off_x3 != N3_Y_RHO_X3_OFFSET_V7 {
            return Err(format!(
                "{NAME_N3_Y_RHO_OFFSET}: 0xF7 Y_rho offsets ({off_x2}, {off_x3}) != ({N3_Y_RHO_X2_OFFSET_V7}, {N3_Y_RHO_X3_OFFSET_V7})"
            ));
        }
    } else {
        let rho_off = st
            .c2p_y_rho_offset(k)
            .ok_or_else(|| format!("{NAME_N3_Y_RHO_OFFSET}: N3 sink not live on this layer statement"))?;
        if rho_off != N3_Y_RHO_OFFSET {
            return Err(format!(
                "{NAME_N3_Y_RHO_OFFSET}: Track B Y_rho offset {rho_off} != N3_Y_RHO_OFFSET {N3_Y_RHO_OFFSET}"
            ));
        }
    }
    let cast_y_used = st
        .c2p_y_cells_before_rho(k)
        .ok_or_else(|| format!("{NAME_N3_Y_RHO_OFFSET}: N3 sink not live on this layer statement"))?;
    let total = c2p_y_cells(st, C2P_CAST_Y);
    check_y_rho_end_at(st.version, cast_y_used, total)?;
    Ok((
        N3Layer15Layout {
            stmt: st.version,
            log_n,
            data_end,
            ns,
            y_rho_term,
        },
        cast_y_used,
    ))
}

/// Layer `L - 1` Mode T verifier hook on the selected layer's live chain `C_l`.
/// Syncs `C_l` with `t`, runs [`mode_t::verify_layer15_n3_final`] directly on `lv.chain()` (inert
/// with 0 transcript events at `0x04`, `0xF4`, `0xF5`, and layers `< L - 1`; refuses clear leaf
/// claims at `0xF6`, absorbs `T_STMT || st.digest()` before `T_TAU`, and records sealed P2-E
/// `p7_note_n3(to_n3_out(..))`), and syncs `t` back from `C_l`.
pub fn v_n3_mode_t(
    n3_st: &N3ModeTStmt,
    leaf: &LeafInput,
    cert: Option<&N3FinalProof>,
    t: &mut Transcript,
) -> Option<Option<N3ModeTOut>> {
    with_layer(t, |lv, _rec, st, t| {
        let l = usize::from(st.layer);
        if l != usize::from(n3_st.layer) {
            why(Some(l), crate::fasr_next::n3_slot0::N3Name::ModeTLayer.name());
            return None;
        }
        if !mode_t::n3_final_required_at(n3_st.byte, l, usize::from(n3_st.n_layers)) {
            if let Err(e) = mode_t::check_n3_final_presence(
                n3_st.byte,
                l,
                usize::from(n3_st.n_layers),
                cert.is_some(),
            ) {
                why(Some(l), e.name());
                return None;
            }
            return Some(None);
        }
        sync_c(lv.chain(), t);
        let mut ch = lv.chain();
        let out = match mode_t::verify_layer15_n3_final(n3_st, leaf, cert, &mut ch) {
            Ok(out) => out,
            Err(e) => {
                why(Some(l), e.name());
                let _ = crate::skel::v4port::named::<()>(e.name());
                return None;
            }
        };
        sync_t(t, &lv.chain().digest());
        Some(out)
    })
}

/// P1-2 live caller (`design 3.4`): verifies layer `L - 1` Mode T at exact `0xF6`, enforces
/// pre-head HN6 invariants (`check_hn6_pre_head`), records sealed P2-E `p7_note_n3`, and stashes
/// the verified [`N3ModeTOut`] in [`n3_oend_c1b`] with runtime `(log_n, data_end, ns)` for
/// `O_l(15)` sink + `O_end` discharge. Strictly inert (`Ok(None)`) at `0x04`, `0xF4`, `0xF5`, and
/// every layer `< L - 1` (refuses unexpected `Some(cert)` with `ModeTPresence`).
pub fn verify_live(
    n3_st: &N3ModeTStmt,
    leaf: &LeafInput,
    cert: Option<&N3FinalProof>,
    layout: N3Layer15Layout,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
    t: &mut Transcript,
) -> Option<Option<N3ModeTOut>> {
    if let Err(e) = mode_t::check_hn6_pre_head(
        n3_st.byte,
        n3_st.head_norm_listed,
        has_rowscale_cert,
        has_x_final_batch,
    ) {
        why(Some(usize::from(n3_st.layer)), e.name());
        let _ = crate::skel::v4port::named::<()>(e.name());
        return None;
    }
    let out_opt = v_n3_mode_t(n3_st, leaf, cert, t)?;
    if let Some(ref out) = out_opt {
        if let Err(e) = n3_oend_c1b::note_layer15_out(layout, out.clone(), leaf.clone()) {
            why(Some(usize::from(n3_st.layer)), &e.why);
            let _ = crate::skel::v4port::named::<()>(&e.why);
            return None;
        }
    }
    Some(out_opt)
}

pub fn verify_live_group(
    n3_st: &N3ModeTStmt,
    cert: Option<&N3FinalProof>,
    layout: N3Layer15Layout,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
    t: &mut Transcript,
) -> Option<Option<N3ModeTOut>> {
    let refuse = |l: usize, m: &str| {
        why(Some(l), m);
        crate::skel::v4port::named::<Option<N3ModeTOut>>(m)
    };
    if let Err(e) = mode_t::check_hn6_pre_head(n3_st.byte, n3_st.head_norm_listed, has_rowscale_cert, has_x_final_batch) {
        return refuse(usize::from(n3_st.layer), e.name());
    }
    with_layer(t, |lv, _rec, st, t| {
        let l = usize::from(st.layer);
        if l != usize::from(n3_st.layer) {
            why(Some(l), crate::fasr_next::n3_slot0::N3Name::ModeTLayer.name());
            return None;
        }
        if !mode_t::n3_final_required_at(n3_st.byte, l, usize::from(n3_st.n_layers)) {
            if let Err(e) = mode_t::check_n3_final_presence(n3_st.byte, l, usize::from(n3_st.n_layers), cert.is_some()) {
                why(Some(l), e.name());
                return None;
            }
            return Some(None);
        }
        let g = match lv.take_gn3_leaf() {
            Ok(g) => g,
            Err((_, w)) => return refuse(l, &w),
        };
        sync_c(lv.chain(), t);
        let mut ch = lv.chain();
        let out = match mode_t::verify_layer15_n3_final_group(n3_st, &g, cert, &mut ch) {
            Ok(Some(out)) => out,
            Ok(None) => return refuse(l, crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name()),
            Err(e) => return refuse(l, e.name()),
        };
        sync_t(t, &lv.chain().digest());
        if let Err(e) = n3_oend_c1b::note_layer15_out_group(layout, out.clone(), g)
            .and_then(|()| n3_oend_c1b::discharge_group_ranges(&crate::fasr_next::n3_iface::N3_RANGE_WIDTHS_PROD))
        {
            return refuse(l, &e.why);
        }
        Some(Some(out))
    })
}

/// Standalone live Mode T caller on an explicit [`FsChain`] (shares the exact same
/// `check_hn6_pre_head` -> `verify_layer15_n3_final` (P2-E `p7_note_n3`) -> `n3_oend_c1b::note_layer15_out`
/// pipeline as [`verify_live`]).
pub fn verify_live_on<F: crate::fasr_next::fs::FsChain>(
    n3_st: &N3ModeTStmt,
    leaf: &LeafInput,
    cert: Option<&N3FinalProof>,
    layout: N3Layer15Layout,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
    tr: &mut F,
) -> Result<Option<N3ModeTOut>, crate::fasr_next::head_masked::Refusal> {
    mode_t::check_hn6_pre_head(
        n3_st.byte,
        n3_st.head_norm_listed,
        has_rowscale_cert,
        has_x_final_batch,
    )?;
    let out_opt = mode_t::verify_layer15_n3_final(n3_st, leaf, cert, tr)?;
    if let Some(ref out) = out_opt {
        n3_oend_c1b::note_layer15_out(layout, out.clone(), leaf.clone())
            .map_err(|_| crate::fasr_next::head_masked::Refusal::N3(crate::fasr_next::n3_slot0::N3Name::ModeTMask))?;
    }
    Ok(out_opt)
}

/// Site-aware live `0xF7` Mode T v2 caller (`X3` or `X2` on any layer `0..L`):
/// enforces pre-head HN6 invariants, takes the one-shot verified RP `G_N3` `WitLeafSink::Column`
/// `(offset, width)` certificate from `LayerV::take_gn3_col_cert_site(site)`, verifies
/// [`mode_t_v2::verify_layer_n3_v2_site`] on `lv.chain()`, notes the `111`-claim / `85`-range
/// output in [`n3_oend_c1b`], and discharges all `85` range duties for `(layer, site)`.
pub fn verify_live_v2_site(
    n3_st: &N3ModeTV2Stmt,
    site: N3LayerSite,
    cert: Option<&N3FinalProof>,
    layout: N3Layer15Layout,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
    t: &mut Transcript,
) -> Option<Option<N3ModeTV2Out>> {
    let refuse = |l: usize, m: &str| {
        why(Some(l), m);
        crate::skel::v4port::named::<Option<N3ModeTV2Out>>(m)
    };
    if let Err(e) = mode_t::check_hn6_pre_head(
        n3_st.byte,
        n3_st.head_norm_listed,
        has_rowscale_cert,
        has_x_final_batch,
    ) {
        return refuse(usize::from(n3_st.layer), e.name());
    }
    with_layer(t, |lv, _rec, st, t| {
        let l = usize::from(st.layer);
        if l != usize::from(n3_st.layer) {
            why(Some(l), crate::fasr_next::n3_slot0::N3Name::ModeTLayer.name());
            return None;
        }
        let req = match site {
            N3LayerSite::X3 => mode_t::n3_final_required_at(n3_st.byte, l, usize::from(n3_st.n_layers)),
            N3LayerSite::X2 => mode_t::n3_x2_required_at(n3_st.byte, l, usize::from(n3_st.n_layers)),
        };
        if !req {
            let chk = match site {
                N3LayerSite::X3 => mode_t::check_n3_final_presence(n3_st.byte, l, usize::from(n3_st.n_layers), cert.is_some()),
                N3LayerSite::X2 => mode_t::check_n3_x2_presence(n3_st.byte, l, usize::from(n3_st.n_layers), cert.is_some()),
            };
            if let Err(e) = chk {
                why(Some(l), e.name());
                return None;
            }
            return Some(None);
        }
        let col_cert = match lv.take_gn3_col_cert_site(site) {
            Ok(c) => c,
            Err((_, w)) => return refuse(l, &w),
        };
        sync_c(lv.chain(), t);
        let mut ch = lv.chain();
        let out = match mode_t_v2::verify_layer_n3_v2_site(n3_st, site, cert, &mut ch) {
            Ok(Some(out)) => out,
            Ok(None) => return refuse(l, crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name()),
            Err(e) => return refuse(l, e.name()),
        };
        sync_t(t, &lv.chain().digest());
        if let Err(e) = n3_oend_c1b::note_layer_out_v2_site(site, layout, out.clone(), col_cert.clone())
            .and_then(|()| n3_oend_c1b::discharge_col_ranges_v2_site(l as u32, site, &col_cert))
        {
            return refuse(l, &e.why);
        }
        Some(Some(out))
    })
}

/// Live `0xF7` Mode T v2 pair verifier (`N3LayerSite::X3` FIRST, then `N3LayerSite::X2` SECOND)
/// inside a single `sync_c(C_l, t) -> X3 -> X2 -> sync_t(t, C_l)` bracket matching the prover's
/// `p_n3_mode_t_v2_layer` + `Ev::N3V2Layer`.
#[allow(clippy::too_many_arguments)]
pub fn verify_live_v2_pair(
    st_x3: &N3ModeTV2Stmt,
    cert_x3: Option<&N3FinalProof>,
    st_x2: &N3ModeTV2Stmt,
    cert_x2: Option<&N3FinalProof>,
    layout: N3Layer15Layout,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
    t: &mut Transcript,
) -> Option<(N3ModeTV2Out, N3ModeTV2Out)> {
    let refuse = |l: usize, m: &str| {
        why(Some(l), m);
        crate::skel::v4port::named::<(N3ModeTV2Out, N3ModeTV2Out)>(m)
    };
    for st_site in [st_x3, st_x2] {
        if let Err(e) = mode_t::check_hn6_pre_head(
            st_site.byte,
            st_site.head_norm_listed,
            has_rowscale_cert,
            has_x_final_batch,
        ) {
            return refuse(usize::from(st_site.layer), e.name());
        }
    }
    with_layer(t, |lv, _rec, st, t| {
        let l = usize::from(st.layer);
        if l != usize::from(st_x3.layer) || l != usize::from(st_x2.layer) {
            why(Some(l), crate::fasr_next::n3_slot0::N3Name::ModeTLayer.name());
            return None;
        }
        let col_x3 = match lv.take_gn3_col_cert_site(N3LayerSite::X3) {
            Ok(c) => c,
            Err((_, w)) => return refuse(l, &w),
        };
        let col_x2 = match lv.take_gn3_col_cert_site(N3LayerSite::X2) {
            Ok(c) => c,
            Err((_, w)) => return refuse(l, &w),
        };
        sync_c(lv.chain(), t);
        let out_x3 = {
            let mut ch = lv.chain();
            match mode_t_v2::verify_layer_n3_v2_site(st_x3, N3LayerSite::X3, cert_x3, &mut ch) {
                Ok(Some(out)) => out,
                Ok(None) => return refuse(l, crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name()),
                Err(e) => return refuse(l, e.name()),
            }
        };
        let out_x2 = {
            let mut ch = lv.chain();
            match mode_t_v2::verify_layer_n3_v2_site(st_x2, N3LayerSite::X2, cert_x2, &mut ch) {
                Ok(Some(out)) => out,
                Ok(None) => return refuse(l, crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name()),
                Err(e) => return refuse(l, e.name()),
            }
        };
        sync_t(t, &lv.chain().digest());
        for (site, out, col_cert) in [
            (N3LayerSite::X3, &out_x3, &col_x3),
            (N3LayerSite::X2, &out_x2, &col_x2),
        ] {
            if let Err(e) = n3_oend_c1b::note_layer_out_v2_site(site, layout.clone(), out.clone(), col_cert.clone())
                .and_then(|()| n3_oend_c1b::discharge_col_ranges_v2_site(l as u32, site, col_cert))
            {
                return refuse(l, &e.why);
            }
        }
        Some((out_x3, out_x2))
    })
}

/// Live `0xF7` Mode T v2 caller (`N3LayerSite::X3`, delegates to [`verify_live_v2_site`]).
pub fn verify_live_v2(
    n3_st: &N3ModeTV2Stmt,
    cert: Option<&N3FinalProof>,
    layout: N3Layer15Layout,
    has_rowscale_cert: bool,
    has_x_final_batch: bool,
    t: &mut Transcript,
) -> Option<Option<N3ModeTV2Out>> {
    verify_live_v2_site(n3_st, N3LayerSite::X3, cert, layout, has_rowscale_cert, has_x_final_batch, t)
}

/// Live model-level `0xF7` direct Oracle-6 `x0(gather)` Mode T v2 verifier hook on `t` (`TView`):
/// verifies [`mode_t_v2::verify_model_n3_x0`] and stashes the verified [`N3X0Out`] in
/// [`n3_oend_c1b::note_x0_out`] for `bind_oend` + `check_all` + `classa_p7_c1b::check_gather_x0`.
/// Strictly inert off `0xF7` (refusing unexpected `Some(cert)` with `ModeTPresence`).
pub fn verify_live_x0(
    x0_st: &N3X0Stmt,
    cert: Option<&N3X0Cert>,
    t: &mut Transcript,
) -> Option<Option<N3X0Out>> {
    let mut tv = crate::fasr_next::tview::TView::new(t);
    let out_opt = match mode_t_v2::verify_model_n3_x0(x0_st, cert, &mut tv) {
        Ok(o) => o,
        Err(e) => {
            record_refusal(e.name());
            return None;
        }
    };
    if let Some(ref out) = out_opt {
        if let Err(e) = n3_oend_c1b::note_x0_out(out.clone()) {
            record_refusal(&e.why);
            return None;
        }
    }
    Some(out_opt)
}

/// Live Mode T statement gate (`0xF6` and `0xF7`; inert at all other 254 bytes).
pub fn verify_live_hook(stmt: u8) -> bool {
    n3_oend_c1b::mode_t_live(stmt)
}
