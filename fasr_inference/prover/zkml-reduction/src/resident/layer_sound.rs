use crate::bf16::Bf16;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::lookup::Table;
use crate::matmul::EvalClaim;
use crate::resident::mlp::sound::{self as mlp, MlpHalfDims, MlpHalfProof};
use crate::resident::reduce as reduce;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Log2 dims of a layer.
#[derive(Clone, Copy, Debug)]
pub struct LayerDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

impl LayerDims {
    /// `pub` for the crate split: the prover half in `zkml-proto` calls it too.
    pub fn mlp(&self) -> MlpHalfDims {
        MlpHalfDims {
            n_s_vars: self.n_s_vars,
            n_model_vars: self.n_model_vars,
            n_ff_vars: self.n_ff_vars,
        }
    }
}

pub struct LayerMlpProof {
    /// `x3 = bf16(x2 + M_c)` rounding reveal.
    pub x3_cast: reduce::CastReduceProof<Bf16>,
    /// The revealed `M_c(r)` that splits the residual claim.
    pub m_at: E,
    /// **The §2.2 escape hatch's reveal.** `M_c = bf16(M)`, the renormalisation
    /// of the MLP block output before the residual. Reduces the split's `M_c`
    /// claim to a claim on the WIDE `M` the MLP half proves.
    pub out_cast: reduce::CastReduceProof<Bf16>,

    pub out_frac: u32,
    pub mlp: MlpHalfProof,
    pub x2_batch: reduce::BatchClaimsProof,
    pub reveal_bytes: usize,
}

/// Verifier for [`prove_layer_mlp_part`].
///
/// `silu_out` is the PUBLIC pointwise SiLU spec, threaded straight down to
/// [`mlp::verify_mlp_half_sound`]; `table` is prover-supplied and this is what
/// binds it. See [`crate::resident::mlp::sound::silu_spec_of`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_mlp_part(
    pcs: &LigeroPcs,
    w_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment),
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &LayerMlpProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<EvalClaim<E>> {
    verify_layer_mlp_part_general(
        pcs,
        &mlp::MlpWeightCommitments::Committed(w_c.0, w_c.1, w_c.2),
        mlp_rf,
        table,
        xc_frac,
        x3_frac,
        dims,
        x3_claim,
        &mlp::MlpFwdExtras::default(),
        t,
        proof,
        silu_out,
    )
    .map(|c| c.0)
}

/// `S4-01` (S4_WA): at exact `0xF6`, split the staged `RLD23` `X3` receiver of this layer into its `x2_batch` and
/// `X7` branches (`m_at` carries `m_{X3,m_c}`). Inert off `0xF6` and when no receiver is staged; a refusal is
/// kept by name in the driver.
fn s4_hook_x3(m_at: E) -> Option<()> {
    let sv = active_mode_t_stmt_byte();
    if !zkml_verifier::fasr_next::is_v6zk(sv) {
        return Some(());
    }
    let layer = match crate::fasr_next::rld::s4_layer_or_refuse(sv, crate::skel::v4port::current_layer(), "X3 split hook") {
        Ok(l) => l,
        Err(e) => return crate::skel::v4port::named::<()>(&e.to_string()),
    };
    let Some(layer) = layer else { return Some(()) };
    match crate::fasr_next::rld::s4_split_staged_x3(sv, layer, m_at) {
        Ok(()) => Some(()),
        Err(e) => crate::skel::v4port::named::<()>(&e.to_string()),
    }
}

/// `S4-05` (S4_WA): at exact `0xF6`, stage the `HeadXHand` as the layer 15 `HeadXToL15X7` receiver (read once
/// from `Q_HEAD_X_L15` by the layer 15 `X7` BF16 IP DS). The layer is the sink layer, or 15 when a hand is
/// given and the sink holds none. Inert off `0xF6`.
fn s4_stage_head_x(
    head_x: Option<&crate::skel::v4v::head_p4_c1b::HeadXHand>,
    x3_claim: &EvalClaim<E>,
) -> Result<(), String> {
    let sv = active_mode_t_stmt_byte();
    if !zkml_verifier::fasr_next::is_v6zk(sv) {
        return Ok(());
    }
    let Some(layer) = crate::skel::v4port::current_layer().or(head_x.map(|_| 15)) else {
        return Ok(());
    };
    let hand = head_x.map(|h| (h.point.as_slice(), h.a_x, h.kappa_x));
    crate::fasr_next::rld::s4_stage_head_x(sv, layer, hand, &x3_claim.point, x3_claim.value).map_err(|e| e.to_string())
}

/// Verifier for [`prove_layer_mlp_part_general`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_mlp_part_general(
    pcs: &LigeroPcs,
    w_c: &mlp::MlpWeightCommitments<'_>,
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &mlp::MlpFwdExtras<'_>,
    t: &mut Transcript,
    proof: &LayerMlpProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<(EvalClaim<E>, mlp::MlpHalfFwdClaims)> {
    // RESIDUE LABEL (twin of `vrf.attn.other` in `resident::attn::sound`): a
    // thread-local marker that partitions the UNKEYED residue only, never summed
    // into `keyed`. The `vrf.mlp.half` nested below is where the LogUp gather and
    // the three projections land.
    let _rg = crate::profile::region("vrf.mlp.other");
    let (ns, nm) = (dims.n_s_vars, dims.n_model_vars);

    let v4 = crate::skel::silu_swap_on();
    let wide_claim = if v4 {
        if !proof.x3_cast.is_skipped() {
            return None;
        }
        crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::X3, 0, x3_claim, ns + nm, t)?
    } else {
        reduce::verify_cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            x3_claim, ns + nm, x3_frac, x3_frac, t, &proof.x3_cast,
        )?
    };
    let (x2_a, m_c_claim) = reduce::verify_split_sum_claim(&wide_claim, proof.m_at, t);
    s4_hook_x3(proof.m_at)?;

    let (out_wide_f, out_target) = mlp::out_cast_fracs(
        proof.out_frac,
        proof.mlp.h_frac as i64 - proof.mlp.h_op_frac as i64
            + if proof.mlp.normed_cast.is_some() {
                proof.mlp.normed_frac as i64 - proof.mlp.normed_op_frac as i64
            } else {
                0
            },
    );
    let m_claim = if v4 {
        if !proof.out_cast.is_skipped() {
            return None;
        }
        crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::MLP_OUT, 0, &m_c_claim, ns + nm, t)?
    } else {
        reduce::verify_cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            &m_c_claim, ns + nm, out_wide_f, out_target, t, &proof.out_cast,
        )?
    };
    let mlp_claims = {
        let _rg = crate::profile::region("vrf.mlp.half");
        mlp::verify_mlp_half_sound_general(
            pcs, w_c, mlp_rf, table, xc_frac, dims.mlp(), &m_claim, extras, t, &proof.mlp, silu_out,
        )?
    };
    let x2 = reduce::verify_batch_claims_at(
        "x2_batch",
        ns + nm, &[x2_a, mlp_claims.x2.clone()], t, &proof.x2_batch,
    )?;
    Some((x2, mlp_claims))
}

pub struct LayerProof {
    pub mlp: LayerMlpProof,
    pub attn: crate::resident::attn::sound::AttnHalfProof,
    /// W1 / Step C: Mode T certificate for `X3` (`0xF6`: layer `L - 1` only; `0xF7`: every layer `0..L`;
    /// `None` and 0 wire bytes at `0x04`, `0xF4`, `0xF5`, and `0xF6` layers `< L - 1`).
    pub n3_final: Option<crate::fasr_next::n3_slot0::mode_t::N3FinalProof>,
    /// Step C (`0xF7` only): Mode T v2 certificate for `X2` (`mlp.normed`) on every layer `0..L`
    /// (`None` and strictly 0 wire bytes at `0xF6` and all earlier statement bytes).
    pub n3_x2: Option<crate::fasr_next::n3_slot0::mode_t::N3FinalProof>,
}

impl LayerProof {
    pub fn reveal_bytes(&self) -> usize {
        self.mlp.reveal_bytes + self.attn.reveal_bytes
    }
}

/// W4: verify `proof.n3_final` for layer `st.layer` on `tr` (`C_15`). Inert at `0x04`, `0xF4`,
/// `0xF5`, and layers `< L - 1` (refuses unexpected `Some` by `ModeTPresence`).
pub fn verify_layer_n3_final_on<F: crate::fasr_next::fs::FsChain>(
    st: &crate::fasr_next::n3_slot0::mode_t::N3ModeTStmt,
    leaf: &crate::fasr_next::n3_slot0::mode_t::LeafInput,
    proof: &LayerProof,
    tr: &mut F,
) -> Result<Option<crate::fasr_next::n3_slot0::mode_t::N3ModeTOut>, crate::fasr_next::head_masked::Refusal> {
    crate::fasr_next::n3_slot0::mode_t::verify_layer15_n3_final(st, leaf, proof.n3_final.as_ref(), tr)
}

/// P1-2 / W4 live layer-15 caller: runs [`verify_layer_n3_final_on`], records sealed P2-E
/// `p7_note_n3` (via `verify_layer15_n3_final`), and stashes the sealed [`N3ModeTOut`] in
/// [`crate::skel::v4v::n3_oend_c1b`] for `O_l(15)` sink and `O_end` discharge. Strictly inert
/// outside exact `0xF6` layer `L - 1`.
pub fn verify_layer_n3_final_live<F: crate::fasr_next::fs::FsChain>(
    st: &crate::fasr_next::n3_slot0::mode_t::N3ModeTStmt,
    leaf: &crate::fasr_next::n3_slot0::mode_t::LeafInput,
    proof: &LayerProof,
    layout: crate::skel::v4v::n3_oend_c1b::N3Layer15Layout,
    tr: &mut F,
) -> Result<Option<crate::fasr_next::n3_slot0::mode_t::N3ModeTOut>, String> {
    let out_opt = verify_layer_n3_final_on(st, leaf, proof, tr).map_err(|e| e.name().to_string())?;
    if let Some(ref out) = out_opt {
        crate::skel::v4v::n3_oend_c1b::note_layer15_out(layout, out.clone(), leaf.clone())
            .map_err(|e| e.why)?;
    }
    Ok(out_opt)
}

fn production_bf16_mode_t_table() -> Result<std::sync::Arc<crate::fasr_next::n3_slot0::mode_t::ModeTTable>, String> {
    use std::sync::{Arc, OnceLock};
    use crate::fasr_next::cast_table::derive as derive_cast_table;
    use crate::fasr_next::n3_slot0::mode_t::{ModeTParams, ModeTTable};
    use zkml_verifier::fasr_next::{CastQuantizer, GRID_PIERRE_BF16, TIE_AWAY, TYPE_BF16, ZERO_Z1};
    static TBL: OnceLock<Result<Arc<ModeTTable>, String>> = OnceLock::new();
    let res = TBL.get_or_init(|| {
        let p = ModeTParams::production();
        let q = CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f: p.inp.f,
            saturable: 0,
        };
        let ct = derive_cast_table(&q)
            .ok_or_else(|| "layer_sound: bf16 f=21 CodeTable derive failed".to_string())?;
        ModeTTable::from_code_table(&p, &ct)
            .map(Arc::new)
            .map_err(|e| format!("layer_sound: ModeTTable::from_code_table: {e:?}"))
    });
    res.as_ref().map(Arc::clone).map_err(Clone::clone)
}

/// H5 live verifier dispatch at exact `0xF6` when wire layer 0 (`layer L - 1`) carries `n3_final`.
/// Reads the verifier's own `layer_map` layout (`data_end`, `log_n`, `W0B-3` `y_rho_term`) and
/// `W0B-4` `C2P_MAIN(L - 1)` root from [`crate::skel::full_n3::layer15_context`], consumes the
/// masked range leaves handed over by [`crate::fasr_next::n3_iface::take_stashed_leaf`], and
/// runs [`verify_layer_n3_final_live`] (or `skel::full_n3::verify_live` when full-layer is active).
fn active_mode_t_stmt_byte() -> u8 {
    let s = crate::skel::stmt_version();
    if s == 2 {
        crate::resident::reduce::masked_port::statement_byte()
    } else {
        s
    }
}

/// Public entry point to [`verify_layer_n3_if_live`] for composed verifier tests (`W3 M2`).
pub fn verify_layer15_n3_live_entry(proof: &LayerProof, t: &mut Transcript) -> Result<(), String> {
    verify_layer_n3_if_live(proof, crate::fasr_next::n3_slot0::mode_t_v2::N3_V2_ATTN_FRAC_MIN, t)
}

/// Site-aware public entry point to [`verify_layer_n3_if_live`] with explicit `dc.attn` frac (`0xF7` `X2` rescaling).
pub fn verify_layer_n3_live_entry(
    proof: &LayerProof,
    attn_frac: u32,
    t: &mut Transcript,
) -> Result<(), String> {
    verify_layer_n3_if_live(proof, attn_frac, t)
}

fn verify_layer_n3_if_live(proof: &LayerProof, attn_frac: u32, t: &mut Transcript) -> Result<(), String> {
    let sv = active_mode_t_stmt_byte();
    if !zkml_verifier::fasr_next::is_v6zk(sv) {
        if proof.n3_final.is_some() || proof.n3_x2.is_some() {
            let why = crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name();
            crate::skel::full_n3::record_refusal(why);
            return Err(why.to_string());
        }
        return Ok(());
    }
    let is_v7 = zkml_verifier::fasr_next::is_v7zk(sv);
    if !is_v7 {
        if proof.n3_x2.is_some() {
            let why = crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name();
            crate::skel::full_n3::record_refusal(why);
            return Err(why.to_string());
        }
        if proof.n3_final.is_none() {
            return Ok(());
        }
    } else if proof.n3_final.is_none() || proof.n3_x2.is_none() {
        let why = crate::fasr_next::n3_slot0::N3Name::ModeTPresence.name();
        crate::skel::full_n3::record_refusal(why);
        return Err(why.to_string());
    }
    if !crate::skel::v4port::active() || !crate::skel::v4drv::installed() {
        let why = crate::skel::full_n3::NAME_N3_V4DRV_REQUIRED;
        crate::skel::full_n3::record_refusal(why);
        return Err(why.to_string());
    }
    let cur_layer = crate::skel::v4port::current_layer();
    let ctx = if is_v7 {
        if let Some(l) = cur_layer {
            crate::skel::full_n3::layer_context(l as u16)
        } else {
            crate::skel::full_n3::layer15_context()
        }
    } else {
        crate::skel::full_n3::layer15_context()
    }
    .ok_or_else(|| {
        let why = format!(
            "{}: missing verifier layer Mode T context",
            crate::fasr_next::n3_slot0::N3Name::Root.name()
        );
        crate::skel::full_n3::record_refusal(&why);
        why
    })?;
    if is_v7 {
        if ctx.n_layers == 0 || ctx.layer >= ctx.n_layers {
            let why = crate::fasr_next::n3_slot0::N3Name::ModeTLayer.name();
            crate::skel::full_n3::record_refusal(why);
            return Err(why.to_string());
        }
    } else if ctx.n_layers == 0 || usize::from(ctx.layer) + 1 != usize::from(ctx.n_layers) {
        let why = crate::fasr_next::n3_slot0::N3Name::ModeTLayer.name();
        crate::skel::full_n3::record_refusal(why);
        return Err(why.to_string());
    }
    if let Some(l) = cur_layer {
        if l != u32::from(ctx.layer) {
            let why = crate::fasr_next::n3_slot0::N3Name::ModeTLayer.name();
            crate::skel::full_n3::record_refusal(why);
            return Err(why.to_string());
        }
    }
    if ctx.main_root == [0u8; 32] {
        let why = crate::fasr_next::n3_slot0::N3Name::Root.name();
        crate::skel::full_n3::record_refusal(why);
        return Err(why.to_string());
    }
    // 0xF7 Step C (Mode T v2, REL_EXACT_UNSHIFTED = 3): verify BOTH X3 (f = 21) and X2 (21 <= dc.attn <= 48)
    // on every layer 0..L.
    if is_v7 {
        use crate::fasr_next::n3_iface::N3LayerSite;
        use crate::fasr_next::n3_slot0::mode_t_v2 as v2;
        if !(v2::N3_V2_ATTN_FRAC_MIN..=v2::N3_V2_ATTN_FRAC_MAX).contains(&attn_frac) {
            let why = format!(
                "layer_sound: 0xF7 X2 dc.attn={attn_frac} outside pinned [{}, {}]",
                v2::N3_V2_ATTN_FRAC_MIN,
                v2::N3_V2_ATTN_FRAC_MAX
            );
            crate::skel::full_n3::record_refusal(&why);
            return Err(why);
        }
        let head_norm_listed = crate::resident::reduce::masked_port::clear_at_byte(sv)
            .contains(&crate::resident::reduce::masked_port::ClearPart::HeadNorm);
        let tbl_x3 = v2::production_bf16_mode_t_v2_table().map_err(|e| {
            crate::skel::full_n3::record_refusal(&e);
            e
        })?;
        let tbl_x2 = v2::bf16_mode_t_v2_table_for_frac(attn_frac).map_err(|e| {
            crate::skel::full_n3::record_refusal(&e);
            e
        })?;
        let slot_x3 = v2::logical_slot_of_layer_site(ctx.layer, ctx.n_layers, N3LayerSite::X3)
            .ok_or_else(|| {
                let why = crate::fasr_next::n3_slot0::N3Name::Slot.name();
                crate::skel::full_n3::record_refusal(why);
                why.to_string()
            })?;
        let slot_x2 = v2::logical_slot_of_layer_site(ctx.layer, ctx.n_layers, N3LayerSite::X2)
            .ok_or_else(|| {
                let why = crate::fasr_next::n3_slot0::N3Name::Slot.name();
                crate::skel::full_n3::record_refusal(why);
                why.to_string()
            })?;
        let layout = crate::skel::v4v::n3_oend_c1b::N3Layer15Layout {
            stmt: sv,
            log_n: ctx.log_n,
            data_end: ctx.data_end,
            ns: ctx.ns,
            y_rho_term: None,
        };
        let st_x3 = v2::N3ModeTV2Stmt {
            byte: sv,
            head_norm_listed,
            layer: ctx.layer,
            n_layers: ctx.n_layers,
            slot: slot_x3,
            ns: ctx.ns as usize,
            nd: v2::ND_PROD_V2,
            root: ctx.main_root,
            table: tbl_x3,
        };
        let st_x2 = v2::N3ModeTV2Stmt {
            byte: sv,
            head_norm_listed,
            layer: ctx.layer,
            n_layers: ctx.n_layers,
            slot: slot_x2,
            ns: ctx.ns as usize,
            nd: v2::ND_PROD_V2,
            root: ctx.main_root,
            table: tbl_x2,
        };
        crate::skel::full_n3::verify_live_v2_pair(
            &st_x3,
            proof.n3_final.as_ref(),
            &st_x2,
            proof.n3_x2.as_ref(),
            layout,
            false,
            false,
            t,
        )
        .ok_or_else(|| {
            let why = crate::skel::v4drv::refusal()
                .map(|r| r.why)
                .unwrap_or_else(|| crate::fasr_next::t39b_specs::NAME_T39B_GN3.to_string());
            crate::skel::full_n3::record_refusal(&why);
            why
        })?;
        return Ok(());
    }
    // Under FullV with no RTIE leaves, Mode T reads the layer's RP `G_N3` group (R-RANGE-U).
    let group = crate::skel::stages().full && !crate::fasr_next::n3_iface::has_stashed_leaf(u32::from(ctx.layer));
    let stashed = if group {
        None
    } else {
        Some(crate::fasr_next::n3_iface::take_stashed_leaf_with_kappa(u32::from(ctx.layer)).map_err(|e| {
            crate::skel::full_n3::record_refusal(&e);
            e
        })?)
    };
    let tbl = production_bf16_mode_t_table()?;
    let n3_st = crate::fasr_next::n3_slot0::mode_t::N3ModeTStmt {
        byte: sv,
        head_norm_listed: crate::resident::reduce::masked_port::clear_at_byte(sv)
            .contains(&crate::resident::reduce::masked_port::ClearPart::HeadNorm),
        layer: ctx.layer,
        n_layers: ctx.n_layers,
        slot: 0,
        root: ctx.main_root,
        params: crate::fasr_next::n3_slot0::mode_t::ModeTParams::production_at(sv),
        table: tbl,
    };
    // SinkG (`<Y_rho, G_tab>` 16-round inner-product reduction) is held fail-closed in T39 until
    // T39b wires it: NEVER fabricate a cell-0-only placeholder `y_rho_term`.
    let layout = crate::skel::v4v::n3_oend_c1b::N3Layer15Layout {
        stmt: sv,
        log_n: ctx.log_n,
        data_end: ctx.data_end,
        ns: ctx.ns,
        y_rho_term: None,
    };
    let Some((leaf, verified_kappa, already_discharged)) = stashed else {
        // The 15 range duties discharge on the RP trees; SinkG runs in the layer's T39b E5.
        crate::skel::full_n3::verify_live_group(&n3_st, proof.n3_final.as_ref(), layout, false, false, t).ok_or_else(|| {
            let why = crate::skel::v4drv::refusal()
                .map(|r| r.why)
                .unwrap_or_else(|| crate::fasr_next::t39b_specs::NAME_T39B_GN3.to_string());
            crate::skel::full_n3::record_refusal(&why);
            why
        })?;
        return Ok(());
    };
    if crate::skel::stages().full {
        crate::skel::full_n3::verify_live(
            &n3_st,
            &leaf,
            proof.n3_final.as_ref(),
            layout,
            false,
            false,
            t,
        )
        .ok_or_else(|| {
            let why = crate::skel::v4drv::refusal()
                .map(|r| r.why)
                .unwrap_or_else(|| crate::fasr_next::n3_slot0::N3Name::ModeTNote.name().to_string());
            crate::skel::full_n3::record_refusal(&why);
            why
        })?;
    } else {
        let mut tv = crate::fasr_next::tview::TView::new(t);
        verify_layer_n3_final_live(&n3_st, &leaf, proof, layout, &mut tv).map_err(|why| {
            crate::skel::full_n3::record_refusal(&why);
            why
        })?;
    }
    // Discharge all 15 RTIE range trees strictly with verifier-derived `kappa_lambda` (never None).
    if !already_discharged {
        for tree in 0..crate::fasr_next::n3_iface::N3_RANGE_TREES {
            crate::skel::v4v::n3_oend_c1b::discharge_range_tree(tree, Some(&verified_kappa))
                .map_err(|r| {
                    crate::skel::full_n3::record_refusal(&r.why);
                    r.why
                })?;
        }
    }
    // S4-04 (S4_WA): the 16-round `<Y_rho, G_tab>` masked inner-product reduction of T39b W1 runs on the proof
    // transcript. A missing SinkG proof is refused by name inside `verify_sink_g_live` (fail-closed).
    // Under FullV the layer's T39b epilogue (E5) stages and verifies it on the layer chain instead.
    if crate::skel::stages().full {
        return Ok(());
    }
    let mut tv = crate::fasr_next::tview::TView::new(t);
    crate::skel::v4v::n3_oend_c1b::verify_sink_g_live(u32::from(ctx.layer), &mut tv).map_err(|r| {
        crate::skel::full_n3::record_refusal(&r.why);
        r.why
    })
}

/// The claims a caller has already raised on ONE layer's forward activations ,
/// the training composition's backward-spine claims, meeting the forward chain
/// here (see [`crate::resident::mlp::sound::MlpFwdExtras`]).
#[derive(Clone, Copy, Default)]
pub struct LayerFwdExtras<'a> {
    pub mlp: mlp::MlpFwdExtras<'a>,
    pub attn: crate::resident::attn::sound::AttnFwdExtras<'a>,
}

/// Everything one layer's forward chain reduces to.
pub struct LayerFwdClaims {
    /// The layer INPUT claim: the previous layer's `x3`.
    pub x: EvalClaim<E>,
    /// The layer's fp8 weight views (empty of meaning on the committed side,
    /// where they have already been opened).
    pub mlp: mlp::MlpHalfFwdClaims,
    pub attn: crate::resident::attn::sound::AttnHalfFwdClaims,
}

/// Verifier for [`prove_layer_sound_general`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_sound_general(
    pcs: &LigeroPcs,
    mlp_c: &mlp::MlpWeightCommitments<'_>,
    attn_c: &crate::resident::attn::sound::AttnWeightCommitments<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &LayerFwdExtras<'_>,
    t: &mut Transcript,
    proof: &LayerProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<LayerFwdClaims> {
    if let Err(why) = verify_layer_n3_if_live(proof, attn_pub.attn_frac, t) {
        let _ = crate::skel::v4port::named::<()>(&why);
        return None;
    }
    let (x2_claim, mlp_claims) = verify_layer_mlp_part_general(
        pcs, mlp_c, mlp_rf, table, xc_frac, x3_frac, dims, x3_claim, &extras.mlp, t, &proof.mlp,
        silu_out,
    )?;
    let attn_claims = crate::resident::attn::sound::verify_attn_half_sound_general(
        pcs, attn_c, attn_pub, &x2_claim, &extras.attn, t, &proof.attn,
    )?;
    Some(LayerFwdClaims { x: attn_claims.x.clone(), mlp: mlp_claims, attn: attn_claims })
}

/// Verifier for [`prove_layer_sound`].
///
/// `silu_out`: see [`verify_layer_mlp_part`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_sound(
    pcs: &LigeroPcs,
    mlp_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment),
    attn_c: &crate::resident::attn::sound::AttnCommitments<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &LayerProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<EvalClaim<E>> {
    verify_layer_sound_with_head_x(
        pcs, mlp_c, attn_c, attn_pub, mlp_rf, table, xc_frac, x3_frac, dims, x3_claim, t, proof, silu_out, None,
    )
}

/// The `S4-05` seam (S4_W0 freeze): [`verify_layer_sound`] plus the B5 `HeadXHand` that `head_norm`
/// hands to layer 15 at `0xF6` (`VfinalA` off). `Some` ONLY for the last layer of the model
/// (`model/sound.rs` passes `take_head_x_hand()` there); `None` for every other layer and for every
/// byte but `0xF6`. Worker WA fills the body: layer 15's `X7` BF16 IP DS reads `m_x` ONCE from the
/// layer `R-S` group `Q_HEAD_X_L15` (`t39b_plan.rs`, oracle 1), never `Q_M_X_NORM` in `O_end`.
/// At W0 the parameter is accepted and not read (0 behavior change at `0x04`/`0xF4`/`0xF5`).
/// WA owns this file and `model/sound.rs` does not change again for it: WB and WC never touch it.
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_sound_with_head_x(
    pcs: &LigeroPcs,
    mlp_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment),
    attn_c: &crate::resident::attn::sound::AttnCommitments<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &LayerProof,
    silu_out: &dyn Fn(B) -> B,
    head_x: Option<&crate::skel::v4v::head_p4_c1b::HeadXHand>,
) -> Option<EvalClaim<E>> {
    if let Err(why) = s4_stage_head_x(head_x, x3_claim) {
        let _ = crate::skel::v4port::named::<()>(&why);
        return None;
    }
    if let Err(why) = verify_layer_n3_if_live(proof, attn_pub.attn_frac, t) {
        let _ = crate::skel::v4port::named::<()>(&why);
        return None;
    }
    // PARENT KEYS. `verify.` is NOT in `profile::ALL_LEAF_PREFIXES`, so these are
    // never summed into `LEAF Σ` and cannot double-charge the `vfy.*` leaves
    // (`vfy.lookup`, `vfy.cast`, `vfy.wide_exp`, `vfy.requant`, `vfy.rope`) that
    // nest inside them. Gated by
    // `resident::model::sound::tests::the_verify_split_keys_are_parents_not_leaves`.
    // THE MLP HALF'S ROW-SCALE LINK, DERIVED. `committed_rowscale::slot_mlp(l)`
    // is `slot_attn(l) + 1` by construction, so the layer verifier can point the
    // MLP half at its own slot from the attention link it was handed: no layer
    // index crosses this boundary, and no caller of this function moves.
    let extras = mlp::MlpFwdExtras {
        rowscale: attn_pub.rowscale.map(|rs| rs.at(rs.slot + 1)),

        hide_activations: mlp::mlp_gate_hides(attn_pub.private_run, attn_pub.hide_activations),
        ..Default::default()
    };
    let x2_claim = crate::profile::timed("verify.layer.mlp", || {
        verify_layer_mlp_part_general(
            pcs,
            &mlp::MlpWeightCommitments::Committed(mlp_c.0, mlp_c.1, mlp_c.2),
            mlp_rf,
            table,
            xc_frac,
            x3_frac,
            dims,
            x3_claim,
            &extras,
            t,
            &proof.mlp,
            silu_out,
        )
        .map(|c| c.0)
    })?;
    crate::profile::timed("verify.layer.attn", || {
        crate::resident::attn::sound::verify_attn_half_sound(
            pcs, attn_c, attn_pub, &x2_claim, t, &proof.attn,
        )
    })
}
