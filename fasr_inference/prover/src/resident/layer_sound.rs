use crate::bf16::Bf16;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::GpuPipeline;
use crate::hash_pcs::LigeroPcs;
use crate::matmul::EvalClaim;
use crate::resident::model::faithful_inference::LayerCapture;
use crate::resident::mlp::sound::{self as mlp, MlpHalfWeights};
use crate::resident::reduce as reduce;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use zkml_reduction::resident::layer_sound::{
    verify_layer_mlp_part, verify_layer_mlp_part_general, verify_layer_sound,
    verify_layer_sound_general, LayerDims, LayerFwdClaims, LayerFwdExtras, LayerMlpProof,
    LayerProof,
};

fn operand_shift(w: &mlp::MlpHalfWitness) -> i64 {

    w.operand_shift()
}

/// Reduce a claim on a layer's OUTPUT `x3` to a claim on its attention-half
/// output `x2`, using the captured resident witness of the real forward.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_mlp_part(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &LayerCapture,
    w: &MlpHalfWeights<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, LayerMlpProof) {
    let (c, pr) = prove_layer_mlp_part_general(
        p,
        pcs,
        cap,
        &mlp::MlpWeightSide::Committed(w),
        mlp_rf,
        dims,
        x3_claim,
        &mlp::MlpFwdExtras::default(),
        t,
    );
    (c.0, pr)
}

/// [`prove_layer_mlp_part`] with the weight side and the caller's extra
/// activation claims as parameters. Returns the `x2` claim and the half's three
/// fp8 weight views.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_mlp_part_general(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &LayerCapture,
    w: &mlp::MlpWeightSide<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &mlp::MlpFwdExtras<'_>,
    t: &mut Transcript,
) -> ((EvalClaim<E>, mlp::MlpHalfFwdClaims), LayerMlpProof) {
    let (ns, nm) = (dims.n_s_vars, dims.n_model_vars);

    let r_x3 = crate::nvtx::range("prv.mlp.x3cast");
    // Version 4: the layer's exact cast unit; the port's field is a placeholder.
    let v4 = zkml_reduction::skel::silu_swap_on();
    // S4-05 (exact 0xF6): the first layer proved takes the head `x` hand as its `HeadXToL15X7` note.
    {
        use crate::gpu1to1::t39b_c6_notes as c6;
        c6::c6_stage_head_x_at(c6::c6_stmt(), c6::c6_cur_layer(), x3_claim).unwrap_or_else(|e| panic!("{e}"));
    }
    let (wide_claim, x3_cast) = if v4 {
        let c = mlp::fullp::p_cast(zkml_verifier::fasr_next::cast_kind::X3, 0, x3_claim, t);
        (c, reduce::CastReduceProof::<Bf16>::skipped())
    } else {
        reduce::cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            p, &cap.x3_wide, &cap.x3_q, ns, nm, cap.x3_frac, cap.x3_frac, x3_claim, t,
        )
    };
    // S4-01 (exact 0xF6): with a context installed, `m_at` leaves as `M_c(rho) + kappa * m_{X3,mc}`,
    // formed on the device. No context: the clear split of every other statement byte. The C6 note of
    // the `X3` claim is split into its `x2_batch` and `X7` branches.
    let (x2_a, m_c_claim) = match reduce::s401::take_x3_checked().unwrap_or_else(|e| panic!("{e}")) {
        Some(c) => {
            use crate::gpu1to1::t39b_c6_notes as c6;
            let out = reduce::s401::split_sum_claim_masked(p, &cap.out_c, ns, nm, &wide_claim, c.kappa, &c.mask, t)
                .unwrap_or_else(|e| panic!("{e}"));
            c6::c6_split_x3_at(c6::c6_stmt(), c6::c6_cur_layer(), &wide_claim, &out.1, c.kappa, &c.mask)
                .unwrap_or_else(|e| panic!("{e}"));
            out
        }
        None => reduce::split_sum_claim(p, &cap.out_c, ns, nm, &wide_claim, t),
    };
    drop(r_x3);

    let r_oc = crate::nvtx::range("prv.mlp.outcast");
    let (out_wide_f, out_target) = mlp::out_cast_fracs(cap.out_frac, operand_shift(&cap.mlp));
    let (m_claim, out_cast) = if v4 {
        let c = mlp::fullp::p_cast(zkml_verifier::fasr_next::cast_kind::MLP_OUT, 0, &m_c_claim, t);
        (c, reduce::CastReduceProof::<Bf16>::skipped())
    } else {
        reduce::cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            p, &cap.mlp.out, &cap.out_c_q, ns, nm, out_wide_f, out_target, &m_c_claim, t,
        )
    };

    drop(r_oc);
    // M = MLP(x2): the whole half reduction.
    let r_half = crate::nvtx::range("prv.mlp.half");
    let (mlp_claims, mlp_p) = mlp::prove_mlp_half_sound_general(
        p, pcs, &cap.mlp, w, mlp_rf, cap.mlp.xc_frac, dims.mlp(), &m_claim, &cap.attn_cap.x2,
        extras, t,
    );

    drop(r_half);
    // Fuse the two x2 claims (the layer's diamond).
    let r_fuse = crate::nvtx::range("prv.mlp.fuse");
    let (x2_claim, x2_batch) =
        reduce::batch_claims_at(p, &cap.attn_cap.x2, ns + nm, &[x2_a, mlp_claims.x2.clone()], t, "x2_batch");
    drop(r_fuse);
    let reveal_bytes = x3_cast.reveal_bytes + out_cast.reveal_bytes + mlp_p.reveal_bytes;
    (
        (x2_claim, mlp_claims),
        LayerMlpProof {
            x3_cast,
            m_at: m_c_claim.value,
            out_cast,
            out_frac: cap.out_frac,
            mlp: mlp_p,
            x2_batch,
            reveal_bytes,
        },
    )
}

// ---------------------------------------------------------------------------
// The WHOLE layer: x3-claim → x-claim (MLP part, then attention half).
// ---------------------------------------------------------------------------

/// Reduce a claim on a layer's output `x3` all the way to a claim on the layer
/// INPUT `x`: both halves of the layer, over the captured resident witness.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &crate::resident::model::faithful_inference::LayerCapture,
    mlp_w: &MlpHalfWeights<'_>,
    attn_w: &crate::resident::attn::sound::AttnWeights<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, LayerProof) {
    // THE MLP HALF'S ROW-SCALE LINK, DERIVED from the attention one: twin of
    // `zkml_reduction::resident::layer_sound::verify_layer_sound`'s, and for the
    // same reason: `slot_mlp(l) == slot_attn(l) + 1`, so no layer index has to
    // cross this boundary and no caller of this function moves.
    let extras = LayerFwdExtras {
        mlp: mlp::MlpFwdExtras {
            rowscale: attn_pub.rowscale.map(|rs| rs.at(rs.slot + 1)),

            hide_activations: mlp::mlp_gate_hides(attn_pub.private_run, attn_pub.hide_activations),
            ..Default::default()
        },
        ..Default::default()
    };
    let (c, pr) = prove_layer_sound_general(
        p,
        pcs,
        cap,
        &mlp::MlpWeightSide::Committed(mlp_w),
        &crate::resident::attn::sound::AttnWeightSide::Committed(attn_w),
        attn_pub,
        mlp_rf,
        dims,
        x3_claim,
        &extras,
        t,
    );
    (c.x, pr)
}

/// [`prove_layer_sound`] with the weight side and the caller's extra activation
/// claims as parameters. With `Committed` weights and empty extras it IS
/// [`prove_layer_sound`], transcript-identical.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_sound_general(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &crate::resident::model::faithful_inference::LayerCapture,
    mlp_w: &mlp::MlpWeightSide<'_>,
    attn_w: &crate::resident::attn::sound::AttnWeightSide<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &LayerFwdExtras<'_>,
    t: &mut Transcript,
) -> (LayerFwdClaims, LayerProof) {
    // W3 M6 / H5: if layer proving panics after pre-P2 `stage_layer15_cert`, scrub every staged
    // N3 device buffer, Option A mask buffer, GPU interface slice, and staged cert on unwind.
    struct UnwindClearN3(bool);
    impl Drop for UnwindClearN3 {
        fn drop(&mut self) {
            if self.0 {
                #[cfg(feature = "skel")]
                crate::skel::n3_fill::prove_entry_clear();
            }
        }
    }
    let mut unwind_clear = UnwindClearN3(true);
    // Exact 0xF6 layer L - 1: Mode T (group form) right after the T39b prologue, before the MLP
    // half (the verifier's `verify_layer15_n3_if_live`); the certificate is taken below.
    // Exact 0xF7 all layers 0..L: Mode T v2 (`X3` then `X2`); when `model/sound.rs` already ran
    // `run_layer_mode_t_v2_if_live` before `drop_bf16_dev_codes()` (G-12), `has_staged_layer_v2_certs()`
    // is already true and this branch is skipped without re-running.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    if crate::skel::full::n3_group_live_now() {
        let _rg = crate::profile::region("prv.n3_group");
        let x3 = zkml_reduction::wipe::SecretVec::new(cap.x3_q.iter().map(|&b| bf16_code(b)).collect::<Vec<u16>>());
        crate::skel::full::p_n3_mode_t_group(&x3, t).unwrap_or_else(|e| panic!("layer_sound: Mode T group: {e}"));
    } else if crate::skel::full::n3_v2_live_now()
        && !crate::gpu1to1::n3_mode_t_gpu::has_staged_layer_v2_certs()
    {
        run_layer_mode_t_v2_if_live(cap, dims, t);
    }
    // The two halves, named for the residue report: the mirror of the
    // verifier's `vrf.mlp.*` / `vrf.attn.*`, which have had regions since the
    // verify census while the prover had none.
    let ((x2_claim, mlp_claims), mlp_p) = {
        let _rg = crate::profile::region("prv.mlp");
        #[cfg(feature = "cuda_kernels")]
        let _ms = crate::gpu1to1::mirror::scope("prv.mlp");
        crate::gpu1to1::trace::mark("prv.mlp", t);
        prove_layer_mlp_part_general(p, pcs, cap, mlp_w, mlp_rf, dims, x3_claim, &extras.mlp, t)
    };
    // MEM-P cut (a): the MLP half's witness has no reader left (flag off: no-op).
    #[cfg(feature = "cuda_kernels")]
    if crate::resident::early_free::on() && zkml_reduction::skel::stages().full {
        crate::resident::early_free::after_mlp_half(cap);
    }
    let (attn_claims, attn) = {
        let _rg = crate::profile::region("prv.attn");
        #[cfg(feature = "cuda_kernels")]
        let _ms = crate::gpu1to1::mirror::scope("prv.attn");
        crate::gpu1to1::trace::mark("prv.attn", t);
        crate::resident::attn::sound::prove_attn_half_sound_general(
            p, pcs, &cap.attn_cap, &cap.x, attn_w, attn_pub, &x2_claim, &extras.attn, t,
        )
    };
    // Single-shot consume: at 0xF7 takes `(cert_x3, cert_x2)` for every layer `0..L`; at 0xF6
    // only wire layer 0 (layer L - 1) stages a cert before P2 and subsequent layers receive `None`.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", any(test, feature = "skel")))]
    let (n3_final, n3_x2) = {
        let stmt_b = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
        if zkml_verifier::fasr_next::is_v7zk(stmt_b) {
            #[cfg(feature = "skel")]
            let layer_opt = crate::skel::msc_route::cur_layer_raw();
            #[cfg(not(feature = "skel"))]
            let layer_opt: Option<u32> = None;
            match layer_opt.and_then(crate::gpu1to1::n3_mode_t_gpu::take_staged_layer_v2_certs) {
                Some((cx3, cx2)) => (Some(cx3), Some(cx2)),
                None => (None, None),
            }
        } else {
            (crate::gpu1to1::n3_mode_t_gpu::take_staged_layer15_cert(), None)
        }
    };
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3", any(test, feature = "skel"))))]
    let (n3_final, n3_x2) = (None, None);
    unwind_clear.0 = false;
    (
        LayerFwdClaims { x: attn_claims.x.clone(), mlp: mlp_claims, attn: attn_claims },
        LayerProof { mlp: mlp_p, attn, n3_final, n3_x2 },
    )
}

/// H5 prover RAII guard (`W3 M6`): scrubs all staged N3 Mode T device columns, Option A masks,
/// GPU interface buffers, and the staged layer-15 certificate on drop or panic unwind unless
/// explicitly disarmed after the proof completes cleanly.
#[cfg(feature = "skel")]
pub struct Layer15N3StageGuard {
    armed: bool,
}

#[cfg(feature = "skel")]
impl Layer15N3StageGuard {
    /// Arm a fresh RAII guard that calls `n3_fill::prove_entry_clear()` on drop/unwind.
    pub fn arm() -> Self {
        Self { armed: true }
    }

    /// Disarm once the layer-15 proof has cleanly finished and consumed all staged state.
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

#[cfg(feature = "skel")]
impl Drop for Layer15N3StageGuard {
    fn drop(&mut self) {
        if self.armed {
            crate::skel::n3_fill::prove_entry_clear();
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            crate::gpu1to1::p2dev::clear_mr_n3();
        }
    }
}

/// The bf16 code `(sign << 15) | (exp << 7) | mantissa` of `b`.
pub fn bf16_code(b: Bf16) -> u16 {
    (u16::from(b.sign) << 15) | (u16::from(b.exp) << 7) | u16::from(b.mantissa)
}

/// Exact `0xF6` layer `L - 1`, before its P2 (group form, R-RANGE-U): builds the production
/// Mode T witness from the layer's `X3` bf16 codes `x3` (row-major) and stages what P2 commits
/// and the RP reads: the 11 Mode T columns (`C2P_MAIN(L - 1)`), the Option A masks, the `O_end`
/// masks, the 15 `G_N3` limb leaves for the RP and an own copy for `M_R`. The proof itself runs
/// in P4 after the prologue (`skel::full::p_n3_mode_t_group`). The guard scrubs every staged
/// buffer on drop; hold it until the layer's proof is done.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub fn stage_layer15_mode_t_group_pre_p2(
    stmt: u8,
    layer: u32,
    layers: u32,
    x3: &[u16],
    stream: crate::gpu1to1::ak3_mem::Stream,
) -> Result<Layer15N3StageGuard, String> {
    use crate::gpu1to1::n3_mode_t_gpu::{layer15_mask_seed, mode_t_prod_witness, production_mode_t_stmt, upload_cols_11, NAME_N3T_PROD_WIT};
    crate::skel::n3_fill::prove_entry_clear();
    crate::gpu1to1::p2dev::clear_mr_n3();
    let guard = Layer15N3StageGuard { armed: true };
    if !zkml_reduction::fasr_next::n3_iface::live_at(stmt, layer, layers) {
        return Err(format!("{NAME_N3T_PROD_WIT}: pre-P2 stage refused (stmt={stmt:#x}, layer={layer}, layers={layers})"));
    }
    let (l8, n8) = (u8::try_from(layer), u8::try_from(layers));
    let (Ok(l8), Ok(n8)) = (l8, n8) else {
        return Err(format!("{NAME_N3T_PROD_WIT}: layer {layer} of {layers} off u8"));
    };
    // The C2' main root is not known before P2; the witness reads the shape and table only.
    let mt = production_mode_t_stmt(stmt, l8, n8, [0u8; 32])?;
    let seed = crate::skel::attempt::seed()?;
    let ms = layer15_mask_seed(seed, layer)?;
    let ms: &[u8; 32] = ms[..].try_into().map_err(|_| format!("{NAME_N3T_PROD_WIT}: mask seed of {} bytes", ms.len()))?;
    let plan = crate::gpu1to1::t39b_masks::layer_plan(layer)?;
    let sg = plan.sink_g.ok_or_else(|| format!("{NAME_N3T_PROD_WIT}: the layer {layer} plan has no SinkG slots"))?;
    let wit = mode_t_prod_witness(&mt, x3, seed, ms, sg.q_mg)?;
    crate::skel::n3_fill::diag_stash_rs(wit.cols_u64.first().map_or(&[][..], |c| &c[..]));
    let ns = mt.ns();
    let cols_11 = upload_cols_11(&wit.cols_u64, ns, stream)?;
    crate::skel::n3_fill::stage_layer_main15_dev(stmt, layer, ns as u32, cols_11, stream)?;
    crate::skel::n3_fill::stage_layer15_opta_masks(stmt, layer, ms, stream)?;
    let (oend_band, oend_n3a) = zkml_reduction::fasr_next::n3_slot0::mode_t::derive_layer15_oend_masks(ms, None)?;
    crate::skel::n3_fill::stage_oend_masks(stmt, oend_band, oend_n3a)?;
    let rp_cols = crate::gpu1to1::t39b_live::n3_range_cols(&mt, &wit.cols_u64, stream)?;
    crate::gpu1to1::n3_iface_gpu::stage_range_leaf_cols(layer, rp_cols)?;
    let mr_cols = crate::gpu1to1::t39b_live::n3_range_cols(&mt, &wit.cols_u64, stream)?;
    crate::gpu1to1::p2dev::stage_mr_n3(l8.into(), mr_cols);
    Ok(guard)
}

/// The `O_end` `n3` band of layer `layer` (`m_col[0]` at `q = 1394`, reserved words, `OE-N3A`) from
/// the attempt seed, staged for the boundary commit, which runs before the layer's Mode T stage.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub fn stage_layer15_oend_from_seed(stmt: u8, layer: u32) -> Result<(), String> {
    use crate::gpu1to1::n3_mode_t_gpu::{layer15_mask_seed, NAME_N3T_PROD_WIT};
    let seed = crate::skel::attempt::seed()?;
    let ms = layer15_mask_seed(seed, layer)?;
    let ms: &[u8; 32] = ms[..].try_into().map_err(|_| format!("{NAME_N3T_PROD_WIT}: mask seed of {} bytes", ms.len()))?;
    let (band, n3a) = zkml_reduction::fasr_next::n3_slot0::mode_t::derive_layer15_oend_masks(ms, None)?;
    crate::skel::n3_fill::stage_oend_masks(stmt, band, n3a)
}

/// Pack host BF16 codes into little-endian `u64` words (4 `u16` per `u64`) and upload into a
/// `Class::Secret` device buffer when `Bf16DevCodes` is absent (fallback for non-`allow_dev_bf16`
/// or unit tests). Scrubbed on drop.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
fn upload_bf16_codes_packed(
    codes: &[Bf16],
    stream: crate::gpu1to1::ak3_mem::Stream,
) -> Result<crate::gpu1to1::ak3_mem::DevBuf<u64>, String> {
    use crate::gpu1to1::ak3_mem::{Class, DevBuf};
    use zkml_reduction::wipe::SecretVec;
    if codes.is_empty() || codes.len() % 4 != 0 {
        return Err(format!(
            "layer_sound: bf16 codes len {} must be positive multiple of 4",
            codes.len()
        ));
    }
    let mut packed = SecretVec::with_capacity(codes.len() / 4);
    for ch in codes.chunks_exact(4) {
        let w = u64::from(bf16_code(ch[0]))
            | (u64::from(bf16_code(ch[1])) << 16)
            | (u64::from(bf16_code(ch[2])) << 32)
            | (u64::from(bf16_code(ch[3])) << 48);
        packed.push(w);
    }
    DevBuf::<u64>::upload_on(&packed, Class::Secret, stream)
        .map_err(|e| format!("layer_sound: bf16 codes upload: {e:?}"))
}

/// `0xF7` `O_end` Mode T / `x0` SC mask staging (`OEND_V7_N3_U` + `OE-X0SC`) from the active
/// attempt seed during `commit_boundary`, delegating to `n3_fill::stage_oend_v7_from_seed`.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub fn stage_v7_oend_from_seed(stmt: u8, layers: u32) -> Result<(), String> {
    use crate::gpu1to1::n3_mode_t_gpu::oend_v7_mask_seed;
    let seed = crate::skel::attempt::seed()?;
    let oend_seed_v = oend_v7_mask_seed(seed)?;
    let oend_seed: &[u8; 32] = (&oend_seed_v[..])
        .try_into()
        .map_err(|_| "layer_sound: oend_v7_mask_seed len != 32".to_string())?;
    crate::skel::n3_fill::stage_oend_v7_from_seed(stmt, layers, oend_seed)
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn stage_layer_mode_t_v2_pre_p2(
    stmt: u8,
    layer: u32,
    layers: u32,
    ns: usize,
    nd: usize,
    x3_q_dev: Option<&crate::gpu1to1::wf_codes::Bf16DevCodes>,
    x3_q_host: &[Bf16],
    x2_q_dev: Option<&crate::gpu1to1::wf_codes::Bf16DevCodes>,
    x2_q_host: &[Bf16],
    stream: crate::gpu1to1::ak3_mem::Stream,
) -> Result<Layer15N3StageGuard, String> {
    use crate::gpu1to1::n3_mode_t_gpu::{
        compute_layer_site_v2_witness_gpu, layer15_mask_seed, NAME_N3T_PROD_WIT,
    };
    crate::skel::n3_fill::prove_entry_clear();
    crate::gpu1to1::p2dev::clear_mr_n3();
    let guard = Layer15N3StageGuard { armed: true };
    if !zkml_verifier::fasr_next::is_v7zk(stmt) || layer >= layers {
        return Err(format!(
            "{NAME_N3T_PROD_WIT}: 0xF7 pre-P2 stage refused (stmt={stmt:#x}, layer={layer}, layers={layers})"
        ));
    }
    let layer_u16 = u16::try_from(layer)
        .map_err(|_| format!("{NAME_N3T_PROD_WIT}: layer {layer} off u16"))?;
    let ns_u32 = u32::try_from(ns)
        .map_err(|_| format!("{NAME_N3T_PROD_WIT}: ns {ns} off u32"))?;
    stream
        .wait_main()
        .map_err(|e| format!("{NAME_N3T_PROD_WIT}: wait_main: {e:?}"))?;

    let x3_tmp = match x3_q_dev {
        Some(_) => None,
        None => Some(upload_bf16_codes_packed(x3_q_host, stream)?),
    };
    let x2_tmp = match x2_q_dev {
        Some(_) => None,
        None => Some(upload_bf16_codes_packed(x2_q_host, stream)?),
    };
    let x3_ptr: *const u16 = match (x3_q_dev, x3_tmp.as_ref()) {
        (Some(dev), _) => dev.ptr_u16(),
        (None, Some(buf)) => buf.ptr() as *const u16,
        (None, None) => unreachable!(),
    };
    let x2_ptr: *const u16 = match (x2_q_dev, x2_tmp.as_ref()) {
        (Some(dev), _) => dev.ptr_u16(),
        (None, Some(buf)) => buf.ptr() as *const u16,
        (None, None) => unreachable!(),
    };

    let wit_x3 = compute_layer_site_v2_witness_gpu(x3_ptr, ns, nd, stream)?;
    let wit_x2 = compute_layer_site_v2_witness_gpu(x2_ptr, ns, nd, stream)?;
    drop(x3_tmp);
    drop(x2_tmp);

    let seed = crate::skel::attempt::seed()?;
    let ms = layer15_mask_seed(seed, layer)?;
    let ms: &[u8; 32] = ms[..]
        .try_into()
        .map_err(|_| format!("{NAME_N3T_PROD_WIT}: layer seed of {} bytes", ms.len()))?;

    crate::skel::n3_fill::stage_layer_v7_dev(
        stmt,
        layer,
        ns_u32,
        &wit_x3.cols_107_dev,
        &wit_x2.cols_107_dev,
        ms,
        stream,
    )?;
    crate::gpu1to1::n3_iface_gpu::stage_range_leaf_cols_v7(
        layer,
        &wit_x3.cols_107_dev,
        &wit_x2.cols_107_dev,
        ns_u32,
        stream,
    )?;
    let mr_cols = crate::gpu1to1::n3_iface_gpu::build_range_leaf_cols_v7(
        &wit_x3.cols_107_dev,
        &wit_x2.cols_107_dev,
        ns_u32,
        stream,
    )?;
    crate::gpu1to1::p2dev::stage_mr_n3(layer_u16, mr_cols);

    drop(wit_x3);
    drop(wit_x2);
    Ok(guard)
}

/// Run `0xF7` per-layer Mode T v2 (`X3` then `X2`) on the active layer right after `p_layer`
/// (before `drop_bf16_dev_codes()` so resident `Bf16DevCodes` are used with 0 H2D), or at entry
/// to `prove_layer_sound_general` if called directly. Stages both certificates in
/// `n3_mode_t_gpu::stage_layer_v2_certs` for `prove_layer_sound_general` to consume.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub fn run_layer_mode_t_v2_if_live(cap: &LayerCapture, dims: LayerDims, t: &mut Transcript) {
    if !crate::skel::full::n3_v2_live_now() {
        return;
    }
    let _rg = crate::profile::region("prv.n3_v2_layer");
    let layer = crate::skel::msc_route::cur_layer_raw()
        .expect("layer_sound: 0xF7 Mode T v2 missing current layer") as usize;
    let n_layers = crate::skel::v4::end::layout()
        .map(|l| l.layers as usize)
        .or_else(|| zkml_reduction::fasr_next::cast_exact::n3_total_layers().map(|n| n as usize))
        .expect("layer_sound: 0xF7 Mode T v2 missing total layer count");
    let stream = crate::gpu1to1::ak3_mem::Stream::compute();
    stream
        .wait_main()
        .unwrap_or_else(|e| panic!("layer_sound: Mode T v2 wait_main: {e:?}"));
    let x3_tmp = match cap.x3_q_dev.as_ref() {
        Some(_) => None,
        None => Some(
            upload_bf16_codes_packed(&cap.x3_q, stream)
                .unwrap_or_else(|e| panic!("layer_sound: Mode T v2 X3 upload: {e}")),
        ),
    };
    let x2_tmp = match cap.attn_cap.x2_q_dev.as_ref() {
        Some(_) => None,
        None => Some(
            upload_bf16_codes_packed(&cap.attn_cap.x2_q, stream)
                .unwrap_or_else(|e| panic!("layer_sound: Mode T v2 X2 upload: {e}")),
        ),
    };
    let x3_ptr: *const u16 = match (cap.x3_q_dev.as_ref(), x3_tmp.as_ref()) {
        (Some(dev), _) => dev.ptr_u16(),
        (None, Some(buf)) => buf.ptr() as *const u16,
        (None, None) => unreachable!(),
    };
    let x2_ptr: *const u16 = match (cap.attn_cap.x2_q_dev.as_ref(), x2_tmp.as_ref()) {
        (Some(dev), _) => dev.ptr_u16(),
        (None, Some(buf)) => buf.ptr() as *const u16,
        (None, None) => unreachable!(),
    };
    crate::skel::full::p_n3_mode_t_v2_layer(layer, n_layers, dims.n_s_vars, x3_ptr, x2_ptr, t)
        .unwrap_or_else(|e| panic!("layer_sound: Mode T v2 layer {layer}: {e}"));
    drop(x3_tmp);
    drop(x2_tmp);
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn stage_layer15_n3_before_p2(
    stmt: u8,
    layer: u32,
    layers: u32,
    ns: u32,
    out: crate::gpu1to1::n3_mode_t_gpu::ModeTGpuOut,
    range_cols: crate::gpu1to1::n3_iface_gpu::N3RangeCols<'static>,
    layer15_mask_seed: &[u8; 32],
    sink_g: crate::gpu1to1::t39b_live::SinkGIn,
    stream: crate::gpu1to1::ak3_mem::Stream,
) -> Result<Layer15N3StageGuard, String> {
    crate::skel::n3_fill::prove_entry_clear();
    let guard = Layer15N3StageGuard { armed: true };
    if !zkml_reduction::fasr_next::n3_iface::live_at(stmt, layer, layers) {
        return Err(format!(
            "layer_sound: stage_layer15_n3_before_p2 refused (stmt={stmt:#x}, layer={layer}, layers={layers})"
        ));
    }
    let rho_e3: Vec<crate::gpu1to1::ak3::E3> = out
        .rho_n3
        .iter()
        .map(|x| {
            let b = zkml_reduction::fasr_next::fs::ext_bytes(&[*x]);
            [
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
                u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
                u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            ]
        })
        .collect();
    crate::skel::n3_fill::stage_layer_main15_dev(stmt, layer, ns, out.cols_11_dev, stream)?;
    crate::skel::n3_fill::stage_layer15_opta_masks(stmt, layer, layer15_mask_seed, stream)?;
    let (oend_band, oend_n3a) =
        zkml_reduction::fasr_next::n3_slot0::mode_t::derive_layer15_oend_masks(layer15_mask_seed, None)?;
    crate::skel::n3_fill::stage_oend_masks(stmt, oend_band, oend_n3a)?;
    crate::gpu1to1::n3_iface_gpu::stage_range_leaf_cols(layer, range_cols)?;
    let nd = rho_e3
        .len()
        .checked_sub(ns as usize)
        .ok_or_else(|| "layer_sound: rho_n3 shorter than ns".to_string())?;
    crate::gpu1to1::n3_iface_gpu::note_sink_rho(layer, rho_e3, nd)?;
    crate::gpu1to1::t39b_live::stage_sink_g_in(stmt, layer, sink_g)?;
    crate::gpu1to1::n3_mode_t_gpu::stage_layer15_cert(stmt, out.cert)?;
    Ok(guard)
}

/// [`stage_layer15_n3_before_p2`] from the Mode T GPU proof `out` of statement `mt` on the columns
/// `cols_u64`: the `SinkG` claim from its lambdas, tie final and `rho_n3`, and the 15 `G_N3` limb
/// leaf columns built from the Mode T columns (H2D only). Refused outside exact `0xF6` layer `L - 1`
/// before any column is built.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn stage_layer15_n3_from_gpu(
    stmt: u8,
    layer: u32,
    layers: u32,
    mt: &zkml_reduction::fasr_next::n3_slot0::mode_t::N3ModeTStmt,
    cols_u64: &[Vec<u64>],
    out: crate::gpu1to1::n3_mode_t_gpu::ModeTGpuOut,
    layer15_mask_seed: &[u8; 32],
    stream: crate::gpu1to1::ak3_mem::Stream,
) -> Result<Layer15N3StageGuard, String> {
    if !zkml_reduction::fasr_next::n3_iface::live_at(stmt, layer, layers) || u32::from(mt.layer) != layer {
        return Err(format!(
            "layer_sound: stage_layer15_n3_from_gpu refused (stmt={stmt:#x}, layer={layer}, layers={layers}, Mode T layer {})",
            mt.layer
        ));
    }
    let sink_g = crate::gpu1to1::t39b_live::sink_g_in_of(&out)?;
    crate::skel::n3_fill::diag_stash_rs(cols_u64.first().map_or(&[][..], |c| &c[..]));
    let range_cols = crate::gpu1to1::t39b_live::n3_range_cols(mt, cols_u64, stream)?;
    stage_layer15_n3_before_p2(stmt, layer, layers, mt.ns() as u32, out, range_cols, layer15_mask_seed, sink_g, stream)
}
