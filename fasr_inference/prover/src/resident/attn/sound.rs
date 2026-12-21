use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::GpuPipeline;
use crate::hash_pcs::{LigeroPcs, MultilinearPcsExt, MultilinearPcsProve};
use crate::matmul::EvalClaim;
use crate::resident::model::faithful_inference::AttnCapture;
use crate::resident::mlp::sound::CommittedW;
use crate::resident::reduce as reduce;
use crate::stark::requant_ext::prove_softmax_requant_matrix_ext;
use crate::stark::wide_exp_ext::prove_wide_exp_block_ext;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use ark_ff::Field;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use zkml_reduction::resident::attn::sound::{
    block_mask, block_point, block_subpoint, c_scale_spec, causal_blocks, causal_mask_mle,
    causal_mask_spec,
    public_params_from_parts, public_params_match_specs, CAUSAL_BLOCK_DEPTH,
    row_scales_are_positive_dyadics, verify_attn_half_sound, verify_attn_half_sound_general,
    wide_exp_tables_spec, AttnCommitments, AttnFwdExtras, AttnHalfDims, AttnHalfFwdClaims,
    AttnHalfProof, AttnPublic, AttnWeightCommitments, HeadProof, KvGroupProof,
};
// The opening-batching primitives: the shared head-index conventions plus the
// verifier's half. `eq_head_combine` and `head_bits` are used by BOTH halves, so
// they live once, in the auditor's crate, exactly like `AttnFwdExtras`'s helpers.
pub use zkml_reduction::resident::attn::sound::{
    eq_head_combine, head_bits, n_head_vars, verify_fused_head_opening, FusedHeadOpening,
    FusedWeightOpenings,
};
// `transpose_point` is the fourth item in the same visibility note above: private
// in the single-crate file, `pub` in the auditor's crate because the prover half
// left behind here still calls it.
pub use zkml_reduction::resident::attn::sound::transpose_point;

/// **The softmax division-requant, either arm.** The ONE place the two branch,
/// so the head-domain and the `U`-domain call sites cannot end up on different
/// arms of a Class-S flag.
///
/// `creq` is `Some` exactly when [`crate::committed_requant::committed_requant_on`]
/// is set; it is derived once per head by the caller so the panic on an
/// unsupported shape happens before any transcript byte moves.
///
/// Both arms are fed from ONE witness. The reveal prover scales the numerator
/// internally (`z = N·2^(out_frac − num_frac)`, `stark/requant_ext.rs:504`) and
/// this rebuilds exactly that shift for the committed arm, so a divergence
/// between the arms would have to be a divergence in `hc.num_int` itself.
#[allow(clippy::too_many_arguments)]
fn requant_arm(
    creq: Option<&crate::committed_requant::ReqParams>,
    num_int: &[i128],
    d_int: &[u128],
    d_field: &[B],
    out_frac: u32,
    num_frac: u32,
    n_row_vars: usize,
    n_col_vars: usize,
    claim: &EvalClaim<E>,
    t: &mut Transcript,
    // `AttnPublic::private_run`: see `committed_requant::prove_from_witness`.
    private: bool,
    // `AttnPublic::hide_activations`: with `private`, the fused hiding arm
    // (`committed_requant::requant_fused`).
    acts: bool,
) -> (EvalClaim<E>, crate::stark::requant_ext::SoftmaxRequantProofExt, Option<crate::committed_requant::CommittedRequantProof>) {
    let Some(rp) = creq else {
        let (c, pr) = crate::profile::timed("arg.requant", || {
            prove_softmax_requant_matrix_ext(
                num_int, d_int, d_field, out_frac, num_frac, n_row_vars, n_col_vars, claim, t,
            )
        });
        return (c, pr, None);
    };
    debug_assert_eq!(rp.out_frac, out_frac, "the params were derived for this site");
    let up = out_frac - num_frac;
    let z: Vec<i128> = crate::profile::timed("arg.requant", || {
        num_int.iter().map(|&n| n.checked_shl(up).expect("numerator scaling overflow")).collect()
    });
    let (c, cp) = crate::profile::timed("arg.requant", || {
        crate::committed_requant::prove_committed_requant(
            rp, n_row_vars, n_col_vars, &z, d_int, d_field, claim, t, private, acts,
        )
    })
    .expect("an honest requant is inside the committed encoding's caps");
    // The reveal proof travels EMPTY, which is what the verifier's arity screen
    // reads to conclude which arm ran.
    (c, crate::stark::requant_ext::SoftmaxRequantProofExt { z: Vec::new() }, Some(cp))
}

/// The skeleton's form-H requant at its one head (`ZKML_SKEL=requant`); the
/// port's requant fields travel empty.
#[cfg(feature = "skel")]
#[allow(clippy::too_many_arguments)]
fn skel_requant(
    pcs: &LigeroPcs,
    h: usize,
    num_int: &[i128],
    d_int: &[u128],
    out_frac: u32,
    num_frac: u32,
    ns: usize,
    nc: usize,
    order: u8,
    claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, crate::stark::requant_ext::SoftmaxRequantProofExt, Option<crate::committed_requant::CommittedRequantProof>) {
    let c = crate::skel::prove_req_site(
        pcs, h, num_int, d_int, out_frac, num_frac, ns, nc, order, claim, t,
    );
    (c, crate::stark::requant_ext::SoftmaxRequantProofExt { z: Vec::new() }, None)
}

#[cfg(not(feature = "skel"))]
#[allow(clippy::too_many_arguments)]
fn skel_requant(
    _: &LigeroPcs,
    _: usize,
    _: &[i128],
    _: &[u128],
    _: u32,
    _: u32,
    _: usize,
    _: usize,
    _: u8,
    _: &EvalClaim<E>,
    _: &mut Transcript,
) -> (EvalClaim<E>, crate::stark::requant_ext::SoftmaxRequantProofExt, Option<crate::committed_requant::CommittedRequantProof>) {
    unreachable!("ZKML_SKEL needs the skel feature")
}

/// The full-layer path's units (`ZKML_SKEL=full`, `skel` feature).
#[cfg(feature = "skel")]
use crate::skel::full as fullp;
#[cfg(not(feature = "skel"))]
mod fullp {
    use super::{EvalClaim, LigeroPcs, Transcript, E};
    const NO: &str = "ZKML_SKEL needs the skel feature";
    pub fn p_cast(_: u8, _: u16, _: &EvalClaim<E>, _: &mut Transcript) -> EvalClaim<E> {
        unreachable!("{NO}")
    }
    pub fn p_req(_: usize, _: &EvalClaim<E>, _: &mut Transcript) -> EvalClaim<E> {
        unreachable!("{NO}")
    }
    pub fn p_exp(
        _: usize,
        _: &EvalClaim<E>,
        _: &mut Transcript,
        _: &mut dyn FnMut(usize, &EvalClaim<E>, &mut Transcript),
    ) {
        unreachable!("{NO}")
    }
    pub fn p_finish(_: &LigeroPcs, _: &mut Transcript) {
        unreachable!("{NO}")
    }
    pub fn e5_scores_mm_in(_: usize, _: usize, _: E, _: &EvalClaim<E>) {
        unreachable!("{NO}")
    }
}

pub struct CommittedHeads {
    pub dev: Vec<crate::gpu_pipeline::DeviceResident<B>>,
    pub prover: crate::hash_pcs::LigeroProverState<B>,
    pub c: crate::hash_pcs::LigeroCommitment,
}

/// Committed attention weights (Q/O fused over q-heads, K/V over kv-groups).
pub struct AttnWeights<'a> {
    pub wq: &'a CommittedHeads,
    pub wo: &'a CommittedHeads,
    pub wk: &'a CommittedHeads,
    pub wv: &'a CommittedHeads,
}

/// The weight side of a forward attention half: the twin of
/// [`crate::resident::mlp::sound::MlpWeightSide`]. `Virtual` is the TRAINING
/// chain's: no commitment, no opening; each weight claim leaves as an
/// `fwd_view` for the caller's fused master tie.
pub enum AttnWeightSide<'a> {
    Committed(&'a AttnWeights<'a>),
    Virtual(&'a crate::resident::attn::backward_sound::AttnWeightsVirtual<'a>),
}

impl AttnWeightSide<'_> {
    fn wq(&self, h: usize) -> &crate::gpu_pipeline::DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.wq.dev[h],
            Self::Virtual(w) => &w.wq[h],
        }
    }
    fn wo(&self, h: usize) -> &crate::gpu_pipeline::DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.wo.dev[h],
            Self::Virtual(w) => &w.wo[h],
        }
    }
    fn wk(&self, g: usize) -> &crate::gpu_pipeline::DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.wk.dev[g],
            Self::Virtual(w) => &w.wk[g],
        }
    }
    fn wv(&self, g: usize) -> &crate::gpu_pipeline::DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.wv.dev[g],
            Self::Virtual(w) => &w.wv[g],
        }
    }
}

/// Extract the public verifier parameters from a capture (they are public: the
/// verifier receives them as proof parameters, exactly as on the host prover).
pub fn public_params<'a>(
    cap: &'a AttnCapture,
    dims: AttnHalfDims,
    attn_r: &'a [B],
    x_frac: u32,
    num_fracs: &'a [u32],
) -> AttnPublic<'a> {
    AttnPublic {
        rowscale: None,
        // See the verifier twin: `false` from the constructor, set by
        // `with_private_run`, so an `open` run is byte-identical.
        private_run: false,
        hide_activations: false,
        dims,
        attn_r,
        x_frac,
        n1_frac: cap.n1_frac,
        v_pre_frac: cap.v_pre_frac,
        attn_frac: cap.attn_frac,
        avn: cap.avn_frac,
        rope_out_frac: cap.rope_out_frac,
        num_fracs,
        c_scale: cap.c_scale,
        rope_c: &cap.rope_c,
        rope_s: &cap.rope_s,
        tables: &cap.tables,
    }
}

fn join_claims(
    p: &mut GpuPipeline,
    buf: &crate::gpu_pipeline::DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    site: &'static str,
) -> (EvalClaim<E>, Option<reduce::BatchClaimsProof>) {
    if claims.len() == 1 {
        return (claims[0].clone(), None);
    }
    let (c, pr) = reduce::batch_claims_at(p, buf, n_vars, claims, t, site);
    (c, Some(pr))
}

/// Prover half of [`verify_fused_head_opening`]: batch this projection's
/// per-head weight claims onto ONE point, then open the FUSED commitment once.
///
/// Both steps are existing machinery: `batch_claims_multi` is the same
/// multi-instance sum-check four other resident sites run, and `open_ext` is the
/// same opening. What is new is only the two lines between them, and they are
/// the verifier's own arithmetic: `ρ` is SQUEEZED (never carried in the proof)
/// after the batching sum-check has absorbed its `n` finals, and the fused value
/// is `Σ_h eq(bits(h), ρ)·v_h`.
fn fused_head_open_as(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cw: &CommittedHeads,
    kind: &str,
    n_vars: usize,
    views: &[EvalClaim<E>],
    t: &mut Transcript,
) -> FusedHeadOpening {
    assert_eq!(cw.dev.len(), views.len(), "one weight claim per committed head slice");
    if crate::v4_route::msc_on() {
        // MSC (private weights): the per-head weight claims are closed by linear claims of the
        // masked sum-checks; the fused batch does not run (spec 11.6 (d)).
        let empty = crate::sumcheck_ext::BatchInstancesExtProof { round_polys: Vec::new(), f_finals: Vec::new(), g_finals: Vec::new() };
        return FusedHeadOpening {
            batch: crate::stark::attn::ext::BatchNMultiProofExt { batch: empty },
            open: crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()),
        };
    }
    if crate::v4_route::on() {
        // Version 4: no Ligero root or opening; the fused claim goes to Lambda.
        let bufs: Vec<&crate::gpu_pipeline::DeviceResident<B>> = cw.dev.iter().collect();
        let per: Vec<&[EvalClaim<E>]> = views.iter().map(std::slice::from_ref).collect();
        let (aligned, batch) = reduce::batch_claims_multi(p, &bufs, n_vars, &per, t);
        let rho: Vec<E> =
            (0..n_head_vars(views.len())).map(|_| crate::goldilocks::challenge_goldilocks2(t)).collect();
        let vals: Vec<E> = aligned.iter().map(|c| c.value).collect();
        let mut point = aligned[0].point.clone();
        point.extend_from_slice(&rho);
        crate::v4_route::claim(kind, &point, eq_head_combine(&rho, &vals));
        let open = crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
        return FusedHeadOpening { batch, open };
    }

    pcs.absorb_commitment_root(&cw.c, t);
    let bufs: Vec<&crate::gpu_pipeline::DeviceResident<B>> = cw.dev.iter().collect();
    let per: Vec<&[EvalClaim<E>]> = views.iter().map(std::slice::from_ref).collect();
    let (aligned, batch) = reduce::batch_claims_multi(p, &bufs, n_vars, &per, t);
    let hv = n_head_vars(views.len());
    let rho: Vec<E> =
        (0..hv).map(|_| crate::goldilocks::challenge_goldilocks2(t)).collect();
    let vals: Vec<E> = aligned.iter().map(|c| c.value).collect();
    let mut point = aligned[0].point.clone();
    point.extend_from_slice(&rho);
    // NO completeness assert here. It would read `open_ext`'s returned value
    // against `eq_head_combine(&rho, &vals)`: which is exactly what the
    // verifier checks, so it is redundant with the honest control arm of
    // `fused_opening_binds_every_member`, and it would abort the DISHONEST
    // prover that gate needs in order to execute the forgery at all.
    let (_v, open) = crate::profile::timed("pcs.open", || pcs.open_ext(&cw.prover, &point, t));
    let _ = &vals;
    FusedHeadOpening { batch, open }
}

#[cfg(test)]
fn fused_head_open(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cw: &CommittedHeads,
    n_vars: usize,
    views: &[EvalClaim<E>],
    t: &mut Transcript,
) -> FusedHeadOpening {
    fused_head_open_as(p, pcs, cw, "", n_vars, views, t)
}

/// Reduce a claim on a layer's `x2` to a claim on the layer input `x`, against
/// COMMITTED weights and with no caller claims to fuse: the inference chain.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_half_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &AttnCapture,
    x: &crate::gpu_pipeline::DeviceResident<B>,
    w: &AttnWeights<'_>,
    pubp: &AttnPublic<'_>,
    x2_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, AttnHalfProof) {
    let (c, pr) = prove_attn_half_sound_general(
        p,
        pcs,
        cap,
        x,
        &AttnWeightSide::Committed(w),
        pubp,
        x2_claim,
        &AttnFwdExtras::default(),
        t,
    );
    (c.x, pr)
}

/// [`prove_attn_half_sound`] with the weight side and the caller's extra
/// activation claims as parameters: the shape the TRAINING composition needs.
/// With `Committed` weights and empty extras it IS [`prove_attn_half_sound`],
/// transcript-identical.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_half_sound_general(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &AttnCapture,
    x: &crate::gpu_pipeline::DeviceResident<B>,
    w: &AttnWeightSide<'_>,
    pubp: &AttnPublic<'_>,
    x2_claim: &EvalClaim<E>,
    extras: &AttnFwdExtras<'_>,
    t: &mut Transcript,
) -> (AttnHalfFwdClaims, AttnHalfProof) {
    let d = pubp.dims;
    assert!(
        extras.arity_ok(d.n_q_heads, d.n_kv_heads),
        "attention forward extras must carry one list per head / per kv group"
    );
    let (ns, nm, nd) = (d.n_s_vars, d.n_model_vars, d.n_dim_vars);
    let group = d.n_q_heads / d.n_kv_heads;
    let mut reveal_bytes = 0usize;

    let cwexp = crate::committed_wide_exp::committed_wide_exp_on();
    let tab = cwexp.then(|| {
        crate::committed_wide_exp::TabExp::new(pubp.tables.cfg).unwrap_or_else(|| {
            panic!(
                "ZKML_COMMITTED_WIDE_EXP=1 but {:?} is not tabulable (live range over \
                 MAX_TABULATED_ENTRIES). Falling back to the reveal here would be a silent \
                 arm swap.",
                pubp.tables.cfg
            )
        })
    });

    let shared_alpha = cwexp && crate::committed_wide_exp::wexp_shared_alpha_on();
    // **`HidingPolicy::ACTIVATIONS` IS DEFINED ON THE SHARED-α FUSED ARM ONLY**
    // (every private bundle's arm). On any other arm no commitment carries the
    // class, so a statement declaring it would promise a pad nothing draws.
    // Version 4: the new-design layer path (full,c2p, C2' mode 7, MSC form D) guards the class.
    if crate::v4_route::on() {
        if pubp.hide_activations {
            crate::v4_route::v4_private_path().unwrap_or_else(|e| panic!("{e}"));
        }
    } else {
        assert!(
            !pubp.hide_activations || shared_alpha,
            "HidingPolicy::ACTIVATIONS needs the committed wide-exp's shared-α fused arm \
             (ZKML_COMMITTED_WIDE_EXP=1, ZKML_WEXP_SHARED_ALPHA=1, ZKML_WEXP_FUSED=1) — every private \
             bundle sets all three. On any other arm the class governs no commitment."
        );
    }

    let mut r_ph: Option<crate::nvtx::Range> = None;

    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.x2cast"));
    let (wide_claim, x2_cast) = if zkml_reduction::skel::silu_swap_on() {
        let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::X2, 0, x2_claim, t);
        (c, reduce::CastReduceProof::<Bf16>::skipped())
    } else {
        reduce::cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            p, &cap.x2_wide, &cap.x2_q, ns, nm, pubp.attn_frac, pubp.attn_frac, x2_claim, t,
        )
    };
    reveal_bytes += x2_cast.reveal_bytes;
    // attn = Σ_h attn_h: an N-way split into one claim per head.
    let head_bufs: Vec<&crate::gpu_pipeline::DeviceResident<B>> =
        cap.heads.iter().map(|h| &h.attn_h).collect();
    // S4-01 (exact 0xF6): with a context installed, `head_ats[h]` leaves as `Attn_h(rho) + kappa *
    // m_{X2,h}` and `attn_at` is their sum, formed on the device. No context: the clear splits.
    // The C6 note of the `X2` claim is split into its `x_batch` branch and the 32 `wo_mm[h]` readers.
    let ((x_a, attn_claim), (head_claims, head_ats)) = match reduce::s401::take_x2_checked().unwrap_or_else(|e| panic!("{e}")) {
        Some(c) => {
            use crate::gpu1to1::t39b_c6_notes as c6;
            let out = reduce::s401::split_attn_masked(p, &head_bufs, ns, nm, &wide_claim, c.kappa, &c.masks, t)
                .unwrap_or_else(|e| panic!("{e}"));
            c6::c6_split_x2_at(c6::c6_stmt(), c6::c6_cur_layer(), &wide_claim, &out.0 .1, &out.1 .1, c.kappa, &c.masks)
                .unwrap_or_else(|e| panic!("{e}"));
            out
        }
        None => {
            let (x_a, attn_claim) = reduce::split_sum_claim(p, &cap.attn, ns, nm, &wide_claim, t);
            let hc = reduce::split_sum_n(p, &head_bufs, ns, nm, &attn_claim, t);
            ((x_a, attn_claim), hc)
        }
    };

    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.prep"));
    let mut n1_claims: Vec<EvalClaim<E>> = Vec::new();
    let mut heads = Vec::with_capacity(cap.heads.len());
    let (mut wq_views, mut wo_views) =
        (Vec::with_capacity(d.n_q_heads), Vec::with_capacity(d.n_q_heads));
    // GQA: the query heads of a kv group each produce a claim about the SAME K
    // and V buffers, at different points. Collect them here and discharge the
    // shared chain ONCE per group below.
    let mut k_claims: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); d.n_kv_heads];
    let mut v_claims: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); d.n_kv_heads];

    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.wexp_pre"));
    let mut wexp_wits: Vec<(crate::committed_wide_exp::WexpParams, crate::committed_wide_exp::WexpWitness)> =
        Vec::new();
    if let (Some(tab), true) = (&tab, shared_alpha) {
        let s = 1usize << ns;
        let witness_par = crate::committed_wide_exp::wexp_witness_par_on();
        for hc in cap.heads.iter() {
            let scaled_h = p.materialize_secret(&hc.scaled);
            for &blk in &causal_blocks(ns, nd) {
                let (nrv, ncv, row_lo) = blk;
                let (b_rows, b_cols) = (1usize << nrv, 1usize << ncv);
                let owned: Vec<B> = if b_cols == s {
                    Vec::new()
                } else {
                    (0..b_rows)
                        .flat_map(|r| {
                            let o = (row_lo + r) * s;
                            scaled_h[o..o + b_cols].iter().copied()
                        })
                        .collect()
                };
                let sub: &[B] = if b_cols == s {
                    &scaled_h[row_lo * s..(row_lo + b_rows) * s]
                } else {
                    &owned
                };
                let wp = crate::committed_wide_exp::WexpParams {
                    n_row_vars: nrv,
                    n_col_vars: ncv,
                    mask: block_mask(nd, row_lo),
                    n_dim_vars: nd,
                    cfg: pubp.tables.cfg,
                };
                let (s_max, rho) = crate::stark::wide_exp_ext::block_witness(
                    sub, nrv, ncv, wp.mask, &pubp.tables.cfg,
                );
                let wit = match crate::gpu1to1_hook!(
                    A1a,
                    "H16a:a1a.witness",
                    crate::gpu1to1::a1a::hook_build_witness(&wp, tab, &s_max, &rho)
                ) {
                    Some(w) => w,
                    None => crate::profile::timed("cwexp.build_witness", || {
                        if witness_par {
                            let k = crate::committed_wide_exp::WEXP_WITNESS_CHUNK_LOG
                                .min(nrv.saturating_sub(1));
                            crate::committed_wide_exp::build_witness_rows(&wp, tab, &s_max, &rho, k)
                        } else {
                            crate::committed_wide_exp::build_witness(&wp, tab, &s_max, &rho)
                        }
                    })
                    .expect("an honest block is inside the derived residual span"),
                };
                wexp_wits.push((wp, wit));
            }
        }
    }
    let staged: Vec<crate::committed_wide_exp::StagedWexpBlock<'_>> = wexp_wits
        .iter()
        .map(|(wp, wit)| {
            crate::profile::timed("arg.wide_exp", || {
                crate::committed_wide_exp::stage_wexp_block(
                    wp, wit, t, pubp.private_run, pubp.hide_activations,
                )
                    .expect("an honest staged block commits")
            })
        })
        .collect();
    let (wexp_shared, mut wexp_sides) = match (&tab, shared_alpha) {
        (Some(tab), true) => {
            let hib = crate::committed_wide_exp::hi_bits(
                tab.live_bits,
                crate::committed_wide_exp::rho_span_bits(nd, pubp.tables.cfg.frac_bits),
            )
            .expect("a provable shape has a high position");
            // `B` FROM PUBLIC SHAPE, the verifier's own screen.
            let n_blocks = causal_blocks(ns, nd).len() * cap.heads.len();
            let sl = crate::profile::timed("arg.wide_exp", || {
                crate::committed_wide_exp::prove_wexp_shared_lookup(
                    tab,
                    hib,
                    &staged,
                    n_blocks,
                    t,
                    pubp.private_run,
                )
                    .expect("the honest layer's shared lookup proves")
            });
            (Some(sl.shared), sl.sides.into_iter().map(Some).collect::<Vec<_>>())
        }
        _ => (None, Vec::new()),
    };
    let mut wexp_ix = 0usize;
    let full = zkml_reduction::skel::stages().full;
    assert!(
        !full || (tab.is_none() && !crate::committed_requant::committed_requant_on()),
        "ZKML_SKEL=full runs on the port's reveal arms only"
    );

    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.heads"));
    for (h, hc) in cap.heads.iter().enumerate() {
        let mut r_hp: Option<crate::nvtx::Range> = None;
        let g = h / group;
        let kv = &cap.kv[g];
        // The skeleton's LogUp* exp at its one head: witness and `D_b` first.
        #[cfg(feature = "skel")]
        let skel_exp = (zkml_reduction::skel::stages().exp && h == zkml_reduction::skel::EXP_HEAD)
            .then(|| {
                crate::skel::prepare_exp_site(
                    p, h, ns, nd, &pubp.tables.cfg, &hc.scaled, &cap.mask, &hc.exp, &hc.denom, t,
                )
            });
        #[cfg(not(feature = "skel"))]
        let skel_exp: Option<std::convert::Infallible> = None;

        r_hp.take();
        r_hp = Some(crate::nvtx::range("hd.req"));
        let creq_p = crate::committed_requant::committed_requant_on().then(|| {
            let ceiling =
                crate::stark::wide_exp_ext::denominator_ceiling(1usize << ns, &pubp.tables.cfg)
                    .expect("a provable shape has a denominator ceiling");
            crate::committed_requant::attn_params(pubp.avn.unwrap_or(pubp.attn_frac), ceiling)
                .unwrap_or_else(|| {
                    panic!(
                        "ZKML_COMMITTED_REQUANT=1 but out_frac={} ceiling={ceiling} is not an \
                         argument-supported ReqParams. Falling back to the reveal here would be \
                         a silent arm swap.",
                        pubp.avn.unwrap_or(pubp.attn_frac)
                    )
                })
        });
        #[cfg(feature = "skel")]
        let skel_req = zkml_reduction::skel::stages().requant && h == zkml_reduction::skel::REQ_HEAD;
        #[cfg(not(feature = "skel"))]
        let skel_req = false;
        r_hp.take();
        r_hp = Some(crate::nvtx::range("hd.requant"));
        let (av_claim, requant, requant_c, wo_mm) = match pubp.avn {
            Some(_) if full => {
                let (avn_claim, wo_claim, wo_mm) =
                    reduce::matmul_reduce_v4(p, &hc.av_norm, w.wo(h), ns, nd, nm, &head_claims[h], t, "wo", Some((h, 32)));
                wo_views.push(wo_claim);
                let av_claim = fullp::p_req(h, &avn_claim, t);
                (av_claim, crate::stark::requant_ext::SoftmaxRequantProofExt { z: Vec::new() }, None, wo_mm)
            }
            None if full => {
                let num_claim = fullp::p_req(h, &head_claims[h], t);
                let (av_claim, wo_claim, wo_mm) =
                    reduce::matmul_reduce_v4(p, &hc.av, w.wo(h), ns, nd, nm, &num_claim, t, "wo", Some((h, 32)));
                wo_views.push(wo_claim);
                (av_claim, crate::stark::requant_ext::SoftmaxRequantProofExt { z: Vec::new() }, None, wo_mm)
            }
            Some(avn) if skel_req => {
                let (avn_claim, wo_claim, wo_mm) =
                    reduce::matmul_reduce_v4(p, &hc.av_norm, w.wo(h), ns, nd, nm, &head_claims[h], t, "wo", Some((h, 32)));
                wo_views.push(wo_claim);
                let (av_claim, requant, requant_c) = skel_requant(
                    pcs, h, &hc.num_int, &hc.denom, avn, pubp.num_fracs[h], ns, nd,
                    zkml_verifier::fasr_next::REQ_ORDER_AVN, &avn_claim, t,
                );
                (av_claim, requant, requant_c, wo_mm)
            }
            None if skel_req => {
                let (num_claim, requant, requant_c) = skel_requant(
                    pcs, h, &hc.num_int, &hc.denom, pubp.attn_frac, pubp.num_fracs[h], ns, nm,
                    zkml_verifier::fasr_next::REQ_ORDER_NONE, &head_claims[h], t,
                );
                let (av_claim, wo_claim, wo_mm) =
                    reduce::matmul_reduce_v4(p, &hc.av, w.wo(h), ns, nd, nm, &num_claim, t, "wo", Some((h, 32)));
                wo_views.push(wo_claim);
                (av_claim, requant, requant_c, wo_mm)
            }
            Some(avn) => {
                let (avn_claim, wo_claim, wo_mm) =
                    reduce::matmul_reduce_v4(p, &hc.av_norm, w.wo(h), ns, nd, nm, &head_claims[h], t, "wo", Some((h, 32)));
                wo_views.push(wo_claim);
                let (av_claim, requant, requant_c) = requant_arm(
                    creq_p.as_ref(), &hc.num_int, &hc.denom, &hc.denom_field, avn,
                    pubp.num_fracs[h], ns, nd, &avn_claim, t, pubp.private_run,
                    pubp.hide_activations,
                );
                (av_claim, requant, requant_c, wo_mm)
            }
            None => {
                let (num_claim, requant, requant_c) = requant_arm(
                    creq_p.as_ref(), &hc.num_int, &hc.denom, &hc.denom_field, pubp.attn_frac,
                    pubp.num_fracs[h], ns, nm, &head_claims[h], t, pubp.private_run,
                    pubp.hide_activations,
                );
                // num = av·Wo  →  av-claim + Wo-claim.
                let (av_claim, wo_claim, wo_mm) =
                    reduce::matmul_reduce_v4(p, &hc.av, w.wo(h), ns, nd, nm, &num_claim, t, "wo", Some((h, 32)));
                wo_views.push(wo_claim);
                (av_claim, requant, requant_c, wo_mm)
            }
        };
        // Count what `stark::requant_ext::absorb` actually hashes: ONE field
        // element per element (the recombination `z`; it was three: `q`,
        // `rem_sign` and `rem_mag`, the sign costing a whole element to carry a
        // bit) plus the per-row `d_int` and the two scalars `out_frac ‖ n_vars`,
        // each in the transcript's canonical `FE_BYTES` encoding. Self-trues off
        // the proof, like the `wide_exp` line below.
        // On the committed arm `z` is empty, so this self-trues to the `O(S)`
        // denominators and the two scalars: the whole `S × d_model` plaintext
        // activation channel is gone from the count because it is gone.
        reveal_bytes += (requant.z.len() + hc.denom.len() + 2) * crate::stark::requant_ext::FE_BYTES;

        // av = exp·V  →  exp-claim + V-claim.
        r_hp.take();
        r_hp = Some(crate::nvtx::range("hd.av_exp"));
        let (exp_claim, v_claim, av_mm) =
            reduce::matmul_reduce_port(p, &hc.exp, &kv.v, ns, ns, nd, &av_claim, t, "av_mm");
        let skel_blk: Option<Vec<EvalClaim<E>>> = match skel_exp {
            #[cfg(feature = "skel")]
            Some(prep) => Some(crate::skel::prove_exp_site(
                pcs,
                prep,
                h,
                ns,
                nd,
                &pubp.tables.cfg,
                crate::stark::wide_exp_ext::denominator_ceiling(1usize << ns, &pubp.tables.cfg)
                    .and_then(|m| u64::try_from(m).ok())
                    .expect("a provable shape has a u64 denominator ceiling"),
                &exp_claim,
                t,
            )),
            _ => None,
        };

        r_hp.take();
        r_hp = Some(crate::nvtx::range("hd.scores_setup"));
        let scaled_h = if shared_alpha || full {
            crate::gpu_pipeline::MaterializedSecret::empty()
        } else {
            p.materialize_secret(&hc.scaled)
        };
        let s = 1usize << ns;
        let c_inv = crate::goldilocks::lift(pubp.c_scale.inverse().expect("c_scale != 0"));
        let blocks = causal_blocks(ns, nd);
        let mut wide_exp = Vec::with_capacity(blocks.len());
        let mut wide_exp_c = Vec::new();
        let mut scores_mms = Vec::with_capacity(blocks.len());
        let mut q_blk: Vec<EvalClaim<E>> = Vec::with_capacity(blocks.len());
        if full {
            // The exp unit; each block's scores matmul runs inside it (R-f (1)).
            let mut blk_fn = |b: usize, bc: &EvalClaim<E>, t: &mut Transcript| {
                let blk = blocks[b];
                let point = block_point(ns, blk, &bc.point);
                let mask_at = causal_mask_mle(ns, &point);
                let scores_claim = EvalClaim { point, value: (bc.value - mask_at) * c_inv };
                fullp::e5_scores_mm_in(h, b, c_inv, &scores_claim);
                let (q_claim, kt_claim, scores_mm) =
                    reduce::matmul_reduce_port(p, &hc.q, &kv.kt, ns, nd, ns, &scores_claim, t, "scores_mm");
                scores_mms.push(scores_mm);
                q_blk.push(q_claim);
                k_claims[g].push(EvalClaim {
                    point: transpose_point(&kt_claim.point, ns),
                    value: kt_claim.value,
                });
            };
            fullp::p_exp(h, &exp_claim, t, &mut blk_fn);
        }
        r_hp.take();
        r_hp = Some(crate::nvtx::range("hd.blocks"));
        for (bi, &blk) in blocks.iter().enumerate().filter(|_| !full) {
            let (nrv, ncv, row_lo) = blk;

            if shared_alpha {
                let ix = wexp_ix;
                wexp_ix += 1;
                let (sides, zetas) =
                    wexp_sides[ix].take().expect("one witness side per instance per staged block");
                let st = &staged[ix];
                let (sub_pt, _w) = block_subpoint(ns, blk, &exp_claim.point);
                // The finish reads only `.point`; the verifier derives the value.
                let value = if crate::runtime::flag("ZKML_WEXP_SKIP_DEAD_FOLD") {
                    E::from(0u64)
                } else {
                    crate::sumcheck_ext::eval_base_at_ext(
                        &st.wit.cols[crate::committed_wide_exp::C_E],
                        &sub_pt,
                    )
                };
                let bclaim = EvalClaim { point: sub_pt, value };
                let (blk_claim, _d, cp) = crate::profile::timed("arg.wide_exp", || {
                    crate::committed_wide_exp::prove_wexp_block_finish(
                        st,
                        tab.as_ref().expect("the shared arm implies the committed arm"),
                        crate::committed_wide_exp::WexpLookup::FTreeShared(sides),
                        &zetas,
                        &bclaim,
                        t,
                    )
                    .expect("the honest committed block proves")
                });
                reveal_bytes += cp.denom.len() * 8;
                wide_exp_c.push(cp);
                let point = block_point(ns, blk, &blk_claim.point);
                let mask_at = crate::profile::timed("arg.mask_eval", || {
                    match crate::gpu1to1_hook!(
                        A7,
                        "H15a:a7.causal",
                        crate::gpu1to1::a7::hook_causal_mask(ns, &point)
                    ) {
                        Some(v) => v,
                        None => causal_mask_mle(ns, &point),
                    }
                });
                let scores_claim =
                    EvalClaim { point, value: (blk_claim.value - mask_at) * c_inv };
                let (q_claim, kt_claim, scores_mm) =
                    reduce::matmul_reduce_port(p, &hc.q, &kv.kt, ns, nd, ns, &scores_claim, t, "scores_mm");
                scores_mms.push(scores_mm);
                q_blk.push(q_claim);
                k_claims[g].push(EvalClaim {
                    point: transpose_point(&kt_claim.point, ns),
                    value: kt_claim.value,
                });
                continue;
            }
            let (b_rows, b_cols) = (1usize << nrv, 1usize << ncv);
            // A full-width block is already contiguous in `scaled_h`: borrow it.
            // Only the narrow blocks (which are the SMALL ones) are gathered.
            let owned: Vec<B> = if b_cols == s {
                Vec::new()
            } else {
                crate::profile::timed("arg.wide_exp", || {
                    (0..b_rows)
                        .flat_map(|r| {
                            let o = (row_lo + r) * s;
                            scaled_h[o..o + b_cols].iter().copied()
                        })
                        .collect()
                })
            };
            let sub: &[B] = if b_cols == s {
                &scaled_h[row_lo * s..(row_lo + b_rows) * s]
            } else {
                &owned
            };

            let blk_claim = match (&skel_blk, &tab) {
                // The skeleton's exp proved this block's score claim already.
                (Some(sc), _) => sc[bi].clone(),
                (None, None) => {
                    let (blk_claim, we) = crate::profile::timed("arg.wide_exp", || {
                        prove_wide_exp_block_ext(
                            sub, nrv, ncv, block_mask(nd, row_lo), pubp.tables, t,
                        )
                    });

                    reveal_bytes += we.rho.len() * 8 + we.s_max.len() * 8;
                    wide_exp.push(we);
                    blk_claim
                }
                // THE COMMITTED ARM. Same witness, from the same body the reveal
                // uses (`block_witness`), so the two arms cannot disagree about
                // `(s_max, rho)`.
                (None, Some(tab)) => crate::profile::timed("arg.wide_exp", || {
                    let wp = crate::committed_wide_exp::WexpParams {
                        n_row_vars: nrv,
                        n_col_vars: ncv,
                        mask: block_mask(nd, row_lo),
                        n_dim_vars: nd,
                        cfg: pubp.tables.cfg,
                    };
                    let (s_max, rho) = crate::stark::wide_exp_ext::block_witness(
                        sub, nrv, ncv, wp.mask, &pubp.tables.cfg,
                    );
                    let wit = match crate::gpu1to1_hook!(
                        A1a,
                        "H16b:a1a.witness",
                        crate::gpu1to1::a1a::hook_build_witness(&wp, tab, &s_max, &rho)
                    ) {
                        Some(w) => w,
                        None => crate::committed_wide_exp::build_witness(&wp, tab, &s_max, &rho)
                            .expect("an honest block is inside the derived residual span"),
                    };
                    // The whole-matrix exp claim, RESTRICTED to this block. The
                    // verifier derives the same sub-point and the same public
                    // weight (`block_subpoint`) and meets `exp_claim` with the
                    // weighted sum of the blocks' own `e` openings: which is
                    // what replaces the reveal path's dense `eval_base_at_ext`
                    // over a reconstructed `e_pub`.
                    let (sub_pt, _w) = block_subpoint(ns, blk, &exp_claim.point);
                    let value = crate::sumcheck_ext::eval_base_at_ext(
                        &wit.cols[crate::committed_wide_exp::C_E],
                        &sub_pt,
                    );
                    let bclaim = EvalClaim { point: sub_pt, value };
                    let (blk_claim, _d, cp) = crate::committed_wide_exp::prove_from_witness(
                        &wp, tab, &wit, &bclaim, t, pubp.private_run,
                    )
                    .expect("the honest committed block proves");
                    // What still crosses the wire in the clear is `O(S)`, not
                    // `O(S²)`: the per-row `denom`, and since `s_max` was
                    // committed (`wire::VERSION` 11) that is ALL of it. The `S²`
                    // residual is committed, which is the whole point of the arm.
                    reveal_bytes += cp.denom.len() * 8;
                    wide_exp_c.push(cp);
                    blk_claim
                }),
            };

            // The block's claim IS a claim on the full `s × s` scaled matrix at
            // the point whose fixed bits are the block's own index bits.
            let point = block_point(ns, blk, &blk_claim.point);
            // scaled = scores·c + mask (PUBLIC affine): invert on the claim
            // value. O(ns) CLOSED-FORM MLE of the PUBLIC mask (was an O(seq²)
            // dense evaluation of a materialized `s × s` table). Bit-exact
            // against it: see `causal_mask_mle`. Still needed per block: the
            // cover's diagonal blocks straddle the mask.
            let mask_at = crate::profile::timed("arg.mask_eval", || {
                match crate::gpu1to1_hook!(A7, "H15b:a7.causal", crate::gpu1to1::a7::hook_causal_mask(ns, &point)) {
                    Some(v) => v,
                    None => causal_mask_mle(ns, &point),
                }
            });
            let scores_claim =
                EvalClaim { point, value: (blk_claim.value - mask_at) * c_inv };

            // scores = Q·Kᵀ  →  Q-claim + Kᵀ-claim. Full arity on both sides:
            // the block only fixes bits of the point, not the buffers.
            let (q_claim, kt_claim, scores_mm) =
                reduce::matmul_reduce_port(p, &hc.q, &kv.kt, ns, nd, ns, &scores_claim, t, "scores_mm");
            scores_mms.push(scores_mm);
            q_blk.push(q_claim);
            // Kᵀ → K is a free point swap; the K and V claims are DEFERRED to
            // the per-group chain below.
            k_claims[g].push(EvalClaim {
                point: transpose_point(&kt_claim.point, ns),
                value: kt_claim.value,
            });
        }

        // FUSE the per-block Q claims, and MEET the caller's (the backward's, in
        // the training chain). Both sides derive `blocks.len()` from `ns`, so the
        // `join_extra` arity branch is public on both.
        r_hp.take();
        r_hp = Some(crate::nvtx::range("hd.q_join"));
        let mut q_extra: Vec<EvalClaim<E>> = q_blk[1..].to_vec();
        q_extra.extend_from_slice(extras.q_of(h));
        let (q_claim, q_join) = crate::resident::mlp::sound::join_extra_at(
            p, &hc.q, ns + nd, q_blk[0].clone(), &q_extra, t, "q_join",
        );

        // Q = fp8(rope(q_pre)); q_pre = n1·Wq.
        let (q_roped_claim, q_cast) = if full {
            let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::Q_ROPED, h as u16, &q_claim, t);
            (c, reduce::CastReduceProof::<Fp8>::skipped())
        } else {
            reduce::cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible, p, &hc.q_roped, &hc.q_q, ns, nd,
                pubp.rope_out_frac, pubp.rope_out_frac, &q_claim, t,
            )
        };
        reveal_bytes += q_cast.reveal_bytes;
        r_hp.take();
        r_hp = Some(crate::nvtx::range("hd.rope_q"));
        let (q_pre_claim, q_rope) =
            crate::profile::timed("arg.rope", || {
                reduce::rope_masked::rope_port_arm(
                    p, &hc.q_pre, pubp.rope_c, pubp.rope_s, ns, nd, &q_roped_claim, t, "q_rope",
                )
            })
            .unwrap_or_else(|e| panic!("q_rope port arm refused: {e}"));
        let (n1_q, wq_claim, q_mm) =
            reduce::matmul_reduce_v4(p, &cap.n1_op, w.wq(h), ns, nm, nd, &q_pre_claim, t, "wq", Some((h, 32)));
        wq_views.push(wq_claim);
        n1_claims.push(n1_q);

        // The V claim is DEFERRED to the per-group chain below (it is a claim
        // about a buffer this head shares with the rest of its GQA group); the
        // K claims were pushed per block inside the cover loop above.
        v_claims[g].push(v_claim);

        heads.push(HeadProof {
            requant, requant_c, wo_mm, av_mm, wide_exp, wide_exp_c, scores_mm: scores_mms,
            q_join, q_cast, q_rope, q_mm,
        });
    }

    // The SHARED K/V chain, once per kv group: join the group's claims, then walk
    // back through the cast / RoPE / projection exactly as a single head would.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.kv"));
    let mut kv_proofs = Vec::with_capacity(d.n_kv_heads);
    let (mut wk_views, mut wv_views) =
        (Vec::with_capacity(d.n_kv_heads), Vec::with_capacity(d.n_kv_heads));
    for (g, kv) in cap.kv.iter().enumerate() {
        // MEET the caller's `K` claims: they extend the group's own fan-in list.
        k_claims[g].extend_from_slice(extras.k_of(g));
        let (k_claim, k_batch) = join_claims(p, &kv.k, ns + nd, &k_claims[g], t, "k_batch");
        let (k_roped_claim, k_cast) = if full {
            let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::K, g as u16, &k_claim, t);
            (c, reduce::CastReduceProof::<Fp8>::skipped())
        } else {
            reduce::cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible, p, &kv.k_roped, &kv.k_q, ns, nd,
                pubp.rope_out_frac, pubp.rope_out_frac, &k_claim, t,
            )
        };
        reveal_bytes += k_cast.reveal_bytes;
        let (k_pre_claim, k_rope) =
            crate::profile::timed("arg.rope", || {
                reduce::rope_masked::rope_port_arm(
                    p, &kv.k_pre, pubp.rope_c, pubp.rope_s, ns, nd, &k_roped_claim, t, "k_rope",
                )
            })
            .unwrap_or_else(|e| panic!("k_rope port arm refused: {e}"));
        let (n1_k, wk_claim, k_mm) =
            reduce::matmul_reduce_v4(p, &cap.n1_op, w.wk(g), ns, nm, nd, &k_pre_claim, t, "wk", Some((g, 8)));
        wk_views.push(wk_claim);
        n1_claims.push(n1_k);

        v_claims[g].extend_from_slice(extras.v_of(g));
        let (v_claim, v_batch) = join_claims(p, &kv.v, ns + nd, &v_claims[g], t, "v_batch");
        let (v_pre_claim, v_cast) = if full {
            let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::V, g as u16, &v_claim, t);
            (c, reduce::CastReduceProof::<Fp8>::skipped())
        } else {
            reduce::cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible, p, &kv.v_pre, &kv.v_q, ns, nd,
                pubp.v_pre_frac, pubp.v_pre_frac, &v_claim, t,
            )
        };
        reveal_bytes += v_cast.reveal_bytes;
        let (n1_v, wv_claim, v_mm) =
            reduce::matmul_reduce_v4(p, &cap.n1_op, w.wv(g), ns, nm, nd, &v_pre_claim, t, "wv", Some((g, 8)));
        wv_views.push(wv_claim);
        n1_claims.push(n1_v);

        kv_proofs.push(KvGroupProof { k_batch, k_cast, k_rope, k_mm, v_batch, v_cast, v_mm });
    }

    // **THE BATCHED WEIGHT OPENINGS**: 2·n_q + 2·n_kv openings become FOUR, one
    // per projection, over its fused commitment. Order `wq, wo, wk, wv`; the
    // verifier's mirror is the matching four lines of
    // `verify_attn_half_sound_general`.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.wopen"));
    let w_open = match w {
        AttnWeightSide::Committed(cw) => Some(FusedWeightOpenings {
            wq: fused_head_open_as(p, pcs, cw.wq, "wq", nm + nd, &wq_views, t),
            wo: fused_head_open_as(p, pcs, cw.wo, "wo", nd + nm, &wo_views, t),
            wk: fused_head_open_as(p, pcs, cw.wk, "wk", nm + nd, &wk_views, t),
            wv: fused_head_open_as(p, pcs, cw.wv, "wv", nm + nd, &wv_views, t),
        }),
        AttnWeightSide::Virtual(_) => None,
    };

    // Fuse every n1 claim (plus the caller's), then push through the fp8 cast and
    // the RMSNorm.
    n1_claims.extend_from_slice(extras.n1);
    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.n1"));
    let mut r_n1: Option<crate::nvtx::Range> = Some(crate::nvtx::range("n1.batch"));
    let (n1_claim, n1_batch) = reduce::batch_claims_at(p, &cap.n1_op, ns + nm, &n1_claims, t, "n1_batch");

    r_n1.take();
    r_n1 = Some(crate::nvtx::range("n1.skel_cast"));
    #[cfg(feature = "skel")]
    let skel = zkml_reduction::skel::stages().cast.then(|| {
        crate::skel::prove_cast_site(
            p,
            pcs,
            zkml_verifier::fasr_next::cast_kind::N1_WIDE,
            0,
            &cap.n1_wide,
            &cap.n1_q,
            ns + nm,
            pubp.n1_frac,
            &n1_claim,
            t,
        )
    });
    #[cfg(not(feature = "skel"))]
    let skel: Option<EvalClaim<E>> = None;
    r_n1.take();
    r_n1 = Some(crate::nvtx::range("n1.full"));
    // Part F: the layer opening waits for n1_norm and x_batch, the last 2 port units.
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    let defer_finish = full && reduce::part_f_now();
    #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
    let defer_finish = false;
    let full_n1 = full.then(|| {
        // The layer's last unit, then its epilogue and deferred openings.
        let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::N1_WIDE, 0, &n1_claim, t);
        let _rf = crate::nvtx::range("n1.p_finish");
        // MEM-P cut (a): the capture has no reader left but `x` (flag off: no-op).
        #[cfg(feature = "cuda_kernels")]
        if crate::resident::early_free::on() {
            crate::resident::early_free::before_p_finish(cap);
        }
        if !defer_finish {
            fullp::p_finish(pcs, t);
        }
        c
    });
    let skel = full_n1.or(skel);
    r_n1.take();
    r_n1 = Some(crate::nvtx::range("n1.cast_arm"));
    let (n1_wide_claim, n1_cast) = match skel {
        // The exact cast replaced this site; the port's field is a placeholder.
        Some(c) => (c, reduce::CastReduceProof::<Fp8>::skipped()),
        None => reduce::cast_reduce_scaled::<Fp8>(
            reduce::CastSite::CommittedEligible,
            p,
            &cap.n1_wide,
            &cap.n1_q,
            ns,
            nm,
            pubp.n1_frac,
            pubp.n1_frac,
            &n1_claim,
            t,
        ),
    };
    reveal_bytes += n1_cast.reveal_bytes;
    r_n1.take();
    r_n1 = Some(crate::nvtx::range("n1.rowscale"));
    let (x_b, n1_norm) = reduce::rowscale_reduce_site(
        p,
        x,
        pubp.attn_r,
        pubp.rowscale,
        ns,
        nm,
        &n1_wide_claim,
        t,
        "n1_norm",
    );

    r_n1.take();
    r_n1 = Some(crate::nvtx::range("n1.cert"));
    let mut x_all = vec![x_a, x_b];

    let n1_rowscale_cert = if crate::rowscale_certify::rowscale_cert_version() >= 1 {
        let rms = crate::rowscale_certify::site_params(nm, pubp.x_frac, pubp.attn_r)
            .expect("the site's public row scale is a vector of positive dyadics");
        let (x_cert, cert) = crate::rowscale_certify::prove_rowscale_certificate(p, x, &rms, ns, t);
        x_all.push(x_cert);
        Some(cert)
    } else {
        None
    };
    x_all.extend_from_slice(extras.x);
    r_n1.take();
    r_ph.take();
    r_ph = Some(crate::nvtx::range("prv.attn.xbatch"));
    let (x_claim, x_batch) = reduce::batch_claims_at(p, x, ns + nm, &x_all, t, "x_batch");
    if defer_finish {
        fullp::p_finish(pcs, t);
    }
    r_ph.take();
    (
        AttnHalfFwdClaims { x: x_claim, wq: wq_views, wo: wo_views, wk: wk_views, wv: wv_views },
        AttnHalfProof {
            x2_cast, attn_at: attn_claim.value, head_ats, heads, wexp_shared, kv: kv_proofs,
            w_open, n1_batch,
            n1_cast, n1_norm, n1_rowscale_cert,
            x_batch, reveal_bytes,
        },
    )
}
