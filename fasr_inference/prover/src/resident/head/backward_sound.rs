use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::stark::norm::RmsNormParams;
use crate::stark::train::ext::{
    prove_ce_grad_ext, verify_ce_grad_ext, BackwardMatmulProofExt, CeGradProofExt,
    DrmsNormMatrixProofExt, SgdUpdateProofExt,
};
use crate::transcript::Transcript;
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Log2 dims of the LM head.
#[derive(Clone, Copy, Debug)]
pub struct HeadBwdDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// PUBLIC parameters: the resident twin of
/// `stark::model::backward_ext::ModelHeadBwdSgdVerify`. Prover and verifier take
/// the identical struct, so nothing can drift between them.
///
/// Note there is deliberately NO `rf` field: the forward row scale is derived
/// from the d-RMSNorm certificate (see the module doc and [`certified_rf`]).
pub struct HeadBwdPublic<'a> {
    pub dims: HeadBwdDims,
    pub rms: RmsNormParams,
    pub lr: B,
    /// `logits_real = logits_prod · 2^-s_w` (the fp8 per-tensor unembed scale).
    pub s_w: i32,
    /// Fractional bits of the fp32 master.
    pub master_frac: u32,

    pub token_ids: &'a [usize],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub softmax_frac: u32,
    pub tables: &'a WideExpTables<B>,

    pub fuse_tie: bool,
}

/// The RESIDENT witness. Every O(2ⁿ) object is a device handle; the only host
/// slice is the fp8 shadow's dyadic values, which the cast reveal forces
/// host-side anyway.
pub struct HeadBwdWitness<'a> {
    /// `S × dm`: the committed final residual activation (the anchor).
    pub x_final: &'a DeviceResident<B>,
    /// `S × dm`: `diag(r)·x_final`, the RMSNorm output the unembed consumed.
    pub nf: &'a DeviceResident<B>,
    /// `S × dm`: the gradient w.r.t. `nf`.
    pub grad_nf: &'a DeviceResident<B>,
    /// `S × V`: the gradient w.r.t. the unembed matmul output.
    pub grad_logits_prod: &'a DeviceResident<B>,
    /// `dm × V`: the fp8 shadow's FIELD view (stays virtual, never committed).
    pub wunemb_fp8: &'a DeviceResident<B>,
    /// `dm × V`: the same shadow's dyadic values (the cast reveal's target side).
    pub wunemb_fp8_vals: &'a [Fp8],
    /// `dm × V`: the committed fp32 master.
    pub master_unemb: &'a DeviceResident<B>,
    /// `dm × V`: `nfᵀ·grad_logits_prod`.
    pub grad_w_unemb: &'a DeviceResident<B>,
    /// `S × V`: the TRUE logits (`logits_prod · 2^-s_w`). See gap #12 above.
    pub logits_real: &'a DeviceResident<B>,
}

pub struct HeadBwdSgdProof {
    pub drms: DrmsNormMatrixProofExt,
    pub mm_bwd: reduce::MatmulBtReduceProof,
    pub sgd: SgdUpdateProofExt,
    pub bwd_wg: BackwardMatmulProofExt,
    pub glp_batch: reduce::BatchClaimsProof,
    pub ce: CeGradProofExt,
    pub mm_fwd: reduce::MatmulReduceProof,
    pub nf_batch: reduce::BatchClaimsProof,
    pub fwd_norm: reduce::RowscaleReduceProof,
    pub x_batch: reduce::BatchClaimsProof,
    /// The fused master tie: `None` exactly when `HeadBwdPublic::fuse_tie` is
    /// false, i.e. when the caller took the views and owes the tie itself.
    pub cast: Option<crate::cast::CastProof<B, Fp8>>,
    /// Bytes this unit's reveal-based sub-arguments move D→H. Accounted, not
    /// ledgered: same convention as `resident::attn::sound` / `resident::mlp::sound`.
    pub reveal_bytes: usize,
}

/// What the head backward-SGD reduces to.
pub struct HeadBwdOutcome {
    /// The committed final-activation anchor.
    pub x_final_claim: EvalClaim<E>,
    /// The `W_unemb` master-claim LIST: the fused tie's claims at ρ (one per fp8
    /// view, replicated) plus the SGD split's claim at the `W_unemb'` point. The
    /// caller opens the ONE committed master at every one of them.
    ///
    /// Under `fuse_tie = false` this is ONLY the SGD split: the fused-tie claims
    /// do not exist yet, because the caller has not paid the tie.
    pub master_claims: Vec<EvalClaim<E>>,
    /// The fp8 shadow view claims this unit raised, in a FIXED order
    /// (`{backward matmul, forward matmul}`), returned unfused when
    /// `HeadBwdPublic::fuse_tie` is false and EMPTY when it is true (they were
    /// spent on the tie). The caller must carry every one of them into its own
    /// fused tie; dropping one leaves this unit multiplying by an untied matrix
    /// with every other check still passing.
    pub fp8_views: Vec<EvalClaim<E>>,
    /// The claim the CE gradient closes the loss onto: discharged by the forward
    /// matmul, and the gap-#12 witness that no placeholder was proven.
    pub logits_real_claim: EvalClaim<E>,
    pub proof: HeadBwdSgdProof,
}

/// Verifier output: the same items, re-derived.
pub struct HeadBwdVerified {
    pub x_final_claim: EvalClaim<E>,
    pub master_claims: Vec<EvalClaim<E>>,
    /// See [`HeadBwdOutcome::fp8_views`].
    pub fp8_views: Vec<EvalClaim<E>>,
    pub logits_real_claim: EvalClaim<E>,
}

/// Multiply a claim by the public `2^s` (undo a forward `2^-s` unscale): the
/// resident copy of `stark::model::backward_ext::unscale_ext`, which is private.
#[inline]
fn unscale(c: EvalClaim<E>, s: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * crate::goldilocks::lift(crate::wide::pow2::<B>(s)), point: c.point }
}

pub fn certified_rf(drms: &DrmsNormMatrixProofExt, rms: &RmsNormParams) -> Option<Vec<B>> {
    if !rms.is_admissible() {
        return None;
    }
    Some(
        drms.r_magnitude
            .iter()
            .map(|&m| crate::wide::fixed_point_to_field::<B>(false, m, rms.r_frac))
            .collect(),
    )
}

/// Per-row `Σexp` reveal (`u128`) + per-element requant `(q, rem)` reveal.
const CE_DENOM_BYTES: usize = 16;

/// Prove the resident head backward-SGD soundly.
///
/// Consumes a `grad_x_final` claim (from the spine below) and a `W_unemb'` claim
/// (from the committed post-update weight), emits the `x_final` anchor, the
/// `W_unemb` master-claim list, and the `logits_real` claim the CE gradient
/// closed the loss onto.
pub fn prove_head_bwd_sgd_sound(
    p: &mut GpuPipeline,
    wit: &HeadBwdWitness<'_>,
    pubp: &HeadBwdPublic<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    wunemb_prime: &EvalClaim<E>,
    t: &mut Transcript,
) -> HeadBwdOutcome {
    let d = pubp.dims;
    let (ns, nm, nv) = (d.n_s_vars, d.n_model_vars, d.n_vocab_vars);
    let (s, dm, voc) = (1usize << ns, 1usize << nm, 1usize << nv);

    assert!(
        !p.is_timing_only(),
        "the sound resident head backward-SGD cannot run under ZKML_TIMING_ONLY: its \
         CE head would be proven over an empty placeholder (gap #12)"
    );
    assert_eq!(pubp.rms.n_col, nm, "the head RMSNorm's row width is d_model");
    assert_eq!(wit.x_final.len(), s * dm, "x_final shape (S×dm)");
    assert_eq!(wit.nf.len(), s * dm, "nf shape (S×dm)");
    assert_eq!(wit.grad_nf.len(), s * dm, "grad_nf shape (S×dm)");
    assert_eq!(wit.grad_logits_prod.len(), s * voc, "grad_logits_prod shape (S×V)");
    assert_eq!(wit.wunemb_fp8.len(), dm * voc, "W_unemb fp8 shape (dm×V)");
    assert_eq!(wit.wunemb_fp8_vals.len(), dm * voc, "W_unemb fp8 value shape");
    assert_eq!(wit.master_unemb.len(), dm * voc, "W_unemb master shape (dm×V)");
    assert_eq!(wit.grad_w_unemb.len(), dm * voc, "grad_W_unemb shape (dm×V)");
    assert_eq!(wit.logits_real.len(), s * voc, "logits shape (S×V)");
    assert_eq!(pubp.token_ids.len(), s, "one CE target per row");
    assert!(pubp.token_ids.iter().all(|&t| t < voc), "CE target out of vocab");
    assert_eq!(pubp.sum_exp_int.len(), s, "one Σexp per row");
    assert_eq!(pubp.sum_exp_field.len(), s, "one Σexp field element per row");
    // The unembedding scale leads the argument (RESIDENT twin of the host
    // `stark::model::backward_ext` fix): `s_w` multiplies the CE claim on both
    // sides and is derived from the weight quantization, so it belongs in the
    // transcript, not in a shared assumption.
    crate::stark::model::backward_ext::absorb_head_scale(t, pubp.s_w);

    let mut reveal_bytes = 0usize;

    if crate::grad_trace::enabled() {
        crate::grad_trace::report_dev(p, "head.bwd", "grad_nf", wit.grad_nf);
        crate::grad_trace::report_dev(p, "head.bwd", "grad_logits_prod", wit.grad_logits_prod);
        crate::grad_trace::report_dev(p, "head.bwd", "grad_w_unemb", wit.grad_w_unemb);
    }

    // 1. d-RMSNorm VJP: grad_x_final → grad_nf + x_final #1. This is also what
    //    CERTIFIES the per-row scale `r` against `x_final`.
    let (grad_nf_claim, x_final_1, drms) = crate::profile::timed("head.bwd.drmsnorm", || {
        reduce::drmsnorm_reduce(p, wit.grad_nf, wit.x_final, &pubp.rms, ns, grad_x_final_claim, t)
    });
    reveal_bytes += s * crate::resident::mlp::sound::DRMSNORM_ROW_BYTES
        + crate::gpu_pipeline::EXT_ELEM_BYTES; // + t1

    // 2. Backward-input matmul, W VIRTUAL: grad_nf = grad_logits_prod·W_unembᵀ.
    //    No transpose is materialized: `matmul_reduce_bt` folds W's COLUMN axis
    //    on the device, which is exactly the `Wᵀ` the host prover needs handed to
    //    it (`resident::reduce`'s module doc).
    let (glp_bwd, wunemb_fp8_1, mm_bwd) = crate::profile::timed("head.bwd.mm_bwd", || {
        reduce::matmul_reduce_bt(p, wit.grad_logits_prod, wit.wunemb_fp8, ns, nv, nm, &grad_nf_claim, t)
    });

    // 3. SGD split: W_unemb' → master#sgd + grad_W_unemb. Vacuous alone; bound by
    //    step 4 (see the module doc).
    let (master_sgd, gw, sgd) = reduce::sgd_reduce(p, wit.grad_w_unemb, pubp.lr, nm, nv, wunemb_prime, t);

    // 4. Weight gradient: grad_W_unemb = nfᵀ·grad_logits_prod → nf#wg + glp#wg.
    let (nf_wg, glp_wg, bwd_wg) = crate::profile::timed("head.bwd.outer", || {
        reduce::outer_reduce(p, wit.nf, wit.grad_logits_prod, ns, nm, nv, &gw, t)
    });

    // 5. The two grad_logits_prod claims (backward path, weight-grad path) fuse.
    let (glp_claim, glp_batch) =
        reduce::batch_claims(p, wit.grad_logits_prod, ns + nv, &[glp_bwd, glp_wg], t);

    // 6. grad_logits = grad_logits_prod · 2^s_w; CE gradient → logits_real.
    //    HOST PROVER VERBATIM. `exp_int` is DERIVED here from the materialized
    //    logits: there is no exp witness to substitute (gap #12, point 1).
    let grad_logits = unscale(glp_claim, pubp.s_w);
    let logits_h = p.materialize(wit.logits_real);
    assert_eq!(logits_h.len(), s * voc, "materialized logits shape");
    let exp_int = head_exp_from_logits(&logits_h, pubp.tables, s, voc);
    let (logits_real_claim, ce) = crate::profile::timed("head.bwd.ce", || {
        prove_ce_grad_ext(
            &grad_logits, pubp.token_ids, &logits_h, &exp_int, pubp.sum_exp_int, pubp.sum_exp_field,
            pubp.softmax_frac, pubp.tables, ns, nv, t,
        )
    });
    reveal_bytes += s * CE_DENOM_BYTES                                    // Σexp per row
        + s * voc * 2 * crate::gpu_pipeline::BASE_ELEM_BYTES              // requant q + rem
        + s * voc * crate::gpu_pipeline::BASE_ELEM_BYTES; // wide-exp scores

    // 7. logits_prod = logits_real · 2^s_w; the FORWARD unembed matmul closes the
    //    loss back onto `nf` and the SAME virtual W_unemb the backward used.
    let logits_prod = unscale(logits_real_claim.clone(), pubp.s_w);
    let (nf_fwd, wunemb_fp8_2, mm_fwd) = crate::profile::timed("head.bwd.mm_fwd", || {
        reduce::matmul_reduce(p, wit.nf, wit.wunemb_fp8, ns, nm, nv, &logits_prod, t)
    });

    // 8. Fuse the two nf claims, push through the forward RMSNorm row-scale with
    //    the CERTIFIED r, then fuse the two x_final claims into the anchor.
    let (nf_claim, nf_batch) = reduce::batch_claims(p, wit.nf, ns + nm, &[nf_fwd, nf_wg], t);
    // PROVER side: its own statement is not hostile input, so an inadmissible
    // `rms` here is a bug in this process and must be LOUD, not a silent Vec.
    let rf = certified_rf(&drms, &pubp.rms)
        .expect("prover's own RmsNormParams must be admissible");
    let (x_final_2, fwd_norm) = reduce::rowscale_reduce(p, wit.x_final, &rf, ns, nm, &nf_claim, t);
    let (x_final_claim, x_batch) =
        reduce::batch_claims(p, wit.x_final, ns + nm, &[x_final_1, x_final_2], t);

    // 9. The FUSED master tie (#19): ONE point-independent cast reveal converts
    //    both fp8-view claims into master claims at the post-reveal point ρ; the
    //    SGD split's master claim joins the list. HOST PROVER VERBATIM.
    //    Under `fuse_tie = false` the views go back to the caller INSTEAD, which
    //    pays one tie over them plus its own: see `HeadBwdPublic::fuse_tie`.
    let (mut master_claims, cast, fp8_views) = if pubp.fuse_tie {
        let master_h = p.materialize(wit.master_unemb);
        let (list, cast) = crate::profile::timed("head.bwd.master_tie", || {
            crate::cast::prove_chained_multi_ext::<Fp8>(
                &master_h,
                wit.wunemb_fp8_vals,
                nm + nv,
                pubp.master_frac,
                &[wunemb_fp8_1, wunemb_fp8_2],
                t,
            )
        });
        reveal_bytes += (dm * voc) * crate::cast::reveal_record_len::<Fp8>();
        (list, Some(cast), Vec::new())
    } else {
        (Vec::new(), None, vec![wunemb_fp8_1, wunemb_fp8_2])
    };
    master_claims.push(master_sgd);

    HeadBwdOutcome {
        x_final_claim,
        master_claims,
        fp8_views,
        logits_real_claim,
        proof: HeadBwdSgdProof {
            drms, mm_bwd, sgd, bwd_wg, glp_batch, ce, mm_fwd, nf_batch, fwd_norm, x_batch, cast,
            reveal_bytes,
        },
    }
}

/// The softmax numerators of the LM head, derived from the logits THEMSELVES.
///
/// The whole point (gap #12): `exp_int` is not an input the caller can swap for a
/// placeholder-consistent vector: it is a deterministic public function of the
/// tensor the forward matmul is about to be held to.
fn head_exp_from_logits(logits: &[B], tables: &WideExpTables<B>, s: usize, voc: usize) -> Vec<i128> {
    let mut exp_int = vec![0i128; s * voc];
    for i in 0..s {
        let (_max, digits) = crate::wide_exp::score_digits(&logits[i * voc..(i + 1) * voc], &tables.cfg);
        for j in 0..voc {
            exp_int[i * voc + j] = tables.exp_fixed_from_digits(&digits[j]) as i128;
        }
    }
    exp_int
}

pub fn verify_head_bwd_sgd_sound(
    pubp: &HeadBwdPublic<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    wunemb_prime: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &HeadBwdSgdProof,
) -> Option<HeadBwdVerified> {
    let d = pubp.dims;
    let (ns, nm, nv) = (d.n_s_vars, d.n_model_vars, d.n_vocab_vars);
    let s = 1usize << ns;
    if pubp.rms.n_col != nm
        || pubp.token_ids.len() != s
        || pubp.sum_exp_int.len() != s
        || pubp.sum_exp_field.len() != s
    {
        return None;
    }
    crate::stark::model::backward_ext::absorb_head_scale(t, pubp.s_w);

    let (grad_nf_claim, x_final_1) =
        reduce::verify_drmsnorm_reduce(&pubp.rms, ns, grad_x_final_claim, t, &proof.drms)?;
    // The forward row-scale operand is the CERTIFIED one, never a caller input.
    if proof.drms.r_magnitude.len() != s {
        return None;
    }
    let rf = certified_rf(&proof.drms, &pubp.rms)?;

    let (glp_bwd, wunemb_fp8_1) =
        reduce::verify_matmul_reduce_bt(ns, nv, nm, &grad_nf_claim, t, &proof.mm_bwd)?;
    let (master_sgd, gw) = reduce::verify_sgd_reduce(pubp.lr, wunemb_prime, t, &proof.sgd);
    let (nf_wg, glp_wg) = reduce::verify_outer_reduce(ns, nm, nv, &gw, t, &proof.bwd_wg)?;
    let glp_claim = reduce::verify_batch_claims(ns + nv, &[glp_bwd, glp_wg], t, &proof.glp_batch)?;

    let grad_logits = unscale(glp_claim, pubp.s_w);
    let logits_real_claim = verify_ce_grad_ext(
        pubp.token_ids, pubp.sum_exp_int, pubp.sum_exp_field, pubp.softmax_frac, pubp.tables, ns, nv,
        &grad_logits, t, &proof.ce,
    )?;

    let logits_prod = unscale(logits_real_claim.clone(), pubp.s_w);
    let (nf_fwd, wunemb_fp8_2) =
        reduce::verify_matmul_reduce(ns, nm, nv, &logits_prod, t, &proof.mm_fwd)?;
    let nf_claim = reduce::verify_batch_claims(ns + nm, &[nf_fwd, nf_wg], t, &proof.nf_batch)?;
    let x_final_2 = reduce::verify_rowscale_reduce(&rf, ns, nm, &nf_claim, t, &proof.fwd_norm)?;
    let x_final_claim =
        reduce::verify_batch_claims(ns + nm, &[x_final_1, x_final_2], t, &proof.x_batch)?;

    let (mut master_claims, fp8_views) = match (pubp.fuse_tie, &proof.cast) {
        (true, Some(cast)) => (
            crate::cast::verify_chained_multi_ext::<Fp8>(
                &[wunemb_fp8_1, wunemb_fp8_2], nm + nv, pubp.master_frac, t, cast,
            )
            .ok()?,
            Vec::new(),
        ),
        (false, None) => (Vec::new(), vec![wunemb_fp8_1, wunemb_fp8_2]),
        _ => return None,
    };
    master_claims.push(master_sgd);

    Some(HeadBwdVerified { x_final_claim, master_claims, fp8_views, logits_real_claim })
}
