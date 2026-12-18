use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcsProve, LigeroProverState};
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use zkml_reduction::resident::head::sound::{
    absorb_output_claim, absorb_output_claim_root, absorb_token_ids, decoded_row, eq_weights_ext,
    head_logits_r_v, lift, logit_frac, response_argmax_is, response_tie_sum, response_tie_weights,
    response_tie_weights_scaled, row_argmax, row_argmax_is, row_mantissa_factors,
    seed_head_transcript, verify_resident_head_sound, HeadDims, OutputClaim, SoundHeadProof,
};

use zkml_reduction::committed_logit_row as clr;

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
struct HeadSecretScalar(E);

/// S4-05 (Catch 2): `(space, q)` of the `head_norm` `x` atom mask `m_x`. At `0xF6` / `0xF7` it is the
/// sink layer's `R-S` group `q_head_x_l15_at(stmt)` (read once by that layer's X7 BF16 IP DS); every
/// other byte keeps `Q_M_X_NORM` of `O_end` (space 0).
pub(crate) fn head_x_mask_home(stmt: u8, layers: u32) -> Result<(u32, u64), String> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok((0, zkml_reduction::skel::v4v::head_p312_c1b::Q_M_X_NORM));
    }
    let last = layers.checked_sub(1).ok_or("head x mask: a model with 0 layers")?;
    if u64::from(last) >= zkml_reduction::skel::mask_slot::OEND_T39B_LAYERS {
        return Err(format!("head x mask: sink layer {last} outside 0..16"));
    }
    // E-a': only the layer-15 plan holds Q_HEAD_X; on layers 0..14 that q is a CP8 Block32 group.
    let plan = zkml_reduction::fasr_next::t39b_specs::layer_plan_at_stmt(stmt, last as u16)?;
    let q = zkml_reduction::fasr_next::t39b_plan::q_head_x_l15_at(stmt);
    let b = plan.cp8_block;
    if plan.q_head_x_l15 != Some(q) || (b.start..b.end).contains(&q) {
        return Err(format!("{NAME_HEAD_X_HOME}: sink layer {last}, q {q}, CP8 Block32 [{}..{})", b.start, b.end));
    }
    Ok((zkml_reduction::skel::mask_slot::layer_space(last), u64::from(q)))
}

/// Refusal: the 0xF6 head x mask home `Q_HEAD_X_L15` is not a home of the sink layer's plan.
pub(crate) const NAME_HEAD_X_HOME: &str = "head x mask: Q_HEAD_X_L15 is not a home of the sink layer plan";

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl HeadSecretScalar {
    fn from_seed(seed: &crate::c2p_gpu::GpuSeed, q: u64) -> Result<Self, String> {
        Self::from_seed_at(seed, 0, q)
    }

    fn from_seed_at(seed: &crate::c2p_gpu::GpuSeed, space: u32, q: u64) -> Result<Self, String> {
        let w = crate::skel::msc_route::HostSecret::new(
            seed.scal_words(space, q as u32, 1).map_err(|e| format!("head live scalar q={q}: {e:?}"))?,
        );
        if w.len() < 3 {
            return Err(format!("head live scalar q={q}: short word buffer {}", w.len()));
        }
        let s = zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&[w[0], w[1], w[2]]);
        Ok(Self(s))
    }

    fn peek(&self) -> E {
        self.0
    }

    fn take(&mut self) -> E {
        let v = self.0;
        // SAFETY: `self.0` is a valid, aligned `&mut E`; scrub immediately after reading.
        unsafe { std::ptr::write_volatile(&mut self.0, <E as ark_ff::Zero>::zero()) };
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        v
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl Drop for HeadSecretScalar {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid, aligned `&mut E`; Secret-class scalar.
        unsafe { std::ptr::write_volatile(&mut self.0, <E as ark_ff::Zero>::zero()) };
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
struct P312GpuOut {
    r_s: Vec<E>,
    k_point: Vec<E>,
    a_n: E,
    kappa_n: E,
    mu_ds_wire: E,
    proof: zkml_reduction::skel::v4v::head_p312_c1b::HeadP312MaskedProof,
}

/// Live GPU prover for C1b parts 3 and 12 (`HeadTie` + `RowscaleOutHead`): runs `RF`, `DS` (Z0),
/// and `M` (Z0) on GPU via `sumcheck_resident_masked_d`, scrubs every Secret host buffer on drop
/// and unwind (`P-1`), and pushes `[LINK, SIGMA_DS, SIGMA_M, ULINK_RF, XCLOSE_M]` to `O_end`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
fn prove_p312_gpu(
    p: &mut GpuPipeline,
    normed: &DeviceResident<B>,
    w_unemb: &DeviceResident<B>,
    rf: &[B],
    logits: &[B],
    m_col: &[B],
    m_at_rv: E,
    dims: HeadDims,
    pos: usize,
    logit_frac_v: u32,
    rs_frac: u32,
    r_v: &[E],
    p4_live: bool,
    stmt: u8,
    t: &mut Transcript,
) -> Result<P312GpuOut, String> {
    use ark_ff::{One, Zero};
    use crate::gpu_ntt::{clear_msc_atoms, set_msc_atoms_at, MaskEffs, MscAtom};
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::{MSC_MU_T, SC_FINALS};
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::resident::reduce::masked_port::MaskedPort;
    use zkml_reduction::skel::mask_slot::Q_UNEMBED;
    use zkml_reduction::skel::msc_prove::port_mu_t_eps;
    use zkml_reduction::skel::v4v::head_p312_c1b as p312;
    use zkml_reduction::wipe::SecretVec;

    let (s, dm, vocab) = (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_vocab_vars);
    let seed = crate::skel::attempt::seed()?;

    // P-1: fold logits at r_v on GPU (Class::Secret) into a full-capacity drop-scrubbed SecretVec.
    let l_rv: SecretVec<E> = crate::profile::timed("head.sound.tie", || {
        match crate::gpu1to1_hook!(A8, "a8.tie", crate::gpu1to1::a8::hook_tie_secret(p, logits, r_v, s, vocab)) {
            Some(g) => g,
            None => {
                use rayon::prelude::*;
                let v: Vec<E> = (0..s)
                    .into_par_iter()
                    .map(|i| zkml_reduction::sumcheck_ext::eval_base_at_ext(&logits[i * vocab..(i + 1) * vocab], r_v))
                    .collect();
                SecretVec::new(v)
            }
        }
    });

    // (1) RF: (n_s_vars + 1)-round zero-claim masked unit over f_rf = [q0, -rf], g_rf = [L_rv, mh].
    let two_f = lift(zkml_reduction::wide::pow2::<B>(logit_frac_v as i32));
    let mut f_rf_host = SecretVec::new(vec![E::zero(); 2 * s]);
    f_rf_host[pos] = two_f;
    for i in 0..s {
        f_rf_host[s + i] = E::zero() - lift(rf[i]);
    }
    let mut g_rf_host = SecretVec::new(vec![E::zero(); 2 * s]);
    g_rf_host[..s].copy_from_slice(&l_rv);
    g_rf_host[s + pos] = m_at_rv;
    let f_rf_dev = p.upload_ext(&f_rf_host);
    let g_rf_dev = p.upload_ext(&g_rf_host);
    drop(f_rf_host);
    drop(g_rf_host);

    let d_rf = p312::degs_rf(dims.n_s_vars);
    let buf_rf = seed
        .msc_masks_dev(0, p312::HEAD_LIVE_INST_RF, 0, MaskEffs::words_for(&d_rf))
        .map_err(|e| format!("p312 RF masks: {e:?}"))?;
    let mut m_u_rf = HeadSecretScalar::from_seed(&seed, p312::Q_M_U_RF)?;
    set_msc_atoms_at("head_rf", vec![MscAtom { t: dims.n_s_vars as u32, op: 0, m: m_u_rf.take() }]);
    let run_rf = p
        .sumcheck_resident_masked_d(&f_rf_dev, &g_rf_dev, t, MaskEffs::Dev { buf: buf_rf, degs: d_rf }, &mut |t, mu_t| {
            port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| clear_msc_atoms())?;
    drop((f_rf_dev, g_rf_dev));
    if run_rf.mu != E::zero() {
        return Err("p312 RF true sum must be 0".into());
    }
    let a_f = run_rf.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_f]);
    let r_s = run_rf.point[..dims.n_s_vars].to_vec();
    let r_b = run_rf.point[dims.n_s_vars];
    let true_ds = zkml_reduction::sumcheck_ext::eval_ext_mle(&l_rv, &r_s);
    drop(l_rv);
    let true_m = p312::eval_eq_bool(pos, &r_s) * m_at_rv;

    // (2) DS (Unembed, Form Z0, eps = 1): raised at last round when Part 4 (HeadNorm) is live.
    let f_ds = p.restrict_dev_point(normed, &r_s, s, dm, true);
    let g_ds = p.restrict_dev_point(w_unemb, r_v, dm, vocab, false);
    let d_ds = p312::degs_ds(dims.n_model_vars, p4_live);
    let buf_ds = seed
        .msc_masks_dev(0, p312::UNEMBED_DS_INST, 0, MaskEffs::words_for(&d_ds))
        .map_err(|e| format!("p312 DS masks: {e:?}"))?;
    if p4_live {
        let mut m_n = HeadSecretScalar::from_seed(&seed, Q_UNEMBED)?;
        set_msc_atoms_at("head_ds", vec![MscAtom { t: (dims.n_model_vars - 1) as u32, op: 0, m: m_n.take() }]);
    }
    let mut mu_ds_wire = E::zero();
    let run_ds = p
        .sumcheck_resident_masked_d(&f_ds, &g_ds, t, MaskEffs::Dev { buf: buf_ds, degs: d_ds }, &mut |t, sum_h| {
            mu_ds_wire = sum_h + true_ds;
            absorb_ext(&mut TView::new(t), MSC_MU_T, &[mu_ds_wire]);
            E::one()
        })
        .inspect_err(|_| clear_msc_atoms())?;
    drop((f_ds, g_ds));
    if run_ds.mu != true_ds {
        return Err("p312 Unembed DS true sum must equal L(r_v, r_s)".into());
    }
    let a_n = run_ds.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_n]);
    let k_point = run_ds.point.clone();
    let kappa_n = if p4_live { p312::kappa(k_point[dims.n_model_vars - 1]) } else { E::zero() };

    // (3) M (head_mh, Form Z0, eps = 1): opens logit_col_0 at r_m with raised atom m_M.
    let f_m_host = SecretVec::new(m_col.iter().map(|&x| lift(x)).collect());
    let eq_pos = p312::eval_eq_bool(pos, &r_s);
    let eq_rv = eq_weights_ext(r_v);
    let g_m_host: Vec<E> = eq_rv.iter().map(|&e| eq_pos * e).collect();
    let f_m_dev = p.upload_ext(&f_m_host);
    drop(f_m_host);
    let g_m_dev = p.upload_ext(&g_m_host);
    let d_m = p312::degs_m(dims.n_vocab_vars);
    let buf_m = seed
        .msc_masks_dev(0, p312::HEAD_LIVE_INST_M, 0, MaskEffs::words_for(&d_m))
        .map_err(|e| format!("p312 M masks: {e:?}"))?;
    let mut m_m = HeadSecretScalar::from_seed(&seed, p312::Q_M_M)?;
    set_msc_atoms_at("head_m", vec![MscAtom { t: (dims.n_vocab_vars - 1) as u32, op: 0, m: m_m.take() }]);
    let mut mu_m_wire = E::zero();
    let run_m = p
        .sumcheck_resident_masked_d(&f_m_dev, &g_m_dev, t, MaskEffs::Dev { buf: buf_m, degs: d_m }, &mut |t, sum_h| {
            mu_m_wire = sum_h + true_m;
            absorb_ext(&mut TView::new(t), MSC_MU_T, &[mu_m_wire]);
            E::one()
        })
        .inspect_err(|_| clear_msc_atoms())?;
    drop((f_m_dev, g_m_dev));
    if run_m.mu != true_m {
        return Err("p312 M unit true sum must equal eq(pos, r_s) * M_0(r_v)".into());
    }
    let a_m = run_m.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_m]);

    // Build and push the 5 O_end linear claims [LINK, SIGMA_DS, SIGMA_M, ULINK_RF, XCLOSE_M].
    let lay = crate::skel::v4::end::layout().ok_or("p312_live: missing v4 layout")?;
    let geo = crate::skel::msc_route::head_geo()?;
    let btab = zkml_reduction::fasr_next::c2p_verify::v4::boundary_slot_table_at(lay.seq, lay.layers, stmt)
        .ok_or("p312_live: missing boundary slot table")?;
    let rs_name = format!("rowscale_vec_{}", 2 * lay.layers);
    let rs_slot = btab.iter().find(|x| x.name == rs_name).ok_or("p312_live: missing rowscale_vec_{2L}")?;
    let lc_slot = btab.iter().find(|x| x.name == "logit_col_0").ok_or("p312_live: missing logit_col_0")?;
    let mtab = zkml_reduction::skel::v4v::model_slots(lay.layers);
    let un_slot = mtab.iter().find(|x| x.name == "unembedding").ok_or("p312_live: missing unembedding")?;
    let head_live_round0 = p312::head_live_first_round(lay.seq, lay.layers, stmt)?;

    let claims = p312::build_p312_claims(&p312::P312ClaimInputs {
        geo,
        stmt,
        head_live_round0,
        rs_slot_offset: rs_slot.offset,
        rs_slot_log_size: rs_slot.log_size,
        logit_col0_offset: lc_slot.offset,
        logit_col0_log_size: lc_slot.log_size,
        unembed_offset: un_slot.offset,
        unembed_log_size: un_slot.log_size,
        pos,
        logit_frac: logit_frac_v,
        rs_frac,
        r_v,
        r_s: &r_s,
        r_b,
        eps_rf: run_rf.eps,
        expected_rf: run_rf.v,
        a_f,
        mu_ds: mu_ds_wire,
        k_point: &k_point,
        expected_ds: run_ds.v,
        a_n,
        ds_raised: p4_live,
        mu_m: mu_m_wire,
        r_m: &run_m.point,
        expected_m: run_m.v,
        a_m,
    })?;
    crate::skel::v4::c2::push_head_live_lin(&claims);

    Ok(P312GpuOut {
        r_s,
        k_point,
        a_n,
        kappa_n,
        mu_ds_wire,
        proof: p312::HeadP312MaskedProof {
            rf: MaskedPort { mu_t: run_rf.mu_t, rounds: run_rf.rounds, finals: vec![a_f] },
            m_unit: MaskedPort { mu_t: mu_m_wire, rounds: run_m.rounds, finals: vec![a_m] },
            ds_rounds: run_ds.rounds,
        },
    })
}

/// Live GPU prover for C1b part 4 (`HeadNorm`): 2-atom masked `head_norm` with incoming `A_N`
/// (`(c2m-V)` offset), emitting `[SIGMA'_HN, ULINK_HN]` at `O_end` and M-X91 `VfinalA` fold while
/// `ClearPart::VfinalA` stays on `CLEAR_AT_C1B`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
fn prove_p4_gpu(
    p: &mut GpuPipeline,
    x_final: &DeviceResident<B>,
    rf: &[B],
    rs_c: &LigeroCommitment,
    rs_frac: u32,
    dims: HeadDims,
    r_s: &[E],
    k_point: &[E],
    a_n: E,
    kappa_n: E,
    stmt: u8,
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, zkml_reduction::skel::v4v::head_p4_c1b::HeadP4MaskedProof), String> {
    use crate::gpu_ntt::{clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MaskEffs, MscAtom};
    use zkml_reduction::committed_rowscale::fuse_eq_points;
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::resident::reduce::masked_port::{self as mp, MaskedPort};
    use zkml_reduction::skel::msc_prove::port_mu_t_eps;
    use zkml_reduction::skel::v4v::head_p312_c1b as p312;
    use zkml_reduction::skel::v4v::head_p4_c1b as p4;
    use zkml_reduction::wipe::SecretVec;

    let (s, dm) = (1usize << dims.n_s_vars, 1usize << dims.n_model_vars);
    crate::v4_route::absorb_row_scale_root(t, s, rs_c);

    let f_hn = p.restrict_dev_point(x_final, k_point, s, dm, false);
    let eq_rs = eq_weights_ext(r_s);
    let u_host = SecretVec::new(eq_rs.iter().zip(rf).map(|(&e, &r)| e * lift(r)).collect());
    let g_hn = p.upload_ext(&u_host);
    drop(u_host);

    let d_norm = p4::degs_norm(dims.n_s_vars).map_err(str::to_string)?;
    let seed = crate::skel::attempt::seed()?;
    let buf_hn = seed
        .msc_masks_dev(0, p4::HEAD_LIVE_INST_NORM, 0, MaskEffs::words_for(&d_norm))
        .map_err(|e| format!("p4 head_norm masks: {e:?}"))?;
    let lay = crate::skel::v4::end::layout().ok_or("p4_live: missing v4 layout")?;
    let v6 = zkml_verifier::fasr_next::is_v6zk(stmt);
    let (mx_space, mx_q) = head_x_mask_home(stmt, lay.layers)?;
    let mut m_x = HeadSecretScalar::from_seed_at(&seed, mx_space, mx_q)?;
    // S4-05: the hand keeps its own scrubbed copy of `m_x` for the sink layer's note (0xF6 only).
    let mx_hand = v6.then(|| crate::resident::reduce::s401::S401Secret::new(m_x.peek()));
    let mut m_un = HeadSecretScalar::from_seed(&seed, p312::Q_M_U_NORM)?;
    set_msc_input_claim(a_n);
    set_msc_atoms_at(
        "head_norm",
        vec![
            MscAtom { t: (dims.n_s_vars - 1) as u32, op: 0, m: m_x.peek() },
            MscAtom { t: (dims.n_s_vars - 2) as u32, op: 1, m: m_un.take() },
        ],
    );
    let run_hn = p
        .sumcheck_resident_masked_open_d(&f_hn, &g_hn, t, MaskEffs::Dev { buf: buf_hn, degs: d_norm }, &mut |t, mu_t| {
            port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            clear_msc_atoms();
            clear_msc_input_claim();
        })?;
    drop((f_hn, g_hn));
    let a_x = run_hn.f_final;
    let a_u = run_hn.b_final.ok_or("head_norm: b_final not opened")?;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_x, a_u]);
    let r_s2 = run_hn.point;
    let (fuse_c, fuse_z) = fuse_eq_points(r_s, &r_s2).ok_or(p4::NAME_HN4)?;

    let (x_claim_val, x_final_vf, vf_fold) = if p4::head_p4_vf_fold_at(stmt) {
        let vf_x = a_x - p312::kappa(r_s2[dims.n_s_vars - 1]) * m_x.take();
        let alpha = mp::c1a_fold(t, &[vf_x]);
        (vf_x, Some(vf_x), Some((vf_x, alpha)))
    } else {
        let _ = m_x.take();
        (a_x, None, None)
    };

    let geo = crate::skel::msc_route::head_geo()?;
    let btab = zkml_reduction::fasr_next::c2p_verify::v4::boundary_slot_table_at(lay.seq, lay.layers, stmt)
        .ok_or("p4_live: missing boundary slot table")?;
    let rs_name = format!("rowscale_vec_{}", 2 * lay.layers);
    let rs_slot = btab.iter().find(|x| x.name == rs_name).ok_or("p4_live: missing rowscale_vec_{2L}")?;
    let head_live_round0 = p312::head_live_first_round(lay.seq, lay.layers, stmt)?;

    let claims = p4::build_p4_claims(&p4::P4ClaimInputs {
        geo,
        stmt,
        head_live_round0,
        n_vocab_vars: dims.n_vocab_vars,
        rs_slot_offset: rs_slot.offset,
        rs_slot_log_size: rs_slot.log_size,
        rs_frac,
        eps: run_hn.eps,
        expected_final: run_hn.v,
        r_s2: &r_s2,
        a_x,
        a_u,
        kappa_n,
        fuse_c,
        fuse_z: &fuse_z,
        vf_fold,
    })?;
    crate::skel::v4::c2::push_head_live_lin(&claims);

    let mut x_point = Vec::with_capacity(k_point.len() + r_s2.len());
    x_point.extend_from_slice(k_point);
    x_point.extend_from_slice(&r_s2);
    // S4-05 (Catch 2): at `0xF6` / `0xF7` the masked `A_x` claim goes to the sink layer's X7 BF16 IP DS,
    // which reads `m_x` once from its `R-S` group `q_head_x_l15_at(stmt)` (`Q_M_X_NORM` stays unread).
    if let Some(mask) = mx_hand.filter(|_| x_final_vf.is_none()) {
        let kappa_x = p312::kappa(r_s2[dims.n_s_vars - 1]);
        crate::gpu1to1::t39b_c6_notes::c6_set_head_x_hand_at(stmt, mx_space - 1, x_point.clone(), a_x, kappa_x, mask)?;
    }
    Ok((
        EvalClaim { point: x_point, value: x_claim_val },
        p4::HeadP4MaskedProof {
            norm: MaskedPort { mu_t: run_hn.mu_t, rounds: run_hn.rounds, finals: vec![a_x, a_u] },
            x_final_vf,
        },
    ))
}

/// Prover output: the transcript-derived logits point, the logits claim value the
/// proof discharges, the resulting `x_final` claim, and the proof.
pub struct SoundHeadOutcome {
    pub logits_point: Vec<E>,
    pub logits_value: E,
    /// The positions the caller asked about, and the tokens the head DERIVED as
    /// their argmaxes. Returned rather than taken as a parameter: see the
    /// prover's docs.
    pub out: OutputClaim,
    pub x_final_claim: EvalClaim<E>,
    pub proof: SoundHeadProof,
}

/// One part per shared-α instance, as an array. `Vec::try_into` with the error
/// thrown away, because the only caller fills it in a `0..SHARED_ALPHA_INSTANCES`
/// loop and the alternative is four `unwrap`s on a `Result` whose `Err` is the
/// vector itself (and therefore not `Debug`).
fn to_instances<T>(
    v: Vec<T>,
) -> [T; zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES] {
    let n = v.len();
    v.try_into().unwrap_or_else(|_: Vec<T>| {
        panic!("one part per shared-α instance, got {n}")
    })
}

#[allow(clippy::too_many_arguments)]
pub fn prove_resident_head_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    x_final: &DeviceResident<B>,
    normed: &DeviceResident<B>,
    rf: &[B],
    w_unemb: &DeviceResident<B>,
    w_unemb_prover: &LigeroProverState<B>,
    // **THE UNEMBEDDING'S COMMITMENT**, for its HIDING BIT and nothing else: the
    // committed logit-row column hides exactly when the weights do, and the
    // verifier derives that from this same commitment. A `bool` here would be a
    // second copy of a bit that already exists, free to drift from the
    // commitment it is supposed to describe.
    w_unemb_c: &LigeroCommitment,
    dims: HeadDims,
    commitments: &[&LigeroCommitment],
    // **THE COMMITTED ROW-SCALE LINK** at `committed_rowscale::SLOT_FINAL`.
    // `rf` stays plaintext HERE: the prover owns the vector: but on this arm
    // it is the commitment ROOT that is absorbed, the vector leaves the PROOF,
    // and `final_rf[out.pos]` travels as `SoundHeadProof::rowscale_out` tied to
    // the commitment at a boolean point. Verifier twin:
    // `zkml_reduction::resident::head::sound::verify_resident_head_sound`'s.
    rowscale: Option<zkml_reduction::committed_rowscale::RowScaleRef<'_>>,
    // `x_final`'s public exponent: the head's `in_frac` for the row-scale
    // certificate. See `verify_resident_head_sound`'s twin argument; the model
    // verifier derives it as the last layer's declared `x3`. Unused at
    // version 0.
    x_final_frac: u32,
    // The unembedding's LEAF EXPONENT, for the same reason the verifier takes
    // one: the head's own `debug_assert` decodes the revealed row with it.
    w_unemb_frac: u32,
    // THE PROMPT (absorbed here, spent at the bottom of the chain by the
    // embedding gather) and THE CLAIMED POSITION. The claimed TOKEN is not a
    // parameter: it is `argmax(logit_row)`, derived below, because a prover that
    // could name it would only be naming something the verifier recomputes.
    ids: &[usize],

    out: &OutputClaim,

    logits: &[B],
    t: &mut Transcript,
) -> SoundHeadOutcome {
    let (s, dm, vocab) = (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_vocab_vars);
    assert_eq!(rf.len(), s, "one RMSNorm row scalar per row");
    // EMPTY is the PRIVATE-PROMPT arm (`absorb_token_ids`); anything else must be
    // one id per position. A bare `ids.len() == s` here would make the private
    // arm unprovable, and a bare `is_empty()` escape would let a public-arm
    // caller drop the prompt by passing nothing: `shape_ok` floors `n_s_vars`
    // at 1 so the two cases cannot be confused.
    assert!(
        ids.is_empty() || ids.len() == s,
        "one token id per sequence position (or none at all — the private-prompt arm)"
    );
    assert!(out.in_range(s, vocab), "the claimed response fits the sequence and the vocabulary");
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    let v4_on = crate::v4_route::on();
    let hiding = w_unemb_c.hide;
    if v4_on && hiding {
        if let Err(name) = zkml_reduction::skel::v4v::head_p312_c1b::head_p312_pair_ok_at(stmt) {
            panic!("REFUSED {name} (head prover)");
        }
    }
    let p312_live = v4_on && hiding && zkml_reduction::skel::v4v::head_p312_c1b::head_p312_masked_at(stmt);
    let p4_live = v4_on && hiding && zkml_reduction::skel::v4v::head_p4_c1b::head_p4_masked_at(stmt);
    // LC3-BEGIN: the tag-3 arm (`HEAD_ARGMAX_LC`, Lemma `ZL12-R1`): exact `0xF6` private only, `R = 1`,
    // `t_0 < vocab <= 2^17 - 1`. A prover refusal here is the twin of the verifier's named refusals.
    let lc_arm = v4_on && zkml_reduction::skel::v4v::head_argmax_lc::argmax_lc_required(stmt, hiding);
    if lc_arm {
        use zkml_reduction::skel::v4v::head_argmax_lc as lc;
        if let Err(name) = lc::r_gate(out.len()) {
            panic!("REFUSED {name} (head prover)");
        }
        if let Err(name) = lc::pad_gate_of_record(out.response[0], dims.n_vocab_vars) {
            panic!("REFUSED {name} (head prover)");
        }
        assert!(p312_live, "the tag-3 arm needs the live p312 head units (XCLOSE_M closes M)");
    }
    // LC3-END
    // Z7 (A3-8 RA14, parts 3, 4, 12): at the exact 0xF6 the prover refuses before it spends the
    // head. The vocabulary is the registered real one, and the clear head forms of the sound
    // path (`rowscale_out`, the clear tie and norm) are not emitted. Inert at every other byte.
    {
        use zkml_reduction::resident::head::sound as hs;
        let byte = stmt;
        let digest = hs::v6zk_tokenizer_digest();
        if let Err(name) = hs::ra14_screen_at(byte, dims.n_vocab_vars, ids, out, digest.as_ref()) {
            panic!("REFUSED {name} (head prover, RA14 vocab screen)");
        }
        if !p312_live || !p4_live {
            if let Err(name) = hs::v6zk_head_prover_gate(byte, rowscale.is_some()) {
                panic!("REFUSED {name} (head prover, clear head form at version 6)");
            }
        }
    }

    assert!(
        out.span_ends_legally(s),
        "INADMISSIBLE CLAIM (span_ends_legally): the span ends at position {} of a {s}-long \
         window and its last token {:?} is not in the public EOS set {:?}, so no verifier can \
         accept it. Either fill the window or name the stop token.",
        out.prompt_len - 1 + out.len(),
        out.response.last(),
        out.eos_ids,
    );
    assert_eq!(logits.len(), s * vocab, "the whole logits matrix");
    assert_eq!(x_final.len(), s * dm, "x_final shape");
    assert_eq!(normed.len(), s * dm, "normed shape");
    assert_eq!(w_unemb.len(), dm * vocab, "W_unemb shape");

    // (1) Fiat–Shamir: seed from the committed statement, put BOTH ENDS' tokens
    // in the record, then squeeze.
    //
    // This function proves whatever `out` it is HANDED. It is not where honesty
    // lives: `prove_model_sound` derives `out.token = row_argmax(logit_row)`,
    // and `verify_resident_head_sound` is what refuses a claim that is not the
    // row's argmax. Asserting it here would only make the forgery inexpressible,
    // and an unattackable check is an untested one.
    // The one row scale the argmax claim is stated in, tied to the commitment at
    // its boolean row BEFORE the transcript is seeded: the same order the
    // verifier raises it in.
    let rf_out: Vec<B> = (0..out.len()).map(|i| rf[out.pos(i)]).collect();
    let rowscale_out = if p312_live {
        None
    } else {
        rowscale.map(|rs| {
            for i in 0..out.len() {
                rs.push_at_row(out.pos(i), rf_out[i]);
            }
            rf_out.clone()
        })
    };
    // The `R` claimed rows, flat and in claim order.
    let logit_rows: Vec<B> = (0..out.len())
        .flat_map(|i| logits[out.pos(i) * vocab..(out.pos(i) + 1) * vocab].iter().copied())
        .collect();
    // **THE ROWS, COMMITTED** (`ZKML_COMMITTED_LOGIT_ROW`, class S, default 0 ,
    // `zkml_reduction::committed_logit_row`). ONE commitment over the DECODED
    // MANTISSAS and the argmax difference limbs; the rows go out EMPTY and the
    // `R + 4` claims are discharged by one batch and ONE opening at the bottom
    // of this function.
    //
    // HIDING IFF THE WEIGHTS HIDE, and the bit is the unembedding commitment's
    // own: the same read the auditor makes, so the two cannot drift.
    // LR-1 (spec v1.3.1 10.16): hiding weights force the committed arm.
    let lr_on = clr::prover_arm(w_unemb_c.hide);
    let lr_dims =
        clr::LogitRowDims::new(dims.n_vocab_vars, out.len(), pcs.queries, w_unemb_c.hide);
    // Version 4 private: 11.4 (c2) and E-18 form C (the columns are oracle-6 slots, staged before BR14).
    let c2 = crate::v4_route::c2_on();
    let lr_state = lr_on.then(|| {
        assert!(
            clr::shape_clears_the_floor(lr_dims),
            "the committed logit-row lookup is {:.1} bits at this shape, under the \
             {:.0}-bit floor — proving it would produce a `.zkp` no auditor may accept. \
             See committed_logit_row's module doc.",
            clr::soundness_bits(lr_dims),
            zkml_reduction::hash_pcs::MIN_SOUNDNESS_BITS
        );
        let f = logit_frac(x_final_frac, w_unemb_frac)
            .expect("the logits frac fits the mantissa budget");
        // Y9: version 4 private takes the message the model staged before BR14 (built once).
        let (msg, max) = match take_staged_logit(c2, lr_dims) {
            Some(s) => s,
            None => clr::concat_message(&logit_rows, &rf_out, f, &out.response, lr_dims)
                .expect(
                    "every claimed logits row must decode at `x_final_frac + leaf_frac(W_unemb)` \
                     — the same refusal `decoded_row` makes on the plaintext arm",
                ),
        };
        let dev = p.upload_base(&msg);
        let (st, c) = if c2 {
            (None, crate::v4_route::c2_zero_commitment(w_unemb_c.hide))
        } else {
            let (st, c) = crate::profile::timed("head.logit_row.commit", || {
                crate::logup_ftree::commit_col_hiding(pcs, &msg, lr_dims.n_vars(), w_unemb_c.hide)
            });
            (Some(st), c)
        };
        (msg, dev, st, c, max)
    });
    seed_head_transcript(t, dims, commitments);
    absorb_token_ids(t, ids);
    match &lr_state {
        None => absorb_output_claim(t, out, &rf_out, &logit_rows),
        // S2, E-18 form C: the declared fields, no root. When parts 3+12 are live, rowscale_out is absent.
        Some((_, _, _, _, max)) if c2 => {
            let abs_rf: &[B] = if p312_live { &[] } else { &rf_out };
            // LC3: tag 3 absorbs NO `max`.
            let abs_max: &[B] = if lc_arm { &[] } else { max };
            zkml_reduction::resident::head::sound::absorb_output_claim_fields(t, out, abs_rf, abs_max);
        }
        Some((_, _, _, c, max)) => absorb_output_claim_root(t, out, &rf_out, max, c),
    }
    // THE DECLARED MAXIMA, TIED at their boolean entries: raised here, in the
    // verifier's order, into the list the batch at the bottom reads.
    let mut lr_claims: Vec<EvalClaim<E>> = match &lr_state {
        None => Vec::new(),
        // LC3: no entry claims at tag 3.
        Some(_) if lc_arm => Vec::new(),
        Some((_, _, _, _, max)) => out
            .response
            .iter()
            .enumerate()
            .map(|(i, &tok)| EvalClaim {
                point: lr_dims.point_entry(i, tok),
                value: lift(max[i]),
            })
            .collect(),
    };
    debug_assert!(
        response_argmax_is(&logit_rows, &rf_out, x_final_frac, w_unemb_frac, out, dims.n_vocab_vars)
            || cfg!(any(test, feature = "test-support")),
        "the head's own output claim must satisfy the verifier's index tie at EVERY claimed \
         position. The usual cause is a `w_unemb_frac` that is not `leaf_frac(W_unemb)`, or a \
         logit past the mantissa budget — see `decoded_row`. (Off under `test-support`, where \
         the forging prover the index tie's negative gate needs is expressible on purpose.)"
    );
    let r_v = head_logits_r_v(t, dims);

    // **THE BATCHED TIE.** `R` revealed rows, ONE `n_s_vars`-round sum-check,
    // and the head GEMM reduction below runs UNMODIFIED on its output point.
    //
    // `g(s) = L(r_v, s)` is the logits restricted to the vocabulary challenge ,
    // an `S`-element extension vector. `q` is the public ρ-weighted eq-tensor of
    // the claimed positions, which both sides build.
    //
    // ponytail: `g` is built by folding the HOST logits matrix, `O(S·vocab)`
    // extension-by-base multiplies. The cheaper route is `w_v = restrict(W, r_v)`
    // (`O(dm·vocab)`) then `g = normed · w_v` (`O(S·dm)`): 2x fewer ops at the
    // reference shape: but it needs its own resident restriction and
    // `matmul_reduce_top` recomputes the same `w_v` a few lines later anyway.
    // Upgrade when the head's prove time is the thing being cut.
    let rho = zkml_reduction::goldilocks::challenge_goldilocks2(t);
    // ON THE COMMITTED ARM the ρ-fold carries the per-row `a_i` (see
    // `response_tie_weights_scaled`) so that the claimed sum is ONE evaluation
    // of the committed mantissa column, `C_ρ · M̃(r_v ‖ y_ρ)`: and that
    // evaluation is raised as a claim here, in the verifier's order.
    let (lr_rho_at, lr_m_at_rv) = match &lr_state {
        None => (None, None),
        Some((msg, _, _, _, _)) => {
            let (c_rho, y_rho) = clr::geom_point(rho, lr_dims.n_r_vars)
                .expect("a squeezed ρ is a legal geometric base");
            let low: Vec<E> = r_v.iter().chain(&y_rho).copied().collect();
            let at = zkml_reduction::sumcheck_ext::eval_base_at_ext(
                &msg[..lr_dims.slot_len()],
                &low,
            );
            // LC3: `M(r_v ‖ y_rho)` stays a prover witness of the p312 M unit; no rho claim at tag 3.
            if !lc_arm {
                lr_claims.push(EvalClaim { point: lr_dims.point_mantissa(&low), value: at });
            }
            (Some(at), Some(c_rho * at))
        }
    };
    let (
        tie,
        logits_final,
        logits_value,
        logits_point,
        k_point,
        mu_t,
        unembed,
        normed_final,
        w_final,
        w_open,
        p312_masked,
        p312_a_n_kappa,
        normed_claim_opt,
    ) = if p312_live {
        #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
        {
            use ark_ff::Zero;
            let (msg, _, _, _, _) = lr_state.as_ref().expect("p312_live requires committed logit rows");
            let rs = rowscale.expect("p312_live requires committed rowscale");
            let lf = logit_frac(x_final_frac, w_unemb_frac).expect("logit_frac fits budget");
            let rs_frac = rs.fracs[zkml_reduction::committed_rowscale::SLOT_FINAL];
            let m_col = &msg[..vocab];
            let m_at_rv = lr_m_at_rv.expect("p312_live requires M_0(r_v)");
            let p312_out = prove_p312_gpu(
                p, normed, w_unemb, rf, logits, m_col, m_at_rv, dims, out.pos(0), lf, rs_frac,
                &r_v, p4_live, stmt, t,
            )
            .unwrap_or_else(|e| panic!("prove_p312_gpu failed: {e}"));
            let lp: Vec<E> = r_v.iter().chain(&p312_out.r_s).copied().collect();
            let nc_point: Vec<E> = p312_out.k_point.iter().chain(&p312_out.r_s).copied().collect();
            (
                zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
                E::zero(),
                E::zero(),
                lp,
                p312_out.k_point,
                Some(p312_out.mu_ds_wire),
                zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
                p312_out.a_n,
                E::zero(),
                crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()),
                Some(p312_out.proof),
                Some((p312_out.a_n, p312_out.kappa_n)),
                EvalClaim { point: nc_point, value: p312_out.a_n },
            )
        }
        #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
        {
            panic!("p312_live prover requires cuda_kernels + skel features");
        }
    } else {
        let (tie_sum, tie, r_s, q_final, logits_final) =
            crate::profile::timed("head.sound.tie", || {
                use rayon::prelude::*;
                let g: Vec<E> = match crate::gpu1to1_hook!(A8, "a8.tie",
                    crate::gpu1to1::a8::hook_tie(p, logits, &r_v, s, vocab)) {
                    Some(g) => g,
                    None => (0..s)
                    .into_par_iter()
                    .map(|i| {
                        zkml_reduction::sumcheck_ext::eval_base_at_ext(
                            &logits[i * vocab..(i + 1) * vocab],
                            &r_v,
                        )
                    })
                    .collect(),
                };
                let q = match lr_on {
                    false => response_tie_weights(out, rho, dims.n_s_vars),
                    true => {
                        let a = row_mantissa_factors(&rf_out, x_final_frac, w_unemb_frac)
                            .expect("the head's row scales are invertible dyadics");
                        response_tie_weights_scaled(out, rho, dims.n_s_vars, &a)
                            .expect("one factor per claimed position")
                    }
                };
                let (sum, proof, point, q_f, g_f) = crate::sumcheck_ext::prove_ext(&q, &g, t);
                (sum, proof, point, q_f, g_f)
            });
        debug_assert_eq!(
            tie_sum,
            match lr_rho_at {
                None => response_tie_sum(&logit_rows, &r_v, rho, dims.n_vocab_vars),
                Some(at) => clr::geom_point(rho, lr_dims.n_r_vars).expect("legal base").0 * at,
            },
            "the tie's claimed sum must be the ρ-fold the VERIFIER computes — off the arm from \
             the revealed rows, on it from one evaluation of the committed column"
        );
        let _ = q_final;
        let logits_point: Vec<E> = r_v.iter().chain(&r_s).copied().collect();

        // (2) Unembed matmul reduction (toolkit): the logits claim
        //       L(r_v, r_s) = Σ_k normed(r_s, k) · W(k, r_v)
        // is a product sum-check over the contracted k axis, on two operands built
        // RESIDENT. This is the TOP of the chain, so the claim VALUE is the
        // sum-check's own claimed sum: the full `s × vocab` logits tensor never has
        // to be materialized or evaluated to state the claim.
        let (mm_sum, normed_claim, w_claim, mm) = crate::profile::timed("head.sound.unembed", || {
            reduce::matmul_reduce_top_v4(
                p, normed, w_unemb, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars, &logits_point, t, "unembedding",
            )
        });
        // The value the chain is driven from is the TIE's, not the GEMM's: the
        // verifier has no `normed` to take a claimed sum off, it has the revealed
        // rows and the tie. Honest, the two are the same number.
        debug_assert_eq!(mm_sum, logits_final, "the tie and the unembed GEMM must state one claim");
        let logits_value = logits_final;
        let k_point: Vec<E> = normed_claim.point[..dims.n_model_vars].to_vec();

        // (3) Discharge the weight claim against the commitment (point layout for a
        // `dm × vocab` row-major matrix: low vars = vocab, high vars = dm).
        let w_open = if crate::v4_route::on() {
            if !crate::v4_route::msc_on() {
                crate::v4_route::claim("unembedding", &w_claim.point, w_claim.value);
            }
            crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
        } else {
            let (w_val, w_open) =
                crate::profile::timed("head.sound.open_unemb", || pcs.open_ext(w_unemb_prover, &w_claim.point, t));
            debug_assert_eq!(w_val, w_claim.value, "unembed opening must equal the sum-check's weight claim");
            w_open
        };
        (
            tie,
            logits_final,
            logits_value,
            logits_point,
            k_point,
            mm.mu_t,
            mm.sumcheck,
            mm.a_final,
            mm.b_final,
            w_open,
            None,
            None::<(E, E)>,
            normed_claim,
        )
    };
    let (_r_v_slice, r_s_slice) = logits_point.split_at(dims.n_vocab_vars);

    let (x_final_claim, norm_sc, u_final, x_final_final, p4_masked) = if p4_live {
        #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
        {
            use ark_ff::Zero;
            let rs = rowscale.expect("p4_live requires committed rowscale");
            let (a_n, kappa_n) = p312_a_n_kappa.expect("p4_live requires masked Unembed DS (p312_live)");
            let rs_frac = rs.fracs[rs.slot];
            let (xc, p4p) = crate::profile::timed("head.sound.norm", || {
                prove_p4_gpu(p, x_final, rf, rs.c, rs_frac, dims, r_s_slice, &k_point, a_n, kappa_n, stmt, t)
            })
            .unwrap_or_else(|e| panic!("prove_p4_gpu failed: {e}"));
            (
                xc,
                zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
                E::zero(),
                E::zero(),
                Some(p4p),
            )
        }
        #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
        {
            let _ = (r_s_slice, p312_a_n_kappa);
            panic!("p4_live prover requires cuda_kernels + skel features");
        }
    } else {
        let _ = (r_s_slice, p312_a_n_kappa);
        let (xc, norm) = crate::profile::timed("head.sound.norm", || {
            reduce::rowscale_reduce_arm(
                p,
                x_final,
                rf,
                rowscale,
                dims.n_s_vars,
                dims.n_model_vars,
                &normed_claim_opt,
                t,
            )
        });
        (xc, norm.sumcheck, norm.u_final, norm.x_final, None)
    };
    debug_assert_eq!(x_final_claim.point[..dims.n_model_vars], k_point[..], "column point is preserved");

    let (x_final_claim, rowscale_cert, x_final_batch) =
        if crate::rowscale_certify::rowscale_cert_version() >= 1 {
            let rms = crate::rowscale_certify::site_params(dims.n_model_vars, x_final_frac, rf)
                .expect("the head's public row scale is a vector of positive dyadics");
            let (cert_claim, cert) = crate::rowscale_certify::prove_rowscale_certificate(
                p, x_final, &rms, dims.n_s_vars, t,
            );
            let (fused, batch) = reduce::batch_claims(
                p,
                x_final,
                dims.n_s_vars + dims.n_model_vars,
                &[x_final_claim, cert_claim],
                t,
            );
            (fused, Some(cert), Some(batch))
        } else {
            (x_final_claim, None, None)
        };

    // **THE ARGMAX, PROVEN: LAST, AND ONCE.** The verifier's twin is
    // `verify_committed_logit_rows`, and this block is its mirror image: squeeze
    // `ξ`, raise the two reconstruction claims, run the SHARED-α range lookup
    // over the limb sub-cube, raise its witness ties, then ONE batch and ONE
    // opening for the whole list.
    let logit_rows_c = lr_state.map(|(msg, dev, st, c, max)| {
        let _rg = crate::profile::region("head.logit_row");
        let n = lr_dims.slot_len();
        // LC3-BEGIN: tag 3 squeezes the 17 `xi_v` draws and raises `LC-r` (no `xi_at`, no limb claim).
        let xi_at = if lc_arm {
            let xi_v = clr::xi_v(t);
            lc3_raise_lc_r(&msg, lr_dims, &xi_v, out.response[0]);
            <E as ark_ff::Zero>::zero()
        } else {
        // LC3-END
        let xi: Vec<E> = (0..lr_dims.n_low_vars())
            .map(|_| zkml_reduction::goldilocks::challenge_goldilocks2(t))
            .collect();
        let xi_at = zkml_reduction::sumcheck_ext::eval_base_at_ext(&msg[..n], &xi);
        let (_c2, y2) = clr::limb_point().expect("2^15 is a legal geometric base");
        // **THE PROVER STATES WHAT IT COMMITTED; THE VERIFIER STATES WHAT THE
        // IDENTITY DEMANDS.** This evaluation is read off the limb sub-cube, not
        // derived from `C̃(ξ) − M̃(ξ) − L̃T(ξ)` the way
        // `verify_committed_logit_rows` derives it. For an honest prover the two
        // are one number; for a FORGING one: a claimed token that is not the
        // row's argmax: they differ, and the difference is what the batch and
        // the one opening refuse. Deriving it here instead would make the
        // forgery inexpressible and the negative gate untestable, which is the
        // same rule `prove_resident_head_sound` follows for the output claim.
        let limb_at = zkml_reduction::sumcheck_ext::eval_base_at_ext(
            &msg[clr::SLOT_LIMB0 * n..(clr::SLOT_LIMB0 + clr::LOGIT_LIMBS) * n],
            &xi.iter().chain(&y2).copied().collect::<Vec<E>>(),
        );
        lr_claims.push(EvalClaim { point: lr_dims.point_mantissa(&xi), value: xi_at });
        lr_claims.push(EvalClaim { point: lr_dims.point_limbs(&xi, &y2), value: limb_at });
        xi_at
        }; // LC3

        // ---- THE RANGE LOOKUP, SHARED-α ----------------------------------
        let headft_live = {
            #[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
            {
                c2 && zkml_reduction::skel::private_v4()
                    && zkml_reduction::skel::v4v::rtie_c1b::head_ft::headft_masked_now()
            }
            #[cfg(not(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3")))]
            {
                false
            }
        };
        assert!(headft_live || !lc_arm, "the tag-3 arm needs the live masked head FT"); // LC3
        let ft = if headft_live {
            #[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
            {
                let lay = crate::skel::v4::end::layout().expect("headft_live requires v4 layout");
                let limb_msg = &msg[clr::SLOT_LIMB0 * n..(clr::SLOT_LIMB0 + clr::LOGIT_LIMBS) * n];
                let masked = crate::profile::timed("head.logit_row.ft_masked", || {
                    crate::gpu_ft_rtie::prove_logit_range_masked(
                        (1, lay.seq, lay.layers),
                        lr_dims,
                        limb_msg,
                        t,
                    )
                })
                .unwrap_or_else(|e| panic!("prove_logit_range_masked failed: {e}"));
                // LC3-BEGIN: tag 3 batches exactly `[LC-z]`, with the value read off the committed
                // cell (the verifier holds the constant 0, so a planted pad cell is refused).
                if lc_arm {
                    use zkml_reduction::skel::v4v::head_argmax_lc as lc;
                    lr_claims.push(EvalClaim { point: lc::lc_z_point(lr_dims), value: lift(msg[lc::V_STAR]) });
                    debug_assert_eq!(lr_claims.len(), 1, "tag 3 batches exactly [LC-z]");
                    clr::LogitRowFt::ArgmaxLc(Box::new(masked))
                } else {
                // LC3-END
                debug_assert_eq!(
                    lr_claims.len(),
                    out.len() + 3,
                    "masked head FT discharges witness ties at O_end (L_tieQ), leaving R + 3 claims"
                );
                clr::LogitRowFt::Masked(masked)
                } // LC3
            }
            #[cfg(not(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3")))]
            {
                unreachable!("headft_live requires cuda_kernels + skel + field_k3")
            }
        } else {
            let table = clr::range_table();
            let w = crate::profile::timed("head.logit_row.witness", || clr::range_witness(&msg, lr_dims));
            let gpu = crate::logup_ftree::FTreeGpu::from_env();
            let (t_pad, m_pad) = match crate::v4_route::take_mult("logit_limb_mult").filter(|_| c2 && zkml_reduction::skel::private_v4()) {
                Some(mut m_pad) => {
                    let padded = table.len().next_power_of_two();
                    m_pad.resize(padded, B::from(0u64));
                    let mut t_pad = table.clone();
                    t_pad.resize(padded, table[0]);
                    (t_pad, m_pad)
                }
                None => {
                    let m = crate::profile::timed("arg.ftree.mult", || {
                        zkml_reduction::committed_cast_logup::multiplicities_ext(&w, &table)
                    })
                    .expect("every argmax difference limb is a 15-bit integer — `limbs_of` screened it");
                    crate::logup_ftree::pad_table_ext(&table, &m)
                }
            };
            let n_t = clr::range_table_vars();
            let hide_m = zkml_reduction::logup_ftree_verify::multiplicity_hides(
                n_t,
                pcs.queries,
                w_unemb_c.hide,
            );
            // S4, E-18 form C: at version 4 private `m` is the oracle-6 slot logit_limb_mult (no root).
            let m_committed = (!c2).then(|| {
                crate::profile::timed("arg.ftree.mcommit", || crate::logup_ftree::commit_col_hiding(pcs, &m_pad, n_t, hide_m))
            });
            t.absorb_bytes(clr::LOGIT_RANGE_TAG);
            t.absorb_u64s(&[clr::LOGIT_LIMB_BITS as u64]);
            if let Some((_, m_comm)) = &m_committed {
                zkml_reduction::hash_pcs::MultilinearPcsExt::absorb_commitment_root(pcs, m_comm, t);
            }
            let mut sides = Vec::with_capacity(
                zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES,
            );
            let mut tabs = Vec::with_capacity(sides.capacity());
            let mut m_ats = Vec::with_capacity(sides.capacity());
            let mut m_proofs = Vec::with_capacity(sides.capacity());
            for _ in 0..zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES {
                // INSTANCE `k`'s α, squeezed after the WHOLE of instance `k-1`'s
                // transcript: `shared_alpha_soundness_bits`' independence
                // hypothesis, and the reason the bound squares.
                let alpha = zkml_reduction::goldilocks::challenge_goldilocks2(t);
                let (side, zeta_w, _pw, qw) =
                    crate::logup_ftree::prove_ftree_side_at(&w, None, alpha, t, gpu)
                        .expect("α collided with a leaf — reprove");
                let (tab, zeta_t, pt, _qt) =
                    crate::logup_ftree::prove_ftree_side_at(&t_pad, Some(&m_pad), alpha, t, gpu)
                        .expect("α collided with a table entry — reprove");
                let (m_at, m_at_proof) = match &m_committed {
                    Some((m_prover, _)) => crate::profile::timed("arg.ftree.open", || pcs.open_ext(m_prover, &zeta_t, t)),
                    None => {
                        // E-18 (3): m(zeta_t) is the table numerator; 1 single claim per instance.
                        crate::v4_route::claim6("logit_limb_mult", &zeta_t, pt);
                        (pt, crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
                    }
                };
                // The witness-side tie, `w(ζ) = α − q_n(ζ)`: the value the verifier
                // DERIVES from the same side, raised as one claim on the limb half.
                lr_claims
                    .push(EvalClaim { point: lr_dims.point_witness(&zeta_w), value: alpha - qw });
                sides.push(side);
                tabs.push(tab);
                m_ats.push(m_at);
                m_proofs.push(m_at_proof);
            }
            debug_assert_eq!(
                lr_claims.len(),
                out.len() + 3 + zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES,
                "one claim per claimed position, the ρ-fold, the two reconstruction claims \
                 and one witness tie per α"
            );
            let m_comm = match m_committed {
                Some((_, m_comm)) => m_comm,
                None => crate::v4_route::c2_zero_commitment(hide_m),
            };
            clr::LogitRowFt::Clear {
                sides: to_instances(sides),
                shared: zkml_reduction::logup_ftree_verify::FTreeSharedTableProof {
                    m_comm,
                    tab: to_instances(tabs),
                    m_at: to_instances(m_ats),
                    m_at_proof: to_instances(m_proofs),
                },
            }
        };
        // ---- ONE BATCH, ONE OPENING --------------------------------------
        let (joined, batch) = crate::profile::timed("head.logit_row.batch", || {
            reduce::batch_claims_at(p, &dev, lr_dims.n_vars(), &lr_claims, t, "logit_row_batch")
        });
        let open = match &st {
            Some(st) => {
                let (v, open) = crate::profile::timed("head.logit_row.open", || pcs.open_ext(st, &joined.point, t));
                debug_assert_eq!(v, joined.value, "the logit-row opening must equal its batch");
                open
            }
            None => {
                // E-18 (3): the joined opening is the (c2) linear claim; no event on `t`.
                crate::v4_route::c2_joined("logit", &joined.point, joined.value);
                crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
            }
        };
        // LC3-BEGIN: tag 3 carries no root, `max`, `rho_at` or `xi_at`.
        if lc_arm {
            return clr::CommittedLogitRowProof {
                root: [0u8; 32],
                max: Vec::new(),
                rho_at: <E as ark_ff::Zero>::zero(),
                xi_at: <E as ark_ff::Zero>::zero(),
                ft,
                batch,
                open,
            };
        }
        // LC3-END
        clr::CommittedLogitRowProof {
            root: c.root,
            max,
            rho_at: lr_rho_at.expect("the arm raised its ρ-fold claim"),
            xi_at,
            ft,
            batch,
            open,
        }
    });

    SoundHeadOutcome {
        logits_point,
        logits_value,
        out: out.clone(),
        x_final_claim,
        proof: SoundHeadProof {
            logit_rows: match logit_rows_c {
                // **THE PLAINTEXT LEAVES THE WIRE.** This is the line the whole
                // flag exists for.
                Some(_) => Vec::new(),
                None => logit_rows,
            },
            logit_rows_c,
            tie,
            logits_final,
            rowscale_out,
            rowscale_cert,
            x_final_batch,
            mu_t,
            unembed,
            normed_final,
            w_final,
            w_open,
            norm: norm_sc,
            u_final,
            x_final_final,
            p312_masked,
            p4_masked,
        },
    }
}

/// Y9: the logit message and its maxima, built once by the model (staged
/// before BR14 as the (c2) slots) and taken by the head. Scrubbed on drop.
pub(crate) struct StagedLogit {
    msg: Vec<B>,
    max: Vec<B>,
    dims: clr::LogitRowDims,
}

impl Drop for StagedLogit {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.msg);
        zkml_reduction::wipe::scrub_vec(&mut self.max);
    }
}

thread_local! {
    static STAGED_LOGIT: std::cell::RefCell<Option<StagedLogit>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn stage_logit(msg: Vec<B>, max: Vec<B>, dims: clr::LogitRowDims) {
    STAGED_LOGIT.with(|c| {
        let mut c = c.borrow_mut();
        assert!(c.is_none(), "STAGED: a second logit message staged in 1 proof");
        *c = Some(StagedLogit { msg, max, dims });
    });
}

pub(crate) fn clear_staged_logit() {
    STAGED_LOGIT.with(|c| *c.borrow_mut() = None);
}

/// Version 4 private takes the staged message (none staged is a refusal); every
/// other mode builds its own. The dims must match the staging site's.
pub(crate) fn take_staged_logit(c2: bool, dims: clr::LogitRowDims) -> Option<(Vec<B>, Vec<B>)> {
    if !(c2 && zkml_reduction::skel::private_v4()) {
        return None;
    }
    let mut s = STAGED_LOGIT
        .with(|c| c.borrow_mut().take())
        .expect("STAGED: private version 4 reached the head with no staged logit message");
    assert!(s.dims == dims, "STAGED: the staged logit message has other dims than the head's");
    Some((std::mem::take(&mut s.msg), std::mem::take(&mut s.max)))
}

/// LC3: the prover raises `LC-r` through `route::lin_claim` (oracle 6, data only). The value is read off
/// the committed columns; the verifier recomputes `-lt~_{t_0}(xi_v)` and an honest prover agrees.
#[cfg(feature = "skel")]
fn lc3_raise_lc_r(msg: &[B], lr_dims: clr::LogitRowDims, xi_v: &[E], t0: usize) {
    use zkml_reduction::skel::v4v::head_argmax_lc as lc;
    let n = lr_dims.slot_len();
    let cells = 1usize << lr_dims.n_vocab_vars;
    let ev = |from: usize| zkml_reduction::sumcheck_ext::eval_base_at_ext(&msg[from..from + cells], xi_v);
    let mut at = ev(clr::SLOT_MANTISSA * n);
    for j in 0..clr::LOGIT_LIMBS {
        let w = lift(B::from(1u64 << (clr::LOGIT_LIMB_BITS as usize * j)));
        at += w * ev((clr::SLOT_LIMB0 + j) * n);
    }
    at += lc::lc_r_t0_coef(xi_v) * lift(msg[t0]);
    let lay = crate::skel::v4::end::layout().expect("LC-r: the proof-end layout");
    let stmt_b = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    let slots = zkml_reduction::fasr_next::c2p_verify::v4::boundary_slot_table_at(lay.seq, lay.layers, stmt_b)
        .expect("LC-r: the boundary slot table");
    let claim = lc::lc_r_claim(&slots, xi_v, t0, at).unwrap_or_else(|e| panic!("LC-r: {}", e.why));
    crate::skel::v4::route::lin_claim(claim);
}

#[cfg(not(feature = "skel"))]
fn lc3_raise_lc_r(_: &[B], _: clr::LogitRowDims, _: &[E], _: usize) {
    unreachable!("the tag-3 arm needs the skel feature")
}
