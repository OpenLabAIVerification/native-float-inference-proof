//! Convergence increment 2: the RESIDENT claim-plumbing toolkit.
//!
//! Increment 1 ([`crate::resident::head::sound`]) showed a sound, Fiat–Shamir,
//! chained reduction can run entirely on [`DeviceResident`] buffers. Chaining
//! that claim on down through the layers means re-deriving, on resident buffers,
//! the same handful of reductions the host prover (Prover A) composes everywhere:
//!
//! | host (Prover A)                              | here (resident)      |
//! |----------------------------------------------|----------------------|
//! | `stark::mlp::ext::prove_chained_matmul_ext`    | [`matmul_reduce`]    |
//! | `stark::norm::prove_rmsnorm_matrix_chained_*` (row-scale part) | [`rowscale_reduce`] |
//! | `eval_base_at_ext` on a witness              | [`eval_claim`]       |
//! | the residual `x3 = x2 + M` claim split       | [`split_sum_claim`]  |
//! | `stark::attn::ext::prove_batch_n_ext`          | [`batch_claims`]     |
//! | `stark::train::ext::prove_backward_matmul_ext` | [`outer_reduce`]     |
//! | `stark::train::ext::prove_backward_input_matmul_ext` | [`matmul_reduce_bt`] |
//!
//! The two BACKWARD entries are more than transcriptions: both host provers must
//! be handed a materialized transpose (`xᵀ`, `Wᵀ`) because
//! `prove_matmul_virtual_ext` always contracts its first operand's ROW axis. A
//! resident restriction folds EITHER axis of the buffer already on the device, so
//! the resident twins take the untransposed operand and the O(2ⁿ) transpose copy
//!: `GpuPipeline::transpose_resident`, which the backward otherwise calls
//! pervasively: never exists.
//!
//! Each is the SAME protocol as its host counterpart (same transcript discipline,
//! same soundness argument) with every O(2ⁿ) object replaced by a resident handle
//! and every O(2ⁿ) operation replaced by a [`GpuPipeline`] op: `restrict`,
//! `sumcheck_resident`, `product_sum`, `eq_ext_resident`, `rlc_ext_resident`.
//! Only eq-vectors, transcript scalars and per-claim values cross the bus.
//!
//! **Point layout** (the codebase-wide row-major MLE convention, little-endian):
//! a `rows × cols` buffer stored at `row·cols + col` has its COLUMN variables in
//! the LOW positions of a claim point and its ROW variables in the HIGH ones, so
//! a point reads `[c_vars ‖ r_vars]`. Every function here documents which part it
//! consumes and which it re-randomizes.
//!
//! Each reduction returns a small proof; the paired `verify_*` re-runs the
//! verifier's side against the same transcript. They are deliberately standalone
//! (not fused into one whole-model proof struct) so a layer port can compose them
//! in whatever order the dataflow dictates: which is exactly how the head is
//! assembled in [`crate::resident::head::sound`].

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;
use ark_ff::Zero;
use crate::hash_pcs::MultilinearPcsProve;
use crate::stark::norm::RmsNormProve;

pub use zkml_reduction::resident::reduce::{
    verify_batch_claims, verify_cast_reduce, verify_cast_reduce_blocked,
    verify_cast_reduce_scaled, verify_dmul_reduce, verify_dsoftmax_reduce,
    verify_lookup_reduce, verify_matmul_reduce, verify_matmul_reduce_bt, verify_outer_reduce,
    verify_sgd_reduce, BatchClaimsProof, CastReduceProof, LookupReduceProof,
    MatmulBtReduceProof, MatmulReduceProof,
};

pub use zkml_reduction::resident::reduce::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// eval_claim: the resident MLE evaluation.
// ---------------------------------------------------------------------------

/// Evaluate a resident base matrix's multilinear extension at `point`
/// (`[c_vars ‖ r_vars]`), resident: restrict the rows by the row eq-weights (an
/// on-device base×ext GEMV) and dot the result against the column eq-weights.
/// Nothing O(rows·cols) leaves the device: only the two eq-vectors go in and one
/// scalar comes out.
pub fn eval_claim(
    p: &mut GpuPipeline,
    m: &DeviceResident<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    point: &[E],
) -> E {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    assert_eq!(m.len(), rows * cols, "eval_claim shape");
    assert_eq!(point.len(), n_row_vars + n_col_vars, "eval_claim point arity");
    let (p_c, p_r) = point.split_at(n_col_vars);
    let eq_r = eq_weights_ext(p_r);
    let folded = p.restrict_dev(m, &eq_r, rows, cols, true); // len cols, resident
    let eq_c = p.eq_ext_resident(p_c);
    p.product_sum(&folded, &eq_c)
}

// ---------------------------------------------------------------------------
// matmul_reduce: a claim on C = A·B reduces to claims on A and B.
// ---------------------------------------------------------------------------

/// Reduce a claim on `C = A·B` (`A`: `2^n_a_row_vars × 2^n_k_vars`, `B`:
/// `2^n_k_vars × 2^n_b_col_vars`, both resident row-major) to a claim on `A` and
/// a claim on `B`, via a product sum-check over the contracted axis:
///
/// ```text
///   C(r_j, r_i) = Σ_k A(r_i, k)·B(k, r_j)
/// ```
///
/// `c_claim.point` is `[r_j (b_col vars) ‖ r_i (a_row vars)]`. The returned
/// A-claim is at `[k_point ‖ r_i]` and the B-claim at `[r_j ‖ k_point]`: the
/// same layout `stark::mlp::ext::prove_chained_matmul_ext` produces, so a committed
/// `B` is opened at the B-claim point exactly as on the host.
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, MatmulReduceProof) {
    let (value, a_claim, b_claim, proof) = matmul_reduce_top(
        p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, &c_claim.point, t,
    );
    debug_assert_eq!(value, c_claim.value, "matmul_reduce must discharge the C claim");
    (a_claim, b_claim, proof)
}

/// [`matmul_reduce`] at the TOP of a chain, where no upstream claim VALUE exists
/// yet: only the point the claim is made at (e.g. a Fiat–Shamir point over the
/// model's public output). The sum-check's own claimed sum IS `C(point)`, so this
/// costs exactly the same as `matmul_reduce`: the value is a by-product, never a
/// separate O(2ⁿ) evaluation of `C` (indeed `C` need not be materialized at all).
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_top(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    point: &[E],
    t: &mut Transcript,
) -> (E, EvalClaim<E>, EvalClaim<E>, MatmulReduceProof) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A6,
        "H30a:a6.matmul",
        t,
        crate::gpu1to1::a6::hook_matmul_reduce_top(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, point, t)
    ) {
        return r;
    }
    let (a_rows, k, b_cols) = (1usize << n_a_row_vars, 1usize << n_k_vars, 1usize << n_b_col_vars);
    assert_eq!(a.len(), a_rows * k, "matmul_reduce: A shape");
    assert_eq!(b.len(), k * b_cols, "matmul_reduce: B shape");
    assert_eq!(point.len(), n_b_col_vars + n_a_row_vars, "matmul_reduce: C claim layout");
    let (r_j, r_i) = point.split_at(n_b_col_vars);

    let f = p.restrict_dev_point(a, r_i, a_rows, k, true); // A rows folded → len k
    let g = p.restrict_dev_point(b, r_j, k, b_cols, false); // B cols folded → len k
    let rs = p.sumcheck_resident(&f, &g, t);

    let a_point: Vec<E> = rs.point.iter().chain(r_i).copied().collect();
    let b_point: Vec<E> = r_j.iter().chain(&rs.point).copied().collect();
    (
        rs.claimed_sum,
        EvalClaim { point: a_point, value: rs.f_final },
        EvalClaim { point: b_point, value: rs.g_final },
        MatmulReduceProof { sumcheck: rs.proof, a_final: rs.f_final, b_final: rs.g_final, mu_t: None, masked: None },
    )
}

/// 1 masked weight sum-check on device operands `f` (activation side) and `g` (weight side,
/// secret): the MSC events on `t`, the closing claim and the messages into the MSC route.
/// `w_point` builds the weight point from the sum-check point. Returns the claimed sum `mu`,
/// the activation final and the masked run (rounds, point).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn masked_weight_ds(
    p: &mut GpuPipeline,
    f: &DeviceResident<E>,
    g: &DeviceResident<E>,
    t: &mut Transcript,
    w_offset: u64,
    w_log: u32,
    w_point: &dyn Fn(&[E]) -> Vec<E>,
) -> crate::gpu_ntt::MaskedRun {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let k = f.len().trailing_zeros() as usize;
    // L2 (WDS_RAISE): where the live form is on (part 13 key AND the L7 switch of `msc_ds`) every weight DS
    // runs on the degree table (on at exact 0xF6); every other byte takes the degree 2 path below.
    if crate::skel::p13_route::form_live_now() {
        return masked_weight_ds_live(p, f, g, t, w_offset, w_log, w_point);
    }
    let mut it = crate::skel::msc_route::next(k).unwrap_or_else(|e| panic!("{e}"));
    let effs = std::mem::take(&mut it.effs);
    c6_weight_ds_in(w_offset, w_log);
    let mut run = p.sumcheck_resident_masked(f, g, t, effs, &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t));
    absorb_ext(&mut TView::new(t), SC_FINALS, &[run.f_final]);
    // a refusal (a clear part 13 final at exact 0xF6) or an unwind zeroes `run.f_final` before it continues
    crate::skel::msc_route::finish_scrubbing(&mut run.f_final, |c| {
        crate::skel::msc_route::finish(&it, run.eps, run.mu_t, &run.proof.round_polys, &run.point, c, run.v, w_offset, w_log, w_point(&run.point))
    })
    .unwrap_or_else(|e| panic!("{e}"));
    run
}

/// T39b C6 (exact 0xF6): a 1-input port unit (`swiglu`, `q_rope`, `k_rope`) whose claim is a masked C6 claim
/// runs on it as its input claim; its closing (`msc_route::layer_lin_claims_formb`) reads the mask home.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn c6_unit_input_claim(it: &crate::skel::msc_route::PortInst, site: &str, claim: &EvalClaim<E>) -> Result<(), String> {
    let (layer, place, idx) = crate::skel::msc_route::c6_unit_key(it)?;
    if crate::gpu1to1::t39b_c6_notes::c6_unit_input(layer, place, site, idx, claim)? {
        // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
        crate::gpu_ntt::set_msc_input_claim(claim.value);
    }
    Ok(())
}

/// T39b C6 (exact 0xF6): the weight DS of `down`, `gate_mm`, `wv_mm[g]` and `wo_mm[h]` runs on the masked
/// incoming claim of its note; its closing (`msc_route::finish`, `finish_d`) adds the `O_end` read.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn c6_weight_ds_in(w_offset: u64, w_log: u32) {
    use crate::gpu1to1::t39b_c6_notes as c6;
    let ws = crate::skel::msc_route::c6_weight_site(w_offset, w_log);
    if let Some(w_hat) = c6::c6_weight_ds_in_at(c6::c6_stmt(), ws, c6::c6_cur_layer()).unwrap_or_else(|e| panic!("{e}")) {
        // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
        crate::gpu_ntt::set_msc_input_claim(w_hat);
    }
}

/// A Secret scalar on the host: volatile-zeroed when it drops (every early return and unwind).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) struct SecretScalar(E);

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl SecretScalar {
    /// The value, for the one move into the atom (the atom zeroes its own copy on drop); the holder is zeroed here.
    fn take(&mut self) -> E {
        let v = self.0;
        crate::skel::msc_route::scrub_final(&mut self.0);
        v
    }

    /// A copy of the value for the arm that uses it (the holder keeps its own and zeroes it on drop).
    pub(crate) fn get(&self) -> E {
        self.0
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl Drop for SecretScalar {
    fn drop(&mut self) {
        crate::skel::msc_route::scrub_final(&mut self.0);
    }
}

/// L2 (WDS_RAISE): [`masked_weight_ds`] where part 13 is live. Every weight DS reads its degree table
/// (`msc_ds::weight_degs`): the embed gather keeps all rounds at degree 2 (public final, no atom); every other
/// DS is raised, `d' = 3` at the last round `t = k - 1`, with the atom `A = V + m kappa(r_t)` on the activation
/// operand (`MscAtom { t: k - 1, op: 0, m }`, `m` the home scalar of `msc_route::wds_home`). The device returns
/// the MASKED final `A`; the clear `c` never leaves the device. The mask words stay on the device (`9 k + 3`
/// words). `m` is the 3-word D2H of `port_home_scalar` (Secret-class note: same scrubbed copy, held in a
/// [`SecretScalar`]); a device derivation of `m` needs a new `.cu` and is not part of this lane.
/// The rounds come back in the carrier of `msc_ds::carry_rounds`; the closing claim is `finish_d`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn masked_weight_ds_live(
    p: &mut GpuPipeline,
    f: &DeviceResident<E>,
    g: &DeviceResident<E>,
    t: &mut Transcript,
    w_offset: u64,
    w_log: u32,
    w_point: &dyn Fn(&[E]) -> Vec<E>,
) -> crate::gpu_ntt::MaskedRun {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let k = f.len().trailing_zeros() as usize;
    let gather = crate::skel::msc_route::weight_slot_name(w_offset).as_deref() == Some("embedding");
    let raised = !gather;
    let mut it = crate::skel::msc_route::next_d(k, raised).unwrap_or_else(|e| panic!("{e}"));
    let degs = it.effs.degs();
    let effs = std::mem::take(&mut it.effs);
    let mut home_lq: Option<(u32, u32)> = None;
    if raised {
        let (space, q) = crate::skel::msc_route::wds_home(it.inst).unwrap_or_else(|e| panic!("{e}"));
        if space >= 1 {
            home_lq = Some((space - 1, q));
        }
        let seed = crate::skel::attempt::seed().unwrap_or_else(|e| panic!("{e}"));
        let mut words = Vec::new();
        let mut m = SecretScalar(home_scalar_from(seed, space, q, &mut words).unwrap_or_else(|e| panic!("{e}")));
        assert!(m.0 != <E as ark_ff::Zero>::zero(), "masked weight DS: the home scalar is 0 (the mask would not enter A)");
        // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
        crate::gpu_ntt::set_msc_atoms_at("wds", vec![crate::gpu_ntt::MscAtom { t: (k - 1) as u32, op: 0, m: m.take() }]);
    }
    c6_weight_ds_in(w_offset, w_log);
    let run = p
        .sumcheck_resident_masked_d(f, g, t, effs, &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t))
        .unwrap_or_else(|e| {
            crate::gpu_ntt::clear_msc_atoms();
            crate::gpu_ntt::clear_msc_input_claim();
            panic!("{e}")
        });
    // the device final already holds A(r) = V(r) + m kappa(r_t) (a plain V(r) for the gather): no host add
    let mut a = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a]);
    crate::skel::msc_route::finish_scrubbing(&mut a, |a_c| {
        crate::skel::msc_route::finish_d(&it, &degs, run.eps, run.mu_t, &run.rounds, &run.point, a_c, run.v, w_offset, w_log, w_point(&run.point))
    })
    .unwrap_or_else(|e| panic!("{e}"));
    if let Some((layer, q)) = home_lq {
        let r_last = run.point[k - 1];
        let one: E = ark_ff::One::one();
        let kappa = r_last * (one - r_last);
        crate::skel::p13_route::note(layer, it.inst, q, a, &run.point, kappa).unwrap_or_else(|e| panic!("{e}"));
    }
    let round_polys = zkml_reduction::skel::v4v::msc_ds::carry_rounds(&run.rounds, &degs).unwrap_or_else(|e| panic!("{e}"));
    crate::gpu_ntt::MaskedRun {
        mu: run.mu,
        mu_t: run.mu_t,
        eps: run.eps,
        proof: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys },
        point: run.point,
        v: run.v,
        f_final: a,
    }
}

/// [`matmul_reduce`] for a WEIGHT operand `b` under the private profile at statement
/// version 4 (MSC form D, spec 11.6 (d)): the sum-check runs masked on the device, the
/// weight final is never produced, and its closing claim goes to the MSC route (a linear
/// claim on the weight slot `(w_offset, w_log)` of oracle 5 for `O_end`). Returns the
/// activation claim and the proof with the masked rounds; `b_final` is zero (not sent).
/// `expect` is the claimed sum when the chain states it (`None` at the top of a chain).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_w(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    point: &[E],
    expect: Option<E>,
    t: &mut Transcript,
    w_offset: u64,
    w_log: u32,
) -> (E, EvalClaim<E>, MatmulReduceProof) {
    let (a_rows, k, b_cols) = (1usize << n_a_row_vars, 1usize << n_k_vars, 1usize << n_b_col_vars);
    assert_eq!(a.len(), a_rows * k, "matmul_reduce_w: A shape");
    assert_eq!(b.len(), k * b_cols, "matmul_reduce_w: B shape");
    assert_eq!(point.len(), n_b_col_vars + n_a_row_vars, "matmul_reduce_w: C claim layout");
    assert_eq!(w_log as usize, n_b_col_vars + n_k_vars, "matmul_reduce_w: weight slot size");
    let (r_j, r_i) = point.split_at(n_b_col_vars);
    let f = p.restrict_dev_point(a, r_i, a_rows, k, true);
    let g = p.restrict_dev_point(b, r_j, k, b_cols, false);
    let rj: Vec<E> = r_j.to_vec();
    let run = masked_weight_ds(p, &f, &g, t, w_offset, w_log, &|g: &[E]| rj.iter().chain(g).copied().collect());
    if let Some(v) = expect {
        debug_assert!(run.mu == v || crate::skel::msc_route::classc_ds(w_offset, w_log), "matmul_reduce_w must discharge the C claim (a masked class C DS runs on fa = x + kappa m)");
    }
    let a_point: Vec<E> = run.point.iter().chain(r_i).copied().collect();
    crate::skel::p13_route::note_act_point(&run.point, run.f_final, &a_point);
    (
        run.mu,
        EvalClaim { point: a_point, value: run.f_final },
        MatmulReduceProof { sumcheck: run.proof, a_final: run.f_final, b_final: E::zero(), mu_t: Some(run.mu_t), masked: None },
    )
}

/// [`matmul_reduce_top`] at the unembedding weight under the MSC route (see [`matmul_reduce_v4`]).
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_top_v4(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    point: &[E],
    t: &mut Transcript,
    kind: &str,
) -> (E, EvalClaim<E>, EvalClaim<E>, MatmulReduceProof) {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    if crate::v4_route::msc_on() {
        let (off, log) = crate::v4_route::weight_slot(kind, None).unwrap_or_else(|| panic!("MSC: no weight slot for {kind}"));
        let (mu, ac, pf) = matmul_reduce_w(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, point, None, t, off, log);
        return (mu, ac, EvalClaim { point: Vec::new(), value: E::zero() }, pf);
    }
    let _ = kind;
    matmul_reduce_top(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, point, t)
}

/// [`matmul_reduce`] at a WEIGHT operand: under the MSC route (private profile, version 4)
/// the masked form ([`matmul_reduce_w`]) with a placeholder weight claim (empty point, zero
/// value: no weight value is produced and no caller may open it); otherwise `matmul_reduce`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_v4(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    kind: &str,
    head: Option<(usize, usize)>,
) -> (EvalClaim<E>, EvalClaim<E>, MatmulReduceProof) {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    if crate::v4_route::msc_on() {
        let (off, log) = crate::v4_route::weight_slot(kind, head).unwrap_or_else(|| panic!("MSC: no weight slot for {kind}"));
        let (_mu, ac, pf) = matmul_reduce_w(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, &c_claim.point, Some(c_claim.value), t, off, log);
        return (ac, EvalClaim { point: Vec::new(), value: E::zero() }, pf);
    }
    let _ = (kind, head);
    matmul_reduce(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t)
}

// ---------------------------------------------------------------------------
// matmul_reduce_bt: the BACKWARD twin of matmul_reduce: a claim on
// grad_in = grad_out·Wᵀ reduces to claims on grad_out and on the SAME W the
// forward used, again with no transpose materialized.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_bt(
    p: &mut GpuPipeline,
    grad_out: &DeviceResident<B>,
    w: &DeviceResident<B>,
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    grad_in_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, MatmulBtReduceProof) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A6,
        "H30b:a6.matmul",
        t,
        crate::gpu1to1::a6::hook_matmul_reduce_bt(p, grad_out, w, n_s_vars, n_v_vars, n_w_row_vars, grad_in_claim, t)
    ) {
        return r;
    }
    let (s, v, dm) = (1usize << n_s_vars, 1usize << n_v_vars, 1usize << n_w_row_vars);
    assert_eq!(grad_out.len(), s * v, "matmul_reduce_bt: grad_out shape (s × V)");
    assert_eq!(w.len(), dm * v, "matmul_reduce_bt: W shape (dm × V)");
    assert_eq!(
        grad_in_claim.point.len(),
        n_w_row_vars + n_s_vars,
        "matmul_reduce_bt: grad_in claim layout [dm cols ‖ s rows]"
    );
    let (r_k, r_i) = grad_in_claim.point.split_at(n_w_row_vars);

    let eq_i = eq_weights_ext(r_i);
    let eq_k = eq_weights_ext(r_k);
    let f = p.restrict(grad_out, &eq_i, s, v, true);
    let g = p.restrict(w, &eq_k, dm, v, true); // g[j] = Σ_k eq_k[k]·W[k][j]
    let rs = p.sumcheck_resident(&f, &g, t);
    debug_assert_eq!(rs.claimed_sum, grad_in_claim.value, "matmul_reduce_bt must discharge the grad_in claim");

    let go_point: Vec<E> = rs.point.iter().chain(r_i).copied().collect();
    let w_point: Vec<E> = rs.point.iter().chain(r_k).copied().collect();
    (
        EvalClaim { point: go_point, value: rs.f_final },
        EvalClaim { point: w_point, value: rs.g_final },
        MatmulBtReduceProof { sumcheck: rs.proof, grad_out_final: rs.f_final, w_final: rs.g_final, mu_t: None },
    )
}

/// [`matmul_reduce_bt`] against a COMMITTED `W`: identical reduction, then the
/// W-claim is discharged on the spot by a PCS opening instead of being returned.
/// Emits the HOST `ChainedMatmulExtProof`, so `verify_backward_input_matmul_ext`
/// is the verifier verbatim.
///
/// Only the opening is host work: `pcs.open_ext` reads the committed prover state,
/// which is the host-side commitment the caller already owns: the resident buffer
/// is used for the reduction, not for the open.
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_bt_committed(
    p: &mut GpuPipeline,
    pcs: &crate::hash_pcs::LigeroPcs,
    grad_out: &DeviceResident<B>,
    w: &DeviceResident<B>,
    w_prover: &crate::hash_pcs::LigeroProverState<B>,
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    grad_in_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, crate::stark::mlp::ext::ChainedMatmulExtProof) {
    let (go_claim, w_claim, proof) =
        matmul_reduce_bt(p, grad_out, w, n_s_vars, n_v_vars, n_w_row_vars, grad_in_claim, t);
    let (w_val, b_proof) =
        crate::profile::timed("pcs.open", || pcs.open_ext(w_prover, &w_claim.point, t));
    debug_assert_eq!(w_val, w_claim.value, "open_ext eval must equal the sum-check's W claim");
    (
        go_claim,
        crate::stark::mlp::ext::ChainedMatmulExtProof {
            sumcheck: proof.sumcheck,
            a_final: proof.grad_out_final,
            b_final: proof.w_final,
            b_proof,
        },
    )
}

// ---------------------------------------------------------------------------
// outer_reduce: a claim on grad_W = Aᵀ·G reduces to claims on A and G, with no
// transpose ever materialized.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn outer_reduce(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    g: &DeviceResident<B>,
    n_s_vars: usize,
    n_a_col_vars: usize,
    n_g_col_vars: usize,
    grad_w_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, crate::stark::train::ext::BackwardMatmulProofExt) {
    let (s, dm, v) = (1usize << n_s_vars, 1usize << n_a_col_vars, 1usize << n_g_col_vars);
    assert_eq!(a.len(), s * dm, "outer_reduce: A shape (s × dm)");
    assert_eq!(g.len(), s * v, "outer_reduce: G shape (s × V)");
    assert_eq!(
        grad_w_claim.point.len(),
        n_g_col_vars + n_a_col_vars,
        "outer_reduce: grad_W claim layout [V cols ‖ dm rows]"
    );
    let (r_j, r_k) = grad_w_claim.point.split_at(n_g_col_vars);

    let eq_k = eq_weights_ext(r_k);
    let eq_j = eq_weights_ext(r_j);
    let f = p.restrict(a, &eq_k, s, dm, false);
    let h = p.restrict(g, &eq_j, s, v, false);
    let rs = p.sumcheck_resident(&f, &h, t);
    debug_assert_eq!(rs.claimed_sum, grad_w_claim.value, "outer_reduce must discharge the grad_W claim");

    let a_point: Vec<E> = r_k.iter().chain(&rs.point).copied().collect();
    let g_point: Vec<E> = r_j.iter().chain(&rs.point).copied().collect();
    (
        EvalClaim { point: a_point, value: rs.f_final },
        EvalClaim { point: g_point, value: rs.g_final },
        crate::stark::train::ext::BackwardMatmulProofExt {
            matmul: crate::stark::attn::ext::MatmulVirtualProofExt {
                sumcheck: rs.proof,
                a_final: rs.f_final,
                b_final: rs.g_final,
            },
        },
    )
}

// ---------------------------------------------------------------------------
// rowscale_reduce: a claim on N = diag(scale)·X reduces to a claim on X.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn rowscale_reduce(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, RowscaleReduceProof) {
    rowscale_reduce_arm(p, x, scale, None, n_row_vars, n_col_vars, n_claim, t)
}

/// [`rowscale_reduce`] with the row scales EITHER in the clear (`link == None`)
/// OR committed (`ZKML_COMMITTED_ROWSCALE=1`,
/// `zkml_reduction::committed_rowscale`). Prover twin of
/// [`zkml_reduction::resident::reduce::verify_rowscale_reduce_arm`], and the two
/// arms differ in exactly the two lines that verifier's do.
///
/// `scale` stays PLAINTEXT here on both arms: the prover owns the vector and has
/// to fold it into the sum-check's public operand either way. What the arm
/// changes is what is BOUND (the commitment root, not the vector) and what is
/// EMITTED (one claim on the concatenation, instead of the verifier's O(2ⁿ)
/// recomputation). The vector leaves the PROOF, not the prover.
#[allow(clippy::too_many_arguments)]
pub fn rowscale_reduce_arm(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    link: Option<zkml_reduction::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, RowscaleReduceProof) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A6,
        "H31p:a6.norm",
        t,
        crate::gpu1to1::a6::hook_rowscale(p, x, scale, link, n_row_vars, n_col_vars, n_claim, t)
    ) {
        return r;
    }
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    assert_eq!(x.len(), rows * cols, "rowscale_reduce shape");
    assert_eq!(scale.len(), rows, "one scale per row");
    assert_eq!(n_claim.point.len(), n_row_vars + n_col_vars, "rowscale_reduce claim layout");
    // FS-bind the public row scale before the first challenge: or, on the
    // committed arm, the COMMITMENT ROOT in its place, at the same point in the
    // stream. See `absorb_row_scales` / `committed_rowscale::absorb_row_scale_root`.
    match link {
        None => absorb_row_scales(t, scale),
        Some(rs) => crate::v4_route::absorb_row_scale_root(t, rows, rs.c),
    }
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);

    let eq_r = eq_weights_ext(r_r);
    let u: Vec<E> = eq_r.iter().zip(scale).map(|(&e, &s)| e * lift(s)).collect();
    let u_dev = p.upload_ext(&u);
    let xr = p.restrict_dev_point(x, r_c, rows, cols, false); // X cols folded → len rows
    let rs = p.sumcheck_resident(&u_dev, &xr, t);
    debug_assert_eq!(rs.claimed_sum, n_claim.value, "rowscale_reduce must discharge the N claim");

    // The one claim the committed arm raises, derived from the SAME two points
    // and the SAME `u_final` the verifier will derive it from.
    if let Some(link) = link {
        link.push_u_final(r_r, &rs.point, rs.f_final)
            .expect("an honest rowscale reduction's fused point is non-degenerate");
    }
    let x_point: Vec<E> = r_c.iter().chain(&rs.point).copied().collect();
    (
        EvalClaim { point: x_point, value: rs.g_final },
        RowscaleReduceProof { sumcheck: rs.proof, u_final: rs.f_final, x_final: rs.g_final, masked: None },
    )
}

/// MPORT-R (DEV, Part F): masked rowscale reduction (d = 2, `n_row_vars` rounds, 1 final).
/// Prover twin of `zkml_reduction::resident::reduce::masked_port::rowscale`: row scales
/// absorbed first, `mu_t` and the form (b) rounds from `p.sumcheck_resident_masked`, the one
/// masked final `x_final` absorbed (SC_FINALS), clear fields empty, `u_final` not sent.
/// `effs` are the unit's masks (the schedule's, never a private order). The scale vector is
/// public; the activation `x` stays on the device. Returns the closing data for the layer T2.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rowscale_masked_core(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m: E,
) -> Result<(EvalClaim<E>, RowscaleReduceProof, crate::gpu_ntt::MaskedRunD), String> {
    rowscale_masked_core_bind(p, x, scale, n_row_vars, n_col_vars, n_claim, t, effs, m, &mut |_| Ok(0))
}

/// [`rowscale_masked_core`] with the form (b) input binding of the N claim (weight 1).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rowscale_masked_core_bind(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m: E,
    bind: &mut dyn FnMut(&[(E, E)]) -> Result<usize, String>,
) -> Result<(EvalClaim<E>, RowscaleReduceProof, crate::gpu_ntt::MaskedRunD), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    assert_eq!(x.len(), rows * cols, "rowscale_masked shape");
    assert_eq!(scale.len(), rows, "one scale per row");
    assert_eq!(n_claim.point.len(), n_row_vars + n_col_vars, "rowscale_masked claim layout");
    let effs: crate::skel::msc_route::MaskEffs = effs.into();
    assert_eq!(effs.rounds(), n_row_vars, "one mask triple per round");
    absorb_row_scales(t, scale);
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    let eq_r = eq_weights_ext(r_r);
    let u: Vec<E> = eq_r.iter().zip(scale).map(|(&e, &s)| e * lift(s)).collect();
    let u_dev = p.upload_ext(&u);
    let xr = p.restrict_dev_point(x, r_c, rows, cols, false);
    if bind(&[(n_claim.value, E::from(1u64))])? > 0 {
        // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
        // Its run is probed: res.sumcheck_masked (gpu_pipeline.rs:2638).
        crate::gpu_ntt::set_msc_input_claim(n_claim.value);
    }
    // Z-L7: the device rounds carry the atom A = V + m kappa(r_t) on operand f (op 0), t = n-1.
    crate::gpu_ntt::set_msc_atoms_at("rowscale", vec![crate::gpu_ntt::MscAtom { t: (n_row_vars - 1) as u32, op: 0, m }]);
    let run = p
        .sumcheck_resident_masked_d(&xr, &u_dev, t, effs, &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t))
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    // The device final already holds A(r) = V(r) + m kappa(r_t); no host add (it would count m twice).
    let a_final = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_final]);
    debug_assert_eq!(run.mu, n_claim.value, "masked rowscale must discharge the N claim");
    let x_point: Vec<E> = r_c.iter().chain(&run.point).copied().collect();
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![a_final],
    };
    let proof = RowscaleReduceProof {
        sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
        u_final: E::zero(),
        x_final: E::zero(),
        masked: Some(masked),
    };
    Ok((EvalClaim { point: x_point, value: a_final }, proof, run))
}

#[cfg(test)]
pub static TEST_FORCE_PART_F: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rowscale_port_arm(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    link: Option<zkml_reduction::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    stmt: &[u8],
    site: &'static str,
    layer: u32,
) -> Result<(EvalClaim<E>, RowscaleReduceProof), String> {
    #[cfg(test)]
    let forced = TEST_FORCE_PART_F.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let forced = false;
    // is_part_f is true at 0xF4 and 0xF5 only (zkml_verifier::fasr_next::is_part_f), so every
    // other byte takes the version-4 arm below.
    if !forced && !crate::skel::msc_route::is_part_f(stmt) {
        return Ok(rowscale_reduce_arm(p, x, scale, link, n_row_vars, n_col_vars, n_claim, t));
    }
    // L1a (E-33 r4): the linked arm (0xF5 with part 5 off the clear list) proves the 2 atom unit
    // against the committed scale; 0x04 and 0xF4 never reach it.
    if rslink::linked_stmt(stmt) {
        return rslink::rowscale_linked_port_arm(p, x, scale, link, n_row_vars, n_col_vars, n_claim, t, site, layer);
    }
    // C1a (M-X81 a, CC-47): Part F is 0xF4 and 0xF5; scales stay in clear and the site
    // claim is derived from them (no per-site link absorb).
    if link.is_some() {
        eprintln!("{}", zkml_reduction::resident::reduce::masked_port::RS_LINK_OFF_LINE);
    }
    let mut degs = vec![2usize; n_row_vars];
    if let Some(last) = degs.last_mut() {
        *last = 3;
    }
    let mut it = crate::skel::msc_route::port_next(site, layer, n_row_vars, &degs)?;
    crate::skel::msc_route::register_port_unit(&it, &degs)?;
    let m = port_home_scalar(&it, 0)?;
    let (claim, proof, run) = rowscale_masked_core_bind(p, x, scale, n_row_vars, n_col_vars, n_claim, t, std::mem::take(&mut it.effs), m, &mut |ins| crate::skel::msc_route::port_edges_in(&it, site, ins))?;
    let (_, r_r) = n_claim.point.split_at(n_col_vars);
    let u: Vec<E> = eq_weights_ext(r_r).iter().zip(scale).map(|(&e, &s)| e * lift(s)).collect();

    let u_final = zkml_reduction::sumcheck_ext::eval_ext_mle(&u, &run.point);
    if let Some(rs) = link {
        rs.push_u_final(r_r, &run.point, u_final).ok_or_else(|| "rowscale derived claim: point fuse failed".to_string())?;
    }
    let phi = u_final * claim.value;
    crate::skel::msc_route::port_finish(&it, run.eps, run.mu_t, &run.point, &[claim.value], run.v)?;
    crate::skel::msc_route::port_phi_set(&it, phi);
    Ok((claim, proof))
}

/// Calls of the masked rowscale arm through [`rowscale_reduce_site`] (Part F reaches it, off never).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub static ROWSCALE_PORT_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Rowscale dispatcher of a port site (`mlp_norm`, `n1_norm`): Part F runs the masked arm
/// at `site` for the driver's current layer; else `rowscale_reduce_arm` (bytes unchanged).
/// Under Part F the A6 hook and the committed-scale link are refused by name.
#[allow(clippy::too_many_arguments)]
pub fn rowscale_reduce_site(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    link: Option<zkml_reduction::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
) -> (EvalClaim<E>, RowscaleReduceProof) {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    if part_f_now() {
        assert!(
            !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A6),
            "[V4] REFUSED the A6 rowscale hook under Part F (clear sum-check)"
        );
        let stmt = zkml_reduction::skel::sb13().expect("part_f_now holds a statement");
        let layer = port_layer().unwrap_or_else(|e| panic!("{e}"));
        ROWSCALE_PORT_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return rowscale_port_arm(p, x, scale, link, n_row_vars, n_col_vars, n_claim, t, stmt, site, layer)
            .unwrap_or_else(|e| panic!("{e}"));
    }
    let _ = site;
    rowscale_reduce_arm(p, x, scale, link, n_row_vars, n_col_vars, n_claim, t)
}

// ---------------------------------------------------------------------------
// split_sum_claim: a claim on S = A + B splits into claims on A and B.
// ---------------------------------------------------------------------------

/// Split a claim on an elementwise sum `S = A + B` (the residual joins:
/// `x2 = x + attn`, `x3 = x2 + M`). The MLE is linear, so ONE revealed value at
/// the claim point splits it: the prover evaluates `B` there (resident) and
/// absorbs it; the `A` claim is then forced as `S − B`. Returns
/// `(a_claim, b_claim)`; the revealed value is `b_claim.value`.
///
/// Sound because the revealed value is absorbed BEFORE any later challenge and
/// the `B` claim it induces must itself be discharged by B's own reduction: a
/// prover who reveals a wrong `B(r)` has to explain it downstream.
pub fn split_sum_claim(
    p: &mut GpuPipeline,
    b_buf: &DeviceResident<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    sum_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>) {
    let b_at = eval_claim(p, b_buf, n_row_vars, n_col_vars, &sum_claim.point);
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&b_at));
    (
        EvalClaim { point: sum_claim.point.clone(), value: sum_claim.value - b_at },
        EvalClaim { point: sum_claim.point.clone(), value: b_at },
    )
}

/// Reduce a claim on a cast OUTPUT `out = round_T(wide)` to a claim on the WIDE
/// input. With the per-element rounding revealed and checked in the integer
/// domain, both vectors are determined, so the reduction is a pair of MLE
/// evaluations: the input side of which runs resident against `wide`.
///
/// SOUNDNESS (mirror of `cast::prove_chained_multi_ext`): the emitted wide claim
/// is NOT at `out_claim.point`. It is at `ρ = cast::post_reveal_point(...)`,
/// squeezed after the reveal (and the incoming claim) are absorbed: otherwise a
/// prover that already knows the point can reveal a saturation-band vector whose
/// wide MLE agrees with the true tensor there while its OUTPUT is forged (see
/// `cast`'s module doc and `chained_cast_must_reject_the_saturation_forgery`).
/// The absorb/squeeze order here must stay byte-identical to
/// `cast::verify_chained_ext`, which is this prover's verifier.
#[allow(clippy::too_many_arguments)]
pub fn cast_reduce<T: crate::dyadic::Dyadic>(
    p: &mut GpuPipeline,
    wide: &DeviceResident<B>,
    out: &[T],
    n_row_vars: usize,
    n_col_vars: usize,
    frac_bits: u32,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, CastReduceProof<T>) {
    cast_reduce_scaled::<T>(
        CastSite::RevealOnly,
        p,
        wide,
        out,
        n_row_vars,
        n_col_vars,
        frac_bits,
        frac_bits,
        out_claim,
        t,
    )
}

/// [`cast_reduce`] with a **per-tensor scale**: the operand-edge form.
///
/// # The split, and why the host verifier is still reused VERBATIM
///
/// `wide_frac` is the exponent the wide buffer decodes at; `target_frac` is the
/// exponent the quantized targets are stated at (see
/// [`crate::cast::cast_values_scaled_checked`]). The revealed magnitudes are
/// IDENTICAL under both readings: they are integers: so the proof object is
/// byte-identical in shape and the host verifier
/// (`cast::verify_chained_multi_ext`) can be handed `target_frac` and left alone:
/// it checks `rounding_ok(sign, mag, target_frac, q)`, absorbs `target_frac`
/// under `CAST_FRAC_TAG`, and reconstructs the wide vector as
/// `fixed_point_to_field(sign, mag, target_frac)`: which is the wide buffer
/// SCALED by `2^s`, `s = wide_frac − target_frac`.
///
/// So the verifier's induced claim is a claim on `2^s · wide`, and
/// [`verify_cast_reduce_scaled`] divides it by that public power of two to land
/// on `wide` itself. The prover therefore returns `eval(wide)` unchanged and the
/// scale never leaves this pair of functions: no extra buffer, no extra
/// sum-check, no change to the claim chain above the cast.
///
/// **`s` is transcript-bound at both ends.** `target_frac` goes in under
/// `CAST_FRAC_TAG` (inside the host verifier), and `wide_frac` is bound by the
/// caller's exponent ledger (`resident::model::sound::exponent_ledger`'s `mlp.h`
/// row: which exists BECAUSE of this split: before it, `wide_frac` WAS the
/// cast's declared frac and `CAST_FRAC_TAG` covered it).
#[allow(clippy::too_many_arguments)]
pub fn cast_reduce_scaled<T: crate::dyadic::Dyadic>(
    site: CastSite,
    p: &mut GpuPipeline,
    wide: &DeviceResident<B>,
    out: &[T],
    n_row_vars: usize,
    n_col_vars: usize,
    wide_frac: u32,
    target_frac: u32,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, CastReduceProof<T>) {
    let frac_bits = wide_frac;
    let n = 1usize << (n_row_vars + n_col_vars);
    assert_eq!(wide.len(), n, "cast_reduce: wide shape");
    assert_eq!(out.len(), n, "cast_reduce: out shape");
    assert_eq!(out_claim.point.len(), n_row_vars + n_col_vars, "cast_reduce: claim arity");

    if crate::resident::reduce::committed_cast_discharge::<T>(
        site,
        n_row_vars + n_col_vars,
        target_frac,
    ) {
        return committed_cast_discharge_prove::<T>(
            p, wide, out, n_row_vars, n_col_vars, wide_frac, target_frac, out_claim, t,
        );
    }

    if let Some(msg) = crate::resident::reduce::private_cast_reveal_refusal::<T>(
        site,
        n_row_vars + n_col_vars,
        target_frac,
    ) {
        panic!("{msg}");
    }

    // The REVEAL: the wide tensor must be read off the device to state the
    // per-element rounding. This is the O(2ⁿ) D→H the argument costs.
    // LAZY: the reveal is precisely a D→H, so materialize it here: that transfer
    // IS the argument's cost, not an extra one.
    let wide_h = p.materialize_secret(wide);
    let revealed: Vec<(bool, u64, T)> = crate::profile::timed("res.cast_reveal", || {
        wide_h
            .iter()
            .zip(out)
            .map(|(v, q)| {

                let (sign, mag) =
                    crate::wide::decompose_exact_dyadic(*v, frac_bits, crate::scale::MANTISSA_BITS)
                        .expect("wide value not an exact dyadic at the declared frac_bits");
                debug_assert!(
                    crate::cast::rounding_ok(sign, mag, target_frac, *q),
                    "witness cast is not a correct rounding"
                );
                (sign, mag, *q)
            })
            .collect()
    });

    crate::cast::absorb_cast_frac(t, target_frac);
    crate::profile::timed("arg.cast_absorb", || crate::cast::absorb_revealed(t, &revealed));

    let reveal_bytes = revealed.len() * crate::cast::reveal_record_len::<T>();

    // Post-reveal claim point (the binding step): same transcript ops, in the
    // same order, as `cast::verify_chained_multi_ext`.
    crate::cast::absorb_claims_ext(t, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(t, n_row_vars + n_col_vars);

    // The induced wide claim, evaluated RESIDENT at ρ.
    let value = eval_claim(p, wide, n_row_vars, n_col_vars, &rho);
    (
        EvalClaim { point: rho, value },
        CastReduceProof { cast: crate::cast::CastProof { revealed, _marker: std::marker::PhantomData }, reveal_bytes, committed: None },
    )
}

#[allow(clippy::too_many_arguments)]
fn committed_cast_discharge_prove<T: crate::dyadic::Dyadic>(
    p: &mut GpuPipeline,
    wide: &DeviceResident<B>,
    out: &[T],
    n_row_vars: usize,
    n_col_vars: usize,
    wide_frac: u32,
    target_frac: u32,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, CastReduceProof<T>) {
    let n_vars = n_row_vars + n_col_vars;
    let wide_h = p.materialize_secret(wide);
    // `s = wide_frac − target_frac`; both fracs are `<= FRAC_DOMAIN_MAX` by the
    // verifier's guard, so the narrowing is exact and lands in `pow2`'s domain.
    let s = wide_frac as i32 - target_frac as i32;
    let at_target = if s == 0 {
        wide_h
    } else {
        let m = crate::wide::pow2::<B>(s);
        crate::gpu_pipeline::MaterializedSecret::from_vec(
            wide_h.iter().map(|v| *v * m).collect(),
        )
    };
    // The alphabet is the TYPE's (`Dyadic::LEAN_ALPHABET`): fp8 or the bf16 grid.
    let params = crate::committed_cast_lean::site_params_of::<T>(target_frac);
    crate::cast::absorb_cast_frac(t, target_frac);
    let (claims, lean) = crate::profile::timed("arg.ccast_lean", || {
        crate::committed_cast_lean::prove_lean_cast(
            &at_target,
            out,
            n_vars,
            &params,
            std::slice::from_ref(out_claim),
            t,
        )
    })
    .expect("the committed cast witness is honest at a site the gate admitted");
    let rho = claims[0].point.clone();

    // Evaluated RESIDENT at ρ, exactly as the reveal arm does: so the two arms
    // emit the same object and everything above the cast is untouched.
    let value = eval_claim(p, wide, n_row_vars, n_col_vars, &rho);
    (
        EvalClaim { point: rho, value },
        CastReduceProof {
            // The reveal is EMPTY on this arm and that is the point. The
            // verifier never reads it: the dispatch takes the committed branch
            // on exactly the same predicate, and refuses a proof that carries
            // both or neither.
            cast: crate::cast::CastProof { revealed: Vec::new(), _marker: std::marker::PhantomData },
            reveal_bytes: 0,
            committed: Some(crate::cast::CommittedCastProof::new(lean)),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cast_reduce_blocked<T: crate::dyadic::Dyadic>(
    p: &mut GpuPipeline,
    wide: &DeviceResident<B>,
    out: &[T],
    n_row_vars: usize,
    n_col_vars: usize,
    wide_frac: u32,
    tensor_frac: u32,
    block: usize,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, CastReduceProof<T>) {
    let n = 1usize << (n_row_vars + n_col_vars);
    assert_eq!(wide.len(), n, "cast_reduce_blocked: wide shape");
    assert_eq!(out.len(), n, "cast_reduce_blocked: out shape");
    assert_eq!(out_claim.point.len(), n_row_vars + n_col_vars, "cast_reduce_blocked: claim arity");
    assert!(block > 0, "cast_reduce_blocked: block size");

    let wide_h = p.materialize_secret(wide);
    let revealed: Vec<(bool, u64, T)> = crate::profile::timed("res.cast_reveal", || {
        wide_h
            .iter()
            .zip(out)
            .map(|(v, q)| {
                let (sign, mag) =
                    crate::wide::decompose_exact_dyadic(*v, wide_frac, crate::scale::MANTISSA_BITS)
                        .expect("wide value not an exact dyadic at the declared frac_bits");
                (sign, mag, *q)
            })
            .collect()
    });
    debug_assert!({
        // The prover's own copy of the verifier's recomputation: a wrong block
        // scale here is a proof that will not verify, and this says so at the site.
        let mags: Vec<u64> = revealed.iter().map(|(_, m, _)| *m).collect();
        let fr = crate::scale::block_operand_fracs::<T>(&mags, block);
        revealed
            .iter()
            .enumerate()
            .all(|(i, (s, m, q))| crate::cast::rounding_ok(*s, *m, fr[i / block], *q))
    });
    crate::cast::absorb_cast_block(t, tensor_frac, block);
    crate::profile::timed("arg.cast_absorb", || crate::cast::absorb_revealed(t, &revealed));

    let reveal_bytes = revealed.len() * crate::cast::reveal_record_len::<T>();

    crate::cast::absorb_claims_ext(t, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(t, n_row_vars + n_col_vars);

    let value = eval_claim(p, wide, n_row_vars, n_col_vars, &rho);
    (
        EvalClaim { point: rho, value },
        CastReduceProof {
            cast: crate::cast::CastProof { revealed, _marker: std::marker::PhantomData },
            reveal_bytes,
            committed: None,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn lookup_reduce(
    p: &mut GpuPipeline,
    values: &DeviceResident<B>,
    table: &crate::lookup::Table<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, LookupReduceProof) {
    let n = 1usize << (n_row_vars + n_col_vars);
    assert_eq!(values.len(), n, "lookup_reduce: values shape");
    assert_eq!(out_claim.point.len(), n_row_vars + n_col_vars, "lookup_reduce: claim arity");
    // The REVEAL: the gather indices leave the device.
    // LAZY: the gather indices leaving the device IS the reveal.
    let values_h = p.materialize_secret(values);
    let perm = crate::lookup::table_perm(&values_h, table);
    {

        if crate::profile::enabled() {
            eprintln!(
                "[lookup_absorb] n={n} table_len={} width={}",
                table.inputs.len(),
                crate::lookup::perm_index_bytes(table.inputs.len())
            );
        }
        let _g = crate::profile::scope_cpu("arg.lookup_absorb");
        crate::lookup::absorb_perm(t, &perm, table.inputs.len());
    }
    let reveal_bytes = crate::lookup::perm_reveal_bytes(n, table.inputs.len());
    // Post-reveal claim point (the binding step): same transcript ops, in the
    // same order, as `stark::attn::ext::verify_lookup_chained_ext`.
    let rho = crate::stark::attn::ext::post_reveal_lookup_point(t, out_claim, n_row_vars + n_col_vars);
    let value = eval_claim(p, values, n_row_vars, n_col_vars, &rho);
    (
        EvalClaim { point: rho, value },
        LookupReduceProof { lookup: crate::lookup::ChainedLookupProof { perm }, reveal_bytes },
    )
}

// ---------------------------------------------------------------------------
// hadamard_reduce: a claim on H = A ⊙ B reduces to claims on A and B.
// ---------------------------------------------------------------------------

pub fn hadamard_reduce(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, HadamardReduceProof) {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    assert!(
        !part_f_now(),
        "[V4] REFUSED the clear hadamard_reduce under Part F (site has no masked form; use hadamard_reduce_port)"
    );
    assert_eq!(a.len(), 1usize << n_vars, "hadamard_reduce: A shape");
    assert_eq!(b.len(), 1usize << n_vars, "hadamard_reduce: B shape");
    assert_eq!(h_claim.point.len(), n_vars, "hadamard_reduce: claim arity");
    let eq = p.eq_ext_resident(&h_claim.point);
    let ae = p.lift_ext_resident(a);
    let be = p.lift_ext_resident(b);
    let rs = p.sumcheck3_resident(&eq, &ae, &be, t);
    debug_assert_eq!(rs.claimed_sum, h_claim.value, "hadamard_reduce must discharge the H claim");
    (
        EvalClaim { point: rs.point.clone(), value: rs.g_final },
        EvalClaim { point: rs.point, value: rs.h_final },
        HadamardReduceProof { sumcheck: rs.proof, a_final: rs.g_final, b_final: rs.h_final, masked: None },
    )
}

/// `HadamardReduceProof::into_host`, as an extension trait: the struct now lives
/// in `zkml_reduction::resident::reduce` (its verifier is auditor-side) and the
/// conversion names a `zkml-proto` type, so it cannot be an inherent method.
pub trait HadamardReduceProofIntoHost {
    fn into_host(self) -> crate::hadamard::ChainedHadamardProofExt;
}

impl HadamardReduceProofIntoHost for HadamardReduceProof {
    /// The HOST [`crate::hadamard::ChainedHadamardProofExt`] this proof IS ,
    /// [`hadamard_reduce`] runs `prove3_ext` on the same three operands in the
    /// same order, so the two structs differ only in their field names. Composed
    /// arguments (e.g. [`dmul_reduce`]) hand the host struct out so the host
    /// verifier is the verifier.
    fn into_host(self) -> crate::hadamard::ChainedHadamardProofExt {
        crate::hadamard::ChainedHadamardProofExt {
            sumcheck_proof: self.sumcheck,
            a_final_eval: self.a_final,
            b_final_eval: self.b_final,
        }
    }
}

// ---------------------------------------------------------------------------
// dmul_reduce: the VJP of an elementwise product: TWO output claims fuse into
// one claim on the incoming gradient plus one claim on each forward operand.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn dmul_reduce(
    p: &mut GpuPipeline,
    grad_h: &DeviceResident<B>,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_vars: usize,
    grad_a_claim: &EvalClaim<E>,
    grad_b_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, EvalClaim<E>, crate::stark::train::ext::DmulProofExt) {
    // grad_a = grad_h ⊙ b → grad_h-claim #1 + b-claim.
    let (gh_claim_1, b_claim, had_a) = hadamard_reduce(p, grad_h, b, n_vars, grad_a_claim, t);
    // grad_b = grad_h ⊙ a → grad_h-claim #2 + a-claim.
    let (gh_claim_2, a_claim, had_b) = hadamard_reduce(p, grad_h, a, n_vars, grad_b_claim, t);
    let (gh_claim, gh_batch) = batch_claims(p, grad_h, n_vars, &[gh_claim_1, gh_claim_2], t);
    (
        gh_claim,
        a_claim,
        b_claim,
        crate::stark::train::ext::DmulProofExt {
            had_a: had_a.into_host(),
            had_b: had_b.into_host(),
            gh_batch: gh_batch.into_host(),
        },
    )
}

// ---------------------------------------------------------------------------
// drmsnorm_reduce: the VJP of a per-row RMSNorm. The biggest single primitive
// here, and the one whose reveals are pleasantly cheap: O(rows), not O(2ⁿ).
// ---------------------------------------------------------------------------

pub fn drmsnorm_s_real(s_field: B, ms_frac: u32) -> f64 {
    let bound = crate::wide::effective_magnitude_bound_ceiling::<B>();
    let (sign, mag) = crate::wide::decompose_exact_dyadic(s_field, ms_frac, bound)
        .unwrap_or_else(|| {
            panic!("the per-row mean-square must be an exact dyadic of magnitude < 2^{bound} at ms_frac={ms_frac}")
        });
    assert!(!sign, "a sum of squares plus eps is non-negative");
    mag as f64 / 2f64.powi(ms_frac as i32)
}

fn tensor_ext_operand(p: &mut GpuPipeline, row: &[E], col: &[E]) -> DeviceResident<E> {
    let mut w = Vec::with_capacity(row.len() * col.len());
    for &u in row {
        for &v in col {
            w.push(u * v);
        }
    }
    p.upload_ext(&w)
}

#[allow(clippy::too_many_arguments)]
pub fn drmsnorm_reduce(
    p: &mut GpuPipeline,
    grad_n: &DeviceResident<B>,
    x: &DeviceResident<B>,
    rms: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, crate::stark::train::ext::DrmsNormMatrixProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << rms.n_col);
    assert_eq!(grad_n.len(), rows * cols, "drmsnorm_reduce: grad_n shape (rows × 2^n_col)");
    assert_eq!(x.len(), rows * cols, "drmsnorm_reduce: x shape (rows × 2^n_col)");
    // The per-row `dot` REVEAL, computed RESIDENT: `rowdot` folds each row on the
    // device and only the per-row scalars cross D→H. This is the ONLY correct
    // source for it: see [`drmsnorm_reduce_with_dot`].
    let dot = p.rowdot(grad_n, x, rows, cols);
    drmsnorm_reduce_with_dot(p, grad_n, x, rms, n_row_vars, grad_x_claim, dot, B::from(1u64), t)
}

#[allow(clippy::too_many_arguments)]
fn drmsnorm_reduce_with_dot(
    p: &mut GpuPipeline,
    grad_n: &DeviceResident<B>,
    x: &DeviceResident<B>,
    rms: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    dot: Vec<B>,
    dot_rlc_scale: B,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, crate::stark::train::ext::DrmsNormMatrixProofExt) {
    let n_col = rms.n_col;
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let n_vars = n_row_vars + n_col;
    assert_eq!(grad_n.len(), rows * cols, "drmsnorm_reduce: grad_n shape (rows × 2^n_col)");
    assert_eq!(x.len(), rows * cols, "drmsnorm_reduce: x shape (rows × 2^n_col)");
    assert_eq!(dot.len(), rows, "drmsnorm_reduce: one row-dot per row");
    assert_eq!(grad_x_claim.point.len(), n_vars, "drmsnorm_reduce: grad_x claim arity");
    let ms_frac = 2 * rms.in_frac + n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = crate::wide::pow2::<B>(-(n_col as i32));

    // The other O(rows) REVEAL, computed RESIDENT. `sum_sq` is a fold of `x`
    // against itself, so it never depends on the caller-supplied `dot`.
    let sum_sq = p.rowdot(x, x, rows, cols);

    // Per-row rsqrt, host math at O(rows): the arch's sanctioned host island.
    // `drmsnorm_s_real` is what replaces the host prover's O(2ⁿ) float mirror.
    let (mut r_mag, mut r_field) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for r in 0..rows {
        let s_field = sum_sq[r] * inv_n + eps_field;
        let s_real = drmsnorm_s_real(s_field, ms_frac);
        let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        r_mag.push(rm);
        r_field.push(crate::wide::fixed_point_to_field::<B>(false, rm, rms.r_frac));
    }
    // The Term2 per-row coefficient c_r = (r³/N)·dot_r.
    let c_r: Vec<B> =
        (0..rows).map(|r| r_field[r] * r_field[r] * r_field[r] * inv_n * dot[r]).collect();

    // REVEALS FIRST, challenges after (see the transcript-discipline note).
    t.absorb_field_elements(&sum_sq);
    t.absorb_field_elements(&r_field);
    t.absorb_field_elements(&dot);

    // ρ splits as [ρ_c ‖ ρ_r] and its eq-weight factorizes over that split, so
    // every public operand below is a tensor product of two SMALL vectors.
    let (rho_c, rho_r) = grad_x_claim.point.split_at(n_col);
    let eq_c = eq_weights_ext(rho_c);
    let eq_r = eq_weights_ext(rho_r);
    let gnf = p.lift_ext_resident(grad_n);
    let xf = p.lift_ext_resident(x);

    // Term1's public weight w1 = eq_ρ ⊙ r_row, and the revealed Term1(ρ).
    let u1: Vec<E> = eq_r.iter().zip(&r_field).map(|(&e, &s)| e * lift(s)).collect();
    let w1 = tensor_ext_operand(p, &u1, &eq_c);
    let t1 = p.product_sum(&w1, &gnf);
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&t1));

    // (a) sum_sq bound to x by a row RLC at a fresh τ_a.
    let ones_c = vec![E::from(1u64); cols];
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(t)).collect();
    let a_ss = tensor_ext_operand(p, &eq_weights_ext(&tau_a), &ones_c);
    let rs_ss = p.sumcheck3_resident(&a_ss, &xf, &xf, t);
    let x_claim_ss = EvalClaim { point: rs_ss.point.clone(), value: rs_ss.g_final };

    // (d) dot bound to (grad_n, x) by a row RLC at a fresh τ_d.
    let tau_d: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(t)).collect();
    // `dot_rlc_scale` is 1 everywhere but the (ii) tamper: see the doc comment.
    let sel: Vec<E> = eq_weights_ext(&tau_d).iter().map(|&e| e * lift(dot_rlc_scale)).collect();
    let a_dot = tensor_ext_operand(p, &sel, &ones_c);
    let rs_dot = p.sumcheck3_resident(&a_dot, &gnf, &xf, t);
    let gn_claim_dot = EvalClaim { point: rs_dot.point.clone(), value: rs_dot.g_final };
    let x_claim_dot = EvalClaim { point: rs_dot.point.clone(), value: rs_dot.h_final };

    // (b1) Term1: Σ_i w1_i·grad_n_i = t1 → a grad_n-claim.
    let rs_t1 = p.sumcheck_resident(&w1, &gnf, t);
    debug_assert_eq!(rs_t1.claimed_sum, t1, "drmsnorm_reduce: Term1 must discharge the revealed t1");
    let gn_claim_t1 = EvalClaim { point: rs_t1.point.clone(), value: rs_t1.g_final };

    // (b2) Term2: Σ_i w2_i·x_i = t1 − grad_x(ρ) → an x-claim. This is where the
    // INCOMING claim is discharged.
    let u2: Vec<E> = eq_r.iter().zip(&c_r).map(|(&e, &s)| e * lift(s)).collect();
    let w2 = tensor_ext_operand(p, &u2, &eq_c);
    let rs_t2 = p.sumcheck_resident(&w2, &xf, t);
    debug_assert_eq!(
        rs_t2.claimed_sum,
        t1 - grad_x_claim.value,
        "drmsnorm_reduce must discharge the grad_x claim"
    );
    let x_claim_t2 = EvalClaim { point: rs_t2.point.clone(), value: rs_t2.g_final };

    // CLAIM-PLUMBING FUSION (mirrors the host prover): grad_n (Term1, dot) and
    // x (sum_sq, dot, Term2) are two same-arity instances → ONE walk.
    let gn_claims = [gn_claim_t1, gn_claim_dot];
    let x_claims = [x_claim_ss, x_claim_dot, x_claim_t2];
    let (out, gnx_batch) =
        batch_claims_multi(p, &[grad_n, x], n_vars, &[&gn_claims, &x_claims], t);
    let (gn_claim, x_claim) = (out[0].clone(), out[1].clone());
    (
        gn_claim,
        x_claim,
        crate::stark::train::ext::DrmsNormMatrixProofExt {
            sum_sq,
            r_magnitude: r_mag,
            dot,
            t1,
            sumsq3: rs_ss.proof,
            x_final_ss: rs_ss.g_final,
            dot3: rs_dot.proof,
            gn_final_dot: rs_dot.g_final,
            x_final_dot: rs_dot.h_final,
            t1_sumcheck: rs_t1.proof,
            gn_final_t1: rs_t1.g_final,
            t2_sumcheck: rs_t2.proof,
            x_final_t2: rs_t2.g_final,
            gnx_batch,
        },
    )
}

// **MOVED to `zkml_reduction::drmsnorm`**: the TWELFTH and last `verify_*` of
// this module, which step 6 had to leave behind because its target had not
// crossed yet. It followed `verify_drmsnorm_matrix_chained_ext` in the same
// commit. `resident::reduce`'s verifier half is now COMPLETE on the auditor's
// side; only `verify_drmsnorm_dot_unbound`: a DELIBERATE mutation-control copy
// pinned against drift by `drmsnorm_reduce_chains_and_verifies`: stays, and it
// stays on purpose.
pub use zkml_reduction::drmsnorm::verify_drmsnorm_reduce;

// ---------------------------------------------------------------------------
// dsoftmax_reduce: the VJP of a per-row softmax. Structurally d-RMSNorm's twin
// (per-row reveal + RLC binding + a two-term split of the incoming claim), and
// the cheapest reveal in the whole training argument: 8 B per row.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn dsoftmax_reduce(
    p: &mut GpuPipeline,
    p_buf: &DeviceResident<B>,
    grad_p: &DeviceResident<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    grad_z_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, crate::stark::train::ext::DsoftmaxProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    // The ONE reveal, computed RESIDENT: `rowdot` folds each row on the device
    // and only the per-row scalars cross D→H.
    let dot = p.rowdot(p_buf, grad_p, rows, cols);
    dsoftmax_reduce_with_dot(p, p_buf, grad_p, n_row_vars, n_col_vars, grad_z_claim, dot, t)
}

/// [`dsoftmax_reduce`] with the per-row `dot` supplied by the caller.
///
/// PRIVATE ON PURPOSE. Two callers want it and neither should be able to reach it
/// from outside this module: the public wrapper above (which computes `dot` with
/// `p.rowdot`, the only correct source), and the tamper gate, which plays a LYING
/// prover that reveals a wrong `dot`: the attack the (d) RLC exists to stop, and
/// the one thing a post-hoc edit of the proof struct cannot simulate (`dot` is
/// absorbed first, so editing it merely re-randomizes every later challenge).
/// Exposing it would let a caller feed an unrelated vector and still get a proof
/// that only the RLC rejects; the resident attention backward, which already has
/// the row dots from its own `p.rowdot`, should pay the second fold rather than
/// take that footgun.
#[allow(clippy::too_many_arguments)]
fn dsoftmax_reduce_with_dot(
    p: &mut GpuPipeline,
    p_buf: &DeviceResident<B>,
    grad_p: &DeviceResident<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    grad_z_claim: &EvalClaim<E>,
    dot: Vec<B>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, crate::stark::train::ext::DsoftmaxProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let n_vars = n_row_vars + n_col_vars;
    assert_eq!(p_buf.len(), rows * cols, "dsoftmax_reduce: P shape (rows × cols)");
    assert_eq!(grad_p.len(), rows * cols, "dsoftmax_reduce: grad_P shape (rows × cols)");
    assert_eq!(dot.len(), rows, "dsoftmax_reduce: one row-dot per row");
    assert_eq!(grad_z_claim.point.len(), n_vars, "dsoftmax_reduce: grad_z claim arity");

    // REVEAL FIRST, challenges after (see the transcript-discipline note).
    t.absorb_field_elements(&dot);

    let eq_rho = p.eq_ext_resident(&grad_z_claim.point);
    let pf = p.lift_ext_resident(p_buf);
    let gpf = p.lift_ext_resident(grad_p);

    // The revealed Term1(ρ) = Σ_i eq_ρ·P_i·grad_P_i. Resident: the elementwise
    // product is a device hadamard (base field: `lift` is a ring map, so
    // `lift(P·grad_P) = lift(P)·lift(grad_P)` and this is bit-identical to the
    // host's ext product) and only the scalar comes back.
    let pg = p.hadamard_resident(p_buf, grad_p);
    let pgf = p.lift_ext_resident(&pg);
    let t1 = p.product_sum(&eq_rho, &pgf);
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&t1));

    // (b1) Term1: Σ_i eq_ρ·P_i·grad_P_i = t1 → a P-claim and a grad_P-claim.
    let rs1 = p.sumcheck3_resident(&eq_rho, &pf, &gpf, t);
    debug_assert_eq!(rs1.claimed_sum, t1, "dsoftmax_reduce: Term1 must discharge the revealed t1");
    let p_claim_1 = EvalClaim { point: rs1.point.clone(), value: rs1.g_final };
    let gp_claim_1 = EvalClaim { point: rs1.point.clone(), value: rs1.h_final };

    // (b2) Term2: Σ_i (eq_ρ·dot_row)·P_i = t1 − grad_z(ρ) → a P-claim. This is
    // where the INCOMING claim is discharged. ρ splits as [ρ_c ‖ ρ_r] and its
    // eq-weight factorizes over that split, so the public operand is a tensor
    // product of two SMALL vectors (see `tensor_ext_operand`'s cost note).
    let (rho_c, rho_r) = grad_z_claim.point.split_at(n_col_vars);
    let eq_c = eq_weights_ext(rho_c);
    let eq_r = eq_weights_ext(rho_r);
    let u2: Vec<E> = eq_r.iter().zip(&dot).map(|(&e, &d)| e * lift(d)).collect();
    let w2 = tensor_ext_operand(p, &u2, &eq_c);
    let rs2 = p.sumcheck_resident(&w2, &pf, t);
    debug_assert_eq!(
        rs2.claimed_sum,
        t1 - grad_z_claim.value,
        "dsoftmax_reduce must discharge the grad_z claim"
    );
    let p_claim_2 = EvalClaim { point: rs2.point.clone(), value: rs2.g_final };

    // (d) dot bound to (P, grad_P) by a row RLC at a fresh τ.
    let tau: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(t)).collect();
    let ones_c = vec![E::from(1u64); cols];
    let a_dot = tensor_ext_operand(p, &eq_weights_ext(&tau), &ones_c);
    let rsd = p.sumcheck3_resident(&a_dot, &pf, &gpf, t);
    let p_claim_d = EvalClaim { point: rsd.point.clone(), value: rsd.g_final };
    let gp_claim_d = EvalClaim { point: rsd.point.clone(), value: rsd.h_final };

    // CLAIM-PLUMBING FUSION (mirrors the host prover): P (Term1, Term2, dot)
    // and grad_P (Term1, dot) are two same-arity instances → ONE walk.
    let p_claims = [p_claim_1, p_claim_2, p_claim_d];
    let gp_claims = [gp_claim_1, gp_claim_d];
    let (out, pgp_batch) =
        batch_claims_multi(p, &[p_buf, grad_p], n_vars, &[&p_claims, &gp_claims], t);
    let (p_claim, gp_claim) = (out[0].clone(), out[1].clone());
    (
        gp_claim,
        p_claim,
        crate::stark::train::ext::DsoftmaxProofExt {
            dot,
            t1,
            term1_3: rs1.proof,
            p_final_1: rs1.g_final,
            gp_final_1: rs1.h_final,
            term2: rs2.proof,
            p_final_2: rs2.g_final,
            dot3: rsd.proof,
            p_final_d: rsd.g_final,
            gp_final_d: rsd.h_final,
            pgp_batch,
        },
    )
}

/// N-way version of [`split_sum_claim`] for `S = Σ_t T_t` (the attention
/// head-sum `attn = Σ_h attn_h`). Every term's value at the claim point is
/// revealed and absorbed; the verifier checks they sum to the incoming claim,
/// which is what binds them. Returns one claim per term plus the revealed
/// values (the proof carries the latter).
pub fn split_sum_n(
    p: &mut GpuPipeline,
    terms: &[&DeviceResident<B>],
    n_row_vars: usize,
    n_col_vars: usize,
    sum_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (Vec<EvalClaim<E>>, Vec<E>) {
    let ats: Vec<E> =
        terms.iter().map(|b| eval_claim(p, b, n_row_vars, n_col_vars, &sum_claim.point)).collect();
    debug_assert_eq!(
        ats.iter().fold(E::zero(), |a, &v| a + v),
        sum_claim.value,
        "split_sum_n: the terms must sum to the claim"
    );
    t.absorb_ext_slice(&ats);
    let claims =
        ats.iter().map(|&v| EvalClaim { point: sum_claim.point.clone(), value: v }).collect();
    (claims, ats)
}

// ---------------------------------------------------------------------------
// batch_claims: N claims on the SAME buffer fuse into one.
// ---------------------------------------------------------------------------

fn rlc_eq_resident(
    p: &mut GpuPipeline,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    alpha: E,
    arity_msg: &'static str,
) -> DeviceResident<E> {
    assert!(!claims.is_empty(), "the batching weight needs at least one claim");
    for c in claims {
        assert_eq!(c.point.len(), n_vars, "{}", arity_msg);
    }
    let one = E::from(1u64);
    // `powers[j] = αʲ`, by the claim's position in the caller's list.
    let mut powers = Vec::with_capacity(claims.len());
    let mut power = one;
    for _ in claims {
        powers.push(power);
        power *= alpha;
    }

    let mut acc: Option<DeviceResident<E>> = None;
    if claims.iter().any(|c| is_boolean_point(&c.point)) {
        if cfg!(feature = "cuda_kernels") && p.skip_crypto_oracle() && n_vars >= 14 {
            let mut entries: Vec<(usize, E)> = Vec::new();
            for (c, &pw) in claims.iter().zip(&powers) {
                if is_boolean_point(&c.point) {
                    let idx = boolean_index(&c.point);
                    if let Some(slot) = entries.iter_mut().find(|(i, _)| *i == idx) {
                        slot.1 += pw;
                    } else {
                        entries.push((idx, pw));
                    }
                }
            }
            acc = Some(p.sparse_ext_resident(n_vars, &entries));
        } else {
            let mut w = vec![E::zero(); 1usize << n_vars];
            for (c, &pw) in claims.iter().zip(&powers) {
                if is_boolean_point(&c.point) {
                    w[boolean_index(&c.point)] += pw;
                }
            }
            acc = Some(p.upload_ext(&w));
        }
    }
    for (j, (c, &pw)) in claims.iter().zip(&powers).enumerate() {
        if is_boolean_point(&c.point) {
            continue;
        }
        let eq = p.eq_ext_resident(&c.point);
        acc = Some(match acc {
            // No boolean claim, so this is claim 0 and its coefficient is 1:
            // the `eq` IS the weight so far: the pre-fast-path code verbatim.
            None => {
                debug_assert_eq!(j, 0, "an empty accumulator only precedes claim 0");
                eq
            }
            // Three buffers are live across this call: `acc`, `eq`, `next` ,
            // and the first two are dropped before the next iteration
            // allocates. The high-water mark is what this line names and does
            // not grow with `claims.len()`.
            Some(acc) => p.rlc_ext_resident(&[(one, &acc), (pw, &eq)]),
        });
    }
    acc.expect("a non-empty claim list leaves a weight")
}

/// Is every coordinate of `z` exactly `0` or exactly `1` in GF(p²)? Exact field
/// equality, no tolerance: a coordinate with `c1 ≠ 0`, or any other `c0`, is
/// NOT boolean and its claim takes the streamed `eq` path.
fn is_boolean_point(z: &[E]) -> bool {
    let one = E::from(1u64);
    z.iter().all(|c| c.is_zero() || *c == one)
}

/// `bin(z)` for a boolean `z`, in the bit order [`GpuPipeline::eq_ext_resident`]
/// uses: LITTLE-ENDIAN, coordinate `j` is bit `j` of the index
/// (`GpuPipeline::eq_doubling`'s loop: `point[0]` splits `v[0..2]`, i.e. bit
/// 0: and `zkml_reduction::goldilocks::eq_weights` documents `z[0]` as the LSB).
/// Pinned against a direct `eq_ext_resident` call by
/// `a_boolean_claim_lands_where_eq_puts_its_one`.
fn boolean_index(z: &[E]) -> usize {
    let one = E::from(1u64);
    z.iter().enumerate().fold(0usize, |i, (j, c)| if *c == one { i | (1usize << j) } else { i })
}

/// Resident twin of [`crate::stark::attn::ext::prove_batch_n_multi_ext`]: `m`
/// resident buffers, each with its own RAGGED claim list, fused through ONE
/// batched-instances walk. The emitted proof IS the host
/// [`crate::stark::attn::ext::BatchNMultiProofExt`], so
/// `verify_batch_n_multi_ext` accepts it unchanged: the resident and host
/// provers keep sharing one verifier, which is the invariant that stops the
/// four parallel argument families from drifting.
///
/// FS order is byte-for-byte the host's: per instance, absorb the whole claim
/// list, THEN squeeze that instance's `α`, THEN build `w_h`. Pinned by
/// `batch_claims_multi_matches_the_host_prover_bit_exactly`.
pub fn batch_claims_multi(
    p: &mut GpuPipeline,
    bufs: &[&DeviceResident<B>],
    n_vars: usize,
    claims: &[&[EvalClaim<E>]],
    t: &mut Transcript,
) -> (Vec<EvalClaim<E>>, crate::stark::attn::ext::BatchNMultiProofExt) {
    assert_eq!(bufs.len(), claims.len(), "one claim list per instance");
    assert!(!bufs.is_empty(), "batch_claims_multi needs at least one instance");
    crate::profile::claim_batch_walk(claims.iter().map(|c| c.len() as u64).sum());
    let m = bufs.len();
    let mut ws = Vec::with_capacity(m);
    let mut fes = Vec::with_capacity(m);
    for (buf, cs) in bufs.iter().zip(claims) {
        assert!(!cs.is_empty(), "each instance needs at least one claim");
        assert_eq!(buf.len(), 1usize << n_vars, "batch_claims_multi shape");
        // ABSORB the whole claim list, THEN squeeze this instance's α.
        absorb_claims(t, cs);
        let alpha = challenge_goldilocks2(t);
        ws.push(rlc_eq_resident(p, n_vars, cs, alpha, "batch_claims_multi claim arity"));
        fes.push(p.lift_ext_resident(buf));
    }
    let w_refs: Vec<&DeviceResident<E>> = ws.iter().collect();
    let f_refs: Vec<&DeviceResident<E>> = fes.iter().collect();
    let (point, batch) = p.sumcheck_batch_instances_resident(&w_refs, &f_refs, t);
    // BIND THE EMITTED FINALS, byte-for-byte as the host prover does: the walk's
    // `m−1` output degrees of freedom must not be transcript-invisible. See
    // `stark::attn::ext::absorb_batch_finals`.
    for (f, g) in batch.f_finals.iter().zip(&batch.g_finals) {
        t.absorb_ext_slice(&[*f, *g]);
    }
    let out = (0..m).map(|h| EvalClaim { point: point.clone(), value: batch.g_finals[h] }).collect();
    (out, crate::stark::attn::ext::BatchNMultiProofExt { batch })
}

/// Unsited batch: under Part F its site "batch" is no port unit, so port_place refuses it by name.
pub fn batch_claims(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> (EvalClaim<E>, BatchClaimsProof) {
    batch_claims_at(p, buf, n_vars, claims, t, "batch")
}

/// `batch_claims` with the PORT_ATOMS site of the call (normed_batch, x2_batch, k_batch, ...).
pub fn batch_claims_at(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    site: &'static str,
) -> (EvalClaim<E>, BatchClaimsProof) {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    if part_f_now() && zkml_reduction::resident::reduce::masked_port::head_masked(site) {
        // Z2-B (E-32 form A): a head batch of a part off CLEAR_AT_C1B is a masked unit of the head
        // port space; it runs outside any layer and takes the head key for its masks and closing.
        assert!(
            !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A5),
            "[V4] REFUSED the A5 batch hook under Part F (clear sum-check)"
        );
        assert!(crate::skel::msc_route::no_layer_current(), "head unit {site} inside a layer scope");
        crate::skel::msc_route::set_cur_layer(Some(crate::skel::msc_route::HEAD_PORT_LAYER));
        let r = batch_claims_masked_core(p, buf, n_vars, claims, t, crate::skel::msc_route::HEAD_PORT_LAYER, site);
        crate::skel::msc_route::set_cur_layer(None);
        return r.unwrap_or_else(|e| panic!("{e}"));
    }
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    if part_f_now() && !clear_at_c1a(site) {
        assert!(
            !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A5),
            "[V4] REFUSED the A5 batch hook under Part F (clear sum-check)"
        );
        let layer = port_layer().unwrap_or_else(|e| panic!("{e}"));
        return batch_claims_masked_core(p, buf, n_vars, claims, t, layer, site).unwrap_or_else(|e| panic!("{e}"));
    }
    if let Some(r) = crate::gpu1to1_hook_t!(
        A5,
        "H28:a5.batch",
        t,
        crate::gpu1to1::a5::hook_batch_claims(p, buf, n_vars, claims, t)
    ) {
        return r;
    }
    assert!(!claims.is_empty(), "batch_claims needs at least one claim");
    assert_eq!(buf.len(), 1usize << n_vars, "batch_claims shape");
    absorb_claims(t, claims);
    let alpha = challenge_goldilocks2(t);

    let mut power = E::from(1u64);
    let mut target = E::zero();
    for c in claims.iter() {
        target += power * c.value;
        power *= alpha;
    }
    let w = rlc_eq_resident(p, n_vars, claims, alpha, "batch_claims claim arity");
    let fe = p.lift_ext_resident(buf);
    let rs = p.sumcheck_resident(&w, &fe, t);
    debug_assert_eq!(rs.claimed_sum, target, "batch_claims must discharge the RLC target");
    (
        EvalClaim { point: rs.point, value: rs.g_final },
        BatchClaimsProof { sumcheck: rs.proof, f_final: rs.g_final, masked: None },
    )
}

/// C1a (CC-40): clear batch only at a CLEAR_AT_C1A site with no layer current (byte is 0xF4 via part_f_now).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn clear_at_c1a(site: &str) -> bool {
    zkml_reduction::resident::reduce::masked_port::CLEAR_AT_C1A.contains(&site)
        && crate::skel::msc_route::no_layer_current()
}
/// MPORT-HB (DEV, Part F): true only at the Part F statement byte (STDEV helper).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn part_f_now() -> bool {
    zkml_reduction::skel::sb13().is_some_and(crate::skel::msc_route::is_part_f)
}
/// Home scalar m of atom `atom` of unit `it` (d0 D8, label (space 1 + layer, q = first_q + atom, t)).
/// C1a HOST FORM PORT-HOME-SCALAR-HOSTFORM (removal C1b): SECRET-class host copy of 3 words
/// through D2H (R-284); the word buffer is zeroed here.
// The returned E m is secret and the caller's to drop (C1b swap to scal_masked_final).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn port_home_scalar(it: &crate::skel::msc_route::PortInst, atom: u32) -> Result<E, String> {
    let seed = crate::skel::attempt::seed()?;
    // the key of the committed scalar group: the head key is the O_end space 0 (Z2-B), a layer is 1 + l
    let (space, q) = crate::skel::msc_route::home_scalar_key(it.layer, &it.place, atom)?;
    let mut words = Vec::new();
    home_scalar_from(seed, space, q, &mut words)
}

/// The path of `port_home_scalar` on a given seed; `buf` is the caller's word buffer (zero after).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn home_scalar_from(seed: &crate::c2p_gpu::GpuSeed, space: u32, q: u32, buf: &mut Vec<u64>) -> Result<E, String> {
    *buf = seed.scal_words(space, q, 1).map_err(|e| format!("home scalar: {e:?}"))?;
    Ok(scal_m_scrub(buf))
}

/// Test-only mutant switch: skips the scrub (control of the scrub test).
#[cfg(all(test, feature = "cuda_kernels", feature = "skel"))]
pub(crate) static SKIP_SCRUB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// m from the 4 cells of 1 group (cells 0..2 used); every word of `words` is zeroed after.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn scal_m_scrub(words: &mut [u64]) -> E {
    let m = scal_m_noscrub(words);
    #[cfg(test)]
    if SKIP_SCRUB.load(std::sync::atomic::Ordering::SeqCst) {
        return m;
    }
    for w in words.iter_mut() {
        // SAFETY: `w` is a valid `&mut u64`; the raw scalar words are secret.
        unsafe { std::ptr::write_volatile(w, 0) };
    }
    m
}

/// The conversion; its 3-word temporary is zeroed after use.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn scal_m_noscrub(words: &[u64]) -> E {
    let mut t = [words[0], words[1], words[2]];
    let m = zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&t);
    for w in t.iter_mut() {
        // SAFETY: `w` is a valid `&mut u64`; the temporary holds secret words.
        unsafe { std::ptr::write_volatile(w, 0) };
    }
    m
}

/// Layer of the unit being proved: the layer driver's current layer (msc_route::cur_layer),
/// refused by name if none is set or it differs from an open port layer.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn port_layer() -> Result<u32, String> {
    crate::skel::msc_route::cur_layer()
}
/// Degree table of a unit: d everywhere, `d'_t = d + 1` at each raised round.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn degs_with_raise(k: usize, d: usize, raised: &[usize]) -> Vec<usize> {
    (0..k).map(|j| if raised.contains(&j) { d + 1 } else { d }).collect()
}

/// P-CLAIM-114 (d0 v7 D10): 2 atoms, each its own group: rounds n-2 and n-1 raised to 4.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn hadamard_masked_degs(n_vars: usize) -> Result<Vec<usize>, String> {
    if n_vars < 2 {
        return Err("masked hadamard: needs n >= 2 (2 raised rounds)".to_string());
    }
    Ok(degs_with_raise(n_vars, 3, &[n_vars - 2, n_vars - 1]))
}

/// Calls of the masked hadamard core (test counter: Part F reaches it, Part F off never).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub static HADAMARD_MASKED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Hadamard dispatcher of a port site: Part F runs the masked core at `site`; else the clear
/// reduction. A site with no masked form must not call this under Part F (named refusal).
pub fn hadamard_reduce_port(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
) -> (EvalClaim<E>, EvalClaim<E>, HadamardReduceProof) {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    return hadamard_dispatch(p, a, b, n_vars, h_claim, t, site, part_f_now());
    #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
    {
        let _ = site;
        hadamard_reduce(p, a, b, n_vars, h_claim, t)
    }
}

/// [`hadamard_reduce_port`] with the Part F switch given (the byte is a once-set global).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn hadamard_dispatch(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
    part_f: bool,
) -> (EvalClaim<E>, EvalClaim<E>, HadamardReduceProof) {
    if part_f {
        let layer = port_layer().unwrap_or_else(|e| panic!("{e}"));
        return hadamard_reduce_masked_core(p, a, b, n_vars, h_claim, t, site, layer).unwrap_or_else(|e| panic!("{e}"));
    }
    hadamard_reduce(p, a, b, n_vars, h_claim, t)
}

/// MPORT-HB (DEV, Part F): masked hadamard reduction (d = 3, 2 masked finals A_a(r), A_b(r)).
/// Prover twin of `masked_port::hadamard`: schedule (`port_next`, hunk A), the device
/// three-operand masked round (eq, a, b separate, no fold) with the device atoms A = V + m kappa(r_t)
/// (a at t = n-1, b at t = n-2, P-CLAIM-114). The two A values are opened; no host mask add.
/// `site` is the PORT_ATOMS site with 2 atoms ("swiglu"); a wrong site is refused by name.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn hadamard_reduce_masked_core(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
    layer: u32,
) -> Result<(EvalClaim<E>, EvalClaim<E>, HadamardReduceProof), String> {
    if a.len() != 1usize << n_vars || b.len() != 1usize << n_vars || h_claim.point.len() != n_vars {
        return Err("masked hadamard: shape".to_string());
    }
    HADAMARD_MASKED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if layer == crate::skel::msc_route::HEAD_PORT_LAYER {
        return Err(format!("{}: the head port space has no hadamard unit ({site})", crate::skel::msc_route::NAME_HEAD_ARM_MISMATCH));
    }
    let degs = hadamard_masked_degs(n_vars)?;
    let mut it = crate::skel::msc_route::port_next(site, layer, n_vars, &degs)?;
    crate::skel::msc_route::register_port_unit(&it, &degs)?;
    let effs = std::mem::take(&mut it.effs);
    let m0 = port_home_scalar(&it, 0)?;
    let m1 = port_home_scalar(&it, 1)?;
    c6_unit_input_claim(&it, site, h_claim)?;
    let (mut ca, mut cb, mut proof, run) = hadamard_reduce_masked_with(p, a, b, n_vars, h_claim, t, effs, m0, m1)
        .inspect_err(|_| crate::gpu_ntt::clear_msc_input_claim())?;
    crate::skel::msc_route::port_finish(&it, run.eps, run.mu_t, &run.point, &[ca.value, cb.value], run.v)?;

    crate::skel::msc_route::port_phi_set(&it, eq_at(&h_claim.point, &run.point) * ca.value * cb.value);

    let a_clear = if crate::skel::msc_route::class_a_p7(site, "hadamard", 0) {
        class_a_note(&it, site, run.point[n_vars - 1])?;
        None
    } else {
        run.a_final.map(|v| clear_of_final("hadamard", v, m0, run.point[n_vars - 1]))
    };
    for (a, vf) in port_clear_fold(&it, site, t, &[
        a_clear,
        run.b_final.map(|v| clear_of_final("hadamard", v, m1, run.point[n_vars - 2])),
    ])? {
        if a == 0 {
            (proof.a_final, ca.value) = (vf, vf);
        } else {
            (proof.b_final, cb.value) = (vf, vf);
        }
    }
    Ok((ca, cb, proof))
}

/// The prover math of [`hadamard_reduce_masked_core`] for given masks (`effs[j]` has
/// `d'_j + 1` coefficients: 4, and 5 at rounds n-2 and n-1) and home scalars `m0`, `m1`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn hadamard_reduce_masked_with(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m0: E,
    m1: E,
) -> Result<(EvalClaim<E>, EvalClaim<E>, HadamardReduceProof, crate::gpu_ntt::MaskedRunD), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let want = hadamard_masked_degs(n_vars)?;
    let effs: crate::skel::msc_route::MaskEffs = effs.into();
    if effs.degs() != want {
        return Err("masked hadamard: mask degree table off (d' 3..3,4,4)".to_string());
    }
    let eq = p.eq_ext_resident(&h_claim.point);
    let ae = p.lift_ext_resident(a);
    let be = p.lift_ext_resident(b);
    let open = crate::gpu_ntt::Sc3Open { a: true, b: true };
    // Z-L7: device atoms on a (op 1, t = n-1) and b (op 2, t = n-2); eq is op 0.
    // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
    // Its run is probed: res.sumcheck_masked (gpu_pipeline.rs:2638).
    crate::gpu_ntt::set_msc_atoms_at("hadamard", vec![
        crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 1, m: m0 },
        crate::gpu_ntt::MscAtom { t: (n_vars - 2) as u32, op: 2, m: m1 },
    ]);
    let run = p
        .sumcheck3_resident_masked_d(&eq, &ae, &be, t, effs, open, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| crate::gpu_ntt::clear_msc_atoms())?;
    let (va, vb) = match (run.a_final, run.b_final) {
        (Some(x), Some(y)) => (x, y),
        _ => return Err("masked hadamard: closing values not opened".to_string()),
    };
    // The device finals already hold A = V + m kappa(r_t); no host add (it would count m twice).
    let (fa, fb) = (va, vb);
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);
    debug_assert_eq!(run.mu, h_claim.value, "masked hadamard must discharge the H claim");
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![fa, fb],
    };
    Ok((
        EvalClaim { point: run.point.clone(), value: fa },
        EvalClaim { point: run.point.clone(), value: fb },
        HadamardReduceProof {
            sumcheck: zkml_reduction::sumcheck_ext::Sumcheck3ExtProof { round_polys: Vec::new() },
            a_final: E::zero(),
            b_final: E::zero(),
            masked: Some(masked),
        },
        run,
    ))
}

/// MPORT-HB (DEV, Part F): masked batch reduction (d = 2, 1 final). Prover twin of
/// `masked_port::batch`: claims absorbed, alpha, then mu_t and the masked rounds from
/// the MSCDEV round call; the one masked final is absorbed (SC_FINALS); clear fields empty.
/// The operand `buf` stays on the device; masks come from the schedule (never a local order).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn batch_claims_masked_core(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    layer: u32,
    site: &'static str,
) -> Result<(EvalClaim<E>, BatchClaimsProof), String> {
    // D10: 1 masked atom, 1 group, raised round t = n - 1.
    let raised = [n_vars.saturating_sub(1)];
    let degs = degs_with_raise(n_vars, 2, &raised);
    let mut it = crate::skel::msc_route::port_next(site, layer, n_vars, &degs)?;
    if layer == crate::skel::msc_route::HEAD_PORT_LAYER {
        // a head unit (Z2-B) has no layer slot and no P0 schedule: its arm is checked against the
        // head frame that commit_boundary committed (the replacing guard of register_port_unit, R-201)
        crate::skel::msc_route::check_head_unit(site, n_vars, &it.place, &degs)?;
    } else {
        crate::skel::msc_route::register_port_unit(&it, &degs)?;
    }
    let effs = std::mem::take(&mut it.effs);
    let m = class_a_home_m(&it, site, "batch", 0)?;
    let (mut claim, mut proof, run, phi) = batch_claims_masked_bind(p, buf, n_vars, claims, t, effs, m.get(), &mut |ins| crate::skel::msc_route::port_edges_in(&it, site, ins))?;
    crate::skel::msc_route::port_finish(&it, run.eps, run.mu_t, &run.point, &[claim.value], run.v)?;
    crate::skel::msc_route::port_phi_set(&it, phi);
    if let Some(vf) = class_a_handoff(&it, site, "batch", t, run.f_final, &m, run.point[n_vars - 1])? {
        (proof.f_final, claim.value) = (vf, vf);
    }
    Ok((claim, proof))
}

/// The home scalar `m` of a final: [`port_home_scalar`], except x_batch.0 of a masked part 7, whose home is
/// [`crate::skel::msc_route::class_a_home_key`]. The word buffer is zeroed on return (as `port_home_scalar`)
/// and the value is held in a [`SecretScalar`], zeroed when it drops (every early return and unwind).
/// Secret-class note (D2H): the same 3-word host copy as `port_home_scalar` (R-284); the copy handed to
/// the arm by [`SecretScalar::get`] is the arm's own and is not scrubbed here. m on the device (K8) is owed
/// before part 7 is live in a row of record.
#[cfg(all(test, feature = "cuda_kernels", feature = "skel"))]
thread_local! {
    static TEST_PLANT_ZERO_P7_X0_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn class_a_home_m(it: &crate::skel::msc_route::PortInst, site: &str, kind: &str, atom: u32) -> Result<SecretScalar, String> {
    if site == "x_batch" && crate::skel::msc_route::class_a_p7(site, kind, atom as usize) {
        let seed = crate::skel::attempt::seed()?;
        let (space, q) = crate::skel::msc_route::class_a_home_key(it.layer, site, it.place.first_q, atom)?;
        let mut words = Vec::new();
        let raw = home_scalar_from(seed, space, q, &mut words)?;
        #[cfg(test)]
        let raw = if it.layer == 0 && TEST_PLANT_ZERO_P7_X0_MASK.with(|c| c.get()) {
            E::from(0u64)
        } else {
            raw
        };
        let m = SecretScalar(raw);
        if it.layer == 0 {
            crate::skel::msc_route::check_p7_x0_mask(m.get())?;
        }
        return Ok(m);
    }
    port_home_scalar(it, atom).map(SecretScalar)
}

/// Note a masked part 7 final (final 0 of the unit): public record that the layer claim list reads
/// (`msc_route::take_class_a_notes`) before it leaves the Z-L7 claim of the final out.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn class_a_note(it: &crate::skel::msc_route::PortInst, site: &'static str, r: E) -> Result<(), String> {
    use ark_ff::One;
    let home = crate::skel::msc_route::class_a_home_key(it.layer, site, it.place.first_q, 0)?;
    crate::skel::msc_route::record_class_a_note(crate::skel::msc_route::ClassANote { layer: it.layer, site, place: it.place.inst, home, kappa: r * (E::one() - r) });
    Ok(())
}

/// Hand-off of final 0 of a class A unit after its masked rounds: at a listed (clear) final the clear
/// fold of `port_clear_fold` (the value `vf`); at a masked part 7 final no clear value, no host
/// subtraction of the mask, only the public note of [`class_a_note`]. `r` is the last coordinate of the
/// unit's point (`kappa(r) = r (1 - r)`).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn class_a_handoff(
    it: &crate::skel::msc_route::PortInst,
    site: &'static str,
    kind: &str,
    t: &mut Transcript,
    a: E,
    m: &SecretScalar,
    r: E,
) -> Result<Option<E>, String> {
    if crate::skel::msc_route::class_a_p7(site, kind, 0) {
        class_a_note(it, site, r)?;
        return Ok(None);
    }
    Ok(port_clear_fold(it, site, t, &[Some(clear_of_final(kind, a, m.get(), r))])?.first().map(|x| x.1))
}

/// C1a clear list (M-X86, M-X91; class C under the [D22] scratch switch): at a listed site,
/// after SC_FINALS, absorb the clear values (C1A_VF, ascending final), squeeze 1 fold
/// challenge (C1A_FOLD) and record (vf, w) per final. `vfs[a]` is final a's clear value.
/// Returns the (final, vf) the consumer reads. Off the list: empty, no transcript event.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn port_clear_fold(
    it: &crate::skel::msc_route::PortInst,
    site: &str,
    t: &mut Transcript,
    vfs: &[Option<E>],
) -> Result<Vec<(usize, E)>, String> {
    use zkml_reduction::resident::reduce::masked_port::{c1a_fold, fold_weight};
    let atoms = crate::skel::msc_route::vf_atoms(site);
    if atoms.is_empty() {
        return Ok(Vec::new());
    }
    let vf = atoms
        .iter()
        .map(|&a| vfs.get(a).copied().flatten().map(|v| (a, v)).ok_or("C1a clear final: closing value not opened"))
        .collect::<Result<Vec<_>, _>>()?;
    let vals: Vec<E> = vf.iter().map(|x| x.1).collect();
    let alpha = c1a_fold(t, &vals);
    for &(a, v) in &vf {
        crate::skel::msc_route::port_clear_set(it, a, v, fold_weight(alpha, a))?;
    }
    Ok(vf)
}

// V = A - m kappa(r) for the clear fold (host, C1b-2 removes it).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub(crate) fn clear_of_final(site: &str, a: E, m: E, r: E) -> E {
    // ZKML-DISPATCH-UNREGISTERED: host stmt_dev env flag only; no launch.
    // Its caller's run is probed: res.sumcheck_masked (gpu_pipeline.rs:2638).
    if crate::gpu_ntt::msc_dev_site_zeroed(site) {
        #[cfg(feature = "stmt_dev")]
        eprintln!("CLEAR_OF_FINAL site={site} early_return={}", crate::gpu_ntt::msc_dev_count(site, 2));
        return a;
    }
    #[cfg(feature = "stmt_dev")]
    eprintln!("CLEAR_OF_FINAL site={site} subtract={}", crate::gpu_ntt::msc_dev_count(site, 1));
    zkml_reduction::skel::msc_prove::masked_final::<E>(a, E::zero() - m, r)
}

/// The prover math of [`batch_claims_masked_core`] for given masks (`effs[j]` has `d'_j + 1`
/// coefficients: 3, and 4 at the raised round t = n - 1). No schedule call.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn batch_claims_masked_with(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m: E,
) -> Result<(EvalClaim<E>, BatchClaimsProof, crate::gpu_ntt::MaskedRunD), String> {
    batch_claims_masked_phi(p, buf, n_vars, claims, t, effs, m).map(|(c, pr, run, _)| (c, pr, run))
}

/// [`batch_claims_masked_with`] plus phi(point, finals) = (sum_i alpha^i eq(point_i, point)) A(r).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn batch_claims_masked_phi(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m: E,
) -> Result<(EvalClaim<E>, BatchClaimsProof, crate::gpu_ntt::MaskedRunD, E), String> {
    batch_claims_masked_bind(p, buf, n_vars, claims, t, effs, m, &mut |_| Ok(0))
}

/// [`batch_claims_masked_phi`] with the form (b) input binding: `bind` gets the inputs
/// (claim value, alpha^i); with 1 or more edges the arm proves the sum `a = target` with the
/// offset `o = a - mu0` (P-PROOF-481 (1), (2)).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn batch_claims_masked_bind(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m: E,
    bind: &mut dyn FnMut(&[(E, E)]) -> Result<usize, String>,
) -> Result<(EvalClaim<E>, BatchClaimsProof, crate::gpu_ntt::MaskedRunD, E), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    assert!(!claims.is_empty(), "batch_claims needs at least one claim");
    assert_eq!(buf.len(), 1usize << n_vars, "batch_claims shape");
    let want = degs_with_raise(n_vars, 2, &[n_vars.saturating_sub(1)]);
    let effs: crate::skel::msc_route::MaskEffs = effs.into();
    if effs.degs() != want {
        return Err("masked batch: mask degree table off (d' 2..2,3)".to_string());
    }
    absorb_claims(t, claims);
    let alpha = challenge_goldilocks2(t);
    let mut power = E::from(1u64);
    let mut target = E::zero();
    let mut ins = Vec::with_capacity(claims.len());
    for c in claims.iter() {
        target += power * c.value;
        ins.push((c.value, power));
        power *= alpha;
    }
    let w = rlc_eq_resident(p, n_vars, claims, alpha, "batch_claims claim arity");
    let fe = p.lift_ext_resident(buf);
    if bind(&ins)? > 0 {
        // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
        // Its run is probed: res.sumcheck_masked (gpu_pipeline.rs:2638).
        crate::gpu_ntt::set_msc_input_claim(target);
    }
    crate::gpu_ntt::set_msc_atoms_at("batch", vec![crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 0, m }]);
    let run = p
        .sumcheck_resident_masked_d(&fe, &w, t, effs, &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t))
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    // The device final already holds A(r) = V(r) + m kappa(r_t); no host add (it would count m twice).
    let a_r = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_r]);
    debug_assert_eq!(run.mu, target, "masked batch must discharge the RLC target");
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![a_r],
    };
    let (mut wp, mut pw) = (E::zero(), E::from(1u64));
    for c in claims {
        wp += pw * eq_at(&c.point, &run.point);
        pw *= alpha;
    }
    let phi = wp * a_r;
    Ok((
        EvalClaim { point: run.point.clone(), value: a_r },
        BatchClaimsProof {
            sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
            f_final: E::zero(),
            masked: Some(masked),
        },
        run,
        phi,
    ))
}

// ---------------------------------------------------------------------------
// SGD update (the TRAINING side's cheapest missing binding).
// ---------------------------------------------------------------------------

pub fn sgd_reduce(
    p: &mut GpuPipeline,
    grad_w: &DeviceResident<B>,
    lr: B,
    n_row_vars: usize,
    n_col_vars: usize,
    wprime_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, crate::stark::train::ext::SgdUpdateProofExt) {
    assert_eq!(
        wprime_claim.point.len(),
        n_row_vars + n_col_vars,
        "sgd_reduce claim arity"
    );
    // The one resident op: evaluate the gradient at the incoming point. The
    // O(2ⁿ) gradient stays on the device: only this scalar crosses.
    let grad_w_at = eval_claim(p, grad_w, n_row_vars, n_col_vars, &wprime_claim.point);
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&grad_w_at));
    let lr_e = crate::goldilocks::lift(lr);
    (
        EvalClaim { point: wprime_claim.point.clone(), value: wprime_claim.value + lr_e * grad_w_at },
        EvalClaim { point: wprime_claim.point.clone(), value: grad_w_at },
        crate::stark::train::ext::SgdUpdateProofExt { grad_w_at },
    )
}

/// Call-site entry of an activation matmul unit (av_mm, scores_mm): Part F runs the masked core
/// (body in `proof.masked`); else the clear [`matmul_reduce`], unchanged.
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_port(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
) -> (EvalClaim<E>, EvalClaim<E>, MatmulReduceProof) {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    {
        let (ac, bc, mut proof, masked) =
            matmul_dispatch_port(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, site, part_f_now());
        proof.masked = masked;
        (ac, bc, proof)
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
    {
        let _ = site;
        matmul_reduce(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t)
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
mod mm_masked;
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub mod rslink;
/// S4-01 at exact `0xF6`: masked `m_at` / `attn_at` / `head_ats` formed on the device.
pub mod s401;
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub use mm_masked::*;

/// PORTROPE: masked q_rope / k_rope core.
pub mod rope_masked;
