use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};

// **MOVED to `zkml_reduction::embed_scatter`**: `public_onehot_eval` (and the
// `eq_at_index` it is built from) is the PUBLIC one-hot MLE the verifier
// derives from the token ids. It crossed with `stark::train::ext::
// verify_ce_grad_ext`, its only auditor-side caller. Re-exported.
pub use zkml_reduction::embed_scatter::{
    eq_at_index, gather_operand, public_onehot_eval, verify_embed_gather,
    verify_embed_gather_inner, EmbedGatherProof,
};

use crate::hash_pcs::MultilinearPcsProve;
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::stark::model::backward_ext::ModelEmbedScatterProofExt;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// The PUBLIC one-hot side. Token ids are public inputs; both layouts below are
// built from them without reading a single device byte.
// ---------------------------------------------------------------------------

/// The dense `S × Vocab` one-hot selector (row-major), `S = ids.len()`.
pub fn onehot_rows(ids: &[usize], n_vocab_vars: usize) -> Vec<B> {
    let vocab = 1usize << n_vocab_vars;
    let mut m = vec![B::zero(); ids.len() * vocab];
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < vocab, "token id {tok} out of vocab 2^{n_vocab_vars}");
        m[i * vocab + tok] = B::one();
    }
    m
}

/// The dense `Vocab × S` transpose of [`onehot_rows`]. Built from the public ids
/// directly: never by transposing a resident buffer, which is the O(2ⁿ) copy
/// [`crate::resident::reduce::outer_reduce`] exists to avoid.
pub fn onehot_cols(ids: &[usize], n_s_vars: usize, n_vocab_vars: usize) -> Vec<B> {
    let (s, vocab) = (1usize << n_s_vars, 1usize << n_vocab_vars);
    assert_eq!(ids.len(), s, "onehot_cols: ids must be 2^n_s_vars long");
    let mut m = vec![B::zero(); vocab * s];
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < vocab, "token id {tok} out of vocab 2^{n_vocab_vars}");
        m[tok * s + i] = B::one();
    }
    m
}

// ---------------------------------------------------------------------------
// The witness.
// ---------------------------------------------------------------------------

pub fn scatter_grad_emb(
    p: &mut GpuPipeline,
    grad_x0: &DeviceResident<B>,
    ids: &[usize],
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
) -> DeviceResident<B> {
    assert_eq!(grad_x0.len(), 1usize << (n_s_vars + n_model_vars), "scatter_grad_emb: grad_x0 shape (S × dm)");
    let oh_t = p.upload_base(&onehot_cols(ids, n_s_vars, n_vocab_vars));
    p.witness_gemm(&oh_t, grad_x0, n_vocab_vars, n_s_vars, n_model_vars)
}

// ---------------------------------------------------------------------------
// THE FORWARD GATHER: the INFERENCE input binding.
// ---------------------------------------------------------------------------

/// **`ZKML_PRIVATE_PROMPT`: CLASS S, DEFAULT 0, AND THE PROVER'S KNOB ALONE.**
///
/// `1` takes `token_ids` out of the statement and out of the transcript and
/// replaces the embedding GATHER with the MEMBERSHIP argument
/// ([`prove_embed_membership`]). `0` is byte-identical and Fiat–Shamir-identical
/// to `wire::VERSION` 17 apart from one tag byte in the statement codec: the
/// open-weights, public-prompt profile pays nothing for this.
///
/// **Panics on anything else**, the call `ZKML_COMMITTED_CAST` and
/// `ZKML_REQUIRE_RESIDENCY` make: reading an unknown string as "off" lets a
/// deployment believe it is running a protocol it is not, and here the belief is
/// specifically "my prompt is not in this file".
///
/// **Nothing on the auditor's side reads this.** The arm is DERIVED from
/// `SoundInferenceStatement::token_ids`, which is an `Option` on the wire;
/// `zkml_reduction::verifier_boundary::verify_sound_inference` and
/// `ModelExpectation::check` both branch on that and on nothing else. An
/// auditor's shell cannot move what a proof establishes.
pub fn private_prompt() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = PrivatePromptOverride::get() {
        return o;
    }
    // THROUGH THE PROFILE SHIM: see `committed_rowscale::committed_rowscale_on`.
    match zkml_reduction::privacy_profile::var("ZKML_PRIVATE_PROMPT") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_PRIVATE_PROMPT={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static PRIVATE_PROMPT_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`private_prompt`]. RAII, for the
/// reason `zkml_reduction::cast::CommittedCastOverride` records: this suite runs
/// in parallel and `std::env::set_var` is process-global, so an env-mutating test
/// silently changes the protocol of every other test in flight.
#[cfg(any(test, feature = "test-support"))]
pub struct PrivatePromptOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl PrivatePromptOverride {
    pub fn on(v: bool) -> Self {
        PrivatePromptOverride(PRIVATE_PROMPT_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    fn get() -> Option<bool> {
        PRIVATE_PROMPT_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for PrivatePromptOverride {
    fn drop(&mut self) {
        PRIVATE_PROMPT_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prove_embed_membership(
    p: &mut GpuPipeline,
    pcs: &crate::hash_pcs::LigeroPcs,
    x0: &[B],                                             // S × dm, row-major
    x0_prover: &crate::hash_pcs::LigeroProverState<B>,
    w_embed: &DeviceResident<B>,                          // dm × Vocab
    w_embed_prover: &crate::hash_pcs::LigeroProverState<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    hiding_x0: bool,
    t: &mut Transcript,
) -> zkml_reduction::embed_scatter::EmbedMembershipProof {
    crate::v4_route::refuse_private("the membership embed arm");
    use zkml_reduction::embed_scatter as es;
    let (s, dm, v) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_vocab_vars);
    assert_eq!(x0.len(), s * dm, "prove_embed_membership: x0 shape (S × dm)");
    assert_eq!(w_embed.len(), dm * v, "prove_embed_membership: embedding shape (dm × Vocab)");

    let hide_m = es::multiplicity_hides(n_vocab_vars, pcs.queries, hiding_x0);
    let mut folds = Vec::with_capacity(es::MEMBERSHIP_FOLDS);
    for _ in 0..es::MEMBERSHIP_FOLDS {
        // The SECOND point is squeezed here, after the first instance's whole
        // transcript: its tree and both its openings. That ordering is what the
        // squared bound rests on, and it comes for free from the loop.
        let r_lambda = es::fold_point(t, n_model_vars);
        let eq = reduce::eq_weights_ext(&r_lambda);
        // The two folds. `collapse_rows` differs because the two matrices store
        // the `d_model` axis on opposite sides: `x0` is S × dm (collapse
        // COLUMNS), `E` is dm × Vocab (collapse ROWS).
        let w_fold: Vec<E> = crate::profile::timed("prove.membership.fold_x0", || {
            crate::sumcheck_ext::restrict_base_by_ext(x0, &eq, s, dm, false)
        });
        let table: Vec<E> = crate::profile::timed("prove.membership.fold_table", || {
            let g = p.restrict(w_embed, &eq, dm, v, true);
            p.materialize_ext(&g)
        });
        let (ftree, zeta_w, e_fold) = crate::logup_ftree::prove_ftree_virtual_with(
            &w_fold,
            &table,
            pcs,
            t,
            crate::logup_ftree::FTreeGpu::from_env(),
            hide_m,
            // Nothing about the table is absorbed: the root is in the statement
            // seed and the fold point is a challenge. See
            // `verify_ftree_virtual_with`.
            |_t, _tab| {},
            |zeta_t, t| {
                crate::profile::timed("prove.membership.open_table", || {
                    pcs.open_ext(w_embed_prover, &es::table_fold_point(zeta_t, &r_lambda), t).1
                })
            },
        )
        .expect(
            "the membership tree must build: every row of `x0` is a row of `E` by construction, \
             and `alpha` colliding with a fold is ~2^-111",
        );
        let x0_fold = crate::profile::timed("prove.membership.open_x0", || {
            pcs.open_ext(x0_prover, &es::witness_fold_point(&r_lambda, &zeta_w), t).1
        });
        folds.push(es::EmbedMembershipFold { ftree, x0_fold, e_fold });
    }
    let folds = folds
        .try_into()
        .unwrap_or_else(|_| unreachable!("the loop ran MEMBERSHIP_FOLDS times"));
    es::EmbedMembershipProof { folds }
}

/// Prover for [`zkml_reduction::embed_scatter::verify_embed_suffix`]: the
/// SUFFIX TIE (`wire::VERSION` 30): every row of the public run
/// `[prompt_len, S)` of `x0` is the table row its public id names,
/// `response[0..R-1]` then pad id 0. See
/// `zkml_reduction::embed_scatter::SuffixTieProof` for the algebra.
///
/// Runs AFTER [`prove_embed_membership`], on the same transcript, at the same
/// point the verifier runs it. **FIAT–SHAMIR ORDER** (the verifier mirrors it
/// line for line):
///
/// 1. `absorb_suffix_tie_header`: `zkml/embed/suffix-tie/v1`, `prompt_len`,
///    the public row count;
/// 2. squeeze `r_σ` (`fold_point`, `n_model_vars` challenges): after both
///    commitments, which are in the statement seed;
/// 3. squeeze `ρ`: after `r_σ`, so the ρ-polynomial is fixed by the fold;
/// 4. absorb `sum`: it is a function of `r_σ` and `ρ`, and it is the claimed
///    sum of BOTH sum-checks, so it must be in the record before either's
///    first round;
/// 5. the `x0` side's `n_s_vars` rounds → `ζ_w`; open `x0` at `[r_σ ‖ ζ_w]`;
/// 6. the `E` side's `n_vocab_vars` rounds → `ζ_t`; open `E` at `[ζ_t ‖ r_σ]`.
///
/// Nothing is squeezed that depends on a value absorbed later.
///
/// Both folds are the membership's own: the `x0` fold on the host
/// (`restrict_base_by_ext`), the table fold as `GpuPipeline::restrict` over the
/// resident `E`. `ponytail:` the table fold at `r_σ` repeats the membership's
/// `restrict` work at a new point (`2^(n_model+n_vocab)` mul-adds, one per
/// proof); sharing a fold point with membership instance 2 would save it and
/// is NOT done, because the two arguments' independence is what their separate
/// bounds are stated under.
#[allow(clippy::too_many_arguments)]
pub fn prove_embed_suffix(
    p: &mut GpuPipeline,
    pcs: &crate::hash_pcs::LigeroPcs,
    x0: &[B],                                    // S × dm, row-major
    x0_prover: &crate::hash_pcs::LigeroProverState<B>,
    w_embed: &DeviceResident<B>,                 // dm × Vocab
    w_embed_prover: &crate::hash_pcs::LigeroProverState<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    prompt_len: usize,
    response: &[usize],
    t: &mut Transcript,
) -> zkml_reduction::embed_scatter::SuffixTieProof {
    crate::v4_route::refuse_private("the membership embed arm");
    use zkml_reduction::embed_scatter as es;
    let (s, dm, v) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_vocab_vars);
    assert_eq!(x0.len(), s * dm, "prove_embed_suffix: x0 shape (S × dm)");
    assert_eq!(w_embed.len(), dm * v, "prove_embed_suffix: embedding shape (dm × Vocab)");
    let ids = es::suffix_ids(prompt_len, response, n_s_vars)
        .expect("prove_embed_suffix: the claimed span must fit the window");
    assert!(!ids.is_empty(), "prove_embed_suffix: a full window has no public run and no tie");

    // (1)-(3)
    es::absorb_suffix_tie_header(t, prompt_len, ids.len());
    let r_sigma = es::fold_point(t, n_model_vars);
    let rho = zkml_reduction::goldilocks::challenge_goldilocks2(t);
    let eq = reduce::eq_weights_ext(&r_sigma);
    let w: Vec<E> = crate::profile::timed("prove.suffix.fold_x0", || {
        crate::sumcheck_ext::restrict_base_by_ext(x0, &eq, s, dm, false)
    });
    let q = es::suffix_row_weights(prompt_len, rho, n_s_vars);
    // (4) the one declared scalar.
    let sum: E = q.iter().zip(&w).map(|(a, b)| *a * *b).sum();
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&sum));
    // (5) the `x0` side.
    let (sum_x0, x0_side, zeta_w, _q_at, x0_at) = crate::sumcheck_ext::prove_ext(&q, &w, t);
    debug_assert_eq!(sum_x0, sum, "the x0 side's claimed sum is the declared one");
    let (x0_val, x0_open) = crate::profile::timed("prove.suffix.open_x0", || {
        pcs.open_ext(x0_prover, &es::witness_fold_point(&r_sigma, &zeta_w), t)
    });
    debug_assert_eq!(x0_val, x0_at, "the fold's MLE at ζ_w IS x0's MLE at [r_σ ‖ ζ_w]");
    // (6) the `E` side. NOT asserted equal to `sum`: on a forged window the two
    // sides disagree, and that disagreement is exactly what the verifier refuses
    //: the gates build such a window through this prover on purpose.
    let table: Vec<E> = crate::profile::timed("prove.suffix.fold_table", || {
        let g = p.restrict(w_embed, &eq, dm, v, true);
        p.materialize_ext(&g)
    });
    let wv = es::suffix_table_weights(&ids, rho, n_vocab_vars);
    let (_sum_e, e_side, zeta_t, _w_at, e_at) = crate::sumcheck_ext::prove_ext(&wv, &table, t);
    let (e_val, e_open) = crate::profile::timed("prove.suffix.open_table", || {
        pcs.open_ext(w_embed_prover, &es::table_fold_point(&zeta_t, &r_sigma), t)
    });
    debug_assert_eq!(e_val, e_at, "the fold's MLE at ζ_t IS E's MLE at [ζ_t ‖ r_σ]");
    es::SuffixTieProof { sum, x0_side, x0_at, x0_open, e_side, e_at, e_open }
}

/// P2-D release refusal name (`design_p7_x7k8_final` 1.3 P6, 1.9): the masked gather sum-check
/// must discharge the chain's `x0_claim.value` in release builds as well as debug builds.
pub const NAME_P7_GATHER_TARGET: &str = "p7 gather target mismatch";

/// Release-enforced target check of `prove_embed_gather` (P6): refuses `mu != target` by fixed
/// name without printing any field values.
pub fn check_p7_gather_target(mu: E, target: E) -> Result<(), String> {
    if mu != target {
        return Err(format!("{NAME_P7_GATHER_TARGET}: masked gather sum-check target mismatch"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn prove_embed_gather(
    p: &mut GpuPipeline,
    pcs: &crate::hash_pcs::LigeroPcs,
    w_embed: &DeviceResident<B>, // dm × Vocab, the SAME layout as W_unemb
    w_embed_prover: &crate::hash_pcs::LigeroProverState<B>,
    ids: &[usize],
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    x0_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> EmbedGatherProof {
    let (dm, v) = (1usize << n_model_vars, 1usize << n_vocab_vars);
    assert_eq!(ids.len(), 1usize << n_s_vars, "prove_embed_gather: one id per position");
    assert_eq!(w_embed.len(), dm * v, "prove_embed_gather: embedding shape (dm × Vocab)");
    assert_eq!(
        x0_claim.point.len(),
        n_model_vars + n_s_vars,
        "prove_embed_gather: x0 claim layout [dm cols ‖ s rows]"
    );
    let (r_k, r_i) = x0_claim.point.split_at(n_model_vars);
    let f = crate::profile::timed("prove.gather.operand", || {
        if let Some(f) = crate::gpu1to1_hook!(A8, "a8.gather",
            crate::gpu1to1::a8::hook_gather(p, ids, r_i, n_vocab_vars)) {
            return f;
        }
        let host = gather_operand(ids, &reduce::eq_weights_ext(r_i), n_vocab_vars);
        p.upload_ext(&host)
    });
    let g = p.restrict(w_embed, &reduce::eq_weights_ext(r_k), dm, v, true);
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    if crate::v4_route::msc_on() {
        // MSC: the gather sum-check is masked; its weight claim goes to the MSC route.
        let (off, log) = crate::v4_route::weight_slot("embedding", None).expect("MSC: embedding slot");
        let rk: Vec<E> = r_k.to_vec();
        // P2-D (design_p7_x7k8_final 1.3 P1/P6): at the Part 7 key only (inert at 0x04, 0xF4,
        // 0xF5 of record), hand off (pt, a, off) to msc_route and set the device target claim `a`.
        struct GatherX0Cleanup(bool);
        impl Drop for GatherX0Cleanup {
            fn drop(&mut self) {
                if self.0 {
                    crate::gpu_ntt::clear_msc_input_claim();
                    crate::skel::msc_route::clear_gather_x0();
                }
            }
        }
        let mut p7_guard = GatherX0Cleanup(false);
        if crate::skel::msc_route::p7_unified() {
            crate::skel::msc_route::set_gather_x0(x0_claim.point.clone(), x0_claim.value, off)
                .unwrap_or_else(|e| panic!("{e}"));
            crate::gpu_ntt::set_msc_input_claim(x0_claim.value);
            p7_guard.0 = true;
        }
        let run = reduce::masked_weight_ds(p, &f, &g, t, off, log, &|pt: &[E]| pt.iter().chain(&rk).copied().collect());
        p7_guard.0 = false;
        check_p7_gather_target(run.mu, x0_claim.value).unwrap_or_else(|e| panic!("{e}"));
        return EmbedGatherProof::Public {
            bt: reduce::MatmulBtReduceProof { sumcheck: run.proof, grad_out_final: run.f_final, w_final: E::zero(), mu_t: Some(run.mu_t) },
            w_open: crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()),
        };
    }
    let rs = p.sumcheck_resident(&f, &g, t);
    debug_assert_eq!(
        rs.claimed_sum, x0_claim.value,
        "the gather sum-check must discharge the chain's x0 claim — if it does not, \
         `x0` is not the embedding of the declared token ids"
    );
    let w_point: Vec<E> = rs.point.iter().chain(r_k).copied().collect();
    let w_open = if crate::v4_route::on() {
        crate::v4_route::claim("embedding", &w_point, rs.g_final);
        crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
    } else {
        let (w_val, w_open) =
            crate::profile::timed("prove.gather.open", || pcs.open_ext(w_embed_prover, &w_point, t));
        debug_assert_eq!(w_val, rs.g_final, "the embedding opening must equal the sum-check's E claim");
        w_open
    };
    EmbedGatherProof::Public {
        bt: reduce::MatmulBtReduceProof {
            sumcheck: rs.proof,
            grad_out_final: rs.f_final,
            w_final: rs.g_final,
            mu_t: None,
        },
        w_open,
    }
}

// ---------------------------------------------------------------------------
// The chain.
// ---------------------------------------------------------------------------

/// Prover: reduce an updated-embedding-master `E'` claim to the committed `E`
/// master anchor, the driving `grad_x0` claim, and the (public) onehot claim.
///
/// Returns `(E master, grad_x0, onehot, proof)`: the host's return order.
/// `emb_prime_claim.point` is `[dm cols ‖ vocab rows]`.
#[allow(clippy::too_many_arguments)]
pub fn prove_embed_scatter_sound(
    p: &mut GpuPipeline,
    onehot: &DeviceResident<B>,   // S × Vocab (public selector, resident)
    grad_x0: &DeviceResident<B>,  // S × dm
    grad_emb: &DeviceResident<B>, // Vocab × dm
    lr: B,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    emb_prime_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, EvalClaim<E>, ModelEmbedScatterProofExt) {
    assert_eq!(onehot.len(), 1usize << (n_s_vars + n_vocab_vars), "prove_embed_scatter_sound: onehot shape");
    assert_eq!(grad_x0.len(), 1usize << (n_s_vars + n_model_vars), "prove_embed_scatter_sound: grad_x0 shape");
    assert_eq!(grad_emb.len(), 1usize << (n_vocab_vars + n_model_vars), "prove_embed_scatter_sound: grad_E shape");
    assert_eq!(
        emb_prime_claim.point.len(),
        n_model_vars + n_vocab_vars,
        "prove_embed_scatter_sound: E' claim layout [dm cols ‖ vocab rows]"
    );
    // 1. SGD split: E' → E #master + grad_E, both at the incoming point.
    let (emb_master, grad_emb_claim, sgd) =
        reduce::sgd_reduce(p, grad_emb, lr, n_vocab_vars, n_model_vars, emb_prime_claim, t);
    // 2. weight-grad: grad_E = onehotᵀ·grad_x0 → onehot claim + grad_x0 claim.
    //    A = onehot (S×Vocab), G = grad_x0 (S×dm), contracted over S.
    let (onehot_claim, grad_x0_claim, bwd) =
        reduce::outer_reduce(p, onehot, grad_x0, n_s_vars, n_vocab_vars, n_model_vars, &grad_emb_claim, t);
    (emb_master, grad_x0_claim, onehot_claim, ModelEmbedScatterProofExt { sgd, bwd })
}

#[allow(clippy::too_many_arguments)]
pub fn verify_embed_scatter_sound(
    ids: &[usize], // PUBLIC token ids
    lr: B,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    emb_prime_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &ModelEmbedScatterProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    verify_inner(ids, lr, n_s_vars, n_model_vars, n_vocab_vars, emb_prime_claim, t, proof, true)
}

#[allow(clippy::too_many_arguments)]
fn verify_inner(
    ids: &[usize],
    lr: B,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    emb_prime_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &ModelEmbedScatterProofExt,
    check_onehot: bool,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    if emb_prime_claim.point.len() != n_model_vars + n_vocab_vars {
        return None;
    }
    let (emb_master, grad_emb_claim) = reduce::verify_sgd_reduce(lr, emb_prime_claim, t, &proof.sgd);
    let (onehot_claim, grad_x0_claim) =
        reduce::verify_outer_reduce(n_s_vars, n_vocab_vars, n_model_vars, &grad_emb_claim, t, &proof.bwd)?;
    // THE CRUX: nothing commits the onehot side, so the verifier recomputes it.
    if check_onehot
        && onehot_claim.value != public_onehot_eval(ids, n_s_vars, n_vocab_vars, &onehot_claim.point)
    {
        return None;
    }
    Some((emb_master, grad_x0_claim))
}
