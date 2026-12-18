use crate::goldilocks::challenge_goldilocks2;
use crate::hash_pcs::{
    hiding_is_a_promise_here, LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt,
};
use crate::logup_ftree_verify::{verify_ftree_virtual_with, FTreeVirtualProof};
use crate::matmul::EvalClaim;
use crate::resident::reduce::{verify_matmul_reduce_bt, MatmulBtReduceProof};
use crate::sumcheck_ext::{eval_ext_mle, verify_ext as verify_sumcheck_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// THE PRIVATE-PROMPT ARM: membership instead of gather
// ---------------------------------------------------------------------------

pub fn fold_point(t: &mut Transcript, n_model_vars: usize) -> Vec<E> {
    (0..n_model_vars).map(|_| challenge_goldilocks2(t)).collect()
}

/// **HOW MANY INDEPENDENT FOLD POINTS THE MEMBERSHIP ARGUMENT RUNS AT.** Not a
/// tuning knob: `1` is `2^-95.5` at the reference shape, below the floor, and `3`
/// would buy bits against a proof whose other terms are `2^-111` (the tree's `α`)
/// and `2^-100` (every Ligero opening). See [`fold_point`].
pub const MEMBERSHIP_FOLDS: usize = 2;

/// **THE ARGUMENT'S SOUNDNESS IN BITS, FROM PUBLIC SHAPE ALONE**: the twin of
/// [`crate::hash_pcs::pcs_soundness_bits`], floored against the same
/// [`crate::hash_pcs::MIN_SOUNDNESS_BITS`].
///
/// Summed rather than quoted at its leading term, because which term leads is
/// not the same at every shape. With `A = (2^n_s + 2^n_vocab)/p²` the fraction
/// tree's `α` collision for one instance and
/// `B = 2^(n_s+n_vocab)·n_model/p²` the one-point fold collision:
///
/// ```text
///   Pr[accept ∧ some x0 row is off-table]
///        <= 2^n_s·(2^n_vocab·n_model/p²)²    both folds collide (the leading term)
///         + 2·A·B                             α on one instance, a fold on the other
///         + A²                                α on both
/// ```
///
/// `p` is the Goldilocks modulus and the tree's leaves live in `GF(p²)`, so every
/// denominator is `p²`. `2^-128` is the round number, `1/p²` is what is computed,
/// and the difference is 5e-10 bits in the conservative direction.
pub fn membership_soundness_bits(n_s_vars: usize, n_model_vars: usize, n_vocab_vars: usize) -> f64 {
    const P: f64 = 18_446_744_069_414_584_321.0; // 2^64 − 2^32 + 1
    let inv_p2 = 1.0 / (P * P);
    let pow2 = |n: usize| (n as f64).exp2();
    let a = (pow2(n_s_vars) + pow2(n_vocab_vars)) * inv_p2;
    let b = pow2(n_s_vars + n_vocab_vars) * n_model_vars as f64 * inv_p2;
    // The per-row conjunction, unioned over witness rows ONLY: see `fold_point`.
    // This sum is written out for `MEMBERSHIP_FOLDS == 2` and is not a series: a
    // third instance would add cross terms this line does not have.
    debug_assert_eq!(MEMBERSHIP_FOLDS, 2, "this sum is the two-fold case, term by term");
    let both = pow2(n_s_vars) * (pow2(n_vocab_vars) * n_model_vars as f64 * inv_p2).powi(2);
    -(both + 2.0 * a * b + a * a).log2()
}

pub fn multiplicity_hides(n_vocab_vars: usize, pcs_queries: usize, hiding_x0: bool) -> bool {
    hiding_x0 && hiding_is_a_promise_here(n_vocab_vars, pcs_queries, true)
}

/// The table-side opening point: `E` is `dm × vocab` row-major, so the folded
/// table's MLE at `ζ_t` is `E`'s MLE at `[ζ_t ‖ r_λ]`: the same layout the public
/// arm's `w_open` uses. Shared by both sides so they cannot drift.
pub fn table_fold_point(zeta_t: &[E], r_lambda: &[E]) -> Vec<E> {
    zeta_t.iter().chain(r_lambda.iter()).copied().collect()
}

/// The witness-side opening point: `x0` is `S × dm` row-major, so the folded
/// rows' MLE at `ζ_w` is `x0`'s MLE at `[r_λ ‖ ζ_w]`.
pub fn witness_fold_point(r_lambda: &[E], zeta_w: &[E]) -> Vec<E> {
    r_lambda.iter().chain(zeta_w.iter()).copied().collect()
}

/// **ONE INSTANCE OF THE MEMBERSHIP ARGUMENT**, at one fold point.
///
/// Three objects and no claimed values: the fraction tree, and one opening per
/// side. Every value either party could claim is DERIVED: the witness fold from
/// the tree's own leaf reduction, the table fold from `α − q_t(ζ_t)`: so there
/// is nothing here for a prover to choose.
pub struct EmbedMembershipFold {
    /// `{fold(x0 rows)} ⊆ {fold(E rows)}` as a multiset, with the multiplicity
    /// column COMMITTED.
    pub ftree: FTreeVirtualProof,
    /// `x0` opened at `[r_λ ‖ ζ_w]`, at the value the tree hands back.
    pub x0_fold: LigeroProofExt,
    /// `E` opened at `[ζ_t ‖ r_λ]`, at `α − q_t(ζ_t)`.
    pub e_fold: LigeroProofExt,
}

pub struct EmbedMembershipProof {
    pub folds: [EmbedMembershipFold; MEMBERSHIP_FOLDS],
}

#[allow(clippy::too_many_arguments)]
pub fn verify_embed_membership(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    w_embed_c: &LigeroCommitment,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    hiding_x0: bool,
    t: &mut Transcript,
    proof: &EmbedMembershipProof,
) -> bool {
    verify_embed_membership_inner(
        pcs,
        x0_c,
        w_embed_c,
        n_s_vars,
        n_model_vars,
        n_vocab_vars,
        hiding_x0,
        t,
        proof,
        MEMBERSHIP_FOLDS,
    )
}

/// [`verify_embed_membership`] with the number of instances checked switchable ,
/// the same device, and for the same reason, as
/// [`verify_embed_gather_inner`]'s `check_onehot`: a gate that does not show the
/// forgery VERIFYING once the second instance is skipped has not established that
/// the second instance is what caught it. Every public caller passes
/// [`MEMBERSHIP_FOLDS`].
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_membership_inner(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    w_embed_c: &LigeroCommitment,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    hiding_x0: bool,
    t: &mut Transcript,
    proof: &EmbedMembershipProof,
    folds_checked: usize,
) -> bool {
    if n_s_vars < 1 || n_model_vars < 1 || n_vocab_vars < 1 {
        return false;
    }
    for f in &proof.folds[..folds_checked.min(MEMBERSHIP_FOLDS)] {
        // THE MULTISET IS THE PROMPT. A revealed multiplicity column names every
        // token that occurs and how often; refused before the root is absorbed,
        // by the policy the statement declares and not by the proof's own say-so.
        //
        // **THIS USED TO BE A COMPARISON AND THAT WAS A LATENT OUT-OF-PROCESS
        // BUG.** `proof_wire`'s `LigeroCommitment::get` decodes every
        // intermediate root as `open`, so `f.ftree.m_comm.hide` is `false`
        // unconditionally on an auditor that read the proof from a file, and
        // `!=` would have refused every honest hiding proof the moment the
        // vocabulary was wide enough for `multiplicity_hides` to say `true`. It
        // never fired because every fixture's vocabulary is under `2^13`, where
        // the completeness hatch returns `false` and the two sides agreed by
        // accident. The bit is now DERIVED and the commitment REBUILT inside
        // `verify_ftree_virtual_with`, which is the same screen and refuses in
        // both directions: see that function's `hide_m`.
        let hide_m = multiplicity_hides(n_vocab_vars, pcs.queries, hiding_x0);
        let r_lambda = fold_point(t, n_model_vars);
        let e_point = |zeta_t: &[E]| -> Vec<E> { table_fold_point(zeta_t, &r_lambda) };
        let Some((zeta_w, w_at)) = verify_ftree_virtual_with(
            n_vocab_vars,
            n_s_vars,
            pcs,
            t,
            &f.ftree,
            hide_m,
            None,
            |_| {},
            |zeta_t, want, t| {
                pcs.verify_ext(
                    w_embed_c,
                    &e_point(zeta_t),
                    want,
                    &f.e_fold,
                    n_model_vars + n_vocab_vars,
                    t,
                )
            },
        ) else {
            return false;
        };
        // THE WITNESS-SIDE TIE the virtual arm's contract leaves to the caller.
        let x0_point = witness_fold_point(&r_lambda, &zeta_w);
        if !pcs.verify_ext(x0_c, &x0_point, w_at, &f.x0_fold, n_model_vars + n_s_vars, t) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// THE SUFFIX TIE (`wire::VERSION` 30): the PUBLIC rows of a private-prompt window
// ---------------------------------------------------------------------------

pub const SUFFIX_PAD_ID: usize = 0;

/// The suffix tie's domain tag. Absorbed ONLY on the private-prompt arm with
/// `prompt_len < 2^n_s_vars`: nowhere else: so every open-profile transcript,
/// and the six `fs_transcript_fingerprint_golden*`, are untouched.
pub const SUFFIX_TIE_TAG: &[u8] = b"zkml/embed/suffix-tie/v1";

pub struct SuffixTieProof {
    /// The claimed common value of both sides: absorbed after `ρ`, before either
    /// sum-check's first round.
    pub sum: E,
    /// `n_s_vars` rounds of `Σ_j q_j·w_j`.
    pub x0_side: SumcheckExtProof,
    /// `x̃0(r_σ ‖ ζ_w)`, pinned by `x0_open` and by the side's final product check.
    pub x0_at: E,
    pub x0_open: LigeroProofExt,
    /// `n_vocab_vars` rounds of `Σ_v W_v·t_v`.
    pub e_side: SumcheckExtProof,
    /// `Ẽ(ζ_t ‖ r_σ)`, pinned by `e_open` and by the side's final product check.
    pub e_at: E,
    pub e_open: LigeroProofExt,
}

pub fn suffix_ids(prompt_len: usize, response: &[usize], n_s_vars: usize) -> Option<Vec<usize>> {
    let s = 1usize.checked_shl(n_s_vars as u32)?;
    if prompt_len < 1 || prompt_len > s || response.is_empty() || prompt_len - 1 + response.len() > s {
        return None;
    }
    let fed = &response[..response.len() - 1];
    Some((0..s - prompt_len).map(|i| fed.get(i).copied().unwrap_or(SUFFIX_PAD_ID)).collect())
}

/// **THE TIE'S FIAT–SHAMIR HEADER**, both sides, before `r_σ`: the domain tag,
/// then `prompt_len` and the public row count. Both integers are already in the
/// record (the head absorbs `prompt_len` under `zkml/head/output-span/v1`), so
/// this binds nothing new: it makes the tie's transcript self-describing, so no
/// other argument's bytes can spell the same prefix.
pub fn absorb_suffix_tie_header(t: &mut Transcript, prompt_len: usize, n_public: usize) {
    t.absorb_bytes(SUFFIX_TIE_TAG);
    t.absorb_u64s(&[prompt_len as u64, n_public as u64]);
}

/// The `x0` side's PUBLIC weight: `q[j] = ρ^(j-P)` on the public run `[P, S)`,
/// zero on the private prefix: so `Σ_j q_j·w_j` reads the public rows ONLY and
/// the prefix stays the membership argument's alone. Position-weighted, so the
/// tie binds ORDER on the suffix, which the membership multiset does not.
pub fn suffix_row_weights(prompt_len: usize, rho: E, n_s_vars: usize) -> Vec<E> {
    let mut q = vec![E::zero(); 1usize << n_s_vars];
    let mut p = E::one();
    for x in q.iter_mut().skip(prompt_len) {
        *x = p;
        p *= rho;
    }
    q
}

pub fn suffix_table_weights(ids: &[usize], rho: E, n_vocab_vars: usize) -> Vec<E> {
    let mut w = vec![E::zero(); 1usize << n_vocab_vars];
    let mut p = E::one();
    for &u in ids {
        w[u] += p;
        p *= rho;
    }
    w
}

pub fn suffix_table_weight_at(ids: &[usize], rho: E, zeta_t: &[E]) -> E {
    let mut acc = E::zero();
    let mut p = E::one();
    for &u in ids {
        acc += p * eq_at_index(zeta_t, u);
        p *= rho;
    }
    acc
}

/// **THE SUFFIX TIE, VERIFIED.** Does every row of the public run
/// `[prompt_len, 2^n_s_vars)` of the committed `x0` equal the row of the
/// committed `E` its PUBLIC id names: `response[0..R-1]`, then
/// [`SUFFIX_PAD_ID`]? See [`SuffixTieProof`] for the algebra and
/// `zkml_proto::resident::embed_scatter_sound::prove_embed_suffix` for the
/// Fiat–Shamir order, which this mirrors line for line.
///
/// Everything the verifier compares is DERIVED: the public ids from
/// `prompt_len` and `response`, both weight vectors from them and the squeezed
/// `ρ`, both opening points from the squeezed `r_σ` and the sum-checks' own
/// points. The proof contributes `sum`, two sum-check transcripts, two final
/// values and two openings, and each final value is pinned twice: by its side's
/// final product check and by its opening.
///
/// TOTAL: every arity is screened before anything that could assert, and the
/// bound is FLOORED here, not only in a test: a shape whose one-fold bound
/// falls below [`crate::hash_pcs::MIN_SOUNDNESS_BITS`] is refused.
///
/// It says nothing about the private prefix `[0, prompt_len)`: that is
/// [`verify_embed_membership`]'s, unchanged. In particular row `prompt_len - 1`
///: the first QUERY row: is NOT constrained here.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_suffix(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    w_embed_c: &LigeroCommitment,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    prompt_len: usize,
    response: &[usize],
    t: &mut Transcript,
    proof: &SuffixTieProof,
) -> bool {
    if n_s_vars < 1 || n_model_vars < 1 || n_vocab_vars < 1 {
        return false;
    }
    if suffix_soundness_bits(n_s_vars, n_model_vars, n_vocab_vars)
        < crate::hash_pcs::MIN_SOUNDNESS_BITS
    {
        return false;
    }
    let Some(ids) = suffix_ids(prompt_len, response, n_s_vars) else { return false };
    // A full window has no public run: the caller's arm screen refuses a tie
    // there, and this is its residue.
    if ids.is_empty() || ids.iter().any(|&u| u >= 1usize << n_vocab_vars) {
        return false;
    }
    // (1)-(3): header, `r_σ`, `ρ`.
    absorb_suffix_tie_header(t, prompt_len, ids.len());
    let r_sigma = fold_point(t, n_model_vars);
    let rho = challenge_goldilocks2(t);
    // (4) the one declared scalar, before either side's first round.
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.sum));
    // (5) THE `x0` SIDE: `Σ_j q_j·x̃0(r_σ ‖ j) = sum`, landing on one opening.
    let q = suffix_row_weights(prompt_len, rho, n_s_vars);
    let Some((zeta_w, want_x0)) = verify_sumcheck_ext(proof.sum, n_s_vars, &proof.x0_side, t)
    else {
        return false;
    };
    if want_x0 != eval_ext_mle(&q, &zeta_w) * proof.x0_at {
        return false;
    }
    let x0_point = witness_fold_point(&r_sigma, &zeta_w);
    if !pcs.verify_ext(x0_c, &x0_point, proof.x0_at, &proof.x0_open, n_model_vars + n_s_vars, t) {
        return false;
    }
    // (6) THE `E` SIDE: `Σ_v W_v·Ẽ(v ‖ r_σ) = sum`: the SAME `sum`, which is
    // the whole tie: landing on one opening.
    let Some((zeta_t, want_e)) = verify_sumcheck_ext(proof.sum, n_vocab_vars, &proof.e_side, t)
    else {
        return false;
    };
    if want_e != suffix_table_weight_at(&ids, rho, &zeta_t) * proof.e_at {
        return false;
    }
    pcs.verify_ext(
        w_embed_c,
        &table_fold_point(&zeta_t, &r_sigma),
        proof.e_at,
        &proof.e_open,
        n_model_vars + n_vocab_vars,
        t,
    )
}

pub fn suffix_soundness_bits(n_s_vars: usize, n_model_vars: usize, n_vocab_vars: usize) -> f64 {
    const P: f64 = 18_446_744_069_414_584_321.0; // 2^64 − 2^32 + 1
    let num = n_model_vars as f64
        + ((n_s_vars as f64).exp2() - 1.0)
        + 2.0 * (n_s_vars + n_vocab_vars) as f64;
    -(num / (P * P)).log2()
}

/// `eq(z, idx) = Π_j [bit_j(idx) ? z_j : 1−z_j]`: the multilinear eq kernel at a
/// point and a fixed BOOLEAN index (little-endian, matching
/// `resident::reduce::eq_weights_ext`).
pub fn eq_at_index(z: &[E], idx: usize) -> E {
    let mut acc = E::one();
    for (j, &zj) in z.iter().enumerate() {
        acc *= if (idx >> j) & 1 == 1 { zj } else { E::one() - zj };
    }
    acc
}

pub fn public_onehot_eval(ids: &[usize], n_s_vars: usize, n_vocab_vars: usize, point: &[E]) -> E {
    assert_eq!(ids.len(), 1usize << n_s_vars, "public_onehot_eval: ids length");
    assert_eq!(point.len(), n_vocab_vars + n_s_vars, "public_onehot_eval: point arity [vocab ‖ s]");
    let (r_v, r_s) = point.split_at(n_vocab_vars);
    let mut acc = E::zero();
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < 1usize << n_vocab_vars, "token id {tok} out of vocab");
        acc += eq_at_index(r_s, i) * eq_at_index(r_v, tok);
    }
    acc
}

/// The forward embedding gather's proof: the `A·Bᵀ` sum-check
/// ([`crate::resident::reduce::matmul_reduce_bt`], reused verbatim from the
/// training backward's input matmul) plus the opening that discharges its
/// weight claim.
///
/// Two fields and not four because the sum-check half is the SHARED type: the
/// verifier below calls the same `verify_matmul_reduce_bt` the training path
/// calls, so a divergence between the two reductions is a compile error rather
/// than a soundness difference nobody notices.
pub enum EmbedGatherProof {

    Public {
        bt: MatmulBtReduceProof,
        /// Ligero opening of the embedding table at `[j_point ‖ r_k]`.
        w_open: LigeroProofExt,
    },
    /// **THE PRIVATE-PROMPT ARM** (`wire::VERSION` 19): there is no prompt to
    /// derive a one-hot from, so the gather becomes a MEMBERSHIP argument. See
    /// [`verify_embed_membership`].
    ///
    /// The arm is not a policy input. `SoundInferenceStatement::token_ids` says
    /// which statement is being made, and
    /// `resident::model::sound::verify_model_sound_views` refuses a proof whose arm
    /// disagrees with it: a prover cannot downgrade a public-prompt statement to
    /// the existential by shipping the cheaper proof.
    ///
    /// **…PLUS THE SUFFIX TIE** (`wire::VERSION` 30), `Some` EXACTLY when
    /// `prompt_len < 2^n_s_vars`. The presence is decided by the STATEMENT, not
    /// by the proof: `verify_model_sound_views` refuses a missing tie on a short
    /// prompt and a present one on a full window, both directions and by name.
    /// It cannot appear on the public arm at all: the type has nowhere to put it.
    Private(EmbedMembershipProof, Option<SuffixTieProof>),
}

/// **THE INPUT BINDING.** Does the chain's final `x0` claim come from gathering
/// the PUBLIC `ids` out of the committed embedding table?
///
/// `x0_claim` is the claim the whole inference reduction lands on: the one that
/// used to be discharged by an opening against `x0_root` and nothing else.
/// Discharging it HERE instead ties it to two things the opening never could: a
/// committed table, and a public prompt.
///
/// ```text
///   x0(r_k ‖ r_i) = Σ_j onehot(j ‖ r_i) · E(j ‖ r_k)
/// ```
///
/// The one-hot factor is not read from the proof. `a_final` is compared against
/// [`public_onehot_eval`] of the ids: the same three lines, and the same
/// function, that stop a training step being taken against labels the prover
/// chose (`VERIFIER-BOUNDARY finding #1`). Change one id and the derived scalar
/// moves; the sum-check's own final product check then fails.
///
/// The embedding table is stored `dm × Vocab` row-major: the same layout as
/// `W_unemb`, so the `A·Bᵀ` reduction contracts the Vocab axis with no transpose
/// materialized anywhere.
///
/// TOTAL: every arity and range is screened before anything that could assert.
/// `public_onehot_eval` PANICS on a bad id, and out of process the ids come from
/// a hostile file.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_gather(
    pcs: &LigeroPcs,
    w_embed_c: &LigeroCommitment,
    ids: &[usize],
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    x0_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &EmbedGatherProof,
) -> bool {
    verify_embed_gather_inner(
        pcs, w_embed_c, ids, n_s_vars, n_model_vars, n_vocab_vars, x0_claim, t, proof, true,
    )
}

/// FS-log tags of the gather one-hot compare: each point coordinate, then the recomputed value.
pub const FS_SITE_ONEHOT_POINT: &str = "eg.onehot.point";
pub const FS_SITE_ONEHOT_WANT: &str = "eg.onehot.want";

/// [`verify_embed_gather`] with the PUBLIC-ONEHOT comparison switchable off.
///
/// The same device, and for the same reason, as
/// `resident::embed_scatter_sound`'s `check_onehot` on the backward scatter: a
/// negative gate that does not show the forgery VERIFYING once the check is
/// removed has not established that the check is what caught it. Every public
/// caller passes `true`.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_gather_inner(
    pcs: &LigeroPcs,
    w_embed_c: &LigeroCommitment,
    ids: &[usize],
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    x0_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &EmbedGatherProof,
    check_onehot: bool,
) -> bool {
    if ids.len() != 1usize << n_s_vars
        || ids.iter().any(|&i| i >= 1usize << n_vocab_vars)
        || x0_claim.point.len() != n_model_vars + n_s_vars
    {
        return false;
    }
    let EmbedGatherProof::Public { bt, w_open } = proof else {
        // The caller has already refused an arm mismatch by name; this is the
        // type-level residue of that check and cannot be reached through
        // `verify_model_sound_views`.
        return false;
    };
    // Private weights (version 4): the masked gather DS (E-17), the last MSC
    // instance; the one-hot side stays the public check below.
    use crate::skel::v4v::msc_ds;
    let got = if msc_ds::active() {
        let m = msc_ds::Masked { mu_t: bt.mu_t, rounds: &bt.sumcheck, c: bt.grad_out_final, w_final: bt.w_final };
        msc_ds::verify_masked_ds(
            crate::skel::v4port::Site::Embed, None, n_s_vars, n_vocab_vars, n_model_vars,
            msc_ds::WOrder::ContractedFirst, x0_claim, t, &m,
        )
    } else if bt.mu_t.is_some() {
        eprintln!("[V4] REFUSED {} (Embed)", msc_ds::NAME_OPEN_STMT);
        None
    } else {
        verify_matmul_reduce_bt(n_s_vars, n_vocab_vars, n_model_vars, x0_claim, t, bt)
    };
    let Some((onehot_claim, w_claim)) = got else {
        return false;
    };
    // THE BINDING. `onehot_claim.point` is `[j_point (vocab) ‖ r_i (S)]`, which is
    // exactly the `[r_v ‖ r_s]` layout `public_onehot_eval` documents.
    // L2 carve-out: where part 13 is live the gather final stays in clear by name, so its one-hot
    // recompute is required there and a mismatch has its own name (never a secret weight DS final).
    let carved = msc_ds::gather_carved();
    if carved && !check_onehot {
        return crate::skel::v4port::named::<()>(msc_ds::NAME_P13_GATHER).is_some();
    }
    let want = check_onehot.then(|| public_onehot_eval(ids, n_s_vars, n_vocab_vars, &onehot_claim.point));
    // FS log: the point, then the value recomputed from public ids (never the wire value)
    #[cfg(all(feature = "wire-classify", feature = "field_k3"))]
    if let Some(w) = want {
        use crate::fasr_next::field::canon;
        let note = |site, x: &E| {
            let c = crate::goldilocks::ext_coords(x).map(canon);
            zkml_verifier::wire_classify::fs_note_at(site, [c[0], c[1], c[2]]);
        };
        onehot_claim.point.iter().for_each(|x| note(FS_SITE_ONEHOT_POINT, x));
        note(FS_SITE_ONEHOT_WANT, &w);
    }
    if want.is_some_and(|w| onehot_claim.value != w) {
        let name = if carved { msc_ds::NAME_P13_GATHER } else { "embed gather: the one-hot side differs" };
        return crate::skel::v4port::named::<()>(name).is_some();
    }
    crate::skel::v4port::open(
        pcs,
        crate::skel::v4port::Site::Embed,
        w_embed_c,
        &w_claim.point,
        w_claim.value,
        w_open,
        n_model_vars + n_vocab_vars,
        t,
    )
}

pub fn gather_operand(ids: &[usize], eq_i: &[E], n_vocab_vars: usize) -> Vec<E> {
    let mut f = vec![E::zero(); 1usize << n_vocab_vars];
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < f.len(), "token id {tok} out of vocab");
        f[tok] += eq_i[i];
    }
    f
}
