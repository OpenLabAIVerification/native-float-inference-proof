use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{
    eval_base_at_ext, prove3_ext, prove_ext, verify3_ext, verify_ext, Sumcheck3ExtProof, SumcheckExtProof,
};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use std::collections::HashMap;

/// LogUp proof: the revealed multiplicities plus the two sum-checks and the
/// helper/witness openings at sum-check B's point (checked against commitments
/// by the caller).
pub struct LookupProof {
    pub multiplicities: Vec<u64>,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    pub h_at_b: E,
    pub w_at_b: E,
}

/// Reduced claims the caller must discharge by opening the committed helper
/// column `h` (at `h_at_a` and `h_at_b`) and the committed witness `w` (at
/// `w_at_b`). `h_at_b.point == w_at_b.point`.
pub struct LookupClaims {
    pub h_at_a: EvalClaim<E>,
    pub h_at_b: EvalClaim<E>,
    pub w_at_b: EvalClaim<E>,
}

use crate::goldilocks::lift;

#[inline]
fn e_from_u64(x: u64) -> E {
    lift(B::from(x))
}

/// The Fp2 generator `u` (u² = 7). An extension element is `c0 + c1·u` with base
/// components `.c0`/`.c1`, so a base-split helper column recombines as
/// `h(pt) = h0(pt) + u·h1(pt)`: the mechanism the committed wiring uses to
/// commit the extension-valued `h` as two BASE Ligero columns.
#[inline]
fn ext_unit() -> E {
    crate::goldilocks::ext_basis(1)
}

/// eq(z, ·) weights over GF(p²); z[0] is the LSB variable (matches `fold_ext`
/// and `eq_weights` conventions in the sum-check modules).
use crate::goldilocks::eq_weights as eq_weights_ext;

/// Value of the eq(τ, ·) multilinear at an extension point: Π_i [τ_i·p_i +
/// (1−τ_i)(1−p_i)]. ONE body for the repo: see `eq_eval`'s doc for why the
/// nine former copies merge bit-identically despite contracting an axis.
use crate::goldilocks::eq_eval as eq_point;

fn commit_col(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    crate::profile::timed("logup.commit", || {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            // `false` is the host arm's `commit`, which takes no pad.
            pcs.commit_gpu(evals, n_vars, false)
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            MultilinearPcs::<B>::commit(pcs, evals, n_vars)
        }
    })
}

pub use zkml_reduction::committed_cast_logup::multiplicities;

/// Public inputs (table + revealed multiplicities) absorbed before drawing α so
/// the challenge binds them. Prover and verifier absorb identically.
fn absorb_public(transcript: &mut Transcript, table: &[B], m: &[u64]) {
    transcript.absorb_field_elements(table);
    transcript.absorb_u64s(m);
}

fn batch_shifted_inverses(alpha: E, v: impl IntoIterator<Item = E>) -> Option<Vec<E>> {
    crate::profile::timed("logup.h_inverse", || {
        let mut d: Vec<E> = v.into_iter().map(|vi| alpha - vi).collect();
        if d.iter().any(|x| x.is_zero()) {
            return None; // α = v_i only with negligible probability
        }
        ark_ff::batch_inversion(&mut d);
        Some(d)
    })
}

/// The helper column `h_i = 1/(α − w_i)`. Panics if `α = w_i`, matching the
/// per-element `.expect` this replaced: a transcript-derived α collides with a
/// witness value only with negligible probability, and if it ever does we want
/// the panic, not a silently wrong column.
fn helper_column(alpha: E, w: impl IntoIterator<Item = E>) -> Vec<E> {
    batch_shifted_inverses(alpha, w).expect("α ≠ w_i whp")
}

/// Compute S = Σ_j m_j/(α − t_j) from the public table and multiplicities.
fn rhs_sum(alpha: E, table: &[B], m: &[u64]) -> Option<E> {
    let inv = batch_shifted_inverses(alpha, table.iter().copied().map(lift))?;
    Some(inv.iter().zip(m).map(|(&i, &mj)| e_from_u64(mj) * i).sum())
}

/// Prove {w_i} ⊆ {table_j}. `w.len()` must be a power of two. Returns the reduced
/// claims (for the caller to open committed h & w) and the proof, or `None` if
/// the witness contains an out-of-table value.
pub fn prove_lookup(w: &[B], table: &[B], transcript: &mut Transcript) -> Option<(LookupClaims, LookupProof)> {
    let n = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, w.len(), "witness length must be a power of two");
    let m = multiplicities(w, table)?;

    absorb_public(transcript, table, &m);
    let alpha = challenge_goldilocks2(transcript);

    // Helper column h_i = 1/(α − w_i) and the RHS grand sum S.
    let h = helper_column(alpha, w.iter().copied().map(lift));
    let s = rhs_sum(alpha, table, &m)?;

    // Sum-check A: Σ_x h(x)·1 = S.
    let ones = vec![E::one(); w.len()];
    let (sum_a, sc_a, pt_a, h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    // Sum-check B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let (sum_b, sc_b, pt_b, _eq_b, h_b, g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let w_at_b = eval_base_at_ext(w, &pt_b);
    debug_assert_eq!(g_b, alpha - w_at_b, "B's third operand is α − w(ptB)");

    let claims = LookupClaims {
        h_at_a: EvalClaim { point: pt_a, value: h_a },
        h_at_b: EvalClaim { point: pt_b.clone(), value: h_b },
        w_at_b: EvalClaim { point: pt_b, value: w_at_b },
    };
    Some((claims, LookupProof { multiplicities: m, sc_a, sc_b, h_at_b: h_b, w_at_b }))
}

/// Verify a LogUp proof against the public `table`. `n_vars` is log2 of the
/// witness length. Returns the reduced claims (to open against committed h & w)
/// or `None` on any inconsistency.
pub fn verify_lookup(
    table: &[B],
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &LookupProof,
) -> Option<LookupClaims> {
    if proof.multiplicities.len() != table.len() {
        return None;
    }
    absorb_public(transcript, table, &proof.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, table, &proof.multiplicities)?;

    // Sum-check A must discharge to the verifier-computed S (not a prover value).
    let (pt_a, h_a) = verify_ext(s, n_vars, &proof.sc_a, transcript)?;

    // Sum-check B: well-formedness, claimed sum fixed to 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &proof.sc_b, transcript)?;

    // Tie B's final product to the opened helper/witness: prod_b must equal
    // eq(τ,ptB)·h(ptB)·(α − w(ptB)).
    let eq_b = eq_point(&tau, &pt_b);
    if prod_b != eq_b * proof.h_at_b * (alpha - proof.w_at_b) {
        return None;
    }

    Some(LookupClaims {
        h_at_a: EvalClaim { point: pt_a, value: h_a },
        h_at_b: EvalClaim { point: pt_b.clone(), value: proof.h_at_b },
        w_at_b: EvalClaim { point: pt_b, value: proof.w_at_b },
    })
}

// ---------------------------------------------------------------------------
// Committed LogUp: the live-cast wiring core. `prove_lookup` above returns
// reduced claims for the CALLER to open; here we close the loop by committing
// the witness `w` and the extension helper `h` (as its two base components) with
// the hash PCS and discharging the reduced claims ourselves. This makes the
// LogUp a SELF-CONTAINED sound argument (no recompute-trust), and concretely
// resolves the deferred wrinkle: the Ligero PCS commits BASE-field vectors, and
// `h` is extension-valued, so we commit h.c0 and h.c1 separately and reconstruct
// h at the reduced points via `open_ext` (a base column at a GF(p²) point).
// ---------------------------------------------------------------------------

use zkml_verifier::sound_inference::MIN_PCS_QUERIES as LOOKUP_QUERIES;

/// A fully committed LogUp proof: the revealed (small) multiplicities, the
/// witness/helper commitments, the two sum-checks, and the PCS openings that
/// discharge the reduced claims. Unlike [`LookupProof`], nothing here is trusted
/// to the caller: the helper/witness openings are checked against commitments.
pub struct CommittedLookupProof {
    pub multiplicities: Vec<u64>,
    pub w_comm: LigeroCommitment,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    // Helper openings at sum-check A's point (h split into base components).
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    // Helper + witness openings at sum-check B's point.
    pub h0_b: E,
    pub h1_b: E,
    pub w_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub w_b_proof: LigeroProofExt,
}

/// Run the committed LogUp on a witness whose commitment is ALREADY absorbed
/// into the transcript (so a caller committing several columns up front: e.g.
/// the cast, which also opens the wide/output columns at a shared point: can
/// bind them all before any α). Both `pt_a` and `pt_b` are returned so the
/// caller can open additional committed columns at the LogUp's reduced points if
/// it wants; the cast instead draws its own fresh tie point after the LogUps.
#[allow(clippy::too_many_arguments)]
fn prove_committed_lookup_core(
    w: &[B],
    w_prover: &LigeroProverState<B>,
    w_comm: LigeroCommitment,
    table: &[B],
    m: Vec<u64>,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    let n = w.len().trailing_zeros() as usize;
    absorb_public(transcript, table, &m);
    let alpha = challenge_goldilocks2(transcript);

    // Helper h_i = 1/(α − w_i) and the public RHS grand sum S.
    let h = helper_column(alpha, w.iter().copied().map(lift));
    let s = rhs_sum(alpha, table, &m)?;

    // Commit h as its two base components. h depends on α, so it is committed
    // only now: bound (via its commitment) before the sum-check challenges.
    let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
    let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
    let (h0_prover, h0_comm) = commit_col(pcs, &h0, n);
    let (h1_prover, h1_comm) = commit_col(pcs, &h1, n);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        commit_col(pcs, &h2, n)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, transcript);

    // Sum-check A: Σ_x h(x) = S.
    let ones = vec![E::one(); w.len()];
    let (sum_a, sc_a, pt_a, h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    // Sum-check B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let (sum_b, sc_b, pt_b, _eq_b, _h_b, _g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    // Discharge the reduced claims by opening the committed columns (same order
    // the verifier replays).
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (w_b, w_b_proof) = pcs.open_ext(w_prover, &pt_b, transcript);

    #[cfg(not(feature = "field_k3"))]
    debug_assert_eq!(h0_a + ext_unit() * h1_a, h_a, "reconstructed h(ptA) must equal sum-check A's value");
    #[cfg(feature = "field_k3")]
    debug_assert_eq!(
        h0_a + ext_unit() * h1_a + crate::goldilocks::ext_basis(2) * h2_a,
        h_a,
        "reconstructed h(ptA) must equal sum-check A's value"
    );

    Some(CommittedLookupProof {
        multiplicities: m,
        w_comm,
        h0_comm,
        h1_comm,
        sc_a,
        sc_b,
        h0_a,
        h1_a,
        h0_a_proof,
        h1_a_proof,
        h0_b,
        h1_b,
        w_b,
        h0_b_proof,
        h1_b_proof,
        #[cfg(feature = "field_k3")]
        h2: zkml_reduction::committed_cast_logup::HelperCol2 {
            comm: h2_comm,
            a: h2_a,
            a_proof: h2_a_proof,
            b: h2_b,
            b_proof: h2_b_proof,
        },
        w_b_proof,
    })
}

/// Prove {w_i} ⊆ {table_j} as a self-contained committed argument. `w.len()`
/// must be a power of two. Returns `None` if the witness is out of table.
pub fn prove_committed_lookup(
    w: &[B],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    let n = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, w.len(), "witness length must be a power of two");
    let m = multiplicities(w, table)?;

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit the witness up front: it is fixed before any challenge.
    let (w_prover, w_comm) = commit_col(&pcs, w, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
    prove_committed_lookup_core(w, &w_prover, w_comm, table, m, &pcs, transcript)
}

/// Verify the committed LogUp given the witness commitment is ALREADY absorbed
/// (mirror of [`prove_committed_lookup_core`]).
fn verify_committed_lookup_core(
    table: &[B],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    proof: &CommittedLookupProof,
) -> bool {
    absorb_public(transcript, table, &proof.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = match rhs_sum(alpha, table, &proof.multiplicities) {
        Some(s) => s,
        None => return false,
    };
    MultilinearPcs::<B>::absorb_commitment(pcs, &proof.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &proof.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &proof.h2.comm, transcript);

    // Sum-check A must discharge to the verifier-computed S; its value is h(ptA)
    // since the second operand is the all-ones MLE (≡ 1).
    let (pt_a, h_a) = match verify_ext(s, n_vars, &proof.sc_a, transcript) {
        Some(x) => x,
        None => return false,
    };
    // Sum-check B: well-formedness, claimed sum fixed to 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = match verify3_ext(E::one(), n_vars, &proof.sc_b, transcript) {
        Some(x) => x,
        None => return false,
    };

    // Verify the PCS openings (same order the prover emitted them).
    if !pcs.verify_ext(&proof.h0_comm, &pt_a, proof.h0_a, &proof.h0_a_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_a, proof.h1_a, &proof.h1_a_proof, n_vars, transcript) {
        return false;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_a, proof.h2.a, &proof.h2.a_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.h0_comm, &pt_b, proof.h0_b, &proof.h0_b_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_b, proof.h1_b, &proof.h1_b_proof, n_vars, transcript) {
        return false;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_b, proof.h2.b, &proof.h2.b_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.w_comm, &pt_b, proof.w_b, &proof.w_b_proof, n_vars, transcript) {
        return false;
    }

    // Tie sum-check A's reduced value to the committed helper opening at ptA.
    if ({ let v = proof.h0_a + ext_unit() * proof.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.a; v }) != h_a {
        return false;
    }
    // Tie sum-check B's product to the committed helper + witness at ptB.
    let h_b_open = { let v = proof.h0_b + ext_unit() * proof.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.b; v };
    let eq_b = eq_point(&tau, &pt_b);
    if prod_b != eq_b * h_b_open * (alpha - proof.w_b) {
        return false;
    }
    true
}

/// Verify a [`CommittedLookupProof`] against the public `table`. `n_vars` is
/// log2 of the witness length. Returns `true` iff the proof is sound.
pub fn verify_committed_lookup(
    table: &[B],
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &CommittedLookupProof,
) -> bool {
    if proof.multiplicities.len() != table.len() {
        return false;
    }
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.w_comm, transcript);
    verify_committed_lookup_core(table, n_vars, &pcs, transcript, proof)
}

// ---------------------------------------------------------------------------
// Fixed-point cast via committed lookups: the composition that turns the
// committed LogUp into a *cast* argument. Proves `out = round(wide / 2^D)`
// (round-to-nearest, ties toward +∞) for committed columns, in O(log n) proof:
//
//   • residual  r_i = wide_i − out_i·2^D  is range-checked to [−2^(D−1), 2^(D−1))
//     (a committed lookup): this is |wide − dequant(out)| ≤ ½·ulp, the rounding
//     relation, with ulp = 2^D CONSTANT (the fixed-point case).
//   • output    out_i is range-checked to [−2^(ob−1), 2^(ob−1)) (a second
//     committed lookup): bounds |out| so 2^D·out cannot wrap the field, and is
//     the fixed-point analog of the fp8-FORMAT lookup the floating cast needs.
//   • linear tie r = wide − 2^D·out is checked at a FRESH random point by
//     opening the three committed columns there (Schwartz–Zippel: a multilinear
//     identity that holds at a random point holds everywhere).
//
// Together these pin out to the unique correct rounding of the committed wide
// input. This is the fixed-ulp proof-of-concept for the reveal-based cast's
// O(log n) replacement; the FLOATING-ulp version (fp8/bf16) replaces the single
// residual table with a per-element shift keyed on the output exponent: see the
// module note and SESSION_LOG for that (reviewed) extension.
// ---------------------------------------------------------------------------

/// Embed a signed integer into the base field (negative → field negation).
#[inline]
fn embed_signed(v: i64) -> B {
    if v >= 0 {
        B::from(v as u64)
    } else {
        -B::from((-v) as u64)
    }
}

/// The signed range table [−2^(bits−1), 2^(bits−1)) embedded into the field.
fn signed_range_table(bits: u32) -> Vec<B> {
    let half = 1i64 << (bits - 1);
    (-half..half).map(embed_signed).collect()
}

/// A fixed-point cast argument: the input commitment, the two range lookups
/// (residual + output), and the linear-tie openings at a fresh point.
pub struct FixedCastLookupProof {
    pub w_comm: LigeroCommitment,
    pub r_lookup: CommittedLookupProof,
    pub o_lookup: CommittedLookupProof,
    pub w_lin: E,
    pub o_lin: E,
    pub r_lin: E,
    pub w_lin_proof: LigeroProofExt,
    pub o_lin_proof: LigeroProofExt,
    pub r_lin_proof: LigeroProofExt,
}

/// Prove `out = round(wide / 2^d)` (ties → +∞) as a committed argument. `d` is
/// the (constant) log2 ulp; `ob` bounds the output magnitude to [−2^(ob−1),
/// 2^(ob−1)). `wide.len()` must be a power of two. Returns `None` if the derived
/// output falls out of the `ob` range (the honest prover cannot then build it).
pub fn prove_fixed_cast_lookup(
    wide: &[i64],
    d: u32,
    ob: u32,
    transcript: &mut Transcript,
) -> Option<FixedCastLookupProof> {
    let n = wide.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, wide.len(), "witness length must be a power of two");
    assert!(d >= 1, "ulp exponent must be ≥ 1");
    let pow = 1i64 << d;
    let half = 1i64 << (d - 1);

    // Round-to-nearest, ties → +∞: out = ⌊(wide + ½ulp) / ulp⌋, so the residual
    // r = wide − out·2^d lands in [−½ulp, ½ulp) by construction.
    let out: Vec<i64> = wide.iter().map(|&w| (w + half).div_euclid(pow)).collect();
    let r: Vec<i64> = wide.iter().zip(&out).map(|(&w, &o)| w - o * pow).collect();

    let w_f: Vec<B> = wide.iter().map(|&v| embed_signed(v)).collect();
    let o_f: Vec<B> = out.iter().map(|&v| embed_signed(v)).collect();
    let r_f: Vec<B> = r.iter().map(|&v| embed_signed(v)).collect();

    let (proof, _w_prover, _o_prover, _pcs) = prove_fixed_cast_core(&w_f, &r_f, &o_f, d, ob, transcript)?;
    Some(proof)
}

/// The committed-column engine shared by [`prove_fixed_cast_lookup`] and the
/// commit-nothing-chain drop-in [`prove_cast_via_logup_fixed`]: given the three
/// PRE-EMBEDDED integer columns (wide `w_f`, residual `r_f`, output `o_f`, all
/// signed-embedded into the field), it commits them, discharges the residual +
/// output range lookups, and opens the linear tie `r = w − 2^d·o` at a fresh
/// point. Returns the proof AND the wide/output provers so the drop-in can open
/// those two committed columns at the caller's out-claim points (to tie the
/// incoming out-claim to the committed output and to emit the wide in-claim).
/// `verify_fixed_cast_lookup` mirrors the transcript exactly.
#[allow(clippy::type_complexity)]
fn prove_fixed_cast_core(
    w_f: &[B],
    r_f: &[B],
    o_f: &[B],
    d: u32,
    ob: u32,
    transcript: &mut Transcript,
) -> Option<(FixedCastLookupProof, LigeroProverState<B>, LigeroProverState<B>, LigeroPcs)> {
    let n = w_f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, w_f.len(), "witness length must be a power of two");
    assert!(d >= 1, "ulp exponent must be ≥ 1");
    assert_eq!(r_f.len(), w_f.len());
    assert_eq!(o_f.len(), w_f.len());

    let r_table = signed_range_table(d);
    let o_table = signed_range_table(ob);
    let rm = multiplicities(r_f, &r_table)?;
    let om = multiplicities(o_f, &o_table)?;

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit wide, residual, output up front (all fixed) and bind all three
    // before any challenge, so both lookups AND the tie point are bound to them.
    let (w_prover, w_comm) = commit_col(&pcs, w_f, n);
    let (r_prover, r_comm) = commit_col(&pcs, r_f, n);
    let (o_prover, o_comm) = commit_col(&pcs, o_f, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &r_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &o_comm, transcript);

    let r_lookup = prove_committed_lookup_core(r_f, &r_prover, r_comm, &r_table, rm, &pcs, transcript)?;
    let o_lookup = prove_committed_lookup_core(o_f, &o_prover, o_comm, &o_table, om, &pcs, transcript)?;

    // Linear tie r = wide − 2^d·out at a fresh (post-lookup) random point.
    let pt_lin: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let (w_lin, w_lin_proof) = pcs.open_ext(&w_prover, &pt_lin, transcript);
    let (o_lin, o_lin_proof) = pcs.open_ext(&o_prover, &pt_lin, transcript);
    let (r_lin, r_lin_proof) = pcs.open_ext(&r_prover, &pt_lin, transcript);
    debug_assert_eq!(r_lin, w_lin - lift(B::from(1u64 << d)) * o_lin, "linear tie must hold at pt_lin");

    let proof = FixedCastLookupProof {
        w_comm,
        r_lookup,
        o_lookup,
        w_lin,
        o_lin,
        r_lin,
        w_lin_proof,
        o_lin_proof,
        r_lin_proof,
    };
    Some((proof, w_prover, o_prover, pcs))
}

/// Verify a [`FixedCastLookupProof`]. `n_vars` = log2 length; `d`, `ob` are the
/// public ulp/output-range parameters. Returns `true` iff sound.
pub fn verify_fixed_cast_lookup(
    n_vars: usize,
    d: u32,
    ob: u32,
    transcript: &mut Transcript,
    proof: &FixedCastLookupProof,
) -> bool {
    let r_table = signed_range_table(d);
    let o_table = signed_range_table(ob);
    if proof.r_lookup.multiplicities.len() != r_table.len()
        || proof.o_lookup.multiplicities.len() != o_table.len()
    {
        return false;
    }
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Absorb the three column commitments (R/O commitments live in the lookups),
    // mirroring the prover.
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.r_lookup.w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.o_lookup.w_comm, transcript);

    if !verify_committed_lookup_core(&r_table, n_vars, &pcs, transcript, &proof.r_lookup) {
        return false;
    }
    if !verify_committed_lookup_core(&o_table, n_vars, &pcs, transcript, &proof.o_lookup) {
        return false;
    }

    let pt_lin: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    if !pcs.verify_ext(&proof.w_comm, &pt_lin, proof.w_lin, &proof.w_lin_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.o_lookup.w_comm, &pt_lin, proof.o_lin, &proof.o_lin_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.r_lookup.w_comm, &pt_lin, proof.r_lin, &proof.r_lin_proof, n_vars, transcript) {
        return false;
    }
    // Tie: r(pt) = wide(pt) − 2^d·out(pt).
    let pow = lift(B::from(1u64 << d));
    proof.r_lin == proof.w_lin - pow * proof.o_lin
}

/// A fixed-ulp cast argument in the commit-nothing chain: the committed-lookup
/// cast proof plus the output openings at each incoming out-claim's point (which
/// tie those claims), plus ONE wide opening at the post-reveal point `ρ` (which
/// emits the in-claim).
pub struct CastViaLogupProof {
    pub fixed: FixedCastLookupProof,
    pub o_at: Vec<E>,
    pub o_at_proof: Vec<LigeroProofExt>,
    /// The wide column opened at `ρ`: ONE opening, whatever the claim count.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
}

/// Signed field embedding of an `i128` (residual-sized) integer.
#[inline]
fn embed_signed_i128(v: i128) -> B {
    if v >= 0 {
        B::from(v as u64)
    } else {
        -B::from((-v) as u64)
    }
}

/// Signed field embedding from a (sign, u64 magnitude) pair: the wide/output
/// integer columns, whose magnitudes can span the full u64 (wide) range.
#[inline]
fn embed_signed_mag(sign: bool, mag: u64) -> B {
    if sign {
        -B::from(mag)
    } else {
        B::from(mag)
    }
}

/// Drop-in replacement for `cast::prove_chained_multi_ext` for the FIXED-ulp
/// case. `wide_values` is the exact-dyadic accumulator at `frac_bits`; `out` is
/// the (constant-exponent) output tensor; `ob` bounds the output magnitude to
/// [−2^(ob−1), 2^(ob−1)). Returns the wide in-claims (the reveal path's arity:
/// one entry per out-claim, all the SAME claim) and the committed-lookup proof,
/// or `None` if the outputs are not fixed-exponent (the floating case).
///
/// The in-claim's point is squeezed from the transcript after the committed
/// lookup and the out-claim ties, exactly like the reveal path's
/// [`crate::cast::post_reveal_point`]. Here the wide column is COMMITTED, so any
/// point would already be binding; the squeeze keeps the two discharges the same
/// SHAPE (one transcript-derived in-claim per cast) so the `ZKML_LOGUP_CAST` A/B
/// swaps a discharge and nothing else. It does mean the claims can no longer be
/// bit-identical across discharges: two different transcripts cannot hash to
/// the same point.
pub fn prove_cast_via_logup_fixed<T: crate::dyadic::Dyadic>(
    wide_values: &[B],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    ob: u32,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, CastViaLogupProof)> {
    assert_eq!(wide_values.len(), 1usize << n_vars, "wide length must be 2^n_vars");
    assert_eq!(out.len(), wide_values.len(), "out length must match wide");

    // FIXED-ulp precondition: one shared output exponent k.
    let k0 = out.first()?.dyadic().2;
    if out.iter().any(|o| o.dyadic().2 != k0) {
        return None; // floating-ulp case → sibling increment
    }
    let d_i = frac_bits as i32 + k0;
    if d_i < 1 {
        return None; // no fractional rounding to prove
    }
    let d = d_i as u32;
    let pow_d = 1i128 << d;

    // Build the three integer columns. `w_f`/`o_f` are the signed integers
    // (wide mantissa at frac_bits, output mantissa at 2^k); `r_f` is the exact
    // rounding residual r = w − 2^d·o.
    let mut w_f = Vec::with_capacity(out.len());
    let mut o_f = Vec::with_capacity(out.len());
    let mut r_f = Vec::with_capacity(out.len());
    for (&wv, &ov) in wide_values.iter().zip(out) {
        let (ws, wm) = crate::wide::decompose_exact_dyadic::<B>(wv, frac_bits, 64)?;
        let (os, om, _k) = ov.dyadic();
        let w_int: i128 = if ws { -(wm as i128) } else { wm as i128 };
        let o_int: i128 = if os { -(om as i128) } else { om as i128 };
        let r_int: i128 = w_int - o_int * pow_d;
        w_f.push(embed_signed_mag(ws, wm));
        o_f.push(embed_signed_mag(os, om as u64));
        r_f.push(embed_signed_i128(r_int));
    }

    let (fixed, w_prover, o_prover, pcs) = prove_fixed_cast_core(&w_f, &r_f, &o_f, d, ob, transcript)?;

    // Per out-claim: open the committed output at the claim point (tie to the
    // incoming out-claim), and the committed wide (emit the in-claim). Scale by
    // public powers of two so both live in the reveal path's UNITS: the output
    // opening is the integer mantissa → ×2^k gives the out tensor value; the wide
    // opening is the integer at frac_bits → ×2^(−frac) gives the wide value.
    let inv_frac = lift(crate::wide::pow2::<B>(-(frac_bits as i32)));
    let k_scale = lift(crate::wide::pow2::<B>(k0));
    let mut o_at = Vec::with_capacity(out_claims.len());
    let mut o_at_proof = Vec::with_capacity(out_claims.len());
    for c in out_claims {
        assert_eq!(c.point.len(), n_vars, "out claim arity mismatch");
        let (ov, op) = pcs.open_ext(&o_prover, &c.point, transcript);
        debug_assert_eq!(ov * k_scale, c.value, "output opening must tie to the incoming out-claim");
        o_at.push(ov);
        o_at_proof.push(op);
    }
    // ONE in-claim, at the transcript-squeezed point (mirror of the reveal path).
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    let (w_at, w_at_proof) = pcs.open_ext(&w_prover, &rho, transcript);
    let in_claims = vec![EvalClaim { point: rho, value: w_at * inv_frac }; out_claims.len()];

    Some((in_claims, CastViaLogupProof { fixed, o_at, o_at_proof, w_at, w_at_proof }))
}

/// Verifier for [`prove_cast_via_logup_fixed`]: verifies the committed-lookup
/// cast, then for each out-claim checks the output opening ties to the incoming
/// claim value and returns the wide in-claim. `out_k` is the (public) shared
/// output exponent, `frac_bits` the wide scale: the analogs of the reveal
/// path's `frac_bits`. Returns the in-claims (bit-identical points/values to the
/// prover) or `None` on any inconsistency.
pub fn verify_cast_via_logup_fixed(
    n_vars: usize,
    frac_bits: u32,
    out_k: i32,
    ob: u32,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &CastViaLogupProof,
) -> Option<Vec<EvalClaim<E>>> {
    let d_i = frac_bits as i32 + out_k;
    if d_i < 1 {
        return None;
    }
    let d = d_i as u32;
    if proof.o_at.len() != out_claims.len() || proof.o_at_proof.len() != out_claims.len() {
        return None;
    }
    if !verify_fixed_cast_lookup(n_vars, d, ob, transcript, &proof.fixed) {
        return None;
    }

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    let inv_frac = lift(crate::wide::pow2::<B>(-(frac_bits as i32)));
    let k_scale = lift(crate::wide::pow2::<B>(out_k));
    for (i, c) in out_claims.iter().enumerate() {
        if c.point.len() != n_vars {
            return None;
        }
        // Output opening (against the committed output column) ties to the claim.
        if !pcs.verify_ext(&proof.fixed.o_lookup.w_comm, &c.point, proof.o_at[i], &proof.o_at_proof[i], n_vars, transcript)
        {
            return None;
        }
        if proof.o_at[i] * k_scale != c.value {
            return None;
        }
    }
    // Wide opening at the squeezed point (mirror of the prover) emits the in-claim.
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.fixed.w_comm, &rho, proof.w_at, &proof.w_at_proof, n_vars, transcript) {
        return None;
    }
    Some(vec![EvalClaim { point: rho, value: proof.w_at * inv_frac }; out_claims.len()])
}

use crate::lookup::Table;

/// A committed activation-table lookup proof. Everything the prover supplies is
/// either checked against a verifier-computed quantity (`multiplicities` → `S`)
/// or against a binding commitment (every opening).
pub struct CommittedChainedLookupProof {
    /// Class 3: CERTIFIED: revealed, discharged via `S` and sum-check A.
    pub multiplicities: Vec<u64>,
    pub v_comm: LigeroCommitment,
    pub o_comm: LigeroCommitment,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    pub h0_b: E,
    pub h1_b: E,
    pub v_b: E,
    pub o_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub v_b_proof: LigeroProofExt,
    pub o_b_proof: LigeroProofExt,
    /// `outputs` opened at the caller's out-claim point (ties the incoming claim).
    pub o_at: E,
    pub o_at_proof: LigeroProofExt,
    /// `values` opened at ρ (emits the in-claim).
    pub v_at: E,
    pub v_at_proof: LigeroProofExt,
}

/// Absorb the public statement (both table columns) and the class-3 multiplicities
/// BEFORE either challenge is squeezed. Prover and verifier absorb identically.
fn absorb_public_pairs(transcript: &mut Transcript, table: &Table<B>, m: &[u64]) {
    transcript.absorb_field_elements(&table.inputs);
    transcript.absorb_field_elements(&table.outputs);
    transcript.absorb_u64s(m);
}

/// MUTATION SWITCH (tests only). When set, the λ pair-fold is disabled (λ = 0),
/// which reverts this argument to a membership check on `values` ALONE and leaves
/// the `outputs` column algebraically unconstrained. It exists so the
/// lying-prover gate can be mutation-checked: with the binding reverted the gate
/// must FAIL (the forged output must be ACCEPTED), which is the only way to know
/// the gate tests the binding and not something incidental. Compiled out entirely
/// outside `cfg(test)`.
#[cfg(test)]
thread_local! {
    static MUTATION_DISABLE_PAIR_FOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Squeeze the pair-folding challenge λ (class 2: VERIFIER-COMPUTED). Prover and
/// verifier call this at the same transcript position.
#[inline]
fn pair_fold_lambda(transcript: &mut Transcript) -> E {
    #[allow(clippy::let_and_return)]
    let lambda = challenge_goldilocks2(transcript);
    #[cfg(test)]
    if MUTATION_DISABLE_PAIR_FOLD.with(|c| c.get()) {
        return E::zero();
    }
    lambda
}

/// The λ-folded table column `t_j = inputs_j + λ·outputs_j`.
fn folded_table(table: &Table<B>, lambda: E) -> Vec<E> {
    table.inputs.iter().zip(&table.outputs).map(|(&i, &o)| lift(i) + lambda * lift(o)).collect()
}

/// `S = Σ_j m_j/(α − t_j)` over the λ-folded table: VERIFIER-COMPUTED.
fn rhs_sum_ext(alpha: E, t: &[E], m: &[u64]) -> Option<E> {
    let inv = batch_shifted_inverses(alpha, t.iter().copied())?;
    Some(inv.iter().zip(m).map(|(&i, &mj)| e_from_u64(mj) * i).sum())
}

/// Multiplicity of each table row among the witness PAIRS, or `None` if some
/// pair is not a table row (an honest prover cannot build a proof for a forged
/// output: the pair simply has no bucket).
fn pair_multiplicities(values: &[B], outputs: &[B], table: &Table<B>) -> Option<Vec<u64>> {
    let idx: HashMap<(B, B), usize> =
        table.inputs.iter().zip(&table.outputs).enumerate().map(|(j, (&i, &o))| ((i, o), j)).collect();
    let mut m = vec![0u64; table.inputs.len()];
    for (&v, &o) in values.iter().zip(outputs) {
        m[*idx.get(&(v, o))?] += 1;
    }
    Some(m)
}

pub fn prove_lookup_chained_committed_ext(
    values: &[B],
    outputs: &[B],
    table: &Table<B>,
    n_vars: usize,
    out_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, CommittedChainedLookupProof)> {
    assert_eq!(values.len(), 1usize << n_vars, "values length must be 2^n_vars");
    assert_eq!(outputs.len(), values.len(), "outputs length must match values");
    assert_eq!(out_claim.point.len(), n_vars, "outputs claim arity mismatch");
    let m = pair_multiplicities(values, outputs, table)?;
    prove_lookup_chained_committed_core(values, outputs, table, n_vars, out_claim, m, transcript)
}

#[allow(clippy::too_many_arguments)]
fn prove_lookup_chained_committed_core(
    values: &[B],
    outputs: &[B],
    table: &Table<B>,
    n_vars: usize,
    out_claim: &EvalClaim<E>,
    m: Vec<u64>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, CommittedChainedLookupProof)> {
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit both handles up front: they are fixed before any challenge exists.
    let (v_prover, v_comm) = commit_col(&pcs, values, n_vars);
    let (o_prover, o_comm) = commit_col(&pcs, outputs, n_vars);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &v_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &o_comm, transcript);

    // Class-2 challenges, squeezed only after the statement + m are bound.
    absorb_public_pairs(transcript, table, &m);
    let lambda = pair_fold_lambda(transcript);
    let alpha = challenge_goldilocks2(transcript);

    let t = folded_table(table, lambda);
    let _s = rhs_sum_ext(alpha, &t, &m)?;

    // Virtual folded witness + helper. h depends on α, so it is committed now.
    let w: Vec<E> = values.iter().zip(outputs).map(|(&v, &o)| lift(v) + lambda * lift(o)).collect();
    let h = helper_column(alpha, w.iter().copied());
    let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
    let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
    let (h0_prover, h0_comm) = commit_col(&pcs, &h0, n_vars);
    let (h1_prover, h1_comm) = commit_col(&pcs, &h1, n_vars);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        commit_col(&pcs, &h2, n_vars)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h2_comm, transcript);

    // A: Σ_x h(x) = S.
    let ones = vec![E::one(); values.len()];
    let (_sum_a, sc_a, pt_a, _h_a, _) = prove_ext(&h, &ones, transcript);

    // B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - wi).collect();
    let (sum_b, sc_b, pt_b, _eq_b, _h_b, _g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    // Discharge the reduced claims against the commitments.
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (v_b, v_b_proof) = pcs.open_ext(&v_prover, &pt_b, transcript);
    let (o_b, o_b_proof) = pcs.open_ext(&o_prover, &pt_b, transcript);

    // Tie the INCOMING out-claim to the committed `outputs` column.
    let (o_at, o_at_proof) = pcs.open_ext(&o_prover, &out_claim.point, transcript);
    debug_assert_eq!(o_at, out_claim.value, "outputs opening must tie to the incoming out-claim");

    // Emit the in-claim on the committed `values` column at ρ.
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    let (v_at, v_at_proof) = pcs.open_ext(&v_prover, &rho, transcript);

    Some((
        EvalClaim { point: rho, value: v_at },
        CommittedChainedLookupProof {
            multiplicities: m,
            v_comm,
            o_comm,
            h0_comm,
            h1_comm,
            sc_a,
            sc_b,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            v_b,
            o_b,
            h0_b_proof,
            h1_b_proof,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: h2_comm,
                a: h2_a,
                a_proof: h2_a_proof,
                b: h2_b,
                b_proof: h2_b_proof,
            },
            v_b_proof,
            o_b_proof,
            o_at,
            o_at_proof,
            v_at,
            v_at_proof,
        },
    ))
}

impl CommittedChainedLookupProof {

    pub fn proof_bytes(&self) -> usize {
        let m = self.multiplicities.len() * 8;
        let roots = 4 * 32;
        let sc = self.sc_a.round_polys.len() * 3 * 16 + self.sc_b.round_polys.len() * 4 * 16;
        let scalars = 8 * 16; // h0/h1 at ptA+ptB, v_b, o_b, o_at, v_at
        let opens = self.h0_a_proof.proof_bytes()
            + self.h1_a_proof.proof_bytes()
            + self.h0_b_proof.proof_bytes()
            + self.h1_b_proof.proof_bytes()
            + self.v_b_proof.proof_bytes()
            + self.o_b_proof.proof_bytes()
            + self.o_at_proof.proof_bytes()
            + self.v_at_proof.proof_bytes();
        m + roots + sc + scalars + opens
    }
}

/// Verifier for [`prove_lookup_chained_committed_ext`].
///
/// **Does NOT bind the table**: use [`verify_lookup_chained_committed_spec_ext`]
/// unless the table is bound by other means. Same split, and the same reason, as
/// `stark::attn::ext::verify_lookup_chained_ext` vs `..._spec_ext`: a prover-supplied
/// table with `outputs ≡ 42` passes every check here, because the argument proves
/// consistency WITH the table, not that the table is the map it claims to be.
pub fn verify_lookup_chained_committed_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    transcript: &mut Transcript,
    proof: &CommittedChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if table.inputs.is_empty() || table.inputs.len() != table.outputs.len() {
        return None;
    }
    if proof.multiplicities.len() != table.inputs.len() {
        return None;
    }
    if out_claim.point.len() != n_vars {
        return None;
    }

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.v_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.o_comm, transcript);

    absorb_public_pairs(transcript, table, &proof.multiplicities);
    let lambda = pair_fold_lambda(transcript);
    let alpha = challenge_goldilocks2(transcript);
    let t = folded_table(table, lambda);
    let s = rhs_sum_ext(alpha, &t, &proof.multiplicities)?;

    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h2.comm, transcript);

    // A must discharge to the VERIFIER-COMPUTED S (never a prover value).
    let (pt_a, h_a) = verify_ext(s, n_vars, &proof.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &proof.sc_b, transcript)?;

    // Every opening is checked against its commitment, in the prover's order,
    // BEFORE it is used in any algebraic tie.
    let ok = pcs.verify_ext(&proof.h0_comm, &pt_a, proof.h0_a, &proof.h0_a_proof, n_vars, transcript)
        && pcs.verify_ext(&proof.h1_comm, &pt_a, proof.h1_a, &proof.h1_a_proof, n_vars, transcript);
    #[cfg(feature = "field_k3")]
    let ok = ok && pcs.verify_ext(&proof.h2.comm, &pt_a, proof.h2.a, &proof.h2.a_proof, n_vars, transcript);
    let ok = ok
        && pcs.verify_ext(&proof.h0_comm, &pt_b, proof.h0_b, &proof.h0_b_proof, n_vars, transcript)
        && pcs.verify_ext(&proof.h1_comm, &pt_b, proof.h1_b, &proof.h1_b_proof, n_vars, transcript);
    #[cfg(feature = "field_k3")]
    let ok = ok && pcs.verify_ext(&proof.h2.comm, &pt_b, proof.h2.b, &proof.h2.b_proof, n_vars, transcript);
    let ok = ok
        && pcs.verify_ext(&proof.v_comm, &pt_b, proof.v_b, &proof.v_b_proof, n_vars, transcript)
        && pcs.verify_ext(&proof.o_comm, &pt_b, proof.o_b, &proof.o_b_proof, n_vars, transcript);
    if !ok {
        return None;
    }
    if !pcs.verify_ext(&proof.o_comm, &out_claim.point, proof.o_at, &proof.o_at_proof, n_vars, transcript) {
        return None;
    }

    // A's reduced value is h(ptA) (second operand ≡ 1): tie to the committed helper.
    if ({ let v = proof.h0_a + ext_unit() * proof.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.a; v }) != h_a {
        return None;
    }
    // B's product: eq(τ,ptB)·h(ptB)·(α − w(ptB)), with w(ptB) = v(ptB) + λ·o(ptB)
    // read from the COMMITTED columns.
    let h_b = { let v = proof.h0_b + ext_unit() * proof.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.b; v };
    let w_b = proof.v_b + lambda * proof.o_b;
    if prod_b != eq_point(&tau, &pt_b) * h_b * (alpha - w_b) {
        return None;
    }
    // The incoming out-claim must be the committed `outputs` column at its point.
    if proof.o_at != out_claim.value {
        return None;
    }

    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.v_comm, &rho, proof.v_at, &proof.v_at_proof, n_vars, transcript) {
        return None;
    }
    Some(EvalClaim { point: rho, value: proof.v_at })
}

pub fn verify_lookup_chained_committed_spec_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    spec: crate::stark::attn::ext::TableSpec<'_>,
    transcript: &mut Transcript,
    proof: &CommittedChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if !crate::stark::attn::ext::check_table_spec(table, spec) {
        return None;
    }
    verify_lookup_chained_committed_ext(out_claim, n_vars, table, transcript, proof)
}
