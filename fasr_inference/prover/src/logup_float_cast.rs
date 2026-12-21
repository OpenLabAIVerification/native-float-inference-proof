use crate::dyadic::Dyadic;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcs};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{prove3_ext, prove_ext, verify3_ext, verify_ext, Sumcheck3ExtProof, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use std::any::TypeId;
use std::collections::HashMap;

use zkml_verifier::sound_inference::MIN_PCS_QUERIES as LOOKUP_QUERIES;

use crate::goldilocks::lift;

/// The Fp2 generator `u` (u² = 7); `h(pt) = h0(pt) + u·h1(pt)` recombines the
/// base-split helper column into GF(p²).
#[inline]
fn ext_unit() -> E {
    crate::goldilocks::ext_basis(1)
}

/// eq(z, ·) weights over GF(p²); z[0] is the LSB variable (matches `fold_ext`).
use crate::goldilocks::eq_weights as eq_weights_ext;

/// Value of eq(τ, ·) at an extension point. ONE body for the repo.
use crate::goldilocks::eq_eval as eq_point;

// ---------------------------------------------------------------------------
// The rounding relation: a VERBATIM copy of the private `cast::rescale_rounding_ok`
// (cast.rs). Bit-for-bit identical (pinned by `replica_matches_cast_rs_predicate_exactly`).
// ---------------------------------------------------------------------------

#[inline]
fn shl_fit(m: u64, sh: i32) -> Option<i128> {
    debug_assert!(sh >= 0);
    if m == 0 {
        return Some(0);
    }
    let bits = 64 - m.leading_zeros() as i32;
    if bits + sh > 125 {
        None
    } else {
        Some((m as i128) << sh)
    }
}

/// Exact integer check that `out == round(in · 2^scale_log2)` (round-to-nearest,
/// tie-tolerant) or saturates to `Tout`'s max. Semantically a VERBATIM copy of
/// the private `cast::rescale_rounding_ok`, with the shift arithmetic made
/// magnitude-aware (see [`shl_fit`]): every branch returns the SAME boolean as
/// cast.rs wherever cast.rs's i128 code is defined (does not overflow), and a
/// mathematically-correct boolean (never a panic) on the pathological
/// out-of-stream inputs the table sweep reaches:
///   * saturation side overflow ⇒ input magnitude astronomically exceeds the
///     format max ⇒ `saturates = true` (correct);
///   * threshold-side overflow ⇒ input far below the min ⇒ `saturates = false`;
///   * round-branch operand overflow ⇒ output exponent dwarfs the (bounded,
///     non-saturating) input ⇒ residual ≫ half-ulp ⇒ `false` (correct).
/// Pinned to cast.rs's real verdict on its safe domain by
/// `replica_matches_cast_rs_predicate_exactly`.
pub fn rescale_rounding_ok<Tin: Dyadic, Tout: Dyadic>(inp: Tin, scale_log2: i32, out: Tout) -> bool {
    let (si, mi, ki) = inp.dyadic();
    let (so, mo, ko) = out.dyadic();
    if mi == 0 {
        return mo == 0; // 0 -> 0 only
    }
    let (max_mant, max_k) = Tout::max_dyadic();
    let e_in = ki + scale_log2;

    // Saturation: |mi * 2^e_in| >= max_mant * 2^max_k ?
    let e_c = e_in.min(max_k);
    let saturates = match (shl_fit(mi as u64, e_in - e_c), shl_fit(max_mant as u64, max_k - e_c)) {
        (None, _) => true,      // input side enormous => saturates
        (_, None) => false,     // threshold enormous => input below it
        (Some(l), Some(r)) => l >= r,
    };
    if saturates {
        return mo == max_mant && ko == max_k && so == si;
    }

    // Round-to-nearest: |mi*2^e_in - mo*2^ko| <= half-ulp(out) = 2^(ko-1).
    let e_min = e_in.min(ko - 1);
    let a = match shl_fit(mi as u64, e_in - e_min) {
        Some(v) => if si { -v } else { v },
        None => return false, // non-saturating input can't be this large
    };
    let b = match shl_fit(mo as u64, ko - e_min) {
        Some(v) => if so { -v } else { v },
        None => return false, // output exponent dwarfs input => residual ≫ half-ulp
    };
    let half_ulp = 1i128 << (ko - 1 - e_min); // fits: sh_h = (ko-e_min) - 1 and b fit
    (a - b).abs() <= half_ulp
}

// ---------------------------------------------------------------------------
// Enumerable valid-pair table (base embeddings). Cached per (Tin, Tout,
// scale_log2): the O(|Tin|·|Tout|) predicate sweep runs once per process.
// ---------------------------------------------------------------------------

/// Every `(a.to_field(), b.to_field())` embedding pair with
/// `rescale_rounding_ok(a, scale_log2, b)`. Cached (leaked) per key.
fn valid_pairs<Tin: Dyadic, Tout: Dyadic>(scale_log2: i32) -> &'static Vec<(B, B)> {
    use rayon::prelude::*;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(TypeId, TypeId, i32), &'static Vec<(B, B)>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (TypeId::of::<Tin>(), TypeId::of::<Tout>(), scale_log2);
    if let Some(v) = cache.lock().unwrap().get(&key) {
        return v;
    }
    let in_bits = Tin::table_bits().expect("float cast requires a small enumerable input alphabet");
    let out_bits = Tout::table_bits().expect("float cast requires a small enumerable output alphabet");
    let built: Vec<(B, B)> = (0..1u32 << in_bits)
        .into_par_iter()
        .flat_map_iter(|ab| {
            let a = Tin::from_bits(ab);
            let a_f = a.to_field::<B>();
            (0..1u32 << out_bits).filter_map(move |bb| {
                let b = Tout::from_bits(bb);
                if rescale_rounding_ok(a, scale_log2, b) {
                    Some((a_f, b.to_field::<B>()))
                } else {
                    None
                }
            })
        })
        .collect();
    let leaked: &'static Vec<(B, B)> = Box::leak(Box::new(built));
    cache.lock().unwrap().insert(key, leaked);
    leaked
}

/// The RLC table `T_γ = { a_embed + γ·b_embed }` over the cached base pairs.
fn rlc_table(pairs: &[(B, B)], gamma: E) -> Vec<E> {
    pairs.iter().map(|&(a, b)| lift(a) + gamma * lift(b)).collect()
}

/// Multiplicities of each `table` entry among the `w` values (GF(p²)), or `None`
/// if any witness value is not in the table. Same one body as the base-field
/// `logup::multiplicities`: this was the third copy of the serial-`HashMap`
/// defect.
use zkml_reduction::committed_cast_logup::multiplicities_ext as multiplicities_e;

/// Absorb `scale_log2` + the revealed multiplicities before drawing α.
fn absorb_public(transcript: &mut Transcript, scale_log2: i32, m: &[u64]) {
    transcript.absorb_bytes(&scale_log2.to_le_bytes());
    transcript.absorb_u64s(m);
}

/// S = Σ_j m_j/(α − t_j) from the (verifier-reconstructable) table + multiplicities.
fn rhs_sum(alpha: E, table: &[E], m: &[u64]) -> Option<E> {
    let mut s = E::zero();
    for (&tj, &mj) in table.iter().zip(m) {
        let inv = (alpha - tj).inverse()?; // α = t_j only with negligible prob
        s += lift(B::from(mj)) * inv;
    }
    Some(s)
}

// ---------------------------------------------------------------------------
// Proof + prove/verify.
// ---------------------------------------------------------------------------

/// A fully committed floating-ulp cast argument. Nothing is trusted to the
/// caller: the in/out embedding columns and the helper column are Ligero-committed
/// and every opening is checked against the commitment.
pub struct FloatCastLookupProof {
    // Committed embedding columns (base) + helper (base-split).
    pub in_comm: LigeroCommitment,
    pub out_comm: LigeroCommitment,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    // Revealed (small) multiplicities over the deduped valid-pair table.
    pub multiplicities: Vec<u64>,
    // LogUp sum-checks.
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    // Chain openings at the out-claim point.
    pub in_cp: E,
    pub out_cp: E,
    pub in_cp_proof: LigeroProofExt,
    pub out_cp_proof: LigeroProofExt,
    // Helper openings at sum-check A's point.
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    // Helper + embedding openings at sum-check B's point (w reconstructed there).
    pub h0_b: E,
    pub h1_b: E,
    pub in_b: E,
    pub out_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub in_b_proof: LigeroProofExt,
    pub out_b_proof: LigeroProofExt,
}

/// Prove the floating fp8/bf16 cast `out = round(inp · 2^scale_log2)` via a
/// committed lookup (no per-entry reveal). Consumes `out_claim` (about the output
/// MLE), returns the in-claim (about the input MLE) at the transcript-squeezed
/// point `ρ`. `inp.len()` must be a power of two. `None` if the witness is not a
/// correct rounding (structurally unprovable): the honest prover always succeeds.
///
/// Why `ρ` and not `out_claim.point`: the input column is COMMITTED here, so the
/// in-claim would be binding at either point. But the reveal-based sibling
/// (`cast::prove_rescale_chained_ext`) MUST emit at a post-reveal point (see
/// `cast`'s module doc), and `ZKML_LOGUP_CAST` swaps the two discharges under one
/// chain. Squeezing here too keeps that swap shape-preserving: exactly one
/// transcript-derived in-claim per cast, whichever discharge ran.
pub fn prove_float_cast_lookup<Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    out_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, FloatCastLookupProof)> {
    let n = inp.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, inp.len(), "witness length must be a power of two");
    assert_eq!(out.len(), inp.len(), "in/out length mismatch");
    assert_eq!(out_claim.point.len(), n, "out claim arity mismatch");

    let in_field: Vec<B> = inp.iter().map(|v| v.to_field::<B>()).collect();
    let out_field: Vec<B> = out.iter().map(|v| v.to_field::<B>()).collect();

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit the two embedding columns up front (fixed before any challenge).
    let (in_prover, in_comm) = MultilinearPcs::<B>::commit(&pcs, &in_field, n);
    let (out_prover, out_comm) = MultilinearPcs::<B>::commit(&pcs, &out_field, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &in_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &out_comm, transcript);

    // Chain openings: the OUTPUT at the incoming claim's point (ties it), then
    // the INPUT at the squeezed point ρ (emits the in-claim).
    let (out_cp, out_cp_proof) = pcs.open_ext(&out_prover, &out_claim.point, transcript);
    debug_assert_eq!(out_cp, out_claim.value, "out-claim must equal committed out MLE at its point");
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n);
    let (in_cp, in_cp_proof) = pcs.open_ext(&in_prover, &rho, transcript);

    // γ binds the committed columns (drawn after their commitments + chain opens).
    let gamma = challenge_goldilocks2(transcript);
    let pairs = valid_pairs::<Tin, Tout>(scale_log2);
    let table = rlc_table(pairs, gamma);

    // Combined witness w_i = in_field_i + γ·out_field_i and its multiplicities.
    let w: Vec<E> = in_field.iter().zip(&out_field).map(|(&a, &b)| lift(a) + gamma * lift(b)).collect();
    let m = multiplicities_e(&w, &table)?;

    absorb_public(transcript, scale_log2, &m);
    let alpha = challenge_goldilocks2(transcript);

    // Helper h_i = 1/(α − w_i) and public RHS grand sum S.
    let h: Vec<E> = w.iter().map(|&wi| (alpha - wi).inverse().expect("α ≠ w_i whp")).collect();
    let s = rhs_sum(alpha, &table, &m)?;

    // Commit h as its two base components (depends on α → committed only now).
    let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
    let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
    let (h0_prover, h0_comm) = MultilinearPcs::<B>::commit(&pcs, &h0, n);
    let (h1_prover, h1_comm) = MultilinearPcs::<B>::commit(&pcs, &h1, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        MultilinearPcs::<B>::commit(&pcs, &h2, n)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h2_comm, transcript);

    // Sum-check A: Σ_x h(x) = S.
    let ones = vec![E::one(); inp.len()];
    let (sum_a, sc_a, pt_a, _h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    // Sum-check B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - wi).collect();
    let (sum_b, sc_b, pt_b, _eq_b, _h_b, _g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    // Discharge the reduced claims: helper at pt_a; helper + embeddings at pt_b.
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (in_b, in_b_proof) = pcs.open_ext(&in_prover, &pt_b, transcript);
    let (out_b, out_b_proof) = pcs.open_ext(&out_prover, &pt_b, transcript);

    let in_claim = EvalClaim { point: rho, value: in_cp };
    Some((
        in_claim,
        FloatCastLookupProof {
            in_comm,
            out_comm,
            h0_comm,
            h1_comm,
            multiplicities: m,
            sc_a,
            sc_b,
            in_cp,
            out_cp,
            in_cp_proof,
            out_cp_proof,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            in_b,
            out_b,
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
            in_b_proof,
            out_b_proof,
        },
    ))
}

/// Verify a [`FloatCastLookupProof`]. `n_vars` = log2 length; `scale_log2` is the
/// public pow2 scale. Returns the reduced in-claim (the input MLE at the
/// transcript-squeezed point ρ: see [`prove_float_cast_lookup`]) iff sound, else
/// `None`.
pub fn verify_float_cast_lookup<Tin: Dyadic, Tout: Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    proof: &FloatCastLookupProof,
) -> Option<EvalClaim<E>> {
    if out_claim.point.len() != n_vars {
        return None;
    }
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.in_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.out_comm, transcript);

    // Chain openings (mirror of the prover): output at the incoming claim's
    // point, then input at the squeezed point ρ.
    if !pcs.verify_ext(&proof.out_comm, &out_claim.point, proof.out_cp, &proof.out_cp_proof, n_vars, transcript) {
        return None;
    }
    // Downstream tie: the committed output MLE at the out-claim point IS the claim.
    if proof.out_cp != out_claim.value {
        return None;
    }
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.in_comm, &rho, proof.in_cp, &proof.in_cp_proof, n_vars, transcript) {
        return None;
    }

    let gamma = challenge_goldilocks2(transcript);
    let pairs = valid_pairs::<Tin, Tout>(scale_log2);
    let table = rlc_table(pairs, gamma);
    if proof.multiplicities.len() != table.len() {
        return None;
    }

    absorb_public(transcript, scale_log2, &proof.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, &table, &proof.multiplicities)?;

    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h2.comm, transcript);

    // Sum-check A must discharge to the verifier-computed S; its value is h(ptA).
    let (pt_a, h_a) = verify_ext(s, n_vars, &proof.sc_a, transcript)?;
    // Sum-check B: well-formedness, claimed sum fixed to 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &proof.sc_b, transcript)?;

    // Verify the PCS openings (same order the prover emitted).
    if !pcs.verify_ext(&proof.h0_comm, &pt_a, proof.h0_a, &proof.h0_a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_a, proof.h1_a, &proof.h1_a_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_a, proof.h2.a, &proof.h2.a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.h0_comm, &pt_b, proof.h0_b, &proof.h0_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_b, proof.h1_b, &proof.h1_b_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_b, proof.h2.b, &proof.h2.b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.in_comm, &pt_b, proof.in_b, &proof.in_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.out_comm, &pt_b, proof.out_b, &proof.out_b_proof, n_vars, transcript) {
        return None;
    }

    // Tie sum-check A's reduced value to the committed helper opening at ptA.
    if ({ let v = proof.h0_a + ext_unit() * proof.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.a; v }) != h_a {
        return None;
    }
    // Tie sum-check B's product to the committed helper + reconstructed witness.
    // w(pt_b) = in_field(pt_b) + γ·out_field(pt_b) by MLE linearity.
    let w_at_b = proof.in_b + gamma * proof.out_b;
    let h_b = { let v = proof.h0_b + ext_unit() * proof.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.b; v };
    let eq_b = eq_point(&tau, &pt_b);
    if prod_b != eq_b * h_b * (alpha - w_at_b) {
        return None;
    }

    Some(EvalClaim { point: rho, value: proof.in_cp })
}
