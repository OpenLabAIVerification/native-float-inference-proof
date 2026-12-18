use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{
    LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsProve, LigeroProverState, MultilinearPcs,
};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{
    eval_base_at_ext, prove3_ext, prove_ext, verify3_ext, verify_ext, Sumcheck3ExtProof,
    SumcheckExtProof,
};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use rayon::prelude::*;
use std::collections::HashMap;

pub use zkml_reduction::committed_cast_logup::{
    absorb_logup_public, absorb_logup_public_ext, batch_inverse, eq_weights_ext, ext_unit,
    multiplicities, multiplicities_ext, rhs_sum, rhs_sum_ext, set_batch_inverse,
    verify_logup_virtual, verify_logup_virtual_ext, LogupInstVirtual,
};

/// Ligero query count: the lean cast's (241).
const QUERIES: usize = zkml_reduction::committed_cast_lean::QUERIES;

/// fp8 e4m3 alphabet facts, re-derived here from `Fp8` rather than hardcoded
/// where it matters. `Fp8::max_dyadic() == (15, 5)`.
const K_MAX: i32 = 5;
const MANT_MAX: u64 = 15;
/// `Fp8 { sign: false, exp: 15, mantissa: 7 }.to_bits()`.
const SAT_POS: u64 = 127;
/// `Fp8 { sign: true,  exp: 15, mantissa: 7 }.to_bits()`.
const SAT_NEG: u64 = 255;
/// `scale::MANTISSA_BITS`: the reveal path's `magnitude_in_budget` cap.
const MAG_BITS: u32 = crate::scale::MANTISSA_BITS as u32;

/// Limb widths for the 62-bit magnitude range check (`mag`, `Aov`).
const MAG_LIMBS: [u32; 4] = [16, 16, 16, 14];

#[inline]
fn ccast_trace(#[allow(unused)] line: u32) {
    #[cfg(test)]
    if std::env::var_os("CCAST_TRACE").is_some() {
        eprintln!("committed_cast verify: refused at line {line}");
    }
}

use crate::goldilocks::lift;

/// Signed embedding of an `i128` into the base field.
#[inline]
fn embed_i128(v: i128) -> B {
    if v >= 0 {
        B::from(v as u64)
    } else {
        -B::from((-v) as u64)
    }
}

/// Value of eq(τ, ·) at an extension point. ONE body for the repo.
///
/// NOTE: this module's `eq_weights_ext` was the "BIG-ENDIAN" copy TCB_SPLIT_MAP
/// §10.6.2 refused to merge. It was little-endian all along and is now
/// `goldilocks::eq_weights` (#109 P1, gated positionally). `eq_point` is a
/// different function and carries no endianness: it contracts both operands
/// symmetrically.
use crate::goldilocks::eq_eval as eq_point;

// ---------------------------------------------------------------------------
// Public parameters (design §3.1). Everything here is a function of `frac_bits`
// and the FORMAT alone, so the verifier rebuilds all of it. Nothing is read
// from the proof.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastParams {
    pub frac_bits: u32,
}

impl CastParams {
    /// Supported domain, design §3.1. `f >= 10` makes `e_min = -f` for every
    /// alphabet row (`k - 1 >= -10`), so the wide integer needs no prescale;
    /// `f <= 58` keeps `rounding_ok`'s saturation branch reachable (its guard is
    /// `sat_shift = k_max + f < 64`). Outside this the argument refuses rather
    /// than guessing.
    pub fn supported(&self) -> bool {
        self.frac_bits >= 10 && self.frac_bits <= 58
    }
    /// `HB = 2^(f + k_max - 1)`: the CONSTANT residual bound after the
    /// exponent-keyed normalisation.
    pub fn hb(&self) -> u128 {
        1u128 << (self.frac_bits as i32 + K_MAX - 1)
    }
    /// `T = max_mant * 2^(f + k_max)`: the saturation threshold, exactly
    /// `rounding_ok`'s `max_mant << sat_shift`.
    pub fn t(&self) -> u128 {
        (MANT_MAX as u128) << (self.frac_bits as i32 + K_MAX)
    }
    /// Bit width of the shifted residual slack `U`, `V` in `[0, 2*HB]`.
    fn u_bits(&self) -> u32 {
        self.frac_bits + K_MAX as u32 + 1
    }
    fn u_limbs(&self) -> Vec<u32> {
        let total = self.u_bits();
        let mut out = Vec::new();
        let mut left = total;
        while left > 0 {
            let w = left.min(16);
            out.push(w);
            left -= w;
        }
        out
    }
}

/// One row of the fp8 alphabet table: the packed code and the three quantities
/// the argument needs keyed on it.
#[derive(Clone, Copy, Debug)]
struct AlphaRow {
    code: u64,
    /// signed mantissa integer, embedded
    o: B,
    /// `2^(f + k)`
    p: B,
    /// `2^(k_max - k)`
    q: B,
}

/// The 256-row alphabet table, rebuilt from `Fp8::from_bits` + `Dyadic::dyadic`.
/// Every one of the 256 packed bytes is canonical (`from_bits` masks exp to 4
/// bits and mantissa to 3), so the table IS the alphabet and design AC-2 ,
/// "no off-grid target": is structural rather than a runtime check.
fn alphabet(params: &CastParams) -> Vec<AlphaRow> {
    use crate::dyadic::Dyadic;
    (0u64..256)
        .map(|c| {
            let v = <Fp8 as Dyadic>::from_bits(c as u32);
            debug_assert!(v.is_canonical(), "from_bits must yield canonical fp8");
            let (s, mant, k) = v.dyadic();
            let o_int = if s { -(mant as i128) } else { mant as i128 };
            AlphaRow {
                code: c,
                o: embed_i128(o_int),
                p: B::from(1u64 << (params.frac_bits as i32 + k) as u32),
                q: B::from(1u64 << (K_MAX - k) as u32),
            }
        })
        .collect()
}

fn folded_alphabet(rows: &[AlphaRow], lambda: B) -> Vec<B> {
    let l2 = lambda * lambda;
    let l3 = l2 * lambda;
    rows.iter()
        .map(|r| B::from(r.code) + lambda * r.o + l2 * r.p + l3 * r.q)
        .collect()
}

/// The unsigned range table `[0, 2^bits)`.
fn range_table(bits: u32) -> Vec<B> {
    (0u64..(1u64 << bits)).map(B::from).collect()
}

pub struct LogupInst {
    pub multiplicities: Vec<u64>,
    pub w_comm: LigeroCommitment,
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
    pub w_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub w_b_proof: LigeroProofExt,
}

fn commit_col(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, evals, n_vars)
}

/// Prove `{w_i} ⊆ table` for a VIRTUAL `w`. Returns the instance and sum-check
/// B's reduced point.
pub fn prove_logup_virtual(
    w: &[B],
    table: &[B],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<(LogupInstVirtual, Vec<E>)> {
    let n = w.len().trailing_zeros() as usize;
    if 1usize << n != w.len() {
        return None;
    }
    let m = {
        let _g = crate::profile::scope("ccl.logup.mult");
        multiplicities(w, table)?
    };
    {
        let _g = crate::profile::scope("ccl.logup.absorb");
        absorb_logup_public(transcript, table, &m);
    }
    let alpha = challenge_goldilocks2(transcript);

    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let h: Vec<E> = {
        let _g = crate::profile::scope("ccl.logup.inv");
        batch_inverse(&g).expect("alpha != w_i whp")
    };
    let s = rhs_sum(alpha, table, &m)?;

    let (h0_prover, h0_comm, h1_prover, h1_comm) = {
        let _g = crate::profile::scope("ccl.logup.helper_commit");
        let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
        let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
        let (h0p, h0c) = commit_col(pcs, &h0, n);
        let (h1p, h1c) = commit_col(pcs, &h1, n);
        (h0p, h0c, h1p, h1c)
    };
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        commit_col(pcs, &h2, n)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, transcript);

    let (sum_a, sc_a, pt_a, _h_a, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_a");
        let ones = vec![E::one(); w.len()];
        prove_ext(&h, &ones, transcript)
    };
    debug_assert!(
        zkml_reduction::committed_cast_logup::forging() || sum_a == s,
        "grand sum must equal the public RHS"
    );

    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let (sum_b, sc_b, pt_b, _, _, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_b");
        let eq = eq_weights_ext(&tau);
        prove3_ext(&eq, &h, &g, transcript)
    };
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let _go = crate::profile::scope("ccl.logup.open");
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    drop(_go);

    Some((
        LogupInstVirtual {
            multiplicities: m,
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
        },
        pt_b,
    ))
}

/// [`prove_logup_virtual`] over a **GF(p²)-valued** witness and table: the fold
/// challenge lives in the extension, so a tuple fold `a + λ·b` is a
/// Schwartz–Zippel argument over `p²` instead of `p`.
///
/// Read `zkml_reduction::committed_cast_logup`'s block comment above
/// [`verify_logup_virtual_ext`] for the bound this buys (2^-39 → 2^-103 at
/// `committed_wide_exp`'s `2^25`-row pair table) and for why the bad-λ set does
/// not grow. The bodies are the same argument: `h = 1/(α − w)` was already
/// ext-valued in the base form, so only `w`, `table`, the multiplicity probe and
/// the public absorb change type.
pub fn prove_logup_virtual_ext(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<(LogupInstVirtual, Vec<E>)> {
    prove_logup_virtual_ext_hiding(w, table, pcs, transcript, false)
}

/// [`prove_logup_virtual_ext`] with the helper columns' HIDING CLASS stated by
/// the caller: the mirror of
/// `zkml_reduction::committed_cast_logup::verify_logup_virtual_ext_hiding`.
/// `hide` false is [`prove_logup_virtual_ext`] byte for byte; true commits
/// `h0`/`h1` zero-extended by `helper_pad_vars` with the `K·T` pad, and each
/// of their two openings carries a mask row (`k = 2 ≤ K_MAX_OPENINGS`).
pub fn prove_logup_virtual_ext_hiding(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    hide: bool,
) -> Option<(LogupInstVirtual, Vec<E>)> {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A2c,
        "H37:a2c.logup",
        transcript,
        crate::gpu1to1::a2c::hook_logup_ext(w, table, pcs, transcript, hide)
    ) {
        return r;
    }
    use zkml_reduction::committed_cast_logup::{helper_pad_vars, zero_extended};
    let n = w.len().trailing_zeros() as usize;
    if 1usize << n != w.len() {
        return None;
    }
    let m = {
        let _g = crate::profile::scope("ccl.logup.mult");
        multiplicities_ext(w, table)?
    };
    {
        let _g = crate::profile::scope("ccl.logup.absorb");
        absorb_logup_public_ext(transcript, table, &m);
    }
    let alpha = challenge_goldilocks2(transcript);

    let g: Vec<E> = w.iter().map(|&wi| alpha - wi).collect();
    let h: Vec<E> = {
        let _g = crate::profile::scope("ccl.logup.inv");
        batch_inverse(&g).expect("alpha != w_i whp")
    };
    let s = rhs_sum_ext(alpha, table, &m)?;

    let e = helper_pad_vars(n, pcs.queries, hide);
    let (h0_prover, h0_comm, h1_prover, h1_comm) = {
        let _g = crate::profile::scope("ccl.logup.helper_commit");
        let nv = n + e;
        let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
        let col = |c: fn(&E) -> B| {
            let mut m: Vec<B> = h.iter().map(c).collect();
            m.resize(1usize << nv, B::zero());
            MultilinearPcs::<B>::commit_owned_with_pad(pcs, m, nv, Some(pad))
        };
        let (h0p, h0c) = col(|e| e.c0);
        let (h1p, h1c) = col(|e| e.c1);
        (h0p, h0c, h1p, h1c)
    };
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let nv = n + e;
        let mut m: Vec<B> = h.iter().map(|x| x.c2).collect();
        m.resize(1usize << nv, B::zero());
        let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
        MultilinearPcs::<B>::commit_owned_with_pad(pcs, m, nv, Some(pad))
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, transcript);

    let (sum_a, sc_a, pt_a, _h_a, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_a");
        let ones = vec![E::one(); w.len()];
        prove_ext(&h, &ones, transcript)
    };
    debug_assert!(
        zkml_reduction::committed_cast_logup::forging() || sum_a == s,
        "grand sum must equal the public RHS"
    );

    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let (sum_b, sc_b, pt_b, _, _, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_b");
        let eq = eq_weights_ext(&tau);
        prove3_ext(&eq, &h, &g, transcript)
    };
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let _go = crate::profile::scope("ccl.logup.open");
    let (xa, xb) = (zero_extended(&pt_a, e), zero_extended(&pt_b, e));
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &xa, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &xa, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &xa, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &xb, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &xb, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &xb, transcript);
    drop(_go);

    Some((
        LogupInstVirtual {
            multiplicities: m,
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
        },
        pt_b,
    ))
}

/// Prove `{w_i} subset table`. The witness commitment must ALREADY be absorbed.
/// Returns the instance and sum-check B's reduced point, at which the caller can
/// open other committed columns to tie them to `w`.
fn prove_logup(
    w: &[B],
    w_prover: &LigeroProverState<B>,
    w_comm: LigeroCommitment,
    table: &[B],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<(LogupInst, Vec<E>)> {
    let n = w.len().trailing_zeros() as usize;
    let m = multiplicities(w, table)?;
    absorb_logup_public(transcript, table, &m);
    let alpha = challenge_goldilocks2(transcript);

    let h: Vec<E> = {
        let _g = crate::profile::scope("ccl.logup.inv");
        let dens: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
        batch_inverse(&dens).expect("alpha != w_i whp")
    };
    let s = rhs_sum(alpha, table, &m)?;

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

    let ones = vec![E::one(); w.len()];
    let (sum_a, sc_a, pt_a, _h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let (sum_b, sc_b, pt_b, _, _, _) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (w_b, w_b_proof) = pcs.open_ext(w_prover, &pt_b, transcript);

    Some((
        LogupInst {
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
        },
        pt_b,
    ))
}

/// Verifier mirror. Returns sum-check B's point on success.
fn verify_logup(
    table: &[B],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInst,
) -> Option<Vec<E>> {
    if inst.multiplicities.len() != table.len() {
        return None;
    }
    absorb_logup_public(transcript, table, &inst.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, table, &inst.multiplicities)?;
    MultilinearPcs::<B>::absorb_commitment(pcs, &inst.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &inst.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &inst.h2.comm, transcript);

    let (pt_a, h_a) = verify_ext(s, n_vars, &inst.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &inst.sc_b, transcript)?;

    if !pcs.verify_ext(&inst.h0_comm, &pt_a, inst.h0_a, &inst.h0_a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_a, inst.h1_a, &inst.h1_a_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_a, inst.h2.a, &inst.h2.a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h0_comm, &pt_b, inst.h0_b, &inst.h0_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_b, inst.h1_b, &inst.h1_b_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_b, inst.h2.b, &inst.h2.b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.w_comm, &pt_b, inst.w_b, &inst.w_b_proof, n_vars, transcript) {
        return None;
    }
    if ({ let v = inst.h0_a + ext_unit() * inst.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * inst.h2.a; v }) != h_a {
        return None;
    }
    let h_b = { let v = inst.h0_b + ext_unit() * inst.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * inst.h2.b; v };
    if prod_b != eq_point(&tau, &pt_b) * h_b * (alpha - inst.w_b) {
        return None;
    }
    Some(pt_b)
}

// ---------------------------------------------------------------------------
// The committed cast proof.
// ---------------------------------------------------------------------------

/// The 13 "wide" committed columns, in the fixed order both sides use for
/// commitment absorption and for openings. Limb columns follow separately.
const NCOL: usize = 13;
/// The wide value as a SIGNED INTEGER at `frac_bits` (`+/- mag`), not as the
/// field element `mag * 2^-f`. Every constraint below is an integer identity, so
/// the integer is what must be committed; the `2^-f` is reapplied once, at the
/// claim boundary, exactly as `logup::prove_cast_via_logup_fixed` does.
const C_W: usize = 0;
const C_MAG: usize = 1;
const C_SGN: usize = 2;
const C_CODE: usize = 3;
const C_O: usize = 4;
const C_P: usize = 5;
const C_Q: usize = 6;
const C_B: usize = 7;
const C_OP: usize = 8;
const C_RP: usize = 9;
const C_U: usize = 10;
const C_V: usize = 11;
const C_AOV: usize = 12;

pub struct CommittedCastProof {
    /// Commitments to the 13 wide columns, in index order.
    pub col_comms: Vec<LigeroCommitment>,
    /// Commitments to the limb columns: `mag` (4), `Aov` (4), `U` (|u_limbs|),
    /// `V` (|u_limbs|), concatenated in that order.
    pub limb_comms: Vec<LigeroCommitment>,
    /// L1: the alphabet lookup.
    pub alpha_lookup: LogupInst,
    /// L2: one batched instance per range table (2^16, 2^14, and the U/V top).
    pub range_lookups: Vec<LogupInst>,
    /// The batched pointwise zero-check (design §3.5, P1-P7).
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    /// Openings of every wide column at the zero-check's reduced point.
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// Openings of every wide column at `tau` (the zero-check's eq point) ,
    /// these carry the `c_j(tau)` side of the identity and the linear ties.
    pub open_tau: Vec<E>,
    pub open_tau_proof: Vec<LigeroProofExt>,
    /// Openings of every LIMB column at `tau` (linear recomposition ties).
    pub open_tau_limb: Vec<E>,
    pub open_tau_limb_proof: Vec<LigeroProofExt>,
    /// Openings of `code`,`o`,`p`,`q` at the alphabet lookup's `pt_b` (the tie
    /// that binds the folded column to the four it was folded from).
    pub open_fold_tie: [E; 4],
    pub open_fold_tie_proof: Vec<LigeroProofExt>,
    /// Openings of the limb columns at each range lookup's `pt_b`.
    pub open_range_tie: Vec<Vec<E>>,
    pub open_range_tie_proof: Vec<Vec<LigeroProofExt>>,
    /// The output claim ties: `code` opened at each incoming out-claim's point.
    pub o_at: Vec<E>,
    pub o_at_proof: Vec<LigeroProofExt>,
    /// The emitted in-claim: `w` opened at the post-argument point rho.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
}

#[cfg(test)]
thread_local! {
    pub(crate) static MUT_DROP_RANGE_BITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(crate) static MUT_DROP_CONSTRAINT: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
    pub(crate) static MUT_SKIP_FOLD_TIE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static MUT_SKIP_RECOMPOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static MUT_SKIP_UV_SUM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Make the PROVER commit a folded-alphabet column that is a legal table row
    /// but is NOT the fold of the committed `(code, o, p, q)`. Without this hook
    /// the fold column is derived from those columns and is consistent by
    /// construction, so the tie has nothing to catch and its mutation is
    /// vacuously green. This is the forger the tie exists for.
    pub(crate) static MUT_FOLD_OVERRIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
fn mut_drop_range_bits() -> u32 {
    #[cfg(test)]
    { MUT_DROP_RANGE_BITS.with(|c| c.get()) }
    #[cfg(not(test))]
    { 0 }
}

#[inline]
fn mut_drop_constraint() -> i32 {
    #[cfg(test)]
    { MUT_DROP_CONSTRAINT.with(|c| c.get()) }
    #[cfg(not(test))]
    { -1 }
}

#[inline]
fn mut_flag(#[allow(unused)] which: u8) -> bool {
    #[cfg(test)]
    {
        match which {
            0 => MUT_SKIP_FOLD_TIE.with(|c| c.get()),
            1 => MUT_SKIP_RECOMPOSE.with(|c| c.get()),
            _ => MUT_SKIP_UV_SUM.with(|c| c.get()),
        }
    }
    #[cfg(not(test))]
    { false }
}

/// Which limb column feeds which range table. Index into `params`-derived
/// table list; see `range_groups`.
fn range_groups(params: &CastParams) -> Vec<(u32, Vec<usize>)> {
    // Limb column layout: mag[0..4], Aov[0..4], U[0..L], V[0..L].
    let ul = params.u_limbs();
    let l = ul.len();
    let mut by_bits: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut push = |bits: u32, idx: usize, by: &mut Vec<(u32, Vec<usize>)>| {
        if let Some(e) = by.iter_mut().find(|(b, _)| *b == bits) {
            e.1.push(idx);
        } else {
            by.push((bits, vec![idx]));
        }
    };
    for (j, &b) in MAG_LIMBS.iter().enumerate() {
        push(b, j, &mut by_bits);
    }
    for (j, &b) in MAG_LIMBS.iter().enumerate() {
        push(b, 4 + j, &mut by_bits);
    }
    for (j, &b) in ul.iter().enumerate() {
        push(b, 8 + j, &mut by_bits);
    }
    for (j, &b) in ul.iter().enumerate() {
        push(b, 8 + l + j, &mut by_bits);
    }
    let drop = mut_drop_range_bits();
    if drop != 0 {
        by_bits.retain(|(b, _)| *b != drop);
    }
    by_bits
}

/// Split `v` into limbs of the given widths (LSB first).
fn split_limbs(v: u128, widths: &[u32]) -> Vec<u64> {
    let mut out = Vec::with_capacity(widths.len());
    let mut rest = v;
    for &w in widths {
        out.push((rest & ((1u128 << w) - 1)) as u64);
        rest >>= w;
    }
    out
}

/// The witness the prover assembles. Public so the forgery corpus can build a
/// LYING witness and run the real prover on it (an honest builder cannot
/// produce one, and asserting about a forgery is not the same as executing it).
pub struct CastWitness {
    pub cols: Vec<Vec<B>>,
    pub limbs: Vec<Vec<B>>,
}

/// Build the honest witness for `wide -> out`. Returns `None` if the wide values
/// are not exact dyadics at `frac_bits`, if a magnitude leaves the 62-bit budget,
/// or if any element's `(wide, out)` pair is not a legal rounding: i.e. exactly
/// where an honest prover cannot proceed.
pub fn build_witness(
    wide: &[B],
    out: &[Fp8],
    params: &CastParams,
) -> Option<CastWitness> {
    use crate::dyadic::Dyadic;
    if !params.supported() {
        return None;
    }
    let n = wide.len();
    let f = params.frac_bits;
    let hb = params.hb();
    let t = params.t();
    let ul = params.u_limbs();
    let mut cols = vec![Vec::with_capacity(n); NCOL];
    let mut limbs = vec![Vec::with_capacity(n); 8 + 2 * ul.len()];

    for (&wv, &ov) in wide.iter().zip(out) {
        let (sgn, mag) = crate::wide::decompose_exact_dyadic::<B>(wv, f, 64)?;
        if mag >= (1u64 << MAG_BITS) {
            return None; // magnitude_in_budget (AC-1)
        }
        let (os, omant, k) = ov.dyadic();
        if !ov.is_canonical() {
            return None;
        }
        let w_int: i128 = if sgn { -(mag as i128) } else { mag as i128 };
        let o_int: i128 = if os { -(omant as i128) } else { omant as i128 };
        let p_int: i128 = 1i128 << (f as i32 + k);
        let q_int: i128 = 1i128 << (K_MAX - k);
        let op_int = o_int * p_int;
        let r_int = w_int - op_int;
        let rp_int = r_int * q_int;

        // The saturation selector. Design §3.4: b = 1 exactly when the
        // reference's saturation branch fires. `f <= 58` guarantees the branch
        // is reachable, so no `sat_shift >= 64` case here (AC-9 is a domain
        // restriction, not a runtime branch).
        let saturates = (mag as u128) >= t;
        let b_int: i128 = if saturates { 1 } else { 0 };

        // U = HB - (1-b)*rp,  V = 2*HB - U. Both must land in [0, 2*HB].
        let u_int: i128 = if saturates { hb as i128 } else { hb as i128 - rp_int };
        let v_int: i128 = 2 * (hb as i128) - u_int;
        if u_int < 0 || v_int < 0 {
            return None; // residual out of bound: not a legal rounding (AC-3)
        }
        let aov_int: i128 = if saturates { mag as i128 - t as i128 } else { 0 };
        if aov_int < 0 {
            return None;
        }

        cols[C_W].push(embed_i128(w_int));
        cols[C_MAG].push(B::from(mag));
        cols[C_SGN].push(B::from(sgn as u64));
        cols[C_CODE].push(B::from(<Fp8 as Dyadic>::to_bits(ov) as u64));
        cols[C_O].push(embed_i128(o_int));
        cols[C_P].push(embed_i128(p_int));
        cols[C_Q].push(embed_i128(q_int));
        cols[C_B].push(B::from(b_int as u64));
        cols[C_OP].push(embed_i128(op_int));
        cols[C_RP].push(embed_i128(rp_int));
        cols[C_U].push(embed_i128(u_int));
        cols[C_V].push(embed_i128(v_int));
        cols[C_AOV].push(embed_i128(aov_int));

        for (j, l) in split_limbs(mag as u128, &MAG_LIMBS).into_iter().enumerate() {
            limbs[j].push(B::from(l));
        }
        for (j, l) in split_limbs(aov_int as u128, &MAG_LIMBS).into_iter().enumerate() {
            limbs[4 + j].push(B::from(l));
        }
        for (j, l) in split_limbs(u_int as u128, &ul).into_iter().enumerate() {
            limbs[8 + j].push(B::from(l));
        }
        for (j, l) in split_limbs(v_int as u128, &ul).into_iter().enumerate() {
            limbs[8 + ul.len() + j].push(B::from(l));
        }
    }
    Some(CastWitness { cols, limbs })
}

// ---------------------------------------------------------------------------
// The batched pointwise zero-check (design §3.5, P1-P7).
//
// Eight products `f_j * g_j = c_j`, stacked along three extra sum-check
// variables so ONE degree-3 sum-check certifies all of them:
//
//   sum_{j,x} gamma^j * eq(tau,x) * F(j,x) * G(j,x)  =  sum_j gamma^j * c_j(tau)
//
// The weight column folds `gamma^j` into `eq`, so the verifier can evaluate it
// at the reduced point in closed form. `F` and `G` are stacked from AFFINE
// combinations of committed columns, so the verifier reconstructs them from the
// 13 openings at the reduced point's low half. `c_j(tau)` likewise comes from
// the 13 openings at `tau`.
// ---------------------------------------------------------------------------

const NPROD: usize = 8;
const LOG_NPROD: usize = 3;

/// Affine combination of committed wide columns plus a constant, as
/// `(coeffs over the 13 columns, constant)`.
type Affine = (Vec<(usize, i128)>, i128);

/// The eight `(f_j, g_j, c_j)` triples. Constants that depend on `params` are
/// resolved here so prover and verifier build the identical system.
fn constraint_system(params: &CastParams) -> Vec<(Affine, Affine, Affine)> {
    let mut sys = constraint_system_full(params);
    let drop = mut_drop_constraint();
    if drop >= 0 && (drop as usize) < sys.len() {
        // Replace with the trivially-true 0*0 = 0 so the ARITY (and therefore
        // the stacked sum-check's shape and the transcript) is unchanged.
        sys[drop as usize] = ((vec![], 0), (vec![], 0), (vec![], 0));
    }
    sys
}

fn constraint_system_full(params: &CastParams) -> Vec<(Affine, Affine, Affine)> {
    let t = params.t() as i128;
    let hb = params.hb() as i128;
    vec![
        // P1  sgn * sgn = sgn
        ((vec![(C_SGN, 1)], 0), (vec![(C_SGN, 1)], 0), (vec![(C_SGN, 1)], 0)),
        // P2  b * b = b
        ((vec![(C_B, 1)], 0), (vec![(C_B, 1)], 0), (vec![(C_B, 1)], 0)),
        // P3  mag * (1 - 2*sgn) = w
        ((vec![(C_MAG, 1)], 0), (vec![(C_SGN, -2)], 1), (vec![(C_W, 1)], 0)),
        // P4a o * p = op
        ((vec![(C_O, 1)], 0), (vec![(C_P, 1)], 0), (vec![(C_OP, 1)], 0)),
        // P4b (w - op) * q = rp
        ((vec![(C_W, 1), (C_OP, -1)], 0), (vec![(C_Q, 1)], 0), (vec![(C_RP, 1)], 0)),
        // P5  (1 - b) * rp = HB - U
        ((vec![(C_B, -1)], 1), (vec![(C_RP, 1)], 0), (vec![(C_U, -1)], hb)),
        // P6  b * (mag - T) = Aov
        ((vec![(C_B, 1)], 0), (vec![(C_MAG, 1)], -t), (vec![(C_AOV, 1)], 0)),
        // P7  b * (code - SAT_POS - (SAT_NEG - SAT_POS)*sgn) = 0
        (
            (vec![(C_B, 1)], 0),
            (
                vec![(C_CODE, 1), (C_SGN, -((SAT_NEG - SAT_POS) as i128))],
                -(SAT_POS as i128),
            ),
            (vec![], 0),
        ),
    ]
}

/// Evaluate an affine form over per-element base values.
fn affine_at(a: &Affine, vals: &[B], i: usize, ncols: usize) -> B {
    let mut acc = embed_i128(a.1);
    for &(c, k) in &a.0 {
        acc += embed_i128(k) * vals[c * ncols + i];
    }
    acc
}

/// Evaluate an affine form on a vector of column OPENINGS (extension values).
/// The constant term uses the fact that a constant column's MLE is that
/// constant at every point.
fn affine_at_open(a: &Affine, opens: &[E]) -> E {
    let mut acc = lift(embed_i128(a.1));
    for &(c, k) in &a.0 {
        acc += lift(embed_i128(k)) * opens[c];
    }
    acc
}

// ---------------------------------------------------------------------------
// Prover
// ---------------------------------------------------------------------------

/// Prove that `out` is a correct fp8 rounding of the committed `wide` at
/// `params.frac_bits`, with NOTHING revealed per element. Consumes the incoming
/// out-claims on the fp8 CODE column and emits the in-claim on `wide` at a
/// post-argument transcript point (the shape `cast::prove_chained_multi_ext`
/// uses).
///
/// Returns `None` exactly where an honest prover cannot proceed.
pub fn prove_committed_cast(
    wide: &[B],
    out: &[Fp8],
    n_vars: usize,
    params: &CastParams,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, CommittedCastProof)> {
    let wit = build_witness(wide, out, params)?;
    prove_from_witness(&wit, n_vars, params, out_claims, transcript)
}

/// The prover engine with the witness supplied rather than derived: split out
/// so the forgery corpus can EXECUTE a lying prover against the same code the
/// honest path runs. There is deliberately no assertion here that the witness
/// satisfies the constraints: that is precisely what the verifier decides.
pub fn prove_from_witness(
    wit: &CastWitness,
    n_vars: usize,
    params: &CastParams,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, CommittedCastProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.ccast");
    // k = 3: this fold column is base-field (`λ` in GF(p)), so it is refused.
    if !params.supported() || cfg!(feature = "field_k3") {
        return None;
    }
    let n = 1usize << n_vars;
    if wit.cols.iter().any(|c| c.len() != n) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };

    // 1. Commit every column (wide + limb) and absorb, before any challenge.
    let mut col_provers = Vec::with_capacity(NCOL);
    let mut col_comms = Vec::with_capacity(NCOL);
    for c in &wit.cols {
        let (pr, cm) = commit_col(&pcs, c, n_vars);
        col_provers.push(pr);
        col_comms.push(cm);
    }
    let mut limb_provers = Vec::with_capacity(wit.limbs.len());
    let mut limb_comms = Vec::with_capacity(wit.limbs.len());
    for c in &wit.limbs {
        let (pr, cm) = commit_col(&pcs, c, n_vars);
        limb_provers.push(pr);
        limb_comms.push(cm);
    }
    transcript.absorb_bytes(b"zkml/committed-cast/v1");
    transcript.absorb_bytes(&params.frac_bits.to_le_bytes());
    transcript.absorb_bytes(&(n_vars as u32).to_le_bytes());
    for cm in col_comms.iter().chain(limb_comms.iter()) {
        MultilinearPcs::<B>::absorb_commitment(&pcs, cm, transcript);
    }

    // 2. L1: the alphabet lookup. lambda is squeezed only now, so the folded
    //    column is committed after it (like the LogUp helper).
    let rows = alphabet(params);
    let lambda = challenge_goldilocks2(transcript).c0;
    let ftable = folded_alphabet(&rows, lambda);
    let l2 = lambda * lambda;
    let l3 = l2 * lambda;
    let fold: Vec<B> = {
        #[cfg(test)]
        if MUT_FOLD_OVERRIDE.with(|c| c.get()) {
            let sat = &rows[SAT_POS as usize];
            vec![B::from(sat.code) + lambda * sat.o + l2 * sat.p + l3 * sat.q; n]
        } else {
            (0..n)
                .map(|i| {
                    wit.cols[C_CODE][i]
                        + lambda * wit.cols[C_O][i]
                        + l2 * wit.cols[C_P][i]
                        + l3 * wit.cols[C_Q][i]
                })
                .collect()
        }
        #[cfg(not(test))]
        {
            (0..n)
                .map(|i| {
                    wit.cols[C_CODE][i]
                        + lambda * wit.cols[C_O][i]
                        + l2 * wit.cols[C_P][i]
                        + l3 * wit.cols[C_Q][i]
                })
                .collect()
        }
    };
    let (fold_prover, fold_comm) = commit_col(&pcs, &fold, n_vars);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &fold_comm, transcript);
    let (alpha_lookup, fold_pt) =
        prove_logup(&fold, &fold_prover, fold_comm.clone(), &ftable, &pcs, transcript)?;
    // Tie the folded column to the four it was folded from, at the lookup's own
    // reduced point.
    let mut open_fold_tie = [E::zero(); 4];
    let mut open_fold_tie_proof = Vec::with_capacity(4);
    for (slot, &c) in [C_CODE, C_O, C_P, C_Q].iter().enumerate() {
        let (v, pf) = pcs.open_ext(&col_provers[c], &fold_pt, transcript);
        open_fold_tie[slot] = v;
        open_fold_tie_proof.push(pf);
    }

    // 3. L2: the range lookups, one batched instance per distinct table width.
    let groups = range_groups(params);
    let mut range_lookups = Vec::with_capacity(groups.len());
    let mut open_range_tie = Vec::with_capacity(groups.len());
    let mut open_range_tie_proof = Vec::with_capacity(groups.len());
    for (bits, idxs) in &groups {
        let table = range_table(*bits);
        let concat: Vec<B> = idxs.iter().flat_map(|&j| wit.limbs[j].iter().copied()).collect();
        let cn = concat.len().trailing_zeros() as usize;
        if 1usize << cn != concat.len() {
            return None; // group size must keep the concat a power of two
        }
        let (cpr, ccm) = commit_col(&pcs, &concat, cn);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &ccm, transcript);
        let (inst, pt) = prove_logup(&concat, &cpr, ccm, &table, &pcs, transcript)?;
        // Tie the concatenated column back to its constituent limb columns:
        // concat(pt) = sum_j eq_G(ptHi, j) * limb_j(ptLo).
        // `concat` is laid out slot-major (`slot*n + i`), and the sum-check
        // folds the LEAST-significant index bit first, so the ELEMENT variables
        // are the LOW half of the reduced point and the slot selector is the
        // high half.
        let lo = pt[..n_vars].to_vec();
        let mut vals = Vec::with_capacity(idxs.len());
        let mut pfs = Vec::with_capacity(idxs.len());
        for &j in idxs {
            let (v, pf) = pcs.open_ext(&limb_provers[j], &lo, transcript);
            vals.push(v);
            pfs.push(pf);
        }
        range_lookups.push(inst);
        open_range_tie.push(vals);
        open_range_tie_proof.push(pfs);
    }

    // 4. The batched pointwise zero-check.
    let sys = constraint_system(params);
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let gamma = challenge_goldilocks2(transcript);
    let eq = eq_weights_ext(&tau);
    let flat: Vec<B> = wit.cols.iter().flat_map(|c| c.iter().copied()).collect();

    let mut wcol = Vec::with_capacity(NPROD * n);
    let mut fcol = Vec::with_capacity(NPROD * n);
    let mut gcol = Vec::with_capacity(NPROD * n);
    let mut gpow = E::one();
    for (fa, ga, _) in sys.iter() {
        for i in 0..n {
            wcol.push(gpow * eq[i]);
            fcol.push(lift(affine_at(fa, &flat, i, n)));
            gcol.push(lift(affine_at(ga, &flat, i, n)));
        }
        gpow *= gamma;
    }
    let (_zsum, zc, zpt, _, zc_f, zc_g) = prove3_ext(&wcol, &fcol, &gcol, transcript);

    // Openings: every wide column at the zero-check's LOW point, and at tau.
    let zlo = zpt[..n_vars].to_vec();
    let mut open_zc = Vec::with_capacity(NCOL);
    let mut open_zc_proof = Vec::with_capacity(NCOL);
    for pr in &col_provers {
        let (v, pf) = pcs.open_ext(pr, &zlo, transcript);
        open_zc.push(v);
        open_zc_proof.push(pf);
    }
    let mut open_tau = Vec::with_capacity(NCOL);
    let mut open_tau_proof = Vec::with_capacity(NCOL);
    for pr in &col_provers {
        let (v, pf) = pcs.open_ext(pr, &tau, transcript);
        open_tau.push(v);
        open_tau_proof.push(pf);
    }
    let mut open_tau_limb = Vec::with_capacity(limb_provers.len());
    let mut open_tau_limb_proof = Vec::with_capacity(limb_provers.len());
    for pr in &limb_provers {
        let (v, pf) = pcs.open_ext(pr, &tau, transcript);
        open_tau_limb.push(v);
        open_tau_limb_proof.push(pf);
    }

    // 5. Claim interface: tie each incoming out-claim to the committed CODE
    //    column at its own point, then emit ONE in-claim on `w` at rho.
    let mut o_at = Vec::with_capacity(out_claims.len());
    let mut o_at_proof = Vec::with_capacity(out_claims.len());
    for c in out_claims {
        if c.point.len() != n_vars {
            return None;
        }
        let (v, pf) = pcs.open_ext(&col_provers[C_CODE], &c.point, transcript);
        o_at.push(v);
        o_at_proof.push(pf);
    }
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    let (w_at, w_at_proof) = pcs.open_ext(&col_provers[C_W], &rho, transcript);
    // The committed column is the INTEGER at `frac_bits`; the chain's wide value
    // is that times the public 2^-f, so the emitted claim carries the scale.
    let inv_frac = lift(crate::wide::pow2::<B>(-(params.frac_bits as i32)));
    let in_claims = vec![EvalClaim { point: rho, value: w_at * inv_frac }; out_claims.len()];

    Some((
        in_claims,
        CommittedCastProof {
            col_comms,
            limb_comms,
            alpha_lookup,
            range_lookups,
            zc,
            zc_f,
            zc_g,
            open_zc,
            open_zc_proof,
            open_tau,
            open_tau_proof,
            open_tau_limb,
            open_tau_limb_proof,
            open_fold_tie,
            open_fold_tie_proof,
            open_range_tie,
            open_range_tie_proof,
            o_at,
            o_at_proof,
            w_at,
            w_at_proof,
        },
    ))
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

pub fn verify_committed_cast(
    out_claims: &[EvalClaim<E>],
    n_vars: usize,
    params: &CastParams,
    transcript: &mut Transcript,
    proof: &CommittedCastProof,
) -> Option<Vec<EvalClaim<E>>> {
    // k = 3: refused, as the prover (base-field `λ` fold).
    if !params.supported() || cfg!(feature = "field_k3") {
        { ccast_trace(line!()); return None; }
    }
    let ul = params.u_limbs();
    let n_limb = 8 + 2 * ul.len();
    if proof.col_comms.len() != NCOL || proof.limb_comms.len() != n_limb {
        { ccast_trace(line!()); return None; }
    }
    // RT8: the two commitment vectors above were arity checked and the OPENING
    // vectors indexed further down were not, so an empty `open_fold_tie_proof`
    // index-PANICKED the verifier after the alphabet LogUp had already
    // verified. Every vector this function indexes is now checked against its
    // public count, up front. `o_at` is checked separately against
    // `out_claims.len()` further down; `o_at_proof` is indexed by the same
    // bound and was missed there, so it is checked here with the rest.
    if proof.open_fold_tie_proof.len() != 4
        || proof.open_zc.len() != NCOL
        || proof.open_zc_proof.len() != NCOL
        || proof.open_tau.len() != NCOL
        || proof.open_tau_proof.len() != NCOL
        || proof.open_tau_limb.len() != n_limb
        || proof.open_tau_limb_proof.len() != n_limb
        || proof.o_at_proof.len() != out_claims.len()
        || proof.open_range_tie.len() != proof.range_lookups.len()
        || proof.open_range_tie_proof.len() != proof.range_lookups.len()
    {
        { ccast_trace(line!()); return None; }
    }
    let pcs = LigeroPcs { queries: QUERIES };

    transcript.absorb_bytes(b"zkml/committed-cast/v1");
    transcript.absorb_bytes(&params.frac_bits.to_le_bytes());
    transcript.absorb_bytes(&(n_vars as u32).to_le_bytes());
    for cm in proof.col_comms.iter().chain(proof.limb_comms.iter()) {
        MultilinearPcs::<B>::absorb_commitment(&pcs, cm, transcript);
    }

    // L1.
    let rows = alphabet(params);
    let lambda = challenge_goldilocks2(transcript).c0;
    let ftable = folded_alphabet(&rows, lambda);
    // The folded column's commitment is the lookup's own witness commitment;
    // absorbing THAT (rather than a separate copy the prover could desync from
    // it) is what stops the two being different objects.
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.alpha_lookup.w_comm, transcript);
    let fold_pt = verify_logup(&ftable, n_vars, &pcs, transcript, &proof.alpha_lookup)?;
    for (slot, &c) in [C_CODE, C_O, C_P, C_Q].iter().enumerate() {
        if !pcs.verify_ext(
            &proof.col_comms[c],
            &fold_pt,
            proof.open_fold_tie[slot],
            &proof.open_fold_tie_proof[slot],
            n_vars,
            transcript,
        ) {
            { ccast_trace(line!()); return None; }
        }
    }
    let l2 = lambda * lambda;
    let l3 = l2 * lambda;
    let refold = proof.open_fold_tie[0]
        + lift(lambda) * proof.open_fold_tie[1]
        + lift(l2) * proof.open_fold_tie[2]
        + lift(l3) * proof.open_fold_tie[3];
    if !mut_flag(0) && refold != proof.alpha_lookup.w_b {
        { ccast_trace(line!()); return None; }
    }

    // L2.
    let groups = range_groups(params);
    if proof.range_lookups.len() != groups.len() {
        { ccast_trace(line!()); return None; }
    }
    for (gi, (bits, idxs)) in groups.iter().enumerate() {
        let table = range_table(*bits);
        let cn = n_vars + idxs.len().trailing_zeros() as usize;
        if 1usize << (cn - n_vars) != idxs.len() {
            { ccast_trace(line!()); return None; }
        }
        MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.range_lookups[gi].w_comm, transcript);
        let pt = verify_logup(&table, cn, &pcs, transcript, &proof.range_lookups[gi])?;
        // `concat` is laid out slot-major (`slot*n + i`), and the sum-check
        // folds the LEAST-significant index bit first, so the ELEMENT variables
        // are the LOW half of the reduced point and the slot selector is the
        // high half.
        let lo = pt[..n_vars].to_vec();
        let hi = &pt[n_vars..];
        let eqhi = eq_weights_ext(hi);
        if proof.open_range_tie[gi].len() != idxs.len() {
            { ccast_trace(line!()); return None; }
        }
        let mut acc = E::zero();
        for (slot, &j) in idxs.iter().enumerate() {
            if !pcs.verify_ext(
                &proof.limb_comms[j],
                &lo,
                proof.open_range_tie[gi][slot],
                &proof.open_range_tie_proof[gi][slot],
                n_vars,
                transcript,
            ) {
                { ccast_trace(line!()); return None; }
            }
            acc += eqhi[slot] * proof.open_range_tie[gi][slot];
        }
        if acc != proof.range_lookups[gi].w_b {
            { ccast_trace(line!()); return None; }
        }
    }

    // The zero-check.
    let sys = constraint_system(params);
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let gamma = challenge_goldilocks2(transcript);
    // Claimed sum = sum_j gamma^j * c_j(tau), assembled from the tau openings.
    let mut claimed = E::zero();
    let mut gpow = E::one();
    for (_, _, ca) in sys.iter() {
        claimed += gpow * affine_at_open(ca, &proof.open_tau);
        gpow *= gamma;
    }
    let (zpt, zprod) = verify3_ext(claimed, n_vars + LOG_NPROD, &proof.zc, transcript)?;
    let zlo = zpt[..n_vars].to_vec();
    let zhi = &zpt[n_vars..];

    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &zlo, proof.open_zc[c], &proof.open_zc_proof[c], n_vars, transcript) {
            { ccast_trace(line!()); return None; }
        }
    }
    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &tau, proof.open_tau[c], &proof.open_tau_proof[c], n_vars, transcript) {
            { ccast_trace(line!()); return None; }
        }
    }
    for (c, cm) in proof.limb_comms.iter().enumerate() {
        if !pcs.verify_ext(
            cm,
            &tau,
            proof.open_tau_limb[c],
            &proof.open_tau_limb_proof[c],
            n_vars,
            transcript,
        ) {
            { ccast_trace(line!()); return None; }
        }
    }

    // Reconstruct F, G and the weight at the reduced point.
    let eqhi = eq_weights_ext(zhi);
    let mut fv = E::zero();
    let mut gv = E::zero();
    let mut wv = E::zero();
    let mut gpow = E::one();
    for (j, (fa, ga, _)) in sys.iter().enumerate() {
        fv += eqhi[j] * affine_at_open(fa, &proof.open_zc);
        gv += eqhi[j] * affine_at_open(ga, &proof.open_zc);
        wv += eqhi[j] * gpow;
        gpow *= gamma;
    }
    wv *= eq_point(&tau, &zlo);
    if fv != proof.zc_f || gv != proof.zc_g {
        { ccast_trace(line!()); return None; }
    }
    if zprod != wv * fv * gv {
        { ccast_trace(line!()); return None; }
    }

    // The LINEAR ties, at tau. Multilinear identities hold everywhere iff they
    // hold at a random point.
    let recompose = |base: usize, widths: &[u32]| -> E {
        let mut acc = E::zero();
        let mut sh = 0u32;
        for (j, &w) in widths.iter().enumerate() {
            acc += lift(B::from(1u64 << sh)) * proof.open_tau_limb[base + j];
            sh += w;
        }
        acc
    };
    if !mut_flag(1) {
        if recompose(0, &MAG_LIMBS) != proof.open_tau[C_MAG] {
            { ccast_trace(line!()); return None; }
        }
        if recompose(4, &MAG_LIMBS) != proof.open_tau[C_AOV] {
            { ccast_trace(line!()); return None; }
        }
        if recompose(8, &ul) != proof.open_tau[C_U] {
            { ccast_trace(line!()); return None; }
        }
        if recompose(8 + ul.len(), &ul) != proof.open_tau[C_V] {
            { ccast_trace(line!()); return None; }
        }
    }
    // U + V = 2*HB (a constant column's MLE is that constant at every point).
    if !mut_flag(2)
        && proof.open_tau[C_U] + proof.open_tau[C_V] != lift(embed_i128(2 * params.hb() as i128))
    {
        { ccast_trace(line!()); return None; }
    }

    // Claim interface.
    if proof.o_at.len() != out_claims.len() {
        { ccast_trace(line!()); return None; }
    }
    for (i, c) in out_claims.iter().enumerate() {
        if c.point.len() != n_vars {
            { ccast_trace(line!()); return None; }
        }
        if !pcs.verify_ext(
            &proof.col_comms[C_CODE],
            &c.point,
            proof.o_at[i],
            &proof.o_at_proof[i],
            n_vars,
            transcript,
        ) {
            { ccast_trace(line!()); return None; }
        }
        if proof.o_at[i] != c.value {
            { ccast_trace(line!()); return None; }
        }
    }
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.col_comms[C_W], &rho, proof.w_at, &proof.w_at_proof, n_vars, transcript) {
        { ccast_trace(line!()); return None; }
    }
    let inv_frac = lift(crate::wide::pow2::<B>(-(params.frac_bits as i32)));
    Some(vec![EvalClaim { point: rho, value: proof.w_at * inv_frac }; out_claims.len()])
}

/// The MLE of the fp8 CODE column at a point: the "output claim" this argument
/// consumes. The reveal path's out-claim is on `Dyadic::to_field`; this argument
/// commits the packed CODE instead (the alphabet lookup ties code to its value),
/// so a caller wiring this in would compose one extra lookup-derived column. For
/// the prototype the claim is stated on the code column directly.
pub fn code_claim(out: &[Fp8], point: &[E]) -> E {
    use crate::dyadic::Dyadic;
    let col: Vec<B> = out.iter().map(|&o| B::from(<Fp8 as Dyadic>::to_bits(o) as u64)).collect();
    eval_base_at_ext(&col, point)
}

// ---------------------------------------------------------------------------
// The differential gate against the reveal path (design §2, AC-12).
// ---------------------------------------------------------------------------
