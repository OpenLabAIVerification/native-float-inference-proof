pub mod masked_arm;
pub mod masked_port;
use crate::goldilocks::Goldilocks;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::SumcheckExtProof;
use crate::transcript::Transcript;
use ark_ff::Zero;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use crate::goldilocks::lift;

/// eq-weights of an extension point, little-endian (`bit_j(i) ↔ z[j]`).
pub use crate::goldilocks::eq_weights as eq_weights_ext;

/// `eq(a, b) = Π_j [a_j·b_j + (1−a_j)(1−b_j)]`: the multilinear eq kernel at two
/// extension points, which the verifier needs to evaluate an eq-weight MLE
/// without materializing it. ONE body, beside the tensor it pairs with.
pub use crate::goldilocks::eq_eval as eq_at;

// ---------------------------------------------------------------------------
// rowscale
// ---------------------------------------------------------------------------

pub struct RowscaleReduceProof {
    pub sumcheck: SumcheckExtProof,
    /// Final evaluation of the PUBLIC row-weight operand (verifier recomputes it).
    pub u_final: E,
    pub x_final: E,
    /// Masked port unit (MV2a, DEV): None unless the masked-port arm is on.
    pub masked: Option<masked_port::MaskedPort>,
}

impl RowscaleReduceProof {
    /// The empty shape option (c) at `mlp.h` carries (no row-scale reduction).
    pub fn stub() -> Self {
        RowscaleReduceProof {
            sumcheck: SumcheckExtProof { round_polys: Vec::new() },
            u_final: E::zero(),
            x_final: E::zero(),
            masked: None,
        }
    }
    pub fn is_stub(&self) -> bool {
        self.sumcheck.round_polys.is_empty() && self.u_final.is_zero() && self.x_final.is_zero()
    }
}

/// Domain tag for the row-scale vector's Fiat–Shamir binding.
pub const ROWSCALE_TAG: &[u8] = b"zkml/rowscale-vector/v1";

pub fn absorb_row_scales(t: &mut Transcript, scale: &[B]) {
    t.absorb_bytes(ROWSCALE_TAG);
    t.absorb_u64s(&[scale.len() as u64]);
    t.absorb_field_elements(scale);
}

/// Verifier for `rowscale_reduce`. Rebuilds the PUBLIC row-weight operand from
/// `scale` and checks the sum-check's final evaluation of it: this is what makes
/// the (host-computed, O(seq)) row scaling binding.
pub fn verify_rowscale_reduce(
    scale: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &RowscaleReduceProof,
) -> Option<EvalClaim<E>> {
    verify_rowscale_reduce_arm(scale, None, n_row_vars, n_col_vars, n_claim, t, proof)
}

/// [`verify_rowscale_reduce`] with the row scales EITHER in the clear (`link ==
/// None`, what ships) OR committed (`ZKML_COMMITTED_ROWSCALE=1`,
/// `crate::committed_rowscale`).
///
/// ONE body and not two, because the two arms differ in exactly two lines and a
/// second copy of a verifier is the defect class this repo keeps re-finding
/// (`leaner-code-and-gate-discipline`): the absorb takes the commitment ROOT in
/// the vector's place at the same point in the stream, and the `u_final` check
/// becomes a CLAIM on the committed concatenation instead of an O(2ⁿ)
/// recomputation. Everything else: the arity of the incoming claim, the
/// sum-check, the product tie, the outgoing claim point: is shared.
///
/// The committed arm CANNOT check `scale.len()`; the arity it loses is
/// re-established once, at the concatenation
/// (`committed_rowscale::concat_message`), and the claim it raises is at
/// `n_row_vars + n_slot_vars` variables so a site of the wrong row arity raises
/// a point of the wrong length and `verify_batch_claims` refuses it.
#[allow(clippy::too_many_arguments)]
pub fn verify_rowscale_reduce_arm(
    scale: &[B],
    link: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &RowscaleReduceProof,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.rowscale");
    if masked_port::arm_runs(&proof.masked) {
        return masked_port::report("rowscale", masked_port::rowscale(scale, link, n_row_vars, n_col_vars, n_claim, t, proof));
    }
    if n_claim.point.len() != n_row_vars + n_col_vars {
        return None;
    }
    match link {
        None => {
            if scale.len() != 1usize << n_row_vars {
                return None;
            }
            absorb_row_scales(t, scale);
        }
        Some(rs) => {

            if rs.n_row_vars != n_row_vars {
                return None;
            }
            crate::committed_rowscale::absorb_row_scale_link(t, 1usize << n_row_vars, rs.c);
        }
    }
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    let (r_r2, expected) =
        crate::sumcheck_ext::verify_ext(n_claim.value, n_row_vars, &proof.sumcheck, t)?;
    if expected != proof.u_final * proof.x_final {
        return None;
    }
    match link {
        None => {
            let eq_r = eq_weights_ext(r_r);
            let u: Vec<E> = eq_r.iter().zip(scale).map(|(&e, &s)| e * lift(s)).collect();
            if proof.u_final != crate::sumcheck_ext::eval_ext_mle(&u, &r_r2) {
                return None;
            }
        }
        Some(rs) => rs.push_u_final(r_r, &r_r2, proof.u_final)?,
    }
    let x_point: Vec<E> = r_c.iter().chain(&r_r2).copied().collect();
    Some(EvalClaim { point: x_point, value: proof.x_final })
}

// ---------------------------------------------------------------------------
// split_sum
// ---------------------------------------------------------------------------

/// Verifier for `split_sum_claim`: absorb the prover's revealed `B(r)` and
/// derive the two claims identically.
pub fn verify_split_sum_claim(
    sum_claim: &EvalClaim<E>,
    b_at: E,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>) {
    let _g = crate::profile::scope("vfy.split");
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&b_at));
    (
        EvalClaim { point: sum_claim.point.clone(), value: sum_claim.value - b_at },
        EvalClaim { point: sum_claim.point.clone(), value: b_at },
    )
}

/// Verifier for `split_sum_n`: absorb identically, then REJECT unless the
/// revealed term values sum to the incoming claim.
pub fn verify_split_sum_n(
    sum_claim: &EvalClaim<E>,
    ats: &[E],
    t: &mut Transcript,
) -> Option<Vec<EvalClaim<E>>> {
    let _g = crate::profile::scope("vfy.split");
    t.absorb_ext_slice(ats);
    if ats.iter().fold(E::zero(), |a, &v| a + v) != sum_claim.value {
        return None;
    }
    Some(ats.iter().map(|&v| EvalClaim { point: sum_claim.point.clone(), value: v }).collect())
}

// ---------------------------------------------------------------------------
// hadamard
// ---------------------------------------------------------------------------

pub struct HadamardReduceProof {
    pub sumcheck: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub a_final: E,
    pub b_final: E,
    /// Masked port unit (MV2a, DEV): None unless the masked-port arm is on.
    pub masked: Option<masked_port::MaskedPort>,
}

/// Verifier for `hadamard_reduce`: the eq-weight's final evaluation is checked
/// with the eq kernel (no O(2ⁿ) work), which is what binds the claim point.
pub fn verify_hadamard_reduce(
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &HadamardReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    verify_hadamard_reduce_at("hadamard", n_vars, h_claim, t, proof)
}

/// `verify_hadamard_reduce` at a named call site (C1a class A: swiglu).
pub fn verify_hadamard_reduce_at(
    site: &str,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &HadamardReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.hadamard");
    if masked_port::arm_runs(&proof.masked) {
        return masked_port::report(site, masked_port::hadamard_at(site, n_vars, h_claim, t, proof));
    }
    if h_claim.point.len() != n_vars {
        return None;
    }
    let (point, expected) =
        crate::sumcheck_ext::verify3_ext(h_claim.value, n_vars, &proof.sumcheck, t)?;
    if expected != eq_at(&h_claim.point, &point) * proof.a_final * proof.b_final {
        return None;
    }
    Some((
        EvalClaim { point: point.clone(), value: proof.a_final },
        EvalClaim { point, value: proof.b_final },
    ))
}

// ---------------------------------------------------------------------------
// batch: the ABSORB only. `verify_batch_claims` delegates into
// `stark::attn::ext::verify_batch_n_core_ext` and stays in `zkml-proto` until that
// module splits.
// ---------------------------------------------------------------------------

/// Absorb the claims a batch is about BEFORE the RLC challenge is squeezed.
///
/// This is what makes the RLC binding, and it is easy to get wrong: the batch
/// sum-check accepts iff `Σ αᵗ·(vₜ − f(pₜ)) = 0`. If `α` is drawn FIRST, that is
/// one linear equation in the claimed values and a prover simply solves it for
/// one `vₜ`: an arbitrary lie in one claim, paid for by the others. Fixing the
/// values first makes it a nonzero polynomial in `α`, so Schwartz–Zippel binds
/// every claim.
///
/// Claim values reach here as the `*_final` fields of upstream sum-check proofs,
/// and `sumcheck_ext::verify_ext` absorbs only ROUND POLYNOMIALS: the finals
/// never enter the transcript on their own. So nothing else pins them.
pub fn absorb_claims(t: &mut Transcript, claims: &[EvalClaim<E>]) {
    for c in claims {
        t.absorb_ext_slice(&c.point);
        t.absorb_field_elements(&crate::goldilocks::ext_coords(&c.value));
    }
}

/// The largest frac `verify_cast_reduce_scaled` will entertain. Chosen as
/// `wide::pow2`'s cached half-range minus one so that (a) every legitimate frac
/// in the tree is far inside it, (b) `frac as i32` is exact, (c) the difference
/// of two admissible fracs cannot overflow `i32`, and (d) `pow2` can never assert
/// on a value derived from proof metadata.
pub const FRAC_DOMAIN_MAX: u32 = 1023;

pub struct MatmulReduceProof {
    pub sumcheck: SumcheckExtProof,
    pub a_final: E,
    pub b_final: E,
    /// Masked DS (private profile, version 4): `mu_t` first on the wire, no weight-side final.
    pub mu_t: Option<E>,
    /// Masked port block (Part F, activation matmuls av_mm and scores_mm); None in the clear form.
    pub masked: Option<crate::resident::reduce::masked_port::MaskedPort>,
}

/// Verifier for [`matmul_reduce`]: the HOST body
/// ([`crate::stark::attn::ext::verify_matmul_virtual_core_ext`]), verbatim.
///
/// This used to be a second, independent copy of that body: same point-layout
/// split, same `verify_ext`, same product check, same reassembly. Step 3a's
/// inventory listed the pair as UNPINNED, and the answer to an unpinned
/// duplicate is to stop having one. `MatmulReduceProof` and the host's
/// `MatmulVirtualProofExt` are field-identical, which is why the core takes the
/// FIELDS: the delegation costs no conversion and no clone.
pub fn verify_matmul_reduce(
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.matmul");
    crate::stark::attn::ext::verify_matmul_virtual_core_ext(
        n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, &proof.sumcheck, proof.a_final,
        proof.b_final, t,
    )
}

/// [`verify_matmul_reduce`] at a WEIGHT operand of the port (`site`; `head` =
/// `(h, n)` for the per-head and per-group instances). Under a private-weights
/// statement (version 4) this is the masked arm: `mu_t`, the form (b) rounds
/// and the activation final, the closing claim a linear claim for `O_end`, and
/// the weight claim a placeholder no caller may open (spec 11.6 (d), (h);
/// v1.4.7 E-17). In every other statement it is the open arm, byte for byte,
/// and a proof that carries `mu_t` is refused.
#[allow(clippy::too_many_arguments)]
pub fn verify_matmul_reduce_w(
    site: crate::skel::v4port::Site,
    head: Option<(usize, usize)>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    if crate::skel::v4v::msc_ds::active() {
        return crate::skel::v4v::msc_ds::verify_weight_ds(
            site, head, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof,
        );
    }
    if proof.mu_t.is_some() {
        eprintln!("[V4] REFUSED {} ({site:?})", crate::skel::v4v::msc_ds::NAME_OPEN_STMT);
        return None;
    }
    verify_matmul_reduce(n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof)
}

pub struct MatmulBtReduceProof {
    pub sumcheck: SumcheckExtProof,
    pub grad_out_final: E,
    pub w_final: E,
    /// Masked gather DS (11.6 (h), E-17): `mu_t`; then no `w_final` on the wire.
    pub mu_t: Option<E>,
}

/// Verifier for [`matmul_reduce_bt`]: the HOST body
/// ([`crate::stark::train::ext::verify_backward_input_matmul_core_ext`]), verbatim.
///
/// It is `verify_backward_input_matmul_ext` minus the PCS check, because here `W`
/// stays virtual and its claim is discharged upstream (by the master tie) rather
/// than by an opening: and that difference is now the ONLY difference, because
/// the shared core is where both bodies live. Kept beside
/// [`verify_matmul_reduce`]: same shape, opposite contraction axis, and the point
/// splits are where these two get confused.
pub fn verify_matmul_reduce_bt(
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    grad_in_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulBtReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.matmul");
    crate::stark::train::ext::verify_backward_input_matmul_core_ext(
        n_s_vars, n_v_vars, n_w_row_vars, grad_in_claim, &proof.sumcheck, proof.grad_out_final,
        proof.w_final, t,
    )
}

/// Verifier for [`outer_reduce`]: a thin alias for the HOST verifier (argument
/// order matched to `outer_reduce`'s), so the resident and host provers share one
/// verifier. Rejects a bumped `grad_W` claim at the sum-check.
pub fn verify_outer_reduce(
    n_s_vars: usize,
    n_a_col_vars: usize,
    n_g_col_vars: usize,
    grad_w_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::BackwardMatmulProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.outer");
    crate::stark::train::ext::verify_backward_matmul_ext(
        n_a_col_vars,
        n_s_vars,
        n_g_col_vars,
        grad_w_claim,
        t,
        proof,
    )
}

pub struct CastReduceProof<T: crate::dyadic::Dyadic> {
    pub cast: crate::cast::CastProof<B, T>,
    /// Bytes the reveal moves D→H (`(sign, magnitude, target)` per element).
    pub reveal_bytes: usize,

    pub committed: Option<crate::cast::CommittedCastProof>,
}

impl<T: crate::dyadic::Dyadic> CastReduceProof<T> {
    /// The record of a cast that was NOT RUN: `mlp.xc` on the bf16 committed
    /// arm (`resident::mlp::sound::xc_cast_skipped`): no reveal, no commitment.
    /// A reveal is TOTAL (`2^n_vars >= 1` records), so an empty one with no
    /// commitment is unambiguous, and the codec carries it as it carries any
    /// other `CastReduceProof`.
    pub fn skipped() -> Self {
        CastReduceProof {
            cast: crate::cast::CastProof { revealed: Vec::new(), _marker: std::marker::PhantomData },
            reveal_bytes: 0,
            committed: None,
        }
    }
    /// The shape [`Self::skipped`] produces, and the shape the verifier demands
    /// at a skipped site.
    pub fn is_skipped(&self) -> bool {
        self.cast.revealed.is_empty() && self.committed.is_none()
    }
}

pub fn committed_cast_discharge<T: crate::dyadic::Dyadic>(
    site: CastSite,
    n_vars: usize,
    target_frac: u32,
) -> bool {
    site == CastSite::CommittedEligible
        && T::COMMITTED_CAST_CAPABLE
        && crate::cast::committed_cast_version() >= 1
        // The bf16 alphabet is its own knob (`ZKML_COMMITTED_BF16`), read here
        // and nowhere else, so both parties derive it on the same predicate.
        && (T::LEAN_ALPHABET != Some(crate::committed_cast_lean::Alphabet::Bf16)
            || crate::cast::committed_bf16_on())
        && crate::cast::committed_cast_site::<T>(n_vars, target_frac)
}

pub fn private_cast_reveal_refusal<T: crate::dyadic::Dyadic>(
    site: CastSite,
    n_vars: usize,
    target_frac: u32,
) -> Option<String> {
    let would_commit = site == CastSite::CommittedEligible
        && T::COMMITTED_CAST_CAPABLE
        && crate::cast::committed_cast_version() >= 2
        && (T::LEAN_ALPHABET != Some(crate::committed_cast_lean::Alphabet::Bf16)
            || crate::cast::committed_bf16_on());
    (would_commit && !committed_cast_discharge::<T>(site, n_vars, target_frac)).then(|| {
        format!(
            "ZKML_COMMITTED_CAST=2 (the private bundles' cast version): a committed-eligible \
             cast site of 2^{n_vars} elements has target frac {target_frac}, outside Design L's \
             window [{}, {}], and the only other arm is the REVEAL — every element of an \
             activation tensor in the clear under a private profile. Refused. \
             Move the frac into the window (the production row scale is ZKML_R_FRAC=6), or \
             run `open`.",
            crate::cast::COMMITTED_CAST_FRAC_MIN,
            crate::cast::COMMITTED_CAST_FRAC_MAX,
        )
    })
}

pub fn activation_width_refusal(n_s_vars: usize, n_dim_vars: usize) -> Option<String> {
    #[cfg(any(test, feature = "test-support"))]
    if BELOW_FLOOR.with(|c| c.get()) {
        return None;
    }
    let t = zkml_verifier::sound_inference::MIN_PCS_QUERIES;
    let hides = |ns: usize| crate::hash_pcs::hiding_is_a_promise_here(ns + n_dim_vars, t, true);
    if hides(n_s_vars) {
        return None;
    }
    let min_s = (n_s_vars..63).find(|&s| hides(s)).unwrap_or(63);
    Some(format!(
        "ZKML_PRIVACY_PROFILE (ZKML_HIDE=...,activations): the per-head activation tensors \
         `attn.q_roped`/`attn.k_roped`/`attn.v_pre` and the requant columns are seq x d_head = \
         2^{n_s_vars} x 2^{n_dim_vars} = 2^{} elements, below the narrowest width a hiding pad \
         can cover at T = {t}. A private profile cannot hide them at this shape. Minimum seq at \
         d_head 2^{n_dim_vars}: 2^{min_s} = {} tokens (ZKML_SEQ_VARS >= {min_s}). Refused at \
         startup.",
        n_s_vars + n_dim_vars,
        1u64 << min_s,
    ))
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static BELOW_FLOOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct BelowFloorForRedTeam(bool);

#[cfg(any(test, feature = "test-support"))]
impl BelowFloorForRedTeam {
    pub fn on() -> Self {
        BelowFloorForRedTeam(BELOW_FLOOR.with(|c| c.replace(true)))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for BelowFloorForRedTeam {
    fn drop(&mut self) {
        BELOW_FLOOR.with(|c| c.set(self.0));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastSite {
    /// Every cast the committed discharge may not serve. Always the reveal.
    RevealOnly,

    CommittedEligible,
}

fn refuse_committed<T: crate::dyadic::Dyadic>(proof: &CastReduceProof<T>) -> bool {
    proof.committed.is_some()
}

/// Verifier for [`cast_reduce`]: the HOST cast verifier verbatim
/// (`cast::verify_chained_ext`): it re-checks every revealed rounding in the
/// integer domain, absorbs identically, checks the out-claim against the
/// revealed output MLE, and returns the wide claim.
pub fn verify_cast_reduce<T: crate::dyadic::Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    frac_bits: u32,
    t: &mut Transcript,
    proof: &CastReduceProof<T>,
) -> Option<EvalClaim<E>> {

    verify_cast_reduce_scaled::<T>(
        CastSite::RevealOnly,
        out_claim,
        n_vars,
        frac_bits,
        frac_bits,
        t,
        proof,
    )
}

/// Verifier for [`cast_reduce_scaled`]. The host cast verifier runs VERBATIM at
/// `target_frac`: so it reconstructs `2^s · wide`, `s = wide_frac − target_frac`
///: and the induced claim is divided by that public power of two to land on
/// `wide`. Both fracs are public and transcript-bound (see
/// [`cast_reduce_scaled`]), so this is a bookkeeping step, not a trusted one:
/// a verifier told the wrong `wide_frac` computes a different claim and the
/// hadamard reduction above the cast refuses it.
///
/// # The frac DOMAIN is checked FIRST, and that is not decoration
///
/// Both fracs are `u32` and the scale exponent is an `i32`. Computing it as
/// `target_frac as i32 - wide_frac as i32` is WRONG for fracs at or above `2^31`:
/// each cast is itself a wrap, and their difference wraps a second time, so
/// `(wide_frac, target_frac) = (0, u32::MAX)`: a difference of `2^32 − 1` ,
/// silently yields `s = −1` and an `unscale` of `2^-1`. That is a public
/// parameter turning into a value the verifier computes from *by wrapping*, i.e.
/// the exact "a new public parameter is a new place to be UNBOUND" defect class.
///
/// [`FRAC_DOMAIN_MAX`] closes it AHEAD of the cast, so the wrap is unreachable
/// rather than merely unlikely: this must not depend on some caller's exponent
/// validator having a row for this site. The cap is far above every legitimate
/// frac in the tree ([`crate::scale::MANTISSA_BITS`] is 62, and the widest a
/// lifted `out_cast_fracs` can produce is bounded by the same budget), and it is
/// tied to `wide::pow2`'s own cached domain: so this ALSO converts what used to
/// be a verifier-side PANIC (`pow2`'s `assert!(e.abs() < HALF)`, reachable from
/// untrusted proof metadata) into a clean fail-closed `None`.
#[allow(clippy::too_many_arguments)]
pub fn verify_cast_reduce_scaled<T: crate::dyadic::Dyadic>(
    site: CastSite,
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    wide_frac: u32,
    target_frac: u32,
    t: &mut Transcript,
    proof: &CastReduceProof<T>,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.cast");
    // FAIL-CLOSED on the domain, BEFORE the cast verifier and before any i32
    // narrowing. See the doc comment: this is what makes the narrowing exact.
    if wide_frac > FRAC_DOMAIN_MAX || target_frac > FRAC_DOMAIN_MAX {
        return None;
    }

    let c = match (&proof.committed, committed_cast_discharge::<T>(site, n_vars, target_frac)) {
        (Some(cc), true) => {
            // `absorb_cast_frac` leads on BOTH arms: on the reveal side it is
            // inside `verify_chained_multi_ext`, here it is explicit, and the
            // prover open-codes the same call before branching. `target_frac`
            // is therefore bound before Design L squeezes anything.
            crate::cast::absorb_cast_frac(t, target_frac);
            let mut v =
                crate::cast::verify_committed_cast::<T>(std::slice::from_ref(out_claim), n_vars, target_frac, t, cc)
                    .ok()?;
            v.pop()?
        }
        (None, false) => {
            crate::cast::verify_chained_ext::<T>(out_claim, n_vars, target_frac, t, &proof.cast).ok()?
        }
        _ => return None,
    };
    if wide_frac == target_frac {
        return Some(c);
    }
    // Both fracs are now `<= FRAC_DOMAIN_MAX < 2^31`, so each `as i32` is exact
    // and their difference cannot overflow: and it lands inside `pow2`'s domain.
    // The power of two is a BASE-field constant lifted into the extension, not an
    // extension exponentiation: `wide::pow2` is `PrimeField`-only and `E` is a
    // quadratic extension.
    let unscale = <E as ark_ff::Field>::from_base_prime_field(crate::wide::pow2::<B>(
        target_frac as i32 - wide_frac as i32,
    ));
    Some(EvalClaim { point: c.point, value: c.value * unscale })
}

/// Verifier for [`cast_reduce_blocked`]: the host
/// [`crate::cast::verify_chained_blocked_ext`] verbatim, with the same
/// fail-closed frac-domain guard [`verify_cast_reduce_scaled`] documents.
pub fn verify_cast_reduce_blocked<T: crate::dyadic::Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    wide_frac: u32,
    tensor_frac: u32,
    block: usize,
    t: &mut Transcript,
    proof: &CastReduceProof<T>,
) -> Option<EvalClaim<E>> {

    if wide_frac > FRAC_DOMAIN_MAX || tensor_frac > FRAC_DOMAIN_MAX {
        return None;
    }
    if refuse_committed(proof) {
        return None;
    }
    crate::cast::verify_chained_blocked_ext::<T>(
        out_claim, n_vars, wide_frac, tensor_frac, block, t, &proof.cast,
    )
    .ok()
}

pub struct LookupReduceProof {
    pub lookup: crate::lookup::ChainedLookupProof,
    /// Bytes the perm reveal moves D→H (one index per element).
    pub reveal_bytes: usize,
}

impl LookupReduceProof {
    /// The record a protocol version that has NO gather permutation leaves
    /// behind: `resident::mlp::sound`'s committed lookup (version 2). The
    /// verifier REFUSES a non-empty perm there, so this is not an "unused
    /// field" convention but the value that arm's shape check demands.
    pub fn empty() -> Self {
        LookupReduceProof {
            lookup: crate::lookup::ChainedLookupProof { perm: Vec::new() },
            reveal_bytes: 0,
        }
    }
}

pub fn verify_lookup_reduce(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &crate::lookup::Table<B>,
    spec: crate::stark::attn::ext::TableSpec<'_>,
    t: &mut Transcript,
    proof: &LookupReduceProof,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.lookup");
    crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        out_claim, n_vars, table, spec, t, &proof.lookup,
    )
}

/// Verifier for [`dmul_reduce`]: a thin alias for the HOST verifier, so the
/// resident and host provers share one verifier. Returns
/// `(grad_h-claim, a-claim, b-claim)`; rejects a bumped incoming claim at the
/// corresponding hadamard sum-check.
pub fn verify_dmul_reduce(
    n_vars: usize,
    grad_a_claim: &EvalClaim<E>,
    grad_b_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::DmulProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.dmul");
    crate::stark::train::ext::verify_dmul_ext(n_vars, grad_a_claim, grad_b_claim, t, proof)
}

/// Verifier for [`dsoftmax_reduce`]: a thin alias for the HOST verifier
/// (argument order matched to `dsoftmax_reduce`'s), so the resident and host
/// provers share one verifier. Returns `(grad_P-claim, P-claim)`; rejects a
/// bumped `grad_z` claim at the Term2 sum-check and a wrong revealed `dot` at
/// the (d) RLC.
pub fn verify_dsoftmax_reduce(
    n_row_vars: usize,
    n_col_vars: usize,
    grad_z_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::DsoftmaxProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.dsoftmax");
    crate::stark::train::ext::verify_dsoftmax_matrix_ext(n_row_vars, n_col_vars, grad_z_claim, t, proof)
}

pub struct BatchClaimsProof {
    pub sumcheck: SumcheckExtProof,
    pub f_final: E,
    /// Masked port unit (MV2a, DEV): None unless the masked-port arm is on.
    pub masked: Option<masked_port::MaskedPort>,
}

impl BatchClaimsProof {
    /// The HOST [`crate::stark::attn::ext::BatchTwoProofExt`] this proof IS.
    /// [`batch_claims`] is `prove_batch_n_ext`'s protocol (and, at two claims,
    /// `prove_batch_two_ext`'s) with the same `absorb_claims`-then-squeeze order,
    /// so `verify_batch_n_ext` / `verify_batch_two_ext` accept it unchanged. The
    /// host struct is what the composed proof structs (`DmulProofExt`,
    /// `DrmsNormMatrixProofExt`, …) carry.
    pub fn into_host(self) -> crate::stark::attn::ext::BatchTwoProofExt {
        crate::stark::attn::ext::BatchTwoProofExt { sumcheck: self.sumcheck, f_final: self.f_final }
    }
}

pub fn verify_batch_claims(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &BatchClaimsProof,
) -> Option<EvalClaim<E>> {
    verify_batch_claims_at("batch", n_vars, claims, t, proof)
}

/// `verify_batch_claims` with the site; a clear batch under Part F passes only at CLEAR_AT_C1A.
pub fn verify_batch_claims_at(
    site: &str,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &BatchClaimsProof,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.batch");
    // Z2-B: at 0xF5 a head batch of a part off CLEAR_AT_C1B is a masked head port unit. A clear
    // form of it is refused by the part's own name; the masked form runs in the head port space
    // (its closing takes the head layer key and is bound at O_end, never in a layer T2).
    if masked_port::statement() && masked_port::head_masked(site) {
        if proof.masked.is_none() {
            if let Some(p) = masked_port::part_of_clear_site(site) {
                if let Err(name) = masked_port::c1b_gate(p) {
                    eprintln!("[V4] REFUSED {name} ({site})");
                    return None;
                }
            }
            return None;
        }
        let Some(tag) = masked_port::head_site_static(site) else { return None };
        let saved = crate::skel::v4port::take_layer();
        crate::skel::v4port::restore_layer(Some(crate::skel::mask_slot::HEAD_PORT_LAYER));
        let r = masked_port::report(site, masked_port::batch_at(site, n_vars, claims, t, proof));
        crate::skel::v4port::restore_layer(saved);
        if r.is_some() && !masked_port::tag_last_closing(tag) {
            eprintln!("[V4] REFUSED head unit closing not recorded ({site})");
            return None;
        }
        return r;
    }
    if (masked_port::statement() || masked_port::bytes_5_6()) && masked_port::CLEAR_AT_C1A.contains(&site) {
        if proof.masked.is_some() {
            eprintln!("[V4] REFUSED {} ({site})", masked_port::NAME_MASKED_AT_CLEAR_SITE);
            return None;
        }
        if let Err(name) = masked_port::clear_site_ok(site) {
            eprintln!("[V4] REFUSED {name} ({site})");
            return None;
        }
        return crate::stark::attn::ext::verify_batch_n_core_ext(n_vars, claims, &proof.sumcheck, proof.f_final, t);
    }
    if masked_port::arm_runs(&proof.masked) {
        return masked_port::report(site, masked_port::batch_at(site, n_vars, claims, t, proof));
    }
    crate::stark::attn::ext::verify_batch_n_core_ext(n_vars, claims, &proof.sumcheck, proof.f_final, t)
}

/// Verifier for [`sgd_reduce`]: a thin alias for the HOST verifier, so the two
/// provers share one verifier. See the note above on why it is total.
pub fn verify_sgd_reduce(
    lr: B,
    wprime_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::SgdUpdateProofExt,
) -> (EvalClaim<E>, EvalClaim<E>) {
    let _g = crate::profile::scope("vfy.sgd");
    crate::stark::train::ext::verify_sgd_update_ext(lr, wprime_claim, t, proof)
}
