use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::lookup::{ChainedLookupProof, Table};
use crate::matmul::{EvalClaim, Matrix};
use crate::sumcheck_ext::{self, eval_base_at_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::{Field, One, Zero};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Embed a base element into the extension (X-part zero).
pub use crate::goldilocks::lift;

/// eq(z, ·) weights over the extension, z[0] = LSB (matches sum-check order).
pub use crate::goldilocks::eq_weights as eq_weights_ext;

pub use crate::goldilocks::eq_eval as eq_eval_ext;

#[derive(Clone, Debug)]
pub struct MatmulVirtualProofExt {
    pub sumcheck: SumcheckExtProof,
    pub a_final: E,
    pub b_final: E,
}

/// Verifier for `prove_matmul_virtual_ext`.
pub fn verify_matmul_virtual_ext(
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MatmulVirtualProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    verify_matmul_virtual_core_ext(
        a_n_row_vars, b_n_row_vars, b_n_col_vars, c_claim, &proof.sumcheck, proof.a_final,
        proof.b_final, transcript,
    )
}

/// THE ONE BODY of the virtual-matmul verifier, over the proof's FIELDS rather
/// than over a proof struct.
///
/// It takes the pieces because there were two byte-identical structs carrying
/// them: `MatmulVirtualProofExt` here and `resident::reduce::MatmulReduceProof`
/// there: and two verifiers walking them. `resident::reduce::verify_matmul_reduce`
/// now calls this, so the resident and host matmul reductions are ONE
/// implementation and cannot drift; the step 3a inventory listed this pair as
/// UNPINNED, and the answer to an unpinned duplicate is to stop having one.
///
/// The point layout is where these get confused, so state it: `c_claim.point` is
/// `[cols(B) ‖ rows(A)]`; the contraction axis is RE-RANDOMIZED by the sum-check,
/// so the A-claim lands at `[k_point ‖ r_i]` and the B-claim at `[r_j ‖ k_point]`.
#[allow(clippy::too_many_arguments)]
pub fn verify_matmul_virtual_core_ext(
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c_claim: &EvalClaim<E>,
    sumcheck: &SumcheckExtProof,
    a_final: E,
    b_final: E,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    if c_claim.point.len() != b_n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b_n_col_vars);
    let (k_point, expected) =
        sumcheck_ext::verify_ext(c_claim.value, b_n_row_vars, sumcheck, transcript)?;
    if expected != a_final * b_final {
        return None;
    }
    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    let b_point: Vec<E> = r_j.iter().chain(k_point.iter()).copied().collect();
    Some((EvalClaim { point: a_point, value: a_final }, EvalClaim { point: b_point, value: b_final }))
}

#[derive(Clone, Debug)]
pub struct MatmulVirtualBatchProofExt {
    pub batch: crate::sumcheck_ext::BatchInstancesExtProof,
}

/// Verifier for [`prove_matmul_virtual_batch_ext`]. `shapes[h] =
/// (a_n_row_vars, b_n_row_vars, b_n_col_vars)`; `c_claims[h]` the incoming claims.
pub fn verify_matmul_virtual_batch_ext(
    shapes: &[(usize, usize, usize)],
    c_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &MatmulVirtualBatchProofExt,
) -> Option<Vec<(EvalClaim<E>, EvalClaim<E>)>> {
    if shapes.len() != c_claims.len() || shapes.is_empty() {
        return None;
    }
    let n_k_vars = shapes[0].1;
    for &(_, b_nr, _) in shapes {
        if b_nr != n_k_vars {
            return None; // all instances must share the contraction arity
        }
    }
    let sums: Vec<E> = c_claims.iter().map(|c| c.value).collect();
    let (k_point, a_finals, b_finals) =
        sumcheck_ext::verify_batch_instances_ext(&sums, n_k_vars, transcript, &proof.batch)?;
    let mut out = Vec::with_capacity(shapes.len());
    for (h, &(a_nr, _b_nr, b_nc)) in shapes.iter().enumerate() {
        if c_claims[h].point.len() != b_nc + a_nr {
            return None;
        }
        let (r_j, r_i) = c_claims[h].point.split_at(b_nc);
        let a_point: Vec<E> = k_point.iter().chain(r_i).copied().collect();
        let b_point: Vec<E> = r_j.iter().chain(k_point.iter()).copied().collect();
        out.push((EvalClaim { point: a_point, value: a_finals[h] }, EvalClaim { point: b_point, value: b_finals[h] }));
    }
    Some(out)
}

#[derive(Clone, Debug)]
pub struct MatmulPublicBProofExt {
    pub sumcheck: SumcheckExtProof,
    pub a_final: E,
}

/// Verifier for `prove_matmul_public_b_ext`: recomputes B's restriction from the
/// public base matrix and evaluates it at the (extension) sum-check point.
pub fn verify_matmul_public_b_ext(
    a_n_row_vars: usize,
    b: &Matrix<B>,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MatmulPublicBProofExt,
) -> Option<EvalClaim<E>> {
    if c_claim.point.len() != b.n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let (k_point, expected) = sumcheck_ext::verify_ext(c_claim.value, b.n_row_vars, &proof.sumcheck, transcript)?;
    let eq_bcol = eq_weights_ext(r_j);
    let n_k = 1usize << b.n_row_vars;
    let b_cols = 1usize << b.n_col_vars;
    let g: Vec<E> = (0..n_k).map(|k| (0..b_cols).fold(E::zero(), |s, j| s + eq_bcol[j] * lift(b.get(k, j)))).collect();
    let b_final = sumcheck_ext::eval_ext_mle(&g, &k_point);
    if expected != proof.a_final * b_final {
        return None;
    }
    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    Some(EvalClaim { point: a_point, value: proof.a_final })
}

#[derive(Clone)]
pub struct GenRopeProofExt {
    pub sumcheck: SumcheckExtProof,
    pub x_final: E,
    /// Masked port block (Part F); `None` in the clear form.
    pub masked: Option<crate::resident::reduce::masked_port::MaskedPort>,
}

pub fn gen_rope_weights(point: &[E], c: &[B], s: &[B]) -> Vec<E> {
    let eq = eq_weights_ext(point);
    (0..eq.len()).map(|i| eq[i] * lift(c[i]) + eq[i ^ 1] * lift(s[i ^ 1])).collect()
}

pub fn rope_weights_at(rho: &[E], k: &[E], c: &[B], s: &[B]) -> Option<E> {
    let n = rho.len();
    if n < 2 || k.len() != n || c.len() != 1usize << n || s.len() != 1usize << n {
        let w = gen_rope_weights(rho, c, s);
        return Some(sumcheck_ext::eval_ext_mle(&w, k));
    }
    let m = n / 2;
    let (rho_lo, rho_hi) = (eq_weights_ext(&rho[..m]), eq_weights_ext(&rho[m..]));
    let (k_lo, k_hi) = (eq_weights_ext(&k[..m]), eq_weights_ext(&k[m..]));
    let lo = 1usize << m;
    use crate::goldilocks::ext_mul as mu;
    let a_h: Vec<E> = (0..1usize << (n - m)).map(|h| mu(&rho_hi[h], &k_hi[h])).collect();
    let (a_lo, b_lo) = crate::goldilocks::rope_contract(&a_h, c, s, lo).ok()?;
    Some((0..lo).fold(E::zero(), |acc, l| {
        acc + mu(&rho_lo[l], &(mu(&k_lo[l], &a_lo[l]) + mu(&k_lo[l ^ 1], &b_lo[l])))
    }))
}

/// CC-44: explicit refusal name for an unmasked (clear) rope proof under
/// policy `0x07` (private profile) at statement version 6 (`0xF6` / `0xF7`).
pub const NAME_CLEAR_ROPE_V6_PRIVATE: &str =
    "clear rope proof under policy 0x07 at statement version 6";

thread_local! {

    static LAST_ROPE_REFUSAL: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test-only switch disabling the CC-44 clear-rope policy guard on this thread.
    static CLEAR_ROPE_GUARD_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn take_rope_refusal() -> Option<&'static str> {
    LAST_ROPE_REFUSAL.with(|c| c.take())
}

/// Record a named clear-rope refusal on this thread.
pub fn note_rope_refusal(name: &'static str) {
    LAST_ROPE_REFUSAL.with(|c| c.set(Some(name)));
}

/// Test-only RAII mutant guard that disables the CC-44 clear-rope policy guard on this thread.
#[cfg(any(test, feature = "test-support"))]
pub struct ClearRopeGuardOff(bool);

#[cfg(any(test, feature = "test-support"))]
impl ClearRopeGuardOff {
    pub fn on() -> Self {
        Self(CLEAR_ROPE_GUARD_OFF.with(|c| c.replace(true)))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for ClearRopeGuardOff {
    fn drop(&mut self) {
        CLEAR_ROPE_GUARD_OFF.with(|c| c.set(self.0));
    }
}

#[inline]
fn clear_rope_guard_disabled() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        CLEAR_ROPE_GUARD_OFF.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// CC-44 clear-rope policy screen: refuses a clear (unmasked) rope proof at
/// statement version 6 (`0xF6` or `0xF7`, via `is_v6zk`) under a private policy
/// (including `0x07`) with [`NAME_CLEAR_ROPE_V6_PRIVATE`]. Inert at every other
/// statement byte (`0x00`, `0x04`, `0xF4`, `0xF5`) and under the open policy
/// (`policy_private == false`).
pub fn check_clear_rope_policy(
    stmt_byte: u8,
    policy_private: bool,
    has_masked: bool,
) -> Result<(), &'static str> {
    if !clear_rope_guard_disabled()
        && zkml_verifier::fasr_next::is_v6zk(stmt_byte)
        && policy_private
        && !has_masked
    {
        return Err(NAME_CLEAR_ROPE_V6_PRIVATE);
    }
    Ok(())
}

/// Verifier: recompute the public weight vector, run the sum-check, check the
/// product, return the X-claim.
pub fn verify_gen_rope_chained_ext(
    n_vars: usize,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &GenRopeProofExt,
) -> Option<EvalClaim<E>> {
    let stmt = crate::resident::reduce::masked_port::statement_byte();
    let policy_private =
        crate::privacy_profile::active() != zkml_verifier::profile::Profile::Open;
    if let Err(name) = check_clear_rope_policy(stmt, policy_private, proof.masked.is_some()) {
        note_rope_refusal(name);
        eprintln!("[V6] REFUSED {name} (rope)");
        return crate::skel::v4port::named(name);
    }
    if y_claim.point.len() != n_vars || c.len() != (1usize << n_vars) || s.len() != (1usize << n_vars) {
        return None;
    }
    let (k_point, expected) = sumcheck_ext::verify_ext(y_claim.value, n_vars, &proof.sumcheck, transcript)?;
    let w_final = rope_weights_at(&y_claim.point, &k_point, c, s)?;
    if expected != w_final * proof.x_final {
        return None;
    }
    Some(EvalClaim { point: k_point, value: proof.x_final })
}

/// Verifier for `prove_sum_virtual_ext`. The all-ones MLE at `point` is 1, so
/// the reduced product equals `f(point)` directly.
pub fn verify_sum_virtual_ext(
    claimed_sum: B,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &SumcheckExtProof,
) -> Option<EvalClaim<E>> {
    let (point, expected) = sumcheck_ext::verify(claimed_sum, n_vars, proof, transcript)?;
    Some(EvalClaim { point, value: expected })
}

#[derive(Clone, Debug)]
pub struct BatchTwoProofExt {
    pub sumcheck: SumcheckExtProof,
    pub f_final: E,
}

/// Bind the claims a batched RLC combines BEFORE its challenge is squeezed.
///
/// Without this the reduction is not binding on its inputs: it accepts iff
/// `sum_i alpha^i (y_i - f(p_i)) = 0`, so a prover who sees `alpha` first solves
/// that single linear equation for one `y_i` (or one `p_i`), and in most cases
/// the reduction then emits a byte-IDENTICAL downstream claim. That destroys the
/// backward induction the commit-nothing design rests on ("output claim true =>
/// input claims true"). Demonstrated by execution across all three variants
/// here. The `*_final` scalars that carry claim values between reductions never
/// enter the transcript on their own: `verify_ext` absorbs only round
/// polynomials: so nothing else pins them.
pub fn absorb_eval_claims(transcript: &mut Transcript, claims: &[EvalClaim<E>]) {
    for c in claims {
        transcript.absorb_ext_slice(&c.point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&c.value));
    }
}

pub fn absorb_batch_claims(transcript: &mut Transcript, claims: &[(&[E], E)]) {
    for (point, value) in claims {
        transcript.absorb_ext_slice(point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&value));
    }
}

pub fn absorb_batch_finals(transcript: &mut Transcript, f_finals: &[E], g_finals: &[E]) {
    for (f, g) in f_finals.iter().zip(g_finals) {
        transcript.absorb_ext_slice(&[*f, *g]);
    }
}

/// Verifier for `prove_batch_two_ext`.
pub fn verify_batch_two_ext(
    n_vars: usize,
    p1: &[E],
    y1: E,
    p2: &[E],
    y2: E,
    transcript: &mut Transcript,
    proof: &BatchTwoProofExt,
) -> Option<EvalClaim<E>> {
    absorb_batch_claims(transcript, &[(p1, y1), (p2, y2)]);
    let alpha = challenge_goldilocks2(transcript);
    let target = y1 + alpha * y2;
    let (p3, expected) = sumcheck_ext::verify_ext(target, n_vars, &proof.sumcheck, transcript)?;
    let w_p3 = eq_eval_ext(p1, &p3) + alpha * eq_eval_ext(p2, &p3);
    if expected != w_p3 * proof.f_final {
        return None;
    }
    Some(EvalClaim { point: p3, value: proof.f_final })
}

#[derive(Clone, Debug)]
pub struct BatchTwoMultiProofExt {
    pub batch: crate::sumcheck_ext::BatchInstancesExtProof,
}

/// Verifier for [`prove_batch_two_multi_ext`]. Mirrors the prover's FS order:
/// draw each instance's `α_h` first (recomputing its target `y1+α_h·y2`), then
/// run the batched-instances verifier. The `w` operand is PUBLIC (eq structure),
/// so we additionally pin each `w_h(point)` to the batch's `f_final`: the
/// batched-instances check only ties the product `w_h·f_h`, so without this an
/// attacker could shift value between the two finals. Returns per-instance
/// reduced `f_h`-claims, or `None` on any mismatch.
pub fn verify_batch_two_multi_ext(
    n_vars: usize,
    claims: &[((&[E], E), (&[E], E))],
    transcript: &mut Transcript,
    proof: &BatchTwoMultiProofExt,
) -> Option<Vec<EvalClaim<E>>> {
    let m = claims.len();
    if m == 0 || proof.batch.f_finals.len() != m || proof.batch.g_finals.len() != m {
        return None;
    }
    let mut alphas = Vec::with_capacity(m);
    let mut targets = Vec::with_capacity(m);
    for ((_p1, y1), (_p2, y2)) in claims {
        absorb_batch_claims(transcript, &[(*_p1, *y1), (*_p2, *y2)]);
        let alpha = challenge_goldilocks2(transcript);
        targets.push(*y1 + alpha * *y2);
        alphas.push(alpha);
    }
    let (point, f_finals, g_finals) =
        sumcheck_ext::verify_batch_instances_ext(&targets, n_vars, transcript, &proof.batch)?;
    absorb_batch_finals(transcript, &f_finals, &g_finals);

    for h in 0..m {
        let ((p1, _), (p2, _)) = claims[h];
        let w_at = eq_eval_ext(p1, &point) + alphas[h] * eq_eval_ext(p2, &point);
        if w_at != f_finals[h] {
            return None;
        }
    }
    Some((0..m).map(|h| EvalClaim { point: point.clone(), value: g_finals[h] }).collect())
}

#[derive(Clone, Debug)]
pub struct BatchNMultiProofExt {
    pub batch: crate::sumcheck_ext::BatchInstancesExtProof,
}

/// Verifier for [`prove_batch_n_multi_ext`]. Mirrors the prover's FS order
/// exactly, then pins every public `w_h(point)`.
pub fn verify_batch_n_multi_ext(
    n_vars: usize,
    claims: &[&[EvalClaim<E>]],
    transcript: &mut Transcript,
    proof: &BatchNMultiProofExt,
) -> Option<Vec<EvalClaim<E>>> {
    let m = claims.len();
    if m == 0 || proof.batch.f_finals.len() != m || proof.batch.g_finals.len() != m {
        return None;
    }
    let mut alphas = Vec::with_capacity(m);
    let mut targets = Vec::with_capacity(m);
    for cs in claims {
        if cs.is_empty() {
            return None;
        }
        // Arity guard. The prover asserts it; `eq_eval_ext` only `debug_assert`s,
        // so in release a short claim point would silently zip-truncate. Host and
        // resident twins must reject identically: the resident twin already
        // asserts this, and host/resident asymmetry is a defect family this repo
        // has been bitten by repeatedly.
        if cs.iter().any(|c| c.point.len() != n_vars) {
            return None;
        }
        absorb_eval_claims(transcript, cs);
        let alpha = challenge_goldilocks2(transcript);
        let mut power = E::one();
        let mut target = E::zero();
        for c in cs.iter() {
            target += power * c.value;
            power *= alpha;
        }
        targets.push(target);
        alphas.push(alpha);
    }
    let (point, f_finals, g_finals) =
        sumcheck_ext::verify_batch_instances_ext(&targets, n_vars, transcript, &proof.batch)?;
    absorb_batch_finals(transcript, &f_finals, &g_finals);
    for (h, cs) in claims.iter().enumerate() {
        let mut w_at = E::zero();
        let mut power = E::one();
        for c in cs.iter() {
            w_at += power * eq_eval_ext(&c.point, &point);
            power *= alphas[h];
        }
        if w_at != f_finals[h] {
            return None;
        }
    }
    Some((0..m).map(|h| EvalClaim { point: point.clone(), value: g_finals[h] }).collect())
}

/// Verifier for `prove_batch_n_ext`.
pub fn verify_batch_n_ext(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &BatchTwoProofExt,
) -> Option<EvalClaim<E>> {
    verify_batch_n_core_ext(n_vars, claims, &proof.sumcheck, proof.f_final, transcript)
}

pub fn verify_batch_n_core_ext(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    sumcheck: &SumcheckExtProof,
    f_final: E,
    transcript: &mut Transcript,
) -> Option<EvalClaim<E>> {
    if claims.is_empty() {
        return None;
    }
    for c in claims {
        if c.point.len() != n_vars {
            return None;
        }
    }
    crate::profile::timed("sub.batch.absorb", || absorb_eval_claims(transcript, claims));
    let alpha = challenge_goldilocks2(transcript);
    let mut power = E::one();
    let mut target = E::zero();
    for c in claims {
        target += power * c.value;
        power *= alpha;
    }
    let (p, expected) = sumcheck_ext::verify_ext(target, n_vars, sumcheck, transcript)?;
    let wp = crate::profile::timed("sub.batch.eq", || {
        let mut wp = E::zero();
        let mut power = E::one();
        for c in claims {
            wp += power * eq_eval_ext(&c.point, &p);
            power *= alpha;
        }
        wp
    });
    if expected != wp * f_final {
        return None;
    }
    Some(EvalClaim { point: p, value: f_final })
}

// ---------------------------------------------------------------------------
// SLOT-COLLAPSE (#109 P2, wire v32): a fused claim batch reduced over `n`, not
// `n + n_slot_vars`.
// ---------------------------------------------------------------------------

/// A fused claim list `{(z_i ‖ bin(s_i) ‖ 0^pad, y_i)}` regrouped by its `n`-var
/// PREFIX: the distinct `z_k` in first-appearance order, and the
/// `points.len() × 2^n_slot_vars` matrix of slot values it already names
/// (`known[k << n_slot_vars | s]`). The holes are what
/// [`slot_collapse`] takes from the wire.
pub struct SlotLayout {
    pub points: Vec<Vec<E>>,
    pub known: Vec<Option<E>>,
}

impl SlotLayout {
    /// How many slot values the claims do NOT name: the wire's `extra` length.
    pub fn missing(&self) -> usize {
        self.known.iter().filter(|v| v.is_none()).count()
    }
}

/// [`SlotLayout`] of `claims` at arity `nv = n + n_slot_vars + pad`. `None` on
/// any shape a fused list cannot have: a wrong arity, a non-boolean slot bit, a
/// non-zero pad bit, a NONZERO claim on a filler slot, or the SAME
/// `(point, slot)` claimed at two values (the old RLC batch refused that with
/// probability `1 − 1/p²`; here it is a refusal).
///
/// **`n_live`: slots at or past it are ZERO FILLER** (#109 P6): known `0` at
/// every point, so they are never holes (a claim on one must say `0`). Sound for any
/// committed filler: a nonzero `f_s(z_k)` on a filler slot is one more nonzero
/// coefficient of `Δ_k`, refused at `ρ` exactly like a lie on a real slot, and
/// a filler that vanishes at every `z_k` changes no claim.
pub fn slot_layout(
    n: usize,
    n_slot_vars: usize,
    n_live: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
) -> Option<SlotLayout> {
    if claims.is_empty() || n + n_slot_vars > nv || n_live == 0 || n_live > 1usize << n_slot_vars {
        return None;
    }
    let ns = 1usize << n_slot_vars;
    let (mut points, mut known): (Vec<Vec<E>>, Vec<Option<E>>) = (Vec::new(), Vec::new());
    for c in claims {
        if c.point.len() != nv {
            return None;
        }
        let (z, hi) = c.point.split_at(n);
        let mut s = 0usize;
        for (j, b) in hi.iter().enumerate() {
            if j < n_slot_vars && b.is_one() {
                s |= 1 << j;
            } else if !b.is_zero() {
                return None;
            }
        }
        let k = match points.iter().position(|p| p.as_slice() == z) {
            Some(k) => k,
            None => {
                points.push(z.to_vec());
                known.extend((0..ns).map(|s| (s >= n_live).then(E::zero)));
                points.len() - 1
            }
        };
        match &mut known[(k << n_slot_vars) | s] {
            Some(v) if *v != c.value => return None,
            e => *e = Some(c.value),
        }
    }
    Some(SlotLayout { points, known })
}

/// **THE SLOT POINT `ρ` AND THE COLLAPSED CLAIMS**: the one transcript body
/// prover and verifier share. Absorbs every claim, then `extra` (the slot values
/// the claims did not name, row-major over `(k, s)`) under its own domain tag,
/// THEN squeezes `ρ ∈ GF(p²)^n_slot_vars`, and returns
/// `(ρ, {(z_k, Σ_s eq(ρ,s)·Y[k][s])})`.
///
/// **ORDER IS THE SOUNDNESS ARGUMENT.** The fused root was absorbed at staging,
/// so `ρ` follows every value it weighs. Squeezed any earlier, a prover who
/// knows `ρ` lies about one claimed slot and fixes `Σ_s eq(ρ,s)·Y[k][s]` back
/// up with a hole value: `the_slot_point_follows_every_value_it_weighs`
/// executes that forgery at both earlier positions.
pub fn slot_collapse(
    t: &mut Transcript,
    claims: &[EvalClaim<E>],
    layout: &SlotLayout,
    n_slot_vars: usize,
    extra: &[E],
) -> Option<(Vec<E>, Vec<EvalClaim<E>>)> {
    if extra.len() != layout.missing() {
        return None;
    }
    absorb_eval_claims(t, claims);
    t.absorb_bytes(b"zkml/claimbatch/slot-collapse/v1");
    for v in extra {
        t.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
    }
    let rho: Vec<E> = (0..n_slot_vars).map(|_| challenge_goldilocks2(t)).collect();
    let er = eq_weights_ext(&rho);
    let ns = 1usize << n_slot_vars;
    let mut holes = extra.iter();
    let collapsed = layout
        .points
        .iter()
        .enumerate()
        .map(|(k, z)| {
            let mut value = E::zero();
            for (s, &e) in er.iter().enumerate() {
                let y = match layout.known[k * ns + s] {
                    Some(y) => y,
                    None => *holes.next().expect("length checked above"),
                };
                value += e * y;
            }
            EvalClaim { point: z.clone(), value }
        })
        .collect();
    Some((rho, collapsed))
}

/// `r ‖ ρ ‖ 0^pad`: the fused-commitment point a collapsed batch reduces to.
pub fn slot_collapsed_point(r: &[E], rho: &[E], nv: usize) -> Vec<E> {
    let mut pt = [r, rho].concat();
    pt.resize(nv, E::zero());
    pt
}

/// Verifier of `stark::attn::ext::prove_batch_slots_collapsed_ext`.
///
/// Same claims, same commitment, one batch over `n` instead of `n + n_slot_vars`:
/// absorb the claims and the holes, squeeze `ρ` ([`slot_collapse`]), then
/// [`verify_batch_n_core_ext`] over the `points.len()` collapsed claims. Emits
/// the claim at [`slot_collapsed_point`], which the caller opens against the
/// fused root exactly as it opened the old batch's point.
///
/// # Soundness
///
/// Let `f_s` be the committed slot MLEs and suppose some claimed or hole value
/// `Y[k][s] ≠ f_s(z_k)`. Then `Δ_k(X) = Σ_s eq(X,s)·(Y[k][s] − f_s(z_k))` is a
/// NONZERO multilinear in `n_slot_vars` variables fixed before `ρ`, so
/// `Pr[Δ_k(ρ) = 0] ≤ n_slot_vars/p²` (Schwartz–Zippel). Otherwise the collapsed
/// claim on `g = Σ_s eq(ρ,s)·f_s` is false and the standard batch over `n`
/// accepts it with `≤ (m − 1)/p² + 2n/p²` (RLC, then sum-check). Total
/// `(n_slot_vars + m − 1 + 2n)/p²` against the old batch's
/// `(N − 1 + 2(n + n_slot_vars))/p²`: at the wexp block (`n_slot_vars` 3,
/// `m` 7, `N` 32) `(2n + 9)/p²` against `(2n + 37)/p²`: TIGHTER.
#[allow(clippy::too_many_arguments)]
pub fn verify_batch_slots_collapsed_ext(
    n: usize,
    n_slot_vars: usize,
    n_live: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
    extra: &[E],
    sumcheck: &SumcheckExtProof,
    f_final: E,
    transcript: &mut Transcript,
) -> Option<EvalClaim<E>> {
    let layout = slot_layout(n, n_slot_vars, n_live, nv, claims)?;
    let (rho, collapsed) = slot_collapse(transcript, claims, &layout, n_slot_vars, extra)?;
    let c = verify_batch_n_core_ext(n, &collapsed, sumcheck, f_final, transcript)?;
    Some(EvalClaim { point: slot_collapsed_point(&c.point, &rho, nv), value: c.value })
}

/// The evaluation point a chained (perm-reveal) lookup must emit its INPUT
/// claim at: squeezed from the transcript AFTER the whole `perm` reveal: and
/// the incoming out-claim: are absorbed. Identical construction to
/// [`crate::cast::post_reveal_point`] / [`crate::cast::absorb_claims_ext`], and
/// deliberately built out of those very helpers so the two reveal-based
/// arguments cannot drift apart.
///
/// See [`prove_lookup_chained_ext`] for why the caller's point is not usable.
pub fn post_reveal_lookup_point(
    transcript: &mut Transcript,
    out_claim: &EvalClaim<E>,
    n_vars: usize,
) -> Vec<E> {
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    crate::cast::post_reveal_point(transcript, n_vars)
}

pub(crate) fn verify_lookup_chained_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if proof.perm.len() != (1usize << n_vars) {
        return None;
    }
    if proof.perm.iter().any(|&p| p >= table.inputs.len() || p >= table.outputs.len()) {
        return None;
    }
    crate::lookup::absorb_perm(transcript, &proof.perm, table.inputs.len());
    let rho = post_reveal_lookup_point(transcript, out_claim, n_vars);
    let outputs_recomp: Vec<B> = proof.perm.iter().map(|&p| table.outputs[p]).collect();
    let values_recomp: Vec<B> = proof.perm.iter().map(|&p| table.inputs[p]).collect();
    if eval_base_at_ext(&outputs_recomp, &out_claim.point) != out_claim.value {
        return None;
    }
    let v_value = eval_base_at_ext(&values_recomp, &rho);
    Some(EvalClaim { point: rho, value: v_value })
}

pub type TableSpec<'a> = &'a dyn Fn(B) -> B;

/// Check a PROVER-SUPPLIED lookup table really is the public map it claims:
///
///  1. `outputs[j] == spec(inputs[j])` for every j: the check whose absence is
///     the forgery documented on [`verify_lookup_chained_ext`]. Recomputed here
///     from the table's OWN inputs, deliberately NOT by re-running any
///     table-construction helper the prover uses (a comparison against a
///     reference built by the code under test proves nothing).
///  2. `inputs` strictly increasing in canonical (`into_bigint`) order: the
///     order every table constructor in this repo emits
///     (`resident::mlp::sound::silu_table_for`,
///     `stark::layer_ext::canonical_attn_exp_table`,
///     `stark::mlp::faithful_ext::forward`). Strict increase means NO DUPLICATE
///     INPUTS, which is what makes the table a FUNCTION: the secondary hole
///     `lookup.rs`'s post-reveal fix deliberately left open. A table with one
///     input row appearing twice with two different outputs lets the prover
///     pick either output per occurrence; the gathered INPUT vector is the
///     honest one either way, so the emitted claim is honest at every point
///     including the post-reveal ρ, and the point move cannot see it. (Check 1
///     also happens to kill that particular shape, since only one of the two
///     outputs can equal `spec` of the shared input; the monotonicity check
///     kills it unconditionally, and is what a caller with a partial or coarse
///     spec is left relying on.)
///
///     It is also what makes "the alphabet" a well-defined object: one index
///     per input value: which is what [`tables_share_alphabet`] compares, and
///     what makes a mis-sorted or padded table a rejection rather than a silent
///     re-interpretation.
///  3. the two vectors have equal, non-zero length.
///
/// Note it does NOT constrain WHICH inputs are in the table. It does not need
/// to: the gathered `values` vector this argument emits a claim on is chained
/// onward to a committed anchor, so a table over a wrong alphabet simply fails
/// to gather the true values.
pub fn check_table_spec(table: &Table<B>, spec: TableSpec<'_>) -> bool {
    use ark_ff::PrimeField as _;
    if table.inputs.is_empty() || table.inputs.len() != table.outputs.len() {
        return false;
    }
    for j in 1..table.inputs.len() {
        if table.inputs[j - 1].into_bigint() >= table.inputs[j].into_bigint() {
            return false;
        }
    }
    for (&i, &o) in table.inputs.iter().zip(&table.outputs) {
        if spec(i) != o {
            return false;
        }
    }
    true
}

/// Do two tables index the SAME alphabet? A layer that joins a forward table
/// (`silu`) to a backward derivative table (`silu'`) should assert this: the two
/// gathers are of the SAME `gate` vector, so their input sets must agree, and
/// [`check_table_spec`] on each table says nothing about the other.
///
/// Honest accounting of what it adds: on a composition where BOTH lookups' gate
/// claims are subsequently batched into one claim on the gate buffer, a
/// derivative table over a wrong alphabet already fails downstream, because the
/// vector its perm gathers is then not the true `gate` and the batched claim
/// misses. This makes that an explicit, local rejection on a stated parameter
/// instead of a consequence of the caller's diamond happening to close: which
/// is what you want when the caller is being refactored, and is the difference
/// between a check and a coincidence.
pub fn tables_share_alphabet(a: &Table<B>, b: &Table<B>) -> bool {
    a.inputs == b.inputs
}

#[cfg(any(test, feature = "test-support"))]
pub fn verify_lookup_chained_ext_unbound_for_test(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Option<EvalClaim<E>> {
    verify_lookup_chained_ext(out_claim, n_vars, table, transcript, proof)
}

/// Verifier for [`prove_lookup_chained_ext`] that also BINDS THE TABLE:
/// [`check_table_spec`] against the public pointwise `spec`, then the exact
/// body of [`verify_lookup_chained_ext`].
///
/// Transcript-identical to [`verify_lookup_chained_ext`]: the table check
/// draws and absorbs nothing: so this is a drop-in replacement that needs no
/// prover-side change. (Absorbing the table would arguably be tidier, but it is
/// unnecessary once the table is a deterministic function of `inputs` and the
/// gathered inputs are pinned by the onward claim, and it would fork the
/// resident prover's byte order for no soundness gain.)
pub fn verify_lookup_chained_spec_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    spec: TableSpec<'_>,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if !check_table_spec(table, spec) {
        return None;
    }
    verify_lookup_chained_ext(out_claim, n_vars, table, transcript, proof)
}

#[derive(Clone, Debug)]
pub struct SoftmaxChainedProofExt {
    pub r: B,
    pub sum: B,
    pub sum_proof: SumcheckExtProof,
    pub batch: BatchTwoProofExt,
    pub lookup: ChainedLookupProof,
}

pub fn absorb_table(transcript: &mut Transcript, table: &Table<B>) {
    transcript.absorb_field_elements(&table.inputs);
    transcript.absorb_field_elements(&table.outputs);
}

pub fn verify_softmax_chained_ext(
    table: &Table<B>,
    n_s: usize,
    half_dim_log2: u32,
    p_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SoftmaxChainedProofExt,
) -> Option<EvalClaim<E>> {
    transcript.absorb_field_elements(&[proof.r, proof.sum]);
    absorb_table(transcript, table);
    if proof.r * proof.sum != B::one() {
        return None; // reciprocal identity, checked in base
    }
    let exp1_val = p_claim.value * lift(proof.sum);
    let exp2_claim = verify_sum_virtual_ext(proof.sum, n_s, transcript, &proof.sum_proof)?;
    let exp3_claim =
        verify_batch_two_ext(n_s, &p_claim.point, exp1_val, &exp2_claim.point, exp2_claim.value, transcript, &proof.batch)?;
    let scaled_claim = verify_lookup_chained_ext(&exp3_claim, n_s, table, transcript, &proof.lookup)?;
    // BIND THE EXP TABLE TO THE EXPONENTIAL (see the header above). `get` rather
    // than indexing keeps this independent of the perm range-check inside the
    // lookup verifier.
    let gathered: Vec<B> =
        proof.lookup.perm.iter().map(|&p| table.inputs.get(p).copied()).collect::<Option<Vec<B>>>()?;
    let want = crate::stark::layer_ext::canonical_attn_exp(&gathered)?;
    for (j, &p) in proof.lookup.perm.iter().enumerate() {
        if *table.outputs.get(p)? != want[j] {
            return None;
        }
    }
    let raw_claim = EvalClaim {
        point: scaled_claim.point,
        value: scaled_claim.value * lift(pow2::<B>(half_dim_log2 as i32)),
    };
    Some(raw_claim)
}

#[derive(Clone, Debug)]
pub struct AttnInnerProofExt {
    pub av: MatmulVirtualProofExt,
    pub softmax: SoftmaxChainedProofExt,
    pub qk: MatmulVirtualProofExt,
}

/// Verifier: mirror the extension-challenge walk, returning the (q, kᵀ, v)
/// claims for the caller to check against the committed anchors.
pub fn verify_attention_inner_ext(
    table: &Table<B>,
    n_dim_vars: usize,
    n_s_vars: usize,
    half_dim_log2: u32,
    o_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnInnerProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, EvalClaim<E>)> {
    let (p_claim, v_claim) = verify_matmul_virtual_ext(0, n_s_vars, n_dim_vars, o_claim, transcript, &proof.av)?;
    let scores_claim = verify_softmax_chained_ext(table, n_s_vars, half_dim_log2, &p_claim, transcript, &proof.softmax)?;
    let (q_claim, kt_claim) = verify_matmul_virtual_ext(0, n_dim_vars, n_s_vars, &scores_claim, transcript, &proof.qk)?;
    Some((q_claim, kt_claim, v_claim))
}
