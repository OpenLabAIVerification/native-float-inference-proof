use crate::committed_cast_lean::{eq_weights_ext, lift, Slot};
use crate::committed_cast_logup::{verify_logup_virtual_ext, LogupInstVirtual};
use crate::committed_requant_skeleton as sk;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::{One, Zero};

pub use crate::committed_requant_skeleton::{QCap, RemForm, ReqParams, DEPLOYED};

pub fn committed_requant_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedRequantOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_REQUANT") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_COMMITTED_REQUANT={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CREQ_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_requant_on`]. RAII ,
/// dropping it restores the environment's answer.
///
/// Thread-local rather than `set_var` because the suite runs in parallel and an
/// environment mutation is process-global: two tests disagreeing about the
/// protocol would be a flake, not a failure. Same precedent as
/// [`crate::committed_wide_exp::CommittedWideExpOverride`].
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedRequantOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedRequantOverride {
    pub fn on(v: bool) -> Self {
        let prev = CREQ_OVERRIDE.with(|c| c.replace(Some(v)));
        CommittedRequantOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        CREQ_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedRequantOverride {
    fn drop(&mut self) {
        CREQ_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub fn requant_ftree_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = RequantFtreeOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_REQUANT_FTREE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_REQUANT_FTREE={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static FTREE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`requant_ftree_on`]. RAII, and
/// thread-local for the reason [`CommittedRequantOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct RequantFtreeOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl RequantFtreeOverride {
    pub fn on(v: bool) -> Self {
        let prev = FTREE_OVERRIDE.with(|c| c.replace(Some(v)));
        RequantFtreeOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        FTREE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for RequantFtreeOverride {
    fn drop(&mut self) {
        FTREE_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub const QUERIES: usize = zkml_verifier::sound_inference::MIN_PCS_QUERIES;

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// The three columns the ARGUMENT adds to the skeleton's encoding. The skeleton
/// lays out what has to be range-checked; these three exist only so that every
/// `(f, g)` factor of the zero-check is affine in committed columns.
#[derive(Clone, Debug)]
pub struct ArgLayout {
    pub base: sk::ReqLayout,
    /// `q` as a signed field element: the column the attention claim opens
    /// against. `q = (1 − 2·sgn_q)·|q|` is C2; the sign–magnitude limbs are
    /// what the LogUp ranges, and a pointwise product of a sign column and a
    /// recomposition is not an MLE the verifier can evaluate from openings.
    pub q_col: usize,
    /// `pt = t·t_inv`, the is-NONZERO indicator of `t` (see the module doc).
    pub pt_col: usize,
    /// `wt = (1 − pt)·|q|`, so the tie pin is degree 2.
    pub wt_col: usize,
    pub n_cols: usize,
}

pub fn arg_layout(p: &ReqParams) -> ArgLayout {
    let base = sk::layout(p);
    let q_col = base.n_cols;
    let n_cols = base.n_cols + 3;
    ArgLayout { base, q_col, pt_col: q_col + 1, wt_col: q_col + 2, n_cols }
}

/// The skeleton group labels this argument reads, spelled once.
pub const G_Q: &str = "q";
pub const G_M: &str = "m=|r|";
pub const G_T: &str = "t=D-2|r|";
/// Stacked zero-check slots, padded to a power of two. Six constraint stars ,
/// see [`slot_fg`]: and two pads.
///
/// The stacked sum-check runs over `n_vars + log2(N_ZC_SLOTS)` variables, so the
/// padding is not free: one extra folding round over vectors twice as long. Six
/// is the minimum star cover of the nine degree-2 products, computed by hand and
/// checked by `the_zero_check_covers_every_quadratic_product`; getting to four
/// would need a constraint to disappear, not a regrouping.
pub const N_ZC_SLOTS: usize = 8;

/// Which of the [`N_ZC_SLOTS`] carry a constraint. The last two are pads.
const SLOT_ACTIVE: [bool; N_ZC_SLOTS] = [true, true, true, true, true, true, false, false];

/// Is this parameter set one the ARGUMENT can host?
///
/// [`QCap::Loose`] is refused: its `uniq_slack` column is tied by the skeleton's
/// checker but by no constraint here, and an untied column is one that is paid
/// for and proves nothing. [`RemForm::TwoSided`] is refused because it has no
/// `sgn_r` and therefore cannot host the deployed tie rule: the skeleton says so
/// and leaves it UNPINNED.
///
/// `wrap_closed_by_cap` is the clause that makes the committed FIELD identity the
/// INTEGER one; without it the `k·p` alias is back and the argument is unsound,
/// so it is checked here rather than assumed from `QCap::Tight`.
pub fn argument_supported(p: &ReqParams) -> bool {
    p.supported()
        && p.qcap == QCap::Tight
        && p.rem == RemForm::SignMag
        && p.wrap_closed_by_cap()
        && p.out_frac <= crate::stark::requant_ext::MAX_OUT_FRAC
}

pub fn attn_params(out_frac: u32, d_ceiling: u128) -> Option<ReqParams> {
    if d_ceiling == 0 {
        return None;
    }
    let d_max_bits = 128 - (d_ceiling - 1).leading_zeros();
    let p = ReqParams {
        out_frac,
        d_max_bits,
        range_bits: DEPLOYED.range_bits,
        rem: RemForm::SignMag,
        qcap: QCap::Tight,
    };
    argument_supported(&p).then_some(p)
}

// ---------------------------------------------------------------------------
// The merged range table
// ---------------------------------------------------------------------------

/// The `μ` multiplier that tags a sub-table of width `b`. `0` is reserved for
/// the alphabet fold [`crate::committed_cast_lean::slot_tag`] uses and which the
/// requant has none of, so the first range width is 1: same numbering, so a
/// reader comparing the two files is not comparing two conventions.
pub fn width_tag(widths: &[u32], b: u32) -> u64 {
    1 + widths.iter().position(|&x| x == b).expect("width registered") as u64
}

/// The merged LogUp table: one `μ`-tagged sub-table per distinct limb width the
/// slot list actually uses.
///
/// **`μ` is drawn from GF(p²), and that is a soundness requirement.** A witness
/// value `col + μ·tag` colliding with a table row `v + μ·tag'` it does not equal
/// is one linear relation in `μ`, so the bad-`μ` set has at most `|table|`
/// elements: unchanged by the field `μ` is drawn from, because every root is a
/// quotient of base-field differences. Over GF(p) the error is `|table|/p`:
/// at the deployed widths `|table| = 2^16 + 2^15 + 2 = 98 306`, i.e. **2^-47.4**,
/// which would be the binding soundness term of the whole proof (Ligero at
/// `T = 241` and Fiat–Shamir are both 2^-100). Over GF(p²) it is `|table|/p²` =
/// **2^-111.4**. `committed_cast_logup.rs`'s block comment above
/// `verify_logup_virtual_ext` carries the derivation and the reason the bound
/// does not scale with `N`; `committed_cast_lean` runs the base-field form at
/// 2^-48 and is not on a shipping path.
pub fn merged_table(p: &ReqParams, mu: E) -> Vec<E> {
    let (sl, widths) = active_slots(p);
    let mut tbl: Vec<E> = Vec::new();
    for &b in &widths {
        if !sl.iter().any(|s| matches!(s, Slot::Range(_, x) | Slot::Pad(x) if *x == b)) {
            continue;
        }
        let tag = mu * lift(B::from(width_tag(&widths, b)));
        tbl.extend((0u64..1u64 << b).map(|v| lift(B::from(v)) + tag));
    }
    tbl
}

/// The (virtual) LogUp witness value of one slot at one point, from openings of
/// the committed columns. Shared by the verifier's reconstruction and: through
/// [`lookup_witness`]: by the prover's per-element build, so the range slots and
/// the recomposition cannot disagree.
pub fn slot_value_from_opens(widths: &[u32], s: Slot, mu: E, opens: &[E]) -> E {
    match s {
        Slot::Fold => unreachable!("the requant has no alphabet, only ranges"),
        Slot::Range(c, b) => opens[c] + mu * lift(B::from(width_tag(widths, b))),
        Slot::Pad(b) => mu * lift(B::from(width_tag(widths, b))),
    }
}

/// The full LogUp witness vector, `slots · n` long and GF(p²)-valued.
pub fn lookup_witness(p: &ReqParams, cols: &[Vec<B>], mu: E) -> Vec<E> {
    let (sl, widths) = active_slots(p);
    let n = cols[0].len();
    let mut w = Vec::with_capacity(sl.len() * n);
    for &s in &sl {
        for i in 0..n {
            let v = match s {
                Slot::Fold => unreachable!(),
                Slot::Range(c, b) => lift(cols[c][i]) + mu * lift(B::from(width_tag(&widths, b))),
                Slot::Pad(b) => mu * lift(B::from(width_tag(&widths, b))),
            };
            w.push(v);
        }
    }
    w
}

// ---------------------------------------------------------------------------
// Recomposition and the public denominator
// ---------------------------------------------------------------------------

/// A limb group's value at a point, from the openings of its limb columns.
/// Affine, so this is the same number the pointwise recomposition's MLE takes.
pub fn recompose_at(lay: &ArgLayout, opens: &[E], label: &str) -> E {
    let (_, base, ws) =
        lay.base.groups.iter().find(|(l, _, _)| *l == label).expect("group registered");
    let (mut acc, mut sh) = (E::zero(), 0u32);
    for (j, &b) in ws.iter().enumerate() {
        acc += lift(pow2::<B>(sh as i32)) * opens[base + j];
        sh += b;
    }
    acc
}

/// `D̃(point)`: the MLE of the PUBLIC per-row denominator vector, which is
/// constant along the column bits. Closed form, `O(rows)`, and derived from the
/// verifier's own `d_int` rather than opened from anything the prover wrote.
///
/// The index layout is the reveal path's: `i = row·cols + col`, so the column
/// variables are the LOW half of the point and the row variables the high half ,
/// the same convention `committed_wide_exp::scaled_claim` uses for `s_max`.
pub fn denom_at(n_col_vars: usize, d_int: &[u128], point: &[E]) -> E {
    let eqr = eq_weights_ext(&point[n_col_vars..]);
    d_int.iter().zip(&eqr).map(|(&d, &w)| w * lift(B::from(d as u64))).sum()
}

// ---------------------------------------------------------------------------
// The constraint system
// ---------------------------------------------------------------------------

pub fn slot_fg(lay: &ArgLayout, opens: &[E], nu: &[E; 10], d_at: E) -> [(E, E); N_ZC_SLOTS] {
    let two = lift(B::from(2u64));
    let m = recompose_at(lay, opens, G_M);
    let mq = recompose_at(lay, opens, G_Q);
    let t = recompose_at(lay, opens, G_T);
    let sq = opens[lay.base.sgn_q_col];
    let sr = opens[lay.base.sgn_col.expect("SignMag")];
    let ti = opens[lay.base.tie_inv_col.expect("SignMag")];
    let iz = E::one() - opens[lay.pt_col];
    [
        (opens[lay.q_col], -nu[1] * d_at),
        (sr, two * nu[1] * m + nu[4] * (sr - E::one())),
        (sq, two * nu[2] * mq + nu[3] * (sq - E::one())),
        (t, -nu[6] * ti),
        (iz, nu[7] * t - nu[8] * mq),
        (opens[lay.wt_col], nu[9] * (sq - sr)),
        (E::zero(), E::zero()),
        (E::zero(), E::zero()),
    ]
}

/// The AFFINE half of the constraint system, evaluated at `τ` from openings.
///
/// A constraint that is affine in the committed columns contributes
/// `Σ_i eq(τ,i)·A(i) = Ã(τ)` to the stacked sum, and `Ã(τ)` is a fixed linear
/// combination of MLE evaluations: folding it through a sum-check buys nothing.
/// Same discharge `committed_wide_exp::D1_OPENS` performs, and the same binding:
/// every opening is checked against the commitment
/// [`absorb_statement`] bound BEFORE `τ` was squeezed, and only then is this
/// value folded into the sum-check's target.
pub fn affine_at(lay: &ArgLayout, opens: &[E], nu: &[E; 10], d_at: E) -> E {
    let two = lift(B::from(2u64));
    let m = recompose_at(lay, opens, G_M);
    let mq = recompose_at(lay, opens, G_Q);
    let t = recompose_at(lay, opens, G_T);
    nu[1] * (opens[lay.base.z_col] - m)
        + nu[2] * (opens[lay.q_col] - mq)
        + nu[5] * (t + two * m - d_at)
        + nu[6] * opens[lay.pt_col]
        + nu[8] * opens[lay.wt_col]
}

// ---------------------------------------------------------------------------
// The proof and the transcript
// ---------------------------------------------------------------------------

/// Which lookup argument discharges the merged range check. The two arms prove
/// the SAME statement: the `slots · n` virtual witness is covered by the merged
/// table: and hand back the same `(ζ, w(ζ))`, so everything downstream of the
/// lookup is arm-independent. What differs is the bill: the LogUp arm
/// materialises, commits and four-times-opens the helper `h = 1/(α − w)` and
/// REVEALS the `|table|`-long multiplicity vector; the tree takes no inverse,
/// commits no helper and COMMITS the multiplicities.
///
/// Selected by [`requant_ftree_on`] on both sides: see that flag's doc for why
/// the verifier refuses the arm it did not ask for.
pub enum RequantLookup {
    Logup(LogupInstVirtual),
    FTree(crate::logup_ftree_verify::FTreeVirtualProof),
}

impl RequantLookup {
    pub fn is_ftree(&self) -> bool {
        matches!(self, RequantLookup::FTree(_))
    }
}

pub struct CommittedRequantProof {
    pub col_comms: Vec<LigeroCommitment>,
    pub lookup: RequantLookup,
    /// Every column at the lookup's reduced point: these ARE the lookup's
    /// witness, reconstructed.
    pub open_lk: Vec<E>,
    pub open_lk_proof: Vec<LigeroProofExt>,
    /// Every column at `τ`, for the affine half.
    pub open_tau: Vec<E>,
    pub open_tau_proof: Vec<LigeroProofExt>,
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    /// Every column at the zero-check's reduced point.
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// `q` at the incoming attention claim's point.
    pub q_at: E,
    /// ONE opening on the as-built arm, NONE on the fused one: a `Vec` for
    /// the reason `CommittedWideExpProof`'s `*_proof` fields are (wire v34).
    pub q_at_proof: Vec<LigeroProofExt>,
    /// `z` at the emitted numerator claim's point.
    pub z_at: E,
    pub z_at_proof: Vec<LigeroProofExt>,
    /// **THE FUSED ARM** ([`requant_fused`]), `wire::VERSION` 34. `Some` iff
    /// the run hides activations; then `col_comms` is ONE hiding root, every
    /// `*_proof` vector is EMPTY, and the `3·n_cols + 2` column claims are
    /// discharged by one batch and one opening: see [`FusedRequantArm`].
    pub fused: Option<FusedRequantArm>,
}

pub struct FusedRequantArm {
    pub batch: crate::resident::reduce::BatchClaimsProof,
    pub open: LigeroProofExt,
}

/// Does this head run the FUSED arm? The statement's privacy (`private`,
/// `hiding.weights() || hiding.x0()`) AND its activation class
/// (`HidingPolicy::ACTIVATIONS`): both DERIVED on each side, neither read off
/// the proof. Fused iff hiding: the fusion is what makes hiding cost one pad
/// per head instead of `n_cols`, and off the class nothing moves (byte- and
/// transcript-identical to v31's arm but for the two `Vec` length prefixes and
/// the `None` tag).
///
/// `ponytail:` fusion is keyed to the hiding class, not to its own flag. An
/// `open` run that wanted the fusion's size win alone would need a separate
/// knob; none runs the committed requant today.
pub fn requant_fused(private: bool, acts: bool) -> bool {
    private && acts
}

/// Slot variables of the fused commitment: the layout's `n_cols` padded to a
/// power of two (14 → 16, so 4 at [`DEPLOYED`]). The filler slots are zero and
/// no claim point ever selects one.
pub fn fused_slot_vars(p: &ReqParams) -> usize {
    arg_layout(p).n_cols.next_power_of_two().trailing_zeros() as usize
}

/// The width the fusion is committed at: `n_vars` + slot bits, zero-extended
/// at the TOP to the first width a hiding pad is legal at
/// (`committed_rowscale::n_pad_vars`, `fused_col_n_vars_at`'s idiom). At the
/// reference head that is 18 + 4 = 22 and the extension is 0; at the gate
/// fixture it is what lets a short head keep a hiding promise at all.
pub fn fused_n_vars(p: &ReqParams, n_vars: usize) -> usize {
    let base = n_vars + fused_slot_vars(p);
    base + crate::committed_rowscale::n_pad_vars(base, QUERIES, true)
}

/// A claim on column `c` at `z`, as a claim on the fusion: `[z ‖ bin(c) ‖ 0…]`
/// at [`fused_n_vars`]. ONE body for both parties.
pub fn fused_claim(p: &ReqParams, z: &[E], c: usize, value: E) -> EvalClaim<E> {
    let mut point = crate::committed_wide_exp::fused_point(z, c, fused_slot_vars(p));
    point.resize(fused_n_vars(p, z.len()), E::zero());
    EvalClaim { point, value }
}

/// The fused MESSAGE: columns slot-major, zero-filled to `2^fused_n_vars`.
/// ONE body for the prover and the positional gate.
pub fn fused_message(p: &ReqParams, cols: &[Vec<B>], n_vars: usize) -> Vec<B> {
    let len = 1usize << fused_n_vars(p, n_vars);
    let mut msg = Vec::with_capacity(len);
    for c in cols {
        msg.extend_from_slice(c);
    }
    msg.resize(len, B::zero());
    msg
}

pub const DOMAIN_TAG: &[u8] = b"zkml/committed-requant/signmag/v1";

/// Absorb the public statement. Both sides call it identically, before any
/// challenge is squeezed: so `μ`, `ν` and `τ` all range over data that is
/// already bound.
#[allow(clippy::too_many_arguments)]
pub fn absorb_statement(
    transcript: &mut Transcript,
    p: &ReqParams,
    n_row_vars: usize,
    n_col_vars: usize,
    d_int: &[u128],
    comms: &[LigeroCommitment],
    pcs: &LigeroPcs,
) {
    transcript.absorb_bytes(DOMAIN_TAG);
    transcript.absorb_bytes(&p.out_frac.to_le_bytes());
    transcript.absorb_bytes(&p.d_max_bits.to_le_bytes());
    transcript.absorb_bytes(&p.range_bits.to_le_bytes());
    transcript.absorb_bytes(&[p.rem as u8, p.qcap as u8]);
    transcript.absorb_bytes(&(n_row_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(n_col_vars as u32).to_le_bytes());
    let d: Vec<B> = d_int.iter().map(|&x| B::from(x as u64)).collect();
    transcript.absorb_field_elements(&d);
    for cm in comms {
        pcs.absorb_commitment_root(cm, transcript);
    }
}

/// The RLC coefficients and the affine-discharge point, squeezed AFTER the
/// columns and the lookup are bound.
pub fn challenges(transcript: &mut Transcript, n_vars: usize) -> ([E; 10], Vec<E>) {
    let nu0 = challenge_goldilocks2(transcript);
    let mut nu = [E::one(); 10];
    for k in 1..10 {
        nu[k] = nu[k - 1] * nu0;
    }
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    (nu, tau)
}

// ---------------------------------------------------------------------------
// MUTATION SWITCHES (tests only)
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Drop the `t = D − 2|r|` range slots: the remainder bound's teeth.
    pub static MUT_DROP_T_RANGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the `|q|` range slots: the magnitude cap that closes the `k·p` alias.
    pub static MUT_DROP_Q_RANGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop C9, the ties-toward-zero pin.
    pub static MUT_DROP_TIE_PIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub fn mutf(#[allow(unused)] which: u8) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        return match which {
            0 => MUT_DROP_T_RANGE.with(|c| c.get()),
            1 => MUT_DROP_Q_RANGE.with(|c| c.get()),
            2 => MUT_DROP_TIE_PIN.with(|c| c.get()),
            _ => false,
        };
    }
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

/// The slot list the argument actually runs, with the mutation switches applied.
/// Re-padded to a power of two, because `prove_logup_virtual_ext` requires it.
pub fn active_slots(p: &ReqParams) -> (Vec<Slot>, Vec<u32>) {
    let (sl, widths) = sk::slots(p);
    if !mutf(0) && !mutf(1) {
        return (sl, widths);
    }
    let lay = sk::layout(p);
    let group_cols = |label: &str| -> std::ops::Range<usize> {
        let (_, base, ws) =
            lay.groups.iter().find(|(l, _, _)| *l == label).expect("group registered");
        *base..*base + ws.len()
    };
    let t_cols = group_cols(G_T);
    let q_cols = group_cols(G_Q);
    let mut out: Vec<Slot> = sl
        .into_iter()
        .filter(|s| match s {
            Slot::Range(c, _) => {
                !(mutf(0) && t_cols.contains(c)) && !(mutf(1) && q_cols.contains(c))
            }
            _ => true,
        })
        .collect();
    let pad = widths[0];
    while !out.len().is_power_of_two() {
        out.push(Slot::Pad(pad));
    }
    (out, widths)
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

/// Verify one committed softmax requant block.
///
/// Returns the emitted numerator claim: the same object
/// [`crate::stark::requant_ext::verify_softmax_requant_matrix_ext`] returns, at a
/// point squeezed the same way, so the caller's chain is unchanged.
///
/// **Every value the verifier uses is DERIVED or CHECKED.** `d_int` and the
/// parameters are the caller's; `D̃` at three points is computed in closed form
/// from `d_int`; the merged table is built by the verifier from `p` and its own
/// `μ`; every column value entering a constraint is a PCS opening checked
/// against a root absorbed before the challenge that chose the point. The only
/// scalars read out of the proof are `zc_f`/`zc_g`, and both are re-derived from
/// the openings and compared.
#[allow(clippy::too_many_arguments)]
pub fn verify_committed_requant(
    p: &ReqParams,
    n_row_vars: usize,
    n_col_vars: usize,
    d_int: &[u128],
    d_field: &[B],
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &CommittedRequantProof,
    // **IS THIS RUN PRIVATE?**: the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
    // `HidingPolicy::ACTIVATIONS`, off the statement (`AttnPublic::
    // hide_activations`). With `private` it selects the fused arm
    // ([`requant_fused`]).
    acts: bool,
) -> Option<EvalClaim<E>> {
    // ---- (1) PUBLIC PARAMETERS. This is where the `k·p` alias dies. ---------
    if !argument_supported(p) {
        return None;
    }
    let rows = 1usize << n_row_vars;
    let n_vars = n_row_vars + n_col_vars;
    let lay = arg_layout(p);
    // The ARM is derived, never read: a proof whose shape is the other arm's is
    // refused here, before anything is absorbed.
    let fused = requant_fused(private, acts);
    if proof.fused.is_some() != fused {
        return None;
    }
    let mut sink = if fused { ReqSink::Fused(Vec::new()) } else { ReqSink::Direct };
    if proof.col_comms.len() != if fused { 1 } else { lay.n_cols }
        || d_int.len() != rows
        || d_field.len() != rows
        || attn_claim.point.len() != n_vars
    {
        return None;
    }
    // `D ≤ 2^d_max_bits` is what `wrap_closed_by_cap` was evaluated at, so it is
    // not enough for it to hold of the SHAPE: it must hold of these numbers.
    // `denominators_ok` also ties the field form to the integer form; they are
    // two independent inputs.
    let d_ceiling = 1u128 << p.d_max_bits;
    if !crate::stark::requant_ext::denominators_ok(d_int, d_field, d_ceiling) {
        return None;
    }

    let pcs = LigeroPcs { queries: QUERIES };
    absorb_statement(transcript, p, n_row_vars, n_col_vars, d_int, &proof.col_comms, &pcs);

    // ---- (2) THE MERGED RANGE LOOKUP ---------------------------------------
    let mu = challenge_goldilocks2(transcript);
    let (sl, widths) = active_slots(p);
    let table = merged_table(p, mu);
    let lk_vars = n_vars + sl.len().trailing_zeros() as usize;
    // The arm is a PROTOCOL choice, not the prover's: refuse the one this
    // process did not ask for. Both arms are sound, but accepting whichever
    // arrives makes the weaker of any future pair reachable for free.
    if proof.lookup.is_ftree() != requant_ftree_on() {
        return None;
    }
    let (pt_b, want_w_b) = match &proof.lookup {
        RequantLookup::Logup(inst) => {
            verify_logup_virtual_ext(&table, lk_vars, &pcs, transcript, inst)?
        }
        RequantLookup::FTree(f) => {
            let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
            let hide_m =
                crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
            crate::logup_ftree_verify::verify_ftree_virtual(
                &table, lk_vars, &pcs, transcript, f, hide_m,
            )?
        }
    };
    drop(table);
    let lk_lo = pt_b[..n_vars].to_vec();
    if !sink.all(p, &pcs, &proof.col_comms, &lk_lo, &proof.open_lk, &proof.open_lk_proof, transcript)
    {
        return None;
    }
    // Rebuild the lookup witness's MLE at `pt_b` from the constituents. There is
    // no separate folded column that could disagree with the columns it is the
    // fold of.
    let eqhi = eq_weights_ext(&pt_b[n_vars..]);
    let mut got = E::zero();
    for (j, &s) in sl.iter().enumerate() {
        got += eqhi[j] * slot_value_from_opens(&widths, s, mu, &proof.open_lk);
    }
    if got != want_w_b {
        return None;
    }

    // ---- (3) THE AFFINE HALF, BY OPENING AT τ ------------------------------
    let (nu, tau) = challenges(transcript, n_vars);
    if !sink.all(p, &pcs, &proof.col_comms, &tau, &proof.open_tau, &proof.open_tau_proof, transcript)
    {
        return None;
    }
    let d_tau = denom_at(n_col_vars, d_int, &tau);
    let target = -affine_at(&lay, &proof.open_tau, &nu, d_tau);

    // ---- (4) THE STACKED ZERO-CHECK ----------------------------------------
    let (zpt, zprod) =
        verify3_ext(target, n_vars + N_ZC_SLOTS.trailing_zeros() as usize, &proof.zc, transcript)?;
    let zlo = zpt[..n_vars].to_vec();
    if !sink.all(p, &pcs, &proof.col_comms, &zlo, &proof.open_zc, &proof.open_zc_proof, transcript)
    {
        return None;
    }
    let d_zlo = denom_at(n_col_vars, d_int, &zlo);
    let fg = slot_fg(&lay, &proof.open_zc, &nu, d_zlo);
    let zeqhi = eq_weights_ext(&zpt[n_vars..]);
    let eq_tau = eq_point(&tau, &zlo);
    let (mut fv, mut gv, mut wv) = (E::zero(), E::zero(), E::zero());
    for j in 0..N_ZC_SLOTS {
        if !SLOT_ACTIVE[j] || (j == 5 && mutf(2)) {
            continue;
        }
        wv += zeqhi[j] * eq_tau;
        fv += zeqhi[j] * fg[j].0;
        gv += zeqhi[j] * fg[j].1;
    }
    if fv != proof.zc_f || gv != proof.zc_g || zprod != wv * fv * gv {
        return None;
    }

    // ---- (5) THE ATTENTION CLAIM TIE ---------------------------------------
    // `attn = q·2^-out_frac`, exactly the reveal path's clause, against a
    // committed `q` instead of a derived one.
    if !sink.one(p, &pcs, &proof.col_comms, lay.q_col, &attn_claim.point, proof.q_at, &proof.q_at_proof, transcript)
    {
        return None;
    }
    let inv_f = lift(pow2::<B>(-(p.out_frac as i32)));
    if proof.q_at * inv_f != attn_claim.value {
        return None;
    }

    // ---- (6) THE EMITTED NUMERATOR CLAIM -----------------------------------
    // The incoming claim is absorbed before the point that authorises the
    // outgoing one is squeezed: the reveal arm's `absorb` did the same for `z`
    // and `d_int`, and here `z` is committed instead.
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_claim.value));
    transcript.absorb_ext_slice(&attn_claim.point);
    let rho = crate::stark::requant_ext::post_reveal_point(transcript, n_vars);
    if !sink.one(p, &pcs, &proof.col_comms, lay.base.z_col, &rho, proof.z_at, &proof.z_at_proof, transcript)
    {
        return None;
    }
    // ---- (7) THE FUSED DISCHARGE: one batch, one opening (no-op as built). --
    if let ReqSink::Fused(claims) = sink {
        let f = proof.fused.as_ref()?;
        let fnv = fused_n_vars(p, n_vars);
        let c = crate::resident::reduce::verify_batch_claims(fnv, &claims, transcript, &f.batch)?;
        if !pcs.verify_ext(
            &LigeroCommitment::with_hiding(proof.col_comms[0].root, true),
            &c.point,
            c.value,
            &f.open,
            fnv,
            transcript,
        ) {
            return None;
        }
    }
    Some(EvalClaim { point: rho, value: proof.z_at * inv_f })
}

/// **WHERE A COLUMN CLAIM GOES**: `committed_wide_exp::WexpSink`'s seam, for
/// the requant. As built a claim is discharged where it is raised, by
/// `verify_ext` against its column's own root; fused, the SAME call ABSORBS the
/// claimed value and records an [`EvalClaim`] on the fusion ([`fused_claim`]),
/// and the list is discharged once, at the end of the head. One method for both
/// arms keeps them raising the same claims in the same order.
enum ReqSink {
    Direct,
    Fused(Vec<EvalClaim<E>>),
}

impl ReqSink {
    /// Every column at `point`.
    #[allow(clippy::too_many_arguments)]
    fn all(
        &mut self,
        p: &ReqParams,
        pcs: &LigeroPcs,
        comms: &[LigeroCommitment],
        point: &[E],
        vals: &[E],
        proofs: &[LigeroProofExt],
        transcript: &mut Transcript,
    ) -> bool {
        match self {
            ReqSink::Direct => open_all(pcs, comms, point, vals, proofs, point.len(), transcript),
            ReqSink::Fused(claims) => {
                if vals.len() != arg_layout(p).n_cols || !proofs.is_empty() {
                    return false;
                }
                absorb_claimed(transcript, vals);
                claims.extend(vals.iter().enumerate().map(|(c, &v)| fused_claim(p, point, c, v)));
                true
            }
        }
    }

    /// Column `col` at `point`.
    #[allow(clippy::too_many_arguments)]
    fn one(
        &mut self,
        p: &ReqParams,
        pcs: &LigeroPcs,
        comms: &[LigeroCommitment],
        col: usize,
        point: &[E],
        val: E,
        proofs: &[LigeroProofExt],
        transcript: &mut Transcript,
    ) -> bool {
        match self {
            ReqSink::Direct => {
                proofs.len() == 1
                    && pcs.verify_ext(&comms[col], point, val, &proofs[0], point.len(), transcript)
            }
            ReqSink::Fused(claims) => {
                if !proofs.is_empty() {
                    return false;
                }
                absorb_claimed(transcript, &[val]);
                claims.push(fused_claim(p, point, col, val));
                true
            }
        }
    }
}

/// The fused arm's claimed values, absorbed WHERE THEY ARE RAISED: so every
/// later challenge ranges over values already bound, as it does on the
/// as-built arm, whose `verify_ext` absorbs its opening. ONE body for both
/// parties.
pub fn absorb_claimed(transcript: &mut Transcript, vals: &[E]) {
    let flat: Vec<B> = vals.iter().flat_map(crate::goldilocks::ext_coords).collect();
    transcript.absorb_field_elements(&flat);
}

/// Check one opening per column at a shared point. Both list lengths are checked
///: `open` and `open_proof` are two independent fields, and checking one while
/// indexing the other with the same `c` was a reachable panic in the lean cast
/// (`exposure_2_a_short_opening_list_panics_the_committed_verifier`).
#[allow(clippy::too_many_arguments)]
fn open_all(
    pcs: &LigeroPcs,
    comms: &[LigeroCommitment],
    point: &[E],
    vals: &[E],
    proofs: &[LigeroProofExt],
    n_vars: usize,
    transcript: &mut Transcript,
) -> bool {
    if vals.len() != comms.len() || proofs.len() != comms.len() {
        return false;
    }
    for (c, cm) in comms.iter().enumerate() {
        if !pcs.verify_ext(cm, point, vals[c], &proofs[c], n_vars, transcript) {
            return false;
        }
    }
    true
}

fn eq_point(tau: &[E], p: &[E]) -> E {
    tau.iter()
        .zip(p)
        .map(|(&t, &x)| t * x + (E::one() - t) * (E::one() - x))
        .fold(E::one(), |a, b| a * b)
}

// ---------------------------------------------------------------------------
// The honest witness
// ---------------------------------------------------------------------------

/// The [`ArgLayout::n_cols`] committed columns of one block.
pub struct ReqArgWitness {
    pub cols: Vec<Vec<B>>,
}

/// Build the honest witness, by EXTENDING
/// [`crate::committed_requant_skeleton::build_witness`] rather than restating it.
///
/// That is the whole reason this returns `Option` with no diagnosis of its own:
/// every refusal: a limb one bit short, an over-cap quotient, a `z` outside
/// `(p−1)/2`: is the skeleton's, so the argument cannot be built over an
/// encoding the skeleton would have refused.
///
/// `z` is the scaled numerator the reveal arm reveals; `d` the public per-row
/// denominator; `cols_per_row` the row stride.
pub fn build_witness(
    p: &ReqParams,
    z: &[i128],
    d: &[u128],
    cols_per_row: usize,
) -> Option<ReqArgWitness> {
    if !argument_supported(p) {
        return None;
    }
    let base = sk::build_witness(p, z, d, cols_per_row)?;
    let lay = arg_layout(p);
    let mut cols: Vec<Vec<B>> = base
        .cols
        .iter()
        .map(|c| c.iter().map(|&v| crate::stark::requant_ext::embed_i128(v)).collect())
        .collect();
    debug_assert_eq!(cols.len(), lay.base.n_cols);

    let (_, q_base, q_ws) =
        lay.base.groups.iter().find(|(l, _, _)| *l == G_Q).expect("q group");
    let (_, t_base, t_ws) =
        lay.base.groups.iter().find(|(l, _, _)| *l == G_T).expect("t group");
    let mut q_col = Vec::with_capacity(z.len());
    let mut pt_col = Vec::with_capacity(z.len());
    let mut wt_col = Vec::with_capacity(z.len());
    for i in 0..z.len() {
        let recompose = |bse: usize, ws: &[u32]| -> u128 {
            let (mut acc, mut sh) = (0u128, 0u32);
            for (j, &b) in ws.iter().enumerate() {
                acc |= (base.cols[bse + j][i] as u128) << sh;
                sh += b;
            }
            acc
        };
        let mq = recompose(*q_base, q_ws);
        let t = recompose(*t_base, t_ws);
        let sgn_q = base.cols[lay.base.sgn_q_col][i];
        let q = if sgn_q == 1 { -(mq as i128) } else { mq as i128 };
        // `pt = t·t_inv` is the is-NONZERO indicator, and it is computed from the
        // SAME `t_inv` column the skeleton wrote, not from `t != 0`: a witness
        // whose `t_inv` is wrong must fail C6/C7 rather than be repaired here.
        let ti = (base.cols[lay.base.tie_inv_col.expect("SignMag")][i] as u128) % sk::P_U128;
        let pt = (t % sk::P_U128) * ti % sk::P_U128;
        let iz = (sk::P_U128 + 1 - pt) % sk::P_U128;
        let wt = iz * (mq % sk::P_U128) % sk::P_U128;
        q_col.push(crate::stark::requant_ext::embed_i128(q));
        pt_col.push(B::from(pt as u64));
        wt_col.push(B::from(wt as u64));
    }
    cols.push(q_col);
    cols.push(pt_col);
    cols.push(wt_col);
    debug_assert_eq!(cols.len(), lay.n_cols);
    Some(ReqArgWitness { cols })
}

pub fn zc_columns_materialized(
    p: &ReqParams,
    lay: &ArgLayout,
    cols: &[Vec<B>],
    n_col_vars: usize,
    d_int: &[u128],
    nu: &[E; 10],
    tau: &[E],
) -> (Vec<E>, Vec<E>, Vec<E>) {
    use rayon::prelude::*;
    let _ = p;
    let n = cols[0].len();
    let per_row = 1usize << n_col_vars;
    let eq_tau = eq_weights_ext(tau);
    // READ HERE, ON THE CALLING THREAD. `mutf` is backed by a `thread_local`, so
    // a rayon worker reads the default `false` and the C9 mutation hook stops
    // firing: the gate would go GREEN for the worst possible reason. Hoisting
    // the read is what keeps it reachable from inside the parallel body.
    let drop_tie_pin = mutf(2);
    // An inactive (or mutated-out) slot's three entries are zero, which is what
    // the preallocation already holds: so the pad costs a branch and no write.
    let mut w = vec![E::zero(); N_ZC_SLOTS * n];
    let mut f = vec![E::zero(); N_ZC_SLOTS * n];
    let mut g = vec![E::zero(); N_ZC_SLOTS * n];
    w.par_iter_mut().zip(f.par_iter_mut()).zip(g.par_iter_mut()).enumerate().for_each(
        |(t, ((wt, ft), gt))| {
            let (j, i) = (t / n, t % n);
            if !SLOT_ACTIVE[j] || (j == 5 && drop_tie_pin) {
                return;
            }
            let cv: Vec<E> = cols.iter().map(|c| lift(c[i])).collect();
            let d_at = lift(B::from(d_int[i / per_row] as u64));
            let fg = slot_fg(lay, &cv, nu, d_at);
            *wt = eq_tau[i];
            *ft = fg[j].0;
            *gt = fg[j].1;
        },
    );
    (w, f, g)
}

/// [`zc_columns_materialized`] read one element at a time, for the prover's
/// `prove3_ext_stacked` (#109 P3): `(live, at)` with `at(i) = (w, [(f, g); slot])`
/// at stacked index `j·n + i`; a `!live` slot (the two pads, and slot 5 under the
/// C9 hook) is zeroed by the consumer. One `cv` per element instead of one per
/// (slot, element). `mutf(2)` is read HERE, on the calling thread, for the same
/// `thread_local` reason as the materialised body.
/// `zc_rows_is_zc_columns_element_for_element` is the gate.
pub fn zc_rows<'a>(
    lay: &'a ArgLayout,
    cols: &'a [Vec<B>],
    n_col_vars: usize,
    d_int: &'a [u128],
    nu: &'a [E; 10],
    tau: &[E],
) -> ([bool; N_ZC_SLOTS], impl Fn(usize) -> (E, [[E; 2]; N_ZC_SLOTS]) + Sync + 'a) {
    let eq_tau = eq_weights_ext(tau);
    let mut live = SLOT_ACTIVE;
    if mutf(2) {
        live[5] = false;
    }
    let at = move |i: usize| {
        let cv: Vec<E> = cols.iter().map(|c| lift(c[i])).collect();
        let d_at = lift(B::from(d_int[i >> n_col_vars] as u64));
        (eq_tau[i], slot_fg(lay, &cv, nu, d_at).map(|(f, g)| [f, g]))
    };
    (live, at)
}
