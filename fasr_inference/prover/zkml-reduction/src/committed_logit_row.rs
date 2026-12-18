use ark_ff::{Field, One, Zero};

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcsExt};
use crate::logup_ftree_verify::{
    verify_ftree_shared_with, FTreeSharedTableProof, FTreeSideProof, SharedBlockSides,
    SHARED_ALPHA_INSTANCES,
};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// The prover's arm under rule LR-1 (spec v1.3.1 10.16): hiding weights force the
/// committed arm. A test override still wins, so a test can build the refused proof.
pub fn prover_arm(weights_hide: bool) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = CommittedLogitRowOverride::get() {
        return v;
    }
    weights_hide || committed_logit_row_on()
}

/// Env knob: `0` (default, today's plaintext rows) or `1` (committed).
///
/// Same shape as [`crate::committed_rowscale::committed_rowscale_on`] and for
/// the same reason: it is a protocol ARM selector, absorbed nowhere and read by
/// both parties, so a prover and a verifier on different arms produce different
/// proof SHAPES which the arm screen refuses by name. **Panics on anything
/// else**, because silently reading an unknown string as "off" would let a
/// deployment believe the unembedding is closed when it is published.
pub fn committed_logit_row_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = CommittedLogitRowOverride::get() {
        return v;
    }
    // THROUGH THE PROFILE SHIM, not `std::env::var`: this is a bundle flag
    // (`zkml_verifier::profile`), and a reader that goes straight to the
    // environment cannot be reached by a profile.
    match crate::privacy_profile::var("ZKML_COMMITTED_LOGIT_ROW") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_LOGIT_ROW={other:?} is not a known logit-row commitment arm \
                 (expected 0 or 1)"
            ),
        },
    }
}

// ---------------------------------------------------------------------------
// THE SHAPE
// ---------------------------------------------------------------------------

/// Bits per limb of the argmax difference, and therefore the range table's
/// width: `{0, …, 2^LOGIT_LIMB_BITS − 1}`.
pub const LOGIT_LIMB_BITS: u32 = 15;
/// How many limbs a difference is cut into.
pub const LOGIT_LIMBS: usize = 4;

pub const LOGIT_DIFF_BITS: u32 = LOGIT_LIMB_BITS * LOGIT_LIMBS as u32;

/// Variables of the range table.
pub const fn range_table_vars() -> usize {
    LOGIT_LIMB_BITS as usize
}

/// Domain tag for the range argument. The verifier is HANDED nothing about this
/// table: it is `{0, …, 2^LOGIT_LIMB_BITS − 1}`, fixed by a compiled-in
/// constant: so what binds before α is the constant itself.
pub const LOGIT_RANGE_TAG: &[u8] = b"zkml/logit-row-range/v1";

/// Slot variables: `1` mantissa slot + `LOGIT_LIMBS` limb slots, rounded up.
pub const N_SLOT_VARS: usize = 3;
/// Slot of the mantissa column.
pub const SLOT_MANTISSA: usize = 0;
/// First limb slot. The limbs are the UPPER HALF of the slot cube, so they form
/// a sub-cube and the lookup's witness tie is ONE claim at `[ζ_w ‖ 1]`.
pub const SLOT_LIMB0: usize = 1 << (N_SLOT_VARS - 1);

/// `⌈log2 R⌉`, the variables indexing the claimed positions. `R = 1` gets ONE
/// variable, not zero: a Ligero message is `2^k ≥ 2` and every point in this
/// module is built by concatenation, so a zero-width half would have to be
/// special-cased in six places.
pub fn n_row_idx_vars(r: usize) -> usize {
    r.max(2).next_power_of_two().trailing_zeros() as usize
}

/// The committed message's full arity.
pub fn n_vars(n_vocab_vars: usize, r: usize, n_pad_vars: usize) -> usize {
    n_vocab_vars + n_row_idx_vars(r) + N_SLOT_VARS + n_pad_vars
}

/// **THE SHAPE, ONCE.** Both sides build it from the STATEMENT (`R`, the
/// vocabulary width) and the derived hiding bit: never from the proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogitRowDims {
    pub n_vocab_vars: usize,
    pub n_r_vars: usize,
    pub n_pad_vars: usize,
}

impl LogitRowDims {
    /// From the public shape and the derived hiding bit.
    pub fn new(n_vocab_vars: usize, r: usize, queries: usize, hide: bool) -> Self {
        let n_r_vars = n_row_idx_vars(r);
        LogitRowDims {
            n_vocab_vars,
            n_r_vars,

            n_pad_vars: crate::committed_rowscale::n_pad_vars(
                n_vocab_vars + n_r_vars + N_SLOT_VARS,
                queries,
                hide,
            ),
        }
    }
    /// Variables below the slot half: `[v ‖ i]`.
    pub fn n_low_vars(&self) -> usize {
        self.n_vocab_vars + self.n_r_vars
    }
    /// Full arity of the committed message.
    pub fn n_vars(&self) -> usize {
        self.n_low_vars() + N_SLOT_VARS + self.n_pad_vars
    }
    /// Arity of the lookup's witness: the limb sub-cube.
    pub fn n_witness_vars(&self) -> usize {
        self.n_low_vars() + N_SLOT_VARS - 1
    }
    /// One slot's stride.
    pub fn slot_len(&self) -> usize {
        1usize << self.n_low_vars()
    }
    /// A claim point in the MANTISSA slot at the low point `low`.
    pub fn point_mantissa(&self, low: &[E]) -> Vec<E> {
        let mut z = low.to_vec();
        z.extend(std::iter::repeat_n(E::zero(), N_SLOT_VARS));
        z.resize(self.n_vars(), E::zero());
        z
    }
    /// A claim point in the LIMB half at the low point `low`, the two free slot
    /// coordinates taken from `y2`.
    pub fn point_limbs(&self, low: &[E], y2: &[E]) -> Vec<E> {
        let mut z = low.to_vec();
        z.extend_from_slice(y2);
        z.push(E::one());
        z.resize(self.n_vars(), E::zero());
        z
    }
    /// The witness-side tie's point: the lookup's own `ζ_w` lives on the limb
    /// sub-cube, so the claim on the commitment is that point with the slot's
    /// high bit set.
    pub fn point_witness(&self, zeta_w: &[E]) -> Vec<E> {
        let mut z = zeta_w.to_vec();
        z.push(E::one());
        z.resize(self.n_vars(), E::zero());
        z
    }
    /// The boolean point of entry `(i, v)` in the mantissa slot: where a
    /// declared maximum is tied.
    pub fn point_entry(&self, i: usize, v: usize) -> Vec<E> {
        let bits = |x: usize, n: usize| {
            (0..n).map(move |j| if (x >> j) & 1 == 1 { E::one() } else { E::zero() })
        };
        let low: Vec<E> =
            bits(v, self.n_vocab_vars).chain(bits(i, self.n_r_vars)).collect();
        self.point_mantissa(&low)
    }
}

// ---------------------------------------------------------------------------
// THE TWO PUBLIC POLYNOMIALS
// ---------------------------------------------------------------------------

pub fn geom_point(base: E, n: usize) -> Option<(E, Vec<E>)> {
    let mut prod = E::one();
    let mut y = Vec::with_capacity(n);
    let mut b = base;
    for _ in 0..n {
        let e = b + E::one();
        if e.is_zero() {
            return None;
        }
        prod *= e;
        y.push(b * e.inverse()?);
        b = b * b;
    }
    Some((prod, y))
}

/// The limb reconstruction's weights `2^(LOGIT_LIMB_BITS·j)`, as an evaluation
/// point over the two free slot coordinates.
pub fn limb_point() -> Option<(E, Vec<E>)> {
    let base = crate::resident::reduce::lift(crate::wide::pow2::<B>(LOGIT_LIMB_BITS as i32));
    geom_point(base, N_SLOT_VARS - 1)
}

/// **THE PREFIX INDICATOR'S MLE**: `Σ_{v < t} eq(ζ, v)`, in `O(n)`.
///
/// This is the `[v < t_i]` term of `d`: what makes the predicate FIRST-max-wins
/// rather than any-max-wins: and the verifier computes it for itself from `t`,
/// which is in the statement. `O(2^n_vocab_vars)` would defeat the point of
/// taking the row off the wire.
pub fn prefix_lt_mle(zeta: &[E], t: usize) -> E {
    let mut acc = E::zero();
    let mut suffix = E::one();
    for j in (0..zeta.len()).rev() {
        let z = zeta[j];
        if (t >> j) & 1 == 1 {
            acc += suffix * (E::one() - z);
            suffix *= z;
        } else {
            suffix *= E::one() - z;
        }
    }
    acc
}

/// Public vocabulary indicator MLE: `sum_{v < vocab} eq(zeta, v)` in `O(n)`.
///
/// When `vocab >= 2^zeta.len()` (legacy `0x04`/`0xF4`/`0xF5` full-row range or toy shapes
/// narrower than `128,256`), every boolean index is in range so the indicator is identically `1`.
/// Note that [`prefix_lt_mle`] returns `0` when `t == 2^n`, so callers covering the full cube
/// must use this helper instead of passing `1 << n` directly to `prefix_lt_mle`.
pub fn vocab_indicator_mle(zeta: &[E], vocab: usize) -> E {
    if zeta.len() < usize::BITS as usize && vocab >= (1usize << zeta.len()) {
        E::one()
    } else {
        prefix_lt_mle(zeta, vocab)
    }
}

/// `Σ_i eq(ζ_i, i)·c_i`: the declared maxima's MLE over the row axis, and
/// `Σ_i eq(ζ_i, i)·lt_{t_i}(ζ_v)`: the prefix indicator's. Both PUBLIC, both
/// `O(R · n_vocab_vars)`, and both are what the reconstruction check at `ξ`
/// subtracts.
pub fn public_diff_terms(zeta: &[E], max: &[B], response: &[usize], d: LogitRowDims) -> (E, E) {
    let (zv, zi) = zeta.split_at(d.n_vocab_vars);
    let eq_i = crate::goldilocks::eq_weights(zi);
    let mut c_at = E::zero();
    let mut lt_at = E::zero();
    for (i, (&c, &t)) in max.iter().zip(response).enumerate() {
        c_at += eq_i[i] * crate::resident::reduce::lift(c);
        lt_at += eq_i[i] * prefix_lt_mle(zv, t);
    }
    (c_at, lt_at)
}

// ---------------------------------------------------------------------------
// THE PROVER'S MESSAGE
// ---------------------------------------------------------------------------

/// The `LOGIT_LIMBS` limbs of one difference, or a LOUD failure.
///
/// `d < 0` is a FORGERY: the caller claimed a token that is not the row's
/// argmax: and it must stay expressible, or the negative gates cannot show the
/// verifier refusing it (the same reason `prove_resident_head_sound` takes the
/// output claim as a parameter). It produces the low `LOGIT_DIFF_BITS` of the
/// value, which is not a decomposition of the field element the verifier
/// reconstructs, so the check at `ξ` refuses it.
///
/// `d ≥ 2^LOGIT_DIFF_BITS` is an HONEST OVERFLOW: a real logit spread past the
/// bound: and it PANICS with the value, because the honest prover has no
/// multiplicity to build and a silent fallback would be a proof of something
/// weaker. See [`LOGIT_DIFF_BITS`].
pub fn limbs_of(d: i128) -> [u64; LOGIT_LIMBS] {
    let bound = 1i128 << LOGIT_DIFF_BITS;
    assert!(
        d < bound,
        "Argmax difference {d} exceeds the public bound 2^{LOGIT_DIFF_BITS}. Check w_unemb_frac."
    );
    let u = d.rem_euclid(bound) as u64;
    std::array::from_fn(|j| (u >> (LOGIT_LIMB_BITS * j as u32)) & ((1u64 << LOGIT_LIMB_BITS) - 1))
}

/// A signed mantissa as a field element.
fn signed(m: i128) -> B {
    if m < 0 {
        -B::from((-m) as u64)
    } else {
        B::from(m as u64)
    }
}

/// At `0xF6` / `0xF7` (`is_v6zk(stmt)`), every pad cell `v in [range, 2^n_vocab_vars)` of
/// every claimed row must be zero, else `NAME_ARGMAX_LC_NONZERO_PAD` (CC-66). Inert when
/// `range == 2^n_vocab_vars` (`0x04`/`0xF4`/`0xF5` or toy shapes narrower than `128,256`).
pub fn check_pad_cells_zero(rows: &[B], stmt: u8, n_vocab_vars: usize) -> Result<(), &'static str> {
    use crate::skel::v4v::head_argmax_lc as lc;
    if n_vocab_vars >= usize::BITS as usize {
        return Err(lc::NAME_ARGMAX_LC_PAD);
    }
    let vocab = 1usize << n_vocab_vars;
    if rows.len() % vocab != 0 {
        return Err(lc::NAME_ARGMAX_LC_PAD);
    }
    let range = crate::resident::head::sound::argmax_range_at(stmt, n_vocab_vars);
    if range < vocab {
        for row in rows.chunks_exact(vocab) {
            if n_vocab_vars == lc::LC_N_VOCAB_VARS {
                lc::pad_cells_zero_gate(row, n_vocab_vars)?;
            } else if row[range..vocab].iter().any(|x| !x.is_zero()) {
                return Err(lc::NAME_ARGMAX_LC_NONZERO_PAD);
            }
        }
    }
    Ok(())
}

pub fn concat_message_checked_at(
    stmt: u8,
    rows: &[B],
    rf_out: &[B],
    frac: u32,
    response: &[usize],
    d: LogitRowDims,
) -> Result<(Vec<B>, Vec<B>), &'static str> {
    use crate::skel::v4v::head_argmax_lc::{NAME_ARGMAX_LC_NONZERO_PAD, NAME_ARGMAX_LC_PAD};

    if d.n_vocab_vars >= usize::BITS as usize {
        return Err(NAME_ARGMAX_LC_PAD);
    }
    let vocab = 1usize << d.n_vocab_vars;
    let r = response.len();
    if rows.len() != r * vocab || rf_out.len() != r {
        return Err("logit row: shape mismatch in concat_message");
    }
    let range = crate::resident::head::sound::argmax_range_at(stmt, d.n_vocab_vars);
    if response.iter().any(|&t| t >= range) {
        return Err(NAME_ARGMAX_LC_PAD);
    }
    check_pad_cells_zero(rows, stmt, d.n_vocab_vars)?;
    let n = d.slot_len();
    let mut msg = vec![B::zero(); n << (N_SLOT_VARS + d.n_pad_vars)];
    let mut max = Vec::with_capacity(r);
    for (i, (&t, &rf)) in response.iter().zip(rf_out).enumerate() {
        let m = crate::resident::head::sound::decoded_row(
            &rows[i * vocab..(i + 1) * vocab],
            rf,
            frac,
        )
        .ok_or("logit row: row did not decode at frac")?;
        if range < vocab && m[range..vocab].iter().any(|&x| x != 0) {
            return Err(NAME_ARGMAX_LC_NONZERO_PAD);
        }
        let c = *m.get(t).ok_or(NAME_ARGMAX_LC_PAD)?;
        max.push(signed(c));
        for (v, &x) in m[..range].iter().enumerate() {
            let at = i * vocab + v;
            msg[at] = signed(x);
            let limbs = limbs_of(c - x - i128::from(v < t));
            for (j, &l) in limbs.iter().enumerate() {
                msg[(SLOT_LIMB0 + j) * n + at] = B::from(l);
            }
        }
    }
    Ok((msg, max))
}

/// [`concat_message`] at an explicit statement byte `stmt` (`None` on any refusal).
pub fn concat_message_at(
    stmt: u8,
    rows: &[B],
    rf_out: &[B],
    frac: u32,
    response: &[usize],
    d: LogitRowDims,
) -> Option<(Vec<B>, Vec<B>)> {
    concat_message_checked_at(stmt, rows, rf_out, frac, response, d).ok()
}

pub fn concat_message(
    rows: &[B],
    rf_out: &[B],
    frac: u32,
    response: &[usize],
    d: LogitRowDims,
) -> Option<(Vec<B>, Vec<B>)> {
    concat_message_at(active_lr_stmt_byte(), rows, rf_out, frac, response, d)
}

/// The lookup's witness: the limb sub-cube, lifted. A borrow of the message
/// rather than a rebuild: the limbs ARE the committed column here, and the
/// virtual seam's "public affine map" is the identity.
pub fn range_witness(msg: &[B], d: LogitRowDims) -> Vec<E> {
    let n = d.slot_len();
    msg[SLOT_LIMB0 * n..(SLOT_LIMB0 + LOGIT_LIMBS) * n]
        .iter()
        .map(|&x| crate::resident::reduce::lift(x))
        .collect()
}

/// The public range table `{0, …, 2^LOGIT_LIMB_BITS − 1}`, lifted. Only the
/// PROVER builds it; the verifier evaluates its MLE in `O(n_t)` through
/// [`crate::committed_rowscale::identity_mle`], which is the same closed form
/// and the same table family.
pub fn range_table() -> Vec<E> {
    (0..1u64 << range_table_vars())
        .map(|j| crate::resident::reduce::lift(B::from(j)))
        .collect()
}

/// The arm's soundness floor, screened on BOTH sides
/// (`fix-one-grep-for-siblings`): the shared-α bound over this shape's witness
/// and table, against [`crate::hash_pcs::MIN_SOUNDNESS_BITS`]. Public-shape
/// arithmetic, identical for prover and verifier.
pub fn soundness_bits(d: LogitRowDims) -> f64 {
    crate::logup_ftree_verify::shared_alpha_soundness_bits(
        &[d.n_witness_vars()],
        range_table_vars(),
    )
}

/// Does this shape clear the floor?
pub fn shape_clears_the_floor(d: LogitRowDims) -> bool {
    soundness_bits(d) >= crate::hash_pcs::MIN_SOUNDNESS_BITS
}

// ---------------------------------------------------------------------------
// THE PROOF, AND THE VERIFIER
// ---------------------------------------------------------------------------

/// Number of independent masked head FT instances (`2`, matching `SHARED_ALPHA_INSTANCES`).
pub const HEAD_FT_INSTANCES_V6: usize = SHARED_ALPHA_INSTANCES;

/// Wire payload of the masked head limb range FT (tag `2`, `0xF5` only, `OE-X1H`),
/// carrying zero clear `m_at`, `root_p/q`, or `a0..b1` top children. Exact `0xF6` private
/// refuses tag `2` by `NAME_ARGMAX_LC_ARM_WIRE`: it needs tag `3` (see [`LogitRowFt::ArgmaxLc`]).
pub struct CommittedLogitRowMasked {
    pub root: zkml_verifier::Root,
    pub max: Vec<B>,
    pub rho_at: E,
    pub xi_at: E,
    pub ft: [crate::fasr_next::ft_stack::RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6],
    pub batch: crate::resident::reduce::BatchClaimsProof,
    pub open: crate::hash_pcs::LigeroProofExt,
}

/// Range-lookup arm inside [`CommittedLogitRowProof`]: tag `1` clear FT (`0x04` / `0xF4`),
/// tag `2` masked head FT (`0xF5` only, `OE-X1H`), or tag `3` argmax-LC (exact `0xF6` private,
/// `R = 1`, Lemma `ZL12-R1`). Exact `0xF6` private refuses tags 0/1/2, and every other byte
/// refuses tag 3, both by `NAME_ARGMAX_LC_ARM_WIRE`.
pub enum LogitRowFt {
    Clear {
        /// The lookup's witness side, one per independent α.
        sides: [FTreeSideProof; SHARED_ALPHA_INSTANCES],
        /// …and the table half it shares.
        shared: FTreeSharedTableProof,
    },
    /// Two independent masked RTIE-form fraction trees bound into `OE-X1H` at `O_end`.
    Masked([crate::fasr_next::ft_stack::RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6]),
    /// Tag 3, exact `0xF6` private `R = 1` only: the same masked head FT as tag `2`, with 0 clear
    /// `max`/`rho_at`/`xi_at` on the wire. The argmax closes by `LC-r` at `O_end` and `LC-z` here.
    ArgmaxLc(Box<[crate::fasr_next::ft_stack::RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6]>),
}

/// **THE COMMITTED LOGIT ROWS**, everything the plaintext rows are replaced by.
pub struct CommittedLogitRowProof {
    /// The commitment over the mantissas and the argmax limbs. Absorbed where
    /// the rows were; the HIDING BIT IS NOT ON THIS WIRE and the auditor
    /// rebuilds it from `w_unemb_c.hide`.
    pub root: zkml_verifier::Root,

    pub max: Vec<B>,
    /// `M̃(r_v ‖ y_ρ)`: the ρ-fold of the rows at the vocabulary challenge, as
    /// ONE evaluation of the committed column. The tie's claimed sum is
    /// `C_ρ ·` this, and this is pinned by the batch and the opening.
    pub rho_at: E,
    /// `M̃(ξ)`: the mantissa half of the limb reconstruction at the squeezed
    /// point. The limb half is DERIVED from it and the public terms, so only one
    /// of the two is declared.
    pub xi_at: E,
    /// Clear (`0x04`/`0xF4`, tag `1`), masked (`0xF5`, tag `2`) or argmax-LC (exact `0xF6`, tag `3`)
    /// limb range FT.
    pub ft: LogitRowFt,
    /// `R + 3 + 2` (clear), `R + 3` (masked) or exactly 1 (`LC-z`, tag 3) claims on one commitment,
    /// reduced to one point.
    pub batch: crate::resident::reduce::BatchClaimsProof,
    /// ONE opening. `k = 1`, so the hiding pad is nowhere near
    /// [`crate::hash_pcs::K_MAX_OPENINGS`].
    pub open: crate::hash_pcs::LigeroProofExt,
}

impl From<CommittedLogitRowMasked> for CommittedLogitRowProof {
    fn from(m: CommittedLogitRowMasked) -> Self {
        Self {
            root: m.root,
            max: m.max,
            rho_at: m.rho_at,
            xi_at: m.xi_at,
            ft: LogitRowFt::Masked(m.ft),
            batch: m.batch,
            open: m.open,
        }
    }
}

impl CommittedLogitRowProof {
    /// True iff this proof carries the tag `2` masked head FT arm.
    pub fn is_masked(&self) -> bool {
        matches!(self.ft, LogitRowFt::Masked(_))
    }

    /// True iff this proof carries the tag `3` argmax-LC head FT arm.
    pub fn is_argmax_lc(&self) -> bool {
        matches!(self.ft, LogitRowFt::ArgmaxLc(_))
    }

    /// Borrow the 2 masked head FT instances if this proof is on the tag `2` masked arm.
    pub fn as_masked_ft(&self) -> Option<&[crate::fasr_next::ft_stack::RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6]> {
        match &self.ft {
            LogitRowFt::Masked(ft) => Some(ft),
            LogitRowFt::Clear { .. } | LogitRowFt::ArgmaxLc(_) => None,
        }
    }

    /// Borrow the 2 masked head FT instances if this proof is on the tag `3` argmax-LC arm.
    pub fn as_argmax_lc_ft(&self) -> Option<&[crate::fasr_next::ft_stack::RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6]> {
        match &self.ft {
            LogitRowFt::ArgmaxLc(ft) => Some(ft),
            LogitRowFt::Clear { .. } | LogitRowFt::Masked(_) => None,
        }
    }
}

fn active_lr_stmt_byte() -> u8 {
    let b = crate::resident::reduce::masked_port::statement_byte();
    if b != 0 {
        b
    } else if let Some(s) = crate::skel::sb13().and_then(|s| s.get(8).copied()).filter(|&x| x != 0) {
        s
    } else {
        crate::skel::stmt_version()
    }
}

/// **THE ARGMAX RANGE ARGUMENT AND THE ONE OPENING**, run at the END of the
/// head by both sides.
///
/// `claims` already holds the `R` boolean maximum claims and the ρ-fold claim
/// the head raised earlier; this adds the two reconstruction claims and (on the
/// clear arm) the [`SHARED_ALPHA_INSTANCES`] witness ties, then discharges the lot.
///
/// Order is the protocol, and it is the row-scale arm's: squeeze `ξ` (after
/// every root the head absorbs, so nothing the verifier is handed is used
/// before it is bound), check the reconstruction, run the lookup, then the batch
/// and the opening.
#[allow(clippy::too_many_arguments)]
pub fn verify_committed_logit_rows(
    pcs: &LigeroPcs,
    c: &LigeroCommitment,
    d: LogitRowDims,
    response: &[usize],
    proof: &CommittedLogitRowProof,
    mut claims: Vec<EvalClaim<E>>,
    t: &mut Transcript,
) -> Option<()> {
    use crate::skel::v4v::rtie_c1b::{self, head_ft};

    let stmt = active_lr_stmt_byte();
    // Exact `0xF6` private takes tag 3 only; tag 3 is refused at every other byte (`ZL12-R1`).
    if crate::skel::v4v::head_argmax_lc::argmax_lc_required(stmt, c.hide) || proof.is_argmax_lc() {
        return crate::skel::v4port::named(crate::skel::v4v::head_argmax_lc::NAME_ARGMAX_LC_ARM_WIRE);
    }
    if proof.max.len() != response.len() || !shape_clears_the_floor(d) {
        return None;
    }
    let argmax_range = crate::resident::head::sound::argmax_range_at(stmt, d.n_vocab_vars);
    if response.iter().any(|&t| t >= argmax_range) {
        return crate::skel::v4port::named(crate::skel::v4v::head_argmax_lc::NAME_ARGMAX_LC_PAD);
    }

    if let Err(why) = rtie_c1b::check_rtie_pair(stmt) {
        return crate::skel::v4port::named(why);
    }
    let masked_arm = head_ft::headft_masked_at(stmt);
    match (masked_arm, &proof.ft) {
        (_, LogitRowFt::ArgmaxLc(_)) => {
            return crate::skel::v4port::named(crate::skel::v4v::head_argmax_lc::NAME_ARGMAX_LC_ARM_WIRE);
        }
        (true, LogitRowFt::Clear { .. }) if !head_ft::skip_clear_arm_gate() => {
            return crate::skel::v4port::named(head_ft::NAME_HEADFT_ARM_WIRE);
        }
        (false, LogitRowFt::Masked(_)) => {
            return crate::skel::v4port::named(head_ft::NAME_HEADFT_ARM_WIRE);
        }
        (true, LogitRowFt::Masked(_)) => {
            if !head_ft::skip_no_root6() && !crate::skel::v4drv::root6_bound() {
                return crate::skel::v4port::named(head_ft::NAME_HEADFT_NO_ROOT6);
            }
            if <E as crate::fasr_next::field::ChallengeField>::DEGREE < 3 {
                return crate::skel::v4port::named(head_ft::NAME_HEADFT_COIN_FIELD);
            }
        }
        _ => {}
    }

    // ---- THE RECONSTRUCTION, at a point neither side chose ----------------
    let xi: Vec<E> = (0..d.n_low_vars())
        .map(|_| crate::goldilocks::challenge_goldilocks2(t))
        .collect();
    let (c_at, lt_at) = public_diff_terms(&xi, &proof.max, response, d);
    // At 0xF6 / 0xF7 (`argmax_range < 2^n_vocab_vars`), scale `c_at` by `vocab_indicator_mle`
    // so pad cells `[argmax_range..2^n_vocab_vars)` enforce `M[v] + D[v] = 0` instead of
    // `M[v] + D[v] = c_i`. At 0x04 / 0xF4 / 0xF5 the factor is identically `1`.
    let c_scaled = c_at * vocab_indicator_mle(&xi[..d.n_vocab_vars], argmax_range);
    // `d~(xi) = C_scaled(xi) - M~(xi) - LT~(xi)` on one side and `C2 * limb~(xi || y2)` on the
    // other. Two claims on the same commitment, ONE of which is declared; the other is derived.
    let (c2, y2) = limb_point()?;
    let limb_at = (c_scaled - proof.xi_at - lt_at) * c2.inverse()?;
    claims.push(EvalClaim { point: d.point_mantissa(&xi), value: proof.xi_at });
    claims.push(EvalClaim { point: d.point_limbs(&xi, &y2), value: limb_at });

    // ---- THE RANGE LOOKUP, SHARED-α ---------------------------------------
    match &proof.ft {
        LogitRowFt::ArgmaxLc(_) => {
            return crate::skel::v4port::named(crate::skel::v4v::head_argmax_lc::NAME_ARGMAX_LC_ARM_WIRE);
        }
        LogitRowFt::Masked(ft_insts) => {
            t.absorb_bytes(LOGIT_RANGE_TAG);
            t.absorb_u64s(&[LOGIT_LIMB_BITS as u64]);
            let mut verified = Vec::with_capacity(HEAD_FT_INSTANCES_V6);
            for inst in ft_insts {
                let alpha = crate::goldilocks::challenge_goldilocks2(t);
                let mut tv = crate::fasr_next::tview::TView::new(t);
                let rv = match head_ft::verify_headft_instance(
                    stmt,
                    d.n_witness_vars(),
                    range_table_vars(),
                    alpha,
                    inst,
                    &mut tv,
                ) {
                    Ok(rv) => rv,
                    Err((why, _)) => return crate::skel::v4port::named(why),
                };
                verified.push(rv);
            }
            let insts: [crate::fasr_next::ft_stack::RtieVerified<E>; HEAD_FT_INSTANCES_V6] =
                verified.try_into().ok()?;
            if let Err(why) = head_ft::record(head_ft::HeadFtVerified { dims: d, insts }) {
                return crate::skel::v4port::named(why);
            }
            if claims.len() != response.len() + 3 {
                return None;
            }
        }
        LogitRowFt::Clear { sides, shared } => {
            let ties = verify_ftree_shared_with(
                range_table_vars(),
                &[d.n_witness_vars()],
                &[SharedBlockSides(std::array::from_fn(|k| &sides[k]))],
                shared,
                pcs,
                t,
                // **THE MULTIPLICITY COLUMN HIDES IFF THE ROWS DO.** It counts how often
                // each 15-bit limb value occurs across the `R` claimed rows: a coarser
                // function of exactly the logits the commitment hides, so the same class
                // and the same derived bit. `c.hide` is the auditor's own derivation
                // from `w_unemb_c`, never read off the proof.
                crate::logup_ftree_verify::multiplicity_hides(range_table_vars(), pcs.queries, c.hide),
                Some(crate::skel::v4port::Site::LimbMult),
                |t| {
                    t.absorb_bytes(LOGIT_RANGE_TAG);
                    t.absorb_u64s(&[LOGIT_LIMB_BITS as u64]);
                },
                |zeta_t, want, _| want == crate::committed_rowscale::identity_mle(zeta_t),
            )
            .or_else(|| crate::skel::v4port::named("logit row: the limb range FT refused"))?;
            for (zeta_w, w_at) in ties.first()?.iter() {
                claims.push(EvalClaim { point: d.point_witness(zeta_w), value: *w_at });
            }
            if claims.len() != response.len() + 3 + SHARED_ALPHA_INSTANCES {
                return None;
            }
        }
    }

    // ---- ONE BATCH, ONE OPENING -------------------------------------------
    let saved_layer = crate::skel::v4port::take_layer();
    let joined = crate::resident::reduce::verify_batch_claims_at("logit_row_batch", d.n_vars(), &claims, t, &proof.batch);
    crate::skel::v4port::restore_layer(saved_layer);
    let joined = joined.or_else(|| crate::skel::v4port::named("logit row: the claim batch refused"))?;
    use crate::skel::v4port::{open_joined, Joined};
    open_joined(pcs, Joined::LogitRow, c, &joined.point, joined.value, &proof.open, d.n_vars(), t).then_some(())
}

/// Borrowed view of a tag-3 proof: the 2 masked head FT instances, the batch and the opening.
pub struct LcView<'a> {
    pub ft: &'a [crate::fasr_next::ft_stack::RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6],
    pub batch: &'a crate::resident::reduce::BatchClaimsProof,
    pub open: &'a crate::hash_pcs::LigeroProofExt,
}

impl CommittedLogitRowProof {
    /// The tag-3 view, or `None` unless the arm is [`LogitRowFt::ArgmaxLc`] with an empty `max`,
    /// the zero root and zero `rho_at`/`xi_at` (the decode sets exactly these).
    pub fn lc_view(&self) -> Option<LcView<'_>> {
        let LogitRowFt::ArgmaxLc(ft) = &self.ft else { return None };
        (self.max.is_empty() && self.root == [0u8; 32] && self.rho_at == E::zero() && self.xi_at == E::zero())
            .then_some(LcView { ft, batch: &self.batch, open: &self.open })
    }
}

/// `lt~_{t_0}(xi_v) = sum_{v < t_0} eq(xi_v, v)`: the public prefix term of `LC-r`, `O(n)`.
pub fn lt_mle(xi_v: &[E], t0: usize) -> E {
    prefix_lt_mle(xi_v, t0)
}

/// The 17 `xi_v` draws of `LC-r`, one transcript squeeze each.
pub fn xi_v(t: &mut Transcript) -> Vec<E> {
    (0..crate::skel::v4v::head_argmax_lc::LC_N_VOCAB_VARS)
        .map(|_| crate::goldilocks::challenge_goldilocks2(t))
        .collect()
}

/// **THE TAG-3 LOGIT-ROW END** (`HEAD_ARGMAX_LC`, Lemma `ZL12-R1`), exact `0xF6` private, `R = 1`.
///
/// Order: arm and floor gates, root6, coin field, `R = 1`, `t_0 < vocab <= 2^17 - 1`; `xi_v`
/// (17 draws) and the `LC-r` stash; the masked head FT (2 instances); the batch `claims + [LC-z]`
/// with exactly 1 claim; ONE opening. No `max`, `rho_at` or `xi_at` is read or absorbed.
#[allow(clippy::too_many_arguments)]
pub fn verify_committed_logit_rows_lc(
    pcs: &LigeroPcs,
    c: &LigeroCommitment,
    d: LogitRowDims,
    response: &[usize],
    view: LcView<'_>,
    mut claims: Vec<EvalClaim<E>>,
    t: &mut Transcript,
) -> Option<()> {
    use crate::skel::v4v::head_argmax_lc as lc;
    use crate::skel::v4v::rtie_c1b::{self, head_ft};

    let stmt = active_lr_stmt_byte();
    if !lc::argmax_lc_required(stmt, c.hide) {
        return crate::skel::v4port::named(lc::NAME_ARGMAX_LC_ARM_WIRE);
    }
    if !shape_clears_the_floor(d) {
        return None;
    }
    if let Err(why) = rtie_c1b::check_rtie_pair(stmt) {
        return crate::skel::v4port::named(why);
    }
    if !head_ft::skip_no_root6() && !crate::skel::v4drv::root6_bound() {
        return crate::skel::v4port::named(head_ft::NAME_HEADFT_NO_ROOT6);
    }
    if <E as crate::fasr_next::field::ChallengeField>::DEGREE < 3 {
        return crate::skel::v4port::named(head_ft::NAME_HEADFT_COIN_FIELD);
    }
    if let Err(why) = lc::r_gate(response.len()) {
        return crate::skel::v4port::named(why);
    }
    let t0 = response[0];
    if let Err(why) = lc::pad_gate_of_record(t0, d.n_vocab_vars) {
        return crate::skel::v4port::named(why);
    }

    // The batch is exactly `[LC-z]`: the head hands over no claim at tag 3 (no entry, no rho).
    if !claims.is_empty() {
        return crate::skel::v4port::named(lc::NAME_ARGMAX_LC_BATCH);
    }

    // ---- `xi_v`, then `LC-r` is stashed for `O_end` -----------------------
    let xi_v = xi_v(t);
    if let Err(why) = lc::stash(xi_v, t0) {
        return crate::skel::v4port::named(why);
    }

    // ---- THE RANGE LOOKUP: the masked head FT, unchanged from tag 2 -------
    t.absorb_bytes(LOGIT_RANGE_TAG);
    t.absorb_u64s(&[LOGIT_LIMB_BITS as u64]);
    let mut verified = Vec::with_capacity(HEAD_FT_INSTANCES_V6);
    for inst in view.ft.iter() {
        let alpha = crate::goldilocks::challenge_goldilocks2(t);
        let mut tv = crate::fasr_next::tview::TView::new(t);
        let rv = match head_ft::verify_headft_instance(stmt, d.n_witness_vars(), range_table_vars(), alpha, inst, &mut tv)
        {
            Ok(rv) => rv,
            Err((why, _)) => return crate::skel::v4port::named(why),
        };
        verified.push(rv);
    }
    let insts: [crate::fasr_next::ft_stack::RtieVerified<E>; HEAD_FT_INSTANCES_V6] = verified.try_into().ok()?;
    if let Err(why) = head_ft::record(head_ft::HeadFtVerified { dims: d, insts }) {
        return crate::skel::v4port::named(why);
    }

    // ---- ONE BATCH of exactly `[LC-z]`, ONE OPENING ------------------------
    claims.push(EvalClaim { point: lc::lc_z_point(d), value: lc::lc_z_value() });
    if claims.len() != 1 {
        return crate::skel::v4port::named(lc::NAME_ARGMAX_LC_BATCH);
    }
    let saved_layer = crate::skel::v4port::take_layer();
    let joined =
        crate::resident::reduce::verify_batch_claims_at("logit_row_batch", d.n_vars(), &claims, t, view.batch);
    crate::skel::v4port::restore_layer(saved_layer);
    let joined = joined.or_else(|| crate::skel::v4port::named("logit row: the claim batch refused"))?;
    use crate::skel::v4port::{open_joined, Joined};
    open_joined(pcs, Joined::LogitRow, c, &joined.point, joined.value, view.open, d.n_vars(), t).then_some(())
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static ARM_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_logit_row_on`]. RAII, and
/// thread-local rather than the environment for the reason
/// `CommittedRowscaleOverride` documents.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedLogitRowOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedLogitRowOverride {
    pub fn on(v: bool) -> Self {
        Self(ARM_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub fn get() -> Option<bool> {
        ARM_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedLogitRowOverride {
    fn drop(&mut self) {
        ARM_OVERRIDE.with(|c| c.set(self.0));
    }
}
