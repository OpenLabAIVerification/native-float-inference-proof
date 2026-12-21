use crate::goldilocks::{challenge_goldilocks2, eq_eval, Ext as E};
use crate::hash_pcs::{
    hiding_is_a_promise_here, LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt,
};
use crate::sumcheck_ext::{eval_ext_mle, verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

/// One GKR layer: the sum-check plus the four child finals it reduces to.
#[derive(Clone, Debug)]
pub struct FTreeLayerProof {
    pub sc: Sumcheck3ExtProof,
    /// `p_{k+1}(0, y)`, `q_{k+1}(0, y)`, `p_{k+1}(1, y)`, `q_{k+1}(1, y)`.
    pub a0: E,
    pub b0: E,
    pub a1: E,
    pub b1: E,
}

/// One side of the identity: the root fraction and the `n` layer reductions
/// that tie it to the leaf layer.
#[derive(Clone, Debug)]
pub struct FTreeSideProof {
    pub root_p: E,
    pub root_q: E,
    pub layers: Vec<FTreeLayerProof>,
}

/// Absorb extension elements as their base limbs (the repo's convention, e.g.
/// `absorb_ext4`).
pub fn absorb_e(transcript: &mut Transcript, xs: &[E]) {
    transcript.absorb_ext_slice(xs);
}

/// Verifier twin of `zkml_proto::logup_ftree`'s `prove_side`. Returns the leaf
/// claim `(ζ, P, Q)`, or `None` if any layer fails.
pub fn verify_side(
    n: usize,
    side: &FTreeSideProof,
    transcript: &mut Transcript,
) -> Option<(Vec<E>, E, E)> {
    if side.layers.len() != n {
        return None;
    }
    absorb_e(transcript, &[side.root_p, side.root_q]);

    let mut z: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (side.root_p, side.root_q);

    for (k, lp) in side.layers.iter().enumerate() {
        let lam = challenge_goldilocks2(transcript);
        let (y, reduced) = verify3_ext(claim_p + lam * claim_q, k, &lp.sc, transcript)?;
        // The GKR layer relation, at the sum-check's reduced point.
        if reduced != eq_eval(&z, &y) * (lp.a0 * lp.b1 + lp.a1 * lp.b0 + lam * (lp.b0 * lp.b1)) {
            return None;
        }
        absorb_e(transcript, &[lp.a0, lp.b0, lp.a1, lp.b1]);
        let r = challenge_goldilocks2(transcript);
        claim_p = lp.a0 + r * (lp.a1 - lp.a0);
        claim_q = lp.b0 + r * (lp.b1 - lp.b0);
        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend_from_slice(&y);
        z = z_next;
    }
    Some((z, claim_p, claim_q))
}

// ---------------------------------------------------------------------------
// WHICH MULTIPLICITY COLUMNS HIDE
// ---------------------------------------------------------------------------

pub fn multiplicity_hides(n_t: usize, pcs_queries: usize, private: bool) -> bool {
    private && hiding_is_a_promise_here(n_t, pcs_queries, true)
}

// ---------------------------------------------------------------------------
// The VIRTUAL-witness arm
// ---------------------------------------------------------------------------

/// A fraction-tree lookup of a VIRTUAL GF(p²) witness into a public GF(p²)
/// table. See the module doc for what is absent and why.
pub struct FTreeVirtualProof {
    /// The multiplicity column, COMMITTED (the LogUp arm reveals its twin).
    pub m_comm: LigeroCommitment,
    pub wit: FTreeSideProof,
    pub tab: FTreeSideProof,
    /// `m(ζ')`: the multiplicity column at the table tree's leaf point.
    pub m_at: E,
    pub m_at_proof: LigeroProofExt,
}

impl FTreeVirtualProof {

    pub fn census(&self) -> (usize, usize, usize) {
        let ext = 16;
        let rounds = |s: &FTreeSideProof| -> usize {
            s.layers.iter().map(|l| l.sc.round_polys.len() * 4 + 4).sum::<usize>() * ext
        };
        let roots = 4 * ext + 32; // two root fractions + the Merkle root
        (roots, rounds(&self.wit) + rounds(&self.tab), ext + self.m_at_proof.proof_bytes())
    }
}

/// Verify an [`FTreeVirtualProof`] against the public `table`.
///
/// Returns `(ζ, w(ζ))`: **the same pair
/// [`crate::committed_cast_logup::verify_logup_virtual_ext`] returns, at a point
/// squeezed from the same transcript position**, so the caller's discharge is
/// unchanged between arms. The caller must still tie `w(ζ)` to its own
/// reconstruction from the committed constituents; nothing here knows what the
/// virtual witness is a fold of.
///
/// `n_vars` is log2 of the witness length. The table is padded internally to a
/// power of two with its own first entry at multiplicity 0: the verifier
/// RE-DERIVES that padding rather than being handed it.
///
/// **Fiat–Shamir order.** The public table and the multiplicity commitment are
/// absorbed before `α`; each side's roots before its first `λ`; each layer's
/// finals before its `r`. Nothing the verifier is HANDED is used before it is
/// bound.
pub fn verify_ftree_virtual(
    table: &[E],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    proof: &FTreeVirtualProof,
    // **DOES THE MULTIPLICITY COLUMN HIDE?** [`multiplicity_hides`], evaluated by
    // the CALLER because only the caller's family knows which policy bit governs
    // its column. Not a screen of a declared bit: there is no declared bit, the
    // wire carries only the root (`proof_wire`'s `LigeroCommitment::get`): but a
    // DERIVATION: the commitment `verify_ftree_virtual_with` checks is rebuilt
    // with this width, so a prover who padded differently is refused by
    // `verify_ext` in both directions. See that function's doc.
    hide_m: bool,
) -> Option<(Vec<E>, E)> {
    if table.is_empty() {
        return None;
    }
    let padded = table.len().next_power_of_two();
    let n_t = padded.trailing_zeros() as usize;
    verify_ftree_virtual_with(
        n_t,
        n_vars,
        pcs,
        transcript,
        proof,
        hide_m,
        None,
        |t| absorb_e(t, table),
        |zeta_t, want, _| {
            let mut t_pad = Vec::with_capacity(padded);
            t_pad.extend_from_slice(table);
            t_pad.resize(padded, table[0]);
            want == eval_ext_mle(&t_pad, zeta_t)
        },
    )
}

const PART_RANGE_MULT: crate::resident::reduce::masked_port::ClearPart =
    crate::resident::reduce::masked_port::ClearPart::RangeMult;

fn active_ft_stmt_byte() -> u8 {
    let b = crate::resident::reduce::masked_port::statement_byte();
    if b != 0 { b } else { crate::skel::stmt_version() }
}

fn site_to_port_arm(m_site: Option<crate::skel::v4port::Site>) -> crate::class_a_v6::PortArm {
    match m_site {
        Some(crate::skel::v4port::Site::RowscaleMult) => crate::class_a_v6::PortArm::RowscaleMult,
        Some(crate::skel::v4port::Site::LimbMult) => crate::class_a_v6::PortArm::LimbMult,
        _ => crate::class_a_v6::PortArm::Requant,
    }
}

/// Z5 (`0xF6` D1 route (a)): gate a port FT arm at exact `is_v6zk(byte)` via `class_a_v6::gate_arm`.
/// Inert at every byte other than `0xF6` (`0x04`, `0xF4`, `0xF5` unchanged).
pub fn gate_port_ft_arm(
    byte: u8,
    m_site: Option<crate::skel::v4port::Site>,
    opts: &crate::class_a_v6::Opts,
) -> Result<crate::class_a_v6::Gate, &'static str> {
    let arm = site_to_port_arm(m_site);
    match crate::class_a_v6::gate_arm(byte, arm, opts) {
        Ok(g) => Ok(g),
        Err(refusal) => {
            if matches!(m_site, Some(crate::skel::v4port::Site::RowscaleMult)) {
                Err(PART_RANGE_MULT.name())
            } else {
                Err(refusal.name())
            }
        }
    }
}

/// Z5 (`0xF6` NC-13): refuse clear `m_at` at exact `is_v6zk(byte)` via `class_a_v6::gate_clear_field`.
/// Inert at every byte other than `0xF6` (`0x04`, `0xF4`, `0xF5` unchanged).
pub fn gate_port_ft_clear_m_at(
    byte: u8,
    field: crate::class_a_v6::ClearField,
    opts: &crate::class_a_v6::Opts,
) -> Result<crate::class_a_v6::Gate, &'static str> {
    crate::class_a_v6::gate_clear_field(byte, field, true, opts).map_err(|r| r.name())
}

#[allow(clippy::too_many_arguments)]
pub fn verify_ftree_virtual_with(
    n_t: usize,
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    proof: &FTreeVirtualProof,
    // **THE SCREEN, AND WHY IT IS A CONSTRUCTION AND NOT A COMPARISON.**
    //
    // `proof.m_comm` is decoded by `proof_wire`'s `LigeroCommitment::get`, which
    // ships the 32-byte root and NOTHING ELSE: "the hiding bit is not on this
    // wire, and must not be". So an out-of-process auditor's `proof.m_comm.hide`
    // is `false` unconditionally, and `if proof.m_comm.hide != derived` would be
    // a screen that refuses every honest hiding proof the moment it crosses a
    // file. The screen that WORKS is to throw the decoded bit away and rebuild
    // the commitment at the DERIVED width, which is what the auditor does for
    // every weight and for `x0` (`verifier_boundary`'s `with_hiding`) and for the
    // row-scale column (`resident::model::sound`'s `x0_c.hide`).
    //
    // It refuses in BOTH directions, and `verify_ext` is what refuses:
    //
    // * derived `true`, prover did not pad: `proof.v.len()` is `m_cols`, the
    //   check wants `m_cols + pad_len(n_t, T, true)`, and the missing mask row
    //   fails the `(true, Some(r))` arm;
    // * derived `false`, prover padded: the opening is `m_cols + pad` long
    //   against a wanted `m_cols`, and the mask row present on an open
    //   commitment fails the `(false, None)` arm.
    //
    // A prover cannot pick its own class here any more than it can pick `x0`'s.
    hide_m: bool,
    // Version 4: the port site of the multiplicity opening (a slot claim).
    m_site: Option<crate::skel::v4port::Site>,
    absorb_table: impl FnOnce(&mut Transcript),
    table_at: impl FnOnce(&[E], E, &mut Transcript) -> bool,
) -> Option<(Vec<E>, E)> {
    if n_vars < 1 || n_t < 1 {
        return None;
    }
    // E-18 (b): version 4 needs a registered site and a zero, unabsorbed root.
    let v4 = crate::skel::v4port::active();
    if v4 && m_site.is_none() {
        return crate::skel::v4port::named(crate::skel::v4port::NAME_FT_FAMILY);
    }
    // Z2-A1 (C1b, part 11): the row-scale range multiplicity `m_at` is a clear value; at 0xF5 it
    // passes only while part 11 is on CLEAR_AT_C1B, and at 0xF6 (empty list) it refuses by name
    // before any challenge (inert at every other byte and every other site).
    if matches!(m_site, Some(crate::skel::v4port::Site::RowscaleMult))
        && !crate::resident::reduce::masked_port::c1b_check(PART_RANGE_MULT, "row scales m_at")
    {
        return None;
    }
    // Z5 (0xF6 D1 route (a)): refuse clear port FT arms at exact 0xF6 before any challenge.
    let stmt_b = active_ft_stmt_byte();
    if let Err(why) = gate_port_ft_arm(stmt_b, m_site, &crate::class_a_v6::Opts::default()) {
        return crate::skel::v4port::named(why);
    }
    if m_site.is_some() && !crate::skel::v4port::root_ok("range FT multiplicities", &proof.m_comm.root) {
        return None;
    }
    let m_comm = if v4 { crate::skel::v4port::stand_in(hide_m) } else { LigeroCommitment::with_hiding(proof.m_comm.root, hide_m) };

    absorb_table(transcript);
    if !v4 {
        pcs.absorb_commitment_root(&m_comm, transcript);
    }
    let alpha = challenge_goldilocks2(transcript);

    // `Q = Π(α − ·)`, so this is exactly "every leaf denominator is nonzero".
    if proof.wit.root_q.is_zero() || proof.tab.root_q.is_zero() {
        return None;
    }

    let (zeta_w, pw, qw) = verify_side(n_vars, &proof.wit, transcript)?;
    let (zeta_t, pt, qt) = verify_side(n_t, &proof.tab, transcript)?;

    let opened = match m_site {
        Some(site) => crate::skel::v4port::open(pcs, site, &m_comm, &zeta_t, proof.m_at, &proof.m_at_proof, n_t, transcript),
        None => pcs.verify_ext(&m_comm, &zeta_t, proof.m_at, &proof.m_at_proof, n_t, transcript),
    };
    if !opened {
        return None;
    }

    // Z5 (0xF6 NC-13): defense-in-depth refusal of clear `proof.m_at` at exact 0xF6.
    if let Err(why) = gate_port_ft_clear_m_at(
        stmt_b,
        crate::class_a_v6::ClearField::MAtVirtual,
        &crate::class_a_v6::Opts::default(),
    ) {
        return crate::skel::v4port::named(why);
    }
    // Leaf ties. The witness numerators are all 1; the table numerators are the
    // committed multiplicity column; the table denominators are the table's MLE
    // at the leaf point, evaluated or opened per the caller's arm.
    if pw != E::one() || pt != proof.m_at {
        return None;
    }
    if !table_at(&zeta_t, alpha - qt, transcript) {
        return None;
    }

    // The identity itself.
    if proof.wit.root_p * proof.tab.root_q != proof.tab.root_p * proof.wit.root_q {
        return None;
    }

    // `q_n(ζ) = α − w(ζ)` is the witness-side leaf tie; the caller owns the other
    // half of it. Handing back `α − q_n(ζ)` rather than an opened value is the
    // whole point of the virtual arm.
    Some((zeta_w, alpha - qw))
}

// ---------------------------------------------------------------------------
// THE SHARED-α ARM: B witness sides over ONE table side
// ---------------------------------------------------------------------------

/// **HOW MANY INDEPENDENT α THE SHARED LOOKUP RUNS AT.** Not a tuning knob, and
/// the exact twin of [`crate::embed_scatter::MEMBERSHIP_FOLDS`]: `1` is
/// `2^-97.5` at the reference layer, BELOW this repo's
/// [`crate::hash_pcs::MIN_SOUNDNESS_BITS`] floor, which is what
/// `wire::VERSION` 25 fixed. See [`shared_alpha_soundness_bits`] and
/// [`verify_ftree_shared_with`].
///
/// **The instance count is NOT on the wire**: no length prefix, no declared
/// count. It is a property of the protocol, and a prover that could write it
/// could write `1`.
pub const SHARED_ALPHA_INSTANCES: usize = 2;

pub fn shared_alpha_soundness_bits(n_side_vars: &[usize], n_t: usize) -> f64 {
    const P: f64 = 18_446_744_069_414_584_321.0; // 2^64 − 2^32 + 1
    let inv_p2 = 1.0 / (P * P);
    let pow2 = |n: usize| (n as f64).exp2();
    // Schwartz–Zippel over α, with the union of every side's PADDED leaves.
    let deg: f64 = n_side_vars.iter().map(|&v| pow2(v)).sum::<f64>() + pow2(n_t);
    // `verify_side`: `n` layers, layer `k` a degree-3 sum-check over `k` vars.
    let sc = |n: usize| 1.5 * (n as f64) * (n as f64 - 1.0).max(0.0);
    let gkr: f64 = n_side_vars.iter().map(|&v| sc(v)).sum::<f64>() + sc(n_t);
    // `powi` and not a written-out sum: there IS no union here (the polynomial
    // is fixed by commitments taken before the first α), so a third instance
    // would need no new cross term: unlike `membership_soundness_bits`.
    -((deg + gkr) * inv_p2).powi(SHARED_ALPHA_INSTANCES as i32).log2()
}

/// The LAYER-level half of a shared-α fraction-tree lookup: the aggregated
/// multiplicity column and the ONE table side every block's witness side is
/// checked against.
///
/// The per-block half is a bare [`FTreeSideProof`] (the witness side) and stays
/// on the block's own proof; this is what the layer carries once.
pub struct FTreeSharedTableProof {
    /// `M = Σ_b m_b`, COMMITTED. **ONE column for the whole layer, and one for
    /// BOTH instances**: `M` is a sum of per-block counts and is α-independent,
    /// so the second instance re-opens the same commitment at its own `ζ_t`
    /// rather than committing again. Two openings against
    /// [`crate::hash_pcs::K_MAX_OPENINGS`] = 6.
    pub m_comm: LigeroCommitment,
    /// One table side per independent α: see [`SHARED_ALPHA_INSTANCES`].
    pub tab: [FTreeSideProof; SHARED_ALPHA_INSTANCES],
    pub m_at: [E; SHARED_ALPHA_INSTANCES],
    pub m_at_proof: [LigeroProofExt; SHARED_ALPHA_INSTANCES],
}

impl FTreeSharedTableProof {
    /// `(roots+values, sumcheck rounds, openings)`: [`FTreeVirtualProof::census`]'s
    /// walk, restricted to the table half. Both instances, into the same
    /// buckets: the second α is not a new kind of object, it is the same
    /// argument again (`embed_scatter`'s census convention for its two folds).
    pub fn census(&self) -> (usize, usize, usize) {
        let ext = 16;
        let rounds = self
            .tab
            .iter()
            .flat_map(|s| s.layers.iter())
            .map(|l| l.sc.round_polys.len() * 4 + 4)
            .sum::<usize>()
            * ext;
        let opens: usize =
            self.m_at_proof.iter().map(|pf| ext + pf.proof_bytes()).sum();
        (SHARED_ALPHA_INSTANCES * (2 * ext + 32), rounds, opens)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn verify_ftree_shared_with(
    n_t: usize,
    n_vars: &[usize],
    sides: &[SharedBlockSides<'_>],
    shared: &FTreeSharedTableProof,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    // **THE AGGREGATED COLUMN HIDES ON THE SAME BIT AS THE PER-BLOCK ONE.**
    // `M = Σ_b m_b` is a sum of the very vectors the per-block arm commits, so it
    // is a function of exactly the same data; summing does not launder it (it is
    // the layer's residual multiset instead of the block's). Derived and
    // constructed, not compared: see [`verify_ftree_virtual_with`]'s `hide_m`.
    hide_m: bool,
    // Version 4: the port site of the 2 multiplicity openings (slot claims).
    m_site: Option<crate::skel::v4port::Site>,
    absorb_table: impl FnOnce(&mut Transcript),
    // `Fn`, not `FnOnce`: one call per instance, at that instance's own `ζ_t`.
    table_at: impl Fn(&[E], E, &mut Transcript) -> bool,
) -> Option<Vec<[(Vec<E>, E); SHARED_ALPHA_INSTANCES]>> {
    if n_t < 1 || sides.is_empty() || sides.len() != n_vars.len() || n_vars.iter().any(|&v| v < 1) {
        return None;
    }
    // E-18 (b): version 4 needs a registered site and a zero, unabsorbed root.
    let v4 = crate::skel::v4port::active();
    if v4 && m_site.is_none() {
        return crate::skel::v4port::named(crate::skel::v4port::NAME_FT_FAMILY);
    }
    // Z5 (0xF6 D1 route (a)): refuse clear port FT shared arms at exact 0xF6 before any challenge.
    let stmt_b = active_ft_stmt_byte();
    if let Err(why) = gate_port_ft_arm(stmt_b, m_site, &crate::class_a_v6::Opts::default()) {
        return crate::skel::v4port::named(why);
    }
    if m_site.is_some() && !crate::skel::v4port::root_ok("shared FT multiplicities", &shared.m_comm.root) {
        return None;
    }
    let m_comm = if v4 { crate::skel::v4port::stand_in(hide_m) } else { LigeroCommitment::with_hiding(shared.m_comm.root, hide_m) };

    // The table and `M` bind ONCE, before the FIRST α: they are the same objects
    // for every instance, and re-absorbing them would not make the α's any more
    // independent than the transcript already does.
    absorb_table(transcript);
    if !v4 {
        pcs.absorb_commitment_root(&m_comm, transcript);
    }

    let mut per_inst: Vec<Vec<(Vec<E>, E)>> = Vec::with_capacity(SHARED_ALPHA_INSTANCES);
    for k in 0..SHARED_ALPHA_INSTANCES {
        // INSTANCE `k`'s α, squeezed after the whole of instance `k-1`'s
        // transcript: `shared_alpha_soundness_bits`'s independence hypothesis.
        let alpha = challenge_goldilocks2(transcript);
        let tab_k = &shared.tab[k];

        // `Q = Π(α − ·)`, so this is "every leaf denominator is nonzero": on
        // every side, the table one included.
        if tab_k.root_q.is_zero() || sides.iter().any(|s| s.0[k].root_q.is_zero()) {
            return None;
        }

        // The B witness sides, in the caller's order.
        let mut out = Vec::with_capacity(sides.len());
        // Σ_b P_b/Q_b as one fraction, folded in place: O(B), no inversions.
        let (mut sum_p, mut sum_q) = (E::zero(), E::one());
        for (side, &nv) in sides.iter().zip(n_vars) {
            let side = side.0[k];
            let (zeta_w, pw, qw) = verify_side(nv, side, transcript)?;
            if pw != E::one() {
                return None;
            }
            sum_p = sum_p * side.root_q + side.root_p * sum_q;
            sum_q *= side.root_q;
            out.push((zeta_w, alpha - qw));
        }

        let (zeta_t, pt, qt) = verify_side(n_t, tab_k, transcript)?;
        let (m, mp) = (shared.m_at[k], &shared.m_at_proof[k]);
        let opened = match m_site {
            Some(site) => crate::skel::v4port::open(pcs, site, &m_comm, &zeta_t, m, mp, n_t, transcript),
            None => pcs.verify_ext(&m_comm, &zeta_t, m, mp, n_t, transcript),
        };
        if !opened {
            return None;
        }
        // Z5 (0xF6 NC-13): defense-in-depth refusal of clear `shared.m_at[k]` at exact 0xF6.
        if let Err(why) = gate_port_ft_clear_m_at(
            stmt_b,
            crate::class_a_v6::ClearField::MAtShared,
            &crate::class_a_v6::Opts::default(),
        ) {
            return crate::skel::v4port::named(why);
        }
        if pt != shared.m_at[k] {
            return None;
        }
        if !table_at(&zeta_t, alpha - qt, transcript) {
            return None;
        }

        // THE IDENTITY, summed: `(Σ_b P_b/Q_b) == P_t/Q_t`.
        if sum_p * tab_k.root_q != tab_k.root_p * sum_q {
            return None;
        }
        per_inst.push(out);
    }

    // Transpose to per-block, which is how the caller discharges. Written out
    // for two instances (`const_assert` below), like
    // `embed_scatter::membership_soundness_bits`'s two-fold sum.
    const _: () = assert!(SHARED_ALPHA_INSTANCES == 2, "the transpose below is the two-α case");
    let second = per_inst.pop()?;
    let first = per_inst.pop()?;
    Some(first.into_iter().zip(second).map(|(a, b)| [a, b]).collect())
}

/// One block's witness sides: one per [`SHARED_ALPHA_INSTANCES`]. A borrow,
/// because the sides live on the blocks' own proofs.
pub struct SharedBlockSides<'a>(pub [&'a FTreeSideProof; SHARED_ALPHA_INSTANCES]);

/// [`verify_ftree_shared_with`] against a PUBLIC table: the wide-exp's arm.
pub fn verify_ftree_shared(
    table: &[E],
    n_vars: &[usize],
    sides: &[SharedBlockSides<'_>],
    shared: &FTreeSharedTableProof,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    // See [`verify_ftree_virtual`]'s `hide_m`.
    hide_m: bool,
) -> Option<Vec<[(Vec<E>, E); SHARED_ALPHA_INSTANCES]>> {
    if table.is_empty() {
        return None;
    }
    let padded = table.len().next_power_of_two();
    let n_t = padded.trailing_zeros() as usize;
    // HOISTED out of `table_at`, which is now called once per instance.
    let mut t_pad = Vec::with_capacity(padded);
    t_pad.extend_from_slice(table);
    t_pad.resize(padded, table[0]);
    verify_ftree_shared_with(
        n_t,
        n_vars,
        sides,
        shared,
        pcs,
        transcript,
        hide_m,
        None,
        |t| absorb_e(t, table),
        |zeta_t, want, _| want == eval_ext_mle(&t_pad, zeta_t),
    )
}
