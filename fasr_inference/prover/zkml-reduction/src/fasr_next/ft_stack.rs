use super::field::{B, ChallengeField, eq_eval, id_mle, interp_at};
use super::fs::{FsChain, absorb_ext};
use super::ft::{
    FtOut, NAME_RTIE_COIN_FIELD, NAME_RTIE_HOME_EVAL, NAME_RTIE_KAPPA_ZERO, NAME_RTIE_LR7,
    NAME_RTIE_STMT_INERT, RtieHomePlan, rtie_group_point_and_tail,
};
use super::site::{Site, check, reject};
use super::tags::{
    FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, FT_UNSTACK, MSC_EPS, MSC_MU_T, SC_CH,
    SC_ROUND,
};
use ark_ff::{One, Zero};

/// Values per round message in form (a) at degree 3: `t(0), t(2)`.
pub const ROUND_A: usize = 2;

#[derive(Clone, Debug)]
pub struct StackLayer<C> {
    /// `j` messages `[t(0), t(2)]` for the layer of `j` variables.
    pub rounds: Vec<Vec<C>>,
    /// `(a0, b0, a1, b1)` = `(p0, q0, p1, q1)`.
    pub children: [C; 4],
}

#[derive(Clone, Debug)]
pub struct StackProof<C> {
    /// `(P_t, Q_t)` per tree, `T` pairs.
    pub roots: Vec<[C; 2]>,
    /// Layers `j = k .. N - 1`.
    pub layers: Vec<StackLayer<C>>,
    /// Per tree the 1 leaf value the verifier cannot compute.
    pub unstack: Vec<C>,
}

/// The half of a leaf pair the verifier computes itself, per tree.
#[derive(Clone, Copy, Debug)]
pub enum Public<C> {
    /// Numerator `p~(zeta_leaf)` is public; `q~` is sent.
    Num(C),
    /// Denominator `q~(zeta_leaf)` is public; `p~` is sent.
    Den(C),
}

/// `k = ceil(log2 T)`, 0 at `T = 1`.
pub fn stack_k(t: usize) -> usize {
    if t <= 1 { 0 } else { (usize::BITS - (t - 1).leading_zeros()) as usize }
}

pub fn bits_of<C: ChallengeField>(t: usize, k: usize) -> Vec<C> {
    (0..k).map(|b| if (t >> b) & 1 == 1 { C::one() } else { C::zero() }).collect()
}

/// `n_trees` trees of depth `depth` (B-1 order); `public(t, zeta_leaf)` is
/// the verifier's own half of tree `t` at the end point.
pub fn verify_ft_stacked<C: ChallengeField, F: FsChain>(
    n_trees: usize,
    depth: usize,
    pr: &StackProof<C>,
    public: &dyn Fn(usize, &[C]) -> Public<C>,
    ch: &mut F,
) -> Option<FtOut<C>> {
    let k = stack_k(n_trees);
    if n_trees == 0
        || depth == 0
        || k > 20
        || pr.roots.len() != n_trees
        || pr.layers.len() != depth
        || pr.unstack.len() != n_trees
        || pr.layers.iter().enumerate().any(|(i, l)| {
            l.rounds.len() != k + i || l.rounds.iter().any(|r| r.len() != ROUND_A)
        })
    {
        return reject(Site::ProofShape);
    }
    let flat: Vec<C> = pr.roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat);
    check(Site::FtRootZero, pr.roots.iter().all(|r| !r[1].is_zero()))?;
    let zk: Vec<C> = (0..k).map(|_| C::challenge(ch, FT_STACK)).collect();
    let (mut p, mut q) = (C::zero(), C::zero());
    for (t, r) in pr.roots.iter().enumerate() {
        let e = eq_eval(&zk, &bits_of::<C>(t, k))?;
        p += e * r[0];
        q += e * r[1];
    }
    for t in n_trees..1usize << k {
        q += eq_eval(&zk, &bits_of::<C>(t, k))?;
    }
    let mut z = zk;
    for layer in &pr.layers {
        let lam = C::challenge(ch, FT_STACK_LAM);
        let mut chat = p + lam * q;
        let mut y = Vec::with_capacity(z.len());
        for (i, rp) in layer.rounds.iter().enumerate() {
            absorb_ext(ch, SC_ROUND, rp);
            let zi = z[i];
            check(Site::ScRoundSum, !zi.is_zero())?;
            let t1 = (chat - (C::one() - zi) * rp[0]) * zi.inverse()?;
            let r = C::challenge(ch, SC_CH);
            chat = interp_at(&[rp[0], t1, rp[1]], r)?;
            y.push(r);
        }
        absorb_ext(ch, FT_CHILDREN, &layer.children);
        let [a0, b0, a1, b1] = layer.children;
        check(Site::FtLayerRelation, a0 * b1 + a1 * b0 + lam * b0 * b1 == chat)?;
        let xi = C::challenge(ch, FT_LAYER);
        p = a0 + xi * (a1 - a0);
        q = b0 + xi * (b1 - b0);
        let mut zn = Vec::with_capacity(y.len() + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
    }
    let (leaf, tree) = z.split_at(depth);
    absorb_ext(ch, FT_UNSTACK, &pr.unstack);
    let (mut sp, mut sq) = (C::zero(), C::zero());
    let mut leaves = Vec::with_capacity(n_trees);
    for t in 0..n_trees {
        let (lp, lq) = match public(t, leaf) {
            Public::Num(v) => (v, pr.unstack[t]),
            Public::Den(v) => (pr.unstack[t], v),
        };
        let e = eq_eval(tree, &bits_of::<C>(t, k))?;
        sp += e * lp;
        sq += e * lq;
        leaves.push([lp, lq]);
    }
    for t in n_trees..1usize << k {
        sq += eq_eval(tree, &bits_of::<C>(t, k))?;
    }
    check(Site::FtUnstack, sp == p && sq == q)?;
    Some(FtOut { zeta: leaf.to_vec(), leaves })
}

/// HCHS2 (CC-15) named refusal for a zero eq coordinate in masked FT form (a).
pub const NAME_EQ_COORD_ZERO: &str = "eq coordinate zero";

/// Degree-3 masked FT form (a) round message: `[t(0), t(2), t(3)]` (`t(1)` recovered).
pub const MASKED_ROUND_A: usize = 3;

#[derive(Clone, Debug)]
pub struct MaskedStackLayer<C> {
    pub mu_t: C,
    pub rounds: Vec<[C; MASKED_ROUND_A]>,
    pub children: [C; 4],
}

#[derive(Clone, Debug)]
pub struct MaskedStackProof<C> {
    pub roots: Vec<[C; 2]>,
    pub layers: Vec<MaskedStackLayer<C>>,
    pub unstack: Vec<C>,
}

/// Verified closing of one masked FT layer (`sigma = v - eps * rel(children)`).
#[derive(Clone, Debug)]
pub struct MaskedFtClosing<C> {
    pub eps: C,
    pub point: Vec<C>,
    pub v: C,
    pub sigma: C,
}

#[derive(Clone, Debug)]
pub struct MaskedFtOut<C> {
    pub zeta: Vec<C>,
    pub leaves: Vec<[C; 2]>,
    pub closings: Vec<MaskedFtClosing<C>>,
}

/// HCHS2 (CC-15) masked FT form (a) verifier (Z-GKR-CB): refuses `z_i = 0` by name
/// `"eq coordinate zero"` at `Site::ScRoundSum` before inverting `z_i`.
pub fn verify_ft_stacked_masked<C: ChallengeField, F: FsChain>(
    n_trees: usize,
    depth: usize,
    pr: &MaskedStackProof<C>,
    public: &dyn Fn(usize, &[C]) -> Public<C>,
    ch: &mut F,
) -> Result<MaskedFtOut<C>, (&'static str, Site)> {
    let k = stack_k(n_trees);
    if n_trees == 0
        || depth == 0
        || k > 20
        || pr.roots.len() != n_trees
        || pr.layers.len() != depth
        || pr.unstack.len() != n_trees
        || pr.layers.iter().enumerate().any(|(i, l)| l.rounds.len() != k + i)
    {
        reject::<()>(Site::ProofShape);
        return Err(("masked FT proof shape", Site::ProofShape));
    }
    let flat: Vec<C> = pr.roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat);
    if check(Site::FtRootZero, pr.roots.iter().all(|r| !r[1].is_zero())).is_none() {
        return Err(("FT root denominator zero", Site::FtRootZero));
    }
    let zk: Vec<C> = (0..k).map(|_| C::challenge(ch, FT_STACK)).collect();
    let (mut p, mut q) = (C::zero(), C::zero());
    for (t, r) in pr.roots.iter().enumerate() {
        let e = eq_eval(&zk, &bits_of::<C>(t, k)).ok_or(("eq eval", Site::ProofShape))?;
        p += e * r[0];
        q += e * r[1];
    }
    for t in n_trees..1usize << k {
        q += eq_eval(&zk, &bits_of::<C>(t, k)).ok_or(("eq eval", Site::ProofShape))?;
    }
    let mut z = zk;
    let mut closings = Vec::with_capacity(depth);
    for layer in &pr.layers {
        let lam = C::challenge(ch, FT_STACK_LAM);
        absorb_ext(ch, MSC_MU_T, &[layer.mu_t]);
        let eps = C::challenge(ch, MSC_EPS);
        let mut chat = eps * (p + lam * q) + layer.mu_t;
        let mut y = Vec::with_capacity(z.len());
        for (i, rp) in layer.rounds.iter().enumerate() {
            absorb_ext(ch, SC_ROUND, rp);
            let zi = z[i];
            if check(Site::ScRoundSum, !zi.is_zero()).is_none() {
                return Err((NAME_EQ_COORD_ZERO, Site::ScRoundSum));
            }
            let inv_zi = zi.inverse().ok_or((NAME_EQ_COORD_ZERO, Site::ScRoundSum))?;
            let t1 = (chat - (C::one() - zi) * rp[0]) * inv_zi;
            let r = C::challenge(ch, SC_CH);
            chat = interp_at(&[rp[0], t1, rp[1], rp[2]], r).ok_or(("round interp", Site::ProofShape))?;
            y.push(r);
        }
        absorb_ext(ch, FT_CHILDREN, &layer.children);
        let [a0, b0, a1, b1] = layer.children;
        let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
        let sigma = chat - eps * rel;
        closings.push(MaskedFtClosing { eps, point: y.clone(), v: chat, sigma });
        let xi = C::challenge(ch, FT_LAYER);
        p = a0 + xi * (a1 - a0);
        q = b0 + xi * (b1 - b0);
        let mut zn = Vec::with_capacity(y.len() + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
    }
    let (leaf, tree) = z.split_at(depth);
    absorb_ext(ch, FT_UNSTACK, &pr.unstack);
    let (mut sp, mut sq) = (C::zero(), C::zero());
    let mut leaves = Vec::with_capacity(n_trees);
    for t in 0..n_trees {
        let (lp, lq) = match public(t, leaf) {
            Public::Num(v) => (v, pr.unstack[t]),
            Public::Den(v) => (pr.unstack[t], v),
        };
        let e = eq_eval(tree, &bits_of::<C>(t, k)).ok_or(("eq eval", Site::ProofShape))?;
        sp += e * lp;
        sq += e * lq;
        leaves.push([lp, lq]);
    }
    for t in n_trees..1usize << k {
        sq += eq_eval(tree, &bits_of::<C>(t, k)).ok_or(("eq eval", Site::ProofShape))?;
    }
    if check(Site::FtUnstack, sp == p && sq == q).is_none() {
        return Err(("FT unstack mismatch", Site::FtUnstack));
    }
    Ok(MaskedFtOut { zeta: leaf.to_vec(), leaves, closings })
}

/// Degree-4 masked RTIE form (a) round message: `[G(0), G(2), G(3), G(4)]` (`G(1)` recovered).
pub const RTIE_ROUND_LAST: usize = 4;

/// Named refusal when a clear `m_at` or `m_at_proof` is sent on the `0xF6` masked RTIE arm (N10).
pub const NAME_RTIE_M_AT_SENT: &str = "row scales: range multiplicity sent";

/// One ragged level (A or B, `k = 1` variable) of a masked RTIE side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieRaggedLevel<C> {
    pub mu_t: C,
    /// `[G(0), G(2), G(3), G(4)]`.
    pub round: [C; RTIE_ROUND_LAST],
    /// A: `[An'(rhoA), Ad'(rhoA), d'(rhoA)]`; B: `[Rn'(rhoB), Rd'(rhoB), c'(rhoB)]`.
    pub children: [C; 3],
}

/// One deep level (`j = 1..=n` variables) of a masked RTIE side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieDeepLevel<C> {
    pub mu_t: C,
    /// `j - 1` regular rounds `[G(0), G(2), G(3)]`.
    pub rounds_mid: Vec<[C; MASKED_ROUND_A]>,
    /// Last masked round `[G(0), G(2), G(3), G(4)]` (degree 4 in `r_{j-1}`).
    pub round_last: [C; RTIE_ROUND_LAST],
    /// `[a0', b0', a1', b1']` masked by `kappa(r_{j-1}) * u_{0..4}`.
    pub children: [C; 4],
}

/// One masked RTIE side (W or T) of leaf depth `n` (`2^(n+1)` leaves including pad unit `(0, 1)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieSideProof<C> {
    /// Blinded unit root `[U_num, U_den] = [(P + c*Q)*d, Q*d]`.
    pub unit_root: [C; 2],
    pub rag_a: RtieRaggedLevel<C>,
    pub rag_b: RtieRaggedLevel<C>,
    /// Deep levels `j = 1..=n` (`deep.len() == n`).
    pub deep: Vec<RtieDeepLevel<C>>,
}

/// Full Parts 9 & 11 masked RTIE fraction-tree proof at exact statement byte `0xF6`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieMaskedProof<C> {
    pub wit: RtieSideProof<C>,
    pub tab: RtieSideProof<C>,
    /// Optional clear `m_at` carry-over field: MUST be `None` at `0xF6` (N10).
    pub m_at_present: bool,
}

/// One scalar term `coef * [u_q]` referencing oracle-6 O_end group `q in 1223..=1382`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieHomeTerm<C> {
    pub q: u64,
    pub cell: u64,
    pub coef: C,
}

/// Linear claim `sum_i term_i * [u_{q_i}] = rhs` (or plus outer mask eval for `L_CB`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieHomeClaim<C> {
    pub label: &'static str,
    pub terms: Vec<RtieHomeTerm<C>>,
    pub rhs: C,
}

/// Linear claim combining a committed oracle-6 column evaluation with RTIE home scalars:
/// `col_coef * col~(zeta_leaf) + sum_i term_i * [u_{q_i}] = rhs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieColumnClaim<C> {
    pub label: &'static str,
    pub zeta_leaf: Vec<C>,
    pub col_coef: C,
    pub terms: Vec<RtieHomeTerm<C>>,
    pub rhs: C,
}

/// Blind tie claim `blind_coef * blind_scalar + home_term * [u_q] = rhs` for `c` or `d`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieBlindTie<C> {
    pub label: &'static str,
    pub blind_coef: C,
    pub home: RtieHomeTerm<C>,
    pub rhs: C,
}

/// Verified closing of one ragged or deep RTIE level (`sigma = eps * off_in + sum M_i(r_i)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieLevelClosing<C> {
    pub label: &'static str,
    pub eps: C,
    pub point: Vec<C>,
    pub v: C,
    pub sigma: C,
    /// Incoming mask-offset terms from the preceding level (empty for Ragged A).
    pub off_terms: Vec<RtieHomeTerm<C>>,
}

/// Verified outputs and O_end linear closing claims of Parts 9 & 11 masked RTIE at `0xF6`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtieVerified<C> {
    pub plan: RtieHomePlan,
    pub alpha: C,
    pub zeta_leaf_w: Vec<C>,
    pub zeta_tree_w: C,
    pub xi_w: C,
    pub kappa_w: C,
    pub zeta_leaf_t: Vec<C>,
    pub zeta_tree_t: C,
    pub xi_t: C,
    pub kappa_t: C,
    pub l_tie_q: RtieColumnClaim<C>,
    pub l_tie_p: RtieHomeClaim<C>,
    pub l_t: RtieColumnClaim<C>,
    pub l_tq: RtieHomeClaim<C>,
    pub cb_w: Vec<RtieLevelClosing<C>>,
    pub cb_t: Vec<RtieLevelClosing<C>>,
    pub blind_w_d: RtieBlindTie<C>,
    pub blind_w_c: RtieBlindTie<C>,
    pub blind_t_d: RtieBlindTie<C>,
    pub blind_t_c: RtieBlindTie<C>,
    /// All O_end scalar groups `q in 1223..=1382` referenced across all closing claims.
    pub home_qs: Vec<u64>,
}

fn rtie_home_term<C: ChallengeField>(plan: &RtieHomePlan, q: u64, coef: C) -> Result<RtieHomeTerm<C>, (&'static str, Site)> {
    let cell = plan.oend_cell_for(q, 0).map_err(|e| (e, Site::ProofShape))?;
    Ok(RtieHomeTerm { q, cell, coef })
}

fn rtie_kappa<C: ChallengeField>(r: C) -> C {
    r * (C::one() - r)
}

#[allow(clippy::too_many_arguments)]
fn verify_rtie_ragged_level<C: ChallengeField, F: FsChain>(
    label: &'static str,
    is_b: bool,
    z0: C,
    claim_p: C,
    claim_q: C,
    lv: &RtieRaggedLevel<C>,
    prev_terms: Vec<RtieHomeTerm<C>>,
    ch: &mut F,
) -> Result<(C, C, [C; 3], RtieLevelClosing<C>), (&'static str, Site)> {
    let lam = C::challenge(ch, FT_STACK_LAM);
    absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    let chat0 = eps * (claim_p + lam * claim_q) + lv.mu_t;
    absorb_ext(ch, SC_ROUND, &lv.round);
    if check(Site::ScRoundSum, !z0.is_zero()).is_none() {
        return Err((NAME_EQ_COORD_ZERO, Site::ScRoundSum));
    }
    let inv_z0 = z0.inverse().ok_or((NAME_EQ_COORD_ZERO, Site::ScRoundSum))?;
    let g1 = (chat0 - (C::one() - z0) * lv.round[0]) * inv_z0;
    let rho = C::challenge(ch, SC_CH);
    let kap = rtie_kappa(rho);
    if check(Site::ScRoundSum, !kap.is_zero()).is_none() {
        return Err((NAME_RTIE_KAPPA_ZERO, Site::ScRoundSum));
    }
    let v = interp_at(&[lv.round[0], g1, lv.round[1], lv.round[2], lv.round[3]], rho)
        .ok_or(("round interp", Site::ProofShape))?;
    absorb_ext(ch, FT_CHILDREN, &lv.children);
    let [c0, c1, c2] = lv.children;
    let rel = if is_b { c0 + c2 * c1 + lam * c1 } else { (c0 + lam * c1) * c2 };
    let sigma = v - eps * rel;
    let off_terms = prev_terms
        .into_iter()
        .enumerate()
        .map(|(idx, mut t)| {
            t.coef *= eps * if idx == 1 { lam } else { C::one() };
            t
        })
        .collect();
    let closing = RtieLevelClosing { label, eps, point: vec![rho], v, sigma, off_terms };
    Ok((rho, kap, lv.children, closing))
}

struct RtieSideVerified<C> {
    zeta_leaf: Vec<C>,
    zeta_tree: C,
    xi: C,
    kap_last: C,
    children_last: [C; 4],
    q_last: [u64; 4],
    cb: Vec<RtieLevelClosing<C>>,
    blind_d: RtieBlindTie<C>,
    blind_c: RtieBlindTie<C>,
    home_qs: Vec<u64>,
}

fn verify_rtie_side<C: ChallengeField, F: FsChain>(
    is_tab: bool,
    depth: usize,
    plan: &RtieHomePlan,
    side: &RtieSideProof<C>,
    ch: &mut F,
) -> Result<RtieSideVerified<C>, (&'static str, Site)> {
    if depth == 0
        || side.deep.len() != depth
        || side.deep.iter().enumerate().any(|(idx, d)| d.rounds_mid.len() != idx)
    {
        reject::<()>(Site::ProofShape);
        return Err(("RTIE side shape", Site::ProofShape));
    }
    let mut home_qs = Vec::with_capacity(6 + 4 * depth);
    let mut cb = Vec::with_capacity(2 + depth);

    // O5 / O8: absorb blinded unit root U = [U_num, U_den].
    absorb_ext(ch, FT_ROOTS, &side.unit_root);
    let zeta0 = C::challenge(ch, FT_STACK);
    let u_num_z = (C::one() - zeta0) * side.unit_root[0];
    let u_den_z = (C::one() - zeta0) * side.unit_root[1] + zeta0;

    // Ragged level A (k = 1).
    let (rho_a, kap_a, ch_a, cb_a) = verify_rtie_ragged_level(
        if is_tab { "L_CB_T_ragA" } else { "L_CB_W_ragA" },
        false,
        zeta0,
        u_num_z,
        u_den_z,
        &side.rag_a,
        Vec::new(),
        ch,
    )?;
    cb.push(cb_a);
    let qa0 = plan.q_ragged(is_tab, 0, 0).map_err(|e| (e, Site::ProofShape))?;
    let qa1 = plan.q_ragged(is_tab, 0, 1).map_err(|e| (e, Site::ProofShape))?;
    let qa2 = plan.q_ragged(is_tab, 0, 2).map_err(|e| (e, Site::ProofShape))?;
    home_qs.extend_from_slice(&[qa0, qa1, qa2]);
    let blind_d = RtieBlindTie {
        label: if is_tab { "L_blind_d_T" } else { "L_blind_d_W" },
        blind_coef: C::one() - rho_a,
        home: rtie_home_term(plan, qa2, kap_a)?,
        rhs: ch_a[2] - rho_a,
    };

    // Ragged level B (k = 1), consuming uA[0] and uA[1] inside L_CB.
    let rag_b_prev = vec![rtie_home_term(plan, qa0, kap_a)?, rtie_home_term(plan, qa1, kap_a)?];
    let (rho_b, kap_b, ch_b, cb_b) = verify_rtie_ragged_level(
        if is_tab { "L_CB_T_ragB" } else { "L_CB_W_ragB" },
        true,
        rho_a,
        ch_a[0],
        ch_a[1],
        &side.rag_b,
        rag_b_prev,
        ch,
    )?;
    cb.push(cb_b);
    let qb0 = plan.q_ragged(is_tab, 1, 0).map_err(|e| (e, Site::ProofShape))?;
    let qb1 = plan.q_ragged(is_tab, 1, 1).map_err(|e| (e, Site::ProofShape))?;
    let qb2 = plan.q_ragged(is_tab, 1, 2).map_err(|e| (e, Site::ProofShape))?;
    home_qs.extend_from_slice(&[qb0, qb1, qb2]);
    let blind_c = RtieBlindTie {
        label: if is_tab { "L_blind_c_T" } else { "L_blind_c_W" },
        blind_coef: C::one() - rho_b,
        home: rtie_home_term(plan, qb2, kap_b)?,
        rhs: ch_b[2],
    };

    // Deep levels idx = 0..depth (j = idx + 1 variables).
    let mut z = vec![rho_b];
    let mut p = ch_b[0];
    let mut q = ch_b[1];
    // Incoming offset terms into next deep level: (q_id, base_coef_before_eps, is_q_side).
    let mut prev_deep_terms: Vec<(u64, C, bool)> = vec![(qb0, kap_b, false), (qb1, kap_b, true)];
    let mut xi_last = C::zero();
    let mut kap_last = C::zero();
    let mut children_last = [C::zero(); 4];
    let mut q_last = [0u64; 4];

    for (idx, lv) in side.deep.iter().enumerate() {
        let j = idx + 1;
        debug_assert_eq!(z.len(), j);
        let lam = C::challenge(ch, FT_STACK_LAM);
        absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
        let eps = C::challenge(ch, MSC_EPS);
        let mut chat = eps * (p + lam * q) + lv.mu_t;
        let mut y = Vec::with_capacity(j);

        for (i, rp) in lv.rounds_mid.iter().enumerate() {
            absorb_ext(ch, SC_ROUND, rp);
            let zi = z[i];
            if check(Site::ScRoundSum, !zi.is_zero()).is_none() {
                return Err((NAME_EQ_COORD_ZERO, Site::ScRoundSum));
            }
            let inv_zi = zi.inverse().ok_or((NAME_EQ_COORD_ZERO, Site::ScRoundSum))?;
            let g1 = (chat - (C::one() - zi) * rp[0]) * inv_zi;
            let r = C::challenge(ch, SC_CH);
            chat = interp_at(&[rp[0], g1, rp[1], rp[2]], r)
                .ok_or(("round interp", Site::ProofShape))?;
            y.push(r);
        }
        // Last round i = j - 1: degree 4 masked round [G(0), G(2), G(3), G(4)].
        absorb_ext(ch, SC_ROUND, &lv.round_last);
        let z_last = z[j - 1];
        if check(Site::ScRoundSum, !z_last.is_zero()).is_none() {
            return Err((NAME_EQ_COORD_ZERO, Site::ScRoundSum));
        }
        let inv_zl = z_last.inverse().ok_or((NAME_EQ_COORD_ZERO, Site::ScRoundSum))?;
        let g1_last = (chat - (C::one() - z_last) * lv.round_last[0]) * inv_zl;
        let r_last = C::challenge(ch, SC_CH);
        let kap = rtie_kappa(r_last);
        if check(Site::ScRoundSum, !kap.is_zero()).is_none() {
            return Err((NAME_RTIE_KAPPA_ZERO, Site::ScRoundSum));
        }
        let v = interp_at(
            &[
                lv.round_last[0],
                g1_last,
                lv.round_last[1],
                lv.round_last[2],
                lv.round_last[3],
            ],
            r_last,
        )
        .ok_or(("round interp", Site::ProofShape))?;
        y.push(r_last);

        absorb_ext(ch, FT_CHILDREN, &lv.children);
        let [a0, b0, a1, b1] = lv.children;
        let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
        let sigma = v - eps * rel;
        let mut off_terms = Vec::with_capacity(prev_deep_terms.len());
        for &(pq, base_c, is_q) in &prev_deep_terms {
            let coef = eps * base_c * if is_q { lam } else { C::one() };
            off_terms.push(rtie_home_term(plan, pq, coef)?);
        }
        cb.push(RtieLevelClosing {
            label: if is_tab { "L_CB_T_deep" } else { "L_CB_W_deep" },
            eps,
            point: y.clone(),
            v,
            sigma,
            off_terms,
        });

        let xi = C::challenge(ch, FT_LAYER);
        p = a0 + xi * (a1 - a0);
        q = b0 + xi * (b1 - b0);
        let mut zn = Vec::with_capacity(j + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;

        let q0 = plan.q_deep(is_tab, idx, 0).map_err(|e| (e, Site::ProofShape))?;
        let q1 = plan.q_deep(is_tab, idx, 1).map_err(|e| (e, Site::ProofShape))?;
        let q2 = plan.q_deep(is_tab, idx, 2).map_err(|e| (e, Site::ProofShape))?;
        let q3 = plan.q_deep(is_tab, idx, 3).map_err(|e| (e, Site::ProofShape))?;
        home_qs.extend_from_slice(&[q0, q1, q2, q3]);
        prev_deep_terms = vec![
            (q0, kap * (C::one() - xi), false),
            (q1, kap * (C::one() - xi), true),
            (q2, kap * xi, false),
            (q3, kap * xi, true),
        ];
        xi_last = xi;
        kap_last = kap;
        children_last = lv.children;
        q_last = [q0, q1, q2, q3];
    }

    let zeta_tree = z[depth];
    let zeta_leaf = z[..depth].to_vec();
    Ok(RtieSideVerified {
        zeta_leaf,
        zeta_tree,
        xi: xi_last,
        kap_last,
        children_last,
        q_last,
        cb,
        blind_d,
        blind_c,
        home_qs,
    })
}

/// Testable entry of Parts 9 & 11 masked RTIE verifier keyed by `stmt_key(stmt)` (odd-affine
/// `w = (u - 1) / 2` mode for `0xF5` / `0xF6`).
/// Production callers MUST use [`verify_rtie_masked_v6`] (`is_v6_exact`, exact `0xF6`) or
/// [`verify_rtie_masked_v7`] (`is_v7zk`, exact `0xF7` raw-limb mode).
pub fn verify_rtie_masked_with_key<C: ChallengeField, F: FsChain>(
    stmt_key: &dyn Fn(u8) -> bool,
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: C,
    proof: &RtieMaskedProof<C>,
    ch: &mut F,
) -> Result<RtieVerified<C>, (&'static str, Site)> {
    verify_rtie_masked_core(stmt_key, stmt, n_w, n_t, alpha, false, proof, ch)
}

/// Testable entry of masked RTIE verifier keyed by `stmt_key(stmt)` in direct **raw-limb** mode
/// (`val = limb in [0, 2^n_t)`, NOT `(v - 1)/2`), used by CC-22 (`0xF7`) for `lo` (`n_t = 17`)
/// and `hi` (`n_t = 16`).
pub fn verify_rtie_masked_raw_limb_with_key<C: ChallengeField, F: FsChain>(
    stmt_key: &dyn Fn(u8) -> bool,
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: C,
    proof: &RtieMaskedProof<C>,
    ch: &mut F,
) -> Result<RtieVerified<C>, (&'static str, Site)> {
    verify_rtie_masked_core(stmt_key, stmt, n_w, n_t, alpha, true, proof, ch)
}

#[allow(clippy::too_many_arguments)]
fn verify_rtie_masked_core<C: ChallengeField, F: FsChain>(
    stmt_key: &dyn Fn(u8) -> bool,
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: C,
    raw_limb: bool,
    proof: &RtieMaskedProof<C>,
    ch: &mut F,
) -> Result<RtieVerified<C>, (&'static str, Site)> {
    if !stmt_key(stmt) {
        return Err((NAME_RTIE_STMT_INERT, Site::Statement));
    }
    // N13: GF(p^3) coins required before alpha / any masked RTIE check.
    if C::DEGREE < 3 {
        return Err((NAME_RTIE_COIN_FIELD, Site::Statement));
    }
    // N10: clear m_at is strictly refused at 0xF6 / 0xF7.
    if proof.m_at_present {
        return Err((NAME_RTIE_M_AT_SENT, Site::Statement));
    }
    let plan = RtieHomePlan::new_at(stmt, n_w, n_t).map_err(|e| (e, Site::ProofShape))?;

    // N11 (O5): FtRootZero on U_W,den and U_T,den BEFORE RangeIdentity and side transcripts.
    if check(
        Site::FtRootZero,
        !proof.wit.unit_root[1].is_zero() && !proof.tab.unit_root[1].is_zero(),
    )
    .is_none()
    {
        return Err(("RTIE unit root denominator zero", Site::FtRootZero));
    }
    // N5: RangeIdentity on blinded unit roots U_W, U_T (requires L_R7: c_W - c_T = 0 at O_end).
    if check(
        Site::RangeIdentity,
        proof.wit.unit_root[0] * proof.tab.unit_root[1]
            == proof.tab.unit_root[0] * proof.wit.unit_root[1],
    )
    .is_none()
    {
        return Err(("RTIE RangeIdentity mismatch", Site::RangeIdentity));
    }

    // O5..O7: W side whole, then O8..O10: T side whole.
    let w = verify_rtie_side(false, n_w, &plan, &proof.wit, ch)?;
    let t = verify_rtie_side(true, n_t, &plan, &proof.tab, ch)?;

    // O11: derive the 4 R-T6 closing claims L_tieQ, L_tieP, L_T, L_TQ (no transcript events).
    let one = C::one();
    let two = C::from_base(B::from(2u64));
    let eq0_w = one - w.zeta_tree;
    let eq1_w = w.zeta_tree;
    let [wa0, wb0, wa1, wb1] = w.children_last;
    let a_w = (one - w.xi) * wa0 + w.xi * wa1;
    let b_w = (one - w.xi) * wb0 + w.xi * wb1;

    let l_tie_q = if raw_limb {
        // Direct raw-limb mode (`0xF7` CC-22): Q_W~(z) = eq0_W * (alpha - limb~(z)) + eq1_W.
        // So `eq0_W * limb~(z) - ((1 - xi) * h1 + xi * h3) * kap_W = eq0_W * alpha + eq1_W - b_W`.
        RtieColumnClaim {
            label: "L_tieQ",
            zeta_leaf: w.zeta_leaf.clone(),
            col_coef: eq0_w,
            terms: vec![
                rtie_home_term(&plan, w.q_last[1], -((one - w.xi) * w.kap_last))?,
                rtie_home_term(&plan, w.q_last[3], -(w.xi * w.kap_last))?,
            ],
            rhs: eq0_w * alpha + eq1_w - b_w,
        }
    } else {
        // Odd-affine mode (`0xF5`/`0xF6`): w = (u - 1) / 2.
        RtieColumnClaim {
            label: "L_tieQ",
            zeta_leaf: w.zeta_leaf.clone(),
            col_coef: eq0_w,
            terms: vec![
                rtie_home_term(&plan, w.q_last[1], -(two * (one - w.xi) * w.kap_last))?,
                rtie_home_term(&plan, w.q_last[3], -(two * w.xi * w.kap_last))?,
            ],
            rhs: eq0_w * (two * alpha + one) + two * eq1_w - two * b_w,
        }
    };
    let l_tie_p = RtieHomeClaim {
        label: "L_tieP",
        terms: vec![
            rtie_home_term(&plan, w.q_last[0], (one - w.xi) * w.kap_last)?,
            rtie_home_term(&plan, w.q_last[2], w.xi * w.kap_last)?,
        ],
        rhs: a_w - eq0_w,
    };

    let eq0_t = one - t.zeta_tree;
    let eq1_t = t.zeta_tree;
    let [ta0, tb0, ta1, tb1] = t.children_last;
    let a_t = (one - t.xi) * ta0 + t.xi * ta1;
    let b_t = (one - t.xi) * tb0 + t.xi * tb1;
    let id_t = id_mle(&t.zeta_leaf);

    let l_t = RtieColumnClaim {
        label: "L_T",
        zeta_leaf: t.zeta_leaf.clone(),
        col_coef: eq0_t,
        terms: vec![
            rtie_home_term(&plan, t.q_last[0], (one - t.xi) * t.kap_last)?,
            rtie_home_term(&plan, t.q_last[2], t.xi * t.kap_last)?,
        ],
        rhs: a_t,
    };
    let l_tq = RtieHomeClaim {
        label: "L_TQ",
        terms: vec![
            rtie_home_term(&plan, t.q_last[1], (one - t.xi) * t.kap_last)?,
            rtie_home_term(&plan, t.q_last[3], t.xi * t.kap_last)?,
        ],
        rhs: b_t - (eq0_t * (alpha - id_t) + eq1_t),
    };

    let mut home_qs = w.home_qs;
    home_qs.extend(t.home_qs);

    Ok(RtieVerified {
        plan,
        alpha,
        zeta_leaf_w: w.zeta_leaf,
        zeta_tree_w: w.zeta_tree,
        xi_w: w.xi,
        kappa_w: w.kap_last,
        zeta_leaf_t: t.zeta_leaf,
        zeta_tree_t: t.zeta_tree,
        xi_t: t.xi,
        kappa_t: t.kap_last,
        l_tie_q,
        l_tie_p,
        l_t,
        l_tq,
        cb_w: w.cb,
        cb_t: t.cb,
        blind_w_d: w.blind_d,
        blind_w_c: w.blind_c,
        blind_t_d: t.blind_d,
        blind_t_c: t.blind_c,
        home_qs,
    })
}

/// Parts 9 & 11 masked RTIE verifier strictly keyed on exact `is_v6_exact(stmt)` (`0xF6` only).
pub fn verify_rtie_masked_v6<C: ChallengeField, F: FsChain>(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: C,
    proof: &RtieMaskedProof<C>,
    ch: &mut F,
) -> Result<RtieVerified<C>, (&'static str, Site)> {
    verify_rtie_masked_with_key(&zkml_verifier::fasr_next::is_v6_exact, stmt, n_w, n_t, alpha, proof, ch)
}

/// CC-22 raw-limb masked RTIE verifier strictly keyed on exact `is_v7zk(stmt)` (`0xF7` only).
pub fn verify_rtie_masked_v7<C: ChallengeField, F: FsChain>(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: C,
    proof: &RtieMaskedProof<C>,
    ch: &mut F,
) -> Result<RtieVerified<C>, (&'static str, Site)> {
    verify_rtie_masked_raw_limb_with_key(&zkml_verifier::fasr_next::is_v7zk, stmt, n_w, n_t, alpha, proof, ch)
}

/// Parts 9 & 11 single-limb masked RTIE verifier keyed on `rtie_c1b::rtie_single_masked_at(stmt)`
/// (`0xF5` when Parts 9 & 11 are off `CLEAR_AT_C1B`, and exact `0xF6`; refuses `0xF7` which uses
/// 2-limb raw-limb RTIE via [`verify_rtie_masked_v7`]).
pub fn verify_rtie_masked_c1b<C: ChallengeField, F: FsChain>(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: C,
    proof: &RtieMaskedProof<C>,
    ch: &mut F,
) -> Result<RtieVerified<C>, (&'static str, Site)> {
    verify_rtie_masked_with_key(&crate::skel::v4v::rtie_c1b::rtie_single_masked_at, stmt, n_w, n_t, alpha, proof, ch)
}

impl<C: ChallengeField> RtieVerified<C> {
    /// Evaluate every O_end closing claim (`L_tieQ`, `L_tieP`, `L_T`, `L_TQ`, `L_R7`, `L_CB`,
    /// blind ties) against committed oracle-6 `rtie` home cells `q = 1223..=1382` and check
    /// read-once band completeness.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_oend_homes(
        &self,
        homes: &[(u64, [u64; 4])],
        u_at_zeta_w: C,
        m_at_zeta_t: C,
        blinds_w: [C; 2], // [c_W, d_W]
        blinds_t: [C; 2], // [c_T, d_T]
        outer_evals_w: &[C],
        outer_evals_t: &[C],
    ) -> Result<(), &'static str> {
        self.plan.validate_homes(homes)?;
        if outer_evals_w.len() != self.cb_w.len() || outer_evals_t.len() != self.cb_t.len() {
            return Err(NAME_RTIE_HOME_EVAL);
        }
        // L_R7: c_W - c_T = 0.
        if blinds_w[0] != blinds_t[0] {
            return Err(NAME_RTIE_LR7);
        }
        let ([z1, z2], tail) = rtie_group_point_and_tail::<C>()?;
        let one = C::one();
        let mut by_q = std::collections::BTreeMap::<u64, C>::new();
        for &(q, cells) in homes {
            let mut f = [C::zero(); 4];
            for k in 0..4 {
                if cells[k] >= super::field::P {
                    return Err(NAME_RTIE_HOME_EVAL);
                }
                f[k] = C::from_base(B::from(cells[k]));
            }
            let mle = f[0] * (one - z1) * (one - z2)
                + f[1] * z1 * (one - z2)
                + f[2] * (one - z1) * z2
                + f[3] * z1 * z2;
            by_q.insert(q, tail * mle);
        }

        // Enforce read-once across all claims (every q in plan is consumed exactly once).
        let mut reads = std::collections::BTreeMap::<u64, usize>::new();
        let mut eval_terms = |terms: &[RtieHomeTerm<C>]| -> Result<C, &'static str> {
            let mut acc = C::zero();
            for t in terms {
                self.plan.check_band(t.q)?;
                if t.cell != self.plan.oend_cell_for(t.q, 0)? {
                    return Err(NAME_RTIE_HOME_EVAL);
                }
                let val = *by_q.get(&t.q).ok_or(super::ft::NAME_RTIE_HOME_MISSING)?;
                *reads.entry(t.q).or_insert(0) += 1;
                acc += t.coef * val;
            }
            Ok(acc)
        };

        // L_tieQ, L_tieP, L_T, L_TQ.
        if self.l_tie_q.col_coef * u_at_zeta_w + eval_terms(&self.l_tie_q.terms)? != self.l_tie_q.rhs {
            return Err(NAME_RTIE_HOME_EVAL);
        }
        if eval_terms(&self.l_tie_p.terms)? != self.l_tie_p.rhs {
            return Err(NAME_RTIE_HOME_EVAL);
        }
        if self.l_t.col_coef * m_at_zeta_t + eval_terms(&self.l_t.terms)? != self.l_t.rhs {
            return Err(NAME_RTIE_HOME_EVAL);
        }
        if eval_terms(&self.l_tq.terms)? != self.l_tq.rhs {
            return Err(NAME_RTIE_HOME_EVAL);
        }

        // Blind ties for d_W, c_W, d_T, c_T.
        for (bt, bval) in [
            (&self.blind_w_d, blinds_w[1]),
            (&self.blind_w_c, blinds_w[0]),
            (&self.blind_t_d, blinds_t[1]),
            (&self.blind_t_c, blinds_t[0]),
        ] {
            if bt.blind_coef * bval + eval_terms(std::slice::from_ref(&bt.home))? != bt.rhs {
                return Err(NAME_RTIE_HOME_EVAL);
            }
        }

        // L_CB for ragged A, ragged B, and every deep level on W and T.
        for (cb_list, outer) in [(&self.cb_w, outer_evals_w), (&self.cb_t, outer_evals_t)] {
            for (lv, &m_eval) in cb_list.iter().zip(outer.iter()) {
                if eval_terms(&lv.off_terms)? + m_eval != lv.sigma {
                    return Err(NAME_RTIE_HOME_EVAL);
                }
            }
        }

        // Read-once completeness: every home q in plan read exact 1 time.
        if reads.len() != self.plan.total() {
            return Err(super::ft::NAME_RTIE_HOME_MISSING);
        }
        if reads.values().any(|&cnt| cnt != 1) {
            return Err(super::ft::NAME_RTIE_HOME_DUP);
        }
        Ok(())
    }
}
