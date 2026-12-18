//! **The 2-position committed wide-exp, PROVER half.**
//!
//! The verifier half: and the whole design, the two derived bounds and the
//! reason the exp vector does not move: is
//! [`zkml_reduction::committed_wide_exp`], re-exported below so call sites spell
//! one path. What is here is only what needs `LigeroProverState`, a type
//! `zkml-reduction` may not name (`tcb_scan::banned_prover_names`); the split
//! follows `committed_cast_lean`'s precedent exactly.

pub use zkml_reduction::committed_wide_exp::*;

use crate::committed_cast::prove_logup_virtual_ext;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{
    commit_owned_maybe_gpu, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState,
    MultilinearPcs, MultilinearPcsExt, MultilinearPcsProve,
};
use crate::logup_ftree::{
    absorb_e, commit_col_hiding, folded_leaf, pad_table_ext, prove_ftree_side_at,
    prove_ftree_side_folded, FTreeGpu,
};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{eval_base_at_ext, prove3_ext_stacked};
use crate::transcript::Transcript;
use zkml_reduction::committed_cast_logup::ExtTableIndex;
use zkml_reduction::logup_ftree_verify::{
    FTreeSharedTableProof, FTreeSideProof, SHARED_ALPHA_INSTANCES,
};

/// Log2 of the rows per task of [`build_witness_rows`] on the prove path.
pub const WEXP_WITNESS_CHUNK_LOG: usize = 4;

pub fn wexp_witness_par_on() -> bool {
    crate::runtime::flag("ZKML_WEXP_WITNESS_PAR")
}

/// [`build_witness`] per `2^k` rows, written back by position.
pub fn build_witness_rows(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
    k: usize,
) -> Option<WexpWitness> {
    use rayon::prelude::*;
    use std::mem::MaybeUninit;
    let (rows, cols) = (p.rows(), p.cols());
    if k >= p.n_row_vars || s_max.len() != rows || rho.len() != rows * cols {
        return build_witness(p, tab, s_max, rho);
    }
    let width = 1usize << k;
    let mut cs: Vec<Vec<B>> = (0..N_COLS).map(|_| Vec::with_capacity(rows * cols)).collect();
    let mut mm: Vec<B> = Vec::with_capacity(rows * cols);
    let mut sm: Vec<Vec<B>> = (0..N_SM_COLS).map(|_| Vec::with_capacity(rows)).collect();
    let mut denom: Vec<u64> = Vec::with_capacity(rows);
    // Task `b` owns chunk `b` of every output, in the copy order below.
    let mut tasks: Vec<Vec<&mut [MaybeUninit<B>]>> = (0..rows >> k)
        .map(|_| Vec::with_capacity(N_COLS + 1 + N_SM_COLS))
        .collect();
    for col in cs.iter_mut().chain(std::iter::once(&mut mm)) {
        let spare = &mut col.spare_capacity_mut()[..rows * cols];
        for (b, ch) in spare.chunks_mut(width * cols).enumerate() {
            tasks[b].push(ch);
        }
    }
    for col in sm.iter_mut() {
        let spare = &mut col.spare_capacity_mut()[..rows];
        for (b, ch) in spare.chunks_mut(width).enumerate() {
            tasks[b].push(ch);
        }
    }
    let denoms = denom.spare_capacity_mut()[..rows].par_chunks_mut(width);
    tasks.into_par_iter().zip(denoms).enumerate().try_for_each(|(b, (dst, dn))| {
        let r0 = b << k;
        // Only the mask depends on the row index: the block at `row_lo + r0`.
        let q = WexpParams { n_row_vars: k, mask: p.mask.map(|lo| lo + r0), ..*p };
        let s = &s_max[r0..r0 + width];
        let w = build_witness(&q, tab, s, &rho[r0 * cols..(r0 + width) * cols])?;
        assert!(w.cols.len() == N_COLS && w.sm.len() == N_SM_COLS && w.denom.len() == width);
        let src = w.cols.iter().chain(std::iter::once(&w.mm)).chain(w.sm.iter());
        for (d, c) in dst.into_iter().zip(src) {
            assert_eq!(d.len(), c.len());
            for (x, &v) in d.iter_mut().zip(c) {
                x.write(v);
            }
        }
        for (x, &v) in dn.iter_mut().zip(&w.denom) {
            x.write(v);
        }
        Some(())
    })?;
    // SAFETY: every task returned and asserted a full write of its chunks.
    unsafe {
        cs.iter_mut().chain(std::iter::once(&mut mm)).for_each(|c| c.set_len(rows * cols));
        sm.iter_mut().for_each(|c| c.set_len(rows));
        denom.set_len(rows);
    }
    Some(WexpWitness { cols: cs, mm, sm, denom })
}

/// Prove one block. `s_max` / `rho` are exactly what
/// `stark::wide_exp_ext::witness_deltas` hands the reveal path, so the two arms
/// are fed from one witness and the exp vector cannot diverge between them.
pub fn prove_committed_wide_exp(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?**: the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(EvalClaim<E>, Vec<u128>, CommittedWideExpProof)> {
    let wit = build_witness(p, tab, s_max, rho)?;
    prove_from_witness(p, tab, &wit, exp_claim, transcript, private)
}

/// **PHASE 1: commit every column and absorb the statement.** No challenge is
/// squeezed, which is the whole point: the SHARED-α arm runs this for EVERY
/// block of the layer before the layer's one α exists, and the per-block arms
/// run it as their own step 1, so there is one body.
///
/// Holds the Ligero prover states and BORROWS the witness: a staged layer is
/// `B` blocks' worth of columns resident at once, and copying them would double
/// the memory this arm is spending.
pub struct StagedWexpBlock<'a> {
    pub p: &'a WexpParams,
    pub wit: &'a WexpWitness,
    /// One state per column on the as-built arm; EMPTY on the fused one, where
    /// [`StagedWexpBlock::fused`] carries the two.
    provers: Vec<LigeroProverState<B>>,
    sm_provers: Vec<LigeroProverState<B>>,
    /// `(element-arity, row-arity)`: the fused arm's two prover states.
    fused: Option<(LigeroProverState<B>, LigeroProverState<B>)>,
    pub col_comms: Vec<LigeroCommitment>,
    pub sm_comms: Vec<LigeroCommitment>,

    private: bool,
    /// `HidingPolicy::ACTIVATIONS`, carried for the same reason.
    acts: bool,
}

/// [`StagedWexpBlock`]: commit, then [`absorb_statement`].
pub fn stage_wexp_block<'a>(
    p: &'a WexpParams,
    wit: &'a WexpWitness,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?**: the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides the
    // `s_max` limb columns' width and hiding class; see [`sm_n_vars`].
    private: bool,
    // `HidingPolicy::ACTIVATIONS` off the statement: `AttnPublic::
    // hide_activations`. See `fused_col_hides`.
    acts: bool,
) -> Option<StagedWexpBlock<'a>> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    let n_vars = p.n_vars();
    let n = 1usize << n_vars;
    if wit.cols.len() != N_COLS || wit.cols.iter().any(|c| c.len() != n) || wit.mm.len() != n {
        return None;
    }
    if wit.sm.len() != N_SM_COLS || wit.sm.iter().any(|c| c.len() != p.rows()) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    let sm_nv = sm_n_vars(p.n_row_vars, private);

    let hide_col = fused_col_hides(private, acts);
    if wexp_fused_on() {
        // **THE FUSED ARM: ONE commitment per ARITY.** Slot-major, the
        // `committed_rowscale` idiom: `msg[slot·2^n + i]` makes every column a
        // SUB-CUBE, so a claim on slot `s` at `z` is a claim here at
        // `[z ‖ bin(s)]` (`fused_point`) and nothing else about the argument
        // moves. Two commitments and not one because the element-arity columns
        // hide only under `ZKML_HIDE=activations` while the `s_max` limbs HIDE
        // under any private profile, and one Ligero matrix has one pad; see
        // `wexp_fused_on` and `wexp_activations_hide_on`.
        let (col_pr, col_cm, sm_pr, sm_cm) = {
            let _g = crate::profile::scope("cwexp.data_commit");
            // **THE ACTIVATION HIDING CLASS** (`fused_col_hides`): off by
            // default, in which case `cnv` is `fused_col_n_vars`, the `resize`
            // is a no-op and the pad is 0, so this commits byte-identically to
            // what it did before the class existed. On, the fusion is the
            // `with_hiding` one and its single batched opening carries the pad
            // and a fresh mask row.
            let cnv = fused_col_n_vars_at(p, hide_col);
            match crate::gpu1to1_hook!(
                A1c,
                "H20a:a1c.commit",
                crate::gpu1to1::a1c::hook_data_commit_fused(
                    p,
                    wit,
                    cnv,
                    hide_col,
                    sm_nv,
                    fused_sm_n_vars(p.n_row_vars, private),
                    private,
                )
            ) {
                Some(r) => r,
                None => {
                    let mut msg = fused_col_message(&wit.cols, cnv);
                    msg.resize(1usize << cnv, B::from(0u64));
                    let (col_pr, col_cm) =
                        commit_owned_maybe_gpu(&pcs, msg, cnv, hide_col, wexp_commit_gpu_on());
                    let snv = fused_sm_n_vars(p.n_row_vars, private);
                    let sm_msg = match crate::gpu1to1_hook!(
                        A1b,
                        "H17b:a1b.columns",
                        crate::gpu1to1::a1b::hook_sm_message(&wit.sm, sm_nv)
                    ) {
                        Some(m) => m,
                        None => fused_sm_message(&wit.sm, sm_nv),
                    };
                    let (sm_pr, sm_cm) = MultilinearPcs::<B>::commit_owned_with_pad(
                        &pcs,
                        sm_msg,
                        snv,
                        Some(zkml_reduction::hash_pcs::pad_len(snv, QUERIES, private)),
                    );
                    (col_pr, col_cm, sm_pr, sm_cm)
                }
            }
        };
        let (col_comms, sm_comms) = (vec![col_cm], vec![sm_cm]);
        absorb_statement(transcript, p, &col_comms, &sm_comms, &wit.denom, &pcs);
        return Some(StagedWexpBlock {
            p,
            wit,
            provers: Vec::new(),
            sm_provers: Vec::new(),
            fused: Some((col_pr, sm_pr)),
            col_comms,
            sm_comms,
            private,
            acts,
        });
    }
    let mut provers = Vec::with_capacity(N_COLS);
    let mut col_comms = Vec::with_capacity(N_COLS);
    let mut sm_provers = Vec::with_capacity(N_SM_COLS);
    let mut sm_comms = Vec::with_capacity(N_SM_COLS);
    {
        let _g = crate::profile::scope("cwexp.data_commit");
        if let Some((a, b, c, d)) = crate::gpu1to1_hook!(
            A1c,
            "H20b:a1c.commit",
            crate::gpu1to1::a1c::hook_data_commit_cols(p, wit, sm_nv, private)
        ) {
            (provers, col_comms, sm_provers, sm_comms) = (a, b, c, d);
        } else {
        for c in &wit.cols {
            let (pr, cm) = MultilinearPcs::<B>::commit(&pcs, c, n_vars);
            provers.push(pr);
            col_comms.push(cm);
        }
        // The three `s_max` limb columns are ROW-ARITY, hence a separate list ,
        // and ZERO-EXTENDED to a width the hiding pad is legal at when the run is
        // private ([`sm_n_vars`]; `sm_nv == p.n_row_vars` and the `resize` is a
        // no-op otherwise, so an `open` run commits byte-identically).
        for c in &wit.sm {
            let mut msg = c.clone();
            msg.resize(1usize << sm_nv, B::from(0u64));
            // NOT `commit_col_hiding`: these are `2^9`–`2^13`-element columns and
            // that helper routes a CUDA build through `commit_gpu`, which is a
            // behaviour change on the open arm for nothing. `pad_len` is 0 when
            // `private` is false, and `commit_with_pad(.., 0)` is bit-identical
            // to the `commit` this line used to be (`pad_override` resolves
            // `Some(0)` and `None` to the same `pad_cols`).
            let (pr, cm) = MultilinearPcs::<B>::commit_with_pad(
                &pcs,
                &msg,
                sm_nv,
                zkml_reduction::hash_pcs::pad_len(sm_nv, QUERIES, private),
            );
            sm_provers.push(pr);
            sm_comms.push(cm);
        }
        }
    }
    absorb_statement(transcript, p, &col_comms, &sm_comms, &wit.denom, &pcs);
    Some(StagedWexpBlock { p, wit, provers, sm_provers, fused: None, col_comms, sm_comms, private, acts })
}

/// `ZKML_WEXP_COMMIT_GPU`: the fused element column commits on the device.
fn wexp_commit_gpu_on() -> bool {
    zkml_reduction::runtime::flag("ZKML_WEXP_COMMIT_GPU")
}

/// The fused ELEMENT-ARITY message: the [`N_COLS`] columns concatenated
/// slot-major, allocated at the committed width `2^cnv` so the caller's
/// zero-fill of the filler slot (and any hiding extension) does not reallocate.
/// Built once per block, to commit; P2's batch reads the columns themselves.
pub(crate) fn fused_col_message(cols: &[Vec<B>], cnv: usize) -> Vec<B> {
    if let Some(m) =
        crate::gpu1to1_hook!(A1b, "H17a:a1b.columns", crate::gpu1to1::a1b::hook_col_message(cols, cnv))
    {
        return m;
    }
    let mut msg = Vec::with_capacity(1usize << cnv);
    for c in cols {
        msg.extend_from_slice(c);
    }
    msg
}

/// The fused ROW-ARITY message: the three `s_max` limbs, each zero-extended to
/// [`sm_n_vars`] first ([`sm_point`]'s cube), concatenated slot-major into FOUR
/// slots. The fourth is zero filler and no claim point selects it.
pub(crate) fn fused_sm_message(sm: &[Vec<B>], sm_nv: usize) -> Vec<B> {
    let rows = 1usize << sm_nv;
    let mut msg = vec![B::from(0u64); rows << N_SM_SLOT_VARS];
    for (slot, c) in sm.iter().enumerate() {
        msg[slot * rows..slot * rows + c.len()].copy_from_slice(c);
    }
    msg
}

/// What [`prove_wexp_shared_lookup`] hands back: the layer's table sides (one
/// per [`SHARED_ALPHA_INSTANCES`]), and per block its [`SplitSides`] plus the
/// `(ζ_elem, ζ_row)` each instance's openings go at.
pub struct WexpSharedLookup {
    pub shared: FTreeSharedTableProof,
    pub sides: Vec<([SplitSides; SHARED_ALPHA_INSTANCES], [LkPoint<Vec<E>>; SHARED_ALPHA_INSTANCES])>,
    pub lambda: E,
    pub mu: E,
}

pub fn prove_wexp_shared_lookup(
    tab: &TabExp,
    hib: u32,
    staged: &[StagedWexpBlock<'_>],
    // The layer's PUBLIC block count (`causal_blocks × n_q_heads`), screened
    // here so the two sides refuse the same shape: `verify_wexp_shared_lookup`.
    n_blocks: usize,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?**: the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<WexpSharedLookup> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    if staged.is_empty() || staged.len() != n_blocks {
        return None;
    }
    // HOISTED for `wexp_ftree_on`'s reason: `merged_table` enters a rayon
    // region two lines down.
    let gpu = FTreeGpu::from_env();
    let pcs = LigeroPcs { queries: QUERIES };
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = {
        let _g = crate::profile::scope("cwexp.table_build");
        merged_table(tab, hib, lambda, mu)
    };

    fn elem<'b>(st: &'b StagedWexpBlock<'_>) -> (&'b [B], &'b [B], &'b [B]) {
        let c = &st.wit.cols;
        (&c[C_LO], &c[C_T0], &c[C_HI])
    }
    fn row<'b>(st: &'b StagedWexpBlock<'_>) -> (&'b [B], &'b [B], &'b [B]) {
        let s = &st.wit.sm;
        (&s[SM_LO], &s[SM_T0], &s[SM_HI])
    }

    let mut m = vec![0u64; table.len()];

    {
        let _g = crate::profile::scope("cwexp.mult_agg");

        match crate::gpu1to1_hook!(
            A1b,
            "H18:a1b.mult",
            crate::gpu1to1::a1b::hook_mult_agg(&table, staged, lambda, mu)
        ) {
            Some(Some(dm)) => m = dm,
            Some(None) => return None,
            None => {
        let idx = ExtTableIndex::new(&table);
        for st in staged {
            for (lo, t0, hi) in [elem(st), row(st)] {
                idx.multiplicities_into_at(2 * lo.len(), folded_leaf(lo, t0, hi, lambda, mu), &mut m)?;
            }
        }
            }
        }
    }
    let (t_pad, m_pad) = pad_table_ext(&table, &m);
    drop(m);
    let n_t = t_pad.len().trailing_zeros() as usize;
    // THE FLOOR, SCREENED ON THIS SIDE TOO (`fix-one-grep-for-siblings`): the
    // verifier refuses a shape whose `SHARED_ALPHA_INSTANCES`-α bound is under
    // `MIN_SOUNDNESS_BITS`, so proving one would be producing an unverifiable
    // `.zkp`. Public-shape arithmetic, identical on both sides.
    {
        let n_vars: Vec<usize> = staged.iter().flat_map(|st| split_side_vars(st.p)).collect();
        if zkml_reduction::logup_ftree_verify::shared_alpha_soundness_bits(&n_vars, n_t)
            < zkml_reduction::hash_pcs::MIN_SOUNDNESS_BITS
        {
            return None;
        }
    }
    // THE AGGREGATED COLUMN IS THE LAYER'S RESIDUAL MULTISET. Summing the
    // blocks' vectors does not launder them: see
    // `logup_ftree_verify::verify_ftree_shared_with`'s `hide_m`.
    let hide_m =
        zkml_reduction::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
    let (m_prover, m_comm) =
        crate::profile::timed("arg.ftree.mcommit", || commit_col_hiding(&pcs, &m_pad, n_t, hide_m));

    // FS: the public table and the AGGREGATED multiplicity commitment bind
    // before the FIRST α: and every block's columns were bound in phase 1,
    // which is what makes one α legitimate for all of them. Both bind once: they
    // are the same objects for every instance.
    absorb_e(transcript, &table);
    pcs.absorb_commitment_root(&m_comm, transcript);

    let mut per_inst: Vec<(Vec<(SplitSides, LkPoint<Vec<E>>)>, FTreeSideProof, E, LigeroProofExt)> =
        Vec::with_capacity(SHARED_ALPHA_INSTANCES);
    for _ in 0..SHARED_ALPHA_INSTANCES {
        let alpha = challenge_goldilocks2(transcript);
        let mut sides = Vec::with_capacity(staged.len());
        // ELEMENT side then ROW side per block: the verifier's flat side order
        // in `verify_wexp_shared_lookup`.
        for st in staged {
            let side = |(lo, t0, hi): (&[B], &[B], &[B]), t: &mut Transcript| {
                prove_ftree_side_folded(lo, t0, hi, lambda, mu, alpha, t, gpu)
            };
            let (elem, z_elem, _pw, _qw) = side(elem(st), transcript)?;
            let (row, z_row, _pw, _qw) = side(row(st), transcript)?;
            sides.push((SplitSides { elem, row }, LkPoint::Split { elem: z_elem, row: z_row }));
        }

        let (tab_side, zeta_t, _pt, _qt) = crate::profile::timed("cwexp.table_side", || {
            prove_ftree_side_at(&t_pad, Some(&m_pad), alpha, transcript, gpu)
        })?;
        // The SAME `m_prover`, re-opened: `M` is α-independent, so there is one
        // commitment and `SHARED_ALPHA_INSTANCES` openings against
        // `hash_pcs::K_MAX_OPENINGS` = 6.
        let (m_at, m_at_proof) = crate::profile::timed("arg.ftree.open", || {
            pcs.open_ext(&m_prover, &zeta_t, transcript)
        });
        per_inst.push((sides, tab_side, m_at, m_at_proof));
    }

    // Written out for two instances, like `verify_ftree_shared_with`'s transpose.
    const _: () = assert!(SHARED_ALPHA_INSTANCES == 2, "the zip below is the two-α case");
    let (s1, tab1, mat1, mpf1) = per_inst.pop()?;
    let (s0, tab0, mat0, mpf0) = per_inst.pop()?;
    let sides = s0
        .into_iter()
        .zip(s1)
        .map(|((a, za), (b, zb))| ([a, b], [za, zb]))
        .collect();

    Some(WexpSharedLookup {
        shared: FTreeSharedTableProof {
            m_comm,
            tab: [tab0, tab1],
            m_at: [mat0, mat1],
            m_at_proof: [mpf0, mpf1],
        },
        sides,
        lambda,
        mu,
    })
}

pub fn prove_from_witness(
    p: &WexpParams,
    tab: &TabExp,
    wit: &WexpWitness,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?**: the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(EvalClaim<E>, Vec<u128>, CommittedWideExpProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    // HOISTED: `wexp_ftree_on` is a thread-local under test and rayon does not
    // propagate thread-locals. `TabExp::pair_table`: two rayon regions below ,
    // is where a lazy read would land, and it would silently produce the LogUp
    // arm on a run that asked for the tree. See the flag's doc.
    let ftree = wexp_ftree_on();
    assert!(
        !wexp_shared_alpha_on(),
        "the SHARED-α arm is a LAYER object and does not come through the per-block entry point: \
         `resident::attn::sound` stages every block, runs one `prove_wexp_shared_lookup`, then \
         finishes each block. Reaching here with the flag on is a wiring defect, not a fallback."
    );
    let n_vars = p.n_vars();
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    if exp_claim.point.len() != n_vars {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };

    // 1. Commit every column, then absorb the whole public statement.
    let st = stage_wexp_block(p, wit, transcript, private, wexp_activations_hide_on())?;

    // 2. The merged lookup: FOUR slots, one instance, a VIRTUAL witness.
    // GF(p²)-valued, and that is a soundness requirement: `merged_table`.
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = {
        let _g = crate::profile::scope("cwexp.table_build");
        merged_table(tab, hib, lambda, mu)
    };
    let wvals = lookup_witness(p, &wit.cols, &wit.sm, lambda, mu);
    // NO LIFT: `WexpLookup`'s doc. Both vectors are already GF(p²)-valued here,
    // because λ and μ have to be (`merged_table`'s 2^-103 vs 2^-39).
    let (lookup, pt_b) = if ftree {
        let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
        let hide_m =
            zkml_reduction::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
        let (f, zeta) =
            crate::logup_ftree::prove_ftree_virtual(&wvals, &table, &pcs, transcript, hide_m)?;
        (WexpLookup::FTree(f), zeta)
    } else {
        let (inst, pt) = prove_logup_virtual_ext(&wvals, &table, &pcs, transcript)?;
        (WexpLookup::Logup(inst), pt)
    };
    drop(table);
    prove_wexp_block_finish(&st, tab, lookup, &[LkPoint::Broadcast(pt_b)], exp_claim, transcript)
}

enum ProverSink {
    Direct,
    Fused { col: Vec<(usize, Vec<E>)>, sm: Vec<EvalClaim<E>> },
}

impl ProverSink {
    fn col(
        &mut self,
        st: &StagedWexpBlock<'_>,
        slot: usize,
        z: &[E],
        out: &mut Vec<LigeroProofExt>,
        t: &mut Transcript,
    ) -> E {
        let pcs = LigeroPcs { queries: QUERIES };
        match self {
            ProverSink::Direct => {
                let (v, pf) = pcs.open_ext(&st.provers[slot], z, t);
                out.push(pf);
                v
            }
            ProverSink::Fused { col, .. } => {
                // DEFERRED (#109 P4): the value is written back by `resolve`.
                // Sound to defer because nothing on this arm absorbs it before
                // the discharge: the verifier's `WexpSink::col` only records it.
                col.push((slot, z.to_vec()));
                E::from(0u64)
            }
        }
    }

    fn sm(
        &mut self,
        st: &StagedWexpBlock<'_>,
        slot: usize,
        z: &[E],
        out: &mut Vec<LigeroProofExt>,
        t: &mut Transcript,
    ) -> E {
        let pcs = LigeroPcs { queries: QUERIES };
        match self {
            ProverSink::Direct => {
                let (v, pf) = pcs.open_ext(&st.sm_provers[slot], z, t);
                out.push(pf);
                v
            }
            ProverSink::Fused { sm, .. } => {
                // The limb is zero-extended in the MESSAGE, and every point this
                // arm builds carries ZEROS in the extension coordinates
                // (`sm_point`), so the extension's value there IS the raw limb's
                // at the row half. Evaluating the short vector is the same
                // number, without materialising the padding.
                let v = eval_base_at_ext(&st.wit.sm[slot], &z[..st.p.n_row_vars]);
                sm.push(EvalClaim { point: fused_point(z, slot, N_SM_SLOT_VARS), value: v });
                v
            }
        }
    }

    fn resolve(&self, st: &StagedWexpBlock<'_>) -> Option<Vec<E>> {
        let ProverSink::Fused { col, .. } = self else { return None };
        if let Some(v) =
            crate::gpu1to1_hook!(A1b, "H19:a1b.resolve", crate::gpu1to1::a1b::hook_resolve(st, col))
        {
            return Some(v);
        }
        let mut vals = vec![E::from(0u64); col.len()];
        for (c, evals) in st.wit.cols.iter().enumerate() {
            let idx: Vec<usize> = (0..col.len()).filter(|&i| col[i].0 == c).collect();
            let pts: Vec<&[E]> = idx.iter().map(|&i| col[i].1.as_slice()).collect();
            for (i, v) in idx.into_iter().zip(crate::sumcheck_ext::eval_base_at_ext_points(evals, &pts)) {
                vals[i] = v;
            }
        }
        Some(vals)
    }

    /// The two batches and the two openings, in the verifier's order. `vals` is
    /// [`Self::resolve`]'s output on the fused arm.
    fn discharge(
        self,
        st: &StagedWexpBlock<'_>,
        vals: Option<Vec<E>>,
        t: &mut Transcript,
    ) -> Option<Option<FusedWexpArm>> {
        let (col, sm) = match self {
            ProverSink::Direct => return Some(None),
            ProverSink::Fused { col, sm } => (col, sm),
        };
        let col: Vec<EvalClaim<E>> = col
            .into_iter()
            .zip(vals?)
            .map(|((slot, z), value)| EvalClaim { point: fused_point(&z, slot, N_COL_SLOT_VARS), value })
            .collect();
        let (col_pr, sm_pr) = st.fused.as_ref()?;
        let pcs = LigeroPcs { queries: QUERIES };
        let (p, wit) = (st.p, st.wit);
        // THE SAME DERIVATION AS THE COMMIT, and it has to be: the width the
        // message was committed at and the width its claim points are extended
        // to are one function of one bit (`fused_col_n_vars_at`), so a caller
        // cannot commit at one and open at another. `cnv − p.n_vars()` is
        // `N_COL_SLOT_VARS` plus the pad coordinates, and every one of those is
        // BOOLEAN in every claim point: which is what `prove_batch_slots_ext`
        // reads the slot index out of.
        let hide_col = fused_col_hides(st.private, st.acts);
        let cnv = fused_col_n_vars_at(p, hide_col);
        //
        // SLOT-COLLAPSED (#109 P2, wire v32): the batch runs over the 7 columns
        // themselves at `n_vars`, so the fused message is not rebuilt here at
        // all. The pad coordinates stay ZERO in the emitted point.
        let col = fused_col_claims(col, cnv);
        let cols: Vec<&[B]> = wit.cols.iter().map(|c| c.as_slice()).collect();
        let (c, col_batch, col_extra) = crate::stark::attn::ext::prove_batch_slots_collapsed_ext(
            &cols,
            p.n_vars(),
            N_COL_SLOT_VARS,
            cnv,
            &col,
            t,
        );
        let (_v, col_open) = pcs.open_ext(col_pr, &c.point, t);
        let snv = fused_sm_n_vars(p.n_row_vars, st.private);
        let (c, sm_batch) = crate::stark::attn::ext::prove_batch_slots_ext(
            &fused_sm_message(&wit.sm, sm_n_vars(p.n_row_vars, st.private)),
            snv,
            N_SM_SLOT_VARS,
            &sm,
            t,
        );
        let (_v, sm_open) = pcs.open_ext(sm_pr, &c.point, t);
        // `BatchTwoProofExt` IS `BatchClaimsProof`'s shape: the alias
        // `BatchClaimsProof::into_host` records: and `verify_batch_claims`
        // takes the latter.
        let cvt = |b: crate::stark::attn::ext::BatchTwoProofExt| {
            zkml_reduction::resident::reduce::BatchClaimsProof {
                sumcheck: b.sumcheck,
                f_final: b.f_final,
                masked: None,
            }
        };
        Some(Some(FusedWexpArm {
            col_batch: cvt(col_batch),
            col_extra,
            col_open,
            sm_batch: cvt(sm_batch),
            sm_open,
        }))
    }
}

/// **PHASE 3: everything after the lookup**: the openings at the lookup point,
/// the two degree-1 openings, the stacked zero-check, the exp claim and the
/// emitted scaled claim. One body for all three arms, so a clause cannot hold on
/// one arm only. The verifier twin is
/// [`zkml_reduction::committed_wide_exp::verify_wexp_block_finish`].
pub fn prove_wexp_block_finish(
    st: &StagedWexpBlock<'_>,
    tab: &TabExp,
    lookup: WexpLookup,
    // ONE point for the per-block arms, `SHARED_ALPHA_INSTANCES` for the shared
    // one: the verifier twin's `pts`, and its doc says why each instance needs
    // its own set of column openings.
    pts: &[LkPoint<Vec<E>>],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, Vec<u128>, CommittedWideExpProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    let (p, wit) = (st.p, st.wit);
    let n_vars = p.n_vars();
    let elem_pt = |pt: &LkPoint<Vec<E>>| match pt {
        LkPoint::Broadcast(z) | LkPoint::Split { elem: z, .. } => z.len(),
    };
    if pts.is_empty() || exp_claim.point.len() != n_vars || pts.iter().any(|pt| elem_pt(pt) < n_vars) {
        return None;
    }
    let mut sink = if st.fused.is_some() {
        ProverSink::Fused { col: Vec::with_capacity(COL_CLAIMS), sm: Vec::with_capacity(SM_CLAIMS) }
    } else {
        ProverSink::Direct
    };
    let (mut open_lk, mut open_lk_proof) = (Vec::new(), Vec::new());
    let (mut open_sm_lk, mut open_sm_lk_proof) = (Vec::new(), Vec::new());

    {
        let _g = crate::profile::scope("cwexp.col_open");
        for lk in pts {
            // SPLIT form: the row slots were their own side, so the `s_max` row
            // point is `ζ_row` minus its slot bit: the verifier's twin.
            let (pt_b, row_pt) = match lk {
                LkPoint::Broadcast(z) => (z, &z[p.n_col_vars..n_vars]),
                LkPoint::Split { elem, row } => (elem, &row[..p.n_row_vars]),
            };
            let lk_lo = pt_b[..n_vars].to_vec();
            for c in 0..N_COLS {
                open_lk.push(sink.col(st, c, &lk_lo, &mut open_lk_proof, transcript));
            }
            // The pad coordinates of every `s_max` claim point are ZERO: the
            // lower sub-cube IS the message. See `sm_n_vars`. PER INSTANCE:
            // each α has its own `ζ_k`, so each gets its own row opening: and
            // on the FUSED arm each is a CLAIM raised into the sink, never an
            // opening hoisted out of the loop.
            let lk_row = sm_point(row_pt, p.n_row_vars, st.private);
            for c in 0..N_SM_COLS {
                open_sm_lk.push(sink.sm(st, c, &lk_row, &mut open_sm_lk_proof, transcript));
            }
        }
    }

    // 3. The two DEGREE-1 slots, discharged by opening: see `D1_OPENS`. These
    // go BEFORE the sum-check because the verifier needs them to build its
    // target, and because an opening that lands after the rounds it feeds would
    // be exactly the ordering defect this repo keeps re-finding.
    let (nu, tau, theta) = prover_challenges(transcript, p);
    let d1_pts = d1_points(p, &tau, &theta);
    let (mut open_d1, mut open_d1_proof) = (Vec::new(), Vec::new());
    {
        let _g = crate::profile::scope("cwexp.col_open");
        for &(col, at_row) in D1_OPENS.iter() {
            let z = &d1_pts[usize::from(at_row)];
            open_d1.push(sink.col(st, col, z, &mut open_d1_proof, transcript));
        }
    }

    // 4. The stacked zero-check, FUSED (#109 P3): round 0 reads `(w, f, g)`
    // element by element through `zc_rows` and never stores the `3·4n` E that
    // `zc_columns_materialized` wrote. Same message, folds and transcript bytes
    // (`the_stacked_round0_is_the_materialised_round0_element_for_element`).
    // `cwexp.zc_build` is now only `eq(τ,·)`; the column values moved into
    // `cwexp.zerocheck`.
    let zc_dev = crate::gpu1to1_hook_t!(
        A1c,
        "H21:a1c.zc0",
        transcript,
        crate::gpu1to1::a1c::hook_zerocheck(tab, &wit.cols, &wit.mm, &nu, &tau, p.rows() * p.cols(), transcript)
    );
    let (_sum, zc, zpt, _, zc_f, zc_g) = match zc_dev {
        Some(r) => r,
        None => {
    let at = {
        let _g = crate::profile::scope("cwexp.zc_build");
        zc_rows(tab, &wit.cols, &wit.mm, &nu, &tau)
    };
    let (live, at) = at;
    let r = {
        let _g = crate::profile::scope("cwexp.zerocheck");
        prove3_ext_stacked(p.rows() * p.cols(), live, &at, transcript)
    };
    drop(at);
    r
        }
    };

    let zlo = zpt[..n_vars].to_vec();
    let (mut open_zc, mut open_zc_proof) = (Vec::new(), Vec::new());
    {
        let _g = crate::profile::scope("cwexp.col_open");
        for c in 0..N_COLS {
            open_zc.push(sink.col(st, c, &zlo, &mut open_zc_proof, transcript));
        }
    }

    // 5. The exp claim, then the emitted scaled claim.
    let mut e_at_proof = Vec::new();
    let mut e_at = sink.col(st, C_E, &exp_claim.point, &mut e_at_proof, transcript);
    let pt_s = crate::stark::wide_exp_ext::post_reveal_point(transcript, n_vars);
    let mut out_at = [E::from(0u64); 2];
    let mut out_at_proof = Vec::with_capacity(2);
    for (k, &col) in [C_LO, C_HI].iter().enumerate() {
        out_at[k] = sink.col(st, col, &pt_s, &mut out_at_proof, transcript);
    }

    let out_row = sm_point(&pt_s[p.n_col_vars..], p.n_row_vars, st.private);
    let mut sm_at = Vec::with_capacity(2);
    let mut sm_at_proof = Vec::with_capacity(2);
    for &col in &[SM_LO, SM_HI] {
        sm_at.push(sink.sm(st, col, &out_row, &mut sm_at_proof, transcript));
    }

    let vals = {
        let _g = crate::profile::scope("cwexp.col_open");
        sink.resolve(st)
    };
    if let Some(v) = &vals {
        let dst = open_lk
            .iter_mut()
            .chain(&mut open_d1)
            .chain(&mut open_zc)
            .chain(std::iter::once(&mut e_at))
            .chain(out_at.iter_mut());
        let mut n = 0;
        for (d, &x) in dst.zip(v) {
            *d = x;
            n += 1;
        }
        assert_eq!(n, v.len(), "every deferred value lands in exactly one proof slot");
        assert_eq!(n, open_lk.len() + open_d1.len() + open_zc.len() + 1 + out_at.len());
    }

    // **AND THE FUSED ARM'S ONE DISCHARGE**: after every claim is raised, at
    // the verifier's own place in the stream. `None` on the as-built arm, where
    // nothing above it moved.
    let claim = scaled_claim(p, tab, &sm_at, &out_at, pt_s);
    let fused = sink.discharge(st, vals, transcript)?;
    let d_int: Vec<u128> = wit.denom.iter().map(|&d| d as u128).collect();
    Some((
        claim,
        d_int,
        CommittedWideExpProof {
            col_comms: st.col_comms.clone(),
            sm_comms: st.sm_comms.clone(),
            open_sm_lk,
            open_sm_lk_proof,
            sm_at,
            sm_at_proof,
            denom: wit.denom.clone(),
            lookup,
            open_lk,
            open_lk_proof,
            open_d1,
            open_d1_proof,
            zc,
            zc_f,
            zc_g,
            open_zc,
            open_zc_proof,
            e_at,
            e_at_proof,
            out_at,
            out_at_proof,
            fused,
        },
    ))
}
