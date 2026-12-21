use crate::hash_pcs::LigeroPcs;
use crate::resident::model::faithful_inference::InferenceDims;
use crate::resident::model::train_sound as tr;
use crate::shard_bind::{verify_shard, DatasetCommitment, ShardFault, ShardOpening, TokenOpening};
use crate::transcript::Transcript;

/// The PUBLISHED endpoints of a run.
///
/// `c0` and `cn` are Merkle roots in the one canonical master order
/// ([`tr::master_commitments_flat`]): the tied embedding, then each layer's
/// `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`. They are commitments, not weights:
/// publishing them discloses nothing, which is the whole reason the anchor can
/// be public while the model is private.
#[derive(Clone, Debug)]
pub struct RunAnchor {
    /// The initial model. Whoever publishes it is asserting "this is the
    /// checkpoint the run started from"; this verifier takes it as given.
    pub c0: Vec<[u8; 32]>,
    /// The final model.
    pub cn: Vec<[u8; 32]>,
    /// The index the run's first step declares. Normally `0`; a parameter so a
    /// SEGMENT of a long run can be verified against two intermediate anchors
    /// without renumbering (which is what an auditor sampling a run does).
    pub first_step: u64,

    pub dataset: Option<DatasetBinding>,
}

/// The published dataset and the schedule over it.
#[derive(Clone, Copy, Debug)]
pub struct DatasetBinding {
    pub dataset: DatasetCommitment,
    /// The schedule permutation key, committed once at setup.
    pub kappa: [u8; 32],
    pub workers: u32,
    pub seqs_per_worker: u32,
    /// Which worker's chain this is.
    pub worker: u32,
}

/// One step, reduced to what the run-level STRUCTURE depends on: its index and
/// the two lists of master roots.
///
/// Deliberately not a borrow of the whole statement. The structural checks are
/// exactly the ones that need no proof, and keeping them over a type this small
/// is what makes them cheap to execute exhaustively.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepLink {
    pub step: u64,
    pub inputs: Vec<[u8; 32]>,
    /// `None` is a step that committed no successor: refused, because a run's
    /// last step needs outputs too (they are `C_N`).
    pub outputs: Option<Vec<[u8; 32]>>,
}

/// Which run-level obligation failed. Named rather than boolean, for the same
/// reason [`ShardFault`] is: an operator's bug and an operator's lie should be
/// distinguishable in a log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunFault {
    /// A run with no steps proves nothing, and would otherwise vacuously satisfy
    /// every check below.
    Empty,
    /// Obligation (2). This is what a REPLAYED step looks like: presenting step
    /// `t`'s proof twice gives two statements declaring the same index.
    StepIndex { at: usize, declared: u64, expected: u64 },
    /// The run runs off the end of the index space: `first_step + at` does not
    /// fit in a `u64`.
    ///
    /// A named fault rather than an arithmetic accident, because it WAS an
    /// arithmetic accident: round 12 found `first_step + i as u64` overflowing,
    /// which panics under debug assertions and WRAPS in release. In release a
    /// run anchored at `first_step = u64::MAX - 1` would have accepted the index
    /// sequence `…, u64::MAX, 0, 1, …`, at which point the index no longer
    /// orders the chain, which is the one thing it is there for.
    IndexOverflow { at: usize },
    /// A step committed no output masters, so there is nothing to chain to.
    MissingOutputs { at: usize },
    /// Two steps disagree about how many masters the model has.
    Arity { at: usize, declared: usize, expected: usize },
    /// Obligation (3). This is what a REORDERED, INSERTED or DELETED step looks
    /// like: step `at`'s outputs are not step `at+1`'s inputs.
    Link { at: usize },
    /// Obligation (4): the run does not start at the published `C₀`.
    InitialAnchor,
    /// Obligation (4): the run does not end at the published `C_N`.
    FinalAnchor,
    /// Obligation (1): the step's own argument refused.
    Step { at: usize },

    Architecture { at: usize },
    /// The anchor carries a dataset and the step carries no shard opening.
    MissingShard { at: usize },
    /// Obligation (5).
    Shard { at: usize, fault: ShardFault },
}

/// Everything a run-level verifier needs about one step.
pub struct RunStep<'a> {
    pub commitments: &'a tr::TrainStepCommitments,
    pub public: &'a tr::TrainStepPublic<'a>,
    /// The auditor's copy of the batch. Checked against
    /// `public.tokens` by the step's own verifier: which is what makes the
    /// shard check below a statement about this step.
    pub tokens: &'a TokenOpening<'a>,
    pub proof: &'a tr::TrainStepProof,
    /// The Merkle opening of this step's batch into the published dataset.
    /// Required iff [`RunAnchor::dataset`] is `Some`.
    pub shard: Option<&'a ShardOpening>,
}

/// Do two steps describe the same MODEL?
///
/// The seven architectural var counts, and deliberately **not** `n_s_vars`. The
/// sequence length is a property of the BATCH, not of the model: an operator
/// with a ragged last batch has done nothing wrong: and where it matters it is
/// already pinned from the other side: with a published dataset the batch shape
/// is forced to `seqs_per_worker · seq_len`
/// ([`crate::shard_bind::verify_shard`]'s `SeqShape` and `BatchShape` rows), and
/// the step's own verifier frames `ids.len()` against `2^n_s_vars`. Refusing it
/// here would be a protocol decision about what a run may look like; the other
/// seven are not a decision at all, because a model that changes its width
/// mid-run is not one model.
fn same_architecture(a: &InferenceDims, b: &InferenceDims) -> bool {
    InferenceDims { n_s_vars: 0, ..*a } == InferenceDims { n_s_vars: 0, ..*b }
}

fn roots(c: &tr::TrainStepCommitments) -> Vec<[u8; 32]> {
    tr::master_commitments_flat(c).iter().map(|c| c.root).collect()
}

/// The [`StepLink`] of one step's statement.
pub fn step_link(c: &tr::TrainStepCommitments, step: u64) -> StepLink {
    StepLink {
        step,
        inputs: roots(c),
        outputs: c.next.as_ref().map(|n| n.iter().map(|c| c.root).collect()),
    }
}

/// **THE RUN'S SHAPE**: indices, links, and both anchors. No proof is replayed.
///
/// This is the whole of reuse, reorder, insert and delete. Each of the four is a
/// statement about which statements are adjacent, and each is refused here by a
/// named fault rather than by an incidental arithmetic failure three arguments
/// down.
pub fn check_run_structure(links: &[StepLink], anchor: &RunAnchor) -> Result<(), RunFault> {
    let Some(first) = links.first() else { return Err(RunFault::Empty) };
    let n_masters = anchor.c0.len();
    // A MODEL WITH NO WEIGHTS satisfies every comparison below by having nothing
    // to compare, so an anchor over an empty master list accepted any sequence of
    // empty links (round 12). `verify_run` would have caught it one obligation
    // later: no real step has zero masters: but `check_run_structure` is `pub`,
    // is documented as "the run's shape", and a vacuous `Ok` out of it is the same
    // failure `RunFault::Empty` exists to prevent one level up.
    if n_masters == 0 {
        return Err(RunFault::Arity { at: 0, declared: 0, expected: 1 });
    }
    if anchor.cn.len() != n_masters {
        return Err(RunFault::Arity { at: 0, declared: anchor.cn.len(), expected: n_masters });
    }
    for (i, l) in links.iter().enumerate() {
        let Some(expected) = anchor.first_step.checked_add(i as u64) else {
            return Err(RunFault::IndexOverflow { at: i });
        };
        if l.step != expected {
            return Err(RunFault::StepIndex { at: i, declared: l.step, expected });
        }
        if l.inputs.len() != n_masters {
            return Err(RunFault::Arity { at: i, declared: l.inputs.len(), expected: n_masters });
        }
        match &l.outputs {
            None => return Err(RunFault::MissingOutputs { at: i }),
            Some(o) if o.len() != n_masters => {
                return Err(RunFault::Arity { at: i, declared: o.len(), expected: n_masters })
            }
            Some(_) => {}
        }
    }
    if first.inputs != anchor.c0 {
        return Err(RunFault::InitialAnchor);
    }
    for (i, pair) in links.windows(2).enumerate() {
        // Unwrapped above: every `outputs` is `Some` and every list has the same
        // length by the loop over `links`.
        if pair[0].outputs.as_ref() != Some(&pair[1].inputs) {
            return Err(RunFault::Link { at: i });
        }
    }
    if links.last().and_then(|l| l.outputs.as_ref()) != Some(&anchor.cn) {
        return Err(RunFault::FinalAnchor);
    }
    Ok(())
}

/// **THE RUN-LEVEL VERIFIER.** Accepts only a genuine run: see the module doc
/// for the five obligations and, just as importantly, for the four things this
/// does not establish.
///
/// `label` is the transcript domain the steps were proved under; each step gets
/// its own fresh transcript, exactly as a standalone verifier would.
pub fn verify_run(
    pcs: &LigeroPcs,
    label: &'static [u8],
    steps: &[RunStep<'_>],
    anchor: &RunAnchor,
) -> Result<(), RunFault> {
    // OBLIGATION (6) FIRST, because it is the cheapest row here and because it
    // is the most basic: a sequence of steps that describe different models is
    // not a run of one model, whatever its roots do. See
    // [`RunFault::Architecture`] and the module doc's scope list for what this
    // does NOT close: the other per-step publics (`rope_cfg`, `master_frac`,
    // `softmax_frac`, the SiLU specs) are still unpinned between steps, and
    // pinning them is a protocol decision rather than a comparison, because some
    // of them may legitimately move from step to step.
    if let Some(first) = steps.first() {
        for (i, s) in steps.iter().enumerate().skip(1) {
            if !same_architecture(&first.public.dims, &s.public.dims) {
                return Err(RunFault::Architecture { at: i });
            }
        }
    }

    let links: Vec<StepLink> =
        steps.iter().map(|s| step_link(s.commitments, s.public.step)).collect();
    // STRUCTURE NEXT: it is the cheap half, and a run that is not a run should
    // not cost an auditor N whole-model verifications to find out.
    check_run_structure(&links, anchor)?;

    for (i, s) in steps.iter().enumerate() {
        let mut t = Transcript::new(label);
        if tr::verify_train_step_sound_with_policy(
            pcs,
            s.commitments,
            s.public,
            s.tokens,
            &mut t,
            s.proof,
            tr::VerifyPolicy::CHAINED,
        )
        .is_none()
        {
            return Err(RunFault::Step { at: i });
        }
        // The step's own verifier has now established that `s.tokens` opens
        // `s.public.tokens`, so the ids below are the statement's batch and not
        // merely a vector the caller supplied.
        if let Some(d) = &anchor.dataset {
            let Some(op) = s.shard else { return Err(RunFault::MissingShard { at: i }) };
            let seqs = s.tokens.as_sequences(d.dataset.seq_len);
            if let Err(fault) = verify_shard(
                &d.dataset,
                &d.kappa,
                d.workers,
                d.seqs_per_worker,
                s.public.step,
                d.worker,
                &seqs,
                op,
            ) {
                return Err(RunFault::Shard { at: i, fault });
            }
        }
    }
    Ok(())
}
