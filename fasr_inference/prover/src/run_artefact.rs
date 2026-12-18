use zkml_verifier::wire::{self, Reader, WireError};

use crate::shard_bind::{DatasetCommitment, ShardOpening, TokenCommitment, TokenOpening};
use crate::train_run::{DatasetBinding, RunAnchor, StepLink};

/// File magic. Version it, because a decoder that silently accepts an older
/// layout is how a length becomes a frac.
pub const MANIFEST_MAGIC: &[u8; 8] = b"ZKMLRUN2";
/// One step's magic. DIFFERENT from the manifest's, so handing the verifier a
/// manifest where a step belongs is a decode error rather than a confusing
/// arity failure four checks later.
pub const STEP_MAGIC: &[u8; 8] = b"ZKMLSTP2";

pub const ARTEFACT_VERSION: u32 = 2;

/// Magic then version, or refuse. `BadTag` = not this kind of file at all,
/// `BadFraming` = this kind of file, wrong layout.
fn check_header(r: &mut Reader<'_>, magic: &[u8; 8]) -> Result<(), WireError> {
    if r.take(8)? != magic {
        return Err(WireError::BadTag);
    }
    if r.u32()? != ARTEFACT_VERSION {
        return Err(WireError::BadFraming);
    }
    Ok(())
}

/// The published run: both anchors, where the numbering starts, and the dataset
/// the run was scheduled over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunManifest {
    pub c0: Vec<[u8; 32]>,
    pub cn: Vec<[u8; 32]>,
    pub first_step: u64,
    pub n_steps: u64,
    pub dataset: Option<DatasetBindingWire>,
}

/// [`DatasetBinding`] as data. A separate type only because `DatasetBinding` is
/// `Copy` and holds a `DatasetCommitment`; keeping the wire type in this module
/// means `train_run` stays free of any encoding concern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DatasetBindingWire {
    pub root: [u8; 32],
    pub n_seq: u64,
    pub seq_len: u32,
    pub kappa: [u8; 32],
    pub workers: u32,
    pub seqs_per_worker: u32,
    pub worker: u32,
}

impl DatasetBindingWire {
    pub fn binding(&self) -> DatasetBinding {
        DatasetBinding {
            dataset: DatasetCommitment {
                root: self.root,
                n_seq: self.n_seq,
                seq_len: self.seq_len,
            },
            kappa: self.kappa,
            workers: self.workers,
            seqs_per_worker: self.seqs_per_worker,
            worker: self.worker,
        }
    }
}

/// One step of the run, as the auditor receives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepArtefact {
    /// The index the step's own statement declares (it is absorbed, so this is
    /// not free-floating metadata: see `TrainStepPublic::step`).
    pub step: u64,
    /// The step's INPUT master roots, in `master_commitments_flat` order.
    pub inputs: Vec<[u8; 32]>,
    /// The step's OUTPUT master roots: `TrainStepCommitments::next`.
    pub outputs: Vec<[u8; 32]>,

    pub token_ids: Vec<u64>,
    pub token_salt: [u8; 32],
    /// The batch commitment the step's STATEMENT published. The out-of-process
    /// verifier recomputes `H(tag ‖ step ‖ salt ‖ len ‖ ids)` and compares ,
    /// which is what makes the shard check below a statement about this step's
    /// batch rather than about a vector somebody supplied.
    pub token_commitment: TokenCommitment,
    /// The Merkle opening of the batch into the published dataset. Required iff
    /// the manifest carries a dataset.
    pub shard: Option<ShardOpening>,
    /// **A PROVER ASSERTION, NOT EVIDENCE**, and no longer the only thing on
    /// offer. True iff the process that produced this file also ran
    /// `verify_train_step_sound_with_policy(.., CHAINED)` over the step. It is
    /// kept because a run written by an older prover still has it and because a
    /// disagreement between it and the auditor's own verdict is worth seeing;
    /// nothing in the program treats it as a reason to accept.
    pub argument_verified_in_process: bool,
    /// **THE STEP'S STATEMENT**, `zkml_verifier::train_step::TrainStepStatement`
    /// encoded. Opaque here on purpose: this module owns the RUN's shape, and
    /// giving it a second copy of the statement's field list is how two
    /// definitions of one thing start.
    ///
    /// `None` is a run written before obligation (1) crossed: the auditor then
    /// says so and falls back to obligations (2)–(5), which is what it always
    /// did. It is an `Option` rather than a required field because a decoder that
    /// silently accepts an older layout is how a length becomes a frac, and the
    /// alternative was a second file magic.
    pub statement: Option<Vec<u8>>,
    /// …and the step's PROOF, `zkml_proto::train_wire` encoded. Present exactly
    /// when [`Self::statement`] is: half a crossing is not a crossing.
    pub proof: Option<Vec<u8>>,
}

impl StepArtefact {
    /// The structural view `train_run::check_run_structure` consumes.
    pub fn link(&self) -> StepLink {
        StepLink {
            step: self.step,
            inputs: self.inputs.clone(),
            outputs: Some(self.outputs.clone()),
        }
    }

    /// The ids as `usize`, for [`TokenOpening`].
    pub fn ids(&self) -> Vec<usize> {
        self.token_ids.iter().map(|&t| t as usize).collect()
    }

    pub fn sequences(&self, seq_len: u32) -> Vec<Vec<u32>> {
        TokenOpening::new(&self.ids(), self.token_salt).as_sequences(seq_len)
    }

    /// Recompute the batch commitment from the opening and compare it with the
    /// one the statement published.
    ///
    /// This is the auditor's half of the join. In process,
    /// `verify_train_step_sound` refuses an opening that does not open
    /// `TrainStepPublic::tokens`; out of process the argument is not replayed, so
    /// this recomputation is the only thing tying the ids the shard check uses to
    /// the ids the step declared. Without it the shard proof would establish
    /// that SOME sequence sits at the scheduled slot, about which the step has
    /// said nothing.
    pub fn tokens_open_their_commitment(&self) -> bool {
        let ids = self.ids();
        TokenOpening::new(&ids, self.token_salt).commitment(self.step) == self.token_commitment
    }
}

impl RunManifest {
    pub fn anchor(&self) -> RunAnchor {
        RunAnchor {
            c0: self.c0.clone(),
            cn: self.cn.clone(),
            first_step: self.first_step,
            dataset: self.dataset.as_ref().map(|d| d.binding()),
        }
    }
}

// ---------------------------------------------------------------------------
// encode
// ---------------------------------------------------------------------------

fn put_roots(w: &mut Vec<u8>, v: &[[u8; 32]]) {
    wire::put_vec(w, v, |w, r| wire::put_arr32(w, r));
}

fn get_roots(r: &mut Reader<'_>) -> Result<Vec<[u8; 32]>, WireError> {
    r.vec(|r| r.arr32())
}

pub fn manifest_to_bytes(m: &RunManifest) -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(MANIFEST_MAGIC);
    wire::put_u32(&mut w, ARTEFACT_VERSION);
    put_roots(&mut w, &m.c0);
    put_roots(&mut w, &m.cn);
    wire::put_u64(&mut w, m.first_step);
    wire::put_u64(&mut w, m.n_steps);
    wire::put_opt(&mut w, &m.dataset, |w, d| {
        wire::put_arr32(w, &d.root);
        wire::put_u64(w, d.n_seq);
        wire::put_u32(w, d.seq_len);
        wire::put_arr32(w, &d.kappa);
        wire::put_u32(w, d.workers);
        wire::put_u32(w, d.seqs_per_worker);
        wire::put_u32(w, d.worker);
    });
    w
}

pub fn manifest_from_bytes(buf: &[u8]) -> Result<RunManifest, WireError> {
    let mut r = Reader::new(buf);
    check_header(&mut r, MANIFEST_MAGIC)?;
    let m = RunManifest {
        c0: get_roots(&mut r)?,
        cn: get_roots(&mut r)?,
        first_step: r.u64()?,
        n_steps: r.u64()?,
        dataset: r.opt(|r| {
            Ok(DatasetBindingWire {
                root: r.arr32()?,
                n_seq: r.u64()?,
                seq_len: r.u32()?,
                kappa: r.arr32()?,
                workers: r.u32()?,
                seqs_per_worker: r.u32()?,
                worker: r.u32()?,
            })
        })?,
    };
    r.finish()?;
    Ok(m)
}

pub fn step_to_bytes(s: &StepArtefact) -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(STEP_MAGIC);
    wire::put_u32(&mut w, ARTEFACT_VERSION);
    wire::put_u64(&mut w, s.step);
    put_roots(&mut w, &s.inputs);
    put_roots(&mut w, &s.outputs);
    wire::put_vec(&mut w, &s.token_ids, |w, &t| wire::put_u64(w, t));
    wire::put_arr32(&mut w, &s.token_salt);
    wire::put_arr32(&mut w, &s.token_commitment.digest);
    wire::put_u64(&mut w, s.token_commitment.n_tokens);
    wire::put_opt(&mut w, &s.shard, |w, o| {
        wire::put_vec(w, &o.paths, |w, p| put_roots(w, p));
    });
    wire::put_bool(&mut w, s.argument_verified_in_process);
    wire::put_opt(&mut w, &s.statement, |w, b| wire::put_bytes(w, b));
    wire::put_opt(&mut w, &s.proof, |w, b| wire::put_bytes(w, b));
    w
}

pub fn step_from_bytes(buf: &[u8]) -> Result<StepArtefact, WireError> {
    let mut r = Reader::new(buf);
    check_header(&mut r, STEP_MAGIC)?;
    let s = StepArtefact {
        step: r.u64()?,
        inputs: get_roots(&mut r)?,
        outputs: get_roots(&mut r)?,
        token_ids: r.vec(|r| r.u64())?,
        token_salt: r.arr32()?,
        token_commitment: TokenCommitment { digest: r.arr32()?, n_tokens: r.u64()? },
        shard: r.opt(|r| Ok(ShardOpening { paths: r.vec(get_roots)? }))?,
        argument_verified_in_process: r.bool()?,
        statement: r.opt(|r| r.bytes())?,
        proof: r.opt(|r| r.bytes())?,
    };
    // BOTH OR NEITHER. A file carrying a statement and no proof (or the reverse)
    // is not a weaker crossing, it is an ill-formed one, and letting it decode
    // would hand the auditor a case to get wrong later.
    if s.statement.is_some() != s.proof.is_some() {
        return Err(WireError::BadTag);
    }
    r.finish()?;
    Ok(s)
}
