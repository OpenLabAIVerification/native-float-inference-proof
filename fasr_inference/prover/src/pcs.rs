use ark_ec::CurveGroup;
use ark_ff::{One, PrimeField, Zero};
use ark_std::rand::Rng;
use rayon::prelude::*;

pub use crate::goldilocks::eq_weights as eq_evals;

#[derive(Clone)]
pub struct PcsParams<G: CurveGroup> {
    pub col_generators: Vec<G::Affine>, // length 2^n_col
}

pub fn setup<G: CurveGroup, R: Rng>(n_col: usize, rng: &mut R) -> PcsParams<G> {
    // normalize_batch below is internally parallel under arkworks'
    // `parallel` feature -- it must not be the call that implicitly
    // builds rayon's global pool with default (too-small) worker stacks.
    crate::backend::ensure_parallel_pool();
    let generators: Vec<G> = (0..(1usize << n_col)).map(|_| G::rand(rng)).collect();
    PcsParams {
        col_generators: G::normalize_batch(&generators),
    }
}

/// One master generator list from which every row width's params are
/// PREFIXES. With prefix-shared generators, appending zero columns to a
/// row leaves its Pedersen commitment unchanged (zero exponents
/// contribute the identity), which makes two things free:
/// - padding real-model dimensions (768 -> 1024, 50257 -> 65536) is
///   commitment-invariant, and
/// - bias columns / public constant matrices can be added to committed
///   activations purely homomorphically across widths.
pub struct MasterParams<G: CurveGroup> {
    generators: Vec<G::Affine>,
}

pub fn master_setup<G: CurveGroup, R: Rng>(max_n_col: usize, rng: &mut R) -> MasterParams<G> {
    MasterParams { generators: setup::<G, R>(max_n_col, rng).col_generators }
}

impl<G: CurveGroup> MasterParams<G> {
    /// Width-2^n_col params sharing this master's generator prefix.
    pub fn width(&self, n_col: usize) -> PcsParams<G> {
        assert!(
            (1usize << n_col) <= self.generators.len(),
            "master generator list too short for width 2^{n_col}"
        );
        PcsParams { col_generators: self.generators[..(1usize << n_col)].to_vec() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixCommitment<G: CurveGroup> {
    pub row_commitments: Vec<G>, // length 2^n_row
    pub n_row: usize,
    pub n_col: usize,
}

/// Binds a commitment into the Fiat-Shamir transcript. Must be called
/// before deriving any challenge that depends on what was committed --
/// otherwise a prover could adaptively pick the witness after learning
/// the challenge.
pub fn absorb_commitment<G: CurveGroup>(
    transcript: &mut crate::transcript::Transcript,
    commitment: &MatrixCommitment<G>,
) {
    for c in &commitment.row_commitments {
        let mut bytes = Vec::new();
        c.serialize_compressed(&mut bytes).expect("serialization is infallible for in-memory buffers");
        transcript.absorb_bytes(&bytes);
    }
}

fn commit_row<G: CurveGroup>(params: &PcsParams<G>, row: &[G::ScalarField]) -> G {
    crate::backend::msm::<G>(&params.col_generators[..row.len()], row)
}

pub fn commit<G: CurveGroup>(
    params: &PcsParams<G>,
    evals: &[G::ScalarField],
    n_row: usize,
    n_col: usize,
) -> MatrixCommitment<G> {
    assert_eq!(evals.len(), 1usize << (n_row + n_col));
    crate::backend::ensure_parallel_pool();

    let row_commitments = crate::profile::timed("pcs.commit", || {
        crate::backend::msm_batch::<G>(&params.col_generators, evals, 1usize << n_row)
    });
    MatrixCommitment {
        row_commitments,
        n_row,
        n_col,
    }
}

pub fn commit_many<G: CurveGroup>(
    params: &PcsParams<G>,
    matrices: &[&[G::ScalarField]],
    n_row_vars: usize,
    n_col: usize,
) -> Vec<MatrixCommitment<G>> {
    let rows = 1usize << n_row_vars;
    for m in matrices {
        assert_eq!(m.len(), rows << n_col, "matrix shape mismatch");
    }
    crate::backend::ensure_parallel_pool();

    const MIN_BATCH_COL_VARS: usize = 8;
    if n_col < MIN_BATCH_COL_VARS {
        return matrices.iter().map(|m| commit(params, m, n_row_vars, n_col)).collect();
    }

    let concat: Vec<G::ScalarField> = matrices.iter().flat_map(|m| m.iter().copied()).collect();
    let all_rows = crate::profile::timed("pcs.commit", || {
        crate::backend::msm_batch::<G>(&params.col_generators, &concat, rows * matrices.len())
    });
    all_rows
        .chunks(rows)
        .map(|c| MatrixCommitment { row_commitments: c.to_vec(), n_row: n_row_vars, n_col })
        .collect()
}

/// `commit`, but straight from small-alphabet dyadic values (FP8/BF16
/// weights and embeddings) without materializing the field-element matrix
/// on the host. The backend's GPU path ships the packed bits (1-2 bytes
/// per element) and expands them on device from a cached embedding table;
/// the CPU path expands through the same table (dyadic.rs). Both are
/// bit-identical to `commit` over `to_field`-converted values.
pub fn commit_dyadic<T, G>(params: &PcsParams<G>, values: &[T], n_row: usize, n_col: usize) -> MatrixCommitment<G>
where
    T: crate::dyadic::Dyadic + Send + Sync,
    G: CurveGroup,
{
    assert_eq!(values.len(), 1usize << (n_row + n_col));
    crate::backend::ensure_parallel_pool();
    let row_commitments = crate::profile::timed("pcs.commit", || {
        crate::backend::msm_batch_dyadic::<T, G>(&params.col_generators, values, 1usize << n_row)
    });
    MatrixCommitment {
        row_commitments,
        n_row,
        n_col,
    }
}

#[derive(Clone, Debug)]
pub struct EvalProof<F: PrimeField> {
    pub combined_row: Vec<F>, // y, length 2^n_col
}

/// point = [col_vars (n_col of them) ++ row_vars (n_row of them)], matching
/// `DenseMultilinearExtension::evaluate`'s variable order.
pub fn open<F: PrimeField>(
    evals: &[F],
    n_row: usize,
    n_col: usize,
    point: &[F],
) -> (F, EvalProof<F>) {
    assert_eq!(point.len(), n_row + n_col);
    crate::backend::ensure_parallel_pool();
    crate::profile::timed("pcs.open_field", || {
        let (col_vars, row_vars) = point.split_at(n_col);
        let row_len = 1usize << n_col;
        let l = eq_evals(row_vars); // length 2^n_row

        // Each output entry is an independent weighted sum down its column.
        // Serial below the parallel threshold: at M=1 decode (n_row=0) the
        // inner loop is length 1 over `row_len` columns, so rayon dispatch
        // dominates the arithmetic (8725 of these per token). Bit-identical.
        let combine = |j: usize| {
            let mut acc = F::zero();
            for (row_idx, weight) in l.iter().enumerate() {
                acc += *weight * evals[row_idx * row_len + j];
            }
            acc
        };
        let combined_row: Vec<F> = if row_len >= crate::backend::par_min() {
            (0..row_len).into_par_iter().map(combine).collect()
        } else {
            (0..row_len).map(combine).collect()
        };

        let col_eq = eq_evals(col_vars);
        let claimed_eval: F = if row_len >= crate::backend::par_min() {
            combined_row.par_iter().zip(col_eq.par_iter()).map(|(a, b)| *a * b).sum()
        } else {
            combined_row.iter().zip(col_eq.iter()).map(|(a, b)| *a * b).sum()
        };

        (claimed_eval, EvalProof { combined_row })
    })
}

pub fn open_dyadic<T, F>(values: &[T], n_row: usize, n_col: usize, point: &[F]) -> (F, EvalProof<F>)
where
    T: crate::dyadic::Dyadic + Send + Sync,
    F: PrimeField,
{
    assert_eq!(point.len(), n_row + n_col);
    assert_eq!(values.len(), 1usize << (n_row + n_col));
    crate::backend::ensure_parallel_pool();
    crate::profile::timed("pcs.open", || {
        let (col_vars, row_vars) = point.split_at(n_col);
        let l = eq_evals(row_vars);
        let combined_row = crate::backend::row_combine_dyadic(values, 1usize << n_row, 1usize << n_col, &l);

        let col_eq = eq_evals(col_vars);
        let claimed_eval: F = if combined_row.len() >= crate::backend::par_min() {
            combined_row.par_iter().zip(col_eq.par_iter()).map(|(a, b)| *a * b).sum()
        } else {
            combined_row.iter().zip(col_eq.iter()).map(|(a, b)| *a * b).sum()
        };

        (claimed_eval, EvalProof { combined_row })
    })
}

pub use zkml_reduction::pcs::PcsError;

struct DeferredCheck<G: CurveGroup> {
    rows: Vec<G>,
    l: Vec<G::ScalarField>,
    y: Vec<G::ScalarField>,
}

struct BatchGroup<G: CurveGroup> {
    gens: Vec<G::Affine>,
    checks: Vec<DeferredCheck<G>>,
}

struct OpeningBatch<G: CurveGroup> {
    groups: Vec<BatchGroup<G>>,
}

impl<G: CurveGroup> OpeningBatch<G> {
    fn push(&mut self, params: &PcsParams<G>, commitment: &MatrixCommitment<G>, l: &[G::ScalarField], y: &[G::ScalarField]) {
        // Group by generator-set CONTENT. Pointer identity is NOT a safe
        // key: short-lived params clones (e.g. inside a per-block
        // reduce::BindingBatch) can be freed and a different same-width
        // set reallocated at the same address, which would fold a check
        // with the wrong bases. Groups are few, so a linear scan with a
        // same-length content compare is cheap.
        let gens = &params.col_generators;
        let idx = match self
            .groups
            .iter()
            .position(|g| g.gens.len() == gens.len() && (g.gens.as_ptr() == gens.as_ptr() || g.gens == *gens))
        {
            Some(i) => i,
            None => {
                self.groups.push(BatchGroup { gens: gens.clone(), checks: Vec::new() });
                self.groups.len() - 1
            }
        };
        self.groups[idx].checks.push(DeferredCheck {
            rows: commitment.row_commitments.clone(),
            l: l.to_vec(),
            y: y.to_vec(),
        });
    }

    /// The folded check: sum_i rho^i * <l_i, rows_i>  ==  sum_groups
    /// MSM(gens_g, sum_{i in g} rho^i * y_i).
    fn check(&self, transcript: &mut crate::transcript::Transcript) -> Result<(), PcsError> {
        if self.groups.is_empty() {
            return Ok(());
        }
        crate::backend::ensure_parallel_pool();
        let rho: G::ScalarField = transcript.challenge_field_element();

        let mut lhs_points: Vec<G> = Vec::new();
        let mut lhs_scalars: Vec<G::ScalarField> = Vec::new();
        let mut rhs = G::zero();
        let mut power = G::ScalarField::one();
        for group in &self.groups {
            let mut folded_y = vec![G::ScalarField::zero(); group.gens.len()];
            for check in &group.checks {
                power *= rho;
                lhs_points.extend_from_slice(&check.rows);
                lhs_scalars.extend(check.l.iter().map(|w| power * w));
                for (acc, yj) in folded_y.iter_mut().zip(check.y.iter()) {
                    *acc += power * yj;
                }
            }
            rhs += crate::backend::msm::<G>(&group.gens, &folded_y);
        }
        let lhs_bases = G::normalize_batch(&lhs_points);
        let lhs = crate::backend::msm::<G>(&lhs_bases, &lhs_scalars);
        if lhs == rhs {
            Ok(())
        } else {
            Err(PcsError::CommitmentMismatch)
        }
    }
}

thread_local! {
    static ACTIVE_BATCH: std::cell::RefCell<Option<Box<dyn std::any::Any>>> =
        const { std::cell::RefCell::new(None) };
}

/// Scoped activation of deferred binding checks (see module notes above).
pub struct BatchGuard<G: CurveGroup> {
    finalized: bool,
    _curve: std::marker::PhantomData<G>,
}

impl<G: CurveGroup> BatchGuard<G> {
    pub fn activate() -> Self {
        ACTIVE_BATCH.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none(), "an OpeningBatch is already active on this thread");
            *slot = Some(Box::new(OpeningBatch::<G> { groups: Vec::new() }));
        });
        BatchGuard { finalized: false, _curve: std::marker::PhantomData }
    }

    /// Runs the single folded binding check over every deferred opening.
    /// `rho` is drawn from the transcript AFTER all proof data has been
    /// absorbed, so a forger would have to beat a challenge that depends
    /// on their forgery.
    pub fn finalize(mut self, transcript: &mut crate::transcript::Transcript) -> Result<(), PcsError> {
        self.finalized = true;
        let batch = ACTIVE_BATCH
            .with(|slot| slot.borrow_mut().take())
            .expect("guard is active, so the slot is occupied");
        let batch = batch.downcast::<OpeningBatch<G>>().expect("slot holds the curve this guard activated");
        batch.check(transcript)
    }

    /// Drops the deferred checks WITHOUT running them. Only valid on
    /// paths where verification has already failed for another reason.
    pub fn dismiss(mut self) {
        self.finalized = true;
        ACTIVE_BATCH.with(|slot| slot.borrow_mut().take());
    }
}

impl<G: CurveGroup> Drop for BatchGuard<G> {
    fn drop(&mut self) {
        if !self.finalized {
            ACTIVE_BATCH.with(|slot| slot.borrow_mut().take());
            if !std::thread::panicking() {
                panic!("BatchGuard dropped without finalize(): deferred binding checks never ran");
            }
        }
    }
}

pub fn verify<G: CurveGroup>(
    params: &PcsParams<G>,
    commitment: &MatrixCommitment<G>,
    point: &[G::ScalarField],
    claimed_eval: G::ScalarField,
    proof: &EvalProof<G::ScalarField>,
) -> Result<(), PcsError> {
    let (col_vars, row_vars) = point.split_at(commitment.n_col);
    let l = eq_evals(row_vars);

    let deferred = ACTIVE_BATCH.with(|slot| {
        if let Some(batch) = slot.borrow_mut().as_mut() {
            if let Some(batch) = batch.downcast_mut::<OpeningBatch<G>>() {
                batch.push(params, commitment, &l, &proof.combined_row);
                return true;
            }
        }
        false
    });
    if !deferred {
        let binding_ok = crate::profile::timed("pcs.vopen", || {
            let combined_commitment: G = commitment
                .row_commitments
                .iter()
                .zip(l.iter())
                .map(|(c, w)| *c * w)
                .sum();
            let fresh_commitment = commit_row(params, &proof.combined_row);
            combined_commitment == fresh_commitment
        });
        if !binding_ok {
            return Err(PcsError::CommitmentMismatch);
        }
    }

    // (b) the revealed y must actually evaluate to the claimed value.
    let col_eq = eq_evals(col_vars);
    let recomputed: G::ScalarField = proof
        .combined_row
        .iter()
        .zip(col_eq.iter())
        .map(|(a, b)| *a * b)
        .sum();
    if recomputed != claimed_eval {
        return Err(PcsError::EvalMismatch);
    }

    Ok(())
}
