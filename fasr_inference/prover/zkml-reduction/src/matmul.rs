use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;

/// An MLE evaluation claim: "the polynomial takes `value` at `point`".
///
/// The claim currency of the whole chained/commit-nothing argument: every
/// reduction consumes claims and emits claims, and the terminal ones are
/// discharged against a commitment. `point` is in the codebase-wide row-major,
/// little-endian `[col_vars ++ row_vars]` opening order.
///
/// The type parameter is intentionally UNBOUNDED: base-field reductions use
/// `EvalClaim<Goldilocks>` (or any `PrimeField`), while the STARK-bet extension
/// spine uses `EvalClaim<Goldilocks2>` so a claim's point and value live in
/// GF(p²): the base+ext split (see `stark::attn::ext`). Call sites keep their
/// own `PrimeField`/`Field` bounds; the struct just carries the data.
#[derive(Clone, Debug)]
pub struct EvalClaim<F> {
    pub point: Vec<F>,
    pub value: F,
}

/// A row-major matrix of field elements: `index = col + row * 2^n_col_vars`, so
/// column variables occupy the LOW-order bits of an opening point and row
/// variables the high-order ones. That convention is `S`: a claim point means
/// nothing unless both parties index the same way.
#[derive(Clone, Debug)]
pub struct Matrix<F: PrimeField> {
    pub evals: Vec<F>, // row-major: index = col + row * 2^n_col_vars
    pub n_row_vars: usize,
    pub n_col_vars: usize,
}

impl<F: PrimeField> Matrix<F> {
    pub fn new(evals: Vec<F>, n_row_vars: usize, n_col_vars: usize) -> Self {
        assert_eq!(evals.len(), 1usize << (n_row_vars + n_col_vars));
        Self { evals, n_row_vars, n_col_vars }
    }

    pub fn get(&self, row: usize, col: usize) -> F {
        self.evals[col + row * (1usize << self.n_col_vars)]
    }

    pub fn mle(&self) -> DenseMultilinearExtension<F> {
        DenseMultilinearExtension::from_evaluations_slice(self.n_row_vars + self.n_col_vars, &self.evals)
    }
}
