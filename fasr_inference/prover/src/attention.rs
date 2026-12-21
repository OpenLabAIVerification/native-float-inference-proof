use crate::fp8::Fp8;
use crate::matmul::{self, Matrix};
use crate::wide_exp::{self, WideExpTables};
use ark_ff::PrimeField;

// **MOVED to `zkml_reduction::scale`**: `FP8_PRODUCT_FRAC_BITS` and
// `fp8_wide_frac` are SCALE ALGEBRA, and `stark::mlp::ext`'s verifier half reads
// them, so they belong with the rest of the ledger in the auditor's crate.
// Re-exported here, one definition, every old path unchanged.
pub use zkml_reduction::scale::{fp8_wide_frac, FP8_PRODUCT_FRAC_BITS};

pub use zkml_reduction::stark::layer_ext::ATTN_EXP_OUT_FRAC_BITS;

#[derive(Clone, Copy, Debug)]
pub struct AttentionConfig {
    /// KV sequence length (columns of S, rows of K/V) = 2^n_seq_vars. For the
    /// full/prefill path this equals the query length; for a KV-cached decode
    /// step it is the (padded) cache capacity.
    pub n_seq_vars: usize,
    /// Query sequence length (rows of Q/S/O) = 2^n_qseq_vars. Equals n_seq_vars
    /// for the symmetric (full-sequence) path; for an incremental decode step
    /// it is the number of NEW query rows (typically 1 -> n_qseq_vars = 0),
    /// attended against the whole cached K/V.
    pub n_qseq_vars: usize,
    /// Absolute position of query row 0, used to place the causal mask: query
    /// row i (absolute position q_base + i) may attend key j iff j <= q_base+i.
    /// 0 for the full path; = cached length for an incremental step.
    pub q_base: usize,
    /// Must be even: head_dim = 2^n_dim_vars a power of 4, so that
    /// 1/sqrt(head_dim) = 2^-(n_dim_vars/2) is exact.
    pub n_dim_vars: usize,
    /// Causal (GPT-style) masking: positions j > i get a large negative
    /// constant added to their scaled score, chosen so the wide-exp
    /// tables map them to probability EXACTLY 0. The mask is a PUBLIC
    /// constant matrix: both sides derive its values and commitment
    /// independently, and the masked-score commitment is a pure
    /// homomorphic addition -- causality costs no new proof machinery.
    pub causal: bool,
    pub exp_cfg: wide_exp::WideExpConfig,
}

// **MOVED to `zkml_reduction::stark::layer_ext`**: the causal-mask magnitude is
// what `resident::attn::sound::causal_mask_spec` rebuilds the PUBLIC mask from on
// the verify side, so it is a constant the auditor reads, and it crossed for the
// same reason `ATTN_EXP_OUT_FRAC_BITS` did.
pub use zkml_reduction::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2;

impl AttentionConfig {
    pub fn new(n_seq_vars: usize, n_dim_vars: usize) -> Self {
        Self::with_causal(n_seq_vars, n_dim_vars, false)
    }

    pub fn with_causal(n_seq_vars: usize, n_dim_vars: usize, causal: bool) -> Self {
        // ONE definition, in the auditor's crate: `resident::attn::sound::
        // wide_exp_tables_spec` is the verifier RECOMPUTING these tables and
        // refusing the prover's, so a second copy of the derivation here would
        // be exactly the divergence that check exists to detect.
        let exp_cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(n_dim_vars);
        // Symmetric (full-sequence) path: query length == KV length, base 0.
        Self { n_seq_vars, n_qseq_vars: n_seq_vars, q_base: 0, n_dim_vars, causal, exp_cfg }
    }

    /// Incremental (KV-cached decode) config: `n_qseq_vars` NEW query rows at
    /// absolute base position `q_base`, attended against a (padded) cache of
    /// `2^n_kv_vars` keys/values. Always causal. The score/exp table sizing
    /// depends only on head_dim, so it matches the full path.
    pub fn incremental(n_qseq_vars: usize, n_kv_vars: usize, n_dim_vars: usize, q_base: usize) -> Self {
        let mut cfg = Self::with_causal(n_kv_vars, n_dim_vars, true);
        cfg.n_qseq_vars = n_qseq_vars;
        cfg.q_base = q_base;
        cfg
    }

    fn inv_sqrt_d_log2(&self) -> u32 {
        (self.n_dim_vars as u32) / 2
    }

    /// The public causal-mask matrix at the scaled-score scale: for query row
    /// i (absolute position q_base + i) and key column j, 0 iff j <= q_base+i,
    /// else -2^CAUSAL_MASK_MAGNITUDE_LOG2. Shape: 2^n_qseq_vars x 2^n_seq_vars.
    fn causal_mask_evals<F: PrimeField>(&self) -> Vec<F> {
        let qseq = 1usize << self.n_qseq_vars;
        let kv = 1usize << self.n_seq_vars;
        let m = F::from(2u64).pow([CAUSAL_MASK_MAGNITUDE_LOG2 as u64]);
        let mut evals = Vec::with_capacity(qseq * kv);
        for i in 0..qseq {
            let pos = self.q_base + i;
            for j in 0..kv {
                evals.push(if j <= pos { F::zero() } else { -m });
            }
        }
        evals
    }
}

/// integer tables (converted through correctly-rounded f64 ops only),
/// rowwise normalization, FP8 cast. Both sides call this identically.
fn p8_from_digit_rows<'a, F: PrimeField>(
    digit_rows: impl Iterator<Item = &'a Vec<Vec<u64>>>,
    tables: &WideExpTables<F>,
    n_qseq_vars: usize,
    n_kv_vars: usize,
) -> Matrix<F> {
    let qseq = 1usize << n_qseq_vars;
    let kv = 1usize << n_kv_vars;
    let mut evals = Vec::with_capacity(qseq * kv);
    for digits in digit_rows {
        let exps: Vec<f64> = digits.iter().map(|row| tables.exp_f64_from_digits(row)).collect();
        let denom: f64 = exps.iter().sum();
        for e in exps {
            evals.push(Fp8::quantize(e / denom).to_field::<F>());
        }
    }
    Matrix::new(evals, n_qseq_vars, n_kv_vars)
}

/// The full attention witness for one head: every tensor the argument
/// commits, computable WITHOUT the transcript (all challenge-independent).
/// A caller may compute witnesses for many heads in parallel and batch
/// their commitments (lever #3); `prove_with_witness` then replays the
/// argument in the original transcript order.
pub struct AttentionWitness<F: PrimeField> {
    pub s: Matrix<F>,
    pub p8: Matrix<F>,
    pub o: Matrix<F>,
    pub o8_fp8: Vec<Fp8>,
    pub o8_evals: Vec<F>,
}

fn requantize_values<F: PrimeField>(wide_values: &[F], frac_bits: u32) -> Vec<Fp8> {
    wide_values
        .iter()
        .map(|v| {
            let (sign, mag) = crate::wide::decompose_exact_dyadic(*v, frac_bits, 64)
                .expect("wide value not an exact dyadic at the declared frac_bits");
            Fp8::quantize_dyadic(sign, mag, -(frac_bits as i32))
        })
        .collect()
}

/// Computes the head's witness chain: S = Q*Kt, scaled+masked scores,
/// per-row softmax digits (identical to what `wide_exp::prove` derives),
/// P8, O = P8*V, O8 = fp8(O).
pub fn witness<F: PrimeField>(
    cfg: &AttentionConfig,
    tables: &WideExpTables<F>,
    q: &Matrix<F>,
    kt: &Matrix<F>,
    v: &Matrix<F>,
) -> AttentionWitness<F> {
    let qseq = 1usize << cfg.n_qseq_vars;
    let kv = 1usize << cfg.n_seq_vars;
    let s = crate::profile::timed("attn.wit", || matmul::matmul(q, kt));

    let h = cfg.inv_sqrt_d_log2();
    let inv_scale = crate::wide::pow2::<F>(-(h as i32));
    let mut scaled_evals: Vec<F> = s.evals.iter().map(|x| *x * inv_scale).collect();
    if cfg.causal {
        for (val, m) in scaled_evals.iter_mut().zip(cfg.causal_mask_evals::<F>().iter()) {
            *val += m;
        }
    }

    let (p8, o, o8_fp8, o8_evals) = crate::profile::timed("attn.wit", || {
        let digit_rows: Vec<Vec<Vec<u64>>> = (0..qseq)
            .map(|i| wide_exp::score_digits(&scaled_evals[i * kv..(i + 1) * kv], &cfg.exp_cfg).1)
            .collect();
        let p8 = p8_from_digit_rows(digit_rows.iter(), tables, cfg.n_qseq_vars, cfg.n_seq_vars);
        let o = matmul::matmul(&p8, v);
        let o8_fp8 = requantize_values(&o.evals, FP8_PRODUCT_FRAC_BITS);
        let o8_evals: Vec<F> = o8_fp8.iter().map(|x| x.to_field()).collect();
        (p8, o, o8_fp8, o8_evals)
    });

    AttentionWitness { s, p8, o, o8_fp8, o8_evals }
}
