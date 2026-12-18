use crate::attention::FP8_PRODUCT_FRAC_BITS;
use crate::bf16::Bf16;
use crate::cast;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::matmul::{self, Matrix};
use ark_ff::PrimeField;

/// FP8-rescale target: put each operand's max magnitude near this before
/// quantizing, to use FP8's precise mid-range (E4M3 max is 480).
pub const RESCALE_TARGET: f64 = 256.0;

/// Prover-side witness of an operand cast (BF16 stream -> FP8): the FP8
/// values plus their field expansion, SHAREABLE across every projection
/// that consumes the same input matrix (all q/k/v heads of a block read
/// the same normed stream; gate/up read the same MLP input). Casting and
/// committing once instead of once per projection removes the dominant
/// redundancy in a multi-head block.
pub struct CastOperand<F: PrimeField> {
    pub s_a: i32,
    pub fp8: Vec<Fp8>,
    pub mat: Matrix<F>,
}

/// Finest frac bits needed to represent a BF16 vector exactly (max -k over
/// nonzero entries).
pub fn bias_frac_bits(bias: &[Bf16]) -> u32 {
    bias.iter()
        .map(|b| {
            let (_, m, k) = b.dyadic();
            if m != 0 && k < 0 { (-k) as u32 } else { 0 }
        })
        .max()
        .unwrap_or(0)
}

/// 2^e in the field for any (possibly negative) integer exponent.
fn pow2<F: PrimeField>(e: i32) -> F {
    crate::wide::pow2(e)
}

/// Config for one projection. Widths are in log2 (variables).
#[derive(Clone, Copy, Debug)]
pub struct ProjectionConfig {
    pub n_row_vars: usize, // sequence positions
    pub n_k_vars: usize,   // contraction (input) dimension
    pub n_out_vars: usize, // output dimension
    pub s_w: i32,          // weight's static pow2 scale (public, from load)
}

impl ProjectionConfig {
    /// Exact-dyadic frac bits of the unscaled wide product+bias, given the
    /// operand scale s_a chosen at prove time.
    fn wide_frac_bits(&self, s_a: i32) -> u32 {
        let f = FP8_PRODUCT_FRAC_BITS as i32 + s_a + self.s_w;
        assert!(f >= 0, "wide frac bits went negative (scales too large): {f}");
        f as u32
    }
}

pub struct ProjectionWitness<F: PrimeField, Tout: Dyadic> {
    pub p: Matrix<F>,
    pub wide_evals: Vec<F>,
    pub out: Vec<Tout>,
    pub frac: u32,
}

pub fn projection_witness<F: PrimeField, Tout: Dyadic + Send + Sync>(
    cfg: &ProjectionConfig,
    operand: &CastOperand<F>,
    w_fp8: &[Fp8],
    bias: Option<&[Bf16]>,
) -> ProjectionWitness<F, Tout> {
    let seq = 1usize << cfg.n_row_vars;
    let outd = 1usize << cfg.n_out_vars;
    let s_a = operand.s_a;
    assert_eq!(operand.mat.evals.len(), seq << cfg.n_k_vars);
    assert_eq!(w_fp8.len(), 1usize << (cfg.n_k_vars + cfg.n_out_vars));

    let p = crate::profile::timed("wit.matmul", || {
        matmul::matmul_fp8_weight_witness(&operand.mat, w_fp8, cfg.n_k_vars, cfg.n_out_vars)
    });

    let inv = pow2::<F>(-(s_a + cfg.s_w));
    let mut wide_evals: Vec<F> = p.evals.iter().map(|v| *v * inv).collect();
    if let Some(bias_vals) = bias {
        for i in 0..seq {
            for j in 0..outd {
                wide_evals[i * outd + j] += bias_vals[j].to_field::<F>();
            }
        }
    }
    // The bias (BF16) can be finer than the product, so widen the frac to fit.
    let frac = match bias {
        Some(bias_vals) => cfg.wide_frac_bits(s_a).max(bias_frac_bits(bias_vals)),
        None => cfg.wide_frac_bits(s_a),
    };
    let out: Vec<Tout> = crate::profile::timed("wit.cast", || cast::cast_values(&wide_evals, frac));
    ProjectionWitness { p, wide_evals, out, frac }
}
