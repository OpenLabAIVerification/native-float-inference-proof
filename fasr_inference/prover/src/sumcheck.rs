//! Sumcheck protocol for a claim of the form
//!   sum_{x in {0,1}^n} f(x) * g(x) = claimed_sum
//! where f, g are multilinear extensions with the same number of variables.
//!
//! This is the generic engine; binding the final (f(r), g(r)) claim to
//! actual committed data (a matmul, a lookup, etc.) happens in the modules
//! that use this one.

use crate::transcript::Transcript;
use ark_ff::PrimeField;
use ark_poly::{DenseMultilinearExtension, MultilinearExtension};
use rayon::prelude::*;

pub use zkml_reduction::sumcheck::*;

fn par_min_pairs() -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("ZKML_SC_PAR_MIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1 << 12)
    })
}

/// One sumcheck fold, bind the current free (low-order) variable to `r`,
/// halving the evaluation vector: new[k] = e[2k] + r*(e[2k+1] - e[2k]).
/// Small operands fold IN PLACE (no allocation): writing position k after
/// reading 2k, 2k+1 (both >= k, not yet overwritten) is safe ascending.
/// Large operands keep the allocating parallel map, where the work dwarfs
/// the single allocation. Bit-identical either way (same formula, and field
/// addition is associative so reduction order is irrelevant).
fn fold_in_place<F: PrimeField>(e: &mut Vec<F>, r: F) {
    let half = e.len() / 2;
    if half >= par_min_pairs() {
        let folded: Vec<F> = e.par_chunks_exact(2).map(|p| p[0] + r * (p[1] - p[0])).collect();
        *e = folded;
    } else {
        for k in 0..half {
            e[k] = e[2 * k] + r * (e[2 * k + 1] - e[2 * k]);
        }
        e.truncate(half);
    }
}

fn round_poly2<F: PrimeField>(f: &[F], g: &[F], half: usize) -> (F, F, F) {
    let body = |k: usize| {
        let f0 = f[2 * k];
        let f1 = f[2 * k + 1];
        let g0 = g[2 * k];
        let g1 = g[2 * k + 1];
        let f_at2 = f1 + f1 - f0; // f0 + 2*(f1-f0)
        let g_at2 = g1 + g1 - g0;
        (f0 * g0, f1 * g1, f_at2 * g_at2)
    };
    if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .fold(|| (F::zero(), F::zero(), F::zero()), |(a0, a1, a2), k| {
                let (p0, p1, p2) = body(k);
                (a0 + p0, a1 + p1, a2 + p2)
            })
            .reduce(|| (F::zero(), F::zero(), F::zero()), |(x0, x1, x2), (y0, y1, y2)| (x0 + y0, x1 + y1, x2 + y2))
    } else {
        let (mut s0, mut s1, mut s2) = (F::zero(), F::zero(), F::zero());
        for k in 0..half {
            let (p0, p1, p2) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
        }
        (s0, s1, s2)
    }
}

/// Degree-<=3 round polynomial for sum(f*g*h): evaluations at X=0,1,2,3.
fn round_poly3<F: PrimeField>(f: &[F], g: &[F], h: &[F], half: usize) -> (F, F, F, F) {
    let body = |k: usize| {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let (h0, h1) = (h[2 * k], h[2 * k + 1]);
        let (fd, gd, hd) = (f1 - f0, g1 - g0, h1 - h0);
        let (f2, g2, h2) = (f1 + fd, g1 + gd, h1 + hd);
        let (f3, g3, h3) = (f2 + fd, g2 + gd, h2 + hd);
        (f0 * g0 * h0, f1 * g1 * h1, f2 * g2 * h2, f3 * g3 * h3)
    };
    if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .fold(|| (F::zero(), F::zero(), F::zero(), F::zero()), |(a0, a1, a2, a3), k| {
                let (p0, p1, p2, p3) = body(k);
                (a0 + p0, a1 + p1, a2 + p2, a3 + p3)
            })
            .reduce(|| (F::zero(), F::zero(), F::zero(), F::zero()), |(x0, x1, x2, x3), (y0, y1, y2, y3)| {
                (x0 + y0, x1 + y1, x2 + y2, x3 + y3)
            })
    } else {
        let (mut s0, mut s1, mut s2, mut s3) = (F::zero(), F::zero(), F::zero(), F::zero());
        for k in 0..half {
            let (p0, p1, p2, p3) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
            s3 += p3;
        }
        (s0, s1, s2, s3)
    }
}

/// Runs the prover side of sumcheck for sum(f * g) over the boolean
/// hypercube. Returns the claimed sum, the proof, the final random
/// evaluation point, and (f(point), g(point)) at that point -- the caller
/// is responsible for checking those two final evaluations are authentic
/// (e.g. via direct evaluation for a known witness, or a PCS opening).
pub fn prove<F: PrimeField>(
    f: &DenseMultilinearExtension<F>,
    g: &DenseMultilinearExtension<F>,
    transcript: &mut Transcript,
) -> (F, SumcheckProof<F>, Vec<F>, F, F) {
    assert_eq!(f.num_vars, g.num_vars, "f and g must share num_vars");
    crate::backend::ensure_parallel_pool();
    let num_vars = f.num_vars;

    let mut f_cur = f.evaluations.clone();
    let mut g_cur = g.evaluations.clone();
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut point = Vec::with_capacity(num_vars);

    let mut claimed_sum = F::zero();

    for round in 0..num_vars {
        let half = f_cur.len() / 2;
        // For each pair (eval[2k], eval[2k+1]) the current free variable
        // is bit0 (little-endian): value at X=0 is eval[2k], at X=1 is
        // eval[2k+1]. f(X, k) = eval[2k] + X*(eval[2k+1]-eval[2k]).
        let (s0, s1, s2) = round_poly2(&f_cur, &g_cur, half);
        if round == 0 {
            claimed_sum = s0 + s1;
        }
        let round_poly: RoundPoly<F> = [s0, s1, s2];

        transcript.absorb_field_elements(&round_poly);
        let r: F = transcript.challenge_field_element();

        fold_in_place(&mut f_cur, r);
        fold_in_place(&mut g_cur, r);
        round_polys.push(round_poly);
        point.push(r);
    }

    let f_final = f_cur[0];
    let g_final = g_cur[0];

    (claimed_sum, SumcheckProof { round_polys }, point, f_final, g_final)
}

/// Prover for the TRIPLE product: sum_{x} f(x) * g(x) * h(x). Same
/// contract as `prove`, with three final evaluations to bind. This is
/// the engine behind Hadamard-product claims (eq * a * b), and hence
/// SwiGLU's gate (x) up.
pub fn prove3<F: PrimeField>(
    f: &DenseMultilinearExtension<F>,
    g: &DenseMultilinearExtension<F>,
    h: &DenseMultilinearExtension<F>,
    transcript: &mut Transcript,
) -> (F, Sumcheck3Proof<F>, Vec<F>, F, F, F) {
    assert_eq!(f.num_vars, g.num_vars, "f and g must share num_vars");
    assert_eq!(f.num_vars, h.num_vars, "f and h must share num_vars");
    crate::backend::ensure_parallel_pool();
    let num_vars = f.num_vars;

    let mut f_cur = f.evaluations.clone();
    let mut g_cur = g.evaluations.clone();
    let mut h_cur = h.evaluations.clone();
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut point = Vec::with_capacity(num_vars);
    let mut claimed_sum = F::zero();

    for round in 0..num_vars {
        let half = f_cur.len() / 2;
        // Each factor is multilinear in the free variable X (bit0):
        // v(X) = v0 + X*(v1 - v0), so v(2) = 2*v1 - v0, v(3) = 3*v1 - 2*v0.
        let (s0, s1, s2, s3) = round_poly3(&f_cur, &g_cur, &h_cur, half);
        if round == 0 {
            claimed_sum = s0 + s1;
        }
        let round_poly: RoundPoly3<F> = [s0, s1, s2, s3];

        transcript.absorb_field_elements(&round_poly);
        let r: F = transcript.challenge_field_element();

        fold_in_place(&mut f_cur, r);
        fold_in_place(&mut g_cur, r);
        fold_in_place(&mut h_cur, r);
        round_polys.push(round_poly);
        point.push(r);
    }

    (
        claimed_sum,
        Sumcheck3Proof { round_polys },
        point,
        f_cur[0],
        g_cur[0],
        h_cur[0],
    )
}
