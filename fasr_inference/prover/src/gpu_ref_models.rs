use crate::goldilocks::{Goldilocks, Ext};
use ark_ff::{One, PrimeField, Zero};

/// Canonical u64 of a Goldilocks element: the representation every kernel
/// consumes and produces (re-exported as `gpu_ntt::to_u64`).
#[inline]
pub fn to_u64(f: Goldilocks) -> u64 {
    f.into_bigint().0[0]
}

// ===========================================================================
// Resident BASE-field ops (transpose / sgd / add): models of
// cuda/resident_field_ops.cu, driven by `gpu_ntt::resident_{transpose,sgd,add}_dev`.
// ===========================================================================

/// Model of `zkml_resident_transpose`: `out[c*rows+r] = m[r*cols+c]`.
pub fn resident_field_transpose_model(m: &[Goldilocks], rows: usize, cols: usize) -> Vec<Goldilocks> {
    assert_eq!(m.len(), rows * cols);
    let mut out = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = m[r * cols + c];
        }
    }
    out
}

pub fn resident_field_sgd_model(w: &[Goldilocks], g: &[Goldilocks], lr: Goldilocks) -> Vec<Goldilocks> {
    assert_eq!(w.len(), g.len());
    w.iter().zip(g).map(|(&a, &x)| a - lr * x).collect()
}

pub fn resident_field_add_model(a: &[Goldilocks], b: &[Goldilocks]) -> Vec<Goldilocks> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}

// ===========================================================================
// Resident EXTENSION-field ops (eq / rlc / lift / product-sum): models of
// cuda/gl2_ext_ops.cu, driven by `gpu_ntt::{eq_weights_ext_gpu, rlc_ext_gpu,
// lift_base_to_ext_gpu, product_sum_ext_gpu}`.
//
// BIT-EXACTNESS: pure GF(p²) arithmetic (exact modular add/mul, no rounding), so
// the values equal the host oracle regardless of the device's reduction ORDER;
// what CAN be wrong is the indexing, and that is what these models pin.
// ===========================================================================

/// `cuda/gl2_ext_ops.cu`'s `EQ_MAX_VARS`, mirrored host-side.
///
/// # T8: this cap existed ONLY device-side
///
/// `zkml_gl2_eq_weights` REJECTS `n_vars > EQ_MAX_VARS` (returning `rc = 1` and
/// a null buffer), and [`eq_weights_ext_model`]: the ungated CPU model that
/// exists precisely so a cuda-only branch is testable ("a cuda-gated test is not
/// a test"): had no matching cap, so the model and the kernel disagreed on the
/// DOMAIN: every other cuda↔host constant pair agrees (`EXT_THREADS` /
/// `EXT_CAP_BLOCKS`, `SC3_*`, `RC_THREADS`), this one did not exist to agree.
/// A host caller could therefore satisfy the model and get a null pointer from
/// the device, and nothing off-GPU would say so.
///
/// Pinned by `eq_max_vars_model_matches_the_kernel_domain`, which reads the
/// `#define` out of the `.cu` source so the two cannot drift.
pub const EQ_MAX_VARS_MODEL: usize = 40;

pub fn eq_weights_ext_model_checked(z: &[Ext]) -> Option<Vec<Ext>> {
    if z.len() > EQ_MAX_VARS_MODEL {
        return None;
    }
    Some(eq_weights_ext_model(z))
}

pub fn eq_weights_ext_model(z: &[Ext]) -> Vec<Ext> {
    assert!(
        z.len() <= EQ_MAX_VARS_MODEL,
        "n_vars = {} exceeds the kernel's EQ_MAX_VARS = {EQ_MAX_VARS_MODEL}; \
         zkml_gl2_eq_weights returns rc = 1 and a null buffer here — use \
         `eq_weights_ext_model_checked` if the caller means to handle that",
        z.len()
    );
    let one = Ext::one();
    let n_out = 1usize << z.len();
    (0..n_out)
        .map(|i| {
            let mut acc = one;
            for (j, &zj) in z.iter().enumerate() {
                acc *= if (i >> j) & 1 == 1 { zj } else { one - zj };
            }
            acc
        })
        .collect()
}

pub fn rlc_ext_model(terms: &[(Ext, &[Ext])], n_elems: usize) -> Vec<Ext> {
    (0..n_elems)
        .map(|i| {
            let mut acc = Ext::zero();
            for (c, buf) in terms {
                assert_eq!(buf.len(), n_elems, "rlc_ext_model length mismatch");
                acc += *c * buf[i];
            }
            acc
        })
        .collect()
}

pub fn lift_base_to_ext_model(base: &[Goldilocks]) -> Vec<Ext> {
    base.iter().map(|&b| crate::goldilocks::lift(b)).collect()
}

pub fn product_sum_ext_model(f: &[Ext], g: &[Ext]) -> Ext {
    const EXT_THREADS_MODEL: usize = 256;
    const EXT_CAP_BLOCKS_MODEL: usize = 1024;
    assert_eq!(f.len(), g.len(), "product_sum_ext_model length mismatch");
    let n = f.len();
    if n == 0 {
        return Ext::zero();
    }
    let blocks = n.div_ceil(EXT_THREADS_MODEL).clamp(1, EXT_CAP_BLOCKS_MODEL);
    let stride = blocks * EXT_THREADS_MODEL;
    // Stage 1: per-block grid-stride accumulate + shared-memory tree reduce.
    let partials: Vec<Ext> = (0..blocks)
        .map(|b| {
            let mut sh: Vec<Ext> = (0..EXT_THREADS_MODEL)
                .map(|t| {
                    let mut acc = Ext::zero();
                    let mut i = b * EXT_THREADS_MODEL + t;
                    while i < n {
                        acc += f[i] * g[i];
                        i += stride;
                    }
                    acc
                })
                .collect();
            let mut s = EXT_THREADS_MODEL / 2;
            while s > 0 {
                for t in 0..s {
                    let hi = sh[t + s];
                    sh[t] += hi;
                }
                s >>= 1;
            }
            sh[0]
        })
        .collect();
    // Stage 2: single-block fold of the block partials (same tree).
    let mut sh: Vec<Ext> = (0..EXT_THREADS_MODEL)
        .map(|t| {
            let mut acc = Ext::zero();
            let mut b = t;
            while b < blocks {
                acc += partials[b];
                b += EXT_THREADS_MODEL;
            }
            acc
        })
        .collect();
    let mut s = EXT_THREADS_MODEL / 2;
    while s > 0 {
        for t in 0..s {
            let hi = sh[t + s];
            sh[t] += hi;
        }
        s >>= 1;
    }
    sh[0]
}

// ===========================================================================
// DEGREE-3 resident sum-check (`Sum_x f·g·h`): model of cuda/gl2_sumcheck3.cu,
// driven by `gpu_ntt::sumcheck3_resident_dev`.
//
// This is the kernel that unblocks `GpuPipeline::skip_crypto_oracle`, so its
// model matters more than most: it is checked against `sumcheck_ext::prove3_ext`
// (the host prover whose output the device path must be BIT-IDENTICAL to, so
// `verify3_ext` accepts unchanged), and it is written WITHOUT calling any part
// of that prover: its own round poly, its own fold, its own round loop.
//
// The three pieces below mirror the three device kernels:
//   sc3_round_kernel + sc3_reduce_partials -> `sumcheck3_round_poly_model`
//   sc3_fold_kernel                        -> `sumcheck3_fold_model`
//   the Rust round loop in `sumcheck3_resident_dev` -> `sumcheck3_resident_model`
// ===========================================================================

const SC3_THREADS_MODEL: usize = 256;
const SC3_CAP_BLOCKS_MODEL: usize = 1024;

/// Model of `sc3_round_kernel` + `sc3_reduce_partials`: the DEGREE-3 round
/// polynomial `[s0, s1, s2, s3]`: evaluations of
/// `X -> Σ_k f_k(X)·g_k(X)·h_k(X)` at `X = 0, 1, 2, 3`, where each `*_k(X)` is
/// the multilinear through the pair `(*[2k], *[2k+1])`.
///
/// Four evaluation points, not the degree-2 path's three: `f·g·h` has degree 3
/// in the folded variable, so it takes four samples to determine.
///
/// The higher points are built exactly as the kernel builds them: by REPEATED
/// ADDITION of the pair difference (`fd = f1−f0`, `f2 = f1+fd`, `f3 = f2+fd`),
/// which is where a degree-3 round poly most plausibly drifts from its host twin
/// (writing `f2 = f0 + 2·fd` or extending to `X = −1` instead of `X = 3` both
/// produce a self-consistent prover that no longer matches `verify3_ext`).
///
/// The two-stage block reduction (grid-stride accumulate → shared-memory tree →
/// single-block fold of the block partials) is reproduced as well, to
/// demonstrate in a runnable test that the parallel grouping equals the host's
/// sequential sum: GF(p²) addition is exact modular arithmetic, associative and
/// commutative, so the reduction tree cannot perturb the value.
pub fn sumcheck3_round_poly_model(
    f: &[Ext],
    g: &[Ext],
    h: &[Ext],
) -> [Ext; 4] {
    assert_eq!(f.len(), g.len(), "sumcheck3_round_poly_model length mismatch");
    assert_eq!(f.len(), h.len(), "sumcheck3_round_poly_model length mismatch");
    let half = f.len() / 2;
    // One pair's four contributions, exactly as one device thread computes them.
    let pair = |k: usize| -> [Ext; 4] {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let (h0, h1) = (h[2 * k], h[2 * k + 1]);
        let (fd, gd, hd) = (f1 - f0, g1 - g0, h1 - h0);
        let (f2, g2, h2) = (f1 + fd, g1 + gd, h1 + hd);
        let (f3, g3, h3) = (f2 + fd, g2 + gd, h2 + hd);
        [f0 * g0 * h0, f1 * g1 * h1, f2 * g2 * h2, f3 * g3 * h3]
    };
    if half == 0 {
        return [Ext::zero(); 4];
    }
    let blocks = half.div_ceil(SC3_THREADS_MODEL).clamp(1, SC3_CAP_BLOCKS_MODEL);
    let stride = blocks * SC3_THREADS_MODEL;
    let tree = |mut sh: Vec<[Ext; 4]>| -> [Ext; 4] {
        let mut s = SC3_THREADS_MODEL / 2;
        while s > 0 {
            for t in 0..s {
                let hi = sh[t + s];
                for i in 0..4 {
                    sh[t][i] += hi[i];
                }
            }
            s >>= 1;
        }
        sh[0]
    };
    // Stage 1: per-block grid-stride accumulate + shared-memory tree reduce.
    let partials: Vec<[Ext; 4]> = (0..blocks)
        .map(|b| {
            let sh: Vec<[Ext; 4]> = (0..SC3_THREADS_MODEL)
                .map(|t| {
                    let mut acc = [Ext::zero(); 4];
                    let mut k = b * SC3_THREADS_MODEL + t;
                    while k < half {
                        let p = pair(k);
                        for i in 0..4 {
                            acc[i] += p[i];
                        }
                        k += stride;
                    }
                    acc
                })
                .collect();
            tree(sh)
        })
        .collect();
    // Stage 2: single-block fold of the block partials (same tree).
    let sh: Vec<[Ext; 4]> = (0..SC3_THREADS_MODEL)
        .map(|t| {
            let mut acc = [Ext::zero(); 4];
            let mut b = t;
            while b < blocks {
                for i in 0..4 {
                    acc[i] += partials[b][i];
                }
                b += SC3_THREADS_MODEL;
            }
            acc
        })
        .collect();
    tree(sh)
}

/// Model of `sc3_fold_kernel` (per operand): `out[k] = e[2k] + r·(e[2k+1] − e[2k])`
///: binding the folded variable to the round challenge. Ping-pong on device
/// (dst ≠ src), so no thread reads an index another is writing; in the model that
/// is simply a fresh output vector.
pub fn sumcheck3_fold_model(e: &[Ext], r: Ext) -> Vec<Ext> {
    let half = e.len() / 2;
    (0..half).map(|k| e[2 * k] + r * (e[2 * k + 1] - e[2 * k])).collect()
}

/// Model of `ntt_stage_parallel`, one loop per launch. `tw[j] = omega^j`, `n >= 4`.
pub fn ntt_stage_parallel_model(data: &mut [Goldilocks], tw: &[Goldilocks], m_rows: usize, n: usize) {
    let bf = |a: &mut [Goldilocks], x: usize, y: usize, w: Goldilocks| {
        let v = a[y] * w;
        let u = a[x];
        a[x] = u + v;
        a[y] = u - v;
    };
    let logn = n.trailing_zeros() as usize;
    let total = m_rows * n;
    for e in 0..total {
        let (row, i) = (e >> logn, (e & (n - 1)) as u32);
        let j = (i.reverse_bits() >> (32 - logn)) as usize;
        if (i as usize) < j {
            data.swap(row * n + i as usize, row * n + j);
        }
    }
    let mut s = 1usize;
    for _ in 0..(3 - logn % 3) % 3 {
        let h = 1usize << (s - 1);
        for b in 0..total / 4 {
            let (row, q) = (b >> (logn - 2), b & ((n >> 2) - 1));
            let j = q & (h - 1);
            let base = row * n + ((q >> (s - 1)) << (s + 1)) + j;
            let (sh1, sh2) = (logn - s, logn - s - 1);
            let (w1, w20, w21) = (tw[j << sh1], tw[j << sh2], tw[(j + h) << sh2]);
            bf(data, base, base + h, w1);
            bf(data, base + 2 * h, base + 3 * h, w1);
            bf(data, base, base + 2 * h, w20);
            bf(data, base + h, base + 3 * h, w21);
        }
        s += 2;
    }
    while s < logn {
        let h = 1usize << (s - 1);
        for b in 0..total / 8 {
            let (row, q) = (b >> (logn - 3), b & ((n >> 3) - 1));
            let j = q & (h - 1);
            let base = row * n + ((q >> (s - 1)) << (s + 2)) + j;
            let (sh1, sh2, sh3) = (logn - s, logn - s - 1, logn - s - 2);
            let (w1, w20, w21) = (tw[j << sh1], tw[j << sh2], tw[(j + h) << sh2]);
            for k in [0, 2, 4, 6] {
                bf(data, base + k * h, base + (k + 1) * h, w1);
            }
            for k in [0, 4] {
                bf(data, base + k * h, base + (k + 2) * h, w20);
                bf(data, base + (k + 1) * h, base + (k + 3) * h, w21);
            }
            for k in 0..4 {
                bf(data, base + k * h, base + (k + 4) * h, tw[(j + k * h) << sh3]);
            }
        }
        s += 3;
    }
}

/// Model of the WHOLE degree-3 resident sum-check: the `zkml_gl2_sc3_*` round
/// loop `gpu_ntt::sumcheck3_resident_dev` drives: per round, emit the degree-3
/// round poly, absorb its 8 base limbs into the transcript, squeeze the GF(p²)
/// challenge, fold all three operands by it. Returns
/// `(claimed_sum, round_polys, point, f_final, g_final, h_final)`.
///
/// The claimed sum is `rp[0] + rp[1]` of ROUND 0: `Σ_x f·g·h` split over the
/// first variable's two halves: and the absorb order is
/// `[s0.c0, s0.c1, s1.c0, s1.c1, s2.c0, s2.c1, s3.c0, s3.c1]`, i.e. each
/// evaluation as its two base limbs, in evaluation order. Both are pinned
/// against `sumcheck_ext::prove3_ext` by
/// `sumcheck3_resident_model_matches_prove3_ext`; the transcript one is the
/// load-bearing half, since a divergent absorb yields a self-consistent proof
/// that `verify3_ext` rejects.
#[allow(clippy::type_complexity)]
pub fn sumcheck3_resident_model(
    f: &[Ext],
    g: &[Ext],
    h: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, Vec<[Ext; 4]>, Vec<Ext>, Ext, Ext, Ext) {
    assert_eq!(f.len(), g.len(), "sumcheck3_resident_model length mismatch");
    assert_eq!(f.len(), h.len(), "sumcheck3_resident_model length mismatch");
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");
    let (mut fc, mut gc, mut hc) = (f.to_vec(), g.to_vec(), h.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Ext::zero();
    for round in 0..n {
        let rp = sumcheck3_round_poly_model(&fc, &gc, &hc);
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        fc = sumcheck3_fold_model(&fc, r);
        gc = sumcheck3_fold_model(&gc, r);
        hc = sumcheck3_fold_model(&hc, r);
        round_polys.push(rp);
        point.push(r);
    }
    (claimed_sum, round_polys, point, fc[0], gc[0], hc[0])
}

#[allow(clippy::type_complexity)]
pub fn ftree_layer_model(
    eq: &[Ext],
    a0: &[Ext],
    b0: &[Ext],
    a1: &[Ext],
    b1: &[Ext],
    lam: Ext,
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<[Ext; 4]>, Vec<Ext>, Ext, Ext, Ext, Ext) {
    let len = eq.len();
    for v in [a0, b0, a1, b1] {
        assert_eq!(v.len(), len, "ftree_layer_model: operand length mismatch");
    }
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");
    // Context A = (eq, c0, b1) with c0 = a0 + λ·b0; context B = (eq, a1, b0).
    let (mut eq_a, mut c0, mut b1c) =
        (eq.to_vec(), a0.iter().zip(b0).map(|(&x, &y)| x + lam * y).collect::<Vec<_>>(), b1.to_vec());
    let (mut eq_b, mut a1c, mut b0c) = (eq.to_vec(), a1.to_vec(), b0.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for _ in 0..n {
        let pa = sumcheck3_round_poly_model(&eq_a, &c0, &b1c);
        let pb = sumcheck3_round_poly_model(&eq_b, &a1c, &b0c);
        let rp = [pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2], pa[3] + pb[3]];
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        eq_a = sumcheck3_fold_model(&eq_a, r);
        c0 = sumcheck3_fold_model(&c0, r);
        b1c = sumcheck3_fold_model(&b1c, r);
        eq_b = sumcheck3_fold_model(&eq_b, r);
        a1c = sumcheck3_fold_model(&a1c, r);
        b0c = sumcheck3_fold_model(&b0c, r);
        round_polys.push(rp);
        point.push(r);
    }
    debug_assert_eq!(eq_a[0], eq_b[0], "the two contexts fold the SAME eq by the SAME challenges");
    (round_polys, point, c0[0] - lam * b0c[0], b0c[0], a1c[0], b1c[0])
}

// ===========================================================================
// DEGREE-2 resident sum-check (`Σ_x f·g`): model of cuda/gl2_sumcheck.cu,
// driven by `gpu_ntt::{prove_ext_gpu, sumcheck_resident_dev,
// restrict_then_prove_ext_gpu}` through the shared `sc_run_from_ctx` loop.
//
// This is the HOTTEST and most soundness-critical device kernel in the stack:
// `zkml_gl2_sc_round` produces the very round polynomials the verifier checks,
// so a drift in its evaluation points, its pair indexing or its transcript
// binding is a wrong-but-self-consistent proof. It is checked against
// `sumcheck_ext::prove_ext` (whose output the device path must be BIT-IDENTICAL
// to, so `verify_ext` accepts unchanged) and written WITHOUT calling any part of
// it: its own round poly, its own fold, its own round loop.
//
// The pieces below mirror the device kernels one-for-one:
//   sc_round_kernel + sc_reduce_partials -> `sumcheck2_round_poly_model`
//   sc_fold_kernel                       -> `sumcheck2_fold_model`
//   the Rust round loop in `sc_run_from_ctx` -> `sumcheck2_resident_model`
//
// CONVENTION, taken from the source and NOT assumed: the degree-2 round poly is
// sampled at `X = 0, 1, 2` (three points: `f·g` is degree 2 in the folded
// variable), and the kernel builds the `X = 2` sample as `2·f1 − f0`
// (`gl2_sub(gl2_add(f1,f1), f0)`), i.e. DOUBLE-THEN-SUBTRACT: literally the same
// expression `round_poly_ext` writes as `f1 + f1 − f0`. That differs from the
// degree-3 kernel next door, which builds `X = 2, 3` by REPEATED ADDITION of the
// pair difference. Two neighbouring kernels, two constructions; both are pinned.
// ===========================================================================

const SC2_THREADS_MODEL: usize = 256;
const SC2_CAP_BLOCKS_MODEL: usize = 1024;

/// The device's shared-memory tree reduction over `SC2_THREADS_MODEL` lanes of a
/// 3-tuple, in the exact order `sc_round_kernel`/`sc_reduce_partials` perform it
/// (`for s = blockDim.x/2; s > 0; s >>= 1 { if tid < s { sh[tid] += sh[tid+s] } }`).
fn sc2_tree(mut sh: Vec<[Ext; 3]>) -> [Ext; 3] {
    let mut s = SC2_THREADS_MODEL / 2;
    while s > 0 {
        for t in 0..s {
            let hi = sh[t + s];
            for i in 0..3 {
                sh[t][i] += hi[i];
            }
        }
        s >>= 1;
    }
    sh[0]
}

/// Model of `sc_round_kernel` + `sc_reduce_partials`: the DEGREE-2 round
/// polynomial `[s0, s1, s2]`: evaluations of `X -> Σ_k f_k(X)·g_k(X)` at
/// `X = 0, 1, 2`, where each `*_k(X)` is the multilinear through the pair
/// `(*[2k], *[2k+1])`.
///
/// The `X = 2` sample is built the kernel's way, `(2·f1 − f0)·(2·g1 − g0)`, not
/// as `f0 + 2·(f1−f0)`: the same double-then-subtract `round_poly_ext` uses.
///
/// The two-stage block reduction is reproduced, not merely the value: each of
/// `blocks` blocks of 256 threads grid-strides its slice (`stride = blocks·256`,
/// i.e. the FULL grid width: a block does not stride by its own width), tree-
/// reduces in shared memory, and writes a 3-element partial; a single block then
/// folds the `blocks` partials with the SAME tree, walking them by `blockDim.x`
/// (256), not by the grid stride. `blocks = clamp(ceil(half/256), 1, 1024)`, so
/// past 1024 blocks the grid-stride loop: not more blocks: absorbs the rest.
///
/// Modelling the order is the point: it demonstrates in a runnable test that the
/// parallel grouping equals the host's sequential/rayon fold. That holds because
/// GF(p²) addition is EXACT modular arithmetic: associative and commutative,
/// never rounded: so no reduction tree can perturb the result.
pub fn sumcheck2_round_poly_model(f: &[Ext], g: &[Ext]) -> [Ext; 3] {
    assert_eq!(f.len(), g.len(), "sumcheck2_round_poly_model length mismatch");
    let half = f.len() / 2;
    // One pair's three contributions, exactly as one device thread computes them.
    let pair = |k: usize| -> [Ext; 3] {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let f2 = f1 + f1 - f0;
        let g2 = g1 + g1 - g0;
        [f0 * g0, f1 * g1, f2 * g2]
    };
    let blocks = half.div_ceil(SC2_THREADS_MODEL).clamp(1, SC2_CAP_BLOCKS_MODEL);
    let stride = blocks * SC2_THREADS_MODEL;
    // Stage 1: per-block grid-stride accumulate + shared-memory tree reduce.
    let partials: Vec<[Ext; 3]> = (0..blocks)
        .map(|b| {
            let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
                .map(|t| {
                    let mut acc = [Ext::zero(); 3];
                    let mut k = b * SC2_THREADS_MODEL + t;
                    while k < half {
                        let p = pair(k);
                        for i in 0..3 {
                            acc[i] += p[i];
                        }
                        k += stride;
                    }
                    acc
                })
                .collect();
            sc2_tree(sh)
        })
        .collect();
    // Stage 2: single-block fold of the block partials (same tree, stride 256).
    let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
        .map(|t| {
            let mut acc = [Ext::zero(); 3];
            let mut b = t;
            while b < blocks {
                for i in 0..3 {
                    acc[i] += partials[b][i];
                }
                b += SC2_THREADS_MODEL;
            }
            acc
        })
        .collect();
    sc2_tree(sh)
}

/// Model of `sc_fold_kernel`: `dst[k] = src[2k] + r·(src[2k+1] − src[2k])`,
/// binding the folded variable to the round challenge. Ping-pong on device
/// (dst ≠ src), so no thread reads an index another is writing; in the model that
/// is simply a fresh output vector.
///
/// Note the asymmetric u64 addressing the kernel uses: it READS `src[4k..4k+3]`
/// (two interleaved GF(p²) elements) and WRITES `dst[2k..2k+1]` (one): the
/// halving is expressed in the index math, not in a separate length parameter.
pub fn sumcheck2_fold_model(e: &[Ext], r: Ext) -> Vec<Ext> {
    let half = e.len() / 2;
    (0..half).map(|k| e[2 * k] + r * (e[2 * k + 1] - e[2 * k])).collect()
}

/// Model of the WHOLE degree-2 resident sum-check: the `zkml_gl2_sc_*` round
/// loop `gpu_ntt::sc_run_from_ctx` drives: per round, emit the degree-2 round
/// poly, absorb its 6 base limbs into the transcript, squeeze the GF(p²)
/// challenge, fold both operands by it. Returns
/// `(claimed_sum, round_polys, point, f_final, g_final)`.
///
/// The claimed sum is `rp[0] + rp[1]` of ROUND 0: `Σ_x f·g` split over the first
/// variable's two halves: and the absorb order is
/// `[s0.c0, s0.c1, s1.c0, s1.c1, s2.c0, s2.c1]` (each evaluation as its two base
/// limbs, in evaluation order), which is `sumcheck_ext::absorb_ext` written out
/// by hand rather than called. Both are pinned against `sumcheck_ext::prove_ext`;
/// the transcript one is the load-bearing half, since a divergent absorb yields a
/// self-consistent proof that `verify_ext` rejects.
///
/// KNOWN DIVERGENCE at `n_vars = 0` (`f.len() == 1`): the device driver runs zero
/// rounds and therefore returns `claimed_sum = 0`, while `prove_ext` special-cases
/// the arity-0 sum-check and returns `f[0]·g[0]`. Reproduced faithfully here and
/// pinned by `sumcheck2_resident_model_zero_var_diverges_from_prove_ext`.
#[allow(clippy::type_complexity)]
pub fn sumcheck2_resident_model(
    f: &[Ext],
    g: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, Vec<[Ext; 3]>, Vec<Ext>, Ext, Ext) {
    assert_eq!(f.len(), g.len(), "sumcheck2_resident_model length mismatch");
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");
    let (mut fc, mut gc) = (f.to_vec(), g.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Ext::zero();
    for round in 0..n {
        let rp = sumcheck2_round_poly_model(&fc, &gc);
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        fc = sumcheck2_fold_model(&fc, r);
        gc = sumcheck2_fold_model(&gc, r);
        round_polys.push(rp);
        point.push(r);
    }
    (claimed_sum, round_polys, point, fc[0], gc[0])
}

// ---------------------------------------------------------------------------
// ALPHA-BATCHED degree-2 sum-check (LANE A keystone): model of the
// `zkml_gl2_bsc_*` half of cuda/gl2_sumcheck.cu, driven by
// `gpu_ntt::{prove_batch_instances_ext_gpu, restrict2_batched_prove_ext_gpu}`
// through `bsc_run_from_ctx`. Host counterpart:
// `sumcheck_ext::prove_batch_instances_ext`.
//
// The m instances share ONE SLOT LAYOUT: instance h lives contiguously at
// gl2-offset `h·slot` in every buffer, where `slot = 2^n` is the FULL arity, and
// folding shrinks only the ACTIVE PREFIX of each slot: never the slot base. That
// invariant (fold writes `dst[h·slot + k]` for `k < half` while the slot stays
// `2^n` wide) is the one an index-flattening batched kernel most plausibly gets
// wrong, and it is modelled explicitly below rather than papered over by
// per-instance Vecs.
// ---------------------------------------------------------------------------

pub fn sumcheck2_batched_round_poly_model(
    fs: &[&[Ext]],
    gs: &[&[Ext]],
    powers: &[Ext],
) -> [Ext; 3] {
    let m = fs.len();
    assert_eq!(gs.len(), m, "sumcheck2_batched_round_poly_model instance mismatch");
    assert_eq!(powers.len(), m, "sumcheck2_batched_round_poly_model powers mismatch");
    if m == 0 {
        return [Ext::zero(); 3];
    }
    let half = fs[0].len() / 2;
    let blocks = half.div_ceil(SC2_THREADS_MODEL).clamp(1, SC2_CAP_BLOCKS_MODEL);
    let stride = blocks * SC2_THREADS_MODEL;
    // Stage 1: one block per (half-chunk b, instance h): the 2-D grid.
    // Indexed [h][b] here; on device it is the sparse (h·1024 + b) offset.
    let mut partials = vec![[Ext::zero(); 3]; m * blocks];
    for (h, (&f, &g)) in fs.iter().zip(gs).enumerate() {
        assert_eq!(f.len(), 2 * half, "all instances share the active length");
        assert_eq!(g.len(), 2 * half, "f_h/g_h length mismatch");
        for b in 0..blocks {
            let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
                .map(|t| {
                    let mut acc = [Ext::zero(); 3];
                    let mut k = b * SC2_THREADS_MODEL + t;
                    while k < half {
                        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
                        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
                        let p = [f0 * g0, f1 * g1, (f1 + f1 - f0) * (g1 + g1 - g0)];
                        for i in 0..3 {
                            acc[i] += p[i];
                        }
                        k += stride;
                    }
                    acc
                })
                .collect();
            partials[h * blocks + b] = sc2_tree(sh);
        }
    }
    // Stage 2: single-block WEIGHTED reduce over the flat (h, b) index space.
    let total = m * blocks;
    let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
        .map(|t| {
            let mut acc = [Ext::zero(); 3];
            let mut idx = t;
            while idx < total {
                let (h, b) = (idx / blocks, idx % blocks);
                let w = powers[h];
                for i in 0..3 {
                    acc[i] += w * partials[h * blocks + b][i];
                }
                idx += SC2_THREADS_MODEL;
            }
            acc
        })
        .collect();
    sc2_tree(sh)
}

/// Model of `bsc_fold_kernel`: ONE grid-stride launch folding BOTH operands of
/// ALL `m` instances. `src` is the flat `m·slot` GF(p²) buffer (instance h based
/// at gl2-offset `h·slot`); the returned `dst` is the same shape, with only the
/// `half` active entries of each slot written: the rest is whatever the ping-pong
/// buffer already held, modelled here as zero, because the device never reads it
/// (the next round's `half` is smaller still).
///
/// The flat work index decomposes as `h = idx/half`, `k = idx%half`, so the
/// per-instance base is `h·slot` and NOT `h·half`: the slot base is fixed for the
/// whole sum-check while the active prefix shrinks. Getting that wrong reads a
/// different instance's data every round after the first.
pub fn sumcheck2_batched_fold_model(
    src: &[Ext],
    m: usize,
    half: usize,
    slot: usize,
    r: Ext,
) -> Vec<Ext> {
    assert_eq!(src.len(), m * slot, "batched fold buffer must be m·slot");
    assert!(2 * half <= slot, "active prefix must fit the slot");
    let mut dst = vec![Ext::zero(); m * slot];
    for idx in 0..m * half {
        let (h, k) = (idx / half, idx % half);
        let base = h * slot;
        let (e0, e1) = (src[base + 2 * k], src[base + 2 * k + 1]);
        dst[base + k] = e0 + r * (e1 - e0);
    }
    dst
}

/// Model of the WHOLE batched device sum-check: the loop
/// `gpu_ntt::bsc_run_from_ctx` drives, preceded by the α squeeze and power
/// ladder its callers perform. Returns `(point, round_polys, f_finals, g_finals)`,
/// where the finals are `bsc_gather_finals`' output (`f_h[0]` read at each slot
/// base).
///
/// TRANSCRIPT NOTE: this models the DEVICE DRIVER CORE only: α squeeze, power
/// ladder, round/fold loop, finals gather: and so it squeezes α as its FIRST
/// transcript action. The claims-binding absorb (the per-instance claimed sums,
/// bound BEFORE α; without it a prover solves one linear equation in the claimed
/// sums and lies in one instance for free) is performed by the DRIVER wrapping
/// this core. BOTH in-tree drivers do it THEMSELVES, exactly once: each has its
/// own wrapper model: and NEITHER wrapper's caller may absorb on its behalf:
///  * `prove_batch_instances_ext_gpu` RECOMPUTES the sums (its operands are
///    host-side at that seam) and absorbs them, then runs this core: modelled by
///    [`batch_instances_gpu_driver_model`]. Its caller `prove_batch_instances_ext`
///    therefore dispatches to it BEFORE performing its own absorb; absorbing on
///    both sides binds the claims TWICE and draws an α the verifier never sees.
///  * `restrict2_batched_prove_ext_gpu` absorbs its `claimed_sums` argument
///    in-driver (its operands stay device-resident, so it cannot recompute them),
///    then runs this core: modelled by [`restrict2_batched_driver_model`]. Its
///    caller likewise does not absorb before the call.
/// So callers of THIS function must absorb the claims themselves first, and a
/// gate that compares a real DRIVER against this CORE is comparing incompatible
/// surfaces (it will diverge at the very first squeeze, for every m and n). See
/// `sumcheck2_batched_resident_model_matches_prove_batch_instances_ext`,
/// `restrict2_batched_driver_model_matches_prove_batch_instances_ext` and the
/// pinned negative `batched_device_driver_without_claims_absorb_is_rejected`.
#[allow(clippy::type_complexity)]
pub fn sumcheck2_batched_resident_model(
    fs: &[Vec<Ext>],
    gs: &[Vec<Ext>],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, Vec<[Ext; 3]>, Vec<Ext>, Vec<Ext>) {
    assert_eq!(fs.len(), gs.len(), "instance count mismatch");
    assert!(!fs.is_empty(), "at least one instance");
    let m = fs.len();
    let slot = fs[0].len();
    let n = slot.trailing_zeros() as usize;
    assert_eq!(1usize << n, slot, "power-of-two length");
    // α and the power ladder α^h, exactly as the device driver builds them.
    let alpha = crate::goldilocks::challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = Ext::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }
    // The m instances are flattened CONTIGUOUSLY into one m·slot buffer.
    let mut f_all: Vec<Ext> = Vec::with_capacity(m * slot);
    let mut g_all: Vec<Ext> = Vec::with_capacity(m * slot);
    for h in 0..m {
        assert_eq!(fs[h].len(), slot, "all instances share arity");
        assert_eq!(gs[h].len(), slot, "f_h/g_h length mismatch");
        f_all.extend_from_slice(&fs[h]);
        g_all.extend_from_slice(&gs[h]);
    }
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for round in 0..n {
        let half = slot >> (round + 1);
        let active_f: Vec<&[Ext]> =
            (0..m).map(|h| &f_all[h * slot..h * slot + 2 * half]).collect();
        let active_g: Vec<&[Ext]> =
            (0..m).map(|h| &g_all[h * slot..h * slot + 2 * half]).collect();
        let combined = sumcheck2_batched_round_poly_model(&active_f, &active_g, &powers);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &combined);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        f_all = sumcheck2_batched_fold_model(&f_all, m, half, slot, r);
        g_all = sumcheck2_batched_fold_model(&g_all, m, half, slot, r);
    }
    // `bsc_gather_finals`: out[h] = buf[h·slot]: the slot BASE, not h.
    let f_finals: Vec<Ext> = (0..m).map(|h| f_all[h * slot]).collect();
    let g_finals: Vec<Ext> = (0..m).map(|h| g_all[h * slot]).collect();
    (point, round_polys, f_finals, g_finals)
}

/// Model of the FULL `gpu_ntt::restrict2_batched_prove_ext_gpu` transcript
/// behaviour: the fused resident restrict→batched-sum-check seam absorbs the
/// per-instance claimed sums (claims-binding) and only THEN squeezes α and runs
/// the device core ([`sumcheck2_batched_resident_model`]).
///
/// The driver takes `claimed_sums` as an argument instead of recomputing them
/// because the restricted operands `fs`/`gs` stay device-resident and never reach
/// the host: that is the entire point of the seam. For an honest prover they are
/// the caller's incoming C-claim values, and `Σ_x f_h(x)·g_h(x) == c_claim_h.value`
/// EXACTLY, so this reproduces `sumcheck_ext::prove_batch_instances_ext` (which
/// recomputes and absorbs the same values) byte-for-byte. Gated by
/// `restrict2_batched_driver_model_matches_prove_batch_instances_ext`; the
/// consequence of dropping the absorb is pinned by
/// `batched_device_driver_without_claims_absorb_is_rejected`.
#[allow(clippy::type_complexity)]
pub fn restrict2_batched_driver_model(
    fs: &[Vec<Ext>],
    gs: &[Vec<Ext>],
    claimed_sums: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, Vec<[Ext; 3]>, Vec<Ext>, Vec<Ext>) {
    assert_eq!(claimed_sums.len(), fs.len(), "one claimed sum per instance");
    for v in claimed_sums {
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
    }
    sumcheck2_batched_resident_model(fs, gs, transcript)
}

#[allow(clippy::type_complexity)]
pub fn batch_instances_gpu_driver_model(
    fs: &[Vec<Ext>],
    gs: &[Vec<Ext>],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, Vec<[Ext; 3]>, Vec<Ext>, Vec<Ext>) {
    let sums: Vec<Ext> = fs
        .iter()
        .zip(gs)
        .map(|(f, g)| f.iter().zip(g).fold(Ext::zero(), |acc, (&a, &b)| acc + a * b))
        .collect();
    for v in &sums {
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
    }
    sumcheck2_batched_resident_model(fs, gs, transcript)
}

pub fn restrict_pick_row_tiles_model(rows: usize, cols: usize) -> usize {
    assert!(rows > 0 && cols > 0, "restrict_pick_row_tiles_model needs a non-empty matrix");
    (262144usize.div_ceil(cols)).clamp(1, rows)
}

pub fn restrict_rows_tiled_model(
    m: &[Goldilocks],
    eq: &[Ext],
    rows: usize,
    cols: usize,
    n_tiles: usize,
) -> Vec<Ext> {
    assert_eq!(m.len(), rows * cols, "restrict_rows_tiled_model matrix shape");
    assert_eq!(eq.len(), rows, "collapse_rows eq must have `rows` entries");
    assert!(n_tiles >= 1, "at least one tile");
    let rows_per_tile = rows.div_ceil(n_tiles);
    // Stage 1: one partial row per tile (thread-per-column inside the tile).
    let partial: Vec<Vec<Ext>> = (0..n_tiles)
        .map(|ty| {
            let r0 = ty * rows_per_tile;
            let r1 = (r0 + rows_per_tile).min(rows);
            (0..cols)
                .map(|c| {
                    let mut acc = Ext::zero();
                    let mut r = r0;
                    while r < r1 {
                        let e = eq[r];
                        let s = m[r * cols + c];
                        // gl2_scale_base: two BASE muls, not a Karatsuba mul.
                        acc += ark_ff::Field::mul_by_base_prime_field(&e, &s);
                        r += 1;
                    }
                    acc
                })
                .collect()
        })
        .collect();
    // Stage 2: fold the tiles, ascending ty, exactly as `reduce_row_tiles` does.
    (0..cols)
        .map(|c| {
            let mut acc = Ext::zero();
            for p in partial.iter() {
                acc += p[c];
            }
            acc
        })
        .collect()
}

const RC_THREADS_MODEL: usize = 256;

/// Model of `restrict_cols_kernel` (collapse_rows = 0): ONE BLOCK PER OUTPUT ROW,
/// each block's 256 threads striding the row (`for c = tid; c < cols; c += 256`)
/// into a shared-memory tree reduction. Threads with `tid ≥ cols` contribute a
/// zero accumulator: they still participate in the tree, which is why the model
/// builds the full 256-lane array rather than only `min(cols, 256)` lanes.
pub fn restrict_cols_block_model(
    m: &[Goldilocks],
    eq: &[Ext],
    rows: usize,
    cols: usize,
) -> Vec<Ext> {
    assert_eq!(m.len(), rows * cols, "restrict_cols_block_model matrix shape");
    assert_eq!(eq.len(), cols, "collapse_cols eq must have `cols` entries");
    (0..rows)
        .map(|r| {
            let mut sh: Vec<Ext> = (0..RC_THREADS_MODEL)
                .map(|tid| {
                    let mut acc = Ext::zero();
                    let mut c = tid;
                    while c < cols {
                        let e = eq[c];
                        let s = m[r * cols + c];
                        acc += ark_ff::Field::mul_by_base_prime_field(&e, &s);
                        c += RC_THREADS_MODEL;
                    }
                    acc
                })
                .collect();
            let mut s = RC_THREADS_MODEL / 2;
            while s > 0 {
                for t in 0..s {
                    let hi = sh[t + s];
                    sh[t] += hi;
                }
                s >>= 1;
            }
            sh[0]
        })
        .collect()
}

/// Model of the `zkml_gl2_restrict` LAUNCHER: dispatch on `collapse_rows` to the
/// tiled row-reduction (with the launcher's own `pick_row_tiles` choice) or to the
/// one-block-per-row column reduction. This is the entry every restrict path
/// (`restrict_gl2`, `GpuMatrix::restrict`, `zkml_gl2_restrict_dev2`, both batched
/// entries) funnels through, so one model covers them all: the batched entries
/// differ only in transfer bookkeeping, running the SAME two kernels per pair.
pub fn gl2_restrict_model(
    m: &[Goldilocks],
    eq: &[Ext],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
) -> Vec<Ext> {
    if collapse_rows {
        let n_tiles = restrict_pick_row_tiles_model(rows, cols);
        restrict_rows_tiled_model(m, eq, rows, cols, n_tiles)
    } else {
        restrict_cols_block_model(m, eq, rows, cols)
    }
}

// ===========================================================================
// GPU-FREE GATES. These used to live in `gpu_ntt.rs` and therefore never ran on
// a developer machine. They run on every build now.
// ===========================================================================
