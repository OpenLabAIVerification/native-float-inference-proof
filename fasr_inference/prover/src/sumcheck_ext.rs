use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::transcript::Transcript;

pub use zkml_reduction::sumcheck_ext::*;
use ark_ff::{One, Zero};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Round poly for Σ f·g with f,g in BASE (round 0). Evals at X=0,1,2.
fn round_poly_base(f: &[B], g: &[B]) -> (B, B, B) {
    let half = f.len() / 2;
    let body = |k: usize| {
        let (f0, f1, g0, g1) = (f[2 * k], f[2 * k + 1], g[2 * k], g[2 * k + 1]);
        (f0 * g0, f1 * g1, (f1 + f1 - f0) * (g1 + g1 - g0))
    };
    if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .map(body)
            .reduce(|| (B::zero(), B::zero(), B::zero()), |(a, b, c), (x, y, z)| (a + x, b + y, c + z))
    } else {
        let (mut s0, mut s1, mut s2) = (B::zero(), B::zero(), B::zero());
        for k in 0..half {
            let (p0, p1, p2) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
        }
        (s0, s1, s2)
    }
}

/// Round poly for Σ f·g with f,g in the EXTENSION (rounds ≥ 1).
pub(crate) fn round_poly_ext(f: &[E], g: &[E]) -> [E; 3] {
    let half = f.len() / 2;
    let body = |k: usize| {
        let (f0, f1, g0, g1) = (f[2 * k], f[2 * k + 1], g[2 * k], g[2 * k + 1]);
        (f0 * g0, f1 * g1, (f1 + f1 - f0) * (g1 + g1 - g0))
    };
    let (s0, s1, s2) = if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .map(body)
            .reduce(|| (E::zero(), E::zero(), E::zero()), |(a, b, c), (x, y, z)| (a + x, b + y, c + z))
    } else {
        let (mut s0, mut s1, mut s2) = (E::zero(), E::zero(), E::zero());
        for k in 0..half {
            let (p0, p1, p2) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
        }
        (s0, s1, s2)
    };
    [s0, s1, s2]
}

/// Prove `Σ_x f(x)·g(x)` for base-field `f,g`, with extension-field challenges.
/// Returns (base sum, proof, extension point, f(point), g(point)).
pub fn prove(f: &[B], g: &[B], transcript: &mut Transcript) -> (B, SumcheckExtProof, Vec<E>, E, E) {
    assert_eq!(f.len(), g.len());
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");

    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);

    let (b0, b1, b2) = round_poly_base(f, g);
    let claimed_sum = b0 + b1;
    let rp0 = [lift(b0), lift(b1), lift(b2)];
    zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp0);
    let r0 = challenge_goldilocks2(transcript);
    round_polys.push(rp0);
    point.push(r0);
    let mut fe = fold_base_by_ext(f, r0);
    let mut ge = fold_base_by_ext(g, r0);

    // Rounds 1..n: everything in the extension.
    for _ in 1..n {
        let rp = round_poly_ext(&fe, &ge);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        fe = fold_ext(&fe, r);
        ge = fold_ext(&ge, r);
    }
    (claimed_sum, SumcheckExtProof { round_polys }, point, fe[0], ge[0])
}

// ---------------------------------------------------------------------------
// BATCHED-INSTANCES product sum-check (#2): fold N independent product
// sum-checks `Σ_x f_h(x)·g_h(x)` (h = 0..N, all arity `n`, all in the extension)
// into ONE n-round sum-check via a random-linear-combination challenge α:
//     Σ_h α^h·s_h  =  Σ_x Σ_h α^h·f_h(x)·g_h(x).
// The combined round poly is Σ_h α^h·round_poly_ext(fe_h, ge_h): still
// degree ≤2: so the reduction is bit-compatible with running N separate
// `prove_ext`s, but the transcript is walked ONCE (n rounds, not N·n) and the
// per-round per-instance work parallelizes. This is what lets the attention
// interior's per-head sum-checks (dozens of tiny 2^5–2^11 instances, previously
// serialized by the transcript) collapse to one sum-check whose combined width
// is GPU-worthy. All N instances reduce to claims at the SAME point.
// ---------------------------------------------------------------------------

/// The full-GPU-resident prove path master switch (`ZKML_GPU_RESIDENT=1`, default
/// OFF). Gates the device-resident dataflow (restrict→sum-check seam kept on-
/// device, resident cast pile) added for the batch-64 rearchitecture. The CPU
/// prover stays the bit-exact oracle when this is off. Single source of truth so
/// every resident dispatch site reads the same flag (mirrors the
/// `ZKML_GPU_BATCH_SUMCHECK`/`ZKML_GPU_OPERAND_BUILD` idiom).
#[inline]
pub fn resident_enabled() -> bool {
    std::env::var("ZKML_GPU_RESIDENT").map(|v| v == "1").unwrap_or(false)
}

/// Prove N product sum-checks at once (see module note). The claimed sums are
/// the callers' incoming claim values (the verifier recomputes the RLC target
/// from them + α), so they are NOT stored in the proof. Returns the shared
/// `point` and the proof; `proof.{f,g}_finals[h]` are `f_h(point)`, `g_h(point)`.
pub fn prove_batch_instances_ext(
    fs: &[Vec<E>],
    gs: &[Vec<E>],
    transcript: &mut Transcript,
) -> (Vec<E>, BatchInstancesExtProof) {
    assert_eq!(fs.len(), gs.len(), "instance count mismatch");
    assert!(!fs.is_empty(), "at least one instance");
    let m = fs.len();
    let n = fs[0].len().trailing_zeros() as usize;
    for (f, g) in fs.iter().zip(gs) {
        assert_eq!(f.len(), 1usize << n, "all instances share arity");
        assert_eq!(g.len(), 1usize << n, "f_h/g_h length mismatch");
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        let opt_in = std::env::var("ZKML_GPU_BATCH_SUMCHECK").map(|v| v == "1").unwrap_or(false);
        if opt_in && n >= 1 && m * (1usize << n) >= (1 << 13) {

            return crate::gpu_ntt::prove_batch_instances_ext_gpu(fs, gs, transcript);
        }
    }

    let sums: Vec<E> = fs
        .par_iter()
        .zip(gs)
        .map(|(f, g)| f.iter().zip(g).fold(E::zero(), |acc, (&a, &b)| acc + a * b))
        .collect();
    transcript.absorb_ext_slice(&sums);
    let alpha = challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = E::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }
    if let Some((round_polys, point, f_finals, g_finals)) = crate::gpu1to1_hook_t!(
        K3,
        "HK3b:k3.batch",
        transcript,
        crate::gpu1to1::k3::hook_batch(fs, gs, &powers, transcript)
    ) {
        return (point, BatchInstancesExtProof { round_polys, f_finals, g_finals });
    }

    let mut fes: Vec<Vec<E>> = fs.to_vec();
    let mut ges: Vec<Vec<E>> = gs.to_vec();
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for _ in 0..n {
        let combined: [E; 3] = (0..m)
            .into_par_iter()
            .map(|h| {
                let rp = round_poly_ext(&fes[h], &ges[h]);
                [powers[h] * rp[0], powers[h] * rp[1], powers[h] * rp[2]]
            })
            .reduce(|| [E::zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &combined);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        fes = fes.par_iter().map(|fe| fold_ext(fe, r)).collect();
        ges = ges.par_iter().map(|ge| fold_ext(ge, r)).collect();
    }
    let f_finals: Vec<E> = fes.iter().map(|fe| fe[0]).collect();
    let g_finals: Vec<E> = ges.iter().map(|ge| ge[0]).collect();
    (point, BatchInstancesExtProof { round_polys, f_finals, g_finals })
}

/// The round loop of [`prove_batch_instances_ext`] after the claims absorb and the
/// alpha squeeze, on host operands (the named fallback of the device batch seam
/// when its setup fails before round 1). `powers[h]` are the alpha powers.
pub(crate) fn prove_batch_instances_host_tail(
    fs: &[Vec<E>],
    gs: &[Vec<E>],
    powers: &[E],
    transcript: &mut Transcript,
) -> (Vec<E>, BatchInstancesExtProof) {
    let m = fs.len();
    let n = fs[0].len().trailing_zeros() as usize;
    let mut fes: Vec<Vec<E>> = fs.to_vec();
    let mut ges: Vec<Vec<E>> = gs.to_vec();
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for _ in 0..n {
        let combined: [E; 3] = (0..m)
            .into_par_iter()
            .map(|h| {
                let rp = round_poly_ext(&fes[h], &ges[h]);
                [powers[h] * rp[0], powers[h] * rp[1], powers[h] * rp[2]]
            })
            .reduce(|| [E::zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &combined);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        fes = fes.par_iter().map(|fe| fold_ext(fe, r)).collect();
        ges = ges.par_iter().map(|ge| fold_ext(ge, r)).collect();
    }
    let f_finals: Vec<E> = fes.iter().map(|fe| fe[0]).collect();
    let g_finals: Vec<E> = ges.iter().map(|ge| ge[0]).collect();
    (point, BatchInstancesExtProof { round_polys, f_finals, g_finals })
}

// ---------------------------------------------------------------------------
// Degree-3 fully-extension product sum-check (Σ f·g·h): the engine behind the
// chained Hadamard reduction (eq·a·b) on extension challenges. Mirrors
// `sumcheck::{prove3,verify3}` (same evals-at-{0,1,2,3} + fold convention).
// ---------------------------------------------------------------------------

/// Round poly for Σ f·g·h with all three in the extension. Evals at X=0,1,2,3.
pub(crate) fn round_poly3_ext(f: &[E], g: &[E], h: &[E]) -> [E; 4] {
    let half = f.len() / 2;
    let body = |k: usize| {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let (h0, h1) = (h[2 * k], h[2 * k + 1]);
        let (fd, gd, hd) = (f1 - f0, g1 - g0, h1 - h0);
        let (f2, g2, h2) = (f1 + fd, g1 + gd, h1 + hd);
        let (f3, g3, h3) = (f2 + fd, g2 + gd, h2 + hd);
        (f0 * g0 * h0, f1 * g1 * h1, f2 * g2 * h2, f3 * g3 * h3)
    };
    let (s0, s1, s2, s3) = if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .map(body)
            .reduce(|| (E::zero(), E::zero(), E::zero(), E::zero()), |(a, b, c, d), (w, x, y, z)| {
                (a + w, b + x, c + y, d + z)
            })
    } else {
        let (mut s0, mut s1, mut s2, mut s3) = (E::zero(), E::zero(), E::zero(), E::zero());
        for k in 0..half {
            let (p0, p1, p2, p3) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
            s3 += p3;
        }
        (s0, s1, s2, s3)
    };
    [s0, s1, s2, s3]
}

/// Prove `Σ_x f(x)·g(x)·h(x)` with all operands in the extension. Returns
/// (sum, proof, point, f(point), g(point), h(point)).
pub fn prove3_ext(
    f: &[E],
    g: &[E],
    h: &[E],
    transcript: &mut Transcript,
) -> (E, Sumcheck3ExtProof, Vec<E>, E, E, E) {
    assert_eq!(f.len(), g.len());
    assert_eq!(f.len(), h.len());
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");
    // `n == 0` never enters a round, so the sum stays 0 and the finals are the
    // inputs themselves (what `fc[0]` returned when `fc` started as `f.to_vec()`).
    if n == 0 {
        return (E::zero(), Sumcheck3ExtProof { round_polys: Vec::new() }, Vec::new(), f[0], g[0], h[0]);
    }
    // Round 0 reads the caller's slices; see the note in `prove_ext`. THREE 2ⁿ
    // copies per call saved, and `sumcheck3_resident` had made three more.
    let rp = round_poly3_ext(f, g, h);
    zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
    let r = challenge_goldilocks2(transcript);
    let folds = [fold_ext(f, r), fold_ext(g, r), fold_ext(h, r)];
    let (proof, point, ff, gf, hf) = prove3_ext_tail(rp, r, folds, n, transcript);
    (rp[0] + rp[1], proof, point, ff, gf, hf)
}

/// Rounds `1..n` of [`prove3_ext`], from the round-0 message, challenge and
/// folds. ONE body for the materialised and the stacked entry, so the two
/// cannot drift after round 0.
fn prove3_ext_tail(
    rp0: [E; 4],
    r0: E,
    [mut fc, mut gc, mut hc]: [Vec<E>; 3],
    n: usize,
    transcript: &mut Transcript,
) -> (Sumcheck3ExtProof, Vec<E>, E, E, E) {
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    round_polys.push(rp0);
    point.push(r0);
    for _ in 1..n {
        let rp = round_poly3_ext(&fc, &gc, &hc);
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        fc = fold_ext(&fc, r);
        gc = fold_ext(&gc, r);
        hc = fold_ext(&hc, r);
        round_polys.push(rp);
        point.push(r);
    }
    (Sumcheck3ExtProof { round_polys }, point, fc[0], gc[0], hc[0])
}

/// Pairs per parallel task in [`stacked_round0`]; also its fold block.
const STACKED_BLK: usize = 1 << 12;

/// One element of a stacked operand: the weight `w` every live slot shares, and
/// each slot's `(f, g)`.
pub type StackedRow<const S: usize> = (E, [[E; 2]; S]);

/// Round 0 of [`prove3_ext`] over a STACKED operand that is never stored ,
/// #109 P3. With `(w0, fg) = at(i)`, the three length-`S·n` columns are, at
/// `j·n + i` (slot-major, the layout the `zc_columns_materialized` builders
/// write): `w = w0, f = fg[j][0], g = fg[j][1]` on a `live` slot, and all three
/// ZERO on a dead one (a pad, or a mutated-out slot) whatever `at` returns.
///
/// Returns the round-0 message, its challenge and the three folded columns
/// (length `S·n/2`, the same layout one variable down): everything
/// `prove3_ext`'s round 0 produces. **Exact, not approximate:** `n` is even, so a
/// round-0 pair `(2k, 2k+1)` never straddles two slots; the message is the same
/// field products summed in another order, with the shared `w` factored out
/// (`Σ_j w·f_j·g_j = w·Σ_j f_j·g_j`: field arithmetic is exact, so
/// distributivity and reordering change no bit); each fold is the same
/// `a + r·(b − a)`. So message and folds equal the materialised path's element
/// for element, and the transcript does not move ,
/// `the_stacked_round0_is_the_materialised_round0_element_for_element` is the
/// gate.
///
/// `at` is evaluated TWICE per element (message, then fold once `r` is known):
/// recompute traded for the `3·S·n` E the materialised path writes and then
/// streams twice more.
pub fn stacked_round0<const S: usize>(
    n: usize,
    live: [bool; S],
    at: &(impl Fn(usize) -> StackedRow<S> + Sync),
    transcript: &mut Transcript,
) -> ([E; 4], E, [Vec<E>; 3]) {
    use std::mem::MaybeUninit;
    assert!(n >= 2 && n.is_power_of_two() && S.is_power_of_two(), "n = {n}, S = {S}");
    let half = n / 2;
    let add4 = |a: [E; 4], b: [E; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    // Evaluations at X = 0, 1, 2, 3 of the line through `(a, b)`.
    let line = |a: E, b: E| {
        let d = b - a;
        let x2 = b + d;
        [a, b, x2, x2 + d]
    };
    let rp = (0..half)
        .into_par_iter()
        .with_min_len(STACKED_BLK)
        .map(|k| {
            let ((wa, fa), (wb, fb)) = (at(2 * k), at(2 * k + 1));
            let mut fg = [E::zero(); 4];
            for j in (0..S).filter(|&j| live[j]) {
                let (f, g) = (line(fa[j][0], fb[j][0]), line(fa[j][1], fb[j][1]));
                fg = add4(fg, [f[0] * g[0], f[1] * g[1], f[2] * g[2], f[3] * g[3]]);
            }
            let w = line(wa, wb);
            [w[0] * fg[0], w[1] * fg[1], w[2] * fg[2], w[3] * fg[3]]
        })
        .reduce(|| [E::zero(); 4], add4);
    zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
    let r = challenge_goldilocks2(transcript);

    // The folds, written once, in parallel, without the single-threaded
    // `vec![zero; ..]` memset: every one of the `3·S` (column, slot) output
    // slices is cut into the same `STACKED_BLK` grid, and task `b` owns block
    // `b` of all of them, so one `at` pair per element feeds all `3·S` writes.
    let mut out: [Vec<E>; 3] = std::array::from_fn(|_| Vec::with_capacity(S * half));
    {
        let mut blocks: Vec<Vec<&mut [MaybeUninit<E>]>> =
            (0..half.div_ceil(STACKED_BLK)).map(|_| Vec::with_capacity(3 * S)).collect();
        for col in out.iter_mut() {
            for slot in col.spare_capacity_mut()[..S * half].chunks_mut(half) {
                for (b, ch) in slot.chunks_mut(STACKED_BLK).enumerate() {
                    blocks[b].push(ch);
                }
            }
        }
        let fold = |a: E, b: E| a + r * (b - a);
        blocks.into_par_iter().enumerate().for_each(|(b, mut cs)| {
            for kk in 0..cs[0].len() {
                let k = b * STACKED_BLK + kk;
                let ((wa, fa), (wb, fb)) = (at(2 * k), at(2 * k + 1));
                let w = fold(wa, wb);
                for j in 0..S {
                    let v = if live[j] {
                        [w, fold(fa[j][0], fb[j][0]), fold(fa[j][1], fb[j][1])]
                    } else {
                        [E::zero(); 3]
                    };
                    for x in 0..3 {
                        cs[x * S + j][kk].write(v[x]);
                    }
                }
            }
        });
    }
    for col in out.iter_mut() {
        // SAFETY: the grid above covers `[..S·half]` of every column exactly
        // once (each slot slice is `half` long and chunked identically), and
        // every task writes every element of every chunk it owns.
        unsafe { col.set_len(S * half) };
    }
    (rp, r, out)
}

/// [`prove3_ext`] over the stacked operand of [`stacked_round0`], never
/// materialised: same return, same transcript bytes. Rounds ≥ 1 are
/// `prove3_ext`'s own body on the (halved) folds.
pub fn prove3_ext_stacked<const S: usize>(
    n: usize,
    live: [bool; S],
    at: &(impl Fn(usize) -> StackedRow<S> + Sync),
    transcript: &mut Transcript,
) -> (E, Sumcheck3ExtProof, Vec<E>, E, E, E) {
    if n < 2 {
        // A one-element slot: round-0 pairs would straddle slots. Nothing to
        // save at this size: materialise and take the plain path.
        let el = |j: usize, i: usize, x: usize| {
            let (w, fg) = at(i);
            if !live[j] { E::zero() } else if x == 0 { w } else { fg[j][x - 1] }
        };
        let cols: [Vec<E>; 3] =
            std::array::from_fn(|x| (0..S * n).map(|t| el(t / n, t % n, x)).collect());
        return prove3_ext(&cols[0], &cols[1], &cols[2], transcript);
    }
    let (rp, r, folds) = stacked_round0(n, live, at, transcript);
    let n_vars = (S * n).trailing_zeros() as usize;
    // The device sum is over the folds, not the round-0 claim: drop it.
    let tail_dev = match crate::gpu1to1_hook_t!(
        K3,
        "H3:k3.zc_tail",
        transcript,
        crate::gpu1to1::k3::hook_zc_tail(&folds, transcript)
    ) {
        Some(r) => Some(r),
        None => zc_tail_device(&folds, transcript),
    };
    if let Some((_, tail, tail_point, ff, gf, hf)) = tail_dev {
        let mut round_polys = Vec::with_capacity(n_vars);
        round_polys.push(rp);
        round_polys.extend(tail.round_polys);
        let mut point = Vec::with_capacity(n_vars);
        point.push(r);
        point.extend(tail_point);
        return (rp[0] + rp[1], Sumcheck3ExtProof { round_polys }, point, ff, gf, hf);
    }
    let (proof, point, ff, gf, hf) = prove3_ext_tail(rp, r, folds, n_vars, transcript);
    (rp[0] + rp[1], proof, point, ff, gf, hf)
}

/// Default `ZKML_GPU_ZC_TAIL_MIN`, a folded length.
pub const ZC_TAIL_MIN: usize = 1 << 20;

/// The pure half of [`zc_tail_cut`]: `None` when off, else the cut.
pub fn zc_tail_cut_from(on: bool, min: Option<&str>) -> Option<usize> {
    on.then(|| min.and_then(|s| s.parse().ok()).unwrap_or(ZC_TAIL_MIN).max(2))
}

/// `ZKML_GPU_ZC_TAIL` and `ZKML_GPU_ZC_TAIL_MIN`.
fn zc_tail_cut() -> Option<usize> {
    #[cfg(test)]
    if let Some(c) = ZC_TAIL_TEST.with(|t| t.get().0) {
        return c;
    }
    zc_tail_cut_from(
        zkml_reduction::runtime::flag("ZKML_GPU_ZC_TAIL"),
        std::env::var("ZKML_GPU_ZC_TAIL_MIN").ok().as_deref(),
    )
}

#[cfg(test)]
thread_local! {
    /// Test override of [`zc_tail_cut`], and a forced device `None`.
    static ZC_TAIL_TEST: std::cell::Cell<(Option<Option<usize>>, bool)> =
        const { std::cell::Cell::new((None, false)) };
}

/// Rounds 1.. on the device, or `None` with the transcript untouched.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
#[allow(clippy::type_complexity)]
fn zc_tail_device(
    folds: &[Vec<E>; 3],
    transcript: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let cut = zc_tail_cut()?;
    if folds[0].len() < cut {
        return None;
    }
    let mut _dp = crate::gpu_dispatch::Probe::new("sub.zc.tail.gpu");
    crate::profile::timed("sub.zc.tail.gpu", || {
        #[cfg(test)]
        if ZC_TAIL_TEST.with(|t| t.get().1) {
            return _dp.attempt(None);
        }
        _dp.attempt(crate::gpu_ntt::prove3_ext_gpu(&folds[0], &folds[1], &folds[2], transcript))
    })
}

#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
#[allow(clippy::type_complexity)]
fn zc_tail_device(
    folds: &[Vec<E>; 3],
    _transcript: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    if folds[0].len() >= zc_tail_cut()? {
        crate::gpu_dispatch::record_outcome("sub.zc.tail.gpu", crate::gpu_dispatch::Outcome::KernelAbsent);
    }
    None
}

pub const GPU_MIN_VARS: usize = 20;

pub fn eval_base_at_ext_points(evals: &[B], points: &[&[E]]) -> Vec<E> {
    use zkml_reduction::goldilocks::eq_weights_serial;
    let n = evals.len().trailing_zeros() as usize;
    assert!(
        evals.len().is_power_of_two() && points.iter().all(|z| z.len() == n),
        "every point must have log2(len) = {n} coordinates"
    );

    let lo = n.min(10);
    let eq_lo: Vec<Vec<E>> = points.iter().map(|z| eq_weights_serial(&z[..lo])).collect();
    let eq_hi: Vec<Vec<E>> = points.iter().map(|z| eq_weights_serial(&z[lo..])).collect();
    let k = points.len();
    let body = |mut acc: Vec<E>, h: usize| {
        let f = &evals[h << lo..(h + 1) << lo];
        for j in 0..k {
            // `DotAcc`: exact integer accumulation, ONE Montgomery reduction per
            // chunk per point: `restrict_base_by_ext`'s inner product.
            let mut d = DotAcc::default();
            for (w, &x) in eq_lo[j].iter().zip(f) {
                d.mac(w, x);
            }
            acc[j] += eq_hi[j][h] * d.close();
        }
        acc
    };
    let zero = || vec![E::zero(); k];
    let n_hi = 1usize << (n - lo);
    if evals.len() / 2 >= par_min_pairs() {
        (0..n_hi).into_par_iter().fold(zero, body).reduce(zero, |mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
    } else {
        (0..n_hi).fold(zero(), body)
    }
}

pub fn eval_base_at_ext_multi(evals: &[B], points: &[Vec<E>]) -> Vec<E> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {

        if points.first().is_some_and(|p| p.len() >= GPU_MIN_VARS) {
            let u: Vec<u64> = evals.iter().map(|e| crate::gpu_ntt::to_u64(*e)).collect();
            // ZKML-DISPATCH-UNREGISTERED: the shared eval helper, called from BOTH the
            // `cast.evals` leaf (which carries the probe) and un-keyed host-prover
            // paths. Probing here would attribute host-prover dispatches to `cast.evals`.
            if let Some(v) = crate::gpu_ntt::eval_base_at_ext_multi_gpu(&u, points) {
                debug_assert_eq!(v.len(), points.len());
                return v;
            }
        }
    }
    // CPU fallback: `zkml_reduction::sumcheck_ext::eval_base_at_ext_multi`, the
    // reference the AUDITOR runs (a device path cannot enter its TCB). Points are
    // independent, so several are evaluated in parallel (the #19-fused casts
    // return one claim per fused point: e.g. the 2^17 per-head attention
    // masters, which stay on the CPU path since 17 < GPU_MIN_VARS); order is
    // preserved by the indexed collect and each `eval_base_at_ext` is
    // deterministic, so the values are bit-identical to the serial map.
    zkml_reduction::sumcheck_ext::eval_base_at_ext_multi(evals, points)
}

pub fn restrict_base_by_ext(m: &[B], eq: &[E], rows: usize, cols: usize, collapse_rows: bool) -> Vec<E> {
    debug_assert_eq!(m.len(), rows * cols);
    debug_assert_eq!(eq.len(), if collapse_rows { rows } else { cols });
    if collapse_rows {
        (0..cols)
            .into_par_iter()
            .map(|c| {
                let mut acc = DotAcc::default();
                for (r, e) in eq.iter().enumerate() {
                    acc.mac(e, m[r * cols + c]);
                }
                acc.close()
            })
            .collect()
    } else {
        (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut acc = DotAcc::default();
                for (e, &x) in eq.iter().zip(&m[r * cols..(r + 1) * cols]) {
                    acc.mac(e, x);
                }
                acc.close()
            })
            .collect()
    }
}

/// A 192-bit-per-component accumulator for `Σ eq_k · lift(x_k)` that defers the
/// Montgomery reduction to [`DotAcc::close`]. See [`restrict_base_by_ext`] for
/// why this is exact.
///
/// Each component is `(u128 low, u64 high)`. `mac` costs two `64×64→128`
/// multiplies and four add-with-carries; the per-element Montgomery reduction it
/// replaces cost two extra multiplies *each*.
#[derive(Default, Clone, Copy)]
struct DotAcc {
    c: [(u128, u64); crate::goldilocks::EXT_DEGREE],
}

impl DotAcc {
    /// Accumulate `e · lift(x)`: raw Montgomery limbs multiplied as integers.
    #[inline(always)]
    fn mac(&mut self, e: &E, x: B) {
        let xr = x.0 .0[0] as u128;
        for (a, c) in self.c.iter_mut().zip(crate::goldilocks::ext_coords(e)) {
            let (t, k) = a.0.overflowing_add(c.0 .0[0] as u128 * xr);
            *a = (t, a.1 + k as u64);
        }
    }

    /// Reduce both components once and assemble the `GF(p²)` element.
    #[inline]
    fn close(self) -> E {
        let (ri, ri2) = r_inverses();
        crate::goldilocks::ext_from_coords(self.c.map(|a| close_dot(a, ri, ri2)))
    }
}

/// `R⁻¹` and `R⁻²` as field elements, `R = 2^64`. Built once per process.
fn r_inverses() -> (B, B) {
    use ark_ff::Field;
    static RINV: std::sync::OnceLock<(B, B)> = std::sync::OnceLock::new();
    *RINV.get_or_init(|| {
        let ri = B::from(2u64).pow([64u64]).inverse().expect("2^64 is invertible mod p");
        (ri, ri * ri)
    })
}

/// Close a deferred 192-bit accumulator `S = s0 + s1·2^64 + s2·2^128` into the
/// field element `S·R⁻²`.
///
/// The two `>= MODULUS` guards are load-bearing, not defensive: `B::from(u64)`
/// goes through `from_bigint().unwrap()` and **panics** on a non-canonical
/// input, and a uniformly distributed limb exceeds `p` with probability `2⁻³²`
///: i.e. a run every few thousand proofs. One conditional subtraction always
/// suffices because `2^64 − 1 − p = 2^32 − 2 < p`.
#[inline]
fn close_dot((lo, hi): (u128, u64), ri: B, ri2: B) -> B {
    let p = <B as ark_ff::PrimeField>::MODULUS.0[0];
    let s0 = lo as u64;
    let s1 = (lo >> 64) as u64;
    let s0 = if s0 >= p { s0 - p } else { s0 };
    let s1 = if s1 >= p { s1 - p } else { s1 };
    B::from(s0) * ri2 + B::from(s1) * ri + B::from(hi)
}

pub fn restrict_base_by_ext_accel(m: &[B], eq: &[E], rows: usize, cols: usize, collapse_rows: bool) -> Vec<E> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {

        const GPU_MIN_ELEMS: usize = 1 << 20;

        let resident = std::env::var("ZKML_GPU_RESIDENT").map(|v| v == "1").unwrap_or(false);
        if resident && rows * cols >= GPU_MIN_ELEMS {
            debug_assert_eq!(m.len(), rows * cols);
            debug_assert_eq!(eq.len(), if collapse_rows { rows } else { cols });
            let fp = resident_fingerprint(m);
            if let Some(v) =
            // ZKML-DISPATCH-UNREGISTERED: host-prover restrict accelerator; the
            // resident twin `res.restrict` is the probed site.
                crate::gpu_ntt::restrict_base_resident_cached(m, eq, rows, cols, collapse_rows, m.as_ptr() as usize, fp)
            {
                debug_assert_eq!(v.len(), if collapse_rows { cols } else { rows });
                return v;
            }
        }

        let opt_in = std::env::var("ZKML_GPU_OPERAND_BUILD").map(|v| v == "1").unwrap_or(false);
        if opt_in && rows * cols >= GPU_MIN_ELEMS {
            debug_assert_eq!(m.len(), rows * cols);
            debug_assert_eq!(eq.len(), if collapse_rows { rows } else { cols });
            let u: Vec<u64> = m.iter().map(|e| crate::gpu_ntt::to_u64(*e)).collect();
            // ZKML-DISPATCH-UNREGISTERED: as above: the upload-and-restrict arm of the
            // host-prover accelerator, keyed under no leaf.
            if let Ok(v) = crate::gpu_ntt::restrict_gl2(&u, eq, rows, cols, collapse_rows) {
                debug_assert_eq!(v.len(), if collapse_rows { cols } else { rows });
                return v;
            }
        }
    }
    restrict_base_by_ext(m, eq, rows, cols, collapse_rows)
}

pub fn restrict_base_by_ext_batched_accel(reqs: &[(&[B], &[E], usize, usize, bool)]) -> Vec<Vec<E>> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if std::env::var("ZKML_GPU_RESTRICT_BATCH").map(|v| v == "1").unwrap_or(false) {
            const GPU_MIN_ELEMS: usize = 1 << 20;
            let all_big = !reqs.is_empty()
                && reqs.iter().all(|&(m, eq, r, c, cr)| {
                    m.len() == r * c && r * c >= GPU_MIN_ELEMS && eq.len() == if cr { r } else { c }
                });
            if all_big {
                let items: Vec<(&[B], &[E], usize, usize, bool, usize, u64)> = reqs
                    .iter()
                    .map(|&(m, eq, r, c, cr)| (m, eq, r, c, cr, m.as_ptr() as usize, resident_fingerprint(m)))
                    .collect();
                // ZKML-DISPATCH-UNREGISTERED: as above: the batched form.
                if let Some(outs) = crate::gpu_ntt::restrict_batched_resident_cached(&items) {
                    debug_assert_eq!(outs.len(), reqs.len());
                    return outs;
                }
            }
            // Batch flag on but not (yet) resident / too small: CPU for the whole
            // batch: never the per-call resident path (would double-advance state).
            return reqs.iter().map(|&(m, eq, r, c, cr)| restrict_base_by_ext(m, eq, r, c, cr)).collect();
        }
    }
    reqs.iter().map(|&(m, eq, r, c, cr)| restrict_base_by_ext_accel(m, eq, r, c, cr)).collect()
}

/// O(1) content fingerprint for the operand-build RESIDENCY cache
/// (`ZKML_GPU_RESIDENT`). The cache keys a device-resident `GpuMatrix` by the
/// source buffer's `(ptr, len, fingerprint)`; the fingerprint guards the classic
/// `(ptr, len)`-reuse hazard: if a freed weight buffer's address is later reused
/// by a DIFFERENT operand, the sampled content differs so the lookup MISSES
/// (re-registers) instead of serving a stale resident matrix. Samples up to 64
/// elements at spread strides + folds in the first/last element and the length,
/// so it stays O(1) in the 2^24 buffer size yet is collision-astronomically-
/// unlikely for two distinct committed weights. (Committed weights never mutate
/// in place, so a cache HIT on a stable weight is always content-identical; the
/// guard only matters for the fresh-operand address-reuse corner.)
#[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
pub(crate) fn resident_fingerprint(m: &[B]) -> u64 {
    use ark_ff::PrimeField;
    let len = m.len();
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ (len as u64);
    let samples = 64usize;
    let stride = (len / samples).max(1);
    let mut i = 0usize;
    while i < len {
        let v = m[i].into_bigint().0[0];
        h ^= v.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(h << 6).wrapping_add(h >> 2);
        h = h.rotate_left(27).wrapping_mul(0x0000_0001_0000_01B3);
        i += stride;
    }
    if len > 0 {
        // Fold the FIRST and LAST element explicitly for edge sensitivity.
        h ^= m[0].into_bigint().0[0].rotate_left(13);
        h ^= m[len - 1].into_bigint().0[0].rotate_left(41);
    }
    h
}

pub(crate) struct ResidencyCache<H> {
    seen: std::collections::HashSet<(usize, usize, u64)>,
    handles: std::collections::HashMap<(usize, usize, u64), std::sync::Arc<H>>,
}

impl<H> Default for ResidencyCache<H> {
    fn default() -> Self {
        ResidencyCache { seen: std::collections::HashSet::new(), handles: std::collections::HashMap::new() }
    }
}

impl<H> ResidencyCache<H> {
    /// Resident handle count and the sum of `size` over them.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn resident_stats(&self, size: impl Fn(&H) -> usize) -> (usize, usize) {
        (self.handles.len(), self.handles.values().map(|h| size(h)).sum())
    }

    /// Forget every sighting and drop every resident handle.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn clear(&mut self) {
        self.seen.clear();
        self.handles.clear();
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn get_or_promote(
        &mut self,
        key: (usize, usize, u64),
        register: impl FnOnce() -> Option<std::sync::Arc<H>>,
    ) -> Option<std::sync::Arc<H>> {
        if let Some(h) = self.handles.get(&key) {
            return Some(h.clone());
        }
        if self.seen.contains(&key) {
            let h = register()?;
            self.handles.insert(key, h.clone());
            return Some(h);
        }
        self.seen.insert(key);
        None
    }
}

pub fn prove_ext_accel(f: &[E], g: &[E], transcript: &mut Transcript) -> (E, SumcheckExtProof, Vec<E>, E, E) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        K3,
        "H2:k3.sc2",
        transcript,
        crate::gpu1to1::k3::hook_prove_ext(f, g, transcript)
    ) {
        return r;
    }
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if f.len() >= (1 << 13) {
            // ZKML-DISPATCH-UNREGISTERED: host-prover sum-check accelerator
            // (`prove_ext_accel`); the resident twin `res.sumcheck` is probed.
            return crate::gpu_ntt::prove_ext_gpu(f, g, transcript);
        }
    }
    prove_ext(f, g, transcript)
}

/// Prove `Σ_x f(x)·g(x)` with BOTH operands already in the extension (the
/// restricted polynomials that appear after a reduction whose incoming claim
/// point is itself in GF(p²): e.g. the second bilinear matmul in the attention
/// spine, or a batch whose eq-weights are extension). Every round is in the
/// extension; there is no cheap base round-0 because the operands are extension
/// from the start. Returns (sum, proof, point, f(point), g(point)).
pub fn prove_ext(f: &[E], g: &[E], transcript: &mut Transcript) -> (E, SumcheckExtProof, Vec<E>, E, E) {
    assert_eq!(f.len(), g.len());
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");

    // 0-variable sum-check (single element): the sum is just f[0]·g[0]; there are
    // no rounds. (Triggered e.g. by a weight-gradient matmul contracting over a
    // single row, S=1.)
    if n == 0 {
        return (f[0] * g[0], SumcheckExtProof { round_polys: Vec::new() }, Vec::new(), f[0], g[0]);
    }

    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);

    let (mut fe, mut ge): (Vec<E>, Vec<E>) = (Vec::new(), Vec::new());

    let rp0 = round_poly_ext(f, g);
    let claimed_sum = rp0[0] + rp0[1];

    for round in 0..n {
        let (fr, gr): (&[E], &[E]) = if round == 0 { (f, g) } else { (&fe, &ge) };
        let rp = if round == 0 { rp0 } else { round_poly_ext(fr, gr) };
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        let (nf, ng) = (fold_ext(fr, r), fold_ext(gr, r));
        fe = nf;
        ge = ng;
    }
    (claimed_sum, SumcheckExtProof { round_polys }, point, fe[0], ge[0])
}
