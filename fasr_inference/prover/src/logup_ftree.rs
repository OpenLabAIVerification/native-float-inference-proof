use crate::goldilocks::{challenge_goldilocks2, eq_weights, lift, Goldilocks as B, Ext as E};
use crate::hash_pcs::{
    LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs,
    MultilinearPcsExt, MultilinearPcsProve,
};
use crate::sumcheck_ext::{
    absorb_ext4, eval_base_at_ext, eval_ext_mle, fold_ext, verify3_ext, Sumcheck3ExtProof,
};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

pub use zkml_reduction::logup_ftree_verify::{
    absorb_e, verify_ftree_virtual, verify_side, FTreeLayerProof, FTreeSideProof, FTreeVirtualProof,
};

/// Same Ligero query budget as [`crate::logup`]'s: and that is now the
/// protocol's `T`, not a local literal. "The two arms must be compared at the
/// same security" was the right instinct; both arms were being compared at
/// **2^-16.6**, because `0.75^40` is not `2^-40`. See
/// [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`].
use zkml_verifier::sound_inference::MIN_PCS_QUERIES as FTREE_QUERIES;

const PAR_MIN_PAIRS: usize = 1 << 12;

const PAR_MIN_UNZIP: usize = 1 << 16;

// ---------------------------------------------------------------------------
// GPU dispatch: OFF by default
// ---------------------------------------------------------------------------

/// Which arm proves a layer's sum-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FTreeArm {
    /// The host loop in [`prove_layer_cpu`]. The bit-exact oracle, always.
    Cpu,
    /// `gpu_ntt::ftree_layer_sumcheck_gpu`: two lock-step `gl2_sumcheck3.cu`
    /// contexts. Needs `--features cuda_kernels` AND a device.
    Device,

    Model,
    /// **The whole tree in [`crate::spec_gl`]**: canonical `u64` limbs and a
    /// hand-written Karatsuba instead of arkworks' Montgomery backend, plus the
    /// three structural fixes named in the v2 report (`eq` never materialised as
    /// a folded operand, folds in place, the witness side's constant-1
    /// numerators never multiplied through).
    ///
    /// Unlike [`Device`](FTreeArm::Device) and [`Model`](FTreeArm::Model) this is
    /// NOT a per-layer arm: it owns the tree build and both sides, because the
    /// point is to never cross the representation boundary in a hot loop.
    /// [`FTreeGpu::min_width`] is therefore ignored for it.
    ///
    /// Bit-identical to [`Cpu`](FTreeArm::Cpu): same round polys, same finals,
    /// same FS digest: and gated as such. Field arithmetic is exact, so this is
    /// a guarantee, not a hope: only the REPRESENTATION differs.
    Spec,
    /// [`Spec`](FTreeArm::Spec) with layers of width ≥ [`FTreeGpu::min_width`]
    /// on the FUSED kernel `cuda/gl2_ftree_layer.cu`: ONE context, ONE round
    /// launch, ONE fold launch, three evaluation points, `eq` as a per-round
    /// weight. Needs `--features cuda_kernels` AND a device.
    SpecDevice,

    SpecModel,
}

pub const FTREE_GPU_MIN_WIDTH: usize = 1 << 13;

/// The layer dispatch decision: which arm, from what width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FTreeGpu {
    pub arm: FTreeArm,
    pub min_width: usize,
}

impl FTreeGpu {
    /// The arkworks-`E` tree: no device, and no specialised representation.
    /// **The bit-exact ORACLE, not the default**: every arm gate proves itself
    /// against this shape, and `ZKML_FTREE_GPU=0` selects it explicitly.
    pub const OFF: Self = Self { arm: FTreeArm::Cpu, min_width: usize::MAX };

    pub const DEFAULT: Self = Self { arm: FTreeArm::Spec, min_width: usize::MAX };

    pub fn from_env() -> Self {
        Self::from_vars(
            std::env::var("ZKML_FTREE_GPU").ok().as_deref(),
            std::env::var("ZKML_FTREE_GPU_MIN").ok().as_deref(),
        )
    }

    /// The pure half of [`from_env`], so the gate for it does not have to mutate
    /// process-global state under a parallel test runner.
    pub fn from_vars(mode: Option<&str>, min: Option<&str>) -> Self {
        let arm = match mode {
            Some("0") => return Self::OFF,
            Some("1") => FTreeArm::Device,
            Some("2") => FTreeArm::Model,
            Some("3") => FTreeArm::Spec,
            Some("4") => FTreeArm::SpecDevice,
            Some("5") => FTreeArm::SpecModel,
            _ => return Self::DEFAULT,
        };
        let min_width = min.and_then(|s| s.parse().ok()).unwrap_or(FTREE_GPU_MIN_WIDTH);
        Self { arm, min_width }
    }

    /// Does this arm run the specialised (canonical-limb) tree at all?
    pub fn is_spec(&self) -> bool {
        matches!(self.arm, FTreeArm::Spec | FTreeArm::SpecDevice | FTreeArm::SpecModel)
    }

    /// Does layer `k` (width `2^k`) go to a PER-LAYER arm? False for
    /// [`FTreeArm::Spec`], whose whole point is that the host loop IS the arm.
    pub fn dispatches(&self, k: usize) -> bool {
        !matches!(self.arm, FTreeArm::Cpu | FTreeArm::Spec) && (1usize << k) >= self.min_width
    }
}

/// A self-contained LogUp-GKR lookup proof. Note what is ABSENT: no helper
/// commitment, no helper openings, no per-site padded slot table.
pub struct FTreeLookupProof {
    pub w_comm: LigeroCommitment,
    pub m_comm: LigeroCommitment,
    pub wit: FTreeSideProof,
    pub tab: FTreeSideProof,
    /// `w(ζ)`: the witness column at the witness tree's leaf point.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
    /// `m(ζ')`: the multiplicity column at the table tree's leaf point.
    pub m_at: E,
    pub m_at_proof: LigeroProofExt,
}

// ---------------------------------------------------------------------------
// Table padding
// ---------------------------------------------------------------------------

/// Pad `(table, m)` to a power-of-two length. Padding entries carry
/// multiplicity **0**, so they contribute `0/(α − t_pad)`: nothing: while
/// keeping the denominator nonzero. Duplicating an existing table value is
/// sound: equality of the two rational functions constrains the TOTAL residue
/// at each distinct value, and the duplicates all have `m = 0`.
///
/// Padding with `B::zero()` would be equally sound; the first table entry is
/// used so a table that legitimately contains 0 needs no special case.
fn pad_table(table: &[B], m: &[u64]) -> (Vec<B>, Vec<B>) {
    debug_assert_eq!(table.len(), m.len());
    let padded = table.len().next_power_of_two();
    let filler = table[0];
    let mut t = Vec::with_capacity(padded);
    let mut mm = Vec::with_capacity(padded);
    t.extend_from_slice(table);
    mm.extend(m.iter().map(|&x| B::from(x)));
    t.resize(padded, filler);
    mm.resize(padded, B::zero());
    (t, mm)
}

// ---------------------------------------------------------------------------
// The fraction tree
// ---------------------------------------------------------------------------

fn build_tree(p_leaf: Vec<E>, q_leaf: Vec<E>) -> Vec<(Vec<E>, Vec<E>)> {
    let n = p_leaf.len().trailing_zeros() as usize;
    let mut layers: Vec<(Vec<E>, Vec<E>)> = vec![(Vec::new(), Vec::new()); n + 1];
    layers[n] = (p_leaf, q_leaf);
    for k in (0..n).rev() {
        let (cp, cq) = &layers[k + 1];
        let half = 1usize << k;
        let body = |x: usize| {
            let (a, b) = (cp[2 * x], cq[2 * x]);
            let (c, d) = (cp[2 * x + 1], cq[2 * x + 1]);
            (a * d + c * b, b * d)
        };
        let (p, q): (Vec<E>, Vec<E>) = if half >= PAR_MIN_PAIRS {
            (0..half).into_par_iter().map(body).unzip()
        } else {
            (0..half).map(body).unzip()
        };
        layers[k] = (p, q);
    }
    layers
}

/// Round polynomial of `Σ_x eq(x)·[a0·b1 + a1·b0 + λ·b0·b1]`, evaluated at
/// X = 0,1,2,3. Degree 3: `eq` is multilinear, the bracket is degree 2.
fn round_poly_ftree(eq: &[E], a0: &[E], b0: &[E], a1: &[E], b1: &[E], lam: E) -> [E; 4] {
    let half = eq.len() / 2;
    let body = |j: usize| {
        // Linear extrapolation of each operand to X = 0,1,2,3.
        let ext = |v: &[E]| {
            let (v0, v1) = (v[2 * j], v[2 * j + 1]);
            let d = v1 - v0;
            let v2 = v1 + d;
            [v0, v1, v2, v2 + d]
        };
        let (e, x0, y0, x1, y1) = (ext(eq), ext(a0), ext(b0), ext(a1), ext(b1));
        let t = |i: usize| e[i] * (x0[i] * y1[i] + x1[i] * y0[i] + lam * (y0[i] * y1[i]));
        (t(0), t(1), t(2), t(3))
    };
    let (s0, s1, s2, s3) = if half >= PAR_MIN_PAIRS {
        (0..half).into_par_iter().map(body).reduce(
            || (E::zero(), E::zero(), E::zero(), E::zero()),
            |(a, b, c, d), (w, x, y, z)| (a + w, b + x, c + y, d + z),
        )
    } else {
        let (mut s0, mut s1, mut s2, mut s3) = (E::zero(), E::zero(), E::zero(), E::zero());
        for j in 0..half {
            let (p0, p1, p2, p3) = body(j);
            s0 += p0;
            s1 += p1;
            s2 += p2;
            s3 += p3;
        }
        (s0, s1, s2, s3)
    };
    [s0, s1, s2, s3]
}

/// De-interleave a layer of `2^(k+1)` values into its even (`b = 0`) and odd
/// (`b = 1`) halves: `f(0, ·)` and `f(1, ·)` under the LSB-first convention.
fn split_lsb(v: &[E]) -> (Vec<E>, Vec<E>) {
    let half = v.len() / 2;
    let mut a = Vec::with_capacity(half);
    let mut b = Vec::with_capacity(half);
    for x in 0..half {
        a.push(v[2 * x]);
        b.push(v[2 * x + 1]);
    }
    (a, b)
}

/// The host layer loop: `k` rounds of the degree-3 sum-check over
/// `eq·[a0·b1 + a1·b0 + λ·b0·b1]`. THE ORACLE: every other arm is asserted
/// bit-identical to this. Returns `(round_polys, y, a0(y), b0(y), a1(y), b1(y))`.
#[allow(clippy::too_many_arguments)]
fn prove_layer_cpu(
    k: usize,
    mut eq: Vec<E>,
    mut a0: Vec<E>,
    mut b0: Vec<E>,
    mut a1: Vec<E>,
    mut b1: Vec<E>,
    lam: E,
    claim_p: E,
    claim_q: E,
    transcript: &mut Transcript,
) -> (Vec<[E; 4]>, Vec<E>, E, E, E, E) {
    let mut round_polys = Vec::with_capacity(k);
    let mut y = Vec::with_capacity(k);
    for round in 0..k {
        let rp = round_poly_ftree(&eq, &a0, &b0, &a1, &b1, lam);
        // The sum-check's OWN claim check, mirrored prover-side: round 0's
        // p(0)+p(1) is the whole sum, which must be the parent's batched
        // claim. (Comparing the parent claim to the FINAL point evaluation
        // instead: the natural-looking assert: is wrong: a sum-check
        // reduces a sum to a point value, it does not preserve it.)
        debug_assert!(round != 0 || rp[0] + rp[1] == claim_p + lam * claim_q,
            "layer {k}: round-0 sum must equal the parent claim");
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        eq = fold_ext(&eq, r);
        a0 = fold_ext(&a0, r);
        b0 = fold_ext(&b0, r);
        a1 = fold_ext(&a1, r);
        b1 = fold_ext(&b1, r);
        round_polys.push(rp);
        y.push(r);
    }
    (round_polys, y, a0[0], b0[0], a1[0], b1[0])
}

/// The non-CPU arms. `None`: and the transcript UNTOUCHED: whenever the arm
/// cannot run, so the caller falls through to [`prove_layer_cpu`].
///
/// Both arms drive the same decomposition (`c0 = a0 + λ·b0`, two lock-step
/// degree-3 product sum-checks); see `gpu_ref_models::ftree_layer_model` for why
/// that needs no new CUDA.
#[allow(clippy::too_many_arguments)]
fn prove_layer_arm(
    arm: FTreeArm,
    eq: &[E],
    a0: &[E],
    b0: &[E],
    a1: &[E],
    b1: &[E],
    lam: E,
    transcript: &mut Transcript,
) -> Option<(Vec<[E; 4]>, Vec<E>, E, E, E, E)> {
    match arm {
        // The spec arms never reach here: `prove_ftree_lookup_arm` branches on
        // `is_spec()` first, and `dispatches` is false for `Spec`. The match
        // stays exhaustive rather than falling into a `_` that would silently
        // swallow a future arm.
        FTreeArm::Cpu | FTreeArm::Spec => None,
        FTreeArm::SpecDevice | FTreeArm::SpecModel => {
            unreachable!("spec arms are routed by prove_side_spec, not prove_layer_arm")
        }
        FTreeArm::Model => {
            Some(crate::gpu_ref_models::ftree_layer_model(eq, a0, b0, a1, b1, lam, transcript))
        }
        FTreeArm::Device => {
            #[cfg(feature = "cuda_kernels")]
            {
                let mut _dp = crate::gpu_dispatch::Probe::new("arg.ftree.gkr");
                return _dp.attempt(crate::gpu_ntt::ftree_layer_sumcheck_gpu(
                    eq, a0, b0, a1, b1, lam, transcript,
                ));
            }
            #[cfg(not(feature = "cuda_kernels"))]
            {
                // Asked for the device on a build that carries no kernel. Count
                // it: a run that silently fell through to the host must not be
                // indistinguishable from one that never asked.
                crate::gpu_dispatch::record_outcome(
                    "arg.ftree.gkr",
                    crate::gpu_dispatch::Outcome::KernelAbsent,
                );
                None
            }
        }
    }
}

fn prove_side(
    layers: &mut [(Vec<E>, Vec<E>)],
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> (FTreeSideProof, Vec<E>, E, E) {
    let n = layers.len() - 1;
    let (root_p, root_q) = (layers[0].0[0], layers[0].1[0]);
    absorb_e(transcript, &[root_p, root_q]);

    let mut z: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (root_p, root_q);
    let mut out = Vec::with_capacity(n);

    for k in 0..n {
        let lam = challenge_goldilocks2(transcript);
        let (cp, cq) = std::mem::take(&mut layers[k + 1]);
        let (a0, a1) = split_lsb(&cp);
        drop(cp);
        let (b0, b1) = split_lsb(&cq);
        drop(cq);
        let eq = eq_weights(&z);
        debug_assert_eq!(eq.len(), 1usize << k);

        // The arm is tried BEFORE the first transcript write of the round loop
        // and returns `None` without touching it, so the fall-through is clean.
        let armed = if gpu.dispatches(k) {
            prove_layer_arm(gpu.arm, &eq, &a0, &b0, &a1, &b1, lam, transcript)
        } else {
            None
        };
        let (round_polys, y, fa0, fb0, fa1, fb1) = match armed {
            Some(v) => v,
            None => prove_layer_cpu(k, eq, a0, b0, a1, b1, lam, claim_p, claim_q, transcript),
        };
        debug_assert!(
            k != 0 || claim_p + lam * claim_q == fa0 * fb1 + fa1 * fb0 + lam * (fb0 * fb1),
            "layer 0 has no sum-check rounds, so the tie IS the whole reduction"
        );

        absorb_e(transcript, &[fa0, fb0, fa1, fb1]);
        let r = challenge_goldilocks2(transcript);
        claim_p = fa0 + r * (fa1 - fa0);
        claim_q = fb0 + r * (fb1 - fb0);
        // z' = (r, y): `r` is variable 0 of layer k+1, `y` are variables 1..k.
        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend_from_slice(&y);
        z = z_next;

        out.push(FTreeLayerProof {
            sc: Sumcheck3ExtProof { round_polys },
            a0: fa0,
            b0: fb0,
            a1: fa1,
            b1: fb1,
        });
    }

    (FTreeSideProof { root_p, root_q, layers: out }, z, claim_p, claim_q)
}

// ---------------------------------------------------------------------------
// THE SPECIALISED ARM: same algebra, different representation.
//
// Every function below is the twin of one above it with `E` replaced by
// `spec_gl::S`. Field arithmetic is exact, so "twin" means BIT-IDENTICAL, and
// `the_spec_arm_is_bit_identical_to_the_cpu_arm` pins it on every build.
//
// The only crossings of the representation boundary are O(rounds), not O(N):
// the four round-poly evaluations that get absorbed, the challenge that comes
// back, and the four finals.
// ---------------------------------------------------------------------------

use crate::spec_gl::{self as sg, S};

pub(crate) struct SpecTree<'a> {
    /// `layers[n]` is ALWAYS empty: see [`Leaf`].
    pub(crate) layers: Vec<(Vec<S>, Vec<S>)>,
    pub(crate) leaf: Leaf<'a>,
}

#[derive(Clone, Copy)]
pub(crate) struct Leaf<'a> {
    pub(crate) base: LeafBase<'a>,
    pub(crate) num: Option<&'a [B]>,
    pub(crate) alpha: S,
}

#[derive(Clone, Copy)]
pub(crate) enum LeafBase<'a> {
    Base(&'a [B]),
    Ext(&'a [E]),

    Folded { lo: &'a [B], t0: &'a [B], hi: &'a [B], lambda: S, mu: S },
}

impl LeafBase<'_> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            LeafBase::Base(v) => v.len(),
            LeafBase::Ext(v) => v.len(),
            LeafBase::Folded { lo, .. } => 2 * lo.len(),
        }
    }

    /// Leaf value `i`, canonical: so it is bit-equal to `to_s` of the
    /// arkworks value the oracle computes.
    #[inline]
    pub(crate) fn val(&self, i: usize) -> S {
        match *self {
            LeafBase::Base(b) => sg::base_s(sg::to_u64(b[i])),
            LeafBase::Ext(e) => sg::to_s(e[i]),
            LeafBase::Folded { lo, t0, hi, lambda, mu } => {
                let n = lo.len();
                if i < n {
                    let mut s = sg::s_scale(lambda, sg::to_u64(t0[i]));
                    s[0] = sg::add(sg::to_u64(lo[i]), s[0]);
                    s
                } else {
                    let mut s = mu;
                    s[0] = sg::add(sg::to_u64(hi[i - n]), mu[0]);
                    s
                }
            }
        }
    }
}

impl Leaf<'_> {
    #[inline]
    pub(crate) fn q(&self, i: usize) -> S {
        sg::s_sub(self.alpha, self.base.val(i))
    }
    #[inline]
    pub(crate) fn p(&self, i: usize) -> S {
        self.num.map_or(sg::ONE, |m| sg::base_s(sg::to_u64(m[i])))
    }
    pub(crate) fn ones(&self) -> bool {
        self.num.is_none()
    }
}

/// The public view of a [`LeafBase`] for the 1:1 port's K4 and A3 twins
/// (hooks H4, H6b), field by field.
#[cfg(feature = "cuda_kernels")]
fn leaf_src_view<'a>(b: &LeafBase<'a>) -> crate::gpu1to1::k4::LeafSrc<'a> {
    use crate::gpu1to1::k4::LeafSrc;
    match *b {
        LeafBase::Base(v) => LeafSrc::Base(v),
        LeafBase::Ext(v) => LeafSrc::Ext(v),
        LeafBase::Folded { lo, t0, hi, lambda, mu } => LeafSrc::Folded { lo, t0, hi, lambda, mu },
    }
}

/// The public view of a [`Leaf`] (hook H4).
#[cfg(feature = "cuda_kernels")]
fn leaf_view<'a>(l: &Leaf<'a>) -> crate::gpu1to1::k4::LeafView<'a> {
    crate::gpu1to1::k4::LeafView { src: leaf_src_view(&l.base), num: l.num, alpha: l.alpha }
}

/// Split a layer of `2^(k+1)` pairs into its even/odd halves in parallel.
#[inline]
pub(crate) fn unzip_half<F: Fn(usize) -> (S, S) + Sync + Send>(half: usize, body: F) -> (Vec<S>, Vec<S>) {
    if half >= PAR_MIN_UNZIP {
        (0..half).into_par_iter().map(body).unzip()
    } else {
        (0..half).map(body).unzip()
    }
}

/// [`build_tree`] over `S`, starting one level UP: layer `n−1` comes straight
/// from [`Leaf`] with a strided read, so the `2^n`-element leaf layer is never
/// allocated and `layers[n]` stays empty.
pub(crate) fn build_tree_spec(leaf: Leaf<'_>) -> SpecTree<'_> {
    if let Some(layers) =
        crate::gpu1to1_hook!(K4, "H4:k4.build", crate::gpu1to1::k4::hook_build(&leaf_view(&leaf)))
    {
        return SpecTree { layers, leaf };
    }
    let n = leaf.base.len().trailing_zeros() as usize;
    let ones = leaf.ones();
    let mut layers: Vec<(Vec<S>, Vec<S>)> = vec![(Vec::new(), Vec::new()); n + 1];
    for k in (0..n).rev() {
        let half = 1usize << k;
        let next = if k + 1 == n {
            unzip_half(half, |x| {
                let (b, d) = (leaf.q(2 * x), leaf.q(2 * x + 1));
                let p = if ones {
                    sg::s_add(d, b)
                } else {
                    sg::s_mul_add_mul(leaf.p(2 * x), d, leaf.p(2 * x + 1), b)
                };
                (p, sg::s_mul(b, d))
            })
        } else {
            let (cp, cq) = &layers[k + 1];
            unzip_half(half, |x| {
                let (b, d) = (cq[2 * x], cq[2 * x + 1]);
                (sg::s_mul_add_mul(cp[2 * x], d, cp[2 * x + 1], b), sg::s_mul(b, d))
            })
        };
        layers[k] = next;
    }
    SpecTree { layers, leaf }
}

/// **`eq` is not an operand.** `suf[s] = eq(z[k−s..k], ·)`, length `2^s`.
///
/// The folded eq array at round `j` is *exactly* `c_j · eq(z[j..k], ·)` for a
/// scalar `c_j`: a fold multiplies the whole tensor by one factor and drops one
/// coordinate, it does not mix entries. So eq never has to be a fifth folded,
/// extrapolated, multiplied-through array: the round polynomial factors as
///
/// ```text
///   p_j(X) = c_j · L_j(X) · H_j(X),   L_j(X) = (1−z_j)(1−X) + z_j·X
/// ```
///
/// with `H_j(X) = Σ_{x'} suf[k−1−j][x']·G(X, x')` of degree 2. Same transcript
///: `p_j` is still emitted at X = 0,1,2,3: for one fewer operand, one fewer
/// fold per round, and three point-evaluations of the bracket instead of four.
///
/// Total cost `Σ_s 2^s = 2^k − 1` multiplies and the same `2^k` elements of
/// storage the single `eq_weights` tensor it replaces used, but paid ONCE per
/// layer instead of re-folded every round.
pub(crate) fn eq_suffixes(z: &[S]) -> Vec<Vec<S>> {
    let k = z.len();
    let mut out: Vec<Vec<S>> = Vec::with_capacity(k.max(1));
    out.push(vec![sg::ONE]);
    for s in 1..k {
        let zi = z[k - s];
        let om = sg::s_sub(sg::ONE, zi);
        let prev = &out[s - 1];
        let len = 1usize << s;
        let body = |m: usize| sg::s_mul(if m & 1 == 1 { zi } else { om }, prev[m >> 1]);
        let cur: Vec<S> = if len >= PAR_MIN_PAIRS {
            (0..len).into_par_iter().map(body).collect()
        } else {
            (0..len).map(body).collect()
        };
        out.push(cur);
    }
    out
}

pub(crate) struct Fold2 {
    pub(crate) cur: Vec<S>,
    pub(crate) nxt: Vec<S>,
    pub(crate) len: usize,
}

impl Fold2 {
    pub(crate) fn new(v: Vec<S>) -> Self {
        let n = v.len();
        Self { nxt: vec![sg::ZERO; n / 2], cur: v, len: n }
    }

    #[inline]
    pub(crate) fn get(&self) -> &[S] {
        &self.cur[..self.len]
    }

    pub(crate) fn fold(&mut self, r: S) {
        let half = self.len / 2;
        let src = &self.cur[..self.len];
        let dst = &mut self.nxt[..half];
        let body = |(k, o): (usize, &mut S)| {
            *o = sg::s_add(src[2 * k], sg::s_mul(r, sg::s_sub(src[2 * k + 1], src[2 * k])));
        };
        if half >= PAR_MIN_PAIRS {
            dst.par_iter_mut().enumerate().for_each(body);
        } else {
            dst.iter_mut().enumerate().for_each(body);
        }
        std::mem::swap(&mut self.cur, &mut self.nxt);
        self.len = half;
    }
}

/// `H(X) = Σ_{x'} t[x']·(c0(X)·b1(X) + a1(X)·b0(X))` at X = 0,1,2.
///
/// `c0 = a0 + λ·b0` is formed ONCE per layer and folded like any other operand
/// (folding is linear, so `fold(c0) = fold(a0) + λ·fold(b0)`), which turns the
/// three-product bracket `a0·b1 + a1·b0 + λ·b0·b1` into a two-product one. Same
/// identity the device arm's two-context decomposition uses; `a0(y)` is
/// recovered as `c0(y) − λ·b0(y)` at the end.
pub(crate) fn round_h(t: &[S], c0: &[S], b0: &[S], a1: &[S], b1: &[S]) -> [S; 3] {
    let half = t.len();
    let body = |j: usize| {
        let ext = |v: &[S]| {
            let (v0, v1) = (v[2 * j], v[2 * j + 1]);
            [v0, v1, sg::s_add(v1, sg::s_sub(v1, v0))]
        };
        let (x0, y0, x1, y1) = (ext(c0), ext(b0), ext(a1), ext(b1));
        let w = t[j];
        let h = |i: usize| sg::s_mul(w, sg::s_mul_add_mul(x0[i], y1[i], x1[i], y0[i]));
        (h(0), h(1), h(2))
    };
    reduce3(half, body)
}

/// [`round_h`] for the WITNESS side's bottom layer, where `a0 ≡ a1 ≡ 1` (a fold
/// of a constant vector is that constant, so it stays true every round). The
/// bracket collapses to `b0 + b1 + λ·b0·b1` and the two `a` arrays do not exist.
pub(crate) fn round_h_ones(t: &[S], b0: &[S], b1: &[S], lam: S) -> [S; 3] {
    let half = t.len();
    let body = |j: usize| {
        let ext = |v: &[S]| {
            let (v0, v1) = (v[2 * j], v[2 * j + 1]);
            [v0, v1, sg::s_add(v1, sg::s_sub(v1, v0))]
        };
        let (y0, y1) = (ext(b0), ext(b1));
        let w = t[j];
        let h = |i: usize| {
            sg::s_mul(
                w,
                sg::s_add(sg::s_add(y0[i], y1[i]), sg::s_mul(lam, sg::s_mul(y0[i], y1[i]))),
            )
        };
        (h(0), h(1), h(2))
    };
    reduce3(half, body)
}

#[inline]
pub(crate) fn reduce3<F: Fn(usize) -> (S, S, S) + Sync + Send>(half: usize, body: F) -> [S; 3] {
    let (s0, s1, s2) = if half >= PAR_MIN_PAIRS {
        (0..half).into_par_iter().map(&body).reduce(
            || (sg::ZERO, sg::ZERO, sg::ZERO),
            |(a, b, c), (x, y, z)| (sg::s_add(a, x), sg::s_add(b, y), sg::s_add(c, z)),
        )
    } else {
        let (mut s0, mut s1, mut s2) = (sg::ZERO, sg::ZERO, sg::ZERO);
        for j in 0..half {
            let (p0, p1, p2) = body(j);
            s0 = sg::s_add(s0, p0);
            s1 = sg::s_add(s1, p1);
            s2 = sg::s_add(s2, p2);
        }
        (s0, s1, s2)
    };
    [s0, s1, s2]
}

/// `p(X) = c · L(X) · H(X)` at X = 0,1,2,3, from `H` at 0,1,2.
///
/// `H` is degree 2, so `H(3) = 3H(2) − 3H(1) + H(0)` (adds only) and `L` is
/// linear. This is where the emitted round polynomial regains the shape
/// `absorb_ext4` and `verify3_ext` already expect: the cheaper interior does
/// NOT change the proof.
#[inline]
pub(crate) fn assemble_round_poly(c: S, zj: S, h: [S; 3]) -> [S; 4] {
    let d1 = sg::s_sub(h[1], h[0]);
    let d2 = sg::s_sub(h[2], h[1]);
    let h3 = sg::s_add(h[2], sg::s_add(d2, sg::s_sub(d2, d1)));
    let l0 = sg::s_sub(sg::ONE, zj);
    let slope = sg::s_sub(zj, l0);
    let l1 = zj;
    let l2 = sg::s_add(l1, slope);
    let l3 = sg::s_add(l2, slope);
    let f = |l: S, hv: S| sg::s_mul(c, sg::s_mul(l, hv));
    [f(l0, h[0]), f(l1, h[1]), f(l2, h[2]), f(l3, h3)]
}

/// `eq(z, r) = z·r + (1−z)(1−r)`: the scalar a fold multiplies the eq tensor
/// by, accumulated into `c_j`.
#[inline]
pub(crate) fn eq_scalar(z: S, r: S) -> S {
    sg::s_add(sg::s_mul(z, r), sg::s_mul(sg::s_sub(sg::ONE, z), sg::s_sub(sg::ONE, r)))
}

/// De-interleave over `S`: [`unzip_half`]'s strided read, with the same
/// `(v[2x], v[2x+1])` body the serial loop had and that helper's threshold.
/// `into_par_iter().unzip()` is INDEXED, so output order is index order: the
/// only thing a parallel map could have broken here.
///
/// Its `E` twin [`split_lsb`] stays serial ON PURPOSE: that arm is the
/// bit-exact ORACLE `the_spec_arm_is_bit_identical_above_the_parallel_threshold`
/// compares this one against, and an oracle that shares the suspect code tests
/// nothing.
pub(crate) fn split_lsb_spec(v: &[S]) -> (Vec<S>, Vec<S>) {
    unzip_half(v.len() / 2, |x| (v[2 * x], v[2 * x + 1]))
}

pub(crate) fn c0_fold(a0: &[S], b0: &[S], lam: S) -> Vec<S> {
    let body = |(&a, &b): (&S, &S)| sg::s_add(a, sg::s_mul(lam, b));
    if a0.len() >= PAR_MIN_PAIRS {
        a0.par_iter().zip(b0).map(body).collect()
    } else {
        a0.iter().zip(b0).map(body).collect()
    }
}

/// The contract `cuda/gl2_ftree_layer.cu` exposes, and the ONLY thing that
/// differs between the host, the ungated model and the device.
///
/// The driver loop ([`prove_layer_spec`]) is written once against this, so the
/// transcript order: absorb the assembled round poly, squeeze, fold: cannot
/// drift between arms. That is the failure mode the previous GPU arm's
/// bit-exactness gate existed to catch; here it is structural.
pub(crate) trait FtBackend {
    /// `H` at X = 0,1,2 for `half` pairs against the weight vector `t`.
    fn round(&mut self, half: usize, t: &[S]) -> [S; 3];
    fn fold(&mut self, half: usize, r: S);
    /// `(c0(y), b0(y), a1(y), b1(y))`. `c0`/`a1` are `ONE` on the `ones` path.
    fn finals(&self) -> (S, S, S, S);
}

/// The host backend: THE ORACLE. [`Fold2`] buffers, [`round_h`].
pub(crate) struct FtCpu {
    pub(crate) c0: Option<Fold2>,
    pub(crate) b0: Fold2,
    pub(crate) a1: Option<Fold2>,
    pub(crate) b1: Fold2,
    pub(crate) lam: S,
}

impl FtBackend for FtCpu {
    fn round(&mut self, _half: usize, t: &[S]) -> [S; 3] {
        match (&self.c0, &self.a1) {
            (Some(c0), Some(a1)) => round_h(t, c0.get(), self.b0.get(), a1.get(), self.b1.get()),
            _ => round_h_ones(t, self.b0.get(), self.b1.get(), self.lam),
        }
    }
    fn fold(&mut self, _half: usize, r: S) {
        if let Some(c) = self.c0.as_mut() {
            c.fold(r);
        }
        if let Some(a) = self.a1.as_mut() {
            a.fold(r);
        }
        self.b0.fold(r);
        self.b1.fold(r);
    }
    fn finals(&self) -> (S, S, S, S) {
        (
            self.c0.as_ref().map_or(sg::ONE, |c| c.get()[0]),
            self.b0.get()[0],
            self.a1.as_ref().map_or(sg::ONE, |a| a.get()[0]),
            self.b1.get()[0],
        )
    }
}

pub(crate) struct FtModel {
    pub(crate) c0: Vec<S>,
    pub(crate) b0: Vec<S>,
    pub(crate) a1: Vec<S>,
    pub(crate) b1: Vec<S>,
    pub(crate) ones: bool,
    pub(crate) lam: S,
}

impl FtBackend for FtModel {
    fn round(&mut self, half: usize, t: &[S]) -> [S; 3] {
        let (mut s0, mut s1, mut s2) = (sg::ZERO, sg::ZERO, sg::ZERO);
        for k in 0..half {
            let w = t[k];
            let (y00, y01) = (self.b0[2 * k], self.b0[2 * k + 1]);
            let y02 = sg::s_add(y01, sg::s_sub(y01, y00));
            let (y10, y11) = (self.b1[2 * k], self.b1[2 * k + 1]);
            let y12 = sg::s_add(y11, sg::s_sub(y11, y10));
            let (g0, g1, g2) = if self.ones {
                let f = |a: S, b: S| {
                    sg::s_add(sg::s_add(a, b), sg::s_mul(self.lam, sg::s_mul(a, b)))
                };
                (f(y00, y10), f(y01, y11), f(y02, y12))
            } else {
                let (x00, x01) = (self.c0[2 * k], self.c0[2 * k + 1]);
                let x02 = sg::s_add(x01, sg::s_sub(x01, x00));
                let (x10, x11) = (self.a1[2 * k], self.a1[2 * k + 1]);
                let x12 = sg::s_add(x11, sg::s_sub(x11, x10));
                let f = |x: S, y: S, xx: S, yy: S| {
                    sg::s_add(sg::s_mul(x, y), sg::s_mul(xx, yy))
                };
                (f(x00, y10, x10, y00), f(x01, y11, x11, y01), f(x02, y12, x12, y02))
            };
            s0 = sg::s_add(s0, sg::s_mul(w, g0));
            s1 = sg::s_add(s1, sg::s_mul(w, g1));
            s2 = sg::s_add(s2, sg::s_mul(w, g2));
        }
        [s0, s1, s2]
    }
    fn fold(&mut self, half: usize, r: S) {
        let f = |v: &mut Vec<S>| {
            let out: Vec<S> = (0..half)
                .map(|k| sg::s_add(v[2 * k], sg::s_mul(r, sg::s_sub(v[2 * k + 1], v[2 * k]))))
                .collect();
            *v = out;
        };
        f(&mut self.b0);
        f(&mut self.b1);
        if !self.ones {
            f(&mut self.c0);
            f(&mut self.a1);
        }
    }
    fn finals(&self) -> (S, S, S, S) {
        if self.ones {
            (sg::ONE, self.b0[0], sg::ONE, self.b1[0])
        } else {
            (self.c0[0], self.b0[0], self.a1[0], self.b1[0])
        }
    }
}

/// The device backend. A CUDA error inside a round PANICS: see
/// [`crate::gpu_ntt::FtLayerDev::round`].
#[cfg(feature = "cuda_kernels")]
pub(crate) struct FtDev {
    pub(crate) dev: crate::gpu_ntt::FtLayerDev,
}

#[cfg(feature = "cuda_kernels")]
impl FtBackend for FtDev {
    fn round(&mut self, half: usize, t: &[S]) -> [S; 3] {
        self.dev.round(half, t)
    }
    fn fold(&mut self, half: usize, r: S) {
        self.dev.fold(half, r);
    }
    fn finals(&self) -> (S, S, S, S) {
        self.dev.finals()
    }
}

pub(crate) type SpecLayerOut = (Vec<[E; 4]>, Vec<E>, S, S, S, S);

/// The non-host spec arms. `None`: and the transcript UNTOUCHED: whenever the
/// arm cannot run, so the caller falls through to [`FtCpu`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_spec_arm(
    arm: FTreeArm,
    k: usize,
    lam: S,
    ones: bool,
    z: &[S],
    suf: &[Vec<S>],
    c0: &[S],
    b0: &[S],
    a1: &[S],
    b1: &[S],
    claim_p: S,
    claim_q: S,
    transcript: &mut Transcript,
) -> Option<SpecLayerOut> {
    match arm {
        FTreeArm::SpecModel => {
            let mut bk = FtModel {
                c0: c0.to_vec(),
                b0: b0.to_vec(),
                a1: a1.to_vec(),
                b1: b1.to_vec(),
                ones,
                lam,
            };
            Some(prove_layer_spec(&mut bk, k, lam, ones, z, suf, claim_p, claim_q, transcript))
        }
        FTreeArm::SpecDevice => {
            #[cfg(feature = "cuda_kernels")]
            {
                let mut _dp = crate::gpu_dispatch::Probe::new("arg.ftree.fused");
                let zerocopy = zkml_reduction::runtime::flag("ZKML_FTREE_ZEROCOPY");
                let dev = crate::profile::timed("arg.ftree.fused.init", || {
                    crate::gpu_ntt::FtLayerDev::init(c0, b0, a1, b1, ones, lam, zerocopy)
                });
                let mut bk = match _dp.attempt(dev.map(|dev| FtDev { dev })) {
                    Some(b) => b,
                    None => return None,
                };
                return Some(crate::profile::timed("arg.ftree.fused", || {
                    prove_layer_spec(&mut bk, k, lam, ones, z, suf, claim_p, claim_q, transcript)
                }));
            }
            #[cfg(not(feature = "cuda_kernels"))]
            {
                // Asked for the device on a build with no kernel. COUNT it: a
                // run that silently fell through to the host must not be
                // indistinguishable from one that never asked.
                crate::gpu_dispatch::record_outcome(
                    "arg.ftree.fused",
                    crate::gpu_dispatch::Outcome::KernelAbsent,
                );
                None
            }
        }
        _ => None,
    }
}

/// `k` rounds of the layer sum-check against any backend. THE ONE LOOP.
///
/// `suf[k−1−j]` is round `j`'s eq-suffix weight vector; `z[j]` is the claim
/// point's `j`-th coordinate, which is what makes `L_j` linear and lets the
/// running scalar `c` absorb every fold's contribution to eq.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_spec<Bk: FtBackend>(
    bk: &mut Bk,
    k: usize,
    lam: S,
    ones: bool,
    z: &[S],
    suf: &[Vec<S>],
    claim_p: S,
    claim_q: S,
    transcript: &mut Transcript,
) -> SpecLayerOut {
    let mut c_scalar = sg::ONE;
    let mut round_polys: Vec<[E; 4]> = Vec::with_capacity(k);
    let mut y: Vec<E> = Vec::with_capacity(k);
    for j in 0..k {
        let t = &suf[k - 1 - j];
        let h = bk.round(t.len(), t);
        let rp = assemble_round_poly(c_scalar, z[j], h);
        debug_assert!(
            j != 0 || sg::s_add(rp[0], rp[1]) == sg::s_add(claim_p, sg::s_mul(lam, claim_q)),
            "layer {k}: round-0 sum must equal the parent claim"
        );
        let rp_e = [sg::from_s(rp[0]), sg::from_s(rp[1]), sg::from_s(rp[2]), sg::from_s(rp[3])];
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp_e);
        let r_e = challenge_goldilocks2(transcript);
        let r = sg::to_s(r_e);
        c_scalar = sg::s_mul(c_scalar, eq_scalar(z[j], r));
        bk.fold(t.len(), r);
        round_polys.push(rp_e);
        y.push(r_e);
    }
    let (fc0, fb0, fa1, fb1) = bk.finals();
    // `a0(y) = c0(y) − λ·b0(y)`; on the `ones` path a0 ≡ a1 ≡ 1 all the way
    // down (a fold of a constant vector is that constant).
    let fa0 = if ones { sg::ONE } else { sg::s_sub(fc0, sg::s_mul(lam, fb0)) };
    let fa1 = if ones { sg::ONE } else { fa1 };
    (round_polys, y, fa0, fb0, fa1, fb1)
}

/// [`prove_side`] over `S`. Returns the side proof (already in `E`, because it
/// travels to the verifier) and the leaf claim.
pub(crate) fn prove_side_spec(
    tree: &mut SpecTree,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> (FTreeSideProof, Vec<E>, E, E) {
    let n = tree.layers.len() - 1;
    let (root_p, root_q) = (tree.layers[0].0[0], tree.layers[0].1[0]);
    let (root_p_e, root_q_e) = (sg::from_s(root_p), sg::from_s(root_q));
    absorb_e(transcript, &[root_p_e, root_q_e]);

    let mut z: Vec<S> = Vec::new();
    let mut z_e: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (root_p, root_q);
    let mut out = Vec::with_capacity(n);

    for k in 0..n {
        let lam = sg::to_s(challenge_goldilocks2(transcript));
        // TAKEN, not borrowed: see [`prove_side`]. Each source layer is
        // dropped the instant it has been de-interleaved, so the widest layer
        // is never resident alongside the whole tree above it.
        let (cp, cq) = std::mem::take(&mut tree.layers[k + 1]);
        // `layers[n]` is empty by construction: the leaf layer is REGENERATED
        // strided out of the base column, which both skips the `2^n`-element
        // source and skips the de-interleaving copy of it: the two halves are
        // written straight from `base[2x]` / `base[2x+1]`.
        let leaf = (k + 1 == n).then_some(tree.leaf);
        let ones = leaf.is_some_and(|l| l.ones());
        let half = 1usize << k;

        let (b0v, b1v) = match leaf {
            Some(l) => unzip_half(half, |x| (l.q(2 * x), l.q(2 * x + 1))),
            None => split_lsb_spec(&cq),
        };
        drop(cq);
        // `c0 = a0 + λ·b0`, formed once and folded like any other operand
        // (folding is linear), so the bracket is `c0·b1 + a1·b0`.
        let (c0v, a1v) = if ones {
            (Vec::new(), Vec::new())
        } else {
            let (a0, a1) = match leaf {
                Some(l) => unzip_half(half, |x| (l.p(2 * x), l.p(2 * x + 1))),
                None => split_lsb_spec(&cp),
            };
            (c0_fold(&a0, &b0v, lam), a1)
        };
        drop(cp);
        let suf = eq_suffixes(&z);

        let armed: Option<SpecLayerOut> = if gpu.dispatches(k) {
            prove_layer_spec_arm(
                gpu.arm, k, lam, ones, &z, &suf, &c0v, &b0v, &a1v, &b1v, claim_p, claim_q,
                transcript,
            )
        } else {
            None
        };
        let (round_polys, y, fa0, fb0, fa1, fb1) = match armed {
            Some(v) => v,
            None => {
                let mut bk = FtCpu {
                    c0: (!ones).then(|| Fold2::new(c0v)),
                    b0: Fold2::new(b0v),
                    a1: (!ones).then(|| Fold2::new(a1v)),
                    b1: Fold2::new(b1v),
                    lam,
                };
                prove_layer_spec(&mut bk, k, lam, ones, &z, &suf, claim_p, claim_q, transcript)
            }
        };
        let f_e = [sg::from_s(fa0), sg::from_s(fb0), sg::from_s(fa1), sg::from_s(fb1)];
        absorb_e(transcript, &f_e);
        let r_e = challenge_goldilocks2(transcript);
        let r = sg::to_s(r_e);
        claim_p = sg::s_add(fa0, sg::s_mul(r, sg::s_sub(fa1, fa0)));
        claim_q = sg::s_add(fb0, sg::s_mul(r, sg::s_sub(fb1, fb0)));

        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend(y.iter().map(|&v| sg::to_s(v)));
        z = z_next;
        let mut z_next_e = Vec::with_capacity(k + 1);
        z_next_e.push(r_e);
        z_next_e.extend_from_slice(&y);
        z_e = z_next_e;

        out.push(FTreeLayerProof {
            sc: Sumcheck3ExtProof { round_polys },
            a0: f_e[0],
            b0: f_e[1],
            a1: f_e[2],
            b1: f_e[3],
        });
    }

    (
        FTreeSideProof { root_p: root_p_e, root_q: root_q_e, layers: out },
        z_e,
        sg::from_s(claim_p),
        sg::from_s(claim_q),
    )
}

#[inline]
pub(crate) fn gkr_side<T>(witness: bool, f: impl FnOnce() -> T) -> T {
    crate::profile::timed("arg.ftree.gkr", || {
        crate::profile::timed(if witness { "ftree.wit_side" } else { "ftree.tab_side" }, f)
    })
}

/// The spec arm's build + both sides, factored out of [`prove_ftree_lookup_arm`]
/// so the commit / multiplicity / opening half is shared verbatim between arms.
#[allow(clippy::type_complexity)]
pub(crate) fn ftree_gkr_spec(
    w: LeafBase<'_>,
    t_pad: LeafBase<'_>,
    m_pad: &[B],
    alpha: E,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E, FTreeSideProof, Vec<E>, E, E)> {
    if let Some(r) = crate::gpu1to1_hook_t!(A3, "H6b:a3.virtual", transcript, {
        let a = sg::to_s(alpha);
        let lw = crate::gpu1to1::k4::LeafView { src: leaf_src_view(&w), num: None, alpha: a };
        let lt = crate::gpu1to1::k4::LeafView { src: leaf_src_view(&t_pad), num: Some(m_pad), alpha: a };
        crate::gpu1to1::a3::hook_gkr_pair(&lw, &lt, transcript)
    }) {
        return r;
    }
    let alpha_s = sg::to_s(alpha);
    // Witness numerators are all 1: see [`Leaf`].
    let leaf_w = Leaf { base: w, num: None, alpha: alpha_s };
    let leaf_t = Leaf { base: t_pad, num: Some(m_pad), alpha: alpha_s };
    let (mut tree_w, mut tree_t) = crate::profile::timed("arg.ftree.build", || {
        (build_tree_spec(leaf_w), build_tree_spec(leaf_t))
    });
    if tree_w.layers[0].1[0] == sg::ZERO || tree_t.layers[0].1[0] == sg::ZERO {
        return None;
    }
    let (wit, zw, pw, qw) = gkr_side(true, || prove_side_spec(&mut tree_w, transcript, gpu));
    let (tab, zt, pt, qt) = gkr_side(false, || prove_side_spec(&mut tree_t, transcript, gpu));
    Some((wit, zw, pw, qw, tab, zt, pt, qt))
}

/// **ONE SIDE of a fraction-tree identity, at a CALLER-SUPPLIED α**: the seam
/// the SHARED-α arm needs, and the only new prover primitive it needs.
///
/// [`prove_ftree_virtual_with`] squeezes its own α and then runs exactly two
/// sides. A layer that shares ONE α across `B` causal blocks runs `B` witness
/// sides and ONE table side, so the squeeze has to leave the side and the sides
/// have to be callable one at a time. **No GKR code is duplicated:** this is the
/// same [`prove_side`] / [`prove_side_spec`] the two-side function calls, with
/// the leaf build hoisted out: which also means each tree is built, proven and
/// DROPPED before the next one is built, so `B` sides cost one tree of peak, not
/// `B`.
///
/// `num = None` is the witness side (numerators all 1); `Some(m)` is the table
/// side with the committed multiplicity column. `vals` is the leaf column ,
/// the witness values, or the PADDED table. `None` is a refusal: α collided with
/// a leaf value, so some denominator is zero.
pub fn prove_ftree_side_at(
    vals: &[E],
    num: Option<&[B]>,
    alpha: E,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E)> {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A3,
        "H5:a3.side",
        transcript,
        crate::gpu1to1::a3::hook_side_at(vals, num, alpha, transcript)
    ) {
        return Some(r);
    }
    assert!(vals.len().is_power_of_two() && vals.len() >= 2, "a side needs 2^k ≥ 2 leaves");
    debug_assert!(num.map_or(true, |m| m.len() == vals.len()));
    if gpu.is_spec() {
        prove_leaf_spec(Leaf { base: LeafBase::Ext(vals), num, alpha: sg::to_s(alpha) }, transcript, gpu)
    } else {
        let mut tree = crate::profile::timed("arg.ftree.build", || {
            let p: Vec<E> = match num {
                None => vec![E::one(); vals.len()],
                Some(m) => m.iter().map(|&x| lift(x)).collect(),
            };
            let q: Vec<E> = vals.par_iter().map(|&v| alpha - v).collect();
            build_tree(p, q)
        });
        if tree[0].1[0].is_zero() {
            return None;
        }
        Some(gkr_side(num.is_none(), || prove_side(&mut tree, transcript, gpu)))
    }
}

/// [`prove_ftree_side_at`]'s spec body, over any [`Leaf`].
pub(crate) fn prove_leaf_spec(
    leaf: Leaf<'_>,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E)> {
    let mut tree = crate::profile::timed("arg.ftree.build", || build_tree_spec(leaf));
    if tree.layers[0].1[0] == sg::ZERO {
        return None;
    }
    Some(gkr_side(leaf.num.is_none(), || prove_side_spec(&mut tree, transcript, gpu)))
}

pub fn folded_leaf<'a>(
    lo: &'a [B],
    t0: &'a [B],
    hi: &'a [B],
    lambda: E,
    mu: E,
) -> impl Fn(usize) -> E + Sync + Send + 'a {
    let n = lo.len();
    move |i| {
        if i < n {
            lift(lo[i]) + lambda.mul_by_base_prime_field(&t0[i])
        } else {
            lift(hi[i - n]) + mu
        }
    }
}

/// **P5 (#109): a WITNESS side whose leaves are `[lo + λ·t0 ‖ hi + μ]`, read
/// straight from the committed columns.** Byte-identical transcript to
/// `prove_ftree_side_at(&lookup_witness_elem(..), None, ..)` (resp. `_row`): the
/// spec tree only ever reads a leaf through [`Leaf::q`], at its build
/// (layer `n−1`) and at its last round, so computing the value there instead of
/// loading it from a `2n`-element `Vec<E>` changes no value and no order. The
/// arkworks oracle arm ([`FTreeGpu::OFF`]) has no virtual leaf, so it
/// materialises: the same values.
#[allow(clippy::too_many_arguments)]
pub fn prove_ftree_side_folded(
    lo: &[B],
    t0: &[B],
    hi: &[B],
    lambda: E,
    mu: E,
    alpha: E,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E)> {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A3,
        "H6:a3.side",
        transcript,
        crate::gpu1to1::a3::hook_side_folded(lo, t0, hi, lambda, mu, alpha, transcript)
    ) {
        return Some(r);
    }
    assert!(lo.len() == t0.len() && lo.len() == hi.len(), "three columns, one length");
    let base = LeafBase::Folded { lo, t0, hi, lambda: sg::to_s(lambda), mu: sg::to_s(mu) };
    if !gpu.is_spec() {
        let leaf = folded_leaf(lo, t0, hi, lambda, mu);
        let vals: Vec<E> = (0..base.len()).into_par_iter().map(leaf).collect();
        return prove_ftree_side_at(&vals, None, alpha, transcript, gpu);
    }
    assert!(base.len().is_power_of_two(), "a side needs 2^k ≥ 2 leaves");
    prove_leaf_spec(Leaf { base, num: None, alpha: sg::to_s(alpha) }, transcript, gpu)
}

// ---------------------------------------------------------------------------
// The argument
// ---------------------------------------------------------------------------

/// Commit a column (GPU when built with CUDA, mirroring `logup::commit_col`).
fn commit_col(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    commit_col_hiding(pcs, evals, n_vars, false)
}

/// [`commit_col`] with the hiding pad the caller asks for. `hide = false` is
/// byte-identical to the old body: the `pad_cols` argument is 0 and both arms
/// ignore it.
pub fn commit_col_hiding(
    pcs: &LigeroPcs,
    evals: &[B],
    n_vars: usize,
    hide: bool,
) -> (LigeroProverState<B>, LigeroCommitment) {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        pcs.commit_gpu(evals, n_vars, hide)
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    {
        MultilinearPcs::<B>::commit_with_pad(
            pcs,
            evals,
            n_vars,
            zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide),
        )
    }
}

pub fn prove_ftree_lookup(
    w: &[B],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<FTreeLookupProof> {
    prove_ftree_lookup_arm(w, table, transcript, FTreeGpu::from_env())
}

pub fn prove_ftree_lookup_arm(
    w: &[B],
    table: &[B],
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<FTreeLookupProof> {
    let n_w = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n_w, w.len(), "witness length must be a power of two");
    assert!(n_w >= 1, "witness needs ≥ 2 elements");
    assert!(!table.is_empty(), "table must be non-empty");

    let m = crate::profile::timed("arg.ftree.mult", || crate::logup::multiplicities(w, table))?;
    let (t_pad, m_pad) = pad_table(table, &m);
    let n_t = t_pad.len().trailing_zeros() as usize;
    assert!(n_t >= 1, "table needs ≥ 2 entries");

    let pcs = LigeroPcs { queries: FTREE_QUERIES };
    let (w_prover, w_comm) =
        crate::profile::timed("arg.ftree.wcommit", || commit_col(&pcs, w, n_w));
    let (m_prover, m_comm) =
        crate::profile::timed("arg.ftree.mcommit", || commit_col(&pcs, &m_pad, n_t));

    // FS: the public table and BOTH commitments bind before α is squeezed.
    transcript.absorb_field_elements(table);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &m_comm, transcript);
    let alpha = challenge_goldilocks2(transcript);

    let (wit, zeta_w, pw, qw, tab, zeta_t, pt, qt) = if gpu.is_spec() {
        ftree_gkr_spec(
            LeafBase::Base(w),
            LeafBase::Base(&t_pad),
            &m_pad,
            alpha,
            transcript,
            gpu,
        )?
    } else {
        let (mut tree_w, mut tree_t) = crate::profile::timed("arg.ftree.build", || {
            let p_w = vec![E::one(); w.len()];
            let q_w: Vec<E> = w.par_iter().map(|&wi| alpha - lift(wi)).collect();
            let p_t: Vec<E> = m_pad.iter().map(|&x| lift(x)).collect();
            let q_t: Vec<E> = t_pad.iter().map(|&tj| alpha - lift(tj)).collect();
            (build_tree(p_w, q_w), build_tree(p_t, q_t))
        });

        // Zero denominators: `Q = Π(α − ·)`, so this is exactly "α hit a value".
        // Refuse: never panic, never emit a proof the verifier would have to
        // trust.
        if tree_w[0].1[0].is_zero() || tree_t[0].1[0].is_zero() {
            return None;
        }

        let (wit, zeta_w, pw, qw) = gkr_side(true, || prove_side(&mut tree_w, transcript, gpu));
        let (tab, zeta_t, pt, qt) = gkr_side(false, || prove_side(&mut tree_t, transcript, gpu));
        (wit, zeta_w, pw, qw, tab, zeta_t, pt, qt)
    };

    let ((w_at, w_at_proof), (m_at, m_at_proof)) = crate::profile::timed("arg.ftree.open", || {
        (pcs.open_ext(&w_prover, &zeta_w, transcript), pcs.open_ext(&m_prover, &zeta_t, transcript))
    });

    debug_assert_eq!(pw, E::one(), "witness numerator MLE is all-ones");
    debug_assert_eq!(qw, alpha - w_at, "witness denominator must be α − w(ζ)");
    debug_assert_eq!(pt, m_at, "table numerator must be the multiplicity column");
    debug_assert_eq!(qt, alpha - eval_base_at_ext(&t_pad, &zeta_t), "table denominator");
    debug_assert_eq!(
        wit.root_p * tab.root_q,
        tab.root_p * wit.root_q,
        "the two root fractions must be equal"
    );

    Some(FTreeLookupProof { w_comm, m_comm, wit, tab, w_at, w_at_proof, m_at, m_at_proof })
}

// ---------------------------------------------------------------------------
// THE VIRTUAL-WITNESS ARM: the seam the reveal-elimination families wire through
// ---------------------------------------------------------------------------

/// Pad a GF(p²) `(table, m)` to a power-of-two length. [`pad_table`]'s twin,
/// same rule and same reason: padding entries carry multiplicity **0**, so they
/// contribute nothing while keeping the denominator nonzero, and the filler is
/// the first table entry so a table that legitimately contains 0 needs no
/// special case.
pub fn pad_table_ext(table: &[E], m: &[u64]) -> (Vec<E>, Vec<B>) {
    debug_assert_eq!(table.len(), m.len());
    let padded = table.len().next_power_of_two();
    let filler = table[0];
    let mut t = Vec::with_capacity(padded);
    let mut mm = Vec::with_capacity(padded);
    t.extend_from_slice(table);
    mm.extend(m.iter().map(|&x| B::from(x)));
    t.resize(padded, filler);
    mm.resize(padded, B::zero());
    (t, mm)
}

pub fn prove_ftree_virtual(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    // **DOES THE MULTIPLICITY COLUMN HIDE?** The caller's family evaluates
    // [`zkml_reduction::logup_ftree_verify::multiplicity_hides`]; the verifier
    // re-derives the same bit from the statement and REBUILDS the commitment at
    // that width, so a disagreement is a refusal and not a silent open column.
    hide_m: bool,
) -> Option<(FTreeVirtualProof, Vec<E>)> {
    prove_ftree_virtual_arm(w, table, pcs, transcript, FTreeGpu::from_env(), hide_m)
}

/// [`prove_ftree_virtual`] with the layer arm chosen explicitly rather than from
/// the environment: the gates compare arms with it, because env vars are
/// process-global and this suite runs in parallel.
pub fn prove_ftree_virtual_arm(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
    hide_m: bool,
) -> Option<(FTreeVirtualProof, Vec<E>)> {
    let (proof, zeta_w, ()) = prove_ftree_virtual_with(
        w,
        table,
        pcs,
        transcript,
        gpu,
        hide_m,
        absorb_e,
        |_zeta_t, _t| (),
    )?;
    Some((proof, zeta_w))
}

/// [`prove_ftree_virtual_arm`] with the TABLE SIDE abstracted: the prover twin
/// of [`zkml_reduction::logup_ftree_verify::verify_ftree_virtual_with`], and the
/// seam a **committed** table needs. Read that function's doc for the contract;
/// this one only has to run the same two hooks at the same two points.
///
/// `table_open` is whatever the verifier's `table_at` will consume: a
/// `LigeroProofExt` on the committed arm, `()` on the public one: and it is
/// returned to the caller rather than stored on `FTreeVirtualProof`, because the
/// tree's proof type is shared with the public arm and owes it nothing.
pub fn prove_ftree_virtual_with<O>(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    gpu: FTreeGpu,

    hide_m: bool,
    absorb_table: impl FnOnce(&mut Transcript, &[E]),
    table_open: impl FnOnce(&[E], &mut Transcript) -> O,
) -> Option<(FTreeVirtualProof, Vec<E>, O)> {
    prove_ftree_virtual_at(w, table, pcs, transcript, gpu, hide_m, None, absorb_table, table_open)
}

/// [`prove_ftree_virtual_with`] with the version-4 private route of E-18 (6): with `v4_slot`
/// (the oracle-6 slot of `m`, staged before BR14) `m` gets no commitment, no root absorb and no
/// opening; `m(zeta')` becomes 1 single claim on that slot and the wire fields are the stand-ins.
#[allow(clippy::too_many_arguments)]
pub fn prove_ftree_virtual_at<O>(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
    hide_m: bool,
    v4_slot: Option<&str>,
    absorb_table: impl FnOnce(&mut Transcript, &[E]),
    table_open: impl FnOnce(&[E], &mut Transcript) -> O,
) -> Option<(FTreeVirtualProof, Vec<E>, O)> {
    let n_w = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n_w, w.len(), "witness length must be a power of two");
    assert!(n_w >= 1, "witness needs ≥ 2 elements");
    assert!(!table.is_empty(), "table must be non-empty");

    // Y9: version 4 private stages the slot's multiplicities before BR14; the
    // lookup proves that same column (built once, not again here).
    let staged = match v4_slot {
        Some(name) if zkml_reduction::skel::private_v4() => Some(
            crate::v4_route::take_mult(name)
                .unwrap_or_else(|| panic!("STAGED: private version 4 reached the {name} lookup with no staged multiplicities")),
        ),
        _ => None,
    };
    let (t_pad, m_pad) = match staged {
        Some(m_pad) => {
            let padded = table.len().next_power_of_two();
            assert_eq!(m_pad.len(), padded, "STAGED: staged multiplicities are not the padded table length");
            let mut t_pad = table.to_vec();
            t_pad.resize(padded, table[0]);
            (t_pad, m_pad)
        }
        None => {
            let m = crate::profile::timed("arg.ftree.mult", || {
                match crate::gpu1to1_hook!(
                    A2c,
                    "H7:a2c.mult",
                    crate::gpu1to1::a2c::hook_multiplicities_ext(w, table)
                ) {
                    Some(r) => r,
                    None => zkml_reduction::committed_cast_logup::multiplicities_ext(w, table),
                }
            })?;
            pad_table_ext(table, &m)
        }
    };
    let n_t = t_pad.len().trailing_zeros() as usize;
    assert!(n_t >= 1, "table needs ≥ 2 entries");

    let committed = match v4_slot {
        None => Some(crate::profile::timed("arg.ftree.mcommit", || commit_col_hiding(pcs, &m_pad, n_t, hide_m))),
        Some(_) => None,
    };

    // FS: the table (whatever the caller says binds it) and the multiplicity
    // commitment bind before α (version 4 private: BR14 bound `m`, no root here).
    absorb_table(transcript, table);
    if let Some((_, m_comm)) = &committed {
        pcs.absorb_commitment_root(m_comm, transcript);
    }
    let alpha = challenge_goldilocks2(transcript);

    let (wit, zeta_w, pw, qw, tab, zeta_t, pt, qt) = if gpu.is_spec() {
        ftree_gkr_spec(
            LeafBase::Ext(w),
            LeafBase::Ext(&t_pad),
            &m_pad,
            alpha,
            transcript,
            gpu,
        )?
    } else {
        let (mut tree_w, mut tree_t) = crate::profile::timed("arg.ftree.build", || {
            let p_w = vec![E::one(); w.len()];
            let q_w: Vec<E> = w.par_iter().map(|&wi| alpha - wi).collect();
            let p_t: Vec<E> = m_pad.iter().map(|&x| lift(x)).collect();
            let q_t: Vec<E> = t_pad.iter().map(|&tj| alpha - tj).collect();
            (build_tree(p_w, q_w), build_tree(p_t, q_t))
        });
        if tree_w[0].1[0].is_zero() || tree_t[0].1[0].is_zero() {
            return None;
        }
        let (wit, zw, pw, qw) = gkr_side(true, || prove_side(&mut tree_w, transcript, gpu));
        let (tab, zt, pt, qt) = gkr_side(false, || prove_side(&mut tree_t, transcript, gpu));
        (wit, zw, pw, qw, tab, zt, pt, qt)
    };

    let (m_comm, m_at, m_at_proof) = match (committed, v4_slot) {
        (Some((m_prover, m_comm)), _) => {
            let (m_at, pf) = crate::profile::timed("arg.ftree.open", || pcs.open_ext(&m_prover, &zeta_t, transcript));
            (m_comm, m_at, pf)
        }
        (None, Some(slot)) => {
            crate::v4_route::claim6(slot, &zeta_t, pt);
            (crate::v4_route::c2_zero_commitment(hide_m), pt, LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        (None, None) => unreachable!("the multiplicity column is committed unless it is routed"),
    };
    // The committed-table arm's opening, at the verifier's `table_at` position.
    let table_out = table_open(&zeta_t, transcript);

    debug_assert_eq!(pw, E::one(), "witness numerator MLE is all-ones");
    debug_assert_eq!(qw, alpha - eval_ext_mle(w, &zeta_w), "witness denominator must be α − w(ζ)");
    debug_assert_eq!(pt, m_at, "table numerator must be the multiplicity column");
    debug_assert_eq!(qt, alpha - eval_ext_mle(&t_pad, &zeta_t), "table denominator");
    debug_assert!(
        zkml_reduction::committed_cast_logup::forging()
            || wit.root_p * tab.root_q == tab.root_p * wit.root_q,
        "the two root fractions must be equal"
    );

    Some((FTreeVirtualProof { m_comm, wit, tab, m_at, m_at_proof }, zeta_w, table_out))
}

/// Verify a [`FTreeLookupProof`] against the public `table`. `n_w` is log2 of
/// the witness length.
pub fn verify_ftree_lookup(
    table: &[B],
    n_w: usize,
    transcript: &mut Transcript,
    proof: &FTreeLookupProof,
) -> bool {
    verify_ftree_lookup_inner(table, n_w, transcript, proof, &FTreeGates::ALL)
}

#[derive(Clone, Copy, Debug)]
pub struct FTreeGates {
    /// `Q_w ≠ 0` and `Q_t ≠ 0`: every leaf denominator is nonzero.
    pub nonzero_denominator: bool,
    /// `P_w·Q_t == P_t·Q_w`: the two root fractions are equal.
    pub root_equality: bool,
    /// Per-layer: the sum-check's reduced value equals the GKR layer relation
    /// at the four finals (this is inside [`verify_side`] and is not switchable
    /// here; see `layer_tie` below).
    pub layer_tie: bool,
    /// `q_n(ζ) == α − w(ζ)` against the opened witness commitment.
    pub witness_leaf_tie: bool,
    /// `p_n(ζ') == m(ζ')` against the opened multiplicity commitment.
    pub table_leaf_tie: bool,
    /// `q_n(ζ') == α − t(ζ')` against the verifier's own table MLE.
    pub table_denominator_tie: bool,
    /// `p_n(ζ) == 1` on the witness side.
    pub witness_numerator_tie: bool,
    /// The Ligero openings actually verify.
    pub pcs_openings: bool,
}

impl FTreeGates {
    pub const ALL: Self = Self {
        nonzero_denominator: true,
        root_equality: true,
        layer_tie: true,
        witness_leaf_tie: true,
        table_leaf_tie: true,
        table_denominator_tie: true,
        witness_numerator_tie: true,
        pcs_openings: true,
    };
}

/// `verify_ftree_lookup` with individually disableable gates. **Test-only in
/// spirit**: the production entry point above hard-wires [`FTreeGates::ALL`],
/// so no caller can weaken it.
pub fn verify_ftree_lookup_inner(
    table: &[B],
    n_w: usize,
    transcript: &mut Transcript,
    proof: &FTreeLookupProof,
    gates: &FTreeGates,
) -> bool {
    if table.is_empty() {
        return false;
    }
    let padded = table.len().next_power_of_two();
    let n_t = padded.trailing_zeros() as usize;
    if n_t < 1 || n_w < 1 {
        return false;
    }

    let pcs = LigeroPcs { queries: FTREE_QUERIES };
    transcript.absorb_field_elements(table);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.m_comm, transcript);
    let alpha = challenge_goldilocks2(transcript);

    if gates.nonzero_denominator && (proof.wit.root_q.is_zero() || proof.tab.root_q.is_zero()) {
        return false;
    }

    let (zeta_w, pw, qw) = match verify_side_gated(n_w, &proof.wit, transcript, gates.layer_tie) {
        Some(x) => x,
        None => return false,
    };
    let (zeta_t, pt, qt) = match verify_side_gated(n_t, &proof.tab, transcript, gates.layer_tie) {
        Some(x) => x,
        None => return false,
    };

    let w_ok = pcs.verify_ext(&proof.w_comm, &zeta_w, proof.w_at, &proof.w_at_proof, n_w, transcript);
    let m_ok = pcs.verify_ext(&proof.m_comm, &zeta_t, proof.m_at, &proof.m_at_proof, n_t, transcript);
    if gates.pcs_openings && (!w_ok || !m_ok) {
        return false;
    }

    // Leaf ties. The witness table's filler must match the prover's padding
    // rule exactly: the verifier RE-DERIVES it rather than being handed it.
    if gates.witness_numerator_tie && pw != E::one() {
        return false;
    }
    if gates.witness_leaf_tie && qw != alpha - proof.w_at {
        return false;
    }
    if gates.table_leaf_tie && pt != proof.m_at {
        return false;
    }
    if gates.table_denominator_tie {
        let mut t_pad = Vec::with_capacity(padded);
        t_pad.extend_from_slice(table);
        t_pad.resize(padded, table[0]);
        if qt != alpha - eval_base_at_ext(&t_pad, &zeta_t) {
            return false;
        }
    }

    // The identity itself.
    if gates.root_equality && proof.wit.root_p * proof.tab.root_q != proof.tab.root_p * proof.wit.root_q
    {
        return false;
    }
    true
}

/// [`verify_side`] with the per-layer relation check switchable, for the gate
/// mutation tests. `tie = true` is the only shape the production path uses.
fn verify_side_gated(
    n: usize,
    side: &FTreeSideProof,
    transcript: &mut Transcript,
    tie: bool,
) -> Option<(Vec<E>, E, E)> {
    if tie {
        return verify_side(n, side, transcript);
    }
    if side.layers.len() != n {
        return None;
    }
    absorb_e(transcript, &[side.root_p, side.root_q]);
    let mut z: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (side.root_p, side.root_q);
    for (k, lp) in side.layers.iter().enumerate() {
        let lam = challenge_goldilocks2(transcript);
        let (y, _reduced) = verify3_ext(claim_p + lam * claim_q, k, &lp.sc, transcript)?;
        absorb_e(transcript, &[lp.a0, lp.b0, lp.a1, lp.b1]);
        let r = challenge_goldilocks2(transcript);
        claim_p = lp.a0 + r * (lp.a1 - lp.a0);
        claim_q = lp.b0 + r * (lp.b1 - lp.b0);
        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend_from_slice(&y);
        z = z_next;
    }
    Some((z, claim_p, claim_q))
}

// ---------------------------------------------------------------------------
// THE VIRTUAL-WITNESS SEAM: its own gates.
//
// `committed_requant`'s gates exercise this end to end, but the seam is what the
// cast and `wide_exp` families will wire through next and a seam nobody has
// watched refuse anything is not a seam. These three are deliberately at the
// PRIMITIVE, over a table with no requant in it.
// ---------------------------------------------------------------------------
