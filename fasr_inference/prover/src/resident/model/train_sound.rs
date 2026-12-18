use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline, WeightSite};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve,
    LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs,
};
use crate::lookup::Table;
use crate::matmul::{EvalClaim, Matrix};
use crate::resident::attn::backward_sound as attn_bwd;
use crate::resident::attn::block::{AttnBwdSaved, AttnDims, HeadW, KvW};
use crate::resident::embed_scatter_sound as embed;
use crate::resident::model::faithful_inference::{InferenceDims, LayerCapture, LayerWeights};
use crate::resident::head::backward_sound as head;
use crate::resident::mlp::sound as mlp;
use crate::resident::reduce as reduce;
use crate::rope::RopeConfig;
// RE-EXPORTED: a caller building a `TrainStepSetup` or a `TrainStepPublic` needs
// both, and the split between the two: what is published and what is handed to
// the verifier out of band: is the point of the statement change.
pub use crate::shard_bind::{TokenCommitment, TokenOpening};
use crate::stark::attn::backward_ext::{
    prove_attn_softmax_forward_close_ext, verify_attn_softmax_forward_close_ext,
    AttnSoftmaxFwdCloseProofExt, AttnSoftmaxFwdCloseWitness,
};
use crate::stark::attn::faithful_ext::ATTN_P_FRAC;
use crate::stark::model::backward_ext::ModelEmbedScatterProofExt;
use crate::stark::train::ext::SgdUpdateProofExt;
use crate::stark::norm::RmsNormParams;
use crate::transcript::Transcript;
use crate::wide::{fixed_point_to_field, pow2};
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// A public table spec: the function the verifier holds a prover-supplied lookup
/// table to. Re-exported shape of [`crate::stark::attn::ext::TableSpec`].
pub type Spec<'a> = &'a dyn Fn(B) -> B;

// ---------------------------------------------------------------------------
// Masters: the ONLY committed weight objects of a step (§4.1: commit-nothing on
// the fp8 shadows, which are discharged by the fused ties).
// ---------------------------------------------------------------------------

pub struct Master<'a> {

    pub fp8: &'a [Fp8],
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
}

impl Master<'_> {
    /// The fp32 master: wide field values, exact dyadics at `master_frac`.
    ///
    /// This is the buffer that was COMMITTED, borrowed out of the Ligero prover
    /// state that owns it. Identical bytes to the old `Master.wide` field: the
    /// same allocation, in fact, since `master_from_shadow` hands it over.
    pub fn wide(&self) -> &[B] {
        self.prover.msg()
    }
}

/// Build a master from a shadow: `master = shadow + one ulp at master_frac`.
///
/// Deliberately NOT fp8-representable, so "the returned claim is the TRUE MASTER
/// MLE" is a real assertion and not a tautology about the shadow: while
/// `round_fp8(master)` is still exactly the shadow (asserted), so the forward and
/// backward numerics are byte-identical to the inference path. Copied from T11's
/// `owned_w` so the four units' fixtures agree.
pub fn master_from_shadow<'a>(
    pcs: &LigeroPcs,
    fp8: &'a [Fp8],
    master_frac: u32,
    n_vars: usize,
) -> Master<'a> {
    assert_eq!(fp8.len(), 1usize << n_vars, "master shape");

    let wide = crate::profile::timed("hst.master_shadow", || {
        use rayon::prelude::*;

        let field: Vec<B> = crate::profile::timed("sub.commit.shadow.to_field", || {
            fp8.par_iter().map(|q| q.to_field::<B>()).collect()
        });
        let tiny = fixed_point_to_field::<B>(false, 1, master_frac);
        let wide: Vec<B> = crate::profile::timed("sub.commit.shadow.add_ulp", || {
            field.par_iter().map(|&v| v + tiny).collect()
        });
        let round_trip = crate::profile::timed("sub.commit.shadow.cast_values", || {
            crate::cast::cast_values::<B, Fp8>(&wide, master_frac)
        });
        crate::profile::timed("sub.commit.shadow.asserts", || {
            assert_eq!(
                round_trip, fp8,
                "the fp8 shadow must be the ROUNDED master, or the tie proves the wrong thing"
            );
            assert_ne!(wide, field, "master ≠ shadow, or the master MLE claim is vacuous");
        });
        wide
    });
    // HANDED OVER, not lent: the Ligero prover state adopts `wide`'s allocation
    // and `Master::wide()` reads it back out. `commit(pcs, &wide, ..)` would copy
    // it (`sub.commit.msgcopy`) and leave two live copies of every master weight
    // for the rest of the step.
    let (prover, c) = MultilinearPcs::<B>::commit_owned(pcs, wide, n_vars);
    crate::profile::timed("sub.commit.master_struct", || Master { fp8, prover, c })
}

pub fn master_shadow(wide: &[B], master_frac: u32) -> Result<Vec<Fp8>, usize> {
    let p2 = crate::wide::pow2::<B>(master_frac as i32);
    if let Some(i) = (0..wide.len()).find(|&i| {
        crate::wide::decompose_exact_dyadic_at(wide[i], p2, crate::scale::MANTISSA_BITS).is_none()
    }) {
        return Err(i);
    }
    // Every element decomposes, so `cast_values` cannot hit its panic: and
    // going through it rather than re-implementing the quantizer is what keeps
    // the shadow bit-identical to every other cast in the tree.
    Ok(crate::cast::cast_values::<B, Fp8>(wide, master_frac))
}

/// Commit a wide master and pair it with the shadow [`master_shadow`] derived
/// from it.
///
/// `fp8` is borrowed rather than owned because [`Master`] borrows it: see that
/// struct's `fp8` field for why it stopped owning a third copy of every weight.
/// The caller therefore keeps the shadow alive; in a chained run it has to
/// anyway, since the NEXT step's forward multiplies by it.
pub fn master_from_wide<'a>(
    pcs: &LigeroPcs,
    wide: Vec<B>,
    fp8: &'a [Fp8],
    n_vars: usize,
) -> Master<'a> {
    assert_eq!(wide.len(), 1usize << n_vars, "master shape");
    assert_eq!(fp8.len(), wide.len(), "the shadow must have one entry per master weight");
    let (prover, c) = MultilinearPcs::<B>::commit_owned(pcs, wide, n_vars);
    Master { fp8, prover, c }
}

#[allow(clippy::too_many_arguments)]
pub fn post_update_masters_wide(
    p: &mut GpuPipeline,
    dims: InferenceDims,
    lr: B,
    ids: &[usize],
    emb_master: &Master<'_>,
    layer_masters: &[LayerMasters<'_>],
    bwd: &[LayerBwd],
    hb: &HeadBwd,
) -> Vec<(Vec<B>, usize)> {
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let step = |w: &[B], g: &[B]| -> Vec<B> {
        assert_eq!(w.len(), g.len(), "W' shape");
        w.iter().zip(g).map(|(m, gr)| *m - lr * *gr).collect()
    };
    let grad_x0_dev = p.upload_base(&bwd[0].grad_x_h);
    let g_scatter_dev = embed::scatter_grad_emb(p, &grad_x0_dev, ids, ns, nm, nv);
    let g_scatter = p.materialize(&g_scatter_dev);
    let g_head = transpose_rowmajor(&hb.grad_w_unemb, dims.dm(), dims.vocab());
    let grad_emb: Vec<B> = g_scatter.iter().zip(&g_head).map(|(a, b)| *a + *b).collect();

    let mut bufs: Vec<(Vec<B>, usize)> = vec![(step(emb_master.wide(), &grad_emb), nv + nm)];
    for (l, lm) in layer_masters.iter().enumerate() {
        let lb = &bwd[l];
        for (m, g) in lm.wq.iter().zip(&lb.attn_out.grad_wq) {
            bufs.push((step(m.wide(), g), nm + nd));
        }
        for (m, g) in lm.wo.iter().zip(&lb.attn_out.grad_wo) {
            bufs.push((step(m.wide(), g), nd + nm));
        }
        for (m, g) in lm.wk.iter().zip(&lb.attn_out.grad_wk) {
            bufs.push((step(m.wide(), g), nm + nd));
        }
        for (m, g) in lm.wv.iter().zip(&lb.attn_out.grad_wv) {
            bufs.push((step(m.wide(), g), nm + nd));
        }
        for (m, g) in [
            (&lm.gate, &lb.mlp.grad_wgate),
            (&lm.up, &lb.mlp.grad_wup),
            (&lm.down, &lb.mlp.grad_wdown),
        ] {
            let gh = p.materialize(g);
            bufs.push((step(m.wide(), &gh), nm + nff));
        }
    }
    bufs
}

/// Every master of one layer.
pub struct LayerMasters<'a> {
    pub wq: Vec<Master<'a>>,
    pub wo: Vec<Master<'a>>,
    pub wk: Vec<Master<'a>>,
    pub wv: Vec<Master<'a>>,
    pub gate: Master<'a>,
    pub up: Master<'a>,
    pub down: Master<'a>,
}

/// The verifier's view of one layer's masters.
pub struct LayerMasterCommitments {
    pub wq: Vec<LigeroCommitment>,
    pub wo: Vec<LigeroCommitment>,
    pub wk: Vec<LigeroCommitment>,
    pub wv: Vec<LigeroCommitment>,
    pub gate: LigeroCommitment,
    pub up: LigeroCommitment,
    pub down: LigeroCommitment,
}

impl LayerMasters<'_> {
    pub fn commitments(&self) -> LayerMasterCommitments {
        LayerMasterCommitments {
            wq: self.wq.iter().map(|m| m.c.clone()).collect(),
            wo: self.wo.iter().map(|m| m.c.clone()).collect(),
            wk: self.wk.iter().map(|m| m.c.clone()).collect(),
            wv: self.wv.iter().map(|m| m.c.clone()).collect(),
            gate: self.gate.c.clone(),
            up: self.up.c.clone(),
            down: self.down.c.clone(),
        }
    }
}

/// Every commitment a step's transcript is seeded from, in the CANONICAL order
/// [`seed_transcript`] absorbs them.
pub struct TrainStepCommitments {
    /// The TIED embedding/unembedding master (`Vocab × dm`).
    pub emb: LigeroCommitment,
    /// The `x_final` activation anchor (`S × dm`).
    pub x_final: LigeroCommitment,
    /// The `x0` activation anchor (`S × dm`): where the FORWARD chain lands.
    /// `None` only when the chain is switched off ([`Joins::NO_CHAIN`]).
    ///
    /// It is an ANCHOR: on its own it binds the forward chain to a fixed input
    /// and says nothing about that input being `gather(E_fp8)` of the tied
    /// embedding master. What says that is [`Joins::embed_gather`], which reduces
    /// the chain's `x0` claim through the gather and carries the resulting
    /// `E_fp8` view into the tied master's fused tie. Both run under
    /// [`Joins::ALL`]; the anchor is not redundant (it pins WHICH input) and the
    /// gather is not optional (it pins WHOSE rows).
    pub x0: Option<LigeroCommitment>,
    pub layers: Vec<LayerMasterCommitments>,

    pub next: Option<Vec<LigeroCommitment>>,
}

/// Every master commitment of a step's statement, flattened in the ONE canonical
/// order the chain uses: the tied embedding, then each layer's
/// `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
///
/// This is the INPUT side. [`TrainStepCommitments::next`] is the OUTPUT side, in
/// the identical order, which is what makes [`chains`] a plain zip.
pub fn master_commitments_flat(c: &TrainStepCommitments) -> Vec<&LigeroCommitment> {
    let mut v = vec![&c.emb];
    for lc in &c.layers {
        v.extend(layer_master_commitments(lc));
    }
    v
}

/// The inverse of [`master_commitments_flat`]: split a flat master-commitment
/// list back into the tied embedding and the per-layer groups.
///
/// This is how a chain DRIVER turns step `t`'s [`TrainStepCommitments::next`]
/// into step `t+1`'s `emb` and `layers`: i.e. how the commitment gets REUSED
/// instead of remade. Returns `None` on a length that is not
/// `1 + L·(2·nq + 2·nkv + 3)`.
pub fn master_commitments_unflatten(
    dims: InferenceDims,
    flat: &[LigeroCommitment],
) -> Option<(LigeroCommitment, Vec<LayerMasterCommitments>)> {
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let per = 2 * nq + 2 * nkv + 3;
    if flat.len() != 1 + dims.n_layers * per {
        return None;
    }
    let take = |o: usize, n: usize| flat[o..o + n].to_vec();
    let layers = (0..dims.n_layers)
        .map(|l| {
            let o = 1 + l * per;
            LayerMasterCommitments {
                wq: take(o, nq),
                wo: take(o + nq, nq),
                wk: take(o + 2 * nq, nkv),
                wv: take(o + 2 * nq + nkv, nkv),
                gate: flat[o + 2 * nq + 2 * nkv].clone(),
                up: flat[o + 2 * nq + 2 * nkv + 1].clone(),
                down: flat[o + 2 * nq + 2 * nkv + 2].clone(),
            }
        })
        .collect();
    Some((flat[0].clone(), layers))
}

/// **THE CHAIN LINK.** Does `next` start from the weights `prev` says it
/// produced?
///
/// Root-for-root equality between `prev.next` (the post-update masters `prev`
/// committed and OPENED at the published `W'` points) and `next`'s own input
/// masters. Nothing else: this is a caller-side comparison of two statements, it
/// touches no transcript, and it costs one 32-byte memcmp per master.
///
/// What makes it mean anything is the OTHER half, which is in the argument:
/// `verify_train_step_sound` opens `prev.next` at the squeezed `W'` points and
/// checks the values are the published `W'`. Without that half this predicate
/// compares two prover-chosen roots and says nothing: the `DecodeModel::continues`
/// failure, one directory over. With it, `false` here means the two steps are not
/// consecutive.
///
/// Returns `false`: never panics: on an absent or wrong-length `prev.next`.
pub fn chains(prev: &TrainStepCommitments, next: &TrainStepCommitments) -> bool {
    let Some(out) = &prev.next else { return false };
    let inp = master_commitments_flat(next);
    out.len() == inp.len() && out.iter().zip(inp).all(|(a, b)| a.root == b.root)
}

/// Seed the step's ONE transcript from EVERY commitment, in a fixed canonical
/// order, before any challenge is squeezed (obligation 1).
pub fn seed_transcript(pcs: &LigeroPcs, c: &TrainStepCommitments, t: &mut Transcript) {
    MultilinearPcs::<B>::absorb_commitment(pcs, &c.emb, t);
    MultilinearPcs::<B>::absorb_commitment(pcs, &c.x_final, t);
    if let Some(x0) = &c.x0 {
        MultilinearPcs::<B>::absorb_commitment(pcs, x0, t);
    }
    for lc in &c.layers {
        for w in lc.wq.iter().chain(&lc.wo).chain(&lc.wk).chain(&lc.wv) {
            MultilinearPcs::<B>::absorb_commitment(pcs, w, t);
        }
        for w in [&lc.gate, &lc.up, &lc.down] {
            MultilinearPcs::<B>::absorb_commitment(pcs, w, t);
        }
    }
    // The OUTPUT masters, LAST and only when the chain is on. Last so that an
    // unchained step's transcript is byte-identical to the pre-chain protocol's
    // (no fingerprint in the tree rebaselines until a caller opts in); before the
    // first challenge because the `W'` points are squeezed from this seed, and a
    // prover who committed `W'` after seeing them could commit any polynomial
    // that merely AGREES with `W'` at those points.
    if let Some(next) = &c.next {
        for w in next {
            MultilinearPcs::<B>::absorb_commitment(pcs, w, t);
        }
    }
}

/// One squeezed `W'` point per master, in the canonical order (obligation 2).
pub struct WPrimePoints {
    /// The TIED master, in EMBEDDING layout `[dm ‖ Vocab]`.
    pub emb: Vec<E>,
    pub layers: Vec<LayerWPrimePoints>,
}

pub struct LayerWPrimePoints {
    pub wq: Vec<Vec<E>>,
    pub wo: Vec<Vec<E>>,
    pub wk: Vec<Vec<E>>,
    pub wv: Vec<Vec<E>>,
    pub gate: Vec<E>,
    pub up: Vec<E>,
    pub down: Vec<E>,
}

fn squeeze_point(t: &mut Transcript, n: usize) -> Vec<E> {
    (0..n).map(|_| challenge_goldilocks2(t)).collect()
}

/// Squeeze every post-update weight point from the seeded transcript. THE D1 FIX:
/// in T8/T11/T12/T13 (and in the host unit tests) these are caller-chosen
/// randoms; here they are Fiat–Shamir.
pub fn squeeze_wprime_points(dims: InferenceDims, t: &mut Transcript) -> WPrimePoints {
    let (ns_m, nd, nf, nv) =
        (dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let emb = squeeze_point(t, ns_m + nv);
    let layers = (0..dims.n_layers)
        .map(|_| LayerWPrimePoints {
            wq: (0..dims.n_q_heads).map(|_| squeeze_point(t, ns_m + nd)).collect(),
            wo: (0..dims.n_q_heads).map(|_| squeeze_point(t, nd + ns_m)).collect(),
            wk: (0..dims.n_kv_heads).map(|_| squeeze_point(t, ns_m + nd)).collect(),
            wv: (0..dims.n_kv_heads).map(|_| squeeze_point(t, ns_m + nd)).collect(),
            gate: squeeze_point(t, ns_m + nf),
            up: squeeze_point(t, ns_m + nf),
            down: squeeze_point(t, nf + ns_m),
        })
        .collect();
    WPrimePoints { emb, layers }
}

/// Swap the two halves of a claim point: the free transform for a transpose
/// (`Eᵀ(a‖b) = E(b‖a)` in row-major). Used by the tied fold and by the
/// `Kᵀ`-claim join of the softmax forward close.
pub fn transpose_point(point: &[E], n_low: usize) -> Vec<E> {
    let (lo, hi) = point.split_at(n_low);
    hi.iter().chain(lo).copied().collect()
}

pub fn row_rsqrt(x: &[B], rms: &RmsNormParams, rows: usize) -> Vec<B> {
    let cols = 1usize << rms.n_col;
    let ms_frac = 2 * rms.in_frac + rms.n_col as u32;
    let eps: B = fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(rms.n_col as i32));
    (0..rows)
        .map(|r| {
            let ss: B = x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps;
            // A clear failure here beats a modular wrap several frames down: the
            // per-row mean-square must survive as an INTEGER at `ms_frac`, i.e.
            // `Σ (x·2^in_frac)² + eps < p`. When it does not, the activation's
            // `in_frac` has run away (typically because a row-scale frac leaked
            // into an activation that is then re-normalized): a fixture/scale
            // problem, not an argument problem.
            assert!(
                matches!(crate::wide::decompose_exact_dyadic(s_field, ms_frac, 62), Some((false, _))),
                "row {r}: mean-square overflows its integer form at in_frac={} n_col={} \
                 (ms_frac={ms_frac}) — the activation's dyadic frac has run away",
                rms.in_frac,
                rms.n_col
            );
            let s_real = reduce::drmsnorm_s_real(s_field, ms_frac);
            let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            fixed_point_to_field::<B>(false, rm, rms.r_frac)
        })
        .collect()
}

/// The smallest dyadic frac at which every value of an activation is exact **with
/// a bounded magnitude**.
///
/// The bound is the whole point. `crate::wide::decompose_exact_dyadic(v, 0, 63)`
/// accepts `(p+1)/2`: the field image of `½`: as "the integer 4.6e18", so an
/// UNBOUNDED finest-frac scan ALIASES genuine fractions onto `in_frac = 0`. That
/// is harmless for a cast argument (which only needs *an* exact frac) but fatal
/// for an RMSNorm certificate: `sum_sq` is then read at the wrong scale and its
/// integer form wraps mod p. This scan caps magnitudes at 2^30, so
/// `Σ (x·2^f)²` over a row stays far inside the field for any realistic
/// `d_model`. The inference forward's twin
/// (`resident::model::faithful_inference::finest_dyadic_frac`) has since been bounded the
/// same way (`FINEST_FRAC_MAG_BITS = 32`); this one is kept because the RMSNorm
/// certificate wants the tighter magnitude, not because the forward still
/// aliases.
///
/// `in_frac` is a PUBLIC proof parameter: it only has to be a frac at which the
/// buffer really is an exact dyadic: so choosing it here rather than reusing the
/// forward's cast frac changes nothing the argument depends on.
pub fn activation_frac(vals: &[B]) -> u32 {
    const MAG_BITS: u32 = 30;
    for f in 0..=62u32 {
        if vals
            .iter()
            .all(|&v| crate::wide::decompose_exact_dyadic::<B>(v, f, MAG_BITS).is_some())
        {
            return f;
        }
    }
    // Diagnostic: report the loosest frac that IS exact and how big it gets, so a
    // fixture whose dynamic range has run away says which end blew up.
    for f in 0..=62u32 {
        let mags: Option<Vec<u64>> = vals
            .iter()
            .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, f, 62).map(|(_, m)| m))
            .collect();
        if let Some(m) = mags {
            panic!(
                "activation needs frac {f} and magnitude up to {} bits (> {MAG_BITS}) — dynamic range too wide; first values {:?}",
                64 - m.iter().max().copied().unwrap_or(0).leading_zeros(),
                &m[..8.min(m.len())]
            );
        }
    }
    panic!("activation is not a bounded dyadic at any frac <= 62 — the scale has run away");
}

fn rms_params(n_model_vars: usize, in_frac: u32, r_frac: u32, accuracy_bits: u32) -> RmsNormParams {
    RmsNormParams { n_col: n_model_vars, in_frac, r_frac, eps_magnitude: 1, accuracy_bits }
}

pub const TARGET_SCALE_BITS: u32 = crate::scale::ROW_SCALE_TARGET_BITS;

fn rms_site(
    x: &[B],
    n_model_vars: usize,
    rows: usize,
    accuracy_bits: u32,
    target_scale_bits: u32,
) -> (RmsNormParams, Vec<B>) {
    rms_site_at(x, n_model_vars, rows, accuracy_bits, target_scale_bits, 0, None)
}

pub fn rms_site_at(
    x: &[B],
    n_model_vars: usize,
    rows: usize,
    accuracy_bits: u32,
    target_scale_bits: u32,
    r_frac_delta: u32,
    in_frac: Option<u32>,
) -> (RmsNormParams, Vec<B>) {
    let in_frac = in_frac.unwrap_or_else(|| activation_frac(x));
    let cols = 1usize << n_model_vars;
    let ms_frac = 2 * in_frac + n_model_vars as u32;
    let eps: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(n_model_vars as i32));

    // Per-row mean-square, as the certificate reads it. `activation_frac` bounds
    // the magnitudes to 2^30, so `Σ m²` over a row is far inside the field and
    // this decomposition is the TRUE integer form, not a wrapped one.
    let per_row: Vec<(B, f64)> = (0..rows)
        .map(|r| {
            let ss: B = x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps;
            assert!(
                matches!(crate::wide::decompose_exact_dyadic(s_field, ms_frac, 62), Some((false, m)) if m > 0),
                "row {r}: mean-square is not a positive integer at in_frac={in_frac} \
                 n_col={n_model_vars} (ms_frac={ms_frac}) — the activation's dyadic frac has run away",
            );
            (s_field, reduce::drmsnorm_s_real(s_field, ms_frac))
        })
        .collect();

    let rms: Vec<f64> = per_row.iter().map(|&(_, s)| s.sqrt()).collect();
    let k_want = crate::scale::row_scale_frac(&rms, target_scale_bits)
        .map_or(0, |f| f.get());
    let order = (0..=k_want).rev().chain(k_want + 1..=k_want + 24);
    for k in order {
        if 2 * k + ms_frac >= 127 {
            continue;
        }
        let ok = per_row.iter().all(|&(s_field, s_real)| {
            // NON-panicking probe: this is a search, so a candidate `k` that the
            // verifier rejects must come back as `false`, not as the
            // `prove_rsqrt_approx` liveness panic.
            let rm = crate::reduce::rsqrt_magnitude(s_real, k);
            rm >= 1
                && crate::reduce::check_rsqrt_approx(
                    s_field, rm, k, ms_frac, accuracy_bits,
                    rms_params(n_model_vars, in_frac, k, accuracy_bits).s_mag_bits::<B>(),
                )
        });
        if ok {
            let rms = rms_params(n_model_vars, in_frac, k + r_frac_delta, accuracy_bits);
            let rf = row_rsqrt(x, &rms, rows);
            return (rms, rf);
        }
    }
    panic!(
        "no r_frac in 0..={} makes the rsqrt certificate accept this RMSNorm site \
         (in_frac={in_frac}, ms_frac={ms_frac}, accuracy_bits={accuracy_bits}, \
          row mean-squares {:?}) — no scale keeps r ≥ 1 while `r²s−1` stays inside \
          the 2^-accuracy_bits band (the residual's own u64 wall is gone; this is \
          now an accuracy failure, so suspect `accuracy_bits` or the activation)",
        k_want + 24,
        per_row.iter().map(|&(_, s)| s).collect::<Vec<_>>(),
    );
}

// ---------------------------------------------------------------------------
// Inputs.
// ---------------------------------------------------------------------------

/// One layer's fp8 weights (the shadows the forward multiplies by) plus its
/// public SiLU table. Row scales are NOT here: they are derived from the
/// activations by [`derive_row_scales`].
#[derive(Clone)]
pub struct LayerFp8 {
    pub wq: Vec<Vec<Fp8>>,
    pub wo: Vec<Vec<Fp8>>,
    pub wk: Vec<Vec<Fp8>>,
    pub wv: Vec<Vec<Fp8>>,
    pub wgate: Vec<Fp8>,
    pub wup: Vec<Fp8>,
    pub wdown: Vec<Fp8>,
    pub silu_table: Vec<B>,
}

/// Everything a proven optimizer step is about.
pub struct TrainStepSetup<'a> {
    pub dims: InferenceDims,
    /// The embedded input (`S × dm`), an exact dyadic at `x0_frac`.
    pub x0: &'a [B],
    pub x0_frac: u32,

    pub step: u64,
    /// The target token ids driving both the CE loss and the embedding scatter
    /// (len `S`), plus the blinding salt of their published commitment.
    ///
    /// The PROVER holds the plaintext; the STATEMENT
    /// ([`TrainStepPublic::tokens`]) holds only
    /// [`TokenOpening::commitment`] of it.
    pub tokens: TokenOpening<'a>,
    pub layers: &'a [LayerFp8],
    /// The TIED embedding/unembedding fp8 shadow, `Vocab × dm` (row-major). The
    /// unembedding is its transpose.
    pub emb_fp8: &'a [Fp8],
    pub rope_cfg: &'a RopeConfig,
    pub lr: B,
    pub master_frac: u32,
    pub softmax_frac: u32,
    /// The rsqrt certificate's relative-accuracy target. See [`rms_site`]: the
    /// row-scale frac is forced to 0, so this is O(1)-accurate by construction.
    pub accuracy_bits: u32,

    pub row_scale_bits: u32,
}

// ---------------------------------------------------------------------------
// The per-layer forward capture + row scales (the forward that gets proven is the
// forward that ships).
// ---------------------------------------------------------------------------

pub struct ForwardCapture {
    pub caps: Vec<LayerCapture>,
    pub attn_r: Vec<Vec<B>>,
    pub mlp_rf: Vec<Vec<B>>,
    pub attn_rms: Vec<RmsNormParams>,
    pub mlp_rms: Vec<RmsNormParams>,
    pub head_rms: RmsNormParams,
    pub head_rf: Vec<B>,
    pub x_final: Vec<B>,
    pub nf: Vec<B>,
    pub logits: Vec<B>,
}

pub fn derive_row_scales(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
) -> ForwardCapture {
    derive_row_scales_with_edge(p, setup, false)
}

pub fn derive_row_scales_with_edge(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    input_edge: bool,
) -> ForwardCapture {
    derive_row_scales_forged(p, setup, input_edge, 0)
}

pub fn derive_row_scales_forged(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    input_edge: bool,
    r_frac_delta: u32,
) -> ForwardCapture {
    let dims = setup.dims;
    let (s, dm) = (dims.s(), dims.dm());
    let (nm, acc) = (dims.n_model_vars, setup.accuracy_bits);
    let rsb = setup.row_scale_bits;
    let ones = vec![B::from(1u64); s];

    p.invalidate_weights();
    let mut cur = setup.x0.to_vec();
    let mut frac = setup.x0_frac;
    // LAYER 0's attention RMSNorm is the one row the verifier cannot derive off a
    // reveal: there is no cast reveal for `x0`, so `validate_train_exponents`
    // derives its `in_frac` from the STATEMENT's `x0_frac`. That is the same
    // number as `rms_site`'s `activation_frac(x0)` exactly when `x0_frac` is
    // x0's REALIZED frac: i.e. tight. It is not enough for `x0` to merely BE a
    // dyadic at `x0_frac`; every frac above the realized one has that property,
    // and every one of them costs `2·(x0_frac − realized)` bits of the layer-0
    // mean-square's headroom in the direction of the wrap `RmsNormParams`'
    // equality exists to refuse. Every caller already computes it as
    // `scale::leaf_frac(&x0)`. Assert it here, with the numbers, rather than
    // ship a step whose layer-0 RMSNorm the verifier declines.
    assert_eq!(
        activation_frac(setup.x0),
        setup.x0_frac,
        "x0_frac must be x0's REALIZED frac (`scale::leaf_frac(&x0)`), not merely A frac at \
         which x0 is an exact dyadic — the verifier derives layer 0's attention RMSNorm \
         in_frac from it by EQUALITY"
    );
    let (mut caps, mut attn_r, mut mlp_rf) = (Vec::new(), Vec::new(), Vec::new());
    let (mut attn_rms, mut mlp_rms) = (Vec::new(), Vec::new());

    for (l_idx, lf) in setup.layers.iter().enumerate() {
        // THE WEIGHT REGISTRY's model-layer base. `run_one_layer` re-enters the
        // shared forward with a ONE-ELEMENT slice, TWICE per layer (a probe and
        // the definitive run), so the loop index inside it is 0 for every layer.
        // Without this the registry would key layer 7's weights as layer 0's and
        // serve them accordingly: the silent wrong-model failure, not a slow
        // one. The debug fingerprint check in `upload_weight` is the gate.
        p.set_weight_site_layer(l_idx);
        let (a_rms, a_r) = rms_site_at(&cur, nm, s, acc, rsb, r_frac_delta, None);

        debug_assert!(
            crate::scale::leaf_frac(&a_r).is_some_and(|f| f.get() <= a_rms.r_frac),
            "the row scale must be a class-1 dyadic leaf whose exponent the certificate's \
             declared r_frac bounds (the two differ when prove_rsqrt_approx returns an even \
             magnitude — same real number, reduced exponent)"
        );
        // Probe: learn `xc` (independent of mlp_rf), then the true scale.
        let probe = run_one_layer(p, &cur, frac, lf, &a_r, &ones, setup.rope_cfg, dims, input_edge);
        let xc_h = p.materialize(&probe.0.mlp.xc);
        let (m_rms, m_rf) = rms_site_at(&xc_h, nm, s, acc, rsb, r_frac_delta, None);
        // The definitive run.
        let (cap, out, out_frac) =
            run_one_layer(p, &cur, frac, lf, &a_r, &m_rf, setup.rope_cfg, dims, input_edge);
        debug_assert_eq!(p.materialize(&cap.mlp.xc), xc_h, "the probe must not move x2");
        cur = p.materialize(&out);
        frac = out_frac;
        caps.push(cap);
        attn_r.push(a_r);
        mlp_rf.push(m_rf);
        attn_rms.push(a_rms);
        mlp_rms.push(m_rms);
    }
    p.set_weight_site_layer(0);

    // ---- the head: rmsnorm(x_final) then the tied unembedding matmul ----
    let (head_rms, head_rf) = rms_site_at(&cur, nm, s, acc, rsb, r_frac_delta, None);
    let x_final = cur;
    let nf: Vec<B> = (0..s * dm).map(|i| x_final[i] * head_rf[i / dm]).collect();
    let unemb = unembed_field(setup.emb_fp8, dims);
    let voc = dims.vocab();

    let logits = crate::profile::timed("hst.head.logits", || head_matmul(&nf, &unemb, s, dm, voc));
    ForwardCapture {
        caps, attn_r, mlp_rf, attn_rms, mlp_rms, head_rms, head_rf, x_final, nf, logits,
    }
}

fn head_matmul(nf: &[B], unemb: &[B], s: usize, dm: usize, voc: usize) -> Vec<B> {
    use rayon::prelude::*;
    debug_assert_eq!(nf.len(), s * dm);
    debug_assert_eq!(unemb.len(), dm * voc);
    let mut out = vec![B::from(0u64); s * voc];
    // One task per output ROW. `s` is the sequence length (32 at the reference
    // config), so this is 32-way: enough for the 16–28 vCPU boxes this runs
    // on, and each task streams `unemb` sequentially, which is the actual win.
    out.par_chunks_mut(voc).enumerate().for_each(|(i, row)| {
        for k in 0..dm {
            let a = nf[i * dm + k];
            let src = &unemb[k * voc..(k + 1) * voc];
            for (o, &w) in row.iter_mut().zip(src) {
                *o += a * w;
            }
        }
    });
    out
}

pub fn unembed_field(emb_fp8: &[Fp8], dims: InferenceDims) -> Vec<B> {
    use rayon::prelude::*;
    let (dm, voc) = (dims.dm(), dims.vocab());
    assert_eq!(emb_fp8.len(), voc * dm, "tied embedding shape (Vocab × dm)");
    let _g = crate::profile::scope("hst.unembed_field");
    // 64 x 64 tiles: a tile's source rows and destination rows both stay
    // resident while it is copied, so each cache line is used 64 times instead
    // of once.
    const TILE: usize = 64;
    let mut out = vec![B::from(0u64); dm * voc];
    out.par_chunks_mut(voc * TILE.min(dm)).enumerate().for_each(|(cb, band)| {
        let c0 = cb * TILE.min(dm);
        let rows = band.len() / voc;
        for v0 in (0..voc).step_by(TILE) {
            let v1 = (v0 + TILE).min(voc);
            for r in 0..rows {
                let c = c0 + r;
                let dst = &mut band[r * voc..r * voc + voc];
                for v in v0..v1 {
                    dst[v] = emb_fp8[v * dm + c].to_field::<B>();
                }
            }
        }
    });
    out
}

type OneLayer = (LayerCapture, DeviceResident<B>, u32);

fn run_one_layer(
    p: &mut GpuPipeline,
    x: &[B],
    frac: u32,
    lf: &LayerFp8,
    attn_r: &[B],
    mlp_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    input_edge: bool,
) -> OneLayer {
    let lw = LayerWeights {
        heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &lf.wq[h], wo: &lf.wo[h] }).collect(),
        kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &lf.wk[g], wv: &lf.wv[g] }).collect(),
        wgate: &lf.wgate,
        wup: &lf.wup,
        wdown: &lf.wdown,
        silu_table: &lf.silu_table,
        attn_r,
        mlp_rf,
        scales: crate::scale::WeightScales::NONE,
    };
    let mut caps = Vec::with_capacity(1);
    let mut d2h = 0usize;
    let (out, out_frac) = crate::resident::model::faithful_inference::run_forward_layers(
        p,
        x,
        frac,
        std::slice::from_ref(&lw),
        rope_cfg,
        dims,
        &mut d2h,

        input_edge,
        Some(&mut caps),
        None,
        None,
    );
    (caps.pop().expect("one layer capture"), out, out_frac)
}

// ---------------------------------------------------------------------------
// The normalized softmax weights `P`: the backward's parameterization, which the
// forward does not carry (obligation 8).
// ---------------------------------------------------------------------------

fn field_to_i128(v: B) -> i128 {
    match crate::wide::decompose_exact_dyadic(v, 0, 100) {
        Some((false, m)) => m as i128,
        Some((true, m)) => -(m as i128),
        None => panic!("softmax exp numerator is not a bounded integer"),
    }
}

pub fn normalized_p(exp: &[B], denom: &[u128], s: usize) -> Vec<B> {
    assert_eq!(exp.len(), s * s, "exp shape (S×S)");
    assert_eq!(denom.len(), s, "one Σexp per row");
    let inv = pow2::<B>(-(ATTN_P_FRAC as i32));
    let mut out = vec![B::from(0u64); s * s];
    for i in 0..s {
        let d = denom[i] as i128;
        for j in 0..s {
            let q = crate::stark::requant_ext::round_div_i128(field_to_i128(exp[i * s + j]) << ATTN_P_FRAC, d);
            out[i * s + j] =
                if q >= 0 { B::from(q as u64) * inv } else { -B::from((-q) as u64) * inv };
        }
    }
    out
}

/// Integer `exp` numerators of one head, read off the forward capture.
fn exp_ints(exp: &[B]) -> Vec<i128> {
    exp.iter().map(|&v| field_to_i128(v)).collect()
}

// ---------------------------------------------------------------------------
// The witness: the backward of the captured forward, layer by layer.
// ---------------------------------------------------------------------------

/// One layer's backward witness, resident in the caller's pipeline.
pub struct LayerBwd {
    pub attn: attn_bwd::AttnBwdResident,
    pub attn_out: crate::resident::attn::block::AttnFaithfulBwdOutcome,
    pub mlp: mlp::MlpHalfBwdWitness,
    /// Gradient at the layer OUTPUT (`x3`): what the MLP half consumed.
    pub grad_x3: DeviceResident<B>,
    /// Gradient at `x2`: what the attention half consumed.
    pub grad_x2: DeviceResident<B>,
    /// Gradient at the layer INPUT (`x`): what the layer produced.
    pub grad_x: DeviceResident<B>,
    /// Host mirrors, for the gate's independent TRUE-MLE assertions.
    pub grad_x3_h: Vec<B>,
    pub grad_x2_h: Vec<B>,
    pub grad_x_h: Vec<B>,
    /// Per-head normalized `P` (host + resident) and per-head/group forward acts.
    pub p_h: Vec<Vec<B>>,
    pub p_dev: Vec<DeviceResident<B>>,
    pub q_dev: Vec<DeviceResident<B>>,
    pub k_dev: Vec<DeviceResident<B>>,
    pub v_dev: Vec<DeviceResident<B>>,

    pub wq_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub wo_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub wk_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub wv_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub gate_dev: std::sync::Arc<DeviceResident<B>>,
    pub up_dev: std::sync::Arc<DeviceResident<B>>,
    pub down_dev: std::sync::Arc<DeviceResident<B>>,

    pub fab_mlp: Option<mlp::MlpHalfWitness>,
}

/// The head's backward witness (host vectors; uploaded by the prover).
pub struct HeadBwd {
    pub grad_logits_prod: Vec<B>,
    pub grad_nf: Vec<B>,
    pub grad_x_final: Vec<B>,
    pub grad_w_unemb: Vec<B>,
    pub sum_exp_int: Vec<u128>,
    pub sum_exp_field: Vec<B>,
    pub tables: WideExpTables<B>,
}

/// The LM head's wide-exp config + tables, sized from the LOGITS' own dyadic
/// scale, plus the exp integers and per-row `Σexp`.
///
/// The non-test twin of `stark::model::backward_ext::lm_head_wide_exp` (which is
/// `#[cfg(test)]`), written against the PUBLIC wide-exp API only. The budget
/// asserts are kept: a fixture whose logits overflow the digit budget should say
/// so here rather than several frames down inside the prover's guard.
pub fn lm_head_wide_exp(
    logits: &[B],
    s: usize,
    v: usize,
) -> (WideExpTables<B>, Vec<i128>, Vec<u128>) {
    lm_head_wide_exp_at(logits, s, v, 0)
}

pub fn lm_head_wide_exp_at(
    logits: &[B],
    s: usize,
    v: usize,
    frac_delta: u32,
) -> (WideExpTables<B>, Vec<i128>, Vec<u128>) {
    assert_eq!(logits.len(), s * v, "logits shape");
    // The logits' own dyadic scale. NOT
    // `resident::model::faithful::field_finest_frac`: that caps magnitudes at 2^32
    // and fracs at 30, which a head whose `nf` carries a `2^-r_frac` row scale
    // overshoots immediately. The wide-exp's real budgets are the span (< 62 bits)
    // and the max magnitude (< 60 bits), asserted below.
    let lf = (0..=60u32)
        .find(|&f| {
            logits.iter().all(|&v| crate::wide::decompose_exact_dyadic::<B>(v, f, 55).is_some())
        })
        .unwrap_or_else(|| {
            let bad = logits
                .iter()
                .position(|&v| crate::wide::decompose_exact_dyadic::<B>(v, 60, 55).is_none())
                .unwrap_or(0);
            let f62 = (0..=62u32)
                .find(|&f| crate::wide::decompose_exact_dyadic::<B>(logits[bad], f, 62).is_some());
            panic!("logit[{bad}] is not a bounded dyadic at frac<=60; exact at frac {f62:?} with a 62-bit cap")
        })
        .max(1)
        + frac_delta;
    let ints: Vec<i128> = logits
        .iter()
        .map(|&x| match crate::wide::decompose_exact_dyadic(x, lf, 63) {
            Some((sgn, m)) => {
                if sgn {
                    -(m as i128)
                } else {
                    m as i128
                }
            }
            None => panic!("logit is not an exact dyadic at frac {lf}"),
        })
        .collect();
    let span = (ints.iter().max().copied().unwrap_or(0) - ints.iter().min().copied().unwrap_or(0))
        .max(1) as u128;
    let span_bits = 128 - span.leading_zeros();
    let smax_bits =
        128 - ints.iter().map(|z| z.unsigned_abs()).max().unwrap_or(1).max(1).leading_zeros();
    assert!(span_bits < 62, "logit span needs {span_bits} bits at frac {lf} — over the digit budget");
    assert!(smax_bits < 60, "logit magnitude needs {smax_bits} bits at frac {lf} — over the s_max budget");
    let num_digits = span_bits.div_ceil(8).max(4);
    // UNKNOWN 5's CE arm: twin of `resident::model::faithful::lm_head_wide_exp_cfg`'s
    // print. Analysis only; no causal mask here, so the span IS the residual.
    if crate::runtime::flag("ZKML_WEXP_DELTA_CENSUS") {
        println!(
            "[WEXP-HEAD] ce s={s} v={v} frac={lf} span_bits={span_bits} smax_bits={smax_bits} \
             num_digits={num_digits} (TABLE_BITS={span_bits})"
        );
    }
    let cfg = crate::wide_exp::WideExpConfig {
        digit_bits: 8,
        num_digits,
        frac_bits: lf,
        out_frac_bits: 30,
    };
    let tables = WideExpTables::<B>::new(cfg);
    let (mut exp_int, mut sum_exp_int) = (vec![0i128; s * v], vec![0u128; s]);
    for i in 0..s {
        let (_m, digits) = crate::wide_exp::score_digits(&logits[i * v..(i + 1) * v], &cfg);
        for j in 0..v {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[i * v + j] = e as i128;
            sum_exp_int[i] += e as u128;
        }
    }
    (tables, exp_int, sum_exp_int)
}

/// Build the head's backward witness from the captured forward: the CE gradient,
/// the unembedding VJP and the weight gradient.
pub fn head_backward(
    fwd: &ForwardCapture,
    unemb: &[B],
    ids: &[usize],
    dims: InferenceDims,
    softmax_frac: u32,
) -> HeadBwd {
    head_backward_at(fwd, unemb, ids, dims, softmax_frac, 0)
}

/// [`head_backward`] with the head wide-exp's `frac_bits` over-declared by
/// `frac_delta`. `0` on every production path: see [`lm_head_wide_exp_at`].
pub fn head_backward_at(
    fwd: &ForwardCapture,
    unemb: &[B],
    ids: &[usize],
    dims: InferenceDims,
    softmax_frac: u32,
    frac_delta: u32,
) -> HeadBwd {
    use rayon::prelude::*;
    let (s, dm, voc) = (dims.s(), dims.dm(), dims.vocab());
    let (tables, exp_int, sum_exp_int) =
        crate::profile::timed("hst.head.wide_exp", || lm_head_wide_exp_at(&fwd.logits, s, voc, frac_delta));
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = pow2::<B>(-(softmax_frac as i32));
    // THE THREE `O(s·dm·Voc)` HOST LOOPS OF THE HEAD BACKWARD.
    //
    // Each is keyed with an `hst.` LEAF (`profile::TRAIN_LEAF_PREFIXES`) and
    // each is rayon-split over its OUTPUT index with the accumulation order
    // left exactly as it was: ascending over the contracted axis. Goldilocks
    // is a prime field, so the values are bit-identical, which they have to be:
    // `grad_w_unemb` is the published weight gradient and `grad_nf` chains into
    // `grad_x_final`. Gate:
    // `tests::the_head_backward_loops_are_bit_identical_to_the_serial_nest`.
    //
    // At the reference config (`s=32, dm=2048, Voc=131072`) the two contraction
    // loops are `8.59e9` multiplies EACH. Serial, they were the reason an L=1
    // rung produced no bucket line for many minutes.
    let mut grad_logits = vec![B::from(0u64); s * voc];
    crate::profile::timed("hst.head.grad_logits", || {
        grad_logits.par_chunks_mut(voc).enumerate().for_each(|(i, row)| {
            let d = sum_exp_int[i] as i128;
            let tgt = ids[i];
            for (j, o) in row.iter_mut().enumerate() {
                let q = crate::stark::requant_ext::round_div_i128(exp_int[i * voc + j] * two_f, d);
                let sm = B::from(q as u64) * inv;
                let oh = if j == tgt { B::from(1u64) } else { B::from(0u64) };
                *o = sm - oh;
            }
        })
    });
    // s_w = 0 on the resident path (the fp8 shadow's field image IS the operand),
    // so `grad_logits_prod == grad_logits`.
    let grad_logits_prod = grad_logits;
    let grad_nf: Vec<B> = crate::profile::timed("hst.head.grad_nf", || {
        // Both operands are contiguous in `j`, so the only change is the split.
        (0..s * dm)
            .into_par_iter()
            .map(|ik| {
                let (i, k) = (ik / dm, ik % dm);
                let g = &grad_logits_prod[i * voc..(i + 1) * voc];
                let w = &unemb[k * voc..(k + 1) * voc];
                g.iter().zip(w).fold(B::from(0u64), |acc, (&a, &b)| acc + a * b)
            })
            .collect()
    });
    let grad_x_final = drmsnorm_vjp(&grad_nf, &fwd.x_final, &fwd.head_rf, dims.n_model_vars, s, dm);
    let mut grad_w_unemb = vec![B::from(0u64); dm * voc];
    crate::profile::timed("hst.head.grad_w_unemb", || {
        // One task per output ROW `k`; the `i`-accumulation is hoisted above
        // `j` so the inner stride is 1 (it was `voc`). Same ascending `i` order.
        grad_w_unemb.par_chunks_mut(voc).enumerate().for_each(|(k, row)| {
            for i in 0..s {
                let a = fwd.nf[i * dm + k];
                let g = &grad_logits_prod[i * voc..(i + 1) * voc];
                for (o, &b) in row.iter_mut().zip(g) {
                    *o += a * b;
                }
            }
        })
    });
    HeadBwd {
        grad_logits_prod, grad_nf, grad_x_final, grad_w_unemb, sum_exp_int,
        sum_exp_field, tables,
    }
}

/// `grad_x = r·grad_n − (r³/N)·⟨grad_n, x⟩·x`: the d-RMSNorm VJP, host side.
/// Written out here (rather than reused from a prover) so the witness and the
/// argument do not share code.
fn drmsnorm_vjp(grad_n: &[B], x: &[B], rf: &[B], n_model_vars: usize, s: usize, dm: usize) -> Vec<B> {
    let inv_n = pow2::<B>(-(n_model_vars as i32));
    let mut out = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let dot: B = (0..dm).map(|c| grad_n[r * dm + c] * x[r * dm + c]).sum();
        let cr = rf[r] * rf[r] * rf[r] * inv_n * dot;
        for c in 0..dm {
            out[r * dm + c] = rf[r] * grad_n[r * dm + c] - cr * x[r * dm + c];
        }
    }
    out
}

/// A LYING PROVER's fabrication of ONE forward activation: layer `layer`'s
/// `silu` buffer, with `delta` added to element 0.
///
/// The BACKWARD is then computed from the fabricated buffer, so it is entirely
/// self-consistent with it: this is not a mutated proof, it is a different
/// (false) statement, proved honestly.
#[derive(Clone, Copy)]
struct FabricateSilu {
    layer: usize,
    delta: B,
}

/// The whole model's backward witness, top-down from `grad_x_final`.
pub fn model_backward(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    grad_x_final: &[B],
    silu_prime: Spec<'_>,
) -> Vec<LayerBwd> {
    model_backward_inner(p, setup, fwd, grad_x_final, silu_prime, None)
}

/// [`model_backward`] with the fabricated-forward hook. PRIVATE.
fn model_backward_inner(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    grad_x_final: &[B],
    silu_prime: Spec<'_>,
    fab: Option<FabricateSilu>,
) -> Vec<LayerBwd> {
    let dims = setup.dims;
    let (s, dm) = (dims.s(), dims.dm());
    let adims = AttnDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_dim_vars: dims.n_dim_vars,
        n_q_heads: dims.n_q_heads,
        n_kv_heads: dims.n_kv_heads,
    };
    let mdims = mlp::MlpHalfDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_ff_vars: dims.n_ff_vars,
    };
    let mut grad_next = grad_x_final.to_vec();
    let mut out: Vec<LayerBwd> = Vec::with_capacity(dims.n_layers);
    for l in (0..dims.n_layers).rev() {
        let cap = &fwd.caps[l];
        let lf = &setup.layers[l];
        // ---- the MLP half ----
        let g3 = p.upload_base(&grad_next);
        let field = |w: &[Fp8]| -> Vec<B> { w.iter().map(|q| q.to_field::<B>()).collect() };

        let site_layer = p.set_weight_site_layer(l);
        let gate_dev = p.upload_weight(WeightSite::Gate { layer: l, s: 0 }, || field(&lf.wgate));
        let up_dev = p.upload_weight(WeightSite::Up { layer: l, s: 0 }, || field(&lf.wup));
        let down_dev = p.upload_weight(WeightSite::Down { layer: l, s: 0 }, || field(&lf.wdown));
        p.set_weight_site_layer(site_layer);
        let wv_mlp = mlp::MlpHalfWeightsVirtual { gate: &gate_dev, up: &up_dev, down: &down_dev };
        // A fabricated forward activation, if this is the lying prover.
        let fab_mlp = fab
            .filter(|f| f.layer == l)
            .map(|f| fabricate_silu_witness(p, &cap.mlp, f.delta));
        let mlp_fwd = fab_mlp.as_ref().unwrap_or(&cap.mlp);
        let mlp_bwd =
            mlp::mlp_half_backward_sound(p, mlp_fwd, &wv_mlp, &g3, &fwd.mlp_rf[l], mdims, silu_prime);
        let grad_x2_dev = p.add_resident(&g3, &mlp_bwd.grad_xc);
        let grad_x2_h = p.materialize(&grad_x2_dev);

        // ---- the attention half (T9's faithful backward, host-driven) ----
        let x_h = p.materialize(&cap.x);
        let n1_h = p.materialize(&cap.attn_cap.n1_op);
        let q_h: Vec<Vec<B>> =
            (0..dims.n_q_heads).map(|h| p.materialize(&cap.attn_cap.heads[h].q)).collect();
        let p_h: Vec<Vec<B>> = (0..dims.n_q_heads)
            .map(|h| {
                let e = p.materialize(&cap.attn_cap.heads[h].exp);
                normalized_p(&e, &cap.attn_cap.heads[h].denom, s)
            })
            .collect();
        let k_h: Vec<Vec<B>> =
            (0..dims.n_kv_heads).map(|g| p.materialize(&cap.attn_cap.kv[g].k)).collect();
        let v_h: Vec<Vec<B>> =
            (0..dims.n_kv_heads).map(|g| p.materialize(&cap.attn_cap.kv[g].v)).collect();
        let wq_f: Vec<Vec<B>> = lf.wq.iter().map(|w| field(w)).collect();
        let wo_f: Vec<Vec<B>> = lf.wo.iter().map(|w| field(w)).collect();
        let wk_f: Vec<Vec<B>> = lf.wk.iter().map(|w| field(w)).collect();
        let wv_f: Vec<Vec<B>> = lf.wv.iter().map(|w| field(w)).collect();
        let saved = AttnBwdSaved {
            x: &x_h,
            rf: &fwd.attn_r[l],
            n1_op: &n1_h,
            q: &q_h,
            p: &p_h,
            wq: &wq_f,
            wo: &wo_f,
            k: &k_h,
            v: &v_h,
            wk: &wk_f,
            wv: &wv_f,
            // The resident forward multiplies by the fp8 shadow's FIELD IMAGE
            // directly: there is no `2^s_w` weight rescale in this path: so the
            // fp8-cast VJP is the identity and every scale is 0.
            s_wq: 0,
            s_wo: 0,
            s_wk: 0,
            s_wv: 0,
            // …and, by the SAME argument on the OTHER operand, no activation
            // rescale either: this path's projection is `witness_gemm(n1_op, W)`,
            // whose CPU semantics ignore the pow2 hints entirely (they are Ozaki
            // splitting parameters for the device GEMM, not a division), so `out`
            // is a CODE product and `n1_opᵀ·grad` is already its own true
            // gradient. The T12 operand scale is therefore 0 here, NOT
            // `wit.s_a_n1`: this is the self-consistent code-space convention,
            // not the host `projection_witness` real-space one.
            s_a_n1: 0,
            rope_cfg: setup.rope_cfg,
        };
        let attn_out =
            crate::resident::attn::block::resident_attn_block_backward_faithful(&grad_x2_h, &saved, adims);
        let attn_res = attn_bwd::adopt_bwd_capture(p, &attn_out.capture);
        let grad_x_dev = p.add_resident(&grad_x2_dev, &attn_res.grad_x);
        let grad_x_h = p.materialize(&grad_x_dev);
        assert_eq!(grad_x_h.len(), s * dm, "grad_x shape");

        let p_dev: Vec<DeviceResident<B>> = p_h.iter().map(|v| p.upload_base(v)).collect();
        let q_dev: Vec<DeviceResident<B>> = q_h.iter().map(|v| p.upload_base(v)).collect();
        let k_dev: Vec<DeviceResident<B>> = k_h.iter().map(|v| p.upload_base(v)).collect();
        let v_dev: Vec<DeviceResident<B>> = v_h.iter().map(|v| p.upload_base(v)).collect();
        // Same registry, same keys as the forward's attention half.
        let wq_dev: Vec<_> = (0..dims.n_q_heads)
            .map(|h| p.upload_weight(WeightSite::Wq { layer: l, head: h, s: 0 }, || wq_f[h].clone()))
            .collect();
        let wo_dev: Vec<_> = (0..dims.n_q_heads)
            .map(|h| p.upload_weight(WeightSite::Wo { layer: l, head: h, s: 0 }, || wo_f[h].clone()))
            .collect();
        let wk_dev: Vec<_> = (0..dims.n_kv_heads)
            .map(|g| p.upload_weight(WeightSite::Wk { layer: l, group: g, s: 0 }, || wk_f[g].clone()))
            .collect();
        let wv_dev: Vec<_> = (0..dims.n_kv_heads)
            .map(|g| p.upload_weight(WeightSite::Wv { layer: l, group: g, s: 0 }, || wv_f[g].clone()))
            .collect();

        grad_next = grad_x_h.clone();
        out.push(LayerBwd {
            attn: attn_res,
            attn_out,
            mlp: mlp_bwd,
            grad_x3_h: p.materialize(&g3),
            grad_x3: g3,
            grad_x2: grad_x2_dev,
            grad_x2_h,
            grad_x: grad_x_dev,
            grad_x_h,
            p_h,
            p_dev,
            q_dev,
            k_dev,
            v_dev,
            wq_dev,
            wo_dev,
            wk_dev,
            wv_dev,
            gate_dev,
            up_dev,
            down_dev,
            fab_mlp,
        });
    }
    out.reverse(); // index 0 = layer 0, the proving order
    out
}

fn fabricate_silu_witness(
    p: &mut GpuPipeline,
    src: &mlp::MlpHalfWitness,
    delta: B,
) -> mlp::MlpHalfWitness {
    let mut silu_h = p.materialize(&src.silu);
    silu_h[0] += delta;
    let up_h = p.materialize(&src.up);
    let h_h: Vec<B> = silu_h.iter().zip(&up_h).map(|(&a, &b)| a * b).collect();
    let re = |p: &mut GpuPipeline, d: &DeviceResident<B>| {
        let h = p.materialize(d);
        p.upload_base(&h)
    };
    let (xc, normed, gate, out) =
        (re(p, &src.xc), re(p, &src.normed), re(p, &src.gate), re(p, &src.out));
    // The fabricated element need not share the honest buffer's common trailing
    // zeros, so the honest `h_frac` (which `guard_budget` TIGHTENED off the
    // analytic) may no longer decode it. The perturbation is an integer added to
    // a `silu` value, so the product is still an exact dyadic at the ANALYTIC
    // frac: somewhere at or above `src.h_frac`. A fixture-only upward scan finds
    // it; the proving path never scans (it derives the frac analytically).
    let h_dev = p.upload_base(&h_h);
    let h_frac = (src.h_frac..=crate::scale::MANTISSA_BITS)
        .find(|&f| crate::scale::decode_at(&h_h, crate::scale::Frac(f)).is_ok())
        .expect("the fabricated SwiGLU product is an exact dyadic at some frac <= 62");

    let mags: Vec<u64> = h_h
        .iter()
        .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, h_frac, 64).map_or(0, |(_, m)| m))
        .collect();
    let h_op_frac =
        crate::scale::operand_frac::<crate::fp8::Fp8>(mags.iter().copied().max().unwrap_or(0));
    let h_op_block = crate::scale::operand_block(h_h.len());
    let block_fracs = crate::scale::block_operand_fracs::<crate::fp8::Fp8>(&mags, h_op_block);
    let (h_op, h_q) = p.cast_resident_blocked::<crate::fp8::Fp8>(
        &h_dev, h_frac, &block_fracs, h_op_block, h_op_frac,
    );
    let h_s =
        crate::cast::blocked_operand_frac::<crate::fp8::Fp8>(&h_q, &block_fracs, h_op_block, h_op_frac);
    mlp::MlpHalfWitness {
        xc,
        xc_q: src.xc_q.clone(),
        xc_frac: src.xc_frac,
        normed,

        normed_edge: src.normed_edge.clone(),
        gate,
        gate_frac: src.gate_frac,
        up: p.upload_base(&up_h),
        silu: p.upload_base(&silu_h),
        h: h_dev,
        h_op,
        h_q,
        h_frac,
        h_op_frac,
        h_op_block,
        h_s,
        out,
        table: src.table.clone(),
    }
}

// ---------------------------------------------------------------------------
// The `P` forward close (obligation 8).
// ---------------------------------------------------------------------------

/// Reduce a per-head `P` claim to a `Q` claim and a `Kᵀ` claim, by re-walking the
/// FORWARD softmax chain (`P = requant(exp/Σexp)` → wide-exp → mask/√d → `Q·Kᵀ`).
/// The HOST prover verbatim: its interior already forces the S×S tensors host
/// side, so no extra bus traffic and no new soundness surface.
#[allow(clippy::too_many_arguments)]
fn prove_p_forward_close(
    p: &mut GpuPipeline,
    cap: &LayerCapture,
    h: usize,
    g: usize,
    dims: InferenceDims,
    p_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, AttnSoftmaxFwdCloseProofExt) {
    let (ns, nd) = (dims.n_s_vars, dims.n_dim_vars);
    let (s, dh) = (dims.s(), dims.dh());
    let hc = &cap.attn_cap.heads[h];
    let kv = &cap.attn_cap.kv[g];
    let exp_h = p.materialize(&hc.exp);
    let scaled = p.materialize(&hc.scaled);
    let q = Matrix::new(p.materialize(&hc.q), ns, nd);
    let kt = Matrix::new(p.materialize(&kv.kt), nd, ns);
    assert_eq!(q.evals.len(), s * dh, "Q shape");
    assert_eq!(kt.evals.len(), dh * s, "Kᵀ shape");
    let wit = AttnSoftmaxFwdCloseWitness {
        n_s_vars: ns,
        n_dim_vars: nd,
        exp_int: &exp_ints(&exp_h),
        sum_exp_int: &hc.denom,
        sum_exp_field: &hc.denom_field,
        p_frac: ATTN_P_FRAC,
        scaled: &scaled,
        q: &q,
        kt: &kt,
    };
    prove_attn_softmax_forward_close_ext(
        &wit,
        &cap.attn_cap.tables,
        &cap.attn_cap.mask,
        (nd as u32) / 2,
        p_claim,
        t,
    )
}

// ---------------------------------------------------------------------------
// The proof.
// ---------------------------------------------------------------------------

pub struct LayerTrainProof {
    /// The residual split `grad_x = grad_x2 + attn.grad_x` (one revealed scalar).
    pub attn_split_at: E,
    /// The SGD splits, in the prover's order: per head `Wo` then `Wq`, then per
    /// group `Wk` then `Wv`.
    pub sgd_wo: Vec<SgdUpdateProofExt>,
    pub sgd_wq: Vec<SgdUpdateProofExt>,
    pub sgd_wk: Vec<SgdUpdateProofExt>,
    pub sgd_wv: Vec<SgdUpdateProofExt>,
    pub attn: attn_bwd::AttnBwdAdjointProof,
    /// Per q-head, the softmax forward close of the `P` anchor + the two joins.
    pub p_close: Vec<AttnSoftmaxFwdCloseProofExt>,
    pub q_join: Vec<reduce::BatchClaimsProof>,
    pub k_join: Vec<reduce::BatchClaimsProof>,
    pub x2_batch: reduce::BatchClaimsProof,
    /// The residual split `grad_x2 = grad_x3 + mlp.grad_xc`.
    pub mlp_split_at: E,
    /// The MLP SGD splits, in the prover's order: `Wdown`, `Wgate`, `Wup`.
    pub sgd_down: SgdUpdateProofExt,
    pub sgd_gate: SgdUpdateProofExt,
    pub sgd_up: SgdUpdateProofExt,
    pub mlp: mlp::MlpBwdAdjointProof,
    pub x3_batch: reduce::BatchClaimsProof,
}

/// ONE master's fused fp8 tie plus the openings of the ONE committed master at
/// every point of its claim list.
///
/// The tie is paid ONCE per master per step and carries EVERY fp8 view of that
/// master's shadow: the backward's, and (when the forward chain runs) the
/// forward's. That is T8's `#19` fuse hoisted to the composition, and it is why
/// each master list still comes back with exactly two points: the ties'
/// post-reveal `ρ` (one, however many views share it) and the SGD split's.
pub struct MasterTie {
    pub cast: crate::cast::ChainedMultiDischarge<Fp8>,
    pub opens: Vec<LigeroProofExt>,
}

/// The whole step's proof.
pub struct TrainStepProof {
    /// The post-update weight VALUES, in the canonical order of
    /// [`squeeze_wprime_points`]: `[emb-scatter, emb-head, layer 0 …]`.
    pub wprime_ats: Vec<E>,
    /// The step's OUTPUT: the tied master's post-update value at `ρ`.
    pub eprime_at: E,
    pub embed: ModelEmbedScatterProofExt,
    pub layers: Vec<LayerTrainProof>,
    pub head: head::HeadBwdSgdProof,
    /// The commit-nothing FORWARD chain (obligation 5), last layer first: the
    /// reduction order. `None` only when the caller switched the chain OFF, which
    /// is the pre-increment protocol and exists so a gate can mutation-test it.
    pub forward: Option<Vec<crate::resident::layer_sound::LayerProof>>,
    /// …and the opening of the committed `x0` anchor the chain lands on.
    pub x0_open: Option<LigeroProofExt>,
    /// The EMBEDDING GATHER: `x0 = onehotᵀ·E_fp8`, reducing the chain's landing
    /// claim to a public one-hot check plus a third view of the tied fp8 shadow.
    /// `None` only under `Joins::embed_gather == false`.
    pub gather: Option<reduce::MatmulBtReduceProof>,
    /// The tied master's fused tie, DEFERRED out of T12 (`fuse_tie = false`) so
    /// that the gather's `E_fp8` view can ride the same single reveal: the
    /// shadow is the largest object in the step, so a second tie is not an
    /// option. Carries `{head backward, head forward}` and, when the gather is
    /// on, the embedding view too.
    pub head_tie: crate::cast::CastProof<B, Fp8>,
    /// Per layer, one tie per master in the canonical order
    /// `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
    pub ties: Vec<Vec<MasterTie>>,
    /// Openings of the ONE committed tied master at every point of its list.
    pub emb_opens: Vec<LigeroProofExt>,
    /// The `x_final` activation anchor's opening.
    pub x_final_open: LigeroProofExt,
    /// **THE CHAIN'S LOAD-BEARING HALF**: one opening of each
    /// [`TrainStepCommitments::next`] commitment at the published `W'` point of
    /// the master it stands for, in [`output_claims`] order.
    ///
    /// Empty exactly when the chain is off. This is the whole added cost of
    /// cross-step binding on the prover: one more Ligero opening per master per
    /// step, of a commitment that already had to exist.
    pub next_opens: Vec<LigeroProofExt>,
    pub reveal_bytes: usize,

    pub master_tie_bytes: usize,
}

/// Everything the step CLAIMS, returned so a caller (T15) can chain it.
pub struct TrainStepClaims {
    /// The tied master's claim list: the committed `E` opens at every one.
    pub emb_master: Vec<EvalClaim<E>>,
    /// The committed `x_final` anchor.
    pub x_final: EvalClaim<E>,
    /// Per layer, every master's claim list.
    pub layer_masters: Vec<Vec<Vec<EvalClaim<E>>>>,
    /// Forward-activation claims that are STILL undischarged, with a label.
    ///
    /// Under the default [`Joins::ALL`] this is EMPTY for the layers: every
    /// `xc`/`normed`/`gate`/`silu`/`up`/`x`/`n1`/`Q`/`K`/`V` claim the backward
    /// raised is fused into the forward chain, and `logits_real` is closed inside
    /// T12 onto `nf` and the tied `W_unemb`. A caller that switches a join off
    /// (the mutation gates) gets that buffer's claim back here.
    pub forward_open: Vec<(&'static str, EvalClaim<E>)>,
    /// The claim the FORWARD chain landed on: the committed `x0` anchor. `None`
    /// when the chain is switched off.
    pub x0: Option<EvalClaim<E>>,
    /// `grad_x0`: the claim the embedding scatter produced and layer 0 consumed.
    pub grad_x0: EvalClaim<E>,
}

/// Which forward↔backward JOINS the composition performs.
///
/// [`Joins::ALL`] is the protocol. Every field is a PUBLIC parameter shared by
/// prover and verifier: switching one off changes the transcript on both sides,
/// which is exactly what a mutation test needs: the same fabricated-forward
/// prover must go GREEN with the join it defeats removed, and REJECT with it on.
/// A verifier-only switch could not do that, because these joins are sum-checks,
/// not predicates.
#[derive(Clone, Copy, Debug)]
pub struct Joins {
    /// Run the commit-nothing FORWARD chain at all. `false` is the protocol as it
    /// stood before obligation 5 was closed.
    pub chain: bool,
    pub xc: bool,
    pub normed: bool,
    pub gate: bool,
    pub silu: bool,
    pub up: bool,

    pub h_op: bool,
    pub x: bool,
    pub n1: bool,
    pub q: bool,
    pub k: bool,
    pub v: bool,
    /// Tie the forward chain's landing point to the EMBEDDING: reduce the `x0`
    /// claim through `x0 = onehotᵀ·E_fp8`, check the one-hot against the public
    /// token ids, and carry the resulting `E_fp8` view into the tied master's
    /// fused tie.
    ///
    /// `false` is the protocol as it stood before this switch existed: the chain
    /// landed on a COMMITTED `x0`: so the forward was pinned to a fixed input ,
    /// but nothing said that input was the embedding master's rows at the public
    /// token ids. A prover could commit to any `x0` it liked.
    pub embed_gather: bool,
}

impl Joins {
    pub const ALL: Joins = Joins {
        chain: true,
        xc: true,
        normed: true,
        gate: true,
        silu: true,
        up: true,
        h_op: true,
        x: true,
        n1: true,
        q: true,
        k: true,
        v: true,
        embed_gather: true,
    };
    /// Is this the PROTOCOL, i.e. [`Joins::ALL`]?
    ///
    /// Written out field by field rather than derived, so adding a join without
    /// adding it here is a compile error (`Joins` is `#[non_exhaustive]`-in-spirit:
    /// every field is load-bearing and a new one defaults to nothing).
    pub const fn is_all(&self) -> bool {
        self.chain
            && self.xc
            && self.normed
            && self.gate
            && self.silu
            && self.up
            && self.h_op
            && self.x
            && self.n1
            && self.q
            && self.k
            && self.v
            && self.embed_gather
    }

    /// No forward chain: the protocol this increment replaced.
    pub const NO_CHAIN: Joins = Joins {
        chain: false,
        xc: true,
        normed: true,
        gate: true,
        silu: true,
        up: true,
        h_op: true,
        x: true,
        n1: true,
        q: true,
        k: true,
        v: true,
        // There is no forward chain, so there is no `x0` claim to reduce.
        embed_gather: false,
    };
}

use crate::resident::model::sound::{
    check_tightened, revealed_frac, ExponentFault, LayerLeafFracs,
};
use crate::resident::attn::sound::{
    c_scale_spec, causal_mask_spec, wide_exp_tables_spec, AttnHalfDims,
};
use crate::scale::Frac;

// The fault type, the declaration lifter and the public-constant borrow all moved
// to `resident::model::sound` when the two validators became one body (step 3b).
// Re-exported here because every training gate and `TrainStepPublic`'s callers
// name them through this module.
pub use crate::resident::model::sound::{
    attn_constants_of, declared_layer_fracs, AttnConstantsRef, DeclaredLayerFracs, ExponentRows,
    RowScales, TrainExponentFault,
};

/// The training-step exponent ledger: the same nine-site canonical order the
/// inference ledger uses, reused verbatim so the two paths cannot drift.
///
/// Takes the LIFTED declaration rather than the capture, because the verifier is
/// this ledger's only consumer and the verifier must not need a capture. The
/// bytes are unchanged: `exponent_ledger` IS
/// `exponent_ledger_declared ∘ declared_layer_fracs`.
///
/// Absorbed by [`absorb_train_public_metadata`] before the first challenge.
pub fn train_exponent_ledger(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
) -> crate::scale::ExponentLedger {
    crate::resident::model::sound::exponent_ledger_declared(x0_frac, declared)
}

pub struct TrainLayerView<'a> {
    /// The fifteen declared exponents, lifted.
    pub declared: DeclaredLayerFracs,
    /// The four public attention constants (causal mask, `c_scale`, RoPE tables,
    /// wide-exp digit tables), borrowed.
    pub constants: AttnConstantsRef<'a>,
    /// The MLP half's public gather table.
    pub table: &'a crate::lookup::Table<B>,
}

impl<'a> TrainLayerView<'a> {
    /// The PROVER's lift: the one place a capture and a statement meet.
    pub fn of_capture(cap: &'a LayerCapture) -> Self {
        TrainLayerView {
            declared: declared_layer_fracs(cap),
            constants: attn_constants_of(cap),
            table: &cap.mlp.table,
        }
    }

    /// [`Self::of_capture`] over a whole model's captures, in layer order.
    pub fn of_captures(caps: &'a [LayerCapture]) -> Vec<Self> {
        caps.iter().map(Self::of_capture).collect()
    }

    /// Just the declarations: what [`absorb_train_public_metadata`] needs, for
    /// the gates that absorb directly without building a whole statement.
    pub fn declared_of(caps: &[LayerCapture]) -> Vec<DeclaredLayerFracs> {
        caps.iter().map(declared_layer_fracs).collect()
    }
}

pub fn model_silu_index_spec(caps: &[LayerCapture]) -> mlp::SiluIndexSpec {
    assert!(!caps.is_empty(), "a whole-model capture has at least one layer");
    let shift = caps[0].mlp.gate_shift();
    let (mut lo, mut frac) = (u32::MAX, 0u32);
    for c in caps {
        assert_eq!(c.mlp.gate_shift(), shift, "σ must agree across layers");
        lo = lo.min(c.mlp.gate_frac);
        frac = frac.max(c.mlp.gate_frac);
    }
    assert!(
        frac - lo <= 8 && frac <= crate::scale::MANTISSA_BITS,
        "the shared-frac shortcut needs every layer's mantissa to survive being \
         restated at the MAX frac (spread {}, max {frac})",
        frac - lo
    );
    mlp::SiluIndexSpec { gate_frac: frac, gate_shift: shift }
}

/// Domain tag for [`TrainSiluSpec::absorb`]. Follows the `zkml/<name>/vN`
/// convention `scale.rs` states.
pub const TRAIN_SILU_SPEC_TAG: &[u8] = b"zkml/train-silu-spec/v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainSiluSpec {
    /// [`zkml_verifier::sound_inference::SILU_FORMAT_FP8`] or `..._BF16`. Shared
    /// with the inference statement on purpose: one discriminant space, so the
    /// two boundaries cannot drift into meaning different things by the same
    /// byte.
    pub format: u8,
    pub idx: mlp::SiluIndexSpec,
}

impl TrainSiluSpec {
    /// Refuse an unknown output-format discriminant. Structural screen, run
    /// BEFORE either resolver is called.
    pub fn shape_ok(&self) -> bool {
        self.format == zkml_verifier::sound_inference::SILU_FORMAT_FP8
            || self.format == zkml_verifier::sound_inference::SILU_FORMAT_BF16
    }

    /// The FORWARD spec, RECOMPUTED from the definition. `None` for an unknown
    /// discriminant: a caller that unwraps a default here has re-opened the hole
    /// this type closes.
    pub fn forward(&self) -> Option<Box<dyn Fn(B) -> B + Send + Sync>> {
        let idx = self.idx;
        match self.format {
            zkml_verifier::sound_inference::SILU_FORMAT_FP8 => {
                Some(Box::new(mlp::silu_spec_public::<Fp8>(idx)))
            }
            zkml_verifier::sound_inference::SILU_FORMAT_BF16 => {
                Some(Box::new(mlp::silu_spec_public::<crate::bf16::Bf16>(idx)))
            }
            _ => None,
        }
    }

    pub fn derivative(&self) -> Option<Box<dyn Fn(B) -> B + Send + Sync>> {
        let idx = self.idx;
        match self.format {
            zkml_verifier::sound_inference::SILU_FORMAT_FP8 => {
                Some(Box::new(mlp::silu_prime_spec_public::<Fp8>(idx)))
            }
            zkml_verifier::sound_inference::SILU_FORMAT_BF16 => {
                Some(Box::new(mlp::silu_prime_spec_public::<crate::bf16::Bf16>(idx)))
            }
            _ => None,
        }
    }

    /// The canonical word encoding: what a statement carries and what
    /// [`Self::absorb`] commits to.
    pub fn encode(&self) -> [u64; 3] {
        [self.format as u64, self.idx.gate_frac as u64, self.idx.gate_shift as u64]
    }

    /// Inverse of [`Self::encode`]. `None` on a wrong arity, an out-of-range
    /// discriminant, or a `gate_frac` a `u32` cannot hold: three ways to be
    /// asked to accept something nobody defined.
    pub fn decode(w: &[u64]) -> Option<Self> {
        let [f, gf, gs] = <[u64; 3]>::try_from(w).ok()?;
        let out = Self {
            format: u8::try_from(f).ok()?,
            idx: mlp::SiluIndexSpec { gate_frac: u32::try_from(gf).ok()?, gate_shift: gs as i64 },
        };
        out.shape_ok().then_some(out)
    }

    /// Bind the declaration into the transcript before the first challenge
    /// derived from it. The WEAKER half: the resolvers above are the binding ,
    /// kept for the same reason [`crate::stark::norm::RmsNormParams::absorb`] is.
    pub fn absorb(&self, t: &mut Transcript) {
        t.absorb_bytes(TRAIN_SILU_SPEC_TAG);
        t.absorb_u64s(&self.encode());
    }
}

pub fn train_silu_spec_of(caps: &[LayerCapture], silu_table: &[B]) -> Option<TrainSiluSpec> {
    let format = match mlp::silu_content_of(silu_table) {
        mlp::SiluContent::Fp8 => zkml_verifier::sound_inference::SILU_FORMAT_FP8,
        mlp::SiluContent::Bf16 => zkml_verifier::sound_inference::SILU_FORMAT_BF16,
        mlp::SiluContent::Unchecked => return None,
    };
    Some(TrainSiluSpec { format, idx: model_silu_index_spec(caps) })
}

/// Build one layer's [`LayerLeafFracs`] from the PUBLIC fp8 weights the caller
/// handed the forward: the training entry point to
/// [`crate::resident::model::sound::layer_leaf_fracs`], mirroring it
/// mechanism-for-mechanism so the two paths cannot drift.
///
/// Note `attn_r` / `mlp_rf` are `&[]`: leaf-frac extraction reads the WEIGHTS
/// only. The row scales are the certificate's on this path and are never a
/// caller-supplied leaf here.
pub fn layer_fp8_leaf_fracs(lf: &LayerFp8) -> LayerLeafFracs {
    let lw = LayerWeights {
        heads: (0..lf.wq.len()).map(|h| HeadW { wq: &lf.wq[h], wo: &lf.wo[h] }).collect(),
        kv: (0..lf.wk.len()).map(|g| KvW { wk: &lf.wk[g], wv: &lf.wv[g] }).collect(),
        wgate: &lf.wgate,
        wup: &lf.wup,
        wdown: &lf.wdown,
        silu_table: &lf.silu_table,
        attn_r: &[],
        mlp_rf: &[],
        scales: crate::scale::WeightScales::NONE,
    };
    crate::resident::model::sound::layer_leaf_fracs(&lw)
}

/// Domain tag for the learning-rate binding.
pub const TRAIN_LR_TAG: &[u8] = b"zkml/train-lr/v1";

/// Domain tag for the leaf-frac metadata binding (task 4's cheap half).
pub const LEAF_FRACS_TAG: &[u8] = b"zkml/layer-leaf-fracs/v1";

/// Domain tag for the RUN COORDINATES: which step of which run this is, and a
/// commitment to the batch it consumed.
pub const TRAIN_STEP_TAG: &[u8] = b"zkml/train-step-index/v1";

pub fn absorb_train_public_metadata(
    step: u64,
    tokens: &TokenCommitment,
    x0_frac: u32,
    lr: B,
    // The LIFTED declaration, not the capture: this is the verifier's absorb and a
    // verifier must not need a `LayerCapture`. Byte-identical: see
    // [`train_exponent_ledger`].
    declared: &[DeclaredLayerFracs],
    leaves: &[LayerLeafFracs],
    attn_rms: &[RmsNormParams],
    mlp_rms: &[RmsNormParams],
    head_rms: &RmsNormParams,
    t: &mut Transcript,
) {
    // THE RUN COORDINATES. First, so a step index or a batch that differs is a
    // different protocol from the first byte rather than from the first
    // arithmetic check that happens to notice.
    t.absorb_bytes(TRAIN_STEP_TAG);
    t.absorb_u64s(&[step]);
    t.absorb_bytes(&tokens.absorb_bytes());
    train_exponent_ledger(x0_frac, declared).absorb(t);
    // THE LEARNING RATE. It was absorbed NOWHERE in the repo, while
    // `a_negative_learning_rate_is_refused`'s doc asserted in as many words that
    // "`lr` is public and correctly absorbed" and rested a soundness argument on
    // it. The claim was false; this makes it true rather than softening it.
    //
    // What the absence did and did not cost. `lr` is a VERIFIER-HELD statement
    // parameter, not a proof field, so a prover cannot move it: and a
    // prover/verifier DISAGREEMENT about it was already caught, because
    // `verify_sgd_update_ext` emits `W = W' + lr·grad_w_at` and that claim is
    // then opened against the committed master, which fails for the wrong `lr`.
    // So this is not a closed forgery. What it buys is what every other public
    // parameter in this absorb buys: `lr` becomes part of the statement's
    // FINGERPRINT, so the disagreement is refused BEFORE the first challenge
    // instead of surviving to a master open several arguments later, and a
    // future caller who reads `lr` somewhere the anchor does not cover inherits
    // the binding instead of inheriting the gap.
    t.absorb_bytes(TRAIN_LR_TAG);
    t.absorb_field_element(&lr);
    // T10. `attn_rms` / `mlp_rms` are `TrainStepPublic` arguments that
    // `validate_train_exponents` CONSUMES but did not derive, and that no absorb
    // path anywhere in the repo took. Five holes of exactly this shape were
    // closed in two weeks: including the RMSNorm row-scale VECTOR under
    // `ROWSCALE_TAG`: and the parameters that DERIVE that vector were missed by
    // all five. Two lists, absorbed under their own tag, each length-framed.
    crate::stark::norm::absorb_rms_params_list(t, attn_rms);
    crate::stark::norm::absorb_rms_params_list(t, mlp_rms);
    // VERIFIER-BOUNDARY finding #2. The head's statement was in EXACTLY the state
    // T10 was written about, one site over: absorbed nowhere (this function took
    // only the two lists) and validated nowhere but `n_col`. It is absorbed as a
    // one-element LIST rather than through `RmsNormParams::absorb`, so the
    // length-framing that keeps `[a]` and `[a, a]` apart also keeps the head's
    // statement from re-segmenting against the `mlp_rms` list that precedes it.
    //
    // The absorb is the WEAKER half and is NOT the fix: `r_frac` and
    // `accuracy_bits` have nothing here to be derived FROM, exactly as at the
    // attn/mlp sites, so this is all that is available for those two. The fix is
    // the `head.rms_in` EQUALITY row in
    // `resident::model::sound::validate_exponent_rows`, which derives `n_col`,
    // `in_frac` and `eps_magnitude` from the last layer's `x3` reveal.
    crate::stark::norm::absorb_rms_params_list(t, std::slice::from_ref(head_rms));
    t.absorb_bytes(LEAF_FRACS_TAG);
    t.absorb_u64s(&[leaves.len() as u64]);
    for lf in leaves {
        t.absorb_u64s(&[lf.wq.len() as u64, lf.wo.len() as u64, lf.wk.len() as u64, lf.wv.len() as u64]);
        for v in lf.wq.iter().chain(&lf.wo).chain(&lf.wk).chain(&lf.wv) {
            t.absorb_u64s(&[*v as u64]);
        }
        t.absorb_u64s(&[lf.up as u64, lf.down as u64, lf.silu as u64]);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn validate_train_exponents(
    x0_frac: u32,
    caps: &[LayerCapture],
    attn_rms: &[RmsNormParams],
    mlp_rms: &[RmsNormParams],
    head_rms: &RmsNormParams,
    // The LM head's wide-exp statement plus the tied master's fp8 reveal
    // (VERIFIER-BOUNDARY finding #8's `head.wide_exp` row). `None` is the
    // pre-row protocol and exists only so the gate can mutation-test it; a
    // production caller passes `Some`.
    head_wide: Option<crate::resident::model::sound::HeadWideExp<'_>>,
    layers: &[LayerTrainProof],
    forward: Option<&[crate::resident::layer_sound::LayerProof]>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), TrainExponentFault> {
    let declared: Vec<DeclaredLayerFracs> = caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> = caps.iter().map(attn_constants_of).collect();
    validate_train_exponents_parts(
        x0_frac, &declared, &constants, attn_rms, mlp_rms, head_rms, head_wide, layers, forward,
        leaves, rope_cfg, adims,
    )
}

/// [`validate_train_exponents`] over the LIFTED declarations and constants.
///
/// Production only ever reaches this through the wrapper above, which builds both
/// lists off the captures. It is public so a gate can forge exactly one
/// declaration or one public constant and assert the SITE the validator refuses
/// at: a rejection for the wrong reason is not a passing gate.
#[allow(clippy::too_many_arguments)]
pub fn validate_train_exponents_parts(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
    attn_rms: &[RmsNormParams],
    mlp_rms: &[RmsNormParams],
    // The MODEL HEAD's RMSNorm statement: derived by EQUALITY against the last
    // layer's `x3` reveal (VERIFIER-BOUNDARY finding #2). See the `head.rms_in`
    // row in `resident::model::sound::validate_exponent_rows`.
    head_rms: &RmsNormParams,
    // See [`validate_train_exponents`].
    head_wide: Option<crate::resident::model::sound::HeadWideExp<'_>>,
    layers: &[LayerTrainProof],
    forward: Option<&[crate::resident::layer_sound::LayerProof]>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), TrainExponentFault> {
    if layers.len() != declared.len() || attn_rms.len() != declared.len()
        || mlp_rms.len() != declared.len()
    {
        return Err(crate::resident::model::sound::ExponentFault::Arity {
            layer: 0,
            what: "per-layer list length",
        }
        .into());
    }
    // THE CERTIFIED ROW SCALES. `certified_rf` reads `r_magnitude`, which
    // `verify_drmsnorm_matrix_chained_ext` rsqrt-checks against the revealed
    // `sum_sq` of the very buffer this layer normalized. That makes the derivation
    // agree with the forward's own `rowscale(x_frac, leaf_frac(r))` BY
    // CONSTRUCTION: including after the `derive_row_scales` double-count fix,
    // which removed the caller-side `x_frac + r_frac` pre-add so that `r_frac` is
    // counted exactly once.
    // §5.6 row 3: `certified_rf` is where a hostile `r_frac` used to reach
    // `pow2`'s assert, and these two calls are INSIDE the validator that was
    // supposed to bound it. It now refuses, and the validator reports the fault.
    let rms_fault = || crate::resident::model::sound::ExponentFault::Arity {
        layer: 0,
        what: "RmsNormParams outside the admissible domain",
    };
    let attn_r: Vec<Vec<B>> = (0..layers.len())
        .map(|l| head::certified_rf(&layers[l].attn.drms, &attn_rms[l]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(rms_fault)?;
    let mlp_rf: Vec<Vec<B>> = (0..layers.len())
        .map(|l| head::certified_rf(&layers[l].mlp.drms, &mlp_rms[l]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(rms_fault)?;
    crate::resident::model::sound::validate_exponent_rows(
        x0_frac,
        declared,
        constants,
        forward.map(crate::resident::model::sound::LayerSource::Resident).as_ref(),
        RowScales::plain(&attn_r, &mlp_rf),
        Some((attn_rms, mlp_rms)),
        Some(head_rms),
        head_wide,
        leaves,
        rope_cfg,
        adims,
        ExponentRows::TRAINING,
    )
}

// ---------------------------------------------------------------------------
// The prover.
// ---------------------------------------------------------------------------

pub struct TrainStepPublic<'a> {
    pub dims: InferenceDims,
    pub lr: B,
    /// The PUBLIC frac `lr` is declared to be an exact dyadic at.
    ///
    /// Over Goldilocks every element is `m·2^-k` for some `k`, so "`lr` is a
    /// learning rate" is not a statement until `k` is public. Checked by
    /// [`VerifyPolicy::require_wellformed_lr`], together with `lr != 0`.
    pub lr_frac: u32,
    pub master_frac: u32,
    pub softmax_frac: u32,
    /// The STATEMENT's own input exponent: the frac the embedded input `x0` is an
    /// exact dyadic at. NET (2)'s only ungrounded exponent leaf: it is part of
    /// what is being proven *about*, not proven. Every other exponent in the step
    /// is derived from it (or from a format) by [`validate_train_exponents`].
    pub x0_frac: u32,

    pub step: u64,

    pub tokens: TokenCommitment,

    pub layers: Vec<TrainLayerView<'a>>,
    pub attn_rms: &'a [RmsNormParams],
    pub mlp_rms: &'a [RmsNormParams],

    pub head_rms: RmsNormParams,
    /// Per layer, the SiLU-derivative table the backward gathered through.
    pub deriv_tables: &'a [Table<B>],
    /// The public spec each layer's forward SiLU table is held to (obligation 6).
    pub silu_spec: Spec<'a>,
    /// …and its derivative.
    pub silu_prime_spec: Spec<'a>,

    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub head_tables: &'a WideExpTables<B>,
    /// NET (2), TRAINING. Per layer, the PUBLIC FORMAT METADATA of the weights
    /// the masters commit to: the `silu_specs` pattern applied to exponents,
    /// built with [`crate::resident::model::sound::layer_leaf_fracs`] from the
    /// weights the CALLER handed the forward, never read out of a capture.
    ///
    /// **TRUST BOUNDARY**: metadata *about* the committed weights, not a
    /// consequence *of* them. See [`absorb_train_public_metadata`] for what the
    /// binding available today does and does not buy.
    pub leaves: &'a [LayerLeafFracs],
    /// The public block constant the per-layer RoPE tables: consumed by BOTH
    /// the backward (`AttnBwdPublic`) and the forward chain: must match.
    pub rope_cfg: &'a RopeConfig,
    /// Which forward↔backward joins the composition performs: a PUBLIC
    /// parameter, identical on both sides. See [`Joins`].
    pub joins: Joins,
}

#[derive(Clone, Copy, Default)]
struct Forge {
    /// Add δ to the emitted `E'` scalar: the step's published post-update tied
    /// master (obligation 3's output).
    eprime: Option<E>,

    wprime: Option<(usize, E)>,
    /// Add δ to layer `l`'s attention residual-split reveal.
    attn_split: Option<(usize, E)>,

    fwd_gate: Option<(usize, B)>,
    /// Over-declare EVERY RMSNorm site's `r_frac` by δ and re-derive its row
    /// scale there: finding #7's executable handle. Spent in the test HARNESS
    /// (`run_cfg_lazy`) rather than inside `prove_train_step_forged`, because the
    /// precision choice is made when the forward's row scales are derived.
    r_frac: Option<u32>,
    /// Over-declare the LM head's wide-exp `frac_bits` by δ (finding #8). Applied
    /// at witness time, so every downstream object (digit tables, `exp`, `Σexp`,
    /// `grad_logits`, every gradient, every published master) is CONSISTENT with
    /// it. Spent in the test HARNESS, like [`Forge::r_frac`], because the config
    /// is chosen when the head's witness is built.
    head_frac: Option<u32>,
    /// **PUBLISH A BATCH COMMITMENT THAT IS NOT THIS STEP'S BATCH.**
    ///
    /// Applied at the absorb, so the resulting proof is internally
    /// self-consistent: prover and verifier agree on the transcript, every
    /// gradient is honestly taken against the ids the auditor is handed, and the
    /// ONLY thing wrong is that the 40 published bytes describe another batch.
    /// Without this hook the attack would merely diverge the transcript, and a
    /// gate over it would be evidence about Fiat–Shamir rather than about the
    /// batch binding.
    tokens: Option<TokenCommitment>,
}

// ---------------------------------------------------------------------------
// Shared prover/verifier helpers for the three passes.
// ---------------------------------------------------------------------------

/// The forward-activation claims ONE layer's backward raised, in the per-buffer
/// shape the forward chain consumes them in.
struct LayerBwdOpen {
    xc: Vec<EvalClaim<E>>,
    normed: Vec<EvalClaim<E>>,
    gate: Vec<EvalClaim<E>>,
    silu: Vec<EvalClaim<E>>,
    up: Vec<EvalClaim<E>>,
    /// The OPERAND-EDGE claim `grad_Wdown`'s contraction raised: see
    /// [`crate::resident::mlp::sound::MlpFwdExtras::h_op`].
    h_op: Vec<EvalClaim<E>>,
    x: Vec<EvalClaim<E>>,
    n1: Vec<EvalClaim<E>>,
    /// Per q-head; each list is the ALREADY-JOINED `{adjoint Q, P-close Q}` claim.
    q: Vec<Vec<EvalClaim<E>>>,
    /// Per kv group; likewise `{adjoint K, P-close Kᵀ…}`.
    k: Vec<Vec<EvalClaim<E>>>,
    v: Vec<Vec<EvalClaim<E>>>,
}

fn pick<'a>(on: bool, v: &'a [EvalClaim<E>]) -> &'a [EvalClaim<E>] {
    if on {
        v
    } else {
        &[]
    }
}

fn pick_lists<'a>(on: bool, v: &'a [Vec<EvalClaim<E>>]) -> &'a [Vec<EvalClaim<E>>] {
    if on {
        v
    } else {
        &[]
    }
}

/// Report every claim the composition did NOT discharge, so an accurate map of
/// what is bound can be READ OFF the returned claims instead of trusted to a doc
/// comment. With [`Joins::ALL`] and the chain on this pushes nothing.
fn collect_open(
    out: &mut Vec<(&'static str, EvalClaim<E>)>,
    joins: Joins,
    op: &LayerBwdOpen,
    chain: bool,
) {
    let mut one = |on: bool, name: &'static str, v: &[EvalClaim<E>]| {
        if !chain || !on {
            out.extend(v.iter().map(|c| (name, c.clone())));
        }
    };
    one(joins.xc, "mlp.xc", &op.xc);
    one(joins.normed, "mlp.normed", &op.normed);
    one(joins.gate, "mlp.gate", &op.gate);
    one(joins.silu, "mlp.silu", &op.silu);
    one(joins.up, "mlp.up", &op.up);
    one(joins.h_op, "mlp.h_op", &op.h_op);
    one(joins.x, "attn.x", &op.x);
    one(joins.n1, "attn.n1", &op.n1);
    for l in &op.q {
        one(joins.q, "Q", l);
    }
    for l in &op.k {
        one(joins.k, "K", l);
    }
    for l in &op.v {
        one(joins.v, "V", l);
    }
}

/// Every master of a layer in the CANONICAL order the ties, the openings and
/// [`TrainStepClaims::layer_masters`] all use.
fn layer_masters_canonical<'m, 'a>(lm: &'m LayerMasters<'a>) -> Vec<&'m Master<'a>> {
    lm.wq
        .iter()
        .chain(&lm.wo)
        .chain(&lm.wk)
        .chain(&lm.wv)
        .chain(std::iter::once(&lm.gate))
        .chain(std::iter::once(&lm.up))
        .chain(std::iter::once(&lm.down))
        .collect()
}

/// Variable count of the `i`-th master in the canonical order. Every attention
/// projection is `dm × dh` or `dh × dm` (same count); the three MLP weights are
/// `dm × dff` or `dff × dm`.
fn master_n_vars(i: usize, nq: usize, nkv: usize, nm: usize, nd: usize, nff: usize) -> usize {
    if i < 2 * nq + 2 * nkv {
        nm + nd
    } else {
        nm + nff
    }
}

/// **THE STEP'S OUTPUT, as claims.** One `(point, value, n_vars)` per master, in
/// the flat canonical order of [`master_commitments_flat`]: the tied embedding
/// first, then each layer's `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
///
/// These points and values are ALREADY in the statement and already absorbed:
/// the points are [`squeeze_wprime_points`]'s, the values are
/// [`TrainStepProof::eprime_at`] and [`TrainStepProof::wprime_ats`]. Nothing here
/// is new information: this function only reorders what the step publishes into
/// the order the chain's commitments are in, so both sides walk one list.
///
/// The two orders genuinely differ and that is the only subtlety: `wprime_ats`
/// walks a layer INTERLEAVED (`Wq₀,Wo₀,Wq₁,Wo₁,…`) because that is the order the
/// SGD splits are proven in, while the masters, their commitments and their ties
/// are GROUPED (`Wq…,Wo…,Wk…,Wv…`). Getting that mapping wrong would open the
/// right commitment at the wrong master's point, which no arity check would
/// catch: [`tests::the_output_claim_list_indexes_the_wprime_values_the_units_prove`]
/// pins it against the units' own claims.
fn output_claims(
    dims: InferenceDims,
    pts: &WPrimePoints,
    wprime_ats: &[E],
    eprime_at: E,
) -> Vec<(Vec<E>, E, usize)> {
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let (nm, nd, nff, nv) =
        (dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    // The TIED master's post-update value is `eprime_at`, at `pts.emb`. It is not
    // `wprime_ats[0]` or `[1]`: those are the SCATTER-side and HEAD-side halves
    // (`m − lr·g_scatter` and `m − lr·g_head`, the latter at the transposed
    // point), and the step's actual output is `m − lr·(g_scatter + g_head)` ,
    // which is exactly the `tie_eprime` check's subject.
    let mut out = vec![(pts.emb.clone(), eprime_at, nv + nm)];
    let per = 2 * nq + 2 * nkv + 3;
    for (l, pl) in pts.layers.iter().enumerate() {
        let base = 2 + l * per;
        let mut push = |pt: &Vec<E>, k: usize, i: usize| {
            out.push((pt.clone(), wprime_ats[k], master_n_vars(i, nq, nkv, nm, nd, nff)));
        };
        for h in 0..nq {
            push(&pl.wq[h], base + 2 * h, h);
        }
        for h in 0..nq {
            push(&pl.wo[h], base + 2 * h + 1, nq + h);
        }
        for g in 0..nkv {
            push(&pl.wk[g], base + 2 * nq + 2 * g, 2 * nq + g);
        }
        for g in 0..nkv {
            push(&pl.wv[g], base + 2 * nq + 2 * g + 1, 2 * nq + nkv + g);
        }
        let m = base + 2 * nq + 2 * nkv;
        push(&pl.gate, m, 2 * nq + 2 * nkv);
        push(&pl.up, m + 1, 2 * nq + 2 * nkv + 1);
        push(&pl.down, m + 2, 2 * nq + 2 * nkv + 2);
    }
    out
}

/// The multi-claim cast returns ONE in-claim replicated to the out-claim arity ,
/// every view is discharged at the SAME post-reveal `ρ`: so the master list
/// would otherwise carry that point once per view and open it once per view.
/// Collapse bit-identical duplicates; prover and verifier apply this identically
/// and it can only ever drop a duplicate. (The local copy of the units' own
/// helper, which is private to them.)
fn dedupe_claims(v: &mut Vec<EvalClaim<E>>) {
    let mut out: Vec<EvalClaim<E>> = Vec::with_capacity(v.len());
    for c in v.drain(..) {
        if !out.iter().any(|o| o.point == c.point && o.value == c.value) {
            out.push(c);
        }
    }
    *v = out;
}

fn tie_reveal_bytes(d: &crate::cast::ChainedMultiDischarge<Fp8>) -> usize {
    match d {
        crate::cast::ChainedMultiDischarge::Reveal(p) => {
            p.revealed.len() * crate::cast::reveal_record_len::<Fp8>()
        }
        crate::cast::ChainedMultiDischarge::LogupFixed { .. } => 0,
    }
}

fn softmax_publics(cap: &LayerCapture) -> Vec<u32> {
    cap.attn_cap.heads.iter().map(|h| h.num_frac).collect()
}

/// Everything the prover needs beyond the witness: the two Ligero prover states
/// the composition itself opens (the `x_final` and `x0` activation anchors) and
/// the join policy.
pub struct TrainStepProverAnchors<'a> {
    pub x_final: &'a LigeroProverState<B>,
    /// The committed `x0` anchor the FORWARD chain lands on.
    pub x0: &'a LigeroProverState<B>,
    /// The prover states behind [`TrainStepCommitments::next`], same flat
    /// canonical order. `Some` exactly when that field is `Some`.
    ///
    /// In a real chain these are step `t+1`'s own master prover states: the
    /// caller builds the next step's masters from `W'`, hands the states here and
    /// the roots to `commitments.next`, and step `t+1` reuses both. Nothing is
    /// committed twice.
    pub next: Option<Vec<&'a LigeroProverState<B>>>,
}

/// Prove a whole-model resident SGD step, soundly.
#[allow(clippy::too_many_arguments)]
pub fn prove_train_step_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    bwd: &[LayerBwd],
    hb: &HeadBwd,
    emb_master: &Master<'_>,
    anchors: &TrainStepProverAnchors<'_>,
    layer_masters: &[LayerMasters<'_>],
    commitments: &TrainStepCommitments,
    joins: Joins,
    t: &mut Transcript,
) -> (TrainStepClaims, TrainStepProof) {
    prove_train_step_forged(
        p, pcs, setup, fwd, bwd, hb, emb_master, anchors, layer_masters, commitments, joins, t,
        Forge::default(),
    )
}

/// [`prove_train_step_sound`] with the lying-prover hooks exposed. PRIVATE.
#[allow(clippy::too_many_arguments)]
fn prove_train_step_forged(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    bwd: &[LayerBwd],
    hb: &HeadBwd,
    emb_master: &Master<'_>,
    anchors: &TrainStepProverAnchors<'_>,
    layer_masters: &[LayerMasters<'_>],
    commitments: &TrainStepCommitments,
    joins: Joins,
    t: &mut Transcript,
    forge: Forge,
) -> (TrainStepClaims, TrainStepProof) {
    assert!(
        !p.is_timing_only(),
        "the sound resident training step cannot run under ZKML_TIMING_ONLY: every \
         O(2ⁿ) mirror would be an empty placeholder"
    );
    let dims = setup.dims;
    let (s, dm, voc) = (dims.s(), dims.dm(), dims.vocab());
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let lr = setup.lr;

    let _rg = crate::profile::region("prv.0-2 metadata+W'");

    let leaves: Vec<LayerLeafFracs> = crate::profile::timed("hst.leaf_fracs", || {
        setup.layers.iter().map(layer_fp8_leaf_fracs).collect()
    });
    // LYING PROVER: `forge.tokens` publishes a commitment to a batch this step
    // did not consume, and absorbs it, so the transcript is consistent with the
    // lie and the only thing wrong is the statement.
    let declared_tokens = forge.tokens.unwrap_or_else(|| setup.tokens.commitment(setup.step));
    let declared_fracs: Vec<DeclaredLayerFracs> =
        fwd.caps.iter().map(declared_layer_fracs).collect();
    absorb_train_public_metadata(
        setup.step, &declared_tokens, setup.x0_frac, setup.lr, &declared_fracs,
        &leaves, &fwd.attn_rms, &fwd.mlp_rms, &fwd.head_rms, t,
    );

    crate::profile::mem_mark("prove: 0 exponent binding");
    // ---- 1. seed (obligation 1) and squeeze the W' points (obligation 2) ----
    seed_transcript(pcs, commitments, t);
    let pts = squeeze_wprime_points(dims, t);
    let rho_t = transpose_point(&pts.emb, nm); // unembedding layout

    crate::profile::mem_mark("prove: 1 seed + W' points");

    let unemb_field = unembed_field(setup.emb_fp8, dims);
    let onehot_rows =
        crate::profile::timed("hst.onehot_rows", || embed::onehot_rows(setup.tokens.ids, nv));
    let onehot_dev = p.upload_base(&onehot_rows);
    let grad_x0_dev = p.upload_base(&bwd[0].grad_x_h);
    let grad_emb_dev = embed::scatter_grad_emb(p, &grad_x0_dev, setup.tokens.ids, ns, nm, nv);
    let grad_unemb_dev = p.upload_base(&hb.grad_w_unemb);

    let m_at = crate::profile::timed("hst.master_eval", || {
        crate::sumcheck_ext::eval_base_at_ext(emb_master.wide(), &pts.emb)
    });
    let g_scatter = reduce::eval_claim(p, &grad_emb_dev, nv, nm, &pts.emb);
    let g_head = reduce::eval_claim(p, &grad_unemb_dev, nm, nv, &rho_t);
    let lr_e = crate::goldilocks::lift(lr);
    let v_scatter = m_at - lr_e * g_scatter;
    let v_head = m_at - lr_e * g_head;
    let mut eprime_at = v_scatter + v_head - m_at; // = m − lr·(g_s + g_h)
    if let Some(d) = forge.eprime {
        eprime_at += d; // LYING PROVER: publish a different post-update `E`.
    }

    let _rg2 = crate::profile::region("prv.2 W' values");
    let mut wprime_ats: Vec<E> = vec![v_scatter, v_head];
    for (l, lm) in layer_masters.iter().enumerate() {
        let lb = &bwd[l];
        let pl = &pts.layers[l];
        for h in 0..nq {
            wprime_ats.push(wprime_at(p, &lm.wq[h], &lb.attn_out.grad_wq[h], nm, nd, &pl.wq[h], lr));
            wprime_ats.push(wprime_at(p, &lm.wo[h], &lb.attn_out.grad_wo[h], nd, nm, &pl.wo[h], lr));
        }
        for g in 0..nkv {
            wprime_ats.push(wprime_at(p, &lm.wk[g], &lb.attn_out.grad_wk[g], nm, nd, &pl.wk[g], lr));
            wprime_ats.push(wprime_at(p, &lm.wv[g], &lb.attn_out.grad_wv[g], nm, nd, &pl.wv[g], lr));
        }
        wprime_ats.push(wprime_dev(p, &lm.gate, &lb.mlp.grad_wgate, nm, nff, &pl.gate, lr));
        wprime_ats.push(wprime_dev(p, &lm.up, &lb.mlp.grad_wup, nm, nff, &pl.up, lr));
        wprime_ats.push(wprime_dev(p, &lm.down, &lb.mlp.grad_wdown, nff, nm, &pl.down, lr));
    }
    if let Some((i, d)) = forge.wprime {
        wprime_ats[i] += d; // LYING PROVER: publish a different post-update weight.
    }
    absorb_ext(t, &wprime_ats);
    absorb_ext(t, std::slice::from_ref(&eprime_at));
    drop(_rg2);
    drop(_rg);

    crate::profile::mem_mark("prove: 2 W' values");
    // ---- 3. the embedding scatter (T13), tied-fold half A ----
    let _rg = crate::profile::region("prv.3 embed_scatter");
    let (emb_master_s, grad_x0_claim, _oh, embed_proof) = embed::prove_embed_scatter_sound(
        p,
        &onehot_dev,
        &grad_x0_dev,
        &grad_emb_dev,
        lr,
        ns,
        nm,
        nv,
        &EvalClaim { point: pts.emb.clone(), value: v_scatter },
        t,
    );

    crate::profile::mem_mark("prove: 3 embedding scatter");

    drop(_rg);
    let _rg = crate::profile::region("prv.4 passA layers bwd");
    let mut claim = grad_x0_claim.clone();
    let mut layer_proofs = Vec::with_capacity(dims.n_layers);
    let mut layer_sgd_masters: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_views: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_open: Vec<LayerBwdOpen> = Vec::with_capacity(dims.n_layers);
    let mut forward_open: Vec<(&'static str, EvalClaim<E>)> = Vec::new();
    let mut reveal_bytes = 0usize;

    for l in 0..dims.n_layers {
        let lb = &bwd[l];
        let cap = &fwd.caps[l];
        let pl = &pts.layers[l];
        let adims = AttnDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };

        // (a) residual split: grad_x = grad_x2 + attn.grad_x. The reveal is
        // evaluated resident, then handed to the SHARED split (the verifier's own
        // routine: it only absorbs and subtracts), so the forged value and the
        // absorbed value are the same object by construction.
        let mut attn_split_at = reduce::eval_claim(p, &lb.attn.grad_x, ns, nm, &claim.point);
        if let Some((_, d)) = forge.attn_split.filter(|&(ll, _)| ll == l) {
            attn_split_at += d; // LYING PROVER: split the residual elsewhere.
        }
        let (gx2_a, attn_in) = reduce::verify_split_sum_claim(&claim, attn_split_at, t);

        // (b) the attention backward-SGD half (T11)
        let fwd_acts = attn_bwd::AttnBwdFwdActs {
            x: &cap.x,
            n1: &cap.attn_cap.n1_op,
            q: &lb.q_dev,
            p: &lb.p_dev,
            k: &lb.k_dev,
            v: &lb.v_dev,
        };
        let wvirt = attn_bwd::AttnWeightsVirtual {
            wq: &lb.wq_dev, wo: &lb.wo_dev, wk: &lb.wk_dev, wv: &lb.wv_dev,
        };
        let pubp = attn_bwd::AttnBwdPublic {
            dims: adims,
            rms: &fwd.attn_rms[l],
            rope_c: &cap.attn_cap.rope_c,
            rope_s: &cap.attn_cap.rope_s,
            half: (nd as u32) / 2,
            s_wq: 0, s_wo: 0, s_wk: 0, s_wv: 0,
            // Code-space path: no operand division either: see the matching
            // `s_a_n1: 0` on this module's `AttnBwdSaved`.
            s_a_n1: 0,
        };
        let base = 2 + l * (2 * nq + 2 * nkv + 3);
        let wprime = attn_bwd::AttnWPrimeClaims {
            wq: (0..nq)
                .map(|h| EvalClaim { point: pl.wq[h].clone(), value: wprime_ats[base + 2 * h] })
                .collect(),
            wo: (0..nq)
                .map(|h| EvalClaim { point: pl.wo[h].clone(), value: wprime_ats[base + 2 * h + 1] })
                .collect(),
            wk: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wk[g].clone(),
                    value: wprime_ats[base + 2 * nq + 2 * g],
                })
                .collect(),
            wv: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wv[g].clone(),
                    value: wprime_ats[base + 2 * nq + 2 * g + 1],
                })
                .collect(),
        };

        let _rg4 = crate::profile::region("prv.4b attn SGD splits");
        let (mut sgd_wo, mut sgd_wq) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        let (mut m_wo_sgd, mut m_wq_sgd) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        let (mut gw_o, mut gw_q) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        for h in 0..nq {
            let (m_o, g_o, pr_o) =
                reduce::sgd_reduce(p, &lb.attn.heads[h].grad_wo, lr, nd, nm, &wprime.wo[h], t);
            let (m_q, g_q, pr_q) =
                reduce::sgd_reduce(p, &lb.attn.heads[h].grad_wq, lr, nm, nd, &wprime.wq[h], t);
            m_wo_sgd.push(m_o);
            gw_o.push(g_o);
            sgd_wo.push(pr_o);
            m_wq_sgd.push(m_q);
            gw_q.push(g_q);
            sgd_wq.push(pr_q);
        }
        let (mut sgd_wk, mut sgd_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        let (mut m_wk_sgd, mut m_wv_sgd) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        let (mut gw_k, mut gw_v) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        for g in 0..nkv {
            let (m_k, g_k, pr_k) =
                reduce::sgd_reduce(p, &lb.attn.groups[g].grad_wk, lr, nm, nd, &wprime.wk[g], t);
            let (m_v, g_v, pr_v) =
                reduce::sgd_reduce(p, &lb.attn.groups[g].grad_wv, lr, nm, nd, &wprime.wv[g], t);
            m_wk_sgd.push(m_k);
            gw_k.push(g_k);
            sgd_wk.push(pr_k);
            m_wv_sgd.push(m_v);
            gw_v.push(g_v);
            sgd_wv.push(pr_v);
        }
        drop(_rg4);
        let a_grad_w = attn_bwd::AttnGradWClaims { wq: gw_q, wo: gw_o, wk: gw_k, wv: gw_v };
        let _rg4 = crate::profile::region("prv.4c attn adjoint");
        let (a_claims, a_proof) = attn_bwd::prove_attn_bwd_adjoint_sound(
            p, &fwd_acts, &lb.attn, &wvirt, &lb.grad_x2, &pubp, &attn_in, &a_grad_w, t,
        );
        reveal_bytes += a_proof.reveal_bytes;
        drop(_rg4);

        // (c) close every `P` anchor FORWARD (obligation 8), then join Q / Kᵀ.
        let _rg4 = crate::profile::region("prv.4d P-close + QK joins");
        let group = nq / nkv;
        let mut p_close = Vec::with_capacity(nq);
        let mut q_close: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
        let mut kt_close: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
        for h in 0..nq {
            let g = h / group;
            let (q_c, kt_c, pr) = prove_p_forward_close(p, cap, h, g, dims, &a_claims.p[h], t);
            p_close.push(pr);
            q_close.push(q_c);
            kt_close[g].push(EvalClaim {
                point: transpose_point(&kt_c.point, ns),
                value: kt_c.value,
            });
        }
        let mut q_join = Vec::with_capacity(nq);
        let mut q_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nq);
        for h in 0..nq {
            let (c, pr) = reduce::batch_claims(
                p, &lb.q_dev[h], ns + nd, &[a_claims.q[h].clone(), q_close[h].clone()], t,
            );
            q_join.push(pr);
            q_open.push(vec![c]);
        }
        let mut k_join = Vec::with_capacity(nkv);
        let mut k_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nkv);
        for g in 0..nkv {
            let mut cs = vec![a_claims.k[g].clone()];
            cs.extend(kt_close[g].iter().cloned());
            let (c, pr) = reduce::batch_claims(p, &lb.k_dev[g], ns + nd, &cs, t);
            k_join.push(pr);
            k_open.push(vec![c]);
        }

        drop(_rg4);
        // (d) join the two grad_x2 claims
        let _rg4 = crate::profile::region("prv.4e MLP half");
        let (gx2, x2_batch) = reduce::batch_claims(
            p, &lb.grad_x2, ns + nm, &[gx2_a, a_claims.grad_attn.clone()], t,
        );

        // (e) residual split: grad_x2 = grad_x3 + mlp.grad_xc
        let mlp_split_at = reduce::eval_claim(p, &lb.mlp.grad_xc, ns, nm, &gx2.point);
        let (gx3_a, mlp_in) = reduce::split_sum_claim(p, &lb.mlp.grad_xc, ns, nm, &gx2, t);
        debug_assert_eq!(mlp_in.value, mlp_split_at);

        // (f) the MLP backward-SGD half (T8)
        let mdims = mlp::MlpHalfDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff };
        let wv_mlp = mlp::MlpHalfWeightsVirtual {
            gate: &lb.gate_dev, up: &lb.up_dev, down: &lb.down_dev,
        };
        let mbase = base + 2 * nq + 2 * nkv;
        let mwprime = mlp::MlpWPrimeClaims {
            gate: EvalClaim { point: pl.gate.clone(), value: wprime_ats[mbase] },
            up: EvalClaim { point: pl.up.clone(), value: wprime_ats[mbase + 1] },
            down: EvalClaim { point: pl.down.clone(), value: wprime_ats[mbase + 2] },
        };

        let (master_down_sgd, gwd, sgd_down) =
            reduce::sgd_reduce(p, &lb.mlp.grad_wdown, lr, nff, nm, &mwprime.down, t);
        let (master_gate_sgd, gwg, sgd_gate) =
            reduce::sgd_reduce(p, &lb.mlp.grad_wgate, lr, nm, nff, &mwprime.gate, t);
        let (master_up_sgd, gwu, sgd_up) =
            reduce::sgd_reduce(p, &lb.mlp.grad_wup, lr, nm, nff, &mwprime.up, t);
        let m_grad_w = mlp::MlpGradWClaims { gate: gwg, up: gwu, down: gwd };

        let mlp_fwd_for_bwd = lb.fab_mlp.as_ref().unwrap_or(&cap.mlp);
        let (m_claims, m_proof) = mlp::prove_mlp_bwd_adjoint_sound(
            p, mlp_fwd_for_bwd, &lb.mlp, &wv_mlp, &lb.grad_x3, &fwd.mlp_rms[l], mdims, &mlp_in,
            &m_grad_w, t,
        );
        reveal_bytes += m_proof.reveal_bytes;

        // (g) join the two grad_x3 claims → the next layer's grad_x claim
        let (gx3, x3_batch) = reduce::batch_claims(
            p, &lb.grad_x3, ns + nm, &[gx3_a, m_claims.grad_out.clone()], t,
        );
        claim = gx3;
        drop(_rg4);

        // The SGD split's master claim, and the backward's fp8 view, per master,
        // in the CANONICAL order `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
        let mut sgd_masters: Vec<EvalClaim<E>> = Vec::new();
        sgd_masters.extend(m_wq_sgd);
        sgd_masters.extend(m_wo_sgd);
        sgd_masters.extend(m_wk_sgd);
        sgd_masters.extend(m_wv_sgd);
        sgd_masters.push(master_gate_sgd);
        sgd_masters.push(master_up_sgd);
        sgd_masters.push(master_down_sgd);
        layer_sgd_masters.push(sgd_masters);

        let mut views: Vec<EvalClaim<E>> = Vec::new();
        views.extend(a_claims.wq.iter().cloned());
        views.extend(a_claims.wo.iter().cloned());
        views.extend(a_claims.wk.iter().cloned());
        views.extend(a_claims.wv.iter().cloned());
        views.push(m_claims.wgate.clone());
        views.push(m_claims.wup.clone());
        views.push(m_claims.wdown.clone());
        layer_bwd_views.push(views);

        layer_bwd_open.push(LayerBwdOpen {
            xc: vec![m_claims.xc.clone()],
            normed: vec![m_claims.normed.clone()],
            gate: vec![m_claims.gate.clone()],
            silu: vec![m_claims.silu.clone()],
            up: vec![m_claims.up.clone()],
            h_op: vec![m_claims.h_op.clone()],
            x: vec![a_claims.x.clone()],
            n1: vec![a_claims.n1.clone()],
            q: q_open,
            k: k_open,
            v: a_claims.v.iter().map(|c| vec![c.clone()]).collect(),
        });

        layer_proofs.push(LayerTrainProof {
            attn_split_at, sgd_wo, sgd_wq, sgd_wk, sgd_wv, attn: a_proof, p_close, q_join, k_join,
            x2_batch, mlp_split_at, sgd_down, sgd_gate, sgd_up, mlp: m_proof, x3_batch,
        });
    }

    crate::profile::mem_mark("prove: 4 PASS A layer backward");
    // ---- 5. the head (T12), tied-fold half B ----
    drop(_rg);
    let _rg = crate::profile::region("prv.5 head");
    let _rg5 = crate::profile::region("prv.5a head operand prep");
    let x_final_dev = p.upload_base(&fwd.x_final);
    let nf_dev = p.upload_base(&fwd.nf);
    let gnf_dev = p.upload_base(&hb.grad_nf);
    let glp_dev = p.upload_base(&hb.grad_logits_prod);
    let unemb_dev = p.upload_base_owned(unemb_field);

    let unemb_master_dev = p.upload_base_owned(crate::profile::timed("hst.unemb_transpose", || {
        transpose_rowmajor(emb_master.wide(), voc, dm)
    }));
    let unemb_master: &[B] = unemb_master_dev.host_view();
    let unemb_fp8: Vec<Fp8> = crate::profile::timed("hst.unemb_transpose", || {
        transpose_rowmajor(emb_master.fp8, voc, dm)
    });
    let logits_dev = p.upload_base(&fwd.logits);
    let hpub = head::HeadBwdPublic {
        dims: head::HeadBwdDims { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv },
        rms: fwd.head_rms,
        lr,
        s_w: 0,
        master_frac: setup.master_frac,
        token_ids: setup.tokens.ids,
        sum_exp_int: &hb.sum_exp_int,
        sum_exp_field: &hb.sum_exp_field,
        softmax_frac: setup.softmax_frac,
        tables: &hb.tables,

        fuse_tie: false,
    };
    let hwit = head::HeadBwdWitness {
        x_final: &x_final_dev,
        nf: &nf_dev,
        grad_nf: &gnf_dev,
        grad_logits_prod: &glp_dev,
        wunemb_fp8: &unemb_dev,
        wunemb_fp8_vals: &unemb_fp8,
        master_unemb: &unemb_master_dev,
        grad_w_unemb: &grad_unemb_dev,
        logits_real: &logits_dev,
    };
    drop(_rg5);
    let _rg5 = crate::profile::region("prv.5b head proof");
    let hout = head::prove_head_bwd_sgd_sound(
        p, &hwit, &hpub, &claim, &EvalClaim { point: rho_t.clone(), value: v_head }, t,
    );
    reveal_bytes += hout.proof.reveal_bytes;
    drop(_rg5);
    drop(_rg);

    crate::profile::mem_mark("prove: 5 head (T12)");

    let mut fwd_proofs: Option<Vec<crate::resident::layer_sound::LayerProof>> = None;
    let mut layer_fwd_views: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); dims.n_layers];
    let mut x0_claim_out: Option<EvalClaim<E>> = None;
    let mut x0_open: Option<LigeroProofExt> = None;
    let _rg = crate::profile::region("prv.6 passC fwd chain");
    if joins.chain {
        let ldims = crate::resident::layer_sound::LayerDims {
            n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff,
        };
        let ahdims = crate::resident::attn::sound::AttnHalfDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };
        let mut fclaim = hout.x_final_claim.clone();
        let mut proofs = Vec::with_capacity(dims.n_layers);
        for l in (0..dims.n_layers).rev() {
            let lb = &bwd[l];
            let cap = &fwd.caps[l];
            let lp = &layer_proofs[l];
            let op = &layer_bwd_open[l];
            // LYING PROVER: a forward chain over an untied `Wgate`.
            let gate_forged = forge.fwd_gate.filter(|&(ll, _)| ll == l).map(|(_, d)| {
                let mut h = p.materialize(&lb.gate_dev);
                h[0] += d;
                p.upload_base(&h)
            });
            let gate_fwd = gate_forged.as_ref().unwrap_or(&lb.gate_dev);
            let mlp_w = mlp::MlpHalfWeightsVirtual {
                gate: gate_fwd, up: &lb.up_dev, down: &lb.down_dev,
            };
            let attn_w = attn_bwd::AttnWeightsVirtual {
                wq: &lb.wq_dev, wo: &lb.wo_dev, wk: &lb.wk_dev, wv: &lb.wv_dev,
            };
            // The row scales the forward is held to are the CERTIFIED ones: the
            // scalars the backward's own d-RMSNorm reveal pins to the very buffer
            // this chain normalizes: not a trusted public vector. That is the
            // pattern T12 already uses for the head (`certified_rf`), and it is
            // what makes obligation 7's certificate bind BOTH directions.
            let attn_rf = head::certified_rf(&lp.attn.drms, &fwd.attn_rms[l])
                .expect("prover's own attn RmsNormParams must be admissible");
            let mlp_rf = head::certified_rf(&lp.mlp.drms, &fwd.mlp_rms[l])
                .expect("prover's own mlp RmsNormParams must be admissible");
            let num_fracs = softmax_publics(cap);
            let pubattn = crate::resident::attn::sound::public_params(
                &cap.attn_cap, ahdims, &attn_rf, cap.x_frac, &num_fracs,
            );
            let extras = crate::resident::layer_sound::LayerFwdExtras {
                mlp: mlp::MlpFwdExtras {
                    // TRAINING never takes the committed row-scale arm: it does
                    // not carry inference row scales at all: it CERTIFIES its
                    // own off the backward's d-RMSNorm reveal.
                    rowscale: None,
                    xc: pick(joins.xc, &op.xc),
                    normed: pick(joins.normed, &op.normed),
                    gate: pick(joins.gate, &op.gate),
                    silu: pick(joins.silu, &op.silu),
                    up: pick(joins.up, &op.up),
                    h_op: pick(joins.h_op, &op.h_op),

                    hide_activations: false,
                },
                attn: crate::resident::attn::sound::AttnFwdExtras {
                    x: pick(joins.x, &op.x),
                    n1: pick(joins.n1, &op.n1),
                    q: pick_lists(joins.q, &op.q),
                    k: pick_lists(joins.k, &op.k),
                    v: pick_lists(joins.v, &op.v),
                },
            };
            let (fc, fp) = crate::resident::layer_sound::prove_layer_sound_general(
                p, pcs, cap, &mlp::MlpWeightSide::Virtual(&mlp_w),
                &crate::resident::attn::sound::AttnWeightSide::Virtual(&attn_w), &pubattn,
                &mlp_rf, ldims, &fclaim, &extras, t,
            );
            reveal_bytes += fp.reveal_bytes();
            fclaim = fc.x.clone();
            let mut v: Vec<EvalClaim<E>> = Vec::new();
            v.extend(fc.attn.wq.iter().cloned());
            v.extend(fc.attn.wo.iter().cloned());
            v.extend(fc.attn.wk.iter().cloned());
            v.extend(fc.attn.wv.iter().cloned());
            v.push(fc.mlp.wgate.clone());
            v.push(fc.mlp.wup.clone());
            v.push(fc.mlp.wdown.clone());
            layer_fwd_views[l] = v;
            proofs.push(fp);
        }
        // The chain has landed on `x0`: open the committed anchor.
        let (v0, o0) = pcs.open_ext(anchors.x0, &fclaim.point, t);
        debug_assert_eq!(v0, fclaim.value, "x0 anchor opening must reproduce the chained claim");
        x0_claim_out = Some(fclaim);
        x0_open = Some(o0);
        fwd_proofs = Some(proofs);
    }
    // Whatever a switched-off join left unbound is REPORTED, not dropped.
    for op in &layer_bwd_open {
        collect_open(&mut forward_open, joins, op, joins.chain);
    }
    drop(_rg);

    let _rg = crate::profile::region("prv.6b embed gather");
    let mut head_views = hout.fp8_views.clone();
    let mut gather = None;
    if joins.embed_gather {
        let x0c = x0_claim_out
            .clone()
            .expect("Joins::embed_gather requires the forward chain (it reduces its x0 claim)");
        let (onehot_claim, e_view, gp) = crate::profile::timed("train.embed_gather", || {
            reduce::matmul_reduce_bt(p, &onehot_dev, &unemb_dev, ns, nv, nm, &x0c, t)
        });
        debug_assert_eq!(
            onehot_claim.value,
            embed::public_onehot_eval(setup.tokens.ids, ns, nv, &onehot_claim.point),
            "the gather's one-hot operand must be the PUBLIC one-hot of the token ids"
        );
        head_views.push(e_view);
        gather = Some(gp);
    }

    drop(_rg);
    let _rg = crate::profile::region("prv.6c head master tie");
    let (head_tie_claims, head_tie) = crate::profile::timed("train.head_master_tie", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(
            unemb_master, &unemb_fp8, nm + nv, setup.master_frac, &head_views, t,
        )
    });
    // The TIED master's fused tie. Counted into the master-tie term, not the
    // general reveal pool: it is one of the `master_tensors` the projection
    // counts (`E`, the largest tensor in the model).
    let mut tie_bytes = (dm * voc) * crate::cast::reveal_record_len::<Fp8>();

    crate::profile::mem_mark("prove: 6 PASS C forward chain");

    drop(_rg);
    let _rg = crate::profile::region("prv.7 passD ties+opens");
    let mut layer_master_claims: Vec<Vec<Vec<EvalClaim<E>>>> = Vec::with_capacity(dims.n_layers);
    let mut ties: Vec<Vec<MasterTie>> = Vec::with_capacity(dims.n_layers);
    for l in 0..dims.n_layers {
        let ms = layer_masters_canonical(&layer_masters[l]);
        let mut lists: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(ms.len());
        let mut lt: Vec<MasterTie> = Vec::with_capacity(ms.len());
        for (i, m) in ms.iter().enumerate() {
            let n_vars = master_n_vars(i, nq, nkv, nm, nd, nff);
            let mut views = vec![layer_bwd_views[l][i].clone()];
            if joins.chain {

                assert_eq!(
                    layer_fwd_views[l].len(),
                    ms.len(),
                    "layer {l}: the forward chain must produce one fp8 view per master"
                );
                views.push(layer_fwd_views[l][i].clone());
            }
            let (mut list, cast) = crate::cast::prove_chained_multi_ext_maybe_logup::<Fp8>(
                m.wide(), &m.fp8, n_vars, setup.master_frac, &views, t,
            );
            dedupe_claims(&mut list);
            list.push(layer_sgd_masters[l][i].clone());
            tie_bytes += tie_reveal_bytes(&cast);
            let opens: Vec<LigeroProofExt> = list
                .iter()
                .map(|c| {
                    let (v, o) = pcs.open_ext(&m.prover, &c.point, t);
                    debug_assert_eq!(v, c.value, "master opening must reproduce the claim");
                    o
                })
                .collect();
            lists.push(list);
            lt.push(MasterTie { cast, opens });
        }
        layer_master_claims.push(lists);
        ties.push(lt);
    }
    reveal_bytes += tie_bytes;
    drop(_rg);
    let _rg = crate::profile::region("prv.8 emb opens");

    crate::profile::mem_mark("prove: 7 PASS D layer master ties");
    // ---- 8. the tied master's claim list: the scatter's + every head-side claim
    //         (transposed into the embedding layout) ----
    // The head side is now the DEFERRED tie's claims plus T12's SGD split; under
    // `embed_gather` the tie's list also discharges the `E_fp8` gather view, so
    // the committed master is opened at the point that binds `x0` too.
    let mut emb_claims = vec![emb_master_s.clone()];
    for c in head_tie_claims.iter().chain(&hout.master_claims) {
        let e = EvalClaim { point: transpose_point(&c.point, nv), value: c.value };
        if !emb_claims.iter().any(|o| o.point == e.point && o.value == e.value) {
            emb_claims.push(e);
        }
    }
    let emb_opens: Vec<LigeroProofExt> = emb_claims
        .iter()
        .map(|c| {
            let (v, o) = pcs.open_ext(&emb_master.prover, &c.point, t);
            debug_assert_eq!(v, c.value, "tied master opening must reproduce the claim");
            o
        })
        .collect();
    let (xv, x_final_open) = pcs.open_ext(anchors.x_final, &hout.x_final_claim.point, t);
    debug_assert_eq!(xv, hout.x_final_claim.value, "x_final anchor opening");
    crate::profile::mem_mark("prove: 8 tied master opens");

    let next_opens: Vec<LigeroProofExt> = match &anchors.next {
        None => Vec::new(),
        Some(states) => crate::profile::timed("prv.chain_opens", || {
            let outs = output_claims(dims, &pts, &wprime_ats, eprime_at);
            assert_eq!(
                states.len(),
                outs.len(),
                "one post-update prover state per master, in output_claims order"
            );
            states
                .iter()
                .zip(&outs)
                .map(|(st, (pt, _, _))| pcs.open_ext(st, pt, t).1)
                .collect()
        }),
    };

    let _ = (s, dm);
    drop(_rg);
    (
        TrainStepClaims {
            emb_master: emb_claims,
            x_final: hout.x_final_claim.clone(),
            layer_masters: layer_master_claims,
            forward_open,
            x0: x0_claim_out,
            grad_x0: grad_x0_claim,
        },
        TrainStepProof {
            wprime_ats,
            eprime_at,
            embed: embed_proof,
            layers: layer_proofs,
            head: hout.proof,
            forward: fwd_proofs,
            x0_open,
            gather,
            head_tie,
            ties,
            emb_opens,
            x_final_open,
            next_opens,
            reveal_bytes,
            master_tie_bytes: tie_bytes,
        },
    )
}

fn absorb_ext(t: &mut Transcript, v: &[E]) {
    let flat: Vec<B> = v.iter().flat_map(crate::goldilocks::ext_coords).collect();
    t.absorb_field_elements(&flat);
}

fn wprime_at(
    p: &mut GpuPipeline,
    m: &Master<'_>,
    grad: &[B],
    nr: usize,
    nc: usize,
    point: &[E],
    lr: B,
) -> E {
    let g = p.upload_base(grad);
    let gv = reduce::eval_claim(p, &g, nr, nc, point);
    let mv = crate::profile::timed("hst.master_eval", || {
        crate::sumcheck_ext::eval_base_at_ext(m.wide(), point)
    });
    mv - crate::goldilocks::lift(lr) * gv
}

fn wprime_dev(
    p: &mut GpuPipeline,
    m: &Master<'_>,
    grad: &DeviceResident<B>,
    nr: usize,
    nc: usize,
    point: &[E],
    lr: B,
) -> E {
    let gv = reduce::eval_claim(p, grad, nr, nc, point);
    let mv = crate::profile::timed("hst.master_eval", || {
        crate::sumcheck_ext::eval_base_at_ext(m.wide(), point)
    });
    mv - crate::goldilocks::lift(lr) * gv
}

fn transpose_rowmajor<T: Copy + Send + Sync>(v: &[T], rows: usize, cols: usize) -> Vec<T> {
    use rayon::prelude::*;
    assert_eq!(v.len(), rows * cols, "transpose shape");
    let mut out = v.to_vec();
    out.par_chunks_mut(rows).enumerate().for_each(|(c, dst)| {
        for (r, o) in dst.iter_mut().enumerate() {
            *o = v[r * cols + c];
        }
    });
    out
}

// ---------------------------------------------------------------------------
// The verifier.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct VerifyPolicy {
    /// Refuse anything but [`Joins::ALL`].
    pub require_all_joins: bool,
    /// Refuse `lr == 0`, a NEGATIVE `lr` (a proven gradient-ascent step: see
    /// [`lr_is_wellformed`]), and any `lr` that is not an exact dyadic at
    /// [`TrainStepPublic::lr_frac`].
    pub require_wellformed_lr: bool,

    pub require_chain: bool,
}

impl VerifyPolicy {
    /// THE PROTOCOL. What [`verify_train_step_sound`] enforces.
    pub const PROTOCOL: VerifyPolicy =
        VerifyPolicy { require_all_joins: true, require_wellformed_lr: true, require_chain: false };
    /// [`Self::PROTOCOL`] plus the cross-step link: the step must commit its
    /// output weights, so that [`chains`] has something to compare. **This is
    /// what a run-level verifier must use**; every link of the chain it checks
    /// with `chains`, and both ends against the published anchors.
    pub const CHAINED: VerifyPolicy =
        VerifyPolicy { require_all_joins: true, require_wellformed_lr: true, require_chain: true };
    /// A NAMED WEAKER MODE: every statement-level policy check off.
    ///
    /// This is NOT the protocol and a caller reaching for it is opting out of it
    /// explicitly. It exists so the mutation gates can run the arm that shows a
    /// rejection came from the policy and not from an incidental transcript
    /// divergence, and so the pre-obligation-5 [`Joins::NO_CHAIN`] differentials
    /// stay runnable.
    pub const WEAKER_UNCHECKED: VerifyPolicy =
        VerifyPolicy { require_all_joins: false, require_wellformed_lr: false, require_chain: false };
}

fn lr_is_wellformed(lr: B, lr_frac: u32) -> bool {
    if lr == B::from(0u64) {
        return false;
    }
    match crate::wide::decompose_exact_dyadic::<B>(lr, lr_frac, crate::scale::MANTISSA_BITS) {
        Some((is_negative, _)) => !is_negative,
        None => false,
    }
}

/// Verify a whole-model resident SGD step, standalone: it re-derives every
/// challenge from its own transcript and takes nothing from the prover but
/// [`TrainStepProof`] and the PUBLIC parameters.
///
/// Enforces [`VerifyPolicy::PROTOCOL`] on the public parameters first: see that
/// type for what used to be prose here and is now a check.
pub fn verify_train_step_sound(
    pcs: &LigeroPcs,
    c: &TrainStepCommitments,
    pubp: &TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    t: &mut Transcript,
    proof: &TrainStepProof,
) -> Option<TrainStepClaims> {
    verify_train_step_sound_with_policy(pcs, c, pubp, tokens, t, proof, VerifyPolicy::PROTOCOL)
}

/// [`verify_train_step_sound`] with the statement-level policy made explicit.
///
/// Passing anything but [`VerifyPolicy::PROTOCOL`] runs a WEAKER protocol. It is
/// a separate, named entry point precisely so that is a deliberate act at a call
/// site a reviewer can grep for.
pub fn verify_train_step_sound_with_policy(
    pcs: &LigeroPcs,
    c: &TrainStepCommitments,
    pubp: &TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    t: &mut Transcript,
    proof: &TrainStepProof,
    policy: VerifyPolicy,
) -> Option<TrainStepClaims> {
    if policy.require_all_joins && !pubp.joins.is_all() {
        if std::env::var("T14_TRACE").is_ok() {
            eprintln!("[T14_TRACE] policy: joins are not Joins::ALL ({:?})", pubp.joins);
        }
        return None;
    }
    if policy.require_wellformed_lr && !lr_is_wellformed(pubp.lr, pubp.lr_frac) {
        if std::env::var("T14_TRACE").is_ok() {
            eprintln!(
                "[T14_TRACE] policy: lr is zero or not an exact dyadic at lr_frac={}",
                pubp.lr_frac
            );
        }
        return None;
    }
    if policy.require_chain && c.next.is_none() {
        if std::env::var("T14_TRACE").is_ok() {
            eprintln!("[T14_TRACE] policy: the step commits no OUTPUT weights (no chain link)");
        }
        return None;
    }
    verify_inner(pcs, c, pubp, tokens, t, proof, Checks::ALL)
}

/// The COMPOSITION-level checks: the ones this module adds on top of the units
/// it calls: switchable so the tamper gates can MUTATION-TEST them: a gate is
/// only evidence if the proof it rejects goes GREEN when its target is off.
///
/// Each field governs exactly the checks named, and NOTHING a unit does for
/// itself. In particular `tables` does NOT govern the SiLU-DERIVATIVE table's
/// spec check: A5 made [`crate::resident::mlp::sound::verify_mlp_bwd_adjoint_sound`]
/// bind that table itself, unconditionally, so the composition's copy is moved
/// out of the switch below (kept as defence in depth, but never the only
/// enforcer). The gate that targets `tables` therefore forges the FORWARD SiLU
/// table; the all-zero-derivative forgery is caught by the unit and rejects with
/// `tables` off, which its gate asserts.
#[derive(Clone, Copy)]
struct Checks {
    /// Obligation 6: the forward SiLU table matches its public spec, and the two
    /// MLP alphabets are tied.
    tables: bool,
    /// Obligation 3, clause A: the head's and the scatter's tied-master claims
    /// are the SAME claim on ONE tensor.
    tie_fold: bool,
    /// Obligation 3, clause B: the published `E'` is `m − lr·(g_scatter + g_head)`.
    tie_eprime: bool,

    exponents: bool,
    /// NET (2), TRAINING: the `head.wide_exp` row (VERIFIER-BOUNDARY finding #8)
    ///: the LM head's `WideExpConfig` against its own exponent chain.
    ///
    /// Switchable ON ITS OWN, and not folded into [`Self::exponents`], because
    /// the whole point of the gate is to show that the PRE-ROW protocol accepted
    /// an over-declared config while every other exponent row was running. With
    /// only the coarse switch, the mutation arm would also turn off the fifteen
    /// rows that already worked and would prove nothing about this one.
    head_wide_exp: bool,
    /// Obligation 7: the committed OUTPUT masters open to the published `W'`.
    ///
    /// Switchable for the mutation arm, and safe to switch because the chain's
    /// openings are the LAST thing the verifier absorbs: skipping them diverges
    /// the transcript from the prover's, but nothing downstream reads it.
    chain: bool,
    /// **THE BATCH OPENING**: the ids the verifier is handed out of band are the
    /// ones [`TrainStepPublic::tokens`] commits to, at [`TrainStepPublic::step`].
    ///
    /// Switchable, and the switch is what makes its gate evidence rather than
    /// decoration. The subtlety this check exists for is NOT that a wrong batch
    /// would otherwise be accepted by the argument: it would not: the one-hot
    /// MLE is recomputed from the ids and the CE gradient is held to it, so
    /// handing the verifier ids the prover did not use already rejects. What it
    /// buys is that the PUBLISHED 40 bytes describe THAT batch. Without it,
    /// `tokens` is an inert decoration a prover fills with the commitment to a
    /// batch it did not train on: and the run-level dataset binding, which
    /// checks the shard against those ids, would then certify a batch the step
    /// never consumed. See
    /// `tests::a_batch_commitment_that_is_not_the_batch_the_step_consumed_rejects`.
    tokens: bool,
}

impl Checks {
    const ALL: Checks = Checks {
        tables: true,
        tie_fold: true,
        tie_eprime: true,
        exponents: true,
        head_wide_exp: true,
        chain: true,
        tokens: true,
    };
    /// Every switchable COMPOSITION check off: the arm a mutation gate uses to
    /// show that a rejection it claims is NOT coming from one of these.
    #[cfg(test)]
    const NONE: Checks = Checks {
        tables: false,
        tie_fold: false,
        tie_eprime: false,
        exponents: false,
        head_wide_exp: false,
        chain: false,
        tokens: false,
    };
}

fn verify_inner(
    pcs: &LigeroPcs,
    c: &TrainStepCommitments,
    pubp: &TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    t: &mut Transcript,
    proof: &TrainStepProof,
    checks: Checks,
) -> Option<TrainStepClaims> {
    macro_rules! tp {
        ($e:expr, $($m:tt)*) => {
            match $e {
                Some(v) => v,
                None => {
                    if std::env::var("T14_TRACE").is_ok() {
                        eprintln!("[T14_TRACE] verify_inner None at {}", format_args!($($m)*));
                    }
                    return None;
                }
            }
        };
    }
    // THE BATCH OPENING, first: everything below reads `tokens.ids`, and the
    // statement says only that they hash to `pubp.tokens` at `pubp.step`.
    if checks.tokens && !tokens.opens(pubp.step, &pubp.tokens) {
        tp!(None::<()>, "the batch opening does not open the statement's token commitment");
    }
    let dims = pubp.dims;
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    // …and the batch's SHAPE, which the opening does NOT frame. `opens` frames
    // the length of the OPENING against the length inside the digest; neither
    // says the batch is `2^n_s_vars` ids drawn from `[0, 2^n_vocab_vars)`, and
    // every consumer of the ids: `public_onehot_eval`, `onehot_rows`,
    // `onehot_cols`: states that as an `assert!`. Without this row a prover
    // publishing a self-consistent commitment over a malformed batch ABORTED the
    // auditor's process instead of being refused (round 12, RT12-A/B; an abort
    // and a refusal are the same log line and completely different facts).
    //
    // NOT switchable: it is not a soundness row whose necessity a mutation arm
    // demonstrates, it is the row that keeps a refusal a refusal.
    if tokens.ids.len() != 1usize << ns || tokens.ids.iter().any(|&t| t >= 1usize << nv) {
        tp!(None::<()>, "the batch opening is not 2^{ns} ids inside a vocabulary of 2^{nv}");
    }
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    if nkv == 0 || nq == 0 || nq % nkv != 0 {
        return None;
    }
    if c.layers.len() != dims.n_layers
        || proof.layers.len() != dims.n_layers
        || pubp.layers.len() != dims.n_layers
        || pubp.deriv_tables.len() != dims.n_layers
        || pubp.attn_rms.len() != dims.n_layers
        || pubp.mlp_rms.len() != dims.n_layers
        || pubp.leaves.len() != dims.n_layers
        || proof.wprime_ats.len() != 2 + dims.n_layers * (2 * nq + 2 * nkv + 3)
    {
        return None;
    }

    // The declarations and the public constants, taken off the STATEMENT's layer
    // views rather than off a capture. `validate_train_exponents` used to do this
    // lift internally; the statement now arrives already lifted, so the wrapper is
    // skipped and `_parts` is called directly. Same values, same order, same
    // ledger bytes.
    let declared: Vec<DeclaredLayerFracs> =
        pubp.layers.iter().map(|v| v.declared.clone()).collect();
    let constants: Vec<AttnConstantsRef<'_>> = pubp
        .layers
        .iter()
        .map(|v| AttnConstantsRef {
            c_scale: v.constants.c_scale,
            rope_c: v.constants.rope_c,
            rope_s: v.constants.rope_s,
            tables: v.constants.tables,
        })
        .collect();

    // NET (2), TRAINING: runs FIRST, before the ledger is absorbed and before a
    // single sub-proof replays, so a declaration the dataflow does not produce
    // (or a forged mask / RoPE table / wide-exp table / `c_scale`) is refused
    // STRUCTURALLY rather than by a downstream arithmetic accident. See
    // `validate_train_exponents` for which leaves the trust reduces to and which
    // two sites are a bound-plus-tightening rather than an equality.
    if checks.exponents {
        let adims = crate::resident::attn::sound::AttnHalfDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };
        // FINDING #8's inputs, all off objects the verifier already holds: the
        // DECLARED head config, the CERTIFIED head row scale, and the tied
        // master's own fp8 reveal.
        let head_rf = tp!(head::certified_rf(&proof.head.drms, &pubp.head_rms), "head RmsNormParams admissibility");

        let unemb_fp8: Vec<Fp8> = crate::profile::timed("vfy.head_tie_unpack", || {
            // Pure projection, no reduction: parallel is bit-identical.
            use rayon::prelude::*;
            proof.head_tie.revealed.par_iter().map(|&(_, _, t)| t).collect()
        });
        let head_wide = crate::resident::model::sound::HeadWideExp {
            cfg: pubp.head_tables.cfg,
            rf: &head_rf,
            unemb_fp8: &unemb_fp8,
        };
        // KEYED (`vfy.exponents`): NET (2), the whole exponent validator. It
        // is a LEAF: nothing inside it opens another keyed scope (checked
        // against `resident::model::sound`, whose only keys are its own harness's
        // `setup.commit`/`fwd.total`/`prove.total`/`verify.total` parents).
        // Its head arm scans the 2^28 tied-master reveal.
        if let Err(e) = crate::profile::timed("vfy.exponents", || validate_train_exponents_parts(
            pubp.x0_frac,
            &declared,
            &constants,
            pubp.attn_rms,
            pubp.mlp_rms,
            &pubp.head_rms,
            (checks.exponents && checks.head_wide_exp).then_some(head_wide),
            &proof.layers,
            proof.forward.as_deref(),
            pubp.leaves,
            pubp.rope_cfg,
            adims,
        )) {
            if crate::runtime::flag("ZKML_EXP_TRACE") {
                eprintln!("[T14 EXPFAULT] {e:?}");
            }
            tp!(None::<()>, "validate_train_exponents: {e:?}");
        }
    }
    // The verifier absorbs the ledger IT will use, at the same transcript point
    // as the prover (before the commitment seed).
    absorb_train_public_metadata(
        pubp.step, &pubp.tokens, pubp.x0_frac, pubp.lr, &declared, pubp.leaves, pubp.attn_rms,
        pubp.mlp_rms, &pubp.head_rms, t,
    );

    // OBLIGATION 6: hold every prover-supplied lookup table to its PUBLIC spec,
    // and tie the two MLP alphabets, BEFORE replaying a single sub-proof.
    for l in 0..dims.n_layers {
        let fwd_tbl = pubp.layers[l].table;
        let d_tbl = &pubp.deriv_tables[l];
        // NOT switchable: the MLP adjoint verifier binds the derivative table to
        // this same spec on every call (A5), so switching this copy off would not
        // be a mutation of anything. Kept as defence in depth.
        if !crate::stark::attn::ext::check_table_spec(d_tbl, pubp.silu_prime_spec) {
            tp!(None::<()>, "layer {l} derivative table vs spec");
        }
        if checks.tables
            && (!crate::stark::attn::ext::check_table_spec(fwd_tbl, pubp.silu_spec)
                || !crate::stark::attn::ext::tables_share_alphabet(fwd_tbl, d_tbl))
        {
            tp!(None::<()>, "layer {l} forward table vs spec / alphabet tie");
        }
    }

    seed_transcript(pcs, c, t);
    let pts = squeeze_wprime_points(dims, t);
    let rho_t = transpose_point(&pts.emb, nm);
    absorb_ext(t, &proof.wprime_ats);
    absorb_ext(t, std::slice::from_ref(&proof.eprime_at));

    // ---- the embedding scatter (T13) ----
    let (emb_master_s, grad_x0_claim) = tp!(embed::verify_embed_scatter_sound(
        tokens.ids,
        pubp.lr,
        ns,
        nm,
        nv,
        &EvalClaim { point: pts.emb.clone(), value: proof.wprime_ats[0] },
        t,
        &proof.embed,
    ), "embed_scatter");

    let mut claim = grad_x0_claim.clone();
    let mut forward_open: Vec<(&'static str, EvalClaim<E>)> = Vec::new();
    let mut layer_sgd_masters: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_views: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_open: Vec<LayerBwdOpen> = Vec::with_capacity(dims.n_layers);

    for l in 0..dims.n_layers {
        let lp = &proof.layers[l];
        let cap = &pubp.layers[l];
        let pl = &pts.layers[l];
        let adims = AttnDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };
        if lp.p_close.len() != nq || lp.q_join.len() != nq || lp.k_join.len() != nkv {
            tp!(None::<()>, "layer {l} arity");
        }

        let (gx2_a, attn_in) = reduce::verify_split_sum_claim(&claim, lp.attn_split_at, t);

        let pubattn = attn_bwd::AttnBwdPublic {
            dims: adims,
            rms: &pubp.attn_rms[l],
            rope_c: cap.constants.rope_c,
            rope_s: cap.constants.rope_s,
            half: (nd as u32) / 2,
            s_wq: 0, s_wo: 0, s_wk: 0, s_wv: 0,
            // Code-space path: no operand division either: see the matching
            // `s_a_n1: 0` on this module's `AttnBwdSaved`.
            s_a_n1: 0,
        };
        let base = 2 + l * (2 * nq + 2 * nkv + 3);
        let wprime = attn_bwd::AttnWPrimeClaims {
            wq: (0..nq)
                .map(|h| EvalClaim { point: pl.wq[h].clone(), value: proof.wprime_ats[base + 2 * h] })
                .collect(),
            wo: (0..nq)
                .map(|h| EvalClaim {
                    point: pl.wo[h].clone(),
                    value: proof.wprime_ats[base + 2 * h + 1],
                })
                .collect(),
            wk: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wk[g].clone(),
                    value: proof.wprime_ats[base + 2 * nq + 2 * g],
                })
                .collect(),
            wv: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wv[g].clone(),
                    value: proof.wprime_ats[base + 2 * nq + 2 * g + 1],
                })
                .collect(),
        };
        if lp.sgd_wo.len() != nq
            || lp.sgd_wq.len() != nq
            || lp.sgd_wk.len() != nkv
            || lp.sgd_wv.len() != nkv
        {
            tp!(None::<()>, "layer {l} sgd arity");
        }

        let (mut m_wo_sgd, mut m_wq_sgd) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        let (mut gw_o, mut gw_q) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        for h in 0..nq {
            let (m_o, g_o) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wo[h], t, &lp.sgd_wo[h]);
            let (m_q, g_q) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wq[h], t, &lp.sgd_wq[h]);
            m_wo_sgd.push(m_o);
            gw_o.push(g_o);
            m_wq_sgd.push(m_q);
            gw_q.push(g_q);
        }
        let (mut m_wk_sgd, mut m_wv_sgd) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        let (mut gw_k, mut gw_v) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        for g in 0..nkv {
            let (m_k, g_k) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wk[g], t, &lp.sgd_wk[g]);
            let (m_v, g_v) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wv[g], t, &lp.sgd_wv[g]);
            m_wk_sgd.push(m_k);
            gw_k.push(g_k);
            m_wv_sgd.push(m_v);
            gw_v.push(g_v);
        }
        let a_grad_w = attn_bwd::AttnGradWClaims { wq: gw_q, wo: gw_o, wk: gw_k, wv: gw_v };
        let a_claims = tp!(attn_bwd::verify_attn_bwd_adjoint_sound(
            &pubattn, &attn_in, &a_grad_w, t, &lp.attn,
        ), "layer {l} attn_bwd_adjoint");

        // The `P` forward close (obligation 8) + the Q / Kᵀ joins.
        let group = nq / nkv;
        let mut q_close: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
        let mut kt_close: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
        for h in 0..nq {
            let g = h / group;
            let (q_c, kt_c) = tp!(verify_attn_softmax_forward_close_ext(
                ns,
                nd,
                cap.constants.tables,
                (nd as u32) / 2,
                ATTN_P_FRAC,
                &a_claims.p[h],
                t,
                &lp.p_close[h],
            ), "layer {l} head {h} p_close");
            q_close.push(q_c);
            kt_close[g].push(EvalClaim {
                point: transpose_point(&kt_c.point, ns),
                value: kt_c.value,
            });
        }
        let mut q_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nq);
        for h in 0..nq {
            let c = tp!(reduce::verify_batch_claims(
                ns + nd,
                &[a_claims.q[h].clone(), q_close[h].clone()],
                t,
                &lp.q_join[h],
            ), "layer {l} head {h} q_join");
            q_open.push(vec![c]);
        }
        let mut k_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nkv);
        for g in 0..nkv {
            let mut cs = vec![a_claims.k[g].clone()];
            cs.extend(kt_close[g].iter().cloned());
            let c = tp!(reduce::verify_batch_claims(ns + nd, &cs, t, &lp.k_join[g]),
                "layer {l} group {g} k_join (fan-in {})", cs.len());
            k_open.push(vec![c]);
        }

        let gx2 = tp!(reduce::verify_batch_claims(
            ns + nm,
            &[gx2_a, a_claims.grad_attn.clone()],
            t,
            &lp.x2_batch,
        ), "layer {l} x2_batch");
        let (gx3_a, mlp_in) = reduce::verify_split_sum_claim(&gx2, lp.mlp_split_at, t);

        let mdims = mlp::MlpHalfDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff };
        let mbase = base + 2 * nq + 2 * nkv;
        let mwprime = mlp::MlpWPrimeClaims {
            gate: EvalClaim { point: pl.gate.clone(), value: proof.wprime_ats[mbase] },
            up: EvalClaim { point: pl.up.clone(), value: proof.wprime_ats[mbase + 1] },
            down: EvalClaim { point: pl.down.clone(), value: proof.wprime_ats[mbase + 2] },
        };
        let (master_down_sgd, gwd) =
            reduce::verify_sgd_reduce(pubp.lr, &mwprime.down, t, &lp.sgd_down);
        let (master_gate_sgd, gwg) =
            reduce::verify_sgd_reduce(pubp.lr, &mwprime.gate, t, &lp.sgd_gate);
        let (master_up_sgd, gwu) = reduce::verify_sgd_reduce(pubp.lr, &mwprime.up, t, &lp.sgd_up);
        let m_grad_w = mlp::MlpGradWClaims { gate: gwg, up: gwu, down: gwd };
        let m_claims = tp!(mlp::verify_mlp_bwd_adjoint_sound(
            &pubp.mlp_rms[l],
            mdims,
            &pubp.deriv_tables[l],
            &mlp_in,
            &m_grad_w,
            t,
            &lp.mlp,
            // A5: the adjoint verifier binds the derivative table to its public
            // spec itself. NOT gated by `check_tables` below: that switch
            // governs the forward table and the alphabet tie only, so the
            // mutation test must target those.
            pubp.silu_prime_spec,
        ), "layer {l} mlp_bwd_adjoint");
        claim = tp!(reduce::verify_batch_claims(
            ns + nm,
            &[gx3_a, m_claims.grad_out.clone()],
            t,
            &lp.x3_batch,
        ), "layer {l} x3_batch");

        let mut sgd_masters: Vec<EvalClaim<E>> = Vec::new();
        sgd_masters.extend(m_wq_sgd);
        sgd_masters.extend(m_wo_sgd);
        sgd_masters.extend(m_wk_sgd);
        sgd_masters.extend(m_wv_sgd);
        sgd_masters.push(master_gate_sgd);
        sgd_masters.push(master_up_sgd);
        sgd_masters.push(master_down_sgd);
        layer_sgd_masters.push(sgd_masters);

        let mut views: Vec<EvalClaim<E>> = Vec::new();
        views.extend(a_claims.wq.iter().cloned());
        views.extend(a_claims.wo.iter().cloned());
        views.extend(a_claims.wk.iter().cloned());
        views.extend(a_claims.wv.iter().cloned());
        views.push(m_claims.wgate.clone());
        views.push(m_claims.wup.clone());
        views.push(m_claims.wdown.clone());
        layer_bwd_views.push(views);

        layer_bwd_open.push(LayerBwdOpen {
            xc: vec![m_claims.xc.clone()],
            normed: vec![m_claims.normed.clone()],
            gate: vec![m_claims.gate.clone()],
            silu: vec![m_claims.silu.clone()],
            up: vec![m_claims.up.clone()],
            h_op: vec![m_claims.h_op.clone()],
            x: vec![a_claims.x.clone()],
            n1: vec![a_claims.n1.clone()],
            q: q_open,
            k: k_open,
            v: a_claims.v.iter().map(|c| vec![c.clone()]).collect(),
        });
    }

    // ---- the head (T12) ----
    let hpub = head::HeadBwdPublic {
        dims: head::HeadBwdDims { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv },
        rms: pubp.head_rms,
        lr: pubp.lr,
        s_w: 0,
        master_frac: pubp.master_frac,
        token_ids: tokens.ids,
        sum_exp_int: pubp.sum_exp_int,
        sum_exp_field: pubp.sum_exp_field,
        softmax_frac: pubp.softmax_frac,
        tables: pubp.head_tables,
        fuse_tie: false,
    };
    let hv = tp!(head::verify_head_bwd_sgd_sound(
        &hpub,
        &claim,
        &EvalClaim { point: rho_t.clone(), value: proof.wprime_ats[1] },
        t,
        &proof.head,
    ), "head_bwd_sgd");

    let mut layer_fwd_views: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); dims.n_layers];
    let mut x0_claim_out: Option<EvalClaim<E>> = None;
    match (pubp.joins.chain, &proof.forward, &proof.x0_open, &c.x0) {
        (false, None, None, _) => {}
        (true, Some(fps), Some(x0_open), Some(x0_c)) => {
            if fps.len() != dims.n_layers {
                tp!(None::<()>, "forward chain arity");
            }
            let ldims = crate::resident::layer_sound::LayerDims {
                n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff,
            };
            let ahdims = crate::resident::attn::sound::AttnHalfDims {
                n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
            };
            let mut fclaim = hv.x_final_claim.clone();
            for (idx, l) in (0..dims.n_layers).rev().enumerate() {
                let cap = &pubp.layers[l];
                let lp = &proof.layers[l];
                let op = &layer_bwd_open[l];
                // The CERTIFIED row scales: the backward's own d-RMSNorm reveal
                // pins them to the buffers this chain normalizes, so the forward
                // is not held to a trusted public vector.
                if lp.attn.drms.r_magnitude.len() != (1usize << ns)
                    || lp.mlp.drms.r_magnitude.len() != (1usize << ns)
                {
                    tp!(None::<()>, "layer {l} rsqrt certificate arity");
                }
                let attn_rf =
                    tp!(head::certified_rf(&lp.attn.drms, &pubp.attn_rms[l]), "layer {l} attn RmsNormParams admissibility");
                let mlp_rf =
                    tp!(head::certified_rf(&lp.mlp.drms, &pubp.mlp_rms[l]), "layer {l} mlp RmsNormParams admissibility");
                let d = &cap.declared;
                let pubattn = crate::resident::attn::sound::public_params_from_parts(
                    AttnConstantsRef {
                        c_scale: cap.constants.c_scale,
                        rope_c: cap.constants.rope_c,
                        rope_s: cap.constants.rope_s,
                        tables: cap.constants.tables,
                    },
                    ahdims,
                    &attn_rf,
                    d.x,
                    d.n1,
                    d.v_pre,
                    d.attn,
                    d.avn,
                    d.rope_out,
                    &d.num,
                );
                let extras = crate::resident::layer_sound::LayerFwdExtras {
                    mlp: mlp::MlpFwdExtras {
                    // TRAINING never takes the committed row-scale arm: it does
                    // not carry inference row scales at all: it CERTIFIES its
                    // own off the backward's d-RMSNorm reveal.
                    rowscale: None,
                        xc: pick(pubp.joins.xc, &op.xc),
                        normed: pick(pubp.joins.normed, &op.normed),
                        gate: pick(pubp.joins.gate, &op.gate),
                        silu: pick(pubp.joins.silu, &op.silu),
                        up: pick(pubp.joins.up, &op.up),
                        h_op: pick(pubp.joins.h_op, &op.h_op),
                        hide_activations: false,
                    },
                    attn: crate::resident::attn::sound::AttnFwdExtras {
                        x: pick(pubp.joins.x, &op.x),
                        n1: pick(pubp.joins.n1, &op.n1),
                        q: pick_lists(pubp.joins.q, &op.q),
                        k: pick_lists(pubp.joins.k, &op.k),
                        v: pick_lists(pubp.joins.v, &op.v),
                    },
                };
                let fc = tp!(crate::resident::layer_sound::verify_layer_sound_general(
                    pcs,
                    &mlp::MlpWeightCommitments::Virtual,
                    &crate::resident::attn::sound::AttnWeightCommitments::Virtual,
                    &pubattn,
                    &mlp_rf,
                    cap.table,
                    d.xc,
                    d.x3,
                    ldims,
                    &fclaim,
                    &extras,
                    t,
                    &fps[idx],
                    pubp.silu_spec,
                ), "forward layer {l}");
                fclaim = fc.x.clone();
                let mut v: Vec<EvalClaim<E>> = Vec::new();
                v.extend(fc.attn.wq.iter().cloned());
                v.extend(fc.attn.wo.iter().cloned());
                v.extend(fc.attn.wk.iter().cloned());
                v.extend(fc.attn.wv.iter().cloned());
                v.push(fc.mlp.wgate.clone());
                v.push(fc.mlp.wup.clone());
                v.push(fc.mlp.wdown.clone());
                layer_fwd_views[l] = v;
            }
            if !pcs.verify_ext(x0_c, &fclaim.point, fclaim.value, x0_open, ns + nm, t) {
                tp!(None::<()>, "x0 anchor open");
            }
            x0_claim_out = Some(fclaim);
        }
        _ => tp!(None::<()>, "forward chain presence does not match the join policy"),
    }
    for op in &layer_bwd_open {
        collect_open(&mut forward_open, pubp.joins, op, pubp.joins.chain);
    }

    // ---- THE EMBEDDING GATHER: `x0 = onehotᵀ·E_fp8` (prover step 6b) ----
    let mut head_views = hv.fp8_views.clone();
    match (pubp.joins.embed_gather, &proof.gather, &x0_claim_out) {
        (false, None, _) => {}
        (true, Some(gp), Some(x0c)) => {
            let (onehot_claim, e_view) = tp!(
                reduce::verify_matmul_reduce_bt(ns, nv, nm, x0c, t, gp),
                "embed gather"
            );
            // The one-hot operand is PUBLIC: recomputed from the token ids, never
            // taken from the proof. Without this the reduction would hold `x0`
            // to `M·E_fp8` for whatever matrix `M` the prover's sum-check
            // implied, which is no constraint at all.
            if onehot_claim.value
                != embed::public_onehot_eval(tokens.ids, ns, nv, &onehot_claim.point)
            {
                tp!(None::<()>, "gather: one-hot is not the public token ids'");
            }
            head_views.push(e_view);
        }
        _ => tp!(None::<()>, "embed gather presence does not match the join policy"),
    }

    let head_tie_claims = tp!(
        crate::profile::timed("vfy.master_tie", || crate::cast::verify_chained_multi_ext::<Fp8>(
            &head_views, nm + nv, pubp.master_frac, t, &proof.head_tie,
        ))
.ok(),
        "head master tie"
    );

    let mut layer_master_claims: Vec<Vec<Vec<EvalClaim<E>>>> = Vec::with_capacity(dims.n_layers);
    if proof.ties.len() != dims.n_layers {
        tp!(None::<()>, "tie arity");
    }
    for l in 0..dims.n_layers {
        let lc = &c.layers[l];
        let cs = layer_master_commitments(lc);
        if cs.len() != 2 * nq + 2 * nkv + 3 || proof.ties[l].len() != cs.len() {
            tp!(None::<()>, "layer {l} master arity");
        }
        let mut lists: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(cs.len());
        for (i, mc) in cs.iter().enumerate() {
            let n_vars = master_n_vars(i, nq, nkv, nm, nd, nff);
            let mut views = vec![layer_bwd_views[l][i].clone()];
            if pubp.joins.chain {
                if layer_fwd_views[l].len() != cs.len() {
                    tp!(None::<()>, "layer {l} forward view arity");
                }
                views.push(layer_fwd_views[l][i].clone());
            }
            let mut list = tp!(
                crate::profile::timed("vfy.master_tie", || {
                    crate::cast::verify_chained_multi_ext_maybe_logup::<Fp8>(
                        &views, n_vars, pubp.master_frac, t, &proof.ties[l][i].cast,
                    )
                })
                .ok(),
                "layer {l} master {i} tie"
            );
            dedupe_claims(&mut list);
            list.push(layer_sgd_masters[l][i].clone());
            if list.len() != proof.ties[l][i].opens.len() {
                tp!(None::<()>, "layer {l} master {i} open arity");
            }
            for (cl, o) in list.iter().zip(&proof.ties[l][i].opens) {
                if !pcs.verify_ext(mc, &cl.point, cl.value, o, n_vars, t) {
                    tp!(None::<()>, "layer {l} master {i} open");
                }
            }
            lists.push(list);
        }
        layer_master_claims.push(lists);
    }

    // ---- the TIED FOLD (obligation 3) ----
    let m_head = tp!(hv.master_claims.last(), "head master_claims empty"); // the SGD split's claim, at ρᵀ
    // ONE tensor: the two units' master claims must be the same value.
    if checks.tie_fold && (m_head.point != rho_t || m_head.value != emb_master_s.value) {
        tp!(None::<()>, "tie: head master vs embed master");
    }
    // …and the emitted post-update scalar must be `m − lr·(g_s + g_h)`.
    if checks.tie_eprime
        && proof.eprime_at != proof.wprime_ats[0] + proof.wprime_ats[1] - emb_master_s.value
    {
        tp!(None::<()>, "tie: eprime_at");
    }

    let mut emb_claims = vec![emb_master_s];
    for cl in head_tie_claims.iter().chain(&hv.master_claims) {
        let e = EvalClaim { point: transpose_point(&cl.point, nv), value: cl.value };
        if !emb_claims.iter().any(|o| o.point == e.point && o.value == e.value) {
            emb_claims.push(e);
        }
    }
    if emb_claims.len() != proof.emb_opens.len() {
        tp!(None::<()>, "emb_opens arity");
    }
    for (i, (cl, o)) in emb_claims.iter().zip(&proof.emb_opens).enumerate() {
        if !pcs.verify_ext(&c.emb, &cl.point, cl.value, o, nv + nm, t) {
            tp!(None::<()>, "emb open {i}");
        }
    }
    if !pcs.verify_ext(
        &c.x_final,
        &hv.x_final_claim.point,
        hv.x_final_claim.value,
        &proof.x_final_open,
        ns + nm,
        t,
    ) {
        tp!(None::<()>, "x_final open");
    }

    // ---- THE CHAIN (obligation 7): the committed OUTPUT masters really are the
    //      published `W'`. Without this, `next` is a prover-chosen root that
    //      `chains` would happily match against another prover-chosen root. ----
    match (&c.next, proof.next_opens.is_empty()) {
        (None, true) => {}
        (None, false) => tp!(None::<()>, "next_opens without a next commitment"),
        (Some(_), _) if !checks.chain => {}
        (Some(next), _) => {
            let outs = output_claims(dims, &pts, &proof.wprime_ats, proof.eprime_at);
            if next.len() != outs.len() || proof.next_opens.len() != outs.len() {
                tp!(None::<()>, "chain arity");
            }
            for (i, ((cm, (pt, val, n_vars)), o)) in
                next.iter().zip(&outs).zip(&proof.next_opens).enumerate()
            {
                if !pcs.verify_ext(cm, pt, *val, o, *n_vars, t) {
                    tp!(None::<()>, "chain: output master {i} does not open to W'");
                }
            }
        }
    }

    Some(TrainStepClaims {
        emb_master: emb_claims,
        x_final: hv.x_final_claim,
        layer_masters: layer_master_claims,
        forward_open,
        x0: x0_claim_out,
        grad_x0: grad_x0_claim,
    })
}

/// The verifier's twin of [`layer_masters_canonical`].
fn layer_master_commitments(lc: &LayerMasterCommitments) -> Vec<&LigeroCommitment> {
    lc.wq
        .iter()
        .chain(&lc.wo)
        .chain(&lc.wk)
        .chain(&lc.wv)
        .chain(std::iter::once(&lc.gate))
        .chain(std::iter::once(&lc.up))
        .chain(std::iter::once(&lc.down))
        .collect()
}
