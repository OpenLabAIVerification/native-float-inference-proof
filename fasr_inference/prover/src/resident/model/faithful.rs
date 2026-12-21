use crate::attention::{AttentionConfig, CAUSAL_MASK_MAGNITUDE_LOG2};
use crate::bf16::Bf16;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline, ResidentSumcheck, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use crate::resident::attn::block::{AttnDims, HeadW, KvW};
use crate::resident::mlp::ops::{canonical, drmsnorm_coef};
use crate::rope::RopeConfig;
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use crate::wide::{decompose_exact_dyadic, pow2};
use crate::wide_exp::{WideExpConfig, WideExpTables};
use ark_ff::Zero;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ===========================================================================
// Model description (owned inputs) + deterministic randomness bundle.
// ===========================================================================

/// One layer's fp8 attention projection weights (GQA: `wq`/`wo` per q-head,
/// `wk`/`wv` per kv-group).
#[derive(Clone)]
pub struct AttnLayerW {
    pub wq: Vec<Vec<Fp8>>,
    pub wo: Vec<Vec<Fp8>>,
    pub wk: Vec<Vec<Fp8>>,
    pub wv: Vec<Vec<Fp8>>,
}

/// One layer's SwiGLU MLP weights (field) + the public silu / deriv gather tables.
#[derive(Clone)]
pub struct MlpLayerW {
    pub wgate: Vec<B>,
    pub wup: Vec<B>,
    pub wdown: Vec<B>,
    pub silu_table: Vec<B>,
    pub deriv_table: Vec<B>,
}

/// A whole transformer layer (faithful attention block + faithful MLP block).
#[derive(Clone)]
pub struct FaithfulLayer {
    pub attn: AttnLayerW,
    pub mlp: MlpLayerW,
}

/// The whole model: embedding, tokens, L faithful layers, unembed, and dims.
pub struct FaithfulModel {
    /// Token embedding table, `2^n_vocab_vars × 2^n_model_vars`, field (bf16-valued).
    pub emb: Vec<B>,
    /// Token ids per sequence position (len `2^n_s_vars`), each `< 2^n_vocab_vars`.
    pub tokens: Vec<usize>,
    pub layers: Vec<FaithfulLayer>,
    /// Unembed weight `2^n_model_vars × 2^n_vocab_vars`, field.
    pub w_unemb: Vec<B>,
    pub dims: AttnDims,
    pub n_ff_vars: usize,
    pub n_vocab_vars: usize,
    /// Fraction bits for the first layer's boundary cast (integer inputs ⇒ any frac).
    pub x_frac: u32,
    pub lr: B,
}

impl FaithfulModel {
    #[inline]
    fn n_layer(&self) -> usize {
        self.layers.len()
    }
}

/// Deterministic per-run randomness (eq-vectors, exogenous gradients, rmsnorm
/// scalars), built once from a seed so the resident model and its reference draw
/// IDENTICAL inputs. rmsnorm scalars are all-ones (identity) so every boundary
/// cast operand stays an exact integer dyadic (the `cast_values` requirement).
pub struct ModelRandom {
    // per layer
    attn_eq_f: Vec<Vec<E>>, // len s
    attn_eq_g: Vec<Vec<E>>,
    attn_bwd_eq_f: Vec<Vec<E>>, // len dm (grad_Wq rows)
    attn_bwd_eq_g: Vec<Vec<E>>,
    mlp_eq_f: Vec<Vec<E>>, // len s
    mlp_eq_g: Vec<Vec<E>>,
    mlp_bwd_eq_f: Vec<Vec<E>>, // len s (grad_x rows)
    mlp_bwd_eq_g: Vec<Vec<E>>,
    mlp_grad_out: Vec<Vec<B>>, // s×dm exogenous
    r: Vec<B>,                 // rmsnorm scalar (len s), ones
    // head
    head_eq_f: Vec<E>, // len s (logits rows)
    head_eq_g: Vec<E>,
    head_cegrad_eq_f: Vec<E>, // len s (grad_logits rows: the CE-grad claim)
    head_cegrad_eq_g: Vec<E>,
    head_bwd_eq_f: Vec<E>, // len dm (grad_W_unemb rows)
    head_bwd_eq_g: Vec<E>,
    targets: Vec<usize>, // len s, each < voc: the CE next-token labels
    // embed
    emb_eq_f: Vec<E>, // len voc (grad_E rows)
    emb_eq_g: Vec<E>,
}

/// The head LM-softmax output fixed-point frac (`softmax = round(exp·2^F/Σexp)·
/// 2^-F`). Small enough to keep the requant integer well within field range.
const HEAD_SOFTMAX_FRAC: u32 = 20;

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn base(&mut self) -> B {
        B::from(self.next_u64())
    }
    fn ext(&mut self) -> E {
        crate::goldilocks::ext_from_coords(core::array::from_fn(|_| self.base()))
    }
    fn vec_base(&mut self, n: usize) -> Vec<B> {
        (0..n).map(|_| self.base()).collect()
    }
    fn vec_ext(&mut self, n: usize) -> Vec<E> {
        (0..n).map(|_| self.ext()).collect()
    }
}

impl ModelRandom {
    pub fn new(model: &FaithfulModel, seed: u64) -> Self {
        let d = model.dims;
        let (s, dm) = (d.s(), d.dm());
        let voc = 1usize << model.n_vocab_vars;
        let l = model.n_layer();
        let mut g = Lcg::new(seed);
        let mut mk = |g: &mut Lcg, n: usize| g.vec_ext(n);
        let attn_eq_f = (0..l).map(|_| mk(&mut g, s)).collect();
        let attn_eq_g = (0..l).map(|_| mk(&mut g, s)).collect();
        let attn_bwd_eq_f = (0..l).map(|_| mk(&mut g, dm)).collect();
        let attn_bwd_eq_g = (0..l).map(|_| mk(&mut g, dm)).collect();
        let mlp_eq_f = (0..l).map(|_| mk(&mut g, s)).collect();
        let mlp_eq_g = (0..l).map(|_| mk(&mut g, s)).collect();
        let mlp_bwd_eq_f = (0..l).map(|_| mk(&mut g, s)).collect();
        let mlp_bwd_eq_g = (0..l).map(|_| mk(&mut g, s)).collect();
        let mlp_grad_out = (0..l).map(|_| g.vec_base(s * dm)).collect();
        let r = vec![B::from(1u64); s];
        let head_eq_f = g.vec_ext(s);
        let head_eq_g = g.vec_ext(s);
        let head_cegrad_eq_f = g.vec_ext(s);
        let head_cegrad_eq_g = g.vec_ext(s);
        let head_bwd_eq_f = g.vec_ext(dm);
        let head_bwd_eq_g = g.vec_ext(dm);
        let targets: Vec<usize> = (0..s).map(|_| (g.next_u64() as usize) % voc).collect();
        let emb_eq_f = g.vec_ext(voc);
        let emb_eq_g = g.vec_ext(voc);
        ModelRandom {
            attn_eq_f, attn_eq_g, attn_bwd_eq_f, attn_bwd_eq_g, mlp_eq_f, mlp_eq_g, mlp_bwd_eq_f,
            mlp_bwd_eq_g, mlp_grad_out, r, head_eq_f, head_eq_g, head_cegrad_eq_f, head_cegrad_eq_g,
            head_bwd_eq_f, head_bwd_eq_g, targets, emb_eq_f, emb_eq_g,
        }
    }
}

// ===========================================================================
// Small shared helpers (mirroring the block modules' private helpers).
// ===========================================================================

/// KEYED `hst.fp8_field`: twin of `resident::model::faithful_inference::fp8_field`; the
/// per-weight-tensor host conversion that runs OUTSIDE the `res.upload` scope it
/// feeds. Leaf key.
fn fp8_field(w: &[Fp8]) -> Vec<B> {
    crate::profile::timed("hst.fp8_field", || w.iter().map(|q| q.to_field::<B>()).collect())
}

fn dyadic_int_at(field: B, frac: u32, site: &str) -> i128 {
    dyadic_ints(&[field], frac, site)[0]
}

/// [`dyadic_int_at`] over a whole buffer, with the diagnosis the single-element
/// version cannot give: the site, the declared frac, the buffer-wide mantissa
/// NEED at that frac, the offgrid count, and the (A)-vs-(B) levers with the tell
/// for each. Verbatim treatment of
/// `resident::model::faithful_inference::dyadic_ints`: the two are twins and a
/// divergence between them is the defect class this fix is about.
fn dyadic_ints(vals: &[B], frac: u32, site: &str) -> Vec<i128> {
    vals.iter()
        .enumerate()
        .map(|(i, &field)| {
            let (sign, mag) =
                decompose_exact_dyadic::<B>(field, frac, crate::scale::MANTISSA_BITS)
                    .unwrap_or_else(|| {
                        // Buffer-wide, not the one element that happened to be
                        // refused first: after tightening that is not necessarily
                        // the worst one.
                        let need =
                            crate::scale::required_mantissa_bits(vals, crate::scale::Frac(frac));
                        let (shared, mag_bits, offgrid) = crate::scale::buffer_budget(vals, 62);
                        panic!(
                            "{site}: element {i} of {} does not decode as an exact dyadic at the \
                             declared frac {frac} (cap {}: 63 and 64 are vacuous over \
                             Goldilocks). Buffer-wide at that frac it needs {need} mantissa bits \
                             against the budget; a scan reads shared_frac {shared}, \
                             shared_mantissa_bits {mag_bits}, offgrid {offgrid}/{}. TWO faults \
                             produce this and they need OPPOSITE fixes: (A) the REPRESENTATION \
                             WALL — the values are real and too wide, cured only by a ROUNDING \
                             (an operand-edge fp8 cast on the tensor feeding this site, CODESIGN \
                             §2.1/§2.2, or a bf16 renormalisation before it); the tell is \
                             offgrid == 0 with magnitudes CLUSTERED near {need}. (B) a WRONG \
                             UPSTREAM EXPONENT — the buffer is not a dyadic at this declaration \
                             at all, so no rounding helps; the tell is offgrid > 0, or readings \
                             spread up against 63-64 because an aliased element is uniform in \
                             the centred range. Chase the analytic chain that produced frac \
                             {frac} before reaching for a rounding. Do NOT raise MANTISSA_BITS: \
                             63 and 64 are vacuous over Goldilocks.",
                            vals.len(),
                            crate::scale::MANTISSA_BITS,
                            vals.len(),
                        )
                    });
            if sign {
                -(mag as i128)
            } else {
                mag as i128
            }
        })
        .collect()
}

/// KEYED `hst.fp8_frac`: twin of `resident::model::faithful_inference::fp8_finest_frac`.
fn fp8_finest_frac(v: &[Fp8]) -> u32 {
    // Census-visible, for the reason the inference twin spells out. No `hit()`:
    // there is no device arm, so every visit is the honest host default.
    let _dp = crate::gpu_dispatch::Probe::new("hst.fp8_frac");
    crate::profile::timed("hst.fp8_frac", || {
        v.iter()
            .map(|q| {
                let (_, m, k) = q.dyadic();
                if m != 0 && k < 0 {
                    (-k) as u32
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0)
    })
}

crate::field_bound! {

    name: finest_frac_mag,
    bits: 32,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 1e-9,
    const_bits_ident: FINEST_FRAC_MAG_BITS,
    predicate_ident: finest_frac_mag_admits,
    test_mod_ident: finest_frac_mag_field_bound,
}

/// The widest frac the search may return: `FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX`
/// must stay inside `wide::CONST_EFFECTIVE_MAGNITUDE_BOUND` (62), so this is a
/// derived quantity and not an independent constant.
const FINEST_FRAC_MAX: u32 = crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND - FINEST_FRAC_MAG_BITS;

pub(crate) fn field_finest_frac(v: &[B]) -> u32 {

    let _g = crate::profile::scope("hst.field_frac");
    use rayon::prelude::*;
    if let Some(f) = (0..=FINEST_FRAC_MAX).find(|&f| {
        v.par_iter().all(|x| decompose_exact_dyadic::<B>(*x, f, FINEST_FRAC_MAG_BITS).is_some())
    }) {
        return f;
    }
    // No shared scale keeps every element under 2^FINEST_FRAC_MAG_BITS. Each
    // element still has its own minimal frac; the max of those is the answer, and
    // at it every element is a dyadic of magnitude < 2^(MAG_BITS + MAX) = 2^62 ,
    // exactly the budget the uniqueness argument (and `dyadic_int`'s 63-bit
    // decompose) rely on. Asserted, not assumed.
    let best = v
        .par_iter()
        .filter(|x| !x.is_zero())
        .map(|&x| {
            (0..=FINEST_FRAC_MAX)
                .find(|&f| decompose_exact_dyadic::<B>(x, f, FINEST_FRAC_MAG_BITS).is_some())
                .unwrap_or_else(|| {
                    panic!(
                        "value is not an exact dyadic of magnitude < 2^{FINEST_FRAC_MAG_BITS} at \
                         any frac ≤ {FINEST_FRAC_MAX}: either it is not a dyadic at all (a raw \
                         field product that was never cast/requantized), or the vector's dynamic \
                         range exceeds the {} bits a 64-bit field can carry at one shared scale",
                        FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
                    )
                })
        })
        .max()
        .unwrap_or(0);
    assert!(
        v.par_iter()
            .all(|x| decompose_exact_dyadic::<B>(*x, best, FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX).is_some()),
        "the vector's dynamic range exceeds {} bits at the shared frac {best}",
        FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
    );
    best
}

fn lm_head_wide_exp_cfg(logits: &[B]) -> WideExpConfig {
    let lf = field_finest_frac(logits);
    let ints: Vec<i128> = dyadic_ints(logits, lf, "head logits (normed·W_unemb) — CE softmax reveal");
    let span = (ints.iter().max().copied().unwrap_or(0) - ints.iter().min().copied().unwrap_or(0)).max(1) as u128;
    let span_bits = 128 - span.leading_zeros();
    let smax_bits = 128 - ints.iter().map(|z| z.unsigned_abs()).max().unwrap_or(1).max(1).leading_zeros();
    // Mirror `stark::wide_exp_ext`'s own budgets (delta < 2^62, s_max < 2^60).
    assert!(
        span_bits < crate::stark::wide_exp_ext::MAX_DELTA_BITS,
        "LM-head logit span needs {span_bits} bits at frac {lf} — over the wide-exp digit budget \
         ({}). A ~63-bit span means the logits are not exact dyadics at that frac.",
        crate::stark::wide_exp_ext::MAX_DELTA_BITS
    );
    assert!(
        smax_bits < crate::stark::wide_exp_ext::MAX_SMAX_BITS,
        "LM-head logit magnitude needs {smax_bits} bits at frac {lf} — over the wide-exp s_max \
         budget ({}).",
        crate::stark::wide_exp_ext::MAX_SMAX_BITS
    );
    let num_digits = ((span_bits + 7) / 8).max(4);

    if crate::runtime::flag("ZKML_WEXP_DELTA_CENSUS") {
        println!(
            "[WEXP-HEAD] n={} frac={lf} span_bits={span_bits} smax_bits={smax_bits} \
             num_digits={num_digits} (TABLE_BITS={span_bits})",
            logits.len()
        );
    }
    WideExpConfig { digit_bits: 8, num_digits, frac_bits: lf.max(1), out_frac_bits: 30 }
}

fn assert_softmax_degeneracy_is_data_explained(
    logits: &[B],
    cfg: &WideExpConfig,
    exp_int: &[i128],
    s: usize,
    voc: usize,
) {
    // `delta ≤ out_frac_bits/2` expressed at the scores' own fixed-point scale.
    let live_delta = ((cfg.out_frac_bits as i128) << cfg.frac_bits) / 2;
    for i in 0..s {
        let ints: Vec<i128> =
            dyadic_ints(&logits[i * voc..(i + 1) * voc], cfg.frac_bits, "head logits row — wide-exp digits");
        let mx = *ints.iter().max().expect("non-empty row");
        let within = ints.iter().filter(|&&z| mx - z <= live_delta).count();
        let live = exp_int[i * voc..(i + 1) * voc].iter().filter(|&&e| e != 0).count();
        assert!(
            live >= within,
            "degenerate LM-head softmax on row {i}: {live}/{voc} nonzero exp entries, but {within} \
             tokens are within half the exp table's dynamic range of the row max, so they cannot \
             underflow. The wide-exp frac_bits={} does not match the logits' own dyadic scale (see \
             `lm_head_wide_exp_cfg` / `field_finest_frac`).",
            cfg.frac_bits
        );
    }
}

fn requant_val(cell: &crate::resident::attn::ops::RequantCell, inv2: B) -> B {
    if cell.q_sign {
        -B::from(cell.q_mag) * inv2
    } else {
        B::from(cell.q_mag) * inv2
    }
}

fn derive_perm(gate: &[B], table_len: usize) -> Vec<usize> {
    gate.iter().map(|&g| (canonical(g) as usize) % table_len).collect()
}

fn naive_gemm(a: &[B], b: &[B], ni: usize, nk: usize, nj: usize) -> Vec<B> {
    let mut c = vec![B::zero(); ni * nj];
    for i in 0..ni {
        for j in 0..nj {
            let mut acc = B::zero();
            for k in 0..nk {
                acc += a[i * nk + k] * b[k * nj + j];
            }
            c[i * nj + j] = acc;
        }
    }
    c
}

fn transpose(m: &[B], rows: usize, cols: usize) -> Vec<B> {
    let mut t = vec![B::zero(); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = m[r * cols + c];
        }
    }
    t
}

/// Force a resident base buffer back to host and re-upload it: the per-op
/// round-trip a NON-resident prover pays at each inter-layer hand-off. Mirrors
/// `resident::spine::whole_model::roundtrip_base`.
fn roundtrip_base(p: &mut GpuPipeline, d: &DeviceResident<B>) -> DeviceResident<B> {
    let h = p.download_base(d);
    p.upload_base(&h)
}

#[inline]
fn handoff(p: &mut GpuPipeline, d: &DeviceResident<B>, resident: bool) -> DeviceResident<B> {
    if resident {
        d.clone()
    } else {
        roundtrip_base(p, d)
    }
}

#[inline]
fn reveal_resident<F: FnOnce() -> Vec<B>>(p: &mut GpuPipeline, len: usize, f: F) -> DeviceResident<B> {
    if p.is_timing_only() {
        p.adopt_resident_base(vec![B::zero(); len])
    } else {
        p.adopt_resident_base(f())
    }
}

#[inline]
fn cast_operand(p: &mut GpuPipeline, d: DeviceResident<B>, len: usize) -> DeviceResident<B> {
    if p.is_timing_only() {
        p.adopt_resident_base(vec![B::zero(); len])
    } else {
        d
    }
}

fn verify_claim(rs: &ResidentSumcheck, n_rounds: usize, label: &'static [u8]) -> bool {
    crate::profile::timed("hst.verify_claim", || {
        let mut vt = Transcript::new(label);
        match verify_ext(rs.claimed_sum, n_rounds, &rs.proof, &mut vt) {
            Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
            None => false,
        }
    })
}

// ===========================================================================
// Saved forward activations (host views) each backward block consumes: exposed
// in the outcome so the correctness gate can drive the INDEPENDENT block backward
// references with the same inputs.
// ===========================================================================

/// Head-0 / group-0 attention forward activations (host views) for the
/// attention-core backward: matches [`crate::resident::attn::block::HeadFwdSaved`].
#[derive(Clone)]
pub struct AttnSavedHost {
    pub n1_op: Vec<B>,
    pub q: Vec<B>,
    pub kt: Vec<B>,
    pub k: Vec<B>,
    pub v: Vec<B>,
    pub p: Vec<B>,
    pub av: Vec<B>,
    pub wq: Vec<B>,
    pub wo: Vec<B>,
}

/// MLP forward activations (host views) for the MLP backward.
#[derive(Clone)]
pub struct MlpSavedHost {
    pub xc: Vec<B>,
    pub normed: Vec<B>,
    pub up: Vec<B>,
    pub silu: Vec<B>,

    pub h_op: Vec<B>,
    pub perm: Vec<usize>,
}

// Resident head-0 saved handles (device-to-device into the backward).
struct AttnSavedDev {
    n1_op: DeviceResident<B>,
    q: DeviceResident<B>,
    kt: DeviceResident<B>,
    k: DeviceResident<B>,
    v: DeviceResident<B>,
    p: DeviceResident<B>,
    av: DeviceResident<B>,
    wq: DeviceResident<B>,
    wo: DeviceResident<B>,
}

struct MlpSavedDev {
    xc: DeviceResident<B>,
    normed: DeviceResident<B>,
    up: DeviceResident<B>,
    silu: DeviceResident<B>,
    /// See [`MlpSavedHost::h_op`]: the down-GEMM's actual left operand.
    h_op: DeviceResident<B>,
    perm: Vec<usize>,
    wgate: DeviceResident<B>,
    wup: DeviceResident<B>,
    wdown: DeviceResident<B>,
}

// ===========================================================================
// SHARED WEIGHT HANDLES: every weight uploaded to the device ONCE, its resident
// handle reused across every sequence of a batch (and, in the single-sequence
// path, across the one run). This is the crux of batch weight-side amortization:
// the H→D weight bytes (+ the fp8→field "master cast" `fp8_field`) are paid ONCE
// regardless of the batch size B, exactly like the production batched prover
// casts the fp32 masters to fp8 ONCE for the whole batch. Building this bundle up
// front changes NOTHING for the single-sequence path (each weight was already
// uploaded exactly once per run; uploads touch no transcript and only the ledger
// byte TOTAL, which is unchanged): so the single path stays byte-identical.
// ===========================================================================

/// One layer's attention weight handles (GQA), device-resident field views of the
/// fp8 masters. `wq`/`wo` per q-head, `wk`/`wv` per kv-group.
struct LayerAttnW {
    wq: Vec<DeviceResident<B>>,
    wo: Vec<DeviceResident<B>>,
    wk: Vec<DeviceResident<B>>,
    wv: Vec<DeviceResident<B>>,
    // Known fp8 scales (`fp8_finest_frac`), one per q-head / kv-group. Threaded
    // into the forward `witness_gemm_scaled` as `s_b` so each weight operand
    // decomposes to 1-3 int8 limbs instead of the ≤9 off-grid limbs. Bit-exact
    // (the recombine unscales by `2^-(s_a+s_b)`); the CPU mirror ignores them.
    wq_s: Vec<u32>,
    wo_s: Vec<u32>,
    wk_s: Vec<u32>,
    wv_s: Vec<u32>,
}

/// One layer's MLP weight + gather-table handles (already field).
struct LayerMlpW {
    wgate: DeviceResident<B>,
    wup: DeviceResident<B>,
    wdown: DeviceResident<B>,
    silu_table: DeviceResident<B>,
    deriv_table: DeviceResident<B>,
    // Known dyadic scales of the (fp8-derived) field weights: see `LayerAttnW`.
    wgate_s: u32,
    wup_s: u32,
    wdown_s: u32,
}

/// Every model weight, uploaded ONCE, shared across the batch.
struct SharedWeights {
    emb: DeviceResident<B>,
    wunemb: DeviceResident<B>,
    attn: Vec<LayerAttnW>,
    mlp: Vec<LayerMlpW>,
}

/// Upload every weight to the device ONCE (embedding, per-layer attention fp8
/// projections cast to field, per-layer MLP weights + silu/deriv tables, unembed).
/// The per-batch weight-side H→D + master-cast cost is paid exactly here, once.
fn upload_shared_weights(p: &mut GpuPipeline, model: &FaithfulModel) -> SharedWeights {
    let d = model.dims;
    let emb = p.upload_base(&model.emb);
    let wunemb = p.upload_base(&model.w_unemb);
    let mut attn = Vec::with_capacity(model.n_layer());
    let mut mlp = Vec::with_capacity(model.n_layer());
    for lw in &model.layers {
        attn.push(LayerAttnW {
            wq: (0..d.n_q_heads).map(|h| p.upload_base(&fp8_field(&lw.attn.wq[h]))).collect(),
            wo: (0..d.n_q_heads).map(|h| p.upload_base(&fp8_field(&lw.attn.wo[h]))).collect(),
            wk: (0..d.n_kv_heads).map(|g| p.upload_base(&fp8_field(&lw.attn.wk[g]))).collect(),
            wv: (0..d.n_kv_heads).map(|g| p.upload_base(&fp8_field(&lw.attn.wv[g]))).collect(),
            // Known fp8 scales, threaded into the forward projection GEMMs.
            wq_s: (0..d.n_q_heads).map(|h| fp8_finest_frac(&lw.attn.wq[h])).collect(),
            wo_s: (0..d.n_q_heads).map(|h| fp8_finest_frac(&lw.attn.wo[h])).collect(),
            wk_s: (0..d.n_kv_heads).map(|g| fp8_finest_frac(&lw.attn.wk[g])).collect(),
            wv_s: (0..d.n_kv_heads).map(|g| fp8_finest_frac(&lw.attn.wv[g])).collect(),
        });
        mlp.push(LayerMlpW {
            wgate: p.upload_base(&lw.mlp.wgate),
            wup: p.upload_base(&lw.mlp.wup),
            wdown: p.upload_base(&lw.mlp.wdown),
            silu_table: p.upload_base(&lw.mlp.silu_table),
            deriv_table: p.upload_base(&lw.mlp.deriv_table),
            // Known dyadic scales of the (fp8-derived) field MLP weights.
            wgate_s: field_finest_frac(&lw.mlp.wgate),
            wup_s: field_finest_frac(&lw.mlp.wup),
            wdown_s: field_finest_frac(&lw.mlp.wdown),
        });
    }
    SharedWeights { emb, wunemb, attn, mlp }
}

// ===========================================================================
// Per-block resident forward / backward (mirror the block modules' op sequences
// exactly, threaded through a SHARED GpuPipeline). Every O(2ⁿ) tensor is a
// resident handle; only weight uploads + FS scalars cross (reveals accounted
// separately).
// ===========================================================================

struct AttnFwdOut {
    x2: Vec<B>,
    x2_dev: DeviceResident<B>,
    frac_x2: u32,
    attn: Vec<B>,
    rs: ResidentSumcheck,
    reveal: usize,
    saved_host: AttnSavedHost,
    saved_dev: AttnSavedDev,
}

#[allow(clippy::too_many_arguments)]
fn attn_forward(
    p: &mut GpuPipeline,
    x_dev: &DeviceResident<B>,
    x_frac: u32,
    r: &[B],
    heads: &[HeadW<'_>],
    aw: &LayerAttnW,
    rope_cfg: &RopeConfig,
    dims: AttnDims,
    eq_f: &[E],
    eq_g: &[E],
    label: &'static [u8],
) -> AttnFwdOut {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let group = dims.group();
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    // KEYED `hst.attn_public`: per-block public parameters (wide-exp digit tables
    // + the s×s causal mask), rebuilt every block though they are layer-invariant.
    let attn_cfg = AttentionConfig::with_causal(dims.n_s_vars, dims.n_dim_vars, true);
    let (tables, (mask, mask_u64)) = crate::profile::timed("hst.attn_public", || {
        let tables = crate::resident::model::faithful_inference::cached_wide_exp_tables(attn_cfg.exp_cfg);
        let pair = crate::resident::model::faithful_inference::cached_causal_mask(s, s, None);
        (tables, pair)
    });
    let rope_out_frac = 9 + rope_cfg.table_frac_bits();
    let timing = p.is_timing_only();
    let mut reveal = 0usize;

    let n1_dev = p.rmsnorm_resident(x_dev, r, s, dm);
    let n1_in = cast_operand(p, n1_dev, s * dm);
    let (n1_op_dev, n1_fp8) = p.cast_resident::<Fp8>(&n1_in, x_frac);

    let n1_s = fp8_finest_frac(&n1_fp8);

    // per kv-group: K = fp8(rope(fp8(n1·Wk))), V = fp8(n1·Wv), Kᵀ.
    struct KvRes {
        v: DeviceResident<B>,
        v_fp8: Vec<Fp8>,
        k: DeviceResident<B>,
        kt: DeviceResident<B>,
        kt_s: u32,
        v_s: u32,
    }
    let mut kvres: Vec<KvRes> = Vec::with_capacity(dims.n_kv_heads);
    for g in 0..dims.n_kv_heads {
        let wk_dev = aw.wk[g].clone();
        let k_pre = p.witness_gemm_scaled(&n1_op_dev, &wk_dev, Some(n1_s), Some(aw.wk_s[g]), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);

        let k_roped_dev = p.rope_resident(&k_pre, rope_cfg, dims.n_s_vars, dims.n_dim_vars);

        let k_in = cast_operand(p, k_roped_dev, s * dh);
        let (k_dev, k_fp8) = p.cast_resident::<Fp8>(&k_in, rope_out_frac);
        // Kᵀ preserves the fp8 grid (a permutation) → same finest frac as K.
        let kt_s = fp8_finest_frac(&k_fp8);
        let kt_dev = p.transpose_resident(&k_dev, s, dh);
        let wv_dev = aw.wv[g].clone();
        let v_pre = p.witness_gemm_scaled(&n1_op_dev, &wv_dev, Some(n1_s), Some(aw.wv_s[g]), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        let v_in = cast_operand(p, v_pre, s * dh);
        let (v_dev, v_fp8) = p.cast_resident::<Fp8>(&v_in, x_frac);
        let v_s = fp8_finest_frac(&v_fp8);
        kvres.push(KvRes { v: v_dev, v_fp8, k: k_dev, kt: kt_dev, kt_s, v_s });
    }

    struct HeadTmp {
        num: DeviceResident<B>,
        u_int: Vec<i128>,
        denom: Vec<u128>,
        num_frac: u32,
    }
    let mut attn_frac = x_frac;
    let mut tmp: Vec<HeadTmp> = Vec::with_capacity(dims.n_q_heads);
    // saved head-0 handles
    let mut saved_q: Option<DeviceResident<B>> = None;
    let mut saved_p: Option<DeviceResident<B>> = None;
    let mut saved_av: Option<DeviceResident<B>> = None;
    let mut saved_wq: Option<DeviceResident<B>> = None;
    let mut saved_wo: Option<DeviceResident<B>> = None;
    for h in 0..dims.n_q_heads {
        let g = h / group;
        let wq_dev = aw.wq[h].clone();
        let q_pre = p.witness_gemm_scaled(&n1_op_dev, &wq_dev, Some(n1_s), Some(aw.wq_s[h]), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        // RoPE apply: resident device op.
        let q_roped_dev = p.rope_resident(&q_pre, rope_cfg, dims.n_s_vars, dims.n_dim_vars);
        let q_in = cast_operand(p, q_roped_dev, s * dh);
        let (q_dev, q_fp8) = p.cast_resident::<Fp8>(&q_in, rope_out_frac);
        let q_s = fp8_finest_frac(&q_fp8);
        // scores = Q·Kᵀ: both operands fp8-cast, both scales known.
        let scores = p.witness_gemm_scaled(&q_dev, &kvres[g].kt, Some(q_s), Some(kvres[g].kt_s), dims.n_s_vars, dims.n_dim_vars, dims.n_s_vars);
        // √d scale + causal mask: resident device op.
        let scaled_dev = p.affine_resident_u64(&scores, c_scale, &mask, &mask_u64);

        let exp_dev = p.wide_exp_resident(&scaled_dev, &tables, &attn_cfg.exp_cfg, s, s);
        let denom = p.softmax_rowsum(&exp_dev, s, s);
        // av = P·V: P (wide-exp softmax numerator) is off-grid (None); V is fp8-cast.
        let av = p.witness_gemm_scaled(&exp_dev, &kvres[g].v, None, Some(kvres[g].v_s), dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);
        let wo_dev = aw.wo[h].clone();
        // num = AV·Wo: AV (a general field product) is off-grid (None); Wo is fp8.
        let num = p.witness_gemm_scaled(&av, &wo_dev, None, Some(aw.wo_s[h]), dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars);
        let vf = fp8_finest_frac(&kvres[g].v_fp8);
        let wf = fp8_finest_frac(heads[h].wo);
        let num_frac = vf + wf;

        let u_int: Vec<i128> = if timing {
            Vec::new()
        } else {
            dyadic_ints(num.host_view(), num_frac, "attn head num (AV·Wo) — softmax numerator reveal")
        };
        attn_frac = attn_frac.max(num_frac);
        if h == 0 {
            saved_q = Some(q_dev);
            saved_p = Some(exp_dev);
            saved_av = Some(av.clone());
            saved_wq = Some(wq_dev);
            saved_wo = Some(wo_dev);
        }
        tmp.push(HeadTmp { num, u_int, denom, num_frac });
    }

    let inv2 = pow2::<B>(-(attn_frac as i32));
    let mut attn = if timing { Vec::new() } else { vec![B::from(0u64); s * dm] };
    for t in &tmp {
        reveal += s * 16; // per-row denominators (u128 each)
        reveal += (s * dm) * (2 * BASE_ELEM_BYTES); // q + rem per element
        let _ = &t.num; // resident numerator (kept resident; requant consumes it on device)

        let up = attn_frac - t.num_frac;
        let cells = p.requant(&t.u_int, &t.denom, up, s, dm);
        if !timing {
            for k in 0..s * dm {
                attn[k] += requant_val(&cells[k], inv2);
            }
        }
    }
    let attn_dev = if timing {
        p.adopt_resident_base(vec![B::zero(); s * dm])
    } else {
        p.adopt_resident_base(attn.clone())
    };

    let x2_sum_dev = p.add_resident(x_dev, &attn_dev);
    let x2_in = cast_operand(p, x2_sum_dev, s * dm);
    let (x2c_dev, x2q) = p.cast_resident::<Bf16>(&x2_in, attn_frac);

    let (x2, frac_x2) = if timing {
        (Vec::new(), 0u32)
    } else {
        let x2v: Vec<B> = x2q.iter().map(|q| q.to_field::<B>()).collect();
        let f = field_finest_frac(&x2v);
        (x2v, f)
    };
    let x2_dev = x2c_dev;

    // prove the attn claim.
    let f = p.restrict(&attn_dev, eq_f, s, dm, true);
    let g = p.restrict(&attn_dev, eq_g, s, dm, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);

    // head-0 saved.
    let k0 = kvres[0].k.clone();
    let kt0 = kvres[0].kt.clone();
    let v0 = kvres[0].v.clone();
    let saved_dev = AttnSavedDev {
        n1_op: n1_op_dev,
        q: saved_q.unwrap(),
        kt: kt0,
        k: k0,
        v: v0,
        p: saved_p.unwrap(),
        av: saved_av.unwrap(),
        wq: saved_wq.unwrap(),
        wo: saved_wo.unwrap(),
    };

    let saved_host = if timing {
        AttnSavedHost {
            n1_op: Vec::new(), q: Vec::new(), kt: Vec::new(), k: Vec::new(), v: Vec::new(),
            p: Vec::new(), av: Vec::new(), wq: Vec::new(), wo: Vec::new(),
        }
    } else {
        AttnSavedHost {
            n1_op: saved_dev.n1_op.host_view().to_vec(),
            q: saved_dev.q.host_view().to_vec(),
            kt: saved_dev.kt.host_view().to_vec(),
            k: saved_dev.k.host_view().to_vec(),
            v: saved_dev.v.host_view().to_vec(),
            p: saved_dev.p.host_view().to_vec(),
            av: saved_dev.av.host_view().to_vec(),
            wq: saved_dev.wq.host_view().to_vec(),
            wo: saved_dev.wo.host_view().to_vec(),
        }
    };
    AttnFwdOut { x2, x2_dev, frac_x2, attn, rs, reveal, saved_host, saved_dev }
}

struct MlpFwdOut {
    out: Vec<B>,
    rs: ResidentSumcheck,
    saved_host: MlpSavedHost,
    saved_dev: MlpSavedDev,
}

#[allow(clippy::too_many_arguments)]
fn mlp_forward(
    p: &mut GpuPipeline,
    x_dev: &DeviceResident<B>,
    frac: u32,
    mw: &LayerMlpW,
    rf: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dm: usize,
    df: usize,
    label: &'static [u8],
) -> MlpFwdOut {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let timing = p.is_timing_only();

    let x_in = cast_operand(p, x_dev.clone(), rows * dmodel);
    let (xc_dev, xc_q) = p.cast_resident::<Bf16>(&x_in, frac);
    let normed = p.rmsnorm_resident(&xc_dev, rf, rows, dmodel);
    let wgate_dev = mw.wgate.clone();
    let wup_dev = mw.wup.clone();
    // normed is a bf16-derived rmsnorm activation (off-grid, None); the gate/up/down
    // weights are fp8-derived with known dyadic scales.
    let gate = p.witness_gemm_scaled(&normed, &wgate_dev, None, Some(mw.wgate_s), r0, dm, df);
    let up = p.witness_gemm_scaled(&normed, &wup_dev, None, Some(mw.wup_s), r0, dm, df);
    let table_dev = mw.silu_table.clone();

    let perm = if timing {
        vec![0usize; gate.len()]
    } else {
        derive_perm(gate.host_view(), mw.silu_table.len())
    };
    let silu = p.gather_resident(&table_dev, &perm);
    let h = p.hadamard_resident(&silu, &up);
    let wdown_dev = mw.wdown.clone();

    let (h_op, h_s) = if timing {
        let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dff]);
        let (op, _q) = p.cast_resident::<Fp8>(&staged, 0);
        (op, 0u32)
    } else {
        // The analytic frac of `h`, from PUBLIC leaves, mirroring the chain this
        // function computes: xc(format) → normed(·rf) → up(·Wup) → h(⊙silu).
        use crate::scale::{gather, hadamard, leaf_frac, mul, rowscale, Frac};
        let table_h = p.materialize(&table_dev);
        let xc_frac = crate::scale::quantized_frac(&xc_q);
        let rf_frac = leaf_frac(rf).expect("MLP rsqrt row scalar is a bounded dyadic leaf");
        let silu_frac = gather(leaf_frac(&table_h).expect("SiLU table is a bounded dyadic leaf"));
        let up_frac = mul(rowscale(xc_frac, rf_frac), Frac(mw.wup_s));
        let e = crate::resident::mlp::sound::cast_h_operand(p, &h, hadamard(silu_frac, up_frac));
        (e.h_op, e.h_s)
    };

    // BOTH factors are now fp8 tensors on a known grid, so both scales are stated
    // (this is what the `None` on the left used to throw away).
    let out = p.witness_gemm_scaled(&h_op, &wdown_dev, Some(h_s), Some(mw.wdown_s), r0, df, dm);

    let f = p.restrict(&out, eq_f, rows, dmodel, true);
    let g = p.restrict(&out, eq_g, rows, dmodel, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);

    let saved_host = if timing {
        MlpSavedHost {
            xc: Vec::new(), normed: Vec::new(), up: Vec::new(), silu: Vec::new(),
            h_op: Vec::new(), perm: perm.clone(),
        }
    } else {
        MlpSavedHost {
            xc: xc_dev.host_view().to_vec(),
            normed: normed.host_view().to_vec(),
            up: up.host_view().to_vec(),
            silu: silu.host_view().to_vec(),
            h_op: h_op.host_view().to_vec(),
            perm: perm.clone(),
        }
    };
    let saved_dev =
        MlpSavedDev { xc: xc_dev, normed, up, silu, h_op, perm, wgate: wgate_dev, wup: wup_dev, wdown: wdown_dev };
    let out_host = if timing { Vec::new() } else { out.host_view().to_vec() };
    MlpFwdOut { out: out_host, rs, saved_host, saved_dev }
}

struct AttnBwdOut {
    grad_wq: Vec<B>,
    grad_n1: Vec<B>,
    grad_n1_dev: DeviceResident<B>,
    rs: ResidentSumcheck,
    reveal: usize,
}

/// The attention-core backward WITHOUT the SGD update or the grad_Wq sum-check ,
/// just the resident grad_Wq (WEIGHT gradient) + grad_n1 (activation adjoint down).
/// Both the single-sequence wrapper and the batched prover build on this: the
/// single path SGDs + proves grad_Wq immediately; the batch SUMS grad_Wq across B,
/// does ONE SGD, and proves the summed grad ONCE (the weight-side amortization).
struct AttnBwdCore {
    grad_wq_dev: DeviceResident<B>,
    grad_n1_dev: DeviceResident<B>,
    reveal: usize,
}

fn attn_backward_core(
    p: &mut GpuPipeline,
    grad_attn_dev: &DeviceResident<B>,
    saved: &AttnSavedDev,
    dims: AttnDims,
) -> AttnBwdCore {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    let zero_mask = vec![B::from(0u64); s * s];
    let mut reveal = 0usize;

    // O-proj backward: grad_av = grad_attn·Woᵀ ; grad_Wo = avᵀ·grad_attn.
    let wot = p.transpose_resident(&saved.wo, dh, dm);
    let grad_av = p.witness_gemm(grad_attn_dev, &wot, dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
    let avt = p.transpose_resident(&saved.av, s, dh);
    let _grad_wo = p.witness_gemm(&avt, grad_attn_dev, dims.n_dim_vars, dims.n_s_vars, dims.n_model_vars);

    // P·V backward: grad_P = grad_av·Vᵀ ; grad_V = Pᵀ·grad_av.
    let vt = p.transpose_resident(&saved.v, s, dh);
    let grad_p = p.witness_gemm(&grad_av, &vt, dims.n_s_vars, dims.n_dim_vars, dims.n_s_vars);
    let pt = p.transpose_resident(&saved.p, s, s);
    let _grad_v = p.witness_gemm(&pt, &grad_av, dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);

    reveal += s * BASE_ELEM_BYTES;
    let dot = p.rowdot(&saved.p, &grad_p, s, s);
    let grad_scaled = reveal_resident(p, s * s, || {
        let (pv, gv) = (saved.p.host_view(), grad_p.host_view());
        (0..s)
            .flat_map(|i| (0..s).map(move |j| (i, j)))
            .map(|(i, j)| pv[i * s + j] * (gv[i * s + j] - dot[i]))
            .collect()
    });

    // √d backward `grad_scores = grad_scaled·2^-½`: resident device op.
    let grad_scores = p.affine_resident(&grad_scaled, c_scale, &zero_mask);

    // QKᵀ backward: grad_Q = grad_scores·K ; grad_K = grad_scoresᵀ·Q.
    let grad_q = p.witness_gemm(&grad_scores, &saved.k, dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);
    let gst = p.transpose_resident(&grad_scores, s, s);
    let _grad_k = p.witness_gemm(&gst, &saved.q, dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);
    let _ = &saved.kt;

    // projection backward: grad_Wq = n1ᵀ·grad_Q ; grad_n1 = grad_Q·Wqᵀ.
    let n1t = p.transpose_resident(&saved.n1_op, s, dm);
    let grad_wq = p.witness_gemm(&n1t, &grad_q, dims.n_model_vars, dims.n_s_vars, dims.n_dim_vars);
    let wqt = p.transpose_resident(&saved.wq, dm, dh);
    let grad_n1 = p.witness_gemm(&grad_q, &wqt, dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars);
    AttnBwdCore { grad_wq_dev: grad_wq, grad_n1_dev: grad_n1, reveal }
}

#[allow(clippy::too_many_arguments)]
fn attn_backward(
    p: &mut GpuPipeline,
    grad_attn_dev: &DeviceResident<B>,
    saved: &AttnSavedDev,
    dims: AttnDims,
    eq_f: &[E],
    eq_g: &[E],
    lr: B,
    label: &'static [u8],
) -> AttnBwdOut {
    let (dm, dh) = (dims.dm(), dims.dh());
    let core = attn_backward_core(p, grad_attn_dev, saved, dims);
    let _wq_new = p.sgd_update(&saved.wq, &core.grad_wq_dev, lr);
    let f = p.restrict(&core.grad_wq_dev, eq_f, dm, dh, true);
    let g = p.restrict(&core.grad_wq_dev, eq_g, dm, dh, true);
    let mut ptr = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut ptr);
    AttnBwdOut {
        grad_wq: p.host_or_absent(&core.grad_wq_dev).unwrap_or_default(), // SEAM 19
        grad_n1: p.host_or_absent(&core.grad_n1_dev).unwrap_or_default(),
        grad_n1_dev: core.grad_n1_dev,
        rs,
        reveal: core.reveal,
    }
}

struct MlpBwdOut {
    grad_x: Vec<B>,
    grad_x_dev: DeviceResident<B>,
    rs: ResidentSumcheck,
}

/// The MLP backward WITHOUT the SGD updates: the resident weight gradients
/// (grad_Wgate/Wup/Wdown) + grad_x (the activation adjoint, which is proved
/// per-sequence in BOTH paths). The single wrapper SGDs the 3 weights immediately;
/// the batch SUMS each weight grad across B and does ONE SGD per weight.
struct MlpBwdCore {
    grad_wgate_dev: DeviceResident<B>,
    grad_wup_dev: DeviceResident<B>,
    grad_wdown_dev: DeviceResident<B>,
    grad_x_dev: DeviceResident<B>,
}

#[allow(clippy::too_many_arguments)]
fn mlp_backward_core(
    p: &mut GpuPipeline,
    grad_out_dev: &DeviceResident<B>,
    saved: &MlpSavedDev,
    rf: &[B],
    deriv_dev: &DeviceResident<B>,
    r0: usize,
    dm: usize,
    df: usize,
) -> MlpBwdCore {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let inv_n = pow2::<B>(-(dm as i32));
    let coef = drmsnorm_coef(rf, inv_n);

    let wdownt = p.transpose_resident(&saved.wdown, dff, dmodel);
    let grad_h = p.witness_gemm(grad_out_dev, &wdownt, r0, dm, df);
    let ht = p.transpose_resident(&saved.h_op, rows, dff);
    let grad_wdown = p.witness_gemm(&ht, grad_out_dev, df, r0, dm);

    let (grad_silu, grad_up) = p.dmul_resident(&grad_h, &saved.up, &saved.silu);
    let silu_prime = p.gather_resident(deriv_dev, &saved.perm);
    let grad_gate = p.hadamard_resident(&grad_silu, &silu_prime);

    let wgatet = p.transpose_resident(&saved.wgate, dmodel, dff);
    let grad_normed_g = p.witness_gemm(&grad_gate, &wgatet, r0, df, dm);
    let normedt = p.transpose_resident(&saved.normed, rows, dmodel);
    let grad_wgate = p.witness_gemm(&normedt, &grad_gate, dm, r0, df);

    let wupt = p.transpose_resident(&saved.wup, dmodel, dff);
    let grad_normed_u = p.witness_gemm(&grad_up, &wupt, r0, df, dm);
    let grad_wup = p.witness_gemm(&normedt, &grad_up, dm, r0, df);

    let grad_normed = p.add_resident(&grad_normed_g, &grad_normed_u);
    let grad_x = p.drmsnorm_resident(&grad_normed, &saved.xc, rf, &coef, rows, dmodel);
    MlpBwdCore { grad_wgate_dev: grad_wgate, grad_wup_dev: grad_wup, grad_wdown_dev: grad_wdown, grad_x_dev: grad_x }
}

#[allow(clippy::too_many_arguments)]
fn mlp_backward(
    p: &mut GpuPipeline,
    grad_out_dev: &DeviceResident<B>,
    saved: &MlpSavedDev,
    rf: &[B],
    deriv_dev: &DeviceResident<B>,
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dm: usize,
    df: usize,
    lr: B,
    label: &'static [u8],
) -> MlpBwdOut {
    let (rows, dmodel) = (1usize << r0, 1usize << dm);
    let core = mlp_backward_core(p, grad_out_dev, saved, rf, deriv_dev, r0, dm, df);
    let _wgate_new = p.sgd_update(&saved.wgate, &core.grad_wgate_dev, lr);
    let _wup_new = p.sgd_update(&saved.wup, &core.grad_wup_dev, lr);
    let _wdown_new = p.sgd_update(&saved.wdown, &core.grad_wdown_dev, lr);

    let f = p.restrict(&core.grad_x_dev, eq_f, rows, dmodel, true);
    let g = p.restrict(&core.grad_x_dev, eq_g, rows, dmodel, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);
    // SEAM 19
    let grad_x = p.host_or_absent(&core.grad_x_dev).unwrap_or_default();
    MlpBwdOut { grad_x, grad_x_dev: core.grad_x_dev, rs }
}

struct HeadCeGradOut {
    grad_logits: Vec<B>,
    grad_logits_dev: DeviceResident<B>,
    rs: ResidentSumcheck,
    reveal: usize,
}

#[allow(clippy::too_many_arguments)]
fn head_ce_grad(
    p: &mut GpuPipeline,
    logits_dev: &DeviceResident<B>,
    logits_host: &[B],
    targets: &[usize],
    eq_f: &[E],
    eq_g: &[E],
    n_s_vars: usize,
    n_dim_vars: usize,
    n_vocab_vars: usize,
    label: &'static [u8],
) -> HeadCeGradOut {
    let timing = p.is_timing_only();
    let (s, voc) = (1usize << n_s_vars, 1usize << n_vocab_vars);

    let head_cfg = if timing {
        AttentionConfig::with_causal(n_s_vars, n_dim_vars, false).exp_cfg
    } else {
        lm_head_wide_exp_cfg(logits_host)
    };
    // KEYED `hst.attn_public`: the LM head's wide-exp digit tables (same kind of
    // public-parameter build as the attention block's).
    let tables = crate::profile::timed("hst.attn_public", || WideExpTables::<B>::new(head_cfg));

    let exp_dev = p.wide_exp_resident(logits_dev, &tables, &head_cfg, s, voc);
    // Σexp per-row denominator (REVEAL): resident device op.
    let denom = p.softmax_rowsum(&exp_dev, s, voc);

    let exp_int: Vec<i128> = if timing {
        Vec::new()
    } else {
        dyadic_ints(exp_dev.host_view(), 0, "attn softmax exp (wide-exp integer numerators)")
    };
    if !timing {
        assert_softmax_degeneracy_is_data_explained(logits_host, &head_cfg, &exp_int, s, voc);
    }
    let mut reveal = s * 16; // per-row denominators (u128)
    reveal += (s * voc) * (2 * BASE_ELEM_BYTES); // requant q + rem per element
    let inv = pow2::<B>(-(HEAD_SOFTMAX_FRAC as i32));
    // softmax = round(exp·2^F / Σexp): resident requant device op (REVEAL q/rem).
    let cells = p.requant(&exp_int, &denom, HEAD_SOFTMAX_FRAC, s, voc);
    let grad_logits = if timing {
        Vec::new()
    } else {
        let mut gl = vec![B::from(0u64); s * voc];
        for i in 0..s {
            for j in 0..voc {
                let sm = requant_val(&cells[i * voc + j], inv);
                let oh = if j == targets[i] { B::from(1u64) } else { B::from(0u64) };
                gl[i * voc + j] = sm - oh;
            }
        }
        gl
    };
    let grad_logits_dev = if timing {
        p.adopt_resident_base(vec![B::zero(); s * voc])
    } else {
        p.adopt_resident_base(grad_logits.clone())
    };
    // Prove the CE-grad claim (representative cost of the whole softmax/CE chain).
    let f = p.restrict(&grad_logits_dev, eq_f, s, voc, true);
    let g = p.restrict(&grad_logits_dev, eq_g, s, voc, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);
    HeadCeGradOut { grad_logits, grad_logits_dev, rs, reveal }
}

// ===========================================================================
// Whole-model resident faithful prove (forward + backward + SGD, one pipeline).
// ===========================================================================

pub struct FaithfulModelOutcome {
    // forward
    pub x2s: Vec<Vec<B>>,
    pub attns: Vec<Vec<B>>,
    pub outs: Vec<Vec<B>>,
    pub logits: Vec<B>,
    pub grad_logits: Vec<B>, // REAL CE-grad = softmax(logits) − onehot(target), computed internally
    pub fracs: Vec<u32>, // per-layer frac feeding the next boundary cast
    pub attn_saved: Vec<AttnSavedHost>,
    pub mlp_saved: Vec<MlpSavedHost>,
    // backward
    pub grad_x0: Vec<B>,
    pub grad_e: Vec<B>,
    pub grad_w_unemb: Vec<B>,
    pub attn_grad_wq: Vec<Vec<B>>,
    pub attn_grad_n1: Vec<Vec<B>>,
    pub mlp_grad_x: Vec<Vec<B>>,
    // proofs
    pub claims: Vec<ResidentSumcheck>,
    pub all_verified: bool,
    pub total_rounds: usize,
    // residency
    pub ledger: TransferLedger,
    pub reveal_d2h_bytes: usize,
}

pub fn resident_faithful_model(
    model: &FaithfulModel,
    rnd: &ModelRandom,
    resident: bool,
    label: &'static [u8],
) -> FaithfulModelOutcome {
    let d = model.dims;
    let (s, dm) = (d.s(), d.dm());
    let (nm, nd, nvoc) = (d.n_model_vars, d.n_dim_vars, model.n_vocab_vars);
    let nf = model.n_ff_vars;
    let voc = 1usize << nvoc;
    let l = model.n_layer();
    let lr = model.lr;
    let rope_cfg = RopeConfig::llama(d.n_s_vars, nd, 0);

    let mut p = GpuPipeline::new();

    if resident && crate::runtime::flag("ZKML_TIMING_ONLY") {
        p.set_timing_only(true);
    }
    let mut claims: Vec<ResidentSumcheck> = Vec::new();
    let mut verified: Vec<bool> = Vec::new();
    let mut reveal_total = 0usize;

    // Every weight uploaded to the device ONCE (embedding, per-layer attn fp8
    // projections, per-layer MLP weights + tables, unembed). In the single-sequence
    // path this is exactly one upload per weight per run: byte-identical to the old
    // in-helper uploads; the amortization payoff is in the BATCHED prove, where the
    // SAME handles are reused across B sequences.
    let shared = upload_shared_weights(&mut p, model);
    let emb_dev = shared.emb.clone();

    // ---- embed: x0 = onehot · E  (one-time uploads: onehot + E) ---------------
    let mut onehot = vec![B::from(0u64); s * voc];
    for (pos, &tok) in model.tokens.iter().enumerate() {
        onehot[pos * voc + tok] = B::from(1u64);
    }
    let onehot_dev = p.upload_base(&onehot);
    let x0_dev = p.witness_gemm(&onehot_dev, &emb_dev, d.n_s_vars, nvoc, nm); // s×dm

    // ---- forward: L faithful layers, x2 carries the resident stream -----------
    let mut cur = handoff(&mut p, &x0_dev, resident); // x0 into layer 0
    let mut cur_frac = model.x_frac;
    let mut x2s = Vec::with_capacity(l);
    let mut attns = Vec::with_capacity(l);
    let mut outs = Vec::with_capacity(l);
    let mut fracs = Vec::with_capacity(l);
    let mut attn_saved = Vec::with_capacity(l);
    let mut mlp_saved = Vec::with_capacity(l);
    let mut attn_saved_dev: Vec<AttnSavedDev> = Vec::with_capacity(l);
    let mut mlp_saved_dev: Vec<MlpSavedDev> = Vec::with_capacity(l);
    let mut x2_devs: Vec<DeviceResident<B>> = Vec::with_capacity(l);

    for li in 0..l {
        let lw = &model.layers[li];
        let heads: Vec<HeadW> =
            (0..d.n_q_heads).map(|h| HeadW { wq: &lw.attn.wq[h], wo: &lw.attn.wo[h] }).collect();
        let af = attn_forward(
            &mut p, &cur, cur_frac, &rnd.r, &heads, &shared.attn[li], &rope_cfg, d, &rnd.attn_eq_f[li],
            &rnd.attn_eq_g[li], b"faithful-attn-fwd",
        );
        claims.push(af.rs.clone());
        verified.push(verify_claim(&af.rs, nm, b"faithful-attn-fwd"));
        reveal_total += af.reveal;

        // x2 feeds BOTH the MLP block and the next layer (resident, two consumers).
        let x2_dev = af.x2_dev.clone();
        let mlp_in = handoff(&mut p, &x2_dev, resident);
        let mf = mlp_forward(
            &mut p, &mlp_in, af.frac_x2, &shared.mlp[li],
            &rnd.r, &rnd.mlp_eq_f[li], &rnd.mlp_eq_g[li], d.n_s_vars, nm, nf, b"faithful-mlp-fwd",
        );
        claims.push(mf.rs.clone());
        verified.push(verify_claim(&mf.rs, nm, b"faithful-mlp-fwd"));

        x2s.push(af.x2.clone());
        attns.push(af.attn.clone());
        outs.push(mf.out.clone());
        fracs.push(af.frac_x2);
        attn_saved.push(af.saved_host.clone());
        mlp_saved.push(mf.saved_host.clone());
        attn_saved_dev.push(af.saved_dev);
        mlp_saved_dev.push(mf.saved_dev);
        x2_devs.push(x2_dev.clone());

        // next layer's attention input = this layer's x2 (resident hand-off).
        cur = handoff(&mut p, &x2_dev, resident);
        cur_frac = af.frac_x2;
    }

    // ---- head: normed = rmsnorm(x_L) ; logits = normed · W_unemb --------------
    let x_final_dev = cur.clone(); // = last x2 (resident)
    let normed_dev = p.rmsnorm_resident(&x_final_dev, &rnd.r, s, dm);
    let wunemb_dev = shared.wunemb.clone();
    let logits_dev = p.witness_gemm(&normed_dev, &wunemb_dev, d.n_s_vars, nm, nvoc); // s×voc

    let logits = p.host_or_absent(&logits_dev).unwrap_or_default();
    {
        let f = p.restrict(&logits_dev, &rnd.head_eq_f, s, voc, true);
        let g = p.restrict(&logits_dev, &rnd.head_eq_g, s, voc, true);
        let mut pt = Transcript::new(b"faithful-head-fwd");
        let rs = p.sumcheck_resident(&f, &g, &mut pt);
        verified.push(verify_claim(&rs, nvoc, b"faithful-head-fwd"));
        claims.push(rs);
    }

    // ---- head CE-grad: grad_logits = softmax(logits) − onehot(target) ---------
    // Computed INTERNALLY (real softmax/CE over the full vocab), not exogenous.
    let ce = head_ce_grad(
        &mut p, &logits_dev, &logits, &rnd.targets, &rnd.head_cegrad_eq_f, &rnd.head_cegrad_eq_g,
        d.n_s_vars, nd, nvoc, b"faithful-head-cegrad",
    );
    verified.push(verify_claim(&ce.rs, nvoc, b"faithful-head-cegrad"));
    claims.push(ce.rs.clone());
    reveal_total += ce.reveal;
    let grad_logits = ce.grad_logits.clone();
    let grad_logits_dev = ce.grad_logits_dev;

    // ---- head backward: grad_logits → grad_normed / grad_W_unemb → grad_x_L ---
    let wunemb_t = p.transpose_resident(&wunemb_dev, dm, voc); // (voc × dm)
    let grad_normed = p.witness_gemm(&grad_logits_dev, &wunemb_t, d.n_s_vars, nvoc, nm); // s×dm
    let normed_t = p.transpose_resident(&normed_dev, s, dm); // (dm × s)
    let grad_w_unemb = p.witness_gemm(&normed_t, &grad_logits_dev, nm, d.n_s_vars, nvoc); // dm×voc
    let inv_n = pow2::<B>(-(nm as i32));
    let coef_head = drmsnorm_coef(&rnd.r, inv_n);
    let grad_x_final = p.drmsnorm_resident(&grad_normed, &x_final_dev, &rnd.r, &coef_head, s, dm);
    let _wunemb_new = p.sgd_update(&wunemb_dev, &grad_w_unemb, lr);
    {
        let f = p.restrict(&grad_w_unemb, &rnd.head_bwd_eq_f, dm, voc, true);
        let g = p.restrict(&grad_w_unemb, &rnd.head_bwd_eq_g, dm, voc, true);
        let mut pt = Transcript::new(b"faithful-head-bwd");
        let rs = p.sumcheck_resident(&f, &g, &mut pt);
        verified.push(verify_claim(&rs, nvoc, b"faithful-head-bwd"));
        claims.push(rs);
    }
    let grad_w_unemb_host = p.host_or_absent(&grad_w_unemb).unwrap_or_default(); // SEAM 19

    // ---- backward through L layers, top-down (representative adjoint chain) ----
    let mut grad_above = handoff(&mut p, &grad_x_final, resident); // grad on x_L
    let mut attn_grad_wq = vec![Vec::new(); l];
    let mut attn_grad_n1 = vec![Vec::new(); l];
    let mut mlp_grad_x = vec![Vec::new(); l];
    for li in (0..l).rev() {
        // MLP backward (exogenous grad_out) → grad_x on x2 (from the MLP path).
        let grad_out_dev = p.upload_base(&rnd.mlp_grad_out[li]);
        let mb = mlp_backward(
            &mut p, &grad_out_dev, &mlp_saved_dev[li], &rnd.r, &shared.mlp[li].deriv_table, &rnd.mlp_bwd_eq_f[li],
            &rnd.mlp_bwd_eq_g[li], d.n_s_vars, nm, nf, lr, b"faithful-mlp-bwd",
        );
        claims.push(mb.rs.clone());
        verified.push(verify_claim(&mb.rs, nm, b"faithful-mlp-bwd"));
        mlp_grad_x[li] = mb.grad_x.clone();

        // grad on x2 = (adjoint from above) + (grad from the MLP path).
        let grad_x2 = p.add_resident(&grad_above, &mb.grad_x_dev);
        let grad_attn = handoff(&mut p, &grad_x2, resident);

        // attention-core backward → grad_n1 (representative adjoint down).
        let ab = attn_backward(
            &mut p, &grad_attn, &attn_saved_dev[li], d, &rnd.attn_bwd_eq_f[li], &rnd.attn_bwd_eq_g[li], lr,
            b"faithful-attn-bwd",
        );
        claims.push(ab.rs.clone());
        verified.push(verify_claim(&ab.rs, nd, b"faithful-attn-bwd"));
        reveal_total += ab.reveal;
        attn_grad_wq[li] = ab.grad_wq.clone();
        attn_grad_n1[li] = ab.grad_n1.clone();

        grad_above = handoff(&mut p, &ab.grad_n1_dev, resident); // feed layer below
    }
    // SEAM 19: a no-oracle placeholder is ABSENT, not empty (GpuPipeline::host_or_absent).
    let grad_x0 = p.host_or_absent(&grad_above).unwrap_or_default();

    // ---- embed backward: grad_E = onehotᵀ · grad_x0 ; SGD E -------------------
    let onehot_t = p.transpose_resident(&onehot_dev, s, voc); // (voc × s)
    let grad_e = p.witness_gemm(&onehot_t, &grad_above, nvoc, d.n_s_vars, nm); // voc×dm
    let _emb_new = p.sgd_update(&emb_dev, &grad_e, lr);
    {
        let f = p.restrict(&grad_e, &rnd.emb_eq_f, voc, dm, true);
        let g = p.restrict(&grad_e, &rnd.emb_eq_g, voc, dm, true);
        let mut pt = Transcript::new(b"faithful-embed-bwd");
        let rs = p.sumcheck_resident(&f, &g, &mut pt);
        verified.push(verify_claim(&rs, nm, b"faithful-embed-bwd"));
        claims.push(rs);
    }
    let grad_e_host = p.host_or_absent(&grad_e).unwrap_or_default(); // SEAM 19

    let total_rounds: usize = claims.iter().map(|c| c.point.len()).sum();
    let all_verified = verified.iter().all(|&v| v);
    FaithfulModelOutcome {
        x2s, attns, outs, logits, grad_logits, fracs, attn_saved, mlp_saved,
        grad_x0, grad_e: grad_e_host, grad_w_unemb: grad_w_unemb_host, attn_grad_wq, attn_grad_n1, mlp_grad_x,
        claims, all_verified, total_rounds, ledger: p.ledger(), reveal_d2h_bytes: reveal_total,
    }
}

/// The batched resident faithful prove outcome.
pub struct BatchedFaithfulOutcome {
    pub b: usize,
    // per-sequence activation outputs (for the bit-exact gate vs B single proves).
    pub logits: Vec<Vec<B>>,
    pub grad_logits: Vec<Vec<B>>,
    pub grad_x0: Vec<Vec<B>>,
    // summed WEIGHT gradients (the batch reduction: ONE update was applied over these).
    pub attn_grad_wq_sum: Vec<Vec<B>>, // per layer
    pub grad_w_unemb_sum: Vec<B>,
    pub grad_e_sum: Vec<B>,
    // proofs: per-seq activation claims + the shared weight-side claims.
    pub claims: Vec<ResidentSumcheck>,
    pub all_verified: bool,
    pub total_rounds: usize,
    pub ledger: TransferLedger,
    pub reveal_d2h_bytes: usize,
}

fn accumulate(p: &mut GpuPipeline, acc: &mut Option<DeviceResident<B>>, g: DeviceResident<B>) {
    *acc = Some(match acc.take() {
        None => g,
        Some(a) => p.add_resident(&a, &g),
    });
}

/// Run the whole L-layer FAITHFUL transformer training step RESIDENT over a BATCH
/// of `tokens_batch.len()` sequences (each `2^n_s_vars` tokens), sharing every
/// weight. See the module comment above for the amortization contract. `resident`
/// chains inter-layer hand-offs device-to-device (`false` = the round-trip A/B).
pub fn resident_faithful_model_batched(
    model: &FaithfulModel,
    tokens_batch: &[Vec<usize>],
    rnd: &ModelRandom,
    resident: bool,
    label: &'static [u8],
) -> BatchedFaithfulOutcome {
    let _ = label;
    let d = model.dims;
    let (s, dm) = (d.s(), d.dm());
    let (nm, nd, nvoc) = (d.n_model_vars, d.n_dim_vars, model.n_vocab_vars);
    let nf = model.n_ff_vars;
    let voc = 1usize << nvoc;
    let l = model.n_layer();
    let lr = model.lr;
    let bsz = tokens_batch.len();
    let rope_cfg = RopeConfig::llama(d.n_s_vars, nd, 0);

    let mut p = GpuPipeline::new();
    if resident && crate::runtime::flag("ZKML_TIMING_ONLY") {
        p.set_timing_only(true);
    }

    // ---- upload every weight ONCE for the WHOLE batch (the weight-side H→D +
    // master-cast amortization: paid once, not per sequence). --------------------
    let shared = upload_shared_weights(&mut p, model);

    let mut claims: Vec<ResidentSumcheck> = Vec::new();
    let mut verified: Vec<bool> = Vec::new();
    let mut reveal_total = 0usize;

    // Per-sequence activation outputs (gate) + weight-gradient batch accumulators.
    let mut out_logits = Vec::with_capacity(bsz);
    let mut out_grad_logits = Vec::with_capacity(bsz);
    let mut out_grad_x0 = Vec::with_capacity(bsz);
    let mut acc_attn_wq: Vec<Option<DeviceResident<B>>> = (0..l).map(|_| None).collect();
    let mut acc_mlp_wgate: Vec<Option<DeviceResident<B>>> = (0..l).map(|_| None).collect();
    let mut acc_mlp_wup: Vec<Option<DeviceResident<B>>> = (0..l).map(|_| None).collect();
    let mut acc_mlp_wdown: Vec<Option<DeviceResident<B>>> = (0..l).map(|_| None).collect();
    let mut acc_wunemb: Option<DeviceResident<B>> = None;
    let mut acc_grad_e: Option<DeviceResident<B>> = None;

    for tokens in tokens_batch {
        assert_eq!(tokens.len(), s, "each batch sequence has 2^n_s_vars tokens");

        let onehot = crate::profile::timed("hst.onehot", || {
            let mut onehot = vec![B::from(0u64); s * voc];
            for (pos, &tok) in tokens.iter().enumerate() {
                onehot[pos * voc + tok] = B::from(1u64);
            }
            onehot
        });
        let onehot_dev = p.upload_base(&onehot);
        let x0_dev = p.witness_gemm(&onehot_dev, &shared.emb, d.n_s_vars, nvoc, nm);

        // ---- forward: L faithful layers (per-seq activation chain) ------------
        let mut cur = handoff(&mut p, &x0_dev, resident);
        let mut cur_frac = model.x_frac;
        let mut attn_saved_dev: Vec<AttnSavedDev> = Vec::with_capacity(l);
        let mut mlp_saved_dev: Vec<MlpSavedDev> = Vec::with_capacity(l);
        for li in 0..l {
            let lw = &model.layers[li];
            let heads: Vec<HeadW> =
                (0..d.n_q_heads).map(|h| HeadW { wq: &lw.attn.wq[h], wo: &lw.attn.wo[h] }).collect();
            let af = attn_forward(
                &mut p, &cur, cur_frac, &rnd.r, &heads, &shared.attn[li], &rope_cfg, d, &rnd.attn_eq_f[li],
                &rnd.attn_eq_g[li], b"faithful-attn-fwd",
            );
            claims.push(af.rs.clone());
            verified.push(verify_claim(&af.rs, nm, b"faithful-attn-fwd"));
            reveal_total += af.reveal;

            let x2_dev = af.x2_dev.clone();
            let mlp_in = handoff(&mut p, &x2_dev, resident);
            let mf = mlp_forward(
                &mut p, &mlp_in, af.frac_x2, &shared.mlp[li], &rnd.r, &rnd.mlp_eq_f[li], &rnd.mlp_eq_g[li],
                d.n_s_vars, nm, nf, b"faithful-mlp-fwd",
            );
            claims.push(mf.rs.clone());
            verified.push(verify_claim(&mf.rs, nm, b"faithful-mlp-fwd"));

            attn_saved_dev.push(af.saved_dev);
            mlp_saved_dev.push(mf.saved_dev);
            cur = handoff(&mut p, &x2_dev, resident);
            cur_frac = af.frac_x2;
        }

        // ---- head: logits = rmsnorm(x_L)·W_unemb (shared W_unemb) -------------
        let x_final_dev = cur.clone();
        let normed_dev = p.rmsnorm_resident(&x_final_dev, &rnd.r, s, dm);
        let logits_dev = p.witness_gemm(&normed_dev, &shared.wunemb, d.n_s_vars, nm, nvoc);
        // KEYED `hst.logits_copy`: s×vocab host copy of the logits (the CE head
        // consumes it host-side); the single largest host copy on this path.
        // SEAM 19
        let logits = crate::profile::timed("hst.logits_copy", || {
            p.host_or_absent(&logits_dev).unwrap_or_default()
        });
        {
            let f = p.restrict(&logits_dev, &rnd.head_eq_f, s, voc, true);
            let g = p.restrict(&logits_dev, &rnd.head_eq_g, s, voc, true);
            let mut pt = Transcript::new(b"faithful-head-fwd");
            let rs = p.sumcheck_resident(&f, &g, &mut pt);
            verified.push(verify_claim(&rs, nvoc, b"faithful-head-fwd"));
            claims.push(rs);
        }

        // ---- head CE-grad: grad_logits = softmax(logits) − onehot(target) -----
        let ce = head_ce_grad(
            &mut p, &logits_dev, &logits, &rnd.targets, &rnd.head_cegrad_eq_f, &rnd.head_cegrad_eq_g,
            d.n_s_vars, nd, nvoc, b"faithful-head-cegrad",
        );
        verified.push(verify_claim(&ce.rs, nvoc, b"faithful-head-cegrad"));
        claims.push(ce.rs.clone());
        reveal_total += ce.reveal;
        let grad_logits = ce.grad_logits.clone();
        let grad_logits_dev = ce.grad_logits_dev;

        // ---- head backward CORE: grad_W_unemb (WEIGHT, accumulate) + grad_x_L --
        let wunemb_t = p.transpose_resident(&shared.wunemb, dm, voc);
        let grad_normed = p.witness_gemm(&grad_logits_dev, &wunemb_t, d.n_s_vars, nvoc, nm);
        let normed_t = p.transpose_resident(&normed_dev, s, dm);
        let grad_w_unemb = p.witness_gemm(&normed_t, &grad_logits_dev, nm, d.n_s_vars, nvoc);
        accumulate(&mut p, &mut acc_wunemb, grad_w_unemb);
        let inv_n = pow2::<B>(-(nm as i32));
        let coef_head = drmsnorm_coef(&rnd.r, inv_n);
        let grad_x_final = p.drmsnorm_resident(&grad_normed, &x_final_dev, &rnd.r, &coef_head, s, dm);

        // ---- backward through L layers, top-down (per-seq activation chain) ----
        let mut grad_above = handoff(&mut p, &grad_x_final, resident);
        for li in (0..l).rev() {
            let grad_out_dev = p.upload_base(&rnd.mlp_grad_out[li]);
            // MLP backward CORE: 3 WEIGHT grads (accumulate) + grad_x (activation).
            let mc = mlp_backward_core(&mut p, &grad_out_dev, &mlp_saved_dev[li], &rnd.r, &shared.mlp[li].deriv_table, d.n_s_vars, nm, nf);
            {
                let f = p.restrict(&mc.grad_x_dev, &rnd.mlp_bwd_eq_f[li], s, dm, true);
                let g = p.restrict(&mc.grad_x_dev, &rnd.mlp_bwd_eq_g[li], s, dm, true);
                let mut pt = Transcript::new(b"faithful-mlp-bwd");
                let rs = p.sumcheck_resident(&f, &g, &mut pt);
                verified.push(verify_claim(&rs, nm, b"faithful-mlp-bwd"));
                claims.push(rs);
            }
            let grad_x_dev = mc.grad_x_dev.clone();
            accumulate(&mut p, &mut acc_mlp_wgate[li], mc.grad_wgate_dev);
            accumulate(&mut p, &mut acc_mlp_wup[li], mc.grad_wup_dev);
            accumulate(&mut p, &mut acc_mlp_wdown[li], mc.grad_wdown_dev);

            // grad on x2 = adjoint from above + grad from the MLP path.
            let grad_x2 = p.add_resident(&grad_above, &grad_x_dev);
            let grad_attn = handoff(&mut p, &grad_x2, resident);

            // attention-core backward CORE: grad_Wq (WEIGHT, accumulate) + grad_n1.
            let ac = attn_backward_core(&mut p, &grad_attn, &attn_saved_dev[li], d);
            reveal_total += ac.reveal;
            accumulate(&mut p, &mut acc_attn_wq[li], ac.grad_wq_dev);
            grad_above = handoff(&mut p, &ac.grad_n1_dev, resident);
        }
        let grad_x0 = p.host_or_absent(&grad_above).unwrap_or_default(); // SEAM 19

        // ---- embed backward CORE: grad_E = onehotᵀ·grad_x0 (WEIGHT, accumulate).
        let onehot_t = p.transpose_resident(&onehot_dev, s, voc);
        let grad_e = p.witness_gemm(&onehot_t, &grad_above, nvoc, d.n_s_vars, nm);
        accumulate(&mut p, &mut acc_grad_e, grad_e);

        out_logits.push(logits);
        out_grad_logits.push(grad_logits);
        out_grad_x0.push(grad_x0);
    }

    // ---- WEIGHT-SIDE (paid ONCE for the whole batch): prove Σ_b grad_b with a
    // SINGLE sum-check per proved weight, then ONE SGD master update per weight. --
    let dh = d.dh();
    let mut attn_grad_wq_sum = Vec::with_capacity(l);
    for li in 0..l {
        let g = acc_attn_wq[li].take().expect("batch non-empty");
        {
            let f = p.restrict(&g, &rnd.attn_bwd_eq_f[li], dm, dh, true);
            let gg = p.restrict(&g, &rnd.attn_bwd_eq_g[li], dm, dh, true);
            let mut pt = Transcript::new(b"faithful-attn-bwd");
            let rs = p.sumcheck_resident(&f, &gg, &mut pt);
            verified.push(verify_claim(&rs, nd, b"faithful-attn-bwd"));
            claims.push(rs);
        }
        let _wq_new = p.sgd_update(&shared.attn[li].wq[0], &g, lr);
        attn_grad_wq_sum.push(p.host_or_absent(&g).unwrap_or_default()); // SEAM 19
        // MLP weight grads: summed + ONE SGD each (not separately proved: matches
        // the single-sequence path, which SGDs but does not sum-check them).
        let gg = acc_mlp_wgate[li].take().expect("batch non-empty");
        let gu = acc_mlp_wup[li].take().expect("batch non-empty");
        let gd = acc_mlp_wdown[li].take().expect("batch non-empty");
        let _ = p.sgd_update(&shared.mlp[li].wgate, &gg, lr);
        let _ = p.sgd_update(&shared.mlp[li].wup, &gu, lr);
        let _ = p.sgd_update(&shared.mlp[li].wdown, &gd, lr);
    }
    let gwu = acc_wunemb.take().expect("batch non-empty");
    {
        let f = p.restrict(&gwu, &rnd.head_bwd_eq_f, dm, voc, true);
        let g = p.restrict(&gwu, &rnd.head_bwd_eq_g, dm, voc, true);
        let mut pt = Transcript::new(b"faithful-head-bwd");
        let rs = p.sumcheck_resident(&f, &g, &mut pt);
        verified.push(verify_claim(&rs, nvoc, b"faithful-head-bwd"));
        claims.push(rs);
    }
    let _ = p.sgd_update(&shared.wunemb, &gwu, lr);
    let grad_w_unemb_sum = p.host_or_absent(&gwu).unwrap_or_default(); // SEAM 19

    let ge = acc_grad_e.take().expect("batch non-empty");
    {
        let f = p.restrict(&ge, &rnd.emb_eq_f, voc, dm, true);
        let g = p.restrict(&ge, &rnd.emb_eq_g, voc, dm, true);
        let mut pt = Transcript::new(b"faithful-embed-bwd");
        let rs = p.sumcheck_resident(&f, &g, &mut pt);
        verified.push(verify_claim(&rs, nm, b"faithful-embed-bwd"));
        claims.push(rs);
    }
    let _ = p.sgd_update(&shared.emb, &ge, lr);
    let grad_e_sum = p.host_or_absent(&ge).unwrap_or_default(); // SEAM 19

    let total_rounds: usize = claims.iter().map(|c| c.point.len()).sum();
    let all_verified = verified.iter().all(|&v| v);
    BatchedFaithfulOutcome {
        b: bsz,
        logits: out_logits,
        grad_logits: out_grad_logits,
        grad_x0: out_grad_x0,
        attn_grad_wq_sum,
        grad_w_unemb_sum,
        grad_e_sum,
        claims,
        all_verified,
        total_rounds,
        ledger: p.ledger(),
        reveal_d2h_bytes: reveal_total,
    }
}

pub fn build_faithful_model(
    n_layer: usize,
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_ff_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    n_vocab_vars: usize,
) -> FaithfulModel {
    let dims = AttnDims { n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads };
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let (df, voc) = (1usize << n_ff_vars, 1usize << n_vocab_vars);
    let mk_fp8 = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    let mk_field = |n: usize, seed: usize| -> Vec<B> { (0..n).map(|i| B::from(((i + seed) % 3) as u64)).collect() };
    let layers = (0..n_layer)
        .map(|li| {
            let attn = AttnLayerW {
                wq: (0..n_q_heads).map(|h| mk_fp8(dm * dh, li * 17 + h + 1)).collect(),
                wo: (0..n_q_heads).map(|h| mk_fp8(dh * dm, li * 17 + h + 2)).collect(),
                wk: (0..n_kv_heads).map(|g| mk_fp8(dm * dh, li * 17 + g + 3)).collect(),
                wv: (0..n_kv_heads).map(|g| mk_fp8(dm * dh, li * 17 + g + 4)).collect(),
            };
            let mlp = MlpLayerW {
                wgate: mk_field(dm * df, li * 31 + 5),
                wup: mk_field(dm * df, li * 31 + 6),
                wdown: mk_field(df * dm, li * 31 + 7),
                silu_table: mk_field(37, li * 31 + 8),
                deriv_table: mk_field(41, li * 31 + 9),
            };
            FaithfulLayer { attn, mlp }
        })
        .collect();
    let emb: Vec<B> = (0..voc * dm).map(|i| B::from((i % 3) as u64)).collect();
    let tokens: Vec<usize> = (0..s).map(|i| i % voc).collect();
    let w_unemb: Vec<B> = (0..dm * voc).map(|i| B::from((i % 3) as u64)).collect();
    FaithfulModel { emb, tokens, layers, w_unemb, dims, n_ff_vars, n_vocab_vars, x_frac: 4, lr: B::from(1u64) }
}
