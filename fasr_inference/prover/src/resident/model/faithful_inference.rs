#[cfg(feature = "cuda_kernels")]
mod fwdmod_hook;
use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{
    DeviceResident, GpuPipeline, ResidentSumcheck, TableKind, TransferLedger, WeightSite,
    BASE_ELEM_BYTES, EXT_ELEM_BYTES,
};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcs};
use crate::resident::attn::block::{attn_block_forward_reference, AttnDims, HeadW, KvW};
use crate::resident::attn::ops::RequantCell;
use crate::resident::mlp::block::mlp_forward_reference;
use crate::resident::mlp::ops::canonical;
use crate::rope::RopeConfig;
use crate::scale::Frac;
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;
use crate::attention::AttentionConfig;
use ark_ff::Zero;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// Dims + weights for a whole-model faithful inference forward.
// ---------------------------------------------------------------------------

pub struct KvCache {
    /// log2 of the PADDED key axis: the whole window, not the filled prefix.
    pub n_kv_vars: usize,
    /// `None` = FILL, `Some(p)` = STEP at absolute position `p`.
    pub pos: Option<usize>,
    /// `[layer][kv group]`. Sized by [`KvCache::new`], filled by a FILL forward.
    pub layers: Vec<Vec<KvSlot>>,
}

/// One kv-group's cached K/V for one layer: the ROPED, fp8-CAST K and the fp8-cast
/// V: i.e. exactly the two buffers the score and `av` GEMMs contract, not the
/// pre-cast wide ones. Both the field embedding (the GEMM operand) and the `Fp8`
/// codes (which the operand-scale hints are read off) are kept, because the
/// forward reads both.
#[derive(Default, Clone)]
pub struct KvSlot {
    pub k: Vec<B>,
    pub k_q: Vec<Fp8>,
    pub v: Vec<B>,
    pub v_q: Vec<Fp8>,
}

impl KvCache {
    pub fn new(dims: InferenceDims) -> Self {
        Self {
            n_kv_vars: dims.n_s_vars,
            pos: None,
            layers: (0..dims.n_layers).map(|_| vec![KvSlot::default(); dims.n_kv_heads]).collect(),
        }
    }
}

/// One layer's slice of the cache, as the attention block sees it.
struct KvView<'a> {
    slots: &'a mut [KvSlot],
    n_kv_vars: usize,
    pos: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InferenceDims {
    pub n_layers: usize,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

impl InferenceDims {
    #[inline]
    pub fn s(&self) -> usize {
        1 << self.n_s_vars
    }
    #[inline]
    pub fn dm(&self) -> usize {
        1 << self.n_model_vars
    }
    #[inline]
    pub fn df(&self) -> usize {
        1 << self.n_ff_vars
    }
    #[inline]
    pub fn dh(&self) -> usize {
        1 << self.n_dim_vars
    }
    #[inline]
    pub fn vocab(&self) -> usize {
        1 << self.n_vocab_vars
    }
    #[inline]
    fn attn_dims(&self) -> AttnDims {
        AttnDims {
            n_s_vars: self.n_s_vars,
            n_model_vars: self.n_model_vars,
            n_dim_vars: self.n_dim_vars,
            n_q_heads: self.n_q_heads,
            n_kv_heads: self.n_kv_heads,
        }
    }
}

/// One transformer layer's fp8 weights: per-q-head Q/O ([`HeadW`]), per-kv-group
/// K/V ([`KvW`]), the SwiGLU gate/up/down projections, the SiLU gather table (a
/// public dyadic field table), and the two per-row RMSNorm rsqrt scalars (the
/// arch-sanctioned O(seq) host math: integer-valued here so the fp8 casts stay
/// exact dyadics through the whole chain).
pub struct LayerWeights<'a> {
    pub heads: Vec<HeadW<'a>>,
    pub kv: Vec<KvW<'a>>,
    pub wgate: &'a [Fp8],
    pub wup: &'a [Fp8],
    pub wdown: &'a [Fp8],
    pub silu_table: &'a [B],
    pub attn_r: &'a [B],
    pub mlp_rf: &'a [B],

    pub scales: crate::scale::WeightScales,
}

/// Outcome of one whole-model faithful inference forward prove.
pub struct InferenceForwardOutcome {
    /// Final logits (`s × vocab`, row-major): read via `host_view`, no bus cost.
    pub logits: Vec<B>,
    /// Proven logits claim (restricted rows → resident product sum-check).
    pub rs: ResidentSumcheck,
    pub verified: bool,

    pub ledger: TransferLedger,
    /// Bytes that legitimately left the device as transcript REVEALS (per-layer
    /// softmax denominators + requant q/rem): NOT residency round-trips.
    pub reveal_d2h_bytes: usize,
}

// ---------------------------------------------------------------------------
// Small helpers (forward-only copies of the resident blocks' private helpers, so
// this module does not have to edit them).
// ---------------------------------------------------------------------------

// Per-thread test override for the head-fold decision (None = read the env). A
// thread-local (not a global) so the bit-exact fold test can force the fold on
// ITS thread WITHOUT racing the other inference tests under the parallel runner.
thread_local! {
    static FOLD_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the head builds the logits-claim operands via the FOLD reduction
/// (restrict `normed` rows first, then GEMV through `W_unemb`) instead of
/// materializing the full logits GEMM. Env `ZKML_INFERENCE_FOLD_HEAD=1`, or the
/// thread-local test override.
fn fold_head_enabled() -> bool {
    FOLD_OVERRIDE.with(|c| c.get()).unwrap_or_else(|| crate::runtime::flag("ZKML_INFERENCE_FOLD_HEAD"))
}

fn fp8_field(w: &[Fp8]) -> Vec<B> {
    crate::profile::timed("hst.fp8_field", || w.iter().map(|q| q.to_field::<B>()).collect())
}

pub(crate) fn dyadic_ints(vals: &[B], frac: u32, site: &str) -> Vec<i128> {

    use rayon::prelude::*;
    vals.par_iter()
        .enumerate()
        .map(|(i, &field)| {
            let (sign, mag) =
                crate::wide::decompose_exact_dyadic::<B>(field, frac, crate::scale::MANTISSA_BITS)
                    .unwrap_or_else(|| {
                        // The buffer-wide reading, not the one element that
                        // happened to be refused first: which after tightening is
                        // not necessarily the worst one. Same argument, and the
                        // same helper, as `scale::cast_site_diagnosis`.
                        let need = crate::scale::required_mantissa_bits(vals, crate::scale::Frac(frac));
                        let (shared, mag_bits, offgrid) = crate::scale::buffer_budget(vals, 62);
                        panic!(
                            "{site}: element {i} of {} does not decode as an exact dyadic at the \
                             declared frac {frac}. Buffer-wide at that frac it needs \
                             {need} mantissa bits against the {}-bit budget; a scan reads \
                             shared_frac {shared}, shared_mantissa_bits {mag_bits}, \
                             offgrid {offgrid}/{}. TWO faults produce this and they need \
                             OPPOSITE fixes: (A) the REPRESENTATION WALL — the values are real \
                             and too wide, cured only by a ROUNDING (an operand-edge fp8 cast \
                             on the tensor feeding this site, CODESIGN §2.1, or a bf16 \
                             renormalisation before it); the tell is offgrid == 0 and \
                             magnitudes CLUSTERED near {need}. (B) a WRONG UPSTREAM EXPONENT — \
                             the buffer is not a dyadic at this declaration at all, so no \
                             rounding helps; the tell is offgrid > 0, or readings spread up \
                             against 63-64 because an aliased element is uniform in the \
                             centred range. Do NOT raise MANTISSA_BITS: 63 and 64 are vacuous \
                             over Goldilocks.",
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

fn fp8_finest_frac(v: &[Fp8]) -> u32 {

    let _dp = crate::gpu_dispatch::Probe::new("hst.fp8_frac");
    crate::profile::timed("hst.fp8_frac", || crate::scale::quantized_frac(v).get())
}

/// **THE ALPHABET FRAC OF AN fp8 ACTIVATION OPERAND, AS THE LEDGER WILL READ
/// IT**: the prover-side twin of `resident::model::sound::revealed_frac`.
///
/// On the reveal arm that is `quantized_frac` of the cast's targets, which is
/// exactly [`fp8_finest_frac`]. On the COMMITTED arm the proof carries no
/// targets, so both sides take the format's finest grid instead
/// (`resident::model::sound::committed_alphabet_frac`, and read its doc for why
/// that is a public constant rather than a declaration). The two sides agree
/// because they call the SAME discharge predicate on the same three public
/// inputs: a capture that guessed would be refused by the very equality row
/// this feeds.
///
/// `n` is the cast's element count and `target_frac` the frac its TARGETS are
/// stated at, i.e. the two the dispatch keys on.
fn ledger_operand_frac(n: usize, target_frac: u32, q: &[Fp8]) -> u32 {
    use zkml_reduction::resident::reduce::{committed_cast_discharge, CastSite};
    debug_assert!(n.is_power_of_two());
    if committed_cast_discharge::<Fp8>(
        CastSite::CommittedEligible,
        n.trailing_zeros() as usize,
        target_frac,
    ) {
        return zkml_reduction::resident::model::sound::committed_alphabet_frac().get();
    }
    fp8_finest_frac(q)
}

/// [`ledger_operand_frac`]'s bf16 twin: the alphabet frac of a bf16 cast
/// OUTPUT as the ledger will read it: `quantized_frac` of the targets on the
/// reveal arm, the FORMAT BOUND `committed_cast_lean::bf16_alphabet_frac`
/// where the site took the bf16 committed discharge (`ZKML_COMMITTED_BF16`).
/// Same predicate both sides, same three public inputs.
///
/// `n` is the cast's element count and `target_frac` the frac its targets are
/// stated at: `attn_frac` at `attn.x2`, `out_target` at `mlp.out`, `x3_frac`
/// at `layer.x3`.
fn ledger_bf16_frac(n: usize, target_frac: u32, q: &[Bf16]) -> u32 {
    debug_assert!(n.is_power_of_two());
    ledger_bf16_frac_with(bf16_cast_committed(n, target_frac), target_frac, q)
}

/// [`ledger_bf16_frac`] with the committed predicate as an argument.
pub fn ledger_bf16_frac_with(committed: bool, target_frac: u32, q: &[Bf16]) -> u32 {
    if committed {
        return zkml_reduction::committed_cast_lean::bf16_alphabet_frac(target_frac);
    }
    crate::scale::quantized_frac(q).get()
}

/// Does a bf16 residual-stream cast of `n` elements at `target_frac` take the
/// committed discharge? The dispatch's own predicate, so the forward's
/// declarations and the proof's arm cannot disagree.
///
/// At statement version 4 the verifier reads every bf16 residual site off the
/// format bound whatever the profile (`x2_c = None`, `out_c = None`,
/// `x3_committed = v4 || ..`: `resident::model::sound` `layer_exp_probe`), so
/// the prover declares the same bound there. Under `private-weights` the
/// profile masks `ZKML_COMMITTED_BF16`, so the discharge alone says `false`
/// and an `IL` layer (`out_c = 0`) with `tz >= 1` declared `x3 = 20` against
/// the verifier's `21` (L5, `Enc(B1)` layer 12).
fn bf16_cast_committed(n: usize, target_frac: u32) -> bool {
    bf16_cast_committed_with(zkml_reduction::skel::silu_swap_on(), bf16_cast_discharge(n, target_frac))
}

/// The committed bf16 DISCHARGE alone (`ZKML_COMMITTED_BF16` and the cast
/// version), without the version-4 format-bound arm. The device cast hook
/// `hook_cast_bf16_dev` keeps this predicate until it has its own `privpair`.
fn bf16_cast_discharge(n: usize, target_frac: u32) -> bool {
    use zkml_reduction::resident::reduce::{committed_cast_discharge, CastSite};
    committed_cast_discharge::<Bf16>(
        CastSite::CommittedEligible,
        n.trailing_zeros() as usize,
        target_frac,
    )
}

/// Pure form of [`bf16_cast_committed`]: the version-4 format-bound arm
/// (`skel::silu_swap_on()`) or the committed discharge.
pub fn bf16_cast_committed_with(v4_format_bound: bool, discharge: bool) -> bool {
    v4_format_bound || discharge
}

/// The `layer.x3` frac the forward declares: the analytic bound where the site
/// is committed (the verifier pins `dc.x3 == x3_analytic`), else the tightened
/// frac (the verifier pins `check_tightened_tz`).
pub fn x3_declared_frac(x3_committed: bool, analytic: u32, tightened: u32) -> u32 {
    if x3_committed { analytic } else { tightened }
}

fn weight_frac(w: &[Fp8], s: i32) -> u32 {
    crate::scale::scaled_weight_frac(Frac(fp8_finest_frac(w)), s).get()
}

/// Declared frac of a weight read at `real`: the F-1 leaf at exact `0xF6`. The forward has no
/// `Result` path, so a refusal stops it with the fixed name only.
pub(crate) fn declared_weight_frac(kind: zkml_verifier::frac_table_v6::WeightKind, real: u32) -> u32 {
    declared_weight_frac_at(zkml_reduction::skel::stmt_version(), kind, real).unwrap_or_else(|name| panic!("REFUSED {name}"))
}

/// The read frac at every byte but `0xF6`; there the F-1 leaf. A read frac above the leaf has no
/// exact over-declaration and refuses by name; the error never carries the weight-derived frac.
pub(crate) fn declared_weight_frac_at(
    stmt: u8,
    kind: zkml_verifier::frac_table_v6::WeightKind,
    real: u32,
) -> Result<u32, &'static str> {
    if !zkml_reduction::resident::reduce::masked_port::v6zk_at(stmt) {
        return Ok(real);
    }
    let f = zkml_verifier::frac_table_v6::weight_frac(kind);
    if real > f {
        return Err(zkml_verifier::frac_table_v6::NAME_SCALE_OUT_OF_TABLE);
    }
    Ok(f)
}

/// Reassemble the requant quotient field value `q·2^-attn_frac`.
fn requant_val(cell: &RequantCell, inv2: B) -> B {
    if cell.q_sign {
        -B::from(cell.q_mag) * inv2
    } else {
        B::from(cell.q_mag) * inv2
    }
}

/// Public `WideExpTables` cache keyed by `WideExpConfig` fields (public constants, 0 secrets).
pub(crate) fn cached_wide_exp_tables(cfg: crate::wide_exp::WideExpConfig) -> WideExpTables<B> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (u32, u32, u32, u32);
    static CACHE: OnceLock<Mutex<HashMap<Key, WideExpTables<B>>>> = OnceLock::new();
    let key = (cfg.digit_bits, cfg.num_digits, cfg.frac_bits, cfg.out_frac_bits);
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let built = WideExpTables::<B>::new(cfg);
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    g.entry(key).or_insert_with(|| built.clone()).clone()
}

/// Public causal mask `(B, canonical u64)` cache keyed by `(s, sk, dpos)` (0 secrets).
pub(crate) fn cached_causal_mask(
    s: usize,
    sk: usize,
    dpos: Option<usize>,
) -> (std::sync::Arc<Vec<B>>, std::sync::Arc<Vec<u64>>) {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    type Key = (usize, usize, Option<usize>);
    type Val = (Arc<Vec<B>>, Arc<Vec<u64>>);
    static CACHE: OnceLock<Mutex<HashMap<Key, Val>>> = OnceLock::new();
    let key = (s, sk, dpos);
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return (Arc::clone(&hit.0), Arc::clone(&hit.1));
    }
    let mask_off = -pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mask_off_u = crate::gpu_ref_models::to_u64(mask_off);
    let mut mask = vec![B::from(0u64); s * sk];
    let mut mask_u = vec![0u64; s * sk];
    if s * sk >= (1 << 16) {
        use rayon::prelude::*;
        mask.par_chunks_mut(sk)
            .zip(mask_u.par_chunks_mut(sk))
            .enumerate()
            .for_each(|(i, (row, row_u))| {
                let qi = dpos.unwrap_or(i);
                if qi + 1 < sk {
                    row[qi + 1..].fill(mask_off);
                    row_u[qi + 1..].fill(mask_off_u);
                }
            });
    } else {
        for i in 0..s {
            let qi = dpos.unwrap_or(i);
            if qi + 1 < sk {
                mask[i * sk + qi + 1..(i + 1) * sk].fill(mask_off);
                mask_u[i * sk + qi + 1..(i + 1) * sk].fill(mask_off_u);
            }
        }
    }
    let built = (Arc::new(mask), Arc::new(mask_u));
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    let entry = g.entry(key).or_insert_with(|| (Arc::clone(&built.0), Arc::clone(&built.1)));
    (Arc::clone(&entry.0), Arc::clone(&entry.1))
}

/// Below this many elements the serial `scale::rmsnorm_row_scales` runs as is.
const ROWSCALE_PAR_MIN: usize = 1 << 16;

pub(crate) fn rmsnorm_row_scales_par(
    x: &[B],
    frac: Frac,
    rows: usize,
    cols: usize,
    target_bits: u32,
) -> (Vec<B>, Frac) {
    use rayon::prelude::*;
    // A bad shape also goes to the serial rule, which refuses it by name.
    if target_bits == 0 || rows < 2 || x.len() < ROWSCALE_PAR_MIN || x.len() != rows * cols {
        return crate::scale::rmsnorm_row_scales(x, frac, rows, cols, target_bits);
    }
    let unit = 2f64.powi(-(frac.0 as i32));
    let two_f = crate::wide::pow2::<B>(frac.0 as i32);
    let rms: Vec<f64> = (0..rows)
        .into_par_iter()
        .map(|i| {
            let ms: f64 = x[i * cols..(i + 1) * cols]
                .iter()
                .map(|&v| {
                    let m = crate::wide::decompose_exact_dyadic_at::<B>(v, two_f, 64)
                        .map_or(0u64, |(_, m)| m);
                    let a = m as f64 * unit;
                    a * a
                })
                .sum::<f64>()
                / cols as f64;
            ms.sqrt()
        })
        .collect();
    let Some(k) = crate::scale::row_scale_frac(&rms, target_bits) else {
        return crate::scale::rmsnorm_row_scales(x, frac, rows, cols, target_bits);
    };
    let two_k = 2f64.powi(k.0 as i32);
    let r = rms
        .iter()
        .map(|&rms_i| {
            let scale = if rms_i > 0.0 { two_k / rms_i } else { two_k };
            let rm = (scale.round().max(1.0) as u64) | 1;
            crate::wide::fixed_point_to_field::<B>(false, rm, k.0)
        })
        .collect();
    (r, k)
}

/// Exact unshifted 34-bit row-scale rule of `0xF7` (`CC-22` + `CC-39a`, Catch #4): no f64.
/// Multiplies each canonical field element by `2^21 mod p` to recover the signed integer
/// `X_int = X_real * 2^21` regardless of producer frac (`f = 21` or `dc.attn = 47`), refuses
/// `|X_int| >= 2^35`, computes `S = sum_c X_int^2`, exact odd `u = rowscale_exact_unshifted_u(S)`,
/// refuses `u >= 2^34` or even `u` by `split_odd_u34`, and returns `r_i = u * 2^-14`.
pub(crate) fn rowscale_exact_unshifted_cpu(x: &[B], rows: usize, cols: usize) -> Result<Vec<B>, String> {
    use rayon::prelude::*;
    use zkml_reduction::committed_rowscale::{
        rowscale_exact_unshifted_u, split_odd_u34, FRAC_ROWSCALE_V6,
    };
    use zkml_reduction::fasr_next::field::canon;
    const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
    const HALF_P: u64 = (GL_P + 1) >> 1;
    const MAX_ABS: u64 = 1u64 << 35;
    if rows == 0 || cols == 0 || x.len() != rows.saturating_mul(cols) {
        return Err(format!(
            "rowscale_exact_unshifted_cpu: bad shape len={} for {rows}x{cols}",
            x.len()
        ));
    }
    let scale21 = B::from(1u64 << 21);
    (0..rows)
        .into_par_iter()
        .map(|i| {
            let mut s_acc = 0u128;
            let mut overflow = 0u64;
            for &v in &x[i * cols..(i + 1) * cols] {
                let t = canon(v * scale21);
                // S4-17: branchless centered magnitude and full-row range latch (zero secret branches).
                let borrow_half = ((!t & HALF_P) | (!(t ^ HALF_P) & t.wrapping_sub(HALF_P))) >> 63;
                let neg_mask = 0u64.wrapping_sub(1u64 ^ borrow_half);
                let mag = (GL_P.wrapping_sub(t) & neg_mask) | (t & !neg_mask);
                let borrow_max = ((!mag & MAX_ABS) | (!(mag ^ MAX_ABS) & mag.wrapping_sub(MAX_ABS))) >> 63;
                overflow |= 1u64 ^ borrow_max;
                let m128 = u128::from(mag);
                s_acc = s_acc.wrapping_add(m128.wrapping_mul(m128));
            }
            if overflow != 0 {
                return Err("rowscale_exact_unshifted: |X| >= 2^35".to_string());
            }
            let u = rowscale_exact_unshifted_u(s_acc);
            split_odd_u34(u).map_err(|e| e.to_string())?;
            Ok(zkml_reduction::wide::fixed_point_to_field::<B>(false, u, FRAC_ROWSCALE_V6))
        })
        .collect()
}

#[cfg(feature = "cuda_kernels")]
pub(crate) fn rowscale_exact_unshifted_dev(
    dr: &DeviceResident<B>,
    rows: usize,
    cols: usize,
) -> Result<Option<Vec<B>>, String> {
    use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
    use crate::gpu1to1::n3_mode_t_v2_ffi as ffi;
    if rows == 0 || cols == 0 {
        return Err(format!("rowscale_exact_unshifted_dev: zero dim {rows}x{cols}"));
    }
    let Some(view) = crate::gpu1to1::mirror::from_resident(dr) else {
        return Ok(None);
    };
    let need = rows.saturating_mul(cols);
    if view.len() < need {
        return Err(format!(
            "rowscale_exact_unshifted_dev: device buffer len {} < {need}",
            view.len()
        ));
    }
    let stream = Stream::compute();
    stream
        .wait_main()
        .map_err(|e| format!("rowscale_exact_unshifted_dev wait_main: {e:?}"))?;
    let mut s_digs = DevBuf::<u64>::uninit_on(5 * rows, Class::Secret, stream)
        .map_err(|e| format!("rowscale_exact_unshifted_dev s_digs: {e:?}"))?;
    let mut r_dev = DevBuf::<u64>::uninit_on(rows, Class::Secret, stream)
        .map_err(|e| format!("rowscale_exact_unshifted_dev r_dev: {e:?}"))?;
    let mut err_flag = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)
        .map_err(|e| format!("rowscale_exact_unshifted_dev err_flag: {e:?}"))?;
    let rc = unsafe {
        ffi::zkml_1to1_n3v2_field_sq_reduce(
            view.ptr(),
            s_digs.ptr_mut(),
            std::ptr::null_mut(),
            err_flag.ptr_mut() as *mut u32,
            ffi::P2_SCALE_21,
            rows as u32,
            cols as u32,
            35,
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(format!("rowscale_exact_unshifted_dev field_sq_reduce: cuda rc={rc}"));
    }
    ffi::row_witness(
        &s_digs,
        None,
        None,
        None,
        None,
        None,
        Some(&mut r_dev),
        &mut err_flag,
        rows as u32,
        false,
        ffi::INV_2_14,
        stream,
    )?;
    let err = ffi::read_err_flag(&err_flag, stream)?;
    if err != 0 {
        return Err(format!("rowscale_exact_unshifted_dev: kernel refused (err_flag={err:#x})"));
    }
    let mut r_host = zkml_reduction::wipe::SecretVec::new(vec![0u64; rows]);
    r_dev
        .download_range_into_on(0, &mut r_host, stream)
        .map_err(|e| format!("rowscale_exact_unshifted_dev download: {e:?}"))?;
    stream
        .sync("rowscale_exact_unshifted_dev")
        .map_err(|e| format!("rowscale_exact_unshifted_dev sync: {e:?}"))?;
    Ok(Some(r_host.iter().map(|&w| B::from(w)).collect()))
}

/// Row-scale rule of 1 RMSNorm site, keyed on the statement byte (`E2`, CC-38, CC-22).
/// At `0xF7` (`is_v7zk`, `target_bits != 0`) the exact unshifted 34-bit rule
/// [`rowscale_exact_unshifted_cpu`]; at exact `0xF6` (`is_v6_exact`, `target_bits != 0`) the
/// fixed `k = 14` rule [`zkml_reduction::committed_rowscale::rowscale_fixed_k_v6`]: no fitted `k`,
/// a mantissa at or over the version-keyed bound is a refusal (panic by name), never a clip.
/// At `0x04`, `0xF4`, `0xF5` and every other byte it is [`rmsnorm_row_scales_par`], byte for byte.
pub(crate) fn rowscale_site_par(
    x: &[B],
    frac: Frac,
    rows: usize,
    cols: usize,
    target_bits: u32,
) -> (Vec<B>, Frac) {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    if zkml_verifier::fasr_next::is_v7zk(stmt) && target_bits != 0 {
        let r = rowscale_exact_unshifted_cpu(x, rows, cols).unwrap_or_else(|e| panic!("{e}"));
        (r, Frac(zkml_reduction::committed_rowscale::FRAC_ROWSCALE_V6))
    } else if zkml_verifier::fasr_next::is_v6_exact(stmt) && target_bits != 0 {
        let r = zkml_reduction::committed_rowscale::rowscale_fixed_k_v6(x, frac, rows, cols, stmt)
            .unwrap_or_else(|e| panic!("{e}"));
        (r, Frac(zkml_reduction::committed_rowscale::FRAC_ROWSCALE_V6))
    } else {
        rmsnorm_row_scales_par(x, frac, rows, cols, target_bits)
    }
}

/// Serial twin of [`rowscale_site_par`] for [`derive_inference_row_scales`]: [`crate::scale::rmsnorm_row_scales`]
/// off `0xF6` / `0xF7`.
pub(crate) fn rowscale_site(x: &[B], frac: Frac, rows: usize, cols: usize, target_bits: u32) -> (Vec<B>, Frac) {
    let stmt = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
    if zkml_verifier::fasr_next::is_v6zk(stmt) && target_bits != 0 {
        rowscale_site_par(x, frac, rows, cols, target_bits)
    } else {
        crate::scale::rmsnorm_row_scales(x, frac, rows, cols, target_bits)
    }
}

/// The SiLU/dSiLU gather permutation from the (resident) gate activation.
/// The device SiLU gather (`silu_gather_fused`) runs only under the open profile: its
/// quantize core branches on the gate value and the table is read at a gate-derived
/// index (R-SC5), so a hiding profile keeps the host path and is refused by name.
pub(crate) fn silu_fused_allowed() -> Result<(), String> {
    zkml_reduction::skel::open_profile_ok()
        .and_then(|()| crate::v4_route::open_only())
        .map_err(|e| format!("fwd.mlp.silu device gather refused: {e}"))
}

fn derive_perm(gate: &[B], table_len: usize, gate_frac: u32, gate_shift: i64) -> Vec<usize> {
    assert_eq!(
        table_len,
        crate::resident::mlp::sound::SILU_TABLE_LEN,
        "the SiLU table has one entry per fp8 bin"
    );
    crate::profile::timed("hst.silu_perm", || {
        if crate::cast::fwd_map_par_on() {
            silu_perm_par(gate, gate_frac, gate_shift, crate::cast::FWD_MAP_MIN_LEN)
        } else {
            gate.iter()
                .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, gate_shift))
                .collect()
        }
    })
}

/// [`derive_perm`]'s map as an indexed collect. `silu_index` is total.
fn silu_perm_par(gate: &[B], gate_frac: u32, gate_shift: i64, min_len: usize) -> Vec<usize> {
    use rayon::prelude::*;
    gate.par_iter()
        .with_min_len(min_len)
        .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, gate_shift))
        .collect()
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

#[deprecated(
    note = "The frac search is obsolete. Its MAG_BITS + MAX <= 62 uniqueness \
            split reserves 30 of the 62 bits for the frac, and the MLP residual legitimately \
            needs a 56-bit mantissa, so no split can accommodate it — and the scan itself \
            aliases (~half of all genuine fractions answer f=0). Use scale::quantized_frac \
            (from the FORMAT), the scale combinators (analytic), scale::tighten / \
            scale::guard_budget (from an analytic bound), or scale::leaf_frac (class-1 leaves)."
)]
#[allow(dead_code)]
fn finest_dyadic_frac(vals: &[B]) -> u32 {
    let _g = crate::profile::scope("hst.finest_frac");
    use rayon::prelude::*;
    if let Some(f) = (0..=FINEST_FRAC_MAX).find(|&f| {
        vals.par_iter().all(|x| crate::wide::decompose_exact_dyadic::<B>(*x, f, FINEST_FRAC_MAG_BITS).is_some())
    }) {
        return f;
    }
    // No shared scale keeps every element under 2^FINEST_FRAC_MAG_BITS: fall back
    // to the per-element maximum (scanned from 0: never probed at a running
    // `best`) and validate it against the 62-bit uniqueness budget.
    let mut best = 0u32;
    for &x in vals {
        if x.is_zero() {
            continue;
        }
        match (0..=FINEST_FRAC_MAX)
            .find(|&f| crate::wide::decompose_exact_dyadic::<B>(x, f, FINEST_FRAC_MAG_BITS).is_some())
        {
            Some(f) => best = best.max(f),
            None => {
                if crate::runtime::flag("ZKML_FRAC_TRACE") {
                    // What WOULD it take? Report the smallest (frac, magnitude
                    // bits) that represents this value, so the failure says
                    // whether the 62-bit uniqueness budget is merely split wrong
                    // or genuinely exceeded.
                    let found = (0..=62u32).find_map(|ff| {
                        crate::wide::decompose_exact_dyadic::<B>(x, ff, 62)
                            .map(|(_, m)| (ff, 64 - (m.max(1)).leading_zeros()))
                    });
                    match found {
                        Some((ff, mb)) => eprintln!(
                            "[FRAC] value needs frac={ff} magnitude_bits={mb} (sum={}) vs budget 62 \
                             [cap MAG={FINEST_FRAC_MAG_BITS} MAX={FINEST_FRAC_MAX}]",
                            ff + mb
                        ),
                        None => eprintln!("[FRAC] value is NOT an exact dyadic at ANY frac <= 62 (raw field product)"),
                    }
                }
                panic!(
                    "activation value is not an exact dyadic of magnitude < \
                     2^{FINEST_FRAC_MAG_BITS} at any frac ≤ {FINEST_FRAC_MAX}: either it is not a \
                     dyadic at all (a raw field product that was never cast/requantized), or the \
                     buffer's dynamic range exceeds the {} bits a 64-bit field carries at one \
                     shared scale",
                    FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
                );
            }
        }
    }
    assert!(
        vals.iter().all(|x| crate::wide::decompose_exact_dyadic::<B>(
            *x,
            best,
            FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
        )
        .is_some()),
        "the buffer's dynamic range exceeds {} bits at the shared frac {best}",
        FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
    );
    best
}

// ---------------------------------------------------------------------------
// The resident forward blocks (forward-only, threaded through a SHARED pipeline).
// These reproduce the op ORDER of `resident_attn_block_forward` /
// `resident_mlp_block_forward` stage-for-stage, minus the per-block prove and
// minus creating a fresh pipeline: they consume the resident input handle `p`
// holds and produce a resident output handle, so activations never leave the GPU
// across layers.
// ---------------------------------------------------------------------------

pub fn requant_head_domain() -> bool {

    #[cfg(test)]
    if let Some(forced) = head_domain_force::forced() {
        return forced;
    }

    match zkml_reduction::privacy_profile::var("ZKML_REQUANT_HEAD_DOMAIN") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!(
                "ZKML_REQUANT_HEAD_DOMAIN={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

/// The verifier's refusal text for the legacy `U` domain at version 4 and later.
const U_DOMAIN_REFUSAL: &str = "requant in the U domain at statement version 4";

/// Refuse the `U` domain (`ZKML_REQUANT_HEAD_DOMAIN=0`) at statement version 4
/// and later, before the proof's first absorb; versions below 4 keep the arm.
pub(crate) fn refuse_u_domain(head_dom: bool, stmt_version: u8) {
    if !head_dom && zkml_verifier::fasr_next::base_version(stmt_version) >= zkml_verifier::fasr_next::STMT_V4 {
        panic!("{U_DOMAIN_REFUSAL}");
    }
}

#[cfg(test)]
pub(crate) mod head_domain_force {
    use std::cell::Cell;
    thread_local! {
        static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    }
    pub fn forced() -> Option<bool> {
        FORCE.with(Cell::get)
    }
    /// RAII form of [`with`], for a whole test body: `let _u = guard(false);`
    /// pins the arm until the binding drops. Same thread-local, same restore.
    /// The closure form is still the right one inside a loop over both arms;
    /// this one is for a test whose WHOLE algebra belongs to one domain.
    pub struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(self.0));
        }
    }
    #[must_use = "the arm is restored when this binding drops, so `_ = guard(..)` pins nothing"]
    pub fn guard(v: bool) -> Guard {
        Guard(FORCE.replace(Some(v)))
    }

    /// Force [`super::requant_head_domain`] on THIS thread for the duration of
    /// `f`, restoring whatever was there before (so nesting and panics are safe).
    pub fn with<R>(v: bool, f: impl FnOnce() -> R) -> R {
        let prev = FORCE.replace(Some(v));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        FORCE.with(|c| c.set(prev));
        match out {
            Ok(r) => r,
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

pub fn kv_gen_enabled() -> bool {

    #[cfg(test)]
    if let Some(forced) = kv_gen_force::forced() {
        return forced;
    }
    crate::runtime::flag("ZKML_KV_GEN")
}

#[cfg(test)]
pub(crate) mod kv_gen_force {
    use std::cell::Cell;
    thread_local! {
        static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    }
    pub fn forced() -> Option<bool> {
        FORCE.with(Cell::get)
    }
    /// Force [`super::kv_gen_enabled`] on THIS thread for the duration of `f`,
    /// restoring whatever was there before (so nesting and panics are safe).
    pub fn with<R>(v: bool, f: impl FnOnce() -> R) -> R {
        let prev = FORCE.replace(Some(v));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        FORCE.with(|c| c.set(prev));
        match out {
            Ok(r) => r,
            Err(e) => std::panic::resume_unwind(e),
        }
    }

    thread_local! {
        static CORRUPT: Cell<Option<usize>> = const { Cell::new(None) };
    }
    pub fn corrupt_row() -> Option<usize> {
        CORRUPT.with(Cell::get)
    }
    /// **THE TEETH TEST'S SEAM.** Corrupt cached K row `row` of layer 0, kv-group
    /// 0, on every decode STEP, so the cached generator picks tokens the
    /// teacher-forced prefill does not: which is the condition
    /// `zkml_prove_to_file`'s fail-closed check refuses on. Without this seam
    /// the refusal path is only reachable by finding a real divergence, i.e. it
    /// is untested exactly when it matters.
    pub fn with_corrupt_row<R>(row: usize, f: impl FnOnce() -> R) -> R {
        let prev = CORRUPT.replace(Some(row));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        CORRUPT.with(|c| c.set(prev));
        match out {
            Ok(r) => r,
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

/// One faithful GQA attention block forward, resident. Consumes the resident
/// input activation `x_dev` (`s × dm`, exact dyadic at `x_frac`) and produces the
/// resident block output `x2 = cast(x + attn)` (bf16). Accumulates the softmax
/// reveal bytes. Copy of `resident_attn_block_forward`'s forward body.
#[allow(clippy::too_many_arguments)]
fn attn_block_forward_resident(
    p: &mut GpuPipeline,
    x_dev: &DeviceResident<B>,
    x_frac: u32,
    r: &[B],
    heads: &[HeadW<'_>],
    kv: &[KvW<'_>],
    ws: crate::scale::WeightScales,
    rope_cfg: &RopeConfig,
    dims: AttnDims,
    reveal_d2h_bytes: &mut usize,
    capture: Option<&mut Option<AttnCapture>>,

    mut kv_cache: Option<KvView<'_>>,
    allow_dev_bf16: bool,
) -> (DeviceResident<B>, u32) {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let group = dims.group();
    // THE ASYMMETRIC WINDOW, and it is the ONLY structural difference a decode
    // step makes: `s` query rows (1 on a STEP) against `sk` key rows (the padded
    // cache). On FILL and with no cache the two are the same number and every
    // expression below is the one that was there.
    let dpos = kv_cache.as_ref().and_then(|c| c.pos);
    let n_k_vars = match (&kv_cache, dpos) {
        (Some(c), Some(_)) => c.n_kv_vars,
        _ => dims.n_s_vars,
    };
    let sk = 1usize << n_k_vars;
    assert!(
        dpos.is_none() || (s == 1 && capture.is_none()),
        "a KV decode STEP is ONE query row and is never a witness — see KvCache"
    );
    assert!(dpos.is_none_or(|p| p < sk), "the decode position is inside the padded cache");
    // On a STEP the RoPE table is the one row at absolute position `pos`
    // (`n_seq_vars = 0`, `q_base = pos`): the semantics copied from the old stark
    // decode path (`src/stark/attn/decode_ext.rs:324`).
    let rope_dec;
    let rope_cfg = match dpos {
        Some(pos) => {
            rope_dec = RopeConfig { n_seq_vars: 0, q_base: pos, ..*rope_cfg };
            &rope_dec
        }
        None => rope_cfg,
    };
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));

    let timing = p.is_timing_only();
    let cap_on = capture.is_some();

    let rg = crate::profile::region("fwd.attn.pre");

    // KEYED `hst.attn_public`: the per-block public parameters: the wide-exp digit
    // tables and the s×s causal mask, both rebuilt on EVERY block (they are
    // layer-independent, which this key makes visible as a hoisting lever). Host
    // work between device ops; leaf key.
    // KEYED ON THE **KEY** AXIS: `exp_cfg`'s delta budget is a function of the
    // score-matrix width, so a decode step must take the FULL window's config or
    // its wide-exp table would not be the prefill's.
    let attn_cfg = AttentionConfig::with_causal(n_k_vars, dims.n_dim_vars, true);
    let (tables, (mask, mask_u64)) = crate::profile::timed("hst.attn_public", || {
        let tables = cached_wide_exp_tables(attn_cfg.exp_cfg);
        let pair = cached_causal_mask(s, sk, dpos);
        (tables, pair)
    });
    // DYADIC REWORK: `rope_out_frac` is NOT a constant `9 + table_frac`; it is the
    // analytic `mul(n1_s, w_s) + table_frac`, so it is computed below, once `n1_s`
    // exists. See the comment at its definition.

    let r_frac = crate::scale::leaf_frac(r).expect("rmsnorm rsqrt scalar r is a bounded dyadic leaf");
    let n1_frac = crate::scale::rowscale(Frac(x_frac), r_frac).get();
    let (n1_wide_dev, n1_op_dev, n1_fp8) = if timing {
        let _normed = p.rmsnorm_resident(x_dev, r, s, dm); // device rmsnorm (timed)
        let staged = p.adopt_resident_base(vec![B::from(0u64); s * dm]);
        let (op, q) = p.cast_resident::<Fp8>(&staged, n1_frac);
        (staged, op, q)
    } else {

        let n1_dev = if p.skip_witness_oracle() && x_dev.on_device() {
            p.rmsnorm_resident(x_dev, r, s, dm)
        } else {
            // LAZY: `x_dev` is the previous layer's cast output, device-only. The row
            // scale needs it, so pay ONE D→H here and reuse it.
            let xv = p.materialize_secret(x_dev);
            // KEYED `hst.rmsnorm_scale`: the host row-scale that stages the fp8 cast
            // operand in the oracle path (the device `rmsnorm_resident` is keyed
            // `res.rmsnorm`).
            let n1_wide: Vec<B> = crate::profile::timed("hst.rmsnorm_scale", || {
                (0..s)
                    .flat_map(|row| (0..dm).map(move |c| (row, c)))
                    .map(|(row, c)| xv[row * dm + c] * r[row])
                    .collect()
            });
            p.adopt_resident_base(n1_wide)
        };
        let (op, q) = p.cast_resident::<Fp8>(&n1_dev, n1_frac);
        (n1_dev, op, q)
    };

    let n1_s = ledger_operand_frac(s * dm, n1_frac, &n1_fp8);

    let (wk_f, wq_f, wv_f): (Vec<u32>, Vec<u32>, Vec<u32>) = {
        use rayon::prelude::*;
        (
            kv.par_iter().map(|g| weight_frac(g.wk, ws.wk)).collect(),
            heads.par_iter().map(|h| weight_frac(h.wq, ws.wq)).collect(),
            kv.par_iter().map(|g| weight_frac(g.wv, ws.wv)).collect(),
        )
    };
    use zkml_verifier::frac_table_v6::WeightKind as Wk;
    let w_s_max = declared_weight_frac(Wk::K, wk_f.iter().copied().max().unwrap_or(0))
        .max(declared_weight_frac(Wk::Q, wq_f.iter().copied().max().unwrap_or(0)));
    let rope_spec = rope_cfg.spec();
    let rope_out_frac =
        crate::scale::mul(Frac(n1_s), Frac(w_s_max)).get() + rope_spec.frac_bits;
    // Likewise ONE shared declaration for the V projections across kv groups
    // (`mul(n1_s, max_g frac(Wv_g))`), so the reduction keeps a single public
    // parameter. Over-declaring for a group whose Wv is coarser is CORRECT: the
    // same real value with a wider mantissa: it just spends a few bits.
    let wv_s_max = declared_weight_frac(Wk::V, wv_f.iter().copied().max().unwrap_or(0));
    let v_pre_frac = crate::scale::mul(Frac(n1_s), Frac(wv_s_max)).get();

    // per kv-group: K = fp8(rope(fp8(n1·Wk))), V = fp8(n1·Wv), Kᵀ.
    struct KvRes {
        v: DeviceResident<B>,
        v_fp8: Vec<Fp8>,
        kt: DeviceResident<B>,
        kt_s: u32,
        v_s: u32,
        k_pre: DeviceResident<B>,
        k_roped: DeviceResident<B>,
        k: DeviceResident<B>,
        k_fp8: Vec<Fp8>,
        v_pre: DeviceResident<B>,
    }

    let site_layer = p.weight_site_layer();
    let mut kvres: Vec<KvRes> = Vec::with_capacity(dims.n_kv_heads);
    // WF: device handles of the k and q fp8 codes (request "WX s4").
    let codes_on = cfg!(feature = "cuda_kernels")
        && capture.is_some()
        && !timing
        && kv_cache.is_none()
        && sk == s
        && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wf);
    let k_codes = crate::gpu1to1::wf_codes::CodeSet::new(dims.n_kv_heads, s * dh, codes_on);
    let q_codes = crate::gpu1to1::wf_codes::CodeSet::new(dims.n_q_heads, s * dh, codes_on);
    drop(rg);
    let rg = crate::profile::region("fwd.attn.kv");
    for g in 0..dims.n_kv_heads {
        let wk_dev = p.upload_weight(WeightSite::Wk { layer: site_layer, group: g, s: ws.wk }, || {
            crate::scale::scaled_weight_field(kv[g].wk, ws.wk)
        });
        // `wk_f[g]`, not a second `weight_frac(kv[g].wk, ws.wk)`: same slice,
        // same scale, same pure function, already read above.
        //
        // THE INDEX IS THE ONLY THING THAT CAN BE WRONG, so it is asserted the
        // way `GpuPipeline::upload_weight` asserts its registry key: under
        // `debug_assertions` the hoist STILL recomputes and compares, which makes
        // every test in the GPU-free suite that runs a forward a gate on "group
        // 0's frac is not served to group 7"; in release the scan is gone. Same
        // trade, same justification, and deliberately the same shape.
        debug_assert_eq!(
            wk_f[g],
            weight_frac(kv[g].wk, ws.wk),
            "hoisted Wk frac is not this group's: kv group {g}"
        );
        let k_pre = p.witness_gemm_scaled(&n1_op_dev, &wk_dev, Some(n1_s), Some(wk_f[g]), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);

        let k_roped_dev = p.rope_resident(&k_pre, rope_cfg, dims.n_s_vars, dims.n_dim_vars);

        let (k_dev, k_fp8) = if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); s * dh]);
            p.cast_resident::<Fp8>(&staged, rope_out_frac)
        } else {
            k_codes.cast(g, || p.cast_resident::<Fp8>(&k_roped_dev, rope_out_frac))
        };
        // Kᵀ preserves the fp8 grid (a permutation) → same finest frac as K.
        let kt_s = fp8_finest_frac(&k_fp8);
        let kt_dev = p.transpose_resident(&k_dev, s, dh);
        // THE CACHE, K SIDE. FILL records and keeps using its own buffers (so the
        // fill forward is byte-identical to a cacheless one); a STEP splices its
        // single row into slot `pos` and then transposes the WHOLE padded cache.
        let (kt_dev, kt_s) = match (kv_cache.as_mut(), dpos) {
            (Some(view), None) => {
                view.slots[g].k = p.materialize(&k_dev);
                view.slots[g].k_q = k_fp8.clone();
                (kt_dev, kt_s)
            }
            (Some(view), Some(pos)) => {
                let row = p.materialize(&k_dev);
                view.slots[g].k[pos * dh..(pos + 1) * dh].copy_from_slice(&row);
                view.slots[g].k_q[pos * dh..(pos + 1) * dh].copy_from_slice(&k_fp8);
                let mut kc = view.slots[g].k.clone();
                // TEST SEAM ONLY: see `kv_gen_force::with_corrupt_row`.
                #[cfg(test)]
                if let Some(r) = kv_gen_force::corrupt_row() {
                    if site_layer == 0 && g == 0 && r < sk {
                        kc[r * dh] = -kc[r * dh];
                    }
                }
                let all = p.adopt_resident_base(kc);
                (p.transpose_resident(&all, sk, dh), fp8_finest_frac(&view.slots[g].k_q))
            }
            (None, _) => (kt_dev, kt_s),
        };

        // Read once above; the index is the debug gate (see the Wk site).
        debug_assert_eq!(
            wv_f[g],
            weight_frac(kv[g].wv, ws.wv),
            "hoisted Wv frac is not this group's: kv group {g}"
        );
        let wv_s = wv_f[g];
        let wv_dev = p.upload_weight(WeightSite::Wv { layer: site_layer, group: g, s: ws.wv }, || {
            crate::scale::scaled_weight_field(kv[g].wv, ws.wv)
        });
        let v_pre = p.witness_gemm_scaled(&n1_op_dev, &wv_dev, Some(n1_s), Some(wv_s), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);

        let (v_dev, v_fp8) = if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); s * dh]);
            p.cast_resident::<Fp8>(&staged, v_pre_frac)
        } else {
            p.cast_resident::<Fp8>(&v_pre, v_pre_frac)
        };
        let v_s = fp8_finest_frac(&v_fp8);
        // THE CACHE, V SIDE: same two modes as K, minus the transpose.
        let (v_dev, v_fp8, v_s) = match (kv_cache.as_mut(), dpos) {
            (Some(view), None) => {
                view.slots[g].v = p.materialize(&v_dev);
                view.slots[g].v_q = v_fp8.clone();
                (v_dev, v_fp8, v_s)
            }
            (Some(view), Some(pos)) => {
                let row = p.materialize(&v_dev);
                view.slots[g].v[pos * dh..(pos + 1) * dh].copy_from_slice(&row);
                view.slots[g].v_q[pos * dh..(pos + 1) * dh].copy_from_slice(&v_fp8);
                let all = p.adopt_resident_base(view.slots[g].v.clone());
                let q = view.slots[g].v_q.clone();
                let sv = fp8_finest_frac(&q);
                (all, q, sv)
            }
            (None, _) => (v_dev, v_fp8, v_s),
        };
        kvres.push(KvRes {
            v: v_dev.clone(), v_fp8: v_fp8.clone(), kt: kt_dev.clone(), kt_s, v_s,
            k_pre: k_pre.clone(), k_roped: k_roped_dev.clone(), k: k_dev.clone(), k_fp8: k_fp8.clone(),
            v_pre: v_pre.clone(),
        });
    }

    fn wexp_delta_census(
        scaled: &[B],
        cfg: &crate::wide_exp::WideExpConfig,
        s: usize,
        layer: usize,
        head: usize,
    ) {
        if scaled.is_empty() {
            return;
        }
        // PER QUERY ROW, exactly as `prove_wide_exp_matrix_ext` does it: a global
        // max over the flat matrix would report deltas strictly larger than the
        // production reveal's.
        let tables = crate::wide_exp::WideExpTables::<B>::new(*cfg);
        let mut hist = [0usize; 65];
        let (mut max_delta, mut over_40, mut zero_exp, mut n) = (0u64, 0usize, 0usize, 0usize);

        let mask_term = 1i128 << (crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 + cfg.frac_bits);
        let (mut uhist, mut mhist) = ([0usize; 65], [0usize; 65]);
        let (mut rho_min, mut rho_max) = (i128::MAX, i128::MIN);
        let (mut neg, mut n_masked) = (0usize, 0usize);
        for r in 0..scaled.len() / s {
            let (_s_max, digits) = crate::wide_exp::score_digits(&scaled[r * s..(r + 1) * s], cfg);
            for (c, row) in digits.iter().enumerate() {
                let d = crate::wide::recompose_digits(row, cfg.digit_bits as usize);
                max_delta = max_delta.max(d);
                hist[64 - d.leading_zeros() as usize] += 1;
                // nonzero digit at position >= 5: beyond a 40-bit reveal's reach.
                over_40 += usize::from(row.iter().skip(5).any(|&x| x != 0));
                zero_exp += usize::from(tables.exp_fixed_from_digits(row) == 0);
                let masked = c > r;
                let rho = d as i128 - if masked { mask_term } else { 0 };
                rho_min = rho_min.min(rho);
                rho_max = rho_max.max(rho);
                neg += usize::from(rho < 0);
                n_masked += usize::from(masked);
                let bl = 128 - rho.unsigned_abs().leading_zeros() as usize;
                if masked { mhist[bl.min(64)] += 1 } else { uhist[bl.min(64)] += 1 }
                n += 1;
            }
        }
        let used = 64 - max_delta.leading_zeros() as usize;
        let show = |h: &[usize; 65]| {
            (0..=64).filter(|b| h[*b] > 0).map(|b| format!("{b}:{}", h[b])).collect::<Vec<_>>().join(" ")
        };
        println!(
            "[WEXP-DELTA] L{layer} h{head} n={n} frac={} max_delta=2^{:.2} digits_needed={} \
             over_40bit={over_40} exp_zero={zero_exp} ({:.1}%) bitlen_hist[{}]",
            cfg.frac_bits,
            (max_delta.max(1) as f64).log2(),
            used.div_ceil(cfg.digit_bits as usize),
            100.0 * zero_exp as f64 / n as f64,
            show(&hist),
        );
        println!(
            "[WEXP-RESID] L{layer} h{head} masked={n_masked}/{n} mask_term=2^{} \
             rho_min={rho_min} rho_max={rho_max} negative={neg} TABLE_BITS={} \
             unmasked_hist[{}] masked_hist[{}]",
            crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 + cfg.frac_bits,
            128 - (rho_max - rho_min).max(1).leading_zeros(),
            show(&uhist),
            show(&mhist),
        );
    }

    struct HeadTmp {
        /// The exact integer numerator the requant divides. In the `U` domain that
        /// is `num = av·Wo` at `frac(V)+frac(Wo)` over `S × d_model`; in the HEAD
        /// domain it is `av = exp·V` at `frac(V)` over `S × d_head`: the same
        /// role, `d_model/d_head`× fewer elements. `num_frac` names which.
        u_int: Vec<i128>,
        wo_frac: u32,
        wo_dev: std::sync::Arc<DeviceResident<B>>,
        denom: Vec<u128>,
        num_frac: u32,
        q_pre: DeviceResident<B>,
        q_roped: DeviceResident<B>,
        q: DeviceResident<B>,
        q_fp8: Vec<Fp8>,
        scores: DeviceResident<B>,
        scaled: DeviceResident<B>,
        exp: DeviceResident<B>,
        av: DeviceResident<B>,
        num: DeviceResident<B>,
        /// FWD5: this head's `av` and row sums where K-ATTN left them.
        #[cfg(feature = "cuda_kernels")]
        dev: Option<crate::gpu1to1::fwd5::HeadDev>,
    }
    let mut attn_frac = x_frac;
    // THE LEVER: see [`requant_head_domain`]. `d_model/d_head`× fewer revealed
    // elements (32× at 1B).
    let head_dom = requant_head_domain();
    refuse_u_domain(head_dom, zkml_reduction::skel::stmt_version());
    let mut max_wo_frac = 0u32;
    let mut tmp: Vec<HeadTmp> = Vec::with_capacity(dims.n_q_heads);
    drop(rg);
    let rg = crate::profile::region("fwd.attn.heads");
    type QStage = (DeviceResident<B>, DeviceResident<B>, DeviceResident<B>, Vec<Fp8>);
    let q_stage = |p: &mut GpuPipeline, h: usize| -> QStage {
        let wq_dev = p.upload_weight(WeightSite::Wq { layer: site_layer, head: h, s: ws.wq }, || {
            crate::scale::scaled_weight_field(heads[h].wq, ws.wq)
        });
        // `wq_f[h]`: read once above, with the shared `rope_out_frac`. The index
        // is the debug gate (see the Wk site).
        debug_assert_eq!(
            wq_f[h],
            weight_frac(heads[h].wq, ws.wq),
            "hoisted Wq frac is not this head's: q head {h}"
        );
        let q_pre = p.witness_gemm_scaled(&n1_op_dev, &wq_dev, Some(n1_s), Some(wq_f[h]), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        // RoPE(Q_pre): resident device op.
        let q_roped_dev = p.rope_resident(&q_pre, rope_cfg, dims.n_s_vars, dims.n_dim_vars);
        let (q_dev, q_fp8) = if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); s * dh]);
            p.cast_resident::<Fp8>(&staged, rope_out_frac)
        } else {
            q_codes.cast(h, || p.cast_resident::<Fp8>(&q_roped_dev, rope_out_frac))
        };
        (q_pre, q_roped_dev, q_dev, q_fp8)
    };
    // WFA: `av` and the row sums from the fp8 codes (K-ATTN) where no capture
    // needs the s x s tensors. Any refusal runs the pin path below.
    let mut q_pre_stage: Vec<Option<QStage>> = Vec::new();
    let mut ka: Vec<Option<(Vec<i128>, Vec<u128>)>> = Vec::new();
    #[cfg(feature = "cuda_kernels")]
    let mut ka_dev: Vec<Option<crate::gpu1to1::fwd5::HeadDev>> = Vec::new();
    // FWD5 lean capture (`ZKML_FWD5_LEAN`): the phase comes from the caller; a
    // refused request keeps the full capture and says why by name.
    #[cfg(feature = "cuda_kernels")]
    let kattn_shape_ok = head_dom
        && !timing
        && kv_cache.is_none()
        && sk == s
        && dh == 64
        && !crate::v13_census::on()
        && !crate::gpu1to1::a8::frac_trace_on()
        && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wfa);
    #[cfg(feature = "cuda_kernels")]
    let lean = match crate::gpu1to1::fwd5::lean_decide(
        crate::gpu1to1::fwd5::lean_flag(),
        crate::gpu1to1::flags::lean_phase(),
        crate::gpu1to1::fwd5::hiding_on(),
        zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4
            && zkml_reduction::skel::stages().full,
        zkml_reduction::runtime::wit_dev_mode() == 2,
        head_dom,
        kattn_shape_ok,
    ) {
        Ok(l) => l,
        Err(m) => {
            eprintln!("{m}");
            crate::gpu1to1::fwd5::Lean::Off
        }
    };
    #[cfg(feature = "cuda_kernels")]
    let (lean_f1, lean_f2) =
        (lean == crate::gpu1to1::fwd5::Lean::F1, lean == crate::gpu1to1::fwd5::Lean::F2);
    #[cfg(not(feature = "cuda_kernels"))]
    let (lean_f1, lean_f2) = (false, false);
    let (mut f5_lean_heads, mut f5_full_heads) = (0usize, 0usize);
    #[cfg(feature = "cuda_kernels")]
    if head_dom
        && !timing
        && (!cap_on || crate::gpu1to1::flags::cap_light() || lean_f1)
        && kv_cache.is_none()
        && sk == s
        && dh == 64
        && !crate::v13_census::on()
        && !crate::gpu1to1::a8::frac_trace_on()
        && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wfa)
    {
        let staged: Vec<QStage> = (0..dims.n_q_heads).map(|h| q_stage(p, h)).collect();
        let vf_g: Vec<u32> =
            kvres.iter().map(|k| ledger_operand_frac(sk * dh, v_pre_frac, &k.v_fp8)).collect();
        let inp = crate::gpu1to1::wf::AttnIn {
            ns: dims.n_s_vars,
            nd: dims.n_dim_vars,
            cfg: &attn_cfg.exp_cfg,
            q: staged.iter().map(|t| t.3.as_slice()).collect(),
            k: kvres.iter().map(|k| k.k_fp8.as_slice()).collect(),
            v: kvres.iter().map(|k| k.v_fp8.as_slice()).collect(),
            vf: vf_g,
        };
        // FWD5: keep `av` and the row sums on the device; the host vectors are
        // read only by a non-light capture, gate mode and the margins record.
        let got = if crate::gpu1to1::fwd5::req_on() {
            let host = (cap_on && !crate::gpu1to1::flags::cap_light())
                || crate::gpu1to1::flags::gate_mode()
                || crate::gpu1to1::fwd5::margins_on();
            let r = crate::gpu1to1_hook!(Wfa, "wf.attn", crate::gpu1to1::wf::hook_attn_dev(&inp, host));
            r.map(|(o, d)| {
                ka_dev = d.into_iter().map(Some).collect();
                o
            })
        } else {
            crate::gpu1to1_hook!(Wfa, "wf.attn", crate::gpu1to1::wf::hook_attn(&inp))
        };
        drop(inp);
        q_pre_stage = staged.into_iter().map(Some).collect();
        ka = got.map(|v| v.into_iter().map(Some).collect()).unwrap_or_default();
    }

    let margins = crate::v4_route::flag_open_only("ZKML_FWD5_MARGINS");
    #[cfg(feature = "cuda_kernels")]
    let cf_req_base = w5_cf_gpu_on(timing)
        && head_dom
        && !crate::gpu1to1::fwd5::req_on()
        && !crate::v13_census::on()
        && !margins;
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let reqdev_av_path = zkml_reduction::skel::stages().full
        && zkml_reduction::skel::stages().c2p
        && zkml_reduction::runtime::flag_default_on("ZKML_C3_DEV")
        && crate::gpu1to1::req_dev::on()
        && (crate::gpu1to1::wit_dev::held_on() || crate::gpu1to1::wit_dev::will_hold())
        && crate::gpu1to1::req_dev::allowed().is_ok();
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let reqdev_av_path = false;
    #[cfg(feature = "cuda_kernels")]
    let cf_req_skip_num_int = cf_req_base && (!cap_on || reqdev_av_path);
    p.begin_mask_scope();
    for h in 0..dims.n_q_heads {
        let g = h / group;
        let (q_pre, q_roped_dev, q_dev, q_fp8) = match q_pre_stage.get_mut(h).and_then(Option::take) {
            Some(t) => t,
            None => q_stage(p, h),
        };
        let ka_h = ka.get_mut(h).and_then(Option::take);
        #[cfg(feature = "cuda_kernels")]
        let ka_d = ka_dev.get_mut(h).and_then(Option::take);
        let gate_ka = ka_h.is_some() && crate::gpu1to1::flags::gate_mode();
        let fast = if gate_ka { None } else { ka_h.clone() };
        let (scores, scaled_dev, exp_dev, denom, av) = if let Some((_, dn)) = fast.as_ref() {
            let e = |p: &mut GpuPipeline| p.adopt_resident_base(Vec::new());
            if lean_f1 {
                f5_lean_heads += 1;
            } else {
                f5_full_heads += 1;
            }
            (e(p), e(p), e(p), dn.clone(), e(p))
        } else {
            let q_s = fp8_finest_frac(&q_fp8);

            // scores = Q·Kᵀ: both operands fp8-cast, both scales known.
            let scores = p.witness_gemm_scaled(&q_dev, &kvres[g].kt, Some(q_s), Some(kvres[g].kt_s), dims.n_s_vars, dims.n_dim_vars, n_k_vars);

            let scaled_dev = p.affine_resident_u64(&scores, c_scale, &mask, &mask_u64);

            if crate::runtime::flag("ZKML_WEXP_DELTA_CENSUS") {
                wexp_delta_census(&p.materialize_secret(&scaled_dev), &attn_cfg.exp_cfg, sk, site_layer, h);
            }
            let exp_dev = p.wide_exp_resident(&scaled_dev, &tables, &attn_cfg.exp_cfg, s, sk);
            let denom = p.softmax_rowsum(&exp_dev, s, sk);
            if crate::v13_census::on() && !timing {
                crate::v13_census::head(
                    site_layer, h, &p.materialize_secret(&scaled_dev), attn_cfg.exp_cfg.frac_bits, s, sk,
                    &denom, dims.n_dim_vars,
                );
            }

            // av = P·V: P (wide-exp softmax numerator) is INTEGER-valued: `wide_exp`
            // emits committed integers: so `None` already decomposes it via its
            // balanced residue, which for a small integer IS that integer: few limbs
            // already. There is nothing for a scale hint to buy here, which is why
            // this one keeps `None`. V is fp8-cast.
            let av = p.witness_gemm_scaled(&exp_dev, &kvres[g].v, None, Some(kvres[g].v_s), dims.n_s_vars, n_k_vars, dims.n_dim_vars);

            if lean_f2 {
                drop((scores, scaled_dev));
                f5_lean_heads += 1;
                let e = |p: &mut GpuPipeline| p.adopt_resident_base(Vec::new());
                (e(p), e(p), exp_dev, denom, av)
            } else {
                f5_full_heads += 1;
                (scores, scaled_dev, exp_dev, denom, av)
            }
        };
        let wo_dev = p.upload_weight(WeightSite::Wo { layer: site_layer, head: h, s: ws.wo }, || {
            crate::scale::scaled_weight_field(heads[h].wo, ws.wo)
        });
        // ONE read of `Wo` per head. Both consumers below: the `U`-domain GEMM's
        // scale hint and `u_frac`: used to take their own full scan of the same
        // `d_model · d_head` slice, which on the `head_dom = 0` arm is another 32
        // calls × 131 072 = 4.19 M element reads per layer. On the DEFAULT
        // head-domain arm the GEMM is skipped, so this hoist changes the call
        // count there not at all; it changes it on the arm that still has one.
        let wf = weight_frac(heads[h].wo, ws.wo);

        let av_s = crate::ozaki_grad::forward_scales_enabled().then_some(kvres[g].v_s);
        let num = if head_dom {
            p.adopt_resident_base(Vec::new())
        } else {
            p.witness_gemm_scaled(&av, &wo_dev, av_s, Some(wf), dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars)
        };

        let vf = ledger_operand_frac(sk * dh, v_pre_frac, &kvres[g].v_fp8);
        let wf_decl = declared_weight_frac(Wk::O, wf);
        let u_frac = vf + wf_decl;
        // The frac of whatever this head's requant will consume: `av` at `frac(V)`
        // in the head domain, `num = av·Wo` at `frac(V)+frac(Wo)` in the `U` one.
        let num_frac = if head_dom { vf } else { u_frac };
        #[cfg(feature = "cuda_kernels")]
        let skip_u_int = cf_req_skip_num_int
            && !gate_ka
            && ka_d.is_none()
            && crate::gpu1to1::mirror::from_resident(&av).is_some();
        #[cfg(not(feature = "cuda_kernels"))]
        let skip_u_int = false;
        let u_int: Vec<i128> = if let Some((ui, _)) = fast.as_ref() {
            ui.clone()
        } else if timing || skip_u_int {
            Vec::new()
        } else if head_dom {
            // REVEAL input, HEAD DOMAIN: the exact integer `av` at frac `vf`
            // (`av = exp·V`, `exp` is a frac-0 integer and `V` is fp8 at `vf`).
            // 32× fewer elements to materialize AND to decode than `num`.
            match crate::gpu1to1_hook!(A8, "a8.num_int", crate::gpu1to1::a8::hook_num_int(p, &av, vf)) {
                Some(v) => v,
                None => {
            let avv = p.materialize_secret(&av);
            crate::profile::timed("hst.num_int", || {
                dyadic_ints(&avv, vf, "attn head av (exp·V) — softmax numerator reveal [head domain]")
            })
                }
            }
        } else {
            // REVEAL input: the exact integer softmax numerator goes in the proof.
            // The `materialize` half is keyed `res.materialize`; the per-element
            // `dyadic_int` decode is host glue, keyed `hst.num_int`.
            match crate::gpu1to1_hook!(A8, "a8.num_int", crate::gpu1to1::a8::hook_num_int(p, &num, u_frac)) {
                Some(v) => v,
                None => {
            let numv = p.materialize_secret(&num);
            crate::profile::timed("hst.num_int", || {
                dyadic_ints(&numv, u_frac, "attn head num (AV·Wo) — softmax numerator reveal")
            })
                }
            }
        };
        if gate_ka {
            let (ui, dn) = ka_h.as_ref().expect("gate_ka");
            if *ui != u_int || *dn != denom {
                panic!("[1TO1-GATE] sub.1to1.wf.attn: K-ATTN av or row sums differ from the pin at head {h}");
            }
        }
        // `attn_frac` accumulates the `U`-DOMAIN product frac in BOTH domains: it is
        // the frac the `U`-domain requant would have rounded to, and the head
        // domain's `avn_frac` is defined off it (below) so that the two domains
        // round the same quantity to the same place.
        attn_frac = attn_frac.max(u_frac);
        max_wo_frac = max_wo_frac.max(wf_decl);

        {
            let _rg = crate::profile::region("fwd.attn.head_clone");
            tmp.push(HeadTmp {
                u_int, wo_frac: wf, wo_dev: wo_dev.clone(), denom, num_frac,
                q_pre, q_roped: q_roped_dev, q: q_dev, q_fp8,
                scores, scaled: scaled_dev, exp: exp_dev,
                av, num,
                #[cfg(feature = "cuda_kernels")]
                dev: ka_d,
            });
        }
    }

    p.end_mask_scope();

    let avn_frac = head_dom.then(|| attn_frac + zkml_reduction::stark::requant_ext::REQUANT_HEAD_EXTRA_FRAC);
    if let Some(f) = avn_frac {
        assert!(
            f <= zkml_reduction::stark::requant_ext::MAX_OUT_FRAC,
            "head-domain requant out_frac {f} exceeds MAX_OUT_FRAC"
        );
        attn_frac = f + max_wo_frac;
    }
    let requant_frac = avn_frac.unwrap_or(attn_frac);
    let requant_cols = if head_dom { dh } else { dm };
    let inv2 = pow2::<B>(-(requant_frac as i32));
    // Lazy host accumulator: stays empty when `wf.acc` sums every head on the device.
    let mut attn = SecretVec(Vec::new());
    let mut head_caps: Vec<HeadCapture> = Vec::new();
    let mut acc_dev: Option<DeviceResident<B>> = None;
    // L7a: under hiding, `ZKML_WF_ACC_PRIV` lifts the device head sum alone (the hedge
    // and K-ATTN twins stay refused); a missing precondition is a refusal by name.
    #[cfg(feature = "cuda_kernels")]
    let acc_private = crate::gpu1to1::wf::acc_arm_of(
        crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wf),
        crate::gpu1to1::fwd5::hiding_on(),
        crate::gpu1to1::wf::acc_priv_flag(),
        head_dom,
        timing,
        p.skip_witness_oracle(),
    )
    .unwrap_or_else(|m| panic!("{m}"))
        == crate::gpu1to1::wf::AccArm::Private;
    #[cfg(not(feature = "cuda_kernels"))]
    let acc_private = false;
    let mut wf_acc_on =
        cfg!(feature = "cuda_kernels") && (crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wf) || acc_private);
    // Heads whose sum went through the host `attn` (a public count, not a scan of Secret data).
    let mut host_heads = 0usize;
    drop(rg);
    let rg = crate::profile::region("fwd.attn.requant");
    if crate::v13_census::on() {
        crate::v13_census::layer(site_layer, avn_frac, attn_frac);
    }
    // FWD5: one refusal word for the layer, read after the loop.
    #[cfg(feature = "cuda_kernels")]
    let mut req_err: Option<crate::gpu1to1::fwd5::ReqErr> = None;
    #[cfg(feature = "cuda_kernels")]
    let inv2_w = crate::backend::conv_to_u64(&[inv2])[0];
    #[cfg(feature = "cuda_kernels")]
    let (mut f5_dev, mut f5_host) = (0usize, 0usize);
    #[cfg(feature = "cuda_kernels")]
    let mut cf_req_layer = if cf_req_base
        && tmp
            .iter()
            .all(|t| t.dev.is_none() && crate::gpu1to1::mirror::from_resident(&t.av).is_some())
    {
        let prof = zkml_reduction::privacy_profile::active();
        let denoms: Vec<&[u128]> = tmp.iter().map(|t| t.denom.as_slice()).collect();
        match crate::gpu1to1::fwdmod::hedge_cf::AttnReqLayer::new(&denoms, s) {
            Ok(l) => Some(l),
            Err(e) => {
                panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.attn.requant", &e))
            }
        }
    } else {
        if let Err(msg) = check_skip_num_int_has_device(
            cf_req_skip_num_int,
            tmp.iter().any(|t| t.u_int.is_empty() && t.dev.is_none()),
        ) {
            let prof = zkml_reduction::privacy_profile::active();
            panic!(
                "{}",
                crate::gpu1to1::fwdmod::hedge_cf::refusal_text(
                    prof,
                    "fwd.attn.requant",
                    &crate::gpu1to1::core::DevErr::Shape(msg),
                )
            );
        }
        None
    };
    #[cfg(feature = "cuda_kernels")]
    let mut cf_keep_av: Vec<DeviceResident<B>> = Vec::new();
    let (mut mx_av, mut mx_den, mut mx_q, mut mx_up, mut mg_heads) = (0u128, 0u128, 0u64, 0u32, 0usize);
    for (hi, t) in tmp.into_iter().enumerate() {
        let up = requant_frac - t.num_frac;
        #[cfg(feature = "cuda_kernels")]
        let mut cf_out: Option<(DeviceResident<B>, Vec<RequantCell>)> = None;
        #[cfg(feature = "cuda_kernels")]
        if let Some(layer) = cf_req_layer.as_mut() {
            let hiding = crate::gpu1to1::fwd5::hiding_on();
            let prof = zkml_reduction::privacy_profile::active();
            let want_cells = cap_on && !zkml_reduction::skel::silu_swap_on() && !hiding;
            match layer.run_head(p, hi, &t.av, t.num_frac, up, requant_cols, inv2_w, want_cells, hiding) {
                Ok(o) => cf_out = Some(o),
                Err(e) => {
                    panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.attn.requant", &e))
                }
            }
        }
        #[cfg(feature = "cuda_kernels")]
        let cf_serves = cf_out.is_some();
        #[cfg(not(feature = "cuda_kernels"))]
        let cf_serves = false;

        #[cfg(feature = "cuda_kernels")]
        let mut dev_req: Option<crate::gpu1to1::fwd5::ReqOut> = None;
        #[cfg(feature = "cuda_kernels")]
        if head_dom && !timing && !cf_serves && crate::gpu1to1::fwd5::req_on() {
            if let Some(hd) = t.dev.as_ref() {
                let gate = crate::gpu1to1::flags::gate_mode();
                let want = gate || (cap_on && !crate::gpu1to1::flags::cap_light());
                let r = (|| {
                    if req_err.is_none() {
                        req_err = Some(crate::gpu1to1::fwd5::ReqErr::new()?);
                    }
                    let e = req_err.as_mut().expect("set above");
                    crate::gpu1to1::fwd5::req_dev(hd, up, s, requant_cols, inv2_w, want, e)
                })();
                match r {
                    Ok(o) => dev_req = Some(o),
                    Err(e) => eprintln!("[FWD5-FALLBACK] requant head {hi}: {e:?}"),
                }
            }
        }
        #[cfg(feature = "cuda_kernels")]
        let dev_serves = cf_serves || (dev_req.is_some() && !crate::gpu1to1::flags::gate_mode());
        #[cfg(not(feature = "cuda_kernels"))]
        let dev_serves = false;
        #[cfg(feature = "cuda_kernels")]
        let dev_cells: Option<Vec<RequantCell>> = if cf_serves {
            cf_out.as_mut().map(|o| std::mem::take(&mut o.1))
        } else if dev_serves {
            dev_req.as_mut().and_then(|o| o.cells.take())
        } else {
            None
        };
        #[cfg(not(feature = "cuda_kernels"))]
        let dev_cells: Option<Vec<RequantCell>> = None;
        #[cfg(feature = "cuda_kernels")]
        let host_skipped = t.dev.is_some() && t.u_int.is_empty();
        #[cfg(not(feature = "cuda_kernels"))]
        let host_skipped = false;
        #[cfg(feature = "cuda_kernels")]
        if dev_serves { f5_dev += 1 } else { f5_host += 1 }
        let cells = if dev_serves {
            dev_cells.unwrap_or_default()
        } else {
            if host_skipped {
                panic!("[FWD5-REFUSED] device requant failed and the host vectors were skipped (light capture)");
            }
            if head_dom {
                p.requant_head(&t.u_int, &t.denom, up, s, requant_cols)
            } else {
                p.requant(&t.u_int, &t.denom, up, s, requant_cols)
            }
        };
        if margins && head_dom && !timing && !dev_serves && !t.u_int.is_empty() {
            mx_av = mx_av.max(t.u_int.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0));
            mx_den = mx_den.max(t.denom.iter().copied().max().unwrap_or(0));
            mx_q = mx_q.max(cells.iter().map(|c| c.q_mag).max().unwrap_or(0));
            mx_up = mx_up.max(up);
            mg_heads += 1;
        }
        if crate::v13_census::on() && !timing {
            crate::v13_census::requant(site_layer, hi, &cells, requant_frac);
        }
        *reveal_d2h_bytes += s * 16; // per-row denominators (u128 each)
        // THE LEVER, on the D2H ledger too: `requant_cols` is `d_head` in the head
        // domain, `d_model` in the `U` domain.
        *reveal_d2h_bytes += (s * requant_cols) * (2 * BASE_ELEM_BYTES); // q + rem per element
        if !timing {
            // KEYED `hst.requant_sum`: host reassembly of the requant cells and the
            // per-head accumulation into `attn`. O(n_q_heads · s · dm) host adds.
            let quot: Vec<B> = if dev_serves {
                Vec::new()
            } else {
                crate::profile::timed("hst.requant_sum", || {
                    { use rayon::prelude::*; cells.par_iter().map(|cell| requant_val(cell, inv2)).collect() }
                })
            };
            // Gate mode: the device cells and quotient must equal the host's.
            #[cfg(feature = "cuda_kernels")]
            if let Some(o) = dev_req.as_ref().filter(|_| !dev_serves) {
                let dq = o.quot.download_u64().expect("fwd5 gate: quotient download");
                let hq = crate::backend::conv_to_u64(&quot);
                if dq != hq || o.cells.as_deref() != Some(&cells[..]) {
                    panic!("[1TO1-GATE] sub.1to1.fwd5.req: device requant differs from the host model at head {hi}");
                }
            }

            let (av_norm_dev, attn_h_dev) = if head_dom {
                #[cfg(feature = "cuda_kernels")]
                let dev_q = if dev_serves { dev_req.take().map(|o| o.quot) } else { None };
                #[cfg(not(feature = "cuda_kernels"))]
                let dev_q: Option<()> = None;
                #[cfg(feature = "cuda_kernels")]
                let avn = if let Some((g, _)) = cf_out.take() {
                    g
                } else {
                    match dev_q {
                        Some(g) => p.adopt_device(g, Vec::new(), true),
                        None => p.adopt_resident_base(quot),
                    }
                };
                #[cfg(not(feature = "cuda_kernels"))]
                let avn = { let _ = dev_q; p.adopt_resident_base(quot) };
                let mut ah = p.witness_gemm_scaled(
                    &avn, &t.wo_dev, None, Some(t.wo_frac),
                    dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars,
                );
                ah.mark_secret();
                (avn, ah)
            } else {
                (p.adopt_resident_base(Vec::new()), p.adopt_resident_base(quot))
            };
            // The `U` domain's `attn_h` IS the adopted quotient, so its mirror is
            // already host-side and is BORROWED; the head domain's is a GEMM output
            // and needs the D→H. Kept as two arms so the `U` path adds no copy.
            // WF: the head sum stays on the device (read back once after the loop).
            let wf_next = if head_dom && wf_acc_on {
                match acc_dev.take() {
                    None => Some(attn_h_dev.clone()),
                    Some(a) => {
                        #[cfg(feature = "cuda_kernels")]
                        let n = if acc_private {
                            Some(crate::gpu1to1::wf::acc_private(p, &a, &attn_h_dev))
                        } else {
                            crate::gpu1to1_hook!(Wf, "wf.acc", crate::gpu1to1::wf::hook_acc(p, &a, &attn_h_dev))
                        };
                        #[cfg(not(feature = "cuda_kernels"))]
                        let n = crate::gpu1to1_hook!(Wf, "wf.acc", crate::gpu1to1::wf::hook_acc(p, &a, &attn_h_dev));
                        if n.is_none() {
                            #[cfg(feature = "cuda_kernels")]
                            if acc_private {
                                crate::gpu1to1::wf::private_host_sum_abort("wf.acc flush");
                            }
                            // Device error: flush the sum so far, then run the pin body.
                            host_heads += 1;
                            if attn.is_empty() {
                                attn.0.resize(s * dm, B::from(0u64));
                            }
                            let part = p.materialize_secret(&a);
                            add_into(&mut attn[..s * dm], &part[..s * dm]);
                            wf_acc_on = false;
                        }
                        n
                    }
                }
            } else {
                None
            };
            if wf_next.is_some() {
                acc_dev = wf_next;
            } else {
                #[cfg(feature = "cuda_kernels")]
                if acc_private {
                    crate::gpu1to1::wf::private_host_sum_abort("hst.requant_sum");
                }
                host_heads += 1;
                if attn.is_empty() {
                    attn.0.resize(s * dm, B::from(0u64));
                }
                let gemm_out;
                let ah: &[B] = if head_dom {
                    gemm_out = p.materialize_secret(&attn_h_dev);
                    &gemm_out
                } else {
                    attn_h_dev.host_view()
                };
                crate::profile::timed("hst.requant_sum", || add_into(&mut attn[..s * dm], &ah[..s * dm]));
            }
            if cap_on {
                // The per-head interior moves into the capture (`tmp` is
                // consumed); only `denom_field` is built here.
                let _rg = crate::profile::region("fwd.attn.head_capture");
                let denom_field = t.denom.iter().map(|&d| B::from(d)).collect();
                head_caps.push(HeadCapture {
                    q_pre: t.q_pre, q_roped: t.q_roped, q: t.q,
                    q_q: t.q_fp8, scores: t.scores, scaled: t.scaled,
                    exp: t.exp,
                    denom: t.denom,
                    denom_field,
                    av: t.av, num: t.num, num_frac: t.num_frac,
                    cells,
                    // F1 lean: attn_h has no reader (FD-0 mask 4); the head sum is on the device.
                    attn_h: if lean_f1 { p.adopt_resident_base(Vec::new()) } else { attn_h_dev },
                    num_int: t.u_int,
                    av_norm: av_norm_dev,
                });
            } else {
                #[cfg(feature = "cuda_kernels")]
                if cf_serves {
                    cf_keep_av.push(t.av);
                }
            }
        }
    }

    #[cfg(feature = "cuda_kernels")]
    if let Some(layer) = cf_req_layer.take() {
        let prof = zkml_reduction::privacy_profile::active();
        if let Err(e) = layer.finish() {
            panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.attn.requant", &e));
        }
        drop(cf_keep_av);
    }

    if margins && mg_heads > 0 {
        let lg = |v: u128| if v == 0 { 0.0 } else { (v as f64).log2() };
        eprintln!(
            "[FWD5-MARGIN] layer={site_layer} heads={mg_heads} max_av_log2={:.2} (refuses at 50) max_row_sum_log2={:.2} (refuses at 62) max_q_log2={:.2} (refuses at 64) up_max={mx_up} (refuses at 64)",
            lg(mx_av), lg(mx_den), lg(mx_q as u128)
        );
    }
    #[cfg(feature = "cuda_kernels")]
    if crate::gpu1to1::fwd5::lean_flag() && crate::gpu1to1::flags::lean_phase().is_some() {
        eprintln!(
            "[FWD5-LEAN] layer={site_layer} phase={:?} lean={} lean_heads={f5_lean_heads} full_heads={f5_full_heads}",
            crate::gpu1to1::flags::lean_phase().expect("checked"),
            lean_f1 || lean_f2
        );
    }
    #[cfg(feature = "cuda_kernels")]
    if crate::gpu1to1::fwd5::req_on() {
        eprintln!("[FWD5-REQ] layer={site_layer} dev_heads={f5_dev} host_heads={f5_host}");
    }
    #[cfg(feature = "cuda_kernels")]
    if let Some(e) = req_err.as_ref() {
        match e.check() {
            Ok(Ok(())) => {}
            Ok(Err(m)) => panic!("{m}"),
            Err(e) => panic!("fwd5: refusal word unreadable: {e:?}"),
        }
    }
    // The head sum stays on the device when no head went through the host `attn`
    // (the vector is still all zero): x2 = x + attn is then a device add and the
    // capture holds the device sum, with no D2H, host add or adopt.
    let mut attn_direct: Option<DeviceResident<B>> = None;
    if let Some(a) = acc_dev.take() {
        let host_clean = !timing
            && p.skip_witness_oracle()
            && !crate::runtime::flag("ZKML_FRAC_TRACE")
            && host_heads == 0;
        if host_clean {
            attn_direct = Some(a);
        } else {
            #[cfg(feature = "cuda_kernels")]
            if acc_private {
                crate::gpu1to1::wf::private_host_sum_abort("wf.acc final");
            }
            let part = p.materialize_secret(&a);
            if attn.is_empty() {
                attn.0.resize(s * dm, B::from(0u64));
            }
            crate::profile::timed("hst.requant_sum", || add_into(&mut attn[..s * dm], &part[..s * dm]));
        }
    }

    drop(rg);
    let rg = crate::profile::region("fwd.attn.resid");
    #[cfg(feature = "cuda_kernels")]
    if acc_private && attn_direct.is_none() {
        crate::gpu1to1::wf::private_host_sum_abort("fwd.attn.resid");
    }
    if attn_direct.is_none() && !timing && attn.is_empty() {
        attn.0.resize(s * dm, B::from(0u64));
    }
    let x2_dev = if timing {
        p.adopt_resident_base(vec![B::from(0u64); s * dm])
    } else if let Some(a) = attn_direct.as_ref() {
        #[cfg(feature = "cuda_kernels")]
        let d = if acc_private { crate::gpu1to1::wf::acc_private(p, x_dev, a) } else { p.add_resident(x_dev, a) };
        #[cfg(not(feature = "cuda_kernels"))]
        let d = p.add_resident(x_dev, a);
        d
    } else if let Some(d) =
        crate::gpu1to1_hook!(A8, "a8.residual", crate::gpu1to1::a8::hook_residual(p, x_dev, &attn))
    {
        d
    } else {
        let xv = p.materialize_secret(x_dev);
        crate::scale::trace_magnitude("x   (layer input)", &xv, Frac(x_frac));
        crate::scale::trace_magnitude("attn (AV·Wo, requantized)", &attn, Frac(attn_frac));
        // KEYED `hst.residual`: the attention residual add, host glue between two
        // device ops.
        let x2_wide: Vec<B> =
            crate::profile::timed("hst.residual", || (0..s * dm).map(|i| xv[i] + attn[i]).collect());
        p.adopt_resident_base(x2_wide)
    };
    let (x2c_dev, x2q, x2q_dev) = cast_bf16_maybe_dev(p, &x2_dev, attn_frac, attn_frac, timing, allow_dev_bf16);
    // DYADIC REWORK: the block output's exponent comes off the bf16 FORMAT of the
    // cast's own output: mechanism (1), exact, O(n), unaliasable. This replaces
    // the caller's `finest_dyadic_frac(materialize(x2))` field search.
    // …or, where `attn.x2` takes the bf16 committed discharge, the format bound
    // the ledger will read instead (`ledger_bf16_frac`).
    let x2_out_frac = if timing { 0 } else { ledger_bf16_frac(s * dm, attn_frac, &x2q) };
    drop(rg);
    // THE BLOCK CAPTURE: moves already-owned buffers into AttnCapture instead of
    // cloning them (only `x2c_dev` is returned after this block), and caches public RoPE tables.
    let _rg = crate::profile::region("fwd.attn.capture");
    if let Some(slot) = capture {
        let attn_dev = match attn_direct.take() {
            Some(a) => a,
            None => p.adopt_resident_base(std::mem::take(&mut attn.0)),
        };
        let (rope_c, rope_s) = (rope_spec.cos.clone(), rope_spec.sin.clone());
        *slot = Some(AttnCapture {
            n1_wide: n1_wide_dev,
            n1_op: n1_op_dev,
            n1_q: n1_fp8,
            kv: kvres
                .into_iter()
                .map(|k| KvCapture {
                    k_pre: k.k_pre, k_roped: k.k_roped, k: k.k,
                    k_q: k.k_fp8, kt: k.kt, v_pre: k.v_pre,
                    v: k.v, v_q: k.v_fp8,
                })
                .collect(),
            heads: head_caps,
            q_fp8_dev: q_codes.finish(),
            k_fp8_dev: k_codes.finish(),
            c_scale,
            mask,
            rope_c,
            rope_s,
            rope_out_frac,
            n1_frac,
            v_pre_frac,
            tables,
            x2_wide: x2_dev,
            x2: x2c_dev.clone(),
            x2_q: x2q,
            x2_q_dev: x2q_dev,
            attn: attn_dev,
            attn_frac,
            avn_frac,
        });
    }
    (x2c_dev, x2_out_frac)
}

/// One kv-group's captured interior.
#[derive(Clone)]
pub struct KvCapture {
    pub k_pre: DeviceResident<B>,
    pub k_roped: DeviceResident<B>,
    pub k: DeviceResident<B>,
    pub k_q: Vec<Fp8>,
    pub kt: DeviceResident<B>,
    pub v_pre: DeviceResident<B>,
    pub v: DeviceResident<B>,
    pub v_q: Vec<Fp8>,
}

/// One q-head's captured interior.
// Clone only in tests: a clone would hold unscrubbed host copies (R-SC3).
#[cfg_attr(test, derive(Clone))]
pub struct HeadCapture {
    pub q_pre: DeviceResident<B>,
    pub q_roped: DeviceResident<B>,
    pub q: DeviceResident<B>,
    pub q_q: Vec<Fp8>,
    pub scores: DeviceResident<B>,
    pub scaled: DeviceResident<B>,
    pub exp: DeviceResident<B>,
    /// Per-row softmax denominators (a transcript reveal), integer + field.
    pub denom: Vec<u128>,
    pub denom_field: Vec<B>,
    pub av: DeviceResident<B>,
    pub num: DeviceResident<B>,
    pub num_frac: u32,
    /// The requant reveal cells and this head's requantized contribution.
    pub cells: Vec<RequantCell>,
    pub attn_h: DeviceResident<B>,
    /// The exact integer the requant divides: `num` in the `U` domain, `av` in
    /// the HEAD one. `num_frac` names which, and `AttnCapture::avn_frac` says.
    pub num_int: Vec<i128>,
    /// REQUANT DOMAIN LEVER: the head-domain requant's QUOTIENT, `av/D` at
    /// `avn_frac` over `S × d_head`: the operand of the `Wo` GEMM that then
    /// produces `attn_h`. EMPTY in the `U` domain, where the division is last.
    pub av_norm: DeviceResident<B>,
}

/// The attention sub-block's captured witness (`x2 = bf16(x + attn)` plus the
/// whole per-head interior the reduction walks back through).
// Clone only in tests: a clone would hold unscrubbed host copies (R-SC3).
#[cfg_attr(test, derive(Clone))]
pub struct AttnCapture {
    /// `n1 = fp8(diag(r)·x)`: the pre-cast wide rows, the fp8 operand, its
    /// quantized values.
    pub n1_wide: DeviceResident<B>,
    pub n1_op: DeviceResident<B>,
    pub n1_q: Vec<Fp8>,
    pub kv: Vec<KvCapture>,
    pub heads: Vec<HeadCapture>,
    /// E4M3 codes of q (`[heads][S][d_head]`) and k (`[kv][S][d_head]`) on the
    /// device, `Class::Secret`, same bytes as `q_q` and `k_q`. `Some` only when
    /// the A8 cast twin wrote every part (ZKML_1TO1_WF and A8 on); valid while
    /// this capture lives. See `gpu1to1/wf_codes.rs`.
    pub q_fp8_dev: Option<crate::gpu1to1::wf_codes::Fp8Codes>,
    pub k_fp8_dev: Option<crate::gpu1to1::wf_codes::Fp8Codes>,
    /// Public parameters the reduction needs: the √d scale, the causal mask, the
    /// RoPE cos/sin tables (flattened per element) and the wide-exp tables.
    pub c_scale: B,
    pub mask: std::sync::Arc<Vec<B>>,
    pub rope_c: Vec<B>,
    pub rope_s: Vec<B>,
    pub rope_out_frac: u32,
    /// DYADIC REWORK: the two exponents the reduction used to guess as `x_frac`.
    /// `n1_frac = scale::rowscale(x_frac, frac(r))` and
    /// `v_pre_frac = scale::mul(frac(n1_fp8), max_g frac(Wv_g))`.
    pub n1_frac: u32,
    pub v_pre_frac: u32,
    pub tables: WideExpTables<B>,
    pub x2_wide: DeviceResident<B>,
    /// `x2` itself: the bf16 cast output that feeds the MLP half.
    pub x2: DeviceResident<B>,
    pub x2_q: Vec<Bf16>,
    pub x2_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub attn: DeviceResident<B>,
    pub attn_frac: u32,

    pub avn_frac: Option<u32>,
}

/// One faithful SwiGLU MLP block forward, resident. Consumes the resident input
/// `x2_dev` (`s × dm`, exact dyadic at `frac`) and produces the resident block
/// output `out = h·Wdown` (`s × dm`). Copy of `resident_mlp_block_forward`'s
/// forward body (with fp8 field weights). Returns the resident `out` handle.
#[allow(clippy::too_many_arguments)]
fn mlp_block_forward_resident(
    p: &mut GpuPipeline,
    x2_dev: &DeviceResident<B>,
    frac: u32,

    wgate: &[Fp8],
    wup: &[Fp8],
    wdown: &[Fp8],
    ws: crate::scale::WeightScales,
    silu_table: &[B],
    rf: &[B],
    r0: usize,
    dm: usize,
    df: usize,

    input_edge: bool,
    // CODESIGN pillar 1: the INGESTION SEAM. `WitnessIngest::internal()` (the
    // default every production entry point passes) makes this forward bit- and
    // transcript-identical to the pre-seam one. `layer` keys the site: without it
    // one supplied `h` would stand in for every layer's.
    layer: usize,
    ingest: &mut crate::witness_ingest::WitnessIngest,
    capture: Option<&mut Option<crate::resident::mlp::sound::MlpHalfWitness>>,
) -> (DeviceResident<B>, u32, i64) {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let timing = p.is_timing_only();
    // RESIDUE ATTRIBUTION: see the note at the top of
    // [`attn_block_forward_resident`].
    let rg = crate::profile::region("fwd.mlp.pre");

    let (xc_dev, xc_q) = {
        let _r = crate::profile::region("fwd.mlp.pre.cast");
        if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dmodel]);
            p.cast_resident::<Bf16>(&staged, frac)
        } else {
            p.cast_resident::<Bf16>(x2_dev, frac)
        }
    };
    let normed = {
        let _r = crate::profile::region("fwd.mlp.pre.rms");
        p.rmsnorm_resident(&xc_dev, rf, rows, dmodel)
    };
    let site_layer = p.weight_site_layer();
    let (wgate_dev, wup_dev) = {
        let _r = crate::profile::region("fwd.mlp.pre.wup");
        let g = p.upload_weight(WeightSite::Gate { layer: site_layer, s: ws.gate }, || {
            crate::scale::scaled_weight_field(wgate, ws.gate)
        });
        let u = p.upload_weight(WeightSite::Up { layer: site_layer, s: ws.up }, || {
            crate::scale::scaled_weight_field(wup, ws.up)
        });
        (g, u)
    };

    fn leaf_read(
        p: &mut crate::gpu_pipeline::GpuPipeline,
        d: &DeviceResident<B>,
        what: &str,
    ) -> crate::scale::LeafReading {
        p.weight_leaf(d)
            .unwrap_or_else(|| panic!("MLP {what} weights are not a bounded dyadic leaf"))
    }

    let (s_gate, s_up) = {
        let _rg = crate::profile::region("fwd.mlp.wleaf");
        (
            leaf_read(p, &wgate_dev, "gate").frac().get(),
            leaf_read(p, &wup_dev, "up").frac().get(),
        )
    };

    let _r_fr = crate::profile::region("fwd.mlp.pre.frac");
    let xc_alphabet = if zkml_reduction::resident::mlp::sound::xc_cast_skipped(r0 + dm, frac) {
        Frac(frac)
    } else {
        crate::scale::quantized_frac(&xc_q)
    };
    let normed_frac = crate::scale::rowscale(
        xc_alphabet,
        crate::scale::leaf_frac(rf).expect("MLP rsqrt row scalar is a bounded dyadic leaf"),
    );
    drop(_r_fr);
    let n_edge: Option<crate::resident::mlp::sound::NormedEdge> = if !input_edge {
        // OFF: the pre-#5b forward, verbatim: the WIDE `normed` is the GEMM
        // operand and every exponent/transcript is unchanged. This is where the
        // TRAINING spine still is (`resident::model::train_sound` runs THIS forward),
        // because its backward contracts `normed` for `grad_Wgate`/`grad_Wup` and
        // turning the edge on under it would prove the weight gradient of a
        // forward nobody ran. See `MlpHalfWitness::normed_edge` for the recipe.
        None
    } else if timing {
        let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dmodel]);
        let (op, q) = p.cast_resident::<Fp8>(&staged, 0);
        Some(crate::resident::mlp::sound::NormedEdge {
            op, q, frac: 0, op_frac: 0, s: 0, stats: Default::default(),
        })
    } else {

        let _r_ed = crate::profile::region("fwd.mlp.pre.edge");
        #[cfg(feature = "cuda_kernels")]
        let e = if w5_cf_gpu_on(timing) {
            let prof = zkml_reduction::privacy_profile::active();
            crate::gpu1to1::fwdmod::hedge_cf::pre_edge_cf(p, &normed, normed_frac).unwrap_or_else(|e| {
                panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::pre_edge_refusal_text(prof, &e))
            })
        } else {
            crate::resident::mlp::sound::cast_normed_operand(p, &normed, normed_frac)
        };
        #[cfg(not(feature = "cuda_kernels"))]
        let e = crate::resident::mlp::sound::cast_normed_operand(p, &normed, normed_frac);
        drop(_r_ed);
        let _r_sw = crate::profile::region("fwd.mlp.pre.sweep");

        crate::resident::mlp::sound::trace_group_sweep(
            p,
            crate::resident::mlp::sound::NORMED_SITE,
            &normed,
            normed_frac.get(),
            dmodel,
        );
        drop(_r_sw);
        Some(e)
    };

    let sigma = n_edge.as_ref().map_or(0, |e| e.scale_shift());
    let operand = n_edge.as_ref().map_or(&normed, |e| &e.op);
    let operand_s = n_edge.as_ref().map(|e| e.s);
    drop(rg);
    let rg = crate::profile::region("fwd.mlp.gemm");
    let gate = p.witness_gemm_scaled(operand, &wgate_dev, operand_s, Some(s_gate), r0, dm, df);
    let up = p.witness_gemm_scaled(operand, &wup_dev, operand_s, Some(s_up), r0, dm, df);
    // The SiLU bin table is PUBLIC and immutable for the whole run: the one
    // registry site an optimizer step genuinely cannot stale.
    let table_dev =
        p.upload_weight(WeightSite::Table { which: TableKind::Silu, idx: site_layer }, || {
            silu_table.to_vec()
        });

    drop(rg);
    let rg = crate::profile::region("fwd.mlp.silu");
    // THE GATE BRANCH'S PAYBACK: bin the DESCALED gate, i.e. the true
    // pre-activation. `resident::mlp::sound::silu_spec_of` is the verifier's copy
    // of this map and takes the same two public exponents.
    //
    // `gate_frac` is `mul(frac(operand), frac(Wgate))`: the same product the
    // `up` branch's exponent is (`up_frac` below), off the SAME operand, so with
    // the input edge on it is a FORMAT read of the fp8 operand and with the edge
    // off it is `rowscale(xc, rf)`. `validate_exponents` recomputes it as the
    // `mlp.gate` row by EQUALITY.
    use zkml_verifier::frac_table_v6::WeightKind as Wk;
    let gate_frac = mul(
        n_edge.as_ref().map_or(normed_frac, |e| Frac(e.s)),
        Frac(declared_weight_frac(Wk::Gate, s_gate)),
    )
    .get();
    // At the v4 swap, the bin index and gather run on the device from the resident gate:
    // open profile uses `silu_gather_fused`; private profile with lifted `ZKML_FWD_HEDGE_CF=1`
    // uses the constant-flow (`DEC-62` 0/0/0/0) `silu_gather_cf` kernel (fail-closed, no host fallback).
    let fused_silu = if !timing && zkml_reduction::skel::silu_swap_on() {
        if silu_fused_allowed().is_ok() {
            p.silu_gather_fused(&table_dev, &gate, gate_frac, sigma)
        } else {
            #[cfg(feature = "cuda_kernels")]
            {
                if crate::gpu1to1::fwdmod::hedge_cf::fwd_hedge_cf_on() {
                    let hiding = zkml_reduction::privacy_profile::active() != zkml_verifier::profile::Profile::Open;
                    match crate::gpu1to1::fwdmod::hedge_cf::silu_gather_cf(p, &table_dev, &gate, gate_frac, sigma, hiding) {
                        Ok(silu) => Some(silu),
                        Err(e) => panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(zkml_reduction::privacy_profile::active(), "silu_gather_cf", &e)),
                    }
                } else {
                    None
                }
            }
            #[cfg(not(feature = "cuda_kernels"))]
            {
                None
            }
        }
    } else {
        None
    };
    let (gate_h, silu, silu_h) = match fused_silu {
        Some(silu) => (crate::gpu_pipeline::MaterializedSecret::empty(), silu, crate::gpu_pipeline::MaterializedSecret::empty()),
        None => {
            let gate_h = if timing { crate::gpu_pipeline::MaterializedSecret::empty() } else { p.materialize_secret(&gate) };
            let perm = if timing {
                vec![0usize; rows * dff]
            } else {
                derive_perm(&gate_h, silu_table.len(), gate_frac, sigma)
            };
            let silu = p.gather_resident(&table_dev, &perm);
            // At the v4 swap nothing reads `silu_h`: the table is public and the gate
            // LogUp is replaced, so the D2H (and its cache entry) is skipped there only.
            let silu_h_needed = !zkml_reduction::skel::silu_swap_on();
            let silu_h = if timing || !silu_h_needed {
                crate::gpu_pipeline::MaterializedSecret::empty()
            } else {
                p.materialize_secret(&silu)
            };
            (gate_h, silu, silu_h)
        }
    };

    let h_analytic = {
        let up_frac = mul(
            n_edge.as_ref().map_or(normed_frac, |e| Frac(e.s)),
            Frac(declared_weight_frac(Wk::Up, s_up)),
        );
        let silu_frac = gather(
            crate::scale::leaf_frac(silu_table).expect("SiLU table is a bounded dyadic leaf"),
        );
        hadamard(silu_frac, up_frac)
    };

    let h = crate::witness_ingest::resolve_resident(
        p,
        &crate::witness_ingest::SiteContract::mlp_h(layer, rows, dff, h_analytic),
        ingest,
        |p| p.hadamard_resident(&silu, &up),
    );
    drop(rg);
    let rg = crate::profile::region("fwd.mlp.down");
    let wdown_dev = p.upload_weight(WeightSite::Down { layer: site_layer, s: ws.down }, || {
        crate::scale::scaled_weight_field(wdown, ws.down)
    });

    let down_read = {
        let _rg = crate::profile::region("fwd.mlp.wleaf");
        leaf_read(p, &wdown_dev, "down")
    };
    let s_down_read = down_read.frac().get();
    let s_down = declared_weight_frac(Wk::Down, s_down_read);
    let down_bits =
        crate::resident::mlp::sound::DownMantissaBits::from_leaf(down_read).widened(s_down - s_down_read);

    use crate::scale::{gather, hadamard, mul, Frac};

    let _rg_hedge = crate::profile::region("fwd.mlp.hedge");
    #[cfg(feature = "cuda_kernels")]
    let mut hedge_bound_dev: Option<crate::gpu1to1::k2::DevBuf<u32>> = None;
    let (h_op, h_q, h_frac, h_s, h_op_frac, h_op_block, out_bound) = if timing {
        let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dff]);
        let (op, q) = p.cast_resident::<Fp8>(&staged, 0);
        (op, q, 0u32, 0u32, 0u32, crate::scale::operand_block(rows * dff), None)
    } else {

        let _r_hg = crate::profile::region("fwd.mlp.hedge.edge");
        #[cfg(feature = "cuda_kernels")]
        let cf_hedge = w5_cf_gpu_on(timing)
            && zkml_reduction::skel::h_analytic_on()
            && zkml_reduction::skel::silu_swap_on();
        #[cfg(not(feature = "cuda_kernels"))]
        let cf_hedge = false;
        let out_edge = if cf_hedge {
            #[cfg(feature = "cuda_kernels")]
            {
                let hiding = crate::gpu1to1::fwd5::hiding_on();
                let prof = zkml_reduction::privacy_profile::active();
                let o = crate::gpu1to1::fwdmod::hedge_cf::hedge_cf(
                    p,
                    &h,
                    h_analytic,
                    down_bits.get(),
                    dff,
                    false,
                    hiding,
                )
                .unwrap_or_else(|e| {
                    panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.mlp.hedge.edge", &e))
                });
                hedge_bound_dev = Some(o.bound_dev);
                (o.h_op, o.h_q, o.h_frac, o.h_s, o.h_op_frac, o.block, None)
            }
            #[cfg(not(feature = "cuda_kernels"))]
            unreachable!()
        } else {
            let e = crate::resident::mlp::sound::cast_h_operand_guarded(
                p,
                &h,
                h_analytic,
                down_bits,
                s_down,
                dff,
            );
            (e.h_op, e.h_q, e.h_frac, e.h_s, e.h_op_frac, e.block, e.out_bound_bits)
        };
        drop(_r_hg);
        let _r_hs = crate::profile::region("fwd.mlp.hedge.sweep");

        crate::resident::mlp::sound::trace_group_sweep(
            p,
            crate::resident::mlp::sound::H_SITE,
            &h,
            out_edge.2,
            dff,
        );
        drop(_r_hs);
        out_edge
    };

    drop(_rg_hedge);
    let out = p.witness_gemm_scaled(&h_op, &wdown_dev, Some(h_s), Some(s_down_read), r0, df, dm);

    drop(rg);

    let rg = crate::profile::region("fwd.mlp.outbits");
    let out_frac = if timing {
        0
    } else {
        let f = mul(Frac(h_s), Frac(s_down));
        #[cfg(feature = "cuda_kernels")]
        let cf_out_done = if let Some(bdev) = hedge_bound_dev.take() {
            let prof = zkml_reduction::privacy_profile::active();
            crate::gpu1to1::fwdmod::hedge_cf::outbits_cf(&out, f.get(), &bdev).unwrap_or_else(|e| {
                panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.mlp.outbits", &e))
            });
            true
        } else {
            false
        };
        #[cfg(not(feature = "cuda_kernels"))]
        let cf_out_done = false;
        if !cf_out_done {
            let out_h = p.materialize_secret(&out);
            crate::scale::trace_buffer("mlp out (h_op·Wdown)", &out_h);
            let bits = crate::scale::required_mantissa_bits(&out_h, f);

            if let Some(bound) = out_bound {
                assert!(
                    bits <= bound,
                    "mlp out (h_op·Wdown): measured {bits} mantissa bits EXCEEDS the operand \
                     edge's bound of {bound} — `resident::mlp::sound::guard_operand_spread`'s \
                     accounting is wrong in the unsafe direction (it claims row-L1(h_op) * \
                     max|Wdown| bounds the contraction). Do not relax this: a guard that can \
                     be exceeded is not fail-closed."
                );
                if crate::runtime::flag("ZKML_FRAC_TRACE") {
                    eprintln!(
                        "[OUT-BUDGET] mlp out (h_op·Wdown): frac {} MEASURED {bits} bits, \
                         bound {bound}, budget {} (guard slack {})",
                        f.get(),
                        crate::scale::MANTISSA_BITS,
                        bound - bits,
                    );
                }
            }
            crate::scale::check_headroom("mlp out (h_op·Wdown)", bits);
        }
        f.get()
    };

    drop(rg);

    let _rg = crate::profile::region("fwd.mlp.capture");
    if let Some(slot) = capture {

        let table = {
            let _rg = crate::profile::region("fwd.mlp.table");
            if crate::resident::mlp::sound::committed_mlp_lookup_on() || zkml_reduction::skel::silu_swap_on() {
                crate::resident::mlp::sound::public_gate_table(
                    &crate::resident::mlp::sound::silu_spec_of(
                        silu_table,
                        crate::resident::mlp::sound::SiluIndexSpec { gate_frac, gate_shift: sigma },
                    ),
                    sigma,
                )
                .expect("the public gate table is derivable at a ledgered gate_shift")
            } else {
                crate::resident::mlp::sound::table_from_witness(&gate_h, &silu_h)
            }
        };
        *slot = Some(crate::resident::mlp::sound::MlpHalfWitness {
            xc: xc_dev.clone(),
            xc_q,
            xc_frac: frac,
            normed: normed.clone(),
            normed_edge: n_edge,
            gate: gate.clone(),
            gate_frac,
            up: up.clone(),
            silu: silu.clone(),
            h: h.clone(),
            h_op: h_op.clone(),
            h_q,
            h_frac,
            h_op_frac,
            h_op_block,
            h_s,
            out: out.clone(),
            // THE COMMITTED MLP-LOOKUP DISCHARGE swaps the gather table for the
            // 256-row DERIVED one, which is the whole privacy content of the arm:
            // `table_from_witness`'s inputs ARE the pre-activations; this table's
            // are the fp8 alphabet. The gather does not move: `silu` is the same
            // buffer, produced above: only what the statement has to carry in
            // order to name the row that was gathered. Built above so it can be
            // timed apart from the clones around it.
            table,
        });
    }

    (out, out_frac, (h_frac as i64 - h_op_frac as i64) + sigma)
}

// ---------------------------------------------------------------------------
// The whole-model forward inference prove.
// ---------------------------------------------------------------------------

pub struct LayerCapture {
    /// The layer INPUT activation `x` and its dyadic frac.
    pub x: DeviceResident<B>,
    pub x_frac: u32,
    /// The attention half's captured witness (`x2 = bf16(x + attn)` plus the
    /// whole per-head interior).
    pub attn_cap: AttnCapture,
    /// The MLP half's resident witness (including its public lookup table).
    pub mlp: crate::resident::mlp::sound::MlpHalfWitness,

    pub out_c: DeviceResident<B>,
    pub out_c_q: Vec<Bf16>,
    pub out_c_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub out_frac: u32,
    /// `x3 = bf16(x2 + out_c)`: the pre-cast wide sum, quantized output, cast frac.
    pub x3_wide: DeviceResident<B>,
    pub x3_q: Vec<Bf16>,
    pub x3_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub x3_frac: u32,
}

impl KvCapture {
    fn scrub_host(&mut self, acc: crate::gpu_pipeline::ScrubAcc<'_>) {
        for d in [&mut self.k_pre, &mut self.k_roped, &mut self.k, &mut self.kt, &mut self.v_pre, &mut self.v] {
            d.scrub_host_on(acc);
        }
        crate::gpu_pipeline::scrub_plain_on(&mut self.k_q, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.v_q, acc);
    }
}

impl HeadCapture {
    fn scrub_host(&mut self, acc: crate::gpu_pipeline::ScrubAcc<'_>) {
        for d in [
            &mut self.q_pre, &mut self.q_roped, &mut self.q, &mut self.scores, &mut self.scaled, &mut self.exp,
            &mut self.av, &mut self.num, &mut self.attn_h, &mut self.av_norm,
        ] {
            d.scrub_host_on(acc);
        }
        crate::gpu_pipeline::scrub_plain_on(&mut self.q_q, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.denom, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.denom_field, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.cells, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.num_int, acc);
    }
}

impl LayerCapture {
    /// Drop device-resident BF16 code buffers once `p_layer` cast witnesses finish (0 B at opening peak, G-12).
    pub(crate) fn drop_bf16_dev_codes(&mut self) {
        self.attn_cap.x2_q_dev = None;
        self.out_c_q_dev = None;
        self.x3_q_dev = None;
    }

    /// Zero every host copy of the layer's activations (R-SC3).
    pub(crate) fn scrub_host(&mut self) {
        #[cfg(test)]
        let par_bytes = std::sync::atomic::AtomicU64::new(0);
        let acc = {
            #[cfg(test)]
            {
                crate::gpu_pipeline::ScrubAcc::some(&par_bytes)
            }
            #[cfg(not(test))]
            {
                crate::gpu_pipeline::ScrubAcc::none()
            }
        };
        let a = &mut self.attn_cap;
        let m = &mut self.mlp;
        let x = &mut self.x;
        let out_c = &mut self.out_c;
        let x3_wide = &mut self.x3_wide;
        let out_c_q = &mut self.out_c_q;
        let x3_q = &mut self.x3_q;
        let mut scrub_attn = || {
            for d in [&mut a.n1_wide, &mut a.n1_op, &mut a.x2_wide, &mut a.x2, &mut a.attn] {
                d.scrub_host_on(acc);
            }
            crate::gpu_pipeline::scrub_plain_on(&mut a.n1_q, acc);
            crate::gpu_pipeline::scrub_plain_on(&mut a.x2_q, acc);
            if !std::thread::panicking() {
                use rayon::prelude::*;
                a.kv.par_iter_mut().for_each(|kv| kv.scrub_host(acc));
                a.heads.par_iter_mut().for_each(|h| h.scrub_host(acc));
            } else {
                a.kv.iter_mut().for_each(|kv| kv.scrub_host(acc));
                a.heads.iter_mut().for_each(|h| h.scrub_host(acc));
            }
        };
        let mut scrub_rest = || {
            for d in [&mut m.xc, &mut m.normed, &mut m.gate, &mut m.up, &mut m.silu, &mut m.h, &mut m.h_op, &mut m.out] {
                d.scrub_host_on(acc);
            }
            crate::gpu_pipeline::scrub_plain_on(&mut m.xc_q, acc);
            crate::gpu_pipeline::scrub_plain_on(&mut m.h_q, acc);
            if let Some(e) = m.normed_edge.as_mut() {
                e.op.scrub_host_on(acc);
                crate::gpu_pipeline::scrub_plain_on(&mut e.q, acc);
            }
            // Witness-derived (gate values) on the default arm, public otherwise.
            crate::gpu_pipeline::scrub_plain_on(&mut m.table.inputs, acc);
            crate::gpu_pipeline::scrub_plain_on(&mut m.table.outputs, acc);
            for d in [x, out_c, x3_wide] {
                d.scrub_host_on(acc);
            }
            crate::gpu_pipeline::scrub_plain_on(out_c_q, acc);
            crate::gpu_pipeline::scrub_plain_on(x3_q, acc);
        };
        if !std::thread::panicking() {
            rayon::join(scrub_attn, scrub_rest);
        } else {
            scrub_attn();
            scrub_rest();
        }
        #[cfg(test)]
        crate::gpu_pipeline::add_scrub_bytes_tl(par_bytes.load(std::sync::atomic::Ordering::Relaxed));
    }
}

/// Layer captures whose host copies are zeroed when the owner drops them,
/// on every path out (R-SC3).
#[derive(Default)]
pub struct ScrubCaps(pub Vec<LayerCapture>);

impl std::ops::Deref for ScrubCaps {
    type Target = Vec<LayerCapture>;
    fn deref(&self) -> &Vec<LayerCapture> {
        &self.0
    }
}

impl std::ops::DerefMut for ScrubCaps {
    fn deref_mut(&mut self) -> &mut Vec<LayerCapture> {
        &mut self.0
    }
}

impl Drop for ScrubCaps {
    fn drop(&mut self) {
        self.0.iter_mut().for_each(LayerCapture::scrub_host);
    }
}

pub type MemCensus = Vec<(&'static str, usize, usize)>;

/// Accumulate labelled byte counts, merging repeats. Deliberately a linear scan
/// over a handful of buckets, not a map.
#[derive(Default)]
pub struct MemAcc(pub MemCensus);

impl MemAcc {
    pub fn add(&mut self, k: &'static str, here: usize, boxed: usize) {
        match self.0.iter_mut().find(|r| r.0 == k) {
            Some(r) => {
                r.1 += here;
                r.2 += boxed;
            }
            None => self.0.push((k, here, boxed)),
        }
    }
    /// A device-resident buffer's HOST mirror.
    pub fn dr<T>(&mut self, k: &'static str, d: &DeviceResident<T>) {
        let b = d.len() * std::mem::size_of::<T>();
        self.add(k, b, if d.is_absent() { 0 } else { b });
    }
    /// A plain host vector: present on both sides by construction.
    pub fn v<T>(&mut self, k: &'static str, x: &[T]) {
        let b = x.len() * std::mem::size_of::<T>();
        self.add(k, b, b);
    }
    pub fn totals(&self) -> (usize, usize) {
        self.0.iter().fold((0, 0), |(a, b), r| (a + r.1, b + r.2))
    }
}

pub fn capture_bytes(cap: &LayerCapture, acc: &mut MemAcc) {
    let a = &cap.attn_cap;
    acc.dr("resid", &cap.x);
    acc.dr("resid", &cap.out_c);
    acc.v("resid", &cap.out_c_q);
    acc.dr("resid", &cap.x3_wide);
    acc.v("resid", &cap.x3_q);
    acc.dr("resid", &a.n1_wide);
    acc.dr("resid", &a.n1_op);
    acc.v("resid", &a.n1_q);
    acc.dr("resid", &a.x2_wide);
    acc.dr("resid", &a.x2);
    acc.v("resid", &a.x2_q);
    acc.dr("resid", &a.attn);
    acc.v("attn.pub", &a.mask);
    acc.v("attn.pub", &a.rope_c);
    acc.v("attn.pub", &a.rope_s);
    for t in &a.tables.int_tables {
        acc.v("attn.pub", t);
    }
    for t in &a.tables.tables {
        acc.v("attn.pub", t);
    }
    for kv in &a.kv {
        for d in [&kv.k_pre, &kv.k_roped, &kv.k, &kv.kt, &kv.v_pre, &kv.v] {
            acc.dr("attn.kv", d);
        }
        acc.v("attn.kv", &kv.k_q);
        acc.v("attn.kv", &kv.v_q);
    }
    for h in &a.heads {
        for d in [&h.scores, &h.scaled, &h.exp] {
            acc.dr("attn.s2", d);
        }
        for d in [&h.q_pre, &h.q_roped, &h.q, &h.av, &h.num, &h.attn_h, &h.av_norm] {
            acc.dr("attn.head", d);
        }
        acc.v("attn.head", &h.q_q);
        acc.v("attn.head", &h.denom);
        acc.v("attn.head", &h.denom_field);
        acc.v("attn.head", &h.num_int);
        acc.v("attn.cells", &h.cells);
    }
    let m = &cap.mlp;
    acc.dr("resid", &m.xc);
    acc.v("resid", &m.xc_q);
    acc.dr("resid", &m.normed);
    acc.dr("resid", &m.out);
    if let Some(e) = &m.normed_edge {
        acc.dr("resid", &e.op);
        acc.v("resid", &e.q);
    }
    for d in [&m.gate, &m.up, &m.silu, &m.h, &m.h_op] {
        acc.dr("mlp.ff", d);
    }
    acc.v("mlp.ff", &m.h_q);
    acc.v("mlp.table", &m.table.inputs);
    acc.v("mlp.table", &m.table.outputs);
}

/// What one layer's residual tail produces. A struct rather than the 5-tuple it
/// grew out of: the escape hatch made it 8 fields, and a positional tuple of
/// eight `u32`s and three device handles is exactly how a frac gets swapped with
/// a length (the mistake [`Frac`] exists to prevent).
fn cast_bf16_maybe_dev(
    p: &mut GpuPipeline,
    src: &DeviceResident<B>,
    wide_frac: u32,
    target_frac: u32,
    timing: bool,
    allow_dev: bool,
) -> (DeviceResident<B>, Vec<Bf16>, Option<crate::gpu1to1::wf_codes::Bf16DevCodes>) {
    #[cfg(feature = "cuda_kernels")]
    {
        let on = allow_dev
            && !timing
            && p.skip_witness_oracle()
            && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A8)
            && !crate::gpu1to1::flags::gate_mode()
            && !crate::gpu1to1::fwdmod::fwdmod_on()
            && !crate::gpu1to1::fwdmod::compare_on()
            && zkml_reduction::skel::silu_swap_on()
            && bf16_cast_discharge(src.len(), target_frac);
        if on {
            if let Some((dev, codes)) = crate::gpu1to1::a8::hook_cast_bf16_dev(p, src, wide_frac, target_frac) {
                return (dev, Vec::new(), Some(codes));
            }
        }
    }
    let _ = (timing, allow_dev);
    let (dev, q) = p.cast_resident_scaled::<Bf16>(src, wide_frac, target_frac);
    (dev, q, None)
}

struct Layered {
    /// The layer output `x3c = bf16(x3_wide)`, and the exponent it hands the next
    /// layer (read off the bf16 FORMAT).
    x3c: DeviceResident<B>,
    next_frac: u32,
    /// The §2.2 escape hatch's cast: see [`LayerCapture::out_c`].
    out_c: DeviceResident<B>,
    out_c_q: Vec<Bf16>,
    out_c_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    out_frac: u32,
    x3_wide: DeviceResident<B>,
    x3_q: Vec<Bf16>,
    x3_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    x3_frac: u32,
}

#[derive(Debug, Default)]
pub struct InlineRowScales {
    /// The number of significant bits each row scale must keep: `ZKML_R_FRAC`.
    /// `0` is the historical fixture (`r = 1`, RMSNorm as the identity) and is
    /// handled by `rmsnorm_row_scales` itself, so it needs no special case here.
    pub target_bits: u32,
    /// Filled in LAYER order as the forward runs. One `s`-vector per layer.
    pub attn_r: Vec<Vec<B>>,
    /// Ditto, the MLP half's.
    pub mlp_rf: Vec<Vec<B>>,
}

impl InlineRowScales {
    pub fn new(target_bits: u32) -> Self {
        Self { target_bits, ..Default::default() }
    }
}

/// The stacked-layer forward with the internal forward as the witness supplier ,
/// i.e. the pre-seam behaviour, bit- and transcript-identical.
///
/// Every production caller uses this. [`run_forward_layers_ingested`] is the same
/// function with the CODESIGN pillar-1 seam exposed; this is a delegate rather
/// than a copy so the two cannot drift.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_forward_layers(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    reveal_d2h_bytes: &mut usize,
    input_edge: bool,
    capture: Option<&mut Vec<LayerCapture>>,
    inline_rs: Option<&mut InlineRowScales>,

    kv_cache: Option<&mut KvCache>,
) -> (DeviceResident<B>, u32) {
    run_forward_layers_with_dev(
        p,
        x0,
        None,
        x0_frac,
        layers,
        rope_cfg,
        dims,
        reveal_d2h_bytes,
        input_edge,
        capture,
        inline_rs,
        kv_cache,
    )
}

/// Same as [`run_forward_layers`], accepting an already-resident device copy of `x0`
/// to avoid redundant H2D re-uploads across checkpointed layers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_forward_layers_with_dev(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_dev: Option<DeviceResident<B>>,
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    reveal_d2h_bytes: &mut usize,
    input_edge: bool,
    capture: Option<&mut Vec<LayerCapture>>,
    inline_rs: Option<&mut InlineRowScales>,
    kv_cache: Option<&mut KvCache>,
) -> (DeviceResident<B>, u32) {
    run_forward_layers_ingested_inner(
        p,
        x0,
        x0_dev,
        x0_frac,
        layers,
        rope_cfg,
        dims,
        reveal_d2h_bytes,
        input_edge,
        &mut crate::witness_ingest::WitnessIngest::internal(),
        capture,
        inline_rs,
        kv_cache,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_forward_layers_ingested(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    reveal_d2h_bytes: &mut usize,

    input_edge: bool,
    ingest: &mut crate::witness_ingest::WitnessIngest,
    capture: Option<&mut Vec<LayerCapture>>,
    // `Some` = derive every row scale HERE, from the buffer that site normalizes,
    // instead of taking the caller's. See [`InlineRowScales`].
    inline_rs: Option<&mut InlineRowScales>,
    // See [`KvCache`]. FILL (`pos == None`) is byte-identical to `None` here ,
    // it only WRITES. A STEP (`pos == Some(p)`) requires `dims.n_s_vars == 0`:
    // the caller hands this function a ONE-ROW window and the cache supplies the
    // key axis.
    kv_cache: Option<&mut KvCache>,
) -> (DeviceResident<B>, u32) {
    run_forward_layers_ingested_inner(
        p,
        x0,
        None,
        x0_frac,
        layers,
        rope_cfg,
        dims,
        reveal_d2h_bytes,
        input_edge,
        ingest,
        capture,
        inline_rs,
        kv_cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_forward_layers_ingested_inner(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_dev: Option<DeviceResident<B>>,
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    reveal_d2h_bytes: &mut usize,
    input_edge: bool,
    ingest: &mut crate::witness_ingest::WitnessIngest,
    mut capture: Option<&mut Vec<LayerCapture>>,
    mut inline_rs: Option<&mut InlineRowScales>,
    mut kv_cache: Option<&mut KvCache>,
) -> (DeviceResident<B>, u32) {
    let (s, dm) = (dims.s(), dims.dm());
    let adims = dims.attn_dims();
    assert!(
        kv_cache.as_ref().and_then(|c| c.pos).is_none() || s == 1,
        "a KV decode STEP runs a one-row window; the cache carries the key axis"
    );
    let timing = p.is_timing_only();

    assert!(
        !(timing && inline_rs.is_some()),
        "ZKML_TIMING_ONLY stages placeholder activations; row scales cannot be derived from them"
    );

    let mut cur = match x0_dev {
        Some(d) if !d.is_absent() && d.len() == x0.len() => d,
        _ => p.upload_base_lazy(x0),
    };
    let mut frac = x0_frac;

    let site_base = p.weight_site_layer();
    for (l_idx, l) in layers.iter().enumerate() {
        p.set_weight_site_layer(site_base + l_idx);
        assert_eq!(l.heads.len(), dims.n_q_heads, "one HeadW per q-head");
        assert_eq!(l.kv.len(), dims.n_kv_heads, "one KvW per kv-group");
        assert_eq!(l.attn_r.len(), s, "attn rsqrt scalar per row");
        assert_eq!(l.mlp_rf.len(), s, "mlp rsqrt scalar per row");

        let cap_on = capture.is_some();
        // THIS layer's slice of the cache. Rebuilt per iteration because the
        // closure below borrows `p` and the cache at the same time.
        let kv_layer = kv_cache.as_deref_mut().map(|c| KvView {
            n_kv_vars: c.n_kv_vars,
            pos: c.pos,
            slots: &mut c.layers[l_idx],
        });
        let mut attn_cap: Option<AttnCapture> = None;
        let mut mlp_cap: Option<crate::resident::mlp::sound::MlpHalfWitness> = None;
        let x_in_frac = frac;
        // THE INLINE ROW-SCALE DERIVATION. `target` is the only thing the closure
        // needs to know; the two derived vectors come back out through
        // `derived_a` / `derived_m` because the closure cannot also hold
        // `inline_rs` while `p` is borrowed.
        let target = inline_rs.as_deref().map(|i| i.target_bits);
        let mut derived_a: Option<Vec<B>> = None;
        let mut derived_m: Option<Vec<B>> = None;
        let allow_dev_bf16 = !cap_on || layers.len() == 1;
        let Layered {
            x3c: x3c_dev,
            next_frac,
            out_c: out_c_cap,
            out_c_q: out_c_q_cap,
            out_c_q_dev: out_c_q_dev_cap,
            out_frac: out_frac_cap,
            x3_wide: x3_wide_cap,
            x3_q: x3_q_cap,
            x3_q_dev: x3_q_dev_cap,
            x3_frac: x3_frac_cap,
        } = crate::profile::timed("inference.layer", || {
            // attention sub-block (rmsnorm→QKV→softmax→O-proj+residual) → x2 (bf16).
            // DYADIC REWORK: the attention half now reports its output exponent
            // instead of the caller re-deriving it with a field search. `x2` is a
            // bf16 CAST OUTPUT, so its exponent is read off the FORMAT
            // (`scale::quantized_frac`): mechanism (1), exact and unaliasable.
            // (1) THE ATTENTION SITE normalizes the layer INPUT, and the layer
            //     input is `cur`: which the attention half is about to
            //     materialize for its own residual anyway. Same buffer, same
            //     frac, same rule as the shadow forward's step (1).
            derived_a = crate::profile::timed("inference.layer.rowscale", || {
                target.map(|k| {
                    // At `l_idx == 0`, `x0` is already the exact host copy of `cur` (zero D2H).
                    if l_idx == 0 && x0.len() == s * dm {
                        if crate::v13_census::on() {
                            crate::v13_census::rms_site("attn", site_base + l_idx, x0, frac, s, dm);
                        }
                        rowscale_site_par(x0, Frac(frac), s, dm, k).0
                    } else {
                        #[cfg(feature = "cuda_kernels")]
                        if k != 0
                            && !crate::v13_census::on()
                            && zkml_verifier::fasr_next::is_v7zk(
                                zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
                            )
                        {
                            if let Some(r) = rowscale_exact_unshifted_dev(&cur, s, dm)
                                .unwrap_or_else(|e| panic!("{e}"))
                            {
                                return r;
                            }
                        }
                        let xh = p.materialize_secret(&cur);
                        if crate::v13_census::on() {
                            crate::v13_census::rms_site("attn", site_base + l_idx, &xh, frac, s, dm);
                        }
                        rowscale_site_par(&xh, Frac(frac), s, dm, k).0
                    }
                })
            });
            let attn_r: &[B] = derived_a.as_deref().unwrap_or(l.attn_r);
            let (x2, x2_frac) = crate::profile::timed("inference.layer.attn", || {
                attn_block_forward_resident(
                    p, &cur, frac, attn_r, &l.heads, &l.kv, l.scales, rope_cfg, adims,
                    reveal_d2h_bytes,
                    if cap_on { Some(&mut attn_cap) } else { None },
                    kv_layer,
                    allow_dev_bf16,
                )
            });

            // (2) THE MLP SITE normalizes `xc = bf16(x2)`, and `x2` is right
            //     here. THIS is the line that deletes the shadow forward's
            //     attention-half PROBE outright: the probe existed only to learn
            //     `x2` before committing to `mlp_rf`, and a forward that has
            //     already run the attention half has nothing left to probe for.
            //     `xc` IS `x2` -- the MLP half's first op is a `Bf16` cast of an
            //     already-bf16 buffer, so the cast is the identity.
            derived_m = crate::profile::timed("inference.layer.rowscale", || {
                target.map(|k| {
                    #[cfg(feature = "cuda_kernels")]
                    if k != 0
                        && !crate::v13_census::on()
                        && zkml_verifier::fasr_next::is_v7zk(
                            zkml_reduction::skel::mask_slot::active_oend_stmt_byte(),
                        )
                    {
                        if let Some(r) = rowscale_exact_unshifted_dev(&x2, s, dm)
                            .unwrap_or_else(|e| panic!("{e}"))
                        {
                            return r;
                        }
                    }
                    let x2h = p.materialize_secret(&x2);
                    if crate::v13_census::on() {
                        crate::v13_census::rms_site("mlp", site_base + l_idx, &x2h, x2_frac, s, dm);
                    }
                    rowscale_site_par(&x2h, Frac(x2_frac), s, dm, k).0
                })
            });
            let mlp_rf: &[B] = derived_m.as_deref().unwrap_or(l.mlp_rf);

            let (out, out_frac, out_shift) = crate::profile::timed("inference.layer.mlp", || {
                mlp_block_forward_resident(
                    p, &x2, x2_frac, l.wgate, l.wup, l.wdown, l.scales, l.silu_table, mlp_rf,
                    dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars, input_edge, l_idx, ingest,
                    if cap_on { Some(&mut mlp_cap) } else { None },
                )
            });

            crate::profile::timed("inference.layer.tail", || {
            let _rg = crate::profile::region("fwd.tail");
            if timing {
                let out_c_dev = p.adopt_resident_base(vec![B::from(0u64); s * dm]);
                let (out_c, out_c_q) = p.cast_resident::<Bf16>(&out_c_dev, 0);
                let x3_dev = p.adopt_resident_base(vec![B::from(0u64); s * dm]);
                let (c, q) = p.cast_resident::<Bf16>(&x3_dev, 0);
                Layered {
                    x3c: c,
                    next_frac: 0,
                    out_c,
                    out_c_q,
                    out_c_q_dev: None,
                    out_frac: 0,
                    x3_wide: x3_dev,
                    x3_q: q,
                    x3_q_dev: None,
                    x3_frac: 0,
                }
            } else {
                // THE DESCALE (§2.2): decode `out` at its own exponent, state the
                // bf16 targets `out_shift` fracs finer, i.e. round `out·2^-s` =
                // the true MLP output. See `resident::mlp::sound::out_cast_fracs`.
                let (out_wide_f, out_target) =
                    crate::resident::mlp::sound::out_cast_fracs(out_frac, out_shift);
                let (out_c, out_c_q, out_c_q_dev) =
                    cast_bf16_maybe_dev(p, &out, out_wide_f, out_target, false, allow_dev_bf16);
                // `out_c` is a bf16 CAST OUTPUT, so its exponent comes off the
                // FORMAT: mechanism (1), exact and unaliasable: or off the
                // format BOUND where the site is committed (`ledger_bf16_frac`).
                let out_c_frac = ledger_bf16_frac(s * dm, out_target, &out_c_q);

                // A sum is only defined at a COMMON scale: `scale::sum` is the max
                // of the addends' exponents, and the coarser addend is LIFTED to it
                // (that lift is what `buffer_budget` charges and what overflowed).
                // Both addends are now bf16, so the max is <= 21.
                let x3_analytic = crate::scale::sum(Frac(x2_frac), Frac(out_c_frac));
                let x3_committed = bf16_cast_committed(s * dm, x3_analytic.get());
                #[cfg(feature = "cuda_kernels")]
                let cf_tail = w5_cf_gpu_on(timing);
                #[cfg(not(feature = "cuda_kernels"))]
                let cf_tail = false;
                let (x3_dev, x3_frac) = if cf_tail {
                    #[cfg(feature = "cuda_kernels")]
                    {
                        let hiding = crate::gpu1to1::fwd5::hiding_on();
                        let prof = zkml_reduction::privacy_profile::active();
                        let _rg = crate::profile::region("fwd.tail.budget");
                        crate::gpu1to1::fwdmod::hedge_cf::tail_cf(
                            p,
                            &x2,
                            &out_c,
                            x3_analytic,
                            x3_committed,
                            hiding,
                        )
                        .unwrap_or_else(|e| {
                            panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.tail", &e))
                        })
                    }
                    #[cfg(not(feature = "cuda_kernels"))]
                    unreachable!()
                } else {
                    let (x2_h, out_c_h) = (p.materialize_secret(&x2), p.materialize_secret(&out_c));
                    // KEYED `hst.residual`: the MLP residual add (host glue).
                    let x3_wide: Vec<B> = crate::profile::timed("hst.residual", || {
                        x2_h.iter().zip(out_c_h.iter()).map(|(&a, &b)| a + b).collect()
                    });
                    crate::scale::trace_buffer("x3_wide (x2 + bf16(mlp out))", &x3_wide);
                    crate::scale::trace_magnitude("x2  (attn residual)", &x2_h, Frac(x2_frac));
                    crate::scale::trace_magnitude("out_c (mlp out, descaled)", &out_c_h, Frac(out_c_frac));

                    let x3_frac_f = {
                        let _rg = crate::profile::region("fwd.tail.budget");
                        crate::scale::guard_budget("x3 = x2 + bf16(mlp_out)", &x3_wide, x3_analytic)
                    }
                    .unwrap_or_else(|e| {
                        panic!(
                            "{e} — x3 = x2 + bf16(mlp_out) at analytic frac {} \
                             (x2 {x2_frac}, out_c {out_c_frac})",
                            x3_analytic.get()
                        )
                    });
                    // On the bf16 committed arm there is no reveal for the ledger's
                    // `layer.x3` row to read `tz` off, so the row is `declared ==
                    // analytic` and the forward does NOT tighten here. `guard_budget`
                    // still ran: the budget check is the same, the declaration is the
                    // bound. (The predicate is frac-independent for bf16, so keying
                    // it on the analytic frac and on the tightened one agree.)
                    let x3_frac = x3_declared_frac(x3_committed, x3_analytic.get(), x3_frac_f.get());
                    crate::scale::trace_magnitude("x3  (layer output)", &x3_wide, Frac(x3_frac));
                    (p.adopt_resident_base(x3_wide), x3_frac)
                };
                let (x3c, x3q, x3q_dev) = cast_bf16_maybe_dev(p, &x3_dev, x3_frac, x3_frac, false, allow_dev_bf16);
                // Next layer's input exponent: read off the bf16 FORMAT of the cast
                // output, never searched: or the format bound where committed.
                let nf = ledger_bf16_frac(s * dm, x3_frac, &x3q);
                Layered {
                    x3c,
                    next_frac: nf,
                    out_c,
                    out_c_q,
                    out_c_q_dev,
                    out_frac,
                    x3_wide: x3_dev,
                    x3_q: x3q,
                    x3_q_dev: x3q_dev,
                    x3_frac,
                }
            }
            })
        });
        // The Ozaki scratch cache must not outlive the layer (opening headroom).
        #[cfg(feature = "cuda_kernels")]
        {
            // ZKML-DISPATCH-UNREGISTERED: host cache trim, no compute site.
            let _ = crate::gpu_ntt::ozaki_pool_trim();
        }
        if let Some(irs) = inline_rs.as_deref_mut() {
            irs.attn_r.push(derived_a.take().expect("inline attn row scale"));
            irs.mlp_rf.push(derived_m.take().expect("inline mlp row scale"));
        }
        if let Some(sink) = capture.as_deref_mut() {
            let x_in = std::mem::replace(&mut cur, x3c_dev);
            let a = attn_cap.take().expect("attention capture");
            let lc = LayerCapture {
                x: x_in,
                x_frac: x_in_frac,
                attn_cap: a,
                mlp: mlp_cap.take().expect("mlp capture"),
                out_c: out_c_cap,
                out_c_q: out_c_q_cap,
                out_c_q_dev: out_c_q_dev_cap,
                out_frac: out_frac_cap,
                x3_wide: x3_wide_cap,
                x3_q: x3_q_cap,
                x3_q_dev: x3_q_dev_cap,
                x3_frac: x3_frac_cap,
            };
            #[cfg(feature = "cuda_kernels")]
            if crate::gpu1to1::fwdmod::compare_on() {

                let (rn1, rn2): (Vec<B>, Vec<B>) = match inline_rs.as_deref() {
                    Some(i) => (
                        i.attn_r.last().cloned().unwrap_or_else(|| l.attn_r.to_vec()),
                        i.mlp_rf.last().cloned().unwrap_or_else(|| l.mlp_rf.to_vec()),
                    ),
                    None => (l.attn_r.to_vec(), l.mlp_rf.to_vec()),
                };
                fwdmod_hook::compare_layer(p, &lc, l, &dims, l_idx, &rn1, &rn2);
            }
            sink.push(lc);
        } else {
            cur = x3c_dev;
        }
        frac = next_frac;
    }
    p.set_weight_site_layer(site_base);
    (cur, frac)
}

/// Run the whole-model faithful forward INFERENCE resident and prove the final
/// Every RMSNorm site's PUBLIC row scale, derived from the buffer that site
/// actually normalizes. See [`derive_inference_row_scales`].
pub struct DerivedRowScales {
    /// Per layer, the attention half's scale: the rsqrt of the layer INPUT `x`.
    pub attn_r: Vec<Vec<B>>,
    /// Per layer, the MLP half's scale: the rsqrt of `xc = bf16(x2)`.
    pub mlp_rf: Vec<Vec<B>>,
    /// The head's scale: the rsqrt of `x_final`.
    pub final_rf: Vec<B>,
    /// Each site's derived PUBLIC exponent, in the order
    /// `[attn_0, mlp_0, attn_1, mlp_1, …, head]`. Reported, not consumed: the
    /// forward and the verifier both re-read it with `scale::leaf_frac`.
    pub fracs: Vec<u32>,
}

pub fn derive_inference_row_scales(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    target_bits: u32,
) -> DerivedRowScales {
    derive_inference_row_scales_with(x0, x0_frac, layers, rope_cfg, dims, target_bits, &|x, f, r, c, t| {
        rowscale_site(x, f, r, c, t)
    })
}

pub fn certified_row_scale_rule(
    x: &[B],
    declared: Frac,
    rows: usize,
    cols: usize,
    target_bits: u32,
) -> (Vec<B>, Frac) {
    if target_bits == 0 {
        // The identity contract, preserved verbatim: `scale::rmsnorm_row_scales`
        // short-circuits here and so must every rule, or a fixture that asks for
        // the identity gets a searched scale instead and the two derivations
        // disagree about what `target_bits == 0` means.
        return (vec![B::from(1u64); rows], Frac::ZERO);
    }
    let n_model_vars = cols.trailing_zeros() as usize;
    debug_assert_eq!(1usize << n_model_vars, cols, "d_model must be a power of two");
    // THE DECLARED frac, not `activation_frac`'s. The certificate's verifier
    // holds only the site's PUBLIC exponent (`AttnPublic::x_frac`, the MLP's
    // `x2_frac`, the head's), and it reads the mean square at
    // `ms_frac = 2·in_frac + n_col`: so a derivation at a DIFFERENT `in_frac`
    // certifies `r` against a mean square `2^(2Δ)` out and the verifier refuses
    // an HONEST scale. Same value on both sides or neither.
    debug_assert!(
        crate::resident::model::train_sound::activation_frac(x) <= declared.get(),
        "the site's buffer is not an exact dyadic at the frac the chain declares"
    );
    let (rms, rf) = crate::resident::model::train_sound::rms_site_at(
        x,
        n_model_vars,
        rows,
        zkml_reduction::rsqrt::MIN_RSQRT_ACCURACY_BITS,
        target_bits,
        0,
        Some(declared.get()),
    );
    (rf, Frac(rms.r_frac))
}

/// [`derive_inference_row_scales`] against [`certified_row_scale_rule`]: the
/// derivation that survives the row-scale certificate. See that function for
/// why it is not yet the default.
pub fn derive_inference_row_scales_certified(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    target_bits: u32,
) -> DerivedRowScales {
    derive_inference_row_scales_with(
        x0, x0_frac, layers, rope_cfg, dims, target_bits, &certified_row_scale_rule,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn derive_inference_row_scales_with(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    target_bits: u32,
    rule: &dyn Fn(&[B], Frac, usize, usize, u32) -> (Vec<B>, Frac),
) -> DerivedRowScales {
    let (s, dm) = (dims.s(), dims.dm());
    assert_eq!(layers.len(), dims.n_layers, "one LayerWeights per layer");
    let ones = vec![B::from(1u64); s];
    if target_bits == 0 {
        return DerivedRowScales {
            attn_r: vec![ones.clone(); dims.n_layers],
            mlp_rf: vec![ones.clone(); dims.n_layers],
            final_rf: ones,
            fracs: vec![0; 2 * dims.n_layers + 1],
        };
    }
    let mut p = GpuPipeline::new();
    let (mut cur, mut frac) = (zkml_reduction::wipe::SecretVec::new(x0.to_vec()), x0_frac);
    let (mut attn_r, mut mlp_rf, mut fracs) = (Vec::new(), Vec::new(), Vec::new());

    for (l_idx, l) in layers.iter().enumerate() {
        // THE WEIGHT REGISTRY's model-layer base. Both the probe below and the
        // definitive run re-enter the forward with ONE layer, so without this
        // every layer's weights would be keyed as layer 0's: and the registry
        // would serve them as such. This is the site that makes the base
        // necessary rather than decorative.
        p.set_weight_site_layer(l_idx);
        // (1) the attention site normalizes the layer INPUT: known exactly, now.
        let (a_r, a_k) =
            crate::profile::timed("rscale.rule", || rule(&cur, Frac(frac), s, dm, target_bits));
        // (2) PROBE for `xc = bf16(x2)`, which the MLP site normalizes. `x2` is
        //     the ATTENTION half's output, so the probe runs the attention half
        //     ALONE: no `mlp_rf` is needed to learn it, and therefore none is
        //     guessed. (An earlier version ran the whole layer with a seeded
        //     `mlp_rf`; the seed is by definition the one number this step does
        //     not know yet, and at real width it blew the budget at layer 7 with
        //     a seed of `attn_r` and at layer 2 with a seed of `1`: inside a
        //     PROBE, i.e. in a forward nobody was going to prove.)
        //
        //     `xc` IS `x2`: the MLP half's first op is `cast_resident::<Bf16>` on
        //     an already-bf16 buffer, so the cast is the identity and
        //     `xc_frac == x2_frac`. The MLP half's own `xc_frac` is asserted equal
        //     to this in the definitive run below.
        let (xc, x2_frac) = crate::profile::timed("rscale.probe_attn", || {
            let x_dev = p.upload_base(&cur);
            let mut d2h = 0usize;
            let (x2c, f) = attn_block_forward_resident(
                &mut p, &x_dev, frac, &a_r, &l.heads, &l.kv, l.scales, rope_cfg,
                dims.attn_dims(), &mut d2h, None, None, true,
            );
            (p.materialize_secret(&x2c), f)
        });
        let (m_rf, m_k) =
            crate::profile::timed("rscale.rule", || rule(&xc, Frac(x2_frac), s, dm, target_bits));
        if crate::runtime::flag("ZKML_FRAC_TRACE") {
            let span = |v: &[B], f: u32| {
                let r = crate::scale::row_rms(v, Frac(f), s, dm);
                let (lo, hi) = r.iter().fold((f64::INFINITY, 0f64), |(a, b), &x| {
                    (if x > 0.0 { a.min(x) } else { a }, b.max(x))
                });
                (lo, hi)
            };
            let (xlo, xhi) = span(&cur, frac);
            let (clo, chi) = span(&xc, x2_frac);
            eprintln!(
                "[RSCALE] layer {}: x frac {frac} rms {xlo:.2e}..{xhi:.2e} -> attn_r frac {} | \
                 xc frac {x2_frac} rms {clo:.2e}..{chi:.2e} -> mlp_rf frac {}",
                attn_r.len(),
                a_k.get(),
                m_k.get(),
            );
        }
        // (3) the definitive run, with both of this layer's true scales.
        let (cap, out, out_frac) = crate::profile::timed("rscale.definitive", || {
            run_one_layer_forward(&mut p, &cur, frac, l, &a_r, &m_rf, rope_cfg, dims)
        });
        debug_assert_eq!(
            &*p.materialize_secret(&cap.mlp.xc),
            &*xc,
            "the probe must not move x2 — `xc` is independent of `mlp_rf`"
        );
        debug_assert_eq!(
            cap.mlp.xc_frac, x2_frac,
            "`xc` is a bf16 cast of an already-bf16 `x2`, so the probe's frac IS the \
             MLP site's frac"
        );
        cur = p.materialize_secret(&out).into_secret_vec();
        frac = out_frac;
        attn_r.push(a_r);
        mlp_rf.push(m_rf);
        fracs.push(a_k.get());
        fracs.push(m_k.get());
    }
    p.set_weight_site_layer(0);
    let (final_rf, f_k) =
        crate::profile::timed("rscale.rule", || rule(&cur, Frac(frac), s, dm, target_bits));
    fracs.push(f_k.get());
    DerivedRowScales { attn_r, mlp_rf, final_rf, fracs }
}

fn run_one_layer_forward(
    p: &mut GpuPipeline,
    x: &[B],
    frac: u32,
    l: &LayerWeights<'_>,
    attn_r: &[B],
    mlp_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
) -> (LayerCapture, DeviceResident<B>, u32) {

    let input_edge = true;
    let lw = LayerWeights {
        heads: l.heads.iter().map(|h| HeadW { wq: h.wq, wo: h.wo }).collect(),
        kv: l.kv.iter().map(|k| KvW { wk: k.wk, wv: k.wv }).collect(),
        wgate: l.wgate,
        wup: l.wup,
        wdown: l.wdown,
        silu_table: l.silu_table,
        attn_r,
        mlp_rf,

        scales: l.scales,
    };
    let one = InferenceDims { n_layers: 1, ..dims };
    let mut caps = Vec::with_capacity(1);
    let mut d2h = 0usize;
    let (out, out_frac) = run_forward_layers(
        p,
        x,
        frac,
        std::slice::from_ref(&lw),
        rope_cfg,
        one,
        &mut d2h,
        input_edge,
        Some(&mut caps),
        None,
        None,
    );
    (caps.pop().expect("one layer capture"), out, out_frac)
}

/// logits claim.
///
/// `x0` is the embedded input (`s × dm`, exact dyadic at `x0_frac`); `layers` are
/// the L transformer layers' fp8 weights; `w_unemb` is the fp8 unembedding
/// (`dm × vocab`); `final_rf` is the head RMSNorm rsqrt scalar (len `s`, host
/// math). `eq_f`/`eq_g` (len `s`) restrict the logits' rows into the two sum-check
/// operands; the proven sum-check has `n_vocab_vars` rounds. Only the weights /
/// input upload once and only the FS scalars + softmax reveals cross the bus: no
/// activation re-crosses between layers (the residency invariant, ledger-checked).
#[allow(clippy::too_many_arguments)]
pub fn resident_faithful_inference_forward(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    w_unemb: &[Fp8],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    eq_f: &[E],
    eq_g: &[E],
    label: &'static [u8],
) -> InferenceForwardOutcome {
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    assert_eq!(layers.len(), dims.n_layers, "one LayerWeights per layer");
    assert_eq!(x0.len(), s * dm, "x0 shape");
    assert_eq!(w_unemb.len(), dm * vocab, "W_unemb shape");
    assert_eq!(final_rf.len(), s, "one final rsqrt scalar per row");
    assert_eq!(eq_f.len(), s, "eq_f length = rows");
    assert_eq!(eq_g.len(), s, "eq_g length = rows");
    let adims = dims.attn_dims();
    let _ = dh;

    let mut p = GpuPipeline::new();

    if crate::runtime::flag("ZKML_TIMING_ONLY") {
        p.set_timing_only(true);
    }
    let mut reveal_d2h_bytes = 0usize;

    // embedding upload (one-time H→D) + the stacked layers; the activation stays
    // resident from here (see `run_forward_layers`).
    let (cur, _frac) =
        run_forward_layers(&mut p, x0, x0_frac, layers, rope_cfg, dims, &mut reveal_d2h_bytes, true, None, None, None);

    // head: final RMSNorm → logits (unembed GEMM).
    let normed = crate::profile::timed("inference.head.rmsnorm", || {
        p.rmsnorm_resident(&cur, final_rf, s, dm)
    });
    let wunemb_dev =
        crate::profile::timed("inference.head.unemb_upload", || p.upload_base(&fp8_field(w_unemb)));

    let fold_head = fold_head_enabled() && !p.is_timing_only();

    let (logits, f, g) = if fold_head {
        let (f, g) = crate::profile::timed("inference.head.logits_fold", || {
            // restrict normed ROWS → nf_f, nf_g (length dm, ext).
            let nf_f = p.restrict(&normed, eq_f, s, dm, true);
            let nf_g = p.restrict(&normed, eq_g, s, dm, true);
            // GEMV through W_unemb: f = nf_f · W_unemb, g = nf_g · W_unemb (length vocab).
            // SEAM 19: a no-oracle placeholder is ABSENT, not empty
            // (GpuPipeline::host_or_absent). The head fold's restrict outputs are
            // small, so on a device build this is a bounded D→H, not a stub.
            let nf_f_h = p.host_or_absent_ext(&nf_f).unwrap_or_default();
            let nf_g_h = p.host_or_absent_ext(&nf_g).unwrap_or_default();
            let f = p.restrict(&wunemb_dev, &nf_f_h, dm, vocab, true);
            let g = p.restrict(&wunemb_dev, &nf_g_h, dm, vocab, true);
            (f, g)
        });
        (Vec::new(), f, g)
    } else {
        let logits = crate::profile::timed("inference.head.unemb_gemm", || {
            p.witness_gemm(&normed, &wunemb_dev, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars)
        });
        // prove the logits claim: restrict rows → resident product sum-check.
        let (f, g) = crate::profile::timed("inference.head.restrict", || {
            (
                p.restrict(&logits, eq_f, s, vocab, true),
                p.restrict(&logits, eq_g, s, vocab, true),
            )
        });

        let lv = crate::profile::timed("hst.logits_copy", || {
            p.host_or_absent(&logits).unwrap_or_default()
        });
        (lv, f, g)
    };

    let mut pt = Transcript::new(label);
    let rs = crate::profile::timed("inference.head.sumcheck", || p.sumcheck_resident(&f, &g, &mut pt));

    let verified = crate::profile::timed("hst.head_verify", || {
        let mut vt = Transcript::new(label);
        match verify_ext(rs.claimed_sum, dims.n_vocab_vars, &rs.proof, &mut vt) {
            Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
            None => false,
        }
    });

    InferenceForwardOutcome {
        logits,
        rs,
        verified,
        ledger: p.ledger(),
        reveal_d2h_bytes,
    }
}

// ===========================================================================
// The SOUND resident inference prove (convergence increment 1, wired).
// ===========================================================================

/// Outcome of a SOUND resident inference prove: the same resident forward as
/// [`resident_faithful_inference_forward`], but the head is the real chained
/// Fiat–Shamir reduction of [`crate::resident::head::sound`] instead of the
/// harness's isolated logits sum-check.
pub struct SoundInferenceOutcome {

    pub logits: Vec<B>,

    pub x_final: Vec<B>,
    /// The head reduction: FS logits point, discharged logits value, the chained
    /// `x_final` claim, and the proof.
    pub head: crate::resident::head::sound::SoundHeadOutcome,
    /// Independent verification of the head reduction (opens `W_unemb`).
    pub verified: bool,
    /// The x0 / unembed commitments the transcript was seeded from.
    pub x0_c: LigeroCommitment,
    pub w_unemb_c: LigeroCommitment,

    pub layers: Vec<LayerCapture>,
    pub ledger: TransferLedger,
    pub reveal_d2h_bytes: usize,

    pub x_final_frac: u32,
}

/// Run the whole-model faithful forward INFERENCE resident and prove its head
/// SOUNDLY: seed one transcript from the committed embedding + committed unembed,
/// squeeze the logits restriction point from it, and reduce the logits claim
/// through the unembed GEMM (weight claim opened against its Ligero commitment)
/// and the final RMSNorm down to a claim on `x_final`.
///
/// This is increment 1 of the convergence plan wired to the real resident chain.
/// The returned `head.x_final_claim` is the input to increment 2, which will push
/// it down through the L layers to the committed `x0`; until that lands, the
/// LAYERS themselves are still unproven: this function proves the head, and says
/// so, rather than proving an isolated claim about a buffer.
#[allow(clippy::too_many_arguments)]
pub fn resident_faithful_inference_sound(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    w_unemb: &[Fp8],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    pcs: &LigeroPcs,
    label: &'static [u8],
) -> SoundInferenceOutcome {
    use crate::resident::head::sound::{prove_resident_head_sound, verify_resident_head_sound, HeadDims};

    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    assert_eq!(layers.len(), dims.n_layers, "one LayerWeights per layer");
    assert_eq!(x0.len(), s * dm, "x0 shape");
    assert_eq!(w_unemb.len(), dm * vocab, "W_unemb shape");
    assert_eq!(final_rf.len(), s, "one final rsqrt scalar per row");
    let hdims = HeadDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_vocab_vars: dims.n_vocab_vars,
    };

    // COMMIT the statement (amortized, one-time per model/prompt): the embedding
    // x0 and the unembedding weight. These roots seed the Fiat–Shamir transcript,
    // and the unembed opening discharges the head's weight claim.
    let w_unemb_f = fp8_field(w_unemb);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(pcs, x0, dims.n_s_vars + dims.n_model_vars);
    let _ = x0_prover; // opened by increment 2, once the layer chain reaches x0.
    let (w_prover, w_unemb_c) =
        MultilinearPcs::<B>::commit(pcs, &w_unemb_f, dims.n_model_vars + dims.n_vocab_vars);

    let mut p = GpuPipeline::new();
    if crate::runtime::flag("ZKML_TIMING_ONLY") {
        p.set_timing_only(true);
    }
    let timing = p.is_timing_only();
    let mut reveal_d2h_bytes = 0usize;

    // The identical resident forward the harness runs, with the per-layer
    // intermediates CAPTURED so the layer reductions can consume them (capture
    // is off in the harness path, which is therefore cost-identical).
    let mut layer_caps: Vec<LayerCapture> = Vec::with_capacity(dims.n_layers);
    let (cur, x_final_frac) = run_forward_layers(
        &mut p, x0, x0_frac, layers, rope_cfg, dims, &mut reveal_d2h_bytes, true,
        if timing { None } else { Some(&mut layer_caps) },
        None,
        None,
    );

    // head ops: final RMSNorm, then the unembed GEMM (the logits the claim is about).
    let normed = crate::profile::timed("inference.head.rmsnorm", || {
        p.rmsnorm_resident(&cur, final_rf, s, dm)
    });
    let wunemb_dev = crate::profile::timed("inference.head.unemb_upload", || p.upload_base(&w_unemb_f));
    let logits_dev = crate::profile::timed("inference.head.unemb_gemm", || {
        p.witness_gemm(&normed, &wunemb_dev, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars)
    });

    // THE HEAD'S TOKEN BINDING, on a path that has no prompt.
    //
    // `run_sound_inference` is the HARNESS: it proves the head over a caller's
    // `x0` and never runs the layer chain or the embedding gather, so there is no
    // token sequence anywhere in scope and nothing here spends `ids`: the head
    // only absorbs them. An all-zero prompt is therefore a fixture, not a claim,
    // and it is spelled out rather than hidden so that nobody reads a `verified`
    // from this function as a statement about an input.
    //
    // The claimed position is the LAST one, which is the prefill-argmax
    // convention the whole repo uses (`m.real_len - 1`).
    let head_ids = vec![0usize; s];
    let head_out_pos = s - 1;
    let head_logit_row: Vec<B> = {
        let v = 1usize << dims.n_vocab_vars;
        let all = logits_dev.host_view();
        all[head_out_pos * v..(head_out_pos + 1) * v].to_vec()
    };

    let head_w_unemb_frac =
        crate::scale::leaf_frac(&w_unemb_f).map_or(0, |f| f.get());
    let head_out_claim = crate::resident::head::sound::OutputClaim::single(
        head_out_pos,
        crate::resident::head::sound::row_argmax(
            &head_logit_row, final_rf[head_out_pos], x_final_frac, head_w_unemb_frac,
        )
        .unwrap_or(0),
    );

    // The SOUND head reduction over the resident buffers.
    let mut pt = Transcript::new(label);
    let head = crate::profile::timed("inference.head.sound", || {
        prove_resident_head_sound(
            &mut p, pcs, &cur, &normed, final_rf, &wunemb_dev, &w_prover, &w_unemb_c, hdims,
            &[&x0_c, &w_unemb_c], None, x_final_frac, head_w_unemb_frac, &head_ids,
            &head_out_claim,
            logits_dev.host_view(), &mut pt,
        )
    });

    let mut vt = Transcript::new(label);
    let verified = verify_resident_head_sound(
        pcs, hdims, &[&x0_c, &w_unemb_c], &w_unemb_c, final_rf, None, x_final_frac,
        head_w_unemb_frac,
        &head_ids, &head.out, head.logits_value, &head.proof, &mut vt,
    )
    .is_some_and(|(point, claim)| {
        point == head.logits_point
            && claim.point == head.x_final_claim.point
            && claim.value == head.x_final_claim.value
    });

    SoundInferenceOutcome {
        x_final_frac,
        logits: if timing { Vec::new() } else { logits_dev.host_view().to_vec() },
        x_final: if timing { Vec::new() } else { cur.host_view().to_vec() },

        head,
        verified,
        x0_c,
        w_unemb_c,
        layers: layer_caps,
        ledger: p.ledger(),
        reveal_d2h_bytes,
    }
}

#[cfg(test)]
pub struct SoundInferenceFixture {
    pub outcome: SoundInferenceOutcome,
    pub wgate: Vec<Vec<B>>,
    pub wup: Vec<Vec<B>>,
    pub wdown: Vec<Vec<B>>,
    pub mlp_rf: Vec<B>,
    pub attn_r: Vec<B>,
    pub wq: Vec<Vec<Vec<B>>>,
    pub wo: Vec<Vec<Vec<B>>>,
    pub wk: Vec<Vec<Vec<B>>>,
    pub wv: Vec<Vec<Vec<B>>>,
}

#[cfg(test)]
pub fn sound_inference_fixture(dims: InferenceDims, pcs: &LigeroPcs) -> SoundInferenceFixture {
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    let mk_tbl = |n: usize, seed: usize| -> Vec<B> {
        (0..n).map(|i| Bf16::quantize(((i + seed) % 3) as f64 * 0.5).to_field::<B>()).collect()
    };
    struct LW {
        wqs: Vec<Vec<Fp8>>,
        wos: Vec<Vec<Fp8>>,
        wks: Vec<Vec<Fp8>>,
        wvs: Vec<Vec<Fp8>>,
        wgate: Vec<Fp8>,
        wup: Vec<Fp8>,
        wdown: Vec<Fp8>,
        silu: Vec<B>,
        r: Vec<B>,
    }
    let r = vec![B::from(1u64); s];
    let lws: Vec<LW> = (0..dims.n_layers)
        .map(|li| LW {
            wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, li + h + 1)).collect(),
            wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, li + h + 2)).collect(),
            wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 3)).collect(),
            wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 4)).collect(),
            wgate: mk(dm * df, li + 5),
            wup: mk(dm * df, li + 6),
            wdown: mk(df * dm, li + 7),
            silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, li + 8),
            r: r.clone(),
        })
        .collect();
    let layers: Vec<LayerWeights> = lws
        .iter()
        .map(|lw| LayerWeights {
            heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &lw.wqs[h], wo: &lw.wos[h] }).collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &lw.wks[g], wv: &lw.wvs[g] }).collect(),
            wgate: &lw.wgate,
            wup: &lw.wup,
            wdown: &lw.wdown,
            silu_table: &lw.silu,
            attn_r: &lw.r,
            mlp_rf: &lw.r,
            scales: crate::scale::WeightScales::NONE,
        })
        .collect();
    let w_unemb = mk(dm * vocab, 99);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let outcome = resident_faithful_inference_sound(
        &x0, 4, &layers, &w_unemb, &r, &rope_cfg, dims, pcs, b"sound-inference-fixture",
    );
    SoundInferenceFixture {
        outcome,
        wgate: lws.iter().map(|lw| fp8_field(&lw.wgate)).collect(),
        wup: lws.iter().map(|lw| fp8_field(&lw.wup)).collect(),
        wdown: lws.iter().map(|lw| fp8_field(&lw.wdown)).collect(),
        mlp_rf: r.clone(),
        attn_r: r,
        wq: lws.iter().map(|lw| lw.wqs.iter().map(|w| fp8_field(w)).collect()).collect(),
        wo: lws.iter().map(|lw| lw.wos.iter().map(|w| fp8_field(w)).collect()).collect(),
        wk: lws.iter().map(|lw| lw.wks.iter().map(|w| fp8_field(w)).collect()).collect(),
        wv: lws.iter().map(|lw| lw.wvs.iter().map(|w| fp8_field(w)).collect()).collect(),
    }
}

// ===========================================================================
// Independent reference: the SAME forward chain via the already-validated public
// block references (naive field GEMMs + identical wide_exp / RoPE / SiLU / cast /
// rmsnorm specs), so the correctness gate is NOT circular. Returns
// `(logits, logits_claim)`.
// ===========================================================================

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

/// Independent whole-model faithful forward reference. `dummy_eq` (len `s`) feeds
/// the block reference's (ignored) claim.
#[allow(clippy::too_many_arguments)]
pub fn faithful_inference_reference(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    w_unemb: &[Fp8],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    eq_f: &[E],
    eq_g: &[E],
) -> (Vec<B>, E) {
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    let adims = dims.attn_dims();
    let dummy_eq: Vec<E> = vec![E::from(1u64); s];

    let ref_frac = |v: &[B], what: &str| -> u32 {
        crate::scale::observed_frac(v, crate::scale::MANTISSA_BITS)
            .unwrap_or_else(|| panic!("reference: {what} is not a bounded dyadic buffer"))
            .get()
    };
    let mut cur = x0.to_vec();
    let mut frac = x0_frac;
    for l in layers {

        assert_eq!(
            l.scales,
            crate::scale::WeightScales::NONE,
            "the independent inference REFERENCE does not implement the per-tensor \
             weight scales (wall #5a); it is a fixture oracle. Thread them through \
             `attn_block_forward_reference` / `mlp_forward_reference` before pointing \
             it at a real checkpoint."
        );
        // attention block reference → x2 (bit-identical to the resident block's x2).
        // THE REQUANT DOMAIN, read from the same one reader the forward reads
        // (`head_domain_force` included, so a test that pins an arm pins BOTH
        // sides of the comparison). The reference re-derives that arm itself ,
        // see `attn_block_forward_reference`'s doc.
        let (_attn, x2, _claim) = attn_block_forward_reference(
            &cur, frac, l.attn_r, &l.heads, &l.kv, rope_cfg, adims, requant_head_domain(),
            &dummy_eq, &dummy_eq,
        );
        let x2_frac = ref_frac(&x2, "x2");
        // MLP block reference → out.
        let wgate_f = fp8_field(l.wgate);
        let wup_f = fp8_field(l.wup);
        let wdown_f = fp8_field(l.wdown);

        let dff = 1usize << dims.n_ff_vars;
        let xcq = crate::cast::cast_values::<B, Bf16>(&x2, x2_frac);
        let xc: Vec<B> = xcq.iter().map(|v| v.to_field::<B>()).collect();
        let normed = crate::resident::mlp::ops::rmsnorm_ref(&xc, l.mlp_rf, s, dm);
        let n_frac = ref_frac(&normed, "mlp normed");
        let n_op_frac = crate::scale::operand_frac::<Fp8>(crate::scale::max_magnitude_at(
            &normed,
            crate::scale::Frac(n_frac),
        ));
        let n_q = crate::cast::cast_values_scaled_checked::<B, Fp8>(&normed, n_frac, n_op_frac)
            .expect("reference: normed decodes at its scanned frac");
        let normed_op: Vec<B> = n_q.iter().map(|q| q.to_field::<B>()).collect();
        let sigma = n_frac as i64 - n_op_frac as i64;
        let gate = naive_gemm(&normed_op, &wgate_f, s, dm, dff);
        let up = naive_gemm(&normed_op, &wup_f, s, dm, dff);
        // The gate branch's payback, independently: the table is indexed by the
        // DESCALED gate. `σ` is this reference's own (`n_frac − n_op_frac`), and
        // the two mechanisms agree on it for the same reason they agree on `h`'s.
        // The bin is a QUANTIZATION OF THE VALUE (RT45), so the reference needs
        // the gate's denominator: and takes it the independent way, by SCANNING
        // (`ref_frac`) where the resident chain derives it analytically from
        // public leaves. That the two agree is not assumed: the bin is a function
        // of the VALUE `mag·2^-(frac+σ)` alone, so a reference frac that is δ
        // coarser carries a mantissa 2^δ smaller and reaches the same fp8 code
        // (`silu_index_is_invariant_under_the_declared_frac`). Same independence
        // discipline as the `h` edge below.
        let gate_frac = ref_frac(&gate, "mlp gate");
        let perm: Vec<usize> = gate
            .iter()
            .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, sigma))
            .collect();
        let silu: Vec<B> = perm.iter().map(|&i| l.silu_table[i]).collect();
        let h: Vec<B> = silu.iter().zip(&up).map(|(&a, &b)| a * b).collect();
        let h_frac = ref_frac(&h, "mlp h (silu⊙up)");

        let h_op_frac = crate::scale::operand_frac::<Fp8>(crate::scale::max_magnitude_at(
            &h,
            crate::scale::Frac(h_frac),
        ));
        let h_op: Vec<B> = crate::resident::mlp::sound::reference_operand_edge_field(&h, h_frac);
        let out = naive_gemm(&h_op, &wdown_f, s, 1usize << dims.n_ff_vars, dm);
        // The §2.2 escape hatch, INDEPENDENTLY: `out_c = bf16(out)` before the
        // residual. The frac declared here comes from the reference's own scan of
        // `out`, not from the resident chain's analytic bound: the two mechanisms
        // may return different fracs, and `cast_output_is_invariant_under_the_
        // declared_frac` is why the bf16 images still agree bit-for-bit.
        // …and THE DESCALE at the same cast the resident chain uses: `out` denotes
        // `out_real · 2^s`, so the bf16 targets are stated `s` fracs finer. The
        // shift is this reference's own (`h_frac − h_op_frac` above), which is why
        // the images match even though neither frac has to.
        let out_frac = ref_frac(&out, "mlp out");
        let (out_wide_f, out_target) = crate::resident::mlp::sound::out_cast_fracs(
            out_frac,

            (h_frac as i64 - h_op_frac as i64) + sigma,
        );
        let out_c: Vec<B> =
            crate::cast::cast_values_scaled_checked::<B, Bf16>(&out, out_wide_f, out_target)
                .expect("reference: the MLP output decodes at its scanned frac")
                .iter()
                .map(|q| q.to_field::<B>())
                .collect();
        // residual + re-embed.
        let x3_wide: Vec<B> = x2.iter().zip(&out_c).map(|(&a, &b)| a + b).collect();
        let x3_frac = ref_frac(&x3_wide, "x3_wide");
        let x3q = crate::cast::cast_values::<B, Bf16>(&x3_wide, x3_frac);
        cur = x3q.iter().map(|q| q.to_field::<B>()).collect();
        frac = ref_frac(&cur, "x3 (bf16)");
    }
    // head.
    let normed = crate::resident::mlp::ops::rmsnorm_ref(&cur, final_rf, s, dm);
    let logits = naive_gemm(&normed, &fp8_field(w_unemb), s, dm, vocab);
    let f = restrict_base_by_ext(&logits, eq_f, s, vocab, true);
    let g = restrict_base_by_ext(&logits, eq_g, s, vocab, true);
    let claim = f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y);
    (logits, claim)
}

pub fn resident_faithful_inference_prod(dims: InferenceDims) -> InferenceForwardOutcome {
    let n_layers = dims.n_layers;
    let n_s_vars = dims.n_s_vars;
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let x0_frac = 4u32;

    // Deterministic tiny integer input (exact fp8) + identity rmsnorm scalars.
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let r = vec![B::from(1u64); s];

    // Deterministic tiny fp8 weights (small integers → exact fp8, bounded frac).
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    // A tiny dyadic SiLU table (small halves → exact bf16, bounded frac).
    let mk_tbl = |n: usize, seed: usize| -> Vec<B> {
        (0..n).map(|i| Bf16::quantize(((i + seed) % 3) as f64 * 0.5).to_field::<B>()).collect()
    };

    // Per-layer weight storage (owned; borrowed into LayerWeights below).
    struct LW {
        wqs: Vec<Vec<Fp8>>,
        wos: Vec<Vec<Fp8>>,
        wks: Vec<Vec<Fp8>>,
        wvs: Vec<Vec<Fp8>>,
        wgate: Vec<Fp8>,
        wup: Vec<Fp8>,
        wdown: Vec<Fp8>,
        silu: Vec<B>,
        r: Vec<B>,
    }

    let lws: Vec<LW> = crate::profile::timed("hst.harness_weights", || {
        (0..n_layers)
            .map(|li| LW {
                wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, li + h + 1)).collect(),
                wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, li + h + 2)).collect(),
                wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 3)).collect(),
                wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 4)).collect(),
                wgate: mk(dm * df, li + 5),
                wup: mk(dm * df, li + 6),
                wdown: mk(df * dm, li + 7),
                silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, li + 8),
                r: r.clone(),
            })
            .collect()
    });
    let layers: Vec<LayerWeights> = lws
        .iter()
        .map(|lw| LayerWeights {
            heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &lw.wqs[h], wo: &lw.wos[h] }).collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &lw.wks[g], wv: &lw.wvs[g] }).collect(),
            wgate: &lw.wgate,
            wup: &lw.wup,
            wdown: &lw.wdown,
            silu_table: &lw.silu,
            attn_r: &lw.r,
            mlp_rf: &lw.r,
            scales: crate::scale::WeightScales::NONE,
        })
        .collect();

    let w_unemb = crate::profile::timed("hst.harness_weights", || mk(dm * vocab, 9));
    let rope_cfg = RopeConfig::llama(n_s_vars, dims.n_dim_vars, 0);
    let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 7)).collect();

    resident_faithful_inference_forward(
        &x0, x0_frac, &layers, &w_unemb, &r, &rope_cfg, dims, &eq_f, &eq_g, b"resident-faithful-inference-prod",
    )
}

/// Constant-flow (`DEC-62` 0/0/0/0) GPU forward helpers active under `A8`, resident GPU,
/// and the dedicated `ZKML_FWD_HEDGE_CF` flag (`v4_route::flag_open_only`, default off).
#[cfg(feature = "cuda_kernels")]
fn w5_cf_gpu_on(timing: bool) -> bool {
    if timing || !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A8) {
        return false;
    }
    if !crate::sumcheck_ext::resident_enabled() || crate::gpu1to1::flags::gate_mode() {
        return false;
    }
    if !crate::gpu1to1::fwdmod::hedge_cf::fwd_hedge_cf_on() {
        return false;
    }
    crate::gpu1to1::fwd5::hiding_on() || !crate::gpu1to1::a8::frac_trace_on()
}

pub(crate) struct SecretVec<T>(pub(crate) Vec<T>);

impl<T> std::ops::Deref for SecretVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> std::ops::DerefMut for SecretVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T> Drop for SecretVec<T> {
    fn drop(&mut self) {
        crate::gpu_pipeline::wipe_slice(self.0.as_mut_slice());
        #[cfg(test)]
        SECRETVEC_READBACK.with(|c| {
            let n = std::mem::size_of_val(self.0.as_slice());
            // SAFETY: the vector holds `n` bytes of live memory.
            *c.borrow_mut() = Some(unsafe { std::slice::from_raw_parts(self.0.as_ptr() as *const u8, n) }.to_vec());
        });
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: the bytes of the last `SecretVec` after the scrub, before the free.
    pub(crate) static SECRETVEC_READBACK: std::cell::RefCell<Option<Vec<u8>>> =
        const { std::cell::RefCell::new(None) };
}

fn add_into(a: &mut [B], b: &[B]) {
    use rayon::prelude::*;
    a.par_iter_mut().zip(b.par_iter()).with_min_len(1 << 14).for_each(|(x, y)| *x += *y);
}

/// R5 guard: skipping host `num_int` D2H is valid only when every skipped head has a device form.
#[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
fn check_skip_num_int_has_device(skip_num_int: bool, any_missing_dev: bool) -> Result<(), &'static str> {
    if skip_num_int && any_missing_dev {
        return Err("mixed resident heads skipped u_int");
    }
    Ok(())
}
