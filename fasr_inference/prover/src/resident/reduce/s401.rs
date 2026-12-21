#[cfg(not(feature = "cuda_kernels"))]
use super::eval_claim;
use crate::goldilocks::ext_coords;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;
use std::cell::RefCell;

type E = crate::goldilocks::Ext;
type B = crate::goldilocks::Goldilocks;

/// A Secret scalar on the host: volatile-zeroed when it drops (every early return and unwind).
pub struct S401Secret(E);

impl S401Secret {
    /// Wrap a mask the caller has just derived (the caller's own copy must already be zeroed).
    pub fn new(e: E) -> Self {
        Self(e)
    }

    /// A copy for the one use; the holder keeps its own and zeroes it on drop.
    pub fn get(&self) -> E {
        self.0
    }
}

impl Drop for S401Secret {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid, aligned `E`; the volatile store keeps the zeroing.
        unsafe { std::ptr::write_volatile(&mut self.0, <E as ark_ff::Zero>::zero()) };
    }
}

/// Refusal: the folded vector has no device handle, so the mask cannot be added before the D2H.
pub const NAME_S401_NO_DEVICE: &str =
    "s401: folded claim vector has no device handle (the masked value must be formed on the device)";
/// Refusal: a masked split was asked for with the wrong number of head masks.
pub const NAME_S401_HEAD_MASKS: &str = "s401: head mask count differs from the head term count";
/// Refusal (P1-8): a masked split was asked for with `kappa == 0`, which would put the clear value on the wire.
pub const NAME_S401_KAPPA_ZERO: &str = "s401: kappa is zero: the masked split would reveal the clear value";

// ---------------------------------------------------------------------------
// The masked evaluation.
// ---------------------------------------------------------------------------

/// A `Class::Secret` device block that leaves through the scrubbing free on EVERY path (return,
/// `?` and unwind): the stream is drained, then `drop_synced(true)`. A plain `DevBuf` drop frees a
/// Secret block unscrubbed (P1-1).
#[cfg(feature = "cuda_kernels")]
struct ScrubOnDrop {
    buf: Option<crate::gpu1to1::ak3_mem::DevBuf<u64>>,
    s: crate::gpu1to1::ak3_mem::Stream,
}

#[cfg(feature = "cuda_kernels")]
impl ScrubOnDrop {
    fn new(buf: crate::gpu1to1::ak3_mem::DevBuf<u64>, s: crate::gpu1to1::ak3_mem::Stream) -> Self {
        Self { buf: Some(buf), s }
    }
    fn ptr(&self) -> *const u64 {
        self.buf.as_ref().map(|b| b.ptr()).unwrap_or(std::ptr::null())
    }
    fn ptr_mut(&mut self) -> *mut u64 {
        self.buf.as_mut().map(|b| b.ptr_mut()).unwrap_or(std::ptr::null_mut())
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for ScrubOnDrop {
    fn drop(&mut self) {
        let Some(b) = self.buf.take() else { return };
        let _ = self.s.sync("s401 scrub");
        #[cfg(feature = "c2p_test_seed")]
        if SKIP_SCRUB_MUTANT.load(std::sync::atomic::Ordering::Relaxed) {
            drop(b);
            return;
        }
        b.drop_synced(true);
    }
}

/// Test-only mutant (feature `c2p_test_seed`, never in a row of record): the Secret blocks of
/// [`masked_eval_claim`] leave through the plain (unscrubbed) free. The scrub-count test must fail on it.
#[cfg(feature = "c2p_test_seed")]
static SKIP_SCRUB_MUTANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arm or clear the skip-scrub mutant (test feature only).
#[cfg(feature = "c2p_test_seed")]
pub fn set_skip_scrub_mutant(on: bool) {
    SKIP_SCRUB_MUTANT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `B(point) + kappa * mask`, formed on the device; only the masked scalar is downloaded.
///
/// With no CUDA the sum is formed on the host (no device, no D2H, no Secret class to protect).
#[cfg(feature = "cuda_kernels")]
pub fn masked_eval_claim(
    p: &mut GpuPipeline,
    m: &DeviceResident<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    point: &[E],
    mask: &E,
    kappa: E,
) -> Result<E, String> {
    use crate::goldilocks::EXT_DEGREE as W;
    use crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d;
    use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
    use crate::gpu_ntt::{ext_u64s, GpuMatrix};

    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    assert_eq!(m.len(), rows * cols, "masked_eval_claim shape");
    assert_eq!(point.len(), n_row_vars + n_col_vars, "masked_eval_claim point arity");
    let (p_c, p_r) = point.split_at(n_col_vars);
    let eq_r = super::eq_weights_ext(p_r);
    let folded = p.restrict_dev(m, &eq_r, rows, cols, true);
    let fh = folded.device_handle().ok_or_else(|| NAME_S401_NO_DEVICE.to_string())?;
    let dev = |e: crate::gpu1to1::ak3_mem::DevErr| format!("s401: {e:?}");

    let s = Stream::compute();
    s.wait_main().map_err(dev)?;
    let mut aug = ScrubOnDrop::new(DevBuf::<u64>::uninit_on((cols + 1) * W, Class::Secret, s).map_err(dev)?, s);
    let mut mw = ext_u64s(mask);
    let mdev = DevBuf::<u64>::upload_on(&mw, Class::Secret, s).map(|b| ScrubOnDrop::new(b, s));
    for w in mw.iter_mut() {
        // SAFETY: `w` is a valid `&mut u64`; the staged mask words are secret.
        unsafe { std::ptr::write_volatile(w, 0) };
    }
    let mdev = mdev.map_err(dev)?;
    // SAFETY: `aug` holds (cols + 1) * W words, `fh` holds cols * W, `mdev` holds W; all on `s`.
    let (rc1, rc2) = unsafe {
        let rc1 = zkml_1to1_a1b_d2d(aug.ptr_mut(), fh.dev_ptr(), cols * W, s.raw());
        let rc2 = zkml_1to1_a1b_d2d(aug.ptr_mut().add(cols * W), mdev.ptr(), W, s.raw());
        (rc1, rc2)
    };
    s.sync("s401 aug").map_err(dev)?;
    if rc1 != 0 || rc2 != 0 {
        return Err(format!("s401: d2d rc {rc1}/{rc2}"));
    }
    // The eq side is PUBLIC (a function of the claim point and kappa only).
    let mut eq = super::eq_weights_ext(p_c);
    eq.push(kappa);
    let eq_words: Vec<u64> = eq.iter().flat_map(ext_u64s).collect();
    let eq_dev = GpuMatrix::register(&eq_words).ok_or_else(|| "s401: eq register failed".to_string())?;
    // A view of the Secret block: `aug` owns and frees (scrubbed); the view must not free it.
    let aug_view = GpuMatrix::from_device(aug.ptr() as usize, (cols + 1) * W);
    // Same kernel as `GpuPipeline::product_sum`, so the census key is the declared `res.product_sum`.
    let mut dp = crate::gpu_dispatch::Probe::new("res.product_sum");
    let out = dp.attempt(crate::gpu_ntt::product_sum_ext_gpu(&aug_view, &eq_dev, cols + 1));
    std::mem::forget(aug_view);
    // `aug` (folded secret + mask) and `mdev` (the mask) leave through the scrubbing free (P1-1).
    drop(aug);
    drop(mdev);
    out.ok_or_else(|| "s401: product_sum kernel failed".to_string())
}

/// Host form (no device): `B(point) + kappa * mask`.
#[cfg(not(feature = "cuda_kernels"))]
pub fn masked_eval_claim(
    p: &mut GpuPipeline,
    m: &DeviceResident<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    point: &[E],
    mask: &E,
    kappa: E,
) -> Result<E, String> {
    Ok(eval_claim(p, m, n_row_vars, n_col_vars, point) + kappa * *mask)
}

/// [`super::split_sum_claim`] with a masked `B` value: `b_hat = B(rho) + kappa * mask` is absorbed and
/// emitted; the `A` claim is `sum - b_hat`. The absorb position and count equal `split_sum_claim`.
#[allow(clippy::too_many_arguments)]
pub fn split_sum_claim_masked(
    p: &mut GpuPipeline,
    b_buf: &DeviceResident<B>,
    n_row_vars: usize,
    n_col_vars: usize,
    sum_claim: &EvalClaim<E>,
    kappa: E,
    mask: &S401Secret,
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, EvalClaim<E>), String> {
    if kappa == <E as ark_ff::Zero>::zero() {
        return Err(NAME_S401_KAPPA_ZERO.to_string());
    }
    let b_hat =
        masked_eval_claim(p, b_buf, n_row_vars, n_col_vars, &sum_claim.point, &mask.get(), kappa)?;
    t.absorb_field_elements(&ext_coords(&b_hat));
    Ok((
        EvalClaim { point: sum_claim.point.clone(), value: sum_claim.value - b_hat },
        EvalClaim { point: sum_claim.point.clone(), value: b_hat },
    ))
}

/// `(a_claim, attn_claim)` and `(head_claims, head_ats)` of the attention head sum at `0xF6`:
/// `head_ats[h] = Attn_h(rho) + kappa * masks[h]`, `attn_at = sum_h head_ats[h]`, `a = sum_claim - attn_at`.
/// Absorbs `attn_at` first and then `head_ats` (the order of `split_sum_claim` then `split_sum_n`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn split_attn_masked(
    p: &mut GpuPipeline,
    terms: &[&DeviceResident<B>],
    n_row_vars: usize,
    n_col_vars: usize,
    sum_claim: &EvalClaim<E>,
    kappa: E,
    masks: &[S401Secret],
    t: &mut Transcript,
) -> Result<((EvalClaim<E>, EvalClaim<E>), (Vec<EvalClaim<E>>, Vec<E>)), String> {
    if kappa == <E as ark_ff::Zero>::zero() {
        return Err(NAME_S401_KAPPA_ZERO.to_string());
    }
    if masks.len() != terms.len() {
        return Err(NAME_S401_HEAD_MASKS.to_string());
    }
    let mut ats = Vec::with_capacity(terms.len());
    for (b, m) in terms.iter().zip(masks) {
        ats.push(masked_eval_claim(p, b, n_row_vars, n_col_vars, &sum_claim.point, &m.get(), kappa)?);
    }
    let attn_at = ats.iter().fold(<E as ark_ff::Zero>::zero(), |a, &v| a + v);
    t.absorb_field_elements(&ext_coords(&attn_at));
    t.absorb_ext_slice(&ats);
    let at = |v: E| EvalClaim { point: sum_claim.point.clone(), value: v };
    let heads = ats.iter().map(|&v| at(v)).collect();
    Ok(((at(sum_claim.value - attn_at), at(attn_at)), (heads, ats)))
}

// ---------------------------------------------------------------------------
// The per-layer context: masks and kappas installed by the 0xF6 compose path, taken ONCE by the hooks.
// ---------------------------------------------------------------------------

/// Site A inputs: RLD23 `kappa` and `m_{X3,mc}`.
pub struct X3Ctx {
    pub kappa: E,
    pub mask: S401Secret,
}

/// Sites B and C inputs: the X2 cast `kappa` and the 32 `m_{X2,h}`.
pub struct X2Ctx {
    pub kappa: E,
    pub masks: Vec<S401Secret>,
}

thread_local! {
    static X3: RefCell<Option<X3Ctx>> = const { RefCell::new(None) };
    static X2: RefCell<Option<X2Ctx>> = const { RefCell::new(None) };
}

/// Install the site A context of the layer about to be proved (replaces and scrubs any older one).
pub fn install_x3(c: X3Ctx) {
    X3.with(|s| *s.borrow_mut() = Some(c));
}

/// Install the site B/C context of the layer about to be proved.
pub fn install_x2(c: X2Ctx) {
    X2.with(|s| *s.borrow_mut() = Some(c));
}

/// Take the site A context (read once: a second call returns `None`).
pub fn take_x3() -> Option<X3Ctx> {
    X3.with(|s| s.borrow_mut().take())
}

/// Take the site B/C context (read once).
pub fn take_x2() -> Option<X2Ctx> {
    X2.with(|s| s.borrow_mut().take())
}

/// Refusal (P1-5): a split context is still installed after its layer, so one mask would serve 2 proofs.
pub const NAME_S401_LEFTOVER: &str = "s401: a split context is left installed after its layer";

fn clear_ctx() {
    // Dropping the `S401Secret`s zeroes them (volatile).
    X3.with(|s| *s.borrow_mut() = None);
    X2.with(|s| *s.borrow_mut() = None);
}

/// RAII scope of the prover contexts (P1-5): `enter` drops a context an aborted proof left behind and `Drop`
/// (every return and unwind) drops any context still installed.
pub struct ProveScope(());

impl ProveScope {
    pub fn enter() -> Self {
        clear_ctx();
        Self(())
    }
}

impl Drop for ProveScope {
    fn drop(&mut self) {
        clear_ctx();
    }
}

/// After each layer: `pending() == (false, false)`, else [`NAME_S401_LEFTOVER`] (the context is dropped).
pub fn check_none_pending(layer: usize) -> Result<(), String> {
    let p = pending();
    if p == (false, false) {
        return Ok(());
    }
    clear_ctx();
    Err(format!("{NAME_S401_LEFTOVER}: layer {layer}, x3 {}, x2 {}", p.0, p.1))
}

/// Refusal (P0-2): exact `0xF6` site A has no installed context, so the split would go on the wire clear.
pub const NAME_S401_NO_X3_CTX: &str =
    "s401: exact 0xF6 site A (m_at) has no X3 context: the clear split is refused";
/// Refusal (P0-2): exact `0xF6` sites B and C have no installed context, so 32 `Attn_h(rho)` would go on the wire clear.
pub const NAME_S401_NO_X2_CTX: &str =
    "s401: exact 0xF6 sites B and C (attn_at, head_ats) have no X2 context: the clear split is refused";

/// The one fail-closed rule of the split sites (P0-2): a missing context is the clear split at every
/// statement byte but exact `0xF6`, where it is a named refusal. `site` is the refusal name.
pub fn ctx_or_refuse<T>(ctx: Option<T>, stmt: u8, site: &'static str) -> Result<Option<T>, String> {
    match ctx {
        Some(c) => Ok(Some(c)),
        None if zkml_verifier::fasr_next::is_v6zk(stmt) => Err(site.to_string()),
        None => Ok(None),
    }
}

/// [`take_x3`] under the fail-closed rule at the thread's active statement byte.
pub fn take_x3_checked() -> Result<Option<X3Ctx>, String> {
    ctx_or_refuse(take_x3(), zkml_reduction::skel::mask_slot::active_oend_stmt_byte(), NAME_S401_NO_X3_CTX)
}

/// [`take_x2`] under the fail-closed rule at the thread's active statement byte.
pub fn take_x2_checked() -> Result<Option<X2Ctx>, String> {
    ctx_or_refuse(take_x2(), zkml_reduction::skel::mask_slot::active_oend_stmt_byte(), NAME_S401_NO_X2_CTX)
}

/// Whether a context is installed (the layer driver asserts this is `false` after a layer: no leftover).
pub fn pending() -> (bool, bool) {
    (X3.with(|s| s.borrow().is_some()), X2.with(|s| s.borrow().is_some()))
}

// ---------------------------------------------------------------------------
// Mask sampling (host seed-ledger form; Secret-class note in the module doc).
// ---------------------------------------------------------------------------

/// `m_{X3,mc}` of `layer`: the layer R-S group `q_s401_mat_rs_at(stmt, layer)` of space `layer_space(layer)` (oracle 1).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn sample_x3_mask(seed: &crate::c2p_gpu::GpuSeed, layer: u32) -> Result<S401Secret, String> {
    use zkml_reduction::fasr_next::t39b_plan::q_s401_mat_rs_at;
    use zkml_reduction::skel::mask_slot::{active_oend_stmt_byte, layer_space};
    let mut words = Vec::new();
    let q = q_s401_mat_rs_at(active_oend_stmt_byte(), layer as usize);
    let m = super::home_scalar_from(seed, layer_space(layer), q, &mut words)?;
    Ok(S401Secret::new(m))
}

/// `m_{X2,h}` for `h = 0..heads` of `layer`: O_end space 0, `q = 32 * layer + h` ("splits" band).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn sample_x2_masks(
    seed: &crate::c2p_gpu::GpuSeed,
    layer: u32,
    heads: u32,
) -> Result<Vec<S401Secret>, String> {
    use zkml_reduction::skel::mask_slot::q_splits_head_at;
    (0..heads)
        .map(|h| {
            let q = q_splits_head_at(layer as u64, h as u64) as u32;
            let mut words = Vec::new();
            super::home_scalar_from(seed, 0, q, &mut words).map(S401Secret::new)
        })
        .collect()
}
