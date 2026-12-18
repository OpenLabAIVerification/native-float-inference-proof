use crate::goldilocks::Goldilocks;
use crate::matmul::{matmul_field, Matrix};
use crate::sumcheck_ext::{prove_ext, restrict_base_by_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{PrimeField, Zero};

type B = Goldilocks; // base-field weight/operand limbs
type E = crate::goldilocks::Ext; // GF(p²) extension operands + challenges

/// Bytes a base-field element occupies on the device (one canonical u64 limb).
pub const BASE_ELEM_BYTES: usize = 8;
/// Bytes a GF(p²) element occupies on the device (interleaved c0,c1 = 2 u64).
pub const EXT_ELEM_BYTES: usize = 8 * crate::goldilocks::EXT_DEGREE;

/// Where a buffer currently physically lives. On the CPU reference everything is
/// host memory, but we track this so the ledger accounting matches what the real
/// device path would do (an op on a `Device`-resident buffer moves nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    Host,
    Device,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferLedger {
    pub h2d_bytes: usize,
    pub d2h_bytes: usize,
    pub h2d_calls: usize,
    pub d2h_calls: usize,
}

impl TransferLedger {
    #[inline]
    fn record_h2d(&mut self, bytes: usize) {
        self.h2d_bytes += bytes;
        self.h2d_calls += 1;
    }
    #[inline]
    fn record_d2h(&mut self, bytes: usize) {
        self.d2h_bytes += bytes;
        self.d2h_calls += 1;
    }
    /// Total bytes crossing the PCIe bus either direction: the headline number.
    pub fn total_bytes(&self) -> usize {
        self.h2d_bytes + self.d2h_bytes
    }
}

enum Backing<T> {
    Host(Vec<T>),
    #[cfg(feature = "cuda_kernels")]
    Device {
        /// Device-resident buffer; `Arc` so clones share and `Drop` frees once.
        #[allow(dead_code)]
        handle: std::sync::Arc<crate::gpu_ntt::GpuMatrix>,
        /// Host mirror retained for the CPU oracle + bit-exact gate (Stage 0-2).
        mirror: Vec<T>,
    },
}

impl<T: Clone> Clone for Backing<T> {
    fn clone(&self) -> Self {
        match self {
            Backing::Host(v) => Backing::Host(v.clone()),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { handle, mirror } => {
                Backing::Device { handle: handle.clone(), mirror: mirror.clone() }
            }
        }
    }
}

impl<T> std::fmt::Debug for Backing<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backing::Host(v) => f.debug_struct("Host").field("len", &v.len()).finish(),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { mirror, .. } => {
                f.debug_struct("Device").field("len", &mirror.len()).finish_non_exhaustive()
            }
        }
    }
}

impl<T> Backing<T> {

    #[inline]
    fn mirror_unchecked(&self) -> &[T] {
        match self {
            Backing::Host(v) => v,
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { mirror, .. } => mirror,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Backing::Host(v) => v.len(),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { handle, mirror } => {
                if !mirror.is_empty() {
                    mirror.len()
                } else {
                    let per = (std::mem::size_of::<T>() / std::mem::size_of::<u64>()).max(1);
                    handle.len_u64() / per
                }
            }
        }
    }
    /// Whether the buffer physically lives on the device.
    #[inline]
    fn on_device(&self) -> bool {
        match self {
            Backing::Host(_) => false,
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { .. } => true,
        }
    }
    /// The resident device handle, if this buffer physically lives on the GPU
    /// (Stage-3: lets an op restrict/reduce the operand IN PLACE instead of the
    /// mirror). `None` for a host-backed buffer, so the caller uses the mirror.
    #[cfg(feature = "cuda_kernels")]
    #[inline]
    fn device_handle(&self) -> Option<std::sync::Arc<crate::gpu_ntt::GpuMatrix>> {
        match self {
            Backing::Host(_) => None,
            Backing::Device { handle, .. } => Some(handle.clone()),
        }
    }
}

#[cfg(not(feature = "cuda_kernels"))]
#[inline]
fn back_base(host: &[B], scrub: bool) -> Backing<B> {
    back_base_owned(crate::backend::par_to_vec(host), scrub)
}

#[cfg(feature = "cuda_kernels")]
fn back_base(host: &[B], scrub: bool) -> Backing<B> {
    back_base_owned(crate::backend::par_to_vec(host), scrub)
}

/// Convert a base-field slice to canonical u64 words in-place into `dst`.
#[cfg(feature = "cuda_kernels")]
fn conv_to_u64_into(src: &[B], dst: &mut [u64]) {
    use rayon::prelude::*;
    assert_eq!(src.len(), dst.len(), "conv_to_u64_into: length mismatch");
    if src.len() >= crate::backend::conv_par_from() {
        dst.par_iter_mut()
            .zip(src.par_iter())
            .for_each(|(d, &e)| *d = crate::gpu_ref_models::to_u64(e));
    } else {
        for (d, &e) in dst.iter_mut().zip(src.iter()) {
            *d = crate::gpu_ref_models::to_u64(e);
        }
    }
}

/// Convert a base-field slice to canonical u64 words into uninitialized `dst`.
#[cfg(feature = "cuda_kernels")]
fn conv_to_u64_into_uninit(src: &[B], dst: &mut [std::mem::MaybeUninit<u64>]) {
    use rayon::prelude::*;
    assert_eq!(src.len(), dst.len(), "conv_to_u64_into_uninit: length mismatch");
    if src.len() >= crate::backend::conv_par_from() {
        dst.par_iter_mut()
            .zip(src.par_iter())
            .for_each(|(d, &e)| {
                d.write(crate::gpu_ref_models::to_u64(e));
            });
    } else {
        for (d, &e) in dst.iter_mut().zip(src.iter()) {
            d.write(crate::gpu_ref_models::to_u64(e));
        }
    }
}

#[cfg(not(feature = "cuda_kernels"))]
#[inline]
fn back_base_owned(host: Vec<B>, _scrub: bool) -> Backing<B> {
    Backing::Host(host)
}

#[cfg(feature = "cuda_kernels")]
fn back_base_owned(host: Vec<B>, scrub: bool) -> Backing<B> {

    if host.len() >= (1 << 16) {
        if let Ok(m) = crate::gpu1to1::k2::xfer::adopt(&host) {
            return Backing::Device { handle: std::sync::Arc::new(m), mirror: host };
        }
    }

    const TL_CAP_WORDS: usize = 1 << 24;
    thread_local! {
        static UPLOAD_BUS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    struct BusGuard<'a> {
        buf: std::cell::RefMut<'a, Vec<u64>>,
        scrub: bool,
        cap: usize,
    }
    impl Drop for BusGuard<'_> {
        fn drop(&mut self) {
            if self.scrub {
                scrub_plain(&mut self.buf);
            }
            if self.buf.capacity() > self.cap {
                self.buf.clear();
                self.buf.shrink_to_fit();
            } else {
                self.buf.clear();
            }
        }
    }
    let m = UPLOAD_BUS.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            let n = host.len();
            if buf.capacity() < n {
                buf.reserve_exact(n);
            }
            conv_to_u64_into_uninit(&host, &mut buf.spare_capacity_mut()[..n]);
            // SAFETY: every element in `0..n` was just initialized by `conv_to_u64_into_uninit`.
            unsafe { buf.set_len(n); }
            let g = BusGuard { buf, scrub, cap: TL_CAP_WORDS };
            crate::gpu_ntt::GpuMatrix::register(&g.buf)
        } else {
            let mut u = crate::backend::conv_to_u64(&host);
            let m = crate::gpu_ntt::GpuMatrix::register(&u);
            if scrub {
                scrub_plain(&mut u);
            }
            m
        }
    });
    match m {
        Some(m) => Backing::Device { handle: std::sync::Arc::new(m), mirror: host },
        None => Backing::Host(host),
    }
}

/// The u64 bus download as field elements; open: [`crate::backend::conv_from_u64`]
/// at `par_from`. Under a hiding profile no plain u64 copy reaches the allocator.
#[cfg_attr(not(any(test, feature = "cuda_kernels")), allow(dead_code))]
fn d2h_convert(u: Vec<u64>, hiding: bool, par_from: usize) -> Vec<B> {
    if hiding {
        crate::backend::conv_from_u64_no_copy(u)
    } else {
        crate::backend::conv_from_u64_at(u, par_from)
    }
}

/// Host values of a resident buffer for 1 reader: the mirror, or a download
/// that is zeroed when the view drops (on every path, unwinding too).
pub enum HostView<'a> {
    Borrowed(&'a [B]),
    Owned(Vec<B>),
}

impl std::ops::Deref for HostView<'_> {
    type Target = [B];
    fn deref(&self) -> &[B] {
        match self {
            HostView::Borrowed(s) => s,
            HostView::Owned(v) => v,
        }
    }
}

impl Drop for HostView<'_> {
    fn drop(&mut self) {
        if let HostView::Owned(v) = self {
            zkml_reduction::wipe::scrub_vec(v);
            #[cfg(test)]
            HOST_VIEW_DROP_READBACK.with(|c| *c.borrow_mut() = Some(zkml_reduction::wipe::is_zero(v)));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: whether an owned [`HostView`] read zero after its drop scrub.
    pub(crate) static HOST_VIEW_DROP_READBACK: std::cell::RefCell<Option<bool>> =
        const { std::cell::RefCell::new(None) };
    /// Test hook: whether a non-empty [`MaterializedSecret`] read zero after its drop scrub.
    pub(crate) static MATERIALIZED_SECRET_DROP_READBACK: std::cell::RefCell<Option<bool>> =
        const { std::cell::RefCell::new(None) };
    /// Test-only mutant: skip the scrub in `MaterializedSecret::drop` for the failing control.
    static SKIP_MATERIALIZED_SECRET_SCRUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test hook: whether a non-empty [`MaterializedExtSecret`] read zero after its drop scrub.
    pub(crate) static MATERIALIZED_EXT_SECRET_DROP_READBACK: std::cell::RefCell<Option<bool>> =
        const { std::cell::RefCell::new(None) };
    /// Test-only mutant: skip the scrub in `MaterializedExtSecret::drop` for the failing control.
    static SKIP_MATERIALIZED_EXT_SECRET_SCRUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Host values materialized from a resident base buffer under hiding or from a
/// `Class::Secret` handle: zeroes its full backing allocation on every drop
/// (normal return and panic unwind, CC-43 interim).
#[derive(Default, Debug)]
pub struct MaterializedSecret {
    data: Vec<B>,
}

impl MaterializedSecret {
    pub fn empty() -> Self {
        Self { data: Vec::new() }
    }

    pub(crate) fn from_vec(data: Vec<B>) -> Self {
        Self { data }
    }

    /// Move the backing buffer directly into a `SecretVec<B>` (still zeroed on drop).
    pub fn into_secret_vec(mut self) -> zkml_reduction::wipe::SecretVec<B> {
        zkml_reduction::wipe::SecretVec::new(std::mem::take(&mut self.data))
    }

    /// Move the backing buffer directly into another zero-on-drop owner (`HostView::Owned`).
    pub(crate) fn into_vec_for_scrubbed_owner(mut self) -> Vec<B> {
        std::mem::take(&mut self.data)
    }

    /// Move public-by-statement output values (such as final model logits) out of the wrapper.
    pub(crate) fn into_public_vec(mut self) -> Vec<B> {
        std::mem::take(&mut self.data)
    }
}

impl std::ops::Deref for MaterializedSecret {
    type Target = [B];
    fn deref(&self) -> &[B] {
        &self.data
    }
}

impl std::ops::DerefMut for MaterializedSecret {
    fn deref_mut(&mut self) -> &mut [B] {
        &mut self.data
    }
}

impl Drop for MaterializedSecret {
    fn drop(&mut self) {
        if self.data.capacity() == 0 {
            return;
        }
        #[cfg(test)]
        let skip = SKIP_MATERIALIZED_SECRET_SCRUB.with(|c| c.get());
        #[cfg(not(test))]
        let skip = false;
        if !skip {
            zkml_reduction::wipe::scrub_vec(&mut self.data);
        }
        #[cfg(test)]
        MATERIALIZED_SECRET_DROP_READBACK.with(|c| {
            *c.borrow_mut() = Some(zkml_reduction::wipe::is_zero(&self.data));
        });
    }
}

/// Host values materialized from a resident extension-field buffer under hiding
/// or from a `Class::Secret` handle: zeroes its full backing allocation on every
/// drop (normal return and panic unwind, CC-43 ext twin).
#[derive(Default, Debug)]
pub struct MaterializedExtSecret {
    data: Vec<E>,
}

impl MaterializedExtSecret {
    pub fn empty() -> Self {
        Self { data: Vec::new() }
    }

    pub(crate) fn from_vec(data: Vec<E>) -> Self {
        Self { data }
    }

    /// Move the backing buffer directly into a `SecretVec<E>` (still zeroed on drop).
    pub fn into_secret_vec(mut self) -> zkml_reduction::wipe::SecretVec<E> {
        zkml_reduction::wipe::SecretVec::new(std::mem::take(&mut self.data))
    }
}

impl std::ops::Deref for MaterializedExtSecret {
    type Target = [E];
    fn deref(&self) -> &[E] {
        &self.data
    }
}

impl std::ops::DerefMut for MaterializedExtSecret {
    fn deref_mut(&mut self) -> &mut [E] {
        &mut self.data
    }
}

impl Drop for MaterializedExtSecret {
    fn drop(&mut self) {
        if self.data.capacity() == 0 {
            return;
        }
        #[cfg(test)]
        let skip = SKIP_MATERIALIZED_EXT_SECRET_SCRUB.with(|c| c.get());
        #[cfg(not(test))]
        let skip = false;
        if !skip {
            zkml_reduction::wipe::scrub_vec(&mut self.data);
        }
        #[cfg(test)]
        MATERIALIZED_EXT_SECRET_DROP_READBACK.with(|c| {
            *c.borrow_mut() = Some(zkml_reduction::wipe::is_zero(&self.data));
        });
    }
}

/// Place an EXTENSION operand resident. Default build: the host mirror (oracle).
/// Under `cuda_kernels` (Stage 3): a real device allocation of the `2·n`
/// interleaved-u64 buffer (falling back to the mirror if the register fails),
/// keeping the mirror as the oracle. This makes an uploaded ext operand
/// device-resident so a resident sum-check consumes it in place.
#[cfg(not(feature = "cuda_kernels"))]
#[inline]
fn back_ext(host: &[E]) -> Backing<E> {
    Backing::Host(host.to_vec())
}

#[cfg(feature = "cuda_kernels")]
fn back_ext(host: &[E]) -> Backing<E> {
    // ZKML-DISPATCH-UNREGISTERED: `register_ext` is a cudaMalloc + H2D, not a kernel
    // launch: it SUCCEEDS under the very arch mismatch that makes every launch fail,
    // so counting it would blunt the one distinction the census exists to draw. It is
    // billed to the TRANSFER LEDGER and to the `res.upload_ext` BUS leaf instead.
    match crate::gpu_ntt::register_ext(host) {
        Some(m) => Backing::Device { handle: std::sync::Arc::new(m), mirror: crate::backend::conv_to_vec(host) },
        None => Backing::Host(host.to_vec()),
    }
}

/// A handle to a buffer that lives on the device across ops. Backed by
/// [`Backing`]: a CPU mirror (default / oracle) or a real device allocation
/// (`cuda_kernels`). A handle is created by an upload or produced by an op; it is
/// consumed by reference so a resident operand can feed several downstream ops
/// without ever leaving the device (the whole point).
#[derive(Clone, Debug)]
pub struct DeviceResident<T> {
    backing: Backing<T>,
    residency: Residency,
    /// Monotonic id within a pipeline (debug aid; mirrors a device-ptr identity).
    id: u64,

    absent: bool,
}

static SCRUB_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SCRUB_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Test hook: bytes scrubbed by `scrub_plain` calls made on this thread.
    pub(crate) static SCRUB_BYTES_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn add_scrub_bytes_tl(n: u64) {
    SCRUB_BYTES_TL.with(|c| c.set(c.get() + n));
}

#[cfg(test)]
#[derive(Copy, Clone)]
pub(crate) struct ScrubAcc<'a>(Option<&'a std::sync::atomic::AtomicU64>);

#[cfg(not(test))]
#[derive(Copy, Clone)]
pub(crate) struct ScrubAcc<'a>(std::marker::PhantomData<&'a ()>);

impl<'a> ScrubAcc<'a> {
    #[inline]
    pub(crate) fn none() -> Self {
        #[cfg(test)]
        {
            Self(None)
        }
        #[cfg(not(test))]
        {
            Self(std::marker::PhantomData)
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn some(a: &'a std::sync::atomic::AtomicU64) -> Self {
        Self(Some(a))
    }
}

pub fn scrub_stats() -> (f64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SCRUB_NS.load(Relaxed) as f64 * 1e-9, SCRUB_BYTES.load(Relaxed))
}

/// Zero a byte slice with a compiler-barrier wipe that cannot be elided.
#[inline]
fn zero_bytes_barrier(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn explicit_bzero(s: *mut core::ffi::c_void, n: usize);
        }
        // SAFETY: `buf` is a valid exclusive mutable byte slice of length `buf.len()`.
        unsafe { explicit_bzero(buf.as_mut_ptr() as *mut core::ffi::c_void, buf.len()) };
    }
    #[cfg(not(target_os = "linux"))]
    {
        let n = buf.len();
        let p = buf.as_mut_ptr();
        let head = p.align_offset(8).min(n);
        let words = (n - head) / 8;
        unsafe {
            for i in 0..head {
                std::ptr::write_volatile(p.add(i), 0);
            }
            let w = p.add(head) as *mut u64;
            for i in 0..words {
                std::ptr::write_volatile(w.add(i), 0);
            }
            for i in head + 8 * words..n {
                std::ptr::write_volatile(p.add(i), 0);
            }
        }
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Zero a host buffer of plain words, attributing test byte counts to `acc`.
pub(crate) fn scrub_plain_on<T: Copy>(v: &mut [T], acc: ScrubAcc<'_>) {
    use rayon::prelude::*;
    use std::sync::atomic::Ordering::Relaxed;
    const CH: usize = 512 << 10;
    const PAR_MIN: usize = 2 << 20;
    let t0 = std::time::Instant::now();
    // SAFETY: `T` is plain data here (field words, ints, bool structs): the
    // all-zero pattern is valid and the buffer is not read again as a `T`.
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) };
    SCRUB_BYTES.fetch_add(b.len() as u64, Relaxed);
    #[cfg(test)]
    match acc.0 {
        Some(a) => {
            a.fetch_add(b.len() as u64, Relaxed);
        }
        None => SCRUB_BYTES_TL.with(|c| c.set(c.get() + b.len() as u64)),
    }
    #[cfg(not(test))]
    let _ = acc;
    if !std::thread::panicking() && b.len() >= PAR_MIN {
        b.par_chunks_mut(CH).for_each(zero_bytes_barrier);
    } else {
        zero_bytes_barrier(b);
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    SCRUB_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
}

/// Zero a host buffer of plain words with stores the compiler keeps.
pub(crate) fn scrub_plain<T: Copy>(v: &mut [T]) {
    scrub_plain_on(v, ScrubAcc::none());
}

/// [`scrub_plain`] on 1 thread: no pool, no counters. For `Drop` impls, where an unwind must not
/// fan out to the rayon pool.
pub(crate) fn scrub_plain_serial<T: Copy>(v: &mut [T]) {
    // SAFETY: `T` is plain data here (field words, ints): the all-zero pattern is valid and the
    // buffer is not read again as a `T`.
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) };
    zero_bytes_barrier(b);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl<T: Copy> DeviceResident<T> {
    /// Zero the host mirror (R-SC3) with explicit test byte-count sink.
    pub(crate) fn scrub_host_on(&mut self, acc: ScrubAcc<'_>) {
        match &mut self.backing {
            Backing::Host(v) => scrub_plain_on(v, acc),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { mirror, .. } => scrub_plain_on(mirror, acc),
        }
    }

    /// Zero the host mirror (R-SC3); the device block is not touched here.
    pub(crate) fn scrub_host(&mut self) {
        self.scrub_host_on(ScrubAcc::none());
    }
}

impl<T> DeviceResident<T> {
    /// Free the device copy and keep the host mirror (a memory release; ops
    /// then take their host arm until [`GpuPipeline::restore_device`]).
    #[cfg(feature = "cuda_kernels")]
    pub fn release_device(&mut self) {
        let b = std::mem::replace(&mut self.backing, Backing::Host(Vec::new()));
        self.backing = match b {
            Backing::Device { mirror, .. } => Backing::Host(mirror),
            h => h,
        };
    }

    pub fn len(&self) -> usize {
        self.backing.len()
    }
    pub fn is_empty(&self) -> bool {
        self.backing.len() == 0
    }
    pub fn residency(&self) -> Residency {
        self.residency
    }
    pub fn id(&self) -> u64 {
        self.id
    }
    /// Whether this buffer is backed by a real device allocation (true only under
    /// `cuda_kernels` once uploaded to the GPU; always false on the laptop build).
    pub fn on_device(&self) -> bool {
        self.backing.on_device()
    }
    /// Reference view of the CPU-mirror contents (the oracle view; test/debug and
    /// the pre-device-migration op math read through here).
    ///
    /// PANICS on a lazy-mode buffer whose mirror is nominally absent (see
    /// [`DeviceResident::absent`]): on hardware that read would return an EMPTY
    /// slice and silently prove the wrong statement. Route it through
    /// [`GpuPipeline::materialize`] (or hydrate the buffer first) instead.
    #[track_caller]
    pub fn host_view(&self) -> &[T] {
        // The CALLER's file:line, in the message body and not only in the panic
        // header: a `catch_unwind` gate (there are several: the T14 probe, the
        // tamper harnesses) keeps the string and discards the header, and the
        // string alone said "id 15", which names nothing a reader can go and fix.
        assert!(
            !self.absent,
            "host_view at {} on a LAZY buffer with no host mirror (id {}): on the GPU this \
             read returns nothing. Use GpuPipeline::materialize / hydrate first.",
            std::panic::Location::caller(),
            self.id
        );
        self.backing.mirror_unchecked()
    }

    /// Whether this buffer's host mirror is nominally absent (lazy mode).
    pub fn is_absent(&self) -> bool {
        self.absent
    }

    /// Scrub (Secret) and free the device block now, for every holder of the
    /// handle (MEM-P). Later device reads of it panic. Bytes freed.
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn release_shared(&self) -> usize {
        match &self.backing {
            Backing::Device { handle, .. } => handle.release_now(),
            Backing::Host(_) => 0,
        }
    }

    /// The device handle when this buffer lives on the GPU (1:1 port).
    #[cfg(feature = "cuda_kernels")]
    pub fn device_handle(&self) -> Option<std::sync::Arc<crate::gpu_ntt::GpuMatrix>> {
        self.backing.device_handle()
    }
}

/// The mask a head loop shares: its address and length, and the device copy.
#[cfg(feature = "cuda_kernels")]
struct MaskScope {
    ptr: usize,
    len: usize,
    dev: Option<crate::gpu_ntt::GpuMatrix>,
    depth: usize,
}

impl<T> DeviceResident<T> {
    /// Mark a device buffer secret: its device block and host mirror are zeroed
    /// when the last handle drops, on every path. Call before the first clone.
    /// False when the buffer is host-only or the handle is already shared.
    #[allow(unused_mut)]
    pub fn mark_secret(&mut self) -> bool {
        #[cfg(feature = "cuda_kernels")]
        if let Backing::Device { handle, .. } = &mut self.backing {
            if let Some(g) = std::sync::Arc::get_mut(handle) {
                g.set_secret();
                return true;
            }
        }
        false
    }

    /// Whether this resident buffer's device handle is marked `Class::Secret`.
    pub fn is_secret(&self) -> bool {
        #[cfg(feature = "cuda_kernels")]
        if let Backing::Device { handle, .. } = &self.backing {
            return handle.is_secret();
        }
        false
    }
}

/// Zero a slice with compiler-barrier stores so the stores survive the free after them.
pub(crate) fn wipe_slice<T>(s: &mut [T]) {
    let n = std::mem::size_of_val(s);
    if n == 0 {
        return;
    }
    // SAFETY: every store is inside the slice's `n` bytes; element types are plain words.
    let b = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, n) };
    if !std::thread::panicking() && n >= (2 << 20) {
        use rayon::prelude::*;
        b.par_chunks_mut(4 << 20).for_each(zero_bytes_barrier);
    } else {
        zero_bytes_barrier(b);
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
thread_local! {
    /// Test hook: the host mirror bytes after the scrub, before the free.
    pub(crate) static MIRROR_SCRUB_READBACK: std::cell::RefCell<Option<Vec<u8>>> =
        const { std::cell::RefCell::new(None) };
}

impl<T> Drop for DeviceResident<T> {
    fn drop(&mut self) {
        #[cfg(feature = "cuda_kernels")]
        if let Backing::Device { handle, mirror } = &mut self.backing {
            if handle.is_secret() {
                wipe_slice(mirror.as_mut_slice());
                #[cfg(test)]
                MIRROR_SCRUB_READBACK.with(|c| {
                    let n = std::mem::size_of_val(mirror.as_slice());
                    // SAFETY: the mirror is `n` bytes of live memory.
                    *c.borrow_mut() = Some(unsafe { std::slice::from_raw_parts(mirror.as_ptr() as *const u8, n) }.to_vec());
                });
            }
        }
    }
}

/// A scope that holds device-resident buffers across a sequence of prove ops and
/// accounts every host↔device transfer. Constructed once around a reduction chain
/// (e.g. the per-token weight open, or the head-backward restrict→sum-check), it
/// is the analogue of a CUDA stream + a set of resident allocations.
#[derive(Default)]
pub struct GpuPipeline {
    ledger: TransferLedger,
    next_id: u64,

    pub(crate) timing_only: bool,

    pub(crate) lazy_mirror: bool,
    /// A hiding profile is on ([`hiding_profile_on`] at [`GpuPipeline::new`]):
    /// host copies of device data are zeroed before their free and not cached.
    hiding: bool,
    /// D→H cache for [`GpuPipeline::materialize`], keyed on buffer id: a
    /// device-only buffer read by several consumers is downloaded ONCE. Only
    /// populated under `cuda_kernels` for buffers that have no mirror at all, so
    /// it is empty (and free) on every non-lazy run, and on every hiding run.
    /// INVARIANT: ids are unique within ONE pipeline. Never materialize a buffer
    /// produced by a different `GpuPipeline` through this one.
    dl_cache: DlCache,
    /// Origin names of lazy buffers by id, for the counted lazy host-read line (names only).
    #[cfg(feature = "cuda_kernels")]
    lazy_origin: std::collections::HashMap<u64, &'static str>,
    /// Device copy of the public causal mask while a head loop holds its scope.
    #[cfg(feature = "cuda_kernels")]
    mask_scope: Option<MaskScope>,

    upload_census: std::collections::HashMap<(&'static str, u32), UploadSite>,
    /// The CONTENT-KEYED weight registry: the architecture's "registered ONCE
    /// and pinned" invariant, made real. See [`GpuPipeline::upload_weight`].
    weight_cache: std::collections::HashMap<WeightSite, std::sync::Arc<DeviceResident<B>>>,
    /// Bytes currently pinned by `weight_cache`, and the cap that bounds it.
    weight_cache_bytes: usize,
    /// Monotonic invalidation counter: how many times [`GpuPipeline::
    /// invalidate_weights`] has run. Purely diagnostic; the gate reads it to
    /// prove the training loop actually invalidates between optimizer steps.
    weight_epoch: u64,

    #[cfg(debug_assertions)]
    weight_fp: std::collections::HashMap<WeightSite, u64>,

    weight_site_layer: usize,
    /// **THE ONE-ROW FORWARD'S CACHE**: `to_small_ints` of a witness-GEMM B
    /// operand, keyed by [`DeviceResident::id`]. See
    /// [`GpuPipeline::b_small_ints`].
    b_small: std::collections::HashMap<u64, std::sync::Arc<(Vec<i64>, u64, u32)>>,
    /// Bytes held by `b_small`, against [`B_SMALL_MAX_BYTES`].
    b_small_bytes: usize,
    /// Ids seen ONCE as a witness-GEMM B operand. An operand that is rebuilt per
    /// call gets a FRESH id every time and is therefore never seen twice; only a
    /// SECOND sight of the same id earns a cache slot. That is the whole
    /// admission policy, and it is what keeps per-forward activations
    /// (`scores`/`av` operands, the K/V cache transposes) out of the map.
    b_small_seen: std::collections::HashSet<u64>,

    weight_leaf: std::collections::HashMap<u64, crate::scale::LeafReading>,
    /// Hits served by `weight_leaf`: the only thing a test can observe about a
    /// memo whose whole contract is "the same answer, without the scan".
    weight_leaf_hits: usize,
}

/// Cap on [`GpuPipeline`]'s materialize cache (see [`DlCache`]).
const DL_CACHE_MAX_BYTES: usize = 4 << 30;

#[derive(Default)]
pub(crate) struct DlCache {
    map: std::collections::HashMap<u64, Vec<B>>,
    bytes: usize,
    hits: u64,
    inserts: u64,
    hiding_skips: u64,
}

#[cfg_attr(not(any(test, feature = "cuda_kernels")), allow(dead_code))]
impl DlCache {
    /// A copy of the entry of `id`; none under a hiding profile.
    pub(crate) fn get(&mut self, id: u64, hiding: bool) -> Option<Vec<B>> {
        if hiding {
            return None;
        }
        let v = crate::backend::conv_to_vec(self.map.get(&id)?);
        self.hits += 1;
        Some(v)
    }

    /// Keep a copy of `v` for `id`, unless hiding, secret or over the cap.
    pub(crate) fn put(&mut self, id: u64, v: &[B], hiding: bool, secret: bool) {
        if hiding || secret {
            self.hiding_skips += u64::from(hiding);
            return;
        }
        let bytes = v.len() * BASE_ELEM_BYTES;
        if self.bytes + bytes > DL_CACHE_MAX_BYTES {
            return;
        }
        if let Some(mut old) = self.map.insert(id, crate::backend::conv_to_vec(v)) {
            self.bytes -= old.len() * BASE_ELEM_BYTES;
            zkml_reduction::wipe::scrub_vec(&mut old);
        }
        self.bytes += bytes;
        self.inserts += 1;
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// (hits, inserts, hiding skips) so far.
    pub(crate) fn counts(&self) -> (u64, u64, u64) {
        (self.hits, self.inserts, self.hiding_skips)
    }
}

impl Drop for DlCache {
    fn drop(&mut self) {
        for v in self.map.values_mut() {
            zkml_reduction::wipe::scrub_vec(v);
        }
        #[cfg(test)]
        DL_CACHE_DROP_READBACK.with(|c| {
            *c.borrow_mut() = Some(self.map.values().map(|v| zkml_reduction::wipe::is_zero(v)).collect());
        });
        if self.hits + self.inserts + self.hiding_skips > 0 {
            eprintln!(
                "[DL-CACHE] hits={} inserts={} bytes={} hiding_skips={}",
                self.hits, self.inserts, self.bytes, self.hiding_skips
            );
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: per cache entry, whether it read zero after the drop scrub.
    pub(crate) static DL_CACHE_DROP_READBACK: std::cell::RefCell<Option<Vec<bool>>> =
        const { std::cell::RefCell::new(None) };
}

/// A hiding profile is on: `ZKML_HIDE` (or the privacy profile) names a part.
pub fn hiding_profile_on() -> bool {
    zkml_reduction::privacy_profile::var("ZKML_HIDE")
        .map(|v| v.split(',').map(str::trim).any(|t| !t.is_empty() && t != "0"))
        .unwrap_or(false)
}

const WEIGHT_CACHE_MAX_BYTES: usize = 8 << 30;

const B_SMALL_MAX_BYTES: usize = 8 << 30;

/// One call site's H→D contribution, as counted by [`GpuPipeline::upload_census`].
///
/// `calls`/`bytes` are what CROSSED (or, on the GPU-free build, what a device
/// would have been asked to move). `hits`/`hit_bytes` are what the weight
/// registry served without moving anything: so `bytes + hit_bytes` is the
/// pre-registry regime and `bytes` is the post-registry one, from the same run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadSite {
    pub calls: usize,
    pub bytes: usize,
    pub hits: usize,
    pub hit_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WeightSite {
    /// Attention query projection of q-head `head` in layer `layer`, at export
    /// scale `s`.
    Wq { layer: usize, head: usize, s: i32 },
    /// Attention key projection of kv-group `group` in layer `layer`.
    Wk { layer: usize, group: usize, s: i32 },
    /// Attention value projection of kv-group `group` in layer `layer`.
    Wv { layer: usize, group: usize, s: i32 },
    /// Attention output projection of q-head `head` in layer `layer`.
    Wo { layer: usize, head: usize, s: i32 },
    /// MLP gate projection of layer `layer`.
    Gate { layer: usize, s: i32 },
    /// MLP up projection of layer `layer`.
    Up { layer: usize, s: i32 },
    /// MLP down projection of layer `layer`.
    Down { layer: usize, s: i32 },

    Unembed { s: i32 },
    /// A PUBLIC lookup table (SiLU bins etc.): immutable for the whole run, so
    /// it is the one site an optimizer step genuinely cannot stale.
    Table { which: TableKind, idx: usize },
}

/// Which public table a [`WeightSite::Table`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TableKind {
    Silu,
}

#[cfg(debug_assertions)]
fn weight_fingerprint(v: &[B]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= v.len() as u64;
    h = h.wrapping_mul(0x100_0000_01b3);
    for &e in v {
        h ^= crate::gpu_ref_models::to_u64(e);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

pub(crate) fn poison_absent_armed() -> bool {
    poison_level() >= 1
}

/// `=all` also: see [`poison_absent_armed`].
fn poison_absent_armed_everywhere() -> bool {
    poison_level() == 2
}

fn poison_level() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ZKML_POISON_ABSENT").as_deref() {
        Ok("1") => 1,
        Ok("all") => 2,
        _ => 0,
    })
}

pub fn lazy_mirror_enabled() -> bool {
    crate::runtime::flag("ZKML_LAZY_MIRROR")
}

impl GpuPipeline {
    pub fn new() -> Self {
        Self { lazy_mirror: poison_absent_armed_everywhere(), hiding: hiding_profile_on(), ..Self::default() }
    }

    /// Treat device data as Secret (see the `hiding` field). STICKY under a
    /// hiding profile: an open caller can not opt a private run back out.
    pub fn set_hiding(&mut self, on: bool) {
        self.hiding = on || hiding_profile_on();
    }

    #[inline]
    pub fn is_hiding(&self) -> bool {
        self.hiding
    }

    pub fn new_lazy_from_env() -> Self {
        let mut p = Self::new();
        p.set_lazy_mirror(lazy_mirror_enabled());
        p
    }

    pub fn set_timing_only(&mut self, on: bool) {
        self.timing_only = on;
    }

    #[inline]
    pub(crate) fn is_timing_only(&self) -> bool {
        self.timing_only
    }

    /// Enable the SOUND no-oracle mode (see the field docs). Callers must
    /// `materialize` every buffer they read host values from.
    ///
    /// STICKY under [`poison_absent_armed`]: the gate exists to run the whole suite
    /// under lazy, and a `set_lazy_mirror(false)` from an eager caller would opt
    /// exactly the untested paths back out of it.
    pub fn set_lazy_mirror(&mut self, on: bool) {
        self.lazy_mirror = on || poison_absent_armed();
    }

    #[inline]
    pub fn is_lazy_mirror(&self) -> bool {
        self.lazy_mirror
    }

    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn skip_oracle(&self) -> bool {
        self.timing_only
    }

    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn skip_crypto_oracle(&self) -> bool {
        self.timing_only || self.lazy_mirror
    }

    /// Whether a WITNESS/forward op should skip its O(2ⁿ) CPU-mirror oracle ,
    /// true in either no-oracle mode. This is the predicate the in-field forward
    /// runs on: the GEMMs, casts, transposes, RoPE, the elementwise/norm/lookup
    /// ops. Under `lazy_mirror` those keep their result on the device and mark it
    /// `absent`; the prover materializes exactly the ones a reveal argument or a
    /// host-side frac genuinely needs.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn skip_witness_oracle(&self) -> bool {
        self.timing_only || self.lazy_mirror
    }

    #[inline]
    fn out_absent(&self) -> bool {
        self.lazy_mirror || self.timing_only
    }

    /// Read an operand's host mirror where the op has NO device substitute: the
    /// values are genuinely needed on the host. Fails loudly on a lazy-absent
    /// operand: on hardware the mirror is empty there, and reading it would prove
    /// the wrong statement.
    ///
    /// Currently unused: the four crypto-side ext ops were its last callers, and
    /// they all have real device paths now (the degree-3 sum-check was the last
    /// one), so they read through [`GpuPipeline::host_values_ext`] instead: for
    /// an op that CAN reach the device, a fallthrough should cost a bounded D→H,
    /// not a panic. Kept as the correct accessor for the next op that genuinely
    /// has no device substitute.
    #[inline]
    #[track_caller]
    #[allow(dead_code)]
    fn req<'a, T>(d: &'a DeviceResident<T>, op: &'static str) -> &'a [T] {
        let v = d.backing.mirror_unchecked();
        assert!(
            !d.absent,
            "{op}: operand (id {}) has no host mirror under lazy-mirror mode and this \
             op needs real host values — materialize/hydrate it first.",
            d.id
        );
        assert!(!v.is_empty() || d.backing.len() == 0, "{op}: empty mirror");
        v
    }

    #[inline]
    fn d2h_census(
        loc: &'static std::panic::Location<'static>,
        elems: usize,
        elem_bytes: usize,
    ) {
        crate::profile::hist(loc.file(), loc.line() as u64, (elems * elem_bytes) as u128);
    }

    /// D→H: obtain the TRUE host values of a resident base buffer for open,
    /// non-secret callers. Refuses by name under hiding or on a `Class::Secret`
    /// buffer (use [`GpuPipeline::materialize_secret`] instead, CC-43 interim).
    #[track_caller]
    pub fn materialize(&mut self, d: &DeviceResident<B>) -> Vec<B> {
        self.materialize_at(d, std::panic::Location::caller())
    }

    /// D→H: obtain the TRUE host values of a resident base buffer inside a
    /// zero-on-drop [`MaterializedSecret`] store (scrubs full capacity on drop
    /// and on panic unwind, CC-43 interim).
    #[track_caller]
    pub fn materialize_secret(&mut self, d: &DeviceResident<B>) -> MaterializedSecret {
        self.materialize_secret_at(d, std::panic::Location::caller())
    }

    /// Names the origin of a lazy buffer; the lazy host-read line prints it.
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn mark_origin(&mut self, d: &DeviceResident<B>, tag: &'static str) {
        self.lazy_origin.insert(d.id, tag);
    }

    /// The counted line of a host read of an absent buffer under hiding (names and length only).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn lazy_read_line(
        &self,
        d: &DeviceResident<B>,
        loc: &std::panic::Location<'_>,
        hiding: bool,
    ) -> Option<String> {
        if !(d.absent && hiding) {
            return None;
        }
        let o = self.lazy_origin.get(&d.id).copied().unwrap_or("other");
        Some(format!("[LAZY-HOSTREAD] site={}:{} bytes={} origin={o}", loc.file(), loc.line(), d.backing.len() * BASE_ELEM_BYTES))
    }

    /// [`GpuPipeline::materialize`] with the CONSUMER's location stated
    /// explicitly. Refuses plain-`Vec` downloads under hiding or on `Class::Secret`.
    fn materialize_at(
        &mut self,
        d: &DeviceResident<B>,
        loc: &'static std::panic::Location<'static>,
    ) -> Vec<B> {
        assert!(
            !self.hiding && !d.is_secret(),
            "REFUSED materialize plain Vec under hiding or Class::Secret (id {}, hiding={}, secret={}): use materialize_secret",
            d.id,
            self.hiding,
            d.is_secret(),
        );
        self.materialize_raw_at(d, loc)
    }

    /// [`GpuPipeline::materialize_secret`] with the CONSUMER's location stated.
    pub(crate) fn materialize_secret_at(
        &mut self,
        d: &DeviceResident<B>,
        loc: &'static std::panic::Location<'static>,
    ) -> MaterializedSecret {
        MaterializedSecret { data: self.materialize_raw_at(d, loc) }
    }

    fn materialize_raw_at(
        &mut self,
        d: &DeviceResident<B>,
        loc: &'static std::panic::Location<'static>,
    ) -> Vec<B> {
        let _g = crate::profile::scope("res.materialize");
        Self::d2h_census(loc, d.backing.len(), BASE_ELEM_BYTES);
        // A host read of an absent (lazy) buffer under hiding: 1 counted line, length only.
        #[cfg(feature = "cuda_kernels")]
        if let Some(l) = self.lazy_read_line(d, loc, crate::gpu1to1::fwd5::hiding_on()) {
            eprintln!("{l}");
        }
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            return crate::backend::conv_to_vec(mirror);
        }
        if d.backing.len() == 0 {
            return Vec::new();
        }
        #[cfg(feature = "cuda_kernels")]
        {
            // Several buffers are read more than once: `x2` by the MLP-half cast,
            // the frac, the residual, the bf16 `cast_reduce` reveal and the claim
            // lift; `gate` by the gather perm, the public lookup table and
            // `lookup_reduce`. Without this cache each of those is a separate D→H
            // of the same tensor. Keyed on the buffer id, which `Clone` preserves,
            // so the capture handed to the prover hits the forward's download.
            // Only ever populated for a genuinely device-only buffer, so the
            // non-lazy path neither pays nor grows.
            if let Some(v) = self.dl_cache.get(d.id, self.hiding) {
                return v;
            }
            if let Some(h) = d.backing.device_handle() {
                let twin = crate::gpu1to1_hook!(
                    K2,
                    "H34:k2.materialize",
                    crate::gpu1to1::k2::hook_materialize(&h, d.backing.len())
                );
                let hiding = self.hiding;
                let got = match twin {
                    Some(v) => Some(v),
                    None => h.download_u64().ok().map(|u| d2h_convert(u, hiding, crate::backend::conv_par_from())),
                };
                if let Some(v) = got {
                    self.ledger.record_d2h(v.len() * BASE_ELEM_BYTES);
                    self.dl_cache.put(d.id, &v, self.hiding, h.is_secret());
                    return v;
                }
            }
        }
        panic!(
            "materialize: buffer (id {}, len {}) has neither a host mirror nor a \
             readable device buffer — returning nothing here would silently prove \
             the wrong statement.",
            d.id,
            d.backing.len()
        );
    }

    #[track_caller]
    pub fn host_or_absent(&mut self, d: &DeviceResident<B>) -> Option<Vec<B>> {
        #[cfg(feature = "cuda_kernels")]
        let loc = std::panic::Location::caller();
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            // Lazy on a GPU-free build marks its outputs absent but the ops fell
            // through to the oracle, so a real mirror is authoritative.
            return Some(mirror.to_vec());
        }
        if !d.absent && d.backing.len() == 0 {

            return Some(Vec::new());
        }
        #[cfg(feature = "cuda_kernels")]
        if d.backing.device_handle().is_some() {
            return Some(self.materialize_at(d, loc));
        }
        None
    }

    /// The EXT twin of [`GpuPipeline::host_or_absent`]. Refuses plain-`Vec<E>`
    /// materialization under hiding or on `Class::Secret` (CC-43); private callers
    /// use [`GpuPipeline::host_or_absent_ext_secret`].
    #[track_caller]
    pub fn host_or_absent_ext(&mut self, d: &DeviceResident<E>) -> Option<Vec<E>> {
        assert!(
            !self.hiding && !d.is_secret(),
            "REFUSED materialize_ext plain Vec under hiding or Class::Secret (id {}, hiding={}, secret={}): use host_or_absent_ext_secret",
            d.id,
            self.hiding,
            d.is_secret(),
        );
        #[cfg(feature = "cuda_kernels")]
        let loc = std::panic::Location::caller();
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            return Some(mirror.to_vec());
        }
        if !d.absent && d.backing.len() == 0 {
            return Some(Vec::new());
        }
        #[cfg(feature = "cuda_kernels")]
        if d.backing.device_handle().is_some() {
            return Some(self.materialize_ext_raw_at(d, loc));
        }
        None
    }

    /// [`GpuPipeline::host_or_absent_ext`] for hiding or `Class::Secret` data:
    /// returns a zero-on-drop [`MaterializedExtSecret`] buffer.
    #[track_caller]
    pub fn host_or_absent_ext_secret(&mut self, d: &DeviceResident<E>) -> Option<MaterializedExtSecret> {
        #[cfg(feature = "cuda_kernels")]
        let loc = std::panic::Location::caller();
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            return Some(MaterializedExtSecret::from_vec(mirror.to_vec()));
        }
        if !d.absent && d.backing.len() == 0 {
            return Some(MaterializedExtSecret::empty());
        }
        #[cfg(feature = "cuda_kernels")]
        if d.backing.device_handle().is_some() {
            return Some(self.materialize_ext_secret_at(d, loc));
        }
        None
    }

    /// The host values of a resident BASE buffer for an op that either has no
    /// device kernel and genuinely needs them (the dyadic cast quantize, the
    /// wide-exp table recombine, the base→ext lift) or whose device path fell
    /// through. Borrows the mirror when there is one: so the non-lazy path is
    /// unchanged, no copy: and pays the D→H only for a buffer that really is
    /// device-only. This is the "pay for exactly what you read" half of the
    /// lazy-mirror policy; the transfer lands in the ledger and in the
    /// `res.materialize` profile scope.
    ///
    /// Using it on every fallthrough is also what keeps the documented "degrades
    /// gracefully, never panics" behaviour true in lazy mode: a transient CUDA
    /// failure costs a transfer, not a 280-second run.
    #[track_caller]
    fn host_values<'a>(&mut self, d: &'a DeviceResident<B>, owned: &'a mut MaterializedSecret) -> &'a [B] {
        if d.absent {
            *owned = self.materialize_secret_at(d, std::panic::Location::caller());
            return owned;
        }
        let v = d.backing.mirror_unchecked();

        assert!(
            !v.is_empty() || d.backing.len() == 0,
            "host_values: buffer (id {}) has no host mirror and is not marked absent \
             (the timing path's empty output) — refusing to compute on nothing.",
            d.id
        );
        v
    }

    /// D->H: obtain the TRUE host values of a resident EXTENSION buffer for open,
    /// non-secret callers. Refuses by name under hiding or on a `Class::Secret`
    /// buffer (use [`GpuPipeline::materialize_ext_secret`] instead, CC-43).
    #[track_caller]
    pub fn materialize_ext(&mut self, d: &DeviceResident<E>) -> Vec<E> {
        self.materialize_ext_at(d, std::panic::Location::caller())
    }

    /// D->H: obtain the TRUE host values of a resident EXTENSION buffer inside a
    /// zero-on-drop [`MaterializedExtSecret`] store (scrubs full capacity on drop
    /// and on panic unwind, CC-43).
    #[track_caller]
    pub fn materialize_ext_secret(&mut self, d: &DeviceResident<E>) -> MaterializedExtSecret {
        self.materialize_ext_secret_at(d, std::panic::Location::caller())
    }

    /// [`GpuPipeline::materialize_ext`] with the consumer's location stated.
    /// Refuses plain-`Vec<E>` downloads under hiding or on `Class::Secret`.
    fn materialize_ext_at(
        &mut self,
        d: &DeviceResident<E>,
        loc: &'static std::panic::Location<'static>,
    ) -> Vec<E> {
        assert!(
            !self.hiding && !d.is_secret(),
            "REFUSED materialize_ext plain Vec under hiding or Class::Secret (id {}, hiding={}, secret={}): use materialize_ext_secret",
            d.id,
            self.hiding,
            d.is_secret(),
        );
        self.materialize_ext_raw_at(d, loc)
    }

    /// [`GpuPipeline::materialize_ext_secret`] with the consumer's location stated.
    pub(crate) fn materialize_ext_secret_at(
        &mut self,
        d: &DeviceResident<E>,
        loc: &'static std::panic::Location<'static>,
    ) -> MaterializedExtSecret {
        MaterializedExtSecret { data: self.materialize_ext_raw_at(d, loc) }
    }

    fn materialize_ext_raw_at(
        &mut self,
        d: &DeviceResident<E>,
        loc: &'static std::panic::Location<'static>,
    ) -> Vec<E> {
        let _g = crate::profile::scope("res.materialize_ext");
        Self::d2h_census(loc, d.backing.len(), EXT_ELEM_BYTES);
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            return crate::backend::conv_to_vec(mirror);
        }
        if d.backing.len() == 0 {
            return Vec::new();
        }
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(h) = d.backing.device_handle() {
                if let Some(v) = crate::gpu1to1_hook!(
                    K2,
                    "k2.materialize_ext",
                    crate::gpu1to1::k2::hook_materialize_ext(&h, d.backing.len())
                ) {
                    self.ledger.record_d2h(d.backing.len() * EXT_ELEM_BYTES);
                    return v;
                }
                if let Ok(u) = h.download_u64() {
                    let out = if self.hiding || d.is_secret() {
                        let u = zkml_reduction::wipe::SecretVec::new(u);
                        assert_eq!(u.len(), crate::goldilocks::EXT_DEGREE * d.backing.len(), "materialize_ext: ext buffer length");
                        crate::backend::conv_ext_from_u64(&u)
                    } else {
                        assert_eq!(u.len(), crate::goldilocks::EXT_DEGREE * d.backing.len(), "materialize_ext: ext buffer length");
                        crate::backend::conv_ext_from_u64(&u)
                    };
                    self.ledger.record_d2h(d.backing.len() * EXT_ELEM_BYTES);
                    return out;
                }
            }
        }
        panic!(
            "materialize_ext: ext buffer (id {}, len {}) has neither a host mirror nor a \
             readable device buffer - returning nothing here would silently prove the \
             wrong statement.",
            d.id,
            d.backing.len()
        );
    }

    /// The host values of a resident EXT buffer for a crypto-side op whose device
    /// path fell through (an operand without a handle, a `None` from a kernel).
    /// Borrows the mirror when there is one - so the non-lazy path is unchanged,
    /// no copy - and pays the D->H only for a buffer that really is device-only,
    /// storing any downloaded buffer in a zero-on-drop [`MaterializedExtSecret`].
    /// The ext twin of [`GpuPipeline::host_values`].
    #[track_caller]
    fn host_values_ext<'a>(&mut self, d: &'a DeviceResident<E>, owned: &'a mut MaterializedExtSecret) -> &'a [E] {
        if d.absent {
            *owned = self.materialize_ext_secret_at(d, std::panic::Location::caller());
            return owned;
        }
        let v = d.backing.mirror_unchecked();
        assert!(
            !v.is_empty() || d.backing.len() == 0,
            "host_values_ext: ext buffer (id {}) has no host mirror and is not marked \
             absent (the timing path's empty output) - refusing to compute on nothing.",
            d.id
        );
        v
    }

    /// The accumulated transfer ledger for this pipeline scope.
    pub fn ledger(&self) -> TransferLedger {
        self.ledger
    }

    fn fresh_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Count `bytes` of host-to-device traffic that a device builder moved itself (the ledger of an
    /// op that did not go through an `upload_*` call).
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn note_h2d_bytes(&mut self, bytes: usize) {
        self.ledger.record_h2d(bytes);
    }

    /// Record one H→D against its CALL SITE. `hit == true` means the registry
    /// served it and the bytes did NOT move.
    #[inline]
    fn census_record(&mut self, loc: &'static std::panic::Location<'static>, bytes: usize, hit: bool) {
        let e = self.upload_census.entry((loc.file(), loc.line())).or_default();
        if hit {
            e.hits += 1;
            e.hit_bytes += bytes;
        } else {
            e.calls += 1;
            e.bytes += bytes;
        }
    }

    /// PER-CALL-SITE H→D attribution, sorted by bytes actually moved, descending.
    ///
    /// The aggregate [`TransferLedger`] answers "how much crossed"; this answers
    /// "from which nine lines", which is the question the fix needed. It counts
    /// INTENDED transfers, so it is fully readable on a GPU-free host: the
    /// `back_base` call it accompanies is a `cudaMemcpy` under `cuda_kernels` and
    /// a `to_vec()` otherwise, but the decision to move the bytes: the thing
    /// being optimised: is the same decision either way.
    pub fn upload_census(&self) -> Vec<((&'static str, u32), UploadSite)> {
        let mut v: Vec<_> = self.upload_census.iter().map(|(k, s)| (*k, *s)).collect();
        v.sort_by_key(|(k, s)| (std::cmp::Reverse(s.bytes + s.hit_bytes), *k));
        v
    }

    /// Registry totals for this pipeline: `(distinct sites pinned, bytes pinned,
    /// hits served, bytes NOT moved because of a hit, invalidations)`.
    pub fn weight_cache_stats(&self) -> (usize, usize, usize, usize, u64) {
        let (hits, hit_bytes) = self
            .upload_census
            .values()
            .fold((0, 0), |(h, b), s| (h + s.hits, b + s.hit_bytes));
        (self.weight_cache.len(), self.weight_cache_bytes, hits, hit_bytes, self.weight_epoch)
    }

    #[track_caller]
    pub fn upload_weight(
        &mut self,
        site: WeightSite,
        make: impl FnOnce() -> Vec<B>,
    ) -> std::sync::Arc<DeviceResident<B>> {
        let loc = std::panic::Location::caller();
        if let Some(d) = self.weight_cache.get(&site).cloned() {
            let bytes = d.len() * BASE_ELEM_BYTES;
            self.census_record(loc, bytes, true);
            #[cfg(debug_assertions)]
            {
                let fresh = make();
                let want = self.weight_fp.get(&site).copied();
                assert_eq!(
                    Some(weight_fingerprint(&fresh)),
                    want,
                    "WEIGHT REGISTRY KEY IS NOT AN IDENTITY: {site:?} (from {}:{}) was pinned \
                     with different CONTENT than the producer now yields. Either the key is \
                     missing a coordinate (two distinct tensors collide on it), or the weight \
                     was mutated in place without GpuPipeline::invalidate_weights() — which is \
                     exactly the SGD-step hazard, and would otherwise prove the PREVIOUS step's \
                     model with this step's transcript.",
                    loc.file(),
                    loc.line(),
                );
                assert_eq!(
                    fresh.len(),
                    d.len(),
                    "WEIGHT REGISTRY KEY IS NOT AN IDENTITY: {site:?} length moved"
                );
            }
            return d;
        }
        let host = make();
        let bytes = host.len() * BASE_ELEM_BYTES;
        let _g = crate::profile::scope("res.upload");
        self.ledger.record_h2d(bytes);
        self.census_record(loc, bytes, false);
        let id = self.fresh_id();

        #[cfg(debug_assertions)]
        let fp = weight_fingerprint(&host);
        let d = std::sync::Arc::new(DeviceResident {
            backing: back_base_owned(host, self.hiding),
            residency: Residency::Device,
            id,
            absent: false,
        });

        if self.weight_cache_bytes + bytes <= WEIGHT_CACHE_MAX_BYTES {
            #[cfg(debug_assertions)]
            self.weight_fp.insert(site, fp);
            self.weight_cache.insert(site, d.clone());
            self.weight_cache_bytes += bytes;
        }
        d
    }

    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn seed_weight_from_resident(&mut self, site: WeightSite, r: &DeviceResident<B>) {
        if !self.skip_witness_oracle() {
            return;
        }
        if let Backing::Device { handle, mirror } = &r.backing {
            let d = std::sync::Arc::new(DeviceResident {
                backing: Backing::Device { handle: handle.clone(), mirror: Vec::new() },
                residency: Residency::Device,
                id: r.id,
                absent: true,
            });
            #[cfg(debug_assertions)]
            if !mirror.is_empty() {
                self.weight_fp.insert(site, weight_fingerprint(mirror));
            }
            let _ = mirror;
            self.weight_cache.insert(site, d);
        }
    }

    /// Pre-populate the `weight_leaf` memo for a resident buffer id (used after
    /// `invalidate_weights` when reusing a verified committed weight handle).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn seed_weight_leaf(&mut self, d: &DeviceResident<B>, reading: crate::scale::LeafReading) {
        self.weight_leaf.insert(d.id(), reading);
    }

    /// Which MODEL layer local index 0 of the running forward is. Returns the
    /// PREVIOUS value so the caller can restore it: the forward nests (the
    /// row-scale derivation re-enters `run_forward_layers` from inside its own
    /// per-layer loop), and a base that is set and not restored is the same
    /// cross-layer collision the base exists to prevent.
    pub fn set_weight_site_layer(&mut self, layer: usize) -> usize {
        std::mem::replace(&mut self.weight_site_layer, layer)
    }

    pub fn cached_weight(&self, site: WeightSite) -> Option<std::sync::Arc<DeviceResident<B>>> {
        self.weight_cache.get(&site).cloned()
    }

    #[inline]
    pub fn weight_site_layer(&self) -> usize {
        self.weight_site_layer
    }

    /// DROP every pinned weight. **A training loop MUST call this after every
    /// optimizer step**, and `prove_train_step_sound` does.
    ///
    /// The architecture document's "registered ONCE at load and stay pinned
    /// across all steps/tokens" is true for inference and FALSE for training: the
    /// masters move every step, so a registry that survived one would silently
    /// feed the previous step's weights to this step's forward. Nothing else in
    /// the tree would catch that: the proof would verify, against the wrong
    /// model. The gate that does catch it is
    /// `a_registry_that_outlives_an_optimizer_step_serves_the_previous_steps_weights`.
    pub fn invalidate_weights(&mut self) {
        self.weight_cache.clear();
        self.weight_cache_bytes = 0;
        self.weight_epoch += 1;
        #[cfg(debug_assertions)]
        self.weight_fp.clear();
        // Ids are never reused, so a stale `b_small` entry is unreachable rather
        // than wrong: this is a memory release, not a correctness fix. It is
        // here because the buffers it mirrors are released on the line above.
        self.b_small.clear();
        self.b_small_bytes = 0;
        self.b_small_seen.clear();
        // Same argument, same line of reasoning: `weight_leaf` is keyed by a
        // never-reused id, so a survivor would be unreachable rather than wrong.
        // Cleared here anyway because a training step that replaced its masters
        // must not leave the PREVIOUS step's readings in a map named after the
        // weights: and because "the lifetime hook drops the entry" is a
        // statement a gate can make, while "it would have been unreachable" is
        // not.
        self.weight_leaf.clear();
    }

    // Secret weights subset: zeroed on drop via SecretVec (no heap residue).
    pub(crate) fn leaf_reading_dedup(vals: &[B]) -> Option<crate::scale::LeafReading> {
        use rayon::prelude::*;
        use zkml_reduction::wipe::SecretVec;
        const CAP: usize = 512;
        const SLOTS: usize = 1024;
        const MASK: usize = SLOTS - 1;
        if vals.len() < (1 << 16) {
            return crate::scale::leaf_frac_and_mantissa_bits(vals);
        }
        struct StackWipe([u64; SLOTS]);
        impl Drop for StackWipe {
            fn drop(&mut self) {
                for x in self.0.iter_mut() {
                    // SAFETY: valid aligned slot in stack array.
                    unsafe { std::ptr::write_volatile(x, 0) };
                }
                std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
            }
        }
        let chunks: Option<Vec<SecretVec<B>>> = vals
            .par_chunks(1 << 16)
            .map(|ch| {
                let mut keys = StackWipe([u64::MAX; SLOTS]);
                let mut uniq = SecretVec::with_capacity(CAP);
                for &v in ch {
                    let k = v.0.0[0];
                    if k == u64::MAX {
                        return None;
                    }
                    let mut idx = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
                    loop {
                        let cur = keys.0[idx];
                        if cur == k {
                            break;
                        }
                        if cur == u64::MAX {
                            if uniq.len() >= CAP {
                                return None;
                            }
                            keys.0[idx] = k;
                            uniq.push(v);
                            break;
                        }
                        idx = (idx + 1) & MASK;
                    }
                }
                Some(uniq)
            })
            .collect();
        let Some(parts) = chunks else {
            return crate::scale::leaf_frac_and_mantissa_bits(vals);
        };
        let mut keys = StackWipe([u64::MAX; SLOTS]);
        let mut merged = SecretVec::with_capacity(CAP);
        for part in parts {
            for &v in part.iter() {
                let k = v.0.0[0];
                let mut idx = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
                loop {
                    let cur = keys.0[idx];
                    if cur == k {
                        break;
                    }
                    if cur == u64::MAX {
                        if merged.len() >= CAP {
                            return crate::scale::leaf_frac_and_mantissa_bits(vals);
                        }
                        keys.0[idx] = k;
                        merged.push(v);
                        break;
                    }
                    idx = (idx + 1) & MASK;
                }
            }
        }
        crate::scale::leaf_frac_and_mantissa_bits(&merged)
    }

    pub fn weight_leaf(&mut self, d: &DeviceResident<B>) -> Option<crate::scale::LeafReading> {
        // `.copied()` ends the borrow of `self.weight_leaf` at the scrutinee, the
        // way `b_small_ints` ends its own with `.cloned()`; the hit counter is a
        // sibling field and the block writes it.
        if let Some(hit) = self.weight_leaf.get(&d.id()).copied() {
            self.weight_leaf_hits += 1;
            #[cfg(debug_assertions)]
            if !d.backing.mirror_unchecked().is_empty() {
                assert_eq!(
                    crate::scale::leaf_frac_and_mantissa_bits(d.host_view()),
                    Some(hit),
                    "WEIGHT LEAF MEMO KEY IS NOT AN IDENTITY: resident id {} was read with \
                     different CONTENT than it now holds. Either two distinct weights collided \
                     on a resident id, or a resident buffer was mutated in place — either of \
                     which declares the WRONG EXPONENT for this tensor, and a declared exponent \
                     is in the transcript.",
                    d.id()
                );
            }
            return Some(hit);
        }

        let read = crate::profile::timed("hst.weight_leaf", || {
            Self::leaf_reading_dedup(d.host_view())
        })?;
        self.weight_leaf.insert(d.id(), read);
        Some(read)
    }

    /// `(entries live, hits served)` for [`GpuPipeline::weight_leaf`]. The memo
    /// is otherwise invisible: it returns the same value either way, which is
    /// the point: so this is what a gate reads.
    pub fn weight_leaf_stats(&self) -> (usize, usize) {
        (self.weight_leaf.len(), self.weight_leaf_hits)
    }

    fn b_small_ints(
        &mut self,
        id: u64,
        vals: &[B],
    ) -> Option<std::sync::Arc<(Vec<i64>, u64, u32)>> {
        if let Some(hit) = self.b_small.get(&id).cloned() {
            #[cfg(debug_assertions)]
            assert!(
                crate::matmul::to_small_ints(vals).as_ref() == Some(&*hit),
                "WITNESS-GEMM SMALL-INT CACHE KEY IS NOT AN IDENTITY: resident id {id} was \
                 memoised with different CONTENT than it now holds. Either two distinct \
                 operands collided on a resident id, or a resident buffer was mutated in \
                 place — either of which would compute this GEMM against the WRONG WEIGHT."
            );
            return Some(hit);
        }
        // FIRST SIGHT: do not retain. A per-call temporary (every activation
        // operand in the forward) is never seen again, so retaining on first
        // sight would fill the cap with buffers that can never be hit.
        if self.b_small_seen.insert(id) {
            return None;
        }
        // HISTOGRAM, not a leaf: a `res.*` scope nested inside `res.witness_gemm`
        // would double-count against the leaf partition. `work` carries
        // NANOSECONDS, `bucket` the element count's log2: so the report says how
        // much scan the hoist removed, and at which operand size.
        let t = std::time::Instant::now();
        let small = crate::matmul::to_small_ints(vals)?;
        crate::profile::hist(
            "gemm.bscan.ns [bucket=log2(elems), work=ns]",
            vals.len().trailing_zeros() as u64,
            t.elapsed().as_nanos(),
        );
        let bytes = small.0.len() * std::mem::size_of::<i64>();
        if self.b_small_bytes + bytes > B_SMALL_MAX_BYTES {
            return None;
        }
        let arc = std::sync::Arc::new(small);
        self.b_small.insert(id, arc.clone());
        self.b_small_bytes += bytes;
        Some(arc)
    }

    /// `(operands memoised, bytes held)` in the witness-GEMM small-int cache.
    pub fn b_small_stats(&self) -> (usize, usize) {
        (self.b_small.len(), self.b_small_bytes)
    }

    /// H→D: upload a base-field buffer (a committed weight / master) and keep it
    /// resident. This is the ONE big upload a resident pipeline pays; every
    /// downstream restrict against it moves only the small eq-vector. Under
    /// `cuda_kernels` this is where the weight actually lands on the GPU and stays
    /// pinned (the base registry); on the laptop it is the mirror.
    ///
    /// **It is NOT "once" unless the caller uses
    /// [`GpuPipeline::upload_weight`].** This entry point has no cache: every
    /// call is a fresh `cudaMalloc` + a full H→D of `host`, and the model
    /// weights reach it through freshly-materialised temporaries
    /// (`scale::scaled_weight_field` returns a new `Vec` per call) from inside
    /// the forward, which `derive_row_scales` runs twice per layer. See
    /// [`GpuPipeline::upload_weight`] for the registry that makes the
    /// architecture's "registered once and pinned" invariant true, and
    /// [`GpuPipeline::upload_census`] for the per-call-site attribution that
    /// showed it was not.
    #[track_caller]
    pub fn upload_base(&mut self, host: &[B]) -> DeviceResident<B> {
        let absent = false;
        let _g = crate::profile::scope("res.upload");
        let bytes = host.len() * BASE_ELEM_BYTES;
        self.ledger.record_h2d(bytes);
        self.census_record(std::panic::Location::caller(), bytes, false);
        let id = self.fresh_id();
        DeviceResident { backing: back_base(host, self.hiding), residency: Residency::Device, id, absent }
    }

    #[track_caller]
    pub fn upload_base_lazy(&mut self, host: &[B]) -> DeviceResident<B> {
        #[cfg(feature = "cuda_kernels")]
        if self.out_absent() {
            let _g = crate::profile::scope("res.upload");
            let bytes = host.len() * BASE_ELEM_BYTES;
            self.ledger.record_h2d(bytes);
            self.census_record(std::panic::Location::caller(), bytes, false);
            let id = self.fresh_id();
            if let Ok(m) = crate::gpu1to1::k2::xfer::adopt(host) {
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(m), mirror: Vec::new() },
                    residency: Residency::Device,
                    id,
                    absent: true,
                };
            }
            return DeviceResident { backing: back_base(host, self.hiding), residency: Residency::Device, id, absent: false };
        }
        self.upload_base(host)
    }

    /// Put a released buffer back on the device (same id and values; the ledger
    /// counts the upload). A buffer that is on the device already is kept.
    #[cfg(feature = "cuda_kernels")]
    pub fn restore_device(&mut self, r: &mut DeviceResident<B>) {
        if let Backing::Host(_) = &r.backing {
            let Backing::Host(host) = std::mem::replace(&mut r.backing, Backing::Host(Vec::new())) else { unreachable!() };
            if r.absent {
                r.backing = Backing::Host(host);
                return;
            }
            let id = r.id;
            *r = self.upload_base_owned(host);
            r.id = id;
        }
    }

    /// [`Self::restore_device`] using a caller-owned pre-sized `SecretVec<u64>` staging
    /// buffer to avoid per-matrix `Vec<u64>` allocations and page-fault storms across
    /// a layer's 83 committed weight matrices. Under hiding, scrubs the used prefix
    /// immediately after H2D (and `SecretVec` scrubs full capacity on drop/unwind).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn restore_device_with_scratch(
        &mut self,
        r: &mut DeviceResident<B>,
        scratch: &mut zkml_reduction::wipe::SecretVec<u64>,
    ) {
        if let Backing::Host(_) = &r.backing {
            let Backing::Host(host) = std::mem::replace(&mut r.backing, Backing::Host(Vec::new())) else { unreachable!() };
            if r.absent {
                r.backing = Backing::Host(host);
                return;
            }
            let id = r.id;
            let n = host.len();
            assert!(
                scratch.len() >= n,
                "restore_device_with_scratch: scratch len {} < host len {n}",
                scratch.len()
            );
            let _g = crate::profile::scope("res.upload");
            self.ledger.record_h2d(n * BASE_ELEM_BYTES);
            conv_to_u64_into(&host, &mut scratch[..n]);
            let m = crate::gpu_ntt::GpuMatrix::register(&scratch[..n]);
            if self.hiding {
                scrub_plain(&mut scratch[..n]);
            }
            let backing = match m {
                Some(m) => Backing::Device { handle: std::sync::Arc::new(m), mirror: host },
                None => Backing::Host(host),
            };
            *r = DeviceResident { backing, residency: Residency::Device, id, absent: false };
        }
    }

    /// Batch-restore all host-only resident weights of a layer in one contiguous device slab
    /// through the persistent double-buffered pinned transfer ring (`k2::xfer::adopt_batch`).
    /// Falls back to [`Self::restore_device_with_scratch`] if the pinned path errors.
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn restore_device_batch(&mut self, items: &mut [&mut DeviceResident<B>]) {
        let mut idxs: Vec<usize> = Vec::with_capacity(items.len());
        let mut total_elems: usize = 0;
        let mut max_len: usize = 0;
        for (i, r) in items.iter().enumerate() {
            if !r.on_device() && !r.is_absent() {
                let n = r.len();
                if n > 0 {
                    idxs.push(i);
                    total_elems += n;
                    max_len = max_len.max(n);
                }
            }
        }
        if idxs.is_empty() {
            return;
        }
        let _g = crate::profile::scope("res.upload");
        let slices: Vec<&[B]> = idxs
            .iter()
            .filter_map(|&i| match &items[i].backing {
                Backing::Host(h) => Some(h.as_slice()),
                Backing::Device { .. } => None,
            })
            .collect();
        if slices.len() == idxs.len() {
            if let Ok(mats) = crate::gpu1to1::k2::xfer::adopt_batch(&slices) {
                self.ledger.record_h2d(total_elems * BASE_ELEM_BYTES);
                for (idx, m) in idxs.into_iter().zip(mats.into_iter()) {
                    let r = &mut *items[idx];
                    let Backing::Host(host) = std::mem::replace(&mut r.backing, Backing::Host(Vec::new())) else {
                        unreachable!()
                    };
                    let id = r.id;
                    *r = DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(m), mirror: host },
                        residency: Residency::Device,
                        id,
                        absent: false,
                    };
                }
                return;
            }
        }
        let mut scratch = zkml_reduction::wipe::SecretVec::new(vec![0u64; max_len]);
        for idx in idxs {
            self.restore_device_with_scratch(items[idx], &mut scratch);
        }
    }

    /// [`Self::upload_base`], but the caller HANDS THE BUFFER OVER.
    ///
    /// The host mirror is a full copy on both builds (see [`back_base_owned`]),
    /// so `upload_base(&v)` followed by dropping `v` holds the same 2^n elements
    /// twice for the length of the borrow. Where the host buffer is dead after
    /// the upload, this moves it into the mirror instead. Read it back with
    /// [`DeviceResident::host_view`] if a later step still needs the values ,
    /// that is a borrow of the mirror, not a third copy.
    ///
    /// Identical resident buffer, identical ledger bytes, identical arithmetic
    /// downstream: the vector is moved, not transformed.
    pub fn upload_base_owned(&mut self, host: Vec<B>) -> DeviceResident<B> {
        let absent = false;
        let _g = crate::profile::scope("res.upload");
        self.ledger.record_h2d(host.len() * BASE_ELEM_BYTES);
        let id = self.fresh_id();
        DeviceResident { backing: back_base_owned(host, self.hiding), residency: Residency::Device, id, absent }
    }

    /// Batch-upload owned base weight buffers into one contiguous device slab via
    /// the double-buffered pinned transfer ring (`k2::xfer::adopt_batch`).
    /// Falls back to [`Self::upload_base_owned`] per item if any item is empty or
    /// the pinned batch path errors.
    pub fn upload_base_owned_batch(&mut self, hosts: Vec<Vec<B>>) -> Vec<DeviceResident<B>> {
        if hosts.is_empty() {
            return Vec::new();
        }
        #[cfg(feature = "cuda_kernels")]
        {
            if hosts.iter().all(|h| !h.is_empty()) {
                let _g = crate::profile::scope("res.upload");
                let total_elems: usize = hosts.iter().map(Vec::len).sum();
                let slices: Vec<&[B]> = hosts.iter().map(Vec::as_slice).collect();
                if let Ok(mats) = crate::gpu1to1::k2::xfer::adopt_batch(&slices) {
                    self.ledger.record_h2d(total_elems * BASE_ELEM_BYTES);
                    return hosts
                        .into_iter()
                        .zip(mats.into_iter())
                        .map(|(host, m)| {
                            let id = self.fresh_id();
                            DeviceResident {
                                backing: Backing::Device { handle: std::sync::Arc::new(m), mirror: host },
                                residency: Residency::Device,
                                id,
                                absent: false,
                            }
                        })
                        .collect();
                }
            }
        }
        hosts.into_iter().map(|h| self.upload_base_owned(h)).collect()
    }

    /// H→D: upload an already-extension operand and keep it resident. Stage 3:
    /// under `cuda_kernels` this lands on the GPU (`back_ext`) so a resident
    /// sum-check consumes it in place; the default build keeps the mirror.
    pub fn upload_ext(&mut self, host: &[E]) -> DeviceResident<E> {
        let absent = false;

        let _g = crate::profile::scope("res.upload_ext");
        self.ledger.record_h2d(host.len() * EXT_ELEM_BYTES);
        let id = self.fresh_id();
        DeviceResident { backing: back_ext(host), residency: Residency::Device, id, absent }
    }

    /// Build a sparse extension-field buffer of length `1 << n_vars` directly on device
    /// (zero-filled + `entries` scattered via H2D memcpy), avoiding a 200+ MiB host alloc
    /// and upload for boolean-point `eq` weights.
    pub fn sparse_ext_resident(&mut self, n_vars: usize, entries: &[(usize, E)]) -> DeviceResident<E> {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.upload_ext");
        let n_elems = 1usize << n_vars;
        self.ledger.record_h2d(entries.len() * EXT_ELEM_BYTES);
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(gm) = crate::gpu_ntt::GpuMatrix::register_sparse_ext(n_elems, entries) {
                let skip = self.skip_crypto_oracle();
                let mirror = if skip {
                    Vec::new()
                } else {
                    let mut w = vec![E::zero(); n_elems];
                    for &(idx, v) in entries {
                        w[idx] = v;
                    }
                    w
                };
                let id = self.fresh_id();
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        let mut w = vec![E::zero(); n_elems];
        for &(idx, v) in entries {
            w[idx] = v;
        }
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(w), residency: Residency::Device, id, absent }
    }

    pub fn restrict(
        &mut self,
        m: &DeviceResident<B>,
        eq: &[E],
        rows: usize,
        cols: usize,
        collapse_rows: bool,
    ) -> DeviceResident<E> {
        let absent = false;
        let _g = crate::profile::scope("res.restrict");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.restrict");
        assert_eq!(m.len(), rows * cols, "restrict shape must match resident buffer");
        assert_eq!(eq.len(), if collapse_rows { rows } else { cols }, "eq length");
        // Only the small eq-vector transfers H→D; the base matrix is already
        // resident and the ext result never comes back.
        self.ledger.record_h2d(eq.len() * EXT_ELEM_BYTES);

        #[cfg(feature = "cuda_kernels")]
        if self.skip_oracle() {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        // LAZY-MIRROR path: `m` is a witness buffer the forward left on the device
        // with no mirror, so the host `restrict_base_by_ext` oracle below has
        // nothing to read. Restrict on the device and bring the RESULT back: which
        // is cheap and bounded: a restrict collapses a whole dimension, so the
        // output is `rows` or `cols` elements against an O(rows·cols) input. That
        // keeps the entire CRYPTO side (sum-check operands, claim batching) mirrored
        // and untouched by the lazy policy: which is why lazy mode is sound even
        // though the ext ops still compute their mirrors. (The ext ops DO have
        // device paths now: `eq_ext_resident` / `rlc_ext_resident` /
        // `lift_ext_resident` / `product_sum`: but they run them ALONGSIDE the
        // mirror, for residency, not instead of it: see `skip_crypto_oracle`.)
        #[cfg(feature = "cuda_kernels")]
        if self.lazy_mirror {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    let n_out = if collapse_rows { cols } else { rows };
                    let u = gm.download_u64().expect("restrict: D→H of the ext result");
                    assert_eq!(u.len(), crate::goldilocks::EXT_DEGREE * n_out, "restrict: ext result length");
                    let mirror: Vec<E> = crate::backend::conv_ext_from_u64(&u);
                    self.ledger.record_d2h(n_out * EXT_ELEM_BYTES);
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                        residency: Residency::Device,
                        id,
                        absent: false,
                    };
                }
            }
        }
        let out =
            {
            let mut om = MaterializedSecret::empty();
            restrict_base_by_ext(self.host_values(m, &mut om), eq, rows, cols, collapse_rows)
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// Device-only [`Self::restrict`] for callers whose output feeds GPU reductions
    /// (`sumcheck_*`, `product_sum`) and never reads the host mirror directly: under
    /// `lazy_mirror` skips the per-call D2H + `conv_ext_from_u64` copy (`absent: true`).
    pub fn restrict_dev(
        &mut self,
        m: &DeviceResident<B>,
        eq: &[E],
        rows: usize,
        cols: usize,
        collapse_rows: bool,
    ) -> DeviceResident<E> {
        #[cfg(feature = "cuda_kernels")]
        if self.lazy_mirror {
            if let Some(h) = m.backing.device_handle() {
                let _g = crate::profile::scope("res.restrict");
                let mut _dp = crate::gpu_dispatch::Probe::new("res.restrict");
                assert_eq!(m.len(), rows * cols, "restrict shape must match resident buffer");
                assert_eq!(eq.len(), if collapse_rows { rows } else { cols }, "eq length");
                self.ledger.record_h2d(eq.len() * EXT_ELEM_BYTES);
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent: true,
                    };
                }
            }
        }
        self.restrict(m, eq, rows, cols, collapse_rows)
    }

    /// Like [`restrict_dev`], but builds `eq(point, .)` on device from the small public point.
    pub fn restrict_dev_point(
        &mut self,
        m: &DeviceResident<B>,
        point: &[E],
        rows: usize,
        cols: usize,
        collapse_rows: bool,
    ) -> DeviceResident<E> {
        #[cfg(feature = "cuda_kernels")]
        if self.lazy_mirror {
            if let Some(h) = m.backing.device_handle() {
                let _g = crate::profile::scope("res.restrict");
                let mut _dp = crate::gpu_dispatch::Probe::new("res.restrict");
                let n_eq = if collapse_rows { rows } else { cols };
                assert_eq!(m.len(), rows * cols, "restrict shape must match resident buffer");
                assert_eq!(1usize << point.len(), n_eq, "point length");
                self.ledger.record_h2d(point.len() * EXT_ELEM_BYTES);
                if let Some(gm) =
                    _dp.attempt(crate::gpu_ntt::restrict_resident_dev_point(&h, point, rows, cols, collapse_rows))
                {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent: true,
                    };
                }
            }
        }
        let eq = crate::resident::reduce::eq_weights_ext(point);
        self.restrict_dev(m, &eq, rows, cols, collapse_rows)
    }

    pub fn product_sum(&mut self, f: &DeviceResident<E>, g: &DeviceResident<E>) -> E {
        let _s = crate::profile::scope("res.product_sum");
        // CENSUS: `res.product_sum` had a device kernel and NO probe at all, so
        // the site was invisible to both the census and the A-set. It is now a
        // declared site (`gpu_dispatch::SITES`).
        #[cfg_attr(not(feature = "cuda_kernels"), allow(unused_mut))]
        let mut _dp = crate::gpu_dispatch::Probe::new("res.product_sum");
        assert_eq!(f.len(), g.len(), "operand length mismatch");
        // Only the scalar crosses either way: the ledger is path-independent.
        self.ledger.record_d2h(EXT_ELEM_BYTES); // just the scalar
        #[cfg(feature = "cuda_kernels")]
        let dev: Option<E> = match (f.backing.device_handle(), g.backing.device_handle()) {
            (Some(hf), Some(hg)) => {
                _dp.attempt(crate::gpu_ntt::product_sum_ext_gpu(&hf, &hg, f.len()))
            }
            _ => None,
        };
        #[cfg(feature = "cuda_kernels")]
        if self.skip_crypto_oracle() {
            if let Some(s) = dev {
                return s;
            }
        }
        // Fallback (an operand without a handle, or the kernel returned `None`):
        // read through the ext materialize so a lazy-absent operand costs a
        // bounded D→H instead of a panic.
        let (mut of, mut og) = (MaterializedExtSecret::empty(), MaterializedExtSecret::empty());
        let s = {
            let fm = self.host_values_ext(f, &mut of);
            let gm = self.host_values_ext(g, &mut og);
            fm.iter().zip(gm).fold(E::zero(), |acc, (&a, &b)| acc + a * b)
        };
        #[cfg(feature = "cuda_kernels")]
        debug_assert!(
            dev.is_none() || dev == Some(s),
            "product_sum: device scalar != host oracle — the resident reduction is \
             not bit-exact with Σ f·g"
        );
        s
    }

    fn eq_host(point: &[E]) -> Vec<E> {
        use rayon::prelude::*;

        const SPLIT_MIN: usize = 10;
        if point.len() < SPLIT_MIN {
            return Self::eq_doubling(point);
        }
        let h = point.len() / 2;
        let (lo, hi) = (Self::eq_doubling(&point[..h]), Self::eq_doubling(&point[h..]));

        let mut out = vec![E::zero(); 1usize << point.len()];
        out.par_chunks_mut(lo.len()).zip(hi.par_iter()).for_each(|(block, &b)| {
            for (o, &a) in block.iter_mut().zip(&lo) {
                *o = a * b;
            }
        });
        out
    }

    fn eq_doubling(point: &[E]) -> Vec<E> {
        use rayon::prelude::*;
        const PAR_MIN: usize = 1 << 12;
        let one = E::from(1u64);
        // `v[0] = 1` is the whole seed; the loop only ever reads `v[..n]`.
        let mut v = vec![one; 1usize << point.len()];
        let mut n = 1usize;
        for &zi in point {
            let om = one - zi;
            let (lo, hi) = v[..2 * n].split_at_mut(n);
            if n >= PAR_MIN {
                lo.par_iter_mut().zip(hi.par_iter_mut()).for_each(|(l, h)| {
                    *h = *l * zi;
                    *l *= om;
                });
            } else {
                for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
                    *h = *l * zi;
                    *l *= om;
                }
            }
            n *= 2;
        }
        v
    }

    pub fn eq_ext_resident(&mut self, point: &[E]) -> DeviceResident<E> {
        // Marked LAZY-ABSENT even on the GPU-free build (the witness ops'
        // idiom): on hardware this output has no mirror at all under the flip,
        // so the laptop marks it that way while still computing the true values
        //: a host read that is not routed through `materialize_ext` /
        // `host_values_ext` then fails HERE, at 2-var dims.
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.eq");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.eq");
        self.ledger.record_h2d(point.len() * EXT_ELEM_BYTES);
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(gm) = _dp.attempt(crate::gpu_ntt::eq_weights_ext_gpu(point)) {
                _dp.hit();
                // Mirror present ⇒ NOT absent. Only the no-oracle branch emits an
                // empty mirror, and then the buffer is marked per `out_absent`.
                let skip = self.skip_crypto_oracle();
                let mirror = if skip { Vec::new() } else { Self::eq_host(point) };
                // (== the outer `absent`: `out_absent()` is false unless lazy,
                // and `skip` is implied by lazy: kept explicit for the reader.)
                let id = self.fresh_id();
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        let v = Self::eq_host(point);
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(v), residency: Residency::Device, id, absent }
    }

    /// Lift a resident BASE buffer into the extension (c0 = value, c1 = 0) so it
    /// can be an operand of an ext sum-check. Device-to-device: no transfer.
    ///
    /// DEVICE PATH (`gpu_ntt::lift_base_to_ext_gpu`): interleaves `(value, 0)` on
    /// the GPU from the operand's resident buffer, so the lifted operand of
    /// `batch_claims` / `hadamard_reduce` carries a device handle (which is what
    /// lets the sum-check that consumes it fold on the GPU).
    ///
    /// This is the ONE crypto-side op that consumes a WITNESS buffer directly
    /// (claim batching lifts `x`, `x2`, `n1_op`, `normed`; the degree-3 hadamard
    /// reduction lifts `silu`/`up`), so the host mirror below reads that witness ,
    /// under lazy mode a full D→H materialize of an O(2ⁿ) forward tensor. The
    /// device lift does not touch the mirror at all: THAT is the transfer the
    /// no-oracle branch removes.
    pub fn lift_ext_resident(&mut self, b: &DeviceResident<B>) -> DeviceResident<E> {
        // See `eq_ext_resident`: lazy-absent on every build, values still real.
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.lift");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.lift");
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(hb) = b.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::lift_base_to_ext_gpu(&hb, b.len())) {
                    _dp.hit();
                    let skip = self.skip_crypto_oracle();
                    // NOTE: `host_values` here is the D→H the device lift removes
                    // once `skip_crypto_oracle` includes `lazy_mirror`.
                    let mirror = if skip {
                        Vec::new()
                    } else {
                        let mut owned = MaterializedSecret::empty();
                        self.host_values(b, &mut owned)
                            .iter()
                            .map(|&x| crate::goldilocks::lift(x))
                            .collect()
                    };
                    // (== the outer `absent`: `out_absent()` is false unless lazy,
                // and `skip` is implied by lazy: kept explicit for the reader.)
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let mut owned = MaterializedSecret::empty();
        let out: Vec<E> =
            self.host_values(b, &mut owned).iter().map(|&x| crate::goldilocks::lift(x)).collect();
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// The host RLC oracle `Σ_i coef_i·buf_i` for [`GpuPipeline::rlc_ext_resident`].
    /// Reads each term through [`GpuPipeline::host_values_ext`], so a term that is
    /// device-only under the lazy flip costs a bounded D→H rather than a panic.
    ///
    /// PARALLEL over the OUTPUT INDEX only. The loop over `terms` stays serial,
    /// so every output element still accumulates its terms in the original
    /// order and no field sum is reassociated: the result is bit-identical, not
    /// merely equal up to associativity. (It would be exactly equal either way
    /// over a prime field, but keeping the contracted axis serial means that
    /// argument does not have to be made.)
    fn rlc_host(&mut self, terms: &[(E, &DeviceResident<E>)], n: usize) -> Vec<E> {
        use rayon::prelude::*;
        const PAR_MIN: usize = 1 << 12;
        let mut out = vec![E::zero(); n];
        for (coef, buf) in terms {
            let mut owned = MaterializedExtSecret::empty();
            let v = self.host_values_ext(buf, &mut owned);
            if n >= PAR_MIN {
                out.par_iter_mut().zip(v.par_iter()).for_each(|(o, &x)| *o += *coef * x);
            } else {
                for (o, &x) in out.iter_mut().zip(v) {
                    *o += *coef * x;
                }
            }
        }
        out
    }

    pub fn rlc_ext_resident(&mut self, terms: &[(E, &DeviceResident<E>)]) -> DeviceResident<E> {
        // See `eq_ext_resident`: lazy-absent on every build, values still real.
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.rlc");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rlc");
        assert!(!terms.is_empty(), "rlc_ext_resident needs at least one term");
        let n = terms[0].1.len();
        for (_, buf) in terms {
            assert_eq!(buf.len(), n, "rlc_ext_resident length mismatch");
        }
        #[cfg(feature = "cuda_kernels")]
        {
            // All-or-nothing: one host-backed term and the whole combination has to
            // run on the host (the kernel reduces device buffers only).
            let handles: Option<Vec<(E, std::sync::Arc<crate::gpu_ntt::GpuMatrix>)>> =
                terms.iter().map(|(c, b)| b.backing.device_handle().map(|h| (*c, h))).collect();
            let dev = handles.as_ref().and_then(|hs| {
                let refs: Vec<(E, &crate::gpu_ntt::GpuMatrix)> =
                    hs.iter().map(|(c, h)| (*c, h.as_ref())).collect();
                crate::gpu_ntt::rlc_ext_gpu(&refs, n)
            });

            let dev = if handles.is_some() { _dp.attempt(dev) } else { dev };
            if let Some(gm) = dev {
                let skip = self.skip_crypto_oracle();
                let mirror = if skip { Vec::new() } else { self.rlc_host(terms, n) };
                // (== the outer `absent`: `out_absent()` is false unless lazy,
                // and `skip` is implied by lazy: kept explicit for the reader.)
                let id = self.fresh_id();
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        let out = self.rlc_host(terms, n);
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// The genuinely-needed D→H boundary: bring a resident ext buffer back to host
    /// (e.g. a final claim vector the transcript must absorb). Pays the full
    /// transfer: callers should only do this for SMALL results, never for the
    /// O(2ⁿ) working set (that is exactly the round-trip the pipeline removes).
    ///
    /// Precondition (2) of the [`GpuPipeline::skip_crypto_oracle`] flip: this used
    /// to read the mirror UNCONDITIONALLY, which under the flip would hand back an
    /// EMPTY vector for an `eq`/`rlc`/`lift` output on hardware. It now routes
    /// through [`GpuPipeline::materialize_ext`], which returns the mirror when
    /// there is one (unchanged, no extra transfer) and otherwise reads the device.
    /// Refuses a plain-`Vec<E>` download under hiding or on `Class::Secret` (CC-43):
    /// private callers use [`GpuPipeline::download_ext_secret`].
    #[track_caller]
    pub fn download_ext(&mut self, d: &DeviceResident<E>) -> Vec<E> {
        assert!(
            !self.hiding && !d.is_secret(),
            "REFUSED materialize_ext plain Vec under hiding or Class::Secret (id {}, hiding={}, secret={}): use download_ext_secret",
            d.id,
            self.hiding,
            d.is_secret(),
        );
        let out = self.materialize_ext_raw_at(d, std::panic::Location::caller());
        self.ledger.record_d2h(d.len() * EXT_ELEM_BYTES);
        out
    }

    /// [`GpuPipeline::download_ext`] for hiding or `Class::Secret` data: the host copy
    /// is zeroed when it drops, also on an early return or a panic unwind (CC-43).
    #[track_caller]
    pub fn download_ext_secret(&mut self, d: &DeviceResident<E>) -> zkml_reduction::wipe::SecretVec<E> {
        let out = self.materialize_ext_secret_at(d, std::panic::Location::caller()).into_secret_vec();
        self.ledger.record_d2h(d.len() * EXT_ELEM_BYTES);
        out
    }

    /// D→H a resident BASE buffer. Models a witness tensor forced back to host at
    /// an op boundary: precisely the residency-breaking round-trip Stage 1
    /// removes (the O(rows·cols) witness activation should never leave the GPU).
    ///
    /// Refuses a plain-`Vec` download under hiding or on `Class::Secret` (CC-43 interim):
    /// private callers use [`GpuPipeline::download_base_secret`].
    #[track_caller]
    pub fn download_base(&mut self, d: &DeviceResident<B>) -> Vec<B> {
        assert!(
            !self.hiding && !d.is_secret(),
            "REFUSED download_base plain Vec under hiding or Class::Secret (id {}, hiding={}, secret={}): use download_base_secret",
            d.id,
            self.hiding,
            d.is_secret(),
        );
        self.download_base_unguarded(d, std::panic::Location::caller())
    }

    /// [`GpuPipeline::download_base`] for hiding or `Class::Secret` data: the host copy
    /// is zeroed when it drops, also on an early return or a panic unwind.
    #[track_caller]
    pub fn download_base_secret(&mut self, d: &DeviceResident<B>) -> zkml_reduction::wipe::SecretVec<B> {
        zkml_reduction::wipe::SecretVec::new(self.download_base_unguarded(d, std::panic::Location::caller()))
    }

    fn download_base_unguarded(&mut self, d: &DeviceResident<B>, loc: &'static std::panic::Location<'static>) -> Vec<B> {
        if d.absent {
            // Keyed inside `materialize_raw_at` (`res.materialize`): do NOT wrap here or
            // the leaf sum double-counts.
            return self.materialize_raw_at(d, loc);
        }
        // KEYED (M0 instrumentation): the D→H copy itself, previously unkeyed.
        let _g = crate::profile::scope("res.download_base");
        self.ledger.record_d2h(d.len() * BASE_ELEM_BYTES);
        d.backing.mirror_unchecked().to_vec()
    }

    pub fn witness_gemm(
        &mut self,
        a: &DeviceResident<B>,
        b: &DeviceResident<B>,
        a_row_vars: usize,
        a_col_vars: usize,
        b_col_vars: usize,
    ) -> DeviceResident<B> {

        self.witness_gemm_scaled(a, b, None, None, a_row_vars, a_col_vars, b_col_vars)
    }

    pub fn witness_gemm_scaled(
        &mut self,
        a: &DeviceResident<B>,
        b: &DeviceResident<B>,
        s_a: Option<u32>,
        s_b: Option<u32>,
        a_row_vars: usize,
        a_col_vars: usize,
        b_col_vars: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.witness_gemm");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.witness_gemm");
        assert_eq!(a.len(), 1usize << (a_row_vars + a_col_vars), "witness_gemm: a shape");
        assert_eq!(b.len(), 1usize << (a_col_vars + b_col_vars), "witness_gemm: b shape");
        // Scales are only consumed by the resident device GEMM (below); the default
        // GPU-free build uses the host oracle engine and ignores them (it re-derives
        // the grid with `to_small_ints`), so the output is byte-identical either way.
        #[cfg(not(feature = "cuda_kernels"))]
        let _ = (s_a, s_b);

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(ah), Some(bh)) = (a.backing.device_handle(), b.backing.device_handle()) {
                let (m, k, n) = (1usize << a_row_vars, 1usize << a_col_vars, 1usize << b_col_vars);
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::ozaki_gemm_recombine_resident_dev(&ah, &bh, s_a, s_b, m, k, n)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let (mut oa, mut ob) = (MaterializedSecret::empty(), MaterializedSecret::empty());
        let am = Matrix::new(self.host_values(a, &mut oa).to_vec(), a_row_vars, a_col_vars);

        let b_host: &[B] = self.host_values(b, &mut ob);
        let bm = || Matrix::new(b_host.to_vec(), a_col_vars, b_col_vars);
        // **LEVER A: `to_small_ints(B)` HOISTED OFF THE PER-CALL PATH.** See
        // [`GpuPipeline::b_small_ints`]. `None` = not retained (first sight, or
        // past the cap); the call below then does exactly what it always did.
        let b_small = self.b_small_ints(b.id, b_host);
        // `ZKML_OZAKI_STATS=1`: THE LIMB COUNT, READ RATHER THAN INFERRED. `l_a`
        // and `l_b` decide how many `int8×int8→int32` WMMA launches this GEMM
        // costs (`l_a·l_b`, one per limb pair: the double loop in
        // `cuda/ozaki_operand_planes.cu`), and until this line nothing in the tree
        // printed them for the resident path. Same operands, same scale policy and
        // the same `balanced_limb_count_exact` the decompose itself uses, so this
        // is the number `res.witness_gemm`'s seconds are made of: not a
        // projection off the `[OPERAND-EDGE]` bit widths.
        //
        // HOST-SIDE reading: it reports what the operands WOULD decompose to under
        // `s_a`/`s_b`. The host-rebuild fallback below does not in fact honor them
        // (`ozaki_gemm_recombine_resident` re-probes with `decompose_operand_auto`),
        // which is exactly the gap the `src` tag makes visible when both arms print.
        if crate::ozaki_grad::stats_enabled() {
            let (l_a, bits_a) = crate::ozaki_grad::operand_limbs(&am.evals, s_a);
            let (l_b, bits_b) = crate::ozaki_grad::operand_limbs(b_host, s_b);
            crate::ozaki_grad::report_gemm_limbs(
                "host",
                1usize << a_row_vars,
                1usize << a_col_vars,
                1usize << b_col_vars,
                s_a,
                s_b,
                l_a,
                l_b,
                Some(bits_a),
                Some(bits_b),
            );
        }

        let t_mm = std::time::Instant::now();

        let c = if std::env::var("ZKML_WITNESS_FIELD_GEMM").as_deref() == Ok("1") {
            matmul_field(&am, &bm())
        } else if let Some(sm) = &b_small {
            // Cached B: the scan is already paid. Same function, same bytes, so
            // the product is the one the uncached arm below would have produced.
            crate::matmul::matmul_int_pre(&am, &sm.0, sm.1, sm.2, b_col_vars)
                .unwrap_or_else(|| matmul_field(&am, &bm()))
        } else {
            let bm = bm();
            crate::matmul::matmul_int(&am, &bm).unwrap_or_else(|| matmul_field(&am, &bm))
        };
        crate::profile::hist(
            "gemm.host.ns [bucket=M_vars<<12|K_vars<<6|N_vars, work=ns]",
            ((a_row_vars as u64) << 12) | ((a_col_vars as u64) << 6) | b_col_vars as u64,
            t_mm.elapsed().as_nanos(),
        );
        // Device-to-device: operands resident, output resident: no bus traffic.
        let id = self.fresh_id();

        #[cfg(feature = "cuda_kernels")]
        {
            // TRUE device-only path (task 16): when BOTH operands are already
            // resident, consume their device buffers DIRECTLY: decompose to int8
            // planes ON DEVICE and GEMM+recombine, WITHOUT rebuilding `am/bm` from
            // the host mirror or re-uploading. Closes the partial-residency gap:
            // previously every GEMM re-uploaded its operands from the mirror, so the
            // "resident" spine still crossed the bus each op. Scales `None/None` =
            // off-grid (≤9 balanced-residue limbs each, always correct); threading
            // the known fp8/activation scales `Some(s)` for the 1-limb forward fast
            // path is the follow-up. The mirror `c` stays the bit-exact oracle.
            let (m, k, n) = (1usize << a_row_vars, 1usize << a_col_vars, 1usize << b_col_vars);
            if let (Some(ah), Some(bh)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::ozaki_gemm_recombine_resident_dev(&ah, &bh, s_a, s_b, m, k, n)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: c.evals },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }

            if let Some(gm) =
                _dp.attempt_fallback(crate::ozaki_grad::ozaki_gemm_recombine_resident(&am, &bm()))
            {
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: c.evals },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        DeviceResident { backing: Backing::Host(c.evals), residency: Residency::Device, id, absent }
    }

    /// On-device product sum-check over two RESIDENT extension operands (the
    /// `witness → operand-build → sum-check` chain's reduction stage). Runs the
    /// real [`prove_ext`] protocol on the resident operands; the O(2ⁿ) operands
    /// are folded IN PLACE on the device across rounds and never leave. The ONLY
    /// bus traffic is the transcript exchange: each round emits one round-poly
    /// (3 GF(p²) out, D→H) and absorbs one challenge (1 GF(p²) in, H→D). The
    /// returned proof + point are bit-identical to calling `prove_ext` directly,
    /// so the standard verifier accepts unchanged (the Stage-3 gate checks this).
    pub fn sumcheck_resident(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
    ) -> ResidentSumcheck {
        let _g = crate::profile::scope("res.sumcheck");
        if let Some((claimed_sum, proof, point, f_final, g_final)) = crate::gpu1to1_hook_t!(
            K3,
            "HK3c:k3.res2",
            transcript,
            crate::gpu1to1::k3::hook_sumcheck_resident(f, g, transcript)
        ) {
            let r = ResidentSumcheck { claimed_sum, proof, point, f_final, g_final };
            for _ in 0..r.point.len() {
                self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
                self.ledger.record_h2d(EXT_ELEM_BYTES);
            }
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        debug_assert_eq!(1usize << n, f.len(), "power-of-two length");
        // Stage 3: when BOTH operands are truly device-resident, fold them in place
        // on the GPU (`sc_init_dev` + the resident round/fold loop): the O(2ⁿ)
        // operands never cross the bus, only the transcript scalars do. The device
        // sum-check is bit-identical to `prove_ext` (same round-poly + Fiat–Shamir),
        // so the returned proof drives the ordinary verifier unchanged.
        #[cfg(feature = "cuda_kernels")]
        {
            // ARITY-0 FLOOR. `sc_run_from_ctx` initialises `claimed_sum = 0` and
            // runs `n` rounds, so at `n == 0` it never enters the loop and returns
            // 0: while `prove_ext` special-cases arity 0 and returns f[0]·g[0]
            // (the weight-gradient matmul contracting over a single row). The
            // finals agree; only the claim differs, so this is a completeness
            // break rather than a soundness hole, but it is REACHABLE here: unlike
            // `prove_ext_accel`, this dispatch had no length floor. Found by the
            // GPU-free model (`sumcheck2_resident_model_zero_var_diverges_from_prove_ext`).
            if n > 0 {
            if let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) {
                let (claimed_sum, proof, point, f_final, g_final) =
                    crate::gpu_ntt::sumcheck_resident_dev(&hf, &hg, f.len(), transcript);

                _dp.hit();
                for _ in 0..n {
                    self.ledger.record_d2h(3 * EXT_ELEM_BYTES); // round-poly out
                    self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
                }
                return ResidentSumcheck { claimed_sum, proof, point, f_final, g_final };
            }
            }
        }
        // NO `.to_vec()`. `host_values_ext` returns a slice borrowed from `d` and
        // `owned`, NOT from `self`: so two of them coexist and `prove_ext` (which
        // copies its operands anyway, to fold them) can read the mirrors in place.
        // The copies these two lines used to make were pure waste: 2·2ⁿ extension
        // elements per call, 788 calls per training step.
        let (mut of, mut og) = (MaterializedExtSecret::empty(), MaterializedExtSecret::empty());
        let fv = self.host_values_ext(f, &mut of);
        let gv = self.host_values_ext(g, &mut og);
        let (claimed_sum, proof, point, f_final, g_final) = prove_ext(fv, gv, transcript);
        // Only the transcript scalars cross the bus, once per round.
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES); // round-poly out
            self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
        }
        ResidentSumcheck { claimed_sum, proof, point, f_final, g_final }
    }

    /// Device form of the batched sum-check seam: the claimed sums come from the
    /// device (only scalars reach the host), the round loop reads the resident
    /// operands, no operand is downloaded. `None` before any transcript write when
    /// an operand is not a resident device buffer; a device failure after that
    /// aborts by name (the transcript has moved, no host resume exists).
    #[cfg(feature = "cuda_kernels")]
    fn sumcheck_batch_dev(
        &mut self,
        fs: &[&DeviceResident<E>],
        gs: &[&DeviceResident<E>],
        n: usize,
        transcript: &mut Transcript,
    ) -> Option<(Vec<E>, crate::sumcheck_ext::BatchInstancesExtProof)> {
        use crate::gpu1to1::{k2::Class, mirror::DevView};
        let len = 1usize << n;
        if n < 1 || !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::K3) {
            return crate::gpu1to1::portdev::refuse(0).map(|()| unreachable!());
        }
        let mut hs = Vec::with_capacity(2 * fs.len());
        for d in fs.iter().chain(gs) {
            if d.len() != len {
                return crate::gpu1to1::portdev::refuse(1).map(|()| unreachable!());
            }
            match d.backing.device_handle() {
                Some(h) if h.len_u64() == crate::gpu1to1::core::EXT_D * len => hs.push(h),
                _ => return crate::gpu1to1::portdev::refuse(2).map(|()| unreachable!()),
            }
        }
        let m = fs.len();
        let (fp, gp): (Vec<usize>, Vec<usize>) =
            (hs[..m].iter().map(|h| h.dev_ptr() as usize).collect(), hs[m..].iter().map(|h| h.dev_ptr() as usize).collect());
        // Operands come from stream-0 kernels (rlc_eq_resident, lift_ext_resident): stream order covers the dot.
        let sums = match crate::gpu1to1::k3::dot_sums_dev(&fp, &gp, len) {
            Ok(v) => v,
            Err(_) => {
                let _ = crate::gpu1to1::k3::clear_pending_error();
                if let Err(msg) = crate::gpu1to1::portdev::setup_fallback_ok() {
                    drop(hs);
                    panic!("{msg}");
                }
                return crate::gpu1to1::portdev::refuse(3).map(|()| unreachable!());
            }
        };
        transcript.absorb_ext_slice(&sums);
        let alpha = crate::goldilocks::challenge_goldilocks2(transcript);
        let mut powers = Vec::with_capacity(m);
        let mut pw = <E as ark_ff::One>::one();
        for _ in 0..m {
            powers.push(pw);
            pw *= alpha;
        }
        crate::gpu1to1::trace::mark("HK3b:k3.batch", &*transcript);
        let view = |h: &std::sync::Arc<crate::gpu_ntt::GpuMatrix>| {
            let c = if h.is_secret() { Class::Secret } else { Class::Persist };
            DevView::from_raw(h.dev_ptr() as usize, len, c)
        };
        let (fvw, gvw): (Vec<_>, Vec<_>) = (hs[..m].iter().map(view).collect(), hs[m..].iter().map(view).collect());
        let r = {
            let mut f2 = crate::gpu1to1::k3::fs2(transcript);
            crate::gpu1to1::k3::prove2_batched_dev(&fvw, &gvw, &powers, &mut f2)
        };
        match r {
            Ok((round_polys, point, f_finals, g_finals)) => {
                for _ in 0..n {
                    self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
                    self.ledger.record_h2d(EXT_ELEM_BYTES);
                }
                crate::gpu1to1::portdev::SEAM_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(hs);
                Some((point, crate::sumcheck_ext::BatchInstancesExtProof { round_polys, f_finals, g_finals }))
            }
            Err(crate::gpu1to1::k3::PdErr::Setup(e)) => {
                // Sums and alpha are absorbed, no round message is: under `open` the host loop
                // continues; every private profile aborts by name with fixed text (no host copy).
                if let Err(msg) = crate::gpu1to1::portdev::setup_fallback_ok() {
                    drop(hs);
                    panic!("{msg}");
                }
                crate::gpu1to1::portdev::fell_back("setup", &format!("{e:?}"));
                let (mut fv, mut gv) = (Vec::with_capacity(m), Vec::with_capacity(m));
                for (f, g) in fs.iter().zip(gs) {
                    let (mut of, mut og) = (MaterializedExtSecret::empty(), MaterializedExtSecret::empty());
                    fv.push(self.host_values_ext(f, &mut of).to_vec());
                    gv.push(self.host_values_ext(g, &mut og).to_vec());
                }
                let fv = zkml_reduction::wipe::SecretCols::new(fv);
                let gv = zkml_reduction::wipe::SecretCols::new(gv);
                drop(hs);
                Some(crate::sumcheck_ext::prove_batch_instances_host_tail(fv.as_slice(), gv.as_slice(), &powers, transcript))
            }
            Err(crate::gpu1to1::k3::PdErr::Run(e)) => {
                panic!("port device batch sum-check failed after round 0 reached the transcript: {e:?}")
            }
        }
    }

    /// Masked product sum-check (MSC form D, spec 11.6 (d)) over 2 device-resident
    /// operands: new entry, the hooks and the unmasked path stay as they are. The
    /// operands must be device-resident (device-first: no host fallback).
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck_resident_masked(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> crate::gpu_ntt::MaskedRun {
        let _g = crate::profile::scope("res.sumcheck_masked");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_masked");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) else {
            panic!("masked sum-check: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck_resident_dev_masked(&hf, &hg, f.len(), transcript, effs, pre);
        _dp.hit();
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        run
    }

    /// MPORT-R: [`Self::sumcheck_resident_masked`] with a mask degree per round (`effs[j]` has
    /// `d'_j + 1` coefficients). Same residency rule; refused by name on a bad degree table.
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck_resident_masked_d(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> Result<crate::gpu_ntt::MaskedRunD, String> {
        let _g = crate::profile::scope("res.sumcheck_masked");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_masked");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) else {
            panic!("masked sum-check: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck_resident_dev_masked_d(&hf, &hg, f.len(), transcript, effs, pre)?;
        _dp.hit();
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        Ok(run)
    }

    /// PORTMM: [`Self::sumcheck_resident_masked_d`] for an activation x activation unit
    /// (scores_mm, av_mm): both closing values `f_final` and `b_final` come back (public
    /// operands of a port unit, masked by the caller). No host fallback.
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck_resident_masked_open_d(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> Result<crate::gpu_ntt::MaskedRunD, String> {
        let _g = crate::profile::scope("res.sumcheck_masked_open");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_masked");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) else {
            panic!("masked sum-check: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck_resident_dev_masked_open_d(&hf, &hg, f.len(), transcript, effs, pre)?;
        _dp.hit();
        for d in &run.degs {
            self.ledger.record_d2h((d + 2) * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        self.ledger.record_d2h(2 * EXT_ELEM_BYTES);
        Ok(run)
    }

    /// P-CLAIM-78 (hadamard arm): the masked THREE-operand device round for `eq * a * b`, the
    /// masked twin of [`Self::sumcheck3_resident`]. `eq` is its own operand (never folded into
    /// one). `effs[j]` has `d'_j + 1` coefficients, `3 <= d'_j <= 7` (hadamard atoms 3, 4, 4).
    /// The closing values of `a` and `b` come back only when `open` opens them. No host
    /// fallback: operands that are not device-resident panic, a bad degree table is refused
    /// by name before any device work.
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck3_resident_masked_d(
        &mut self,
        f_eq: &DeviceResident<E>,
        a: &DeviceResident<E>,
        b: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        open: crate::gpu_ntt::Sc3Open,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> Result<crate::gpu_ntt::MaskedRunD, String> {
        let _g = crate::profile::scope("res.sumcheck3_masked");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck3_masked");
        assert_eq!(f_eq.len(), a.len(), "masked sum-check3 operand length mismatch");
        assert_eq!(f_eq.len(), b.len(), "masked sum-check3 operand length mismatch");
        let n = f_eq.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(he), Some(ha), Some(hb)) =
            (f_eq.backing.device_handle(), a.backing.device_handle(), b.backing.device_handle())
        else {
            panic!("masked sum-check3: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck3_resident_dev_masked_d(&he, &ha, &hb, f_eq.len(), transcript, effs, open, pre)?;
        _dp.hit();
        for d in &run.degs {
            self.ledger.record_d2h((d + 2) * EXT_ELEM_BYTES); // h_j(0..=d') and mu0
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        Ok(run)
    }

    pub fn sumcheck_batch_instances_resident(
        &mut self,
        fs: &[&DeviceResident<E>],
        gs: &[&DeviceResident<E>],
        transcript: &mut Transcript,
    ) -> (Vec<E>, crate::sumcheck_ext::BatchInstancesExtProof) {
        let _g = crate::profile::scope("res.sumcheck_batch");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_batch");
        assert_eq!(fs.len(), gs.len(), "batched sum-check instance count mismatch");
        assert!(!fs.is_empty(), "at least one instance");
        let n = fs[0].len().trailing_zeros() as usize;
        #[cfg(feature = "cuda_kernels")]
        if crate::gpu1to1::portdev::portdev_on(1) {
            if let Some(out) = self.sumcheck_batch_dev(fs, gs, n, transcript) {
                return out;
            }
        }
        for (f, g) in fs.iter().zip(gs) {
            assert_eq!(f.len(), g.len(), "instance operand length mismatch");
            assert_eq!(f.len(), 1usize << n, "all instances share arity");
        }
        let mut fv_raw: Vec<Vec<E>> = Vec::with_capacity(fs.len());
        let mut gv_raw: Vec<Vec<E>> = Vec::with_capacity(gs.len());
        let r_dl = crate::nvtx::range("sb.download");
        for (f, g) in fs.iter().zip(gs) {
            let (mut of, mut og) = (MaterializedExtSecret::empty(), MaterializedExtSecret::empty());
            fv_raw.push(self.host_values_ext(f, &mut of).to_vec());
            gv_raw.push(self.host_values_ext(g, &mut og).to_vec());
        }
        let fv = zkml_reduction::wipe::SecretCols::new(fv_raw);
        let gv = zkml_reduction::wipe::SecretCols::new(gv_raw);
        drop(r_dl);
        let r_pv = crate::nvtx::range("sb.prove");
        let out = crate::sumcheck_ext::prove_batch_instances_ext(fv.as_slice(), gv.as_slice(), transcript);
        drop(r_pv);
        // ONE round loop for all m instances: the α-combined round poly out, the
        // shared challenge in. That the bus traffic no longer scales with m is
        // the same fact as the walk saving.
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        out
    }

    pub fn sumcheck3_resident(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        h: &DeviceResident<E>,
        transcript: &mut Transcript,
    ) -> ResidentSumcheck3 {
        let _s = crate::profile::scope("res.sumcheck3");
        if let Some((claimed_sum, proof, point, f_final, g_final, h_final)) = crate::gpu1to1_hook_t!(
            K3,
            "HK3d:k3.res3",
            transcript,
            crate::gpu1to1::k3::hook_sumcheck3_resident(f, g, h, transcript)
        ) {
            let r = ResidentSumcheck3 { claimed_sum, proof, point, f_final, g_final, h_final };
            for _ in 0..r.point.len() {
                self.ledger.record_d2h(4 * EXT_ELEM_BYTES);
                self.ledger.record_h2d(EXT_ELEM_BYTES);
            }
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck3");
        assert_eq!(f.len(), g.len(), "sum-check3 operand length mismatch");
        assert_eq!(f.len(), h.len(), "sum-check3 operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        debug_assert_eq!(1usize << n, f.len(), "power-of-two length");
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(hf), Some(hg), Some(hh)) =
                (f.backing.device_handle(), g.backing.device_handle(), h.backing.device_handle())
            {
                // `None` only on a device-init failure, i.e. before the transcript
                // has been touched: so the host fallback below is still sound.
                if let Some((claimed_sum, proof, point, f_final, g_final, h_final)) = _dp.attempt(crate::gpu_ntt::sumcheck3_resident_dev(&hf, &hg, &hh, f.len(), transcript)) {
                    _dp.hit();
                    for _ in 0..n {
                        self.ledger.record_d2h(4 * EXT_ELEM_BYTES); // degree-3 round-poly out
                        self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
                    }
                    return ResidentSumcheck3 {
                        claimed_sum,
                        proof,
                        point,
                        f_final,
                        g_final,
                        h_final,
                    };
                }
            }
        }
        // As in `sumcheck_resident`: three needless copies of the operands, and
        // `prove3_ext` copies them again to fold. See the note there.
        let (mut of, mut og, mut oh) = (
            MaterializedExtSecret::empty(),
            MaterializedExtSecret::empty(),
            MaterializedExtSecret::empty(),
        );
        let fv = self.host_values_ext(f, &mut of);
        let gv = self.host_values_ext(g, &mut og);
        let hv = self.host_values_ext(h, &mut oh);
        let (claimed_sum, proof, point, f_final, g_final, h_final) =
            crate::sumcheck_ext::prove3_ext(fv, gv, hv, transcript);
        for _ in 0..n {
            self.ledger.record_d2h(4 * EXT_ELEM_BYTES); // degree-3 round-poly out
            self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
        }
        ResidentSumcheck3 { claimed_sum, proof, point, f_final, g_final, h_final }
    }

    /// On-device layer-boundary cast: quantize a resident base activation to the
    /// target format (the now-integer `cast_values`, Stage 2) and re-embed as a
    /// resident base operand for the next matmul. Device-to-device: no transfer.
    /// Returns the resident re-embedded operand and the quantized values (for the
    /// bit-exact gate against the production `cast_values`).
    pub fn cast_resident<T>(&mut self, c: &DeviceResident<B>, frac_bits: u32) -> (DeviceResident<B>, Vec<T>)
    where
        T: crate::dyadic::Dyadic,
    {
        self.cast_resident_scaled::<T>(c, frac_bits, frac_bits)
    }

    pub fn cast_resident_scaled<T>(
        &mut self,
        c: &DeviceResident<B>,
        wide_frac: u32,
        target_frac: u32,
    ) -> (DeviceResident<B>, Vec<T>)
    where
        T: crate::dyadic::Dyadic,
    {
        let frac_bits = wide_frac;
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.cast");
        if let Some(r) = crate::gpu1to1_hook!(
            A8,
            "H33d:a8.cast",
            crate::gpu1to1::a8::hook_cast::<T>(self, c, wide_frac, target_frac, absent)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.cast");

        if self.lazy_mirror {
            self.ledger.record_h2d(c.len() * BASE_ELEM_BYTES);
        }

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            // The cast quantize has no device kernel yet: it MUST see real host
            // values, so a lazy-absent input is brought back here (one bounded D→H).
            let mut owned = MaterializedSecret::empty();
            let mirror = self.host_values(c, &mut owned);
            if !mirror.is_empty() {
                // A1: the CHECKED cast. `cast_values` aliases silently when the
                // declared frac is not the dataflow's (cap 64 is a no-op over
                // Goldilocks); this panics instead. See
                // `cast::cast_values_checked` for why the cap is only a
                // statistical net and the real barrier is `crate::scale`.
                let q: Vec<T> = crate::cast::cast_values_scaled_checked::<B, T>(mirror, wide_frac, target_frac)
                    .unwrap_or_else(|e| panic!("cast_resident: declared frac {frac_bits} does not decode this buffer ({e:?}) — the frac is not the dataflow's"));
                let reembed: Vec<B> = crate::backend::conv_map(&q, |&v| v.to_field::<B>());
                let u: Vec<u64> = crate::backend::conv_to_u64(&reembed);
                if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&u) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return (
                        DeviceResident {
                            backing: Backing::Device {
                                handle: std::sync::Arc::new(gm),
                                mirror: Vec::new(),
                            },
                            residency: Residency::Device,
                            id,
                            absent,
                        },
                        q,
                    );
                }
            }
        }
        let mut owned = MaterializedSecret::empty();
        let hv = self.host_values(c, &mut owned);
        crate::scale::trace_cast_site(hv, frac_bits);
        let q: Vec<T> = crate::cast::cast_values_scaled_checked::<B, T>(hv, wide_frac, target_frac)
            .unwrap_or_else(|e| panic!("cast_resident: declared frac {frac_bits} does not decode this buffer ({e:?}) — the frac is not the dataflow's{}", crate::scale::cast_site_diagnosis(hv, frac_bits, &e)));
        let reembed: Vec<B> = q.iter().map(|&v| v.to_field::<B>()).collect();
        let id = self.fresh_id();
        (DeviceResident { backing: Backing::Host(reembed), residency: Residency::Device, id, absent }, q)
    }

    pub fn cast_resident_blocked<T>(
        &mut self,
        c: &DeviceResident<B>,
        wide_frac: u32,
        fracs: &[u32],
        block: usize,
        tensor_frac: u32,
    ) -> (DeviceResident<B>, Vec<T>)
    where
        T: crate::dyadic::Dyadic,
    {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.cast");
        if let Some(r) = crate::gpu1to1_hook!(
            A2a,
            "H38:a2a.cast_blocked",
            crate::gpu1to1::a2a::hook_cast_blocked::<T>(self, c, wide_frac, fracs, block, tensor_frac, absent)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.cast");
        let mut owned = MaterializedSecret::empty();
        let hv = self.host_values(c, &mut owned);
        crate::scale::trace_cast_site(hv, wide_frac);
        let q: Vec<T> = crate::cast::cast_values_blocked_checked::<B, T>(hv, wide_frac, fracs, block)
            .unwrap_or_else(|e| {
                panic!(
                    "cast_resident_blocked: declared frac {wide_frac} does not decode this \
                     buffer ({e:?}) — the frac is not the dataflow's{}",
                    crate::scale::cast_site_diagnosis(hv, wide_frac, &e)
                )
            });
        let reembed: Vec<B> =
            crate::cast::blocked_operand_field::<B, T>(&q, fracs, block, tensor_frac);
        let id = self.fresh_id();

        if self.lazy_mirror {
            self.ledger.record_h2d(reembed.len() * BASE_ELEM_BYTES); // real upload
        }
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            let u: Vec<u64> = crate::backend::conv_to_u64(&reembed);
            if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&u) {
                _dp.hit();
                return (
                    DeviceResident {
                        backing: Backing::Device {
                            handle: std::sync::Arc::new(gm),
                            mirror: Vec::new(),
                        },
                        residency: Residency::Device,
                        id,
                        absent,
                    },
                    q,
                );
            }
        }
        (
            DeviceResident { backing: Backing::Host(reembed), residency: Residency::Device, id, absent },
            q,
        )
    }

    pub fn adopt_resident_base(&mut self, out: Vec<B>) -> DeviceResident<B> {
        self.adopt_marked(out, false)
    }

    /// [`GpuPipeline::adopt_resident_base`] for an op whose DEVICE path emits no
    /// mirror: on hardware the adopted buffer would be absent, so the laptop marks
    /// it that way too and the GPU-free suite gates the conversion (see
    /// [`DeviceResident::absent`]).
    /// [`Self::adopt_device`] for an ext buffer (`2 n` interleaved u64), as
    /// `upload_ext` leaves it: device handle plus the full host mirror.
    #[cfg(feature = "cuda_kernels")]
    pub fn adopt_device_ext(&mut self, h: crate::gpu_ntt::GpuMatrix, mirror: Vec<E>) -> DeviceResident<E> {
        let id = self.fresh_id();
        DeviceResident {
            backing: Backing::Device { handle: std::sync::Arc::new(h), mirror },
            residency: Residency::Device,
            id,
            absent: false,
        }
    }

    fn adopt_marked(&mut self, out: Vec<B>, absent: bool) -> DeviceResident<B> {
        let _g = crate::profile::scope("res.adopt");
        // In LAZY mode this is a genuine host→device upload (the op computed on
        // the host because it has no device kernel), so record it: otherwise the
        // ledger silently stops being a residency proof exactly in the mode whose
        // whole point is bus discipline. Non-lazy accounting is unchanged: there
        // the adopt models a device kernel writing its result in place.
        if self.lazy_mirror {
            self.ledger.record_h2d(out.len() * BASE_ELEM_BYTES);
        }
        let id = self.fresh_id();
        let hiding = self.hiding;
        #[cfg(feature = "cuda_kernels")]
        if let Some(m) = crate::gpu1to1_hook!(K2, "H35:k2.adopt", crate::gpu1to1::k2::hook_adopt(&out)) {
            let backing = Backing::Device { handle: std::sync::Arc::new(m), mirror: out };
            let mut d = DeviceResident { backing, residency: Residency::Device, id, absent };
            if hiding {
                d.mark_secret();
            }
            return d;
        }

        let backing = if hiding || crate::backend::host_par_conv() {
            back_base_owned(out, hiding)
        } else {
            back_base(&out, false)
        };
        let mut d = DeviceResident { backing, residency: Residency::Device, id, absent };
        if hiding {
            d.mark_secret();
        }
        d
    }

    #[cfg(feature = "cuda_kernels")]
    pub fn adopt_device(&mut self, h: crate::gpu_ntt::GpuMatrix, mirror: Vec<B>, absent: bool) -> DeviceResident<B> {
        let id = self.fresh_id();
        DeviceResident {
            backing: Backing::Device { handle: std::sync::Arc::new(h), mirror },
            residency: Residency::Device,
            id,
            absent,
        }
    }
}

impl GpuPipeline {
    /// On-device transpose of a resident base matrix (`rows × cols` row-major →
    /// `cols × rows`). Device-to-device: no transfer. Models the operand
    /// transpose the backward matmuls need (`xᵀ`, `Wᵀ`); on hardware it is an
    /// access-pattern rewrite, the buffer never leaves the GPU.
    pub fn transpose_resident(&mut self, m: &DeviceResident<B>, rows: usize, cols: usize) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(m.len(), rows * cols, "transpose shape");
        let _g = crate::profile::scope("res.transpose");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.transpose");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_transpose_dev(&h, rows, cols)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let mut om = MaterializedSecret::empty();
        let src = self.host_values(m, &mut om);
        let mut out = vec![B::zero(); rows * cols];
        Self::transpose_host(src, &mut out, rows, cols);
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    fn transpose_host(src: &[B], out: &mut [B], rows: usize, cols: usize) {
        use rayon::prelude::*;

        const TILE: usize = 64;
        const PAR_MIN: usize = 1 << 12;
        let body = |c0: usize, dst: &mut [B]| {
            // `dst` is the output rows `[c0, c0 + nc)`, contiguous, each `rows`
            // long. The inner loop runs over `c` so the SOURCE read is
            // sequential; the destination writes land in `nc ≤ TILE` distinct
            // lines, and the `r0` tiling is what keeps those lines resident
            // across the whole row block instead of evicting them `rows` times.
            let nc = dst.len() / rows;
            for r0 in (0..rows).step_by(TILE) {
                let r1 = (r0 + TILE).min(rows);
                for r in r0..r1 {
                    let base = r * cols + c0;
                    for c in 0..nc {
                        dst[c * rows + r] = src[base + c];
                    }
                }
            }
        };
        if rows * cols >= PAR_MIN {
            out.par_chunks_mut(TILE * rows).enumerate().for_each(|(t, dst)| body(t * TILE, dst));
        } else {
            body(0, out);
        }
    }

    /// On-device SGD master update `w_new = w − lr·grad` (field arithmetic on the
    /// fp32-master representation: the underflow-safe update). Device-to-device,
    /// no transfer: the master, the gradient, and the updated master all stay
    /// resident across the step. Consumes handles by reference.
    pub fn sgd_update(&mut self, w: &DeviceResident<B>, grad: &DeviceResident<B>, lr: B) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(w.len(), grad.len(), "sgd_update shape mismatch");
        let _g = crate::profile::scope("res.sgd");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sgd");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hw), Some(hg)) = (w.backing.device_handle(), grad.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_sgd_dev(&hw, &hg, lr, w.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out: Vec<B> =
            {
            let (mut ow, mut og) = (MaterializedSecret::empty(), MaterializedSecret::empty());
            let wm = self.host_values(w, &mut ow).to_vec();
            let gm = self.host_values(grad, &mut og);
            wm.iter().zip(gm).map(|(&a, &g)| a - lr * g).collect()
        };
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }
}

// ===========================================================================
// Resident MLP NON-SPINE ops (arch §4): the elementwise / lookup / norm
// computations that sit BETWEEN the spine projection GEMMs in a faithful SwiGLU
// MLP block. Composed by `crate::resident::mlp::block` to run a whole MLP block
// device-to-device. Each mirrors the `transpose_resident`/`sgd_update` pattern:
// the CPU mirror (the bit-exact oracle) always runs via the `resident::mlp::ops`
// reference (== the `.cu` kernel byte-for-byte); under `cuda_kernels`, when the
// operands are truly device-resident, the op ALSO runs on the device kernel and
// keeps the O(2ⁿ) result RESIDENT (`Backing::Device`) so the next op consumes it
// in place. NONE record bus traffic: the tensors never cross PCIe. The only
// host inputs are the arch-sanctioned O(seq) scalars (rmsnorm `rf`/`coef`) and
// the gather `perm` (modeled as on-device leading-bit index extraction from the
// resident operand), NOT the O(2ⁿ) buffers the residency invariant forbids.
impl GpuPipeline {

    pub fn hadamard_resident(&mut self, a: &DeviceResident<B>, b: &DeviceResident<B>) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(a.len(), b.len(), "hadamard_resident shape mismatch");
        let _g = crate::profile::scope("res.hadamard");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.hadamard");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(ha), Some(hb)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_hadamard_dev(&ha, &hb, a.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out = {
            let (mut oa, mut ob) = (MaterializedSecret::empty(), MaterializedSecret::empty());
            let am = self.host_values(a, &mut oa).to_vec();
            crate::resident::mlp::ops::hadamard_ref(&am, self.host_values(b, &mut ob))
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(ha), Some(hb)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_hadamard_dev(&ha, &hb, a.len())) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    pub fn add_resident(&mut self, a: &DeviceResident<B>, b: &DeviceResident<B>) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(a.len(), b.len(), "add_resident shape mismatch");
        let _g = crate::profile::scope("res.add");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.add");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(ha), Some(hb)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_add_dev(&ha, &hb, a.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out: Vec<B> =
            {
            let (mut oa, mut ob) = (MaterializedSecret::empty(), MaterializedSecret::empty());
            let am = self.host_values(a, &mut oa).to_vec();
            am.iter().zip(self.host_values(b, &mut ob)).map(|(&x, &y)| x + y).collect()
        };
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// The d-hadamard (VJP of `h = silu ⊙ up`): returns the two resident
    /// gradients `(grad_silu = grad_h ⊙ up, grad_up = grad_h ⊙ silu)`.
    /// Device-to-device, no transfer.
    pub fn dmul_resident(
        &mut self,
        grad_h: &DeviceResident<B>,
        up: &DeviceResident<B>,
        silu: &DeviceResident<B>,
    ) -> (DeviceResident<B>, DeviceResident<B>) {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.dmul");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.dmul");
        let n = grad_h.len();

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hh), Some(hu), Some(hs)) =
                (grad_h.backing.device_handle(), up.backing.device_handle(), silu.backing.device_handle())
            {
                if let Some((dgs, dgu)) = _dp.attempt(crate::gpu_ntt::resident_dmul_dev(&hh, &hu, &hs, n)) {
                    _dp.hit();
                    let (id_s, id_u) = (self.fresh_id(), self.fresh_id());
                    return (
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgs), mirror: Vec::new() },
                            residency: Residency::Device,
                            id: id_s,
                            absent,
                        },
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgu), mirror: Vec::new() },
                            residency: Residency::Device,
                            id: id_u,
                            absent,
                        },
                    );
                }
            }
        }
        let (gs, gu) =
            {
            let (mut oh, mut ou, mut os) = (MaterializedSecret::empty(), MaterializedSecret::empty(), MaterializedSecret::empty());
            let hm = self.host_values(grad_h, &mut oh).to_vec();
            let um = self.host_values(up, &mut ou).to_vec();
            crate::resident::mlp::ops::dmul_ref(&hm, &um, self.host_values(silu, &mut os))
        };
        let (id_s, id_u) = (self.fresh_id(), self.fresh_id());
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(hh), Some(hu), Some(hs)) =
                (grad_h.backing.device_handle(), up.backing.device_handle(), silu.backing.device_handle())
            {
                if let Some((dgs, dgu)) = _dp.attempt(crate::gpu_ntt::resident_dmul_dev(&hh, &hu, &hs, n)) {
                    _dp.hit();
                    return (
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgs), mirror: gs },
                            residency: Residency::Device,
                            id: id_s,
                            absent,
                        },
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgu), mirror: gu },
                            residency: Residency::Device,
                            id: id_u,
                            absent,
                        },
                    );
                }
            }
        }
        (
            DeviceResident { backing: Backing::Host(gs), residency: Residency::Device, id: id_s, absent },
            DeviceResident { backing: Backing::Host(gu), residency: Residency::Device, id: id_u, absent },
        )
    }

    pub fn gather_resident(&mut self, table: &DeviceResident<B>, perm: &[usize]) -> DeviceResident<B> {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.gather");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.gather");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(ht) = table.backing.device_handle() {
                use rayon::prelude::*;
                let perm_u32: Vec<u32> = if perm.len() >= (1 << 16) {
                    perm.par_iter().map(|&p| p as u32).collect()
                } else {
                    perm.iter().map(|&p| p as u32).collect()
                };
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_gather_dev(&ht, &perm_u32, perm.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out = {
            let mut ot = MaterializedSecret::empty();
            crate::resident::mlp::ops::gather_ref(self.host_values(table, &mut ot), perm)
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(ht) = table.backing.device_handle() {
                use rayon::prelude::*;
                let perm_u32: Vec<u32> = if perm.len() >= (1 << 16) {
                    perm.par_iter().map(|&p| p as u32).collect()
                } else {
                    perm.iter().map(|&p| p as u32).collect()
                };
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_gather_dev(&ht, &perm_u32, perm.len())) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// SiLU gather from the resident gate with the bin index computed on the device
    /// (`gpu_ntt::silu_gather_dev`): the output of `derive_perm` + [`Self::gather_resident`]
    /// without the gate D2H, the host permutation or its H2D. `None` (the caller keeps the
    /// host path) unless the witness oracle is skipped and both buffers are resident.
    #[cfg(feature = "cuda_kernels")]
    pub fn silu_gather_fused(
        &mut self,
        table: &DeviceResident<B>,
        gate: &DeviceResident<B>,
        gate_frac: u32,
        gate_shift: i64,
    ) -> Option<DeviceResident<B>> {
        if !self.skip_witness_oracle() {
            return None;
        }
        let (ht, hg) = (table.backing.device_handle()?, gate.backing.device_handle()?);
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.gather");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.gather");
        let gm = _dp.attempt(crate::gpu_ntt::silu_gather_dev(&ht, &hg, gate_frac, gate_shift))?;
        _dp.hit();
        let id = self.fresh_id();
        Some(DeviceResident {
            backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
            residency: Residency::Device,
            id,
            absent,
        })
    }

    #[cfg(not(feature = "cuda_kernels"))]
    pub fn silu_gather_fused(
        &mut self,
        _table: &DeviceResident<B>,
        _gate: &DeviceResident<B>,
        _gate_frac: u32,
        _gate_shift: i64,
    ) -> Option<DeviceResident<B>> {
        None
    }

    /// RMSNorm forward `normed[r,c] = x[r,c]·rf[r]`, `x` resident (`rows × cols`),
    /// `rf` the per-row (host) reciprocal-sqrt scalar: the arch's sanctioned
    /// O(seq) host-scalar split (no on-device rsqrt). Device-to-device, no
    /// O(2ⁿ) transfer.
    pub fn rmsnorm_resident(
        &mut self,
        x: &DeviceResident<B>,
        rf: &[B],
        rows: usize,
        cols: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(x.len(), rows * cols, "rmsnorm_resident shape mismatch");
        let _g = crate::profile::scope("res.rmsnorm");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rmsnorm");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(hx) = x.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_rmsnorm_dev(&hx, rf, rows, cols)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out = {
            let mut ox = MaterializedSecret::empty();
            crate::resident::mlp::ops::rmsnorm_ref(self.host_values(x, &mut ox), rf, rows, cols)
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(hx) = x.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_rmsnorm_dev(&hx, rf, rows, cols)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// RMSNorm backward VJP `grad_x[r,c] = rf[r]·grad_normed[r,c] − cr[r]·x[r,c]`
    /// with `cr[r] = coef[r]·Σ_c grad_normed[r,c]·x[r,c]`, `coef[r] = rf[r]³·2^-nm`
    /// host-computed (O(seq)). `grad_normed`/`x` resident. Device-to-device, no
    /// O(2ⁿ) transfer.
    pub fn drmsnorm_resident(
        &mut self,
        grad_normed: &DeviceResident<B>,
        x: &DeviceResident<B>,
        rf: &[B],
        coef: &[B],
        rows: usize,
        cols: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(grad_normed.len(), rows * cols, "drmsnorm_resident shape mismatch");
        assert_eq!(x.len(), rows * cols, "drmsnorm_resident shape mismatch");
        let _g = crate::profile::scope("res.drmsnorm");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.drmsnorm");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hg), Some(hx)) = (grad_normed.backing.device_handle(), x.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_drmsnorm_dev(&hg, &hx, rf, coef, rows, cols)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let (mut ogn, mut ox) = (MaterializedSecret::empty(), MaterializedSecret::empty());
        let gn_h = self.host_values(grad_normed, &mut ogn).to_vec();
        let out = crate::resident::mlp::ops::drmsnorm_ref(
            &gn_h,
            self.host_values(x, &mut ox),
            rf,
            coef,
            rows,
            cols,
        );
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(hg), Some(hx)) = (grad_normed.backing.device_handle(), x.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_drmsnorm_dev(&hg, &hx, rf, coef, rows, cols)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }
}

impl GpuPipeline {

    pub fn rope_resident(
        &mut self,
        x: &DeviceResident<B>,
        rope_cfg: &crate::rope::RopeConfig,
        n_row_vars: usize,
        n_col_vars: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
        assert_eq!(x.len(), rows * cols, "rope_resident shape mismatch");
        let _g = crate::profile::scope("res.rope");
        if let Some(r) = crate::gpu1to1_hook!(
            A8,
            "H33b:a8.rope",
            crate::gpu1to1::a8::hook_rope(self, x, rope_cfg, n_row_vars, n_col_vars, absent)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rope");

        #[cfg(feature = "cuda_kernels")]
        if self.timing_only && x.backing.device_handle().is_some() {
            let sp = rope_cfg.spec();
            let cu: Vec<u64> = sp.cos.iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();
            let su: Vec<u64> = sp.sin.iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();

            let xu = vec![0u64; rows * cols];
            if let Some(yu) = _dp.attempt(crate::gpu_ntt::rope_apply_gpu(&cu, &su, &xu, rows, cols)) {
                _dp.hit();
                if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&yu) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let mut ox = MaterializedSecret::empty();
        let m = Matrix::new(self.host_values(x, &mut ox).to_vec(), n_row_vars, n_col_vars);
        let out = crate::rope::rope_apply(rope_cfg, &m).evals;
        self.adopt_marked(out, absent)
    }

    /// √d score scale `y = x·c + mask` (the `scaled = scores·2^-½ + mask` affine and
    /// its backward `grad_scores = grad_scaled·2^-½`), `x` resident. `c` is the
    /// host field constant `2^-½`; `mask` the public causal mask (host, sanctioned).
    /// Bit-identical to `resident::attn::ops::gl_affine_model`.
    /// Opens a scope in which every `affine_resident` call that passes the same
    /// `mask` slice (same address and length, borrowed unchanged for the whole
    /// scope) shares one device copy of it. Close it with `end_mask_scope`.
    pub fn begin_mask_scope(&mut self) {
        #[cfg(feature = "cuda_kernels")]
        match self.mask_scope.as_mut() {
            Some(m) => m.depth += 1,
            None => self.mask_scope = Some(MaskScope { ptr: 0, len: 0, dev: None, depth: 1 }),
        }
    }

    /// Closes the scope and frees the shared device mask when the outermost scope exits.
    pub fn end_mask_scope(&mut self) {
        #[cfg(feature = "cuda_kernels")]
        if let Some(m) = self.mask_scope.as_mut() {
            m.depth = m.depth.saturating_sub(1);
            if m.depth == 0 {
                self.mask_scope = None;
            }
        }
    }

    pub fn affine_resident(&mut self, x: &DeviceResident<B>, c: B, mask: &[B]) -> DeviceResident<B> {
        self.affine_resident_inner(x, c, mask, None)
    }

    pub(crate) fn affine_resident_u64(
        &mut self,
        x: &DeviceResident<B>,
        c: B,
        mask: &[B],
        mask_u64: &[u64],
    ) -> DeviceResident<B> {
        self.affine_resident_inner(x, c, mask, Some(mask_u64))
    }

    fn affine_resident_inner(
        &mut self,
        x: &DeviceResident<B>,
        c: B,
        mask: &[B],
        mask_u64: Option<&[u64]>,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(x.len(), mask.len(), "affine_resident mask/x length mismatch");
        let _g = crate::profile::scope("res.affine");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.affine");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(hx) = x.backing.device_handle() {
                let key = (mask.as_ptr() as usize, mask.len());
                let in_scope = self.mask_scope.is_some();
                let shared = self.mask_scope.as_ref().is_some_and(|m| m.dev.is_some() && (m.ptr, m.len) == key);
                let mut local = None;
                if !shared {
                    let owned_u: Vec<u64>;
                    let mask_u: &[u64] = match mask_u64 {
                        Some(u) if u.len() == mask.len() => u,
                        _ => {
                            owned_u = crate::backend::conv_to_u64(mask);
                            &owned_u
                        }
                    };
                    if self.lazy_mirror {
                        // One public-mask upload per head, or per scope.
                        self.ledger.record_h2d(mask_u.len() * BASE_ELEM_BYTES);
                    }
                    let reg = crate::gpu1to1::k2::xfer::adopt_u64(mask_u)
                        .ok()
                        .or_else(|| crate::gpu_ntt::GpuMatrix::register(mask_u));
                    match self.mask_scope.as_mut() {
                        Some(m) => {
                            m.ptr = key.0;
                            m.len = key.1;
                            m.dev = reg;
                        }
                        None => local = reg,
                    }
                }
                let mask_dev = if in_scope { self.mask_scope.as_ref().and_then(|m| m.dev.as_ref()) } else { local.as_ref() };
                if let Some(mask_gm) = mask_dev {
                    _dp.hit();
                    if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_gl_affine_dev(
                        &hx,
                        crate::gpu_ntt::to_u64(c),
                        mask_gm,
                        x.len(),
                    )) {
                        let id = self.fresh_id();
                        return DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                            residency: Residency::Device,
                            id,
                            absent,
                        };
                    }
                }
            }
        }
        let out = {
            let mut ox = MaterializedSecret::empty();
            crate::resident::attn::ops::gl_affine_model(self.host_values(x, &mut ox), c, mask)
        };
        self.adopt_marked(out, absent)
    }

    /// Wide-softmax exp recombine `exp = wideexp(scaled)`: the committed-INTEGER
    /// softmax numerators (NO f64 exp/ln), `scaled` resident (`rows × cols`).
    /// Returns the exp field values RESIDENT (each `< 2^out_frac_bits`, so the field
    /// canonical == the integer). Bit-identical to the per-row `score_digits` +
    /// `WideExpTables::exp_fixed_from_digits` used by the faithful prover.
    pub fn wide_exp_resident(
        &mut self,
        scaled: &DeviceResident<B>,
        tables: &crate::wide_exp::WideExpTables<B>,
        cfg: &crate::wide_exp::WideExpConfig,
        rows: usize,
        cols: usize,
    ) -> DeviceResident<B> {
        assert_eq!(scaled.len(), rows * cols, "wide_exp_resident shape mismatch");
        let _g = crate::profile::scope("res.wide_exp");
        if let Some(r) = crate::gpu1to1_hook!(
            A8,
            "H33a:a8.wide_exp",
            crate::gpu1to1::a8::hook_wide_exp(self, scaled, tables, cfg, rows, cols)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.wide_exp");

        #[cfg(feature = "cuda_kernels")]
        if self.timing_only && scaled.backing.device_handle().is_some() {
            let table_size = 1usize << cfg.digit_bits;
            let num_digits = cfg.num_digits as usize;
            let mut tables_flat = Vec::with_capacity(num_digits * table_size);
            for t in &tables.int_tables {
                tables_flat.extend_from_slice(t);
            }
            let n_elems = rows * cols;
            let digits_flat = vec![0u64; n_elems * num_digits];
            if let Some(expu) = _dp.attempt(crate::gpu_ntt::wide_exp_fixed_gpu(
                &tables_flat,
                table_size,
                num_digits,
                &digits_flat,
                n_elems,
                cfg.out_frac_bits,
            )) {
                if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&expu) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent: false,
                    };
                }
            }
        }

        let mut owned = MaterializedSecret::empty();
        let scaled_m = self.host_values(scaled, &mut owned);
        let mut exp_field = vec![B::default(); rows * cols];
        use rayon::prelude::*;
        exp_field.par_chunks_mut(cols.max(1)).enumerate().for_each(|(i, out): (usize, &mut [B])| {
            let (_m, deltas) = crate::wide_exp::score_deltas(&scaled_m[i * cols..(i + 1) * cols], cfg);
            for (o, d) in out.iter_mut().zip(deltas) {
                *o = B::from(tables.exp_fixed_from_delta(d));
            }
        });
        self.adopt_resident_base(exp_field)
    }

    /// Softmax per-row denominator `D[r] = Σ_c exp[r,c]` (u128): the REVEALED
    /// softmax denominator, `exp` resident. Bit-identical to
    /// `resident::attn::ops::rowsum_u128_model`. The small per-row `D` vector is a
    /// transcript reveal (accounted by the caller), not a residency round-trip.
    pub fn softmax_rowsum(&mut self, exp: &DeviceResident<B>, rows: usize, cols: usize) -> Vec<u128> {
        assert_eq!(exp.len(), rows * cols, "softmax_rowsum shape mismatch");
        let _g = crate::profile::scope("res.rowsum");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rowsum");

        #[cfg(feature = "cuda_kernels")]

        if self.skip_witness_oracle() {
            if let Some(he) = exp.backing.device_handle() {
                if let Some(d) = _dp.attempt(crate::gpu_ntt::resident_softmax_rowsum_dev(&he, rows, cols)) {
                    return d;
                }
            }
        }
        // The exp field values are `< 2^out_frac_bits < p`, so their canonical u64
        // limb IS the exp integer the CPU row-sum oracle expects (byte-identical).
        let mut owned = MaterializedSecret::empty();
        let exp_u: Vec<u64> =
            self.host_values(exp, &mut owned).iter().map(|&e| e.into_bigint().0[0]).collect();
        crate::resident::attn::ops::rowsum_u128_model(&exp_u, rows, cols)
    }

    pub fn requant(
        &mut self,
        numerator_int: &[i128],
        d_int: &[u128],
        up: u32,
        rows: usize,
        cols: usize,
    ) -> Vec<crate::resident::attn::ops::RequantCell> {
        let _g = crate::profile::scope("res.requant");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.requant");

        #[cfg(feature = "cuda_kernels")]
        if self.timing_only {
            let num_ph = vec![0i128; rows * cols];
            let d_ph = vec![1u128; rows]; // denominators must be > 0 for round_div
            if let Some(cells) = _dp.attempt(crate::gpu_ntt::softmax_requant_gpu(&num_ph, &d_ph, up, rows, cols)) {
                _dp.hit();
                return cells;
            }
        }

        if self.timing_only {
            let num_ph = vec![0i128; rows * cols];
            let d_ph = vec![1u128; rows];
            return crate::resident::attn::ops::requant_round_div_model(&num_ph, &d_ph, up, rows, cols);
        }
        crate::resident::attn::ops::requant_round_div_model(numerator_int, d_int, up, rows, cols)
    }

    /// [`GpuPipeline::requant`] for the head domain: the same cells, and the host
    /// model refuses by name past `|av| < 2^50`, `up < 64` (the device twin's
    /// bound, `gpu1to1::fwd5`).
    pub fn requant_head(
        &mut self,
        numerator_int: &[i128],
        d_int: &[u128],
        up: u32,
        rows: usize,
        cols: usize,
    ) -> Vec<crate::resident::attn::ops::RequantCell> {
        if self.timing_only {
            return self.requant(numerator_int, d_int, up, rows, cols);
        }
        let _g = crate::profile::scope("res.requant");
        crate::resident::attn::ops::requant_round_div_bounded(
            numerator_int,
            d_int,
            up,
            rows,
            cols,
            Some(crate::resident::attn::ops::REQUANT_AV_LOG2),
        )
    }

    /// dsoftmax per-row dot `⟨p, grad_p⟩` (the softmax-VJP per-row inner product,
    /// REVEALED), `p`/`grad_p` resident (`rows × cols`). Bit-identical to
    /// `resident::attn::ops::gl_rowdot_model`. The small per-row dot vector is a
    /// transcript reveal (accounted by the caller), not a residency round-trip.
    pub fn rowdot(
        &mut self,
        p_buf: &DeviceResident<B>,
        grad_p: &DeviceResident<B>,
        rows: usize,
        cols: usize,
    ) -> Vec<B> {
        assert_eq!(p_buf.len(), rows * cols, "rowdot p shape mismatch");
        assert_eq!(grad_p.len(), rows * cols, "rowdot grad_p shape mismatch");
        let _g = crate::profile::scope("res.rowdot");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rowdot");

        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hp), Some(hg)) = (p_buf.backing.device_handle(), grad_p.backing.device_handle()) {
                if let Some(dots) = _dp.attempt(crate::gpu_ntt::resident_gl_rowdot_dev(&hp, &hg, rows, cols)) {
                    _dp.hit();
                    return dots.into_iter().map(B::from).collect();
                }
            }
        }
        {
            let (mut op, mut og) = (MaterializedSecret::empty(), MaterializedSecret::empty());
            let pm = self.host_values(p_buf, &mut op).to_vec();
            crate::resident::attn::ops::gl_rowdot_model(&pm, self.host_values(grad_p, &mut og), rows, cols)
        }
    }
}

/// Result of an on-device resident sum-check (mirrors `prove_ext`'s tuple; the
/// proof + point drive the ordinary verifier unchanged).
#[derive(Clone, Debug)]
pub struct ResidentSumcheck {
    pub claimed_sum: E,
    pub proof: SumcheckExtProof,
    pub point: Vec<E>,
    pub f_final: E,
    pub g_final: E,
}

/// Result of an on-device resident DEGREE-3 sum-check (mirrors `prove3_ext`).
#[derive(Clone, Debug)]
pub struct ResidentSumcheck3 {
    pub claimed_sum: E,
    pub proof: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub point: Vec<E>,
    pub f_final: E,
    pub g_final: E,
    pub h_final: E,
}

// ---------------------------------------------------------------------------
// Reference chains: the SAME reduction computed two ways, to quantify the win.
//
// The hot chain modeled here is the head/weight-backward reduction in
// `stark::train::ext` (grad_nf) and the per-token weight open in `hash_pcs`:
//   restrict a committed weight by an eq-vector  →  ext operand g
//   product-sum g against a fresh operand f       →  claimed sum
// In the current per-op orchestration `restrict` (host path `restrict_gl2`)
// downloads g, and the sum-check `sc_init` re-uploads it: g crosses the bus
// D→H then H→D for no reason. The resident pipeline restricts on-device and
// reduces in place, so g never leaves.
// ---------------------------------------------------------------------------

/// Current per-op path: `restrict` result is downloaded, then re-uploaded into
/// the next op (models `restrict_gl2` → `prove_ext_gpu::sc_init`). Returns
/// `(claimed_sum, ledger)`.
pub fn chain_per_op(w: &[B], eq: &[E], f_host: &[E], rows: usize, cols: usize) -> (E, TransferLedger) {
    let mut p = GpuPipeline::new();
    let w_dev = p.upload_base(w);
    let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
    // The needless round-trip: op boundary forces g back to host …
    let g_host = p.download_ext(&g_dev);
    // … then the sum-check op re-uploads it (a fresh device buffer).
    let g_reup = p.upload_ext(&g_host);
    let f_dev = p.upload_ext(f_host);
    let s = p.product_sum(&f_dev, &g_reup);
    (s, p.ledger())
}

/// Resident pipeline: upload the weight once, restrict on-device (g stays
/// resident), upload f once, reduce in place. g never round-trips. Returns
/// `(claimed_sum, ledger)`: the sum is bit-identical to [`chain_per_op`].
pub fn chain_resident(w: &[B], eq: &[E], f_host: &[E], rows: usize, cols: usize) -> (E, TransferLedger) {
    let mut p = GpuPipeline::new();
    let w_dev = p.upload_base(w);
    let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
    let f_dev = p.upload_ext(f_host);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// Multi-point master evaluation (the #18 cast: one master, several claim points),
/// per-op: the master is re-uploaded for EVERY point (models
/// `eval_base_at_ext_gpu` called per point, freeing its `GpuMatrix` each time).
/// Returns `(one E per point, ledger)`.
pub fn eval_multi_per_op(w: &[B], eqs: &[Vec<E>], rows: usize, cols: usize) -> (Vec<E>, TransferLedger) {
    let mut p = GpuPipeline::new();
    let mut out = Vec::with_capacity(eqs.len());
    for eq in eqs {
        let w_dev = p.upload_base(w); // re-upload the master, every point
        let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
        let g = p.download_ext(&g_dev);
        out.push(g.iter().fold(E::zero(), |a, &x| a + x));
    }
    (out, p.ledger())
}

/// Multi-point master evaluation, resident: upload the master ONCE, restrict per
/// point against the resident buffer (models `eval_base_at_ext_multi_gpu`'s
/// register-once design). Bit-identical to [`eval_multi_per_op`].
pub fn eval_multi_resident(w: &[B], eqs: &[Vec<E>], rows: usize, cols: usize) -> (Vec<E>, TransferLedger) {
    let mut p = GpuPipeline::new();
    let w_dev = p.upload_base(w); // once
    let mut out = Vec::with_capacity(eqs.len());
    for eq in eqs {
        let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
        let g = p.download_ext(&g_dev);
        out.push(g.iter().fold(E::zero(), |a, &x| a + x));
    }
    (out, p.ledger())
}
