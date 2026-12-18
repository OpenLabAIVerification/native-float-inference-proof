use crate::gpu1to1::ak3_mem::{self, Class, DevBuf, DevErr, Stream};
use crate::gpu1to1::k2_ffi;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::frac_table_v6::FRAC_DOWN;

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Largest non-negative centred representative `(p - 1) / 2`.
pub const GL_HALF: u64 = (GL_P - 1) / 2;

/// Fixed output frac of `mlp_out` (CC-54: 25).
pub const F_OUT: u32 = 25;
/// Fixed F-1 weight frac of `down` (18).
pub const F_W: u32 = FRAC_DOWN;
/// Minimum public shift (`f_act = 14`).
pub const K_MIN: u32 = 7;
/// Maximum public shift (`f_act = 25`).
pub const K_MAX: u32 = 18;
/// Maximum element count per launch (`2^30`).
pub const MAX_N: u64 = 1u64 << 30;
/// Threads per block used by all `p1_descale` kernels.
pub const TPB: u32 = 256;
/// Maximum grid blocks launched by `p1_descale` kernels.
pub const MAX_BLOCKS: u32 = 4096;

/// Orthogonal device refusal bitmask bits matching `cuda/p1/descale.cu`.
pub const ERR_NONCANON: u32 = 1u32 << 0;
pub const ERR_Q_BOUND: u32 = 1u32 << 1;
pub const ERR_REM_RANGE: u32 = 1u32 << 2;
pub const ERR_RELATION: u32 = 1u32 << 3;

/// Exact refusal names (pinned equal to `zkml_reduction::fasr_next::p1_descale` in tests).
pub const NAME_DESCALE_BYTE: &str = "descale relation outside statement 0xF6";
pub const NAME_DESCALE_FIELD: &str = "descale challenge field is not GF(p^3) at statement 0xF6";
pub const NAME_DESCALE_SCALE: &str = "descale weight frac differs from the F-1 constant";
pub const NAME_DESCALE_OUT_FRAC: &str = "descale output frac is not 25";
pub const NAME_DESCALE_K_RANGE: &str = "descale shift outside 7 to 18";
pub const NAME_DESCALE_LEN: &str = "descale column length differs from n";
pub const NAME_DESCALE_NONCANON: &str = "descale column element not canonical";
pub const NAME_DESCALE_REM_RANGE: &str = "descale remainder outside 0 to 2^k";
pub const NAME_DESCALE_Q_BOUND: &str = "descale output above the R-CLIP bound";
pub const NAME_DESCALE_RELATION: &str = "descale relation z = 2^k q + rem fails";

/// Exact R-CLIP bound `B(k) = floor((p - 2^k) / 2^(k+1))`.
pub const fn q_bound(k: u32) -> u64 {
    (GL_P - (1u64 << k)) / (1u64 << (k + 1))
}

/// Deterministic public grid block count matching `p1_descale::blocks_for(n)`.
pub const fn blocks_for(n: u64) -> u32 {
    if n == 0 {
        return 0;
    }
    let tpb = TPB as u64;
    let b = n.div_ceil(tpb);
    if b > MAX_BLOCKS as u64 { MAX_BLOCKS } else { b as u32 }
}

unsafe extern "C" {
    fn zkml_1to1_p1_descale_decompose(
        z_in: *const u64,
        n: u64,
        k: u32,
        q_out: *mut u64,
        rem_out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    fn zkml_1to1_p1_descale_check(
        z_in: *const u64,
        q_in: *const u64,
        rem_in: *const u64,
        n: u64,
        k: u32,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    fn zkml_1to1_p1_descale_lc(
        z_in: *const u64,
        q_in: *const u64,
        rem_in: *const u64,
        n: u64,
        k: u32,
        g0: u64,
        g1: u64,
        g2: u64,
        partials_scratch: *mut u64,
        partials_cap_blocks: u32,
        lc_out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
}

/// Sticky refusal latch: set if any `SecretDevU64` scrub memset or sync fails (R-SC3).
static SCRUB_FAILED: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
fn test_sticky_injected() -> bool {
    test_scrub_hooks::sticky_injected()
}

#[cfg(not(test))]
fn test_sticky_injected() -> bool {
    false
}

#[cfg(test)]
fn test_scrub_skip_active() -> bool {
    test_scrub_hooks::mode() == 2
}

#[cfg(not(test))]
fn test_scrub_skip_active() -> bool {
    false
}

#[cfg(test)]
fn test_scrub_readback_probe(ptr: *const c_void, len: usize, bytes: usize, stream: Stream) {
    if test_scrub_hooks::mode() != 0 && bytes > 0 {
        let mut rb = vec![0u64; len];
        // SAFETY: `buf` is still live until `drop_synced`, and `stream` is synced.
        let rc_rb = unsafe {
            k2_ffi::zkml_1to1_k2_d2h_by(
                rb.as_mut_ptr() as *mut c_void,
                ptr,
                bytes,
                stream.raw(),
                0,
            )
        };
        let nz = rc_rb != 0 || rb.iter().any(|&w| w != 0);
        zkml_reduction::wipe::scrub_vec(&mut rb);
        test_scrub_hooks::record(bytes, nz);
    }
}

#[cfg(not(test))]
fn test_scrub_readback_probe(_ptr: *const c_void, _len: usize, _bytes: usize, _stream: Stream) {}

fn check_scrub_not_failed() -> Result<(), DescaleGpuErr> {
    if SCRUB_FAILED.load(Ordering::SeqCst) || test_sticky_injected() {
        return Err(DescaleGpuErr::ScrubSticky);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod test_scrub_hooks {
    use std::cell::Cell;

    thread_local! {
        // 0 = off, 1 = read-back after zero, 2 = skip zeroing (canary) + read-back.
        static MODE: Cell<u8> = const { Cell::new(0) };
        static BLOCKS: Cell<u64> = const { Cell::new(0) };
        static BYTES: Cell<u64> = const { Cell::new(0) };
        static NONZERO_BLOCKS: Cell<u64> = const { Cell::new(0) };
        static HOST_DROPS: Cell<u64> = const { Cell::new(0) };
        static HOST_NONZERO: Cell<u64> = const { Cell::new(0) };
        static STICKY_INJ: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn start(skip_zero_canary: bool) {
        MODE.with(|m| m.set(if skip_zero_canary { 2 } else { 1 }));
        BLOCKS.with(|c| c.set(0));
        BYTES.with(|c| c.set(0));
        NONZERO_BLOCKS.with(|c| c.set(0));
    }

    pub(crate) fn stop() -> (u64, u64, u64) {
        MODE.with(|m| m.set(0));
        (BLOCKS.with(Cell::get), BYTES.with(Cell::get), NONZERO_BLOCKS.with(Cell::get))
    }

    pub(crate) fn record_host_drop(has_nonzero: bool) {
        HOST_DROPS.with(|c| c.set(c.get() + 1));
        if has_nonzero {
            HOST_NONZERO.with(|c| c.set(c.get() + 1));
        }
    }

    pub(crate) fn host_stats() -> (u64, u64) {
        (HOST_DROPS.with(Cell::get), HOST_NONZERO.with(Cell::get))
    }

    pub(crate) fn mode() -> u8 {
        MODE.with(Cell::get)
    }

    pub(crate) fn record(bytes: usize, has_nonzero: bool) {
        BLOCKS.with(|c| c.set(c.get() + 1));
        BYTES.with(|c| c.set(c.get() + bytes as u64));
        if has_nonzero {
            NONZERO_BLOCKS.with(|c| c.set(c.get() + 1));
        }
    }

    pub(crate) fn sticky_injected() -> bool {
        STICKY_INJ.with(Cell::get)
    }

    pub(crate) struct StickyGuard;

    pub(crate) fn inject_sticky() -> StickyGuard {
        STICKY_INJ.with(|c| c.set(true));
        StickyGuard
    }

    impl Drop for StickyGuard {
        fn drop(&mut self) {
            STICKY_INJ.with(|c| c.set(false));
        }
    }
}

/// Errors returned by the `gpu_p1_descale` module. Cryptographic/statement
/// refusals (`Refused`) are kept strictly distinct from device faults
/// (`DeviceFault`, `Alloc`, `StreamInvalid`, `ScrubSticky`). No error string
/// carries any secret value (R-SC1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DescaleGpuErr {
    /// Named protocol/soundness refusal matching `p1_descale`.
    Refused { name: &'static str, detail: String },
    /// Sticky refusal after a failed `Class::Secret` scrub memset or sync.
    ScrubSticky,
    /// Legacy stream 0 or mismatched stream refused (scrub ordering invariant).
    StreamInvalid(&'static str),
    /// Device allocation failure.
    Alloc { bytes: usize, rc: i32 },
    /// CUDA runtime or launcher fault.
    DeviceFault { rc: i32, at: &'static str },
}

impl DescaleGpuErr {
    fn refused(name: &'static str, detail: impl Into<String>) -> Self {
        Self::Refused { name, detail: detail.into() }
    }

    pub fn refusal_name(&self) -> Option<&'static str> {
        match self {
            Self::Refused { name, .. } => Some(name),
            _ => None,
        }
    }
}

impl From<DevErr> for DescaleGpuErr {
    fn from(e: DevErr) -> Self {
        match e {
            DevErr::Alloc { bytes, rc } => Self::Alloc { bytes, rc },
            DevErr::Cuda { rc, at } => Self::DeviceFault { rc, at },
            DevErr::Shape(msg) => Self::DeviceFault { rc: -11, at: msg },
        }
    }
}

/// Validated public statement shape for one `CC-54` P1 descale site at `0xF6`.
/// Fields are private so callers cannot bypass validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescaleShape {
    layer: u32,
    n: u64,
    f_act: u32,
    f_w: u32,
    f_out: u32,
    k: u32,
}

impl DescaleShape {
    /// Validate and construct a descale shape. Refuses any statement byte other
    /// than exact `0xF6`, wrong `f_w`/`f_out`, out-of-range shift `k`, or
    /// invalid length `n`.
    pub fn new(
        stmt_byte: u8,
        layer: u32,
        n: u64,
        f_act: u32,
        f_w: u32,
        f_out: u32,
    ) -> Result<Self, DescaleGpuErr> {
        if !is_v6zk(stmt_byte) {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_BYTE,
                format!("byte {stmt_byte:#04x}"),
            ));
        }
        if f_w != F_W {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_SCALE,
                format!("f_w {f_w}, expected {F_W}"),
            ));
        }
        if f_out != F_OUT {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_OUT_FRAC,
                format!("f_out {f_out}, expected {F_OUT}"),
            ));
        }
        let Some(sum) = f_act.checked_add(f_w) else {
            return Err(DescaleGpuErr::refused(NAME_DESCALE_K_RANGE, "f_act + f_w overflow"));
        };
        let Some(k) = sum.checked_sub(f_out) else {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_K_RANGE,
                format!("f_act {f_act} below floor"),
            ));
        };
        if !(K_MIN..=K_MAX).contains(&k) {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_K_RANGE,
                format!("shift k={k} outside {K_MIN}..={K_MAX}"),
            ));
        }
        if n == 0 || n > MAX_N {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_LEN,
                format!("n={n} outside 1..={MAX_N}"),
            ));
        }
        Ok(Self { layer, n, f_act, f_w, f_out, k })
    }

    /// Construct a descale shape using the F-1 `down` frac and fixed output frac 25.
    pub fn for_layer(
        stmt_byte: u8,
        layer: u32,
        n: u64,
        f_act: u32,
    ) -> Result<Self, DescaleGpuErr> {
        Self::new(stmt_byte, layer, n, f_act, F_W, F_OUT)
    }

    pub fn layer(&self) -> u32 {
        self.layer
    }

    pub fn n(&self) -> u64 {
        self.n
    }

    pub fn f_act(&self) -> u32 {
        self.f_act
    }

    pub fn f_w(&self) -> u32 {
        self.f_w
    }

    pub fn f_out(&self) -> u32 {
        self.f_out
    }

    pub fn shift(&self) -> u32 {
        self.k
    }

    pub fn q_bound(&self) -> u64 {
        q_bound(self.k)
    }

    pub fn rem_limit(&self) -> u64 {
        1u64 << self.k
    }
}

/// Host secret `u64` buffer whose full capacity is volatile-scrubbed on drop
/// and panic unwind (R-SC3). Crate-private; used only for test read-backs.
#[cfg(test)]
pub(crate) struct ScrubbedHostU64(Vec<u64>);

#[cfg(test)]
impl ScrubbedHostU64 {
    pub(crate) fn new(v: Vec<u64>) -> Self {
        Self(v)
    }

    pub(crate) fn as_slice(&self) -> &[u64] {
        &self.0
    }
}

#[cfg(test)]
impl Drop for ScrubbedHostU64 {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.0);
        let nz = !zkml_reduction::wipe::is_zero(&self.0);
        test_scrub_hooks::record_host_drop(nz);
    }
}

/// Device-resident `Class::Secret` `u64` buffer bound to one non-blocking stream.
/// Scrubbed (`cudaMemsetAsync(0)` + `cudaStreamSynchronize` + `drop_synced(true)`)
/// on `scrub_now()`, normal drop, early error return, and panic unwind.
/// Exposes no public download method (zero Secret D2H in production).
pub struct SecretDevU64 {
    buf: Option<DevBuf<u64>>,
    len: usize,
    stream: Stream,
}

impl SecretDevU64 {
    /// Allocate an uninitialized `Class::Secret` device buffer on a non-blocking
    /// stream (`ZKML_AK3_POISON` fills it in poison-gate runs).
    pub fn uninit(len: usize, stream: Stream) -> Result<Self, DescaleGpuErr> {
        check_scrub_not_failed()?;
        if stream.is_main() {
            return Err(DescaleGpuErr::StreamInvalid("non-blocking stream required for SecretDevU64"));
        }
        if len == 0 || (len as u64) > MAX_N {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_LEN,
                format!("buffer len={len} outside 1..={MAX_N}"),
            ));
        }
        let buf = DevBuf::<u64>::uninit_on(len, Class::Secret, stream)?;
        Ok(Self { buf: Some(buf), len, stream })
    }

    /// Adopt an existing device-resident `Class::Secret` `DevBuf<u64>` produced
    /// on `stream` (zero host staging).
    pub fn from_secret_devbuf(buf: DevBuf<u64>, stream: Stream) -> Result<Self, DescaleGpuErr> {
        check_scrub_not_failed()?;
        if stream.is_main() {
            return Err(DescaleGpuErr::StreamInvalid("non-blocking stream required for SecretDevU64"));
        }
        if buf.class() != Class::Secret {
            return Err(DescaleGpuErr::DeviceFault {
                rc: -11,
                at: "gpu_p1_descale::from_secret_devbuf expects Class::Secret",
            });
        }
        let len = buf.len();
        if len == 0 || (len as u64) > MAX_N {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_LEN,
                format!("buffer len={len} outside 1..={MAX_N}"),
            ));
        }
        Ok(Self { buf: Some(buf), len, stream })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn stream(&self) -> Stream {
        self.stream
    }

    fn raw_ptr(&self) -> Result<*const u64, DescaleGpuErr> {
        self.buf.as_ref().map(DevBuf::ptr).ok_or(DescaleGpuErr::DeviceFault {
            rc: -12,
            at: "gpu_p1_descale: SecretDevU64 already scrubbed",
        })
    }

    fn raw_ptr_mut(&mut self) -> Result<*mut u64, DescaleGpuErr> {
        self.buf.as_mut().map(DevBuf::ptr_mut).ok_or(DescaleGpuErr::DeviceFault {
            rc: -12,
            at: "gpu_p1_descale: SecretDevU64 already scrubbed",
        })
    }

    /// Explicitly zero, synchronize on `self.stream`, and free the device block.
    /// Computes byte length before taking ownership of the buffer so an overflow
    /// cannot drop the buffer unscrubbed. Sets sticky `SCRUB_FAILED` and retains
    /// the raw block if memset or sync returns an error.
    pub fn scrub_now(&mut self) -> Result<(), DescaleGpuErr> {
        let Some(bytes) = self.len.checked_mul(std::mem::size_of::<u64>()) else {
            SCRUB_FAILED.store(true, Ordering::SeqCst);
            if let Some(buf) = self.buf.take() {
                let _held = buf.into_raw();
            }
            return Err(DescaleGpuErr::ScrubSticky);
        };
        let Some(buf) = self.buf.take() else {
            return Ok(());
        };
        let ptr = buf.ptr() as *mut c_void;

        let rc_ms = if test_scrub_skip_active() {
            0
        } else {
            // SAFETY: `buf` owns `bytes` device bytes; ordered on `self.stream`.
            unsafe { k2_ffi::zkml_1to1_k2_memset_async(ptr, 0, bytes, self.stream.raw()) }
        };
        let rc_sync = if rc_ms == 0 {
            // SAFETY: `self.stream` is a live non-blocking stream handle.
            unsafe { k2_ffi::zkml_1to1_k2_sync(self.stream.raw()) }
        } else {
            rc_ms
        };
        if rc_ms != 0 || rc_sync != 0 {
            SCRUB_FAILED.store(true, Ordering::SeqCst);
            let _held = buf.into_raw();
            return Err(DescaleGpuErr::ScrubSticky);
        }

        test_scrub_readback_probe(ptr as *const c_void, self.len, bytes, self.stream);

        buf.drop_synced(true);
        Ok(())
    }
}

#[cfg(test)]
impl SecretDevU64 {
    pub(crate) fn upload_for_test(host: &[u64], stream: Stream) -> Result<Self, DescaleGpuErr> {
        check_scrub_not_failed()?;
        if stream.is_main() {
            return Err(DescaleGpuErr::StreamInvalid("non-blocking stream required for SecretDevU64"));
        }
        if host.is_empty() || (host.len() as u64) > MAX_N {
            return Err(DescaleGpuErr::refused(
                NAME_DESCALE_LEN,
                format!("upload len={} outside 1..={MAX_N}", host.len()),
            ));
        }
        let buf = DevBuf::<u64>::upload_on(host, Class::Secret, stream)?;
        Ok(Self { buf: Some(buf), len: host.len(), stream })
    }

    /// Counted Secret D2H for tests and leak-control probes only.
    pub(crate) fn download_for_test(&self) -> Result<ScrubbedHostU64, DescaleGpuErr> {
        let buf = self.buf.as_ref().ok_or(DescaleGpuErr::DeviceFault {
            rc: -12,
            at: "gpu_p1_descale::download_for_test: buffer already scrubbed",
        })?;
        let v = buf.download_on(self.stream)?;
        Ok(ScrubbedHostU64::new(v))
    }
}

impl Drop for SecretDevU64 {
    fn drop(&mut self) {
        let _ = self.scrub_now();
    }
}

#[must_use = "DescaleColumns holds Class::Secret device memory that must be consumed and freed per layer"]
pub struct DescaleColumns {
    shape: DescaleShape,
    q: SecretDevU64,
    rem: SecretDevU64,
}

impl DescaleColumns {
    pub fn shape(&self) -> DescaleShape {
        self.shape
    }

    pub fn q(&self) -> &SecretDevU64 {
        &self.q
    }

    pub fn rem(&self) -> &SecretDevU64 {
        &self.rem
    }

    /// Explicitly scrub and free both `q` and `rem` at layer end (blueprint 2.2).
    pub fn release_layer(mut self) -> Result<(), DescaleGpuErr> {
        let r_q = self.q.scrub_now();
        let r_rem = self.rem.scrub_now();
        r_q.and(r_rem)
    }
}

fn check_stream_match(buf: &SecretDevU64, stream: Stream) -> Result<(), DescaleGpuErr> {
    if stream.is_main() {
        return Err(DescaleGpuErr::StreamInvalid("non-blocking stream required"));
    }
    if buf.stream().raw() != stream.raw() {
        return Err(DescaleGpuErr::StreamInvalid("SecretDevU64 stream differs from launch stream"));
    }
    Ok(())
}

fn map_error_bits(bits: u32) -> Result<(), DescaleGpuErr> {
    if bits == 0 {
        return Ok(());
    }
    // Priority order mirrors `p1_descale::verify_descale` (no secret values in detail).
    if (bits & ERR_NONCANON) != 0 {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_NONCANON,
            "device descale check flagged non-canonical element",
        ));
    }
    if (bits & ERR_REM_RANGE) != 0 {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_REM_RANGE,
            "device descale check flagged remainder >= 2^k",
        ));
    }
    if (bits & ERR_Q_BOUND) != 0 {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_Q_BOUND,
            "device descale check flagged |q| > B(k) (R-CLIP)",
        ));
    }
    if (bits & ERR_RELATION) != 0 {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_RELATION,
            "device descale check flagged z != 2^k q + rem (mod p)",
        ));
    }
    Err(DescaleGpuErr::DeviceFault { rc: -13, at: "gpu_p1_descale: unknown device error bit" })
}

/// Decompose device-resident `z_dev` into `Class::Secret` `(q, rem)` columns on
/// `stream` in constant flow, enforcing canonicality and R-CLIP `|q| <= B(k)`.
/// Downloads ONLY the 4-byte `Class::Work` refusal word (0 Secret D2H).
/// On any refusal, `q` and `rem` are automatically scrubbed and freed before returning.
pub fn decompose_descale_dev(
    shape: &DescaleShape,
    z_dev: &SecretDevU64,
    stream: Stream,
) -> Result<DescaleColumns, DescaleGpuErr> {
    check_scrub_not_failed()?;
    check_stream_match(z_dev, stream)?;
    let n = shape.n() as usize;
    if z_dev.len() != n {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_LEN,
            format!("z_dev len {} != n {}", z_dev.len(), n),
        ));
    }
    let mut q_dev = SecretDevU64::uninit(n, stream)?;
    let mut rem_dev = SecretDevU64::uninit(n, stream)?;
    let mut err_dev = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)?;

    // SAFETY: all device buffers match `n`, live on `stream`, and `q_dev != rem_dev`.
    let rc = unsafe {
        zkml_1to1_p1_descale_decompose(
            z_dev.raw_ptr()?,
            shape.n(),
            shape.shift(),
            q_dev.raw_ptr_mut()?,
            rem_dev.raw_ptr_mut()?,
            err_dev.ptr_mut() as *mut u32,
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(DescaleGpuErr::DeviceFault { rc, at: "zkml_1to1_p1_descale_decompose" });
    }
    let err_host = err_dev.download_on(stream)?;
    map_error_bits(err_host[0])?;
    Ok(DescaleColumns { shape: *shape, q: q_dev, rem: rem_dev })
}

fn run_check_raw(
    shape: &DescaleShape,
    z_dev: &SecretDevU64,
    q_dev: &SecretDevU64,
    rem_dev: &SecretDevU64,
    stream: Stream,
) -> Result<u32, DescaleGpuErr> {
    check_scrub_not_failed()?;
    check_stream_match(z_dev, stream)?;
    check_stream_match(q_dev, stream)?;
    check_stream_match(rem_dev, stream)?;
    let n = shape.n() as usize;
    if z_dev.len() != n || q_dev.len() != n || rem_dev.len() != n {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_LEN,
            format!("column lengths ({}, {}, {}) vs n {}", z_dev.len(), q_dev.len(), rem_dev.len(), n),
        ));
    }
    let mut err_dev = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)?;
    // SAFETY: all three input buffers have `n` words and live on `stream`.
    let rc = unsafe {
        zkml_1to1_p1_descale_check(
            z_dev.raw_ptr()?,
            q_dev.raw_ptr()?,
            rem_dev.raw_ptr()?,
            shape.n(),
            shape.shift(),
            err_dev.ptr_mut() as *mut u32,
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(DescaleGpuErr::DeviceFault { rc, at: "zkml_1to1_p1_descale_check" });
    }
    let err_host = err_dev.download_on(stream)?;
    Ok(err_host[0])
}

/// Constant-flow GPU check of `(z, q, rem)` enforcing canonicality, `0 <= rem < 2^k`,
/// R-CLIP `|q| <= B(k)`, and `(2^k * q + rem) mod p == z`.
/// Downloads ONLY the 4-byte `Class::Work` refusal word (0 Secret D2H).
pub fn check_descale_dev(
    shape: &DescaleShape,
    z_dev: &SecretDevU64,
    q_dev: &SecretDevU64,
    rem_dev: &SecretDevU64,
    stream: Stream,
) -> Result<(), DescaleGpuErr> {
    let raw = run_check_raw(shape, z_dev, q_dev, rem_dev, stream)?;
    map_error_bits(raw)
}

/// Test-only B2-6 clip-off control: runs the exact production GPU check kernel
/// and returns `(raw_error_bits, mapped_result)` where `enforce_rclip = false`
/// suppresses ONLY `ERR_Q_BOUND`. Compiled out in non-test builds.
#[cfg(test)]
pub(crate) fn check_descale_dev_with_clip_ctrl(
    shape: &DescaleShape,
    z_dev: &SecretDevU64,
    q_dev: &SecretDevU64,
    rem_dev: &SecretDevU64,
    stream: Stream,
    enforce_rclip: bool,
) -> Result<(u32, Result<(), DescaleGpuErr>), DescaleGpuErr> {
    let raw = run_check_raw(shape, z_dev, q_dev, rem_dev, stream)?;
    let effective = if enforce_rclip { raw } else { raw & !ERR_Q_BOUND };
    Ok((raw, map_error_bits(effective)))
}

pub fn lc_residual_dev(
    shape: &DescaleShape,
    z_dev: &SecretDevU64,
    q_dev: &SecretDevU64,
    rem_dev: &SecretDevU64,
    gamma_limbs: [u64; 3],
    stream: Stream,
) -> Result<[u64; 3], DescaleGpuErr> {
    check_scrub_not_failed()?;
    check_stream_match(z_dev, stream)?;
    check_stream_match(q_dev, stream)?;
    check_stream_match(rem_dev, stream)?;
    if gamma_limbs.iter().any(|&c| c >= GL_P) {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_NONCANON,
            "gamma coordinate >= p",
        ));
    }
    let n = shape.n() as usize;
    if z_dev.len() != n || q_dev.len() != n || rem_dev.len() != n {
        return Err(DescaleGpuErr::refused(
            NAME_DESCALE_LEN,
            format!("column lengths ({}, {}, {}) vs n {}", z_dev.len(), q_dev.len(), rem_dev.len(), n),
        ));
    }
    let nb = blocks_for(shape.n());
    let mut partials_dev = SecretDevU64::uninit((nb as usize) * 3, stream)?;
    let mut lc_dev = DevBuf::<u64>::zeroed_on(3, Class::Work, stream)?;
    let mut err_dev = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)?;

    // SAFETY: inputs have `n` words, `partials_dev` holds `nb * 3` words, `lc_dev` holds 3 words.
    let rc = unsafe {
        zkml_1to1_p1_descale_lc(
            z_dev.raw_ptr()?,
            q_dev.raw_ptr()?,
            rem_dev.raw_ptr()?,
            shape.n(),
            shape.shift(),
            gamma_limbs[0],
            gamma_limbs[1],
            gamma_limbs[2],
            partials_dev.raw_ptr_mut()?,
            nb,
            lc_dev.ptr_mut(),
            err_dev.ptr_mut() as *mut u32,
            stream.raw(),
        )
    };
    if rc != 0 {
        let _ = partials_dev.scrub_now();
        return Err(DescaleGpuErr::DeviceFault { rc, at: "zkml_1to1_p1_descale_lc" });
    }
    let err_host = err_dev.download_on(stream)?;
    let lc_host = lc_dev.download_on(stream)?;
    partials_dev.scrub_now()?;
    map_error_bits(err_host[0])?;
    if lc_host.len() != 3 || lc_host.iter().any(|&c| c >= GL_P) {
        return Err(DescaleGpuErr::DeviceFault {
            rc: -14,
            at: "gpu_p1_descale::lc_residual_dev non-canonical output",
        });
    }
    Ok([lc_host[0], lc_host[1], lc_host[2]])
}

/// Expose `ak3_mem::Stream` getter for tests.
#[cfg(test)]
pub(crate) fn compute_stream() -> Stream {
    ak3_mem::Stream::compute()
}
