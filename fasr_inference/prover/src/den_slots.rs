use crate::gpu1to1::ak3_mem::{Class, DevBuf, DevErr, Stream};
use crate::gpu1to1::k2_ffi;
use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Refusal name of [`DenSlotsErr::DenRange`] (4C freeze check 3): every `D` of a Den slot lies in
/// `[1, 2^32]`; the device refusal bit [`ERR_DEN_RANGE`] surfaces by this name in `Display`.
pub use zkml_reduction::skel::v4v::den_p10_c1b::NAME_DEN_RANGE_FAIL;
/// Refusal bit: denominator outside `[1, 2^32]`.
pub const ERR_DEN_RANGE: u32 = 1 << 0;
/// Refusal bit: Den slot violates `u < 2^31`, `ul < 2^24`, `c < 2`, or `u & (2^24 - 1) == ul`.
pub const ERR_SLOT_INVALID: u32 = 1 << 1;
/// Refusal bit: non-canonical `GF(p^3)` limb (`>= GL_P`) in device secret input.
pub const ERR_NONCANON: u32 = 1 << 2;

const MAX_LOG_S: usize = 24;
const MAX_HEADS: usize = 4096;
const MAX_NDEN: usize = 30;
const MIN_BLOCKS: usize = 2;
const MAX_BLOCKS: usize = 8;
const DEN_SLOTS: usize = 3;

static SCRUB_FAILED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn zkml_1to1_db_den_pack(
        d_in: *const u64,
        active_cells: u64,
        cells_per_slot: u64,
        out_packed: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    fn zkml_1to1_db_den_tree_leaves(
        packed_in: *const u64,
        cells_per_slot: u64,
        mu0: u64,
        mu1: u64,
        mu2: u64,
        g0: u64,
        g1: u64,
        g2: u64,
        out_q_ul: *mut u64,
        out_q_utop: *mut u64,
        out_q_c: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    fn zkml_1to1_db_d29_pad_split(
        v_in: *const u64,
        pads_in: *const u64,
        mav_in: *const u64,
        heads: u32,
        n_blocks: u32,
        k0: u64,
        k1: u64,
        k2: u64,
        u_out: *mut u64,
        a_out: *mut u64,
        od_out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
}

#[derive(Debug)]
pub enum DenSlotsErr {
    Shape(&'static str),
    NonCanonical(&'static str),
    /// `kappa == 0` makes the wire value `a` equal the clear block total `V`.
    ZeroKappa,
    DenRange { bits: u32 },
    SlotInvalid { bits: u32 },
    NonCanonDevice { bits: u32 },
    Device(DevErr),
    Cuda { rc: i32, at: &'static str },
    ScrubSticky(&'static str),
}

impl fmt::Display for DenSlotsErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DenSlotsErr::Shape(s) => write!(f, "den_slots shape: {s}"),
            DenSlotsErr::NonCanonical(s) => write!(f, "den_slots non-canonical: {s}"),
            DenSlotsErr::ZeroKappa => write!(f, "den_slots kappa is zero: the wire value would reveal the block total"),
            DenSlotsErr::DenRange { bits } => write!(f, "{NAME_DEN_RANGE_FAIL} (err=0x{bits:x})"),
            DenSlotsErr::SlotInvalid { bits } => write!(f, "den_slots invalid slot encoding (err=0x{bits:x})"),
            DenSlotsErr::NonCanonDevice { bits } => write!(f, "den_slots non-canonical device ext3 (err=0x{bits:x})"),
            DenSlotsErr::Device(e) => write!(f, "den_slots device: {e:?}"),
            DenSlotsErr::Cuda { rc, at } => write!(f, "den_slots cuda rc={rc} at {at}"),
            DenSlotsErr::ScrubSticky(s) => write!(f, "den_slots sticky scrub failure: {s}"),
        }
    }
}

impl std::error::Error for DenSlotsErr {}

impl From<DevErr> for DenSlotsErr {
    fn from(e: DevErr) -> Self {
        DenSlotsErr::Device(e)
    }
}

fn check_scrub_healthy() -> Result<(), DenSlotsErr> {
    if SCRUB_FAILED.load(Ordering::Acquire) {
        return Err(DenSlotsErr::ScrubSticky("prior secret device scrub failed"));
    }
    Ok(())
}

fn check_canon_e3(v: [u64; 3], what: &'static str) -> Result<(), DenSlotsErr> {
    if v[0] < GL_P && v[1] < GL_P && v[2] < GL_P {
        Ok(())
    } else {
        Err(DenSlotsErr::NonCanonical(what))
    }
}

/// `kappa` is public (a transcript point), so a host branch is allowed. At
/// `kappa == 0` the wire value `a` equals the clear block total.
fn check_kappa_nonzero(kappa: [u64; 3]) -> Result<(), DenSlotsErr> {
    if kappa == [0u64; 3] {
        return Err(DenSlotsErr::ZeroKappa);
    }
    Ok(())
}

/// Public layer geometry for Den-slot packing (`S = 2^log_s`, `H` heads, `NB` E3 blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenSlotShape {
    pub log_s: usize,
    pub heads: usize,
    pub e3_blocks: usize,
}

impl DenSlotShape {
    pub fn new(log_s: usize, heads: usize, e3_blocks: usize) -> Result<Self, DenSlotsErr> {
        if log_s == 0 || log_s > MAX_LOG_S {
            return Err(DenSlotsErr::Shape("log_s must be in 1..=24"));
        }
        if heads == 0 || heads > MAX_HEADS {
            return Err(DenSlotsErr::Shape("heads must be in 1..=4096"));
        }
        if !(MIN_BLOCKS..=MAX_BLOCKS).contains(&e3_blocks) {
            return Err(DenSlotsErr::Shape("e3_blocks must be in 2..=8"));
        }
        let hb = ceil_log2(heads);
        if log_s + hb > MAX_NDEN {
            return Err(DenSlotsErr::Shape("n_den exceeds 30"));
        }
        Ok(DenSlotShape { log_s, heads, e3_blocks })
    }

    pub fn s(self) -> usize {
        1usize << self.log_s
    }

    pub fn head_bits(self) -> usize {
        ceil_log2(self.heads)
    }

    pub fn n_den(self) -> usize {
        self.log_s + self.head_bits()
    }

    pub fn cells_per_slot(self) -> usize {
        1usize << self.n_den()
    }

    pub fn active_cells(self) -> usize {
        self.heads * self.s()
    }

    /// Total `u64` words across `[u | ul | c]`.
    pub fn packed_words(self) -> usize {
        DEN_SLOTS * self.cells_per_slot()
    }

    /// Total `u64` words for one zero-extended `GF(p^3)` tree leaf table (`2 * N * 3`).
    pub fn tree_words(self) -> usize {
        2 * self.cells_per_slot() * 3
    }
}

fn ceil_log2(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as usize
    }
}

/// RAII guard that zeroes a borrowed mutable `u64` secret slice with volatile stores
/// on BOTH normal drop AND panic unwind.
pub struct ScrubSliceGuard<'a>(&'a mut [u64]);

impl<'a> ScrubSliceGuard<'a> {
    pub fn new(slice: &'a mut [u64]) -> Self {
        ScrubSliceGuard(slice)
    }

    pub fn as_slice(&self) -> &[u64] {
        self.0
    }
}

impl std::ops::Deref for ScrubSliceGuard<'_> {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        self.0
    }
}

impl std::ops::DerefMut for ScrubSliceGuard<'_> {
    fn deref_mut(&mut self) -> &mut [u64] {
        self.0
    }
}

impl Drop for ScrubSliceGuard<'_> {
    fn drop(&mut self) {
        for w in self.0.iter_mut() {
            // SAFETY: valid mutable slice element; volatile zero prevents dead-store elimination.
            unsafe { std::ptr::write_volatile(w, 0) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Host secret staging buffer whose entire capacity is zeroed with volatile
/// stores on drop and panic unwind (`zkml_reduction::wipe::scrub_vec`).
pub struct ScrubbedHostU64 {
    buf: Vec<u64>,
}

impl ScrubbedHostU64 {
    pub fn new(buf: Vec<u64>) -> Self {
        ScrubbedHostU64 { buf }
    }

    pub fn as_slice(&self) -> &[u64] {
        &self.buf
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

impl std::ops::Deref for ScrubbedHostU64 {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        &self.buf
    }
}

impl std::ops::DerefMut for ScrubbedHostU64 {
    fn deref_mut(&mut self) -> &mut [u64] {
        &mut self.buf
    }
}

#[cfg(test)]
thread_local! {
    static HOST_SCRUB_LOG: std::cell::RefCell<Vec<(usize, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
    static DEN_SCRUB_HOOK_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DEN_CANARY_BEFORE_SCRUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DEN_SCRUB_READBACK: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Drop for ScrubbedHostU64 {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.buf);
        #[cfg(test)]
        {
            let cap = self.buf.capacity();
            let ptr = self.buf.as_ptr();
            // SAFETY: capacity words are allocated and were just zeroed by `scrub_vec`.
            let all_zero = (0..cap).all(|i| unsafe { std::ptr::read_volatile(ptr.add(i)) } == 0);
            HOST_SCRUB_LOG.with(|log| log.borrow_mut().push((cap, all_zero)));
        }
    }
}

/// Device-resident `Class::Secret` `u64` buffer. Never pooled; zeroes every
/// word on device and synchronizes before freeing on drop or error.
pub struct SecretDevU64 {
    buf: Option<DevBuf<u64>>,
    stream: Stream,
    len: usize,
}

impl SecretDevU64 {
    pub fn alloc_uninit(len: usize, stream: Stream) -> Result<Self, DenSlotsErr> {
        check_scrub_healthy()?;
        if len == 0 {
            return Err(DenSlotsErr::Shape("SecretDevU64 len must be > 0"));
        }
        let buf = DevBuf::<u64>::uninit_on(len, Class::Secret, stream)?;
        Ok(SecretDevU64 { buf: Some(buf), stream, len })
    }

    pub fn upload_from_host(host: &[u64], stream: Stream) -> Result<Self, DenSlotsErr> {
        check_scrub_healthy()?;
        if host.is_empty() {
            return Err(DenSlotsErr::Shape("SecretDevU64 upload must be non-empty"));
        }
        let buf = DevBuf::<u64>::upload_on(host, Class::Secret, stream)?;
        Ok(SecretDevU64 { buf: Some(buf), stream, len: host.len() })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn class(&self) -> Class {
        self.buf.as_ref().map_or(Class::Secret, DevBuf::class)
    }

    pub fn stream(&self) -> Stream {
        self.stream
    }

    pub fn as_ptr(&self) -> *const u64 {
        self.buf.as_ref().map_or(std::ptr::null(), DevBuf::ptr)
    }

    pub fn as_mut_ptr(&mut self) -> *mut u64 {
        self.buf.as_mut().map_or(std::ptr::null_mut(), DevBuf::ptr_mut)
    }

    /// Explicitly zeroes device memory, synchronizes, and frees via scrubbed path.
    pub fn scrub_now(&mut self) -> Result<(), DenSlotsErr> {
        let Some(mut buf) = self.buf.take() else {
            return Ok(());
        };
        let bytes = self
            .len
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or(DenSlotsErr::Shape("SecretDevU64 byte size overflow"))?;

        #[cfg(test)]
        let canary_before = DEN_CANARY_BEFORE_SCRUB.with(|c| c.get());

        #[cfg(test)]
        if canary_before && DEN_SCRUB_HOOK_ARMED.with(|a| a.get()) {
            let mut before = vec![0u64; self.len];
            // SAFETY: test-only canary readback before memset to prove memory holds secret.
            let rc_r = unsafe {
                k2_ffi::zkml_1to1_k2_d2h_by(
                    before.as_mut_ptr() as *mut c_void,
                    buf.ptr() as *const c_void,
                    bytes,
                    self.stream.raw(),
                    0,
                )
            };
            if rc_r == 0 {
                DEN_SCRUB_READBACK.with(|r| r.borrow_mut().push(before));
            }
        }

        // SAFETY: `buf` owns `bytes` valid device bytes on `self.stream`.
        let rc = unsafe {
            k2_ffi::zkml_1to1_k2_memset_async(buf.ptr_mut() as *mut c_void, 0, bytes, self.stream.raw())
        };
        if rc != 0 {
            SCRUB_FAILED.store(true, Ordering::Release);
            std::mem::forget(buf);
            return Err(DenSlotsErr::Cuda { rc, at: "den_slots::scrub_now memset" });
        }
        if let Err(e) = self.stream.sync("den_slots::scrub_now sync") {
            SCRUB_FAILED.store(true, Ordering::Release);
            std::mem::forget(buf);
            return Err(DenSlotsErr::Device(e));
        }

        #[cfg(test)]
        if !canary_before && DEN_SCRUB_HOOK_ARMED.with(|a| a.get()) {
            let mut after = vec![0xA5A5_A5A5_A5A5_A5A5u64; self.len];
            // SAFETY: test-only scrub verification readback after memset+sync, before free.
            let rc_r = unsafe {
                k2_ffi::zkml_1to1_k2_d2h_by(
                    after.as_mut_ptr() as *mut c_void,
                    buf.ptr() as *const c_void,
                    bytes,
                    self.stream.raw(),
                    0,
                )
            };
            if rc_r == 0 {
                DEN_SCRUB_READBACK.with(|r| r.borrow_mut().push(after));
            }
        }

        buf.drop_synced(true);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn download_for_test(&self) -> Result<ScrubbedHostU64, DenSlotsErr> {
        let buf = self.buf.as_ref().ok_or(DenSlotsErr::Shape("SecretDevU64 already scrubbed"))?;
        let raw = buf.download_on(self.stream)?;
        Ok(ScrubbedHostU64::new(raw))
    }
}

impl Drop for SecretDevU64 {
    fn drop(&mut self) {
        let _ = self.scrub_now();
    }
}

/// Device-resident packed Den slots `[u | ul | c]` (`3 * cells_per_slot` `u64` words).
pub struct DenSlotsBuf {
    shape: DenSlotShape,
    packed: SecretDevU64,
}

impl DenSlotsBuf {
    pub fn shape(&self) -> DenSlotShape {
        self.shape
    }

    pub fn packed(&self) -> &SecretDevU64 {
        &self.packed
    }

    pub fn packed_mut(&mut self) -> &mut SecretDevU64 {
        &mut self.packed
    }

    pub fn cells_per_slot(&self) -> usize {
        self.shape.cells_per_slot()
    }
}

/// Device-resident zero-extended `GF(p^3)` Den prologue range-tree leaf tables
/// (`q_ul`, `q_utop`, `q_c`), each `2 * N` `ext3` elements (`6 * N` `u64` words).
pub struct DenTreeLeavesBuf {
    pub shape: DenSlotShape,
    pub q_ul: SecretDevU64,
    pub q_utop: SecretDevU64,
    pub q_c: SecretDevU64,
}

/// Output of D29 r2 padded exp-split arithmetic on device.
/// Only `u_wire` and `a_wire` may cross D2H; `o_d_secret` stays `Class::Secret`.
pub struct D29PadSplitOut {
    pub heads: u32,
    pub n_blocks: u32,
    pub u_wire: DevBuf<u64>,
    pub a_wire: DevBuf<u64>,
    pub o_d_secret: SecretDevU64,
    stream: Stream,
}

impl D29PadSplitOut {
    /// Downloads only the masked wire values `(a, u)` (`Class::Work`); never copies `o_d_secret`.
    pub fn download_wire(&self) -> Result<(Vec<[u64; 3]>, Vec<[u64; 3]>), DenSlotsErr> {
        let a_raw = self.a_wire.download_on(self.stream)?;
        let u_raw = self.u_wire.download_on(self.stream)?;
        let a = a_raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let u = u_raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        Ok((a, u))
    }
}

fn read_err_word(err_buf: &DevBuf<u32>, stream: Stream) -> Result<u32, DenSlotsErr> {
    let v = err_buf.download_on(stream)?;
    Ok(v[0])
}

/// Async device-only Den-slot packing into caller-provided buffers (zero D2H).
pub fn pack_den_slots_into_dev(
    shape: DenSlotShape,
    d_in: &SecretDevU64,
    out_packed: &mut SecretDevU64,
    err_buf: &mut DevBuf<u32>,
    stream: Stream,
) -> Result<(), DenSlotsErr> {
    check_scrub_healthy()?;
    if d_in.len() != shape.active_cells() {
        return Err(DenSlotsErr::Shape("d_in length != active_cells"));
    }
    if out_packed.len() != shape.packed_words() {
        return Err(DenSlotsErr::Shape("out_packed length != 3 * cells_per_slot"));
    }
    if err_buf.len() != 1 {
        return Err(DenSlotsErr::Shape("err_buf length != 1"));
    }
    // SAFETY: lengths validated above; stream is valid CUDA compute stream.
    let rc = unsafe {
        zkml_1to1_db_den_pack(
            d_in.as_ptr(),
            shape.active_cells() as u64,
            shape.cells_per_slot() as u64,
            out_packed.as_mut_ptr(),
            err_buf.ptr_mut() as *mut u32,
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(DenSlotsErr::Cuda { rc, at: "zkml_1to1_db_den_pack" });
    }
    Ok(())
}

/// Packs device-resident secret denominators `D_b in [1, 2^32]` into
/// device-resident `Class::Secret` `[u | ul | c]` slots. Only the 4-byte
/// refusal bit crosses D2H; on refusal `packed` is scrubbed on drop.
pub fn pack_den_slots_dev(
    shape: DenSlotShape,
    d_in: &SecretDevU64,
    stream: Stream,
) -> Result<DenSlotsBuf, DenSlotsErr> {
    check_scrub_healthy()?;
    let mut packed = SecretDevU64::alloc_uninit(shape.packed_words(), stream)?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)?;
    pack_den_slots_into_dev(shape, d_in, &mut packed, &mut err_buf, stream)?;
    let bits = read_err_word(&err_buf, stream)?;
    if (bits & ERR_DEN_RANGE) != 0 {
        drop(packed);
        return Err(DenSlotsErr::DenRange { bits });
    }
    if bits != 0 {
        drop(packed);
        return Err(DenSlotsErr::SlotInvalid { bits });
    }
    Ok(DenSlotsBuf { shape, packed })
}

/// Builds the 3 zero-extended `GF(p^3)` Den prologue range-tree leaf tables
/// from a raw device-resident packed buffer (`[u | ul | c]`).
pub fn build_den_tree_leaves_from_raw_dev(
    shape: DenSlotShape,
    packed: &SecretDevU64,
    mu: [u64; 3],
    gamma: [u64; 3],
    stream: Stream,
) -> Result<DenTreeLeavesBuf, DenSlotsErr> {
    check_scrub_healthy()?;
    check_canon_e3(mu, "mu")?;
    check_canon_e3(gamma, "gamma")?;
    if packed.len() != shape.packed_words() {
        return Err(DenSlotsErr::Shape("packed length != 3 * cells_per_slot"));
    }
    let tw = shape.tree_words();
    let mut q_ul = SecretDevU64::alloc_uninit(tw, stream)?;
    let mut q_utop = SecretDevU64::alloc_uninit(tw, stream)?;
    let mut q_c = SecretDevU64::alloc_uninit(tw, stream)?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)?;

    // SAFETY: all device buffers match validated `shape` lengths; stream valid.
    let rc = unsafe {
        zkml_1to1_db_den_tree_leaves(
            packed.as_ptr(),
            shape.cells_per_slot() as u64,
            mu[0],
            mu[1],
            mu[2],
            gamma[0],
            gamma[1],
            gamma[2],
            q_ul.as_mut_ptr(),
            q_utop.as_mut_ptr(),
            q_c.as_mut_ptr(),
            err_buf.ptr_mut() as *mut u32,
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(DenSlotsErr::Cuda { rc, at: "zkml_1to1_db_den_tree_leaves" });
    }
    let bits = read_err_word(&err_buf, stream)?;
    if bits != 0 {
        drop(q_ul);
        drop(q_utop);
        drop(q_c);
        return Err(DenSlotsErr::SlotInvalid { bits });
    }
    Ok(DenTreeLeavesBuf { shape, q_ul, q_utop, q_c })
}

/// Builds the 3 zero-extended `GF(p^3)` Den prologue range-tree leaf tables
/// from validated device-resident `DenSlotsBuf`.
pub fn build_den_tree_leaves_dev(
    slots: &DenSlotsBuf,
    mu: [u64; 3],
    gamma: [u64; 3],
    stream: Stream,
) -> Result<DenTreeLeavesBuf, DenSlotsErr> {
    build_den_tree_leaves_from_raw_dev(slots.shape, &slots.packed, mu, gamma, stream)
}

/// Runs D29 r2 constant-flow `pad_add` + `offset_d` on device in `GF(p^3)`.
/// `v_in`, `pads_in`, `mav_in`, and `o_d_secret` stay device-resident `Class::Secret`.
pub fn d29_pad_split_dev(
    heads: u32,
    n_blocks: u32,
    kappa: [u64; 3],
    v_in: &SecretDevU64,
    pads_in: &SecretDevU64,
    mav_in: &SecretDevU64,
    stream: Stream,
) -> Result<D29PadSplitOut, DenSlotsErr> {
    check_scrub_healthy()?;
    check_canon_e3(kappa, "kappa")?;
    check_kappa_nonzero(kappa)?;
    let h = heads as usize;
    let m = n_blocks as usize;
    if h == 0 || h > MAX_HEADS || !(MIN_BLOCKS..=MAX_BLOCKS).contains(&m) {
        return Err(DenSlotsErr::Shape("invalid heads or n_blocks"));
    }
    if v_in.len() != h * m * 3 {
        return Err(DenSlotsErr::Shape("v_in length != heads * n_blocks * 3"));
    }
    if pads_in.len() != h * (m - 1) * 3 {
        return Err(DenSlotsErr::Shape("pads_in length != heads * (n_blocks - 1) * 3"));
    }
    if mav_in.len() != h * 3 {
        return Err(DenSlotsErr::Shape("mav_in length != heads * 3"));
    }

    let mut u_wire = DevBuf::<u64>::uninit_on(h * m * 3, Class::Work, stream)?;
    let mut a_wire = DevBuf::<u64>::uninit_on(h * 3, Class::Work, stream)?;
    let mut o_d_secret = SecretDevU64::alloc_uninit(h * 3, stream)?;
    let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, stream)?;

    // SAFETY: all device buffers match validated dimensions; stream valid.
    let rc = unsafe {
        zkml_1to1_db_d29_pad_split(
            v_in.as_ptr(),
            pads_in.as_ptr(),
            mav_in.as_ptr(),
            heads,
            n_blocks,
            kappa[0],
            kappa[1],
            kappa[2],
            u_wire.ptr_mut(),
            a_wire.ptr_mut(),
            o_d_secret.as_mut_ptr(),
            err_buf.ptr_mut() as *mut u32,
            stream.raw(),
        )
    };
    if rc != 0 {
        return Err(DenSlotsErr::Cuda { rc, at: "zkml_1to1_db_d29_pad_split" });
    }
    let bits = read_err_word(&err_buf, stream)?;
    if bits != 0 {
        drop(o_d_secret);
        return Err(DenSlotsErr::NonCanonDevice { bits });
    }
    Ok(D29PadSplitOut { heads, n_blocks, u_wire, a_wire, o_d_secret, stream })
}

pub const MAX_LAYERS_V6: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveDenProveCfg {
    pub layer: u32,
    pub shape: DenSlotShape,
}

impl LiveDenProveCfg {
    pub fn new(layer: u32, shape: DenSlotShape) -> Result<Self, DenSlotsErr> {
        if layer >= MAX_LAYERS_V6 {
            return Err(DenSlotsErr::Shape("LiveDenProveCfg layer must be in 0..16"));
        }
        Ok(LiveDenProveCfg { layer, shape })
    }
}

pub struct LayerDenState {
    cfg: LiveDenProveCfg,
    stream: Stream,
    slots: Option<DenSlotsBuf>,
    leaves: Option<DenTreeLeavesBuf>,
    split_out: Option<D29PadSplitOut>,
    pads_dev: Option<SecretDevU64>,
    mav_dev: Option<SecretDevU64>,
    den_pads_dev: Option<SecretDevU64>,
    wire_a: Vec<[u64; 3]>,
    wire_u: Vec<[u64; 3]>,
    peak_bytes: usize,
    split_next: usize,
    per_head: bool,
}

/// Refusal names of the per-head D29 split ([`LayerDenState::run_d29_split_head_dev`]).
pub const NAME_SPLIT_TWICE: &str = "0xF6 D29 split: head already split";
pub const NAME_SPLIT_ORDER: &str = "0xF6 D29 split: head out of order";
pub const NAME_SPLIT_NO_SECRETS: &str = "0xF6 D29 split: layer pads, m_av or Den pads absent";
pub const NAME_SPLIT_ATTACHED: &str = "0xF6 D29 split: layer secrets attached twice";

impl LayerDenState {
    /// Phase 1 (commit-before-challenge, P2): pack secret Den slots `[u | ul | c]` purely on GPU
    /// BEFORE P2 Den-root absorb and BEFORE `RG_MU`/`RG_GAMMA` challenges exist.
    pub fn pack_layer_den_dev(
        cfg: LiveDenProveCfg,
        d_in: &SecretDevU64,
        stream: Stream,
    ) -> Result<Self, DenSlotsErr> {
        if cfg.layer >= MAX_LAYERS_V6 {
            return Err(DenSlotsErr::Shape("LayerDenState layer must be in 0..16"));
        }
        let slots = pack_den_slots_dev(cfg.shape, d_in, stream)?;
        let peak_bytes = cfg.shape.packed_words() * 8;
        Ok(LayerDenState {
            cfg,
            stream,
            slots: Some(slots),
            leaves: None,
            split_out: None,
            pads_dev: None,
            mav_dev: None,
            den_pads_dev: None,
            wire_a: Vec::new(),
            wire_u: Vec::new(),
            peak_bytes,
            split_next: 0,
            per_head: false,
        })
    }

    pub fn build_leaves_after_challenge(
        &mut self,
        mu: [u64; 3],
        gamma: [u64; 3],
    ) -> Result<(), DenSlotsErr> {
        let slots = self.slots.as_ref().ok_or(DenSlotsErr::Shape("den slots not packed"))?;
        let leaves = build_den_tree_leaves_dev(slots, mu, gamma, self.stream)?;
        self.leaves = Some(leaves);
        self.peak_bytes = self.peak_bytes.max(self.live_table_bytes());
        Ok(())
    }

    /// Convenience 1-shot wrapper (Phase 1 + Phase 2) when `mu` and `gamma` are already drawn.
    pub fn prepare_layer_den_dev(
        cfg: LiveDenProveCfg,
        d_in: &SecretDevU64,
        mu: [u64; 3],
        gamma: [u64; 3],
        stream: Stream,
    ) -> Result<Self, DenSlotsErr> {
        let mut s = Self::pack_layer_den_dev(cfg, d_in, stream)?;
        s.build_leaves_after_challenge(mu, gamma)?;
        Ok(s)
    }

    /// Upload a `ScrubbedHostU64` PRF staging buffer to `Class::Secret` device memory and
    /// immediately drop & volatile-zero the host buffer (even on upload error).
    pub fn upload_scrubbed_host(
        host: ScrubbedHostU64,
        stream: Stream,
    ) -> Result<SecretDevU64, DenSlotsErr> {
        let dev = SecretDevU64::upload_from_host(&host, stream)?;
        drop(host);
        Ok(dev)
    }

    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    pub fn eval_e3_dclaim_dev(
        &self,
        eng: &crate::gpu1to1::ak3::Eng,
        pt: &[[u64; 3]],
        ia: usize,
        ib: usize,
    ) -> Result<[[u64; 3]; 2], DenSlotsErr> {
        check_scrub_healthy()?;
        let slots = self.slots.as_ref().ok_or(DenSlotsErr::Shape("den slots not packed"))?;
        let n = self.cfg.shape.cells_per_slot();
        if pt.len() != self.cfg.shape.n_den() {
            return Err(DenSlotsErr::Shape("eval_e3_dclaim_dev pt.len() != n_den"));
        }
        let pu_ptr = self.secret_den_pad_ptr(ia)?;
        let pc_ptr = self.secret_den_pad_ptr(ib)?;
        let eng_st = eng.stream();
        let tab = eng.eq(pt).map_err(|_| DenSlotsErr::Shape("eval_e3_dclaim_dev eng.eq failed"))?;

        // v_sec holds 2 heads x 2 blocks x 3 u64 = 12 words: [y_u, 0, y_c, 0].
        // pads_sec holds 2 heads x 1 block x 3 u64 = 6 words: [p_u, p_c].
        // mav_sec holds 2 heads x 3 u64 = 6 zero words.
        let mut v_sec = SecretDevU64::alloc_uninit(12, eng_st)?;
        let mut pads_sec = SecretDevU64::alloc_uninit(6, eng_st)?;
        let mav_sec = Self::upload_scrubbed_host(ScrubbedHostU64::new(vec![0u64; 6]), eng_st)?;

        // Zero v_sec so block-1 slots are canonical zero, then write y_u (idx 0) and y_c (idx 6) on GPU.
        let rc_z = unsafe {
            k2_ffi::zkml_1to1_k2_memset_async(v_sec.as_mut_ptr() as *mut c_void, 0, 12 * 8, eng_st.raw())
        };
        if rc_z != 0 {
            return Err(DenSlotsErr::Cuda { rc: rc_z, at: "eval_e3_dclaim_dev memset" });
        }
        let u_ptr = slots.packed().as_ptr();
        // SAFETY: packed holds [u | ul | c] with `n` u64 words each; v_sec has 12 words.
        let c_ptr = unsafe { slots.packed().as_ptr().add(2 * n) };
        unsafe {
            eng.dot_into_dev(&tab, u_ptr, 1, v_sec.as_mut_ptr())
                .map_err(|_| DenSlotsErr::Shape("eval_e3_dclaim_dev dot_into_dev U failed"))?;
            eng.dot_into_dev(&tab, c_ptr, 1, v_sec.as_mut_ptr().add(6))
                .map_err(|_| DenSlotsErr::Shape("eval_e3_dclaim_dev dot_into_dev C failed"))?;
        }
        // D2D copy p_u -> pads_sec[0..3], p_c -> pads_sec[3..6] (zero Secret D2H!).
        let rc_p0 = unsafe {
            crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(pads_sec.as_mut_ptr(), pu_ptr, 3, eng_st.raw())
        };
        let rc_p1 = unsafe {
            crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(pads_sec.as_mut_ptr().add(3), pc_ptr, 3, eng_st.raw())
        };
        if rc_p0 != 0 || rc_p1 != 0 {
            return Err(DenSlotsErr::Cuda {
                rc: if rc_p0 != 0 { rc_p0 } else { rc_p1 },
                at: "eval_e3_dclaim_dev d2d pads",
            });
        }
        // Run constant-flow pad_add on GPU: u_wire[0] = y_u + p_u, u_wire[2] = y_c + p_c!
        let out = d29_pad_split_dev(2, 2, [1, 0, 0], &v_sec, &pads_sec, &mav_sec, eng_st)?;
        let (_a, u) = out.download_wire()?;
        // v_sec, pads_sec, mav_sec, and out.o_d_secret scrub on drop automatically!
        Ok([u[0], u[2]])
    }

    pub fn cfg(&self) -> LiveDenProveCfg {
        self.cfg
    }

    pub fn layer(&self) -> u32 {
        self.cfg.layer
    }

    pub fn shape(&self) -> DenSlotShape {
        self.cfg.shape
    }

    pub fn slots(&self) -> Option<&DenSlotsBuf> {
        self.slots.as_ref()
    }

    pub fn leaves(&self) -> Option<&DenTreeLeavesBuf> {
        self.leaves.as_ref()
    }

    /// Run D29 r2 padded split on GPU (`k_d29_pad_split`) and download ONLY the public masked wire
    /// values `(a_wire, u_wire)`. Secret `v_in`, `pads_dev`, `mav_dev`, `o_d_secret`, and
    /// `den_pads_dev` stay strictly in `Class::Secret` on GPU (zero Secret D2H).
    pub fn run_d29_split_dev(
        &mut self,
        kappa: [u64; 3],
        v_in: &SecretDevU64,
        pads_dev: SecretDevU64,
        mav_dev: SecretDevU64,
        den_pads_dev: SecretDevU64,
    ) -> Result<(&[[u64; 3]], &[[u64; 3]]), DenSlotsErr> {
        if self.per_head {
            return Err(DenSlotsErr::Shape(NAME_SPLIT_ATTACHED));
        }
        let out = d29_pad_split_dev(
            self.cfg.shape.heads as u32,
            self.cfg.shape.e3_blocks as u32,
            kappa,
            v_in,
            &pads_dev,
            &mav_dev,
            self.stream,
        )?;
        let (a, u) = out.download_wire()?;
        let extra = (pads_dev.len() + mav_dev.len() + den_pads_dev.len() + out.o_d_secret.len()) * 8;
        self.peak_bytes = self.peak_bytes.max(self.live_table_bytes() + extra);
        self.split_out = Some(out);
        self.pads_dev = Some(pads_dev);
        self.mav_dev = Some(mav_dev);
        self.den_pads_dev = Some(den_pads_dev);
        self.wire_a = a;
        self.wire_u = u;
        self.split_next = self.cfg.shape.heads;
        Ok((&self.wire_a, &self.wire_u))
    }

    /// Run D29 r2 padded split on GPU with per-head `kappa_av[h]` (`k_d29_pad_split`),
    /// keeping `v_in`, `pads_dev`, `mav_dev`, `o_d_secret`, and `den_pads_dev` strictly in
    /// `Class::Secret` on GPU (zero Secret D2H; downloads ONLY public `(a_wire, u_wire)`).
    pub fn run_d29_split_per_head_dev(
        &mut self,
        kappas: &[[u64; 3]],
        v_in: &SecretDevU64,
        pads_dev: SecretDevU64,
        mav_dev: SecretDevU64,
        den_pads_dev: SecretDevU64,
    ) -> Result<(&[[u64; 3]], &[[u64; 3]]), DenSlotsErr> {
        check_scrub_healthy()?;
        if self.per_head {
            return Err(DenSlotsErr::Shape(NAME_SPLIT_ATTACHED));
        }
        let h_cnt = self.cfg.shape.heads;
        let m = self.cfg.shape.e3_blocks;
        if kappas.len() != h_cnt {
            return Err(DenSlotsErr::Shape("kappas length != heads"));
        }
        if v_in.len() != h_cnt * m * 3
            || pads_dev.len() != h_cnt * (m - 1) * 3
            || mav_dev.len() != h_cnt * 3
        {
            return Err(DenSlotsErr::Shape("per-head d29 buffer length mismatch"));
        }
        for &k in kappas {
            check_canon_e3(k, "kappa")?;
            check_kappa_nonzero(k)?;
        }
        let mut u_wire = DevBuf::<u64>::uninit_on(h_cnt * m * 3, Class::Work, self.stream)?;
        let mut a_wire = DevBuf::<u64>::uninit_on(h_cnt * 3, Class::Work, self.stream)?;
        let mut o_d_secret = SecretDevU64::alloc_uninit(h_cnt * 3, self.stream)?;
        let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, self.stream)?;
        for (h, &k) in kappas.iter().enumerate() {
            // SAFETY: offsets validated above; all device pointers live on `self.stream`.
            let rc = unsafe {
                zkml_1to1_db_d29_pad_split(
                    v_in.as_ptr().add(h * m * 3),
                    pads_dev.as_ptr().add(h * (m - 1) * 3),
                    mav_dev.as_ptr().add(h * 3),
                    1,
                    m as u32,
                    k[0],
                    k[1],
                    k[2],
                    u_wire.ptr_mut().add(h * m * 3),
                    a_wire.ptr_mut().add(h * 3),
                    o_d_secret.as_mut_ptr().add(h * 3),
                    err_buf.ptr_mut() as *mut u32,
                    self.stream.raw(),
                )
            };
            if rc != 0 {
                drop(o_d_secret);
                return Err(DenSlotsErr::Cuda { rc, at: "zkml_1to1_db_d29_pad_split" });
            }
        }
        let bits = read_err_word(&err_buf, self.stream)?;
        if bits != 0 {
            drop(o_d_secret);
            return Err(DenSlotsErr::NonCanonDevice { bits });
        }
        let out = D29PadSplitOut {
            heads: h_cnt as u32,
            n_blocks: m as u32,
            u_wire,
            a_wire,
            o_d_secret,
            stream: self.stream,
        };
        let (a, u) = out.download_wire()?;
        let extra = (pads_dev.len() + mav_dev.len() + den_pads_dev.len() + out.o_d_secret.len()) * 8;
        self.peak_bytes = self.peak_bytes.max(self.live_table_bytes() + extra);
        self.split_out = Some(out);
        self.pads_dev = Some(pads_dev);
        self.mav_dev = Some(mav_dev);
        self.den_pads_dev = Some(den_pads_dev);
        self.wire_a = a;
        self.wire_u = u;
        self.split_next = h_cnt;
        Ok((&self.wire_a, &self.wire_u))
    }

    /// Attach the layer's D29 secrets once (`pads`, `m_av` and Den pads of every head, all
    /// `Class::Secret`) and the zeroed split outputs; [`Self::run_d29_split_head_dev`] then
    /// writes 1 head slot per call and never moves or replaces these buffers.
    pub fn attach_split_secrets_dev(
        &mut self,
        pads_dev: SecretDevU64,
        mav_dev: SecretDevU64,
        den_pads_dev: SecretDevU64,
    ) -> Result<(), DenSlotsErr> {
        check_scrub_healthy()?;
        if self.per_head || self.split_out.is_some() || self.pads_dev.is_some() {
            return Err(DenSlotsErr::Shape(NAME_SPLIT_ATTACHED));
        }
        let h_cnt = self.cfg.shape.heads;
        let m = self.cfg.shape.e3_blocks;
        if m < MIN_BLOCKS || pads_dev.len() != h_cnt * (m - 1) * 3 || mav_dev.len() != h_cnt * 3 || den_pads_dev.is_empty() {
            return Err(DenSlotsErr::Shape("per-head d29 buffer length mismatch"));
        }
        let u_wire = DevBuf::<u64>::zeroed_on(h_cnt * m * 3, Class::Work, self.stream)?;
        let a_wire = DevBuf::<u64>::zeroed_on(h_cnt * 3, Class::Work, self.stream)?;
        let o_d_secret = SecretDevU64::alloc_uninit(h_cnt * 3, self.stream)?;
        self.split_out = Some(D29PadSplitOut { heads: h_cnt as u32, n_blocks: m as u32, u_wire, a_wire, o_d_secret, stream: self.stream });
        self.pads_dev = Some(pads_dev);
        self.mav_dev = Some(mav_dev);
        self.den_pads_dev = Some(den_pads_dev);
        self.wire_a = vec![[0u64; 3]; h_cnt];
        self.wire_u = vec![[0u64; 3]; h_cnt * m];
        self.split_next = 0;
        self.per_head = true;
        self.peak_bytes = self.peak_bytes.max(self.live_table_bytes() + (h_cnt * m * 3 + h_cnt * 3) * 8);
        Ok(())
    }

    /// D29 split of head `h` alone (`k_d29_pad_split` at `heads = 1` offsets) on the attached
    /// layer secrets: writes `o_d[h]`, `a_wire[h]` and `u_wire[h * nb .. h * nb + nb]` only and
    /// returns `a_wire[h]`. Heads run once each, in order `0, 1, ..`. Zero Secret D2H.
    pub fn run_d29_split_head_dev(&mut self, h: usize, v_in_h: &SecretDevU64, kappa: [u64; 3]) -> Result<[u64; 3], DenSlotsErr> {
        check_scrub_healthy()?;
        check_canon_e3(kappa, "kappa")?;
        check_kappa_nonzero(kappa)?;
        let h_cnt = self.cfg.shape.heads;
        let m = self.cfg.shape.e3_blocks;
        if !self.per_head {
            return Err(DenSlotsErr::Shape(NAME_SPLIT_NO_SECRETS));
        }
        if h >= h_cnt || h > self.split_next {
            return Err(DenSlotsErr::Shape(NAME_SPLIT_ORDER));
        }
        if h < self.split_next {
            return Err(DenSlotsErr::Shape(NAME_SPLIT_TWICE));
        }
        if v_in_h.len() != m * 3 {
            return Err(DenSlotsErr::Shape("v_in length != n_blocks * 3"));
        }
        let (Some(pads), Some(mav), Some(_), Some(out)) =
            (self.pads_dev.as_ref(), self.mav_dev.as_ref(), self.den_pads_dev.as_ref(), self.split_out.as_mut())
        else {
            return Err(DenSlotsErr::Shape(NAME_SPLIT_NO_SECRETS));
        };
        let mut err_buf = DevBuf::<u32>::zeroed_on(1, Class::Work, self.stream)?;
        // SAFETY: `attach_split_secrets_dev` sized every buffer for `heads`; `h < heads`.
        let rc = unsafe {
            zkml_1to1_db_d29_pad_split(
                v_in_h.as_ptr(),
                pads.as_ptr().add(h * (m - 1) * 3),
                mav.as_ptr().add(h * 3),
                1,
                m as u32,
                kappa[0],
                kappa[1],
                kappa[2],
                out.u_wire.ptr_mut().add(h * m * 3),
                out.a_wire.ptr_mut().add(h * 3),
                out.o_d_secret.as_mut_ptr().add(h * 3),
                err_buf.ptr_mut() as *mut u32,
                self.stream.raw(),
            )
        };
        if rc != 0 {
            return Err(DenSlotsErr::Cuda { rc, at: "zkml_1to1_db_d29_pad_split" });
        }
        let bits = read_err_word(&err_buf, self.stream)?;
        if bits != 0 {
            return Err(DenSlotsErr::NonCanonDevice { bits });
        }
        let (a, u) = out.download_wire()?;
        self.wire_a[h] = a[h];
        self.wire_u[h * m..h * m + m].copy_from_slice(&u[h * m..h * m + m]);
        self.split_next = h + 1;
        Ok(self.wire_a[h])
    }

    /// Heads whose D29 split ran (`heads` after the all-heads split).
    pub fn split_heads_done(&self) -> usize {
        self.split_next
    }

    /// True when the layer secrets were attached once for the per-head split.
    pub fn per_head_split(&self) -> bool {
        self.per_head
    }

    pub fn wire_a(&self) -> &[[u64; 3]] {
        &self.wire_a
    }

    pub fn wire_u(&self) -> &[[u64; 3]] {
        &self.wire_u
    }

    /// Device pointer to secret `o_b` (`3` u64 words) for `(head, block)`:
    /// `pads_dev[(h * (nb - 1) + b) * 3]` for `b < nb - 1`, or `o_d_secret[h * 3]` for `b == nb - 1`.
    pub fn secret_ob_ptr(&self, head: usize, block: usize) -> Result<*const u64, DenSlotsErr> {
        let nb = self.cfg.shape.e3_blocks;
        if head >= self.cfg.shape.heads || block >= nb {
            return Err(DenSlotsErr::Shape("secret_ob_ptr head/block out of range"));
        }
        if block + 1 == nb {
            let split = self.split_out.as_ref().ok_or(DenSlotsErr::Shape("d29 split not run"))?;
            // SAFETY: `o_d_secret` holds `heads * 3` words and `head < heads`.
            Ok(unsafe { split.o_d_secret.as_ptr().add(head * 3) })
        } else {
            let pads = self.pads_dev.as_ref().ok_or(DenSlotsErr::Shape("d29 pads not set"))?;
            let idx = (head * (nb - 1) + block) * 3;
            // SAFETY: `pads_dev` holds `heads * (nb - 1) * 3` words.
            Ok(unsafe { pads.as_ptr().add(idx) })
        }
    }

    /// Device pointer to secret Den claim pad (`3` u64 words) at claim index `claim_idx`.
    pub fn secret_den_pad_ptr(&self, claim_idx: usize) -> Result<*const u64, DenSlotsErr> {
        let dp = self.den_pads_dev.as_ref().ok_or(DenSlotsErr::Shape("den_pads not set"))?;
        let off = claim_idx
            .checked_mul(3)
            .ok_or(DenSlotsErr::Shape("den_pad offset overflow"))?;
        if off + 3 > dp.len() {
            return Err(DenSlotsErr::Shape("den_pad claim_idx out of range"));
        }
        // SAFETY: `off + 3 <= dp.len()`.
        Ok(unsafe { dp.as_ptr().add(off) })
    }

    /// Currently held device table bytes (packed + 3 tree leaf tables + secret split buffers).
    pub fn live_table_bytes(&self) -> usize {
        let mut bytes = 0usize;
        if let Some(s) = &self.slots {
            bytes += s.packed().len() * 8;
        }
        if let Some(l) = &self.leaves {
            bytes += (l.q_ul.len() + l.q_utop.len() + l.q_c.len()) * 8;
        }
        if let Some(o) = &self.split_out {
            bytes += o.o_d_secret.len() * 8;
        }
        if let Some(p) = &self.pads_dev {
            bytes += p.len() * 8;
        }
        if let Some(m) = &self.mav_dev {
            bytes += m.len() * 8;
        }
        if let Some(dp) = &self.den_pads_dev {
            bytes += dp.len() * 8;
        }
        bytes
    }

    pub fn peak_table_bytes(&self) -> usize {
        self.peak_bytes
    }

    pub fn free_layer_tables(&mut self) -> Result<usize, DenSlotsErr> {
        let freed = self.live_table_bytes();
        let mut first_err: Option<DenSlotsErr> = None;
        let mut capture = |r: Result<(), DenSlotsErr>| {
            if first_err.is_none() {
                if let Err(e) = r {
                    first_err = Some(e);
                }
            }
        };
        if let Some(mut s) = self.slots.take() {
            capture(s.packed_mut().scrub_now());
        }
        if let Some(mut l) = self.leaves.take() {
            capture(l.q_ul.scrub_now());
            capture(l.q_utop.scrub_now());
            capture(l.q_c.scrub_now());
        }
        if let Some(mut o) = self.split_out.take() {
            capture(o.o_d_secret.scrub_now());
        }
        if let Some(mut p) = self.pads_dev.take() {
            capture(p.scrub_now());
        }
        if let Some(mut m) = self.mav_dev.take() {
            capture(m.scrub_now());
        }
        if let Some(mut dp) = self.den_pads_dev.take() {
            capture(dp.scrub_now());
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(freed)
    }
}

impl Drop for LayerDenState {
    fn drop(&mut self) {
        let _ = self.free_layer_tables();
    }
}
