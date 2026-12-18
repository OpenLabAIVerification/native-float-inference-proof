use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::ptr;

#[cfg(test)]
use crate::gpu1to1::ak3_mem;
use crate::gpu1to1::core::{DevElem, DevErr};
use crate::gpu1to1::k2::{self, Class, DevBuf, Stream};
use zkml_verifier::registration_v4::ew::{self, EwCaps, NormProof, NormSpec};
use zkml_verifier::registration_v4::v6zk::{Refusal, NAME_PCS_KIND};
use zkml_verifier::registration_v4::wrange::{
    eq_point, eq_table, Challenger, Event, FieldCfg, Gl, Kind, Layout, Sponge, Transcript, E3,
    PCS_C2P_V6, PCS_TRUSTING_DEV,
};
use zkml_verifier::Root;

const MAX_SC_BLOCKS: usize = 1024;
const MAX_R_MAT: u32 = 6;
const PAD_STAGE: usize = 65_536;

mod ffi {
    use std::ffi::c_void;

    unsafe extern "C" {
        pub(super) fn zkml_reg_ew_norm_colsum_i32(
            cells: *const i32,
            col_sums: *mut u64,
            n_rows: usize,
            col_bits: u32,
            want_abs: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_ew_norm_zbits(
            col_sums: *const u64,
            z_e3: *mut u64,
            err_flag: *mut u32,
            col_bits: u32,
            k_bits: u32,
            cap: u64,
            kind_bit: u32,
            non_boolean: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_ew_norm_stream_round(
            cells: *const i32,
            eq_r: *const u64,
            w_tab: *const u64,
            partials: *mut u64,
            half: usize,
            w_pair_mask: usize,
            stride: u32,
            want_abs: u32,
            nb: u32,
            em3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_ew_norm_materialize(
            cells: *const i32,
            eq_r: *const u64,
            aa_out: *mut u64,
            sub_len: usize,
            stride: u32,
            want_abs: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_ew_norm_dense_round(
            aa: *const u64,
            w_tab: *const u64,
            zz: *const u64,
            om: *const u64,
            lz: *const u64,
            eq_hi: *const u64,
            eq_in: *const u64,
            partials: *mut u64,
            half: usize,
            w_pair_mask: usize,
            sub_half_log: u32,
            mode: u32,
            nb: u32,
            em3: *const u64,
            lambda3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        // Reused constant-flow C ABI symbols from cuda/reg/wrange.cu.
        pub(super) fn zkml_reg_wrange_eq_table(
            tau: *const u64,
            out: *mut u64,
            n_vars: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_sc_fold(
            src: *const u64,
            dst: *mut u64,
            half: usize,
            r3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_mask_sh(
            coeffs: *const u64,
            out_sh: *mut u64,
            n_vars: u32,
            drop_mask: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_mask_round(
            coeffs: *const u64,
            r_chals: *const u64,
            mask_add: *mut u64,
            eps3: *const u64,
            n_vars: u32,
            round_idx: u32,
            drop_mask: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_finals(
            mm0: *const u64,
            aa0: *const u64,
            hh0: *const u64,
            mu0: *const u64,
            coeffs: *const u64,
            r_chals: *const u64,
            out_finals: *mut u64,
            beta3: *const u64,
            beta2_3: *const u64,
            n_vars: u32,
            drop_mask: u32,
            stream: *mut c_void,
        ) -> i32;

        // Reused constant-flow C ABI symbols from cuda/reg/wrange_stream.cu.
        pub(super) fn zkml_reg_wrange_stream_pad_dot(
            pad_chunk: *const u64,
            eq_r_chunk: *const u64,
            partials: *mut u64,
            dst_slot: *mut u64,
            n_cells: usize,
            max_blocks: u32,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_finalize_msg(
            acc_in: *const u64,
            mask_add: *const u64,
            out_msg: *mut u64,
            zero_const3: *const u64,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_d2d_copy(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;

        pub(super) fn zkml_reg_wrange_stream_zero(
            dst: *mut c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn refuse(name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site: "E(W) norm gpu", detail: detail.into() }
}

fn dev_err(at: &'static str, e: DevErr) -> Refusal {
    refuse(ew::NAME_EW3, format!("{at}: {e:?}"))
}

fn cuda_check(at: &'static str, rc: i32) -> Result<(), Refusal> {
    if rc == 0 {
        Ok(())
    } else {
        Err(refuse(ew::NAME_EW3, format!("{at}: cuda rc={rc}")))
    }
}

/// WR-4: `Class::Secret` buffers scrub on stream 0, so non-main streams fail closed.
fn require_main(s: Stream, at: &'static str) -> Result<(), Refusal> {
    if s.is_main() {
        Ok(())
    } else {
        Err(refuse(
            ew::NAME_EW3,
            format!("{at}: Secret device buffers live on stream 0 only (non-main stream refused)"),
        ))
    }
}

fn a_prime_mode(kind: Kind) -> u32 {
    if kind.a_prime_is_abs() {
        1
    } else if kind.a_prime_is_square() {
        2
    } else {
        0
    }
}

fn scrub_slice_volatile<T>(s: &mut [T]) {
    let byte_len = s.len().saturating_mul(std::mem::size_of::<T>());
    if byte_len > 0 {
        // SAFETY: `s` is a valid exclusive slice of `byte_len` writable bytes.
        unsafe {
            let p = s.as_mut_ptr() as *mut u8;
            for i in 0..byte_len {
                ptr::write_volatile(p.add(i), 0u8);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Host staging buffer scrubbed with volatile zero writes on every drop/unwind.
pub struct ScrubHostVec<T>(Vec<T>);

impl<T> ScrubHostVec<T> {
    pub fn new(v: Vec<T>) -> Self {
        Self(v)
    }

    pub fn extend_from_slice(&mut self, slice: &[T])
    where
        T: Copy,
    {
        self.0.extend_from_slice(slice);
    }
}

impl<T> Deref for ScrubHostVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> DerefMut for ScrubHostVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T> Drop for ScrubHostVec<T> {
    fn drop(&mut self) {
        scrub_slice_volatile(&mut self.0);
    }
}

/// Drop guard scrubbing a borrowed host slice on normal exit or panic unwind.
pub struct ScrubSliceGuard<'a, T>(&'a mut [T]);

impl<'a, T> ScrubSliceGuard<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Self {
        Self(slice)
    }
}

impl<T> Drop for ScrubSliceGuard<'_, T> {
    fn drop(&mut self) {
        scrub_slice_volatile(self.0);
    }
}

/// Device buffer pinned to `Class::Secret`: never pooled, zero-scrubbed before
/// `cudaFree` on drop. No non-test D2H download method exists on this type.
pub struct SecretDevBuf<T: DevElem> {
    buf: DevBuf<T>,
}

impl<T: DevElem> SecretDevBuf<T> {
    pub fn zeroed_on(len: usize, s: Stream) -> Result<Self, Refusal> {
        require_main(s, "SecretDevBuf::zeroed_on")?;
        let buf = DevBuf::<T>::zeroed_on(len, Class::Secret, s)
            .map_err(|e| dev_err("SecretDevBuf::zeroed_on", e))?;
        Ok(Self { buf })
    }

    pub fn upload_on(host: &[T], s: Stream) -> Result<Self, Refusal> {
        require_main(s, "SecretDevBuf::upload_on")?;
        let buf = DevBuf::<T>::upload_on(host, Class::Secret, s)
            .map_err(|e| dev_err("SecretDevBuf::upload_on", e))?;
        Ok(Self { buf })
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.buf.len().saturating_mul(T::BYTES)
    }

    pub fn ptr(&self) -> *const T {
        self.buf.ptr() as *const T
    }

    pub fn mut_ptr(&mut self) -> *mut T {
        self.buf.ptr_mut() as *mut T
    }

    pub fn upload_slice_at(&mut self, off: usize, src: &[T], s: Stream) -> Result<(), Refusal> {
        require_main(s, "SecretDevBuf::upload_slice_at")?;
        if src.is_empty() {
            return Ok(());
        }
        let end = off
            .checked_add(src.len())
            .ok_or_else(|| refuse(ew::NAME_EW3, "upload_slice_at offset overflow"))?;
        if end > self.buf.len() {
            return Err(refuse(ew::NAME_EW3, "upload_slice_at exceeds device buffer"));
        }
        let byte_len = src
            .len()
            .checked_mul(T::BYTES)
            .ok_or_else(|| refuse(ew::NAME_EW3, "upload_slice_at byte overflow"))?;
        let mut packed = ScrubHostVec::new(vec![0u8; byte_len]);
        T::pack(src, &mut packed);
        // SAFETY: `off + src.len() <= self.buf.len()`; target device range is live.
        let dst = unsafe { (self.buf.ptr_mut() as *mut T).add(off) as *mut c_void };
        k2::h2d_bytes_on(dst, &packed, s).map_err(|e| dev_err("SecretDevBuf::upload_slice_at", e))
    }

    /// Test-only Secret D2H bridge (WR-2): loudly increments `secret_d2h` and
    /// returns data in a drop-scrubbed `ScrubHostVec`.
    #[cfg(test)]
    pub(crate) fn download_secret_for_test(&self, s: Stream) -> Result<ScrubHostVec<T>, Refusal> {
        s.sync().map_err(|e| dev_err("SecretDevBuf::sync", e))?;
        ak3_mem::note_secret_d2h();
        let v = self.buf.download_on(s).map_err(|e| dev_err("SecretDevBuf::download", e))?;
        ak3_mem::note_d2h(v.len().saturating_mul(T::BYTES));
        Ok(ScrubHostVec::new(v))
    }
}

/// WR-3: weakening switches for negative/forgery tests. Private fields can be
/// toggled only under `cfg(test)`.
#[derive(Clone, Debug, Default)]
pub struct EwTestSwitches {
    cheat_over_cap: bool,
    cheat_non_boolean: bool,
    late_mask_root: bool,
    skip_nowrap: bool,
}

impl EwTestSwitches {
    pub(crate) fn cheat_over_cap(&self) -> bool {
        self.cheat_over_cap
    }
    pub(crate) fn cheat_non_boolean(&self) -> bool {
        self.cheat_non_boolean
    }
    pub(crate) fn late_mask_root(&self) -> bool {
        self.late_mask_root
    }
    pub(crate) fn skip_nowrap(&self) -> bool {
        self.skip_nowrap
    }
}

#[cfg(test)]
impl EwTestSwitches {
    pub fn with_cheat_over_cap(mut self) -> Self {
        self.cheat_over_cap = true;
        self
    }
    pub fn with_cheat_non_boolean(mut self) -> Self {
        self.cheat_non_boolean = true;
        self
    }
    pub fn with_late_mask_root(mut self) -> Self {
        self.late_mask_root = true;
        self
    }
    pub fn with_skip_nowrap(mut self) -> Self {
        self.skip_nowrap = true;
        self
    }
}

/// Named refusal when an `EwPadSource` supplies 128-bit-truncated words (`[16..32] == 0` across >= 8 consecutive limbs).
pub const NAME_PAD_128BIT_TRUNCATED: &str = "NAME_PAD_128BIT_TRUNCATED";
/// Streak threshold of consecutive `[16..32] == 0` limbs (false positive `<= 2^-1024` on a real 256-bit source).
pub const PAD_128BIT_GUARD_STREAK: usize = 8;

/// Refuse by [`NAME_PAD_128BIT_TRUNCATED`] if `words` exhibits `>= 8` consecutive limbs whose upper
/// 128 bits `[16..32]` are identically zero while at least one lower 128-bit half `[..16]` is nonzero.
pub fn validate_pad_words_256bit(words: &[[u8; 32]]) -> Result<(), String> {
    let mut streak = 0usize;
    let mut any_lo_nz = false;
    for w in words {
        let mut lo_acc = 0u8;
        let mut hi_acc = 0u8;
        for i in 0..16 {
            lo_acc |= w[i];
            hi_acc |= w[16 + i];
        }
        if hi_acc == 0 {
            streak += 1;
            any_lo_nz |= lo_acc != 0;
            if streak >= PAD_128BIT_GUARD_STREAK && any_lo_nz {
                return Err(format!(
                    "{NAME_PAD_128BIT_TRUNCATED}: upper 128 bits [16..32] identically zero across {PAD_128BIT_GUARD_STREAK} consecutive limbs"
                ));
            }
        } else {
            streak = 0;
            any_lo_nz = false;
        }
    }
    Ok(())
}

/// 256-bit entropy source trait matching `registration_prove::PadSource` (`[u8; 32]` per `F_p` limb).
pub trait EwPadSource {
    fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String>;
}

/// Chunked weight stream for compact `i32` upload of normed matrices only.
pub trait EwWeightChunks {
    /// Fill `out` (length `layout.chunk_cells()`) with the integer codes of chunk `chunk_idx`.
    fn fill_chunk(&mut self, chunk_idx: usize, out: &mut [i32]) -> Result<(), Refusal>;
}

/// Simple slice-backed [`EwWeightChunks`] over `&[i64]` (rejects out-of-`i32` entries).
pub struct EwSliceWeights<'a> {
    pub cells: &'a [i64],
    pub chunk_cells: usize,
}

impl EwWeightChunks for EwSliceWeights<'_> {
    fn fill_chunk(&mut self, chunk_idx: usize, out: &mut [i32]) -> Result<(), Refusal> {
        let start = chunk_idx
            .checked_mul(self.chunk_cells)
            .ok_or_else(|| refuse(ew::NAME_EW3, "chunk offset overflow"))?;
        let end = start
            .checked_add(self.chunk_cells)
            .ok_or_else(|| refuse(ew::NAME_EW3, "chunk end overflow"))?;
        if end > self.cells.len() || out.len() != self.chunk_cells {
            return Err(refuse(ew::NAME_EW3, "weight slice shorter than layout"));
        }
        for (dst, &v) in out.iter_mut().zip(&self.cells[start..end]) {
            *dst = i32::try_from(v)
                .map_err(|_| refuse(ew::NAME_EW3, "weight cell exceeds i32 range"))?;
        }
        Ok(())
    }
}

/// Upload signed `i32` weight cells into a `Class::Secret` `u32` device buffer
/// (exact two's-complement bit pattern; host staging scrubbed on drop/unwind).
pub fn upload_i32_weights(cells: &[i32], stream: Stream) -> Result<SecretDevBuf<u32>, Refusal> {
    require_main(stream, "upload_i32_weights")?;
    let mut packed = ScrubHostVec::new(Vec::with_capacity(cells.len()));
    for &w in cells {
        packed.0.push(w as u32);
    }
    SecretDevBuf::<u32>::upload_on(&packed, stream)
}

/// Device-resident weights supplied either as full layout data chunks (stored
/// as `SecretDevBuf<u32>` holding two's-complement `i32` cells), compact
/// normed-only chunks, or a direct borrow of `gpu_wrange`'s compact `d_w`
/// (`F2_LANE_C` P1-2 zero-copy handoff).
pub enum EwDeviceWeights<'a> {
    FullData(&'a SecretDevBuf<u32>),
    CompactNormed { buf: &'a SecretDevBuf<u32>, mat_chunk_offsets: Vec<usize> },
    WrangeCompact { buf: &'a crate::gpu_wrange::SecretDevBuf<u32>, mat_chunk_offsets: Vec<usize> },
}

impl EwDeviceWeights<'_> {
    fn mat_ptr(&self, mat_idx: usize, first_chunk: usize, n_chunks: usize, cc: usize) -> Result<*const i32, Refusal> {
        let (raw_ptr, buf_len, base_chunk) = match self {
            EwDeviceWeights::FullData(b) => (b.ptr(), b.len(), first_chunk),
            EwDeviceWeights::CompactNormed { buf, mat_chunk_offsets } => {
                let off = *mat_chunk_offsets
                    .get(mat_idx)
                    .ok_or_else(|| refuse(ew::NAME_EW3, "missing compact matrix offset"))?;
                (buf.ptr(), buf.len(), off)
            }
            EwDeviceWeights::WrangeCompact { buf, mat_chunk_offsets } => {
                let off = *mat_chunk_offsets
                    .get(mat_idx)
                    .ok_or_else(|| refuse(ew::NAME_EW3, "missing compact matrix offset"))?;
                (buf.ptr(), buf.len(), off)
            }
        };
        let start = base_chunk
            .checked_mul(cc)
            .ok_or_else(|| refuse(ew::NAME_EW3, "matrix cell offset overflow"))?;
        let count = n_chunks
            .checked_mul(cc)
            .ok_or_else(|| refuse(ew::NAME_EW3, "matrix cell count overflow"))?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| refuse(ew::NAME_EW3, "matrix cell end overflow"))?;
        if end > buf_len {
            return Err(refuse(ew::NAME_EW3, "device weight buffer shorter than matrix span"));
        }
        // SAFETY: `start + count <= buf_len`; `u32` and `i32` share size 4 and align 4;
        // the backing `SecretDevBuf` stays live for the borrow.
        Ok(unsafe { (raw_ptr as *const i32).add(start) })
    }
}

/// Borrowed `Class::Secret` `d_pad_a` buffer from either `gpu_ew_norm` or
/// `gpu_wrange` (`F2_LANE_C` P1-2 zero-copy handoff).
pub enum EwPadABuf<'a> {
    Own(&'a SecretDevBuf<u64>),
    Wrange(&'a crate::gpu_wrange::SecretDevBuf<u64>),
}

impl EwPadABuf<'_> {
    fn ptr(&self) -> *const u64 {
        match self {
            EwPadABuf::Own(b) => b.ptr(),
            EwPadABuf::Wrange(b) => b.ptr(),
        }
    }
    fn len(&self) -> usize {
        match self {
            EwPadABuf::Own(b) => b.len(),
            EwPadABuf::Wrange(b) => b.len(),
        }
    }
    fn bytes(&self) -> usize {
        self.len().saturating_mul(std::mem::size_of::<u64>())
    }
}

/// Device-resident `R_Z` witness state retained for the `Q = 1` joint opening.
/// Every buffer is `Class::Secret` and zero-scrubs before `cudaFree` on drop.
pub struct EwNormDeviceState {
    pub d_z: SecretDevBuf<u64>,
    pub d_pad_z: SecretDevBuf<u64>,
    pub d_mask_block: SecretDevBuf<u64>,
    pub z_aligned: usize,
}

pub struct EwNormCommitView<'a> {
    pub layout: &'a Layout,
    pub spec: &'a NormSpec,
    /// Active slack entries `[0 .. z_aligned)` on device (`E3<Gl>`, `Class::Secret`).
    pub d_z: &'a SecretDevBuf<u64>,
    /// Pad entries `[pad_start .. 2^n)` of `z` on device (`E3<Gl>`, `Class::Secret`).
    pub d_pad_z: &'a SecretDevBuf<u64>,
    /// Mask block `[coeffs (5*n), mask_pad (mask_len - 5*n)]` (`E3<Gl>`, `Class::Secret`).
    pub d_mask_block: &'a SecretDevBuf<u64>,
    pub z_aligned: usize,
    pub z_pad_base: bool,
}

pub trait EwNormCommitter {
    /// Declared PCS commitment kind (`PCS_C2P_V6` draws base-field pads on `z`,
    /// matching CPU `c2p.is_some()`; other kinds draw `GF(p^3)` pads).
    fn pcs_kind(&self) -> u8;

    /// Commit `R_Z` directly from device memory and return `(pcs_kind, r_z)`.
    fn commit_z(&mut self, view: &EwNormCommitView<'_>, stream: Stream) -> Result<(u8, Root), Refusal>;

    /// Produce optional proof-local opening bytes or stage `OpenWhich::Norm` on `C2p`.
    fn finish_opening(
        &mut self,
        n: usize,
        r: &[E3<Gl>],
        bind: &[u8; 32],
        proof: &NormProof<Gl>,
    ) -> Result<Vec<u8>, Refusal>;
}

/// Zero-D2H fixed-root committer for device-only runs, T-SC1 probes, and C4-MEM checks.
pub struct FixedRootCommitter {
    pub pcs_kind: u8,
    pub r_z: Root,
}

impl Default for FixedRootCommitter {
    fn default() -> Self {
        Self { pcs_kind: PCS_TRUSTING_DEV, r_z: [0x5Au8; 32] }
    }
}

impl EwNormCommitter for FixedRootCommitter {
    fn pcs_kind(&self) -> u8 {
        self.pcs_kind
    }

    fn commit_z(&mut self, _view: &EwNormCommitView<'_>, _stream: Stream) -> Result<(u8, Root), Refusal> {
        Ok((self.pcs_kind, self.r_z))
    }

    fn finish_opening(
        &mut self,
        _n: usize,
        _r: &[E3<Gl>],
        _bind: &[u8; 32],
        _proof: &NormProof<Gl>,
    ) -> Result<Vec<u8>, Refusal> {
        Ok(Vec::new())
    }
}

/// Options for [`prove_ew_norm_streamed`] and [`prove_ew_norm_on_device_weights`].
#[derive(Clone, Debug, Default)]
pub struct EwNormOpts {
    /// Rounds streamed before materializing `a'` (`0 ..= min(chunk_log, 6)`).
    /// `None` picks `min(6, chunk_log - 1)`.
    pub r_mat: Option<u32>,
    /// Optional 14-byte `REG14` header absorbed before the transcript body.
    pub hdr: Option<[u8; 14]>,
    /// Test-only weakening switches (WR-3: all-off in non-test builds).
    pub test: EwTestSwitches,
}

/// Memory and launch summary of one GPU norm proof.
#[derive(Clone, Debug, Default)]
pub struct EwNormStats {
    pub r_mat: u32,
    pub z_chunks: usize,
    pub normed_chunks: usize,
    pub peak_live_bytes: usize,
    pub peak_secret_bytes: usize,
    pub peak_work_bytes: usize,
}

/// Complete output of the GPU `E(W)` norm prover.
#[derive(Clone, Debug)]
pub struct EwNormOutput {
    pub proof: NormProof<Gl>,
    pub bytes: Vec<u8>,
    pub r: Vec<E3<Gl>>,
    pub bind: [u8; 32],
    pub stats: EwNormStats,
}

// Track live Secret/Work bytes explicitly for C4-MEM accounting.
#[derive(Default)]
struct MemTracker {
    secret: usize,
    work: usize,
    peak_secret: usize,
    peak_work: usize,
    peak_total: usize,
}

impl MemTracker {
    fn add_secret(&mut self, bytes: usize) {
        self.secret = self.secret.saturating_add(bytes);
        self.peak_secret = self.peak_secret.max(self.secret);
        self.peak_total = self.peak_total.max(self.secret.saturating_add(self.work));
    }
    fn sub_secret(&mut self, bytes: usize) {
        self.secret = self.secret.saturating_sub(bytes);
    }
    fn add_work(&mut self, bytes: usize) {
        self.work = self.work.saturating_add(bytes);
        self.peak_work = self.peak_work.max(self.work);
        self.peak_total = self.peak_total.max(self.secret.saturating_add(self.work));
    }
    fn sub_work(&mut self, bytes: usize) {
        self.work = self.work.saturating_sub(bytes);
    }
}

// Test-only launch-trace probe for T-SC1 weight-independence checks.
#[cfg(test)]
pub(crate) mod probe {
    use std::sync::Mutex;

    struct State {
        on: bool,
        count: usize,
        hash: u64,
    }

    static S: Mutex<State> = Mutex::new(State { on: false, count: 0, hash: 0 });

    pub(crate) fn start() {
        let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
        g.on = true;
        g.count = 0;
        g.hash = 0xcbf2_9ce4_8422_2325;
    }

    pub(crate) fn stop() -> (usize, u64) {
        let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
        g.on = false;
        (g.count, g.hash)
    }

    pub(crate) fn note(id: u32, dims: &[u64]) {
        let mut g = S.lock().unwrap_or_else(|e| e.into_inner());
        if !g.on {
            return;
        }
        g.count += 1;
        let mut h = g.hash ^ (id as u64);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for &d in dims {
            h ^= d;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        g.hash = h;
    }
}

#[cfg(not(test))]
mod probe {
    #[inline]
    pub(crate) fn note(_id: u32, _dims: &[u64]) {}
}

fn launch_note(id: u32, dims: &[u64]) {
    probe::note(id, dims);
}

fn e3_slice_to_words(xs: &[E3<Gl>]) -> ScrubHostVec<u64> {
    let mut w = Vec::with_capacity(xs.len() * 3);
    for e in xs {
        w.extend_from_slice(&e.0);
    }
    ScrubHostVec::new(w)
}

#[inline]
fn le256_mod_gl(d: &[u8; 32]) -> u64 {
    zkml_reduction::fasr_next::field::canon(zkml_reduction::fasr_next::fs::b_from_digest(d))
}

fn pad_refuse(detail: String) -> Refusal {
    let name = if detail.starts_with(NAME_PAD_128BIT_TRUNCATED) {
        NAME_PAD_128BIT_TRUNCATED
    } else {
        "no OS entropy"
    };
    refuse(name, detail)
}

fn draw_random_e3(src: &mut dyn EwPadSource, count: usize) -> Result<ScrubHostVec<E3<Gl>>, Refusal> {
    let words = ScrubHostVec::new(
        src.words(3 * count).map_err(pad_refuse)?,
    );
    if words.len() != 3 * count {
        return Err(refuse("no OS entropy", "pad source returned wrong word count"));
    }
    validate_pad_words_256bit(&words).map_err(pad_refuse)?;
    let mut out = Vec::with_capacity(count);
    for chunk in words.chunks_exact(3) {
        let e = E3::<Gl>::from_limbs([
            le256_mod_gl(&chunk[0]),
            le256_mod_gl(&chunk[1]),
            le256_mod_gl(&chunk[2]),
        ])
        .expect("LE256 mod p is canonical");
        out.push(e);
    }
    Ok(ScrubHostVec::new(out))
}

fn fill_dev_pad(
    dst: &mut SecretDevBuf<u64>,
    pad_len: usize,
    base_only: bool,
    src: &mut dyn EwPadSource,
    s: Stream,
) -> Result<(), Refusal> {
    let mut off = 0usize;
    while off < pad_len {
        let blk = (pad_len - off).min(PAD_STAGE);
        if base_only {
            let words = ScrubHostVec::new(
                src.words(blk).map_err(pad_refuse)?,
            );
            if words.len() != blk {
                return Err(refuse("no OS entropy", "pad source returned wrong word count"));
            }
            validate_pad_words_256bit(&words).map_err(pad_refuse)?;
            let mut buf = ScrubHostVec::new(Vec::with_capacity(blk * 3));
            for w in words.iter() {
                let e = E3::<Gl>::from_limbs([le256_mod_gl(w), 0, 0]).expect("LE256 mod p is canonical");
                buf.extend_from_slice(&e.0);
            }
            dst.upload_slice_at(off * 3, &buf, s)?;
        } else {
            let elems = draw_random_e3(src, blk)?;
            let buf = e3_slice_to_words(&elems);
            dst.upload_slice_at(off * 3, &buf, s)?;
        }
        off += blk;
    }
    Ok(())
}

/// Upload a host pad slice (`a_pad` from `RangeAux`) into a `Class::Secret` device buffer.
pub fn upload_pad_slice(pad: &[E3<Gl>], s: Stream) -> Result<SecretDevBuf<u64>, Refusal> {
    require_main(s, "upload_pad_slice")?;
    let mut dst = SecretDevBuf::<u64>::zeroed_on(pad.len() * 3, s)?;
    let mut off = 0usize;
    for blk in pad.chunks(PAD_STAGE) {
        let w = e3_slice_to_words(blk);
        dst.upload_slice_at(off * 3, &w, s)?;
        off += blk.len();
    }
    Ok(dst)
}

fn upload_public_e3(xs: &[E3<Gl>], s: Stream) -> Result<DevBuf<u64>, Refusal> {
    let len = xs.len().max(1);
    let mut words = Vec::with_capacity(len * 3);
    if xs.is_empty() {
        words.extend_from_slice(&[0u64; 3]);
    } else {
        for e in xs {
            words.extend_from_slice(&e.0);
        }
    }
    DevBuf::<u64>::upload_on(&words, Class::Work, s)
        .map_err(|e| dev_err("upload_public_e3", e))
}

fn put_e3_public_at(dst: *mut u64, off_e3: usize, xs: &[E3<Gl>], s: Stream) -> Result<(), Refusal> {
    if xs.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(xs.len() * 24);
    for e in xs {
        for l in e.0 {
            bytes.extend_from_slice(&l.to_le_bytes());
        }
    }
    // SAFETY: caller ensures `[off_e3 .. off_e3 + xs.len()]` fits inside `dst`.
    let ptr_dst = unsafe { dst.add(off_e3 * 3) as *mut c_void };
    k2::h2d_bytes_on(ptr_dst, &bytes, s).map_err(|e| dev_err("put_e3_public_at", e))
}

fn d2h_public_u32(src: &DevBuf<u32>, s: Stream) -> Result<u32, Refusal> {
    s.sync().map_err(|e| dev_err("d2h_public_u32::sync", e))?;
    let mut raw = [0u8; 4];
    k2::d2h_bytes_on(&mut raw, src.ptr() as *const c_void, s)
        .map_err(|e| dev_err("d2h_public_u32", e))?;
    Ok(u32::from_le_bytes(raw))
}

fn d2h_public_e3_slice(src: *const u64, count: usize, s: Stream) -> Result<Vec<E3<Gl>>, Refusal> {
    s.sync().map_err(|e| dev_err("d2h_public_e3_slice::sync", e))?;
    let mut raw = vec![0u8; count * 24];
    k2::d2h_bytes_on(&mut raw, src as *const c_void, s)
        .map_err(|e| dev_err("d2h_public_e3_slice", e))?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(24) {
        let l = [
            u64::from_le_bytes(chunk[0..8].try_into().expect("8")),
            u64::from_le_bytes(chunk[8..16].try_into().expect("8")),
            u64::from_le_bytes(chunk[16..24].try_into().expect("8")),
        ];
        out.push(
            E3::<Gl>::from_limbs(l)
                .ok_or_else(|| refuse(ew::NAME_EW3, "non-canonical ext3 limb from device"))?,
        );
    }
    Ok(out)
}

fn fold_e3_host(v: &[E3<Gl>], r: E3<Gl>) -> Vec<E3<Gl>> {
    (0..v.len() / 2)
        .map(|j| v[2 * j] + (v[2 * j + 1] - v[2 * j]) * r)
        .collect()
}

fn eq_pair_e3(a: &[E3<Gl>], b: &[E3<Gl>]) -> E3<Gl> {
    let one = E3::<Gl>::ONE;
    a.iter().zip(b).fold(one, |acc, (&x, &y)| {
        acc * (x * y + (one - x) * (one - y))
    })
}

fn copy_d2d(dst: *mut u64, src: *const u64, words: usize, s: Stream) -> Result<(), Refusal> {
    if words == 0 {
        return Ok(());
    }
    launch_note(10, &[words as u64]);

    let rc = unsafe {
        ffi::zkml_reg_wrange_stream_d2d_copy(dst as *mut c_void, src as *const c_void, words * 8, s.raw())
    };
    cuda_check("zkml_reg_wrange_stream_d2d_copy", rc)
}

fn zero_dev(dst: *mut u64, words: usize, s: Stream) -> Result<(), Refusal> {
    if words == 0 {
        return Ok(());
    }
    launch_note(11, &[words as u64]);

    let rc = unsafe { ffi::zkml_reg_wrange_stream_zero(dst as *mut c_void, words * 8, s.raw()) };
    cuda_check("zkml_reg_wrange_stream_zero", rc)
}

fn dev_fold(src: *const u64, dst: *mut u64, half: usize, r: E3<Gl>, s: Stream) -> Result<(), Refusal> {
    launch_note(12, &[half as u64]);
    // SAFETY: `src` holds `2 * half` ext3 and `dst` holds `half` ext3.
    let rc = unsafe { ffi::zkml_reg_wrange_sc_fold(src, dst, half, r.0.as_ptr(), s.raw()) };
    cuda_check("zkml_reg_wrange_sc_fold", rc)
}

fn reduce_partials_to_acc(
    d_partials: &SecretDevBuf<u64>,
    d_ones: &DevBuf<u64>,
    d_red_tmp: &mut SecretDevBuf<u64>,
    d_acc: &mut SecretDevBuf<u64>,
    sc_nb: usize,
    s: Stream,
) -> Result<(), Refusal> {
    for x in 0..5usize {
        launch_note(13, &[x as u64, sc_nb as u64]);
        // SAFETY: `d_partials` has `5 * sc_nb` ext3; `d_ones` has `sc_nb` ext3; `d_acc` has 5 ext3.
        let rc = unsafe {
            ffi::zkml_reg_wrange_stream_pad_dot(
                d_partials.ptr().add(x * sc_nb * 3),
                d_ones.ptr() as *const u64,
                d_red_tmp.mut_ptr(),
                d_acc.mut_ptr().add(x * 3),
                sc_nb,
                16u32,
                s.raw(),
            )
        };
        cuda_check("reduce_partials_to_acc", rc)?;
    }
    Ok(())
}

/// Streamed GPU `E(W)` norm prover uploading compact `i32` chunks for normed
/// matrices only (`Down`, `O`, `Gate`, `Up`).
#[allow(clippy::too_many_arguments)]
pub fn prove_ew_norm_streamed<W: EwWeightChunks + ?Sized>(
    layout: &Layout,
    caps: &EwCaps,
    weights: &mut W,
    d_pad_a: &SecretDevBuf<u64>,
    r_r: &Root,
    r_a: &Root,
    pad_src: &mut dyn EwPadSource,
    committer: &mut dyn EwNormCommitter,
    opts: &EwNormOpts,
    stream: Stream,
) -> Result<EwNormOutput, Refusal> {
    require_main(stream, "prove_ew_norm_streamed")?;
    let spec = NormSpec::new(layout, caps).map_err(|e| refuse(ew::NAME_EW3, e))?;
    if !opts.test.skip_nowrap() {
        spec.check_nowrap(Gl::P).map_err(|e| refuse(ew::NAME_EW3, e))?;
    }
    let cc = layout.chunk_cells();
    let mut offsets = Vec::with_capacity(spec.mats.len());
    let mut total_chunks = 0usize;
    for m in &spec.mats {
        offsets.push(total_chunks);
        total_chunks = total_chunks
            .checked_add(m.n_chunks)
            .ok_or_else(|| refuse(ew::NAME_EW3, "normed chunk count overflow"))?;
    }
    let total_cells = total_chunks
        .checked_mul(cc)
        .ok_or_else(|| refuse(ew::NAME_EW3, "normed cell count overflow"))?;
    let mut d_w = SecretDevBuf::<u32>::zeroed_on(total_cells.max(1), stream)?;
    if total_chunks > 0 {
        let mut stage = ScrubHostVec::new(vec![0i32; cc]);
        let mut packed = ScrubHostVec::new(vec![0u32; cc]);
        let mut dst_chunk = 0usize;
        for m in &spec.mats {
            for c in m.first_chunk..m.first_chunk + m.n_chunks {
                weights.fill_chunk(c, &mut stage)?;
                for (dst, &src) in packed.iter_mut().zip(stage.iter()) {
                    *dst = src as u32;
                }
                d_w.upload_slice_at(dst_chunk * cc, &packed, stream)?;
                dst_chunk += 1;
            }
        }
    }
    let dw_bytes = d_w.bytes();
    let mut out = prove_ew_norm_on_device_weights(
        layout,
        caps,
        &EwDeviceWeights::CompactNormed { buf: &d_w, mat_chunk_offsets: offsets },
        d_pad_a,
        r_r,
        r_a,
        pad_src,
        committer,
        opts,
        stream,
    )?;
    out.stats.peak_secret_bytes = out.stats.peak_secret_bytes.saturating_add(dw_bytes);
    out.stats.peak_live_bytes = out.stats.peak_live_bytes.saturating_add(dw_bytes);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn prove_ew_norm_on_device_weights(
    layout: &Layout,
    caps: &EwCaps,
    weights: &EwDeviceWeights<'_>,
    d_pad_a: &SecretDevBuf<u64>,
    r_r: &Root,
    r_a: &Root,
    pad_src: &mut dyn EwPadSource,
    committer: &mut dyn EwNormCommitter,
    opts: &EwNormOpts,
    s: Stream,
) -> Result<EwNormOutput, Refusal> {
    let (out, _st) = prove_ew_norm_core(
        layout,
        caps,
        weights,
        EwPadABuf::Own(d_pad_a),
        r_r,
        r_a,
        pad_src,
        committer,
        opts,
        false,
        s,
    )?;
    Ok(out)
}

fn wrange_mat_offsets(spec: &NormSpec, nz_pos: &[usize]) -> Result<Vec<usize>, Refusal> {
    let mut offsets = Vec::with_capacity(spec.mats.len());
    for m in &spec.mats {
        let base = *nz_pos
            .get(m.first_chunk)
            .ok_or_else(|| refuse(ew::NAME_EW3, "matrix first_chunk out of nz_pos range"))?;
        if base == usize::MAX {
            return Err(refuse(ew::NAME_EW3, "normed matrix starts on a Zero chunk"));
        }
        for k in 0..m.n_chunks {
            if nz_pos.get(m.first_chunk + k).copied() != Some(base + k) {
                return Err(refuse(ew::NAME_EW3, "normed matrix chunks are not contiguous in compact d_w"));
            }
        }
        offsets.push(base);
    }
    Ok(offsets)
}

/// Shared-`d_w` & shared-`d_pad_a` entry for `F-2` Phase 2 registration (`F2_LANE_C`
/// P1-2): borrows `gpu_wrange`'s compact `d_w` and `d_pad_a` directly (zero duplicate
/// weight upload, identical `R_A` pad slot) and retains the `R_Z` device buffers for
/// the `Q = 1` joint opening.
#[allow(clippy::too_many_arguments)]
pub fn prove_ew_norm_shared_wrange(
    layout: &Layout,
    caps: &EwCaps,
    d_w: &crate::gpu_wrange::SecretDevBuf<u32>,
    nz_pos: &[usize],
    d_pad_a: &crate::gpu_wrange::SecretDevBuf<u64>,
    r_r: &Root,
    r_a: &Root,
    pad_src: &mut dyn EwPadSource,
    committer: &mut dyn EwNormCommitter,
    opts: &EwNormOpts,
    s: Stream,
) -> Result<(EwNormOutput, EwNormDeviceState), Refusal> {
    let spec = NormSpec::new(layout, caps).map_err(|e| refuse(ew::NAME_EW3, e))?;
    let offsets = wrange_mat_offsets(&spec, nz_pos)?;
    let weights = EwDeviceWeights::WrangeCompact { buf: d_w, mat_chunk_offsets: offsets };
    let (out, st) = prove_ew_norm_core(
        layout,
        caps,
        &weights,
        EwPadABuf::Wrange(d_pad_a),
        r_r,
        r_a,
        pad_src,
        committer,
        opts,
        true,
        s,
    )?;
    Ok((out, st.expect("retain_state requested")))
}

#[allow(clippy::too_many_arguments)]
fn prove_ew_norm_core(
    layout: &Layout,
    caps: &EwCaps,
    weights: &EwDeviceWeights<'_>,
    d_pad_a: EwPadABuf<'_>,
    r_r: &Root,
    r_a: &Root,
    pad_src: &mut dyn EwPadSource,
    committer: &mut dyn EwNormCommitter,
    opts: &EwNormOpts,
    retain_state: bool,
    s: Stream,
) -> Result<(EwNormOutput, Option<EwNormDeviceState>), Refusal> {
    require_main(s, "prove_ew_norm_on_device_weights")?;
    let spec = NormSpec::new(layout, caps).map_err(|e| refuse(ew::NAME_EW3, e))?;
    if !opts.test.skip_nowrap() {
        spec.check_nowrap(Gl::P).map_err(|e| refuse(ew::NAME_EW3, e))?;
    }
    if layout.pad_vars < layout.chunk_log {
        return Err(refuse(ew::NAME_EW3, "E(W) streamed prover requires pad_vars >= chunk_log"));
    }

    let n = spec.n;
    let cl = layout.chunk_log as usize;
    let cc = layout.chunk_cells();
    let lb = 1usize << (n - cl);
    let pad_start = layout.pad_start();
    let pad_len = (1usize << n) - pad_start;
    let mask_len = layout.mask_len();
    if mask_len < 5 * n {
        return Err(refuse(ew::NAME_EW3, "layout mask_len smaller than 5 * n"));
    }
    if d_pad_a.len() != pad_len * 3 {
        return Err(refuse(
            ew::NAME_EW3,
            format!("d_pad_a has {} words, expected {}", d_pad_a.len(), pad_len * 3),
        ));
    }

    let r_mat = opts
        .r_mat
        .unwrap_or_else(|| MAX_R_MAT.min(layout.chunk_log.saturating_sub(1)));
    if r_mat > MAX_R_MAT.min(layout.chunk_log) {
        return Err(refuse(ew::NAME_EW3, "r_mat exceeds min(chunk_log, 6)"));
    }
    let r_mat_us = r_mat as usize;

    let z_chunks = spec.z_end.div_ceil(cc);
    let z_aligned = z_chunks * cc;
    if z_aligned > pad_start {
        return Err(refuse(ew::NAME_EW3, "z_aligned overlaps pad slot"));
    }
    let mut normed_chunks = 0usize;
    for (m_idx, m) in spec.mats.iter().enumerate() {
        let nk = &spec.kinds[m.kind_ix];
        if nk.b > cl {
            return Err(refuse(ew::NAME_EW3, "column bits exceed chunk_log"));
        }
        if m.n_chunks == 0 {
            return Err(refuse(ew::NAME_EW3, "zero-chunk matrix in NormSpec"));
        }
        let z_span = nk.k_bits << nk.b;
        if m.z_start.saturating_add(z_span) > z_aligned {
            return Err(refuse(ew::NAME_EW3, "matrix z span exceeds z_aligned"));
        }
        let _ = weights.mat_ptr(m_idx, m.first_chunk, m.n_chunks, cc)?;
        normed_chunks += m.n_chunks;
    }

    let mut mem = MemTracker::default();
    mem.add_secret(d_pad_a.bytes());

    // 1. Exact 128-bit column sums and K-bit slack decomposition BEFORE any commitment.
    let mut d_z = SecretDevBuf::<u64>::zeroed_on(z_aligned.max(1) * 3, s)?;
    mem.add_secret(d_z.bytes());
    let mut d_err = DevBuf::<u32>::zeroed_on(1, Class::Work, s)
        .map_err(|e| dev_err("d_err", e))?;
    mem.add_work(4);
    let max_cols = spec.kinds.iter().map(|nk| 1usize << nk.b).max().unwrap_or(1);
    {
        let mut d_col_sums = SecretDevBuf::<u64>::zeroed_on(max_cols * 2, s)?;
        mem.add_secret(d_col_sums.bytes());
        for (m_idx, m) in spec.mats.iter().enumerate() {
            let nk = &spec.kinds[m.kind_ix];
            let want_abs = a_prime_mode(nk.kind);
            let n_rows = (m.n_chunks * cc) >> nk.b;
            let cells_ptr = weights.mat_ptr(m_idx, m.first_chunk, m.n_chunks, cc)?;
            launch_note(1, &[n_rows as u64, nk.b as u64, want_abs as u64]);

            let rc1 = unsafe {
                ffi::zkml_reg_ew_norm_colsum_i32(
                    cells_ptr,
                    d_col_sums.mut_ptr(),
                    n_rows,
                    nk.b as u32,
                    want_abs,
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_ew_norm_colsum_i32", rc1)?;

            let kind_bit = if nk.kind.a_prime_is_abs() { 0u32 } else { 1u32 };
            let non_bool = if opts.test.cheat_non_boolean() { 1u32 } else { 0u32 };
            launch_note(2, &[nk.b as u64, nk.k_bits as u64, kind_bit as u64, non_bool as u64]);
            // SAFETY: `m.z_start + (nk.k_bits << nk.b) <= z_aligned`.
            let rc2 = unsafe {
                ffi::zkml_reg_ew_norm_zbits(
                    d_col_sums.ptr(),
                    d_z.mut_ptr().add(m.z_start * 3),
                    d_err.ptr_mut() as *mut u32,
                    nk.b as u32,
                    nk.k_bits as u32,
                    nk.cap,
                    kind_bit,
                    non_bool,
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_ew_norm_zbits", rc2)?;
        }
        mem.sub_secret(d_col_sums.bytes());
    }

    // D2H #1 (4 B public refusal flag). Refuse before touching entropy or committer.
    let err_flag = d2h_public_u32(&d_err, s)?;
    if err_flag != 0 && !opts.test.cheat_over_cap() && !opts.test.cheat_non_boolean() {
        let name = if (err_flag & 1u32) != 0 { ew::NAME_PROVER_L1 } else { ew::NAME_PROVER_L2 };
        return Err(refuse(name, "a column of a normed matrix is over its cap"));
    }

    // 2. Pad slot of z (derived from committer pcs_kind, P2-3) and mask block M; commit R_Z.
    let expected_pcs_kind = committer.pcs_kind();
    let z_pad_base = expected_pcs_kind == PCS_C2P_V6;
    let mut d_pad_z = SecretDevBuf::<u64>::zeroed_on(pad_len * 3, s)?;
    mem.add_secret(d_pad_z.bytes());
    fill_dev_pad(&mut d_pad_z, pad_len, z_pad_base, pad_src, s)?;

    let mut d_mask_block = SecretDevBuf::<u64>::zeroed_on(mask_len * 3, s)?;
    mem.add_secret(d_mask_block.bytes());
    {
        let coeffs = draw_random_e3(pad_src, 5 * n)?;
        let cw = e3_slice_to_words(&coeffs);
        d_mask_block.upload_slice_at(0, &cw, s)?;
    }
    {
        let mpad = draw_random_e3(pad_src, mask_len - 5 * n)?;
        let mpw = e3_slice_to_words(&mpad);
        d_mask_block.upload_slice_at(5 * n * 3, &mpw, s)?;
    }

    let (pcs_kind, r_z) = {
        let view = EwNormCommitView {
            layout,
            spec: &spec,
            d_z: &d_z,
            d_pad_z: &d_pad_z,
            d_mask_block: &d_mask_block,
            z_aligned,
            z_pad_base,
        };
        committer.commit_z(&view, s)?
    };
    let retained_z = if retain_state {
        let mut snap = SecretDevBuf::<u64>::zeroed_on(d_z.len(), s)?;
        if !d_z.is_empty() {
            copy_d2d(snap.mut_ptr(), d_z.ptr(), d_z.len(), s)?;
        }
        mem.add_secret(snap.bytes());
        Some(snap)
    } else {
        None
    };
    if pcs_kind != expected_pcs_kind {
        return Err(refuse(
            NAME_PCS_KIND,
            format!("committer returned pcs_kind {pcs_kind}, declared {expected_pcs_kind}"),
        ));
    }

    // 3. Transcript: R_R, R_A, R_Z, combination challenges, tau, lambda, S_H, eps.
    let mut ts = Transcript::new_hdr(ew::FS_EW_DOMAIN, &layout.digest(), opts.hdr.as_ref());
    ts.absorb("R_R", r_r);
    ts.absorb("R_A", r_a);
    if !opts.test.late_mask_root() {
        ts.absorb("R_Z", &r_z);
    }
    let ch = spec.draw::<Gl, _>(&mut ts);
    let tau: Vec<E3<Gl>> = (0..n).map(|_| ts.challenge("tau")).collect();
    if opts.test.late_mask_root() {
        ts.absorb("R_Z", &r_z);
    }
    let lambda: E3<Gl> = ts.challenge("lambda");

    // Compute S_H on device from d_mask_block[0..5*n], D2H #2 (24 B public wire S_H).
    let mut d_sh = DevBuf::<u64>::zeroed_on(3, Class::Work, s)
        .map_err(|e| dev_err("d_sh", e))?;
    launch_note(14, &[n as u64]);
    // SAFETY: `d_mask_block` holds >= `5 * n` ext3; `d_sh` holds 1 ext3.
    let rc_sh = unsafe {
        ffi::zkml_reg_wrange_mask_sh(d_mask_block.ptr(), d_sh.ptr_mut(), n as u32, 0u32, s.raw())
    };
    cuda_check("zkml_reg_wrange_mask_sh", rc_sh)?;
    let s_h = d2h_public_e3_slice(d_sh.ptr(), 1, s)?[0];
    ts.absorb("S_H", &s_h.to_bytes());
    let eps: E3<Gl> = ts.challenge("eps");

    // 4. Public per-matrix scalars, per-kind w_tab, dense public om/lz on z_aligned, factored eq(tau).
    let em_mats: Vec<E3<Gl>> = spec
        .mats
        .iter()
        .map(|m| ch.mu[m.kind_ix] * eq_point(&ch.rho_m[m.kind_ix], m.local))
        .collect();
    let mut w_tab_host: Vec<Vec<E3<Gl>>> = spec
        .kinds
        .iter()
        .enumerate()
        .map(|(ki, _)| eq_table(&ch.rho_j[ki]))
        .collect();
    let mut d_w_tabs: Vec<DevBuf<u64>> = Vec::with_capacity(spec.kinds.len());
    for wt in &w_tab_host {
        let buf = if wt.len() == 1 {
            upload_public_e3(&[wt[0], wt[0]], s)?
        } else {
            upload_public_e3(wt, s)?
        };
        mem.add_work(buf.len() * 8);
        d_w_tabs.push(buf);
    }

    let mut d_om = DevBuf::<u64>::zeroed_on(z_aligned.max(1) * 3, Class::Work, s)
        .map_err(|e| dev_err("d_om", e))?;
    let mut d_lz = DevBuf::<u64>::zeroed_on(z_aligned.max(1) * 3, Class::Work, s)
        .map_err(|e| dev_err("d_lz", e))?;
    mem.add_work(d_om.len() * 8 + d_lz.len() * 8);
    for (m_idx, m) in spec.mats.iter().enumerate() {
        let nk = &spec.kinds[m.kind_ix];
        let cols = 1usize << nk.b;
        let span = nk.k_bits << nk.b;
        let mut om_mat = vec![E3::<Gl>::ZERO; span];
        for t in 0..nk.k_bits {
            let fac = em_mats[m_idx] * E3::<Gl>::from_u64(1u64 << t);
            let base = t << nk.b;
            for j in 0..cols {
                om_mat[base + j] = fac * w_tab_host[m.kind_ix][j];
            }
        }
        let lz_mat = vec![E3::<Gl>::ONE; span];
        put_e3_public_at(d_om.ptr_mut(), m.z_start, &om_mat, s)?;
        put_e3_public_at(d_lz.ptr_mut(), m.z_start, &lz_mat, s)?;
    }

    let eq_hi_host = eq_table(&tau[cl..]);
    let d_eq_hi = upload_public_e3(&eq_hi_host, s)?;
    mem.add_work(d_eq_hi.len() * 8);
    let mut d_eq_in = if cl == 0 {
        upload_public_e3(&[E3::<Gl>::ONE], s)?
    } else {
        let d_tau_lo = upload_public_e3(&tau[..cl], s)?;
        let mut buf = DevBuf::<u64>::zeroed_on(cc * 3, Class::Work, s)
            .map_err(|e| dev_err("d_eq_in", e))?;
        launch_note(15, &[cl as u64]);
        // SAFETY: `d_tau_lo` holds `cl` ext3; `buf` holds `2^cl` ext3.
        let rc = unsafe {
            ffi::zkml_reg_wrange_eq_table(d_tau_lo.ptr(), buf.ptr_mut(), cl as u32, s.raw())
        };
        cuda_check("zkml_reg_wrange_eq_table(tau_lo)", rc)?;
        buf
    };
    mem.add_work(d_eq_in.len() * 8);

    // Sum-check scratch buffers.
    let max_mat_cells = spec
        .mats
        .iter()
        .map(|m| m.n_chunks * cc)
        .max()
        .unwrap_or(0);
    let max_half = (z_aligned.max(max_mat_cells).max(lb) / 2).max(1);
    let sc_nb = max_half.div_ceil(256).min(MAX_SC_BLOCKS).max(1);

    let mut d_partials = SecretDevBuf::<u64>::zeroed_on(5 * sc_nb * 3, s)?;
    let mut d_red_tmp = SecretDevBuf::<u64>::zeroed_on(16 * 3, s)?;
    let mut d_acc = SecretDevBuf::<u64>::zeroed_on(5 * 3, s)?;
    let mut d_mask_add = SecretDevBuf::<u64>::zeroed_on(5 * 3, s)?;
    mem.add_secret(d_partials.bytes() + d_red_tmp.bytes() + d_acc.bytes() + d_mask_add.bytes());

    let mut d_msg = DevBuf::<u64>::zeroed_on(5 * 3, Class::Work, s)
        .map_err(|e| dev_err("d_msg", e))?;
    let d_ones = upload_public_e3(&vec![E3::<Gl>::ONE; sc_nb], s)?;
    let mut d_r_chals = DevBuf::<u64>::zeroed_on(n * 3, Class::Work, s)
        .map_err(|e| dev_err("d_r_chals", e))?;
    let mut d_eq_r = DevBuf::<u64>::zeroed_on((1usize << r_mat_us) * 3, Class::Work, s)
        .map_err(|e| dev_err("d_eq_r", e))?;
    mem.add_work((d_msg.len() + d_ones.len() + d_r_chals.len() + d_eq_r.len()) * 8);

    let mut msgs: Vec<[E3<Gl>; 5]> = Vec::with_capacity(n);
    let mut r: Vec<E3<Gl>> = Vec::with_capacity(n);

    // 5. Sub-chunk rounds i = 0 .. cl.
    let mut d_aa_mat: Option<(SecretDevBuf<u64>, Vec<usize>, Vec<usize>)> = None;
    let mut cur_z_len = z_aligned;
    let mut cur_in_len = cc;
    let mode_z = if opts.test.cheat_non_boolean() { 6u32 } else { 2u32 };

    for i in 0..cl {
        // Materialize folded a'(m) once at round r_mat (when r_mat < cl).
        if i == r_mat_us && r_mat_us < cl && !spec.mats.is_empty() {
            let eq_r_host = eq_table(&r[..r_mat_us]);
            put_e3_public_at(d_eq_r.ptr_mut(), 0, &eq_r_host, s)?;
            let mut offsets = Vec::with_capacity(spec.mats.len());
            let mut lens = Vec::with_capacity(spec.mats.len());
            let mut total_aa = 0usize;
            for m in &spec.mats {
                let sl = (m.n_chunks * cc) >> r_mat_us;
                offsets.push(total_aa);
                lens.push(sl);
                total_aa += sl;
            }
            let mut d_aa = SecretDevBuf::<u64>::zeroed_on(total_aa * 3, s)?;
            mem.add_secret(d_aa.bytes());
            for (m_idx, m) in spec.mats.iter().enumerate() {
                let want_abs = a_prime_mode(spec.kinds[m.kind_ix].kind);
                let cells_ptr = weights.mat_ptr(m_idx, m.first_chunk, m.n_chunks, cc)?;
                launch_note(4, &[lens[m_idx] as u64, (1u64 << r_mat_us), want_abs as u64]);
                // SAFETY: `d_aa` slice at `offsets[m_idx]` holds `lens[m_idx]` ext3.
                let rc = unsafe {
                    ffi::zkml_reg_ew_norm_materialize(
                        cells_ptr,
                        d_eq_r.ptr(),
                        d_aa.mut_ptr().add(offsets[m_idx] * 3),
                        lens[m_idx],
                        1u32 << r_mat_us,
                        want_abs,
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_ew_norm_materialize", rc)?;
            }
            d_aa_mat = Some((d_aa, offsets, lens));
        }

        zero_dev(d_partials.mut_ptr(), 5 * sc_nb * 3, s)?;
        zero_dev(d_acc.mut_ptr(), 5 * 3, s)?;

        // Term A: w * a' over all normed matrices.
        if i < r_mat_us && !spec.mats.is_empty() {
            let eq_r_host = eq_table(&r[..i]);
            put_e3_public_at(d_eq_r.ptr_mut(), 0, &eq_r_host, s)?;
        }
        for (m_idx, m) in spec.mats.iter().enumerate() {
            let nk = &spec.kinds[m.kind_ix];
            let w_pair_mask = if i < nk.b { (1usize << (nk.b - i - 1)) - 1 } else { 0usize };
            let half_m = (m.n_chunks * cc) >> (i + 1);
            if i < r_mat_us {
                let want_abs = a_prime_mode(nk.kind);
                let cells_ptr = weights.mat_ptr(m_idx, m.first_chunk, m.n_chunks, cc)?;
                launch_note(3, &[half_m as u64, w_pair_mask as u64, (1u64 << i), want_abs as u64]);
                // SAFETY: all pointers live and sized for `half_m` pairs at stride `1 << i`.
                let rc = unsafe {
                    ffi::zkml_reg_ew_norm_stream_round(
                        cells_ptr,
                        d_eq_r.ptr(),
                        d_w_tabs[m.kind_ix].ptr(),
                        d_partials.mut_ptr(),
                        half_m,
                        w_pair_mask,
                        1u32 << i,
                        want_abs,
                        sc_nb as u32,
                        em_mats[m_idx].0.as_ptr(),
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_ew_norm_stream_round", rc)?;
            } else {
                let (d_aa, offsets, _) = d_aa_mat.as_ref().expect("materialized");
                launch_note(5, &[half_m as u64, w_pair_mask as u64, 0u64, 1u64]);
                // SAFETY: `d_aa` slice at `offsets[m_idx]` holds `2 * half_m` ext3.
                let rc = unsafe {
                    ffi::zkml_reg_ew_norm_dense_round(
                        d_aa.ptr().add(offsets[m_idx] * 3),
                        d_w_tabs[m.kind_ix].ptr(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        d_partials.mut_ptr(),
                        half_m,
                        w_pair_mask,
                        0u32,
                        1u32,
                        sc_nb as u32,
                        em_mats[m_idx].0.as_ptr(),
                        lambda.0.as_ptr(),
                        s.raw(),
                    )
                };
                cuda_check("zkml_reg_ew_norm_dense_round(term_a)", rc)?;
            }
        }

        // Term Z: om * z + [lambda * eq * lz * z * (1 - z)] over z_aligned >> i.
        if z_chunks > 0 {
            let half_z = cur_z_len / 2;
            let sub_half_log = (cl - 1 - i) as u32;
            launch_note(5, &[half_z as u64, 0u64, sub_half_log as u64, mode_z as u64]);
            // SAFETY: `d_z`, `d_om`, `d_lz` hold `2 * half_z` ext3; `d_eq_hi`/`d_eq_in` hold factored eq.
            let rc = unsafe {
                ffi::zkml_reg_ew_norm_dense_round(
                    ptr::null(),
                    ptr::null(),
                    d_z.ptr(),
                    d_om.ptr(),
                    d_lz.ptr(),
                    d_eq_hi.ptr(),
                    d_eq_in.ptr(),
                    d_partials.mut_ptr(),
                    half_z,
                    0usize,
                    sub_half_log,
                    mode_z,
                    sc_nb as u32,
                    E3::<Gl>::ONE.0.as_ptr(),
                    lambda.0.as_ptr(),
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_ew_norm_dense_round(term_z)", rc)?;
        }

        // Reduce partials -> d_acc, add mask, finalize message, D2H 120 B.
        reduce_partials_to_acc(&d_partials, &d_ones, &mut d_red_tmp, &mut d_acc, sc_nb, s)?;
        launch_note(16, &[i as u64]);
        // SAFETY: `d_mask_block` has 5*n ext3; `d_r_chals` has i ext3 populated.
        let rc_mr = unsafe {
            ffi::zkml_reg_wrange_mask_round(
                d_mask_block.ptr(),
                d_r_chals.ptr(),
                d_mask_add.mut_ptr(),
                eps.0.as_ptr(),
                n as u32,
                i as u32,
                0u32,
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_mask_round", rc_mr)?;
        launch_note(17, &[i as u64]);
        // SAFETY: `d_acc`, `d_mask_add`, `d_msg` each hold 5 ext3.
        let rc_fm = unsafe {
            ffi::zkml_reg_wrange_stream_finalize_msg(
                d_acc.ptr(),
                d_mask_add.ptr(),
                d_msg.ptr_mut(),
                E3::<Gl>::ZERO.0.as_ptr(),
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_stream_finalize_msg", rc_fm)?;

        let msg_vec = d2h_public_e3_slice(d_msg.ptr(), 5, s)?;
        let msg: [E3<Gl>; 5] = msg_vec.try_into().expect("5");
        let mut mb = [0u8; 5 * 24];
        for (k, e) in msg.iter().enumerate() {
            mb[k * 24..(k + 1) * 24].copy_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &mb);
        msgs.push(msg);
        let ri: E3<Gl> = ts.challenge("r");
        r.push(ri);
        put_e3_public_at(d_r_chals.ptr_mut(), i, &[ri], s)?;

        // Fold w_tab for kinds with i < nk.b.
        for (ki, nk) in spec.kinds.iter().enumerate() {
            if i < nk.b {
                w_tab_host[ki] = fold_e3_host(&w_tab_host[ki], ri);
                if w_tab_host[ki].len() == 1 {
                    put_e3_public_at(d_w_tabs[ki].ptr_mut(), 0, &[w_tab_host[ki][0], w_tab_host[ki][0]], s)?;
                } else {
                    put_e3_public_at(d_w_tabs[ki].ptr_mut(), 0, &w_tab_host[ki], s)?;
                }
            }
        }

        // Fold materialized d_aa_mat (shrinking by 2x).
        if let Some((old_aa, old_off, old_len)) = d_aa_mat.take() {
            let mut new_off = Vec::with_capacity(old_off.len());
            let mut new_len = Vec::with_capacity(old_len.len());
            let mut tot = 0usize;
            for &l in &old_len {
                let h = l / 2;
                new_off.push(tot);
                new_len.push(h);
                tot += h;
            }
            let mut new_aa = SecretDevBuf::<u64>::zeroed_on(tot.max(1) * 3, s)?;
            mem.add_secret(new_aa.bytes());
            for m_idx in 0..old_off.len() {
                if new_len[m_idx] > 0 {
                    // SAFETY: source has `2 * new_len[m_idx]`, dest has `new_len[m_idx]`.
                    unsafe {
                        dev_fold(
                            old_aa.ptr().add(old_off[m_idx] * 3),
                            new_aa.mut_ptr().add(new_off[m_idx] * 3),
                            new_len[m_idx],
                            ri,
                            s,
                        )?;
                    }
                }
            }
            mem.sub_secret(old_aa.bytes());
            drop(old_aa);
            d_aa_mat = Some((new_aa, new_off, new_len));
        }

        if z_chunks > 0 {
            let next_z = cur_z_len / 2;
            let mut new_z = SecretDevBuf::<u64>::zeroed_on(next_z * 3, s)?;
            mem.add_secret(new_z.bytes());
            dev_fold(d_z.ptr(), new_z.mut_ptr(), next_z, ri, s)?;
            mem.sub_secret(d_z.bytes());
            d_z = new_z;

            let mut new_om = DevBuf::<u64>::zeroed_on(next_z * 3, Class::Work, s)
                .map_err(|e| dev_err("fold_om", e))?;
            mem.add_work(new_om.len() * 8);
            dev_fold(d_om.ptr(), new_om.ptr_mut(), next_z, ri, s)?;
            mem.sub_work(d_om.len() * 8);
            d_om = new_om;

            let mut new_lz = DevBuf::<u64>::zeroed_on(next_z * 3, Class::Work, s)
                .map_err(|e| dev_err("fold_lz", e))?;
            mem.add_work(new_lz.len() * 8);
            dev_fold(d_lz.ptr(), new_lz.ptr_mut(), next_z, ri, s)?;
            mem.sub_work(d_lz.len() * 8);
            d_lz = new_lz;

            cur_z_len = next_z;
        }

        // Fold d_eq_in.
        let next_in = cur_in_len / 2;
        let mut new_eq_in = DevBuf::<u64>::zeroed_on(next_in * 3, Class::Work, s)
            .map_err(|e| dev_err("fold_eq_in", e))?;
        mem.add_work(new_eq_in.len() * 8);
        dev_fold(d_eq_in.ptr(), new_eq_in.ptr_mut(), next_in, ri, s)?;
        mem.sub_work(d_eq_in.len() * 8);
        d_eq_in = new_eq_in;
        cur_in_len = next_in;
    }

    // 6. Chunk boundary i == cl: assemble chunk-level columns of length lb = 2^(n - cl).
    let d_eq_r_chunk = if cl == 0 {
        upload_public_e3(&[E3::<Gl>::ONE], s)?
    } else {
        let mut buf = DevBuf::<u64>::zeroed_on(cc * 3, Class::Work, s)
            .map_err(|e| dev_err("d_eq_r_chunk", e))?;
        launch_note(15, &[cl as u64]);
        // SAFETY: `d_r_chals` holds `cl` ext3; `buf` holds `2^cl` ext3.
        let rc = unsafe {
            ffi::zkml_reg_wrange_eq_table(d_r_chals.ptr(), buf.ptr_mut(), cl as u32, s.raw())
        };
        cuda_check("zkml_reg_wrange_eq_table(r_lo)", rc)?;
        buf
    };
    mem.add_work(d_eq_r_chunk.len() * 8);

    let mut d_aa_chunk = SecretDevBuf::<u64>::zeroed_on(lb * 3, s)?;
    let mut d_zz_chunk = SecretDevBuf::<u64>::zeroed_on(lb * 3, s)?;
    let mut d_om_chunk = DevBuf::<u64>::zeroed_on(lb * 3, Class::Work, s)
        .map_err(|e| dev_err("d_om_chunk", e))?;
    let mut d_lz_chunk = DevBuf::<u64>::zeroed_on(lb * 3, Class::Work, s)
        .map_err(|e| dev_err("d_lz_chunk", e))?;
    mem.add_secret(d_aa_chunk.bytes() + d_zz_chunk.bytes());
    mem.add_work((d_om_chunk.len() + d_lz_chunk.len()) * 8);

    // Copy or directly materialize normed matrices into d_aa_chunk.
    if r_mat_us == cl {
        for (m_idx, m) in spec.mats.iter().enumerate() {
            let want_abs = a_prime_mode(spec.kinds[m.kind_ix].kind);
            let cells_ptr = weights.mat_ptr(m_idx, m.first_chunk, m.n_chunks, cc)?;
            launch_note(4, &[m.n_chunks as u64, (1u64 << cl), want_abs as u64]);
            // SAFETY: `m.first_chunk + m.n_chunks <= lb`; `d_eq_r_chunk` has `2^cl` ext3.
            let rc = unsafe {
                ffi::zkml_reg_ew_norm_materialize(
                    cells_ptr,
                    d_eq_r_chunk.ptr(),
                    d_aa_chunk.mut_ptr().add(m.first_chunk * 3),
                    m.n_chunks,
                    1u32 << cl,
                    want_abs,
                    s.raw(),
                )
            };
            cuda_check("zkml_reg_ew_norm_materialize(cl)", rc)?;
        }
    } else if let Some((d_aa, offsets, lens)) = d_aa_mat.take() {
        for (m_idx, m) in spec.mats.iter().enumerate() {
            debug_assert_eq!(lens[m_idx], m.n_chunks);
            // SAFETY: both slices hold `m.n_chunks` ext3 inside their allocations.
            unsafe {
                copy_d2d(
                    d_aa_chunk.mut_ptr().add(m.first_chunk * 3),
                    d_aa.ptr().add(offsets[m_idx] * 3),
                    m.n_chunks * 3,
                    s,
                )?;
            }
        }
        mem.sub_secret(d_aa.bytes());
        drop(d_aa);
    }

    // Copy folded z, om, lz active chunks into chunk-level columns and free sub-chunk buffers.
    if z_chunks > 0 {
        copy_d2d(d_zz_chunk.mut_ptr(), d_z.ptr(), z_chunks * 3, s)?;
        copy_d2d(d_om_chunk.ptr_mut(), d_om.ptr(), z_chunks * 3, s)?;
        copy_d2d(d_lz_chunk.ptr_mut(), d_lz.ptr(), z_chunks * 3, s)?;
    }
    mem.sub_secret(d_z.bytes());
    drop(d_z);
    mem.sub_work((d_om.len() + d_lz.len() + d_eq_in.len() + d_eq_hi.len()) * 8);
    drop(d_om);
    drop(d_lz);
    drop(d_eq_in);
    drop(d_eq_hi);

    // Fold pad chunks of a' and z against d_eq_r_chunk into [pc0 .. lb).
    let pc0 = pad_start >> cl;
    let pad_chunks = pad_len >> cl;
    {
        let mut d_pad_part = SecretDevBuf::<u64>::zeroed_on(MAX_SC_BLOCKS * 3, s)?;
        mem.add_secret(d_pad_part.bytes());
        for pc in 0..pad_chunks {
            launch_note(18, &[pc as u64, cc as u64]);
            // SAFETY: `pc * cc + cc <= pad_len`; `pc0 + pc < lb`.
            let rc_a = unsafe {
                ffi::zkml_reg_wrange_stream_pad_dot(
                    d_pad_a.ptr().add(pc * cc * 3),
                    d_eq_r_chunk.ptr(),
                    d_pad_part.mut_ptr(),
                    d_aa_chunk.mut_ptr().add((pc0 + pc) * 3),
                    cc,
                    MAX_SC_BLOCKS as u32,
                    s.raw(),
                )
            };
            cuda_check("pad_dot(pad_a)", rc_a)?;

            launch_note(19, &[pc as u64, cc as u64]);
            let rc_z = unsafe {
                ffi::zkml_reg_wrange_stream_pad_dot(
                    d_pad_z.ptr().add(pc * cc * 3),
                    d_eq_r_chunk.ptr(),
                    d_pad_part.mut_ptr(),
                    d_zz_chunk.mut_ptr().add((pc0 + pc) * 3),
                    cc,
                    MAX_SC_BLOCKS as u32,
                    s.raw(),
                )
            };
            cuda_check("pad_dot(pad_z)", rc_z)?;
        }
        mem.sub_secret(d_pad_part.bytes());
    }
    let mut d_pad_z_opt = Some(d_pad_z);
    if !retain_state {
        if let Some(pz) = d_pad_z_opt.take() {
            mem.sub_secret(pz.bytes());
            drop(pz);
        }
    }
    mem.sub_work(d_eq_r_chunk.len() * 8);
    drop(d_eq_r_chunk);

    // Public chunk-level w_chunk and eq_chunk.
    let mut w_chunk_host = vec![E3::<Gl>::ZERO; lb];
    for (m_idx, m) in spec.mats.iter().enumerate() {
        let val = em_mats[m_idx] * w_tab_host[m.kind_ix][0];
        for c in m.first_chunk..m.first_chunk + m.n_chunks {
            w_chunk_host[c] = val;
        }
    }
    let mut d_w_chunk = upload_public_e3(&w_chunk_host, s)?;
    let eq_lo_val = eq_pair_e3(&tau[..cl], &r[..cl]);
    let eq_chunk_host: Vec<E3<Gl>> = eq_hi_host.iter().map(|&e| eq_lo_val * e).collect();
    let mut d_eq_chunk = upload_public_e3(&eq_chunk_host, s)?;
    let d_eq_one = upload_public_e3(&[E3::<Gl>::ONE], s)?;
    mem.add_work((d_w_chunk.len() + d_eq_chunk.len() + d_eq_one.len()) * 8);

    // 7. Chunk-level sum-check rounds i = cl .. n.
    let mut cur_c = lb;
    let mode_both = if opts.test.cheat_non_boolean() { 7u32 } else { 3u32 };
    for i in cl..n {
        let half_c = cur_c / 2;
        zero_dev(d_partials.mut_ptr(), 5 * sc_nb * 3, s)?;
        zero_dev(d_acc.mut_ptr(), 5 * 3, s)?;

        launch_note(5, &[half_c as u64, (half_c - 1) as u64, 31u64, mode_both as u64]);
        // SAFETY: all 6 chunk buffers hold `2 * half_c` ext3; `d_eq_one` holds 1 ext3.
        let rc = unsafe {
            ffi::zkml_reg_ew_norm_dense_round(
                d_aa_chunk.ptr(),
                d_w_chunk.ptr(),
                d_zz_chunk.ptr(),
                d_om_chunk.ptr(),
                d_lz_chunk.ptr(),
                d_eq_one.ptr(),
                d_eq_chunk.ptr(),
                d_partials.mut_ptr(),
                half_c,
                half_c - 1,
                31u32,
                mode_both,
                sc_nb as u32,
                E3::<Gl>::ONE.0.as_ptr(),
                lambda.0.as_ptr(),
                s.raw(),
            )
        };
        cuda_check("zkml_reg_ew_norm_dense_round(chunk)", rc)?;

        reduce_partials_to_acc(&d_partials, &d_ones, &mut d_red_tmp, &mut d_acc, sc_nb, s)?;
        launch_note(16, &[i as u64]);
        let rc_mr = unsafe {
            ffi::zkml_reg_wrange_mask_round(
                d_mask_block.ptr(),
                d_r_chals.ptr(),
                d_mask_add.mut_ptr(),
                eps.0.as_ptr(),
                n as u32,
                i as u32,
                0u32,
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_mask_round(chunk)", rc_mr)?;
        launch_note(17, &[i as u64]);
        let rc_fm = unsafe {
            ffi::zkml_reg_wrange_stream_finalize_msg(
                d_acc.ptr(),
                d_mask_add.ptr(),
                d_msg.ptr_mut(),
                E3::<Gl>::ZERO.0.as_ptr(),
                s.raw(),
            )
        };
        cuda_check("zkml_reg_wrange_stream_finalize_msg(chunk)", rc_fm)?;

        let msg_vec = d2h_public_e3_slice(d_msg.ptr(), 5, s)?;
        let msg: [E3<Gl>; 5] = msg_vec.try_into().expect("5");
        let mut mb = [0u8; 5 * 24];
        for (k, e) in msg.iter().enumerate() {
            mb[k * 24..(k + 1) * 24].copy_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &mb);
        msgs.push(msg);
        let ri: E3<Gl> = ts.challenge("r");
        r.push(ri);
        put_e3_public_at(d_r_chals.ptr_mut(), i, &[ri], s)?;

        // Fold chunk columns.
        let mut next_aa = SecretDevBuf::<u64>::zeroed_on(half_c * 3, s)?;
        dev_fold(d_aa_chunk.ptr(), next_aa.mut_ptr(), half_c, ri, s)?;
        d_aa_chunk = next_aa;

        let mut next_zz = SecretDevBuf::<u64>::zeroed_on(half_c * 3, s)?;
        dev_fold(d_zz_chunk.ptr(), next_zz.mut_ptr(), half_c, ri, s)?;
        d_zz_chunk = next_zz;

        let mut next_w = DevBuf::<u64>::zeroed_on(half_c * 3, Class::Work, s)
            .map_err(|e| dev_err("fold_w_chunk", e))?;
        dev_fold(d_w_chunk.ptr(), next_w.ptr_mut(), half_c, ri, s)?;
        d_w_chunk = next_w;

        let mut next_om = DevBuf::<u64>::zeroed_on(half_c * 3, Class::Work, s)
            .map_err(|e| dev_err("fold_om_chunk", e))?;
        dev_fold(d_om_chunk.ptr(), next_om.ptr_mut(), half_c, ri, s)?;
        d_om_chunk = next_om;

        let mut next_lz = DevBuf::<u64>::zeroed_on(half_c * 3, Class::Work, s)
            .map_err(|e| dev_err("fold_lz_chunk", e))?;
        dev_fold(d_lz_chunk.ptr(), next_lz.ptr_mut(), half_c, ri, s)?;
        d_lz_chunk = next_lz;

        let mut next_eq = DevBuf::<u64>::zeroed_on(half_c * 3, Class::Work, s)
            .map_err(|e| dev_err("fold_eq_chunk", e))?;
        dev_fold(d_eq_chunk.ptr(), next_eq.ptr_mut(), half_c, ri, s)?;
        d_eq_chunk = next_eq;

        cur_c = half_c;
    }

    // 8. Honest round-0 check, device finals (72 B public D2H), transcript bind.
    if !(opts.test.cheat_over_cap() || opts.test.cheat_non_boolean()) {
        let g0 = msgs[0];
        if g0[0] + g0[1] != spec.constant(&ch) + eps * s_h {
            return Err(refuse(
                ew::NAME_EW3,
                "internal: the witness does not satisfy the norm argument",
            ));
        }
    }

    let mut d_finals = DevBuf::<u64>::zeroed_on(4 * 3, Class::Work, s)
        .map_err(|e| dev_err("d_finals", e))?;
    launch_note(20, &[n as u64]);
    // SAFETY: `d_aa_chunk` and `d_zz_chunk` hold 1 ext3; `d_finals` holds 4 ext3.
    let rc_fin = unsafe {
        ffi::zkml_reg_wrange_finals(
            d_aa_chunk.ptr(),
            d_aa_chunk.ptr(),
            d_aa_chunk.ptr(),
            d_zz_chunk.ptr(),
            d_mask_block.ptr(),
            d_r_chals.ptr(),
            d_finals.ptr_mut(),
            E3::<Gl>::ONE.0.as_ptr(),
            E3::<Gl>::ZERO.0.as_ptr(),
            n as u32,
            0u32,
            s.raw(),
        )
    };
    cuda_check("zkml_reg_wrange_finals", rc_fin)?;

    let finals = d2h_public_e3_slice(unsafe { d_finals.ptr().add(3) }, 3, s)?;
    let (a_r, z_r, hm_r) = (finals[0], finals[1], finals[2]);

    let mut fb = [0u8; 3 * 24];
    for (k, e) in [a_r, z_r, hm_r].iter().enumerate() {
        fb[k * 24..(k + 1) * 24].copy_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    let bind = ts.digest();
    ts.mark(Event::JointOpen { roots: 3, claims: 4 });

    let mut proof = NormProof::<Gl> {
        layout_id: layout.id,
        pcs_kind,
        r_a: *r_a,
        r_z,
        s_h,
        msgs,
        a_r,
        z_r,
        hm_r,
        opening: Vec::new(),
    };
    proof.opening = committer.finish_opening(n, &r, &bind, &proof)?;
    let bytes = proof.to_bytes();

    let state = retained_z.map(|d_z_snap| EwNormDeviceState {
        d_z: d_z_snap,
        d_pad_z: d_pad_z_opt.take().expect("retained d_pad_z"),
        d_mask_block,
        z_aligned,
    });
    Ok((
        EwNormOutput {
            proof,
            bytes,
            r,
            bind,
            stats: EwNormStats {
                r_mat,
                z_chunks,
                normed_chunks,
                peak_live_bytes: mem.peak_total,
                peak_secret_bytes: mem.peak_secret,
                peak_work_bytes: mem.peak_work,
            },
        },
        state,
    ))
}

/// Constant-flow device check of the E(W) column norm caps (`a_cap`, `a_o_cap`,
/// `c_gate`, `c_up`) directly on `gpu_wrange`'s compact `d_w`, before `R_R` is
/// committed (matching `ew::tool_check`'s fail-closed order with 0 Secret D2H).
pub fn check_caps_wrange_device(
    layout: &Layout,
    caps: &EwCaps,
    d_w: &crate::gpu_wrange::SecretDevBuf<u32>,
    nz_pos: &[usize],
) -> Result<(), Refusal> {
    let s = Stream::main();
    require_main(s, "check_caps_wrange_device")?;
    let spec = NormSpec::new(layout, caps).map_err(|e| refuse(ew::NAME_EW3, e))?;
    spec.check_nowrap(Gl::P).map_err(|e| refuse(ew::NAME_EW3, e))?;
    let cc = layout.chunk_cells();
    let offsets = wrange_mat_offsets(&spec, nz_pos)?;
    let weights = EwDeviceWeights::WrangeCompact { buf: d_w, mat_chunk_offsets: offsets };
    let max_z_mat = spec
        .mats
        .iter()
        .map(|m| {
            let nk = &spec.kinds[m.kind_ix];
            nk.k_bits << nk.b
        })
        .max()
        .unwrap_or(1);
    let mut d_z = SecretDevBuf::<u64>::zeroed_on(max_z_mat.max(1) * 3, s)?;
    let mut d_err = DevBuf::<u32>::zeroed_on(1, Class::Work, s).map_err(|e| dev_err("d_err", e))?;
    let max_cols = spec.kinds.iter().map(|nk| 1usize << nk.b).max().unwrap_or(1);
    let mut d_col_sums = SecretDevBuf::<u64>::zeroed_on(max_cols * 2, s)?;
    for (m_idx, m) in spec.mats.iter().enumerate() {
        let nk = &spec.kinds[m.kind_ix];
        let want_abs = a_prime_mode(nk.kind);
        let n_rows = (m.n_chunks * cc) >> nk.b;
        let cells_ptr = weights.mat_ptr(m_idx, m.first_chunk, m.n_chunks, cc)?;

        let rc1 = unsafe {
            ffi::zkml_reg_ew_norm_colsum_i32(cells_ptr, d_col_sums.mut_ptr(), n_rows, nk.b as u32, want_abs, s.raw())
        };
        cuda_check("zkml_reg_ew_norm_colsum_i32", rc1)?;
        let kind_bit = if nk.kind.a_prime_is_abs() { 0u32 } else { 1u32 };

        let rc2 = unsafe {
            ffi::zkml_reg_ew_norm_zbits(
                d_col_sums.ptr(),
                d_z.mut_ptr(),
                d_err.ptr_mut() as *mut u32,
                nk.b as u32,
                nk.k_bits as u32,
                nk.cap,
                kind_bit,
                0u32,
                s.raw(),
            )
        };
        cuda_check("zkml_reg_ew_norm_zbits", rc2)?;
    }
    let err_flag = d2h_public_u32(&d_err, s)?;
    if err_flag != 0 {
        let name = if (err_flag & 1u32) != 0 { ew::NAME_PROVER_L1 } else { ew::NAME_PROVER_L2 };
        return Err(refuse(name, "a column of a normed matrix is over its cap"));
    }
    Ok(())
}
