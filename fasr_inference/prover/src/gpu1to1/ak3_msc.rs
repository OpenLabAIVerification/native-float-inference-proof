use crate::gpu1to1::ak3_mem::{Class, DevBuf, DevErr, Stream};
use crate::gpu1to1::k2_ffi;
use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

/// One `GF(p^3)` element: canonical coordinates, coordinate 0 first.
pub type E3 = [u64; 3];

/// Goldilocks prime.
pub const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Rounds of one masked instance, at most.
pub const MAX_K: usize = 64;
/// Mask degree `d'`, at most (MSC_DMAX).
pub const DEG_MAX: usize = 7;
/// Plain round degree of the raised rounds, at most.
pub const BASE_MAX: usize = 6;
/// Table entries at the tail, at most.
pub const TAIL_L_MAX: usize = 256;
/// Monomials of a tail program, at most.
pub const TAIL_MONO_MAX: usize = 48;
/// Factors of a monomial, at most (the degree in the round variable).
pub const TAIL_F_MAX: usize = 6;

/// Launch-log ids of the 3 kernels (`cuda/1to1/ak3_msc.cu`).
pub const LOG_IDS: [(u32, &str); 3] = [(70, "k_msc_asm"), (71, "k_msc_tail"), (72, "k_msc_sum")];

static SCRUB_FAILED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn zkml_1to1_msc_asm(
        g: *mut u64,
        effs: *const u64,
        tail: *const u64,
        sprev: *const u64,
        off: *const u64,
        pub_out: *mut u64,
        eps: *const u64,
        j: u32,
        k: u32,
        base: u32,
        deg: u32,
        eoff: u32,
        st: *mut c_void,
    ) -> i32;

    fn zkml_1to1_msc_tail(
        tin: *const u64,
        tout: *mut u64,
        out: *mut u64,
        r: *const u64,
        nf: *const u8,
        idx: *const u16,
        coef: *const u64,
        nmono: u32,
        ntab: u32,
        l: u32,
        d: u32,
        do_fold: u32,
        do_eval: u32,
        st: *mut c_void,
    ) -> i32;

    fn zkml_1to1_msc_sum_prep(
        effs: *const u64,
        degs: *const u32,
        k: u32,
        tail: *mut u64,
        sprev: *mut u64,
        mu_t: *mut u64,
        st: *mut c_void,
    ) -> i32;

    fn zkml_1to1_msc_sum_fold(effs: *const u64, sprev: *mut u64, r: *const u64, deg: u32, eoff: u32, st: *mut c_void)
    -> i32;

    fn zkml_1to1_msc_sum_bcast(src: *const u64, dst: *mut u64, n: u32, st: *mut c_void) -> i32;

    fn zkml_1to1_msc_sum_atom(v: *const u64, m: *const u64, dst: *mut u64, r: *const u64, st: *mut c_void) -> i32;
}

/// Refusals of the engine, each by name.
#[derive(Debug)]
pub enum MscErr {
    Shape(&'static str),
    NonCanonical(&'static str),
    /// `kappa(r) = r (1 - r) = 0`: the masked final would equal the clear value.
    ZeroKappa,
    /// A round was assembled or folded out of order.
    Order(&'static str),
    Device(DevErr),
    Cuda { rc: i32, at: &'static str },
    ScrubSticky(&'static str),
}

impl fmt::Display for MscErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MscErr::Shape(s) => write!(f, "ak3_msc shape: {s}"),
            MscErr::NonCanonical(s) => write!(f, "ak3_msc non-canonical: {s}"),
            MscErr::ZeroKappa => write!(f, "ak3_msc kappa is zero: the masked final would equal the clear value"),
            MscErr::Order(s) => write!(f, "ak3_msc order: {s}"),
            MscErr::Device(e) => write!(f, "ak3_msc device: {e:?}"),
            MscErr::Cuda { rc, at } => write!(f, "ak3_msc cuda rc={rc} at {at}"),
            MscErr::ScrubSticky(s) => write!(f, "ak3_msc sticky scrub failure: {s}"),
        }
    }
}

impl std::error::Error for MscErr {}

impl From<DevErr> for MscErr {
    fn from(e: DevErr) -> Self {
        MscErr::Device(e)
    }
}

fn rc_ok(rc: i32, at: &'static str) -> Result<(), MscErr> {
    match rc {
        0 => Ok(()),
        -11 => Err(MscErr::Shape(at)),
        -13 => Err(MscErr::ZeroKappa),
        _ => Err(MscErr::Cuda { rc, at }),
    }
}

fn check_scrub_healthy() -> Result<(), MscErr> {
    if SCRUB_FAILED.load(Ordering::Acquire) {
        return Err(MscErr::ScrubSticky("prior secret device scrub failed"));
    }
    Ok(())
}

fn check_canon(v: E3, what: &'static str) -> Result<(), MscErr> {
    if v[0] < GL_P && v[1] < GL_P && v[2] < GL_P {
        Ok(())
    } else {
        Err(MscErr::NonCanonical(what))
    }
}

/// Test hooks of the scrub: a log of every freed secret buffer and a switch that skips the
/// zeroing (the canary control must then see data).
#[cfg(test)]
pub(crate) mod scrub_hook {
    use std::cell::{Cell, RefCell};
    thread_local! {
        pub(crate) static ARMED: Cell<bool> = const { Cell::new(false) };
        pub(crate) static SKIP: Cell<bool> = const { Cell::new(false) };
        /// (words, 1 if any word is nonzero after the scrub step)
        pub(crate) static LOG: RefCell<Vec<(usize, bool)>> = const { RefCell::new(Vec::new()) };
    }
    pub(crate) fn start(skip: bool) {
        ARMED.with(|a| a.set(true));
        SKIP.with(|s| s.set(skip));
        LOG.with(|l| l.borrow_mut().clear());
    }
    pub(crate) fn stop() -> Vec<(usize, bool)> {
        ARMED.with(|a| a.set(false));
        SKIP.with(|s| s.set(false));
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
}

/// Secret device words (`Class::Secret`, never pooled), zeroed and synced before the free.
pub struct SecSlice {
    buf: Option<DevBuf<u64>>,
    stream: Stream,
    len: usize,
}

impl SecSlice {
    /// `len` zero words.
    pub fn zeroed_on(len: usize, stream: Stream) -> Result<Self, MscErr> {
        check_scrub_healthy()?;
        if len == 0 {
            return Err(MscErr::Shape("SecSlice len must be > 0"));
        }
        let buf = DevBuf::<u64>::zeroed_on(len, Class::Secret, stream)?;
        Ok(SecSlice { buf: Some(buf), stream, len })
    }

    /// Secret words from a host slice. The caller owns the host copy and scrubs it; no entry
    /// of the engine needs a host copy of a secret offset or home scalar.
    pub fn from_host(host: &[u64], stream: Stream) -> Result<Self, MscErr> {
        check_scrub_healthy()?;
        if host.is_empty() {
            return Err(MscErr::Shape("SecSlice upload must be non-empty"));
        }
        let buf = DevBuf::<u64>::upload_on(host, Class::Secret, stream)?;
        Ok(SecSlice { buf: Some(buf), stream, len: host.len() })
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

    pub fn as_ptr(&self) -> *const u64 {
        self.buf.as_ref().map_or(std::ptr::null(), DevBuf::ptr)
    }

    pub fn as_mut_ptr(&mut self) -> *mut u64 {
        self.buf.as_mut().map_or(std::ptr::null_mut(), DevBuf::ptr_mut)
    }

    /// Zeroes the words on the device, syncs, then frees. A failure sets the sticky refusal and
    /// holds the block (never freed unscrubbed).
    pub fn scrub_now(&mut self) -> Result<(), MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let Some(mut buf) = self.buf.take() else {
            return Ok(());
        };
        let bytes = self.len.checked_mul(8).ok_or(MscErr::Shape("SecSlice byte size overflow"))?;
        #[cfg(test)]
        let skip = scrub_hook::SKIP.with(|s| s.get());
        #[cfg(not(test))]
        let skip = false;
        if !skip {
            // SAFETY: `buf` owns `bytes` device bytes on `self.stream`.
            let rc = unsafe { k2_ffi::zkml_1to1_k2_memset_async(buf.ptr_mut() as *mut c_void, 0, bytes, self.stream.raw()) };
            if rc != 0 {
                SCRUB_FAILED.store(true, Ordering::Release);
                std::mem::forget(buf);
                return Err(MscErr::Cuda { rc, at: "ak3_msc::scrub_now memset" });
            }
        }
        if let Err(e) = self.stream.sync("ak3_msc::scrub_now sync") {
            SCRUB_FAILED.store(true, Ordering::Release);
            std::mem::forget(buf);
            return Err(MscErr::Device(e));
        }
        #[cfg(test)]
        if scrub_hook::ARMED.with(|a| a.get()) {
            let mut after = vec![0u64; self.len];
            // SAFETY: test-only readback of a block just scrubbed, before the free.
            let rc = unsafe {
                k2_ffi::zkml_1to1_k2_d2h_by(
                    after.as_mut_ptr() as *mut c_void,
                    buf.ptr() as *const c_void,
                    bytes,
                    self.stream.raw(),
                    0,
                )
            };
            let nz = rc != 0 || after.iter().any(|&w| w != 0);
            scrub_hook::LOG.with(|l| l.borrow_mut().push((self.len, nz)));
        }
        buf.drop_synced(true);
        Ok(())
    }

    /// Test only: a counted device-to-host copy of a secret block (the D2H probe control).
    #[cfg(test)]
    pub(crate) fn download_for_test(&self) -> Result<Vec<u64>, MscErr> {
        let buf = self.buf.as_ref().ok_or(MscErr::Shape("SecSlice already scrubbed"))?;
        Ok(buf.download_on(self.stream)?)
    }
}

impl Drop for SecSlice {
    fn drop(&mut self) {
        let _ = self.scrub_now();
    }
}

/// Public device words (`Class::Work`): round messages, `mu_t`, masked finals.
pub struct PubBuf {
    buf: DevBuf<u64>,
    stream: Stream,
}

impl PubBuf {
    pub fn zeroed_on(len: usize, stream: Stream) -> Result<Self, MscErr> {
        if len == 0 {
            return Err(MscErr::Shape("PubBuf len must be > 0"));
        }
        Ok(PubBuf { buf: DevBuf::<u64>::zeroed_on(len, Class::Work, stream)?, stream })
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn as_ptr(&self) -> *const u64 {
        self.buf.ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u64 {
        self.buf.ptr_mut()
    }

    /// The first `n` words on the host: public values only.
    pub fn download(&self, n: usize) -> Result<Vec<u64>, MscErr> {
        let mut out = vec![0u64; n];
        self.buf.download_range_into_on(0, &mut out, self.stream)?;
        Ok(out)
    }
}

fn words_to_e3(w: &[u64]) -> Vec<E3> {
    w.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

/// `k` rounds of one masked instance: the degrees `d'_j` and the masks on the device.
/// Order per round: `round` (K-ASM), the host draws the challenge from the public message,
/// `fold` (K-SUM). `prep` and `set_eps` come first.
pub struct MaskedLoop {
    stream: Stream,
    degs: Vec<u32>,
    eoffs: Vec<u32>,
    effs: SecSlice,
    tail: SecSlice,
    sprev: SecSlice,
    msg: PubBuf,
    mu: PubBuf,
    j: usize,
    eps: Option<E3>,
    prepped: bool,
    pending: bool,
}

impl MaskedLoop {
    /// `effs`: `3 sum_j (d'_j + 1)` secret words, round `j` from coefficient `D_j = sum_{i<j} (d'_i + 1)`.
    pub fn new(degs: &[usize], effs: SecSlice, stream: Stream) -> Result<Self, MscErr> {
        check_scrub_healthy()?;
        let k = degs.len();
        if k == 0 || k > MAX_K {
            return Err(MscErr::Shape("rounds must be in 1..=64"));
        }
        if degs.iter().any(|&d| !(2..=DEG_MAX).contains(&d)) {
            return Err(MscErr::Shape("mask degree must be in 2..=7"));
        }
        let mut eoffs = Vec::with_capacity(k);
        let mut c = 0u32;
        for &d in degs {
            eoffs.push(c);
            c += d as u32 + 1;
        }
        if effs.len() != 3 * c as usize {
            return Err(MscErr::Shape("effs length != 3 sum (d' + 1)"));
        }
        Ok(MaskedLoop {
            stream,
            degs: degs.iter().map(|&d| d as u32).collect(),
            eoffs,
            effs,
            tail: SecSlice::zeroed_on(3 * k, stream)?,
            sprev: SecSlice::zeroed_on(3, stream)?,
            msg: PubBuf::zeroed_on(3 * (DEG_MAX + 1), stream)?,
            mu: PubBuf::zeroed_on(3, stream)?,
            j: 0,
            eps: None,
            prepped: false,
            pending: false,
        })
    }

    pub fn rounds(&self) -> usize {
        self.degs.len()
    }

    pub fn rounds_done(&self) -> usize {
        self.j
    }

    /// K-SUM prep: the tails, `sprev := 0` and `mu_t` (public, returned).
    pub fn prep(&mut self) -> Result<E3, MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if self.prepped {
            return Err(MscErr::Order("prep ran twice"));
        }
        // SAFETY: lengths fixed at `new`; the stream is the compute stream.
        rc_ok(
            unsafe {
                zkml_1to1_msc_sum_prep(
                    self.effs.as_ptr(),
                    self.degs.as_ptr(),
                    self.degs.len() as u32,
                    self.tail.as_mut_ptr(),
                    self.sprev.as_mut_ptr(),
                    self.mu.as_mut_ptr(),
                    self.stream.raw(),
                )
            },
            "ak3_msc::prep",
        )?;
        self.prepped = true;
        let w = self.mu.download(3)?;
        Ok([w[0], w[1], w[2]])
    }

    /// The public round combiner `eps` (drawn after `mu_t` is absorbed).
    pub fn set_eps(&mut self, eps: E3) -> Result<(), MscErr> {
        check_canon(eps, "eps")?;
        self.eps = Some(eps);
        Ok(())
    }

    /// K-ASM: the masked message `h_j(0..=d'_j)` of round `j` from the plain values `g` (`base + 1`
    /// ext3 values, zeroed by the kernel) and an optional device offset (1 ext3, never copied).
    pub fn round(&mut self, g: &mut SecSlice, base: usize, off: Option<&SecSlice>) -> Result<Vec<E3>, MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        check_scrub_healthy()?;
        if !self.prepped {
            return Err(MscErr::Order("round before prep"));
        }
        let eps = self.eps.ok_or(MscErr::Order("round before set_eps"))?;
        if self.pending {
            return Err(MscErr::Order("round before the fold of the last round"));
        }
        if self.j >= self.degs.len() {
            return Err(MscErr::Order("round past the end"));
        }
        let deg = self.degs[self.j] as usize;
        if base == 0 || base > BASE_MAX || base > deg {
            return Err(MscErr::Shape("plain degree must be in 1..=min(6, d')"));
        }
        if g.len() < 3 * (base + 1) {
            return Err(MscErr::Shape("g holds fewer than base + 1 values"));
        }
        if let Some(o) = off {
            if o.len() < 3 {
                return Err(MscErr::Shape("offset holds fewer than 1 value"));
            }
        }
        // SAFETY: lengths checked above; `eps` is a host array of 3 words.
        rc_ok(
            unsafe {
                zkml_1to1_msc_asm(
                    g.as_mut_ptr(),
                    self.effs.as_ptr(),
                    self.tail.as_ptr(),
                    self.sprev.as_ptr(),
                    off.map_or(std::ptr::null(), SecSlice::as_ptr),
                    self.msg.as_mut_ptr(),
                    eps.as_ptr(),
                    self.j as u32,
                    self.degs.len() as u32,
                    base as u32,
                    deg as u32,
                    self.eoffs[self.j],
                    self.stream.raw(),
                )
            },
            "ak3_msc::round",
        )?;
        self.pending = true;
        let w = self.msg.download(3 * (deg + 1))?;
        Ok(words_to_e3(&w))
    }

    /// K-SUM fold: binds the mask of the round at the public challenge `r` (`sprev += s_j(r)`).
    pub fn fold(&mut self, r: E3) -> Result<(), MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        check_canon(r, "r")?;
        if !self.pending {
            return Err(MscErr::Order("fold without a round"));
        }
        // SAFETY: shapes fixed at `new`.
        rc_ok(
            unsafe {
                zkml_1to1_msc_sum_fold(
                    self.effs.as_ptr(),
                    self.sprev.as_mut_ptr(),
                    r.as_ptr(),
                    self.degs[self.j],
                    self.eoffs[self.j],
                    self.stream.raw(),
                )
            },
            "ak3_msc::fold",
        )?;
        self.pending = false;
        self.j += 1;
        Ok(())
    }

    /// Zeroes every secret buffer and reports a failed scrub.
    pub fn finish(mut self) -> Result<(), MscErr> {
        let mut first: Result<(), MscErr> = Ok(());
        for b in [&mut self.effs, &mut self.tail, &mut self.sprev] {
            let r = b.scrub_now();
            if first.is_ok() {
                first = r;
            }
        }
        first
    }
}

#[derive(Clone, Debug)]
pub struct TailProg {
    ntab: usize,
    nf: Vec<u8>,
    idx: Vec<u16>,
    coef: Vec<u64>,
}

impl TailProg {
    /// `monos`: (coefficient, table indices), at most 6 indices per monomial.
    pub fn new(ntab: usize, monos: &[(E3, Vec<u16>)]) -> Result<Self, MscErr> {
        if ntab == 0 || ntab > 0xFFFF {
            return Err(MscErr::Shape("tail program: table count must be in 1..=65535"));
        }
        if monos.len() > TAIL_MONO_MAX {
            return Err(MscErr::Shape("tail program: more than 48 monomials"));
        }
        let (mut nf, mut idx, mut coef) = (Vec::new(), Vec::new(), Vec::new());
        for (c, ix) in monos {
            check_canon(*c, "tail coefficient")?;
            if ix.len() > TAIL_F_MAX {
                return Err(MscErr::Shape("tail program: more than 6 factors in a monomial"));
            }
            if ix.iter().any(|&i| (i as usize) >= ntab) {
                return Err(MscErr::Shape("tail program: table index out of range"));
            }
            nf.push(ix.len() as u8);
            let mut row = [0u16; TAIL_F_MAX];
            row[..ix.len()].copy_from_slice(ix);
            idx.extend_from_slice(&row);
            coef.extend_from_slice(c);
        }
        Ok(TailProg { ntab, nf, idx, coef })
    }

    /// The degree of the round polynomial in the round variable: the most factors of a monomial.
    pub fn degree(&self) -> usize {
        self.nf.iter().copied().max().map_or(0, usize::from)
    }

    pub fn nmono(&self) -> usize {
        self.nf.len()
    }
}

/// `ntab` tables of `len <= 256` ext3 entries in 2 ping-pong buffers (variable 0 = adjacent pairs).
pub struct TailTables {
    a: SecSlice,
    b: SecSlice,
    cur_b: bool,
    ntab: usize,
    len: usize,
    stream: Stream,
}

impl TailTables {
    pub fn new(ntab: usize, len: usize, stream: Stream) -> Result<Self, MscErr> {
        if ntab == 0 || ntab > 0xFFFF {
            return Err(MscErr::Shape("tail tables: count must be in 1..=65535"));
        }
        if len < 2 || len > TAIL_L_MAX || !len.is_power_of_two() {
            return Err(MscErr::Shape("tail tables: length must be a power of 2 in 2..=256"));
        }
        let words = 3 * ntab * len;
        Ok(TailTables { a: SecSlice::zeroed_on(words, stream)?, b: SecSlice::zeroed_on(words, stream)?, cur_b: false, ntab, len, stream })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn ntab(&self) -> usize {
        self.ntab
    }

    fn cur_ptr(&self) -> *const u64 {
        if self.cur_b { self.b.as_ptr() } else { self.a.as_ptr() }
    }

    fn cur_mut(&mut self) -> *mut u64 {
        if self.cur_b { self.b.as_mut_ptr() } else { self.a.as_mut_ptr() }
    }

    fn other_mut(&mut self) -> *mut u64 {
        if self.cur_b { self.a.as_mut_ptr() } else { self.b.as_mut_ptr() }
    }

    /// Slot `slot` of the current tables: `3 len` words.
    pub fn slot_ptr(&self, slot: usize) -> *const u64 {
        if slot >= self.ntab {
            return std::ptr::null();
        }
        // SAFETY: inside the `3 ntab len` words of the current buffer.
        unsafe { self.cur_ptr().add(3 * self.len * slot) }
    }

    /// Mutable pointer to slot `slot` of the current tables: `3 len` words.
    pub fn slot_ptr_mut(&mut self, slot: usize) -> *mut u64 {
        if slot >= self.ntab {
            return std::ptr::null_mut();
        }
        let len = self.len;
        // SAFETY: inside the `3 ntab len` words of the current buffer.
        unsafe { self.cur_mut().add(3 * len * slot) }
    }

    /// Copies `3 len` device words from raw secret pointer `src` into `slot` on the compute stream.
    pub unsafe fn load_slot_ptr(&mut self, slot: usize, src: *const u64) -> Result<(), MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if slot >= self.ntab {
            return Err(MscErr::Shape("slot out of range"));
        }
        if src.is_null() {
            return Err(MscErr::Shape("null slot source"));
        }
        let (n, len) = (3 * self.len, self.len);
        let dst = unsafe { self.cur_mut().add(3 * len * slot) };
        rc_ok(
            unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src, n, self.stream.raw()) },
            "ak3_msc::load_slot_ptr",
        )
    }

    /// Copies a `3 len`-word secret slice into slot `slot` on the device (device to device).
    pub fn load_slot_dev(&mut self, slot: usize, src: &SecSlice) -> Result<(), MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if slot >= self.ntab {
            return Err(MscErr::Shape("slot out of range"));
        }
        if src.len() != 3 * self.len {
            return Err(MscErr::Shape("slot source must hold 3 len words"));
        }
        let (n, len) = (3 * self.len, self.len);
        // SAFETY: both ranges hold `n` words (checked); same compute stream.
        let dst = unsafe { self.cur_mut().add(3 * len * slot) };
        rc_ok(
            unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src.as_ptr(), n, self.stream.raw()) },
            "ak3_msc::load_slot_dev",
        )
    }

    /// K-SUM broadcast: slot `slot` := the device scalar `m` in every entry.
    pub fn bcast_slot(&mut self, slot: usize, m: &SecSlice) -> Result<(), MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if slot >= self.ntab {
            return Err(MscErr::Shape("slot out of range"));
        }
        if m.len() < 3 {
            return Err(MscErr::Shape("scalar holds fewer than 1 value"));
        }
        let len = self.len;
        // SAFETY: the slot holds `3 len` words.
        let dst = unsafe { self.cur_mut().add(3 * len * slot) };
        rc_ok(unsafe { zkml_1to1_msc_sum_bcast(m.as_ptr(), dst, len as u32, self.stream.raw()) }, "ak3_msc::bcast_slot")
    }

    /// Test only: writes `3 len` words of slot `slot` from the host.
    #[cfg(test)]
    pub(crate) fn upload_slot_for_test(&mut self, slot: usize, words: &[u64]) -> Result<(), MscErr> {
        let tmp = SecSlice::from_host(words, self.stream)?;
        self.load_slot_dev(slot, &tmp)
    }

    /// Test only: all current tables on the host (a counted secret copy).
    #[cfg(test)]
    pub(crate) fn download_for_test(&self) -> Result<Vec<u64>, MscErr> {
        let buf = if self.cur_b { &self.b } else { &self.a };
        let v = buf.download_for_test()?;
        Ok(v[..3 * self.ntab * self.len].to_vec())
    }

    fn launch(
        &mut self,
        prog: Option<&TailProg>,
        d: usize,
        r: E3,
        fold: bool,
        out: Option<&mut SecSlice>,
    ) -> Result<(), MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        check_scrub_healthy()?;
        check_canon(r, "r")?;
        if let Some(p) = prog {
            if p.ntab != self.ntab {
                return Err(MscErr::Shape("program table count differs"));
            }
            if d > BASE_MAX || d < p.degree() {
                return Err(MscErr::Shape("wrong degree: D must be in degree..=6"));
            }
            match &out {
                Some(o) if o.len() >= 3 * (d + 1) => {}
                _ => return Err(MscErr::Shape("out holds fewer than D + 1 values")),
            }
        }
        if fold && self.len < 2 {
            return Err(MscErr::Shape("nothing to fold"));
        }
        if prog.is_some() && fold && self.len < 4 {
            return Err(MscErr::Shape("evaluation after the fold needs 2 entries"));
        }
        let (nf, idx, coef, nmono) =
            prog.map_or((std::ptr::null(), std::ptr::null(), std::ptr::null(), 0usize), |p| {
                (p.nf.as_ptr(), p.idx.as_ptr(), p.coef.as_ptr(), p.nf.len())
            });
        let out_ptr = out.map_or(std::ptr::null_mut(), SecSlice::as_mut_ptr);
        let tin = self.cur_ptr();
        let tout = if fold { self.other_mut() } else { std::ptr::null_mut() };
        // SAFETY: `tin`/`tout` hold `3 ntab len` words each (ping-pong, disjoint); the program
        // arrays are host arrays of the lengths the entry reads.
        rc_ok(
            unsafe {
                zkml_1to1_msc_tail(
                    tin,
                    tout,
                    out_ptr,
                    r.as_ptr(),
                    nf,
                    idx,
                    coef,
                    nmono as u32,
                    self.ntab as u32,
                    self.len as u32,
                    d as u32,
                    fold as u32,
                    prog.is_some() as u32,
                    self.stream.raw(),
                )
            },
            "ak3_msc::tail",
        )?;
        if fold {
            self.cur_b = !self.cur_b;
            self.len /= 2;
        }
        Ok(())
    }

    /// K-TAIL: `g(0..=d)` of the program on the current tables into `out` (secret, `d + 1` values).
    pub fn eval(&mut self, prog: &TailProg, d: usize, out: &mut SecSlice) -> Result<(), MscErr> {
        self.launch(Some(prog), d, [0; 3], false, Some(out))
    }

    /// K-TAIL: fold on variable 0 at the public `r`, then `g(0..=d)` of the folded tables.
    pub fn fold_eval(&mut self, r: E3, prog: &TailProg, d: usize, out: &mut SecSlice) -> Result<(), MscErr> {
        self.launch(Some(prog), d, r, true, Some(out))
    }

    /// K-TAIL: fold only (the last round may leave 1 entry per table).
    pub fn fold(&mut self, r: E3) -> Result<(), MscErr> {
        self.launch(None, 0, r, true, None)
    }

    /// K-SUM atom final: `dst := V + M kappa(r)` with `V` the entry of slot `slot` (1 entry left),
    /// `M` the device scalar. `r` is public and must have `kappa(r) != 0`. The result is the
    /// masked final and goes to a public buffer.
    pub fn atom_final(&self, slot: usize, m: &SecSlice, r: E3, dst: &mut PubBuf) -> Result<(), MscErr> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        check_canon(r, "r")?;
        if r[1] == 0 && r[2] == 0 && (r[0] == 0 || r[0] == 1) {
            return Err(MscErr::ZeroKappa);
        }
        if self.len != 1 {
            return Err(MscErr::Shape("atom final needs tables folded to 1 entry"));
        }
        if slot >= self.ntab || m.len() < 3 || dst.len() < 3 {
            return Err(MscErr::Shape("atom final: slot, scalar or output too short"));
        }
        // SAFETY: the slot holds 1 entry (3 words); `m` and `dst` hold at least 3 words.
        rc_ok(
            unsafe { zkml_1to1_msc_sum_atom(self.slot_ptr(slot), m.as_ptr(), dst.as_mut_ptr(), r.as_ptr(), self.stream.raw()) },
            "ak3_msc::atom_final",
        )
    }

    /// Zeroes both buffers and reports a failed scrub.
    pub fn finish(mut self) -> Result<(), MscErr> {
        let r1 = self.a.scrub_now();
        let r2 = self.b.scrub_now();
        r1.and(r2)
    }
}
