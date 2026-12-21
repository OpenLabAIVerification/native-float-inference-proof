#![cfg(feature = "cuda_kernels")]

use std::ffi::{c_void, CStr};
use std::os::raw::c_char;

use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{
    base_tree_domain, check_base_domain_id, is_end_oracle, is_reg_oracle, CommitCfg, Shape, END_LAYER, MAX_LAYER,
    ORACLE_MODEL,
};
use zkml_reduction::fasr_next::c2p::reg_prove::reg_td;

/// C-ABI row-group callback filling `rows8` (`8 x 2^ell` u64 on device) for group `g` on `stream`.
pub type FillFn = extern "C" fn(*mut c_void, u32, *mut u64, *mut c_void) -> i32;

#[derive(Debug)]
pub enum RsError {
    /// The call is wrong: a shape, a run, a leaf list.
    Refused(String),
    /// A device call failed.
    Device(String),
    /// The opening self-check failed: a recomputed tile root differs from the stored level (the
    /// rows are not the committed rows, or the seed is not the commit seed). No record is returned.
    SelfCheck,
}

impl std::fmt::Display for RsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RsError::Refused(s) => write!(f, "rowstream refused: {s}"),
            RsError::Device(s) => write!(f, "rowstream device error: {s}"),
            RsError::SelfCheck => write!(f, "rowstream opening self-check failed (tile root != stored level)"),
        }
    }
}

impl std::error::Error for RsError {}

/// Columns `[col0, col0 + ncols)` of every row. `kind` 0: `i32` weights times
/// `mult`, from `w_off` (the weight of row `r`, column `c` is
/// `w[w_off + (c - col0) 2^log_m + r]`). `kind` 1: canonical `u64` cells.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub col0: u64,
    pub ncols: u64,
    pub w_off: u64,
    pub mult: u64,
    pub kind: u32,
    pub pad: u32,
}

impl Run {
    pub fn weights(col0: u64, ncols: u64, w_off: u64, mult: u64) -> Run {
        Run { col0, ncols, w_off, mult, kind: 0, pad: 0 }
    }
    pub fn cells(col0: u64, ncols: u64, w_off: u64) -> Run {
        Run { col0, ncols, w_off, mult: 1, kind: 1, pad: 0 }
    }
}

#[repr(C)]
struct ArgsC {
    log_n: u32,
    log_m: u32,
    loge: u32,
    layer: u32,
    oracle: u32,
    tree_domain: u32,
    pad_coeffs: u64,
    seed: *const u32,
    runs: *const Run,
    nruns: u32,
    mutant: u32,
    w: *const i32,
    cells: *const u64,
    fill: Option<extern "C" fn(*mut c_void, u32, *mut u64, *mut c_void) -> i32>,
    fill_ctx: *mut c_void,
}

unsafe extern "C" {
    fn zkml_rs_last_error() -> *const c_char;
    fn zkml_rs_seed_os(out: *mut *mut c_void) -> i32;
    fn zkml_rs_seed_new(bytes32: *mut u8, out: *mut *mut c_void) -> i32;
    fn zkml_rs_seed_dev(s: *mut c_void) -> *const u32;
    fn zkml_rs_seed_free(s: *mut c_void) -> i32;
    fn zkml_rs_commit(a: *const ArgsC, root: *mut u8, peak: *mut u64, out: *mut *mut c_void) -> i32;
    fn zkml_rs_open(
        h: *mut c_void,
        a: *const ArgsC,
        u: *const u64,
        nu: u64,
        out: *mut u8,
        cap: u64,
        rec_bytes: *mut u64,
        ok: *mut u32,
    ) -> i32;
    fn zkml_rs_level_len(h: *mut c_void, l: u32, n: *mut u64) -> i32;
    fn zkml_rs_level_read(h: *mut c_void, l: u32, out: *mut u32) -> i32;
    fn zkml_rs_info(h: *mut c_void, lp: *mut u32, dep: *mut u32, groups: *mut u64) -> i32;
    fn zkml_rs_free(h: *mut c_void);
    fn zkml_rs_pad_linear(seed: *const u32, layer: u32, oracle: u32, start: u64, n: u64, dst: *mut u64, st: *mut c_void) -> i32;
    fn zkml_rs_fill_group(a: *const ArgsC, g: u32, rows8: *mut u64) -> i32;
    fn zkml_rs_d2h_counts(v: *mut u64);
    fn zkml_rs_scrub_stats(v: *mut u64);
    #[cfg(feature = "c2p_test_seed")]
    fn zkml_rs_test_switches(audit: i32, skip_scrub: i32, plant_leak: i32);
    #[cfg(feature = "c2p_test_seed")]
    fn zkml_rs_test_upload(h: *const c_void, n: u64, d: *mut *mut c_void) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn zkml_rs_test_download(d: *const c_void, n: u64, h: *mut c_void) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn zkml_rs_test_alloc(n: u64, d: *mut *mut c_void) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn zkml_rs_test_free(d: *mut c_void, n: u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn zkml_rs_test_expand_cells(w: *const i32, n: u64, mult: u64, out: *mut u64) -> i32;
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(zkml_rs_last_error()) }.to_string_lossy().into_owned()
}

fn rc(code: i32) -> Result<(), RsError> {
    match code {
        0 => Ok(()),
        1 => Err(RsError::Refused(last_error())),
        _ => Err(RsError::Device(last_error())),
    }
}

pub struct RsSeed {
    h: *mut c_void,
    model: bool,
}

impl RsSeed {
    /// 32 bytes of OS entropy, drawn and uploaded by the library.
    pub fn fresh() -> Result<RsSeed, RsError> {
        let mut h = std::ptr::null_mut();
        rc(unsafe { zkml_rs_seed_os(&mut h) })?;
        Ok(RsSeed { h, model: false })
    }

    pub fn from_model_key(bytes: &mut [u8; 32]) -> Result<RsSeed, RsError> {
        let mut acc = 0u8;
        for &b in bytes.iter() {
            acc |= b;
        }
        if acc == 0 {
            zero_bytes(bytes);
            return Err(RsError::Refused("rowstream: model seed is all-zero".into()));
        }
        let mut h = std::ptr::null_mut();
        let res = rc(unsafe { zkml_rs_seed_new(bytes.as_mut_ptr(), &mut h) });
        zero_bytes(bytes);
        res?;
        Ok(RsSeed { h, model: true })
    }

    /// A given seed (byte gates only); `bytes` is zeroed. Only in a
    /// `c2p_test_seed` build: a known seed makes salts and pads known.
    #[cfg(feature = "c2p_test_seed")]
    pub fn from_bytes_for_test(bytes: &mut [u8; 32]) -> Result<RsSeed, RsError> {
        let mut h = std::ptr::null_mut();
        let res = rc(unsafe { zkml_rs_seed_new(bytes.as_mut_ptr(), &mut h) });
        zero_bytes(bytes);
        res?;
        Ok(RsSeed { h, model: false })
    }

    /// Whether this seed is a model key restricted to oracle 5.
    pub fn is_model_key(&self) -> bool {
        self.model
    }

    /// The device seed pointer (read only; for the library calls of 1 proof).
    pub fn dev_ptr(&self) -> *const u32 {
        unsafe { zkml_rs_seed_dev(self.h) }
    }

    /// Zero, read back, free. `Err` names a failed wipe.
    pub fn wipe(mut self) -> Result<(), RsError> {
        let h = std::mem::replace(&mut self.h, std::ptr::null_mut());
        match unsafe { zkml_rs_seed_free(h) } {
            0 => Ok(()),
            n => Err(RsError::Device(format!("seed wipe failed, code {n}"))),
        }
    }
}

impl Drop for RsSeed {
    fn drop(&mut self) {
        if !self.h.is_null() && unsafe { zkml_rs_seed_free(self.h) } != 0 {
            eprintln!("[ROWSTREAM] seed scrub failed");
        }
    }
}

/// Is `d` a leaf domain this API may hash oracle `oracle` under: the base domain, or the registered
/// domain `reg_td(oracle, rv)` of an explicit `rv` (E-16 (2))? Any other word is refused.
fn domain_allowed(oracle: u32, d: u32) -> bool {
    d == base_tree_domain(oracle) || (0..=255u8).any(|rv| d == reg_td(oracle, rv))
}

/// What 1 commitment is: its shape, cfg and leaf domain. The fields are private and
/// [`Layout::new`] is the only constructor outside the test feature: a caller cannot drop the H1
/// pad slot or choose a leaf domain outside [`domain_allowed`] (F2 Lane B review P1-2). The
/// library call re-derives both from `cfg` at the FFI boundary ([`Layout::check`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    log_n: u32,
    log_m: u32,
    loge: u32,
    layer: u32,
    oracle: u32,
    tree_domain: u32,
    /// Random top coefficients of every row (0 without H1).
    pad_coeffs: u64,
    cfg: CommitCfg,
}

impl Layout {
    /// From the trunk `Shape`/`CommitCfg` of a data commitment (not a mask). `tree_domain` must be
    /// `base_tree_domain(cfg.oracle)` or `reg_td(cfg.oracle, rv)`.
    pub fn new(shape: Shape, cfg: CommitCfg, tree_domain: u32, p: &Params) -> Result<Layout, RsError> {
        if !cfg.salted {
            return Err(RsError::Refused("rowstream: salted leaves only".into()));
        }
        if cfg.cell_coords() != 1 {
            return Err(RsError::Refused("rowstream: no E-cell mask".into()));
        }
        if shape.log_m < 3 || shape.log_m > 8 {
            return Err(RsError::Refused("rowstream: 8 to 256 rows".into()));
        }
        // The label rules of the CPU commit (`commit_cells_in`): a bad pair never reaches a leaf.
        check_base_domain_id(cfg.oracle).map_err(|_| RsError::Refused("rowstream: oracle id out of range".into()))?;
        let layer_ok = if is_end_oracle(cfg.oracle) || is_reg_oracle(cfg.oracle) { cfg.layer == END_LAYER } else { cfg.layer <= MAX_LAYER };
        if !layer_ok {
            return Err(RsError::Refused("rowstream: layer field".into()));
        }
        if !domain_allowed(cfg.oracle, tree_domain) {
            return Err(RsError::Refused("rowstream: leaf domain is not the base domain or reg_td(oracle, rv)".into()));
        }
        Ok(Layout {
            log_n: shape.log_n,
            log_m: shape.log_m,
            loge: p.rate0(),
            layer: cfg.layer,
            oracle: cfg.oracle,
            tree_domain,
            pad_coeffs: cfg.pad_coeffs() as u64,
            cfg,
        })
    }
    /// [`Layout::new`] under the registered leaf domain `reg_td(cfg.oracle, rv)`.
    pub fn registered(shape: Shape, cfg: CommitCfg, rv: u8, p: &Params) -> Result<Layout, RsError> {
        Self::new(shape, cfg, reg_td(cfg.oracle, rv), p)
    }
    /// The invariants again, at the FFI boundary: the pad slot is the cfg value and the domain is
    /// allowed. Only a forged copy ([`Layout::forged_for_test`]) can fail it.
    fn check(&self) -> Result<(), RsError> {
        if self.pad_coeffs != self.cfg.pad_coeffs() as u64 {
            return Err(RsError::Refused("rowstream: pad slot differs from the cfg value".into()));
        }
        if !domain_allowed(self.oracle, self.tree_domain) {
            return Err(RsError::Refused("rowstream: leaf domain is not the base domain or reg_td(oracle, rv)".into()));
        }
        if self.layer != self.cfg.layer || self.oracle != self.cfg.oracle {
            return Err(RsError::Refused("rowstream: layer or oracle differs from the cfg".into()));
        }
        Ok(())
    }
    /// Control only: a copy with the pad slot and leaf domain replaced, to show that the library
    /// refuses a state `new` cannot build.
    #[cfg(feature = "c2p_test_seed")]
    pub fn forged_for_test(mut self, pad_coeffs: u64, tree_domain: u32, oracle: u32) -> Layout {
        self.pad_coeffs = pad_coeffs;
        self.tree_domain = tree_domain;
        self.oracle = oracle;
        self
    }
    pub fn log_n(&self) -> u32 {
        self.log_n
    }
    pub fn log_m(&self) -> u32 {
        self.log_m
    }
    pub fn loge(&self) -> u32 {
        self.loge
    }
    pub fn layer(&self) -> u32 {
        self.layer
    }
    pub fn oracle(&self) -> u32 {
        self.oracle
    }
    pub fn tree_domain(&self) -> u32 {
        self.tree_domain
    }
    pub fn pad_coeffs(&self) -> u64 {
        self.pad_coeffs
    }
    pub fn ell(&self) -> u32 {
        self.log_n - self.log_m
    }
    pub fn m(&self) -> usize {
        1 << self.log_m
    }
}

/// Where the data cells come from. The pointers are device memory the caller
/// owns; they are read only and must outlive every call that takes the source.
pub struct Source<'a> {
    w: *const i32,
    cells: *const u64,
    runs: &'a [Run],
    fill: Option<FillFn>,
    fill_ctx: *mut c_void,
    mutant: u32,
}

impl<'a> Source<'a> {
    /// # Safety
    /// `w` points to device `i32` memory that covers every run of kind 0
    /// (`w_off + ncols 2^log_m` entries), valid for the whole call.
    pub unsafe fn weights(w: *const i32, runs: &'a [Run]) -> Source<'a> {
        Source { w, cells: std::ptr::null(), runs, fill: None, fill_ctx: std::ptr::null_mut(), mutant: 0 }
    }
    /// # Safety
    /// `cells` points to device `u64` memory in cell order that covers every
    /// run of kind 1, canonical, valid for the whole call.
    pub unsafe fn cells(cells: *const u64, runs: &'a [Run]) -> Source<'a> {
        Source { w: std::ptr::null(), cells, runs, fill: None, fill_ctx: std::ptr::null_mut(), mutant: 0 }
    }
    /// A run table that mixes both kinds.
    ///
    /// # Safety
    /// Both pointers as in [`Source::weights`] and [`Source::cells`].
    pub unsafe fn both(w: *const i32, cells: *const u64, runs: &'a [Run]) -> Source<'a> {
        Source { w, cells, runs, fill: None, fill_ctx: std::ptr::null_mut(), mutant: 0 }
    }
    /// A device row-group callback filling `rows8` (`8 x 2^ell` u64 on device)
    /// for group `g` before `rowstream.cu` writes the H1 pad slot.
    ///
    /// # Safety
    /// `fill_ctx` must remain valid for every call using this `Source`, and
    /// `fill` must write only into `[0, 8 * (1 << ell))` of `rows8` strictly
    /// below the H1 pad slot.
    pub unsafe fn callback(fill: FillFn, fill_ctx: *mut c_void) -> Source<'a> {
        Source { w: std::ptr::null(), cells: std::ptr::null(), runs: &[], fill: Some(fill), fill_ctx, mutant: 0 }
    }
    /// Control only: the leaf state machine with 1 planted fault (bit 0:
    /// no chunk end, 1: chunk counter, 2: no chunk merge). A proof build
    /// ignores the field in the library.
    #[cfg(feature = "c2p_test_seed")]
    pub fn with_mutant_for_test(mut self, m: u32) -> Self {
        self.mutant = m;
        self
    }
}

fn args_c(seed: &RsSeed, l: &Layout, s: &Source<'_>) -> ArgsC {
    ArgsC {
        log_n: l.log_n,
        log_m: l.log_m,
        loge: l.loge,
        layer: l.layer,
        oracle: l.oracle,
        tree_domain: l.tree_domain,
        pad_coeffs: l.pad_coeffs,
        seed: seed.dev_ptr(),
        runs: s.runs.as_ptr(),
        nruns: s.runs.len() as u32,
        mutant: s.mutant,
        w: s.w,
        cells: s.cells,
        fill: s.fill,
        fill_ctx: s.fill_ctx,
    }
}

/// Device bytes used around 1 commit (`cudaMemGetInfo`: used = total - free).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitStats {
    /// Used before the call (the inputs and everything else on the device).
    pub base: u64,
    /// Peak used inside the call.
    pub peak: u64,
    /// The leaf state buffer (27 or 19 words per leaf of 1 coset block).
    pub state_bytes: u64,
    /// Row groups run (`E 2^log_m / 8`).
    pub groups: u64,
}

impl CommitStats {
    /// The call's own device bytes (peak minus base).
    pub fn own_bytes(&self) -> u64 {
        self.peak.saturating_sub(self.base)
    }
}

/// 1 opened leaf: the proof wire form (`LeafOpen<u64>` of the CPU reference).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafRec {
    pub index: u64,
    pub salt: [u8; 32],
    pub body: Vec<u64>,
    /// `depth` siblings, bottom-up.
    pub path: Vec<[u8; 32]>,
}

#[derive(Clone, Debug)]
pub struct Opened {
    pub recs: Vec<LeafRec>,
    /// Every recomputed tile root equals the stored level. Always `true`: an open that fails the
    /// self-check returns [`RsError::SelfCheck`] and no records.
    pub tiles_ok: bool,
}

/// 1 base commitment: the stored tree levels (public) and the root.
pub struct RowStream<'s> {
    h: *mut c_void,
    root: [u8; 32],
    layout: Layout,
    stats: CommitStats,
    lp: u32,
    dep: u32,
    /// The seed of the commit: every opening of this tree uses it, never a caller's (P1-1).
    seed: &'s RsSeed,
}

impl<'s> RowStream<'s> {
    pub fn commit(seed: &'s RsSeed, layout: Layout, src: &Source<'_>) -> Result<RowStream<'s>, RsError> {
        if seed.model && layout.oracle() != ORACLE_MODEL {
            return Err(RsError::Refused("rowstream: model seed k_R is restricted to oracle 5".into()));
        }
        layout.check()?;
        let a = args_c(seed, &layout, src);
        let mut root = [0u8; 32];
        let mut peak = [0u64; 3];
        let mut h = std::ptr::null_mut();
        rc(unsafe { zkml_rs_commit(&a, root.as_mut_ptr(), peak.as_mut_ptr(), &mut h) })?;
        let (mut lp, mut dep, mut groups) = (0u32, 0u32, 0u64);
        unsafe { zkml_rs_info(h, &mut lp, &mut dep, &mut groups) };
        let stats = CommitStats { base: peak[0], peak: peak[1], state_bytes: peak[2], groups };
        Ok(RowStream { h, root, layout, stats, lp, dep, seed })
    }

    pub fn root(&self) -> [u8; 32] {
        self.root
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn stats(&self) -> CommitStats {
        self.stats
    }
    /// Tree depth: `ell + loge`.
    pub fn depth(&self) -> u32 {
        self.dep
    }

    pub fn stored_from(&self) -> u32 {
        self.lp
    }

    /// Stored level `l` (digests, left to right).
    pub fn level(&self, l: u32) -> Result<Vec<[u8; 32]>, RsError> {
        let mut n = 0u64;
        rc(unsafe { zkml_rs_level_len(self.h, l, &mut n) })?;
        let mut w = vec![0u32; 8 * n as usize];
        rc(unsafe { zkml_rs_level_read(self.h, l, w.as_mut_ptr()) })?;
        Ok(w.chunks_exact(8)
            .map(|c| {
                let mut d = [0u8; 32];
                for (i, x) in c.iter().enumerate() {
                    d[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
                }
                d
            })
            .collect())
    }

    /// Open the leaves `leaves` (ascending, distinct, `< 2^depth`): the rows
    /// are made again from `src`, which must be the commit source (same
    /// cells). The seed is the commit seed, held by the tree. Records are
    /// proof wire bytes. Fail closed: if a recomputed tile root differs from
    /// the stored level the host record buffer is zeroed and
    /// [`RsError::SelfCheck`] is returned (the replacing guard of the trunk
    /// `TailRun::base` throw "opening self-check").
    pub fn open(&self, src: &Source<'_>, leaves: &[u64]) -> Result<Opened, RsError> {
        self.open_under(self.seed, src, leaves)
    }

    /// Control only: [`RowStream::open`] under another seed. The library must see the mismatch.
    #[cfg(feature = "c2p_test_seed")]
    pub fn open_under_for_test(&self, seed: &RsSeed, src: &Source<'_>, leaves: &[u64]) -> Result<Opened, RsError> {
        self.open_under(seed, src, leaves)
    }

    /// Open the leaves `leaves` (ascending, distinct, `< 2^depth`) and return
    /// packed C2' wire records `(salt_32 || body_8M || path_32*dep) * len`.
    /// On any error or tile-root self-check failure, the host buffer is
    /// zero-scrubbed before returning.
    pub fn open_raw(&self, src: &Source<'_>, leaves: &[u64]) -> Result<Vec<u8>, RsError> {
        self.open_raw_under(self.seed, src, leaves)
    }

    fn open_raw_under(&self, seed: &RsSeed, src: &Source<'_>, leaves: &[u64]) -> Result<Vec<u8>, RsError> {
        if seed.model && self.layout.oracle() != ORACLE_MODEL {
            return Err(RsError::Refused("rowstream: model seed k_R is restricted to oracle 5".into()));
        }
        self.layout.check()?;
        let a = args_c(seed, &self.layout, src);
        let m = self.layout.m();
        let rb = 32 + 8 * m + 32 * self.dep as usize;
        let mut buf = vec![0u8; leaves.len() * rb];
        let (mut got_rb, mut ok) = (0u64, 0u32);
        let call = rc(unsafe {
            zkml_rs_open(
                self.h,
                &a,
                leaves.as_ptr(),
                leaves.len() as u64,
                buf.as_mut_ptr(),
                buf.len() as u64,
                &mut got_rb,
                &mut ok,
            )
        });
        if let Err(e) = call {
            zero_bytes(&mut buf);
            return Err(e);
        }
        if got_rb as usize != rb {
            zero_bytes(&mut buf);
            return Err(RsError::Device("record size differs".into()));
        }
        if ok != 1 {
            zero_bytes(&mut buf);
            return Err(RsError::SelfCheck);
        }
        Ok(buf)
    }

    fn open_under(&self, seed: &RsSeed, src: &Source<'_>, leaves: &[u64]) -> Result<Opened, RsError> {
        let m = self.layout.m();
        let rb = 32 + 8 * m + 32 * self.dep as usize;
        let mut buf = self.open_raw_under(seed, src, leaves)?;
        let recs = buf
            .chunks_exact(rb)
            .zip(leaves)
            .map(|(r, &q)| {
                let mut salt = [0u8; 32];
                salt.copy_from_slice(&r[..32]);
                let body = r[32..32 + 8 * m]
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let path = r[32 + 8 * m..]
                    .chunks_exact(32)
                    .map(|c| {
                        let mut d = [0u8; 32];
                        d.copy_from_slice(c);
                        d
                    })
                    .collect();
                LeafRec { index: q, salt, body, path }
            })
            .collect();
        zero_bytes(&mut buf);
        Ok(Opened { recs, tiles_ok: true })
    }
}

/// Volatile zero of a host record buffer (the records hold Secret codeword and pad values).
fn zero_bytes(b: &mut [u8]) {
    zkml_reduction::wipe::scrub_bytes(b);
}

impl Drop for RowStream<'_> {
    fn drop(&mut self) {
        unsafe { zkml_rs_free(self.h) };
    }
}

/// The query leaves of commitment `x` in a joint opening: `q0 >> stretch`,
/// ascending and distinct (the `pcs::open` rule).
pub fn joint_leaf_set(q0: &[u64], stretch: u32) -> Vec<u64> {
    let mut v: Vec<u64> = q0.iter().map(|q| q >> stretch).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The base-leaf part of the `Q = 1` joint opening over 4 commitments
/// (R_R, R_A, R_H, R_Z): for each, the records at `q0 >> stretch[x]`. Every tree opens under its
/// own commit seed. The caller keeps the transcript: it draws `q0` after the tail commits.
pub fn open_joint_base(
    coms: &[&RowStream<'_>],
    srcs: &[&Source<'_>],
    q0: &[u64],
    stretch: &[u32],
) -> Result<Vec<Opened>, RsError> {
    if coms.len() != srcs.len() || coms.len() != stretch.len() {
        return Err(RsError::Refused("joint open: commitments, sources, stretches differ".into()));
    }
    coms.iter()
        .zip(srcs)
        .zip(stretch)
        .map(|((c, s), &st)| c.open(s, &joint_leaf_set(q0, st)))
        .collect()
}

/// Pad cells `[start, start + dst.len())` generated directly into a `Class::Secret`
/// device buffer (single pad source: the same kernel fills the H1 pad slot of every
/// `RowStream::commit`). Model seeds (`RsSeed::from_model_key`) are restricted to
/// `ORACLE_MODEL`.
#[cfg(feature = "field_k3")]
pub fn pad_linear_dev(
    seed: &RsSeed,
    layer: u32,
    oracle: u32,
    start: u64,
    dst: &mut crate::gpu_wrange::SecretDevBuf<u64>,
) -> Result<(), RsError> {
    if seed.model && oracle != ORACLE_MODEL {
        return Err(RsError::Refused("rowstream: model seed k_R is restricted to oracle 5".into()));
    }
    rc(unsafe {
        zkml_rs_pad_linear(
            seed.dev_ptr(),
            layer,
            oracle,
            start,
            dst.len() as u64,
            dst.mut_ptr(),
            std::ptr::null_mut(),
        )
    })
}

/// Fill group `g` (`[8][2^ell]`) directly into a `Class::Secret` device buffer using
/// the exact same generator + H1 pad slot as [`RowStream::commit`].
#[cfg(feature = "field_k3")]
pub fn fill_group_dev(
    seed: &RsSeed,
    l: &Layout,
    src: &Source<'_>,
    g: u32,
    rows8: &mut crate::gpu_wrange::SecretDevBuf<u64>,
) -> Result<(), RsError> {
    if seed.model && l.oracle() != ORACLE_MODEL {
        return Err(RsError::Refused("rowstream: model seed k_R is restricted to oracle 5".into()));
    }
    l.check()?;
    let need = 8usize << l.ell();
    if rows8.len() < need {
        return Err(RsError::Refused(format!("fill_group_dev: rows8 has {} words, need {need}", rows8.len())));
    }
    let a = args_c(seed, l, src);
    rc(unsafe { zkml_rs_fill_group(&a, g, rows8.mut_ptr()) })
}

/// Pad cells `[start, start + n)` as the library makes them (device buffer
/// `dst` of `n` u64). The same kernel fills the pad slot of every commit. The pads are Secret:
/// this entry exists in a test build only (P2-11).
///
/// # Safety
/// `dst` is device memory of `n` u64.
#[cfg(feature = "c2p_test_seed")]
pub unsafe fn pad_linear(seed: &RsSeed, layer: u32, oracle: u32, start: u64, n: u64, dst: *mut u64) -> Result<(), RsError> {
    if seed.model && oracle != ORACLE_MODEL {
        return Err(RsError::Refused("rowstream: model seed k_R is restricted to oracle 5".into()));
    }
    rc(unsafe { zkml_rs_pad_linear(seed.dev_ptr(), layer, oracle, start, n, dst, std::ptr::null_mut()) })
}

/// Rows of group `g` as the library fills them for a commit, `[8][N]`
/// (zeros, runs, pad slot).
///
/// # Safety
/// `rows8` is device memory of `8 2^ell` u64. Test builds only: it writes Secret rows to a raw pointer.
#[cfg(feature = "c2p_test_seed")]
pub unsafe fn fill_group(seed: &RsSeed, l: &Layout, src: &Source<'_>, g: u32, rows8: *mut u64) -> Result<(), RsError> {
    if seed.model && l.oracle() != ORACLE_MODEL {
        return Err(RsError::Refused("rowstream: model seed k_R is restricted to oracle 5".into()));
    }
    let a = args_c(seed, l, src);
    rc(unsafe { zkml_rs_fill_group(&a, g, rows8) })
}

/// D2H probe: `(public calls, public bytes, Secret calls)` of the library.
/// A Secret call has no call site: the count stays 0 in a build of record.
pub fn d2h_counts() -> (u64, u64, u64) {
    let mut v = [0u64; 3];
    unsafe { zkml_rs_d2h_counts(v.as_mut_ptr()) };
    (v[0], v[1], v[2])
}

/// `(buffers checked, buffers not zero at free, failed scrubs)`; counts only
/// while [`test_switches`] has the audit on.
pub fn scrub_stats() -> (u64, u64, u64) {
    let mut v = [0u64; 3];
    unsafe { zkml_rs_scrub_stats(v.as_mut_ptr()) };
    (v[0], v[1], v[2])
}

/// Control only: the scrub audit, a skipped scrub (canary) and a planted
/// Secret D2H copy (leak control of the probe). Resets the scrub counters.
#[cfg(feature = "c2p_test_seed")]
pub fn test_switches(audit: bool, skip_scrub: bool, plant_leak: bool) {
    unsafe { zkml_rs_test_switches(audit as i32, skip_scrub as i32, plant_leak as i32) };
}

/// Test device buffer (upload helper of the byte gates; scrubbed at drop).
#[cfg(feature = "c2p_test_seed")]
pub struct TestDev {
    pub ptr: *mut c_void,
    pub bytes: u64,
}

#[cfg(feature = "c2p_test_seed")]
impl TestDev {
    pub fn from_slice<T: Copy>(v: &[T]) -> Result<TestDev, RsError> {
        let bytes = std::mem::size_of_val(v) as u64;
        let mut d = std::ptr::null_mut();
        rc(unsafe { zkml_rs_test_upload(v.as_ptr() as *const c_void, bytes, &mut d) })?;
        Ok(TestDev { ptr: d, bytes })
    }
    pub fn alloc(bytes: u64) -> Result<TestDev, RsError> {
        let mut d = std::ptr::null_mut();
        rc(unsafe { zkml_rs_test_alloc(bytes, &mut d) })?;
        Ok(TestDev { ptr: d, bytes })
    }
    pub fn download<T: Copy + Default>(&self, n: usize) -> Result<Vec<T>, RsError> {
        let mut v = vec![T::default(); n];
        rc(unsafe { zkml_rs_test_download(self.ptr, (n * std::mem::size_of::<T>()) as u64, v.as_mut_ptr() as *mut c_void) })?;
        Ok(v)
    }
    pub fn as_u64(&self) -> *mut u64 {
        self.ptr as *mut u64
    }
    pub fn as_i32(&self) -> *const i32 {
        self.ptr as *const i32
    }
    /// Dense cells `w * mult` from an i32 buffer of `n` entries.
    pub fn expand_cells(w: &TestDev, n: u64, mult: u64) -> Result<TestDev, RsError> {
        let out = TestDev::alloc(8 * n)?;
        rc(unsafe { zkml_rs_test_expand_cells(w.as_i32(), n, mult, out.as_u64()) })?;
        Ok(out)
    }
}

#[cfg(feature = "c2p_test_seed")]
impl Drop for TestDev {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { zkml_rs_test_free(self.ptr, self.bytes) };
        }
    }
}
