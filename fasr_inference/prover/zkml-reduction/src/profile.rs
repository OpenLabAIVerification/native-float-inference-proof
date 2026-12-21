use std::collections::HashMap;
use std::sync::atomic::{AtomicI8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// -1 = not yet read from env, 0 = off, 1 = on.
static ENABLED: AtomicI8 = AtomicI8::new(-1);

fn registry() -> &'static Mutex<HashMap<&'static str, (Duration, u64)>> {
    static REG: OnceLock<Mutex<HashMap<&'static str, (Duration, u64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

#[allow(clippy::type_complexity)]
fn hist_registry() -> &'static Mutex<HashMap<(&'static str, u64), (u64, u128)>> {
    static REG: OnceLock<Mutex<HashMap<(&'static str, u64), (u64, u128)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn hist(label: &'static str, bucket: u64, work: u128) {
    if !enabled() {
        return;
    }
    let mut reg = hist_registry().lock().unwrap();
    let entry = reg.entry((label, bucket)).or_insert((0, 0));
    entry.0 += 1;
    entry.1 += work;
}

pub fn hist_snapshot() -> Vec<(&'static str, u64, u64, u128)> {
    let reg = hist_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|((l, b), (n, w))| (*l, *b, *n, *w)).collect();
    rows.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));
    rows
}

/// Print the histogram, grouped by label, buckets ascending. `work` is the
/// summed weight (interpret per-label: for casts it is Σ 2^n_vars elements).
pub fn print_hist(title: &str) {
    let reg = hist_registry().lock().unwrap();
    if reg.is_empty() {
        return;
    }
    let mut rows: Vec<_> = reg.iter().map(|((l, b), (n, w))| (*l, *b, *n, *w)).collect();
    rows.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));
    println!("--- histogram: {title} ---");
    let mut label_calls = 0u64;
    let mut label_work = 0u128;
    let mut cur = "";
    for (l, bkt, n, w) in &rows {
        if *l != cur {
            if !cur.is_empty() {
                println!("  {cur} TOTAL: {label_calls} calls, {label_work} work-units");
            }
            cur = l;
            label_calls = 0;
            label_work = 0;
        }
        label_calls += n;
        label_work += w;
        println!("  {l:<28} bucket={bkt:<4} {n:>6} calls  {w:>14} work-units");
    }
    if !cur.is_empty() {
        println!("  {cur} TOTAL: {label_calls} calls, {label_work} work-units");
    }
}

pub fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        -1 => {
            let on = crate::runtime::flag("ZKML_PROFILE");
            ENABLED.store(on as i8, Ordering::Relaxed);
            on
        }
        v => v == 1,
    }
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on as i8, Ordering::Relaxed);
}

// Range hooks: only the prover installs them (`ZKML_NVTX`); they touch no byte.

/// Push, pop and mark callbacks for an external tracer (NVTX).
#[derive(Clone, Copy)]
pub struct RangeHooks {
    pub push: fn(&str),
    pub pop: fn(),
    pub mark: fn(&str),
}

static RANGE_HOOKS: OnceLock<RangeHooks> = OnceLock::new();

/// Install the hooks once per process. `false` if hooks were already set.
pub fn set_range_hooks(h: RangeHooks) -> bool {
    RANGE_HOOKS.set(h).is_ok()
}

/// True when range hooks are installed.
pub fn range_hooks_on() -> bool {
    RANGE_HOOKS.get().is_some()
}

/// Guard of one hook range; pops on drop. Inert when no hook is set.
pub struct Ranged(Option<fn()>);

/// Open a hook range named `name` (every [`scope`], [`timed`] and [`region`]
/// opens one under its own key).
#[inline]
pub fn ranged(name: &str) -> Ranged {
    match RANGE_HOOKS.get() {
        Some(h) => {
            (h.push)(name);
            Ranged(Some(h.pop))
        }
        None => Ranged(None),
    }
}

impl Drop for Ranged {
    fn drop(&mut self) {
        if let Some(pop) = self.0 {
            pop();
        }
    }
}

/// A point event on the hook timeline. No-op without hooks.
#[inline]
pub fn range_mark(name: &str) {
    if let Some(h) = RANGE_HOOKS.get() {
        (h.mark)(name);
    }
}

pub fn timed<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    let _r = ranged(stage);
    if !enabled() {
        return f();
    }
    let leaf = is_leaf_key(stage);
    if leaf {
        leaf_enter();
    }
    let start = Instant::now();
    let out = f();
    let dt = start.elapsed();
    if leaf {
        leaf_exit();
    }
    let mut reg = registry().lock().unwrap();
    let entry = reg.entry(stage).or_insert((Duration::ZERO, 0));
    entry.0 += dt;
    entry.1 += 1;
    out
}

pub fn record(stage: &'static str, dt: Duration) {
    if !enabled() {
        return;
    }
    let mut reg = registry().lock().unwrap();
    let entry = reg.entry(stage).or_insert((Duration::ZERO, 0));
    entry.0 += dt;
    entry.1 += 1;
}

pub struct Scope {
    stage: &'static str,

    start: Option<Instant>,
    /// Decided ONCE, at construction. `enabled()` is process-global and a test
    /// may flip it mid-scope; a guard whose `Drop` disagreed with its `new`
    /// would unbalance [`leaf_enter`]/[`leaf_exit`] and corrupt every region
    /// attribution after it.
    leaf: bool,
    /// Hook range; a field, so it pops after `Drop::drop` records.
    _range: Ranged,
}
pub fn scope(stage: &'static str) -> Scope {
    let _range = ranged(stage);
    if !enabled() {
        return Scope { stage, start: None, leaf: false, _range };
    }
    let leaf = is_leaf_key(stage);
    if leaf {
        leaf_enter();
    }
    Scope { stage, start: Some(Instant::now()), leaf, _range }
}
impl Drop for Scope {
    fn drop(&mut self) {
        let Some(start) = self.start else {

            return;
        };
        let dt = start.elapsed();
        if self.leaf {
            leaf_exit();
        }
        record(self.stage, dt);
    }
}

/// EVERY leaf-key prefix in the tree, i.e. the union of
/// [`RESIDENT_LEAF_PREFIXES`] and [`TRAIN_LEAF_PREFIXES`].
///
/// The leaf-depth counter must agree with whichever set a caller later sums, so
/// it is keyed off the union rather than off one of them. The two sets differ
/// only by families the resident-inference path never records, so on either path
/// the union and the path's own set select the same keys.
pub const ALL_LEAF_PREFIXES: &[&str] = &[
    "res.", "hst.", "open.", "cast.", "arg.", "mm_virtual.", "commit.", "vfy.", "fs.",
];

/// Is `k` a LEAF key (as opposed to a PARENT that brackets other keyed scopes)?
#[inline]
pub fn is_leaf_key(k: &str) -> bool {
    ALL_LEAF_PREFIXES.iter().any(|p| k.starts_with(p))
}

struct RegionState {
    /// Innermost-last. Empty ⇒ this thread does not account.
    stack: Vec<&'static str>,
    /// How many keyed LEAF scopes are open on this thread.
    depth: u32,
    /// Start of the current uninterrupted (region, keyed?) span.
    mark: Instant,
    /// `(region, residue_secs, keyed_secs)`, merged to the global registry when
    /// the outermost region pops.
    acc: Vec<(&'static str, f64, f64)>,
}

thread_local! {
    static RS: std::cell::RefCell<RegionState> = std::cell::RefCell::new(RegionState {
        stack: Vec::new(),
        depth: 0,
        mark: Instant::now(),
        acc: Vec::new(),
    });
}

#[allow(clippy::type_complexity)]
fn region_registry() -> &'static Mutex<HashMap<&'static str, (f64, f64)>> {
    static REG: OnceLock<Mutex<HashMap<&'static str, (f64, f64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Close the current span and open a new one. Called at EVERY transition, so
/// each span is entirely inside one region at one keyed-ness.
fn region_flush(st: &mut RegionState) {
    if let Some(&r) = st.stack.last() {
        let dt = st.mark.elapsed().as_secs_f64();
        let keyed = st.depth > 0;
        match st.acc.iter_mut().find(|e| e.0 == r) {
            Some(e) => {
                if keyed {
                    e.2 += dt
                } else {
                    e.1 += dt
                }
            }
            None => st.acc.push(if keyed { (r, 0.0, dt) } else { (r, dt, 0.0) }),
        }
    }
    st.mark = Instant::now();
}

fn leaf_enter() {
    RS.with(|c| {
        let mut st = c.borrow_mut();
        region_flush(&mut st);
        st.depth += 1;
    });
}

fn leaf_exit() {
    RS.with(|c| {
        let mut st = c.borrow_mut();
        region_flush(&mut st);
        st.depth = st.depth.saturating_sub(1);
    });
}

/// Keyed-leaf nesting depth on THIS thread. `0` means the next nanosecond lands
/// in the unkeyed residue.
pub fn leaf_depth() -> u32 {
    RS.with(|c| c.borrow().depth)
}

/// RAII region marker. See the module section above.
pub struct Region {
    active: bool,
    _range: Ranged,
}

pub fn region(name: &'static str) -> Region {
    let _range = ranged(name);
    if !enabled() {
        return Region { active: false, _range };
    }
    RS.with(|c| {
        let mut st = c.borrow_mut();
        region_flush(&mut st);
        st.stack.push(name);
        st.mark = Instant::now();
    });
    Region { active: true, _range }
}

impl Drop for Region {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        RS.with(|c| {
            let mut st = c.borrow_mut();
            region_flush(&mut st);
            st.stack.pop();
            st.mark = Instant::now();
            if st.stack.is_empty() {
                let mut reg = region_registry().lock().unwrap();
                for (r, u, k) in st.acc.drain(..) {
                    let e = reg.entry(r).or_insert((0.0, 0.0));
                    e.0 += u;
                    e.1 += k;
                }
            }
        });
    }
}

/// `(region, residue_secs, keyed_secs)`, residue descending.
///
/// `residue_secs` sums to the UNKEYED RESIDUE of whatever the regions covered ,
/// it is the same quantity [`residue`] reports, only attributed.
pub fn region_report() -> Vec<(&'static str, f64, f64)> {
    let reg = region_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|(k, (u, kk))| (*k, *u, *kk)).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    rows
}

/// Print [`region_report`] under a phase's apportionment.
pub fn print_region_report(title: &str) {
    let rows = region_report();
    if rows.is_empty() {
        return;
    }
    let tot_u: f64 = rows.iter().map(|r| r.1).sum();
    println!("--- WHERE THE UNKEYED RESIDUE IS: {title} ---");
    println!("  {:<26} {:>12} {:>12}", "region", "RESIDUE s", "keyed s");
    for (r, u, k) in &rows {
        println!("  {r:<26} {u:>12.3} {k:>12.3}");
    }
    println!("  {:<26} {tot_u:>12.3}", "TOTAL residue attributed");
    println!("--- end residue attribution ---");
}

// ---------------------------------------------------------------------------
// THE FIAT–SHAMIR TRANSCRIPT AS A KEYED LEAF
// ---------------------------------------------------------------------------

/// A transcript operation's leaf key, chosen by whether another keyed leaf is
/// already on the stack.
///
/// # Why two keys and not one
///
/// The transcript is called from BOTH sides of the leaf boundary: `cast.absorb`
/// and `arg.cast_absorb` are keyed leaves that exist to bracket an absorb, while
/// a sum-check round's challenge is drawn from bare, unkeyed prover code. Giving
/// both the same key would DOUBLE-COUNT the first kind: the absorb's seconds
/// would appear once inside `cast.absorb` and again in `fs.absorb`, and
/// `leaf_sum` would report a keyed share it had not earned. That is the exact
/// failure [`leaf_sum`]'s non-nesting contract forbids.
///
/// So a nested transcript op is keyed `nfs.*`, which no leaf-prefix set
/// contains: it shows up in [`print_report`] for information and is summed
/// nowhere. Only the top-level ones: the ones that are genuinely part of the
/// residue: get an `fs.*` key and move from "unexplained" to "host-only".
#[derive(Clone, Copy)]
pub enum FsOp {
    /// A scalar / small `absorb_bytes`.
    Absorb,
    /// A bulk `absorb_records` (the reveal primitive).
    Bulk,
    /// `challenge_field_element`: one Sha256 clone+finalize+fold.
    Challenge,
}

/// Open a transcript scope. See [`FsOp`].
pub fn fs_scope(op: FsOp) -> Scope {
    if !enabled() {
        let name = match op {
            FsOp::Absorb => "fs.absorb",
            FsOp::Bulk => "fs.absorb_bulk",
            FsOp::Challenge => "fs.challenge",
        };
        return Scope { stage: "fs.off", start: None, leaf: false, _range: ranged(name) };
    }
    let nested = leaf_depth() > 0;
    let key = match (op, nested) {
        (FsOp::Absorb, false) => "fs.absorb",
        (FsOp::Absorb, true) => "nfs.absorb",
        (FsOp::Bulk, false) => "fs.absorb_bulk",
        (FsOp::Bulk, true) => "nfs.absorb_bulk",
        (FsOp::Challenge, false) => "fs.challenge",
        (FsOp::Challenge, true) => "nfs.challenge",
    };
    scope(key)
}

fn cpu_registry() -> &'static Mutex<HashMap<&'static str, (f64, u64)>> {
    static REG: OnceLock<Mutex<HashMap<&'static str, (f64, u64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn process_cpu_secs() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // Fields 14/15 (1-based) are utime/stime, but comm (field 2) may contain
    // spaces inside parentheses: split after the last ')'.
    let rest = &stat[stat.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let utime: u64 = f.get(11)?.parse().ok()?;
    let stime: u64 = f.get(12)?.parse().ok()?;
    Some((utime + stime) as f64 / 100.0)
}

/// [`timed`] plus the stage's process-CPU delta (core-seconds). Only valid at
/// SEQUENTIAL composition points; nested use is fine (shares are then nested).
pub fn timed_cpu<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return timed(stage, f);
    }
    let c0 = process_cpu_secs();
    let out = timed(stage, f);
    if let (Some(a), Some(b)) = (c0, process_cpu_secs()) {
        let mut reg = cpu_registry().lock().unwrap();
        let e = reg.entry(stage).or_insert((0.0, 0));
        e.0 += b - a;
        e.1 += 1;
    }
    out
}

pub struct CpuScope {
    stage: &'static str,

    start: Option<Instant>,
    cpu0: Option<f64>,
    leaf: bool,
    _range: Ranged,
}

/// Direct per-bucket core-second accounting. See [`CpuScope`].
pub fn scope_cpu(stage: &'static str) -> CpuScope {
    let _range = ranged(stage);
    if !enabled() {
        return CpuScope { stage, start: None, cpu0: None, leaf: false, _range };
    }
    let leaf = is_leaf_key(stage);
    if leaf {
        leaf_enter();
    }
    CpuScope { stage, start: Some(Instant::now()), cpu0: process_cpu_secs(), leaf, _range }
}

impl Drop for CpuScope {
    fn drop(&mut self) {
        let Some(start) = self.start else {
            return;
        };
        let dt = start.elapsed();
        if self.leaf {
            leaf_exit();
        }
        if !enabled() {
            return;
        }
        record(self.stage, dt);
        if let (Some(a), Some(b)) = (self.cpu0, process_cpu_secs()) {
            let mut reg = cpu_registry().lock().unwrap();
            let e = reg.entry(self.stage).or_insert((0.0, 0));
            e.0 += b - a;
            e.1 += 1;
        }
    }
}

/// (stage, core-seconds, calls) for every `timed_cpu` stage, descending.
pub fn cpu_report() -> Vec<(&'static str, f64, u64)> {
    let reg = cpu_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|(k, (s, n))| (*k, *s, *n)).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    rows
}

static HASH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HASH_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn add_hash(ns: u64, bytes: u64) {
    HASH_NS.fetch_add(ns, Ordering::Relaxed);
    HASH_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// (seconds spent absorbing, bytes absorbed) since the last [`reset`].
pub fn hash_totals() -> (f64, u64) {
    (HASH_NS.load(Ordering::Relaxed) as f64 / 1e9, HASH_BYTES.load(Ordering::Relaxed))
}

static CLAIM_BATCH_WALKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Number of *claims* those walks fused (a fused site keeps this constant while
/// dropping `WALKS`, which is exactly the invariant "same proof, fewer calls").
static CLAIM_BATCH_CLAIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Record one claim-plumbing sum-check walk that fused `claims` eval-claims.
/// Called by the `prove_batch_*`/`verify_batch_*` primitives; also records the
/// caller's source location into the (profile-gated) site registry.
#[track_caller]
pub fn claim_batch_walk(claims: u64) {
    CLAIM_BATCH_WALKS.fetch_add(1, Ordering::Relaxed);
    CLAIM_BATCH_CLAIMS.fetch_add(claims, Ordering::Relaxed);
    TL_CLAIM_BATCH.with(|c| {
        let (w, k) = c.get();
        c.set((w + 1, k + claims));
    });
    if enabled() {
        let loc = std::panic::Location::caller();
        let mut reg = site_registry().lock().unwrap();
        let e = reg.entry((loc.file(), loc.line())).or_insert((0, 0));
        e.0 += 1;
        e.1 += claims;
    }
}

/// (walks, claims fused) since the last [`reset_claim_batch`].
pub fn claim_batch_totals() -> (u64, u64) {
    (CLAIM_BATCH_WALKS.load(Ordering::Relaxed), CLAIM_BATCH_CLAIMS.load(Ordering::Relaxed))
}

thread_local! {
    static TL_CLAIM_BATCH: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// (walks, claims fused) on THIS THREAD since the last
/// [`reset_claim_batch_thread`]. Harness-parallelism-proof; use this in gates.
pub fn claim_batch_totals_thread() -> (u64, u64) {
    TL_CLAIM_BATCH.with(|c| c.get())
}

/// Zero this thread's claim-plumbing counters.
pub fn reset_claim_batch_thread() {
    TL_CLAIM_BATCH.with(|c| c.set((0, 0)));
}

pub fn reset_claim_batch() {
    CLAIM_BATCH_WALKS.store(0, Ordering::Relaxed);
    CLAIM_BATCH_CLAIMS.store(0, Ordering::Relaxed);
    reset_claim_batch_thread();
    site_registry().lock().unwrap().clear();
}

#[allow(clippy::type_complexity)]
fn site_registry() -> &'static Mutex<HashMap<(&'static str, u32), (u64, u64)>> {
    static REG: OnceLock<Mutex<HashMap<(&'static str, u32), (u64, u64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn claim_batch_sites() -> Vec<(&'static str, u32, u64, u64)> {
    let reg = site_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|((f, l), (w, c))| (*f, *l, *w, *c)).collect();
    rows.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(b.0)).then(a.1.cmp(&b.1)));
    rows
}

/// Print the per-call-site claim-plumbing census.
pub fn print_claim_batch_sites(title: &str) {
    let rows = claim_batch_sites();
    let (walks, claims) = claim_batch_totals();
    println!("--- claim-plumbing call sites: {title} ---");
    println!("  TOTAL {walks} walks fusing {claims} claims");
    for (f, l, w, c) in rows {
        println!("  {w:>6} walks  {c:>7} claims   {f}:{l}");
    }
}

pub fn reset() {
    registry().lock().unwrap().clear();
    hist_registry().lock().unwrap().clear();
    cpu_registry().lock().unwrap().clear();
    region_registry().lock().unwrap().clear();
    HASH_NS.store(0, Ordering::Relaxed);
    HASH_BYTES.store(0, Ordering::Relaxed);
    reset_claim_batch();
}

/// (stage, total duration, calls), sorted by duration descending.
pub fn report() -> Vec<(&'static str, Duration, u64)> {
    let reg = registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|(k, (d, n))| (*k, *d, *n)).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    rows
}

pub fn print_report(label: &str, wall: Duration) {
    let rows = report();
    println!("--- profile: {label} (wall {:.1}s; nested stages overlap) ---", wall.as_secs_f64());
    for (stage, dur, calls) in rows {
        println!(
            "{:>7.2}s  {:>5.1}%  {:>6} calls  {}",
            dur.as_secs_f64(),
            100.0 * dur.as_secs_f64() / wall.as_secs_f64().max(1e-12),
            calls,
            stage
        );
    }
}

pub fn leaf_sum(leaf_prefixes: &[&str]) -> (Duration, u64) {
    let reg = registry().lock().unwrap();
    let mut total = Duration::ZERO;
    let mut calls = 0u64;
    for (k, (d, n)) in reg.iter() {
        if leaf_prefixes.iter().any(|p| k.starts_with(p)) {
            total += *d;
            calls += *n;
        }
    }
    (total, calls)
}

pub fn residue(wall: Duration, leaf_prefixes: &[&str]) -> (Duration, Duration, f64) {
    let (keyed, _) = leaf_sum(leaf_prefixes);
    let residue = wall.saturating_sub(keyed);
    let frac = residue.as_secs_f64() / wall.as_secs_f64().max(1e-12);
    (keyed, residue, frac)
}

/// Print the [`residue`] line under a profile table.
pub fn print_residue(wall: Duration, leaf_prefixes: &[&str]) {
    let (keyed, res, frac) = residue(wall, leaf_prefixes);
    let (_, calls) = leaf_sum(leaf_prefixes);
    println!(
        "  KEYED (leaves {:?}) {:.3}s = {:.1}% of wall over {} calls   |   UNKEYED RESIDUE {:.3}s = {:.1}%",
        leaf_prefixes,
        keyed.as_secs_f64(),
        100.0 * keyed.as_secs_f64() / wall.as_secs_f64().max(1e-12),
        calls,
        res.as_secs_f64(),
        100.0 * frac
    );
}

/// The resident prover's leaf-key prefixes (see [`leaf_sum`]).
pub const RESIDENT_LEAF_PREFIXES: &[&str] = &["res.", "hst."];

pub const TRAIN_LEAF_PREFIXES: &[&str] =
    &["res.", "hst.", "open.", "cast.", "arg.", "mm_virtual.", "commit.", "vfy.", "fs."];

pub fn peak_rss_bytes() -> Option<u64> {
    status_kib_field("VmHWM:")
}

pub fn rss_bytes() -> Option<u64> {
    status_kib_field("VmRSS:")
}

/// The ordered memory-mark log: `(label, VmRSS, VmHWM, seconds since
/// [`rss_t0`])` when each mark was taken. Only written when `ZKML_PROFILE=1`.
///
/// The timestamp is what lets [`print_rss_timeline`] say WHICH PHASE a sampled
/// high-water instant fell in: a mark closes a phase, so a sample at `t` belongs
/// to the first mark whose time is `>= t`.
static MEM_MARKS: Mutex<Vec<(&'static str, u64, u64, f32)>> = Mutex::new(Vec::new());

/// The ordered PHASE-mark log: a full [`report`] snapshot under each label.
/// Only written when `ZKML_PROFILE=1`.
#[allow(clippy::type_complexity)]
static PHASE_MARKS: Mutex<Vec<(&'static str, Vec<(&'static str, Duration, u64)>)>> =
    Mutex::new(Vec::new());

pub fn phase_mark(label: &'static str) {
    range_mark(label);
    if !enabled() {
        return;
    }
    let snap = report();
    PHASE_MARKS.lock().unwrap().push((label, snap));
}

pub fn print_phase_leaves(from: &str, to: &str, wall: f64) {
    let marks = PHASE_MARKS.lock().unwrap();
    let pick = |l: &str| marks.iter().find(|(m, _)| *m == l).map(|(_, s)| s);
    let (Some(a), Some(b)) = (pick(from), pick(to)) else {
        return;
    };
    let get = |s: &[(&'static str, Duration, u64)], k: &str| {
        s.iter().find(|r| r.0 == k).map(|r| (r.1, r.2)).unwrap_or((Duration::ZERO, 0))
    };
    let mut rows: Vec<(&'static str, f64, u64)> = b
        .iter()
        .map(|(k, d, n)| {
            let (d0, n0) = get(a, k);
            (*k, d.saturating_sub(d0).as_secs_f64(), n - n0)
        })
        .filter(|(_, s, n)| *s > 0.0 && *n > 0)
        .collect();
    rows.sort_by(|x, y| y.1.total_cmp(&x.1));
    println!("--- LEAF APPORTIONMENT of `{to}` (wall {wall:.3}s) ---");
    println!("  `L` = a leaf key (these partition the wall); an unmarked row NESTS inside one.");
    let mut leaf_sum = 0.0;
    for (k, s, n) in &rows {
        let is_leaf = is_leaf_key(k);
        if is_leaf {
            leaf_sum += s;
        }
        if 100.0 * s / wall.max(1e-12) < 0.05 {
            continue;
        }
        println!(
            "  {} {:>8.3}s  {:>5.1}%  {:>7} calls  {k}",
            if is_leaf { "L" } else { " " },
            s,
            100.0 * s / wall.max(1e-12),
            n
        );
    }
    println!(
        "  LEAF Σ {leaf_sum:.3}s = {:.1}% of the phase wall | UNKEYED RESIDUE {:.3}s = {:.1}%",
        100.0 * leaf_sum / wall.max(1e-12),
        (wall - leaf_sum).max(0.0),
        100.0 * (wall - leaf_sum).max(0.0) / wall.max(1e-12),
    );
}

pub fn mem_mark(label: &'static str) {

    if !enabled() && rss_interval_ms() == 0 {
        return;
    }
    let r = rss_bytes().unwrap_or(0);
    let h = peak_rss_bytes().unwrap_or(0);
    // A mark is also a timeline sample, so the sampled trace has an exact point
    // at every phase boundary however coarse `ZKML_RSS_MS` is.
    rss_sample();
    MEM_MARKS.lock().unwrap().push((label, r, h, rss_t0().elapsed().as_secs_f32()));
}

pub fn mem_marks() -> Vec<(&'static str, u64, u64, f32)> {
    MEM_MARKS.lock().unwrap().clone()
}

/// Print the mark log: live at each mark, and the peak rise since the previous
/// mark that was NOT handed on: i.e. the transient that interval allocated.
pub fn print_mem_marks() {
    let marks = mem_marks();
    if marks.is_empty() {
        return;
    }
    const GIB: f64 = 1073741824.0;
    println!(
        "[MEM] MARKS (live = VmRSS at the mark; transient = peak rise since the previous mark \
         that was NOT handed on)"
    );
    let (mut pl, mut ph) = (marks[0].1, marks[0].2);
    for (label, live, peak, _t) in &marks {
        let d_live = *live as i64 - pl as i64;
        let d_peak = *peak as i64 - ph as i64;
        println!(
            "  live {:>8.3} GiB ({:+8.3})   peak {:>8.3} GiB   transient {:>7.3} GiB   {label}",
            *live as f64 / GIB,
            d_live as f64 / GIB,
            *peak as f64 / GIB,
            (d_peak - d_live).max(0) as f64 / GIB,
        );
        pl = *live;
        ph = *peak;
    }
}

/// One `/proc/self/status` field reported in kB, in bytes. `None` off Linux or
/// if the field is absent.
fn status_kib_field(prefix: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {

            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Sample interval in ms from `ZKML_RSS_MS`; `0`/unset/unparseable = off. Read
/// once: this is on the sampler's own hot path and on [`mem_mark`]'s.
fn rss_interval_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| std::env::var("ZKML_RSS_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The run's time origin, shared by the sampler and by [`mem_mark`] so the two
/// can be joined. Set by whichever touches it first.
fn rss_t0() -> &'static Instant {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now)
}

/// `(seconds since [`rss_t0`], TOUCHED bytes, RESERVED bytes)`, in sample order.
static RSS_TL: Mutex<Vec<(f32, u64, u64)>> = Mutex::new(Vec::new());

pub fn statm_reserved_touched() -> Option<(u64, u64)> {
    const PAGE: u64 = 4096;
    let s = std::fs::read_to_string("/proc/self/statm").ok()?;
    let mut it = s.split_whitespace();
    let reserved: u64 = it.next()?.parse().ok()?;
    let touched: u64 = it.next()?.parse().ok()?;
    Some((reserved * PAGE, touched * PAGE))
}

/// Append one sample. No-op until [`rss_sampler_start`] has armed the timeline.
fn rss_sample() {
    if rss_interval_ms() == 0 {
        return;
    }
    if let Some((reserved, touched)) = statm_reserved_touched() {
        RSS_TL.lock().unwrap().push((rss_t0().elapsed().as_secs_f32(), touched, reserved));
    }
}

pub fn rss_sampler_start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    let ms = rss_interval_ms();
    if ms == 0 || STARTED.set(()).is_err() {
        return;
    }
    rss_t0();
    rss_sample();
    std::thread::Builder::new()
        .name("zkml-rss".into())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_millis(ms));
            rss_sample();
        })
        .expect("spawn the RSS sampler thread");
}

/// The sampled trace: `(seconds, TOUCHED bytes, RESERVED bytes)`.
pub fn rss_timeline() -> Vec<(f32, u64, u64)> {
    RSS_TL.lock().unwrap().clone()
}

/// The phase a sample at `t` fell in, given the mark log. A mark CLOSES a phase,
/// so the sample belongs to the first mark at or after it.
fn phase_at(marks: &[(&'static str, u64, u64, f32)], t: f32) -> &'static str {
    marks.iter().find(|m| m.3 >= t).map_or("(after last mark)", |m| m.0)
}

/// Print the timeline: the global peak with its MOMENT and its phase, a
/// per-phase high-water table, and a downsampled trace.
///
/// Every figure is a pair: TOUCHED (resident, what the cgroup kills on) and
/// RESERVED (mapped, what a byte total of allocations would predict). Quoting
/// one without the other is the #12 error.
pub fn print_rss_timeline() {
    let tl = rss_timeline();
    if tl.is_empty() {
        return;
    }
    const GIB: f64 = 1073741824.0;
    let marks = mem_marks();
    let peak = tl.iter().max_by_key(|s| s.1).expect("non-empty");
    let end = tl.last().expect("non-empty");
    println!(
        "[RSS] TIMELINE  {} samples over {:.1}s at ZKML_RSS_MS={}  (TOUCHED = statm resident; \
         RESERVED = statm mapped size)",
        tl.len(),
        end.0,
        rss_interval_ms(),
    );
    println!(
        "[RSS] PEAK  TOUCHED {:.3} GiB at t={:.1}s in phase `{}`  |  RESERVED at that instant \
         {:.3} GiB  |  untouched slack {:.3} GiB",
        peak.1 as f64 / GIB,
        peak.0,
        phase_at(&marks, peak.0),
        peak.2 as f64 / GIB,
        peak.2.saturating_sub(peak.1) as f64 / GIB,
    );

    // PER PHASE: the high-water sample inside it, and where in it that fell.
    if !marks.is_empty() {
        println!(
            "  {:<28} {:>9} {:>10} {:>10} {:>9} {:>10}",
            "phase (closed by mark)", "wall s", "max TOUCH", "RESERVED", "at %", "end TOUCH"
        );
        let mut t_prev = 0.0f32;
        for (label, _live, _hwm, t_end) in &marks {
            let win: Vec<_> = tl.iter().filter(|s| s.0 > t_prev && s.0 <= *t_end).collect();
            if let Some(hi) = win.iter().max_by_key(|s| s.1) {
                let span = (t_end - t_prev).max(1e-6);
                println!(
                    "  {:<28} {:>9.1} {:>10.3} {:>10.3} {:>8.0}% {:>10.3}",
                    label,
                    span,
                    hi.1 as f64 / GIB,
                    hi.2 as f64 / GIB,
                    100.0 * (hi.0 - t_prev) / span,
                    win.last().expect("non-empty").1 as f64 / GIB,
                );
            }
            t_prev = *t_end;
        }
    }

    // THE SHAPE, downsampled to at most 48 rows by taking the max in each equal
    // time bucket. A staircase says the peak is an accumulation with an owner; a
    // single spike on a flat floor says it is a transient overlap and there is no
    // one buffer to attack.
    const ROWS: usize = 48;
    let span = end.0.max(1e-6);
    println!("  --- trace (max per bucket) ---");
    println!("  {:>8} {:>10} {:>10}  {}", "t s", "TOUCHED", "RESERVED", "phase");
    for r in 0..ROWS {
        let (a, b) = (span * r as f32 / ROWS as f32, span * (r + 1) as f32 / ROWS as f32);
        let win = tl.iter().filter(|s| s.0 > a && s.0 <= b);
        if let Some(hi) = win.max_by_key(|s| s.1) {
            println!(
                "  {:>8.1} {:>10.3} {:>10.3}  {}",
                hi.0,
                hi.1 as f64 / GIB,
                hi.2 as f64 / GIB,
                phase_at(&marks, hi.0),
            );
        }
    }
    // RAW, in bytes, for offline fitting: the `[MEMCSV]` convention.
    for (t, touched, reserved) in &tl {
        println!("[RSSCSV],{t:.3},{touched},{reserved}");
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn forged_run_or_prover_refusal<T>(
    expect_debug_assert: &str,
    lying_prover: impl FnOnce() -> T,
) -> Option<T> {
    if !cfg!(debug_assertions) {
        // Release: no prover-side debug_asserts to trip. Let any panic through ,
        // a crash here is a real bug, not a rejection.
        return Some(lying_prover());
    }
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(lying_prover));
    std::panic::set_hook(prev);
    match caught {

        Ok(v) => Some(v),
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            assert!(
                msg.contains(expect_debug_assert),
                "the debug-profile refusal must be the named prover-side dataflow assert \
                 (expected a message containing {expect_debug_assert:?}), not an unrelated \
                 panic; got: {msg}"
            );
            None
        }
    }
}
