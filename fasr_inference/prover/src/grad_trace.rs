use crate::goldilocks::Goldilocks as B;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::scale::MANTISSA_BITS;
use std::sync::atomic::{AtomicI8, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

/// How loud the instrument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {

    Off,

    Report,
    /// …and PANIC on an over-budget buffer, through
    /// [`crate::scale::check_headroom`] so the escape-hatch text has one owner.
    Strict,
}

/// -1 = not yet read from env, 0 = off, 1 = report, 2 = strict.
static ENABLED: AtomicI8 = AtomicI8::new(-1);
/// The worst `frac + mag` seen this process, so [`worst_seen`] can be asserted.
static WORST: AtomicU32 = AtomicU32::new(0);

/// The current [`Mode`], read once per process from `ZKML_GRAD_CAP`
/// (`1`/`report` → [`Mode::Report`], `strict`/`2` → [`Mode::Strict`]).
pub fn mode() -> Mode {
    let v = match ENABLED.load(Ordering::Relaxed) {
        -1 => {
            let m = match std::env::var("ZKML_GRAD_CAP").as_deref() {
                Ok("1") | Ok("report") => 1i8,
                Ok("2") | Ok("strict") => 2,
                _ => 0,
            };
            ENABLED.store(m, Ordering::Relaxed);
            m
        }
        v => v,
    };
    match v {
        1 => Mode::Report,
        2 => Mode::Strict,
        _ => Mode::Off,
    }
}

/// Is the `[GRAD-CAP]` report on at all?
pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// Force the mode (tests; the env is read once per process).
pub fn set_mode(m: Mode) {
    ENABLED.store(match m { Mode::Off => 0, Mode::Report => 1, Mode::Strict => 2 }, Ordering::Relaxed);
}

/// [`set_mode`] shorthand: `true` → [`Mode::Report`].
pub fn set_enabled(on: bool) {
    set_mode(if on { Mode::Report } else { Mode::Off });
}

/// The worst `shared_frac + shared_mag` any reported gradient buffer needed so
/// far, or 0 if nothing was reported. A test's handle on "did the hot fixture
/// actually get hot".
pub fn worst_seen() -> u32 {
    WORST.load(Ordering::Relaxed)
}

/// Every reading taken since the last [`reset`], in order, keyed `site.name`.
///
/// The high-water mark alone is not enough to gate this instrument: it saturates
/// on whichever buffer is coarsest (`attn.bwd.grad_attn`, which reads at the
/// scan cap), so a change in a DIFFERENT buffer's dynamic range would not move
/// it. A gate that wants to show the reading tracks the scale has to name the
/// buffer.
fn readings_registry() -> &'static Mutex<Vec<(String, GradCap)>> {
    static R: OnceLock<Mutex<Vec<(String, GradCap)>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn readings() -> Vec<(String, GradCap)> {
    readings_registry().lock().unwrap().clone()
}

/// The reading for one `site.name`, if it was taken.
pub fn reading_of(key: &str) -> Option<GradCap> {
    readings_registry().lock().unwrap().iter().find(|(k, _)| k == key).map(|(_, c)| *c)
}

/// Reset the high-water mark and the reading log (tests).
pub fn reset() {
    WORST.store(0, Ordering::Relaxed);
    readings_registry().lock().unwrap().clear();
}

/// One buffer's reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GradCap {
    pub n: usize,
    pub nonzero: usize,
    /// [`crate::scale::buffer_budget`]'s shared frac.
    pub frac: u32,
    /// …and the widest mantissa AT that frac.
    pub mag: u32,
    /// Elements with no representation under the scan (see `buffer_budget`).
    pub offgrid: usize,
}

impl GradCap {
    /// What the buffer costs at one shared scale.
    pub fn cost_bits(&self) -> u32 {
        self.frac + self.mag
    }
    /// Bits left of the 62-bit budget; negative when over.
    pub fn margin(&self) -> i64 {
        MANTISSA_BITS as i64 - self.cost_bits() as i64
    }
}

pub fn measure(vals: &[B]) -> GradCap {
    use ark_ff::Zero as _;
    let (frac, mag, offgrid) = crate::scale::buffer_budget(vals, MANTISSA_BITS);
    GradCap {
        n: vals.len(),
        nonzero: vals.iter().filter(|v| !v.is_zero()).count(),
        frac,
        mag,
        offgrid,
    }
}

pub fn emit(site: &str, name: &str, c: GradCap) {
    emit_with(site, name, c, mode() == Mode::Strict)
}

/// [`emit`] with STRICT semantics regardless of the process mode: the panic
/// path, exercisable by a test without touching the process-global flag.
pub fn emit_strict(site: &str, name: &str, c: GradCap) {
    emit_with(site, name, c, true)
}

fn emit_with(site: &str, name: &str, c: GradCap, strict: bool) {
    WORST.fetch_max(c.cost_bits(), Ordering::Relaxed);
    readings_registry().lock().unwrap().push((format!("{site}.{name}"), c));
    eprintln!(
        "[GRAD-CAP] {site}.{name}: n={} nonzero={} frac={} mag={} cost={}/{} margin={} \
         offgrid={}",
        c.n,
        c.nonzero,
        c.frac,
        c.mag,
        c.cost_bits(),
        MANTISSA_BITS,
        c.margin(),
        c.offgrid,
    );
    if c.offgrid > 0 {
        eprintln!(
            "[GRAD-CAP] {site}.{name}: WARNING — {} element(s) have NO representation under a \
             {MANTISSA_BITS}-bit scan. The reading above is a lower bound and the buffer's real \
             cost is unknown (scale::min_mantissa_frac is blind above the budget, review R8).",
            c.offgrid
        );
    }
    if c.margin() < 0 {
        eprintln!(
            "[GRAD-CAP] {site}.{name}: OVER the {MANTISSA_BITS}-bit budget by {} bits at the \
shared frac. For a GRADIENT this is a DIAGNOSTIC, not a violation — gradients are pure field \
arithmetic here and no reduction decomposes them (see the module doc). It becomes a violation \
exactly where this buffer meets a CAST or a REVEAL. ZKML_GRAD_CAP=strict stops here.",
            -c.margin()
        );
        if strict {

            crate::scale::check_headroom(&format!("[GRAD-CAP] {site}.{name}"), c.cost_bits());
        }
    }
}

/// Report one HOST gradient buffer under `ZKML_GRAD_CAP`.
///
/// `site` is the unit ("attn.bwd", "head.bwd"), `name` the buffer
/// ("grad_scores", "grad_wq"). An OVER-BUDGET buffer panics through
/// [`crate::scale::check_headroom`], which owns the escape-hatch text: that is
/// the "diagnosed panic instead of a bare `.expect` three frames down" this
/// instrument exists to produce.
pub fn report(site: &str, name: &str, vals: &[B]) {
    if !enabled() || vals.is_empty() {
        return;
    }
    emit(site, name, measure(vals));
}

pub fn report_dev(p: &mut GpuPipeline, site: &str, name: &str, d: &DeviceResident<B>) {
    if !enabled() || d.len() == 0 {
        return;
    }
    if d.is_absent() {
        eprintln!(
            "[GRAD-CAP] {site}.{name}: ABSENT (lazy mirror) — no reading. Re-run without \
             ZKML_LAZY_MIRROR to measure this buffer; a margin over the PRESENT buffers only \
             is optimistic, and it is optimistic on whichever one happens to be binding."
        );
        return;
    }
    let h = p.materialize(d);
    report(site, name, &h);
}
