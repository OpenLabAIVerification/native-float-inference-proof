use std::collections::BTreeMap;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ark_ff::PrimeField;
use crate::dyadic::Dyadic;

/// One cast site's reading, accumulated over every call at that source location.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SatCensus {
    /// How many times this site was reached.
    pub calls: usize,
    /// Elements cast at this site, summed over calls.
    pub n: usize,
    /// …of which the WIDE input was nonzero.
    pub nonzero: usize,
    /// **Elements CLAMPED**: the input magnitude strictly exceeds the format's
    /// largest finite magnitude on the target grid, so the quantizer pinned it
    /// and the excess is gone. This is the number that decides F-lite vs F-sat.
    pub clamped: usize,
    /// Elements whose TARGET is `±max_dyadic`. A superset of `clamped`: an
    /// element can round up onto the top grid point without being clamped, and
    /// an element can sit exactly on it. **Not** a saturation count: see the
    /// module doc, failure mode 1.
    pub top_grid: usize,

    pub flushed: usize,
    /// The widest input magnitude seen, as a base-2 log floor (`-1` = all zero).
    pub top_log2: i32,
    /// The target frac (frac form) or scale (rescale form) of the LAST call.
    pub last_scale: i32,
}

impl SatCensus {
    pub fn clamp_rate(&self) -> f64 {
        if self.nonzero == 0 { 0.0 } else { self.clamped as f64 / self.nonzero as f64 }
    }
    pub fn flush_rate(&self) -> f64 {
        if self.nonzero == 0 { 0.0 } else { self.flushed as f64 / self.nonzero as f64 }
    }
    fn merge(&mut self, o: &SatCensus) {
        self.calls += o.calls;
        self.n += o.n;
        self.nonzero += o.nonzero;
        self.clamped += o.clamped;
        self.top_grid += o.top_grid;
        self.flushed += o.flushed;
        self.top_log2 = self.top_log2.max(o.top_log2);
        self.last_scale = o.last_scale;
    }
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static INITED: AtomicBool = AtomicBool::new(false);

fn registry() -> &'static Mutex<BTreeMap<String, SatCensus>> {
    static R: OnceLock<Mutex<BTreeMap<String, SatCensus>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Is the census on? One relaxed atomic load on the hot path.
#[inline]
pub fn enabled() -> bool {
    if !INITED.load(Ordering::Relaxed) {
        let on = matches!(std::env::var("ZKML_CAST_CENSUS").as_deref(), Ok("1") | Ok("on"));
        ENABLED.store(on, Ordering::Relaxed);
        INITED.store(true, Ordering::Relaxed);
    }
    ENABLED.load(Ordering::Relaxed)
}

/// Force the census on/off (tests; the env is read once per process).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    INITED.store(true, Ordering::Relaxed);
}

/// Drop every reading.
pub fn reset() {
    registry().lock().unwrap().clear();
}

pub fn readings() -> Vec<(String, SatCensus)> {
    registry().lock().unwrap().iter().map(|(k, v)| (k.clone(), *v)).collect()
}

/// The reading for one site key, if it was taken.
pub fn reading_of(key: &str) -> Option<SatCensus> {
    registry().lock().unwrap().get(key).copied()
}

/// Totals over every site.
pub fn total() -> SatCensus {
    let mut t = SatCensus { top_log2: -1, ..Default::default() };
    for (_, c) in registry().lock().unwrap().iter() {
        t.merge(c);
    }
    t
}

fn record(key: String, c: SatCensus) {
    let mut g = registry().lock().unwrap();
    g.entry(key).or_insert(SatCensus { top_log2: -1, ..Default::default() }).merge(&c);
}

fn site_key(fmt: &str, kind: &str, loc: &Location<'static>) -> String {
    format!("{}:{} {kind}<{fmt}>", loc.file(), loc.line())
}

fn fmt_name<T: Dyadic>() -> &'static str {
    let (m, k) = T::max_dyadic();
    match (m, k) {
        (15, 5) => "Fp8",
        (255, 120) => "Bf16",
        _ => "T",
    }
}

/// The integer limit: `T`'s largest finite magnitude expressed on the grid
/// `2^-target_frac`, i.e. `max_mant · 2^(max_k + target_frac)`.
///
/// `None` when the shift is out of range, which is exactly `rounding_ok`'s own
/// `0 <= sat_shift < 64` guard widened to `u128`: an unrepresentable limit
/// means saturation is unreachable and nothing can be counted.
pub fn clamp_limit<T: Dyadic>(target_frac: u32) -> Option<u128> {
    let (m, k) = T::max_dyadic();
    let sh = k as i64 + target_frac as i64;
    (0..=126).contains(&sh).then(|| (m as u128) << (sh as u32))
}

/// Is `± mag · 2^-wide_frac` clamped by `T` on the grid `2^-target_frac`?
/// Pure, integer, and the single definition both hooks use.
#[inline]
pub fn is_clamped_frac<T: Dyadic>(mag: u64, target_frac: u32) -> bool {
    match clamp_limit::<T>(target_frac) {
        Some(limit) => mag as u128 > limit,
        None => false,
    }
}

/// Is `± m · 2^(k + scale)` clamped by `T`? Compared by shifting the smaller
/// side up, so no precision is lost and no float is involved.
#[inline]
pub fn is_clamped_rescale<T: Dyadic>(m: u64, k: i32, scale: i32) -> bool {
    if m == 0 {
        return false;
    }
    let (mm, mk) = T::max_dyadic();
    let e = (k as i64 + scale as i64) - mk as i64;
    if e >= 0 {
        // m·2^e > mm ?
        if e >= 96 {
            return true; // m >= 1, so m·2^e >= 2^96 > any format max here
        }
        (m as u128) << (e as u32) > mm as u128
    } else {
        let s = (-e) as u64;
        if s >= 96 {
            return false;
        }
        (m as u128) > (mm as u128) << (s as u32)
    }
}

/// Does `t` sit on `T`'s top grid point (either sign)?
#[inline]
fn is_top_grid<T: Dyadic>(t: T) -> bool {
    let (_, m, k) = t.dyadic();
    let (mm, mk) = T::max_dyadic();
    (m, k) == (mm, mk)
}

#[inline]
fn is_zero_target<T: Dyadic>(t: T) -> bool {
    t.dyadic().1 == 0
}

/// Hook for the **frac-form** casts. `wide_frac` is the exponent the field
/// elements decode at; `target_frac` is the grid the targets are quantized on
/// (they differ under the per-tensor operand scale).
#[track_caller]
pub fn observe_frac<F: PrimeField, T: Dyadic>(
    kind: &str,
    wide: &[F],
    wide_frac: u32,
    target_frac: u32,
    out: &[T],
) {
    if !enabled() || wide.is_empty() {
        return;
    }
    observe_frac_at(Location::caller(), kind, wide, wide_frac, target_frac, out)
}

/// [`observe_frac`] with an explicit call site, so the four `cast.rs` hooks can
/// forward THEIR caller rather than themselves.
pub fn observe_frac_at<F: PrimeField, T: Dyadic>(
    loc: &Location<'static>,
    kind: &str,
    wide: &[F],
    wide_frac: u32,
    target_frac: u32,
    out: &[T],
) {
    if !enabled() || wide.is_empty() {
        return;
    }
    let mut c = SatCensus {
        calls: 1,
        n: wide.len(),
        top_log2: -1,
        last_scale: target_frac as i32,
        ..Default::default()
    };
    for (i, v) in wide.iter().enumerate() {

        let Some((_, mag)) = crate::wide::decompose_exact_dyadic::<F>(*v, wide_frac, 64)
        else {
            continue;
        };
        if mag == 0 {
            continue;
        }
        c.nonzero += 1;
        c.top_log2 = c.top_log2.max(63 - mag.leading_zeros() as i32);
        if is_clamped_frac::<T>(mag, target_frac) {
            c.clamped += 1;
        }
        if let Some(t) = out.get(i) {
            if is_top_grid::<T>(*t) {
                c.top_grid += 1;
            }
            if is_zero_target::<T>(*t) {
                c.flushed += 1;
            }
        }
    }
    record(site_key(fmt_name::<T>(), kind, loc), c);
}

/// [`observe_frac_at`] for the PER-BLOCK cast: element `i`'s grid is
/// `fracs[i / block]`.
pub fn observe_frac_blocked_at<F: PrimeField, T: Dyadic>(
    loc: &Location<'static>,
    kind: &str,
    wide: &[F],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    out: &[T],
) {
    if !enabled() || wide.is_empty() || fracs.is_empty() || block == 0 {
        return;
    }
    let mut c = SatCensus {
        calls: 1,
        n: wide.len(),
        top_log2: -1,
        last_scale: fracs[0] as i32,
        ..Default::default()
    };
    for (i, v) in wide.iter().enumerate() {
        let Some((_, mag)) = crate::wide::decompose_exact_dyadic::<F>(*v, wide_frac, 64)
        else {
            continue;
        };
        if mag == 0 {
            continue;
        }
        c.nonzero += 1;
        c.top_log2 = c.top_log2.max(63 - mag.leading_zeros() as i32);
        let f = fracs[(i / block).min(fracs.len() - 1)];
        if is_clamped_frac::<T>(mag, f) {
            c.clamped += 1;
        }
        if let Some(t) = out.get(i) {
            if is_top_grid::<T>(*t) {
                c.top_grid += 1;
            }
            if is_zero_target::<T>(*t) {
                c.flushed += 1;
            }
        }
    }
    record(site_key(fmt_name::<T>(), kind, loc), c);
}

/// Hook for the **rescale-form** cast (`Tin` dyadic in, `Tout` out, per-element
/// exponent shifted by `scale_log2`).
pub fn observe_rescale_at<Tin: Dyadic, Tout: Dyadic>(
    loc: &Location<'static>,
    kind: &str,
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
) {
    if !enabled() || inp.is_empty() {
        return;
    }
    let mut c = SatCensus {
        calls: 1,
        n: inp.len(),
        top_log2: -1,
        last_scale: scale_log2,
        ..Default::default()
    };
    for (i, v) in inp.iter().enumerate() {
        let (_, m, k) = v.dyadic();
        if m == 0 {
            continue;
        }
        c.nonzero += 1;
        c.top_log2 = c.top_log2.max(31 - m.leading_zeros() as i32 + k);
        if is_clamped_rescale::<Tout>(m as u64, k, scale_log2) {
            c.clamped += 1;
        }
        if let Some(t) = out.get(i) {
            if is_top_grid::<Tout>(*t) {
                c.top_grid += 1;
            }
            if is_zero_target::<Tout>(*t) {
                c.flushed += 1;
            }
        }
    }
    record(site_key(fmt_name::<Tout>(), kind, loc), c);
}

/// Print the whole census, one line per site plus a total.
pub fn dump(tag: &str) {
    let rows = readings();
    eprintln!("[CAST-CENSUS] ==== {tag}: {} site(s) ====", rows.len());
    for (k, c) in &rows {
        eprintln!(
            "[CAST-CENSUS] {k}\n              calls={} n={} nonzero={} CLAMPED={} ({:.4}%) \
             top_grid={} flushed={} ({:.2}%) top=2^{} scale={}",
            c.calls,
            c.n,
            c.nonzero,
            c.clamped,
            100.0 * c.clamp_rate(),
            c.top_grid,
            c.flushed,
            100.0 * c.flush_rate(),
            c.top_log2,
            c.last_scale,
        );
    }
    let t = total();
    eprintln!(
        "[CAST-CENSUS] TOTAL n={} nonzero={} CLAMPED={} ({:.6}%) top_grid={} flushed={} ({:.2}%)",
        t.n,
        t.nonzero,
        t.clamped,
        100.0 * t.clamp_rate(),
        t.top_grid,
        t.flushed,
        100.0 * t.flush_rate(),
    );
}
