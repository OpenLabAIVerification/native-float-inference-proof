//! PORT-DEV: `ZKML_PORTDEV` moves port glue that downloads device values to
//! the host onto the device. Bit 1: batched sum-check from resident operands;
//! bit 2: device cache of the public rope tables. Default off, bytes equal.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

unsafe extern "C" {
    pub(crate) fn zkml_1to1_pdev_dot(
        ptrs: *const u64,
        m: usize,
        n: usize,
        nb: usize,
        part: *mut u64,
        out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
}

/// Calls served by the device batch seam.
pub(crate) static SEAM_CALLS: AtomicU64 = AtomicU64::new(0);
/// Rope table cache: hits, misses, full-hash re-checks.
pub(crate) static ROPE_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROPE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Refusals of the device batch seam before any transcript write, by cause:
/// 0 K3 off or n < 1, 1 wrong length, 2 no device handle or wrong size, 3 claimed sums,
/// 4 setup failure before round 1 (the host loop continued), 5 a hiding profile.
pub(crate) static REFUSED: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static PROFILE_LINE: AtomicU64 = AtomicU64::new(0);

const CAUSES: [&str; 6] = ["k3_off", "length", "no_handle", "claimed_sums", "setup", "profile"];

/// Counts one refused seam call and prints a named line a gate can count.
pub(crate) fn fell_back(cause: &str, detail: &str) {
    if let Some(i) = CAUSES.iter().position(|c| *c == cause) {
        REFUSED[i].fetch_add(1, Ordering::Relaxed);
    }
    eprintln!("!! GPU DISPATCH FELL BACK TO THE CPU: site portdev.sumcheck_batch, cause {cause} {detail}");
}

pub(crate) fn refuse(cause: usize) -> Option<()> {
    fell_back(CAUSES[cause], "");
    None
}

/// Fixed refusal prefix when a private profile refuses a host fallback from the port device seam.
pub const SETUP_REFUSED: &str = "ZKML_PORTDEV refused: device batch seam setup failed under private profile";

/// Under `open`, a setup or pre-round failure may fall back to the host; every private profile
/// aborts by name with fixed text (no error detail, no host download of resident operands).
pub fn setup_fallback_ok_at(p: zkml_verifier::profile::Profile) -> Result<(), String> {
    if p == zkml_verifier::profile::Profile::Open {
        return Ok(());
    }
    Err(format!("{SETUP_REFUSED} `{}` (host fallback disabled)", p.name()))
}

/// [`setup_fallback_ok_at`] at the active privacy profile.
pub fn setup_fallback_ok() -> Result<(), String> {
    setup_fallback_ok_at(zkml_reduction::privacy_profile::active())
}

#[cfg(test)]
thread_local! {
    static FLAGS_TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `ZKML_PORTDEV` forced to `bits` on this thread (tests only).
#[cfg(test)]
pub(crate) fn with_flags<T>(bits: u32, f: impl FnOnce() -> T) -> T {
    let prev = FLAGS_TEST.with(|c| c.replace(Some(bits)));
    let r = f();
    FLAGS_TEST.with(|c| c.set(prev));
    r
}

fn flags() -> u32 {
    #[cfg(test)]
    if let Some(b) = FLAGS_TEST.with(|c| c.get()) {
        return b;
    }
    static B: OnceLock<u32> = OnceLock::new();
    *B.get_or_init(|| std::env::var("ZKML_PORTDEV").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Fail-closed check for `ZKML_PORTDEV` bit `b` given `raw_flags`, profile `p`, and lift `table`.
/// Under `open`, any requested bit passes. Under any private profile, `ZKML_PORTDEV` must be
/// lifted in `table` AND only bit 1 (`sumcheck_batch`) is admitted; bit 2 (or any other bit) is refused.
pub fn allowed_at(
    b: u32,
    raw_flags: u32,
    p: zkml_verifier::profile::Profile,
    table: &[(&str, &str, &str)],
) -> Result<bool, String> {
    if raw_flags & b == 0 {
        return Ok(false);
    }
    if p == zkml_verifier::profile::Profile::Open {
        return Ok(true);
    }
    crate::v4_route::private_lift_ok_at("ZKML_PORTDEV", p, table)
        .map_err(|why| format!("ZKML_PORTDEV refused: {why}"))?;
    if b != 1 || (raw_flags & !1) != 0 {
        return Err(format!(
            "ZKML_PORTDEV refused: bit mask 0x{raw_flags:x} (bit {b}) is not lifted under `{}` (bit 1 only)",
            p.name()
        ));
    }
    Ok(true)
}

/// True when bit `b` of `ZKML_PORTDEV` is set and admitted at the active profile.
/// Under a private profile, unlifted flags or non-bit-1 masks are refused by name.
pub fn portdev_on(b: u32) -> bool {
    let raw = flags();
    if raw & b == 0 {
        return false;
    }
    if crate::v4_route::open_only().is_ok() {
        return true;
    }
    let p = zkml_reduction::privacy_profile::active();
    match allowed_at(b, raw, p, &crate::v4_route::LIFTED) {
        Ok(v) => v,
        Err(why) => {
            if PROFILE_LINE.swap(1, Ordering::Relaxed) == 0 {
                fell_back("profile", &why);
            } else {
                REFUSED[5].fetch_add(1, Ordering::Relaxed);
            }
            false
        }
    }
}

/// Before the first layer of a proof: counters and cached tables start empty.
pub fn begin() {
    PROFILE_LINE.store(0, Ordering::Relaxed);
    crate::gpu1to1::a6::clear_rope_tables();
    for c in std::iter::once(&SEAM_CALLS).chain(&REFUSED).chain([&ROPE_HITS, &ROPE_MISSES]) {
        c.store(0, Ordering::Relaxed);
    }
}

/// After the last layer of a proof: the cached tables are freed before verify.
pub fn end() {
    crate::gpu1to1::a6::clear_rope_tables();
    if zkml_reduction::wipe::scrub_worker_on() {
        eprintln!("[SCRUBW] scrub jobs {}", zkml_reduction::wipe::jobs());
    }
    if flags() & 7 != 0 {
        let r: Vec<u64> = REFUSED.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        eprintln!(
            "[PORTDEV] device batch seam calls {} refused: k3_off {} length {} no_handle {} claimed_sums {} setup {} profile {}; rope cache hits {} misses {}",
            SEAM_CALLS.load(Ordering::Relaxed),
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            ROPE_HITS.load(Ordering::Relaxed),
            ROPE_MISSES.load(Ordering::Relaxed)
        );
    }
}
