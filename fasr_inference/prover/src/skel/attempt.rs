#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
mod imp {
    use crate::c2p_gpu::{GpuSeed, ModelSeed};
    use std::sync::Mutex;

    static DANGLING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Wipe, then refuse if commitments were still alive (kept state not cleared, L2).
    pub fn wipe_strict() -> Result<(), String> {
        wipe()?;
        match dangling_at_last_wipe() {
            0 => Ok(()),
            n => Err(format!("{n} commitment(s) alive at the seed wipe: kept state not cleared")),
        }
    }

    /// Commitments that were alive at the last wipe (0 when kept state was cleared).
    pub fn dangling_at_last_wipe() -> usize {
        DANGLING.load(std::sync::atomic::Ordering::SeqCst)
    }

    static CUR: Mutex<usize> = Mutex::new(0);

    static MODEL_CUR: Mutex<usize> = Mutex::new(0);

    static WIPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Test stand-in for ZKML_TEST_SEED_HEX: an env write races getenv (UB).
    #[cfg(all(test, feature = "c2p_test_seed"))]
    static TEST_SEED: Mutex<Option<[u8; 32]>> = Mutex::new(None);

    /// Pin the test seed of the next attempts (no env write).
    #[cfg(all(test, feature = "c2p_test_seed"))]
    pub fn set_test_seed(key: [u8; 32]) {
        *TEST_SEED.lock().unwrap_or_else(|e| e.into_inner()) = Some(key);
    }

    /// The attempt seed is process wide: a test's wipe frees another's borrow.
    #[cfg(test)]
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Hold for the whole test that starts, uses or wipes an attempt.
    #[cfg(test)]
    pub fn test_serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Start a new proof attempt: allows a seed to be drawn again after a wipe.
    pub fn new_attempt() {
        WIPED.store(false, std::sync::atomic::Ordering::SeqCst);
        crate::skel::mask_audit::reset();
        crate::skel::msc_route::clear_class_a_notes();
    }

    /// The attempt's seed (drawn on the first call of the attempt; refused after its wipe).
    pub fn seed() -> Result<&'static GpuSeed, String> {
        let mut g = CUR.lock().unwrap_or_else(|e| e.into_inner());
        if *g == 0 {
            if WIPED.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("a second seed in 1 attempt: the seed was wiped (new_attempt starts another)".into());
            }
            #[cfg(all(test, feature = "c2p_test_seed"))]
            let forced = *TEST_SEED.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(all(not(test), feature = "c2p_test_seed"))]
            let forced: Option<[u8; 32]> = None;
            // A2-E: a known seed is refused at the exact byte 0xF6 (the hook is a leak at 0xF6).
            crate::hide_seed::refuse_known_seed_now(crate::hide_seed::KnownSeedSources {
                #[cfg(feature = "c2p_test_seed")]
                forced_test_seed: forced.is_some(),
                #[cfg(not(feature = "c2p_test_seed"))]
                forced_test_seed: false,
                test_seed_env: std::env::var_os("ZKML_TEST_SEED_HEX").is_some(),
                leak_gate: cfg!(feature = "leak_gate_seed"),
            })
            .map_err(|r| format!("REFUSED {} ({})", r.name, r.detail))?;
            #[cfg(feature = "c2p_test_seed")]
            let s = match (forced, std::env::var("ZKML_TEST_SEED_HEX")) {
                (Some(mut b), _) => GpuSeed::from_bytes_for_test(&mut b).map_err(|e| format!("test seed: {e:?}"))?,
                (None, Ok(h)) if h.len() == 64 => {
                    let mut b = [0u8; 32];
                    for (i, x) in b.iter_mut().enumerate() {
                        *x = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).map_err(|e| format!("ZKML_TEST_SEED_HEX: {e}"))?;
                    }
                    GpuSeed::from_bytes_for_test(&mut b).map_err(|e| format!("test seed: {e:?}"))?
                }
                _ => GpuSeed::fresh().map_err(|e| format!("no OS entropy or device seed: {e:?}"))?,
            };
            #[cfg(not(feature = "c2p_test_seed"))]
            let s = GpuSeed::fresh().map_err(|e| format!("no OS entropy or device seed: {e:?}"))?;
            *g = Box::into_raw(Box::new(s)) as usize;
        }

        Ok(unsafe { &*(*g as *const GpuSeed) })
    }

    /// The attempt's model seed: `k_R` derived for oracle 5 (`ModelKey::oracle_seed`), uploaded once.
    /// It lives on the device only, is used for oracle 5 only, and is wiped with the attempt seed.
    /// A second call in 1 attempt is refused by name.
    pub fn model_seed(oracle_seed: &[u8; 32]) -> Result<&'static ModelSeed, String> {
        let mut g = MODEL_CUR.lock().unwrap_or_else(|e| e.into_inner());
        if *g != 0 {
            return Err("a second model seed in 1 attempt (the first one is wiped with the attempt seed)".into());
        }
        let s = ModelSeed::from_model_key(oracle_seed).map_err(|e| format!("model seed: {e:?}"))?;
        *g = Box::into_raw(Box::new(s)) as usize;

        Ok(unsafe { &*(*g as *const ModelSeed) })
    }

    fn wipe_model() -> Result<(), String> {
        let mut g = MODEL_CUR.lock().unwrap_or_else(|e| e.into_inner());
        let p = std::mem::take(&mut *g);
        if p == 0 {
            return Ok(());
        }

        let s = unsafe { Box::from_raw(p as *mut ModelSeed) };
        s.wipe().map_err(|e| format!("model seed wipe: {e:?}"))
    }

    /// Wipe the attempt's seed and its model seed (zero, read back, free). Both run, also when the
    /// first fails. Ok when none is live.
    pub fn wipe() -> Result<(), String> {
        let a = wipe_attempt_seed();
        let m = wipe_model();
        a.and(m)
    }

    fn wipe_attempt_seed() -> Result<(), String> {
        let mut g = CUR.lock().unwrap_or_else(|e| e.into_inner());
        let p = std::mem::take(&mut *g);

        crate::skel::msc_route::clear_class_a_notes();
        if p == 0 {
            return Ok(());
        }
        WIPED.store(true, std::sync::atomic::Ordering::SeqCst);
        // Commitments still alive borrow a seed that is about to be freed (L2).
        let dangling = crate::c2p_gpu::live_commitments();
        DANGLING.store(dangling, std::sync::atomic::Ordering::SeqCst);
        if dangling != 0 {
            eprintln!("[SEED] {dangling} commitment(s) alive at the seed wipe (kept state not cleared)");
        }

        let s = unsafe { Box::from_raw(p as *mut GpuSeed) };
        s.wipe().map_err(|e| format!("{e:?}"))
    }

    pub fn live() -> bool {
        *CUR.lock().unwrap_or_else(|e| e.into_inner()) != 0 || *MODEL_CUR.lock().unwrap_or_else(|e| e.into_inner()) != 0
    }
}

#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
mod imp {
    pub fn wipe() -> Result<(), String> {
        Ok(())
    }
    pub fn live() -> bool {
        false
    }
}

pub use imp::*;

/// Print the counters (`seed_probe` builds only; no value is printed).
pub fn report(tag: &str) {
    #[cfg(all(feature = "seed_probe", any(feature = "cuda", feature = "cuda_kernels")))]
    {
        let (m, z, b) = crate::c2p_gpu::seed_counters();
        let (dc, pr, fc) = crate::skel::full::zero_state_counters();
        eprintln!(
            "[SEED] {tag}: made {m} wiped_zero {z} wiped_nonzero {b} live {} dcache={dc} pin_ring={pr} front_cache={fc}",
            usize::from(live())
        );
    }
    #[cfg(not(all(feature = "seed_probe", any(feature = "cuda", feature = "cuda_kernels"))))]
    let _ = tag;
}

/// Wipe on every exit path of the prover (drop runs on a panic unwind).
pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        // Drop kept O_end commitments, PinRing, dcache, and front-cache before seed wipe (G-3/G-10/G-14).
        crate::skel::v4::end::drop_state();
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            crate::c2p_gpu::GpuCommitment::free_staging();
            crate::c2p_gpu::drain_dcache();
        }
        crate::skel::full::evict_front_cache();
        if let Err(e) = wipe() {
            eprintln!("[SEED] {e}");
        }
        report("guard");
    }
}

/// Leave the process after the attempt's wipe (L6: no raw `process::exit`
/// after the seed is drawn).
pub fn exit(code: i32) -> ! {
    crate::skel::v4::end::drop_state();
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        crate::c2p_gpu::GpuCommitment::free_staging();
        crate::c2p_gpu::drain_dcache();
    }
    crate::skel::full::evict_front_cache();
    if let Err(e) = wipe() {
        eprintln!("[SEED] {e}");
    }
    report("exit");
    std::process::exit(code)
}

pub fn abort_point(name: &str) {
    #[cfg(feature = "seed_probe")]
    if std::env::var("ZKML_TEST_ABORT_AT").as_deref() == Ok(name) {
        panic!("[T-SEED] abort at {name}");
    }
    #[cfg(not(feature = "seed_probe"))]
    let _ = name;
}

/// T-SEED-3: true when `ZKML_TEST_ABORT_AT=<name>` in a `seed_probe` build.
pub fn forced(name: &str) -> bool {
    #[cfg(feature = "seed_probe")]
    {
        return std::env::var("ZKML_TEST_ABORT_AT").as_deref() == Ok(name);
    }
    #[cfg(not(feature = "seed_probe"))]
    {
        let _ = name;
        false
    }
}
