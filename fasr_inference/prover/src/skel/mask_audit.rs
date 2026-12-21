//! The `[MASK-AUDIT]` line: counters of the real mask code paths of one proof.
//! No secret value is counted or printed, only call and round counts.
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

static DERIVATIONS: AtomicU64 = AtomicU64::new(0);
static SC_ROUNDS: AtomicU64 = AtomicU64::new(0);
static OPENINGS: AtomicU64 = AtomicU64::new(0);
static SCAL_EXPECTED: AtomicU64 = AtomicU64::new(0);
static SCAL_WRITTEN: AtomicU64 = AtomicU64::new(0);
static GKR_COORDS: AtomicU64 = AtomicU64::new(0);
static SALTED_LEAVES: AtomicU64 = AtomicU64::new(0);
static SCRUB_BYTES: AtomicU64 = AtomicU64::new(0);
#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
static SEEDS_MADE_CPU: AtomicU64 = AtomicU64::new(0);

/// One mask class of the audit; `ZKML_MASK_CLASS_OFF` names one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Derivations,
    Rounds,
    Openings,
    /// FT blind entries scattered into the layer mask slot (the masked GKR coordinates).
    Gkr,
    /// Salted Merkle leaves of the base commitments.
    Salts,
}

impl Class {
    fn name(self) -> &'static str {
        match self {
            Class::Derivations => "derivations",
            Class::Rounds => "rounds",
            Class::Openings => "openings",
            Class::Gkr => "gkr",
            Class::Salts => "salts",
        }
    }
}

/// The class named by `ZKML_MASK_CLASS_OFF`: refused by name unless `DEV_ROW=1` and the
/// proof is private (mode 7); an unknown class is refused. `None` when unset.
pub fn class_off() -> Result<Option<Class>, String> {
    #[cfg(test)]
    if let Some(res) = audit_iso::class_off_override() {
        return res;
    }
    let v = std::env::var("ZKML_MASK_CLASS_OFF").ok();
    let dev = std::env::var("DEV_ROW").as_deref() == Ok("1");
    let private = zkml_reduction::skel::c2p_mode() == zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    class_off_of(v.as_deref(), dev, private)
}

/// [`class_off`] with its 3 inputs as parameters.
pub fn class_off_of(v: Option<&str>, dev_row: bool, private: bool) -> Result<Option<Class>, String> {
    let Some(v) = v else { return Ok(None) };
    if v.is_empty() {
        return Ok(None);
    }
    if !dev_row {
        return Err("MASK_CLASS_OFF_NEEDS_DEV_ROW: ZKML_MASK_CLASS_OFF is a control, set DEV_ROW=1".into());
    }
    if !private {
        return Err("MASK_CLASS_OFF_NOT_PRIVATE: ZKML_MASK_CLASS_OFF needs a private (mode 7) proof".into());
    }
    match v {
        "derivations" => Ok(Some(Class::Derivations)),
        "rounds" => Ok(Some(Class::Rounds)),
        "openings" => Ok(Some(Class::Openings)),
        "gkr" => Ok(Some(Class::Gkr)),
        "salts" => Ok(Some(Class::Salts)),
        o => Err(format!("MASK_CLASS_OFF_UNKNOWN_CLASS: '{o}' is not derivations, rounds, openings, gkr or salts")),
    }
}

fn add(c: Class, a: &AtomicU64, n: u64) {
    // A refused knob is reported at the line; the counter then counts as normal.
    add_with(class_off().ok().flatten(), c, a, n);
}

fn add_with(off: Option<Class>, c: Class, a: &AtomicU64, n: u64) {
    if off == Some(c) {
        return;
    }
    #[cfg(test)]
    let _iso = audit_iso::entry();
    a.fetch_add(n, SeqCst);
}

/// One device mask derivation call (msc_masks, msc_masks_in, msc_scatter, ftbl_scatter).
pub fn derivation() {
    add(Class::Derivations, &DERIVATIONS, 1);
}

/// `n` mask sumcheck rounds derived or scattered.
pub fn sc_rounds(n: u64) {
    add(Class::Rounds, &SC_ROUNDS, n);
}

/// One mode-7 mask commitment (commit_zk_mask_e): the mask of 1 padded opening.
pub fn padded_opening() {
    add(Class::Openings, &OPENINGS, 1);
}

/// `n` FT blind entries (c, d of one stack, 2^k entries) written into the layer mask slot by
/// the device scatter: the masked GKR coordinates. Counted after the device call returned Ok.
pub fn gkr_coords(n: u64) {
    add(Class::Gkr, &GKR_COORDS, n);
}

/// `n` salted Merkle leaves of 1 base commitment made with `salted = 1` (2^(ell + rate0) leaves,
/// 1 salt each). Counted after the device commit returned Ok.
pub fn salted_leaves(n: u64) {
    add(Class::Salts, &SALTED_LEAVES, n);
}

/// `n` bytes of secret mask material zeroed on the device whose scrub call completed: secret
/// device mask buffers (`SecDev`), the layer mask slot window, and the 32 B seed. No knob
/// switches it off (a knob that skips a scrub would relax Secret hygiene): its control is a
/// planted-zero fixture and a unit test that a scrub counts.
pub fn scrubbed_bytes(n: u64) {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    SCRUB_BYTES.fetch_add(n, SeqCst);
}

/// The 6 counters of the A3 audit (fasr-zk 04_baseline_row): name and value, in print order.
pub fn counters_now() -> [(&'static str, u64); 6] {
    [
        ("derivations", DERIVATIONS.load(SeqCst)),
        ("rounds", SC_ROUNDS.load(SeqCst)),
        ("openings", OPENINGS.load(SeqCst)),
        ("gkr", GKR_COORDS.load(SeqCst)),
        ("salts", SALTED_LEAVES.load(SeqCst)),
        ("scrub", SCRUB_BYTES.load(SeqCst)),
    ]
}

/// A3 on a mode-7 row: FAIL naming the first counter at 0 (`zero_<class>`). A row with a
/// counter list that has no entry above 0 is a FAIL too (a counter that checked nothing).
pub fn counters_check(c: &[(&'static str, u64)]) -> Result<(), String> {
    if c.is_empty() {
        return Err("MASK_AUDIT_COUNTERS: no counter was read, the audit checked nothing".into());
    }
    let zero: Vec<String> = c.iter().filter(|(_, v)| *v == 0).map(|(n, _)| format!("zero_{n}")).collect();
    if zero.is_empty() { Ok(()) } else { Err(zero.join(" ")) }
}

/// Refusal prefix when a `ZKML_MASK_CLASS_OFF` failing-control run fails to produce the expected
/// `zero_<class>` audit refusal (FP-X-L09).
pub const NAME_MASK_CLASS_OFF_VACUOUS: &str = "MASK_CLASS_OFF_CONTROL_VACUOUS";

/// Trunk failing-control gate for `ZKML_MASK_CLASS_OFF` (FP-X-L09): verifies that switching off
/// `class_name` under `DEV_ROW=1` and private mode causes [`counters_check`] to fail with exact
/// `zero_<class>` (and no other class dropped). Refuses invalid knob states by `MASK_CLASS_OFF_*`
/// and refuses a vacuous or mis-named control by [`NAME_MASK_CLASS_OFF_VACUOUS`].
pub fn class_off_control_check(
    counters: &[(&'static str, u64)],
    class_name: &str,
    dev_row: bool,
    private: bool,
) -> Result<(), String> {
    let cls = class_off_of(Some(class_name), dev_row, private)?
        .ok_or_else(|| format!("{NAME_MASK_CLASS_OFF_VACUOUS}: empty class name"))?;
    let want = format!("zero_{}", cls.name());
    match counters_check(counters) {
        Ok(()) => Err(format!(
            "{NAME_MASK_CLASS_OFF_VACUOUS}: class '{}' was switched off yet counters_check passed",
            cls.name()
        )),
        Err(e) if e == want => Ok(()),
        Err(e) => Err(format!(
            "{NAME_MASK_CLASS_OFF_VACUOUS}: expected '{want}' for class '{}', got '{e}'",
            cls.name()
        )),
    }
}

/// Scalar groups the schedule expects in R-S at 1 scatter, and groups the scatter wrote.
pub fn scalar_groups_expected(n: u64) {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    SCAL_EXPECTED.fetch_add(n, SeqCst);
}
pub fn scalar_groups_written(n: u64) {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    SCAL_WRITTEN.fetch_add(n, SeqCst);
}

#[cfg(test)]
pub fn scalar_groups_written_total() -> u64 {
    SCAL_WRITTEN.load(SeqCst)
}

/// FAIL when scalar groups were expected and fewer or other were written (0 written reads FAIL).
pub fn scalar_groups_check(expected: u64, written: u64) -> Result<(), String> {
    if expected == 0 {
        return Err("MASK_AUDIT_SCALAR_GROUPS: nothing expected, the counter checked nothing".into());
    }
    if written != expected {
        return Err(format!("MASK_AUDIT_SCALAR_GROUPS: scatter wrote {written} of {expected} groups"));
    }
    Ok(())
}

/// Pads per data row of a mode-7 commitment (pcs.rs ZK_PAD_COEFFS_E, c2p_driver.cuh:80).
pub fn pads_per_row() -> u64 {
    zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(4) as u64
}

/// Fresh mask seeds drawn in this proof attempt (CC-16 JA9): reads c2p_gpu counter on GPU builds.
pub fn seeds_made() -> u64 {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        crate::c2p_gpu::seed_kind_counters().0 as u64
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    {
        SEEDS_MADE_CPU.load(SeqCst)
    }
}

pub fn model_keys_uploaded() -> u64 {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        crate::c2p_gpu::seed_kind_counters().1 as u64
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    {
        0
    }
}

pub fn model_keys_check(mode: u8, registered: bool, keys: u64) -> Result<(), String> {
    if mode == 0 {
        return Ok(());
    }
    let want = u64::from(registered);
    if keys != want {
        return Err(format!("MASK_AUDIT_MODEL_KEYS: mode 0x{mode:02x} registered {registered} uploaded {keys} model keys, expected {want}"));
    }
    Ok(())
}

/// The registered bit of the audit: the model key the O_end prover loaded, which must agree with
/// the registration env (`ZKML_REGISTERED_MR14`); a difference is refused by name.
pub fn registration(env_set: bool, key_loaded: bool) -> Result<bool, String> {
    if env_set != key_loaded {
        return Err(format!("MASK_AUDIT_REGISTERED: registration env set {env_set} but model key loaded {key_loaded}"));
    }
    Ok(key_loaded)
}

/// CC-16 (JA9): private mode draws exactly 1 fresh OS seed; open mode draws 0.
pub fn seeds_made_check(mode: u8, made: u64) -> Result<(), String> {
    if mode == 0 {
        return Ok(());
    }
    if made != 1 {
        return Err(format!("MASK_AUDIT_SEEDS_MADE: mode 0x{mode:02x} made {made} seeds, expected 1"));
    }
    Ok(())
}

/// Format the 1 `[MASK-AUDIT]` line (pure, unit-testable without GPU counters).
#[allow(clippy::too_many_arguments)]
pub fn format_line(
    mode: u8,
    pads: u64,
    deriv: u64,
    rounds: u64,
    openings: u64,
    gkr: u64,
    salts: u64,
    scrub: u64,
    scal_w: u64,
    scal_e: u64,
    seeds: u64,
    registered: Result<bool, String>,
    keys: u64,
) -> String {
    let scal_status = match scalar_groups_check(scal_e, scal_w) {
        Ok(()) => "PASS".to_string(),
        Err(e) if mode == 0 => format!("na ({e})"),
        Err(e) => format!("FAIL ({e})"),
    };
    let seed_status = match seeds_made_check(mode, seeds) {
        Ok(()) if mode == 0 => "na".to_string(),
        Ok(()) => "PASS".to_string(),
        Err(e) => format!("FAIL ({e})"),
    };
    let key_status = match registered.and_then(|r| model_keys_check(mode, r, keys)) {
        Ok(()) if mode == 0 => "na".to_string(),
        Ok(()) => "PASS".to_string(),
        Err(e) => format!("FAIL ({e})"),
    };
    format!(
        "[MASK-AUDIT] hiding_mode=0x{mode:02x} pads_per_row={pads} mask_derivations={deriv} mask_sc_rounds={rounds} mask_padded_openings={openings} mask_gkr_coords={gkr} mask_salted_leaves={salts} mask_scrub_bytes={scrub} mask_scalar_groups={scal_w}/{scal_e} scalar_groups_{scal_status} seeds_made={seeds} seeds_made_{seed_status} model_keys={keys} model_keys_{key_status}"
    )
}

/// The text of the audit line (the counters read now).
fn line_text(mode: u8, pads: u64, env_set: bool, key_loaded: bool) -> String {
    format_line(
        mode,
        pads,
        DERIVATIONS.load(SeqCst),
        SC_ROUNDS.load(SeqCst),
        OPENINGS.load(SeqCst),
        GKR_COORDS.load(SeqCst),
        SALTED_LEAVES.load(SeqCst),
        SCRUB_BYTES.load(SeqCst),
        SCAL_WRITTEN.load(SeqCst),
        SCAL_EXPECTED.load(SeqCst),
        seeds_made(),
        registration(env_set, key_loaded),
        model_keys_uploaded(),
    )
}

pub fn print(env_set: bool, key_loaded: bool) {
    let mode = zkml_reduction::skel::c2p_mode();
    let off = match class_off() {
        Ok(c) => c,
        Err(e) => panic!("[MASK-AUDIT] refused {e}"),
    };
    let pads = if mode == 0 { 0 } else { pads_per_row() };
    eprintln!("{}", line_text(mode, pads, env_set, key_loaded));
    if let Some(cls) = off {
        if let Err(e) = class_off_control_check(&counters_now(), cls.name(), true, true) {
            panic!("[MASK-AUDIT] refused {e}");
        }
    }
}

/// Zero the counters (a new proof attempt).
pub fn reset() {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    for a in [&DERIVATIONS, &SC_ROUNDS, &OPENINGS, &SCAL_EXPECTED, &SCAL_WRITTEN, &GKR_COORDS, &SALTED_LEAVES, &SCRUB_BYTES] {
        a.store(0, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests: exact-count tests hold the write side; counter writes the read side.
    pub(crate) mod audit_iso_impl {
        use std::cell::{Cell, RefCell};
        use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
        static RW: RwLock<()> = RwLock::new(());
        thread_local! {
            static HOLDER: Cell<bool> = const { Cell::new(false) };
            static BYPASS: Cell<bool> = const { Cell::new(false) };
            static CLASS_OFF_OVERRIDE: RefCell<Option<Result<Option<super::super::Class>, String>>> =
                const { RefCell::new(None) };
        }
        pub(crate) struct Entry(#[allow(dead_code)] Option<RwLockReadGuard<'static, ()>>);
        pub(crate) fn entry() -> Entry {
            if HOLDER.with(|h| h.get()) || BYPASS.with(|b| b.get()) {
                return Entry(None);
            }
            Entry(Some(RW.read().unwrap_or_else(|e| e.into_inner())))
        }
        pub(crate) struct Hold(#[allow(dead_code)] RwLockWriteGuard<'static, ()>);
        pub(crate) fn hold() -> Hold {
            let g = RW.write().unwrap_or_else(|e| e.into_inner());
            HOLDER.with(|h| h.set(true));
            Hold(g)
        }
        impl Drop for Hold {
            fn drop(&mut self) {
                HOLDER.with(|h| h.set(false));
            }
        }
        pub(crate) fn bypass(on: bool) {
            BYPASS.with(|b| b.set(on));
        }
        pub(crate) struct ClassOffGuard(Option<Result<Option<super::super::Class>, String>>);
        pub(crate) fn override_class_off(
            val: Option<Result<Option<super::super::Class>, String>>,
        ) -> ClassOffGuard {
            let prev = CLASS_OFF_OVERRIDE.with(|c| std::mem::replace(&mut *c.borrow_mut(), val));
            ClassOffGuard(prev)
        }
        impl Drop for ClassOffGuard {
            fn drop(&mut self) {
                let prev = self.0.take();
                CLASS_OFF_OVERRIDE.with(|c| {
                    *c.borrow_mut() = prev;
                });
            }
        }
        pub(crate) fn class_off_override() -> Option<Result<Option<super::super::Class>, String>> {
            CLASS_OFF_OVERRIDE.with(|c| c.borrow().clone())
        }
    }

    #[test]
    fn counters_count_and_reset() {
        let _g = audit_iso::hold();
        reset();
        derivation();
        sc_rounds(5);
        padded_opening();
        assert_eq!((DERIVATIONS.load(SeqCst), SC_ROUNDS.load(SeqCst), OPENINGS.load(SeqCst)), (1, 5, 1));
        reset();
        assert_eq!(DERIVATIONS.load(SeqCst), 0);
        assert_eq!(Class::Rounds.name(), "rounds");
    }

    /// Other threads wait out a hold; control: a bypassing write lands inside it.
    #[test]
    fn audit_hold_excludes_other_threads() {
        let g = audit_iso::hold();
        reset();
        std::thread::spawn(|| {
            audit_iso::bypass(true);
            derivation();
        })
        .join()
        .expect("control thread");
        assert_eq!(DERIVATIONS.load(SeqCst), 1, "control: a write without the lock lands inside the hold");
        let (tx, rx) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            derivation();
            let _ = tx.send(());
        });
        let early = rx.recv_timeout(std::time::Duration::from_millis(1500));
        assert!(early.is_err(), "a counter write of another thread ran inside the hold");
        assert_eq!(DERIVATIONS.load(SeqCst), 1, "the held count is unchanged");
        drop(g);
        other.join().expect("other thread");
        assert!(rx.try_recv().is_ok(), "after the hold the write runs");
        eprintln!("MASK_AUDIT_HOLD control_landed=1 waited=1 after_ok=1");
    }

    #[test]
    fn scalar_group_check_fails_on_skipped_scatter() {
        assert!(scalar_groups_check(417, 417).is_ok());
        assert!(scalar_groups_check(417, 0).unwrap_err().contains("wrote 0 of 417"), "control: scatter skipped reads FAIL");
        assert!(scalar_groups_check(0, 0).is_err(), "nothing expected is not a pass");
    }

    #[test]
    fn class_off_refusals_and_names() {
        assert!(class_off_of(Some("rounds"), false, true).unwrap_err().starts_with("MASK_CLASS_OFF_NEEDS_DEV_ROW"));
        assert!(class_off_of(Some("rounds"), true, false).unwrap_err().starts_with("MASK_CLASS_OFF_NOT_PRIVATE"));
        assert!(class_off_of(Some("x"), true, true).unwrap_err().starts_with("MASK_CLASS_OFF_UNKNOWN_CLASS"));
        assert_eq!(class_off_of(Some("openings"), true, true), Ok(Some(Class::Openings)));
        assert_eq!(class_off_of(None, false, false), Ok(None));

        // Trunk FP-X-L09 failing-control matrix over all 5 switchable classes through the live
        // counter entry points, counters_check, class_off_control_check, line_text, and print.
        let _hold = audit_iso::hold();
        let emit_all = || {
            reset();
            derivation();
            sc_rounds(16);
            padded_opening();
            gkr_coords(8);
            salted_leaves(1024);
            scrubbed_bytes(4096);
        };

        {
            let _honest = audit_iso::override_class_off(Some(Ok(None)));
            emit_all();
            let snap = counters_now();
            assert_eq!(counters_check(&snap), Ok(()));
            let vac = class_off_control_check(&snap, "rounds", true, true)
                .expect_err("all-nonzero baseline must be refused as a vacuous failing control");
            assert!(vac.starts_with(NAME_MASK_CLASS_OFF_VACUOUS), "{vac}");
        }

        let cases = [
            ("derivations", "mask_derivations=0", "rounds"),
            ("rounds", "mask_sc_rounds=0", "openings"),
            ("openings", "mask_padded_openings=0", "gkr"),
            ("gkr", "mask_gkr_coords=0", "salts"),
            ("salts", "mask_salted_leaves=0", "derivations"),
        ];
        for &(cls, line_zero, other_cls) in &cases {
            let _off = audit_iso::override_class_off(Some(class_off_of(Some(cls), true, true)));
            emit_all();
            let snap = counters_now();
            assert_eq!(
                counters_check(&snap),
                Err(format!("zero_{cls}")),
                "live MASK_CLASS_OFF={cls} must fail counters_check by exact name"
            );
            assert_eq!(
                class_off_control_check(&snap, cls, true, true),
                Ok(()),
                "control gate accepts exact zero_{cls}"
            );
            let wrong = class_off_control_check(&snap, other_cls, true, true)
                .expect_err("wrong class name must fail control gate");
            assert!(wrong.starts_with(NAME_MASK_CLASS_OFF_VACUOUS), "{cls} vs {other_cls}: {wrong}");
            let line = line_text(0x07, 2048, false, false);
            assert!(line.contains(line_zero), "{cls}: missing {line_zero} in {line}");
            assert!(line.contains("mask_scrub_bytes=4096"), "{cls}: scrub never disabled: {line}");
            // Live print() succeeds when the disabled class actually stayed at 0.
            print(false, false);
        }

        // Live print() refuses a vacuous failing control where the disabled class remained nonzero.
        {
            let _honest = audit_iso::override_class_off(Some(Ok(None)));
            emit_all();
            drop(_honest);
            let _vacuous_off = audit_iso::override_class_off(Some(class_off_of(Some("rounds"), true, true)));
            let err = std::panic::catch_unwind(|| print(false, false))
                .expect_err("print() must panic when MASK_CLASS_OFF control is vacuous");
            let msg = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(msg.contains(NAME_MASK_CLASS_OFF_VACUOUS), "expected vacuous refusal, got '{msg}'");
        }

        // Non-dev / non-private / unknown-class refusals propagate through both control check and print().
        let snap = counters_now();
        assert!(
            class_off_control_check(&snap, "rounds", false, true)
                .unwrap_err()
                .starts_with("MASK_CLASS_OFF_NEEDS_DEV_ROW")
        );
        assert!(
            class_off_control_check(&snap, "rounds", true, false)
                .unwrap_err()
                .starts_with("MASK_CLASS_OFF_NOT_PRIVATE")
        );
        assert!(
            class_off_control_check(&snap, "scrub", true, true)
                .unwrap_err()
                .starts_with("MASK_CLASS_OFF_UNKNOWN_CLASS")
        );
        for (label, refused_res, want_prefix) in [
            ("DEV_ROW=0", class_off_of(Some("rounds"), false, true), "MASK_CLASS_OFF_NEEDS_DEV_ROW"),
            ("private=false", class_off_of(Some("rounds"), true, false), "MASK_CLASS_OFF_NOT_PRIVATE"),
            ("scrub", class_off_of(Some("scrub"), true, true), "MASK_CLASS_OFF_UNKNOWN_CLASS"),
        ] {
            let _refused = audit_iso::override_class_off(Some(refused_res));
            let err = std::panic::catch_unwind(|| print(false, false))
                .expect_err(&format!("print() must panic when MASK_CLASS_OFF is refused ({label})"));
            let msg = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(msg.contains(want_prefix), "{label}: expected {want_prefix} in panic '{msg}'");
        }
        reset();
    }

    /// Blocker S4: the line of 1 proof attempt from the real counting path (`c2p_gpu::note_seed`) on a
    /// fresh thread: `(fresh seeds, model keys)` drawn, then the words.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn s4_line(mode: u8, registered: bool, fresh: usize, keys: usize) -> String {
        std::thread::spawn(move || {
            use crate::c2p_gpu::{note_seed, seed_kind_counters_thread, DeviceSeedKind};
            (0..fresh).for_each(|_| note_seed(DeviceSeedKind::Fresh));
            (0..keys).for_each(|_| note_seed(DeviceSeedKind::ModelKey));
            let (f, k) = seed_kind_counters_thread();
            format_line(mode, 2048, 4, 16, 2, 8, 1024, 4096, 417, 417, f as u64, Ok(registered), k as u64)
        })
        .join()
        .expect("audit thread")
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn blocks_s4_registered_row_counts_the_fresh_seed_and_the_model_key_apart() {
        let line = s4_line(7, true, 1, 1);
        eprintln!("[BLOCKS_S4] registered honest: {line}");
        assert!(line.contains("seeds_made=1 seeds_made_PASS"), "{line}");
        assert!(line.contains("model_keys=1 model_keys_PASS"), "{line}");
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn blocks_s4_seed_and_model_key_mutants_fail_by_name() {
        let pass = |l: &str| l.contains("seeds_made_PASS") && l.contains("model_keys_PASS");
        assert!(pass(&s4_line(7, false, 1, 0)), "unregistered honest");
        assert!(pass(&s4_line(7, true, 1, 1)), "registered honest");
        let open = s4_line(0, false, 0, 0);
        assert!(open.contains("seeds_made_na") && open.contains("model_keys_na"), "{open}");
        for (what, reg, f, k, name) in [
            ("2nd fresh seed, registered", true, 2, 1, "seeds_made_FAIL (MASK_AUDIT_SEEDS_MADE"),
            ("2nd fresh seed, unregistered", false, 2, 0, "seeds_made_FAIL (MASK_AUDIT_SEEDS_MADE"),
            ("0 fresh seeds, registered", true, 0, 1, "seeds_made_FAIL (MASK_AUDIT_SEEDS_MADE"),
            ("missing key upload, registered", true, 1, 0, "model_keys_FAIL (MASK_AUDIT_MODEL_KEYS"),
            ("key upload, unregistered", false, 1, 1, "model_keys_FAIL (MASK_AUDIT_MODEL_KEYS"),
            ("2 key uploads, registered", true, 1, 2, "model_keys_FAIL (MASK_AUDIT_MODEL_KEYS"),
        ] {
            let line = s4_line(7, reg, f, k);
            assert!(line.contains(name), "{what}: {line}");
        }
    }

    /// Blocker S4 source gate: each device seed constructor of `c2p_gpu.rs` counts its own kind once
    /// (`fresh` and `from_bytes_for_test` Fresh, the model key upload `from_stage` ModelKey) and no other
    /// line counts a seed; the planted swap (ModelKey counted as Fresh) is refused by name.
    #[test]
    fn blocks_s4_seed_constructors_count_their_own_kind() {
        fn check(src: &str) -> Result<(), String> {
            let body = |name: &str| -> Result<&str, String> {
                let i = src.find(&format!("fn {name}(")).ok_or(format!("S4_SEED_KIND: no fn {name}"))?;
                let r = &src[i..];
                Ok(&r[..r.find("\n    \u{7d}\n").ok_or(format!("S4_SEED_KIND: fn {name} has no end"))?])
            };
            for (f, kind) in [("fresh", "Fresh"), ("from_bytes_for_test", "Fresh"), ("from_stage", "ModelKey")] {
                let b = body(f)?;
                if b.matches("note_seed(").count() != 1 || !b.contains(&format!("note_seed(DeviceSeedKind::{kind})")) {
                    return Err(format!("S4_SEED_KIND: fn {f} must count 1 seed of kind {kind}"));
                }
            }
            for (ffi, f) in [
                ("c2p_gpu_seed_os(", "fresh"),
                ("c2p_gpu_seed_leak_gate(", "fresh"),
                ("c2p_gpu_seed_bytes(", "from_bytes_for_test"),
                ("c2p_gpu_seed_from_bytes(", "from_stage"),
            ] {
                if src.matches(ffi).count() != 2 || !body(f)?.contains(ffi) {
                    return Err(format!("S4_SEED_KIND: FFI maker {ffi} must have 1 extern line and 1 call, in fn {f}"));
                }
            }
            let n = src.matches("note_seed(DeviceSeedKind::").count();
            if n != 3 || src.matches("SEEDS_MADE.fetch_add").count() != 1 {
                return Err(format!("S4_SEED_KIND: {n} kind counts, want 3, and 1 total counter in note_seed"));
            }
            Ok(())
        }
        let src = include_str!("../c2p_gpu.rs");
        check(src).expect("each constructor counts its own kind");
        let planted = src.replacen("note_seed(DeviceSeedKind::ModelKey);", "note_seed(DeviceSeedKind::Fresh);", 1);
        assert_ne!(planted, src);
        let e = check(&planted).unwrap_err();
        assert!(e.starts_with("S4_SEED_KIND: fn from_stage"), "CONTROL: {e}");
        let extra = src.replacen("note_seed(DeviceSeedKind::Fresh);", "note_seed(DeviceSeedKind::Fresh);\n        note_seed(DeviceSeedKind::Fresh);", 1);
        assert!(check(&extra).unwrap_err().starts_with("S4_SEED_KIND"), "CONTROL: a 2nd count in fresh");
        let ffi = src.replacen("    fn from_stage(", "    fn uncounted() { let _ = unsafe { c2p_gpu_seed_os(std::ptr::null_mut()) }; }\n    fn from_stage(", 1);
        let e = check(&ffi).unwrap_err();
        assert!(e.starts_with("S4_SEED_KIND: FFI maker c2p_gpu_seed_os("), "CONTROL: an uncounted FFI maker: {e}");
    }

    /// FF-1: the O_end call site passes the registration env and the loaded model key; the planted
    /// env-only call is refused by name.
    #[test]
    fn blocks_ff1_print_site_passes_env_and_loaded_key() {
        fn check(src: &str) -> Result<(), String> {
            let want = "mask_audit::print(std::env::var_os(registered::ENV_MR14).is_some(), st.gpu.model_seed.is_some());";
            if src.matches("mask_audit::print(").count() != 1 || !src.contains(want) {
                return Err("FF1_PRINT_SITE: v4.rs must call mask_audit::print once with the env and the loaded key".into());
            }
            Ok(())
        }
        let src = include_str!("v4.rs");
        check(src).expect("the live call site");
        let planted = src.replacen(", st.gpu.model_seed.is_some());", ", true);", 1);
        assert_ne!(planted, src);
        assert!(check(&planted).unwrap_err().starts_with("FF1_PRINT_SITE"), "CONTROL: env-only call");
    }

    /// FF-1: the registered bit agrees with the loaded key or is refused by name.
    #[test]
    fn blocks_ff1_registration_must_match_the_loaded_key() {
        assert_eq!(registration(true, true), Ok(true));
        assert_eq!(registration(false, false), Ok(false));
        for (env, key) in [(true, false), (false, true)] {
            let e = registration(env, key).unwrap_err();
            assert!(e.starts_with("MASK_AUDIT_REGISTERED"), "CONTROL env {env} key {key}: {e}");
            let l = format_line(7, 2048, 4, 16, 2, 8, 1024, 4096, 417, 417, 1, registration(env, key), u64::from(key));
            assert!(l.contains("model_keys_FAIL (MASK_AUDIT_REGISTERED"), "{l}");
        }
    }

    const FF1_CASE: &str = "BLOCKS_FF1_CASE";

    /// FF-1 child: in a fresh process (counters at 0) draw the seeds of 1 case through `note_seed`
    /// and print the live audit line (`line_text` reads the process atomics). No env: no-op.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    #[ignore = "run as a child process by blocks_ff1_live_audit_line_from_process_counters"]
    fn blocks_ff1_live_child() {
        use crate::c2p_gpu::{note_seed, seed_kind_counters, DeviceSeedKind::*};
        let Ok(case) = std::env::var(FF1_CASE) else { return };
        assert_eq!(seed_kind_counters(), (0, 0), "FF1: not a fresh process");
        let (seeds, env, key): (&[_], bool, bool) = match case.as_str() {
            "reg" => (&[Fresh, ModelKey], true, true),
            "unreg" => (&[Fresh], false, false),
            "two_fresh" => (&[Fresh, Fresh], false, false),
            "env_no_key" => (&[Fresh], true, false),
            "key_no_env" => (&[Fresh, ModelKey], false, true),
            c => panic!("FF1: unknown case {c}"),
        };
        seeds.iter().for_each(|k| note_seed(*k));
        println!("BLOCKS_FF1_LINE {case} {}", line_text(7, 2048, env, key));
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn blocks_ff1_live_audit_line_from_process_counters() {
        let exe = std::env::current_exe().expect("test exe");
        let name = format!("{}::blocks_ff1_live_child", module_path!().split_once("::").expect("crate path").1);
        for (case, words) in [
            ("reg", ["seeds_made=1 seeds_made_PASS", "model_keys=1 model_keys_PASS"]),
            ("unreg", ["seeds_made=1 seeds_made_PASS", "model_keys=0 model_keys_PASS"]),
            ("two_fresh", ["seeds_made=2 seeds_made_FAIL (MASK_AUDIT_SEEDS_MADE", "model_keys=0 model_keys_PASS"]),
            ("env_no_key", ["seeds_made=1 seeds_made_PASS", "model_keys=0 model_keys_FAIL (MASK_AUDIT_REGISTERED"]),
            ("key_no_env", ["seeds_made=1 seeds_made_PASS", "model_keys=1 model_keys_FAIL (MASK_AUDIT_REGISTERED"]),
        ] {
            let out = std::process::Command::new(&exe)
                .args([name.as_str(), "--exact", "--ignored", "--nocapture", "--test-threads=1"])
                .env(FF1_CASE, case)
                .output()
                .expect("child test");
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "FF1 child {case}: {text} {}", String::from_utf8_lossy(&out.stderr));
            let tag = format!("BLOCKS_FF1_LINE {case} ");
            // libtest prints the child's line after "test <name> ... " on the same line
            let line = text.lines().find_map(|l| l.split_once(tag.as_str()).map(|(_, r)| r)).unwrap_or_else(|| panic!("FF1 child {case}: no line: {text}"));
            eprintln!("[BLOCKS_FF1] {case}: {line}");
            for w in words {
                assert!(line.contains(w), "FF1 {case}: want {w}: {line}");
            }
        }
    }

    #[test]
    fn seeds_made_check_and_mask_audit_line_enforce_exactly_one_seed() {
        assert_eq!(seeds_made_check(7, 1), Ok(()), "honest private run draws 1 seed");
        assert_eq!(seeds_made_check(0, 0), Ok(()), "open mode draws 0 seeds");
        assert!(
            seeds_made_check(7, 0).unwrap_err().starts_with("MASK_AUDIT_SEEDS_MADE"),
            "control: 0 seeds drawn under mode 7 fails by name"
        );
        assert!(
            seeds_made_check(7, 2).unwrap_err().starts_with("MASK_AUDIT_SEEDS_MADE"),
            "control: 2 seeds drawn under mode 7 fails by name"
        );
        let ok_line = format_line(7, 2048, 4, 16, 2, 8, 1024, 4096, 417, 417, 1, Ok(false), 0);
        assert!(ok_line.contains("seeds_made=1 seeds_made_PASS"), "{ok_line}");
        assert!(ok_line.contains("hiding_mode=0x07 pads_per_row=2048"), "{ok_line}");
        let fail0 = format_line(7, 2048, 4, 16, 2, 8, 1024, 4096, 417, 417, 0, Ok(false), 0);
        assert!(fail0.contains("seeds_made=0 seeds_made_FAIL"), "{fail0}");
        let fail2 = format_line(7, 2048, 4, 16, 2, 8, 1024, 4096, 417, 417, 2, Ok(false), 0);
        assert!(fail2.contains("seeds_made=2 seeds_made_FAIL"), "{fail2}");
        let open = format_line(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Ok(false), 0);
        assert!(open.contains("seeds_made=0 seeds_made_na"), "{open}");
    }

    /// Each new counter counts, resets, and the class knob switches off gkr and salts only.
    #[test]
    fn gkr_salts_scrub_counters_count_and_reset() {
        let _g = audit_iso::hold();
        reset();
        gkr_coords(8);
        salted_leaves(1 << 10);
        scrubbed_bytes(32);
        scrubbed_bytes(4096);
        assert_eq!(GKR_COORDS.load(SeqCst), 8);
        assert_eq!(SALTED_LEAVES.load(SeqCst), 1024);
        assert_eq!(SCRUB_BYTES.load(SeqCst), 4128, "a scrub counts: control for the planted-zero fixture");
        assert!(counters_check(&counters_now()).is_err(), "3 old counters are 0: FAIL");
        reset();
        assert_eq!((GKR_COORDS.load(SeqCst), SALTED_LEAVES.load(SeqCst), SCRUB_BYTES.load(SeqCst)), (0, 0, 0));
        assert_eq!((Class::Gkr.name(), Class::Salts.name()), ("gkr", "salts"));
        assert_eq!(class_off_of(Some("gkr"), true, true), Ok(Some(Class::Gkr)));
        assert_eq!(class_off_of(Some("salts"), true, true), Ok(Some(Class::Salts)));
        assert!(
            class_off_of(Some("scrub"), true, true).unwrap_err().starts_with("MASK_CLASS_OFF_UNKNOWN_CLASS"),
            "no knob skips a scrub"
        );
    }

    /// Failing control per new counter: with the class off the counter stays 0 and A3 reads FAIL by name.
    #[test]
    fn dropped_counter_reads_fail_by_name() {
        let _g = audit_iso::hold();
        reset();
        derivation();
        sc_rounds(1);
        padded_opening();
        add_with(Some(Class::Gkr), Class::Gkr, &GKR_COORDS, 8);
        add_with(Some(Class::Salts), Class::Salts, &SALTED_LEAVES, 1024);
        scrubbed_bytes(0);
        let e = counters_check(&counters_now()).unwrap_err();
        assert_eq!(e, "zero_gkr zero_salts zero_scrub", "control: the 3 dropped counters read FAIL by name");
        add_with(None, Class::Gkr, &GKR_COORDS, 8);
        assert_eq!(counters_check(&counters_now()).unwrap_err(), "zero_salts zero_scrub");
        add_with(None, Class::Salts, &SALTED_LEAVES, 1024);
        assert_eq!(counters_check(&counters_now()).unwrap_err(), "zero_scrub");
        scrubbed_bytes(32);
        assert!(counters_check(&counters_now()).is_ok(), "all 6 above 0 passes");
        assert!(counters_check(&[]).is_err(), "no counter read is not a pass");
        for z in 0..6 {
            let mut c = counters_now();
            c[z].1 = 0;
            assert_eq!(counters_check(&c).unwrap_err(), format!("zero_{}", c[z].0));
        }
        reset();
    }

    /// The printed line carries the 3 new keys between openings and scalar groups, keeping seeds_made.
    #[test]
    fn line_has_new_keys_after_openings() {
        let _g = audit_iso::hold();
        reset();
        gkr_coords(2);
        salted_leaves(4);
        scrubbed_bytes(8);
        let l = line_text(0x07, 2048, false, false);
        for k in [
            "mask_derivations=",
            "mask_sc_rounds=",
            "mask_padded_openings=",
            "mask_gkr_coords=2",
            "mask_salted_leaves=4",
            "mask_scrub_bytes=8",
            "mask_scalar_groups=",
            "seeds_made=",
        ] {
            assert!(l.contains(k), "line lacks {k}: {l}");
        }
        assert!(l.find("mask_padded_openings=").unwrap() < l.find("mask_gkr_coords=").unwrap());
        assert!(l.find("mask_scrub_bytes=").unwrap() < l.find("mask_scalar_groups=").unwrap());
        assert!(l.find("mask_scalar_groups=").unwrap() < l.find("seeds_made=").unwrap());
        reset();
    }
}

#[cfg(test)]
pub(crate) use tests::audit_iso_impl as audit_iso;
