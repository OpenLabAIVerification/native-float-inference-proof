use super::verify::{pad_coeffs_of, rule, Rule, MODE_H1K3E, ORACLE_MODEL, ZK_PAD_COEFFS_E, ZK_PAD_COEFFS_MODEL};

/// Least pad count per data row under mode 7.
pub const PAD_FLOOR_E: u64 = 2048;
/// Queries of a layer opening (C2', spec v1.4.6). The pads must exceed them.
pub const OPENING_QUERIES: u64 = 809;
/// Refusal name of a mode-7 pad count below [`PAD_FLOOR_E`].
pub const NAME_PAD_BELOW_FLOOR: &str = "hiding pad count below 2048 (256 and 512 pads refused)";

// A build with a smaller pad constant does not compile.
const _: () = assert!(ZK_PAD_COEFFS_E >= PAD_FLOOR_E && ZK_PAD_COEFFS_E > OPENING_QUERIES);
const _: () = assert!(ZK_PAD_COEFFS_MODEL >= ZK_PAD_COEFFS_E);
const _: () = assert!(super::super::c2p::pcs::ZK_PAD_COEFFS_E as u64 >= PAD_FLOOR_E);

/// Refusal name of a pad count or hiding mode at the exact byte `0xF6` that
/// differs from the fixed form (mode 7, 2,048 pads, 2^19 for the model).
pub const NAME_PAD_V6ZK: &str = "hiding pad count differs from the fixed count at statement 0xF6 (256 and 512 pads refused)";
/// Refusal name of a non-hiding or mode-3 opening at the exact byte `0xF6`.
pub const NAME_PAD_V6ZK_MODE: &str = "opening mode at statement 0xF6 is not hiding mode 7";

/// The pad count the verifier derives for data oracle `oracle` at `0xF6`.
pub const fn v6zk_pad_coeffs(oracle: u32) -> u64 {
    if oracle == ORACLE_MODEL { ZK_PAD_COEFFS_MODEL } else { ZK_PAD_COEFFS_E }
}

pub(crate) fn check_at_core(
    applies: &dyn Fn(u8) -> bool,
    stmt: u8,
    mode: u8,
    oracle: u32,
    pad_coeffs: u64,
) -> Result<(), &'static str> {
    if !applies(stmt) {
        return Ok(());
    }
    if mode != MODE_H1K3E {
        return Err(NAME_PAD_V6ZK_MODE);
    }
    if pad_coeffs != v6zk_pad_coeffs(oracle) {
        return Err(NAME_PAD_V6ZK);
    }
    Ok(())
}

/// CC-07 at the exact byte `0xF6` (`is_v6zk`), and at no other byte. At
/// `0xF6` every data oracle is hiding mode 7 with exactly 2,048 pads (2^19
/// for the model oracle): 256, 512 and every other count is refused by name
/// before any transcript event. At `0x04`, `0xF4`, `0xF5` and every other
/// byte this returns `Ok(())` and reads nothing, so the pad paths of those
/// bytes and the goldens do not move. The statement byte is not inside the
/// C2' `Statement`, so the call site is the S0b-Z hook of
/// `skel::full::c2p_hiding_floor_at`, not `verify::schedule_in`.
pub fn check_at(stmt: u8, mode: u8, oracle: u32, pad_coeffs: u64) -> Result<(), &'static str> {
    check_at_core(&zkml_verifier::fasr_next::is_v6zk, stmt, mode, oracle, pad_coeffs)
}

/// Hook invoked from `c2p_verify::verify::schedule_in` for each hiding data
/// oracle before any transcript event. `pad_coeffs` is the count the verifier
/// is about to use for `oracle`.
///
/// Test builds only: the `PadSlotE` knock-out rule (256-pad control rows of
/// `c2p_verify/tests.rs`) also switches this policy off, so the removal
/// control stays one switch. `rule` is always true outside test builds.
#[inline]
pub fn check(mode: u8, oracle: u32, pad_coeffs: u64) -> Result<(), &'static str> {
    if mode != MODE_H1K3E || !rule(Rule::PadSlotE) {
        return Ok(());
    }
    let _ = oracle;
    if pad_coeffs < PAD_FLOOR_E {
        return Err(NAME_PAD_BELOW_FLOOR);
    }
    Ok(())
}
