/// `Y`: the lookup columns of the registration (`R_A`: `a'` and the multiplicities).
pub const ORACLE_REG_Y: u32 = 8;
/// `H_0`: the first helper oracle of the registration (`R_H`; route B `R_H0`).
pub const ORACLE_REG_H0: u32 = 9;
/// `H_1` (route B).
pub const ORACLE_REG_H1: u32 = 10;
/// `H_2` (route B).
pub const ORACLE_REG_H2: u32 = 11;

pub const ORACLE_REG_Z: u32 = 12;
/// The mask oracle of the range opening of a registration (C2' mode 7).
pub const ORACLE_REG_MASK_RANGE: u32 = 13;
/// The mask oracle of the norm opening of a registration (C2' mode 7).
pub const ORACLE_REG_MASK_NORM: u32 = 14;

/// Every oracle id of the registration namespace that an inference proof must not name.
pub const REGISTRATION_ORACLES: [u32; 7] =
    [ORACLE_REG_Y, ORACLE_REG_H0, ORACLE_REG_H1, ORACLE_REG_H2, ORACLE_REG_Z, ORACLE_REG_MASK_RANGE, ORACLE_REG_MASK_NORM];

/// Refusal name: the proof-end opening `O_end` names `Y` or `H`.
pub const NAME_C10_END: &str = "C-10: proof-end opening names a registration oracle (Y or H)";
/// Refusal name: a layer opening or claim names `Y` or `H`.
pub const NAME_C10_LAYER: &str = "C-10: layer opening or claim names a registration oracle (Y or H)";

/// Does `oracle` name `Y` or `H`?
#[inline]
pub fn names_registration_oracle(oracle: u32) -> bool {
    REGISTRATION_ORACLES.contains(&oracle)
}

/// The guard over an explicit oracle table. [`check`] passes [`REGISTRATION_ORACLES`];
/// the removal control of the composed test passes an empty table (the guard removed).
#[doc(hidden)]
#[inline]
pub fn check_in(table: &[u32], is_end: bool, oracle: u32) -> Result<(), &'static str> {
    if table.contains(&oracle) {
        return Err(if is_end { NAME_C10_END } else { NAME_C10_LAYER });
    }
    Ok(())
}

/// Hook invoked from `c2p_verify::verify::schedule_in` before any transcript
/// event, and from `OpenLedger::claim`. `Err(name)` for `Y` or `H`, `Ok` for
/// every other id (inert).
#[inline]
pub fn check(is_end: bool, oracle: u32) -> Result<(), &'static str> {
    check_in(&REGISTRATION_ORACLES, is_end, oracle)
}
