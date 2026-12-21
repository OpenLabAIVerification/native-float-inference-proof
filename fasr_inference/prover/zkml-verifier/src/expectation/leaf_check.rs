//! Leaf-exponent comparison and serialization helpers for `ModelExpectation`.
//!
//! Pure move from `expectation.rs` (Seam S0Z; owned by lane Z3B for F-1 fixed
//! frac checks at `0xF6`).

use crate::ew_guard;
use crate::fasr_next::is_v6zk;
use crate::sound_inference::LeafFracs;
use crate::wire::{Reader, WireError};

/// Compare pinned `x0_frac` against the statement's value.
pub(crate) fn check_x0_frac(want: u32, got: u32) -> Result<(), String> {
    if got != want {
        return Err(format!("x0_frac: expectation {want}, statement {got}"));
    }
    Ok(())
}

/// Compare pinned `w_unemb_frac` against the statement's value.
pub(crate) fn check_unemb_frac(want: u32, got: u32) -> Result<(), String> {
    if got != want {
        return Err(format!("w_unemb_frac: expectation {want}, statement {got}"));
    }
    Ok(())
}

/// Compare one layer's pinned `LeafFracs` against the statement's value.
pub(crate) fn check_layer_leaves(l: usize, want: &LeafFracs, got: &LeafFracs) -> Result<(), String> {
    if want != got {
        return Err(format!(
            "layers[{l}].leaves: expectation {want:?}, statement {got:?}"
        ));
    }
    Ok(())
}

/// Serialize one layer's `LeafFracs` into an expectation buffer.
pub(crate) fn put_layer_leaves(w: &mut Vec<u8>, leaves: &LeafFracs) {
    leaves.put(w);
}

/// Deserialize one layer's `LeafFracs` from an expectation buffer.
pub(crate) fn get_layer_leaves(r: &mut Reader<'_>) -> Result<LeafFracs, WireError> {
    LeafFracs::get(r)
}

// ---------------------------------------------------------------------------
// F-1 fixed fracs at the DEV byte `0xF6` (Z3B, CC-51/CC-53). The functions above
// are unchanged and stay the only path at `0x04`, `0xF4` and `0xF5`. The `_at`
// functions below key on the exact byte `0xF6` and delegate to the functions
// above at every other byte, so those bytes are bit-identical (same `Ok`, same
// error text). S0b-Z owns the call sites in `expectation/mod.rs`.
// ---------------------------------------------------------------------------

/// The in-file value that means "this expectation carries no frac" for `x0_frac` and
/// `w_unemb_frac` at `0xF6`. The wire layout is unchanged (`EXPECT_VERSION` stays 8), so
/// "absent" is the zero value. F-1 has no zero frac, so the value cannot be a real pin.
pub const ABSENT_FRAC: u32 = 0;

/// The pinned `x0_frac` or `w_unemb_frac` of an expectation at `stmt`: `None` when the file
/// carries the absent value at `0xF6`, else the stored value. At every other byte always `Some`.
pub fn pinned_frac(stmt: u8, stored: u32) -> Option<u32> {
    if is_v6zk(stmt) && stored == ABSENT_FRAC { None } else { Some(stored) }
}

/// The pinned `LeafFracs` of one expectation layer at `stmt`: `None` when the file carries the
/// empty value at `0xF6`, else the stored value. At every other byte always `Some`.
pub fn pinned_leaves(stmt: u8, stored: &LeafFracs) -> Option<&LeafFracs> {
    if is_v6zk(stmt) && *stored == LeafFracs::default() { None } else { Some(stored) }
}

/// The per-layer value a `0xF6` expectation file stores for "no `LeafFracs`".
pub fn absent_leaves(n_layers: usize) -> Vec<LeafFracs> {
    vec![LeafFracs::default(); n_layers]
}

/// `check_x0_frac` at statement byte `stmt`. At `0xF6` the expectation file must carry NO
/// `x0_frac` (`want` is `None`) and the statement value must be the F-1 embedding constant.
pub fn check_x0_frac_at(stmt: u8, want: Option<u32>, got: u32) -> Result<(), String> {
    if is_v6zk(stmt) {
        ew_guard::check_frac_field_absent(stmt, want.is_some())?;
        return ew_guard::check_x0_frac(stmt, got);
    }
    match want {
        Some(w) => check_x0_frac(w, got),
        None => Err("x0_frac: expectation carries no value".to_string()),
    }
}

/// `check_unemb_frac` at statement byte `stmt` (same rule as [`check_x0_frac_at`]).
pub fn check_unemb_frac_at(stmt: u8, want: Option<u32>, got: u32) -> Result<(), String> {
    if is_v6zk(stmt) {
        ew_guard::check_frac_field_absent(stmt, want.is_some())?;
        return ew_guard::check_unemb_frac(stmt, got);
    }
    match want {
        Some(w) => check_unemb_frac(w, got),
        None => Err("w_unemb_frac: expectation carries no value".to_string()),
    }
}

/// `check_layer_leaves` at statement byte `stmt`. At `0xF6` the expectation layer must carry NO
/// `LeafFracs` (`want` is `None`) and the statement leaves must be the F-1 constants for
/// `(n_q, n_kv)` heads (G-EW-F).
pub fn check_layer_leaves_at(
    stmt: u8,
    l: usize,
    want: Option<&LeafFracs>,
    got: &LeafFracs,
    n_q: usize,
    n_kv: usize,
) -> Result<(), String> {
    if is_v6zk(stmt) {
        ew_guard::check_frac_field_absent(stmt, want.is_some())?;
        return ew_guard::check_layer_leaves(stmt, l, got, n_q, n_kv);
    }
    match want {
        Some(w) => check_layer_leaves(l, w, got),
        None => Err(format!("layers[{l}].leaves: expectation carries no value")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::{STMT_DEV, STMT_DEV_C1B};
    use crate::frac_table_v6::{FRAC_EMB_BF16, FRAC_UNEMB, fixed_layer_leaves};

    fn fitted(base: u32) -> LeafFracs {
        LeafFracs {
            wq: vec![base; 32],
            wo: vec![base; 32],
            wk: vec![base; 8],
            wv: vec![base + 2; 8],
            gate: base + 1,
            up: base + 2,
            down: base - 1,
        }
    }

    /// 0x04, 0xF4, 0xF5 and every other non-F6 byte: the `_at` result (value and text) EQUALS
    /// the unchanged function, for an equal pair, an unequal pair and a missing expectation.
    #[test]
    fn non_f6_bytes_are_bit_identical_to_the_old_checks() {
        let (a, b) = (fitted(19), fitted(20));
        for stmt in (0u8..=255).filter(|&s| !is_v6zk(s)) {
            assert_eq!(check_layer_leaves_at(stmt, 3, Some(&a), &a, 32, 8), check_layer_leaves(3, &a, &a));
            assert_eq!(check_layer_leaves_at(stmt, 3, Some(&a), &b, 32, 8), check_layer_leaves(3, &a, &b));
            assert_eq!(check_x0_frac_at(stmt, Some(7), 7), check_x0_frac(7, 7));
            assert_eq!(check_x0_frac_at(stmt, Some(7), 8), check_x0_frac(7, 8));
            assert_eq!(check_unemb_frac_at(stmt, Some(18), 18), check_unemb_frac(18, 18));
            assert_eq!(check_unemb_frac_at(stmt, Some(18), 19), check_unemb_frac(18, 19));
        }
        for stmt in [0x04u8, STMT_DEV, STMT_DEV_C1B] {
            assert!(check_layer_leaves_at(stmt, 0, Some(&a), &a, 32, 8).is_ok());
            // The fitted statement is ACCEPTED here: version-4 behavior did not move.
            assert!(check_layer_leaves_at(stmt, 0, Some(&b), &b, 32, 8).is_ok());
            assert!(check_layer_leaves_at(stmt, 0, None, &a, 32, 8).is_err());
        }
    }

    /// 0xF6 and 0xF7: F-1 statement accepted with no frac field; a file with a frac field, and a
    /// statement with any other frac, refused by name. Honest + removal control.
    #[test]
    fn f6_accepts_f1_and_refuses_frac_fields_and_overrides() {
        let f1 = fixed_layer_leaves(32, 8);
        let fit = fitted(18); // fitted(19) IS the F-1 table, so shift it
        for ver in [0xF6u8, 0xF7] {
            assert_eq!(check_layer_leaves_at(ver, 0, None, &f1, 32, 8), Ok(()));
            assert_eq!(check_x0_frac_at(ver, None, FRAC_EMB_BF16), Ok(()));
            assert_eq!(check_unemb_frac_at(ver, None, FRAC_UNEMB), Ok(()));
            // Frac field present in the expectation file.
            assert_eq!(
                check_layer_leaves_at(ver, 0, Some(&f1), &f1, 32, 8).unwrap_err(),
                ew_guard::NAME_FRAC_FIELD_PRESENT
            );
            assert_eq!(
                check_x0_frac_at(ver, Some(FRAC_EMB_BF16), FRAC_EMB_BF16).unwrap_err(),
                ew_guard::NAME_FRAC_FIELD_PRESENT
            );
            assert_eq!(
                check_unemb_frac_at(ver, Some(FRAC_UNEMB), FRAC_UNEMB).unwrap_err(),
                ew_guard::NAME_FRAC_FIELD_PRESENT
            );
            // Statement carries a fitted (weight-derived) value.
            assert!(check_layer_leaves_at(ver, 1, None, &fit, 32, 8)
                .unwrap_err()
                .starts_with(ew_guard::NAME_FRAC_OVERRIDE));
            assert!(check_x0_frac_at(ver, None, FRAC_EMB_BF16 + 1)
                .unwrap_err()
                .starts_with(ew_guard::NAME_FRAC_OVERRIDE));
            assert!(check_unemb_frac_at(ver, None, FRAC_UNEMB - 1)
                .unwrap_err()
                .starts_with(ew_guard::NAME_FRAC_OVERRIDE));
        }
        // The old comparison (`want == got`) would have accepted a fitted pair at 0xF6/0xF7:
        // it is the check this replaces (R-201 control).
        assert!(check_layer_leaves(1, &fit, &fit).is_ok());
    }

    /// The "no frac in the file" value is read as absent at `0xF6` and `0xF7` (256-byte sweep); a
    /// real value always pins. A `base_version == 4` key would also read it as absent at `0x04`.
    #[test]
    fn the_absent_encoding_is_read_only_at_0xf6() {
        for b in 0..=255u8 {
            assert_eq!(pinned_frac(b, ABSENT_FRAC).is_none(), is_v6zk(b), "byte {b:#04x}");
            assert_eq!(pinned_leaves(b, &LeafFracs::default()).is_none(), is_v6zk(b), "byte {b:#04x}");
            assert_eq!(pinned_frac(b, 18), Some(18));
            assert!(pinned_leaves(b, &fitted(19)).is_some());
        }
        let keyed_wrong = |b: u8| crate::fasr_next::base_version(b) == 4;
        assert!(keyed_wrong(0x04) && keyed_wrong(STMT_DEV) && keyed_wrong(0xF6), "it engages at 0x04");
        assert_eq!(absent_leaves(3), vec![LeafFracs::default(); 3]);
    }
}
