//! `G-EW-F` (CC-53 half, Z3B): the per-proof verifier guard that holds every
//! leaf frac of the statement to the F-1 table at the DEV byte `0xF6`.
//!
//! At versions 3 and 4 the 1,330 weight fracs are public statement values fitted
//! to the weights. At `0xF6` each is a constant of the architecture, 1 per tensor
//! kind (`frac_table_v6.rs`). This guard refuses, by name, a statement or an
//! expectation file that carries any other value: a prover that moves a frac
//! moves what the committed integers denote.
//!
//! **Keying.** Every check keys on the exact byte `0xF6` (`is_v6zk`). It never
//! reads `base_version`, `is_part_f` or `is_c1b`: those are true or return 4 at
//! `0x04`, `0xF4` and `0xF5`, where this guard must not act (T-MX94-1 pattern).
//! At every other byte each function returns `Ok(())` and reads nothing, so the
//! goldens of `0x04`, `0xF4` and `0xF5` do not move. The hooks that call this
//! file at `0xF6` belong to S0b-Z; the statement screen still refuses `0xF6`.
//!
//! **Replaced check (R-201).** The comparison `want != got` of
//! `expectation::leaf_check::check_layer_leaves` compares a statement with a
//! file the auditor built from the weights. At `0xF6` the auditor reads no
//! weight to set a frac, so that comparison is replaced by a comparison with
//! the table constants (this file) and an absent frac field in the file. The
//! failing controls are in the tests below: a guard keyed on `base_version`
//! fails the inertness sweep, and a removed guard accepts every override.

use crate::fasr_next::is_v6zk;
use crate::frac_table_v6::{
    FRAC_DOWN, FRAC_EMB_BF16, FRAC_GATE, FRAC_K, FRAC_O, FRAC_Q, FRAC_UNEMB, FRAC_UP, FRAC_V,
};
use crate::sound_inference::LeafFracs;

/// Refusal: a frac field exists on the wire or in the expectation file.
pub const NAME_FRAC_FIELD_PRESENT: &str = "frac field present at statement 0xF6";
/// Refusal: a statement frac differs from the F-1 table (a weight-derived value).
pub const NAME_FRAC_OVERRIDE: &str = "weight-derived frac override at statement 0xF6";
/// Refusal: the declared `mlp.h_op` frac differs from the registered class constant.
pub const NAME_H_OP_CLASS: &str = "mlp.h_op fraction differs from the registered class constant";
/// Refusal (CC-70): the declared `mlp.h_lo` (or `mlp.h_op_s`) differs from the class constant.
pub const NAME_H_LO_CLASS: &str = "mlp.h_lo fraction differs from the registered class constant";
/// Refusal (CC-70): the declared `mlp.out` frac differs from the class constant.
pub const NAME_MLP_OUT_CLASS: &str = "mlp.out fraction differs from the registered class constant";

/// CC-70 rows of 1 layer at exact `0xF6`: `h_op`, `h_s` (`mlp.h_op_s`) and `out` must be the class
/// constants 44, 26 and 44; each by its own name. Other bytes: `Ok`.
pub fn check_b1_class_rows(stmt: u8, l: usize, h_op: u32, h_s: u32, out: u32) -> Result<(), String> {
    use crate::frac_table_v6::{FRAC_H_OP, FRAC_H_OP_S_V6, FRAC_MLP_OUT_V6};
    check_h_op_class(stmt, l, h_op, FRAC_H_OP)?;
    if applies(stmt) && h_s != FRAC_H_OP_S_V6 {
        return Err(format!("{NAME_H_LO_CLASS}: layers[{l}].h_op_s is {h_s}, class constant {FRAC_H_OP_S_V6}"));
    }
    if applies(stmt) && out != FRAC_MLP_OUT_V6 {
        return Err(format!("{NAME_MLP_OUT_CLASS}: layers[{l}].out is {out}, class constant {FRAC_MLP_OUT_V6}"));
    }
    Ok(())
}

/// True iff this guard acts at `stmt`: the exact byte `0xF6` and no other.
pub fn applies(stmt: u8) -> bool {
    is_v6zk(stmt)
}

fn frac_field_core(applies: &dyn Fn(u8) -> bool, stmt: u8, present: bool) -> Result<(), String> {
    if applies(stmt) && present {
        return Err(NAME_FRAC_FIELD_PRESENT.to_string());
    }
    Ok(())
}

fn leaves_core(
    applies: &dyn Fn(u8) -> bool,
    stmt: u8,
    l: usize,
    got: &LeafFracs,
    n_q: usize,
    n_kv: usize,
) -> Result<(), String> {
    if !applies(stmt) {
        return Ok(());
    }
    let over = |what: String, got: u32, want: u32| -> Result<(), String> {
        Err(format!("{NAME_FRAC_OVERRIDE}: layers[{l}].{what} is {got}, F-1 table {want}"))
    };
    let shape = |what: &str, got_len: usize, want_len: usize| -> Result<(), String> {
        if got_len != want_len {
            return Err(format!(
                "{NAME_FRAC_OVERRIDE}: layers[{l}].{what} has {got_len} frac(s), shape needs {want_len}"
            ));
        }
        Ok(())
    };
    shape("wq", got.wq.len(), n_q)?;
    shape("wo", got.wo.len(), n_q)?;
    shape("wk", got.wk.len(), n_kv)?;
    shape("wv", got.wv.len(), n_kv)?;
    for (name, v, want) in [
        ("wq", &got.wq, FRAC_Q),
        ("wo", &got.wo, FRAC_O),
        ("wk", &got.wk, FRAC_K),
        ("wv", &got.wv, FRAC_V),
    ] {
        if let Some((h, &f)) = v.iter().enumerate().find(|(_, f)| **f != want) {
            return over(format!("{name}[{h}]"), f, want);
        }
    }
    for (name, f, want) in [
        ("gate", got.gate, FRAC_GATE),
        ("up", got.up, FRAC_UP),
        ("down", got.down, FRAC_DOWN),
    ] {
        if f != want {
            return over(name.to_string(), f, want);
        }
    }
    Ok(())
}

/// Refuse a frac field that exists on the wire or in the expectation file.
pub fn check_frac_field_absent(stmt: u8, present: bool) -> Result<(), String> {
    frac_field_core(&applies, stmt, present)
}

/// One layer's statement `LeafFracs` must be the F-1 constants for `(n_q, n_kv)` heads.
pub fn check_layer_leaves(
    stmt: u8,
    l: usize,
    got: &LeafFracs,
    n_q: usize,
    n_kv: usize,
) -> Result<(), String> {
    leaves_core(&applies, stmt, l, got, n_q, n_kv)
}

/// The statement `x0_frac` must be the BF16 embedding constant (`7 - FTZ_EXP`).
pub fn check_x0_frac(stmt: u8, got: u32) -> Result<(), String> {
    if applies(stmt) && got != FRAC_EMB_BF16 {
        return Err(format!("{NAME_FRAC_OVERRIDE}: x0_frac is {got}, F-1 table {FRAC_EMB_BF16}"));
    }
    Ok(())
}

/// The statement `w_unemb_frac` must be the F-1 unembedding constant.
pub fn check_unemb_frac(stmt: u8, got: u32) -> Result<(), String> {
    if applies(stmt) && got != FRAC_UNEMB {
        return Err(format!("{NAME_FRAC_OVERRIDE}: w_unemb_frac is {got}, F-1 table {FRAC_UNEMB}"));
    }
    Ok(())
}

/// The declared `mlp.h_op` frac must equal the registered class constant `class_const`
/// (EWREG text 3.2: `F_H`, 39 or 40, owed to OI-14; the caller passes the ruled value).
/// A value 1 above or 1 below is refused.
pub fn check_h_op_class(stmt: u8, l: usize, declared: u32, class_const: u32) -> Result<(), String> {
    if applies(stmt) && declared != class_const {
        return Err(format!(
            "{NAME_H_OP_CLASS}: layers[{l}].h_op is {declared}, class constant {class_const}"
        ));
    }
    Ok(())
}

/// All frac checks of one statement in 1 call: `x0_frac`, `w_unemb_frac` and every layer.
pub fn check_statement_fracs(
    stmt: u8,
    n_q: usize,
    n_kv: usize,
    x0_frac: u32,
    w_unemb_frac: u32,
    layers: &[LeafFracs],
) -> Result<(), String> {
    check_x0_frac(stmt, x0_frac)?;
    check_unemb_frac(stmt, w_unemb_frac)?;
    for (l, leaves) in layers.iter().enumerate() {
        check_layer_leaves(stmt, l, leaves, n_q, n_kv)?;
    }
    Ok(())
}
