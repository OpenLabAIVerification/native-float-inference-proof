//! The version-4 SiLU swap (spec 11.2): the gate cast's 2nd pushforward meets
//! `SILU_code`, the 256-row table in fp8 CODE order, in place of the port's
//! SiLU lookup. Prover side; the verifier's table is the statement's.

use ark_ff::Field;

use super::cast_exact::LayerStmt;
use super::field::{embed_i128, B};
use zkml_verifier::fasr_next::{cast_kind, STMT_V4};

/// `rank(c)`: the digest order puts the negative codes first (11.2 (c)).
pub fn rank_of_code(c: usize) -> usize {
    assert!(c < 256, "fp8 code out of range");
    if c < 0x80 { c + 128 } else { 255 - c }
}

pub fn silu_rank_table() -> Vec<B> {
    use crate::fp8::{Fp8, Fp8Grid};
    let inv = B::from(1024u64).inverse().expect("2^10 is invertible");
    (0..256)
        .map(|i| {
            let x = crate::resident::mlp::sound::fp8_of_rank(i).dequantize();
            let y = Fp8::quantize_on(Fp8Grid::Ocp448, crate::stark::mlp::base::silu_ref(x));
            let a10 = y.dequantize() * 1024.0;
            assert_eq!(a10, a10.trunc(), "a grid value is a multiple of 2^-10");
            embed_i128(a10 as i128) * inv
        })
        .collect()
}

pub fn silu_code_table() -> Vec<B> {
    let r = silu_rank_table();
    (0..256).map(|c| r[rank_of_code(c)]).collect()
}

/// Cast `i` is a version-4 gate: its 2nd pushforward meets `SILU_code`.
pub fn is_silu_gate(st: &LayerStmt, i: usize) -> bool {
    zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4 && st.casts[i].p.kind == cast_kind::GATE
}

/// The X7 column in the `VAL` place of cast `i`: `SILU_code` at a version-4
/// gate, the table's `VAL` elsewhere.
pub fn x7_val_col(st: &LayerStmt, i: usize) -> Vec<B> {
    if is_silu_gate(st, i) { silu_code_table() } else { st.casts[i].table.col_val() }
}
