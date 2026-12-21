//! Leaf-exponent derivation for `zkml_expect_from_model`.
//!
//! Pure move from `src/bin/zkml_expect_from_model.rs` (Seam S0Z; owned by lane
//! Z3B for F-1 fixed fracs at `0xF6`).

use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::resident::model::sound::layer_leaf_fracs;
use zkml_proto::toy_model::ToyModel;
use zkml_verifier::sound_inference::LeafFracs;

/// Derive per-layer `LeafFracs` off the model's own weights.
pub fn layer_leaves(m: &ToyModel) -> Vec<LeafFracs> {

    let no_rows: Vec<Vec<B>> = vec![Vec::new(); m.dims.n_layers];
    m.layer_weights(&no_rows, &no_rows)
        .iter()
        .map(|w| zkml_proto::verifier_boundary::leaves_out(&layer_leaf_fracs(w)))
        .collect()
}

/// Read `x0_frac` off the model.
pub fn x0_frac(m: &ToyModel) -> u32 {
    m.x0_frac
}

/// Read the unembedding leaf exponent off the auditor's own weights.
pub fn w_unemb_frac(m: &ToyModel) -> u32 {
    zkml_proto::scale::leaf_frac(&m.w_unemb)
        .expect("the fp8 unembedding is a bounded dyadic leaf")
        .get()
}

// ---------------------------------------------------------------------------
// F-1 at the DEV byte `0xF6` (Z3B, CC-51). The functions above are unchanged and
// are the only path at `0x04`, `0xF4` and `0xF5`. At `0xF6` the auditor reads NO
// weight to set a frac (E-25 (1)(f)(i)) and writes NO frac field: the `_at`
// functions return `None` and never call `derive`. `zkml_expect_from_model.rs` calls
// them (LIVE_F1_F7) and writes the in-file "absent" value (`leaf_check::ABSENT_FRAC`,
// `absent_leaves`) with the wire layout unchanged. Exact byte `0xF6` only (never
// `base_version`).
// ---------------------------------------------------------------------------

use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::frac_table_v6::{F1RangeViolation, check_layer_scales_within_f1};

/// The per-layer leaf fracs to pin in the expectation at `stmt`: `None` at `0xF6` (no weight read,
/// no frac field), the fitted values everywhere else.
pub fn layer_leaves_at(stmt: u8, derive: impl FnOnce() -> Vec<LeafFracs>) -> Option<Vec<LeafFracs>> {
    if is_v6zk(stmt) { None } else { Some(derive()) }
}

/// `x0_frac` to pin at `stmt`: `None` at `0xF6`.
pub fn x0_frac_at(stmt: u8, derive: impl FnOnce() -> u32) -> Option<u32> {
    if is_v6zk(stmt) { None } else { Some(derive()) }
}

/// `w_unemb_frac` to pin at `stmt`: `None` at `0xF6`.
pub fn w_unemb_frac_at(stmt: u8, derive: impl FnOnce() -> u32) -> Option<u32> {
    if is_v6zk(stmt) { None } else { Some(derive()) }
}

/// The 7 per-layer export scales of the model, `wq wk wv wo gate up down` per layer.
pub fn scale_rows(m: &ToyModel) -> Vec<[i32; 7]> {
    m.layers
        .iter()
        .map(|l| {
            let s = &l.scales;
            [s.wq, s.wk, s.wv, s.wo, s.gate, s.up, s.down]
        })
        .collect()
}

/// F-1 range check of the layer scales at `0xF6` (the clear form of R-WRANGE's range: a weight set
/// outside the table does not register). `Ok` at every other byte; reads nothing there.
pub fn f1_scale_check_at(stmt: u8, rows: impl FnOnce() -> Vec<[i32; 7]>) -> Result<(), F1RangeViolation> {
    if is_v6zk(stmt) { check_layer_scales_within_f1(&rows()) } else { Ok(()) }
}

/// F-1 range check of the unembedding at `0xF6`: the tool holds the (already descaled) field
/// tensor and no header scale, so the check is representability at the fixed frac: a leaf frac
/// above `FRAC_UNEMB` means the weights are not integers at the table frac, and the set does not
/// register. Reads the weights ONLY here, to refuse; the value is never pinned. `Ok` and no read
/// at every other byte.
pub fn unemb_within_f1_at(stmt: u8, fitted: impl FnOnce() -> u32) -> Result<(), String> {
    if !is_v6zk(stmt) {
        return Ok(());
    }
    let f = fitted();
    if f > zkml_verifier::frac_table_v6::FRAC_UNEMB {
        return Err(format!(
            "{}: unemb leaf frac {f} above F-1 {}",
            zkml_verifier::frac_table_v6::NAME_SCALE_OUT_OF_TABLE,
            zkml_verifier::frac_table_v6::FRAC_UNEMB
        ));
    }
    Ok(())
}
