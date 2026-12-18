//! Fixed fraction table F-1 for statement version 6 full-ZK (`0xF6`).
//!
//! Replaces the 1,330 per-tensor fitted leaf fracs with one fixed frac per
//! weight tensor kind (E-25 (1)(f)(iv), D28 form 2a, margin 0) and four fixed
//! activation/declared site fracs (CC-52). The weight table is inert at statement versions
//! `0x04`, `0xF4`, and `0xF5`. The T-FMAX site screen (`check_site_fracs_core`, called by the verifier boundary) acts at `0xF4` and
//! `0xF6` only: it refuses a declared `num`, `av` or `x3` frac above its constant, and changes no
//! honest proof byte (an honest row declares exactly the constant).

use crate::sound_inference::{DeclaredFracs, LeafFracs};

/// Maximum finite OCP E4M3 FP8 magnitude (`448 = 1.75 * 2^8`).
pub const FP8_E4M3_MAX: u64 = 448;
/// Shift for the smallest OCP E4M3 FP8 subnormal quantum (`2^-9`).
pub const FP8_E4M3_SUB_SHIFT: u32 = 9;

/// Fixed leaf fracs per weight tensor kind (D28 / E-25 (1)(f)(iv), `f_k = 9 + s_max`).
pub const FRAC_Q: u32 = 19;
pub const FRAC_K: u32 = 19;
pub const FRAC_V: u32 = 21;
pub const FRAC_O: u32 = 19;
pub const FRAC_GATE: u32 = 20;
pub const FRAC_UP: u32 = 21;
pub const FRAC_DOWN: u32 = 18;
pub const FRAC_EMBED: u32 = 18;
/// The BF16 embedding (kind `EmbBf16`): `7 - FTZ_EXP`, pinned by a test of the root crate.
pub const FRAC_EMB_BF16: u32 = 21;
pub const FRAC_UNEMB: u32 = 18;

/// Fixed activation and declared site fracs (CC-52).
pub const FRAC_AVN: u32 = 25;
pub const FRAC_NUM: u32 = 9;
pub const FRAC_AV: u32 = 9;
pub const FRAC_X3: u32 = 21;

/// Fixed row-scale frac (E-15 (3), E-25 (1)(f)(ii)).
pub const FRAC_ROWSCALE: u32 = 14;

/// The nine weight tensor kinds pinned by the F-1 table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightKind {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
    Embed,
    Unemb,
}

/// Exact D28 / E-25 (1)(f)(iv) specification for one weight tensor kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightKindSpec {
    pub kind: WeightKind,

    pub s_min: u32,

    pub s_max: u32,
    /// Fixed leaf frac `f_k = 9 + s_max`.
    pub frac: u32,
    /// Integer magnitude cap `M_k = 448 << (9 + (s_max - s_min))`.
    pub max_abs: u64,
    /// Unsigned bit-width of `M_k`: `bits_k = 18 + (s_max - s_min)`.
    pub bits: u32,
}

impl WeightKindSpec {
    const fn new(kind: WeightKind, s_min: u32, s_max: u32) -> Self {
        let d_max = s_max - s_min;
        Self {
            kind,
            s_min,
            s_max,
            frac: FP8_E4M3_SUB_SHIFT + s_max,
            max_abs: FP8_E4M3_MAX << (FP8_E4M3_SUB_SHIFT + d_max),
            bits: 18 + d_max,
        }
    }
}

/// Complete F-1 weight kind table in canonical order.
pub const WEIGHT_SPECS: [WeightKindSpec; 9] = [
    WeightKindSpec::new(WeightKind::Q, 8, 10),
    WeightKindSpec::new(WeightKind::K, 7, 10),
    WeightKindSpec::new(WeightKind::V, 10, 12),
    WeightKindSpec::new(WeightKind::O, 8, 10),
    WeightKindSpec::new(WeightKind::Gate, 8, 11),
    WeightKindSpec::new(WeightKind::Up, 8, 12),
    WeightKindSpec::new(WeightKind::Down, 8, 9),
    WeightKindSpec::new(WeightKind::Embed, 9, 9),
    WeightKindSpec::new(WeightKind::Unemb, 9, 9),
];

/// Return the F-1 specification for `kind`.
pub const fn weight_spec(kind: WeightKind) -> WeightKindSpec {
    match kind {
        WeightKind::Q => WEIGHT_SPECS[0],
        WeightKind::K => WEIGHT_SPECS[1],
        WeightKind::V => WEIGHT_SPECS[2],
        WeightKind::O => WEIGHT_SPECS[3],
        WeightKind::Gate => WEIGHT_SPECS[4],
        WeightKind::Up => WEIGHT_SPECS[5],
        WeightKind::Down => WEIGHT_SPECS[6],
        WeightKind::Embed => WEIGHT_SPECS[7],
        WeightKind::Unemb => WEIGHT_SPECS[8],
    }
}

/// Fixed leaf frac for `kind`.
pub const fn weight_frac(kind: WeightKind) -> u32 {
    weight_spec(kind).frac
}

/// Integer magnitude cap `M_k` for `kind`.
pub const fn weight_max_abs(kind: WeightKind) -> u64 {
    weight_spec(kind).max_abs
}

/// Unsigned bit-width `bits_k` of `M_k` for `kind`.
pub const fn weight_bits(kind: WeightKind) -> u32 {
    weight_spec(kind).bits
}

/// Construct the F-1 fixed `LeafFracs` for one transformer layer.
pub fn fixed_layer_leaves(n_q_heads: usize, n_kv_heads: usize) -> LeafFracs {
    LeafFracs {
        wq: vec![FRAC_Q; n_q_heads],
        wo: vec![FRAC_O; n_q_heads],
        wk: vec![FRAC_K; n_kv_heads],
        wv: vec![FRAC_V; n_kv_heads],
        gate: FRAC_GATE,
        up: FRAC_UP,
        down: FRAC_DOWN,
    }
}

/// True iff `leaves` matches the F-1 fixed fracs for `(n_q_heads, n_kv_heads)`.
pub fn layer_leaves_match_f1(leaves: &LeafFracs, n_q_heads: usize, n_kv_heads: usize) -> bool {
    leaves.wq.len() == n_q_heads
        && leaves.wo.len() == n_q_heads
        && leaves.wk.len() == n_kv_heads
        && leaves.wv.len() == n_kv_heads
        && leaves.wq.iter().all(|&f| f == FRAC_Q)
        && leaves.wo.iter().all(|&f| f == FRAC_O)
        && leaves.wk.iter().all(|&f| f == FRAC_K)
        && leaves.wv.iter().all(|&f| f == FRAC_V)
        && leaves.gate == FRAC_GATE
        && leaves.up == FRAC_UP
        && leaves.down == FRAC_DOWN
}

/// Order of the 7 per-layer scale entries of a checkpoint header
/// (`layer_scales`: `wq, wk, wv, wo, gate, up, down`).
pub const LAYER_SCALE_KINDS: [WeightKind; 7] = [
    WeightKind::Q,
    WeightKind::K,
    WeightKind::V,
    WeightKind::O,
    WeightKind::Gate,
    WeightKind::Up,
    WeightKind::Down,
];

/// Largest mantissa magnitude of a tensor of `kind` whose header scale is `s`,
/// written at the fixed frac `f_k`: `448 * 2^(f_k - s)`. `None` when `s` is
/// above `s_max` (the codes are not integers at `f_k`).
pub fn max_mantissa_at(kind: WeightKind, s: u32) -> Option<u64> {
    let spec = weight_spec(kind);
    if s > spec.s_max {
        return None;
    }
    Some(FP8_E4M3_MAX << (spec.frac - s))
}

/// True iff a tensor of `kind` with header scale exponent `s` fits F-1:
/// `s_min <= s <= s_max`. Above `s_max` the mantissas are not integers at
/// `f_k`. Below `s_min` the mantissa exceeds `M_k`.
pub fn f1_scale_in_range(kind: WeightKind, s: i32) -> bool {
    let spec = weight_spec(kind);
    s >= spec.s_min as i32 && s <= spec.s_max as i32
}

/// One header scale outside the F-1 range of its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F1RangeViolation {
    /// `None` for the unembedding scale.
    pub layer: Option<usize>,
    pub kind: WeightKind,
    pub s: i32,
}

/// Every `layer_scales` row of one weight set lies inside the F-1 range of its kind.
/// The first violation wins.
pub fn check_layer_scales_within_f1(layer_scales: &[[i32; 7]]) -> Result<(), F1RangeViolation> {
    for (l, row) in layer_scales.iter().enumerate() {
        for (kind, &s) in LAYER_SCALE_KINDS.iter().zip(row) {
            if !f1_scale_in_range(*kind, s) {
                return Err(F1RangeViolation { layer: Some(l), kind: *kind, s });
            }
        }
    }
    Ok(())
}

/// The unembedding header scale `s_unemb` lies inside the F-1 range of the `unemb` kind.
pub fn check_unemb_scale_within_f1(s_unemb: i32) -> Result<(), F1RangeViolation> {
    if !f1_scale_in_range(WeightKind::Unemb, s_unemb) {
        return Err(F1RangeViolation { layer: None, kind: WeightKind::Unemb, s: s_unemb });
    }
    Ok(())
}

/// Refusal name: a weight header scale lies outside the F-1 range of its kind (the clear form
/// of the R-WRANGE range). The prover and the expectation tool refuse by this name at `0xF6`
/// instead of fitting a frac to the weights.
pub const NAME_SCALE_OUT_OF_TABLE: &str = "weight scale outside the F-1 table at statement 0xF6";

/// The `0xF6` refusal line of one violation (`None` layer = the unembedding).
pub fn f1_violation_line(v: &F1RangeViolation) -> String {
    let at = match v.layer {
        Some(l) => format!("layers[{l}]"),
        None => "unemb".to_string(),
    };
    let spec = weight_spec(v.kind);
    format!(
        "{NAME_SCALE_OUT_OF_TABLE}: {at} {:?} scale {} not in {}..={}",
        v.kind, v.s, spec.s_min, spec.s_max
    )
}

/// Statement-keyed F-1 range check of one layer's 7 header scales (`wq wk wv wo gate up down`).
/// Exact byte `0xF6` only; `Ok` at every other byte (reads nothing there).
pub fn check_layer_scales_at(stmt: u8, layer: usize, row: &[i32; 7]) -> Result<(), String> {
    if !crate::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    for (kind, &s) in LAYER_SCALE_KINDS.iter().zip(row) {
        if !f1_scale_in_range(*kind, s) {
            return Err(f1_violation_line(&F1RangeViolation { layer: Some(layer), kind: *kind, s }));
        }
    }
    Ok(())
}

/// Statement-keyed F-1 range check of the unembedding header scale. `0xF6` only.
pub fn check_unemb_scale_at(stmt: u8, s_unemb: i32) -> Result<(), String> {
    if crate::fasr_next::is_v6zk(stmt) {
        check_unemb_scale_within_f1(s_unemb).map_err(|v| f1_violation_line(&v))?;
    }
    Ok(())
}

/// The prover reads no header scale of the unembedding, only the leaf frac its weights fit
/// (`fitted <= 9 + s_header`, so `fitted - 9` is a lower bound of the header scale). At exactly
/// `0xF6`: the implied scale, clamped up to the table minimum (a coarse code set cannot be refused
/// from data), is checked by [`check_unemb_scale_at`] and the DECLARED frac is the table value
/// [`FRAC_UNEMB`]; a fit above the table refuses by [`NAME_SCALE_OUT_OF_TABLE`]. Other bytes
/// return `fitted` and read nothing.
pub fn unemb_declared_frac_at(stmt: u8, fitted: u32) -> Result<u32, String> {
    if !crate::fasr_next::is_v6zk(stmt) {
        return Ok(fitted);
    }
    let implied = (fitted as i32 - FP8_E4M3_SUB_SHIFT as i32).max(weight_spec(WeightKind::Unemb).s_min as i32);
    check_unemb_scale_at(stmt, implied)?;
    Ok(FRAC_UNEMB)
}

pub const NAME_X0_FRAC_NOT_F1: &str = "x0 frac differs from the F-1 table at statement 0xF6";

/// `Ok` at every byte but `0xF6`; at `0xF6` the fitted `x0_frac` must equal [`FRAC_EMB_BF16`].
pub fn check_x0_frac_at(stmt: u8, fitted: u32) -> Result<(), String> {
    if crate::fasr_next::is_v6zk(stmt) && fitted != FRAC_EMB_BF16 {
        return Err(format!("{NAME_X0_FRAC_NOT_F1}: x0_frac {fitted} is not {FRAC_EMB_BF16}"));
    }
    Ok(())
}

pub const FRAC_NORMED_OP: u32 = 33;

/// The `d_model` of the [`FRAC_NORMED_OP`] argument (Llama 3.2 1B).
pub const NORMED_D_MODEL: u64 = 2048;

pub const fn normed_op_bound_holds(d_model: u64) -> bool {
    4 * d_model <= 112 * 112
}

// normed sits at xc (21) + FRAC_ROWSCALE (14) = 35; 2 = ceil(log2(448 / 112)).
const _: () = assert!(FRAC_NORMED_OP + 2 == FRAC_X3 + FRAC_ROWSCALE);
const _: () = assert!(normed_op_bound_holds(NORMED_D_MODEL));

/// Refusal name of an honest `normed` above `448 << FRAC_NORMED_OP` at `0xF6` (row scale below
/// 0.5). The T-5 site text of `mlp.normed`, so the host scan and the device nonsat scan give 1
/// name; it carries no value.
pub const NAME_NORMED_OP_CLASS: &str = "cast value above the non-saturable bound at mlp.normed";

/// The `mlp.normed_op` row value the verifier compares with: [`FRAC_NORMED_OP`] where `key(stmt)`,
/// else `data` (`operand_frac` of the reveal's widest magnitude). The key is a parameter so the
/// tests can run the wrong keys.
fn normed_op_rec_core(key: &dyn Fn(u8) -> bool, stmt: u8, data: u32) -> u32 {
    if key(stmt) { FRAC_NORMED_OP } else { data }
}

/// [`normed_op_rec_core`] keyed on exact `0xF6`.
pub fn normed_op_rec_at(stmt: u8, data: u32) -> u32 {
    normed_op_rec_core(&crate::fasr_next::is_v6zk, stmt, data)
}

/// The `mlp.normed_op` frac the prover declares. `scanned` is the data fit (`operand_frac` on
/// the OCP 448 grid): returned at every byte but `0xF6`; at `0xF6` the table value, and a fit
/// above it refuses by [`NAME_NORMED_OP_CLASS`] (pattern [`unemb_declared_frac_at`]).
pub fn normed_op_declared_at(stmt: u8, scanned: u32) -> Result<u32, &'static str> {
    if !crate::fasr_next::is_v6zk(stmt) {
        return Ok(scanned);
    }
    if scanned > FRAC_NORMED_OP {
        return Err(NAME_NORMED_OP_CLASS);
    }
    Ok(FRAC_NORMED_OP)
}

pub const FRAC_H_OP: u32 = 44;
pub const FRAC_H_LO: u32 = 27;
/// `mlp.h_op_s = 9 + F* - F_lo*` (`-K_MIN = 9`).
pub const FRAC_H_OP_S_V6: u32 = 9 + FRAC_H_OP - FRAC_H_LO;
/// `mlp.out = h_op_s + FRAC_DOWN`.
pub const FRAC_MLP_OUT_V6: u32 = FRAC_H_OP_S_V6 + FRAC_DOWN;
const _: () = assert!(FRAC_H_OP - FRAC_H_LO == 17);
const _: () = assert!(FRAC_H_OP_S_V6 == 26 && FRAC_MLP_OUT_V6 == 44);
const _: () = assert!(FRAC_H_LO >= 10 && FRAC_H_OP <= 53);

/// The `mlp.h_op` frac the prover declares: the data fit at every byte but `0xF6`; at `0xF6` the
/// constant [`FRAC_H_OP`], and a fit above it refuses by `NAME_H_OP_CLASS` (no value in the text).
pub fn h_op_declared_at(stmt: u8, fit: u32) -> Result<u32, &'static str> {
    if !crate::fasr_next::is_v6zk(stmt) {
        return Ok(fit);
    }
    if fit > FRAC_H_OP {
        return Err(crate::ew_guard::NAME_H_OP_CLASS);
    }
    Ok(FRAC_H_OP)
}

/// The `mlp.h_op` row value the verifier compares with: [`FRAC_H_OP`] at exact `0xF6`, else `data`.
pub fn h_op_rec_at(stmt: u8, data: u32) -> u32 {
    if crate::fasr_next::is_v6zk(stmt) { FRAC_H_OP } else { data }
}

/// The `mlp.h_lo` row value: [`FRAC_H_LO`] at exact `0xF6`, else `data`.
pub fn h_lo_rec_at(stmt: u8, data: u32) -> u32 {
    if crate::fasr_next::is_v6zk(stmt) { FRAC_H_LO } else { data }
}

/// The block-frac floor of form B1: [`FRAC_H_LO`] at exact `0xF6`, else 0 (no floor).
pub fn h_block_floor_at(stmt: u8) -> u32 {
    if crate::fasr_next::is_v6zk(stmt) { FRAC_H_LO } else { 0 }
}

/// Refusal names of T-FMAX (CC-52): a declared site frac above the statement constant, `f(s) + 1`
/// included. `av` is the head-domain revealed integer, which sits at the frac of `num` (`vf`).
/// `avn` at `is_v6zk` (`0xF6`/`0xF7`) is bounded by the zero-wire F-1 derived sum `FRAC_NUM + FRAC_O = 28`.
pub const NAME_FMAX_NUM: &str = "T-FMAX num: declared frac above the statement constant";
pub const NAME_FMAX_AV: &str = "T-FMAX av: declared frac above the statement constant";
pub const NAME_FMAX_X3: &str = "T-FMAX x3: declared frac above the statement constant";
pub const NAME_FMAX_AVN: &str = "T-FMAX avn: declared frac above the F-1 derived constant";

/// Derived F-1 `avn` bound at `is_v6zk` (`0xF6`/`0xF7`): `FRAC_NUM + FRAC_O = 9 + 19 = 28`.
/// Zero-wire check: honest Llama 3.2 1B `0xF6`/`0xF7` rows declare `avn == 28` (`<= 28`), while
/// any `avn > 28` is refused by [`NAME_FMAX_AVN`].
pub const FRAC_AVN_DERIVED_V6: u32 = FRAC_NUM + FRAC_O;

/// The 3 declared site constants the statement screen holds (`avn` is reported, not held: see
/// [`site_frac_o1_line`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteFracs {
    pub num: u32,
    pub av: u32,
    pub x3: u32,
}

/// The constants of record (CC-52): `num 9`, `av 9`, `x3 21`.
pub const SITE_FRACS: SiteFracs = SiteFracs { num: FRAC_NUM, av: FRAC_AV, x3: FRAC_X3 };

/// True iff the site screen acts at `stmt`: the DEV byte `0xF4` and the DEV byte `0xF6`, nothing else.
/// `0x04` and `0xF5` read nothing here, so their goldens and gates do not move.
pub fn site_fmax_applies(stmt: u8) -> bool {
    stmt == crate::fasr_next::STMT_DEV || crate::fasr_next::is_v6zk(stmt)
}

/// T-FMAX core of one layer, with the key and the constants as arguments (the failing controls
/// drive a removed guard and a moved constant). Head domain only (`avn = Some`): the `U` domain is
/// refused by its own name at version >= 4, and its `num` is the product frac, not `vf`.
pub fn check_site_fracs_core(
    applies: &dyn Fn(u8) -> bool,
    c: SiteFracs,
    stmt: u8,
    layer: usize,
    d: &DeclaredFracs,
) -> Result<(), String> {
    if !applies(stmt) {
        return Ok(());
    }
    let over = |name: &str, what: String, got: u32, max: u32| -> Result<(), String> {
        Err(format!("{name}: layers[{layer}].{what} is {got}, statement constant {max}"))
    };
    if let Some(avn) = d.avn {
        if crate::fasr_next::is_v6zk(stmt) && avn > FRAC_AVN_DERIVED_V6 {
            return over(NAME_FMAX_AVN, "avn".to_string(), avn, FRAC_AVN_DERIVED_V6);
        }
        for (h, &n) in d.num.iter().enumerate() {
            if n > c.num {
                return over(NAME_FMAX_NUM, format!("num[{h}]"), n, c.num);
            }
            if n > c.av {
                return over(NAME_FMAX_AV, format!("av[{h}]"), n, c.av);
            }
        }
    }
    if d.x3 > c.x3 {
        return over(NAME_FMAX_X3, "x3".to_string(), d.x3, c.x3);
    }
    Ok(())
}

pub fn site_frac_o1_line(stmt: u8, declared: &[&DeclaredFracs]) -> Option<String> {
    if !site_fmax_applies(stmt) {
        return None;
    }
    let mut over_avn = 0usize;
    let cells: Vec<String> = declared
        .iter()
        .enumerate()
        .map(|(l, d)| {
            let (lo, hi) = d.num.iter().fold((u32::MAX, 0u32), |(a, b), &n| (a.min(n), b.max(n)));
            let avn = d.avn.map_or("U".to_string(), |a| a.to_string());
            over_avn += d.avn.is_some_and(|a| a > FRAC_AVN) as usize;
            format!("L{l}:num={lo}..{hi},x3={},avn={avn}", d.x3)
        })
        .collect();
    Some(format!(
        "[T-FMAX-O1] stmt={stmt:#04x} layers={} constants(avn={FRAC_AVN},num={FRAC_NUM},av={FRAC_AV},x3={FRAC_X3}) \
         avn_over_constant={over_avn} {}",
        declared.len(),
        cells.join(" ")
    ))
}

/// Day-1 kill test as code: every `layer_scales` entry and `s_unemb` of one weight set lies
/// inside the F-1 range of its kind. The embedding is not covered: `tok_emb` is bf16 and its
/// header has no scale (Q3 closed: `x0_frac` is 21 = `FRAC_EMB_BF16`; the unembedding keeps 18).
pub fn check_scales_within_f1(
    layer_scales: &[[i32; 7]],
    s_unemb: i32,
) -> Result<(), F1RangeViolation> {
    check_layer_scales_within_f1(layer_scales)?;
    check_unemb_scale_within_f1(s_unemb)
}
