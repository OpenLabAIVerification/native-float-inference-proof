use super::range;
use zkml_verifier::ew_guard;
use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::frac_table_v6::{F1RangeViolation, check_scales_within_f1};
use zkml_verifier::len_fields_v6 as base;
use zkml_verifier::registration_v4::v6zk::Refusal;

pub use base::{ChannelClass, LayoutObs, LenFieldSpec, MagsRunObs, MagsSpec, TreeObs};

/// Refusal: the shape has no row of the fixed-length registry (fails closed).
pub const NAME_SHAPE_UNREGISTERED: &str = "shape not in the fixed-length registry at statement 0xF6";
/// Refusal: the file length differs from the fixed envelope.
pub const NAME_FILE_LEN: &str = "proof file length differs from the fixed envelope at statement 0xF6";
/// Refusal: the `#U_p,F` read-in differs from the statement constant (Z-L6).
pub const NAME_ZL6_UPF: &str = "U_p,F read-in differs from the statement constant at statement 0xF6";
/// Refusal: the NORMED leg width is outside `1..=62`.
pub const NAME_NORMED_R_BITS: &str = "NORMED leg width outside the fixed table range at statement 0xF6";
/// Refusal: a weight set whose header scale lies outside the F-1 range does not register.
pub const NAME_REG_OUT_OF_F1: &str = "weight set header scale outside the F-1 range at registration";

/// The refusal site of this file.
pub const SITE: &str = "FixedLen";

/// The fixed width of every `put_mags` field at `0xF6` (spec 2.3 row 5).
pub const MAGS_WIDTH_V6: u8 = 63;

/// The form of a row of the table at `0xF6`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// 1 entry per FS draw, full path, repeats kept.
    PerDraw,
    /// The field does not exist.
    Absent,
    /// The list has length 0.
    Empty,
    /// A fixed width of 63 bits on the fixed arm only.
    FixedWidth63,
    /// A constant of the F-1 table.
    ConstantOfF1,
    /// A constant of the shape and the statement byte.
    ConstantOfShape,
    /// An open clear value: not a length, not closed by this file.
    OpenClearPart,
    /// Another lane owns the form and the refusal.
    OwedByLane(&'static str),
}

/// One row of the fixed-length field table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LenFieldRow {
    pub row: u8,
    pub field: &'static str,
    pub class: ChannelClass,
    pub form: Form,
    pub owner: &'static str,
    /// The refusal name this crate checks for the row; `None` when `refusal_built` is false.
    pub refusal: Option<&'static str>,
    /// True iff [`verify_v6_fixed_len`] refuses a violation of this row (the MECHANISM exists).
    pub refusal_built: bool,

    pub constants_owed: bool,
}

impl LenFieldRow {
    /// Built AND no constant owed. Never true for a row with `constants_owed`.
    pub const fn closed_here(&self) -> bool {
        self.refusal_built && !self.constants_owed
    }
}

const fn row(
    row: u8,
    field: &'static str,
    class: ChannelClass,
    form: Form,
    owner: &'static str,
    refusal: Option<&'static str>,
    constants_owed: bool,
) -> LenFieldRow {
    LenFieldRow { row, field, class, form, owner, refusal_built: refusal.is_some(), constants_owed, refusal }
}

/// The complete `0xF6` field table (spec 2.3, rows 1 to 16). No row comes from a Z3-SIZE list.
pub const LEN_FIELDS_V6: [LenFieldRow; 16] = [
    row(1, "c2p.base_trees.o1-o4", ChannelClass::Length, Form::PerDraw, "Z3B", Some(base::NAME_ENTRY_COUNT), false),
    row(2, "c2p.tail_trees.g1-g4", ChannelClass::Length, Form::PerDraw, "Z3B", Some(base::NAME_ENTRY_COUNT), false),
    row(3, "c2p.end_trees.o5-o7.g1-g4", ChannelClass::Length, Form::PerDraw, "Z3B", Some(base::NAME_ENTRY_COUNT), false),
    row(4, "ligero.node_dedup_table", ChannelClass::Length, Form::Absent, "Z3B", Some(base::NAME_DEDUP), false),
    row(5, "put_mags.requant.z+wide_exp.s_max+wide_exp.rho", ChannelClass::Length, Form::FixedWidth63, "Z3B", Some(base::NAME_MAGS_WIDTH), true),
    row(6, "normed.n_atoms", ChannelClass::Length, Form::ConstantOfF1, "Z3B", Some(base::NAME_NORMED_ATOMS), true),
    row(7, "rowscale_fracs", ChannelClass::Length, Form::Empty, "Z3B", Some(base::NAME_ROWSCALE_FRACS), false),
    row(8, "leaf_fracs.frac_fields", ChannelClass::Length, Form::Absent, "Z3B", Some(ew_guard::NAME_FRAC_FIELD_PRESENT), false),
    row(9, "normed_exhibit", ChannelClass::Length, Form::Absent, "Z3B", Some(base::NAME_NORMED_EXHIBIT), false),
    row(10, "head.logit_rows_c.max", ChannelClass::ClearValue, Form::OpenClearPart, "Z3C-2", None, false),
    row(11, "pads.2048", ChannelClass::Length, Form::OwedByLane("Z3BQ"), "Z3BQ", None, false),
    row(12, "clear_list.byte_keyed", ChannelClass::Length, Form::OwedByLane("Session A"), "Session A", None, false),
    row(13, "put_len.put_varint.prefixes", ChannelClass::Length, Form::ConstantOfF1, "Z3B", Some(base::NAME_LEN_VALUE), true),
    row(14, "registration.v6_file", ChannelClass::Length, Form::OwedByLane("Z3A"), "Z3A", None, false),
    row(15, "d_b.commit", ChannelClass::Length, Form::OwedByLane("Z3C-1"), "Z3C-1", None, false),
    row(16, "fresh_seeds", ChannelClass::Length, Form::OwedByLane("Z3A, L4"), "Z3A, L4", None, false),
];

/// The rows whose refusal [`verify_v6_fixed_len`] has built (B2-3: a mechanism, not a closing).
pub fn rows_refusal_built() -> Vec<u8> {
    LEN_FIELDS_V6.iter().filter(|r| r.refusal_built).map(|r| r.row).collect()
}

pub fn rows_constants_owed() -> Vec<u8> {
    LEN_FIELDS_V6.iter().filter(|r| r.constants_owed).map(|r| r.row).collect()
}

/// The rows that are built and owe nothing. A row with owed constants never appears here.
pub fn rows_closed_here() -> Vec<u8> {
    LEN_FIELDS_V6.iter().filter(|r| r.closed_here()).map(|r| r.row).collect()
}

fn refuse(name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site: SITE, detail: detail.into() }
}

/// Every refusal name of the layout validator (Phase 1) plus this file, for the string mapping.
pub const KNOWN_NAMES: [&str; 18] = [
    base::NAME_LEN_FIELD,
    base::NAME_LEN_FIELD_MISSING,
    base::NAME_ENTRY_COUNT,
    base::NAME_DEDUP,
    base::NAME_NORMED_EXHIBIT,
    base::NAME_ROWSCALE_FRACS,
    base::NAME_NORMED_ATOMS,
    base::NAME_VARINT_ARM,
    base::NAME_MAGS_WIDTH,
    base::NAME_TREE_BYTES,
    base::NAME_LEN_VALUE,
    ew_guard::NAME_FRAC_FIELD_PRESENT,
    NAME_SHAPE_UNREGISTERED,
    NAME_FILE_LEN,
    NAME_ZL6_UPF,
    NAME_NORMED_R_BITS,
    NAME_REG_OUT_OF_F1,
    ew_guard::NAME_FRAC_OVERRIDE,
];

fn from_layout_string(s: String) -> Refusal {
    let name = KNOWN_NAMES.iter().copied().find(|n| s.starts_with(n)).unwrap_or(base::NAME_LEN_FIELD);
    refuse(name, s)
}

/// The NORMED atom count `3 + 2 sat + committed limbs` as a function of the leg width only
/// (`cast_exact.rs` `n_atoms`, 2 legs, a third leg of width `WB` at a saturable site).
/// At the F-1 fracs the width is a constant, so the count is a constant (spec 2.3 row 6).
pub fn normed_atom_count(r_bits: u32, rt: u32, sat: bool) -> Result<u32, Refusal> {
    if r_bits == 0 || r_bits > super::cast_table::WB || rt == 0 {
        return Err(refuse(NAME_NORMED_R_BITS, format!("r_bits {r_bits}, rt {rt}")));
    }
    let committed = |w: &[u32]| (w.len() - 1) as u32;
    let two_legs = 2 * committed(&range::limb_widths(r_bits, rt));
    let third = if sat { committed(&range::limb_widths(super::cast_table::WB, rt)) } else { 0 };
    Ok(3 + 2 * sat as u32 + two_legs + third)
}

/// The byte budget of 1 shape at `0xF6`: a sum of terms, each priced from the field table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Tree rows 1 to 3: `draws x entry_bytes` summed over the 15 trees.
    pub trees: u64,
    /// Row 5: `1 + ceil(count x 63 / 8)` per `put_mags` run.
    pub mags_bytes: u64,
    /// Census rows of all other fields.
    pub rest: u64,
    pub d_b: u64,
    pub d_b_is_estimate: bool,
    pub masked_tails: u64,
    /// `trees + mags_bytes + rest + d_b + masked_tails`, nothing else.
    pub total: u64,
    /// Terms that this budget does not price. Never empty while Z3C or S0b-Z owe a value.
    pub owed: Vec<&'static str>,

    pub caveats: Vec<&'static str>,
}

impl Budget {
    /// True iff no term is owed. An incomplete budget is a lower bound: it refuses every real file.
    pub fn is_complete(&self) -> bool {
        self.owed.is_empty()
    }
}

/// A trusted layout, never derived from the proof being checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedEnvelope {
    pub table: base::FixedLenTable,
    pub budget: Budget,
    pub u_p_f: u64,
}

/// What the decoder reports about the whole file, besides the layout (`CC-12`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Zl6Obs {
    pub file_len: u64,
    pub u_p_f: u64,
}

/// Apply the fixed layout at the statement bytes selected by `is_v6zk`.
pub fn verify_v6_fixed_len(stmt: u8, env: &FixedEnvelope, obs: &LayoutObs, zl6: &Zl6Obs) -> Result<(), Refusal> {
    verify_core(&is_v6zk, stmt, env, obs, zl6)
}

fn verify_core(
    applies: &dyn Fn(u8) -> bool,
    stmt: u8,
    env: &FixedEnvelope,
    obs: &LayoutObs,
    zl6: &Zl6Obs,
) -> Result<(), Refusal> {
    if !applies(stmt) {
        return Ok(());
    }
    // The Phase 1 validator keys on exact 0xF6 itself; call it through its own key.
    base::check_layout(zkml_verifier::fasr_next::STMT_DEV_V6ZK, &env.table, obs).map_err(from_layout_string)?;
    if zl6.u_p_f != env.u_p_f {
        return Err(refuse(NAME_ZL6_UPF, format!("read-in {}, statement {}", zl6.u_p_f, env.u_p_f)));
    }
    if zl6.file_len != env.budget.total {
        return Err(refuse(
            NAME_FILE_LEN,
            format!(
                "file {} B, envelope {} B ({} owed term(s))",
                zl6.file_len,
                env.budget.total,
                env.budget.owed.len()
            ),
        ));
    }
    Ok(())
}

/// The registration gate of the Day-1 kill test as a guard: a weight set whose header scales are
/// outside the F-1 range does not register, so no proof and no envelope exists for it.
pub fn registration_gate(layer_scales: &[[i32; 7]], s_unemb: i32) -> Result<(), Refusal> {
    check_scales_within_f1(layer_scales, s_unemb).map_err(|v: F1RangeViolation| {
        refuse(NAME_REG_OUT_OF_F1, format!("layer {:?} kind {:?} scale {}", v.layer, v.kind, v.s))
    })
}
