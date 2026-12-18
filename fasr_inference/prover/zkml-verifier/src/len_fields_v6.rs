use crate::ew_guard;
use crate::fasr_next::is_v6zk;

/// Refusal: a length field, run or tree that the fixed table does not list.
pub const NAME_LEN_FIELD: &str = "proof length field not in the fixed table";
/// Refusal: entries differ from the draws, or the draws differ from the table.
pub const NAME_ENTRY_COUNT: &str = "fixed-length entry count differs from the draws";
/// Refusal: a Merkle dedup table exists in a Ligero opening.
pub const NAME_DEDUP: &str = "Merkle dedup table present at statement 0xF6";
/// Refusal: `normed_exhibit` is present.
pub const NAME_NORMED_EXHIBIT: &str = "normed exhibit present at statement 0xF6";
/// Refusal: `rowscale_fracs` is not empty.
pub const NAME_ROWSCALE_FRACS: &str = "declared row-scale fracs at statement 0xF6";
/// Refusal: the NORMED atom count is not the fixed count.
pub const NAME_NORMED_ATOMS: &str = "NORMED atom count differs from the fixed count at statement 0xF6";
/// Refusal: a `put_mags` run took the LEB128 arm (width follows the data).
pub const NAME_VARINT_ARM: &str = "varint magnitude arm at statement 0xF6";
/// Refusal: a `put_mags` run width is not the table width.
pub const NAME_MAGS_WIDTH: &str = "magnitude run width differs from the fixed table at statement 0xF6";
/// Refusal: a tree's byte total is not `draws x entry width`.
pub const NAME_TREE_BYTES: &str = "tree entry bytes differ from the fixed entry width at statement 0xF6";
/// Refusal: a `put_len` or `put_varint` field value differs from its table constant.
pub const NAME_LEN_VALUE: &str = "length field value differs from the fixed table at statement 0xF6";

pub const NAME_LEN_FIELD_MISSING: &str = "listed length field missing from the proof at statement 0xF6";

/// What kind of channel a spec row is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelClass {
    /// The number of bytes depends on W, the seed or an FS index.
    Length,
    /// A W-dependent VALUE in a field of constant size.
    ClearValue,
}

/// One C2' tree of the proof at a fixed shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeSpec {
    pub name: &'static str,
    /// FS draws of this tree in the whole proof (1 entry each at `0xF6`).
    pub draws: u64,
    /// Bytes of 1 entry: salt, body and the full path of siblings.
    pub entry_bytes: u64,
}

impl TreeSpec {
    /// Bytes of the whole tree at `0xF6`: `draws x entry_bytes`.
    pub fn bytes(&self) -> u64 {
        self.draws * self.entry_bytes
    }
}

/// One `put_mags` field: the fixed arm at this width, `count` values when known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MagsSpec {
    pub field: &'static str,
    pub width_bits: u8,
    pub count: Option<u64>,
}

/// One `put_len` or `put_varint` field whose value is a constant of (shape, byte, F-1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LenFieldSpec {
    pub field: &'static str,
    pub value: u64,
}

/// The fixed-length table of 1 shape at `0xF6`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedLenTable {
    pub trees: Vec<TreeSpec>,
    /// NORMED atoms (`body_finals`) at the F-1 fracs. OWED value from the S0b-Z census.
    pub normed_atoms: u32,
    pub mags: Vec<MagsSpec>,
    pub len_fields: Vec<LenFieldSpec>,
}

impl FixedLenTable {
    pub fn new(
        trees: Vec<TreeSpec>,
        normed_atoms: u32,
        mags: Vec<MagsSpec>,
        len_fields: Vec<LenFieldSpec>,
    ) -> Self {
        Self { trees, normed_atoms, mags, len_fields }
    }

    /// Bytes of all trees at `0xF6`.
    pub fn tree_bytes(&self) -> u64 {
        self.trees.iter().map(TreeSpec::bytes).sum()
    }
}

/// Bytes of a fixed-arm `put_mags` run: the mode byte (= width) plus `ceil(count x width / 8)`.
pub fn mags_fixed_bytes(count: u64, width_bits: u8) -> u64 {
    1 + (count * width_bits as u64).div_ceil(8)
}

/// True iff every magnitude fits `width_bits`. A prover that meets a magnitude above the table
/// width REFUSES. It never widens the run (the width would then follow the data).
pub fn mags_fit(mags: &[u64], width_bits: u8) -> bool {
    let w = width_bits as u32;
    w >= 64 || mags.iter().all(|&m| m >> w == 0)
}

/// Write a `put_mags` run at the FIXED table width: mode byte `width_bits`, then the LSB-first
/// bitstream. Byte-equal to `zkml_reduction::proof_wire::put_mags` when that function picks the
/// fixed arm at the same width. Never takes the varint arm. `Err` when a magnitude exceeds the width.
pub fn put_mags_fixed(w: &mut Vec<u8>, mags: &[u64], width_bits: u8) -> Result<(), String> {
    if width_bits > 64 {
        return Err(format!("{NAME_MAGS_WIDTH}: width {width_bits} above 64"));
    }
    if !mags_fit(mags, width_bits) {
        return Err(format!(
            "{NAME_MAGS_WIDTH}: a magnitude needs more than {width_bits} bit(s); the prover refuses"
        ));
    }
    w.push(width_bits);
    let width = width_bits as u32;
    let mut acc: u128 = 0;
    let mut nbits: u32 = 0;
    for &m in mags {
        acc |= (m as u128) << nbits;
        nbits += width;
        while nbits >= 8 {
            w.push(acc as u8);
            acc >>= 8;
            nbits -= 8;
        }
    }
    if nbits > 0 {
        w.push(acc as u8);
    }
    Ok(())
}

/// What the decoder reports about 1 tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeObs {
    pub name: String,
    /// FS draws of the opening.
    pub draws: u64,
    /// Entries written.
    pub entries: u64,
    /// A Merkle dedup table exists.
    pub dedup_table: bool,
    /// Bytes of the tree's entries.
    pub total_bytes: u64,
}

/// What the decoder reports about 1 `put_mags` run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MagsRunObs {
    pub field: String,

    pub varint: bool,
    /// Mode byte of the fixed arm (ignored when `varint`).
    pub width_bits: u8,
    pub count: u64,
}

/// The variable-length channels of 1 proof, as the decoder reports them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayoutObs {
    pub trees: Vec<TreeObs>,
    pub normed_atoms: u32,
    pub mags: Vec<MagsRunObs>,
    pub len_fields: Vec<(String, u64)>,
    pub rowscale_fracs_len: u64,
    pub normed_exhibit: bool,
    /// A frac field exists on the wire or in the expectation file.
    pub frac_field: bool,
}

/// `check_layout` with the key as a parameter, so the tests can run the 2 failing controls.
fn check_core(
    applies: &dyn Fn(u8) -> bool,
    stmt: u8,
    t: &FixedLenTable,
    o: &LayoutObs,
) -> Result<(), String> {
    if !applies(stmt) {
        return Ok(());
    }
    // CC-51: no frac field.
    if o.frac_field {
        return Err(ew_guard::NAME_FRAC_FIELD_PRESENT.to_string());
    }
    // CC-38: empty row-scale fracs.
    if o.rowscale_fracs_len != 0 {
        return Err(format!("{NAME_ROWSCALE_FRACS}: {} entries", o.rowscale_fracs_len));
    }
    // CC-48: no normed exhibit.
    if o.normed_exhibit {
        return Err(NAME_NORMED_EXHIBIT.to_string());
    }
    // Trees (LEN-1): the exact set, in order, with 1 full entry per draw.
    if o.trees.len() != t.trees.len() {
        return Err(format!(
            "{NAME_LEN_FIELD}: {} tree(s) reported, table has {}",
            o.trees.len(),
            t.trees.len()
        ));
    }
    for (obs, spec) in o.trees.iter().zip(&t.trees) {
        if obs.name != spec.name {
            return Err(format!("{NAME_LEN_FIELD}: tree {:?}, table {:?}", obs.name, spec.name));
        }
        if obs.dedup_table {
            return Err(format!("{NAME_DEDUP}: tree {}", spec.name));
        }
        if obs.draws != spec.draws || obs.entries != obs.draws {
            return Err(format!(
                "{NAME_ENTRY_COUNT}: tree {} has {} entries for {} draws, table {}",
                spec.name, obs.entries, obs.draws, spec.draws
            ));
        }
        if obs.total_bytes != spec.bytes() {
            return Err(format!(
                "{NAME_TREE_BYTES}: tree {} has {} B, table {} B",
                spec.name,
                obs.total_bytes,
                spec.bytes()
            ));
        }
    }
    // NORMED atoms (LEN-3).
    if o.normed_atoms != t.normed_atoms {
        return Err(format!(
            "{NAME_NORMED_ATOMS}: {} atoms, table {}",
            o.normed_atoms, t.normed_atoms
        ));
    }
    // put_mags (LEN-2): the fixed arm at the table width, for every run, nothing unknown.
    for run in &o.mags {
        let spec = t
            .mags
            .iter()
            .find(|s| s.field == run.field)
            .ok_or_else(|| format!("{NAME_LEN_FIELD}: mags field {:?}", run.field))?;
        if run.varint {
            return Err(format!("{NAME_VARINT_ARM}: field {}", run.field));
        }
        if run.width_bits != spec.width_bits {
            return Err(format!(
                "{NAME_MAGS_WIDTH}: field {} width {}, table {}",
                run.field, run.width_bits, spec.width_bits
            ));
        }
        if let Some(c) = spec.count {
            if run.count != c {
                return Err(format!(
                    "{NAME_LEN_VALUE}: mags field {} count {}, table {c}",
                    run.field, run.count
                ));
            }
        }
    }

    for (i, run) in o.mags.iter().enumerate() {
        if o.mags[..i].iter().any(|r| r.field == run.field) {
            return Err(format!("{NAME_LEN_FIELD}: mags field {:?} appears twice", run.field));
        }
    }
    if let Some(s) = t.mags.iter().find(|s| !o.mags.iter().any(|r| r.field == s.field)) {
        return Err(format!("{NAME_LEN_FIELD_MISSING}: mags field {:?}", s.field));
    }
    // put_len and put_varint prefixes (row 13): each listed, each equal.
    for (field, value) in &o.len_fields {
        let spec = t
            .len_fields
            .iter()
            .find(|s| s.field == field)
            .ok_or_else(|| format!("{NAME_LEN_FIELD}: length field {field:?}"))?;
        if *value != spec.value {
            return Err(format!(
                "{NAME_LEN_VALUE}: field {field} is {value}, table {}",
                spec.value
            ));
        }
    }
    for (i, (field, _)) in o.len_fields.iter().enumerate() {
        if o.len_fields[..i].iter().any(|(f, _)| f == field) {
            return Err(format!("{NAME_LEN_FIELD}: length field {field:?} appears twice"));
        }
    }
    if let Some(s) = t.len_fields.iter().find(|s| !o.len_fields.iter().any(|(f, _)| f == s.field)) {
        return Err(format!("{NAME_LEN_FIELD_MISSING}: length field {:?}", s.field));
    }
    Ok(())
}

/// Validate the reported layout of 1 proof against the fixed table. Inert at every byte but `0xF6`.
pub fn check_layout(stmt: u8, table: &FixedLenTable, obs: &LayoutObs) -> Result<(), String> {
    check_core(&is_v6zk, stmt, table, obs)
}

/// Build the layout that an honest `0xF6` encoder reports for `table`: used by the tests and by
/// the S0b-Z census to compare a decoded proof with the table.
pub fn honest_layout(table: &FixedLenTable) -> LayoutObs {
    LayoutObs {
        trees: table
            .trees
            .iter()
            .map(|s| TreeObs {
                name: s.name.to_string(),
                draws: s.draws,
                entries: s.draws,
                dedup_table: false,
                total_bytes: s.bytes(),
            })
            .collect(),
        normed_atoms: table.normed_atoms,
        mags: table
            .mags
            .iter()
            .map(|s| MagsRunObs {
                field: s.field.to_string(),
                varint: false,
                width_bits: s.width_bits,
                count: s.count.unwrap_or(0),
            })
            .collect(),
        len_fields: table.len_fields.iter().map(|s| (s.field.to_string(), s.value)).collect(),
        rowscale_fracs_len: 0,
        normed_exhibit: false,
        frac_field: false,
    }
}
