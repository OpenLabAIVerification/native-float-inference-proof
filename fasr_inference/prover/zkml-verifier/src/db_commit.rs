use crate::fasr_next::{STMT_V4, base_version, is_v6zk};

/// Heads of every registered layout (Llama 3.2 1B Instruct: 32).
pub const HEADS_REGISTERED: usize = 32;
/// E3 blocks per head `NB` at every registered layout (`cover(log_s, 3)`).
pub const E3_BLOCKS_REGISTERED: usize = 4;
/// Cell slots of the Den stack: `u, ul, c`.
pub const DEN_SLOTS: usize = 3;
/// Prologue trees of the Den stack: `ul`, `u` top limb, `c`.
pub const DEN_TREES: usize = 3;
/// Version-4 trees before the Den trees at `1x4096x16` (E-20 (2), T-DB-8).
pub const TREE_STACK_BASE_1X4096X16: usize = 467;
/// Trees with the Den trees at `1x4096x16`.
pub const TREE_STACK_TREES_1X4096X16: usize = 470;
/// Stack slots (`2^9`) at `1x4096x16`.
pub const TREE_STACK_SLOTS_1X4096X16: usize = 512;
/// Range tags (limb widths): `ul` 24, `u` top limb 7, `c` 1.
pub const TAG_UL: u32 = 24;
pub const TAG_UTOP: u32 = 7;
pub const TAG_C: u32 = 1;
/// `u` has `QB - 1 = 31` bits; limb 0 is 24 bits wide; the top limb 7.
pub const UL_BITS: u32 = 24;
pub const UTOP_BITS: u32 = 7;
/// `D` lies in `[1, 2^DMB]` (`dmb = 32`).
pub const DMB: u32 = 32;
/// Opening units per inference proof: the bound (C-9) and the ledger count today.
pub const PT42_MAX_OPENING_UNITS: usize = 18;
pub const PT42_UNITS_TODAY: usize = 17;
/// Opening units the DB form adds: 0, its 3 finals ride the layer opening (O-D5).
pub const DB_OPENING_UNITS_ADDED: usize = 0;
/// C2' claims per layer, at most (`N + 3 <= 4,096`, E-20 (7)).
pub const LAYER_CLAIM_CAP: usize = 4096;

pub const DEN_PAD_COORDS: usize = 3;

pub const DB_MASK_SUM_VALUES: usize = 1;

pub const DB_FINALS_MASKED: usize = DEN_SLOTS + DEN_PAD_COORDS + 1;
/// Coefficients per round of the mask polynomial `h(x) = sum_j s_j(x_j)`, `deg s_j = 2`.
pub const DB_MASK_COEFFS: usize = 3;

pub const NAME_DEN_CLAIMS_IN_CLEAR: &str = "Den claim values in clear at 0xF6 (masked form only)";
/// Name of the refusal of a non-empty `D_b` field in a commit-form file.
pub const NAME_D_B_IN_CLEAR: &str = "D_b in clear in a commit-form statement";
/// Bytes of the removed W1 field per layer at `1x4096x16`: `2^17` u32 values.
pub const W1_D_BYTES_1X4096X16: u64 = 524_288;

/// Smallest `k` with `2^k >= n` (0 at `n <= 1`).
pub fn ceil_log2(n: usize) -> u32 {
    if n <= 1 { 0 } else { usize::BITS - (n - 1).leading_zeros() }
}

/// The 3 cell slots of the Den stack, in main order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenCol {
    U,
    Ul,
    C,
}

impl DenCol {
    pub const ALL: [DenCol; DEN_SLOTS] = [DenCol::U, DenCol::Ul, DenCol::C];
    pub fn index(self) -> usize {
        self as usize
    }
}

/// The 3 Den prologue trees, in stack order (E-20 (2): slots 467, 468, 469).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenTree {
    Ul,
    UTop,
    C,
}

impl DenTree {
    pub const ALL: [DenTree; DEN_TREES] = [DenTree::Ul, DenTree::UTop, DenTree::C];
    /// Position among the 3 Den trees; also the index `i` of its leaf claim in DB.
    pub fn pos(self) -> usize {
        self as usize
    }
    /// Range tag `b_t` (limb width).
    pub fn tag(self) -> u32 {
        match self {
            DenTree::Ul => TAG_UL,
            DenTree::UTop => TAG_UTOP,
            DenTree::C => TAG_C,
        }
    }
}

/// Which side of the version-4 / version-6 line a statement byte is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DbForm {
    /// `D_b` in clear on `exp/denom` (version 4 and DEV `0xF4`, `0xF5`).
    Absorb,
    /// `D_b` committed in the main (E-20 r3), exact byte `0xF6` only.
    Commit,
}

/// The form at a statement byte: `Commit` at exactly `0xF6`.
pub fn form_at(stmt: u8) -> DbForm {
    if is_v6zk(stmt) { DbForm::Commit } else { DbForm::Absorb }
}

/// CONTROL, must FAIL [`inert_at_every_other_byte`]: keyed on `base_version == 4`.
pub fn form_at_by_base_version(stmt: u8) -> DbForm {
    if base_version(stmt) == STMT_V4 { DbForm::Commit } else { DbForm::Absorb }
}

/// `Ok` if `f` answers `Absorb` at every byte but `0xF6`/`0xF7` (`is_v6zk`) and `Commit` there;
/// else the first byte where it does not.
pub fn inert_at_every_other_byte(f: impl Fn(u8) -> DbForm) -> Result<(), u8> {
    for b in 0..=255u8 {
        let want = if is_v6zk(b) { DbForm::Commit } else { DbForm::Absorb };
        if f(b) != want {
            return Err(b);
        }
    }
    Ok(())
}

/// Every refusal of the D_b commit, by name. `name()` is the text a test asserts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DbRefusal {
    /// A commit-form check was asked at a byte other than `0xF6`.
    NotV6zkByte,
    /// `D_b` field count other than 0 at `0xF6` (CC-45; site ProofShape; T-DB-CLR).
    DbInClear,
    /// Shape the layout cannot hold (log_s, heads or blocks out of range).
    Shape,
    /// Cell slots or prologue trees other than 3.
    DenSlotCount,
    /// A Den tree not at its stack slot, or in another order (T-DB-8).
    DenStackOrder,
    /// Den cells at a root other than the one the C2' opening is bound to.
    DenRootMismatch,
    /// A claim count other than `N_D` (E3 `2 H NB`, requant `2 H`).
    ClaimCount,
    /// DB round count or a round message length other than `n_Den` x 3.
    RoundCount,
    /// A DB finals frame other than 3 values.
    FinalsCount,
    /// DB final check or a leaf-claim mismatch (site DClaimBatch).
    DClaimBatch,
    /// The C2' layer opening of the 3 DB finals disagrees with the committed cells.
    C2pOpening,
    /// An honest-range `D` outside `[1, 2^dmb]` at prove time.
    DenRange,
    /// Total opening units above 18 (PT-42, C-9).
    OpeningUnitBudget,
    /// The DB form asks for an opening unit of its own (E-20 (5): 0 units, O-D5).
    DbOwnOpening,
    /// Layer claim list above the C2' bound `N + 3 <= 4,096`.
    LayerClaimBound,

    DenClaimsInClear,

    DenPadFinals,

    DenPadCells,

    DenPadRegion,

    DenMaskSum,

    DenMaskClosing,

    DenMaskRegion,
    /// Form A1 (no DB prologue): the DB proof carries a Den range stack.
    DenA1Stack,
}

/// Name of [`DbRefusal::DenA1Stack`].
pub const NAME_DB_A1_STACK: &str = "DB closing form A1 carries a Den range stack (no DB prologue)";

impl DbRefusal {
    pub fn name(self) -> &'static str {
        match self {
            DbRefusal::NotV6zkByte => "D_b commit form asked at a byte other than 0xF6",
            DbRefusal::DbInClear => NAME_D_B_IN_CLEAR,
            DbRefusal::Shape => "Den shape outside the registered layout",
            DbRefusal::DenSlotCount => "Den stack is not 3 slots and 3 trees",
            DbRefusal::DenStackOrder => "Den tree not at its stack slot (T-DB-8)",
            DbRefusal::DenRootMismatch => "Den commitment root differs from the C2P_MAIN root",
            DbRefusal::ClaimCount => "DB claim count differs from N_D",
            DbRefusal::RoundCount => "DB round count or length differs from n_Den x 3",
            DbRefusal::FinalsCount => "DB finals are not 3 values",
            DbRefusal::DClaimBatch => "DClaimBatch",
            DbRefusal::C2pOpening => "C2' opening of the DB finals disagrees with the Den cells",
            DbRefusal::DenRange => "D outside [1, 2^dmb]",
            DbRefusal::OpeningUnitBudget => "19th opening unit (PT-42: at most 18)",
            DbRefusal::DbOwnOpening => "DB asks for its own opening unit (E-20 (5): 0 units)",
            DbRefusal::LayerClaimBound => "layer claim list above 4,096 (N + 3)",
            DbRefusal::DenClaimsInClear => NAME_DEN_CLAIMS_IN_CLEAR,
            DbRefusal::DenPadFinals => "DB masked finals are not 7 values (3 columns, 3 pad coordinates and the mask)",
            DbRefusal::DenPadCells => "Den pad column does not hold the claim list (or the field is not GF(p^3))",
            DbRefusal::DenPadRegion => "Den pad region overlaps the Den slots or is misaligned",
            DbRefusal::DenMaskSum => "DB mask sum frame is not 1 value in the masked form (or present in the clear form)",
            DbRefusal::DenMaskClosing => "DB mask polynomial at the DB point differs from the committed mask cells",
            DbRefusal::DenMaskRegion => "Den mask region overlaps the pad region, is misaligned, or the pad column has no filler cell",
            DbRefusal::DenA1Stack => NAME_DB_A1_STACK,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenShape {
    pub log_s: u32,
    pub heads: usize,
    /// E3 blocks per head `NB`.
    pub e3_blocks: usize,
}

impl DenShape {
    pub fn new(log_s: u32, heads: usize, e3_blocks: usize) -> Result<DenShape, DbRefusal> {
        let s = DenShape { log_s, heads, e3_blocks };
        if log_s < 1 || heads == 0 || e3_blocks == 0 || s.n_den() > 30 || heads > (1 << 12) {
            return Err(DbRefusal::Shape);
        }
        Ok(s)
    }
    /// `1x4096x16`: S 4096, H 32, NB 4.
    pub fn registered_4096() -> DenShape {
        DenShape { log_s: 12, heads: HEADS_REGISTERED, e3_blocks: E3_BLOCKS_REGISTERED }
    }
    /// `PE(1, 128, *)`: S 128, H 32, NB 4.
    pub fn registered_128() -> DenShape {
        DenShape { log_s: 7, heads: HEADS_REGISTERED, e3_blocks: E3_BLOCKS_REGISTERED }
    }
    pub fn hb(&self) -> u32 {
        ceil_log2(self.heads)
    }
    /// Column variables of a Den slot: 17 at `1x4096x16`, 12 at S = 128.
    pub fn n_den(&self) -> usize {
        (self.log_s + self.hb()) as usize
    }
    pub fn s(&self) -> usize {
        1usize << self.log_s
    }
    /// Cells per slot `2^n_Den` (131,072 at `1x4096x16`).
    pub fn cells_per_slot(&self) -> usize {
        1usize << self.n_den()
    }
    /// Main cells the Den stack adds: `3 x 2^n_Den` (393,216 at `1x4096x16`).
    pub fn den_cells(&self) -> usize {
        DEN_SLOTS * self.cells_per_slot()
    }
    /// Depth of the Den prologue trees: `n_Den + 1` (18 at `1x4096x16`).
    pub fn tree_depth(&self) -> usize {
        self.n_den() + 1
    }
    /// E3 claim values sent per layer: `2 H NB` (a and b of every block).
    pub fn n_e3_values(&self) -> usize {
        2 * self.heads * self.e3_blocks
    }
    /// Requant claim values per layer: `2 H` (a_h and b_h of every head).
    pub fn n_req_values(&self) -> usize {
        2 * self.heads
    }
    /// The 3 leaf claims, derived by the verifier from the Den trees.
    pub fn n_leaf_claims(&self) -> usize {
        DEN_TREES
    }
    /// `N_D = 2 (H NB + H) + 3` (323 at every registered layout).
    pub fn n_claims(&self) -> usize {
        self.n_e3_values() + self.n_req_values() + DEN_TREES
    }

    pub fn n_masked_values(&self) -> usize {
        self.n_e3_values() + self.n_req_values()
    }

    pub fn pad_vars(&self) -> usize {
        ceil_log2(self.n_claims()) as usize
    }

    pub fn pad_cells(&self) -> usize {
        1usize << self.pad_vars()
    }
    /// The pad column sits inside the `n_Den` variables of the DB sum-check.
    pub fn pad_fits(&self) -> bool {
        self.pad_vars() <= self.n_den()
    }

    pub fn pad_tail(&self) -> usize {
        self.pad_cells() - self.n_claims()
    }

    pub fn mask_coeffs(&self) -> usize {
        DB_MASK_COEFFS * self.n_den()
    }
    /// Variables of 1 mask coordinate column, `ceil(log2 (3 n_Den))` (6 at `n_Den` 17).
    pub fn mask_vars(&self) -> usize {
        ceil_log2(self.mask_coeffs()) as usize
    }
    /// Cells of 1 mask coordinate column (64 at `n_Den` 17).
    pub fn mask_cells(&self) -> usize {
        1usize << self.mask_vars()
    }

    pub fn e3_claim_index(&self, head: usize, block: usize, which: usize) -> Option<usize> {
        if head >= self.heads || block >= self.e3_blocks || which > 1 {
            return None;
        }
        Some(DEN_TREES + 2 * (head * self.e3_blocks + block) + which)
    }

    pub fn req_claim_index(&self, head: usize, which: usize) -> Option<usize> {
        if head >= self.heads || which > 1 {
            return None;
        }
        Some(DEN_TREES + self.n_e3_values() + 2 * head + which)
    }
    /// Index of cell `(r, h)`: row bits low (`r + S h`).
    pub fn cell(&self, r: usize, h: usize) -> usize {
        r + self.s() * h
    }
    /// `E` values per layer on the wire: claims, DB rounds (3 per round), finals 3,
    /// un-stack 3 (no roots).
    pub fn sent_values(&self) -> usize {
        self.n_e3_values() + self.n_req_values() + 3 * self.n_den() + 3 + DEN_TREES
    }

    pub fn sent_values_masked(&self) -> usize {
        self.sent_values() + DEN_PAD_COORDS + 1 + DB_MASK_SUM_VALUES
    }

    pub fn wire_values(&self) -> usize {
        self.sent_values() + 2 * DEN_TREES
    }
}

/// How the H-7 rows of the Den slots stand at a shape (E-20 (8), E-23 (2), (6)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenH7 {
    /// `1x4096x16`: rows `u, c` and rows `ul`, of `cells` per slot.
    Rows { u_c: u64, ul: u64, cells: usize },
    /// `PE(1, 128, *)`: `u, c` on the closed exemption list (rows above the cells).
    Exempt { rows: u64, avail: u64 },
}

/// The registered H-7 figures. `None` for a shape the ledger has no row for.
pub fn den_h7(shape: &DenShape) -> Option<DenH7> {
    if *shape == DenShape::registered_4096() {
        return Some(DenH7::Rows { u_c: 5_781, ul: 129, cells: 1 << 17 });
    }
    if *shape == DenShape::registered_128() {
        return Some(DenH7::Exempt { rows: 4_311, avail: 4_096 });
    }
    None
}

/// Is a run at this shape hiding evidence for D_b? Never at an exempt shape.
pub fn den_hiding_evidence(shape: &DenShape) -> bool {
    matches!(den_h7(shape), Some(DenH7::Rows { .. }))
}

/// Test registry of the Den cell slots in the main (the RPCS row is OWED). Slot
/// `k` of [`DenCol::ALL`] sits at `base + k 2^n_Den`, aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenRegistry {
    pub base: usize,
}

impl DenRegistry {
    pub fn offset(&self, shape: &DenShape, col: DenCol) -> usize {
        self.base + col.index() * shape.cells_per_slot()
    }
    /// Aligned to the stack size (the stack is aligned in the main, E-20 (1)).
    pub fn is_aligned(&self, shape: &DenShape) -> bool {
        self.base % shape.cells_per_slot() == 0
    }

    pub fn pad_offset(&self, shape: &DenShape, coord: usize) -> usize {
        self.base + shape.den_cells() + coord * shape.pad_cells()
    }
    /// First cell after the pad region.
    pub fn pad_end(&self, shape: &DenShape) -> usize {
        self.pad_offset(shape, DEN_PAD_COORDS)
    }
    /// The pad region is aligned to its own size and starts after the Den slots.
    pub fn pad_region_ok(&self, shape: &DenShape) -> bool {
        shape.pad_fits() && self.is_aligned(shape) && self.pad_offset(shape, 0) % shape.pad_cells() == 0
    }

    pub fn mask_offset(&self, shape: &DenShape, coord: usize) -> usize {
        self.pad_end(shape) + coord * shape.mask_cells()
    }
    /// First cell after the mask region.
    pub fn mask_end(&self, shape: &DenShape) -> usize {
        self.mask_offset(shape, DEN_PAD_COORDS)
    }
    /// The mask region is aligned to its own size, follows the pad region, and the pad column
    /// has at least 1 filler cell.
    pub fn mask_region_ok(&self, shape: &DenShape) -> bool {
        self.pad_region_ok(shape) && shape.pad_tail() >= 1 && self.mask_offset(shape, 0) % shape.mask_cells() == 0
    }
}

/// What the verifier counts on the wire of 1 layer of a commit-form file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DbWireCounts {
    /// Count of the `D_b` field (the empty vec is `u64 0`).
    pub d_b_count: u64,
    pub den_slots: usize,
    pub den_trees: usize,
    pub e3_values: usize,
    pub req_values: usize,
    /// Length of every DB round message, in round order.
    pub round_lens: Vec<usize>,
    pub finals: usize,
    /// Values of the `S_H_db` frame (0 in the clear form, 1 in the masked form).
    pub mask_sum: usize,
}

/// `D_b` field of a commit-form file: only the empty vec, only at `0xF6`.
/// Inert at every other byte (they keep the version-4 field).
pub fn check_clear_d_b(stmt: u8, d_b_count: u64) -> Result<(), DbRefusal> {
    if is_v6zk(stmt) && d_b_count != 0 {
        return Err(DbRefusal::DbInClear);
    }
    Ok(())
}

/// The commit form is asked only at `0xF6`.
pub fn require_commit_form(stmt: u8) -> Result<(), DbRefusal> {
    if is_v6zk(stmt) { Ok(()) } else { Err(DbRefusal::NotV6zkByte) }
}

/// Screen of the wire counts of 1 layer, before any event. Order: byte, clear
/// field, slot and tree count, claim counts, rounds, finals.
pub fn check_layer_wire(stmt: u8, shape: &DenShape, w: &DbWireCounts) -> Result<(), DbRefusal> {
    require_commit_form(stmt)?;
    check_clear_d_b(stmt, w.d_b_count)?;
    if w.den_slots != DEN_SLOTS || w.den_trees != DEN_TREES {
        return Err(DbRefusal::DenSlotCount);
    }
    if w.e3_values != shape.n_e3_values() || w.req_values != shape.n_req_values() {
        return Err(DbRefusal::ClaimCount);
    }
    if w.round_lens.len() != shape.n_den() || w.round_lens.iter().any(|&l| l != 3) {
        return Err(DbRefusal::RoundCount);
    }
    if w.finals != DEN_SLOTS {
        return Err(DbRefusal::FinalsCount);
    }
    if w.mask_sum != 0 {
        return Err(DbRefusal::DenMaskSum);
    }
    Ok(())
}

pub fn check_layer_wire_masked(stmt: u8, shape: &DenShape, w: &DbWireCounts) -> Result<(), DbRefusal> {
    require_commit_form(stmt)?;
    check_clear_d_b(stmt, w.d_b_count)?;
    if !shape.pad_fits() {
        return Err(DbRefusal::DenPadCells);
    }
    if shape.pad_tail() == 0 {
        return Err(DbRefusal::DenMaskRegion);
    }
    if w.den_slots != DEN_SLOTS || w.den_trees != DEN_TREES {
        return Err(DbRefusal::DenSlotCount);
    }
    if w.e3_values != shape.n_e3_values() || w.req_values != shape.n_req_values() {
        return Err(DbRefusal::ClaimCount);
    }
    if w.round_lens.len() != shape.n_den() || w.round_lens.iter().any(|&l| l != 3) {
        return Err(DbRefusal::RoundCount);
    }
    if w.finals == DEN_SLOTS {
        return Err(DbRefusal::DenClaimsInClear);
    }
    if w.finals != DB_FINALS_MASKED {
        return Err(DbRefusal::DenPadFinals);
    }
    if w.mask_sum != DB_MASK_SUM_VALUES {
        return Err(DbRefusal::DenMaskSum);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenClaimForm {
    /// `a_b, b_b, a_h, b_h` as the Den columns evaluate: W-dependent clear values.
    Clear,
    /// `value + pad`, the pad a committed cell of the pad column.
    Masked,
}

/// Byte gate of the Den claim form: at exact `0xF6` the clear form is refused by name and the
/// masked form stands; at every other byte the masked form is refused and the clear form
/// passes (the version-4 and DEV `0xF4`, `0xF5` wires carry no Den claim pair at all).
pub fn check_den_claim_form(stmt: u8, form: DenClaimForm) -> Result<(), DbRefusal> {
    match (is_v6zk(stmt), form) {
        (true, DenClaimForm::Clear) => Err(DbRefusal::DenClaimsInClear),
        (true, DenClaimForm::Masked) => Ok(()),
        (false, DenClaimForm::Clear) => Ok(()),
        (false, DenClaimForm::Masked) => Err(DbRefusal::NotV6zkByte),
    }
}

/// The Den trees sit at `base, base + 1, base + 2` in the order `ul, u top, c`,
/// after every version-4 tree (`base` = their count; 467 at `1x4096x16`).
pub fn check_stack_order(n_base_trees: usize, slots: &[(DenTree, usize)]) -> Result<(), DbRefusal> {
    if slots.len() != DEN_TREES {
        return Err(DbRefusal::DenSlotCount);
    }
    for (k, t) in DenTree::ALL.iter().enumerate() {
        if slots[k] != (*t, n_base_trees + t.pos()) {
            return Err(DbRefusal::DenStackOrder);
        }
    }
    Ok(())
}

/// The pinned stack of `1x4096x16`: 467, 468, 469, 470 trees, 512 slots, 9 bits.
pub fn check_stack_geometry_1x4096x16(n_trees: usize, slots: usize) -> Result<(), DbRefusal> {
    let bits = ceil_log2(n_trees);
    if n_trees != TREE_STACK_TREES_1X4096X16 || slots != TREE_STACK_SLOTS_1X4096X16 || bits != 9 {
        return Err(DbRefusal::DenStackOrder);
    }
    Ok(())
}

/// The Den cells are bound to the root the C2' opening checks.
pub fn check_main_root(expected: &[u8; 32], got: &[u8; 32]) -> Result<(), DbRefusal> {
    if expected == got { Ok(()) } else { Err(DbRefusal::DenRootMismatch) }
}

/// How the DB finals are opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DbOpening {
    /// 3 claims of the layer C2' claim list, opened once by the layer opening (O-D5).
    LayerClaimList,
    /// A unit of its own (the form E-20 forbids).
    OwnUnit,
}

/// Opening units of the proof with the DB form: `base + DB units`. Refuses a
/// 19th unit by name, and a DB form that asks for a unit of its own.
pub fn check_opening_units(base_units: usize, db: DbOpening) -> Result<usize, DbRefusal> {
    let added = match db {
        DbOpening::LayerClaimList => DB_OPENING_UNITS_ADDED,
        DbOpening::OwnUnit => 1,
    };
    let total = base_units + added;
    if total > PT42_MAX_OPENING_UNITS {
        return Err(DbRefusal::OpeningUnitBudget);
    }
    if db == DbOpening::OwnUnit {
        return Err(DbRefusal::DbOwnOpening);
    }
    Ok(total)
}

/// `N + 3 <= 4,096`: the layer claims before the 3 DB finals plus the 3 finals.
pub fn check_layer_claim_bound(claims_before_db: usize) -> Result<(), DbRefusal> {
    if claims_before_db + DEN_SLOTS > LAYER_CLAIM_CAP {
        return Err(DbRefusal::LayerClaimBound);
    }
    Ok(())
}

/// `D` in `[1, 2^dmb]`, inclusive at the top edge (`S 2^20 = 2^32` at S = 4096).
pub fn check_d_range(d: u64) -> Result<(), DbRefusal> {
    if d == 0 || d > (1u64 << DMB) { Err(DbRefusal::DenRange) } else { Ok(()) }
}

/// `(ul, u_top, c)` of an honest `D`: `u = (D - 1) >> 1`, `ul = u mod 2^24`,
/// `u_top = (u - ul) / 2^24` (7 bits), `c = (D - 1) mod 2`.
pub fn decompose_d(d: u64) -> Result<(u64, u64, u64), DbRefusal> {
    check_d_range(d)?;
    let u = (d - 1) >> 1;
    let ul = u & ((1 << UL_BITS) - 1);
    Ok((ul, u >> UL_BITS, (d - 1) & 1))
}
