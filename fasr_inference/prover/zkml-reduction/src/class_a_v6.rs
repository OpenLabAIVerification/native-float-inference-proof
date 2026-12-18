use crate::fasr_next::field::{B, ChallengeField, eq_eval, interp_at};
use crate::fasr_next::fs::{FsChain, Tag, absorb_ext, ext_bytes};
use crate::fasr_next::msc::{CellSource, LinClaim, LinTerm, eval_term};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use crate::goldilocks::Goldilocks3;
use crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES;
use crate::resident::reduce::masked_port::{ClearPart, VF_AT_C1A, VF_PER_LAYER, vf_part};
use crate::skel::mask_slot::{OEND_C1B_OWNERS, OEND_SCAL_CELLS_C1B, oend_scal_cell};
use crate::skel::v4port::NAME_FT_FAMILY;
use ark_ff::{Field, One, Zero};
use std::collections::BTreeMap;
use zkml_verifier::fasr_next::is_v6zk;

/// The challenge field of this module.
pub type E = Goldilocks3;

/// The only statement byte on which this module acts.
pub const BYTE_V6ZK: u8 = zkml_verifier::fasr_next::STMT_DEV_V6ZK;

// ---------------------------------------------------------------- names

/// pt69_r2 section 5, route (a): the live port FT arm.
pub const NAME_ARM: &str = "port FT arm under policy 0x07 at version 6";
/// pt69_r2 section 5, NC-13: a clear `m_at`.
pub const NAME_M_AT: &str = "port FT m_at in clear at version 6";
/// pt69_r2 section 5: clear `root_p`, `root_q`.
pub const NAME_ROOT: &str = "port FT root in clear at version 6";
/// pt69_r2 section 5: clear level 0 children.
pub const NAME_LEVEL0: &str = "port FT level 0 child in clear at version 6";
/// pt69_r2 section 5: clear children (a0, b0, a1, b1) at level >= 1.
pub const NAME_CHILD: &str = "port FT child in clear at version 6";
/// pt69_r2 section 5: offset not in the eq factor or leaf closing not linear.
pub const NAME_OFFSET: &str = "port FT offset claim not bound";
/// pt69_r2 section 5: 2 children share 1 scalar address.
pub const NAME_SHARED: &str = "port FT scalar shared by two children";
/// pt69_r2 section 5: r_t on the Boolean cube (A8).
pub const NAME_BOOLEAN: &str = "port FT mask coordinate on the Boolean cube";
/// C7 (not in the section 5 table): a scalar bound after a challenge of its level.
pub const NAME_LATE: &str = "port FT scalar committed after the level challenge";
/// C8 (not in the section 5 table): a scalar group read by 2 claims.
pub const NAME_READ_TWICE: &str = "port FT scalar read by two claims";
/// A closing claim of the side does not meet its opened cells.
pub const NAME_CLOSING: &str = "port FT closing claim not met";
/// A wire or statement shape the verifier cannot index.
pub const NAME_SHAPE: &str = "port FT masked level shape";
/// CB-3: a round message whose degree is not 5 at t and 3 elsewhere.
pub const NAME_DEGREE: &str = "port FT round message degree not the masked degree";
/// B-7: x_batch.0 of layer 0 has no home opening bound at `O_end` (no home, or no binding).
pub const NAME_CLASS_A_HOME_OPEN: &str = "class A x_batch.0 of layer 0 has no home at version 6";
/// B-7: a x_batch home that belongs to another layer (a cross-layer swap).
pub const NAME_OEND_LAYER: &str = "class A x_batch home bound to another layer";
/// B-7: a x_batch.0 home outside the `x0` owner band of `O_end`, or outside the region.
pub const NAME_OEND_HOME: &str = "class A x_batch.0 home not the O_end x0 group";
/// B-7: the home is not bound to the N3 slot 0 certificate (slot, root or certificate digest).
pub const NAME_OEND_SLOT0: &str = "class A x_batch.0 home not bound to the N3 slot 0 certificate";
/// B-7: the home is not bound to the head replacement (the bytes the head units absorb).
pub const NAME_OEND_HEAD: &str = "class A x_batch.0 home not bound to the head replacement";
/// B-7: the cells of the home do not open to the commitment of the home.
pub const NAME_OEND_OPENING: &str = "class A x_batch.0 O_end opening does not meet its commitment";
/// R-A1 (errata A.6): a class A offset term missing, doubled or at another home.
pub const NAME_CLASS_A_TERM: &str = "masked input offset term missing from the closing";
/// Part 7 at 0xF5: the layer 0 home of x_batch.0 needs the N3 slot 0 certificate, which exists at
/// 0xF6 only (a version 4 proof has no row-scale certificate), so part 7 is refused at 0xF5 by name.
pub const NAME_P7_NO_N3_AT_F5: &str = "part 7 x_batch.0 home needs the N3 slot 0 certificate, which exists at 0xF6 only";
/// Part 7: the N3 certificate note of the proof is missing, repeated with other values, or from another byte.
pub const NAME_P7_N3_NOTE: &str = "part 7 N3 slot 0 certificate note missing, conflicting or from another byte";
/// Part 7: the prover excluded the Z-L7 claim of a masked final that has no note of its masked hand-off.
pub const NAME_P7_NO_NOTE: &str = "part 7 masked final has no note of its masked hand-off";
/// Part 7: the byte of the statement and the byte of the verifier layout do not agree on part 7.
pub const NAME_P7_BYTE: &str = "part 7 key differs between the statement byte and the layout byte";

pub const LEMMA_NAMES: [&str; 8] = [NAME_CHILD, NAME_ROOT, NAME_LEVEL0, NAME_M_AT, NAME_OFFSET, NAME_SHARED, NAME_BOOLEAN, NAME_ARM];

/// Names of this module that no tree file holds yet (each must be free). The 2 class A clear
/// names of Z3C-3 are gone (C3-2): a clear class A final is refused by the production name of its
/// part (`ClearPart::AvFinal.name()`, `ClearPart::VfinalA.name()`), as spec row 12 says.
pub const NEW_NAMES: [&str; 20] = [
    NAME_ARM,
    NAME_M_AT,
    NAME_ROOT,
    NAME_LEVEL0,
    NAME_CHILD,
    NAME_OFFSET,
    NAME_SHARED,
    NAME_BOOLEAN,
    NAME_LATE,
    NAME_READ_TWICE,
    NAME_CLOSING,
    NAME_SHAPE,
    NAME_DEGREE,
    NAME_CLASS_A_HOME_OPEN,
    NAME_OEND_LAYER,
    NAME_OEND_HOME,
    NAME_OEND_SLOT0,
    NAME_OEND_HEAD,
    NAME_OEND_OPENING,
    NAME_CLASS_A_TERM,
];

/// A refusal, by name. The declaration order IS the precedence (see the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Refusal {
    /// Rank 0: a live port FT arm (`RowscaleMult`, `LimbMult`).
    Arm,
    /// Rank 1: a port FT call with no registered site (existing name).
    FtFamily,
    Root,
    Level0,
    Child,
    MAt,
    ClassAPart6,
    ClassAPart7,
    ClassAHomeOpen,
    OEndLayer,
    OEndHome,
    OEndSlot0,
    OEndHead,
    OEndOpening,
    ClassATerm,
    Shape,
    Degree,
    Late,
    ReadTwice,
    Shared,
    Boolean,
    Offset,
    Closing,
}

impl Refusal {
    pub fn name(self) -> &'static str {
        match self {
            Refusal::Arm => NAME_ARM,
            Refusal::FtFamily => NAME_FT_FAMILY,
            Refusal::Root => NAME_ROOT,
            Refusal::Level0 => NAME_LEVEL0,
            Refusal::Child => NAME_CHILD,
            Refusal::MAt => NAME_M_AT,
            // C3-2 (spec row 12): 1 refusal, 1 name: the production name of the part.
            Refusal::ClassAPart6 => ClearPart::AvFinal.name(),
            Refusal::ClassAPart7 => ClearPart::VfinalA.name(),
            Refusal::ClassAHomeOpen => NAME_CLASS_A_HOME_OPEN,
            Refusal::OEndLayer => NAME_OEND_LAYER,
            Refusal::OEndHome => NAME_OEND_HOME,
            Refusal::OEndSlot0 => NAME_OEND_SLOT0,
            Refusal::OEndHead => NAME_OEND_HEAD,
            Refusal::OEndOpening => NAME_OEND_OPENING,
            Refusal::ClassATerm => NAME_CLASS_A_TERM,
            Refusal::Shape => NAME_SHAPE,
            Refusal::Degree => NAME_DEGREE,
            Refusal::Late => NAME_LATE,
            Refusal::ReadTwice => NAME_READ_TWICE,
            Refusal::Shared => NAME_SHARED,
            Refusal::Boolean => NAME_BOOLEAN,
            Refusal::Offset => NAME_OFFSET,
            Refusal::Closing => NAME_CLOSING,
        }
    }

    /// The precedence rank: lower fires first.
    pub fn rank(self) -> usize {
        self as usize
    }
}

/// The lowest-rank refusal of a set (the one a verifier of this module reports).
pub fn first_refusal(all: &[Refusal]) -> Option<Refusal> {
    all.iter().copied().min()
}

/// What an entry point did: it did not act, or it ran and found no refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Inert,
    Engaged,
}

// ---------------------------------------------------------------- options

/// Gate keys. Production has 1 key: the exact byte 0xF6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyMode {
    Exact,
    /// PLANTED: keys on `base_version`, so it also fires at 0x04, 0xF4, 0xF5.
    #[cfg(any(test, feature = "test-support"))]
    BaseVersion,
}

fn applies(key: KeyMode, byte: u8) -> bool {
    match key {
        KeyMode::Exact => is_v6zk(byte),
        #[cfg(any(test, feature = "test-support"))]
        KeyMode::BaseVersion => zkml_verifier::fasr_next::base_version(byte) == 4 || is_v6zk(byte),
    }
}

/// The checks that a control can switch off (test builds only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    ArmRowscale,
    ArmLimb,
    NoSite,
    Root,
    Level0,
    Child,
    MAtVirtual,
    MAtShared,
    CommitOrder,
    CommitBind,
    ReadOnce,
    Boolean,
    Leaf,
    SharedLayout,
    Closing,
    ClassAClear,
    ClassAHome,
    ClassATerm,
    OEndLayer,
    OEndHome,
    OEndSlot0,
    OEndHead,
    OEndOpening,
    X0Kappa,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Checks {
    disabled: u32,
}

impl Checks {
    pub fn all() -> Self {
        Checks { disabled: 0 }
    }
    pub fn enabled(&self, c: Check) -> bool {
        self.disabled & (1u32 << c as u32) == 0
    }
    /// Is every check on (the production setting)?
    pub fn is_all(&self) -> bool {
        self.disabled == 0
    }
    /// Switch 1 check off (a control).
    #[cfg(any(test, feature = "test-support"))]
    pub fn off(mut self, c: Check) -> Self {
        self.disabled |= 1u32 << c as u32;
        self
    }
}

/// How the offset of the previous level reaches the closing (pt69_r2 step 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetForm {
    /// CB-4' in form (b): the offset is inside the eq factor, the closing
    /// coefficient is `eps eq(z', g)`.
    EqFactor,
    /// PLANTED CB-4: the flat `off / 2^j`. The honest chain fails under it.
    #[cfg(any(test, feature = "test-support"))]
    Flat,
}

/// Where the scalar commitment of a level is absorbed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// C7: before the first challenge of the level.
    CommitFirst,
    /// PLANTED: after the first challenge (lambda) of the level.
    #[cfg(any(test, feature = "test-support"))]
    Late,
}

#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub checks: Checks,
    pub key: KeyMode,
    pub form: OffsetForm,
    pub order: Order,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { checks: Checks::all(), key: KeyMode::Exact, form: OffsetForm::EqFactor, order: Order::CommitFirst }
    }
}

// ---------------------------------------------------------------- D1 route (a) and NC-13

/// The 7 production callers of the port FT verifier (pt69_r2 section 7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PortArm {
    /// `committed_rowscale.rs`, site `Site::RowscaleMult`: LIVE (virtual arm).
    RowscaleMult,
    /// `committed_logit_row.rs`, site `Site::LimbMult`: LIVE (shared arm, 2 alpha instances).
    LimbMult,
    /// `committed_requant.rs`: no site.
    Requant,
    /// `committed_wide_exp.rs`, first call: no site.
    WideExpA,
    /// `committed_wide_exp.rs`, second call: no site.
    WideExpB,
    /// `committed_cast_lean.rs`: no site.
    CastLean,
    /// `embed_scatter.rs`: no site.
    EmbedScatter,
}

impl PortArm {
    pub const ALL: [PortArm; 7] = [
        PortArm::RowscaleMult,
        PortArm::LimbMult,
        PortArm::Requant,
        PortArm::WideExpA,
        PortArm::WideExpB,
        PortArm::CastLean,
        PortArm::EmbedScatter,
    ];
    /// The 2 arms that carry a registered site (and so are live at version 4).
    pub fn is_live(self) -> bool {
        matches!(self, PortArm::RowscaleMult | PortArm::LimbMult)
    }
    /// The source file of the call (a scan test reads it).
    pub fn caller_file(self) -> &'static str {
        match self {
            PortArm::RowscaleMult => "committed_rowscale.rs",
            PortArm::LimbMult => "committed_logit_row.rs",
            PortArm::Requant => "committed_requant.rs",
            PortArm::WideExpA | PortArm::WideExpB => "committed_wide_exp.rs",
            PortArm::CastLean => "committed_cast_lean.rs",
            PortArm::EmbedScatter => "embed_scatter.rs",
        }
    }
    fn check(self) -> Check {
        match self {
            PortArm::RowscaleMult => Check::ArmRowscale,
            PortArm::LimbMult => Check::ArmLimb,
            _ => Check::NoSite,
        }
    }
}

pub const DECLARED_CLEAR: [ClearField; 0] = [];

/// A port FT wire field that may not be in clear at 0xF6.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClearField {
    Root,
    Level0,
    Child,
    /// `proof.m_at` of the virtual arm (RowscaleMult).
    MAtVirtual,
    /// `shared.m_at[k]` of the shared arm (LimbMult).
    MAtShared,
}

impl ClearField {
    pub const ALL: [ClearField; 5] =
        [ClearField::Root, ClearField::Level0, ClearField::Child, ClearField::MAtVirtual, ClearField::MAtShared];
    pub fn refusal(self) -> Refusal {
        match self {
            ClearField::Root => Refusal::Root,
            ClearField::Level0 => Refusal::Level0,
            ClearField::Child => Refusal::Child,
            ClearField::MAtVirtual | ClearField::MAtShared => Refusal::MAt,
        }
    }
    fn check(self) -> Check {
        match self {
            ClearField::Root => Check::Root,
            ClearField::Level0 => Check::Level0,
            ClearField::Child => Check::Child,
            ClearField::MAtVirtual => Check::MAtVirtual,
            ClearField::MAtShared => Check::MAtShared,
        }
    }
}

/// What a port FT call puts on the wire, as far as the 0xF6 gates read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortFtWire {
    /// The arm whose call this is. `None`: a field-level call with no arm entry
    /// (a legacy wire, or a route (b) caller after Z-L8 for port pairs exists).
    pub arm: Option<PortArm>,
    pub root: bool,
    pub level0: bool,
    pub child: bool,
    pub m_at_virtual: bool,
    pub m_at_shared: [bool; SHARED_ALPHA_INSTANCES],
}

impl PortFtWire {
    /// A wire with no arm and no clear field.
    pub fn bare() -> Self {
        PortFtWire { arm: None, root: false, level0: false, child: false, m_at_virtual: false, m_at_shared: [false; SHARED_ALPHA_INSTANCES] }
    }
}

/// Gate of the ARM at the entry of the call. At 0xF6 every arm is refused: a live arm by
/// `NAME_ARM`, a call with no site by the existing `NAME_FT_FAMILY` (version 4 already
/// refuses it, and `active()` is true at 0xF6). At any other byte the module is inert.
pub fn gate_arm(byte: u8, arm: PortArm, o: &Opts) -> Result<Gate, Refusal> {
    if !applies(o.key, byte) {
        return Ok(Gate::Inert);
    }
    if !o.checks.enabled(arm.check()) {
        return Ok(Gate::Engaged);
    }
    Err(if arm.is_live() { Refusal::Arm } else { Refusal::FtFamily })
}

/// Gate of 1 clear field. Fires at 0xF6 only, when the wire carries the field.
pub fn gate_clear_field(byte: u8, field: ClearField, present: bool, o: &Opts) -> Result<Gate, Refusal> {
    if !applies(o.key, byte) {
        return Ok(Gate::Inert);
    }
    if present && o.checks.enabled(field.check()) && !DECLARED_CLEAR.contains(&field) {
        return Err(field.refusal());
    }
    Ok(Gate::Engaged)
}

/// All port FT gates in their pinned order: arm, root, level 0, child, `m_at` (virtual, then
/// shared k = 0, 1). Under route (a) the `m_at` gate cannot fire behind a live arm: it guards a
/// legacy wire and route (b).
pub fn gate_port_ft(byte: u8, w: &PortFtWire, o: &Opts) -> Result<Gate, Refusal> {
    if !applies(o.key, byte) {
        return Ok(Gate::Inert);
    }
    if let Some(a) = w.arm {
        gate_arm(byte, a, o)?;
    }
    gate_clear_field(byte, ClearField::Root, w.root, o)?;
    gate_clear_field(byte, ClearField::Level0, w.level0, o)?;
    gate_clear_field(byte, ClearField::Child, w.child, o)?;
    gate_clear_field(byte, ClearField::MAtVirtual, w.m_at_virtual, o)?;
    for k in 0..SHARED_ALPHA_INSTANCES {
        gate_clear_field(byte, ClearField::MAtShared, w.m_at_shared[k], o)?;
    }
    Ok(Gate::Engaged)
}

// ---------------------------------------------------------------- field helpers

fn pow2_inv(k: usize) -> E {
    E::from(2u64).pow([k as u64]).inverse().expect("2^k is nonzero")
}

/// `kappa(y) = y (1 - y)`, zero exactly on {0, 1}.
pub fn kappa(y: E) -> E {
    y * (E::one() - y)
}

/// MLE of `tab` at `z`, coordinate 0 = the most significant index bit (the order of
/// `verify_side`: the newest fold challenge is `z[0]`). `None` on a length mismatch.
pub fn mle_msb(tab: &[E], z: &[E]) -> Option<E> {
    if tab.len() != 1usize.checked_shl(z.len() as u32)? {
        return None;
    }
    let mut t = tab.to_vec();
    for &c in z {
        let half = t.len() / 2;
        t = (0..half).map(|i| t[i] * (E::one() - c) + t[i + half] * c).collect();
    }
    Some(t[0])
}

// ---------------------------------------------------------------- cells and claims (model layout)

/// Model oracle ids. The port region of C7 is owed to ZF00 (pt69_r2 section 4); these ids and
/// the offsets below are a MODEL layout, not the layout of record.
pub const ORACLE_CBP_U: u32 = 0xC3B1;
pub const ORACLE_CBP_H: u32 = 0xC3B2;
/// The committed leaf column: the witness list W, or the multiplicity column M (XCLOSE_T).
pub const ORACLE_CBP_COL: u32 = 0xC3B3;

/// Degree of a round message at t (CB-3) and elsewhere.
pub const DEG_T: usize = 5;
pub const DEG_OTHER: usize = 3;

/// Degree of round `i` of level `j`: t = j - 1 is the last coordinate.
pub fn deg_at(j: usize, i: usize) -> usize {
    if i + 1 == j { DEG_T } else { DEG_OTHER }
}

/// H cell groups of level `j` (1 per coefficient, 4 cells each): `4 j + 2`.
pub fn h_groups(j: usize) -> usize {
    (0..j).map(|i| deg_at(j, i) + 1).sum()
}

/// Group addresses of a side: 4 scalar groups per level (p0, p1, q0, q1) and the H base per level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub u: Vec<[usize; 4]>,
    pub h_base: Vec<usize>,
}

impl Layout {
    /// The model layout of a side of depth `n` (levels 1 to n - 1).
    pub fn standard(n: usize) -> Layout {
        let (mut u, mut h_base, mut hb) = (Vec::new(), Vec::new(), 0usize);
        for j in 1..n {
            u.push([4 * (j - 1), 4 * (j - 1) + 1, 4 * (j - 1) + 2, 4 * (j - 1) + 3]);
            h_base.push(hb);
            hb += h_groups(j);
        }
        Layout { u, h_base }
    }
    /// The group of coefficient `k` of round `i` of level `j`.
    pub fn h_group(&self, j: usize, i: usize, k: usize) -> usize {
        self.h_base[j - 1] + 4 * i + k
    }
}

/// The 4 cells of an `E` group: coordinates 0 to 2, then 0 (d0 D14, `cell3 = 0`).
pub fn group_cells(u: E) -> [B; 4] {
    let c = u.coords();
    [c[0], c[1], c[2], B::from(0u64)]
}

/// `coef * (value of the group)` as 1 linear term (errata CX-4 form: `log_size` 2, point
/// `(X/(1+X), X^2/(1+X^2))`, coefficient `coef (1+X)(1+X^2)`).
pub fn group_term(oracle: u32, group: usize, coef: E) -> LinTerm<E> {
    group_term_at(oracle, 4 * group as u64, coef)
}

/// [`group_term`] on the 4-cell group that starts at the cell `offset` of the oracle.
pub fn group_term_at(oracle: u32, offset: u64, coef: E) -> LinTerm<E> {
    let x = E::basis(1);
    let a = E::one() + x;
    let b = E::one() + x * x;
    LinTerm {
        oracle,
        offset,
        log_size: 2,
        point: vec![x * a.inverse().expect("1 + X is nonzero"), x * x * b.inverse().expect("1 + X^2 is nonzero")],
        coef: coef * a * b,
    }
}

/// Read 1 `E` group out of a cell source (cells 0 to 2).
pub fn read_group<S: CellSource + ?Sized>(src: &S, oracle: u32, group: usize) -> E {
    let o = 4 * group as u64;
    let c = [src.cell(oracle, o), src.cell(oracle, o + 1), src.cell(oracle, o + 2)];
    E::from_coords(&c).expect("3 coordinates")
}

pub fn commit_scalars(level: usize, u: &[E; 4]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("fasr class A v6 cbp scalar commitment");
    h.update(&(level as u32).to_le_bytes());
    h.update(&ext_bytes(u));
    *h.finalize().as_bytes()
}

pub const CBP_UCOM: Tag = Tag::new(b"cbp/ucom");
pub const CBP_LAM: Tag = Tag::new(b"cbp/lam");
pub const CBP_XI: Tag = Tag::new(b"cbp/xi");

// ---------------------------------------------------------------- CB-P verifier

/// The incoming claim of level 1 (from the clear level 0 children, R-TOP). It is public only
/// after R-TOP closes, so every statement of this verifier about level 1 is CONDITIONAL.
#[derive(Clone, Copy, Debug)]
pub struct Level1In {
    pub claim_p: E,
    pub claim_q: E,
    pub xi: E,
}

/// The leaf layer of the side.
#[derive(Clone, Debug)]
pub enum LeafSpec {
    /// Witness side: leaves `p = 1`, `q = alpha - w` with `w` the committed column.
    Witness { alpha: E },
    /// Table side: leaves `p = m` (committed, XCLOSE_T), `q = alpha - t` with the public table `t`.
    Table { alpha: E, table: Vec<E> },
}

#[derive(Clone, Debug)]
pub struct CbpStmt {
    pub byte: u8,
    /// Depth: leaves are `2^n`, levels 1 to n - 1 are masked.
    pub n: usize,
    pub l1: Level1In,
    pub leaf: LeafSpec,
}

/// One masked level on the wire: the scalar commitment, `mu_t`, the round messages in form (b)
/// (`s(0)`, then `s(2..=d)`), and the 4 masked children (p0, p1, q0, q1).
#[derive(Clone, Debug)]
pub struct CbpLevel {
    pub ucom: [u8; 32],
    pub mu_t: E,
    pub rounds: Vec<Vec<E>>,
    pub finals: [E; 4],
}

#[derive(Clone, Debug)]
pub struct CbpWire {
    pub levels: Vec<CbpLevel>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimKind {
    /// The closing of level j (j >= 1): H cells and the offset terms of level j - 1.
    Sigma(usize),
    /// The leaf closing of `p`: the constant 1 (witness side) or XCLOSE_T (table side).
    LeafP,
    /// The leaf closing of `q`: W (witness side) or the public table (table side).
    LeafQ,
}

#[derive(Clone, Debug)]
pub struct CbpClaim {
    pub kind: ClaimKind,
    pub lin: LinClaim<E>,
}

#[derive(Clone, Debug)]
pub struct CbpOut {
    pub claims: Vec<CbpClaim>,
    pub ucoms: Vec<[u8; 32]>,
    /// The round point of each level.
    pub points: Vec<Vec<E>>,
    pub eps: Vec<E>,
    /// The incoming point `z` of each level (the eq point of its closing).
    pub zs: Vec<Vec<E>>,
    /// The leaf point `z` (newest challenge first).
    pub z: Vec<E>,
}

/// Distinct scalar addresses (A2): 4 groups per level, no group twice in the side.
pub fn check_layout(layout: &Layout, n: usize, checks: &Checks) -> Result<(), Refusal> {
    if layout.u.len() != n.saturating_sub(1) || layout.h_base.len() != layout.u.len() {
        return Err(Refusal::Shape);
    }
    if !checks.enabled(Check::SharedLayout) {
        return Ok(());
    }
    let mut seen = BTreeMap::new();
    for (lv, g) in layout.u.iter().enumerate() {
        for (c, &x) in g.iter().enumerate() {
            if let Some(&(plv, _)) = seen.get(&x) {
                return Err(if plv == lv { Refusal::Shared } else { Refusal::ReadTwice });
            }
            seen.insert(x, (lv, c));
        }
    }
    Ok(())
}

fn screen(st: &CbpStmt, wire: &CbpWire, layout: &Layout, o: &Opts) -> Result<(), Refusal> {
    if st.n < 2 || st.n > 24 || wire.levels.len() != st.n - 1 {
        return Err(Refusal::Shape);
    }
    if let LeafSpec::Table { table, .. } = &st.leaf {
        if table.len() != 1usize << st.n {
            return Err(Refusal::Shape);
        }
    }
    check_layout(layout, st.n, &o.checks)?;
    for (idx, lv) in wire.levels.iter().enumerate() {
        let j = idx + 1;
        if lv.rounds.len() != j {
            return Err(Refusal::Shape);
        }
        for (i, m) in lv.rounds.iter().enumerate() {
            if m.len() != deg_at(j, i) {
                return Err(Refusal::Degree);
            }
        }
    }
    Ok(())
}

struct Prev {
    kt: E,
    xi: E,
}

/// Verify a masked port FT side (levels >= 1) at 0xF6. Transcript order of level `j`: absorb
/// `cbp/ucom` (C7), squeeze `cbp/lam`, absorb `msc/mu_t` THEN squeeze `msc/eps` (D23), the `j`
/// rounds (`sc/round`, `sc/ch`), absorb `sc/finals`, squeeze `cbp/xi`. Returns the closing
/// claims; the caller opens them against the committed cells ([`check_openings`]).
pub fn verify_cbp<F: FsChain>(
    st: &CbpStmt,
    wire: &CbpWire,
    layout: &Layout,
    ch: &mut F,
    o: &Opts,
) -> Result<Option<CbpOut>, Refusal> {
    if !applies(o.key, st.byte) {
        return Ok(None);
    }
    screen(st, wire, layout, o)?;
    let n = st.n;
    let (mut cp, mut cq) = (st.l1.claim_p, st.l1.claim_q);
    let mut z: Vec<E> = vec![st.l1.xi];
    let mut prev: Option<Prev> = None;
    let mut out = CbpOut { claims: Vec::new(), ucoms: Vec::new(), points: Vec::new(), eps: Vec::new(), zs: Vec::new(), z: Vec::new() };
    for j in 1..n {
        let lv = &wire.levels[j - 1];
        out.zs.push(z.clone());
        // C7: the scalars of the level are committed before its first challenge (lambda).
        let guard = |committed: bool| -> Result<(), Refusal> {
            if !committed && o.checks.enabled(Check::CommitOrder) { Err(Refusal::Late) } else { Ok(()) }
        };
        let lam = match o.order {
            Order::CommitFirst => {
                ch.absorb(CBP_UCOM, &lv.ucom);
                let lam = E::challenge(ch, CBP_LAM);
                guard(true)?;
                lam
            }
            #[cfg(any(test, feature = "test-support"))]
            Order::Late => {
                let lam = E::challenge(ch, CBP_LAM);
                guard(false)?;
                ch.absorb(CBP_UCOM, &lv.ucom);
                lam
            }
        };
        out.ucoms.push(lv.ucom);
        absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
        let eps = E::challenge(ch, MSC_EPS);
        let mut running = eps * (cp + lam * cq) + lv.mu_t;
        let mut r: Vec<E> = Vec::with_capacity(j);
        for msg in &lv.rounds {
            let s0 = msg[0];
            let mut ev = Vec::with_capacity(msg.len() + 1);
            ev.push(s0);
            ev.push(running - s0);
            ev.extend_from_slice(&msg[1..]);
            absorb_ext(ch, SC_ROUND, msg);
            let ri = E::challenge(ch, SC_CH);
            running = interp_at(&ev, ri).ok_or(Refusal::Shape)?;
            r.push(ri);
        }
        let kt = kappa(r[j - 1]);
        if kt.is_zero() && o.checks.enabled(Check::Boolean) {
            return Err(Refusal::Boolean);
        }
        absorb_ext(ch, SC_FINALS, &lv.finals);
        let a = lv.finals;
        let f_a = a[0] * a[3] + a[1] * a[2] + lam * a[2] * a[3];
        let eqv = eq_eval(&z, &r).ok_or(Refusal::Shape)?;
        let value = running - eps * eqv * f_a;
        let mut terms = Vec::new();
        for (i, &ri) in r.iter().enumerate() {
            let mut pw = E::one();
            for k in 0..=deg_at(j, i) {
                terms.push(group_term(ORACLE_CBP_H, layout.h_group(j, i, k), pw));
                pw *= ri;
            }
        }
        if let Some(pv) = &prev {
            // CB-4': the offset of level j - 1 sits inside the eq factor, so the closing
            // coefficient of its scalars is eps eq(z', g). The flat CB-4 coefficient is a plant.
            let w = match o.form {
                OffsetForm::EqFactor => eqv,
                #[cfg(any(test, feature = "test-support"))]
                OffsetForm::Flat => pow2_inv(j),
            };
            let c = eps * w * pv.kt;
            let g = layout.u[j - 2];
            terms.push(group_term(ORACLE_CBP_U, g[0], c * (E::one() - pv.xi)));
            terms.push(group_term(ORACLE_CBP_U, g[1], c * pv.xi));
            terms.push(group_term(ORACLE_CBP_U, g[2], c * lam * (E::one() - pv.xi)));
            terms.push(group_term(ORACLE_CBP_U, g[3], c * lam * pv.xi));
        }
        out.claims.push(CbpClaim { kind: ClaimKind::Sigma(j), lin: LinClaim { terms, value } });
        let xi = E::challenge(ch, CBP_XI);
        cp = (E::one() - xi) * a[0] + xi * a[1];
        cq = (E::one() - xi) * a[2] + xi * a[3];
        let mut z_next = Vec::with_capacity(j + 1);
        z_next.push(xi);
        z_next.extend_from_slice(&r);
        z = z_next;
        prev = Some(Prev { kt, xi });
        out.points.push(r);
        out.eps.push(eps);
    }
    // The leaf closing: claim - off = leaf value at z, as a linear claim (A6, step 5).
    if o.checks.enabled(Check::Leaf) {
        let pv = prev.as_ref().ok_or(Refusal::Shape)?;
        let g = layout.u[n - 2];
        let (c0, c1) = (pv.kt * (E::one() - pv.xi), pv.kt * pv.xi);
        let z_rev: Vec<E> = z.iter().rev().copied().collect();
        let col = LinTerm { oracle: ORACLE_CBP_COL, offset: 0, log_size: n as u32, point: z_rev, coef: E::one() };
        let off_p = |s: E| vec![group_term(ORACLE_CBP_U, g[0], s * c0), group_term(ORACLE_CBP_U, g[1], s * c1)];
        let off_q = |s: E| vec![group_term(ORACLE_CBP_U, g[2], s * c0), group_term(ORACLE_CBP_U, g[3], s * c1)];
        let (lp, lq) = match &st.leaf {
            LeafSpec::Witness { alpha } => {
                let lp = LinClaim { terms: off_p(E::one()), value: cp - E::one() };
                let mut t = vec![col];
                t.extend(off_q(-E::one()));
                (lp, LinClaim { terms: t, value: *alpha - cq })
            }
            LeafSpec::Table { alpha, table } => {
                let tz = mle_msb(table, &z).ok_or(Refusal::Shape)?;
                let mut t = vec![col];
                t.extend(off_p(E::one()));
                (LinClaim { terms: t, value: cp }, LinClaim { terms: off_q(E::one()), value: cq - *alpha + tz })
            }
        };
        out.claims.push(CbpClaim { kind: ClaimKind::LeafP, lin: lp });
        out.claims.push(CbpClaim { kind: ClaimKind::LeafQ, lin: lq });
    }
    out.z = z;
    if o.checks.enabled(Check::ReadOnce) {
        check_read_once(&out.claims, layout, n)?;
    }
    Ok(Some(out))
}

/// C8: every scalar group and every H group of the side is read by exactly 1 term of the claim
/// list, and no claim reads a group outside the layout. With the leaf closing switched off the
/// last level's scalars have no reader, so the check expects them to be missing only then.
pub fn check_read_once(claims: &[CbpClaim], layout: &Layout, n: usize) -> Result<(), Refusal> {
    let mut reads: BTreeMap<(u32, u64), usize> = BTreeMap::new();
    for c in claims {
        for t in &c.lin.terms {
            if t.oracle == ORACLE_CBP_U || t.oracle == ORACLE_CBP_H {
                *reads.entry((t.oracle, t.offset)).or_insert(0) += 1;
            }
        }
    }
    let leaf_on = claims.iter().any(|c| c.kind == ClaimKind::LeafP);
    let mut want: Vec<(u32, u64)> = Vec::new();
    for (lv, g) in layout.u.iter().enumerate() {
        if lv + 1 == n - 1 && !leaf_on {
            continue;
        }
        want.extend(g.iter().map(|&x| (ORACLE_CBP_U, 4 * x as u64)));
    }
    for j in 1..n {
        for i in 0..j {
            for k in 0..=deg_at(j, i) {
                want.push((ORACLE_CBP_H, 4 * layout.h_group(j, i, k) as u64));
            }
        }
    }
    for (key, &cnt) in &reads {
        if cnt > 1 {
            return Err(Refusal::ReadTwice);
        }
        if !want.contains(key) {
            return Err(Refusal::ReadTwice);
        }
    }
    if want.iter().any(|k| !reads.contains_key(k)) {
        return Err(Refusal::Offset);
    }
    Ok(())
}

/// Open the claims on the committed cells: the scalar commitments bind (C7), the claim list
/// reads each group once (C8), and every claim meets its value. The first failure in this
/// order is the refusal.
pub fn check_openings<S: CellSource + ?Sized>(out: &CbpOut, layout: &Layout, n: usize, src: &S, o: &Opts) -> Result<(), Refusal> {
    if o.checks.enabled(Check::CommitBind) {
        for (idx, com) in out.ucoms.iter().enumerate() {
            let g = layout.u.get(idx).ok_or(Refusal::Shape)?;
            let u: [E; 4] = [0, 1, 2, 3].map(|c| read_group(src, ORACLE_CBP_U, g[c]));
            if commit_scalars(idx + 1, &u) != *com {
                return Err(Refusal::Late);
            }
        }
    }
    if o.checks.enabled(Check::ReadOnce) {
        check_read_once(&out.claims, layout, n)?;
    }
    if o.checks.enabled(Check::Closing) {
        for c in &out.claims {
            let mut s = E::zero();
            for t in &c.lin.terms {
                s += eval_term(src, t).ok_or(Refusal::Shape)?;
            }
            if s != c.lin.value {
                return Err(Refusal::Closing);
            }
        }
    }
    Ok(())
}

/// The closing coefficient of the offset scalars of level `j` for the final point `g` and the
/// level challenge `eps`: CB-4' gives `eps eq(z', g)`; the flat CB-4 form gives `eps 2^-j`.
pub fn cb4p_coef(eps: E, z: &[E], g: &[E]) -> Option<E> {
    Some(eps * eq_eval(z, g)?)
}

/// The flat CB-4 coefficient (HCH :82-:83), which CB-P does NOT use.
pub fn cb4_flat_coef(eps: E, j: usize) -> E {
    eps * pow2_inv(j)
}

// ---------------------------------------------------------------- Part 7: class A

/// One class A final of a layer (the closed list `VF_AT_C1A`, errata M-X85).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassAUnit {
    pub site: &'static str,
    pub kind: &'static str,
    pub atom: usize,
    pub idx: usize,
}

impl ClassAUnit {
    /// Part 6 (`av_mm`) or part 7, from the production `vf_part`.
    pub fn part(&self) -> ClearPart {
        vf_part(self.site, self.kind, self.atom).expect("a unit of VF_AT_C1A has a part")
    }
    /// The x_batch.0 unit, the only one whose home is the previous layer.
    pub fn is_x_batch(&self) -> bool {
        self.site == "x_batch"
    }
}

/// The 85 units of a layer in `VF_AT_C1A` order (`av_mm` first, so part 6 precedes part 7).
pub fn class_a_units() -> Vec<ClassAUnit> {
    let mut v = Vec::with_capacity(VF_PER_LAYER);
    for &(site, kind, atom, units) in VF_AT_C1A.iter() {
        for idx in 0..units {
            v.push(ClassAUnit { site, kind, atom, idx });
        }
    }
    v
}

/// The home of the scalar `m` of a class A final (CX-5, CX-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Home {
    /// Oracle 1 of the opening of layer `l` (`O_l`).
    Layer(u32),

    OEnd,
}

/// CX-5 and CX-6 with B-7: `O_l` for the 84 in-layer units of layer `l`, `O_(l-1)` for x_batch.0 of
/// layer `l >= 1`, `O_end` for x_batch.0 of layer 0.
pub fn class_a_home(u: &ClassAUnit, layer: u32) -> Home {
    match (u.is_x_batch(), layer) {
        (true, 0) => Home::OEnd,
        (true, l) => Home::Layer(l - 1),
        (false, l) => Home::Layer(l),
    }
}

/// Terms on `m` per closing of P (errata A.2): (closing of, units, terms in that closing).
pub const CLASS_A_CLOSINGS: [(&str, usize, usize); 9] = [
    ("av_mm", 32, 1),
    ("q_join", 1, 32),
    ("k_batch", 1, 8),
    ("v_batch", 1, 8),
    ("n1_batch", 1, 1),
    ("normed_batch", 1, 1),
    ("swiglu", 1, 1),
    ("x2_batch", 1, 1),
    ("x_batch", 1, 1),
];

/// The census of the homes over `layers` layers: units homed per layer opening, homed in a layer
/// opening (`closed`), homed at `O_end` (`oend`), and without a home (`open`: 0 unless a control
/// switches the home check off).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassACensus {
    pub per_opening: Vec<usize>,
    pub closed: usize,
    pub oend: usize,
    pub open: usize,
}

pub fn class_a_census(layers: u32) -> ClassACensus {
    let units = class_a_units();
    let mut per = vec![0usize; layers as usize];
    let (mut closed, mut oend) = (0, 0);
    for l in 0..layers {
        for u in &units {
            match class_a_home(u, l) {
                Home::Layer(h) => {
                    per[h as usize] += 1;
                    closed += 1;
                }
                Home::OEnd => oend += 1,
            }
        }
    }
    ClassACensus { per_opening: per, closed, oend, open: 0 }
}

pub fn gate_class_a_clear(byte: u8, clear: &[bool], o: &Opts) -> Result<Gate, Refusal> {
    if !applies(o.key, byte) {
        return Ok(Gate::Inert);
    }
    if clear.len() != VF_PER_LAYER {
        return Err(Refusal::Shape);
    }
    if o.checks.enabled(Check::ClassAClear) {
        for (u, &c) in class_a_units().iter().zip(clear) {
            if c {
                return Err(if u.part() == ClearPart::AvFinal { Refusal::ClassAPart6 } else { Refusal::ClassAPart7 });
            }
        }
    }
    Ok(Gate::Engaged)
}

/// One offset term of the schedule: the term on `m` of unit (`site`, `idx`) of layer `layer`
/// sits in the closing of the opening `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TermPlacement {
    pub layer: u32,
    pub site: &'static str,
    pub idx: usize,
    pub at: u32,
}

/// The closing schedule of the class A offset terms for the layers `layers` (R-A1, T-CX-5), with
/// no `O_end` home binding. A layer 0 in the list holds x_batch.0, whose home is `O_end` (B-7) and
/// needs the binding: without it the call fails closed by [`Refusal::ClassAHomeOpen`]. Returns the
/// census of the listed layers on success. See [`check_class_a_closing_b7`].
pub fn check_class_a_closing(byte: u8, layers: &[u32], terms: &[TermPlacement], o: &Opts) -> Result<Option<ClassACensus>, Refusal> {
    check_class_a_closing_b7(byte, layers, terms, None, o)
}

/// The home of x_batch.0 of layer 0 and what the verifier derived itself (B-7 route (a)).
#[derive(Clone, Copy, Debug)]
pub struct OEndBinding<'a> {
    pub home: &'a OEndHome,
    pub expect: &'a OEndExpect,
}

pub fn check_class_a_closing_b7(
    byte: u8,
    layers: &[u32],
    terms: &[TermPlacement],
    bind: Option<OEndBinding<'_>>,
    o: &Opts,
) -> Result<Option<ClassACensus>, Refusal> {
    if !applies(o.key, byte) {
        return Ok(None);
    }
    let units = class_a_units();
    let mut placed: BTreeMap<(u32, &'static str, usize), Vec<u32>> = BTreeMap::new();
    for t in terms {
        placed.entry((t.layer, t.site, t.idx)).or_default().push(t.at);
    }
    // a term for a unit not in a listed layer or not on the closed list is a build defect
    for k in placed.keys() {
        let known = layers.contains(&k.0) && units.iter().any(|u| u.site == k.1 && u.idx == k.2);
        if !known && o.checks.enabled(Check::ClassATerm) {
            return Err(Refusal::ClassATerm);
        }
    }
    let mut per: BTreeMap<u32, usize> = BTreeMap::new();
    let (mut closed, mut oend, mut open) = (0usize, 0usize, 0usize);
    for &l in layers {
        for u in &units {
            let want = class_a_home(u, l);
            let got = placed.get(&(l, u.site, u.idx)).map(|v| v.as_slice()).unwrap_or(&[]);
            match want {
                Home::OEnd => {
                    match bind {
                        None => {
                            if o.checks.enabled(Check::ClassAHome) {
                                return Err(Refusal::ClassAHomeOpen);
                            }
                            open += 1;
                            continue;
                        }
                        Some(b) => {
                            check_oend_home(byte, Some(b.home), b.expect, o)?;
                        }
                    }
                    if o.checks.enabled(Check::ClassATerm) && got != [OEND_AT] {
                        return Err(Refusal::ClassATerm);
                    }
                    oend += 1;
                }
                Home::Layer(h) => {
                    if o.checks.enabled(Check::ClassATerm) && got != [h] {
                        return Err(Refusal::ClassATerm);
                    }
                    *per.entry(h).or_insert(0) += 1;
                    closed += 1;
                }
            }
        }
    }
    let top = per.keys().next_back().map_or(0, |&m| m as usize + 1);
    let per_opening = (0..top.max(1)).map(|h| per.get(&(h as u32)).copied().unwrap_or(0)).collect();
    // The schedule alone records nothing: the layer record is made by `verify_part7_proof`, after
    // the layer 0 closing claim was built, inside a live proof scope.
    Ok(Some(ClassACensus { per_opening, closed, oend, open }))
}

pub fn verify_part7_proof(
    scope: &crate::resident::reduce::masked_port::ClassAHomeScope,
    byte: u8,
    layers: &[u32],
    terms: &[TermPlacement],
    bind: Option<OEndBinding<'_>>,
    x0: &X0Claim,
    o: &Opts,
) -> Result<Option<(ClassACensus, LinClaim<E>)>, Refusal> {
    if !applies(o.key, byte) {
        return Ok(None);
    }
    let census = check_class_a_closing_b7(byte, layers, terms, bind, o)?.ok_or(Refusal::ClassAHomeOpen)?;
    if !layers.contains(&0) {
        return Err(Refusal::ClassAHomeOpen);
    }
    let b = bind.ok_or(Refusal::ClassAHomeOpen)?;
    let claim = verify_part7_layer0(byte, Some(b.home), b.expect, x0, o)?.ok_or(Refusal::ClassAHomeOpen)?;
    if o.checks.is_all() && !scope.record(layers) {
        return Err(Refusal::ClassAHomeOpen);
    }
    Ok(Some((census, claim)))
}

/// The code type of the `X7` DS family that produces a part 7 unit: `fp8` (depth 8) or `bf16`
/// (depth 16). The 3 residual casts (`X2`, `MLP_OUT`, `X3`) are `bf16`, every other cast is `fp8`
/// (`skel/v4sites.rs`). The 8 non-`av_mm` class A kinds collapse into at most 2 producer closings
/// per layer, one per code type (design section 3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CodeTy {
    Fp8,
    Bf16,
}

/// Both code types, in the order of the `X7` families (`fp8` first).
pub const CODE_TYS: [CodeTy; 2] = [CodeTy::Fp8, CodeTy::Bf16];

/// The 8 non-`av_mm` class A kinds: (call site, units per layer, code type of the producer family).
pub const PART7_KINDS: [(&str, usize, CodeTy); 8] = [
    ("q_join", 32, CodeTy::Fp8),
    ("k_batch", 8, CodeTy::Fp8),
    ("v_batch", 8, CodeTy::Fp8),
    ("n1_batch", 1, CodeTy::Fp8),
    ("normed_batch", 1, CodeTy::Fp8),
    ("swiglu", 1, CodeTy::Fp8),
    ("x2_batch", 1, CodeTy::Bf16),
    ("x_batch", 1, CodeTy::Bf16),
];

/// Part 7 finals per layer: 85 class A finals less the 32 of `av_mm` (part 6).
pub const PART7_PER_LAYER: usize = 53;

/// The code type of the producer family of a part 7 call site. `None` for `av_mm` (its producer is
/// the `E3` block of part 6) and for every other site.
pub fn class_a_code_ty(site: &str) -> Option<CodeTy> {
    PART7_KINDS.iter().find(|k| k.0 == site).map(|k| k.2)
}

/// The key of the unified helper: the exact byte 0xF6, or the byte that has part 7 off the list
/// (`masked_port::p7_unified_at`). The planted `base_version` key of [`KeyMode`] fires here too.
fn p7_applies(key: KeyMode, byte: u8) -> bool {
    applies(key, byte) || crate::resident::reduce::masked_port::p7_unified_at(byte)
}

/// One offset term of a producer closing: the scalar group `q` of `home` times the public `coef`
/// (the kappa of the unit's closing point). The mask `m` is never here: it stays at its home.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetTerm {
    pub home: Home,
    pub q: u64,
    pub coef: E,
}

/// A part 7 unit as the verifier saw it at the end of its layer: the call site, the index among
/// the units of the kind, the scalar group `q` of its final in the layer slot, and its kappa.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanUnit {
    pub site: &'static str,
    pub idx: usize,
    pub q: u64,
    pub kappa: E,
}

/// What 1 layer adds to the producer closings: its own terms in the `fp8` closing and the `bf16`
/// closing of the layer, and the term of its x_batch.0 (`carry`), which belongs to the `bf16`
/// closing of layer `l - 1` (home `O_(l-1)`) or to the `x0` claim (layer 0, home `O_end`, q 528).
#[derive(Clone, Debug, PartialEq)]
pub struct LayerContrib {
    pub layer: u32,
    pub fp8: Vec<OffsetTerm>,
    pub bf16: Vec<OffsetTerm>,
    pub carry: OffsetTerm,
}

/// The terms of 1 producer closing (layer, code type), in the order the producer lists its members.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedClosing {
    pub layer: u32,
    pub ty: CodeTy,
    pub terms: Vec<OffsetTerm>,
}

/// The terms a layer adds (R-A1, count rule by code type). Refused by name: a kind with another
/// unit count than [`PART7_KINDS`], a repeated or missing index, a site that is not a part 7 kind,
/// 2 units on 1 scalar group, a zero kappa (it voids the mask, A8), and an `O_end` home with no
/// `x0` band. No byte key: the caller (`masked_port::vf_check`) holds the key.
pub fn contribution(layer: u32, units: &[PlanUnit]) -> Result<LayerContrib, Refusal> {
    if units.iter().any(|u| class_a_code_ty(u.site).is_none()) {
        return Err(Refusal::ClassATerm);
    }
    let (mut fp8, mut bf16, mut carry) = (Vec::new(), Vec::new(), None);
    for &(site, n, ty) in PART7_KINDS.iter() {
        let mut mine: Vec<&PlanUnit> = units.iter().filter(|u| u.site == site).collect();
        if mine.len() != n {
            return Err(Refusal::ClassATerm);
        }
        mine.sort_by_key(|u| u.idx);
        if mine.iter().enumerate().any(|(i, u)| u.idx != i) {
            return Err(Refusal::ClassATerm);
        }
        for u in mine {
            if u.kappa.is_zero() {
                return Err(Refusal::Boolean);
            }
            if site == "x_batch" {
                let cu = ClassAUnit { site: "x_batch", kind: "batch", atom: 0, idx: 0 };
                let t = match class_a_home(&cu, layer) {
                    Home::OEnd => OffsetTerm { home: Home::OEnd, q: x0_home_q(), coef: u.kappa },
                    h => OffsetTerm { home: h, q: u.q, coef: u.kappa },
                };
                if t.q == u64::MAX {
                    return Err(Refusal::OEndHome);
                }
                carry = Some(t);
                continue;
            }
            let t = OffsetTerm { home: Home::Layer(layer), q: u.q, coef: u.kappa };
            match ty {
                CodeTy::Fp8 => fp8.push(t),
                CodeTy::Bf16 => bf16.push(t),
            }
        }
    }
    let mut qs: Vec<u64> = units.iter().map(|u| u.q).collect();
    qs.sort_unstable();
    qs.dedup();
    if qs.len() != units.len() {
        return Err(Refusal::ReadTwice);
    }
    Ok(LayerContrib { layer, fp8, bf16, carry: carry.ok_or(Refusal::ClassATerm)? })
}

/// The producer closing (`layer`, `ty`) from the contribution of its own layer and, for `bf16`, the
/// contribution of the next layer when the proof has one (its x_batch.0 is read at `O_layer`). At most
/// 2 closings per layer carry all 53 terms; the term count is 51 (`fp8`), and 2 or 1 (`bf16`, last layer).
pub fn unified_closing(layer: u32, ty: CodeTy, own: &LayerContrib, next: Option<&LayerContrib>) -> Result<UnifiedClosing, Refusal> {
    if own.layer != layer {
        return Err(Refusal::ClassATerm);
    }
    let mut terms = match ty {
        CodeTy::Fp8 => own.fp8.clone(),
        CodeTy::Bf16 => own.bf16.clone(),
    };
    if let (CodeTy::Bf16, Some(n)) = (ty, next) {
        if n.layer != layer + 1 || n.carry.home != Home::Layer(layer) {
            return Err(Refusal::ClassATerm);
        }
        terms.push(n.carry);
    }
    Ok(UnifiedClosing { layer, ty, terms })
}

/// R-A1 per (layer, code type): the (home, q) places that the producer closing covers are exactly
/// the places of the verifier's own plan, each once. A term missing, doubled, or at another home
/// (a shifted cross-layer home included) is refused by [`NAME_CLASS_A_TERM`]. Returns the term count.
/// Inert unless the byte has part 7 masked.
pub fn check_unified_closing(byte: u8, want: &UnifiedClosing, got: &[(Home, u64)], o: &Opts) -> Result<Option<usize>, Refusal> {
    if !p7_applies(o.key, byte) {
        return Ok(None);
    }
    if o.checks.enabled(Check::ClassATerm) {
        let mut w: Vec<(Home, u64)> = want.terms.iter().map(|t| (t.home, t.q)).collect();
        let mut g = got.to_vec();
        w.sort_unstable();
        g.sort_unstable();
        if w != g {
            return Err(Refusal::ClassATerm);
        }
    }
    Ok(Some(want.terms.len()))
}

/// The public scale of 1 producer closing: `eps_P`, `k_P` (the code bits of the family) and the
/// coefficient `beta_i` of each member's final `y` in the start claim (`e4 eps_i 2^f`, or `e4 eps_i`
/// for the `silu` gate), aligned with the terms of the closing.
#[derive(Clone, Copy, Debug)]
pub struct ClosingScale<'a> {
    pub eps_p: E,
    pub k_p: usize,
    pub beta: &'a [E],
}

/// The linear terms of the offsets of 1 producer closing (CX-4): per offset 1 term on the 4-cell home
/// group, point `(X/(1+X), X^2/(1+X^2))`, coefficient `(eps_P / 2^k_P) beta_i kappa_i (1+X)(1+X^2)`.
/// `cell(home, q)` is the (oracle, first cell) of the home group. Refused by name: a `beta` list of
/// another length, a zero `eps_P` or `beta`, a home with no cell, and 2 terms on 1 cell. Inert unless
/// part 7 is masked.
pub fn unified_closing_terms(
    byte: u8,
    want: &UnifiedClosing,
    scale: &ClosingScale<'_>,
    cell: &dyn Fn(Home, u64) -> Option<(u32, u64)>,
    o: &Opts,
) -> Result<Option<Vec<LinTerm<E>>>, Refusal> {
    if !p7_applies(o.key, byte) {
        return Ok(None);
    }
    if scale.beta.len() != want.terms.len() || scale.k_p >= 64 {
        return Err(Refusal::Shape);
    }
    if scale.eps_p.is_zero() {
        return Err(Refusal::ClassATerm);
    }
    let inv = scale.eps_p * pow2_inv(scale.k_p);
    let mut seen: Vec<(u32, u64)> = Vec::with_capacity(want.terms.len());
    let mut out = Vec::with_capacity(want.terms.len());
    for (t, b) in want.terms.iter().zip(scale.beta) {
        if b.is_zero() {
            return Err(Refusal::ClassATerm);
        }
        let at = cell(t.home, t.q).ok_or(Refusal::OEndHome)?;
        if seen.contains(&at) {
            return Err(Refusal::ReadTwice);
        }
        seen.push(at);
        out.push(group_term_at(at.0, at.1, inv * *b * t.coef));
    }
    Ok(Some(out))
}

#[cfg(any(test, feature = "test-support"))]
pub fn x0_unified_claim(byte: u8, x0: &X0Claim, o: &Opts) -> Result<Option<LinClaim<E>>, Refusal> {
    if !p7_applies(o.key, byte) {
        return Ok(None);
    }
    let q = x0_home_q();
    if q == u64::MAX {
        return Err(Refusal::OEndHome);
    }
    x0_unified_claim_at(byte, x0, (0, x0.point.len() as u32), x0_home_offset(q)?, o)
}

/// [`x0_unified_claim`] on the layout of the verifier in hand: `col` is the (offset, log size) of its
/// `x0` boundary slot and `cell` the first cell of the home group `q = 528` of its head frame. A point
/// of another size than the slot is refused by the shape name.
pub fn x0_unified_claim_at(byte: u8, x0: &X0Claim, col: (u64, u32), cell: u64, o: &Opts) -> Result<Option<LinClaim<E>>, Refusal> {
    if !p7_applies(o.key, byte) {
        return Ok(None);
    }
    x0_claim_core(cell, col, x0, o).map(Some)
}

// ---------------------------------------------------------------- B-7: x_batch.0 homed at O_end

/// The opening id of `O_end` in a [`TermPlacement`]: no layer opening has this id.
pub const OEND_AT: u32 = u32::MAX;
/// The oracle of `O_end` that holds the `x0` column and the scalar region (d0 D18, `v4.rs` end slots).
pub const ORACLE_OEND: u32 = 6;
/// The N3 certificate slot of the head (`v = 2L`, Z7 `N3Stmt.slot`).
pub const N3_HEAD_SLOT: u32 = 0;

pub fn x0_home_q() -> u64 {
    OEND_C1B_OWNERS.iter().find(|w| w.name == "x0" && w.groups() == 1).map_or(u64::MAX, |w| w.q_first)
}

/// Cell of the first coordinate of the home group `q` in `O_end` (top-relative region of the
/// widened `0xF5` layout, `OEND_SCAL_CELLS_C1B`). OPEN: the region at 0xF6 is fixed by Z1 and Z5;
/// until then this module takes the widened region, which holds every owner band.
pub fn x0_home_offset(q: u64) -> Result<u64, Refusal> {
    oend_scal_cell(OEND_SCAL_CELLS_C1B, q, 0).map_err(|_| Refusal::OEndHome)
}

/// The home of x_batch.0 of layer 0 as the prover sends it (public fields only; `m` is not here).
/// `com` is a MODEL of "the 4 cells of the group are in the padded salted data commitment of `O_end`":
/// the binding of record is the C2' opening of the claim of [`x0_closing_claim`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OEndHome {
    pub byte: u8,
    /// The layer of the x_batch unit this home belongs to: 0.
    pub layer: u32,
    pub q: u64,
    /// The N3 certificate slot the home is bound to: the head slot, 0.
    pub slot: u32,
    pub root: [u8; 32],
    pub cert_digest: [u8; 32],
    /// The bytes the head units absorbed under `n3/bind` (root then certificate digest). `None`:
    /// the head replacement is missing.
    pub head_bind: Option<Vec<u8>>,
    pub com: [u8; 32],
}

/// What the verifier derived itself from the N3 slot 0 certificate it verified (Z7 `N3Out`:
/// `root`, `digest`). Never read from the home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OEndExpect {
    pub root: [u8; 32],
    pub cert_digest: [u8; 32],
}

impl OEndExpect {
    /// What the verifier derived from the certificate it verified (Z7 `N3Out`): the root of the
    /// head and the digest of the certificate. The only constructor a verifier path uses.
    pub fn from_n3(out: &crate::fasr_next::n3_slot0::N3Out) -> Self {
        OEndExpect { root: out.root, cert_digest: out.digest }
    }

    /// What the verifier derived from a verified, sealed Mode T layer-15 certificate (`N3ModeTOut`).
    pub fn from_n3_mode_t(out: &crate::fasr_next::n3_slot0::mode_t::N3ModeTOut) -> Self {
        Self::from_n3(&out.to_n3_out())
    }

    /// The bytes the head units must have absorbed under `n3/bind` (Z7 `N3Out::bind_bytes`).
    pub fn bind_bytes(&self) -> Vec<u8> {
        let mut v = self.root.to_vec();
        v.extend_from_slice(&self.cert_digest);
        v
    }
}

/// The commitment of a home (model): byte, layer, group, slot, root, certificate digest and the 4 cells.
pub fn commit_home(byte: u8, layer: u32, q: u64, slot: u32, root: &[u8; 32], cert_digest: &[u8; 32], cells: &[B]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("fasr class A v6 x_batch.0 O_end home 2026-11-30");
    h.update(&[byte]);
    h.update(&layer.to_le_bytes());
    h.update(&q.to_le_bytes());
    h.update(&slot.to_le_bytes());
    h.update(root);
    h.update(cert_digest);
    h.update(&(cells.len() as u32).to_le_bytes());
    for c in cells {
        h.update(&crate::fasr_next::field::canon(*c).to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The public checks of a home at 0xF6, in this order: no home (`ClassAHomeOpen`), the layer
/// (`OEndLayer`), the group (`OEndHome`), the N3 slot 0 certificate (`OEndSlot0`: byte, slot, root,
/// digest), the head replacement (`OEndHead`: the absorbed bytes). Inert at every other byte.
pub fn check_oend_home(byte: u8, home: Option<&OEndHome>, expect: &OEndExpect, o: &Opts) -> Result<Gate, Refusal> {
    if !applies(o.key, byte) {
        return Ok(Gate::Inert);
    }
    let Some(h) = home else {
        return if o.checks.enabled(Check::ClassAHome) { Err(Refusal::ClassAHomeOpen) } else { Ok(Gate::Engaged) };
    };
    if h.layer != 0 && o.checks.enabled(Check::OEndLayer) {
        return Err(Refusal::OEndLayer);
    }
    if (h.q != x0_home_q() || x0_home_offset(h.q).is_err()) && o.checks.enabled(Check::OEndHome) {
        return Err(Refusal::OEndHome);
    }
    if (h.byte != byte || h.slot != N3_HEAD_SLOT || h.root != expect.root || h.cert_digest != expect.cert_digest) && o.checks.enabled(Check::OEndSlot0) {
        return Err(Refusal::OEndSlot0);
    }
    if h.head_bind.as_deref() != Some(expect.bind_bytes().as_slice()) && o.checks.enabled(Check::OEndHead) {
        return Err(Refusal::OEndHead);
    }
    Ok(Gate::Engaged)
}

/// The values the verifier holds for the x0 claim of layer 0: the masked final `a` of x_batch.0 from
/// the wire, `kappa = kappa_u(r_tg)` from its own challenge, and the point of the x0 claim (variable 0
/// first, the `LinTerm` order).
#[derive(Clone, Debug)]
pub struct X0Claim {
    pub a: E,
    pub kappa: E,
    pub point: Vec<E>,
}

/// The closing claim of x_batch.0 of layer 0 in `O_end`: `x0(point) + kappa m = a`, as 2 terms (the
/// `x0` column at offset 0, and the home group with coefficient `kappa`) and the value `a`. The
/// verifier builds it from its own values; the C2' opening of `O_end` discharges it. `kappa = 0`
/// would send `a = x` and void the mask: refused by the Boolean name (A8). Inert at every other byte.
pub fn x0_closing_claim(byte: u8, home: &OEndHome, x0: &X0Claim, o: &Opts) -> Result<Option<LinClaim<E>>, Refusal> {
    if !applies(o.key, byte) {
        return Ok(None);
    }
    x0_claim_core(x0_home_offset(home.q)?, (0, x0.point.len() as u32), x0, o).map(Some)
}

/// The claim of [`x0_closing_claim`] with no byte key: the caller holds the key (the 0xF6 key of
/// this file, or the part 7 key of the unified helper). `cell` is the first cell of the home group and
/// `col` the (offset, log size) of the `x0` slot of the boundary layout: the point must have its size.
fn x0_claim_core(cell: u64, col: (u64, u32), x0: &X0Claim, o: &Opts) -> Result<LinClaim<E>, Refusal> {
    if x0.kappa.is_zero() && o.checks.enabled(Check::X0Kappa) {
        return Err(Refusal::Boolean);
    }
    if x0.point.len() != col.1 as usize {
        return Err(Refusal::Shape);
    }
    let col = LinTerm { oracle: ORACLE_OEND, offset: col.0, log_size: col.1, point: x0.point.clone(), coef: E::one() };
    Ok(LinClaim { terms: vec![col, group_term_at(ORACLE_OEND, cell, x0.kappa)], value: x0.a })
}

/// The public half of the layer 0 verifier of Part 7 at 0xF6: the home checks, then the closing
/// claim. The claim joins the `O_end` claim list (exactly 1 reader of the home group).
pub fn verify_part7_layer0(byte: u8, home: Option<&OEndHome>, expect: &OEndExpect, x0: &X0Claim, o: &Opts) -> Result<Option<LinClaim<E>>, Refusal> {
    if check_oend_home(byte, home, expect, o)? == Gate::Inert {
        return Ok(None);
    }
    match home {
        Some(h) => x0_closing_claim(byte, h, x0, o),
        // the home check was switched off (a control) and no home exists: there is no claim
        None => Err(Refusal::ClassAHomeOpen),
    }
}

/// MODEL of the opening of `O_end`: the 4 cells of the home group meet `home.com`, and the claim meets
/// its value on the opened cells. A clear-cell check: test builds only (the opening of record is C2').
#[cfg(any(test, feature = "test-support"))]
pub fn model_open_part7_layer0<S: CellSource + ?Sized>(byte: u8, home: &OEndHome, claim: &LinClaim<E>, src: &S, o: &Opts) -> Result<(), Refusal> {
    if !applies(o.key, byte) {
        return Ok(());
    }
    let off = x0_home_offset(home.q)?;
    let cells: Vec<B> = (0..4u64).map(|t| src.cell(ORACLE_OEND, off + t)).collect();
    if o.checks.enabled(Check::OEndOpening) && commit_home(home.byte, home.layer, home.q, home.slot, &home.root, &home.cert_digest, &cells) != home.com {
        return Err(Refusal::OEndOpening);
    }
    if o.checks.enabled(Check::Closing) {
        let mut sum = E::zero();
        for t in &claim.terms {
            sum += eval_term(src, t).ok_or(Refusal::Shape)?;
        }
        if sum != claim.value {
            return Err(Refusal::Closing);
        }
    }
    Ok(())
}

/// Zeroes a Secret host buffer when it drops: on a normal return, on an error return and on a panic
/// unwind. The buffer stays owned by the caller, with its length, so a test reads the zeros back.
/// Never `Clone`, `Copy` or `Debug`.
pub struct ScrubGuard<'a> {
    buf: &'a mut Vec<B>,
}

impl<'a> ScrubGuard<'a> {
    pub fn new(buf: &'a mut Vec<B>) -> Self {
        ScrubGuard { buf }
    }
    /// The guarded cells.
    pub fn cells(&self) -> &[B] {
        self.buf
    }
}

impl Drop for ScrubGuard<'_> {
    fn drop(&mut self) {
        crate::wipe::scrub_vec(self.buf);
    }
}

/// The prover-side commitment of the home cells, under a [`ScrubGuard`]: the buffer is zeroed on every
/// way out. A buffer of another length is refused by the fixed shape name.
pub fn commit_home_scrubbed(byte: u8, layer: u32, q: u64, slot: u32, root: &[u8; 32], cert_digest: &[u8; 32], secret: &mut Vec<B>) -> Result<[u8; 32], Refusal> {
    let g = ScrubGuard::new(secret);
    if g.cells().len() != 4 {
        return Err(Refusal::Shape);
    }
    Ok(commit_home(byte, layer, q, slot, root, cert_digest, g.cells()))
}

/// The wire cost of the clear class A finals that 0xF6 removes (errata A.9, E 24 B): part 6 and
/// part 7 per proof at 16 layers.
pub fn class_a_clear_bytes(layers: usize) -> (usize, usize) {
    let u = class_a_units();
    let p6 = u.iter().filter(|x| x.part() == ClearPart::AvFinal).count();
    (p6 * 24 * layers, (u.len() - p6) * 24 * layers)
}
