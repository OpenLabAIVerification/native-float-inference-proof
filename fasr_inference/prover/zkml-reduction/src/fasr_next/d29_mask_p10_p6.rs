#[cfg(any(test, feature = "test-support"))]
use crate::den_stack::DenOpen;
use crate::den_stack::{
    blocks_of, e3_point, pad_cell_terms, C2pLayerFunctionalSet, DbClaim, DbFoldedOut, Family,
};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::exp::d29::{
    av_mm_home_q, build_plan, kappa_nonzero, v6_e3_const_factor, verify_exp_split_padded, Cell, D29Refusal,
    LayerPads, PadHomeOpen, PaddedIn, SplitForm, SplitGeom,
};
use crate::fasr_next::exp::MAX_D_CAP;
use crate::fasr_next::field::ChallengeField;
use zkml_verifier::db_commit::{
    check_opening_units, DbOpening, DenClaimForm, DenCol, DenShape, DB_OPENING_UNITS_ADDED, PT42_MAX_OPENING_UNITS,
};
use crate::resident::reduce::masked_port::{ClearPart, NAME_C1B_PART};
use zkml_verifier::fasr_next::is_v6zk;
#[cfg(any(test, feature = "test-support"))]
use zkml_verifier::fasr_next::{base_version, STMT_V4};

/// Derive one `GF(p^3)` mask word (3 canonical Goldilocks limbs) from an attempt seed via keyed
/// BLAKE3 XOF, domain-separated by `(tag, layer, head, block, idx)`.
pub fn draw_v6_e3_mask_word(
    seed: &[u8; 32],
    tag: &[u8],
    layer: u32,
    head: usize,
    block: usize,
    idx: u64,
) -> [u64; 3] {
    let mut hasher = blake3::Hasher::new_keyed(seed);
    hasher.update(b"fasr-v6-mask-v1");
    hasher.update(tag);
    hasher.update(&layer.to_le_bytes());
    hasher.update(&(head as u32).to_le_bytes());
    hasher.update(&(block as u32).to_le_bytes());
    hasher.update(&idx.to_le_bytes());
    let mut xof = hasher.finalize_xof();
    let mut out = [0u64; 3];
    let mut buf = [0u8; 24];
    xof.fill(&mut buf);
    for k in 0..3 {
        let raw = u64::from_le_bytes(buf[8 * k..8 * k + 8].try_into().unwrap());
        out[k] = raw % 0xFFFF_FFFF_0000_0001u64;
    }
    out
}

/// Layers at `1x4096x16`.
pub const LAYERS_RECORD: u8 = 16;
/// Opening units of a `0xF6` proof of record: 16 layers and `O_end` (PT-42 "17 today").
pub const UNITS_RECORD: usize = 17;

/// Local refusal name: the masked form runs at exact `0xF6` only.
pub const NAME_NOT_F6: &str = "masked parts 10 and 6 asked at a byte other than 0xF6";
/// Local refusal name: lengths or shapes of the head inputs disagree.
pub const NAME_SHAPE: &str = "masked parts 10 and 6 shape";
/// `a_b`, `b_b` differ from the pair the verified DB claim list holds at the E3 point of the block.
pub const NAME_DEN_VALUES: &str = "exp dclaim differs from the verified DB claim list";

pub const NAME_DEN_CLAIMS_CLEAR: &str = zkml_verifier::db_commit::NAME_DEN_CLAIMS_IN_CLEAR;

pub const NAME_DEN_PAD_CELL: &str = "verified DB claim list missing or not the full N_D list";

pub const NAME_PAD_CONST: &str = "exp E3 unit pad constant differs from the committed pad cells";
/// `kappa = 0` at the transcript point: `a` would equal `V`.
pub const NAME_KAPPA_ZERO: &str = "av_mm masked final with kappa 0";
/// CX-3: the unit claim differs from `ba u_b + bd (2 a_b + b_b + 1) + batt`.
pub const NAME_CX3_CLAIM: &str = "exp E3 claim differs from the split part and the Den form";
/// CX-4: the closing term on `m_av` is not `eps_d ba_d kappa`.
pub const NAME_CX4_MAV: &str = "exp closing m_av coefficient differs from eps ba kappa";
/// Part 6 clear form at `0xF6` (the `av_mm` final without the `m_av` term): the existing
/// `ClearPart::AvFinal` name (v6zk spec r2 :180 drops the r1 names, :220 uses `ClearPart::name`).
pub const NAME_CLEAR_AV: &str = NAME_C1B_PART[ClearPart::AvFinal as usize - 1];
/// Part 10 clear form at `0xF6` (the exp split without pads): the existing `ClearPart::ExpSplit` name.
pub const NAME_CLEAR_EXP_SPLIT: &str = NAME_C1B_PART[ClearPart::ExpSplit as usize - 1];

pub const DEN_CLAIM_E_PER_PROOF: usize = 2 * 4 * 32 * 16;

pub const DEN_CLAIM_E_REQUANT: usize = 2 * 32 * 16;

pub const DEN_CLAIM_K_B_PER_PROOF: usize = 4 * 32 * 16;

pub const DEN_CLAIM_VALUES_OPEN: bool = true;
/// Count of the named conditions behind [`DEN_CLAIM_VALUES_OPEN`].
pub const DEN_CLAIM_CONDITIONS_OPEN: usize = 5;
/// PT-42 census names.
pub const NAME_UNLISTED_UNIT: &str = "opening unit not in the v6-ZK census";
pub const NAME_DUPLICATE_UNIT: &str = "opening unit listed twice";
pub const NAME_MISSING_UNIT: &str = "opening unit of the v6-ZK census missing";
pub const NAME_PAD_HOME_UNIT: &str = "pad home asks for an opening unit of its own";
/// Refusal name when the `0xF6` exp epilogue oracle-3 (`Y`) root at X3 is zero or mismatches C2' `cs`.
pub const NAME_EXP_Y_ROOT_MISMATCH: &str = "0xF6 exp epilogue oracle-3 Y root mismatch or zero";
/// Refusal name when the `0xF6` exp epilogue masked X4/X5 LogUp* fraction tree or identity fails.
pub const NAME_EXP_LS_IDENTITY: &str = "0xF6 exp epilogue LogUp identity or fraction tree refused";

/// Why Parts 10 and 6 were refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum P106Refusal {
    NotV6zkByte,
    Shape,
    DenRange,
    DenValues,

    DenClaimsClear,

    DenPadCell,
    KappaZero,
    Cx3Claim,
    Cx4MavCoef,
    ClearAvFinal,
    ClearExpSplit,
    OpeningBudget,
    UnlistedUnit,
    DuplicateUnit,
    MissingUnit,
    PadHomeUnit,
    DbOwnUnit,

    PadConst,
    /// `0xF6` exp epilogue: oracle-3 (`Y`) root is zero or disagrees with C2' `cs` at X3.
    ExpYRootMismatch,
    /// `0xF6` exp epilogue: X4/X5 LogUp* stacked fraction tree or rational identity refused.
    ExpLsIdentity,
    /// A refusal of the step 2 verifier (slots, CC-15 PD, plan checks, closings).
    D29(D29Refusal),
}

impl P106Refusal {
    /// The own refusals, in bit order of the removal controls.
    pub const OWN: [P106Refusal; 18] = [
        P106Refusal::NotV6zkByte,
        P106Refusal::Shape,
        P106Refusal::DenRange,
        P106Refusal::DenValues,
        P106Refusal::DenClaimsClear,
        P106Refusal::DenPadCell,
        P106Refusal::KappaZero,
        P106Refusal::Cx3Claim,
        P106Refusal::Cx4MavCoef,
        P106Refusal::ClearAvFinal,
        P106Refusal::ClearExpSplit,
        P106Refusal::OpeningBudget,
        P106Refusal::UnlistedUnit,
        P106Refusal::DuplicateUnit,
        P106Refusal::MissingUnit,
        P106Refusal::PadHomeUnit,
        P106Refusal::DbOwnUnit,
        P106Refusal::PadConst,
    ];

    /// The refusal name.
    pub fn name(self) -> &'static str {
        match self {
            P106Refusal::NotV6zkByte => NAME_NOT_F6,
            P106Refusal::Shape => NAME_SHAPE,
            P106Refusal::DenRange => "D outside [1, 2^dmb]",
            P106Refusal::DenValues => NAME_DEN_VALUES,
            P106Refusal::DenClaimsClear => NAME_DEN_CLAIMS_CLEAR,
            P106Refusal::DenPadCell => NAME_DEN_PAD_CELL,
            P106Refusal::KappaZero => NAME_KAPPA_ZERO,
            P106Refusal::Cx3Claim => NAME_CX3_CLAIM,
            P106Refusal::Cx4MavCoef => NAME_CX4_MAV,
            P106Refusal::ClearAvFinal => NAME_CLEAR_AV,
            P106Refusal::ClearExpSplit => NAME_CLEAR_EXP_SPLIT,
            P106Refusal::OpeningBudget => "19th opening unit (PT-42: at most 18)",
            P106Refusal::UnlistedUnit => NAME_UNLISTED_UNIT,
            P106Refusal::DuplicateUnit => NAME_DUPLICATE_UNIT,
            P106Refusal::MissingUnit => NAME_MISSING_UNIT,
            P106Refusal::PadHomeUnit => NAME_PAD_HOME_UNIT,
            P106Refusal::DbOwnUnit => "DB asks for its own opening unit (E-20 (5): 0 units)",
            P106Refusal::PadConst => NAME_PAD_CONST,
            P106Refusal::ExpYRootMismatch => NAME_EXP_Y_ROOT_MISMATCH,
            P106Refusal::ExpLsIdentity => NAME_EXP_LS_IDENTITY,
            P106Refusal::D29(r) => r.name(),
        }
    }

    fn bit(self) -> Option<u32> {
        Self::OWN.iter().position(|x| *x == self).map(|p| 1u32 << p)
    }
}

#[cfg(any(test, feature = "test-support"))]
mod hooks {
    use std::cell::Cell;
    thread_local! {
        pub static OFF: Cell<u32> = const { Cell::new(0) };
    }
}

/// Is the named check removed on this thread (a removal control)? Tests only.
#[inline]
fn off(r: P106Refusal) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        r.bit().is_some_and(|b| hooks::OFF.with(|m| m.get() & b != 0))
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = r;
        false
    }
}

fn gate(r: P106Refusal, ok: bool) -> Result<(), P106Refusal> {
    if ok || off(r) {
        Ok(())
    } else {
        Err(r)
    }
}

/// Restores the thread's removal state at drop (tests only).
#[cfg(any(test, feature = "test-support"))]
pub struct OffGuard(u32);

/// Remove one own check on this thread until the guard drops (a removal control).
#[cfg(any(test, feature = "test-support"))]
pub fn disable(r: P106Refusal) -> OffGuard {
    let b = r.bit().expect("only the own refusals can be removed here; use d29::disable for the rest");
    let prev = hooks::OFF.with(|m| m.replace(m.get() | b));
    OffGuard(prev)
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for OffGuard {
    fn drop(&mut self) {
        hooks::OFF.with(|m| m.set(self.0));
    }
}

/// The byte key: the masked form runs at exact `0xF6` only.
pub fn masked_at(stmt: u8) -> bool {
    is_v6zk(stmt)
}

/// CONTROL, must FAIL [`inert_at_every_other_byte`]: keyed on `base_version == 4`.
#[cfg(any(test, feature = "test-support"))]
pub fn masked_at_by_base_version(stmt: u8) -> bool {
    base_version(stmt) == STMT_V4
}

/// `Ok` if `f` is true at `is_v6zk` (`0xF6`, `0xF7`) and false at every other byte; else the first byte that differs.
pub fn inert_at_every_other_byte(f: impl Fn(u8) -> bool) -> Result<(), u8> {
    for b in 0..=255u8 {
        if f(b) != is_v6zk(b) {
            return Err(b);
        }
    }
    Ok(())
}

/// Byte gate of Part 6 (the `av_mm` class A final). `0xF6`: the clear form is refused by the
/// existing `ClearPart::AvFinal` name and the masked form stands. Any other byte: the masked form is refused and the clear form
/// passes (the C1b list of `masked_port` stays its only gate there).
pub fn part6_form_gate(stmt: u8, form: SplitForm) -> Result<(), P106Refusal> {
    match (masked_at(stmt), form) {
        (true, SplitForm::Clear) => gate(P106Refusal::ClearAvFinal, false),
        (true, SplitForm::Padded) => Ok(()),
        (false, SplitForm::Clear) => Ok(()),
        (false, SplitForm::Padded) => gate(P106Refusal::NotV6zkByte, false),
    }
}

/// Byte gate of Part 10 (the exp split). `0xF6`: the clear split is refused by the existing
/// `ClearPart::ExpSplit` name and the padded split stands. Any other byte: the padded form is
/// refused and the clear form passes (the C1b list stays its only gate there).
pub fn part10_form_gate(stmt: u8, form: SplitForm) -> Result<(), P106Refusal> {
    match (masked_at(stmt), form) {
        (true, SplitForm::Clear) => gate(P106Refusal::ClearExpSplit, false),
        (true, SplitForm::Padded) => Ok(()),
        (false, SplitForm::Clear) => Ok(()),
        (false, SplitForm::Padded) => gate(P106Refusal::NotV6zkByte, false),
    }
}

pub fn den_claim_form_gate(stmt: u8, form: DenClaimForm) -> Result<(), P106Refusal> {
    match (masked_at(stmt), form) {
        (true, DenClaimForm::Clear) => gate(P106Refusal::DenClaimsClear, false),
        (true, DenClaimForm::Masked) => Ok(()),
        (false, DenClaimForm::Clear) => Ok(()),
        (false, DenClaimForm::Masked) => gate(P106Refusal::NotV6zkByte, false),
    }
}

/// The batch squeezes of the E3 blocks that step 2 does not carry: `bd_b` and `batt_b`.
/// `ba_b` is read from the step 2 public values (1 source).
#[derive(Clone, Debug, PartialEq)]
pub struct E3Public<C> {
    pub bd: Vec<C>,
    pub batt: Vec<C>,
}

pub fn den_form_target<C: ChallengeField>(ba: C, bd: C, batt: C, u: C, ab: [C; 2]) -> C {
    let two = C::one() + C::one();
    ba * u + bd * (two * ab[0] + ab[1] + C::one()) + batt
}

/// Inputs of the Parts 10 and 6 verifier for 1 head.
pub struct MaskedIn<'a, C> {
    /// The step 2 inputs: byte, geometry, divisors, `a`, `u`, public values, slots, head.
    pub padded: PaddedIn<'a, C>,
    /// The Den shape of the layer (`D_b` committed, E-20 r3).
    pub den: &'a DenShape,
    /// `theta_b` of each block (the `sc/row_point` squeezes).
    pub thetas: &'a [Vec<C>],
    /// `a_b ++ b_b` of each block (the `exp/dclaim` frame).
    pub dclaims: &'a [[C; 2]],
    /// The claim list the DB batch of the layer verified (`DbOut::claims`, `N_D` claims). The
    /// wire pairs are bound to it, never to a per-claim read of the cells.
    pub db: &'a [DbClaim<C>],
    /// The D term the E3 unit of each block proves (`sum_r eq(theta_b, r) D_b[r]` as the unit's
    /// summand sums it).
    pub unit_dmle: &'a [C],
    /// The pad constant `K_b` the E3 unit of each block carries in its summand (claimed; bound to
    /// the committed pad cells by [`P106Out::pad_const_claims`]).
    pub unit_pad_consts: &'a [C],
    pub e3: &'a E3Public<C>,
    /// The start claim of the masked E3 unit of each block (what its first round must sum to).
    pub unit_claims: &'a [C],
    /// The statement bound on `D` (`<= 2^32`).
    pub max_d: u64,
}

/// What an accepted head hands on.
#[derive(Clone, Debug)]
pub struct P106Out<C> {
    /// `lam_b` of the blocks (all 1).
    pub lams: Vec<C>,

    pub pad_const_claims: Vec<LinClaim<C>>,
}

/// Verify Parts 10 and 6 of head `padded.head` at `0xF6` on the Den form.
///
/// Order: byte, `D` bound, shapes, slot rules, Den pairs against the verified DB claim list,
/// `kappa`, CX-3 claim of every block, the pad constants, CX-4 `m_av` coefficient, then the step 2
/// production verifier. Returns `lam_b` (all 1). No `DenOpen` stands here.
pub fn verify_parts_10_6_masked<C: ChallengeField, O: PadHomeOpen<C>>(
    i: &MaskedIn<'_, C>,
    open: &O,
) -> Result<Vec<C>, P106Refusal> {
    verify_parts_10_6_masked_db(i, open).map(|o| o.lams)
}

/// [`verify_parts_10_6_masked`] with the pad constant claims of the blocks.
pub fn verify_parts_10_6_masked_db<C: ChallengeField, O: PadHomeOpen<C>>(
    i: &MaskedIn<'_, C>,
    open: &O,
) -> Result<P106Out<C>, P106Refusal> {
    let p = &i.padded;
    gate(P106Refusal::NotV6zkByte, masked_at(p.stmt))?;
    gate(P106Refusal::DenRange, i.max_d >= 1 && i.max_d <= MAX_D_CAP)?;
    let nb = p.geom.n_blocks.len();
    gate(
        P106Refusal::Shape,
        nb >= 2
            && p.geom.designated == nb - 1
            && i.den.e3_blocks == nb
            && p.head < i.den.heads
            && p.head < p.layer.heads.len()
            && p.u.len() == nb
            && p.public.ba.len() == nb
            && p.public.eps.len() == nb
            && i.thetas.len() == nb
            && i.dclaims.len() == nb
            && i.unit_dmle.len() == nb
            && i.unit_pad_consts.len() == nb
            && i.e3.bd.len() == nb
            && i.e3.batt.len() == nb
            && i.unit_claims.len() == nb,
    )?;
    let blocks = blocks_of(i.den).map_err(|_| P106Refusal::Shape)?;
    gate(
        P106Refusal::Shape,
        blocks.len() == nb
            && blocks.iter().zip(&p.geom.n_blocks).all(|(b, &n)| (b.0 + b.1) as u32 == n)
            && blocks.iter().zip(i.thetas).all(|(b, t)| t.len() == b.0),
    )?;
    p.layer.check(p.geom).map_err(P106Refusal::D29)?;

    gate(P106Refusal::DenPadCell, i.db.len() == i.den.n_claims())?;
    let mut idxs = Vec::with_capacity(nb);
    for (b, blk) in blocks.iter().enumerate() {
        let pt = e3_point(i.den, *blk, p.head, &i.thetas[b]).ok_or(P106Refusal::Shape)?;
        let idx = [
            i.den.e3_claim_index(p.head, b, 0).ok_or(P106Refusal::Shape)?,
            i.den.e3_claim_index(p.head, b, 1).ok_or(P106Refusal::Shape)?,
        ];
        let ok = [DenCol::U, DenCol::C].iter().enumerate().all(|(k, col)| {
            i.db.get(idx[k]).is_some_and(|c| {
                c.family == Family::E3
                    && c.pt == pt
                    && c.terms.len() == 1
                    && c.terms[0].0 == *col
                    && c.terms[0].1 == C::one()
                    && c.value == i.dclaims[b][k]
            })
        });
        gate(P106Refusal::DenValues, ok)?;
        idxs.push(idx);
    }
    // Part 6: the masked final needs kappa != 0.
    gate(P106Refusal::KappaZero, kappa_nonzero(p.public))?;
    // CX-3: the unit claim of every block is derived from the wire and the Den form.
    for b in 0..nb {
        let want = den_form_target(p.public.ba[b], i.e3.bd[b], i.e3.batt[b], p.u[b], i.dclaims[b]);
        gate(P106Refusal::Cx3Claim, i.unit_claims[b] == want)?;
    }

    let two = C::one() + C::one();
    let mut pad_const_claims = Vec::with_capacity(nb);
    for b in 0..nb {
        let wire_den = two * i.dclaims[b][0] + i.dclaims[b][1] + C::one();
        gate(P106Refusal::PadConst, i.e3.bd[b] * wire_den == i.e3.bd[b] * i.unit_dmle[b] + i.unit_pad_consts[b])?;
        let mut terms = pad_cell_terms(i.den, idxs[b][0], two * i.e3.bd[b]).ok_or(P106Refusal::Shape)?;
        terms.extend(pad_cell_terms(i.den, idxs[b][1], i.e3.bd[b]).ok_or(P106Refusal::Shape)?);
        pad_const_claims.push(LinClaim { terms, value: i.unit_pad_consts[b] });
    }
    // CX-4: the m_av term of block d is eps_d ba_d kappa, derived a second way.
    let d = p.geom.designated;
    let ones = vec![C::one(); nb];
    let plan = build_plan(p.geom, &p.layer.heads[p.head], p.public, &ones);
    let slot = p.layer.heads[p.head].m_av;
    let got = plan.blocks.get(d).and_then(|ts| ts.iter().find(|t| t.cell == Cell::Mav(slot)).map(|t| t.coef));
    gate(P106Refusal::Cx4MavCoef, got == Some(p.public.eps[d] * p.public.ba[d] * p.public.kappa))?;
    // The clear split of the step 2 plan check refuses by the existing `ClearPart::ExpSplit` name.
    let lams = verify_exp_split_padded(p, open).map_err(|r| match r {
        D29Refusal::ClearAtF6 => P106Refusal::ClearExpSplit,
        r => P106Refusal::D29(r),
    })?;
    Ok(P106Out { lams, pad_const_claims })
}

/// MODEL of the C2' layer opening for the pad constant claims: each claim holds on the committed
/// pad cells of `open`. Production: these claims ride the layer opening. Tests only.
#[cfg(any(test, feature = "test-support"))]
pub fn discharge_pad_const_claims<C: ChallengeField>(claims: &[LinClaim<C>], open: &dyn DenOpen<C>) -> Result<(), P106Refusal> {
    for c in claims {
        gate(P106Refusal::PadConst, open.eval_lin(c) == Some(c.value))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PT-42: the opening-unit census
// ---------------------------------------------------------------------------

/// An opening unit of an inference proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpeningUnit {
    /// The C2' layer opening of layer `k`.
    Layer(u8),
    /// The proof-end opening `O_end` (`n_g = 1`).
    OEnd,
    /// The E3 `O_tab` opening (V5-10): the optional 18th unit, not in version 5 of record.
    OTab,
    /// A unit of its own for the Den cells (E-20 (5) forbids it).
    DenHome,
    /// A unit of its own for the pad home cells (they sit in `O_l`: 0 units).
    PadHome,
    /// Any other unit.
    Other,
}

/// The units of a `0xF6` proof at `layers` layers: `layers` layer openings, `O_end`, and `O_tab`
/// when adopted.
pub fn census_units(layers: u8, otab: bool) -> Vec<OpeningUnit> {
    let mut v: Vec<OpeningUnit> = (0..layers).map(OpeningUnit::Layer).collect();
    v.push(OpeningUnit::OEnd);
    if otab {
        v.push(OpeningUnit::OTab);
    }
    v
}

/// PT-42 (C-9): at most 18 opening units per inference proof. At `0xF6` the units must be exactly
/// the census: every layer once, `O_end` once, `O_tab` only if adopted. The Den form and the
/// pad homes add 0 units. A 19th unit is refused by name (`19th opening unit (PT-42: at most
/// 18)`), a unit of the Den form or of the pad homes by its own name. Returns the unit count.
pub fn verify_opening_unit_budget_v6(
    stmt: u8,
    layers: u8,
    units: &[OpeningUnit],
    otab_adopted: bool,
) -> Result<usize, P106Refusal> {
    gate(P106Refusal::NotV6zkByte, masked_at(stmt))?;
    // The Den form adds 0 units (O-D5): the sum of the base units and the Den claim list is the base.
    let base = units.iter().filter(|u| !matches!(u, OpeningUnit::DenHome)).count();
    debug_assert_eq!(DB_OPENING_UNITS_ADDED, 0);
    let from_db = check_opening_units(base, DbOpening::LayerClaimList);
    // Every listed unit counts, including the ones the Den form or the pad homes would add.
    gate(P106Refusal::OpeningBudget, from_db.is_ok() && units.len() <= PT42_MAX_OPENING_UNITS)?;
    let (mut seen_layer, mut seen_end, mut seen_tab) = (vec![false; layers as usize], false, false);
    for u in units {
        match *u {
            OpeningUnit::Layer(k) => {
                gate(P106Refusal::UnlistedUnit, k < layers)?;
                if k < layers {
                    gate(P106Refusal::DuplicateUnit, !seen_layer[k as usize])?;
                    seen_layer[k as usize] = true;
                }
            }
            OpeningUnit::OEnd => {
                gate(P106Refusal::DuplicateUnit, !seen_end)?;
                seen_end = true;
            }
            OpeningUnit::OTab => {
                gate(P106Refusal::UnlistedUnit, otab_adopted)?;
                gate(P106Refusal::DuplicateUnit, !seen_tab)?;
                seen_tab = true;
            }
            OpeningUnit::DenHome => gate(P106Refusal::DbOwnUnit, false)?,
            OpeningUnit::PadHome => gate(P106Refusal::PadHomeUnit, false)?,
            OpeningUnit::Other => gate(P106Refusal::UnlistedUnit, false)?,
        }
    }
    gate(P106Refusal::MissingUnit, seen_layer.iter().all(|&s| s) && seen_end)?;
    Ok(units.len())
}

/// Live `0xF6` folded route closes `Z4-DEN-KB-CHANNEL` (`0` standalone `K_b` values on wire;
/// `K_b` folds into `SIGMA'_E3,b` with `f_C = eps / 2^(n_b)`).
pub const KB_CHANNEL_CLOSED_V6: bool = true;

/// Inputs to [`verify_and_build_v6_e3_closings`] for 1 head at exact `0xF6`.
/// Carries NO standalone `K_b` values (`standalone_kb_len` MUST be `0`).
/// Encode a layer `R-S` scalar home `q` as 1 C2' `LinTerm` on real `ORACLE_LAYER_MAIN` (`oracle = 1`)
/// matching `v4v.rs` / `rsl_c1b.rs`: 4-cell group at `scal_group_cell(log_n, q)`, `log_size = 2`,
/// point `[z1, z2]`, coefficient `coef * (1 + X)(1 + X^2)` so `[m_0, m_1, m_2, 0]` evaluates to `m`.
pub fn r_s_scalar_term<C: ChallengeField>(log_n: u32, q: u64, coef: C) -> Option<LinTerm<C>> {
    if q >= crate::fasr_next::exp::d29::RS_GROUPS as u64 {
        return None;
    }
    let cell = crate::skel::mask_slot::slot_base_checked(log_n)?
        .checked_add(crate::skel::mask_slot::R_S_START)?
        .checked_add(4 * q)?;
    let one = C::one();
    let x = C::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse()?;
    let z2 = x2 * (one + x2).inverse()?;
    let tail = (one + x) * (one + x2);
    Some(LinTerm {
        oracle: crate::den_stack::ORACLE_LAYER_MAIN_ID,
        offset: cell,
        log_size: 2,
        point: vec![z1, z2],
        coef: coef * tail,
    })
}

/// Inputs for building the folded `SIGMA'_E3,b` closing claims of 1 attention head at exact `0xF6`
/// directly on real `ORACLE_LAYER_MAIN` (`oracle = 1`): ZERO standalone `K_b` and ZERO pseudo-oracles.
pub struct E3FoldedHeadIn<'a, C> {
    pub stmt: u8,
    pub layer: u32,
    pub head: usize,
    pub log_n: u32,
    pub reg: zkml_verifier::db_commit::DenRegistry,
    pub geom: &'a SplitGeom,
    pub den: &'a DenShape,
    pub layer_pads: &'a LayerPads,
    pub divisors: &'a [u32],
    pub a: C,
    pub u: &'a [C],
    pub dclaims: &'a [[C; 2]],
    pub db_claims: &'a [DbClaim<C>],
    pub thetas: &'a [Vec<C>],
    pub ba: &'a [C],
    pub bd: &'a [C],
    pub batt: &'a [C],
    pub eps_e3: &'a [C],
    pub kappa_av: C,
    pub unit_claims: &'a [C],
    pub e3_residuals: &'a [C],
    pub e3_mask_terms: &'a [Vec<LinTerm<C>>],
    pub max_d: u64,
}

/// Live `0xF6` folded E3 + Part 6 + Den closing builder (closes `Z4-DEN-KB-CHANNEL` and Bug C-3):
/// - Refuses any byte != `0xF6`, any `max_d > 2^32`, any `kappa_av == 0`.
/// - Enforces Bug C-3 (`m_av` homed at `av_mm_home_q(head) = 6 + 12 * head`, never `6000 + head`).
/// - Verifies CC-15 PD (`sum_b u_b == a`, divisors == `n_b`) and binds every `(z_u, z_c)` wire pair
///   against the verified DB claim list `db_claims` (no per-claim cell read).
/// - Builds 1 folded `LinClaim<C>` `SIGMA'_E3,b` per block `b` on REAL `ORACLE_LAYER_MAIN` (`oracle = 1`):
///     `f_C * ba_b * o_b` (`R-S` scalar groups via [`r_s_scalar_term`]: `m_b` for `b != d`,
///     `kappa_av * m_av - sum m_{b'}` for `b == d`), `f_C * bd_b * (2 * p_u + p_c)` (via
///     `pad_cell_terms_oracle1`), and the E3 `R-B` round-mask terms, with target `e3_residuals[b]`.
pub fn verify_and_build_v6_e3_closings<C: ChallengeField>(
    i: &E3FoldedHeadIn<'_, C>,
) -> Result<Vec<LinClaim<C>>, P106Refusal> {
    gate(P106Refusal::NotV6zkByte, masked_at(i.stmt))?;
    gate(P106Refusal::DenRange, i.max_d > 0 && i.max_d <= MAX_D_CAP)?;
    gate(P106Refusal::KappaZero, !i.kappa_av.is_zero())?;

    let nb = i.geom.n_blocks.len();
    let d = i.geom.designated;
    let shapes_ok = nb >= 2
        && nb <= crate::fasr_next::exp::d29::MAX_E3_BLOCKS
        && d < nb
        && i.head < i.den.heads
        && i.head < i.layer_pads.heads.len()
        && i.layer_pads.layer == i.layer
        && i.den.e3_blocks == nb
        && i.divisors.len() == nb
        && i.u.len() == nb
        && i.dclaims.len() == nb
        && i.thetas.len() == nb
        && i.ba.len() == nb
        && i.bd.len() == nb
        && i.batt.len() == nb
        && i.eps_e3.len() == nb
        && i.unit_claims.len() == nb
        && i.e3_residuals.len() == nb
        && i.e3_mask_terms.len() == nb;
    gate(P106Refusal::Shape, shapes_ok)?;
    if !shapes_ok {
        return Err(P106Refusal::Shape);
    }

    // Bug C-3 check: m_av must sit at av_mm's own E-1 port scalar (q = 6 + 12 * h).
    i.layer_pads.check_v6_live(i.geom).map_err(P106Refusal::D29)?;
    let slots = &i.layer_pads.heads[i.head];
    gate(P106Refusal::Cx4MavCoef, slots.m_av.q == av_mm_home_q(i.head))?;

    // CC-15 Precondition PD + split sum.
    let pd = crate::fasr_next::exp::verify_exp_split_pd(&i.geom.n_blocks, i.divisors, d, i.a, i.u);
    if let Err((name, _)) = pd {
        let r = if name == crate::fasr_next::exp::NAME_EXP_SPLIT_DIV {
            D29Refusal::Divisor
        } else if name == crate::fasr_next::exp::NAME_EXP_SPLIT_SUM {
            D29Refusal::Sum
        } else {
            D29Refusal::Shape
        };
        return Err(P106Refusal::D29(r));
    }

    // Verified DB claim list must carry all N_D claims of the layer.
    gate(P106Refusal::DenPadCell, i.db_claims.len() == i.den.n_claims())?;
    let blocks = blocks_of(i.den).map_err(|_| P106Refusal::Shape)?;
    let two = C::one() + C::one();
    let mut closings = Vec::with_capacity(nb);

    for b in 0..nb {
        let blk = blocks[b];
        let pt = e3_point(i.den, blk, i.head, &i.thetas[b]).ok_or(P106Refusal::Shape)?;
        let (ia, ib) = (
            i.den.e3_claim_index(i.head, b, 0).ok_or(P106Refusal::Shape)?,
            i.den.e3_claim_index(i.head, b, 1).ok_or(P106Refusal::Shape)?,
        );
        let ca = i.db_claims.get(ia).ok_or(P106Refusal::DenPadCell)?;
        let cb = i.db_claims.get(ib).ok_or(P106Refusal::DenPadCell)?;
        let pair_ok = ca.family == Family::E3
            && cb.family == Family::E3
            && ca.pt == pt
            && cb.pt == pt
            && ca.terms.as_slice() == [(DenCol::U, C::one())]
            && cb.terms.as_slice() == [(DenCol::C, C::one())]
            && ca.value == i.dclaims[b][0]
            && cb.value == i.dclaims[b][1];
        gate(P106Refusal::DenValues, pair_ok)?;

        // CX-3 start claim binding.
        let want_claim = den_form_target(i.ba[b], i.bd[b], i.batt[b], i.u[b], i.dclaims[b]);
        gate(P106Refusal::Cx3Claim, i.unit_claims[b] == want_claim)?;

        // Lemma A constant shift factor f_C = eps_b / 2^(n_b).
        let fc = v6_e3_const_factor(i.eps_e3[b], i.geom.n_blocks[b]);
        let mut terms = Vec::new();

        // 1. Part 10 / Part 6 offset terms: ba_b * o_b on real ORACLE_LAYER_MAIN R-S groups.
        if b != d {
            let p_idx = if b < d { b } else { b - 1 };
            terms.push(
                r_s_scalar_term(i.log_n, slots.pads[p_idx].q as u64, fc * i.ba[b])
                    .ok_or(P106Refusal::Shape)?,
            );
        } else {
            // Designated block d: o_d = kappa_av * m_av - sum_{b' != d} m_{b'}.
            terms.push(
                r_s_scalar_term(i.log_n, slots.m_av.q as u64, fc * i.ba[d] * i.kappa_av)
                    .ok_or(P106Refusal::Shape)?,
            );
            for pad_slot in &slots.pads {
                terms.push(
                    r_s_scalar_term(i.log_n, pad_slot.q as u64, -(fc * i.ba[d]))
                        .ok_or(P106Refusal::Shape)?,
                );
            }
        }

        // 2. Folded K_b Den pad terms on real ORACLE_LAYER_MAIN DenRegistry pad cells.
        let tu = crate::den_stack::pad_cell_terms_oracle1(i.den, i.reg, ia, fc * two * i.bd[b])
            .ok_or(P106Refusal::DenPadCell)?;
        let tc = crate::den_stack::pad_cell_terms_oracle1(i.den, i.reg, ib, fc * i.bd[b])
            .ok_or(P106Refusal::DenPadCell)?;
        terms.extend(tu);
        terms.extend(tc);

        // 3. E3 round-mask terms on real ORACLE_LAYER_MAIN R-B frames.
        terms.extend(i.e3_mask_terms[b].iter().cloned());

        closings.push(LinClaim { terms, value: i.e3_residuals[b] });
    }

    Ok(closings)
}

/// Merge a layer's folded `SIGMA'_DB` (all 7 DB finals + 153 mask terms in 1 `LinClaim`),
/// all `SIGMA'_E3,h,b` (with `K_b` and `o_b`/`m_av` folded in), and the E3 masked atom closings
/// into 1 C2' functional set per layer (`0` standalone `K_b`, `0` clear DB finals, `0` added units).
pub fn merge_layer_c2p_functional_set<C: ChallengeField>(
    layer: u32,
    db_out: &DbFoldedOut<C>,
    e3_closings: Vec<LinClaim<C>>,
    atom_closings: Vec<LinClaim<C>>,
) -> C2pLayerFunctionalSet<C> {
    C2pLayerFunctionalSet {
        layer,
        sigma_db: db_out.sigma_db.clone(),
        e3_closings,
        atom_closings,
        standalone_kb_count: 0,
        clear_db_finals: 0,
        opening_units_added: db_out.opening_units_added,
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod reference {
    //! Reference side (tests and `test-support` only): the REFERENCE PROVER of 1 head (pads and
    //! `m_av` at the pinned pad PRF `SCAL_TAG` through `SplitSecret::from_seed`, the wire from
    //! `wire()`, the closing values from the verifier's own `build_plan`), the lemma map, the
    //! simulator, the planted leaks and the statistical distinguisher. 1 author with the
    //! verifier: the separate-author twin (L-093) is owed with the device kernels.
    //!
    //! `sigma` is the lemma model of the opened closing residual: its data part is a uniform
    //! R-B stand-in from the MSC round-mask PRF (`MASK_TAG`, `c2p_msc.cuh:10-11`). It is not a
    //! value the verifier computes (the verifier closes on `F_b u_b`).
    use super::*;
    use crate::fasr_next::exp::d29::reference::{eq_weights, kind_value, SplitSecret};
    use crate::fasr_next::exp::d29::{LayerPads, SplitGeom, SplitPublic};
    use crate::fasr_next::field::{canon, B};
    use ark_ff::{Field, Zero};

    /// Pad PRF tag of the MSC round masks (`c2p_msc.cuh:10-11`): the stand-in for the `R-B` data
    /// cells of the 4 closings ONLY. The pads and `m_av` use `SCAL_TAG` (d29 r2 2.8).
    pub const MASK_TAG: [u8; 16] = *b"fasr.sc.mask.v1\0";
    /// Blocks and pads of the record head.
    pub const NB: usize = 4;
    pub const PADS: usize = NB - 1;
    /// Data cells per closing in the model (`A_data` is 12 x 32).
    pub const DATA: usize = 8;

    /// Solve `rows x = rhs` over `GF(p)`; free variables are 0. `None` if inconsistent.
    pub fn solve_gfp(rows: &[Vec<B>], rhs: &[B]) -> Option<Vec<B>> {
        let (n, cols) = (rows.len(), rows.first().map_or(0, |r| r.len()));
        let mut m: Vec<Vec<B>> = rows.iter().zip(rhs).map(|(r, &y)| r.iter().copied().chain([y]).collect()).collect();
        let (mut rank, mut piv) = (0usize, Vec::new());
        for c in 0..cols {
            let Some(p) = (rank..n).find(|&r| !m[r][c].is_zero()) else { continue };
            m.swap(rank, p);
            let inv = m[rank][c].inverse()?;
            for x in m[rank].iter_mut() {
                *x *= inv;
            }
            for r in 0..n {
                if r != rank && !m[r][c].is_zero() {
                    let f = m[r][c];
                    let pivot = m[rank].clone();
                    for (x, y) in m[r].iter_mut().zip(&pivot) {
                        *x -= f * *y;
                    }
                }
            }
            piv.push(c);
            rank += 1;
            if rank == n {
                break;
            }
        }
        if (rank..n).any(|r| !m[r][cols].is_zero()) {
            return None;
        }
        let mut x = vec![B::zero(); cols];
        for (r, &c) in piv.iter().enumerate() {
            x[c] = m[r][cols];
        }
        Some(x)
    }

    /// Public parameters of the view: the head's public values (`kappa`, `F_b = eps_b ba_b`) and
    /// the weights `eq(g_b, i)` of the 4 closing points.
    #[derive(Clone, Debug)]
    pub struct Params<C> {
        pub public: SplitPublic<C>,
        pub w: Vec<Vec<C>>,
    }

    impl<C: ChallengeField> Params<C> {
        /// From the head's public values and the closing points `g_b` (3 coordinates each).
        pub fn new(public: SplitPublic<C>, g: &[Vec<C>]) -> Self {
            assert_eq!(g.len(), NB);
            assert_eq!((public.ba.len(), public.eps.len()), (NB, NB));
            Params { w: g.iter().map(|x| eq_weights(x)).collect(), public }
        }

        pub fn kappa(&self) -> C {
            self.public.kappa
        }

        pub fn f(&self, b: usize) -> C {
            self.public.f(b)
        }
    }

    /// The fresh randomness of the real view: pads, `m_av`, and the data cells of the 4 closings.
    #[derive(Clone, Debug)]
    pub struct Rand<C> {
        pub pads: [C; PADS],
        pub m_av: C,
        pub rho: [[B; DATA]; NB],
    }

    /// The view the verifier holds per head: `a`, `u_0..u_2` (`u_3 = a - sum`), the 4 closing values.
    #[derive(Clone, Debug, PartialEq)]
    pub struct View<C> {
        pub a: C,
        pub u: [C; PADS],
        pub sigma: [C; NB],
    }

    /// A planted defect of the real generator (each one is a leak).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Defect {
        None,
        /// Pad 1 reuses pad 0 (a shared slot).
        PadReuse,
        /// The data cells of the closings are 0 (a missing round mask).
        NoDataMask,
        /// The pads are 0 (the T-E25 row).
        PadsZero,
        /// `kappa` is 0 for the prover (`a = V`).
        KappaZero,
    }

    /// The 4 planted leaks, in the order of [`relation_counts`].
    pub const PLANTED: [Defect; 4] = [Defect::PadReuse, Defect::NoDataMask, Defect::PadsZero, Defect::KappaZero];

    fn pad_term<C: ChallengeField>(b: usize, kappa: C, r: &Rand<C>) -> C {
        if b < PADS {
            r.pads[b]
        } else {
            r.pads.iter().fold(C::zero(), |s, &x| s - x) + kappa * r.m_av
        }
    }

    fn data_term<C: ChallengeField>(w: &[C], rho: &[B; DATA]) -> C {
        w.iter().zip(rho).fold(C::zero(), |s, (&wi, &ri)| s + wi.mul_base(ri))
    }

    /// The LEMMA MAP: the view from secret block values `v`, randomness `r` and a planted `defect`.
    pub fn forward<C: ChallengeField>(p: &Params<C>, v: &[C; NB], r: &Rand<C>, defect: Defect) -> View<C> {
        let mut r = r.clone();
        let mut kappa = p.kappa();
        match defect {
            Defect::None => {}
            Defect::PadReuse => r.pads[1] = r.pads[0],
            Defect::NoDataMask => r.rho = [[B::zero(); DATA]; NB],
            Defect::PadsZero => r.pads = [C::zero(); PADS],
            Defect::KappaZero => kappa = C::zero(),
        }
        let total = v.iter().fold(C::zero(), |s, &x| s + x);
        let u = [0, 1, 2].map(|j| v[j] + r.pads[j]);
        let sigma = [0, 1, 2, 3].map(|b| p.f(b) * (data_term(&p.w[b], &r.rho[b]) + pad_term(b, kappa, &r)));
        View { a: total + kappa * r.m_av, u, sigma }
    }

    /// A preimage of `t` under the honest map for the secret `v`: `None` if no randomness gives `t`.
    pub fn preimage<C: ChallengeField>(p: &Params<C>, v: &[C; NB], t: &View<C>) -> Option<Rand<C>> {
        let total = v.iter().fold(C::zero(), |s, &x| s + x);
        let kinv = p.kappa().inverse()?;
        let m_av = (t.a - total) * kinv;
        let pads = [0, 1, 2].map(|j| t.u[j] - v[j]);
        let mut r = Rand { pads, m_av, rho: [[B::zero(); DATA]; NB] };
        for b in 0..NB {
            let target = t.sigma[b] * p.f(b).inverse()? - pad_term(b, p.kappa(), &r);
            let rows: Vec<Vec<B>> = (0..C::DEGREE).map(|k| p.w[b].iter().map(|x| x.coords()[k]).collect()).collect();
            let rhs = target.coords();
            let x = solve_gfp(&rows, &rhs)?;
            r.rho[b].copy_from_slice(&x);
        }
        Some(r)
    }

    /// The simulator view: `a, u_0..u_2, sigma_0..sigma_3` uniform (`u_3` is derived).
    pub fn sim_view<C: ChallengeField>(seed: &[u8; 32], q: u32) -> View<C> {
        let c = |slot: u32| prf_c::<C>(seed, 0x51, q * 16 + slot);
        View { a: c(0), u: [c(1), c(2), c(3)], sigma: [c(4), c(5), c(6), c(7)] }
    }

    /// 1 uniform `C` from the PRF at `(space, q)` (simulator draws).
    pub fn prf_c<C: ChallengeField>(seed: &[u8; 32], space: u32, q: u32) -> C {
        let cs: Vec<B> = (0..C::DEGREE as u64).map(|t| B::from(kind_value(seed, &MASK_TAG, space, q, t))).collect();
        C::from_coords(&cs).expect("DEGREE coordinates")
    }

    /// The 32-byte private seed of view `q` of arm `arm`: 1 independent key per real view.
    pub fn view_seed(master: &[u8; 32], arm: u8, q: u32) -> [u8; 32] {
        let mut h = blake3::Hasher::new_keyed(master);
        h.update(b"p106.view.seed");
        h.update(&[arm]);
        h.update(&q.to_le_bytes());
        *h.finalize().as_bytes()
    }

    /// The head of the layer the reference prover works on.
    #[derive(Clone, Copy)]
    pub struct Head<'a> {
        pub geom: &'a SplitGeom,
        pub layer: &'a LayerPads,
        pub head: usize,
    }

    /// The data cells of the 4 closings (R-B round-mask stand-ins from `MASK_TAG`): 0 when the
    /// round mask is missing.
    pub fn data_cells(seed: &[u8; 32], defect: Defect) -> [[B; DATA]; NB] {
        let mut rho = [[B::zero(); DATA]; NB];
        if defect == Defect::NoDataMask {
            return rho;
        }
        for (b, row) in rho.iter_mut().enumerate() {
            for (i, x) in row.iter_mut().enumerate() {
                *x = B::from(kind_value(seed, &MASK_TAG, 0x71, (b * DATA + i) as u32, 0));
            }
        }
        rho
    }

    /// The secret side of the reference prover: pads and `m_av` from the pinned pad PRF
    /// (`SCAL_TAG` at `(layer_space, q)`), with the planted pad leaks applied.
    pub fn prover_secret<C: ChallengeField>(seed: &[u8; 32], h: &Head<'_>, v: &[C; NB], defect: Defect) -> SplitSecret<C> {
        let mut s = SplitSecret::from_seed(seed, &h.layer.heads[h.head], v.to_vec());
        assert_eq!(s.pads.len(), PADS);
        match defect {
            Defect::PadReuse => s.pads[1] = s.pads[0],
            Defect::PadsZero => s.pads.iter_mut().for_each(|x| *x = C::zero()),
            _ => {}
        }
        s
    }

    /// The honest randomness of the reference prover (for the lemma map).
    pub fn rand_of_prover<C: ChallengeField>(sec: &SplitSecret<C>, seed: &[u8; 32]) -> Rand<C> {
        Rand { pads: [sec.pads[0], sec.pads[1], sec.pads[2]], m_av: sec.m_av, rho: data_cells(seed, Defect::None) }
    }

    /// The REAL view of 1 head from the reference prover: the wire from `SplitSecret::wire`, the
    /// closing values from the verifier's own `build_plan` evaluated on the prover's cells.
    pub fn real_view<C: ChallengeField>(p: &Params<C>, h: &Head<'_>, seed: &[u8; 32], v: &[C; NB], defect: Defect) -> View<C> {
        let slots = &h.layer.heads[h.head];
        let sec = prover_secret(seed, h, v, defect);
        let mut public = p.public.clone();
        if defect == Defect::KappaZero {
            public.kappa = C::zero();
        }
        let ones = vec![C::one(); NB];
        let (a, u) = sec.wire(h.geom, &ones, public.kappa);
        let home = sec.home(slots);
        let rho = data_cells(seed, defect);
        let plan = build_plan(h.geom, slots, &public, &ones);
        let mut sigma = [C::zero(); NB];
        for (b, ts) in plan.blocks.iter().enumerate() {
            for t in ts {
                let x = match t.cell {
                    Cell::Data(i) => data_term(&p.w[i], &rho[i]),
                    Cell::Pad(s) | Cell::Mav(s) => home.cells[&s],
                };
                sigma[b] += t.coef * x;
            }
        }
        View { a, u: [u[0], u[1], u[2]], sigma }
    }

    /// The 2-claim sum `L = sum_b sigma_b / F_b` of the 4 closings (the pads cancel inside it by
    /// the signs of d29 2.2; that is NOT the privacy argument).
    pub fn two_claim_sum<C: ChallengeField>(p: &Params<C>, t: &View<C>) -> C {
        (0..NB).fold(C::zero(), |s, b| s + t.sigma[b] * p.f(b).inverse().expect("F_b != 0"))
    }

    fn relation_planted<C: ChallengeField>(p: &Params<C>, v: &[C; NB], t: &View<C>, defect: Defect) -> bool {
        let total = v.iter().fold(C::zero(), |s, &x| s + x);
        match defect {
            Defect::None => false,
            Defect::PadReuse => t.u[1] - v[1] == t.u[0] - v[0],
            Defect::PadsZero => (0..PADS).all(|j| t.u[j] == v[j]),
            Defect::KappaZero => t.a == total,
            // With no data cells the 2-claim sum equals kappa m_av = a - V (attack A4).
            Defect::NoDataMask => two_claim_sum(p, t) == t.a - total,
        }
    }

    /// The linear relation of a planted leak (true when it holds). For `Defect::None` it is true
    /// when ANY of the 4 planted relations holds: an honest view must hold none.
    pub fn relation<C: ChallengeField>(p: &Params<C>, v: &[C; NB], t: &View<C>, defect: Defect) -> bool {
        match defect {
            Defect::None => PLANTED.iter().any(|&d| relation_planted(p, v, t, d)),
            d => relation_planted(p, v, t, d),
        }
    }

    /// How many of `n` real views of the generator `defect` hold each of the 4 planted relations.
    pub fn relation_counts<C: ChallengeField>(
        p: &Params<C>,
        v: &[C; NB],
        h: &Head<'_>,
        master: &[u8; 32],
        defect: Defect,
        n: usize,
    ) -> [usize; 4] {
        let mut out = [0usize; 4];
        for q in 0..n as u32 {
            let t = real_view(p, h, &view_seed(master, 0, q), v, defect);
            for (k, &d) in PLANTED.iter().enumerate() {
                out[k] += relation_planted(p, v, &t, d) as usize;
            }
        }
        out
    }

    /// What a distinguisher found.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Distinguished {
        pub defect: Defect,
        pub real_holds: usize,
        pub sim_holds: usize,
        pub of: usize,
    }

    /// Run the relation distinguisher for `defect` on `n` views of the reference prover with that
    /// planted defect and `n` simulator views, for the secret `v`: the relation must hold on all
    /// real views and on no simulator view. `Err(Distinguished)` when it does (the leak is
    /// detected). For `Defect::None` the relation is "any planted relation holds".
    pub fn distinguish<C: ChallengeField>(
        p: &Params<C>,
        v: &[C; NB],
        h: &Head<'_>,
        master: &[u8; 32],
        defect: Defect,
        n: usize,
    ) -> Result<(), Distinguished> {
        let (mut real, mut sim) = (0, 0);
        for q in 0..n as u32 {
            let t = real_view(p, h, &view_seed(master, 0, q), v, defect);
            real += relation(p, v, &t, defect) as usize;
            sim += relation(p, v, &sim_view::<C>(master, q), defect) as usize;
        }
        if real == n && sim == 0 {
            Err(Distinguished { defect, real_holds: real, sim_holds: sim, of: n })
        } else {
            Ok(())
        }
    }

    // -- the statistical distinguisher (chi-square on many seeds) ----------------------------------

    /// Buckets of a histogram: the low 4 bits of the canonical value of a coordinate.
    pub const BUCKETS: usize = 16;
    /// Chi-square bound at 15 degrees of freedom: `P(chi > 60) < 2e-7` under uniformity.
    pub const CHI_MAX: f64 = 60.0;
    /// Views per arm of the statistical test.
    pub const STAT_N: usize = 4096;

    /// Histograms of a vector of field functionals: `cells[functional][coordinate][bucket]`.
    #[derive(Clone, Debug, Default)]
    pub struct Hist {
        pub n: usize,
        pub cells: Vec<Vec<[u32; BUCKETS]>>,
    }

    impl Hist {
        pub fn new() -> Self {
            Hist::default()
        }

        /// Count one view: the functionals of it, every coordinate into its bucket.
        pub fn add<C: ChallengeField>(&mut self, fs: &[C]) {
            if self.cells.is_empty() {
                self.cells = vec![vec![[0u32; BUCKETS]; C::DEGREE]; fs.len()];
            }
            assert_eq!(self.cells.len(), fs.len());
            for (k, x) in fs.iter().enumerate() {
                for (j, c) in x.coords().into_iter().enumerate() {
                    self.cells[k][j][(canon(c) % BUCKETS as u64) as usize] += 1;
                }
            }
            self.n += 1;
        }
    }

    /// The first statistic over the bound.
    #[derive(Clone, Debug, PartialEq)]
    pub struct StatFail {
        pub test: &'static str,
        pub functional: usize,
        pub coord: usize,
        pub chi: f64,
    }

    /// Chi-square of 1 histogram against the uniform law.
    pub fn chi_uniform(h: &[u32; BUCKETS]) -> f64 {
        let n: u32 = h.iter().sum();
        let e = n as f64 / BUCKETS as f64;
        h.iter().map(|&x| (x as f64 - e) * (x as f64 - e) / e).sum()
    }

    /// Chi-square of homogeneity of 2 histograms with equal sample sizes.
    pub fn chi_homog(a: &[u32; BUCKETS], b: &[u32; BUCKETS]) -> f64 {
        a.iter()
            .zip(b)
            .filter(|(x, y)| **x + **y > 0)
            .map(|(&x, &y)| (x as f64 - y as f64) * (x as f64 - y as f64) / (x + y) as f64)
            .sum()
    }

    /// Every functional and coordinate of `h` is uniform (chi-square below [`CHI_MAX`]).
    pub fn stat_uniform(h: &Hist, test: &'static str) -> Result<(), StatFail> {
        for (functional, per) in h.cells.iter().enumerate() {
            for (coord, c) in per.iter().enumerate() {
                let chi = chi_uniform(c);
                if chi.is_nan() || chi >= CHI_MAX {
                    return Err(StatFail { test, functional, coord, chi });
                }
            }
        }
        Ok(())
    }

    /// Every functional and coordinate of `a` and `b` have the same law (chi-square of homogeneity).
    pub fn stat_homogeneous(a: &Hist, b: &Hist, test: &'static str) -> Result<(), StatFail> {
        assert_eq!((a.n, a.cells.len()), (b.n, b.cells.len()), "equal sample sizes");
        for (functional, (pa, pb)) in a.cells.iter().zip(&b.cells).enumerate() {
            for (coord, (ca, cb)) in pa.iter().zip(pb).enumerate() {
                let chi = chi_homog(ca, cb);
                if chi.is_nan() || chi >= CHI_MAX {
                    return Err(StatFail { test, functional, coord, chi });
                }
            }
        }
        Ok(())
    }

    /// The honest arm: the real views of 2 secret sets and the simulator views are each uniform
    /// on every functional, and pairwise of the same law. A planted leak fails it.
    pub fn stat_indistinguishable(real1: &Hist, real2: &Hist, sim: &Hist) -> Result<(), StatFail> {
        stat_uniform(real1, "real set 1 not uniform")?;
        stat_uniform(real2, "real set 2 not uniform")?;
        stat_uniform(sim, "simulator not uniform")?;
        stat_homogeneous(real1, sim, "real set 1 differs from the simulator")?;
        stat_homogeneous(real2, sim, "real set 2 differs from the simulator")?;
        stat_homogeneous(real1, real2, "real set 1 differs from real set 2")
    }

    /// The functionals of a view the test histograms: the 8 view components, the 3 differences of
    /// the padded parts, and `L - a` (the 2-claim sum against the final).
    pub fn functionals<C: ChallengeField>(p: &Params<C>, t: &View<C>) -> Vec<C> {
        vec![
            t.a,
            t.u[0],
            t.u[1],
            t.u[2],
            t.sigma[0],
            t.sigma[1],
            t.sigma[2],
            t.sigma[3],
            t.u[1] - t.u[0],
            t.u[2] - t.u[1],
            t.u[2] - t.u[0],
            two_claim_sum(p, t) - t.a,
        ]
    }

    /// Histogram of `n` real views of the reference prover (arm `arm`, planted `defect`).
    pub fn hist_real<C: ChallengeField>(
        p: &Params<C>,
        h: &Head<'_>,
        master: &[u8; 32],
        arm: u8,
        v: &[C; NB],
        defect: Defect,
        n: usize,
    ) -> Hist {
        let mut hs = Hist::new();
        for q in 0..n as u32 {
            let t = real_view(p, h, &view_seed(master, arm, q), v, defect);
            hs.add(&functionals(p, &t));
        }
        hs
    }

    /// Histogram of `n` simulator views.
    pub fn hist_sim<C: ChallengeField>(p: &Params<C>, master: &[u8; 32], n: usize) -> Hist {
        let mut hs = Hist::new();
        for q in 0..n as u32 {
            hs.add(&functionals(p, &sim_view::<C>(master, q)));
        }
        hs
    }

    use crate::den_stack::{req_point, DenColumns};
    use crate::fasr_next::fs::{challenges, Blake3Chain};
    use crate::fasr_next::tags::{SC_CH, SC_ROW_POINT};
    use crate::skel::mask_slot::layer_space;
    use zkml_verifier::db_commit::DEN_TREES;

    pub const DEN_PAD_TAG: [u8; 16] = *b"fasr.zf.denpad1\0";
    /// Heads in the Den part of a view (the pair makes a shared-head pad visible).
    pub const DEN_HEADS: usize = 2;
    /// Claim pairs per head in the view: the `NB` E3 pairs and 1 requant pair.
    pub const DEN_PAIRS_PER_HEAD: usize = NB + 1;

    /// The pad of claim `idx` of layer `layer`: 3 draws `t = 0..2` of the pad PRF at
    /// `(layer_space, idx)`, the coordinates of a `GF(p^3)` value.
    pub fn den_pad<C: ChallengeField>(seed: &[u8; 32], layer: u32, idx: usize) -> C {
        let sp = layer_space(layer);
        let cs: Vec<B> = (0..C::DEGREE as u64).map(|t| B::from(kind_value(seed, &DEN_PAD_TAG, sp, idx as u32, t))).collect();
        C::from_coords(&cs).expect("DEGREE coordinates")
    }

    /// The pad column of 1 layer: `N_D` values; the 3 leaf indices are 0 (the verifier derives
    /// those claims, so they carry no pad).
    pub fn den_pads<C: ChallengeField>(seed: &[u8; 32], layer: u32, shape: &DenShape) -> Vec<C> {
        (0..shape.n_claims()).map(|i| if i < DEN_TREES { C::zero() } else { den_pad::<C>(seed, layer, i) }).collect()
    }

    /// A planted defect of the Den pads (each one is a leak).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DenDefect {
        None,
        /// The pads are 0: the wire carries the clear claim values.
        ClearClaim,
        /// Block 1 reuses the pads of block 0 (the same cell twice).
        PadReuse,
        /// The 2nd head reads the pads of the 1st head's cells.
        HeadShared,

        TailZero,
        /// The DB rounds are UNMASKED (`h = 0`, `S_H_db = 0`): the rounds are `eps` times the plain
        /// rounds. The filler is random.
        MaskOff,

        PreFix,
    }

    /// The planted Den leaks.
    pub const DEN_PLANTED: [DenDefect; 6] = [
        DenDefect::ClearClaim,
        DenDefect::PadReuse,
        DenDefect::HeadShared,
        DenDefect::TailZero,
        DenDefect::MaskOff,
        DenDefect::PreFix,
    ];

    /// Rounds of the DB sum-check in the simulated toy layer (`n_Den` of `DenShape::new(4, 4, 4)`).
    pub const SIM_DB_ROUNDS: usize = 6;

    /// What the verifier holds of the masked DB sum-check besides the pairs: `S_H_db`, the round
    /// messages and the 7 finals (`u~, ul~, c~, P_0~, P_1~, P_2~, h~`).
    #[derive(Clone, Debug, PartialEq)]
    pub struct DbView<C> {
        pub mask_sum: C,
        pub rounds: Vec<[C; 3]>,
        pub finals: Vec<C>,
    }

    /// The wire pairs the verifier holds: for each of the [`DEN_HEADS`] heads, the `NB` E3 pairs
    /// then the requant pair, and the DB transcript that follows them.
    #[derive(Clone, Debug, PartialEq)]
    pub struct DenView<C> {
        pub pairs: Vec<[C; 2]>,
        /// The masked DB layer transcript (empty in the analytic arm of [`real_den_view`]).
        pub db: Option<DbView<C>>,
    }

    /// What a distinguisher that knows the secret columns computes from the public transcript:
    /// the true pairs and, for the DB part, the 2 exact predictions the planted leaks satisfy.
    #[derive(Clone, Debug)]
    pub struct DenTruth<C> {
        pub pairs: Vec<[C; 2]>,
        pub db: Option<DbKnown<C>>,
    }

    /// The DB predictions of a secret-knowing distinguisher (from the claims, the true columns and
    /// the pads `wire - truth`).
    #[derive(Clone, Debug)]
    pub struct DbKnown<C> {
        pub eps: C,
        /// `s(0)` of round 0 of the PLAIN (unmasked) DB sum-check.
        pub plain_s0: C,
        /// `zero_ext * sum_{x < N_D} eq(rho_low, x) pad_x`: what the pad finals read when the filler
        /// tail is 0.
        pub pad_final_expect: C,
    }

    /// The challenge points of view `q` at head `h`: the `NB` E3 points and the requant point.
    pub fn den_points<C: ChallengeField>(shape: &DenShape, q: u32, h: usize) -> (Vec<Vec<C>>, Vec<C>) {
        let blocks = blocks_of(shape).expect("registered cover");
        let label = [b"p106-den-pts".as_slice(), &q.to_le_bytes()].concat();
        let mut ch = Blake3Chain::new(&label, 0, C::FIELD_ID, &[0x44; 32]);
        let pts = blocks
            .iter()
            .map(|blk| {
                let th = challenges::<C, _>(&mut ch, SC_ROW_POINT, blk.0);
                e3_point(shape, *blk, h, &th).expect("theta length")
            })
            .collect();
        let rho = challenges::<C, _>(&mut ch, SC_CH, shape.log_s as usize);
        (pts, req_point(shape, h, &rho).expect("rho length"))
    }

    /// The TRUE claim pairs of the secret columns `cols` at view `q`, heads `heads`.
    pub fn den_truth<C: ChallengeField>(shape: &DenShape, cols: &DenColumns, heads: [usize; DEN_HEADS], q: u32) -> Vec<[C; 2]> {
        let mut out = Vec::with_capacity(DEN_HEADS * DEN_PAIRS_PER_HEAD);
        for h in heads {
            let (pts, rq) = den_points::<C>(shape, q, h);
            for pt in pts.iter().chain(std::iter::once(&rq)) {
                out.push([cols.mle::<C>(DenCol::U, pt).expect("n_Den"), cols.mle::<C>(DenCol::C, pt).expect("n_Den")]);
            }
        }
        out
    }

    /// The claim index of pair `k` (0..NB E3, NB the requant pair) of head `h`, value `which`.
    fn pair_index(shape: &DenShape, h: usize, k: usize, which: usize) -> usize {
        if k < NB {
            shape.e3_claim_index(h, k, which).expect("in range")
        } else {
            shape.req_claim_index(h, which).expect("in range")
        }
    }

    /// The REAL Den view: the true pairs plus the pad cells of the layer's pad column (the reference
    /// prover's wire), with `defect` planted.
    pub fn real_den_view<C: ChallengeField>(
        shape: &DenShape,
        seed: &[u8; 32],
        layer: u32,
        heads: [usize; DEN_HEADS],
        truth: &[[C; 2]],
        defect: DenDefect,
    ) -> DenView<C> {
        let pads = den_pads::<C>(seed, layer, shape);
        let mut pairs = Vec::with_capacity(truth.len());
        for (s, &h) in heads.iter().enumerate() {
            for k in 0..DEN_PAIRS_PER_HEAD {
                let t = truth[s * DEN_PAIRS_PER_HEAD + k];
                let mut hh = h;
                let mut kk = k;
                match defect {
                    DenDefect::HeadShared => hh = heads[0],
                    DenDefect::PadReuse if k == 1 => kk = 0,
                    _ => {}
                }
                let pad = |w: usize| if defect == DenDefect::ClearClaim { C::zero() } else { pads[pair_index(shape, hh, kk, w)] };
                pairs.push([t[0] + pad(0), t[1] + pad(1)]);
            }
        }
        DenView { pairs, db: None }
    }

    /// The REAL Den view of the full reference prover: `prove_db_layer_masked` runs the layer (the
    /// pads from the pad PRF at `seed`, the mask and the filler from the same seed), the verifier
    /// derives the claim list and the point, and the view holds the wire pairs of `heads` and the
    /// whole DB transcript that follows them (`S_H_db`, the rounds, the finals). `dd` plants a
    /// leak: a pad defect on the pads, or an unmasked mask, or a zero filler tail.
    pub fn real_db_den<C: ChallengeField>(
        shape: &DenShape,
        cols: &DenColumns,
        seed: &[u8; 32],
        layer: u32,
        heads: [usize; DEN_HEADS],
        q: u32,
        dd: DenDefect,
    ) -> (DenView<C>, DenTruth<C>) {
        use crate::den_stack::reference::{prove_db_layer_masked, weight_tables, Filler, MainOpen, MaskMode, ProveCfg};
        use crate::den_stack::{verify_db_layer_masked, zero_ext_factor};
        use crate::fasr_next::field::eq_eval;
        use zkml_verifier::db_commit::DenRegistry;
        let n = shape.n_den();
        let mut pads = den_pads::<C>(seed, layer, shape);
        let ix = |h: usize, k: usize, w: usize| pair_index(shape, h, k, w);
        match dd {
            DenDefect::ClearClaim => pads.iter_mut().for_each(|p| *p = C::zero()),
            DenDefect::PadReuse => {
                for &h in &heads {
                    for w in 0..2 {
                        pads[ix(h, 1, w)] = pads[ix(h, 0, w)];
                    }
                }
            }
            DenDefect::HeadShared => {
                for k in 0..DEN_PAIRS_PER_HEAD {
                    for w in 0..2 {
                        pads[ix(heads[1], k, w)] = pads[ix(heads[0], k, w)];
                    }
                }
            }
            _ => {}
        }
        let cfg = ProveCfg {
            mask: if matches!(dd, DenDefect::MaskOff | DenDefect::PreFix) { MaskMode::Planted } else { MaskMode::Random },
            filler: if matches!(dd, DenDefect::TailZero | DenDefect::PreFix) { Filler::Zero } else { Filler::Random },
            mask_seed: *seed,
            ..ProveCfg::default()
        };
        let reg = DenRegistry { base: 2 * shape.cells_per_slot() };
        let label = [b"p106-db-view".as_slice(), &q.to_le_bytes()].concat();
        let mk = || Blake3Chain::new(&label, 0, C::FIELD_ID, &[0x44; 32]);
        let pr = prove_db_layer_masked::<C, _>(shape, cols, cols, &pads, reg, &cfg, &mut mk());
        let open = MainOpen { main: &pr.main, expected: reg, slots: 3 };
        let out = verify_db_layer_masked(zkml_verifier::fasr_next::STMT_DEV_V6ZK, shape, &pr.proof, &open, &mut mk())
            .unwrap_or_else(|e| panic!("the reference proof must verify, planted defects included: {e:?}"));
        // pairs of the heads, and the true pairs at the claim points of the verified list
        let at = |idx: usize, col: DenCol| {
            let c = &out.claims[idx];
            cols.mle::<C>(col, &c.pt).expect("n_Den point")
        };
        let (mut pairs, mut truth) = (Vec::new(), Vec::new());
        for &h in &heads {
            for k in 0..DEN_PAIRS_PER_HEAD {
                let w = if k < NB { pr.proof.e3[h * shape.e3_blocks + k] } else { pr.proof.req[h] };
                pairs.push(w);
                truth.push([at(ix(h, k, 0), DenCol::U), at(ix(h, k, 1), DenCol::C)]);
            }
        }
        // the secret-knowing predictions: the pad of every claim is `wire - truth` (0 at a leaf)
        let nc = shape.n_claims();
        let pad_x: Vec<C> = (0..nc)
            .map(|x| {
                if x < DEN_TREES {
                    C::zero()
                } else {
                    let c = &out.claims[x];
                    let (col, _) = c.terms[0];
                    c.value - at(x, col)
                }
            })
            .collect();
        let wt = weight_tables(n, &out.claims, out.lam, [true; 3]);
        let cv = |col: DenCol| -> Vec<C> { cols.col(col).iter().map(|&v| C::from_base(B::from(v))).collect() };
        let ct = [cv(DenCol::U), cv(DenCol::Ul), cv(DenCol::C)];
        let mut plain_s0 = C::zero();
        for m in 0..(1usize << (n - 1)) {
            for k in 0..3 {
                plain_s0 += wt[k][2 * m] * ct[k][2 * m];
            }
        }
        let mut lp = C::one();
        for (x, p) in pad_x.iter().enumerate() {
            if x % 2 == 0 {
                plain_s0 += lp * *p;
            }
            lp *= out.lam;
        }
        let np = shape.pad_vars();
        let mut pad_sum = C::zero();
        for (x, p) in pad_x.iter().enumerate() {
            let bits: Vec<C> = (0..np).map(|k| if (x >> k) & 1 == 1 { C::one() } else { C::zero() }).collect();
            pad_sum += eq_eval(&bits, &out.rho[..np]).expect("np bits") * *p;
        }
        let known = DbKnown { eps: out.eps, plain_s0, pad_final_expect: zero_ext_factor(&out.rho[np..]) * pad_sum };
        let db = DbView {
            mask_sum: pr.proof.mask_sum[0],
            rounds: pr.proof.rounds.iter().map(|r| [r[0], r[1], r[2]]).collect(),
            finals: pr.proof.finals.clone(),
        };
        (DenView { pairs, db: Some(db) }, DenTruth { pairs: truth, db: Some(known) })
    }

    /// The simulator Den view: every wire value, `S_H_db`, every round value and every final
    /// uniform (the PRF at spaces `0x61` and `0x62`).
    pub fn sim_den_view<C: ChallengeField>(seed: &[u8; 32], q: u32) -> DenView<C> {
        let n = DEN_HEADS * DEN_PAIRS_PER_HEAD;
        let pairs = (0..n).map(|k| [prf_c::<C>(seed, 0x61, q * 64 + 2 * k as u32), prf_c::<C>(seed, 0x61, q * 64 + 2 * k as u32 + 1)]).collect();
        let u = |i: usize| prf_c::<C>(seed, 0x62, q * 128 + i as u32);
        let db = DbView {
            mask_sum: u(0),
            rounds: (0..SIM_DB_ROUNDS).map(|j| [u(1 + 3 * j), u(2 + 3 * j), u(3 + 3 * j)]).collect(),
            finals: (0..7).map(|i| u(1 + 3 * SIM_DB_ROUNDS + i)).collect(),
        };
        DenView { pairs, db: Some(db) }
    }

    /// The linear relation of a planted Den leak, evaluated by a distinguisher that knows the secret
    /// (`truth`). For [`DenDefect::None`] it is true when ANY planted relation holds.
    pub fn den_relation<C: ChallengeField>(truth: &DenTruth<C>, v: &DenView<C>, defect: DenDefect) -> bool {
        let pad = |i: usize, w: usize| v.pairs[i][w] - truth.pairs[i][w];
        let per = DEN_PAIRS_PER_HEAD;
        // the 9-equation leak: the 3 pad finals read the claim pads exactly (filler tail 0)
        let tail = || match (&truth.db, &v.db) {
            (Some(k), Some(d)) => d.finals.get(3..6).and_then(|f| crate::den_stack::pad_combine(f)) == Some(k.pad_final_expect),
            _ => false,
        };
        // the unmasked rounds: round 0 `s(0)` is `eps` times the plain value
        let plain = || match (&truth.db, &v.db) {
            (Some(k), Some(d)) => d.rounds.first().is_some_and(|r| r[0] == k.eps * k.plain_s0),
            _ => false,
        };
        match defect {
            DenDefect::None => DEN_PLANTED.iter().any(|&d| den_relation(truth, v, d)),
            DenDefect::ClearClaim => (0..v.pairs.len()).all(|i| pad(i, 0) == C::zero() && pad(i, 1) == C::zero()),
            DenDefect::PadReuse => pad(1, 0) == pad(0, 0) && pad(1, 1) == pad(0, 1),
            DenDefect::HeadShared => (0..per).all(|k| pad(k, 0) == pad(per + k, 0) && pad(k, 1) == pad(per + k, 1)),
            DenDefect::TailZero => tail(),
            DenDefect::MaskOff => plain(),
            DenDefect::PreFix => tail() && plain(),
        }
    }

    /// The Part 6, 10 view and the Den claim part of 1 head of 1 layer: what a `0xF6` transcript
    /// shows of them.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Z4View<C> {
        pub p: View<C>,
        pub den: DenView<C>,
    }

    /// The secret of the extended view: the split block values `v` and the Den columns.
    pub struct Z4Secret<'a, C> {
        pub v: &'a [C; NB],
        pub cols: &'a DenColumns,
    }

    /// The REAL extended view of view `q`: the reference prover of step 4 and the Den pads.
    #[allow(clippy::too_many_arguments)]
    pub fn real_z4_view<C: ChallengeField>(
        p: &Params<C>,
        h: &Head<'_>,
        shape: &DenShape,
        sec: &Z4Secret<'_, C>,
        seed: &[u8; 32],
        q: u32,
        defect: Defect,
        dd: DenDefect,
    ) -> (Z4View<C>, DenTruth<C>) {
        let heads = [h.head, (h.head + 1) % shape.heads];
        let (den, truth) = real_db_den(shape, sec.cols, seed, h.layer.layer, heads, q, dd);
        (Z4View { p: real_view(p, h, seed, sec.v, defect), den }, truth)
    }

    /// The simulator extended view of view `q`.
    pub fn sim_z4_view<C: ChallengeField>(seed: &[u8; 32], q: u32) -> Z4View<C> {
        Z4View { p: sim_view::<C>(seed, q), den: sim_den_view::<C>(seed, q) }
    }

    /// The functionals the extended test histograms: the 12 of Parts 6 and 10, every Den wire value,
    /// every Den wire value minus the secret's true value (the pad itself, what a distinguisher
    /// that knows the secret can compute), and the DB transcript: `S_H_db`, `s(0)` and `s(2)` of
    /// every round (`s(1)` follows from the chain) and the 4 masked finals `P_0~, P_1~, P_2~, h~`
    /// (the 3 clear column finals are the named open condition, see `DEN_CLAIM_VALUES_OPEN`).
    pub fn z4_functionals<C: ChallengeField>(p: &Params<C>, t: &Z4View<C>, truth: &[[C; 2]]) -> Vec<C> {
        let mut f = functionals(p, &t.p);
        for pair in &t.den.pairs {
            f.push(pair[0]);
            f.push(pair[1]);
        }
        for (pair, tr) in t.den.pairs.iter().zip(truth) {
            f.push(pair[0] - tr[0]);
            f.push(pair[1] - tr[1]);
        }
        let db = t.den.db.as_ref().expect("the extended view carries the DB transcript");
        f.push(db.mask_sum);
        for r in &db.rounds {
            f.push(r[0]);
            f.push(r[2]);
        }
        f.extend_from_slice(&db.finals[3..7]);
        f
    }

    /// Histogram of `n` real extended views (arm `arm`, planted defects).
    #[allow(clippy::too_many_arguments)]
    pub fn hist_real_z4<C: ChallengeField>(
        p: &Params<C>,
        h: &Head<'_>,
        shape: &DenShape,
        sec: &Z4Secret<'_, C>,
        master: &[u8; 32],
        arm: u8,
        defect: Defect,
        dd: DenDefect,
        n: usize,
    ) -> Hist {
        let mut hs = Hist::new();
        for q in 0..n as u32 {
            let (t, truth) = real_z4_view(p, h, shape, sec, &view_seed(master, arm, q), q, defect, dd);
            hs.add(&z4_functionals(p, &t, &truth.pairs));
        }
        hs
    }

    /// Histogram of `n` simulator extended views, read against the secret `sec` (the same
    /// functionals: a distinguisher computes `wire - truth` on any view).
    pub fn hist_sim_z4<C: ChallengeField>(
        p: &Params<C>,
        shape: &DenShape,
        sec: &Z4Secret<'_, C>,
        head: usize,
        master: &[u8; 32],
        n: usize,
    ) -> Hist {
        let mut hs = Hist::new();
        for q in 0..n as u32 {
            let heads = [head, (head + 1) % shape.heads];
            let truth = den_truth::<C>(shape, sec.cols, heads, q);
            hs.add(&z4_functionals(p, &sim_z4_view::<C>(master, q), &truth));
        }
        hs
    }

    /// Run the Den relation distinguisher for `dd` on `n` real views and `n` simulator views of the
    /// secret `sec`: the relation must hold on all real views and on none of the simulator views.
    #[allow(clippy::too_many_arguments)]
    pub fn den_distinguish<C: ChallengeField>(
        p: &Params<C>,
        h: &Head<'_>,
        shape: &DenShape,
        sec: &Z4Secret<'_, C>,
        master: &[u8; 32],
        dd: DenDefect,
        n: usize,
    ) -> Result<(), (usize, usize, usize)> {
        let (mut real, mut sim) = (0, 0);
        for q in 0..n as u32 {
            let (t, truth) = real_z4_view(p, h, shape, sec, &view_seed(master, 0, q), q, Defect::None, dd);
            real += den_relation(&truth, &t.den, dd) as usize;
            sim += den_relation(&truth, &sim_z4_view::<C>(master, q).den, dd) as usize;
        }
        if real == n && sim == 0 { Err((real, sim, n)) } else { Ok(()) }
    }
}
