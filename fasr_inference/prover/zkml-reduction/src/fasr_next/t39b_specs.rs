use std::collections::BTreeMap;

use crate::fasr_next::cast_exact::{CommitId, LayerStmt, Tree};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::ls_pair_masked::{
    CommittedColRef, DEN_TAGS_RECORD, DEN_UL_BITS_RECORD, DEN_UTOP_BITS_RECORD, DenG18Spec, MaskedGroupConsumerOut,
    MaskedLsPairSpec, PairRole, TableSideSpec, WitGroupSpec, WitLeafSink, WitTreePMode, WitTreeSpec, WitTreeValSource,
    YColSpec, YTabRhoExtra, den_g18_trees_record,
};
use crate::fasr_next::requant::pow2;
use crate::fasr_next::rld::{
    AtomReader, B1_ATOM_TAIL_ROUNDS, C6ConsumerSite, C6MaskedReceiver, CoordSlice, GATE_TAIL_ROUND, RLD18_CAST_ATOMS,
    RLD18_CAST_TAIL_ROUND, RLD18_CASTS, RLD18_REQ_TAIL_ROUNDS, RLD18_REQS, RLD23_CASTS, RLD23_TAIL_ROUND, RldAtomSpec,
    B1PowMaskedReceiver, RldBatchOut, RldBatchSpec, RldCastEntry, RldReqEntry, S4Recv, X7AtomRole, X7MaskedReceiver,
    rld_record_degs, s4_stage_receiver,
};
use crate::fasr_next::site::{Site, reject};
use crate::fasr_next::t39b_plan::{
    RP_G18_DEPTH, RP_G23_DEPTH, RP_G25A_DEPTH, RP_G25B_DEPTH, RP_GN3_DEPTH, RldConsumerSlots, T39bLayerPlan,
    T39bPlanConfig, T39bPlanEnds, RLD23_CAST_MLP_OUT, RLD23_CAST_N1_WIDE, RLD23_CAST_NORMED, RLD23_CAST_X2,
    RLD23_CAST_X3,
};
use crate::fasr_next::t39b_wire::RldKind;
use crate::skel::c2p_map::LayerMap;
use crate::skel::v4v::den_p10_c1b::{DenCol, DenRegistry, DenShape};
use zkml_verifier::fasr_next::{TYPE_BF16, TYPE_FP8, cast_kind};

type E = crate::goldilocks::Ext;
type C3 = crate::goldilocks::Goldilocks3;

/// The C2' main oracle of the layer (`ORACLE_LAYER_MAIN`).
const MAIN: u32 = crate::den_stack::ORACLE_LAYER_MAIN_ID;

/// Exact `0xF6`: the layer has no `T39bLayerWire` (plain `begin`, or the container without it).
pub const NAME_T39B_WIRE_MISSING: &str = "t39b exact 0xF6 layer has no T39bLayerWire (no clear path)";
/// A `T39bLayerWire` was handed to a layer at a byte other than exact `0xF6`.
pub const NAME_T39B_WIRE_UNEXPECTED: &str = "t39b layer wire outside exact 0xF6";
/// Exact `0xF6` T39b layer whose `LayerProof` still carries clear FT stacks, prologue or epilogue.
pub const NAME_T39B_FT_PRESENT: &str = "t39b exact 0xF6 layer proof carries FT stacks, prologue or epilogue";
/// Exact `0xF6` T39b layer with a non-empty `y_vals_zeta` list: the clear FT loop, their only
/// reader, does not run there, so a value in them would be an unread free field.
pub const NAME_T39B_YZETA_PRESENT: &str = "t39b exact 0xF6 layer proof carries y_vals_zeta values (unread)";

pub const NAME_T39B_CAST_RF_PRESENT: &str = "t39b exact 0xF6 layer proof carries cast body rounds or finals (unread)";
/// Exact `0xF6` T39b layer with a non-empty requant body finals list (the unit reads rounds only).
pub const NAME_T39B_REQ_FINALS_PRESENT: &str = "t39b exact 0xF6 layer proof carries requant finals (unread)";
/// A tree of the layer maps to no T39b pair group.
pub const NAME_T39B_TREE_UNMAPPED: &str = "t39b tree maps to no T39b pair group";
/// A spec whose layout is not pinned at this tree: refused, never guessed.
pub const NAME_T39B_SPEC_PENDING: &str = "t39b spec layout not pinned at this tree";
/// A C6 receiver names a site that its cast (kind, instance) does not feed.
pub const NAME_T39B_RECV_SITE: &str = "t39b C6 receiver site does not match its cast";
/// The RLD record needs a cast the layer statement does not have.
pub const NAME_T39B_CAST_MISSING: &str = "t39b layer statement lacks a cast of the RLD record";
/// Wire, plan or receiver of another layer.
pub const NAME_T39B_LAYER: &str = "t39b wire, plan or receiver is for another layer";
/// The receiver count of an RLD output differs from its record.
pub const NAME_T39B_RECV_COUNT: &str = "t39b RLD output has the wrong C6 receiver count";
/// A receiver mask group outside the consumer's `R-S` band.
pub const NAME_T39B_RECV_GROUP: &str = "t39b C6 receiver mask group outside its consumer band";
/// The plan slots cannot hold the record spec.
pub const NAME_T39B_SLOTS: &str = "t39b plan slots too small for the record spec";
/// A column the spec reads has no main-oracle home of its size.
pub const NAME_T39B_COL_HOME: &str = "t39b spec column has no main-oracle home of its size";
/// An RLD cast is not of the record form (plain `[w, L, H]` with 2 legs, or B1 at `mlp.h`).
pub const NAME_T39B_CAST_FORM: &str = "t39b RLD cast is not of the record plain or B1 form";
/// A consumer tag of the record is missing from its RP group.
pub const NAME_T39B_TAG_MISSING: &str = "t39b RLD consumer tag missing from its RP group";
/// The CP8/CP16 spec inputs (`beta`, points, sink) do not match the layer statement.
pub const NAME_T39B_CP_INPUT: &str = "t39b CP8/CP16 spec input does not match the layer statement";
/// The layer chain broke an `OrderGuard` rule (or A14) at the T39b layer finish.
pub const NAME_T39B_ORDER: &str = "t39b layer transcript order rule broken";
/// A T39b linear claim reads a slot cell twice, enters R-F/R-C, or mixes `O_l` and `O_end`.
pub const NAME_T39B_TIE: &str = "t39b layer claim slot reads do not form exact tie groups";
/// An X7 family member lacks its `L`/`H` (or B1 `POW`) receiver, or X7 is not masked.
pub const NAME_T39B_X7_RECV: &str = "t39b X7 receiver missing or X7 not masked";
/// The SinkG proof, its plan or its N3 Mode T source does not match the layer.
pub const NAME_T39B_SINKG: &str = "t39b SinkG proof, plan or Mode T source mismatch";
/// The RP `G_N3` handoff is off its record, read twice, or never read by Mode T `U_B`.
pub const NAME_T39B_GN3: &str = "t39b RP G_N3 handoff off its record or not read once by Mode T";

const NAMES: [&str; 21] = [
    NAME_T39B_WIRE_MISSING,
    NAME_T39B_WIRE_UNEXPECTED,
    NAME_T39B_FT_PRESENT,
    NAME_T39B_TREE_UNMAPPED,
    NAME_T39B_SPEC_PENDING,
    NAME_T39B_RECV_SITE,
    NAME_T39B_CAST_MISSING,
    NAME_T39B_LAYER,
    NAME_T39B_RECV_COUNT,
    NAME_T39B_RECV_GROUP,
    NAME_T39B_SLOTS,
    NAME_T39B_COL_HOME,
    NAME_T39B_CAST_FORM,
    NAME_T39B_TAG_MISSING,
    NAME_T39B_CP_INPUT,
    NAME_T39B_ORDER,
    NAME_T39B_TIE,
    NAME_T39B_X7_RECV,
    NAME_T39B_SINKG,
    NAME_T39B_GN3,
    crate::fasr_next::t39b_plan::NAME_T39B_SLOT_OVERLAP,
];

/// The fixed name a spec error string starts with ([`NAME_T39B_SPEC_PENDING`] if none).
pub fn name_of(why: &str) -> &'static str {
    NAMES.iter().copied().find(|n| why.starts_with(n)).unwrap_or(NAME_T39B_SPEC_PENDING)
}

thread_local! {
    static LAST_NAME: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Keep `name` as the last T39b refusal of this thread and log it.
pub fn note_refusal(name: &'static str) {
    LAST_NAME.with(|c| c.set(Some(name)));
    eprintln!("[T39B_REFUSE] {name}");
}

/// Refuse at `s` and keep `name` as the last T39b refusal of this thread.
pub fn refuse_named<T>(name: &'static str, s: Site) -> Option<T> {
    note_refusal(name);
    reject(s)
}

/// The last named T39b refusal on this thread.
pub fn last_refusal() -> Option<&'static str> {
    LAST_NAME.with(|c| c.get())
}

/// Forget the last named T39b refusal on this thread.
pub fn clear_refusal() {
    LAST_NAME.with(|c| c.set(None));
}

/// The T39b entry screen, before any transcript event: `Ok(true)` runs the T39b form, `Ok(false)`
/// the form of `version` unchanged. Exact `0xF6` needs a wire of this layer and a `LayerProof` with
/// no FT stack, prologue or epilogue; every other byte refuses a wire and is otherwise inert.
pub fn t39b_entry_screen(version: u8, layer: u16, ft_present: bool, wire_layer: Option<u16>) -> Result<bool, &'static str> {
    if !zkml_verifier::fasr_next::is_v6zk(version) {
        return match wire_layer {
            Some(_) => Err(NAME_T39B_WIRE_UNEXPECTED),
            None => Ok(false),
        };
    }
    match wire_layer {
        None => Err(NAME_T39B_WIRE_MISSING),
        Some(l) if l != layer => Err(NAME_T39B_LAYER),
        Some(_) if ft_present => Err(NAME_T39B_FT_PRESENT),
        Some(_) => Ok(true),
    }
}

/// The record plan of `layer` in a `layers`-layer model at statement byte `stmt`:
/// - `0xF6`: `record()` on layer `layers - 1` (`G_N3` depth 16, `1` SinkG, `rs_limit = 16_354`),
///   `layer_0_14()` on `0..layers - 1`;
/// - `0xF7` Step C: all layers `0..layers` use `G_N3` depth 20 (`170` trees), `2` SinkGs (`X3` + `X2`),
///   `rs_limit = 15_856` (`N3_V7_RS_FLOOR`), with `has_head_x_l15 = (layer + 1 == layers)`.
pub fn layer_plan_at_stmt_layers(stmt: u8, layer: u16, layers: usize) -> Result<T39bLayerPlan, String> {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let config = T39bPlanConfig::for_layer_at(stmt, usize::from(layer), layers);
        return T39bLayerPlan::plan_record(config, T39bPlanEnds::live_v7())
            .map_err(|e| format!("{}: {e:?}", e.name()));
    }
    let config = T39bPlanConfig::for_layer_at(stmt, usize::from(layer), layers);
    T39bLayerPlan::plan_record(config, T39bPlanEnds::record()).map_err(|e| format!("{}: {e:?}", e.name()))
}

/// The 16-layer record plan of `layer` at statement byte `stmt`.
pub fn layer_plan_at_stmt(stmt: u8, layer: u16) -> Result<T39bLayerPlan, String> {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        return layer_plan_at_stmt_layers(stmt, layer, 16);
    }
    layer_plan_at(layer)
}

/// The record plan of `layer` at exact `0xF6` (layer 15 runs `G_N3` and SinkG): the 1 plan of
/// prover and verifier, on the live ends (E-a'), with the full-slot owner census run.
pub fn layer_plan_at(layer: u16) -> Result<T39bLayerPlan, String> {
    let config = if layer == 15 { T39bPlanConfig::record() } else { T39bPlanConfig::layer_0_14() };
    T39bLayerPlan::plan_record(config, T39bPlanEnds::record()).map_err(|e| format!("{}: {e:?}", e.name()))
}

/// [`layer_plan_at_stmt`] of the statement's version and layer, refused by `NAME_T39B_LIVE_ENDS` when
/// `st.exp` is absent or the layer's own ExpLs or E3 + TabExp band leaves the band the plan reserves for it.
/// The ExpLs check takes the plan's port end, an upper bound on the live one: the live end
/// (`X7Placement::total_frames`) is refused past it at the X7 placement ([`port_full_x7_end_ok`]).
pub fn layer_plan(st: &LayerStmt) -> Result<T39bLayerPlan, String> {
    use crate::fasr_next::t39b_plan::NAME_T39B_LIVE_ENDS;
    let plan = layer_plan_at_stmt(st.version, st.layer)?;
    let ex = st.exp.as_ref().ok_or_else(|| format!("{NAME_T39B_LIVE_ENDS}: layer {} has no exp statement", st.layer))?;
    check_live_ends(&plan, ex, plan.ends.port_full_x7_rb_end)?;
    Ok(plan)
}

/// Refuses (`NAME_T39B_LIVE_ENDS`) a live port + FULL + X7 `R-B` end (`X7Placement::total_frames`)
/// past the T39b plan's port end of `layer`.
pub fn port_full_x7_end_ok(layer: u16, port_full_x7_rb_end: u64) -> Result<(), String> {
    layer_plan_at(layer)?.check_port_end(port_full_x7_rb_end).map_err(|e| e.to_string())
}

/// [`port_full_x7_end_ok`] at statement byte `stmt`: inert (`Ok`) unless the X7 placement is
/// live there (exact `0xF6`).
pub fn check_port_full_x7_end(stmt: u8, layer: u16, port_full_x7_rb_end: u64) -> Result<(), String> {
    if !crate::skel::x7_place::x7_place_live(stmt) {
        return Ok(());
    }
    port_full_x7_end_ok(layer, port_full_x7_rb_end)
}

/// `plan.check_live_ends` on the live port end, `ExpLsSlotPlan::build(ex, 32)` and
/// `tab_rb_frame_start(ex, 32) + lb`, after the ExpLs plan's own `validate_disjoint_full` on the
/// same port end (the prover's check, run by the verifier too).
pub fn check_live_ends(
    plan: &T39bLayerPlan,
    ex: &crate::fasr_next::exp::ExpLayer,
    port_full_x7_rb_end: u64,
) -> Result<(), String> {
    use crate::fasr_next::exp::d29::{e3_atom_home_q_checked, E3_RB_FRAME_BASE, HEADS_RECORD};
    use crate::fasr_next::exp::{tab_rb_frame_start, ExpLsSlotPlan};
    use crate::fasr_next::t39b_plan::{RbRange, RsRange, NAME_T39B_LIVE_ENDS};
    let ls = ExpLsSlotPlan::build(ex, HEADS_RECORD).ok_or_else(|| format!("{NAME_T39B_LIVE_ENDS}: no ExpLs plan"))?;
    let tab_end = tab_rb_frame_start(ex, HEADS_RECORD)
        .and_then(|t| t.checked_add(u64::from(ex.lb)))
        .ok_or_else(|| format!("{NAME_T39B_LIVE_ENDS}: no TabExp frames"))?;
    let nb = ex.blocks().len();
    let e3_rs_end = nb
        .checked_sub(1)
        .and_then(|b| e3_atom_home_q_checked(HEADS_RECORD, nb, HEADS_RECORD - 1, b, 5))
        .and_then(|q| q.checked_add(1))
        .ok_or_else(|| format!("{NAME_T39B_LIVE_ENDS}: no E3 atom band"))?;
    ls.validate_disjoint_full(port_full_x7_rb_end, E3_RB_FRAME_BASE, tab_end, e3_rs_end)
        .map_err(|e| format!("{NAME_T39B_LIVE_ENDS}: {e}"))?;
    plan.check_live_ends(
        port_full_x7_rb_end,
        RbRange { start: ls.rb_start, end: ls.rb_end },
        RsRange { start: ls.rs_start, end: ls.rs_end },
        tab_end,
    )
    .map_err(|e| e.to_string())
}

/// The public data of 1 cast that the specs read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastKey {
    pub kind: u8,
    pub instance: u16,
    pub wide_frac: u32,
    pub fam: u8,
}

/// The cast keys of `st`, in statement order.
pub fn cast_keys(st: &LayerStmt) -> Vec<CastKey> {
    st.casts
        .iter()
        .map(|c| CastKey { kind: c.p.kind, instance: c.p.instance, wide_frac: c.p.wide_frac, fam: c.fam() })
        .collect()
}

/// `s = 2^-wide_frac` of cast `k`: the scale every port claim of the cast carries (B6).
pub fn cast_scale<C: ChallengeField>(k: &CastKey) -> C {
    pow2::<C>(-i64::from(k.wide_frac))
}

/// The C6 site that cast `(kind, instance)` feeds in RLD consumer `rld`, if any.
pub fn c6_site_of(rld: RldKind, kind: u8, instance: u16) -> Option<C6ConsumerSite> {
    use C6ConsumerSite as S;
    let i = usize::from(instance);
    match (rld, kind) {
        (RldKind::Rld18, cast_kind::Q_ROPED) if i < RLD18_REQS => Some(S::QToQRope(i)),
        (RldKind::Rld18, cast_kind::K) if i < 8 => Some(S::KToKRope(i)),
        (RldKind::Rld18, cast_kind::V) if i < 8 => Some(S::VToWvDs(i)),
        (RldKind::Rld23, cast_kind::N1_WIDE) if i == 0 => Some(S::N1ToN1Norm),
        (RldKind::Rld23, cast_kind::NORMED) if i == 0 => Some(S::NormedToNormedJoinOrNorm),
        (RldKind::Rld23, cast_kind::X2) if i == 0 => Some(S::X2SplitToXBatch),
        (RldKind::Rld23, cast_kind::MLP_OUT) if i == 0 => Some(S::MlpOutToDownDs),
        (RldKind::Rld23, cast_kind::X3) if i == 0 => Some(S::X3SplitToX2Batch),
        (RldKind::Gate, cast_kind::GATE) if i == 0 => Some(S::GateToGateDs),
        (RldKind::B1, cast_kind::H) if i == 0 => Some(S::HToSwiglu),
        _ => None,
    }
}

/// The casts of RLD consumer `rld` in record atom order (`[w, L, H]` per cast).
pub fn rld_cast_order(rld: RldKind) -> Vec<(u8, u16)> {
    match rld {
        RldKind::Rld18 => (0..32u16)
            .map(|h| (cast_kind::Q_ROPED, h))
            .chain((0..8u16).map(|g| (cast_kind::K, g)))
            .chain((0..8u16).map(|g| (cast_kind::V, g)))
            .collect(),
        RldKind::Rld23 => {
            let mut v = [(0u8, 0u16); RLD23_CASTS];
            v[RLD23_CAST_N1_WIDE] = (cast_kind::N1_WIDE, 0);
            v[RLD23_CAST_NORMED] = (cast_kind::NORMED, 0);
            v[RLD23_CAST_X2] = (cast_kind::X2, 0);
            v[RLD23_CAST_MLP_OUT] = (cast_kind::MLP_OUT, 0);
            v[RLD23_CAST_X3] = (cast_kind::X3, 0);
            v.to_vec()
        }
        RldKind::Gate => vec![(cast_kind::GATE, 0)],
        RldKind::B1 => vec![(cast_kind::H, 0)],
    }
}

/// The C6 receivers an RLD output of `rld` must hold.
pub fn rld_c6_count(rld: RldKind) -> usize {
    match rld {
        RldKind::Rld18 => RLD18_CASTS + RLD18_REQS,
        _ => rld_cast_order(rld).len(),
    }
}

fn find_cast(casts: &[CastKey], kind: u8, instance: u16, layer: u32) -> Result<usize, String> {
    casts.iter().position(|c| c.kind == kind && c.instance == instance).ok_or_else(|| {
        format!("{NAME_T39B_CAST_MISSING}: kind {kind:#04x} instance {instance} layer {layer}")
    })
}

/// The consumer slots of `rld` in `plan`.
pub fn rld_slots(plan: &T39bLayerPlan, rld: RldKind) -> RldConsumerSlots {
    match rld {
        RldKind::Rld18 => plan.rld18,
        RldKind::Rld23 => plan.rld23,
        RldKind::Gate => plan.gate,
        RldKind::B1 => plan.b1,
    }
}

/// The record atom count of RLD consumer `rld`.
pub fn rld_atom_count(rld: RldKind) -> usize {
    match rld {
        RldKind::Rld18 => crate::fasr_next::rld::RLD18_ATOMS,
        RldKind::B1 => crate::fasr_next::rld::B1_ATOMS,
        _ => 3 * rld_cast_order(rld).len(),
    }
}

fn check_rld_slots(slots: RldConsumerSlots, rld: RldKind) -> Result<Vec<usize>, String> {
    let degs = rld_record_degs(rld);
    let need = rld_atom_count(rld) as u32;
    if slots.atom_rs.len() < need || slots.rb.len() < degs.len() as u64 {
        return Err(format!(
            "{NAME_T39B_SLOTS}: {rld:?} needs {need} R-S and {} R-B, has {} and {}",
            degs.len(),
            slots.atom_rs.len(),
            slots.rb.len()
        ));
    }
    Ok(degs)
}

/// The `[w, L, H]` atoms of every cast of `rld` in record order, cast `c` at `R-S` group `q0 + 3c + k`.
fn cast_atoms(casts: &[CastKey], layer: u32, rld: RldKind, q0: u32, tail_round: usize) -> Result<Vec<RldAtomSpec>, String> {
    let order = rld_cast_order(rld);
    let mut atoms = Vec::with_capacity(order.len() * 3);
    for (c, &(kind, instance)) in order.iter().enumerate() {
        let idx = find_cast(casts, kind, instance, layer)?;
        let site = c6_site_of(rld, kind, instance)
            .ok_or_else(|| format!("{NAME_T39B_RECV_SITE}: {rld:?} kind {kind:#04x} instance {instance}"))?;
        let family = casts[idx].fam;
        let q = q0 + 3 * c as u32;
        let readers = [
            AtomReader::C6Upstream { site, cast_idx: idx },
            AtomReader::X7Receiver { family, cast_idx: idx, role: X7AtomRole::CastL },
            AtomReader::X7Receiver { family, cast_idx: idx, role: X7AtomRole::CastH },
        ];
        for (k, reader) in readers.into_iter().enumerate() {
            atoms.push(RldAtomSpec { tail_round, rs_group: q + k as u32, reader });
        }
    }
    Ok(atoms)
}

/// [`rld_spec`] on cast keys: the record RLD23 and GATE specs, atom `3c + k` of cast `c` reading
/// `R-S` group `atom_rs.start + 3c + k` (`k` = `w`, `L`, `H`). RLD18 and B1 read main-oracle
/// columns and are built by [`rld_spec`] only.
pub fn rld_spec_for(
    casts: &[CastKey],
    layer: u32,
    log_n: u32,
    slots: RldConsumerSlots,
    rld: RldKind,
) -> Result<RldBatchSpec, String> {
    let tail_round = match rld {
        RldKind::Rld23 => RLD23_TAIL_ROUND,
        RldKind::Gate => GATE_TAIL_ROUND,
        RldKind::Rld18 | RldKind::B1 => {
            return Err(format!("{NAME_T39B_COL_HOME}: {rld:?} reads main-oracle columns: build it with rld_spec layer {layer}"));
        }
    };
    let degs = check_rld_slots(slots, rld)?;
    let atoms = cast_atoms(casts, layer, rld, slots.atom_rs.start, tail_round)?;
    Ok(RldBatchSpec { kind: rld, layer, log_n, rb_start: slots.rb.start, degs, atoms })
}

/// The main-oracle offset of slot `slot` of `id`, which must hold `2^log_size` cells.
pub fn main_col(map: &LayerMap, id: CommitId, slot: usize, log_size: usize) -> Result<u64, String> {
    match map.main.find(id, slot) {
        Some(s) if s.log_size as usize == log_size => Ok(s.offset),
        s => Err(format!("{NAME_T39B_COL_HOME}: {id:?} slot {slot} of 2^{log_size}, found {:?}", s.map(|s| s.log_size))),
    }
}

/// The end of the data columns of a layer main: the Den region is aligned after it.
pub fn main_data_end(map: &LayerMap) -> u64 {
    map.main.slots.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(0)
}

/// The Den shape and registry of `st` in its main at exact `0xF6` (the prover fill uses the same).
pub fn den_layout(st: &LayerStmt, map: &LayerMap, log_n: u32) -> Result<(DenShape, DenRegistry), String> {
    let ex = st.exp.as_ref().ok_or_else(|| format!("{NAME_T39B_COL_HOME}: layer {} has no exp statement", st.layer))?;
    let log_s = u32::try_from(ex.log_s).map_err(|_| format!("{NAME_T39B_COL_HOME}: Den log_s {}", ex.log_s))?;
    let shape = DenShape::new(log_s, st.reqs.len(), ex.depth + 1).map_err(|e| format!("{NAME_T39B_COL_HOME}: Den shape {e:?}"))?;
    let reg = crate::skel::v4v::den_p10_c1b::den_registry_for_layer(log_n, main_data_end(map), &shape)
        .map_err(|e| format!("{NAME_T39B_COL_HOME}: {e}"))?;
    Ok((shape, reg))
}

/// The record RLD18 spec: 48 casts `[w, L, H]` (tail 17), then per requant head `h` the atoms
/// `[sg, mlo, mhi]` (its `Req(h)` slots 0..3 at the full point), `z` (to `av_mm(h)`), and the Den
/// columns `u`, `c` at `rho[col_vars..] || bits(h)`.
fn rld18_spec(st: &LayerStmt, plan: &T39bLayerPlan) -> Result<RldBatchSpec, String> {
    let (map, log_n, _) = crate::skel::full::c2p_main(st);
    let layer = u32::from(st.layer);
    let slots = plan.rld18;
    let degs = check_rld_slots(slots, RldKind::Rld18)?;
    if st.reqs.len() != RLD18_REQS {
        return Err(format!("{NAME_T39B_CAST_MISSING}: {} requant heads, record {RLD18_REQS} layer {layer}", st.reqs.len()));
    }
    let mut atoms = cast_atoms(&cast_keys(st), layer, RldKind::Rld18, slots.atom_rs.start, RLD18_CAST_TAIL_ROUND)?;
    let (shape, reg) = den_layout(st, &map, log_n)?;
    let hb = shape.hb() as usize;
    for (h, r) in st.reqs.iter().enumerate() {
        let (n, skip) = (r.n(), r.col_vars());
        let req = |s: usize| -> Result<AtomReader, String> {
            Ok(AtomReader::CommittedColumn {
                oracle: MAIN,
                offset: main_col(&map, CommitId::Req(h), s, n)?,
                log_size: n as u32,
                coords: CoordSlice::Full,
            })
        };
        let fixed_bits: Vec<bool> = (0..hb).map(|b| (h >> b) & 1 == 1).collect();
        let den = |c: DenCol| AtomReader::CommittedColumn {
            oracle: MAIN,
            offset: reg.offset(&shape, c) as u64,
            log_size: shape.n_den() as u32,
            coords: CoordSlice::HighPlusFixedBits { skip, fixed_bits: fixed_bits.clone() },
        };
        let z = AtomReader::ReqWoZToAvMm { head: h, num_frac: i64::from(r.p.num_frac), out_frac: i64::from(r.p.out_frac) };
        let readers = [req(0)?, req(1)?, req(2)?, z, den(DenCol::U), den(DenCol::C)];
        let q0 = slots.atom_rs.start + (RLD18_CAST_ATOMS + 6 * h) as u32;
        for (k, reader) in readers.into_iter().enumerate() {
            atoms.push(RldAtomSpec { tail_round: RLD18_REQ_TAIL_ROUNDS[k], rs_group: q0 + k as u32, reader });
        }
    }
    Ok(RldBatchSpec { kind: RldKind::Rld18, layer, log_n, rb_start: slots.rb.start, degs, atoms })
}

/// The record B1 spec at `mlp.h`: `[OH, w, L, H, sig, v, t, l0, l1, l2, ph, pl]`, `OH` the last
/// slot of its cast stack at the full point, the block and limb columns at `rho[n_c..]`.
fn b1_spec(st: &LayerStmt, plan: &T39bLayerPlan) -> Result<RldBatchSpec, String> {
    let (map, log_n, _) = crate::skel::full::c2p_main(st);
    let layer = u32::from(st.layer);
    let slots = plan.b1;
    let degs = check_rld_slots(slots, RldKind::B1)?;
    let casts = cast_keys(st);
    let i = find_cast(&casts, cast_kind::H, 0, layer)?;
    let inst = &st.casts[i];
    let (Some(_), Some(nb)) = (inst.b1, inst.n_b()) else {
        return Err(format!("{NAME_T39B_CAST_FORM}: mlp.h cast {i} is not in form B1 layer {layer}"));
    };
    let (n, fam) = (inst.n(), casts[i].fam);
    let hi = CoordSlice::HighSuffix { skip: n - nb };
    let col = |id: CommitId, k: usize| -> Result<AtomReader, String> {
        Ok(AtomReader::CommittedColumn { oracle: MAIN, offset: main_col(&map, id, k, nb)?, log_size: nb as u32, coords: hi.clone() })
    };
    let oh = main_col(&map, CommitId::CastStack(i), inst.stack_slots(st.rt) - 1, n)?;
    let t = AtomReader::B1PowCommittedAndX7 {
        oracle: MAIN,
        offset: main_col(&map, CommitId::B1Blk(i), 2, nb)?,
        log_size: nb as u32,
        coords: hi.clone(),
        family: fam,
        cast_idx: i,
    };
    let readers = [
        AtomReader::CommittedColumn { oracle: MAIN, offset: oh, log_size: n as u32, coords: CoordSlice::Full },
        AtomReader::C6Upstream { site: C6ConsumerSite::HToSwiglu, cast_idx: i },
        AtomReader::X7Receiver { family: fam, cast_idx: i, role: X7AtomRole::CastL },
        AtomReader::X7Receiver { family: fam, cast_idx: i, role: X7AtomRole::CastH },
        col(CommitId::B1Blk(i), 0)?,
        col(CommitId::B1Blk(i), 1)?,
        t,
        col(CommitId::B1Lmb(i), 0)?,
        col(CommitId::B1Lmb(i), 1)?,
        col(CommitId::B1Lmb(i), 2)?,
        col(CommitId::B1Blk(i), 3)?,
        col(CommitId::B1Blk(i), 4)?,
    ];
    let atoms = readers
        .into_iter()
        .enumerate()
        .map(|(k, reader)| RldAtomSpec { tail_round: B1_ATOM_TAIL_ROUNDS[k], rs_group: slots.atom_rs.start + k as u32, reader })
        .collect();
    Ok(RldBatchSpec { kind: RldKind::B1, layer, log_n, rb_start: slots.rb.start, degs, atoms })
}

/// The record spec of RLD consumer `kind` of `st` (`log_n` of the layer main commitment).
pub fn rld_spec(st: &LayerStmt, plan: &T39bLayerPlan, kind: RldKind) -> Result<RldBatchSpec, String> {
    match kind {
        RldKind::Rld18 => rld18_spec(st, plan),
        RldKind::B1 => b1_spec(st, plan),
        RldKind::Rld23 | RldKind::Gate => {
            let (_, log_n, _) = crate::skel::full::c2p_main(st);
            rld_spec_for(&cast_keys(st), u32::from(st.layer), log_n, rld_slots(plan, kind), kind)
        }
    }
}

/// Consumer tag of the top-limb tree of leg `leg` of the cast at position `c` of its RLD.
pub const fn rp_cast_tag(c: usize, leg: usize) -> usize {
    2 * c + leg
}

/// Consumer tag of `a_hi` (`which` 0) or `b_hi` (1) of requant head `h` in `G18`.
pub const fn rp_req_tag(h: usize, which: usize) -> usize {
    2 * RLD18_CASTS + 2 * h + which
}

/// The RLD `phi` entries of `kind`, bound to its RP group `group`: cast `c` at atom `3c` (B1: at 1)
/// with the limb counts of its 2 legs, RLD18 head `h` at `144 + 6h`. Each weight is the group's own.
pub fn rld_entries<C: ChallengeField>(
    st: &LayerStmt,
    kind: RldKind,
    group: &MaskedGroupConsumerOut<C>,
) -> Result<(Vec<RldCastEntry<C>>, Vec<RldReqEntry<C>>), String> {
    let layer = u32::from(st.layer);
    let w: BTreeMap<usize, C> = group.consumer_weights.iter().copied().collect();
    let get = |t: usize| w.get(&t).copied().ok_or_else(|| format!("{NAME_T39B_TAG_MISSING}: {kind:?} tag {t} layer {layer}"));
    let casts = cast_keys(st);
    let mut ce = Vec::new();
    for (c, &(k, ins)) in rld_cast_order(kind).iter().enumerate() {
        let i = find_cast(&casts, k, ins, layer)?;
        let legs = st.casts[i].legs(st.rt);
        if legs.len() != 2 {
            return Err(format!("{NAME_T39B_CAST_FORM}: {kind:?} cast {i} has {} legs layer {layer}", legs.len()));
        }
        let atom_base = if kind == RldKind::B1 { 1 } else { 3 * c };
        let tags = [rp_cast_tag(c, 0), rp_cast_tag(c, 1)];
        ce.push(RldCastEntry { atom_base, k_limbs: [legs[0].len(), legs[1].len()], consumer_tags: tags, top_weights: [get(tags[0])?, get(tags[1])?] });
    }
    let mut re = Vec::new();
    if kind == RldKind::Rld18 {
        for h in 0..st.reqs.len() {
            let tags = [rp_req_tag(h, 0), rp_req_tag(h, 1)];
            re.push(RldReqEntry { atom_base: RLD18_CAST_ATOMS + 6 * h, consumer_tags: tags, top_weights: [get(tags[0])?, get(tags[1])?] });
        }
    }
    Ok((ce, re))
}

/// [`c6_receivers`] on cast keys: each receiver of the record, its site fed by its cast, its mask
/// group inside `atom_rs`; cast receivers get `w_hat` and `kappa` times `s` of their cast (B6). The
/// RLD18 `ReqWoZToAvMm` receivers keep the `2^(num_frac - out_frac)` scale the RLD verifier gave.
pub fn c6_receivers_for(
    casts: &[CastKey],
    layer: u32,
    rld: RldKind,
    atom_rs: crate::fasr_next::t39b_plan::RsRange,
    recvs: &[S4Recv],
) -> Result<Vec<S4Recv>, String> {
    if recvs.len() != rld_c6_count(rld) {
        return Err(format!("{NAME_T39B_RECV_COUNT}: {rld:?} has {}, record {}", recvs.len(), rld_c6_count(rld)));
    }
    let mut out = Vec::with_capacity(recvs.len());
    for r in recvs {
        if r.layer != layer {
            return Err(format!("{NAME_T39B_LAYER}: receiver layer {} in layer {layer}", r.layer));
        }
        if r.mask_rs_group < atom_rs.start || r.mask_rs_group >= atom_rs.end {
            return Err(format!("{NAME_T39B_RECV_GROUP}: {:?} q {}", r.site, r.mask_rs_group));
        }
        match r.site {
            C6ConsumerSite::ReqWoZToAvMm(h) if rld == RldKind::Rld18 && h < RLD18_REQS && r.cast_idx == h => {
                out.push(r.clone());
            }
            site => {
                let k = casts
                    .get(r.cast_idx)
                    .ok_or_else(|| format!("{NAME_T39B_RECV_SITE}: {site:?} cast {} of {}", r.cast_idx, casts.len()))?;
                if c6_site_of(rld, k.kind, k.instance) != Some(site) {
                    return Err(format!("{NAME_T39B_RECV_SITE}: {site:?} from kind {:#04x} instance {}", k.kind, k.instance));
                }
                let s: E = cast_scale(k);
                out.push(C6MaskedReceiver { w_hat: r.w_hat * s, kappa: r.kappa * s, ..r.clone() });
            }
        }
    }
    Ok(out)
}

/// The `av_mm(h)` consumer reads `2^-num_frac` of the RLD18 `z` receiver, on `w_hat` and `kappa`: the
/// scale `req(h)` puts on its numerator claim (the receiver itself, [`T39bLayerState::req_claim`]).
/// Every other receiver passes unchanged.
pub fn req_consumer_scaled(st: &LayerStmt, v: Vec<S4Recv>) -> Result<Vec<S4Recv>, String> {
    v.into_iter()
        .map(|r| match r.site {
            C6ConsumerSite::ReqWoZToAvMm(h) => {
                let ri = st.reqs.get(h).ok_or_else(|| {
                    format!("{NAME_T39B_RECV_SITE}: {:?} of {} requant heads layer {}", r.site, st.reqs.len(), st.layer)
                })?;
                let s = pow2::<E>(-i64::from(ri.p.num_frac));
                Ok(C6MaskedReceiver { w_hat: r.w_hat * s, kappa: r.kappa * s, ..r })
            }
            _ => Ok(r),
        })
        .collect()
}

/// The C6 receivers of an RLD output, scaled for their consumers (B6: `w_hat` and `kappa` times `s`;
/// the `av_mm` reads by [`req_consumer_scaled`]).
pub fn c6_receivers(
    st: &LayerStmt,
    plan: &T39bLayerPlan,
    kind: RldKind,
    out: &RldBatchOut<E>,
) -> Result<Vec<C6MaskedReceiver<E>>, String> {
    req_consumer_scaled(st, c6_receivers_for(&cast_keys(st), u32::from(st.layer), kind, rld_slots(plan, kind).atom_rs, &out.c6_receivers)?)
}

/// Stage every receiver of [`c6_receivers_for`] on the S4 stage; returns the count staged.
pub fn stage_c6_receivers_for(
    casts: &[CastKey],
    layer: u32,
    rld: RldKind,
    atom_rs: crate::fasr_next::t39b_plan::RsRange,
    recvs: &[S4Recv],
) -> Result<usize, String> {
    let v = c6_receivers_for(casts, layer, rld, atom_rs, recvs)?;
    let n = v.len();
    for r in v {
        s4_stage_receiver(r).map_err(|e| e.to_string())?;
    }
    Ok(n)
}

/// Table side of a pair (group index of every table tree).
pub const T39B_TABLE_GROUP: usize = usize::MAX;

/// [`tree_group`] on cast keys.
pub fn tree_group_for(casts: &[CastKey], layer: u32, t: Tree) -> Result<(PairRole, usize), String> {
    let code_role = |fam: u8| match fam {
        TYPE_FP8 => Ok(PairRole::CodePair8),
        TYPE_BF16 => Ok(PairRole::CodePair16),
        f => Err(format!("{NAME_T39B_TREE_UNMAPPED}: code family {f:#04x} layer {layer}")),
    };
    match t {
        Tree::CodeWit { inst, .. } => {
            let k = casts.get(inst).ok_or_else(|| format!("{NAME_T39B_TREE_UNMAPPED}: {t:?} layer {layer}"))?;
            Ok((code_role(k.fam)?, 0))
        }
        Tree::YTab { ty, .. } => Ok((code_role(ty)?, T39B_TABLE_GROUP)),
        Tree::RangeTab { .. } => Ok((PairRole::RangePair, T39B_TABLE_GROUP)),
        Tree::RangeWit { inst, .. } => {
            let k = casts.get(inst).ok_or_else(|| format!("{NAME_T39B_TREE_UNMAPPED}: {t:?} layer {layer}"))?;
            let g = [RldKind::Rld18, RldKind::Rld23, RldKind::Gate, RldKind::B1]
                .iter()
                .position(|&r| rld_cast_order(r).contains(&(k.kind, k.instance)))
                .ok_or_else(|| format!("{NAME_T39B_TREE_UNMAPPED}: {t:?} kind {:#04x} layer {layer}", k.kind))?;
            Ok((PairRole::RangePair, g))
        }
        Tree::ReqWit { .. } | Tree::B1Limb { .. } => Ok((PairRole::RangePair, RP_GROUP_G18)),
        Tree::ExpWit { .. } | Tree::ExpTab { .. } => Err(format!("{NAME_T39B_TREE_UNMAPPED}: {t:?} layer {layer}")),
    }
}

/// The 1 pair group of tree `t`: `(role, group)`, `group` = [`T39B_TABLE_GROUP`] for a table tree.
pub fn tree_group(st: &LayerStmt, t: Tree) -> Result<(PairRole, usize), String> {
    tree_group_for(&cast_keys(st), u32::from(st.layer), t)
}

/// RP group indices in wire order.
pub const RP_GROUP_G18: usize = 0;
pub const RP_GROUP_G23: usize = 1;
pub const RP_GROUP_G25A: usize = 2;
pub const RP_GROUP_G25B: usize = 3;
pub const RP_GROUP_GN3: usize = 4;

/// The RP group that feeds RLD consumer `rld`.
pub fn rp_group_of(rld: RldKind) -> usize {
    match rld {
        RldKind::Rld18 => RP_GROUP_G18,
        RldKind::Rld23 => RP_GROUP_G23,
        RldKind::Gate => RP_GROUP_G25A,
        RldKind::B1 => RP_GROUP_G25B,
    }
}

/// One RP witness group being filled: aligned trees of `2^unit` cells, slot by slot.
struct RpGroup<C> {
    depth: usize,
    unit: usize,
    next: usize,
    sink: WitLeafSink,
    trees: Vec<WitTreeSpec<C>>,
    widths: Vec<u32>,
}

impl<C: ChallengeField> RpGroup<C> {
    fn new(depth: usize, unit: usize) -> Result<Self, String> {
        if unit == 0 || unit > depth {
            return Err(format!("{NAME_T39B_SLOTS}: tree unit 2^{unit} in a group of depth {depth}"));
        }
        Ok(RpGroup { depth, unit, next: 0, sink: WitLeafSink::Consumer, trees: Vec::new(), widths: Vec::new() })
    }
    fn room(&self, slots: usize) -> Result<(), String> {
        if self.next + slots > 1usize << (self.depth - self.unit) {
            return Err(format!("{NAME_T39B_SLOTS}: group of depth {} holds {} trees of 2^{}", self.depth, 1usize << (self.depth - self.unit), self.unit));
        }
        Ok(())
    }
    fn put(&mut self, mu: C, gam: C, width: u32, val_source: WitTreeValSource<C>) -> Result<(), String> {
        self.room(1)?;
        self.trees.push(WitTreeSpec {
            sub_depth: self.unit,
            sub_offset: self.next << self.unit,
            q_const: gam - mu * C::from(u64::from(width)),
            p_mode: WitTreePMode::UnitOne,
            val_source,
        });
        self.widths.push(width);
        self.next += 1;
        Ok(())
    }
    fn spec(self) -> WitGroupSpec<C> {
        WitGroupSpec { total_depth: self.depth, sink: self.sink, trees: self.trees }
    }
}

fn main_ref<C>(offset: u64, n: usize, scale: C) -> CommittedColRef<C> {
    CommittedColRef { oracle: MAIN, offset, log_size: n as u32, scale }
}

/// The limb trees of cast `i` at position `c` of its RLD: per leg the committed limbs (own column),
/// then the top limb as consumer tree [`rp_cast_tag`]`(c, leg)` with value
/// `2^(-rt(k-1)) (leg - sum_j 2^(rt j) l_j)`: the consumer adds the leg part, `K` the limb part.
fn put_cast<C: ChallengeField>(
    g: &mut RpGroup<C>,
    st: &LayerStmt,
    map: &LayerMap,
    i: usize,
    c: usize,
    mu: C,
    gam: C,
) -> Result<(), String> {
    let inst = &st.casts[i];
    if inst.sat() {
        return Err(format!("{NAME_T39B_CAST_FORM}: cast {i} is saturable layer {}", st.layer));
    }
    let n = inst.n();
    if n != g.unit {
        return Err(format!("{NAME_T39B_SLOTS}: cast {i} has {n} variables, group unit {}", g.unit));
    }
    let rt = i64::from(st.rt);
    let mut s = usize::from(inst.committed_w());
    for (leg, ws) in inst.legs(st.rt).iter().enumerate() {
        let k = ws.len();
        let top = pow2::<C>(-rt * (k as i64 - 1));
        let mut off = Vec::with_capacity(k - 1);
        for (j, &w) in ws[..k - 1].iter().enumerate() {
            let o = main_col(map, CommitId::CastStack(i), s + j, n)?;
            g.put(mu, gam, w, WitTreeValSource::CommittedCols(vec![main_ref(o, n, C::one())]))?;
            off.push(main_ref(o, n, -(top * pow2::<C>(rt * j as i64))));
        }
        g.put(mu, gam, ws[k - 1], WitTreeValSource::Consumer { consumer_tag: rp_cast_tag(c, leg), committed_offset: off })?;
        s += k - 1;
    }
    Ok(())
}

/// The 6 leg trees of requant head `h`: `m_lo`, `m_hi`, `a_lo`, `b_lo` on their `Req(h)` slots, the
/// high legs `a_hi`, `b_hi` as consumer trees [`rp_req_tag`] with `-2^-rt` times their low limb.
fn put_req<C: ChallengeField>(g: &mut RpGroup<C>, st: &LayerStmt, map: &LayerMap, h: usize, mu: C, gam: C) -> Result<(), String> {
    let n = st.reqs[h].n();
    if n != g.unit {
        return Err(format!("{NAME_T39B_SLOTS}: requant head {h} has {n} variables, group unit {}", g.unit));
    }
    let ws = st.req_widths(h);
    let slot = |s: usize| main_col(map, CommitId::Req(h), s, n);
    let cols = |s: usize| -> Result<WitTreeValSource<C>, String> { Ok(WitTreeValSource::CommittedCols(vec![main_ref(slot(s)?, n, C::one())])) };
    let low = -pow2::<C>(-i64::from(st.rt));
    let high = |which: usize, s: usize| -> Result<WitTreeValSource<C>, String> {
        Ok(WitTreeValSource::Consumer { consumer_tag: rp_req_tag(h, which), committed_offset: vec![main_ref(slot(s)?, n, low)] })
    };
    g.put(mu, gam, ws[0], cols(1)?)?;
    g.put(mu, gam, ws[1], cols(2)?)?;
    g.put(mu, gam, ws[2], cols(3)?)?;
    g.put(mu, gam, ws[3], high(0, 3)?)?;
    g.put(mu, gam, ws[4], cols(4)?)?;
    g.put(mu, gam, ws[5], high(1, 4)?)
}

/// The 3 Den trees in the next 2 slots of `G18` (`[ul | utop]`, `[c | pad]`, record tags).
fn put_den<C: ChallengeField>(g: &mut RpGroup<C>, st: &LayerStmt, map: &LayerMap, log_n: u32, mu: C, gam: C) -> Result<(), String> {
    let (shape, reg) = den_layout(st, map, log_n)?;
    let n_den = shape.n_den();
    if n_den + 1 != g.unit {
        return Err(format!("{NAME_T39B_SLOTS}: Den columns of 2^{n_den} in trees of 2^{}", g.unit));
    }
    g.room(2)?;
    let spec = DenG18Spec {
        n_den,
        slot_ul_utop: g.next,
        slot_c_pad: g.next + 1,
        oracle: MAIN,
        u_offset: reg.offset(&shape, DenCol::U) as u64,
        ul_offset: reg.offset(&shape, DenCol::Ul) as u64,
        c_offset: reg.offset(&shape, DenCol::C) as u64,
        ul_bits: DEN_UL_BITS_RECORD,
        utop_bits: DEN_UTOP_BITS_RECORD,
    };
    let trees = den_g18_trees_record(&spec, g.depth, gam, mu).map_err(|e| format!("{NAME_T39B_SLOTS}: Den trees {e}"))?;
    g.trees.extend(trees);
    g.widths.extend(DEN_TAGS_RECORD);
    g.next += 2;
    Ok(())
}

/// The 3 B1 limb trees `l0, l1, l2` of `mlp.h` cast `i` (`B1Lmb(i)` slots, `n_b` variables).
fn put_b1_limbs<C: ChallengeField>(g: &mut RpGroup<C>, st: &LayerStmt, map: &LayerMap, i: usize, mu: C, gam: C) -> Result<(), String> {
    let nb = st.casts[i].n_b().ok_or_else(|| format!("{NAME_T39B_CAST_FORM}: mlp.h cast {i} is not in form B1"))?;
    if nb != g.unit {
        return Err(format!("{NAME_T39B_SLOTS}: B1 limbs of 2^{nb} in trees of 2^{}", g.unit));
    }
    for (k, &w) in crate::fasr_next::b1::LIMB_W.iter().enumerate() {
        let o = main_col(map, CommitId::B1Lmb(i), k, nb)?;
        g.put(mu, gam, w, WitTreeValSource::CommittedCols(vec![main_ref(o, nb, C::one())]))?;
    }
    Ok(())
}

/// The RP spec (`RangePair`, table depth `rt + 1`): `G18` = the 48 RLD18 casts, the 32 requant
/// heads, the Den trees, the B1 limbs; `G23` = the 5 RLD23 casts; `G25A` = GATE; `G25B` = `mlp.h`;
/// `G_N3` = the 15 Mode T limb trees on layer 15 (consumer tags `0..15`). Every group is a consumer
/// group; the table widths are every tree width and `rt`.
pub fn rp_spec<C: ChallengeField>(st: &LayerStmt, plan: &T39bLayerPlan, mu: C, gam: C) -> Result<MaskedLsPairSpec<C>, String> {
    let (map, log_n, _) = crate::skel::full::c2p_main(st);
    let layer = u32::from(st.layer);
    let casts = cast_keys(st);
    let idx = |kind: u8, ins: u16| find_cast(&casts, kind, ins, layer);
    let unit = |kind: u8| -> Result<usize, String> { Ok(st.casts[idx(kind, 0)?].n()) };
    let mut groups = Vec::with_capacity(5);
    let mut g18 = RpGroup::new(RP_G18_DEPTH, unit(cast_kind::Q_ROPED)?)?;
    for (c, &(k, ins)) in rld_cast_order(RldKind::Rld18).iter().enumerate() {
        put_cast(&mut g18, st, &map, idx(k, ins)?, c, mu, gam)?;
    }
    if st.reqs.len() != RLD18_REQS {
        return Err(format!("{NAME_T39B_CAST_MISSING}: {} requant heads, record {RLD18_REQS} layer {layer}", st.reqs.len()));
    }
    for h in 0..st.reqs.len() {
        put_req(&mut g18, st, &map, h, mu, gam)?;
    }
    if plan.config.has_den {
        put_den(&mut g18, st, &map, log_n, mu, gam)?;
    }
    let hi = idx(cast_kind::H, 0)?;
    put_b1_limbs(&mut g18, st, &map, hi, mu, gam)?;
    groups.push(g18);
    for (rld, depth) in [(RldKind::Rld23, RP_G23_DEPTH), (RldKind::Gate, RP_G25A_DEPTH), (RldKind::B1, RP_G25B_DEPTH)] {
        let order = rld_cast_order(rld);
        let mut g = RpGroup::new(depth, unit(order[0].0)?)?;
        for (c, &(k, ins)) in order.iter().enumerate() {
            put_cast(&mut g, st, &map, idx(k, ins)?, c, mu, gam)?;
        }
        groups.push(g);
    }
    if plan.config.has_g_n3 {
        let ns_u32 = crate::fasr_next::n3_iface::N3_RANGE_NS;
        let ns = ns_u32 as usize;
        if zkml_verifier::fasr_next::is_v7zk(st.version) {
            use crate::fasr_next::n3_iface::N3LayerSite;
            let mut g = RpGroup::new(plan.config.g_n3_depth, ns)?;
            g.sink = WitLeafSink::Column;
            let data_end = map.main.cells;
            // Site 0 (X3) occupies trees 0..85; Site 1 (X2) occupies trees 85..170 when sink_g_count >= 2.
            let sites: &[N3LayerSite] = if plan.config.sink_g_count >= 2 {
                &N3LayerSite::ALL
            } else {
                &[N3LayerSite::X3]
            };
            for &site in sites {
                for (&col_idx, &w) in crate::fasr_next::n3_iface::N3_RANGE_COL_IDX_V2
                    .iter()
                    .zip(crate::fasr_next::n3_iface::N3_RANGE_WIDTHS_V2.iter())
                {
                    let off = crate::fasr_next::n3_iface::n3_main_col_offset_for_site(
                        st.version,
                        site,
                        log_n,
                        data_end,
                        ns_u32,
                        col_idx as u64,
                    )?;
                    g.put(mu, gam, w, WitTreeValSource::CommittedCols(vec![main_ref(off, ns, C::one())]))?;
                }
            }
            groups.push(g);
        } else {
            let mut g = RpGroup::new(RP_GN3_DEPTH, ns)?;
            for (t, &w) in crate::fasr_next::n3_iface::N3_RANGE_WIDTHS_PROD.iter().enumerate() {
                g.put(mu, gam, w, WitTreeValSource::Consumer { consumer_tag: t, committed_offset: Vec::new() })?;
            }
            groups.push(g);
        }
    }
    let mut widths: Vec<u32> = groups.iter().flat_map(|g| g.widths.iter().copied()).chain([st.rt]).collect();
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths.dedup();
    let rt = st.rt as usize;
    let mr_offset = main_col(&map, CommitId::Mr, 0, rt + 1)?;
    Ok(MaskedLsPairSpec {
        role: PairRole::RangePair,
        layer,
        log_n,
        wit_groups: groups.into_iter().map(RpGroup::spec).collect(),
        table: TableSideSpec::RangeTab { rt: st.rt, widths, gamma_r: gam, mu, mr_oracle: MAIN, mr_offset },
    })
}

/// The code-tree numerator points of 1 layer at exact `0xF6` or `0xF7`.
#[derive(Clone, Debug, Default)]
pub struct CpPoints<C> {
    /// Per cast `i`: its C6 point `rho_i` (the cast DS point of the RLD that reads it).
    pub rho: Vec<Vec<C>>,
    /// Per cast `i`: the point `r_out_i` of its incoming claim.
    pub r_out: Vec<Vec<C>>,
    /// N3 sink `X3` (`0xF6` L15; `0xF7` all layers): `(beta_rho_x3, rho_n3_x3)` in cast-LSB order.
    pub sink: Option<(C, Vec<C>)>,
    /// N3 sink `X2` (`0xF7` all layers; `None` at `0xF6`): `(beta_rho_x2, rho_n3_x2)` in cast-LSB order.
    pub sink_x2: Option<(C, Vec<C>)>,
}

/// The code trees of family `ty` in CP order with their `sub_offset`: depth descending, then
/// `code_stack(n)` order, packed from 0 (each offset is a multiple of its tree size).
pub fn cp_tree_order(st: &LayerStmt, ty: u8, total_depth: usize) -> Result<Vec<(usize, usize)>, String> {
    let fam = st.family(ty);
    let mut depths: Vec<usize> = fam.iter().map(|&i| st.casts[i].n()).collect();
    depths.sort_unstable_by(|a, b| b.cmp(a));
    depths.dedup();
    let mut out = Vec::with_capacity(fam.len());
    let mut off = 0usize;
    for n in depths {
        for i in st.code_stack(n).into_iter().filter(|&i| st.casts[i].fam() == ty) {
            out.push((i, off));
            off += 1usize << n;
        }
    }
    if out.len() != fam.len() {
        return Err(format!("{NAME_T39B_TREE_UNMAPPED}: family {ty:#04x} has {} casts, {} code trees layer {}", fam.len(), out.len(), st.layer));
    }
    if off > 1usize << total_depth {
        return Err(format!("{NAME_T39B_SLOTS}: family {ty:#04x} code trees fill {off} of 2^{total_depth} layer {}", st.layer));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn cp_spec<C: ChallengeField>(
    st: &LayerStmt,
    map: &LayerMap,
    log_n: u32,
    (role, ty, wit_depth, tab_depth): (PairRole, u8, usize, usize),
    beta: &[C],
    gam_ls: C,
    pts: &CpPoints<C>,
    x2: Option<usize>,
    x3: Option<usize>,
) -> Result<MaskedLsPairSpec<C>, String> {
    use crate::fasr_next::cast_exact::{
        C2P_CAST_Y, N3_Y_RHO_OFFSET, N3_Y_RHO_X2_OFFSET_V7, N3_Y_RHO_X3_OFFSET_V7,
    };
    use crate::fasr_next::n3_iface::N3LayerSite;
    let layer = u32::from(st.layer);
    let bad = |why: String| format!("{NAME_T39B_CP_INPUT}: {role:?} {why} layer {layer}");
    if crate::fasr_next::cast_table::code_bits_of(ty) != tab_depth {
        return Err(bad(format!("family {ty:#04x} table depth {tab_depth}")));
    }
    let mut trees = Vec::new();
    for (i, off) in cp_tree_order(st, ty, wit_depth)? {
        let n = st.casts[i].n();
        let (rho, r_out) = (&pts.rho[i], &pts.r_out[i]);
        if rho.len() != n || r_out.len() != n {
            return Err(bad(format!("cast {i} points of {} and {} coordinates, n {n}", rho.len(), r_out.len())));
        }
        let mut pw = vec![(beta[2 * i], rho.clone()), (beta[2 * i + 1], r_out.clone())];
        if let (Some(x), Some((b_rho, rho_n3))) = (x2, &pts.sink_x2) {
            if x == i {
                if rho_n3.len() != n {
                    return Err(bad(format!("rho_n3_x2 of {} coordinates, X2 n {n}", rho_n3.len())));
                }
                pw.push((*b_rho, rho_n3.clone()));
            }
        }
        if let (Some(x), Some((b_rho, rho_n3))) = (x3, &pts.sink) {
            if x == i {
                if rho_n3.len() != n {
                    return Err(bad(format!("rho_n3 of {} coordinates, X3 n {n}", rho_n3.len())));
                }
                pw.push((*b_rho, rho_n3.clone()));
            }
        }
        let slot = st.code_stack(n).iter().position(|&j| j == i).ok_or_else(|| bad(format!("cast {i} not in its code stack")))?;
        let col = main_col(map, CommitId::Code(n), slot, n)?;
        trees.push(WitTreeSpec {
            sub_depth: n,
            sub_offset: off,
            q_const: gam_ls,
            p_mode: WitTreePMode::PointWeighted(pw),
            val_source: WitTreeValSource::CommittedCols(vec![main_ref(col, n, C::one())]),
        });
    }
    let k = C::DEGREE;
    let layout = st.c2p_layout(C2P_CAST_Y, k);
    let mut y_cols = Vec::new();
    for (j, &i) in st.family(ty).iter().enumerate() {
        for pf in 0..2 {
            for c in 0..k {
                let s = (2 * j + pf) * k + c;
                let y = layout
                    .iter()
                    .find(|x| x.id == CommitId::Y(ty) && x.slot == s)
                    .ok_or_else(|| bad(format!("Y slot {s} of family {ty:#04x} has no home")))?;
                if y.log_size as usize != tab_depth {
                    return Err(bad(format!("Y slot {s} of 2^{}", y.log_size)));
                }
                y_cols.push(YColSpec { oracle: crate::fasr_next::c2p::pcs::ORACLE_CAST_Y, offset: y.offset, beta: beta[2 * i + pf] * C::basis(c) });
            }
        }
    }
    let is_v7 = zkml_verifier::fasr_next::is_v7zk(st.version);
    let y_rho_extra = match (role, is_v7, &pts.sink_x2, &pts.sink) {
        (PairRole::CodePair16, true, Some((b_x2, _)), Some((b_x3, _))) => {
            let off_x2 = st
                .c2p_y_rho_offset_site(k, N3LayerSite::X2)
                .ok_or_else(|| bad("no Y_rho_X2 home".into()))?;
            let off_x3 = st
                .c2p_y_rho_offset_site(k, N3LayerSite::X3)
                .ok_or_else(|| bad("no Y_rho_X3 home".into()))?;
            if off_x2 != N3_Y_RHO_X2_OFFSET_V7 || off_x3 != N3_Y_RHO_X3_OFFSET_V7 {
                return Err(bad(format!("v7 Y_rho offsets ({off_x2}, {off_x3})")));
            }
            vec![
                YTabRhoExtra { beta_rho: *b_x2, base_offset: off_x2 },
                YTabRhoExtra { beta_rho: *b_x3, base_offset: off_x3 },
            ]
        }
        (PairRole::CodePair16, false, None, Some((b_rho, _))) => {
            let base_offset = st.c2p_y_rho_offset(k).ok_or_else(|| bad("no Y_rho home".into()))?;
            if base_offset != N3_Y_RHO_OFFSET {
                return Err(bad(format!("Y_rho at {base_offset}")));
            }
            vec![YTabRhoExtra { beta_rho: *b_rho, base_offset }]
        }
        (_, _, None, None) | (PairRole::CodePair8, _, _, _) => Vec::new(),
        _ => return Err(bad("mismatched sink/sink_x2 for CP16".into())),
    };
    Ok(MaskedLsPairSpec {
        role,
        layer,
        log_n,
        wit_groups: vec![WitGroupSpec { total_depth: wit_depth, sink: WitLeafSink::Column, trees }],
        table: TableSideSpec::YTab { depth: tab_depth, gamma_ls: gam_ls, y_cols, y_rho_extra },
    })
}

/// The CP8 and CP16 specs: 1 column group of depth 26 each (`CodePair8` the fp8 casts on a table
/// of depth 8, `CodePair16` the bf16 casts on depth 16), trees in [`cp_tree_order`]. Tree `i`
/// reads its `Code(n)` column with `q = gam_ls` and numerator `beta[2i] eq(rho_i) + beta[2i+1]
/// eq(r_out_i)`, plus `beta_rho eq(rho_n3)` on `X3` (and on `X2` at `0xF7`). The `Y(ty)` table
/// columns follow `c2p_layout` (family member `j`, pushforward `pf`, coordinate `c` at slot
/// `(2j + pf) 3 + c`, weight `beta[2i + pf] basis(c)`); CP16 adds `y_rho_extra` at active sinks.
pub fn cp_specs<C: ChallengeField>(
    st: &LayerStmt,
    plan: &T39bLayerPlan,
    beta: &[C],
    gam_ls: C,
    pts: &CpPoints<C>,
) -> Result<[MaskedLsPairSpec<C>; 2], String> {
    use crate::fasr_next::t39b_plan::{CP8_TABLE_DEPTH, CP8_WIT_DEPTH, CP16_TABLE_DEPTH, CP16_WIT_DEPTH};
    let nc = st.casts.len();
    let bad = |why: String| format!("{NAME_T39B_CP_INPUT}: {why} layer {}", st.layer);
    if C::DEGREE != 3 {
        return Err(bad(format!("challenge degree {}", C::DEGREE)));
    }
    if beta.len() < 2 * nc || pts.rho.len() != nc || pts.r_out.len() != nc {
        return Err(bad(format!("{} betas, {} rho, {} r_out for {nc} casts", beta.len(), pts.rho.len(), pts.r_out.len())));
    }
    if let Some(i) = st.casts.iter().position(|c| c.fam() != TYPE_FP8 && c.fam() != TYPE_BF16) {
        return Err(bad(format!("cast {i} family {:#04x}", st.casts[i].fam())));
    }
    let sink = crate::fasr_next::cast_exact::n3_sink_live(st);
    let is_v7 = zkml_verifier::fasr_next::is_v7zk(st.version);
    if sink != pts.sink.is_some()
        || (sink && is_v7) != pts.sink_x2.is_some()
        || (sink && !plan.config.has_g_n3)
    {
        return Err(bad(format!(
            "sink live {sink}, sink point {}, sink_x2 {}, plan G_N3 {}",
            pts.sink.is_some(),
            pts.sink_x2.is_some(),
            plan.config.has_g_n3
        )));
    }
    let x3 = match sink {
        true => {
            let x = st.x3_cast_index().ok_or_else(|| bad("N3 sink without an X3 cast".into()))?;
            if st.casts[x].fam() != TYPE_BF16 {
                return Err(bad(format!("X3 cast {x} is not bf16")));
            }
            Some(x)
        }
        false => None,
    };
    let x2 = match sink && is_v7 {
        true => {
            let x = st.x2_cast_index().ok_or_else(|| bad("0xF7 N3 sink without an X2 cast".into()))?;
            if st.casts[x].fam() != TYPE_BF16 {
                return Err(bad(format!("X2 cast {x} is not bf16")));
            }
            if Some(x) == x3 {
                return Err(bad("X2 and X3 cast indices collide".into()));
            }
            Some(x)
        }
        false => None,
    };
    let (map, log_n, _) = crate::skel::full::c2p_main(st);
    let cp8 = (PairRole::CodePair8, TYPE_FP8, CP8_WIT_DEPTH, CP8_TABLE_DEPTH);
    let cp16 = (PairRole::CodePair16, TYPE_BF16, CP16_WIT_DEPTH, CP16_TABLE_DEPTH);
    Ok([
        cp_spec(st, &map, log_n, cp8, beta, gam_ls, pts, None, None)?,
        cp_spec(st, &map, log_n, cp16, beta, gam_ls, pts, x2, x3)?,
    ])
}

/// A named T39b verify refusal: the fixed name and its detail.
pub type T39bRefusal = (&'static str, String);

fn spec_err(why: String) -> T39bRefusal {
    (name_of(&why), why)
}

fn rld_err(kind: RldKind, layer: u16, e: crate::fasr_next::rld::RldRefusal) -> T39bRefusal {
    (e.name(), format!("{kind:?} layer {layer}: {e}"))
}

fn to_e<C: ChallengeField>(c: C) -> Result<E, T39bRefusal> {
    <E as ChallengeField>::from_coords(&c.coords())
        .ok_or_else(|| (crate::fasr_next::rld::NAME_T39B_RLD_MASK_TERM, format!("receiver value of degree {}", C::DEGREE)))
}

/// A receiver of the verified RLD in the S4 stage field.
pub fn recv_to_e<C: ChallengeField>(r: &C6MaskedReceiver<C>) -> Result<S4Recv, T39bRefusal> {
    Ok(C6MaskedReceiver {
        layer: r.layer,
        site: r.site,
        cast_idx: r.cast_idx,
        point: r.point.iter().map(|&x| to_e(x)).collect::<Result<_, _>>()?,
        w_hat: to_e(r.w_hat)?,
        kappa: to_e(r.kappa)?,
        mask_rs_group: r.mask_rs_group,
    })
}

/// The RLD consumer of cast `(kind, instance)`, if any.
pub fn rld_of_cast(kind: u8, instance: u16) -> Option<RldKind> {
    [RldKind::Rld18, RldKind::Rld23, RldKind::Gate, RldKind::B1]
        .into_iter()
        .find(|&r| rld_cast_order(r).contains(&(kind, instance)))
}

/// F-1 tail coordinates `[sg, mlo, mhi]` of a `wo` unit of `n` rounds: `sg` at `n - 2`, the
/// magnitudes at `n - 1` (`[16, 17, 17]` at record, the RLD18 req tails).
pub fn wo_tail_coords(n: usize) -> Option<[usize; crate::fasr_next::t39b_wire::WO_HEAD_FINALS]> {
    (n >= 2).then(|| [n - 2, n - 1, n - 1])
}

/// The deferred `wo` unit of requant head `h`: its F-1 statement and its FULL read, closed in `finish`.
#[derive(Clone, Debug)]
pub struct WoDeferred<C> {
    pub spec: crate::fasr_next::rld::WoHeadSpec<C>,
    pub read: crate::skel::v4v::msc_ds::p13_receivers::full_units::Read<C>,
    pub y: C,
    pub w: C,
}

/// The verified T39b part of 1 layer at exact `0xF6` or `0xF7`, kept by `LayerV` from the prologue to `finish`.
#[derive(Clone, Debug)]
pub struct T39bLayerState<C> {
    pub plan: T39bLayerPlan,
    /// The RP consumer handoffs in group order (`G18`, `G23`, `G25A`, `G25B`, plus `G_N3` at `0xF6`).
    pub rp_groups: Vec<MaskedGroupConsumerOut<C>>,
    /// One-shot verified `(offset, width)` list of `G_N3` in `WitLeafSink::Column` mode (`0xF7` Mode T v2).
    pub gn3_col_verified: Option<Vec<(u64, u32)>>,
    /// The verified RLD outputs by kind byte.
    pub rld: BTreeMap<u8, RldBatchOut<C>>,
    /// The deferred `wo` units by head.
    pub wo: BTreeMap<usize, WoDeferred<C>>,
    /// Every C2' linear claim of the verified T39b parts (for the layer's 1 staged Den bundle).
    pub claims: Vec<crate::fasr_next::msc::LinClaim<C>>,
    /// C6 receivers this layer put on the S4 stage.
    pub staged: usize,
}

impl<C: ChallengeField> T39bLayerState<C> {
    /// Verify RLD consumer `kind` on its RP group, keep its claims and stage its C6 receivers
    /// (cast receivers scaled by `s`, B6). `b1_lam` holds the 11 B1 lambdas for `kind` = B1.
    pub fn verify_rld<F: crate::fasr_next::fs::FsChain>(
        &mut self,
        st: &LayerStmt,
        kind: RldKind,
        proof: &crate::fasr_next::t39b_wire::RldBatchProof<C>,
        b1_lam: Option<&[C; crate::fasr_next::b1::N_TERMS]>,
        ch: &mut F,
    ) -> Result<&RldBatchOut<C>, T39bRefusal> {
        use crate::fasr_next::rld::{NAME_T39B_RLD_KIND, RldBoundPhi, verify_rld_batch_bound};
        if self.rld.contains_key(&kind.to_u8()) {
            return Err((NAME_T39B_RLD_KIND, format!("{kind:?} verified twice in layer {}", st.layer)));
        }
        let spec = rld_spec(st, &self.plan, kind).map_err(spec_err)?;
        let g = self
            .rp_groups
            .get(rp_group_of(kind))
            .ok_or_else(|| (NAME_T39B_SLOTS, format!("RP has no group for {kind:?} layer {}", st.layer)))?;
        let (ce, re) = rld_entries(st, kind, g).map_err(spec_err)?;
        let phi = match kind {
            RldKind::Rld18 => RldBoundPhi::Rld18 { rt: st.rt, casts: &ce, reqs: &re },
            RldKind::Rld23 | RldKind::Gate => RldBoundPhi::Casts { rt: st.rt, casts: &ce },
            RldKind::B1 => {
                let lam = b1_lam.ok_or_else(|| (NAME_T39B_RLD_KIND, format!("B1 without its lambdas layer {}", st.layer)))?;
                let i = find_cast(&cast_keys(st), cast_kind::H, 0, u32::from(st.layer)).map_err(spec_err)?;
                let (Some(bf), Some(n_h)) = (st.casts[i].b1, st.casts[i].n_b()) else {
                    return Err((NAME_T39B_CAST_FORM, format!("mlp.h cast {i} is not in form B1")));
                };
                // CC-70: the T39b B1 unit is the floor form of exact 0xF6 at the class constants.
                if (bf.f, bf.f_lo) != (zkml_verifier::frac_table_v6::FRAC_H_OP, zkml_verifier::frac_table_v6::FRAC_H_LO) {
                    return Err((zkml_verifier::ew_guard::NAME_H_OP_CLASS, format!("layer {}: B1 (f, f_lo) = ({}, {})", st.layer, bf.f, bf.f_lo)));
                }
                let extra_public_claim = crate::fasr_next::b1::claim_floor(lam);
                RldBoundPhi::B1 { rt: st.rt, n_h, lam, cast: &ce[0], b1_atom_base: 0, extra_public_claim, floor: true }
            }
        };
        let out = verify_rld_batch_bound(&spec, g, phi, proof, ch).map_err(|e| rld_err(kind, st.layer, e))?;
        let recvs = out.c6_receivers.iter().map(recv_to_e).collect::<Result<Vec<_>, _>>()?;
        let layer = u32::from(st.layer);
        let scaled = c6_receivers_for(&cast_keys(st), layer, kind, rld_slots(&self.plan, kind).atom_rs, &recvs)
            .and_then(|v| req_consumer_scaled(st, v))
            .map_err(spec_err)?;
        for r in scaled {
            s4_stage_receiver(r).map_err(|e| rld_err(kind, st.layer, e))?;
            self.staged += 1;
        }
        self.claims.push(out.sigma_claim.clone());
        self.claims.extend(out.column_claims.iter().cloned());
        Ok(self.rld.entry(kind.to_u8()).or_insert(out))
    }

    /// The C6 claim of cast `i` from its verified RLD: the point and `s w_hat` (B6).
    pub fn cast_claim(&self, st: &LayerStmt, i: usize) -> Result<(Vec<C>, [C; 3]), T39bRefusal> {
        let c = st.casts.get(i).ok_or_else(|| (NAME_T39B_CAST_MISSING, format!("cast {i} layer {}", st.layer)))?;
        let kind = rld_of_cast(c.p.kind, c.p.instance)
            .ok_or_else(|| (NAME_T39B_TREE_UNMAPPED, format!("cast {i} kind {:#04x} has no RLD", c.p.kind)))?;
        let out = self
            .rld
            .get(&kind.to_u8())
            .ok_or_else(|| (NAME_T39B_CAST_MISSING, format!("{kind:?} of cast {i} not verified layer {}", st.layer)))?;
        let r = out
            .c6_receivers
            .iter()
            .find(|r| r.cast_idx == i && !matches!(r.site, C6ConsumerSite::ReqWoZToAvMm(_)))
            .ok_or_else(|| (NAME_T39B_RECV_COUNT, format!("{kind:?} has no receiver of cast {i}")))?;
        let hat = |role: X7AtomRole| {
            out.x7_receivers.iter().find(|x| x.cast_idx == i && x.role == role).map_or(C::zero(), |x| x.hat)
        };
        let s = pow2::<C>(-i64::from(c.p.wide_frac));
        Ok((r.point.clone(), [r.w_hat * s, hat(X7AtomRole::CastL), hat(X7AtomRole::CastH)]))
    }

    /// The RLD18 `z -> av_mm(h)` receiver of requant head `h`: its point and value (the RLD verifier
    /// gave it the `2^(num_frac - out_frac)` scale).
    pub fn req_claim(&self, h: usize) -> Result<(Vec<C>, C), T39bRefusal> {
        let r = self
            .rld
            .get(&RldKind::Rld18.to_u8())
            .and_then(|o| o.c6_receivers.iter().find(|r| r.site == C6ConsumerSite::ReqWoZToAvMm(h)))
            .ok_or_else(|| (NAME_T39B_RECV_COUNT, format!("RLD18 has no z receiver of head {h}")))?;
        Ok((r.point.clone(), r.w_hat))
    }

    /// Keep the masked FULL `wo` unit of head `h` for F-1 (`req` reads no `SC_FINALS` at `0xF6`).
    /// `w` is the receiver weight `eps 2^out_frac` of its incoming `y` at `r_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn defer_wo(
        &mut self,
        st: &LayerStmt,
        h: usize,
        read: crate::skel::v4v::msc_ds::p13_receivers::full_units::Read<C>,
        tau: Vec<C>,
        r_out: Vec<C>,
        nu: C,
        eps_req: C,
        y: C,
        w: C,
    ) -> Result<(), T39bRefusal> {
        let spec = self.wo_head_spec(st, h, (read.point.clone(), read.eps, read.v), tau, r_out, (nu, eps_req))?;
        if self.wo.insert(h, WoDeferred { spec, read, y, w }).is_some() {
            let why = format!("head {h} deferred twice");
            return Err(rld_err(RldKind::Rld18, st.layer, crate::fasr_next::rld::RldRefusal::WoShape(why)));
        }
        Ok(())
    }

    /// The F-1 statement of requant head `h`: `(rho_wo, eps_full, v_wo)` from its FULL read, the
    /// requant points and `(nu, eps_req)`; columns and `R-S` groups from the layer map and plan.
    pub fn wo_head_spec(
        &self,
        st: &LayerStmt,
        h: usize,
        (rho_wo, eps_full, v_wo): (Vec<C>, C, C),
        tau: Vec<C>,
        r_out: Vec<C>,
        (nu, eps_req): (C, C),
    ) -> Result<crate::fasr_next::rld::WoHeadSpec<C>, T39bRefusal> {
        use crate::fasr_next::rld::{RldRefusal, WoHeadSpec};
        let wo_err = |why: String| rld_err(RldKind::Rld18, st.layer, RldRefusal::WoShape(why));
        let (map, _, _) = crate::skel::full::c2p_main(st);
        let r = st.reqs.get(h).ok_or_else(|| wo_err(format!("no requant head {h}")))?;
        let n = r.n();
        let wo = self.plan.wo_finals.ok_or_else(|| wo_err("no F-1 slots in the plan".into()))?;
        let rs_groups = wo.head_groups(h).ok_or_else(|| wo_err(format!("no F-1 groups for head {h}")))?;
        let tail_coords = wo_tail_coords(n).ok_or_else(|| wo_err(format!("head {h} has {n} rounds")))?;
        let col = |s: usize| main_col(&map, CommitId::Req(h), s, n).map_err(spec_err);
        Ok(WoHeadSpec {
            head: h,
            oracle: MAIN,
            col_offsets: [col(0)?, col(1)?, col(2)?],
            rs_groups,
            tail_coords,
            rho_wo,
            tau,
            r_out,
            nu,
            eps_req,
            eps_full,
            v_wo,
            rt: st.rt,
            num_frac: i64::from(r.p.num_frac),
            out_frac: i64::from(r.p.out_frac),
        })
    }

    /// E4: F-1 over every deferred `wo` head in head order, then each FULL close with its `sigma`.
    pub fn close_wo<F: crate::fasr_next::fs::FsChain>(
        &mut self,
        st: &LayerStmt,
        proof: &crate::fasr_next::t39b_wire::WoRaisedFinalsProof<C>,
        ch: &mut F,
    ) -> Result<(), T39bRefusal> {
        use crate::fasr_next::rld::{RldRefusal, verify_wo_raised_finals};
        use crate::skel::v4v::msc_ds::p13_receivers::full_units;
        let n_heads = self.plan.wo_finals.map_or(0, |w| w.n_heads);
        if self.wo.len() != n_heads || self.wo.keys().copied().ne(0..n_heads) {
            let why = format!("{} deferred wo heads, plan {n_heads}", self.wo.len());
            return Err(rld_err(RldKind::Rld18, st.layer, RldRefusal::WoShape(why)));
        }
        let (_, log_n, _) = crate::skel::full::c2p_main(st);
        let specs: Vec<_> = self.wo.values().map(|d| d.spec.clone()).collect();
        let out = verify_wo_raised_finals(u32::from(st.layer), log_n, &specs, proof, ch).map_err(|e| (e.name(), format!("F-1 layer {}: {e}", st.layer)))?;
        for (d, sigma) in std::mem::take(&mut self.wo).into_values().zip(out.sigma_values) {
            full_units::close_unit_sigma(d.read, sigma, d.y, &d.spec.r_out, d.w)
                .map_err(|f| (crate::fasr_next::rld::NAME_T39B_WO_SHAPE, format!("F-1 close head {}: {}", d.spec.head, f.why)))?;
        }
        self.claims.extend(out.column_claims);
        Ok(())
    }

    /// E2-E5 at the epilogue FT position: CP8 then CP16 ([`cp_specs`]), F-1 with each `wo` close,
    /// then the SinkG proof(s) on the layer chain (`a_g`, `kappa_g`, lambdas come from the verified
    /// Mode T record, never from the wire): single `X3` on `0xF6` L15, dual `X3` + `X2` on `0xF7`.
    pub fn verify_epilogue<F: crate::fasr_next::fs::FsChain>(
        &mut self,
        st: &LayerStmt,
        w: &crate::fasr_next::t39b_wire::T39bLayerWire<C>,
        beta: &[C],
        gam_ls: C,
        pts: &CpPoints<C>,
        ch: &mut F,
    ) -> Result<(), T39bRefusal> {
        self.verify_cp(st, w, beta, gam_ls, pts, ch)?;
        self.close_wo(st, &w.wo, ch)?;
        let layer = u32::from(st.layer);
        if zkml_verifier::fasr_next::is_v7zk(st.version) {
            use crate::fasr_next::n3_iface::N3LayerSite;
            self.verify_sink_g_site(layer, N3LayerSite::X3, w.sink_g.as_ref(), ch)?;
            self.verify_sink_g_site(layer, N3LayerSite::X2, w.sink_g_x2.as_ref(), ch)
        } else {
            if w.sink_g_x2.is_some() {
                return Err((
                    NAME_T39B_SINKG,
                    format!("unexpected SinkG X2 proof outside 0xF7 layer {layer}"),
                ));
            }
            self.verify_sink_g(layer, w.sink_g.as_ref(), ch)
        }
    }

    /// E2, E3: CP8 then CP16 on their [`cp_specs`], keeping their claims.
    pub fn verify_cp<F: crate::fasr_next::fs::FsChain>(
        &mut self,
        st: &LayerStmt,
        w: &crate::fasr_next::t39b_wire::T39bLayerWire<C>,
        beta: &[C],
        gam_ls: C,
        pts: &CpPoints<C>,
        ch: &mut F,
    ) -> Result<(), T39bRefusal> {
        use crate::fasr_next::ls_pair_masked::verify_masked_ls_pair;
        let [cp8, cp16] = cp_specs(st, &self.plan, beta, gam_ls, pts).map_err(spec_err)?;
        for (spec, slots, proof) in [(&cp8, &self.plan.cp8, &w.cp8), (&cp16, &self.plan.cp16, &w.cp16)] {
            let out = verify_masked_ls_pair(spec, slots, proof, &mut *ch)
                .map_err(|e| (e.name(), format!("{:?} layer {}: {e}", spec.role, st.layer)))?;
            self.claims.extend(out.claims);
        }
        Ok(())
    }

    /// E5: stage and verify one site's `SinkG` proof (`X3` or `X2`) via `n3_oend_c1b`'s site-keyed API.
    pub fn verify_sink_g_site<F: crate::fasr_next::fs::FsChain>(
        &mut self,
        layer: u32,
        site: crate::fasr_next::n3_iface::N3LayerSite,
        proof: Option<&crate::fasr_next::t39b_wire::SinkGMaskedIpProof<C>>,
        ch: &mut F,
    ) -> Result<(), T39bRefusal> {
        use crate::skel::v4v::n3_oend_c1b as n3;
        match (proof, self.plan.sink_g_for(site)) {
            (None, None) => Ok(()),
            (Some(p), Some(sg)) => {
                let proof = sink_g_to_e(p)?;
                n3::stage_sink_g_site(
                    site,
                    n3::StagedSinkG { layer, proof, rb_start: sg.rb.start, my_rs_group: sg.q_my },
                )
                .map_err(sink_g_err)?;
                n3::verify_sink_g_live_site(layer, site, ch).map_err(sink_g_err)
            }
            (p, sg) => Err((
                NAME_T39B_SINKG,
                format!("SinkG {site:?} proof {} with plan slots {} layer {layer}", p.is_some(), sg.is_some()),
            )),
        }
    }

    /// E5: stage and verify the SinkG proof of the N3 sink layer (`0xF6` single-site path).
    pub fn verify_sink_g<F: crate::fasr_next::fs::FsChain>(
        &mut self,
        layer: u32,
        proof: Option<&crate::fasr_next::t39b_wire::SinkGMaskedIpProof<C>>,
        ch: &mut F,
    ) -> Result<(), T39bRefusal> {
        use crate::skel::v4v::n3_oend_c1b as n3;
        match (proof, self.plan.sink_g) {
            (None, None) => Ok(()),
            (Some(p), Some(sg)) => {
                let proof = sink_g_to_e(p)?;
                n3::stage_sink_g(n3::StagedSinkG { layer, proof, rb_start: sg.rb.start, my_rs_group: sg.q_my }).map_err(sink_g_err)?;
                n3::verify_sink_g_live(layer, ch).map_err(sink_g_err)
            }
            (p, sg) => Err((NAME_T39B_SINKG, format!("SinkG proof {} with plan slots {} layer {layer}", p.is_some(), sg.is_some()))),
        }
    }

    /// The `L`/`H` X7 receivers and the B1 `POW` receivers of every verified RLD, for the X7 DS.
    pub fn x7_inputs(&self) -> T39bX7<C> {
        let x7 = self.rld.values().flat_map(|o| o.x7_receivers.iter().cloned()).collect();
        let pow = self.rld.values().flat_map(|o| o.b1_pow_receivers.iter().cloned()).collect();
        T39bX7 { x7, pow, claims: Vec::new(), used: 0 }
    }

    /// The B1 `POW` hat of cast `i` (`None` off form B1).
    pub fn pow_hat(&self, i: usize) -> Option<C> {
        self.rld.values().flat_map(|o| o.b1_pow_receivers.iter()).find(|r| r.cast_idx == i).map(|r| r.hat)
    }

    pub fn take_gn3(&mut self, layer: u32) -> Result<crate::fasr_next::n3_slot0::mode_t::GroupLeaf, T39bRefusal> {
        use crate::fasr_next::n3_iface::N3_RANGE_NS;
        let bad = |why: String| (NAME_T39B_GN3, format!("{why} layer {layer}"));
        if !self.plan.config.has_g_n3 {
            return Err(bad("the plan has no G_N3".into()));
        }
        if self.rp_groups.len() != RP_GROUP_GN3 + 1 {
            return Err(bad(format!("{} RP consumer groups held, G_N3 read twice or missing", self.rp_groups.len())));
        }
        let q_last = self.plan.rp.w_group_q.get(RP_GROUP_GN3).and_then(|g| g.last()).copied();
        let Some(q_last) = q_last else {
            return Err(bad("the plan has no G_N3 child masks".into()));
        };
        let Some(g) = self.rp_groups.pop() else {
            return Err(bad("no G_N3 group".into()));
        };
        if g.group_idx != RP_GROUP_GN3 {
            return Err(bad(format!("group {} in the G_N3 place", g.group_idx)));
        }
        gn3_group_leaf(&g, q_last, N3_RANGE_NS as usize, RP_GN3_DEPTH).map_err(bad)
    }

    /// Take the one-shot verified `G_N3` `WitLeafSink::Column` `(offset, width)` certificate for
    /// `site` at `0xF7`:
    /// - when `gn3_col_verified` holds `170` entries (`85` `X3` + `85` `X2`), consumes `[0..85]`
    ///   once for `X3` and `[85..170]` once for `X2` (clearing `gn3_col_verified` to `None` once
    ///   both halves have been consumed);
    /// - when it holds `85` entries, consumes `[0..85]` once for `X3` only and refuses `X2`.
    /// Refuses missing, unaligned, or double reads with [`NAME_T39B_GN3`].
    pub fn take_gn3_col_cert_site(
        &mut self,
        layer: u32,
        site: crate::fasr_next::n3_iface::N3LayerSite,
    ) -> Result<Vec<(u64, u32)>, T39bRefusal> {
        use crate::fasr_next::n3_iface::{N3LayerSite, N3_RANGE_TREES_V2, N3_RANGE_TREES_V7_LAYER};
        let bad = |m: String| (NAME_T39B_GN3, format!("G_N3 column cert layer {layer} {site:?}: {m}"));
        if !self.plan.config.has_g_n3 {
            return Err(bad("layer has no G_N3 group".into()));
        }
        let Some(ref mut entries) = self.gn3_col_verified else {
            return Err(bad("G_N3 column cert missing or already read".into()));
        };
        match entries.len() {
            N3_RANGE_TREES_V2 => {
                if site != N3LayerSite::X3 {
                    return Err(bad("single-site 85-entry cert has no X2 slice".into()));
                }
                self.gn3_col_verified
                    .take()
                    .ok_or_else(|| bad("G_N3 column cert missing".into()))
            }
            N3_RANGE_TREES_V7_LAYER => {
                let (lo, hi) = match site {
                    N3LayerSite::X3 => (0, N3_RANGE_TREES_V2),
                    N3LayerSite::X2 => (N3_RANGE_TREES_V2, N3_RANGE_TREES_V7_LAYER),
                };
                if entries[lo].1 == 0 {
                    return Err(bad("G_N3 column cert slice already read".into()));
                }
                let out = entries[lo..hi].to_vec();
                for e in &mut entries[lo..hi] {
                    *e = (0, 0);
                }
                if entries[0].1 == 0 && entries[N3_RANGE_TREES_V2].1 == 0 {
                    self.gn3_col_verified = None;
                }
                Ok(out)
            }
            n => Err(bad(format!("unexpected G_N3 column cert len {n}"))),
        }
    }

    /// Take the one-shot verified `G_N3` `WitLeafSink::Column` `(offset, width)` certificate for
    /// `X3` at `0xF7` (delegates to [`Self::take_gn3_col_cert_site`]).
    pub fn take_gn3_col_cert(&mut self, layer: u32) -> Result<Vec<(u64, u32)>, T39bRefusal> {
        self.take_gn3_col_cert_site(layer, crate::fasr_next::n3_iface::N3LayerSite::X3)
    }

    /// A planned `G_N3` that no [`Self::take_gn3`] or [`Self::take_gn3_col_cert`] read is refused by [`NAME_T39B_GN3`].
    pub fn check_gn3_read(&self, layer: u32) -> Result<(), T39bRefusal> {
        if self.plan.config.has_g_n3 && (self.rp_groups.len() > RP_GROUP_GN3 || self.gn3_col_verified.is_some()) {
            return Err((NAME_T39B_GN3, format!("G_N3 never read by Mode T layer {layer}")));
        }
        Ok(())
    }

    /// Stage the layer's T39b claims once for `V4Verifier::finish`: the `O_l` claims with their
    /// [`t39b_tie_items`] merge into the layer's 1 Den bundle (or form it), claims on the model or
    /// boundary oracle (5, 6) go to the `O_end` list. `x3_root` is the layer's X3 root, the bundle
    /// lock when no Den bundle is staged. Returns `(O_l, O_end)` claim counts.
    pub fn stage_lin(&mut self, st: &LayerStmt, x3_root: Option<[u8; 32]>) -> Result<(usize, usize), T39bRefusal> {
        use crate::fasr_next::c2p_verify::verify::{ORACLE_BOUNDARY, ORACLE_MODEL};
        use crate::skel::v4v::den_p10_c1b as den;
        let (_, log_n, _) = crate::skel::full::c2p_main(st);
        let layer = u32::from(st.layer);
        let end = |o: u32| o == ORACLE_MODEL || o == ORACLE_BOUNDARY;
        let (mut lay, mut oend) = (Vec::new(), Vec::new());
        for c in std::mem::take(&mut self.claims) {
            let c = lin_to_e(&c)?;
            match (!c.terms.is_empty() && c.terms.iter().all(|t| end(t.oracle)), c.terms.iter().any(|t| end(t.oracle))) {
                (true, _) => oend.push(c),
                (false, false) if !c.terms.is_empty() => lay.push(c),
                _ => return Err((NAME_T39B_TIE, format!("claim of {} terms mixes O_l and O_end layer {layer}", c.terms.len()))),
            }
        }
        let items = t39b_tie_items(log_n, &self.plan, &lay)?;
        let cv_err = |r: crate::skel::v4v::Refused| (NAME_T39B_TIE, r.why);
        let cv = lay.iter().map(den::to_cv_lin_claim).collect::<Result<Vec<_>, _>>().map_err(cv_err)?;
        let counts = (cv.len(), oend.len());
        den::stage_t39b_layer_lin(layer, cv, items, x3_root).map_err(|r| (den::NAME_T39B_LIN_TWICE, r.why))?;
        for c in &oend {
            den::stage_oend_den_lin_claim(den::to_cv_lin_claim(c).map_err(cv_err)?);
        }
        Ok(counts)
    }
}

/// The Mode T group leaf of a `G_N3` consumer output of depth `depth` over 15 trees of `2^ns`
/// cells: tags `0..15`, weights `(1 - zeta_tree) eq(z_end[ns..depth], t)`, no column terms, child
/// masks `(q_last[1], q_last[3])`; `zeta` is `z_end[..ns]` reversed (Mode T is MSB-first, so its
/// row `i` is tree index `i`) and `claim = s_pub - q_hat`.
pub fn gn3_group_leaf<C: ChallengeField>(
    g: &MaskedGroupConsumerOut<C>,
    q_last: [u32; 4],
    ns: usize,
    depth: usize,
) -> Result<crate::fasr_next::n3_slot0::mode_t::GroupLeaf, String> {
    use crate::fasr_next::ls_pair_masked::eq_at_index;
    use crate::fasr_next::n3_iface::N3_RANGE_TREES;
    if ns >= depth || g.total_depth != depth || g.z_end.len() != depth + 1 || N3_RANGE_TREES > 1 << (depth - ns) {
        return Err(format!("G_N3 of depth {} at a point of {} (want {depth}, trees of 2^{ns})", g.total_depth, g.z_end.len()));
    }
    if !g.column_terms.is_empty() {
        return Err(format!("{} G_N3 column terms", g.column_terms.len()));
    }
    if g.m_q_terms[0].0 != q_last[1] || g.m_q_terms[1].0 != q_last[3] {
        return Err(format!("G_N3 child masks {:?} off the plan {q_last:?}", g.m_q_terms.map(|m| m.0)));
    }
    if g.consumer_weights.len() != N3_RANGE_TREES {
        return Err(format!("{} G_N3 consumer trees", g.consumer_weights.len()));
    }
    let one_m = C::one() - g.z_end[depth];
    for (t, &(tag, w)) in g.consumer_weights.iter().enumerate() {
        if tag != t || w.is_zero() || w != one_m * eq_at_index(&g.z_end[ns..depth], t) {
            return Err(format!("G_N3 tree {t} has tag {tag} or a weight off the record"));
        }
    }
    let e = |c: C| to_c3(c).map_err(|(_, why)| why);
    let zeta = g.z_end[..ns].iter().rev().map(|&c| e(c)).collect::<Result<_, _>>()?;
    let w = g.consumer_weights.iter().map(|&(_, c)| e(c)).collect::<Result<_, _>>()?;
    let m_q = [(g.m_q_terms[0].0, e(g.m_q_terms[0].1)?), (g.m_q_terms[1].0, e(g.m_q_terms[1].1)?)];
    Ok(crate::fasr_next::n3_slot0::mode_t::GroupLeaf { zeta, w, claim: e(g.s_pub - g.q_hat)?, m_q })
}

/// The X7 inputs of 1 layer at exact `0xF6`: the `L`/`H` receivers, the B1 `POW` receivers, the
/// B1 `R-E5` incoming claims X7 emits, and how many receivers the X7 families used.
#[derive(Clone, Debug)]
pub struct T39bX7<C> {
    pub x7: Vec<X7MaskedReceiver<C>>,
    pub pow: Vec<B1PowMaskedReceiver<C>>,
    pub claims: Vec<crate::fasr_next::msc::LinClaim<C>>,
    pub used: usize,
}

/// The X7 sigma additions of 1 family: `R-S` receiver terms, B1 column terms, the value shift.
pub type X7FamilyTerms<C> = (Vec<crate::fasr_next::msc::LinTerm<C>>, Vec<crate::fasr_next::msc::LinTerm<C>>, C);

impl<C: ChallengeField> T39bX7<C> {

    #[allow(clippy::too_many_arguments)]
    pub fn family_terms(
        &mut self,
        layer: u32,
        log_n: u32,
        fam: &[usize],
        b1: &[bool],
        eps: &[C],
        (e1, e2): (C, C),
        eps_p: C,
        k_p: usize,
    ) -> Result<X7FamilyTerms<C>, T39bRefusal> {
        use crate::fasr_next::msc::{LinClaim, LinTerm};
        let bad = |why: String| (NAME_T39B_X7_RECV, format!("{why} layer {layer}"));
        let alpha = eps_p * pow2::<C>(-(k_p as i64));
        if alpha.is_zero() {
            return Err(bad("zero X7 alpha".into()));
        }
        let (mut rcv, mut cols, mut shift) = (Vec::new(), Vec::new(), C::zero());
        for &i in fam {
            let (Some(&ei), Some(&is_b1)) = (eps.get(i), b1.get(i)) else {
                return Err(bad(format!("cast {i} has no family weight or form")));
            };
            if ei.is_zero() || (ei * e1).is_zero() || (is_b1 && (ei * e2).is_zero()) {
                return Err(bad(format!("cast {i} has a zero X7 weight")));
            }
            for (role, w) in [(X7AtomRole::CastL, ei), (X7AtomRole::CastH, ei * e1)] {
                let mut it = self.x7.iter().filter(|r| r.layer == layer && r.cast_idx == i && r.role == role);
                let (Some(r), None) = (it.next(), it.next()) else {
                    return Err(bad(format!("cast {i} needs 1 {role:?} receiver")));
                };
                rcv.push(r.sigma_receiver_term(log_n, eps_p, k_p, w).map_err(|e| (e.name(), format!("X7 {role:?} cast {i}: {e}")))?);
                self.used += 1;
            }
            let mut it = self.pow.iter().filter(|r| r.layer == layer && r.cast_idx == i);
            let pow = it.next();
            if pow.is_some() != is_b1 {
                return Err(bad(format!("cast {i} of B1 form {is_b1} has POW receiver {}", pow.is_some())));
            }
            if let Some(r) = pow {
                if it.next().is_some() {
                    return Err(bad(format!("cast {i} has 2 POW receivers")));
                }
                let w = ei * e2;
                let terms = r.x7_incoming_terms(log_n, w).map_err(|e| (e.name(), format!("X7 POW cast {i}: {e}")))?;
                self.claims.push(LinClaim { terms: terms.to_vec(), value: w * r.hat });
                cols.push(LinTerm { oracle: r.oracle, offset: r.offset, log_size: r.log_size, point: r.point.clone(), coef: -(alpha * w) });
                shift += alpha * w * r.hat;
                self.used += 1;
            }
        }
        Ok((rcv, cols, shift))
    }

    /// Every receiver was read by exactly 1 X7 family.
    pub fn check_all_used(&self, layer: u32) -> Result<(), T39bRefusal> {
        let n = self.x7.len() + self.pow.len();
        if self.used != n {
            return Err((NAME_T39B_X7_RECV, format!("X7 read {} of {n} receivers layer {layer}", self.used)));
        }
        Ok(())
    }
}

/// The T39b layer order verdict: an `OrderGuard` fault or an A14 late reader is [`NAME_T39B_ORDER`].
pub fn order_verdict<F: crate::fasr_next::fs::FsChain>(g: &crate::fasr_next::order::OrderGuard<'_, F>, layer: u16) -> Result<(), T39bRefusal> {
    if let Some(tag) = g.fault() {
        return Err((NAME_T39B_ORDER, format!("order fault at {} layer {layer}", String::from_utf8_lossy(tag))));
    }
    if let Some(a14) = g.a14_refusal() {
        return Err((NAME_T39B_ORDER, format!("{a14} layer {layer}")));
    }
    Ok(())
}

fn sink_g_err(r: crate::skel::v4v::Refused) -> T39bRefusal {
    use crate::fasr_next::rld as rl;
    use crate::skel::v4v::n3_oend_c1b as n3;
    let known = [
        n3::NAME_S4_SINKG_EXTRA,
        n3::NAME_S4_SINKG_MISSING,
        n3::NAME_S4_SINKG_PLAN,
        n3::NAME_S4_SINKG_LAYER,
        rl::NAME_T39B_SINKG_SHAPE,
        rl::NAME_T39B_SINKG_ROUND_SUM,
        rl::NAME_T39B_SINKG_KAPPA_ZERO,
        rl::NAME_T39B_SINKG_EPS_ZERO,
        rl::NAME_T39B_SINKG_DUP_MASK,
    ];
    (known.into_iter().find(|n| r.why.contains(n)).unwrap_or(NAME_T39B_SINKG), r.why)
}

fn to_c3<C: ChallengeField>(c: C) -> Result<C3, T39bRefusal> {
    <C3 as ChallengeField>::from_coords(&c.coords()).ok_or_else(|| (NAME_T39B_CP_INPUT, format!("value of degree {} in GF(p^3)", C::DEGREE)))
}

fn sink_g_to_e<C: ChallengeField>(
    p: &crate::fasr_next::t39b_wire::SinkGMaskedIpProof<C>,
) -> Result<crate::fasr_next::t39b_wire::SinkGMaskedIpProof<C3>, T39bRefusal> {
    let mut rounds = [[<C3 as ark_ff::Zero>::zero(); 3]; crate::fasr_next::t39b_wire::SINK_G_ROUNDS];
    for (d, s) in rounds.iter_mut().zip(&p.rounds) {
        for (a, &b) in d.iter_mut().zip(s) {
            *a = to_c3(b)?;
        }
    }
    Ok(crate::fasr_next::t39b_wire::SinkGMaskedIpProof { mu_t: to_c3(p.mu_t)?, rounds, y_g_hat: to_c3(p.y_g_hat)? })
}

fn lin_to_e<C: ChallengeField>(c: &crate::fasr_next::msc::LinClaim<C>) -> Result<crate::fasr_next::msc::LinClaim<C3>, T39bRefusal> {
    use crate::fasr_next::msc::{LinClaim, LinTerm};
    let terms = c
        .terms
        .iter()
        .map(|t| {
            Ok(LinTerm {
                oracle: t.oracle,
                offset: t.offset,
                log_size: t.log_size,
                point: t.point.iter().map(|&x| to_c3(x)).collect::<Result<_, _>>()?,
                coef: to_c3(t.coef)?,
            })
        })
        .collect::<Result<_, T39bRefusal>>()?;
    Ok(LinClaim { terms, value: to_c3(c.value)? })
}

/// The copy-tie items of the T39b `O_l` claims of 1 layer: each `R-B` frame they read is 1
/// `Block` (reads in its low 16 cells) or `Block32` item, each `R-S` Block32 of the CP8 band
/// (cell terms in `R-S`, E-a') 1 `Block32` item, each `R-S` group 1 `Scalar` item, or 1
/// `SplitPad` item where the plan reads it twice (`q_c` of each pair). The reader count of every
/// read cell must equal its count in [`T39bLayerPlan::expected_read_counts`]; a cell off the plan,
/// a wrong reader count, an `R-F`/`R-C` read or a slot term that crosses its region is refused by
/// [`NAME_T39B_TIE`].
pub fn t39b_tie_items(
    log_n: u32,
    plan: &T39bLayerPlan,
    claims: &[crate::fasr_next::msc::LinClaim<C3>],
) -> Result<Vec<crate::fasr_next::msc::TieItem>, T39bRefusal> {
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::fasr_next::t39b_plan::{frame_cell, MaskCellId, RS_BLOCK32_FRAME_BASE};
    let want = plan.expected_read_counts().map_err(|e| (NAME_T39B_TIE, format!("plan read counts: {e:?}")))?;
    use crate::skel::mask_slot::{LAYER_SLOT_CELLS, R_B_CELLS, R_B_START, R_S_CELLS, R_S_START, ROUND_FRAME, slot_base_checked};
    let base = slot_base_checked(log_n).ok_or_else(|| (NAME_T39B_TIE, format!("main of 2^{log_n} has no layer slot")))?;
    let end = base + LAYER_SLOT_CELLS;
    let mut frames: BTreeMap<u64, (usize, u64)> = BTreeMap::new();
    let mut groups: BTreeMap<u64, usize> = BTreeMap::new();
    for (k, c) in claims.iter().enumerate() {
        let mut fs = std::collections::BTreeSet::new();
        let mut qs = std::collections::BTreeSet::new();
        for t in c.terms.iter().filter(|t| t.oracle == MAIN) {
            let width = 1u64.checked_shl(t.log_size).unwrap_or(u64::MAX);
            let t_end = t.offset.saturating_add(width);
            if t_end <= base || t.offset >= end {
                continue;
            }
            let bad = |why: &str| (NAME_T39B_TIE, format!("claim {k} term at {} of 2^{}: {why}", t.offset, t.log_size));
            if t.offset < base || t_end > end {
                return Err(bad("crosses the layer slot"));
            }
            let rel = t.offset - base;
            let rs_cell = (R_S_START..R_S_START + R_S_CELLS).contains(&rel) && t.log_size == 0;
            if rel < R_B_START + R_B_CELLS || rs_cell {
                let f = (rel - R_B_START) / ROUND_FRAME;
                let hi = rel + width - 1 - (R_B_START + f * ROUND_FRAME);
                if hi >= ROUND_FRAME {
                    return Err(bad("crosses its round frame"));
                }
                let e = frames.entry(f).or_insert((0, 0));
                e.1 = e.1.max(hi);
                fs.insert(f);
            } else if rel < R_S_START + R_S_CELLS {
                if t.log_size != 2 || (rel - R_S_START) % 4 != 0 {
                    return Err(bad("not 1 R-S scalar group"));
                }
                qs.insert((rel - R_S_START) / 4);
            } else {
                return Err(bad("enters R-F/R-C"));
            }
        }
        for f in fs {
            frames.entry(f).or_insert((0, 0)).0 += 1;
        }
        for q in qs {
            *groups.entry(q).or_insert(0) += 1;
        }
    }
    let mut items = Vec::with_capacity(frames.len() + groups.len());
    for (f, (n, hi)) in frames {
        let w = want.get(&frame_cell(f)).copied();
        if n != 1 || w != Some(1) {
            return Err((NAME_T39B_TIE, format!("frame {f} ({:?}) read by {n} T39b claims, plan {w:?}", frame_cell(f))));
        }
        let kind = if hi < 16 && f < RS_BLOCK32_FRAME_BASE { TieKind::Block } else { TieKind::Block32 };
        items.push(TieItem { kind, cell: R_B_START + ROUND_FRAME * f });
    }
    for (q, n) in groups {
        let w = u32::try_from(q).ok().and_then(|q| want.get(&MaskCellId::RsGroup(q)).copied());
        let kind = match (w, n) {
            (Some(1), 1) => TieKind::Scalar,
            (Some(2), 2) => TieKind::SplitPad,
            _ => return Err((NAME_T39B_TIE, format!("R-S group {q} read by {n} T39b claims, plan {w:?}"))),
        };
        items.push(TieItem { kind, cell: R_S_START + 4 * q });
    }
    Ok(items)
}

/// S5 steps 2-5 at exact `0xF6`, after `RG_MU`/`RG_GAMMA`: RP (every group), RLD18 on `G18`,
/// RLD23 on `G23`, and the C6 receivers of both on the S4 stage.
pub fn verify_t39b_prologue<C: ChallengeField, F: crate::fasr_next::fs::FsChain>(
    st: &LayerStmt,
    w: &crate::fasr_next::t39b_wire::T39bLayerWire<C>,
    mu: C,
    gam: C,
    ch: &mut F,
) -> Result<T39bLayerState<C>, T39bRefusal> {
    let plan = layer_plan(st).map_err(spec_err)?;
    let rp = rp_spec(st, &plan, mu, gam).map_err(spec_err)?;
    let out = crate::fasr_next::ls_pair_masked::verify_masked_ls_pair(&rp, &plan.rp, &w.rp, ch)
        .map_err(|e| (e.name(), format!("RP layer {}: {e}", st.layer)))?;
    let want_consumers = rp.wit_groups.iter().filter(|g| g.sink == WitLeafSink::Consumer).count();
    if out.consumer_outs.len() != want_consumers {
        return Err((NAME_T39B_SLOTS, format!("RP gave {} consumer groups of {want_consumers}", out.consumer_outs.len())));
    }
    let gn3_col_verified = if plan.config.has_g_n3 && zkml_verifier::fasr_next::is_v7zk(st.version) {
        use crate::fasr_next::n3_iface::{
            N3_RANGE_TREES_V2, N3_RANGE_TREES_V7_LAYER, N3_RANGE_WIDTHS_V2,
        };
        let g = rp
            .wit_groups
            .get(RP_GROUP_GN3)
            .ok_or_else(|| (NAME_T39B_GN3, format!("RP missing G_N3 group layer {}", st.layer)))?;
        let want_trees = if plan.config.sink_g_count >= 2 {
            N3_RANGE_TREES_V7_LAYER
        } else {
            N3_RANGE_TREES_V2
        };
        if g.sink != WitLeafSink::Column || g.trees.len() != want_trees {
            return Err((NAME_T39B_GN3, format!("RP G_N3 column spec mismatch layer {}", st.layer)));
        }
        let mut pairs = Vec::with_capacity(g.trees.len());
        for (idx, tree) in g.trees.iter().enumerate() {
            let width = N3_RANGE_WIDTHS_V2[idx % N3_RANGE_TREES_V2];
            if width == 0 {
                return Err((NAME_T39B_GN3, format!("RP G_N3 zero width at tree {idx} layer {}", st.layer)));
            }
            let WitTreeValSource::CommittedCols(cols) = &tree.val_source else {
                return Err((NAME_T39B_GN3, format!("RP G_N3 tree is not CommittedCols layer {}", st.layer)));
            };
            if cols.len() != 1 {
                return Err((NAME_T39B_GN3, format!("RP G_N3 tree has {} cols layer {}", cols.len(), st.layer)));
            }
            pairs.push((cols[0].offset, width));
        }
        Some(pairs)
    } else {
        None
    };
    let mut s = T39bLayerState {
        plan,
        rp_groups: out.consumer_outs,
        gn3_col_verified,
        rld: BTreeMap::new(),
        wo: BTreeMap::new(),
        claims: out.claims,
        staged: 0,
    };
    s.verify_rld(st, RldKind::Rld18, &w.rld18, None, ch)?;
    s.verify_rld(st, RldKind::Rld23, &w.rld23, None, ch)?;
    Ok(s)
}

/// A record-shaped [`crate::fasr_next::t39b_wire::T39bLayerWire`] at statement byte `stmt` with
/// distinct nonzero filler (offset by `seed`) that passes `check_record_shape_at(stmt, n_layers)`:
/// container and wire tests only, it carries no proof.
#[cfg(any(test, feature = "test-support"))]
pub fn record_shaped_layer_wire_at<C: ChallengeField>(
    stmt: u8,
    layer: u16,
    n_layers: usize,
    seed: u64,
) -> crate::fasr_next::t39b_wire::T39bLayerWire<C> {
    use crate::fasr_next::field::B;
    use crate::fasr_next::rld::{B1_ATOMS, GATE_ATOMS, RLD18_ATOMS, RLD23_ATOMS};
    use crate::fasr_next::t39b_plan as plan;
    use crate::fasr_next::t39b_wire::{
        MaskedLsDeepLevel, MaskedLsPairProof, MaskedLsRaggedLevel, MaskedLsSplitLevel, RldBatchProof,
        SinkGMaskedIpProof, T39bLayerWire, WoHeadFinals, WoRaisedFinalsProof,
    };
    struct Ctr(u64);
    impl Ctr {
        fn e<C: ChallengeField>(&mut self) -> C {
            self.0 += 1;
            C::from_base(B::from(self.0))
        }
        fn arr<C: ChallengeField, const N: usize>(&mut self) -> [C; N] {
            core::array::from_fn(|_| self.e())
        }
        fn deep<C: ChallengeField>(&mut self, idx: usize) -> MaskedLsDeepLevel<C> {
            let mu_t = self.e();
            let rounds_mid = (0..idx).map(|_| self.arr()).collect();
            MaskedLsDeepLevel { mu_t, rounds_mid, round_last: self.arr(), children: self.arr() }
        }
        fn rag<C: ChallengeField>(&mut self) -> MaskedLsRaggedLevel<C> {
            MaskedLsRaggedLevel { mu_t: self.e(), round: self.arr(), children: self.arr() }
        }
        fn pair<C: ChallengeField>(&mut self, table: usize, wit: &[usize]) -> MaskedLsPairProof<C> {
            let w_unit_root = self.arr();
            let w_rag_a = self.rag();
            let w_rag_b = self.rag();
            let w_splits =
                (1..wit.len()).map(|_| MaskedLsSplitLevel { mu_t: self.e(), round: self.arr(), children: self.arr() }).collect();
            let w_groups = wit.iter().map(|&d| (0..d).map(|i| self.deep(i)).collect()).collect();
            let t_unit_root = self.arr();
            let t_rag_a = self.rag();
            let t_rag_b = self.rag();
            let t_deep = (0..table).map(|i| self.deep(i)).collect();
            MaskedLsPairProof {
                table_depth: table as u8,
                wit_group_depths: wit.iter().map(|&d| d as u8).collect(),
                w_unit_root,
                w_rag_a,
                w_rag_b,
                w_splits,
                w_groups,
                t_unit_root,
                t_rag_a,
                t_rag_b,
                t_deep,
            }
        }
        fn rld<C: ChallengeField>(&mut self, kind: RldKind, atoms: usize) -> RldBatchProof<C> {
            let mu_t = self.e();
            let rounds = rld_record_degs(kind).iter().map(|&d| (0..=d).map(|_| self.e()).collect()).collect();
            let hats = (0..atoms).map(|_| self.e()).collect();
            RldBatchProof { kind, mu_t, rounds, hats, receiver_terms: Vec::new() }
        }
    }
    let c = &mut Ctr(seed.saturating_mul(1 << 20));
    let is_v7 = zkml_verifier::fasr_next::is_v7zk(stmt);
    let last = layer as usize + 1 == n_layers;
    let config = plan::T39bPlanConfig::for_layer_at(stmt, layer as usize, n_layers);
    let mut rp = vec![plan::RP_G18_DEPTH, plan::RP_G23_DEPTH, plan::RP_G25A_DEPTH, plan::RP_G25B_DEPTH];
    if config.has_g_n3 {
        rp.push(config.g_n3_depth);
    }
    let rp = c.pair(plan::RP_TABLE_DEPTH, &rp);
    let cp8 = c.pair(plan::CP8_TABLE_DEPTH, &[plan::CP8_WIT_DEPTH]);
    let cp16 = c.pair(plan::CP16_TABLE_DEPTH, &[plan::CP16_WIT_DEPTH]);
    let rld18 = c.rld(RldKind::Rld18, RLD18_ATOMS);
    let rld23 = c.rld(RldKind::Rld23, RLD23_ATOMS);
    let gate = c.rld(RldKind::Gate, GATE_ATOMS);
    let b1 = c.rld(RldKind::B1, B1_ATOMS);
    let wo = WoRaisedFinalsProof {
        heads: (0..crate::fasr_next::exp::d29::HEADS_RECORD).map(|_| WoHeadFinals { hats: c.arr() }).collect(),
    };
    let sink_g = (is_v7 || last).then(|| {
        let mu_t = c.e();
        let rounds = core::array::from_fn(|_| c.arr());
        SinkGMaskedIpProof { mu_t, rounds, y_g_hat: c.e() }
    });
    let sink_g_x2 = is_v7.then(|| {
        let mu_t = c.e();
        let rounds = core::array::from_fn(|_| c.arr());
        SinkGMaskedIpProof { mu_t, rounds, y_g_hat: c.e() }
    });
    T39bLayerWire { layer, rp, cp8, cp16, rld18, rld23, gate, b1, wo, sink_g, sink_g_x2 }
}

/// [`record_shaped_layer_wire_at`] at exact `0xF6` (keeps existing callers unchanged).
#[cfg(any(test, feature = "test-support"))]
pub fn record_shaped_layer_wire<C: ChallengeField>(
    layer: u16,
    n_layers: usize,
    seed: u64,
) -> crate::fasr_next::t39b_wire::T39bLayerWire<C> {
    record_shaped_layer_wire_at(zkml_verifier::fasr_next::STMT_DEV_V6ZK, layer, n_layers, seed)
}
