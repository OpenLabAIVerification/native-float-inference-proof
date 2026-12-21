use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::class_a_v6 as cav;
use crate::fasr_next::cast_exact::{LayerProof, LayerStmt};
use zkml_verifier::fasr_next::{TYPE_BF16, TYPE_FP8};
use crate::goldilocks::Ext as E;
use crate::resident::reduce::masked_port as mp;
use crate::skel::mask_slot::{
    layer_space, R_B_MAX_FRAMES, X7_FRAMES_PER_LAYER, X7_K_BF16, X7_K_FP8, X7_ROUND_DEG,
};
use zkml_verifier::fasr_next::cast_kind;
use zkml_verifier::wire::{Reader, WireError};

/// First appended Part 13 FULL unit index (`wo(0..32)` occupy `256..288`).
pub const P13_REQ_INST0: u32 = 256;
/// Last appended Part 13 FULL unit index (`down` / `ip_h` occupies `288`).
pub const P13_IP_H_INST: u32 = 288;
/// Total Part 13 FULL unit slots per layer (`32 wo + 1 down`).
pub const P13_UNITS_PER_LAYER: u32 = 33;
/// Total FULL rounds per layer at `1x4096x16` (`32 * 18 + 16 = 592`).
pub const P13_FULL_ROUNDS_1X4096: u64 = 32 * 18 + 16;

/// Refusal names (fail-closed placement, reader, and wire guards).
pub const NAME_X7_PLACE_P13_OVERLAP: &str = "x7 placement: X7 inst overlaps Part 13 FULL unit range 256..=288";
pub const NAME_X7_PLACE_CAP: &str = "x7 placement: R_l + 24 X7 frames exceeds R-B capacity";
pub const NAME_X7_PLACE_OVERFLOW: &str = "x7 placement: instance or round sum overflow";
pub const NAME_X7_NO_MU_T: &str = "x7 masked DS: missing staged mu_t";
pub const NAME_X7_DUPLICATE_MU_T: &str = "x7 masked DS: conflicting staged mu_t between x7 and down";
pub const NAME_X7_EPS_ZERO: &str = "x7 masked DS: zero transcript challenge eps_P";
pub const NAME_X7_BETA_ZERO: &str = "x7 masked DS: zero member weight beta_i";
pub const NAME_X7_UNREAD: &str = "x7 masked DS: staged mu_t unread at proof end";
pub const NAME_X7_MISSING_SCHED: &str = "x7 masked DS: X7 unit missing from layer schedule at 0xF6";

/// Live gate for W4 Part 7 X7 DS placement and reader: exact `0xF6` ONLY (`0x04`, `0xF4`, `0xF5`,
/// and all other 252 bytes return `false`).
pub fn x7_place_live(stmt: u8) -> bool {
    zkml_verifier::fasr_next::is_v6zk(stmt) && mp::p7_unified_at(stmt)
}

/// Live gate at the active statement byte (verifier switch or prover adopted byte).
pub fn x7_place_live_now() -> bool {
    let b = if mp::statement() {
        Some(mp::statement_byte())
    } else {
        crate::skel::sb13().and_then(|s| s.get(8).copied())
    };
    b.is_some_and(x7_place_live)
}

pub fn is_p13_unit_inst(inst: u32) -> bool {
    (P13_REQ_INST0..=P13_IP_H_INST).contains(&inst)
}

/// Minimal public descriptor of one unit already scheduled before X7 DS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExistingUnit {
    pub inst: u32,
    pub rounds: u64,
}

/// Unified placement of the 2 Part 7 X7 DS units of one layer (`x7_ds_fp8`, `x7_ds_bf16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X7Placement {
    pub space: u32,
    pub fp8_inst: u32,
    pub bf16_inst: u32,
    pub fp8_first_round: u64,
    pub bf16_first_round: u64,
    pub r_l: u64,
    pub total_frames: u64,
}

impl X7Placement {
    pub fn unit_for(&self, ty: cav::CodeTy) -> (u32, u64, usize) {
        match ty {
            cav::CodeTy::Fp8 => (self.fp8_inst, self.fp8_first_round, X7_K_FP8),
            cav::CodeTy::Bf16 => (self.bf16_inst, self.bf16_first_round, X7_K_BF16),
        }
    }
}

/// Single unified placement function for BOTH prover (`msc_route`) and verifier (`cast_exact` /
/// `v4v`): places `x7_ds_fp8` at `(max(inst) + 1, R_l)` (`8` deg-2 rounds) and `x7_ds_bf16` at
/// `(max(inst) + 2, R_l + 8)` (`16` deg-2 rounds), refusing any `inst` inside
/// `is_p13_unit_inst` (`256..=288`) live or not, and refusing `R_l + 24 > R_B_MAX_FRAMES`.
pub fn place_x7_from_units(layer: u32, existing: &[ExistingUnit]) -> Result<X7Placement, String> {
    let mut seen_inst = std::collections::BTreeSet::new();
    for u in existing {
        if !seen_inst.insert(u.inst) {
            return Err(format!("{NAME_X7_PLACE_OVERFLOW}: layer {layer} duplicate inst {}", u.inst));
        }
    }
    let max_inst = existing.iter().map(|u| u.inst).max();
    let fp8_inst = match max_inst {
        Some(m) => m.checked_add(1).ok_or_else(|| format!("{NAME_X7_PLACE_OVERFLOW}: layer {layer} fp8 inst"))?,
        None => 0,
    };
    let bf16_inst = fp8_inst
        .checked_add(1)
        .ok_or_else(|| format!("{NAME_X7_PLACE_OVERFLOW}: layer {layer} bf16 inst"))?;
    if is_p13_unit_inst(fp8_inst) || is_p13_unit_inst(bf16_inst) {
        return Err(format!(
            "{NAME_X7_PLACE_P13_OVERLAP}: layer {layer} got fp8_inst={fp8_inst} bf16_inst={bf16_inst}"
        ));
    }
    let mut r_l = 0u64;
    for u in existing {
        r_l = r_l
            .checked_add(u.rounds)
            .ok_or_else(|| format!("{NAME_X7_PLACE_OVERFLOW}: layer {layer} round sum"))?;
    }
    let total_frames = r_l
        .checked_add(X7_FRAMES_PER_LAYER)
        .ok_or_else(|| format!("{NAME_X7_PLACE_OVERFLOW}: layer {layer} total frames"))?;
    if total_frames > R_B_MAX_FRAMES {
        return Err(format!(
            "{NAME_X7_PLACE_CAP}: layer {layer} R_l={r_l} + {X7_FRAMES_PER_LAYER} > {R_B_MAX_FRAMES}"
        ));
    }
    Ok(X7Placement {
        space: layer_space(layer),
        fp8_inst,
        bf16_inst,
        fp8_first_round: r_l,
        bf16_first_round: r_l + X7_K_FP8 as u64,
        r_l,
        total_frames,
    })
}

/// Record `1x4096x16` port unit closing count per layer (`256` masked port units).
pub const RECORD_PORT_CLOSINGS: usize = 256;
/// Record `1x4096x16` FULL `wo` unit closing count per layer (`32` heads).
pub const RECORD_WO_CLOSINGS: usize = 32;

/// Expected public schedule closing counts `(expected_port_opt, expected_wo)` derived from `LayerStmt`.
/// At record shape (`32` requant heads and `>= 54` casts), pins `256` port closings and `32` `wo` closings.
pub fn expected_schedule_counts(st: &LayerStmt, live_full: bool) -> (Option<usize>, usize) {
    let expected_wo = if live_full { st.reqs.len() } else { 0 };
    let expected_port = (st.reqs.len() == RECORD_WO_CLOSINGS && st.casts.len() >= 54)
        .then_some(RECORD_PORT_CLOSINGS);
    (expected_port, expected_wo)
}

/// Verifier-side placement built from the live port closings of `layer` and (when L6 FULL units
/// are live) the scheduled FULL units (`wo` heads + `1` reserved `down` slot at `288`).
/// Uses `full_units::K_P_DOWN` for the `down` slot and refuses any missing closing by
/// [`NAME_X7_MISSING_SCHED`].
pub fn verifier_x7_placement_checked(
    layer: u32,
    port_rounds: &[u64],
    expected_port: Option<usize>,
    full_wo_rounds: &[u64],
    expected_wo: Option<usize>,
    live_full: bool,
) -> Result<X7Placement, String> {
    if let Some(want_p) = expected_port {
        if port_rounds.len() != want_p {
            return Err(format!(
                "{NAME_X7_MISSING_SCHED}: layer {layer} port closings {} != expected {want_p}",
                port_rounds.len()
            ));
        }
    }
    if live_full {
        if let Some(want_w) = expected_wo {
            if full_wo_rounds.len() != want_w {
                return Err(format!(
                    "{NAME_X7_MISSING_SCHED}: layer {layer} FULL wo closings {} != expected {want_w}",
                    full_wo_rounds.len()
                ));
            }
        }
    }
    let mut units = Vec::with_capacity(port_rounds.len() + if live_full { full_wo_rounds.len() + 1 } else { 0 });
    for (i, &r) in port_rounds.iter().enumerate() {
        let inst = u32::try_from(i).map_err(|_| format!("{NAME_X7_PLACE_OVERFLOW}: port idx {i}"))?;
        units.push(ExistingUnit { inst, rounds: r });
    }
    if live_full {
        for (h, &r) in full_wo_rounds.iter().enumerate() {
            let inst = P13_REQ_INST0
                .checked_add(h as u32)
                .ok_or_else(|| format!("{NAME_X7_PLACE_OVERFLOW}: wo head {h}"))?;
            units.push(ExistingUnit { inst, rounds: r });
        }
        // Reserved `down` (`ip_h`) slot at `inst = 288` with `full_units::K_P_DOWN` rounds.
        units.push(ExistingUnit {
            inst: P13_IP_H_INST,
            rounds: crate::skel::v4v::msc_ds::p13_receivers::full_units::K_P_DOWN as u64,
        });
    }
    place_x7_from_units(layer, &units)
}

/// Verifier-side placement derived from `LayerStmt` dims (W4 M-L5).
pub fn verifier_x7_placement_for_stmt(
    st: &LayerStmt,
    port_rounds: &[u64],
    full_wo_rounds: &[u64],
    live_full: bool,
) -> Result<X7Placement, String> {
    let (exp_p, exp_w) = expected_schedule_counts(st, live_full);
    let exp_w_opt = if live_full && exp_w > 0 { Some(exp_w) } else { None };
    verifier_x7_placement_checked(
        u32::from(st.layer),
        port_rounds,
        exp_p,
        full_wo_rounds,
        exp_w_opt,
        live_full,
    )
}

/// Verifier-side placement built from the live port closings of `layer` and (when L6 FULL units
/// are live) the scheduled FULL units (`32 wo` + `1` reserved `down` slot at `288`).
/// Computes `first_round` dynamically from actual round counts, never a literal `2,900`.
pub fn verifier_x7_placement(
    layer: u32,
    port_rounds: &[u64],
    full_wo_rounds: &[u64],
    live_full: bool,
) -> Result<X7Placement, String> {
    verifier_x7_placement_checked(layer, port_rounds, None, full_wo_rounds, None, live_full)
}

/// Map a `(cast_kind, instance)` in `LayerStmt::casts` to its Part 7 `(site, idx, is_next_carry)`
/// in `class_a_v6::PART7_KINDS`, or `None` for non-Part-7 casts (`H` = CX-2 down, `MLP_OUT`).
pub fn cast_to_p7_site(kind: u8, instance: u16) -> Option<(&'static str, usize, bool)> {
    match kind {
        cast_kind::Q_ROPED => Some(("q_join", usize::from(instance), false)),
        cast_kind::K => Some(("k_batch", usize::from(instance), false)),
        cast_kind::V => Some(("v_batch", usize::from(instance), false)),
        cast_kind::N1_WIDE if instance == 0 => Some(("n1_batch", 0, false)),
        cast_kind::NORMED if instance == 0 => Some(("normed_batch", 0, false)),
        cast_kind::GATE if instance == 0 => Some(("swiglu", 0, false)),
        cast_kind::X2 if instance == 0 => Some(("x2_batch", 0, false)),
        cast_kind::X3 if instance == 0 => Some(("x_batch", 0, true)),
        _ => None,
    }
}

/// Identify whether cast family `(ty, fam)` contains Part 7 members (`Some(CodeTy)`), or `None`
/// (e.g., an L6-only `TYPE_BF16` family containing only `mlp.h` with no `X2`/`X3`).
pub fn p7_family_ty(st: &LayerStmt, ty: u8, fam: &[usize]) -> Option<cav::CodeTy> {
    let want = match ty {
        TYPE_FP8 => cav::CodeTy::Fp8,
        TYPE_BF16 => cav::CodeTy::Bf16,
        _ => return None,
    };
    let has_member = fam.iter().any(|&i| {
        let p = &st.casts[i].p;
        cast_to_p7_site(p.kind, p.instance)
            .and_then(|(site, _, _)| cav::class_a_code_ty(site))
            == Some(want)
    });
    has_member.then_some(want)
}

/// One Part 7 cast member ordered to match `class_a_v6::PART7_KINDS` / `unified_closing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P7CastMember {
    pub cast_idx: usize,
    pub site: &'static str,
    pub unit_idx: usize,
    pub is_next_carry: bool,
}

/// Order the Part 7 members of cast family `fam` in the exact canonical `class_a_v6::PART7_KINDS`
/// order shared by prover (`ak3_mreq::x7_ip_masked`) and verifier (`cast_exact`).
/// For `CodeTy::Bf16`, `x_batch` (`X3`) is included iff `include_next_carry` is true (`l + 1 < L`).
pub fn order_p7_members(
    st: &LayerStmt,
    fam: &[usize],
    ty: cav::CodeTy,
    include_next_carry: bool,
) -> Result<Vec<P7CastMember>, String> {
    let mut by_key: BTreeMap<(&'static str, usize, bool), usize> = BTreeMap::new();
    for &i in fam {
        let p = &st.casts[i].p;
        if let Some((site, idx, carry)) = cast_to_p7_site(p.kind, p.instance) {
            if cav::class_a_code_ty(site) == Some(ty) {
                if by_key.insert((site, idx, carry), i).is_some() {
                    return Err(format!("x7 members: duplicate ({site}, {idx}) in cast family"));
                }
            }
        }
    }
    let mut out = Vec::with_capacity(by_key.len());
    for &(site, count, kty) in &cav::PART7_KINDS {
        if kty != ty {
            continue;
        }
        let carry = site == "x_batch";
        if carry && !include_next_carry {
            continue;
        }
        for idx in 0..count {
            if let Some(&cast_idx) = by_key.get(&(site, idx, carry)) {
                out.push(P7CastMember {
                    cast_idx,
                    site,
                    unit_idx: idx,
                    is_next_carry: carry,
                });
            }
        }
    }
    Ok(out)
}

// ---- X7 DS mu_t wire and staging (strictly inert off exact 0xF6) --------------------------------

/// Per-layer wire-carried `mu_t` values of the 2 Part 7 X7 DS units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerX7MuTs {
    pub fp8: Option<E>,
    pub bf16: Option<E>,
}

/// True iff `p.ip` contains a depth-8 (`TYPE_FP8`) IP DS proof.
pub fn has_fp8_ip<C>(p: &LayerProof<C>) -> bool {
    p.ip.iter().any(|ip| ip.rounds.len() == X7_K_FP8)
}

/// True iff `p.ip` contains a depth-16 (`TYPE_BF16`) IP DS proof.
pub fn has_bf16_ip<C>(p: &LayerProof<C>) -> bool {
    p.ip.iter().any(|ip| ip.rounds.len() == X7_K_BF16)
}

/// Write 1 `Ext` element (`24` bytes under `field_k3`) to `w`.
pub fn put_x7_mu_t(w: &mut Vec<u8>, m: E) {
    crate::proof_wire::put_e(w, m);
}

/// Read 1 `Ext` element (`24` bytes under `field_k3`) from `r`.
pub fn get_x7_mu_t(r: &mut Reader<'_>) -> Result<E, WireError> {
    crate::proof_wire::get_e(r)
}

/// Write `LayerX7MuTs` for `p` at statement byte `stmt` (`0` bytes off exact `0xF6`).
pub fn put_layer_x7_mu_ts_at(
    w: &mut Vec<u8>,
    stmt: u8,
    p: &LayerProof<E>,
    mu: &LayerX7MuTs,
) -> Result<(), WireError> {
    if !x7_place_live(stmt) {
        return Ok(());
    }
    if has_fp8_ip(p) {
        let Some(m) = mu.fp8 else {
            return Err(WireError::BadFraming);
        };
        put_x7_mu_t(w, m);
    }
    if has_bf16_ip(p) {
        let Some(m) = mu.bf16 else {
            return Err(WireError::BadFraming);
        };
        put_x7_mu_t(w, m);
    }
    Ok(())
}

/// Read `LayerX7MuTs` for `p` at statement byte `stmt` (`0` bytes off exact `0xF6`).
pub fn get_layer_x7_mu_ts_at(
    r: &mut Reader<'_>,
    stmt: u8,
    p: &LayerProof<E>,
) -> Result<LayerX7MuTs, WireError> {
    if !x7_place_live(stmt) {
        return Ok(LayerX7MuTs::default());
    }
    let fp8 = if has_fp8_ip(p) { Some(get_x7_mu_t(r)?) } else { None };
    let bf16 = if has_bf16_ip(p) { Some(get_x7_mu_t(r)?) } else { None };
    Ok(LayerX7MuTs { fp8, bf16 })
}

#[derive(Default)]
struct X7MuTState {
    verifier_staged: BTreeMap<(u32, cav::CodeTy), E>,
    prover_recorded: BTreeMap<(u32, cav::CodeTy), E>,
}

thread_local! {
    static X7_MU_T: RefCell<X7MuTState> = RefCell::new(X7MuTState::default());
}

/// Verifier wire seam: stage X7 DS `mu_t` for `(layer, ty)` before `cast_exact::verify_layer`.
/// Inert off exact `0xF6`.
pub fn stage_x7_mu_t(layer: u32, ty: cav::CodeTy, mu_t: E) {
    if !x7_place_live(mp::statement_byte()) {
        return;
    }
    X7_MU_T.with(|s| {
        s.borrow_mut().verifier_staged.insert((layer, ty), mu_t);
    });
}

/// Verifier seam: stage both `fp8` and `bf16` entries of `mu` for `layer`. Inert off exact `0xF6`.
pub fn stage_layer_x7_mu_ts(layer: u32, mu: &LayerX7MuTs) {
    if let Some(m) = mu.fp8 {
        stage_x7_mu_t(layer, cav::CodeTy::Fp8, m);
    }
    if let Some(m) = mu.bf16 {
        stage_x7_mu_t(layer, cav::CodeTy::Bf16, m);
    }
}

/// Verifier reader: take staged X7 DS `mu_t` once for `(layer, ty)`.
pub fn take_x7_mu_t(layer: u32, ty: cav::CodeTy) -> Option<E> {
    X7_MU_T.with(|s| s.borrow_mut().verifier_staged.remove(&(layer, ty)))
}

/// End-of-proof check (called by `msc_ds::p13_end`): refuses if any staged X7 `mu_t` went unread.
/// Clears verifier staging either way. Inert off exact `0xF6`.
pub fn x7_mu_t_end_check() -> Result<(), String> {
    let left = X7_MU_T.with(|s| {
        let mut s = s.borrow_mut();
        let n = s.verifier_staged.len();
        s.verifier_staged.clear();
        n
    });
    if x7_place_live(mp::statement_byte()) && left > 0 {
        return Err(format!("{NAME_X7_UNREAD}: {left} staged"));
    }
    Ok(())
}

/// Reset all verifier and prover X7 `mu_t` staging (proof start/end/abort/tests).
pub fn x7_mu_t_reset() {
    X7_MU_T.with(|s| *s.borrow_mut() = X7MuTState::default());
}

/// Prover seam: record X7 DS `mu_t` of `(layer, ty)` for container-8 / proof wire transport.
pub fn record_prover_x7_mu_t(layer: u32, ty: cav::CodeTy, mu_t: E) {
    X7_MU_T.with(|s| {
        s.borrow_mut().prover_recorded.insert((layer, ty), mu_t);
    });
}

pub fn take_prover_x7_mu_t(layer: u32, ty: cav::CodeTy) -> Option<E> {
    X7_MU_T.with(|s| s.borrow_mut().prover_recorded.remove(&(layer, ty)))
}

pub fn peek_prover_x7_mu_t(layer: u32, ty: cav::CodeTy) -> Option<E> {
    X7_MU_T.with(|s| s.borrow().prover_recorded.get(&(layer, ty)).copied())
}

pub fn reset_prover_x7_mu_ts() {
    X7_MU_T.with(|s| s.borrow_mut().prover_recorded.clear());
}

thread_local! {
    static REPLAY_PORT_ROUNDS: RefCell<BTreeMap<u32, Vec<u64>>> = const { RefCell::new(BTreeMap::new()) };
}

/// Prover layer replay only (a thread that verifies no port): the round counts of the layer's
/// port units in `inst` order, for [`verifier_port_rounds`]. Refused off exact `0xF6` and twice.
pub fn stage_replay_port_rounds(layer: u32, rounds: Vec<u64>) -> Result<(), String> {
    if !x7_place_live(mp::statement_byte()) {
        return Err(format!("{NAME_X7_MISSING_SCHED}: replay port rounds at byte {:#04x}", mp::statement_byte()));
    }
    REPLAY_PORT_ROUNDS.with(|m| match m.borrow_mut().entry(layer) {
        std::collections::btree_map::Entry::Occupied(_) => Err(format!("{NAME_X7_MISSING_SCHED}: replay port rounds of layer {layer} twice")),
        std::collections::btree_map::Entry::Vacant(v) => {
            v.insert(rounds);
            Ok(())
        }
    })
}

/// The port round counts of `layer` for the verifier X7 placement: its masked port closings
/// on this thread, else (no closing at all) the replay's staged counts, else none.
pub fn verifier_port_rounds(layer: u32) -> Vec<u64> {
    let cl: Vec<u64> = mp::layer_closings(layer).iter().map(|c| c.point.len() as u64).collect();
    if !cl.is_empty() {
        return cl;
    }
    REPLAY_PORT_ROUNDS.with(|m| m.borrow().get(&layer).cloned()).unwrap_or_default()
}

/// Number of currently staged verifier X7 `mu_t` entries (tests).
#[cfg(any(test, feature = "test-support"))]
pub fn x7_mu_t_pending() -> usize {
    X7_MU_T.with(|s| s.borrow().verifier_staged.len())
}

/// Standalone wire helper: serialize a v4 `LayerProof` plus its `LayerX7MuTs` at `stmt`
/// (`0` extra bytes off exact `0xF6`).
pub fn put_layer_v4_with_x7_mu_ts(
    w: &mut Vec<u8>,
    stmt: u8,
    p: &LayerProof<E>,
    mu: &LayerX7MuTs,
) -> Result<(), WireError> {
    crate::skel::put_layer_v4(w, p);
    put_layer_x7_mu_ts_at(w, stmt, p, mu)
}

/// Standalone wire helper: deserialize a v4 `LayerProof` plus its `LayerX7MuTs` at `stmt`,
/// staging them for `layer` when `x7_place_live(stmt)` is true (`0` extra bytes off exact `0xF6`).
pub fn get_layer_v4_and_stage_x7(
    r: &mut Reader<'_>,
    stmt: u8,
    layer: u32,
) -> Result<(LayerProof<E>, LayerX7MuTs), WireError> {
    let lp = crate::skel::get_layer_v4(r)?;
    let mu = get_layer_x7_mu_ts_at(r, stmt, &lp)?;
    if x7_place_live(stmt) {
        stage_layer_x7_mu_ts(layer, &mu);
    }
    Ok((lp, mu))
}

/// Degree of every X7 DS masked round (`d' = 2`).
pub const X7_DEGREE: usize = X7_ROUND_DEG;
