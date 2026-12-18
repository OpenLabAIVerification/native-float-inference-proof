//! **The port verifier's masked weight DS** (statement version 4, private
//! weights; spec v1.4.6 11.6 (d), (h); errata E-11 and E-17). Written from the
//! spec text, not from the prover.
//!
//! A weight sum-check of the port (`wq`, `wo`, `wk`, `wv`, `gate`, `up`,
//! `down`) runs the 391 form: the wire carries `mu_t`, the rounds in form (b)
//! (`s(0)`, `s(2)`) and the activation final `c`, in place of the open
//! profile's rounds, activation final and weight final. The verifier runs D2's
//! `msc::verify_instance` on the port transcript `t` through the E-11 `TView`
//! framing and turns the closing claim into one linear claim for `O_end`. The
//! weight claim of the open profile does not exist: the weight site gets a
//! placeholder claim that [`crate::skel::v4port::open`] takes and no other.
//!
//! The oracle-6 mask blocks of the instances follow in verification order, 1
//! block per round (11.6 (e)); the counter lives here.

use std::cell::RefCell;

use ark_ff::{One, Zero};

use super::{clear_site, last_site, model_slots, no, Refused, Slot, V4Site};
use crate::fasr_next::field::{interp_at, ChallengeField};
use crate::fasr_next::fs::{absorb_ext, FsChain};
use crate::fasr_next::msc::{self, block_consts, block_terms_with, LinClaim, LinTerm, MscCtx, MscLayout, MscProof, MscSpec, BLOCK_CELLS, ORACLE_BOUNDARY, ORACLE_MODEL};
use crate::fasr_next::site::{check as msite_check, reject as msite_reject, Site as MSite};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use crate::fasr_next::part13_mask::{self as p13, Final13, Form13, HomeCensus, HomeOpen13, P13In, P13Refusal, WdsKind};
use crate::fasr_next::tview::TView;
use crate::goldilocks::Ext as E;
use crate::matmul::EvalClaim;
use crate::resident::reduce::masked_port as mp;
use crate::resident::reduce::MatmulReduceProof;
use crate::skel::v4drv;
use crate::skel::v4port::{self, Site};
use crate::transcript::Transcript;
use zkml_verifier::wire::Reader;

/// Refusal names (spec 11.6 (h), v1.4.7 E-17).
pub const NAME_NO_MU_T: &str = "masked instance without mu_t";
pub const NAME_WEIGHT_FINAL: &str = "weight final in a masked instance";
pub const NAME_AFTER_C: &str = "bytes after the activation final in a masked instance";
pub const NAME_IN_CLEAR: &str = "weight claim in clear";
pub const NAME_OPEN_STMT: &str = "masked instance in an open statement";
pub const NAME_FUSED: &str = "fused head batch in a masked statement";
pub const NAME_ROUNDS: &str = "masked instance round count";
pub const NAME_SLOT: &str = "masked instance weight slot";
pub const NAME_MSC: &str = "masked sum-check refused at";
/// Part 13 at exact 0xF6: a `wo`, `down` or `unembed` weight DS with a shape the census cannot name.
pub const NAME_P13_SITE: &str = "part 13 weight DS outside the pinned kinds";
/// Part 13 closing without the producer values of every kind (no producer unit wrote them).
pub const NAME_P13_PRODUCER: &str = "part 13 producer values missing at the closing";
/// Part 13 final at a zero of kappa (M-5: the mask `m` would not enter the final).
pub const NAME_P13_KAPPA: &str = "part 13 masked final at a zero of kappa";
/// L2 (WDS_RAISE): a round whose length is not the degree table's (2 values below the raised round, 3 at it).
pub const NAME_DEGREE_TABLE: &str = "round length differs from the degree table";
/// L2: the raised coordinate `kappa(r_t)` of a masked final is 0 (the mask would not enter `A`).
pub const NAME_P13_KAPPA_RAISED: &str = "part 13 kappa zero at the raised coordinate";
/// L2: the public gather final is not the one-hot value of the public ids (or was not checked).
pub const NAME_P13_GATHER: &str = "part 13 gather final not the one-hot value";
/// L2: a masked final `A` reaches a receiver that is not built as masked (it would take `A` for `c`).
pub const NAME_P13_CLEAR_RECEIVER: &str = "part 13 masked final at a clear receiver";
/// Part 13 at exact 0xF6: the clear final of a part 13 DS is not emitted (masked emission owed).
pub const NAME_P13_EMIT: &str = "part 13 masked emission not built: a clear weight DS final is not sent at 0xF6";

struct State {
    lay: MscLayout,
    slots: Vec<Slot>,
    /// Proof-wide round index of the next instance's first round.
    next_round: u64,
    claims: Vec<LinClaim<E>>,
    /// P2-D (V3): the `x0` boundary slot `(offset, log_size)` of the layout in force. Set by [`begin`]; unset by
    /// `begin_with` (tests), where the gather hook refuses by name until a test sets it.
    x0_slot: Option<(u64, u32)>,
}

/// What the verifier read of 1 part 13 weight DS: the wire final `a`, and `kappa` derived from the
/// DS's own sum-check point `g` (`kappa(g[k - 1])`, `t = r_(k-1)` of errata M-4; no caller input).
#[derive(Clone, Copy)]
struct Rec13 {
    kind: WdsKind,
    a: E,
    kappa: E,
}

/// The public values of the producer of 1 final that are not a function of the weight DS
/// transcript: `eps` of the producer MSC, the edge weight and its power of 2. Written ONLY by
/// the verifier's own producer units through [`p13_note_producer`] (`pub(super)`): never by the
/// closing caller. No producer unit is built at this tree (OWED), so nothing writes it in a
/// proof and the end guard refuses by name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProducerPublic {
    pub eps: E,
    pub edge: E,
    pub shift: i64,
}

/// Part 13 (CC-68) at exact 0xF6: the finals the verified weight DS of `wo`, `down` and `unembed`
/// carried on the wire, in verification order, and whether the producer closing ran.
#[derive(Default)]
struct P13State {
    finals: Vec<Rec13>,
    producers: Vec<(WdsKind, ProducerPublic)>,
    heads: Option<usize>,
    closed: bool,
}

thread_local! {
    static ST: RefCell<Option<State>> = const { RefCell::new(None) };
    static P13: RefCell<P13State> = RefCell::new(P13State::default());
}

fn p13_reset() {
    P13.with(|p| *p.borrow_mut() = P13State::default());
    p13_receivers::reset();
}

/// Is the masked arm in force (a private-weights statement, driver installed)?
pub fn active() -> bool {
    ST.with(|s| s.borrow().is_some())
}

/// End of a proof, or a test.
pub fn clear() {
    ST.with(|s| *s.borrow_mut() = None);
    p13_reset();
}

/// Start the arm for `PE(1, S, L)`: the layout's MSC slot and the model slots.
pub fn begin(shape: (u32, u32, u32)) -> Result<(), Refused> {
    let (_, s, l) = shape;
    clear_site();
    let Some(lay) = MscLayout::pe(s, l) else {
        return no(V4Site::Statement, format!("{}: PE(1, {s}, {l}) has no MSC slot", super::NAME_LAYOUT));
    };
    let x0 = super::boundary_slots(s, l).and_then(|v| v.into_iter().find(|x| x.name == "x0")).map(|x| (x.offset, x.log_size));
    set(lay, model_slots(l), x0);
    Ok(())
}

/// Tests: the arm on small slots.
#[cfg(any(test, feature = "test-support"))]
pub fn begin_with(lay: MscLayout, slots: Vec<Slot>) {
    set(lay, slots, None);
}

/// Tests: the `x0` boundary slot of the toy layout (the gather hook of P2-D reads it).
#[cfg(any(test, feature = "test-support"))]
pub fn set_x0_slot(x0: Option<(u64, u32)>) {
    ST.with(|s| s.borrow_mut().as_mut().expect("msc_ds arm begun").x0_slot = x0);
}

/// The `x0` boundary slot and the MSC slot of the arm in force (P2-D, V3 and V4).
pub(super) fn gather_ctx() -> Option<((u64, u32), MscLayout)> {
    ST.with(|s| s.borrow().as_ref().and_then(|st| st.x0_slot.map(|x| (x, st.lay))))
}

fn set(lay: MscLayout, slots: Vec<Slot>, x0_slot: Option<(u64, u32)>) {
    // L2b: the class C homes a refused earlier proof of this thread took never reach this proof
    super::classc_c1b::reset();
    p13_reset();
    ST.with(|s| *s.borrow_mut() = Some(State { lay, slots, next_round: 0, claims: Vec::new(), x0_slot }));
}

/// The closing claims so far, in verification order (the driver hands them to
/// `Lambda` at the end); the state stays.
pub fn take_claims() -> Vec<LinClaim<E>> {
    ST.with(|s| s.borrow_mut().as_mut().map(|st| std::mem::take(&mut st.claims)).unwrap_or_default())
}

/// Tests: a claim as if a masked weight DS had produced it (a plant for the end-path guards).
#[cfg(all(test, feature = "field_k3"))]
pub(super) fn plant_claim(c: LinClaim<E>) {
    ST.with(|s| s.borrow_mut().as_mut().expect("msc_ds arm begun").claims.push(c));
}

/// A copy of the closing claims so far (tests).
pub fn claims() -> Vec<LinClaim<E>> {
    ST.with(|s| s.borrow().as_ref().map(|st| st.claims.clone()).unwrap_or_default())
}

/// Rounds the masked instances of this proof used so far.
pub fn rounds_used() -> u64 {
    ST.with(|s| s.borrow().as_ref().map_or(0, |st| st.next_round))
}

/// The weight DS of `site` (head or group `head = (h, n)`): the masked arm
/// under a private-weights statement, else [`None`]-free fall through is the
/// caller's (see `resident::reduce::verify_matmul_reduce_w`). Returns the
/// activation claim and the placeholder weight claim; a refusal is kept in the
/// driver (`v4drv::refusal`) and ends in `None`.
#[allow(clippy::too_many_arguments)]
pub fn verify_weight_ds(
    site: Site,
    head: Option<(usize, usize)>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    pf: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let m = Masked { mu_t: pf.mu_t, rounds: &pf.sumcheck, c: pf.a_final, w_final: pf.b_final };
    verify_masked_ds(site, head, n_a_row_vars, n_k_vars, n_b_col_vars, WOrder::ColsFirst, c_claim, t, &m)
}

/// Where the contracted point `g` sits in the weight point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WOrder {
    /// `[r_j | g]`: the port matmuls and the head unembed.
    ColsFirst,
    /// `[g | r_k]`: the embed gather (`verify_matmul_reduce_bt`).
    ContractedFirst,
}

/// The wire parts of 1 masked instance (E-17), whatever proof type holds them.
pub struct Masked<'a> {
    pub mu_t: Option<E>,
    pub rounds: &'a crate::sumcheck_ext::SumcheckExtProof,
    /// The activation-side final `c`.
    pub c: E,
    /// The weight-side final: zero, it is not on the masked wire.
    pub w_final: E,
}

/// 1 masked weight DS of any port shape: the claim `c_claim` on `[r_b | r_a]`
/// (`n_b` then `n_a` coordinates), `n_k` rounds. Returns the activation claim
/// at `[g | r_a]` and the placeholder weight claim; a refusal is kept in the
/// driver and ends in `None`.
#[allow(clippy::too_many_arguments)]
pub fn verify_masked_ds(
    site: Site,
    head: Option<(usize, usize)>,
    n_a: usize,
    n_k: usize,
    n_b: usize,
    order: WOrder,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    m: &Masked<'_>,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    match run(site, head, n_a, n_k, n_b, order, c_claim, t, m) {
        Ok(x) => Some(x),
        Err(e) => {
            eprintln!("[V4] {}", e.line());
            v4drv::refuse(e);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    site: Site,
    head: Option<(usize, usize)>,
    na: usize,
    nk: usize,
    nb: usize,
    order: WOrder,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    pf: &Masked<'_>,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    if !cfg!(feature = "field_k3") {
        return no(V4Site::Statement, "version 4 is GF(p^3)");
    }
    // L2: where the live form is on (L7), every weight DS but the public gather is raised; the gather's
    // final is public and never meets the part 13 gate, nor does a masked (raised) final.
    let live = form_live_at(mp::statement_byte());
    let raised = live && !matches!(site, Site::Embed);
    // Z2-A1 (C1b, part 13): the activation final `c` is sent in clear; at 0xF5 it passes only
    // while part 13 is on CLEAR_AT_C1B (inert at every other byte).
    if !live {
        crate::resident::reduce::masked_port::c1b_refused(crate::resident::reduce::masked_port::ClearPart::WdsActFinal)?;
    }
    if raised {
        receiver_gate(site)?;
    }
    // Both roots (and `msc/root6`) come before every challenge on `t`.
    if v4drv::installed() && v4drv::challenge_ok().is_none() {
        return Err(v4drv::refusal().expect("a kept refusal"));
    }
    let Some(mu_t) = pf.mu_t else {
        return no(V4Site::Shape, NAME_NO_MU_T);
    };
    if !pf.w_final.is_zero() {
        return no(V4Site::Shape, NAME_WEIGHT_FINAL);
    }
    if c_claim.point.len() != nb + na {
        return no(V4Site::Shape, format!("{site:?}: claim has {} coordinates, shape {}", c_claim.point.len(), nb + na));
    }
    let rounds_n = pf.rounds.round_polys.len();
    if nk == 0 || rounds_n != nk {
        return no(V4Site::Shape, format!("{NAME_ROUNDS}: {rounds_n} rounds, {nk} variables"));
    }
    let Some(name) = site.slot(v4port::current_layer()) else {
        return no(V4Site::Input, format!("{site:?}: no layer selected"));
    };
    let (lay, first, w_offset, w_log) = ST.with(|s| -> Result<_, Refused> {
        let g = s.borrow();
        let Some(st) = g.as_ref() else {
            return no(V4Site::Input, "masked weight DS without the private-weights arm");
        };
        let Some(sl) = st.slots.iter().find(|x| x.name == name) else {
            return no(V4Site::Input, format!("no slot {name} in the layout"));
        };
        let (off, log) = match head {
            None => (sl.offset, sl.log_size),
            Some((h, n)) => {
                let sub = (n != 0 && n.is_power_of_two() && h < n)
                    .then(|| sl.log_size.checked_sub(n.trailing_zeros()))
                    .flatten();
                let Some(sub) = sub else {
                    return no(V4Site::Input, format!("{NAME_SLOT}: head {h} of {n} in {name}"));
                };
                (sl.offset + ((h as u64) << sub), sub)
            }
        };
        if log as usize != nb + nk {
            return no(V4Site::Shape, format!("{NAME_SLOT}: {name} has {log} variables, the DS has {}", nb + nk));
        }
        Ok((st.lay, st.next_round, off, log))
    })?;
    let (r_j, r_i) = c_claim.point.split_at(nb);
    let rj: Vec<E> = r_j.to_vec();
    let w_point = move |g: &[E]| -> Vec<E> {
        match order {
            WOrder::ColsFirst => rj.iter().chain(g).copied().collect(),
            WOrder::ContractedFirst => g.iter().chain(&rj).copied().collect(),
        }
    };
    let sp = MscSpec { first_round: first, k: nk, mu: c_claim.value, w_offset, w_log, w_point: &w_point };
    // Form (b): `s(0)` and `s(2)` are the message; slot 1 is never read at 0x04, 0xF4 and 0xF5. Where part 13
    // is live every weight DS reads the degree table (carrier of `wire_rounds`): slot 1 of a degree 2 round is 0.
    let degs = weight_degs(nk, raised).or_else(|e| no(V4Site::Shape, e))?;
    let rounds: Vec<Vec<E>> = if live {
        wire_rounds(&pf.rounds.round_polys, &degs).or_else(|e| no(V4Site::Shape, format!("{e}: {site:?}")))?
    } else {
        pf.rounds.round_polys.iter().map(|rp| vec![rp[0], rp[2]]).collect()
    };
    let mp = MscProof { mu_t, rounds, c: pf.c };
    clear_site();
    let mut view = TView::new(t);
    let mut ctx = MscCtx::resumed(&mut view, lay);
    let verified = if live { verify_instance_pt_d(&mut ctx, &sp, &mp, &degs) } else { msc::verify_instance_pt(&mut ctx, &sp, &mp) };
    let Some((claim, g)) = verified else {
        return no(V4Site::Input, format!("{NAME_MSC} {}", last_site()));
    };
    let kappa_ds = if raised { Some(raised_kappa(&g)?) } else { None };
    // L2b: a class C weight DS (part 8 masked) takes the home term of its final; inert otherwise
    let n_before_c = claim.terms.len();
    let claim = super::classc_c1b::weight_consumer(site, head, first, c_claim.value, pf.c, &g, &degs, lay, claim)?;
    let classc = claim.terms.len() > n_before_c;
    // P2-D (V1): the gather DS of Part 7 closes on the committed `x0` column; inert off the part 7 key
    let claim = super::classa_p7_c1b::gather_x0_term(site, c_claim, pf.c, nk, claim)?;
    // S4-01 / S4-04 (S4_WA): the incoming mask of `down`, `gate_mm`, `wv_mm[g]` and `wo_mm[h]` is homed in
    // `O_end` and read here, once; inert unless the T39b section staged a receiver for this site.
    let n_before_s4 = claim.terms.len();
    let claim = s4_incoming(site, head, c_claim.value, pf.c, nk, claim)?;
    // C5: a class C home and a C6 receiver never close the same weight DS
    crate::resident::reduce::masked_port::classc_c1b::home_c6_exclusive(
        crate::resident::reduce::masked_port::statement_byte(),
        classc,
        claim.terms.len() > n_before_s4,
        &format!("{site:?} weight DS"),
    )
    .or_else(|e| no(V4Site::Statement, e))?;

    if !live {
        p13_record(site, head, pf.c, &g)?;
    }
    ST.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            st.next_round += nk as u64;
            st.claims.push(claim);
        }
    });
    let a_point: Vec<E> = g.iter().chain(r_i).copied().collect();
    let act = EvalClaim { point: a_point, value: pf.c };
    // L5 (RCVTERM) + L6 (MREQCAST/CX-2): the masked final of a built receiver waits for its receiver term (inert off the live form)
    if let (Some(k), Some(rcv), Some(layer)) = (kappa_ds, rcv13_of(site), v4port::current_layer()) {
        match rcv {
            Rcv13::Batch => p13_receivers::record(site, head, layer, &act, k)?,
            Rcv13::Wo | Rcv13::Down if p13_receivers::full_units::form_live_now() && receiver_built(rcv) => {
                p13_receivers::record_unit(site, head, layer, &act, k)?;
            }
            Rcv13::Wo | Rcv13::Down => {
                return no(
                    V4Site::Statement,
                    format!("{NAME_P13_CLEAR_RECEIVER}: raised {site:?} has no built receiver"),
                );
            }
            Rcv13::Unembed => {}
        }
    }
    Ok((act, EvalClaim { point: Vec::new(), value: E::zero() }))
}

// ---- S4_WA: the O_end readers of the masked incoming claims (S4-01 `wo_mm[h]`, S4-04 `down`/`gate`/`wv`) ----

/// The staged receiver value differs from the incoming claim the weight DS ran on.
pub const NAME_S4_INCOMING_VALUE: &str = "s4 staged receiver value differs from the weight DS incoming claim";
/// The weight DS closing has no single weight term to read its `eps` from.
pub const NAME_S4_INCOMING_EPS: &str = "s4 weight DS closing has no single weight term to read eps from";
/// A term of the weight DS closing already covers the `O_end` mask home of the receiver.
pub const NAME_S4_INCOMING_HOME_TWICE: &str = "s4 weight DS closing already covers the O_end mask home";
/// The staged receiver of this weight DS does not close in `O_end`.
pub const NAME_S4_INCOMING_ORACLE: &str = "s4 weight DS receiver does not home in O_end";

/// The C6 site whose masked incoming claim the weight DS at `site` (with its head) consumes.
pub fn s4_site_of(site: Site, head: Option<(usize, usize)>) -> Option<crate::fasr_next::rld::C6ConsumerSite> {
    use crate::fasr_next::rld::C6ConsumerSite as S;
    use crate::skel::mask_slot::{OEND_T39B_HEADS, OEND_T39B_KV_HEADS};
    match (site, head) {
        (Site::Down, None) => Some(S::MlpOutToDownDs),
        (Site::Gate, None) => Some(S::GateToGateDs),
        (Site::Wv, Some((g, n))) if n as u64 == OEND_T39B_KV_HEADS && (g as u64) < n as u64 => Some(S::VToWvDs(g)),
        (Site::Wo, Some((h, n))) if n as u64 == OEND_T39B_HEADS && (h as u64) < n as u64 => Some(S::X2SplitToWoDs(h)),
        _ => None,
    }
}

pub(super) fn s4_incoming(
    site: Site,
    head: Option<(usize, usize)>,
    mu: E,
    c: E,
    nk: usize,
    claim: LinClaim<E>,
) -> Result<LinClaim<E>, Refused> {
    if !mp::statement() {
        return Ok(claim);
    }
    let stmt = mp::statement_byte();
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(claim);
    }
    let Some(cs) = s4_site_of(site, head) else {
        return Ok(claim);
    };
    let layer = crate::fasr_next::rld::s4_layer_or_refuse(stmt, v4port::current_layer(), &format!("{cs:?} weight DS"))
        .map_err(|e| Refused { site: V4Site::Statement, why: e.to_string() })?;
    let Some(layer) = layer else {
        return Ok(claim);
    };
    let Some(r) = crate::fasr_next::rld::s4_take_receiver(layer, cs) else {
        crate::fasr_next::rld::s4_unstaged(stmt, &format!("{cs:?} layer {layer} weight DS"))
            .map_err(|e| Refused { site: V4Site::Statement, why: e.to_string() })?;
        return Ok(claim);
    };
    if r.site.home() != crate::fasr_next::rld::C6Home::OEnd {
        return no(V4Site::Input, format!("{NAME_S4_INCOMING_ORACLE}: {cs:?}"));
    }
    if r.w_hat != mu {
        return no(V4Site::Input, format!("{NAME_S4_INCOMING_VALUE}: {cs:?} layer {layer}"));
    }
    let mut w = claim.terms.iter().filter(|t| t.oracle == ORACLE_MODEL);
    let (Some(wt), None) = (w.next(), w.next()) else {
        return no(V4Site::Input, format!("{NAME_S4_INCOMING_EPS}: {cs:?} layer {layer}"));
    };
    let Some(c_inv) = ark_ff::Field::inverse(&c) else {
        return no(V4Site::Input, format!("{NAME_S4_INCOMING_EPS}: {cs:?} layer {layer}: zero activation final"));
    };
    let eps = wt.coef * c_inv;
    let term = r
        .sigma_receiver_term_oracle(stmt, 0, eps, nk, E::one())
        .or_else(|e| no(V4Site::Input, format!("{e}")))?;
    let hit = |t: &LinTerm<E>| {
        t.oracle == term.oracle && t.offset < term.offset + 4 && t.offset.saturating_add(1u64 << t.log_size.min(63)) > term.offset
    };
    if claim.terms.iter().any(hit) {
        return no(V4Site::Input, format!("{NAME_S4_INCOMING_HOME_TWICE}: {cs:?} layer {layer}"));
    }
    let mut claim = claim;
    claim.terms.push(term);
    S4_OEND_READS.with(|r| r.borrow_mut().insert(cs.o_end_q(layer).unwrap_or(u64::MAX)));
    Ok(claim.canonical())
}

thread_local! {
    /// The `O_end` groups (`q`) the weight DS closings of this proof read (`S4_WA`).
    static S4_OEND_READS: std::cell::RefCell<std::collections::BTreeSet<u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

/// Verifier scope of the S4 thread-local state (P1-5, P0-2). `enter` clears the batch ledger and the `O_end`
/// read ledger of an aborted run and arms the strict switch at exact `0xF6`; `Drop` (every return, `?` and
/// unwind) clears the receiver stage, the batch ledger, the read ledger, the SinkG stage, and disarms the switch.
/// It does NOT clear the receiver stage at `enter`: the wire decoder stages receivers before the model verifier runs.
pub struct S4VerifyScope(());

impl S4VerifyScope {
    pub fn enter(stmt: u8) -> Self {
        S4_OEND_READS.with(|r| r.borrow_mut().clear());
        crate::fasr_next::rld::s4_clear_batch();
        crate::fasr_next::rld::s4_set_strict(zkml_verifier::fasr_next::is_v6zk(stmt));
        Self(())
    }

    /// C6 receivers staged since the last reset (the end check needs `> 0` at exact `0xF6`).
    pub fn s4_staged_count(&self) -> u64 {
        crate::fasr_next::rld::s4_counts().0
    }

    /// C6 receivers taken by their consumers since the last reset (must equal the staged count).
    pub fn s4_taken_count(&self) -> u64 {
        crate::fasr_next::rld::s4_counts().1
    }
}

impl Drop for S4VerifyScope {
    fn drop(&mut self) {
        crate::fasr_next::rld::s4_reset();
        crate::fasr_next::rld::s4_set_strict(false);
        S4_OEND_READS.with(|r| r.borrow_mut().clear());
        super::n3_oend_c1b::sink_g_reset_all();
    }
}

/// Number of `O_end` reads this thread holds (tests and the scope's leftover check).
pub fn s4_oend_reads_len() -> usize {
    S4_OEND_READS.with(|r| r.borrow().len())
}

/// The `splits` band is not covered by every layer (a layer without its `down`, `gate_mm`, `wv_mm[g]` or `wo_mm[h]` read).
pub const NAME_S4_OEND_UNREAD: &str = "s4 O_end weight DS reads do not cover every layer, site and head";

/// `c1b_oend::bind_all` arm of the `splits` band: at exact `0xF6`, when any weight DS read its `O_end` home,
/// all 16 layers x (`down`, `gate_mm`, 8 `wv_mm`, 32 `wo_mm`) = 672 homes must be read; none read is the
/// unstaged state and returns 0. Clears the ledger. Returns the claims added to `Lambda` (always 0: the reads
/// sit in the DS closing claims).
pub(super) fn s4_oend_bind(stmt: u8) -> Result<usize, Refused> {
    use crate::skel::mask_slot::{
        q_splits_head_at, q_splits_mlp_out_to_down, q_v6_gate_to_gate, q_v6_v_to_wv, OEND_T39B_HEADS, OEND_T39B_KV_HEADS, OEND_T39B_LAYERS,
    };
    let seen = S4_OEND_READS.with(|r| std::mem::take(&mut *r.borrow_mut()));
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(0);
    }
    if seen.is_empty() {

        crate::fasr_next::rld::s4_unstaged(stmt, "O_end splits band: 0 of 672 homes read")
            .map_err(|e| Refused { site: V4Site::Statement, why: e.to_string() })?;
        return Ok(0);
    }
    let mut want = std::collections::BTreeSet::new();
    for l in 0..OEND_T39B_LAYERS {
        want.insert(q_splits_mlp_out_to_down(l));
        want.insert(q_v6_gate_to_gate(l));
        (0..OEND_T39B_KV_HEADS).for_each(|g| drop(want.insert(q_v6_v_to_wv(l, g))));
        (0..OEND_T39B_HEADS).for_each(|h| drop(want.insert(q_splits_head_at(l, h))));
    }
    if seen != want {
        return no(V4Site::Statement, format!("{NAME_S4_OEND_UNREAD}: read {} of {}", seen.len(), want.len()));
    }
    Ok(0)
}

// ---- L2 (WDS_RAISE): the raised weight DS (spec 11.6 (d), D10, errata M-4, WDSADD G-b, R-1) ----

/// The 4 receiver classes of a masked part 13 final `A = c + kappa m`: the port batch (`wq`, `wk`,
/// `wv`, `gate`, `up`; RCVTERM, L5), `wo` (MREQCAST, L6), `down` (CX-2, L6), the unembed (head norm, L3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rcv13 {
    Batch,
    Wo,
    Down,
    Unembed,
}

impl Rcv13 {
    fn idx(self) -> usize {
        self as usize
    }
}

/// The receiver class of a raised weight DS site. `None` for the embed gather (public, never raised).
pub fn rcv13_of(site: Site) -> Option<Rcv13> {
    match site {
        Site::Wq | Site::Wk | Site::Wv | Site::Gate | Site::Up => Some(Rcv13::Batch),
        Site::Wo => Some(Rcv13::Wo),
        Site::Down => Some(Rcv13::Down),
        Site::Unembed => Some(Rcv13::Unembed),
        _ => None,
    }
}

/// Receivers built as masked, `[Batch, Wo, Down, Unembed]`. L5 (batch, RCVTERM: `p13_receivers`) and
/// L6 (wo MREQCAST, down CX-2: `full_units`) are live at exact 0xF6; `Unembed` is handled by L3
/// (`head_p312_c1b` Form Z0 + `head_p4_c1b`) and never enters `msc_ds::run`, so slot 3 stays `false`
/// (refusing any hostile `Site::Unembed` call to `msc_ds` by [`NAME_P13_CLEAR_RECEIVER`]).
const RECEIVER_BUILT: [bool; 4] = [true, true, true, false];

const GATE_IN_CLEAR_BRANCH: bool = true;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    pub(super) static GATE_MOVED_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static GATE_OFF_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static RECEIVERS_TEST: std::cell::Cell<Option<[bool; 4]>> = const { std::cell::Cell::new(None) };
}

/// Tests of P2-D: the L7 switch on for this thread, so the gather meets no clear gate at exact 0xF6.
#[cfg(test)]
pub(super) fn set_gate_moved_test(on: bool) {
    GATE_MOVED_TEST.with(|c| c.set(on));
}

fn gate_in_clear_branch() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        if GATE_OFF_TEST.with(|c| c.get()) {
            return false;
        }
        if GATE_MOVED_TEST.with(|c| c.get()) {
            return true;
        }
    }
    GATE_IN_CLEAR_BRANCH
}

fn receiver_built(r: Rcv13) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(t) = RECEIVERS_TEST.with(|c| c.get()) {
        return t[r.idx()];
    }
    RECEIVER_BUILT[r.idx()]
}

/// Public query delegating to `RECEIVER_BUILT` for `site` (P3-5 single source of truth).
pub fn receiver_built_for_site(site: Site) -> bool {
    rcv13_of(site).is_some_and(receiver_built)
}

/// Is the live form of part 13 on at statement byte `stmt`? The part 13 key ([`p13::p13_live`]: exact 0xF6, or
/// 0xF5 once `WdsActFinal` leaves `CLEAR_AT_C1B`) AND the L7 switch [`GATE_IN_CLEAR_BRANCH`]. While the switch is
/// false at this tree, no byte takes the live form: the clear gate, the degree 2 reader and the one-hot check of
/// the gather stay as they were at every byte (0x04, 0xF4, 0xF5, 0xF6).
pub fn form_live_at(stmt: u8) -> bool {
    p13::p13_live(stmt) && gate_in_clear_branch()
}

/// Does the weight DS at `site` run in the raised form at statement byte `stmt`? Every weight DS but the
/// embed gather, where [`form_live_at`] is true.
pub fn wds_raised_at(stmt: u8, site: Site) -> bool {
    !matches!(site, Site::Embed) && form_live_at(stmt)
}

/// The degree table of 1 weight DS of `nk` rounds: all 2, or 2 below the last round and 3 at it
/// (`degree_table(2, nk, [nk - 1])`). Refused by name when the DS has no round.
pub fn weight_degs(nk: usize, raised: bool) -> Result<Vec<usize>, String> {
    if !raised {
        return Ok(vec![2; nk]);
    }
    let t = p13::raised_round(nk).ok_or_else(|| format!("{NAME_ROUNDS}: raised form of 0 rounds"))?;
    crate::skel::msc_prove::degree_table(2, nk, &[t])
}

/// Read the form (b) messages of a statement at a live byte out of the 3 slots a round carries in the
/// wire struct. Round `j` of degree 2 sends `s(0), s(2)` in slots 0 and 2 and 0 in slot 1; the raised
/// round sends `s(0), s(2), s(3)` in slots 0, 1, 2. A nonzero slot 1 at a degree 2 round is a value
/// beyond the table: refused by [`NAME_DEGREE_TABLE`]. (The carrier is interim: the v6 wire owns the exact
/// per-round lengths; the struct and the bytes of every other byte are not touched.)
pub fn wire_rounds(rps: &[[E; 3]], degs: &[usize]) -> Result<Vec<Vec<E>>, &'static str> {
    if rps.len() != degs.len() {
        return Err(NAME_DEGREE_TABLE);
    }
    rps.iter()
        .zip(degs)
        .map(|(rp, &d)| match d {
            2 if rp[1].is_zero() => Ok(vec![rp[0], rp[2]]),
            3 => Ok(vec![rp[0], rp[1], rp[2]]),
            _ => Err(NAME_DEGREE_TABLE),
        })
        .collect()
}

/// The prover's side of [`wire_rounds`]: the messages of a run (`rounds[j]` has `degs[j]` values) in the
/// 3 slots of the wire struct. Refused by name on any length off the table.
pub fn carry_rounds(rounds: &[Vec<E>], degs: &[usize]) -> Result<Vec<[E; 3]>, &'static str> {
    if rounds.len() != degs.len() {
        return Err(NAME_DEGREE_TABLE);
    }
    rounds
        .iter()
        .zip(degs)
        .map(|(r, &d)| match (d, r.as_slice()) {
            (2, &[a, b]) => Ok([a, E::zero(), b]),
            (3, &[a, b, c]) => Ok([a, b, c]),
            _ => Err(NAME_DEGREE_TABLE),
        })
        .collect()
}

/// `kappa(r_t)` of the raised coordinate `t = nk - 1` of a verified DS point `g`; a 0 (or no point) is
/// refused by [`NAME_P13_KAPPA_RAISED`] (probability `2 / |E|` for an honest transcript).
pub fn raised_kappa(g: &[E]) -> Result<E, Refused> {
    match g.last().map(|&y| crate::resident::reduce::masked_arm::kappa(y)).filter(|k| !k.is_zero()) {
        Some(k) => Ok(k),
        None => no(V4Site::Statement, NAME_P13_KAPPA_RAISED),
    }
}

/// M1 to M5 of 1 instance of a weight DS with a degree table (spec 11.6 (d), D10): [`msc::verify_instance_pt`]
/// with round `j` of `degs[j]` values (form (b): `s(0)` and `s(2..=d)`, `s(1)` follows from the running
/// claim), and the closing terms of a raised round from the degree-aware block. `degs` all 2 gives the
/// claim and the point of `verify_instance_pt`. The closing coefficient of the weight term is `eps A`
/// with `A` the wire final (`c` when the DS is not raised). Refused as the proof shape (before any
/// `SC_ROUND` event): a table off `2..=7`, a count of rounds off `k`, a round whose length is not its degree.
/// Written for a ctx made by `MscCtx::resumed` (the port transcript): the late-root mutant is refused.
pub fn verify_instance_pt_d<C: ChallengeField, F: FsChain>(
    ctx: &mut MscCtx<'_, F>,
    sp: &MscSpec<'_, C>,
    pf: &MscProof<C>,
    degs: &[usize],
) -> Option<(LinClaim<C>, Vec<C>)> {
    let shape = sp.k != 0
        && degs.len() == sp.k
        && pf.rounds.len() == sp.k
        && crate::skel::msc_prove::check_degrees(degs).is_ok()
        && pf.rounds.iter().zip(degs).all(|(r, &d)| r.len() == d);
    if !shape || crate::fasr_next::site::late_root6() {
        return msite_reject(MSite::ProofShape);
    }
    let lay = ctx.layout();
    let end = (sp.first_round as u128 + sp.k as u128) * BLOCK_CELLS as u128;
    msite_check(MSite::MscSlot, end <= lay.cells() as u128)?;
    let eps;
    if crate::fasr_next::site::late_mu_t() {
        eps = C::challenge(ctx.chain(), MSC_EPS);
        absorb_ext(ctx.chain(), MSC_MU_T, &[pf.mu_t]);
    } else {
        absorb_ext(ctx.chain(), MSC_MU_T, &[pf.mu_t]);
        eps = C::challenge(ctx.chain(), MSC_EPS);
    }
    let mut expected = eps * sp.mu + pf.mu_t;
    let mut g = Vec::with_capacity(sp.k);
    for rp in &pf.rounds {
        absorb_ext(ctx.chain(), SC_ROUND, rp);
        let mut evals = Vec::with_capacity(rp.len() + 1);
        evals.push(rp[0]);
        evals.push(expected - rp[0]);
        evals.extend_from_slice(&rp[1..]);
        let r = C::challenge(ctx.chain(), SC_CH);
        expected = interp_at(&evals, r)?;
        g.push(r);
    }
    absorb_ext(ctx.chain(), SC_FINALS, &[pf.c]);
    let mut terms = vec![LinTerm {
        oracle: ORACLE_MODEL,
        offset: sp.w_offset,
        log_size: sp.w_log,
        point: (sp.w_point)(&g),
        coef: eps * pf.c,
    }];
    let kc = block_consts::<C>()?;
    for (j, gj) in g.iter().enumerate() {
        let off = lay.base() + BLOCK_CELLS * (sp.first_round + j as u64);
        if degs[j] == 2 {
            terms.extend(block_terms_with(&kc, *gj, off)?);
        } else {
            match crate::skel::msc_prove::raised_block_terms(*gj, degs[j], off, ORACLE_BOUNDARY) {
                Ok(t) => terms.extend(t),
                Err(_) => return msite_reject(MSite::ProofShape),
            }
        }
    }
    Some((LinClaim { terms, value: expected }.canonical(), g))
}

/// The receiver gate of a raised DS: a masked `A` is never handed to a receiver that is not built as masked.
fn receiver_gate(site: Site) -> Result<(), Refused> {
    match rcv13_of(site) {
        Some(r) if receiver_built(r) => Ok(()),
        _ => no(V4Site::Statement, format!("{NAME_P13_CLEAR_RECEIVER}: {site:?}")),
    }
}

/// Is the gather checked as the public gather at statement byte `stmt`? True where part 13 is live: the
/// gather final `c` stays in clear BY NAME (it is the one-hot value of the public ids), never as a secret
/// weight DS final, and its one-hot recompute is not skippable there. False while L7 has not flipped.
pub fn gather_carved_at(stmt: u8) -> bool {
    form_live_at(stmt)
}

/// [`gather_carved_at`] at the byte in force; for the gather's own verifier (`embed_scatter`).
pub fn gather_carved() -> bool {
    gather_carved_at(mp::statement_byte())
}

/// The exact reader of 1 masked instance (E-17): `mu_t`, the rounds, `c`, and
/// nothing after. Bytes after `c` are refused by name: 1 `E` is a weight-side
/// final. In a stream the next field would swallow them; this is the parser
/// of an instance on its own.
pub fn parse_masked_instance(b: &[u8]) -> Result<MatmulReduceProof, Refused> {
    let mut r = Reader::new(b);
    let p = MatmulReduceProof::get_masked(&mut r).map_err(|e| Refused { site: V4Site::Shape, why: format!("masked instance: {e}") })?;
    match r.remaining() {
        0 => Ok(p),
        24 => no(V4Site::Shape, NAME_WEIGHT_FINAL),
        n => no(V4Site::Shape, format!("{NAME_AFTER_C}: {n} bytes")),
    }
}

/// Under MSC the fused head batches do not run (11.6 (d)): each of the 4
/// openings of the half must be the empty one the writer sends.
pub fn fused_is_empty(w: &crate::resident::attn::sound::FusedWeightOpenings) -> Result<(), Refused> {
    for (n, f) in [("wq", &w.wq), ("wo", &w.wo), ("wk", &w.wk), ("wv", &w.wv)] {
        let b = &f.batch.batch;
        if !(b.round_polys.is_empty() && b.f_finals.is_empty() && b.g_finals.is_empty() && f.open.is_empty()) {
            return no(V4Site::Shape, format!("{NAME_FUSED}: {n}"));
        }
    }
    Ok(())
}

/// The part 13 kind of a weight DS and the head count it implies; `Ok(None)` for every other site.
pub(super) fn p13_kind_of(site: Site, head: Option<(usize, usize)>) -> Result<Option<(WdsKind, Option<usize>)>, Refused> {
    let layer = || match v4port::current_layer().and_then(|l| u8::try_from(l).ok()) {
        Some(l) => Ok(l),
        None => no(V4Site::Input, format!("{NAME_P13_SITE}: no layer selected")),
    };
    match (site, head) {
        (Site::Wo, Some((h, n))) if n != 0 && n.is_power_of_two() && h < n && n <= p13::HEADS_RECORD => {
            Ok(Some((WdsKind::Wo { layer: layer()?, head: h as u8 }, Some(n))))
        }
        (Site::Down, None) => Ok(Some((WdsKind::Down { layer: layer()? }, None))),
        (Site::Unembed, None) => Ok(Some((WdsKind::Unembed, None))),
        (Site::Wo | Site::Down | Site::Unembed, _) => no(V4Site::Input, format!("{NAME_P13_SITE}: {site:?} {head:?}")),
        _ => Ok(None),
    }
}

/// `kappa` of a part 13 final: `kappa(Y) = Y (1 - Y)` at the last round challenge `t = r_(k-1)` of
/// the weight DS (errata M-4, CX-4: `kappa_u(Y) = Y (1 - Y)` at the sender's coordinate; `k` is
/// the weight MSC round count). `g` is the point the verifier's own transcript gave
/// (`msc::verify_instance_pt`, after the roots, `challenge_ok`), never a value the caller names.
pub(super) fn p13_kappa(g: &[E]) -> Option<E> {
    g.last().map(|&y| crate::resident::reduce::masked_arm::kappa(y))
}

/// Record the wire final of a part 13 weight DS with its transcript-derived `kappa`. Keyed on the
/// exact byte (`is_v6zk`), never on `base_version` and never on the Part F switch: inert at 0x04,
/// 0xF4, 0xF5 and every other byte. A zero `kappa` is refused by name (M-5).
fn p13_record(site: Site, head: Option<(usize, usize)>, a: E, g: &[E]) -> Result<(), Refused> {
    if !p13::masked_at(mp::statement_byte()) {
        return Ok(());
    }
    let Some((kind, heads)) = p13_kind_of(site, head)? else {
        return Ok(());
    };
    let Some(kappa) = p13_kappa(g).filter(|k| !k.is_zero()) else {
        return no(V4Site::Statement, format!("{NAME_P13_KAPPA}: {kind:?}"));
    };
    P13.with(|p| {
        let mut p = p.borrow_mut();
        if let Some(n) = heads {
            if *p.heads.get_or_insert(n) != n {
                return no(V4Site::Input, format!("{NAME_P13_SITE}: head count {n} after {:?}", p.heads));
            }
        }
        p.finals.push(Rec13 { kind, a, kappa });
        Ok(())
    })
}

/// Tests only: record the final of a verified part 13 weight DS, as `run` does after its C1b check.
/// `g` is the point of the DS the verifier drew (the first `nk` coordinates of the activation claim
/// point). `run` refuses the clear final at exact 0xF6 first (Z1), so the closing algebra is driven here.
#[cfg(all(test, feature = "field_k3"))]
pub(super) fn p13_test_record(site: Site, head: Option<(usize, usize)>, a: E, g: &[E]) -> Result<(), Refused> {
    p13_record(site, head, a, g)
}

pub fn p13_pending() -> Vec<(WdsKind, E)> {
    P13.with(|p| p.borrow().finals.iter().map(|r| (r.kind, r.a)).collect())
}

pub fn p13_kappas() -> Vec<(WdsKind, E)> {
    P13.with(|p| p.borrow().finals.iter().map(|r| (r.kind, r.kappa)).collect())
}

/// A producer unit of the verifier notes the public values of the producer of `kind` (`eps` of its
/// MSC, edge weight, edge power of 2), as it drew them from its own transcript. Inert off 0xF6.
/// The unembed edge is pinned by the statement (1, 0): any other value is refused by name
/// (`UnembedEdge`). A kind noted twice is a census miss. Callable by the verifier modules only.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn p13_note_producer(kind: WdsKind, v: ProducerPublic) -> Result<(), Refused> {
    if !p13::masked_at(mp::statement_byte()) {
        return Ok(());
    }
    if kind == WdsKind::Unembed && !(v.edge == E::one() && v.shift == 0) {
        return no(V4Site::Statement, P13Refusal::UnembedEdge.name());
    }
    P13.with(|p| {
        let mut p = p.borrow_mut();
        if p.producers.iter().any(|(k, _)| *k == kind) {
            return no(V4Site::Statement, P13Refusal::Census.name());
        }
        p.producers.push((kind, v));
        Ok(())
    })
}

pub fn p13_close<O: HomeOpen13<E>>(layers: usize, open: &O) -> Result<(), Refused> {
    let byte = mp::statement_byte();
    let refuse = |r: P13Refusal| no::<()>(V4Site::Statement, r.name());
    if !p13::masked_at(byte) {
        return refuse(P13Refusal::NotV6zkByte);
    }
    let (recs, prods, heads) = P13.with(|p| {
        let p = p.borrow();
        (p.finals.clone(), p.producers.clone(), p.heads.unwrap_or(0))
    });
    let kinds = p13::expected_kinds(layers, heads);
    if recs.len() != kinds.len() {
        return refuse(P13Refusal::Census);
    }
    if prods.is_empty() {
        return no(V4Site::Statement, NAME_P13_PRODUCER);
    }
    if prods.len() != kinds.len() {
        return refuse(P13Refusal::Census);
    }
    let mut finals: Vec<Final13<E>> = Vec::with_capacity(kinds.len());
    for k in &kinds {
        let r: Vec<&Rec13> = recs.iter().filter(|x| x.kind == *k).collect();
        let p: Vec<&ProducerPublic> = prods.iter().filter(|(x, _)| x == k).map(|(_, p)| p).collect();
        let (&[r], &[p]) = (r.as_slice(), p.as_slice()) else {
            return refuse(P13Refusal::Census);
        };
        let (edge, shift) = if *k == WdsKind::Unembed { (E::one(), 0) } else { (p.edge, p.shift) };
        finals.push(Final13 { kind: *k, eps: p.eps, kappa: r.kappa, edge, shift, a: r.a, home: Some(k.home()) });
    }
    // L5: the batch homes of every layer are the census (inert off the live form)
    p13_receivers::census(layers, heads)?;
    let census = HomeCensus::model();
    match p13::verify_part13_masked(&P13In { stmt: byte, layers, heads, finals: &finals, census: &census }, open) {
        Ok(()) => {
            P13.with(|p| p.borrow_mut().closed = true);
            Ok(())
        }
        Err(r) => refuse(r),
    }
}

fn p13_end_body() -> Result<(), Refused> {
    let byte = mp::statement_byte();
    let rcv_total = p13_receivers::recorded_count();

    let rcv = p13_receivers::end();
    let x7_end = crate::skel::x7_place::x7_mu_t_end_check();
    if !p13::masked_at(byte) {
        p13_reset();
        x7_end.map_err(|why| Refused { site: V4Site::Statement, why })?;
        return rcv;
    }
    let (n, closed) = P13.with(|p| {
        let p = p.borrow();
        (p.finals.len(), p.closed)
    });
    p13_reset();
    rcv?;
    x7_end.map_err(|why| Refused { site: V4Site::Statement, why })?;
    if closed {
        return Ok(());
    }

    if form_live_at(byte) && n == 0 && rcv_total > 0 {
        return Ok(());
    }
    let why = if n == 0 {
        P13Refusal::Census.name()
    } else {
        match p13::clear_form_gate(byte, Form13::Clear) {
            Err(r) => r.name(),
            Ok(()) => P13Refusal::ClearForm.name(),
        }
    };
    no(V4Site::Statement, why)
}

pub fn p13_end() -> Result<(), Refused> {
    p13_end_body()
}

/// Production-path end check with census dims (`B6` W4 M-L2): at exact `0xF6` when live L7 receivers
/// are active, requires `Some(layers)` and `Some(heads)`, calls `p13_receivers::census(layers, heads)`
/// BEFORE `p13_receivers::end()` resets state, and checks `rcv_total == layers * expected_homes_live(heads).len()`
/// (`1,328 = 16 x 83` at record). Inert off `0xF6`.
pub fn p13_end_dims(layers: Option<usize>, heads: Option<usize>) -> Result<(), Refused> {
    let byte = mp::statement_byte();
    let live = form_live_at(byte);
    if !live || !zkml_verifier::fasr_next::is_v6zk(byte) {
        return p13_end_body();
    }
    let rcv_total = p13_receivers::recorded_count();
    let (n, closed) = P13.with(|p| {
        let p = p.borrow();
        (p.finals.len(), p.closed)
    });
    // Run exact home census BEFORE `p13_receivers::end()` resets receiver state (never early-return before reset).
    let census_res: Result<(), Refused> = if closed {
        Ok(())
    } else if n == 0 {
        match (layers, heads) {
            (Some(l), Some(h)) if l > 0 && h > 0 => match p13_receivers::census(l, h) {
                Err(e) => Err(e),
                Ok(()) => {
                    let per_layer = p13_receivers::expected_homes_live(h).len();
                    let want = l.saturating_mul(per_layer);
                    if rcv_total != want {
                        no(
                            V4Site::Statement,
                            format!(
                                "{}: recorded {rcv_total} != {want} ({l} x {per_layer})",
                                p13_receivers::NAME_RCV_CENSUS,
                            ),
                        )
                    } else {
                        Ok(())
                    }
                }
            },
            _ => no(V4Site::Statement, p13_receivers::NAME_RCV_CENSUS),
        }
    } else {
        Ok(())
    };
    let rcv = p13_receivers::end();
    let x7_end = crate::skel::x7_place::x7_mu_t_end_check();
    // S4_WA: a staged C6 receiver no consumer read (a dropped reader) is refused by name; inert when none.
    let s4_end = crate::fasr_next::rld::s4_end_check();
    let sink_end = super::n3_oend_c1b::sink_g_end_check();
    // the O_end reads stay for the splits census (s4_oend_bind takes them; the scope clears on exit)
    p13_reset();
    census_res?;
    rcv?;
    x7_end.map_err(|why| Refused { site: V4Site::Statement, why })?;
    s4_end.map_err(|e| Refused { site: V4Site::Statement, why: e.to_string() })?;
    sink_end?;
    if closed || n == 0 {
        return Ok(());
    }
    let why = match p13::clear_form_gate(byte, Form13::Clear) {
        Err(r) => r.name(),
        Ok(()) => P13Refusal::ClearForm.name(),
    };
    no(V4Site::Statement, why)
}

/// L5 (RCVTERM): the batch receiver term of a masked part 13 final.
#[path = "p13_receivers.rs"]
pub mod p13_receivers;
