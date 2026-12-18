use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::matmul::EvalClaim;
use crate::resident::reduce::s401::S401Secret;
use ark_ff::{Field, One, Zero};
use zkml_reduction::fasr_next::msc::{LinClaim, LinTerm, ORACLE_MODEL};
use zkml_reduction::fasr_next::rld::{B1PowMaskedReceiver, C6ConsumerSite, C6MaskedReceiver, X7AtomRole, X7MaskedReceiver};
use zkml_reduction::fasr_next::t39b_plan::{q_head_x_l15_at, q_s401_mat_rs_at, Q_HEAD_X_L15};
#[cfg(test)]
use zkml_reduction::fasr_next::t39b_plan::q_s401_mat_rs;
use zkml_reduction::fasr_next::t39b_specs::NAME_T39B_X7_RECV;
use zkml_reduction::skel::mask_slot::{q_splits_head_at, OEND_T39B_HEADS, OEND_T39B_LAYERS};

type E = crate::goldilocks::Ext;

/// The public view of a note: what a consumer closing reads (no mask).
pub type C6Recv = C6MaskedReceiver<E>;

/// A second note for the same `(layer, site)`.
pub const NAME_C6_DUPLICATE_NOTE: &str = "c6 note: a second note for the same layer and consumer site";

pub const NAME_C6_NOTE_MISSING: &str = "c6 note: exact 0xF6 consumer site has no note (the clear claim is refused)";
/// A note that no consumer read before its layer closed.
pub const NAME_C6_LEFTOVER_NOTE: &str = "c6 note: a note is left unread after its layer";
/// The home of a note is not the home of its consumer site.
pub const NAME_C6_HOME: &str = "c6 note: the home does not match the consumer site";
/// `kappa == 0`: the mask would not enter the claim.
pub const NAME_C6_KAPPA_ZERO: &str = "c6 note: kappa is zero (the mask would not enter the claim)";
/// A layer outside `0..16`.
pub const NAME_C6_LAYER: &str = "c6 note: layer outside 0..16 or not the current layer";
/// The consumer's incoming claim is not the noted claim.
pub const NAME_C6_CLAIM: &str = "c6 note: the consumer's incoming claim is not the noted claim";
/// A noted claim matches no input of its port unit.
pub const NAME_C6_UNMATCHED: &str = "c6 note: the noted claim matches no input of its port unit";
/// The split inputs do not fit the noted claim (kappa, point, head count or head sum).
pub const NAME_C6_SPLIT: &str = "c6 note: the split inputs do not fit the noted claim";
/// Exact `0xF6`: a consumer hook has no current layer.
pub const NAME_C6_NO_LAYER: &str = "c6 note: exact 0xF6 consumer hook has no current layer";
/// The head `x` hand is not the claim the last layer was handed.
pub const NAME_C6_HEADX: &str = "c6 note: the head x hand is not the claim the last layer was handed";
/// Exact `0xF6`: layer 15 got no head `x` hand.
pub const NAME_C6_HEADX_MISSING: &str = "c6 note: exact 0xF6 layer 15 has no head x hand";
/// A bound receiver term has no closing that reads it.
pub const NAME_C6_TERM_ORPHAN: &str = "c6 note: a bound receiver term has no closing";
/// A weight DS closing with 0 or 2 weight terms, or a zero activation final.
pub const NAME_C6_WDS_EPS: &str = "c6 note: the weight DS closing has no single weight term";
/// A weight DS closing that already covers the `O_end` home of its receiver.
pub const NAME_C6_WDS_HOME_TWICE: &str = "c6 note: the weight DS closing already covers the O_end mask home";
/// An X7 read of a site that is not an X7 receiver.
pub const NAME_C6_X7_SITE: &str = "c6 note: the X7 BF16 IP DS reads only X3SplitToMlpOutX7 and HeadXToL15X7";

/// Mask home of a note: a layer `R-S` scalar group (oracle 1) or an `O_end` scalar group (oracle 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C6Home {
    Layer { l: u32, q: u32 },
    OEnd { q: u32 },
}

impl C6Home {
    pub fn q(self) -> u32 {
        match self {
            Self::Layer { q, .. } | Self::OEnd { q } => q,
        }
    }

    /// `O_l` sites name their own layer; `O_end` sites name the fixed `o_end_q` of `(site, layer)`.
    fn check(self, l: u32, site: C6ConsumerSite) -> Result<(), String> {
        use zkml_reduction::fasr_next::rld::C6Home as H;
        let ok = match (site.home(), self) {
            (H::LayerMain, Self::Layer { l: hl, .. }) => hl == l,
            (H::OEnd, Self::OEnd { q }) => site.o_end_q(l) == Some(u64::from(q)),
            _ => false,
        };
        if ok {
            Ok(())
        } else {
            Err(format!("{NAME_C6_HOME}: {site:?} layer {l} home {self:?}"))
        }
    }
}

/// 1 masked incoming claim handed from the RLD prover to 1 consumer site.
pub struct C6ProverNote {
    pub point: Vec<E>,
    /// `s (w(rho) + kap m)`, never the clear `w(rho)`.
    pub w_hat: E,
    /// `s kap`, non-zero.
    pub kappa: E,
    pub home: C6Home,
    pub mask: S401Secret,
}

impl C6ProverNote {
    /// The public view the consumer closing reads (`cast_idx` is not read by any term).
    pub fn receiver(&self, l: u32, site: C6ConsumerSite) -> C6Recv {
        C6MaskedReceiver {
            layer: l,
            site,
            cast_idx: 0,
            point: self.point.clone(),
            w_hat: self.w_hat,
            kappa: self.kappa,
            mask_rs_group: self.home.q(),
        }
    }
}

impl std::fmt::Debug for C6ProverNote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("C6ProverNote")
            .field("point_len", &self.point.len())
            .field("home", &self.home)
            .finish_non_exhaustive()
    }
}

#[derive(Default)]
struct Store {
    notes: BTreeMap<(u32, C6ConsumerSite), C6ProverNote>,
    /// `(layer, place)` of a port unit -> the receivers its closing reads, with the input weight.
    units: BTreeMap<(u32, usize), Vec<(C6Recv, E)>>,
    /// Receivers bound per `(layer, place)`, kept after the take (the shape check counts them).
    unit_counts: BTreeMap<(u32, usize), usize>,
    /// Layer -> the receivers the layer's X7 BF16 IP DS closing reads, with `beta`.
    x7: BTreeMap<u32, Vec<(C6Recv, E)>>,
    /// Layer -> the X7 BF16 receivers bound, for the layer replay.
    x7_replay: BTreeMap<u32, Vec<C6Recv>>,
    /// The receiver of the weight DS that runs next (set before its run, read by its closing).
    wds: Option<C6Recv>,
    /// The head `x` hand, staged by the first (sink) layer.
    head_x: Option<C6ProverNote>,
    /// Layer -> the T39b `L`, `H` and B1 `POW` receivers its X7 families read once.
    x7_rcv: BTreeMap<u32, X7Rcv>,
    /// `(layer, BF16)` -> the T39b receivers 1 X7 closing reads, with the start-claim weights.
    x7_bound: BTreeMap<(u32, bool), X7Bound>,
    /// Layer -> the B1 `POW` incoming claims (the verifier's `T39bX7::claims`), in closing order.
    x7_incoming: BTreeMap<u32, Vec<LinClaim<E>>>,
    /// Layer -> the B1 `POW` receivers noted (each emits 1 incoming claim).
    x7_pow_noted: BTreeMap<u32, usize>,
    /// Layers whose incoming claims were taken.
    x7_inc_taken: std::collections::BTreeSet<u32>,
    /// Layer -> `(oracle, offset, log_size)` of each B1 `POW` column term its X7 closings carry.
    x7_pow_cols: BTreeMap<u32, Vec<(u32, u64, u32)>>,
    /// E5: the score masks `[sm, lo, hi]` of the `(head, block)` whose block hook runs next.
    e5_pend: Option<(usize, usize, E5Masks)>,
    /// E5: `(layer, place)` of a scores_mm unit -> `(head, block, [(q, c_inv s); 3])`.
    e5_units: BTreeMap<(u32, usize), (usize, usize, E5Masks)>,
}

/// The 3 E5 score masks `(q, weight)` of 1 block, order `[sm, lo, hi]` (public values).
pub type E5Masks = [(u32, E); 3];

/// Exact 0xF6 E5: a scores_mm unit noted twice, or a block hook on the masks of another block.
pub const NAME_E5_PROVER_NOTE: &str = "e5 note: scores_mm unit noted twice or masks of another block";

/// Exact 0xF6 E5: stage the score masks of block `b` of head `h` before its block hook runs.
pub fn e5_pend(h: usize, b: usize, masks: E5Masks) {
    STORE.with(|s| s.borrow_mut().e5_pend = Some((h, b, masks)));
}

/// The staged masks of block `b` of head `h`, taken once; `None` when none is staged.
pub fn e5_take_pending(h: usize, b: usize) -> Result<Option<E5Masks>, String> {
    match STORE.with(|s| s.borrow_mut().e5_pend.take()) {
        None => Ok(None),
        Some((hh, bb, m)) if (hh, bb) == (h, b) => Ok(Some(m)),
        Some((hh, bb, _)) => Err(format!("{NAME_E5_PROVER_NOTE}: staged {hh}.{bb}, hook {h}.{b}")),
    }
}

/// Note the weights `[(q, c_inv s); 3]` on the scores_mm unit at `(layer, place)`.
pub fn e5_note_unit(layer: u32, place: usize, h: usize, b: usize, w: E5Masks) -> Result<(), String> {
    STORE.with(|s| match s.borrow_mut().e5_units.entry((layer, place)) {
        std::collections::btree_map::Entry::Occupied(_) => Err(format!("{NAME_E5_PROVER_NOTE}: layer {layer} place {place}")),
        std::collections::btree_map::Entry::Vacant(v) => {
            v.insert((h, b, w));
            Ok(())
        }
    })
}

/// The E5 note of the unit at `(layer, place)`.
pub fn e5_unit(layer: u32, place: usize) -> Option<(usize, usize, E5Masks)> {
    STORE.with(|s| s.borrow().e5_units.get(&(layer, place)).copied())
}

/// Drop the E5 notes of `layer` (its opening is built).
pub fn e5_drop_layer(layer: u32) {
    STORE.with(|s| s.borrow_mut().e5_units.retain(|k, _| k.0 != layer));
}

/// T39b receivers of the X7 IP DS (public values; the masks are read again from the seed on device).
#[derive(Default)]
struct X7Rcv {
    lh: Vec<X7MaskedReceiver<E>>,
    pow: Vec<B1PowMaskedReceiver<E>>,
}

#[derive(Default)]
struct X7Bound {
    lh: Vec<(X7MaskedReceiver<E>, E)>,
    pow: Vec<(B1PowMaskedReceiver<E>, E)>,
}

thread_local! {
    static STORE: RefCell<Store> = RefCell::new(Store::default());
}

fn reset() {
    // Dropping the old store zeroes every mask (S401Secret).
    STORE.with(|s| {
        if let Ok(mut g) = s.try_borrow_mut() {
            *g = Store::default();
        }
    });
}

/// RAII scope of 1 proof: the store is empty at entry and is emptied on every exit (also on unwind).
pub struct C6NoteScope(());

impl C6NoteScope {
    pub fn enter() -> Self {
        reset();
        Self(())
    }
}

impl Drop for C6NoteScope {
    fn drop(&mut self) {
        reset();
    }
}

/// Start of 1 proof (`msc_route::begin`): no note, term or count of an earlier proof on this thread.
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
pub(crate) fn c6_begin_proof() {
    reset();
}

fn v6(stmt: u8) -> bool {
    zkml_verifier::fasr_next::is_v6zk(stmt)
}

/// The statement byte the prover hooks read (the byte `s401` reads).
pub(crate) fn c6_stmt() -> u8 {
    zkml_reduction::skel::mask_slot::active_oend_stmt_byte()
}

/// The layer the driver proves (`msc_route` current layer); `None` without the skel prover.
pub(crate) fn c6_cur_layer() -> Option<u32> {
    #[cfg(feature = "skel")]
    {
        crate::skel::msc_route::cur_layer_raw()
    }
    #[cfg(not(feature = "skel"))]
    {
        None
    }
}

/// `None` is inert, except at exact `0xF6` where it is [`NAME_C6_NO_LAYER`].
pub(crate) fn c6_layer_or_refuse(stmt: u8, layer: Option<u32>, what: &str) -> Result<Option<u32>, String> {
    if layer.is_none() && v6(stmt) {
        return Err(format!("{NAME_C6_NO_LAYER}: {what}"));
    }
    Ok(layer)
}

/// B6: the scale `s = 2^-wide_frac` of an RLD output.
pub fn c6_scale(wide_frac: u32) -> E {
    zkml_reduction::fasr_next::requant::pow2::<E>(-i64::from(wide_frac))
}

/// B6: the note fields `(s hat, s kap)` of an RLD output `hat = w(rho) + kap m` at `s = 2^-wide_frac`.
pub fn c6_scaled(hat: E, kap: E, wide_frac: u32) -> (E, E) {
    let s = c6_scale(wide_frac);
    (s * hat, s * kap)
}

/// Note the masked claim of `(l, site)`. Refused by name: a layer `>= 16`, `kappa == 0`, a home that is not
/// the site's home, and a second note of the same key. The refused note is dropped (its mask zeroed).
pub(crate) fn c6_note(l: u32, site: C6ConsumerSite, note: C6ProverNote) -> Result<(), String> {
    if u64::from(l) >= OEND_T39B_LAYERS {
        return Err(format!("{NAME_C6_LAYER}: {site:?} layer {l}"));
    }
    if note.kappa.is_zero() {
        return Err(format!("{NAME_C6_KAPPA_ZERO}: {site:?} layer {l}"));
    }
    note.home.check(l, site)?;
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        if s.notes.contains_key(&(l, site)) {
            return Err(format!("{NAME_C6_DUPLICATE_NOTE}: {site:?} layer {l}"));
        }
        s.notes.insert((l, site), note);
        Ok(())
    })
}

/// Take (and so read once) the note of `(l, site)`.
pub(crate) fn c6_take(l: u32, site: C6ConsumerSite) -> Option<C6ProverNote> {
    STORE.with(|s| s.borrow_mut().notes.remove(&(l, site)))
}

/// [`c6_take`] for a consumer at exact `0xF6`: a missing note is [`NAME_C6_NOTE_MISSING`].
pub(crate) fn c6_take_checked(l: u32, site: C6ConsumerSite) -> Result<C6ProverNote, String> {
    c6_take(l, site).ok_or_else(|| format!("{NAME_C6_NOTE_MISSING}: {site:?} layer {l}"))
}

/// Layer close: a note, a head hand or a pending weight DS receiver of layer `l` that no consumer read is
/// [`NAME_C6_LEFTOVER_NOTE`]. The leftovers are dropped either way (masks zeroed).
pub(crate) fn c6_check_consumed(l: u32) -> Result<(), String> {
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let left: Vec<(u32, C6ConsumerSite)> = s.notes.keys().copied().filter(|k| k.0 == l).collect();
        for k in &left {
            s.notes.remove(k);
        }
        let q_head = q_head_x_l15_at(c6_stmt());
        let hand = s.head_x.as_ref().is_some_and(|h| {
            h.home == C6Home::Layer { l, q: q_head } || h.home == C6Home::Layer { l, q: Q_HEAD_X_L15 }
        });
        if hand {
            s.head_x = None;
        }
        let wds = s.wds.as_ref().is_some_and(|r| r.layer == l);
        if wds {
            s.wds = None;
        }
        match (left.first(), hand, wds) {
            (Some(&(_, site)), _, _) => Err(format!("{NAME_C6_LEFTOVER_NOTE}: {} on layer {l}, first {site:?}", left.len())),
            (None, true, _) => Err(format!("{NAME_C6_LEFTOVER_NOTE}: the head x hand of layer {l}")),
            (None, false, true) => Err(format!("{NAME_C6_LEFTOVER_NOTE}: a weight DS receiver of layer {l}")),
            (None, false, false) => Ok(()),
        }
    })
}

/// Number of notes on this thread (tests, scope checks).
pub fn c6_len() -> usize {
    STORE.with(|s| s.borrow().notes.len())
}

pub(crate) fn c6_lin_term(stmt: u8, log_n: u32, r: &C6Recv, eps: E, n: usize, w: E) -> Result<LinTerm<E>, String> {
    r.sigma_receiver_term_oracle(stmt, log_n, eps, n, w).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// S4-01 splits (prover twins of `C6MaskedReceiver::split_x3` / `split_x2`).
// ---------------------------------------------------------------------------

/// `X3` split at exact `0xF6`: takes the `X3SplitToX2Batch` note (the RLD23 `X3` claim, mask
/// `m_{X3,x2} + m_{X3,m_c}`) and notes its 2 branches: `x2_batch` gets `w_hat - m_at` with mask
/// `m_{X3,x2}` at the note's home; the `X7` IP DS gets `m_at` with mask `m_{X3,m_c}` at `q_s401_mat_rs(l)`.
/// `kappa_mc` and `mask_mc` are the `s401` context the split ran with. Inert off `0xF6`.
pub(crate) fn c6_split_x3_at(
    stmt: u8,
    layer: Option<u32>,
    wide: &EvalClaim<E>,
    m_at: &EvalClaim<E>,
    kappa_mc: E,
    mask_mc: &S401Secret,
) -> Result<(), String> {
    if !v6(stmt) {
        return Ok(());
    }
    let Some(l) = c6_layer_or_refuse(stmt, layer, "X3 split")? else { return Ok(()) };
    let note = c6_take_checked(l, C6ConsumerSite::X3SplitToX2Batch)?;
    if note.point != wide.point || note.w_hat != wide.value {
        return Err(format!("{NAME_C6_CLAIM}: X3 layer {l}"));
    }
    if note.kappa != kappa_mc || m_at.point != wide.point {
        return Err(format!("{NAME_C6_SPLIT}: X3 layer {l}: kappa (scale s) or point of the split context"));
    }
    let x2 = C6ProverNote {
        point: note.point.clone(),
        w_hat: note.w_hat - m_at.value,
        kappa: note.kappa,
        home: note.home,
        mask: S401Secret::new(note.mask.get() - mask_mc.get()),
    };
    let mc = C6ProverNote {
        point: note.point.clone(),
        w_hat: m_at.value,
        kappa: note.kappa,
        home: C6Home::Layer { l, q: q_s401_mat_rs_at(stmt, l as usize) },
        mask: S401Secret::new(mask_mc.get()),
    };
    drop(note);
    c6_note(l, C6ConsumerSite::X3SplitToX2Batch, x2)?;
    c6_note(l, C6ConsumerSite::X3SplitToMlpOutX7, mc)
}

/// `X2` split at exact `0xF6`: takes the `X2SplitToXBatch` note (mask `m_{X2,O_l} + sum_h m_{X2,h}`) and
/// notes `x_batch` (`w_hat - attn_at`, mask `m_{X2,O_l}`) and the 32 `wo_mm[h]` readers (`head_ats[h]`,
/// mask `m_{X2,h}` at `O_end` `q = 32 l + h`). Refuses a head count other than 32 and a head sum that is
/// not `attn_at`. Inert off `0xF6`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn c6_split_x2_at(
    stmt: u8,
    layer: Option<u32>,
    wide: &EvalClaim<E>,
    attn_at: &EvalClaim<E>,
    head_ats: &[E],
    kappa_h: E,
    masks: &[S401Secret],
) -> Result<(), String> {
    if !v6(stmt) {
        return Ok(());
    }
    let Some(l) = c6_layer_or_refuse(stmt, layer, "X2 split")? else { return Ok(()) };
    let note = c6_take_checked(l, C6ConsumerSite::X2SplitToXBatch)?;
    if note.point != wide.point || note.w_hat != wide.value {
        return Err(format!("{NAME_C6_CLAIM}: X2 layer {l}"));
    }
    if note.kappa != kappa_h || attn_at.point != wide.point {
        return Err(format!("{NAME_C6_SPLIT}: X2 layer {l}: kappa (scale s) or point of the split context"));
    }
    if head_ats.len() != OEND_T39B_HEADS as usize || masks.len() != head_ats.len() {
        return Err(format!("{NAME_C6_SPLIT}: X2 layer {l}: {} head_ats, {} masks", head_ats.len(), masks.len()));
    }
    if head_ats.iter().fold(E::zero(), |a, &v| a + v) != attn_at.value {
        return Err(format!("{NAME_C6_SPLIT}: X2 layer {l}: the head sum is not attn_at"));
    }
    let mut rest = S401Secret::new(note.mask.get());
    for m in masks {
        rest = S401Secret::new(rest.get() - m.get());
    }
    let x = C6ProverNote { point: note.point.clone(), w_hat: note.w_hat - attn_at.value, kappa: note.kappa, home: note.home, mask: rest };
    let point = note.point.clone();
    let kappa = note.kappa;
    drop(note);
    c6_note(l, C6ConsumerSite::X2SplitToXBatch, x)?;
    for (h, (&v, m)) in head_ats.iter().zip(masks).enumerate() {
        let q = q_splits_head_at(u64::from(l), h as u64) as u32;
        let head = C6ProverNote { point: point.clone(), w_hat: v, kappa, home: C6Home::OEnd { q }, mask: S401Secret::new(m.get()) };
        c6_note(l, C6ConsumerSite::X2SplitToWoDs(h), head)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Port units (`O_l`): batch, rowscale, hadamard, rope and mm units.
// ---------------------------------------------------------------------------

/// The C6 site the port unit `dest` reads; `idx` is its head (or kv group) index among the units of
/// that name in the layer.
pub fn c6_unit_site(dest: &str, idx: usize) -> Option<C6ConsumerSite> {
    use C6ConsumerSite as S;
    match dest {
        "x2_batch" => Some(S::X3SplitToX2Batch),
        "x_batch" => Some(S::X2SplitToXBatch),
        "n1_norm" => Some(S::N1ToN1Norm),
        "normed_wide_join" | "mlp_norm" => Some(S::NormedToNormedJoinOrNorm),
        "swiglu" => Some(S::HToSwiglu),
        "q_rope" => Some(S::QToQRope(idx)),
        "k_rope" => Some(S::KToKRope(idx)),
        "av_mm" => Some(S::ReqWoZToAvMm(idx)),
        _ => None,
    }
}

/// The `NORMED` note goes to `normed_wide_join` when it runs, else to `mlp_norm`: either unit may read it,
/// a unit whose inputs do not hold it leaves it for the other, and the layer close refuses it unread.
fn either_reader(site: C6ConsumerSite) -> bool {
    matches!(site, C6ConsumerSite::NormedToNormedJoinOrNorm)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn c6_bind_unit_at(
    stmt: u8,
    layer: u32,
    place: usize,
    dest: &str,
    idx: usize,
    inputs: &[(E, E)],
    points: Option<&[&[E]]>,
) -> Result<usize, String> {
    if !v6(stmt) {
        return Ok(0);
    }
    let Some(site) = c6_unit_site(dest, idx) else { return Ok(0) };
    let note = if either_reader(site) {
        match c6_take(layer, site) {
            Some(n) => n,
            None => return Ok(0),
        }
    } else {
        c6_take_checked(layer, site)?
    };
    let at = |i: usize| match points {
        None => true,
        Some(p) => p.get(i).is_some_and(|pt| *pt == note.point.as_slice()),
    };
    let Some(i) = (0..inputs.len()).find(|&i| inputs[i].0 == note.w_hat && at(i)) else {
        if either_reader(site) {
            c6_note(layer, site, note)?;
            return Ok(0);
        }
        return Err(format!("{NAME_C6_UNMATCHED}: {site:?} layer {layer} unit {dest} place {place}"));
    };
    let r = note.receiver(layer, site);
    drop(note);
    let w = inputs[i].1;
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        s.units.entry((layer, place)).or_default().push((r, w));
        *s.unit_counts.entry((layer, place)).or_default() += 1;
    });
    Ok(1)
}

/// [`c6_bind_unit_at`] at the prover's statement byte.
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
pub(crate) fn c6_bind_unit(layer: u32, place: usize, dest: &str, idx: usize, inputs: &[(E, E)]) -> Result<usize, String> {
    c6_bind_unit_at(c6_stmt(), layer, place, dest, idx, inputs, None)
}

/// A unit with 1 input claim (rope, hadamard, mm): true when its claim is a masked C6 claim.
#[cfg_attr(not(all(feature = "cuda_kernels", feature = "skel")), allow(dead_code))]
pub(crate) fn c6_unit_input(layer: u32, place: usize, dest: &str, idx: usize, claim: &EvalClaim<E>) -> Result<bool, String> {
    let pts = [claim.point.as_slice()];
    Ok(c6_bind_unit_at(c6_stmt(), layer, place, dest, idx, &[(claim.value, E::one())], Some(&pts[..]))? > 0)
}

/// Receivers bound at `(layer, place)`, also after the closing took them.
pub(crate) fn c6_unit_term_count(layer: u32, place: usize) -> usize {
    STORE.with(|s| s.borrow().unit_counts.get(&(layer, place)).copied().unwrap_or(0))
}

/// The terms of the closing at `(layer, place)` (`k` rounds, batch challenge `eps`); taken once.
pub(crate) fn c6_unit_lin_terms(stmt: u8, log_n: u32, layer: u32, place: usize, eps: E, k: usize) -> Result<Vec<LinTerm<E>>, String> {
    let rs = STORE.with(|s| s.borrow_mut().units.remove(&(layer, place)).unwrap_or_default());
    rs.iter().map(|(r, w)| c6_lin_term(stmt, log_n, r, eps, k, *w)).collect()
}

/// Layer close: every bound unit and X7 term of `layer` was read by a closing.
pub(crate) fn c6_check_terms_drained(layer: u32) -> Result<(), String> {
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let units: Vec<(u32, usize)> = s.units.keys().copied().filter(|k| k.0 == layer).collect();
        for k in &units {
            s.units.remove(k);
        }
        let x7 = s.x7.remove(&layer).is_some_and(|v| !v.is_empty());
        match (units.first(), x7) {
            (Some(&(_, place)), _) => Err(format!("{NAME_C6_TERM_ORPHAN}: layer {layer} unit place {place}")),
            (None, true) => Err(format!("{NAME_C6_TERM_ORPHAN}: layer {layer} X7 BF16 IP DS")),
            (None, false) => Ok(()),
        }
    })
}

// ---------------------------------------------------------------------------
// Weight DS (`O_end`): down, gate_mm, wv_mm[g], wo_mm[h].
// ---------------------------------------------------------------------------

/// Before the weight DS of C6 site `ws = (layer, site)` runs: take its note and keep the receiver for its
/// closing. Returns the masked input claim the run must discharge. `cur` is the driver's layer. Inert off
/// `0xF6` and for every other weight DS (`ws == None`).
pub(crate) fn c6_weight_ds_in_at(stmt: u8, ws: Option<(u32, C6ConsumerSite)>, cur: Option<u32>) -> Result<Option<E>, String> {
    if !v6(stmt) {
        return Ok(None);
    }
    let Some((l, site)) = ws else { return Ok(None) };
    if cur.is_some_and(|c| c != l) {
        return Err(format!("{NAME_C6_LAYER}: {site:?} weight slot of layer {l}, current layer {cur:?}"));
    }
    let note = c6_take_checked(l, site)?;
    let r = note.receiver(l, site);
    let w_hat = note.w_hat;
    drop(note);
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        if s.wds.is_some() {
            return Err(format!("{NAME_C6_DUPLICATE_NOTE}: a weight DS receiver is pending at {site:?} layer {l}"));
        }
        s.wds = Some(r);
        Ok(Some(w_hat))
    })
}

/// Is a weight DS receiver taken by [`c6_weight_ds_in_at`] and not yet closed?
pub(crate) fn c6_weight_ds_pending() -> bool {
    STORE.with(|s| s.borrow().wds.is_some())
}

pub(crate) fn c6_weight_ds_close(stmt: u8, claim: LinClaim<E>, c: E, nk: usize) -> Result<LinClaim<E>, String> {
    let Some(r) = STORE.with(|s| s.borrow_mut().wds.take()) else { return Ok(claim) };
    if oend_claimchk_on() {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
        let taken = crate::gpu_ntt::take_msc_last_taken();
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        let taken = None;
        let k = c6_target_kind(taken, r.w_hat);
        let class = c6_site_class(r.site);
        TGT_DIAG.with(|d| d.borrow_mut().entry(class).or_insert([0; 4])[k] += 1);
    }
    let mut ws = claim.terms.iter().filter(|t| t.oracle == ORACLE_MODEL);
    let (Some(wt), None) = (ws.next(), ws.next()) else {
        return Err(format!("{NAME_C6_WDS_EPS}: {:?} layer {}", r.site, r.layer));
    };
    let Some(c_inv) = c.inverse() else {
        return Err(format!("{NAME_C6_WDS_EPS}: {:?} layer {}: zero activation final", r.site, r.layer));
    };
    let term = c6_lin_term(stmt, 0, &r, wt.coef * c_inv, nk, E::one())?;
    let hit = |t: &LinTerm<E>| {
        t.oracle == term.oracle && t.offset < term.offset + 4 && t.offset.saturating_add(1u64 << t.log_size.min(63)) > term.offset
    };
    if claim.terms.iter().any(hit) {
        return Err(format!("{NAME_C6_WDS_HOME_TWICE}: {:?} layer {}", r.site, r.layer));
    }
    let mut claim = claim;
    claim.terms.push(term);
    Ok(claim.canonical())
}

thread_local! {
    /// Diag `ZKML_OEND_CLAIMCHK`: per C6 weight DS class, `[target = note w_hat, no target, another
    /// target, no run seen]`. Counts of public values only.
    static TGT_DIAG: RefCell<BTreeMap<&'static str, [usize; 4]>> = const { RefCell::new(BTreeMap::new()) };
}

/// Named refusal: the `O_end` claim diag on a row that is not a DEV row (never on a row of record).
pub const NAME_OEND_CLAIMCHK_NOT_DEV: &str = "OEND_CLAIMCHK_NEEDS_DEV_ROW: ZKML_OEND_CLAIMCHK=1 needs DEV_ROW=1";

/// The gate of the `O_end` claim diag: off unless `flag == "1"`; on only with `dev_row == "1"`.
pub fn oend_claimchk_gate(flag: Option<&str>, dev_row: Option<&str>) -> Result<bool, &'static str> {
    match (flag, dev_row) {
        (Some("1"), Some("1")) => Ok(true),
        (Some("1"), _) => Err(NAME_OEND_CLAIMCHK_NOT_DEV),
        _ => Ok(false),
    }
}

pub fn oend_claimchk_on() -> bool {
    let (f, d) = (std::env::var("ZKML_OEND_CLAIMCHK").ok(), std::env::var("DEV_ROW").ok());
    match oend_claimchk_gate(f.as_deref(), d.as_deref()) {
        Ok(on) => on,
        Err(_) => panic!("OEND_CLAIMCHK_NEEDS_DEV_ROW: ZKML_OEND_CLAIMCHK=1 needs DEV_ROW=1"), // 1TO1-PANIC-OK: fail-closed
    }
}

/// The weight DS class of a C6 site (`wo`, `down`, `gate`, `wv`, else `other`).
pub(crate) fn c6_site_class(site: C6ConsumerSite) -> &'static str {
    match site {
        C6ConsumerSite::X2SplitToWoDs(_) => "wo",
        C6ConsumerSite::MlpOutToDownDs => "down",
        C6ConsumerSite::GateToGateDs => "gate",
        C6ConsumerSite::VToWvDs(_) => "wv",
        _ => "other",
    }
}

/// 0: the last masked run took the note's `w_hat`; 1: it ran untargeted; 2: another target; 3: no run.
pub(crate) fn c6_target_kind(taken: Option<Option<E>>, w_hat: E) -> usize {
    match taken {
        Some(Some(a)) if a == w_hat => 0,
        Some(None) => 1,
        Some(Some(_)) => 2,
        None => 3,
    }
}

/// Diag `ZKML_OEND_CLAIMCHK`: the per-class target counts since the last take (cleared here).
pub fn c6_target_diag_take() -> BTreeMap<&'static str, [usize; 4]> {
    TGT_DIAG.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

// ---------------------------------------------------------------------------
// X7 BF16 IP DS (`O_l`): the `mlp.out` branch of the X3 split and the head `x` hand.
// ---------------------------------------------------------------------------

/// The X7 BF16 IP DS of layer `l` reads the note of `site` for its cast member with claim value `y` and
/// start-claim weight `w` (`eps[cast] e4 2^f`, or `eps[cast] e4` where the SiLU gate drops `2^f`).
/// `X3SplitToMlpOutX7` is required at `0xF6`; `HeadXToL15X7` is read when present (the sink layer). Returns
/// true when a receiver was bound. Inert off `0xF6`.
pub(crate) fn c6_x7_read_at(stmt: u8, l: u32, site: C6ConsumerSite, y: E, w: E) -> Result<bool, String> {
    if !v6(stmt) {
        return Ok(false);
    }
    let note = match site {
        C6ConsumerSite::X3SplitToMlpOutX7 => c6_take_checked(l, site)?,
        C6ConsumerSite::HeadXToL15X7 => match c6_take(l, site) {
            Some(n) => n,
            None => return Ok(false),
        },
        _ => return Err(format!("{NAME_C6_X7_SITE}: {site:?}")),
    };
    if note.w_hat != y || w.is_zero() {
        return Err(format!("{NAME_C6_CLAIM}: {site:?} layer {l} X7 member"));
    }
    let r = note.receiver(l, site);
    drop(note);
    STORE.with(|s| s.borrow_mut().x7.entry(l).or_default().push((r, w)));
    Ok(true)
}

/// [`c6_x7_read_at`] at the prover's statement byte.
pub(crate) fn c6_x7_read(l: u32, site: C6ConsumerSite, y: E, w: E) -> Result<bool, String> {
    c6_x7_read_at(c6_stmt(), l, site, y, w)
}

/// [`c6_x7_read`] for the X7 BF16 IP DS of layer `l`: the bound receiver's device offset `(q, w kappa)`
/// on the layer's R-S group, or `None` when nothing was read. A copy is kept for the layer replay.
pub(crate) fn c6_x7_read_offset(l: u32, site: C6ConsumerSite, y: E, w: E) -> Result<Option<(u32, E)>, String> {
    if !c6_x7_read(l, site, y, w)? {
        return Ok(None);
    }
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let Some((r, _)) = s.x7.get(&l).and_then(|v| v.last()).cloned() else {
            return Err(format!("{NAME_C6_X7_SITE}: {site:?} layer {l} read without a receiver"));
        };
        if r.site.home() != zkml_reduction::fasr_next::rld::C6Home::LayerMain {
            return Err(format!("{NAME_C6_X7_SITE}: {site:?} layer {l} home is not the layer oracle"));
        }
        let c = w * r.kappa;
        if c.is_zero() {
            return Err(format!("{NAME_C6_KAPPA_ZERO}: {site:?} X7 offset layer {l}"));
        }
        let q = r.mask_rs_group;
        s.x7_replay.entry(l).or_default().push(r);
        Ok(Some((q, c)))
    })
}

/// The X7 BF16 receivers [`c6_x7_read_offset`] bound for layer `l`, taken once (the prover's layer
/// replay stages them on its verifier thread).
pub(crate) fn take_x7_replay_receivers(l: u32) -> Vec<C6Recv> {
    STORE.with(|s| s.borrow_mut().x7_replay.remove(&l).unwrap_or_default())
}

pub(crate) fn c6_x7_lin_terms(stmt: u8, log_n: u32, l: u32, eps_p: E, k_p: usize) -> Result<Vec<LinTerm<E>>, String> {
    let rs = STORE.with(|s| s.borrow_mut().x7.remove(&l).unwrap_or_default());
    rs.iter().map(|(r, w)| c6_lin_term(stmt, log_n, r, eps_p, k_p, *w)).collect()
}

// ---------------------------------------------------------------------------
// T39b X7 receivers: the RLD `L`, `H` and B1 `POW` atoms each X7 family reads once.
// ---------------------------------------------------------------------------

/// Note the T39b X7 receivers of 1 verified RLD unit of layer `l`. Refused by name: a layer outside
/// `0..16` or not `l`, `kappa == 0`, and a second receiver of the same `(cast, role)`.
#[cfg_attr(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel")), allow(dead_code))]
pub(crate) fn x7_note_receivers(l: u32, lh: &[X7MaskedReceiver<E>], pow: &[B1PowMaskedReceiver<E>]) -> Result<(), String> {
    if u64::from(l) >= OEND_T39B_LAYERS || lh.iter().any(|r| r.layer != l) || pow.iter().any(|r| r.layer != l) {
        return Err(format!("{NAME_T39B_X7_RECV}: receivers of a layer other than {l}"));
    }
    if lh.iter().any(|r| r.kappa.is_zero()) || pow.iter().any(|r| r.kappa.is_zero()) {
        return Err(format!("{NAME_C6_KAPPA_ZERO}: X7 receiver layer {l}"));
    }
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let e = s.x7_rcv.entry(l).or_default();
        for r in lh {
            if e.lh.iter().any(|x| (x.cast_idx, x.role) == (r.cast_idx, r.role)) {
                return Err(format!("{NAME_T39B_X7_RECV}: a second {:?} receiver of cast {} layer {l}", r.role, r.cast_idx));
            }
            e.lh.push(r.clone());
        }
        for r in pow {
            if e.pow.iter().any(|x| x.cast_idx == r.cast_idx) {
                return Err(format!("{NAME_T39B_X7_RECV}: a second POW receiver of cast {} layer {l}", r.cast_idx));
            }
            e.pow.push(r.clone());
        }
        *s.x7_pow_noted.entry(l).or_default() += pow.len();
        Ok(())
    })
}

#[cfg_attr(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel")), allow(dead_code))]
pub(crate) fn x7_take_family(l: u32, bf16: bool, fam: &[usize], b1: &[bool], eps: &[E], (e1, e2): (E, E)) -> Result<Vec<(u32, E)>, String> {
    let bad = |why: String| format!("{NAME_T39B_X7_RECV}: {why} layer {l}");
    let mut seen = fam.to_vec();
    seen.sort_unstable();
    if fam.is_empty() || seen.windows(2).any(|w| w[0] == w[1]) {
        return Err(bad(format!("X7 family of {} casts with a repeat", fam.len())));
    }
    STORE.with(|s| {
        let mut g = s.borrow_mut();
        let st = &mut *g;
        if st.x7_bound.contains_key(&(l, bf16)) {
            return Err(bad(format!("X7 family (BF16 {bf16}) bound twice")));
        }
        let rcv = st.x7_rcv.entry(l).or_default();
        let (mut lh, mut pow) = (Vec::new(), Vec::new());
        for &i in fam {
            let (Some(&ei), Some(&is_b1)) = (eps.get(i), b1.get(i)) else {
                return Err(bad(format!("cast {i} has no family weight or form")));
            };
            if ei.is_zero() || (ei * e1).is_zero() || (is_b1 && (ei * e2).is_zero()) {
                return Err(bad(format!("cast {i} has a zero X7 weight")));
            }
            for (role, w) in [(X7AtomRole::CastL, ei), (X7AtomRole::CastH, ei * e1)] {
                let mut it = rcv.lh.iter().enumerate().filter(|(_, r)| r.cast_idx == i && r.role == role);
                let (Some((k, _)), None) = (it.next(), it.next()) else {
                    return Err(bad(format!("cast {i} needs 1 {role:?} receiver")));
                };
                lh.push((k, w));
            }
            let ks: Vec<usize> = rcv.pow.iter().enumerate().filter(|(_, r)| r.cast_idx == i).map(|(k, _)| k).collect();
            if ks.len() != usize::from(is_b1) {
                return Err(bad(format!("cast {i} of B1 form {is_b1} has {} POW receivers", ks.len())));
            }
            pow.extend(ks.into_iter().map(|k| (k, ei * e2)));
        }
        let b = X7Bound {
            lh: lh.iter().map(|&(k, w)| (rcv.lh[k].clone(), w)).collect(),
            pow: pow.iter().map(|&(k, w)| (rcv.pow[k].clone(), w)).collect(),
        };
        let mut ks: Vec<usize> = lh.iter().map(|x| x.0).collect();
        ks.sort_unstable();
        for k in ks.into_iter().rev() {
            rcv.lh.remove(k);
        }
        let mut ks: Vec<usize> = pow.iter().map(|x| x.0).collect();
        ks.sort_unstable();
        for k in ks.into_iter().rev() {
            rcv.pow.remove(k);
        }
        let mut dev: Vec<(u32, E)> = b.lh.iter().map(|(r, w)| (r.mask_rs_group, *w * r.kappa)).collect();
        dev.extend(b.pow.iter().map(|(r, w)| (r.mask_rs_group, *w * r.kappa)));
        if dev.iter().any(|(_, c)| c.is_zero()) {
            return Err(bad("X7 offset coefficient w kappa is zero".into()));
        }
        st.x7_bound.insert((l, bf16), b);
        Ok(dev)
    })
}

/// `alpha sum w hat` over the `POW` receivers bound to `(l, bf16)`, `alpha = eps_p 2^-k_p`: the
/// closing value shift of the B1 `R-E5` route.
#[cfg_attr(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel")), allow(dead_code))]
pub(crate) fn x7_t39b_shift(l: u32, bf16: bool, eps_p: E, k_p: usize) -> Result<E, String> {
    let alpha = eps_p * zkml_reduction::fasr_next::requant::pow2::<E>(-(k_p as i64));
    if alpha.is_zero() {
        return Err(format!("{NAME_T39B_X7_RECV}: zero X7 alpha layer {l}"));
    }
    STORE.with(|s| {
        let s = s.borrow();
        let b = s.x7_bound.get(&(l, bf16)).ok_or_else(|| format!("{NAME_T39B_X7_RECV}: X7 family (BF16 {bf16}) not bound layer {l}"))?;
        Ok(b.pow.iter().fold(E::zero(), |a, (r, w)| a + alpha * *w * r.hat))
    })
}

#[cfg_attr(not(feature = "skel"), allow(dead_code))]
pub(crate) fn x7_t39b_lin_terms(log_n: u32, l: u32, bf16: bool, eps_p: E, k_p: usize) -> Result<Vec<LinTerm<E>>, String> {
    let Some(b) = STORE.with(|s| s.borrow_mut().x7_bound.remove(&(l, bf16))) else {
        return Ok(Vec::new());
    };
    let alpha = eps_p * zkml_reduction::fasr_next::requant::pow2::<E>(-(k_p as i64));
    let mut out = Vec::with_capacity(b.lh.len() + b.pow.len());
    for (r, w) in &b.lh {
        let t = r.sigma_receiver_term(log_n, eps_p, k_p, *w);
        out.push(t.map_err(|e| format!("{NAME_T39B_X7_RECV}: {:?} cast {} layer {l}: {e:?}", r.role, r.cast_idx))?);
    }
    let mut inc = Vec::with_capacity(b.pow.len());
    let mut cols = Vec::with_capacity(b.pow.len());
    for (r, w) in &b.pow {
        let t = r.x7_incoming_terms(log_n, *w).map_err(|e| format!("{NAME_T39B_X7_RECV}: POW cast {} layer {l}: {e:?}", r.cast_idx))?;
        inc.push(LinClaim { terms: t.to_vec(), value: *w * r.hat });
        cols.push((r.oracle, r.offset, r.log_size));
        out.push(LinTerm { oracle: r.oracle, offset: r.offset, log_size: r.log_size, point: r.point.clone(), coef: -(alpha * *w) });
    }
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        s.x7_incoming.entry(l).or_default().extend(inc);
        s.x7_pow_cols.entry(l).or_default().extend(cols);
    });
    Ok(out)
}

/// The B1 `POW` column terms the X7 closings of layer `l` carry (empty off exact `0xF6`).
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
pub(crate) fn x7_pow_cols(l: u32) -> Vec<(u32, u64, u32)> {
    STORE.with(|s| s.borrow().x7_pow_cols.get(&l).cloned().unwrap_or_default())
}

/// Test hook: note the B1 `POW` column terms of layer `l` as [`x7_t39b_lin_terms`] does.
#[cfg(test)]
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
pub(crate) fn x7_pow_cols_note(l: u32, cols: &[(u32, u64, u32)]) {
    STORE.with(|s| s.borrow_mut().x7_pow_cols.entry(l).or_default().extend_from_slice(cols));
}

/// Exact `0xF6`: the B1 `POW` incoming claims were taken twice for 1 layer, or the count differs
/// from the noted `POW` receivers.
pub const NAME_X7_INCOMING: &str = "x7 incoming: B1 POW incoming claims taken twice or missing";

/// The B1 `POW` incoming claims `w ([B1Blk~] + kappa [m_t]) = w hat` of layer `l`, in the order the
/// verifier appends them after its other T39b `O_l` claims. Taken once per layer: a 2nd take, or a
/// count other than the noted `POW` receivers, is [`NAME_X7_INCOMING`].
#[cfg_attr(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel")), allow(dead_code))]
pub(crate) fn x7_take_incoming(l: u32) -> Result<Vec<LinClaim<E>>, String> {
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        if !s.x7_inc_taken.insert(l) {
            return Err(format!("{NAME_X7_INCOMING}: 2nd take layer {l}"));
        }
        let want = s.x7_pow_noted.remove(&l).unwrap_or(0);
        let got = s.x7_incoming.remove(&l).unwrap_or_default();
        if got.len() != want {
            return Err(format!("{NAME_X7_INCOMING}: {} of {want} claims layer {l}", got.len()));
        }
        Ok(got)
    })
}

/// Layer close: a T39b X7 receiver of layer `l` that no X7 family read, or a bound family without
/// its closing, is [`NAME_T39B_X7_RECV`] (the verifier's `check_all_used`). Dropped either way.
#[cfg_attr(not(feature = "skel"), allow(dead_code))]
pub(crate) fn x7_check_consumed(l: u32) -> Result<(), String> {
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let left = s.x7_rcv.remove(&l).map_or(0, |r| r.lh.len() + r.pow.len());
        let bound = [false, true].into_iter().filter(|&b| s.x7_bound.remove(&(l, b)).is_some()).count();
        if left + bound > 0 {
            return Err(format!("{NAME_T39B_X7_RECV}: {left} receivers unread, {bound} closings unbuilt layer {l}"));
        }
        Ok(())
    })
}

/// `L`/`H` and `POW` receivers of layer `l` not yet read by an X7 family.
#[cfg(test)]
#[cfg_attr(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel")), allow(dead_code))]
pub fn x7_rcv_len(l: u32) -> (usize, usize) {
    STORE.with(|s| s.borrow().x7_rcv.get(&l).map_or((0, 0), |r| (r.lh.len(), r.pow.len())))
}

// ---------------------------------------------------------------------------
// S4-05 head `x` hand (Catch 2).
// ---------------------------------------------------------------------------

/// Statement-dispatched head prover `A_x` hand: `q_head_x_l15_at(stmt)` (`11,471` at `0xF6`,
/// `11,488` at `0xF7`). A hand of an earlier (aborted) proof on this thread is replaced.
pub(crate) fn c6_set_head_x_hand_at(
    stmt: u8,
    l: u32,
    point: Vec<E>,
    a_x: E,
    kappa_x: E,
    mask: S401Secret,
) -> Result<(), String> {
    if u64::from(l) >= OEND_T39B_LAYERS {
        return Err(format!("{NAME_C6_LAYER}: head x hand layer {l}"));
    }
    if kappa_x.is_zero() {
        return Err(format!("{NAME_C6_KAPPA_ZERO}: head x hand"));
    }
    let hand = C6ProverNote {
        point,
        w_hat: a_x,
        kappa: kappa_x,
        home: C6Home::Layer { l, q: q_head_x_l15_at(stmt) },
        mask,
    };
    STORE.with(|s| s.borrow_mut().head_x = Some(hand));
    Ok(())
}

/// The head prover hands its masked `A_x` claim at `0xF6`/`0xF7`: `point = k_point ++ r_s2`,
/// `kappa_x = kappa(r_s2[n_s - 1])`, mask `m_x` from `q_head_x_l15_at(c6_stmt())`.
pub(crate) fn c6_set_head_x_hand(l: u32, point: Vec<E>, a_x: E, kappa_x: E, mask: S401Secret) -> Result<(), String> {
    c6_set_head_x_hand_at(c6_stmt(), l, point, a_x, kappa_x, mask)
}

pub fn c6_head_x_home() -> Option<C6Home> {
    STORE.with(|s| s.borrow().head_x.as_ref().map(|h| h.home))
}

/// Layer hook (twin of `rld::s4_stage_head_x`): at exact `0xF6` the first layer proved takes the head
/// hand, checks it is the `x3` claim it was handed and notes it as its `HeadXToL15X7` site. Layer 15 with
/// no hand is refused; a layer of a smaller model takes the hand as the sink. Inert off `0xF6`.
pub(crate) fn c6_stage_head_x_at(stmt: u8, layer: Option<u32>, x3: &EvalClaim<E>) -> Result<(), String> {
    if !v6(stmt) {
        return Ok(());
    }
    let hand = STORE.with(|s| s.borrow_mut().head_x.take());
    let Some(l) = layer.or(hand.as_ref().map(|_| 15)) else { return Ok(()) };
    match hand {
        None if l == 15 => Err(format!("{NAME_C6_HEADX_MISSING}: layer {l}")),
        None => Ok(()),
        Some(_) if u64::from(l) >= OEND_T39B_LAYERS => Err(format!("{NAME_C6_LAYER}: head x hand at layer {l}")),
        Some(h) => {
            if h.point != x3.point || h.w_hat != x3.value {
                return Err(format!("{NAME_C6_HEADX}: layer {l}"));
            }
            if h.home != (C6Home::Layer { l, q: q_head_x_l15_at(stmt) }) {
                return Err(format!("{NAME_C6_HOME}: head x hand {:?} at layer {l}", h.home));
            }
            c6_note(l, C6ConsumerSite::HeadXToL15X7, h)
        }
    }
}
