//! O-14 order guard (spec v1.2.1 2.4, 9.5 "roots required").
//!
//! [`OrderGuard`] wraps a chain, forwards every event, and records a fault
//! when a squeeze comes before the absorbs its tag requires. The layer
//! verifier wraps its chain in one and refuses at `TranscriptOrder` if the
//! guard saw a fault; a caller may also wrap the whole proof (P2 and P4) to
//! check that `rg/mu` follows every P2 root.

use super::field::B;
use super::fs::{FsChain, Tag};
use super::tags::*;
use std::collections::{HashMap, HashSet};

const C2P_CLAIMS: Tag = Tag::new(b"c2p/claims");
const C2P_GAMMA: Tag = Tag::new(b"c2p/gamma");

/// Event-neutral A14 refusal name (ST-01 / P-PROOF-266).
pub const NAME_A14_LATE_READER: &str = "layer slot reader ends after the layer's limit event";

/// What the guard knows about the layer.
#[derive(Clone, Debug, Default)]
pub struct OrderRules {
    /// P2 is inside the guarded span: `rg/mu` needs these root ids,
    /// `global/code_tables` and (if `needs_denom`) `exp/denom`.
    pub p2: Option<Vec<u32>>,
    pub needs_denom: bool,
    /// Option (c): the `global/hfracs` payload the verifier derives; every
    /// absorb of the tag must equal it, and one must come before `rg/mu`.
    pub hfracs: Option<Vec<u8>>,
    /// `ls/root` frames before `ls/batch` (the separate-form cast roots).
    pub cast_ls_roots: usize,
    /// All `ls/root` frames before `ls/gamma`.
    pub all_ls_roots: usize,
    /// Exp blocks of the layer (`sc/claim_batch` follows all of them).
    pub nb: usize,
    /// Exp blocks per head (the `exp/batch` runs of one head).
    pub nbh: usize,
    /// The masked weight sum-checks run in the guarded span (statement
    /// version 4, private profile): `msc/root6` comes before every
    /// `msc/mu_t`, and `msc/eps` is squeezed right after its `msc/mu_t`.
    pub msc: bool,
}

/// The guarded chain: borrowed from the caller, or owned by the guard.
enum Inner<'a, F> {
    Ref(&'a mut F),
    Own(F),
}

impl<F> std::ops::Deref for Inner<'_, F> {
    type Target = F;
    fn deref(&self) -> &F {
        match self {
            Inner::Ref(r) => &**r,
            Inner::Own(f) => f,
        }
    }
}

impl<F> std::ops::DerefMut for Inner<'_, F> {
    fn deref_mut(&mut self) -> &mut F {
        match self {
            Inner::Ref(r) => &mut **r,
            Inner::Own(f) => f,
        }
    }
}

pub struct OrderGuard<'a, F: FsChain> {
    inner: Inner<'a, F>,
    rules: OrderRules,
    absorbs: HashMap<&'static [u8], usize>,
    squeezes: HashMap<&'static [u8], usize>,
    /// Maximal runs of squeezes under one tag: one per unit for the
    /// per-unit batches (`cast/batch`, `req/batch`, `exp/batch`).
    runs: HashMap<&'static [u8], usize>,
    ids: HashSet<u32>,
    hfracs_bad: bool,
    last: Option<(u8, &'static [u8])>,
    fault: Option<&'static [u8]>,
    msc_defer: bool,
    a14_fault: bool,
    /// `sc/ch` squeezes left of a Den DB closing row point ([`FsChain::den_row_point`]); any
    /// other event clears it.
    den_rows: usize,
}

impl<'a, F: FsChain> OrderGuard<'a, F> {
    pub fn new(inner: &'a mut F, rules: OrderRules) -> Self {
        Self::with(Inner::Ref(inner), rules)
    }
    /// A guard that owns its chain (a caller that keeps the guard across
    /// calls holds no borrow of the chain).
    pub fn owned(inner: F, rules: OrderRules) -> Self {
        Self::with(Inner::Own(inner), rules)
    }
    /// Set the A14 limit event to prefix T2 (`c2p/claims`) for deferred layers (`n_g >= 2`).
    pub fn with_msc_defer(mut self, defer: bool) -> Self {
        self.msc_defer = defer;
        self
    }
    fn with(inner: Inner<'a, F>, rules: OrderRules) -> Self {
        OrderGuard {
            inner,
            rules,
            absorbs: HashMap::new(),
            squeezes: HashMap::new(),
            runs: HashMap::new(),
            ids: HashSet::new(),
            hfracs_bad: false,
            last: None,
            fault: None,
            msc_defer: false,
            a14_fault: false,
            den_rows: 0,
        }
    }
    /// Record a Den DB closing row point of `n` squeezes without forwarding it.
    pub fn note_den_row_point(&mut self, n: usize) {
        self.den_rows = n;
    }
    /// The first squeeze tag that came too early, if any.
    pub fn fault(&self) -> Option<&'static [u8]> {
        self.fault
    }
    /// Named A14 refusal when a masked slot reader ran after the layer's limit event.
    pub fn a14_refusal(&self) -> Option<&'static str> {
        self.a14_fault.then_some(NAME_A14_LATE_READER)
    }
    /// Check A14 at `Site::TranscriptOrder`.
    pub fn check_a14(&self) -> Option<()> {
        super::site::check(super::site::Site::TranscriptOrder, !self.a14_fault)
    }
    /// Set the A14 limit event to prefix T2 for a layer found deferred late.
    pub fn set_msc_defer(&mut self, defer: bool) {
        self.msc_defer = defer;
    }
    /// The A14 limit event of this layer has been seen by the guard.
    #[cfg(test)]
    pub fn a14_limit_seen(&self) -> bool {
        self.a14_limit_passed()
    }
    /// The verdict after the layer C2' opening ran through [`GuardTap`]
    /// (CC-14): A14 first, then the first order fault, at `TranscriptOrder`.
    pub fn check_after_opening(&self) -> Option<()> {
        self.check_a14()?;
        super::site::check(super::site::Site::TranscriptOrder, self.fault.is_none())
    }
    /// Record an absorb without forwarding it (the tap forwards it itself).
    pub fn note_absorb(&mut self, tag: Tag, payload: &[u8]) {
        #[cfg(feature = "test-support")]
        crate::a14_trace::note(crate::a14_trace::Stream::C, crate::a14_trace::Kind::Absorb, tag.bytes());
        self.den_rows = 0;
        if tag == GLOBAL_ROOT_TRACE && payload.len() >= 4 {
            let id = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            self.ids.insert(id);
        }
        if tag == GLOBAL_HFRACS && self.rules.hfracs.as_deref().is_some_and(|h| h != payload) {
            self.hfracs_bad = true;
        }
        if self.rules.msc && Self::is_msc_reader(tag) && self.a14_limit_passed() {
            self.a14_fault = true;
            if self.fault.is_none() {
                self.fault = Some(tag.bytes());
            }
        }
        if self.rules.msc && tag == MSC_MU_T && self.a(MSC_ROOT6) == 0 && self.fault.is_none() {
            self.fault = Some(tag.bytes());
        }
        if self.rules.msc && tag == C2P_CLAIMS && self.s(C2P_GAMMA) >= 1 && self.fault.is_none() {
            self.a14_fault = true;
            self.fault = Some(tag.bytes());
        }
        *self.absorbs.entry(tag.bytes()).or_insert(0) += 1;
        self.last = Some((0xA5, tag.bytes()));
    }
    /// Record a squeeze without forwarding it (the tap forwards it itself).
    pub fn note_squeeze(&mut self, tag: Tag) {
        self.on_squeeze(tag);
    }
    /// Count an absorb that the outer chain framed before this guard's span began (the
    /// `msc/root6` frame right after `BR14` on `t`). Forwards nothing to the chain.
    pub fn note_outer_absorb(&mut self, tag: Tag) {
        *self.absorbs.entry(tag.bytes()).or_insert(0) += 1;
    }
    fn is_msc_reader(tag: Tag) -> bool {
        let b = tag.bytes();
        matches!(
            b,
            b"msc/mu_t" | b"msc/eps" | b"sc/round" | b"sc/ch" | b"sc/finals"
        ) || b.starts_with(b"t39b/")
            || b.starts_with(b"db/")
            || b.starts_with(b"n3t/")
            || b.starts_with(b"n3t2/")
            || b.starts_with(b"n3x0/")
    }
    fn a14_limit_passed(&self) -> bool {
        if self.msc_defer {
            self.a(C2P_CLAIMS) >= 1
        } else {
            self.s(C2P_GAMMA) >= 1
        }
    }
    fn a(&self, t: Tag) -> usize {
        self.absorbs.get(t.bytes()).copied().unwrap_or(0)
    }
    fn s(&self, t: Tag) -> usize {
        self.squeezes.get(t.bytes()).copied().unwrap_or(0)
    }
    fn runs(&self, t: Tag) -> usize {
        self.runs.get(t.bytes()).copied().unwrap_or(0)
    }
    /// The squeeze under `tag` continues a run (same unit).
    fn continues(&self, tag: Tag) -> bool {
        self.last == Some((0x5A, tag.bytes()))
    }
    /// Unit `k` (0-based, `k = runs`) of a per-unit batch needs exactly
    /// `k + 1` absorbs of each of its 2 frames: counted per unit, so a
    /// later unit that drops both frames is caught too.
    fn unit_ok(&self, tag: Tag, a: Tag, b: Tag) -> bool {
        let k = self.runs(tag) + 1;
        self.continues(tag) || (self.a(a) == k && self.a(b) == k)
    }
    fn after_absorb(&self, t: Tag) -> bool {
        self.last == Some((0xA5, t.bytes()))
    }
    /// P2 is complete (or not in the guarded span).
    fn p2_done(&self) -> bool {
        let r = &self.rules;
        match &r.p2 {
            Some(ids) => {
                ids.iter().all(|i| self.ids.contains(i))
                    && self.a(GLOBAL_CODE_TABLES) >= 1
                    && (!r.needs_denom || self.a(EXP_DENOM) >= 1)
                    && (r.hfracs.is_none() || (self.a(GLOBAL_HFRACS) >= 1 && !self.hfracs_bad))
            }
            None => true,
        }
    }
    /// Is a squeeze under `tag` allowed now? With P2 in the guarded span, no
    /// squeeze may come before P2 is complete.
    fn allowed(&self, tag: Tag) -> bool {
        let r = &self.rules;
        if !self.p2_done() {
            return false;
        }
        match tag.bytes() {
            b"ft/batch" => self.a(FT_ROOTS) >= 1,
            b"ft/layer" => self.after_absorb(FT_CHILDREN),
            b"sc/ch" => self.after_absorb(SC_ROUND) || self.den_rows > 0,
            b"cast/batch" => self.unit_ok(CAST_BATCH, CAST_CLAIM, CAST_PARAMS),
            b"req/batch" => self.unit_ok(REQ_BATCH, REQ_CLAIM, REQ_PARAMS),
            b"sc/row_point" => self.a(EXP_SPLIT) >= 1 && self.a(EXP_SPLIT) == self.a(EXP_CLAIM),
            b"exp/batch" => {
                // Block k of head k / nbh: that head's claim and split only.
                let h = self.runs(EXP_BATCH) / r.nbh.max(1) + 1;
                self.continues(EXP_BATCH) || (self.a(EXP_CLAIM) == h && self.a(EXP_SPLIT) == h)
            }
            b"sc/claim_batch" => self.s(EXP_BATCH) == 6 * r.nb,
            b"ls/batch" => self.a(LS_ROOT) == r.cast_ls_roots,
            b"ls/gamma" => self.a(LS_ROOT) == r.all_ls_roots,
            b"ls/ip_batch" => self.s(LS_GAMMA) >= 1,
            b"msc/eps" if r.msc => self.after_absorb(MSC_MU_T),
            // d0 D20: the layer T2 (data, n_lin, linear claims) comes before gamma.
            b"c2p/gamma" if r.msc => self.a(C2P_CLAIMS) >= 1,
            _ => true,
        }
    }
    fn on_squeeze(&mut self, tag: Tag) {
        #[cfg(feature = "test-support")]
        crate::a14_trace::note(crate::a14_trace::Stream::C, crate::a14_trace::Kind::Squeeze, tag.bytes());
        if self.rules.msc && Self::is_msc_reader(tag) && self.a14_limit_passed() {
            self.a14_fault = true;
            if self.fault.is_none() {
                self.fault = Some(tag.bytes());
            }
        }
        if self.fault.is_none() && !self.allowed(tag) {
            self.fault = Some(tag.bytes());
        }
        self.den_rows = if tag == SC_CH { self.den_rows.saturating_sub(1) } else { 0 };
        if !self.continues(tag) {
            *self.runs.entry(tag.bytes()).or_insert(0) += 1;
        }
        *self.squeezes.entry(tag.bytes()).or_insert(0) += 1;
        self.last = Some((0x5A, tag.bytes()));
    }
}

impl<F: FsChain> FsChain for OrderGuard<'_, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.note_absorb(tag, payload);
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        self.on_squeeze(tag);
        self.inner.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.on_squeeze(tag);
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.inner.tx_state()
    }
    fn den_row_point(&mut self, n: usize) {
        self.note_den_row_point(n);
        self.inner.den_row_point(n);
    }
}

/// Forwards every event to `chain` and reports it to `guard`, which does not
/// forward it. The layer C2' opening runs on a copy of `C_l` that the layer
/// guard cannot see; the tap lets it see `c2p/claims` and `c2p/gamma` (CC-14).
pub struct GuardTap<'t, 'a, G: FsChain, F: FsChain> {
    pub chain: &'t mut F,
    pub guard: &'t mut OrderGuard<'a, G>,
}

impl<G: FsChain, F: FsChain> FsChain for GuardTap<'_, '_, G, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.guard.note_absorb(tag, payload);
        self.chain.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        self.guard.note_squeeze(tag);
        self.chain.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.guard.note_squeeze(tag);
        self.chain.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.chain.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.chain.tx_state()
    }
    fn den_row_point(&mut self, n: usize) {
        self.guard.note_den_row_point(n);
        self.chain.den_row_point(n);
    }
}
