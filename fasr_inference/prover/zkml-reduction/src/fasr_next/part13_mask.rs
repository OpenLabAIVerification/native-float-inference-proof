use crate::fasr_next::exp::d29::RS_GROUPS;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::requant::pow2;
use crate::resident::reduce::masked_port::{c1b_listed_at, ClearPart, NAME_C1B_PART};
use crate::skel::mask_slot::{layer_space, OEND_C1B_UNIFIED, OEND_SCAL_GROUPS_C1B};
use std::collections::BTreeSet;
use zkml_verifier::fasr_next::{is_c1b, is_v6zk};
#[cfg(any(test, feature = "test-support"))]
use zkml_verifier::fasr_next::{base_version, STMT_V4};

/// Layers and heads at `1x4096x16`.
pub const LAYERS_RECORD: usize = 16;
pub const HEADS_RECORD: usize = 32;
/// Weight DS finals per layer: `wo` per head, and `down`.
pub const DOWN_PER_LAYER: usize = 1;
/// Finals per proof outside the layers: the unembed.
pub const UNEMBED: usize = 1;
/// Finals of record: 16 x (32 + 1) + 1 = 529 (CC-68).
pub const TOTAL_RECORD: usize = LAYERS_RECORD * (HEADS_RECORD + DOWN_PER_LAYER) + UNEMBED;

/// `wo` of head `h` homes at `O_l`, `q = 420 + 2 h` (M-4, receiver table RCV wo).
pub const WO_Q0: u32 = 420;
/// Group step between the `wo` homes of 2 heads (`wq` takes the odd groups between them).
pub const WO_Q_STEP: u32 = 2;
/// `down` homes at `O_l`, `q = 417` (M-4, RCV down).
pub const DOWN_Q: u32 = 417;
/// The unembed homes at `O_end`, `q = 1392` (row OE-WU, WDSADD a3, M-4).
pub const UNEMBED_Q: u32 = 1392;
/// `k_P` of `wo`: `f_C = eps_P / 2^18` (M-4).
pub const K_P_WO: u32 = 18;
/// `k_P` of `down`: `code_bits_of(BF16) = 16`, `f_C = eps_IP / 2^16` (M-4).
pub const K_P_DOWN: u32 = 16;
/// `k_P` of the unembed: unit 1332 has `k = 12`, `f_C = eps_norm / 2^12` (plain form, Q-6 open).
pub const K_P_UNEMBED: u32 = 12;
/// PRF label space of `O_end` (layer `l` takes `1 + l` through `layer_space`; d0 D7).
pub const O_END_SPACE: u32 = 0;
/// Modeled scalar span of `O_end` with the OE-WU row: `q = 0..=1392` (1,393 groups; `R` owed).
pub const OEND_SPAN_F6_MODEL: u32 = UNEMBED_Q + 1;
// the unembed home is the 8th of the 10 bands of the unified region (the band the census skips)
const _: () = assert!(OEND_C1B_UNIFIED[7].q_first == UNEMBED_Q as u64 && OEND_C1B_UNIFIED[7].q_last == UNEMBED_Q as u64);
const _: () = assert!(OEND_C1B_UNIFIED.len() == 10 && OEND_SCAL_GROUPS_C1B == 1409);

/// Part 13 clear form at `0xF6`: the existing `ClearPart::WdsActFinal` name (v6zk spec r2 :180,
/// :220 drop the r1 names and refuse each listed part by its own `ClearPart::name`).
pub const NAME_CLEAR_F6: &str = NAME_C1B_PART[ClearPart::WdsActFinal as usize - 1];
pub const NAME_NOT_F6: &str = "weight DS activation final masked form asked at a byte other than 0xF6";
pub const NAME_CENSUS: &str = "part 13 census differs from 16 x (32 wo + 1 down) + 1 unembed";
pub const NAME_MISSING_HOME: &str = "part 13 home cell missing";
pub const NAME_DUPLICATE_HOME: &str = "part 13 home cell used twice";
pub const NAME_HOME_OUTSIDE: &str = "part 13 home cell outside the scalar region of its home";
pub const NAME_HOME_REUSED: &str = "part 13 home cell on another R-S group of its home";
pub const NAME_KIND_HOME: &str = "part 13 home differs from the pinned home of its kind";
pub const NAME_COEF_ZERO: &str = "part 13 closing coefficient is 0";
pub const NAME_UNEMBED_EDGE: &str = "part 13 unembed edge coefficient is not 1";
pub const NAME_CLOSING: &str = "part 13 masked producer closing";
pub const NAME_WIRE_LEN: &str = "part 13 wire is not 1 E per final";
pub const NAME_WIRE_LIMB: &str = "part 13 wire limb not canonical";
pub const NAME_CLEAR_SMUGGLED: &str = "part 13 clear value in the wire";

/// Why Part 13 was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum P13Refusal {
    NotV6zkByte,
    ClearForm,
    Census,
    MissingHome,
    DuplicateHome,
    HomeOutside,
    HomeReused,
    KindHome,
    CoefZero,
    UnembedEdge,
    Closing,
    WireLen,
    WireLimb,
    ClearSmuggled,
}

impl P13Refusal {
    pub const ALL: [P13Refusal; 14] = [
        P13Refusal::NotV6zkByte,
        P13Refusal::ClearForm,
        P13Refusal::Census,
        P13Refusal::MissingHome,
        P13Refusal::DuplicateHome,
        P13Refusal::HomeOutside,
        P13Refusal::HomeReused,
        P13Refusal::KindHome,
        P13Refusal::CoefZero,
        P13Refusal::UnembedEdge,
        P13Refusal::Closing,
        P13Refusal::WireLen,
        P13Refusal::WireLimb,
        P13Refusal::ClearSmuggled,
    ];

    pub fn name(self) -> &'static str {
        match self {
            P13Refusal::NotV6zkByte => NAME_NOT_F6,
            P13Refusal::ClearForm => NAME_CLEAR_F6,
            P13Refusal::Census => NAME_CENSUS,
            P13Refusal::MissingHome => NAME_MISSING_HOME,
            P13Refusal::DuplicateHome => NAME_DUPLICATE_HOME,
            P13Refusal::HomeOutside => NAME_HOME_OUTSIDE,
            P13Refusal::HomeReused => NAME_HOME_REUSED,
            P13Refusal::KindHome => NAME_KIND_HOME,
            P13Refusal::CoefZero => NAME_COEF_ZERO,
            P13Refusal::UnembedEdge => NAME_UNEMBED_EDGE,
            P13Refusal::Closing => NAME_CLOSING,
            P13Refusal::WireLen => NAME_WIRE_LEN,
            P13Refusal::WireLimb => NAME_WIRE_LIMB,
            P13Refusal::ClearSmuggled => NAME_CLEAR_SMUGGLED,
        }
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
fn off(r: P13Refusal) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        hooks::OFF.with(|m| m.get() & (1 << (r as u8)) != 0)
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = r;
        false
    }
}

fn gate(r: P13Refusal, ok: bool) -> Result<(), P13Refusal> {
    if ok || off(r) {
        Ok(())
    } else {
        Err(r)
    }
}

/// Restores the thread's removal state at drop (tests only).
#[cfg(any(test, feature = "test-support"))]
pub struct OffGuard(u32);

/// Remove one named check on this thread until the guard drops (a removal control).
#[cfg(any(test, feature = "test-support"))]
pub fn disable(r: P13Refusal) -> OffGuard {
    let prev = hooks::OFF.with(|m| m.replace(m.get() | (1 << (r as u8))));
    OffGuard(prev)
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for OffGuard {
    fn drop(&mut self) {
        hooks::OFF.with(|m| m.set(self.0));
    }
}

/// The byte key of the masked Part 13 (L2, WDS_RAISE): exact `0xF6`, or `0xF5` once part 13 is
/// off `CLEAR_AT_C1B`. While the part is listed (`0x04`, `0xF4`, `0xF5` of record) this is false at
/// every byte but `0xF6`, so nothing at those bytes moves. It reads [`c1b_listed_at`], never
/// `base_version` and never the Part F switch.
pub fn p13_live(stmt: u8) -> bool {
    is_v6zk(stmt) || (is_c1b(stmt) && !c1b_listed_at(stmt, ClearPart::WdsActFinal))
}

/// The raised coordinate of a weight DS with `nk` rounds: its last round `t = nk - 1`, the
/// coordinate of `kappa` in `p13_kappa` and of the receiver table (`r_5` wo, `r_12` down, `r_10`
/// the rest). `None` for a DS with no round. (Design text `t = k_P - 1` names the producer count.)
pub fn raised_round(nk: usize) -> Option<usize> {
    nk.checked_sub(1)
}

/// The byte key: the masked Part 13 runs where [`p13_live`] is true.
pub fn masked_at(stmt: u8) -> bool {
    p13_live(stmt)
}

/// CONTROL, must FAIL the byte sweep: the list is ignored, `0xF5` is live whatever the list says.
#[cfg(any(test, feature = "test-support"))]
pub fn p13_live_ignoring_list(stmt: u8) -> bool {
    is_v6zk(stmt) || is_c1b(stmt)
}

/// CONTROL, must FAIL the byte sweep: the list is read the wrong way round (live while listed).
#[cfg(any(test, feature = "test-support"))]
pub fn p13_live_listed_inverted(stmt: u8) -> bool {
    is_v6zk(stmt) || (is_c1b(stmt) && c1b_listed_at(stmt, ClearPart::WdsActFinal))
}

/// The bytes at which `f` is true, in order (the 256-byte sweep read as a list).
pub fn live_bytes(f: impl Fn(u8) -> bool) -> Vec<u8> {
    (0..=255u8).filter(|&b| f(b)).collect()
}

/// CONTROL, must FAIL the byte sweep: keyed on `base_version == 4`.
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

/// The form of a weight DS activation final.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form13 {
    Clear,
    Masked,
}

/// Byte gate of a form. `0xF6`: the clear form is refused by the existing `ClearPart` name, the
/// masked form stands. Any other byte: the masked form is refused and the clear form passes (the
/// C1b list stays its gate).
pub fn clear_form_gate(stmt: u8, form: Form13) -> Result<(), P13Refusal> {
    match (masked_at(stmt), form) {
        (true, Form13::Clear) => gate(P13Refusal::ClearForm, false),
        (true, Form13::Masked) => Ok(()),
        (false, Form13::Clear) => Ok(()),
        (false, Form13::Masked) => gate(P13Refusal::NotV6zkByte, false),
    }
}

/// The home of a scalar `m`: a group `q` in the R-S region of `O_l` (mask space `1 + l`) or of
/// `O_end` (mask space 0). A dedicated type: no sentinel layer index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Home13 {
    Layer { layer: u8, q: u32 },
    OEnd { q: u32 },
}

impl Home13 {
    /// The PRF label space of the home (`layer_space`, d0 D7; 0 is `O_end`).
    pub fn space(self) -> u32 {
        match self {
            Home13::Layer { layer, .. } => layer_space(layer as u32),
            Home13::OEnd { .. } => O_END_SPACE,
        }
    }

    /// The group index `q`.
    pub fn q(self) -> u32 {
        match self {
            Home13::Layer { q, .. } | Home13::OEnd { q } => q,
        }
    }
}

/// A weight DS instance whose final is masked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WdsKind {
    /// The requant unit of `wo`, head `head` of layer `layer`.
    Wo { layer: u8, head: u8 },
    /// The X7 IP DS of the H cast family of layer `layer` (`down`).
    Down { layer: u8 },
    /// The head norm of the unembed (unit 1332).
    Unembed,
}

impl WdsKind {
    /// The pinned `k_P` of the kind (M-4): 18, 16, 12.
    pub fn k_p(self) -> u32 {
        match self {
            WdsKind::Wo { .. } => K_P_WO,
            WdsKind::Down { .. } => K_P_DOWN,
            WdsKind::Unembed => K_P_UNEMBED,
        }
    }

    /// The pinned home of `m` (M-4, CX-5): `wo` at `O_l q 420 + 2 h`, `down` at `O_l q 417`, the
    /// unembed at `O_end q 1392`.
    pub fn home(self) -> Home13 {
        match self {
            WdsKind::Wo { layer, head } => Home13::Layer { layer, q: WO_Q0 + WO_Q_STEP * head as u32 },
            WdsKind::Down { layer } => Home13::Layer { layer, q: DOWN_Q },
            WdsKind::Unembed => Home13::OEnd { q: UNEMBED_Q },
        }
    }
}

/// The kinds of a proof in verifier order: per layer `wo` of every head, then `down`; the unembed
/// last. At `16, 32` there are 529.
pub fn expected_kinds(layers: usize, heads: usize) -> Vec<WdsKind> {
    let mut v = Vec::with_capacity(layers * (heads + DOWN_PER_LAYER) + UNEMBED);
    for l in 0..layers {
        for h in 0..heads {
            v.push(WdsKind::Wo { layer: l as u8, head: h as u8 });
        }
        v.push(WdsKind::Down { layer: l as u8 });
    }
    v.push(WdsKind::Unembed);
    v
}

/// What the verifier holds for 1 final: the public values of its kind, the wire `a`, and the
/// claimed home. `k_P` is NOT a field: it is pinned by the kind ([`WdsKind::k_p`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Final13<C> {
    pub kind: WdsKind,
    /// `eps_P` (`wo`), `eps_IP` (`down`) or `eps_norm` (unembed): the `msc/eps` of the producer.
    pub eps: C,
    /// `kappa(r)` at the sender's coordinate (`r_5` for `wo`, `r_12` for `down`, `r_10` unembed).
    pub kappa: C,

    pub edge: C,
    /// The edge power of 2: `out_frac` (`wo`), `F` (`down`), 0 (unembed).
    pub shift: i64,
    /// The masked final on the wire: `c + kappa m`.
    pub a: C,
    /// The group of `m` that the prover names (`None`: no home was named).
    pub home: Option<Home13>,
}

/// The R-S groups of `S_O` that are not homes of this part: the verifier's slot census
/// (C-CENSUS: a model of the spec rows, not the exact layout).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeCensus {
    /// Per layer: the port home scalars, gate, up, `wq`, `wk`, `wv` (not `wo`, not `down`).
    pub layer_others: BTreeSet<u32>,
    /// `O_end`: the 9 other owner bands of `OEND_C1B_UNIFIED` (`q = 0..=1408` minus 1392, 1,408 groups).
    pub oend_others: BTreeSet<u32>,
}

impl HomeCensus {
    /// The model: `O_l` has the 417 port home scalars `0..=416` (d0 D7a), then gate 418, up 419,
    /// `wq` at `421 + 2 h`, `wk` at `484 + 2 g`, `wv` at `485 + 2 g` (receiver table R-2);
    /// `O_end` has the 9 owner bands of `OEND_C1B_UNIFIED` other than the unembed band (1,408 groups).
    pub fn model() -> Self {
        let mut l: BTreeSet<u32> = (0..DOWN_Q).collect();
        l.insert(418);
        l.insert(419);
        for h in 0..HEADS_RECORD as u32 {
            l.insert(421 + 2 * h);
        }
        for g in 0..8u32 {
            l.insert(484 + 2 * g);
            l.insert(485 + 2 * g);
        }
        let o: BTreeSet<u32> = OEND_C1B_UNIFIED
            .iter()
            .filter(|b| b.name != "unembed")
            .flat_map(|b| b.q_first as u32..=b.q_last as u32)
            .collect();
        HomeCensus { layer_others: l, oend_others: o }
    }

    fn others(&self, h: Home13) -> &BTreeSet<u32> {
        match h {
            Home13::Layer { .. } => &self.layer_others,
            Home13::OEnd { .. } => &self.oend_others,
        }
    }
}

/// Is `h` inside the scalar region of its home? `O_l`: a layer of the proof and `q < 16,384`
/// (R-S). `O_end`: `q <` the 1,409 groups of the unified region.
fn in_region(h: Home13, layers: usize) -> bool {
    match h {
        Home13::Layer { layer, q } => (layer as usize) < layers && q < RS_GROUPS,
        Home13::OEnd { q } => q < OEND_SCAL_GROUPS_C1B as u32,
    }
}

/// `f_C = eps / 2^(k_P)` with the pinned `k_P` of the kind.
pub fn f_c<C: ChallengeField>(kind: WdsKind, eps: C) -> C {
    eps * pow2::<C>(-(kind.k_p() as i64))
}

/// `beta`, the coefficient with which the final enters the producer claim: `edge 2^shift`.
pub fn beta<C: ChallengeField>(f: &Final13<C>) -> C {
    f.edge * pow2::<C>(f.shift)
}

/// The value of the closing of final `f`: `f_C beta a`.
pub fn closing_value<C: ChallengeField>(f: &Final13<C>) -> C {
    f_c(f.kind, f.eps) * beta(f) * f.a
}

/// A cell a closing term reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell13 {
    /// The data cell of final `i` (the producer's committed contribution).
    Data(usize),
    /// A home group.
    Home(Home13),
}

/// One term of a closing linear claim: `coef * value(cell)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Term13<C> {
    pub cell: Cell13,
    pub coef: C,
}

/// The committed cells as the verifier sees them: 1 linear claim per closing, accepted iff it is
/// true on the cells the commitment binds (the C2' `lin_tie_open` role).
pub trait HomeOpen13<C> {
    fn open_lin(&self, n: usize, terms: &[Term13<C>], value: C) -> bool;
}

/// The closing terms of final `i`: coefficient 1 on its data cell, `f_C kappa beta` on its home
/// group (the `(c2m)` term, `e_x = kappa beta`). Without a home group the term on `m` is missing
/// (only a removal control reaches that).
pub fn closing_terms<C: ChallengeField>(i: usize, f: &Final13<C>) -> Vec<Term13<C>> {
    let mut ts = vec![Term13 { cell: Cell13::Data(i), coef: C::one() }];
    if let Some(h) = f.home {
        ts.push(Term13 { cell: Cell13::Home(h), coef: f_c(f.kind, f.eps) * f.kappa * beta(f) });
    }
    ts
}

/// Inputs of the Part 13 verifier.
pub struct P13In<'a, C> {
    pub stmt: u8,
    pub layers: usize,
    pub heads: usize,
    pub finals: &'a [Final13<C>],
    pub census: &'a HomeCensus,
}

/// Verify the masked Part 13 of a proof at `0xF6`. Order: byte, census, per final the
/// coefficients and the home cell (present, in region, not reused, distinct, the pinned home),
/// then the closings.
pub fn verify_part13_masked<C: ChallengeField, O: HomeOpen13<C>>(i: &P13In<'_, C>, open: &O) -> Result<(), P13Refusal> {
    gate(P13Refusal::NotV6zkByte, masked_at(i.stmt))?;
    let kinds = expected_kinds(i.layers, i.heads);
    gate(
        P13Refusal::Census,
        i.layers <= LAYERS_RECORD
            && i.heads <= HEADS_RECORD
            && i.finals.len() == kinds.len()
            && i.finals.iter().zip(&kinds).all(|(f, k)| f.kind == *k),
    )?;
    let mut seen = BTreeSet::new();
    for f in i.finals {
        gate(P13Refusal::CoefZero, f.eps != C::zero() && f.kappa != C::zero() && f.edge != C::zero())?;
        gate(P13Refusal::UnembedEdge, f.kind != WdsKind::Unembed || (f.edge == C::one() && f.shift == 0))?;
        match f.home {
            None => gate(P13Refusal::MissingHome, false)?,
            Some(h) => {
                gate(P13Refusal::HomeOutside, in_region(h, i.layers))?;
                gate(P13Refusal::HomeReused, !i.census.others(h).contains(&h.q()))?;
                gate(P13Refusal::DuplicateHome, seen.insert(h))?;
                gate(P13Refusal::KindHome, h == f.kind.home())?;
            }
        }
    }
    for (n, f) in i.finals.iter().enumerate() {
        let ts = closing_terms(n, f);
        gate(P13Refusal::Closing, open.open_lin(n, &ts, closing_value(f)))?;
    }
    Ok(())
}

/// The exact masked wire: 1 `E` per final, in order, nothing before or after.
pub fn encode_wire<C: ChallengeField>(finals: &[C]) -> Vec<u8> {
    let w = 8 * C::DEGREE;
    let mut out = vec![0u8; w * finals.len()];
    for (x, ch) in finals.iter().zip(out.chunks_exact_mut(w)) {
        x.write_le(ch);
    }
    out
}

/// Read the masked wire of `n` finals at `0xF6`: the length must be exactly `n` elements (an
/// extra element is a smuggled value), every limb canonical.
pub fn decode_wire<C: ChallengeField>(stmt: u8, bytes: &[u8], n: usize) -> Result<Vec<C>, P13Refusal> {
    gate(P13Refusal::NotV6zkByte, masked_at(stmt))?;
    let w = 8 * C::DEGREE;
    gate(P13Refusal::WireLen, bytes.len() == w * n)?;
    let mut out = Vec::with_capacity(n);
    for ch in bytes.chunks_exact(w) {
        match C::read_le(ch) {
            Some(x) => out.push(x),
            None => gate(P13Refusal::WireLimb, false)?,
        }
    }
    Ok(out)
}

/// The leak gate of the part (CC-58): no clear `c` appears in the wire of the part. A planted
/// clear value fails by name.
pub fn leak_gate_bytes<C: ChallengeField>(wire: &[u8], secret_c: &[C]) -> Result<(), P13Refusal> {
    let w = 8 * C::DEGREE;
    for c in secret_c {
        let mut b = vec![0u8; w];
        c.write_le(&mut b);
        gate(P13Refusal::ClearSmuggled, !wire.windows(w).any(|x| x == b.as_slice()))?;
    }
    Ok(())
}

#[cfg(any(test, feature = "test-support"))]
pub mod reference {
    //! Reference side (tests and `test-support` only): home scalars with a scrub, the prover of
    //! the masked finals (pinned `k_P`, homes and `beta` per kind, with named prover mistakes),
    //! the model opener, the lemma map, the simulator with planted leaks and the statistical
    //! distinguisher. 1 author with the verifier: the separate-author twin (L-093) is owed with
    //! the device kernels.
    //!
    //! The real side of the simulator is [`prove_shape`] (the reference prover the verifier
    //! accepts), with the closing values from [`closing_terms`]. `sigma` is the lemma model of
    //! the opened closing residual (its data part is a uniform R-B stand-in from the MSC
    //! round-mask PRF), not a value the verifier computes.
    use super::*;
    use crate::fasr_next::exp::d29::reference::{eq_weights, kind_value};
    use crate::fasr_next::exp::d29::SCAL_TAG;
    use crate::fasr_next::field::B;
    use ark_ff::Zero;
    use std::cell::Cell as StdCell;
    use std::collections::BTreeMap;

    pub use crate::fasr_next::d29_mask_p10_p6::reference::{
        solve_gfp, stat_homogeneous, stat_indistinguishable, stat_uniform, view_seed, Hist, StatFail, CHI_MAX, STAT_N,
    };

    /// MSC round-mask PRF tag: the stand-in of the data cells ONLY (`c2p_msc.cuh:10-11`).
    const MASK_TAG: [u8; 16] = *b"fasr.sc.mask.v1\0";

    thread_local! {
        static SCRUBBED: StdCell<usize> = const { StdCell::new(0) };
    }

    /// Scrubbed home scalars on this thread since the last [`take_scrubbed`].
    pub fn take_scrubbed() -> usize {
        SCRUBBED.with(|c| c.replace(0))
    }

    /// A home scalar `m`: no `Clone`, no `Copy`, redacted `Debug`, zeroed at drop (CC-58 host form
    /// hygiene; the device scrub is the gate of record).
    pub struct Secret13<C: ChallengeField>(C);

    impl<C: ChallengeField> Secret13<C> {
        pub fn new(x: C) -> Self {
            Secret13(x)
        }
        /// The value, for the model opener and the wire formula only.
        pub fn expose(&self) -> C {
            self.0
        }
    }

    impl<C: ChallengeField> std::fmt::Debug for Secret13<C> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Secret13(..)")
        }
    }

    impl<C: ChallengeField> Drop for Secret13<C> {
        fn drop(&mut self) {
            self.0 = C::zero();
            SCRUBBED.with(|c| c.set(c.get() + 1));
        }
    }

    /// `m` of the home `h`: 3 draws `t = 0..2` of the pinned pad PRF (`SCAL_TAG`) at
    /// `(h.space(), h.q())`, as `slot_value` of `exp_d29`.
    pub fn home_value<C: ChallengeField>(seed: &[u8; 32], h: Home13) -> C {
        let cs: Vec<B> =
            (0..C::DEGREE as u64).map(|t| B::from(kind_value(seed, &SCAL_TAG, h.space(), h.q(), t))).collect();
        C::from_coords(&cs).expect("DEGREE coordinates")
    }

    /// The committed cells the closings bind: the data cells (`f_C beta c_i`) and the home groups.
    #[derive(Debug)]
    pub struct HomeModel13<C: ChallengeField> {
        pub data: Vec<C>,
        pub cells: BTreeMap<Home13, Secret13<C>>,
    }

    impl<C: ChallengeField> HomeOpen13<C> for HomeModel13<C> {
        fn open_lin(&self, _n: usize, terms: &[Term13<C>], value: C) -> bool {
            let mut sum = C::zero();
            for t in terms {
                let x = match t.cell {
                    Cell13::Data(i) => self.data.get(i).copied(),
                    Cell13::Home(h) => self.cells.get(&h).map(|m| m.expose()),
                };
                match x {
                    Some(x) => sum += t.coef * x,
                    None => return false,
                }
            }
            sum == value
        }
    }

    pub fn public_of<C: ChallengeField>(i: usize, kind: WdsKind) -> (C, C, C, i64) {
        let one = C::one();
        let x = C::from_base(B::from(3 + i as u64));
        let (eps, kappa) = (x * x + one, x + x * x * x);
        match kind {
            WdsKind::Wo { .. } => (eps, kappa, x + one + one, 5),
            WdsKind::Down { .. } => (eps, kappa, x * (x + one), 7),
            WdsKind::Unembed => (eps, kappa, one, 0),
        }
    }

    /// The factors the prover uses for its data cells. [`Factors::HONEST`] is the pinned set.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Factors {
        pub k_wo: u32,
        pub k_down: u32,
        pub k_unembed: u32,
        /// The `wo` data cell leaves out `2^out_frac` of `beta` (T-MRQ-4).
        pub drop_wo_shift: bool,
    }

    impl Factors {
        pub const HONEST: Factors =
            Factors { k_wo: K_P_WO, k_down: K_P_DOWN, k_unembed: K_P_UNEMBED, drop_wo_shift: false };

        pub fn k_of(&self, kind: WdsKind) -> u32 {
            match kind {
                WdsKind::Wo { .. } => self.k_wo,
                WdsKind::Down { .. } => self.k_down,
                WdsKind::Unembed => self.k_unembed,
            }
        }
    }

    /// A planted defect of the real generator (each one is a leak).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Defect {
        None,
        /// `m = 0`: the clear final (wire `a = c`).
        ClearM,
        /// Finals 0 and 1 share their home scalar.
        HomeReuse,
        /// The data cells of the closings are 0.
        NoDataMask,
        /// `kappa = 0` for the prover.
        KappaZero,
    }

    /// The 4 planted leaks, in the order of [`relation_counts`].
    pub const PLANTED: [Defect; 4] = [Defect::ClearM, Defect::HomeReuse, Defect::NoDataMask, Defect::KappaZero];

    /// The reference prover of the masked finals for the secret finals `c` of a `(layers, heads)`
    /// proof: `a_i = c_i + kappa_i m_i`, `m_i` at the pinned home of its kind, the data cell
    /// `f_C beta c_i` with the factors `fac`.
    pub fn prove_shape<C: ChallengeField>(
        seed: &[u8; 32],
        c: &[C],
        layers: usize,
        heads: usize,
        fac: &Factors,
        defect: Defect,
    ) -> (Vec<Final13<C>>, HomeModel13<C>) {
        let kinds = expected_kinds(layers, heads);
        assert_eq!(c.len(), kinds.len(), "one secret final per kind");
        let mut finals = Vec::with_capacity(c.len());
        let mut data = Vec::with_capacity(c.len());
        let mut cells = BTreeMap::new();
        for (i, &ci) in c.iter().enumerate() {
            let kind = kinds[i];
            let (eps, kappa, edge, shift) = public_of::<C>(i, kind);
            let home = kind.home();
            let mut m = home_value::<C>(seed, home);
            match defect {
                Defect::ClearM => m = C::zero(),
                Defect::HomeReuse if i == 1 => m = home_value::<C>(seed, kinds[0].home()),
                _ => {}
            }
            let fc = eps * pow2::<C>(-(fac.k_of(kind) as i64));
            let sh = if fac.drop_wo_shift && matches!(kind, WdsKind::Wo { .. }) { 0 } else { shift };
            let b = edge * pow2::<C>(sh);
            let kp = if defect == Defect::KappaZero { C::zero() } else { kappa };
            finals.push(Final13 { kind, eps, kappa, edge, shift, a: ci + kp * m, home: Some(home) });
            data.push(fc * b * ci);
            cells.insert(home, Secret13::new(m));
        }
        (finals, HomeModel13 { data, cells })
    }

    /// The model shape that has `n` finals.
    pub fn shape_of(n: usize) -> (usize, usize) {
        for (l, h) in [(LAYERS_RECORD, HEADS_RECORD), (2, 4), (1, 2), (3, 5), (1, 4)] {
            if l * (h + DOWN_PER_LAYER) + UNEMBED == n {
                return (l, h);
            }
        }
        panic!("no model shape has {n} finals");
    }

    /// The honest prover of the model shape that has `c.len()` finals.
    pub fn prove<C: ChallengeField>(seed: &[u8; 32], c: &[C]) -> (Vec<Final13<C>>, HomeModel13<C>) {
        let (l, h) = shape_of(c.len());
        prove_shape(seed, c, l, h, &Factors::HONEST, Defect::None)
    }

    /// Public parameters of the simulated view: per final `kappa`, `F = f_C beta` and the weights.
    #[derive(Clone, Debug)]
    pub struct Params<C> {
        pub layers: usize,
        pub heads: usize,
        pub kappa: Vec<C>,
        pub f: Vec<C>,
        pub w: Vec<Vec<C>>,
    }

    pub const DATA: usize = 8;

    impl<C: ChallengeField> Params<C> {
        /// The pinned values of a `(layers, heads)` proof and the closing points `g_i`.
        pub fn new(layers: usize, heads: usize, g: &[Vec<C>]) -> Self {
            let kinds = expected_kinds(layers, heads);
            assert_eq!(g.len(), kinds.len());
            let (mut kappa, mut f) = (Vec::new(), Vec::new());
            for (i, &kind) in kinds.iter().enumerate() {
                let (eps, k, edge, shift) = public_of::<C>(i, kind);
                kappa.push(k);
                f.push(f_c(kind, eps) * edge * pow2::<C>(shift));
            }
            Params { layers, heads, kappa, f, w: g.iter().map(|x| eq_weights(x)).collect() }
        }

        pub fn n(&self) -> usize {
            self.kappa.len()
        }
    }

    /// The fresh randomness of the real view: the home scalars and the data cells of the closings.
    #[derive(Clone, Debug)]
    pub struct Rand<C> {
        pub m: Vec<C>,
        pub rho: Vec<[B; DATA]>,
    }

    /// The view: the wire finals and the closing values.
    #[derive(Clone, Debug, PartialEq)]
    pub struct View<C> {
        pub a: Vec<C>,
        pub sigma: Vec<C>,
    }

    fn data_term<C: ChallengeField>(w: &[C], rho: &[B; DATA]) -> C {
        w.iter().zip(rho).fold(C::zero(), |s, (&wi, &ri)| s + wi.mul_base(ri))
    }

    /// The LEMMA MAP: the view of the secret `c` under randomness `r` and a planted `defect`.
    /// `sigma_i = data_term_i + F_i kappa_i m_i` (the opened residual of the closing).
    pub fn forward<C: ChallengeField>(p: &Params<C>, c: &[C], r: &Rand<C>, defect: Defect) -> View<C> {
        let mut m = r.m.clone();
        let mut rho = r.rho.clone();
        let mut kappa = p.kappa.clone();
        match defect {
            Defect::None => {}
            Defect::ClearM => m.iter_mut().for_each(|x| *x = C::zero()),
            Defect::HomeReuse => m[1] = m[0],
            Defect::NoDataMask => rho.iter_mut().for_each(|x| *x = [B::zero(); DATA]),
            Defect::KappaZero => kappa.iter_mut().for_each(|x| *x = C::zero()),
        }
        let a: Vec<C> = (0..c.len()).map(|i| c[i] + kappa[i] * m[i]).collect();
        let sigma = (0..c.len()).map(|i| data_term(&p.w[i], &rho[i]) + p.f[i] * kappa[i] * m[i]).collect();
        View { a, sigma }
    }

    /// A preimage of `t` under the honest map for the secret `c`: `None` if no randomness gives `t`.
    pub fn preimage<C: ChallengeField>(p: &Params<C>, c: &[C], t: &View<C>) -> Option<Rand<C>> {
        let n = c.len();
        let mut r = Rand { m: Vec::with_capacity(n), rho: Vec::with_capacity(n) };
        for i in 0..n {
            let m = (t.a[i] - c[i]) * p.kappa[i].inverse()?;
            let target = t.sigma[i] - p.f[i] * p.kappa[i] * m;
            let rows: Vec<Vec<B>> = (0..C::DEGREE).map(|k| p.w[i].iter().map(|x| x.coords()[k]).collect()).collect();
            let x = solve_gfp(&rows, &target.coords())?;
            let mut row = [B::zero(); DATA];
            row.copy_from_slice(&x);
            r.m.push(m);
            r.rho.push(row);
        }
        Some(r)
    }

    /// 1 uniform `C` from the PRF at `(space, q)` (simulator draws).
    fn prf<C: ChallengeField>(seed: &[u8; 32], space: u32, q: u32) -> C {
        let cs: Vec<B> = (0..C::DEGREE as u64).map(|t| B::from(kind_value(seed, &MASK_TAG, space, q, t))).collect();
        C::from_coords(&cs).expect("DEGREE coordinates")
    }

    /// The data cells of the closings (R-B round-mask stand-ins from `MASK_TAG`): 0 when the
    /// round mask is missing.
    pub fn data_cells(seed: &[u8; 32], n: usize, defect: Defect) -> Vec<[B; DATA]> {
        (0..n)
            .map(|i| {
                let mut row = [B::zero(); DATA];
                if defect != Defect::NoDataMask {
                    for (j, x) in row.iter_mut().enumerate() {
                        *x = B::from(kind_value(seed, &MASK_TAG, 0x73, (i * DATA + j) as u32, 0));
                    }
                }
                row
            })
            .collect()
    }

    /// The honest randomness of the reference prover (for the lemma map): its home scalars and data cells.
    pub fn rand_of_prover<C: ChallengeField>(
        seed: &[u8; 32],
        home: &HomeModel13<C>,
        finals: &[Final13<C>],
    ) -> Rand<C> {
        Rand {
            m: finals.iter().map(|f| home.cells[&f.home.expect("home")].expose()).collect(),
            rho: data_cells(seed, finals.len(), Defect::None),
        }
    }

    /// The REAL view from the reference prover: the wire `a_i` of [`prove_shape`], the closing
    /// values from [`closing_terms`] evaluated on the prover's home cells and data stand-ins.
    pub fn real_view<C: ChallengeField>(p: &Params<C>, seed: &[u8; 32], c: &[C], defect: Defect) -> View<C> {
        let (finals, home) = prove_shape(seed, c, p.layers, p.heads, &Factors::HONEST, defect);
        let rho = data_cells(seed, finals.len(), defect);
        let mut sigma = Vec::with_capacity(finals.len());
        for (i, f) in finals.iter().enumerate() {
            let mut f = f.clone();
            if defect == Defect::KappaZero {
                f.kappa = C::zero();
            }
            let mut s = C::zero();
            for t in closing_terms(i, &f) {
                let x = match t.cell {
                    Cell13::Data(k) => data_term(&p.w[k], &rho[k]),
                    Cell13::Home(h) => home.cells[&h].expose(),
                };
                s += t.coef * x;
            }
            sigma.push(s);
        }
        View { a: finals.iter().map(|f| f.a).collect(), sigma }
    }

    /// The simulator view: every final and every closing value uniform.
    pub fn sim_view<C: ChallengeField>(seed: &[u8; 32], n: usize, q: u32) -> View<C> {
        View {
            a: (0..n).map(|i| prf::<C>(seed, 0x52, q * 64 + i as u32)).collect(),
            sigma: (0..n).map(|i| prf::<C>(seed, 0x53, q * 64 + i as u32)).collect(),
        }
    }

    fn relation_planted<C: ChallengeField>(p: &Params<C>, c: &[C], t: &View<C>, defect: Defect) -> bool {
        let n = c.len();
        match defect {
            Defect::None => false,
            Defect::ClearM | Defect::KappaZero => (0..n).all(|i| t.a[i] == c[i]),
            Defect::HomeReuse => (t.a[0] - c[0]) * p.kappa[1] == (t.a[1] - c[1]) * p.kappa[0],
            // no data cells: sigma = F kappa m = F (a - c)
            Defect::NoDataMask => (0..n).all(|i| t.sigma[i] == p.f[i] * (t.a[i] - c[i])),
        }
    }

    /// The linear relation of a planted leak (true when it holds). For `Defect::None` it is true
    /// when ANY of the 4 planted relations holds: an honest view must hold none.
    pub fn relation<C: ChallengeField>(p: &Params<C>, c: &[C], t: &View<C>, defect: Defect) -> bool {
        match defect {
            Defect::None => PLANTED.iter().any(|&d| relation_planted(p, c, t, d)),
            d => relation_planted(p, c, t, d),
        }
    }

    /// How many of `n` real views of the generator `defect` hold each of the 4 planted relations.
    pub fn relation_counts<C: ChallengeField>(
        p: &Params<C>,
        c: &[C],
        master: &[u8; 32],
        defect: Defect,
        n: usize,
    ) -> [usize; 4] {
        let mut out = [0usize; 4];
        for q in 0..n as u32 {
            let t = real_view(p, &view_seed(master, 0, q), c, defect);
            for (k, &d) in PLANTED.iter().enumerate() {
                out[k] += relation_planted(p, c, &t, d) as usize;
            }
        }
        out
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Distinguished {
        pub defect: Defect,
        pub real_holds: usize,
        pub sim_holds: usize,
        pub of: usize,
    }

    /// The relation distinguisher: the relation holds on all `n` views of the reference prover
    /// with the planted defect and on no simulator view. `Err(Distinguished)` when the leak is
    /// detected. For `Defect::None` the relation is "any planted relation holds".
    pub fn distinguish<C: ChallengeField>(
        p: &Params<C>,
        c: &[C],
        master: &[u8; 32],
        defect: Defect,
        n: usize,
    ) -> Result<(), Distinguished> {
        let k = c.len();
        let (mut real, mut sim) = (0, 0);
        for q in 0..n as u32 {
            let t = real_view(p, &view_seed(master, 0, q), c, defect);
            real += relation(p, c, &t, defect) as usize;
            sim += relation(p, c, &sim_view::<C>(master, k, q), defect) as usize;
        }
        if real == n && sim == 0 {
            Err(Distinguished { defect, real_holds: real, sim_holds: sim, of: n })
        } else {
            Ok(())
        }
    }

    /// The functionals the statistical test histograms, in order: the `n` finals `a_i`, the `n`
    /// closing values, the `n - 1` differences `a_(i+1) / kappa_(i+1) - a_i / kappa_i`, and the
    /// `n` values `sigma_i / (F_i kappa_i) - a_i / kappa_i`.
    pub fn functionals<C: ChallengeField>(p: &Params<C>, t: &View<C>) -> Vec<C> {
        let n = p.n();
        let inv = |x: C| x.inverse().expect("nonzero public value");
        let ak: Vec<C> = (0..n).map(|i| t.a[i] * inv(p.kappa[i])).collect();
        let mut v: Vec<C> = t.a.clone();
        v.extend(t.sigma.iter().copied());
        v.extend((0..n - 1).map(|i| ak[i + 1] - ak[i]));
        v.extend((0..n).map(|i| t.sigma[i] * inv(p.f[i] * p.kappa[i]) - ak[i]));
        v
    }

    /// Histogram of `n` real views of the reference prover (arm `arm`, planted `defect`).
    pub fn hist_real<C: ChallengeField>(
        p: &Params<C>,
        master: &[u8; 32],
        arm: u8,
        c: &[C],
        defect: Defect,
        n: usize,
    ) -> Hist {
        let mut h = Hist::new();
        for q in 0..n as u32 {
            h.add(&functionals(p, &real_view(p, &view_seed(master, arm, q), c, defect)));
        }
        h
    }

    /// Histogram of `n` simulator views.
    pub fn hist_sim<C: ChallengeField>(p: &Params<C>, master: &[u8; 32], n: usize) -> Hist {
        let mut h = Hist::new();
        for q in 0..n as u32 {
            h.add(&functionals(p, &sim_view::<C>(master, p.n(), q)));
        }
        h
    }
}
