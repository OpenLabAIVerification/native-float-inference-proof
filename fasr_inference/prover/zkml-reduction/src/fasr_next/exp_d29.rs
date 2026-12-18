use super::{
    verify_exp_split_pd, ExpLayer, EXP_SPLIT_DESIGNATED, EXP_SPLIT_NB, NAME_EXP_SPLIT_DIV, NAME_EXP_SPLIT_SHAPE,
    NAME_EXP_SPLIT_SUM,
};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{challenges, FsChain};
use crate::fasr_next::requant::pow2;
use crate::fasr_next::tags::EXP_BATCH;
use std::collections::BTreeSet;
use zkml_verifier::fasr_next::is_v6zk;

/// Heads per layer at `1x4096x16`.
pub const HEADS_RECORD: usize = 32;
/// Pads per head: the 3 blocks `b != d`.
pub const PADS_PER_HEAD: usize = 3;
/// Pads per layer (d0 D29 (5)): 32 x 3.
pub const PADS_PER_LAYER: usize = HEADS_RECORD * PADS_PER_HEAD;
/// Groups of region R-S: 65,536 cells in 4-cell groups (D17).
pub const RS_GROUPS: u32 = 16_384;
/// Upper-bound model: R-S groups before the exp split, `6,666 + 800 + 33 + 0 = 7,499` (d29 2.1).
pub const Q0_MODEL: u32 = 7_499;
/// Live C-3 fixed home census (`port_layer_list` in `msc_route.rs`): 5 MLP units before heads
/// contribute `swiglu(2) + normed_batch(1) + normed_wide_join(1) + mlp_norm(1) + x2_batch(1) = 6`
/// E-1 port scalars, followed by 12 scalars per head with `av_mm` first (`q = 6 + 12 * h`).
pub const AV_MM_SCALAR_BASE: u32 = 6;
/// Port E-1 scalar stride per attention head (`av_mm(2) + 4x scores_mm(8) + q_join(1) + q_rope(1)`).
pub const AV_MM_HEAD_STRIDE: u32 = 12;
/// Live `O_l` R-S band for E3 masked atom finals (128 blocks x 6 atoms = 768 groups, `8000..8767`),
/// disjoint from port scalars (`0..416`), Part 13 (`417..499`), and D29 pads (`7499..7594`).
pub const E3_ATOM_BAND_BASE: u32 = 8_000;
/// Maximum blocks per attention head supported by the `O_l` E3 atom and round-mask bands.
pub const MAX_E3_BLOCKS: usize = 4;
/// Maximum total round-mask coefficients per E3 block (at record `n_b <= 23`, <= 125 coefficients).
pub const MAX_E3_COEFFS_PER_BLOCK: usize = 512;
/// First 32-cell `R-B` round frame for E3 + X7 TabExp round masks in `O_l` (`8192..10795 < 12117`).
pub const E3_RB_FRAME_BASE: u64 = 8_192;
/// Exclusive upper bound on E3 + X7 TabExp `R-B` frames (strictly below `N3_RG_RB_FRAME_FIRST = 12_117`).
pub const E3_AND_TAB_RB_FRAME_LIMIT: u64 = crate::skel::mask_slot::N3_RG_RB_FRAME_FIRST;
/// Maximum `R-B` round frames used by the 256 port units at `1x4096x16` (`0..2900`).
pub const PORT_RB_FRAMES_RECORD_MAX: u64 = 2_900;

pub const PORT_FULL_X7_RB_FRAME_END: u64 = PORT_RB_FRAMES_RECORD_MAX + 592 + 24;
/// First 32-cell `R-B` round frame for `W6` masked X4/X5 LogUp* fraction trees (`4800..7574 < 8192`).
pub const EXP_LS_RB_FRAME_BASE: u64 = crate::skel::mask_slot::PORT_FULL_X7_RB_FRAME_CAP;
/// Exclusive upper bound on `W6` masked X4/X5 `R-B` frames (strictly below `E3_RB_FRAME_BASE`).
pub const EXP_LS_RB_FRAME_LIMIT: u64 = E3_RB_FRAME_BASE;

pub const EXP_LS_RS_BASE: u32 = 9_000;
/// Exclusive upper bound on `W6` masked X4/X5 `R-S` scalar groups (`E5_FOLD_RS_GROUP = 16,354`).
pub const EXP_LS_RS_LIMIT: u32 = crate::skel::mask_slot::E5_FOLD_RS_GROUP as u32;
/// TOY geometry (lb 11, hb 7, not `ExpCfg::attention`): `W6` X4/X5 `R-B` frames `1338 + 68 + 1338 + 30`.
pub const EXP_LS_RB_FRAMES_RECORD: u64 = 2_774;
/// TOY geometry (lb 11, hb 7): `W6` X4/X5 `R-S` scalar groups `2*(3+422) + 50 + 34`.
pub const EXP_LS_RS_GROUPS_RECORD: u32 = 934;
/// TOY geometry (lb 11): E3 (`32*(18+19+21+23)`) + X7 `TabExp` (`11`) `R-B` frames.
pub const E3_AND_TAB_RB_FRAMES_RECORD: u64 = 32 * (18 + 19 + 21 + 23) + 11;
/// Live `1x4096x16` (`ExpCfg::attention`, lb 25, hb 19): `W6` X4/X5 `R-B` frames `1338+327+1338+192`.
pub const EXP_LS_RB_FRAMES_LIVE: u64 = 3_195;
/// Live `1x4096x16`: `W6` X4/X5 `R-S` scalar groups (`531 + 507`).
pub const EXP_LS_RS_GROUPS_LIVE: u32 = 1_038;
/// Live `1x4096x16`: X7 `TabExp` `R-B` frames (`lb = 25`).
pub const TAB_EXP_RB_FRAMES_LIVE: u64 = 25;
/// Live `1x4096x16`: E3 (`2,592`) + `TabExp` (`25`) `R-B` frames.
pub const E3_AND_TAB_RB_FRAMES_LIVE: u64 = 32 * (18 + 19 + 21 + 23) + TAB_EXP_RB_FRAMES_LIVE;

const _: () = {
    // Disjoint R-B bands inside 12,117 frames (below N3_RG_RB_FRAME_FIRST = 12,117):
    assert!(PORT_RB_FRAMES_RECORD_MAX < PORT_FULL_X7_RB_FRAME_END);
    assert!(PORT_FULL_X7_RB_FRAME_END <= EXP_LS_RB_FRAME_BASE);
    assert!(EXP_LS_RB_FRAME_BASE + EXP_LS_RB_FRAMES_RECORD <= EXP_LS_RB_FRAME_LIMIT);
    assert!(EXP_LS_RB_FRAME_BASE + EXP_LS_RB_FRAMES_LIVE <= EXP_LS_RB_FRAME_LIMIT);
    assert!(E3_RB_FRAME_BASE + E3_AND_TAB_RB_FRAMES_LIVE <= E3_AND_TAB_RB_FRAME_LIMIT);
    assert!(EXP_LS_RS_BASE + EXP_LS_RS_GROUPS_LIVE <= EXP_LS_RS_LIMIT);
    assert!(EXP_LS_RB_FRAME_LIMIT == E3_RB_FRAME_BASE);
    assert!(E3_RB_FRAME_BASE + E3_AND_TAB_RB_FRAMES_RECORD <= E3_AND_TAB_RB_FRAME_LIMIT);
    assert!(E3_AND_TAB_RB_FRAME_LIMIT < 393_216 / 32);
    // Disjoint R-S bands inside E5_FOLD_RS_GROUP (16,354 < RS_GROUPS = 16,384):
    assert!(Q0_MODEL + PADS_PER_LAYER as u32 <= E3_ATOM_BAND_BASE);
    assert!(E3_ATOM_BAND_BASE + (HEADS_RECORD * MAX_E3_BLOCKS * 6) as u32 <= EXP_LS_RS_BASE);
    assert!(EXP_LS_RS_BASE + EXP_LS_RS_GROUPS_RECORD <= EXP_LS_RS_LIMIT);
    assert!(EXP_LS_RS_LIMIT == crate::skel::mask_slot::E5_FOLD_RS_GROUP as u32);
    assert!(EXP_LS_RS_LIMIT < RS_GROUPS);
};
/// Pad label tag of `k_scal_scatter` (`c2p_msc.cuh:92`), 16 bytes.
pub const SCAL_TAG: [u8; 16] = *b"fasr.zf.scal.v1\0";

/// Exact `av_mm` E-1 port scalar home group for attention head `head` (fixes Bug C-3 `6000 + h`).
pub const fn av_mm_home_q(head: usize) -> u32 {
    AV_MM_SCALAR_BASE + AV_MM_HEAD_STRIDE * (head as u32)
}

/// Derive the exact `av_mm` E-1 home group for attention head `head` directly from a live
/// `port_layer_list` (`(site, atoms, optional)`), honoring omitted optional units (`normed_wide_join`,
/// `q_join`). Used to cross-check [`av_mm_home_q`] against the live port schedule (Design 3.5 C-3).
pub fn av_mm_home_q_from_schedule(list: &[(&str, u32, bool)], head: usize) -> Option<u32> {
    let mut q = 0u32;
    let mut seen = 0usize;
    for &(site, atoms, _) in list {
        if site == "av_mm" {
            if seen == head {
                return Some(q);
            }
            seen += 1;
        }
        q = q.checked_add(atoms)?;
    }
    None
}

/// Live `O_l` R-S home group for E3 masked atom `atom` (`0..6`) of `(head, block)`.
pub const fn e3_atom_home_q(head: usize, block: usize, atom: usize) -> u32 {
    E3_ATOM_BAND_BASE + ((head * MAX_E3_BLOCKS + block) * 6 + atom) as u32
}

/// Checked version of [`e3_atom_home_q`]: refuses out-of-range head, block, or atom indices and
/// ensures the group stays strictly below `EXP_LS_RS_BASE` (`9,000`).
pub fn e3_atom_home_q_checked(
    heads: usize,
    blocks: usize,
    head: usize,
    block: usize,
    atom: usize,
) -> Option<u32> {
    if blocks == 0 || blocks > MAX_E3_BLOCKS || head >= heads || block >= blocks || atom >= 6 {
        return None;
    }
    let idx = head.checked_mul(MAX_E3_BLOCKS)?.checked_add(block)?.checked_mul(6)?.checked_add(atom)?;
    let q = E3_ATOM_BAND_BASE.checked_add(u32::try_from(idx).ok()?)?;
    (q < EXP_LS_RS_BASE).then_some(q)
}

/// Lemma A constant-shift factor `f_C = eps / 2^(n_b)` for folding `ba * o_b + K_b` into `SIGMA'_E3,b`.
pub fn v6_e3_const_factor<C: ChallengeField>(eps: C, n_b: u32) -> C {
    eps * pow2::<C>(-(n_b as i64))
}

/// "exp split designated offset not equal to the group sum" (d0 :494, CX-4).
pub const NAME_DESIGNATED: &str = "exp split designated offset not equal to the group sum";
/// "exp split pad read count" (rule READ_COUNTS: pads 2, `m_av` 1, data 1).
pub const NAME_PAD_READ_COUNT: &str = "exp split pad read count";
/// "exp split pad outside the layer home".
pub const NAME_PAD_OUTSIDE: &str = "exp split pad outside the layer home";
/// "exp split pad slot reused" (against every R-S group of `S_O`).
pub const NAME_PAD_REUSED: &str = "exp split pad slot reused";
/// The clear split at `0xF6` (T-CX-4 / T-E25 row; part 10 of `c1b.rs`).
pub const NAME_CLEAR_F6: &str = "exp split in clear at 0xF6";
/// Local name (not in the signed list): the padded form runs at exact `0xF6` only.
pub const NAME_NOT_F6: &str = "exp split padded form only at exact 0xF6";
/// Local name: `m_av` is not an existing av unit scalar of `S_O` (0 new scalars, MAV_LAYOUT).
pub const NAME_MAV_HOME: &str = "exp split m_av is not an av unit scalar of the layer home";
/// Local name: a closing linear claim is not true on the committed `O_l` cells.
pub const NAME_CLOSING: &str = "exp split padded closing";

/// Why the padded split was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum D29Refusal {
    Divisor,
    Sum,
    Shape,
    DesignatedOffset,
    PadReadCount,
    PadOutside,
    PadReused,
    ClearAtF6,
    NotV6zkByte,
    MavHome,
    Closing,
}

impl D29Refusal {
    pub const ALL: [D29Refusal; 11] = [
        D29Refusal::Divisor,
        D29Refusal::Sum,
        D29Refusal::Shape,
        D29Refusal::DesignatedOffset,
        D29Refusal::PadReadCount,
        D29Refusal::PadOutside,
        D29Refusal::PadReused,
        D29Refusal::ClearAtF6,
        D29Refusal::NotV6zkByte,
        D29Refusal::MavHome,
        D29Refusal::Closing,
    ];

    /// The refusal name.
    pub fn name(self) -> &'static str {
        match self {
            D29Refusal::Divisor => NAME_EXP_SPLIT_DIV,
            D29Refusal::Sum => NAME_EXP_SPLIT_SUM,
            D29Refusal::Shape => NAME_EXP_SPLIT_SHAPE,
            D29Refusal::DesignatedOffset => NAME_DESIGNATED,
            D29Refusal::PadReadCount => NAME_PAD_READ_COUNT,
            D29Refusal::PadOutside => NAME_PAD_OUTSIDE,
            D29Refusal::PadReused => NAME_PAD_REUSED,
            D29Refusal::ClearAtF6 => NAME_CLEAR_F6,
            D29Refusal::NotV6zkByte => NAME_NOT_F6,
            D29Refusal::MavHome => NAME_MAV_HOME,
            D29Refusal::Closing => NAME_CLOSING,
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
mod hooks {
    use std::cell::Cell;
    thread_local! {
        pub static OFF: Cell<u32> = const { Cell::new(0) };
        pub static MUT: Cell<u8> = const { Cell::new(0) };
    }
}

/// Is the named check removed on this thread (a removal control)? Tests only.
#[inline]
fn off(r: D29Refusal) -> bool {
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

fn gate(r: D29Refusal, ok: bool) -> Result<(), D29Refusal> {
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
pub fn disable(r: D29Refusal) -> OffGuard {
    let prev = hooks::OFF.with(|m| m.replace(m.get() | (1 << (r as u8))));
    OffGuard(prev)
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for OffGuard {
    fn drop(&mut self) {
        hooks::OFF.with(|m| m.set(self.0));
    }
}

/// Builder defects the tests plant in the verifier-derived closing plan (tests only).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanMutant {
    /// The 0xF5 clear schedule reused at 0xF6: no pad and no `m_av` term (clear split).
    NoPads = 1,
    /// `ba_d` dropped from the `m_av` term of block d (T-CX-4).
    DropBaDOnMav,
    /// Pad 0 left out of the closing of block d (`o_d` omits a pad, A3).
    DropPadFromD,
    /// `m_av` also read by block 0 (A6, 2 reads).
    ExtraMavRead,
    /// Pad 1 weighed `-2` in block d: the designated offset is not the group sum (A3).
    ForgeDesignated,
    /// Pad 0 read by a 3rd claim, block 1 (A6).
    ThirdPadRead,
}

/// Plant a builder defect on this thread until the guard drops.
#[cfg(any(test, feature = "test-support"))]
pub fn plant(m: PlanMutant) -> MutGuard {
    let prev = hooks::MUT.with(|c| c.replace(m as u8));
    MutGuard(prev)
}

/// Restores the planted defect at drop (tests only).
#[cfg(any(test, feature = "test-support"))]
pub struct MutGuard(u8);

#[cfg(any(test, feature = "test-support"))]
impl Drop for MutGuard {
    fn drop(&mut self) {
        hooks::MUT.with(|c| c.set(self.0));
    }
}

/// The byte key: the padded split runs at exact `0xF6` only.
pub fn padded_at(stmt: u8) -> bool {
    is_v6zk(stmt)
}

/// Which form a split is in, as the verifier's schedule knows it (never a wire tag: the
/// clear and the padded split are the same 4 E values on the wire).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitForm {
    Clear,
    Padded,
}

/// Byte gate of a split form. `0xF6`: the clear form is refused by name and the padded form
/// stands. Any other byte: the padded form is refused and the clear form passes (the
/// `c1b_check` gate of `exp.rs` stays the only gate of the clear form at `0xF5`).
pub fn split_form_gate(stmt: u8, form: SplitForm) -> Result<(), D29Refusal> {
    match (padded_at(stmt), form) {
        (true, SplitForm::Clear) => gate(D29Refusal::ClearAtF6, false),
        (true, SplitForm::Padded) => Ok(()),
        (false, SplitForm::Clear) => Ok(()),
        (false, SplitForm::Padded) => gate(D29Refusal::NotV6zkByte, false),
    }
}

/// Block geometry of the split: `n_b = nr + nc` per block, designated block last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitGeom {
    pub n_blocks: Vec<u32>,
    pub designated: usize,
}

impl SplitGeom {
    /// `1x4096x16`: `n_b = [18, 19, 21, 23]`, `d = 3` (`exp.rs` `EXP_SPLIT_NB`).
    pub fn record() -> Self {
        SplitGeom { n_blocks: EXP_SPLIT_NB.to_vec(), designated: EXP_SPLIT_DESIGNATED }
    }

    /// The geometry of a layer statement: `n_b` from the cover, designated = last block.
    pub fn of_layer(ex: &ExpLayer) -> Self {
        let m = ex.blocks().len();
        SplitGeom { n_blocks: (0..m).map(|b| ex.n_b(b) as u32).collect(), designated: m - 1 }
    }

    /// Pads per head: every block but the designated one.
    pub fn pads_per_head(&self) -> usize {
        self.n_blocks.len().saturating_sub(1)
    }
}

/// An R-S group of oracle 1 of `O_home`: group `q` at cell `B + 393,216 + 4 q`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slot {
    pub home: u32,
    pub q: u32,
}

/// The slots of 1 head: its pads (block order) and its `m_av` (the av unit's E-1 scalar).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadSlots {
    pub pads: Vec<Slot>,
    pub m_av: Slot,
}

/// The pad slots of 1 layer and the other R-S groups of `S_O` (unit scalars incl. the av
/// E-1 scalars, the 800 and 33 further groups): the verifier's slot census (C-CENSUS).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPads {
    pub layer: u32,
    pub heads: Vec<HeadSlots>,
    pub others: BTreeSet<u32>,
}

impl LayerPads {
    /// The upper-bound model of d29 2.1 (NOT the layout of record; `q` comes from the D2
    /// census): `others = 0..Q0`, pad `(h, j)` at `q = Q0 + 3 h + j`, `m_av` of head `h` at
    /// `6,000 + h` (inside the unit scalars).
    pub fn model(layer: u32, heads: usize, pads_per_head: usize) -> Self {
        let others = (0..Q0_MODEL).collect();
        let heads = (0..heads)
            .map(|h| HeadSlots {
                pads: (0..pads_per_head)
                    .map(|j| Slot { home: layer, q: Q0_MODEL + (pads_per_head * h + j) as u32 })
                    .collect(),
                m_av: Slot { home: layer, q: 6_000 + h as u32 },
            })
            .collect();
        LayerPads { layer, heads, others }
    }

    /// Live C-3 fixed home census for `0xF6`: `m_av` of head `h` sits at the `av_mm` unit's own
    /// E-1 port scalar `q = 6 + 12 * h` (never the stale model slot `6,000 + h`), and pads sit at
    /// `Q0_MODEL + pads_per_head * h + j` (`7499..7594` at 32 heads x 3 pads).
    pub fn live_v6(layer: u32, heads: usize, pads_per_head: usize) -> Self {
        let others = (0..Q0_MODEL).collect();
        let heads = (0..heads)
            .map(|h| HeadSlots {
                pads: (0..pads_per_head)
                    .map(|j| Slot { home: layer, q: Q0_MODEL + (pads_per_head * h + j) as u32 })
                    .collect(),
                m_av: Slot { home: layer, q: av_mm_home_q(h) },
            })
            .collect();
        LayerPads { layer, heads, others }
    }

    /// Live `0xF6` slot check: enforces [`Self::check`] AND Bug C-3 (`m_av` at `av_mm_home_q(h)`,
    /// never the stale `6,000 + h` model slot).
    pub fn check_v6_live(&self, geom: &SplitGeom) -> Result<(), D29Refusal> {
        self.check(geom)?;
        for (h, hs) in self.heads.iter().enumerate() {
            gate(D29Refusal::MavHome, hs.m_av.q == av_mm_home_q(h))?;
        }
        Ok(())
    }

    /// Slot rules (A7, A8): pads in the layer home and in R-S, distinct from every other R-S
    /// group of `S_O` and from each other; `m_av` is an existing scalar read by 1 head.
    pub fn check(&self, geom: &SplitGeom) -> Result<(), D29Refusal> {
        let per = geom.pads_per_head();
        gate(D29Refusal::Shape, per > 0 && self.heads.iter().all(|h| h.pads.len() == per))?;
        let in_home = |s: &Slot| s.home == self.layer && s.q < RS_GROUPS;
        let mut seen = BTreeSet::new();
        for hs in &self.heads {
            for s in &hs.pads {
                gate(D29Refusal::PadOutside, in_home(s))?;
                let fresh = !self.others.contains(&s.q);
                let first = seen.insert(s.q);
                gate(D29Refusal::PadReused, fresh && first)?;
            }
        }
        let mut mav_seen = BTreeSet::new();
        for hs in &self.heads {
            let s = &hs.m_av;
            gate(D29Refusal::PadOutside, in_home(s))?;
            gate(D29Refusal::MavHome, self.others.contains(&s.q) && !seen.contains(&s.q))?;
            gate(D29Refusal::PadReadCount, mav_seen.insert(s.q))?;
        }
        Ok(())
    }
}

/// Public scalars of the closings: `F_b = eps_b ba_b` (nonzero), `kappa = y (1 - y)`.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitPublic<C> {
    pub ba: Vec<C>,
    pub eps: Vec<C>,
    pub kappa: C,
}

impl<C: ChallengeField> SplitPublic<C> {
    /// Stand-in squeezes under `exp/batch`: `ba_b` for each block, `eps_b`, then `y`.
    pub fn draw<F: FsChain>(ch: &mut F, blocks: usize) -> Self {
        let ba = challenges::<C, F>(ch, EXP_BATCH, blocks);
        let eps = challenges::<C, F>(ch, EXP_BATCH, blocks);
        let y = C::challenge(ch, EXP_BATCH);
        SplitPublic { ba, eps, kappa: y * (C::one() - y) }
    }

    /// `F_b = eps_b ba_b`.
    pub fn f(&self, b: usize) -> C {
        self.eps[b] * self.ba[b]
    }
}

/// A cell a closing term reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    /// The data cells of block `b` (its R-B round-mask block, the committed `v_b`).
    Data(usize),
    /// A pad group.
    Pad(Slot),
    /// The `m_av` group.
    Mav(Slot),
}

/// One term of a closing linear claim: `coef * value(cell)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Term<C> {
    pub cell: Cell,
    pub coef: C,
}

/// The 4 closing linear claims of 1 head in `O_l` (CX-4 shape), 1 per block.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosingPlan<C> {
    pub blocks: Vec<Vec<Term<C>>>,
}

/// `lam_b = 2^(n_b - D_b)`: the offset scale the closing sees (1 under PD).
fn lams_of<C: ChallengeField>(n: &[u32], dv: &[u32]) -> Vec<C> {
    n.iter().zip(dv).map(|(&nb, &db)| pow2::<C>(nb as i64 - db as i64)).collect()
}

/// The closing plan of 1 head, derived from public values only (never from the prover).
/// Block `b != d`: `F_b v_b + F_b lam_b m_b`. Block `d`: `F_d v_d + F_d lam_d (kappa m_av
/// - sum m_b)`. Each pad is read by 2 claims, `m_av` by 1, the data cells by 1.
pub fn build_plan<C: ChallengeField>(
    geom: &SplitGeom,
    slots: &HeadSlots,
    public: &SplitPublic<C>,
    lams: &[C],
) -> ClosingPlan<C> {
    let (m, d) = (geom.n_blocks.len(), geom.designated);
    let mut blocks = Vec::with_capacity(m);
    for b in 0..m {
        let f = public.f(b);
        let mut ts = vec![Term { cell: Cell::Data(b), coef: f }];
        if b < d {
            ts.push(Term { cell: Cell::Pad(slots.pads[b]), coef: f * lams[b] });
        } else {
            ts.push(Term { cell: Cell::Mav(slots.m_av), coef: f * lams[b] * public.kappa });
            for s in &slots.pads {
                ts.push(Term { cell: Cell::Pad(*s), coef: -(f * lams[b]) });
            }
        }
        blocks.push(ts);
    }
    #[allow(unused_mut)]
    let mut plan = ClosingPlan { blocks };
    #[cfg(any(test, feature = "test-support"))]
    plant_defect(&mut plan, geom, slots, public, lams);
    plan
}

#[cfg(any(test, feature = "test-support"))]
fn plant_defect<C: ChallengeField>(
    plan: &mut ClosingPlan<C>,
    geom: &SplitGeom,
    slots: &HeadSlots,
    public: &SplitPublic<C>,
    lams: &[C],
) {
    let d = geom.designated;
    match hooks::MUT.with(|c| c.get()) {
        x if x == PlanMutant::NoPads as u8 => {
            for b in plan.blocks.iter_mut() {
                b.retain(|t| matches!(t.cell, Cell::Data(_)));
            }
        }
        x if x == PlanMutant::DropBaDOnMav as u8 => {
            let want = public.f(d) * lams[d] * public.kappa;
            let eps_only = public.eps[d] * lams[d] * public.kappa;
            for t in plan.blocks[d].iter_mut() {
                if t.cell == Cell::Mav(slots.m_av) && t.coef == want {
                    t.coef = eps_only;
                }
            }
        }
        x if x == PlanMutant::DropPadFromD as u8 => {
            plan.blocks[d].retain(|t| t.cell != Cell::Pad(slots.pads[0]));
        }
        x if x == PlanMutant::ExtraMavRead as u8 => {
            let c = public.f(0) * lams[0] * public.kappa;
            plan.blocks[0].push(Term { cell: Cell::Mav(slots.m_av), coef: c });
        }
        x if x == PlanMutant::ForgeDesignated as u8 => {
            for t in plan.blocks[d].iter_mut() {
                if t.cell == Cell::Pad(slots.pads[1]) {
                    t.coef = t.coef + t.coef;
                }
            }
        }
        x if x == PlanMutant::ThirdPadRead as u8 => {
            let c = public.f(1) * lams[1];
            plan.blocks[1].push(Term { cell: Cell::Pad(slots.pads[0]), coef: c });
        }
        _ => {}
    }
}

/// The committed `O_l` as the verifier sees it: 1 linear claim per closing, accepted iff
/// it is true on the cells the commitment binds (the C2' `lin_tie_open` role).
pub trait PadHomeOpen<C> {
    fn open_lin(&self, block: usize, terms: &[Term<C>], value: C) -> bool;
}

fn coef_of<C: ChallengeField>(ts: &[Term<C>], cell: Cell) -> Option<C> {
    ts.iter().find(|t| t.cell == cell).map(|t| t.coef)
}

/// The plan checks (invariants of the derived plan, each with its refusal name).
fn check_plan<C: ChallengeField>(
    geom: &SplitGeom,
    slots: &HeadSlots,
    public: &SplitPublic<C>,
    lams: &[C],
    plan: &ClosingPlan<C>,
) -> Result<(), D29Refusal> {
    let (m, d) = (geom.n_blocks.len(), geom.designated);
    gate(D29Refusal::Shape, plan.blocks.len() == m)?;
    // The clear split: no pad and no m_av term anywhere (the 0xF5 form).
    let secret_terms = plan.blocks.iter().flatten().any(|t| !matches!(t.cell, Cell::Data(_)));
    gate(D29Refusal::ClearAtF6, secret_terms)?;
    // Designated offset: o_b = m_b (b != d), o_d = kappa m_av - sum m_b, each at F_b lam_b.
    let fd = public.f(d) * lams[d];
    let bd = &plan.blocks[d];
    let ok_d = slots.pads.iter().all(|s| coef_of(bd, Cell::Pad(*s)) == Some(-fd))
        && coef_of(bd, Cell::Mav(slots.m_av)) == Some(fd * public.kappa);
    let ok_b = (0..d).all(|b| coef_of(&plan.blocks[b], Cell::Pad(slots.pads[b])) == Some(public.f(b) * lams[b]));
    gate(D29Refusal::DesignatedOffset, ok_d && ok_b)?;
    // Read counts: pads 2, m_av 1, data cells 1 (each in its own block).
    let mut pad_reads = vec![0usize; slots.pads.len()];
    let (mut mav_reads, mut data_reads, mut foreign) = (0usize, vec![0usize; m], 0usize);
    for (b, ts) in plan.blocks.iter().enumerate() {
        for t in ts {
            match t.cell {
                Cell::Data(x) if x == b => data_reads[b] += 1,
                Cell::Pad(s) => match slots.pads.iter().position(|p| *p == s) {
                    Some(j) => pad_reads[j] += 1,
                    None => foreign += 1,
                },
                Cell::Mav(s) if s == slots.m_av => mav_reads += 1,
                _ => foreign += 1,
            }
        }
    }
    let ok = foreign == 0
        && mav_reads == 1
        && pad_reads.iter().all(|&c| c == 2)
        && data_reads.iter().all(|&c| c == 1);
    gate(D29Refusal::PadReadCount, ok)
}

/// `verify_exp_split_pd` as the 0xF6 verifier calls it: the names map to [`D29Refusal`].
/// A removed check (tests only) re-runs the rest, so a removal control is exact.
fn pd<C: ChallengeField>(geom: &SplitGeom, divisors: &[u32], a: C, u: &[C]) -> Result<Vec<C>, D29Refusal> {
    let name = match verify_exp_split_pd(&geom.n_blocks, divisors, geom.designated, a, u) {
        Ok(l) => return Ok(l),
        Err((name, _)) => name,
    };
    let r = if name == NAME_EXP_SPLIT_DIV {
        D29Refusal::Divisor
    } else if name == NAME_EXP_SPLIT_SUM {
        D29Refusal::Sum
    } else {
        D29Refusal::Shape
    };
    if r == D29Refusal::Shape || !off(r) {
        return Err(r);
    }
    match r {
        D29Refusal::Divisor => {
            // Divisor removed: the sum check still runs, the closings use lam_b from D_b.
            match verify_exp_split_pd(&geom.n_blocks, &geom.n_blocks, geom.designated, a, u) {
                Ok(_) => Ok(lams_of(&geom.n_blocks, divisors)),
                Err(_) if off(D29Refusal::Sum) => Ok(lams_of(&geom.n_blocks, divisors)),
                Err(_) => Err(D29Refusal::Sum),
            }
        }
        _ => Ok(lams_of(&geom.n_blocks, divisors)),
    }
}

/// Inputs of the production `0xF6` verifier for 1 head.
pub struct PaddedIn<'a, C> {
    /// The statement byte: the padded form runs at exact `0xF6` only.
    pub stmt: u8,
    pub geom: &'a SplitGeom,
    /// The block divisor logs `D_b` of the closings (Precondition PD: `D_b = n_b`).
    pub divisors: &'a [u32],
    /// The consumer's masked final `a = V + kappa m_av` (the av unit's claim value).
    pub a: C,
    /// The 4 wire values `u_b` of `EXP_SPLIT`.
    pub u: &'a [C],
    pub public: &'a SplitPublic<C>,
    pub layer: &'a LayerPads,
    pub head: usize,
}

/// The production verifier of the padded exp split of head `head` at `0xF6` (d29 r2 2.5).
/// Order: byte, shape, slot rules, PD (divisor, sum), plan checks (clear, designated offset,
/// read counts), then the 4 closing openings. Returns `lam_b` (all 1 under PD).
pub fn verify_exp_split_padded<C: ChallengeField, O: PadHomeOpen<C>>(
    i: &PaddedIn<'_, C>,
    open: &O,
) -> Result<Vec<C>, D29Refusal> {
    gate(D29Refusal::NotV6zkByte, padded_at(i.stmt))?;
    let (m, d) = (i.geom.n_blocks.len(), i.geom.designated);
    gate(
        D29Refusal::Shape,
        m >= 2
            && d == m - 1
            && i.u.len() == m
            && i.divisors.len() == m
            && i.public.ba.len() == m
            && i.public.eps.len() == m
            && i.head < i.layer.heads.len(),
    )?;
    i.layer.check(i.geom)?;
    let slots = &i.layer.heads[i.head];
    let lams = pd(i.geom, i.divisors, i.a, i.u)?;
    let plan = build_plan(i.geom, slots, i.public, &lams);
    check_plan(i.geom, slots, i.public, &lams, &plan)?;
    for (b, ts) in plan.blocks.iter().enumerate() {
        gate(D29Refusal::Closing, open.open_lin(b, ts, i.public.f(b) * i.u[b]))?;
    }
    Ok(lams)
}

/// Head route at `0xF6` (`exp.rs`): Precondition PD on the layer's own block sizes and the
/// split sum against the consumer claim `y`. `D_b = n_b` by construction here, so the sum
/// is the live check; a builder that derives `D_b` otherwise is refused by name.
pub fn head_gate<C: ChallengeField>(ex: &ExpLayer, y: C, split: &[C]) -> Result<(), D29Refusal> {
    let g = SplitGeom::of_layer(ex);
    let dv = g.n_blocks.clone();
    pd(&g, &dv, y, split).map(|_| ())
}

/// `kappa = 0` check of the transcript point: a prover refuses it (`2 / p^3` per head).
pub fn kappa_nonzero<C: ChallengeField>(public: &SplitPublic<C>) -> bool {
    public.kappa != C::zero()
}

#[cfg(any(test, feature = "test-support"))]
pub mod reference {
    //! Reference prover side and model opener (tests and `test-support` only). 1 author with
    //! the verifier: the separate-author twin (L-093) is owed with the device kernels.
    use super::*;
    use crate::fasr_next::field::B;
    use ark_ff::{Field, Zero};
    use std::collections::BTreeMap;

    /// Goldilocks modulus.
    pub const P: u64 = 0xFFFF_FFFF_0000_0001;

    /// The pad PRF of `k_scal_scatter` (`c2p_msc.cuh:14-23`): keyed BLAKE3 of the seed over
    /// `tag || u32 space || u32 q || u64 t` (1 compression), read as a LE u256, reduced by
    /// the 4-step chain `r = w3`, `r = r 2^64 + w_k mod p` for `k = 2, 1, 0`.
    pub fn kind_value(seed: &[u8; 32], tag: &[u8; 16], space: u32, q: u32, t: u64) -> u64 {
        let mut m = [0u8; 32];
        m[..16].copy_from_slice(tag);
        m[16..20].copy_from_slice(&space.to_le_bytes());
        m[20..24].copy_from_slice(&q.to_le_bytes());
        m[24..].copy_from_slice(&t.to_le_bytes());
        let h = *blake3::keyed_hash(seed, &m).as_bytes();
        reduce_chain(&h)
    }

    fn word(h: &[u8; 32], k: usize) -> u64 {
        u64::from_le_bytes(h[8 * k..8 * k + 8].try_into().unwrap())
    }

    /// The fixed 4-step chain of the kernel.
    pub fn reduce_chain(h: &[u8; 32]) -> u64 {
        let mut r = word(h, 3);
        if r >= P {
            r -= P;
        }
        for k in (0..3).rev() {
            r = ((((r as u128) << 64) | word(h, k) as u128) % (P as u128)) as u64;
        }
        r
    }

    /// Independent reduction: `sum w_k (2^(64 k) mod p) mod p`, powers by doubling.
    pub fn reduce_ref(h: &[u8; 32]) -> u64 {
        let mut pw = 1u64;
        let mut acc = 0u128;
        for k in 0..4 {
            acc = (acc + (word(h, k) as u128 % P as u128) * pw as u128) % P as u128;
            for _ in 0..64 {
                pw = ((pw as u128 * 2) % P as u128) as u64;
            }
        }
        acc as u64
    }

    /// The pad (or scalar) value of slot `(home, q)`: 3 draws `t = 0..2` as the coordinates.
    /// The PRF space of layer `l` is `1 + l` (`layer_space`, d0 D7); space 0 is `O_end`.
    pub fn slot_value<C: ChallengeField>(seed: &[u8; 32], s: Slot) -> C {
        let space = crate::skel::mask_slot::layer_space(s.home);
        let cs: Vec<B> = (0..C::DEGREE as u64).map(|t| B::from(kind_value(seed, &SCAL_TAG, space, s.q, t))).collect();
        C::from_coords(&cs).expect("DEGREE coordinates")
    }

    /// The secret side of 1 head.
    #[derive(Clone, Debug)]
    pub struct SplitSecret<C> {
        pub v: Vec<C>,
        pub pads: Vec<C>,
        pub m_av: C,
    }

    impl<C: ChallengeField> SplitSecret<C> {
        /// Pads and `m_av` from the seed at the head's slots, block values `v`.
        pub fn from_seed(seed: &[u8; 32], slots: &HeadSlots, v: Vec<C>) -> Self {
            SplitSecret {
                v,
                pads: slots.pads.iter().map(|&s| slot_value::<C>(seed, s)).collect(),
                m_av: slot_value::<C>(seed, slots.m_av),
            }
        }

        /// `V = sum v_b`.
        pub fn total(&self) -> C {
            self.v.iter().fold(C::zero(), |a, &x| a + x)
        }

        /// The wire of the closing relations at scale `lams`: `a = V + kappa m_av`,
        /// `u_b = v_b + lam_b m_b`, `u_d = v_d + lam_d (kappa m_av - sum m_b)`. At `lam = 1`
        /// the offsets sum to `kappa m_av` and `sum u_b = a`.
        pub fn wire(&self, geom: &SplitGeom, lams: &[C], kappa: C) -> (C, Vec<C>) {
            let d = geom.designated;
            let a = self.total() + kappa * self.m_av;
            let pad_sum = self.pads.iter().fold(C::zero(), |s, &x| s + x);
            let mut u: Vec<C> = (0..d).map(|b| self.v[b] + lams[b] * self.pads[b]).collect();
            u.push(self.v[d] + lams[d] * (kappa * self.m_av - pad_sum));
            (a, u)
        }

        /// The committed `O_l` cells of this head.
        pub fn home(&self, slots: &HeadSlots) -> HomeModel<C> {
            let mut cells = BTreeMap::new();
            for (s, &p) in slots.pads.iter().zip(&self.pads) {
                cells.insert(*s, p);
            }
            cells.insert(slots.m_av, self.m_av);
            HomeModel { data: self.v.clone(), cells }
        }
    }

    /// Model of the committed `O_l` cells the closings bind.
    #[derive(Clone, Debug)]
    pub struct HomeModel<C> {
        pub data: Vec<C>,
        pub cells: BTreeMap<Slot, C>,
    }

    impl<C: ChallengeField> PadHomeOpen<C> for HomeModel<C> {
        fn open_lin(&self, _block: usize, terms: &[Term<C>], value: C) -> bool {
            let mut sum = C::zero();
            for t in terms {
                let x = match t.cell {
                    Cell::Data(b) => self.data.get(b).copied(),
                    Cell::Pad(s) | Cell::Mav(s) => self.cells.get(&s).copied(),
                };
                match x {
                    Some(x) => sum += t.coef * x,
                    None => return false,
                }
            }
            sum == value
        }
    }

    /// The leak gate (T-E25 row "exp split padded under 0x07"): the sent `u_b` must differ from
    /// the clear `v_b` for every block. Pads forced to 0 must fail it.
    pub fn leak_gate<C: ChallengeField>(u: &[C], v: &[C]) -> Result<(), D29Refusal> {
        if u.iter().zip(v).any(|(a, b)| a == b) {
            Err(D29Refusal::ClearAtF6)
        } else {
            Ok(())
        }
    }

    /// `eq(g, i)` for `i = 0..2^g.len()` (bit `k` of `i` selects `g[k]`).
    pub fn eq_weights<C: ChallengeField>(g: &[C]) -> Vec<C> {
        (0..1usize << g.len())
            .map(|i| {
                g.iter().enumerate().fold(C::one(), |a, (k, &x)| a * if (i >> k) & 1 == 1 { x } else { C::one() - x })
            })
            .collect()
    }

    /// Rank over `GF(p)` of `A_data`: block diagonal, 3 rows per closing (the coordinates of
    /// `sum_i w_i rho_i` with `rho_i` in `GF(p)`), `weights[b]` = the `w_i` of closing `b`.
    /// Rank `3 * blocks` is the C-RANK condition of the simulation lemma (12 for 4 blocks).
    pub fn data_rank<C: ChallengeField>(weights: &[Vec<C>]) -> usize {
        let cols: usize = weights.iter().map(|w| w.len()).sum();
        let mut rows: Vec<Vec<B>> = Vec::new();
        let mut off = 0;
        for w in weights {
            for t in 0..C::DEGREE {
                let mut r = vec![B::zero(); cols];
                for (i, x) in w.iter().enumerate() {
                    r[off + i] = x.coords()[t];
                }
                rows.push(r);
            }
            off += w.len();
        }
        let (mut rank, n) = (0usize, rows.len());
        for c in 0..cols {
            let Some(p) = (rank..n).find(|&r| !rows[r][c].is_zero()) else { continue };
            rows.swap(rank, p);
            let inv = rows[rank][c].inverse().expect("nonzero pivot");
            for r in 0..n {
                if r != rank && !rows[r][c].is_zero() {
                    let f = rows[r][c] * inv;
                    let pivot = rows[rank].clone();
                    for (x, y) in rows[r].iter_mut().zip(&pivot) {
                        *x -= f * *y;
                    }
                }
            }
            rank += 1;
            if rank == n {
                break;
            }
        }
        rank
    }
}
