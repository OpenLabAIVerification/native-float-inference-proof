#![cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]

use std::collections::BTreeMap;

use ark_ff::Zero;
use zkml_reduction::fasr_next::c2p::msc::MSC_SLOT_CELLS;
use zkml_reduction::fasr_next::n3_slot0::mode_t::N3_MG_LAYER15_RS_GROUP;
use zkml_reduction::fasr_next::requant::pow2;
use zkml_reduction::fasr_next::rld::{
    rld_record_degs, RldBatchSpec, B1_ATOMS, GATE_ATOMS, RLD18_ATOMS, RLD23_ATOMS,
};
use zkml_reduction::fasr_next::t39b_plan::{
    q_s401_mat_rs, q_s401_mat_rs_at, MaskCellId, MaskedLsPairSlots, SinkGSlots, T39bLayerPlan,
    Q_S401_MAT_RS_V7, RLD18_CAST_V0, RLD23_CAST_MLP_OUT, RLD23_CAST_X2, RLD23_CAST_X3,
    RS_BLOCK32_FRAME_BASE, RS_BLOCK32_GROUPS, RsRange, SINK_G_RB_FRAMES, T39B_FRAME_ADDR_LIMIT,
};
use zkml_reduction::fasr_next::t39b_wire::RldKind;
use zkml_reduction::goldilocks::Goldilocks3 as Gl3;
use zkml_reduction::resident::reduce::masked_port as mp;
use zkml_reduction::skel::mask_slot::{
    active_oend_stmt_byte, layer_space, oend_v6_scal_rel_cell, q_splits_head_at,
    q_splits_mlp_out_to_down, q_v6_gate_to_gate, q_v6_v_to_wv, HeadGeo, N3_MG_X2_RS_GROUP,
    OEND_C1B_V6_T39B, OEND_SPLITS_HEAD_ATS, OEND_SPLITS_MLP_OUT_TO_DOWN, OEND_T39B_HEADS,
    OEND_T39B_KV_HEADS, OEND_T39B_LAYERS, ROUND_FRAME, R_B_MAX_FRAMES, R_B_START, R_S_GROUPS,
};
use zkml_reduction::wipe::{scrub_vec, SecretVec};
use zkml_verifier::fasr_next::is_v6zk;

use crate::c2p_gpu::{GpuSeed, MaskSlot};
use crate::gpu1to1::ak3_mem::{Class, DevBuf, Stream};
use crate::gpu1to1::ak3_msc::SecSlice;
use crate::gpu1to1::ak3_rld::{sink_g_degree_schedule, words_gl3, FullMasks};
use crate::gpu_ft_rtie::{w6_d2d, w6_zero, GpuExpLsPairMasksDev};
use crate::resident::reduce::s401::{S401Secret, X2Ctx, X3Ctx, NAME_S401_KAPPA_ZERO};
use crate::resident::reduce::{home_scalar_from, scal_m_noscrub};
use crate::skel::msc_route::SLOT_WINDOW;

/// MSC instance of every T39b R-B frame (D3). Disjoint from `0x0001_xxxx` (E3 rounds),
/// `0x0002_xxxx` (E3 atoms), `0x0003_0001..06` (`ak3_v6den`), `0x0005_0000` (`INST_N3T_SEED`),
/// the small insts below `0x1_0000` (x7_place, RTIE, HEADFT) and `0x3000..0x3002` (`O_end`).
pub const INST_T39B_RB: u32 = 0x0004_0000;

/// Refusal: a spec, plan or slot list whose shape is not the record T39b shape.
pub const NAME_T39B_MASK_SHAPE: &str = "t39b_masks: spec, plan or slot shape mismatch";
/// Refusal: a mask home outside the T39b bands (layer R-S, `O_end` q `0..=527`, `1409..=1552`).
pub const NAME_T39B_MASK_HOME: &str = "t39b_masks: mask home outside the T39b bands";
/// Refusal: 1 mask home read twice inside 1 consumer (ZM-7 single reader).
pub const NAME_T39B_MASK_DUP: &str = "t39b_masks: a mask home is read twice in 1 consumer";
/// Refusal: a write window outside the layer mask slot or over the committed data.
pub const NAME_T39B_MASK_RANGE: &str = "t39b_masks: write window outside the layer mask slot";
/// Refusal: a device derivation, copy, sync or scrub failed.
pub const NAME_T39B_MASK_DEV: &str = "t39b_masks: device derivation, copy or scrub failed";

const LAYERS: u32 = OEND_T39B_LAYERS as u32;
const LAST_LAYER: u32 = LAYERS - 1;
/// Words of 1 pair round slot: a degree-4 round has 5 coefficients of 3 words.
const PAIR_SLOT_WORDS: usize = 15;
/// The 2 `O_end` T39b scalar bands `[first, last]`: "splits" and the `0xF6` tail band.
const OEND_T39B_BANDS: [(u64, u64); 2] = [
    (OEND_SPLITS_HEAD_ATS.q_first, OEND_SPLITS_MLP_OUT_TO_DOWN.q_last),
    (OEND_C1B_V6_T39B.q_first, OEND_C1B_V6_T39B.q_last),
];

/// Where one mask scalar lives: layer `l` R-S group `q` (D1) or `O_end` group `q` (D2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Home {
    Layer { l: u32, q: u32 },
    OEnd { q: u32 },
}

impl Home {
    /// `(space, q)` of the `fasr.zf.scal.v1` label.
    fn key(self) -> (u32, u32) {
        match self {
            Home::Layer { l, q } => (layer_space(l), q),
            Home::OEnd { q } => (0, q),
        }
    }
}

fn oend_t39b_q(q: u64) -> bool {
    OEND_T39B_BANDS.iter().any(|&(a, b)| (a..=b).contains(&q))
}

fn check_home(h: Home) -> Result<(), String> {
    match h {
        Home::Layer { l, q } if l < LAYERS && u64::from(q) < R_S_GROUPS => Ok(()),
        Home::OEnd { q } if oend_t39b_q(u64::from(q)) => Ok(()),
        _ => Err(format!("{NAME_T39B_MASK_HOME}: {h:?}")),
    }
}

/// Statement-dispatched record T39b plan of layer `l`: calls `t39b_specs::layer_plan_at_stmt`.
/// At `0xF6` (or any non-`0xF7` byte), identical to `layer_plan_at(l)`; at `0xF7`, returns the
/// all-16-layer `G_N3` depth-20 + 2x `SinkG` plan with `rs_limit = 15,856`.
pub fn layer_plan_at(stmt: u8, l: u32) -> Result<T39bLayerPlan, String> {
    if l >= LAYERS {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: layer {l} >= {LAYERS}"));
    }
    zkml_reduction::fasr_next::t39b_specs::layer_plan_at_stmt(stmt, l as u16)
}

/// The record T39b plan of layer `l` at the active statement byte (`active_oend_stmt_byte()`).
pub fn layer_plan(l: u32) -> Result<T39bLayerPlan, String> {
    layer_plan_at(active_oend_stmt_byte(), l)
}

/// D4: the homes of every atom of consumer `kind` of layer `l`. The atom mask is the sum of
/// the scalars at its homes. Refused by name: a plan of another layer.
pub fn atom_homes(plan: &T39bLayerPlan, l: u32, kind: RldKind) -> Result<Vec<Vec<Home>>, String> {
    let plan_matches_layer = if plan.sink_g_x2.is_some() {
        plan.q_s401_mat_rs == Q_S401_MAT_RS_V7 && plan.config.has_head_x_l15 == (l == LAST_LAYER)
    } else {
        plan.q_s401_mat_rs == q_s401_mat_rs(l as usize) && plan.config.has_head_x_l15 == (l == LAST_LAYER)
    };
    if l >= LAYERS || !plan_matches_layer {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: plan does not belong to layer {l}"));
    }
    let (cons, n) = match kind {
        RldKind::Rld18 => (plan.rld18, RLD18_ATOMS),
        RldKind::Rld23 => (plan.rld23, RLD23_ATOMS),
        RldKind::Gate => (plan.gate, GATE_ATOMS),
        RldKind::B1 => (plan.b1, B1_ATOMS),
    };
    if cons.atom_rs.len() as usize != n {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: {kind:?} plan atoms {} != {n}", cons.atom_rs.len()));
    }
    let lu = u64::from(l);
    let oend = |q: u64| Home::OEnd { q: q as u32 };
    let mut homes: Vec<Vec<Home>> =
        (0..n as u32).map(|i| vec![Home::Layer { l, q: cons.atom_rs.start + i }]).collect();
    match kind {
        RldKind::Rld23 => {
            homes[3 * RLD23_CAST_X3].push(Home::Layer { l, q: plan.q_s401_mat_rs });
            homes[3 * RLD23_CAST_X2].extend((0..OEND_T39B_HEADS).map(|h| oend(q_splits_head_at(lu, h))));
            homes[3 * RLD23_CAST_MLP_OUT] = vec![oend(q_splits_mlp_out_to_down(lu))];
        }
        RldKind::Gate => homes[0] = vec![oend(q_v6_gate_to_gate(lu))],
        RldKind::Rld18 => {
            for g in 0..OEND_T39B_KV_HEADS {
                homes[3 * (RLD18_CAST_V0 + g as usize)] = vec![oend(q_v6_v_to_wv(lu, g))];
            }
        }
        RldKind::B1 => {}
    }
    Ok(homes)
}

/// D1/D2: the mask scalar at `h`, read from the seed (1 named host copy).
pub fn home_scalar(seed: &GpuSeed, h: Home) -> Result<S401Secret, String> {
    check_home(h)?;
    let (space, q) = h.key();
    // Secret-class: `scal_words` copies 4 words to the host; `home_scalar_from` zeroes them.
    let mut words = Vec::new();
    let m = home_scalar_from(seed, space, q, &mut words);
    scrub_vec(&mut words);
    m.map(S401Secret::new)
}

/// Secret-class: host mask values, scrubbed on drop and unwind.
struct SecGl3s(Vec<Gl3>);

impl Drop for SecGl3s {
    fn drop(&mut self) {
        scrub_vec(&mut self.0);
    }
}

/// Secret-class: 1 host mask value, volatile-zeroed on drop and unwind.
struct SecGl3(Gl3);

impl Drop for SecGl3 {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid, aligned `Gl3`; the volatile store keeps the zeroing.
        unsafe { std::ptr::write_volatile(&mut self.0, Gl3::zero()) };
    }
}

/// Secret-class: the 4 cells of every fetched home group (1 `scal_words` call per run of
/// consecutive groups), held in a `SecretVec` scrubbed on drop and unwind.
struct HomeWords {
    homes: Vec<Home>,
    words: SecretVec<u64>,
}

impl HomeWords {
    fn fetch(seed: &GpuSeed, mut homes: Vec<Home>) -> Result<Self, String> {
        homes.sort_unstable();
        homes.dedup();
        let mut words = SecretVec::new(vec![0u64; 4 * homes.len()]);
        let mut i = 0;
        while i < homes.len() {
            let (space, q0) = homes[i].key();
            let mut j = i + 1;
            while j < homes.len() && homes[j].key() == (space, q0 + (j - i) as u32) {
                j += 1;
            }
            let run = SecretVec::new(
                seed.scal_words(space, q0, (j - i) as u32)
                    .map_err(|e| format!("{NAME_T39B_MASK_DEV}: scal_words {e:?}"))?,
            );
            if run.len() != 4 * (j - i) {
                return Err(format!("{NAME_T39B_MASK_DEV}: scal_words gave {} words", run.len()));
            }
            words[4 * i..4 * j].copy_from_slice(&run);
            i = j;
        }
        Ok(Self { homes, words })
    }

    fn get(&self, h: Home) -> Result<Gl3, String> {
        let k = self.homes.binary_search(&h).map_err(|_| format!("{NAME_T39B_MASK_HOME}: {h:?} not fetched"))?;
        Ok(scal_m_noscrub(&self.words[4 * k..4 * k + 3]))
    }
}

/// D3 coefficients of the frames `rb_start..` of degrees `degs` (round `j` from `sum_{i<j} (d_i + 1)`).
fn frame_effs(seed: &GpuSeed, space: u32, rb_start: u64, degs: &[usize]) -> Result<SecGl3s, String> {
    if rb_start.checked_add(degs.len() as u64).is_none_or(|end| end > R_B_MAX_FRAMES) {
        return Err(format!("{NAME_T39B_MASK_RANGE}: frames {rb_start}+{} past R-B", degs.len()));
    }
    let n_eff: usize = degs.iter().map(|d| d + 1).sum();
    // Capacity is exact: a growing Vec would free an unscrubbed copy.
    let mut effs = SecGl3s(Vec::with_capacity(n_eff));
    for (j, &d) in degs.iter().enumerate() {
        if !(2..=7).contains(&d) {
            return Err(format!("{NAME_T39B_MASK_SHAPE}: round {j} degree {d} outside 2..=7"));
        }
        let f = rb_start + j as u64;
        // Secret-class: the D3 words of frame `f` on the host, scrubbed on drop and unwind.
        let w = SecretVec::new(
            seed.msc_masks_in(space, INST_T39B_RB, ROUND_FRAME * f, 3 * (d + 1))
                .map_err(|e| format!("{NAME_T39B_MASK_DEV}: frame {f} words {e:?}"))?,
        );
        if w.len() != 3 * (d + 1) {
            return Err(format!("{NAME_T39B_MASK_DEV}: frame {f} gave {} words", w.len()));
        }
        for e in 0..=d {
            effs.0.push(words_gl3(&w[3 * e..3 * e + 3])?);
        }
    }
    Ok(effs)
}

fn full_masks(degs: Vec<usize>, mut effs: SecGl3s, mut atoms: SecGl3s, offset: &SecGl3) -> Result<FullMasks, String> {
    FullMasks::from_parts(degs, std::mem::take(&mut effs.0), std::mem::take(&mut atoms.0), Some(offset.0))
}

pub fn rld_masks(
    seed: &GpuSeed,
    l: u32,
    spec: &RldBatchSpec,
    homes: &[Vec<Home>],
    m_q: &[(u32, Gl3); 2],
) -> Result<FullMasks, String> {
    let natoms = match spec.kind {
        RldKind::Rld18 => RLD18_ATOMS,
        RldKind::Rld23 => RLD23_ATOMS,
        RldKind::Gate => GATE_ATOMS,
        RldKind::B1 => B1_ATOMS,
    };
    if l >= LAYERS
        || spec.layer != l
        || spec.degs != rld_record_degs(spec.kind)
        || spec.atoms.len() != natoms
        || homes.len() != natoms
    {
        return Err(format!(
            "{NAME_T39B_MASK_SHAPE}: {:?} layer {l}: spec layer {}, {} rounds, {} atoms, {} homes",
            spec.kind,
            spec.layer,
            spec.degs.len(),
            spec.atoms.len(),
            homes.len()
        ));
    }
    let mut all: Vec<Home> = Vec::with_capacity(homes.iter().map(Vec::len).sum::<usize>() + m_q.len());
    for (i, hs) in homes.iter().enumerate() {
        if hs.is_empty() {
            return Err(format!("{NAME_T39B_MASK_SHAPE}: atom {i} has no home"));
        }
        for &h in hs {
            check_home(h)?;
            if matches!(h, Home::Layer { l: hl, .. } if hl != l) {
                return Err(format!("{NAME_T39B_MASK_HOME}: atom {i} home {h:?} of another layer"));
            }
        }
        // D4: the first layer home of an atom is the group the spec allocated to it.
        if let Some(&Home::Layer { q, .. }) = hs.iter().find(|h| matches!(h, Home::Layer { .. })) {
            if q != spec.atoms[i].rs_group {
                return Err(format!("{NAME_T39B_MASK_HOME}: atom {i} home q {q} != spec group {}", spec.atoms[i].rs_group));
            }
        }
        all.extend_from_slice(hs);
    }
    for &(q, _) in m_q {
        let h = Home::Layer { l, q };
        check_home(h)?;
        all.push(h);
    }
    all.sort_unstable();
    if let Some(w) = all.windows(2).find(|w| w[0] == w[1]) {
        return Err(format!("{NAME_T39B_MASK_DUP}: {:?}", w[0]));
    }
    let effs = frame_effs(seed, layer_space(l), spec.rb_start, &spec.degs)?;
    let hw = HomeWords::fetch(seed, all)?;
    let mut atoms = SecGl3s(Vec::with_capacity(natoms));
    for hs in homes {
        let mut acc = SecGl3(Gl3::zero());
        for &h in hs {
            acc.0 += hw.get(h)?;
        }
        atoms.0.push(acc.0);
    }
    let mut offset = SecGl3(Gl3::zero());
    for &(q, c) in m_q {
        offset.0 += c * hw.get(Home::Layer { l, q })?;
    }
    full_masks(spec.degs.clone(), effs, atoms, &offset)
}

/// The `FullMasks` of one `SinkG` masked IP on layer `l` (either `X3` at `q_mg = 16,383` or
/// `0xF7` `X2` at `q_mg = 16,137`): 16 degree-2 rounds from `sg.rb`, atom 0 = `m(l, sg.q_my)`,
/// offset = `m(l, sg.q_mg)`.
pub fn sink_g_masks_at(seed: &GpuSeed, l: u32, sg: &SinkGSlots) -> Result<FullMasks, String> {
    let degs = sink_g_degree_schedule().to_vec();
    let q_mg_ok = u64::from(sg.q_mg) == N3_MG_LAYER15_RS_GROUP || u64::from(sg.q_mg) == N3_MG_X2_RS_GROUP;
    if l >= LAYERS
        || sg.rb.len() != SINK_G_RB_FRAMES
        || degs.len() as u64 != SINK_G_RB_FRAMES
        || !q_mg_ok
        || sg.q_my == sg.q_mg
    {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: SinkG slots {sg:?} layer {l}"));
    }
    let (m_y, m_g) = (Home::Layer { l, q: sg.q_my }, Home::Layer { l, q: sg.q_mg });
    check_home(m_y)?;
    check_home(m_g)?;
    let effs = frame_effs(seed, layer_space(l), sg.rb.start, &degs)?;
    let hw = HomeWords::fetch(seed, vec![m_y, m_g])?;
    let mut atoms = SecGl3s(Vec::with_capacity(1));
    atoms.0.push(hw.get(m_y)?);
    let offset = SecGl3(hw.get(m_g)?);
    full_masks(degs, effs, atoms, &offset)
}

/// The `FullMasks` of the layer-15 SinkG masked IP (`0xF6`): 16 degree-2 rounds from the committed
/// frames `sg.rb`, atom 0 = `m_y = m(15, q_my)`, offset = `m_G = m(15, 16,383)`.
pub fn sink_g_masks(seed: &GpuSeed, sg: &SinkGSlots) -> Result<FullMasks, String> {
    if u64::from(sg.q_mg) != N3_MG_LAYER15_RS_GROUP {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: SinkG slots {sg:?}"));
    }
    sink_g_masks_at(seed, LAST_LAYER, sg)
}

/// `kappa * 2^-wide_frac`: the scale `s` (B6) of every installed `X3Ctx`/`X2Ctx` kappa.
pub fn scale_kappa(kappa: Gl3, wide_frac: u32) -> Result<Gl3, String> {
    if kappa.is_zero() {
        return Err(format!("{NAME_S401_KAPPA_ZERO} (t39b scale_kappa)"));
    }
    Ok(kappa * pow2::<Gl3>(-i64::from(wide_frac)))
}

/// Statement-dispatched Site A context of layer `l`: `kappa_s` (already `kappa * s`) and
/// `m(l, q_s401_mat_rs_at(stmt, l))`.
pub fn x3_ctx_at(stmt: u8, seed: &GpuSeed, l: u32, kappa_s: Gl3) -> Result<X3Ctx, String> {
    if kappa_s.is_zero() {
        return Err(format!("{NAME_S401_KAPPA_ZERO} (t39b x3_ctx layer {l})"));
    }
    if l >= LAYERS {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: layer {l} >= {LAYERS}"));
    }
    let mask = home_scalar(seed, Home::Layer { l, q: q_s401_mat_rs_at(stmt, l as usize) })?;
    Ok(X3Ctx { kappa: kappa_s, mask })
}

/// Site A context of layer `l`: `kappa_s` (already `kappa * s`) and
/// `m(l, q_s401_mat_rs_at(active_oend_stmt_byte(), l))`.
pub fn x3_ctx(seed: &GpuSeed, l: u32, kappa_s: Gl3) -> Result<X3Ctx, String> {
    x3_ctx_at(active_oend_stmt_byte(), seed, l, kappa_s)
}

/// Sites B/C context of layer `l`: `kappa_s` (already `kappa * s`) and `m(E, 32 l + h)`, `h < 32`.
pub fn x2_ctx(seed: &GpuSeed, l: u32, kappa_s: Gl3) -> Result<X2Ctx, String> {
    if kappa_s.is_zero() {
        return Err(format!("{NAME_S401_KAPPA_ZERO} (t39b x2_ctx layer {l})"));
    }
    if l >= LAYERS {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: layer {l} >= {LAYERS}"));
    }
    // Capacity is exact: a growing Vec would move the secrets and free the old buffer unscrubbed.
    let mut masks = Vec::with_capacity(OEND_T39B_HEADS as usize);
    for h in 0..OEND_T39B_HEADS {
        masks.push(home_scalar(seed, Home::OEnd { q: q_splits_head_at(u64::from(l), h) as u32 })?);
    }
    Ok(X2Ctx { kappa: kappa_s, masks })
}

/// The source of 1 pair mask buffer: R-S groups (3 words each) or round frames (15 words each).
enum PairSrc {
    Rs(Vec<u32>),
    Rb(Vec<(u64, usize)>),
}

impl PairSrc {
    fn words(&self) -> usize {
        match self {
            Self::Rs(q) => 3 * q.len(),
            Self::Rb(f) => PAIR_SLOT_WORDS * f.len(),
        }
    }
    fn qs(&self) -> &[u32] {
        match self {
            Self::Rs(q) => q.as_slice(),
            Self::Rb(_) => &[],
        }
    }
    fn frames(&self) -> &[(u64, usize)] {
        match self {
            Self::Rb(f) => f.as_slice(),
            Self::Rs(_) => &[],
        }
    }
}

/// The `idx + 1` frames of deep level `idx`: degree 3, the last one degree 4.
fn deep_level(f0: u64, idx: usize) -> Vec<(u64, usize)> {
    (0..=idx).map(|r| (f0 + r as u64, if r == idx { 4 } else { 3 })).collect()
}

/// The buffers of a `GpuExpLsPairMasksDev`, in the order of [`bufs_mut`] and [`assemble`].
fn pair_items(p: &MaskedLsPairSlots) -> Vec<PairSrc> {
    use PairSrc::{Rb, Rs};
    let mut v = vec![
        Rs(vec![p.q_c, p.q_dw]),
        Rs(vec![p.q_c, p.q_dt]),
        Rs(p.w_rag_a_q.to_vec()),
        Rs(p.w_rag_b_q.to_vec()),
        Rb(vec![(p.w_rag_a_rb, 4)]),
        Rb(vec![(p.w_rag_b_rb, 4)]),
    ];
    v.extend(p.w_split_q.iter().map(|q| Rs(q.to_vec())));
    v.extend(p.w_split_rb.iter().map(|&f| Rb(vec![(f, 4)])));
    v.extend(p.w_group_q.iter().flatten().map(|q| Rs(q.to_vec())));
    for g in &p.w_group_rb {
        v.extend(g.iter().enumerate().map(|(idx, &f)| Rb(deep_level(f, idx))));
    }
    v.extend([
        Rs(p.t_rag_a_q.to_vec()),
        Rs(p.t_rag_b_q.to_vec()),
        Rb(vec![(p.t_rag_a_rb, 4)]),
        Rb(vec![(p.t_rag_b_rb, 4)]),
    ]);
    v.extend(p.t_deep_q.iter().map(|q| Rs(q.to_vec())));
    v.extend(p.t_deep_rb.iter().enumerate().map(|(idx, &f)| Rb(deep_level(f, idx))));
    v
}

/// Is the Block32 at `q0` inside `band` (the plan's CP8 band)?
fn block32_in(q0: u32, band: Option<RsRange>) -> bool {
    band.is_some_and(|b| q0 % RS_BLOCK32_GROUPS == 0 && b.start <= q0 && u64::from(q0) + u64::from(RS_BLOCK32_GROUPS) <= u64::from(b.end))
}

/// `band`: the plan's CP8 Block32 band when `p` is the CP8 pair, else `None` (no Block32 read).
fn check_pair_shape(p: &MaskedLsPairSlots, wit_depths: &[usize], tab_depth: usize, band: Option<RsRange>) -> Result<(), String> {
    let g = wit_depths.len();
    let ok = g > 0
        && tab_depth > 0
        && p.w_split_rb.len() + 1 == g
        && p.w_split_q.len() + 1 == g
        && p.w_group_rb.len() == g
        && p.w_group_q.len() == g
        && p.w_group_rb.iter().zip(&p.w_group_q).zip(wit_depths).all(|((rb, q), &d)| rb.len() == d && q.len() == d)
        && p.t_deep_rb.len() == tab_depth
        && p.t_deep_q.len() == tab_depth;
    if !ok {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: pair slots vs depths {wit_depths:?} / {tab_depth}"));
    }
    let mut reads = BTreeMap::new();
    p.insert_expected_reads(&mut reads).map_err(|e| format!("{NAME_T39B_MASK_DUP}: {e}"))?;
    for k in reads.keys() {
        let inside = match *k {
            MaskCellId::RbFrame(f) => f < R_B_MAX_FRAMES,
            MaskCellId::RsGroup(q) => u64::from(q) < R_S_GROUPS,
            MaskCellId::RsBlock(q0) => block32_in(q0, band),
        };
        if !inside {
            return Err(format!("{NAME_T39B_MASK_RANGE}: pair cell {k:?}"));
        }
    }
    Ok(())
}

/// Takes the phase-1 buffers in order; the leftovers (zero words only) are scrub-freed.
struct Take(std::vec::IntoIter<DevBuf<u64>>, Stream);

impl Take {
    fn one(&mut self) -> Result<DevBuf<u64>, String> {
        self.0.next().ok_or_else(|| format!("{NAME_T39B_MASK_SHAPE}: pair buffer count"))
    }
    fn many(&mut self, n: usize) -> Result<Vec<DevBuf<u64>>, String> {
        (0..n).map(|_| self.one()).collect()
    }
}

impl Drop for Take {
    fn drop(&mut self) {
        let _ = self.1.sync("t39b_masks pair take");
        for b in self.0.by_ref() {
            b.drop_synced(true);
        }
    }
}

fn assemble(p: &MaskedLsPairSlots, bufs: Vec<DevBuf<u64>>, s: Stream) -> Result<GpuExpLsPairMasksDev, String> {
    let mut t = Take(bufs.into_iter(), s);
    let (blind_w, blind_t) = (t.one()?, t.one()?);
    let (w_rag_a_u, w_rag_b_u, w_rag_a_m, w_rag_b_m) = (t.one()?, t.one()?, t.one()?, t.one()?);
    let w_split_u = t.many(p.w_split_q.len())?;
    let w_split_m = t.many(p.w_split_rb.len())?;
    let mut w_deep_u = Vec::with_capacity(p.w_group_q.len());
    for g in &p.w_group_q {
        w_deep_u.push(t.many(g.len())?);
    }
    let mut w_deep_m = Vec::with_capacity(p.w_group_rb.len());
    for g in &p.w_group_rb {
        w_deep_m.push(t.many(g.len())?);
    }
    let (t_rag_a_u, t_rag_b_u, t_rag_a_m, t_rag_b_m) = (t.one()?, t.one()?, t.one()?, t.one()?);
    let t_deep_u = t.many(p.t_deep_q.len())?;
    let t_deep_m = t.many(p.t_deep_rb.len())?;
    if t.0.len() != 0 {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: {} pair buffers left", t.0.len()));
    }
    Ok(GpuExpLsPairMasksDev {
        blind_w,
        blind_t,
        w_rag_a_u,
        w_rag_b_u,
        w_rag_a_m,
        w_rag_b_m,
        w_split_u,
        w_split_m,
        w_deep_u,
        w_deep_m,
        t_rag_a_u,
        t_rag_b_u,
        t_rag_a_m,
        t_rag_b_m,
        t_deep_u,
        t_deep_m,
    })
}

fn bufs_mut(m: &mut GpuExpLsPairMasksDev) -> Vec<&mut DevBuf<u64>> {
    let GpuExpLsPairMasksDev {
        blind_w,
        blind_t,
        w_rag_a_u,
        w_rag_b_u,
        w_rag_a_m,
        w_rag_b_m,
        w_split_u,
        w_split_m,
        w_deep_u,
        w_deep_m,
        t_rag_a_u,
        t_rag_b_u,
        t_rag_a_m,
        t_rag_b_m,
        t_deep_u,
        t_deep_m,
    } = m;
    let mut v: Vec<&mut DevBuf<u64>> = vec![blind_w, blind_t, w_rag_a_u, w_rag_b_u, w_rag_a_m, w_rag_b_m];
    v.extend(w_split_u.iter_mut());
    v.extend(w_split_m.iter_mut());
    v.extend(w_deep_u.iter_mut().flatten());
    v.extend(w_deep_m.iter_mut().flatten());
    v.extend([t_rag_a_u, t_rag_b_u, t_rag_a_m, t_rag_b_m]);
    v.extend(t_deep_u.iter_mut());
    v.extend(t_deep_m.iter_mut());
    v
}

fn into_bufs(m: GpuExpLsPairMasksDev) -> Vec<DevBuf<u64>> {
    let GpuExpLsPairMasksDev {
        blind_w,
        blind_t,
        w_rag_a_u,
        w_rag_b_u,
        w_rag_a_m,
        w_rag_b_m,
        w_split_u,
        w_split_m,
        w_deep_u,
        w_deep_m,
        t_rag_a_u,
        t_rag_b_u,
        t_rag_a_m,
        t_rag_b_m,
        t_deep_u,
        t_deep_m,
    } = m;
    let mut v = vec![blind_w, blind_t, w_rag_a_u, w_rag_b_u, w_rag_a_m, w_rag_b_m];
    v.extend(w_split_u);
    v.extend(w_split_m);
    v.extend(w_deep_u.into_iter().flatten());
    v.extend(w_deep_m.into_iter().flatten());
    v.extend([t_rag_a_u, t_rag_b_u, t_rag_a_m, t_rag_b_m]);
    v.extend(t_deep_u);
    v.extend(t_deep_m);
    v
}

/// Scrub-free every buffer of pair masks `m` after draining `s` (the end of a pair unit).
/// Returns the number of buffers freed with `drop_synced(true)`.
pub fn drop_pair_masks_dev(m: GpuExpLsPairMasksDev, s: Stream) -> Result<usize, String> {
    let synced = s.sync("t39b_masks::drop_pair_masks_dev");
    let bufs = into_bufs(m);
    let n = bufs.len();
    for b in bufs {
        b.drop_synced(true);
    }
    synced.map(|()| n).map_err(|e| format!("{NAME_T39B_MASK_DEV}: pair sync {e:?}"))
}

/// Holds the pair masks while secret words are written: any error or unwind scrub-frees them.
struct PairGuard {
    m: Option<GpuExpLsPairMasksDev>,
    s: Stream,
}

impl Drop for PairGuard {
    fn drop(&mut self) {
        if let Some(m) = self.m.take() {
            let _ = drop_pair_masks_dev(m, self.s);
        }
    }
}

/// Secret-class: the D3 words of each run of consecutive frames in a `Class::Secret`
/// `SecSlice` (zeroed, synced and freed on drop and unwind); 0 host words.
struct FrameSrc {
    runs: Vec<(u64, u64, SecSlice)>,
}

impl FrameSrc {
    fn derive(seed: &GpuSeed, space: u32, frames: &[(u64, usize)], s: Stream) -> Result<Self, String> {
        let spans = frame_runs(frames);
        let mut runs = Vec::with_capacity(spans.len());
        for (f0, n) in spans {
            let mut sl = SecSlice::zeroed_on((ROUND_FRAME * n) as usize, s)
                .map_err(|e| format!("{NAME_T39B_MASK_DEV}: frame run alloc {e:?}"))?;
            seed.msc_masks_on(space, INST_T39B_RB, ROUND_FRAME * f0, &mut sl, s)
                .map_err(|e| format!("{NAME_T39B_MASK_DEV}: frames {f0}+{n}: {e}"))?;
            runs.push((f0, n, sl));
        }
        Ok(Self { runs })
    }

    fn frame_ptr(&self, f: u64) -> Result<*const u64, String> {
        let i = self.runs.partition_point(|r| r.0 + r.1 <= f);
        match self.runs.get(i) {
            // SAFETY: `f - f0 < n` and the slice holds `32 n` words.
            Some((f0, n, sl)) if *f0 <= f && f < f0 + n => Ok(unsafe { sl.as_ptr().add((ROUND_FRAME * (f - f0)) as usize) }),
            _ => Err(format!("{NAME_T39B_MASK_DEV}: frame {f} not derived")),
        }
    }

    fn scrub(mut self) -> Result<(), String> {
        for (_, _, sl) in self.runs.iter_mut() {
            sl.scrub_now().map_err(|e| format!("{NAME_T39B_MASK_DEV}: frame run scrub {e:?}"))?;
        }
        Ok(())
    }
}

/// Sorted frames; refused: a frame twice, a frame address `>= 12,288` outside the plan's CP8
/// Block32 `band`, a degree outside 2..=7.
fn sorted_frames(mut frames: Vec<(u64, usize)>, band: Option<RsRange>) -> Result<Vec<(u64, usize)>, String> {
    frames.sort_unstable();
    if let Some(w) = frames.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(format!("{NAME_T39B_MASK_DUP}: R-B frame {}", w[0].0));
    }
    let addr_ok = |f: u64| match f.checked_sub(RS_BLOCK32_FRAME_BASE) {
        None => true,
        Some(k) => f < T39B_FRAME_ADDR_LIMIT && block32_in((k * u64::from(RS_BLOCK32_GROUPS)) as u32, band),
    };
    if let Some(&(f, d)) = frames.iter().find(|&&(f, d)| !addr_ok(f) || !(2..=7).contains(&d)) {
        return Err(format!("{NAME_T39B_MASK_RANGE}: frame {f} degree {d}"));
    }
    Ok(frames)
}

/// Maximal runs `(first frame, frames)` of the sorted frames.
fn frame_runs(frames: &[(u64, usize)]) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &(f, _) in frames {
        match runs.last_mut() {
            Some((f0, n)) if *f0 + *n == f => *n += 1,
            _ => runs.push((f, 1)),
        }
    }
    runs
}

/// D1-D4 masks of 1 masked LogUp* pair (RP, CP8 or CP16) of layer `l`, derived on the device
/// into `Class::Secret` buffers: R-S scalars from the D1 label, round slots from the D3 frames
/// (15 words per round, degree-3 rounds zero-padded). 0 host words, 0 secret D2H. Every error
/// and unwind scrub-frees what was built; the caller frees with [`drop_pair_masks_dev`].
pub fn pair_masks_dev(
    seed: &GpuSeed,
    l: u32,
    slots: &MaskedLsPairSlots,
    wit_depths: &[usize],
    tab_depth: usize,
    s: Stream,
) -> Result<GpuExpLsPairMasksDev, String> {
    if l >= LAYERS {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: layer {l} >= {LAYERS}"));
    }
    let plan = layer_plan(l)?;
    let band = (*slots == plan.cp8).then_some(plan.cp8_block);
    check_pair_shape(slots, wit_depths, tab_depth, band)?;
    let items = pair_items(slots);
    // Phase 1: zero buffers, no secret word yet.
    let mut bufs = Vec::with_capacity(items.len());
    for it in &items {
        bufs.push(
            DevBuf::<u64>::zeroed_on(it.words(), Class::Secret, s)
                .map_err(|e| format!("{NAME_T39B_MASK_DEV}: pair alloc {e:?}"))?,
        );
    }
    let mut guard = PairGuard { m: Some(assemble(slots, bufs, s)?), s };
    // Phase 2: secret words, device to device only.
    let space = layer_space(l);
    let qs: Vec<u32> = items.iter().flat_map(|it| it.qs().iter().copied()).collect();
    let mut rs_src = SecSlice::zeroed_on(3 * qs.len(), s).map_err(|e| format!("{NAME_T39B_MASK_DEV}: pair R-S alloc {e:?}"))?;
    seed.scal_pack_on(space, &qs, &mut rs_src, s)?;
    let frames = sorted_frames(items.iter().flat_map(|it| it.frames().iter().copied()).collect(), band)?;
    let rb_src = FrameSrc::derive(seed, space, &frames, s)?;
    let Some(m) = guard.m.as_mut() else {
        return Err(format!("{NAME_T39B_MASK_SHAPE}: pair guard empty"));
    };
    let mut off = 0usize;
    for (k, (it, buf)) in items.iter().zip(bufs_mut(m)).enumerate() {
        fault_hit(k)?;
        match it {
            PairSrc::Rs(q) => {
                // SAFETY: `rs_src` holds `3 qs.len()` words and `off + q.len() <= qs.len()`.
                w6_d2d(buf.ptr_mut(), unsafe { rs_src.as_ptr().add(3 * off) }, 3 * q.len(), s)?;
                off += q.len();
            }
            PairSrc::Rb(fr) => {
                for (r, &(f, d)) in fr.iter().enumerate() {
                    // SAFETY: `buf` holds `15 fr.len()` words; round `r` takes `3 (d + 1) <= 15`.
                    w6_d2d(unsafe { buf.ptr_mut().add(PAIR_SLOT_WORDS * r) }, rb_src.frame_ptr(f)?, 3 * (d + 1), s)?;
                }
            }
        }
    }
    s.sync("t39b_masks::pair_masks_dev").map_err(|e| format!("{NAME_T39B_MASK_DEV}: pair sync {e:?}"))?;
    rs_src.scrub_now().map_err(|e| format!("{NAME_T39B_MASK_DEV}: pair R-S scrub {e:?}"))?;
    rb_src.scrub()?;
    guard.m.take().ok_or_else(|| format!("{NAME_T39B_MASK_SHAPE}: pair guard empty"))
}

/// Every T39b cell group of 1 layer: the frames (sorted, with degrees) and the R-S runs.
struct FillPlan {
    frames: Vec<(u64, usize)>,
    rs: Vec<(u32, u32)>,
}

impl FillPlan {
    fn cells(&self) -> usize {
        ROUND_FRAME as usize * self.frames.len() + 4 * self.rs.iter().map(|r| r.1 as usize).sum::<usize>()
    }
}

fn fill_plan(plan: &T39bLayerPlan) -> Result<FillPlan, String> {
    let mut frames = Vec::new();
    for p in [&plan.rp, &plan.cp8, &plan.cp16] {
        frames.extend(pair_items(p).iter().flat_map(|it| it.frames().iter().copied()));
    }
    for (kind, cons) in [
        (RldKind::Rld18, plan.rld18),
        (RldKind::Rld23, plan.rld23),
        (RldKind::Gate, plan.gate),
        (RldKind::B1, plan.b1),
    ] {
        let degs = rld_record_degs(kind);
        if degs.len() as u64 != cons.rb.len() {
            return Err(format!("{NAME_T39B_MASK_SHAPE}: {kind:?} frames {} != {}", cons.rb.len(), degs.len()));
        }
        frames.extend(degs.iter().enumerate().map(|(j, &d)| (cons.rb.start + j as u64, d)));
    }
    let mut rs = vec![(plan.rs_span.start, plan.rs_span.len())];
    if let Some(sg) = plan.sink_g {
        let degs = sink_g_degree_schedule();
        if degs.len() as u64 != sg.rb.len() || u64::from(sg.q_mg) != N3_MG_LAYER15_RS_GROUP {
            return Err(format!("{NAME_T39B_MASK_SHAPE}: SinkG slots {sg:?}"));
        }
        frames.extend(degs.iter().enumerate().map(|(j, &d)| (sg.rb.start + j as u64, d)));
        rs.push((sg.q_mg, 1));
    }
    if let Some(sg2) = plan.sink_g_x2 {
        let degs = sink_g_degree_schedule();
        if degs.len() as u64 != sg2.rb.len() || u64::from(sg2.q_mg) != N3_MG_X2_RS_GROUP {
            return Err(format!("{NAME_T39B_MASK_SHAPE}: SinkG X2 slots {sg2:?}"));
        }
        frames.extend(degs.iter().enumerate().map(|(j, &d)| (sg2.rb.start + j as u64, d)));
        rs.push((sg2.q_mg, 1));
    }
    if let Some(&(q0, nq)) = rs.iter().find(|&&(q0, nq)| u64::from(q0) + u64::from(nq) > R_S_GROUPS) {
        return Err(format!("{NAME_T39B_MASK_RANGE}: R-S groups {q0}+{nq}"));
    }
    Ok(FillPlan { frames: sorted_frames(frames, Some(plan.cp8_block))?, rs })
}

/// CC-07 device fill hook of the T39b mask cells of `C2P_MAIN(layer)`, for the 3 `C2P_MAIN`
/// sites (after `n3_fill::fill_layer_main_dev`). Inert (`Ok(0)`) unless the statement byte is
/// exactly `0xF6`. Writes the D3 frames of the plan (flat, zero tails), the R-S span of the plan
/// and, on layer 15, `m_G` at q 16,383; 0 other cells. Returns the cells written.
///
/// Secret-class note: the words are derived on the device into `Class::Secret` slices and
/// copied device to device; 0 host copies, 0 secret D2H.
///
/// # Safety
/// `cells_dev` must point to `2^log_n` writable device `u64` words that outlive this call.
pub unsafe fn fill_layer_main_dev(layer: u32, cells_dev: *mut u64, log_n: u32, data_end: u64) -> Result<usize, String> {
    if !is_v6zk(active_oend_stmt_byte()) {
        return Ok(0);
    }
    if cells_dev.is_null() {
        return Err(format!("{NAME_T39B_MASK_RANGE}: layer {layer} null cells_dev"));
    }
    if !(20..63).contains(&log_n) {
        return Err(format!("{NAME_T39B_MASK_RANGE}: layer {layer} log_n {log_n} outside [20, 63)"));
    }
    let slot_base = mp::layer_slot_base(log_n)?;
    if slot_base.checked_add(SLOT_WINDOW).is_none_or(|end| end > 1u64 << log_n) || data_end > slot_base {
        return Err(format!("{NAME_T39B_MASK_RANGE}: layer {layer} slot {slot_base} data_end {data_end} 2^{log_n}"));
    }
    let fp = fill_plan(&layer_plan(layer)?)?;
    let seed = crate::skel::attempt::seed()?;
    let s = Stream::compute();
    let space = layer_space(layer);
    let src = FrameSrc::derive(seed, space, &fp.frames, s)?;
    // SAFETY: R-B lies inside the slot window, which lies inside the `2^log_n` cells (checked).
    let rb_base = unsafe { cells_dev.add((slot_base + R_B_START) as usize) };
    for &(f0, n, _) in &src.runs {
        // SAFETY: frame addresses `f0..f0 + n` lie inside R-B + R-S (`sorted_frames`), in the slot window.
        w6_zero(unsafe { rb_base.add((ROUND_FRAME * f0) as usize) }, (ROUND_FRAME * n) as usize, s)?;
    }
    for &(f, d) in &fp.frames {
        // SAFETY: as above; `3 (d + 1) <= 24 < 32` words stay inside frame `f`.
        w6_d2d(unsafe { rb_base.add((ROUND_FRAME * f) as usize) }, src.frame_ptr(f)?, 3 * (d + 1), s)?;
    }
    // SAFETY: `slot_base + SLOT_WINDOW <= 2^log_n` and `cells_dev != null` (checked).
    let slot = unsafe { MaskSlot::borrowed(cells_dev.add(slot_base as usize), SLOT_WINDOW) }
        .map_err(|e| format!("{NAME_T39B_MASK_DEV}: mask slot {e:?}"))?;
    for &(q0, nq) in &fp.rs {
        seed.scal_scatter(&slot, space, q0, nq)
            .map_err(|e| format!("{NAME_T39B_MASK_DEV}: layer {layer} R-S {q0}+{nq}: {e:?}"))?;
    }
    s.wait_main().map_err(|e| format!("{NAME_T39B_MASK_DEV}: wait_main {e:?}"))?;
    s.sync("t39b_masks::fill_layer_main_dev").map_err(|e| format!("{NAME_T39B_MASK_DEV}: sync {e:?}"))?;
    src.scrub()?;
    Ok(fp.cells())
}

/// D2 fill of the `O_end` T39b scalar groups q `0..=527` and `1409..=1552` into the host
/// `O_end` MSC slot `cells` (indexed from `geo.base`); cell 3 of each group is 0. Never writes
/// q `1553..=1720` (RTIE band, `headft_fill_cells`). Inert (`Ok(0)`) off exact `0xF6`.
/// Returns the cells written.
pub fn fill_oend_cells(stmt: u8, geo: &HeadGeo, cells: &mut [u64], seed: &GpuSeed) -> Result<usize, String> {
    fill_oend_cells_with(stmt, geo, cells, |q, n| {
        seed.scal_words(0, q, n).map_err(|e| format!("{NAME_T39B_MASK_DEV}: O_end scal_words {e:?}"))
    })
}

/// The cell layout of [`fill_oend_cells`]: `words(q_first, nq)` gives 4 words per group (cell 3
/// unused, written 0). Production passes the device seed; host word sources are test only.
pub(crate) fn fill_oend_cells_with(
    stmt: u8,
    geo: &HeadGeo,
    cells: &mut [u64],
    mut words: impl FnMut(u32, u32) -> Result<Vec<u64>, String>,
) -> Result<usize, String> {
    if !is_v6zk(stmt) {
        return Ok(0);
    }
    if geo.cells != MSC_SLOT_CELLS || cells.len() as u64 != geo.cells {
        return Err(format!("{NAME_T39B_MASK_RANGE}: O_end slot {} cells, geo {}", cells.len(), geo.cells));
    }
    let mut written = 0usize;
    for (q_first, q_last) in OEND_T39B_BANDS {
        let nq = q_last - q_first + 1;
        // Secret-class: 4 words per group on the host, scrubbed on drop and unwind.
        let w = SecretVec::new(words(q_first as u32, nq as u32)?);
        if w.len() as u64 != 4 * nq {
            return Err(format!("{NAME_T39B_MASK_DEV}: O_end scal_words gave {} words", w.len()));
        }
        for i in 0..nq {
            for t in 0..4u64 {
                let rel = oend_v6_scal_rel_cell(stmt, q_first + i, t)?;
                let cell = cells
                    .get_mut(rel as usize)
                    .ok_or_else(|| format!("{NAME_T39B_MASK_RANGE}: O_end cell {rel}"))?;
                *cell = if t < 3 { w[(4 * i + t) as usize] } else { 0 };
            }
        }
        written += 4 * nq as usize;
    }
    Ok(written)
}

#[cfg(not(test))]
#[inline(always)]
fn fault_hit(_k: usize) -> Result<(), String> {
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Test fault: `(pair item, panic)` at which `pair_masks_dev` fails once.
    static FAULT_AT: std::cell::Cell<Option<(usize, bool)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn fault_hit(k: usize) -> Result<(), String> {
    match FAULT_AT.with(|c| c.get()) {
        Some((at, panic)) if at == k => {
            FAULT_AT.with(|c| c.set(None));
            if panic {
                panic!("t39b_masks: injected panic at pair item {k}");
            }
            Err(format!("t39b_masks: injected fault at pair item {k}"))
        }
        _ => Ok(()),
    }
}
