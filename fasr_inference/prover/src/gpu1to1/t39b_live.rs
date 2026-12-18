#![cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use ark_ff::{One, Zero};
use zkml_reduction::fasr_next::cast_exact::{CommitId, LayerStmt};
use zkml_reduction::fasr_next::exp::{ExpLsDeepLevel, ExpLsPairMaskedProof, ExpLsRaggedLevel, ExpLsSplitLevel};
use zkml_reduction::fasr_next::field::eq_eval;
use zkml_reduction::fasr_next::fs::{absorb_ext, Blake3Chain, FsChain};
use zkml_reduction::fasr_next::ls_pair_masked::{
    verify_masked_ls_pair, MaskedGroupConsumerOut, MaskedLsPairOut, MaskedLsPairSpec,
};
use zkml_reduction::fasr_next::requant::pow2;
use zkml_reduction::fasr_next::rld::{
    verify_rld_batch_bound, C6ConsumerSite, RldBatchOut, RldBatchSpec, RldBoundPhi, RldCastEntry, RldReqEntry,
    WoHeadSpec,
};
use zkml_reduction::fasr_next::t39b_plan::{MaskedLsPairSlots, T39bLayerPlan};
use zkml_reduction::fasr_next::t39b_specs;
use zkml_reduction::fasr_next::t39b_wire::{
    MaskedLsDeepLevel, MaskedLsPairProof, MaskedLsRaggedLevel, MaskedLsSplitLevel, RldBatchProof as WireRld,
    RldKind as WireKind, SinkGMaskedIpProof as WireSinkG, T39bLayerWire, WoHeadFinals, WoRaisedFinalsProof,
    TAG_T39B_PAIR_DOMAIN, TAG_T39B_WO_DOMAIN, TAG_T39B_WO_FINALS, WO_HEAD_FINALS,
};
use zkml_reduction::goldilocks::Goldilocks3 as Gl3;
use zkml_reduction::matmul::EvalClaim;
use zkml_reduction::skel::full::SharedChain;

use crate::c2p_gpu::GpuSeed;
use crate::gpu1to1::ak3::{Class, DevBuf, Eng, Sc, ScrubBuf, E3, ONE};
use crate::gpu1to1::ak3_layer::Poly;
use crate::gpu1to1::ak3_mem::{self, T39bSeq};
use crate::gpu1to1::ak3_msc::{PubBuf, SecSlice, TailTables};
use crate::gpu1to1::ak3_rld::{
    cast_poly, check_engine, gl3_words, prove_cast_batch_masked_gpu, rld18, round_sc_into, scrub_words, tt_load_raw,
    words_gl3, CastBatchDev, CastBatchSpec, GpuProofOut, RldBatchProof, RldKind, SinkGMaskedIpProof,
};
use crate::gpu1to1::t39b_c6_notes::{c6_note, C6Home, C6ProverNote};
use crate::gpu1to1::t39b_masks::{self, drop_pair_masks_dev, home_scalar, pair_masks_dev, Home};
use crate::resident::reduce::s401::{self, S401Secret};
use crate::gpu_ft_rtie::{prove_ls_pair_masked_gpu_generic_dev, w6_tile_depth_for, LeafTileSource};
use crate::gpu_ls_masked::{CodeEntry, CodeWitTileSource, YTabTileSource};
use zkml_reduction::wipe::SecretVec;

/// The layer entry or the stash ran off exact `0xF6`.
pub const NAME_T39B_LIVE_STMT: &str = "NAME_T39B_LIVE_STMT: t39b live seam reached off exact 0xF6";
/// The fork is not the chain state at the unit start, or it drifted from the chain at the unit end.
pub const NAME_T39B_LIVE_FORK: &str = "NAME_T39B_LIVE_FORK: t39b fork and chain states differ";

pub const NAME_T39B_LIVE_SELF_VERIFY: &str = "NAME_T39B_LIVE_SELF_VERIFY: t39b unit refused by its own verifier";
/// A unit returned with a Secret D2H copy.
pub const NAME_T39B_LIVE_D2H: &str = "NAME_T39B_LIVE_D2H: t39b unit made a secret D2H copy";
/// A pair proof or its inputs have the wrong shape.
pub const NAME_T39B_LIVE_PAIR: &str = "NAME_T39B_LIVE_PAIR: t39b pair shape";
/// A refusal of the F-1 screen (the same screen as `verify_wo_raised_finals`).
pub const NAME_T39B_LIVE_WO: &str = "NAME_T39B_LIVE_WO: t39b F-1 wo raised finals refused";
/// A layer wire part is missing or present twice.
pub const NAME_T39B_LIVE_WIRE: &str = "NAME_T39B_LIVE_WIRE: t39b layer wire part";
/// The prover data of a unit has no binding to the spec tree layout yet.
pub const NAME_T39B_LIVE_BIND: &str = "NAME_T39B_LIVE_BIND: t39b unit inputs not bound to the spec layout";
/// A unit ran out of the design order (for example RLD23 before RP).
pub const NAME_T39B_LIVE_ORDER: &str = "NAME_T39B_LIVE_ORDER: t39b unit out of order";
/// The `O_end` T39b fill met a bad RTIE band or changed it.
pub const NAME_T39B_LIVE_OEND: &str = "NAME_T39B_LIVE_OEND: t39b O_end fill and RTIE band";

pub const EST_PAIR_BYTES: u64 = 1 << 30;
pub const EST_RLD18_BYTES: u64 = 1 << 30;
pub const EST_RLD23_BYTES: u64 = 4 << 30;
pub const EST_GATE_BYTES: u64 = 4 << 30;
pub const EST_B1_BYTES: u64 = 3 << 30;
pub const EST_F1_BYTES: u64 = 2 << 30;
pub const EST_SINKG_BYTES: u64 = 256 << 20;

fn v6(stmt: u8) -> bool {
    zkml_verifier::fasr_next::is_v6zk(stmt)
}

// -------------------------------------------------------------------------------------------------
// Chain fork (Trap T3)
// -------------------------------------------------------------------------------------------------

/// A copy of the chain state that moves on its own. Never an `Arc` clone of a `SharedChain`.
pub trait T39bFork {
    fn t39b_fork(&self) -> Blake3Chain;
}

impl T39bFork for Blake3Chain {
    fn t39b_fork(&self) -> Blake3Chain {
        self.clone()
    }
}

impl T39bFork for SharedChain {
    fn t39b_fork(&self) -> Blake3Chain {
        self.snapshot()
    }
}

impl<T: T39bFork + ?Sized> T39bFork for &mut T {
    fn t39b_fork(&self) -> Blake3Chain {
        (**self).t39b_fork()
    }
}

/// A handle that snapshots the same chain later (the epilogue runs on a generic chain).
pub fn chain_handle(ch: &SharedChain) -> SharedChain {
    SharedChain(Arc::clone(&ch.0))
}

/// The fork holds the state of `ch` (digest, and the index where `ch` gives it).
pub fn same_state<F: FsChain + ?Sized>(fork: &Blake3Chain, ch: &F) -> bool {
    fork.digest() == ch.digest() && ch.tx_state().is_none_or(|s| Some(s) == fork.tx_state())
}

fn check_fork<F: FsChain + ?Sized>(fork: &Blake3Chain, ch: &F, at: &str) -> Result<(), String> {
    if same_state(fork, ch) {
        Ok(())
    } else {
        Err(format!("{NAME_T39B_LIVE_FORK}: {at}"))
    }
}

// -------------------------------------------------------------------------------------------------
// Masked LogUp* pair unit (RP, CP8, CP16)
// -------------------------------------------------------------------------------------------------

/// `TAG_T39B_PAIR_DOMAIN [role, G, tab_depth, 0, layer u32le]`, absorbed outside the GPU prover (Trap T4).
pub fn absorb_pair_domain<F: FsChain + ?Sized>(role: u8, groups: usize, tab_depth: usize, layer: u32, ch: &mut F) {
    let mut dom = [0u8; 8];
    dom[0] = role;
    dom[1] = groups as u8;
    dom[2] = tab_depth as u8;
    dom[4..8].copy_from_slice(&layer.to_le_bytes());
    ch.absorb(TAG_T39B_PAIR_DOMAIN, &dom);
}

fn rag(l: ExpLsRaggedLevel<Gl3>) -> MaskedLsRaggedLevel<Gl3> {
    MaskedLsRaggedLevel { mu_t: l.mu_t, round: l.round, children: l.children }
}

fn deep(l: ExpLsDeepLevel<Gl3>) -> MaskedLsDeepLevel<Gl3> {
    MaskedLsDeepLevel { mu_t: l.mu_t, rounds_mid: l.rounds_mid, round_last: l.round_last, children: l.children }
}

fn depth_u8(d: usize) -> Result<u8, String> {
    u8::try_from(d).map_err(|_| format!("{NAME_T39B_LIVE_PAIR}: depth {d} > 255"))
}

/// The GPU W6-form pair proof as the T39b wire proof (field for field), shape-checked.
pub fn to_masked_ls_pair_proof(
    p: ExpLsPairMaskedProof<Gl3>,
    g_depths: &[usize],
    tab_depth: usize,
) -> Result<MaskedLsPairProof<Gl3>, String> {
    let ExpLsPairMaskedProof { wit, tab } = p;
    let out = MaskedLsPairProof {
        table_depth: depth_u8(tab_depth)?,
        wit_group_depths: g_depths.iter().map(|&d| depth_u8(d)).collect::<Result<_, _>>()?,
        w_unit_root: wit.unit_root,
        w_rag_a: rag(wit.rag_a),
        w_rag_b: rag(wit.rag_b),
        w_splits: wit
            .splits
            .into_iter()
            .map(|l| MaskedLsSplitLevel { mu_t: l.mu_t, round: l.round, children: l.children })
            .collect(),
        w_groups: wit.groups.into_iter().map(|g| g.into_iter().map(deep).collect()).collect(),
        t_unit_root: tab.unit_root,
        t_rag_a: rag(tab.rag_a),
        t_rag_b: rag(tab.rag_b),
        t_deep: tab.deep.into_iter().map(deep).collect(),
    };
    out.check_shape().map_err(|e| format!("{NAME_T39B_LIVE_PAIR}: converted proof {}", e.name()))?;
    Ok(out)
}

/// The prover data of 1 pair unit (bound by the caller to the spec tree layout).
pub struct PairSources<'a> {
    pub wit: Vec<&'a dyn LeafTileSource>,
    pub tab: &'a dyn LeafTileSource,
}

/// A proved and self-verified pair: the wire proof and the public verifier output.
pub struct PairUnitOut {
    pub proof: MaskedLsPairProof<Gl3>,
    pub verified: MaskedLsPairOut<Gl3>,
}

/// 1 masked pair at exact `0xF6`: domain, GPU prover at tile depth 21, conversion, the verifier on
/// `fork`, and the digest check. The consumer handoffs come from that self-verify only.
pub fn prove_pair_t39b<F: FsChain>(
    eng: &Eng,
    mut fork: Blake3Chain,
    spec: &MaskedLsPairSpec<Gl3>,
    slots: &MaskedLsPairSlots,
    masks: &crate::gpu_ft_rtie::GpuExpLsPairMasksDev,
    src: &PairSources<'_>,
    ch: &mut F,
) -> Result<PairUnitOut, String> {
    check_fork(&fork, ch, "pair start")?;
    let g_depths: Vec<usize> = spec.wit_groups.iter().map(|w| w.total_depth).collect();
    let tab_depth = spec.table.depth();
    if g_depths.is_empty() || g_depths.len() > usize::from(u8::MAX) || src.wit.len() != g_depths.len() {
        return Err(format!("{NAME_T39B_LIVE_PAIR}: {} groups, {} sources", g_depths.len(), src.wit.len()));
    }
    depth_u8(tab_depth)?;
    let d2h0 = ak3_mem::secret_d2h_count();
    absorb_pair_domain(spec.role as u8, g_depths.len(), tab_depth, spec.layer, ch);
    let tile = w6_tile_depth_for(zkml_verifier::fasr_next::STMT_DEV_V6ZK);
    let out = prove_ls_pair_masked_gpu_generic_dev(eng, &g_depths, tab_depth, masks, &src.wit, src.tab, tile, ch)?;
    let d2h = ak3_mem::secret_d2h_count().saturating_sub(d2h0);
    if out.secret_d2h_delta != 0 || d2h != 0 {
        return Err(format!("{NAME_T39B_LIVE_D2H}: pair {:?} ({d2h})", spec.role));
    }
    let proof = to_masked_ls_pair_proof(out.proof, &g_depths, tab_depth)?;
    let verified = verify_masked_ls_pair(spec, slots, &proof, &mut fork)
        .map_err(|e| format!("{NAME_T39B_LIVE_SELF_VERIFY}: pair {:?}: {e}", spec.role))?;
    check_fork(&fork, ch, "pair end")?;
    Ok(PairUnitOut { proof, verified })
}

/// [`prove_pair_t39b`] as 1 `T39bSeq` unit: the masks are derived on the device inside the unit and
/// scrub-freed before it ends, also on a refusal.
#[allow(clippy::too_many_arguments)]
pub fn pair_unit<F: FsChain>(
    seq: &mut T39bSeq,
    name: &'static str,
    eng: &Eng,
    seed: &GpuSeed,
    fork: Blake3Chain,
    spec: &MaskedLsPairSpec<Gl3>,
    slots: &MaskedLsPairSlots,
    src: &PairSources<'_>,
    ch: &mut F,
) -> Result<PairUnitOut, String> {
    pair_unit_with(seq, name, eng, seed, fork, spec, slots, |k: &mut PairProve<'_>| k(src), ch)
}

/// The prover step a pair source provider calls once on the sources it built.
pub type PairProve<'p> = dyn FnMut(&PairSources<'_>) -> Result<PairUnitOut, String> + 'p;

/// [`pair_unit`] with the sources built by `with_src` inside the unit (its device buffers drop
/// inside the unit, also on a refusal).
#[allow(clippy::too_many_arguments)]
pub fn pair_unit_with<F: FsChain>(
    seq: &mut T39bSeq,
    name: &'static str,
    eng: &Eng,
    seed: &GpuSeed,
    fork: Blake3Chain,
    spec: &MaskedLsPairSpec<Gl3>,
    slots: &MaskedLsPairSlots,
    with_src: impl FnOnce(&mut PairProve<'_>) -> Result<PairUnitOut, String>,
    ch: &mut F,
) -> Result<PairUnitOut, String> {
    seq.unit(name, EST_PAIR_BYTES, || {
        let g_depths: Vec<usize> = spec.wit_groups.iter().map(|w| w.total_depth).collect();
        let masks = pair_masks_dev(seed, spec.layer, slots, &g_depths, spec.table.depth(), eng.stream())?;
        let mut fork = Some(fork);
        let out = with_src(&mut |src: &PairSources<'_>| {
            let f = fork.take().ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: pair {:?} proved twice", spec.role))?;
            prove_pair_t39b(eng, f, spec, slots, &masks, src, ch)
        });
        let freed = drop_pair_masks_dev(masks, eng.stream());
        let rel = release_secret_pool(eng);
        let out = out?;
        freed?;
        rel?;
        Ok(out)
    })
}

/// Frees the engine's pending and pooled Secret blocks before a unit ends (the unit leak check
/// counts them as live), then restores the pool cap.
fn release_secret_pool(eng: &Eng) -> Result<(), String> {
    let cap = ak3_mem::pool_cfg()?.secret;
    eng.flush_scrubs();
    eng.set_pool_cap(0);
    eng.set_pool_cap(cap);
    check_engine(eng, "t39b unit release")
}

/// The Den `utop` half of a G18 slot: `utop = 2^-ul_bits (U - Ul)` from the committed columns.
pub struct DenHalf {
    pub slot: usize,
    pub u: *const u64,
    pub ul: *const u64,
    pub ul_bits: u32,
    pub utop_bits: u32,
}

/// G18 witness leaves: the range slots of `inner`; the right half of the Den slot (a placeholder
/// in `inner`) is rebuilt as `q = (gam - utop_bits mu) - 2^-ul_bits U + 2^-ul_bits Ul`.
pub struct G18TileSource {
    pub inner: crate::gpu_ls_masked::RangeWitTileSource,
    pub den: Option<DenHalf>,
}

impl LeafTileSource for G18TileSource {
    fn is_all_pad(&self, leaf_start: usize, tile_len: usize) -> bool {
        self.inner.is_all_pad(leaf_start, tile_len)
    }

    fn build_tile(
        &self,
        eng: &Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        col_scratch: *mut u64,
        eq_scratch: *mut u64,
    ) -> Result<(), String> {
        self.inner.build_tile(eng, leaf_start, tile_d, p_dst, q_dst, col_scratch, eq_scratch)?;
        let Some(d) = &self.den else {
            return Ok(());
        };
        let leaf_len = 1usize << self.inner.leaf_depth;
        let lo = d.slot * leaf_len + (leaf_len >> 1);
        let (a, b) = (lo.max(leaf_start), (lo + (leaf_len >> 1)).min(leaf_start + (1usize << tile_d)));
        if a >= b {
            return Ok(());
        }
        let s = pow2::<Gl3>(-i64::from(d.ul_bits));
        let c = self.inner.gam_r - self.inner.mu * Gl3::from(u64::from(d.utop_bits));
        // SAFETY: `u`, `ul` hold `leaf_len / 2` words; `q_dst` holds the tile (3 words per leaf).
        unsafe {
            eng.affine_ptr_into(gl3_words(c), gl3_words(-s), d.u.add(a - lo), gl3_words(s), d.ul.add(a - lo), b - a, q_dst.add(3 * (a - leaf_start)))
        }
        .map_err(|e| format!("{NAME_T39B_LIVE_BIND}: Den utop leaves: {e:?}"))
    }
}

// -------------------------------------------------------------------------------------------------
// CP8 and CP16 sources
// -------------------------------------------------------------------------------------------------

/// The `beta_rho eq(rho_n3, x)` numerator term of the `X3` code tree at the N3 sink.
struct SinkTerm {
    start: usize,
    depth: usize,
    beta: Gl3,
    rho: Vec<Gl3>,
}

/// A `CodeWitTileSource` plus zero or more N3 sink terms (`X3` on `0xF6`, `X2` + `X3` on `0xF7`).
struct CodeWitSinkSource {
    inner: CodeWitTileSource,
    sinks: Vec<SinkTerm>,
}

impl LeafTileSource for CodeWitSinkSource {
    fn is_all_pad(&self, leaf_start: usize, tile_len: usize) -> bool {
        self.inner.is_all_pad(leaf_start, tile_len)
    }

    fn build_tile(
        &self,
        eng: &Eng,
        leaf_start: usize,
        tile_d: usize,
        p_dst: *mut u64,
        q_dst: *mut u64,
        col_scratch: *mut u64,
        eq_scratch: *mut u64,
    ) -> Result<(), String> {
        self.inner.build_tile(eng, leaf_start, tile_d, p_dst, q_dst, col_scratch, eq_scratch)?;
        for t in &self.sinks {
            let (a, b) = (leaf_start.max(t.start), (leaf_start + (1usize << tile_d)).min(t.start + (1usize << t.depth)));
            if a >= b {
                continue;
            }
            let seg = b - a;
            if !seg.is_power_of_two() {
                return Err(format!("{NAME_T39B_LIVE_BIND}: CP16 sink segment of {seg} leaves"));
            }
            let (seg_d, x) = (seg.trailing_zeros() as usize, a - t.start);
            let lo: Vec<E3> = t.rho[..seg_d].iter().map(|&v| gl3_words(v)).collect();
            let c = t.beta * crate::gpu_ft_rtie::w6_eval_eq_host(&t.rho[seg_d..], x >> seg_d);
            eng.eq_into(&lo, eq_scratch).map_err(|e| format!("{NAME_T39B_LIVE_BIND}: CP16 sink eq: {e:?}"))?;
            // SAFETY: `p_dst` holds `3 << tile_d` words and `a - leaf_start + seg <= 1 << tile_d`.
            let p = unsafe { p_dst.add(3 * (a - leaf_start)) };
            eng.lincomb_into(&[(p as *const u64, ONE), (eq_scratch as *const u64, gl3_words(c))], seg, p)
                .map_err(|e| format!("{NAME_T39B_LIVE_BIND}: CP16 sink term: {e:?}"))?;
        }
        Ok(())
    }
}

/// The device data of the CP pairs of 1 layer (every pointer stays live for the unit).
pub struct CpDev {
    /// Per cast: its codes (`u64` words).
    pub codes: Vec<*const u64>,
    /// Per cast: its `Y1` (at `rho_i`) and `Y2` (at `r_out_i`) pushforward tables (`GF(p^3)` words).
    pub ys: Vec<(*const u64, *const u64)>,
    /// N3 sink `X3`: the `X3` cast index and its `Y_rho` table (`0xF6` L15, `0xF7` all layers).
    pub sink: Option<(usize, *const u64)>,
    /// N3 sink `X2` (`0xF7` all layers only): the `X2` cast index and its `Y_rho_X2` table.
    pub sink_x2: Option<(usize, *const u64)>,
}

/// The CP8 or CP16 sources of `spec`, each tree checked against [`t39b_specs::cp_tree_order`],
/// then the prover step on them.
pub fn cp_with_src(
    st: &LayerStmt,
    spec: &MaskedLsPairSpec<Gl3>,
    dev: &CpDev,
    beta: &[Gl3],
    pts: &t39b_specs::CpPoints<Gl3>,
    k: &mut PairProve<'_>,
) -> Result<PairUnitOut, String> {
    use zkml_reduction::fasr_next::cast_exact::{N3_Y_RHO_X2_OFFSET_V7, N3_Y_RHO_X3_OFFSET_V7};
    use zkml_reduction::fasr_next::ls_pair_masked::{PairRole, TableSideSpec, WitTreePMode};
    use zkml_verifier::fasr_next::{TYPE_BF16, TYPE_FP8};
    let layer = st.layer;
    let ty = match spec.role {
        PairRole::CodePair8 => TYPE_FP8,
        PairRole::CodePair16 => TYPE_BF16,
        r => return Err(format!("{NAME_T39B_LIVE_PAIR}: {r:?} is no CP pair layer {layer}")),
    };
    let nc = st.casts.len();
    if dev.codes.len() != nc || dev.ys.len() != nc || pts.rho.len() != nc || pts.r_out.len() != nc || beta.len() < 2 * nc {
        return Err(format!("{NAME_T39B_LIVE_BIND}: CP inputs for {nc} casts layer {layer}"));
    }
    let [wg] = spec.wit_groups.as_slice() else {
        return Err(format!("{NAME_T39B_LIVE_PAIR}: {:?} has {} groups", spec.role, spec.wit_groups.len()));
    };
    let order = t39b_specs::cp_tree_order(st, ty, wg.total_depth)?;
    if order.len() != wg.trees.len() {
        return Err(format!("{NAME_T39B_LIVE_BIND}: {:?} {} casts, {} spec trees", spec.role, order.len(), wg.trees.len()));
    }
    let x3 = dev.sink.map(|(x, _)| x).filter(|_| ty == TYPE_BF16);
    let x2 = dev.sink_x2.map(|(x, _)| x).filter(|_| ty == TYPE_BF16);
    if x2.is_some() && x2 == x3 {
        return Err(format!("{NAME_T39B_LIVE_BIND}: CP16 X2 and X3 cast indices collide layer {layer}"));
    }
    let mut entries = Vec::with_capacity(order.len());
    let mut sinks = Vec::with_capacity(usize::from(x2.is_some()) + usize::from(x3.is_some()));
    for (&(i, off), t) in order.iter().zip(&wg.trees) {
        let n = st.casts[i].n();
        let terms = 2 + usize::from(x2 == Some(i)) + usize::from(x3 == Some(i));
        let pw_ok = matches!(&t.p_mode, WitTreePMode::PointWeighted(pw) if pw.len() == terms);
        if t.sub_offset != off || t.sub_depth != n || !pw_ok || pts.rho[i].len() != n || pts.r_out[i].len() != n {
            return Err(format!("{NAME_T39B_LIVE_BIND}: {:?} cast {i} does not match its spec tree", spec.role));
        }
        entries.push(CodeEntry {
            start_leaf: off,
            leaf_depth: n,
            code_ptr: dev.codes[i],
            rho_g: pts.rho[i].clone(),
            r_out: pts.r_out[i].clone(),
            beta_a: beta[2 * i],
            beta_b: beta[2 * i + 1],
        });
        if x2 == Some(i) {
            let (b, rho) = pts.sink_x2.clone().ok_or_else(|| format!("{NAME_T39B_LIVE_BIND}: X2 cast {i} without rho_n3_x2"))?;
            if rho.len() != n {
                return Err(format!("{NAME_T39B_LIVE_BIND}: rho_n3_x2 of {} coordinates, X2 n {n}", rho.len()));
            }
            sinks.push(SinkTerm { start: off, depth: n, beta: b, rho });
        }
        if x3 == Some(i) {
            let (b, rho) = pts.sink.clone().ok_or_else(|| format!("{NAME_T39B_LIVE_BIND}: X3 cast {i} without rho_n3"))?;
            if rho.len() != n {
                return Err(format!("{NAME_T39B_LIVE_BIND}: rho_n3 of {} coordinates, X3 n {n}", rho.len()));
            }
            sinks.push(SinkTerm { start: off, depth: n, beta: b, rho });
        }
    }
    let TableSideSpec::YTab { gamma_ls, y_rho_extra, .. } = &spec.table else {
        return Err(format!("{NAME_T39B_LIVE_PAIR}: {:?} table is not a Y table", spec.role));
    };
    let mut y_cols = Vec::new();
    for i in st.family(ty) {
        y_cols.push((dev.ys[i].0, beta[2 * i]));
        y_cols.push((dev.ys[i].1, beta[2 * i + 1]));
    }
    match (y_rho_extra.as_slice(), dev.sink_x2, dev.sink) {
        ([], _, _) => {}
        ([e], None, Some((_, y_rho))) => y_cols.push((y_rho, e.beta_rho)),
        ([e_x2, e_x3], Some((_, y_x2)), Some((_, y_x3))) => {
            if e_x2.base_offset != N3_Y_RHO_X2_OFFSET_V7 || e_x3.base_offset != N3_Y_RHO_X3_OFFSET_V7 {
                return Err(format!(
                    "{NAME_T39B_LIVE_BIND}: CP16 0xF7 Y_rho offsets ({}, {})",
                    e_x2.base_offset, e_x3.base_offset
                ));
            }
            y_cols.push((y_x2, e_x2.beta_rho));
            y_cols.push((y_x3, e_x3.beta_rho));
        }
        (extras, sx2, sx3) => {
            return Err(format!(
                "{NAME_T39B_LIVE_BIND}: CP16 Y_rho mismatch (extras {}, sink_x2 {}, sink_x3 {})",
                extras.len(),
                sx2.is_some(),
                sx3.is_some()
            ));
        }
    }
    let wit = CodeWitSinkSource { inner: CodeWitTileSource { entries, gamma_ls: *gamma_ls }, sinks };
    let tab = YTabTileSource { y_cols, gamma_ls: *gamma_ls };
    k(&PairSources { wit: vec![&wit], tab: &tab })
}

// -------------------------------------------------------------------------------------------------
// F-1 wo raised finals
// -------------------------------------------------------------------------------------------------

/// The screen of `verify_wo_raised_finals`, run before any transcript event, plus the nonzero
/// `kappa` of every slot and the column shapes.
fn wo_screen(specs: &[WoHeadSpec<Gl3>], cols: &[[&DevBuf<u64>; WO_HEAD_FINALS]]) -> Result<(), String> {
    if specs.is_empty() || cols.len() != specs.len() || u32::try_from(specs.len()).is_err() {
        return Err(format!("{NAME_T39B_LIVE_WO}: {} specs, {} column sets", specs.len(), cols.len()));
    }
    let mut seen = std::collections::BTreeSet::new();
    for (hi, (hs, cs)) in specs.iter().zip(cols).enumerate() {
        let n = hs.rho_wo.len();
        if n == 0 || n > 40 || hs.tau.len() != n || hs.r_out.len() != n {
            return Err(format!("{NAME_T39B_LIVE_WO}: head {hi} point length"));
        }
        if hs.out_frac < hs.num_frac {
            return Err(format!("{NAME_T39B_LIVE_WO}: head {hi} out_frac < num_frac"));
        }
        if hs.tail_coords[0] == hs.tail_coords[1] || hs.tail_coords[0] == hs.tail_coords[2] {
            return Err(format!("{NAME_T39B_LIVE_WO}: head {hi} sg tail collides with a magnitude tail"));
        }
        for (si, (&tc, &q)) in hs.tail_coords.iter().zip(hs.rs_groups.iter()).enumerate() {
            if tc >= n {
                return Err(format!("{NAME_T39B_LIVE_WO}: head {hi} slot {si} tail {tc} >= {n}"));
            }
            if !seen.insert(q) {
                return Err(format!("{NAME_T39B_LIVE_WO}: duplicate R-S group {q}"));
            }
            let r = hs.rho_wo[tc];
            if (r * (Gl3::one() - r)).is_zero() {
                return Err(format!("{NAME_T39B_LIVE_WO}: head {hi} slot {si} kappa is zero"));
            }
        }
        for (si, c) in cs.iter().enumerate() {
            if c.len() != (1usize << n) || c.class() != Class::Secret {
                return Err(format!("{NAME_T39B_LIVE_WO}: head {hi} column {si} shape or class"));
            }
        }
    }
    Ok(())
}

/// Secret-class: the mask at `h` in a `Class::Secret` slice; the host words are scrubbed at once.
fn mask_slice(seed: &GpuSeed, h: Home, eng: &Eng) -> Result<SecSlice, String> {
    let m = home_scalar(seed, h)?;
    let mut w = gl3_words(m.get());
    let out = SecSlice::from_host(&w, eng.stream()).map_err(|e| format!("{NAME_T39B_LIVE_WO}: mask upload {e:?}"));
    scrub_words(&mut w);
    out
}

/// `hat_k = col_k(rho) + kappa(rho[tail_k]) m(layer, rs_groups[k])` of 1 head on the device.
fn wo_head_hats(
    eng: &Eng,
    seed: &GpuSeed,
    layer: u32,
    hs: &WoHeadSpec<Gl3>,
    cs: &[&DevBuf<u64>; WO_HEAD_FINALS],
) -> Result<[Gl3; WO_HEAD_FINALS], String> {
    let n = hs.rho_wo.len();
    let len = 1usize << n;
    let mut sc = Sc::new_uninit(eng, WO_HEAD_FINALS, len).map_err(|e| format!("{NAME_T39B_LIVE_WO}: Sc {e:?}"))?;
    for (k, c) in cs.iter().enumerate() {
        eng.lift_ptr_into(c.ptr(), len, sc.slot(k)).map_err(|e| format!("{NAME_T39B_LIVE_WO}: lift {e:?}"))?;
    }
    for &r in &hs.rho_wo[..n - 1] {
        sc.fold(eng, gl3_words(r)).map_err(|e| format!("{NAME_T39B_LIVE_WO}: fold {e:?}"))?;
    }
    let mut tt = TailTables::new(WO_HEAD_FINALS, 2, eng.stream())
        .map_err(|e| format!("{NAME_T39B_LIVE_WO}: tail tables {e:?}"))?;
    for k in 0..WO_HEAD_FINALS {
        tt_load_raw(&mut tt, k, sc.slot(k), eng)?;
    }
    drop(sc);
    tt.fold(gl3_words(hs.rho_wo[n - 1])).map_err(|e| format!("{NAME_T39B_LIVE_WO}: tail fold {e:?}"))?;
    let mut pub_fin = PubBuf::zeroed_on(3, eng.stream()).map_err(|e| format!("{NAME_T39B_LIVE_WO}: public final {e:?}"))?;
    let mut hats = [Gl3::zero(); WO_HEAD_FINALS];
    for k in 0..WO_HEAD_FINALS {
        let mut ms = mask_slice(seed, Home::Layer { l: layer, q: hs.rs_groups[k] }, eng)?;
        let r = hs.rho_wo[hs.tail_coords[k]];
        let fin = tt.atom_final(k, &ms, gl3_words(r), &mut pub_fin);
        let scrubbed = ms.scrub_now();
        fin.map_err(|e| format!("{NAME_T39B_LIVE_WO}: atom final {e:?}"))?;
        scrubbed.map_err(|e| format!("{NAME_T39B_LIVE_WO}: mask scrub {e:?}"))?;
        hats[k] = words_gl3(&pub_fin.download(3).map_err(|e| format!("{NAME_T39B_LIVE_WO}: final D2H {e:?}"))?)?;
    }
    tt.finish().map_err(|e| format!("{NAME_T39B_LIVE_WO}: tail finish {e:?}"))?;
    Ok(hats)
}

/// F-1 prover, byte for byte the transcript of `verify_wo_raised_finals`: `WO_DOMAIN [layer, heads]`,
/// then per head `WO_FINALS hats[3]`. Every refusal of the screen comes before the first event.
pub fn prove_wo_raised_finals_gpu<F: FsChain>(
    eng: &Eng,
    seed: &GpuSeed,
    layer: u32,
    specs: &[WoHeadSpec<Gl3>],
    cols: &[[&DevBuf<u64>; WO_HEAD_FINALS]],
    ch: &mut F,
) -> Result<GpuProofOut<WoRaisedFinalsProof<Gl3>>, String> {
    wo_screen(specs, cols)?;
    let d2h0 = ak3_mem::secret_d2h_count();
    let live0 = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());
    let mut peak = 0usize;
    let mut dom = [0u8; 8];
    dom[0..4].copy_from_slice(&layer.to_le_bytes());
    dom[4..8].copy_from_slice(&(specs.len() as u32).to_le_bytes());
    ch.absorb(TAG_T39B_WO_DOMAIN, &dom);
    let mut heads = Vec::with_capacity(specs.len());
    for (hs, cs) in specs.iter().zip(cols) {
        let hats = wo_head_hats(eng, seed, layer, hs, cs)?;
        let now = ak3_mem::live_bytes().saturating_sub(ak3_mem::secret_idle_bytes());
        peak = peak.max(now.saturating_sub(live0));
        absorb_ext(ch, TAG_T39B_WO_FINALS, &hats);
        heads.push(WoHeadFinals { hats });
    }
    eng.flush_scrubs();
    check_engine(eng, "t39b F-1")?;
    let d2h = ak3_mem::secret_d2h_count().saturating_sub(d2h0) as usize;
    if d2h != 0 {
        return Err(format!("{NAME_T39B_LIVE_D2H}: F-1 ({d2h})"));
    }
    Ok(GpuProofOut { proof: WoRaisedFinalsProof { heads }, point: Vec::new(), secret_d2h_delta: d2h, peak_live_delta: peak })
}

/// The F-1 statement of head `h`, field for field `T39bLayerState::wo_head_spec` of the verifier.
#[allow(clippy::too_many_arguments)]
pub fn wo_head_spec(
    st: &LayerStmt,
    plan: &T39bLayerPlan,
    h: usize,
    (rho_wo, eps_full, v_wo): (Vec<Gl3>, Gl3, Gl3),
    tau: Vec<Gl3>,
    r_out: Vec<Gl3>,
    (nu, eps_req): (Gl3, Gl3),
) -> Result<WoHeadSpec<Gl3>, String> {
    let layer = st.layer;
    let (map, _, _) = zkml_reduction::skel::full::c2p_main(st);
    let r = st.reqs.get(h).ok_or_else(|| format!("{NAME_T39B_LIVE_WO}: no requant head {h} layer {layer}"))?;
    let n = r.n();
    let wo = plan.wo_finals.ok_or_else(|| format!("{NAME_T39B_LIVE_WO}: no F-1 slots layer {layer}"))?;
    let rs_groups = wo.head_groups(h).ok_or_else(|| format!("{NAME_T39B_LIVE_WO}: no F-1 groups head {h}"))?;
    let tail_coords = t39b_specs::wo_tail_coords(n).ok_or_else(|| format!("{NAME_T39B_LIVE_WO}: head {h} has {n} rounds"))?;
    let col = |s: usize| t39b_specs::main_col(&map, CommitId::Req(h), s, n);
    Ok(WoHeadSpec {
        head: h,
        oracle: zkml_reduction::den_stack::ORACLE_LAYER_MAIN_ID,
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

/// `phi_wo_hat` of `verify_wo_raised_finals` on the public hats of 1 head.
pub fn wo_phi_hat(hs: &WoHeadSpec<Gl3>, hats: &[Gl3; WO_HEAD_FINALS]) -> Result<Gl3, String> {
    let [sg, mlo, mhi] = *hats;
    let eq = |a: &[Gl3]| eq_eval(a, &hs.rho_wo).ok_or_else(|| format!("{NAME_T39B_LIVE_WO}: head {} eq length", hs.head));
    let m = mlo + pow2::<Gl3>(i64::from(hs.rt)) * mhi;
    let two = Gl3::from(2u64);
    Ok(hs.nu * eq(&hs.tau)? * sg * (sg - Gl3::one()) + hs.eps_req * eq(&hs.r_out)? * (Gl3::one() - two * sg) * m)
}

// -------------------------------------------------------------------------------------------------
// Wire conversions and the layer wire
// -------------------------------------------------------------------------------------------------

pub fn wire_kind(k: RldKind) -> WireKind {
    match k {
        RldKind::Rld18 => WireKind::Rld18,
        RldKind::Rld23 => WireKind::Rld23,
        RldKind::Gate => WireKind::Gate,
        RldKind::B1 => WireKind::B1,
    }
}

/// The GPU RLD proof as the wire proof (field for field).
pub fn to_wire_rld(p: RldBatchProof) -> WireRld<Gl3> {
    WireRld { kind: wire_kind(p.kind), mu_t: p.mu_t, rounds: p.rounds, hats: p.hats, receiver_terms: p.receiver_terms }
}

/// The GPU SinkG proof as the wire proof (field for field).
pub fn to_wire_sink_g(p: SinkGMaskedIpProof) -> WireSinkG<Gl3> {
    WireSinkG { mu_t: p.mu_t, rounds: p.rounds, y_g_hat: p.y_g_hat }
}

/// The parts of 1 layer wire as the units produce them.
#[derive(Default)]
pub struct T39bWireParts {
    pub rp: Option<MaskedLsPairProof<Gl3>>,
    pub cp8: Option<MaskedLsPairProof<Gl3>>,
    pub cp16: Option<MaskedLsPairProof<Gl3>>,
    pub rld18: Option<WireRld<Gl3>>,
    pub rld23: Option<WireRld<Gl3>>,
    pub gate: Option<WireRld<Gl3>>,
    pub b1: Option<WireRld<Gl3>>,
    pub wo: Option<WoRaisedFinalsProof<Gl3>>,
    pub sink_g: Option<WireSinkG<Gl3>>,
    pub sink_g_x2: Option<WireSinkG<Gl3>>,
}

fn part<T>(v: Option<T>, what: &str, layer: u16) -> Result<T, String> {
    v.ok_or_else(|| format!("{NAME_T39B_LIVE_WIRE}: layer {layer} has no {what}"))
}

impl T39bWireParts {
    /// Statement-dispatched record-shaped layer wire: at `0xF6`, `sink_g` on last layer only and
    /// `sink_g_x2` absent; at `0xF7`, both `sink_g` and `sink_g_x2` required on every layer.
    pub fn into_wire_at(self, stmt: u8, layer: u16, n_layers: usize) -> Result<T39bLayerWire<Gl3>, String> {
        let last = usize::from(layer) + 1 == n_layers;
        if zkml_verifier::fasr_next::is_v7zk(stmt) {
            if self.sink_g.is_none() || self.sink_g_x2.is_none() {
                return Err(format!(
                    "{NAME_T39B_LIVE_WIRE}: 0xF7 layer {layer} SinkG present ({}, {})",
                    self.sink_g.is_some(),
                    self.sink_g_x2.is_some()
                ));
            }
        } else if self.sink_g.is_some() != last || self.sink_g_x2.is_some() {
            return Err(format!(
                "{NAME_T39B_LIVE_WIRE}: layer {layer} SinkG present ({}, {})",
                self.sink_g.is_some(),
                self.sink_g_x2.is_some()
            ));
        }
        let w = T39bLayerWire {
            layer,
            rp: part(self.rp, "RP", layer)?,
            cp8: part(self.cp8, "CP8", layer)?,
            cp16: part(self.cp16, "CP16", layer)?,
            rld18: part(self.rld18, "RLD18", layer)?,
            rld23: part(self.rld23, "RLD23", layer)?,
            gate: part(self.gate, "GATE", layer)?,
            b1: part(self.b1, "B1", layer)?,
            wo: part(self.wo, "F-1", layer)?,
            sink_g: self.sink_g,
            sink_g_x2: self.sink_g_x2,
        };
        w.check_record_shape_at(stmt, n_layers)
            .map_err(|e| format!("{NAME_T39B_LIVE_WIRE}: layer {layer} {}", e.name()))?;
        Ok(w)
    }

    /// The `0xF6` record-shaped layer wire; a missing part or a SinkG off the last layer is refused.
    pub fn into_wire(self, layer: u16, n_layers: usize) -> Result<T39bLayerWire<Gl3>, String> {
        self.into_wire_at(zkml_verifier::fasr_next::STMT_DEV_V6ZK, layer, n_layers)
    }
}

// -------------------------------------------------------------------------------------------------
// Per-proof stash (container 9 and the replay read it; the replay runs on another thread)
// -------------------------------------------------------------------------------------------------

static STASH: Mutex<BTreeMap<u16, T39bLayerWire<Gl3>>> = Mutex::new(BTreeMap::new());

fn stash() -> std::sync::MutexGuard<'static, BTreeMap<u16, T39bLayerWire<Gl3>>> {
    STASH.lock().unwrap_or_else(|e| e.into_inner())
}

/// Start of 1 proof: no wire or SinkG claim of an earlier proof survives.
pub fn stash_reset() {
    stash().clear();
    clear_sink_g_in();
}

/// The Mode T `SinkG` claim of the N3 sink layer: the public `lambda_1`, `lambda_2`, `a_g`, `kappa_g`.
#[derive(Clone, Copy, Debug)]
pub struct SinkGIn {
    pub lambda1: Gl3,
    pub lambda2: Gl3,
    pub a_g: Gl3,
    pub kappa_g: Gl3,
}

/// Mode T v2 `SinkG` claim of one `(layer, site)` at `0xF7`: 5 lambdas, `a_g`, `kappa_g`.
#[derive(Clone, Copy, Debug)]
pub struct SinkGInV2 {
    pub lambdas: [Gl3; 5],
    pub a_g: Gl3,
    pub kappa_g: Gl3,
}

thread_local! {
    static SINK_IN: std::cell::RefCell<Option<(u32, SinkGIn)>> = const { std::cell::RefCell::new(None) };
    static SINK_IN_V2: std::cell::RefCell<BTreeMap<(u32, zkml_reduction::fasr_next::n3_iface::N3LayerSite), SinkGInV2>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

fn clear_sink_g_in() {
    let _ = SINK_IN.try_with(|s| *s.borrow_mut() = None);
    let _ = SINK_IN_V2.try_with(|s| s.borrow_mut().clear());
}

/// Stage the Mode T v2 `SinkG` claim of `(layer, site)` at `0xF7`, once per site per proof.
pub fn stage_sink_g_in_v2(
    stmt: u8,
    layer: u32,
    site: zkml_reduction::fasr_next::n3_iface::N3LayerSite,
    v: SinkGInV2,
) -> Result<(), String> {
    if !zkml_verifier::fasr_next::is_v7zk(stmt) {
        return Err(format!("{NAME_T39B_LIVE_STMT}: SinkG v2 claim byte {stmt:#04x}"));
    }
    SINK_IN_V2.with(|s| {
        let mut g = s.borrow_mut();
        if g.contains_key(&(layer, site)) {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: duplicate SinkG v2 claim (layer {layer}, {site:?})"));
        }
        g.insert((layer, site), v);
        Ok(())
    })
}

fn take_sink_g_in_v2(
    layer: u32,
    site: zkml_reduction::fasr_next::n3_iface::N3LayerSite,
) -> Result<SinkGInV2, String> {
    SINK_IN_V2.with(|s| s.borrow_mut().remove(&(layer, site))).ok_or_else(|| {
        format!("{NAME_T39B_LIVE_BIND}: SinkG v2 layer {layer} {site:?} has no staged Mode T v2 claim")
    })
}

/// Extract [`SinkGInV2`] from a GPU Mode T v2 site output.
pub fn sink_g_in_v2_of(out: &crate::gpu1to1::n3_mode_t_gpu::ModeTV2GpuOut) -> Result<SinkGInV2, String> {
    if out.sink_kappa_g.is_zero() || out.sink_lam.iter().any(|l| l.is_zero()) {
        return Err(format!("{NAME_T39B_LIVE_BIND}: Mode T v2 SinkG claim with zero lambda or kappa"));
    }
    Ok(SinkGInV2 { lambdas: out.sink_lam, a_g: out.sink_a_g, kappa_g: out.sink_kappa_g })
}

/// Stage the Mode T `SinkG` claim of `layer` for its SinkG unit (the layer prover thread); exact
/// `0xF6` only, once per proof.
pub fn stage_sink_g_in(stmt: u8, layer: u32, v: SinkGIn) -> Result<(), String> {
    if !v6(stmt) {
        return Err(format!("{NAME_T39B_LIVE_STMT}: SinkG claim byte {stmt:#04x}"));
    }
    SINK_IN.with(|s| {
        let mut g = s.borrow_mut();
        if g.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: a second SinkG claim (layer {layer})"));
        }
        *g = Some((layer, v));
        Ok(())
    })
}

fn take_sink_g_in(layer: u32) -> Result<SinkGIn, String> {
    match SINK_IN.with(|s| s.borrow_mut().take()) {
        Some((l, v)) if l == layer => Ok(v),
        Some((l, _)) => Err(format!("{NAME_T39B_LIVE_BIND}: SinkG claim of layer {l} at layer {layer}")),
        None => Err(format!("{NAME_T39B_LIVE_BIND}: SinkG layer {layer} has no staged Mode T sink claim")),
    }
}

/// The `SinkG` claim of a Mode T GPU proof: its `lambda_1, lambda_2`, `a_g = tie.finals[0]` and
/// `kappa_g = kappa(rho_n3[n - 2])` (the verifier's `SinkG` of `verify_n3_mode_t_on`).
pub fn sink_g_in_of(out: &crate::gpu1to1::n3_mode_t_gpu::ModeTGpuOut) -> Result<SinkGIn, String> {
    let n = out.rho_n3.len();
    let (Some(&a_g), Some(&r)) = (out.cert.tie.finals.first(), n.checked_sub(2).and_then(|i| out.rho_n3.get(i))) else {
        return Err(format!("{NAME_T39B_LIVE_BIND}: Mode T proof with {} tie finals, rho_n3 of {n}", out.cert.tie.finals.len()));
    };
    let kappa_g = zkml_reduction::fasr_next::head_masked::kappa(r);
    if kappa_g.is_zero() || out.lam.iter().any(|l| l.is_zero()) {
        return Err(format!("{NAME_T39B_LIVE_BIND}: Mode T SinkG claim with a zero lambda or kappa"));
    }
    Ok(SinkGIn { lambda1: out.lam[0], lambda2: out.lam[1], a_g, kappa_g })
}

/// The 15 `G_N3` limb leaf columns of layer 15 from the Mode T columns `cols_u64` (`leaves_e` per
/// row, natural row order, `2^12` words each) in `Class::Secret` device buffers (H2D only). Refused
/// by name: a shape off `(12, 2^12)` and a leaf that is not a base value in `[0, 2^w)`.
pub fn n3_range_cols(
    st: &zkml_reduction::fasr_next::n3_slot0::mode_t::N3ModeTStmt,
    cols_u64: &[Vec<u64>],
    stream: crate::gpu1to1::ak3_mem::Stream,
) -> Result<crate::gpu1to1::n3_iface_gpu::N3RangeCols<'static>, String> {
    use zkml_reduction::fasr_next::n3_iface::{N3_RANGE_NS, N3_RANGE_TREES};
    use zkml_reduction::fasr_next::n3_slot0::mode_t::{leaves_e, KE, NCOLS};
    let rows = 1usize << N3_RANGE_NS;
    if st.ns() != N3_RANGE_NS as usize || cols_u64.len() != NCOLS || cols_u64.iter().any(|c| c.len() != rows) {
        return Err(format!("{NAME_T39B_LIVE_BIND}: Mode T columns off (12, 2^12) for the G_N3 leaves (ns {})", st.ns()));
    }
    let widths = st.params.range_widths();
    let k = KE::new(&st.params);
    // Secret-class: the leaf words on the host in `SecretVec`s; the row values are zeroed below.
    let mut leaves: Vec<SecretVec<u64>> = (0..N3_RANGE_TREES).map(|_| SecretVec::new(vec![0u64; rows])).collect();
    let (mut c, mut lv) = ([Gl3::zero(); NCOLS], [Gl3::zero(); N3_RANGE_TREES]);
    let mut bad = false;
    for i in 0..rows {
        for (j, cj) in c.iter_mut().enumerate() {
            *cj = Gl3::from(cols_u64[j][i]);
        }
        lv.copy_from_slice(&leaves_e(&k, &c));
        for (t, v) in lv.iter().enumerate() {
            let w = gl3_words(*v);
            bad |= w[1] != 0 || w[2] != 0 || w[0] >> widths[t] != 0;
            leaves[t][i] = w[0];
        }
    }
    // SAFETY: `c` and `lv` are valid, aligned arrays; the volatile stores keep the zeroing.
    unsafe {
        std::ptr::write_volatile(&mut c, [Gl3::zero(); NCOLS]);
        std::ptr::write_volatile(&mut lv, [Gl3::zero(); N3_RANGE_TREES]);
    }
    if bad {
        return Err(format!("{NAME_T39B_LIVE_BIND}: a G_N3 leaf is outside its limb width"));
    }
    let cols = leaves
        .iter()
        .map(|l| SecSlice::from_host(l, stream).map_err(|e| format!("{NAME_T39B_LIVE_BIND}: G_N3 leaf upload: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(crate::gpu1to1::n3_iface_gpu::N3RangeCols {
        widths: widths.to_vec(),
        cols,
        _lt: std::marker::PhantomData,
    })
}

pub fn n3_range_cols_v2_dev(
    cols_x3_107: &DevBuf<u64>,
    cols_x2_107: &DevBuf<u64>,
    ns: u32,
    stream: crate::gpu1to1::ak3_mem::Stream,
) -> Result<crate::gpu1to1::n3_iface_gpu::N3RangeCols<'static>, String> {
    crate::gpu1to1::n3_iface_gpu::build_range_leaf_cols_v7(cols_x3_107, cols_x2_107, ns, stream)
}

/// The `G_N3` RP slots: `15` limb leaf columns at `0xF6` (L15) or `170` (`85 X3 + 85 X2`) ranged
/// witness columns at `0xF7` (all 16 layers), each checked against its spec tree (`offset = t << 12`,
/// depth 12, `q = gam - mu w_t`).
pub fn gn3_slots(
    cols: &crate::gpu1to1::n3_iface_gpu::N3RangeCols<'_>,
    ws: &zkml_reduction::fasr_next::ls_pair_masked::WitGroupSpec<Gl3>,
    gam: Gl3,
    mu: Gl3,
) -> Result<Vec<crate::gpu_ls_masked::RangeSlot>, String> {
    use zkml_reduction::fasr_next::n3_iface::{N3_RANGE_NS, N3_RANGE_TREES};
    use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::NLEAF_V2;
    let (d, n) = (N3_RANGE_NS as usize, 1usize << N3_RANGE_NS);
    let n_trees = ws.trees.len();
    let count_ok = n_trees == N3_RANGE_TREES || n_trees == 2 * NLEAF_V2;
    if !count_ok || cols.cols.len() != n_trees || cols.widths.len() != n_trees {
        return Err(format!(
            "{NAME_T39B_LIVE_BIND}: {} G_N3 columns ({} widths) for {} spec trees",
            cols.cols.len(),
            cols.widths.len(),
            n_trees
        ));
    }
    let mut out = Vec::with_capacity(n_trees);
    for (t, ((c, &w), tr)) in cols.cols.iter().zip(&cols.widths).zip(&ws.trees).enumerate() {
        if c.len() != n || tr.sub_offset != t << d || tr.sub_depth != d || tr.q_const != gam - mu * Gl3::from(u64::from(w)) {
            return Err(format!("{NAME_T39B_LIVE_BIND}: G_N3 column {t} (width {w}) does not match its spec tree"));
        }
        out.push(crate::gpu_ls_masked::RangeSlot::Col { col_ptr: c.as_ptr(), tag_b: w });
    }
    Ok(out)
}

/// Keep the finished wire of its layer; refused off exact `0xF6` and for a second wire of a layer.
pub fn stash_put(stmt: u8, w: T39bLayerWire<Gl3>) -> Result<(), String> {
    if !v6(stmt) {
        return Err(format!("{NAME_T39B_LIVE_STMT}: stash byte {stmt:#04x}"));
    }
    let mut g = stash();
    if g.contains_key(&w.layer) {
        return Err(format!("{NAME_T39B_LIVE_WIRE}: a second wire for layer {}", w.layer));
    }
    g.insert(w.layer, w);
    Ok(())
}

/// A copy of the wire of `layer` (the replay of that layer).
pub fn stash_get(layer: u16) -> Result<T39bLayerWire<Gl3>, String> {
    stash()
        .get(&layer)
        .cloned()
        .ok_or_else(|| format!("{}: layer {layer} (stash)", t39b_specs::NAME_T39B_WIRE_MISSING))
}

/// Every wire of layers `0..n_layers` in layer order (container 9); a missing layer is refused.
pub fn stash_all(n_layers: usize) -> Result<Vec<T39bLayerWire<Gl3>>, String> {
    let g = stash();
    (0..n_layers)
        .map(|l| {
            let l = u16::try_from(l).map_err(|_| format!("{NAME_T39B_LIVE_WIRE}: layer {l}"))?;
            g.get(&l).cloned().ok_or_else(|| format!("{}: layer {l} (stash)", t39b_specs::NAME_T39B_WIRE_MISSING))
        })
        .collect()
}

/// `0xF6`/`0xF7` `O_end` slot, after the RTIE fill: the T39b scalar groups q `0..=527` and
/// `1409..=1552`; the RTIE band (`OEND_V6_RTIE` q `1553..=1720` at exact `0xF6`, `OE-X2V7`
/// `OEX2V7_REL_FIRST..OEX2V7_REL_FIRST + OEX2V7_BAND_CELLS` at exact `0xF7`) must read back
/// unchanged. Inert off `0xF6`/`0xF7`.
pub fn oend_slot_fill(stmt: u8, cells: &mut [u64]) -> Result<usize, String> {
    use zkml_reduction::skel::mask_slot::{
        oend_v6_rtie_rel_cell, OEND_V6_RTIE, OEND_V6_RTIE_CELLS, OEX2V7_BAND_CELLS, OEX2V7_REL_FIRST,
    };
    if !v6(stmt) {
        return Ok(0);
    }
    let (a, b) = if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        let a = oend_v6_rtie_rel_cell(stmt, OEND_V6_RTIE.q_first, 0)? as usize;
        let b = a + OEND_V6_RTIE_CELLS as usize;
        if oend_v6_rtie_rel_cell(stmt, OEND_V6_RTIE.q_last, 3)? as usize + 1 != b || b > cells.len() {
            return Err(format!("{NAME_T39B_LIVE_OEND}: RTIE band {a}..{b} in {} cells", cells.len()));
        }
        (a, b)
    } else if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let a = OEX2V7_REL_FIRST as usize;
        let b = a + OEX2V7_BAND_CELLS as usize;
        if b > cells.len() {
            return Err(format!("{NAME_T39B_LIVE_OEND}: OE-X2V7 band {a}..{b} in {} cells", cells.len()));
        }
        (a, b)
    } else {
        return Ok(0);
    };
    // Secret-class: the RTIE mask words, scrubbed on drop and unwind.
    let before = SecretVec::new(cells[a..b].to_vec());
    let geo = crate::skel::msc_route::head_geo()?;
    let n = t39b_masks::fill_oend_cells(stmt, &geo, cells, crate::skel::attempt::seed()?)?;
    if cells[a..b] != before[..] {
        return Err(format!("{NAME_T39B_LIVE_OEND}: the T39b fill changed the RTIE band"));
    }
    Ok(n)
}

// -------------------------------------------------------------------------------------------------
// RLD units (RLD18, RLD23, GATE): weights, device offset, masks, prover, self-verify, C6 notes
// -------------------------------------------------------------------------------------------------

/// `k_sc_plan` holds at most 32 monomials per program.
const SC_PLAN_MONOS: usize = 32;

/// Device columns of 1 RLD unit in atom order: `[w, L, H]` per cast, then RLD18 heads
/// `[sg, m_lo, m_hi, z, u, c]`. Every column is `Class::Secret` of `2^n` words.
pub struct RldCols<'a> {
    pub casts: Vec<[&'a DevBuf<u64>; 3]>,
    pub reqs: Vec<[&'a DevBuf<u64>; 6]>,
}

/// The GPU cast weights over `[w, L, H]`: leg 0 `w - L` and leg 1 `H - w`, each times its RP top
/// weight and `2^(-rt (k - 1))` (the terms of `eval_rld_casts_phi`).
pub fn rld_cast_wts(rt: u32, ce: &[RldCastEntry<Gl3>]) -> Vec<[Gl3; 3]> {
    let s = |k: usize| pow2::<Gl3>(-i64::from(rt) * (k as i64 - 1));
    ce.iter()
        .map(|e| {
            let a = e.top_weights[0] * s(e.k_limbs[0]);
            let b = e.top_weights[1] * s(e.k_limbs[1]);
            [a - b, -a, b]
        })
        .collect()
}

/// The GPU RLD18 head weights: the `a_hi`, `b_hi` RP top weights times `2^-rt`.
pub fn rld18_req_wts(rt: u32, re: &[RldReqEntry<Gl3>]) -> Vec<[Gl3; 2]> {
    let s = pow2::<Gl3>(-i64::from(rt));
    re.iter().map(|e| [e.top_weights[0] * s, e.top_weights[1] * s]).collect()
}

fn gpu_kind(k: WireKind) -> RldKind {
    match k {
        WireKind::Rld18 => RldKind::Rld18,
        WireKind::Rld23 => RldKind::Rld23,
        WireKind::Gate => RldKind::Gate,
        WireKind::B1 => RldKind::B1,
    }
}

/// The plain RLD polynomial in programs of at most 32 monomials (8 casts or 2 heads each), with
/// the GPU provers' own monomials: (program, degree, columns of slots `1..`).
type PlainProg = (Poly<Gl3>, usize, Vec<*const u64>);

fn plain_progs(w_cast: &[[Gl3; 3]], w_req: &[[Gl3; 2]], cols: &RldCols<'_>) -> Vec<PlainProg> {
    let mut out = Vec::new();
    for (w, c) in w_cast.chunks(rld18::CASTS_PER_CHUNK).zip(cols.casts.chunks(rld18::CASTS_PER_CHUNK)) {
        out.push((cast_poly(w), 2, c.iter().flat_map(|a| a.iter().map(|b| b.ptr())).collect()));
    }
    for (w, c) in w_req.chunks(rld18::REQS_PER_CHUNK).zip(cols.reqs.chunks(rld18::REQS_PER_CHUNK)) {
        out.push((Poly(rld18::req_base_monos(w)).merged(), 3, c.iter().flat_map(|a| a.iter().map(|b| b.ptr())).collect()));
    }
    out
}

/// Secret-class: `a_hat - sum_x eq(z_lo, x) G(x)` in 3 device words (`G` = the plain RLD
/// polynomial). The GPU loop adds it to its start claim, so round 0 sums to `eps a_hat + mu_t`.
fn rld_offset_dev(eng: &Eng, z_lo: &[Gl3], progs: &[PlainProg], a_hat: Gl3) -> Result<SecSlice, String> {
    let len = 1usize << z_lo.len();
    let z: Vec<E3> = z_lo.iter().map(|&c| gl3_words(c)).collect();
    let mut gs = Vec::with_capacity(progs.len());
    for (poly, deg, cols) in progs {
        let nm = poly.0.len();
        if nm == 0 || nm > SC_PLAN_MONOS || !(1..=4).contains(deg) {
            return Err(format!("{NAME_T39B_LIVE_BIND}: offset program of {nm} monomials, degree {deg}"));
        }
        let mut sc = Sc::new_uninit(eng, 1 + cols.len(), len).map_err(|e| format!("t39b offset Sc: {e:?}"))?;
        eng.eq_into(&z, sc.slot(0)).map_err(|e| format!("t39b offset eq: {e:?}"))?;
        for (k, &p) in cols.iter().enumerate() {
            eng.lift_ptr_into(p, len, sc.slot(1 + k)).map_err(|e| format!("t39b offset lift: {e:?}"))?;
        }
        let ph = poly.encode()?;
        let pd = eng.upload(&ph).map_err(|e| format!("t39b offset program: {e:?}"))?;
        let mut partials = SecSlice::zeroed_on(3 * 1024 * (deg + 1), eng.stream()).map_err(|e| format!("t39b offset partials: {e:?}"))?;
        let mut g = SecSlice::zeroed_on(3 * (deg + 1), eng.stream()).map_err(|e| format!("t39b offset g: {e:?}"))?;
        round_sc_into(eng, &sc, &pd, &ph, nm, *deg, &mut partials, &mut g)?;
        gs.push(g);
    }
    let a = eng.upload(&gl3_words(a_hat)).map_err(|e| format!("t39b offset a_hat: {e:?}"))?;
    let m1 = gl3_words(-Gl3::one());
    let mut parts: Vec<(*const u64, E3)> = vec![(a.ptr(), ONE)];
    for g in &gs {
        parts.push((g.as_ptr(), m1));
        // SAFETY: `g` holds `3 (deg + 1) >= 6` words; words 3..6 are `g(1)`.
        parts.push((unsafe { g.as_ptr().add(3) }, m1));
    }
    let mut off = SecSlice::zeroed_on(3, eng.stream()).map_err(|e| format!("t39b offset: {e:?}"))?;
    eng.lincomb_into(&parts, 1, off.as_mut_ptr()).map_err(|e| format!("t39b offset lincomb: {e:?}"))?;
    Ok(off)
}

/// A proved and self-verified RLD unit: the GPU proof and the public verifier output.
pub struct RldUnitOut {
    pub proof: RldBatchProof,
    pub verified: RldBatchOut<Gl3>,
}

/// The prover step a column provider calls once on the columns it built.
pub type RldProve<'p> = dyn FnMut(&RldCols<'_>) -> Result<RldUnitOut, String> + 'p;

/// RLD unit `spec` (RLD18, RLD23 or GATE) bound to its RP group: GPU weights from the group's top
/// weights, `z_lo = z_end[..n]`, the masks of its homes, the device offset, the GPU prover, then
/// `verify_rld_batch_bound` on `fork` with the same entries and the digest check.
#[allow(clippy::too_many_arguments)]
pub fn prove_rld_bound<F: FsChain>(
    eng: &Eng,
    seed: &GpuSeed,
    mut fork: Blake3Chain,
    plan: &T39bLayerPlan,
    spec: &RldBatchSpec,
    group: &MaskedGroupConsumerOut<Gl3>,
    rt: u32,
    ce: &[RldCastEntry<Gl3>],
    re: &[RldReqEntry<Gl3>],
    cols: &RldCols<'_>,
    ch: &mut F,
) -> Result<RldUnitOut, String> {
    check_fork(&fork, ch, "rld start")?;
    let (n, layer, kind) = (spec.degs.len(), spec.layer, spec.kind);
    if group.z_end.len() < n || cols.casts.len() != ce.len() || cols.reqs.len() != re.len() {
        return Err(format!(
            "{NAME_T39B_LIVE_BIND}: {kind:?} layer {layer}: {} casts for {}, {} heads for {}",
            cols.casts.len(),
            ce.len(),
            cols.reqs.len(),
            re.len()
        ));
    }
    let all = cols.casts.iter().flat_map(|c| c.iter()).chain(cols.reqs.iter().flat_map(|r| r.iter()));
    if let Some(c) = all.into_iter().find(|c| c.len() != 1 << n || c.class() != Class::Secret) {
        return Err(format!("{NAME_T39B_LIVE_BIND}: {kind:?} layer {layer}: column of {} words, {:?}", c.len(), c.class()));
    }
    let z_lo = group.z_end[..n].to_vec();
    let (w_cast, w_req) = (rld_cast_wts(rt, ce), rld18_req_wts(rt, re));
    let homes = t39b_masks::atom_homes(plan, layer, kind)?;
    let masks = t39b_masks::rld_masks(seed, layer, spec, &homes, &group.m_q_terms)?;
    let d2h0 = ak3_mem::secret_d2h_count();
    let off = rld_offset_dev(eng, &z_lo, &plain_progs(&w_cast, &w_req, cols), group.s_pub - group.q_hat)?;
    let out = match kind {
        WireKind::Rld23 | WireKind::Gate => {
            let bs = CastBatchSpec { kind: gpu_kind(kind), layer, z_lo, weights: w_cast };
            prove_cast_batch_masked_gpu(eng, &bs, &CastBatchDev { casts: &cols.casts }, Gl3::zero(), &masks, Some(&off), ch)?
        }
        WireKind::Rld18 if rt == rld18::RT_SHIFT => {
            let z: [Gl3; rld18::N_VARS] = z_lo.try_into().map_err(|_| format!("{NAME_T39B_LIVE_BIND}: RLD18 needs 18 rounds"))?;
            let s = rld18::Rld18Spec { layer, z_lo: z, cast_wts: w_cast, req_wts: w_req };
            let dc = rld18::Rld18DevCols { cast_cols: &cols.casts, req_cols: &cols.reqs };
            rld18::prove_rld18_masked_gpu(eng, &s, &dc, &masks, Some(&off), ch)?
        }
        _ => return Err(format!("{NAME_T39B_LIVE_BIND}: {kind:?} layer {layer} at rt {rt}")),
    };
    drop(off);
    check_engine(eng, "t39b rld unit")?;
    let d2h = ak3_mem::secret_d2h_count().saturating_sub(d2h0);
    if out.secret_d2h_delta != 0 || d2h != 0 {
        return Err(format!("{NAME_T39B_LIVE_D2H}: {kind:?} layer {layer} ({d2h})"));
    }
    let phi = match kind {
        WireKind::Rld18 => RldBoundPhi::Rld18 { rt, casts: ce, reqs: re },
        _ => RldBoundPhi::Casts { rt, casts: ce },
    };
    let verified = verify_rld_batch_bound(spec, group, phi, &to_wire_rld(out.proof.clone()), &mut fork)
        .map_err(|e| format!("{NAME_T39B_LIVE_SELF_VERIFY}: {kind:?} layer {layer}: {e:?}"))?;
    check_fork(&fork, ch, "rld end")?;
    Ok(RldUnitOut { proof: out.proof, verified })
}

/// The device inputs of the B1 RLD unit: the form B1 columns and the `[w, L, H]` cast legs.
pub struct B1Dev<'a> {
    pub cols: &'a crate::gpu1to1::ak3_b1::B1Cols,
    pub legs: &'a crate::gpu1to1::ak3_b1::CastLegs,
}

/// The prover step the B1 column provider calls once on the columns it built.
pub type B1Prove<'p> = dyn FnMut(&B1Dev<'_>) -> Result<RldUnitOut, String> + 'p;

/// The form B1 constants of `mlp.h`: `(f, f_lo, n_h)`.
pub type B1Form = (u32, u32, usize);

/// The B1 RLD unit on its RP group: the GPU weights of the `mlp.h` cast, `zeta = z_end[..25]`, the
/// 11 lambdas, the masks of its 12 atom homes, the GPU prover on the start claim
/// `(S_pub - Q_hat) + claim_of(lam, f, f_lo)`, then `verify_rld_batch_bound` on `fork`.
#[allow(clippy::too_many_arguments)]
pub fn prove_b1_bound<F: FsChain>(
    eng: &Eng,
    seed: &GpuSeed,
    mut fork: Blake3Chain,
    rt: u32,
    plan: &T39bLayerPlan,
    spec: &RldBatchSpec,
    group: &MaskedGroupConsumerOut<Gl3>,
    ce: &[RldCastEntry<Gl3>],
    lam: &[Gl3; zkml_reduction::fasr_next::b1::N_TERMS],
    (f, f_lo, n_h): B1Form,
    dev: &B1Dev<'_>,
    ch: &mut F,
) -> Result<RldUnitOut, String> {
    use crate::gpu1to1::ak3_b1::{prove_b1_masked_full_claim_gpu, B1MaskedFullSpec};
    check_fork(&fork, ch, "b1 start")?;
    let (n, layer) = (spec.degs.len(), spec.layer);
    if spec.kind != WireKind::B1 || ce.len() != 1 || group.z_end.len() < n {
        return Err(format!("{NAME_T39B_LIVE_BIND}: B1 layer {layer}: {:?}, {} casts, {n} rounds", spec.kind, ce.len()));
    }
    let z_lo = group.z_end[..n].to_vec();
    let w = rld_cast_wts(rt, ce);
    let homes = t39b_masks::atom_homes(plan, layer, WireKind::B1)?;
    let masks = t39b_masks::rld_masks(seed, layer, spec, &homes, &group.m_q_terms)?;
    // CC-70: the T39b B1 unit is the floor form of exact 0xF6 at the class constants (claim 0).
    if (f, f_lo) != (zkml_verifier::frac_table_v6::FRAC_H_OP, zkml_verifier::frac_table_v6::FRAC_H_LO) {
        return Err(format!("{}: B1 layer {layer}: (f, f_lo) = ({f}, {f_lo})", zkml_verifier::ew_guard::NAME_H_OP_CLASS));
    }
    let extra = zkml_reduction::fasr_next::b1::claim_floor(lam);
    let a_hat = (group.s_pub - group.q_hat) + extra;
    let bs = B1MaskedFullSpec { layer, zeta: z_lo, lambda: *lam, cast_weights: w[0], masked_claim: a_hat };
    let d2h0 = ak3_mem::secret_d2h_count();
    let out = prove_b1_masked_full_claim_gpu(eng, dev.cols, dev.legs, &bs, &masks, a_hat, ch)?;
    check_engine(eng, "t39b b1 unit")?;
    let d2h = ak3_mem::secret_d2h_count().saturating_sub(d2h0);
    if out.secret_d2h_delta != 0 || d2h != 0 {
        return Err(format!("{NAME_T39B_LIVE_D2H}: B1 layer {layer} ({d2h})"));
    }
    let phi = RldBoundPhi::B1 { rt, n_h, lam, cast: &ce[0], b1_atom_base: 0, extra_public_claim: extra, floor: true };
    let verified = verify_rld_batch_bound(spec, group, phi, &to_wire_rld(out.proof.clone()), &mut fork)
        .map_err(|e| format!("{NAME_T39B_LIVE_SELF_VERIFY}: B1 layer {layer}: {e:?}"))?;
    check_fork(&fork, ch, "b1 end")?;
    Ok(RldUnitOut { proof: out.proof, verified })
}

/// The mask of 1 C6 atom: the sum of its home scalars (the first home is the note's home).
fn atom_mask(seed: &GpuSeed, hs: &[Home]) -> Result<(C6Home, S401Secret), String> {
    let home = match hs.first() {
        Some(&Home::Layer { l, q }) => C6Home::Layer { l, q },
        Some(&Home::OEnd { q }) => C6Home::OEnd { q },
        None => return Err(format!("{NAME_T39B_LIVE_BIND}: C6 atom without a home")),
    };
    // Secret-class: the running sum lives in an `S401Secret`, zeroed on drop.
    let mut acc = S401Secret::new(Gl3::zero());
    for &h in hs {
        acc = S401Secret::new(acc.get() + home_scalar(seed, h)?.get());
    }
    Ok((home, acc))
}

/// The C6 claims a verified RLD unit hands on: cast index -> `(rho, s w_hat)` and head -> the
/// unscaled RLD18 `z` receiver (the values of `T39bLayerState::cast_claim` and `req_claim`).
#[derive(Default)]
pub struct RldClaims {
    pub casts: BTreeMap<usize, EvalClaim<Gl3>>,
    pub reqs: BTreeMap<usize, EvalClaim<Gl3>>,
}

/// C6 notes for every receiver of a verified RLD unit (the verifier's scaled receivers, B6), its
/// X7 `L`, `H` and B1 `POW` receivers, and after RLD23 the X3 and X2 split contexts with their
/// scaled kappas (Trap T2).
pub fn note_rld_receivers(
    seed: &GpuSeed,
    st: &LayerStmt,
    plan: &T39bLayerPlan,
    spec: &RldBatchSpec,
    out: &RldBatchOut<Gl3>,
) -> Result<RldClaims, String> {
    let (layer, kind) = (spec.layer, spec.kind);
    let homes = t39b_masks::atom_homes(plan, layer, kind)?;
    let mut claims = RldClaims::default();
    let (mut k3, mut k2) = (None, None);
    for r in t39b_specs::c6_receivers(st, plan, kind, out)? {
        let a = spec
            .atoms
            .iter()
            .position(|a| a.rs_group == r.mask_rs_group)
            .ok_or_else(|| format!("{NAME_T39B_LIVE_BIND}: {:?} q {} is no {kind:?} atom", r.site, r.mask_rs_group))?;
        let (home, mask) = atom_mask(seed, &homes[a])?;
        let cl = EvalClaim { point: r.point.clone(), value: r.w_hat };
        match r.site {
            C6ConsumerSite::ReqWoZToAvMm(h) => {
                // `req(h)` returns the raw receiver (`req_claim`); the note is its av_mm read
                let raw = out.c6_receivers.iter().find(|x| x.site == r.site);
                let raw = raw.ok_or_else(|| format!("{NAME_T39B_LIVE_BIND}: RLD18 has no z receiver of head {h}"))?;
                claims.reqs.insert(h, EvalClaim { point: raw.point.clone(), value: raw.w_hat });
            }
            C6ConsumerSite::X3SplitToX2Batch => {
                k3 = Some(r.kappa);
                claims.casts.insert(r.cast_idx, cl);
            }
            C6ConsumerSite::X2SplitToXBatch => {
                k2 = Some(r.kappa);
                claims.casts.insert(r.cast_idx, cl);
            }
            _ => {
                claims.casts.insert(r.cast_idx, cl);
            }
        }
        c6_note(layer, r.site, C6ProverNote { point: r.point, w_hat: r.w_hat, kappa: r.kappa, home, mask })?;
    }
    crate::gpu1to1::t39b_c6_notes::x7_note_receivers(layer, &out.x7_receivers, &out.b1_pow_receivers)?;
    if kind == WireKind::Rld23 {
        let miss = |s: &str| format!("{NAME_T39B_LIVE_BIND}: RLD23 layer {layer} has no {s} receiver");
        s401::install_x3(t39b_masks::x3_ctx(seed, layer, k3.ok_or_else(|| miss("X3 split"))?)?);
        s401::install_x2(t39b_masks::x2_ctx(seed, layer, k2.ok_or_else(|| miss("X2 split"))?)?);
    }
    Ok(claims)
}

// -------------------------------------------------------------------------------------------------
// Layer state of the T39b prologue, units and epilogue
// -------------------------------------------------------------------------------------------------

/// The T39b state of 1 layer at exact `0xF6`, owned by `LayerPDev`.
pub struct T39bProverLayer {
    pub layer: u32,
    pub plan: T39bLayerPlan,
    pub seq: T39bSeq,
    pub mu: Gl3,
    pub gam: Gl3,
    /// RP consumer handoffs from the self-verify, in group order.
    pub groups: Vec<MaskedGroupConsumerOut<Gl3>>,
    /// Cast index -> the stored masked C6 claim its cast unit returns.
    pub c6: BTreeMap<usize, EvalClaim<Gl3>>,
    pub req_z: Vec<Option<EvalClaim<Gl3>>>,
    pub wo: Vec<Option<WoHeadSpec<Gl3>>>,
    /// Per head the `Class::Secret` `[sg, m_lo, m_hi]` columns F-1 reads (freed by F-1).
    pub wo_cols: Vec<Option<[ScrubBuf; WO_HEAD_FINALS]>>,
    /// Per head the port instance of its `wo` FULL closing.
    pub wo_inst: Vec<Option<u32>>,
    pub wire: T39bWireParts,
    handle: SharedChain,
}

impl T39bProverLayer {
    /// The layer state after `RG_MU`, `RG_GAMMA`; refused off exact `0xF6`.
    pub fn new(st: &LayerStmt, mu: Gl3, gam: Gl3, ch: &SharedChain) -> Result<Self, String> {
        if !v6(st.stmt_version()) {
            return Err(format!("{NAME_T39B_LIVE_STMT}: layer {}", st.layer));
        }
        let plan = t39b_specs::layer_plan(st)?;
        Ok(Self {
            layer: u32::from(st.layer),
            plan,
            seq: T39bSeq::new(),
            mu,
            gam,
            groups: Vec::new(),
            c6: BTreeMap::new(),
            req_z: vec![None; st.reqs.len()],
            wo: vec![None; st.reqs.len()],
            wo_cols: (0..st.reqs.len()).map(|_| None).collect(),
            wo_inst: vec![None; st.reqs.len()],
            wire: T39bWireParts::default(),
            handle: chain_handle(ch),
        })
    }

    /// A fork of the chain this layer runs on, checked against `ch` at each unit start.
    pub fn fork(&self) -> Blake3Chain {
        self.handle.t39b_fork()
    }

    /// S2: RP (4 groups, plus `G_N3` on layer 15) from the shared spec, then the RP handoffs.
    pub fn prologue_rp<F: FsChain>(
        &mut self,
        eng: &Eng,
        seed: &GpuSeed,
        st: &LayerStmt,
        with_src: impl FnOnce(&MaskedLsPairSpec<Gl3>, &mut PairProve<'_>) -> Result<PairUnitOut, String>,
        ch: &mut F,
    ) -> Result<(), String> {
        if self.wire.rp.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: a second RP on layer {}", self.layer));
        }
        let spec = t39b_specs::rp_spec::<Gl3>(st, &self.plan, self.mu, self.gam)?;
        let fork = self.fork();
        let sp = &spec;
        let out = pair_unit_with(&mut self.seq, "rp", eng, seed, fork, sp, &self.plan.rp, |k: &mut PairProve<'_>| with_src(sp, k), ch)?;
        self.groups = out.verified.consumer_outs;
        self.wire.rp = Some(out.proof);
        Ok(())
    }

    /// S4 (layer `L - 1`): Mode T in its group form (R-RANGE-U) after the prologue, where the
    /// verifier's `verify_live_group` runs: the RP `G_N3` leaf once, the GPU twin on `ch` with the
    /// 2 child mask homes, the self-verify on a fork, then the SinkG claim, `rho_n3` and the
    /// certificate staged for the epilogue and the layer proof. Returns the certificate.
    pub fn mode_t_group_unit<F: FsChain>(
        &mut self,
        seed: &GpuSeed,
        mt: &zkml_reduction::fasr_next::n3_slot0::mode_t::N3ModeTStmt,
        wit: &crate::gpu1to1::n3_mode_t_gpu::ModeTProdWit,
        ch: &mut F,
    ) -> Result<zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof, String> {
        use crate::gpu1to1::n3_mode_t_gpu::{prove_n3_mode_t_group_gpu_on, stage_layer15_cert};
        use zkml_reduction::fasr_next::n3_iface::N3_RANGE_NS;
        use zkml_reduction::fasr_next::n3_slot0::mode_t::{check_mask_once_group, verify_n3_mode_t_group_on, VerifyOpts};
        use zkml_reduction::fasr_next::t39b_plan::RP_GN3_DEPTH;
        use zkml_reduction::fasr_next::t39b_specs::{gn3_group_leaf, NAME_T39B_GN3, RP_GROUP_GN3};
        let l = self.layer;
        if !v6(mt.byte) {
            return Err(format!("{NAME_T39B_LIVE_STMT}: Mode T group byte {:#04x} layer {l}", mt.byte));
        }
        if u32::from(mt.layer) != l || !self.plan.config.has_g_n3 {
            return Err(format!("{NAME_T39B_GN3}: Mode T layer {} on the T39b layer {l} (G_N3 planned {})", mt.layer, self.plan.config.has_g_n3));
        }
        if self.wire.rld23.is_none() || self.wire.b1.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: Mode T group off the prologue end layer {l}"));
        }
        let q_last = self.plan.rp.w_group_q.get(RP_GROUP_GN3).and_then(|g| g.last()).copied();
        let q_last = q_last.ok_or_else(|| format!("{NAME_T39B_GN3}: the plan has no G_N3 child masks layer {l}"))?;
        if self.groups.len() != RP_GROUP_GN3 + 1 {
            return Err(format!("{NAME_T39B_GN3}: {} RP consumer groups held, G_N3 read twice or missing layer {l}", self.groups.len()));
        }
        let g = self.groups.pop().ok_or_else(|| format!("{NAME_T39B_GN3}: no G_N3 group layer {l}"))?;
        if g.group_idx != RP_GROUP_GN3 {
            return Err(format!("{NAME_T39B_GN3}: group {} in the G_N3 place layer {l}", g.group_idx));
        }
        let leaf = gn3_group_leaf(&g, q_last, N3_RANGE_NS as usize, RP_GN3_DEPTH).map_err(|e| format!("{NAME_T39B_GN3}: {e} layer {l}"))?;
        let mut fork = self.fork();
        check_fork(&fork, ch, "Mode T group start")?;
        let out = {
            let m0 = home_scalar(seed, Home::Layer { l, q: leaf.m_q[0].0 })?;
            let m1 = home_scalar(seed, Home::Layer { l, q: leaf.m_q[1].0 })?;
            prove_n3_mode_t_group_gpu_on(&wit.input(mt), &leaf, [m0.get(), m1.get()], ch)?
        };
        let vo = verify_n3_mode_t_group_on(mt, &leaf, &out.cert, &mut fork, &VerifyOpts::default())
            .map_err(|r| format!("{NAME_T39B_LIVE_SELF_VERIFY}: Mode T group layer {l}: {r:?}"))?;
        check_mask_once_group(&vo.claims, &vo.sink, &leaf).map_err(|r| format!("{NAME_T39B_LIVE_SELF_VERIFY}: Mode T group masks layer {l}: {r:?}"))?;
        check_fork(&fork, ch, "Mode T group self-verify end")?;
        let sg = sink_g_in_of(&out)?;
        if (vo.sink.lambda1, vo.sink.lambda2, vo.sink.a_g, vo.sink.kappa) != (sg.lambda1, sg.lambda2, sg.a_g, sg.kappa_g) || vo.sink.rho != out.rho_n3 {
            return Err(format!("{NAME_T39B_LIVE_SELF_VERIFY}: Mode T SinkG claim differs from the verified sink layer {l}"));
        }
        let nd = out.rho_n3.len().checked_sub(mt.ns()).ok_or_else(|| format!("{NAME_T39B_LIVE_BIND}: rho_n3 shorter than ns layer {l}"))?;
        let rho_e3: Vec<crate::gpu1to1::ak3::E3> = out.rho_n3.iter().map(|&x| gl3_words(x)).collect();
        crate::gpu1to1::n3_iface_gpu::note_sink_rho(l, rho_e3, nd)?;
        stage_sink_g_in(mt.byte, l, sg)?;
        let mut out = out;
        out.cols_11_dev.scrub_now().map_err(|e| format!("{NAME_T39B_LIVE_BIND}: Mode T cols_11 scrub {e} layer {l}"))?;
        stage_layer15_cert(mt.byte, out.cert.clone())?;
        Ok(out.cert)
    }

    /// `0xF7` per-layer Mode T v2 units (`X3` FIRST at `f = 21`, then `X2` SECOND at `attn_frac`)
    /// after the prologue. Because `0xF7` `G_N3` uses `WitLeafSink::Column`, this method does NOT
    /// pop `RP_GROUP_GN3` from `self.groups`. Notes both `rho_n3` points, stages both `SinkGInV2`
    /// claims and both certificates, and self-verifies both sites on a forked chain.
    #[allow(clippy::too_many_arguments)]
    pub fn mode_t_v2_units<F: FsChain>(
        &mut self,
        seed: &GpuSeed,
        stmt: u8,
        n_layers: usize,
        main_root: [u8; 32],
        attn_frac: u32,
        x3_codes_ptr: *const u16,
        wit_x3: &crate::gpu1to1::n3_mode_t_gpu::LayerSiteV2Witness,
        x2_codes_ptr: *const u16,
        wit_x2: &crate::gpu1to1::n3_mode_t_gpu::LayerSiteV2Witness,
        ch: &mut F,
        stream: crate::gpu1to1::ak3_mem::Stream,
    ) -> Result<
        (
            zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
            zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof,
        ),
        String,
    > {
        use crate::gpu1to1::n3_mode_t_gpu::{
            layer15_mask_seed, oend_v7_mask_seed, prove_n3_mode_t_v2_site_gpu_with_frac_on,
            scrub_secret_dev_buf, stage_layer_v2_certs,
        };
        use zkml_reduction::fasr_next::n3_iface::{N3LayerSite, N3_RANGE_NS};
        use zkml_reduction::fasr_next::n3_slot0::mode_t::{VerifyOpts, N3_MG_LAYER15_RS_GROUP};
        use zkml_reduction::fasr_next::n3_slot0::mode_t_v2::{
            bf16_mode_t_v2_table_for_frac, check_mask_once_v2, logical_slot_of_layer_site,
            production_bf16_mode_t_v2_table, verify_n3_mode_t_v2_on, N3ModeTV2Stmt, ND_PROD_V2,
            N3_V2_ATTN_FRAC_MIN,
        };
        use zkml_reduction::skel::mask_slot::N3_MG_X2_RS_GROUP;
        let l = self.layer;
        if !zkml_verifier::fasr_next::is_v7zk(stmt) {
            return Err(format!("{NAME_T39B_LIVE_STMT}: Mode T v2 byte {stmt:#04x} layer {l}"));
        }
        if !self.plan.config.has_g_n3 {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: Mode T v2 without planned G_N3 layer {l}"));
        }
        if self.wire.rld23.is_none() || self.wire.b1.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: Mode T v2 off prologue end layer {l}"));
        }
        let ns = N3_RANGE_NS as usize;
        let nd = ND_PROD_V2;
        let layer_u16 = u16::try_from(l).map_err(|_| format!("{NAME_T39B_LIVE_BIND}: layer {l}"))?;
        let n_layers_u16 = u16::try_from(n_layers).map_err(|_| format!("{NAME_T39B_LIVE_BIND}: n_layers {n_layers}"))?;
        let head_norm_listed = zkml_reduction::resident::reduce::masked_port::clear_at_byte(stmt)
            .contains(&zkml_reduction::resident::reduce::masked_port::ClearPart::HeadNorm);

        let layer_seed_v = layer15_mask_seed(seed, l)?;
        let layer_seed: &[u8; 32] = layer_seed_v[..]
            .try_into()
            .map_err(|_| format!("{NAME_T39B_LIVE_BIND}: layer_seed not 32 bytes layer {l}"))?;
        let oend_seed_v = oend_v7_mask_seed(seed)?;
        let oend_seed: &[u8; 32] = oend_seed_v[..]
            .try_into()
            .map_err(|_| format!("{NAME_T39B_LIVE_BIND}: oend_seed not 32 bytes layer {l}"))?;

        let mut fork = self.fork();
        check_fork(&fork, ch, "Mode T v2 start")?;

        let mut run_site = |site: N3LayerSite,
                            table_frac: u32,
                            q_mg: u32,
                            codes_ptr: *const u16,
                            wit: &crate::gpu1to1::n3_mode_t_gpu::LayerSiteV2Witness|
         -> Result<zkml_reduction::fasr_next::n3_slot0::mode_t::N3FinalProof, String> {
            let m_g = home_scalar(seed, Home::Layer { l, q: q_mg })?.get();
            let out = prove_n3_mode_t_v2_site_gpu_with_frac_on(
                stmt,
                site,
                layer_u16,
                n_layers_u16,
                ns,
                nd,
                table_frac,
                main_root,
                layer_seed,
                oend_seed,
                Some(m_g),
                codes_ptr,
                &wit.u_dev,
                &wit.cols_107_dev,
                &wit.s_digs_dev,
                &wit.s_carries_dev,
                ch,
                stream,
            )?;
            let slot = logical_slot_of_layer_site(layer_u16, n_layers_u16, site)
                .ok_or_else(|| format!("{NAME_T39B_LIVE_BIND}: bad slot layer {l} {site:?}"))?;
            let table = if table_frac == N3_V2_ATTN_FRAC_MIN {
                production_bf16_mode_t_v2_table()?
            } else {
                bf16_mode_t_v2_table_for_frac(table_frac)?
            };
            let st_v2 = N3ModeTV2Stmt {
                byte: stmt,
                head_norm_listed,
                layer: layer_u16,
                n_layers: n_layers_u16,
                slot,
                ns,
                nd,
                root: main_root,
                table,
            };
            let vo = verify_n3_mode_t_v2_on(&st_v2, &out.cert, &mut fork)
                .map_err(|r| format!("{NAME_T39B_LIVE_SELF_VERIFY}: Mode T v2 {site:?} layer {l}: {r:?}"))?;
            check_mask_once_v2(&vo.claims, &vo.sink)
                .map_err(|r| format!("{NAME_T39B_LIVE_SELF_VERIFY}: Mode T v2 {site:?} masks layer {l}: {r:?}"))?;
            check_fork(&fork, ch, "Mode T v2 site self-verify end")?;
            let sg = sink_g_in_v2_of(&out)?;
            if (vo.sink.lam, vo.sink.a_g, vo.sink.kappa_g) != (sg.lambdas, sg.a_g, sg.kappa_g)
                || vo.sink.r_g != out.rho_n3
            {
                return Err(format!(
                    "{NAME_T39B_LIVE_SELF_VERIFY}: Mode T v2 {site:?} SinkG differs from verified sink layer {l}"
                ));
            }
            let rho_e3: Vec<crate::gpu1to1::ak3::E3> = out.rho_n3.iter().map(|&x| gl3_words(x)).collect();
            crate::gpu1to1::n3_iface_gpu::note_sink_rho_site_e3(l, site, rho_e3, nd)?;
            stage_sink_g_in_v2(stmt, l, site, sg)?;
            scrub_secret_dev_buf(out.cols_107_dev, stream);
            scrub_secret_dev_buf(out.u_dev, stream);
            Ok(out.cert)
        };

        let cert_x3 = run_site(
            N3LayerSite::X3,
            N3_V2_ATTN_FRAC_MIN,
            N3_MG_LAYER15_RS_GROUP as u32,
            x3_codes_ptr,
            wit_x3,
        )?;
        let cert_x2 = run_site(
            N3LayerSite::X2,
            attn_frac,
            N3_MG_X2_RS_GROUP as u32,
            x2_codes_ptr,
            wit_x2,
        )?;
        stage_layer_v2_certs(l, cert_x3.clone(), cert_x2.clone());
        Ok((cert_x3, cert_x2))
    }

    /// S3 RLD unit `kind` (RLD18, RLD23 in the prologue; GATE at its cast) on its RP group as 1
    /// `T39bSeq` unit, then its C6 notes and claims. `with_cols` builds the columns inside the
    /// unit, runs the prover on them once and frees them. B1 is refused by name.
    pub fn rld_unit<F: FsChain>(
        &mut self,
        eng: &Eng,
        seed: &GpuSeed,
        st: &LayerStmt,
        kind: WireKind,
        with_cols: impl FnOnce(&mut RldProve<'_>) -> Result<RldUnitOut, String>,
        ch: &mut F,
    ) -> Result<(), String> {
        let w = &self.wire;
        let (done, after) = match kind {
            WireKind::Rld18 => (w.rld18.is_some(), w.rp.is_some()),
            WireKind::Rld23 => (w.rld23.is_some(), w.rld18.is_some()),
            WireKind::Gate => (w.gate.is_some(), w.rld23.is_some()),
            WireKind::B1 => (w.b1.is_some(), w.rld23.is_some()),
        };
        if done || !after {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: {kind:?} on layer {} (done {done})", self.layer));
        }
        let spec = t39b_specs::rld_spec(st, &self.plan, kind)?;
        let (name, est) = match kind {
            WireKind::Rld18 => ("rld18", EST_RLD18_BYTES),
            WireKind::Rld23 => ("rld23", EST_RLD23_BYTES),
            WireKind::Gate => ("gate", EST_GATE_BYTES),
            WireKind::B1 => ("b1", EST_B1_BYTES),
        };
        let g = self
            .groups
            .get(t39b_specs::rp_group_of(kind))
            .ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: RP has no group for {kind:?} layer {}", self.layer))?;
        let (ce, re) = t39b_specs::rld_entries(st, kind, g)?;
        let (mut fork, plan) = (Some(self.handle.t39b_fork()), &self.plan);
        let out = self.seq.unit(name, est, || {
            let out = with_cols(&mut |cols: &RldCols<'_>| {
                let f = fork.take().ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: {kind:?} proved twice"))?;
                prove_rld_bound(eng, seed, f, plan, &spec, g, st.rt, &ce, &re, cols, ch)
            });
            let rel = release_secret_pool(eng);
            let out = out?;
            rel?;
            Ok(out)
        })?;
        let claims = note_rld_receivers(seed, st, &self.plan, &spec, &out.verified)?;
        self.c6.extend(claims.casts);
        for (h, c) in claims.reqs {
            *self.req_z.get_mut(h).ok_or_else(|| format!("{NAME_T39B_LIVE_WIRE}: z receiver of head {h}"))? = Some(c);
        }
        self.put_rld(kind, out.proof)
    }

    /// S5 U3: the B1 RLD of `mlp.h` (after RLD23) as 1 `T39bSeq` unit, then its C6 notes
    /// (`HToSwiglu`) and claim. `with_cols` builds the B1 columns inside the unit.
    #[allow(clippy::too_many_arguments)]
    pub fn b1_unit<F: FsChain>(
        &mut self,
        eng: &Eng,
        seed: &GpuSeed,
        st: &LayerStmt,
        lam: &[Gl3; zkml_reduction::fasr_next::b1::N_TERMS],
        form: B1Form,
        with_cols: impl FnOnce(&mut B1Prove<'_>) -> Result<RldUnitOut, String>,
        ch: &mut F,
    ) -> Result<(), String> {
        let kind = WireKind::B1;
        if self.wire.b1.is_some() || self.wire.rld23.is_none() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: B1 on layer {} (done {})", self.layer, self.wire.b1.is_some()));
        }
        let spec = t39b_specs::rld_spec(st, &self.plan, kind)?;
        let g = self
            .groups
            .get(t39b_specs::rp_group_of(kind))
            .ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: RP has no group for B1 layer {}", self.layer))?;
        let (ce, _) = t39b_specs::rld_entries(st, kind, g)?;
        let (mut fork, plan, rt) = (Some(self.handle.t39b_fork()), &self.plan, st.rt);
        let out = self.seq.unit("b1", EST_B1_BYTES, || {
            let out = with_cols(&mut |dev: &B1Dev<'_>| {
                let fk = fork.take().ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: B1 proved twice"))?;
                prove_b1_bound(eng, seed, fk, rt, plan, &spec, g, &ce, lam, form, dev, ch)
            });
            let rel = release_secret_pool(eng);
            let out = out?;
            rel?;
            Ok(out)
        })?;
        let claims = note_rld_receivers(seed, st, &self.plan, &spec, &out.verified)?;
        self.c6.extend(claims.casts);
        self.put_rld(kind, out.proof)
    }

    /// The stored C6 claim of cast `i` (the value `cast_t39b` returns).
    pub fn cast_claim(&self, i: usize) -> Result<EvalClaim<Gl3>, String> {
        self.c6.get(&i).cloned().ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: cast {i} has no C6 claim on layer {}", self.layer))
    }

    /// Store the GPU proof of RLD unit `kind` as its wire part (each kind once).
    pub fn put_rld(&mut self, kind: WireKind, p: RldBatchProof) -> Result<(), String> {
        if wire_kind(p.kind) != kind {
            return Err(format!("{NAME_T39B_LIVE_WIRE}: {kind:?} slot got a {:?} proof", p.kind));
        }
        let w = &mut self.wire;
        let slot = match kind {
            WireKind::Rld18 => &mut w.rld18,
            WireKind::Rld23 => &mut w.rld23,
            WireKind::Gate => &mut w.gate,
            WireKind::B1 => &mut w.b1,
        };
        if slot.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: a second {kind:?} on layer {}", self.layer));
        }
        *slot = Some(to_wire_rld(p));
        Ok(())
    }

    /// S4 L15: the SinkG unit after F-1 on the N3 sink layer only, from the staged Mode T claim
    /// and the layer's `Y_rho` table (its 3 coordinate columns live inside the unit).
    pub fn sink_g_unit<F: FsChain>(
        &mut self,
        eng: &Eng,
        seed: &GpuSeed,
        log_n: u32,
        y_rho: Option<&crate::gpu1to1::ak3::Tab>,
        ch: &mut F,
    ) -> Result<(), String> {
        use crate::gpu1to1::ak3_rld::{prove_sink_g_masked_ip_gpu, sink_g_prod_g_table, SinkGDev, SinkGSpec, SINK_G_LEN};
        use zkml_reduction::fasr_next::rld::{sink_g_prod_table, verify_sink_g_masked_ip, SinkGStatement};
        let layer = self.layer;
        let (sg, y) = match (self.plan.sink_g, y_rho) {
            (None, None) => return Ok(()),
            (Some(sg), Some(y)) => (sg, y),
            (s, y) => {
                return Err(format!("{NAME_T39B_LIVE_ORDER}: SinkG plan slots {}, Y_rho {} layer {layer}", s.is_some(), y.is_some()))
            }
        };
        if self.wire.wo.is_none() || self.wire.sink_g.is_some() || y.n != SINK_G_LEN {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: SinkG on layer {layer} (Y_rho of {})", y.n));
        }
        let v = take_sink_g_in(layer)?;
        let spec = SinkGSpec { layer, lambda1: v.lambda1, lambda2: v.lambda2, a_g: v.a_g, kappa_g: v.kappa_g };
        let stmt = SinkGStatement::<Gl3> {
            layer,
            log_n,
            lambda1: v.lambda1,
            lambda2: v.lambda2,
            a_g: v.a_g,
            kappa_g: v.kappa_g,
            rb_start: sg.rb.start,
            mg_rs_group: sg.q_mg,
            my_rs_group: sg.q_my,
        };
        let mut fork = self.fork();
        check_fork(&fork, ch, "SinkG start")?;
        let out = self.seq.unit("sink_g", EST_SINKG_BYTES, || {
            let r = (|| {
                let bad = |what: &str, e: String| format!("{NAME_T39B_LIVE_BIND}: SinkG Y_rho {what}: {e}");
                let mut cells = eng.zeroed(3 * SINK_G_LEN).map_err(|e| bad("cells", format!("{e:?}")))?;
                // A range flag only, never read back: it holds no witness word.
                let mut err =
                    DevBuf::<u32>::zeroed_on(1, Class::Work, eng.stream()).map_err(|e| bad("flag", format!("{e:?}")))?;
                let n = SINK_G_LEN as u64;
                crate::gpu1to1::p2c_b1::e3_deinterleave(eng, y, &mut cells, 0, n, 2 * n, &mut err)
                    .map_err(|e| bad("split", format!("{e:?}")))?;
                // SAFETY: `cells` holds `3 * SINK_G_LEN` words.
                let cols = (0..3)
                    .map(|k| {
                        eng.copy_dev(unsafe { cells.ptr().add(k * SINK_G_LEN) }, SINK_G_LEN)
                            .map_err(|e| bad("column", format!("{e:?}")))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                drop((cells, err));
                let masks = t39b_masks::sink_g_masks(seed, &sg)?;
                let g_tab = sink_g_prod_g_table(v.lambda1, v.lambda2)?;
                prove_sink_g_masked_ip_gpu(eng, &spec, &SinkGDev { y_rho: [&*cols[0], &*cols[1], &*cols[2]] }, &g_tab, &masks, ch)
            })();
            let rel = release_secret_pool(eng);
            let out = r?;
            rel?;
            Ok(out)
        })?;
        if out.secret_d2h_delta != 0 {
            return Err(format!("{NAME_T39B_LIVE_D2H}: SinkG layer {layer} ({})", out.secret_d2h_delta));
        }
        let w = to_wire_sink_g(out.proof);
        let table = sink_g_prod_table().map_err(|e| format!("{NAME_T39B_LIVE_SELF_VERIFY}: SinkG table: {e}"))?;
        verify_sink_g_masked_ip(&stmt, table, &w, &mut fork)
            .map_err(|e| format!("{NAME_T39B_LIVE_SELF_VERIFY}: SinkG layer {layer}: {e}"))?;
        check_fork(&fork, ch, "SinkG end")?;
        self.wire.sink_g = Some(w);
        Ok(())
    }

    /// `0xF7` dual `SinkG` v2 units after F-1 on every layer `0..16`: `X3` (`27 << 16`, `q_mg = 16,383`)
    /// FIRST, then `X2` (`24 << 16`, `q_mg = 16,137`) SECOND, matching `t39b_specs::verify_epilogue`.
    pub fn sink_g_units_v2<F: FsChain>(
        &mut self,
        eng: &Eng,
        seed: &GpuSeed,
        stmt: u8,
        log_n: u32,
        y_rho_x3: Option<&crate::gpu1to1::ak3::Tab>,
        y_rho_x2: Option<&crate::gpu1to1::ak3::Tab>,
        ch: &mut F,
    ) -> Result<(), String> {
        use crate::gpu1to1::ak3_rld::{
            prove_sink_g_v2_masked_ip_gpu, sink_g_prod_g_table_v2, SinkGDev, SinkGSpecV2, SINK_G_LEN,
        };
        use zkml_reduction::fasr_next::cast_exact::{N3_Y_RHO_X2_OFFSET_V7, N3_Y_RHO_X3_OFFSET_V7};
        use zkml_reduction::fasr_next::n3_iface::N3LayerSite;
        use zkml_reduction::fasr_next::rld::{
            sink_g_prod_table_v2, verify_sink_g_masked_ip_v2, SinkGStatementV2,
        };
        let layer = self.layer;
        if !zkml_verifier::fasr_next::is_v7zk(stmt) {
            return Err(format!("{NAME_T39B_LIVE_STMT}: SinkG v2 byte {stmt:#04x} layer {layer}"));
        }
        if self.wire.wo.is_none() || self.wire.sink_g.is_some() || self.wire.sink_g_x2.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: SinkG v2 order layer {layer}"));
        }
        let (Some(sg_x3), Some(y_x3)) = (self.plan.sink_g, y_rho_x3) else {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: SinkG v2 missing X3 slot or Y_rho layer {layer}"));
        };
        let (Some(sg_x2), Some(y_x2)) = (self.plan.sink_g_x2, y_rho_x2) else {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: SinkG v2 missing X2 slot or Y_rho layer {layer}"));
        };
        if y_x3.n != SINK_G_LEN || y_x2.n != SINK_G_LEN {
            return Err(format!(
                "{NAME_T39B_LIVE_ORDER}: SinkG v2 Y_rho lens ({}, {}) layer {layer}",
                y_x3.n, y_x2.n
            ));
        }
        let (sq_tab, big_tab) = sink_g_prod_table_v2()
            .map_err(|e| format!("{NAME_T39B_LIVE_SELF_VERIFY}: SinkG v2 table: {e}"))?;

        let mut prove_one = |site: N3LayerSite,
                             sg: zkml_reduction::fasr_next::t39b_plan::SinkGSlots,
                             y: &crate::gpu1to1::ak3::Tab,
                             y_base: u64,
                             unit_name: &'static str|
         -> Result<WireSinkG<Gl3>, String> {
            let v = take_sink_g_in_v2(layer, site)?;
            let spec = SinkGSpecV2 {
                layer,
                y_rho_base_offset: y_base,
                lambdas: v.lambdas,
                a_g: v.a_g,
                kappa_g: v.kappa_g,
            };
            let st_v2 = SinkGStatementV2::<Gl3>::for_site(
                stmt,
                layer,
                log_n,
                site,
                v.lambdas,
                v.a_g,
                v.kappa_g,
                sg,
            );
            let mut fork = self.fork();
            check_fork(&fork, ch, "SinkG v2 start")?;
            let out = self.seq.unit(unit_name, EST_SINKG_BYTES, || {
                let r = (|| {
                    let bad = |what: &str, e: String| format!("{NAME_T39B_LIVE_BIND}: SinkG v2 {site:?} Y_rho {what}: {e}");
                    let mut cells = eng.zeroed(3 * SINK_G_LEN).map_err(|e| bad("cells", format!("{e:?}")))?;
                    let mut err =
                        DevBuf::<u32>::zeroed_on(1, Class::Work, eng.stream()).map_err(|e| bad("flag", format!("{e:?}")))?;
                    let n = SINK_G_LEN as u64;
                    crate::gpu1to1::p2c_b1::e3_deinterleave(eng, y, &mut cells, 0, n, 2 * n, &mut err)
                        .map_err(|e| bad("split", format!("{e:?}")))?;
                    // SAFETY: `cells` holds `3 * SINK_G_LEN` words.
                    let cols = (0..3)
                        .map(|k| {
                            eng.copy_dev(unsafe { cells.ptr().add(k * SINK_G_LEN) }, SINK_G_LEN)
                                .map_err(|e| bad("column", format!("{e:?}")))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    drop((cells, err));
                    let masks = t39b_masks::sink_g_masks_at(seed, layer, &sg)?;
                    let g_tab = sink_g_prod_g_table_v2(v.lambdas)?;
                    prove_sink_g_v2_masked_ip_gpu(
                        eng,
                        &spec,
                        &SinkGDev { y_rho: [&*cols[0], &*cols[1], &*cols[2]] },
                        &g_tab,
                        &masks,
                        ch,
                    )
                })();
                let rel = release_secret_pool(eng);
                let out = r?;
                rel?;
                Ok(out)
            })?;
            if out.secret_d2h_delta != 0 {
                return Err(format!("{NAME_T39B_LIVE_D2H}: SinkG v2 {site:?} layer {layer} ({})", out.secret_d2h_delta));
            }
            let w = to_wire_sink_g(out.proof);
            verify_sink_g_masked_ip_v2(&st_v2, sq_tab, big_tab, &w, &mut fork)
                .map_err(|e| format!("{NAME_T39B_LIVE_SELF_VERIFY}: SinkG v2 {site:?} layer {layer}: {e}"))?;
            check_fork(&fork, ch, "SinkG v2 end")?;
            Ok(w)
        };

        let w_x3 = prove_one(N3LayerSite::X3, sg_x3, y_x3, N3_Y_RHO_X3_OFFSET_V7, "sink_g_x3")?;
        let w_x2 = prove_one(N3LayerSite::X2, sg_x2, y_x2, N3_Y_RHO_X2_OFFSET_V7, "sink_g_x2")?;
        self.wire.sink_g = Some(w_x3);
        self.wire.sink_g_x2 = Some(w_x2);
        Ok(())
    }

    /// S4: CP8 then CP16 at the epilogue FT position, from the shared specs on `pts`; each pair
    /// is 1 unit and `with_src` builds its sources inside it.
    #[allow(clippy::too_many_arguments)]
    pub fn epilogue_cp<F: FsChain>(
        &mut self,
        eng: &Eng,
        seed: &GpuSeed,
        st: &LayerStmt,
        beta: &[Gl3],
        gam_ls: Gl3,
        pts: &t39b_specs::CpPoints<Gl3>,
        mut with_src: impl FnMut(&MaskedLsPairSpec<Gl3>, &mut PairProve<'_>) -> Result<PairUnitOut, String>,
        ch: &mut F,
    ) -> Result<(), String> {
        if self.wire.rp.is_none() || self.wire.cp8.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: CP on layer {} (RP done {})", self.layer, self.wire.rp.is_some()));
        }
        let [s8, s16] = t39b_specs::cp_specs::<Gl3>(st, &self.plan, beta, gam_ls, pts)?;
        let f8 = self.fork();
        let o8 = pair_unit_with(&mut self.seq, "cp8", eng, seed, f8, &s8, &self.plan.cp8, |k: &mut PairProve<'_>| with_src(&s8, k), ch)?;
        self.wire.cp8 = Some(o8.proof);
        let f16 = self.fork();
        let o16 = pair_unit_with(&mut self.seq, "cp16", eng, seed, f16, &s16, &self.plan.cp16, |k: &mut PairProve<'_>| with_src(&s16, k), ch)?;
        self.wire.cp16 = Some(o16.proof);
        Ok(())
    }

    /// `req(h)` at `0xF6`: the F-1 statement of head `h`, its `[sg, m_lo, m_hi]` columns and the
    /// port instance of its `wo` FULL closing (whose `phi` waits for F-1).
    pub fn put_wo(&mut self, h: usize, spec: WoHeadSpec<Gl3>, cols: [ScrubBuf; WO_HEAD_FINALS], inst: u32) -> Result<(), String> {
        if h >= self.wo.len() || self.wo[h].is_some() || self.wire.wo.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: wo head {h} on layer {}", self.layer));
        }
        self.wo[h] = Some(spec);
        self.wo_cols[h] = Some(cols);
        self.wo_inst[h] = Some(inst);
        Ok(())
    }

    /// The RLD18 `z -> av_mm(h)` receiver claim of head `h` (the value `req(h)` returns), once.
    pub fn take_req_z(&mut self, h: usize) -> Result<EvalClaim<Gl3>, String> {
        let layer = self.layer;
        self.req_z
            .get_mut(h)
            .and_then(Option::take)
            .ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: head {h} has no RLD18 z claim on layer {layer}"))
    }

    /// S4: F-1 over every head stored by `req(h)` as 1 unit (the head columns free inside it),
    /// then the `phi_wo_hat` of each `wo` FULL closing.
    pub fn epilogue_f1<F: FsChain>(&mut self, eng: &Eng, seed: &GpuSeed, ch: &mut F) -> Result<(), String> {
        if self.wire.wo.is_some() {
            return Err(format!("{NAME_T39B_LIVE_ORDER}: a second F-1 on layer {}", self.layer));
        }
        let specs: Vec<WoHeadSpec<Gl3>> = self
            .wo
            .iter()
            .enumerate()
            .map(|(h, s)| s.clone().ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: head {h} has no wo spec")))
            .collect::<Result<_, _>>()?;
        let insts: Vec<u32> = self
            .wo_inst
            .iter()
            .enumerate()
            .map(|(h, i)| i.ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: head {h} has no wo port")))
            .collect::<Result<_, _>>()?;
        let held: Vec<[ScrubBuf; WO_HEAD_FINALS]> = std::mem::take(&mut self.wo_cols)
            .into_iter()
            .enumerate()
            .map(|(h, c)| c.ok_or_else(|| format!("{NAME_T39B_LIVE_ORDER}: head {h} has no wo columns")))
            .collect::<Result<_, _>>()?;
        let layer = self.layer;
        let out = self.seq.unit("f1", EST_F1_BYTES, || {
            let cols: Vec<[&DevBuf<u64>; WO_HEAD_FINALS]> = held.iter().map(|c| [&*c[0], &*c[1], &*c[2]]).collect();
            let out = prove_wo_raised_finals_gpu(eng, seed, layer, &specs, &cols, ch);
            drop(cols);
            drop(held);
            let rel = release_secret_pool(eng);
            let out = out?;
            rel?;
            Ok(out)
        })?;
        for ((hs, pf), &inst) in specs.iter().zip(&out.proof.heads).zip(&insts) {
            crate::gpu1to1::ak3_mreq::wo_phi_set(layer, inst, wo_phi_hat(hs, &pf.hats)?)?;
        }
        self.wire.wo = Some(out.proof);
        Ok(())
    }

    /// The finished layer wire into the stash (`0xF6` or `0xF7`).
    pub fn finish(self, stmt: u8, n_layers: usize) -> Result<(), String> {
        let layer = u16::try_from(self.layer).map_err(|_| format!("{NAME_T39B_LIVE_WIRE}: layer {}", self.layer))?;
        let w = self.wire.into_wire_at(stmt, layer, n_layers)?;
        stash_put(stmt, w)
    }
}
