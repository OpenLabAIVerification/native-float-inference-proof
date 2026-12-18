use std::cell::RefCell;
use std::collections::BTreeMap;

use ark_ff::{One, Zero};

use super::{Refused, V4Site, V4Verifier};
pub use crate::den_stack::{
    verify_db_closing_v6_real, verify_db_prologue_v6_real, C2pLayerFunctionalSet,
    DbLayerFoldedProof, EXP_DCLAIM, MAX_LAYERS_V6, ORACLE_LAYER_EXP_Y_ID, ORACLE_LAYER_MAIN_ID,
};
use crate::fasr_next::c2p_verify::verify::{LinClaim as CvLinClaim, LinTerm as CvLinTerm};
pub use crate::fasr_next::d29_mask_p10_p6::{NAME_EXP_LS_IDENTITY, NAME_EXP_Y_ROOT_MISMATCH};
use crate::fasr_next::d29_mask_p10_p6::{
    census_units, merge_layer_c2p_functional_set, verify_opening_unit_budget_v6,
};
use crate::fasr_next::exp::d29::{av_mm_home_q, e3_atom_home_q_checked, LayerPads};
pub use crate::fasr_next::exp::{
    bind_exp_head_v6_to_db, e3_atom_round_indices, e3_masked_round_degs, e3_rb_frame_start,
    exp_ls_claim_count, exp_ls_shared_c_qs, exp_ls_wit_groups, smax_point_with_heads,
    tab_rb_frame_start, v_cap_code_at, verify_exp_head_v6_phase_b_hooked, verify_v6_exp_epilogue,
    E3EpiAtom, ExpBlockMaskedProof, ExpEpiV6Proof, ExpHeadMaskedProof, ExpLayer, ExpLsDeepLevel,
    ExpLsPairMaskedProof, ExpLsPairSlotPlan, ExpLsRaggedLevel, ExpLsSlotPlan, ExpLsSplitLevel,
    ExpLsTabMaskedProof, ExpLsWitGroup, ExpLsWitMaskedProof, MaskedBlockHook, MAX_D_CAP,
    NAME_EXP_LS_SLOT_OVERLAP,
};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::FsChain;
use crate::fasr_next::msc::{self, LinClaim, LinTerm, TieItem, TieKind};
use crate::goldilocks::Goldilocks3;
use crate::matmul::EvalClaim;
use crate::skel::c2p_map::LayerMap;
use crate::skel::mask_slot::{
    slot_base_checked, ROUND_FRAME, R_B_CELLS, R_B_START, R_S_CELLS, R_S_START,
};
pub use zkml_verifier::db_commit::{DenCol, DenRegistry, DenShape, DEN_PAD_COORDS, DEN_SLOTS};
use zkml_verifier::fasr_next::{is_v6zk, REQ_QB};

type C3 = Goldilocks3;

/// Refusal name when a `0xF6` proof reaches `bind_den` with missing or unopened layers.
pub const NAME_DEN_MISSING_V6: &str = "0xF6 Den+Part10+Part6 layer opening missing at bind_den";
/// Refusal name when a folded closing claim (`SIGMA'_DB`, `SIGMA'_E3,b`, or atom) is refused.
pub const NAME_DEN_CLOSING_FAIL: &str = "0xF6 Den/E3 folded closing claim refused";
/// Refusal name when the `V`-cap bound check fails at `0xF6`.
pub const NAME_DEN_VCAP_FAIL: &str = "0xF6 V-cap bound exceeds 2^32 or out_frac invalid";
/// Refusal name when a Den slot `D` lies outside `[1, 2^32]` (prover GPU twin `DenSlotsErr::DenRange`,
/// 4C freeze check 3; the verifier twin is `DbRefusal::DenRange`).
pub const NAME_DEN_RANGE_FAIL: &str = "0xF6 Den slot D outside [1, 2^32]";
/// Refusal name when MC-8 / ZM-7 read-count discipline fails on the layer C2' functional set.
pub const NAME_DEN_READ_COUNT: &str = "0xF6 Den/E3 MC-8 ZM-7 slot read count exceeded";
/// Refusal name when a `0xF6` statement carries `n_g != 1` (T38-11: deferred groups not wired at `0xF6`).
pub const NAME_V6_NG_NOT_ONE: &str =
    "0xF6 statement pins n_g = 1 (deferred layer groups not wired at 0xF6)";
/// Refusal name when a `0xF6` section carries non-empty clear `denoms`.
pub const NAME_DEN_NONEMPTY_V6: &str = "0xF6 section must carry empty clear denoms";

/// Exact `0xF6` `n_g = 1` pin (T38-11): refuses any `n_g != 1` at exact `0xF6`, strictly inert
/// at all other 255 statement bytes (`0x04`, `0xF4`, `0xF5`, etc.).
pub fn check_v6_stmt_n_g(stmt: u8, n_g: u16) -> Result<(), Refused> {
    if is_v6zk(stmt) && n_g != 1 {
        return Err(refused(
            V4Site::Statement,
            format!("{NAME_V6_NG_NOT_ONE} (got n_g={n_g})"),
        ));
    }
    Ok(())
}

/// Deterministic live `DenRegistry` placement in `C2P_MAIN(l)` shared by prover (`T38-1`) and
/// verifier (`T38-4`): aligns `base` up to `shape.cells_per_slot()` immediately after `data_end`
/// and reserves the layer-15 N3 Mode T region below `slot_base_checked(log_n)`.
pub fn den_registry_for_layer(
    log_n: u32,
    data_end: u64,
    shape: &DenShape,
) -> Result<DenRegistry, String> {
    let align = shape.cells_per_slot() as u64;
    if align == 0 || !align.is_power_of_two() {
        return Err("0xF6 DenRegistry: invalid cells_per_slot alignment".into());
    }
    let base = data_end
        .checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or_else(|| "0xF6 DenRegistry: alignment overflow".to_string())?;
    let base_usize = usize::try_from(base)
        .map_err(|_| "0xF6 DenRegistry: base exceeds usize".to_string())?;
    let reg = DenRegistry { base: base_usize };
    if !reg.mask_region_ok(shape) {
        return Err(format!("0xF6 DenRegistry: mask region misaligned at base={base}"));
    }
    let slot_start = slot_base_checked(log_n)
        .ok_or_else(|| format!("0xF6 DenRegistry: log_n {log_n} lacks mask slot"))?;
    let n3_reserve = crate::skel::mask_slot::N3_MAIN15_CELLS_RECORD;
    let limit = slot_start
        .checked_sub(n3_reserve)
        .ok_or_else(|| format!("0xF6 DenRegistry: log_n {log_n} has no room before N3 reserve"))?;
    let end = reg.mask_end(shape) as u64;
    if end > limit {
        return Err(format!(
            "0xF6 DenRegistry: end {end} exceeds limit {limit} (slot_start={slot_start}, n3_reserve={n3_reserve})"
        ));
    }
    Ok(reg)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static SKIP_BIND_MISSING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only removal control for missing-layer refusal in [`bind_den`].
#[cfg(any(test, feature = "test-support"))]
pub struct SkipMissingGuard(bool);

#[cfg(any(test, feature = "test-support"))]
pub fn disable_missing_bundle_for_test() -> SkipMissingGuard {
    SkipMissingGuard(SKIP_BIND_MISSING.with(|c| c.replace(true)))
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for SkipMissingGuard {
    fn drop(&mut self) {
        SKIP_BIND_MISSING.with(|c| c.set(self.0));
    }
}

fn refused(site: V4Site, why: impl Into<String>) -> Refused {
    Refused { site, why: why.into() }
}

/// Canonical public wire payload for the exact `0xF6` Den + masked E3 + exp epilogue section.
/// Holds zero clear Secret cells and zero unsalted Den hashes: Den columns bind strictly through
/// the salted C2' oracle-1 commitment root (`db_proof.main_root`), and `YLo`/`YHi` bind through
/// the salted C2' oracle-3 commitment root (`epi_proof.y_root`) absorbed at X3 before X4/X5/X7.
#[derive(Clone, Debug)]
pub struct V6LayerDenWire {
    pub layer: u16,
    /// Folded DB layer proof (LogUp-GKR fraction tree + masked sum-check; zero clear finals).
    pub db_proof: DbLayerFoldedProof<C3>,
    /// Per-head masked E3 proofs (zero standalone `K_b`, zero prover flags, zero `a_wire`).
    pub head_proofs: Vec<ExpHeadMaskedProof<C3>>,
    /// X3 `y_root` + X4/X5 LogUp* + masked X7 `TabExp` epilogue proof (`YLo` + `YHi` bindings).
    pub epi_proof: ExpEpiV6Proof<C3>,
}

/// Verifier-derived upstream `av_mm` claim for 1 attention head: never prover-supplied.
/// The verifier computes `kappa_av = r_t_av * (1 - r_t_av)` and refuses `kappa_av == 0`.
#[derive(Clone, Debug)]
pub struct AvHeadClaim {
    pub r_out: Vec<C3>,
    pub a_wire: C3,
    pub r_t_av: C3,
}

impl AvHeadClaim {
    pub fn kappa_av(&self) -> C3 {
        self.r_t_av * (C3::one() - self.r_t_av)
    }
}

/// Pure-public verifier inputs for composed exact-`0xF6` Den + Part 10 + Part 6 + E3 verification.
/// Carries zero clear Secret data and zero unsalted Den digests.
pub struct LayerDenV6Input<'a> {
    pub layer: u32,
    pub shape: &'a DenShape,
    pub reg: DenRegistry,
    pub ex: &'a ExpLayer,
    pub map: &'a LayerMap,
    pub log_n: u32,
    pub out_frac: u32,
    pub expected_main_root: &'a [u8; 32],
    pub expected_y_root: &'a [u8; 32],
    pub av_claims: &'a [AvHeadClaim],
    pub wire: &'a V6LayerDenWire,
}

/// Staged `0xF6` Den/E3/epilogue bundle handed to [`V4Verifier::finish`] for merged port+Den/E3
/// copy-tie / read-count checks, X3 `y_root` lock, and `run_layer_lin` opening.
#[derive(Clone, Debug)]
pub struct StagedDenLayer {
    pub claims: Vec<CvLinClaim>,
    pub tie_items: Vec<TieItem>,
    pub y_root: [u8; 32],
}

/// Pure-public accepted output of [`verify_composed_layer_v6_hooked`].
#[derive(Clone, Debug)]
pub struct LayerDenV6Accepted {
    pub layer: u32,
    pub set: C2pLayerFunctionalSet<C3>,

    pub c2p_lin: Vec<CvLinClaim>,
    /// Slot `TieItem`s (`R-B` `Block32`, `R-S` `Scalar`/`SplitPad`) for merged `check_copy_tie`
    /// across port + Den/E3 + E5 score masks in [`V4Verifier::finish`].
    pub tie_items: Vec<TieItem>,
    /// Salted C2' oracle-3 (`Y`) root absorbed at X3, checked against `cs` in [`V4Verifier::finish`].
    pub y_root: [u8; 32],
    /// Per-head E5 masked score claims (`scores[h][b]`), bound via the caller's E5 hook.
    pub score_claims: Vec<Vec<EvalClaim<C3>>>,
    pub v_cap: u32,
}

struct StagedT39bLayer {
    claims: Vec<CvLinClaim>,
    tie_items: Vec<TieItem>,
    x3_root: Option<[u8; 32]>,
}

thread_local! {
    static STAGED_LAYER_LIN: RefCell<BTreeMap<u32, StagedDenLayer>> = const { RefCell::new(BTreeMap::new()) };
    static STAGED_OEND_LIN: RefCell<Vec<CvLinClaim>> = const { RefCell::new(Vec::new()) };
    static STAGED_T39B_LIN: RefCell<BTreeMap<u32, StagedT39bLayer>> = const { RefCell::new(BTreeMap::new()) };
}

/// A layer staged its T39b linear claims twice.
pub const NAME_T39B_LIN_TWICE: &str = "t39b layer linear claims staged twice";
/// A layer staged no T39b linear claim and has no Den bundle: no bundle to open.
pub const NAME_T39B_LIN_NO_DEN: &str = "t39b layer linear claims with no Den bundle";
/// The X3 root staged with a layer's T39b claims differs from its Den bundle's `y_root`.
pub const NAME_T39B_LIN_ROOT: &str = "t39b layer linear claims X3 root differs from the Den bundle";

/// The 1 C2' bundle of a layer that [`V4Verifier::finish`] opens: the Den bundle with the layer's
/// T39b claims merged in (`den`), or the T39b claims alone. A bundle with no Den part does not
/// mark the layer Den-opened, so [`bind_den`] still refuses it by [`NAME_DEN_MISSING_V6`].
#[derive(Clone, Debug)]
pub struct LayerBundle {
    pub claims: Vec<CvLinClaim>,
    pub tie_items: Vec<TieItem>,
    /// The X3 oracle-3 root that the layer's `Y` commitment must equal.
    pub y_root: Option<[u8; 32]>,
    pub den: bool,
}

/// Stage layer `l`'s T39b C2' claims, `TieItem`s and X3 root once; [`merge_t39b_layer_lin`] puts
/// them in the layer's 1 bundle in [`V4Verifier::finish`] (never a 2nd `push_layer_den_lin`).
pub fn stage_t39b_layer_lin(
    layer: u32,
    claims: Vec<CvLinClaim>,
    tie_items: Vec<TieItem>,
    x3_root: Option<[u8; 32]>,
) -> Result<(), Refused> {
    STAGED_T39B_LIN.with(|s| {
        let mut s = s.borrow_mut();
        if s.contains_key(&layer) {
            return Err(refused(V4Site::Statement, format!("{NAME_T39B_LIN_TWICE}: layer {layer}")));
        }
        s.insert(layer, StagedT39bLayer { claims, tie_items, x3_root });
        Ok(())
    })
}

/// Layer `l`'s 1 bundle: the Den bundle with the staged T39b claims merged in (an X3 root that
/// differs from the Den `y_root` is refused by [`NAME_T39B_LIN_ROOT`]), or the staged T39b claims
/// alone (an empty stage is refused by [`NAME_T39B_LIN_NO_DEN`], a zero X3 root by
/// [`NAME_T39B_LIN_ROOT`]). `None` when neither is staged.
pub(crate) fn merge_t39b_layer_lin(layer: u32, den: Option<StagedDenLayer>) -> Result<Option<LayerBundle>, Refused> {
    let t = STAGED_T39B_LIN.with(|s| s.borrow_mut().remove(&layer));
    match (den, t) {
        (None, None) => Ok(None),
        (Some(d), None) => Ok(Some(LayerBundle { claims: d.claims, tie_items: d.tie_items, y_root: Some(d.y_root), den: true })),
        (Some(mut d), Some(t)) => {
            if t.x3_root.is_some_and(|r| r != d.y_root) {
                return Err(refused(V4Site::Input, format!("{NAME_T39B_LIN_ROOT}: layer {layer}")));
            }
            d.claims.extend(t.claims);
            d.tie_items.extend(t.tie_items);
            Ok(Some(LayerBundle { claims: d.claims, tie_items: d.tie_items, y_root: Some(d.y_root), den: true }))
        }
        (None, Some(t)) => {
            if t.claims.is_empty() {
                return Err(refused(V4Site::Statement, format!("{NAME_T39B_LIN_NO_DEN}: layer {layer}")));
            }
            if t.x3_root == Some([0u8; 32]) {
                return Err(refused(V4Site::Input, format!("{NAME_T39B_LIN_ROOT}: zero X3 root layer {layer}")));
            }
            Ok(Some(LayerBundle { claims: t.claims, tie_items: t.tie_items, y_root: t.x3_root, den: false }))
        }
    }
}

/// Stage layer `l`'s verified Den/E3 C2' linear claims, `TieItem`s, and X3 `y_root` for the next
/// [`V4Verifier::finish`] call. Prefer [`V4Verifier::push_layer_den_lin`].
pub fn stage_layer_lin_claims(layer: u32, staged: StagedDenLayer) {
    STAGED_LAYER_LIN.with(|s| {
        s.borrow_mut().insert(layer, staged);
    });
}

/// Pop layer `l`'s thread-local staged Den/E3 bundle (used by [`V4Verifier::finish`]).
pub(crate) fn take_staged_layer_lin(layer: u32) -> Option<StagedDenLayer> {
    STAGED_LAYER_LIN.with(|s| s.borrow_mut().remove(&layer))
}

/// Take layer `l`'s staged T39b `O_l` claims and X3 root (the prover's replay takes the stage
/// it ran, so it never reaches a later verifier on the same thread). `None` when none is staged.
pub fn take_staged_t39b_layer_lin(layer: u32) -> Option<(Vec<CvLinClaim>, Option<[u8; 32]>)> {
    STAGED_T39B_LIN.with(|s| s.borrow_mut().remove(&layer)).map(|t| (t.claims, t.x3_root))
}

/// The layers with a staged, not yet taken T39b `O_l` list on this thread, and the count of staged
/// `O_end` claims (the replay's leftover check).
pub fn staged_leftover() -> (Vec<u32>, usize) {
    (STAGED_T39B_LIN.with(|s| s.borrow().keys().copied().collect()), STAGED_OEND_LIN.with(|s| s.borrow().len()))
}

/// Take every staged `O_end`-bound (`oracle = 5` or `6`) claim of this thread.
pub fn take_staged_oend_lin() -> Vec<CvLinClaim> {
    STAGED_OEND_LIN.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// Count and BLAKE3 digest (hex) of a layer's `O_l` list in T2 order (each claim's `u32` byte
/// length, then its T2 bytes); the prover and the verifier print the same line per layer.
pub fn ol_digest(lin: &[CvLinClaim]) -> (usize, String) {
    let mut h = blake3::Hasher::new();
    for c in crate::fasr_next::c2p_verify::verify::canonical_lin(lin) {
        let b = c.bytes();
        h.update(&(b.len() as u32).to_le_bytes());
        h.update(&b);
    }
    (lin.len(), h.finalize().to_hex().to_string())
}

/// The `[OEND_DIGEST]` line of the proof-end `Lambda` lin list ([`ol_digest`] form); the prover
/// prints it over its O_end list and the verifier over `lambda.lin`, so a split names its side.
pub fn oend_digest_line(side: &str, lin: &[CvLinClaim]) -> String {
    let (n, d) = ol_digest(lin);
    format!("[OEND_DIGEST] side={side} claims {n} blake3 {d}")
}

/// Clear any staged thread-local claims (for test isolation).
pub fn clear_staged_den_v6() {
    STAGED_LAYER_LIN.with(|s| s.borrow_mut().clear());
    STAGED_OEND_LIN.with(|s| s.borrow_mut().clear());
    STAGED_T39B_LIN.with(|s| s.borrow_mut().clear());
}

/// Stage an `O_end`-bound (`oracle = 5` or `6`) Den linear claim to be pushed into `v.lambda.lin`
/// by [`bind_den`].
pub fn stage_oend_den_lin_claim(claim: CvLinClaim) {
    STAGED_OEND_LIN.with(|s| s.borrow_mut().push(claim));
}

fn c3_to_cv_e(x: &C3) -> Result<crate::fasr_next::c2p_verify::gf::E, Refused> {
    let mut buf = [0u8; 24];
    x.write_le(&mut buf);
    crate::fasr_next::c2p_verify::gf::E::from_bytes(&buf)
        .ok_or_else(|| refused(V4Site::Statement, "0xF6 Den: non-canonical GF(p^3) limb"))
}

/// Merge identical `(oracle, offset, log_size, point)` keys inside a single [`LinClaim<C3>`]
/// (preserving exact linear-functional equivalence), sort canonically, verify layer form rules,
/// and convert to [`CvLinClaim`] with exact T2 encoding check.
pub fn to_cv_lin_claim(c: &LinClaim<C3>) -> Result<CvLinClaim, Refused> {
    let mut merged: BTreeMap<Vec<u8>, LinTerm<C3>> = BTreeMap::new();
    for t in &c.terms {
        let key = t.key();
        match merged.get_mut(&key) {
            Some(prev) => prev.coef += t.coef,
            None => {
                merged.insert(key, t.clone());
            }
        }
    }
    let terms: Vec<LinTerm<C3>> = merged
        .into_values()
        .filter(|t| !t.coef.is_zero())
        .collect();
    let canon = LinClaim { terms, value: c.value }.canonical();
    if msc::check_forms_in(msc::OpeningKind::Layer, std::slice::from_ref(&canon)).is_none() {
        return Err(refused(
            V4Site::Input,
            format!("{NAME_DEN_CLOSING_FAIL}: linear claim breaks layer form"),
        ));
    }
    let mut cv_terms = Vec::with_capacity(canon.terms.len());
    for t in &canon.terms {
        let point = t.point.iter().map(c3_to_cv_e).collect::<Result<Vec<_>, _>>()?;
        cv_terms.push(CvLinTerm {
            oracle: t.oracle,
            offset: t.offset,
            log_size: t.log_size,
            point,
            coef: c3_to_cv_e(&t.coef)?,
        });
    }
    let lc = CvLinClaim { terms: cv_terms, value: c3_to_cv_e(&canon.value)? };
    if lc.bytes() != canon.encode() {
        return Err(refused(V4Site::Input, "0xF6 Den: canonical linear encoding mismatch"));
    }
    Ok(lc)
}

/// The `R-S` scalar home indices (`q_lo`, `q_hi`, `q_sm`) for every E5 score mask in a layer.
pub fn e5_score_mask_qs(heads: usize, nb: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(heads * nb * 3);
    for h in 0..heads {
        for b in 0..nb {
            for k in [0usize, 1, 5] {
                if let Some(q) = e3_atom_home_q_checked(heads, nb, h, b, k) {
                    out.push(q as u64);
                }
            }
        }
    }
    out
}

/// MC-8 / ZM-7 slot read-count check across all claims in a layer's [`C2pLayerFunctionalSet`],
/// returning the canonical `TieItem` list (`Block32` for every `R-B` frame, `SplitPad` for D29
/// exp-split pads, `Scalar` for all other `R-S` groups including E5 score masks `q_lo/q_hi/q_sm`)
/// so [`V4Verifier::finish`] can run `msc::check_copy_tie` over the MERGED port + Den/E3 list:
/// - Every `R-B` round-mask cell and 32-cell frame in `layer_slot(log_n)` is read at most once.
/// - Every `R-S` scalar group in `layer_slot(log_n)` is read at most once, EXCEPT D29 exp-split
///   pad groups (`pad_qs`), which by D29 design are shared across exactly 2 blocks (`b` and `d`)
///   and therefore allowed 2 reads.
pub fn check_v6_layer_read_counts(
    log_n: u32,
    set: &C2pLayerFunctionalSet<C3>,
    pad_qs: &std::collections::BTreeSet<u64>,
) -> Result<Vec<TieItem>, Refused> {
    check_v6_layer_read_counts_with_extra(log_n, set, &[], pad_qs)
}

/// Generalized MC-8 / ZM-7 read-count check over `set` plus extra consumer closings (such as
/// scores-matmul E5 score-mask consumer closings in `T38-10` and folded Den requant pad
/// consumer closings in `T38-4`). Every `q` in `pad_qs` MUST be read **exact 2 times**
/// (`TieKind::SplitPad`); every other `R-S` scalar MUST be read **exact 1 time** (`TieKind::Scalar`).
pub fn check_v6_layer_read_counts_with_extra(
    log_n: u32,
    set: &C2pLayerFunctionalSet<C3>,
    extra_claims: &[LinClaim<C3>],
    pad_qs: &std::collections::BTreeSet<u64>,
) -> Result<Vec<TieItem>, Refused> {
    let base = slot_base_checked(log_n)
        .ok_or_else(|| refused(V4Site::Statement, format!("{NAME_DEN_READ_COUNT}: log_n {log_n}")))?;
    let slot = msc::layer_slot(log_n)
        .ok_or_else(|| refused(V4Site::Statement, format!("{NAME_DEN_READ_COUNT}: log_n {log_n}")))?;
    let rb_lo = base + R_B_START;
    let rb_hi = rb_lo + R_B_CELLS;
    let rs_lo = base + R_S_START;
    let rs_hi = rs_lo + R_S_CELLS;

    let mut rb_reads: BTreeMap<u64, usize> = BTreeMap::new();
    let mut rb_frames: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    let mut rs_reads: BTreeMap<u64, usize> = BTreeMap::new();

    let all_claims: Vec<&LinClaim<C3>> = std::iter::once(&set.sigma_db)
        .chain(set.e3_closings.iter())
        .chain(set.atom_closings.iter())
        .chain(extra_claims.iter())
        .collect();

    for cl in &all_claims {
        let mut claim_frames = std::collections::BTreeSet::new();
        for t in &cl.terms {
            if t.oracle != ORACLE_LAYER_MAIN_ID {
                continue;
            }
            let hi = t.offset.saturating_add(1u64.checked_shl(t.log_size).unwrap_or(u64::MAX));
            if hi <= slot.0 || t.offset >= slot.1 {
                continue;
            }
            if t.offset >= rb_lo && hi <= rb_hi {
                let c = rb_reads.entry(t.offset).or_insert(0);
                *c += 1;
                if *c > 1 {
                    return Err(refused(
                        V4Site::Input,
                        format!("{NAME_DEN_READ_COUNT}: R-B cell {} read {} times (> 1)", t.offset, *c),
                    ));
                }
                let frame = (t.offset - rb_lo) / ROUND_FRAME;
                let f_end = rb_lo + (frame + 1) * ROUND_FRAME;
                if hi > f_end {
                    return Err(refused(
                        V4Site::Input,
                        format!("{NAME_DEN_READ_COUNT}: R-B term crosses 32-cell frame at {}", t.offset),
                    ));
                }
                claim_frames.insert(frame);
            } else if t.offset >= rs_lo && hi <= rs_hi {
                if (t.offset - rs_lo) % 4 != 0 || t.log_size != 2 {
                    return Err(refused(
                        V4Site::Input,
                        format!("{NAME_DEN_READ_COUNT}: misaligned R-S term at {}", t.offset),
                    ));
                }
                let q = (t.offset - rs_lo) / 4;
                let max_reads = if pad_qs.contains(&q) { 2 } else { 1 };
                let c = rs_reads.entry(q).or_insert(0);
                *c += 1;
                if *c > max_reads {
                    return Err(refused(
                        V4Site::Input,
                        format!(
                            "{NAME_DEN_READ_COUNT}: R-S group q={q} read {} times (> {max_reads})",
                            *c
                        ),
                    ));
                }
            } else {
                return Err(refused(
                    V4Site::Input,
                    format!("{NAME_DEN_READ_COUNT}: slot term outside R-B/R-S at {}", t.offset),
                ));
            }
        }
        for f in claim_frames {
            if !rb_frames.insert(f) {
                return Err(refused(
                    V4Site::Input,
                    format!("{NAME_DEN_READ_COUNT}: R-B frame {f} read by > 1 claim"),
                ));
            }
        }
    }

    let mut tie_items = Vec::with_capacity(rb_frames.len() + rs_reads.len());
    for f in rb_frames {
        tie_items.push(TieItem { cell: R_B_START + f * ROUND_FRAME, kind: TieKind::Block32 });
    }
    for (&q, &cnt) in &rs_reads {
        let want = if pad_qs.contains(&q) { 2 } else { 1 };
        if cnt != want {
            return Err(refused(
                V4Site::Input,
                format!("{NAME_DEN_READ_COUNT}: R-S group q={q} read {cnt} times (want {want})"),
            ));
        }
        let kind = if pad_qs.contains(&q) { TieKind::SplitPad } else { TieKind::Scalar };
        tie_items.push(TieItem { cell: R_S_START + 4 * q, kind });
    }
    Ok(tie_items)
}

/// Composed exact-`0xF6` Den + Part 10 + Part 6 + masked E3 + exp epilogue verifier on the
/// **REAL layer transcript** `&mut F` (zero side transcript, zero unsalted Den digests; residual
/// clear `StackProof` values of the 3 Den range trees in `verify_db_prologue_v6_real` are pinned
/// as site `S4` in `tests/f6_v6_live_t39_tests.rs`).
///
/// Order on `ch`:
/// 1. Screen exact `0xF6`, `layer`, salted `expected_main_root` & `expected_y_root`, `ex.d.is_empty()`,
///    `1 <= ex.max_d <= 2^32`, `V`-cap at `2^32`, and verifier-derived `av_claims` (`kappa_av != 0`).
/// 2. DB prologue (`verify_db_prologue_v6_real`: LogUp-GKR Den range trees `D in [1, 2^32]`).
/// 3. For each head `h`: Phase B masked E3 (`verify_exp_head_v6_phase_b_hooked`), invoking `after`
///    on every block so every E5 masked score claim is bound on `ch`.
/// 4. DB closing (`verify_db_closing_v6_real` -> folded `SIGMA'_DB` on real `oracle = 1`).
/// 5. For each head `h`: bind Phase B to verified DB claims (`bind_exp_head_v6_to_db` -> folded
///    `SIGMA'_E3,b` with `K_b` and Bug C-3 `m_av` at `q = 6 + 12 * h` + committed `ExpBlock`/`Smax`).
/// 6. Exp epilogue (`verify_v6_exp_epilogue` standalone, or `verify_v6_exp_epilogue_tail` under
///    unified `R-ORDER` taking `(beta_lo, beta_hi, gamma_ls, x3_root)` from `LayerV::finish` with
///    zero duplicate `LS_BATCH`/`LS_ROOT`/`LS_GAMMA` draws).
/// 7. Merge into `C2pLayerFunctionalSet`, check PT-42 + real per-slot H-7 budget + MC-8/ZM-7 read
///    counts & `TieItem`s, and canonicalize EVERY closing claim into `Vec<CvLinClaim>` for
///    `V4Verifier::finish`.
pub fn verify_composed_layer_v6_hooked<F, H>(
    stmt: u8,
    inp: &LayerDenV6Input<'_>,
    ch: &mut F,
    after: H,
) -> Result<LayerDenV6Accepted, Refused>
where
    F: FsChain,
    H: FnMut(usize, usize, &EvalClaim<C3>, &[(u32, C3)], &mut dyn FsChain) -> Option<()>,
{
    verify_composed_layer_v6_hooked_with_epi(stmt, inp, None, ch, after)
}

/// B1 unified `R-ORDER` check: verify `den.epi_proof.y_root == pr.exp.epi.y_lo_root == pr.exp.epi.y_hi_root` and non-zero.
pub fn check_den_y_root_matches_layer_proof(
    den_y_root: [u8; 32],
    pr_y_lo_root: [u8; 32],
    pr_y_hi_root: [u8; 32],
) -> Result<(), Refused> {
    if crate::fasr_next::exp::exp_epi_x3_root_off() {
        return Ok(());
    }
    if den_y_root == [0u8; 32]
        || pr_y_lo_root == [0u8; 32]
        || den_y_root != pr_y_lo_root
        || pr_y_lo_root != pr_y_hi_root
    {
        return Err(refused(V4Site::Input, NAME_EXP_Y_ROOT_MISMATCH));
    }
    Ok(())
}

/// Composed exact-`0xF6` Den + Part 10 + Part 6 + masked E3 + exp epilogue verifier supporting
/// BOTH standalone `verify_v6_exp_epilogue` (`unified_epi == None`) and unified `R-ORDER` tail
/// (`unified_epi == Some(u)`, zero duplicate `LS_BATCH`/`LS_ROOT`/`LS_GAMMA` draws, enforcing
/// `wire.epi_proof.y_root == u.x3_root`).
pub fn verify_composed_layer_v6_hooked_with_epi<F, H>(
    stmt: u8,
    inp: &LayerDenV6Input<'_>,
    unified_epi: Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, C3>>,
    ch: &mut F,
    mut after: H,
) -> Result<LayerDenV6Accepted, Refused>
where
    F: FsChain,
    H: FnMut(usize, usize, &EvalClaim<C3>, &[(u32, C3)], &mut dyn FsChain) -> Option<()>,
{
    if !is_v6zk(stmt) {
        return Err(refused(V4Site::Statement, "verify_composed_layer_v6_hooked requires exact 0xF6"));
    }
    if inp.layer >= MAX_LAYERS_V6 || u32::from(inp.wire.layer) != inp.layer {
        return Err(refused(V4Site::Statement, format!("layer {} invalid at 0xF6", inp.layer)));
    }
    if *inp.expected_main_root == [0u8; 32] || inp.wire.db_proof.main_root != *inp.expected_main_root {
        return Err(refused(V4Site::Input, "0xF6 Den main_root mismatch against committed oracle 1"));
    }
    if !crate::fasr_next::exp::exp_epi_x3_root_off()
        && (*inp.expected_y_root == [0u8; 32] || inp.wire.epi_proof.y_root != *inp.expected_y_root)
    {
        return Err(refused(V4Site::Input, NAME_EXP_Y_ROOT_MISMATCH));
    }
    let heads = inp.shape.heads;
    if heads == 0
        || inp.av_claims.len() != heads
        || inp.wire.head_proofs.len() != heads
        || !inp.ex.d.is_empty()
    {
        return Err(refused(V4Site::Statement, "0xF6 Den head count or clear ex.d invalid"));
    }
    if inp.ex.max_d == 0 || inp.ex.max_d > MAX_D_CAP {
        return Err(refused(V4Site::Statement, format!("{NAME_DEN_VCAP_FAIL}: max_d={}", inp.ex.max_d)));
    }
    let v_cap = v_cap_code_at(stmt, MAX_D_CAP, inp.out_frac, REQ_QB)
        .ok_or_else(|| refused(V4Site::Statement, NAME_DEN_VCAP_FAIL))?;

    let nb = inp.ex.blocks().len();
    let pads_per_head = nb.checked_sub(1).ok_or_else(|| refused(V4Site::Statement, "0 blocks"))?;
    let layer_pads = LayerPads::live_v6(inp.layer, heads, pads_per_head);

    // 1. DB prologue on the real layer transcript.
    let db_pro = verify_db_prologue_v6_real(
        stmt,
        inp.shape,
        &inp.wire.db_proof,
        inp.expected_main_root,
        ch,
    )
    .map_err(|r| refused(V4Site::Input, format!("0xF6 DB prologue refused: {r:?}")))?;

    // 2. Per-head Phase B masked E3 on the SAME real layer transcript (invoking E5 hook per block).
    let mut phase_bs = Vec::with_capacity(heads);
    let mut all_epi_atoms = Vec::with_capacity(heads * nb);
    let mut all_e3_thetas = Vec::with_capacity(heads * nb);
    let mut score_claims = Vec::with_capacity(heads);
    for h in 0..heads {
        let av = &inp.av_claims[h];
        let kappa_av = av.kappa_av();
        if kappa_av.is_zero() {
            return Err(refused(V4Site::Input, format!("0xF6 head {h}: kappa_av == 0")));
        }
        let mut head_hook = |b: usize, sc: &EvalClaim<C3>, masks: &[(u32, C3)], c: &mut dyn FsChain| {
            after(h, b, sc, masks, c)
        };
        let pb = verify_exp_head_v6_phase_b_hooked(
            stmt,
            inp.ex,
            heads,
            inp.map,
            inp.log_n,
            h,
            &av.r_out,
            av.a_wire,
            &inp.wire.head_proofs[h],
            ch,
            &mut head_hook,
        )
        .map_err(|r| refused(V4Site::Input, format!("0xF6 E3 head {h} refused: {r:?}")))?;
        all_epi_atoms.extend(pb.epi_atoms.iter().cloned());
        all_e3_thetas.extend(pb.thetas.iter().cloned());
        score_claims.push(pb.scores.clone());
        phase_bs.push(pb);
    }

    // 3. DB closing on the SAME real layer transcript -> SIGMA'_DB on real oracle 1.
    let db_out = verify_db_closing_v6_real(
        inp.shape,
        inp.reg,
        &inp.wire.db_proof,
        db_pro,
        &all_e3_thetas,
        ch,
    )
    .map_err(|r| refused(V4Site::Input, format!("0xF6 DB closing refused: {r:?}")))?;
    #[cfg(any(test, feature = "test-support"))]
    super::cc80_obs::record_layer_den_layout(
        inp.layer,
        inp.reg.base as u64,
        inp.reg.pad_offset(inp.shape, 0) as u64,
        inp.reg.pad_end(inp.shape) as u64,
        inp.reg.mask_offset(inp.shape, 0) as u64,
        inp.reg.mask_end(inp.shape) as u64,
    );

    // 4. Bind every head's Phase B to the verified DB claim list -> SIGMA'_E3,b + committed atoms.
    let mut all_e3 = Vec::with_capacity(heads * nb);
    let mut all_atoms = Vec::with_capacity(heads * nb * 4 + 2);
    for (h, pb) in phase_bs.into_iter().enumerate() {
        let kappa_av = inp.av_claims[h].kappa_av();
        let out = bind_exp_head_v6_to_db(
            stmt,
            inp.layer,
            inp.log_n,
            inp.reg,
            inp.ex,
            inp.shape,
            &layer_pads,
            kappa_av,
            &inp.wire.head_proofs[h],
            pb,
            &db_out.claims,
        )
        .map_err(|r| refused(V4Site::Input, format!("0xF6 E3/DB bind head {h} refused: {r:?}")))?;
        all_e3.extend(out.e3_closings);
        all_atoms.extend(out.atom_closings);
    }

    // 5. X2 -> X3 (y_root) -> X4/X5 LogUp* -> X7 exp epilogue on the SAME real layer transcript.
    //    Under unified R-ORDER (`Some(u)`), reuse (beta_lo, beta_hi, gamma_ls, x3_root) drawn by
    //    `LayerV::finish` with zero duplicate LS_BATCH / LS_ROOT / LS_GAMMA draws.
    let epi_claims = match unified_epi {
        Some(u) => {
            check_den_y_root_matches_layer_proof(inp.wire.epi_proof.y_root, u.x3_root, u.x3_root)?;
            crate::fasr_next::exp::verify_v6_exp_epilogue_tail(
                inp.ex,
                heads,
                inp.map,
                inp.log_n,
                inp.expected_y_root,
                &all_epi_atoms,
                &inp.wire.epi_proof,
                u,
                ch,
            )
        }
        None => verify_v6_exp_epilogue(
            inp.ex,
            heads,
            inp.map,
            inp.log_n,
            inp.expected_y_root,
            &all_epi_atoms,
            &inp.wire.epi_proof,
            ch,
        ),
    }
    .map_err(|r| refused(V4Site::Input, format!("0xF6 exp epilogue refused: {} ({r:?})", r.name())))?;
    all_atoms.extend(epi_claims);

    // 6. Merge into 1 C2' layer functional set (PT-42 + H-7 budget + MC-8/ZM-7 read counts + TieItems).
    let set = merge_layer_c2p_functional_set(inp.layer, &db_out, all_e3, all_atoms);

    let mut pad_qs = std::collections::BTreeSet::new();
    for h in 0..heads {
        debug_assert_eq!(layer_pads.heads[h].m_av.q, av_mm_home_q(h));
        for p in &layer_pads.heads[h].pads {
            pad_qs.insert(u64::from(p.q));
        }
    }
    if let Some(c_qs) = exp_ls_shared_c_qs(inp.ex, heads) {
        pad_qs.insert(c_qs[0]);
        pad_qs.insert(c_qs[1]);
    }
    let tie_items = check_v6_layer_read_counts(inp.log_n, &set, &pad_qs)?;

    // 7. Convert EVERY closing claim into real C2' CvLinClaim (oracle 1 / oracle 3).
    let mut c2p_lin = Vec::with_capacity(set.lin_claim_count());
    c2p_lin.push(to_cv_lin_claim(&set.sigma_db)?);
    for c in &set.e3_closings {
        c2p_lin.push(to_cv_lin_claim(c)?);
    }
    for c in &set.atom_closings {
        c2p_lin.push(to_cv_lin_claim(c)?);
    }
    let c2p_lin = crate::fasr_next::c2p_verify::verify::canonical_lin(&c2p_lin);

    Ok(LayerDenV6Accepted {
        layer: inp.layer,
        set,
        c2p_lin,
        tie_items,
        y_root: inp.wire.epi_proof.y_root,
        score_claims,
        v_cap,
    })
}

/// Verify composed exact-`0xF6` Den + Part 10 + Part 6 + E3 on the real layer transcript AND
/// push ALL derived C2' linear claims, `TieItem`s, and X3 `y_root` directly onto `v`
/// ([`V4Verifier::push_layer_den_lin`]) so [`V4Verifier::finish`] opens EVERY term via `run_layer_lin`.
pub fn verify_composed_layer_v6_and_stage<F, H>(
    v: &mut V4Verifier,
    inp: &LayerDenV6Input<'_>,
    ch: &mut F,
    after: H,
) -> Result<LayerDenV6Accepted, Refused>
where
    F: FsChain,
    H: FnMut(usize, usize, &EvalClaim<C3>, &[(u32, C3)], &mut dyn FsChain) -> Option<()>,
{
    check_v6_stmt_n_g(v.st.sv.stmt_version, v.st.sv.n_g.unwrap_or(1))?;
    let acc = verify_composed_layer_v6_hooked(v.st.sv.stmt_version, inp, ch, after)?;
    v.push_layer_den_lin(inp.layer, acc.c2p_lin.clone(), acc.tie_items.clone(), acc.y_root)?;
    Ok(acc)
}

/// B5 (`R-E5`, W5 M-L8) refusal when an E3 atom closing `L1_k` (`k in {0, 1, 5}`) is missing,
/// duplicated, has != 2 terms, carries a 2nd mask term, or has `kappa_k == 0`.
pub const NAME_E5_BASIS: &str = "0xF6 E5 basis change refused: malformed E3 atom closing L1_k";

/// B5 (`R-E5`, W5 M-L8) refusal when a basis-changed scores-matmul closing `L2'` carries no own
/// mask term in the layer mask slot after eliminating `q_lo`, `q_hi`, `q_sm`.
pub const NAME_E5_UNMASKED: &str = "0xF6 E5 consumer closing L2' has no own layer mask term";

/// T38-10 / B5 (`R-E5`): scores-matmul E5 consumer closing specification for 1 `(head, block)`
/// carrying linear weights `(coef_lo, coef_hi, coef_sm)` on the 3 E5 score masks
/// (`q_lo`, `q_hi`, `q_sm`), plus `extra_terms` (MUST carry `>= 1` own mask term in the layer
/// mask slot outside `{q_lo, q_hi, q_sm}` so `L2'` stays masked after eliminating `L1_k`) and
/// original target value `target_val`.
#[derive(Clone, Debug)]
pub struct E5ScoreConsumerSpec {
    pub head: usize,
    pub block: usize,
    pub coef_lo: C3,
    pub coef_hi: C3,
    pub coef_sm: C3,
    pub extra_terms: Vec<LinTerm<C3>>,
    pub target_val: C3,
}

/// B5 (`R-E5`, W5 M-L8): strict 1-reader basis change `L2' = L2 - sum_{k in {0, 1, 5}} (coef_k / kappa_k) * L1_k`
/// eliminating E5 score masks (`q_lo`, `q_hi`, `q_sm`) from the scores-matmul consumer claim using
/// the exact 2-term E3 atom closings `L1_k` (`atom_closings`).
///
/// Refuses:
/// - [`NAME_E5_BASIS`] if any `L1_k` (`k in {0, 1, 5}`) is absent, duplicated, does not have exact
///   2 terms (1 non-slot data term + 1 R-S mask term at `q_k`), or has `kappa_k == 0`;
/// - [`NAME_E5_UNMASKED`] if `L2'` carries no own non-zero mask term in the layer mask slot outside
///   `{q_lo, q_hi, q_sm}`.
///
/// Leaves every E5 score mask `q_lo`, `q_hi`, `q_sm` with exact read count `1` (strictly `L1_k`).
pub fn build_e5_score_consumer_claims(
    log_n: u32,
    heads: usize,
    nb: usize,
    atom_closings: &[LinClaim<C3>],
    specs: &[E5ScoreConsumerSpec],
) -> Result<Vec<LinClaim<C3>>, Refused> {
    use ark_ff::Field;
    use crate::skel::mask_slot::{R_B_CELLS, R_B_START, R_S_CELLS};
    let slot_base = slot_base_checked(log_n)
        .ok_or_else(|| refused(V4Site::Input, "0xF6 E5 consumer log_n invalid"))?;
    let rb_lo = slot_base.checked_add(R_B_START)
        .ok_or_else(|| refused(V4Site::Input, "0xF6 E5 consumer rb_lo overflow"))?;
    let rb_hi = rb_lo.checked_add(R_B_CELLS)
        .ok_or_else(|| refused(V4Site::Input, "0xF6 E5 consumer rb_hi overflow"))?;
    let rs_lo = slot_base.checked_add(R_S_START)
        .ok_or_else(|| refused(V4Site::Input, "0xF6 E5 consumer rs_lo overflow"))?;
    let rs_hi = rs_lo.checked_add(R_S_CELLS)
        .ok_or_else(|| refused(V4Site::Input, "0xF6 E5 consumer rs_hi overflow"))?;
    let is_mask_region = |t: &LinTerm<C3>| -> bool {
        t.oracle == ORACLE_LAYER_MAIN_ID
            && ((t.offset >= rs_lo && t.offset < rs_hi) || (t.offset >= rb_lo && t.offset < rb_hi))
    };
    let mut out = Vec::with_capacity(specs.len());
    for sp in specs {
        if sp.head >= heads || sp.block >= nb {
            return Err(refused(
                V4Site::Input,
                format!("0xF6 E5 consumer out of range: head={} block={}", sp.head, sp.block),
            ));
        }
        let mut terms = sp.extra_terms.clone();
        let mut val = sp.target_val;
        let mut e5_offs = [0u64; 3];
        for (slot_i, (k, coef_k)) in [(0usize, sp.coef_lo), (1usize, sp.coef_hi), (5usize, sp.coef_sm)]
            .into_iter()
            .enumerate()
        {
            let q = e3_atom_home_q_checked(heads, nb, sp.head, sp.block, k)
                .ok_or_else(|| refused(V4Site::Input, "0xF6 E5 consumer q out of range"))?;
            let want_off = rs_lo
                .checked_add(4 * u64::from(q))
                .ok_or_else(|| refused(V4Site::Input, "0xF6 E5 consumer offset overflow"))?;
            e5_offs[slot_i] = want_off;

            // Locate the unique 2-term E3 atom closing L1_k carrying mask group q_k.
            let mut found: Option<&LinClaim<C3>> = None;
            for c in atom_closings {
                let hits_q = c.terms.iter().any(|t| {
                    t.oracle == ORACLE_LAYER_MAIN_ID && t.offset == want_off && t.log_size == 2
                });
                if hits_q {
                    if found.is_some() {
                        return Err(refused(V4Site::Input, NAME_E5_BASIS));
                    }
                    found = Some(c);
                }
            }
            let Some(l1) = found else {
                return Err(refused(V4Site::Input, NAME_E5_BASIS));
            };
            if l1.terms.len() != 2 {
                return Err(refused(V4Site::Input, NAME_E5_BASIS));
            }
            let mut mask_term: Option<&LinTerm<C3>> = None;
            let mut data_term: Option<&LinTerm<C3>> = None;
            for t in &l1.terms {
                if is_mask_region(t) {
                    if mask_term.is_some() || t.offset != want_off || t.log_size != 2 {
                        return Err(refused(V4Site::Input, NAME_E5_BASIS));
                    }
                    mask_term = Some(t);
                } else {
                    if data_term.is_some() {
                        return Err(refused(V4Site::Input, NAME_E5_BASIS));
                    }
                    data_term = Some(t);
                }
            }
            let (Some(mt), Some(dt)) = (mask_term, data_term) else {
                return Err(refused(V4Site::Input, NAME_E5_BASIS));
            };
            let Some(inv_kap) = mt.coef.inverse() else {
                return Err(refused(V4Site::Input, NAME_E5_BASIS));
            };
            if !coef_k.is_zero() {
                let ratio = coef_k * inv_kap;
                let mut sub = dt.clone();
                sub.coef = -(ratio * dt.coef);
                terms.push(sub);
                val -= ratio * l1.value;
            }
        }
        // Verify L2' still carries >= 1 own non-zero mask term in the layer mask slot (R-B/R-S) outside {q_lo, q_hi, q_sm}.
        let has_own_mask = terms.iter().any(|t| {
            is_mask_region(t)
                && !t.coef.is_zero()
                && !e5_offs.contains(&t.offset)
        });
        if !has_own_mask {
            return Err(refused(V4Site::Input, NAME_E5_UNMASKED));
        }
        out.push(LinClaim { terms, value: val });
    }
    Ok(out)
}

/// Exact 0xF6 E5: refused when a layer's E5 closings are not 1 per `(head, block)`, `H x nb` in all.
pub const NAME_E5_COUNT: &str = "0xF6 E5 consumer closings are not 1 per head and block";

fn ext_to_c3(x: crate::goldilocks::Ext) -> Result<C3, Refused> {
    <C3 as ChallengeField>::from_coords(&<crate::goldilocks::Ext as ChallengeField>::coords(&x))
        .ok_or_else(|| refused(V4Site::Statement, "0xF6 E5: port value is not GF(p^3)"))
}

/// The E5 consumer specs of layer `l`, from the verifier's own scores_mm closings and notes
/// (`masked_port::closing_claims_e5`): `L2` terms and value, the 3 score mask weights.
pub fn e5_consumers_of_layer(l: u32, log_n: u32, heads: usize, nb: usize) -> Result<Vec<E5ScoreConsumerSpec>, Refused> {
    use crate::resident::reduce::masked_port as mp;
    let cl = mp::layer_closings(l);
    let e5 = if cl.is_empty() {
        Vec::new()
    } else {
        mp::closing_claims_e5(log_n, &cl).map_err(|w| refused(V4Site::Input, w))?
    };
    let want = heads.checked_mul(nb).unwrap_or(usize::MAX);
    if e5.len() != want {
        return Err(refused(V4Site::Input, format!("{NAME_E5_COUNT}: layer {l} has {}, want {want}", e5.len())));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::with_capacity(e5.len());
    for c in &e5 {
        if c.layer != l || c.head >= heads || c.block >= nb || !seen.insert((c.head, c.block)) {
            return Err(refused(V4Site::Input, format!("{NAME_E5_COUNT}: layer {l} head {} block {}", c.head, c.block)));
        }
        for (i, k) in [0usize, 1, 5].into_iter().enumerate() {
            if e3_atom_home_q_checked(heads, nb, c.head, c.block, k) != Some(c.qs[i]) {
                return Err(refused(V4Site::Input, NAME_E5_BASIS));
            }
        }
        let mut extra_terms = Vec::with_capacity(c.claim.terms.len());
        for t in &c.claim.terms {
            let point = t.point.iter().map(|&x| ext_to_c3(x)).collect::<Result<Vec<_>, _>>()?;
            extra_terms.push(LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: ext_to_c3(t.coef)? });
        }
        out.push(E5ScoreConsumerSpec {
            head: c.head,
            block: c.block,
            coef_lo: ext_to_c3(c.coefs[0])?,
            coef_hi: ext_to_c3(c.coefs[1])?,
            coef_sm: ext_to_c3(c.coefs[2])?,
            extra_terms,
            target_val: ext_to_c3(c.claim.value)?,
        });
    }
    Ok(out)
}

/// T38-4: specification for folding a head's Den requant pad `(u_pad, c_pad)` into the
/// live requant consumer closing on `ORACLE_LAYER_MAIN`.
#[derive(Clone, Debug)]
pub struct DenReqPadConsumerSpec {
    pub head: usize,
    pub coef_u: C3,
    pub coef_c: C3,
    pub extra_terms: Vec<LinTerm<C3>>,
    pub target_val: C3,
}

/// T38-4: fold Den requant pads (`shape.req_claim_index(h, 0/1)`) at `reg.pad_offset(shape, 0..3)`
/// into the requant consumer closing claims on `ORACLE_LAYER_MAIN`.
pub fn fold_den_req_pads_into_consumers(
    shape: &DenShape,
    reg: DenRegistry,
    specs: &[DenReqPadConsumerSpec],
) -> Result<Vec<LinClaim<C3>>, Refused> {
    let mut out = Vec::with_capacity(specs.len());
    for sp in specs {
        let idx_u = shape
            .req_claim_index(sp.head, 0)
            .ok_or_else(|| refused(V4Site::Input, format!("0xF6 Den req pad u head {}", sp.head)))?;
        let idx_c = shape
            .req_claim_index(sp.head, 1)
            .ok_or_else(|| refused(V4Site::Input, format!("0xF6 Den req pad c head {}", sp.head)))?;
        let mut terms = sp.extra_terms.clone();
        if !sp.coef_u.is_zero() {
            let pad_u = crate::den_stack::pad_cell_terms_oracle1(shape, reg, idx_u, sp.coef_u)
                .ok_or_else(|| refused(V4Site::Input, "0xF6 Den req pad u terms failed"))?;
            terms.extend(pad_u);
        }
        if !sp.coef_c.is_zero() {
            let pad_c = crate::den_stack::pad_cell_terms_oracle1(shape, reg, idx_c, sp.coef_c)
                .ok_or_else(|| refused(V4Site::Input, "0xF6 Den req pad c terms failed"))?;
            terms.extend(pad_c);
        }
        out.push(LinClaim { terms, value: sp.target_val });
    }
    Ok(out)
}

/// T38-5 / W5 M-L7: H-7 per-layer functional count, per-slot H-7 budgets, and `O_end` `want.2` summary at exact `0xF6`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V6H7Summary {
    pub layer_claims: usize,
    pub want2_delta: usize,
    pub clear_parts: usize,
}

/// W5 M-L7: build the real per-slot H-7 descriptors (`k * (m_s + n_s * sum d_i) < 2^n_s`) for
/// every `0xF6` Den / E3 / W6 / layer-mask slot on 1 layer.
pub fn v6_layer_slot_budgets(
    shape: &DenShape,
    ex: &ExpLayer,
    layer_claims: usize,
) -> Vec<crate::resident::reduce::masked_port::V6SlotH7> {
    use crate::resident::reduce::masked_port::V6SlotH7;
    let k = 3usize; // GF(p^3)
    let log_h = shape.heads.next_power_of_two().trailing_zeros() as usize;
    let nb = ex.blocks().len();
    let n_den = shape.n_den();
    let mut slots = Vec::with_capacity(11 + nb);
    // DenSlots: 7 independent 2^n_den column slots in C2P_MAIN (DB sum-check rounds are masked; sum_deg = 0):
    // inv_d (1 DB closing), c_0..c_2 (1 DB closing + 1 range FT leaf each), a_0..a_2 (1 range FT leaf each).
    slots.push(V6SlotH7 { slot_id: "den_inv_d", k, n_s: n_den, m_s: 1, sum_deg: 0 });
    slots.push(V6SlotH7 { slot_id: "den_c0", k, n_s: n_den, m_s: 2, sum_deg: 0 });
    slots.push(V6SlotH7 { slot_id: "den_c1", k, n_s: n_den, m_s: 2, sum_deg: 0 });
    slots.push(V6SlotH7 { slot_id: "den_c2", k, n_s: n_den, m_s: 2, sum_deg: 0 });
    slots.push(V6SlotH7 { slot_id: "den_a0", k, n_s: n_den, m_s: 1, sum_deg: 0 });
    slots.push(V6SlotH7 { slot_id: "den_a1", k, n_s: n_den, m_s: 1, sum_deg: 0 });
    slots.push(V6SlotH7 { slot_id: "den_a2", k, n_s: n_den, m_s: 1, sum_deg: 0 });
    // Smax: per-head Smax[h] slot (log_s + log_h vars), nb masked E3 openings per head.
    slots.push(V6SlotH7 {
        slot_id: "exp_smax",
        k,
        n_s: (ex.log_s + log_h).max(1),
        m_s: shape.heads * nb,
        sum_deg: 0,
    });
    // YLo / YHi on oracle 3: masked TabExp + W6 closing on YLo, YHi[0] + W6 closing on YHi.
    slots.push(V6SlotH7 { slot_id: "exp_ylo", k, n_s: ex.lb as usize, m_s: 2, sum_deg: 0 });
    slots.push(V6SlotH7 { slot_id: "exp_yhi", k, n_s: ex.hb as usize, m_s: 2, sum_deg: 0 });
    // Layer mask slot (2^20 cells): total layer linear closings.
    slots.push(V6SlotH7 { slot_id: "layer_mask_slot", k, n_s: 20, m_s: layer_claims, sum_deg: 0 });
    // Per-(head, block) ExpBlock column slot (each head owns its own slot): E3 + W6 closings.
    for (nr, nc, _) in ex.blocks() {
        let n_b = (nr + nc).max(1);
        slots.push(V6SlotH7 { slot_id: "exp_block", k, n_s: n_b, m_s: 2, sum_deg: 0 });
    }
    slots
}

/// T38-5 / W5 M-L7: compute and enforce per-slot H-7 `k * (m_s + n_s * sum d_i) < 2^n_s`,
/// functional-count ceiling, `want.2` delta from `OEND_C1B_UNIFIED`, and `0` clear parts at exact `0xF6`.
pub fn v6_layer_h7_functional_summary(
    stmt: u8,
    set: &C2pLayerFunctionalSet<C3>,
    extra_consumer_claims: usize,
) -> Result<V6H7Summary, &'static str> {
    use crate::resident::reduce::masked_port;
    let layer_claims = set.lin_claim_count().saturating_add(extra_consumer_claims);
    let want2_delta = masked_port::v6_oend_want2_delta(stmt);
    let clear_parts = masked_port::v6_clear_parts_count(stmt);
    masked_port::check_v6_layer_h7_and_want2(stmt, layer_claims, want2_delta)?;
    let mask_slot = [masked_port::V6SlotH7 {
        slot_id: "layer_mask_slot",
        k: 3,
        n_s: 20,
        m_s: layer_claims,
        sum_deg: 0,
    }];
    masked_port::check_v6_layer_slot_h7(stmt, &mask_slot)?;
    Ok(V6H7Summary { layer_claims, want2_delta, clear_parts })
}

/// The `av_mm` closing kappa of its `A` final differs from `r_t (1 - r_t)`, `r_t = r_out[log_s - 1]`.
pub const NAME_AV_KAPPA: &str = "0xF6 av_mm kappa differs from r_t (1 - r_t) at r_out[log_s - 1]";

pub const NAME_AV_DEN_HOME: &str = "0xF6 av_mm m_av home not read exactly once by the Den E3 claim";

/// A4: at exactly 0xF6 each `av_mm` final 0 that `closing_claims` homed at the Den (`homed`, the
/// `(place, q)` of `masked_port::take_av_homed`) sits at place `5 + 7 h` of the public layer and
/// group `av_mm_home_q(h)`, and its `m_av` home has 1 reader: 1 term in the Den list (oracle 1,
/// offset the group cell, log size 2), no term of the port list over its 4 cells, 1 scalar item in
/// the Den instance list and no port item over it. Refused by [`NAME_AV_DEN_HOME`]. Inert off
/// exact 0xF6 (`None`); else the count of distinct heads checked (D-a, C3).
#[allow(clippy::too_many_arguments)]
pub fn check_av_den_home(
    stmt: u8,
    log_n: u32,
    homed: &[(usize, u64)],
    den: &[CvLinClaim],
    port: &[CvLinClaim],
    den_items: &[TieItem],
    port_items: &[TieItem],
) -> Result<Option<usize>, String> {
    use crate::resident::reduce::masked_port as mp;
    if !mp::v6zk_at(stmt) {
        return Ok(None);
    }
    let mut heads = std::collections::BTreeSet::new();
    let base = slot_base_checked(log_n).ok_or_else(|| format!("{NAME_AV_DEN_HOME}: no layer slot at 2^{log_n}"))?;
    let meets = |off: u64, len: u64, cell: u64| off < cell + 4 && off.saturating_add(len) > cell;
    for &(place, q) in homed {
        let h = place
            .checked_sub(5)
            .filter(|d| d % 7 == 0 && mp::port_units().get(place) == Some(&"av_mm"))
            .map(|d| d / 7)
            .ok_or_else(|| format!("{NAME_AV_DEN_HOME}: place {place} is not an av_mm unit"))?;
        if q != u64::from(av_mm_home_q(h)) {
            return Err(format!("{NAME_AV_DEN_HOME}: head {h} homed at q {q}, the Den reads q {}", av_mm_home_q(h)));
        }
        heads.insert(h);
        let cell = base + R_S_START + 4 * q;
        let hits = |cs: &[CvLinClaim]| -> Vec<(u64, u32)> {
            cs.iter()
                .flat_map(|c| c.terms.iter())
                .filter(|t| t.oracle == ORACLE_LAYER_MAIN_ID && meets(t.offset, 1u64 << t.log_size.min(63), cell))
                .map(|t| (t.offset, t.log_size))
                .collect()
        };
        let (d, p) = (hits(den), hits(port));
        if d != [(cell, 2)] || !p.is_empty() {
            return Err(format!("{NAME_AV_DEN_HOME}: head {h} cell {cell}: Den reads {d:?}, port reads {p:?}"));
        }
        let rel = cell - base;
        let len = |k: TieKind| match k {
            TieKind::Block => msc::BLOCK_CELLS,
            TieKind::Block32 => 2 * msc::BLOCK_CELLS,
            TieKind::Scalar | TieKind::SplitPad => 4,
        };
        let di: Vec<&TieItem> = den_items.iter().filter(|i| meets(i.cell, len(i.kind), rel)).collect();
        let pi = port_items.iter().filter(|i| meets(i.cell, len(i.kind), rel)).count();
        if di.len() != 1 || di[0].kind != TieKind::Scalar || di[0].cell != rel || pi != 0 {
            return Err(format!("{NAME_AV_DEN_HOME}: head {h} cell {cell}: Den items {di:?}, port items {pi}"));
        }
    }
    Ok(Some(heads.len()))
}

/// Head `h`'s verifier-derived `(r_out, a, r_t)` from its `av_mm` claim `(r_out, a)` and the first
/// kappa of its `av_mm` closing: refuses by [`NAME_AV_KAPPA`] unless that kappa equals
/// `r_t (1 - r_t)` at `r_t = r_out[log_s - 1]` and is nonzero.
pub fn av_head_claim_checked<C: ChallengeField>(
    h: usize,
    r_out: &[C],
    a: C,
    log_s: usize,
    kappa0: C,
) -> Result<(Vec<C3>, C3, C3), Refused> {
    let bad = |w: &str| refused(V4Site::Input, format!("{NAME_AV_KAPPA}: head {h}: {w}"));
    let c3 = |x: C| <C3 as ChallengeField>::from_coords(&x.coords()).ok_or_else(|| bad("not GF(p^3)"));
    if log_s == 0 || r_out.len() != 2 * log_s {
        return Err(bad("r_out length"));
    }
    let r_t = r_out[log_s - 1];
    let kappa = r_t * (C::one() - r_t);
    if kappa.is_zero() || kappa != kappa0 {
        return Err(bad("kappa"));
    }
    let r = r_out.iter().map(|&x| c3(x)).collect::<Result<Vec<_>, _>>()?;
    Ok((r, c3(a)?, c3(r_t)?))
}

/// T38-4: derive verifier-owned `AvHeadClaim`s strictly from live `av_mm` claim outputs
/// `(r_out, a_wire, r_t_av)` (refuses head-count mismatch, wrong `r_out.len()`, or `kappa_av == 0`).
pub fn derive_av_claims_from_av_mm(
    av_mm_claims: &[(Vec<C3>, C3, C3)],
    heads: usize,
    log_s: usize,
) -> Result<Vec<AvHeadClaim>, Refused> {
    if av_mm_claims.len() != heads {
        return Err(refused(
            V4Site::Input,
            format!("0xF6 av_mm claim count {} != heads {}", av_mm_claims.len(), heads),
        ));
    }
    let mut out = Vec::with_capacity(heads);
    for (h, (r_out, a_wire, r_t_av)) in av_mm_claims.iter().enumerate() {
        if r_out.len() != 2 * log_s {
            return Err(refused(
                V4Site::Input,
                format!("0xF6 av_mm head {h}: r_out len {} != 2*log_s {}", r_out.len(), 2 * log_s),
            ));
        }
        let av = AvHeadClaim { r_out: r_out.clone(), a_wire: *a_wire, r_t_av: *r_t_av };
        if av.kappa_av().is_zero() {
            return Err(refused(V4Site::Input, format!("0xF6 av_mm head {h}: kappa_av == 0")));
        }
        out.push(av);
    }
    Ok(out)
}

/// T38-9 / T38-4 / T38-10 / B5 production verifier input: carries **NO** external `expected_y_root`
/// field by construction. The verifier reads `y_root` strictly from `wire.epi_proof.y_root`,
/// refuses all-zero roots by `NAME_EXP_Y_ROOT_MISMATCH`, derives `av_claims` from `av_mm_claims`,
/// applies strict 1-reader `R-E5` basis change `L2 -> L2'` on `e5_consumers` (zero 2-reader
/// allowance on `q_lo`, `q_hi`, `q_sm`), folds Den requant pads (`req_pad_consumers`), and binds
/// oracle-3 `cs[3].root == wire.epi_proof.y_root` in `V4Verifier::finish`.
pub struct LayerDenV6WireInput<'a> {
    pub layer: u32,
    pub shape: &'a DenShape,
    pub reg: DenRegistry,
    pub ex: &'a ExpLayer,
    pub map: &'a LayerMap,
    pub log_n: u32,
    pub out_frac: u32,
    pub expected_main_root: &'a [u8; 32],
    pub av_mm_claims: &'a [(Vec<C3>, C3, C3)],
    pub e5_consumers: &'a [E5ScoreConsumerSpec],
    pub req_pad_consumers: &'a [DenReqPadConsumerSpec],
    pub wire: &'a V6LayerDenWire,
}

/// T38-9 / T38-4 / T38-10 / B5 production composed `0xF6` verifier entry reading `expected_y_root`
/// strictly from `inp.wire.epi_proof.y_root` (zero caller-supplied `expected_y_root`).
pub fn verify_composed_layer_v6_from_wire<F, H>(
    stmt: u8,
    inp: &LayerDenV6WireInput<'_>,
    ch: &mut F,
    after: H,
) -> Result<LayerDenV6Accepted, Refused>
where
    F: FsChain,
    H: FnMut(usize, usize, &EvalClaim<C3>, &[(u32, C3)], &mut dyn FsChain) -> Option<()>,
{
    verify_composed_layer_v6_from_wire_unified(stmt, inp, None, ch, after)
}

/// B1 / B5 production composed `0xF6` verifier entry supporting unified `R-ORDER` epilogue tail
/// (`unified_epi = Some(...)`) and strict 1-reader `R-E5` (`L2 -> L2'` basis change, zero E5
/// 2-reader allowance in `pad_qs`).
pub fn verify_composed_layer_v6_from_wire_unified<F, H>(
    stmt: u8,
    inp: &LayerDenV6WireInput<'_>,
    unified_epi: Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, C3>>,
    ch: &mut F,
    after: H,
) -> Result<LayerDenV6Accepted, Refused>
where
    F: FsChain,
    H: FnMut(usize, usize, &EvalClaim<C3>, &[(u32, C3)], &mut dyn FsChain) -> Option<()>,
{
    if !is_v6zk(stmt) {
        return Err(refused(V4Site::Statement, "verify_composed_layer_v6_from_wire requires exact 0xF6"));
    }
    let wire_y_root = inp.wire.epi_proof.y_root;
    if !crate::fasr_next::exp::exp_epi_x3_root_off() && wire_y_root == [0u8; 32] {
        return Err(refused(V4Site::Input, format!("{NAME_EXP_Y_ROOT_MISMATCH}: wire y_root is zero")));
    }
    let av_claims = derive_av_claims_from_av_mm(inp.av_mm_claims, inp.shape.heads, inp.ex.log_s)?;
    let inner = LayerDenV6Input {
        layer: inp.layer,
        shape: inp.shape,
        reg: inp.reg,
        ex: inp.ex,
        map: inp.map,
        log_n: inp.log_n,
        out_frac: inp.out_frac,
        expected_main_root: inp.expected_main_root,
        expected_y_root: &wire_y_root,
        av_claims: &av_claims,
        wire: inp.wire,
    };
    let mut acc = verify_composed_layer_v6_hooked_with_epi(stmt, &inner, unified_epi, ch, after)?;

    let heads = inp.shape.heads;
    let nb = inp.ex.blocks().len();
    let e5_claims = if inp.e5_consumers.is_empty() {
        Vec::new()
    } else {
        build_e5_score_consumer_claims(
            inp.log_n,
            heads,
            nb,
            &acc.set.atom_closings,
            inp.e5_consumers,
        )?
    };
    let req_claims = if inp.req_pad_consumers.is_empty() {
        Vec::new()
    } else {
        fold_den_req_pads_into_consumers(inp.shape, inp.reg, inp.req_pad_consumers)?
    };

    if !e5_claims.is_empty() || !req_claims.is_empty() {
        let mut extra = Vec::with_capacity(e5_claims.len() + req_claims.len());
        extra.extend(e5_claims.iter().cloned());
        extra.extend(req_claims.iter().cloned());

        let layer_pads = LayerPads::live_v6(inp.layer, heads, nb - 1);
        let mut pad_qs = std::collections::BTreeSet::new();
        for h in 0..heads {
            for p in &layer_pads.heads[h].pads {
                pad_qs.insert(u64::from(p.q));
            }
        }
        if let Some(c_qs) = exp_ls_shared_c_qs(inp.ex, heads) {
            pad_qs.insert(c_qs[0]);
            pad_qs.insert(c_qs[1]);
        }
        // B5 (R-E5): ZERO E5 score mask entries in `pad_qs`. Every E5 score mask `q_lo`, `q_hi`,
        // `q_sm` MUST stay strictly 1-reader (`TieKind::Scalar`, read only by `L1_k`).
        acc.tie_items = check_v6_layer_read_counts_with_extra(inp.log_n, &acc.set, &extra, &pad_qs)?;
        for c in &extra {
            acc.c2p_lin.push(to_cv_lin_claim(c)?);
        }
        acc.c2p_lin = crate::fasr_next::c2p_verify::verify::canonical_lin(&acc.c2p_lin);
    }

    // W5 M-L7: enforce real per-slot H-7 budgets `k * (m_s + n_s * sum d_i) < 2^n_s` and O_end want.2.
    let h7_sum = v6_layer_h7_functional_summary(stmt, &acc.set, e5_claims.len() + req_claims.len())
        .map_err(|why| refused(V4Site::Input, why))?;
    let slot_budgets = v6_layer_slot_budgets(inp.shape, inp.ex, h7_sum.layer_claims);
    crate::resident::reduce::masked_port::check_v6_layer_slot_h7(stmt, &slot_budgets)
        .map_err(|why| refused(V4Site::Input, why))?;

    Ok(acc)
}

/// T38-9 / T38-4 / T38-10 / T38-11 production composed `0xF6` verifier entry + `V4Verifier` staging:
/// pins `n_g == 1`, reads `y_root` strictly from wire `inp.wire.epi_proof.y_root`, verifies all
/// Den/E3/W6/E5/req closings, and pushes `(c2p_lin, tie_items, y_root)` onto `V4Verifier` so
/// `V4Verifier::finish` binds `cs[oracle=3].root == wire.epi_proof.y_root` cryptographically.
pub fn verify_composed_layer_v6_from_wire_and_stage<F, H>(
    v: &mut V4Verifier,
    inp: &LayerDenV6WireInput<'_>,
    ch: &mut F,
    after: H,
) -> Result<LayerDenV6Accepted, Refused>
where
    F: FsChain,
    H: FnMut(usize, usize, &EvalClaim<C3>, &[(u32, C3)], &mut dyn FsChain) -> Option<()>,
{
    verify_composed_layer_v6_from_wire_and_stage_unified(v, inp, None, ch, after)
}

/// B1 unified-`R-ORDER` variant of [`verify_composed_layer_v6_from_wire_and_stage`].
pub fn verify_composed_layer_v6_from_wire_and_stage_unified<F, H>(
    v: &mut V4Verifier,
    inp: &LayerDenV6WireInput<'_>,
    unified_epi: Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, C3>>,
    ch: &mut F,
    after: H,
) -> Result<LayerDenV6Accepted, Refused>
where
    F: FsChain,
    H: FnMut(usize, usize, &EvalClaim<C3>, &[(u32, C3)], &mut dyn FsChain) -> Option<()>,
{
    check_v6_stmt_n_g(v.st.sv.stmt_version, v.st.sv.n_g.unwrap_or(1))?;
    let acc = verify_composed_layer_v6_from_wire_unified(
        v.st.sv.stmt_version,
        inp,
        unified_epi,
        ch,
        after,
    )?;
    v.push_layer_den_lin(inp.layer, acc.c2p_lin.clone(), acc.tie_items.clone(), acc.y_root)?;
    Ok(acc)
}

/// Exact 0xF6: the staged heads are not `H`, or a head is out of order or its stage is malformed.
pub const NAME_V6_DEN_STAGE: &str = "0xF6 Den core: staged heads differ from the layer heads";
/// Exact 0xF6 (X4): the bound E3 atom closings are not 4 per head and block.
pub const NAME_V6_ATOM_COUNT: &str = "0xF6 Den core: E3 atom closings are not 4 per head and block";

/// The 0xF6 layer-end Den input: layout, Den wire, E5 and Den pad consumers (the staged
/// Phase B of every head goes beside it, by value).
pub struct V6DenCoreInput<'a> {
    pub layer: u32,
    pub shape: &'a DenShape,
    pub reg: DenRegistry,
    pub ex: &'a ExpLayer,
    pub map: &'a LayerMap,
    pub log_n: u32,
    pub out_frac: u32,
    pub expected_main_root: &'a [u8; 32],
    pub wire: &'a V6LayerDenWire,
    pub e5_consumers: &'a [E5ScoreConsumerSpec],
    pub req_pad_consumers: &'a [DenReqPadConsumerSpec],
}

/// 1 head staged by the layer transcript: its Phase B and its `av` claim `(r_out, a, r_t)`.
pub type V6StagedHead = (crate::fasr_next::exp::ExpHeadMaskedPhaseB<C3>, (Vec<C3>, C3, C3));

/// Exact 0xF6 layer-end Den core (K7): [`verify_composed_layer_v6_from_wire_unified`] with no
/// DB prologue (form A1: `den_stack::verify_db_closing_v6_a1`) and no Phase B (the layer
/// transcript ran it per head, `stages`). DB closing, E3/DB bind, exp epilogue tail, E5
/// basis change, Den pads, read counts and H-7 on `ch`; the Den bundle in the result.
pub fn v6_den_core<F: FsChain>(
    stmt: u8,
    n_g: u16,
    inp: &V6DenCoreInput<'_>,
    stages: Vec<V6StagedHead>,
    unified_epi: Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, C3>>,
    ch: &mut F,
) -> Result<LayerDenV6Accepted, Refused> {
    if !is_v6zk(stmt) {
        return Err(refused(V4Site::Statement, "v6_den_core requires exact 0xF6"));
    }
    check_v6_stmt_n_g(stmt, n_g)?;
    let wire = inp.wire;
    if inp.layer >= MAX_LAYERS_V6 || u32::from(wire.layer) != inp.layer {
        return Err(refused(V4Site::Statement, format!("layer {} invalid at 0xF6", inp.layer)));
    }
    if *inp.expected_main_root == [0u8; 32] || wire.db_proof.main_root != *inp.expected_main_root {
        return Err(refused(V4Site::Input, "0xF6 Den main_root mismatch against committed oracle 1"));
    }
    let y_root = wire.epi_proof.y_root;
    if !crate::fasr_next::exp::exp_epi_x3_root_off() && y_root == [0u8; 32] {
        return Err(refused(V4Site::Input, format!("{NAME_EXP_Y_ROOT_MISMATCH}: wire y_root is zero")));
    }
    let heads = inp.shape.heads;
    if heads == 0 || stages.len() != heads || wire.head_proofs.len() != heads || !inp.ex.d.is_empty() {
        return Err(refused(V4Site::Statement, format!("{NAME_V6_DEN_STAGE}: {} staged, {heads} heads", stages.len())));
    }
    if inp.ex.max_d == 0 || inp.ex.max_d > MAX_D_CAP {
        return Err(refused(V4Site::Statement, format!("{NAME_DEN_VCAP_FAIL}: max_d={}", inp.ex.max_d)));
    }
    let v_cap = v_cap_code_at(stmt, MAX_D_CAP, inp.out_frac, REQ_QB)
        .ok_or_else(|| refused(V4Site::Statement, NAME_DEN_VCAP_FAIL))?;
    let nb = inp.ex.blocks().len();
    let pads_per_head = nb.checked_sub(1).ok_or_else(|| refused(V4Site::Statement, "0 blocks"))?;
    let layer_pads = LayerPads::live_v6(inp.layer, heads, pads_per_head);

    let avs: Vec<(Vec<C3>, C3, C3)> = stages.iter().map(|s| s.1.clone()).collect();
    let av_claims = derive_av_claims_from_av_mm(&avs, heads, inp.ex.log_s)?;
    let mut phase_bs = Vec::with_capacity(heads);
    let mut all_epi_atoms = Vec::with_capacity(heads * nb);
    let mut all_e3_thetas = Vec::with_capacity(heads * nb);
    let mut score_claims = Vec::with_capacity(heads);
    for (h, (pb, _)) in stages.into_iter().enumerate() {
        if pb.head != h || pb.a_wire != av_claims[h].a_wire || pb.thetas.len() != nb || pb.scores.len() != nb {
            return Err(refused(V4Site::Input, format!("{NAME_V6_DEN_STAGE}: head {h}")));
        }
        all_epi_atoms.extend(pb.epi_atoms.iter().cloned());
        all_e3_thetas.extend(pb.thetas.iter().cloned());
        score_claims.push(pb.scores.clone());
        phase_bs.push(pb);
    }

    // DB closing, form A1 (the T39b RP group owns the Den range).
    let db_out = crate::den_stack::verify_db_closing_v6_a1(
        stmt,
        inp.shape,
        inp.reg,
        &wire.db_proof,
        inp.expected_main_root,
        &all_e3_thetas,
        ch,
    )
    .map_err(|r| refused(V4Site::Input, format!("0xF6 DB closing refused: {r:?}")))?;
    #[cfg(any(test, feature = "test-support"))]
    super::cc80_obs::record_layer_den_layout(
        inp.layer,
        inp.reg.base as u64,
        inp.reg.pad_offset(inp.shape, 0) as u64,
        inp.reg.pad_end(inp.shape) as u64,
        inp.reg.mask_offset(inp.shape, 0) as u64,
        inp.reg.mask_end(inp.shape) as u64,
    );

    let mut all_e3 = Vec::with_capacity(heads * nb);
    let mut all_atoms = Vec::with_capacity(heads * nb * 4 + 2);
    for (h, pb) in phase_bs.into_iter().enumerate() {
        let out = bind_exp_head_v6_to_db(
            stmt,
            inp.layer,
            inp.log_n,
            inp.reg,
            inp.ex,
            inp.shape,
            &layer_pads,
            av_claims[h].kappa_av(),
            &wire.head_proofs[h],
            pb,
            &db_out.claims,
        )
        .map_err(|r| refused(V4Site::Input, format!("0xF6 E3/DB bind head {h} refused: {r:?}")))?;
        all_e3.extend(out.e3_closings);
        all_atoms.extend(out.atom_closings);
    }
    if all_atoms.len() != 4 * heads * nb {
        return Err(refused(V4Site::Input, format!("{NAME_V6_ATOM_COUNT}: {} atoms", all_atoms.len())));
    }

    let epi_claims = match unified_epi {
        Some(u) => {
            check_den_y_root_matches_layer_proof(y_root, u.x3_root, u.x3_root)?;
            crate::fasr_next::exp::verify_v6_exp_epilogue_tail(
                inp.ex,
                heads,
                inp.map,
                inp.log_n,
                &y_root,
                &all_epi_atoms,
                &wire.epi_proof,
                u,
                ch,
            )
        }
        None => verify_v6_exp_epilogue(inp.ex, heads, inp.map, inp.log_n, &y_root, &all_epi_atoms, &wire.epi_proof, ch),
    }
    .map_err(|r| refused(V4Site::Input, format!("0xF6 exp epilogue refused: {} ({r:?})", r.name())))?;
    all_atoms.extend(epi_claims);
    let set = merge_layer_c2p_functional_set(inp.layer, &db_out, all_e3, all_atoms);

    let mut extra = if inp.e5_consumers.is_empty() {
        Vec::new()
    } else {
        build_e5_score_consumer_claims(inp.log_n, heads, nb, &set.atom_closings, inp.e5_consumers)?
    };
    if !inp.req_pad_consumers.is_empty() {
        extra.extend(fold_den_req_pads_into_consumers(inp.shape, inp.reg, inp.req_pad_consumers)?);
    }
    let mut pad_qs = std::collections::BTreeSet::new();
    for h in 0..heads {
        for p in &layer_pads.heads[h].pads {
            pad_qs.insert(u64::from(p.q));
        }
    }
    if let Some(c_qs) = exp_ls_shared_c_qs(inp.ex, heads) {
        pad_qs.insert(c_qs[0]);
        pad_qs.insert(c_qs[1]);
    }
    // R-E5: no E5 score mask in `pad_qs`, each stays 1 reader (its L1_k).
    let tie_items = check_v6_layer_read_counts_with_extra(inp.log_n, &set, &extra, &pad_qs)?;

    let mut c2p_lin = Vec::with_capacity(set.lin_claim_count() + extra.len());
    c2p_lin.push(to_cv_lin_claim(&set.sigma_db)?);
    for c in set.e3_closings.iter().chain(&set.atom_closings).chain(&extra) {
        c2p_lin.push(to_cv_lin_claim(c)?);
    }
    let c2p_lin = crate::fasr_next::c2p_verify::verify::canonical_lin(&c2p_lin);

    let h7_sum = v6_layer_h7_functional_summary(stmt, &set, extra.len()).map_err(|why| refused(V4Site::Input, why))?;
    let slot_budgets = v6_layer_slot_budgets(inp.shape, inp.ex, h7_sum.layer_claims);
    crate::resident::reduce::masked_port::check_v6_layer_slot_h7(stmt, &slot_budgets)
        .map_err(|why| refused(V4Site::Input, why))?;

    Ok(LayerDenV6Accepted { layer: inp.layer, set, c2p_lin, tie_items, y_root, score_claims, v_cap })
}

/// [`v6_den_core`] on `v`'s statement; its Den bundle, `TieItem`s and `y_root` pushed onto `v`
/// for [`V4Verifier::finish`].
pub fn v6_den_core_and_stage<F: FsChain>(
    v: &mut V4Verifier,
    inp: &V6DenCoreInput<'_>,
    stages: Vec<V6StagedHead>,
    unified_epi: Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, C3>>,
    ch: &mut F,
) -> Result<LayerDenV6Accepted, Refused> {
    let acc = v6_den_core(v.st.sv.stmt_version, v.st.sv.n_g.unwrap_or(1), inp, stages, unified_epi, ch)?;
    v.push_layer_den_lin(inp.layer, acc.c2p_lin.clone(), acc.tie_items.clone(), acc.y_root)?;
    Ok(acc)
}

/// Live C1b Den binder invoked by [`super::c1b_oend::bind_all`] (and `v4drv::end_with`).
/// - Inert (`Ok(0)`) at every statement byte other than exact `0xF6`.
/// - At exact `0xF6`: enforces `n_g == 1` (`T38-11`), checks that every layer `0..v.st.layers()`
///   completed cryptographic `run_layer_lin` opening in [`V4Verifier::finish`] (0 missing, 0 skipped),
///   checks PT-42 (0 added opening units), and forwards any staged `O_end` (`oracle = 5, 6`) claims into
///   `v.lin_claim(c)`.
pub fn bind_den(v: &mut V4Verifier) -> Result<usize, Refused> {
    let stmt = v.st.sv.stmt_version;
    if !is_v6zk(stmt) {
        return Ok(0);
    }
    check_v6_stmt_n_g(stmt, v.st.sv.n_g.unwrap_or(1))?;
    let layers = v.st.layers();
    if layers == 0 || layers > MAX_LAYERS_V6 {
        return Err(refused(V4Site::Statement, format!("0xF6 Den: invalid layer count {layers}")));
    }

    #[cfg(any(test, feature = "test-support"))]
    let skip_missing = SKIP_BIND_MISSING.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    let skip_missing = false;

    if !skip_missing {
        let opened = v.den_opened_layers();
        for l in 0..layers {
            if !opened.contains(&l) {
                return Err(refused(
                    V4Site::Input,
                    format!("{NAME_DEN_MISSING_V6}: layer {l} not opened by finish/run_layer_lin"),
                ));
            }
        }
    }

    // PT-42: 0 added opening units (`layers` layer openings + 1 `O_end`).
    let units = census_units(layers as u8, false);
    verify_opening_unit_budget_v6(stmt, layers as u8, &units, false)
        .map_err(|r| refused(V4Site::Input, format!("0xF6 PT-42 unit budget refused: {r:?}")))?;

    // Forward any O_end-bound (oracle 5 / 6) Den linear claims into Lambda.
    let oend_claims: Vec<CvLinClaim> = STAGED_OEND_LIN.with(|s| std::mem::take(&mut *s.borrow_mut()));
    let n = oend_claims.len();
    for c in oend_claims {
        v.lin_claim(c)?;
    }
    Ok(n)
}

/// Real CPU reference prover helpers for tests (shared with root-crate GPU tests).
#[cfg(any(test, feature = "test-support"))]
pub mod test_ref {
    use super::*;
    use ark_ff::Field;
    use crate::den_stack::reference::{
        eval_e3_dclaim_masked, prove_db_closing_v6, prove_db_prologue_v6, ProveCfg,
    };
    use crate::den_stack::DenColumns;
    use crate::fasr_next::c2p_verify::gf::{E as GfE, F as GfF};
    use crate::fasr_next::c2p_verify::prover::{commit_oracle_root, ClaimIn, CommitIn, LinTermIn};
    use crate::fasr_next::c2p_verify::verify::{MODE_H1K3E, SETTLED};
    use crate::fasr_next::cast_exact::{ceil_log2, CommitId};
    use crate::fasr_next::d29_mask_p10_p6::{draw_v6_e3_mask_word, r_s_scalar_term};
    use crate::fasr_next::d29_mask_p10_p6::reference::den_pads;
    use crate::fasr_next::exp::d29::{
        e3_atom_home_q, v6_e3_const_factor, LayerPads,
    };
    use crate::fasr_next::exp::{
        block_subpoint, e3_atom_round_indices, e3_masked_round_degs, e3_rb_frame_start,
        mask_mle, smax_point_with_heads, tab_rb_frame_start,
        ExpBlockMaskedProof, ExpEpiV6Proof, ExpHeadMaskedProof, ExpLayer, ExpLsDeepLevel,
        ExpLsPairMaskedProof, ExpLsPairSlotPlan, ExpLsRaggedLevel, ExpLsSlotPlan, ExpLsSplitLevel,
        ExpLsTabMaskedProof, ExpLsWitMaskedProof, N_EXP_BATCH,
    };
    use crate::fasr_next::field::{table_mle, B};
    use crate::fasr_next::fs::{absorb_ext, challenges, Blake3Chain, FsChain};
    use crate::fasr_next::requant::pow2;
    use crate::fasr_next::tags::{
        EXP_BATCH, EXP_SPLIT, FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, LS_BATCH,
        LS_GAMMA, LS_ROOT, MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND, SC_ROW_POINT,
        SC_ZC_POINT,
    };
    use crate::skel::c2p_map::{ColSlot, Commitment, LayerMap};
    use crate::skel::mask_slot::{slot_base_checked, R_B_START, R_S_START, ROUND_FRAME};
    use ark_ff::PrimeField;

    pub use crate::den_stack::mutate_off as disable_db_refusal;
    pub use crate::den_stack::reference::{
        eval_e3_dclaim_masked as ref_eval_e3_dclaim_masked, mask_coeffs as ref_mask_coeffs,
        pad_column as ref_pad_column, prove_db_closing_v6 as ref_prove_db_closing_v6,
        prove_db_prologue_v6 as ref_prove_db_prologue_v6, ProveCfg as RefProveCfg,
    };
    pub use crate::den_stack::DenColumns as RefDenColumns;
    pub use crate::fasr_next::d29_mask_p10_p6::reference::den_pads as ref_den_pads;
    pub use zkml_verifier::db_commit::DbRefusal;

    /// Test-only privacy probe helper: returns `(domain_tagged_unsalted, raw_unsalted)` BLAKE3
    /// digests over `col[..n]` so GPU privacy tests can assert neither appears on `0xF6` wire.
    pub fn unsalted_den_col_probes(idx: u32, col: &[u64], n: usize) -> ([u8; 32], [u8; 32]) {
        let mut h_dom = blake3::Hasher::new();
        h_dom.update(b"fasr-v6-den-col-root-v1");
        h_dom.update(&idx.to_le_bytes());
        h_dom.update(&(n as u64).to_le_bytes());
        let mut h_raw = blake3::Hasher::new();
        for &w in col.iter().take(n) {
            h_dom.update(&w.to_le_bytes());
            h_raw.update(&w.to_le_bytes());
        }
        (*h_dom.finalize().as_bytes(), *h_raw.finalize().as_bytes())
    }

    pub fn b_u64(x: B) -> u64 {
        x.into_bigint().0[0]
    }

    pub fn c3_from_seed(s: u64) -> C3 {
        let mut x = s.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut next = || {
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            B::from((x % 1_000_000_007) + 1)
        };
        C3::from_coords(&[next(), next(), next()]).unwrap()
    }

    /// Write a GF(p^3) scalar `val` into R-S group `q` of `main_cells` (`log_n >= 20`).
    pub fn write_rs_scalar(main_cells: &mut [GfF], log_n: u32, q: u32, val: C3) {
        let base = slot_base_checked(log_n).expect("log_n >= 20") as usize;
        let off = base + R_S_START as usize + 4 * (q as usize);
        let cs = val.coords();
        main_cells[off] = GfF::reduce(b_u64(cs[0]));
        main_cells[off + 1] = GfF::reduce(b_u64(cs[1]));
        main_cells[off + 2] = GfF::reduce(b_u64(cs[2]));
        main_cells[off + 3] = GfF::ZERO;
    }

    /// Write degree-`degs[j]` univariate round mask coefficients into `R-B` frames starting at `frame_start`.
    pub fn write_rb_round_masks(
        main_cells: &mut [GfF],
        log_n: u32,
        frame_start: u64,
        degs: &[usize],
        coeffs: &[Vec<C3>],
    ) {
        assert_eq!(degs.len(), coeffs.len());
        let base = slot_base_checked(log_n).expect("log_n >= 20") as usize;
        for (j, (&d, row)) in degs.iter().zip(coeffs).enumerate() {
            assert_eq!(row.len(), d + 1);
            let frame = base + R_B_START as usize + (ROUND_FRAME as usize) * (frame_start as usize + j);
            for (e, v) in row.iter().enumerate() {
                let cs = v.coords();
                for t in 0..3 {
                    main_cells[frame + 3 * e + t] = GfF::reduce(b_u64(cs[t]));
                }
            }
        }
    }

    pub fn eval_uni(coeffs: &[C3], t: C3) -> C3 {
        let mut acc = C3::zero();
        let mut pw = C3::one();
        for &c in coeffs {
            acc += c * pw;
            pw *= t;
        }
        acc
    }

    /// Hypercube sum `mu_t = 2^(n-1) * sum_j (G_j(0) + G_j(1))` of additive round mask `G(x) = sum_j G_j(x_j)`.
    pub fn additive_mask_sum(coeffs: &[Vec<C3>]) -> C3 {
        let n = coeffs.len();
        let mut s = C3::zero();
        for row in coeffs {
            s += eval_uni(row, C3::zero()) + eval_uni(row, C3::one());
        }
        s * pow2::<C3>((n - 1) as i64)
    }

    /// Contribution of additive round mask `G` to round `j` at point `t` given prior challenges `rho[..j]`.
    pub fn additive_mask_round_val(coeffs: &[Vec<C3>], rho: &[C3], j: usize, t: C3) -> C3 {
        let n = coeffs.len();
        let prefix: C3 = (0..j).map(|i| eval_uni(&coeffs[i], rho[i])).sum();
        let cur = eval_uni(&coeffs[j], t);
        let mut val = (prefix + cur) * pow2::<C3>((n - 1 - j) as i64);
        if j + 1 < n {
            let tail: C3 = (j + 1..n)
                .map(|i| eval_uni(&coeffs[i], C3::zero()) + eval_uni(&coeffs[i], C3::one()))
                .sum();
            val += tail * pow2::<C3>((n - 2 - j) as i64);
        }
        val
    }

    /// Convert a list of canonical `CvLinClaim`s into `Vec<Vec<LinTermIn>>` for `prove_layer_lin`
    /// given the commitment oracle order `oracles` (e.g. `[1, 2, 3]`).
    pub fn to_lin_term_ins(claims: &[CvLinClaim], oracles: &[u32]) -> Vec<Vec<LinTermIn>> {
        claims
            .iter()
            .map(|c| {
                c.terms
                    .iter()
                    .map(|t| {
                        let x = oracles
                            .iter()
                            .position(|&o| o == t.oracle)
                            .expect("oracle in commitment list");
                        LinTermIn {
                            x,
                            slot: ClaimIn {
                                offset: t.offset,
                                log_size: t.log_size,
                                point: t.point.clone(),
                            },
                            coef: t.coef,
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Real block witness tables for 1 attention block `(nr, nc, row_lo)`.
    #[derive(Clone, Debug)]
    pub struct BlockWit {
        pub lo: Vec<u64>,
        pub hi: Vec<u64>,
        pub att: Vec<u64>,
        pub a: Vec<u64>,
        pub bz: Vec<u64>,
    }

    /// Real honest witness for 1 layer (all heads & blocks, consistent `lo, hi, att, a, bz, smax, D_b`).
    #[derive(Clone, Debug)]
    pub struct LayerWit {
        pub blocks: Vec<Vec<BlockWit>>,
        pub smax: Vec<u64>,
        pub denoms: Vec<Vec<Vec<u64>>>,
    }

    pub fn build_honest_layer_wit(ex: &ExpLayer, heads: usize) -> LayerWit {
        let blks = ex.blocks();
        let nb = blks.len();
        let s_len = 1usize << ex.log_s;
        let smax_len = 1usize << (ex.log_s + ceil_log2(heads));
        let mut smax = vec![0u64; smax_len];
        let mut all_blocks = Vec::with_capacity(heads);
        let mut denoms = Vec::with_capacity(heads);

        for h in 0..heads {
            let mut h_blks = Vec::with_capacity(nb);
            let mut h_den = Vec::with_capacity(nb);
            for (b, &(nr, nc, row_lo)) in blks.iter().enumerate() {
                let rows = 1usize << nr;
                let cols = 1usize << nc;
                let n_cells = rows * cols;
                let mut lo = vec![0u64; n_cells];
                let mut hi = vec![0u64; n_cells];
                let mut att = vec![0u64; n_cells];
                let mut a = vec![0u64; n_cells];
                let mut bz = vec![0u64; n_cells];
                let mut d_row = vec![0u64; rows];
                for r in 0..rows {
                    let g_row = row_lo + r;
                    smax[h * s_len + g_row] = 500 + ((h * 17 + g_row * 3) as u64);
                    // Pick column 0 (always <= g_row, so causal mask == 0) as the argmax `att = 1`.
                    let mut sum_d = 0u64;
                    for c in 0..cols {
                        let idx = (r << nc) | c;
                        let masked = c > g_row;
                        if c == 0 {
                            att[idx] = 1;
                            lo[idx] = 0;
                            hi[idx] = 0;
                        } else if masked {
                            att[idx] = 0;
                            lo[idx] = 0;
                            hi[idx] = 1;
                        } else {
                            att[idx] = 0;
                            let lv = ((h * 7 + b * 5 + r * 3 + c) % (1usize << ex.lb)) as u64;
                            lo[idx] = lv;
                            hi[idx] = if (r + c) % 5 == 0 { 1 } else { 0 };
                        }
                        a[idx] = b_u64(ex.tab[lo[idx] as usize]);
                        bz[idx] = if hi[idx] == 0 { 1 } else { 0 };
                        if !masked {
                            sum_d += a[idx] * bz[idx];
                        }
                    }
                    assert!(sum_d >= 1 && sum_d <= MAX_D_CAP);
                    d_row[r] = sum_d;
                }
                h_blks.push(BlockWit { lo, hi, att, a, bz });
                h_den.push(d_row);
            }
            all_blocks.push(h_blks);
            denoms.push(h_den);
        }
        LayerWit { blocks: all_blocks, smax, denoms }
    }

    fn fold_vec(v: &[C3], r: C3) -> Vec<C3> {
        let half = v.len() / 2;
        let one_m = C3::one() - r;
        (0..half).map(|i| one_m * v[2 * i] + r * v[2 * i + 1]).collect()
    }

    fn fold_vec_with_quad(v: &[C3], r: C3, m: C3) -> Vec<C3> {
        let half = v.len() / 2;
        let one_m = C3::one() - r;
        let shift = r * one_m * m;
        (0..half).map(|i| one_m * v[2 * i] + r * v[2 * i + 1] + shift).collect()
    }

    pub fn eq_table(pt: &[C3]) -> Vec<C3> {
        let mut t = vec![C3::one()];
        for &r in pt.iter().rev() {
            let one_m = C3::one() - r;
            let mut next = Vec::with_capacity(t.len() * 2);
            for &v in &t {
                next.push(v * one_m);
                next.push(v * r);
            }
            t = next;
        }
        t
    }

    /// Real CPU reference prover for 1 attention head's masked E3 proof (`ExpHeadMaskedProof<C3>`).
    /// Produces exact degree-`degs[j]` round polynomials matching [`verify_exp_head_v6_phase_b_hooked`]
    /// and returns `(proof, av_claim, per_block_rhos, per_block_thetas, per_block_dclaims, per_block_ab_clear)`.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_exp_head_v6_ref<F: FsChain>(
        ex: &ExpLayer,
        heads: usize,
        shape: &DenShape,
        den_cols: &DenColumns,
        den_pads_v: &[C3],
        layer_pads: &LayerPads,
        wit: &LayerWit,
        main_cells: &mut [GfF],
        log_n: u32,
        head: usize,
        r_out: &[C3],
        r_t_av: C3,
        m_av: C3,
        pad_m: &[C3],
        atom_masks: &[[C3; 6]],
        round_masks: &[Vec<Vec<C3>>],
        ch: &mut F,
    ) -> (ExpHeadMaskedProof<C3>, AvHeadClaim, Vec<Vec<C3>>, Vec<Vec<C3>>) {
        let blks = ex.blocks();
        let nb = blks.len();
        let d_blk = nb - 1;
        let two_lb = pow2::<C3>(ex.lb as i64);
        let one = C3::one();
        let kappa_av = r_t_av * (one - r_t_av);

        // Compute exact clear A_b for each block: sum_{x} wb(x) * (1 - mask(x)) * a(x) * bz(x).
        let mut a_clear = Vec::with_capacity(nb);
        for (b, &blk) in blks.iter().enumerate() {
            let (nr, nc, row_lo) = blk;
            let (sub, w) = block_subpoint(ex.log_s, blk, r_out).unwrap();
            let wb_tab = eq_table(&sub);
            let bw = &wit.blocks[head][b];
            let mut sum = C3::zero();
            for r in 0..(1usize << nr) {
                let g_row = row_lo + r;
                for c in 0..(1usize << nc) {
                    if c <= g_row {
                        let idx = (r << nc) | c;
                        sum += w * wb_tab[idx] * C3::from(bw.a[idx]) * C3::from(bw.bz[idx]);
                    }
                }
            }
            a_clear.push(sum);
        }

        // Write m_av and exp_split pads into R-S of main_cells.
        write_rs_scalar(main_cells, log_n, layer_pads.heads[head].m_av.q, m_av);
        for (j, slot) in layer_pads.heads[head].pads.iter().enumerate() {
            write_rs_scalar(main_cells, log_n, slot.q, pad_m[j]);
        }
        let mut u_split = vec![C3::zero(); nb];
        let mut o_blk = vec![C3::zero(); nb];
        let mut pad_sum = C3::zero();
        for b in 0..nb {
            if b != d_blk {
                let pi = if b < d_blk { b } else { b - 1 };
                o_blk[b] = pad_m[pi];
                pad_sum += pad_m[pi];
            }
        }
        o_blk[d_blk] = kappa_av * m_av - pad_sum;
        let mut a_wire = C3::zero();
        for b in 0..nb {
            u_split[b] = a_clear[b] + o_blk[b];
            a_wire += u_split[b];
        }
        let mut cb = crate::fasr_next::fs::ext_bytes(r_out);
        cb.extend_from_slice(&crate::fasr_next::fs::ext_bytes(&[a_wire]));
        ch.absorb(crate::fasr_next::tags::EXP_CLAIM, &cb);
        absorb_ext(ch, EXP_SPLIT, &u_split);

        let mut block_proofs = Vec::with_capacity(nb);
        let mut rhos = Vec::with_capacity(nb);
        let mut thetas = Vec::with_capacity(nb);

        for (b, &blk) in blks.iter().enumerate() {
            let (nr, nc, row_lo) = blk;
            let n = nr + nc;
            let degs = e3_masked_round_degs(n);
            let r_idx = e3_atom_round_indices(n).unwrap();
            let fstart = e3_rb_frame_start(ex, head, b).unwrap();
            write_rb_round_masks(main_cells, log_n, fstart, &degs, &round_masks[b]);
            for k in 0..6 {
                let q = e3_atom_home_q(head, b, k);
                write_rs_scalar(main_cells, log_n, q, atom_masks[b][k]);
            }

            // Transcript order E-20 (9): theta -> EXP_DCLAIM -> tau -> EXP_BATCH.
            let theta: Vec<C3> = challenges(ch, SC_ROW_POINT, nr);
            let dclaim =
                eval_e3_dclaim_masked(shape, den_cols, den_pads_v, head, b, &theta).unwrap();
            absorb_ext(ch, EXP_DCLAIM, &dclaim);
            let tau: Vec<C3> = challenges(ch, SC_ZC_POINT, n);
            let bt: Vec<C3> = challenges(ch, EXP_BATCH, N_EXP_BATCH);
            let (ba, bd, batt, n1, n2, n3) = (bt[0], bt[1], bt[2], bt[3], bt[4], bt[5]);

            let (ia, ib) = (
                shape.e3_claim_index(head, b, 0).unwrap(),
                shape.e3_claim_index(head, b, 1).unwrap(),
            );
            let two = one + one;
            let kb = bd * (two * den_pads_v[ia] + den_pads_v[ib]);

            let mu_t = additive_mask_sum(&round_masks[b]);
            absorb_ext(ch, MSC_MU_T, &[mu_t]);
            let eps = C3::challenge(ch, MSC_EPS);
            let const_shift = v6_e3_const_factor(eps, n as u32) * (ba * o_blk[b] + kb);

            // Build multilinear tables over {0,1}^n (var 0..nc = col, var nc..nc+nr = row).
            let bw = &wit.blocks[head][b];
            let (sub, w) = block_subpoint(ex.log_s, blk, r_out).unwrap();
            let mut wb_v: Vec<C3> = eq_table(&sub).into_iter().map(|v| v * w).collect();
            let eqr_row = eq_table(&theta);
            let mut eqr_v = Vec::with_capacity(1 << n);
            let mut mm_v = Vec::with_capacity(1 << n);
            for r in 0..(1 << nr) {
                let g_row = row_lo + r;
                for c in 0..(1 << nc) {
                    eqr_v.push(eqr_row[r]);
                    mm_v.push(if c > g_row { one } else { C3::zero() });
                }
            }
            let mut eqtau_v = eq_table(&tau);
            let mut lo_v: Vec<C3> = bw.lo.iter().map(|&v| C3::from(v)).collect();
            let mut hi_v: Vec<C3> = bw.hi.iter().map(|&v| C3::from(v)).collect();
            let mut att_v: Vec<C3> = bw.att.iter().map(|&v| C3::from(v)).collect();
            let mut a_v: Vec<C3> = bw.a.iter().map(|&v| C3::from(v)).collect();
            let mut bz_v: Vec<C3> = bw.bz.iter().map(|&v| C3::from(v)).collect();

            let mut rounds = Vec::with_capacity(n);
            let mut rho = Vec::with_capacity(n);
            for j in 0..n {
                let d = degs[j];
                let half = 1usize << (n - 1 - j);
                let mut msg = Vec::with_capacity(d + 1);
                let shift_contrib = const_shift * pow2::<C3>((n - 1 - j) as i64);
                for tv in 0..=d {
                    let t = C3::from(tv as u64);
                    let one_m = one - t;
                    let quad = t * one_m;
                    let mut acc = C3::zero();
                    for idx in 0..half {
                        let i0 = 2 * idx;
                        let i1 = i0 + 1;
                        let wb_t = one_m * wb_v[i0] + t * wb_v[i1];
                        let eqr_t = one_m * eqr_v[i0] + t * eqr_v[i1];
                        let mm_t = one_m * mm_v[i0] + t * mm_v[i1];
                        let eqtau_t = one_m * eqtau_v[i0] + t * eqtau_v[i1];
                        let mut lo_t = one_m * lo_v[i0] + t * lo_v[i1];
                        let mut hi_t = one_m * hi_v[i0] + t * hi_v[i1];
                        let mut att_t = one_m * att_v[i0] + t * att_v[i1];
                        let mut a_t = one_m * a_v[i0] + t * a_v[i1];
                        let mut bz_t = one_m * bz_v[i0] + t * bz_v[i1];
                        if j == r_idx[0] { lo_t += quad * atom_masks[b][0]; }
                        if j == r_idx[1] { hi_t += quad * atom_masks[b][1]; }
                        if j == r_idx[2] { att_t += quad * atom_masks[b][2]; }
                        if j == r_idx[3] { a_t += quad * atom_masks[b][3]; }
                        if j == r_idx[4] { bz_t += quad * atom_masks[b][4]; }
                        let phi = (ba * wb_t + bd * eqr_t) * (one - mm_t) * a_t * bz_t
                            + batt * eqr_t * att_t
                            + eqtau_t
                                * (n1 * att_t * (lo_t + two_lb * hi_t)
                                    + n2 * att_t * mm_t
                                    + n3 * (att_t * att_t - att_t));
                        acc += phi;
                    }
                    let mask_v = additive_mask_round_val(&round_masks[b], &rho, j, t);
                    msg.push(eps * acc + shift_contrib + mask_v);
                }
                absorb_ext(ch, SC_ROUND, &msg);
                let r = C3::challenge(ch, SC_CH);
                rounds.push(msg);
                rho.push(r);

                wb_v = fold_vec(&wb_v, r);
                eqr_v = fold_vec(&eqr_v, r);
                mm_v = fold_vec(&mm_v, r);
                eqtau_v = fold_vec(&eqtau_v, r);
                lo_v = if j == r_idx[0] { fold_vec_with_quad(&lo_v, r, atom_masks[b][0]) } else { fold_vec(&lo_v, r) };
                hi_v = if j == r_idx[1] { fold_vec_with_quad(&hi_v, r, atom_masks[b][1]) } else { fold_vec(&hi_v, r) };
                att_v = if j == r_idx[2] { fold_vec_with_quad(&att_v, r, atom_masks[b][2]) } else { fold_vec(&att_v, r) };
                a_v = if j == r_idx[3] { fold_vec_with_quad(&a_v, r, atom_masks[b][3]) } else { fold_vec(&a_v, r) };
                bz_v = if j == r_idx[4] { fold_vec_with_quad(&bz_v, r, atom_masks[b][4]) } else { fold_vec(&bz_v, r) };
            }

            let sm_pt = smax_point_with_heads(ex, heads, head, b, &rho);
            let sm_tab: Vec<B> = wit.smax.iter().map(|&v| B::from(v)).collect();
            let sm_clear = table_mle::<C3>(&sm_tab, &sm_pt).unwrap();
            let r_sm = rho[r_idx[5]];
            let sm_hat = sm_clear + r_sm * (one - r_sm) * atom_masks[b][5];

            let masked_finals = [lo_v[0], hi_v[0], att_v[0], a_v[0], bz_v[0], sm_hat];
            absorb_ext(ch, SC_FINALS, &masked_finals);
            let _ = mask_mle(blk, &rho);

            block_proofs.push(ExpBlockMaskedProof { mu_t, rounds, masked_finals, dclaim });
            rhos.push(rho);
            thetas.push(theta);
        }

        let hp = ExpHeadMaskedProof { split: u_split, blocks: block_proofs };
        let av = AvHeadClaim { r_out: r_out.to_vec(), a_wire, r_t_av };
        (hp, av, rhos, thetas)
    }

    /// Build 1 canonical port `LinClaim` reading `main_cells[data_offset]` (data region, strictly
    /// outside `layer_slot(log_n)`) and `R-S` scalar group `q = 0` (`cell = R_S_START`, disjoint
    /// from all Den/E3 groups `q >= 6`), plus its matching `TieItem`, so `V4Verifier::finish`
    /// exercises the real merged port + Den/E3 path.
    pub fn make_disjoint_port_lin(
        log_n: u32,
        data_offset: u64,
        main_cells: &mut [GfF],
        m_port: C3,
    ) -> (Vec<CvLinClaim>, Vec<TieItem>) {
        write_rs_scalar(main_cells, log_n, 0, m_port);
        let cell_d = C3::from(main_cells[data_offset as usize].to_u64());
        let cl = LinClaim {
            terms: vec![
                LinTerm {
                    oracle: ORACLE_LAYER_MAIN_ID,
                    offset: data_offset,
                    log_size: 0,
                    point: Vec::new(),
                    coef: C3::one(),
                },
                r_s_scalar_term(log_n, 0, C3::one()).expect("q=0 R-S term"),
            ],
            value: cell_d + m_port,
        };
        let cv = to_cv_lin_claim(&cl).expect("disjoint port claim canonical");
        let items = vec![TieItem { cell: R_S_START, kind: TieKind::Scalar }];
        (vec![cv], items)
    }

    /// Committed `O_l` `R-B` round-mask polynomials and `R-S` scalar homes for one `W6` masked X4/X5 pair.
    #[derive(Clone, Debug)]
    pub struct ExpLsPairMasks {
        pub c_blind: C3,
        pub d_w: C3,
        pub d_t: C3,
        pub w_rag_a_u: [C3; 3],
        pub w_rag_a_m: [C3; 5],
        pub w_rag_b_u: [C3; 3],
        pub w_rag_b_m: [C3; 5],
        pub w_split_u: Vec<[C3; 4]>,
        pub w_split_m: Vec<[C3; 5]>,
        pub w_deep_u: Vec<Vec<[C3; 4]>>,
        pub w_deep_m: Vec<Vec<Vec<Vec<C3>>>>,
        pub t_rag_a_u: [C3; 3],
        pub t_rag_a_m: [C3; 5],
        pub t_rag_b_u: [C3; 3],
        pub t_rag_b_m: [C3; 5],
        pub t_deep_u: Vec<[C3; 4]>,
        pub t_deep_m: Vec<Vec<Vec<C3>>>,
    }

    /// Committed `O_l` masks for BOTH `W6` masked X4/X5 pairs (`lo` and `hi`), written into
    /// `main_cells` BEFORE `commit_oracle_root` so every mask binds under `main_root`.
    #[derive(Clone, Debug)]
    pub struct ExpLsMasks {
        pub plan: ExpLsSlotPlan,
        pub lo: ExpLsPairMasks,
        pub hi: ExpLsPairMasks,
    }

    fn c3_from_words(w: [u64; 3]) -> C3 {
        C3::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).unwrap()
    }

    fn eval_poly_c3(cs: &[C3], x: C3) -> C3 {
        let mut acc = C3::zero();
        let mut pw = C3::one();
        for &c in cs {
            acc += c * pw;
            pw *= x;
        }
        acc
    }

    /// Deterministically derive `ExpLsPairMasks` for an arbitrary `ExpLsPairSlotPlan` without
    /// allocating a full oracle-1 main cell buffer (used by deep-tree `d >= 22` W6 tests).
    pub fn derive_exp_ls_pair_masks_for_plan(
        p: &ExpLsPairSlotPlan,
        seed: &[u8; 32],
        tag: &[u8],
    ) -> ExpLsPairMasks {
        let mut ctr = 1u64;
        let mut next_u = || -> C3 {
            let w = draw_v6_e3_mask_word(seed, tag, 0, 0, 0, ctr);
            ctr += 1;
            c3_from_words(w)
        };
        let c_blind = next_u();
        let d_w = {
            let v = next_u();
            if v.is_zero() { C3::one() } else { v }
        };
        let d_t = {
            let v = next_u();
            if v.is_zero() { C3::one() } else { v }
        };
        let w_rag_a_u = [next_u(), next_u(), next_u()];
        let w_rag_a_m = [next_u(), next_u(), next_u(), next_u(), next_u()];
        let w_rag_b_u = [next_u(), next_u(), next_u()];
        let w_rag_b_m = [next_u(), next_u(), next_u(), next_u(), next_u()];
        let w_split_u = (0..p.w_split_rb.len()).map(|_| [next_u(), next_u(), next_u(), next_u()]).collect();
        let w_split_m = (0..p.w_split_rb.len()).map(|_| [next_u(), next_u(), next_u(), next_u(), next_u()]).collect();
        let mut w_deep_u = Vec::with_capacity(p.wit_groups.len());
        let mut w_deep_m = Vec::with_capacity(p.wit_groups.len());
        for wg in &p.wit_groups {
            let mut gu = Vec::with_capacity(wg.total_depth);
            let mut gm = Vec::with_capacity(wg.total_depth);
            for idx in 0..wg.total_depth {
                let j = idx + 1;
                gu.push([next_u(), next_u(), next_u(), next_u()]);
                let mut degs = vec![3usize; j];
                degs[j - 1] = 4;
                gm.push(degs.iter().map(|&d| (0..=d).map(|_| next_u()).collect()).collect());
            }
            w_deep_u.push(gu);
            w_deep_m.push(gm);
        }
        let t_rag_a_u = [next_u(), next_u(), next_u()];
        let t_rag_a_m = [next_u(), next_u(), next_u(), next_u(), next_u()];
        let t_rag_b_u = [next_u(), next_u(), next_u()];
        let t_rag_b_m = [next_u(), next_u(), next_u(), next_u(), next_u()];
        let mut t_deep_u = Vec::with_capacity(p.tab_depth);
        let mut t_deep_m = Vec::with_capacity(p.tab_depth);
        for idx in 0..p.tab_depth {
            let j = idx + 1;
            t_deep_u.push([next_u(), next_u(), next_u(), next_u()]);
            let mut degs = vec![3usize; j];
            degs[j - 1] = 4;
            t_deep_m.push(degs.iter().map(|&d| (0..=d).map(|_| next_u()).collect()).collect());
        }
        ExpLsPairMasks {
            c_blind,
            d_w,
            d_t,
            w_rag_a_u,
            w_rag_a_m,
            w_rag_b_u,
            w_rag_b_m,
            w_split_u,
            w_split_m,
            w_deep_u,
            w_deep_m,
            t_rag_a_u,
            t_rag_a_m,
            t_rag_b_u,
            t_rag_b_m,
            t_deep_u,
            t_deep_m,
        }
    }

    /// Deterministically derive ALL `W6` masked X4/X5 `R-B` and `R-S` masks from `(seed_c2p, layer)`
    /// and write them into `main_cells` (BEFORE committing `main_root`).
    pub fn write_exp_ls_masks_to_main(
        ex: &ExpLayer,
        heads: usize,
        log_n: u32,
        layer: u32,
        seed_c2p: &[u8; 32],
        main_cells: &mut [GfF],
    ) -> ExpLsMasks {
        let plan = ExpLsSlotPlan::build(ex, heads).expect("ExpLsSlotPlan::build");
        let mut ctr = 1u64;
        let mut next_u = |tag: &[u8]| -> C3 {
            let w = draw_v6_e3_mask_word(seed_c2p, tag, layer, 0, 0, ctr);
            ctr += 1;
            c3_from_words(w)
        };
        let mut build_pair = |p: &ExpLsPairSlotPlan, tag: &[u8]| -> ExpLsPairMasks {
            let c_blind = next_u(tag);
            let d_w = {
                let v = next_u(tag);
                if v.is_zero() { C3::one() } else { v }
            };
            let d_t = {
                let v = next_u(tag);
                if v.is_zero() { C3::one() } else { v }
            };
            write_rs_scalar(main_cells, log_n, p.q_c, c_blind);
            write_rs_scalar(main_cells, log_n, p.q_dw, d_w);
            write_rs_scalar(main_cells, log_n, p.q_dt, d_t);

            let w_rag_a_u = [next_u(tag), next_u(tag), next_u(tag)];
            let w_rag_a_m = [next_u(tag), next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
            for h in 0..3 {
                write_rs_scalar(main_cells, log_n, p.w_rag_a_q[h], w_rag_a_u[h]);
            }
            write_rb_round_masks(main_cells, log_n, p.w_rag_a_rb, &[4], &[w_rag_a_m.to_vec()]);

            let w_rag_b_u = [next_u(tag), next_u(tag), next_u(tag)];
            let w_rag_b_m = [next_u(tag), next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
            for h in 0..3 {
                write_rs_scalar(main_cells, log_n, p.w_rag_b_q[h], w_rag_b_u[h]);
            }
            write_rb_round_masks(main_cells, log_n, p.w_rag_b_rb, &[4], &[w_rag_b_m.to_vec()]);

            let mut w_split_u = Vec::with_capacity(p.w_split_rb.len());
            let mut w_split_m = Vec::with_capacity(p.w_split_rb.len());
            for s in 0..p.w_split_rb.len() {
                let su = [next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
                let sm = [next_u(tag), next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
                for h in 0..4 {
                    write_rs_scalar(main_cells, log_n, p.w_split_q[s][h], su[h]);
                }
                write_rb_round_masks(main_cells, log_n, p.w_split_rb[s], &[4], &[sm.to_vec()]);
                w_split_u.push(su);
                w_split_m.push(sm);
            }

            let mut w_deep_u = Vec::with_capacity(p.wit_groups.len());
            let mut w_deep_m = Vec::with_capacity(p.wit_groups.len());
            for (g, wg) in p.wit_groups.iter().enumerate() {
                let mut gu = Vec::with_capacity(wg.total_depth);
                let mut gm = Vec::with_capacity(wg.total_depth);
                for idx in 0..wg.total_depth {
                    let j = idx + 1;
                    let du = [next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
                    for h in 0..4 {
                        write_rs_scalar(main_cells, log_n, p.w_deep_q[g][idx][h], du[h]);
                    }
                    let mut degs = vec![3usize; j];
                    degs[j - 1] = 4;
                    let dm: Vec<Vec<C3>> = degs
                        .iter()
                        .map(|&d| (0..=d).map(|_| next_u(tag)).collect())
                        .collect();
                    write_rb_round_masks(main_cells, log_n, p.w_deep_rb[g][idx], &degs, &dm);
                    gu.push(du);
                    gm.push(dm);
                }
                w_deep_u.push(gu);
                w_deep_m.push(gm);
            }

            let t_rag_a_u = [next_u(tag), next_u(tag), next_u(tag)];
            let t_rag_a_m = [next_u(tag), next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
            for h in 0..3 {
                write_rs_scalar(main_cells, log_n, p.t_rag_a_q[h], t_rag_a_u[h]);
            }
            write_rb_round_masks(main_cells, log_n, p.t_rag_a_rb, &[4], &[t_rag_a_m.to_vec()]);

            let t_rag_b_u = [next_u(tag), next_u(tag), next_u(tag)];
            let t_rag_b_m = [next_u(tag), next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
            for h in 0..3 {
                write_rs_scalar(main_cells, log_n, p.t_rag_b_q[h], t_rag_b_u[h]);
            }
            write_rb_round_masks(main_cells, log_n, p.t_rag_b_rb, &[4], &[t_rag_b_m.to_vec()]);

            let mut t_deep_u = Vec::with_capacity(p.tab_depth);
            let mut t_deep_m = Vec::with_capacity(p.tab_depth);
            for idx in 0..p.tab_depth {
                let j = idx + 1;
                let du = [next_u(tag), next_u(tag), next_u(tag), next_u(tag)];
                for h in 0..4 {
                    write_rs_scalar(main_cells, log_n, p.t_deep_q[idx][h], du[h]);
                }
                let mut degs = vec![3usize; j];
                degs[j - 1] = 4;
                let dm: Vec<Vec<C3>> = degs
                    .iter()
                    .map(|&d| (0..=d).map(|_| next_u(tag)).collect())
                    .collect();
                write_rb_round_masks(main_cells, log_n, p.t_deep_rb[idx], &degs, &dm);
                t_deep_u.push(du);
                t_deep_m.push(dm);
            }

            ExpLsPairMasks {
                c_blind,
                d_w,
                d_t,
                w_rag_a_u,
                w_rag_a_m,
                w_rag_b_u,
                w_rag_b_m,
                w_split_u,
                w_split_m,
                w_deep_u,
                w_deep_m,
                t_rag_a_u,
                t_rag_a_m,
                t_rag_b_u,
                t_rag_b_m,
                t_deep_u,
                t_deep_m,
            }
        };
        let lo = build_pair(&plan.lo, b"v6-ls-lo");
        let hi = build_pair(&plan.hi, b"v6-ls-hi");
        ExpLsMasks { plan, lo, hi }
    }

    fn build_padded_ft_layers(p_real: &[C3], q_real: &[C3], depth: usize) -> (Vec<Vec<C3>>, Vec<Vec<C3>>) {
        let n = 1usize << depth;
        assert_eq!(p_real.len(), n);
        assert_eq!(q_real.len(), n);
        let mut p_layers = vec![Vec::new(); depth + 1];
        let mut q_layers = vec![Vec::new(); depth + 1];
        let mut pl = Vec::with_capacity(2 * n);
        let mut ql = Vec::with_capacity(2 * n);
        pl.extend_from_slice(p_real);
        pl.resize(2 * n, C3::zero());
        ql.extend_from_slice(q_real);
        ql.resize(2 * n, C3::one());
        p_layers[depth] = pl;
        q_layers[depth] = ql;
        for lv in (0..depth).rev() {
            let m_len = 1usize << (lv + 1);
            let mut np = Vec::with_capacity(m_len);
            let mut nq = Vec::with_capacity(m_len);
            for m in 0..m_len {
                let p0 = p_layers[lv + 1][2 * m];
                let q0 = q_layers[lv + 1][2 * m];
                let p1 = p_layers[lv + 1][2 * m + 1];
                let q1 = q_layers[lv + 1][2 * m + 1];
                np.push(p0 * q1 + p1 * q0);
                nq.push(q0 * q1);
            }
            p_layers[lv] = np;
            q_layers[lv] = nq;
        }
        (p_layers, q_layers)
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_ls_ragged<F: FsChain>(
        is_b: bool,
        z_in: C3,
        v0: C3,
        v1: C3,
        v2: C3,
        prev_off_p: C3,
        prev_off_q: C3,
        u: &[C3; 3],
        m: &[C3; 5],
        ch: &mut F,
    ) -> (ExpLsRaggedLevel<C3>, C3, C3) {
        let one = C3::one();
        let lam = C3::challenge(ch, FT_STACK_LAM);
        let mu_t = (one - z_in) * eval_poly_c3(m, C3::zero()) + z_in * eval_poly_c3(m, one);
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = C3::challenge(ch, MSC_EPS);
        let off_in = prev_off_p + lam * prev_off_q;
        let pad2 = if is_b { C3::zero() } else { one };
        let mut round = [C3::zero(); 4];
        for (slot, y_u64) in [0u64, 2, 3, 4].into_iter().enumerate() {
            let y = C3::from(y_u64);
            let kap = y * (one - y);
            let c0 = (one - y) * v0 + kap * u[0];
            let c1 = (one - y) * v1 + y + kap * u[1];
            let c2 = (one - y) * v2 + y * pad2 + kap * u[2];
            let rel = if is_b { c0 + c2 * c1 + lam * c1 } else { (c0 + lam * c1) * c2 };
            round[slot] = eps * (rel + off_in) + eval_poly_c3(m, y);
        }
        absorb_ext(ch, SC_ROUND, &round);
        let rho = C3::challenge(ch, SC_CH);
        let kap = rho * (one - rho);
        let children = [
            (one - rho) * v0 + kap * u[0],
            (one - rho) * v1 + rho + kap * u[1],
            (one - rho) * v2 + rho * pad2 + kap * u[2],
        ];
        absorb_ext(ch, FT_CHILDREN, &children);
        (ExpLsRaggedLevel { mu_t, round, children }, rho, kap)
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_ls_split<F: FsChain>(
        z_in: C3,
        p_left: C3,
        q_left: C3,
        p_right: C3,
        q_right: C3,
        prev_off_p: C3,
        prev_off_q: C3,
        u: &[C3; 4],
        m: &[C3; 5],
        ch: &mut F,
    ) -> (ExpLsSplitLevel<C3>, C3, C3) {
        let one = C3::one();
        let lam = C3::challenge(ch, FT_STACK_LAM);
        let mu_t = (one - z_in) * eval_poly_c3(m, C3::zero()) + z_in * eval_poly_c3(m, one);
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = C3::challenge(ch, MSC_EPS);
        let off_in = prev_off_p + lam * prev_off_q;
        let mut round = [C3::zero(); 4];
        for (slot, y_u64) in [0u64, 2, 3, 4].into_iter().enumerate() {
            let y = C3::from(y_u64);
            let kap = y * (one - y);
            let a0 = (one - y) * p_left + kap * u[0];
            let b0 = (one - y) * q_left + y + kap * u[1];
            let a1 = (one - y) * p_right + kap * u[2];
            let b1 = (one - y) * q_right + y + kap * u[3];
            round[slot] = eps * (a0 * b1 + a1 * b0 + lam * b0 * b1 + off_in) + eval_poly_c3(m, y);
        }
        absorb_ext(ch, SC_ROUND, &round);
        let r = C3::challenge(ch, SC_CH);
        let kap = r * (one - r);
        let children = [
            (one - r) * p_left + kap * u[0],
            (one - r) * q_left + r + kap * u[1],
            (one - r) * p_right + kap * u[2],
            (one - r) * q_right + r + kap * u[3],
        ];
        absorb_ext(ch, FT_CHILDREN, &children);
        (ExpLsSplitLevel { mu_t, round, children }, r, kap)
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_ls_deep_subtree<F: FsChain>(
        depth: usize,
        p_layers: &[Vec<C3>],
        q_layers: &[Vec<C3>],
        z_init: C3,
        mut prev_off_p: C3,
        mut prev_off_q: C3,
        us: &[[C3; 4]],
        ms: &[Vec<Vec<C3>>],
        ch: &mut F,
    ) -> Vec<ExpLsDeepLevel<C3>> {
        let one = C3::one();
        let mut z = vec![z_init];
        let mut deep = Vec::with_capacity(depth);
        for idx in 0..depth {
            let j = idx + 1;
            let lam = C3::challenge(ch, FT_STACK_LAM);
            let ud = &us[idx];
            let m_polys = &ms[idx];
            let off_in = prev_off_p + lam * prev_off_q;

            let mut suffix_m = vec![C3::zero(); j + 1];
            for i in (0..j).rev() {
                suffix_m[i] = suffix_m[i + 1]
                    + (one - z[i]) * eval_poly_c3(&m_polys[i], C3::zero())
                    + z[i] * eval_poly_c3(&m_polys[i], one);
            }
            let mu_t = suffix_m[0];
            absorb_ext(ch, MSC_MU_T, &[mu_t]);
            let eps = C3::challenge(ch, MSC_EPS);

            let n_par = 1usize << j;
            let mut p0 = Vec::with_capacity(n_par);
            let mut q0 = Vec::with_capacity(n_par);
            let mut p1 = Vec::with_capacity(n_par);
            let mut q1 = Vec::with_capacity(n_par);
            for m in 0..n_par {
                p0.push(p_layers[idx + 1][2 * m]);
                q0.push(q_layers[idx + 1][2 * m]);
                p1.push(p_layers[idx + 1][2 * m + 1]);
                q1.push(q_layers[idx + 1][2 * m + 1]);
            }

            let mut rounds_mid = Vec::with_capacity(j - 1);
            let mut round_last = [C3::zero(); 4];
            let mut y = Vec::with_capacity(j);
            let mut prefix_m = C3::zero();

            for i in 0..j {
                let is_last = i + 1 == j;
                let w = eq_table(&z[i + 1..]);
                let pairs = p0.len() / 2;
                let xs: &[u64] = if is_last { &[0, 2, 3, 4] } else { &[0, 2, 3] };
                let mut msg = Vec::with_capacity(xs.len());
                for &x_u64 in xs {
                    let x = C3::from(x_u64);
                    let kap = x * (one - x);
                    let mut s_val = C3::zero();
                    for m in 0..pairs {
                        let mut a0 = (one - x) * p0[2 * m] + x * p0[2 * m + 1];
                        let mut b0 = (one - x) * q0[2 * m] + x * q0[2 * m + 1];
                        let mut a1 = (one - x) * p1[2 * m] + x * p1[2 * m + 1];
                        let mut b1 = (one - x) * q1[2 * m] + x * q1[2 * m + 1];
                        if is_last {
                            a0 += kap * ud[0];
                            b0 += kap * ud[1];
                            a1 += kap * ud[2];
                            b1 += kap * ud[3];
                        }
                        s_val += w[m] * (a0 * b1 + a1 * b0 + lam * b0 * b1);
                    }
                    msg.push(eps * (s_val + off_in) + prefix_m + eval_poly_c3(&m_polys[i], x) + suffix_m[i + 1]);
                }
                absorb_ext(ch, SC_ROUND, &msg);
                let r = C3::challenge(ch, SC_CH);
                y.push(r);
                prefix_m += eval_poly_c3(&m_polys[i], r);
                if is_last {
                    round_last = [msg[0], msg[1], msg[2], msg[3]];
                } else {
                    rounds_mid.push([msg[0], msg[1], msg[2]]);
                }
                let mut np0 = Vec::with_capacity(pairs);
                let mut nq0 = Vec::with_capacity(pairs);
                let mut np1 = Vec::with_capacity(pairs);
                let mut nq1 = Vec::with_capacity(pairs);
                for m in 0..pairs {
                    np0.push((one - r) * p0[2 * m] + r * p0[2 * m + 1]);
                    nq0.push((one - r) * q0[2 * m] + r * q0[2 * m + 1]);
                    np1.push((one - r) * p1[2 * m] + r * p1[2 * m + 1]);
                    nq1.push((one - r) * q1[2 * m] + r * q1[2 * m + 1]);
                }
                p0 = np0;
                q0 = nq0;
                p1 = np1;
                q1 = nq1;
            }
            let kap = y[j - 1] * (one - y[j - 1]);
            let children = [
                p0[0] + kap * ud[0],
                q0[0] + kap * ud[1],
                p1[0] + kap * ud[2],
                q1[0] + kap * ud[3],
            ];
            absorb_ext(ch, FT_CHILDREN, &children);
            let xi = C3::challenge(ch, FT_LAYER);
            let mut zn = Vec::with_capacity(j + 1);
            zn.push(xi);
            zn.extend_from_slice(&y);
            z = zn;
            prev_off_p = kap * ((one - xi) * ud[0] + xi * ud[2]);
            prev_off_q = kap * ((one - xi) * ud[1] + xi * ud[3]);
            deep.push(ExpLsDeepLevel { mu_t, rounds_mid, round_last, children });
        }
        deep
    }

    /// Real CPU reference prover for one `W6` masked X4/X5 LogUp* pair (`lo` or `hi`).
    #[allow(clippy::too_many_arguments)]
    pub fn prove_exp_ls_pair_masked<F: FsChain>(
        plan: &ExpLsPairSlotPlan,
        masks: &ExpLsPairMasks,
        nb: usize,
        wit: &LayerWit,
        eq_rhos: &[Vec<C3>],
        beta: &[C3],
        y_vec: &[C3],
        gamma_ls: C3,
        ch: &mut F,
    ) -> ExpLsPairMaskedProof<C3> {
        let g_cnt = plan.wit_groups.len();
        let mut grp_layers: Vec<(Vec<Vec<C3>>, Vec<Vec<C3>>)> = Vec::with_capacity(g_cnt);
        let mut grp_roots: Vec<(C3, C3)> = Vec::with_capacity(g_cnt);
        for wg in &plan.wit_groups {
            let n_leaves = 1usize << wg.total_depth;
            let mut p_real = vec![C3::zero(); n_leaves];
            let mut q_real = vec![C3::one(); n_leaves];
            for (t, &(head, block)) in wg.pairs.iter().enumerate() {
                let j = head * nb + block;
                let b_wt = beta[j];
                let eq_r = &eq_rhos[j];
                let col = if plan.hi {
                    &wit.blocks[head][block].hi
                } else {
                    &wit.blocks[head][block].lo
                };
                for x in 0..(1usize << wg.leaf_depth) {
                    let idx = (t << wg.leaf_depth) | x;
                    p_real[idx] = b_wt * eq_r[x];
                    q_real[idx] = gamma_ls - C3::from(col[x]);
                }
            }
            let (pl, ql) = build_padded_ft_layers(&p_real, &q_real, wg.total_depth);
            grp_roots.push((pl[0][0], ql[0][0]));
            grp_layers.push((pl, ql));
        }

        // Right-leaning suffix sums `(P_{s..G}, Q_{s..G})`.
        let mut suf_p = vec![C3::zero(); g_cnt];
        let mut suf_q = vec![C3::one(); g_cnt];
        suf_p[g_cnt - 1] = grp_roots[g_cnt - 1].0;
        suf_q[g_cnt - 1] = grp_roots[g_cnt - 1].1;
        for s in (0..g_cnt - 1).rev() {
            let (pl, ql) = grp_roots[s];
            let (pr, qr) = (suf_p[s + 1], suf_q[s + 1]);
            suf_p[s] = pl * qr + pr * ql;
            suf_q[s] = ql * qr;
        }
        let (p_w, q_w) = (suf_p[0], suf_q[0]);

        // Table side layers.
        let t_p_real = y_vec.to_vec();
        let t_q_real: Vec<C3> = (0..y_vec.len()).map(|c| gamma_ls - C3::from(c as u64)).collect();
        let (t_pl, t_ql) = build_padded_ft_layers(&t_p_real, &t_q_real, plan.tab_depth);
        let (p_t, q_t) = (t_pl[0][0], t_ql[0][0]);

        let c_b = masks.c_blind;
        let w_unit_root = [(p_w + c_b * q_w) * masks.d_w, q_w * masks.d_w];
        let t_unit_root = [(p_t + c_b * q_t) * masks.d_t, q_t * masks.d_t];

        // Witness side transcript: unit_root -> rag_a -> rag_b -> splits -> deep groups.
        absorb_ext(ch, FT_ROOTS, &w_unit_root);
        let zeta0_w = C3::challenge(ch, FT_STACK);
        let (w_rag_a, rho_a_w, kap_a_w) = prove_ls_ragged(
            false,
            zeta0_w,
            p_w + c_b * q_w,
            q_w,
            masks.d_w,
            C3::zero(),
            C3::zero(),
            &masks.w_rag_a_u,
            &masks.w_rag_a_m,
            ch,
        );
        let (w_rag_b, rho_b_w, kap_b_w) = prove_ls_ragged(
            true,
            rho_a_w,
            p_w,
            q_w,
            c_b,
            kap_a_w * masks.w_rag_a_u[0],
            kap_a_w * masks.w_rag_a_u[1],
            &masks.w_rag_b_u,
            &masks.w_rag_b_m,
            ch,
        );

        let mut cur_z = rho_b_w;
        let mut cur_off_p = kap_b_w * masks.w_rag_b_u[0];
        let mut cur_off_q = kap_b_w * masks.w_rag_b_u[1];
        let mut splits = Vec::with_capacity(g_cnt.saturating_sub(1));
        let mut groups = Vec::with_capacity(g_cnt);
        for (g, wg) in plan.wit_groups.iter().enumerate() {
            let (gz, goff_p, goff_q) = if g + 1 < g_cnt {
                let (sp, r_s, kap_s) = prove_ls_split(
                    cur_z,
                    grp_roots[g].0,
                    grp_roots[g].1,
                    suf_p[g + 1],
                    suf_q[g + 1],
                    cur_off_p,
                    cur_off_q,
                    &masks.w_split_u[g],
                    &masks.w_split_m[g],
                    ch,
                );
                splits.push(sp);
                let su = &masks.w_split_u[g];
                cur_z = r_s;
                cur_off_p = kap_s * su[2];
                cur_off_q = kap_s * su[3];
                (r_s, kap_s * su[0], kap_s * su[1])
            } else {
                (cur_z, cur_off_p, cur_off_q)
            };
            let deep_g = prove_ls_deep_subtree(
                wg.total_depth,
                &grp_layers[g].0,
                &grp_layers[g].1,
                gz,
                goff_p,
                goff_q,
                &masks.w_deep_u[g],
                &masks.w_deep_m[g],
                ch,
            );
            groups.push(deep_g);
        }

        // Table side transcript: unit_root -> rag_a -> rag_b -> deep.
        absorb_ext(ch, FT_ROOTS, &t_unit_root);
        let zeta0_t = C3::challenge(ch, FT_STACK);
        let (t_rag_a, rho_a_t, kap_a_t) = prove_ls_ragged(
            false,
            zeta0_t,
            p_t + c_b * q_t,
            q_t,
            masks.d_t,
            C3::zero(),
            C3::zero(),
            &masks.t_rag_a_u,
            &masks.t_rag_a_m,
            ch,
        );
        let (t_rag_b, rho_b_t, kap_b_t) = prove_ls_ragged(
            true,
            rho_a_t,
            p_t,
            q_t,
            c_b,
            kap_a_t * masks.t_rag_a_u[0],
            kap_a_t * masks.t_rag_a_u[1],
            &masks.t_rag_b_u,
            &masks.t_rag_b_m,
            ch,
        );
        let t_deep = prove_ls_deep_subtree(
            plan.tab_depth,
            &t_pl,
            &t_ql,
            rho_b_t,
            kap_b_t * masks.t_rag_b_u[0],
            kap_b_t * masks.t_rag_b_u[1],
            &masks.t_deep_u,
            &masks.t_deep_m,
            ch,
        );

        ExpLsPairMaskedProof {
            wit: ExpLsWitMaskedProof {
                unit_root: w_unit_root,
                rag_a: w_rag_a,
                rag_b: w_rag_b,
                splits,
                groups,
            },
            tab: ExpLsTabMaskedProof {
                unit_root: t_unit_root,
                rag_a: t_rag_a,
                rag_b: t_rag_b,
                deep: t_deep,
            },
        }
    }

    /// Real CPU reference prover for the full `0xF6` exp epilogue (`ExpEpiV6Proof<C3>`):
    /// 1. X2: draw `beta_lo`, `beta_hi` (`LS_BATCH`); build full `YLo` and `YHi` into `exp_y_cells`.
    /// 2. X3: commit oracle 3 (`y_root` via salted C2' `commit_oracle_root`) and absorb `LS_ROOT`
    ///    BEFORE `LS_GAMMA` and BEFORE any X7 challenges.
    /// 3. X4/X5: prove `W6` masked LogUp* fraction-tree pairs tying `YLo`/`YHi` to `ExpBlock.lo`/`hi`.
    /// 4. X7: prove masked degree-2 `TabExp` sum-check.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_exp_epi_v6_ref<F: FsChain>(
        ex: &ExpLayer,
        heads: usize,
        layer: u32,
        map: &LayerMap,
        log_n: u32,
        wit: &LayerWit,
        rhos: &[Vec<Vec<C3>>],
        atom_masks: &[Vec<[C3; 6]>],
        tab_round_masks: &[Vec<C3>],
        ls_masks: &ExpLsMasks,
        main_cells: &mut [GfF],
        exp_y_cells: &mut [GfF],
        exp_y_log_n: u32,
        exp_y_log_m: u32,
        seed_c2p: &[u8; 32],
        ch: &mut F,
    ) -> ExpEpiV6Proof<C3> {
        let blks = ex.blocks();
        let nb = blks.len();
        let total = heads * nb;
        let lb = ex.lb as usize;
        let hb = ex.hb as usize;
        let one = C3::one();

        let tab_fstart = tab_rb_frame_start(ex, heads).unwrap();
        let tab_degs = vec![2usize; lb];
        write_rb_round_masks(main_cells, log_n, tab_fstart, &tab_degs, tab_round_masks);

        // 1. X2: draw both beta_lo and beta_hi, then build FULL YLo and YHi tables.
        let beta_all: Vec<C3> = challenges(ch, LS_BATCH, 2 * total);
        let beta_lo: Vec<C3> = (0..total).map(|j| beta_all[2 * j]).collect();
        let beta_hi: Vec<C3> = (0..total).map(|j| beta_all[2 * j + 1]).collect();

        let mut y_lo = vec![C3::zero(); 1usize << lb];
        let mut y_hi = vec![C3::zero(); 1usize << hb];
        let mut eq_rhos = Vec::with_capacity(total);
        let mut mask_a_sum = C3::zero();
        for h in 0..heads {
            for b in 0..nb {
                let idx = h * nb + b;
                let rho = &rhos[h][b];
                let eq_r = eq_table(rho);
                let bw = &wit.blocks[h][b];
                for (i, &lv) in bw.lo.iter().enumerate() {
                    y_lo[lv as usize] += beta_lo[idx] * eq_r[i];
                }
                for (i, &hv) in bw.hi.iter().enumerate() {
                    y_hi[hv as usize] += beta_hi[idx] * eq_r[i];
                }
                let r_idx = e3_atom_round_indices(rho.len()).unwrap();
                let r_a = rho[r_idx[3]];
                let kap_a = r_a * (one - r_a);
                mask_a_sum += beta_lo[idx] * kap_a * atom_masks[h][b][3];
                eq_rhos.push(eq_r);
            }
        }
        // Write YLo and YHi's 3 GF(p) coordinate columns to oracle 3 (exp_y_cells).
        for c in 0..3usize {
            let sl = map.exp_y.find(CommitId::YLo, c).unwrap();
            let off = sl.offset as usize;
            for (k, v) in y_lo.iter().enumerate() {
                exp_y_cells[off + k] = GfF::reduce(b_u64(v.coords()[c]));
            }
        }
        for c in 0..3usize {
            let sl = map.exp_y.find(CommitId::YHi, c).unwrap();
            let off = sl.offset as usize;
            for (k, v) in y_hi.iter().enumerate() {
                exp_y_cells[off + k] = GfF::reduce(b_u64(v.coords()[c]));
            }
        }

        // 2. X3: commit oracle 3 (salted C2' root matching prove_layer_lin) and absorb LS_ROOT
        //    BEFORE LS_GAMMA and BEFORE any masked X7 challenges!
        let y_root = commit_oracle_root(
            &SETTLED,
            &CommitIn {
                log_n: exp_y_log_n,
                log_m: exp_y_log_m,
                layer,
                oracle: ORACLE_LAYER_EXP_Y_ID,
                mode: MODE_H1K3E,
                cells: exp_y_cells.to_vec(),
            },
            seed_c2p,
        );
        if !crate::fasr_next::exp::exp_epi_x3_root_off() {
            ch.absorb(LS_ROOT, &y_root);
        }

        // 3. X4/X5: prove W6 masked LogUp* fraction-tree pairs tying YLo/YHi to ExpBlock lo/hi.
        let gamma_ls = C3::challenge(ch, LS_GAMMA);
        prove_exp_epi_v6_ref_tail(
            ex,
            heads,
            wit,
            &eq_rhos,
            &beta_lo,
            &beta_hi,
            &y_lo,
            &y_hi,
            mask_a_sum,
            y_root,
            gamma_ls,
            tab_round_masks,
            ls_masks,
            ch,
        )
    }

    /// B1 unified `R-ORDER` CPU reference epilogue tail taking pre-drawn `(beta_lo, beta_hi,
    /// gamma_ls, y_root)` from `LayerP::finish` with ZERO duplicate `LS_BATCH`/`LS_ROOT`/`LS_GAMMA`
    /// draws.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_exp_epi_v6_ref_tail<F: FsChain>(
        ex: &ExpLayer,
        heads: usize,
        wit: &LayerWit,
        eq_rhos: &[Vec<C3>],
        beta_lo: &[C3],
        beta_hi: &[C3],
        y_lo: &[C3],
        y_hi: &[C3],
        mask_a_sum: C3,
        y_root: [u8; 32],
        gamma_ls: C3,
        tab_round_masks: &[Vec<C3>],
        ls_masks: &ExpLsMasks,
        ch: &mut F,
    ) -> ExpEpiV6Proof<C3> {
        let _ = heads;
        let nb = ex.blocks().len();
        let lb = ex.lb as usize;
        let one = C3::one();
        let ls_lo = Some(prove_exp_ls_pair_masked(
            &ls_masks.plan.lo,
            &ls_masks.lo,
            nb,
            wit,
            eq_rhos,
            beta_lo,
            y_lo,
            gamma_ls,
            ch,
        ));
        let ls_hi = Some(prove_exp_ls_pair_masked(
            &ls_masks.plan.hi,
            &ls_masks.hi,
            nb,
            wit,
            eq_rhos,
            beta_hi,
            y_hi,
            gamma_ls,
            ch,
        ));

        // 4. X7: masked degree-2 TabExp sum-check over lb variables.
        let tab_mu_t = additive_mask_sum(tab_round_masks);
        absorb_ext(ch, MSC_MU_T, &[tab_mu_t]);
        let eps_tab = C3::challenge(ch, MSC_EPS);
        let const_shift = v6_e3_const_factor(eps_tab, ex.lb) * mask_a_sum;

        let mut tab_v: Vec<C3> = ex.tab.iter().map(|&v| C3::from(b_u64(v))).collect();
        let mut ylo_v = y_lo.to_vec();
        let mut tab_rounds = Vec::with_capacity(lb);
        let mut rho_t = Vec::with_capacity(lb);
        for j in 0..lb {
            let half = 1usize << (lb - 1 - j);
            let shift_contrib = const_shift * pow2::<C3>((lb - 1 - j) as i64);
            let mut msg = Vec::with_capacity(3);
            for tv in 0..=2usize {
                let t = C3::from(tv as u64);
                let one_m = one - t;
                let mut acc = C3::zero();
                for idx in 0..half {
                    let i0 = 2 * idx;
                    let i1 = i0 + 1;
                    let tb = one_m * tab_v[i0] + t * tab_v[i1];
                    let yl = one_m * ylo_v[i0] + t * ylo_v[i1];
                    acc += tb * yl;
                }
                let mask_v = additive_mask_round_val(tab_round_masks, &rho_t, j, t);
                msg.push(eps_tab * acc + shift_contrib + mask_v);
            }
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C3::challenge(ch, SC_CH);
            tab_rounds.push(msg);
            rho_t.push(r);
            tab_v = fold_vec(&tab_v, r);
            ylo_v = fold_vec(&ylo_v, r);
        }

        ExpEpiV6Proof { y_root, ls_lo, ls_hi, tab_mu_t, tab_rounds }
    }

    /// Build a toy `LayerMap` placing `ExpBlock(h, b)` and `Smax` after `reg.mask_end(shape)` in
    /// `oracle = 1` (`main_cells`, `log_n = 20`) and `YLo`/`YHi` in `oracle = 3` (`exp_y_cells`).
    pub fn build_toy_layer_map(
        ex: &ExpLayer,
        heads: usize,
        shape: &DenShape,
        reg: DenRegistry,
        log_n: u32,
    ) -> LayerMap {
        let align_up = |cur: u64, log_sz: u32| -> u64 {
            let sz = 1u64 << log_sz;
            (cur + sz - 1) & !(sz - 1)
        };
        let mut cur = reg.mask_end(shape) as u64;
        let mut main_slots = Vec::new();
        let blks = ex.blocks();
        for h in 0..heads {
            for (b, &(nr, nc, _)) in blks.iter().enumerate() {
                let n_b = (nr + nc) as u32;
                for col in 0..3usize {
                    cur = align_up(cur, n_b);
                    main_slots.push(ColSlot {
                        id: CommitId::ExpBlock(h, b),
                        slot: col,
                        offset: cur,
                        log_size: n_b,
                    });
                    cur += 1u64 << n_b;
                }
            }
        }
        let n_smax = (ex.log_s + ceil_log2(heads)) as u32;
        cur = align_up(cur, n_smax);
        main_slots.push(ColSlot { id: CommitId::Smax, slot: 0, offset: cur, log_size: n_smax });
        cur += 1u64 << n_smax;
        assert!(cur <= (1u64 << log_n) - 4096, "toy LayerMap exceeded oracle 1 data region");

        let mut y_cur = 0u64;
        let mut exp_y_slots = Vec::new();
        for c in 0..3usize {
            y_cur = align_up(y_cur, ex.lb);
            exp_y_slots.push(ColSlot { id: CommitId::YLo, slot: c, offset: y_cur, log_size: ex.lb });
            y_cur += 1u64 << ex.lb;
        }
        for c in 0..3usize {
            y_cur = align_up(y_cur, ex.hb);
            exp_y_slots.push(ColSlot { id: CommitId::YHi, slot: c, offset: y_cur, log_size: ex.hb });
            y_cur += 1u64 << ex.hb;
        }
        LayerMap {
            main: Commitment { slots: main_slots, cells: cur, log_n },
            cast_y: Commitment { slots: Vec::new(), cells: 0, log_n: 14 },
            exp_y: Commitment { slots: exp_y_slots, cells: y_cur, log_n: 14 },
        }
    }

    /// Write `ExpBlock(h, b)` (`lo`, `hi`, `att`) and `Smax` tables into `main_cells`.
    pub fn write_exp_wit_to_main(
        ex: &ExpLayer,
        heads: usize,
        map: &LayerMap,
        wit: &LayerWit,
        main_cells: &mut [GfF],
    ) {
        for h in 0..heads {
            for b in 0..ex.blocks().len() {
                let bw = &wit.blocks[h][b];
                for (col, vals) in [(0usize, &bw.lo), (1, &bw.hi), (2, &bw.att)] {
                    let sl = map.main.find(CommitId::ExpBlock(h, b), col).unwrap();
                    let off = sl.offset as usize;
                    for (i, &v) in vals.iter().enumerate() {
                        main_cells[off + i] = GfF::reduce(v);
                    }
                }
            }
        }
        let sm_sl = map.main.find(CommitId::Smax, 0).unwrap();
        let off = sm_sl.offset as usize;
        for (i, &v) in wit.smax.iter().enumerate() {
            main_cells[off + i] = GfF::reduce(v);
        }
    }

    /// Write Den columns `U, Ul, C` and Den pads/masks into `main_cells` at `reg`.
    pub fn write_den_to_main(
        shape: &DenShape,
        reg: DenRegistry,
        cols: &DenColumns,
        padcol: &[C3],
        mask_flat: &[C3],
        main_cells: &mut [GfF],
    ) {
        let n = shape.cells_per_slot();
        for (col, src) in [(DenCol::U, &cols.u), (DenCol::Ul, &cols.ul), (DenCol::C, &cols.c)] {
            let off = reg.offset(shape, col);
            for i in 0..n {
                main_cells[off + i] = GfF::reduce(src[i]);
            }
        }
        let pc = shape.pad_cells();
        for i in 0..pc {
            let v = if i < padcol.len() { padcol[i] } else { C3::zero() };
            let cs = v.coords();
            for t in 0..DEN_PAD_COORDS {
                main_cells[reg.pad_offset(shape, t) + i] = GfF::reduce(b_u64(cs[t]));
            }
        }
        let mc = shape.mask_cells();
        for i in 0..mc {
            let v = if i < mask_flat.len() { mask_flat[i] } else { C3::zero() };
            let cs = v.coords();
            for t in 0..DEN_PAD_COORDS {
                main_cells[reg.mask_offset(shape, t) + i] = GfF::reduce(b_u64(cs[t]));
            }
        }
    }

    /// Complete honest 1-layer fixture built with a real CPU reference prover, salted C2' oracle-1
    /// & oracle-3 roots (zero unsalted Den digests), real disjoint port lin claim, and real C2'
    /// `SETTLED` mode-7 hiding `prove_layer_lin` opening.
    pub struct HonestV6LayerFixture {
        pub layer: u32,
        pub log_n: u32,
        pub log_m: u32,
        pub shape: DenShape,
        pub reg: DenRegistry,
        pub ex: ExpLayer,
        pub map: LayerMap,
        pub out_frac: u32,
        pub wit: LayerWit,
        pub den_cols: DenColumns,
        pub main_root: [u8; 32],
        pub y_root: [u8; 32],
        pub av_claims: Vec<AvHeadClaim>,
        pub wire: V6LayerDenWire,
        pub port_lin: Vec<CvLinClaim>,
        pub port_items: Vec<TieItem>,
        pub expected_scores: Vec<Vec<EvalClaim<C3>>>,
        pub main_cells: Vec<GfF>,
        pub cast_y_cells: Vec<GfF>,
        pub exp_y_cells: Vec<GfF>,
        pub ls_masks: ExpLsMasks,
        pub e3_rhos: Vec<Vec<Vec<C3>>>,
        pub e3_atom_masks: Vec<Vec<[C3; 6]>>,
        pub tab_round_effs: Vec<Vec<C3>>,
        pub seed_c2p: [u8; 32],
        pub chain_seed: [u8; 32],
        pub c2p_proved: crate::fasr_next::c2p_verify::prover::ProvedEnd,
        pub c2p_st: crate::fasr_next::c2p_verify::Statement,
    }

    /// Build a complete, cryptographically honest exact-`0xF6` layer proof using caller-provided
    /// fresh proof seed `seed_c2p` (for both C2' salted Merkle trees and pad/mask PRFs), zero
    /// unsalted Den digests, real disjoint port lin claim, X3 `y_root`, X4/X5 LogUp*, and real
    /// `SETTLED` mode-7 `prove_layer_lin`.
    pub fn build_honest_v6_layer_fixture_with_seed(
        layer: u32,
        seed_c2p: [u8; 32],
        pad_seed: [u8; 32],
        mask_seed_base: [u8; 32],
        chain_seed: [u8; 32],
    ) -> HonestV6LayerFixture {
        build_honest_v6_layer_fixture_form(layer, seed_c2p, pad_seed, mask_seed_base, chain_seed, false)
    }

    /// The default honest fixture in DB closing form A1 (no DB prologue): Phase B of every head,
    /// then the [`v6_den_core`] order (DB closing on the null `Leaf` slots, bind, epilogue).
    pub fn build_honest_v6_layer_fixture_a1(layer: u32) -> HonestV6LayerFixture {
        build_honest_v6_layer_fixture_form(layer, [0x42u8; 32], [0x77u8; 32], [0x88u8; 32], [0x5Au8; 32], true)
    }

    /// [`build_honest_v6_layer_fixture_with_seed`] with the DB closing in form A1 (`a1`) or
    /// after the DB prologue.
    pub fn build_honest_v6_layer_fixture_form(
        layer: u32,
        seed_c2p: [u8; 32],
        pad_seed: [u8; 32],
        mask_seed_base: [u8; 32],
        chain_seed: [u8; 32],
        a1: bool,
    ) -> HonestV6LayerFixture {
        build_v6_layer_fixture_planted(layer, seed_c2p, pad_seed, mask_seed_base, chain_seed, a1, None)
            .unwrap_or_else(|e| panic!("honest v6 layer fixture: {e}"))
    }

    /// A planted defect of the form A1 pad column (S9 F-IDXb, F-IDXc).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum A1PadPlant {
        /// Leaf pad cell 0 holds 1 (its null `Leaf` claim holds 0).
        Cell0One,
        /// The pad of claim `i` sits at cell `i - 3` (list position without the 3 `Leaf` slots);
        /// every claim value keeps the pad of its own index.
        PositionalHonest,
        /// As [`A1PadPlant::PositionalHonest`], and every claim value carries the pad of its cell
        /// (the shift forger).
        PositionalShift,
    }

    /// The pad column committed and the pads the claim values carry under `plant`.
    pub fn a1_planted_pads(pads: &[C3], plant: Option<A1PadPlant>) -> (Vec<C3>, Vec<C3>) {
        let shifted: Vec<C3> = (0..pads.len())
            .map(|x| {
                pads.get(x + zkml_verifier::db_commit::DEN_TREES)
                    .copied()
                    .unwrap_or_else(|| c3_from_seed(0xF1D0 + x as u64))
            })
            .collect();
        match plant {
            None => (pads.to_vec(), pads.to_vec()),
            Some(A1PadPlant::Cell0One) => {
                let mut col = pads.to_vec();
                col[0] = C3::from(1u64);
                (col, pads.to_vec())
            }
            Some(A1PadPlant::PositionalHonest) => (shifted, pads.to_vec()),
            Some(A1PadPlant::PositionalShift) => (shifted.clone(), shifted),
        }
    }

    pub fn a1_pad_plant_verdict(plant: A1PadPlant) -> Result<(), String> {
        build_v6_layer_fixture_planted(0, [0x42u8; 32], [0x77u8; 32], [0x88u8; 32], [0x5Au8; 32], true, Some(plant))
            .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_v6_layer_fixture_planted(
        layer: u32,
        seed_c2p: [u8; 32],
        pad_seed: [u8; 32],
        mask_seed_base: [u8; 32],
        chain_seed: [u8; 32],
        a1: bool,
        plant: Option<A1PadPlant>,
    ) -> Result<HonestV6LayerFixture, String> {
        assert!(a1 || plant.is_none(), "pad plants are form A1 only");
        use crate::fasr_next::c2p_verify::prover::{
            commit_oracle_root, layer_lin_on, prove_layer_lin, Cheat, CommitIn, Order,
        };
        use crate::fasr_next::c2p_verify::verify::{
            canonical_lin, FIELD_GF3, MODE_H1K3E, SETTLED,
        };
        use crate::fasr_next::c2p_verify::{Regime, Shape, Statement};

        let log_n = 20u32;
        let log_m = 1u32;
        let exp_y_log_n = 14u32;
        let exp_y_log_m = 1u32;
        let heads = 2usize;
        let log_s = 3usize;
        let depth = 1usize; // blocks: [(2, 2, 0), (2, 3, 4)] -> n_b = 4, 5
        let lb = 4u32;
        let hb = 4u32;
        let tab: Vec<B> = (0..(1usize << lb)).map(|i| B::from((i as u64) * 3 + 1)).collect();
        let ex = ExpLayer {
            log_s,
            depth,
            lb,
            hb,
            span: lb + hb - 1,
            frac: 12,
            max_d: MAX_D_CAP,
            tab: std::sync::Arc::from(tab),
            d: Vec::new(),
        };
        let shape = DenShape { log_s: log_s as u32, heads, e3_blocks: depth + 1 };
        let reg = DenRegistry { base: 1 << 19 };
        assert!(reg.mask_region_ok(&shape));
        let map = build_toy_layer_map(&ex, heads, &shape, reg, log_n);

        let wit = build_honest_layer_wit(&ex, heads);
        let d_rows: Vec<Vec<u64>> = wit
            .denoms
            .iter()
            .map(|h| h.iter().flatten().copied().collect())
            .collect();
        let den_cols = DenColumns::from_d(&shape, &d_rows).unwrap();
        let pads_vec: Vec<C3> = den_pads(&pad_seed, layer, &shape);
        let (col_pads, claim_pads) = a1_planted_pads(&pads_vec, plant);
        let mut mask_seed = mask_seed_base;
        mask_seed[0] ^= layer as u8;
        let mut db_cfg = ProveCfg {
            layer: layer as usize,
            mask_seed,
            ..ProveCfg::default()
        };

        let mut main_cells = vec![GfF::ZERO; 1 << log_n];
        let cast_y_cells = vec![GfF::ZERO; 1 << 14];
        let mut exp_y_cells = vec![GfF::ZERO; 1 << exp_y_log_n];
        write_exp_wit_to_main(&ex, heads, &map, &wit, &mut main_cells);

        let padcol: Vec<C3> = crate::den_stack::reference::pad_column(
            &shape,
            &col_pads,
            &db_cfg.mask_seed,
            db_cfg.layer,
            db_cfg.filler,
        );
        let db_mask_flat: Vec<C3> = crate::den_stack::reference::mask_coeffs::<C3>(
            &shape,
            &db_cfg.mask_seed,
            db_cfg.layer,
            db_cfg.mask,
        );
        write_den_to_main(&shape, reg, &den_cols, &padcol, &db_mask_flat, &mut main_cells);

        // Real disjoint port lin claim at R-S scalar group q = 0 (disjoint from Den/E3 q >= 6).
        let salt_u64 = u64::from_le_bytes(seed_c2p[0..8].try_into().unwrap());
        let (port_lin, port_items) =
            make_disjoint_port_lin(log_n, reg.base as u64, &mut main_cells, c3_from_seed(0x9000 ^ salt_u64));

        let nb = ex.blocks().len();
        let layer_pads = LayerPads::live_v6(layer, heads, nb - 1);
        let mut m_avs = Vec::with_capacity(heads);
        let mut pad_ms = Vec::with_capacity(heads);
        let mut atom_masks = Vec::with_capacity(heads);
        let mut round_masks = Vec::with_capacity(heads);
        for h in 0..heads {
            let m_av = c3_from_seed((0xA000 + (h as u64) * 100) ^ salt_u64);
            m_avs.push(m_av);
            write_rs_scalar(&mut main_cells, log_n, layer_pads.heads[h].m_av.q, m_av);
            let pms: Vec<C3> = (0..(nb - 1))
                .map(|j| c3_from_seed((0xB000 + (h as u64) * 100 + j as u64) ^ salt_u64))
                .collect();
            for (j, slot) in layer_pads.heads[h].pads.iter().enumerate() {
                write_rs_scalar(&mut main_cells, log_n, slot.q, pms[j]);
            }
            pad_ms.push(pms);
            let mut h_am = Vec::with_capacity(nb);
            let mut h_rm = Vec::with_capacity(nb);
            for (b, &(nr, nc, _)) in ex.blocks().iter().enumerate() {
                let n = nr + nc;
                let degs = e3_masked_round_degs(n);
                let am = [
                    c3_from_seed((0xC000 + ((h * nb + b) * 6) as u64) ^ salt_u64),
                    c3_from_seed((0xC000 + ((h * nb + b) * 6 + 1) as u64) ^ salt_u64),
                    c3_from_seed((0xC000 + ((h * nb + b) * 6 + 2) as u64) ^ salt_u64),
                    c3_from_seed((0xC000 + ((h * nb + b) * 6 + 3) as u64) ^ salt_u64),
                    c3_from_seed((0xC000 + ((h * nb + b) * 6 + 4) as u64) ^ salt_u64),
                    c3_from_seed((0xC000 + ((h * nb + b) * 6 + 5) as u64) ^ salt_u64),
                ];
                for k in 0..6 {
                    write_rs_scalar(&mut main_cells, log_n, e3_atom_home_q(h, b, k), am[k]);
                }
                let rm: Vec<Vec<C3>> = degs
                    .iter()
                    .enumerate()
                    .map(|(j, &d)| {
                        (0..=d)
                            .map(|e| c3_from_seed((0xD000 + ((h * nb + b) * 512 + j * 16 + e) as u64) ^ salt_u64))
                            .collect()
                    })
                    .collect();
                let fstart = e3_rb_frame_start(&ex, h, b).unwrap();
                write_rb_round_masks(&mut main_cells, log_n, fstart, &degs, &rm);
                h_am.push(am);
                h_rm.push(rm);
            }
            atom_masks.push(h_am);
            round_masks.push(h_rm);
        }
        let tab_rm: Vec<Vec<C3>> = (0..lb as usize)
            .map(|j| {
                (0..=2usize)
                    .map(|e| c3_from_seed((0xE000 + (j * 8 + e) as u64) ^ salt_u64))
                    .collect()
            })
            .collect();
        let tab_fstart = tab_rb_frame_start(&ex, heads).unwrap();
        write_rb_round_masks(&mut main_cells, log_n, tab_fstart, &vec![2usize; lb as usize], &tab_rm);
        // Commit ALL W6 masked X4/X5 R-B round masks and R-S scalar homes BEFORE main_root!
        let ls_masks = write_exp_ls_masks_to_main(&ex, heads, log_n, layer, &seed_c2p, &mut main_cells);

        // Compute the EXACT salted C2' oracle-1 commitment root before P2 (ZERO unsalted Den roots!).
        let main_root = commit_oracle_root(
            &SETTLED,
            &CommitIn {
                log_n,
                log_m,
                layer,
                oracle: ORACLE_LAYER_MAIN_ID,
                mode: MODE_H1K3E,
                cells: main_cells.clone(),
            },
            &seed_c2p,
        );

        // Run the SINGLE real layer transcript from DB prologue -> E3 -> DB closing -> X2/X3/X4-5/X7!
        db_cfg.forged_root = Some(main_root);
        let mut ch = Blake3Chain::new_versioned(4, b"fasr-v6-layer", 1, FIELD_GF3, &chain_seed);

        let mut pro_state = if a1 {
            crate::den_stack::reference::prove_db_a1_state_v6(&shape, &den_cols, &pads_vec, reg, &db_cfg)
        } else {
            prove_db_prologue_v6(&shape, &den_cols, &den_cols, &pads_vec, reg, &db_cfg, &mut ch)
        }
        .unwrap();
        if plant.is_some() {
            pro_state.padcol = padcol.clone();
        }

        let mut head_proofs = Vec::with_capacity(heads);
        let mut av_claims = Vec::with_capacity(heads);
        let mut all_rhos = Vec::with_capacity(heads);
        let mut flat_thetas = Vec::with_capacity(heads * nb);
        let mut flat_dclaims = Vec::with_capacity(heads * nb);
        for h in 0..heads {
            let r_out: Vec<C3> = (0..2 * ex.log_s)
                .map(|i| c3_from_seed(0x3000 + (h * 32 + i) as u64))
                .collect();
            let r_t_av = c3_from_seed(0x4000 + h as u64);
            let (hp, av, rhos, thetas) = prove_exp_head_v6_ref(
                &ex,
                heads,
                &shape,
                &den_cols,
                &claim_pads,
                &layer_pads,
                &wit,
                &mut main_cells,
                log_n,
                h,
                &r_out,
                r_t_av,
                m_avs[h],
                &pad_ms[h],
                &atom_masks[h],
                &round_masks[h],
                &mut ch,
            );
            for bp in &hp.blocks {
                flat_dclaims.push(bp.dclaim);
            }
            flat_thetas.extend(thetas);
            head_proofs.push(hp);
            av_claims.push(av);
            all_rhos.push(rhos);
        }

        let db_proved = prove_db_closing_v6(
            &shape,
            &den_cols,
            &den_cols,
            &claim_pads,
            &db_cfg,
            pro_state,
            flat_thetas,
            flat_dclaims,
            &mut ch,
        )
        .unwrap();
        let db_proof = db_proved.proof;

        let epi_proof = prove_exp_epi_v6_ref(
            &ex,
            heads,
            layer,
            &map,
            log_n,
            &wit,
            &all_rhos,
            &atom_masks,
            &tab_rm,
            &ls_masks,
            &mut main_cells,
            &mut exp_y_cells,
            exp_y_log_n,
            exp_y_log_m,
            &seed_c2p,
            &mut ch,
        );
        let y_root = epi_proof.y_root;

        let wire = V6LayerDenWire {
            layer: layer as u16,
            db_proof,
            head_proofs,
            epi_proof,
        };

        // Replay verifier on the exact same transcript to derive canonical Den/E3 C2' linear claims,
        // merge with port_lin, and build the real SETTLED mode-7 C2' opening.
        let mut v_ch = Blake3Chain::new_versioned(4, b"fasr-v6-layer", 1, FIELD_GF3, &chain_seed);
        let acc = if a1 {
            let mut stages: Vec<V6StagedHead> = Vec::with_capacity(heads);
            for h in 0..heads {
                let av = &av_claims[h];
                let pb = verify_exp_head_v6_phase_b_hooked(
                    0xF6,
                    &ex,
                    heads,
                    &map,
                    log_n,
                    h,
                    &av.r_out,
                    av.a_wire,
                    &wire.head_proofs[h],
                    &mut v_ch,
                    &mut |_, _, _, _| Some(()),
                );
                let pb = match plant {
                    None => pb.expect("honest A1 Phase B"),
                    Some(_) => pb.map_err(|e| format!("Phase B head {h} refused: {e:?}"))?,
                };
                stages.push((pb, (av.r_out.clone(), av.a_wire, av.r_t_av)));
            }
            let core = V6DenCoreInput {
                layer,
                shape: &shape,
                reg,
                ex: &ex,
                map: &map,
                log_n,
                out_frac: 24,
                expected_main_root: &main_root,
                wire: &wire,
                e5_consumers: &[],
                req_pad_consumers: &[],
            };
            let r = v6_den_core(0xF6, 1, &core, stages, None, &mut v_ch);
            match plant {
                None => r.expect("honest A1 CPU reference proof must pass v6_den_core"),
                Some(_) => r.map_err(|e| e.why)?,
            }
        } else {
            let inp = LayerDenV6Input {
                layer,
                shape: &shape,
                reg,
                ex: &ex,
                map: &map,
                log_n,
                out_frac: 24,
                expected_main_root: &main_root,
                expected_y_root: &y_root,
                av_claims: &av_claims,
                wire: &wire,
            };
            verify_composed_layer_v6_hooked(0xF6, &inp, &mut v_ch, |_, _, _, _, _| Some(()))
                .expect("honest CPU reference proof must pass verify_composed_layer_v6_hooked")
        };
        assert_eq!(ch.digest(), v_ch.digest(), "prover and verifier transcripts must match 100%");

        let mut merged_lin = acc.c2p_lin.clone();
        merged_lin.extend(port_lin.clone());
        let merged_lin = canonical_lin(&merged_lin);

        let ins = vec![
            CommitIn {
                log_n,
                log_m,
                layer,
                oracle: ORACLE_LAYER_MAIN_ID,
                mode: MODE_H1K3E,
                cells: main_cells.clone(),
            },
            CommitIn {
                log_n: 14,
                log_m: 1,
                layer,
                oracle: 2,
                mode: MODE_H1K3E,
                cells: cast_y_cells.clone(),
            },
            CommitIn {
                log_n: exp_y_log_n,
                log_m: exp_y_log_m,
                layer,
                oracle: ORACLE_LAYER_EXP_Y_ID,
                mode: MODE_H1K3E,
                cells: exp_y_cells.clone(),
            },
        ];
        let claim_in = vec![
            vec![ClaimIn { offset: reg.base as u64, log_size: 2, point: vec![GfE::ONE, GfE::ONE] }],
            vec![ClaimIn { offset: 0, log_size: 2, point: vec![GfE::ONE, GfE::ONE] }],
            vec![ClaimIn { offset: 0, log_size: 2, point: vec![GfE::ONE, GfE::ONE] }],
        ];
        let lin_in = to_lin_term_ins(&merged_lin, &[1, 2, 3]);
        let c2p_proved = {
            let _lg = layer_lin_on();
            prove_layer_lin(
                &mut ch,
                &SETTLED,
                &ins,
                &claim_in,
                &lin_in,
                &seed_c2p,
                Order::Whir,
                Cheat::None,
            )
        };
        assert_eq!(c2p_proved.cs[0].root, main_root, "oracle 1 root must match salted P2 commitment");
        assert_eq!(c2p_proved.cs[2].root, y_root, "oracle 3 root must match salted X3 y_root");
        assert_eq!(
            canonical_lin(&c2p_proved.lin),
            merged_lin,
            "C2' opened linear claims must match merged port+Den/E3 claims bit-for-bit"
        );
        let c2p_st = Statement {
            field_id: FIELD_GF3,
            regime: Regime::Unique,
            params: SETTLED,
            layer,
            mode: MODE_H1K3E,
            shapes: c2p_proved
                .cs
                .iter()
                .map(|c| Shape { log_n: c.log_n, log_m: c.log_m, oracle: c.oracle })
                .collect(),
        };

        Ok(HonestV6LayerFixture {
            layer,
            log_n,
            log_m,
            shape,
            reg,
            ex,
            map,
            out_frac: 24,
            wit,
            den_cols,
            main_root,
            y_root,
            av_claims,
            wire,
            port_lin,
            port_items,
            expected_scores: acc.score_claims,
            main_cells,
            cast_y_cells,
            exp_y_cells,
            ls_masks,
            e3_rhos: all_rhos,
            e3_atom_masks: atom_masks,
            tab_round_effs: tab_rm,
            seed_c2p,
            chain_seed,
            c2p_proved,
            c2p_st,
        })
    }

    /// Build the default honest exact-`0xF6` 1-layer fixture.
    pub fn build_honest_v6_layer_fixture(layer: u32) -> HonestV6LayerFixture {
        build_honest_v6_layer_fixture_with_seed(
            layer,
            [0x42u8; 32],
            [0x77u8; 32],
            [0x88u8; 32],
            [0x5Au8; 32],
        )
    }

    /// T38-16 (W6 Z1SIM): compute the exact clear witness rational sum `(P_W, Q_W)` for a
    /// `W6` masked X4/X5 LogUp* pair (test-only ground truth for distinguisher checks).
    pub fn compute_clear_w6_sums(
        plan: &ExpLsPairSlotPlan,
        nb: usize,
        wit: &LayerWit,
        eq_rhos: &[Vec<C3>],
        beta: &[C3],
        gamma_ls: C3,
    ) -> (C3, C3) {
        let g_cnt = plan.wit_groups.len();
        let mut grp_roots: Vec<(C3, C3)> = Vec::with_capacity(g_cnt);
        for wg in &plan.wit_groups {
            let n_leaves = 1usize << wg.total_depth;
            let mut p_real = vec![C3::zero(); n_leaves];
            let mut q_real = vec![C3::one(); n_leaves];
            for (t, &(head, block)) in wg.pairs.iter().enumerate() {
                let j = head * nb + block;
                let b_wt = beta[j];
                let eq_r = &eq_rhos[j];
                let col = if plan.hi {
                    &wit.blocks[head][block].hi
                } else {
                    &wit.blocks[head][block].lo
                };
                for x in 0..(1usize << wg.leaf_depth) {
                    let idx = (t << wg.leaf_depth) | x;
                    p_real[idx] = b_wt * eq_r[x];
                    q_real[idx] = gamma_ls - C3::from(col[x]);
                }
            }
            let (pl, ql) = build_padded_ft_layers(&p_real, &q_real, wg.total_depth);
            grp_roots.push((pl[0][0], ql[0][0]));
        }
        let mut suf_p = vec![C3::zero(); g_cnt];
        let mut suf_q = vec![C3::one(); g_cnt];
        suf_p[g_cnt - 1] = grp_roots[g_cnt - 1].0;
        suf_q[g_cnt - 1] = grp_roots[g_cnt - 1].1;
        for s in (0..g_cnt - 1).rev() {
            let (pl, ql) = grp_roots[s];
            let (pr, qr) = (suf_p[s + 1], suf_q[s + 1]);
            suf_p[s] = pl * qr + pr * ql;
            suf_q[s] = ql * qr;
        }
        (suf_p[0], suf_q[0])
    }

    /// T38-16 (W6 Z1SIM): real prover with optional planted privacy leaks:
    /// - `leak_shared_u`: shares 1 `R-S` scalar `u` across both witness `W` and table `T` `q_c`
    ///   reads (`t_rag_b_u[2] = w_rag_b_u[2]`), turning `(c, u)` into a solvable 2x2 system!
    /// - `leak_dw_one`: sets `d_w = 1`, exposing clear `Q_W` directly in `wit.unit_root[1]`!
    #[allow(clippy::too_many_arguments)]
    pub fn prove_exp_ls_pair_masked_with_leak<F: FsChain>(
        plan: &ExpLsPairSlotPlan,
        masks: &ExpLsPairMasks,
        nb: usize,
        wit: &LayerWit,
        eq_rhos: &[Vec<C3>],
        beta: &[C3],
        y_vec: &[C3],
        gamma_ls: C3,
        leak_shared_u: bool,
        leak_dw_one: bool,
        ch: &mut F,
    ) -> ExpLsPairMaskedProof<C3> {
        let mut m = masks.clone();
        if leak_shared_u {
            m.t_rag_b_u[2] = m.w_rag_b_u[2];
        }
        if leak_dw_one {
            m.d_w = C3::one();
        }
        prove_exp_ls_pair_masked(plan, &m, nb, wit, eq_rhos, beta, y_vec, gamma_ls, ch)
    }

    /// T38-16 (W6 Z1SIM): zero-knowledge simulator for `ExpLsPairMaskedProof<C3>` taking ZERO
    /// witness/weight data. Samples uniform blinded roots satisfying `U_W[0]*U_T[1] == U_T[0]*U_W[1]`
    /// and uniform masked sum-check / child messages in exact protocol transcript order.
    pub fn sim_exp_ls_pair_masked<F: FsChain>(
        plan: &ExpLsPairSlotPlan,
        sim_seed: &[u8; 32],
        ch: &mut F,
    ) -> ExpLsPairMaskedProof<C3> {
        let mut ctr = 1u64;
        let mut draw = |tag: &[u8]| -> C3 {
            let w = draw_v6_e3_mask_word(sim_seed, tag, 0, 0, 0, ctr);
            ctr += 1;
            c3_from_words(w)
        };
        let uw0 = draw(b"sim-uw0");
        let uw1 = loop {
            let v = draw(b"sim-uw1");
            if !v.is_zero() {
                break v;
            }
        };
        let ut1 = loop {
            let v = draw(b"sim-ut1");
            if !v.is_zero() {
                break v;
            }
        };
        let ut0 = uw0 * ut1 * uw1.inverse().unwrap();
        let w_unit_root = [uw0, uw1];
        let t_unit_root = [ut0, ut1];

        let sim_rag = |draw_fn: &mut dyn FnMut(&[u8]) -> C3, ch: &mut F| -> ExpLsRaggedLevel<C3> {
            let _lam = C3::challenge(ch, FT_STACK_LAM);
            let mu_t = draw_fn(b"sim-rmu");
            absorb_ext(ch, MSC_MU_T, &[mu_t]);
            let _eps = C3::challenge(ch, MSC_EPS);
            let round = [
                draw_fn(b"sim-rr0"),
                draw_fn(b"sim-rr1"),
                draw_fn(b"sim-rr2"),
                draw_fn(b"sim-rr3"),
            ];
            absorb_ext(ch, SC_ROUND, &round);
            let _rho = C3::challenge(ch, SC_CH);
            let children = [draw_fn(b"sim-rc0"), draw_fn(b"sim-rc1"), draw_fn(b"sim-rc2")];
            absorb_ext(ch, FT_CHILDREN, &children);
            ExpLsRaggedLevel { mu_t, round, children }
        };

        let sim_split = |draw_fn: &mut dyn FnMut(&[u8]) -> C3, ch: &mut F| -> ExpLsSplitLevel<C3> {
            let _lam = C3::challenge(ch, FT_STACK_LAM);
            let mu_t = draw_fn(b"sim-smu");
            absorb_ext(ch, MSC_MU_T, &[mu_t]);
            let _eps = C3::challenge(ch, MSC_EPS);
            let round = [
                draw_fn(b"sim-sr0"),
                draw_fn(b"sim-sr1"),
                draw_fn(b"sim-sr2"),
                draw_fn(b"sim-sr3"),
            ];
            absorb_ext(ch, SC_ROUND, &round);
            let _r = C3::challenge(ch, SC_CH);
            let children = [
                draw_fn(b"sim-sc0"),
                draw_fn(b"sim-sc1"),
                draw_fn(b"sim-sc2"),
                draw_fn(b"sim-sc3"),
            ];
            absorb_ext(ch, FT_CHILDREN, &children);
            ExpLsSplitLevel { mu_t, round, children }
        };

        let sim_deep =
            |depth: usize, draw_fn: &mut dyn FnMut(&[u8]) -> C3, ch: &mut F| -> Vec<ExpLsDeepLevel<C3>> {
                let mut out = Vec::with_capacity(depth);
                for idx in 0..depth {
                    let j = idx + 1;
                    let _lam = C3::challenge(ch, FT_STACK_LAM);
                    let mu_t = draw_fn(b"sim-dmu");
                    absorb_ext(ch, MSC_MU_T, &[mu_t]);
                    let _eps = C3::challenge(ch, MSC_EPS);
                    let mut rounds_mid = Vec::with_capacity(j - 1);
                    for _ in 0..(j - 1) {
                        let m = [draw_fn(b"sim-dm0"), draw_fn(b"sim-dm1"), draw_fn(b"sim-dm2")];
                        absorb_ext(ch, SC_ROUND, &m);
                        let _r = C3::challenge(ch, SC_CH);
                        rounds_mid.push(m);
                    }
                    let round_last = [
                        draw_fn(b"sim-dl0"),
                        draw_fn(b"sim-dl1"),
                        draw_fn(b"sim-dl2"),
                        draw_fn(b"sim-dl3"),
                    ];
                    absorb_ext(ch, SC_ROUND, &round_last);
                    let _rl = C3::challenge(ch, SC_CH);
                    let children = [
                        draw_fn(b"sim-dc0"),
                        draw_fn(b"sim-dc1"),
                        draw_fn(b"sim-dc2"),
                        draw_fn(b"sim-dc3"),
                    ];
                    absorb_ext(ch, FT_CHILDREN, &children);
                    let _xi = C3::challenge(ch, FT_LAYER);
                    out.push(ExpLsDeepLevel { mu_t, rounds_mid, round_last, children });
                }
                out
            };

        // Witness side W.
        absorb_ext(ch, FT_ROOTS, &w_unit_root);
        let _z0w = C3::challenge(ch, FT_STACK);
        let w_rag_a = sim_rag(&mut draw, ch);
        let w_rag_b = sim_rag(&mut draw, ch);
        let g_cnt = plan.wit_groups.len();
        let mut splits = Vec::with_capacity(g_cnt.saturating_sub(1));
        let mut groups = Vec::with_capacity(g_cnt);
        for (g, wg) in plan.wit_groups.iter().enumerate() {
            if g + 1 < g_cnt {
                splits.push(sim_split(&mut draw, ch));
            }
            groups.push(sim_deep(wg.total_depth, &mut draw, ch));
        }

        // Table side T.
        absorb_ext(ch, FT_ROOTS, &t_unit_root);
        let _z0t = C3::challenge(ch, FT_STACK);
        let t_rag_a = sim_rag(&mut draw, ch);
        let t_rag_b = sim_rag(&mut draw, ch);
        let t_deep = sim_deep(plan.tab_depth, &mut draw, ch);

        ExpLsPairMaskedProof {
            wit: ExpLsWitMaskedProof {
                unit_root: w_unit_root,
                rag_a: w_rag_a,
                rag_b: w_rag_b,
                splits,
                groups,
            },
            tab: ExpLsTabMaskedProof {
                unit_root: t_unit_root,
                rag_a: t_rag_a,
                rag_b: t_rag_b,
                deep: t_deep,
            },
        }
    }

    /// T38-16 (W6 Z1SIM distinguisher for planted leak (a): shared `u` across W and T `q_c` reads).
    /// Replays public challenges `(rho_b_w, rho_b_t)` strictly from `proof` + `ch_init` (zero secrets!),
    /// solves the 2x2 linear system:
    ///   `ch_w = (1 - rho_w) * c + kap_w * u`
    ///   `ch_t = (1 - rho_t) * c + kap_t * u`
    /// for `c_hat`, and returns `S_hat = U_W[0] / U_W[1] - c_hat`.
    /// Under planted leak (a) (`u_w == u_t`), `S_hat == P_W / Q_W` with probability 1!
    /// Under honest independent `u_w != u_t` or the simulator, `S_hat` is uniformly random in `GF(p^3)`.
    pub fn distinguish_w6_shared_u<F: FsChain + Clone>(
        plan: &ExpLsPairSlotPlan,
        proof: &ExpLsPairMaskedProof<C3>,
        ch_init: &F,
    ) -> Option<C3> {
        let mut ch = ch_init.clone();
        let replay_rag = |lv: &ExpLsRaggedLevel<C3>, ch: &mut F| -> C3 {
            let _ = C3::challenge(ch, FT_STACK_LAM);
            absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
            let _ = C3::challenge(ch, MSC_EPS);
            absorb_ext(ch, SC_ROUND, &lv.round);
            let rho = C3::challenge(ch, SC_CH);
            absorb_ext(ch, FT_CHILDREN, &lv.children);
            rho
        };
        let replay_split = |lv: &ExpLsSplitLevel<C3>, ch: &mut F| {
            let _ = C3::challenge(ch, FT_STACK_LAM);
            absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
            let _ = C3::challenge(ch, MSC_EPS);
            absorb_ext(ch, SC_ROUND, &lv.round);
            let _ = C3::challenge(ch, SC_CH);
            absorb_ext(ch, FT_CHILDREN, &lv.children);
        };
        let replay_deep = |levels: &[ExpLsDeepLevel<C3>], ch: &mut F| {
            for lv in levels {
                let _ = C3::challenge(ch, FT_STACK_LAM);
                absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
                let _ = C3::challenge(ch, MSC_EPS);
                for m in &lv.rounds_mid {
                    absorb_ext(ch, SC_ROUND, m);
                    let _ = C3::challenge(ch, SC_CH);
                }
                absorb_ext(ch, SC_ROUND, &lv.round_last);
                let _ = C3::challenge(ch, SC_CH);
                absorb_ext(ch, FT_CHILDREN, &lv.children);
                let _ = C3::challenge(ch, FT_LAYER);
            }
        };

        absorb_ext(&mut ch, FT_ROOTS, &proof.wit.unit_root);
        let _ = C3::challenge(&mut ch, FT_STACK);
        let _rho_a_w = replay_rag(&proof.wit.rag_a, &mut ch);
        let rho_b_w = replay_rag(&proof.wit.rag_b, &mut ch);
        for (g, _) in plan.wit_groups.iter().enumerate() {
            if g < proof.wit.splits.len() {
                replay_split(&proof.wit.splits[g], &mut ch);
            }
            replay_deep(&proof.wit.groups[g], &mut ch);
        }
        absorb_ext(&mut ch, FT_ROOTS, &proof.tab.unit_root);
        let _ = C3::challenge(&mut ch, FT_STACK);
        let _rho_a_t = replay_rag(&proof.tab.rag_a, &mut ch);
        let rho_b_t = replay_rag(&proof.tab.rag_b, &mut ch);

        let one = C3::one();
        let a11 = one - rho_b_w;
        let a12 = rho_b_w * a11;
        let a21 = one - rho_b_t;
        let a22 = rho_b_t * a21;
        let det = a11 * a22 - a12 * a21;
        let inv_det = det.inverse()?;
        let y1 = proof.wit.rag_b.children[2];
        let y2 = proof.tab.rag_b.children[2];
        let c_hat = (y1 * a22 - a12 * y2) * inv_det;
        let ratio = proof.wit.unit_root[0] * proof.wit.unit_root[1].inverse()?;
        Some(ratio - c_hat)
    }

    /// Reference verifier for one `W6` masked X4/X5 pair (`ExpLsPairMaskedProof<C3>`):
    /// checks shape, non-zero blinded denominators, rational equality `u_w[0]*u_t[1] == u_t[0]*u_w[1]`,
    /// every ragged/split/deep transcript absorption and challenge reconstruction (`kappa != 0`).
    /// When `masks` is `Some`, ALSO checks every algebraic closing equation (`L_blind_d`, `L_blind_c`,
    /// ragged, split, and deep `H_j(r)` + leaf closings) with zero residual!
    pub fn verify_exp_ls_pair_masked_ref<F: FsChain>(
        plan: &ExpLsPairSlotPlan,
        proof: &ExpLsPairMaskedProof<C3>,
        masks: Option<&ExpLsPairMasks>,
        ch: &mut F,
    ) -> Option<(Vec<Vec<C3>>, Vec<C3>)> {
        use crate::fasr_next::field::interp_at;
        use crate::fasr_next::tags::{FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};

        let one = C3::one();
        let wit = &proof.wit;
        let tab = &proof.tab;
        let g_cnt = plan.wit_groups.len();
        if g_cnt == 0
            || wit.splits.len() != g_cnt - 1
            || wit.groups.len() != g_cnt
            || tab.deep.len() != plan.tab_depth
        {
            return None;
        }
        if wit.unit_root[1].is_zero() || tab.unit_root[1].is_zero() {
            return None;
        }
        if wit.unit_root[0] * tab.unit_root[1] != tab.unit_root[0] * wit.unit_root[1] {
            return None;
        }

        let check_ragged = |is_b: bool,
                            z0: C3,
                            p_cur: C3,
                            q_cur: C3,
                            lv: &ExpLsRaggedLevel<C3>,
                            u_opt: Option<&[C3; 3]>,
                            m_opt: Option<&[C3; 5]>,
                            prev_off: (C3, C3),
                            ch: &mut F|
         -> Option<(C3, C3, [C3; 3])> {
            let lam = C3::challenge(ch, FT_STACK_LAM);
            absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
            let eps = C3::challenge(ch, MSC_EPS);
            absorb_ext(ch, SC_ROUND, &lv.round);
            let rho = C3::challenge(ch, SC_CH);
            let kap = rho * (one - rho);
            let z0_inv = z0.inverse()?;
            if kap.is_zero() {
                return None;
            }
            let chat = eps * (p_cur + lam * q_cur) + lv.mu_t;
            let h1 = (chat - (one - z0) * lv.round[0]) * z0_inv;
            let vals = [lv.round[0], h1, lv.round[1], lv.round[2], lv.round[3]];
            let v_end = interp_at(&vals, rho)?;
            absorb_ext(ch, FT_CHILDREN, &lv.children);
            if let (Some(_u), Some(m)) = (u_opt, m_opt) {
                let mu_exp = (one - z0) * eval_poly_c3(m, C3::zero()) + z0 * eval_poly_c3(m, one);
                if lv.mu_t != mu_exp {
                    return None;
                }
                let c0 = lv.children[0];
                let c1 = lv.children[1];
                let c2 = lv.children[2];
                let rel = if is_b { c0 + c2 * c1 + lam * c1 } else { (c0 + lam * c1) * c2 };
                let rhs = eps * (rel + prev_off.0 + lam * prev_off.1) + eval_poly_c3(m, rho);
                if v_end != rhs {
                    return None;
                }
            }
            Some((rho, kap, lv.children))
        };

        let check_split = |z0: C3,
                           p_cur: C3,
                           q_cur: C3,
                           lv: &ExpLsSplitLevel<C3>,
                           u_opt: Option<&[C3; 4]>,
                           m_opt: Option<&[C3; 5]>,
                           prev_off: (C3, C3),
                           ch: &mut F|
         -> Option<(C3, C3, [C3; 4])> {
            let lam = C3::challenge(ch, FT_STACK_LAM);
            absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
            let eps = C3::challenge(ch, MSC_EPS);
            absorb_ext(ch, SC_ROUND, &lv.round);
            let r = C3::challenge(ch, SC_CH);
            let kap = r * (one - r);
            let z0_inv = z0.inverse()?;
            if kap.is_zero() {
                return None;
            }
            let chat = eps * (p_cur + lam * q_cur) + lv.mu_t;
            let h1 = (chat - (one - z0) * lv.round[0]) * z0_inv;
            let vals = [lv.round[0], h1, lv.round[1], lv.round[2], lv.round[3]];
            let v_end = interp_at(&vals, r)?;
            absorb_ext(ch, FT_CHILDREN, &lv.children);
            if let (Some(_u), Some(m)) = (u_opt, m_opt) {
                let mu_exp = (one - z0) * eval_poly_c3(m, C3::zero()) + z0 * eval_poly_c3(m, one);
                if lv.mu_t != mu_exp {
                    return None;
                }
                let a0 = lv.children[0];
                let b0 = lv.children[1];
                let a1 = lv.children[2];
                let b1 = lv.children[3];
                let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
                let rhs = eps * (rel + prev_off.0 + lam * prev_off.1) + eval_poly_c3(m, r);
                if v_end != rhs {
                    return None;
                }
            }
            Some((r, kap, lv.children))
        };

        let check_deep = |depth: usize,
                          z0: C3,
                          mut p_cur: C3,
                          mut q_cur: C3,
                          levels: &[ExpLsDeepLevel<C3>],
                          u_opt: Option<&[[C3; 4]]>,
                          m_opt: Option<&[Vec<Vec<C3>>]>,
                          mut prev_off: (C3, C3),
                          ch: &mut F|
         -> Option<Vec<C3>> {
            if levels.len() != depth {
                return None;
            }
            let mut z = vec![z0];
            for (idx, lv) in levels.iter().enumerate() {
                let j = idx + 1;
                if lv.rounds_mid.len() + 1 != j {
                    return None;
                }
                let lam = C3::challenge(ch, FT_STACK_LAM);
                absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
                let eps = C3::challenge(ch, MSC_EPS);
                let mut chat = eps * (p_cur + lam * q_cur) + lv.mu_t;
                let mut y = Vec::with_capacity(j);
                for (r_i, rm) in lv.rounds_mid.iter().enumerate() {
                    absorb_ext(ch, SC_ROUND, rm);
                    let zi_inv = z[r_i].inverse()?;
                    let h1 = (chat - (one - z[r_i]) * rm[0]) * zi_inv;
                    let r = C3::challenge(ch, SC_CH);
                    chat = interp_at(&[rm[0], h1, rm[1], rm[2]], r)?;
                    y.push(r);
                }
                absorb_ext(ch, SC_ROUND, &lv.round_last);
                let zl_inv = z[j - 1].inverse()?;
                let h1 = (chat - (one - z[j - 1]) * lv.round_last[0]) * zl_inv;
                let r_last = C3::challenge(ch, SC_CH);
                let v_end = interp_at(
                    &[lv.round_last[0], h1, lv.round_last[1], lv.round_last[2], lv.round_last[3]],
                    r_last,
                )?;
                y.push(r_last);
                let kap = r_last * (one - r_last);
                if kap.is_zero() {
                    return None;
                }
                absorb_ext(ch, FT_CHILDREN, &lv.children);
                let xi = C3::challenge(ch, FT_LAYER);
                if let (Some(us), Some(ms)) = (u_opt, m_opt) {
                    let u = &us[idx];
                    let m_lv = &ms[idx];
                    let mut mu_exp = C3::zero();
                    for i in 0..j {
                        mu_exp += (one - z[i]) * eval_poly_c3(&m_lv[i], C3::zero())
                            + z[i] * eval_poly_c3(&m_lv[i], one);
                    }
                    if lv.mu_t != mu_exp {
                        return None;
                    }
                    let a0 = lv.children[0];
                    let b0 = lv.children[1];
                    let a1 = lv.children[2];
                    let b1 = lv.children[3];
                    let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
                    let mask_end: C3 = m_lv.iter().zip(&y).map(|(c, &rv)| eval_poly_c3(c, rv)).sum();
                    let rhs = eps * (rel + prev_off.0 + lam * prev_off.1) + mask_end;
                    if v_end != rhs {
                        return None;
                    }
                    prev_off = (kap * ((one - xi) * u[0] + xi * u[2]), kap * ((one - xi) * u[1] + xi * u[3]));
                }
                p_cur = (one - xi) * lv.children[0] + xi * lv.children[2];
                q_cur = (one - xi) * lv.children[1] + xi * lv.children[3];
                let mut zn = Vec::with_capacity(y.len() + 1);
                zn.push(xi);
                zn.extend_from_slice(&y);
                z = zn;
            }
            Some(z)
        };

        // Witness side:
        absorb_ext(ch, FT_ROOTS, &wit.unit_root);
        let z0_w = C3::challenge(ch, FT_STACK);
        let u_num_w = (one - z0_w) * wit.unit_root[0];
        let u_den_w = (one - z0_w) * wit.unit_root[1] + z0_w;
        let (rho_a_w, kap_a_w, ch_a_w) = check_ragged(
            false,
            z0_w,
            u_num_w,
            u_den_w,
            &wit.rag_a,
            masks.map(|m| &m.w_rag_a_u),
            masks.map(|m| &m.w_rag_a_m),
            (C3::zero(), C3::zero()),
            ch,
        )?;
        let prev_bw = masks
            .map(|m| (kap_a_w * m.w_rag_a_u[0], kap_a_w * m.w_rag_a_u[1]))
            .unwrap_or((C3::zero(), C3::zero()));
        let (rho_b_w, kap_b_w, ch_b_w) = check_ragged(
            true,
            rho_a_w,
            ch_a_w[0],
            ch_a_w[1],
            &wit.rag_b,
            masks.map(|m| &m.w_rag_b_u),
            masks.map(|m| &m.w_rag_b_m),
            prev_bw,
            ch,
        )?;
        let mut cur_z = rho_b_w;
        let mut cur_p = ch_b_w[0];
        let mut cur_q = ch_b_w[1];
        let mut cur_off = masks
            .map(|m| (kap_b_w * m.w_rag_b_u[0], kap_b_w * m.w_rag_b_u[1]))
            .unwrap_or((C3::zero(), C3::zero()));
        let mut wit_zs = Vec::with_capacity(g_cnt);
        for (g, wg) in plan.wit_groups.iter().enumerate() {
            let (gz, gp, gq, goff) = if g + 1 < g_cnt {
                let (r_s, kap_s, ch_s) = check_split(
                    cur_z,
                    cur_p,
                    cur_q,
                    &wit.splits[g],
                    masks.map(|m| &m.w_split_u[g]),
                    masks.map(|m| &m.w_split_m[g]),
                    cur_off,
                    ch,
                )?;
                cur_z = r_s;
                cur_p = ch_s[2];
                cur_q = ch_s[3];
                let go = masks
                    .map(|m| (kap_s * m.w_split_u[g][0], kap_s * m.w_split_u[g][1]))
                    .unwrap_or((C3::zero(), C3::zero()));
                cur_off = masks
                    .map(|m| (kap_s * m.w_split_u[g][2], kap_s * m.w_split_u[g][3]))
                    .unwrap_or((C3::zero(), C3::zero()));
                (r_s, ch_s[0], ch_s[1], go)
            } else {
                (cur_z, cur_p, cur_q, cur_off)
            };
            let z_g = check_deep(
                wg.total_depth,
                gz,
                gp,
                gq,
                &wit.groups[g],
                masks.map(|m| m.w_deep_u[g].as_slice()),
                masks.map(|m| m.w_deep_m[g].as_slice()),
                goff,
                ch,
            )?;
            wit_zs.push(z_g);
        }

        // Table side:
        absorb_ext(ch, FT_ROOTS, &tab.unit_root);
        let z0_t = C3::challenge(ch, FT_STACK);
        let u_num_t = (one - z0_t) * tab.unit_root[0];
        let u_den_t = (one - z0_t) * tab.unit_root[1] + z0_t;
        let (rho_a_t, kap_a_t, ch_a_t) = check_ragged(
            false,
            z0_t,
            u_num_t,
            u_den_t,
            &tab.rag_a,
            masks.map(|m| &m.t_rag_a_u),
            masks.map(|m| &m.t_rag_a_m),
            (C3::zero(), C3::zero()),
            ch,
        )?;
        let prev_bt = masks
            .map(|m| (kap_a_t * m.t_rag_a_u[0], kap_a_t * m.t_rag_a_u[1]))
            .unwrap_or((C3::zero(), C3::zero()));
        let (rho_b_t, kap_b_t, ch_b_t) = check_ragged(
            true,
            rho_a_t,
            ch_a_t[0],
            ch_a_t[1],
            &tab.rag_b,
            masks.map(|m| &m.t_rag_b_u),
            masks.map(|m| &m.t_rag_b_m),
            prev_bt,
            ch,
        )?;
        let prev_dt = masks
            .map(|m| (kap_b_t * m.t_rag_b_u[0], kap_b_t * m.t_rag_b_u[1]))
            .unwrap_or((C3::zero(), C3::zero()));
        let tab_z = check_deep(
            plan.tab_depth,
            rho_b_t,
            ch_b_t[0],
            ch_b_t[1],
            &tab.deep,
            masks.map(|m| m.t_deep_u.as_slice()),
            masks.map(|m| m.t_deep_m.as_slice()),
            prev_dt,
            ch,
        )?;

        Some((wit_zs, tab_z))
    }
}
