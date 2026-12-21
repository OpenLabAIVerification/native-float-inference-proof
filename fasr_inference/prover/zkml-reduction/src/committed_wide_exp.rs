use crate::committed_cast_lean::{eq_weights_ext, lift};
use crate::committed_cast_logup::{verify_logup_virtual_ext, LogupInstVirtual};
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::logup_ftree_verify::{
    verify_ftree_shared, verify_ftree_virtual, FTreeSharedTableProof, FTreeSideProof,
    FTreeVirtualProof, SHARED_ALPHA_INSTANCES,
};
use crate::matmul::EvalClaim;
use crate::stark::wide_exp_ext::is_masked;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::{WideExpConfig, WideExpTables};
use ark_ff::{One, Zero};

pub use crate::wide_exp::WIDE_EXP_MAX_TABLE_ENTRIES as MAX_TABULATED_ENTRIES;

pub fn committed_wide_exp_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedWideExpOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_WIDE_EXP") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_WIDE_EXP={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CWEXP_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_wide_exp_on`]. RAII ,
/// dropping it restores the environment's answer.
///
/// Thread-local rather than `set_var` because the suite runs in parallel and an
/// environment mutation is process-global: two tests disagreeing about the
/// protocol would be a flake, not a failure. Same precedent as
/// `cast::CommittedCastOverride`.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedWideExpOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedWideExpOverride {
    pub fn on(v: bool) -> Self {
        let prev = CWEXP_OVERRIDE.with(|c| c.replace(Some(v)));
        CommittedWideExpOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        CWEXP_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedWideExpOverride {
    fn drop(&mut self) {
        CWEXP_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub fn wexp_ftree_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = WexpFtreeOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_WEXP_FTREE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_WEXP_FTREE={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_FTREE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_ftree_on`]. RAII, and
/// thread-local for the reason [`CommittedWideExpOverride`] records: the suite
/// runs in parallel and an environment mutation is process-global.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpFtreeOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpFtreeOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_FTREE_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpFtreeOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_FTREE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpFtreeOverride {
    fn drop(&mut self) {
        WEXP_FTREE_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub fn wexp_shared_alpha_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    let on = match WexpSharedAlphaOverride::get() {
        Some(o) => o,
        None => wexp_shared_alpha_var(),
    };
    #[cfg(not(any(test, feature = "test-support")))]
    let on = wexp_shared_alpha_var();
    assert!(
        !on || wexp_ftree_on(),
        "ZKML_WEXP_SHARED_ALPHA=1 needs ZKML_WEXP_FTREE=1: the shared arm shares the fraction \
         tree's TABLE SIDE, and the LogUp arm has none to share. Falling back to the per-block \
         arm here would be a silent arm swap."
    );
    on
}

fn wexp_shared_alpha_var() -> bool {
    match crate::privacy_profile::var("ZKML_WEXP_SHARED_ALPHA") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_WEXP_SHARED_ALPHA={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_SHARED_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_shared_alpha_on`]. RAII, and
/// thread-local for the reason [`CommittedWideExpOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpSharedAlphaOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpSharedAlphaOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_SHARED_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpSharedAlphaOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_SHARED_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpSharedAlphaOverride {
    fn drop(&mut self) {
        WEXP_SHARED_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub fn wexp_fused_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    let on = match WexpFusedOverride::get() {
        Some(o) => o,
        None => wexp_fused_var(),
    };
    #[cfg(not(any(test, feature = "test-support")))]
    let on = wexp_fused_var();
    assert!(
        !on || committed_wide_exp_on(),
        "ZKML_WEXP_FUSED=1 needs ZKML_COMMITTED_WIDE_EXP=1: there is nothing to fuse on the \
         REVEAL arm, which commits no column at all. Falling back silently would be a run that \
         believes it measured the fused arm while it measured the reveal."
    );
    on
}

fn wexp_fused_var() -> bool {
    match crate::privacy_profile::var("ZKML_WEXP_FUSED") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_WEXP_FUSED={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_FUSED_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_fused_on`]. RAII, and
/// thread-local for the reason [`CommittedWideExpOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpFusedOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpFusedOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_FUSED_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpFusedOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_FUSED_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpFusedOverride {
    fn drop(&mut self) {
        WEXP_FUSED_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub fn wexp_activations_hide_on() -> bool {

    #[cfg(any(test, feature = "test-support"))]
    return WexpActHideOverride::get().unwrap_or(false);
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_ACTHIDE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_activations_hide_on`]. RAII,
/// and thread-local for the reason [`CommittedWideExpOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpActHideOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpActHideOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_ACTHIDE_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpActHideOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_ACTHIDE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpActHideOverride {
    fn drop(&mut self) {
        WEXP_ACTHIDE_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Which of the three lookup arms a PROCESS asked for, or a proof carries. The
/// screen in [`verify_committed_wide_exp`] is equality of the two: a
/// prover-chosen argument is a downgrade channel even when every arm is sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WexpArm {
    Logup,
    FTree,
    /// The tree with ONE α per layer: [`wexp_shared_alpha_on`].
    FTreeShared,
}

/// The arm THIS PROCESS runs, from the flags and nothing else.
pub fn wexp_arm() -> WexpArm {
    match (wexp_ftree_on(), wexp_shared_alpha_on()) {
        (false, _) => WexpArm::Logup,
        (true, false) => WexpArm::FTree,
        (true, true) => WexpArm::FTreeShared,
    }
}

pub enum WexpLookup {
    Logup(LogupInstVirtual),
    FTree(FTreeVirtualProof),
    /// The SHARED-α tree: the block's WITNESS SIDES alone, **one per
    /// [`SHARED_ALPHA_INSTANCES`]**. The table sides and the aggregated
    /// multiplicity column live once on the layer
    /// ([`crate::logup_ftree_verify::FTreeSharedTableProof`]), which is the whole
    /// point of the arm.
    ///
    /// **TWO sides per instance since `wire::VERSION` 31** ([`SplitSides`]): the
    /// `s_max` limbs are looked up once per ROW, not broadcast to every column.
    FTreeShared([SplitSides; SHARED_ALPHA_INSTANCES]),
}

#[derive(Clone, Debug)]
pub struct SplitSides {
    pub elem: FTreeSideProof,
    pub row: FTreeSideProof,
}

/// The two [`SplitSides`] arities: `[elem, row]`: as log2 leaf counts. ONE
/// body for the prover's floor screen, the verifier's, and the side list the
/// verifier hands the shared identity, so the three cannot disagree.
pub fn split_side_vars(p: &WexpParams) -> [usize; 2] {
    [p.n_vars() + 1, p.n_row_vars + 1]
}

/// **WHERE ONE α-INSTANCE'S LOOKUP LEFT ITS LEAF CLAIM(S)**: the input to
/// phase 3, generic over `P` = a point (prover) or `(point, w(point))`
/// (verifier).
///
/// `Broadcast` is the per-block arms' one `N_LK_SLOTS`-slot side. `Split` is the
/// shared arm's [`SplitSides`]. Which one a block may be finished with is
/// screened against the block's own `proof.lookup` arm in
/// [`verify_wexp_block_finish`], so a caller cannot finish a shared-arm proof
/// with a broadcast claim or the other way round.
#[derive(Clone, Debug)]
pub enum LkPoint<P> {
    Broadcast(P),
    Split { elem: P, row: P },
}

impl WexpLookup {
    pub fn is_ftree(&self) -> bool {
        matches!(self, WexpLookup::FTree(_) | WexpLookup::FTreeShared(_))
    }

    /// Which arm this proof carries: the left-hand side of the screen.
    pub fn arm(&self) -> WexpArm {
        match self {
            WexpLookup::Logup(_) => WexpArm::Logup,
            WexpLookup::FTree(_) => WexpArm::FTree,
            WexpLookup::FTreeShared(_) => WexpArm::FTreeShared,
        }
    }
}

pub const QUERIES: usize = zkml_verifier::sound_inference::MIN_PCS_QUERIES;

/// **DERIVED BOUND 1: the width of the live exp table.**
///
/// `Some(b)` where `b` is the least width with
/// `exp_fixed_from_delta(delta) = 0` for every `delta ≥ 2^b`, computed from the
/// digit tables' own zero structure rather than searched for:
///
/// ```text
///   chain(delta) != 0  =>  every digit d_j is inside its table's nonzero
///                          prefix [0, c_j)
///                      =>  delta <= Σ_j (c_j − 1)·2^(j·digit_bits)
/// ```
///
/// The implication is exact because the chain multiplies EVERY position's factor
/// in (`acc = (acc·T_j[d_j]) >> F`), so a single zero factor makes the whole
/// product zero and no later factor can revive it.
///
/// `None` when the config is inadmissible, when the nonzero entries of some
/// table are not a prefix (the derivation's hypothesis: it holds because
/// `exp(−x)` is decreasing, and the caller must not assume it), or when the
/// resulting table would exceed [`MAX_TABULATED_ENTRIES`].
pub fn live_delta_bits(cfg: &WideExpConfig) -> Option<u32> {
    if !cfg.is_admissible() {
        return None;
    }
    let spec = WideExpTables::<B>::new(*cfg);
    let mut max_live: u128 = 0;
    for (j, tj) in spec.int_tables.iter().enumerate() {
        let c = tj.iter().take_while(|&&e| e != 0).count();
        // The prefix hypothesis, checked and not assumed.
        if c == 0 || tj[c..].iter().any(|&e| e != 0) {
            return None;
        }
        let shift = j as u32 * cfg.digit_bits;
        if shift >= 128 {
            return None;
        }
        max_live = max_live.checked_add(((c as u128) - 1) << shift)?;
    }
    let bits = 128 - max_live.leading_zeros();
    (bits <= 63 && (1u128 << bits) <= MAX_TABULATED_ENTRIES as u128).then_some(bits)
}

pub fn rho_span_bits(n_dim_vars: usize, frac_bits: u32) -> u32 {
    crate::stark::layer_ext::reachable_scaled_score_log2(n_dim_vars) + frac_bits + 1
}

/// **DERIVED BOUND 2b: the width of the high (zero-test) position.**
///
/// The committed column is `u = rho + mm·2^rho_span_bits`, which spans
/// `[0, 2^(rho_span_bits + 1))`. Its low `live_delta_bits` go to the exp lookup;
/// what is left is this.
///
/// `None` if the span does not exceed the live width: then there is no second
/// position and the form is one slot, which no production shape reaches.
pub fn hi_bits(live_bits: u32, span_bits: u32) -> Option<u32> {
    (span_bits + 1 > live_bits).then(|| span_bits + 1 - live_bits)
}

// ---------------------------------------------------------------------------
// The tabulated exp
// ---------------------------------------------------------------------------

/// The deployed rescale chain, memoised over its whole live range.
///
/// **Never a proof field.** Both sides BUILD it from the public `cfg`; it is not
/// sent, not absorbed as a digest, and there is no `matches_spec` because there
/// is no prover-supplied object to compare against. That is a strict improvement
/// on [`WideExpTables`], whose contents travel and whose forged-flat-table
/// attack (RT7) `matches_spec` exists to refuse.
pub struct TabExp {
    pub cfg: WideExpConfig,
    pub live_bits: u32,

    pub t: Vec<u64>,
}

impl TabExp {
    /// `None` on an inadmissible config or one whose live range exceeds
    /// [`MAX_TABULATED_ENTRIES`]: see [`live_delta_bits`].
    pub fn new(cfg: WideExpConfig) -> Option<Self> {
        let live_bits = live_delta_bits(&cfg)?;
        let spec = WideExpTables::<B>::new(cfg);
        let t = (0..1u64 << live_bits).map(|d| spec.exp_fixed_from_delta(d)).collect();
        Some(TabExp { cfg, live_bits, t })
    }

    /// The exp numerator at one position: the SAME public multiplexer
    /// [`crate::stark::wide_exp_ext`]'s reveal path evaluates, read out of the
    /// table instead of recomputed.
    ///
    /// Total over every `i64`: negative and over-range residuals return 0, which
    /// is what the chain returns there ([`live_delta_bits`]'s derivation for the
    /// upper end; a negative `rho` only occurs at a masked position, where the
    /// mask writes the zero).
    #[inline]
    pub fn exp_at(&self, rho: i64, masked: bool) -> u64 {
        if masked || rho < 0 || (rho as u64) >= (1u64 << self.live_bits) {
            0
        } else {
            self.t[rho as usize]
        }
    }

    pub fn pair_table(&self, lambda: E) -> Vec<E> {
        use rayon::prelude::*;
        self.t
            .par_iter()
            .enumerate()
            .map(|(v, &e)| lift(B::from(v as u64)) + lambda * lift(B::from(e)))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Parameters, columns, slots
// ---------------------------------------------------------------------------

/// Everything both sides derive the argument's shape from. Every field is
/// PUBLIC: the dims come from the model config and `mask` from
/// `resident::attn::sound::causal_blocks`, which is a function of `n_s_vars`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WexpParams {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    /// `Some(row_lo)` for a causal block, `None` for a site with no mask.
    pub mask: Option<usize>,
    pub n_dim_vars: usize,
    pub cfg: WideExpConfig,
}

impl WexpParams {
    pub fn n_vars(&self) -> usize {
        self.n_row_vars + self.n_col_vars
    }
    pub fn rows(&self) -> usize {
        1usize << self.n_row_vars
    }
    pub fn cols(&self) -> usize {
        1usize << self.n_col_vars
    }
    /// `2^rho_span_bits`: the offset a masked residual is carried by.
    pub fn off(&self) -> i128 {
        1i128 << rho_span_bits(self.n_dim_vars, self.cfg.frac_bits)
    }
}

pub const C_LO: usize = 0;
pub const C_HI: usize = 1;
pub const C_T0: usize = 2;
pub const C_ZM: usize = 3;
pub const C_HINV: usize = 4;
pub const C_E: usize = 5;
pub const C_ATT: usize = 6;
/// **SEVEN, not eight (#109 P6, wire v33).** The eighth column was `mm`, the
/// causal mask: a PUBLIC function of the block's position, so it is no longer
/// committed. The prover reads [`block_mask_column`]; the verifier evaluates
/// [`block_mask_mle`] at whatever point it needs `mm`: the zero-check point and
/// the emitted point. See [`slot_fg`] for why the constraint system is the same
/// one.
pub const N_COLS: usize = 7;

pub const SM_LO: usize = 0;
pub const SM_T0: usize = 1;
pub const SM_HI: usize = 2;
pub const N_SM_COLS: usize = 3;

pub fn sm_n_vars(n_row_vars: usize, private: bool) -> usize {
    n_row_vars + crate::committed_rowscale::n_pad_vars(n_row_vars, QUERIES, private)
}

/// A row-arity claim point extended to [`sm_n_vars`] with ZEROS: the lower
/// sub-cube, which is the message. One body, so prover and verifier cannot
/// disagree about the extension.
pub fn sm_point(row: &[E], n_row_vars: usize, private: bool) -> Vec<E> {
    let mut z = row.to_vec();
    z.resize(sm_n_vars(n_row_vars, private), E::zero());
    z
}

// ---------------------------------------------------------------------------
// The FUSED layout: `ZKML_WEXP_FUSED`
// ---------------------------------------------------------------------------

/// How many claims one block raises on each fusion: the census
/// `examples/ligero_aspect_probe -- layer` prices and the capacity the sink
/// reserves: 7 at the lookup point + 4 degree-1 + 7 at the zero-check point +
/// 1 exp + 2 emitted (`lo`, `hi`; `mm` is derived since v33) = 21
/// element-arity; 3 + 2 = 5 row-arity.
pub const COL_CLAIMS: usize = 2 * N_COLS + D1_OPENS.len() + 1 + 2;
pub const SM_CLAIMS: usize = N_SM_COLS + 2;

/// **THE ELEMENT FUSION'S EVALUATION BUDGET (#109 P2).** The slot-collapsed batch
/// publishes EVERY slot's value at every distinct claim point (the claims plus
/// `FusedWexpArm::col_extra`), so each block reveals `N_COLS · m` GF(p²)
/// evaluations of the element columns, plus `2·n_vars` sum-check functionals and
/// the opening's value. `m` is `SHARED_ALPHA_INSTANCES` lookup points + 2 degree-1
/// points + the zero-check point + the exp point + the emitted point: 7 on the
/// shared arm, 6 per block.
///
/// **Composed with v31's split sides (#108): unchanged.** The row side's own
/// `ζ_row` raises its claims through `sink.sm`, into the ROW-arity batch, which
/// is not collapsed; the element side's `ζ` is still one element point per α.
///
/// Under `ZKML_HIDE=activations` this column HIDES, and the pad does not absorb
/// evaluations: `K_MAX_OPENINGS` meters `open_ext` calls (`charge_open`), and
/// a mask-row opening "reveals exactly the value" (`hash_pcs`'s doc). So
/// this count is the whole linear leak of the column per proof. The bound it has
/// to keep is per slot: `2(m + 2·n_vars) < 2^n_vars` base equations against the
/// slot's `2^n_vars` unknowns, which is
/// `a_p2_hiding_column_yields_zero_entries_to_linear_extraction`. The verifier
/// REFUSES a block over the cap, so a change that adds a claim point (a third α,
/// one more opening point) is red until it is re-priced here.
pub const COL_POINTS_MAX: usize = crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES + 5;

pub const COL_EVALS_MAX: usize = N_COLS * COL_POINTS_MAX;

/// Slot variables of the fused ELEMENT-ARITY column: [`N_COLS`] = 7 slots padded
/// to 8, so 3. The eighth slot is ZERO filler since #109 P6: the
/// [`N_SM_SLOT_VARS`] idiom: and no claim point selects it.
pub const N_COL_SLOT_VARS: usize = N_COLS.next_power_of_two().trailing_zeros() as usize;
/// Slot variables of the fused ROW-ARITY column: [`N_SM_COLS`] = 3 slots padded
/// to 4, so 2. The fourth slot is ZERO filler and no claim point ever selects it
///: every point this arm builds has `slot < N_SM_COLS`.
pub const N_SM_SLOT_VARS: usize = 2;

pub fn fused_col_n_vars(p: &WexpParams) -> usize {
    p.n_vars() + N_COL_SLOT_VARS
}

pub fn fused_col_hides(private: bool, acts: bool) -> bool {
    assert!(
        !acts || wexp_fused_on(),
        "HidingPolicy::ACTIVATIONS requires ZKML_WEXP_FUSED=1. The fused \
         commitment and its mask layout cannot be replaced by per-column commitments."
    );
    private && acts
}

pub fn fused_col_n_vars_at(p: &WexpParams, hide: bool) -> usize {
    let base = fused_col_n_vars(p);
    base + crate::committed_rowscale::n_pad_vars(base, QUERIES, hide)
}

/// Every element-arity claim point zero-extended to [`fused_col_n_vars_at`] ,
/// one body, so prover and verifier cannot disagree about the extension. A
/// no-op when the class is off.
pub fn fused_col_claims(mut col: Vec<EvalClaim<E>>, nv: usize) -> Vec<EvalClaim<E>> {
    for c in col.iter_mut() {
        c.point.resize(nv, E::zero());
    }
    col
}

/// Arity of the fused row-arity commitment: the 3 `s_max` limbs, each already
/// zero-extended to [`sm_n_vars`], concatenated slot-major into 4 slots.
pub fn fused_sm_n_vars(n_row_vars: usize, private: bool) -> usize {
    sm_n_vars(n_row_vars, private) + N_SM_SLOT_VARS
}

/// **A CLAIM ON SLOT `s` AT `z` IS A CLAIM ON THE FUSION AT `[z ‖ bin(s)]`.**
/// [`crate::committed_rowscale`]'s idiom, and its
/// [`crate::committed_rowscale::slot_bits`]: the slot index little-endian in
/// the HIGH variables, which is what the row-major concatenation
/// `msg[slot·2^n + i]` makes a sub-cube. One body, so prover and verifier cannot
/// disagree about where a slot lives.
pub fn fused_point(z: &[E], slot: usize, n_slot_vars: usize) -> Vec<E> {
    let mut pt = z.to_vec();
    pt.extend(crate::committed_rowscale::slot_bits(slot, n_slot_vars));
    pt
}

pub struct FusedWexpArm {
    pub col_batch: crate::resident::reduce::BatchClaimsProof,
    /// **THE SLOT-COLLAPSE HOLES (#109 P2, wire v32).** The element-arity batch
    /// runs over `n_vars`, not the fusion's width: these are the slot values at
    /// each claim point that no claim names (24 per block on both the per-block
    /// and the shared arm), absorbed before the slot point `ρ` is squeezed ,
    /// [`crate::stark::attn::ext::verify_batch_slots_collapsed_ext`].
    pub col_extra: Vec<E>,
    pub col_open: LigeroProofExt,
    pub sm_batch: crate::resident::reduce::BatchClaimsProof,
    pub sm_open: LigeroProofExt,
}

pub const N_ZC_SLOTS: usize = 4;

/// LogUp slots, padded to a power of two: the residual's `(lo, t0)` pair and its
/// `hi` range, then the SAME two for `s_max`'s limbs. Four is already a power of
/// two, so `s_max`'s range check costs the LogUp witness a doubling
/// (`2n -> 4n`) and the merged TABLE: which is the expensive half at every
/// production shape: nothing at all.
///
/// **The PER-BLOCK arms only** (`Logup`, `FTree`). The shared-α arm: the one
/// every bundle ships: splits the same four slots into two sides by arity
/// ([`SplitSides`]), so its `s_max` slots cost `2·rows` leaves, not `2n`.
pub const N_LK_SLOTS: usize = 4;

pub fn merged_table(tab: &TabExp, hi_bits: u32, lambda: E, mu: E) -> Vec<E> {
    let mut tbl = tab.pair_table(lambda);
    tbl.extend((0u64..1u64 << hi_bits).map(|v| lift(B::from(v)) + mu));
    tbl
}

/// The MLE of the block's PUBLIC causal-mask INDICATOR `1{c > row_lo + r}`, in
/// closed form, at an arbitrary point.
///
/// Structurally [`crate::resident::attn::sound::causal_mask_mle`]: the same
/// prefix/greater-than recursion: restricted to one block and stripped of the
/// `−2^CAUSAL_MASK_MAGNITUDE_LOG2` factor, because here the mask is a SELECTOR
/// and not an addend. The query index's high bits are `row_lo`'s (constants);
/// its low `n_row_vars` bits are the point's row variables.
///
/// `point[0..n_col_vars]` are the key bits `c`, LSB first, then the row bits `r`.
pub fn block_mask_mle(p: &WexpParams, point: &[E]) -> E {
    let Some(row_lo) = p.mask else { return E::zero() };
    debug_assert_eq!(point.len(), p.n_vars());
    let one = E::one();
    let (mut prefix, mut acc) = (one, E::zero());
    // Bit k of the query index `i = row_lo + r`: a variable below n_row_vars,
    // a constant from `row_lo` at or above it. (`causal_blocks` always aligns
    // `row_lo` to `2^n_row_vars`, so the two never overlap.)
    for k in (0..p.n_col_vars).rev() {
        let y = point[k]; // key bit
        let x = if k < p.n_row_vars {
            point[p.n_col_vars + k]
        } else if (row_lo >> k) & 1 == 1 {
            one
        } else {
            E::zero()
        };
        acc += prefix * (one - x) * y;
        prefix *= x * y + (one - x) * (one - y);
    }
    acc
}

pub fn block_mask_column(p: &WexpParams) -> Vec<B> {
    let cm = p.cols() - 1;
    (0..p.rows() * p.cols())
        .map(|i| B::from(u64::from(is_masked(p.mask, i >> p.n_col_vars, i & cm))))
        .collect()
}

// ---------------------------------------------------------------------------
// The proof
// ---------------------------------------------------------------------------

pub struct CommittedWideExpProof {
    pub col_comms: Vec<LigeroCommitment>,
    /// The three ROW-ARITY column roots: [`SM_LO`], [`SM_T0`], [`SM_HI`].
    /// **`s_max` itself is no longer a field of this struct**; see [`SM_LO`].
    pub sm_comms: Vec<LigeroCommitment>,
    /// `SM_LO`, `SM_T0`, `SM_HI` at the LogUp point's ROW half: what the two
    /// `s_max` lookup slots are checked against.
    pub open_sm_lk: Vec<E>,
    pub open_sm_lk_proof: Vec<LigeroProofExt>,
    /// `SM_LO`, `SM_HI` at the emitted scaled claim's row point: what
    /// [`scaled_claim`] rebuilds `s_max` out of.
    pub sm_at: Vec<E>,
    pub sm_at_proof: Vec<LigeroProofExt>,

    pub denom: Vec<u64>,
    /// The merged lookup, in whichever arm [`wexp_ftree_on`] selected: see
    /// [`WexpLookup`].
    pub lookup: WexpLookup,
    pub open_lk: Vec<E>,
    pub open_lk_proof: Vec<LigeroProofExt>,
    /// The two DEGREE-1 slots, discharged by opening: [`D1_OPENS`] order.
    pub open_d1: Vec<E>,
    pub open_d1_proof: Vec<LigeroProofExt>,
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// `e` at the incoming exp claim's point.
    pub e_at: E,
    /// ONE opening on the as-built arm, NONE on the fused one: a `Vec` for
    /// exactly the reason every other `*_proof` field here is one, so that the
    /// fused arm's emptiness is spelled the same way at all eight sites.
    pub e_at_proof: Vec<LigeroProofExt>,
    /// `lo`, `hi` at the emitted scaled claim's point. `mm` there is
    /// [`block_mask_mle`], derived on both sides (#109 P6, wire v33).
    pub out_at: [E; 2],
    pub out_at_proof: Vec<LigeroProofExt>,
    /// **THE FUSED ARM** ([`wexp_fused_on`]), `wire::VERSION` 26. `Some` iff the
    /// proving process ran it, and then `col_comms` / `sm_comms` are ONE root
    /// each and every `*_proof` vector above is EMPTY: the VALUES stay, because
    /// the constraint arithmetic reads them; what leaves is the 29 separate
    /// Ligero openings. Which arm ran is a property of the PROCESS, screened for
    /// equality in [`verify_wexp_stage`] exactly as the lookup arm is.
    pub fused: Option<FusedWexpArm>,
}

pub const DOMAIN_TAG: &[u8] = b"zkml/committed-wide-exp/2pos/v1";

/// Absorb the public statement. Both sides call it identically, before any
/// challenge.
pub fn absorb_statement(
    transcript: &mut Transcript,
    p: &WexpParams,
    comms: &[LigeroCommitment],
    sm_comms: &[LigeroCommitment],
    denom: &[u64],
    pcs: &LigeroPcs,
) {
    transcript.absorb_bytes(DOMAIN_TAG);
    p.cfg.absorb(transcript);
    transcript.absorb_bytes(&(p.n_row_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(p.n_col_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(p.n_dim_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(p.mask.map_or(u64::MAX, |r| r as u64)).to_le_bytes());
    for cm in comms.iter().chain(sm_comms) {
        pcs.absorb_commitment_root(cm, transcript);
    }
    transcript.absorb_u64s(denom);
}

/// The RLC coefficients the constraint slots are folded with, and the two row
/// challenges. Squeezed AFTER the columns are bound.
struct Challenges {
    nu: [E; 8],
    tau: Vec<E>,
    theta: Vec<E>,
}

fn challenges(transcript: &mut Transcript, p: &WexpParams) -> Challenges {
    let nu0 = challenge_goldilocks2(transcript);
    let mut nu = [E::one(); 8];
    for k in 1..8 {
        nu[k] = nu[k - 1] * nu0;
    }
    let tau: Vec<E> = (0..p.n_vars()).map(|_| challenge_goldilocks2(transcript)).collect();
    let theta: Vec<E> = (0..p.n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    Challenges { nu, tau, theta }
}

/// `(f, g)` of every zero-check slot, as functions of the seven committed column
/// values and the mask `mm` at one point. Shared by the prover (per element,
/// over `B` lifted to `E`, `mm` read off [`block_mask_column`]) and the verifier
/// (once, over the openings, `mm` = [`block_mask_mle`] at the point): one body,
/// so a slot cannot be built one way and checked another.
///
/// Every slot's weight is `eq(τ,·)`; the one slot that used `eq(θ, row(·))` is
/// the row slot, which is now discharged by opening ([`D1_OPENS`]).
///
/// # `mm` is DERIVED, and the constraint system is the same one (#109 P6)
///
/// Each slot's `f` and `g` is AFFINE in the column values, so the stacked
/// sum-check's last claim `w̃(r)·f̃(r)·g̃(r)` is checked against the column
/// MLEs at `r`: and `mm`'s MLE at `r` is [`block_mask_mle`]`(r)` by
/// construction (`the_verifier_derived_block_mask_equals_the_committed_mm_column_at_every_point`).
/// Until v32 the verifier read `m̃m(r)` off an opening of a COMMITTED column
/// and pinned that column to the closed form with ONE more opening at the
/// emitted point (Schwartz–Zippel, `n_vars/p²`); now it computes the value the
/// tie was there to force. Same statement, one error term fewer. Slot 3 ,
/// `mm·(mm−1) = 0`: said that a PROVER-CHOSEN column was boolean; a public
/// indicator is boolean by construction, so the slot is gone and [`SLOT_ACTIVE`]
/// pads it. A prover that uses any other mask: one more causal position, say ,
/// now disagrees with the verifier's `mm` in slots 0 and 1 at that position and
/// the zero-check refuses it (`a_prover_that_unmasks_one_future_key_is_refused_by_the_derived_mask`).
fn slot_fg(c: &[E; N_COLS], mm: E, nu: &[E; 8], live_shift: E) -> [(E, E); N_ZC_SLOTS] {
    let u = c[C_LO] + live_shift * c[C_HI];
    let hm = c[C_HI] + mm;
    [
        // 0: zm·(hi+mm) = 0   and   hinv·(hi+mm) = 1 − zm
        (c[C_ZM] + nu[1] * c[C_HINV], hm),
        // 1: att·(att−1) = 0, att·mm = 0, att·u = 0
        (c[C_ATT], (c[C_ATT] - E::one()) + nu[2] * mm + nu[3] * u),
        // 2: −zm·t0   (pairs with the ν4·e term of the DISCHARGED slot, so that
        //    together they say e = zm·t0)
        (-nu[4] * c[C_ZM], c[C_T0]),
        // 3: the PAD: `mm·(mm−1) = 0` until v32; see above.
        (E::zero(), E::zero()),
    ]
}

/// Whether slot `j` carries a constraint. Three do since #109 P6 dropped the
/// mask's booleanity slot, and three pads to [`N_ZC_SLOTS`] = 4: slot 3 is the
/// pad, so round 0 skips it and its folds are zeros.
const SLOT_ACTIVE: [bool; N_ZC_SLOTS] = [true, true, true, false];

/// **The two DEGREE-1 slots, discharged by PCS opening**: `(column, at the row
/// point?)`, in the order the openings travel.
///
/// A slot whose `g` is the constant 1 contributes `Σ_i w(i)·f(i)` to the stacked
/// sum, and `f` is affine in the committed columns, so that sum IS a fixed
/// linear combination of MLE evaluations. Folding it through the sum-check buys
/// nothing the verifier cannot compute from openings at a point the transcript
/// already fixes:
///
/// * the **pointwise** slot `ν4·e + ν1·(zm − 1)` under `eq(τ,·)` is
///   `ν4·ẽ(τ) + ν1·(z̃m(τ) − 1)`, because `Σ_i eq(τ,i) = 1`;
/// * the **row** slot `att + ν6·e` under `eq(θ, row(i))` sums over the column
///   bits, and summing a multilinear over a variable is `2 ×` its value at
///   `½`: so it is `2^n_col_vars · (ãtt + ν6·ẽ)(½,…,½, θ)`.
///
/// The values are NOT handed to the verifier: each is checked by
/// `MultilinearPcsExt::verify_ext` against the column commitment that
/// [`absorb_statement`] bound before `τ` and `θ` were squeezed, and only then
/// does [`d1_value`] fold them into the sum-check's target. `τ`, `θ` and the
/// constant `½` are all derived, never read from the proof.
/// `a_forged_degree1_opening_at_tau_is_refused` and
/// `a_forged_degree1_row_opening_is_refused` execute the forgery that this
/// binding: and only this binding: refuses: one that leaves [`d1_value`], and
/// therefore the target, unchanged.
pub const D1_OPENS: [(usize, bool); 4] =
    [(C_E, false), (C_ZM, false), (C_ATT, true), (C_E, true)];

/// The two points [`D1_OPENS`] opens at: `τ`, and the ROW point
/// `(½,…,½, θ)`: column bits first, row bits after, the layout every other
/// point in this module uses.
pub fn d1_points(p: &WexpParams, tau: &[E], theta: &[E]) -> [Vec<E>; 2] {
    let half = lift(pow2::<B>(-1));
    let mut row = vec![half; p.n_col_vars];
    row.extend_from_slice(theta);
    [tau.to_vec(), row]
}

/// The stacked sum the two discharged slots would have contributed, from their
/// four openings in [`D1_OPENS`] order.
pub fn d1_value(p: &WexpParams, nu: &[E; 8], o: &[E]) -> E {
    let two_nc = lift(pow2::<B>(p.n_col_vars as i32));
    nu[4] * o[0] + nu[1] * (o[1] - E::one()) + two_nc * (o[2] + nu[6] * o[3])
}

/// The sum the stacked zero-check must equal: zero from every pointwise slot,
/// `1 + ν6·D(θ)` from the row slot.
fn zc_target(nu: &[E; 8], theta: &[E], denom: &[u64]) -> E {
    let eqr = eq_weights_ext(theta);
    let d: E = denom.iter().zip(&eqr).map(|(&d, &w)| w * lift(B::from(d))).sum();
    E::one() + nu[6] * d
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

/// **A BLOCK THAT HAS BEEN THROUGH PHASE 1: and the ONLY way to get one.**
///
/// Every field is private and this module holds the only constructor
/// ([`verify_wexp_stage`]), so a `StagedBlock` cannot be built anywhere else in
/// the workspace. That is the point: [`verify_wexp_shared_lookup`] takes
/// `&[StagedBlock]` and therefore **cannot run over a block whose columns were
/// not absorbed before it**, and it cannot run at all unless it is handed the
/// public block count of them.
///
/// # What this replaces, and what the prose was worth
///
/// Until `wire::VERSION` 25 phase 1 returned a bare `u32` and the ordering was a
/// sentence in [`crate::logup_ftree_verify::verify_ftree_shared_with`]'s doc
/// ("the caller MUST have absorbed every block's committed columns before
/// calling"). `redteam_sharedalpha::a_side_chosen_after_alpha_cancels_an_
/// illegal_value_in_another_side` built the forgery that sentence was all that
/// stopped: an off-table `u` in one block and `v = 2α − u` in another, chosen
/// once α is known, summing to zero: and it is constructible the moment ONE
/// `verify_wexp_stage` call moves below the lookup. It cannot move below it now:
/// there is no way to produce the token phase 2 demands after phase 2 has run,
/// and phase 3 CONSUMES the token, so a block is staged exactly once.
///
/// # H3 is voided by the same ordering
///
/// The aggregated multiplicity column `M` is an unconstrained field vector ,
/// nothing range-checks it and nothing ties it to a count: and an `M` fitted to
/// a KNOWN α pays for any witness value whatsoever
/// (`redteam_sharedalpha::a_multiplicity_fitted_to_a_known_alpha_pays_for_any_
/// witness_at_all` does the arithmetic). What refuses it is that `M`'s root is
/// absorbed BEFORE the first α, so a fitted column moves α and the fit
/// evaporates. `M` is sound because of an ORDER, and for no other reason ,
/// which is why the order is a type.
pub struct StagedBlock<'a> {
    p: &'a WexpParams,
    proof: &'a CommittedWideExpProof,
    hib: u32,
    /// The run's privacy bit, from `AttnPublic::private_run`: see
    /// [`verify_wexp_block_finish`]. Carried so the width and hiding class the
    /// `s_max` limbs were STAGED under cannot differ from the ones they are
    /// OPENED under.
    private: bool,
    /// `HidingPolicy::ACTIVATIONS`, staged for the same reason.
    acts: bool,
}

impl<'a> StagedBlock<'a> {
    /// The DERIVED `hi_bits` phase 1 computed from the table's config.
    pub fn hi_bits(&self) -> u32 {
        self.hib
    }
    /// The run's privacy bit, as staged.
    pub fn is_private(&self) -> bool {
        self.private
    }
}

/// **PHASE 1 of the block verifier: every screen that runs before a challenge is
/// squeezed, then the statement absorb.** Split out for the SHARED-α arm, which
/// has to absorb EVERY block's columns before it may squeeze the layer's α's
/// ([`crate::logup_ftree_verify::verify_ftree_shared_with`]). The per-block arms
/// call it too, so there is one body and a screen cannot hold on one arm only.
///
/// Returns the [`StagedBlock`] token: read its doc for why this is not a `u32`.
pub fn verify_wexp_stage<'a>(
    p: &'a WexpParams,
    tab: &TabExp,
    transcript: &mut Transcript,
    proof: &'a CommittedWideExpProof,
    // **IS THIS RUN PRIVATE?**: `AttnPublic::private_run`, stored on the token
    // and read by phase 3. Nothing here branches on it: the `s_max` roots
    // [`absorb_statement`] binds are the same bytes either way, and the width
    // and hiding class it decides are phase 3's.
    private: bool,
    // `HidingPolicy::ACTIVATIONS` off the statement: `AttnPublic::
    // hide_activations`. Staged with `private`; see [`fused_col_hides`].
    acts: bool,
) -> Option<StagedBlock<'a>> {
    let (rows, cols) = (p.rows(), p.cols());
    if tab.cfg != p.cfg || tab.t.len() != 1usize << tab.live_bits {
        return None;
    }
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    // **THE FUSED-ARM SCREEN, and it is an EQUALITY like the lookup arm's.** The
    // arm is a property of the PROCESS, read from the same flag on both sides;
    // a proof that carries the other arm's shape is refused here, before a
    // single root is absorbed, rather than parsed into whichever argument its
    // own lengths suggest.
    let fused = wexp_fused_on();
    // **THE ACTIVATION CLASS'S PRECONDITION, ON THE AUDITOR'S SIDE TOO**
    // (`fix-one-grep-for-siblings`): `fused_col_hides` panics by name when
    // `ZKML_HIDE=activations` is set without the fusion, and an auditor
    // configured that way would otherwise derive an OPEN class and refuse an
    // honest hiding proof with a `v.len()` mismatch instead of the reason.
    // Read here, unconditionally, and discarded: phase 3 derives it again from
    // the same one function.
    let _ = fused_col_hides(private, acts);
    if proof.fused.is_some() != fused {
        return None;
    }
    let (n_col_roots, n_sm_roots) = if fused { (1, 1) } else { (N_COLS, N_SM_COLS) };
    if proof.col_comms.len() != n_col_roots
        || proof.sm_comms.len() != n_sm_roots
        || proof.denom.len() != rows
    {
        return None;
    }
    // **`s_max` IS STILL BOUNDED: the check moved, it did not go.** The reveal
    // path screened every published `s_max` with `smax_ok`: an exact dyadic at
    // `frac_bits` of magnitude below `2^MAX_SMAX_BITS`, so that a reconstructed
    // scaled score is an integer and field equality is integer equality. With the
    // value committed there is nothing to screen, so both halves are enforced by
    // CONSTRUCTION instead: `s_max` is only ever read as
    // `(SM_LO + 2^live·SM_HI − OFF)·2^-frac` ([`scaled_claim`]), which is exact at
    // `frac_bits` for any limbs at all, and the two lookup slots below bound the
    // limbs to `live_bits + hi_bits = span + 1` bits. This clause is what keeps
    // that width inside the old one: it is the SAME accept set, restricted.
    if tab.live_bits + hib > crate::stark::wide_exp_ext::MAX_SMAX_BITS {
        return None;
    }
    // The denominator is REVEALED now, so it needs the tight shape bound the
    // reveal path derived for it; the row slot below ties it to `Σ_c e`, and
    // this keeps that field tie an INTEGER tie (`d < p`).
    let ceiling = crate::stark::wide_exp_ext::denominator_ceiling(cols, &p.cfg)?;
    if proof.denom.iter().any(|&d| (d as u128) > ceiling) {
        return None;
    }

    if proof.lookup.arm() != wexp_arm() {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    absorb_statement(transcript, p, &proof.col_comms, &proof.sm_comms, &proof.denom, &pcs);
    Some(StagedBlock { p, proof, hib, private, acts })
}

/// **PHASE 2, SHARED-α: ONE λ, μ and [`SHARED_ALPHA_INSTANCES`] α's for a whole
/// layer's blocks.**
///
/// Every block arrives as a [`StagedBlock`], which is the type-level statement
/// that phase 1 ran over it before any of this function's challenges existed.
/// `n_blocks` is the layer's PUBLIC block count (`causal_blocks × n_q_heads`),
/// and a `staged` of any other length is refused: the lookup cannot run without
/// every block staged, which is the runtime half of the same obligation.
///
/// Returns `(λ, μ)` and, per block and in the same order, each instance's
/// `(ζ_b, w_b(ζ_b))` pair: the same pairs [`verify_wexp_block_finish`] gets out
/// of the per-block arms, so phase 3 is arm-independent.
pub fn verify_wexp_shared_lookup<'a, 'b>(
    tab: &TabExp,
    staged: &'b [StagedBlock<'a>],
    n_blocks: usize,
    shared: &FTreeSharedTableProof,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?**: the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(E, E, Vec<[LkPoint<(Vec<E>, E)>; SHARED_ALPHA_INSTANCES]>)> {
    // THE PUBLIC BLOCK COUNT, and it is a screen and not an assertion: a layer
    // that staged `B − 1` blocks and then ran the lookup would be checking the
    // table side against a witness union that is missing one block's leaves.
    if staged.is_empty() || staged.len() != n_blocks {
        return None;
    }
    // One table for the layer, so one `hi_bits`: the blocks differ in arity,
    // never in the config the table is derived from. And ONE privacy bit: every
    // token must have been staged under the run this lookup is hiding for, or
    // the `s_max` limbs were committed at a width phase 3 will not open at.
    let hib = staged[0].hib;
    if staged.iter().any(|st| st.hib != hib || st.private != private) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    // λ and μ are SHARED TOO, and they have to be: the table every block's
    // witness side is checked against is `merged_table(tab, hib, λ, μ)`, so a
    // per-block λ would be a per-block table and there would be nothing to share.
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = merged_table(tab, hib, lambda, mu);
    // TWO sides per block, ELEMENT then ROW ([`SplitSides`]), with their arities
    // DERIVED from the block's public shape: never from the side's own layer
    // count, which `verify_side` screens against these.
    let mut sides = Vec::with_capacity(2 * staged.len());
    let mut n_vars = Vec::with_capacity(2 * staged.len());
    for st in staged {
        let WexpLookup::FTreeShared(insts) = &st.proof.lookup else { return None };
        sides.push(crate::logup_ftree_verify::SharedBlockSides(std::array::from_fn(
            |k| &insts[k].elem,
        )));
        sides.push(crate::logup_ftree_verify::SharedBlockSides(std::array::from_fn(
            |k| &insts[k].row,
        )));
        n_vars.extend(split_side_vars(st.p));
    }
    let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
    // **THE FLOOR IS A GATE**: `wire::VERSION` 25. The one-α arm was `2^-97.5`
    // at the reference layer against a `2^-100` floor and nothing computed it;
    // this refuses the shape rather than proving over it. It is public-shape
    // arithmetic on both sides, so an honest prover never reaches it.
    if crate::logup_ftree_verify::shared_alpha_soundness_bits(&n_vars, n_t)
        < crate::hash_pcs::MIN_SOUNDNESS_BITS
    {
        return None;
    }
    let hide_m = crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
    let out = verify_ftree_shared(&table, &n_vars, &sides, shared, &pcs, transcript, hide_m)?;
    // Re-pair the flat side list per block: entry `2b` is block `b`'s element
    // side, `2b + 1` its row side.
    let mut it = out.into_iter();
    let mut per_block = Vec::with_capacity(staged.len());
    while let (Some(e), Some(r)) = (it.next(), it.next()) {
        let [e0, e1] = e;
        let [r0, r1] = r;
        per_block.push([
            LkPoint::Split { elem: e0, row: r0 },
            LkPoint::Split { elem: e1, row: r1 },
        ]);
    }
    (per_block.len() == staged.len()).then_some((lambda, mu, per_block))
}

/// Verify one committed 2-position wide-exp block.
///
/// Returns the emitted scaled-scores claim and the per-row softmax denominators
/// as exact integers: the same pair
/// [`crate::stark::wide_exp_ext::verify_wide_exp_block_ext`] plus
/// [`crate::stark::wide_exp_ext::exp_denominators`] return, so the caller's
/// requant tie is unchanged.
///
/// The three phases are [`verify_wexp_stage`], the per-block lookup below, and
/// [`verify_wexp_block_finish`]. **The SHARED-α arm does not come through here**
///: it runs phase 1 for every block of the layer, then one
/// [`verify_wexp_shared_lookup`], then phase 3 per block: so this function
/// refuses it outright (phase 1's arm screen does).
pub fn verify_committed_wide_exp(
    p: &WexpParams,
    tab: &TabExp,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &CommittedWideExpProof,
    // **IS THIS RUN PRIVATE?**: the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(EvalClaim<E>, Vec<u128>)> {
    let staged = verify_wexp_stage(p, tab, transcript, proof, private, wexp_activations_hide_on())?;
    let hib = staged.hib;
    let n_vars = p.n_vars();
    let pcs = LigeroPcs { queries: QUERIES };

    // ---- the merged lookup (4 slots) --------------------------------------
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = merged_table(tab, hib, lambda, mu);
    let lk_vars = n_vars + N_LK_SLOTS.trailing_zeros() as usize;
    // NO LIFT: see [`WexpLookup`]. `table` and the virtual witness are already
    // GF(p²)-valued on this argument, because λ and μ have to be.
    let (pt_b, want_w_b) = match &proof.lookup {
        WexpLookup::Logup(inst) => {
            verify_logup_virtual_ext(&table, lk_vars, &pcs, transcript, inst)?
        }
        WexpLookup::FTree(f) => {
            let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
            let hide_m =
                crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
            verify_ftree_virtual(&table, lk_vars, &pcs, transcript, f, hide_m)?
        }
        // Unreachable: the arm screen in `verify_wexp_stage` already refused it.
        WexpLookup::FTreeShared(_) => return None,
    };
    drop(table);
    let pts = [LkPoint::Broadcast((pt_b, want_w_b))];
    verify_wexp_block_finish(staged, tab, lambda, mu, &pts, exp_claim, transcript)
}

enum WexpSink<'a> {
    Direct(&'a LigeroPcs),
    Fused { col: Vec<EvalClaim<E>>, sm: Vec<EvalClaim<E>> },
}

impl WexpSink<'_> {
    /// One element-arity claim: `cols[slot]` at `z`, value `v`.
    #[allow(clippy::too_many_arguments)]
    fn col(
        &mut self,
        proof: &CommittedWideExpProof,
        slot: usize,
        z: &[E],
        v: E,
        pf: Option<&LigeroProofExt>,
        n_vars: usize,
        t: &mut Transcript,
    ) -> bool {
        match self {
            WexpSink::Direct(pcs) => match pf {
                Some(pf) => pcs.verify_ext(&proof.col_comms[slot], z, v, pf, n_vars, t),
                None => false,
            },
            WexpSink::Fused { col, .. } => {
                col.push(EvalClaim { point: fused_point(z, slot, N_COL_SLOT_VARS), value: v });
                true
            }
        }
    }

    /// One row-arity `s_max` limb claim. The commitment is REBUILT at the
    /// derived hiding class on both arms, for the reason [`sm_n_vars`] gives.
    #[allow(clippy::too_many_arguments)]
    fn sm(
        &mut self,
        proof: &CommittedWideExpProof,
        slot: usize,
        z: &[E],
        v: E,
        pf: Option<&LigeroProofExt>,
        sm_nv: usize,
        private: bool,
        t: &mut Transcript,
    ) -> bool {
        match self {
            WexpSink::Direct(pcs) => match pf {
                Some(pf) => pcs.verify_ext(
                    &LigeroCommitment::with_hiding(proof.sm_comms[slot].root, private),
                    z,
                    v,
                    pf,
                    sm_nv,
                    t,
                ),
                None => false,
            },
            WexpSink::Fused { sm, .. } => {
                sm.push(EvalClaim { point: fused_point(z, slot, N_SM_SLOT_VARS), value: v });
                true
            }
        }
    }

    /// **THE FUSED DISCHARGE.** Both claim lists reduced to one point each by
    /// [`crate::resident::reduce::verify_batch_claims`], then one `verify_ext`
    /// per commitment. No-op on the as-built arm, where every claim was already
    /// discharged where it was raised.
    ///
    /// ORDER: element-arity batch, element-arity opening, row-arity batch,
    /// row-arity opening. The prover's twin writes them in the same order, and
    /// each batch absorbs its whole claim list before squeezing its own `α`
    /// (`verify_batch_n_core_ext`), so no challenge here precedes the values it
    /// weighs.
    fn discharge(
        self,
        proof: &CommittedWideExpProof,
        p: &WexpParams,
        private: bool,
        acts: bool,
        t: &mut Transcript,
    ) -> Option<()> {
        let (col, sm) = match self {
            WexpSink::Direct(_) => return Some(()),
            WexpSink::Fused { col, sm } => (col, sm),
        };
        let f = proof.fused.as_ref()?;
        let pcs = LigeroPcs { queries: QUERIES };
        // **THE ACTIVATION HIDING CLASS IS DERIVED, EXACTLY LIKE `s_max`'s.**
        // `fused_col_hides` is `private` (off the statement) AND the process's
        // `ZKML_HIDE=activations`; nothing is decoded from the proof, and
        // `LigeroCommitment::get` ships only a root, so a prover cannot declare
        // a class. `verify_ext` then refuses in BOTH directions: an open
        // commitment where hiding is expected disagrees about `v.len()` and
        // about the mask row, and a hiding one where open is expected does the
        // same with the sign flipped.
        let hide_col = fused_col_hides(private, acts);
        let cnv = fused_col_n_vars_at(p, hide_col);
        let col = fused_col_claims(col, cnv);
        // THE EVALUATION BUDGET: [`COL_EVALS_MAX`]. Claims plus holes is
        // `N_COLS · m` on an honest block, so this caps `m`.
        if col.len() + f.col_extra.len() > COL_EVALS_MAX {
            return None;
        }
        // SLOT-COLLAPSED (#109 P2): over `n_vars`, with `ρ` squeezed after the
        // claims and the holes; the emitted point is `r ‖ ρ ‖ 0^pad`, a point of
        // the same fused multilinear, opened below exactly as before.
        let c = {
            let _g = crate::profile::scope("vfy.batch");
            crate::stark::attn::ext::verify_batch_slots_collapsed_ext(
                p.n_vars(),
                N_COL_SLOT_VARS,
                N_COLS,
                cnv,
                &col,
                &f.col_extra,
                &f.col_batch.sumcheck,
                f.col_batch.f_final,
                t,
            )?
        };
        if !pcs.verify_ext(
            &LigeroCommitment::with_hiding(proof.col_comms[0].root, hide_col),
            &c.point,
            c.value,
            &f.col_open,
            cnv,
            t,
        ) {
            return None;
        }
        let snv = fused_sm_n_vars(p.n_row_vars, private);
        let c = crate::resident::reduce::verify_batch_claims(snv, &sm, t, &f.sm_batch)?;
        if !pcs.verify_ext(
            &LigeroCommitment::with_hiding(proof.sm_comms[0].root, private),
            &c.point,
            c.value,
            &f.sm_open,
            snv,
            t,
        ) {
            return None;
        }
        Some(())
    }
}

pub fn verify_wexp_block_finish(
    staged: StagedBlock<'_>,
    tab: &TabExp,
    lambda: E,
    mu: E,
    pts: &[LkPoint<(Vec<E>, E)>],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, Vec<u128>)> {
    // **IS THIS RUN PRIVATE?** rides on the TOKEN: the statement's
    // `hiding.weights() || hiding.x0()`, threaded from `AttnPublic::private_run`
    // into `verify_wexp_stage` and carried here, exactly as the prover's
    // `StagedWexpBlock::private` is. It decides the `s_max` limb columns' WIDTH
    // and their hiding class at once ([`sm_n_vars`]): both are DERIVED, neither
    // is on the wire, and the commitment is REBUILT at the derived class below
    // rather than compared against a decoded bit. On the token rather than a
    // parameter so that the bit phase 1 staged with and the bit phase 3 opens
    // with cannot differ.
    let (p, proof, private, acts) = (staged.p, staged.proof, staged.private, staged.acts);
    let n_vars = p.n_vars();
    if pts.is_empty() || exp_claim.point.len() != n_vars {
        return None;
    }
    // **THE FORM SCREEN.** A shared-arm proof is finished with `Split` claims
    // and nothing else, a per-block one with `Broadcast`; every point has
    // exactly the arity its side was proven at. The caller derives `pts` from
    // the lookup it verified, so this refuses a wiring defect, not a forgery ,
    // but a broadcast claim on a split proof would read the row slots off the
    // ELEMENT side, which never contained them.
    let shared = matches!(proof.lookup, WexpLookup::FTreeShared(_));
    let [ne, nr] = split_side_vars(p);
    let form_ok = |pt: &LkPoint<(Vec<E>, E)>| match pt {
        LkPoint::Broadcast((z, _)) => {
            !shared && z.len() == n_vars + N_LK_SLOTS.trailing_zeros() as usize
        }
        LkPoint::Split { elem, row } => shared && elem.0.len() == ne && row.0.len() == nr,
    };
    if !pts.iter().all(form_ok) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    // **WHERE EVERY OPENING IN THIS BODY GOES.** One seam, chosen ONCE from the
    // shape `verify_wexp_stage` has already screened against the process's own
    // flag.
    let mut sink = if proof.fused.is_some() {
        WexpSink::Fused { col: Vec::with_capacity(COL_CLAIMS), sm: Vec::with_capacity(SM_CLAIMS) }
    } else {
        WexpSink::Direct(&pcs)
    };
    let opens = proof.fused.is_none();

    let ni = pts.len();
    if proof.open_lk.len() != N_COLS * ni
        || proof.open_lk_proof.len() != if opens { N_COLS * ni } else { 0 }
    {
        return None;
    }
    if proof.open_sm_lk.len() != N_SM_COLS * ni
        || proof.open_sm_lk_proof.len() != if opens { N_SM_COLS * ni } else { 0 }
    {
        return None;
    }
    // The `s_max` limbs' committed width: `n_row_vars` on an open run, 13 under
    // a private one. See [`sm_n_vars`].
    let sm_nv = sm_n_vars(p.n_row_vars, private);
    for (k, lk) in pts.iter().enumerate() {
        let (elem, row) = match lk {
            LkPoint::Broadcast(e) => (e, None),
            LkPoint::Split { elem, row } => (elem, Some(row)),
        };
        let pt_b = &elem.0;
        let lk_lo = pt_b[..n_vars].to_vec();
        for c in 0..N_COLS {
            let i = k * N_COLS + c;
            if !sink.col(
                proof,
                c,
                &lk_lo,
                proof.open_lk[i],
                proof.open_lk_proof.get(i),
                n_vars,
                transcript,
            ) {
                return None;
            }
        }
        // The two `s_max` slots are the row-arity columns BROADCAST over the
        // column bits, and the multilinear extension of a broadcast is the row
        // column's own extension at the row half of the point ,
        // `Σ_c eq(c, x_c) = 1`. So the opening is at `pt_b`'s row variables, and
        // it is a row-arity opening.
        //
        // **AND IT IS PER INSTANCE, not once.** Each α gives its own `ζ_k`, so
        // `slot2`/`slot3` below are `SM_LO`/`SM_T0`/`SM_HI` evaluated at THAT
        // instance's row point; one opening would leave the other instance's
        // `want_w_b` tied to nothing. The claim is a function of `ζ_k` and is
        // not instance-independent.
        //
        // **THE WIDTH AND THE CLASS ARE BOTH DERIVED.** [`sm_n_vars`]
        // zero-extends the limb columns to a width the hiding pad is legal at,
        // and the commitment is REBUILT with the derived bit: `proof_wire`'s
        // `LigeroCommitment::get` carries only the root, so an out-of-process
        // auditor's decoded `hide` is `false` unconditionally and comparing it
        // would refuse every honest hiding proof that crossed a file.
        // `verify_ext` then refuses in BOTH directions: an unpadded opening
        // against a derived `true` fails the `(true, Some(r))` arm, a padded one
        // against a derived `false` fails `(false, None)`.
        //
        // **SPLIT FORM** ([`SplitSides`]): the row slots were their own side, so
        // the row point is that side's `ζ_row` minus its slot bit, not the row
        // half of the element side's point.
        let row_pt = match row {
            None => &pt_b[p.n_col_vars..n_vars],
            Some((zr, _)) => &zr[..p.n_row_vars],
        };
        let lk_row = sm_point(row_pt, p.n_row_vars, private);
        for c in 0..N_SM_COLS {
            let i = k * N_SM_COLS + c;
            if !sink.sm(
                proof,
                c,
                &lk_row,
                proof.open_sm_lk[i],
                proof.open_sm_lk_proof.get(i),
                sm_nv,
                private,
                transcript,
            ) {
                return None;
            }
        }
        // Rebuild the (virtual) lookup witness at `pt_b` from the constituents.
        let (o, sm) = (&proof.open_lk[k * N_COLS..], &proof.open_sm_lk[k * N_SM_COLS..]);
        let eqhi = eq_weights_ext(&pt_b[n_vars..]);
        let slot0 = o[C_LO] + lambda * o[C_T0];
        let slot1 = o[C_HI] + mu;
        let slot2 = sm[SM_LO] + lambda * sm[SM_T0];
        let slot3 = sm[SM_HI] + mu;
        let ok = match row {
            None => eqhi[0] * slot0 + eqhi[1] * slot1 + eqhi[2] * slot2 + eqhi[3] * slot3 == elem.1,
            Some((zr, want_r)) => {
                let eqr = eq_weights_ext(&zr[p.n_row_vars..]);
                eqhi[0] * slot0 + eqhi[1] * slot1 == elem.1
                    && eqr[0] * slot2 + eqr[1] * slot3 == *want_r
            }
        };
        if !ok {
            return None;
        }
    }

    // ---- the two DEGREE-1 slots, by OPENING --------------------------------
    let ch = challenges(transcript, p);
    if proof.open_d1.len() != D1_OPENS.len()
        || proof.open_d1_proof.len() != if opens { D1_OPENS.len() } else { 0 }
    {
        return None;
    }
    let d1_pts = d1_points(p, &ch.tau, &ch.theta);
    for (k, &(col, at_row)) in D1_OPENS.iter().enumerate() {
        if !sink.col(
            proof,
            col,
            &d1_pts[usize::from(at_row)],
            proof.open_d1[k],
            proof.open_d1_proof.get(k),
            n_vars,
            transcript,
        ) {
            return None;
        }
    }

    // ---- the stacked zero-check -------------------------------------------
    // The discharged slots leave the sum-check and enter the TARGET. Same scalar
    // equation as when all six were stacked, so the claim is unchanged: but the
    // two summands now come from openings the clause above bound, not from a
    // field the proof carries.
    let target = zc_target(&ch.nu, &ch.theta, &proof.denom) - d1_value(p, &ch.nu, &proof.open_d1);
    let (zpt, zprod) =
        verify3_ext(target, n_vars + N_ZC_SLOTS.trailing_zeros() as usize, &proof.zc, transcript)?;
    let zlo = zpt[..n_vars].to_vec();
    if proof.open_zc.len() != N_COLS
        || proof.open_zc_proof.len() != if opens { N_COLS } else { 0 }
    {
        return None;
    }
    for c in 0..N_COLS {
        if !sink.col(
            proof,
            c,
            &zlo,
            proof.open_zc[c],
            proof.open_zc_proof.get(c),
            n_vars,
            transcript,
        ) {
            return None;
        }
    }
    let mut cols_at = [E::zero(); N_COLS];
    cols_at.copy_from_slice(&proof.open_zc);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    // `mm` at the zero-check point is DERIVED, never read off the proof: see
    // [`slot_fg`].
    let fg = slot_fg(&cols_at, block_mask_mle(p, &zlo), &ch.nu, live_shift);
    let zeqhi = eq_weights_ext(&zpt[n_vars..]);
    // Every remaining slot weighs `eq(τ,·)`, closed-form here.
    let eq_tau = eq_point(&ch.tau, &zlo);
    let (mut fv, mut gv, mut wv) = (E::zero(), E::zero(), E::zero());
    for j in 0..N_ZC_SLOTS {
        if !SLOT_ACTIVE[j] {
            continue;
        }
        wv += zeqhi[j] * eq_tau;
        fv += zeqhi[j] * fg[j].0;
        gv += zeqhi[j] * fg[j].1;
    }
    if fv != proof.zc_f || gv != proof.zc_g || zprod != wv * fv * gv {
        return None;
    }

    // ---- the exp claim ------------------------------------------------------
    if proof.e_at_proof.len() != usize::from(opens) {
        return None;
    }
    if !sink.col(
        proof,
        C_E,
        &exp_claim.point,
        proof.e_at,
        proof.e_at_proof.first(),
        n_vars,
        transcript,
    ) {
        return None;
    }
    if proof.e_at != exp_claim.value {
        return None;
    }

    // ---- the emitted scaled claim -------------------------------------------
    let pt_s = crate::stark::wide_exp_ext::post_reveal_point(transcript, n_vars);
    if proof.out_at_proof.len() != if opens { 2 } else { 0 } {
        return None;
    }
    for (k, &col) in [C_LO, C_HI].iter().enumerate() {
        if !sink.col(
            proof,
            col,
            &pt_s,
            proof.out_at[k],
            proof.out_at_proof.get(k),
            n_vars,
            transcript,
        ) {
            return None;
        }
    }
    // **NO MASK TIE SINCE v33.** It pinned a committed `mm` column to
    // [`block_mask_mle`] by one opening here; `mm` is no longer committed, and
    // [`scaled_claim`] evaluates the closed form at `pt_s` itself.
    // **`s_max` AT THE EMITTED POINT IS OPENED, NOT HANDED.** The claim the
    // caller chains is `s̃max(ρ) − …`, and `ρ` is `pt_s`'s row half. Two
    // openings against the roots `absorb_statement` bound before a single
    // challenge was squeezed; the LogUp above is what bounds the same two
    // columns' limbs.
    let out_row = sm_point(&pt_s[p.n_col_vars..], p.n_row_vars, private);
    if proof.sm_at.len() != 2 || proof.sm_at_proof.len() != if opens { 2 } else { 0 } {
        return None;
    }
    for (k, &col) in [SM_LO, SM_HI].iter().enumerate() {
        if !sink.sm(
            proof,
            col,
            &out_row,
            proof.sm_at[k],
            proof.sm_at_proof.get(k),
            sm_nv,
            private,
            transcript,
        ) {
            return None;
        }
    }
    // **AND THE FUSED ARM'S ONE DISCHARGE**: after every claim is raised, and
    // after `pt_s`, which is the last point any of them lives at. On the
    // as-built arm this is a no-op and no byte of the transcript moves.
    let claim = scaled_claim(p, tab, &proof.sm_at, &proof.out_at, pt_s);
    sink.discharge(proof, p, private, acts, transcript)?;
    let d_int: Vec<u128> = proof.denom.iter().map(|&d| d as u128).collect();
    Some((claim, d_int))
}

/// The emitted scaled-scores claim, from FOUR openings: two of the
/// element-arity columns and two of the row-arity `s_max` limbs: and the
/// closed-form mask [`block_mask_mle`]`(pt_s)` (an opening of a committed `mm`
/// column until #109 P6).
///
/// **Byte-for-byte the reveal path's own reconstruction**
/// (`scaled = s_max − rho·2^-frac − 2^CAUSAL_MASK_MAGNITUDE_LOG2·1{masked}`),
/// re-expressed at a point: `rho = u − OFF·mm` and `u = lo + 2^live·hi` are both
/// LINEAR in committed columns, and the mask term is the public closed form.
/// So the claim the caller chains is the same
/// object it was before, and no sum-check is needed to produce it.
///
/// `s_max` is now the SAME shape: `s_max = (SM_LO + 2^live·SM_HI − OFF)·2^-frac`,
/// linear in two committed row-arity columns, so its evaluation at `pt_s`'s row
/// half comes out of two openings rather than out of a published vector.
pub fn scaled_claim(
    p: &WexpParams,
    tab: &TabExp,
    sm_at: &[E],
    out_at: &[E; 2],
    pt_s: Vec<E>,
) -> EvalClaim<E> {
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    let u_at = out_at[0] + live_shift * out_at[1];
    let off = lift(embed_i128(p.off()));
    let mm_at = block_mask_mle(p, &pt_s);
    let rho_at = u_at - off * mm_at;
    let inv = lift(pow2::<B>(-(p.cfg.frac_bits as i32)));
    let mask_off = lift(crate::stark::wide_exp_ext::mask_offset());
    let smax_at = (sm_at[0] + live_shift * sm_at[1] - off) * inv;
    let value = smax_at - rho_at * inv - mask_off * mm_at;
    EvalClaim { point: pt_s, value }
}

fn eq_point(tau: &[E], p: &[E]) -> E {
    tau.iter()
        .zip(p)
        .map(|(&t, &x)| t * x + (E::one() - t) * (E::one() - x))
        .fold(E::one(), |a, b| a * b)
}

#[inline]
pub fn embed_i128(v: i128) -> B {
    if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
}

// ---------------------------------------------------------------------------
// The honest witness: shared, so the prover cannot build a different object
// from the one the gates check.
// ---------------------------------------------------------------------------

/// The seven element-arity committed columns of one block, the three row-arity
/// `s_max` limb columns, and the one revealed row vector left (`denom`).
///
/// `mm` is the PROVER's mask column: [`block_mask_column`] on an honest
/// witness. It is never committed and never on the wire (#109 P6): the
/// zero-check reads it, and the verifier evaluates [`block_mask_mle`] in its
/// place, so a witness carrying any other mask is refused.
pub struct WexpWitness {
    pub cols: Vec<Vec<B>>,
    pub mm: Vec<B>,
    pub sm: Vec<Vec<B>>,
    pub denom: Vec<u64>,
}

/// The three row-arity `s_max` limb columns: [`SM_LO`], [`SM_T0`], [`SM_HI`].
///
/// `None` exactly where the reveal path's `smax_ok` would have refused, and no
/// wider: the value must be an exact dyadic at `frac_bits` (else
/// [`crate::wide::decompose_exact_dyadic`] refuses) whose offset form
/// `s_max·2^frac + OFF` fits `live_bits + hi_bits = span + 1` bits. An honest
/// `s_max` is a scaled score, so `|s_max·2^frac| < 2^(span−1)` and the offset
/// form sits in the middle half of the range.
pub fn smax_columns(p: &WexpParams, tab: &TabExp, s_max: &[B]) -> Option<Vec<Vec<B>>> {
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    if s_max.len() != p.rows() || tab.live_bits + hib > crate::stark::wide_exp_ext::MAX_SMAX_BITS {
        return None;
    }
    let live_mask = (1u64 << tab.live_bits) - 1;
    let mut sm: Vec<Vec<B>> = vec![Vec::with_capacity(p.rows()); N_SM_COLS];
    for &m in s_max {
        let (neg, mag) = crate::wide::decompose_exact_dyadic::<B>(
            m,
            p.cfg.frac_bits,
            crate::stark::wide_exp_ext::MAX_SMAX_BITS,
        )?;
        let signed = if neg { -(mag as i128) } else { mag as i128 };
        let v = signed + p.off();
        if v < 0 || v >= (1i128 << (tab.live_bits + hib)) {
            return None;
        }
        let (lo, hi) = ((v as u64) & live_mask, (v as u64) >> tab.live_bits);
        sm[SM_LO].push(B::from(lo));
        sm[SM_T0].push(B::from(tab.t[lo as usize]));
        sm[SM_HI].push(B::from(hi));
    }
    Some(sm)
}

/// Build the honest witness from the SAME `(s_max, rho)` the reveal path
/// produces. `None` exactly where an honest prover cannot proceed: a residual
/// outside the DERIVED span, or a row with no causal zero.
pub fn build_witness(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
) -> Option<WexpWitness> {
    let (rows, cols) = (p.rows(), p.cols());
    if s_max.len() != rows || rho.len() != rows * cols {
        return None;
    }
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    let off = p.off();
    let live_mask = (1u64 << tab.live_bits) - 1;
    let mut cs: Vec<Vec<B>> = vec![Vec::with_capacity(rows * cols); N_COLS];
    let mut denom = Vec::with_capacity(rows);
    let mm = block_mask_column(p);

    for r in 0..rows {
        let mut attained = None;
        let mut d: u128 = 0;
        for c in 0..cols {
            let i = r * cols + c;
            let m = !mm[i].is_zero();
            let u_int: i128 = rho[i] as i128 + if m { off } else { 0 };
            // The DERIVED span, enforced on the honest side too: over it, the
            // limbs would silently truncate and the verifier would refuse a
            // proof the prover thought it had built.
            if u_int < 0 || u_int >= (1i128 << (tab.live_bits + hib)) {
                return None;
            }
            let u = u_int as u64;
            let (lo, hi) = (u & live_mask, u >> tab.live_bits);
            let t0 = tab.t[lo as usize];
            let zm = u64::from(hi == 0 && !m);
            let e = zm * t0;
            let att = u64::from(!m && rho[i] == 0 && attained.is_none());
            if att == 1 {
                attained = Some(c);
            }
            d += e as u128;
            cs[C_LO].push(B::from(lo));
            cs[C_HI].push(B::from(hi));
            cs[C_T0].push(B::from(t0));
            cs[C_ZM].push(B::from(zm));
            let hm = B::from(hi) + B::from(u64::from(m));
            cs[C_HINV].push(if hm.is_zero() { B::zero() } else { inv_of(hm) });
            cs[C_E].push(B::from(e));
            cs[C_ATT].push(B::from(att));
        }
        attained?; // no causal zero in this row: `s_max` is not attained
        denom.push(u64::try_from(d).ok()?);
    }
    Some(WexpWitness { cols: cs, mm, sm: smax_columns(p, tab, s_max)?, denom })
}

fn inv_of(b: B) -> B {
    use ark_ff::Field;
    b.inverse().expect("non-zero")
}

pub fn zc_columns_materialized(
    p: &WexpParams,
    tab: &TabExp,
    cols: &[Vec<B>],
    mm: &[B],
    nu: &[E; 8],
    tau: &[E],
) -> (Vec<E>, Vec<E>, Vec<E>) {
    use rayon::prelude::*;
    let n = p.rows() * p.cols();
    let eq_tau = eq_weights_ext(tau);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    // An inactive slot's three entries are zero, which is what the preallocation
    // already holds: so the pad costs a branch and no write.
    let mut w = vec![E::zero(); N_ZC_SLOTS * n];
    let mut f = vec![E::zero(); N_ZC_SLOTS * n];
    let mut g = vec![E::zero(); N_ZC_SLOTS * n];
    w.par_iter_mut().zip(f.par_iter_mut()).zip(g.par_iter_mut()).enumerate().for_each(
        |(t, ((wt, ft), gt))| {
            let (j, i) = (t / n, t % n);
            if !SLOT_ACTIVE[j] {
                return;
            }
            let mut cv = [E::zero(); N_COLS];
            for (k, item) in cv.iter_mut().enumerate() {
                *item = lift(cols[k][i]);
            }
            let fg = slot_fg(&cv, lift(mm[i]), nu, live_shift);
            *wt = eq_tau[i];
            *ft = fg[j].0;
            *gt = fg[j].1;
        },
    );
    (w, f, g)
}

/// [`zc_columns_materialized`] read one element at a time, for the prover's
/// `prove3_ext_stacked` (#109 P3): `(live, at)` with `at(i) = (w, [(f, g); slot])`
/// at stacked index `j·n + i`; a slot with `!live[j]` is all-zero in the
/// materialised columns and the consumer zeroes it. Same `slot_fg`, same
/// `eq(τ,·)`. `zc_rows_is_zc_columns_element_for_element` is the gate.
pub fn zc_rows<'a>(
    tab: &TabExp,
    cols: &'a [Vec<B>],
    mm: &'a [B],
    nu: &'a [E; 8],
    tau: &[E],
) -> ([bool; N_ZC_SLOTS], impl Fn(usize) -> (E, [[E; 2]; N_ZC_SLOTS]) + Sync + 'a) {
    let eq_tau = eq_weights_ext(tau);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    let at = move |i: usize| {
        let mut cv = [E::zero(); N_COLS];
        for (k, item) in cv.iter_mut().enumerate() {
            *item = lift(cols[k][i]);
        }
        let fg = slot_fg(&cv, lift(mm[i]), nu, live_shift);
        (eq_tau[i], fg.map(|(f, g)| [f, g]))
    };
    (SLOT_ACTIVE, at)
}

/// The (virtual) LogUp witness, [`N_LK_SLOTS`] slots of `n` each: slot 0 is
/// `lo + λ·t0`, slot 1 is `hi + μ`, and slots 2 and 3 are the same two folds over
/// `s_max`'s limbs, BROADCAST across each row's columns.
///
/// The broadcast is what makes the row-arity columns nameable at an
/// element-arity point: `g(c, r) = f(r)` extends to `f̃(x_r)`, so the verifier's
/// opening is at the row half of the LogUp point and the padding costs no extra
/// column. GF(p²)-valued: see [`merged_table`].
///
/// The PER-BLOCK arms' witness. It is [`lookup_witness_elem`] followed by
/// [`lookup_witness_row`] broadcast, so the shared arm's [`SplitSides`] are the
/// same leaf values with the broadcast copies removed: one body for both.
pub fn lookup_witness(p: &WexpParams, cols: &[Vec<B>], sm: &[Vec<B>], lambda: E, mu: E) -> Vec<E> {
    let n = cols[C_LO].len();
    let mut w = Vec::with_capacity(N_LK_SLOTS * n);
    w.extend(lookup_witness_elem(cols, lambda, mu));
    let row_w = lookup_witness_row(sm, lambda, mu);
    let rows = row_w.len() / 2;
    for slot in 0..2 {
        w.extend((0..n).map(|i| row_w[slot * rows + (i >> p.n_col_vars)]));
    }
    w
}

/// Slots 0 and 1: `lo + λ·t0` then `hi + μ`: over the `n` element positions:
/// the shared arm's ELEMENT side ([`SplitSides::elem`]).
pub fn lookup_witness_elem(cols: &[Vec<B>], lambda: E, mu: E) -> Vec<E> {
    let n = cols[C_LO].len();
    let mut w = Vec::with_capacity(2 * n);
    w.extend((0..n).map(|i| lift(cols[C_LO][i]) + lambda * lift(cols[C_T0][i])));
    w.extend((0..n).map(|i| lift(cols[C_HI][i]) + mu));
    w
}

/// Slots 2 and 3: `SM_LO + λ·SM_T0` then `SM_HI + μ`: ONCE PER ROW: the
/// shared arm's ROW side ([`SplitSides::row`]). `s_max` is a per-row value, so
/// this is every value the broadcast slots held, each once.
pub fn lookup_witness_row(sm: &[Vec<B>], lambda: E, mu: E) -> Vec<E> {
    let rows = sm[SM_LO].len();
    let mut w = Vec::with_capacity(2 * rows);
    w.extend((0..rows).map(|r| lift(sm[SM_LO][r]) + lambda * lift(sm[SM_T0][r])));
    w.extend((0..rows).map(|r| lift(sm[SM_HI][r]) + mu));
    w
}

/// The challenge squeeze, exposed so the prover half draws exactly what the
/// verifier does.
pub fn prover_challenges(
    transcript: &mut Transcript,
    p: &WexpParams,
) -> ([E; 8], Vec<E>, Vec<E>) {
    let c = challenges(transcript, p);
    (c.nu, c.tau, c.theta)
}

pub fn prover_zc_target(nu: &[E; 8], theta: &[E], denom: &[u64]) -> E {
    zc_target(nu, theta, denom)
}
