use crate::fasr_next::exp::cover;
use crate::fasr_next::field::{B, ChallengeField, eq_eval, table_mle};
use crate::fasr_next::fs::{FsChain, Tag, absorb_ext, challenges};
use crate::fasr_next::ft_stack::{Public, StackProof, verify_ft_stacked};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::site::Site;
use crate::fasr_next::sumcheck::verify_rounds;
use crate::fasr_next::tags::{RG_GAMMA, RG_MU, SC_CH, SC_FINALS, SC_ROW_POINT};
use zkml_verifier::db_commit::{
    DB_FINALS_MASKED, DB_MASK_COEFFS, DB_MASK_SUM_VALUES, DB_OPENING_UNITS_ADDED, DEN_PAD_COORDS, DEN_SLOTS, DEN_TREES, DbRefusal, DbWireCounts,
    DenCol, DenShape, DenTree, UL_BITS, check_layer_wire, check_layer_wire_masked, check_main_root, decompose_d,
    require_commit_form,
};

/// E3 claim frame `a_b ++ b_b` (2 E), after `sc/row_point`, before `sc/zc_point` (E-20 (9)).
pub const EXP_DCLAIM: Tag = Tag::new(b"exp/dclaim");
/// `lambda`, 1 squeeze after the last claim value of the layer.
pub const DB_LAMBDA: Tag = Tag::new(b"db/lambda");
/// `u~ ++ ul~ ++ c~` at the DB point (3 E).
pub const DB_FINALS: Tag = Tag::new(b"db/finals");

pub const DB_FINALS_M: Tag = Tag::new(b"db/finals_m");

pub const DB_MASK_SUM: Tag = Tag::new(b"db/mask_sum");

pub const DB_EPS: Tag = Tag::new(b"db/eps");
/// Oracle marker of a linear term on the mask region of the layer main (`DenRegistry::mask_offset`).
pub const DB_MASK_ORACLE: u32 = 0x4442_4D4B;
/// Oracle marker of a linear term on the pad region of the layer main (`DenRegistry::pad_offset`).
pub const DB_PAD_ORACLE: u32 = 0x4442_5044;
/// Oracle marker of a linear term on the Den column region (`u, ul, c`, `DenRegistry::offset`).
pub const DB_DEN_ORACLE: u32 = 0x4442_444E;
/// Oracle marker of an E3 round-mask term in `SIGMA'_E3,b` (layer mask region).
pub const E3_MASK_ORACLE: u32 = 0x4533_4D4B;
/// Oracle marker of an `O_l` R-S scalar home cell (`m_b`, `m_av`, E3 atom mask).
pub const O_LAYER_SCAL_ORACLE: u32 = 0x4F4C_5343;

pub const MAX_LAYERS_V6: u32 = 16;
/// STAND-IN for the C2P_MAIN(l) frame that binds the Den cells.
pub const DB_MAIN_ROOT: Tag = Tag::new(b"db/main_root");

/// Why a layer was refused: a named D_b refusal, or the existing check that refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DbReject {
    Named(DbRefusal),
    Site(Site),
}

/// The claim families of DB, in claim order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    Leaf = 1,
    E3 = 2,
    Req = 4,
}

const OMIT_C2P: u8 = 8;
const LATE_LAMBDA: u8 = 16;

#[cfg(any(test, feature = "test-support"))]
mod hooks {
    use std::cell::Cell;
    thread_local! {
        pub static MASK: Cell<u8> = const { Cell::new(0) };
        pub static OFF: Cell<u32> = const { Cell::new(0) };
        /// ERR_CLEAR controls (tests only): skip the scrub of the prover tables (the unguarded
        /// leak control) and panic in a given prover round (the unwind probe, 0 = off).
        pub static NO_SCRUB: Cell<bool> = const { Cell::new(false) };
        pub static PANIC_ROUND: Cell<usize> = const { Cell::new(0) };
    }
}

/// Verifier mutants of this thread (tests only): a family left out of DB, the C2'
/// opening of the finals left out, `db/lambda` drawn before the claim values.
#[inline]
fn flag(bit: u8) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        hooks::MASK.with(|m| m.get() & bit != 0)
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = bit;
        false
    }
}

fn omitted(f: Family) -> bool {
    flag(f as u8)
}

/// Is the named check disabled on this thread (a removal control)? Tests only.
#[inline]
fn off(r: DbRefusal) -> bool {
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

fn guard(r: DbRefusal, ok: bool) -> Result<(), DbReject> {
    if ok || off(r) { Ok(()) } else { Err(DbReject::Named(r)) }
}

/// Restores the thread's mutant state at drop (tests only).
#[cfg(any(test, feature = "test-support"))]
pub struct HookGuard(u8, u32);

#[cfg(any(test, feature = "test-support"))]
impl Drop for HookGuard {
    fn drop(&mut self) {
        hooks::MASK.with(|m| m.set(self.0));
        hooks::OFF.with(|m| m.set(self.1));
    }
}

/// Leave `fam` out of DB on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn mutate_omit(fam: Family) -> HookGuard {
    let g = HookGuard(hooks::MASK.with(|m| m.get()), hooks::OFF.with(|m| m.get()));
    hooks::MASK.with(|m| m.set(m.get() | fam as u8));
    g
}

/// Leave the C2' opening of the 3 finals out (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn mutate_no_c2p_opening() -> HookGuard {
    let g = HookGuard(hooks::MASK.with(|m| m.get()), hooks::OFF.with(|m| m.get()));
    hooks::MASK.with(|m| m.set(m.get() | OMIT_C2P));
    g
}

/// Draw `db/lambda` before the claim values (tests only: the T-DB-7 verifier mutant).
#[cfg(any(test, feature = "test-support"))]
pub fn mutate_late_lambda() -> HookGuard {
    let g = HookGuard(hooks::MASK.with(|m| m.get()), hooks::OFF.with(|m| m.get()));
    hooks::MASK.with(|m| m.set(m.get() | LATE_LAMBDA));
    g
}

/// Disable one named check (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn mutate_off(r: DbRefusal) -> HookGuard {
    let g = HookGuard(hooks::MASK.with(|m| m.get()), hooks::OFF.with(|m| m.get()));
    hooks::OFF.with(|m| m.set(m.get() | (1 << (r as u8))));
    g
}

/// The existing site that refused inside a call that returned `None`.
fn inner_site() -> Site {
    #[cfg(any(test, feature = "test-support"))]
    {
        crate::fasr_next::site::last_reject().unwrap_or(Site::ProofShape)
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        Site::ProofShape
    }
}

fn clear_inner() {
    #[cfg(any(test, feature = "test-support"))]
    crate::fasr_next::site::clear_reject();
}

// ---------------------------------------------------------------------------
// columns
// ---------------------------------------------------------------------------

/// The 3 Den columns of 1 layer, `2^n_Den` cells each, index `r + S h`; cells with
/// `h >= H` are 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenColumns {
    pub shape: DenShape,
    pub u: Vec<u64>,
    pub ul: Vec<u64>,
    pub c: Vec<u64>,
}

impl Drop for DenColumns {

    fn drop(&mut self) {
        crate::wipe::scrub_vec(&mut self.u);
        crate::wipe::scrub_vec(&mut self.ul);
        crate::wipe::scrub_vec(&mut self.c);
    }
}

/// ERR_CLEAR: zeroes the buffer at drop, whether the scope ends by return, error or unwind.
pub struct ScrubGuard<'a, T: Copy>(pub &'a mut Vec<T>);

impl<T: Copy> Drop for ScrubGuard<'_, T> {
    fn drop(&mut self) {
        crate::wipe::scrub_vec(self.0);
    }
}

/// Run `f` on a Secret host buffer under a [`ScrubGuard`]: the buffer is zero on exit by return
/// or by unwind.
pub fn with_scrubbed<T: Copy, R>(buf: &mut Vec<T>, f: impl FnOnce(&mut Vec<T>) -> R) -> R {
    let g = ScrubGuard(buf);
    f(&mut *g.0)
}

/// Secret tables of the DB prover (ERR_CLEAR): every table is zeroed when the owner drops, on
/// return, error or unwind.
struct SecretTables<C: Copy>(Vec<Vec<C>>);

impl<C: Copy> Drop for SecretTables<C> {
    fn drop(&mut self) {
        #[cfg(any(test, feature = "test-support"))]
        if hooks::NO_SCRUB.with(|m| m.get()) {
            return;
        }
        for t in self.0.iter_mut() {
            crate::wipe::scrub_vec(t);
        }
    }
}

impl DenColumns {
    /// From `d[h][r]` (`H` heads of `S` rows). Refuses a `D` outside `[1, 2^32]`.
    pub fn from_d(shape: &DenShape, d: &[Vec<u64>]) -> Result<DenColumns, DbRefusal> {
        if d.len() != shape.heads || d.iter().any(|row| row.len() != shape.s()) {
            return Err(DbRefusal::Shape);
        }
        let n = shape.cells_per_slot();
        let (mut u, mut ul, mut c) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        for (h, row) in d.iter().enumerate() {
            for (r, &dv) in row.iter().enumerate() {
                let (l, top, cc) = decompose_d(dv)?;
                let i = shape.cell(r, h);
                u[i] = l + (top << UL_BITS);
                ul[i] = l;
                c[i] = cc;
            }
        }
        Ok(DenColumns { shape: *shape, u, ul, c })
    }

    pub fn col(&self, k: DenCol) -> &[u64] {
        match k {
            DenCol::U => &self.u,
            DenCol::Ul => &self.ul,
            DenCol::C => &self.c,
        }
    }

    /// Integer leaf values of tree `t`: `ul`, the `u` top limb `(u - ul) / 2^24`, `c`.
    pub fn leaf(&self, t: DenTree) -> Vec<u64> {
        match t {
            DenTree::Ul => self.ul.clone(),
            DenTree::UTop => self.u.iter().zip(&self.ul).map(|(&u, &l)| (u.wrapping_sub(l)) >> UL_BITS).collect(),
            DenTree::C => self.c.clone(),
        }
    }

    /// MLE of a column at `pt` (`n_Den` coordinates, `pt[0]` the LSB).
    pub fn mle<C: ChallengeField>(&self, k: DenCol, pt: &[C]) -> Option<C> {
        let t: Vec<B> = self.col(k).iter().map(|&v| B::from(v)).collect();
        table_mle(&t, pt)
    }
}

/// The E3 blocks of 1 head at this shape: `cover(log_s, NB - 1)` with exactly `NB` entries.
pub fn blocks_of(shape: &DenShape) -> Result<Vec<(usize, usize, usize)>, DbRefusal> {
    let b = cover(shape.log_s as usize, shape.e3_blocks.saturating_sub(1));
    if b.len() != shape.e3_blocks { Err(DbRefusal::Shape) } else { Ok(b) }
}

fn bit<C: ChallengeField>(v: usize, k: usize) -> C {
    if (v >> k) & 1 == 1 { C::one() } else { C::zero() }
}

fn head_bits<C: ChallengeField>(shape: &DenShape, h: usize) -> Vec<C> {
    (0..shape.hb() as usize).map(|k| bit::<C>(h, k)).collect()
}

/// The E3 claim point of block `blk` of head `h`: `theta_b`, the row-block prefix bits,
/// the head bits (E-20 (3), the `smax_point` order). `None` on a wrong `theta` length.
pub fn e3_point<C: ChallengeField>(
    shape: &DenShape,
    blk: (usize, usize, usize),
    h: usize,
    theta: &[C],
) -> Option<Vec<C>> {
    let (nr, _nc, row_lo) = blk;
    if theta.len() != nr || h >= shape.heads {
        return None;
    }
    let mut pt = theta.to_vec();
    pt.extend((nr..shape.log_s as usize).map(|k| bit::<C>(row_lo, k)));
    pt.extend(head_bits::<C>(shape, h));
    Some(pt)
}

/// The requant claim point of head `h`: the row part of `rho_D`, then the head bits (E-20 (4)).
pub fn req_point<C: ChallengeField>(shape: &DenShape, h: usize, rho_row: &[C]) -> Option<Vec<C>> {
    if rho_row.len() != shape.log_s as usize || h >= shape.heads {
        return None;
    }
    let mut pt = rho_row.to_vec();
    pt.extend(head_bits::<C>(shape, h));
    Some(pt)
}

// ---------------------------------------------------------------------------
// claims
// ---------------------------------------------------------------------------

/// One claim of DB: `value = sum_k coeff_k col_k~(pt)`.
#[derive(Clone, Debug)]
pub struct DbClaim<C> {
    pub family: Family,
    pub pt: Vec<C>,
    pub terms: Vec<(DenCol, C)>,
    pub value: C,
}

/// The 3 leaf claims `i = 0, 1, 2` (stack order) from `w_t` and the Den-tree end point
/// `zeta` (E-20 (5)). The verifier never divides by `1 - zeta_n`.
pub fn leaf_claims<C: ChallengeField>(shape: &DenShape, w: [C; 3], zeta: &[C]) -> Option<Vec<DbClaim<C>>> {
    let n = shape.n_den();
    if zeta.len() != n + 1 {
        return None;
    }
    let zp = zeta[..n].to_vec();
    let s = C::one() - zeta[n];
    let inv = C::from_base(B::from(1u64 << UL_BITS)).inverse()?;
    let mk = |t: DenTree, terms: Vec<(DenCol, C)>| DbClaim { family: Family::Leaf, pt: zp.clone(), terms, value: w[t.pos()] };
    Some(vec![
        mk(DenTree::Ul, vec![(DenCol::Ul, s)]),
        mk(DenTree::UTop, vec![(DenCol::U, s * inv), (DenCol::Ul, -(s * inv))]),
        mk(DenTree::C, vec![(DenCol::C, s)]),
    ])
}

fn e3_claim_pair<C: ChallengeField>(pt: &[C], v: &[C; 2]) -> [DbClaim<C>; 2] {
    [
        DbClaim { family: Family::E3, pt: pt.to_vec(), terms: vec![(DenCol::U, C::one())], value: v[0] },
        DbClaim { family: Family::E3, pt: pt.to_vec(), terms: vec![(DenCol::C, C::one())], value: v[1] },
    ]
}

fn req_claim_pair<C: ChallengeField>(pt: &[C], v: &[C; 2]) -> [DbClaim<C>; 2] {
    let [a, b] = e3_claim_pair(pt, v);
    [DbClaim { family: Family::Req, ..a }, DbClaim { family: Family::Req, ..b }]
}

// ---------------------------------------------------------------------------
// the layer proof, the opening, the verifier
// ---------------------------------------------------------------------------

/// What 1 layer of a commit-form file carries for D_b (E-20 (8), (10)).
#[derive(Clone, Debug)]
pub struct DbLayerProof<C> {
    /// The `D_b` field count: the empty vec, `0`.
    pub d_b_count: u64,
    /// The root that binds the Den cells (C2P_MAIN(l), stand-in).
    pub main_root: [u8; 32],
    /// The Den batch: 3 trees, `ft/roots`, layers, `ft/unstack`.
    pub stack: StackProof<C>,
    /// `a_b ++ b_b` per `(head, block)`, head major.
    pub e3: Vec<[C; 2]>,
    /// `a_h ++ b_h` per head.
    pub req: Vec<[C; 2]>,
    /// `n_Den` rounds of `s(0), s(1), s(2)`.
    pub rounds: Vec<Vec<C>>,
    /// `u~, ul~, c~` at the DB point (the masked form: 7 values, see [`DB_FINALS_MASKED`]).
    pub finals: Vec<C>,
    /// `S_H_db` (`db/mask_sum`): 1 value in the masked form, empty in the clear form.
    pub mask_sum: Vec<C>,
}

/// The C2' layer opening at the registered Den offsets (the part of the layer opening
/// that reads the Den cells). `eval` is what the opened main gives at a column point.
pub trait DenOpen<C> {
    fn root(&self) -> [u8; 32];
    /// Cell slots the registry holds for the Den stack (3).
    fn slots(&self) -> usize;
    fn eval(&self, col: DenCol, pt: &[C]) -> Option<C>;

    fn eval_pad(&self, _t: usize, _pt: &[C]) -> Option<C> {
        None
    }

    fn pad_cell(&self, _idx: usize) -> Option<C> {
        None
    }

    fn eval_lin(&self, _claim: &LinClaim<C>) -> Option<C> {
        None
    }
}

/// What an accepted layer hands on.
#[derive(Clone, Debug)]
pub struct DbOut<C> {
    pub rho: Vec<C>,
    /// The batch challenge `lam` (public).
    pub lam: C,
    /// `eps` of the masked rounds (`db/eps`); 1 in the clear form.
    pub eps: C,
    /// The 3 DB finals, now 3 claims of the layer C2' claim list (before `c2p/gamma`).
    pub c2p_claims: Vec<(DenCol, Vec<C>, C)>,
    pub n_claims: usize,

    pub pad_claims: Vec<(usize, Vec<C>, C)>,

    pub claims: Vec<DbClaim<C>>,

    pub mask_claim: Option<LinClaim<C>>,
    /// Opening units this form adds: 0 (O-D5).
    pub opening_units_added: usize,
}

fn lambda_powers<C: ChallengeField>(lam: C, n: usize) -> Vec<C> {
    let mut v = Vec::with_capacity(n);
    let mut p = C::one();
    for _ in 0..n {
        v.push(p);
        p *= lam;
    }
    v
}

/// The DB relation on a claim list: target `T`, the `n_Den` rounds, the finals and the
/// C2' opening. Shared by [`verify_db_layer`] and the full-geometry test.
pub fn verify_db_batch<C: ChallengeField, F: FsChain>(
    shape: &DenShape,
    claims: &[DbClaim<C>],
    lam: C,
    rounds: &[Vec<C>],
    finals: &[C],
    open: &dyn DenOpen<C>,
    ch: &mut F,
) -> Result<DbOut<C>, DbReject> {
    verify_db_batch_core(shape, claims, lam, rounds, finals, &[], open, ch, false)
}

#[allow(clippy::too_many_arguments)]
pub fn verify_db_batch_masked<C: ChallengeField, F: FsChain>(
    shape: &DenShape,
    claims: &[DbClaim<C>],
    lam: C,
    rounds: &[Vec<C>],
    finals: &[C],
    mask_sum: &[C],
    open: &dyn DenOpen<C>,
    ch: &mut F,
) -> Result<DbOut<C>, DbReject> {
    verify_db_batch_core(shape, claims, lam, rounds, finals, mask_sum, open, ch, true)
}

/// `W_P(rho) = sum_{x < N_D} lam^x eq(rho, x)`: the weight of the pad column. The cells `N_D <= x
/// < 2^np` (filler) and the cells past `2^np` (zero extension) carry weight 0. The prefix sum of
/// the geometric weights is read off the bits of `N_D` from the top, `O(n_Den)` field operations.
pub fn pad_weight<C: ChallengeField>(lam: C, np: usize, n_claims: usize, rho: &[C]) -> Option<C> {
    if np > rho.len() || n_claims == 0 || n_claims > (1usize << np) {
        return None;
    }
    // pw[j] = lam^(2^j), full[k] = prod_{j<k} (1 - r_j + r_j lam^(2^j)) = sum_{x < 2^k} lam^x eq(rho, x)
    let mut pw = Vec::with_capacity(np);
    let mut lp = lam;
    for _ in 0..np {
        pw.push(lp);
        lp = lp * lp;
    }
    let mut full = vec![C::one(); np + 1];
    for j in 0..np {
        full[j + 1] = full[j] * (C::one() - rho[j] + rho[j] * pw[j]);
    }
    let (mut nn, mut k) = (n_claims, np);
    let (mut acc, mut mult) = (C::zero(), C::one());
    loop {
        if nn >= (1usize << k) {
            acc += mult * full[k];
            break;
        }
        // 0 < nn < 2^k, so k >= 1
        let r = rho[k - 1];
        let half = 1usize << (k - 1);
        if nn <= half {
            mult *= C::one() - r;
        } else {
            acc += mult * (C::one() - r) * full[k - 1];
            mult = mult * r * pw[k - 1];
            nn -= half;
        }
        k -= 1;
    }
    Some(acc * zero_ext_factor(&rho[np..]))
}

/// The bits of `v` over `n` variables, LSB first, as the point of a single-cell term.
fn cell_point<C: ChallengeField>(v: usize, n: usize) -> Vec<C> {
    (0..n).map(|k| bit::<C>(v, k)).collect()
}

/// The 3 terms (1 per coordinate column) of `coef * cell` of the pad column at claim index `idx`:
/// the `GF(p^3)` pad is `sum_t e_t col_t[idx]`. Offsets are relative to the pad region base.
pub fn pad_cell_terms<C: ChallengeField>(shape: &DenShape, idx: usize, coef: C) -> Option<Vec<LinTerm<C>>> {
    if idx >= shape.pad_cells() {
        return None;
    }
    let mut out = Vec::with_capacity(DEN_PAD_COORDS);
    for t in 0..DEN_PAD_COORDS {
        out.push(LinTerm {
            oracle: DB_PAD_ORACLE,
            offset: (t * shape.pad_cells()) as u64,
            log_size: shape.pad_vars() as u32,
            point: cell_point(idx, shape.pad_vars()),
            coef: coef * coord_unit::<C>(t)?,
        });
    }
    Some(out)
}

pub fn mask_lin_claim<C: ChallengeField>(shape: &DenShape, rho: &[C], value: C) -> Option<LinClaim<C>> {
    let n = shape.n_den();
    if rho.len() != n || C::DEGREE != DEN_PAD_COORDS {
        return None;
    }
    let mut terms = Vec::with_capacity(DEN_PAD_COORDS * DB_MASK_COEFFS * n);
    for (j, r) in rho.iter().enumerate() {
        let mut pw = C::one();
        for k in 0..DB_MASK_COEFFS {
            for t in 0..DEN_PAD_COORDS {
                terms.push(LinTerm {
                    oracle: DB_MASK_ORACLE,
                    offset: (t * shape.mask_cells()) as u64,
                    log_size: shape.mask_vars() as u32,
                    point: cell_point(DB_MASK_COEFFS * j + k, shape.mask_vars()),
                    coef: pw * coord_unit::<C>(t)?,
                });
            }
            pw *= *r;
        }
    }
    Some(LinClaim { terms, value })
}

/// `prod (1 - rho_k)`: the MLE of the zero extension at the top variables.
pub fn zero_ext_factor<C: ChallengeField>(top: &[C]) -> C {
    top.iter().fold(C::one(), |a, r| a * (C::one() - *r))
}

/// The unit element `e_t` of the coordinate basis of `C` (coordinate `t` is 1, the rest 0).
pub fn coord_unit<C: ChallengeField>(t: usize) -> Option<C> {
    let mut c = vec![B::from(0u64); C::DEGREE];
    *c.get_mut(t)? = B::from(1u64);
    C::from_coords(&c)
}

/// `sum_t e_t x_t`: the `GF(p^3)` value of 3 coordinate values (each itself a `C`, the MLE of a
/// coordinate column at a challenge point). `None` unless `C` has degree 3.
pub fn pad_combine<C: ChallengeField>(x: &[C]) -> Option<C> {
    if C::DEGREE != DEN_PAD_COORDS || x.len() != DEN_PAD_COORDS {
        return None;
    }
    let mut acc = C::zero();
    for (t, v) in x.iter().enumerate() {
        acc += coord_unit::<C>(t)? * *v;
    }
    Some(acc)
}

#[allow(clippy::too_many_arguments)]
fn verify_db_batch_core<C: ChallengeField, F: FsChain>(
    shape: &DenShape,
    claims: &[DbClaim<C>],
    lam: C,
    rounds: &[Vec<C>],
    finals: &[C],
    mask_sum: &[C],
    open: &dyn DenOpen<C>,
    ch: &mut F,
    masked: bool,
) -> Result<DbOut<C>, DbReject> {
    let n = shape.n_den();
    if rounds.len() != n || rounds.iter().any(|r| r.len() != 3) {
        return Err(DbReject::Named(DbRefusal::RoundCount));
    }
    if masked {
        if !shape.pad_fits() || C::DEGREE != DEN_PAD_COORDS {
            return Err(DbReject::Named(DbRefusal::DenPadCells));
        }
        if shape.pad_tail() == 0 {
            return Err(DbReject::Named(DbRefusal::DenMaskRegion));
        }
        if finals.len() == DEN_SLOTS {
            return Err(DbReject::Named(DbRefusal::DenClaimsInClear));
        }
        if finals.len() != DB_FINALS_MASKED {
            return Err(DbReject::Named(DbRefusal::DenPadFinals));
        }
        if mask_sum.len() != DB_MASK_SUM_VALUES {
            return Err(DbReject::Named(DbRefusal::DenMaskSum));
        }
    } else {
        if finals.len() != DEN_SLOTS {
            return Err(DbReject::Named(DbRefusal::FinalsCount));
        }
        if !mask_sum.is_empty() {
            return Err(DbReject::Named(DbRefusal::DenMaskSum));
        }
    }
    let pw = lambda_powers(lam, claims.len());
    let mut target = C::zero();
    for (c, p) in claims.iter().zip(&pw) {
        if !omitted(c.family) {
            target += *p * c.value;
        }
    }
    // the masked form: `S_H_db` is absorbed and `eps` squeezed AFTER lam and BEFORE the rounds,
    // the sum-check proves `eps T + S_H_db`
    let (claim0, eps) = if masked {
        absorb_ext(ch, DB_MASK_SUM, mask_sum);
        let eps = C::challenge(ch, DB_EPS);
        (eps * target + mask_sum[0], eps)
    } else {
        (target, C::one())
    };
    clear_inner();
    let (rho, last) = verify_rounds(claim0, n, 2, rounds, ch).ok_or_else(|| DbReject::Site(inner_site()))?;
    absorb_ext(ch, if masked { DB_FINALS_M } else { DB_FINALS }, finals);
    let mut w = [C::zero(); DEN_SLOTS];
    for (c, p) in claims.iter().zip(&pw) {
        if omitted(c.family) {
            continue;
        }
        let e = eq_eval(&c.pt, &rho).ok_or(DbReject::Named(DbRefusal::Shape))?;
        for (k, coeff) in &c.terms {
            w[k.index()] += *p * *coeff * e;
        }
    }
    let mut rhs = (0..DEN_SLOTS).fold(C::zero(), |a, k| a + w[k] * finals[k]);
    let np = shape.pad_vars();
    if masked {
        let wp = pad_weight(lam, np, shape.n_claims(), &rho).ok_or(DbReject::Named(DbRefusal::Shape))?;
        let pc = pad_combine(&finals[DEN_SLOTS..DEN_SLOTS + DEN_PAD_COORDS]).ok_or(DbReject::Named(DbRefusal::DenPadCells))?;
        rhs += wp * pc;
        // the last claim is `eps F(rho) + h~(rho)`, the 7th final is `h~(rho)`
        guard(DbRefusal::DClaimBatch, eps * rhs + finals[DB_FINALS_MASKED - 1] == last)?;
    } else {
        guard(DbRefusal::DClaimBatch, rhs == last)?;
    }
    let mut pad_claims = Vec::new();
    let mut mask_claim = None;
    if masked {
        mask_claim = Some(mask_lin_claim(shape, &rho, finals[DB_FINALS_MASKED - 1]).ok_or(DbReject::Named(DbRefusal::Shape))?);
    }
    if !flag(OMIT_C2P) {
        for k in DenCol::ALL {
            let v = open.eval(k, &rho).ok_or(DbReject::Named(DbRefusal::Shape))?;
            guard(DbRefusal::C2pOpening, v == finals[k.index()])?;
        }
        if masked {
            let zf = zero_ext_factor(&rho[np..]);
            for t in 0..DEN_PAD_COORDS {
                let v = open.eval_pad(t, &rho[..np]).ok_or(DbReject::Named(DbRefusal::DenPadRegion))?;
                guard(DbRefusal::C2pOpening, v * zf == finals[DEN_SLOTS + t])?;
            }
            // the closing of the masked rounds: `h~(rho)` on the committed mask cells
            let mc = mask_claim.as_ref().expect("masked form");
            let v = open.eval_lin(mc).ok_or(DbReject::Named(DbRefusal::DenMaskRegion))?;
            guard(DbRefusal::DenMaskClosing, v == mc.value)?;
        }
    }
    if masked {
        // the pad coordinate finals are claims on the zero extension; the claim of the layer list
        // is the column itself at the low `np` coordinates, whose value is `final / zero factor`
        let zf = zero_ext_factor(&rho[np..]);
        if let Some(inv) = zf.inverse() {
            for t in 0..DEN_PAD_COORDS {
                pad_claims.push((t, rho[..np].to_vec(), finals[DEN_SLOTS + t] * inv));
            }
        }
    }
    Ok(DbOut {
        c2p_claims: DenCol::ALL.iter().map(|&k| (k, rho.clone(), finals[k.index()])).collect(),
        rho,
        lam,
        eps,
        n_claims: claims.len(),
        pad_claims,
        claims: claims.to_vec(),
        mask_claim,
        opening_units_added: DB_OPENING_UNITS_ADDED,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveProveCfg {
    pub layer: u32,
    pub mask_seed: [u8; 32],
}

impl LiveProveCfg {
    /// Validates `layer < MAX_LAYERS_V6` (`0..16`) so every layer carries its own PRF domain.
    pub fn new(layer: u32, mask_seed: [u8; 32]) -> Result<Self, DbReject> {
        if layer >= MAX_LAYERS_V6 {
            return Err(DbReject::Named(DbRefusal::Shape));
        }
        Ok(LiveProveCfg { layer, mask_seed })
    }
}

/// Folded `0xF6` DB layer proof: 0 clear `D_b` values and 0 clear DB finals (`u~, ul~, c~`,
/// pad finals, and `h~` are all bound inside 1 linear closing claim `SIGMA'_DB`).
#[derive(Clone, Debug)]
pub struct DbLayerFoldedProof<C> {
    /// Count of clear `D_b` values on wire; MUST be `0` at exact `0xF6`.
    pub d_b_count: usize,
    /// Clear DB finals on wire; MUST be empty (`0` values) at exact `0xF6`.
    pub clear_finals: Vec<C>,
    pub main_root: [u8; 32],
    pub stack: StackProof<C>,
    pub e3: Vec<[C; 2]>,
    pub req: Vec<[C; 2]>,
    pub rounds: Vec<Vec<C>>,
    pub mask_sum: Vec<C>,
}

/// Accepted output of [`verify_db_layer_v6_folded`]: 1 folded closing claim `SIGMA'_DB`
/// binding all 3 Den columns + 3 pad coordinate columns + all DB mask terms, 0 clear DB finals.
#[derive(Clone, Debug)]
pub struct DbFoldedOut<C> {
    pub sigma_db: LinClaim<C>,
    pub rho: Vec<C>,
    pub lam: C,
    pub eps: C,
    pub n_claims: usize,
    pub claims: Vec<DbClaim<C>>,
    pub opening_units_added: usize,
}

/// 1 unified C2' functional set per layer at exact `0xF6`: combines `SIGMA'_DB` (7 DB finals +
/// 153 mask terms in 1 `LinClaim`), all `SIGMA'_E3,h,b` (with `K_b` and `o_b`/`m_av` folded in),
/// and the E3 masked atom closings. Carries 0 standalone `K_b`, 0 clear DB finals, 0 added units.
#[derive(Clone, Debug)]
pub struct C2pLayerFunctionalSet<C> {
    pub layer: u32,
    pub sigma_db: LinClaim<C>,
    pub e3_closings: Vec<LinClaim<C>>,
    pub atom_closings: Vec<LinClaim<C>>,
    pub standalone_kb_count: usize,
    pub clear_db_finals: usize,
    pub opening_units_added: usize,
}

impl<C: ChallengeField> C2pLayerFunctionalSet<C> {
    /// Total `LinClaim` entries in this layer's C2' opening list (`1 + e3 + atoms`).
    pub fn lin_claim_count(&self) -> usize {
        1 + self.e3_closings.len() + self.atom_closings.len()
    }

    /// Total base `F_p` functionals (`3` per `GF(p^3)` linear claim; `SIGMA'_DB` costs 3, not 21).
    pub fn base_functional_count(&self) -> usize {
        self.lin_claim_count() * C::DEGREE
    }

    /// All linear claims in deterministic layer opening order (`SIGMA'_DB`, then E3, then atoms).
    pub fn all_claims(&self) -> Vec<&LinClaim<C>> {
        let mut out = Vec::with_capacity(self.lin_claim_count());
        out.push(&self.sigma_db);
        out.extend(self.e3_closings.iter());
        out.extend(self.atom_closings.iter());
        out
    }
}

/// Build the single folded closing linear claim `SIGMA'_DB` at `(rho, last)`:
/// `eps * sum_k W_k(rho) * col_k(rho) + eps * Lambda(rho) * zf * sum_t e_t * pad_t(rho[..np])
///  + sum_{j,k,t} rho_j^k * e_t * mask_t(3j + k) == last`.
/// Combines all 7 DB finals and all `9 * n_den` (`153` at `n_den = 17`) mask terms into 1 claim.
pub fn db_folded_closing_claim<C: ChallengeField>(
    shape: &DenShape,
    claims: &[DbClaim<C>],
    lam: C,
    eps: C,
    rho: &[C],
    last: C,
) -> Option<LinClaim<C>> {
    let n = shape.n_den();
    let np = shape.pad_vars();
    if rho.len() != n || C::DEGREE != DEN_PAD_COORDS || !shape.pad_fits() {
        return None;
    }
    let pw = lambda_powers(lam, claims.len());
    let mut w = [C::zero(); DEN_SLOTS];
    for (c, p) in claims.iter().zip(&pw) {
        if omitted(c.family) {
            continue;
        }
        let e = eq_eval(&c.pt, rho)?;
        for (k, coeff) in &c.terms {
            w[k.index()] += *p * *coeff * e;
        }
    }
    let wp = pad_weight(lam, np, shape.n_claims(), rho)?;
    let zf = zero_ext_factor(&rho[np..]);
    let mut terms = Vec::with_capacity(DEN_SLOTS + DEN_PAD_COORDS + DEN_PAD_COORDS * DB_MASK_COEFFS * n);
    // 1. 3 Den columns (u, ul, c) at rho, weighted by eps * W_k(rho).
    for k in DenCol::ALL {
        terms.push(LinTerm {
            oracle: DB_DEN_ORACLE,
            offset: (k.index() * shape.cells_per_slot()) as u64,
            log_size: n as u32,
            point: rho.to_vec(),
            coef: eps * w[k.index()],
        });
    }
    // 2. 3 Den pad coordinate columns at rho[..np], weighted by eps * Lambda(rho) * zf * e_t.
    for t in 0..DEN_PAD_COORDS {
        terms.push(LinTerm {
            oracle: DB_PAD_ORACLE,
            offset: (t * shape.pad_cells()) as u64,
            log_size: np as u32,
            point: rho[..np].to_vec(),
            coef: eps * wp * zf * coord_unit::<C>(t)?,
        });
    }
    // 3. All 9 * n_den (153 at n_den = 17) DB mask polynomial cell terms.
    let mc = mask_lin_claim(shape, rho, C::zero())?;
    terms.extend(mc.terms);
    Some(LinClaim { terms, value: last })
}

/// Live `0xF6` folded DB verifier (Z4 closures 2 & 3): verifies the 3 Den range trees
/// (`D = 2u + c + 1 in [1, 2^32]`), masked Den claim frames, masked DB sum-check, and the
/// single folded closing claim `SIGMA'_DB` with 0 clear `D_b` and 0 clear DB finals on wire.
pub fn verify_db_layer_v6_folded<C: ChallengeField, F: FsChain>(
    stmt: u8,
    shape: &DenShape,
    pr: &DbLayerFoldedProof<C>,
    open: &dyn DenOpen<C>,
    ch: &mut F,
) -> Result<DbFoldedOut<C>, DbReject> {
    require_commit_form(stmt).map_err(DbReject::Named)?;
    guard(DbRefusal::DbInClear, pr.d_b_count == 0)?;
    guard(DbRefusal::DenClaimsInClear, pr.clear_finals.is_empty())?;
    if !shape.pad_fits() || C::DEGREE != DEN_PAD_COORDS {
        return Err(DbReject::Named(DbRefusal::DenPadCells));
    }
    if shape.pad_tail() == 0 {
        return Err(DbReject::Named(DbRefusal::DenMaskRegion));
    }
    if open.slots() != DEN_SLOTS {
        return Err(DbReject::Named(DbRefusal::DenSlotCount));
    }
    if pr.stack.roots.len() != DEN_TREES || pr.e3.len() != shape.heads * shape.e3_blocks || pr.req.len() != shape.heads {
        return Err(DbReject::Named(DbRefusal::ClaimCount));
    }
    let n = shape.n_den();
    if pr.rounds.len() != n || pr.rounds.iter().any(|r| r.len() != 3) {
        return Err(DbReject::Named(DbRefusal::RoundCount));
    }
    if pr.mask_sum.len() != DB_MASK_SUM_VALUES {
        return Err(DbReject::Named(DbRefusal::DenMaskSum));
    }
    let blocks = blocks_of(shape).map_err(DbReject::Named)?;
    guard(DbRefusal::DenRootMismatch, check_main_root(&open.root(), &pr.main_root).is_ok())?;
    ch.absorb(DB_MAIN_ROOT, &pr.main_root);
    let mu = C::challenge(ch, RG_MU);
    let gamma = C::challenge(ch, RG_GAMMA);
    clear_inner();
    let ft = verify_ft_stacked(DEN_TREES, shape.tree_depth(), &pr.stack, &|_, _| Public::Num(C::one()), ch)
        .ok_or_else(|| DbReject::Site(inner_site()))?;
    let mut w = [C::zero(); DEN_TREES];
    for t in DenTree::ALL {
        w[t.pos()] = gamma - mu * C::from_base(B::from(t.tag() as u64)) - ft.leaves[t.pos()][1];
    }
    let mut claims = leaf_claims(shape, w, &ft.zeta).ok_or(DbReject::Named(DbRefusal::Shape))?;
    let early = if flag(LATE_LAMBDA) { Some(C::challenge(ch, DB_LAMBDA)) } else { None };
    for h in 0..shape.heads {
        for (b, blk) in blocks.iter().enumerate() {
            let theta = challenges::<C, F>(ch, SC_ROW_POINT, blk.0);
            let v = &pr.e3[h * shape.e3_blocks + b];
            absorb_ext(ch, EXP_DCLAIM, v);
            let pt = e3_point(shape, *blk, h, &theta).ok_or(DbReject::Named(DbRefusal::Shape))?;
            claims.extend(e3_claim_pair(&pt, v));
        }
    }
    for h in 0..shape.heads {
        let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
        let v = &pr.req[h];
        absorb_ext(ch, SC_FINALS, v);
        let pt = req_point(shape, h, &rho_row).ok_or(DbReject::Named(DbRefusal::Shape))?;
        claims.extend(req_claim_pair(&pt, v));
    }
    guard(DbRefusal::ClaimCount, claims.len() == shape.n_claims())?;
    let lam = match early {
        Some(l) => l,
        None => C::challenge(ch, DB_LAMBDA),
    };
    let pw = lambda_powers(lam, claims.len());
    let mut target = C::zero();
    for (c, p) in claims.iter().zip(&pw) {
        if !omitted(c.family) {
            target += *p * c.value;
        }
    }
    absorb_ext(ch, DB_MASK_SUM, &pr.mask_sum);
    let eps = C::challenge(ch, DB_EPS);
    clear_inner();
    let (rho, last) = verify_rounds(eps * target + pr.mask_sum[0], n, 2, &pr.rounds, ch)
        .ok_or_else(|| DbReject::Site(inner_site()))?;
    let sigma_db = db_folded_closing_claim(shape, &claims, lam, eps, &rho, last)
        .ok_or(DbReject::Named(DbRefusal::Shape))?;
    if !flag(OMIT_C2P) {
        let opened = open.eval_lin(&sigma_db).ok_or(DbReject::Named(DbRefusal::DenMaskRegion))?;
        guard(DbRefusal::C2pOpening, opened == sigma_db.value)?;
    }
    Ok(DbFoldedOut {
        sigma_db,
        rho,
        lam,
        eps,
        n_claims: claims.len(),
        claims,
        opening_units_added: DB_OPENING_UNITS_ADDED,
    })
}

/// Layer opening main oracle ID (`OpeningKind::Layer` oracle 1 = `ORACLE_LAYER_MAIN`).
pub const ORACLE_LAYER_MAIN_ID: u32 = 1;
/// Layer opening exp-Y oracle ID (`OpeningKind::Layer` oracle 3 = `ORACLE_EXP_Y`).
pub const ORACLE_LAYER_EXP_Y_ID: u32 = 3;

/// Build the 3 base-coordinate pad-cell terms for `claim_index` directly on real `ORACLE_LAYER_MAIN`
/// (`oracle = 1`) at `DenRegistry::pad_offset(shape, t) + claim_index`.
pub fn pad_cell_terms_oracle1<C: ChallengeField>(
    shape: &DenShape,
    reg: zkml_verifier::db_commit::DenRegistry,
    claim_index: usize,
    coef: C,
) -> Option<Vec<LinTerm<C>>> {
    if claim_index >= shape.pad_cells() || C::DEGREE != DEN_PAD_COORDS || !reg.pad_region_ok(shape) {
        return None;
    }
    let mut out = Vec::with_capacity(DEN_PAD_COORDS);
    for t in 0..DEN_PAD_COORDS {
        out.push(LinTerm {
            oracle: ORACLE_LAYER_MAIN_ID,
            offset: (reg.pad_offset(shape, t) + claim_index) as u64,
            log_size: 0,
            point: Vec::new(),
            coef: coef * coord_unit::<C>(t)?,
        });
    }
    Some(out)
}

/// Build `SIGMA'_DB` directly on real `ORACLE_LAYER_MAIN` (`oracle = 1`) using `DenRegistry`
/// offsets so it enters the real C2' `run_layer_lin` opening without any synthetic oracle IDs.
pub fn db_folded_closing_claim_oracle1<C: ChallengeField>(
    shape: &DenShape,
    reg: zkml_verifier::db_commit::DenRegistry,
    claims: &[DbClaim<C>],
    lam: C,
    eps: C,
    rho: &[C],
    last: C,
) -> Option<LinClaim<C>> {
    let n = shape.n_den();
    let np = shape.pad_vars();
    if rho.len() != n || C::DEGREE != DEN_PAD_COORDS || !shape.pad_fits() || !reg.mask_region_ok(shape) {
        return None;
    }
    let pw = lambda_powers(lam, claims.len());
    let mut w = [C::zero(); DEN_SLOTS];
    for (c, p) in claims.iter().zip(&pw) {
        if omitted(c.family) {
            continue;
        }
        let e = eq_eval(&c.pt, rho)?;
        for (k, coeff) in &c.terms {
            w[k.index()] += *p * *coeff * e;
        }
    }
    let wp = pad_weight(lam, np, shape.n_claims(), rho)?;
    let zf = zero_ext_factor(&rho[np..]);
    let mut terms = Vec::with_capacity(DEN_SLOTS + DEN_PAD_COORDS + DEN_PAD_COORDS * DB_MASK_COEFFS * n);
    // 1. 3 Den columns (u, ul, c) at DenRegistry::offset(shape, k) in oracle 1.
    for k in DenCol::ALL {
        terms.push(LinTerm {
            oracle: ORACLE_LAYER_MAIN_ID,
            offset: reg.offset(shape, k) as u64,
            log_size: n as u32,
            point: rho.to_vec(),
            coef: eps * w[k.index()],
        });
    }
    // 2. 3 Den pad coordinate columns at DenRegistry::pad_offset(shape, t) in oracle 1.
    for t in 0..DEN_PAD_COORDS {
        terms.push(LinTerm {
            oracle: ORACLE_LAYER_MAIN_ID,
            offset: reg.pad_offset(shape, t) as u64,
            log_size: np as u32,
            point: rho[..np].to_vec(),
            coef: eps * wp * zf * coord_unit::<C>(t)?,
        });
    }
    // 3. All 9 * n_den (153 at n_den = 17) DB mask polynomial cells at DenRegistry::mask_offset in oracle 1.
    for t in 0..DEN_PAD_COORDS {
        let unit = coord_unit::<C>(t)?;
        let base = reg.mask_offset(shape, t);
        for (j, &r) in rho.iter().enumerate() {
            let mut pow = C::one();
            for e in 0..DB_MASK_COEFFS {
                terms.push(LinTerm {
                    oracle: ORACLE_LAYER_MAIN_ID,
                    offset: (base + j * DB_MASK_COEFFS + e) as u64,
                    log_size: 0,
                    point: Vec::new(),
                    coef: pow * unit,
                });
                pow *= r;
            }
        }
    }
    Some(LinClaim { terms, value: last })
}

/// Production Phase A of single-transcript `0xF6` DB verification: uses the verifier's own
/// committed `expected_main_root` (NO clear `DenOpen` / NO clear cells in the verifier!) on the
/// real layer `FsChain` `ch`, squeezes `RG_MU`/`RG_GAMMA`, and verifies the 3 Den range trees.
pub fn verify_db_prologue_v6_real<C: ChallengeField, F: FsChain>(
    stmt: u8,
    shape: &DenShape,
    pr: &DbLayerFoldedProof<C>,
    expected_main_root: &[u8; 32],
    ch: &mut F,
) -> Result<Vec<DbClaim<C>>, DbReject> {
    require_commit_form(stmt).map_err(DbReject::Named)?;
    guard(DbRefusal::DbInClear, pr.d_b_count == 0)?;
    guard(DbRefusal::DenClaimsInClear, pr.clear_finals.is_empty())?;
    if !shape.pad_fits() || C::DEGREE != DEN_PAD_COORDS {
        return Err(DbReject::Named(DbRefusal::DenPadCells));
    }
    if shape.pad_tail() == 0 {
        return Err(DbReject::Named(DbRefusal::DenMaskRegion));
    }
    if pr.stack.roots.len() != DEN_TREES
        || pr.e3.len() != shape.heads * shape.e3_blocks
        || pr.req.len() != shape.heads
    {
        return Err(DbReject::Named(DbRefusal::ClaimCount));
    }
    let n = shape.n_den();
    if pr.rounds.len() != n || pr.rounds.iter().any(|r| r.len() != 3) {
        return Err(DbReject::Named(DbRefusal::RoundCount));
    }
    if pr.mask_sum.len() != DB_MASK_SUM_VALUES {
        return Err(DbReject::Named(DbRefusal::DenMaskSum));
    }
    if *expected_main_root == [0u8; 32] {
        return Err(DbReject::Named(DbRefusal::DenRootMismatch));
    }
    guard(DbRefusal::DenRootMismatch, check_main_root(expected_main_root, &pr.main_root).is_ok())?;
    ch.absorb(DB_MAIN_ROOT, &pr.main_root);
    let mu = C::challenge(ch, RG_MU);
    let gamma = C::challenge(ch, RG_GAMMA);
    clear_inner();
    let ft = verify_ft_stacked(DEN_TREES, shape.tree_depth(), &pr.stack, &|_, _| Public::Num(C::one()), ch)
        .ok_or_else(|| DbReject::Site(inner_site()))?;
    let mut w = [C::zero(); DEN_TREES];
    for t in DenTree::ALL {
        w[t.pos()] = gamma - mu * C::from_base(B::from(t.tag() as u64)) - ft.leaves[t.pos()][1];
    }
    leaf_claims(shape, w, &ft.zeta).ok_or(DbReject::Named(DbRefusal::Shape))
}

/// Production Phase C of single-transcript `0xF6` DB verification: consumes Phase A `claims` and
/// Phase B `e3_thetas` on the SAME real layer `FsChain` `ch`, builds `SIGMA'_DB` directly on real
/// `ORACLE_LAYER_MAIN` (`oracle = 1`) for C2' `run_layer_lin` opening (NO clear `DenOpen`!).
#[allow(clippy::too_many_arguments)]
pub fn verify_db_closing_v6_real<C: ChallengeField, F: FsChain>(
    shape: &DenShape,
    reg: zkml_verifier::db_commit::DenRegistry,
    pr: &DbLayerFoldedProof<C>,
    mut claims: Vec<DbClaim<C>>,
    e3_thetas: &[Vec<C>],
    ch: &mut F,
) -> Result<DbFoldedOut<C>, DbReject> {
    db_closing_screen(shape, pr)?;
    let blocks = blocks_of(shape).map_err(DbReject::Named)?;
    if e3_thetas.len() != shape.heads * shape.e3_blocks || claims.len() != DEN_TREES {
        return Err(DbReject::Named(DbRefusal::ClaimCount));
    }
    for h in 0..shape.heads {
        for (b, blk) in blocks.iter().enumerate() {
            let idx = h * shape.e3_blocks + b;
            let pt = e3_point(shape, *blk, h, &e3_thetas[idx]).ok_or(DbReject::Named(DbRefusal::Shape))?;
            claims.extend(e3_claim_pair(&pt, &pr.e3[idx]));
        }
    }
    for h in 0..shape.heads {
        ch.den_row_point(shape.log_s as usize);
        let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
        let v = &pr.req[h];
        absorb_ext(ch, SC_FINALS, v);
        let pt = req_point(shape, h, &rho_row).ok_or(DbReject::Named(DbRefusal::Shape))?;
        claims.extend(req_claim_pair(&pt, v));
    }
    guard(DbRefusal::ClaimCount, claims.len() == shape.n_claims())?;
    let n = shape.n_den();
    let lam = C::challenge(ch, DB_LAMBDA);
    let pw = lambda_powers(lam, claims.len());
    let mut target = C::zero();
    for (c, p) in claims.iter().zip(&pw) {
        if !omitted(c.family) {
            target += *p * c.value;
        }
    }
    absorb_ext(ch, DB_MASK_SUM, &pr.mask_sum);
    let eps = C::challenge(ch, DB_EPS);
    clear_inner();
    let (rho, last) = verify_rounds(eps * target + pr.mask_sum[0], n, 2, &pr.rounds, ch)
        .ok_or_else(|| DbReject::Site(inner_site()))?;
    let sigma_db = db_folded_closing_claim_oracle1(shape, reg, &claims, lam, eps, &rho, last)
        .ok_or(DbReject::Named(DbRefusal::Shape))?;
    Ok(DbFoldedOut {
        sigma_db,
        rho,
        lam,
        eps,
        n_claims: claims.len(),
        claims,
        opening_units_added: DB_OPENING_UNITS_ADDED,
    })
}

/// The wire screens of the `0xF6` DB closing, run before any index into `pr` (form A1 has no
/// prologue to run them first).
fn db_closing_screen<C: ChallengeField>(shape: &DenShape, pr: &DbLayerFoldedProof<C>) -> Result<(), DbReject> {
    guard(DbRefusal::DbInClear, pr.d_b_count == 0)?;
    guard(DbRefusal::DenClaimsInClear, pr.clear_finals.is_empty())?;
    if !shape.pad_fits() || C::DEGREE != DEN_PAD_COORDS {
        return Err(DbReject::Named(DbRefusal::DenPadCells));
    }
    if shape.pad_tail() == 0 {
        return Err(DbReject::Named(DbRefusal::DenMaskRegion));
    }
    if pr.e3.len() != shape.heads * shape.e3_blocks || pr.req.len() != shape.heads {
        return Err(DbReject::Named(DbRefusal::ClaimCount));
    }
    let n = shape.n_den();
    if pr.rounds.len() != n || pr.rounds.iter().any(|r| r.len() != 3) {
        return Err(DbReject::Named(DbRefusal::RoundCount));
    }
    if pr.mask_sum.len() != DB_MASK_SUM_VALUES {
        return Err(DbReject::Named(DbRefusal::DenMaskSum));
    }
    Ok(())
}

/// Form A1: the 3 `Leaf` slots of the DB closing list as null claims (point `0^n_den`, no
/// terms, value 0), so every E3 and requant claim keeps its `DenShape` claim index and pad.
pub fn a1_leaf_slots<C: ChallengeField>(shape: &DenShape) -> Vec<DbClaim<C>> {
    (0..DEN_TREES)
        .map(|_| DbClaim { family: Family::Leaf, pt: vec![C::zero(); shape.n_den()], terms: Vec::new(), value: C::zero() })
        .collect()
}

/// Form A1 of the `0xF6` DB closing (no DB prologue: the T39b RP group G18 owns the Den range):
/// refuses a non-empty Den stack by [`DbRefusal::DenA1Stack`], screens the wire and the main
/// root, then runs [`verify_db_closing_v6_real`] on [`a1_leaf_slots`].
#[allow(clippy::too_many_arguments)]
pub fn verify_db_closing_v6_a1<C: ChallengeField, F: FsChain>(
    stmt: u8,
    shape: &DenShape,
    reg: zkml_verifier::db_commit::DenRegistry,
    pr: &DbLayerFoldedProof<C>,
    expected_main_root: &[u8; 32],
    e3_thetas: &[Vec<C>],
    ch: &mut F,
) -> Result<DbFoldedOut<C>, DbReject> {
    require_commit_form(stmt).map_err(DbReject::Named)?;
    let st = &pr.stack;
    guard(DbRefusal::DenA1Stack, st.roots.is_empty() && st.layers.is_empty() && st.unstack.is_empty())?;
    db_closing_screen(shape, pr)?;
    if *expected_main_root == [0u8; 32] {
        return Err(DbReject::Named(DbRefusal::DenRootMismatch));
    }
    guard(DbRefusal::DenRootMismatch, check_main_root(expected_main_root, &pr.main_root).is_ok())?;
    verify_db_closing_v6_real(shape, reg, pr, a1_leaf_slots(shape), e3_thetas, ch)
}

/// Phase A of spec-exact single-transcript `0xF6` DB verification: screens wire counts, checks
/// main root, absorbs `DB_MAIN_ROOT`, squeezes `RG_MU`/`RG_GAMMA`, and verifies the 3 Den range
/// trees (`D = 2u + c + 1 in [1, 2^32]`), returning the 3 leaf claims.
pub fn verify_db_prologue_v6<C: ChallengeField, F: FsChain>(
    stmt: u8,
    shape: &DenShape,
    pr: &DbLayerFoldedProof<C>,
    open: &dyn DenOpen<C>,
    ch: &mut F,
) -> Result<Vec<DbClaim<C>>, DbReject> {
    require_commit_form(stmt).map_err(DbReject::Named)?;
    guard(DbRefusal::DbInClear, pr.d_b_count == 0)?;
    guard(DbRefusal::DenClaimsInClear, pr.clear_finals.is_empty())?;
    if !shape.pad_fits() || C::DEGREE != DEN_PAD_COORDS {
        return Err(DbReject::Named(DbRefusal::DenPadCells));
    }
    if shape.pad_tail() == 0 {
        return Err(DbReject::Named(DbRefusal::DenMaskRegion));
    }
    if open.slots() != DEN_SLOTS {
        return Err(DbReject::Named(DbRefusal::DenSlotCount));
    }
    if pr.stack.roots.len() != DEN_TREES
        || pr.e3.len() != shape.heads * shape.e3_blocks
        || pr.req.len() != shape.heads
    {
        return Err(DbReject::Named(DbRefusal::ClaimCount));
    }
    let n = shape.n_den();
    if pr.rounds.len() != n || pr.rounds.iter().any(|r| r.len() != 3) {
        return Err(DbReject::Named(DbRefusal::RoundCount));
    }
    if pr.mask_sum.len() != DB_MASK_SUM_VALUES {
        return Err(DbReject::Named(DbRefusal::DenMaskSum));
    }
    guard(DbRefusal::DenRootMismatch, check_main_root(&open.root(), &pr.main_root).is_ok())?;
    ch.absorb(DB_MAIN_ROOT, &pr.main_root);
    let mu = C::challenge(ch, RG_MU);
    let gamma = C::challenge(ch, RG_GAMMA);
    clear_inner();
    let ft = verify_ft_stacked(DEN_TREES, shape.tree_depth(), &pr.stack, &|_, _| Public::Num(C::one()), ch)
        .ok_or_else(|| DbReject::Site(inner_site()))?;
    let mut w = [C::zero(); DEN_TREES];
    for t in DenTree::ALL {
        w[t.pos()] = gamma - mu * C::from_base(B::from(t.tag() as u64)) - ft.leaves[t.pos()][1];
    }
    leaf_claims(shape, w, &ft.zeta).ok_or(DbReject::Named(DbRefusal::Shape))
}

/// Phase C of spec-exact single-transcript `0xF6` DB verification: consumes the `leaf_claims` from
/// Phase A plus the `e3_thetas` drawn during Phase B (E3 heads), absorbs the requant claims,
/// squeezes `DB_LAMBDA`, verifies the `n_den` masked rounds, and opens `SIGMA'_DB` (1 `LinClaim`).
#[allow(clippy::too_many_arguments)]
pub fn verify_db_closing_v6<C: ChallengeField, F: FsChain>(
    shape: &DenShape,
    pr: &DbLayerFoldedProof<C>,
    mut claims: Vec<DbClaim<C>>,
    e3_thetas: &[Vec<C>],
    open: &dyn DenOpen<C>,
    ch: &mut F,
) -> Result<DbFoldedOut<C>, DbReject> {
    let blocks = blocks_of(shape).map_err(DbReject::Named)?;
    if e3_thetas.len() != shape.heads * shape.e3_blocks {
        return Err(DbReject::Named(DbRefusal::ClaimCount));
    }
    for h in 0..shape.heads {
        for (b, blk) in blocks.iter().enumerate() {
            let idx = h * shape.e3_blocks + b;
            let pt = e3_point(shape, *blk, h, &e3_thetas[idx]).ok_or(DbReject::Named(DbRefusal::Shape))?;
            claims.extend(e3_claim_pair(&pt, &pr.e3[idx]));
        }
    }
    for h in 0..shape.heads {
        let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
        let v = &pr.req[h];
        absorb_ext(ch, SC_FINALS, v);
        let pt = req_point(shape, h, &rho_row).ok_or(DbReject::Named(DbRefusal::Shape))?;
        claims.extend(req_claim_pair(&pt, v));
    }
    guard(DbRefusal::ClaimCount, claims.len() == shape.n_claims())?;
    let n = shape.n_den();
    let lam = C::challenge(ch, DB_LAMBDA);
    let pw = lambda_powers(lam, claims.len());
    let mut target = C::zero();
    for (c, p) in claims.iter().zip(&pw) {
        if !omitted(c.family) {
            target += *p * c.value;
        }
    }
    absorb_ext(ch, DB_MASK_SUM, &pr.mask_sum);
    let eps = C::challenge(ch, DB_EPS);
    clear_inner();
    let (rho, last) = verify_rounds(eps * target + pr.mask_sum[0], n, 2, &pr.rounds, ch)
        .ok_or_else(|| DbReject::Site(inner_site()))?;
    let sigma_db = db_folded_closing_claim(shape, &claims, lam, eps, &rho, last)
        .ok_or(DbReject::Named(DbRefusal::Shape))?;
    if !flag(OMIT_C2P) {
        let opened = open.eval_lin(&sigma_db).ok_or(DbReject::Named(DbRefusal::DenMaskRegion))?;
        guard(DbRefusal::C2pOpening, opened == sigma_db.value)?;
    }
    Ok(DbFoldedOut {
        sigma_db,
        rho,
        lam,
        eps,
        n_claims: claims.len(),
        claims,
        opening_units_added: DB_OPENING_UNITS_ADDED,
    })
}

/// The verifier of the D_b commit for 1 layer, at statement byte `stmt` (exact `0xF6`).
///
/// Order (E-20 (9), O-D13): wire screen, root binding, root absorb, `rg/mu`, `rg/gamma`,
/// the Den batch, every E3 frame (after its `sc/row_point` squeezes), every requant
/// frame, `db/lambda`, the `n_Den` rounds, `db/finals`, the C2' opening.
pub fn verify_db_layer<C: ChallengeField, F: FsChain>(
    stmt: u8,
    shape: &DenShape,
    pr: &DbLayerProof<C>,
    open: &dyn DenOpen<C>,
    ch: &mut F,
) -> Result<DbOut<C>, DbReject> {
    verify_db_layer_core(stmt, shape, pr, open, ch, false)
}

pub fn verify_db_layer_masked<C: ChallengeField, F: FsChain>(
    stmt: u8,
    shape: &DenShape,
    pr: &DbLayerProof<C>,
    open: &dyn DenOpen<C>,
    ch: &mut F,
) -> Result<DbOut<C>, DbReject> {
    verify_db_layer_core(stmt, shape, pr, open, ch, true)
}

fn verify_db_layer_core<C: ChallengeField, F: FsChain>(
    stmt: u8,
    shape: &DenShape,
    pr: &DbLayerProof<C>,
    open: &dyn DenOpen<C>,
    ch: &mut F,
    masked: bool,
) -> Result<DbOut<C>, DbReject> {
    require_commit_form(stmt).map_err(DbReject::Named)?;
    let counts = DbWireCounts {
        d_b_count: pr.d_b_count,
        den_slots: open.slots(),
        den_trees: pr.stack.roots.len(),
        e3_values: 2 * pr.e3.len(),
        req_values: 2 * pr.req.len(),
        round_lens: pr.rounds.iter().map(|r| r.len()).collect(),
        finals: pr.finals.len(),
        mask_sum: pr.mask_sum.len(),
    };
    let wire = if masked { check_layer_wire_masked(stmt, shape, &counts) } else { check_layer_wire(stmt, shape, &counts) };
    if let Err(e) = wire {
        guard(e, false)?;
    }
    if pr.stack.roots.len() != DEN_TREES || pr.e3.len() != shape.heads * shape.e3_blocks || pr.req.len() != shape.heads {
        return Err(DbReject::Named(DbRefusal::ClaimCount));
    }
    let blocks = blocks_of(shape).map_err(DbReject::Named)?;
    guard(DbRefusal::DenRootMismatch, check_main_root(&open.root(), &pr.main_root).is_ok())?;
    ch.absorb(DB_MAIN_ROOT, &pr.main_root);
    let mu = C::challenge(ch, RG_MU);
    let gamma = C::challenge(ch, RG_GAMMA);
    clear_inner();
    let ft = verify_ft_stacked(DEN_TREES, shape.tree_depth(), &pr.stack, &|_, _| Public::Num(C::one()), ch)
        .ok_or_else(|| DbReject::Site(inner_site()))?;
    let mut w = [C::zero(); DEN_TREES];
    for t in DenTree::ALL {
        w[t.pos()] = gamma - mu * C::from_base(B::from(t.tag() as u64)) - ft.leaves[t.pos()][1];
    }
    let mut claims = leaf_claims(shape, w, &ft.zeta).ok_or(DbReject::Named(DbRefusal::Shape))?;
    let early = if flag(LATE_LAMBDA) { Some(C::challenge(ch, DB_LAMBDA)) } else { None };
    for h in 0..shape.heads {
        for (b, blk) in blocks.iter().enumerate() {
            let theta = challenges::<C, F>(ch, SC_ROW_POINT, blk.0);
            let v = &pr.e3[h * shape.e3_blocks + b];
            absorb_ext(ch, EXP_DCLAIM, v);
            let pt = e3_point(shape, *blk, h, &theta).ok_or(DbReject::Named(DbRefusal::Shape))?;
            claims.extend(e3_claim_pair(&pt, v));
        }
    }
    for h in 0..shape.heads {
        let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
        let v = &pr.req[h];
        absorb_ext(ch, SC_FINALS, v);
        let pt = req_point(shape, h, &rho_row).ok_or(DbReject::Named(DbRefusal::Shape))?;
        claims.extend(req_claim_pair(&pt, v));
    }
    guard(DbRefusal::ClaimCount, claims.len() == shape.n_claims())?;
    let lam = match early {
        Some(l) => l,
        None => C::challenge(ch, DB_LAMBDA),
    };
    verify_db_batch_core(shape, &claims, lam, &pr.rounds, &pr.finals, &pr.mask_sum, open, ch, masked)
}

// ---------------------------------------------------------------------------
// reference prover and the main model (tests and test-support)
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "test-support"))]
pub mod reference {
    use super::*;
    use crate::fasr_next::field::interp_at;
    use crate::fasr_next::harness::{eq_table, mle, prove_stacked};
    use crate::fasr_next::tags::SC_ROUND;
    use zkml_verifier::db_commit::DenRegistry;

    /// The main of 1 layer, reduced to what DB reads: cells, the root that binds them.
    #[derive(Clone, Debug)]
    pub struct MainModel {
        pub shape: DenShape,
        pub written: DenRegistry,
        pub cells: Vec<u64>,
        pub root: [u8; 32],
    }

    pub fn main_root(cells: &[u64]) -> [u8; 32] {
        let mut b = Vec::with_capacity(8 * cells.len());
        for &c in cells {
            b.extend_from_slice(&c.to_le_bytes());
        }
        blake3::derive_key("fasr-d29e-z3c1 den main stand-in", &b)
    }

    impl MainModel {
        /// Lay the 3 Den slots at `written` (junk elsewhere, so a shifted read sees junk).
        pub fn commit(shape: &DenShape, written: DenRegistry, cols: &DenColumns) -> MainModel {
            let n = shape.cells_per_slot();
            let len = written.base + (DEN_SLOTS + 2) * n;
            let mut cells: Vec<u64> = (0..len as u64).map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % 1_000_003).collect();
            for k in DenCol::ALL {
                let off = written.offset(shape, k);
                cells[off..off + n].copy_from_slice(cols.col(k));
            }
            let root = main_root(&cells);
            MainModel { shape: *shape, written, cells, root }
        }
    }

    impl MainModel {

        pub fn commit_masked<C: ChallengeField>(
            shape: &DenShape,
            written: DenRegistry,
            cols: &DenColumns,
            pad_col: &[C],
            mask: &[C],
        ) -> MainModel {
            let n = shape.cells_per_slot();
            let len = written.mask_end(shape).max(written.base + (DEN_SLOTS + 2) * n) + n;
            let mut cells: Vec<u64> = (0..len as u64).map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % 1_000_003).collect();
            for k in DenCol::ALL {
                let off = written.offset(shape, k);
                cells[off..off + n].copy_from_slice(cols.col(k));
            }
            for t in 0..DEN_PAD_COORDS {
                let off = written.pad_offset(shape, t);
                for i in 0..shape.pad_cells() {
                    cells[off + i] = pad_col.get(i).map_or(0, |p| crate::fasr_next::field::canon(p.coords()[t]));
                }
                let moff = written.mask_offset(shape, t);
                for i in 0..shape.mask_cells() {
                    cells[moff + i] = mask.get(i).map_or(0, |p| crate::fasr_next::field::canon(p.coords()[t]));
                }
            }
            let root = main_root(&cells);
            MainModel { shape: *shape, written, cells, root }
        }
    }

    /// The C2' opening over a main, read at the REGISTERED offsets.
    pub struct MainOpen<'a> {
        pub main: &'a MainModel,
        pub expected: DenRegistry,
        pub slots: usize,
    }

    impl<'a, C: ChallengeField> DenOpen<C> for MainOpen<'a> {
        fn root(&self) -> [u8; 32] {
            self.main.root
        }
        fn slots(&self) -> usize {
            self.slots
        }
        fn eval(&self, col: DenCol, pt: &[C]) -> Option<C> {
            let n = self.main.shape.cells_per_slot();
            let off = self.expected.offset(&self.main.shape, col);
            let t: Vec<B> = self.main.cells.get(off..off + n)?.iter().map(|&v| B::from(v)).collect();
            table_mle(&t, pt)
        }
        fn eval_pad(&self, t: usize, pt: &[C]) -> Option<C> {
            let sh = &self.main.shape;
            if t >= DEN_PAD_COORDS || !self.expected.pad_region_ok(sh) {
                return None;
            }
            let (off, pc) = (self.expected.pad_offset(sh, t), sh.pad_cells());
            let tab: Vec<B> = self.main.cells.get(off..off + pc)?.iter().map(|&v| B::from(v)).collect();
            table_mle(&tab, pt)
        }
        fn eval_lin(&self, c: &LinClaim<C>) -> Option<C> {
            let sh = &self.main.shape;
            if !self.expected.mask_region_ok(sh) {
                return None;
            }
            let mut acc = C::zero();
            for t in &c.terms {
                let (base, cells, vars) = match t.oracle {
                    DB_DEN_ORACLE => (self.expected.offset(sh, DenCol::U), sh.cells_per_slot() * DEN_SLOTS, sh.n_den()),
                    DB_MASK_ORACLE => (self.expected.mask_offset(sh, 0), sh.mask_cells() * DEN_PAD_COORDS, sh.mask_vars()),
                    DB_PAD_ORACLE => (self.expected.pad_offset(sh, 0), sh.pad_cells() * DEN_PAD_COORDS, sh.pad_vars()),
                    _ => return None,
                };
                let off = t.offset as usize;
                if t.log_size as usize != vars || off + (1usize << vars) > cells {
                    return None;
                }
                let tab: Vec<B> = self.main.cells.get(base + off..base + off + (1usize << vars))?.iter().map(|&v| B::from(v)).collect();
                acc += t.coef * table_mle(&tab, &t.point)?;
            }
            Some(acc)
        }
        fn pad_cell(&self, idx: usize) -> Option<C> {
            let sh = &self.main.shape;
            if C::DEGREE != DEN_PAD_COORDS || idx >= sh.pad_cells() || !self.expected.pad_region_ok(sh) {
                return None;
            }
            let mut cs = Vec::with_capacity(DEN_PAD_COORDS);
            for t in 0..DEN_PAD_COORDS {
                cs.push(B::from(*self.main.cells.get(self.expected.pad_offset(sh, t) + idx)?));
            }
            C::from_coords(&cs)
        }
    }

    /// How the DB sum-check is proved.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DbMode {
        /// Rounds from the tables; finals from the fold.
        Honest,
        /// Rounds chosen to satisfy the chain from the verifier's target, whatever the tables
        /// say; finals honest (`fit_finals` false) or chosen to satisfy the last check.
        Fit { fit_finals: bool },
    }

    /// The prover's choices. `Default` is the honest prover.
    #[derive(Clone, Debug)]
    pub struct ProveCfg {
        pub e3_from_true: bool,
        pub req_from_true: bool,
        /// Den trees built from the true columns, not the committed ones.
        pub trees_from_true: bool,
        /// Families the prover puts in its own `T` and `W`: leaf, E3, requant.
        pub families: [bool; 3],
        pub mode: DbMode,
        /// T-DB-7: draw `lambda` before the claim values, lie by `delta` at the 1st E3 pair
        /// and cancel it with the 2nd value.
        pub late_lambda_lie: Option<u64>,
        /// Absorb this root in place of the real one.
        pub forged_root: Option<[u8; 32]>,

        pub mask: MaskMode,

        pub filler: Filler,
        /// Seed of the mask coefficients and of the filler (fresh per proof; test value here).
        pub mask_seed: [u8; 32],
        /// Layer of the proof: in the domain label of the mask and of the filler, so that 16 layers
        /// under 1 seed never repeat the 51 mask values or the 189 filler cells.
        pub layer: usize,
    }

    /// The mask polynomial of the masked DB rounds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum MaskMode {
        /// Random `h` (the form of record).
        Random,
        /// PLANTED LEAK: `h = 0`, `S_H_db = 0`. The verifier accepts it (the mask is a privacy
        /// device, not a soundness one) and the rounds are `eps` times the plain rounds.
        Planted,
    }

    /// The pad column cells at `x >= N_D`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Filler {
        /// Random (the form of record).
        Random,
        /// PLANTED LEAK: 0, the pad finals are exact functionals of the claim pads.
        Zero,
    }

    impl Default for ProveCfg {
        fn default() -> Self {
            ProveCfg {
                e3_from_true: true,
                req_from_true: true,
                trees_from_true: false,
                families: [true; 3],
                mode: DbMode::Honest,
                late_lambda_lie: None,
                forged_root: None,
                mask: MaskMode::Random,
                filler: Filler::Random,
                mask_seed: [0x5A; 32],
                layer: 0,
            }
        }
    }

    pub struct Proved<C> {
        pub proof: DbLayerProof<C>,
        pub main: MainModel,
    }

    fn cvec<C: ChallengeField>(v: &[u64]) -> Vec<C> {
        v.iter().map(|&x| C::from_base(B::from(x))).collect()
    }

    /// `l_t` as `(p, q)` leaf tables of depth `n_Den + 1` (zero-extended by `x_n`).
    pub fn tree_tables<C: ChallengeField>(
        shape: &DenShape,
        cols: &DenColumns,
        t: DenTree,
        mu: C,
        gamma: C,
    ) -> (Vec<C>, Vec<C>) {
        let n = shape.cells_per_slot();
        let l = cols.leaf(t);
        let g = gamma - mu * C::from_base(B::from(t.tag() as u64));
        let mut q = Vec::with_capacity(2 * n);
        for &v in &l {
            q.push(g - C::from_base(B::from(v)));
        }
        q.extend(std::iter::repeat_n(g, n));
        (vec![C::one(); 2 * n], q)
    }

    /// The DB sum-check over `3` column tables and `3` weight tables.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_db_rounds<C: ChallengeField, F: FsChain>(
        mut wt: [Vec<C>; DEN_SLOTS],
        mut ct: [Vec<C>; DEN_SLOTS],
        target: C,
        mode: DbMode,
        ch: &mut F,
    ) -> (Vec<Vec<C>>, Vec<C>) {
        let n = wt[0].len().trailing_zeros() as usize;
        let two = C::from_base(B::from(2u64));
        let mut claim = target;
        let mut rounds = Vec::with_capacity(n);
        for j in 0..n {
            let half = wt[0].len() / 2;
            let msg = match mode {
                DbMode::Honest => {
                    let mut s = [C::zero(); 3];
                    for m in 0..half {
                        for k in 0..DEN_SLOTS {
                            let (w0, w1, c0, c1) = (wt[k][2 * m], wt[k][2 * m + 1], ct[k][2 * m], ct[k][2 * m + 1]);
                            s[0] += w0 * c0;
                            s[1] += w1 * c1;
                            s[2] += (w1 + w1 - w0) * (c1 + c1 - c0);
                        }
                    }
                    s.to_vec()
                }
                DbMode::Fit { .. } => {
                    let s0 = claim * two.inverse().expect("2 is invertible");
                    vec![s0, claim - s0, C::from_base(B::from(1_000 + j as u64))]
                }
            };
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            claim = interp_at(&msg, r).expect("3 values");
            rounds.push(msg);
            for k in 0..DEN_SLOTS {
                for t in [&mut wt[k], &mut ct[k]] {
                    for m in 0..half {
                        t[m] = t[2 * m] + r * (t[2 * m + 1] - t[2 * m]);
                    }
                    t.truncate(half);
                }
            }
        }
        let mut finals: Vec<C> = (0..DEN_SLOTS).map(|k| ct[k][0]).collect();
        if mode == (DbMode::Fit { fit_finals: true }) {
            // u~ chosen so that sum_k W_k(rho) f_k = the last claim
            let rest = w_sum(&wt, &finals, 1);
            finals[0] = (claim - rest) * wt[0][0].inverse().expect("W_u(rho) != 0");
        }
        absorb_ext(ch, DB_FINALS, &finals);
        (rounds, finals)
    }

    fn w_sum<C: ChallengeField>(wt: &[Vec<C>; DEN_SLOTS], f: &[C], from: usize) -> C {
        (from..DEN_SLOTS).fold(C::zero(), |a, k| a + wt[k][0] * f[k])
    }

    /// Weight tables `W_col(x) = sum_i lambda^i coeff eq(pt_i, x)` over the claims in `fams`.
    pub fn weight_tables<C: ChallengeField>(n: usize, claims: &[DbClaim<C>], lam: C, fams: [bool; 3]) -> [Vec<C>; DEN_SLOTS] {
        let mut w = [vec![C::zero(); 1 << n], vec![C::zero(); 1 << n], vec![C::zero(); 1 << n]];
        let mut p = C::one();
        for c in claims {
            let fi = match c.family {
                Family::Leaf => 0,
                Family::E3 => 1,
                Family::Req => 2,
            };
            if fams[fi] {
                let e = eq_table(&c.pt);
                for (k, coeff) in &c.terms {
                    let f = p * *coeff;
                    for (x, ex) in w[k.index()].iter_mut().zip(&e) {
                        *x += f * *ex;
                    }
                }
            }
            p *= lam;
        }
        w
    }

    pub fn target_of<C: ChallengeField>(claims: &[DbClaim<C>], lam: C, fams: [bool; 3]) -> C {
        let mut p = C::one();
        let mut t = C::zero();
        for c in claims {
            let fi = match c.family {
                Family::Leaf => 0,
                Family::E3 => 1,
                Family::Req => 2,
            };
            if fams[fi] {
                t += p * c.value;
            }
            p *= lam;
        }
        t
    }

    /// The DB sum-check over `K` column tables and `K` weight tables (the masked form has 6).
    /// The tables are Secret (they derive from the Den columns and the pads): they sit under a
    /// scrub guard and are zeroed on return, error and unwind (ERR_CLEAR).
    #[allow(clippy::too_many_arguments)]
    pub fn prove_db_rounds_cols<C: ChallengeField, F: FsChain>(
        wt: Vec<Vec<C>>,
        ct: Vec<Vec<C>>,
        target: C,
        mode: DbMode,
        finals_tag: Tag,
        ch: &mut F,
    ) -> (Vec<Vec<C>>, Vec<C>) {
        let (mut wt, mut ct) = (SecretTables(wt), SecretTables(ct));
        let cols = wt.0.len();
        let n = wt.0[0].len().trailing_zeros() as usize;
        let two = C::from_base(B::from(2u64));
        let mut claim = target;
        let mut rounds = Vec::with_capacity(n);
        for j in 0..n {
            if super::hooks::PANIC_ROUND.with(|m| m.get()) == j + 1 {
                panic!("injected prover fault");
            }
            let half = wt.0[0].len() / 2;
            let msg = match mode {
                DbMode::Honest => {
                    let mut s = [C::zero(); 3];
                    for m in 0..half {
                        for k in 0..cols {
                            let (w0, w1, c0, c1) = (wt.0[k][2 * m], wt.0[k][2 * m + 1], ct.0[k][2 * m], ct.0[k][2 * m + 1]);
                            s[0] += w0 * c0;
                            s[1] += w1 * c1;
                            s[2] += (w1 + w1 - w0) * (c1 + c1 - c0);
                        }
                    }
                    s.to_vec()
                }
                DbMode::Fit { .. } => {
                    let s0 = claim * two.inverse().expect("2 is invertible");
                    vec![s0, claim - s0, C::from_base(B::from(1_000 + j as u64))]
                }
            };
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            claim = interp_at(&msg, r).expect("3 values");
            rounds.push(msg);
            for k in 0..cols {
                for t in [&mut wt.0[k], &mut ct.0[k]] {
                    for m in 0..half {
                        t[m] = t[2 * m] + r * (t[2 * m + 1] - t[2 * m]);
                    }
                    t.truncate(half);
                }
            }
        }
        let mut finals: Vec<C> = (0..cols).map(|k| ct.0[k][0]).collect();
        if mode == (DbMode::Fit { fit_finals: true }) {
            let rest = (1..cols).fold(C::zero(), |a, k| a + wt.0[k][0] * finals[k]);
            finals[0] = (claim - rest) * wt.0[0][0].inverse().expect("W_u(rho) != 0");
        }
        absorb_ext(ch, finals_tag, &finals);
        (rounds, finals)
    }

    /// A uniform `GF(p^3)` value from a keyed PRF (the mask and the filler of the reference prover).
    pub fn rand_c<C: ChallengeField>(seed: &[u8; 32], label: &[u8], i: u64) -> C {
        const P: u64 = 0xFFFF_FFFF_0000_0001;
        let mut h = blake3::Hasher::new_keyed(seed);
        h.update(label);
        h.update(&i.to_le_bytes());
        let mut out = vec![0u8; 8 * C::DEGREE];
        h.finalize_xof().fill(&mut out);
        let cs: Vec<B> = (0..C::DEGREE).map(|t| B::from(u64::from_le_bytes(out[8 * t..8 * t + 8].try_into().unwrap()) % P)).collect();
        C::from_coords(&cs).expect("DEGREE coordinates")
    }

    /// The PRF domain label of `base` at `layer`: the layer is part of the label.
    pub fn layer_label(base: &[u8], layer: usize) -> Vec<u8> {
        let mut l = base.to_vec();
        l.extend_from_slice(b"/layer");
        l.extend_from_slice(&(layer as u64).to_le_bytes());
        l
    }

    /// The mask coefficients `c_k` of round `j` at cell `3 j + k` (`3 n_Den` values) of `layer`.
    pub fn mask_coeffs<C: ChallengeField>(shape: &DenShape, seed: &[u8; 32], layer: usize, mode: MaskMode) -> Vec<C> {
        let label = layer_label(b"fasr-d30a-db-mask", layer);
        (0..shape.mask_coeffs()).map(|i| if mode == MaskMode::Planted { C::zero() } else { rand_c::<C>(seed, &label, i as u64) }).collect()
    }

    /// The pad column of the main: the `N_D` claim pads, then the filler to `2^pad_vars` cells.
    pub fn pad_column<C: ChallengeField>(shape: &DenShape, pads: &[C], seed: &[u8; 32], layer: usize, filler: Filler) -> Vec<C> {
        let label = layer_label(b"fasr-d30a-db-filler", layer);
        (0..shape.pad_cells())
            .map(|x| match pads.get(x) {
                Some(p) => *p,
                None if filler == Filler::Random => rand_c::<C>(seed, &label, x as u64),
                None => C::zero(),
            })
            .collect()
    }

    fn two_pow<C: ChallengeField>(e: usize) -> C {
        C::from_base(B::from(1u64 << e))
    }

    /// `S_H_db = sum_x h(x) = 2^(n-1) sum_j (2 c0_j + c1_j + c2_j)`.
    pub fn mask_sum_of<C: ChallengeField>(n: usize, m: &[C]) -> C {
        let mut t = C::zero();
        for j in 0..n {
            t += m[3 * j] + m[3 * j] + m[3 * j + 1] + m[3 * j + 2];
        }
        t * two_pow::<C>(n - 1)
    }

    /// The MASKED DB sum-check over `K` column tables and `K` weight tables. The claim is
    /// `claim0 = eps T + S_H_db` and every round message is `eps g_j + h_j`, where
    /// `h_j(t) = 2^rem (sum_{i<j} s_i(r_i) + s_j(t)) + 2^(rem-1) sum_{i>j} (s_i(0) + s_i(1))`
    /// (`rem = n - 1 - j` variables remain). The finals are the `K` column values and `h~(rho) =
    /// sum_j s_j(rho_j)`, in the frame `finals_tag`. Returns the rounds, the finals (with `h~`
    /// last) and the point.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_db_rounds_masked<C: ChallengeField, F: FsChain>(
        wt: Vec<Vec<C>>,
        ct: Vec<Vec<C>>,
        claim0: C,
        eps: C,
        mask: &[C],
        mode: DbMode,
        finals_tag: Tag,
        ch: &mut F,
    ) -> (Vec<Vec<C>>, Vec<C>, Vec<C>) {
        let (mut wt, mut ct) = (SecretTables(wt), SecretTables(ct));
        let mask = SecretTables(vec![mask.to_vec()]);
        let m = &mask.0[0];
        let cols = wt.0.len();
        let n = wt.0[0].len().trailing_zeros() as usize;
        let two = C::from_base(B::from(2u64));
        let s_at = |j: usize, t: C| m[3 * j] + t * (m[3 * j + 1] + t * m[3 * j + 2]);
        let mut claim = claim0;
        let mut rounds = Vec::with_capacity(n);
        let mut rho = Vec::with_capacity(n);
        let mut pre = C::zero();
        for j in 0..n {
            if super::hooks::PANIC_ROUND.with(|mm| mm.get()) == j + 1 {
                panic!("injected prover fault");
            }
            let half = wt.0[0].len() / 2;
            let msg = match mode {
                DbMode::Honest => {
                    let mut s = [C::zero(); 3];
                    for mi in 0..half {
                        for k in 0..cols {
                            let (w0, w1, c0, c1) = (wt.0[k][2 * mi], wt.0[k][2 * mi + 1], ct.0[k][2 * mi], ct.0[k][2 * mi + 1]);
                            s[0] += w0 * c0;
                            s[1] += w1 * c1;
                            s[2] += (w1 + w1 - w0) * (c1 + c1 - c0);
                        }
                    }
                    let rem = n - 1 - j;
                    let post = (j + 1..n).fold(C::zero(), |a, i| a + s_at(i, C::zero()) + s_at(i, C::one()));
                    let post_term = if rem >= 1 { post * two_pow::<C>(rem - 1) } else { C::zero() };
                    (0..3u64)
                        .map(|t| {
                            let tt = C::from_base(B::from(t));
                            eps * s[t as usize] + two_pow::<C>(rem) * (pre + s_at(j, tt)) + post_term
                        })
                        .collect::<Vec<C>>()
                }
                DbMode::Fit { .. } => {
                    let s0 = claim * two.inverse().expect("2 is invertible");
                    vec![s0, claim - s0, C::from_base(B::from(1_000 + j as u64))]
                }
            };
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            claim = interp_at(&msg, r).expect("3 values");
            rounds.push(msg);
            rho.push(r);
            pre += s_at(j, r);
            for k in 0..cols {
                for t in [&mut wt.0[k], &mut ct.0[k]] {
                    for mi in 0..half {
                        t[mi] = t[2 * mi] + r * (t[2 * mi + 1] - t[2 * mi]);
                    }
                    t.truncate(half);
                }
            }
        }
        let hrho = pre;
        let mut finals: Vec<C> = (0..cols).map(|k| ct.0[k][0]).collect();
        if mode == (DbMode::Fit { fit_finals: true }) {
            let rest = (1..cols).fold(C::zero(), |a, k| a + wt.0[k][0] * finals[k]);
            let inv_e = eps.inverse().expect("eps != 0");
            finals[0] = ((claim - hrho) * inv_e - rest) * wt.0[0][0].inverse().expect("W_u(rho) != 0");
        }
        finals.push(hrho);
        absorb_ext(ch, finals_tag, &finals);
        (rounds, finals, rho)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prove_db_layer_masked<C: ChallengeField, F: FsChain>(
        shape: &DenShape,
        true_cols: &DenColumns,
        committed: &DenColumns,
        pads: &[C],
        written: DenRegistry,
        cfg: &ProveCfg,
        ch: &mut F,
    ) -> Proved<C> {
        let n = shape.n_den();
        assert_eq!(pads.len(), shape.n_claims(), "1 pad per claim");
        let padcol = pad_column(shape, pads, &cfg.mask_seed, cfg.layer, cfg.filler);
        let mask = mask_coeffs::<C>(shape, &cfg.mask_seed, cfg.layer, cfg.mask);
        let mut mask_cells = mask.clone();
        mask_cells.resize(shape.mask_cells(), C::zero());
        let main = MainModel::commit_masked(shape, written, committed, &padcol, &mask_cells);
        let root = cfg.forged_root.unwrap_or(main.root);
        ch.absorb(DB_MAIN_ROOT, &root);
        let mu = C::challenge(ch, RG_MU);
        let gamma = C::challenge(ch, RG_GAMMA);
        let src = if cfg.trees_from_true { true_cols } else { committed };
        let trees: Vec<(Vec<C>, Vec<C>)> = DenTree::ALL.iter().map(|&t| tree_tables(shape, src, t, mu, gamma)).collect();
        let (stack, zeta) = prove_stacked(&trees, &[true; DEN_TREES], shape.tree_depth(), ch);
        let s = C::one() - zeta[n];
        let mut w = [C::zero(); DEN_TREES];
        for t in DenTree::ALL {
            w[t.pos()] = s * mle(&cvec::<C>(&src.leaf(t)), &zeta[..n]);
        }
        let mut claims = leaf_claims(shape, w, &zeta).expect("zeta has n + 1 coordinates");
        let blocks = blocks_of(shape).expect("registered cover");
        let (e3w, rw) = (if cfg.e3_from_true { true_cols } else { committed }, if cfg.req_from_true { true_cols } else { committed });
        let (mut e3, mut req) = (Vec::new(), Vec::new());
        for h in 0..shape.heads {
            for (b, blk) in blocks.iter().enumerate() {
                let theta = challenges::<C, F>(ch, SC_ROW_POINT, blk.0);
                let pt = e3_point(shape, *blk, h, &theta).unwrap();
                let (ia, ib) = (shape.e3_claim_index(h, b, 0).unwrap(), shape.e3_claim_index(h, b, 1).unwrap());
                let v = [
                    mle(&cvec::<C>(e3w.col(DenCol::U)), &pt) + pads[ia],
                    mle(&cvec::<C>(e3w.col(DenCol::C)), &pt) + pads[ib],
                ];
                absorb_ext(ch, EXP_DCLAIM, &v);
                claims.extend(e3_claim_pair(&pt, &v));
                e3.push(v);
            }
        }
        for h in 0..shape.heads {
            let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
            let pt = req_point(shape, h, &rho_row).unwrap();
            let (ia, ib) = (shape.req_claim_index(h, 0).unwrap(), shape.req_claim_index(h, 1).unwrap());
            let v = [
                mle(&cvec::<C>(rw.col(DenCol::U)), &pt) + pads[ia],
                mle(&cvec::<C>(rw.col(DenCol::C)), &pt) + pads[ib],
            ];
            absorb_ext(ch, SC_FINALS, &v);
            claims.extend(req_claim_pair(&pt, &v));
            req.push(v);
        }
        let lam = C::challenge(ch, DB_LAMBDA);
        let mut wt = weight_tables(n, &claims, lam, cfg.families).to_vec();
        let target = target_of(&claims, lam, cfg.families);
        let mut ct = vec![cvec::<C>(&committed.u), cvec::<C>(&committed.ul), cvec::<C>(&committed.c)];
        for t in 0..DEN_PAD_COORDS {
            let e = coord_unit::<C>(t).expect("degree 3");
            let mut wtab = vec![C::zero(); 1 << n];
            let mut ctab = vec![C::zero(); 1 << n];
            let mut lp = C::one();
            for x in 0..shape.pad_cells() {
                // weight lam^x on the claim cells only; the filler tail has weight 0
                if x < shape.n_claims() {
                    wtab[x] = e * lp;
                    lp *= lam;
                }
                ctab[x] = C::from_base(padcol[x].coords()[t]);
            }
            wt.push(wtab);
            ct.push(ctab);
        }
        let s_h = mask_sum_of::<C>(n, &mask);
        absorb_ext(ch, DB_MASK_SUM, &[s_h]);
        let eps = C::challenge(ch, DB_EPS);
        let (rounds, finals, _rho) = prove_db_rounds_masked(wt, ct, eps * target + s_h, eps, &mask, cfg.mode, DB_FINALS_M, ch);
        Proved { proof: DbLayerProof { d_b_count: 0, main_root: root, stack, e3, req, rounds, finals, mask_sum: vec![s_h] }, main }
    }

    /// Proved output of [`prove_db_layer_v6_folded`].
    pub struct FoldedProved<C> {
        pub proof: DbLayerFoldedProof<C>,
        pub main: MainModel,
        pub thetas: Vec<Vec<C>>,
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prove_db_layer_v6_folded<C: ChallengeField, F: FsChain>(
        shape: &DenShape,
        true_cols: &DenColumns,
        committed: &DenColumns,
        pads: &[C],
        written: DenRegistry,
        cfg: &ProveCfg,
        ch: &mut F,
    ) -> Result<FoldedProved<C>, DbReject> {
        if cfg.layer >= MAX_LAYERS_V6 as usize {
            return Err(DbReject::Named(DbRefusal::Shape));
        }
        let n = shape.n_den();
        if pads.len() != shape.n_claims() {
            return Err(DbReject::Named(DbRefusal::ClaimCount));
        }
        let padcol = pad_column(shape, pads, &cfg.mask_seed, cfg.layer, cfg.filler);
        let mask = mask_coeffs::<C>(shape, &cfg.mask_seed, cfg.layer, cfg.mask);
        let mut mask_cells = mask.clone();
        mask_cells.resize(shape.mask_cells(), C::zero());
        let main = MainModel::commit_masked(shape, written, committed, &padcol, &mask_cells);
        let root = cfg.forged_root.unwrap_or(main.root);
        ch.absorb(DB_MAIN_ROOT, &root);
        let mu = C::challenge(ch, RG_MU);
        let gamma = C::challenge(ch, RG_GAMMA);
        let src = if cfg.trees_from_true { true_cols } else { committed };
        let trees: Vec<(Vec<C>, Vec<C>)> = DenTree::ALL.iter().map(|&t| tree_tables(shape, src, t, mu, gamma)).collect();
        let (stack, zeta) = prove_stacked(&trees, &[true; DEN_TREES], shape.tree_depth(), ch);
        let s = C::one() - zeta[n];
        let mut w = [C::zero(); DEN_TREES];
        for t in DenTree::ALL {
            w[t.pos()] = s * mle(&cvec::<C>(&src.leaf(t)), &zeta[..n]);
        }
        let mut claims = leaf_claims(shape, w, &zeta).ok_or(DbReject::Named(DbRefusal::Shape))?;
        let blocks = blocks_of(shape).map_err(DbReject::Named)?;
        let (e3w, rw) = (
            if cfg.e3_from_true { true_cols } else { committed },
            if cfg.req_from_true { true_cols } else { committed },
        );
        let (mut e3, mut req, mut thetas) = (Vec::new(), Vec::new(), Vec::new());
        for h in 0..shape.heads {
            for (b, blk) in blocks.iter().enumerate() {
                let theta = challenges::<C, F>(ch, SC_ROW_POINT, blk.0);
                let pt = e3_point(shape, *blk, h, &theta).ok_or(DbReject::Named(DbRefusal::Shape))?;
                let (ia, ib) = (
                    shape.e3_claim_index(h, b, 0).ok_or(DbReject::Named(DbRefusal::Shape))?,
                    shape.e3_claim_index(h, b, 1).ok_or(DbReject::Named(DbRefusal::Shape))?,
                );
                let v = [
                    mle(&cvec::<C>(e3w.col(DenCol::U)), &pt) + pads[ia],
                    mle(&cvec::<C>(e3w.col(DenCol::C)), &pt) + pads[ib],
                ];
                absorb_ext(ch, EXP_DCLAIM, &v);
                claims.extend(e3_claim_pair(&pt, &v));
                e3.push(v);
                thetas.push(theta);
            }
        }
        for h in 0..shape.heads {
            let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
            let pt = req_point(shape, h, &rho_row).ok_or(DbReject::Named(DbRefusal::Shape))?;
            let (ia, ib) = (
                shape.req_claim_index(h, 0).ok_or(DbReject::Named(DbRefusal::Shape))?,
                shape.req_claim_index(h, 1).ok_or(DbReject::Named(DbRefusal::Shape))?,
            );
            let v = [
                mle(&cvec::<C>(rw.col(DenCol::U)), &pt) + pads[ia],
                mle(&cvec::<C>(rw.col(DenCol::C)), &pt) + pads[ib],
            ];
            absorb_ext(ch, SC_FINALS, &v);
            claims.extend(req_claim_pair(&pt, &v));
            req.push(v);
        }
        let lam = C::challenge(ch, DB_LAMBDA);
        let mut wt = weight_tables(n, &claims, lam, cfg.families).to_vec();
        let target = target_of(&claims, lam, cfg.families);
        let mut ct = vec![cvec::<C>(&committed.u), cvec::<C>(&committed.ul), cvec::<C>(&committed.c)];
        for t in 0..DEN_PAD_COORDS {
            let e = coord_unit::<C>(t).ok_or(DbReject::Named(DbRefusal::DenPadCells))?;
            let mut wtab = vec![C::zero(); 1 << n];
            let mut ctab = vec![C::zero(); 1 << n];
            let mut lp = C::one();
            for x in 0..shape.pad_cells() {
                if x < shape.n_claims() {
                    wtab[x] = e * lp;
                    lp *= lam;
                }
                ctab[x] = C::from_base(padcol[x].coords()[t]);
            }
            wt.push(wtab);
            ct.push(ctab);
        }
        let s_h = mask_sum_of::<C>(n, &mask);
        absorb_ext(ch, DB_MASK_SUM, &[s_h]);
        let eps = C::challenge(ch, DB_EPS);
        // Folded 0xF6 rounds: same masked sum-check, NO DB_FINALS_M absorbed or emitted on wire.
        let (mut wt_s, mut ct_s) = (SecretTables(wt), SecretTables(ct));
        let cols = wt_s.0.len();
        let two = C::from_base(B::from(2u64));
        let mut claim = eps * target + s_h;
        let mut rounds = Vec::with_capacity(n);
        let mut pre = C::zero();
        let s_at = |j: usize, x: C| mask[3 * j] + x * (mask[3 * j + 1] + x * mask[3 * j + 2]);
        for j in 0..n {
            let half = wt_s.0[0].len() / 2;
            let msg = match cfg.mode {
                DbMode::Honest => {
                    let mut s = [C::zero(); 3];
                    for mi in 0..half {
                        for k in 0..cols {
                            let (w0, w1, c0, c1) = (
                                wt_s.0[k][2 * mi],
                                wt_s.0[k][2 * mi + 1],
                                ct_s.0[k][2 * mi],
                                ct_s.0[k][2 * mi + 1],
                            );
                            s[0] += w0 * c0;
                            s[1] += w1 * c1;
                            s[2] += (w1 + w1 - w0) * (c1 + c1 - c0);
                        }
                    }
                    let rem = n - 1 - j;
                    let post = (j + 1..n).fold(C::zero(), |a, i| a + s_at(i, C::zero()) + s_at(i, C::one()));
                    let post_term = if rem >= 1 { post * two_pow::<C>(rem - 1) } else { C::zero() };
                    (0..3u64)
                        .map(|t| {
                            let tt = C::from_base(B::from(t));
                            eps * s[t as usize] + two_pow::<C>(rem) * (pre + s_at(j, tt)) + post_term
                        })
                        .collect::<Vec<C>>()
                }
                DbMode::Fit { .. } => {
                    let s0 = claim * two.inverse().expect("2 is invertible");
                    vec![s0, claim - s0, C::from_base(B::from(1_000 + j as u64))]
                }
            };
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            claim = interp_at(&msg, r).expect("3 values");
            rounds.push(msg);
            pre += s_at(j, r);
            for k in 0..cols {
                for t in [&mut wt_s.0[k], &mut ct_s.0[k]] {
                    for mi in 0..half {
                        t[mi] = t[2 * mi] + r * (t[2 * mi + 1] - t[2 * mi]);
                    }
                    t.truncate(half);
                }
            }
        }
        Ok(FoldedProved {
            proof: DbLayerFoldedProof {
                d_b_count: 0,
                clear_finals: Vec::new(),
                main_root: root,
                stack,
                e3,
                req,
                rounds,
                mask_sum: vec![s_h],
            },
            main,
            thetas,
        })
    }

    /// State held between Phase A (`prove_db_prologue_v6`) and Phase C (`prove_db_closing_v6`)
    /// on a single layer transcript (E-20 (9) order).
    pub struct DbPrologueState<C> {
        pub main: MainModel,
        pub root: [u8; 32],
        pub stack: StackProof<C>,
        pub leaf_claims: Vec<DbClaim<C>>,
        pub padcol: Vec<C>,
        pub mask: Vec<C>,
    }

    /// Phase A prover on a single layer transcript: commits Den + pad + mask cells, absorbs
    /// `DB_MAIN_ROOT`, draws `RG_MU`/`RG_GAMMA`, and proves the 3 Den range trees.
    pub fn prove_db_prologue_v6<C: ChallengeField, F: FsChain>(
        shape: &DenShape,
        true_cols: &DenColumns,
        committed: &DenColumns,
        pads: &[C],
        written: DenRegistry,
        cfg: &ProveCfg,
        ch: &mut F,
    ) -> Result<DbPrologueState<C>, DbReject> {
        let _ = LiveProveCfg::new(u32::try_from(cfg.layer).map_err(|_| DbReject::Named(DbRefusal::Shape))?, cfg.mask_seed)?;
        let n = shape.n_den();
        if pads.len() != shape.n_claims() {
            return Err(DbReject::Named(DbRefusal::ClaimCount));
        }
        let padcol = pad_column(shape, pads, &cfg.mask_seed, cfg.layer, cfg.filler);
        let mask = mask_coeffs::<C>(shape, &cfg.mask_seed, cfg.layer, cfg.mask);
        let mut mask_cells = mask.clone();
        mask_cells.resize(shape.mask_cells(), C::zero());
        let main = MainModel::commit_masked(shape, written, committed, &padcol, &mask_cells);
        let root = cfg.forged_root.unwrap_or(main.root);
        ch.absorb(DB_MAIN_ROOT, &root);
        let mu = C::challenge(ch, RG_MU);
        let gamma = C::challenge(ch, RG_GAMMA);
        let src = if cfg.trees_from_true { true_cols } else { committed };
        let trees: Vec<(Vec<C>, Vec<C>)> = DenTree::ALL.iter().map(|&t| tree_tables(shape, src, t, mu, gamma)).collect();
        let (stack, zeta) = prove_stacked(&trees, &[true; DEN_TREES], shape.tree_depth(), ch);
        let s = C::one() - zeta[n];
        let mut w = [C::zero(); DEN_TREES];
        for t in DenTree::ALL {
            w[t.pos()] = s * mle(&cvec::<C>(&src.leaf(t)), &zeta[..n]);
        }
        let leaf_claims = leaf_claims(shape, w, &zeta).ok_or(DbReject::Named(DbRefusal::Shape))?;
        Ok(DbPrologueState { main, root, stack, leaf_claims, padcol, mask })
    }

    /// Form A1 state for [`prove_db_closing_v6`] (no DB prologue, 0 transcript events): the
    /// masked main commit, an empty Den stack and the null `Leaf` slots of [`super::a1_leaf_slots`].
    /// The 3 leaf pads must be 0 (the lambda identity of the closing forces their cells to 0).
    pub fn prove_db_a1_state_v6<C: ChallengeField>(
        shape: &DenShape,
        committed: &DenColumns,
        pads: &[C],
        written: DenRegistry,
        cfg: &ProveCfg,
    ) -> Result<DbPrologueState<C>, DbReject> {
        let _ = LiveProveCfg::new(u32::try_from(cfg.layer).map_err(|_| DbReject::Named(DbRefusal::Shape))?, cfg.mask_seed)?;
        if pads.len() != shape.n_claims() {
            return Err(DbReject::Named(DbRefusal::ClaimCount));
        }
        if pads[..DEN_TREES].iter().any(|p| !p.is_zero()) {
            return Err(DbReject::Named(DbRefusal::DenPadCells));
        }
        let padcol = pad_column(shape, pads, &cfg.mask_seed, cfg.layer, cfg.filler);
        let mask = mask_coeffs::<C>(shape, &cfg.mask_seed, cfg.layer, cfg.mask);
        let mut mask_cells = mask.clone();
        mask_cells.resize(shape.mask_cells(), C::zero());
        let main = MainModel::commit_masked(shape, written, committed, &padcol, &mask_cells);
        let root = cfg.forged_root.unwrap_or(main.root);
        let stack = StackProof { roots: Vec::new(), layers: Vec::new(), unstack: Vec::new() };
        Ok(DbPrologueState { main, root, stack, leaf_claims: super::a1_leaf_slots(shape), padcol, mask })
    }

    /// Evaluate the masked Den claim pair `[u~(pt) + p_a, c~(pt) + p_b]` for `(head, block, theta)`.
    pub fn eval_e3_dclaim_masked<C: ChallengeField>(
        shape: &DenShape,
        cols: &DenColumns,
        pads: &[C],
        head: usize,
        block: usize,
        theta: &[C],
    ) -> Result<[C; 2], DbReject> {
        let blocks = blocks_of(shape).map_err(DbReject::Named)?;
        let pt = e3_point(shape, blocks[block], head, theta).ok_or(DbReject::Named(DbRefusal::Shape))?;
        let ia = shape.e3_claim_index(head, block, 0).ok_or(DbReject::Named(DbRefusal::Shape))?;
        let ib = shape.e3_claim_index(head, block, 1).ok_or(DbReject::Named(DbRefusal::Shape))?;
        Ok([mle(&cvec::<C>(cols.col(DenCol::U)), &pt) + pads[ia], mle(&cvec::<C>(cols.col(DenCol::C)), &pt) + pads[ib]])
    }

    /// Phase C prover on a single layer transcript: binds the E3 `(theta, dclaim)` pairs produced
    /// during Phase B, proves the requant pairs and masked DB sum-check, and emits a folded proof
    /// with `0` clear `D_b` and `0` clear DB finals.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_db_closing_v6<C: ChallengeField, F: FsChain>(
        shape: &DenShape,
        true_cols: &DenColumns,
        committed: &DenColumns,
        pads: &[C],
        cfg: &ProveCfg,
        st: DbPrologueState<C>,
        e3_thetas: Vec<Vec<C>>,
        e3_dclaims: Vec<[C; 2]>,
        ch: &mut F,
    ) -> Result<FoldedProved<C>, DbReject> {
        let n = shape.n_den();
        let blocks = blocks_of(shape).map_err(DbReject::Named)?;
        if e3_thetas.len() != shape.heads * shape.e3_blocks || e3_dclaims.len() != shape.heads * shape.e3_blocks {
            return Err(DbReject::Named(DbRefusal::ClaimCount));
        }
        let mut claims = st.leaf_claims;
        for h in 0..shape.heads {
            for (b, blk) in blocks.iter().enumerate() {
                let idx = h * shape.e3_blocks + b;
                let pt = e3_point(shape, *blk, h, &e3_thetas[idx]).ok_or(DbReject::Named(DbRefusal::Shape))?;
                claims.extend(e3_claim_pair(&pt, &e3_dclaims[idx]));
            }
        }
        let rw = if cfg.req_from_true { true_cols } else { committed };
        let mut req = Vec::with_capacity(shape.heads);
        for h in 0..shape.heads {
            let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
            let pt = req_point(shape, h, &rho_row).ok_or(DbReject::Named(DbRefusal::Shape))?;
            let (ia, ib) = (
                shape.req_claim_index(h, 0).ok_or(DbReject::Named(DbRefusal::Shape))?,
                shape.req_claim_index(h, 1).ok_or(DbReject::Named(DbRefusal::Shape))?,
            );
            let v = [
                mle(&cvec::<C>(rw.col(DenCol::U)), &pt) + pads[ia],
                mle(&cvec::<C>(rw.col(DenCol::C)), &pt) + pads[ib],
            ];
            absorb_ext(ch, SC_FINALS, &v);
            claims.extend(req_claim_pair(&pt, &v));
            req.push(v);
        }
        let lam = C::challenge(ch, DB_LAMBDA);
        let mut wt = weight_tables(n, &claims, lam, cfg.families).to_vec();
        let target = target_of(&claims, lam, cfg.families);
        let mut ct = vec![cvec::<C>(&committed.u), cvec::<C>(&committed.ul), cvec::<C>(&committed.c)];
        for t in 0..DEN_PAD_COORDS {
            let e = coord_unit::<C>(t).ok_or(DbReject::Named(DbRefusal::DenPadCells))?;
            let mut wtab = vec![C::zero(); 1 << n];
            let mut ctab = vec![C::zero(); 1 << n];
            let mut lp = C::one();
            for x in 0..shape.pad_cells() {
                if x < shape.n_claims() {
                    wtab[x] = e * lp;
                    lp *= lam;
                }
                ctab[x] = C::from_base(st.padcol[x].coords()[t]);
            }
            wt.push(wtab);
            ct.push(ctab);
        }
        let s_h = mask_sum_of::<C>(n, &st.mask);
        absorb_ext(ch, DB_MASK_SUM, &[s_h]);
        let eps = C::challenge(ch, DB_EPS);
        let (mut wt_s, mut ct_s) = (SecretTables(wt), SecretTables(ct));
        let cols = wt_s.0.len();
        let two = C::from_base(B::from(2u64));
        let mut claim = eps * target + s_h;
        let mut rounds = Vec::with_capacity(n);
        let mut pre = C::zero();
        let s_at = |j: usize, x: C| st.mask[3 * j] + x * (st.mask[3 * j + 1] + x * st.mask[3 * j + 2]);
        for j in 0..n {
            let half = wt_s.0[0].len() / 2;
            let msg = match cfg.mode {
                DbMode::Honest => {
                    let mut s = [C::zero(); 3];
                    for mi in 0..half {
                        for k in 0..cols {
                            let (w0, w1, c0, c1) = (
                                wt_s.0[k][2 * mi],
                                wt_s.0[k][2 * mi + 1],
                                ct_s.0[k][2 * mi],
                                ct_s.0[k][2 * mi + 1],
                            );
                            s[0] += w0 * c0;
                            s[1] += w1 * c1;
                            s[2] += (w1 + w1 - w0) * (c1 + c1 - c0);
                        }
                    }
                    let rem = n - 1 - j;
                    let post = (j + 1..n).fold(C::zero(), |a, i| a + s_at(i, C::zero()) + s_at(i, C::one()));
                    let post_term = if rem >= 1 { post * two_pow::<C>(rem - 1) } else { C::zero() };
                    (0..3u64)
                        .map(|t| {
                            let tt = C::from_base(B::from(t));
                            eps * s[t as usize] + two_pow::<C>(rem) * (pre + s_at(j, tt)) + post_term
                        })
                        .collect::<Vec<C>>()
                }
                DbMode::Fit { .. } => {
                    let s0 = claim * two.inverse().expect("2 is invertible");
                    vec![s0, claim - s0, C::from_base(B::from(1_000 + j as u64))]
                }
            };
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            claim = interp_at(&msg, r).expect("3 values");
            rounds.push(msg);
            pre += s_at(j, r);
            for k in 0..cols {
                for t in [&mut wt_s.0[k], &mut ct_s.0[k]] {
                    for mi in 0..half {
                        t[mi] = t[2 * mi] + r * (t[2 * mi + 1] - t[2 * mi]);
                    }
                    t.truncate(half);
                }
            }
        }
        Ok(FoldedProved {
            proof: DbLayerFoldedProof {
                d_b_count: 0,
                clear_finals: Vec::new(),
                main_root: st.root,
                stack: st.stack,
                e3: e3_dclaims,
                req,
                rounds,
                mask_sum: vec![s_h],
            },
            main: st.main,
            thetas: e3_thetas,
        })
    }

    /// The prover of 1 layer. `true_cols` are the real columns, `committed` what the main holds.
    pub fn prove_db_layer<C: ChallengeField, F: FsChain>(
        shape: &DenShape,
        true_cols: &DenColumns,
        committed: &DenColumns,
        written: DenRegistry,
        cfg: &ProveCfg,
        ch: &mut F,
    ) -> Proved<C> {
        let n = shape.n_den();
        let main = MainModel::commit(shape, written, committed);
        let root = cfg.forged_root.unwrap_or(main.root);
        ch.absorb(DB_MAIN_ROOT, &root);
        let mu = C::challenge(ch, RG_MU);
        let gamma = C::challenge(ch, RG_GAMMA);
        let src = if cfg.trees_from_true { true_cols } else { committed };
        let trees: Vec<(Vec<C>, Vec<C>)> = DenTree::ALL.iter().map(|&t| tree_tables(shape, src, t, mu, gamma)).collect();
        let (stack, zeta) = prove_stacked(&trees, &[true; DEN_TREES], shape.tree_depth(), ch);
        // leaf claims from the tree leaves directly: w_t = (1 - zeta_n) l_t~(zeta')
        let s = C::one() - zeta[n];
        let mut w = [C::zero(); DEN_TREES];
        for t in DenTree::ALL {
            w[t.pos()] = s * mle(&cvec::<C>(&src.leaf(t)), &zeta[..n]);
        }
        let mut claims = leaf_claims(shape, w, &zeta).expect("zeta has n + 1 coordinates");
        let early = cfg.late_lambda_lie.map(|_| C::challenge(ch, DB_LAMBDA));
        let blocks = blocks_of(shape).expect("registered cover");
        let (e3w, rw) = (if cfg.e3_from_true { true_cols } else { committed }, if cfg.req_from_true { true_cols } else { committed });
        let (mut e3, mut req) = (Vec::new(), Vec::new());
        let mut first = true;
        for h in 0..shape.heads {
            for blk in &blocks {
                let theta = challenges::<C, F>(ch, SC_ROW_POINT, blk.0);
                let pt = e3_point(shape, *blk, h, &theta).unwrap();
                let mut v = [mle(&cvec::<C>(e3w.col(DenCol::U)), &pt), mle(&cvec::<C>(e3w.col(DenCol::C)), &pt)];
                if let (Some(delta), Some(lam), true) = (cfg.late_lambda_lie, early, first) {
                    // claim indices 3 and 4: weights lambda^3, lambda^4
                    let d = C::from_base(B::from(delta));
                    v[0] += d;
                    v[1] -= d * lam.inverse().expect("lambda != 0");
                }
                first = false;
                absorb_ext(ch, EXP_DCLAIM, &v);
                claims.extend(e3_claim_pair(&pt, &v));
                e3.push(v);
            }
        }
        for h in 0..shape.heads {
            let rho_row = challenges::<C, F>(ch, SC_CH, shape.log_s as usize);
            let pt = req_point(shape, h, &rho_row).unwrap();
            let v = [mle(&cvec::<C>(rw.col(DenCol::U)), &pt), mle(&cvec::<C>(rw.col(DenCol::C)), &pt)];
            absorb_ext(ch, SC_FINALS, &v);
            claims.extend(req_claim_pair(&pt, &v));
            req.push(v);
        }
        let lam = early.unwrap_or_else(|| C::challenge(ch, DB_LAMBDA));
        let wt = weight_tables(n, &claims, lam, cfg.families);
        let target = target_of(&claims, lam, cfg.families);
        let ct = [cvec::<C>(&committed.u), cvec::<C>(&committed.ul), cvec::<C>(&committed.c)];
        let (rounds, finals) = prove_db_rounds(wt, ct, target, cfg.mode, ch);
        Proved { proof: DbLayerProof { d_b_count: 0, main_root: root, stack, e3, req, rounds, finals, mask_sum: vec![] }, main }
    }
}
