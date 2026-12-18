//! FT: batched fraction-tree GKR, verifier side (spec v1.2.1 1.5.3).
//!
//! Children `(p0, q0, p1, q1)` = `p(0,y), q(0,y), p(1,y), q(1,y)`; the layer
//! challenge `xi_j` becomes variable 0 of the next point.

use super::field::{ChallengeField, eq_eval};
use super::fs::{FsChain, absorb_ext};
use super::site::{Site, check, reject};
use super::sumcheck::verify_rounds;
use super::tags::{FT_BATCH, FT_CHILDREN, FT_LAYER, FT_ROOTS};
use ark_ff::{One, Zero};

/// Layer degree: `eq * p * q`.
pub const FT_DEGREE: usize = 3;

#[derive(Clone, Debug)]
pub struct FtLayer<C> {
    pub rounds: Vec<Vec<C>>,
    pub children: Vec<[C; 4]>,
}

#[derive(Clone, Debug)]
pub struct FtBatchProof<C> {
    /// `(P_t, Q_t)` per tree in B-1 order.
    pub roots: Vec<[C; 2]>,
    /// Layer `j = 0 .. depth - 1`, root first.
    pub layers: Vec<FtLayer<C>>,
}

/// The end point `zeta` and the leaf claims `(p_t~(zeta), q_t~(zeta))`.
#[derive(Clone, Debug)]
pub struct FtOut<C> {
    pub zeta: Vec<C>,
    pub leaves: Vec<[C; 2]>,
}

pub fn verify_ft_batch<C: ChallengeField, F: FsChain>(
    n_trees: usize,
    depth: usize,
    pr: &FtBatchProof<C>,
    ch: &mut F,
) -> Option<FtOut<C>> {
    if n_trees == 0
        || pr.roots.len() != n_trees
        || pr.layers.len() != depth
        || pr.layers.iter().any(|l| l.children.len() != n_trees)
    {
        return reject(Site::ProofShape);
    }
    let flat: Vec<C> = pr.roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat);
    check(Site::FtRootZero, pr.roots.iter().all(|r| !r[1].is_zero()))?;
    let mut cur: Vec<[C; 2]> = pr.roots.clone();
    let mut z: Vec<C> = Vec::new();
    for (j, layer) in pr.layers.iter().enumerate() {
        let eta: Vec<[C; 2]> = (0..n_trees)
            .map(|_| [C::challenge(ch, FT_BATCH), C::challenge(ch, FT_BATCH)])
            .collect();
        let claim = cur
            .iter()
            .zip(&eta)
            .fold(C::zero(), |a, (pq, e)| a + e[0] * pq[0] + e[1] * pq[1]);
        let (y, fin) = verify_rounds(claim, j, FT_DEGREE, &layer.rounds, ch)?;
        let flat: Vec<C> = layer
            .children
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect();
        absorb_ext(ch, FT_CHILDREN, &flat);
        let sum = layer
            .children
            .iter()
            .zip(&eta)
            .fold(C::zero(), |a, (c, e)| {
                let [p0, q0, p1, q1] = *c;
                a + e[0] * (p0 * q1 + p1 * q0) + e[1] * (q0 * q1)
            });
        check(Site::FtLayerRelation, fin == eq_eval(&z, &y)? * sum)?;
        let xi = C::challenge(ch, FT_LAYER);
        for (pq, c) in cur.iter_mut().zip(&layer.children) {
            let [p0, q0, p1, q1] = *c;
            *pq = [p0 + xi * (p1 - p0), q0 + xi * (q1 - q0)];
        }
        let mut zn = Vec::with_capacity(j + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
    }
    Some(FtOut {
        zeta: z,
        leaves: cur,
    })
}

/// First O_end scalar group of Parts 9/11 RTIE scalars (`q = 1223..=1382`, 160 groups).
pub const Q_RTIE_FIRST: u64 = crate::skel::mask_slot::Q_RTIE0;
/// Last inclusive O_end scalar group of Parts 9/11 RTIE scalars.
pub const Q_RTIE_LAST: u64 = 1_382;
/// Total RTIE scalar groups in the production `1x4096x16` G4 tree (`78 W + 82 T`).
pub const RTIE_SCALAR_COUNT: usize = 160;
/// Production G4 witness depth (`2^18` row-scale leaves).
pub const RTIE_PROD_W_DEPTH: usize = 18;
/// Production G4 table depth (`2^19` odd-mantissa range table leaves).
pub const RTIE_PROD_T_DEPTH: usize = 19;

pub const Q_RTIE_FIRST_V6: u64 = crate::skel::mask_slot::OEND_V6_RTIE.q_first;

pub const Q_RTIE_LAST_V6: u64 = crate::skel::mask_slot::OEND_V6_RTIE.q_last;

pub const RTIE_SCALAR_COUNT_V6: usize = 168;

pub const RTIE_PROD_T_DEPTH_V6: usize = 21;

pub const NAME_RTIE_HOME_BAND: &str = "RTIE O_end home cell outside q 1223..=1382";
pub const NAME_RTIE_HOME_MISSING: &str = "RTIE O_end home cell missing or count mismatch";
pub const NAME_RTIE_HOME_DUP: &str = "RTIE O_end home cell read more than once";
pub const NAME_RTIE_HOME_CELL3: &str = "RTIE O_end home cell 3 nonzero";
pub const NAME_RTIE_KAPPA_ZERO: &str = "RTIE mask coordinate on the Boolean cube";
pub const NAME_RTIE_COIN_FIELD: &str = "row scales: range coin field";
pub const NAME_RTIE_LR7: &str = "RTIE R-T7 blind sum c_W != c_T";
pub const NAME_RTIE_HOME_EVAL: &str = "RTIE O_end home claim evaluation mismatch";
pub const NAME_RTIE_STMT_INERT: &str = "RTIE masked arm requires exact statement byte 0xF6";

const _: () = assert!(Q_RTIE_FIRST == 1_223);
const _: () = assert!(Q_RTIE_LAST - Q_RTIE_FIRST + 1 == RTIE_SCALAR_COUNT as u64);
const _: () = assert!(Q_RTIE_FIRST_V6 == 1_553 && Q_RTIE_LAST_V6 == 1_720);
const _: () = assert!(Q_RTIE_LAST_V6 - Q_RTIE_FIRST_V6 + 1 == RTIE_SCALAR_COUNT_V6 as u64);
const _: () = assert!(RTIE_SCALAR_COUNT_V6 == 6 + 4 * RTIE_PROD_W_DEPTH + 6 + 4 * RTIE_PROD_T_DEPTH_V6);

/// Number of RTIE O_end scalars on one side of depth `n`: 6 ragged + 4 * n deep.
pub const fn rtie_side_scalars(depth: usize) -> usize {
    6 + 4 * depth
}

/// Total RTIE O_end scalars for `(n_w, n_t)`. At `(18, 19)` this is `78 + 82 = 160`.
pub const fn rtie_total_scalars(n_w: usize, n_t: usize) -> usize {
    rtie_side_scalars(n_w) + rtie_side_scalars(n_t)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtieHomePlan {
    pub n_w: usize,
    pub n_t: usize,
    pub q_w0: u64,
    pub q_t0: u64,

    pub v6: bool,
}

impl RtieHomePlan {

    pub fn new(n_w: usize, n_t: usize) -> Result<Self, &'static str> {
        if n_w == 0 || n_t == 0 {
            return Err(NAME_RTIE_HOME_MISSING);
        }
        let w_cnt = rtie_side_scalars(n_w);
        let total = w_cnt.saturating_add(rtie_side_scalars(n_t));
        if total > RTIE_SCALAR_COUNT {
            return Err(NAME_RTIE_HOME_BAND);
        }
        let owner = crate::skel::mask_slot::OEND_C1B_OWNERS
            .iter()
            .find(|o| o.name == "rtie")
            .ok_or(NAME_RTIE_HOME_BAND)?;
        if owner.q_first != Q_RTIE_FIRST || owner.q_last != Q_RTIE_LAST {
            return Err(NAME_RTIE_HOME_BAND);
        }
        Ok(Self { n_w, n_t, q_w0: owner.q_first, q_t0: owner.q_first + w_cnt as u64, v6: false })
    }

    /// Plan for `(n_w, n_t)` at statement byte `stmt`: the `0xF6` band (`q = 1553..=1720`, at most
    /// 168 scalars) at exact `0xF6` (`is_v6_exact`), [`Self::new`] at every other byte (including
    /// `0xF7`, whose 2-limb RTIE instances `(18, 17)` = `152` and `(18, 16)` = `148` both fit in
    /// `<= 160` and index `OE-X2V7` via `q - q_w0`).
    pub fn new_at(stmt: u8, n_w: usize, n_t: usize) -> Result<Self, &'static str> {
        if !zkml_verifier::fasr_next::is_v6_exact(stmt) {
            return Self::new(n_w, n_t);
        }
        if n_w == 0 || n_t == 0 {
            return Err(NAME_RTIE_HOME_MISSING);
        }
        let w_cnt = rtie_side_scalars(n_w);
        let total = w_cnt.saturating_add(rtie_side_scalars(n_t));
        if total > RTIE_SCALAR_COUNT_V6 {
            return Err(NAME_RTIE_HOME_BAND);
        }
        Ok(Self { n_w, n_t, q_w0: Q_RTIE_FIRST_V6, q_t0: Q_RTIE_FIRST_V6 + w_cnt as u64, v6: true })
    }

    /// Inclusive `(first, last)` scalar-group band of this plan.
    pub const fn band(&self) -> (u64, u64) {
        if self.v6 { (Q_RTIE_FIRST_V6, Q_RTIE_LAST_V6) } else { (Q_RTIE_FIRST, Q_RTIE_LAST) }
    }

    /// Check `q` lies inside this plan's band.
    pub fn check_band(&self, q: u64) -> Result<(), &'static str> {
        let (lo, hi) = self.band();
        if !(lo..=hi).contains(&q) {
            return Err(NAME_RTIE_HOME_BAND);
        }
        Ok(())
    }

    /// Oracle-6 cell (relative to the MSC slot) of scalar group `q`, sub-cell `t`, in this plan's band.
    pub fn oend_cell_for(&self, q: u64, t: u64) -> Result<u64, &'static str> {
        self.check_band(q)?;
        if self.v6 {
            return crate::skel::mask_slot::oend_v6_rtie_rel_cell(0xF6, q, t).map_err(|_| NAME_RTIE_HOME_BAND);
        }
        Self::oend_cell(q, t)
    }

    /// Total scalars used by this plan (`<= 160`, exact `160` at production `(18, 19)`).
    pub const fn total(&self) -> usize {
        rtie_total_scalars(self.n_w, self.n_t)
    }

    /// Scalar group `q` of ragged level `lv` (`0` = A, `1` = B), slot `h` (`0..3`), on side `is_tab`.
    pub fn q_ragged(&self, is_tab: bool, lv: usize, h: usize) -> Result<u64, &'static str> {
        if lv >= 2 || h >= 3 {
            return Err(NAME_RTIE_HOME_BAND);
        }
        let base = if is_tab { self.q_t0 } else { self.q_w0 };
        let q = base + (3 * lv + h) as u64;
        self.check_band(q)?;
        Ok(q)
    }

    /// Scalar group `q` of deep level `level_idx` (`0..depth`), child `h` (`0..4`: `p0, q0, p1, q1`).
    pub fn q_deep(&self, is_tab: bool, level_idx: usize, h: usize) -> Result<u64, &'static str> {
        let depth = if is_tab { self.n_t } else { self.n_w };
        if level_idx >= depth || h >= 4 {
            return Err(NAME_RTIE_HOME_BAND);
        }
        let base = if is_tab { self.q_t0 } else { self.q_w0 };
        let q = base + 6 + (4 * level_idx + h) as u64;
        self.check_band(q)?;
        Ok(q)
    }

    /// Check `q` lies strictly inside `1223..=1382`.
    pub fn check_in_band(q: u64) -> Result<(), &'static str> {
        if !(Q_RTIE_FIRST..=Q_RTIE_LAST).contains(&q) {
            return Err(NAME_RTIE_HOME_BAND);
        }
        Ok(())
    }

    /// Oracle-6 cell address of scalar group `q`, sub-cell `t` (`0..=3`) in the widened O_end region.
    pub fn oend_cell(q: u64, t: u64) -> Result<u64, &'static str> {
        Self::check_in_band(q)?;
        crate::skel::mask_slot::oend_scal_cell(crate::skel::mask_slot::OEND_SCAL_CELLS_C1B, q, t)
            .map_err(|_| NAME_RTIE_HOME_BAND)
    }

    /// Validate a provided home-cell slice of `(q, [c0, c1, c2, c3])` pairs:
    /// exact count, all `q` in `1223..=1382`, zero duplicates, every expected `q` present,
    /// and every cell 3 equal to 0.
    pub fn validate_homes(&self, homes: &[(u64, [u64; 4])]) -> Result<(), &'static str> {
        let want = self.total();
        if homes.len() != want {
            return Err(NAME_RTIE_HOME_MISSING);
        }
        let mut seen = vec![false; want];
        for &(q, cells) in homes {
            self.check_band(q)?;
            if cells[3] != 0 {
                return Err(NAME_RTIE_HOME_CELL3);
            }
            let rel = (q - self.q_w0) as usize;
            if rel >= want {
                return Err(NAME_RTIE_HOME_BAND);
            }
            if std::mem::replace(&mut seen[rel], true) {
                return Err(NAME_RTIE_HOME_DUP);
            }
        }
        if !seen.iter().all(|&b| b) {
            return Err(NAME_RTIE_HOME_MISSING);
        }
        Ok(())
    }
}

/// D14 4-cell scalar group MLE point `[z1, z2]` and tail `(1 + X)(1 + X^2)` in `GF(p^3)`.
/// Evaluates `[c0, c1, c2, 0]` to `c0 + c1*X + c2*X^2`. Refuses degree < 3.
pub fn rtie_group_point_and_tail<C: ChallengeField>() -> Result<([C; 2], C), &'static str> {
    if C::DEGREE < 3 {
        return Err(NAME_RTIE_COIN_FIELD);
    }
    let one = C::one();
    let x = C::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or(NAME_RTIE_HOME_EVAL)?;
    let z2 = x2 * (one + x2).inverse().ok_or(NAME_RTIE_HOME_EVAL)?;
    let tail = (one + x) * (one + x2);
    Ok(([z1, z2], tail))
}
