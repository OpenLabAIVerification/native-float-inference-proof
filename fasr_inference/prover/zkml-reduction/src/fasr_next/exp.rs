//! LogUp* wide-exp, verifier side (spec v1.2.1 1.8, 2.6).
//!
//! Per head the dense exp claim `(r_e, v)` is split over the causal blocks
//! (`sum_b v_b = v`); each block runs one degree-4 DS (E2-E4) over its
//! committed `lo, hi, att` and the LS values `A = TabExp o lo`,
//! `Bz = Z0 o hi`, and emits the score claim `v5` (E5, spec v1.2.4 9.7 R-g).
//! The epilogue batches the `smax` claims (X0) and runs LogUp* in the
//! pre-combined form: `beta` first, then the roots of `Y_lo` and `Y_hi`
//! (X2-X3). The weight point of
//! every `lo` and `hi` tree is the block's own DS end point `rho_b`, drawn
//! after the block stack root (O-11).
//!
//! Block-local variables: the column bits first, then the row bits, so
//! element `x = r 2^nc + c`. The full matrix point is `(col bits, row bits)`.

use super::cast_exact::{
    CastClaim, CommitId, LayerStmt, NMIN, Pcs, ceil_log2, hides, open_y, zero_ext,
};
use super::field::{B, ChallengeField, canon, eq_eval};
use super::fs::{CTX_PUBLIC_TABLE, FsChain, absorb_ext, challenges, ext_bytes};
use super::site::{Site, UnitKind, check, dropped, reject};
use super::sumcheck::verify_rounds;
use super::tags::*;
use crate::matmul::EvalClaim;

/// D29 r2 (Lane Z3C-1 step 2): the padded exp split at the DEV byte 0xF6.
#[path = "exp_d29.rs"]
pub mod d29;

/// Block DS degree: `eq * (1 - mm) * A * Bz`.
pub const EXP_DEGREE: usize = 4;
/// Block DS atoms: `lo, hi, att, A, Bz`; `smax_b~` follows in the frame.
pub const N_EXP_ATOMS: usize = 5;
/// Block stack slots `lo, hi, att, 0`.
pub const N_EXP_SLOTS: usize = 4;
/// `exp/batch` squeezes: `beta_a, beta_d, beta_att, nu_1, nu_2, nu_3`.
pub const N_EXP_BATCH: usize = 6;
/// Largest `D` bound the statement may name (`dmb = 32`).
pub const MAX_D_CAP: u64 = 1 << 32;
/// `CAUSAL_MASK_MAGNITUDE_LOG2`: E5 subtracts `2^26 mm~`.
pub const MASK_LOG2: u32 = 26;

/// The causal cover: `(nr, nc, row_lo)` per block. Block 0 is the square
/// `2^base`; block `k` holds rows `[2^(base+k-1), 2^(base+k))` and the
/// columns `[0, 2^(base+k))`.
pub fn cover(log_s: usize, depth: usize) -> Vec<(usize, usize, usize)> {
    let d = depth.min(log_s.saturating_sub(1));
    let base = log_s - d;
    let mut out = vec![(base, base, 0usize)];
    for k in 1..=d {
        let nr = base + k - 1;
        out.push((nr, nr + 1, 1usize << nr));
    }
    out
}

/// One layer's exp statement. `d[h][b][r]` is `D_b[r]` of head `h`.
#[derive(Clone, Debug)]
pub struct ExpLayer {
    pub log_s: usize,
    pub depth: usize,
    /// Live bits of `lo` (index into `TabExp`).
    pub lb: u32,
    /// Bits of `hi` (index into `Z0`).
    pub hb: u32,
    /// `OFF = 2^span`; `u = lo + 2^LB hi` spans `[0, 2^(span + 1))`.
    pub span: u32,
    /// `frac_bits` of the exp config: E5 scales by `2^-frac`.
    pub frac: u32,
    /// The public `denominator_ceiling`.
    pub max_d: u64,
    /// `TabExp`, `2^LB` base elements (public config; 1 copy shared by layers).
    pub tab: std::sync::Arc<[B]>,
    pub d: Vec<Vec<Vec<u64>>>,
}

impl ExpLayer {
    pub fn heads(&self) -> usize {
        self.d.len()
    }
    pub fn blocks(&self) -> Vec<(usize, usize, usize)> {
        cover(self.log_s, self.depth)
    }
    /// Block variables `nr + nc`.
    pub fn n_b(&self, b: usize) -> usize {
        let (nr, nc, _) = self.blocks()[b];
        nr + nc
    }
    /// Total blocks `NB` of the layer, heads times blocks per head.
    pub fn nb(&self) -> usize {
        self.heads() * self.blocks().len()
    }

    pub fn n_smax(&self) -> usize {
        self.log_s + ceil_log2(self.heads())
    }
    /// `D` of head `h` in row order (the blocks partition the rows).
    pub fn d_rows(&self, h: usize) -> Vec<u64> {
        self.d[h].iter().flatten().copied().collect()
    }
    /// Statement screen before any challenge (clear `D_b` arm).
    pub fn screen(&self) -> Option<()> {
        self.screen_at(zkml_verifier::fasr_next::STMT_V3, self.heads())
    }

    /// Statement screen keyed on statement byte `sv`: at exact `0xF6` (`is_v6zk`) requires empty
    /// clear `d` (0 clear `D_b` in the statement), `heads > 0`, and `1 <= max_d <= 2^32`.
    pub fn screen_at(&self, sv: u8, heads: usize) -> Option<()> {
        let v6 = zkml_verifier::fasr_next::is_v6zk(sv);
        let ok_bits = self.lb >= 1
            && self.lb <= 25
            && self.hb >= 1
            && self.span + 1 == self.lb + self.hb
            && self.span <= 62
            && self.frac <= 62;
        if !ok_bits || self.log_s < 1 || heads == 0 || self.log_s > 30 {
            return reject(Site::Statement);
        }
        if self.tab.len() != 1usize << self.lb {
            return reject(Site::Statement);
        }
        let blocks = self.blocks();
        for (nr, nc, row_lo) in &blocks {
            // The smax sub-cube read needs row_lo aligned to 2^nr.
            if row_lo % (1usize << nr) != 0 || (1usize << nc) != row_lo + (1usize << nr) {
                return reject(Site::Statement);
            }
        }
        if v6 {
            if !self.d.is_empty() {
                return reject(Site::Statement);
            }
            if self.max_d == 0 || self.max_d > MAX_D_CAP {
                return reject(Site::ReqDenom);
            }
            return Some(());
        }
        for dh in &self.d {
            if dh.len() != blocks.len() || dh.iter().zip(&blocks).any(|(r, b)| r.len() != 1 << b.0)
            {
                return reject(Site::Statement);
            }
        }
        let bad = |d: u64| d == 0 || d > self.max_d;
        if self.max_d > MAX_D_CAP || self.d.iter().flatten().flatten().any(|&d| bad(d)) {
            return reject(Site::ReqDenom);
        }
        Some(())
    }
}

/// The `TabExp` digest of `PD` row 10: `u8 0x01 || u32 LB || TabExp`, each
/// entry a canonical u64 LE, under the public-table context.
pub fn tab_exp_digest(lb: u32, tab: &[B]) -> [u8; 32] {
    let mut b = Vec::with_capacity(5 + 8 * tab.len());
    b.push(0x01);
    b.extend_from_slice(&lb.to_le_bytes());
    for &t in tab {
        b.extend_from_slice(&canon(t).to_le_bytes());
    }
    blake3::derive_key(CTX_PUBLIC_TABLE, &b)
}

/// `(sub_b, w_b)`: the block-local point of a full-matrix point and the
/// public weight `eq(fixed bits, pt)` of the block.
pub fn block_subpoint<C: ChallengeField>(
    log_s: usize,
    blk: (usize, usize, usize),
    pt: &[C],
) -> Option<(Vec<C>, C)> {
    let (nr, nc, row_lo) = blk;
    if pt.len() != 2 * log_s {
        return None;
    }
    let one = C::one();
    let mut sub = pt[..nc].to_vec();
    sub.extend_from_slice(&pt[log_s..log_s + nr]);
    let mut w = one;
    for &x in &pt[nc..log_s] {
        w *= one - x;
    }
    for (k, &x) in pt[log_s + nr..].iter().enumerate() {
        w *= if (row_lo >> (nr + k)) & 1 == 1 {
            x
        } else {
            one - x
        };
    }
    Some((sub, w))
}

/// MLE at `pt` of the block mask `mm(r, c) = [c > row_lo + r]`, by the
/// first differing bit from the top.
pub fn mask_mle<C: ChallengeField>(blk: (usize, usize, usize), pt: &[C]) -> C {
    let (nr, nc, row_lo) = blk;
    let one = C::one();
    let (mut prefix, mut acc) = (one, C::zero());
    for k in (0..nc).rev() {
        let y = pt[k];
        let x = if k < nr {
            pt[nc + k]
        } else if (row_lo >> k) & 1 == 1 {
            one
        } else {
            C::zero()
        };
        acc += prefix * (one - x) * y;
        prefix *= x * y + (one - x) * (one - y);
    }
    acc
}

/// `sum_r eq(theta, r) D[r]`.
fn d_mle<C: ChallengeField>(theta: &[C], d: &[u64]) -> Option<C> {
    let t: Vec<B> = d.iter().map(|&v| B::from(v)).collect();
    super::field::table_mle(&t, theta)
}

/// The `smax` point of block `b` of head `h` at the block point `rho`.
pub fn smax_point<C: ChallengeField>(ex: &ExpLayer, h: usize, b: usize, rho: &[C]) -> Vec<C> {
    let (nr, nc, row_lo) = ex.blocks()[b];
    let bit = |v: usize, k: usize| {
        if (v >> k) & 1 == 1 {
            C::one()
        } else {
            C::zero()
        }
    };
    let mut pt = rho[nc..nc + nr].to_vec();
    pt.extend((nr..ex.log_s).map(|k| bit(row_lo, k)));
    pt.extend((0..ceil_log2(ex.heads())).map(|k| bit(h, k)));
    pt
}

/// One block's DS and finals `lo, hi, att, A, Bz, smax_b~`.
#[derive(Clone, Debug)]
pub struct ExpBlockProof<C> {
    pub rounds: Vec<Vec<C>>,
    pub finals: Vec<C>,
}

/// One head: the split `v_b` and its blocks.
#[derive(Clone, Debug)]
pub struct ExpHeadProof<C> {
    pub split: Vec<C>,
    pub blocks: Vec<ExpBlockProof<C>>,
}

/// The exp part of the epilogue.
#[derive(Clone, Debug)]
pub struct ExpEpiProof<C> {
    /// X0: the `smax` batch DS and its final `smax~(rho_s)`.
    pub x0_rounds: Vec<Vec<C>>,
    pub x0_final: C,
    /// X3: roots of `Y_lo`, then `Y_hi`.
    pub y_lo_root: [u8; 32],
    pub y_hi_root: [u8; 32],
    /// X6: the `k` slot values of `Y_lo` at `zeta(LB)`, `Y_hi` at `zeta(HB)`.
    pub y_lo_zeta: Vec<C>,
    pub y_hi_zeta: Vec<C>,
    /// X7: the `TabExp` DS, its final `Y_lo~(rho_T)` and its slot values.
    pub tab_rounds: Vec<Vec<C>>,
    pub tab_final: C,
    pub y_lo_rho: Vec<C>,
    /// X7: the slot values of `Y_hi` at the zero point.
    pub y_hi_zero: Vec<C>,
}

#[derive(Clone, Debug)]
pub struct ExpProof<C> {
    pub heads: Vec<ExpHeadProof<C>>,
    pub epi: ExpEpiProof<C>,
}

/// What a block leaves for the epilogue.
#[derive(Clone, Debug)]
pub struct BlockOut<C> {
    pub rho: Vec<C>,
    pub lo: C,
    pub hi: C,
    pub a: C,
    pub bz: C,
    pub smax: C,
}

/// The caller's binder of one block's E5 claim, run on the chain right
/// after E5 (spec 9.7 R-f (1): that block's scores matmul).
pub type BlockHook<'a, C> = &'a mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain) -> Option<()>;

/// E1-E6 of head `h`; returns the block outputs and the score claims.
pub fn verify_exp_head<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    policy: u8,
    h: usize,
    cl: &CastClaim<C>,
    hp: &ExpHeadProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<(Vec<BlockOut<C>>, Vec<EvalClaim<C>>)> {
    verify_exp_head_hooked(ex, policy, h, cl, hp, ch, pcs, &mut |_, _, _| Some(()))
}

/// [`verify_exp_head`] with the block binder `after` in place.
#[allow(clippy::too_many_arguments)]
pub fn verify_exp_head_hooked<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    policy: u8,
    h: usize,
    cl: &CastClaim<C>,
    hp: &ExpHeadProof<C>,
    ch: &mut F,
    pcs: &mut P,
    after: BlockHook<'_, C>,
) -> Option<(Vec<BlockOut<C>>, Vec<EvalClaim<C>>)> {
    let blocks = ex.blocks();
    if hp.split.len() != blocks.len() || hp.blocks.len() != blocks.len() {
        return reject(Site::ProofShape);
    }
    // D29 r2 (CC-15): at exact 0xF6 the split is the padded form (by the byte, never a wire tag):
    // Precondition PD and the split sum run here, and the clear-list gate is not asked of it.
    // Every other byte keeps the clear branch below unchanged.
    let stmt = crate::resident::reduce::masked_port::statement_byte();
    if d29::padded_at(stmt) {
        if d29::head_gate(ex, cl.y, &hp.split).is_err() {
            return reject(Site::ExpSplit);
        }
    } else if !crate::resident::reduce::masked_port::c1b_check(crate::resident::reduce::masked_port::ClearPart::ExpSplit, "exp split") {
        // Z2-A1 (C1b, part 10): the clear exp split passes at 0xF5 only while on CLEAR_AT_C1B.
        return reject(Site::Statement);
    }
    // E1: the claim, the split, and the split sum.
    if !dropped(UnitKind::Exp, h) {
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(EXP_CLAIM, &cb);
        absorb_ext(ch, EXP_SPLIT, &hp.split);
    }
    let total = hp.split.iter().fold(C::zero(), |a, &v| a + v);
    check(Site::ExpSplit, total == cl.y)?;
    let two_lb = C::from(1u64 << ex.lb);
    let off = super::requant::pow2::<C>(ex.span as i64);
    let inv2f = super::requant::pow2::<C>(-(ex.frac as i64));
    let m26 = super::requant::pow2::<C>(MASK_LOG2 as i64);
    let mut outs = Vec::with_capacity(blocks.len());
    let mut scores = Vec::with_capacity(blocks.len());
    for (b, (&blk, bp)) in blocks.iter().zip(&hp.blocks).enumerate() {
        let (nr, nc, _) = blk;
        let n = nr + nc;
        // E2: theta_b, tau_b, then the 6 batch coefficients.
        let theta: Vec<C> = challenges(ch, SC_ROW_POINT, nr);
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, N_EXP_BATCH);
        let (ba, bd, batt, n1, n2, n3) = (bt[0], bt[1], bt[2], bt[3], bt[4], bt[5]);

        if d29::padded_at(stmt) && (!bp.rounds.is_empty() || ex.d.is_empty()) {
            return reject(Site::Statement);
        }
        let Some(d_hb) = ex.d.get(h).and_then(|row| row.get(b)) else {
            return reject(Site::ProofShape);
        };
        // E3: the claim from the split part, D_b and the att row sums.
        let claim = ba * hp.split[b] + bd * d_mle(&theta, d_hb)? + batt;
        let (rho, fin) = verify_rounds(claim, n, EXP_DEGREE, &bp.rounds, ch)?;
        if bp.finals.len() != N_EXP_ATOMS + 1 {
            return reject(Site::ProofShape);
        }
        // E4: the finals in one frame, smax_b~ last.
        absorb_ext(ch, SC_FINALS, &bp.finals);
        let f = &bp.finals;
        let (lo, hi, att, a, bz, sm) = (f[0], f[1], f[2], f[3], f[4], f[5]);
        let (sub, w) = block_subpoint(ex.log_s, blk, &cl.r_out)?;
        let wb = w * eq_eval(&sub, &rho)?;
        let eqr = eq_eval(&theta, &rho[nc..])?;
        let mm = mask_mle(blk, &rho);
        let one = C::one();
        let want = (ba * wb + bd * eqr) * (one - mm) * a * bz
            + batt * eqr * att
            + eq_eval(&tau, &rho)?
                * (n1 * att * (lo + two_lb * hi) + n2 * att * mm + n3 * (att * att - att));
        check(Site::ExpFinal, want == fin)?;
        let vals = [lo, hi, att, C::zero()];
        let id = CommitId::ExpBlock(h, b);
        open_all(id, policy, &rho, &vals, ch, pcs, Site::ExpOpen)?;
        // E5: v5, the masked scaled block MLE; E6 is the BlockOut below.
        let bracket = sm - lo - two_lb * hi + off * mm;
        let score = EvalClaim {
            point: rho.clone(),
            value: bracket * inv2f - m26 * mm,
        };
        after(b, &score, ch)?;
        scores.push(score);
        outs.push(BlockOut {
            rho,
            lo,
            hi,
            a,
            bz,
            smax: sm,
        });
    }
    Some((outs, scores))
}

/// `sum_j eq(s, j) v_j` over `2^s.len()` slots (missing slots are 0).
pub fn slot_combine<C: ChallengeField>(s: &[C], v: &[C]) -> C {
    let mut acc = C::zero();
    for (j, &vj) in v.iter().enumerate() {
        let mut e = C::one();
        for (b, &sb) in s.iter().enumerate() {
            e *= if (j >> b) & 1 == 1 { sb } else { C::one() - sb };
        }
        acc += e * vj;
    }
    acc
}

/// Open every slot of a stack at `rho` (`a = sigma`).
pub fn open_all<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    policy: u8,
    rho: &[C],
    vals: &[C],
    ch: &mut F,
    pcs: &mut P,
    site: Site,
) -> Option<()> {
    let sigma = ceil_log2(vals.len());
    let s: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma);
    let value = slot_combine(&s, vals);
    let mut pt = rho.to_vec();
    pt.extend_from_slice(&s);
    pt.extend(std::iter::repeat_n(C::zero(), zero_ext(rho.len() + sigma)));
    check(site, pcs.open(id, hides(id, policy), &pt, value))
}

/// X6 for one block stack at `zeta`: `J = {lo, hi}`, `a = 1`, `pre = 0`.
pub fn open_lo_hi<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    policy: u8,
    zeta: &[C],
    lo: C,
    hi: C,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    let s = C::challenge(ch, SC_SLOT_POINT);
    let value = (C::one() - s) * lo + s * hi;
    let mut pt = zeta.to_vec();
    pt.push(s);
    pt.push(C::zero());
    pt.extend(std::iter::repeat_n(C::zero(), zero_ext(zeta.len() + 2)));
    check(
        Site::ExpZetaOpen,
        pcs.open(id, hides(id, policy), &pt, value),
    )
}

/// X0: batch the `smax` claims of every block and open `smax` once.
pub fn verify_smax<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    policy: u8,
    outs: &[Vec<BlockOut<C>>],
    ep: &ExpEpiProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    let nb = ex.blocks().len();
    let alpha: Vec<C> = challenges(ch, SC_CLAIM_BATCH, ex.nb());
    let mut claim = C::zero();
    let mut pts = Vec::with_capacity(ex.nb());
    for (h, ho) in outs.iter().enumerate() {
        for (b, bo) in ho.iter().enumerate() {
            claim += alpha[h * nb + b] * bo.smax;
            pts.push(smax_point(ex, h, b, &bo.rho));
        }
    }
    let n = ex.n_smax();
    let (rho, fin) = verify_rounds(claim, n, 2, &ep.x0_rounds, ch)?;
    absorb_ext(ch, SC_FINALS, &[ep.x0_final]);
    let mut g = C::zero();
    for (a, p) in alpha.iter().zip(&pts) {
        g += *a * eq_eval(p, &rho)?;
    }
    check(Site::SmaxFinal, fin == ep.x0_final * g)?;
    let mut pt = rho;
    pt.extend(std::iter::repeat_n(C::zero(), NMIN.saturating_sub(n)));
    let id = CommitId::Smax;
    check(
        Site::SmaxOpen,
        pcs.open(id, hides(id, policy), &pt, ep.x0_final),
    )
}

/// Exact `0xF6`: the wire carries the clear X0 `smax` batch (`x0_rounds`, `x0_final`).
pub const NAME_X0_CLEAR_V6: &str = "0xF6 exp epilogue carries the clear X0 smax batch";
/// Exact `0xF6`: the wire carries a clear E3 head proof or a clear exp epilogue field.
pub const NAME_EXP_CLEAR_V6: &str = "0xF6 exp proof carries a clear E3 head or a clear epilogue field";
/// Exact `0xF6`: no exp head, or the `Smax` slot size is not `log_s + ceil_log2(heads)`.
pub const NAME_SMAX_SHAPE_V6: &str = "0xF6 Smax slot size differs from log_s + ceil_log2(heads)";

/// Exact `0xF6`: the layer asks a clear `Smax` or `ExpBlock` opening (X3).
pub const NAME_EXP_OPEN_V6: &str = "0xF6 layer asks a clear Smax or ExpBlock opening";

/// Exact `0xF6` X3: no opening of the layer reads the clear `Smax` or `ExpBlock` columns.
pub fn v6_no_clear_exp_opens<C>(opens: &[(CommitId, Vec<C>, C)]) -> Result<(), &'static str> {
    match opens.iter().any(|o| matches!(o.0, CommitId::Smax | CommitId::ExpBlock(..))) {
        true => Err(NAME_EXP_OPEN_V6),
        false => Ok(()),
    }
}

/// Exact `0xF6` wire screen of the exp proof, before any challenge: no clear X0 batch, no clear
/// E3 head proof, no clear epilogue field (only the X3 root stays), and the `Smax` column the
/// atom closings `L1_5` read has `log_s + ceil_log2(heads)` variables.
pub fn v6_exp_wire_screen<C: ChallengeField>(
    ex: &ExpLayer,
    heads: usize,
    smax_log_size: Option<u32>,
    ep: &ExpProof<C>,
) -> Result<(), &'static str> {
    let e = &ep.epi;
    if !e.x0_rounds.is_empty() || !e.x0_final.is_zero() {
        return Err(NAME_X0_CLEAR_V6);
    }
    if !ep.heads.is_empty()
        || !e.y_lo_zeta.is_empty()
        || !e.y_hi_zeta.is_empty()
        || !e.tab_rounds.is_empty()
        || !e.tab_final.is_zero()
        || !e.y_lo_rho.is_empty()
        || !e.y_hi_zero.is_empty()
    {
        return Err(NAME_EXP_CLEAR_V6);
    }
    if heads == 0 || smax_log_size != Some((ex.log_s + ceil_log2(heads)) as u32) {
        return Err(NAME_SMAX_SHAPE_V6);
    }
    Ok(())
}

/// `Y~ = sum_c X^c v_c` of one `E` vector's `k` slot values.
pub fn combine_one<C: ChallengeField>(v: &[C]) -> Option<C> {
    if v.len() != C::DEGREE {
        return reject(Site::ProofShape);
    }
    Some(
        v.iter()
            .enumerate()
            .fold(C::zero(), |a, (i, &x)| a + C::basis(i) * x),
    )
}

/// X7: `<TabExp, Y_lo> = sum_b beta_lo_b A_b` over `LB` variables.
pub fn verify_tab_ip<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    st: &LayerStmt,
    claim: C,
    ep: &ExpEpiProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    let m = ex.lb as usize;
    let (rho, fin) = verify_rounds(claim, m, 2, &ep.tab_rounds, ch)?;
    absorb_ext(ch, SC_FINALS, &[ep.tab_final]);
    let t = super::field::table_mle::<C>(&ex.tab, &rho)?;
    check(Site::ExpIpFinal, fin == t * ep.tab_final)?;
    absorb_ext(ch, SC_SLOT_VALS, &ep.y_lo_rho);
    check(
        Site::ExpIpSlotCombine,
        combine_one(&ep.y_lo_rho)? == ep.tab_final,
    )?;
    open_y(
        CommitId::YLo,
        st,
        &rho,
        &ep.y_lo_rho,
        ch,
        pcs,
        Site::ExpYOpen,
    )
}

/// X7 end: `<Z0, Y_hi> = Y_hi[0] = sum_b beta_hi_b Bz_b`, by an opening at
/// the all-zero point.
pub fn verify_hi_zero<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    st: &LayerStmt,
    want: C,
    ep: &ExpEpiProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    absorb_ext(ch, SC_SLOT_VALS, &ep.y_hi_zero);
    check(Site::ExpHiZero, combine_one(&ep.y_hi_zero)? == want)?;
    let zero = vec![C::zero(); ex.hb as usize];
    open_y(
        CommitId::YHi,
        st,
        &zero,
        &ep.y_hi_zero,
        ch,
        pcs,
        Site::ExpYOpen,
    )
}

pub fn v_cap_d_bound(stmt: u8, d_max: u64) -> u64 {
    if d29::padded_at(stmt) {
        MAX_D_CAP
    } else {
        d_max
    }
}

/// Exact-0xF6 V-cap code (`requant::v_cap_code`): uses `2^32` at exact `0xF6` (sound: never
/// looser than the data cap for any `D in [1, 2^32]`) and `d_max` at every other byte.
pub fn v_cap_code_at(stmt: u8, d_max: u64, out_frac: u32, qb: u32) -> Option<u32> {
    super::requant::v_cap_code(v_cap_d_bound(stmt, d_max), out_frac, qb)
}

/// Deterministic public degree schedule for masked `0xF6` E3 rounds over `n` variables.
/// Early rounds (`0..n-5`) have plain degree 4 (unchanged `ak3_exp_fast.cu`); the last
/// `min(5, n)` raised atom rounds have degrees `[6, 6, 6, 5, 5]` (matching `ak3_msc.cu` `K-TAIL`
/// for atoms `[A, Bz, att, lo, hi]` so `k_msc_asm` zeroes every written slot).
pub fn e3_masked_round_degs(n: usize) -> Vec<usize> {
    let tail = n.min(5);
    let early = n - tail;
    let mut degs = vec![EXP_DEGREE; early];
    let raised = [6usize, 6, 6, 5, 5];
    degs.extend_from_slice(&raised[5 - tail..]);
    degs
}

/// One masked E3 block proof at exact `0xF6`: 0 clear `D_b`, 0 standalone `K_b`, masked rounds,
/// masked atom finals `[hat_lo, hat_hi, hat_att, hat_a, hat_bz, hat_sm]`, and masked Den pair
/// `[z_u, z_c]` bound through the verified DB claim list.
#[derive(Clone, Debug)]
pub struct ExpBlockMaskedProof<C> {
    pub mu_t: C,
    pub rounds: Vec<Vec<C>>,
    pub masked_finals: [C; 6],
    pub dclaim: [C; 2],
}

/// Live `0xF6` masked E3 head proof on the wire: ONLY public split parts and masked E3 blocks.
/// Zero clear `D_b`, zero `K_b`, zero prover-declared flags, and zero `a_wire` (the verifier
/// derives `r_out`, `a_wire`, and `kappa_av` from its own upstream `av_mm` claim and challenges).
#[derive(Clone, Debug)]
pub struct ExpHeadMaskedProof<C> {
    pub split: Vec<C>,
    pub blocks: Vec<ExpBlockMaskedProof<C>>,
}

/// Refusal name when the `W6` masked X4/X5 `O_l` slot band overlaps port/E3 or overflows `R-B`/`R-S`.
pub const NAME_EXP_LS_SLOT_OVERLAP: &str = "0xF6 masked X4/X5 O_l slot overlap or overflow";

/// Depth-grouped witness trees for one `0xF6` masked X4/X5 pair (`lo` or `hi`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsWitGroup {
    /// Leaf block depth `d_g = nr + nc`.
    pub leaf_depth: usize,
    /// Number of tree-index bits `k_g = ceil_log2(pairs.len())`.
    pub tree_bits: usize,
    /// Combined binary tree depth `D_g = leaf_depth + tree_bits`.
    pub total_depth: usize,
    /// `(head, block)` pairs in deterministic `(head, block)` order.
    pub pairs: Vec<(usize, usize)>,
}

/// Deterministic witness depth groups for `W6` masked X4/X5 (ascending `leaf_depth`).
pub fn exp_ls_wit_groups(ex: &ExpLayer, heads: usize) -> Vec<ExpLsWitGroup> {
    let blocks = ex.blocks();
    let mut depths: Vec<usize> = blocks.iter().enumerate().map(|(b, _)| ex.n_b(b)).collect();
    depths.sort_unstable();
    depths.dedup();
    let mut out = Vec::with_capacity(depths.len());
    for d in depths {
        let mut pairs = Vec::new();
        for h in 0..heads {
            for (b, _) in blocks.iter().enumerate() {
                if ex.n_b(b) == d {
                    pairs.push((h, b));
                }
            }
        }
        if !pairs.is_empty() {
            let tree_bits = ceil_log2(pairs.len());
            out.push(ExpLsWitGroup {
                leaf_depth: d,
                tree_bits,
                total_depth: d + tree_bits,
                pairs,
            });
        }
    }
    out
}

/// Deterministic `O_l` `R-B` frame and `R-S` scalar home allocation for one masked X4/X5 pair (`lo` or `hi`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsPairSlotPlan {
    pub hi: bool,
    pub tab_depth: usize,
    pub wit_groups: Vec<ExpLsWitGroup>,
    /// Shared additive blind `c` (`TieKind::SplitPad`, read twice: `L_blind_c_W` & `L_blind_c_T`).
    pub q_c: u32,
    /// Witness multiplicative blind `d_W` (`TieKind::Scalar`, read once: `L_blind_d_W`).
    pub q_dw: u32,
    /// Table multiplicative blind `d_T` (`TieKind::Scalar`, read once: `L_blind_d_T`).
    pub q_dt: u32,
    pub w_rag_a_rb: u64,
    pub w_rag_a_q: [u32; 3],
    pub w_rag_b_rb: u64,
    pub w_rag_b_q: [u32; 3],
    pub w_split_rb: Vec<u64>,
    pub w_split_q: Vec<[u32; 4]>,
    pub w_deep_rb: Vec<Vec<u64>>,
    pub w_deep_q: Vec<Vec<[u32; 4]>>,
    pub t_rag_a_rb: u64,
    pub t_rag_a_q: [u32; 3],
    pub t_rag_b_rb: u64,
    pub t_rag_b_q: [u32; 3],
    pub t_deep_rb: Vec<u64>,
    pub t_deep_q: Vec<[u32; 4]>,
}

/// Complete `O_l` slot plan for BOTH `W6` masked X4/X5 pairs (`lo` and `hi`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsSlotPlan {
    pub lo: ExpLsPairSlotPlan,
    pub hi: ExpLsPairSlotPlan,
    pub rb_start: u64,
    pub rb_end: u64,
    pub rs_start: u32,
    pub rs_end: u32,
}

impl ExpLsSlotPlan {
    /// Allocate strictly disjoint `R-B` frames (`[EXP_LS_RB_FRAME_BASE, EXP_LS_RB_FRAME_LIMIT)`)
    /// and `R-S` scalar groups (`[EXP_LS_RS_BASE, EXP_LS_RS_LIMIT)`) for `(ex, heads)`.
    pub fn build(ex: &ExpLayer, heads: usize) -> Option<Self> {
        let wit_groups = exp_ls_wit_groups(ex, heads);
        let lb = ex.lb as usize;
        let hb = ex.hb as usize;
        if wit_groups.is_empty() || lb == 0 || hb == 0 {
            return None;
        }
        let mut rb_cur = d29::EXP_LS_RB_FRAME_BASE;
        let mut rs_cur = d29::EXP_LS_RS_BASE;

        let alloc_rb = |cur: &mut u64, n: u64| -> Option<u64> {
            let start = *cur;
            let next = start.checked_add(n)?;
            if next > d29::EXP_LS_RB_FRAME_LIMIT {
                return None;
            }
            *cur = next;
            Some(start)
        };
        let alloc_rs = |cur: &mut u32| -> Option<u32> {
            let q = *cur;
            let next = q.checked_add(1)?;
            if next > d29::EXP_LS_RS_LIMIT {
                return None;
            }
            *cur = next;
            Some(q)
        };
        let alloc_rs3 = |cur: &mut u32| -> Option<[u32; 3]> {
            Some([alloc_rs(cur)?, alloc_rs(cur)?, alloc_rs(cur)?])
        };
        let alloc_rs4 = |cur: &mut u32| -> Option<[u32; 4]> {
            Some([alloc_rs(cur)?, alloc_rs(cur)?, alloc_rs(cur)?, alloc_rs(cur)?])
        };

        let mut make_pair = |hi: bool, tab_depth: usize| -> Option<ExpLsPairSlotPlan> {
            let q_c = alloc_rs(&mut rs_cur)?;
            let q_dw = alloc_rs(&mut rs_cur)?;
            let q_dt = alloc_rs(&mut rs_cur)?;

            let w_rag_a_rb = alloc_rb(&mut rb_cur, 1)?;
            let w_rag_a_q = alloc_rs3(&mut rs_cur)?;
            let w_rag_b_rb = alloc_rb(&mut rb_cur, 1)?;
            let w_rag_b_q = alloc_rs3(&mut rs_cur)?;

            let n_splits = wit_groups.len().saturating_sub(1);
            let mut w_split_rb = Vec::with_capacity(n_splits);
            let mut w_split_q = Vec::with_capacity(n_splits);
            for _ in 0..n_splits {
                w_split_rb.push(alloc_rb(&mut rb_cur, 1)?);
                w_split_q.push(alloc_rs4(&mut rs_cur)?);
            }

            let mut w_deep_rb = Vec::with_capacity(wit_groups.len());
            let mut w_deep_q = Vec::with_capacity(wit_groups.len());
            for g in &wit_groups {
                if g.total_depth == 0 {
                    return None;
                }
                let mut g_rb = Vec::with_capacity(g.total_depth);
                let mut g_q = Vec::with_capacity(g.total_depth);
                for idx in 0..g.total_depth {
                    g_rb.push(alloc_rb(&mut rb_cur, (idx + 1) as u64)?);
                    g_q.push(alloc_rs4(&mut rs_cur)?);
                }
                w_deep_rb.push(g_rb);
                w_deep_q.push(g_q);
            }

            let t_rag_a_rb = alloc_rb(&mut rb_cur, 1)?;
            let t_rag_a_q = alloc_rs3(&mut rs_cur)?;
            let t_rag_b_rb = alloc_rb(&mut rb_cur, 1)?;
            let t_rag_b_q = alloc_rs3(&mut rs_cur)?;
            let mut t_deep_rb = Vec::with_capacity(tab_depth);
            let mut t_deep_q = Vec::with_capacity(tab_depth);
            for idx in 0..tab_depth {
                t_deep_rb.push(alloc_rb(&mut rb_cur, (idx + 1) as u64)?);
                t_deep_q.push(alloc_rs4(&mut rs_cur)?);
            }

            Some(ExpLsPairSlotPlan {
                hi,
                tab_depth,
                wit_groups: wit_groups.clone(),
                q_c,
                q_dw,
                q_dt,
                w_rag_a_rb,
                w_rag_a_q,
                w_rag_b_rb,
                w_rag_b_q,
                w_split_rb,
                w_split_q,
                w_deep_rb,
                w_deep_q,
                t_rag_a_rb,
                t_rag_a_q,
                t_rag_b_rb,
                t_rag_b_q,
                t_deep_rb,
                t_deep_q,
            })
        };

        let lo = make_pair(false, lb)?;
        let hi = make_pair(true, hb)?;
        Some(Self {
            lo,
            hi,
            rb_start: d29::EXP_LS_RB_FRAME_BASE,
            rb_end: rb_cur,
            rs_start: d29::EXP_LS_RS_BASE,
            rs_end: rs_cur,
        })
    }

    /// Runtime disjointness check against caller-supplied port+FULL+X7 `R-B` end, E3 `R-B` start,
    /// and E3 atom `R-S` end (refuses any overlap or region overflow by [`NAME_EXP_LS_SLOT_OVERLAP`]).
    pub fn validate_disjoint(
        &self,
        port_rb_end: u64,
        e3_rb_start: u64,
        e3_rs_end: u32,
    ) -> Result<(), &'static str> {
        if port_rb_end > crate::skel::mask_slot::PORT_FULL_X7_RB_FRAME_CAP
            || port_rb_end > self.rb_start
            || self.rb_end > e3_rb_start
            || self.rb_end > d29::EXP_LS_RB_FRAME_LIMIT
            || e3_rs_end > self.rs_start
            || self.rs_end > d29::EXP_LS_RS_LIMIT
        {
            return Err(NAME_EXP_LS_SLOT_OVERLAP);
        }
        Ok(())
    }

    /// Extended runtime disjointness check that also caps E3 + X7 TabExp `R-B` end strictly at
    /// `E3_AND_TAB_RB_FRAME_LIMIT` (`N3_RG_RB_FRAME_FIRST = 12,117`) and verifies `e3_rs_end <= EXP_LS_RS_BASE`.
    pub fn validate_disjoint_full(
        &self,
        port_full_x7_rb_end: u64,
        e3_rb_start: u64,
        e3_tab_rb_end: u64,
        e3_rs_end: u32,
    ) -> Result<(), &'static str> {
        self.validate_disjoint(port_full_x7_rb_end, e3_rb_start, e3_rs_end)?;
        if e3_tab_rb_end < e3_rb_start || e3_tab_rb_end > d29::E3_AND_TAB_RB_FRAME_LIMIT {
            return Err(NAME_EXP_LS_SLOT_OVERLAP);
        }
        Ok(())
    }

    /// Total C2' `LinClaim`s emitted across both masked X4/X5 pairs (`lo` + `hi`).
    pub fn claim_count(&self) -> usize {
        let pair_cnt = |p: &ExpLsPairSlotPlan| -> usize {
            let g = p.wit_groups.len();
            let sum_d: usize = p.wit_groups.iter().map(|wg| wg.total_depth).sum();
            // W: ragA + blind_d + ragB + blind_c + (g-1) splits + sum_d deep + 2*g leaves
            // T: ragA + blind_d + ragB + blind_c + tab_depth deep + 2 leaves
            9 + 3 * g + sum_d + p.tab_depth
        };
        pair_cnt(&self.lo) + pair_cnt(&self.hi)
    }
}

/// Shared `q_c` (`SplitPad`, read twice per pair) `R-S` group indices for `W6` masked X4/X5.
pub fn exp_ls_shared_c_qs(ex: &ExpLayer, heads: usize) -> Option<[u64; 2]> {
    let plan = ExpLsSlotPlan::build(ex, heads)?;
    Some([plan.lo.q_c as u64, plan.hi.q_c as u64])
}

/// Exact number of C2' `LinClaim`s emitted by `W6` masked X4/X5 for `(ex, heads)`.
pub fn exp_ls_claim_count(ex: &ExpLayer, heads: usize) -> Option<usize> {
    Some(ExpLsSlotPlan::build(ex, heads)?.claim_count())
}

/// Masked ragged unblinding level (Ragged A unblinding `d`, or Ragged B unblinding `c`).
/// Carries ZERO clear roots or children on the wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsRaggedLevel<C> {
    pub mu_t: C,
    pub round: [C; 4],
    pub children: [C; 3],
}

/// Masked 1-variable binary split level peeling off one witness depth group from the remaining groups.
/// Carries ZERO clear intermediate group roots on the wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsSplitLevel<C> {
    pub mu_t: C,
    pub round: [C; 4],
    pub children: [C; 4],
}

/// Masked deep binary fraction-tree level (`j = idx + 1` rounds: `idx` degree-3 + 1 degree-4).
/// Carries ZERO clear intermediate children or leaves on the wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsDeepLevel<C> {
    pub mu_t: C,
    pub rounds_mid: Vec<[C; 3]>,
    pub round_last: [C; 4],
    pub children: [C; 4],
}

/// Masked witness-side fraction-tree proof for one X4/X5 pair (`lo` or `hi`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsWitMaskedProof<C> {
    pub unit_root: [C; 2],
    pub rag_a: ExpLsRaggedLevel<C>,
    pub rag_b: ExpLsRaggedLevel<C>,
    pub splits: Vec<ExpLsSplitLevel<C>>,
    pub groups: Vec<Vec<ExpLsDeepLevel<C>>>,
}

/// Masked table-side fraction-tree proof for one X4/X5 pair (`Y_lo` or `Y_hi`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsTabMaskedProof<C> {
    pub unit_root: [C; 2],
    pub rag_a: ExpLsRaggedLevel<C>,
    pub rag_b: ExpLsRaggedLevel<C>,
    pub deep: Vec<ExpLsDeepLevel<C>>,
}

/// Masked X4/X5 LogUp* pair proof (`W` vs `T`), binding `(P_W + c Q_W) d_W / (Q_W d_W)` to
/// `(P_T + c Q_T) d_T / (Q_T d_T)` with ZERO clear `lo`/`hi`/`Y_lo`/`Y_hi` roots or leaves on wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpLsPairMaskedProof<C> {
    pub wit: ExpLsWitMaskedProof<C>,
    pub tab: ExpLsTabMaskedProof<C>,
}

/// Live `0xF6` exp epilogue proof:
/// - `y_root`: committed salted C2' root of `ORACLE_EXP_Y = 3`, checked against C2' `cs` and
///   absorbed at X3 (`LS_ROOT`) BEFORE `LS_GAMMA` and BEFORE any masked X7 challenges.
/// - `ls_lo`, `ls_hi`: `W6` masked X4/X5 LogUp* fraction-tree pairs binding committed `YLo`/`YHi`
///   (oracle 3) to committed `ExpBlock.lo`/`hi` (oracle 1) with ZERO clear roots/rounds/leaves.
///   (`Option` exists solely for test-only guard-off controls; `put_v6_den_wire` and production
///   `verify_v6_exp_epilogue` strictly refuse `None`.)
/// - `tab_mu_t`, `tab_rounds`: masked X7 `TabExp` sum-check binding `a` to `<TabExp, YLo>`;
///   `bz` binds directly to `YHi[0]` with 0 extra wire bytes.
#[derive(Clone, Debug)]
pub struct ExpEpiV6Proof<C> {
    pub y_root: [u8; 32],
    pub ls_lo: Option<ExpLsPairMaskedProof<C>>,
    pub ls_hi: Option<ExpLsPairMaskedProof<C>>,
    pub tab_mu_t: C,
    pub tab_rounds: Vec<Vec<C>>,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static SKIP_EXP_EPI_LOGUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SKIP_EXP_EPI_X3_ROOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only guard-off handle disabling the `0xF6` X4/X5 exp epilogue LogUp* check.
#[cfg(any(test, feature = "test-support"))]
pub struct ExpEpiLogUpOff(bool);

#[cfg(any(test, feature = "test-support"))]
pub fn disable_exp_epi_logup_for_test() -> ExpEpiLogUpOff {
    ExpEpiLogUpOff(SKIP_EXP_EPI_LOGUP.with(|c| c.replace(true)))
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for ExpEpiLogUpOff {
    fn drop(&mut self) {
        SKIP_EXP_EPI_LOGUP.with(|c| c.set(self.0));
    }
}

/// Test-only guard-off handle disabling the `0xF6` X3 pre-challenge oracle-3 `y_root` check/absorb.
#[cfg(any(test, feature = "test-support"))]
pub struct ExpEpiX3RootOff(bool);

#[cfg(any(test, feature = "test-support"))]
pub fn disable_exp_epi_x3_root_for_test() -> ExpEpiX3RootOff {
    ExpEpiX3RootOff(SKIP_EXP_EPI_X3_ROOT.with(|c| c.replace(true)))
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for ExpEpiX3RootOff {
    fn drop(&mut self) {
        SKIP_EXP_EPI_X3_ROOT.with(|c| c.set(self.0));
    }
}

/// Whether the test-only X3 oracle-3 `y_root` guard is disabled on this thread.
#[inline]
pub fn exp_epi_x3_root_off() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        SKIP_EXP_EPI_X3_ROOT.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

#[inline]
fn exp_epi_logup_off() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        SKIP_EXP_EPI_LOGUP.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

fn eq_at_index<C: ChallengeField>(z: &[C], idx: usize) -> C {
    let mut acc = C::one();
    for (bit, &zi) in z.iter().enumerate() {
        acc *= if (idx >> bit) & 1 == 1 { zi } else { C::one() - zi };
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn verify_ls_ragged<C: ChallengeField, F: FsChain>(
    is_b: bool,
    z_in: C,
    p_in: C,
    q_in: C,
    prev_terms: &[(u32, C, bool)],
    rb_frame: u64,
    log_n: u32,
    lv: &ExpLsRaggedLevel<C>,
    ch: &mut F,
    out_claims: &mut Vec<crate::fasr_next::msc::LinClaim<C>>,
) -> Result<(C, C, [C; 3]), super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::{r_s_scalar_term, P106Refusal};
    use super::field::interp_at;
    use super::tags::{FT_CHILDREN, FT_STACK_LAM, MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};

    let lam = C::challenge(ch, FT_STACK_LAM);
    absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    let chat0 = eps * (p_in + lam * q_in) + lv.mu_t;
    absorb_ext(ch, SC_ROUND, &lv.round);
    let inv_z = z_in.inverse().ok_or(P106Refusal::ExpLsIdentity)?;
    let g1 = (chat0 - (C::one() - z_in) * lv.round[0]) * inv_z;
    let rho = C::challenge(ch, SC_CH);
    let kap = rho * (C::one() - rho);
    if kap.is_zero() {
        return Err(P106Refusal::ExpLsIdentity);
    }
    let v = interp_at(&[lv.round[0], g1, lv.round[1], lv.round[2], lv.round[3]], rho)
        .ok_or(P106Refusal::ExpLsIdentity)?;
    absorb_ext(ch, FT_CHILDREN, &lv.children);
    let [c0, c1, c2] = lv.children;
    let rel = if is_b { c0 + c2 * c1 + lam * c1 } else { (c0 + lam * c1) * c2 };
    let sigma = v - eps * rel;

    let mut terms = Vec::with_capacity(prev_terms.len() + 15);
    for &(pq, base_c, is_q) in prev_terms {
        let coef = eps * base_c * if is_q { lam } else { C::one() };
        terms.push(r_s_scalar_term(log_n, pq as u64, coef).ok_or(P106Refusal::Shape)?);
    }
    terms.extend(
        e3_round_mask_terms_oracle1(log_n, rb_frame, &[4], &[rho]).ok_or(P106Refusal::Shape)?,
    );
    out_claims.push(crate::fasr_next::msc::LinClaim { terms, value: sigma });
    Ok((rho, kap, lv.children))
}

#[allow(clippy::too_many_arguments)]
fn verify_ls_split<C: ChallengeField, F: FsChain>(
    z_in: C,
    p_in: C,
    q_in: C,
    prev_terms: &[(u32, C, bool)],
    rb_frame: u64,
    log_n: u32,
    lv: &ExpLsSplitLevel<C>,
    ch: &mut F,
    out_claims: &mut Vec<crate::fasr_next::msc::LinClaim<C>>,
) -> Result<(C, C, [C; 4]), super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::{r_s_scalar_term, P106Refusal};
    use super::field::interp_at;
    use super::tags::{FT_CHILDREN, FT_STACK_LAM, MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};

    let lam = C::challenge(ch, FT_STACK_LAM);
    absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    let chat0 = eps * (p_in + lam * q_in) + lv.mu_t;
    absorb_ext(ch, SC_ROUND, &lv.round);
    let inv_z = z_in.inverse().ok_or(P106Refusal::ExpLsIdentity)?;
    let g1 = (chat0 - (C::one() - z_in) * lv.round[0]) * inv_z;
    let r = C::challenge(ch, SC_CH);
    let kap = r * (C::one() - r);
    if kap.is_zero() {
        return Err(P106Refusal::ExpLsIdentity);
    }
    let v = interp_at(&[lv.round[0], g1, lv.round[1], lv.round[2], lv.round[3]], r)
        .ok_or(P106Refusal::ExpLsIdentity)?;
    absorb_ext(ch, FT_CHILDREN, &lv.children);
    let [a0, b0, a1, b1] = lv.children;
    let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
    let sigma = v - eps * rel;

    let mut terms = Vec::with_capacity(prev_terms.len() + 15);
    for &(pq, base_c, is_q) in prev_terms {
        let coef = eps * base_c * if is_q { lam } else { C::one() };
        terms.push(r_s_scalar_term(log_n, pq as u64, coef).ok_or(P106Refusal::Shape)?);
    }
    terms.extend(
        e3_round_mask_terms_oracle1(log_n, rb_frame, &[4], &[r]).ok_or(P106Refusal::Shape)?,
    );
    out_claims.push(crate::fasr_next::msc::LinClaim { terms, value: sigma });
    Ok((r, kap, lv.children))
}

#[allow(clippy::too_many_arguments)]
fn verify_ls_deep_subtree<C: ChallengeField, F: FsChain>(
    depth: usize,
    z_init: C,
    p_init: C,
    q_init: C,
    prev_init: Vec<(u32, C, bool)>,
    levels: &[ExpLsDeepLevel<C>],
    rb_starts: &[u64],
    qs: &[[u32; 4]],
    log_n: u32,
    ch: &mut F,
    out_claims: &mut Vec<crate::fasr_next::msc::LinClaim<C>>,
) -> Result<(Vec<C>, C, C, C, C, [u32; 4]), super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::{r_s_scalar_term, P106Refusal};
    use super::field::interp_at;
    use super::tags::{FT_CHILDREN, FT_LAYER, FT_STACK_LAM, MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};

    if depth == 0 || levels.len() != depth || rb_starts.len() != depth || qs.len() != depth {
        return Err(P106Refusal::ExpLsIdentity);
    }
    let mut z = vec![z_init];
    let mut p = p_init;
    let mut q = q_init;
    let mut prev_terms = prev_init;
    let mut xi_last = C::zero();
    let mut kap_last = C::zero();
    let mut q_last = [0u32; 4];

    for (idx, lv) in levels.iter().enumerate() {
        let j = idx + 1;
        if lv.rounds_mid.len() != idx {
            return Err(P106Refusal::ExpLsIdentity);
        }
        let lam = C::challenge(ch, FT_STACK_LAM);
        absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
        let eps = C::challenge(ch, MSC_EPS);
        let mut chat = eps * (p + lam * q) + lv.mu_t;
        let mut y = Vec::with_capacity(j);

        for (i, rp) in lv.rounds_mid.iter().enumerate() {
            absorb_ext(ch, SC_ROUND, rp);
            let zi = z[i];
            let inv_zi = zi.inverse().ok_or(P106Refusal::ExpLsIdentity)?;
            let g1 = (chat - (C::one() - zi) * rp[0]) * inv_zi;
            let r = C::challenge(ch, SC_CH);
            chat = interp_at(&[rp[0], g1, rp[1], rp[2]], r).ok_or(P106Refusal::ExpLsIdentity)?;
            y.push(r);
        }

        absorb_ext(ch, SC_ROUND, &lv.round_last);
        let z_last = z[j - 1];
        let inv_zl = z_last.inverse().ok_or(P106Refusal::ExpLsIdentity)?;
        let g1_last = (chat - (C::one() - z_last) * lv.round_last[0]) * inv_zl;
        let r_last = C::challenge(ch, SC_CH);
        let kap = r_last * (C::one() - r_last);
        if kap.is_zero() {
            return Err(P106Refusal::ExpLsIdentity);
        }
        let v = interp_at(
            &[lv.round_last[0], g1_last, lv.round_last[1], lv.round_last[2], lv.round_last[3]],
            r_last,
        )
        .ok_or(P106Refusal::ExpLsIdentity)?;
        y.push(r_last);

        absorb_ext(ch, FT_CHILDREN, &lv.children);
        let [a0, b0, a1, b1] = lv.children;
        let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
        let sigma = v - eps * rel;

        let mut degs = vec![3usize; j];
        degs[j - 1] = 4;
        let mut terms = Vec::with_capacity(prev_terms.len() + 12 * idx + 15);
        for &(pq, base_c, is_q) in &prev_terms {
            let coef = eps * base_c * if is_q { lam } else { C::one() };
            terms.push(r_s_scalar_term(log_n, pq as u64, coef).ok_or(P106Refusal::Shape)?);
        }
        terms.extend(
            e3_round_mask_terms_oracle1(log_n, rb_starts[idx], &degs, &y)
                .ok_or(P106Refusal::Shape)?,
        );
        out_claims.push(crate::fasr_next::msc::LinClaim { terms, value: sigma });

        let xi = C::challenge(ch, FT_LAYER);
        p = a0 + xi * (a1 - a0);
        q = b0 + xi * (b1 - b0);
        let mut zn = Vec::with_capacity(j + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;

        let [q0, q1, q2, q3] = qs[idx];
        prev_terms = vec![
            (q0, kap * (C::one() - xi), false),
            (q1, kap * (C::one() - xi), true),
            (q2, kap * xi, false),
            (q3, kap * xi, true),
        ];
        xi_last = xi;
        kap_last = kap;
        q_last = [q0, q1, q2, q3];
    }

    Ok((z, p, q, xi_last, kap_last, q_last))
}

/// Verify one `W6` masked X4/X5 LogUp* pair (`lo` or `hi`), enforcing `P_W/Q_W == P_T/Q_T` via
/// blinded unit roots `[(P + c Q) d, Q d]` and emitting ONLY masked C2' `LinClaim`s on real
/// committed oracles `1` (`ExpBlock` + `O_l` `R-B`/`R-S`) and `3` (`YLo`/`YHi`).
#[allow(clippy::too_many_arguments)]
fn verify_v6_exp_ls_pair<C: ChallengeField, F: FsChain>(
    plan: &ExpLsPairSlotPlan,
    nb: usize,
    map: &crate::skel::c2p_map::LayerMap,
    log_n: u32,
    gamma_ls: C,
    beta: &[C],
    epi_atoms: &[E3EpiAtom<C>],
    pair: &ExpLsPairMaskedProof<C>,
    ch: &mut F,
    out_claims: &mut Vec<crate::fasr_next::msc::LinClaim<C>>,
) -> Result<(), super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::{r_s_scalar_term, P106Refusal};
    use super::tags::{FT_ROOTS, FT_STACK};

    let wit = &pair.wit;
    let tab = &pair.tab;
    let g_cnt = plan.wit_groups.len();
    if g_cnt == 0
        || wit.splits.len() != g_cnt - 1
        || wit.groups.len() != g_cnt
        || tab.deep.len() != plan.tab_depth
    {
        return Err(P106Refusal::ExpLsIdentity);
    }

    // 1. Check non-zero blinded denominators and rational equality on blinded unit roots:
    //    U_W = [(P_W + c Q_W) d_W, Q_W d_W], U_T = [(P_T + c Q_T) d_T, Q_T d_T].
    if wit.unit_root[1].is_zero() || tab.unit_root[1].is_zero() {
        return Err(P106Refusal::ExpLsIdentity);
    }
    if wit.unit_root[0] * tab.unit_root[1] != tab.unit_root[0] * wit.unit_root[1] {
        return Err(P106Refusal::ExpLsIdentity);
    }

    // 2. Witness side W: unit_root -> rag_a -> rag_b -> (G - 1) splits -> G deep subtrees.
    absorb_ext(ch, FT_ROOTS, &wit.unit_root);
    let zeta0_w = C::challenge(ch, FT_STACK);
    let u_num_w = (C::one() - zeta0_w) * wit.unit_root[0];
    let u_den_w = (C::one() - zeta0_w) * wit.unit_root[1] + zeta0_w;
    let (rho_a_w, kap_a_w, ch_a_w) = verify_ls_ragged(
        false,
        zeta0_w,
        u_num_w,
        u_den_w,
        &[],
        plan.w_rag_a_rb,
        log_n,
        &wit.rag_a,
        ch,
        out_claims,
    )?;
    // L_blind_d_W: (1 - rho_a_w) [d_W] + kap_a_w [u_a2] = ch_a_w[2] - rho_a_w.
    out_claims.push(crate::fasr_next::msc::LinClaim {
        terms: vec![
            r_s_scalar_term(log_n, plan.q_dw as u64, C::one() - rho_a_w).ok_or(P106Refusal::Shape)?,
            r_s_scalar_term(log_n, plan.w_rag_a_q[2] as u64, kap_a_w).ok_or(P106Refusal::Shape)?,
        ],
        value: ch_a_w[2] - rho_a_w,
    });

    let rag_b_w_prev = [
        (plan.w_rag_a_q[0], kap_a_w, false),
        (plan.w_rag_a_q[1], kap_a_w, true),
    ];
    let (rho_b_w, kap_b_w, ch_b_w) = verify_ls_ragged(
        true,
        rho_a_w,
        ch_a_w[0],
        ch_a_w[1],
        &rag_b_w_prev,
        plan.w_rag_b_rb,
        log_n,
        &wit.rag_b,
        ch,
        out_claims,
    )?;

    out_claims.push(crate::fasr_next::msc::LinClaim {
        terms: vec![
            r_s_scalar_term(log_n, plan.q_c as u64, C::one() - rho_b_w).ok_or(P106Refusal::Shape)?,
            r_s_scalar_term(log_n, plan.w_rag_b_q[2] as u64, kap_b_w).ok_or(P106Refusal::Shape)?,
        ],
        value: ch_b_w[2],
    });

    let mut cur_z = rho_b_w;
    let mut cur_p = ch_b_w[0];
    let mut cur_q = ch_b_w[1];
    let mut cur_prev = vec![
        (plan.w_rag_b_q[0], kap_b_w, false),
        (plan.w_rag_b_q[1], kap_b_w, true),
    ];

    for (g, wg) in plan.wit_groups.iter().enumerate() {
        let (gz, gp, gq, gprev) = if g + 1 < g_cnt {
            let (r_s, kap_s, [a0, b0, a1, b1]) = verify_ls_split(
                cur_z,
                cur_p,
                cur_q,
                &cur_prev,
                plan.w_split_rb[g],
                log_n,
                &wit.splits[g],
                ch,
                out_claims,
            )?;
            let qs = plan.w_split_q[g];
            cur_z = r_s;
            cur_p = a1;
            cur_q = b1;
            cur_prev = vec![(qs[2], kap_s, false), (qs[3], kap_s, true)];
            (r_s, a0, b0, vec![(qs[0], kap_s, false), (qs[1], kap_s, true)])
        } else {
            (cur_z, cur_p, cur_q, std::mem::take(&mut cur_prev))
        };

        let (z_end, p_end, q_end, xi_last, kap_last, q_last) = verify_ls_deep_subtree(
            wg.total_depth,
            gz,
            gp,
            gq,
            gprev,
            &wit.groups[g],
            &plan.w_deep_rb[g],
            &plan.w_deep_q[g],
            log_n,
            ch,
            out_claims,
        )?;
        let zeta_leaf = &z_end[..wg.leaf_depth];
        let zeta_t = &z_end[wg.leaf_depth..wg.total_depth];
        let zeta_tree = z_end[wg.total_depth];
        let one_m_tree = C::one() - zeta_tree;

        // Public numerator P_leaf(z) = (1 - zeta_tree) * sum_t eq(zeta_t, t) * beta_j * eq(rho_j, zeta_leaf).
        let mut pub_p = C::zero();
        let mut w_active = C::zero();
        let mut den_terms = Vec::with_capacity(wg.pairs.len() + 2);
        for (t, &(head, block)) in wg.pairs.iter().enumerate() {
            let j = head * nb + block;
            let wt = eq_at_index(zeta_t, t);
            w_active += wt;
            // Fail-closed eq_eval (R3-P3-1): mismatched rho length refuses with Shape.
            let eqv = eq_eval(&epi_atoms[j].rho, zeta_leaf).ok_or(P106Refusal::Shape)?;
            pub_p += one_m_tree * wt * beta[j] * eqv;

            let col = map
                .main
                .find(CommitId::ExpBlock(head, block), plan.hi as usize)
                .ok_or(P106Refusal::Shape)?;
            if col.log_size as usize != wg.leaf_depth {
                return Err(P106Refusal::Shape);
            }
            den_terms.push(crate::fasr_next::msc::LinTerm {
                oracle: crate::den_stack::ORACLE_LAYER_MAIN_ID,
                offset: col.offset,
                log_size: col.log_size,
                point: zeta_leaf.to_vec(),
                coef: one_m_tree * wt,
            });
        }

        // L_num_g: kap_last*(1-xi)*[u0] + kap_last*xi*[u2] = p_end - pub_p.
        out_claims.push(crate::fasr_next::msc::LinClaim {
            terms: vec![
                r_s_scalar_term(log_n, q_last[0] as u64, kap_last * (C::one() - xi_last))
                    .ok_or(P106Refusal::Shape)?,
                r_s_scalar_term(log_n, q_last[2] as u64, kap_last * xi_last)
                    .ok_or(P106Refusal::Shape)?,
            ],
            value: p_end - pub_p,
        });

        // L_den_g: (1-zeta_tree)*sum eq(zeta_t, t)*[col_t(zeta_leaf)] - kap_last*((1-xi)[u1] + xi[u3])
        //          = public_q_const - q_end.
        let w_pad = C::one() - w_active;
        let pub_q_const = zeta_tree + one_m_tree * (w_pad + gamma_ls * w_active);
        den_terms.push(
            r_s_scalar_term(log_n, q_last[1] as u64, -kap_last * (C::one() - xi_last))
                .ok_or(P106Refusal::Shape)?,
        );
        den_terms.push(
            r_s_scalar_term(log_n, q_last[3] as u64, -kap_last * xi_last)
                .ok_or(P106Refusal::Shape)?,
        );
        out_claims.push(crate::fasr_next::msc::LinClaim {
            terms: den_terms,
            value: pub_q_const - q_end,
        });
    }

    // 3. Table side T: unit_root -> rag_a -> rag_b -> tab_depth deep levels -> L_T + L_TQ.
    absorb_ext(ch, FT_ROOTS, &tab.unit_root);
    let zeta0_t = C::challenge(ch, FT_STACK);
    let u_num_t = (C::one() - zeta0_t) * tab.unit_root[0];
    let u_den_t = (C::one() - zeta0_t) * tab.unit_root[1] + zeta0_t;
    let (rho_a_t, kap_a_t, ch_a_t) = verify_ls_ragged(
        false,
        zeta0_t,
        u_num_t,
        u_den_t,
        &[],
        plan.t_rag_a_rb,
        log_n,
        &tab.rag_a,
        ch,
        out_claims,
    )?;
    // L_blind_d_T: (1 - rho_a_t) [d_T] + kap_a_t [u_a2] = ch_a_t[2] - rho_a_t.
    out_claims.push(crate::fasr_next::msc::LinClaim {
        terms: vec![
            r_s_scalar_term(log_n, plan.q_dt as u64, C::one() - rho_a_t).ok_or(P106Refusal::Shape)?,
            r_s_scalar_term(log_n, plan.t_rag_a_q[2] as u64, kap_a_t).ok_or(P106Refusal::Shape)?,
        ],
        value: ch_a_t[2] - rho_a_t,
    });

    let rag_b_t_prev = [
        (plan.t_rag_a_q[0], kap_a_t, false),
        (plan.t_rag_a_q[1], kap_a_t, true),
    ];
    let (rho_b_t, kap_b_t, ch_b_t) = verify_ls_ragged(
        true,
        rho_a_t,
        ch_a_t[0],
        ch_a_t[1],
        &rag_b_t_prev,
        plan.t_rag_b_rb,
        log_n,
        &tab.rag_b,
        ch,
        out_claims,
    )?;

    out_claims.push(crate::fasr_next::msc::LinClaim {
        terms: vec![
            r_s_scalar_term(log_n, plan.q_c as u64, C::one() - rho_b_t).ok_or(P106Refusal::Shape)?,
            r_s_scalar_term(log_n, plan.t_rag_b_q[2] as u64, kap_b_t).ok_or(P106Refusal::Shape)?,
        ],
        value: ch_b_t[2],
    });

    let (z_end_t, p_end_t, q_end_t, xi_t, kap_t, q_last_t) = verify_ls_deep_subtree(
        plan.tab_depth,
        rho_b_t,
        ch_b_t[0],
        ch_b_t[1],
        vec![
            (plan.t_rag_b_q[0], kap_b_t, false),
            (plan.t_rag_b_q[1], kap_b_t, true),
        ],
        &tab.deep,
        &plan.t_deep_rb,
        &plan.t_deep_q,
        log_n,
        ch,
        out_claims,
    )?;
    let zeta_leaf_t = &z_end_t[..plan.tab_depth];
    let zeta_tree_t = z_end_t[plan.tab_depth];
    let one_m_tree_t = C::one() - zeta_tree_t;

    // L_T: (1 - zeta_tree_t) * sum_{c=0..3} basis(c) [Y_c(zeta_leaf_t)] + kap_t*((1-xi)[u0] + xi[u2]) = p_end_t.
    let cid = if plan.hi { CommitId::YHi } else { CommitId::YLo };
    let mut lt_terms = Vec::with_capacity(5);
    for c in 0..3usize {
        let sl = map.exp_y.find(cid, c).ok_or(P106Refusal::Shape)?;
        if sl.log_size as usize != plan.tab_depth {
            return Err(P106Refusal::Shape);
        }
        lt_terms.push(crate::fasr_next::msc::LinTerm {
            oracle: crate::den_stack::ORACLE_LAYER_EXP_Y_ID,
            offset: sl.offset,
            log_size: sl.log_size,
            point: zeta_leaf_t.to_vec(),
            coef: one_m_tree_t * C::basis(c),
        });
    }
    lt_terms.push(
        r_s_scalar_term(log_n, q_last_t[0] as u64, kap_t * (C::one() - xi_t))
            .ok_or(P106Refusal::Shape)?,
    );
    lt_terms.push(
        r_s_scalar_term(log_n, q_last_t[2] as u64, kap_t * xi_t).ok_or(P106Refusal::Shape)?,
    );
    out_claims.push(crate::fasr_next::msc::LinClaim { terms: lt_terms, value: p_end_t });

    // L_TQ: kap_t*((1-xi)[u1] + xi[u3]) = q_end_t - ((1 - zeta_tree_t)*(gamma_ls - id_mle(zeta_leaf_t)) + zeta_tree_t).
    let pub_qt = one_m_tree_t * (gamma_ls - super::field::id_mle(zeta_leaf_t)) + zeta_tree_t;
    out_claims.push(crate::fasr_next::msc::LinClaim {
        terms: vec![
            r_s_scalar_term(log_n, q_last_t[1] as u64, kap_t * (C::one() - xi_t))
                .ok_or(P106Refusal::Shape)?,
            r_s_scalar_term(log_n, q_last_t[3] as u64, kap_t * xi_t).ok_or(P106Refusal::Shape)?,
        ],
        value: q_end_t - pub_qt,
    });

    Ok(())
}

/// Caller E5 hook for masked `0xF6` E3 blocks: receives `(block, score_claim, mask_terms, chain)`
/// right after E4 so every block's E5 score claim is bound on the real layer transcript.
pub type MaskedBlockHook<'a, C> =
    &'a mut dyn FnMut(usize, &EvalClaim<C>, &[(u32, C)], &mut dyn FsChain) -> Option<()>;

/// Accepted output of [`bind_exp_head_v6_to_db`]: 4 folded `SIGMA'_E3,b` closing claims,
/// real committed-column atom closings (`ExpBlock` `lo, hi, att` + `Smax`), final points `rhos`,
/// and E5 score claims.
#[derive(Clone, Debug)]
pub struct ExpHeadMaskedOut<C> {
    pub e3_closings: Vec<crate::fasr_next::msc::LinClaim<C>>,
    pub atom_closings: Vec<crate::fasr_next::msc::LinClaim<C>>,
    pub rhos: Vec<Vec<C>>,
    pub scores: Vec<EvalClaim<C>>,
    pub thetas: Vec<Vec<C>>,
}

/// Compute the `R-B` starting frame index for E3 block `(head, block)` given `ex` block sizes.
pub fn e3_rb_frame_start(ex: &ExpLayer, head: usize, block: usize) -> Option<u64> {
    let blocks = ex.blocks();
    if block >= blocks.len() || blocks.len() > d29::MAX_E3_BLOCKS {
        return None;
    }
    let per_head: usize = blocks.iter().map(|&(nr, nc, _)| nr + nc).sum();
    let before_blk: usize = blocks[..block].iter().map(|&(nr, nc, _)| nr + nc).sum();
    d29::E3_RB_FRAME_BASE.checked_add((head.checked_mul(per_head)?.checked_add(before_blk)?) as u64)
}

/// Compute the `R-B` starting frame index for the layer's masked X7 `TabExp` epilogue rounds.
pub fn tab_rb_frame_start(ex: &ExpLayer, heads: usize) -> Option<u64> {
    let blocks = ex.blocks();
    if blocks.len() > d29::MAX_E3_BLOCKS {
        return None;
    }
    let per_head: usize = blocks.iter().map(|&(nr, nc, _)| nr + nc).sum();
    d29::E3_RB_FRAME_BASE.checked_add(heads.checked_mul(per_head)? as u64)
}

/// Build the E3 / X7 round-mask linear terms `sum_{j, e, t} r_j^e X^t * cell[frame_j + 3e + t]`
/// directly on real `ORACLE_LAYER_MAIN` (`oracle = 1`) inside region `R-B` (`ROUND_FRAME = 32`).
pub fn e3_round_mask_terms_oracle1<C: ChallengeField>(
    log_n: u32,
    frame_start: u64,
    degs: &[usize],
    rho: &[C],
) -> Option<Vec<crate::fasr_next::msc::LinTerm<C>>> {
    if degs.len() != rho.len() || C::DEGREE != 3 {
        return None;
    }
    let base = crate::skel::mask_slot::slot_base_checked(log_n)?;
    let rb_end = base.checked_add(crate::skel::mask_slot::R_B_START)?.checked_add(crate::skel::mask_slot::R_B_CELLS)?;
    let total_coeffs: usize = degs.iter().map(|&d| d + 1).sum();
    if total_coeffs > d29::MAX_E3_COEFFS_PER_BLOCK {
        return None;
    }
    let mut terms = Vec::with_capacity(total_coeffs * 3);
    for (j, (&d, &r)) in degs.iter().zip(rho.iter()).enumerate() {
        if 3 * (d + 1) > crate::skel::mask_slot::ROUND_FRAME as usize {
            return None;
        }
        let frame = base
            .checked_add(crate::skel::mask_slot::R_B_START)?
            .checked_add(crate::skel::mask_slot::ROUND_FRAME.checked_mul(frame_start.checked_add(j as u64)?)?)?;
        if frame + crate::skel::mask_slot::ROUND_FRAME > rb_end {
            return None;
        }
        let mut pw = C::one();
        for e in 0..=d {
            for t in 0..3usize {
                terms.push(crate::fasr_next::msc::LinTerm {
                    oracle: crate::den_stack::ORACLE_LAYER_MAIN_ID,
                    offset: frame + (3 * e + t) as u64,
                    log_size: 0,
                    point: Vec::new(),
                    coef: pw * C::basis(t),
                });
            }
            pw *= r;
        }
    }
    Some(terms)
}

/// Raised-round indices for the 6 E3 masked finals `[lo, hi, att, a, bz, sm]`.
pub fn e3_atom_round_indices(n: usize) -> Option<[usize; 6]> {
    if n == 0 {
        return None;
    }
    let tail = n.min(5);
    let base_t = n - tail;
    Some([
        base_t + 3usize.min(tail - 1), // lo
        base_t + 4usize.min(tail - 1), // hi
        base_t + 2usize.min(tail - 1), // att
        base_t + 0usize.min(tail - 1), // A
        base_t + 1usize.min(tail - 1), // Bz
        n - 1,                         // sm
    ])
}

/// Build the 4 per-block committed-column atom closing `LinClaim`s on REAL `ORACLE_LAYER_MAIN`
/// (`oracle = 1`):
/// - `lo, hi, att` (`k = 0, 1, 2`): `CommitId::ExpBlock(head, block)` slot `k` at `rho` + R-S `M_k`.
/// - `smax` (`k = 5`): `CommitId::Smax` slot `0` at `smax_point(ex, head, block, rho)` + R-S `M_sm`.
/// (`a` and `bz` bind to committed `CommitId::YLo` / `CommitId::YHi` in [`verify_v6_exp_epilogue`].)
/// ZERO free `0x10000+` scalars anywhere.
#[allow(clippy::too_many_arguments)]
pub fn e3_committed_atom_closings<C: ChallengeField>(
    ex: &ExpLayer,
    heads: usize,
    map: &crate::skel::c2p_map::LayerMap,
    log_n: u32,
    head: usize,
    block: usize,
    rho: &[C],
    masked_finals: &[C; 6],
) -> Option<Vec<crate::fasr_next::msc::LinClaim<C>>> {
    let blocks = ex.blocks();
    let n = rho.len();
    let round_for = e3_atom_round_indices(n)?;
    let sm_slot = map.main.find(CommitId::Smax, 0)?;
    let mut out = Vec::with_capacity(4);
    for k in 0..3usize {
        let col = map.main.find(CommitId::ExpBlock(head, block), k)?;
        if col.log_size as usize != n {
            return None;
        }
        let r = rho[round_for[k]];
        let kap = r * (C::one() - r);
        if kap.is_zero() {
            return None;
        }
        let q = d29::e3_atom_home_q_checked(heads, blocks.len(), head, block, k)?;
        let col_term = crate::fasr_next::msc::LinTerm {
            oracle: crate::den_stack::ORACLE_LAYER_MAIN_ID,
            offset: col.offset,
            log_size: col.log_size,
            point: rho.to_vec(),
            coef: C::one(),
        };
        let mask_term = super::d29_mask_p10_p6::r_s_scalar_term(log_n, q as u64, kap)?;
        out.push(crate::fasr_next::msc::LinClaim {
            terms: vec![col_term, mask_term],
            value: masked_finals[k],
        });
    }
    // smax committed column binding on CommitId::Smax at smax_point_with_heads.
    let sm_pt = smax_point_with_heads(ex, heads, head, block, rho);
    if sm_slot.log_size as usize != sm_pt.len() {
        return None;
    }
    let r_sm = rho[round_for[5]];
    let kap_sm = r_sm * (C::one() - r_sm);
    if kap_sm.is_zero() {
        return None;
    }
    let q_sm = d29::e3_atom_home_q_checked(heads, blocks.len(), head, block, 5)?;
    let sm_col = crate::fasr_next::msc::LinTerm {
        oracle: crate::den_stack::ORACLE_LAYER_MAIN_ID,
        offset: sm_slot.offset,
        log_size: sm_slot.log_size,
        point: sm_pt,
        coef: C::one(),
    };
    let sm_mask = super::d29_mask_p10_p6::r_s_scalar_term(log_n, q_sm as u64, kap_sm)?;
    out.push(crate::fasr_next::msc::LinClaim {
        terms: vec![sm_col, sm_mask],
        value: masked_finals[5],
    });
    Some(out)
}

/// [`smax_point`] taking explicit `heads` (needed at `0xF6` where `ex.d` is empty!).
pub fn smax_point_with_heads<C: ChallengeField>(
    ex: &ExpLayer,
    heads: usize,
    h: usize,
    b: usize,
    rho: &[C],
) -> Vec<C> {
    let (nr, nc, row_lo) = ex.blocks()[b];
    let bit = |v: usize, k: usize| {
        if (v >> k) & 1 == 1 {
            C::one()
        } else {
            C::zero()
        }
    };
    let mut pt = rho[nc..nc + nr].to_vec();
    pt.extend((nr..ex.log_s).map(|k| bit(row_lo, k)));
    pt.extend((0..ceil_log2(heads)).map(|k| bit(h, k)));
    pt
}

/// Epilogue binding data carried out of Phase B for every `(head, block)` so [`verify_v6_exp_epilogue`]
/// binds `a` to `CommitId::YLo` and `bz` to `CommitId::YHi`.
#[derive(Clone, Debug)]
pub struct E3EpiAtom<C> {
    pub head: usize,
    pub block: usize,
    pub rho: Vec<C>,
    pub hat_a: C,
    pub kap_a: C,
    pub hat_bz: C,
    pub kap_bz: C,
}

/// Intermediate head output after Phase B (E1..E5 on the single real layer transcript), before
/// Phase C (DB closing `SIGMA'_DB`) completes and provides the verified `db_out.claims` list.
#[derive(Clone, Debug)]
pub struct ExpHeadMaskedPhaseB<C> {
    pub head: usize,
    pub a_wire: C,
    pub thetas: Vec<Vec<C>>,
    pub ba: Vec<C>,
    pub bd: Vec<C>,
    pub batt: Vec<C>,
    pub eps: Vec<C>,
    pub dclaims: Vec<[C; 2]>,
    pub unit_claims: Vec<C>,
    pub residuals: Vec<C>,
    pub mask_terms: Vec<Vec<crate::fasr_next::msc::LinTerm<C>>>,
    pub atom_closings: Vec<crate::fasr_next::msc::LinClaim<C>>,
    pub epi_atoms: Vec<E3EpiAtom<C>>,
    pub rhos: Vec<Vec<C>>,
    pub scores: Vec<EvalClaim<C>>,
}

/// The 3 `R-S` mask terms `(q, s)` of the masked E5 score of block `b` of head `h` at its
/// Phase B point `rho`, in the order `[sm, lo, hi]`: `score_hat = score + sum s T_q`, where
/// `T_q` is the tail evaluation of the mask group `q` (all inputs public).
pub fn e5_score_masks<C: ChallengeField>(
    ex: &ExpLayer,
    heads: usize,
    nb: usize,
    h: usize,
    b: usize,
    rho: &[C],
) -> Option<[(u32, C); 3]> {
    let r_idx = e3_atom_round_indices(rho.len())?;
    let kap = |k: usize| {
        let r = rho[r_idx[k]];
        r * (C::one() - r)
    };
    let two_lb = C::from(1u64 << ex.lb);
    let inv2f = super::requant::pow2::<C>(-(ex.frac as i64));
    let q = |k: usize| d29::e3_atom_home_q_checked(heads, nb, h, b, k);
    Some([(q(5)?, kap(5) * inv2f), (q(0)?, -(kap(0) * inv2f)), (q(1)?, -(two_lb * kap(1) * inv2f))])
}

/// Phase B of spec-exact single-transcript `0xF6` masked E3 head verification:
/// takes verifier-derived `(r_out, a_wire)` from the upstream `av_mm` claim (never from wire flags),
/// absorbs `EXP_CLAIM` and `EXP_SPLIT`, runs E2..E4 on the REAL layer chain `ch`, binds `lo, hi, att`
/// to `CommitId::ExpBlock(h, b)` and `smax` to `CommitId::Smax`, and invokes the E5 `after` hook for
/// EVERY block (refusing if `after` rejects any block's score claim!).
#[allow(clippy::too_many_arguments)]
pub fn verify_exp_head_v6_phase_b_hooked<C: ChallengeField, F: FsChain>(
    stmt: u8,
    ex: &ExpLayer,
    heads: usize,
    map: &crate::skel::c2p_map::LayerMap,
    log_n: u32,
    h: usize,
    r_out: &[C],
    a_wire: C,
    hp: &ExpHeadMaskedProof<C>,
    ch: &mut F,
    after: MaskedBlockHook<'_, C>,
) -> Result<ExpHeadMaskedPhaseB<C>, super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::{den_form_target, part10_form_gate, part6_form_gate, P106Refusal};
    use super::field::interp_at;
    use super::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};

    if !d29::padded_at(stmt) {
        return Err(P106Refusal::NotV6zkByte);
    }
    if !ex.d.is_empty() {
        return Err(P106Refusal::DenClaimsClear);
    }
    part10_form_gate(stmt, d29::SplitForm::Padded)?;
    part6_form_gate(stmt, d29::SplitForm::Padded)?;

    let blocks = ex.blocks();
    let nb = blocks.len();
    if nb == 0 || nb > d29::MAX_E3_BLOCKS || hp.split.len() != nb || hp.blocks.len() != nb {
        return Err(P106Refusal::Shape);
    }
    d29::head_gate(ex, a_wire, &hp.split).map_err(P106Refusal::D29)?;

    let mut cb = ext_bytes(r_out);
    cb.extend_from_slice(&ext_bytes(&[a_wire]));
    ch.absorb(EXP_CLAIM, &cb);
    absorb_ext(ch, EXP_SPLIT, &hp.split);

    let two_lb = C::from(1u64 << ex.lb);
    let off = super::requant::pow2::<C>(ex.span as i64);
    let inv2f = super::requant::pow2::<C>(-(ex.frac as i64));
    let m26 = super::requant::pow2::<C>(MASK_LOG2 as i64);

    let mut thetas = Vec::with_capacity(nb);
    let mut ba_v = Vec::with_capacity(nb);
    let mut bd_v = Vec::with_capacity(nb);
    let mut batt_v = Vec::with_capacity(nb);
    let mut eps_v = Vec::with_capacity(nb);
    let mut dclaims = Vec::with_capacity(nb);
    let mut unit_claims = Vec::with_capacity(nb);
    let mut residuals = Vec::with_capacity(nb);
    let mut mask_terms = Vec::with_capacity(nb);
    let mut atom_closings = Vec::with_capacity(nb * 4);
    let mut epi_atoms = Vec::with_capacity(nb);
    let mut rhos = Vec::with_capacity(nb);
    let mut scores = Vec::with_capacity(nb);

    for (b, (&blk, bp)) in blocks.iter().zip(&hp.blocks).enumerate() {
        let (nr, nc, _) = blk;
        let n = nr + nc;
        let degs = e3_masked_round_degs(n);
        if bp.rounds.len() != n {
            return Err(P106Refusal::Shape);
        }
        // Spec E-20 (9) order: theta -> EXP_DCLAIM -> tau -> EXP_BATCH.
        let theta: Vec<C> = challenges(ch, SC_ROW_POINT, nr);
        absorb_ext(ch, crate::den_stack::EXP_DCLAIM, &bp.dclaim);
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, N_EXP_BATCH);
        let (ba, bd, batt, n1, n2, n3) = (bt[0], bt[1], bt[2], bt[3], bt[4], bt[5]);

        let claim_prime = den_form_target(ba, bd, batt, hp.split[b], bp.dclaim);
        absorb_ext(ch, MSC_MU_T, &[bp.mu_t]);
        let eps = C::challenge(ch, MSC_EPS);

        let mut cur = eps * claim_prime + bp.mu_t;
        let mut rho = Vec::with_capacity(n);
        for (j, msg) in bp.rounds.iter().enumerate() {
            if msg.len() != degs[j] + 1 {
                return Err(P106Refusal::Shape);
            }
            if msg[0] + msg[1] != cur {
                return Err(P106Refusal::Cx3Claim);
            }
            absorb_ext(ch, SC_ROUND, msg);
            let r = C::challenge(ch, SC_CH);
            cur = interp_at(msg, r).ok_or(P106Refusal::Shape)?;
            rho.push(r);
        }
        let last = cur;
        absorb_ext(ch, SC_FINALS, &bp.masked_finals);

        let [lo, hi, att, a, bz, sm] = bp.masked_finals;
        let (sub, w) = block_subpoint(ex.log_s, blk, r_out).ok_or(P106Refusal::Shape)?;
        let wb = w * eq_eval(&sub, &rho).ok_or(P106Refusal::Shape)?;
        let eqr = eq_eval(&theta, &rho[nc..]).ok_or(P106Refusal::Shape)?;
        let mm = mask_mle(blk, &rho);
        let one = C::one();
        let phi_hat = (ba * wb + bd * eqr) * (one - mm) * a * bz
            + batt * eqr * att
            + eq_eval(&tau, &rho).ok_or(P106Refusal::Shape)?
                * (n1 * att * (lo + two_lb * hi) + n2 * att * mm + n3 * (att * att - att));
        let res = last - eps * phi_hat;

        // E5: masked score claim + its exact R-S mask offset terms -> invoke verifier after hook!
        let r_idx = e3_atom_round_indices(n).ok_or(P106Refusal::Shape)?;
        let kap_of = |k: usize| {
            let r = rho[r_idx[k]];
            r * (one - r)
        };
        let bracket = sm - lo - two_lb * hi + off * mm;
        let score = EvalClaim { point: rho.clone(), value: bracket * inv2f - m26 * mm };
        let score_masks = e5_score_masks(ex, heads, nb, h, b, &rho).ok_or(P106Refusal::Shape)?;
        if after(b, &score, &score_masks, ch).is_none() {
            return Err(P106Refusal::Cx3Claim);
        }
        scores.push(score);

        let fstart = e3_rb_frame_start(ex, h, b).ok_or(P106Refusal::Shape)?;
        mask_terms.push(
            e3_round_mask_terms_oracle1(log_n, fstart, &degs, &rho).ok_or(P106Refusal::Shape)?,
        );
        atom_closings.extend(
            e3_committed_atom_closings(ex, heads, map, log_n, h, b, &rho, &bp.masked_finals)
                .ok_or(P106Refusal::Shape)?,
        );
        epi_atoms.push(E3EpiAtom {
            head: h,
            block: b,
            rho: rho.clone(),
            hat_a: a,
            kap_a: kap_of(3),
            hat_bz: bz,
            kap_bz: kap_of(4),
        });
        thetas.push(theta);
        ba_v.push(ba);
        bd_v.push(bd);
        batt_v.push(batt);
        eps_v.push(eps);
        dclaims.push(bp.dclaim);
        unit_claims.push(claim_prime);
        residuals.push(res);
        rhos.push(rho);
    }

    Ok(ExpHeadMaskedPhaseB {
        head: h,
        a_wire,
        thetas,
        ba: ba_v,
        bd: bd_v,
        batt: batt_v,
        eps: eps_v,
        dclaims,
        unit_claims,
        residuals,
        mask_terms,
        atom_closings,
        epi_atoms,
        rhos,
        scores,
    })
}

/// Verify the `0xF6` masked exp epilogue binding EVERY block's `a` atom to committed `CommitId::YLo`
/// and `bz` atom to committed `CommitId::YHi` (`ORACLE_EXP_Y = 3`):
/// 1. X2: draw `beta_lo`, `beta_hi` (`LS_BATCH`).
/// 2. X3: check `epi.y_root == *expected_y_root` (non-zero) and absorb `LS_ROOT(epi.y_root)` BEFORE
///    `LS_GAMMA` and BEFORE any X7 challenge (`MSC_MU_T`, `MSC_EPS`, `SC_CH`).
/// 3. X4/X5: `W6` masked LogUp* fraction trees tying committed `YLo`/`YHi` (oracle 3) to committed
/// Refusal name emitted when `LS_GAMMA` is drawn before absorbing the X3 (`C2P_EXP_Y`) root (`B1` R-ORDER).
pub const NAME_GAMMA_BEFORE_Y: &str = "R-ORDER: LS_GAMMA drawn before X3 LS_ROOT commit";

/// Transcript order state machine enforcing `R-ORDER`: `LS_BATCH -> X3 LS_ROOT -> LS_GAMMA`
/// (refuses `GammaBeforeY` by [`NAME_GAMMA_BEFORE_Y`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ROrderState {
    Init,
    BatchDrawn,
    X3Absorbed,
    GammaDrawn,
}

/// Guard enforcing `R-ORDER` (`LS_BATCH -> X3 LS_ROOT -> LS_GAMMA`) on a `0xF6` layer epilogue.
#[derive(Clone, Copy, Debug)]
pub struct ROrderGuard {
    state: ROrderState,
    x3_root: [u8; 32],
}

impl Default for ROrderGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl ROrderGuard {
    pub fn new() -> Self {
        Self { state: ROrderState::Init, x3_root: [0u8; 32] }
    }

    pub fn draw_batch<C: ChallengeField, F: FsChain>(
        &mut self,
        ch: &mut F,
        count: usize,
    ) -> Result<Vec<C>, &'static str> {
        if self.state != ROrderState::Init {
            return Err(NAME_GAMMA_BEFORE_Y);
        }
        let out = challenges(ch, super::tags::LS_BATCH, count);
        self.state = ROrderState::BatchDrawn;
        Ok(out)
    }

    pub fn absorb_x3<F: FsChain>(&mut self, ch: &mut F, y_root: &[u8; 32]) -> Result<(), &'static str> {
        if self.state != ROrderState::BatchDrawn {
            return Err(NAME_GAMMA_BEFORE_Y);
        }
        ch.absorb(super::tags::LS_ROOT, y_root);
        self.x3_root = *y_root;
        self.state = ROrderState::X3Absorbed;
        Ok(())
    }

    pub fn draw_gamma<C: ChallengeField, F: FsChain>(&mut self, ch: &mut F) -> Result<C, &'static str> {
        if self.state != ROrderState::X3Absorbed {
            return Err(NAME_GAMMA_BEFORE_Y);
        }
        let g = C::challenge(ch, super::tags::LS_GAMMA);
        self.state = ROrderState::GammaDrawn;
        Ok(g)
    }

    pub fn x3_root(&self) -> [u8; 32] {
        self.x3_root
    }
}

#[derive(Clone, Copy, Debug)]
pub struct V6EpiUnifiedInputs<'a, C> {
    pub beta_lo: &'a [C],
    pub beta_hi: &'a [C],
    pub gamma_ls: C,
    pub x3_root: [u8; 32],
}

/// Unified `R-ORDER` tail of the `0xF6` exp epilogue (`B1` W5 M-L2..M-L4): takes pre-drawn
/// `(beta_lo, beta_hi, gamma_ls, x3_root)` from the single layer-epilogue sequence
/// (`X1 -> LS_BATCH -> X3 LS_ROOT -> LS_GAMMA`) and executes zero duplicate `LS_BATCH`/`LS_ROOT`/
/// `LS_GAMMA` draws on `ch`. Refuses `epi.y_root != x3_root` or `epi.y_root != *expected_y_root`
/// by `P106Refusal::ExpYRootMismatch`.
#[allow(clippy::too_many_arguments)]
pub fn verify_v6_exp_epilogue_tail<C: ChallengeField, F: FsChain>(
    ex: &ExpLayer,
    heads: usize,
    map: &crate::skel::c2p_map::LayerMap,
    log_n: u32,
    expected_y_root: &[u8; 32],
    epi_atoms: &[E3EpiAtom<C>],
    epi: &ExpEpiV6Proof<C>,
    unified: V6EpiUnifiedInputs<'_, C>,
    ch: &mut F,
) -> Result<Vec<crate::fasr_next::msc::LinClaim<C>>, super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::{r_s_scalar_term, P106Refusal};
    use super::field::interp_at;
    use super::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};

    let nb = ex.blocks().len();
    let total = heads * nb;
    if epi_atoms.len() != total
        || unified.beta_lo.len() != total
        || unified.beta_hi.len() != total
        || C::DEGREE != 3
    {
        return Err(P106Refusal::Shape);
    }
    let lb = ex.lb as usize;
    let hb = ex.hb as usize;
    if epi.tab_rounds.len() != lb {
        return Err(P106Refusal::Shape);
    }
    if !exp_epi_x3_root_off() {
        if *expected_y_root == [0u8; 32]
            || unified.x3_root == [0u8; 32]
            || epi.y_root != *expected_y_root
            || epi.y_root != unified.x3_root
        {
            return Err(P106Refusal::ExpYRootMismatch);
        }
    }
    let beta_lo = unified.beta_lo;
    let beta_hi = unified.beta_hi;
    let gamma_ls = unified.gamma_ls;

    // W6 masked LogUp* fraction trees tying YLo/YHi (oracle 3) to ExpBlock lo/hi (oracle 1).
    let mut out_claims = Vec::new();
    if !exp_epi_logup_off() {
        if gamma_ls.is_zero() {
            return Err(P106Refusal::ExpLsIdentity);
        }
        let plan = ExpLsSlotPlan::build(ex, heads).ok_or(P106Refusal::Shape)?;
        let ls_lo = epi.ls_lo.as_ref().ok_or(P106Refusal::ExpLsIdentity)?;
        let ls_hi = epi.ls_hi.as_ref().ok_or(P106Refusal::ExpLsIdentity)?;
        out_claims.reserve(plan.claim_count() + 2);
        verify_v6_exp_ls_pair(
            &plan.lo,
            nb,
            map,
            log_n,
            gamma_ls,
            beta_lo,
            epi_atoms,
            ls_lo,
            ch,
            &mut out_claims,
        )?;
        verify_v6_exp_ls_pair(
            &plan.hi,
            nb,
            map,
            log_n,
            gamma_ls,
            beta_hi,
            epi_atoms,
            ls_hi,
            ch,
            &mut out_claims,
        )?;
    }

    // X7 Y_lo (a atoms): masked degree-2 TabExp sum-check over lb variables -> 1 LinClaim.
    let mut claim_lo = C::zero();
    for (&bl, ea) in beta_lo.iter().zip(epi_atoms) {
        claim_lo += bl * ea.hat_a;
    }
    absorb_ext(ch, MSC_MU_T, &[epi.tab_mu_t]);
    let eps_tab = C::challenge(ch, MSC_EPS);
    let mut cur = eps_tab * claim_lo + epi.tab_mu_t;
    let mut rho_t = Vec::with_capacity(lb);
    for msg in &epi.tab_rounds {
        if msg.len() != 3 {
            return Err(P106Refusal::Shape);
        }
        if msg[0] + msg[1] != cur {
            return Err(P106Refusal::Cx3Claim);
        }
        absorb_ext(ch, SC_ROUND, msg);
        let r = C::challenge(ch, SC_CH);
        cur = interp_at(msg, r).ok_or(P106Refusal::Shape)?;
        rho_t.push(r);
    }
    let last_tab = cur;
    let tab_val = super::field::table_mle::<C>(&ex.tab, &rho_t).ok_or(P106Refusal::Shape)?;
    let f_tab = d29::v6_e3_const_factor(eps_tab, ex.lb);

    let mut ylo_terms = Vec::with_capacity(3 + total + 9 * lb);
    for c in 0..3usize {
        let sl = map.exp_y.find(CommitId::YLo, c).ok_or(P106Refusal::Shape)?;
        if sl.log_size as usize != lb {
            return Err(P106Refusal::Shape);
        }
        ylo_terms.push(crate::fasr_next::msc::LinTerm {
            oracle: crate::den_stack::ORACLE_LAYER_EXP_Y_ID,
            offset: sl.offset,
            log_size: sl.log_size,
            point: rho_t.clone(),
            coef: eps_tab * tab_val * C::basis(c),
        });
    }
    for (&bl, ea) in beta_lo.iter().zip(epi_atoms) {
        let q = d29::e3_atom_home_q_checked(heads, nb, ea.head, ea.block, 3).ok_or(P106Refusal::Shape)?;
        ylo_terms.push(
            r_s_scalar_term(log_n, q as u64, f_tab * bl * ea.kap_a).ok_or(P106Refusal::Shape)?,
        );
    }
    let tab_fstart = tab_rb_frame_start(ex, heads).ok_or(P106Refusal::Shape)?;
    let tab_degs = vec![2usize; lb];
    ylo_terms.extend(
        e3_round_mask_terms_oracle1(log_n, tab_fstart, &tab_degs, &rho_t).ok_or(P106Refusal::Shape)?,
    );
    out_claims.push(crate::fasr_next::msc::LinClaim { terms: ylo_terms, value: last_tab });

    // X7 Y_hi (bz atoms): direct linear closing at 0^hb -> 1 LinClaim.
    let mut rhs_hi = C::zero();
    let mut yhi_terms = Vec::with_capacity(3 + total);
    let zero_pt = vec![C::zero(); hb];
    for c in 0..3usize {
        let sl = map.exp_y.find(CommitId::YHi, c).ok_or(P106Refusal::Shape)?;
        if sl.log_size as usize != hb {
            return Err(P106Refusal::Shape);
        }
        yhi_terms.push(crate::fasr_next::msc::LinTerm {
            oracle: crate::den_stack::ORACLE_LAYER_EXP_Y_ID,
            offset: sl.offset,
            log_size: sl.log_size,
            point: zero_pt.clone(),
            coef: C::basis(c),
        });
    }
    for (&bh, ea) in beta_hi.iter().zip(epi_atoms) {
        rhs_hi += bh * ea.hat_bz;
        let q = d29::e3_atom_home_q_checked(heads, nb, ea.head, ea.block, 4).ok_or(P106Refusal::Shape)?;
        yhi_terms.push(
            r_s_scalar_term(log_n, q as u64, bh * ea.kap_bz).ok_or(P106Refusal::Shape)?,
        );
    }
    out_claims.push(crate::fasr_next::msc::LinClaim { terms: yhi_terms, value: rhs_hi });

    Ok(out_claims)
}

///    `ExpBlock(h, b).lo`/`hi` (oracle 1), with ZERO clear roots, rounds, or leaf evaluations on wire.
/// 4. X7: masked degree-2 `TabExp` sum-check (`ylo_claim`) and `YHi[0]` closing (`yhi_claim`).
#[allow(clippy::too_many_arguments)]
pub fn verify_v6_exp_epilogue<C: ChallengeField, F: FsChain>(
    ex: &ExpLayer,
    heads: usize,
    map: &crate::skel::c2p_map::LayerMap,
    log_n: u32,
    expected_y_root: &[u8; 32],
    epi_atoms: &[E3EpiAtom<C>],
    epi: &ExpEpiV6Proof<C>,
    ch: &mut F,
) -> Result<Vec<crate::fasr_next::msc::LinClaim<C>>, super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::P106Refusal;

    let nb = ex.blocks().len();
    let total = heads * nb;
    if epi_atoms.len() != total || C::DEGREE != 3 {
        return Err(P106Refusal::Shape);
    }

    let mut guard = ROrderGuard::new();
    // 1. X2: draw both beta_lo and beta_hi before committing oracle 3 (Y_lo, Y_hi).
    let beta_all: Vec<C> = guard.draw_batch(ch, 2 * total).map_err(|_| P106Refusal::Shape)?;
    let beta_lo: Vec<C> = (0..total).map(|j| beta_all[2 * j]).collect();
    let beta_hi: Vec<C> = (0..total).map(|j| beta_all[2 * j + 1]).collect();

    // 2. X3: check and absorb the salted C2' oracle-3 (Y) root BEFORE LS_GAMMA and BEFORE X7.
    let x3_root = if !exp_epi_x3_root_off() {
        if *expected_y_root == [0u8; 32] || epi.y_root != *expected_y_root {
            return Err(P106Refusal::ExpYRootMismatch);
        }
        guard.absorb_x3(ch, &epi.y_root).map_err(|_| P106Refusal::ExpYRootMismatch)?;
        epi.y_root
    } else {
        guard.state = ROrderState::X3Absorbed;
        epi.y_root
    };

    // 3. LS_GAMMA (drawn only when W6 LogUp is active, preserving guard-off test compatibility).
    let gamma_ls = if !exp_epi_logup_off() {
        guard.draw_gamma(ch).map_err(|_| P106Refusal::ExpLsIdentity)?
    } else {
        C::one()
    };

    verify_v6_exp_epilogue_tail(
        ex,
        heads,
        map,
        log_n,
        expected_y_root,
        epi_atoms,
        epi,
        V6EpiUnifiedInputs { beta_lo: &beta_lo, beta_hi: &beta_hi, gamma_ls, x3_root },
        ch,
    )
}

/// Bind a Phase B masked E3 head against the layer's verified DB claim list (`DbFoldedOut::claims`),
/// enforcing Bug C-3 `m_av` at `q = 6 + 12 * h` and emitting the 4 folded `SIGMA'_E3,b` claims on
/// REAL `ORACLE_LAYER_MAIN` (`oracle = 1`).
#[allow(clippy::too_many_arguments)]
pub fn bind_exp_head_v6_to_db<C: ChallengeField>(
    stmt: u8,
    layer: u32,
    log_n: u32,
    reg: zkml_verifier::db_commit::DenRegistry,
    ex: &ExpLayer,
    den: &zkml_verifier::db_commit::DenShape,
    layer_pads: &d29::LayerPads,
    kappa_av: C,
    hp: &ExpHeadMaskedProof<C>,
    pb: ExpHeadMaskedPhaseB<C>,
    db_claims: &[crate::den_stack::DbClaim<C>],
) -> Result<ExpHeadMaskedOut<C>, super::d29_mask_p10_p6::P106Refusal> {
    use super::d29_mask_p10_p6::{verify_and_build_v6_e3_closings, E3FoldedHeadIn};
    let geom = d29::SplitGeom::of_layer(ex);
    let e3_closings = verify_and_build_v6_e3_closings(&E3FoldedHeadIn {
        stmt,
        layer,
        head: pb.head,
        log_n,
        reg,
        geom: &geom,
        den,
        layer_pads,
        divisors: &geom.n_blocks,
        a: pb.a_wire,
        u: &hp.split,
        dclaims: &pb.dclaims,
        db_claims,
        thetas: &pb.thetas,
        ba: &pb.ba,
        bd: &pb.bd,
        batt: &pb.batt,
        eps_e3: &pb.eps,
        kappa_av,
        unit_claims: &pb.unit_claims,
        e3_residuals: &pb.residuals,
        e3_mask_terms: &pb.mask_terms,
        max_d: ex.max_d,
    })?;
    Ok(ExpHeadMaskedOut {
        e3_closings,
        atom_closings: pb.atom_closings,
        rhos: pb.rhos,
        scores: pb.scores,
        thetas: pb.thetas,
    })
}

/// Z-GKR Precondition PD (d0 D29, CC-15): batched exp-split block log sizes.
pub const EXP_SPLIT_NB: [u32; 4] = [18, 19, 21, 23];
/// Designated block carrying `kappa(r_t) * m_av - sum_{b != d} m_b`.
pub const EXP_SPLIT_DESIGNATED: usize = 3;
/// Named refusal when a block divisor `D_b` differs from `n_b` (Precondition PD).
pub const NAME_EXP_SPLIT_DIV: &str = "exp split divisor";
/// Named refusal when the block parts do not sum to the consumer claim.
pub const NAME_EXP_SPLIT_SUM: &str = "exp split sum";
/// Named refusal when the split arguments have inconsistent shapes.
pub const NAME_EXP_SPLIT_SHAPE: &str = "exp split shape";

pub fn verify_exp_split_pd<C: ChallengeField>(
    n_blocks: &[u32],
    divisors: &[u32],
    designated: usize,
    consumer_a: C,
    block_u: &[C],
) -> Result<Vec<C>, (&'static str, Site)> {
    let m = n_blocks.len();
    if m == 0 || divisors.len() != m || block_u.len() != m || designated >= m {
        reject::<()>(Site::ProofShape);
        return Err((NAME_EXP_SPLIT_SHAPE, Site::ProofShape));
    }
    let pd_ok = n_blocks.iter().zip(divisors).all(|(&nb, &db)| nb == db);
    if check(Site::ExpSplit, pd_ok).is_none() {
        return Err((NAME_EXP_SPLIT_DIV, Site::ExpSplit));
    }
    let total = block_u.iter().fold(C::zero(), |acc, &u| acc + u);
    if check(Site::ExpSplit, total == consumer_a).is_none() {
        return Err((NAME_EXP_SPLIT_SUM, Site::ExpSplit));
    }
    let mut lams = Vec::with_capacity(m);
    for (&nb, &db) in n_blocks.iter().zip(divisors) {
        lams.push(super::requant::pow2::<C>(nb as i64 - db as i64));
    }
    Ok(lams)
}
