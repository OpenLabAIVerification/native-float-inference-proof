//! Prover side of the masked sum-check, form D (spec 11.6 (d), (e)): the
//! chain-free arithmetic of 1 masked instance. The masks are secret: the
//! struct zeroes them at drop (R-SC3) and never prints them.

use crate::fasr_next::field::{B, ChallengeField};
use crate::fasr_next::msc::{block_terms, LinClaim, LinTerm, BLOCK_CELLS, MASK_DEGREE, ORACLE_BOUNDARY, ORACLE_MODEL};
use ark_ff::Zero;

/// Effective coefficients `[e0, e1, e2]` of the mask of 1 round from its
/// 16-cell block: `c_b = sum_t cell(b + 4 t) X^t`, `e0 = c_0`,
/// `e1 = c_1 + c_2`, `e2 = c_3` (cells at position 2 or with `t = 3` carry
/// no value of the degree-2 mask).
pub fn eff_from_block<C: ChallengeField>(c: &[B; 16]) -> [C; 3] {
    let x = C::basis(1);
    let cb = |b: usize| {
        (0..4).fold(C::zero(), |s, t| s + C::from_base(c[b + 4 * t]) * (0..t).fold(C::one(), |a, _| a * x))
    };
    [cb(0), cb(1) + cb(2), cb(3)]
}

/// Effective mask coefficients of 1 round from its 9 base words `[3 e + t]`
/// (device derivation order): `e_e = sum_t w[3 e + t] X^t`.
pub fn eff_from_words<C: ChallengeField>(w: &[u64]) -> [C; 3] {
    let x = C::basis(1);
    let one = |e: usize| {
        (0..3).fold(C::zero(), |s, t| s + C::from_base(B::from(w[3 * e + t])) * (0..t).fold(C::one(), |a, _| a * x))
    };
    [one(0), one(1), one(2)]
}

/// The home scalar `m` of d0 D8 from its 3 words `(a, b, c)`, t in 0..2:
/// `m = sum_t w[t] X^t` in the challenge field (as `eff_from_words`).
pub fn scalar_from_words<C: ChallengeField>(w: &[u64; 3]) -> C {
    let x = C::basis(1);
    (0..3).fold(C::zero(), |s, t| s + C::from_base(B::from(w[t])) * (0..t).fold(C::one(), |a, _| a * x))
}

/// Masked final of a masked atom (d0 D3, D8, D14): `A(r) = V(r) + m kappa(r_t)`,
/// `kappa(Y) = Y (1 - Y)`. `m` is the secret home scalar, an element of the
/// challenge field (3 words), so it masks all coordinates of `V`. It is never
/// logged; the caller scrubs its own copy of `m`.
pub fn masked_final<C: ChallengeField>(v: C, m: C, r_t: C) -> C {
    v + m * (r_t * (C::one() - r_t))
}

/// Rounds `k` of the masked weight sum-checks of a `PE(1, S, layers)` proof, in the
/// order the port prover runs them (P3 head, then layers `L-1 .. 0`: MLP half, then
/// the attention half: per head wo, wq; per KV group wk, wv; then the embed gather): spec 11.6 (a), 755 rounds per layer,
/// 12,108 at 16 layers.
pub fn schedule_ks(layers: u32) -> Vec<usize> {
    let mut v = vec![11]; // unembed
    for _ in 0..layers {
        v.extend([13, 11, 11]); // down, gate, up
        for _ in 0..32 {
            v.extend([6, 11]); // wo(h), wq(h): the head loop
        }
        for _ in 0..8 {
            v.extend([11, 11]); // wk(g), wv(g): the kv-group loop
        }
    }
    v.push(17); // embed gather
    v
}

fn ev<C: ChallengeField>(s: &[C], t: C) -> C {
    s.iter().rev().fold(C::zero(), |a, &c| a * t + c)
}

fn pow2<C: ChallengeField>(n: usize) -> C {
    C::from_base(B::from(1u64 << n))
}

/// Refusal of a mask degree outside `2 ..= MASK_DEGREE_MAX` (d0 D13: no block form above 7).
pub fn check_degrees(degs: &[usize]) -> Result<(), String> {
    if degs.is_empty() {
        return Err("masked sum-check: an instance with 0 rounds".into());
    }
    if let Some((j, &d)) = degs.iter().enumerate().find(|&(_, &d)| !(2..=MASK_DEGREE_MAX).contains(&d)) {
        return Err(format!("masked sum-check: round {j} degree {d} outside 2..={MASK_DEGREE_MAX} (no block form)"));
    }
    Ok(())
}

/// Refusal text of a raised block whose core terms cannot be formed (a field not GF(p^3)).
pub const CLOSING_RAISED_REFUSED: &str = "masked sum-check closing: raised block terms need GF(p^3)";

/// The raised block (d' 3..=7) of round challenge `g` at cell `offset` in `C`: the core terms
/// of `masked_port::round_block` (checked by `check_block`), on oracle `oracle`.
pub fn raised_block_terms<C: ChallengeField>(g: C, d: usize, offset: u64, oracle: u32) -> Result<Vec<LinTerm<C>>, String> {
    use crate::goldilocks::Ext;
    if C::DEGREE != 3 || <Ext as ChallengeField>::DEGREE != 3 || d < 3 {
        return Err(CLOSING_RAISED_REFUSED.into());
    }
    let to_c = |x: &Ext| C::from_coords(&x.coords()).ok_or_else(|| CLOSING_RAISED_REFUSED.to_string());
    let ge = Ext::from_coords(&g.coords()).ok_or_else(|| CLOSING_RAISED_REFUSED.to_string())?;
    crate::resident::reduce::masked_port::round_block(ge, d, offset)?
        .iter()
        .map(|t| {
            let point = t.point.iter().map(to_c).collect::<Result<Vec<C>, String>>()?;
            Ok(LinTerm { oracle, offset: t.offset, log_size: t.log_size, point, coef: to_c(&t.coef)? })
        })
        .collect()
}

/// Effective coefficients `[e_0 .. e_d]` of the mask of 1 round from its block cells (d0 D13):
/// `e_e = sum_t cell(e, t) X^t`. `d = 2` reads the 16 cells as [`eff_from_block`] (form D);
/// `d = 3` reads 16 cells, `4 ..= 7` 32 cells. Refused by name: a degree off the table, a cell
/// count that is not the block size.
pub fn eff_from_block_d<C: ChallengeField>(d: usize, cells: &[B]) -> Result<Vec<C>, String> {
    let n = block_cells(d)?;
    if cells.len() != n {
        return Err(format!("mask block: {} cells, degree {d} wants {n}", cells.len()));
    }
    if d == 2 {
        let c: &[B; 16] = cells.try_into().expect("16 cells");
        return Ok(eff_from_block::<C>(c).to_vec());
    }
    let x = C::basis(1);
    (0..=d)
        .map(|e| -> Result<C, String> {
            let mut s = C::zero();
            let mut xp = C::one();
            for t in 0..3 {
                s += C::from_base(cells[cell_in_block(d, e, t)?]) * xp;
                xp = xp * x;
            }
            Ok(s)
        })
        .collect()
}

/// Effective coefficients of 1 round of degree `d` from its `3 (d + 1)` base words `[3 e + t]`
/// (device derivation order, d0 D7): `e_e = sum_t w[3 e + t] X^t`.
pub fn eff_from_words_d<C: ChallengeField>(d: usize, w: &[u64]) -> Result<Vec<C>, String> {
    check_degrees(&[d])?;
    if w.len() != 3 * (d + 1) {
        return Err(format!("mask words: {} words, degree {d} wants {}", w.len(), 3 * (d + 1)));
    }
    let x = C::basis(1);
    Ok((0..=d)
        .map(|e| {
            let mut s = C::zero();
            let mut xp = C::one();
            for t in 0..3 {
                s += C::from_base(B::from(w[3 * e + t])) * xp;
                xp = xp * x;
            }
            s
        })
        .collect())
}

/// 1 masked instance of `k` rounds; round `j` has mask degree `d'_j` (d0 D10 table) and sends
/// `d'_j + 1` values (form FULL) or `d'_j` values (form (b), [`MaskedSc::form_b`]).
pub struct MaskedSc<C: ChallengeField> {
    effs: Vec<Vec<C>>,
    eps: C,
    sprev: C,
    j: usize,
}

impl<C: ChallengeField> MaskedSc<C> {
    /// Every round of degree 2 (today's callers): `effs[j] = [e0, e1, e2]`.
    pub fn new(effs: Vec<[C; 3]>, eps: C) -> Self {
        MaskedSc { effs: effs.into_iter().map(|e| e.to_vec()).collect(), eps, sprev: C::zero(), j: 0 }
    }

    /// Round `j` of degree `degs[j]`, `effs[j]` of length `degs[j] + 1`. Refused by name: a
    /// degree off `2 ..= MASK_DEGREE_MAX`, 0 rounds, a mask length off the table.
    pub fn new_d(degs: &[usize], effs: Vec<Vec<C>>, eps: C) -> Result<Self, String> {
        check_degrees(degs)?;
        if effs.len() != degs.len() {
            return Err(format!("masked sum-check: {} masks for {} rounds", effs.len(), degs.len()));
        }
        if let Some((j, e)) = effs.iter().enumerate().find(|&(j, e)| e.len() != degs[j] + 1) {
            return Err(format!("masked sum-check: mask of round {j} has {} coefficients, degree table wants {}", e.len(), degs[j] + 1));
        }
        Ok(MaskedSc { effs, eps, sprev: C::zero(), j: 0 })
    }

    /// Degree `d'_j` of round `j`.
    pub fn degree(&self, j: usize) -> Option<usize> {
        self.effs.get(j).map(|e| e.len() - 1)
    }

    /// `mu_t = sum_b S(b) = 2^(k-1) sum_j (s_j(0) + s_j(1))` (M1).
    pub fn mu_t(effs: &[[C; 3]]) -> C {
        let k = effs.len();
        effs.iter().fold(C::zero(), |s, e| s + pow2::<C>(k - 1) * (ev(e, C::zero()) + ev(e, C::one())))
    }

    /// [`MaskedSc::mu_t`] for masks of any degree.
    pub fn mu_t_d(effs: &[Vec<C>]) -> C {
        let k = effs.len();
        effs.iter().fold(C::zero(), |s, e| s + pow2::<C>(k - 1) * (ev(e, C::zero()) + ev(e, C::one())))
    }

    /// The masked round message `h_j(0 ..= d'_j)` from the unmasked round values
    /// `g_j(0 ..= d'_j)` (M2 to M3): `d'_j + 1` values. Refused by name: `g` length off
    /// `d'_j + 1`, no round left.
    pub fn round_d(&self, g: &[C]) -> Result<Vec<C>, String> {
        let k = self.effs.len();
        let j = self.j;
        let e = self.effs.get(j).ok_or_else(|| format!("masked sum-check: round {j} of {k} is past the end"))?;
        if g.len() != e.len() {
            return Err(format!("masked sum-check: round {j} got {} values, degree {} wants {}", g.len(), e.len() - 1, e.len()));
        }
        let tail: C = (j + 1..k).fold(C::zero(), |s, q| s + ev(&self.effs[q], C::zero()) + ev(&self.effs[q], C::one()));
        Ok(g.iter()
            .enumerate()
            .map(|(t, &gt)| {
                let tt = C::from_base(B::from(t as u64));
                let mut hv = self.eps * gt + pow2::<C>(k - j - 1) * (self.sprev + ev(e, tt));
                if k - j >= 2 {
                    hv += pow2::<C>(k - j - 2) * tail;
                }
                hv
            })
            .collect())
    }

    /// Form (b) of a message: entry 1 is dropped (`s(1)` follows from the running claim), so
    /// `d'_j` values go on the wire (D12; MREF2 `vals[0] + vals[2:]`). Refused by name: fewer than 3 values.
    pub fn form_b(h: &[C]) -> Result<Vec<C>, String> {
        if h.len() < 3 {
            return Err(format!("masked sum-check form (b): {} values, wants at least 3", h.len()));
        }
        Ok(core::iter::once(h[0]).chain(h[2..].iter().copied()).collect())
    }

    /// The degree 2 round (today's callers). Panics when round `j` is not of degree 2.
    pub fn round(&self, g: [C; 3]) -> [C; 3] {
        let h = self.round_d(&g).expect("masked round of degree 2");
        [h[0], h[1], h[2]]
    }

    /// Bind round `j` at the challenge `r` (after the message is absorbed).
    pub fn fold(&mut self, r: C) {
        self.sprev += ev(&self.effs[self.j], r);
        self.j += 1;
    }

    /// The closing claim of (c2) (11.6 (d) M5): `eps c W~(w(g)) + sum_j <s_j, pw(g_j)> = v`,
    /// terms sorted. `msc_base` is the first cell of the MSC slot of the O_end layout
    /// (8,912,896 at 1x4096, 786,432 at 1x128), `first_round` is the proof-wide index of the instance's first
    /// round, `w_offset` and `w_log` the weight slot of oracle 5, `w_point` the
    /// weight point from the sum-check point `g`, `c` the activation final, `v` the
    /// last masked claim.
    pub fn closing(
        eps: C,
        g: &[C],
        c: C,
        v: C,
        msc_base: u64,
        first_round: u64,
        w_offset: u64,
        w_log: u32,
        w_point: &dyn Fn(&[C]) -> Vec<C>,
    ) -> Option<LinClaim<C>> {
        let mut terms = vec![LinTerm { oracle: ORACLE_MODEL, offset: w_offset, log_size: w_log, point: w_point(g), coef: eps * c }];
        for (j, gj) in g.iter().enumerate() {
            terms.extend(block_terms(*gj, msc_base + BLOCK_CELLS * (first_round + j as u64))?);
        }
        Some(LinClaim { terms, value: v }.canonical())
    }

    /// [`MaskedSc::closing`] for rounds of any degree: `block_offsets[j]` is the absolute first
    /// cell of the block of round `j` (from the slot plan), `degs[j]` its degree. A block of
    /// degree 2 gives the terms of `block_terms`; a raised block the degree-aware terms of
    /// [`raised_block_terms`] on the same oracle (MSCDEG layout).
    pub fn closing_d(
        eps: C,
        g: &[C],
        c: C,
        v: C,
        degs: &[usize],
        block_offsets: &[u64],
        w_offset: u64,
        w_log: u32,
        w_point: &dyn Fn(&[C]) -> Vec<C>,
    ) -> Result<LinClaim<C>, String> {
        check_degrees(degs)?;
        if g.len() != degs.len() || block_offsets.len() != degs.len() {
            return Err(format!("masked sum-check closing: {} challenges, {} degrees, {} offsets", g.len(), degs.len(), block_offsets.len()));
        }
        let mut terms = vec![LinTerm { oracle: ORACLE_MODEL, offset: w_offset, log_size: w_log, point: w_point(g), coef: eps * c }];
        for (j, gj) in g.iter().enumerate() {
            if degs[j] != 2 {
                terms.extend(raised_block_terms(*gj, degs[j], block_offsets[j], ORACLE_BOUNDARY)?);
                continue;
            }
            terms.extend(block_terms(*gj, block_offsets[j]).ok_or_else(|| format!("masked sum-check closing: block terms of round {j} refused"))?);
        }
        Ok(LinClaim { terms, value: v }.canonical())
    }
}

impl<C: ChallengeField> Drop for MaskedSc<C> {
    // The masks are the secret; `eps` and the running claim are public transcript values.
    fn drop(&mut self) {
        for e in self.effs.iter_mut() {
            crate::wipe::scrub_vec(e);
        }
    }
}

/// `msc/mu_t` then `msc/eps` on the port transcript `t` through ZKV's `FsChain` view
/// (lead ruling E-11): the same events the verifier's `verify_instance` reads.
pub fn port_mu_t_eps(t: &mut crate::transcript::Transcript, mu_t: crate::goldilocks::Ext) -> crate::goldilocks::Ext {
    use crate::fasr_next::fs::absorb_ext;
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T};
    let mut v = crate::fasr_next::tview::TView::new(t);
    absorb_ext(&mut v, MSC_MU_T, &[mu_t]);
    <crate::goldilocks::Ext as ChallengeField>::challenge(&mut v, MSC_EPS)
}

/// 1 masked round on `t` through the view (form (b): `s(0)` and `s(2)`), then its challenge.
pub fn port_round_challenge(t: &mut crate::transcript::Transcript, h: &[crate::goldilocks::Ext; 3]) -> crate::goldilocks::Ext {
    use crate::fasr_next::fs::absorb_ext;
    use crate::fasr_next::tags::{SC_CH, SC_ROUND};
    let mut v = crate::fasr_next::tview::TView::new(t);
    absorb_ext(&mut v, SC_ROUND, &[h[0], h[2]]);
    <crate::goldilocks::Ext as ChallengeField>::challenge(&mut v, SC_CH)
}

/// Largest mask degree with a block form (d0 D13: 4 to 7 share the 32-cell form).
pub const MASK_DEGREE_MAX: usize = 7;

/// Label of 1 MSC mask cell: `"fasr.sc.mask.v1\0" || u32 space || u32 instance || u64 c`
/// (d0 D7). Space 0 is O_end; `1 + l` is the layer-l slot. `c` is `mask_counter`.
pub fn mask_label_in(space: u32, inst: u32, c: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(b"fasr.sc.mask.v1\0");
    l[16..20].copy_from_slice(&space.to_le_bytes());
    l[20..24].copy_from_slice(&inst.to_le_bytes());
    l[24..].copy_from_slice(&c.to_le_bytes());
    l
}

/// Label of 1 MSC mask cell of space 0, `c = 3 (j (d' + 1) + e) + t` at every `d' = 2`
/// (spec 11.6 (d); CPU reference of the device kernel).
pub fn mask_label(inst: u32, c: u64) -> [u8; 32] {
    mask_label_in(0, inst, c)
}

/// 1 mask value: the keyed hash of the label as a LE u256 mod p.
pub fn mask_value_in(seed: &[u8; 32], space: u32, inst: u32, c: u64) -> u64 {
    let h = blake3::keyed_hash(seed, &mask_label_in(space, inst, c));
    let p = 18_446_744_069_414_584_321u128;
    h.as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

pub fn mask_value(seed: &[u8; 32], inst: u32, c: u64) -> u64 {
    mask_value_in(seed, 0, inst, c)
}

/// The per-round mask degrees `d'_j` of 1 unit (d0 v3 D10, D11): `d` for every round but the
/// coordinates `raised_ts` (1 per masked atom, in atom order), which get `d + 1`. The table is a
/// function of the class and the schedule only (R-SC2). Refused by name: `k == 0`, `d < 2`, a
/// coordinate outside the `k` rounds (fewer coordinates than atoms), the same coordinate for two
/// atoms, `d' > 7`.
pub fn degree_table(d: usize, k: usize, raised_ts: &[usize]) -> Result<Vec<usize>, String> {
    if k == 0 {
        return Err("mask degree table: a unit with 0 rounds".into());
    }
    if d < 2 {
        return Err(format!("mask degree table: round degree {d} below 2"));
    }
    let mut v = vec![d; k];
    let mut hit = vec![false; k];
    for &t in raised_ts {
        if t >= k {
            return Err(format!("mask degree table: raised round {t} outside {k} rounds"));
        }
        if hit[t] {
            return Err(format!("mask degree table: round {t} raised by two atoms"));
        }
        hit[t] = true;
        v[t] = d + 1;
    }
    if let Some(&m) = v.iter().find(|&&x| x > MASK_DEGREE_MAX) {
        return Err(format!("mask degree table: degree {m} has no block form (max {MASK_DEGREE_MAX})"));
    }
    Ok(v)
}

/// A group of masked atoms that shares 1 raised round (d0 v4 D10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskGroup {
    /// 1 masked atom: raise of `+1` (`e_a = 1`).
    Atom,
    /// The children p and q of an FT level on 1 coordinate (terms p'q' and q'q'): raise `+2`.
    FtLevel,
}

/// Coordinate of group `g` in a unit of `k` rounds: `t_g = r_(k-1-g)`, counted from the last
/// fresh coordinate (d0 v4 D10, so a front-padded block never takes a pad coordinate). Refused
/// by name: fewer coordinates than groups (R2).
pub fn group_coord(k: usize, g: usize) -> Result<usize, String> {
    if g >= k {
        return Err(format!("mask degree table: group {g} has no fresh coordinate in {k} rounds"));
    }
    Ok(k - 1 - g)
}

/// Refusal text of a masked coordinate that is a pad coordinate (d0 v5 D10, R2; name PROPOSED in
/// E-25 r2).
pub const R2_NOT_LIVE: &str = "masked coordinate not live";

/// Coordinates of `groups` groups in a block of `n` coordinates whose first `pad` are front pad
/// (dead). Refused by name when a group lands on a dead coordinate: "masked coordinate not live
/// (R2): t_g = {t}" (d0 v5 D10).
pub fn group_coords_live(n: usize, pad: usize, groups: usize) -> Result<Vec<usize>, String> {
    (0..groups)
        .map(|g| {
            let t = group_coord(n, g)?;
            if t < pad {
                return Err(format!("{R2_NOT_LIVE} (R2): t_g = {t}"));
            }
            Ok(t)
        })
        .collect()
}

/// Coordinates of the atoms of a batch of blocks over `n` coordinates (d0 v5 D10): `blocks[b] =
/// (n_b, atoms)` in batch order, atoms numbered block-major, `g` global, `t_g = n - 1 - g`; atom
/// `g` of block `b` is live iff `g <= n_b - 1`. Blocks must go in ascending `n_b` (most padded
/// first); another order puts atoms on pad coordinates and is refused by `R2_NOT_LIVE`.
pub fn batched_group_coords(n: usize, blocks: &[(usize, usize)]) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for (b, &(n_b, atoms)) in blocks.iter().enumerate() {
        if n_b > n {
            return Err(format!("mask degree table: block {b} of {n_b} coordinates above {n}"));
        }
        for _ in 0..atoms {
            let g = out.len();
            let t = group_coord(n, g)?;
            if t < n - n_b {
                return Err(format!("{R2_NOT_LIVE} (R2): t_g = {t}, block {b}, g = {g}"));
            }
            out.push(t);
        }
    }
    Ok(out)
}

/// The per-round degrees `d'_j` of 1 unit under v4 D10: group `g` raises round `k-1-g` by its
/// class (`Atom` +1, `FtLevel` +2: `d'_t = 4` at `d_t = 2`). Refused by name as `degree_table`,
/// and an FT level on a round with `d != 2`.
pub fn degree_table_groups(d: usize, k: usize, groups: &[MaskGroup]) -> Result<Vec<usize>, String> {
    if k == 0 {
        return Err("mask degree table: a unit with 0 rounds".into());
    }
    if d < 2 {
        return Err(format!("mask degree table: round degree {d} below 2"));
    }
    let mut v = vec![d; k];
    for (g, &kind) in groups.iter().enumerate() {
        let t = group_coord(k, g)?;
        v[t] = match kind {
            MaskGroup::Atom => d + 1,
            MaskGroup::FtLevel if d == 2 => 4,
            MaskGroup::FtLevel => {
                return Err(format!("mask degree table: FT level on a round of degree {d}, wants 2"))
            }
        };
    }
    if let Some(&m) = v.iter().find(|&&x| x > MASK_DEGREE_MAX) {
        return Err(format!("mask degree table: degree {m} has no block form (max {MASK_DEGREE_MAX})"));
    }
    Ok(v)
}

/// `D_j = sum over i < j of (d'_i + 1)`: the coefficient index where round `j` starts (d0 D7).
pub fn coeff_start(degs: &[usize], j: usize) -> u64 {
    degs[..j].iter().map(|&d| d as u64 + 1).sum()
}

/// Counter `c = 3 (D_j + e) + t` of coefficient `e`, coordinate `t` of round `j` (d0 D7).
/// Refused by name: `j` outside the table, `e > d'_j`, `t > 2`.
pub fn mask_counter(degs: &[usize], j: usize, e: usize, t: usize) -> Result<u64, String> {
    let d = *degs.get(j).ok_or_else(|| format!("mask counter: round {j} outside {} rounds", degs.len()))?;
    if e > d {
        return Err(format!("mask counter: coefficient {e} above degree {d}"));
    }
    if t > 2 {
        return Err(format!("mask counter: coordinate {t} above 2"));
    }
    Ok(3 * (coeff_start(degs, j) + e as u64) + t as u64)
}

/// Cells of 1 round block (d0 D13): 16 up to degree 3, 32 for 4 to 7.
pub fn block_cells(d: usize) -> Result<usize, String> {
    match d {
        2 | 3 => Ok(16),
        4..=7 => Ok(32),
        _ => Err(format!("mask block: degree {d} has no block form")),
    }
}

/// Cell index inside the block of coefficient `e`, coordinate `t` (d0 D13): degree 2 is form D,
/// `pos = (0, 1, 3)`, t bits 2 and 3; degree 3 `pos = e` with the same t bits; 4 to 7
/// `pos = e`, t bits 3 and 4. Refused by name: `e > d`, `t > 2`, degree off the table.
pub fn cell_in_block(d: usize, e: usize, t: usize) -> Result<usize, String> {
    block_cells(d)?;
    if e > d {
        return Err(format!("mask block: coefficient {e} above degree {d}"));
    }
    if t > 2 {
        return Err(format!("mask block: coordinate {t} above 2"));
    }
    Ok(match d {
        2 => [0, 1, 3][e] + 4 * t,
        3 => e + 4 * t,
        _ => e + 8 * t,
    })
}

/// Degree of the masks and of the round messages (spec 11.6 (d)).
pub const DEGREE: usize = MASK_DEGREE;
