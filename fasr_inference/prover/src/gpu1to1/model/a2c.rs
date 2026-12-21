//! A2C: ungated host model. Plain `u64` arithmetic mod p on
//! canonical limbs, no arkworks and no call into the pin. It shares no code
//! with the pin oracle; the laptop test compares the two.

use crate::committed_cast_lean::Slot;
use std::collections::BTreeMap;

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// GF(p^2) as canonical `(c0, c1)`.
pub type Ext = [u64; 2];

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

/// The slot tag of `s`: 0 for `Fold`, else 1 + the index of its width.
/// `None` where the pin's `slot_tag` would panic (width not registered).
pub fn tag_of(widths: &[u32], s: Slot) -> Option<u64> {
    match s {
        Slot::Fold => Some(0),
        Slot::Range(_, b) | Slot::Pad(b) => widths.iter().position(|&x| x == b).map(|i| 1 + i as u64),
    }
}

pub fn wvals_model(
    cols: &[Vec<u64>],
    lambda: u64,
    mu: u64,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
) -> Option<Vec<u64>> {
    const COL_A: usize = 1;
    const COL_Q: usize = 2;
    let mut out = Vec::with_capacity(sl.len() * n);
    for &s in sl {
        let tag = mul(mu, tag_of(widths, s)?);
        match s {
            Slot::Fold => {
                let (a, q) = (cols.get(COL_A)?, cols.get(COL_Q)?);
                if a.len() < n || q.len() < n {
                    return None;
                }
                for i in 0..n {
                    out.push(add(a[i], mul(lambda, q[i])));
                }
            }
            Slot::Range(c, _) => {
                let col = cols.get(c)?;
                if col.len() < n {
                    return None;
                }
                for &v in &col[..n] {
                    out.push(add(v, tag));
                }
            }
            Slot::Pad(_) => out.extend(std::iter::repeat_n(tag, n)),
        }
    }
    Some(out)
}

/// Multiplicity of each table position among `w`. A value at several
/// positions counts at its LAST position only; a `w` value in no position
/// gives `None` (the pin's `multiplicities_ext` contract).
pub fn mult_model(w: &[Ext], table: &[Ext]) -> Option<Vec<u64>> {
    let mut last: BTreeMap<Ext, usize> = BTreeMap::new();
    for (j, &t) in table.iter().enumerate() {
        last.insert(t, j);
    }
    let mut m = vec![0u64; table.len()];
    for v in w {
        m[*last.get(v)?] += 1;
    }
    Some(m)
}

// ---------------------------------------------------------------------------
// Phase 3: the MLP gate LogUp (`prove_logup_virtual_ext_hiding`), GF(p^2) only.
// The arithmetic is plain `u64`; the transcript, commit and open calls are the
// pin's, in the pin's order.
// ---------------------------------------------------------------------------

#[cfg(not(feature = "field_k3"))]
use crate::gpu1to1::model::a6::{eadd, emul, eq_model, esub, sc2_model, sub, Sc2Model};
#[cfg(not(feature = "field_k3"))]
use crate::transcript::Transcript;

#[cfg(not(feature = "field_k3"))]
fn pow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mul(r, a);
        }
        a = mul(a, a);
        e >>= 1;
    }
    r
}

#[cfg(not(feature = "field_k3"))]
/// Inverse in GF(p^2) by the norm: `(a0 - a1 X) / (a0^2 - 7 a1^2)`.
pub fn einv(a: Ext) -> Option<Ext> {
    let d = sub(mul(a[0], a[0]), mul(7, mul(a[1], a[1])));
    if d == 0 {
        return None;
    }
    let di = pow(d, P - 2);
    Some([mul(a[0], di), mul(sub(0, a[1]), di)])
}

#[cfg(not(feature = "field_k3"))]

pub fn batch_inverse_model(v: &[Ext]) -> Option<Vec<Ext>> {
    let mut prefix = Vec::with_capacity(v.len());
    let mut acc = [1u64, 0];
    for &x in v {
        acc = emul(acc, x);
        prefix.push(acc);
    }
    let mut inv = einv(acc)?;
    let mut out = vec![[0u64, 0]; v.len()];
    for i in (0..v.len()).rev() {
        out[i] = if i == 0 { inv } else { emul(inv, prefix[i - 1]) };
        inv = emul(inv, v[i]);
    }
    Some(out)
}

#[cfg(not(feature = "field_k3"))]
/// `s = sum_j m_j / (alpha - t_j)` over the hit rows only.
pub fn rhs_sum_model(alpha: Ext, table: &[Ext], m: &[u64]) -> Option<Ext> {
    if m.len() != table.len() {
        return None;
    }
    let hits: Vec<usize> = (0..m.len()).filter(|&j| m[j] != 0).collect();
    let dens: Vec<Ext> = hits.iter().map(|&j| esub(alpha, table[j])).collect();
    let invs = batch_inverse_model(&dens)?;
    Some(hits.iter().zip(&invs).fold([0, 0], |s, (&j, &iv)| eadd(s, emul([m[j] % P, 0], iv))))
}

#[cfg(not(feature = "field_k3"))]
/// The two limbs of `h`, each zero-extended to `2^nv`.
pub fn split_extend_model(h: &[Ext], nv: usize) -> (Vec<u64>, Vec<u64>) {
    let mut h0: Vec<u64> = h.iter().map(|x| x[0]).collect();
    let mut h1: Vec<u64> = h.iter().map(|x| x[1]).collect();
    h0.resize(1usize << nv, 0);
    h1.resize(1usize << nv, 0);
    (h0, h1)
}

#[cfg(not(feature = "field_k3"))]
/// One degree-3 sum-check transcript of `sum f g h`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sc3Model {
    pub sum: Ext,
    pub round_polys: Vec<[Ext; 4]>,
    pub point: Vec<Ext>,
    pub finals: [Ext; 3],
}

#[cfg(not(feature = "field_k3"))]
/// The degree-3 product sum-check (evaluations at 0..3, LSB pairs first).
/// `n = 0` gives sum 0 and the inputs as finals, as the pin's `prove3_ext`.
pub fn sc3_model(f: &[Ext], g: &[Ext], h: &[Ext], t: &mut Transcript) -> Option<Sc3Model> {
    if f.len() != g.len() || f.len() != h.len() || !f.len().is_power_of_two() {
        return None;
    }
    let n = f.len().trailing_zeros() as usize;
    let mut cols = [f.to_vec(), g.to_vec(), h.to_vec()];
    let (mut round_polys, mut point) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut sum = [0u64, 0];
    for round in 0..n {
        let mut s = [[0u64, 0]; 4];
        for k in 0..cols[0].len() / 2 {
            let mut ev = [[[0u64, 0]; 4]; 3];
            for (c, col) in cols.iter().enumerate() {
                let (x0, x1) = (col[2 * k], col[2 * k + 1]);
                let d = esub(x1, x0);
                ev[c][0] = x0;
                ev[c][1] = x1;
                ev[c][2] = eadd(x1, d);
                ev[c][3] = eadd(ev[c][2], d);
            }
            for x in 0..4 {
                s[x] = eadd(s[x], emul(emul(ev[0][x], ev[1][x]), ev[2][x]));
            }
        }
        if round == 0 {
            sum = eadd(s[0], s[1]);
        }
        let limbs: Vec<crate::goldilocks::Goldilocks> =
            s.iter().flat_map(|x| [gl(x[0]), gl(x[1])]).collect();
        t.absorb_field_elements(&limbs);
        let r = ext_of(crate::goldilocks::challenge_goldilocks2(t));
        round_polys.push(s);
        point.push(r);
        for col in cols.iter_mut() {
            *col = (0..col.len() / 2).map(|k| eadd(col[2 * k], emul(r, esub(col[2 * k + 1], col[2 * k])))).collect();
        }
    }
    Some(Sc3Model { sum, round_polys, point, finals: [cols[0][0], cols[1][0], cols[2][0]] })
}

#[cfg(not(feature = "field_k3"))]
pub(crate) fn gl(x: u64) -> crate::goldilocks::Goldilocks {
    crate::spec_gl::from_u64(x)
}
#[cfg(not(feature = "field_k3"))]
pub(crate) fn e_of(x: Ext) -> crate::goldilocks::Ext {
    crate::goldilocks::Ext::new(gl(x[0]), gl(x[1]))
}
#[cfg(not(feature = "field_k3"))]
pub(crate) fn ext_of(x: crate::goldilocks::Ext) -> Ext {
    [crate::spec_gl::to_u64(x.c0), crate::spec_gl::to_u64(x.c1)]
}

#[cfg(not(feature = "field_k3"))]
/// Everything of the LogUp that is not a commit, an open or the claim object:
/// the host data a twin step falls back to.
#[derive(Clone, Debug)]
pub struct LogupCore {
    pub m: Vec<u64>,
    pub alpha: Ext,
    pub g: Vec<Ext>,
    pub h: Vec<Ext>,
    pub e: usize,
    pub sc_a: Sc2Model,
    pub tau: Vec<Ext>,
    pub sc_b: Sc3Model,
}

#[cfg(not(feature = "field_k3"))]
/// Twin of the pin's `prove_logup_virtual_ext_hiding`. `None` exactly where
/// the pin returns `None`; panics where the pin panics (a zero in `g`).
#[allow(clippy::type_complexity)]
pub fn logup_model(
    w: &[crate::goldilocks::Ext],
    table: &[crate::goldilocks::Ext],
    pcs: &crate::hash_pcs::LigeroPcs,
    t: &mut Transcript,
    hide: bool,
) -> Option<(zkml_reduction::committed_cast_logup::LogupInstVirtual, Vec<crate::goldilocks::Ext>, LogupCore)> {
    use crate::goldilocks::Goldilocks as B;
    use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve};
    use crate::sumcheck_ext::{Sumcheck3ExtProof, SumcheckExtProof};
    use zkml_reduction::committed_cast_logup::{
        absorb_logup_public_ext, helper_pad_vars, zero_extended, LogupInstVirtual,
    };
    let n = w.len().trailing_zeros() as usize;
    if 1usize << n != w.len() {
        return None;
    }
    let wc: Vec<Ext> = w.iter().map(|&x| ext_of(x)).collect();
    let tc: Vec<Ext> = table.iter().map(|&x| ext_of(x)).collect();
    let m = mult_model(&wc, &tc)?;
    absorb_logup_public_ext(t, table, &m);
    let alpha = ext_of(crate::goldilocks::challenge_goldilocks2(t));
    let g: Vec<Ext> = wc.iter().map(|&x| esub(alpha, x)).collect();
    let h = batch_inverse_model(&g).expect("alpha != w_i whp");
    rhs_sum_model(alpha, &tc, &m)?;
    let e = helper_pad_vars(n, pcs.queries, hide);
    let nv = n + e;
    let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
    let (h0, h1) = split_extend_model(&h, nv);
    let commit = |c: Vec<u64>| {
        let col: Vec<B> = c.into_iter().map(gl).collect();
        MultilinearPcs::<B>::commit_owned_with_pad(pcs, col, nv, Some(pad))
    };
    let (h0_prover, h0_comm) = commit(h0);
    let (h1_prover, h1_comm) = commit(h1);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, t);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, t);
    let sc_a = sc2_model(&h, &vec![[1, 0]; w.len()], t)?;
    let tau: Vec<Ext> = (0..n).map(|_| ext_of(crate::goldilocks::challenge_goldilocks2(t))).collect();
    let sc_b = sc3_model(&eq_model(&tau), &h, &g, t)?;
    let pt = |p: &[Ext]| -> Vec<crate::goldilocks::Ext> { p.iter().map(|&x| e_of(x)).collect() };
    let (pt_a, pt_b) = (pt(&sc_a.point), pt(&sc_b.point));
    let (xa, xb) = (zero_extended(&pt_a, e), zero_extended(&pt_b, e));
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &xa, t);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &xa, t);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &xb, t);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &xb, t);
    let inst = LogupInstVirtual {
        multiplicities: m.clone(),
        h0_comm,
        h1_comm,
        sc_a: SumcheckExtProof {
            round_polys: sc_a.round_polys.iter().map(|r| [e_of(r[0]), e_of(r[1]), e_of(r[2])]).collect(),
        },
        sc_b: Sumcheck3ExtProof {
            round_polys: sc_b.round_polys.iter().map(|r| [e_of(r[0]), e_of(r[1]), e_of(r[2]), e_of(r[3])]).collect(),
        },
        h0_a,
        h1_a,
        h0_a_proof,
        h1_a_proof,
        h0_b,
        h1_b,
        h0_b_proof,
        h1_b_proof,
    };
    Some((inst, pt_b, LogupCore { m, alpha, g, h, e, sc_a, tau, sc_b }))
}

// The mult and LogUp models are GF(p^2) only (`Ext = [u64; 2]`).
