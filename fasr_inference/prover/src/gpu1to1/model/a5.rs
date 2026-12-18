//! A5: ungated host model. It shares no code with the pin oracle
//! except the zr transcript helpers (`absorb_eval_claims`,
//! `slot_layout`, `slot_collapse`, `slot_collapsed_point`) and the host
//! sum-check `sumcheck_ext::prove_ext`. The hooks use these bodies as their
//! host resume source. The laptop test compares them with the pin.
//!
//! Every refusal is an `Err` decided before any transcript write, so a hook
//! can return `None` and let the pin body panic with its own message.

use crate::goldilocks::challenge_goldilocks2;
use crate::gpu1to1::core::{B, E};
use crate::matmul::EvalClaim;
use crate::resident::reduce::BatchClaimsProof;
use crate::stark::attn::ext::BatchTwoProofExt;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use rayon::prelude::*;
use zkml_reduction::stark::attn::ext::{
    absorb_eval_claims, slot_collapse, slot_collapsed_point, slot_layout, SlotLayout,
};

/// Why the model refuses an input (the pin panics on each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    NoClaims,
    SlotVars,
    FLen,
    Arity,
    SlotBit,
    Layout,
    ExtraLen,
}

/// `x` as `c0 + 0 X`.
pub fn lift_b(x: B) -> E {
    crate::goldilocks::lift(x)
}

/// `eq(z, i)` for every `i`; bit `j` of `i` is `z[j]` (LE), by doubling.
pub fn eq_table(z: &[E]) -> Vec<E> {
    let mut v = Vec::with_capacity(1usize << z.len());
    v.push(E::one());
    for &zj in z {
        let h = v.len();
        let om = E::one() - zj;
        v.resize(2 * h, E::zero());
        let (lo, hi) = v.split_at_mut(h);
        lo.par_iter_mut().zip(hi.par_iter_mut()).for_each(|(a, b)| {
            *b = *a * zj;
            *a *= om;
        });
    }
    v
}

/// `[1, a, a^2, ..]`, `m` entries.
pub fn powers(alpha: E, m: usize) -> Vec<E> {
    let mut out = Vec::with_capacity(m);
    let mut p = E::one();
    for _ in 0..m {
        out.push(p);
        p *= alpha;
    }
    out
}

pub fn axpy_at(w: &mut [E], off: usize, c: E, eq: &[E]) {
    w[off..off + eq.len()].par_iter_mut().zip(eq.par_iter()).for_each(|(d, &e)| *d += c * e);
}

/// Exact boolean point: every coordinate is `0` or `1` with `c1 = 0`.
pub fn is_boolean(z: &[E]) -> bool {
    z.iter().all(|c| c.is_zero() || c.is_one())
}

/// Little-endian index of a boolean point.
pub fn bool_index(z: &[E]) -> usize {
    z.iter().enumerate().fold(0, |i, (j, c)| if c.is_one() { i | (1 << j) } else { i })
}

/// The slot of each claim of a slot batch, and the prefix length. Checks the
/// pin asserts of `prove_batch_slots_ext` in the pin order.
pub fn slot_plan(f_len: usize, n_vars: usize, n_slot_vars: usize, claims: &[EvalClaim<E>]) -> Result<Vec<usize>, Why> {
    if claims.is_empty() {
        return Err(Why::NoClaims);
    }
    if n_slot_vars > n_vars {
        return Err(Why::SlotVars);
    }
    if n_vars >= usize::BITS as usize || f_len != 1usize << n_vars {
        return Err(Why::FLen);
    }
    let lo = n_vars - n_slot_vars;
    let mut slots = Vec::with_capacity(claims.len());
    for c in claims {
        if c.point.len() != n_vars {
            return Err(Why::Arity);
        }
        let mut s = 0usize;
        for (j, z) in c.point[lo..].iter().enumerate() {
            if z.is_one() {
                s |= 1 << j;
            } else if !z.is_zero() {
                return Err(Why::SlotBit);
            }
        }
        slots.push(s);
    }
    Ok(slots)
}

pub fn slot_w(n_vars: usize, n_slot_vars: usize, claims: &[EvalClaim<E>], slots: &[usize], alpha: E) -> Vec<E> {
    let lo = n_vars - n_slot_vars;
    let sl = 1usize << lo;
    let mut w = vec![E::zero(); 1usize << n_vars];
    let mut last: Option<(&[E], Vec<E>)> = None;
    for ((c, &s), pw) in claims.iter().zip(slots).zip(powers(alpha, claims.len())) {
        let pre = &c.point[..lo];
        if last.as_ref().map_or(true, |(p, _)| *p != pre) {
            last = Some((pre, eq_table(pre)));
        }
        if let Some((_, eq)) = &last {
            axpy_at(&mut w, s * sl, pw, eq);
        }
    }
    w
}

/// Checks of `batch_claims` and `rlc_eq_resident`, pin order.
pub fn claims_plan(buf_len: usize, n_vars: usize, claims: &[EvalClaim<E>]) -> Result<(), Why> {
    if claims.is_empty() {
        return Err(Why::NoClaims);
    }
    if n_vars >= usize::BITS as usize || buf_len != 1usize << n_vars {
        return Err(Why::FLen);
    }
    if claims.iter().any(|c| c.point.len() != n_vars) {
        return Err(Why::Arity);
    }
    Ok(())
}

/// The boolean claims summed per index: `(index, sum of alpha^j)`, sorted.
pub fn bool_scatter(claims: &[EvalClaim<E>], pw: &[E]) -> Vec<(usize, E)> {
    let mut m = std::collections::BTreeMap::<usize, E>::new();
    for (c, &p) in claims.iter().zip(pw) {
        if is_boolean(&c.point) {
            *m.entry(bool_index(&c.point)).or_insert_with(E::zero) += p;
        }
    }
    m.into_iter().collect()
}

/// The `batch_claims` weight `sum_j alpha^j eq(z_j)`.
pub fn rlc_w(n_vars: usize, claims: &[EvalClaim<E>], alpha: E) -> Vec<E> {
    let pw = powers(alpha, claims.len());
    let mut w = vec![E::zero(); 1usize << n_vars];
    for (i, v) in bool_scatter(claims, &pw) {
        w[i] += v;
    }
    for (c, &p) in claims.iter().zip(&pw) {
        if !is_boolean(&c.point) {
            axpy_at(&mut w, 0, p, &eq_table(&c.point));
        }
    }
    w
}

/// The `(k, s)` holes of a layout, row-major: point `k`, slot `s` unnamed.
pub fn hole_list(layout: &SlotLayout, n_slot_vars: usize) -> Vec<(usize, usize)> {
    let ns = 1usize << n_slot_vars;
    (0..layout.points.len())
        .flat_map(|k| (0..ns).map(move |s| (k, s)))
        .filter(|&(k, s)| layout.known[k * ns + s].is_none())
        .collect()
}

pub fn dot_b(eq: &[E], col: &[B]) -> E {
    eq.par_iter().zip(col.par_iter()).map(|(&e, &x)| e * lift_b(x)).reduce(E::zero, |a, b| a + b)
}

/// The hole values (`extra`): a slot with no column is zero.
pub fn holes(eqs: &[Vec<E>], cols: &[&[B]], list: &[(usize, usize)]) -> Vec<E> {
    list.iter().map(|&(k, s)| cols.get(s).map_or(E::zero(), |c| dot_b(&eqs[k], c))).collect()
}

pub fn collapse_g(cols: &[&[B]], er: &[E], len: usize) -> Vec<E> {
    (0..len)
        .into_par_iter()
        .map(|i| cols.iter().zip(er).fold(E::zero(), |a, (c, &e)| a + e * lift_b(c[i])))
        .collect()
}

pub fn collapsed_w(eqs: &[Vec<E>], alpha: E, len: usize) -> Vec<E> {
    let mut w = vec![E::zero(); len];
    for (eq, p) in eqs.iter().zip(powers(alpha, eqs.len())) {
        axpy_at(&mut w, 0, p, eq);
    }
    w
}

/// Host twin of `prove_batch_slots_ext`.
pub fn batch_slots(
    f: &[B],
    n_vars: usize,
    n_slot_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, BatchTwoProofExt), Why> {
    let slots = slot_plan(f.len(), n_vars, n_slot_vars, claims)?;
    absorb_eval_claims(t, claims);
    let alpha = challenge_goldilocks2(t);
    let w = slot_w(n_vars, n_slot_vars, claims, &slots, alpha);
    let fe: Vec<E> = f.par_iter().map(|&x| lift_b(x)).collect();
    let (_s, sumcheck, point, _wf, f_final) = crate::sumcheck_ext::prove_ext(&w, &fe, t);
    Ok((EvalClaim { point, value: f_final }, BatchTwoProofExt { sumcheck, f_final }))
}

/// Host twin of `batch_claims` over the host values of `buf`.
pub fn batch_claims(
    buf: &[B],
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, BatchClaimsProof), Why> {
    claims_plan(buf.len(), n_vars, claims)?;
    absorb_eval_claims(t, claims);
    let alpha = challenge_goldilocks2(t);
    let w = rlc_w(n_vars, claims, alpha);
    let fe: Vec<E> = buf.par_iter().map(|&x| lift_b(x)).collect();
    let (_s, sumcheck, point, _wf, g_final) = crate::sumcheck_ext::prove_ext(&w, &fe, t);
    Ok((EvalClaim { point, value: g_final }, BatchClaimsProof { sumcheck, f_final: g_final, masked: None }))
}

/// Host twin of `prove_batch_slots_collapsed_ext` (after its shape assert).
#[allow(clippy::type_complexity)]
pub fn batch_slots_collapsed(
    cols: &[&[B]],
    n: usize,
    n_slot_vars: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, BatchTwoProofExt, Vec<E>), Why> {
    let layout = slot_layout(n, n_slot_vars, cols.len(), nv, claims).ok_or(Why::Layout)?;
    let len = 1usize << n;
    let eqs: Vec<Vec<E>> = layout.points.iter().map(|z| eq_table(z)).collect();
    let extra = holes(&eqs, cols, &hole_list(&layout, n_slot_vars));
    let (rho, collapsed) = slot_collapse(t, claims, &layout, n_slot_vars, &extra).ok_or(Why::ExtraLen)?;
    let g = collapse_g(cols, &eq_table(&rho), len);
    absorb_eval_claims(t, &collapsed);
    let alpha = challenge_goldilocks2(t);
    let w = collapsed_w(&eqs, alpha, len);
    drop(eqs);
    let (_s, sumcheck, p, _wf, f_final) = crate::sumcheck_ext::prove_ext(&w, &g, t);
    Ok((EvalClaim { point: slot_collapsed_point(&p, &rho, nv), value: f_final }, BatchTwoProofExt { sumcheck, f_final }, extra))
}
