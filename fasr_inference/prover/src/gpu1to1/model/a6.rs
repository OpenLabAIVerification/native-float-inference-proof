//! A6: ungated host model. Plain `u64` arithmetic mod p on canonical limbs for
//! the operands and the sum-check rounds; only the transcript calls
//! (`absorb_ext`, `challenge_goldilocks2`, the row-scale absorbs) are the
//! pin's. The laptop test compares each twin with the pin.

use crate::gpu1to1::model::a2c::{add, mul, P};
use crate::transcript::Transcript;

/// The build's extension, `EXT_D` canonical limbs: GF(p^2) = Fp[X]/(X^2 - 7),
/// or GF(p^3) = Fp[X]/(X^3 - 7) under field_k3.
pub type Ext = crate::gpu1to1::core::S;

const NR: u64 = 7;
const D: usize = crate::gpu1to1::core::EXT_D;
/// The zero element.
pub const ZERO: Ext = [0; D];

#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { (a as u128 + P as u128 - b as u128) as u64 }
}
#[inline]
pub fn eadd(a: Ext, b: Ext) -> Ext {
    std::array::from_fn(|i| add(a[i], b[i]))
}
#[inline]
pub fn esub(a: Ext, b: Ext) -> Ext {
    std::array::from_fn(|i| sub(a[i], b[i]))
}
/// Schoolbook product mod `X^D - 7`.
#[inline]
pub fn emul(a: Ext, b: Ext) -> Ext {
    let mut o = ZERO;
    for i in 0..D {
        for j in 0..D {
            let t = mul(a[i], b[j]);
            if i + j < D { o[i + j] = add(o[i + j], t) } else { o[i + j - D] = add(o[i + j - D], mul(NR, t)) }
        }
    }
    o
}
#[inline]
pub fn lift(x: u64) -> Ext {
    let mut o = ZERO;
    o[0] = x;
    o
}

/// `eq(z, i)` for every index `i`, bit `k` of `i` against `z[k]`.
pub fn eq_model(z: &[Ext]) -> Vec<Ext> {
    let mut v = vec![lift(1); 1usize << z.len()];
    let mut len = 1usize;
    for &zi in z {
        let om = esub(lift(1), zi);
        for i in (0..len).rev() {
            let e = v[i];
            v[len + i] = emul(e, zi);
            v[i] = emul(e, om);
        }
        len *= 2;
    }
    v
}

pub fn restrict_model(m: &[u64], eq: &[Ext], rows: usize, cols: usize, collapse_rows: bool) -> Vec<Ext> {
    if collapse_rows {
        (0..cols)
            .map(|c| (0..rows).fold(ZERO, |acc, r| eadd(acc, emul(eq[r], lift(m[r * cols + c])))))
            .collect()
    } else {
        (0..rows)
            .map(|r| (0..cols).fold(ZERO, |acc, c| eadd(acc, emul(eq[c], lift(m[r * cols + c])))))
            .collect()
    }
}

fn to_e(x: Ext) -> crate::goldilocks::Ext {
    crate::gpu1to1::core::e_of_limbs(&x)
}
fn from_e(x: crate::goldilocks::Ext) -> Ext {
    crate::gpu1to1::core::e_limbs(&x)
}

/// One degree-2 sum-check transcript of `sum f g`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sc2Model {
    pub sum: Ext,
    pub round_polys: Vec<[Ext; 3]>,
    pub point: Vec<Ext>,
    pub f_final: Ext,
    pub g_final: Ext,
}

/// The degree-2 product sum-check (evaluations at 0, 1, 2 per round, LSB
/// pairs first). `n = 0` gives `f[0] g[0]` and no rounds.
pub fn sc2_model(f: &[Ext], g: &[Ext], t: &mut Transcript) -> Option<Sc2Model> {
    if f.len() != g.len() || !f.len().is_power_of_two() {
        return None;
    }
    let n = f.len().trailing_zeros() as usize;
    let (mut fe, mut ge) = (f.to_vec(), g.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut sum = emul(f[0], g[0]);
    for round in 0..n {
        let half = fe.len() / 2;
        let mut s = [ZERO; 3];
        for k in 0..half {
            let (f0, f1, g0, g1) = (fe[2 * k], fe[2 * k + 1], ge[2 * k], ge[2 * k + 1]);
            s[0] = eadd(s[0], emul(f0, g0));
            s[1] = eadd(s[1], emul(f1, g1));
            let f2 = esub(eadd(f1, f1), f0);
            let g2 = esub(eadd(g1, g1), g0);
            s[2] = eadd(s[2], emul(f2, g2));
        }
        if round == 0 {
            sum = eadd(s[0], s[1]);
        }
        zkml_reduction::sumcheck_form_b::absorb_round3(t, &[to_e(s[0]), to_e(s[1]), to_e(s[2])]);
        let r = from_e(crate::goldilocks::challenge_goldilocks2(t));
        round_polys.push(s);
        point.push(r);
        let fold = |e: &[Ext]| -> Vec<Ext> {
            (0..e.len() / 2).map(|k| eadd(e[2 * k], emul(r, esub(e[2 * k + 1], e[2 * k])))).collect()
        };
        fe = fold(&fe);
        ge = fold(&ge);
    }
    Some(Sc2Model { sum, round_polys, point, f_final: fe[0], g_final: ge[0] })
}

/// `matmul_reduce_top`: `f = restrict(a, eq(r_i), rows)`, `g = restrict(b,
/// eq(r_j), cols)`, one sum-check. Returns it and the 2 claim points.
#[allow(clippy::type_complexity)]
pub fn matmul_top_model(
    a: &[u64],
    b: &[u64],
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    point: &[Ext],
    t: &mut Transcript,
) -> Option<(Sc2Model, Vec<Ext>, Vec<Ext>)> {
    let (rows, k, cols) = (1usize << n_a_row_vars, 1usize << n_k_vars, 1usize << n_b_col_vars);
    if a.len() != rows * k || b.len() != k * cols || point.len() != n_b_col_vars + n_a_row_vars {
        return None;
    }
    let (r_j, r_i) = point.split_at(n_b_col_vars);
    let f = restrict_model(a, &eq_model(r_i), rows, k, true);
    let g = restrict_model(b, &eq_model(r_j), k, cols, false);
    let sc = sc2_model(&f, &g, t)?;
    let a_pt: Vec<Ext> = sc.point.iter().chain(r_i).copied().collect();
    let b_pt: Vec<Ext> = r_j.iter().chain(&sc.point).copied().collect();
    Some((sc, a_pt, b_pt))
}

/// `matmul_reduce_bt`: both restricts collapse rows, `f = restrict(grad_out,
/// eq(r_i))`, `g = restrict(w, eq(r_k))`, one sum-check over the `V` axis.
#[allow(clippy::type_complexity)]
pub fn matmul_bt_model(
    grad_out: &[u64],
    w: &[u64],
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    point: &[Ext],
    t: &mut Transcript,
) -> Option<(Sc2Model, Vec<Ext>, Vec<Ext>)> {
    let (s, v, dm) = (1usize << n_s_vars, 1usize << n_v_vars, 1usize << n_w_row_vars);
    if grad_out.len() != s * v || w.len() != dm * v || point.len() != n_w_row_vars + n_s_vars {
        return None;
    }
    let (r_k, r_i) = point.split_at(n_w_row_vars);
    let f = restrict_model(grad_out, &eq_model(r_i), s, v, true);
    let g = restrict_model(w, &eq_model(r_k), dm, v, true);
    let sc = sc2_model(&f, &g, t)?;
    let go_pt: Vec<Ext> = sc.point.iter().chain(r_i).copied().collect();
    let w_pt: Vec<Ext> = sc.point.iter().chain(r_k).copied().collect();
    Some((sc, go_pt, w_pt))
}

pub fn rope_w_model(point: &[Ext], c: &[u64], s: &[u64]) -> Vec<Ext> {
    let eq = eq_model(point);
    (0..eq.len()).map(|i| eadd(emul(eq[i], lift(c[i])), emul(eq[i ^ 1], lift(s[i ^ 1])))).collect()
}

/// `prove_gen_rope_chained_ext`: one sum-check of `w` against the lifted `x`.
pub fn rope_model(x: &[u64], c: &[u64], s: &[u64], point: &[Ext], t: &mut Transcript) -> Option<Sc2Model> {
    if c.len() != x.len() || s.len() != x.len() || 1usize << point.len() != x.len() {
        return None;
    }
    let w = rope_w_model(point, c, s);
    let xf: Vec<Ext> = x.iter().map(|&v| lift(v)).collect();
    sc2_model(&w, &xf, t)
}

/// `rowscale_reduce_arm` after its absorb: `u[r] = eq(r_r)[r] scale[r]`,
/// `xr = restrict(x, eq(r_c), cols)`, one sum-check. The caller absorbs first.
pub fn rowscale_model(
    x: &[u64],
    scale: &[u64],
    n_row_vars: usize,
    n_col_vars: usize,
    point: &[Ext],
    t: &mut Transcript,
) -> Option<(Sc2Model, Vec<Ext>)> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if x.len() != rows * cols || scale.len() != rows || point.len() != n_row_vars + n_col_vars {
        return None;
    }
    let (r_c, r_r) = point.split_at(n_col_vars);
    let u: Vec<Ext> = eq_model(r_r).iter().zip(scale).map(|(&e, &s)| emul(e, lift(s))).collect();
    let xr = restrict_model(x, &eq_model(r_c), rows, cols, false);
    let sc = sc2_model(&u, &xr, t)?;
    let x_pt: Vec<Ext> = r_c.iter().chain(&sc.point).copied().collect();
    Some((sc, x_pt))
}
