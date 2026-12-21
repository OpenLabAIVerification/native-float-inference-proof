//! A3: ungated host model of the side driver (`prove_side_spec`,
//! `prove_layer_spec`) and the pair path (`ftree_gkr_spec`) over the K4 model.
//! It shares no code with `src/logup_ftree.rs`; the transcript calls are the
//! pin's own (`absorb_e`, `absorb_ext4`, `challenge_goldilocks2`).

use crate::gpu1to1::core::{E, S};
use crate::gpu1to1::model::k4::{self as m, MLayer, MLeaf};
use crate::spec_gl as sg;
use zkml_reduction::goldilocks::challenge_goldilocks2;
use zkml_reduction::logup_ftree_verify::{absorb_e, FTreeLayerProof, FTreeSideProof};
use zkml_reduction::sumcheck_ext::Sumcheck3ExtProof;
use zkml_reduction::transcript::Transcript;

pub type Side = (FTreeSideProof, Vec<E>, E, E);

/// The round poly at X = 0..3: `c * L(X) * H(X)`, `L(X) = (1-z) + X(2z-1)`,
/// `H(3) = H(0) - 3H(1) + 3H(2)`.
pub fn round_poly(c: S, z: S, h: [S; 3]) -> [S; 4] {
    let three = |v: S| sg::s_add(v, sg::s_add(v, v));
    let h3 = sg::s_add(h[0], three(sg::s_sub(h[2], h[1])));
    let l0 = sg::s_sub(sg::ONE, z);
    let slope = sg::s_sub(z, l0);
    let mut out = [sg::ZERO; 4];
    let mut l = l0;
    for (x, hv) in [h[0], h[1], h[2], h3].into_iter().enumerate() {
        out[x] = sg::s_mul(c, sg::s_mul(l, hv));
        l = sg::s_add(l, slope);
    }
    out
}

/// `z r + (1-z)(1-r)`.
pub fn eq1(z: S, r: S) -> S {
    let one = sg::ONE;
    sg::s_add(sg::s_mul(z, r), sg::s_mul(sg::s_sub(one, z), sg::s_sub(one, r)))
}

/// Layer `k` operands from layer `k+1` (or the leaf when `k+1 == n`).
pub fn split(tree: &[(Vec<S>, Vec<S>)], leaf: &MLeaf<'_>, k: usize, lam: S) -> MLayer {
    let n = tree.len() - 1;
    let half = 1usize << k;
    let at_leaf = k + 1 == n;
    let ones = at_leaf && leaf.ones();
    let mut ly = MLayer { c0: Vec::new(), b0: Vec::new(), a1: Vec::new(), b1: Vec::new(), ones, lam };
    for x in 0..half {
        let (p0, q0, p1, q1) = if at_leaf {
            (leaf.p(2 * x), leaf.q(2 * x), leaf.p(2 * x + 1), leaf.q(2 * x + 1))
        } else {
            let (p, q) = &tree[k + 1];
            (p[2 * x], q[2 * x], p[2 * x + 1], q[2 * x + 1])
        };
        ly.b0.push(q0);
        ly.b1.push(q1);
        if !ones {
            ly.c0.push(sg::s_add(p0, sg::s_mul(lam, q0)));
            ly.a1.push(p1);
        }
    }
    ly
}

/// == `prove_side_spec` over a built tree whose root `q` is non-zero.
pub fn prove_side_tree(tree: &[(Vec<S>, Vec<S>)], leaf: &MLeaf<'_>, t: &mut Transcript) -> Side {
    let n = tree.len() - 1;
    let (rp, rq) = (tree[0].0[0], tree[0].1[0]);
    let (rp_e, rq_e) = (sg::from_s(rp), sg::from_s(rq));
    absorb_e(t, &[rp_e, rq_e]);
    let (mut cp, mut cq) = (rp, rq);
    let mut z: Vec<S> = Vec::new();
    let mut layers = Vec::with_capacity(n);
    for k in 0..n {
        let lam = sg::to_s(challenge_goldilocks2(t));
        let mut ly = split(tree, leaf, k, lam);
        let suf = m::eq_suffixes(&z);
        let mut c = sg::ONE;
        let mut polys = Vec::with_capacity(k);
        let mut y: Vec<E> = Vec::with_capacity(k);
        for j in 0..k {
            let h = ly.round(&suf[k - 1 - j]);
            let p = round_poly(c, z[j], h);
            let pe = [sg::from_s(p[0]), sg::from_s(p[1]), sg::from_s(p[2]), sg::from_s(p[3])];
            zkml_reduction::sumcheck_form_b::absorb_round4(t, &pe);
            let re = challenge_goldilocks2(t);
            let r = sg::to_s(re);
            c = sg::s_mul(c, eq1(z[j], r));
            ly.fold(r);
            polys.push(pe);
            y.push(re);
        }
        let (fc0, fb0, fa1, fb1) = ly.finals();
        let (fa0, fa1) =
            if ly.ones { (sg::ONE, sg::ONE) } else { (sg::s_sub(fc0, sg::s_mul(lam, fb0)), fa1) };
        let f = [sg::from_s(fa0), sg::from_s(fb0), sg::from_s(fa1), sg::from_s(fb1)];
        absorb_e(t, &f);
        let re = challenge_goldilocks2(t);
        let r = sg::to_s(re);
        cp = sg::s_add(fa0, sg::s_mul(r, sg::s_sub(fa1, fa0)));
        cq = sg::s_add(fb0, sg::s_mul(r, sg::s_sub(fb1, fb0)));
        let mut zn = vec![r];
        zn.extend(y.iter().map(|&v| sg::to_s(v)));
        z = zn;
        layers.push(FTreeLayerProof { sc: Sumcheck3ExtProof { round_polys: polys }, a0: f[0], b0: f[1], a1: f[2], b1: f[3] });
    }
    let ze = z.iter().map(|&v| sg::from_s(v)).collect();
    (FTreeSideProof { root_p: rp_e, root_q: rq_e, layers }, ze, sg::from_s(cp), sg::from_s(cq))
}

/// One side (`prove_ftree_side_at` / `_folded` on a spec arm). `None`: a zero
/// root, transcript untouched. The leaf count must be `2^n >= 2`.
pub fn prove_side(leaf: &MLeaf<'_>, t: &mut Transcript) -> Option<Side> {
    let tree = m::build(leaf);
    if tree[0].1[0] == sg::ZERO {
        return None;
    }
    Some(prove_side_tree(&tree, leaf, t))
}

/// == `ftree_gkr_spec`: both trees, both roots, then witness and table sides.
pub fn prove_pair(w: &MLeaf<'_>, tab: &MLeaf<'_>, t: &mut Transcript) -> Option<(Side, Side)> {
    let (tw, tt) = (m::build(w), m::build(tab));
    if tw[0].1[0] == sg::ZERO || tt[0].1[0] == sg::ZERO {
        return None;
    }
    let a = prove_side_tree(&tw, w, t);
    let b = prove_side_tree(&tt, tab, t);
    Some((a, b))
}

/// Debug text of a side, for exact comparisons (the pin types have no `Eq`).
pub fn side_text(s: &Side) -> String {
    format!("{:?}", s)
}
