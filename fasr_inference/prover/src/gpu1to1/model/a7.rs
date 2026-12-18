//! A7: ungated host model. It shares no code with the pin oracle;
//! the laptop test compares the two.
//!
//! H15: the causal mask as a dense MLE, `-2^26 * sum_{i < j} eq(y, j) eq(x, i)`
//! over the boolean cube (y = point[..ns], x = point[ns..], bit ns-1 the top).

use crate::gpu1to1::core::{B, E};
use crate::goldilocks::{ext_coords, ext_from_coords};

pub const DENSE_NS_MAX: usize = 7;

fn eq_table(z: &[E]) -> Vec<E> {
    let n = z.len();
    let one = E::from(1u64);
    (0..1usize << n)
        .map(|j| {
            (0..n).fold(one, |acc, k| if (j >> k) & 1 == 1 { acc * z[k] } else { acc * (one - z[k]) })
        })
        .collect()
}

/// The dense causal-mask MLE; `None` past `DENSE_NS_MAX` or on a bad arity.
pub fn causal_dense(ns: usize, point: &[E]) -> Option<E> {
    if ns > DENSE_NS_MAX || point.len() != 2 * ns {
        return None;
    }
    let (ey, ex) = (eq_table(&point[..ns]), eq_table(&point[ns..]));
    let mut acc = E::from(0u64);
    for (j, wy) in ey.iter().enumerate() {
        for wx in &ex[..j] {
            acc += *wy * *wx;
        }
    }
    Some(E::from(0u64) - acc * crate::goldilocks::lift(B::from(1u64 << 26)))
}

/// Test points: every coordinate from {0, 1, p-1} on the cube, else uniform.
pub fn causal_points(ns: usize, seed: u64) -> Vec<Vec<E>> {
    let p1 = B::from(super::k2::P - 1);
    let mut m = super::k2::Mix(seed);
    let mut out = vec![
        vec![E::from(0u64); 2 * ns],
        vec![E::from(1u64); 2 * ns],
        vec![crate::goldilocks::lift(p1); 2 * ns],
        vec![ext_from_coords(std::array::from_fn(|_| p1)); 2 * ns],
    ];
    out.push((0..2 * ns).map(|i| E::from((i % 2) as u64)).collect());
    out.push((0..2 * ns).map(|i| E::from(((i / ns.max(1) + i) % 2) as u64)).collect());
    for _ in 0..4 {
        out.push((0..2 * ns).map(|_| ext_from_coords(std::array::from_fn(|_| B::from(m.next() % super::k2::P)))).collect());
    }
    out
}

/// `ns` values of the edge set.
pub const CAUSAL_NS: &[usize] = &[0, 1, 2, 7, 12, 20];

/// H14: the mask codeword as a naive DFT of `[r | 0]` at the powers of the
/// size-`n_enc` root of unity, natural order; `None` on a bad shape.
pub fn mask_encode_model(r: &[E], m: usize, n_enc: usize) -> Option<Vec<E>> {
    use ark_ff::FftField;
    if m == 0 || r.len() < m || r.len() - m > m || n_enc != 2 * m {
        return None;
    }
    let w = B::get_root_of_unity(n_enc as u64)?;
    let mut wk = B::from(1u64);
    let mut out = Vec::with_capacity(n_enc);
    for _ in 0..n_enc {
        let (mut acc, mut x) = (E::from(0u64), B::from(1u64));
        for c in r {
            acc += ext_from_coords(ext_coords(c).map(|v| v * x));
            x *= wk;
        }
        out.push(acc);
        wk *= w;
    }
    Some(out)
}

/// The Merkle levels over `hash_mask_leaf` leaves: `levels[0]` = leaves, the
/// last = `[root]`, each node `hash_pair(left, right)`.
pub fn mask_levels_model(enc: &[E]) -> Vec<Vec<[u8; 32]>> {
    use zkml_reduction::hash_pcs::{hash_mask_leaf, hash_pair};
    let mut levels = vec![enc.iter().map(hash_mask_leaf).collect::<Vec<_>>()];
    while levels.last().map_or(0, |l| l.len()) > 1 {
        let cur = levels.last().map(|l| l.as_slice()).unwrap_or(&[]);
        let next = cur.chunks(2).map(|p| hash_pair(&p[0], p.get(1).unwrap_or(&p[0]))).collect();
        levels.push(next);
    }
    levels
}

pub fn padcomb_model(pad: &[B], m_rows: usize, pad_cols: usize, eq_row: &[E]) -> Vec<E> {
    (0..pad_cols)
        .map(|j| (0..m_rows).fold(E::from(0u64), |a, i| a + eq_row[i] * crate::goldilocks::lift(pad[i * pad_cols + j])))
        .collect()
}

/// A mask row: `m + pad_cols` uniform extension elements, limbs 0 and p-1 first.
pub fn mask_row(m: usize, pad_cols: usize, seed: u64) -> Vec<E> {
    let p1 = B::from(super::k2::P - 1);
    let mut g = super::k2::Mix(seed);
    (0..m + pad_cols)
        .map(|i| match i {
            0 => ext_from_coords(std::array::from_fn(|j| if j == 0 { B::from(0u64) } else { p1 })),
            1 => crate::goldilocks::lift(p1),
            _ => ext_from_coords(std::array::from_fn(|_| B::from(g.next() % super::k2::P))),
        })
        .collect()
}
