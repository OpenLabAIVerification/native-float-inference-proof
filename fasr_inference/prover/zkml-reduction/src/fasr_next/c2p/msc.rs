use crate::fasr_next::field::{B, ChallengeField, canon};

/// First cell of the MSC slot in oracle 6 (11.4 (c)).
pub const MSC_SLOT_OFFSET: u64 = 8_912_896;
/// Cells of 1 block.
pub const MSC_BLOCK: u64 = 16;
/// Cells of the MSC slot.
pub const MSC_SLOT_CELLS: u64 = 1 << 18;
/// Block position of coefficient `e < 3`.
pub const MSC_POS: [usize; 3] = [0, 1, 3];
/// Coefficients per round (`d' + 1`) and coordinates per coefficient.
pub const MSC_COEFFS: usize = 3;
pub const MSC_COORDS: usize = 3;
/// Kind of a mask cell label (11.6 (d)).
pub const MSC_TAG: &[u8; 16] = b"fasr.sc.mask.v1\0";

/// `X`, the generator of `E` over `F_p` (`X^3 = 7`).
pub fn gen_x<E: ChallengeField>() -> E {
    E::basis(1)
}

fn one<E: ChallengeField>() -> E {
    E::one()
}

/// 1 eq term on the 4 variables of a block.
#[derive(Clone, Debug, PartialEq)]
pub struct EqTerm<E> {
    pub point: Vec<E>,
    pub coef: E,
}

/// `eq(z, b)` with variable 0 = bit 0 of `b`.
pub fn eq_at<E: ChallengeField>(z: &[E], b: usize) -> E {
    z.iter().enumerate().fold(one::<E>(), |acc, (k, zk)| acc * if (b >> k) & 1 == 1 { *zk } else { one::<E>() - *zk })
}

fn bool_e<E: ChallengeField>(b: usize) -> E {
    if b == 1 { one() } else { E::zero() }
}

/// The terms of the block of a round with challenge `g`: 1, or 4 if `1 + g = 0`.
pub fn block_terms<E: ChallengeField>(g: E) -> Vec<EqTerm<E>> {
    let x = gen_x::<E>();
    let (x1, x2) = (one::<E>() + x, one::<E>() + x * x);
    let z1 = x * x1.inverse().expect("1 + X != 0");
    let z2 = x * x * x2.inverse().expect("1 + X^2 != 0");
    let tail = x1 * x2;
    let opg = one::<E>() + g;
    match opg.inverse() {
        Some(inv) => {
            let zg = g * inv;
            vec![EqTerm { point: vec![zg, zg, z1, z2], coef: opg * opg * tail }]
        }
        None => [(0, 0), (1, 0), (0, 1), (1, 1)]
            .into_iter()
            .map(|(b0, b1)| {
                let gp = (0..b0 + b1).fold(one::<E>(), |a, _| a * g);
                EqTerm { point: vec![bool_e(b0), bool_e(b1), z1, z2], coef: gp * tail }
            })
            .collect(),
    }
}

/// The weight of each of the 16 cells as the spec text gives it:
/// `g^popcount(pos) X^t` on cell `pos + 4 t`.
pub fn block_weights_direct<E: ChallengeField>(g: E) -> [E; 16] {
    let x = gen_x::<E>();
    let mut w = [E::zero(); 16];
    for (i, wi) in w.iter_mut().enumerate() {
        let (pos, t) = (i & 3, i >> 2);
        let gp = (0..(pos as u32).count_ones()).fold(one::<E>(), |a, _| a * g);
        *wi = (0..t).fold(gp, |a, _| a * x);
    }
    w
}

/// The weights the terms give: `sum_terms coef eq(point, i)` per cell.
pub fn block_weights_from_terms<E: ChallengeField>(terms: &[EqTerm<E>]) -> [E; 16] {
    let mut w = [E::zero(); 16];
    for (i, wi) in w.iter_mut().enumerate() {
        *wi = terms.iter().fold(E::zero(), |a, t| a + t.coef * eq_at(&t.point, i));
    }
    w
}

/// `<s_j, pw(g)>` for the 16 cells of a block, from the weights.
pub fn block_value<E: ChallengeField>(cells: &[E; 16], terms: &[EqTerm<E>]) -> E {
    let w = block_weights_from_terms(terms);
    cells.iter().zip(&w).fold(E::zero(), |a, (c, wi)| a + *c * *wi)
}

/// The encoded bytes of 1 term of a linear claim on oracle 6 at the block
/// at `block_offset` (11.6 (b): `u32 oracle ++ u64 offset ++ u32 log_size ++
/// pt ++ coef`), the sort key of the terms.
pub fn term_bytes<E: ChallengeField>(oracle: u32, block_offset: u64, t: &EqTerm<E>) -> Vec<u8> {
    let mut v = oracle.to_le_bytes().to_vec();
    v.extend_from_slice(&block_offset.to_le_bytes());
    v.extend_from_slice(&(t.point.len() as u32).to_le_bytes());
    for p in t.point.iter().chain(std::iter::once(&t.coef)) {
        for c in p.coords() {
            v.extend_from_slice(&canon(c).to_le_bytes());
        }
    }
    v
}

/// One labelled cell of an instance (a cell with `e < 3`, `t < 3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MscCell {
    /// Round `j` of the instance.
    pub round: u32,
    pub e: u32,
    pub t: u32,
    /// Cell offset in oracle 6.
    pub cell: u64,
    /// The label index `c = 3 (j (d' + 1) + e) + t` (a counter, not an offset).
    pub label_c: u64,
}

/// The first cell of the block of the proof-wide round index `round_idx`.
pub fn block_offset(round_idx: u64) -> u64 {
    MSC_SLOT_OFFSET + MSC_BLOCK * round_idx
}

/// The labelled cells of 1 instance of `k` rounds whose first round is the
/// proof-wide round `first_round` (blocks follow in schedule order, 1 per
/// round): `3 k (d' + 1)` ... that is `9 k` cells.
pub fn instance_cells(first_round: u64, k: u32) -> Vec<MscCell> {
    let mut v = Vec::new();
    for j in 0..k {
        let base = block_offset(first_round + j as u64);
        for e in 0..MSC_COEFFS as u32 {
            for t in 0..MSC_COORDS as u32 {
                v.push(MscCell {
                    round: j,
                    e,
                    t,
                    cell: base + MSC_POS[e as usize] as u64 + 4 * t as u64,
                    label_c: 3 * (j as u64 * MSC_COEFFS as u64 + e as u64) + t as u64,
                });
            }
        }
    }
    v
}

/// The 32-byte label of 1 mask cell: `MSC_TAG || u32 a || u32 b || u64 c`
/// (LE), `a = 0` (bits 16-31 reserved), `b` the proof-wide instance id.
pub fn mask_label(inst: u32, c: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(MSC_TAG);
    l[16..20].copy_from_slice(&0u32.to_le_bytes());
    l[20..24].copy_from_slice(&inst.to_le_bytes());
    l[24..].copy_from_slice(&c.to_le_bytes());
    l
}

/// 1 mask cell value from the per-proof seed (as `merkle::pad_cell`).
pub fn mask_cell(seed: &[u8; 32], inst: u32, c: u64) -> u64 {
    let h = blake3::keyed_hash(seed, &mask_label(inst, c));
    let p = super::gl::P as u128;
    h.as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

/// The 16 cells of the block of round `j` of instance `inst`, as base
/// values (cell `pos + 4 t`; zero cells are 0).
pub fn block_cells(seed: &[u8; 32], inst: u32, j: u32) -> [u64; 16] {
    let mut out = [0u64; 16];
    for e in 0..MSC_COEFFS as u32 {
        for t in 0..MSC_COORDS as u32 {
            let c = 3 * (j as u64 * MSC_COEFFS as u64 + e as u64) + t as u64;
            out[MSC_POS[e as usize] + 4 * t as usize] = mask_cell(seed, inst, c);
        }
    }
    out
}

/// An `E` value of the 3 coordinates of coefficient `e`.
pub fn coeff_e<E: ChallengeField>(cells: &[u64; 16], e: usize) -> E {
    let c: Vec<B> = (0..3).map(|t| B::from(cells[MSC_POS[e] + 4 * t])).collect();
    E::from_coords(&c).expect("3 coordinates")
}
