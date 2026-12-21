/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// GF(p^2) = Fp[X]/(X^2 - 7) as canonical limbs `[c0, c1]`.
pub type X2 = [u64; 2];

pub fn fadd(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}
pub fn fsub(a: u64, b: u64) -> u64 {
    ((a as u128 + P as u128 - b as u128) % P as u128) as u64
}
pub fn fmul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}
pub fn fpow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = fmul(r, a);
        }
        a = fmul(a, a);
        e >>= 1;
    }
    r
}
/// `a^(p-2)`; 0 for 0.
pub fn finv(a: u64) -> u64 {
    fpow(a, P - 2)
}
pub fn xadd(a: X2, b: X2) -> X2 {
    [fadd(a[0], b[0]), fadd(a[1], b[1])]
}
pub fn xmul(a: X2, b: X2) -> X2 {
    [fadd(fmul(a[0], b[0]), fmul(7, fmul(a[1], b[1]))), fadd(fmul(a[0], b[1]), fmul(a[1], b[0]))]
}

/// Why the direct rule gives up. Every `Err` sends the twin to the pin block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// `lambda.c1 == 0`: pair rows can collide.
    LambdaC1Zero,
    /// The table length is not `2^live_bits + 2^hib`, or is over `2^32`.
    TableShape,

    PairForm(usize),
    /// Pair row `v` has `c1 == mu.c1`: it can equal a range row.
    Screen(usize),
    /// Range row `u` is not `(u + mu.c0, mu.c1)`.
    RangeForm(usize),
    /// A side's three columns differ in length.
    SideShape(usize),
    /// Leaf `i` of side `s` is not at its direct position.
    Leaf { side: usize, i: usize },
}

#[derive(Clone, Copy)]
pub struct Side<'a> {
    pub lo: &'a [u64],
    pub t0: &'a [u64],
    pub hi: &'a [u64],
}

/// The screen: `Ok(nh)` when the table is duplicate free by form.
///
/// Pair rows `(v + l0 s_v, l1 s_v)` with `l1 != 0` differ for distinct `v`
/// (equal `c1` gives equal `s`, then equal `c0` gives equal `v`); range rows
/// `(u + m0, m1)` differ for distinct `u`; no pair row has `c1 == m1`, so no
/// pair row equals a range row.
pub fn screen(table: &[X2], live_bits: u32, lambda: X2, mu: X2) -> Result<usize, Why> {
    if lambda[1] == 0 {
        return Err(Why::LambdaC1Zero);
    }
    if live_bits >= 32 {
        return Err(Why::TableShape);
    }
    let nl = 1usize << live_bits;
    if table.len() < nl || table.len() > (1usize << 32) {
        return Err(Why::TableShape);
    }
    let nh = table.len() - nl;
    if !nh.is_power_of_two() {
        return Err(Why::TableShape);
    }
    let w = finv(lambda[1]);
    for (v, row) in table[..nl].iter().enumerate() {
        let s = fmul(row[1], w);
        if row[0] != fadd(v as u64, fmul(lambda[0], s)) {
            return Err(Why::PairForm(v));
        }
        if row[1] == mu[1] {
            return Err(Why::Screen(v));
        }
    }
    for (u, row) in table[nl..].iter().enumerate() {
        if *row != [fadd(u as u64, mu[0]), mu[1]] {
            return Err(Why::RangeForm(u));
        }
    }
    Ok(nh)
}

/// `cwexp.mult_agg` by direct positions. `Ok(m)` is the count of every leaf
/// of every side at its table position; any failed check is an `Err`.
pub fn mult_direct(table: &[X2], live_bits: u32, sides: &[Side<'_>], lambda: X2, mu: X2) -> Result<Vec<u64>, Why> {
    let nh = screen(table, live_bits, lambda, mu)?;
    let nl = 1usize << live_bits;
    let mut m = vec![0u64; table.len()];
    for (s, sd) in sides.iter().enumerate() {
        let n = sd.lo.len();
        if sd.t0.len() != n || sd.hi.len() != n {
            return Err(Why::SideShape(s));
        }
        for i in 0..n {
            let leaf = xadd([sd.lo[i], 0], [fmul(lambda[0], sd.t0[i]), fmul(lambda[1], sd.t0[i])]);
            let pos = sd.lo[i] as usize;
            if sd.lo[i] >= nl as u64 || table[pos] != leaf {
                return Err(Why::Leaf { side: s, i });
            }
            m[pos] += 1;
        }
        for i in 0..n {
            let leaf = xadd([sd.hi[i], 0], mu);
            if sd.hi[i] >= nh as u64 {
                return Err(Why::Leaf { side: s, i: n + i });
            }
            let pos = nl + sd.hi[i] as usize;
            if table[pos] != leaf {
                return Err(Why::Leaf { side: s, i: n + i });
            }
            m[pos] += 1;
        }
    }
    Ok(m)
}

/// `eq(z, i) = prod_j (bit_j(i) ? z_j : 1 - z_j)`, bit 0 = `z[0]`.
pub fn eq_at(z: &[X2], i: usize) -> X2 {
    let mut acc: X2 = [1, 0];
    for (j, &zj) in z.iter().enumerate() {
        let f = if (i >> j) & 1 == 1 { zj } else { [fsub(1, zj[0]), fsub(0, zj[1])] };
        acc = xmul(acc, f);
    }
    acc
}

/// The MLE of `col` at each point, by the plain sum. `None` when `col` is not
/// a power of two long or a point has the wrong length.
pub fn fold_points(col: &[u64], pts: &[Vec<X2>]) -> Option<Vec<X2>> {
    if !col.len().is_power_of_two() {
        return None;
    }
    let n = col.len().trailing_zeros() as usize;
    let mut out = Vec::with_capacity(pts.len());
    for z in pts {
        if z.len() != n {
            return None;
        }
        let mut acc: X2 = [0, 0];
        for (i, &f) in col.iter().enumerate() {
            let e = eq_at(z, i);
            acc = xadd(acc, [fmul(e[0], f), fmul(e[1], f)]);
        }
        out.push(acc);
    }
    Some(out)
}

/// The fused element-arity message at its committed length `2^cnv`: the
/// columns slot-major, then zeros (a longer concat is cut, as the resize).
pub fn col_message(cols: &[Vec<u64>], cnv: usize) -> Vec<u64> {
    let len = 1usize << cnv;
    let mut out = vec![0u64; len];
    let mut at = 0usize;
    for c in cols {
        for &x in c {
            if at < len {
                out[at] = x;
            }
            at += 1;
        }
    }
    out
}

/// The fused row-arity message: 4 slots of `2^sm_nv`, slot `s` = `sm[s]` then
/// zeros. `None` where the pin would index out of range.
pub fn sm_message(sm: &[Vec<u64>], sm_nv: usize) -> Option<Vec<u64>> {
    let rows = 1usize << sm_nv;
    if sm.len() > 4 || sm.iter().any(|c| c.len() > rows) {
        return None;
    }
    let mut out = vec![0u64; 4 * rows];
    for (s, c) in sm.iter().enumerate() {
        out[s * rows..s * rows + c.len()].copy_from_slice(c);
    }
    Some(out)
}

// The model's extension arithmetic is GF(p^2) only (`X2`).
