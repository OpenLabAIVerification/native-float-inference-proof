//! A2A: ungated host model. It shares no code with the pin oracle:
//! own Goldilocks arithmetic by `u128`, own centred decode,
//! own limb split, own fp8 decode of the 8-bit code `sign|exp|mant`. The laptop
//! test compares it with `build_witness` and `zc_rows`.
//!
//! Scope: the fp8 arm of Design L with 8 padded lookup slots, scaled
//! regime only. Any other layout is `Refusal::Lane` (the pin body runs).

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// The top fp8 exponent row, `exp 15` (the pin's `K_MAX`).
pub const K_MAX: i32 = 5;
/// Fracs the pin's `LeanParams::supported` admits on the fp8 arm.
pub const FRAC_MIN: u32 = 10;
pub const FRAC_MAX: u32 = 53;
/// The padded slot count of this module.
pub const LANE_SLOTS: usize = 8;

/// One extension element `c0 + c1 X`, `X^2 = 7`, canonical limbs.
pub type F2 = (u64, u64);

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}
#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    ((a as u128 + P as u128 - b as u128) % P as u128) as u64
}
#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}
#[inline]
pub fn f2_add(a: F2, b: F2) -> F2 {
    (add(a.0, b.0), add(a.1, b.1))
}
#[inline]
pub fn f2_sub(a: F2, b: F2) -> F2 {
    (sub(a.0, b.0), sub(a.1, b.1))
}
#[inline]
pub fn f2_mul(a: F2, b: F2) -> F2 {
    let c0 = add(mul(a.0, b.0), mul(7, mul(a.1, b.1)));
    let c1 = add(mul(a.0, b.1), mul(a.1, b.0));
    (c0, c1)
}
#[inline]
pub fn lift(a: u64) -> F2 {
    (a, 0)
}

/// Oracle restatement of the pin `embed_i128`: `|v| >= 2^64` truncates first.
/// Device code calls `k6::embed_i128`; this copy is a model only.
#[inline]
pub fn embed(v: i128) -> u64 {
    if v >= 0 {
        (v as u64) % P
    } else {
        let m = ((v.unsigned_abs()) as u64) % P;
        if m == 0 { 0 } else { P - m }
    }
}

/// `2^e mod p`, `e >= 0`.
pub fn pow2(e: u32) -> u64 {
    let mut r = 1u64;
    for _ in 0..e {
        r = add(r, r);
    }
    r
}

/// `(sign, magnitude)` of the centred representative of `x`.
#[inline]
pub fn centred(x: u64) -> (bool, u64) {
    if x <= (P - 1) / 2 { (false, x) } else { (true, P - x) }
}

/// Own split: the low `w` bits of `v`, then shift, per width.
pub fn limbs(v: u128, widths: &[u32]) -> Vec<u64> {
    let mut rest = v;
    widths
        .iter()
        .map(|&w| {
            let l = (rest & ((1u128 << w) - 1)) as u64;
            rest >>= w;
            l
        })
        .collect()
}

/// fp8 decode of a code: `(sign, mantissa_int, k)` with value `±m 2^k`.
#[inline]
pub fn fp8_decode(code: u8) -> (bool, u32, i32) {
    let sign = code >> 7 == 1;
    let exp = ((code >> 3) & 0xF) as i32;
    let mant = (code & 7) as u32;
    if exp == 0 { (sign, mant, -9) } else { (sign, 8 + mant, exp - 10) }
}

/// The site parameters (the fields of `LeanParams`, fp8 arm).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub frac: u32,
    pub range_bits: u32,
    pub bound_w: bool,
}

/// Why the model gives no witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The pin refuses too (`build_witness` returns `None`).
    Host,
    /// Not routed to this module: the twin refuses and the pin body runs.
    Lane(&'static str),
}

/// The column layout and constants of one site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Desc {
    pub frac: u32,
    pub n_cols: usize,
    pub w_bits: u32,
    pub woff: i128,
    pub t: i128,
    pub hb: i128,
    pub pow2f: u64,
    pub u_col: Option<usize>,
    pub v_col: Option<usize>,
    pub u_limb: Option<(usize, Vec<u32>)>,
    pub v_limb: Option<(usize, Vec<u32>)>,
    pub w_limb: Option<(usize, Vec<u32>)>,
    pub slots: usize,
    /// Mantissa of the top row: 15 (PIERRE480) or 14 (OCP448).
    pub top_mant: u32,
}

fn widths(total: u32, max: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut left = total;
    while left > 0 {
        let w = left.min(max);
        out.push(w);
        left -= w;
    }
    out
}

/// The descriptor of a site, or why this module does not take it.
pub fn desc(s: Site) -> Result<Desc, Refusal> {
    desc_on(s, crate::fp8::Fp8Grid::Pierre480)
}

/// [`desc`] on fp8 grid `g`: `t = top_mant 2^(f + K_MAX)`.
pub fn desc_on(s: Site, g: crate::fp8::Fp8Grid) -> Result<Desc, Refusal> {
    let top_mant = match g {
        crate::fp8::Fp8Grid::Pierre480 => 15u32,
        crate::fp8::Fp8Grid::Ocp448 => 14,
    };
    if !(FRAC_MIN..=FRAC_MAX).contains(&s.frac) || !(10..=20).contains(&s.range_bits) {
        return Err(Refusal::Host);
    }
    let f = s.frac;
    let row = f > 40;
    let w_bits = if row { 63 } else if f > 38 { 50 } else { 48 };
    let u_bits = f + K_MAX as u32 + 1;
    let mut n = 3usize;
    let (mut u_col, mut v_col, mut u_limb, mut v_limb, mut w_limb) = (None, None, None, None, None);
    let mut ranges = 0usize;
    if u_bits <= s.range_bits {
        u_col = Some(n);
        v_col = Some(n + 1);
        n += 2;
        ranges += 2;
    } else {
        let ul = widths(u_bits, s.range_bits);
        u_limb = Some((n, ul.clone()));
        n += ul.len();
        v_limb = Some((n, ul.clone()));
        n += ul.len();
        ranges += 2 * ul.len();
    }
    if s.bound_w {
        let wl = widths(w_bits, s.range_bits);
        ranges += wl.len();
        w_limb = Some((n, wl.clone()));
        n += wl.len();
    }
    let slots = (1 + ranges).next_power_of_two();
    if slots != LANE_SLOTS {
        return Err(Refusal::Lane("slots != 8"));
    }
    if row {
        return Err(Refusal::Lane("row regime"));
    }
    let longest = [&u_limb, &v_limb, &w_limb].iter().filter_map(|g| g.as_ref()).map(|g| g.1.len()).max();
    if longest.unwrap_or(0) > 8 {
        return Err(Refusal::Lane("limb group > 8"));
    }
    Ok(Desc {
        frac: f,
        n_cols: n,
        w_bits,
        woff: 1i128 << (w_bits - 1),
        t: (top_mant as i128) << (f as i32 + K_MAX),
        hb: 1i128 << (f as i32 + K_MAX - 1),
        pow2f: pow2(f),
        u_col,
        v_col,
        u_limb,
        v_limb,
        w_limb,
        slots,
        top_mant,
    })
}

/// One element: the `n_cols` column values and the saturation flag, or `None`
/// where the pin's element body refuses.
pub fn element(d: &Desc, wide: u64, code: u8) -> Option<(Vec<u64>, bool)> {
    let (sgn, mag) = centred(mul(wide % P, d.pow2f));
    if mag >= 1u64 << (d.w_bits - 1) {
        return None;
    }
    let w: i128 = if sgn { -(mag as i128) } else { mag as i128 };
    let (cs, mant, k) = fp8_decode(code);
    if k == K_MAX && mant > d.top_mant {
        return None;
    }
    let sh = d.frac as i32 + k;
    let sq = K_MAX - k;
    if !(0..100).contains(&sh) || !(0..100).contains(&sq) {
        return None;
    }
    let am = (mant as i128) << sh;
    let a: i128 = if cs { -am } else { am };
    let q: i128 = 1i128 << sq;
    let sat = mag as i128 >= d.t;
    if sat && (a != if sgn { -d.t } else { d.t } || q != 1) {
        return None;
    }
    let u: i128 = if sat { d.hb } else { d.hb - q * (w - a) };
    let v: i128 = 2 * d.hb - u;
    if u < 0 || v < 0 {
        return None;
    }
    let mut out = vec![0u64; d.n_cols];
    out[0] = embed(w);
    out[1] = embed(a);
    out[2] = embed(q);
    if let Some(c) = d.u_col {
        out[c] = embed(u);
    }
    if let Some(c) = d.v_col {
        out[c] = embed(v);
    }
    if let Some((b, ws)) = &d.u_limb {
        for (j, l) in limbs(u as u128, ws).into_iter().enumerate() {
            out[b + j] = l;
        }
    }
    if let Some((b, ws)) = &d.v_limb {
        for (j, l) in limbs(v as u128, ws).into_iter().enumerate() {
            out[b + j] = l;
        }
    }
    if let Some((b, ws)) = &d.w_limb {
        let sh = w + d.woff;
        if sh < 0 {
            return None;
        }
        for (j, l) in limbs(sh as u128, ws).into_iter().enumerate() {
            out[b + j] = l;
        }
    }
    Some((out, sat))
}

/// The model witness: columns and the ascending exception list.
#[allow(clippy::type_complexity)]
pub fn witness(s: Site, wide: &[u64], codes: &[u8]) -> Result<(Vec<Vec<u64>>, Vec<usize>), Refusal> {
    witness_on(s, crate::fp8::Fp8Grid::Pierre480, wide, codes)
}

/// [`witness`] on fp8 grid `g`.
#[allow(clippy::type_complexity)]
pub fn witness_on(
    s: Site,
    g: crate::fp8::Fp8Grid,
    wide: &[u64],
    codes: &[u8],
) -> Result<(Vec<Vec<u64>>, Vec<usize>), Refusal> {
    let d = desc_on(s, g)?;
    if wide.len() != codes.len() {
        return Err(Refusal::Host);
    }
    let n = wide.len();
    let mut cols = vec![vec![0u64; n]; d.n_cols];
    let mut exc = Vec::new();
    for i in 0..n {
        let (vals, sat) = element(&d, wide[i], codes[i]).ok_or(Refusal::Host)?;
        for (c, v) in vals.into_iter().enumerate() {
            cols[c][i] = v;
        }
        if sat {
            exc.push(i);
        }
    }
    Ok((cols, exc))
}

/// `eq(tau, i)` for every `i < 2^len`, bit `j` of `i` paired with `tau[j]`.
pub fn eq(tau: &[F2]) -> Vec<F2> {
    let mut v = vec![(1u64, 0u64)];
    for &t in tau {
        let one_m = f2_sub((1, 0), t);
        let half = v.len();
        let mut nv = vec![(0u64, 0u64); 2 * half];
        for i in 0..half {
            nv[i] = f2_mul(v[i], one_m);
            nv[i + half] = f2_mul(v[i], t);
        }
        v = nv;
    }
    v
}

/// `U` at element `i`: the direct column, or its limbs recomposed.
pub fn u_value(d: &Desc, cols: &[Vec<u64>], i: usize) -> u64 {
    if let Some(c) = d.u_col {
        return cols[c][i];
    }
    let mut acc = 0u64;
    let mut sh = 0u32;
    if let Some((b, ws)) = &d.u_limb {
        for (j, &w) in ws.iter().enumerate() {
            acc = add(acc, mul(pow2(sh), cols[b + j][i]));
            sh += w;
        }
    }
    acc
}

/// One stacked zero-check row: `(eq_i keep_i, [[q, W - A], [U - HB, 1]])`;
/// `zero_f` is the pin's `mutf(2)` (both `f` are zero).
pub fn zc_row(d: &Desc, cols: &[Vec<u64>], eq_i: F2, keep: bool, zero_f: bool, i: usize) -> (F2, [[F2; 2]; 2]) {
    let w = f2_mul(eq_i, lift(keep as u64));
    let f0 = lift(cols[2][i]);
    let f1 = f2_sub(lift(u_value(d, cols, i)), lift(embed(d.hb)));
    let (f0, f1) = if zero_f { ((0, 0), (0, 0)) } else { (f0, f1) };
    let g0 = lift(sub(cols[0][i], cols[1][i]));
    (w, [[f0, g0], [f1, (1, 0)]])
}

/// Every zero-check row of a witness.
pub fn zc_rows(d: &Desc, cols: &[Vec<u64>], exc: &[usize], tau: &[F2], zero_f: bool) -> Vec<(F2, [[F2; 2]; 2])> {
    let e = eq(tau);
    let n = e.len();
    let mut keep = vec![true; n];
    for &i in exc {
        keep[i] = false;
    }
    (0..n).map(|i| zc_row(d, cols, e[i], keep[i], zero_f, i)).collect()
}

// ---------------------------------------------------------------------------
// Step 11: the per-block operand cast (`cast_resident_blocked`).
// ---------------------------------------------------------------------------

/// Why the blocked cast model gives no output (the pin asserts, panics in
/// `pow2`, or refuses the decode at the lowest bad index).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbRefusal {
    Arity,
    Pow2,
    Decode(usize),
}

/// `2^e mod p` for a signed `e` (own powers of 2 and of `(p + 1) / 2`).
pub fn pow2_signed(e: i32) -> u64 {
    if e >= 0 {
        return pow2(e as u32);
    }
    let inv2 = P / 2 + 1;
    let mut r = 1u64;
    for _ in 0..e.unsigned_abs() {
        r = mul(r, inv2);
    }
    r
}

/// The pin `cast_values_blocked_checked::<B, Fp8>` then `blocked_operand_field`:
/// (codes, operand). Own decode, block index and factor; the quantize is
/// `model::a8::quantize_model`.
pub fn cast_blocked(
    wide: &[u64],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> Result<(Vec<u8>, Vec<u64>), CbRefusal> {
    cast_blocked_on(crate::fp8::Fp8Grid::Pierre480, wide, wide_frac, fracs, block, tensor_frac)
}

/// The `fp8_grid` code of `zkml_1to1_a2a_cast_blocked`.
pub const fn cb_dev_grid(g: crate::fp8::Fp8Grid) -> i32 {
    match g {
        crate::fp8::Fp8Grid::Pierre480 => 0,
        crate::fp8::Fp8Grid::Ocp448 => 1,
    }
}

/// [`cast_blocked`] on fp8 grid `g`.
pub fn cast_blocked_on(
    g: crate::fp8::Fp8Grid,
    wide: &[u64],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> Result<(Vec<u8>, Vec<u64>), CbRefusal> {
    use crate::gpu1to1::model::a8::{quantize_model_on, QFmt};
    if block == 0 || fracs.len() != wide.len().div_ceil(block) {
        return Err(CbRefusal::Arity);
    }
    let lim = 1024i64;
    let bad_pow = |f: u32| i64::from(f) >= lim || (i64::from(tensor_frac) - i64::from(f)).abs() >= lim;
    if i64::from(wide_frac) >= lim || i64::from(tensor_frac) >= lim || fracs.iter().any(|&f| bad_pow(f)) {
        return Err(CbRefusal::Pow2);
    }
    let p2 = pow2(wide_frac);
    let mut codes = Vec::with_capacity(wide.len());
    for (i, &x) in wide.iter().enumerate() {
        let (sign, mag) = centred(mul(x % P, p2));
        if mag >= 1u64 << 62 {
            return Err(CbRefusal::Decode(i));
        }
        let f = fracs[i / block] as i32;
        codes.push(quantize_model_on(QFmt::Fp8, g, sign, mag, -f) as u8);
    }
    let out = codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let (s, m, k) = fp8_decode(c);
            let d = tensor_frac as i32 - fracs[i / block] as i32;
            let v = mul(m as u64, pow2_signed(k - d));
            if s && v != 0 { P - v } else { v }
        })
        .collect();
    Ok((codes, out))
}
