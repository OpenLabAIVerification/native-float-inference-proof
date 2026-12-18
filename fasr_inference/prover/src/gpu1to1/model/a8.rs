//! A8: ungated host models. They share no code with the pin oracles:
//! own Goldilocks arithmetic on `u64`/`u128`/`i128` with
//! explicit `wrapping_*` ops, so a debug laptop run and the release pin agree.
//! The tests compare each model with its oracle.
//!
//! `quantize_model` and `reembed_model` are the cast quantize host model. The
//! A2a, A2b and A2c models import them as an extra oracle.

use crate::fp8::Fp8Grid;

/// The Goldilocks prime `2^64 - 2^32 + 1`.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
const HALF_P: u64 = (P - 1) / 2;
const INV2: u64 = (P >> 1) + 1;

#[inline]
pub fn gl_add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

#[inline]
pub fn gl_mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

#[inline]
pub fn gl_neg(a: u64) -> u64 {
    let a = a % P;
    if a == 0 { 0 } else { P - a }
}

/// `2^e` in the field, `e` in `(-1024, 1024)` as the pin's cached `wide::pow2`;
/// `None` outside it (the pin asserts there).
pub fn pow2(e: i32) -> Option<u64> {
    if e <= -1024 || e >= 1024 {
        return None;
    }
    let (base, n) = if e >= 0 { (2u64, e as u32) } else { (INV2, e.unsigned_abs()) };
    let mut acc = 1u64;
    for _ in 0..n {
        acc = gl_mul(acc, base);
    }
    Some(acc)
}

/// Centred decode of `x * pow2_frac`: `(sign, |v|)` with `|v| <= (p-1)/2`;
/// `None` when `cap < 64` and `|v| >= 2^cap` (the pin's 62-bit cast cap).
pub fn decode_centred(x: u64, pow2_frac: u64, cap: u32) -> Option<(bool, u64)> {
    let t = gl_mul(x % P, pow2_frac);
    let (sign, mag) = if t <= HALF_P { (false, t) } else { (true, P - t) };
    if cap < 64 && mag >= (1u64 << cap) {
        return None;
    }
    Some((sign, mag))
}

// ---------------------------------------------------------------------------
// Cast quantize (FP8 E4M3-like, BF16), packing and re-embedding.
// ---------------------------------------------------------------------------

/// The two cast target formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QFmt {
    Fp8,
    Bf16,
}

/// Rounding geometry of one format (the pin's `dyadic::QParams` values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QGeom {
    pub bias: i32,
    pub mant_bits: u32,
    pub exp_bits: u32,
    pub max_exp: u32,
    pub max_mant_field: u32,
    pub sat_mant: u64,
    pub sat_k: i32,
    pub has_subnormals: bool,
    pub ftz_exp: Option<i32>,
    /// Ties to even (the OCP448 grid) instead of ties away.
    pub ties_even: bool,
}

pub const FP8_GEOM: QGeom = QGeom {
    bias: 7,
    mant_bits: 3,
    exp_bits: 4,
    max_exp: 15,
    max_mant_field: 7,
    sat_mant: 15,
    sat_k: 5,
    has_subnormals: true,
    ftz_exp: None,
    ties_even: false,
};

/// FP8 on the OCP448 grid (statement v3): max 448 = 14 x 2^5, ties to even.
pub const FP8_OCP448_GEOM: QGeom = QGeom {
    bias: 7,
    mant_bits: 3,
    exp_bits: 4,
    max_exp: 15,
    max_mant_field: 6,
    sat_mant: 14,
    sat_k: 5,
    has_subnormals: true,
    ftz_exp: None,
    ties_even: true,
};

pub const BF16_GEOM: QGeom = QGeom {
    bias: 127,
    mant_bits: 7,
    exp_bits: 8,
    max_exp: 254,
    max_mant_field: 127,
    sat_mant: 255,
    sat_k: 120,
    has_subnormals: false,
    ftz_exp: Some(-14),
    ties_even: false,
};

impl QFmt {
    pub const fn geom(self) -> &'static QGeom {
        match self {
            QFmt::Fp8 => &FP8_GEOM,
            QFmt::Bf16 => &BF16_GEOM,
        }
    }
    /// The geometry on fp8 grid `g` (BF16 has one grid).
    pub const fn geom_on(self, g: Fp8Grid) -> &'static QGeom {
        match (self, g) {
            (QFmt::Fp8, Fp8Grid::Ocp448) => &FP8_OCP448_GEOM,
            _ => self.geom(),
        }
    }
    /// Width of the packed encoding: 8 (FP8) or 16 (BF16).
    pub const fn table_bits(self) -> u32 {
        match self {
            QFmt::Fp8 => 8,
            QFmt::Bf16 => 16,
        }
    }
}

#[inline]
fn top_bit(mag: u64) -> i32 {
    63 - mag.leading_zeros() as i32
}

/// Round half up of `num / 2^sh` (the pin's `dyadic::round_shr`).
#[inline]
pub fn round_shr_model(num: u128, sh: u32) -> u128 {
    match sh {
        0 => num,
        1..=127 => (num >> sh).wrapping_add((num >> (sh - 1)) & 1),
        128 => num >> 127,
        _ => 0,
    }
}

/// Round half to even of `num / 2^sh` (the pin's `dyadic::round_shr_even`).
#[inline]
pub fn round_shr_even_model(num: u128, sh: u32) -> u128 {
    if sh == 0 {
        return num;
    }
    if sh > 128 {
        return 0;
    }
    let (q, rem) = if sh == 128 { (0, num) } else { (num >> sh, num & ((1u128 << sh) - 1)) };
    let half = 1u128 << (sh - 1);
    if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
}

#[inline]
fn round_model(num: u128, sh: u32, g: &QGeom) -> u128 {
    if g.ties_even { round_shr_even_model(num, sh) } else { round_shr_model(num, sh) }
}

/// `mag_a * 2^e_a` against `mag_b * 2^e_b`, both magnitudes non-zero.
fn cmp_scaled(mag_a: u64, e_a: i32, mag_b: u64, e_b: i32) -> std::cmp::Ordering {
    let (ta, tb) = (top_bit(mag_a) + e_a, top_bit(mag_b) + e_b);
    if ta != tb {
        return ta.cmp(&tb);
    }
    let d = (e_a - e_b).unsigned_abs();
    if e_a >= e_b {
        ((mag_a as u128) << d).cmp(&(mag_b as u128))
    } else {
        (mag_a as u128).cmp(&((mag_b as u128) << d))
    }
}

/// `(exp_field, mant_field)` of `magnitude * 2^exp2`; `None` = +ZERO (zero or a
/// BF16 flush to zero). Same contract as the pin's `dyadic::quantize_fields`.
pub fn quantize_fields_model(magnitude: u64, exp2: i32, g: &QGeom) -> Option<(u32, u32)> {
    if magnitude == 0 {
        return None;
    }
    let l = top_bit(magnitude);
    let top = l + exp2;
    if let Some(ftz) = g.ftz_exp {
        if top < ftz {
            return None;
        }
    }
    if cmp_scaled(magnitude, exp2, g.sat_mant, g.sat_k) != std::cmp::Ordering::Less {
        return Some((g.max_exp, g.max_mant_field));
    }
    let one = 1u128 << g.mant_bits;
    if g.has_subnormals && top <= -g.bias {
        let se = exp2 + g.mant_bits as i32 + g.bias - 1;
        let mant = if se >= 0 {
            (magnitude as u128) << se as u32
        } else {
            round_model(magnitude as u128, se.unsigned_abs(), g)
        };
        return Some(if mant >= one { (1, 0) } else { (0, mant as u32) });
    }
    let mut e = top + g.bias;
    let frac = ((magnitude - (1u64 << l)) as u128) << g.mant_bits;
    let mut mant = round_model(frac, l as u32, g);
    if mant >= one {
        e += 1;
        if e > g.max_exp as i32 {
            return Some((g.max_exp, g.max_mant_field));
        }
        mant = 0;
    }
    Some((e as u32, mant as u32))
}

/// Packed bits of `fields` with `sign` (FP8 in the low 8 bits).
#[inline]
pub fn pack_bits(fmt: QFmt, sign: bool, exp_field: u32, mant_field: u32) -> u16 {
    let g = fmt.geom();
    let s = (sign as u32) << (g.exp_bits + g.mant_bits);
    let e = (exp_field & ((1 << g.exp_bits) - 1)) << g.mant_bits;
    (s | e | (mant_field & ((1 << g.mant_bits) - 1))) as u16
}

/// THE cast quantize model: the packed bits of `T::quantize_dyadic(sign,
/// magnitude, exp2)` for `T` = `Fp8` (low 8 bits) or `Bf16`. A collapse to zero
/// drops the sign, a subnormal keeps it, as the pin.
pub fn quantize_model(fmt: QFmt, sign: bool, magnitude: u64, exp2: i32) -> u16 {
    quantize_model_on(fmt, Fp8Grid::Pierre480, sign, magnitude, exp2)
}

/// [`quantize_model`] on fp8 grid `g`.
pub fn quantize_model_on(fmt: QFmt, g: Fp8Grid, sign: bool, magnitude: u64, exp2: i32) -> u16 {
    match quantize_fields_model(magnitude, exp2, fmt.geom_on(g)) {
        None => 0,
        Some((e, m)) => pack_bits(fmt, sign, e, m),
    }
}

/// The `fmt` code of `zkml_1to1_a8_cast` (`cuda/1to1/a8_cast.cu`).
pub const fn dev_fmt(fmt: QFmt, g: Fp8Grid) -> i32 {
    match (fmt, g) {
        (QFmt::Fp8, Fp8Grid::Pierre480) => 0,
        (QFmt::Bf16, _) => 1,
        (QFmt::Fp8, Fp8Grid::Ocp448) => 2,
    }
}

/// `(sign, mantissa_int, k)` of packed `bits` (the pin's `from_bits` + `dyadic`).
pub fn unpack_dyadic(fmt: QFmt, bits: u16) -> (bool, u32, i32) {
    let b = bits as u32;
    match fmt {
        QFmt::Fp8 => {
            let (s, e, m) = ((b >> 7) & 1 == 1, (b >> 3) & 0xF, b & 0x7);
            if e == 0 { (s, m, -9) } else { (s, 8 + m, e as i32 - 10) }
        }
        QFmt::Bf16 => {
            let (s, e, m) = ((b >> 15) & 1 == 1, (b >> 7) & 0xFF, b & 0x7F);
            if e == 0 && m == 0 {
                (s, 0, -13)
            } else if e == 0 {
                (s, m, -133)
            } else {
                (s, 128 + m, e as i32 - 134)
            }
        }
    }
}

/// Canonical Goldilocks embedding of packed `bits` (`v.to_field::<B>()`).
pub fn reembed_model(fmt: QFmt, bits: u16) -> u64 {
    let (s, m, k) = unpack_dyadic(fmt, bits);
    // k is in [-133, 121] for both formats, inside pow2's range.
    let v = gl_mul(m as u64, pow2(k).unwrap_or(0));
    if s { gl_neg(v) } else { v }
}

/// The embedding table of all `2^table_bits` packed patterns.
pub fn reembed_table_model(fmt: QFmt) -> Vec<u64> {
    (0..1u32 << fmt.table_bits()).map(|b| reembed_model(fmt, b as u16)).collect()
}

/// `cast_values_scaled_checked` + re-embed: per element the 62-bit decode at
/// `2^wide_frac`, then `quantize_model` at `-target_frac`. `Err(i)` = lowest
/// bad index (or `usize::MAX` if `wide_frac` is outside `pow2`'s range).
pub fn cast_model(fmt: QFmt, vals: &[u64], wide_frac: u32, target_frac: u32) -> Result<(Vec<u16>, Vec<u64>), usize> {
    cast_model_on(fmt, Fp8Grid::Pierre480, vals, wide_frac, target_frac)
}

/// [`cast_model`] on fp8 grid `g`.
pub fn cast_model_on(
    fmt: QFmt,
    g: Fp8Grid,
    vals: &[u64],
    wide_frac: u32,
    target_frac: u32,
) -> Result<(Vec<u16>, Vec<u64>), usize> {
    let p2 = pow2(i32::try_from(wide_frac).map_err(|_| usize::MAX)?).ok_or(usize::MAX)?;
    let exp2 = (target_frac as i32).wrapping_neg();
    let mut bits = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        let (s, m) = decode_centred(v, p2, 62).ok_or(i)?;
        bits.push(quantize_model_on(fmt, g, s, m, exp2));
    }
    let re = bits.iter().map(|&b| reembed_model(fmt, b)).collect();
    Ok((bits, re))
}

// ---------------------------------------------------------------------------
// Wide-exp: per-row centred decode, row max, delta, digit-table chain.
// ---------------------------------------------------------------------------

/// The 4 fields of `WideExpConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WexpCfg {
    pub digit_bits: u32,
    pub num_digits: u32,
    pub frac_bits: u32,
    pub out_frac_bits: u32,
}

/// Why a wide-exp model call refuses (the pin panics on each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WexpErr {
    /// `delta` over `2^(num_digits * digit_bits)` in a narrow config.
    Capacity { index: usize },
    /// A shape or config the pin asserts on.
    Shape(&'static str),
}

/// `exp_fixed_from_delta` on a flat table `t[j * 2^digit_bits + d]`.
pub fn exp_chain_model(delta: u64, c: &WexpCfg, t: &[u64]) -> Result<u64, WexpErr> {
    let db = c.digit_bits;
    if db == 0 || db > 63 || c.out_frac_bits >= 64 {
        return Err(WexpErr::Shape("wide-exp chain config"));
    }
    let (w, mask, shift) = (1usize << db, (1u64 << db) - 1, c.out_frac_bits);
    let mut acc: u128 = 1u128 << shift;
    for j in 0..c.num_digits as usize {
        let sh = j as u32 * db;
        let d = if sh >= 64 { 0 } else { (delta >> sh) & mask };
        let e = *t.get(j * w + d as usize).ok_or(WexpErr::Shape("wide-exp table"))?;
        acc = acc.wrapping_mul(e as u128) >> shift;
    }
    Ok(acc as u64)
}

/// The pin's wide-exp host body: `dec` is the `cfg` argument (decode and the
/// capacity assert), `chain` is `tables.cfg` (the fold). Output canonical.
pub fn wexp_model(
    scaled: &[u64],
    rows: usize,
    cols: usize,
    dec: &WexpCfg,
    chain: &WexpCfg,
    t: &[u64],
) -> Result<Vec<u64>, WexpErr> {
    if rows.checked_mul(cols) != Some(scaled.len()) {
        return Err(WexpErr::Shape("wide-exp shape"));
    }
    let p2 = pow2(dec.frac_bits as i32).ok_or(WexpErr::Shape("wide-exp frac"))?;
    let cap = dec.num_digits.wrapping_mul(dec.digit_bits);
    let mut out = Vec::with_capacity(scaled.len());
    for r in 0..rows {
        let row = &scaled[r * cols..(r + 1) * cols];
        let ints: Vec<i128> = row
            .iter()
            .map(|&s| {
                let (sg, m) = decode_centred(s, p2, 64).unwrap_or((false, 0));
                if sg { -(m as i128) } else { m as i128 }
            })
            .collect();
        let Some(&max) = ints.iter().max() else { continue };
        for (c, &m) in ints.iter().enumerate() {
            let delta = max.wrapping_sub(m) as u64;
            if cap < 64 && delta >= (1u64 << cap) {
                return Err(WexpErr::Capacity { index: r * cols + c });
            }
            out.push(exp_chain_model(delta, chain, t)? % P);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// RoPE: y[k] = c[k] * x[k] + s[k] * x[k ^ 1].
// ---------------------------------------------------------------------------

/// `rope_apply_tables` on canonical limbs. `cols` must be even (pairs per row).
pub fn rope_model(x: &[u64], c: &[u64], s: &[u64], cols: usize) -> Option<Vec<u64>> {
    if cols < 2 || cols % 2 != 0 || x.len() % cols != 0 || c.len() != x.len() || s.len() != x.len() {
        return None;
    }
    Some((0..x.len()).map(|k| gl_add(gl_mul(c[k], x[k]), gl_mul(s[k], x[k ^ 1]))).collect())
}

// ---------------------------------------------------------------------------
// Head tie, operand row L1 norm, gather operand, residual, num_int.
// ---------------------------------------------------------------------------

/// GF(p^2) as `(c0, c1)` with `X^2 = 7`, canonical limbs.
pub type Gl2 = (u64, u64);

pub fn gl2_add(a: Gl2, b: Gl2) -> Gl2 {
    (gl_add(a.0, b.0), gl_add(a.1, b.1))
}

pub fn gl2_mul(a: Gl2, b: Gl2) -> Gl2 {
    let c0 = gl_add(gl_mul(a.0, b.0), gl_mul(7, gl_mul(a.1, b.1)));
    let c1 = gl_add(gl_mul(a.0, b.1), gl_mul(a.1, b.0));
    (c0, c1)
}

/// `eq` table by doubling: bit `j` of the index is `point[j]`.
pub fn eq_model(point: &[Gl2]) -> Vec<Gl2> {
    let mut t = vec![(1u64, 0u64)];
    for &r in point {
        let one_minus = (gl_add(1, gl_neg(r.0)), gl_neg(r.1));
        let mut next: Vec<Gl2> = t.iter().map(|&e| gl2_mul(e, one_minus)).collect();
        next.extend(t.iter().map(|&e| gl2_mul(e, r)));
        t = next;
    }
    t
}

/// Per row `sum_j eq(r_v)[j] * row[j]`; `None` on a bad shape.
pub fn tie_model(logits: &[u64], r_v: &[Gl2], s: usize, vocab: usize) -> Option<Vec<Gl2>> {
    if s == 0 || vocab != 1usize.checked_shl(r_v.len() as u32)? || s.checked_mul(vocab)? != logits.len() {
        return None;
    }
    let eq = eq_model(r_v);
    Some(
        logits
            .chunks_exact(vocab)
            .map(|row| row.iter().zip(&eq).fold((0, 0), |acc, (&x, &e)| gl2_add(acc, gl2_mul(e, (x % P, 0)))))
            .collect(),
    )
}

pub fn gather_model(ids: &[usize], r_i: &[Gl2], n_vocab_vars: usize) -> Option<Vec<Gl2>> {
    let eq = eq_model(r_i);
    if eq.len() != ids.len() || n_vocab_vars >= 40 {
        return None;
    }
    let mut f = vec![(0u64, 0u64); 1usize << n_vocab_vars];
    for (i, &t) in ids.iter().enumerate() {
        let slot = f.get_mut(t)?;
        *slot = gl2_add(*slot, eq[i]);
    }
    Some(f)
}

pub fn residual_model(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    (a.len() == b.len()).then(|| a.iter().zip(b).map(|(&x, &y)| gl_add(x % P, y % P)).collect())
}

/// `dyadic_ints`: signed exact integers at `frac`; `Err(index)` of the lowest
/// element over the 62-bit cap.
pub fn num_int_model(v: &[u64], frac: u32) -> Result<Vec<i128>, usize> {
    let p2 = pow2(i32::try_from(frac).unwrap_or(i32::MAX)).ok_or(usize::MAX)?;
    let mut out = Vec::with_capacity(v.len());
    for (i, &x) in v.iter().enumerate() {
        let (sign, mag) = decode_centred(x, p2, 62).ok_or(i)?;
        out.push(if sign { -(mag as i128) } else { mag as i128 });
    }
    Ok(out)
}

/// `operand_reading` on packed fp8 bits, release semantics written out: the
/// shift is `e mod 128` for `e > 0` (else 0) and the row sums wrap. Returns
/// `(max_mag, row_l1)`; `None` when a nonzero element has no block frac.
pub fn opedge_model(
    bits: &[u8],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    operand_frac: u32,
    contract: usize,
) -> Option<(u128, u128)> {
    let (mut max_m, mut max_l1, mut l1) = (0u128, 0u128, 0u128);
    for (i, &b) in bits.iter().enumerate() {
        let (_, m, k) = unpack_dyadic(QFmt::Fp8, b as u16);
        if m != 0 {
            let f = *fracs.get(i.checked_div(block)?)?;
            let e = operand_frac as i64 + k as i64 - (tensor_frac as i64 - f as i64);
            let sh = if e > 0 { (e & 127) as u32 } else { 0 };
            let mag = (m as u128) << sh;
            max_m = max_m.max(mag);
            l1 = l1.wrapping_add(mag);
        }
        if contract > 0 && (i + 1) % contract == 0 {
            max_l1 = max_l1.max(l1);
            l1 = 0;
        }
    }
    Some((max_m, max_l1.max(l1)))
}

/// The OCP448 quantize sweep `(sign, magnitude, exp2)`: each of the 256 codes
/// at 5 scalings, each midpoint of adjacent codes (both signs) and +-1 ulp at 4
/// offsets, the named edges, the shift tails and a dense grid.
#[cfg(test)]
pub(crate) fn fp8_ocp448_sweep() -> Vec<(bool, u64, i32)> {
    let mut v = Vec::new();
    for c in 0..256u16 {
        let (s, m, k) = unpack_dyadic(QFmt::Fp8, c);
        for j in [0u32, 1, 5, 20, 40] {
            v.push((s, (m as u64) << j, k - j as i32));
        }
    }
    for c in 0..127u16 {
        let (_, m0, k0) = unpack_dyadic(QFmt::Fp8, c);
        let (_, m1, k1) = unpack_dyadic(QFmt::Fp8, c + 1);
        // (v0 + v1) / 2 = mid * 2^-21.
        let mid = ((m0 as u64) << (k0 + 20)) + ((m1 as u64) << (k1 + 20));
        for s in [false, true] {
            v.push((s, mid, -21));
            for j in [0u32, 3, 10, 30] {
                v.push((s, (mid << j) - 1, -21 - j as i32));
                v.push((s, (mid << j) + 1, -21 - j as i32));
            }
        }
    }
    let named: [(u64, i32); 22] = [
        (448, 0),
        ((464 << 21) - 1, -21),
        ((464 << 40) - 1, -40),
        (464, 0),
        ((464 << 21) + 1, -21),
        (480, 0),
        (1, 20),
        (1, -9),
        (1, -10),
        (3, -10),
        ((1 << 20) - 1, -30),
        ((1 << 20) + 1, -30),
        (15, -10),
        (13, -10),
        (0, 0),
        (0, -5),
        (u64::MAX, -136),
        (u64::MAX, -137),
        (1 << 63, -137),
        (u64::MAX, -138),
        (u64::MAX >> 2, 0),
        (1, 100),
    ];
    for (m, e) in named {
        v.push((false, m, e));
        v.push((true, m, e));
    }
    for m in 0..=2048u64 {
        for e in -24..=12 {
            v.push((false, m, e));
            v.push((true, m, e));
        }
    }
    v
}
