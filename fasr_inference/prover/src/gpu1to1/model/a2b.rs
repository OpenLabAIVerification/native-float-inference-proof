//! A2B: ungated host parts.
//!
//! - `CastDesc` and `cast_desc`: the `#[repr(C)]` layout descriptor.
//! - `A2bEntry`, `code_table`, `codes_of`: the code table.
//! - `witness_model`: the per-element witness in `i128`, written
//!   fresh: it shares no code with the pin `build_witness`.
//!
//! The descriptor and table builders are host code the twin also calls, so
//! they hold no panic. They live here because `a2b.rs` is cfg `cuda_kernels`
//! and the laptop test must reach them.

use crate::committed_cast_lean::{layout, pair_of, slots, Alphabet, LeanParams};
use crate::dyadic::Dyadic;
use crate::gpu1to1::core::B;
use rayon::prelude::*;

/// The Goldilocks prime.
pub const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
/// The padded slot count of this module.
pub const A2B_SLOTS: usize = 16;
/// Most limbs in one group (U, V or w) of the class.
pub const MAX_LIMBS: usize = 4;

/// `i128` as two's complement `[lo, hi]`, the device `__int128` bytes.
pub fn i128_words(v: i128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

pub fn words_i128(w: [u64; 2]) -> i128 {
    ((w[1] as i128) << 64) | (w[0] as i128 & 0xFFFF_FFFF_FFFF_FFFF)
}

/// The layout descriptor. Same struct as `cuda/1to1/a2b_desc.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CastDesc {
    /// Canonical `pow2::<B>(frac_bits)`.
    pub pow2f: u64,
    /// fp8 saturation threshold `t` (0 on bf16).
    pub t: [u64; 2],
    /// fp8 shared half-ulp `HB` (0 on bf16).
    pub hb: [u64; 2],
    /// `2^(w_bits - 1)`.
    pub woff: [u64; 2],
    pub n_cols: u32,
    pub u_base: u32,
    pub v_base: u32,
    pub w_base: u32,
    pub nu: u32,
    pub nv: u32,
    pub nw: u32,
    pub w_bits: u32,
    /// 1: `q`-scaled regime, 0: per-row half-ulp.
    pub scaled: u32,
    /// 1: fp8 alphabet (saturation live), 0: bf16.
    pub fp8: u32,
    pub u_w: [u32; MAX_LIMBS],
    pub v_w: [u32; MAX_LIMBS],
    pub w_w: [u32; MAX_LIMBS],
}

/// Byte size and field offsets of `CastDesc`, checked against the C side.
pub const CAST_DESC_BYTES: usize = 144;

/// `[size, t, woff, n_cols, nu, scaled, u_w, w_w, entry size, entry ok]`,
/// the same list `zkml_1to1_a2b_desc_layout` returns and `a2b_desc.cuh` pins.
pub const DESC_LAYOUT: [u64; 10] = [144, 8, 40, 56, 72, 88, 96, 128, 48, 32];

pub fn rust_desc_layout() -> [u64; 10] {
    use std::mem::{offset_of, size_of};
    [
        size_of::<CastDesc>(),
        offset_of!(CastDesc, t),
        offset_of!(CastDesc, woff),
        offset_of!(CastDesc, n_cols),
        offset_of!(CastDesc, nu),
        offset_of!(CastDesc, scaled),
        offset_of!(CastDesc, u_w),
        offset_of!(CastDesc, w_w),
        size_of::<A2bEntry>(),
        offset_of!(A2bEntry, ok),
    ]
    .map(|x| x as u64)
}

fn widths4(ws: &[u32]) -> Result<[u32; MAX_LIMBS], &'static str> {
    if ws.is_empty() || ws.len() > MAX_LIMBS {
        return Err("a2b: limb count outside 1..=4");
    }
    let mut out = [0u32; MAX_LIMBS];
    out[..ws.len()].copy_from_slice(ws);
    Ok(out)
}

/// The descriptor of `p`, or the reason this twin does not take it.
pub fn cast_desc(p: &LeanParams) -> Result<CastDesc, &'static str> {
    if !p.supported() {
        return Err("a2b: unsupported params");
    }
    if p.direct() {
        return Err("a2b: direct layout");
    }
    if slots(p).0.len() != A2B_SLOTS {
        return Err("a2b: slot count is not 16");
    }
    let lay = layout(p);
    let (Some((u_base, uw)), Some((v_base, vw)), Some((w_base, ww))) =
        (lay.u_limb.as_ref(), lay.v_limb.as_ref(), lay.w_limb.as_ref())
    else {
        return Err("a2b: layout without U, V or w limbs");
    };
    if lay.u_col.is_some() || lay.v_col.is_some() {
        return Err("a2b: direct U or V column");
    }
    let w_bits = p.w_bits();
    if !(2..=63).contains(&w_bits) || p.frac_bits > 62 {
        return Err("a2b: w_bits or frac outside the device range");
    }
    let fp8 = p.alphabet == Alphabet::Fp8;
    let (t, hb) = if fp8 { (p.t(), p.hb()) } else { (0, 0) };
    Ok(CastDesc {
        pow2f: crate::spec_gl::to_u64(crate::wide::pow2::<B>(p.frac_bits as i32)),
        t: i128_words(t),
        hb: i128_words(hb),
        woff: i128_words(p.woff()),
        n_cols: lay.n_cols as u32,
        u_base: *u_base as u32,
        v_base: *v_base as u32,
        w_base: *w_base as u32,
        nu: uw.len() as u32,
        nv: vw.len() as u32,
        nw: ww.len() as u32,
        w_bits,
        scaled: u32::from(!p.row_halfulp()),
        fp8: u32::from(fp8),
        u_w: widths4(uw)?,
        v_w: widths4(vw)?,
        w_w: widths4(ww)?,
    })
}

/// One code's alphabet row: `pair_of(T::from_bits(code), p)`. 48 B, as C.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A2bEntry {
    pub a: [u64; 2],
    pub second: [u64; 2],
    pub ok: u64,
    pub pad: u64,
}

pub const A2B_ENTRY_BYTES: usize = 48;

impl A2bEntry {
    pub fn pair(&self) -> Option<(i128, i128)> {
        (self.ok == 1).then(|| (words_i128(self.a), words_i128(self.second)))
    }
}

/// The table over every code `c < 2^table_bits`. `None`: no packed encoding.
pub fn code_table<T: Dyadic>(p: &LeanParams) -> Option<Vec<A2bEntry>> {
    let bits = T::table_bits()?;
    if bits > 16 {
        return None;
    }
    Some(
        (0..1u32 << bits)
            .map(|c| match pair_of(T::from_bits(c), p) {
                Some((a, s)) => A2bEntry { a: i128_words(a), second: i128_words(s), ok: 1, pad: 0 },
                None => A2bEntry::default(),
            })
            .collect(),
    )
}

/// `to_bits` per target. `None` when a target is not canonical (the pin then
/// refuses through `pair_of`).
pub fn codes_of<T: Dyadic>(out: &[T]) -> Option<Vec<u32>> {
    T::table_bits()?;
    out.par_iter()
        .with_min_len(1 << 14)
        .map(|&t| {
            let c = t.to_bits();
            (T::from_bits(c) == t).then_some(c)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The witness model. Canonical u64 in, canonical u64 columns out.
// ---------------------------------------------------------------------------

fn mul_mod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % GL_P as u128) as u64
}

/// The pin's `embed_i128` rule, written again: low 64 bits, then mod p.
pub fn embed_model(v: i128) -> u64 {
    let lo = if v >= 0 { v as u64 } else { v.unsigned_abs() as u64 };
    let r = lo % GL_P;
    if v >= 0 || r == 0 { r } else { GL_P - r }
}

/// Low limbs of `v` by `widths`; bits above the total width are dropped.
fn limbs(v: u128, widths: &[u32], out: &mut [u64]) {
    let mut rest = v;
    for (k, &w) in widths.iter().enumerate() {
        out[k] = (rest & ((1u128 << w) - 1)) as u64;
        rest >>= w;
    }
}

/// The columns of one element, or `None` on a refusal. `.1`: saturating.
pub fn element_model(
    wide: u64,
    code: u32,
    table: &[A2bEntry],
    d: &CastDesc,
    out: &mut [u64],
) -> Option<bool> {
    let x = mul_mod(wide, d.pow2f);
    let sgn = x > (GL_P - 1) / 2;
    let mag = if sgn { GL_P - x } else { x };
    if mag >= 1u64 << (d.w_bits - 1) {
        return None;
    }
    let w: i128 = if sgn { -(mag as i128) } else { mag as i128 };
    let (a, q) = table.get(code as usize)?.pair()?;
    let scaled = d.scaled == 1;
    let hb_c = words_i128(d.hb);
    let t = words_i128(d.t);
    let sat = d.fp8 == 1 && mag as i128 >= t;
    if sat {
        let top = if scaled { 1 } else { hb_c };
        if a != (if sgn { -t } else { t }) || q != top {
            return None;
        }
    }
    let hb = if scaled { hb_c } else { q };
    let u: i128 = if sat {
        hb
    } else if scaled {
        hb - q * (w - a)
    } else {
        hb - (w - a)
    };
    let v = 2 * hb - u;
    if u < 0 || v < 0 {
        return None;
    }
    out[0] = embed_model(w);
    out[1] = embed_model(a);
    out[2] = embed_model(q);
    let (ub, vb, wb) = (d.u_base as usize, d.v_base as usize, d.w_base as usize);
    limbs(u as u128, &d.u_w[..d.nu as usize], &mut out[ub..ub + d.nu as usize]);
    limbs(v as u128, &d.v_w[..d.nv as usize], &mut out[vb..vb + d.nv as usize]);
    let shifted = w + words_i128(d.woff);
    if shifted < 0 {
        return None;
    }
    limbs(shifted as u128, &d.w_w[..d.nw as usize], &mut out[wb..wb + d.nw as usize]);
    Some(sat)
}

/// Columns (`n_cols` x n, canonical u64) and the ascending exception list.
pub fn witness_model(
    wide: &[u64],
    codes: &[u32],
    table: &[A2bEntry],
    d: &CastDesc,
) -> Option<(Vec<Vec<u64>>, Vec<usize>)> {
    if wide.len() != codes.len() {
        return None;
    }
    let nc = d.n_cols as usize;
    let rows: Option<Vec<(Vec<u64>, bool)>> = (0..wide.len())
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|i| {
            let mut r = vec![0u64; nc];
            element_model(wide[i], codes[i], table, d, &mut r).map(|s| (r, s))
        })
        .collect();
    let rows = rows?;
    let mut cols = vec![vec![0u64; wide.len()]; nc];
    let mut exc = Vec::new();
    for (i, (r, s)) in rows.iter().enumerate() {
        for c in 0..nc {
            cols[c][i] = r[c];
        }
        if *s {
            exc.push(i);
        }
    }
    Some((cols, exc))
}
