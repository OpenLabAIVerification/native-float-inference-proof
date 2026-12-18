//! The exact-cast code table, DERIVED from the site quantizer (spec v1.2.1
//! 1.6.2, 9.3).
//!
//! Row `c`: `VAL` = code value x 2^f; `LO..=HI` = the fiber of `c` at frac `f`
//! (clipped to `|w| <= 2^62 - 1`); `SP`/`SN` = 1 on the saturation rows of a
//! saturable site (T-4: the unbounded side holds 0). At a non-saturable site
//! T-5 caps the top rows at `HI[+max] = T`, `LO[-max] = -T`, `T = sat << f`.
//! Empty rows are `VAL = 0, LO = 1, HI = 0, SP = SN = 0`.
//!
//! This is the auditor's derivation, from the spec text only. The tests check
//! it against a direct quantizer written separately.

use super::field::{B, embed_i128};
use super::fs::CTX_CODE_TABLE;
use zkml_verifier::fasr_next::{
    CastQuantizer, GRID_OCP448, GRID_PIERRE_BF16, GRID_PIERRE480, TIE_AWAY, TYPE_BF16, TYPE_FP8,
};

/// Clip of every endpoint: `|w| <= 2^62 - 1`.
pub const CLIP: i64 = (1i64 << 62) - 1;
/// Wide-leg width (saturable fp8 sites only).
pub const WB: u32 = 62;
/// bf16 tight-leg width.
pub const R_BF16: u32 = 55;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeRow {
    pub val: i64,
    pub lo: i64,
    pub hi: i64,
    pub sp: u8,
    pub sn: u8,
}

pub const EMPTY: CodeRow = CodeRow {
    val: 0,
    lo: 1,
    hi: 0,
    sp: 0,
    sn: 0,
};

impl CodeRow {
    pub fn is_empty(&self) -> bool {
        self.sp == 0 && self.sn == 0 && self.lo > self.hi
    }
    /// Does `w` lie in the accepted set of this row?
    pub fn holds(&self, w: i128) -> bool {
        let (lo, hi) = (self.lo as i128, self.hi as i128);
        if self.sp == 1 {
            w >= lo
        } else if self.sn == 1 {
            w <= hi
        } else {
            lo <= w && w <= hi
        }
    }
}

#[derive(Clone, Debug)]
pub struct CodeTable {
    pub q: CastQuantizer,
    pub rows: Vec<CodeRow>,
    /// Tight-leg width `R`: `f + 6` (fp8) or 55 (bf16), never from the table.
    pub r_bits: u32,
    /// R2': the top live magnitude code of a capped fp8 table (`None`: the
    /// grid's own top). Rows above it are empty and `T = T_cap`.
    pub kcap: Option<u32>,
}

/// The tight-leg width of a quantizer (spec 1.6.3).
pub fn r_bits(q: &CastQuantizer) -> u32 {
    if q.ty == TYPE_BF16 { R_BF16 } else { q.f + 6 }
}

/// Code bits of a type: 8 (fp8) or 16 (bf16).
pub fn code_bits_of(ty: u8) -> usize {
    if ty == TYPE_BF16 { 16 } else { 8 }
}

/// Magnitude of fp8 code `k` in `0..128`, in units of `2^-9`.
pub fn mag(k: u32) -> i64 {
    let (e, m) = (k >> 3, (k & 7) as i64);
    if e == 0 { m } else { (8 + m) << (e - 1) }
}

/// fp8 saturation magnitude code: 127 (480) or 126 (448).
fn kmax(grid: u8) -> u32 {
    if grid == GRID_OCP448 { 126 } else { 127 }
}

/// The top magnitude code of the grid of `q`: 126 (OCP448) or 127 (PIERRE480).
pub fn fp8_kmax(q: &CastQuantizer) -> u32 {
    kmax(q.grid)
}

/// `T = sat << f` of an fp8 quantizer.
pub fn fp8_t(q: &CastQuantizer) -> i64 {
    (2 * mag(kmax(q.grid))) << (q.f - 10)
}

/// `T_cap = value(kcap) << f` of a capped non-saturable fp8 table (R2').
pub fn fp8_t_cap(q: &CastQuantizer, kcap: u32) -> i64 {
    (2 * mag(kcap)) << (q.f - 10)
}

/// Tie bits `(tl, th)` of positive magnitude code `k`: 1 iff that midpoint is
/// NOT in the fiber.
fn tie_bits(tie: u8, k: u32) -> (i64, i64) {
    if tie == TIE_AWAY {
        (0, 1)
    } else {
        let odd = (k & 1) as i64;
        (odd, odd)
    }
}

fn derive_fp8(q: &CastQuantizer, kcap: Option<u32>) -> Vec<CodeRow> {
    let km = kcap.unwrap_or_else(|| kmax(q.grid));
    let sc: i64 = 1i64 << (q.f - 10);
    let t = (2 * mag(km)) << (q.f - 10);
    let mut pos = vec![EMPTY; 128];
    for k in 0..=km {
        let a = 2 * mag(k);
        let (tl, th) = tie_bits(q.tie, k);
        let lo = if k == 0 {
            0
        } else {
            sc * (mag(k - 1) + mag(k)) + tl
        };
        let mut row = CodeRow {
            val: sc * a,
            lo,
            hi: 0,
            sp: 0,
            sn: 0,
        };
        if k < km {
            row.hi = sc * (mag(k) + mag(k + 1)) - th;
        } else if q.saturable == 1 {
            row.sp = 1; // T-4
        } else {
            row.hi = t; // T-5
        }
        pos[k as usize] = row;
    }
    let mut rows = vec![EMPTY; 256];
    for k in 0..128usize {
        rows[k] = pos[k];
        let p = pos[k];
        rows[128 + k] = if k == 0 || p.is_empty() {
            EMPTY
        } else if p.sp == 1 {
            CodeRow {
                val: -p.val,
                lo: 0,
                hi: -p.lo,
                sp: 0,
                sn: 1,
            }
        } else {
            CodeRow {
                val: -p.val,
                lo: -p.hi,
                hi: -p.lo,
                sp: 0,
                sn: 0,
            }
        };
    }
    // Z1: a negative w whose magnitude rounds to 0 gives -0.
    let nz = CodeRow {
        val: 0,
        lo: -pos[0].hi,
        hi: -1,
        sp: 0,
        sn: 0,
    };
    rows[128] = if nz.lo > nz.hi { EMPTY } else { nz };
    rows
}

/// `LO` and `HI` candidates for a boundary `X = n * 2^sh` (spec 1.6.2 bf16).
fn bound(n: i128, sh: i32, owned: bool) -> (i128, i128) {
    if sh >= 0 {
        let x = n << sh;
        return if owned { (x, x) } else { (x + 1, x - 1) };
    }
    let d = 1i128 << (-sh);
    if n % d == 0 {
        let x = n / d;
        if owned { (x, x) } else { (x + 1, x - 1) }
    } else {
        (n.div_euclid(d) + 1, n.div_euclid(d))
    }
}

fn derive_bf16(q: &CastQuantizer) -> Option<Vec<CodeRow>> {
    let f = q.f as i32;
    let mut rows = vec![EMPTY; 1 << 16];
    // +0: |w| <= ceil(2^(f-14)) - 1.
    let m0: i64 = if f >= 14 { (1i64 << (f - 14)) - 1 } else { 0 };
    rows[0] = CodeRow {
        val: 0,
        lo: -m0,
        hi: m0,
        sp: 0,
        sn: 0,
    };
    for e in 113i32..=254 {
        if e - 127 + f >= 63 {
            break;
        }
        for m in 0i32..128 {
            let sig = (128 + m) as i128;
            let (lo, _) = if e == 113 && m == 0 {
                bound(1, -14 + f, true)
            } else if m > 0 {
                bound(2 * sig - 1, e - 135 + f, true)
            } else {
                bound(511, e - 136 + f, true)
            };
            let (_, hi) = bound(2 * sig + 1, e - 135 + f, false);
            let hi = hi.min(CLIP as i128);
            if lo > CLIP as i128 || lo > hi {
                continue;
            }
            let vsh = e - 134 + f;
            let val = if vsh >= 0 {
                sig << vsh
            } else if sig % (1i128 << -vsh) == 0 {
                sig >> -vsh
            } else {
                return None; // a live row needs an integer VAL
            };
            let c = ((e as usize) << 7) | m as usize;
            rows[c] = CodeRow {
                val: val as i64,
                lo: lo as i64,
                hi: hi as i64,
                sp: 0,
                sn: 0,
            };
            rows[c | 0x8000] = CodeRow {
                val: -val as i64,
                lo: -hi as i64,
                hi: -lo as i64,
                sp: 0,
                sn: 0,
            };
        }
    }
    Some(rows)
}

/// Derive the table; `None` if the quantizer fails its screen or a generator
/// assertion (endpoint clip, `HI - LO < 2^R`, integer `VAL`).
pub fn derive(q: &CastQuantizer) -> Option<CodeTable> {
    derive_capped(q, None)
}

/// [`derive`] with the R2' cap: `kcap = Some(k)` ends a NON-saturable fp8
/// table at magnitude code `k` (`1 <= k <= kmax`). The rows above `k` are
/// empty, row `k` takes `HI = T_cap = value(k) << f`, and the negative side
/// mirrors it. A saturable, bf16 or out-of-range cap gives `None`.
pub fn derive_capped(q: &CastQuantizer, kcap: Option<u32>) -> Option<CodeTable> {
    if !q.shape_ok() {
        return None;
    }
    if let Some(k) = kcap {
        let ok = q.ty == TYPE_FP8 && q.saturable == 0 && (1..=kmax(q.grid)).contains(&k);
        if !ok {
            return None;
        }
    }
    let rows = match (q.ty, q.grid) {
        (TYPE_FP8, GRID_PIERRE480 | GRID_OCP448) => derive_fp8(q, kcap),
        (TYPE_BF16, GRID_PIERRE_BF16) if q.tie == TIE_AWAY => derive_bf16(q)?,
        _ => return None,
    };
    let r = r_bits(q);
    for row in rows.iter().filter(|r| !r.is_empty()) {
        if row.lo.abs() > CLIP || row.hi.abs() > CLIP {
            return None;
        }
        if row.sp == 0 && row.sn == 0 && (row.hi - row.lo) as i128 >= 1i128 << r {
            return None;
        }
    }
    Some(CodeTable {
        q: *q,
        rows,
        r_bits: r,
        kcap,
    })
}

impl CodeTable {
    /// Index bits: 8 (fp8), 16 (bf16 and the option (c) `mlp.h` table).
    pub fn code_bits(&self) -> usize {
        self.rows.len().trailing_zeros() as usize
    }

    /// The 20-byte canonical header (spec 9.3).
    pub fn header(&self) -> [u8; 20] {
        let mut h = [0u8; 20];
        h[0..6].copy_from_slice(b"FASRCT");
        h[6] = 0x01;
        h[7] = self.q.ty;
        h[8] = self.q.grid;
        h[9] = self.q.tie;
        h[10] = self.q.zero;
        h[11] = self.q.saturable;
        h[12..16].copy_from_slice(&self.q.f.to_le_bytes());
        h[16..20].copy_from_slice(&(self.rows.len() as u32).to_le_bytes());
        h
    }

    /// The 26-byte canonical row.
    pub fn row_bytes(&self, c: usize) -> [u8; 26] {
        let r = self.rows[c];
        let mut b = [0u8; 26];
        b[0..8].copy_from_slice(&r.val.to_le_bytes());
        b[8..16].copy_from_slice(&r.lo.to_le_bytes());
        b[16..24].copy_from_slice(&r.hi.to_le_bytes());
        b[24] = r.sp;
        b[25] = r.sn;
        b
    }

    /// `derive_key(code table, header || rows)`.
    pub fn digest(&self) -> [u8; 32] {
        // one contiguous update (blake3 streaming is split-invariant: `digest_batched_equals_streaming`)
        let mut buf = Vec::with_capacity(20 + 26 * self.rows.len());
        buf.extend_from_slice(&self.header());
        for c in 0..self.rows.len() {
            buf.extend_from_slice(&self.row_bytes(c));
        }
        let mut h = blake3::Hasher::new_derive_key(CTX_CODE_TABLE);
        h.update(&buf);
        *h.finalize().as_bytes()
    }

    /// The row-by-row streaming form of [`Self::digest`] (the reference of its test).
    #[cfg(test)]
    fn digest_streaming(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key(CTX_CODE_TABLE);
        h.update(&self.header());
        for c in 0..self.rows.len() {
            h.update(&self.row_bytes(c));
        }
        *h.finalize().as_bytes()
    }

    pub fn col_val(&self) -> Vec<B> {
        self.rows
            .iter()
            .map(|r| embed_i128(r.val as i128))
            .collect()
    }
    pub fn col_lo(&self) -> Vec<B> {
        self.rows.iter().map(|r| embed_i128(r.lo as i128)).collect()
    }
    pub fn col_hi(&self) -> Vec<B> {
        self.rows.iter().map(|r| embed_i128(r.hi as i128)).collect()
    }
    pub fn col_sp(&self) -> Vec<B> {
        self.rows.iter().map(|r| B::from(r.sp as u64)).collect()
    }
    pub fn col_sn(&self) -> Vec<B> {
        self.rows.iter().map(|r| B::from(r.sn as u64)).collect()
    }

    /// Every code whose accepted set holds `w` (a linear scan).
    pub fn codes_of(&self, w: i128) -> Vec<usize> {
        (0..self.rows.len())
            .filter(|&c| self.rows[c].holds(w))
            .collect()
    }
}

/// `global/code_tables` payload (spec 9.3): `u32 count`, then per key sorted by
/// `(type, f, saturable)`: `u8 type || u32 f || u8 saturable || digest`.
pub fn code_tables_payload(tables: &[&CodeTable]) -> Vec<u8> {
    let mut keys: Vec<(u8, u32, u8, [u8; 32])> = tables
        .iter()
        .map(|t| (t.q.ty, t.q.f, t.q.saturable, t.digest()))
        .collect();
    keys.sort();
    keys.dedup();
    let mut out = (keys.len() as u32).to_le_bytes().to_vec();
    for (ty, f, s, d) in keys {
        out.push(ty);
        out.extend_from_slice(&f.to_le_bytes());
        out.push(s);
        out.extend_from_slice(&d);
    }
    out
}
