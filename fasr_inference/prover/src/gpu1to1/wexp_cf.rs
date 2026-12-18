//! CPU model of a8_wexp_cf_kernel: public prefix lengths and the select scans.
#![allow(dead_code)]

/// Most digits and table entries the kernel takes.
pub(crate) const MAX_DIGITS: usize = 16;
pub(crate) const MAX_TAB: usize = 2048;
/// Entries per group of the grouped scan.
pub(crate) const G: usize = 16;

/// Per digit: 1 + the last nonzero index (0 for a zero row). None: no fit.
pub(crate) fn prefix_lens(flat: &[u64], nd: u32, db: u32) -> Option<[u32; MAX_DIGITS]> {
    let nd = nd as usize;
    if nd == 0 || nd > MAX_DIGITS || db == 0 || db > 11 {
        return None;
    }
    let w = 1usize << db;
    if flat.len() != nd * w || flat.len() > MAX_TAB {
        return None;
    }
    let mut l = [0u32; MAX_DIGITS];
    for j in 0..nd {
        let t = &flat[j * w..(j + 1) * w];
        l[j] = t.iter().rposition(|&e| e != 0).map_or(0, |i| i as u32 + 1);
    }
    Some(l)
}

/// The public host check of every entry: it fits in 32 bits.
pub(crate) fn entries_fit_u32(flat: &[u64]) -> bool {
    flat.iter().all(|&e| e >> 32 == 0)
}

/// The first reason the kernel cannot take this table; None when it can.
pub(crate) fn cf_refusal(flat: &[u64], nd: u32, db: u32) -> Option<&'static str> {
    if nd != 4 && nd != 8 {
        Some("a8: wide-exp cf digit count")
    } else if !(4..=11).contains(&db) {
        Some("a8: wide-exp cf digit width")
    } else if flat.len() != (nd as usize) << db || flat.len() > MAX_TAB {
        Some("a8: wide-exp cf table size")
    } else if !entries_fit_u32(flat) {
        Some("a8: wide-exp cf entry width")
    } else {
        None
    }
}

/// The entry of 1 digit row at `d`, by a mask select over the public prefix.
pub(crate) fn scan_entry(t: &[u64], len: u32, d: u64) -> u64 {
    let mut e = 0u64;
    for k in 0..len as u64 {
        let x = k ^ d;
        let ne = 0u64.wrapping_sub((x | 0u64.wrapping_sub(x)) >> 63);
        e |= t[k as usize] & !ne;
    }
    e
}

/// The grouped scan; `skip` (a control) drops the last group.
pub(crate) fn grouped_entry(t: &[u64], len: u32, d: u64, skip: bool) -> u64 {
    let dg = (d >> 4) as u32;
    let dl = (d & 15) as u32;
    let mut ng = (len as usize).div_ceil(G);
    if skip && ng > 0 {
        ng -= 1;
    }
    let mut acc = [0u64; G];
    for g in 0..ng {
        let x = dg ^ g as u32;
        let ne = ((x | 0u32.wrapping_sub(x)) as i32 >> 31) as u32;
        let eq = !ne;
        let m = ((eq as u64) << 32) | eq as u64;
        for l in 0..G {
            acc[l] |= t[g * G + l] & m;
        }
    }
    for b in (0..4).rev() {
        let mk = 0u64.wrapping_sub(((dl >> b) & 1) as u64);
        for l in 0..(1usize << b) {
            acc[l] ^= (acc[l] ^ acc[l + (1 << b)]) & mk;
        }
    }
    acc[0]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Sel {
    Gather,
    Scan,
    Grouped,
    GroupedSkip,
}

/// The digit chain: the table read (host form), the scan, or the grouped scan.
pub(crate) fn chain(flat: &[u64], lens: &[u32; MAX_DIGITS], db: u32, nd: u32, shift: u32, delta: u64, sel: Sel) -> u64 {
    let w = 1usize << db;
    let mask = (1u64 << db) - 1;
    let mut acc = 1u128 << shift;
    for j in 0..nd as usize {
        let sh = j as u32 * db;
        let d = if sh >= 64 { 0 } else { (delta >> sh) & mask };
        let t = &flat[j * w..(j + 1) * w];
        let e = match sel {
            Sel::Gather => t[d as usize],
            Sel::Scan => scan_entry(t, lens[j], d),
            Sel::Grouped | Sel::GroupedSkip if lens[j] <= 4 => scan_entry(t, lens[j], d),
            Sel::Grouped => grouped_entry(t, lens[j], d, false),
            Sel::GroupedSkip => grouped_entry(t, lens[j], d, true),
        };
        acc = acc.wrapping_mul(e as u128) >> shift;
    }
    acc as u64
}
