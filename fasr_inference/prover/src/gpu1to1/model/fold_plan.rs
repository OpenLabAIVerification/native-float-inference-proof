//! Launch plan of an in-place fold of the AK3 tables (host model, no device
//! call). Units are entries: a table has `len` entries before the fold and
//! `h = len / 2` after it; source table `k` is at `[k len, (k + 1) len)` and
//! its target at `[k h, (k + 1) h)`.

/// Slot groups `[a, b)` of the first in-place fold, after table 0, in launch
/// order. Group `[a, b)` reads `[2 a h, 2 b h)` and writes `[a h, b h)`.
/// `b <= 2 a`: the target ends at or before its own source, and it lies in the
/// source of tables below `a`, which earlier launches have read. Table 0 is
/// not in the list: its target is its own lower half (it goes through a
/// scratch).
pub fn fold_waves(ntab: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut a = 1usize;
    while a < ntab {
        let b = a.saturating_mul(2).min(ntab);
        v.push((a, b));
        a = b;
    }
    v
}

/// Target offset of a later in-place fold: the half of the buffer (`mid`
/// entries each) that does not hold the tables. `None` when the `ntab` tables
/// of `len` entries at `off` are not inside one half.
pub fn other_half(off: usize, mid: usize, ntab: usize, len: usize) -> Option<usize> {
    let used = ntab.checked_mul(len)?;
    if mid == 0 || used > mid || (off != 0 && off != mid) {
        return None;
    }
    Some(if off == 0 { mid } else { 0 })
}
