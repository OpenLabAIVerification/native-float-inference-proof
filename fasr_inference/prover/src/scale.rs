pub use zkml_reduction::scale::*;

use zkml_reduction::goldilocks::Goldilocks;

type B = Goldilocks;

/// Appended to a cast panic: which element refused, its true frac, and by how
/// much the declaration missed. Empty string when there is nothing to add.
///
/// # It reads the WHOLE buffer, not just the blamed element (review, item 6)
///
/// The earlier version evaluated `min_mantissa_frac` on `vals[index]` alone and
/// printed its verdict as the site's diagnosis. Two things were wrong with that.
/// First, `index` is whichever element the cast happened to reject FIRST, which
/// after the `tighten` fix is not necessarily the worst one: the site's real
/// question is "how coarse is the declaration for this BUFFER". Second,
/// `min_mantissa_frac` on one element is a heuristic that aliases (its own doc);
/// on a buffer of `n` the max washes most of that out. So the numbers below are
/// buffer-wide maxima, and the blamed element is reported alongside rather than
/// standing in for them.
///
/// Still a HEURISTIC: it is a panic message, not a check.
pub fn cast_site_diagnosis(vals: &[B], declared: u32, e: &crate::cast::CastError) -> String {
    let crate::cast::CastError::RoundingViolation { index } = e else { return String::new() };
    if vals.get(*index).is_none() {
        return String::new();
    }
    // Buffer-wide: the worst true frac, the worst frac+mantissa, and how many
    // elements no 62-bit-capped scan can place at all.
    // `worst_int` is the widest INTEGER part: an element that is `mb` mantissa
    // bits at its own frac `f` denotes a real number below `2^(mb-f)`, so AT A
    // DECLARED FRAC `d` it needs `mb - f + d` bits. That is the quantity the
    // budget actually caps, and the one branch below that used to be missing.
    let (mut worst_frac, mut worst_sum, mut worst_int, mut offgrid) = (0u32, 0u32, 0i64, 0usize);
    for &v in vals {
        match min_mantissa_frac(v, 62) {
            Some((f, mb)) => {
                worst_frac = worst_frac.max(f);
                worst_sum = worst_sum.max(f + mb);
                worst_int = worst_int.max(mb as i64 - f as i64);
            }
            None => offgrid += 1,
        }
    }
    if offgrid > 0 {
        return format!(
            " [{offgrid}/{} elements are not an exact dyadic at ANY frac ≤ 62 — a raw field \
             product reached a cast without a requant (first refusal: element {index})]",
            vals.len()
        );
    }
    if worst_frac > declared {
        return format!(
            " [buffer max true frac {worst_frac} (mantissa+frac up to {worst_sum} bits) vs \
             declared {declared}: the declaration is {} TOO COARSE — thread the analytic frac, \
             do not raise the cap (first refusal: element {index})]",
            worst_frac - declared
        );
    }

    let declared_need = worst_int + declared as i64;
    if declared_need > MANTISSA_BITS as i64 {
        return format!(
            " [the buffer is representable at its OWN frac (max true frac {worst_frac}, \
             frac+mag up to {worst_sum}) — but its values reach 2^{worst_int}, so the DECLARED \
             frac {declared} needs {declared_need} bits and the declaration is {} TOO FINE. A \
             declared frac that grows with the activation MAGNITUDE means the residual stream \
             is growing: check that the RMSNorm row scales are DERIVED and not pinned to 1 \
             (`derive_inference_row_scales`), which is a divergent model. Do not raise the cap \
             (first refusal: element {index})]",
            declared_need - MANTISSA_BITS as i64
        );
    }
    format!(
        " [buffer max true frac {worst_frac}, frac+mag up to {worst_sum} vs budget \
         {MANTISSA_BITS} — the REPRESENTATION wall, not a threading bug; take the \
         rounding path (first refusal: element {index})]"
    )
}
