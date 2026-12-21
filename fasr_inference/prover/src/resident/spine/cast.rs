use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{GpuPipeline, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use crate::sumcheck_ext::restrict_base_by_ext;
use ark_ff::Zero;

type B = Goldilocks; // base-field wide activation / re-embedded operand
type E = crate::goldilocks::Ext; // GF(p²) operands + challenges

/// The per-token fragment `cast → operand-build(restrict) → Σ f·g`, with the
/// re-embedded cast output forced back to host at the op boundary (models
/// today's CPU-island cast: the re-embedded operand is downloaded, then the
/// operand-build re-uploads it). Returns `(claimed_sum, ledger)`.
///
/// `wide` is the `2^row_vars × 2^col_vars` wide activation (row-major); the cast
/// quantizes it to `T` and re-embeds to a base operand `x` of the same shape.
/// `restrict` collapses `x`'s rows by `eq` (`len == 2^row_vars`) to a
/// `2^col_vars` operand `g`, reduced against `f` (`len 2^col_vars`).
#[allow(clippy::too_many_arguments)]
pub fn cast_chain_per_op<T: Dyadic>(
    wide: &[B],
    frac_bits: u32,
    eq: &[E],
    f: &[E],
    row_vars: usize,
    col_vars: usize,
) -> (E, TransferLedger) {
    let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
    let mut p = GpuPipeline::new();
    let wide_dev = p.upload_base(wide);
    let (x_dev, _q) = p.cast_resident::<T>(&wide_dev, frac_bits);
    // The residency-breaking round-trip: the op boundary forces the O(rows·cols)
    // re-embedded cast operand back to host …
    let x_host = p.download_base(&x_dev);
    // … then the operand-build re-uploads it as a fresh device buffer.
    let x_reup = p.upload_base(&x_host);
    let g_dev = p.restrict(&x_reup, eq, rows, cols, true);
    let f_dev = p.upload_ext(f);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// The Stage-2 resident chain: the re-embedded cast output stays resident and
/// the operand-build restricts it in place: the O(rows·cols) operand never
/// leaves the device. Only `f`/`eq` (small) go H→D and only the scalar sum comes
/// D→H. The claimed sum is bit-identical to [`cast_chain_per_op`].
#[allow(clippy::too_many_arguments)]
pub fn cast_chain_resident<T: Dyadic>(
    wide: &[B],
    frac_bits: u32,
    eq: &[E],
    f: &[E],
    row_vars: usize,
    col_vars: usize,
) -> (E, TransferLedger) {
    let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
    let mut p = GpuPipeline::new();
    let wide_dev = p.upload_base(wide);
    let (x_dev, _q) = p.cast_resident::<T>(&wide_dev, frac_bits); // stays resident
    let g_dev = p.restrict(&x_dev, eq, rows, cols, true);
    let f_dev = p.upload_ext(f);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// Independent reference: the production `cast::cast_values` (the CPU oracle) +
/// the field re-embedding + the production `restrict_base_by_ext` and Σ f·g.
/// This is the ground truth the resident chain must match bit-for-bit: the
/// value the transcript absorbs cannot depend on whether the cast output was
/// kept resident or bounced through host.
pub fn cast_chain_reference<T: Dyadic>(
    wide: &[B],
    frac_bits: u32,
    eq: &[E],
    f: &[E],
    row_vars: usize,
    col_vars: usize,
) -> E {
    let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
    let q: Vec<T> = crate::cast::cast_values::<B, T>(wide, frac_bits);
    let x: Vec<B> = q.iter().map(|v| v.to_field::<B>()).collect();
    let g = restrict_base_by_ext(&x, eq, rows, cols, true);
    f.iter().zip(&g).fold(E::zero(), |acc, (&a, &b)| acc + a * b)
}
