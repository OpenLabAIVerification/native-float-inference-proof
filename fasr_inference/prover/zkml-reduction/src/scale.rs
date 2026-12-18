use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks;
use ark_ff::Zero;

type B = Goldilocks;

/// The number of fractional bits a buffer's field elements are scaled by:
/// element `x` denotes the real `±m·2^-f` where `f = Frac(..)`.
///
/// A newtype so a frac cannot be silently swapped with a length, a var count or
/// another frac: four of this repo's soundness defects were a wrong `u32`
/// reaching a scale parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Frac(pub u32);

impl Frac {
    pub const ZERO: Frac = Frac(0);
    #[inline]
    pub fn get(self) -> u32 {
        self.0
    }
}

/// The mantissa-bit budget. See the module doc: 62, never 63 or 64.
pub const MANTISSA_BITS: u32 = 62;

/// Matrix product `C = A·B`: every term is `a·b`, so the scales ADD.
#[inline]
pub fn mul(a: Frac, b: Frac) -> Frac {
    Frac(a.0 + b.0)
}

/// Elementwise product: the same rule as [`mul`]; named separately because the
/// call sites are not interchangeable and a mix-up is silent.
#[inline]
pub fn hadamard(a: Frac, b: Frac) -> Frac {
    Frac(a.0 + b.0)
}

/// `diag(r)·X`: a row scale is an elementwise product against a broadcast
/// column, so the scales add.
#[inline]
pub fn rowscale(x: Frac, r: Frac) -> Frac {
    Frac(x.0 + r.0)
}

/// [`mul`] for a frac the verifier reads off a statement: `None` past u32.
#[inline]
pub fn mul_checked(a: Frac, b: Frac) -> Option<Frac> {
    a.0.checked_add(b.0).map(Frac)
}

/// [`hadamard`] for a frac the verifier reads off a statement: `None` past u32.
#[inline]
pub fn hadamard_checked(a: Frac, b: Frac) -> Option<Frac> {
    a.0.checked_add(b.0).map(Frac)
}

/// [`rowscale`] for a frac the verifier reads off a statement: `None` past u32.
#[inline]
pub fn rowscale_checked(x: Frac, r: Frac) -> Option<Frac> {
    x.0.checked_add(r.0).map(Frac)
}

/// A table gather reproduces the table's own scale; the index carries none.
#[inline]
pub fn gather(table: Frac) -> Frac {
    table
}

/// A sum is only defined at a COMMON scale. Addends at different fracs must be
/// lifted to `max` first: returning the max here is what makes the lift
/// explicit at the call site instead of implicit in a mismatch.
#[inline]
pub fn sum(a: Frac, b: Frac) -> Frac {
    Frac(a.0.max(b.0))
}

/// `x·c + d` for a constant `c` at `Frac(c)`: the multiply adds scales (`d` must
/// already be lifted to the result's frac).
#[inline]
pub fn affine(x: Frac, c: Frac) -> Frac {
    Frac(x.0 + c.0)
}

/// The wide-exp argument emits INTEGER numerators: frac 0 by construction.
#[inline]
pub fn wide_exp_out() -> Frac {
    Frac::ZERO
}

#[inline]
pub fn cast_out<T: Dyadic>(declared: Frac) -> Option<Frac> {
    (declared.0 <= format_max::<T>().0).then_some(declared)
}

/// The finest frac the format `T` can represent: i.e. its grid floor. FP8 (e4m3)
/// bottoms out at `2^-9`, BF16 at `2^-21`.
pub fn format_max<T: Dyadic>() -> Frac {
    use std::any::TypeId;
    let t = TypeId::of::<T>();
    if t == TypeId::of::<crate::fp8::Fp8>() {
        Frac(9)
    } else if t == TypeId::of::<crate::bf16::Bf16>() {
        Frac(21)
    } else {
        // Unknown format: refuse to invent a bound rather than return a
        // permissive one. A too-large bound is a vacuous check.
        Frac(0)
    }
}

// ---------------------------------------------------------------------------
// The checked decode.
// ---------------------------------------------------------------------------

/// Why a buffer failed to decode at its analytic frac.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Element `index` is not an exact dyadic at `frac` with a mantissa under
    /// [`MANTISSA_BITS`]. Either the frac is wrong for this dataflow, or the
    /// buffer's magnitude has outgrown the field at one shared scale (part B).
    NotRepresentable { index: usize, frac: u32 },
}

/// Decode every element at the ANALYTIC frac, or say which one refused.
///
/// This is the checked replacement for the search. It never asks "what frac
/// would make this work?": it asserts the dataflow's answer and fails loudly.
pub fn decode_at(vals: &[B], f: Frac) -> Result<Vec<(bool, u64)>, DecodeError> {
    let p2 = crate::wide::pow2::<B>(f.0 as i32);
    let mut out = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        match crate::wide::decompose_exact_dyadic_at::<B>(v, p2, MANTISSA_BITS) {
            Some(sm) => out.push(sm),
            None => return Err(DecodeError::NotRepresentable { index: i, frac: f.0 }),
        }
    }
    Ok(out)
}

/// [`decode_at`] without the output: the same verdict and the same (lowest)
/// failing index, in parallel and with no allocation.
pub fn decode_check(vals: &[B], f: Frac) -> Result<(), DecodeError> {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(f.0 as i32);
    match vals
        .par_iter()
        .enumerate()
        .with_min_len(1 << 14)
        .find_first(|(_, v)| crate::wide::decompose_exact_dyadic_at::<B>(**v, p2, MANTISSA_BITS).is_none())
    {
        Some((index, _)) => Err(DecodeError::NotRepresentable { index, frac: f.0 }),
        None => Ok(()),
    }
}

pub fn quantized_frac<T: Dyadic>(v: &[T]) -> Frac {
    use rayon::prelude::*;
    let ceil = frac_ceiling::<T>();
    let par_min = crate::stark::requant_ext::PAR_MIN;
    if v.len() < par_min {
        return Frac(scan_frac(v, ceil));
    }

    let (head, tail) = v.split_at(if ceil.is_some() { par_min } else { 0 });
    let best = scan_frac(head, ceil);
    if Some(best) == ceil {
        return Frac(best);
    }

    Frac(best.max(tail.par_chunks(par_min).map(|c| scan_frac(c, ceil)).max().unwrap_or(0)))
}

#[inline]
fn frac_ceiling<T: Dyadic>() -> Option<u32> {
    use std::any::TypeId;
    (TypeId::of::<T>() == TypeId::of::<crate::fp8::Fp8>()).then(|| format_max::<crate::fp8::Fp8>().0)
}

#[inline]
fn scan_frac<T: Dyadic>(v: &[T], ceil: Option<u32>) -> u32 {
    let one = |q: &T| -> u32 {
        let (_, m, k) = q.dyadic();
        if m != 0 && k < 0 { (-k) as u32 } else { 0 }
    };
    let Some(ceil) = ceil else {
        // No exit to hunt for, so do not pay a branch for one.
        return v.iter().map(one).max().unwrap_or(0);
    };
    let mut best = 0u32;
    for blk in v.chunks(EXIT_BLOCK) {
        best = best.max(blk.iter().map(one).max().unwrap_or(0));
        if best == ceil {
            return best;
        }
    }
    best
}

/// How often [`scan_frac`] tests the ceiling. See its doc for why this is not 1.
const EXIT_BLOCK: usize = 64;

pub fn realized_frac<T: Dyadic>(v: &[T]) -> Frac {
    Frac(
        v.iter()
            .map(|q| {
                let (_, m, k) = q.dyadic();
                if m == 0 {
                    return 0;
                }
                // Reduce to the odd mantissa: the value is unchanged, the
                // exponent rises by the mantissa's trailing zeros.
                let e = k + m.trailing_zeros() as i32;
                if e < 0 {
                    (-e) as u32
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0),
    )
}

pub fn coarsen_to_frac<T: Dyadic>(v: &[T], f: Frac) -> Vec<T> {
    v.iter()
        .map(|&q| {
            let (sg, m, k) = q.dyadic();
            let drop = -(k + f.0 as i32);
            if m == 0 || drop <= 0 {
                return q;
            }
            let d = drop as u32;
            // Round to nearest on the 2^-f grid. `d >= 64` means every bit of the
            // mantissa is below the grid, so the element rounds to zero (or to one
            // ulp, if it is at least half of one).
            let m2 = if d >= 32 { 0u64 } else { ((m as u64) + (1u64 << (d - 1))) >> d };
            T::quantize_dyadic(sg, m2, -(f.0 as i32))
        })
        .collect()
}

pub fn max_magnitude_at(vals: &[B], frac: Frac) -> u64 {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(frac.0 as i32);
    // A max over `u64` is order-free, so the parallel reduction is exact.
    vals.par_chunks(1 << 14)
        .map(|c| {
            let mut m = 0u64;
            for &v in c {
                if let Some((_, mag)) = crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64) {
                    m = m.max(mag);
                }
            }
            m
        })
        .max()
        .unwrap_or(0)
}

pub fn operand_frac<T: Dyadic>(max_mag: u64) -> u32 {
    if max_mag == 0 {
        return 0;
    }
    let (sat_m, sat_k) = T::max_dyadic();
    // `sat_m·2^sat_k` as an exact u128. Every format in the tree has `sat_k >= 0`
    // (fp8 (15,5), bf16 (255,120), fp32 (…,104)); a hypothetical negative `sat_k`
    // would make the threshold a fraction, and rather than invent a rounding we
    // refuse to scale at all: a scale of zero is the pre-existing behaviour.
    if sat_k < 0 || sat_k > 96 {
        return 0;
    }
    let sat = (sat_m as u128) << sat_k;
    let m = max_mag as u128;

    if m <= sat {
        return 0;
    }
    let f0 = m.ilog2() - sat.ilog2();
    if (sat << f0) >= m {
        f0
    } else {
        f0 + 1
    }
}

pub fn block_operand_fracs<T: Dyadic>(mags: &[u64], block: usize) -> Vec<u32> {
    assert!(block > 0, "block size must be positive");
    mags.chunks(block)
        .map(|c| operand_frac::<T>(c.iter().copied().max().unwrap_or(0)))
        .collect()
}

/// The block size the operand edge uses for a buffer of `n` elements: the
/// real-pipeline convention (128, DeepSeek-style) clamped so a tiny CPU-gate
/// tensor is one block and the per-tensor case is recovered exactly.
///
/// A PUBLIC function of the shape alone: prover and verifier compute it, nobody
/// declares it.
pub const OPERAND_BLOCK: usize = 128;

pub fn operand_block(n: usize) -> usize {
    if n == 0 {
        1
    } else {
        OPERAND_BLOCK.min(n)
    }
}

/// Refusal name of a wire-read operand block size the shape cannot give.
pub const H_OP_BLOCK_REFUSAL: &str = "mlp.h_op_block";

/// Refusal name of an exponent-ledger frac sum that leaves u32.
pub const NAME_FRAC_OVERFLOW: &str = "exponent frac sum above u32";

/// A power of two in `1..=OPERAND_BLOCK`, as every `operand_block(2^k)` is.
pub fn h_op_block_plausible(block: usize) -> bool {
    block != 0 && block <= OPERAND_BLOCK && block.is_power_of_two()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightScales {
    pub wq: i32,
    pub wk: i32,
    pub wv: i32,
    pub wo: i32,
    pub gate: i32,
    pub up: i32,
    pub down: i32,
}

impl WeightScales {
    /// All-zero: the identity, i.e. "the codes ARE the weights". The synthetic
    /// fixtures quantize `w_real` directly (no export scale), so this is their
    /// honest reading, not a placeholder.
    pub const NONE: WeightScales = WeightScales { wq: 0, wk: 0, wv: 0, wo: 0, gate: 0, up: 0, down: 0 };
}

/// The effective frac of a per-tensor-scaled fp8 weight tensor: the tensor
/// denotes `code·2^-s`, so it is a dyadic exactly `s` fracs finer than its code
/// grid.
///
/// Total in both directions. `s < 0` (a tensor whose codes were scaled DOWN)
/// makes the values coarser, and a frac cannot go below 0: but at 0 the values
/// are integers, which is the coarsest true reading there is, so the floor is
/// EXACT rather than a conservative over-declaration.
pub fn scaled_weight_frac(code_frac: Frac, s: i32) -> Frac {
    Frac((code_frac.get() as i64 + s as i64).max(0) as u32)
}

pub fn scaled_weight_leaf_frac<T: Dyadic>(w: &[T], s: i32) -> Option<Frac> {
    use rayon::prelude::*;
    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    let one = |q: &T| -> Option<u32> {
        let f = q.to_field::<B>();
        let v = match inv {
            Some(i) => f * i,
            None => f,
        };
        if v.is_zero() {
            return Some(LEAF_FRAC_MAX);
        }
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, LEAF_FRAC_MAX, LEAF_MAG_MAX)?;
        Some(if m != 0 { m.trailing_zeros() } else { LEAF_FRAC_MAX })
    };
    let drop = if w.len() >= crate::stark::requant_ext::PAR_MIN {
        w.par_iter().map(one).try_reduce(|| LEAF_FRAC_MAX, |a, b| Some(a.min(b)))?
    } else {
        w.iter().map(one).try_fold(LEAF_FRAC_MAX, |a, b| b.map(|b| a.min(b)))?
    };
    Some(Frac(LEAF_FRAC_MAX - drop.min(LEAF_FRAC_MAX)))
}

pub fn scaled_weight_field<T: Dyadic>(w: &[T], s: i32) -> Vec<B> {
    use rayon::prelude::*;
    // `None` keeps the `s == 0` fast path free of the multiply the original
    // avoided; the branch is loop-invariant and hoisted.
    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    let one = |q: &T| -> B {
        let f = q.to_field::<B>();
        match inv {
            Some(i) => f * i,
            None => f,
        }
    };
    if w.len() >= crate::stark::requant_ext::PAR_MIN {
        w.par_iter().map(one).collect()
    } else {
        w.iter().map(one).collect()
    }
}

/// How many significant bits a derived RMSNorm row scale must carry, at every
/// site, whatever that site's activation magnitude.
///
/// Six is the training path's long-standing `TARGET_SCALE_BITS`
/// (`resident::model::train_sound::rms_site`); the constant lives here so the
/// inference and training derivations cannot drift (`fix-one-grep-for-siblings`).
pub const ROW_SCALE_TARGET_BITS: u32 = 6;

pub fn row_scale_frac(rms: &[f64], target_bits: u32) -> Option<Frac> {
    // Rows with a zero rms carry no information about `k` (their scale is the
    // fallback `r = 1`), so they must not veto one.
    let live: Vec<f64> = rms.iter().copied().filter(|r| *r > 0.0 && r.is_finite()).collect();
    if live.is_empty() {
        return Some(Frac::ZERO);
    }
    let floor = (1u64 << target_bits) as f64;
    (0..=MANTISSA_BITS)
        .find(|&k| live.iter().all(|&r| (2f64.powi(k as i32) / r).round() >= floor))
        .map(Frac)
}

/// The per-row RMS of a `rows × cols` activation, decoded at its own frac.
///
/// f64 is exact enough for a SCALE: the row scale is a rounded rsqrt whose
/// accuracy target is [`ROW_SCALE_TARGET_BITS`] bits, and f64 carries 53. The
/// values it reads are exact dyadics by construction, so nothing is being
/// estimated except the square root itself.
pub fn row_rms(x: &[B], frac: Frac, rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(x.len(), rows * cols, "row_rms: shape");
    let unit = 2f64.powi(-(frac.0 as i32));
    (0..rows)
        .map(|i| {
            let ms: f64 = x[i * cols..(i + 1) * cols]
                .iter()
                .map(|&v| {

                    let m = crate::wide::decompose_exact_dyadic::<B>(v, frac.0, 64)
                        .map_or(0u64, |(_, m)| m);
                    let a = m as f64 * unit;
                    a * a
                })
                .sum::<f64>()
                / cols as f64;
            ms.sqrt()
        })
        .collect()
}

pub fn rmsnorm_row_scales(
    x: &[B],
    frac: Frac,
    rows: usize,
    cols: usize,
    target_bits: u32,
) -> (Vec<B>, Frac) {
    if target_bits == 0 {
        return (vec![B::from(1u64); rows], Frac::ZERO);
    }
    let rms = row_rms(x, frac, rows, cols);
    let k = row_scale_frac(&rms, target_bits).unwrap_or_else(|| {
        let (lo, hi) = rms.iter().copied().filter(|r| *r > 0.0).fold(
            (f64::INFINITY, 0f64),
            |(lo, hi), r| (lo.min(r), hi.max(r)),
        );
        panic!(
            "no shared row-scale exponent k <= {MANTISSA_BITS} gives every row \
             {target_bits} significant bits of RMSNorm scale (row rms spans {lo:.3e} \
             .. {hi:.3e} over {rows} rows). The site's activation has run away; see \
             scale::row_scale_frac (wall #4)."
        )
    });
    let two_k = 2f64.powi(k.0 as i32);
    let r = rms
        .iter()
        .map(|&rms_i| {
            // A zero row would divide by zero; `r = 1` is what an un-normalized
            // row means anyway, and it cannot be the row that pinned `k`.
            let scale = if rms_i > 0.0 { two_k / rms_i } else { two_k };
            let rm = (scale.round().max(1.0) as u64) | 1;
            crate::wide::fixed_point_to_field::<B>(false, rm, k.0)
        })
        .collect();
    (r, k)
}

pub fn tighten(vals: &[B], analytic: Frac) -> Option<Frac> {
    let mut drop = analytic.0;
    for &v in vals {
        if v.is_zero() {
            continue;
        }
        // NOTE: no early exit. `drop` may already be 0, but every remaining
        // element still has to prove it decodes at `analytic`: that check IS
        // the fail-closed contract, not a by-product of computing the frac.
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, analytic.0, MANTISSA_BITS)?;
        if m != 0 {
            drop = drop.min(m.trailing_zeros());
        }
    }
    Some(Frac(analytic.0 - drop))
}

/// Width of the widest mantissa the buffer carries AT `frac`: the quantity the
/// 62-bit budget is about. `None` if some element does not decode there.
/// One decompose per element; no search.
pub fn mantissa_bits_at(vals: &[B], frac: Frac) -> Option<u32> {
    let mut w = 0u32;
    for &v in vals {
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, frac.0, MANTISSA_BITS)?;
        w = w.max(64 - m.max(1).leading_zeros());
    }
    Some(w)
}

/// How far a leaf scan looks. A class-1 leaf is a quantized tensor or a host
/// scalar table, never an accumulator, so its exponent is small; 40 is far above
/// bf16's grid floor (21) and still leaves 22 bits of mantissa before the budget.
pub const LEAF_FRAC_MAX: u32 = 40;

pub const LEAF_MAG_MAX: u32 = 52;

pub fn leaf_frac(vals: &[B]) -> Option<Frac> {
    use rayon::prelude::*;
    // The cap is LEAF_MAG_MAX, not MANTISSA_BITS: at 62 it cannot fire (see
    // LEAF_MAG_MAX's doc: 2^62 is within a factor of two of p/2), and a cap
    // that cannot fire is the defect class this module exists to kill.
    //
    // `LEAF_FRAC_MAX` is the identity of the `min`, and it is exactly what the
    // serial loop's `continue` contributed for a zero element / a zero mantissa.
    let one = |v: &B| -> Option<u32> {
        if v.is_zero() {
            return Some(LEAF_FRAC_MAX);
        }
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(*v, LEAF_FRAC_MAX, LEAF_MAG_MAX)?;
        Some(if m != 0 { m.trailing_zeros() } else { LEAF_FRAC_MAX })
    };
    let drop = if vals.len() >= crate::stark::requant_ext::PAR_MIN {
        vals.par_iter().map(one).try_reduce(|| LEAF_FRAC_MAX, |a, b| Some(a.min(b)))?
    } else {
        vals.iter().map(one).try_fold(LEAF_FRAC_MAX, |a, b| b.map(|b| a.min(b)))?
    };
    Some(Frac(LEAF_FRAC_MAX - drop.min(LEAF_FRAC_MAX)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafReading {
    /// Exactly [`leaf_frac`]'s answer.
    frac: Frac,
    /// Exactly `required_mantissa_bits(vals, frac)`: see the equivalence gate
    /// `the_fused_leaf_reading_is_the_two_scans_it_replaces`.
    mantissa_bits: u32,
}

impl LeafReading {
    /// The shared dyadic frac: exactly [`leaf_frac`]'s answer.
    pub fn frac(self) -> Frac {
        self.frac
    }

    /// The widest integer mantissa at [`Self::frac`], in bits.
    pub fn mantissa_bits(self) -> u32 {
        self.mantissa_bits
    }
}

fn leaf_drop_and_mantissa(v: B) -> Option<(u32, u64)> {
    if v.is_zero() {
        return Some((LEAF_FRAC_MAX, 0));
    }
    let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, LEAF_FRAC_MAX, LEAF_MAG_MAX)?;
    // A zero mantissa left `drop` alone in the serial loop; the identity element
    // does the same here. `max_m.max(0)` is likewise a no-op.
    //
    // **THE `.min(LEAF_FRAC_MAX)` IS LOAD-BEARING AND IS NOT THE IDENTITY.** The
    // serial loop seeded `drop = LEAF_FRAC_MAX` and only ever took a `min`, so it
    // CLAMPED. `m` may carry up to `bits(LEAF_MAG_MAX)` trailing zeros: an
    // integer-valued weight such as `m = 2^51`, i.e. the value `2^11`: so an
    // uncapped `51` would answer a NEGATIVE frac where the serial loop answered 0.
    Some((if m != 0 { m.trailing_zeros().min(LEAF_FRAC_MAX) } else { LEAF_FRAC_MAX }, m))
}

pub fn leaf_frac_and_mantissa_bits(vals: &[B]) -> Option<LeafReading> {
    use rayon::prelude::*;

    let one = |v: &B| leaf_drop_and_mantissa(*v);
    let ident = || Some((LEAF_FRAC_MAX, 0u64));
    let comb = |a: Option<(u32, u64)>, b: Option<(u32, u64)>| match (a, b) {
        (Some((d0, m0)), Some((d1, m1))) => Some((d0.min(d1), m0.max(m1))),
        _ => None,
    };

    let folded = if vals.len() >= crate::stark::requant_ext::PAR_MIN {
        vals.par_iter().map(one).reduce(ident, comb)
    } else {
        vals.iter().map(one).fold(ident(), comb)
    };
    let (drop, max_m) = folded?;
    // `>> drop` is exact for every element by the definition of `drop`.
    let widest = max_m >> drop;
    let mantissa_bits = if vals.is_empty() {
        0
    } else {
        // `widest.max(1)` mirrors `required_mantissa_bits`' `m.max(1)`, which
        // charges a zero element one bit. It is the ONLY floor here: any nonzero
        // `widest` already yields >= 1, so a second outer `.max(1)` would be a
        // guard that cannot fire.
        64 - widest.max(1).leading_zeros()
    };
    Some(LeafReading { frac: Frac(LEAF_FRAC_MAX - drop), mantissa_bits })
}

/// **DIAGNOSTIC / REFERENCE ONLY: this one really is a scan, and a scan aliases.**
///
/// The buffer's shared dyadic frac as the max over elements of each element's
/// mantissa-minimising frac ([`min_mantissa_frac`]). Correct whenever every
/// element's true frac is `≤ max_scan` AND its mantissa is narrow; **wrong, with
/// no signal, otherwise**: see [`min_mantissa_frac`]'s "when it aliases".
/// [`leaf_frac`] is the fail-closed replacement and is what the dataflow calls;
/// this stays for the independent reference and the `ZKML_FRAC_TRACE` reports,
/// where a heuristic reading is the point.
pub fn observed_frac(vals: &[B], max_scan: u32) -> Option<Frac> {
    let mut f = 0u32;
    for &v in vals {
        if v.is_zero() {
            continue;
        }
        let (k, _) = min_mantissa_frac(v, max_scan)?;
        f = f.max(k);
    }
    Some(Frac(f))
}

pub fn buffer_budget(vals: &[B], max_scan: u32) -> (u32, u32, usize) {
    let (mut shared, mut off) = (0u32, 0usize);
    for &v in vals {
        match min_mantissa_frac(v, max_scan) {
            Some((f, _)) => shared = shared.max(f),
            None => off += 1,
        }
    }
    let mut mag = 0u32;
    for &v in vals {
        if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, shared, MANTISSA_BITS) {
            mag = mag.max(64 - m.max(1).leading_zeros());
        } else if !v.is_zero() {
            // Cannot even be represented at the shared frac under the budget ,
            // report the ceiling so the caller sees the overflow rather than a
            // silently small number.
            mag = mag.max(MANTISSA_BITS + 1);
        }
    }
    (shared, mag, off)
}

/// The Fiat–Shamir domain tag for the exponent ledger, in the repo's
/// `zkml/<name>/vN` convention (matching `zkml_proto::cast::CAST_FRAC_TAG`). A
/// distinct tag matters: the fracs are `u32`s, and absorbing bare `u32`s into a
/// transcript that also absorbs indices and lengths is how a collision between
/// "this is an exponent" and "this is a row count" gets built.
pub const EXP_LEDGER_TAG: &[u8] = b"zkml/dyadic-exp-ledger/v1";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExponentLedger {
    entries: Vec<(&'static str, u32)>,
}

impl ExponentLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one public exponent. `site` is a stable tag, not free text: it is
    /// absorbed, so renaming a site changes the transcript.
    pub fn push(&mut self, site: &'static str, frac: u32) -> &mut Self {
        self.entries.push((site, frac));
        self
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[(&'static str, u32)] {
        &self.entries
    }

    /// Absorb the whole ledger under [`EXP_LEDGER_TAG`]. Length-prefixed and
    /// site-tagged so that two different ledgers cannot serialise the same way
    /// by splitting differently.
    pub fn absorb(&self, t: &mut crate::transcript::Transcript) {
        self.absorb_tagged(EXP_LEDGER_TAG, t);
    }

    /// [`Self::absorb`] under another domain tag, with the same framing.
    pub fn absorb_tagged(&self, tag: &[u8], t: &mut crate::transcript::Transcript) {
        t.absorb_bytes(tag);
        t.absorb_u64s(&[self.entries.len() as u64]);
        for (site, frac) in &self.entries {
            t.absorb_bytes(site.as_bytes());
            t.absorb_u64s(&[site.len() as u64, *frac as u64]);
        }
    }
}

pub fn min_mantissa_frac(v: B, max_scan: u32) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32)> = None;
    for f in 0..=max_scan {
        if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, f, MANTISSA_BITS) {
            let mb = 64 - m.max(1).leading_zeros();
            if best.is_none_or(|(_, b)| mb < b) {
                best = Some((f, mb));
            }
        }
    }
    best
}

/// Per-cast-site budget report under `ZKML_FRAC_TRACE`: the DECLARED frac, the
/// worst mantissa the declaration actually produces, and the worst true frac in
/// the buffer. `declared_mag` is the number this rework has to keep under 62;
/// `true_frac` is what the deleted search would have returned.
///
/// Buffer-wide (it always was), but the `true_frac*` columns are HEURISTIC ,
/// they come from [`min_mantissa_frac`]. `declared_mag_bits` is exact.
pub fn trace_cast_site(vals: &[B], declared: u32) {
    if !crate::runtime::flag("ZKML_FRAC_TRACE") {
        return;
    }
    let (mut worst_declared, mut worst_true, mut worst_sum, mut offgrid) = (0u32, 0u32, 0u32, 0usize);
    for &v in vals {
        if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, declared, MANTISSA_BITS) {
            worst_declared = worst_declared.max(64 - m.max(1).leading_zeros());
        }
        match min_mantissa_frac(v, 62) {
            Some((f, mb)) => {
                worst_true = worst_true.max(f);
                worst_sum = worst_sum.max(f + mb);
            }
            None => offgrid += 1,
        }
    }
    eprintln!(
        "[FRACSITE] n={} declared={declared} declared_mag_bits={worst_declared} \
         true_frac_max={worst_true} true_frac+mag_max={worst_sum} offgrid={offgrid} \
         budget={MANTISSA_BITS}",
        vals.len()
    );
}

pub const HEADROOM_WARN_BITS: u32 = 4;

static HEADROOM_WARNED: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
    std::sync::Mutex::new(None);

/// `true` the first time this `tag` is seen. Off the hot path: only reached
/// once a site is already within [`HEADROOM_WARN_BITS`] of the budget.
fn headroom_warn_is_new(tag: &str) -> bool {
    let mut g = match HEADROOM_WARNED.lock() {
        Ok(g) => g,
        // A diagnostic latch must never cascade someone else's panic.
        Err(poisoned) => poisoned.into_inner(),
    };
    g.get_or_insert_with(std::collections::HashSet::new).insert(tag.to_string())
}

pub fn check_headroom(tag: &str, mantissa_bits: u32) {
    if mantissa_bits > MANTISSA_BITS {
        panic_over_budget(tag, mantissa_bits, "");
    }
    if MANTISSA_BITS - mantissa_bits < HEADROOM_WARN_BITS && headroom_warn_is_new(tag) {
        eprintln!(
            "[DYADIC] {tag}: mantissa {mantissa_bits}/{MANTISSA_BITS} bits, {} bits of margin left.",
            MANTISSA_BITS - mantissa_bits
        );
    }
}

/// The single source of the over-budget panic text, so [`check_headroom`] and
/// [`guard_budget`] cannot drift apart on which escape hatch they name.
fn panic_over_budget(tag: &str, mantissa_bits: u32, detail: &str) -> ! {
    panic!(
        "{tag}: mantissa needs {mantissa_bits} bits against a {MANTISSA_BITS}-bit budget.{detail} \
         Do NOT raise MANTISSA_BITS: 63 and 64 are vacuous over Goldilocks."
    )
}

fn integer_reading(vals: &[B], frac: Frac) -> Option<(u32, u32)> {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(frac.0 as i32);
    // (need, drop, any, multi-limb): max, min, or, or; order-free.
    let scan = |c: &[B]| {
        let (mut need, mut drop, mut any, mut bad) = (0u32, u32::MAX, false, false);
        for &v in c {
            match crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64) {
                Some((_, m)) if m != 0 => {
                    any = true;
                    need = need.max(64 - m.leading_zeros());
                    drop = drop.min(m.trailing_zeros());
                }
                Some(_) => {}
                None => bad = true, // multi-limb: impossible over Goldilocks
            }
        }
        (need, drop, any, bad)
    };
    let (need, drop, any, bad) = vals.par_chunks(1 << 14).map(scan).reduce(
        || (0u32, u32::MAX, false, false),
        |a, b| (a.0.max(b.0), a.1.min(b.1), a.2 | b.2, a.3 | b.3),
    );
    if bad {
        return Some((64, 0));
    }
    any.then(|| (need, drop.min(frac.0)))
}

/// The evidence an over-budget buffer offers, and BOTH levers it could need.
///
/// # Why this reports instead of classifying
///
/// A buffer over the budget is either (A) a genuine dyadic that is simply too
/// wide, which only a ROUNDING removes, or (B) not a dyadic at this declaration
/// at all, which no rounding touches. Two discriminators were tried and both were
/// wrong, in instructive ways:
///
/// * "are the elements placeable by [`min_mantissa_frac`]?": that scan caps at
///   [`MANTISSA_BITS`] and therefore **cannot see an over-budget true frac at
///   all** (review R8; the retracted "77 bits" was this blindness). It called a
///   genuine 63-bit dyadic a loose bound.
/// * the same scan at cap 64, where an over-budget dyadic IS visible: but a WIDE
///   mantissa has narrower ALIASES (review R1), so a genuine 63-bit dyadic at
///   frac 54 reports a best reading of 57 and gets called an alias anyway. At
///   real-dims widths (45-63 bits) roughly a quarter of a genuine buffer's
///   elements have a narrower alias, so no threshold separates the cases.
///
/// The two are not reliably distinguishable from the field values, and asserting
/// a verdict that is wrong a quarter of the time is worse than handing over the
/// numbers. So: report the readings, name both levers with the tell for each, and
/// let the reader look at the dataflow: which is the only place the answer
/// actually lives. HEURISTIC, and only a panic message.
///
/// Sampled at 256 elements; this runs 63 decomposes each and the caller is on its
/// way to aborting.
fn over_budget_diagnosis(vals: &[B], analytic: Frac, declared: Frac, drop: u32) -> String {
    const SAMPLE: usize = 256;
    let (mut narrowest, mut widest_best, mut n) = (64u32, 0u32, 0usize);
    for &v in vals.iter().take(SAMPLE) {
        if v.is_zero() {
            continue;
        }
        n += 1;
        let mut best = 64u32;
        for k in 0..=62u32 {
            if let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, k, 64) {
                best = best.min(64 - m.max(1).leading_zeros());
            }
        }
        narrowest = narrowest.min(best);
        widest_best = widest_best.max(best);
    }
    format!(
        " The declaration this site would make is frac {} ({drop} fracs tightened off the \
         analytic {}). Over {n} sampled elements the narrowest reading at ANY frac runs \
         {narrowest}..{widest_best} bits. TWO different faults produce this, they are not \
         reliably distinguishable from the values, and they need OPPOSITE fixes: \
         (A) the REPRESENTATION WALL — the values are real and simply \
         too wide, cured only by a ROUNDING: take the §2.2 escape hatch, a proven bf16 cast \
         before this buffer is consumed (the `cast_reduce::<Bf16>` on `out` in \
         resident::layer_sound / `out_c` in resident::model::faithful_inference), or if that is already \
         on here, quantize the SiLU table to fp8 (~12 bits). The tell is that the buffer's \
         magnitudes are CLUSTERED and the widest-best reading is near {}. \
         (B) a WRONG UPSTREAM EXPONENT — the buffer is not a dyadic at this declaration, so no \
         renormalisation helps and the widths above are meaningless. The tell is that the \
         readings are spread up against 63-64, because an aliased element is uniform in the \
         centred range. Check the analytic chain that produced frac {} before reaching for a \
         rounding.",
        declared.0,
        analytic.0,
        required_mantissa_bits(vals, declared),
        analytic.0,
    )
}

/// The mantissa width the buffer ACTUALLY needs at `frac`, with no cap: the
/// honest reading of "how far over budget are we", which [`mantissa_bits_at`]
/// cannot give because it returns `None` the moment an element passes 62 bits.
///
/// Discharged in the INTEGER domain (§2.4): `decompose_exact_dyadic` with a 64-bit
/// cap is a total function over Goldilocks (every element has a single-limb
/// representative), so this always answers, and the answer is `64 − leading_zeros`
/// of that integer.
pub fn required_mantissa_bits(vals: &[B], frac: Frac) -> u32 {
    use rayon::prelude::*;
    let p2 = crate::wide::pow2::<B>(frac.0 as i32);
    // A max over `u32` is order-free, so the parallel reduction is exact.
    vals.par_chunks(1 << 14)
        .map(|c| {
            let mut w = 0u32;
            for &v in c {

                if let Some((_, m)) = crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64) {
                    w = w.max(64 - m.max(1).leading_zeros());
                } else {
                    w = w.max(64);
                }
            }
            w
        })
        .max()
        .unwrap_or(0)
}

pub fn guard_budget(tag: &str, vals: &[B], analytic: Frac) -> Result<Frac, String> {
    let Some((need, drop)) = integer_reading(vals, analytic) else {
        return Ok(Frac::ZERO); // all-zero buffer: `tighten`'s answer too
    };
    let f = Frac(analytic.0 - drop);
    let declared_bits = need - drop;
    if declared_bits > MANTISSA_BITS {
        panic_over_budget(tag, declared_bits, &over_budget_diagnosis(vals, analytic, f, drop));
    }
    check_headroom(tag, declared_bits);
    decode_check(vals, f).map_err(|e| {
        let DecodeError::NotRepresentable { index, .. } = e;
        format!(
            "{tag}: element {index} does not decode at the frac this site is about to declare \
             ({}), tightened from the analytic {} — the ANALYTIC EXPONENT IS WRONG UPSTREAM; \
             chase the declaration, no renormalisation helps",
            f.0, analytic.0,
        )
    })?;
    Ok(f)
}

/// Named budget report for one intermediate buffer, under `ZKML_FRAC_TRACE`.
/// HEURISTIC: [`buffer_budget`] is a scan; see [`min_mantissa_frac`].
pub fn trace_buffer(tag: &str, vals: &[B]) {
    if !crate::runtime::flag("ZKML_FRAC_TRACE") {
        return;
    }
    let (f, m, off) = buffer_budget(vals, 62);
    eprintln!(
        "[FRACBUF] {tag} n={} shared_frac={f} shared_mantissa_bits={m} offgrid={off} \
         budget={MANTISSA_BITS} {}",
        vals.len(),
        if m > MANTISSA_BITS { "OVER" } else { "ok" }
    );
}

pub fn trace_magnitude(tag: &str, vals: &[B], frac: Frac) {
    if !crate::runtime::flag("ZKML_FRAC_TRACE") {
        return;
    }
    let (mut max, mut sq, mut n, mut offgrid) = (0f64, 0f64, 0usize, 0usize);
    let scale = 2f64.powi(-(frac.0 as i32));
    for &v in vals {
        match crate::wide::decompose_exact_dyadic::<B>(v, frac.0, 64) {
            Some((_, m)) => {
                let a = m as f64 * scale;
                max = max.max(a);
                sq += a * a;
                n += 1;
            }
            None => offgrid += 1,
        }
    }
    let rms = if n > 0 { (sq / n as f64).sqrt() } else { 0.0 };
    eprintln!(
        "[MAG] {tag} n={} frac={} max=2^{:.1} ({max:.3e}) rms=2^{:.1} ({rms:.3e}) \
         crest={:.1} bits offgrid={offgrid}",
        vals.len(),
        frac.0,
        max.max(f64::MIN_POSITIVE).log2(),
        rms.max(f64::MIN_POSITIVE).log2(),
        (max / rms.max(f64::MIN_POSITIVE)).log2(),
    );
}

// ---------------------------------------------------------------------------
// The fp8 matmul's WIDE FRAC: was `zkml_proto::attention`, which re-exports it
// now. It crossed with `stark::mlp::ext`'s verifier half, which reads it.
// ---------------------------------------------------------------------------

/// FP8 products carry at most 2^-18 scale (two min-exponent factors),
/// so exact matmul outputs over FP8 inputs are dyadics at 18 frac bits.
pub const FP8_PRODUCT_FRAC_BITS: u32 = 18;

pub fn fp8_wide_frac(s_a: i32, s_w: i32) -> u32 {
    let f = FP8_PRODUCT_FRAC_BITS as i32 + s_a + s_w;
    assert!(f >= 0, "wide frac bits went negative: {f} (s_a {s_a}, s_w {s_w})");
    f as u32
}
