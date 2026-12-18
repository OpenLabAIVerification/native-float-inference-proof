use ark_ff::PrimeField;
use std::any::TypeId;
use std::cmp::Ordering;

#[inline]
#[track_caller]
pub fn nan_is_not_provable(x: f64, site: &'static str) {
    if x.is_nan() {
        panic!(
            "{site}: NaN is not a provable value. The dyadic formats reserve no NaN \
             code, so this cast has no correct result and MUST NOT silently produce \
             one (it used to produce exactly 1.0, the multiplicative identity). A NaN \
             here means the computation being proven has already diverged -- fix the \
             producer (a diverged step, an overflowing master-weight update, or a 0/0 \
             in a normalizer). See dyadic::nan_is_not_provable."
        );
    }
}

/// Position of the leading 1 bit of `mag` (mag > 0): `floor(log2(mag))`. So for
/// a value `mag * 2^exp2`, `floor(log2 value) = leading_pos(mag) + exp2`,
/// exactly -- the integer replacement for `abs.log2().floor()`.
#[inline]
pub fn leading_pos(mag: u64) -> i32 {
    debug_assert!(mag > 0);
    63 - mag.leading_zeros() as i32
}

/// Round-half-up of `num / 2^sh` for nonnegative `num` (== round-half-away
/// from zero, since `num >= 0`). Bit `sh-1` of `num` is set iff the discarded
/// fractional part is `>= 1/2`, so the result is `floor + that bit`.
#[inline]
pub fn round_shr(num: u128, sh: u32) -> u128 {
    if sh == 0 {
        num
    } else if sh <= 127 {
        (num >> sh) + ((num >> (sh - 1)) & 1)
    } else if sh == 128 {
        // num < 2^128, so num/2^128 < 1; rounds to 1 iff num >= 2^127.
        (num >> 127) & 1
    } else {
        0
    }
}

/// Compare `mag_a * 2^e_a` against `mag_b * 2^e_b` (both magnitudes > 0)
/// exactly, without ever materializing the (possibly huge/negative) powers of
/// two -- the integer replacement for the `abs >= max_value` float comparison.
#[inline]
pub(crate) fn cmp_mag(mag_a: u64, e_a: i32, mag_b: u64, e_b: i32) -> Ordering {
    let top_a = leading_pos(mag_a) + e_a;
    let top_b = leading_pos(mag_b) + e_b;
    if top_a != top_b {
        return top_a.cmp(&top_b);
    }
    // Equal leading positions => |e_a - e_b| <= 63, so aligning in u128 is safe.
    if e_a >= e_b {
        ((mag_a as u128) << (e_a - e_b)).cmp(&(mag_b as u128))
    } else {
        (mag_a as u128).cmp(&((mag_b as u128) << (e_b - e_a)))
    }
}

/// Static description of a `Dyadic` format's rounding geometry, so the integer
/// quantization core can be written once and reused for FP8/BF16/FP16.
pub(crate) struct QParams {
    pub bias: i32,
    pub mant_bits: u32,
    /// Exponent field / mantissa field of the max representable value.
    pub max_exp: u32,
    pub max_mant_field: u32,
    /// `(magnitude, exp)` of the max representable value, for the saturation
    /// comparison (`max_dyadic()`).
    pub sat_mant: u64,
    pub sat_k: i32,
    /// Formats with a subnormal range (FP8/FP16). BF16 has none (FTZ instead).
    pub has_subnormals: bool,
    /// Flush-to-zero exponent (BF16): `|value| < 2^ftz_exp` -> +ZERO.
    pub ftz_exp: Option<i32>,
    /// Ties to even (OCP E4M3, statement v1.3) instead of ties away.
    pub ties_even: bool,
}

/// Round-half-even of `num / 2^sh` for nonnegative `num`.
#[inline]
pub fn round_shr_even(num: u128, sh: u32) -> u128 {
    if sh == 0 {
        return num;
    }
    if sh > 128 {
        return 0;
    }
    let q = if sh == 128 { 0 } else { num >> sh };
    let rem = if sh == 128 { num } else { num & ((1u128 << sh) - 1) };
    let half = 1u128 << (sh - 1);
    if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
}

/// Integer quantization core: given `|value| = magnitude * 2^exp2`, return the
/// `(exp_field, mantissa_field)` of the format, bit-identical to the f64
/// `quantize` on that value. `None` means "collapses to +ZERO" (true zero, or
/// a BF16 flush-to-zero) -- the caller drops the sign. `Some((0, m))` for a
/// subnormal (including one that rounds to `m == 0`) KEEPS the caller's sign,
/// matching the f64 path which returns a signed subnormal zero there.
pub(crate) fn quantize_fields(magnitude: u64, exp2: i32, p: &QParams) -> Option<(u32, u32)> {
    if magnitude == 0 {
        return None;
    }
    let l = leading_pos(magnitude);
    let top = l + exp2; // = floor(log2 |value|)

    // Flush-to-zero (BF16): |value| < 2^ftz_exp <=> floor(log2 |value|) <= ftz_exp - 1.
    if let Some(ftz) = p.ftz_exp {
        if top <= ftz - 1 {
            return None;
        }
    }
    // Saturation: |value| >= max representable.
    if cmp_mag(magnitude, exp2, p.sat_mant, p.sat_k) != Ordering::Less {
        return Some((p.max_exp, p.max_mant_field));
    }
    // Subnormal range (FP8/FP16): |value| < 2^(1-bias) <=> floor(log2) <= -bias.
    if p.has_subnormals && top <= -p.bias {
        // scaled = |value| / 2^(1-bias) * 2^mant_bits = magnitude * 2^(exp2 + mant_bits + bias - 1).
        let scaled_exp = exp2 + p.mant_bits as i32 + p.bias - 1;
        let mant = if scaled_exp >= 0 {
            // Bounded < 2^mant_bits in the subnormal range, so no overflow.
            (magnitude as u128) << (scaled_exp as u32)
        } else {
            let sh = (-scaled_exp) as u32;
            if p.ties_even { round_shr_even(magnitude as u128, sh) } else { round_shr(magnitude as u128, sh) }
        };
        if mant >= (1u128 << p.mant_bits) {
            // Rounded up across the subnormal/normal boundary -> first normal.
            return Some((1, 0));
        }
        return Some((0, mant as u32));
    }
    // Normal range: mantissa = round((magnitude - 2^L) / 2^L * 2^mant_bits).
    // exp_field = floor(log2) + bias is guaranteed in [1, max_exp] here.
    let mut exp_field = top + p.bias;
    let num = ((magnitude - (1u64 << l)) as u128) << p.mant_bits;
    let mut mant = if p.ties_even { round_shr_even(num, l as u32) } else { round_shr(num, l as u32) };
    if mant >= (1u128 << p.mant_bits) {
        // Mantissa carried into the next exponent bucket.
        exp_field += 1;
        if exp_field > p.max_exp as i32 {
            // UNREACHABLE: see the twins in `bf16.rs` / `fp16.rs` / `fp8.rs` and
            // `the_quantizer_carry_backstop_is_unreachable_because_saturation_fires_first`.
            // Sweep mutation M9 turned all four into `panic!` and 934/934 stayed
            // green; a 2.05M-input adversarial probe never reached any of them.
            return Some((p.max_exp, p.max_mant_field));
        }
        mant = 0;
    }
    Some((exp_field as u32, mant as u32))
}

// `PartialEq` is required by [`Dyadic::is_canonical`], which decides whether a
// struct IS the decode of some packed encoding. Value equality (`dyadic()`) is
// not enough: `Fp8 { exp: 0, mantissa: 8 }` denotes exactly the same number as
// the canonical `Fp8 { exp: 1, mantissa: 0 }` while still being an illegal
// encoding whose `to_bits` trips its own `debug_assert`. Every format in the
// crate already derives it.
pub trait Dyadic: Copy + PartialEq + Send + Sync + 'static {
    /// Exact value as `sign * mantissa_int * 2^k`.
    fn dyadic(self) -> (bool, u32, i32);
    /// Round-to-nearest quantization of a real, clamped to the range.
    fn quantize(x: f64) -> Self;

    /// Round-to-nearest quantization of the exact dyadic value
    /// `(-1)^sign * magnitude * 2^exp2`. The default reconstructs the value in
    /// f64 and defers to `quantize` (kept for wide-alphabet formats); the
    /// small-alphabet float formats (FP8/BF16/FP16) override this with a
    /// float-free integer path that is bit-identical to the default over the
    /// cast domain (`magnitude < 2^53`) and portable to a GPU kernel.
    fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Self {
        let real = (magnitude as f64) * 2f64.powi(exp2) * if sign { -1.0 } else { 1.0 };
        Self::quantize(real)
    }
    /// `(mantissa_int, k)` of the maximum representable magnitude, for the
    /// saturation branch of the rounding check.
    fn max_dyadic() -> (u32, i32);

    const LEAN_ALPHABET: Option<crate::committed_cast_lean::Alphabet> = None;

    /// Can a cast site producing THIS format take the committed (Design L)
    /// discharge? Exactly `LEAN_ALPHABET.is_some()`; kept as a named const
    /// because the census and the leak harness assert on it by name.
    const COMMITTED_CAST_CAPABLE: bool = Self::LEAN_ALPHABET.is_some();

    /// Width of the format's packed encoding when the alphabet is small
    /// enough to serve `to_field` from an exhaustive cached table (2^bits
    /// entries per field type). `None` = compute the embedding directly.
    fn table_bits() -> Option<u32> {
        None
    }
    /// Packed encoding, the index into the embedding table: injective on the
    /// alphabet and `< 2^table_bits()`. Required when `table_bits()` is `Some`.
    ///
    /// **TOTAL, and it MASKS each field to the width `from_bits` reads.** Every
    /// implementation used to OR the fields and carry a `debug_assert!` on their
    /// ranges, which made two things true at once: `to_bits` disagreed with
    /// `from_bits` about what a wide field means (an out-of-range mantissa
    /// SPILLED into the exponent, which is the aliasing hazard
    /// [`Dyadic::is_canonical`]'s doc describes), and the assert was a
    /// prover-side tripwire that ABORTED A DEBUG-BUILD VERIFIER on a forged
    /// struct. `to_field` used to dodge it with a `cfg!(debug_assertions)`
    /// branch; the Fiat-Shamir reveal record now packs the target through here
    /// on BOTH sides, so dodging was no longer available and the tripwire had to
    /// go. Masking is what `from_bits` already did, so the round-trip
    /// `from_bits(to_bits(x)) == x` still holds exactly on the canonical
    /// alphabet: which is the property every caller actually tests.
    fn to_bits(self) -> u32 {
        unreachable!("to_bits on a format without a packed encoding")
    }
    /// Inverse of `to_bits`, used to enumerate the alphabet at table build.
    fn from_bits(_bits: u32) -> Self {
        unreachable!("from_bits on a format without a packed encoding")
    }

    fn is_canonical(self) -> bool {
        match Self::table_bits() {
            // No packed encoding => no alphabet to fall out of, and `to_field`
            // uses the direct formula.
            None => true,
            Some(bits) => {
                let key = self.dyadic();
                let index = canonical_encodings::<Self>(bits);
                let from = index.partition_point(|(k, _)| *k < key);
                index[from..].iter().take_while(|(k, _)| *k == key).any(|&(_, b)| Self::from_bits(b) == self)
            }
        }
    }

    fn to_field<F: PrimeField>(self) -> F {
        match Self::table_bits() {
            Some(bits) => {
                // The `cfg!(debug_assertions) && !self.is_canonical()` early
                // return that used to stand here is GONE with the tripwire it
                // dodged: `to_bits` is now total in both profiles, so the two
                // fail-closed guards below carry the whole job and this function
                // no longer pays a table search per call in debug builds.
                let idx = self.to_bits();
                // Two guards, both fail-closed onto the direct formula:
                // `.get()` for the out-of-range index, and the `from_bits`
                // round-trip for the alias (`to_bits` ORs where `from_bits`
                // MASKS, so an over-wide field lands on a DIFFERENT in-range
                // entry). The round-trip is exactly `is_canonical` computed
                // through `to_bits`, and it costs three mask-and-compare ops.
                match field_table::<Self, F>(bits).get(idx as usize) {
                    Some(&v) if Self::from_bits(idx) == self => v,
                    _ => field_embedding(self.dyadic()),
                }
            }
            None => field_embedding(self.dyadic()),
        }
    }
}

/// The direct (table-free) embedding of a dyadic value.
fn field_embedding<F: PrimeField>((sign, mantissa_int, k): (bool, u32, i32)) -> F {
    let magnitude = F::from(mantissa_int as u64) * crate::wide::pow2::<F>(k);
    if sign { -magnitude } else { magnitude }
}

/// Marker completing the `Registry`'s `(TypeId, TypeId)` key for the
/// per-format canonical-alphabet table (which, unlike the embedding table, is
/// field-independent).
struct CanonicalAlphabet;

/// The format's alphabet as a `dyadic() -> packed bits` index, SORTED by the
/// dyadic key so it can be probed without hashing and without allocating.
/// Built once per format (<= 2^16 entries) and leaked, like the embedding
/// tables; unlike them it is field-independent.
///
/// Keys may repeat in principle (two encodings of one value), which is why
/// [`Dyadic::is_canonical`] scans the whole equal-key run rather than trusting
/// a single hit.
fn canonical_encodings<T: Dyadic>(bits: u32) -> &'static Vec<((bool, u32, i32), u32)> {
    static ALPHABETS: crate::registry::Registry = crate::registry::Registry::new();
    ALPHABETS.get_or_build((TypeId::of::<T>(), TypeId::of::<CanonicalAlphabet>()), || {
        let mut index: Vec<((bool, u32, i32), u32)> =
            (0..1u32 << bits).map(|b| (T::from_bits(b).dyadic(), b)).collect();
        index.sort_unstable_by_key(|(k, _)| *k);
        index
    })
}

fn field_table<T: Dyadic, F: PrimeField>(bits: u32) -> &'static Vec<F> {
    static TABLES: crate::registry::Registry = crate::registry::Registry::new();
    TABLES.get_or_build((TypeId::of::<T>(), TypeId::of::<F>()), || {
        (0..1u64 << bits).map(|b| field_embedding::<F>(T::from_bits(b as u32).dyadic())).collect::<Vec<F>>()
    })
}

/// `2^k`, exactly, without `f64::powi`: a bit pattern, so there is no
/// implementation freedom at all. `k` outside the normal binade returns 0 /
/// infinity, neither of which any caller here reaches ([`exp_neg`] clamps first
/// and `WideExpConfig::out_frac_bits <= 62`).
pub fn pow2f(k: i32) -> f64 {
    if k < -1022 {
        return 0.0;
    }
    if k > 1023 {
        return f64::INFINITY;
    }
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Where `exp(-x)` leaves binary64 entirely: `exp(-746) < 2^-1076`, below the
/// smallest subnormal, so every argument at or beyond this is exactly zero.
/// (The wide-exp tables clamp far earlier by themselves: `exp(-45)·2^62 <
/// 0.14`: but `silu_ref` needs the whole range, so the clamp lives at the
/// format's edge rather than at one caller's.)
const EXP_NEG_ZERO_AT: f64 = 746.0;

pub fn exp_neg(x: f64) -> f64 {
    // Also catches NaN, which no caller can produce: `d as f64 * 2^e` is finite.
    if !(x < EXP_NEG_ZERO_AT) {
        return 0.0;
    }
    const LOG2_E: f64 = 1.442_695_040_888_963_4;
    // ln2 = LN2_HI + LN2_LO, LN2_HI with its low 20 mantissa bits zero.
    const LN2_HI: f64 = 6.931_471_803_691_238_2e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let k = (x * LOG2_E).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // exp(-r) = Σ (-r)^n / n!. The coefficients are built by repeated division
    // rather than written as literals: each division is correctly rounded, so
    // the array is exact-by-construction and cannot carry a typo.
    let u = -r;
    let mut c = [0f64; 15];
    c[0] = 1.0;
    for n in 1..c.len() {
        c[n] = c[n - 1] / (n as f64);
    }
    let mut s = c[c.len() - 1];
    for n in (0..c.len() - 1).rev() {
        s = s * u + c[n];
    }

    let e = -(k as i32);
    if e >= -1022 {
        s * pow2f(e)
    } else {
        (s * pow2f(e + 200)) * pow2f(-200)
    }
}

/// `floor(log2(abs))` for a finite `abs > 0`, EXACTLY, read off the IEEE-754
/// exponent field: the `f64` sibling of [`leading_pos`], and the replacement
/// for `abs.log2().floor()`.
///
/// `log2` is libm: not specified bit-for-bit, and here `floor` AMPLIFIES its
/// last-place freedom into a whole exponent. For `abs` a hair under a power of
/// two, `log2(abs)` is a hair under an integer and rounds TO that integer in
/// binary64, so `floor` returns one too many: and the quantizers that call it
/// then compute `frac < 1`, a NEGATIVE mantissa, and saturate it to zero on the
/// cast. This form has no such case and no platform freedom.
#[inline]
pub fn floor_log2_f64(abs: f64) -> i32 {
    debug_assert!(abs > 0.0 && abs.is_finite(), "floor_log2_f64 wants a finite positive");
    let bits = abs.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased > 0 {
        return biased - 1023;
    }
    // Subnormal: the leading 1 sits inside the mantissa field, value = m·2^-1074.
    let m = bits & ((1u64 << 52) - 1);
    leading_pos(m.max(1)) - 1074
}
