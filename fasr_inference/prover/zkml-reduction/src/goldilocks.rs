use ark_ff::{BigInt, Fp, Fp2, Fp2Config, Fp3, Fp3Config, Fp64, MontBackend, MontConfig, MontFp};

#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub struct GoldilocksArkConfig;

/// Reference element type (generic arkworks Montgomery arithmetic).
pub type GoldilocksArk = Fp64<MontBackend<GoldilocksArkConfig, 1>>;

/// Goldilocks modulus 2^64 - 2^32 + 1; multiplicative generator 7. Same
/// Montgomery form (R = 2^64) as [`GoldilocksArkConfig`], so every element is
/// bit-equal; only the arithmetic is specialized. Every result is `< p`.
pub struct GoldilocksConfig;

type B1 = BigInt<1>;
type F1 = Fp64<MontBackend<GoldilocksConfig, 1>>;

const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `2^64 mod p`.
const EPS: u64 = 0xFFFF_FFFF;
/// `p^-1 mod 2^64` (`p * (2^32 + 1) = 2^96 + 1`).
const P_INV: u64 = 0x1_0000_0001;

#[inline(always)]
fn add_mod(a: u64, b: u64) -> u64 {
    let (s, c) = a.overflowing_add(b);
    let (t, bo) = s.overflowing_sub(P);
    // Carry: true sum is s + 2^64, minus p is t (mod 2^64). No carry: keep s if s < p.
    if c || !bo { t } else { s }
}

#[inline(always)]
fn sub_mod(a: u64, b: u64) -> u64 {
    let (d, bo) = a.overflowing_sub(b);
    if bo { d.wrapping_add(P) } else { d }
}

/// `x * 2^-64 mod p` for `x = hi * 2^128 + lo` with `hi < 2^62`; result `< p`.
#[inline(always)]
fn redc(lo: u128, hi: u64) -> u64 {
    let u = (lo as u64).wrapping_mul(P_INV);
    let m = ((u as u128 * P as u128) >> 64) as u64;
    // (x - u*p) / 2^64 = y - m exactly; add p so the value stays positive.
    let y = ((hi as u128) << 64) + (lo >> 64);
    let t = y + P as u128 - m as u128;
    let v = (t as u64) as u128 + ((t >> 64) as u64 as u128) * EPS as u128;
    let vl = v as u64 + ((v >> 64) as u64) * EPS;
    if vl >= P { vl - P } else { vl }
}

/// `7 * x mod p` for `x < p`.
#[inline(always)]
fn mul7(x: u64) -> u64 {
    let y = x as u128 * 7;
    let v = (y as u64) as u128 + ((y >> 64) as u64 as u128) * EPS as u128;
    let vl = v as u64 + ((v >> 64) as u64) * EPS;
    if vl >= P { vl - P } else { vl }
}

#[inline(always)]
fn mont_mul(a: u64, b: u64) -> u64 {
    redc(a as u128 * b as u128, 0)
}

impl MontConfig<1> for GoldilocksConfig {
    const MODULUS: B1 = BigInt([P]);
    const GENERATOR: F1 = Fp::new_unchecked(GoldilocksArkConfig::GENERATOR.0);
    const TWO_ADIC_ROOT_OF_UNITY: F1 =
        Fp::new_unchecked(GoldilocksArkConfig::TWO_ADIC_ROOT_OF_UNITY.0);

    #[inline(always)]
    fn add_assign(a: &mut F1, b: &F1) {
        a.0 .0[0] = add_mod(a.0 .0[0], b.0 .0[0]);
    }
    #[inline(always)]
    fn sub_assign(a: &mut F1, b: &F1) {
        a.0 .0[0] = sub_mod(a.0 .0[0], b.0 .0[0]);
    }
    #[inline(always)]
    fn double_in_place(a: &mut F1) {
        a.0 .0[0] = add_mod(a.0 .0[0], a.0 .0[0]);
    }
    #[inline(always)]
    fn neg_in_place(a: &mut F1) {
        let x = a.0 .0[0];
        a.0 .0[0] = if x == 0 { 0 } else { P - x };
    }
    #[inline(always)]
    fn mul_assign(a: &mut F1, b: &F1) {
        a.0 .0[0] = mont_mul(a.0 .0[0], b.0 .0[0]);
    }
    #[inline(always)]
    fn square_in_place(a: &mut F1) {
        a.0 .0[0] = mont_mul(a.0 .0[0], a.0 .0[0]);
    }
    #[inline]
    fn into_bigint(a: F1) -> B1 {
        BigInt([redc(a.0 .0[0] as u128, 0)])
    }
    /// `a^(p-2)` by a fixed addition chain (73 products); `None` for 0. Equal to the arkworks binary-Euclid
    /// inverse on every input (`hand_inverse_matches_ark`).
    fn inverse(a: &F1) -> Option<F1> {
        let x = a.0 .0[0];
        if x == 0 {
            return None;
        }
        let sq_n = |mut v: u64, n: u32| {
            for _ in 0..n {
                v = mont_mul(v, v);
            }
            v
        };
        // t_k = x^(2^k - 1) in the Montgomery domain
        let t2 = mont_mul(sq_n(x, 1), x);
        let t3 = mont_mul(sq_n(t2, 1), x);
        let t6 = mont_mul(sq_n(t3, 3), t3);
        let t12 = mont_mul(sq_n(t6, 6), t6);
        let t24 = mont_mul(sq_n(t12, 12), t12);
        let t30 = mont_mul(sq_n(t24, 6), t6);
        let t31 = mont_mul(sq_n(t30, 1), x);
        let t32 = mont_mul(sq_n(t31, 1), x);
        // p - 2 = (2^32 - 2) * 2^32 + (2^32 - 1)
        let y = sq_n(t31, 1);
        Some(Fp::new_unchecked(BigInt([mont_mul(sq_n(y, 32), t32)])))
    }
}

/// The Goldilocks field element type.
pub type Goldilocks = Fp64<MontBackend<GoldilocksConfig, 1>>;

pub struct Goldilocks2Config;

impl Fp2Config for Goldilocks2Config {
    type Fp = Goldilocks;
    /// X² − 7 (7 is a non-residue mod Goldilocks).
    const NONRESIDUE: Goldilocks = MontFp!("7");
    /// Frobenius on Fp2: c1 ↦ c1 · 7^((p−1)/2) = c1 · (−1). So [1, p−1].
    const FROBENIUS_COEFF_FP2_C1: &'static [Goldilocks] =
        &[MontFp!("1"), MontFp!("18446744069414584320")];
}

/// The Goldilocks degree-2 extension element type (challenge field).
pub type Goldilocks2 = Fp2<Goldilocks2Config>;

/// Degree-3 extension GF(p^3) = Goldilocks[X]/(X^3 - 7), `field_id`
/// 0x474C0307 (spec v1.2.5 3.1). 7 is not a cube mod p, so X^3 - 7 is
/// irreducible. ark-ff's cubic multiply is Karatsuba (6 base products) and its
/// inverse is the adjugate form; `goldilocks3_tests` re-derives every constant.
pub struct Goldilocks3Config;

impl Fp3Config for Goldilocks3Config {
    type Fp = Goldilocks;
    const NONRESIDUE: Goldilocks = MontFp!("7");
    /// 7x by a short wide product and one fold, not a Montgomery multiply.
    #[inline(always)]
    fn mul_fp_by_nonresidue_in_place(fe: &mut Goldilocks) -> &mut Goldilocks {
        fe.0 .0[0] = mul7(fe.0 .0[0]);
        fe
    }
    /// `omega^i`, `omega = 7^((p-1)/3) = p - 2^32`: `a^p` scales `c1, c2` by these.
    const FROBENIUS_COEFF_FP3_C1: &'static [Goldilocks] =
        &[MontFp!("1"), MontFp!("18446744065119617025"), MontFp!("4294967295")];
    const FROBENIUS_COEFF_FP3_C2: &'static [Goldilocks] =
        &[MontFp!("1"), MontFp!("4294967295"), MontFp!("18446744065119617025")];
    const TWO_ADICITY: u32 = 32;
    /// `(t - 1) / 2` with `t = (p^3 - 1) / 2^32`, u64 limbs little-endian.
    const TRACE_MINUS_ONE_DIV_TWO: &'static [u64] =
        &[0x80000002fffffffe, 0x80000002fffffffc, 0x7ffffffe];
    /// `7^t`: 7 is a non-residue of GF(p), so of GF(p^3) (odd degree).
    const QUADRATIC_NONRESIDUE_TO_T: Fp3<Self> =
        Fp3::<Self>::new(MontFp!("3607031617444012685"), MontFp!("0"), MontFp!("0"));
}

/// The Goldilocks degree-3 extension element type.
pub type Goldilocks3 = Fp3<Goldilocks3Config>;

/// The port's challenge field: GF(p^2) by default, GF(p^3) under the cargo
/// feature `field_k3` (spec v1.2.5 3.2, "the one switch"). One field per build.
#[cfg(not(feature = "field_k3"))]
pub type Ext = Goldilocks2;
/// The port's challenge field: GF(p^3) in this `field_k3` build.
#[cfg(feature = "field_k3")]
pub type Ext = Goldilocks3;

/// Extension degree of [`Ext`]: 2, or 3 under `field_k3`.
#[cfg(not(feature = "field_k3"))]
pub const EXT_DEGREE: usize = 2;
/// Extension degree of [`Ext`]: 3 in this `field_k3` build.
#[cfg(feature = "field_k3")]
pub const EXT_DEGREE: usize = 3;

/// The coordinates of an [`Ext`] element, coordinate 0 first (no allocation).
#[inline]
pub fn ext_coords(x: &Ext) -> [Goldilocks; EXT_DEGREE] {
    #[cfg(not(feature = "field_k3"))]
    return [x.c0, x.c1];
    #[cfg(feature = "field_k3")]
    return [x.c0, x.c1, x.c2];
}

/// The [`Ext`] element with these coordinates, coordinate 0 first.
#[inline]
pub fn ext_from_coords(c: [Goldilocks; EXT_DEGREE]) -> Ext {
    #[cfg(not(feature = "field_k3"))]
    return Goldilocks2::new(c[0], c[1]);
    #[cfg(feature = "field_k3")]
    return Goldilocks3::new(c[0], c[1], c[2]);
}

/// Whether `x` lies in the base field (every coordinate above 0 is zero).
#[inline]
pub fn ext_is_base(x: &Ext) -> bool {
    ext_coords(x)[1..].iter().all(|c| <Goldilocks as ark_ff::Zero>::is_zero(c))
}

/// `X^i`, the basis element of coordinate `i < EXT_DEGREE` (`X^2 = 7` at k = 2,
/// `X^3 = 7` under `field_k3`).
#[inline]
pub fn ext_basis(i: usize) -> Ext {
    let mut c = [<Goldilocks as ark_ff::Zero>::zero(); EXT_DEGREE];
    c[i] = <Goldilocks as ark_ff::One>::one();
    ext_from_coords(c)
}

/// Draw a Fiat–Shamir challenge in the degree-2 extension: two independent base
/// squeezes form `c0 + c1·X`. This is the mechanism WS4's soundness upgrade uses
/// (challenges in GF(p²); witness stays in Goldilocks).
#[cfg(not(feature = "field_k3"))]
pub fn challenge_goldilocks2(transcript: &mut crate::transcript::Transcript) -> Ext {
    let c0: Goldilocks = transcript.challenge_field_element();
    let c1: Goldilocks = transcript.challenge_field_element();
    Goldilocks2::new(c0, c1)
}

/// The `field_k3` challenge: 1 squeeze with 3 coordinates (v1.3 item 2 shape).
#[cfg(feature = "field_k3")]
pub fn challenge_goldilocks2(transcript: &mut crate::transcript::Transcript) -> Ext {
    let c = transcript.squeeze_coords::<Goldilocks>(3);
    Goldilocks3::new(c[0], c[1], c[2])
}

#[inline]
pub fn lift(b: Goldilocks) -> Ext {
    <Ext as ark_ff::Field>::from_base_prime_field(b)
}

pub fn eq_weights<F: ark_ff::Field>(z: &[F]) -> Vec<F> {
    // GF(p^3) takes the lazy-reduction product (bit-equal to the arkworks one); any other field the operator.
    #[cfg(feature = "field_k3")]
    {
        let zv = z.to_vec();
        if let Some(ze) = (&zv as &dyn std::any::Any).downcast_ref::<Vec<Goldilocks3>>() {
            let out: Box<dyn std::any::Any> = Box::new(eq_weights_by(ze, |a: Goldilocks3, b: Goldilocks3| mul3_lazy(&a, &b)));
            if let Ok(v) = out.downcast::<Vec<F>>() {
                return *v;
            }
        }
    }
    eq_weights_by(z, |a: F, b: F| a * b)
}

/// [`eq_weights`] with the field product `mul` (an exact product: the caller passes `a * b` or an equal form).
fn eq_weights_by<F: ark_ff::Field>(z: &[F], mul: impl Fn(F, F) -> F + Sync + Copy) -> Vec<F> {
    use rayon::prelude::*;
    // SUB-LEAF KEY (`sub.eq`): one key now that there is one body. It replaces
    // the seven per-site keys (`sub.eq.{attn_par,reduce,mlp,norm,train,pcs_base,
    // pcs_gl2}`) that existed to answer "which copy is hot"; that question is
    // answered and the answer was "none of them".
    crate::profile::timed("sub.eq", || {
        if (1usize << z.len()) < crate::stark::requant_ext::PAR_MIN {
            return eq_weights_serial_by(z, mul);
        }
        let h = z.len() / 2;
        let (lo, hi) = (eq_weights_serial_by(&z[..h], mul), eq_weights_serial_by(&z[h..], mul));
        let mask = lo.len() - 1;
        (0..1usize << z.len()).into_par_iter().map(|i| mul(hi[i >> h], lo[i & mask])).collect()
    })
}

#[doc(hidden)]
pub fn eq_weights_serial<F: ark_ff::Field>(z: &[F]) -> Vec<F> {
    eq_weights_serial_by(z, |a: F, b: F| a * b)
}

/// The serial body of [`eq_weights`] with the field product `mul`; with `mul = a * b` it is the verbatim
/// pre-#109 body (the comments below are the original's).
fn eq_weights_serial_by<F: ark_ff::Field>(z: &[F], mul: impl Fn(F, F) -> F) -> Vec<F> {
    // ONE allocation. The old body did three `collect`s per doubling: `lo`,
    // `hi`, and the `chain` that rebuilt `v`: so the last doubling alone
    // moved `3·2^n` elements to produce `2^n`. Expanding in place, descending
    // (`hi` lands at `len+i`, which the live prefix has not reached), writes
    // each output once and reallocates never.
    //
    // Bit-identical to that body for the reason the doc above already gives:
    // every element is still the same independent left-to-right product
    // `((1·f_0)·f_1)···f_{n−1}`, at the same index. `eq_weights_is_the_three_
    // allocation_body_bit_for_bit` is the gate.
    let mut v = vec![F::ONE; 1usize << z.len()];
    let mut len = 1usize;
    for &zi in z {
        let om = F::ONE - zi;
        for i in (0..len).rev() {
            let e = v[i];
            v[len + i] = mul(e, zi);
            v[i] = mul(e, om);
        }
        len <<= 1;
    }
    v
}

/// **THE ONE eq EVALUATION.** `eq(a, b) = Π_j [a_j·b_j + (1−a_j)(1−b_j)]`: the
/// multilinear equality indicator evaluated at two points, which a verifier needs
/// in order to evaluate an eq-weight MLE without materializing
/// [`eq_weights`]'s `2^n` tensor.
///
/// # One body, and the soundness precondition: which is NOT the tensor's
///
/// Nine definitions collapsed here (`rope::eq_at`, `hadamard::{eq_at, eq_at_ext}`,
/// `resident::reduce::eq_at`, `stark::attn::base::eq_eval`, `stark::attn::ext::eq_eval_ext`,
/// and `eq_point` in each of `logup`, `logup_float_cast`, `committed_cast`).
///
/// [`eq_weights`] justified its merge with "no axis is contracted". **That
/// argument does NOT transfer, and reusing it here would have been wrong**: this
/// function DOES contract: it folds a product over the coordinate index `j`.
/// The merge is bit-identical for a different and narrower reason:
///
/// 1. The contraction is a product in a **commutative field**, which is exactly
///    associative. Unlike a floating-point sum, and unlike a sum-check fold ,
///    where the order is a *variable binding* order and changing it changes
///    which polynomial you are evaluating, not merely the rounding: reordering
///    these factors returns the identical field element.
/// 2. All nine bodies were already left-to-right in `j` from `one`
///    (`.product()` on an ark-ff iterator and `.fold(one, |acc, x| acc * x)`
///    agree), so no reordering actually occurs.
/// 3. Each factor is **symmetric in `(a_j, b_j)`**, so the two zip directions
///    that existed in the nine are the same function.
///
/// # The length policy is the strictest of the nine, deliberately
///
/// All nine used `zip`, which truncates to the shorter operand; three added a
/// `debug_assert_eq!` on top. The union is kept. Release behaviour is unchanged
/// at every site; six sites gain the debug check they lacked.
///
/// `stark::attn::ext::eq_eval_ext`'s copy of that `debug_assert` is cited by
/// `verifier_twin_pins.rs` PIN 1c and by `zkml_verifier::sound_inference` as the
/// canonical example of "a truncating `zip` behind a release-no-op assert". It is
/// the same assert; it lives here now.
pub fn eq_eval<F: ark_ff::Field>(a: &[F], b: &[F]) -> F {
    debug_assert_eq!(a.len(), b.len());
    // GF(p^3): the lazy-reduction product (bit-equal to the arkworks one), same factor order.
    #[cfg(feature = "field_k3")]
    if std::any::TypeId::of::<F>() == std::any::TypeId::of::<Goldilocks3>() {
        let as3 = |x: &F| *(x as &dyn std::any::Any).downcast_ref::<Goldilocks3>().expect("type id checked");
        let one = <Goldilocks3 as ark_ff::Field>::ONE;
        let acc = a.iter().zip(b).fold(one, |acc, (x, y)| {
            let (x, y) = (as3(x), as3(y));
            mul3_lazy(&acc, &(mul3_lazy(&x, &y) + mul3_lazy(&(one - x), &(one - y))))
        });
        if let Some(r) = (&acc as &dyn std::any::Any).downcast_ref::<F>() {
            return *r;
        }
    }
    a.iter().zip(b).fold(F::ONE, |acc, (&x, &y)| acc * (x * y + (F::ONE - x) * (F::ONE - y)))
}

/// `a * b` in GF(p^3): schoolbook over 3 wide sums and 3 Montgomery
/// reductions (`7*b1`, `7*b2` folded in first). Equals `a * b` bit for bit.
#[inline(always)]
pub fn mul3_lazy(a: &Goldilocks3, b: &Goldilocks3) -> Goldilocks3 {
    let (a0, a1, a2) = (a.c0.0 .0[0] as u128, a.c1.0 .0[0] as u128, a.c2.0 .0[0] as u128);
    let (b0, b1, b2) = (b.c0.0 .0[0] as u128, b.c1.0 .0[0] as u128, b.c2.0 .0[0] as u128);
    let (w1, w2) = (mul7(b1 as u64) as u128, mul7(b2 as u64) as u128);
    let dot = |x: [u128; 3], y: [u128; 3]| -> u64 {
        let (l0, c0) = (x[0] * y[0]).overflowing_add(x[1] * y[1]);
        let (l1, c1) = l0.overflowing_add(x[2] * y[2]);
        redc(l1, c0 as u64 + c1 as u64)
    };
    let r0 = dot([a0, a1, a2], [b0, w2, w1]);
    let r1 = dot([a0, a1, a2], [b1, b0, w2]);
    let r2 = dot([a0, a1, a2], [b2, b1, b0]);
    Goldilocks3::new(
        Fp::new_unchecked(BigInt([r0])),
        Fp::new_unchecked(BigInt([r1])),
        Fp::new_unchecked(BigInt([r2])),
    )
}

/// `Goldilocks::from(v)` with 1 Montgomery product (`R^2 = p - 2^32`) for `v < p`.
#[inline(always)]
pub fn from_canon(v: u64) -> Goldilocks {
    if v < P {
        Fp::new_unchecked(BigInt([mont_mul(v, P - (1u64 << 32))]))
    } else {
        Goldilocks::from(v)
    }
}

/// [`from_canon`] for `v < 2^32`: the Montgomery form `v * 2^64 mod p` is `v * (2^32 - 1)` (`2^64 = 2^32 - 1 mod p`),
/// `= (v << 32) - v`, which is below `p` for every `v < 2^32` (no reduction; `from_canon_u32_matches_from_canon`).
#[inline(always)]
pub fn from_canon_u32(v: u32) -> Goldilocks {
    let v = v as u64;
    Fp::new_unchecked(BigInt([(v << 32) - v]))
}

#[inline]
pub fn dot3_soa(e0: &[u64], e1: &[u64], e2: &[u64], y: crate::simd_dot::Checked<'_>) -> Goldilocks3 {
    let a = crate::simd_dot::dot_u32([e0, e1, e2], y);
    Goldilocks3::new(from_canon(redc(a[0], 0)), from_canon(redc(a[1], 0)), from_canon(redc(a[2], 0)))
}

/// As [`dot3_soa`] for GF(p^2).
#[inline]
pub fn dot2_soa(e0: &[u64], e1: &[u64], y: crate::simd_dot::Checked<'_>) -> Goldilocks2 {
    let a = crate::simd_dot::dot_u32([e0, e1], y);
    Goldilocks2::new(from_canon(redc(a[0], 0)), from_canon(redc(a[1], 0)))
}

/// `x = l + h * 2^64` reduced as `x / 2^64 mod p` (see `redc`).
// Sums of 64-bit product halves: h < n * 2^64, so n < 2^62 terms (callers: 2^30).
#[inline(always)]
fn redc_split(l: u128, h: u128) -> u64 {
    let (lo, cy) = l.overflowing_add(h << 64);
    redc(lo, (h >> 64) as u64 + cy as u64)
}

#[inline]
pub fn dot3_base(e: &[Goldilocks3], t: &[Goldilocks]) -> Goldilocks3 {
    let (mut l, mut h) = ([0u128; 3], [0u128; 3]);
    for (x, y) in e.iter().zip(t) {
        let y = y.0 .0[0] as u128;
        let c = [x.c0.0 .0[0], x.c1.0 .0[0], x.c2.0 .0[0]];
        for d in 0..3 {
            let p = c[d] as u128 * y;
            l[d] += (p as u64) as u128;
            h[d] += p >> 64;
        }
    }
    let f = |d: usize| Fp::new_unchecked(BigInt([redc_split(l[d], h[d])]));
    Goldilocks3::new(f(0), f(1), f(2))
}

/// As [`dot3_base`] for GF(p^2).
#[inline]
pub fn dot2_base(e: &[Goldilocks2], t: &[Goldilocks]) -> Goldilocks2 {
    let (mut l, mut h) = ([0u128; 2], [0u128; 2]);
    for (x, y) in e.iter().zip(t) {
        let y = y.0 .0[0] as u128;
        let c = [x.c0.0 .0[0], x.c1.0 .0[0]];
        for d in 0..2 {
            let p = c[d] as u128 * y;
            l[d] += (p as u64) as u128;
            h[d] += p >> 64;
        }
    }
    let f = |d: usize| Fp::new_unchecked(BigInt([redc_split(l[d], h[d])]));
    Goldilocks2::new(f(0), f(1))
}

/// Public tables C and S as raw words, with their transposes (rows h, width lo).
struct Transposed {
    h: usize,
    lo: usize,
    c: Vec<u64>,
    s: Vec<u64>,
    kind: Kind,
    /// The [`RopeScope`] id for which `c` and `s` were last compared equal to the pinned tables (or built from them).
    pin: Option<u64>,
}

enum Kind {
    /// Raw words transposed.
    Words { ct: Vec<u64>, st: Vec<u64> },
    /// Every entry is `(y - off) * 2^-f` with `y < 2^Y_BITS`; `y` transposed.
    Scaled { ct: crate::simd_dot::SmallWords, st: crate::simd_dot::SmallWords, off: u32, inv_scale: Goldilocks },
}

fn transpose<T: Copy + Default>(t: &[T], h: usize, lo: usize) -> Vec<T> {
    const TW: usize = 16;
    let mut o = vec![T::default(); h * lo];
    let mut l0 = 0;
    while l0 < lo {
        let w = TW.min(lo - l0);
        for r in 0..h {
            for (j, v) in t[r * lo + l0..r * lo + l0 + w].iter().enumerate() {
                o[(l0 + j) * h + r] = *v;
            }
        }
        l0 += w;
    }
    o
}

/// The centred integer `v * 2^f mod p`.
fn scaled_centred(v: u64, k: u64) -> i64 {
    let r = (v as u128 * k as u128 % P as u128) as u64;
    if r > P / 2 { -((P - r) as i64) } else { r as i64 }
}

/// The least `f <= 40` with every canonical entry `v * 2^f` a centred integer
/// below `2^23` in magnitude; sampled first, then checked on all entries.
fn find_scale(words: &[&[u64]]) -> Option<u32> {
    const LIM: i64 = 1 << 23;
    let canon = |w: &u64| redc(*w as u128, 0);
    let n: usize = words.iter().map(|w| w.len()).sum();
    if n == 0 {
        return None;
    }
    let step = (n / 64).max(1);
    for f in 0..=40u32 {
        let k = ((1u128 << f) % P as u128) as u64;
        let sample_ok = words.iter().flat_map(|w| w.iter()).step_by(step).all(|w| scaled_centred(canon(w), k).abs() < LIM);
        if sample_ok && words.iter().all(|w| w.iter().all(|x| scaled_centred(canon(x), k).abs() < LIM)) {
            return Some(f);
        }
    }
    None
}

fn build_transposed(cw: Vec<u64>, sw: Vec<u64>, h: usize, lo: usize) -> Transposed {
    use ark_ff::Field;
    let scaled = find_scale(&[&cw, &sw]).and_then(|f| {
        let k = ((1u128 << f) % P as u128) as u64;
        let off = 1u32 << 23;
        let y = |w: &Vec<u64>| {
            let v: Vec<u32> = w.iter().map(|x| (scaled_centred(redc(*x as u128, 0), k) + off as i64) as u32).collect();
            crate::simd_dot::SmallWords::new(transpose(&v, h, lo).into())
        };
        let inv_scale = from_canon(k).inverse().expect("2^f is nonzero");
        Some(Kind::Scaled { ct: y(&cw)?, st: y(&sw)?, off, inv_scale })
    });
    let kind = scaled.unwrap_or_else(|| Kind::Words { ct: transpose(&cw, h, lo), st: transpose(&sw, h, lo) });
    Transposed { h, lo, c: cw, s: sw, kind, pin: None }
}

/// Test builds: how many times the word-by-word compare of a cached transpose ran on this thread.
#[cfg(test)]
thread_local! {
    static ROPE_COMPARES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

thread_local! {
    static ROPE_T: core::cell::RefCell<Option<Transposed>> = const { core::cell::RefCell::new(None) };
    static ROPE_PIN: core::cell::Cell<Option<RopePin>> = const { core::cell::Cell::new(None) };
}

/// The 2 public tables a [`RopeScope`] holds borrowed: address and length of each, and the scope id.
#[derive(Clone, Copy)]
struct RopePin {
    c: (usize, usize),
    s: (usize, usize),
    id: u64,
}

/// Holds the 2 public rope tables BORROWED (so no code can change their words) for the life of the guard.
/// Inside it, a [`rope_contract`] call on exactly these 2 slices (same address and length) skips the word-by-word
/// compare of the cached transposes once the cache has been compared equal inside this scope: the words cannot have
/// changed since, because the guard holds the borrow. A call on any other slice, a call outside the scope, a call in a
/// later scope, and a cache that was rebuilt for other words all take the full compare as before. Same sums, same
/// refusals; only the repeated compare of an unchanged table is skipped. Per thread.
#[must_use = "the guard holds the borrow; dropping it at once ends the scope"]
pub struct RopeScope<'a> {
    prev: Option<RopePin>,
    id: u64,
    _tables: core::marker::PhantomData<(&'a [Goldilocks], &'a [Goldilocks])>,
}

/// Open a [`RopeScope`] over the public tables `c` and `s` (scope ends when the guard drops).
pub fn rope_scope<'a>(c: &'a [Goldilocks], s: &'a [Goldilocks]) -> RopeScope<'a> {
    static NEXT_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let pin = RopePin { c: (c.as_ptr() as usize, c.len()), s: (s.as_ptr() as usize, s.len()), id };
    let prev = ROPE_PIN.with(|p| p.replace(Some(pin)));
    RopeScope { prev, id, _tables: core::marker::PhantomData }
}

/// Fail closed on a scope that ends out of order: the pin and the cache pin of this scope are cleared whatever
/// happens, so no later call can skip a compare on a dead scope id, and then a scope that was not the innermost
/// one panics (never while another panic unwinds). A guard that is leaked (`mem::forget`) cannot be seen here: the
/// `tcb_scan` pin allows exactly 1 production call, bound by name (`rope_scope_has_one_production_caller`).
impl Drop for RopeScope<'_> {
    fn drop(&mut self) {
        let id = self.id;
        let lifo = ROPE_PIN
            .try_with(|p| {
                let ok = p.get().map(|x| x.id) == Some(id);
                p.set(if ok { self.prev } else { None });
                ok
            })
            .unwrap_or(false);
        let cleared = ROPE_T
            .try_with(|t| match t.try_borrow_mut() {
                Ok(mut g) => {
                    if let Some(x) = g.as_mut() {
                        if x.pin == Some(id) {
                            x.pin = None;
                        }
                    }
                    true
                }
                Err(_) => false,
            })
            .unwrap_or(true);
        if !(lifo && cleared) && !std::thread::panicking() {
            panic!("RopeScope {id} dropped out of order (innermost open scope: {lifo}, cache pin cleared: {cleared}): pins cleared");
        }
    }
}

/// `(sum_h a[h] c[h*lo+l], sum_h a[h] s[h*lo+l])` for each `l < lo`, in [`Ext`].
// Scaled tables: exact u128 sums of 64-bit limbs times y < 2^24 (simd_dot).
// Else product halves summed apart in u128 (rows < 2^62, redc_split).
// The transposes are reused only while the raw words equal c and s exactly.
pub fn rope_contract(a: &[Ext], c: &[Goldilocks], s: &[Goldilocks], lo: usize) -> Result<(Vec<Ext>, Vec<Ext>), &'static str> {
    use ark_ff::Field;
    let h = a.len();
    let zero = ext_from_coords([Fp::new_unchecked(BigInt([0])); EXT_DEGREE]);
    let (mut ra, mut rb) = (vec![zero; lo], vec![zero; lo]);
    if h.checked_mul(lo) != Some(c.len()) || c.len() != s.len() {
        return Err("RopeContractShape");
    }
    let acol: [Vec<u64>; EXT_DEGREE] = core::array::from_fn(|d| a.iter().map(|x| ext_coords(x)[d].0 .0[0]).collect());
    let acol: [&[u64]; EXT_DEGREE] = core::array::from_fn(|d| &acol[d][..h]);
    let a_sum = a.iter().fold(zero, |x, y| x + *y);
    // One output cell per `l`, independent of every other: a pool of 1 thread runs the plain loop (the 1-core form),
    // a larger pool runs the same cells in chunks (same values, no shared state).
    fn each<F: Fn(usize) -> Ext + Sync>(out: &mut [Ext], cell: F) {
        if rayon::current_num_threads() > 1 && out.len() >= 64 {
            use rayon::prelude::*;
            out.par_iter_mut().enumerate().with_min_len(16).for_each(|(l, o)| *o = cell(l));
        } else {
            for (l, o) in out.iter_mut().enumerate() {
                *o = cell(l);
            }
        }
    }
    let words = |t: &[u64], out: &mut [Ext]| {
        each(out, |l| {
            let col = &t[l * h..(l + 1) * h];
            let (mut lw, mut hw) = ([0u128; EXT_DEGREE], [0u128; EXT_DEGREE]);
            for r in 0..h {
                let y = col[r] as u128;
                for d in 0..EXT_DEGREE {
                    let p = acol[d][r] as u128 * y;
                    lw[d] += (p as u64) as u128;
                    hw[d] += p >> 64;
                }
            }
            ext_from_coords(core::array::from_fn(|d| Fp::new_unchecked(BigInt([redc_split(lw[d], hw[d])]))))
        });
    };
    let scaled = |t: &crate::simd_dot::SmallWords, out: &mut [Ext], off: u32, inv_scale: Goldilocks| {
        let fix = a_sum * lift(from_canon(off as u64));
        each(out, |l| {
            let sums = crate::simd_dot::dot_u32(acol, t.all().slice(l * h..(l + 1) * h));
            let x = ext_from_coords(core::array::from_fn(|d| from_canon(redc(sums[d], 0))));
            (x - fix).mul_by_base_prime_field(&inv_scale)
        });
    };
    ROPE_T.with(|cell| {
        let mut g = cell.borrow_mut();
        // exact equality; the OR-fold vectorizes, the early exit is per 4096 words
        // a pool of 1 thread compares chunk by chunk; a larger pool compares the same chunks in parallel (same verdict)
        let same = |w: &[u64], t: &[Goldilocks]| {
            #[cfg(test)]
            ROPE_COMPARES.with(|n| n.set(n.get() + 1));
            let eq = |(a, b): (&[u64], &[Goldilocks])| a.iter().zip(b).fold(0u64, |d, (x, y)| d | (x ^ y.0 .0[0])) == 0;
            w.len() == t.len()
                && if rayon::current_num_threads() > 1 && w.len() >= 1 << 16 {
                    use rayon::prelude::*;
                    w.par_chunks(4096).zip(t.par_chunks(4096)).all(eq)
                } else {
                    w.chunks(4096).zip(t.chunks(4096)).all(eq)
                }
        };
        // The id of the open scope whose pinned tables are exactly `c` and `s` (same address and length), if any.
        let pin = ROPE_PIN
            .with(|p| p.get())
            .filter(|p| p.c == (c.as_ptr() as usize, c.len()) && p.s == (s.as_ptr() as usize, s.len()))
            .map(|p| p.id);
        let hit = matches!(&*g, Some(x) if x.h == h && x.lo == lo
            && ((pin.is_some() && x.pin == pin) || (same(&x.c, c) && same(&x.s, s))));
        if !hit {
            let (cw, sw): (Vec<u64>, Vec<u64>) = (c.iter().map(|v| v.0 .0[0]).collect(), s.iter().map(|v| v.0 .0[0]).collect());
            *g = Some(build_transposed(cw, sw, h, lo));
        }
        // equal to the pinned tables now (compared or just built): later calls of this scope may skip the compare
        g.as_mut().expect("set above").pin = pin;
        let x = g.as_ref().expect("set above");
        match &x.kind {
            Kind::Scaled { ct, st, off, inv_scale } => {
                scaled(ct, &mut ra, *off, *inv_scale);
                scaled(st, &mut rb, *off, *inv_scale);
            }
            Kind::Words { ct, st } => {
                words(ct, &mut ra);
                words(st, &mut rb);
            }
        }
    });
    Ok((ra, rb))
}

/// `a * b` in [`Ext`]: the lazy GF(p^3) product under `field_k3`.
#[inline(always)]
pub fn ext_mul(a: &Ext, b: &Ext) -> Ext {
    #[cfg(feature = "field_k3")]
    return mul3_lazy(a, b);
    #[cfg(not(feature = "field_k3"))]
    return *a * *b;
}

/// `a * b` for a base element `b`: 3 reductions under `field_k3`.
#[inline(always)]
pub fn ext_mul_base(a: &Ext, b: &Goldilocks) -> Ext {
    #[cfg(feature = "field_k3")]
    {
        let y = b.0 .0[0] as u128;
        let f = |c: &Goldilocks| Fp::new_unchecked(BigInt([redc(c.0 .0[0] as u128 * y, 0)]));
        return Goldilocks3::new(f(&a.c0), f(&a.c1), f(&a.c2));
    }
    #[cfg(not(feature = "field_k3"))]
    return *a * lift(*b);
}
