pub use crate::committed_cast_logup::LogupInstVirtual;
#[cfg_attr(feature = "field_k3", allow(unused_imports))]
use crate::committed_cast_logup::verify_logup_virtual;
use crate::dyadic::Dyadic;
use crate::logup_ftree_verify::{verify_ftree_virtual, FTreeVirtualProof};
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, PrimeField, Zero};

/// 241 queries: 2^-100.02 per opening at rate 1/2 with no pad.
pub const QUERIES: usize = 241;
pub const K_MAX: i32 = 5;
/// The SMALLEST dyadic exponent in the fp8 alphabet: the subnormal shelf's
/// `-BIAS-2 = -9` (`fp8::Fp8::dyadic`). It is here because `q = 2^(K_MAX − k)`
/// is largest exactly there, and that maximum is what sizes [`W_BITS`].
pub const K_MIN: i32 = -9;
pub const MANT_MAX: u64 = 15;

/// The top mantissa of the `k = K_MAX` row on a grid (spec v1.3.2 10.15 (b)).
pub fn fp8_mant_max(g: crate::fp8::Fp8Grid) -> u64 {
    crate::fp8::Fp8::max_dyadic_on(g).0 as u64
}

/// Is the fp8 dyadic `(mant, k)` a value of grid `g`? Only OCP448 drops a row:
/// `0x7F`/`0xFF` (`(15, K_MAX)`) are NaN there.
pub fn fp8_on_grid(g: crate::fp8::Fp8Grid, mant: u32, k: i32) -> bool {
    k < K_MAX || mant as u64 <= fp8_mant_max(g)
}

/// `log2(max q)`. `q = 2^(K_MAX − k)` over the alphabet, so the largest `q` is
/// the `k = K_MIN` subnormal row's `2^14`.
pub const Q_MAX_BITS: u32 = (K_MAX - K_MIN) as u32;

pub const W_BITS: u32 = 48;

pub const W_BITS_WIDE: u32 = 50;

pub const W_BITS_ROW: u32 = 63;

#[inline]
pub fn fp8_row_halfulp(frac_bits: u32) -> bool {
    frac_bits > 40
}

/// The `w` width for an fp8 site at `frac_bits`: [`W_BITS`] through 38,
/// [`W_BITS_WIDE`] at 39 and 40, [`W_BITS_ROW`] above. Prover and verifier both
/// reach it through [`LeanParams::w_bits`], so there is one rule and no dispatch.
#[inline]
pub fn fp8_w_bits(frac_bits: u32) -> u32 {
    if fp8_row_halfulp(frac_bits) {
        W_BITS_ROW
    } else if frac_bits > 38 {
        W_BITS_WIDE
    } else {
        W_BITS
    }
}

/// The value `L_Q` carries for the alphabet row with dyadic exponent `k` at
/// frac `f`: `q = 2^(K_MAX − k)` in the scaled regime, the row's own half-ulp
/// `hb = 2^(f + k − 1)` above frac 40 ([`fp8_row_halfulp`]).
///
/// ONE body, called by [`pair_of`] (the witness) and by [`alphabet_pairs`] (the
/// table). Two bodies for one rule is `MEMORY: fix-one-grep-for-siblings`, and
/// these two are the pair that must agree or no honest proof verifies.
#[inline]
pub fn fp8_row_second(frac_bits: u32, k: i32) -> Option<i128> {
    let sh = if fp8_row_halfulp(frac_bits) {
        // `f >= COMMITTED_CAST_FRAC_MIN = 10` and `k >= K_MIN = −9`, so this is
        // non-negative at every admissible site: which is the same fact
        // `COMMITTED_CAST_FRAC_MIN` exists for.
        frac_bits as i32 + k - 1
    } else {
        K_MAX - k
    };
    if !(0..100).contains(&sh) {
        return None;
    }
    Some(1i128 << sh as u32)
}

#[inline]
pub fn lift(b: B) -> E {
    crate::goldilocks::lift(b)
}

/// The field of the merged fold's `λ`, `μ`: base at k = 2 (the pin's `.c0`,
/// bytes unchanged), GF(p^3) at k = 3, where a base `λ` caps a term near `N/p`.
#[cfg(not(feature = "field_k3"))]
pub type FoldCh = B;
/// See the k = 2 alias.
#[cfg(feature = "field_k3")]
pub type FoldCh = E;

/// A base value in the fold's field.
#[inline]
pub fn fold_up(b: B) -> FoldCh {
    #[cfg(not(feature = "field_k3"))]
    return b;
    #[cfg(feature = "field_k3")]
    return lift(b);
}

/// A fold-field value in the extension.
#[inline]
pub fn fold_lift(x: FoldCh) -> E {
    #[cfg(not(feature = "field_k3"))]
    return lift(x);
    #[cfg(feature = "field_k3")]
    return x;
}

/// `λ` then `μ` of the merged lookup, both sides. k = 2: 2 squeezes, `.c0`
/// each (the pin). k = 3: 2 full GF(p^3) squeezes.
pub fn fold_challenges(transcript: &mut Transcript) -> (FoldCh, FoldCh) {
    let l = challenge_goldilocks2(transcript);
    let m = challenge_goldilocks2(transcript);
    #[cfg(any(test, feature = "test-support"))]
    let l = FoldGrind::apply(l);
    #[cfg(not(feature = "field_k3"))]
    return (l.c0, m.c0);
    #[cfg(feature = "field_k3")]
    {
        #[cfg(any(test, feature = "test-support"))]
        if FoldGrind::base() {
            return (lift(l.c0), lift(m.c0));
        }
        (l, m)
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static FOLD_GRIND: std::cell::Cell<Option<(B, bool)>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** forgery seam on [`fold_challenges`]. `c0`
/// replaces coordinate 0 of the `λ` squeeze (a forger that ground c0 to a bad
/// value); `base` makes this thread's draws base-field (a prover that keeps
/// `λ`, `μ` in GF(p), as the pin does). RAII.
#[cfg(any(test, feature = "test-support"))]
pub struct FoldGrind(Option<(B, bool)>);

#[cfg(any(test, feature = "test-support"))]
impl FoldGrind {
    pub fn set(c0: B, base: bool) -> Self {
        FoldGrind(FOLD_GRIND.with(|c| c.replace(Some((c0, base)))))
    }
    /// Keep the ground `c0`, change only the base switch.
    pub fn set_base(base: bool) {
        FOLD_GRIND.with(|c| c.set(c.get().map(|(v, _)| (v, base))));
    }
    fn apply(l: E) -> E {
        match FOLD_GRIND.with(|c| c.get()) {
            None => l,
            Some((c0, _)) => {
                let mut x = crate::goldilocks::ext_coords(&l);
                x[0] = c0;
                crate::goldilocks::ext_from_coords(x)
            }
        }
    }
    #[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
    fn base() -> bool {
        FOLD_GRIND.with(|c| c.get()).is_some_and(|(_, b)| b)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for FoldGrind {
    fn drop(&mut self) {
        FOLD_GRIND.with(|c| c.set(self.0));
    }
}

#[inline]
pub fn embed_i128(v: i128) -> B {
    if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
}

/// Refusal trace (`LEAN_TRACE=1`). A verifier with twenty `return None`s is a
/// verifier nobody can debug, and "which gate refused" is exactly the question a
/// mutation log asks. Test-only, and it changes nothing.
#[inline]
pub fn tr(#[allow(unused)] line: u32) {
    #[cfg(any(test, feature = "test-support"))]
    if std::env::var_os("LEAN_TRACE").is_some() {
        eprintln!("[LEAN] refused at line {line}");
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static LAST_REJECT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// A NAMED refusal: records `site` for [`last_reject`] (tests), then traces.
#[inline]
fn rj(#[allow(unused)] site: &'static str, line: u32) {
    #[cfg(any(test, feature = "test-support"))]
    LAST_REJECT.with(|c| c.set(Some(site)));
    tr(line);
}

/// The named site of this thread's last [`verify_lean_cast`] refusal, if any.
#[cfg(any(test, feature = "test-support"))]
pub fn last_reject() -> Option<&'static str> {
    LAST_REJECT.with(|c| c.get())
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// TEST-ONLY: lift the version-3 top-row refusal to test the alphabet.
    pub static MUT_DROP_V3_TOP_GUARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Spec v1.3.2 RED-P1: the top row admits `|w|` up to `T + HB`, so on the
/// version-3 grid (OCP448) an fp8 Design L proof is refused until a top-row
/// bound lands. Version 2 (PIERRE480) is unchanged.
pub fn top_row_unbounded_refused(p: &LeanParams) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if MUT_DROP_V3_TOP_GUARD.with(|c| c.get()) {
        return false;
    }
    p.alphabet == Alphabet::Fp8 && crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448
}

/// The centered integer representative of a field element, or `None` if it does
/// not fit an `i128` (impossible over Goldilocks, kept explicit).
fn centered(b: B) -> i128 {
    let m = B::MODULUS.0[0] as i128;
    let v = b.into_bigint().0[0] as i128;
    if v > m / 2 { v - m } else { v }
}

/// [`centered`], for the tests' wrap construction.
#[cfg(any(test, feature = "test-support"))]
pub fn centered_for_test(b: B) -> i128 {
    centered(b)
}

/// [`index_point`] / [`eq_index`], for the convention gate.
#[cfg(any(test, feature = "test-support"))]
pub fn index_point_for_test(i: usize, n_vars: usize) -> Vec<E> {
    index_point(i, n_vars)
}
#[cfg(any(test, feature = "test-support"))]
pub fn eq_index_for_test(i: usize, p: &[E]) -> E {
    eq_index(i, p)
}

/// **NOT big-endian, and now NOT a separate body (#109 P1).** TCB_SPLIT_MAP
/// §10.6.2 refused to merge this copy as "BIG-ENDIAN". It was not: iterating
/// `z.iter().rev()` while pushing `(1−zi, zi)` interleaved makes each newly
/// consumed coordinate the NEW LOW BIT, so after the last one (`z[0]`) index
/// bit `j` ↔ `z[j]`: little-endian, the same tensor as
/// [`crate::goldilocks::eq_weights`], element for element (the product order
/// differs, which in a field changes nothing).
/// `goldilocks::tests::the_parallel_eq_weights_is_the_serial_body_element_for_element`
/// compares this old body, verbatim, against the shared one positionally. It
/// was serial and sat inside `cwexp.zc_build` and `arg.ccast_lean`; delegating
/// gives it the parallel arm.
pub use crate::goldilocks::eq_weights as eq_weights_ext;

fn eq_point(tau: &[E], p: &[E]) -> E {
    tau.iter()
        .zip(p)
        .map(|(&t, &x)| t * x + (E::one() - t) * (E::one() - x))
        .fold(E::one(), |a, b| a * b)
}

/// `eq(bits(i), p)`: the public sparse exception indicator, one term.
///
/// **`point[j]` binds bit `j` of the index: LSB FIRST.** That is
/// `sumcheck_ext::fold_base_by_ext`'s convention (it pairs `2k` / `2k+1`, so the
/// FIRST coordinate is the low bit) and `eq_weights_ext`'s. Writing it MSB-first
/// is invisible at `n_vars = 1`, where the two coincide: which is exactly how it
/// survived the whole `pad`-to-length-2 corpus and only failed at `n_vars = 12`.
fn eq_index(i: usize, p: &[E]) -> E {
    let mut acc = E::one();
    for (j, &pj) in p.iter().enumerate() {
        let bit = (i >> j) & 1;
        acc *= if bit == 1 { pj } else { E::one() - pj };
    }
    acc
}

/// The binary point of index `i` as an extension point, same LSB-first
/// convention as [`eq_index`].
pub fn index_point(i: usize, n_vars: usize) -> Vec<E> {
    (0..n_vars)
        .map(|j| if (i >> j) & 1 == 1 { E::one() } else { E::zero() })
        .collect()
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alphabet {

    Fp8,
    /// The FTZ'd bf16 grid at the site's frac, per-row half-ulp. See above.
    Bf16,
}

/// The finest bf16 exponent an honest target can carry: `FTZ_EXP − 7 = −21`
/// (`bf16::FTZ_EXP`'s doc: "every nonzero stream value is a normal with
/// k >= FTZ_EXP − 7").
pub const BF16_K_MIN: i32 = crate::bf16::FTZ_EXP - 7;
/// The largest integer exponent an alphabet row needs: `255·2^54 < 2^62 =
/// 2^MANTISSA_BITS`, the reveal path's own magnitude budget, and one more binade
/// would not fit it.
pub const BF16_J_MAX: u32 = 54;
/// The `w` bound on the bf16 arm: `w + 2^62 ∈ [0, 2^63)`, i.e. exactly the
/// reveal path's `magnitude_in_budget` (`|w| < 2^62`). Unlike [`W_BITS`] there
/// is no `q` to leave room for, so the full budget is representable: a bf16
/// site's honest `w` runs to `2^52` at a real residual frac and 48 would not do.
pub const BF16_W_BITS: u32 = 63;
/// `U, V ∈ [0, 2·hb]` with `hb <= 2^(BF16_J_MAX − 1)`, so the INCLUSIVE upper
/// end `2^54` needs 55 bits.
pub const BF16_U_BITS: u32 = BF16_J_MAX + 1;

/// **THE ALPHABET FRAC OF A COMMITTED bf16 TARGET BUFFER**: what the exponent
/// ledger reads where the reveal is absent, the bf16 twin of
/// `resident::model::sound::committed_alphabet_frac`.
///
/// `scale::quantized_frac` of a bf16 buffer is `max_i(−k_i)`. Every row of the
/// [`Alphabet::Bf16`] table at frac `f` has `k >= BF16_K_MIN`, and a row with
/// `|a| <= 255` has `k = bitlen(a) − 8 − f >= −f − 7`; so the lookup itself
/// certifies `quantized_frac <= min(21, f + 7)`. An UPPER BOUND, tight at every
/// real residual site (`f >= 21` and some element on the finest grid), and taken
/// in the direction this dataflow already documents as safe
/// (`committed_alphabet_frac`'s doc: a wider mantissa for the same real value).
pub fn bf16_alphabet_frac(target_frac: u32) -> u32 {
    ((-BF16_K_MIN) as u32).min(target_frac.saturating_add(7))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeanParams {
    pub frac_bits: u32,

    pub range_bits: u32,
    /// Add the `w` range check that closes the Goldilocks wrap the costing's
    /// §3.3 missed. Costs `⌈W_BITS/range_bits⌉` limb columns.
    pub bound_w: bool,
    /// Which grid the targets live on. See [`Alphabet`].
    pub alphabet: Alphabet,
}

impl LeanParams {
    /// **Fp8:** `f ≥ 10` makes `e_min = −f` for every alphabet row; the upper end is
    /// [`crate::cast::COMMITTED_CAST_FRAC_MAX`] = 53. 38 is the largest frac
    /// [`W_BITS`] alone serves: exactly the largest whose non-exception band
    /// `T + HB = 31·2^(f+4)` fits under it; 39–40 take [`W_BITS_WIDE`] and
    /// 41–53 the per-row half-ulp regime ([`fp8_row_halfulp`]), so the cap no
    /// longer moves with `W_BITS`. Admitting a frac above it makes `build_witness` refuse a
    /// shape this predicate called supported.
    ///
    /// **Bf16:** any frac up to `MANTISSA_BITS`. The alphabet is stated at the
    /// site's frac and its bounds ([`BF16_W_BITS`], [`BF16_U_BITS`]) do not move
    /// with `f`; above 62 the FTZ floor `2^(f−14)` would leave rows the `w`
    /// budget cannot reach anyway.
    pub fn supported(&self) -> bool {
        // The frac bound lives in `zkml-reduction` so the site gate
        // (`cast::committed_cast_site`) and this predicate cannot drift apart.
        let frac_ok = match self.alphabet {
            Alphabet::Fp8 => (crate::cast::COMMITTED_CAST_FRAC_MIN..=crate::cast::COMMITTED_CAST_FRAC_MAX)
                .contains(&self.frac_bits),
            Alphabet::Bf16 => self.frac_bits <= crate::scale::MANTISSA_BITS,
        };
        frac_ok && (10..=20).contains(&self.range_bits)
    }
    /// Fp8's shared half-ulp at the top row. NOT a quantity of the bf16 arm,
    /// whose half-ulp is a per-row COLUMN.
    pub fn hb(&self) -> i128 {
        debug_assert_eq!(self.alphabet, Alphabet::Fp8, "hb() is the fp8 constant");
        1i128 << (self.frac_bits as i32 + K_MAX - 1)
    }
    /// Fp8's saturation threshold. Unreachable on the bf16 arm (see [`Alphabet`]).
    /// The grid's top mantissa: 15 (480) on PIERRE480, 14 (448) on OCP448.
    pub fn t(&self) -> i128 {
        debug_assert_eq!(self.alphabet, Alphabet::Fp8, "t() is the fp8 constant");
        (fp8_mant_max(crate::fp8::grid()) as i128) << (self.frac_bits as i32 + K_MAX)
    }
    /// The zero row's half-ulp on the bf16 arm: the FTZ window `2^(f−14)` at
    /// frac `f`, or 0 when that window is below one integer step (`f < 14`),
    /// where only `w = 0` rounds to zero.
    pub fn bf16_hb_zero(&self) -> i128 {
        let f = self.frac_bits as i32;
        if f >= -crate::bf16::FTZ_EXP { 1i128 << (f + crate::bf16::FTZ_EXP) } else { 0 }
    }
    /// **Fp8:** `U, V ∈ [0, 2·HB]` and `2·HB = 2^(f+K_MAX)`, so the INCLUSIVE upper end
    /// needs `f + K_MAX + 1` bits. Getting this off by one would exclude the
    /// tie at one end, which is exactly the `≤` AC-4 depends on.
    /// **Bf16:** [`BF16_U_BITS`], frac-independent.
    pub fn u_bits(&self) -> u32 {
        match self.alphabet {
            Alphabet::Fp8 => self.frac_bits + K_MAX as u32 + 1,
            Alphabet::Bf16 => BF16_U_BITS,
        }
    }
    /// **WHICH Z1 THIS SITE STATES**: `true` when `L_Q` carries the row's own
    /// half-ulp and Z1 has no `q·` factor. Always true on the bf16 arm (it has
    /// never had a `q`), and above frac 40 on the fp8 arm
    /// ([`fp8_row_halfulp`]). Prover and verifier both branch on THIS, so there
    /// is one rule and neither is handed the regime.
    pub fn row_halfulp(&self) -> bool {
        match self.alphabet {
            Alphabet::Fp8 => fp8_row_halfulp(self.frac_bits),
            Alphabet::Bf16 => true,
        }
    }
    /// The `w` limbs' total width: [`W_BITS`] or [`BF16_W_BITS`].
    pub fn w_bits(&self) -> u32 {
        match self.alphabet {
            Alphabet::Fp8 => fp8_w_bits(self.frac_bits),
            Alphabet::Bf16 => BF16_W_BITS,
        }
    }
    pub fn direct(&self) -> bool {
        self.u_bits() <= self.range_bits
    }
    /// Limb widths for `U`/`V` in the limbed regime (empty when direct).
    pub fn u_limbs(&self) -> Vec<u32> {
        if self.direct() {
            return Vec::new();
        }
        split_widths(self.u_bits(), self.range_bits)
    }
    /// Limb widths for the optional `w` bound. See [`W_BITS`] for the width.
    pub fn w_limbs(&self) -> Vec<u32> {
        if !self.bound_w {
            return Vec::new();
        }
        split_widths(self.w_bits(), self.range_bits)
    }
    /// `w + WOFF ∈ [0, 2^w_bits)` is the shifted form the limbs bound.
    pub fn woff(&self) -> i128 {
        1i128 << (self.w_bits() - 1)
    }
}

fn split_widths(total: u32, max: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut left = total;
    while left > 0 {
        let w = left.min(max);
        out.push(w);
        left -= w;
    }
    out
}

// ---------------------------------------------------------------------------
// Column layout. `w`, `a`, `q` always; then U (direct) or U/V limbs; then the
// optional `w` limbs.
// ---------------------------------------------------------------------------

pub const L_W: usize = 0;
pub const L_A: usize = 1;
pub const L_Q: usize = 2;
const L_FIRST_EXTRA: usize = 3;

/// How many columns Design L commits per cast element, and where each lives.
///
/// **THE COST OF `v_col`.** The direct regime commits `V` as well as `U`: one
/// extra column, and the module doc says why nothing cheaper is sound. At the
/// production `site_params` (`bound_w: true`) the data columns go 8 → 9 and the
/// LogUp is UNCHANGED: its slot count goes 6 → 7 and both pad to 8, so the two
/// helper columns cover the same 8 slots. Without `bound_w` the slots go 2 → 3
/// and pad 2 → 4, which doubles the helpers: no production site runs that way.
#[derive(Clone, Debug)]
pub struct Layout {
    pub n_cols: usize,
    /// Index of the direct `U` column, if any.
    pub u_col: Option<usize>,
    /// Index of the direct `V` column, if any. Present exactly when `u_col` is.
    pub v_col: Option<usize>,
    /// `(base, widths)` of the `U` limbs, if limbed.
    pub u_limb: Option<(usize, Vec<u32>)>,
    pub v_limb: Option<(usize, Vec<u32>)>,
    pub w_limb: Option<(usize, Vec<u32>)>,
}

pub fn layout(p: &LeanParams) -> Layout {
    let mut n = L_FIRST_EXTRA;
    let (mut u_col, mut v_col, mut u_limb, mut v_limb, mut w_limb) =
        (None, None, None, None, None);
    if p.direct() {
        u_col = Some(n);
        n += 1;
        v_col = Some(n);
        n += 1;
    } else {
        let ul = p.u_limbs();
        u_limb = Some((n, ul.clone()));
        n += ul.len();
        v_limb = Some((n, ul.clone()));
        n += ul.len();
    }
    let wl = p.w_limbs();
    if !wl.is_empty() {
        w_limb = Some((n, wl.clone()));
        n += wl.len();
    }
    Layout { n_cols: n, u_col, v_col, u_limb, v_limb, w_limb }
}

// ---------------------------------------------------------------------------
// The alphabet, keyed on (a, q) rather than on the packed code.
// ---------------------------------------------------------------------------

/// `(a_j, q_j)` for every fp8 code: `a = ±mant·2^(f+k)` (the value AT frac `f`,
/// as an integer) and `q = 2^(K_MAX−k)`: or, above frac 40, the row's own
/// half-ulp `2^(f+k−1)` in `q`'s place ([`fp8_row_second`]). `k ↦ q` and
/// `k ↦ hb` are both injective, so the row SET is in bijection either way and
/// the dedup below behaves identically. DEDUPED: `+0` and `−0` are the same
/// pair: so the table is the set of legal `(a, q)`, which is what membership
/// means. Rebuilt by the verifier from `Fp8::from_bits`; nothing is read from
/// the proof.
pub fn alphabet_pairs(p: &LeanParams) -> Vec<(B, B)> {
    match p.alphabet {
        Alphabet::Fp8 => {
            let g = crate::fp8::grid();
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::with_capacity(256);
            for c in 0u32..256 {
                let v = <Fp8 as Dyadic>::from_bits(c);
                debug_assert!(v.is_canonical());
                let (s, mant, k) = v.dyadic();
                if !fp8_on_grid(g, mant, k) {
                    continue;
                }
                let a_int: i128 = {
                    let m = (mant as i128) << (p.frac_bits as i32 + k) as u32;
                    if s { -m } else { m }
                };
                // `q`, or the row's own half-ulp above frac 40: the SAME body
                // `pair_of` reads, so the table and the witness cannot disagree.
                let q_int: i128 = match fp8_row_second(p.frac_bits, k) {
                    Some(v) => v,
                    None => continue,
                };
                let pair = (embed_i128(a_int), embed_i128(q_int));
                if seen.insert(pair) {
                    out.push(pair);
                }
            }
            out
        }
        Alphabet::Bf16 => bf16_alphabet_pairs(p),
    }
}

/// [`Alphabet::Bf16`]'s `(a, hb)` rows at frac `f`: zero with the FTZ window;
/// every integer `|a| <= 255` (half-ulp below one step, so `hb = 0`); and
/// `±mant·2^j`, `mant ∈ [128, 255]`, `j ∈ [1, BF16_J_MAX]`, with
/// `hb = 2^(j−1)`: all subject to the FTZ floor `|a| >= 2^(f−14)`, which is
/// the same condition as `k >= BF16_K_MIN` (`mant·2^j >= 2^(f−14)` iff
/// `j >= f − 21` for `mant < 256`). Disjoint by construction, so no dedup.
fn bf16_alphabet_pairs(p: &LeanParams) -> Vec<(B, B)> {
    let f = p.frac_bits as i32;
    let floor: i128 = if f >= -crate::bf16::FTZ_EXP { 1i128 << (f + crate::bf16::FTZ_EXP) } else { 1 };
    let mut out = Vec::with_capacity(2 * (255 + 128 * BF16_J_MAX as usize) + 1);
    out.push((B::zero(), embed_i128(p.bf16_hb_zero())));
    let mut push = |a: i128, hb: i128| {
        out.push((embed_i128(a), embed_i128(hb)));
        out.push((embed_i128(-a), embed_i128(hb)));
    };
    for m in 1..=255i128 {
        if m >= floor {
            push(m, 0);
        }
    }
    for j in 1..=BF16_J_MAX {
        let hb = 1i128 << (j - 1);
        for mant in 128..=255i128 {
            let a = mant << j;
            if a >= floor {
                push(a, hb);
            }
        }
    }
    out
}

/// The alphabet row of ONE target at frac `f`: `(a, q)` on the fp8 arm,
/// `(a, hb)` on the bf16 arm: or `None` if the target is not a row: not
/// canonical, or (bf16) below the FTZ floor, which no honest cast produces and
/// the reveal arm would have accepted.
pub fn pair_of<T: Dyadic>(t: T, p: &LeanParams) -> Option<(i128, i128)> {
    pair_of_on(t, p, crate::fp8::grid())
}

/// [`pair_of`] on an explicit fp8 grid (read it once, outside a rayon region).
pub fn pair_of_on<T: Dyadic>(t: T, p: &LeanParams, g: crate::fp8::Fp8Grid) -> Option<(i128, i128)> {
    if !t.is_canonical() {
        return None;
    }
    let (s, mant, k) = t.dyadic();
    match p.alphabet {
        Alphabet::Fp8 => {
            if !fp8_on_grid(g, mant, k) {
                return None;
            }
            let sh = p.frac_bits as i32 + k;
            if !(0..100).contains(&sh) {
                return None;
            }
            let m = (mant as i128) << sh as u32;
            let second = fp8_row_second(p.frac_bits, k)?;
            Some((if s { -m } else { m }, second))
        }
        Alphabet::Bf16 => {
            if mant == 0 {
                return Some((0, p.bf16_hb_zero()));
            }
            // Sub-FTZ (including bf16's own subnormal shelf, `k = −133`): not a row.
            if k < BF16_K_MIN || !(128..=255).contains(&mant) {
                return None;
            }
            let sh = p.frac_bits as i32 + k;
            let a_mag: i128 = if sh >= 0 {
                if sh > 100 {
                    return None;
                }
                (mant as i128) << sh as u32
            } else {
                // `mant·2^sh` with `sh < 0`: an integer only if the low bits are
                // clear; a non-integer target is within no half-ulp of any
                // integer `w`, so it has no row.
                let d = (-sh) as u32;
                if d >= 8 || (mant as i128) & ((1i128 << d) - 1) != 0 {
                    return None;
                }
                (mant as i128) >> d
            };
            let hb = if sh >= 1 { 1i128 << (sh - 1) as u32 } else { 0 };
            Some((if s { -a_mag } else { a_mag }, hb))
        }
    }
}

// ---------------------------------------------------------------------------
// The merged lookup: ONE tagged table, ONE instance.
//
// Every witness entry is an AFFINE form in the committed columns, so the column
// itself is never committed: the verifier rebuilds `w(pt_b)` from openings of
// the constituents. `Slot::Fold` is `a + λ·q` (tag 0); `Slot::Range(col, tag)`
// is `col + μ·tag`; `Slot::Pad(tag)` is the constant `μ·tag`, which is the
// table row `value = 0` of that range and keeps the slot count a power of two.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Fold,
    Range(usize, u32),
    Pad(u32),
}

/// The slot list and the distinct range widths in use, in a canonical order both
/// sides derive from `params` alone.
pub fn slots(p: &LeanParams) -> (Vec<Slot>, Vec<u32>) {
    let lay = layout(p);
    let mut s = vec![Slot::Fold];
    let mut widths: Vec<u32> = Vec::new();
    let push_range = |col: usize, bits: u32, s: &mut Vec<Slot>, w: &mut Vec<u32>| {
        if !w.contains(&bits) {
            w.push(bits);
        }
        s.push(Slot::Range(col, bits));
    };
    // `V` is looked up in the SAME table as `U` and is what bounds `U` above.
    for c in [lay.u_col, lay.v_col].into_iter().flatten() {
        push_range(c, p.range_bits, &mut s, &mut widths);
    }
    for grp in [lay.u_limb.clone(), lay.v_limb.clone(), lay.w_limb.clone()].into_iter().flatten() {
        let (base, ws) = grp;
        for (j, &b) in ws.iter().enumerate() {
            push_range(base + j, b, &mut s, &mut widths);
        }
    }
    widths.sort_unstable();
    // Pad to a power of two with a legal constant row of the first width.
    let pad_bits = widths[0];
    while !s.len().is_power_of_two() {
        s.push(Slot::Pad(pad_bits));
    }
    (s, widths)
}

pub fn slot_tag(widths: &[u32], s: Slot) -> u64 {
    match s {
        Slot::Fold => 0,
        Slot::Range(_, b) | Slot::Pad(b) => {
            1 + widths.iter().position(|&x| x == b).expect("width registered") as u64
        }
    }
}

// ---------------------------------------------------------------------------
// The lookup arm
// ---------------------------------------------------------------------------

pub fn cast_ftree_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CastFtreeOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_CAST_FTREE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_CAST_FTREE={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CAST_FTREE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`cast_ftree_on`]. RAII, and
/// thread-local for the reason
/// [`crate::committed_requant::CommittedRequantOverride`] records: the suite
/// runs in parallel and an environment mutation is process-global.
#[cfg(any(test, feature = "test-support"))]
pub struct CastFtreeOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CastFtreeOverride {
    pub fn on(v: bool) -> Self {
        let prev = CAST_FTREE_OVERRIDE.with(|c| c.replace(Some(v)));
        CastFtreeOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        CAST_FTREE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CastFtreeOverride {
    fn drop(&mut self) {
        CAST_FTREE_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub enum CastLookup {
    Logup(LogupInstVirtual),
    FTree(FTreeVirtualProof),
}

impl CastLookup {
    pub fn is_ftree(&self) -> bool {
        matches!(self, CastLookup::FTree(_))
    }

    /// Every Ligero opening the lookup carries (for the column-count screen).
    fn openings(&self) -> Vec<&LigeroProofExt> {
        match self {
            CastLookup::Logup(i) => {
                let mut v = vec![&i.h0_a_proof, &i.h1_a_proof, &i.h0_b_proof, &i.h1_b_proof];
                #[cfg(feature = "field_k3")]
                v.extend([&i.h2.a_proof, &i.h2.b_proof]);
                v
            }
            CastLookup::FTree(f) => vec![&f.m_at_proof],
        }
    }
}

pub struct LeanCastProof {
    pub col_comms: Vec<LigeroCommitment>,
    /// The public sparse exception list (indices, ascending).
    pub exceptions: Vec<u32>,
    /// Openings of `w`, `a`, `q` at each exception's own binary point.
    pub exc_open: Vec<[E; 3]>,
    pub exc_proof: Vec<[LigeroProofExt; 3]>,
    pub lookup: CastLookup,
    /// Openings of every committed column at the lookup's reduced point (low
    /// half): these ARE the lookup's witness, reconstructed.
    pub open_lk: Vec<E>,
    pub open_lk_proof: Vec<LigeroProofExt>,
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    /// Openings of every committed column at the zero-check's reduced point.
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// The out-claim tie: `a` opened at each incoming claim's point.
    pub a_at: Vec<E>,
    pub a_at_proof: Vec<LigeroProofExt>,
    /// The emitted in-claim: `w` at rho.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Drop the whole range half of the merged lookup (`U`/`V`/`w` entries).
    pub static MUT_DROP_RANGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the alphabet half of the merged lookup.
    pub static MUT_DROP_ALPHABET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the Z1 zero-check entirely.
    pub static MUT_DROP_Z1: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the `V = 2HB − U` tie (the upper end of the residual bound).
    pub static MUT_DROP_UV: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the exception list's `|w| ≥ T` check (AC-8: false saturation).
    pub static MUT_DROP_EXC_MAG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the exception list's `a = ±T`, `q = 1` check (AC-6).
    pub static MUT_DROP_EXC_CODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the out-claim tie.
    pub static MUT_DROP_CLAIM_TIE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub fn mutf(#[allow(unused)] which: u8) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        match which {
            0 => MUT_DROP_RANGE.with(|c| c.get()),
            1 => MUT_DROP_ALPHABET.with(|c| c.get()),
            2 => MUT_DROP_Z1.with(|c| c.get()),
            3 => MUT_DROP_UV.with(|c| c.get()),
            4 => MUT_DROP_EXC_MAG.with(|c| c.get()),
            5 => MUT_DROP_EXC_CODE.with(|c| c.get()),
            _ => MUT_DROP_CLAIM_TIE.with(|c| c.get()),
        }
    }
    #[cfg(not(any(test, feature = "test-support")))]
    { false }
}

/// The slot list with the mutation-disabled halves removed. Both sides call it,
/// so the arity (and hence the transcript) stays in sync.
pub fn active_slots(p: &LeanParams) -> (Vec<Slot>, Vec<u32>) {
    let (s, widths) = slots(p);
    if !mutf(0) && !mutf(1) {
        return (s, widths);
    }
    let mut out: Vec<Slot> = s
        .into_iter()
        .filter(|sl| match sl {
            Slot::Fold => !mutf(1),
            Slot::Range(..) | Slot::Pad(_) => !mutf(0),
        })
        .collect();
    if out.is_empty() {
        out.push(Slot::Pad(widths[0]));
    }
    while !out.len().is_power_of_two() {
        let f = out[0];
        out.push(f);
    }
    (out, widths)
}

fn u_open(opens: &[E], lay: &Layout) -> E {
    if let Some(c) = lay.u_col {
        return opens[c];
    }
    let (base, ws) = lay.u_limb.as_ref().expect("limbed layout");
    let mut acc = E::zero();
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        acc += lift(B::from(1u64 << sh)) * opens[base + j];
        sh += w;
    }
    acc
}

fn v_open(opens: &[E], lay: &Layout) -> Option<E> {
    if let Some(c) = lay.v_col {
        return Some(opens[c]);
    }
    let (base, ws) = lay.v_limb.as_ref()?;
    let mut acc = E::zero();
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        acc += lift(B::from(1u64 << sh)) * opens[base + j];
        sh += w;
    }
    Some(acc)
}

fn w_bound_open(opens: &[E], lay: &Layout) -> Option<E> {
    let (base, ws) = lay.w_limb.as_ref()?;
    let mut acc = E::zero();
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        acc += lift(B::from(1u64 << sh)) * opens[base + j];
        sh += w;
    }
    Some(acc)
}

pub fn merged_table_active(
    p: &LeanParams,
    lambda: FoldCh,
    mu: FoldCh,
    sl: &[Slot],
    widths: &[u32],
) -> Vec<FoldCh> {
    let mut tbl: Vec<FoldCh> = Vec::new();
    if sl.iter().any(|s| matches!(s, Slot::Fold)) {
        tbl.extend(alphabet_pairs(p).into_iter().map(|(a, q)| fold_up(a) + lambda * fold_up(q)));
    }
    let used: Vec<u32> = widths
        .iter()
        .copied()
        .filter(|&b| sl.iter().any(|s| matches!(s, Slot::Range(_, x) | Slot::Pad(x) if *x == b)))
        .collect();
    for &b in &used {
        let tag = mu * fold_up(B::from(slot_tag(widths, Slot::Pad(b))));
        tbl.extend((0u64..(1u64 << b)).map(|v| fold_up(B::from(v)) + tag));
    }
    tbl
}

/// The LogUp arm on the fold's field: base at k = 2, the ext form at k = 3.
fn verify_cast_logup(
    table: &[FoldCh],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
) -> Option<(Vec<E>, E)> {
    #[cfg(not(feature = "field_k3"))]
    return verify_logup_virtual(table, n_vars, pcs, transcript, inst);
    #[cfg(feature = "field_k3")]
    return crate::committed_cast_logup::verify_logup_virtual_ext(table, n_vars, pcs, transcript, inst);
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

pub fn verify_lean_cast(
    out_claims: &[EvalClaim<E>],
    n_vars: usize,
    p: &LeanParams,
    transcript: &mut Transcript,
    proof: &LeanCastProof,
) -> Option<Vec<EvalClaim<E>>> {
    #[cfg(any(test, feature = "test-support"))]
    LAST_REJECT.with(|c| c.set(None));
    if !p.supported() {
        { tr(line!()); return None; }
    }
    if top_row_unbounded_refused(p) {
        { rj("v3_top_row_unbounded", line!()); return None; }
    }
    // CC-24: no exception list at the full-ZK byte 0xF6 (indices into weight-dependent data).
    if crate::resident::reduce::masked_port::cast_exceptions_gate(proof.exceptions.len()).is_err() {
        { rj(crate::resident::reduce::masked_port::NAME_CC24_EXCEPTIONS, line!()); return None; }
    }
    let lay = layout(p);
    let n = 1usize << n_vars;
    if proof.col_comms.len() != lay.n_cols {
        { tr(line!()); return None; }
    }
    let pcs = LigeroPcs { queries: QUERIES };
    // Every cast opening must carry exactly QUERIES columns.
    if proof
        .exc_proof
        .iter()
        .flatten()
        .chain(&proof.open_lk_proof)
        .chain(&proof.open_zc_proof)
        .chain(&proof.a_at_proof)
        .chain(std::iter::once(&proof.w_at_proof))
        .any(|o| o.cols().len() != QUERIES)
    {
        { rj("cast_query_count", line!()); return None; }
    }
    if proof.lookup.openings().iter().any(|o| o.cols().len() != QUERIES) {
        { rj("cast_lookup_query_count", line!()); return None; }
    }

    transcript.absorb_bytes(domain_label(p));
    transcript.absorb_bytes(&p.frac_bits.to_le_bytes());
    transcript.absorb_bytes(&p.range_bits.to_le_bytes());
    transcript.absorb_bytes(&[p.bound_w as u8]);
    transcript.absorb_bytes(&(n_vars as u32).to_le_bytes());
    for cm in &proof.col_comms {
        pcs.absorb_commitment_root(cm, transcript);
    }
    transcript.absorb_bytes(&(proof.exceptions.len() as u32).to_le_bytes());
    for &i in &proof.exceptions {
        transcript.absorb_bytes(&i.to_le_bytes());
    }

    // The exception list. Ascending and in range, so the public indicator `e` is
    // well defined and cannot double-count.
    if proof.exc_open.len() != proof.exceptions.len()
        || proof.exc_proof.len() != proof.exceptions.len()
    {
        { tr(line!()); return None; }
    }
    // A bf16 site cannot saturate (`Alphabet::Bf16`), so a listed element is a
    // free escape from Z1 and nothing else: refused outright.
    if p.alphabet == Alphabet::Bf16 && !proof.exceptions.is_empty() {
        { tr(line!()); return None; }
    }
    let mut prev: i64 = -1;
    for (slot, &i) in proof.exceptions.iter().enumerate() {
        if (i as usize) >= n || (i as i64) <= prev {
            { tr(line!()); return None; }
        }
        prev = i as i64;
        let pt = index_point(i as usize, n_vars);
        let [wv, av, qv] = proof.exc_open[slot];
        for (k, (val, pf)) in [
            (wv, &proof.exc_proof[slot][0]),
            (av, &proof.exc_proof[slot][1]),
            (qv, &proof.exc_proof[slot][2]),
        ]
        .into_iter()
        .enumerate()
        {
            let col = [L_W, L_A, L_Q][k];
            if !pcs.verify_ext(&proof.col_comms[col], &pt, val, pf, n_vars, transcript) {
                { tr(line!()); return None; }
            }
        }
        // At a BINARY point an MLE equals the base value, so the extension part
        // must vanish: otherwise the "integer" below is not the witness's.
        use crate::goldilocks::ext_is_base;
        if !ext_is_base(&wv) || !ext_is_base(&av) || !ext_is_base(&qv) {
            { tr(line!()); return None; }
        }
        let w_int = centered(wv.c0);
        // AC-8: a NON-saturating element may not buy its way out of Z1.
        if !mutf(4) && w_int.abs() < p.t() {
            { rj("exc_magnitude", line!()); return None; }
        }
        // AC-6: `±max` with a matching sign, which is `a = ±T` on the `k = K_MAX`
        // row. That row's `L_Q` entry is `q = 1` in the scaled regime and its own
        // half-ulp `HB = 2^(f+K_MAX−1)` in the per-row one: the same row, named
        // in the same coordinates the rest of the argument uses.
        if !mutf(5) {
            let want = if w_int < 0 { -p.t() } else { p.t() };
            if av.c0 != embed_i128(want) || !crate::goldilocks::ext_is_base(&av) {
                { rj("exc_top_row", line!()); return None; }
            }
            let want_q = if p.row_halfulp() { embed_i128(p.hb()) } else { B::one() };
            if qv.c0 != want_q {
                { rj("exc_top_row", line!()); return None; }
            }
        }
    }

    // The merged lookup, with a VIRTUAL witness.
    let (lambda, mu) = fold_challenges(transcript);
    let (sl, widths) = active_slots(p);
    let table = merged_table_active(p, lambda, mu, &sl, &widths);
    let lk_vars = n_vars + sl.len().trailing_zeros() as usize;
    // The arm is a PROTOCOL choice, not the prover's: refuse the one this
    // process did not ask for. Both arms are sound, but accepting whichever
    // arrives makes the weaker of any future pair reachable for free.
    if proof.lookup.is_ftree() != cast_ftree_on() {
        { tr(line!()); return None; }
    }
    let lk = match &proof.lookup {
        CastLookup::Logup(inst) => verify_cast_logup(&table, lk_vars, &pcs, transcript, inst),
        // Table in the fold field (base at k = 2, GF(p^3) at k = 3), then in E.
        CastLookup::FTree(f) => {
            let table_e: Vec<E> = table.iter().map(|&x| fold_lift(x)).collect();
            // Derived at the family's own `T` (241). It
            // is below MIN_PCS_QUERIES = 342, so the answer is `false` at every
            // width and the auditor gets the same `false` the prover did. The
            // day `QUERIES` reaches 342, this call has to read
            // `AttnPublic::private_run` and the gate that says so goes red first.
            let n_t = table_e.len().next_power_of_two().trailing_zeros() as usize;
            let hide_m = crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, true);
            verify_ftree_virtual(&table_e, lk_vars, &pcs, transcript, f, hide_m)
        }
    };
    let Some((pt_b, want_w_b)) = lk else {
        rj("lookup", line!());
        return None;
    };
    let lk_lo = pt_b[..n_vars].to_vec();
    // TOTALITY: the value list and the PROOF list are two independent
    // length-prefixed fields on the wire (`proof_wire`), so both are checked ,
    // checking one and indexing the other with the same `c` was a reachable
    // panic (`exposure_2_a_short_opening_list_panics_the_committed_verifier`).
    if proof.open_lk.len() != lay.n_cols || proof.open_lk_proof.len() != lay.n_cols {
        { tr(line!()); return None; }
    }
    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &lk_lo, proof.open_lk[c], &proof.open_lk_proof[c], n_vars, transcript)
        {
            { tr(line!()); return None; }
        }
    }
    // Rebuild the lookup witness's MLE at `pt_b` from the constituents. THIS is
    // the fold tie and the recomposition tie, fused into the definition of the
    // witness: there is no separate column that could disagree with them.
    let eqhi = eq_weights_ext(&pt_b[n_vars..]);
    let mut got = E::zero();
    for (j, &s) in sl.iter().enumerate() {
        let tag = fold_lift(mu * fold_up(B::from(slot_tag(&widths, s))));
        let v = match s {
            Slot::Fold => proof.open_lk[L_A] + fold_lift(lambda) * proof.open_lk[L_Q],
            Slot::Range(c, _) => proof.open_lk[c] + tag,
            Slot::Pad(_) => tag,
        };
        got += eqhi[j] * v;
    }
    if got != want_w_b {
        { rj("lookup_witness", line!()); return None; }
    }

    // Z1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let Some((zpt, zprod)) = verify3_ext(E::zero(), n_vars + 1, &proof.zc, transcript) else {
        tr(line!());
        return None;
    };
    let zlo = zpt[..n_vars].to_vec();
    if proof.open_zc.len() != lay.n_cols || proof.open_zc_proof.len() != lay.n_cols {
        { tr(line!()); return None; }
    }
    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &zlo, proof.open_zc[c], &proof.open_zc_proof[c], n_vars, transcript) {
            { tr(line!()); return None; }
        }
    }
    // The two things the REGIME decides about Z1 (`LeanParams::row_halfulp`):
    // what scales the residual (`q` column, or 1) and what bounds it (the
    // constant `HB`, or the row's own `hb` column, which rides in `L_Q`'s slot).
    // Always per-row on the bf16 arm; above frac 40 on the fp8 arm too, which is
    // what takes the `q·w` product: and with it the frac cap: out of Z1.
    let (q_term, hb) = if p.row_halfulp() {
        (E::one(), proof.open_zc[L_Q])
    } else {
        (proof.open_zc[L_Q], lift(embed_i128(p.hb())))
    };
    let uo = u_open(&proof.open_zc, &lay);
    let zeqhi = eq_weights_ext(&zpt[n_vars..]);
    let mut fv = zeqhi[0] * q_term + zeqhi[1] * (uo - hb);
    let gv = zeqhi[0] * (proof.open_zc[L_W] - proof.open_zc[L_A]) + zeqhi[1];
    if mutf(2) {
        fv = E::zero();
    }

    let mut corr = E::zero();
    for &i in &proof.exceptions {
        corr += eq_index(i as usize, &zlo) * eq_index(i as usize, &tau);
    }
    let wv = eq_point(&tau, &zlo) - corr;
    if fv != proof.zc_f || gv != proof.zc_g {
        { tr(line!()); return None; }
    }
    if zprod != wv * fv * gv {
        { tr(line!()); return None; }
    }

    if !mutf(3) {
        let Some(vo) = v_open(&proof.open_zc, &lay) else {
            tr(line!());
            return None;
        };
        if vo + uo != hb + hb {
            { tr(line!()); return None; }
        }
    }

    if p.bound_w {
        let Some(wb) = w_bound_open(&proof.open_zc, &lay) else {
            tr(line!());
            return None;
        };
        if wb != proof.open_zc[L_W] + lift(embed_i128(p.woff())) {
            { tr(line!()); return None; }
        }
    }

    // Claim interface.
    if proof.a_at.len() != out_claims.len() || proof.a_at_proof.len() != out_claims.len() {
        { tr(line!()); return None; }
    }
    let two_f = lift(crate::wide::pow2::<B>(p.frac_bits as i32));
    for (i, c) in out_claims.iter().enumerate() {
        if c.point.len() != n_vars {
            { tr(line!()); return None; }
        }
        if !pcs.verify_ext(
            &proof.col_comms[L_A],
            &c.point,
            proof.a_at[i],
            &proof.a_at_proof[i],
            n_vars,
            transcript,
        ) {
            { tr(line!()); return None; }
        }
        // `a = out_value · 2^f`, a PUBLIC power of two, so the reveal path's own
        // claim is usable unchanged.
        if !mutf(6) && proof.a_at[i] != c.value * two_f {
            { tr(line!()); return None; }
        }
    }
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.col_comms[L_W], &rho, proof.w_at, &proof.w_at_proof, n_vars, transcript)
    {
        { tr(line!()); return None; }
    }
    let inv_frac = lift(crate::wide::pow2::<B>(-(p.frac_bits as i32)));
    Some(vec![EvalClaim { point: rho, value: proof.w_at * inv_frac }; out_claims.len()])
}

pub const SITE_RANGE_BITS: u32 = 16;

/// The [`LeanParams`] a production cast site at `target_frac` runs, and the ONE
/// body both parties derive them from.
///
/// `target_frac` is absorbed under `cast::CAST_FRAC_TAG` before any challenge is
/// squeezed, and the other two fields are constants: so this is a pure function
/// of transcript-bound public data and neither side is handed a parameter.
///
/// `bound_w: true` is not optional. Without it `q·(w − a) ≡ HB − U (mod p)` is
/// satisfiable by a WRAPPED `w` over Goldilocks (the module doc's
/// `the_unbounded_w_gap_is_real`, and `MEMORY: u64-bounds-vacuous-over-goldilocks`),
/// and the reveal path's `magnitude_in_budget` has no analogue here.
pub fn site_params(target_frac: u32) -> LeanParams {
    site_params_of::<Fp8>(target_frac)
}

/// [`site_params`] for the alphabet `T`'s targets live on. The alphabet is a
/// property of the TYPE in both parties' signatures (`Dyadic::LEAN_ALPHABET`),
/// so, like the other two fields, it is derived and never handed over.
///
/// # Panics
///
/// On a `T` with no Design L alphabet. Unreachable through the dispatch: every
/// caller sits behind `committed_cast_discharge::<T>`, whose first clause is
/// `T::COMMITTED_CAST_CAPABLE == T::LEAN_ALPHABET.is_some()`. This is a
/// type-level invariant, not proof data, so the panic is the right shape.
pub fn site_params_of<T: Dyadic>(target_frac: u32) -> LeanParams {
    LeanParams {
        frac_bits: target_frac,
        range_bits: SITE_RANGE_BITS,
        bound_w: true,
        alphabet: T::LEAN_ALPHABET.expect("site_params_of on a type with no Design L alphabet"),
    }
}

/// The transcript's domain label for one alphabet. Distinct labels, so an fp8
/// and a bf16 argument at the same frac never share a Fiat–Shamir prefix: and
/// the fp8 label is byte-identical to what it was before the bf16 arm existed,
/// which is what keeps the `version_1` FS golden where it is.
pub fn domain_label(p: &LeanParams) -> &'static [u8] {
    match p.alphabet {
        Alphabet::Fp8 => b"zkml/committed-cast-lean/v1",
        Alphabet::Bf16 => b"zkml/committed-cast-lean/bf16/v1",
    }
}

pub fn committed_columns(p: &LeanParams) -> (usize, usize) {
    let data = layout(p).n_cols;
    let (sl, _) = slots(p);
    // ONE LogUp instance: two base helper columns (`h0`, `h1`) over a witness of
    // `slots · N`, and NO committed witness column (it is virtual).
    let helpers = 2 * sl.len();
    (data, helpers)
}
