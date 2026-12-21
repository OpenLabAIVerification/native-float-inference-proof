use std::cell::RefCell;

use ark_ff::{Field, One, Zero};

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::logup_ftree_verify::{verify_ftree_virtual_with, FTreeVirtualProof};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Env knob: `0` (default, today's plaintext row scales) or `1` (committed).
///
/// Same shape as [`crate::rowscale_certify::rowscale_cert_version`] and
/// `cast::committed_cast_version`, and for the same reason: it is a protocol
/// ARM selector, absorbed nowhere and read by both parties, so a prover and a
/// verifier on different arms produce different proof SHAPES which the arm
/// screen refuses by name. **Panics on anything else**, because silently reading
/// an unknown string as "off" would let a deployment believe the prompt channel
/// is closed when it is open.
///
/// **Panics on `ZKML_ROWSCALE_CERT >= 1` as well**: see the module doc.
pub fn committed_rowscale_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = CommittedRowscaleOverride::get() {
        return v && refuse_cert_with_commitment(v);
    }
    // THROUGH THE PROFILE SHIM, not `std::env::var`: this is a bundle flag
    // (`zkml_verifier::profile`), and a reader that goes straight to the
    // environment cannot be reached by a profile. No-op while the bundle line is
    // commented out; the point is that the uncomment is then all it takes.
    let on = match crate::privacy_profile::var("ZKML_COMMITTED_ROWSCALE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_ROWSCALE={other:?} is not a known row-scale commitment arm \
                 (expected 0 or 1)"
            ),
        },
    };
    on && refuse_cert_with_commitment(on)
}

/// The named refusal of the one combination this arm cannot honour. Returns
/// `true` (so the caller can `&&` it) or panics.
fn refuse_cert_with_commitment(on: bool) -> bool {
    assert!(
        !(on && crate::rowscale_certify::rowscale_cert_version() >= 1),
        "ZKML_COMMITTED_ROWSCALE=1 is REFUSED together with ZKML_ROWSCALE_CERT=1: the \
         certificate's `sum_sq` reveal (8 B/row, rowscale_certify.rs:26-30) is a FINER \
         plaintext function of the same token rows than the row scale it certifies — \
         committing `r` while publishing `sum_sq` closes nothing. Run one or the other."
    );
    true
}

/// Domain tag reused from [`crate::resident::reduce::ROWSCALE_TAG`] on purpose:
/// the root stands in the vector's place at the same site, and a second tag
/// would make the two absorbs look like two different protocol events when they
/// are one event with two representations.
pub use crate::resident::reduce::ROWSCALE_TAG;

/// [`crate::resident::reduce::absorb_row_scales`] with the COMMITMENT ROOT in the
/// vector's place. Same tag, same length framing, same point in the stream.
pub fn absorb_row_scale_root(t: &mut Transcript, rows: usize, c: &LigeroCommitment) {
    t.absorb_bytes(ROWSCALE_TAG);
    t.absorb_u64s(&[rows as u64]);
    t.absorb_bytes(&c.root);
}

/// The verifier's S1 absorb: no root bytes at version 4 (E-18 form C).
pub fn absorb_row_scale_link(t: &mut Transcript, rows: usize, c: &LigeroCommitment) {
    if crate::skel::v4port::active() {
        t.absorb_bytes(ROWSCALE_TAG);
        t.absorb_u64s(&[rows as u64]);
    } else {
        absorb_row_scale_root(t, rows, c);
    }
}

/// Slot of `final_rf` in the concatenation.
pub const SLOT_FINAL: usize = 0;
/// Slot of `attn_r[l]`.
pub fn slot_attn(l: usize) -> usize {
    1 + 2 * l
}
/// Slot of `mlp_rf[l]`. Adjacent to the attention slot so that
/// `resident::layer_sound::verify_layer_sound` can DERIVE it from the attention
/// one it was handed, instead of threading a layer index through every half.
pub fn slot_mlp(l: usize) -> usize {
    2 + 2 * l
}
/// Number of slots the concatenation holds: `2L+1`, before padding.
pub fn n_slots(n_layers: usize) -> usize {
    2 * n_layers + 1
}
/// Variables indexing the slot half: `ceil(log2(2L+1))`.
pub fn n_slot_vars(n_layers: usize) -> usize {
    n_slots(n_layers).next_power_of_two().trailing_zeros() as usize
}

/// Exact Oracle-6 `rowscale_vec_{k}` suffix for logical slot `logical_slot in 0..(2*layers + 1)`.
/// Maps logical slot `0` (`rms.final`) to suffix `2 * layers` and logical slot `s >= 1` to `s - 1`.
pub const fn oracle6_suffix(logical_slot: usize, layers: usize) -> usize {
    if logical_slot == 0 {
        2 * layers
    } else {
        logical_slot - 1
    }
}

/// Inverse of [`oracle6_suffix`]: maps Oracle-6 `rowscale_vec_{suffix}` suffix `0..=2*layers`
/// to logical slot `0..(2*layers + 1)`.
pub const fn logical_slot_of_oracle6(suffix: usize, layers: usize) -> usize {
    if suffix == 2 * layers {
        0
    } else {
        suffix + 1
    }
}

/// Producer site that owns one of the `2*L + 1` RMSNorm row-scale vectors (`33` at `L = 16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RmsSiteOwner {
    /// Logical slot `0` -> `rowscale_vec_{2*L}` (`X3(L - 1)`, `rms.final`, layer `L - 1`).
    FinalLayerX3,
    /// Logical slot `1` -> `rowscale_vec_0` (`x0(gather)`, `attn.n1` L0, Oracle 6).
    GatherX0,
    /// Logical slot `2 + 2*l` -> `rowscale_vec_{2*l + 1}` (`X2(l)`, `mlp.normed` L`l`, `l < L`).
    LayerX2(usize),
    /// Logical slot `3 + 2*l` -> `rowscale_vec_{2*l + 2}` (`X3(l)`, `attn.n1` L`l + 1`, `l + 1 < L`).
    LayerX3(usize),
}

/// Map a logical row-scale slot `0..(2*layers + 1)` to its [`RmsSiteOwner`].
/// Returns `None` if `layers == 0` or `logical_slot >= 2*layers + 1`.
pub fn owner_of_logical_slot(logical_slot: usize, layers: usize) -> Option<RmsSiteOwner> {
    if layers == 0 {
        return None;
    }
    match logical_slot {
        0 => Some(RmsSiteOwner::FinalLayerX3),
        1 => Some(RmsSiteOwner::GatherX0),
        s if s % 2 == 0 => {
            let l = (s - 2) / 2;
            (l < layers).then_some(RmsSiteOwner::LayerX2(l))
        }
        s => {
            let l = (s - 3) / 2;
            (l + 1 < layers).then_some(RmsSiteOwner::LayerX3(l))
        }
    }
}

/// Exact inverse of [`owner_of_logical_slot`]: returns `None` if `layers == 0` or the layer index
/// is out of range (`l >= layers` for `LayerX2(l)`, or `l + 1 >= layers` for `LayerX3(l)`).
pub fn logical_slot_of_owner(owner: RmsSiteOwner, layers: usize) -> Option<usize> {
    if layers == 0 {
        return None;
    }
    match owner {
        RmsSiteOwner::FinalLayerX3 => Some(0),
        RmsSiteOwner::GatherX0 => Some(1),
        RmsSiteOwner::LayerX2(l) => {
            if l < layers {
                l.checked_mul(2).and_then(|v| v.checked_add(2))
            } else {
                None
            }
        }
        RmsSiteOwner::LayerX3(l) => {
            if l.checked_add(1).is_some_and(|next| next < layers) {
                l.checked_mul(2).and_then(|v| v.checked_add(3))
            } else {
                None
            }
        }
    }
}

pub fn n_pad_vars(base: usize, queries: usize, hide: bool) -> usize {
    if !hide {
        return 0;
    }
    (base..=zkml_verifier::sound_inference::MAX_LOG2_DIM)
        .find(|&nv| crate::hash_pcs::hiding_is_a_promise_here(nv, queries, true))
        .map_or(0, |nv| nv - base)
}

pub fn concat_message(
    final_rf: &[B],
    attn_r: &[Vec<B>],
    mlp_rf: &[Vec<B>],
    n_row_vars: usize,
    n_pad_vars: usize,
) -> Option<(Vec<B>, Vec<u32>)> {
    if attn_r.len() != mlp_rf.len() {
        return None;
    }
    let rows = 1usize << n_row_vars;
    let nsv = n_slot_vars(attn_r.len()) + n_pad_vars;
    let mut msg = vec![B::one(); rows << nsv];
    let mut fracs = vec![0u32; n_slots(attn_r.len())];
    let mut place = |slot: usize, v: &[B]| -> Option<()> {
        if v.len() != rows {
            return None;
        }
        let k = crate::scale::leaf_frac(v)?;
        let two_k = crate::wide::pow2::<B>(k.get() as i32);
        for (dst, &s) in msg[slot * rows..(slot + 1) * rows].iter_mut().zip(v) {
            *dst = s * two_k;
        }
        *fracs.get_mut(slot)? = k.get();
        Some(())
    };
    place(SLOT_FINAL, final_rf)?;
    for (l, v) in attn_r.iter().enumerate() {
        place(slot_attn(l), v)?;
    }
    for (l, v) in mlp_rf.iter().enumerate() {
        place(slot_mlp(l), v)?;
    }
    Some((msg, fracs))
}

// ---------------------------------------------------------------------------
// THE RANGE ARGUMENT: what makes the committed column a row-scale vector
// ---------------------------------------------------------------------------

pub const ROW_SCALE_MAG_BITS: u32 = 20;

/// Variables of the range table. The mantissa is odd, so it is looked up as
/// `w = (u−1)/2 ∈ [0, 2^(B−1))`: the oddness is not a second argument, it is
/// what the halving BUYS.
pub const fn range_table_vars() -> usize {
    (ROW_SCALE_MAG_BITS - 1) as usize
}

pub const ROW_SCALE_MAG_BITS_V6: u32 = 22;

pub const ROW_SCALE_MAG_BITS_V7: u32 = 34;
/// CC-22 radix in bits: `B = 2^17`.
pub const ROW_SCALE_RADIX_BITS_V7: u32 = 17;
/// CC-22 low-limb bit width (`lo in [0, 2^17)`).
pub const ROW_SCALE_LO_BITS_V7: u32 = 17;
/// CC-22 high-limb bit width (`hi in [0, 2^16)`).
pub const ROW_SCALE_HI_BITS_V7: u32 = 16;
/// CC-22 canonical dead-row mantissa (`S == 0`): `2^14 | 1 = 16,385` (`lo = 8,192, hi = 0`).
pub const ROW_SCALE_DEAD_U: u64 = 16_385;

const _: () = assert!(ROW_SCALE_LO_BITS_V7 == ROW_SCALE_RADIX_BITS_V7);
const _: () = assert!(1 + ROW_SCALE_LO_BITS_V7 + ROW_SCALE_HI_BITS_V7 == ROW_SCALE_MAG_BITS_V7);
const _: () = assert!(ROW_SCALE_DEAD_U == ((1u64 << FRAC_ROWSCALE_V6) | 1));

/// Fixed row-scale frac at exact `0xF6` (and `0xF7`, E-15 (3), E-25 (1)(f)(ii), CC-38): the same
/// number as `zkml_verifier::frac_table_v6::FRAC_ROWSCALE`.
pub const FRAC_ROWSCALE_V6: u32 = zkml_verifier::frac_table_v6::FRAC_ROWSCALE;

/// Refusal text: a row-scale mantissa `u` is not an odd integer in `[1, 2^bits)` (no clip).
pub const NAME_ROWSCALE_U_BOUND: &str = "row-scale mantissa u is not an odd integer in [1, 2^bits)";
/// Refusal text: a committed row-scale slot declares a frac other than the fixed 14 at `0xF6`.
pub const NAME_ROWSCALE_FRAC_V6: &str = "row-scale slot frac is not the fixed FRAC_ROWSCALE = 14 at 0xF6";

/// The mantissa bound in bits at statement byte `stmt`: [`ROW_SCALE_MAG_BITS_V7`] (`34`) at `0xF7`,
/// [`ROW_SCALE_MAG_BITS_V6`] (`22`) at exact `0xF6` (`is_v6_exact`), [`ROW_SCALE_MAG_BITS`] (`20`)
/// elsewhere.
pub fn row_scale_mag_bits_at(stmt: u8) -> u32 {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        ROW_SCALE_MAG_BITS_V7
    } else if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        ROW_SCALE_MAG_BITS_V6
    } else {
        ROW_SCALE_MAG_BITS
    }
}

/// CC-22 (`0xF7` only) two-limb RTIE table widths: `(n_t_lo = 17, n_t_hi = 16)`.
pub const fn range_table_vars_v7() -> (usize, usize) {
    (ROW_SCALE_LO_BITS_V7 as usize, ROW_SCALE_HI_BITS_V7 as usize)
}

/// [`range_table_vars`] at statement byte `stmt`: `21` at exact `0xF6` (`is_v6_exact`), `19` at
/// `0x04`/`0xF4`/`0xF5`. At `0xF7` (`is_v7zk`), two separate tables are used (`(17, 16)` via
/// [`range_table_vars_v7`]); this function returns the low-limb width `17` (never `33`, avoiding
/// any `2^33` single-table allocation).
pub fn range_table_vars_at(stmt: u8) -> usize {
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        ROW_SCALE_LO_BITS_V7 as usize
    } else if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        (ROW_SCALE_MAG_BITS_V6 - 1) as usize
    } else {
        range_table_vars()
    }
}

/// CC-22 (`0xF7`): split an odd 34-bit row-scale mantissa `u in [1, 2^34)` into `(lo, hi)` with
/// `lo < 2^17`, `hi < 2^16`, and `u == 1 + 2 * (lo + 2^17 * hi)`. Refuses even `u` (including `0`)
/// by `NAME_RS_V7_EVEN_U` and `u >= 2^34` by `NAME_RS_V7_OVERFLOW_35B`.
pub fn split_odd_u34(u: u64) -> Result<(u64, u64), &'static str> {
    if u & 1 == 0 {
        return Err(crate::skel::v4v::rtie_c1b::NAME_RS_V7_EVEN_U);
    }
    if u >= (1u64 << ROW_SCALE_MAG_BITS_V7) {
        return Err(crate::skel::v4v::rtie_c1b::NAME_RS_V7_OVERFLOW_35B);
    }
    let half = (u - 1) >> 1;
    let lo = half & ((1u64 << ROW_SCALE_LO_BITS_V7) - 1);
    let hi = half >> ROW_SCALE_RADIX_BITS_V7;
    assert!(hi < (1u64 << ROW_SCALE_HI_BITS_V7));
    Ok((lo, hi))
}

/// Exact 256-bit product `(hi, lo)` of two `u128` integers (`a * b = hi * 2^128 + lo`).
fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;
    let ll = a_lo * b_lo;
    let lh = a_lo * b_hi;
    let hl = a_hi * b_lo;
    let hh = a_hi * b_hi;
    let mid = (ll >> 64) + (lh & 0xFFFF_FFFF_FFFF_FFFF) + (hl & 0xFFFF_FFFF_FFFF_FFFF);
    let lo = (ll & 0xFFFF_FFFF_FFFF_FFFF) | (mid << 64);
    let hi = hh + (lh >> 64) + (hl >> 64) + (mid >> 64);
    (hi, lo)
}

/// Branchless, overflow-free exact comparison `a * b <= 2^83` for arbitrary `u128` operands,
/// returning `1u128` if `a * b <= 2^83` and `0u128` otherwise (zero secret branches).
#[inline(always)]
fn mul_u128_le_pow2_83_bit(a: u128, b: u128) -> u128 {
    const LIM: u128 = 1u128 << 83;
    let (hi, lo) = mul_u128_wide(a, b);
    // `hi_nz = 1` iff `hi != 0`, `0` iff `hi == 0`.
    let hi_nz = (hi | hi.wrapping_neg()) >> 127;
    // `lo_gt = 1` iff `lo > LIM` (borrow of `LIM - lo`), `0` iff `lo <= LIM`.
    let lo_gt = ((lo & !LIM) | (!(lo ^ LIM) & LIM.wrapping_sub(lo))) >> 127;
    1u128 ^ (hi_nz | lo_gt)
}

/// Overflow-free exact comparison `a * b <= 2^83` for arbitrary `u128` operands.
#[cfg(test)]
fn mul_u128_le_pow2_83(a: u128, b: u128) -> bool {
    mul_u128_le_pow2_83_bit(a, b) != 0
}

/// CC-22 / Astra 6.3 exact unshifted integer row-scale mantissa from `S = sum_{c=0}^{2047} X_c^2`
/// (matching `prover_ref.py:exact_u_from_S`, zero floating-point, S4-17 constant-time host impl):
/// - Dead row (`s == 0`): returns [`ROW_SCALE_DEAD_U`] (`16,385`).
/// - Live row (`s > 0`): returns the unique odd `u >= 1` satisfying
///   `max(0, 2*u - 3)^2 * s <= 2^83 < (2*u + 1)^2 * s`.
///
/// Computed via a fixed 42-bit branchless binary search (`floor(sqrt(2^83 / s)) < 2^42` for all
/// `s >= 1`), with zero divisions, zero `leading_zeros`, and zero secret-dependent branches.
#[inline(never)]
pub fn rowscale_exact_unshifted_u(s: u128) -> u64 {
    // `s_nz = 1` iff `s != 0`, `0` iff `s == 0`.
    let s_nz = (s | s.wrapping_neg()) >> 127;
    let mut m = 0u128;
    let mut b = 42u32;
    while b > 0 {
        b -= 1;
        let bit = 1u128 << b;
        let cand = m | bit;
        // `cand < 2^42`, so `cand * cand < 2^84 < 2^128` (overflow-free).
        let sq = cand.wrapping_mul(cand);
        let le = mul_u128_le_pow2_83_bit(sq, s) & s_nz;
        m |= bit & 0u128.wrapping_sub(le);
    }
    let w = m.wrapping_add(1) >> 2;
    let u_live = 1u64.wrapping_add((w as u64) << 1);
    let live_mask = 0u64.wrapping_sub(s_nz as u64);
    (u_live & live_mask) | (ROW_SCALE_DEAD_U & !live_mask)
}

/// Decompose a committed row-scale column `msg` (`u` mantissas) into raw `(lo, hi)` `u64` limb
/// vectors for `0xF7` CC-22 RTIE. Refuses any non-canonical, even, or `>= 2^34` entry by name.
pub fn range_witness_2limb_u64(msg: &[B]) -> Result<(Vec<u64>, Vec<u64>), &'static str> {
    let mut lo_v = Vec::with_capacity(msg.len());
    let mut hi_v = Vec::with_capacity(msg.len());
    for &u in msg {
        let Some((false, m)) = crate::wide::decompose_exact_dyadic::<B>(u, 0, 64) else {
            return Err(crate::skel::v4v::rtie_c1b::NAME_RS_V7_OVERFLOW_35B);
        };
        let (lo, hi) = split_odd_u34(m)?;
        lo_v.push(lo);
        hi_v.push(hi);
    }
    Ok((lo_v, hi_v))
}

/// Domain tag for the `0xF7` CC-22 recombination challenge `r_recomb in GF(p^3)^{n_w}`.
pub const ROWSCALE_RECOMB_TAG: &[u8] = b"zkml/rowscale-recomb/v7";

/// Domain tag for the range argument. The verifier is HANDED nothing about this
/// table: it is `{0, …, 2^(B−1)−1}`, fixed by a compiled-in constant: so what
/// binds before `α` is the constant itself, not `2^19` values nobody chose.
pub const ROWSCALE_RANGE_TAG: &[u8] = b"zkml/rowscale-range/v1";

/// The public table `{0, …, 2^(B−1) − 1}`, lifted. Only the PROVER builds it
/// (multiplicities and the table-side tree need it element-wise); the verifier
/// evaluates its MLE in `O(n_t)`: see [`identity_mle`].
pub fn range_table() -> Vec<E> {
    range_table_at(0xF4)
}

pub fn range_table_at(stmt: u8) -> Vec<E> {
    (0..1u64 << range_table_vars_at(stmt)).map(|j| crate::resident::reduce::lift(B::from(j))).collect()
}

/// **THE TABLE'S MLE, CLOSED FORM.** The table is the identity on
/// `[0, 2^n_t)`, and the multilinear extension of `f(j) = j` over the
/// little-endian boolean cube is `Σ_b 2^b · ζ_b`. So the verifier never
/// materialises, absorbs or scans `2^(B−1)` entries: `O(n_t)` field operations
/// replace `O(2^n_t)`, and the `absorb_table` hook absorbs the WIDTH instead of
/// the values.
pub fn identity_mle(zeta: &[E]) -> E {
    let mut acc = E::zero();
    let mut w = E::one();
    let two = crate::resident::reduce::lift(B::from(2u64));
    for &z in zeta {
        acc += w * z;
        w *= two;
    }
    acc
}

/// The virtual witness the tree looks up: `w_i = (u_i − 1)/2`.
///
/// **PROVER-SIDE, AND IT PANICS.** A column entry that is not an odd integer in
/// `[1, 2^ROW_SCALE_MAG_BITS)` cannot be proved: the honest prover has no
/// multiplicity to build: so failing here with the offending value beats
/// failing three frames down inside `multiplicities_ext` with `None`.
///
/// The one row-scale RULE in this tree that does NOT force an odd mantissa is
/// `resident::model::faithful_inference::certified_row_scale_rule` (it rounds an rsqrt
/// and keeps whatever parity falls out), and that rule is reachable only at
/// `rowscale_certify::rowscale_cert_version() >= 1`, which
/// [`committed_rowscale_on`] already REFUSES together with this arm, by name.
pub fn range_witness(msg: &[B]) -> Vec<E> {
    range_witness_bits(msg, ROW_SCALE_MAG_BITS)
}

/// [`range_witness`] at statement byte `stmt` (the bound is [`row_scale_mag_bits_at`]).
pub fn range_witness_at(msg: &[B], stmt: u8) -> Vec<E> {
    range_witness_bits(msg, row_scale_mag_bits_at(stmt))
}

/// [`range_witness`] with the bound named in bits. Panics (the refusal, no clip) on an entry that
/// is not an odd integer in `[1, 2^bits)`.
pub fn range_witness_bits(msg: &[B], bits: u32) -> Vec<E> {
    let bound = 1u128 << bits;
    msg.iter()
        .map(|&u| {
            // the refusal text names the bound only: no row index and no u (E-22)
            let m = match crate::wide::decompose_exact_dyadic::<B>(u, 0, 64) {
                Some((false, m)) if (m as u128) < bound && m % 2 == 1 => m,
                _ => panic!("{NAME_ROWSCALE_U_BOUND} (bound 2^{bits}): not an ODD integer in [1, 2^{bits})"),
            };
            crate::resident::reduce::lift(B::from(m >> 1))
        })
        .collect()
}

/// The fixed-`k` row-scale derivation of the `0xF6` prover (CC-38): `u_i = round(2^k / rms_i)
/// .max(1) | 1` at `k` = [`FRAC_ROWSCALE_V6`], `r_i = u_i / 2^k`, with no per-site fitted `k`. A
/// dead row (`rms = 0`) has `u = 2^k | 1`. Refuses by [`NAME_ROWSCALE_U_BOUND`] (the bound only,
/// no row and no `u`) when some `u_i` reaches `2^bits` for `bits` = [`row_scale_mag_bits_at`]`(stmt)`;
/// never clips. Same arithmetic as `scale::rmsnorm_row_scales` at a fixed `k`.
pub fn rowscale_fixed_k_v6(
    x: &[B],
    frac: crate::scale::Frac,
    rows: usize,
    cols: usize,
    stmt: u8,
) -> Result<Vec<B>, String> {
    let k = FRAC_ROWSCALE_V6;
    let bound = 1u128 << row_scale_mag_bits_at(stmt);
    let rms = crate::scale::row_rms(x, frac, rows, cols);
    let two_k = 2f64.powi(k as i32);
    let mut out = Vec::with_capacity(rows);
    for &rms_i in rms.iter() {
        let scale = if rms_i > 0.0 { two_k / rms_i } else { two_k };
        let rm = (scale.round().max(1.0) as u64) | 1;
        if (rm as u128) >= bound {
            return Err(format!("{NAME_ROWSCALE_U_BOUND} (bound 2^{})", row_scale_mag_bits_at(stmt)));
        }
        out.push(crate::wide::fixed_point_to_field::<B>(false, rm, k));
    }
    Ok(out)
}

pub fn rowscale_rsb_final(x: &[B], frac: crate::scale::Frac, rows: usize, cols: usize, stmt: u8) -> Result<Vec<B>, String> {
    use crate::fasr_next::n3_slot0::mode_t::{u_of_rsb, N3_RSB_DEAD_ROW, N3_RSB_M_LOW, N3_SUMSQ_BOUND};
    const FX: u32 = 21;
    const SH: u32 = 23;
    const QB: u32 = 43;
    const XB: u32 = 33;
    if x.len() != rows * cols || !cols.is_power_of_two() || frac.0 > FX {
        return Err(format!("N3_RSB_SHAPE at rms.final: needs frac <= {FX} and a power-of-2 width"));
    }
    let rb = row_scale_mag_bits_at(stmt);
    let nd = cols.trailing_zeros();
    let four_n = 1u128 << (nd + 49);
    let d = (1u128 << (rb + 1)) - 1;
    let m_min = four_n / (d * d) + 1;
    let up = FX - frac.0;
    let mut out = Vec::with_capacity(rows);
    for i in 0..rows {
        let mut t = 0u128;
        for &v in &x[i * cols..(i + 1) * cols] {
            let Some((_, m)) = crate::wide::decompose_exact_dyadic::<B>(v, frac.0, 64) else {
                return Err(format!("N3 element is not a dyadic at its frac at rms.final, row {i}"));
            };
            let xv = u128::from(m) << up;
            if xv >= 1u128 << XB {
                return Err(format!("N3 element above the bound at rms.final, row {i}"));
            }
            t += xv * xv;
        }
        let q = t >> SH;
        if q >= 1u128 << QB {
            return Err(format!("{N3_SUMSQ_BOUND} at rms.final, row {i}"));
        }
        if q == 0 {
            return Err(format!("{N3_RSB_DEAD_ROW} at rms.final, row {i}"));
        }
        if q < m_min {
            return Err(format!("{N3_RSB_M_LOW} at rms.final, row {i}"));
        }
        let u = u_of_rsb(four_n, q);
        assert!(u < 1u128 << rb && u % 2 == 1, "{NAME_ROWSCALE_U_BOUND} (bound 2^{rb})");
        out.push(crate::wide::fixed_point_to_field::<B>(false, u as u64, FRAC_ROWSCALE_V6));
    }
    Ok(out)
}

/// Prover-side screen of the per-slot fracs of [`concat_message`] at `stmt`: at exact `0xF6` every
/// slot frac must be the fixed [`FRAC_ROWSCALE_V6`] (no per-slot `leaf_frac` rides on the wire
/// there); elsewhere the fitted fracs are free (`Ok`).
pub fn check_slot_fracs_v6(stmt: u8, fracs: &[u32]) -> Result<(), String> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    match fracs.iter().position(|&f| f != FRAC_ROWSCALE_V6) {
        None => Ok(()),
        Some(i) => Err(format!("{NAME_ROWSCALE_FRAC_V6}: slot {i} declares {}", fracs[i])),
    }
}

/// **THE RANGE ARGUMENT, VERIFIED**: every committed row scale is a positive,
/// non-zero, odd-mantissa dyadic at the frac its slot DECLARES.
///
/// This is the screen `row_scales_are_positive_dyadics` runs on the plaintext
/// arm, re-expressed as a lookup because the vector is not on the wire. It
/// establishes, for every entry of the committed column:
///
/// * `u_i` is an INTEGER: so `r_i = u_i·2^-k` is a dyadic, not an arbitrary
///   field element;
/// * `u_i ≥ 1`: so no row scale is ZERO, and no token's normalization is
///   deleted;
/// * `u_i < 2^ROW_SCALE_MAG_BITS`: so `u_i` is not a NEGATIVE value wearing its
///   centered representative `p − |u|`, and the magnitude is bounded;
/// * `u_i` is ODD: so the DECLARED `k_slot` is exactly `leaf_frac(r_slot)`. A
///   prover who inflates the declared frac by `d` commits mantissas divisible by
///   `2^d` and is refused here; one who deflates it commits non-integers and is
///   refused by the same lookup. The plaintext arm got that for free because it
///   DERIVED the frac.
///
/// The tie the virtual arm leaves to the caller is `ũ(ζ) = 2·w(ζ) + 1`, pushed
/// into the row-scale claim sink as one more claim on the SAME commitment at the
/// SAME arity, so it is discharged by the batch and the ONE opening that already
/// exist. No second opening, no second commitment.
const PART_RANGE_TIE: crate::resident::reduce::masked_port::ClearPart =
    crate::resident::reduce::masked_port::ClearPart::RangeTie;

fn active_rs_stmt_byte() -> u8 {
    let b = crate::resident::reduce::masked_port::statement_byte();
    if b != 0 { b } else { crate::skel::stmt_version() }
}

/// Testable `0xF6` clear range-tie gate keyed by `key(stmt)` (RTIE r6 N1).
pub fn gate_range_tie_with(key: &dyn Fn(u8) -> bool, stmt: u8) -> Result<(), &'static str> {
    if key(stmt) {
        Err(PART_RANGE_TIE.name())
    } else {
        Ok(())
    }
}

/// Z5 (RTIE r6 N1): refuse the clear row-scale range FT at exact `is_v6zk(stmt)` (`0xF6`)
/// at the entry of `verify_rowscale_range`, before any challenge is drawn. Inert at `0x04`/`0xF4`/`0xF5`.
pub fn gate_range_tie_v6(stmt: u8) -> Result<(), &'static str> {
    gate_range_tie_with(&zkml_verifier::fasr_next::is_v6zk, stmt)
}

/// Z5: verify the masked Parts 9 & 11 row-scale range tree at exact `0xF6` (`GF(p^3)` coins).
pub fn verify_rowscale_range_masked_v6<
    C: crate::fasr_next::field::ChallengeField,
    F: crate::fasr_next::fs::FsChain,
>(
    stmt: u8,
    n_w: usize,
    n_t: usize,
    alpha: C,
    proof: &crate::fasr_next::ft_stack::RtieMaskedProof<C>,
    ch: &mut F,
) -> Result<crate::fasr_next::ft_stack::RtieVerified<C>, (&'static str, crate::fasr_next::site::Site)> {
    crate::fasr_next::ft_stack::verify_rtie_masked_v6(stmt, n_w, n_t, alpha, proof, ch)
}

/// Wire representation of the row-scale range argument: clear `FTreeVirtualProof` (`0x04`/`0xF4`
/// or `0xF5` with Parts 9 & 11 listed), single-limb masked `RtieMaskedProof` (`0xF5` with Parts 9
/// & 11 off `CLEAR_AT_C1B`, and exact `0xF6`), or 2-limb 34-bit radix-`2^17` masked RTIE
/// `Masked2Limb { lo, hi }` (`0xF7` CC-22).
pub enum RowscaleRange {
    Clear(FTreeVirtualProof),
    Masked(crate::fasr_next::ft_stack::RtieMaskedProof<E>),
    Masked2Limb {
        lo: crate::fasr_next::ft_stack::RtieMaskedProof<E>,
        hi: crate::fasr_next::ft_stack::RtieMaskedProof<E>,
    },
}

/// Arm-dispatched verifier entry for the row-scale range argument (Parts 9 & 11).
/// Enforces `NAME_RTIE_PAIR`, `NAME_RTIE_ARM_WIRE`, and `NAME_RTIE_NO_ROOT6` before any
/// challenge is drawn; delegates to [`verify_rowscale_range`] on the clear arm (`0x04`/`0xF4`),
/// records single-limb `RtieVerified` into `rtie_c1b` on `0xF5`/`0xF6`, and verifies both raw-limb
/// RTIE proofs (`lo` 17-bit, `hi` 16-bit) + squeezes `r_recomb` and records `RtieV7Verified` on
/// `0xF7`.
pub fn verify_rowscale_range_arm(
    pcs: &LigeroPcs,
    rs: &RowScaleRef<'_>,
    t: &mut Transcript,
    proof: &RowscaleRange,
) -> bool {
    use crate::skel::v4v::rtie_c1b;
    let stmt = active_rs_stmt_byte();
    if let Err(why) = rtie_c1b::check_rtie_pair(stmt) {
        return crate::skel::v4port::named::<()>(why).is_some();
    }
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let RowscaleRange::Masked2Limb { lo, hi } = proof else {
            return crate::skel::v4port::named::<()>(rtie_c1b::NAME_RTIE_ARM_WIRE).is_some();
        };
        if !crate::skel::v4drv::root6_bound() {
            return crate::skel::v4port::named::<()>(rtie_c1b::NAME_RTIE_NO_ROOT6).is_some();
        }
        let (n_t_lo, n_t_hi) = range_table_vars_v7();
        t.absorb_bytes(ROWSCALE_RANGE_TAG);
        t.absorb_u64s(&[
            ROW_SCALE_MAG_BITS_V7 as u64,
            ROW_SCALE_LO_BITS_V7 as u64,
            ROW_SCALE_HI_BITS_V7 as u64,
        ]);
        let alpha_lo = crate::goldilocks::challenge_goldilocks2(t);
        let rv_lo = {
            let mut tv = crate::fasr_next::tview::TView::new(t);
            match crate::fasr_next::ft_stack::verify_rtie_masked_v7(
                stmt,
                rs.n_vars(),
                n_t_lo,
                alpha_lo,
                lo,
                &mut tv,
            ) {
                Ok(rv) => rv,
                Err((why, _)) => return crate::skel::v4port::named::<()>(why).is_some(),
            }
        };
        let alpha_hi = crate::goldilocks::challenge_goldilocks2(t);
        let rv_hi = {
            let mut tv = crate::fasr_next::tview::TView::new(t);
            match crate::fasr_next::ft_stack::verify_rtie_masked_v7(
                stmt,
                rs.n_vars(),
                n_t_hi,
                alpha_hi,
                hi,
                &mut tv,
            ) {
                Ok(rv) => rv,
                Err((why, _)) => return crate::skel::v4port::named::<()>(why).is_some(),
            }
        };
        // Post-BR14 verifier challenge `r_recomb in GF(p^3)^{n_w}` for `rowscale_recomb_claim`.
        t.absorb_bytes(ROWSCALE_RECOMB_TAG);
        t.absorb_u64s(&[rs.n_vars() as u64]);
        let r_recomb: Vec<E> = (0..rs.n_vars())
            .map(|_| crate::goldilocks::challenge_goldilocks2(t))
            .collect();
        if let Err(why) = rtie_c1b::record_v7(rtie_c1b::RtieV7Verified { lo: rv_lo, hi: rv_hi, r_recomb }) {
            return crate::skel::v4port::named::<()>(why).is_some();
        }
        return true;
    }
    if rtie_c1b::rtie_masked_at(stmt) {
        let RowscaleRange::Masked(mp) = proof else {
            return crate::skel::v4port::named::<()>(rtie_c1b::NAME_RTIE_ARM_WIRE).is_some();
        };
        if !crate::skel::v4drv::root6_bound() {
            return crate::skel::v4port::named::<()>(rtie_c1b::NAME_RTIE_NO_ROOT6).is_some();
        }
        t.absorb_bytes(ROWSCALE_RANGE_TAG);
        t.absorb_u64s(&[row_scale_mag_bits_at(stmt) as u64]);
        let alpha = crate::goldilocks::challenge_goldilocks2(t);
        let mut tv = crate::fasr_next::tview::TView::new(t);
        let rv = match crate::fasr_next::ft_stack::verify_rtie_masked_c1b(
            stmt,
            rs.n_vars(),
            range_table_vars_at(stmt),
            alpha,
            mp,
            &mut tv,
        ) {
            Ok(rv) => rv,
            Err((why, _)) => return crate::skel::v4port::named::<()>(why).is_some(),
        };
        if let Err(why) = rtie_c1b::record(rv) {
            return crate::skel::v4port::named::<()>(why).is_some();
        }
        return true;
    }
    let RowscaleRange::Clear(ft) = proof else {
        return crate::skel::v4port::named::<()>(rtie_c1b::NAME_RTIE_ARM_WIRE).is_some();
    };
    verify_rowscale_range(pcs, rs, t, ft)
}

pub fn verify_rowscale_range(
    pcs: &LigeroPcs,
    rs: &RowScaleRef<'_>,
    t: &mut Transcript,
    proof: &FTreeVirtualProof,
) -> bool {
    // Z5 (RTIE r6 N1): refuse clear row-scale range FT at exact 0xF6 before any challenge.
    if let Err(why) = gate_range_tie_v6(active_rs_stmt_byte()) {
        return crate::skel::v4port::named::<()>(why).is_some();
    }
    let Some((zeta, w_at)) = verify_ftree_virtual_with(
        range_table_vars(),
        rs.n_vars(),
        pcs,
        t,
        proof,
        // **THE MULTIPLICITY COLUMN HIDES IFF THIS COMMITMENT DOES.** The tree's
        // `m[w]` is "how many of the `2L+1` row-scale vectors' mantissas equal
        // `2w+1`": a coarser function of exactly the PROMPT that `rs.c` is
        // hidden for, so it is the same class (`HidingPolicy::X0`) and not a new
        // one. `rs.c.hide` is the auditor's own derivation
        // (`resident::model::sound`'s `with_hiding(root, x0_c.hide)`), never read
        // off the proof; the prover reads `hiding.x0()` at the same predicate.
        // The `range_table_vars()` width is the TABLE's, not the column's, which
        // is why the promise is asked again here: see `multiplicity_hides`.
        crate::logup_ftree_verify::multiplicity_hides(
            range_table_vars(),
            pcs.queries,
            rs.c.hide,
        ),
        Some(crate::skel::v4port::Site::RowscaleMult),
        |t| {
            t.absorb_bytes(ROWSCALE_RANGE_TAG);
            t.absorb_u64s(&[ROW_SCALE_MAG_BITS as u64]);
        },
        |zeta_t, want, _| want == identity_mle(zeta_t),
    ) else {
        return crate::skel::v4port::named::<()>("row scales: the range FT refused").is_some();
    };
    push_range_tie(rs, zeta, w_at)
}

/// Z2-A1 (C1b, part 9): the clear range tie `w_at` passes at 0xF5 only while on CLEAR_AT_C1B;
/// off the list nothing reaches the sink and the refusal reads `NAME_RS_RANGE_TIE_CLEAR`.
/// Inert at every other byte (the claim is pushed as before).
pub(crate) fn push_range_tie(rs: &RowScaleRef<'_>, zeta: Vec<E>, w_at: E) -> bool {
    if !crate::resident::reduce::masked_port::c1b_check(PART_RANGE_TIE, "row scales range tie") {
        return false;
    }
    rs.sink.borrow_mut().push(EvalClaim { point: zeta, value: w_at + w_at + E::one() });
    true
}

pub fn fuse_eq_points(a: &[E], b: &[E]) -> Option<(E, Vec<E>)> {
    if a.len() != b.len() {
        return None;
    }
    let mut c = E::one();
    let mut z = Vec::with_capacity(a.len());
    for (&aj, &bj) in a.iter().zip(b) {
        let cj = aj * bj;
        let ej = cj + (E::one() - aj) * (E::one() - bj);
        if ej.is_zero() {
            return None;
        }
        let inv = ej.inverse()?;
        c *= ej;
        z.push(cj * inv);
    }
    Some((c, z))
}

/// The slot half of a claim point: `bin(slot)` little-endian, lifted.
pub fn slot_bits(slot: usize, n_slot_vars: usize) -> Vec<E> {
    (0..n_slot_vars)
        .map(|j| if (slot >> j) & 1 == 1 { E::one() } else { E::zero() })
        .collect()
}

/// **THE LINK ONE SITE IS HANDED.** `Copy`, so it rides inside `AttnPublic` and
/// `MlpFwdExtras` without changing a signature.
///
/// `sink` is the shared claim accumulator: the verifier and the prover each push
/// the same `2L+2` claims in the same order and discharge them with one
/// [`crate::resident::reduce::verify_batch_claims`] at the end of the model.
#[derive(Clone, Copy)]
pub struct RowScaleRef<'a> {
    pub c: &'a LigeroCommitment,
    /// **THE DECLARED LEAF EXPONENT PER SLOT**, `2L+1` entries in slot order ,
    /// `ModelSoundProof::rowscale_fracs`, whose arity and domain the arm screen
    /// has already checked. The committed column holds `u = r·2^k_slot`, so this
    /// is the public scalar every claim is rescaled by ([`Self::push`]).
    pub fracs: &'a [u32],
    pub n_row_vars: usize,
    pub n_slot_vars: usize,
    /// Zero coordinates the HIDING arm bought to reach a width the pad can be
    /// kept at. See [`n_pad_vars`]; zero on an open commitment.
    pub n_pad_vars: usize,
    pub slot: usize,
    pub sink: &'a RefCell<Vec<EvalClaim<E>>>,
}

/// Every declared row-scale exponent is inside the domain every ledger exponent
/// passes ([`crate::resident::reduce::FRAC_DOMAIN_MAX`]); [`RowScaleRef::push`]
/// feeds `fracs[slot] as i32` to `wide::pow2`, which asserts `|e| < 1024`.
pub fn rowscale_fracs_in_domain(fracs: &[u32]) -> bool {
    fracs.iter().all(|&f| f <= crate::resident::reduce::FRAC_DOMAIN_MAX)
}

impl<'a> RowScaleRef<'a> {
    /// The same link pointed at another slot.
    pub fn at(self, slot: usize) -> Self {
        RowScaleRef { slot, ..self }
    }

    /// Full arity of the committed concatenation.
    pub fn n_vars(&self) -> usize {
        self.n_row_vars + self.n_slot_vars + self.n_pad_vars
    }

    /// Raise the claim `scale_slot̃(z) = value` on the concatenation.
    ///
    /// The committed column is `u = r·2^k_slot` ([`concat_message`]), so the
    /// claim a site raises about the ROW SCALE becomes a claim about the MANTISSA
    /// by one public multiplication. `k_slot` is `fracs[slot]`; the arm screen
    /// pins `fracs.len() == n_slots` before this type is built, and every `slot`
    /// this repo constructs is `SLOT_FINAL`, `slot_attn(l)` or `slot_mlp(l)`, all
    /// `< n_slots`.
    pub fn push(&self, mut z: Vec<E>, value: E) {
        let value = value * crate::resident::reduce::lift(crate::wide::pow2::<B>(
            self.fracs[self.slot] as i32,
        ));
        z.extend(slot_bits(self.slot, self.n_slot_vars));
        // …and the hiding arm's extension: the claim point's pad coordinates are
        // ZERO, which selects the lower half: the message: whatever filler the
        // upper half carries (ONES, see `concat_message`).
        z.resize(self.n_vars(), E::zero());
        self.sink.borrow_mut().push(EvalClaim { point: z, value });
    }

    /// The whole of a site's committed-arm work: turn `u_final` into the one
    /// claim it is. `r_r` is the incoming claim's ROW half, `r_r2` the
    /// sum-check's output point.
    pub fn push_u_final(&self, r_r: &[E], r_r2: &[E], u_final: E) -> Option<()> {
        if r_r.len() != self.n_row_vars {
            return None;
        }
        let (c, z) = fuse_eq_points(r_r, r_r2)?;
        self.push(z, u_final * c.inverse()?);
        Some(())
    }

    /// Raise the claim `scale_slot[row] = value` at a BOOLEAN row: the head's
    /// `final_rf[out_pos]`, the one entry a published argmax claim is stated in.
    pub fn push_at_row(&self, row: usize, value: B) {
        let z = slot_bits(row, self.n_row_vars);
        self.push(z, crate::resident::reduce::lift(value));
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static ARM_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-support"))]
pub struct CommittedRowscaleOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedRowscaleOverride {
    pub fn on(v: bool) -> Self {
        Self(ARM_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub fn get() -> Option<bool> {
        ARM_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedRowscaleOverride {
    fn drop(&mut self) {
        ARM_OVERRIDE.with(|c| c.set(self.0));
    }
}
